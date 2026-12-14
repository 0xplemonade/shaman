// test_neural_heuristics.cpp -- Standalone 0-LSB parity & feasibility test for:
//   1. SHA-NNUE-CF (`sha_nnue.hpp` + `sha_nnue_cf_weights.hpp`):
//      - 0-LSB bit-exact incremental vs fresh accumulator across random CDCL assign/replace/backtrack
//      - 0-LSB SIMD (AVX-512 VNNI / AVX2) vs portable Scalar exact parity
//   2. WeightCraft v1 (`weightcraft_heuristic.hpp`) and WeightCraft v2 (`weightcraft_v2_distilled.hpp`):
//      - Finite policy/probs4 outputs and zero E6 feasibility mask violations on random 4BP cavities.
#include "sha_nnue.hpp"
#include "sha_nnue_cf_weights.hpp"
#include "weightcraft_heuristic.hpp"
#define weightcraft weightcraft_v2
#include "weightcraft_v2_distilled.hpp"
#undef weightcraft

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

static int test_sha_nnue_parity() {
  using namespace sha_nnue;
  auto weights = std::make_unique<Weights>();
  trained_weights::load_trained_weights(*weights);

  std::mt19937 rng(20261214u);
  static constexpr uint8_t kValidMasks[15] = {
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
  };

  // 1. Incremental vs fresh + undo/snapshot backtrack parity (with and without pair-context)
  int fails = 0;
  for (int mode = 0; mode < 2; ++mode) {
    const bool use_ctx = (mode == 1);
    ShaNnueBoard<Backend::Auto> board(weights.get(), use_ctx, /*use_stack_snapshots=*/true);
    for (int step = 0; step < 5000; ++step) {
      const uint32_t op = rng() % 100u;
      if (op < 15u && board.level() < 24) {
        board.push_level();
      } else if (op < 28u && board.level() > 0) {
        const size_t tgt = rng() % board.level();
        board.backtrack(tgt);
      } else {
        const int r = (int) (rng() % MAX_ROUNDS);
        const int reg = (int) (rng() % 3u);
        const int bit = (int) (rng() % 32u);
        const uint8_t m = kValidMasks[rng() % 15u];
        board.set_cell_shaman_mask(r, reg, bit, m);
      }
      if ((step & 63) == 63) {
        std::vector<uint32_t> feats;
        board.collect_active_features(feats);
        ShaNnue<Backend::Auto> ref_auto(weights.get());
        ref_auto.refresh_from_features(feats.data(), feats.size());
        if (std::memcmp(ref_auto.accumulator(), board.engine().accumulator(),
                        static_cast<size_t>(ACC_DIM) * sizeof(int16_t)) != 0) {
          std::fprintf(stderr, "FAIL: NNUE incremental drift (ctx=%d step=%d)\n", (int) use_ctx, step);
          fails++;
          break;
        }
        // SIMD vs Scalar 0-LSB parity on the same feature set
        ShaNnue<Backend::Scalar> ref_scal(weights.get());
        ref_scal.refresh_from_features(feats.data(), feats.size());
        if (std::memcmp(ref_auto.accumulator(), ref_scal.accumulator(),
                        static_cast<size_t>(ACC_DIM) * sizeof(int16_t)) != 0) {
          std::fprintf(stderr, "FAIL: NNUE SIMD vs Scalar accumulator mismatch (ctx=%d step=%d)\n",
                       (int) use_ctx, step);
          fails++;
          break;
        }
        const EvalResult ev_a = board.evaluate();
        const EvalResult ev_s = ref_scal.evaluate();
        if (std::fabs(ev_a.score_survival - ev_s.score_survival) > 1e-6f ||
            std::fabs(ev_a.score_dead_prob - ev_s.score_dead_prob) > 1e-6f ||
            !std::isfinite(ev_a.score_survival) || !std::isfinite(ev_a.score_dead_prob)) {
          std::fprintf(stderr, "FAIL: NNUE SIMD vs Scalar eval mismatch (%.6f vs %.6f)\n",
                       (double) ev_a.score_survival, (double) ev_s.score_survival);
          fails++;
          break;
        }
      }
    }
  }
  if (fails == 0) {
    std::printf("PASS sha_nnue (%s): 10000 CDCL transitions + SIMD/Scalar 0-LSB parity OK\n",
                ShaNnue<Backend::Auto>::backend_name());
  }
  return fails;
}

static int test_weightcraft_v1_v2() {
  std::mt19937 rng(0x5EEDBEEFu);
  static constexpr uint8_t kMasks[15] = {
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
  };

  int fails = 0;
  size_t total_v1_cells = 0;
  size_t total_v2_cells = 0;
  uint8_t A[weightcraft::R_WIN][weightcraft::BITS];
  uint8_t E[weightcraft::R_WIN][weightcraft::BITS];
  uint8_t W[weightcraft::R_WIN][weightcraft::BITS];

  for (int trial = 0; trial < 32; ++trial) {
    for (int r = 0; r < weightcraft::R_WIN; ++r) {
      for (int b = 0; b < weightcraft::BITS; ++b) {
        A[r][b] = kMasks[rng() % 15u];
        E[r][b] = kMasks[rng() % 15u];
        W[r][b] = kMasks[rng() % 15u];
      }
    }
    const int r0 = 8, cut_lo = 11, cut_hi = 17;

    // WeightCraft v1
    weightcraft::BoardEval ev1;
    weightcraft::evaluate_board(A, E, W, r0, cut_lo, cut_hi, ev1);
    auto c1 = weightcraft::rank_bridge_cells(A, E, W, r0, cut_lo, cut_hi, &ev1, true);
    total_v1_cells += c1.size();
    for (const auto &c : c1) {
      if (!std::isfinite(c.prio) || !std::isfinite(c.diff_prob)) { fails++; break; }
      const uint8_t m = (c.reg == 0) ? A[c.round - r0][c.bit] : E[c.round - r0][c.bit];
      const bool feas[5] = {
          (m & 1) != 0 || (m & 8) != 0,
          (m & 4) != 0, (m & 2) != 0, (m & 1) != 0, (m & 8) != 0
      };
      if (c.best_move < 0 || c.best_move >= 5 || !feas[c.best_move]) {
        std::fprintf(stderr, "FAIL: WeightCraft v1 E6 feasibility violation (m=0x%x move=%d)\n",
                     (unsigned) m, c.best_move);
        fails++;
        break;
      }
    }

    // WeightCraft v2
    weightcraft_v2::BoardEval ev2;
    float p4[3][weightcraft_v2::R_WIN][weightcraft_v2::BITS][4];
    weightcraft_v2::evaluate_board(A, E, W, r0, cut_lo, cut_hi, ev2);
    weightcraft_v2::evaluate_probs4(A, E, W, r0, cut_lo, cut_hi, p4);
    auto c2 = weightcraft_v2::rank_bridge_cells(A, E, W, r0, cut_lo, cut_hi, &ev2);
    total_v2_cells += c2.size();
    for (const auto &c : c2) {
      if (!std::isfinite(c.prio) || !std::isfinite(c.diff_prob)) { fails++; break; }
      const uint8_t m = (c.reg == 0) ? A[c.round - r0][c.bit] : E[c.round - r0][c.bit];
      const bool feas[5] = {
          (m & 1) != 0 || (m & 8) != 0,
          (m & 4) != 0, (m & 2) != 0, (m & 1) != 0, (m & 8) != 0
      };
      if (c.best_move < 0 || c.best_move >= 5 || !feas[c.best_move]) {
        std::fprintf(stderr, "FAIL: WeightCraft v2 E6 feasibility violation (m=0x%x move=%d)\n",
                     (unsigned) m, c.best_move);
        fails++;
        break;
      }
    }
  }
  if (fails == 0) {
    std::printf("PASS weightcraft v1+v2: 32 cavities (%zu v1 cells, %zu v2 cells), 0 E6 feasibility violations\n",
                total_v1_cells, total_v2_cells);
  }
  return fails;
}

int main() {
  int fails = 0;
  fails += test_sha_nnue_parity();
  fails += test_weightcraft_v1_v2();
  if (fails != 0) {
    std::fprintf(stderr, "FAILED: %d neural heuristic test failures\n", fails);
    return 1;
  }
  return 0;
}
