// carry_knife.hpp -- Live Algebraic Causal Conflict-Backprojection &
// 2-Hop 4BP Carry-Automaton Micro-Lookahead ("Carry-Knife" v2) for SHA-256 CDCL.
//
// Strictly zero ancestry to prior static root-time priors or restart wrappers:
//   - Zero static root-time ordering or polarity priors.
//   - Never touches CaDiCaL's forced phases (solver->phase / unphase) -> zero
//     daemon static-phase clobbering.
//   - L1-resident (16 KB) live causal heat over primary (A, E, W) PairBits,
//     backprojected strictly during search from active propagator conflicts/reasons.
//   - Theorem-pruned zero-waste 2-hop 4BP cross-constraint lookahead:
//     Because cb_propagate() enforces single-constraint GAC at fixed point,
//     a single literal on primary pb can trigger a 2-hop conflict ONLY if
//     Hop-1 Fn3Col (Ch/Maj/Sigma/s0/s1, ~15 ns, 1 KB L1 table) prunes at least
//     one neighbor PairBit (ndiff >= 1) — skipping Hop-2 Adder/Delta scans
//     completely whenever ndiff == 0 (10x-20x speedup, zero L2 cache thrash!).
//   - Dynamic-only 'x'-sign closure: resolves unresolved 'x' (mask==0x6) signs
//     created dynamically at decision level > 0 (stamp[d] > root_trail_sz),
//     preventing root-assumed R=40 cube 'x' bits from hijacking VSIDS.
#pragma once

#include "pairtab.hpp"
#include <algorithm>
#include <cstdint>
#include <vector>

namespace shaman {

struct CarryKnifeConfig {
  // 0 = off (bit-for-bit identical baseline)
  // 1 = ck_fl_fast: Pure theorem-pruned clean-only live 2-hop failed-literal hunter
  // 2 = ck_spine: Failed-literal hunter + 2-hop carry-knife lookahead spine
  // 3 = ck_dyn_xsign: Fast clean-only 2-hop FL hunter + dynamic-only (level>0) causal 'x'-sign closure
  // 4 = ck_hybrid: Fast 2-hop FL + dynamic 'x'-sign + selective spine
  // 5 = ck_dynx_only: Pure live dynamic (level>0) causal 'x'-sign closure (zero Hop-2 probing!)
  // 6 = ck_ch_absorb: Fast clean-only 2-hop FL + dynamic 'x'-sign + dynamic Ch-selector absorption
  // 7 = ck_ch_maj_abs: Fast clean-only 2-hop FL + dynamic 'x'-sign + dynamic Ch & Maj absorption
  // 8 = ck_pure_abs: Zero-probing live dynamic 'x'-sign + dynamic Ch & Maj absorption (~40 ms!)
  int mode = 0;

  // Polarity when a single-sided 2-hop failed literal is detected:
  //   0 = decide failing literal (immediate 1-UIP lemma + backjump)
  //   1 = decide surviving negation directly (zero wasted conflict)
  //   2 = depth-adaptive (fail/learn at lim.size() <= shallow_depth, avoid deeper)
  int fl_policy = 2;

  // Polarity for non-FL Carry-Knife decisions:
  //   0 = saved (use dphase[v])
  //   1 = tight / fail-first (larger 2-hop collapse)
  //   2 = loose / succeed-first (higher carry survival)
  int phase_mode = 0;

  // Number of hottest unassigned primary PairBits to probe per ck_decide() call.
  int probe_k = 16;

  // Decisions right after a backtrack where Carry-Knife probes (default 1 = right at backjump!).
  int post_bt_window = 1;

  // Shallow decision level cap for additional probing & depth-adaptive FL learning.
  int shallow_depth = 6;

  // Stride for shallow (non-post-bt) probing calls.
  int stride = 2;

  // Backtrack stride for 2-hop FL probing (always also probes on deep backjump >= 4 or level <= 3).
  int bt_stride = 4;

  // Spine / dynamic-'x' decision budget per backtrack (modes 2, 3, 4).
  int spine_budget = 1;

  // Minimum lookahead product score to override CaDiCaL in spine mode.
  uint32_t min_spine_score = 48;

  // Exponential heat growth factor per backtrack (equiv to 1/decay).
  double decay_inv = 1.05;

  // Minimum backjump depth (old_level - new_level) required for non-FL dynamic 'x'-sign closure
  // (0 = all backtracks; 2 = only non-chronological backjumps / restarts, protecting local 1-UIP flips!).
  int min_jump = 0;

  // Cap number of reason callbacks backprojected per conflict (0 = unlimited; 2 cuts overhead ~4x).
  int reason_cap = 0;
};

struct CarryKnifeStats {
  uint64_t calls = 0;
  uint64_t probe_rounds = 0;
  uint64_t lits_probed = 0;
  uint64_t hop2_entered = 0;   // polarity probes where Hop-1 pruned >=1 peer (ndiff >= 1)
  uint64_t fl_hits = 0;        // true 2-hop algebraic failed literals discovered
  uint64_t fl_both = 0;        // both polarities failed (instant dead branch!)
  uint64_t fl_decs = 0;        // decisions returned due to failed literal
  uint64_t spine_decs = 0;     // decisions returned due to 2-hop lookahead spine
  uint64_t xsign_decs = 0;     // decisions returned due to live dynamic 'x'-sign closure
  uint64_t reason_bumps = 0;
  uint64_t ticks = 0;
};

struct CarryKnifeProbeRes {
  bool conflict = false;
  bool hit_hop2 = false;
  uint32_t bit_prune = 0;
  uint32_t carry_drop = 0;
  uint32_t weight() const { return conflict ? 1000000u : (bit_prune * 8u + carry_drop); }
};

struct CarryKnifeState {
  static constexpr int HOT_CAP = 48;

  // ---- Static read-only SHA-256 causal DAG maps (built ONCE in ctor) ----
  bool initialized = false;
  uint32_t n_prim = 0;
  std::vector<int16_t> pb_prim_id;    // primary PairBit -> [0..n_prim-1], else -1
  std::vector<uint16_t> prim_to_pb;   // primary id -> pb index
  std::vector<int32_t> pb_def_col;    // Fn3Col index defining pb (sigma/Ch/Maj/s0/s1), else -1
  std::vector<int32_t> pb_def_add;    // (adder_id << 5) | col for T / carries, else -1

  // ---- Dynamic live per-cube search state (100% cleared in reset_cube()) ----
  // Compact 16 KB L1-resident float heat array over primary PairBits ONLY!
  std::vector<float> prim_heat;
  std::vector<uint8_t> prim_in_hot;
  std::vector<uint16_t> hot_pool;        // stores primary PairBit ids (pb)
  std::vector<uint16_t> last_confl_pbs;  // primary PairBits implicated in most recent conflict
  float heat_inc = 1.0f;
  uint32_t root_trail_sz = 0;
  bool root_trail_captured = false;
  uint64_t bt_count = 0;
  uint32_t decisions_since_bt = 0;
  uint32_t call_counter = 0;
  uint32_t spine_used_since_bt = 0;
  size_t last_bt_level = 0;
  size_t last_bt_jump = 0;
  uint32_t reasons_this_confl = 0;
  bool had_reason_since_bt = false;

  void reset_cube() {
    std::fill(prim_heat.begin(), prim_heat.end(), 0.0f);
    std::fill(prim_in_hot.begin(), prim_in_hot.end(), 0);
    hot_pool.clear();
    last_confl_pbs.clear();
    heat_inc = 1.0f;
    root_trail_sz = 0;
    root_trail_captured = false;
    bt_count = 0;
    decisions_since_bt = 0;
    call_counter = 0;
    spine_used_since_bt = 0;
    last_bt_level = 0;
    last_bt_jump = 0;
    reasons_this_confl = 0;
    had_reason_since_bt = false;
  }

  inline bool is_primary(int pb) const {
    return pb > 0 && (size_t) pb < pb_prim_id.size() && pb_prim_id[(size_t) pb] >= 0;
  }

  inline float heat_of_pb(int pb) const {
    return prim_heat[(size_t) pb_prim_id[(size_t) pb]];
  }

  inline void rescale_if_needed() {
    if (__builtin_expect(heat_inc > 1e20f, 0)) {
      const float scale = 1e-20f;
      heat_inc *= scale;
      for (float &h : prim_heat) h *= scale;
    }
  }

  inline void bump_primary(int pb, float mult) {
    if (pb <= 0 || (size_t) pb >= pb_prim_id.size()) return;
    const int16_t pid = pb_prim_id[(size_t) pb];
    if (pid < 0) return;
    const float nv = (prim_heat[(size_t) pid] += heat_inc * mult);
    if (!prim_in_hot[(size_t) pid]) {
      if ((int) hot_pool.size() < HOT_CAP) {
        hot_pool.push_back((uint16_t) pb);
        prim_in_hot[(size_t) pid] = 1;
      } else {
        int min_i = 0;
        float min_h = heat_of_pb(hot_pool[0]);
        for (int i = 1; i < HOT_CAP; ++i) {
          const float hi = heat_of_pb(hot_pool[(size_t) i]);
          if (hi < min_h) { min_h = hi; min_i = i; }
        }
        if (nv > min_h) {
          const int16_t old_pid = pb_prim_id[hot_pool[(size_t) min_i]];
          prim_in_hot[(size_t) old_pid] = 0;
          hot_pool[(size_t) min_i] = (uint16_t) pb;
          prim_in_hot[(size_t) pid] = 1;
        }
      }
    }
  }

  inline void record_last_confl_pb(int pb) {
    if (!is_primary(pb)) return;
    if (last_confl_pbs.size() < 20) {
      for (uint16_t x : last_confl_pbs) if (x == (uint16_t) pb) return;
      last_confl_pbs.push_back((uint16_t) pb);
    }
  }
};

// Signed-delta helpers (identical math to shaprop.cpp's Lean-4 DeltaRel engine)
static constexpr uint8_t CK_DMASK_POS[16] = {
    0, 2, 4, 6, 1, 3, 5, 7, 2, 2, 6, 6, 3, 3, 7, 7,
};
static constexpr uint8_t CK_DMASK_NEG[16] = {
    0, 2, 1, 3, 4, 6, 5, 7, 2, 2, 3, 3, 6, 6, 7, 7,
};

static inline uint64_t ck_dm_add(uint64_t S, uint8_t dm) {
  return ((-(uint64_t) (dm & 1u) & (S >> 1))
        | (-(uint64_t) ((dm >> 1) & 1u) & S)
        | (-(uint64_t) ((dm >> 2) & 1u) & (S << 1)));
}

static inline uint64_t ck_delta_step_fwd(uint64_t Fin, uint64_t S) {
  uint64_t T = 0;
  for (uint64_t f = Fin; f; f &= f - 1) T |= S << __builtin_ctzll(f);
  uint64_t x = (T >> 1) & 0x5555555555555555ULL;
  x = (x | (x >> 1)) & 0x3333333333333333ULL;
  x = (x | (x >> 2)) & 0x0F0F0F0F0F0F0F0FULL;
  x = (x | (x >> 4)) & 0x00FF00FF00FF00FFULL;
  x = (x | (x >> 8)) & 0x0000FFFF0000FFFFULL;
  return (x | (x >> 16)) & 0x7FFFFULL;
}

} // namespace shaman
