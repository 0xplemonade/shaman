// pincer_heuristics.hpp -- High & Low, NEVER in the Middle ("shaman_pincer")
// 100%-sound branching, scoring, and polarity/phase heuristics for SHA-256 SAT:
//   Variant 1: Bit-Level Polar Pincer (--pincer-bits=K, --pincer-mode=hard|soft, --pincer-boost=F)
//              Low bits [0..K-1] (closed 2-adic ring mod 2^K, zero carry-in) +
//              High bits [32-K..31] (wrap-free linear XOR at bit 31, zero carry-out),
//              explicitly deferring/penalizing carry-blowup middle bits [K..31-K].
//   Variant 2: Value-Domain Polar Phase Split (--polar-phase=bimodal|all1|all0|ch_sever)
//              Coherently biases undecided state words (E_r, A_r) toward 0x00000000 or
//              0xFFFFFFFF (NEVER balanced HW~16) to sever Ch(E,F,G) / Maj(A,B,C) wires
//              and suppress random mid-word carry oscillation.
//   Variant 3: Outward-In Round Pincer (--pincer-round)
//              Prioritizes outer head [first..first+4] + outer tail [last-6..last]
//              anchor rounds, explicitly deferring congested middle rounds [15..20]
//              (especially the A[20][14..31] knot) until outer boundaries propagate inward.
//   Variant 4: Combined Multi-Directional Pincer (--pincer-combo)
//              Fuses Bit-Level Polar Pincer + Value-Domain Polar Phase + Outward-In Round Pincer.
//
// ZERO clauses added; ZERO propagation rules altered; 100% sound by construction.
#pragma once
#include "model.hpp"
#include "pairtab.hpp"
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace shaman {

enum class PincerBitMode : uint8_t {
  SOFT = 0, // Score boost (4x/16x) for polar bits [0..K-1] U [32-K..31]
  HARD = 1, // Strict hard mask deferring middle bits [K..31-K] until active polar bits are assigned
};

enum class PolarPhaseMode : uint8_t {
  OFF = 0,
  BIMODAL = 1,  // Deterministic alternating/root-aligned 0x00000000 vs 0xFFFFFFFF per round
  ALL1 = 2,     // Push state words toward HIGH extreme 0xFFFFFFFF (Ch -> F, Maj -> 1)
  ALL0 = 3,     // Push state words toward LOW extreme 0x00000000 (Ch -> G, zero carries)
  CH_SEVER = 4, // Exact Ch(E,F,G) & Maj(A,B,C) wire-severing extreme polarity on E_r & A_r
};

enum class PolarWordScope : uint8_t {
  AE = 0,  // State words E_r and A_r (default)
  E = 1,   // E_r only (pure Ch wire-severing)
  AEW = 2, // State words E_r, A_r + open message words W_r
};

inline const char *pincer_mode_name(PincerBitMode m) {
  return m == PincerBitMode::HARD ? "hard" : "soft";
}

inline bool parse_pincer_mode(const std::string &s, PincerBitMode &out) {
  if (s == "soft" || s == "0") { out = PincerBitMode::SOFT; return true; }
  if (s == "hard" || s == "1") { out = PincerBitMode::HARD; return true; }
  return false;
}

inline const char *polar_phase_name(PolarPhaseMode m) {
  switch (m) {
  case PolarPhaseMode::OFF: return "off";
  case PolarPhaseMode::BIMODAL: return "bimodal";
  case PolarPhaseMode::ALL1: return "all1";
  case PolarPhaseMode::ALL0: return "all0";
  case PolarPhaseMode::CH_SEVER: return "ch_sever";
  }
  return "off";
}

inline bool parse_polar_phase(const std::string &s, PolarPhaseMode &out) {
  if (s == "off" || s == "none" || s == "0") { out = PolarPhaseMode::OFF; return true; }
  if (s == "bimodal" || s == "alt" || s == "1") { out = PolarPhaseMode::BIMODAL; return true; }
  if (s == "all1" || s == "high" || s == "ff" || s == "2") { out = PolarPhaseMode::ALL1; return true; }
  if (s == "all0" || s == "low" || s == "00" || s == "3") { out = PolarPhaseMode::ALL0; return true; }
  if (s == "ch_sever" || s == "ch" || s == "sever" || s == "4") { out = PolarPhaseMode::CH_SEVER; return true; }
  return false;
}

inline const char *polar_scope_name(PolarWordScope sc) {
  switch (sc) {
  case PolarWordScope::AE: return "ae";
  case PolarWordScope::E: return "e";
  case PolarWordScope::AEW: return "aew";
  }
  return "ae";
}

inline bool parse_polar_scope(const std::string &s, PolarWordScope &out) {
  if (s == "ae" || s == "state") { out = PolarWordScope::AE; return true; }
  if (s == "e" || s == "e_only") { out = PolarWordScope::E; return true; }
  if (s == "aew" || s == "all") { out = PolarWordScope::AEW; return true; }
  return false;
}

// Polar bit geometry on 32-bit words:
//   Low polar  : [0 .. K-1]      (zero carry-in, closed 2-adic ring mod 2^K)
//   High polar : [32-K .. 31]    (zero carry-out at bit 31, wrap-free linear XOR)
//   Middle     : [K .. 31-K]     (both carry-in and carry-out -> carry blowup zone)
static inline int polar_bit_dist(int b) {
  return (b < 16) ? b : (31 - b);
}

static inline bool is_polar_low(int b, int K) {
  return K > 0 && b >= 0 && b < K;
}

static inline bool is_polar_high(int b, int K) {
  return K > 0 && b >= (32 - K) && b < 32;
}

static inline bool is_polar_bit(int b, int K) {
  return K > 0 && (b < K || b >= (32 - K));
}

static inline uint32_t make_polar_bitmask(int K) {
  if (K <= 0) return 0u;
  if (K >= 16) return 0xFFFFFFFFu;
  const uint32_t lo = (1u << K) - 1u;
  const uint32_t hi = ~((1u << (32 - K)) - 1u);
  return lo | hi;
}

// Pick the bit with smallest polar_bit_dist(j) from a non-zero 32-bit mask `chg`,
// breaking ties in favor of low bit (closed 2-adic ring) before high bit (bit 31).
static inline int pick_most_polar_bit(uint32_t chg) {
  const int lo = __builtin_ctz(chg);
  const int hi = 31 - __builtin_clz(chg);
  const int d_lo = polar_bit_dist(lo);
  const int d_hi = polar_bit_dist(hi);
  return (d_lo <= d_hi) ? lo : hi;
}

// Round-level Outward-In geometry:
//   head_lo..head_hi : [first .. first+4]  (low head anchor rounds)
//   tail_lo..tail_hi : [last-6 .. last]    (high tail anchor rounds)
//   mid_lo..mid_hi   : congested middle knot (default [15..20] on 40R, [14..19] on 39R)
struct RoundPincerZones {
  int head_lo = 0, head_hi = 0;
  int tail_lo = 0, tail_hi = 0;
  int mid_lo = 0, mid_hi = 0;
  int knot_round = 20; // A[20][14..31] knot on 40R (or 19 on 39R)
};

static inline RoundPincerZones compute_round_pincer_zones(
    int R, int eff_first, int eff_last, int eff_cut_lo, int eff_cut_hi)
{
  RoundPincerZones z;
  z.head_lo = eff_first;
  z.head_hi = std::min(eff_last, eff_first + 4);
  z.tail_lo = std::max(eff_first, eff_last - 6);
  z.tail_hi = eff_last;

  // Congested middle knot: [15..20] for R>=40 (or [14..19] for R==39), clamped inside [first..last].
  const int def_mid_lo = (R >= 40) ? 15 : 14;
  const int def_mid_hi = (R >= 40) ? 20 : 19;
  z.knot_round = (R >= 40) ? 20 : std::min(eff_cut_hi, 19);

  if (eff_last - eff_first >= 10) {
    z.mid_lo = std::max(eff_first + 1, std::min(eff_last - 1, def_mid_lo));
    z.mid_hi = std::max(z.mid_lo, std::min(eff_last - 1, def_mid_hi));
  } else {
    z.mid_lo = std::max(eff_first, eff_cut_lo);
    z.mid_hi = std::min(eff_last, eff_cut_hi);
  }
  // Ensure head_hi < mid_lo and tail_lo > mid_hi when there is room
  if (z.head_hi >= z.mid_lo && z.mid_lo > z.head_lo) z.head_hi = z.mid_lo - 1;
  if (z.tail_lo <= z.mid_hi && z.mid_hi < z.tail_hi) z.tail_lo = z.mid_hi + 1;
  return z;
}

// Round tier for Outward-In Round Pincer:
//   0 = Outer Head [first..first+4] or Outer Tail [last-6..last]
//   1 = Transition shoulders outside congested middle [mid_lo..mid_hi]
//   2 = Congested middle rounds [mid_lo..mid_hi] (deferred!)
//   3 = Inactive rounds outside [first..last]
static inline int round_pincer_tier(int s, int eff_first, int eff_last, const RoundPincerZones &z) {
  if (s < eff_first || s > eff_last) return 3;
  if ((s >= z.head_lo && s <= z.head_hi) || (s >= z.tail_lo && s <= z.tail_hi)) return 0;
  if (s >= z.mid_lo && s <= z.mid_hi) return 2;
  return 1;
}

// Build complete Outward-In round ranking over 0..R-1:
//   1. Outer Head [head_lo..head_hi] interleaved with Outer Tail [tail_hi..tail_lo] moving inward
//   2. Shoulders outside [mid_lo..mid_hi] moving inward
//   3. Congested middle [mid_lo..mid_hi] moving inward from edges (knot_round last!)
//   4. Inactive rounds outside [first..last]
static inline void build_outward_in_round_order(
    int R, const RoundPincerZones &z,
    std::vector<int> &order, std::vector<int> &rank)
{
  order.clear();
  std::vector<uint8_t> used((size_t) R, 0);
  auto push = [&](int s) {
    if (s >= 0 && s < R && !used[(size_t) s]) {
      used[(size_t) s] = 1;
      order.push_back(s);
    }
  };
  // Tier 0: Outer head moving inward + outer tail moving inward
  int hl = z.head_lo, th = z.tail_hi;
  while (hl <= z.head_hi || th >= z.tail_lo) {
    if (hl <= z.head_hi) push(hl++);
    if (th >= z.tail_lo) push(th--);
  }
  // Tier 1: Shoulders between outer anchors and congested middle
  int sl = z.head_hi + 1, sh = z.tail_lo - 1;
  while (sl < z.mid_lo || sh > z.mid_hi) {
    if (sl < z.mid_lo) push(sl++);
    if (sh > z.mid_hi) push(sh--);
  }
  // Tier 2: Congested middle [mid_lo..mid_hi], deferring knot_round to the very end
  int ml = z.mid_lo, mh = z.mid_hi;
  while (ml <= mh) {
    if (ml != z.knot_round) push(ml);
    ml++;
    if (ml <= mh) {
      if (mh != z.knot_round) push(mh);
      mh--;
    }
  }
  push(z.knot_round);
  // Tier 3: Remaining rounds outside active window
  for (int s = 0; s < R; ++s) push(s);

  rank.assign((size_t) R, R);
  for (size_t i = 0; i < order.size(); ++i) rank[(size_t) order[i]] = (int) i;
}

// Compute Value-Domain Polar Phase hints (signed literals +v / -v) from ShaProp's
// post-root-propagation masks. Strictly 100% sound (phase hints only, ZERO clauses).
//
// In shaman::Mask:
//   bit 0 (0x1): (0,0) = '0' (LOW extreme)
//   bit 1 (0x2): (1,0) = 'u' (+1 diff)
//   bit 2 (0x4): (0,1) = 'n' (-1 diff)
//   bit 3 (0x8): (1,1) = '1' (HIGH extreme)
struct PolarPhaseResult {
  std::vector<int> lits;
  uint64_t n_zeros = 0;
  uint64_t n_ones = 0;
  uint64_t n_ch_severs = 0;
};

static inline PolarPhaseResult compute_polar_phase_hints(
    const Model &M, const Mask *mask,
    int eff_first, int eff_last,
    PolarPhaseMode mode, PolarWordScope scope,
    bool phase_open_d_quiet)
{
  PolarPhaseResult res;
  if (mode == PolarPhaseMode::OFF || M.steps <= 0) return res;
  const int R = M.steps;
  const int w_lo = std::max(0, eff_first - 4);
  const int w_hi = std::min(R + 3, eff_last + 4);

  // Activity score of a pair-bit for Ch(E,F,G) / Maj(A,B,C) wire-severing:
  //   2 = forced difference (u/n/x), 1 = undecided diff (?), 0 = equal (-/0/1)
  auto bit_diff_act = [&](int pbid) -> int {
    if (pbid <= 0 || (size_t) pbid >= M.pb.size()) return 0;
    const Mask m = mask[(size_t) pbid];
    const bool has_eq = (m & 0x9u) != 0;
    const bool has_df = (m & 0x6u) != 0;
    if (has_df && !has_eq) return 2;
    if (has_df && has_eq) return 1;
    return 0;
  };

  // Count root-pinned '0' vs '1' bits in a word so bimodal aligns with existing pins
  auto root_pole_counts = [&](const WordPB &wp, int &n0, int &n1) {
    n0 = n1 = 0;
    for (int b = 0; b < 32; ++b) {
      const int pbid = wp[b];
      if (pbid <= 0 || (size_t) pbid >= M.pb.size()) continue;
      const Mask m = mask[(size_t) pbid];
      if (m == 0x1u) n0++;
      else if (m == 0x8u) n1++;
    }
  };

  auto emit_bit_pole = [&](int pbid, int pole, bool allow_quiet_d) {
    if (pbid <= 0 || (size_t) pbid >= M.pb.size()) return;
    const Mask m = mask[(size_t) pbid];
    if (__builtin_popcount((unsigned) m) <= 1) return;
    const PairBit &pb = M.pb[(size_t) pbid];
    const bool ok0 = (m & 0x1u) != 0;
    const bool ok1 = (m & 0x8u) != 0;
    if (pole == 0 && ok0) {
      if (pb.f > 0) { res.lits.push_back(-pb.f); res.n_zeros++; }
      if (pb.g > 0 && pb.g != pb.f) { res.lits.push_back(-pb.g); res.n_zeros++; }
      if (allow_quiet_d && pb.d > 0 && (m & 0x6u)) res.lits.push_back(-pb.d);
    } else if (pole == 1 && ok1) {
      if (pb.f > 0) { res.lits.push_back(pb.f); res.n_ones++; }
      if (pb.g > 0 && pb.g != pb.f) { res.lits.push_back(pb.g); res.n_ones++; }
      if (allow_quiet_d && pb.d > 0 && (m & 0x6u)) res.lits.push_back(-pb.d);
    } else if (ok0 && !ok1) {
      if (pb.f > 0) { res.lits.push_back(-pb.f); res.n_zeros++; }
      if (pb.g > 0 && pb.g != pb.f) { res.lits.push_back(-pb.g); res.n_zeros++; }
    } else if (ok1 && !ok0) {
      if (pb.f > 0) { res.lits.push_back(pb.f); res.n_ones++; }
      if (pb.g > 0 && pb.g != pb.f) { res.lits.push_back(pb.g); res.n_ones++; }
    }
  };

  // Phase E words (idx = s + 4; step s produces E[s+4] and uses Ch(E[s+3], E[s+2], E[s+1]))
  for (int idx = w_lo; idx <= w_hi && (size_t) idx < M.E.size(); ++idx) {
    const WordPB &ew = M.E[(size_t) idx];
    int word_pole = 0;
    if (mode == PolarPhaseMode::ALL0) {
      word_pole = 0;
    } else if (mode == PolarPhaseMode::ALL1) {
      word_pole = 1;
    } else if (mode == PolarPhaseMode::BIMODAL) {
      int n0 = 0, n1 = 0;
      root_pole_counts(ew, n0, n1);
      if (n1 >= n0 + 2) word_pole = 1;
      else if (n0 >= n1 + 2) word_pole = 0;
      else word_pole = (idx & 1); // Deterministic alternating 0x00000000 vs 0xFFFFFFFF
    } else if (mode == PolarPhaseMode::CH_SEVER) {
      // E[idx] acts as selector E in step (idx - 3)'s Ch(E[idx], E[idx-1], E[idx-2]):
      //   E[idx][b] = 1 -> Ch = E[idx-1][b] (SEVERS E[idx-2][b]!)
      //   E[idx][b] = 0 -> Ch = E[idx-2][b] (SEVERS E[idx-1][b]!)
      int load_F = 0, load_G = 0;
      const bool have_F = (idx - 1 >= 0);
      const bool have_G = (idx - 2 >= 0);
      for (int b = 0; b < 32; ++b) {
        if (have_F) load_F += bit_diff_act(M.E[(size_t) (idx - 1)][b]);
        if (have_G) load_G += bit_diff_act(M.E[(size_t) (idx - 2)][b]);
      }
      int n0 = 0, n1 = 0;
      root_pole_counts(ew, n0, n1);
      if (load_G != load_F) word_pole = (load_G > load_F) ? 1 : 0;
      else if (n1 != n0) word_pole = (n1 > n0) ? 1 : 0;
      else word_pole = (idx & 1);

      for (int b = 0; b < 32; ++b) {
        const int af = have_F ? bit_diff_act(M.E[(size_t) (idx - 1)][b]) : 0;
        const int ag = have_G ? bit_diff_act(M.E[(size_t) (idx - 2)][b]) : 0;
        int bpole = word_pole;
        if (af > ag) { bpole = 0; res.n_ch_severs++; }      // Sever noisy F wire
        else if (ag > af) { bpole = 1; res.n_ch_severs++; } // Sever noisy G wire
        emit_bit_pole(ew[b], bpole, phase_open_d_quiet);
      }
      continue;
    }
    for (int b = 0; b < 32; ++b) emit_bit_pole(ew[b], word_pole, phase_open_d_quiet);
  }

  // Phase A words (unless scope == E only)
  if (scope != PolarWordScope::E) {
    // Track previous A poles so CH_SEVER can align consecutive A words to sever Maj's 3rd input
    int prev_a_pole = 0;
    for (int idx = w_lo; idx <= w_hi && (size_t) idx < M.A.size(); ++idx) {
      const WordPB &aw = M.A[(size_t) idx];
      int word_pole = 0;
      if (mode == PolarPhaseMode::ALL0) {
        word_pole = 0;
      } else if (mode == PolarPhaseMode::ALL1) {
        word_pole = 1;
      } else if (mode == PolarPhaseMode::BIMODAL) {
        int n0 = 0, n1 = 0;
        root_pole_counts(aw, n0, n1);
        if (n1 >= n0 + 2) word_pole = 1;
        else if (n0 >= n1 + 2) word_pole = 0;
        else word_pole = ((idx + 1) & 1); // Opposite phase to E[idx] for bimodal separation
      } else if (mode == PolarPhaseMode::CH_SEVER) {
        // For Maj(A[idx], A[idx-1], A[idx-2]): if A[idx-2] is noisy, align A[idx] == A[idx-1]
        // to collapse Maj(p, p, C) = p (severing C!).
        int n0 = 0, n1 = 0;
        root_pole_counts(aw, n0, n1);
        int load_C = 0;
        if (idx - 2 >= 0) {
          for (int b = 0; b < 32; ++b) load_C += bit_diff_act(M.A[(size_t) (idx - 2)][b]);
        }
        if (n1 >= n0 + 2) word_pole = 1;
        else if (n0 >= n1 + 2) word_pole = 0;
        else if (load_C > 0) word_pole = prev_a_pole;
        else word_pole = 0; // Low extreme minimizes carry generation
      }
      prev_a_pole = word_pole;
      for (int b = 0; b < 32; ++b) emit_bit_pole(aw[b], word_pole, phase_open_d_quiet);
    }
  }

  // Optionally phase open W words (for free-W CNFs when scope == AEW)
  if (scope == PolarWordScope::AEW) {
    const int s_lo = std::max(0, eff_first);
    const int s_hi = std::min(R - 1, eff_last);
    for (int s = s_lo; s <= s_hi && (size_t) s < M.W.size(); ++s) {
      const WordPB &ww = M.W[(size_t) s];
      int word_pole = (mode == PolarPhaseMode::ALL1) ? 1 : (mode == PolarPhaseMode::BIMODAL ? (s & 1) : 0);
      for (int b = 0; b < 32; ++b) emit_bit_pole(ww[b], word_pole, phase_open_d_quiet);
    }
  }
  return res;
}

} // namespace shaman
