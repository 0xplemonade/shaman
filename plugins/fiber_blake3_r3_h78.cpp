// plugins/fiber_blake3_r3_h78.cpp -- shaman Fiber Oracle v1 Plugin for
// 3-Round BLAKE3 8/8 Standard-IV Collisions ({2, 3, 11, 13} Differential).
//
// Implements two cryptanalytic modes:
//   - Mode 1 ("4mask"): 128B (d=10) & 129B (d=0) fixed-CV1 4mask mechanism:
//       * H78 exact CV1[5] theorems (mask15 0x227d1437==0x00291002, b14^b15==1,
//         !(b8&b23&b30), !(b6&b7&~b17)) — 40/40 fresh + pub_129B (0% false rej).
//       * H89 strict G1 vs G4/R1 separation: mask15 originates strictly from
//         R0_Col G1 while b14^b15, !(b8&b23&b30), !(b6&b7&~b17) live inside the
//         12 G1-gauge-free cv1[5] bits (0x9d80e188, 0/15 overlap with mask15)
//         and originate strictly downstream in R0_Diag G4 / R1.
//       * H78 8 analytic (g1_a1, g1_a2) pairs giving closed-form (m[2], m[3]):
//           m[2] = (a1 - cv1[1] - cv1[5]) mod 2^32
//           m[3] = (a2 - a1 - ror32(cv1[5] ^ (IV[1] + ror32(a1, 16)), 12)) mod 2^32
//         Emitted strictly as forgettable SHAMAN_CUT_DIVERSITY_KICK (never falsely
//         claiming global UNSAT when pruning to observed/top-k pairs).
//       * Exact R0_Col G1 zero-diff c2 check (ALGEBRAIC when role=cut) +
//         R0_Diag G2 pre-m13 b1_dm == -dm[13] check + Tier-3 ULTRA-24b scoring.
//   - Mode 2 ("0fff_1001"): 1-block 64B (flags=11) 8/8 std-IV assault:
//       * Exact R0_Col G1 zero-diff c2 check (ALGEBRAIC when role=cut).
//       * H16b 30/32-bit m[3] lock: (m[3] & 0xfffffff9) == 0x078065e9 (when
//         cv[5] == BLAKE3_IV[5]), projected strictly onto masked bits as a
//         forgettable SHAMAN_CUT_DIVERSITY_KICK (unit/compact kick on partial m3).
//       * Off-template negative-side invariants: z2_dx=0x101f0000, z2_dm=0x0fff0000,
//         w0_dm=0xefff0000, w10_dp=0xefe30000, c1_dm=0x0fff0fff, d2_dm=0xf000f001,
//         and optional G1 IV[5] lock (a1=0x007b7f42, a2&0xfffffffd=0x80c5fff9).
//
// Soundness rules (N82 Fiber Oracle v1 ABI):
//   - SHAMAN_CUT_ALGEBRAIC (is_forgettable=0) is emitted ONLY for 100%
//     mathematically proven invariants on role=cut variables within max_cut_lits.
//   - Heuristic/statistical filters (H78 8-pair/top-k, H16b m[3] lock, partial
//     u10 windows, 0fff_1001 IV5+ locks) ALWAYS emit SHAMAN_CUT_DIVERSITY_KICK
//     (is_forgettable=1) and set surv->exhaustive=0, so shaman cleanly downgrades
//     UNSAT to s UNKNOWN.
//   - Every returned cut literal is strictly falsified by the supplied state.
//   - Zero external @omergoldz prefixes or witnesses are embedded or reused.
//
// Attribution:
//   Credits to @omergoldz (Omer Goldzweig) for the {2, 3, 11, 13} 3-round
//   BLAKE3 skeleton and Devon Jonte (devonjonte/hash-collision-frontier) for
//   signed3 abstraction, exact adp scorers, guardrails, and decoupling lineage.
//   Also credits Dariia Porechna (@dariolina, Yukon ef0e26f8-c821-488c-9326-8eaf0b223028),
//   Lamb (@lamb356), and CyberAxe (@Jbenisek) for the shaman ecosystem.
#include "shaman_fiber_oracle.h"

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

namespace {

constexpr uint32_t B3_IV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
};

constexpr int B3_PERM[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};

constexpr int B3_GS[8][6] = {
    {0, 4, 8, 12, 0, 1},   {1, 5, 9, 13, 2, 3},
    {2, 6, 10, 14, 4, 5},  {3, 7, 11, 15, 6, 7},
    {0, 5, 10, 15, 8, 9},  {1, 6, 11, 12, 10, 11},
    {2, 7, 8, 13, 12, 13}, {3, 4, 9, 14, 14, 15}
};

// Mode 1: 4mask ({2, 3, 11, 13}) constants.
constexpr uint32_t DM4_2 = 0x1DD01DD0u;
constexpr uint32_t DM4_3 = 0x22100000u;
constexpr uint32_t DM4_11 = 0xE2300000u;
constexpr uint32_t DM4_13 = 0xFFFFE230u;

// H78 exact CV1[5] theorems (40/40 fresh + pub_129B) & H89 G1-gauge-free mask.
constexpr uint32_t H78_CV5_MASK15 = 0x227D1437u;
constexpr uint32_t H78_CV5_VAL15 = 0x00291002u;
constexpr uint32_t H89_G1_FREE_CV5_MASK = 0x9D80E188u;

// H78 Tier-3 ULTRA-24b statistical fertility parameters.
constexpr uint32_t H78_ULTRA24_MASK5 = 0x22FD143Fu;
constexpr uint32_t H78_ULTRA24_VAL5 = 0x00A9100Au;

struct G1Pair {
  uint32_t a1;
  uint32_t a2;
};

// H78's 8 analytic (g1_a1, g1_a2) pairs covering 41/41 4mask hits (ordered by freq).
constexpr G1Pair H78_PAIRS[8] = {
    {0xF1D6E7F0u, 0x807E9D08u},  // 12/41 (top-1)
    {0xF196E3F0u, 0x847E9D28u},  // 11/41 (top-2, 8/13 GCP TO)
    {0xF196E3F0u, 0x847E9D48u},  //  6/41
    {0xF196F3F0u, 0x947E9D28u},  //  4/41
    {0xF196F3F0u, 0x947E9D48u},  //  3/41
    {0xF1D6FBF0u, 0x9C7E9D08u},  //  2/41
    {0xF196E7F0u, 0x807E9D28u},  //  2/41
    {0xF1D6E7F0u, 0x807E9D88u},  //  1/41
};

// Mode 2: 0fff_1001 ({2, 3, 11, 13}) constants (H16b).
constexpr uint32_t DM0F_2 = 0x0FFF0FFFu;
constexpr uint32_t DM0F_3 = 0x10010000u;
constexpr uint32_t DM0F_11 = 0xF0010000u;
constexpr uint32_t DM0F_13 = 0xFFFFF001u;

constexpr uint32_t H16B_M3_LOCK_MASK = 0xFFFFFFF9u;
constexpr uint32_t H16B_M3_LOCK_VAL = 0x078065E9u;
constexpr uint32_t H16B_Z2_DX = 0x101F0000u;
constexpr uint32_t H16B_Z2_DM = 0x0FFF0000u;
constexpr uint32_t H16B_W0_DM = 0xEFFF0000u;
constexpr uint32_t H16B_W10_DP = 0xEFE30000u;
constexpr uint32_t H16B_G1_C1_DM = 0x0FFF0FFFu;
constexpr uint32_t H16B_G1_D2_DM = 0xF000F001u;
constexpr uint32_t H16B_IV5_A1 = 0x007B7F42u;
constexpr uint32_t H16B_IV5_A2_MASK = 0xFFFFFFFDu;
constexpr uint32_t H16B_IV5_A2_VAL = 0x80C5FFF9u;
constexpr uint32_t H16B_IV5_B1_DM = 0xEE730011u;
constexpr uint32_t H16B_IV5_D2_DX = 0xF1FFFFFFu;

enum PluginMode : uint32_t {
  MODE_4MASK = 0,
  MODE_0FFF_1001 = 1
};

inline uint32_t ror32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
inline uint32_t rol32(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }

inline void g_call(uint32_t v[16], int a, int b, int c, int d, uint32_t x, uint32_t y) {
  v[a] += v[b] + x;
  v[d] = ror32(v[d] ^ v[a], 16);
  v[c] += v[d];
  v[b] = ror32(v[b] ^ v[c], 12);
  v[a] += v[b] + y;
  v[d] = ror32(v[d] ^ v[a], 8);
  v[c] += v[d];
  v[b] = ror32(v[b] ^ v[c], 7);
}

struct GTrace {
  uint32_t a1, d1, c1, b1;
  uint32_t a2, d2, c2, b2;
};

inline GTrace g_step(uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t x, uint32_t y) {
  GTrace t{};
  t.a1 = a + b + x;
  t.d1 = ror32(d ^ t.a1, 16);
  t.c1 = c + t.d1;
  t.b1 = ror32(b ^ t.c1, 12);
  t.a2 = t.a1 + t.b1 + y;
  t.d2 = ror32(t.d1 ^ t.a2, 8);
  t.c2 = t.c1 + t.d2;
  t.b2 = ror32(t.b1 ^ t.c2, 7);
  return t;
}

void compress_r3_full(const uint32_t cv[8], const uint32_t words[16],
                      uint32_t flags, uint32_t state_out[16]) {
  uint32_t v[16] = {
      cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
      B3_IV[0], B3_IV[1], B3_IV[2], B3_IV[3], 0u, 0u, 64u, flags
  };
  uint32_t m[16], tmp[16];
  std::memcpy(m, words, sizeof(m));
  for (int r = 0; r < 3; r++) {
    for (int k = 0; k < 8; k++) {
      g_call(v, B3_GS[k][0], B3_GS[k][1], B3_GS[k][2], B3_GS[k][3],
             m[B3_GS[k][4]], m[B3_GS[k][5]]);
    }
    if (r < 2) {
      for (int i = 0; i < 16; i++) tmp[i] = m[B3_PERM[i]];
      std::memcpy(m, tmp, sizeof(m));
    }
  }
  std::memcpy(state_out, v, sizeof(v));
}

struct HalfRoundDiffs {
  uint32_t r0_col_b2_dx = 0, r0_col_b2 = 0, r0_col_d2_dx = 0, r0_col_d2_dm = 0, r0_col_d2 = 0;
  uint32_t r0_col_c2_xor = 0;
  uint32_t r0_diag_v5_dx = 0, r0_diag_v7_dm = 0, r0_diag_v13_dx = 0;
  uint32_t r1_col_u5_dx = 0;
  uint32_t r1_diag_w0_dx = 0, r1_diag_w0_dm = 0;
  uint32_t r1_diag_w10_dx = 0, r1_diag_w10_dp = 0;
  uint32_t r2_col_z2_dx = 0, r2_col_z2_dm = 0;
  bool full_collision = false;
};

struct DmVec {
  uint32_t dm2, dm3, dm11, dm13;
};

inline DmVec mode_dm(PluginMode mode) {
  if (mode == MODE_0FFF_1001) return {DM0F_2, DM0F_3, DM0F_11, DM0F_13};
  return {DM4_2, DM4_3, DM4_11, DM4_13};
}

inline void apply_dm(const uint32_t mA[16], const DmVec &dm, uint32_t mB[16]) {
  std::memcpy(mB, mA, 16 * sizeof(uint32_t));
  mB[2] += dm.dm2;
  mB[3] += dm.dm3;
  mB[11] += dm.dm11;
  mB[13] += dm.dm13;
}

HalfRoundDiffs trace_r3_diffs(const uint32_t cv[8], const uint32_t mA[16],
                              uint32_t flags, const DmVec &dm) {
  uint32_t mB[16];
  apply_dm(mA, dm, mB);
  uint32_t vA[16] = {
      cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
      B3_IV[0], B3_IV[1], B3_IV[2], B3_IV[3], 0u, 0u, 64u, flags
  };
  uint32_t vB[16];
  std::memcpy(vB, vA, sizeof(vA));

  HalfRoundDiffs d{};
  auto run_range = [&](const uint32_t xA[16], const uint32_t xB[16], int k0, int k1) {
    for (int k = k0; k < k1; k++) {
      g_call(vA, B3_GS[k][0], B3_GS[k][1], B3_GS[k][2], B3_GS[k][3],
             xA[B3_GS[k][4]], xA[B3_GS[k][5]]);
      g_call(vB, B3_GS[k][0], B3_GS[k][1], B3_GS[k][2], B3_GS[k][3],
             xB[B3_GS[k][4]], xB[B3_GS[k][5]]);
    }
  };

  run_range(mA, mB, 0, 4);
  d.r0_col_b2 = vA[5];
  d.r0_col_b2_dx = vA[5] ^ vB[5];
  d.r0_col_d2 = vA[13];
  d.r0_col_d2_dx = vA[13] ^ vB[13];
  d.r0_col_d2_dm = vB[13] - vA[13];
  d.r0_col_c2_xor = vA[9] ^ vB[9];

  run_range(mA, mB, 4, 8);
  d.r0_diag_v5_dx = vA[5] ^ vB[5];
  d.r0_diag_v7_dm = vB[7] - vA[7];
  d.r0_diag_v13_dx = vA[13] ^ vB[13];

  uint32_t pmA[16], pmB[16];
  for (int i = 0; i < 16; i++) {
    pmA[i] = mA[B3_PERM[i]];
    pmB[i] = mB[B3_PERM[i]];
  }
  run_range(pmA, pmB, 0, 4);
  d.r1_col_u5_dx = vA[5] ^ vB[5];

  run_range(pmA, pmB, 4, 8);
  d.r1_diag_w0_dx = vA[0] ^ vB[0];
  d.r1_diag_w0_dm = vB[0] - vA[0];
  d.r1_diag_w10_dx = vA[10] ^ vB[10];
  d.r1_diag_w10_dp = vB[10] - vA[10];

  uint32_t pm2A[16], pm2B[16];
  for (int i = 0; i < 16; i++) {
    pm2A[i] = pmA[B3_PERM[i]];
    pm2B[i] = pmB[B3_PERM[i]];
  }
  run_range(pm2A, pm2B, 0, 4);
  d.r2_col_z2_dx = vA[2] ^ vB[2];
  d.r2_col_z2_dm = vB[2] - vA[2];

  run_range(pm2A, pm2B, 4, 8);
  d.full_collision = (std::memcmp(vA, vB, sizeof(vA)) == 0);
  return d;
}

// H78 closed-form (m[2], m[3]) recovery from (cv1[1], cv1[5], a1, a2).
inline void closed_form_m2_m3(uint32_t cv1, uint32_t cv5, uint32_t a1, uint32_t a2,
                              uint32_t &m2_out, uint32_t &m3_out) {
  m2_out = a1 - cv1 - cv5;
  uint32_t d1 = ror32(a1, 16);
  uint32_t c1 = B3_IV[1] + d1;
  uint32_t b1 = ror32(cv5 ^ c1, 12);
  m3_out = a2 - a1 - b1;
}

// Check H78 exact 4mask R0_Col G1 differential/value invariants (41/41).
inline bool h78_g1_invariants_ok(const GTrace &tA, const GTrace &tB) {
  if (tA.c2 != tB.c2) return false;
  if ((uint32_t)(tB.c1 - tA.c1) != 0x1DCF1DD1u) return false;
  if ((tA.d2 ^ tB.d2) != 0x1EFFFEF7u) return false;
  if ((uint32_t)(tB.d2 - tA.d2) != 0xE230E22Fu) return false;
  if ((tA.d2 & 0x1FFFFFFFu) != 0x1E678E6Cu) return false;
  if (((tA.b2 ^ tB.b2) & 0xFF8FF7FFu) != 0xE38EE44Fu) return false;
  if ((tA.b2 & 0x2206E04Fu) != 0x2000A003u) return false;
  return true;
}

// H78 Tier-3 ULTRA-24b statistical fertility score (0..120).
inline double h78_cv5_fertility_score(uint32_t c5) {
  if ((c5 & H78_CV5_MASK15) != H78_CV5_VAL15) return 0.0;
  if ((((c5 >> 15) ^ (c5 >> 14)) & 1u) != 1u) return 0.0;
  if (((c5 >> 8) & 1u) && ((c5 >> 23) & 1u) && ((c5 >> 30) & 1u)) return 0.0;
  if (((c5 >> 6) & 1u) && ((c5 >> 7) & 1u) && !((c5 >> 17) & 1u)) return 0.0;
  double s = 10.0;  // Tier-1 EXACT
  uint32_t nib1 = (c5 >> 4) & 0xFu;
  uint32_t nib2 = (c5 >> 8) & 0xFu;
  uint32_t nib3 = (c5 >> 12) & 0xFu;
  uint32_t nib7 = (c5 >> 28) & 0xFu;
  bool b30_0 = ((c5 >> 30) & 1u) == 0u;
  if ((c5 & H78_ULTRA24_MASK5) == H78_ULTRA24_VAL5 && b30_0 &&
      (nib3 == 5u || nib3 == 7u || nib3 == 9u || nib3 == 0xBu) &&
      (nib2 == 0u || nib2 == 2u) && nib1 == 4u) {
    s = (nib7 != 9u) ? 100.0 : 40.0;  // Tier-3 ULTRA-24b (+ nib7 != 9 bonus)
  } else if (b30_0 && (nib3 == 5u || nib3 == 0xBu)) {
    s = 25.0;
  }
  return s;
}

// Slide invariants for cv0 + m0 = const gauge (used only when cv0 is free).
struct SlideInvariants {
  uint32_t sum_cv0_m0 = 0;
  uint32_t a1_g2 = 0, d1_g2 = 0, c1_g2 = 0, b1_g2 = 0;
  uint32_t d1_14A = 0, d1_14B = 0, u5A = 0, u5B = 0, kA = 0, kB = 0;
  uint32_t true_u10 = 0;
};

SlideInvariants compute_slide_invariants(const uint32_t cv[8], const uint32_t mA[16],
                                         uint32_t flags, const DmVec &dm) {
  uint32_t mB[16];
  apply_dm(mA, dm, mB);
  uint32_t vA[16] = {
      cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
      B3_IV[0], B3_IV[1], B3_IV[2], B3_IV[3], 0u, 0u, 64u, flags
  };
  uint32_t vB[16];
  std::memcpy(vB, vA, sizeof(vA));
  for (int k = 0; k < 8; k++) {
    g_call(vA, B3_GS[k][0], B3_GS[k][1], B3_GS[k][2], B3_GS[k][3],
           mA[B3_GS[k][4]], mA[B3_GS[k][5]]);
    g_call(vB, B3_GS[k][0], B3_GS[k][1], B3_GS[k][2], B3_GS[k][3],
           mB[B3_GS[k][4]], mB[B3_GS[k][5]]);
  }
  uint32_t pmA[16], pmB[16];
  for (int i = 0; i < 16; i++) {
    pmA[i] = mA[B3_PERM[i]];
    pmB[i] = mB[B3_PERM[i]];
  }
  for (int k = 0; k < 4; k++) {
    if (k == 2) continue;
    g_call(vA, B3_GS[k][0], B3_GS[k][1], B3_GS[k][2], B3_GS[k][3],
           pmA[B3_GS[k][4]], pmA[B3_GS[k][5]]);
    g_call(vB, B3_GS[k][0], B3_GS[k][1], B3_GS[k][2], B3_GS[k][3],
           pmB[B3_GS[k][4]], pmB[B3_GS[k][5]]);
  }
  SlideInvariants inv{};
  inv.sum_cv0_m0 = cv[0] + mA[0];
  inv.a1_g2 = vA[2] + vA[6] + pmA[4];
  inv.d1_g2 = ror32(vA[14] ^ inv.a1_g2, 16);
  inv.c1_g2 = vA[10] + inv.d1_g2;
  inv.b1_g2 = ror32(vA[6] ^ inv.c1_g2, 12);
  uint32_t a2_g2 = inv.a1_g2 + inv.b1_g2 + pmA[5];
  uint32_t d2_g2 = ror32(inv.d1_g2 ^ a2_g2, 8);
  inv.true_u10 = inv.c1_g2 + d2_g2;

  uint32_t a1_14A = vA[0] + vA[5] + pmA[8];
  uint32_t a1_14B = vB[0] + vB[5] + pmB[8];
  inv.d1_14A = ror32(vA[15] ^ a1_14A, 16);
  inv.d1_14B = ror32(vB[15] ^ a1_14B, 16);
  inv.u5A = vA[5];
  inv.u5B = vB[5];
  inv.kA = a1_14A + pmA[9];
  inv.kB = a1_14B + pmB[9];
  return inv;
}

inline bool g4_pass_scalar(const SlideInvariants &inv, uint32_t u10, uint32_t dm3) {
  const uint32_t neg_dm3 = (uint32_t)(0u - dm3);
  uint32_t c1A = u10 + inv.d1_14A;
  uint32_t c1B = u10 + inv.d1_14B;
  uint32_t b1A = ror32(inv.u5A ^ c1A, 12);
  uint32_t b1B = ror32(inv.u5B ^ c1B, 12);
  uint32_t a2A = inv.kA + b1A;
  uint32_t a2B = inv.kB + b1B;
  if ((uint32_t)(a2B - a2A) != neg_dm3) return false;
  if ((inv.d1_14A ^ a2A) != (inv.d1_14B ^ a2B)) return false;
  uint32_t d2 = ror32(inv.d1_14A ^ a2A, 8);
  uint32_t c2A = c1A + d2;
  uint32_t c2B = c1B + d2;
  return (b1A ^ c2A) == (b1B ^ c2B);
}

inline void recover_m0_cv0(const SlideInvariants &inv, uint32_t u10,
                           uint32_t &cand_m0, uint32_t &cand_cv0) {
  uint32_t d2_g2 = u10 - inv.c1_g2;
  uint32_t a2_g2 = inv.d1_g2 ^ rol32(d2_g2, 8);
  cand_m0 = a2_g2 - inv.a1_g2 - inv.b1_g2;
  cand_cv0 = inv.sum_cv0_m0 - cand_m0;
}

inline void hash_trunk_128(PluginMode mode, uint32_t flags,
                           const uint32_t cv[8], const uint32_t mA[16],
                           bool slide_invariant, uint64_t &out_lo, uint64_t &out_hi) {
  uint64_t h1 = 14695981039346656037ULL;
  uint64_t h2 = 0x9E3779B97F4A7C15ULL;
  auto mix32 = [&](uint32_t x) {
    for (int i = 0; i < 4; i++) {
      uint8_t b = (uint8_t)((x >> (i * 8)) & 0xFFu);
      h1 ^= b;
      h1 *= 1099511628211ULL;
      h2 ^= (uint64_t)b + 0xA5u;
      h2 *= 0x100000001b3ULL;
      h2 = (h2 << 7) | (h2 >> 57);
    }
  };
  mix32(mode == MODE_0FFF_1001 ? 0x0FFF1001u : 0x344D4153u);
  mix32(flags);
  if (slide_invariant) {
    mix32((uint32_t)(cv[0] + mA[0]));
  } else {
    mix32(cv[0]);
    mix32(mA[0]);
  }
  for (int i = 1; i < 8; i++) mix32(cv[i]);
  for (int i = 1; i < 16; i++) mix32(mA[i]);
  h1 ^= h1 >> 33; h1 *= 0xff51afd7ed558ccdULL; h1 ^= h1 >> 33;
  h2 ^= h2 >> 33; h2 *= 0xc4ceb9fe1a85ec53ULL; h2 ^= h2 >> 33;
  out_lo = h1;
  out_hi = h2 ? h2 : 1ULL;
}

std::string get_meta(const ShamanTrunkSchema *schema, const char *key) {
  for (uint32_t i = 0; i < schema->n_meta; i++) {
    if (schema->meta_keys[i] && std::strcmp(schema->meta_keys[i], key) == 0) {
      return schema->meta_vals[i] ? std::string(schema->meta_vals[i]) : std::string();
    }
  }
  return {};
}

bool parse_u64_strict(const std::string &val, uint64_t &out) {
  if (val.empty()) return false;
  char *ep = nullptr;
  errno = 0;
  unsigned long long v = std::strtoull(val.c_str(), &ep, 0);
  if (errno || ep == val.c_str() || *ep != '\0') return false;
  out = (uint64_t)v;
  return true;
}

bool find_arg_val(const char *args, const char *key, std::string &out) {
  if (!args || !*args) return false;
  std::string s(args);
  std::string prefix = std::string(key) + "=";
  size_t pos = 0;
  while (pos < s.size()) {
    size_t comma = s.find(',', pos);
    std::string item = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
    if (item.rfind(prefix, 0) == 0) {
      out = item.substr(prefix.size());
      return true;
    }
    if (comma == std::string::npos) break;
    pos = comma + 1;
  }
  return false;
}

bool parse_arg_u32_strict(const char *args, const char *key, uint32_t &out, bool &present) {
  std::string val;
  if (!find_arg_val(args, key, val)) {
    present = false;
    return true;
  }
  present = true;
  uint64_t v = 0;
  if (!parse_u64_strict(val, v) || v > 0xFFFFFFFFULL) return false;
  out = (uint32_t)v;
  return true;
}

bool parse_arg_u64_strict(const char *args, const char *key, uint64_t &out, bool &present) {
  std::string val;
  if (!find_arg_val(args, key, val)) {
    present = false;
    return true;
  }
  present = true;
  return parse_u64_strict(val, out);
}

inline bool snap_cancelled(const ShamanTrunkSnapshot *snap) {
  return snap->should_cancel && snap->should_cancel(snap->cancel_cookie) != 0;
}

struct H78Ctx {
  PluginMode mode = MODE_4MASK;
  uint32_t flags = 10u;
  uint32_t base_cv[8]{};
  uint32_t base_m[16]{};

  int cv_idx[8];
  int m_idx[16];
  bool cv_in_meta[8]{};
  bool m_in_meta[16]{};
  bool all_words_bound = false;
  ShamanTrunkWord words[SHAMAN_FIBER_MAX_TRUNK_WORDS]{};
  uint32_t n_words = 0;

  // Policy toggles (immutable after init -> Tier-0/1 strictly thread-safe!).
  uint32_t pair_filter = 8u;       // Mode 1: 0, 1, 2, or 8 H78 (a1, a2) pairs
  bool exact_cv5_alg = true;       // Mode 1: ALGEBRAIC cuts for proven CV1[5] theorems
  bool exact_g1_c2_alg = true;     // Both: ALGEBRAIC cut for R0_Col G1 c2A != c2B
  bool use_h89_g1_g4 = true;       // Mode 1: H89 G1 vs G4/R1 separation checks
  bool use_m3_lock = true;         // Mode 2: H16b 30/32b m[3] lock (when cv5 == IV[5])
  bool use_g1_iv5_lock = false;    // Mode 2: H16b IV5+ a1/a2 G1 lock (opt-in)
  bool use_0fff_g1_dm = true;      // Mode 2: c1_dm=0x0fff0fff, d2_dm=0xf000f001 kick
  bool use_r0_diag_g2 = true;      // Both: R0_Diag G2 pre-m13 b1_dm == -dm[13] check
  bool use_m2_a1_kick = true;      // Mode 1: kick bad m2 alone using distinct a1 set
  bool use_r0_g1_inv = true;       // Mode 1: kick G1 violations (d2_dx/d2_dm/b2_dx/b2)
  bool promote_on_g1 = true;       // Promote trunks passing G1+G2 for Tier-2 checks
  uint32_t max_cut_lits = 64u;
  uint32_t t2_probe = 0u;          // Optional bounded local Tier-2 perturbation budget

  bool require_cv0_tgt = false;
  uint32_t cv0_tgt = 0u;
  bool has_u10_lo = false;
  bool has_u10_span = false;
  uint32_t u10_lo = 0u;
  uint64_t u10_span64 = 0u;

  std::atomic<uint64_t> t0_calls{0};
  std::atomic<uint64_t> t0_cuts{0};
  std::atomic<uint64_t> t1_calls{0};
  std::atomic<uint64_t> t2_calls{0};
  std::atomic<uint64_t> wins{0};
};

// Check whether a word is completely known (either absent from trunk -> constant meta,
// or all 32 bits assigned in st->known_mask).
inline bool word_complete(const H78Ctx *ctx, const uint32_t *km, int wi,
                          uint32_t base_val, uint32_t &out_val, const uint32_t *vb) {
  if (wi < 0) {
    out_val = base_val;
    return true;
  }
  uint32_t need = 0u;
  for (int b = 0; b < 32; b++) {
    if (ctx->words[wi].vars[b] > 0) need |= (1u << b);
  }
  if ((km[wi] & need) != need) return false;
  out_val = vb[wi] & need;
  return true;
}

inline void load_all_words(const H78Ctx *ctx, const uint32_t *vb, uint32_t cv[8], uint32_t m[16]) {
  for (int i = 0; i < 8; i++) {
    cv[i] = (ctx->cv_idx[i] >= 0) ? vb[ctx->cv_idx[i]] : ctx->base_cv[i];
  }
  for (int i = 0; i < 16; i++) {
    m[i] = (ctx->m_idx[i] >= 0) ? vb[ctx->m_idx[i]] : ctx->base_m[i];
  }
}

// Emit a strictly falsified cut over the specified bitmask of a single trunk word.
bool emit_single_word_cut(const H78Ctx *ctx, int wi, uint32_t bitmask,
                          const uint32_t *km, const uint32_t *vb,
                          bool algebraic, ShamanCutOut *cut) {
  if (!cut || wi < 0) return false;
  if (algebraic && ctx->words[wi].role != (uint32_t)SHAMAN_TRUNK_ROLE_CUT) {
    algebraic = false;
  }
  uint32_t n = 0;
  for (int b = 0; b < 32; b++) {
    if (((bitmask >> b) & 1u) == 0u) continue;
    int32_t v = ctx->words[wi].vars[b];
    if (v <= 0 || ((km[wi] >> b) & 1u) == 0u) continue;
    if (n >= cut->cap || (algebraic && n >= ctx->max_cut_lits)) return false;
    cut->lits[n++] = ((vb[wi] >> b) & 1u) ? -v : v;
  }
  if (n == 0) return false;
  cut->len = n;
  cut->kind = algebraic ? SHAMAN_CUT_ALGEBRAIC : SHAMAN_CUT_DIVERSITY_KICK;
  cut->is_forgettable = algebraic ? 0 : 1;
  cut->unit_prop_lit = 0;
  return true;
}

// Emit a strictly falsified cut over the active bits of a list of trunk word indices.
// Automatically downgrades to SHAMAN_CUT_DIVERSITY_KICK if any included word is
// role=free or if algebraic length exceeds max_cut_lits.
bool emit_multi_word_cut(const H78Ctx *ctx, const int *word_indices, int count,
                         const uint32_t *km, const uint32_t *vb,
                         bool algebraic, ShamanCutOut *cut) {
  if (!cut) return false;
  for (int i = 0; i < count; i++) {
    int wi = word_indices[i];
    if (wi >= 0 && ctx->words[wi].role != (uint32_t)SHAMAN_TRUNK_ROLE_CUT) {
      algebraic = false;
      break;
    }
  }
  uint32_t n = 0;
  for (int i = 0; i < count; i++) {
    int wi = word_indices[i];
    if (wi < 0) continue;
    for (int b = 0; b < 32; b++) {
      int32_t v = ctx->words[wi].vars[b];
      if (v <= 0 || ((km[wi] >> b) & 1u) == 0u) continue;
      if (n >= cut->cap || (algebraic && n >= ctx->max_cut_lits)) {
        if (algebraic) {
          // Retry as forgettable kick if buffer permits (never lose the kick!).
          return emit_multi_word_cut(ctx, word_indices, count, km, vb, false, cut);
        }
        return false;
      }
      cut->lits[n++] = ((vb[wi] >> b) & 1u) ? -v : v;
    }
  }
  if (n == 0) return false;
  cut->len = n;
  cut->kind = algebraic ? SHAMAN_CUT_ALGEBRAIC : SHAMAN_CUT_DIVERSITY_KICK;
  cut->is_forgettable = algebraic ? 0 : 1;
  cut->unit_prop_lit = 0;
  return true;
}

// H78 exact CV1[5] theorem checks (works even on PARTIAL cv5 bits!).
// Returns SHAMAN_FIBER_UNSAT_CUT / SHAMAN_FIBER_DROP if violated, else PASS.
ShamanFiberStatus check_cv5_exact_theorems(const H78Ctx *ctx, const uint32_t *km,
                                           const uint32_t *vb, ShamanCutOut *cut) {
  if (ctx->mode != MODE_4MASK) return SHAMAN_FIBER_PASS;
  int wi = ctx->cv_idx[5];
  uint32_t k5 = (wi >= 0) ? km[wi] : 0xFFFFFFFFu;
  uint32_t v5 = (wi >= 0) ? vb[wi] : ctx->base_cv[5];
  bool alg = ctx->exact_cv5_alg && (wi >= 0) &&
             (ctx->words[wi].role == (uint32_t)SHAMAN_TRUNK_ROLE_CUT);

  // 1) H78 mask15 (strictly from R0_Col G1 per H89): emit 1-literal unit cut!
  uint32_t bad_mask15 = (k5 & H78_CV5_MASK15) & (v5 ^ H78_CV5_VAL15);
  if (bad_mask15 != 0u) {
    int b = __builtin_ctz(bad_mask15);
    if (wi >= 0 && emit_single_word_cut(ctx, wi, (1u << b), km, vb, alg, cut)) {
      return alg ? SHAMAN_FIBER_UNSAT_CUT : SHAMAN_FIBER_DROP;
    }
  }

  // 2) H78/H89 G4/R1 exact theorems inside G1-gauge-free bits (0x9d80e188):
  if (ctx->use_h89_g1_g4) {
    // (a) b14 ^ b15 == 1 (exact 2-literal clause).
    if (((k5 >> 14) & 3u) == 3u) {
      if ((((v5 >> 15) ^ (v5 >> 14)) & 1u) == 0u) {
        if (wi >= 0 && emit_single_word_cut(ctx, wi, (1u << 14) | (1u << 15), km, vb, alg, cut)) {
          return alg ? SHAMAN_FIBER_UNSAT_CUT : SHAMAN_FIBER_DROP;
        }
      }
    }
    // (b) !(b8 & b23 & b30) (exact 3-literal clause).
    constexpr uint32_t m_8_23_30 = (1u << 8) | (1u << 23) | (1u << 30);
    if ((k5 & m_8_23_30) == m_8_23_30 && (v5 & m_8_23_30) == m_8_23_30) {
      if (wi >= 0 && emit_single_word_cut(ctx, wi, m_8_23_30, km, vb, alg, cut)) {
        return alg ? SHAMAN_FIBER_UNSAT_CUT : SHAMAN_FIBER_DROP;
      }
    }
    // (c) !(b6 & b7 & ~b17) (exact 3-literal clause).
    constexpr uint32_t m_6_7_17 = (1u << 6) | (1u << 7) | (1u << 17);
    constexpr uint32_t val_6_7_n17 = (1u << 6) | (1u << 7);
    if ((k5 & m_6_7_17) == m_6_7_17 && (v5 & m_6_7_17) == val_6_7_n17) {
      if (wi >= 0 && emit_single_word_cut(ctx, wi, m_6_7_17, km, vb, alg, cut)) {
        return alg ? SHAMAN_FIBER_UNSAT_CUT : SHAMAN_FIBER_DROP;
      }
    }
  }
  return SHAMAN_FIBER_PASS;
}

// H16b Mode 2 m[3] 30/32-bit lock check (works on partial m[3] bits!).
ShamanFiberStatus check_0fff_m3_lock(const H78Ctx *ctx, const uint32_t *km,
                                     const uint32_t *vb, ShamanCutOut *cut) {
  if (ctx->mode != MODE_0FFF_1001 || !ctx->use_m3_lock) return SHAMAN_FIBER_PASS;
  uint32_t cv5 = 0u;
  if (!word_complete(ctx, km, ctx->cv_idx[5], ctx->base_cv[5], cv5, vb)) {
    return SHAMAN_FIBER_PASS;
  }
  if (cv5 != B3_IV[5]) return SHAMAN_FIBER_PASS;
  int m3i = ctx->m_idx[3];
  if (m3i < 0) return SHAMAN_FIBER_PASS;
  uint32_t bad = (km[m3i] & H16B_M3_LOCK_MASK) & (vb[m3i] ^ H16B_M3_LOCK_VAL);
  if (bad != 0u) {
    // Emit a compact 1-literal (or cv5+m3bit if cv5 is free) forgettable diversity kick!
    int b = __builtin_ctz(bad);
    if (ctx->cv_idx[5] < 0) {
      if (emit_single_word_cut(ctx, m3i, (1u << b), km, vb, false, cut)) {
        return SHAMAN_FIBER_DROP;
      }
    } else {
      int ci5 = ctx->cv_idx[5];
      if (cut && cut->cap >= 33u) {
        uint32_t n = 0;
        for (int j = 0; j < 32; j++) {
          int32_t v = ctx->words[ci5].vars[j];
          if (v > 0 && ((km[ci5] >> j) & 1u)) {
            cut->lits[n++] = ((vb[ci5] >> j) & 1u) ? -v : v;
          }
        }
        int32_t vm = ctx->words[m3i].vars[b];
        if (vm > 0 && ((km[m3i] >> b) & 1u)) {
          cut->lits[n++] = ((vb[m3i] >> b) & 1u) ? -vm : vm;
          cut->len = n;
          cut->kind = SHAMAN_CUT_DIVERSITY_KICK;
          cut->is_forgettable = 1;
          cut->unit_prop_lit = 0;
          return SHAMAN_FIBER_DROP;
        }
      }
    }
  }
  return SHAMAN_FIBER_PASS;
}

inline bool a1_allowed_4mask(uint32_t a1, uint32_t pair_filter) {
  uint32_t lim = (pair_filter > 8u) ? 8u : pair_filter;
  for (uint32_t i = 0; i < lim; i++) {
    if (H78_PAIRS[i].a1 == a1) return true;
  }
  return false;
}

inline bool pair_allowed_4mask(uint32_t a1, uint32_t a2, uint32_t pair_filter) {
  uint32_t lim = (pair_filter > 8u) ? 8u : pair_filter;
  for (uint32_t i = 0; i < lim; i++) {
    if (H78_PAIRS[i].a1 == a1 && H78_PAIRS[i].a2 == a2) return true;
  }
  return false;
}

// Helper: emit a compact falsified diversity kick over complete cv1/cv5 (if trunk)
// plus the low k contiguous bits of m_wi.
bool emit_prefix_kick(const H78Ctx *ctx, int m_wi, int k, bool include_m2,
                      const uint32_t *km, const uint32_t *vb, ShamanCutOut *cut) {
  if (!cut || m_wi < 0 || k <= 0 || k > 32) return false;
  uint32_t n = 0;
  auto push_word_all = [&](int wi) -> bool {
    if (wi < 0) return true;
    for (int b = 0; b < 32; b++) {
      int32_t v = ctx->words[wi].vars[b];
      if (v <= 0 || ((km[wi] >> b) & 1u) == 0u) continue;
      if (n >= cut->cap) return false;
      cut->lits[n++] = ((vb[wi] >> b) & 1u) ? -v : v;
    }
    return true;
  };
  if (!push_word_all(ctx->cv_idx[1]) || !push_word_all(ctx->cv_idx[5])) return false;
  if (include_m2 && !push_word_all(ctx->m_idx[2])) return false;
  for (int b = 0; b < k; b++) {
    int32_t v = ctx->words[m_wi].vars[b];
    if (v <= 0 || ((km[m_wi] >> b) & 1u) == 0u) return false;
    if (n >= cut->cap) return false;
    cut->lits[n++] = ((vb[m_wi] >> b) & 1u) ? -v : v;
  }
  if (n == 0) return false;
  cut->len = n;
  cut->kind = SHAMAN_CUT_DIVERSITY_KICK;
  cut->is_forgettable = 1;
  cut->unit_prop_lit = 0;
  return true;
}

// Check R0_Col G1 (progressive LSB prefix on m[2] and m[3], m[2] alone, then full (m[2], m[3])).
ShamanFiberStatus check_r0_col_g1(const H78Ctx *ctx, const uint32_t *km,
                                  const uint32_t *vb, ShamanCutOut *cut) {
  uint32_t cv1 = 0u, cv5 = 0u, m2 = 0u;
  if (!word_complete(ctx, km, ctx->cv_idx[1], ctx->base_cv[1], cv1, vb)) return SHAMAN_FIBER_PASS;
  if (!word_complete(ctx, km, ctx->cv_idx[5], ctx->base_cv[5], cv5, vb)) return SHAMAN_FIBER_PASS;

  // Progressive LSB prefix check on m[2] (for pair_filter=8, all 10 LSBs a1&0x3ff==0x3f0 are fixed!).
  if (ctx->mode == MODE_4MASK && ctx->use_m2_a1_kick && ctx->pair_filter > 0u && ctx->m_idx[2] >= 0) {
    int m2i = ctx->m_idx[2];
    uint32_t km2 = km[m2i];
    if (km2 != 0xFFFFFFFFu && (km2 & 1u) != 0u) {
      int k = __builtin_ctz(~km2);  // contiguous assigned LSBs [0..k-1]
      uint32_t mask_k = (k >= 32) ? 0xFFFFFFFFu : ((1u << k) - 1u);
      uint32_t a1_lo = (cv1 + cv5 + vb[m2i]) & mask_k;
      uint32_t lim = (ctx->pair_filter > 8u) ? 8u : ctx->pair_filter;
      bool any_ok = false;
      for (uint32_t i = 0; i < lim; i++) {
        if ((H78_PAIRS[i].a1 & mask_k) == a1_lo) { any_ok = true; break; }
      }
      if (!any_ok && emit_prefix_kick(ctx, m2i, k, false, km, vb, cut)) {
        return SHAMAN_FIBER_DROP;
      }
    }
  }

  if (!word_complete(ctx, km, ctx->m_idx[2], ctx->base_m[2], m2, vb)) return SHAMAN_FIBER_PASS;

  const DmVec dm = mode_dm(ctx->mode);
  const uint32_t m2B = m2 + dm.dm2;
  const uint32_t a1A = cv1 + cv5 + m2;
  const uint32_t d1A = ror32(a1A, 16);
  const uint32_t c1A = B3_IV[1] + d1A;
  const uint32_t b1A = ror32(cv5 ^ c1A, 12);

  const uint32_t a1B = cv1 + cv5 + m2B;
  const uint32_t d1B = ror32(a1B, 16);
  const uint32_t c1B = B3_IV[1] + d1B;
  const uint32_t b1B = ror32(cv5 ^ c1B, 12);

  const int idx_m2[3] = {ctx->cv_idx[1], ctx->cv_idx[5], ctx->m_idx[2]};
  if (ctx->mode == MODE_4MASK) {
    // Check m[2]-only H78 filters (c1_dm, b1_dm, and distinct a1 set).
    if (ctx->use_r0_g1_inv) {
      if ((uint32_t)(c1B - c1A) != 0x1DCF1DD1u ||
          (((uint32_t)(b1B - b1A)) & 0x87FFFFBFu) != 0x8551D98Fu) {
        if (emit_multi_word_cut(ctx, idx_m2, 3, km, vb, false, cut)) return SHAMAN_FIBER_DROP;
      }
    }
    if (ctx->use_m2_a1_kick && ctx->pair_filter > 0u && !a1_allowed_4mask(a1A, ctx->pair_filter)) {
      if (emit_multi_word_cut(ctx, idx_m2, 3, km, vb, false, cut)) return SHAMAN_FIBER_DROP;
    }
  } else {
    // Mode 2 (0fff_1001): c1_dm == 0x0fff0fff (15/15) + optional IV5 a1 lock.
    if (ctx->use_0fff_g1_dm && (uint32_t)(c1B - c1A) != H16B_G1_C1_DM) {
      if (emit_multi_word_cut(ctx, idx_m2, 3, km, vb, false, cut)) return SHAMAN_FIBER_DROP;
    }
    if (ctx->use_g1_iv5_lock && cv5 == B3_IV[5] &&
        (a1A != H16B_IV5_A1 || (uint32_t)(b1B - b1A) != H16B_IV5_B1_DM)) {
      if (emit_multi_word_cut(ctx, idx_m2, 3, km, vb, false, cut)) return SHAMAN_FIBER_DROP;
    }
  }

  // Progressive LSB prefix check on m[3] given complete (cv1, cv5, m2).
  if (ctx->mode == MODE_4MASK && ctx->pair_filter > 0u && ctx->m_idx[3] >= 0) {
    int m3i = ctx->m_idx[3];
    uint32_t km3 = km[m3i];
    if (km3 != 0xFFFFFFFFu && (km3 & 1u) != 0u) {
      int k = __builtin_ctz(~km3);
      uint32_t mask_k = (k >= 32) ? 0xFFFFFFFFu : ((1u << k) - 1u);
      uint32_t a2_lo = (a1A + b1A + vb[m3i]) & mask_k;
      uint32_t lim = (ctx->pair_filter > 8u) ? 8u : ctx->pair_filter;
      bool any_ok = false;
      for (uint32_t i = 0; i < lim; i++) {
        if (H78_PAIRS[i].a1 == a1A && (H78_PAIRS[i].a2 & mask_k) == a2_lo) { any_ok = true; break; }
      }
      if (!any_ok && emit_prefix_kick(ctx, m3i, k, true, km, vb, cut)) {
        return SHAMAN_FIBER_DROP;
      }
    }
  }

  // Full R0_Col G1 check once m[3] is complete.
  uint32_t m3 = 0u;
  if (!word_complete(ctx, km, ctx->m_idx[3], ctx->base_m[3], m3, vb)) return SHAMAN_FIBER_PASS;
  const GTrace tA = g_step(cv1, cv5, B3_IV[1], 0u, m2, m3);
  const GTrace tB = g_step(cv1, cv5, B3_IV[1], 0u, m2B, m3 + dm.dm3);
  const int idx_g1[4] = {ctx->cv_idx[1], ctx->cv_idx[5], ctx->m_idx[2], ctx->m_idx[3]};

  // Exact zero-diff c2 constraint in R0_Col G1 (100% mathematically required by skeleton!).
  if (tA.c2 != tB.c2) {
    bool alg = ctx->exact_g1_c2_alg;
    if (emit_multi_word_cut(ctx, idx_g1, 4, km, vb, alg, cut)) {
      return (cut->kind == SHAMAN_CUT_ALGEBRAIC) ? SHAMAN_FIBER_UNSAT_CUT : SHAMAN_FIBER_DROP;
    }
  }

  if (ctx->mode == MODE_4MASK) {
    if (ctx->use_r0_g1_inv && !h78_g1_invariants_ok(tA, tB)) {
      if (emit_multi_word_cut(ctx, idx_g1, 4, km, vb, false, cut)) return SHAMAN_FIBER_DROP;
    }
    if (ctx->pair_filter > 0u && !pair_allowed_4mask(tA.a1, tA.a2, ctx->pair_filter)) {
      if (emit_multi_word_cut(ctx, idx_g1, 4, km, vb, false, cut)) return SHAMAN_FIBER_DROP;
    }
  } else {
    if (ctx->use_0fff_g1_dm && (uint32_t)(tB.d2 - tA.d2) != H16B_G1_D2_DM) {
      if (emit_multi_word_cut(ctx, idx_g1, 4, km, vb, false, cut)) return SHAMAN_FIBER_DROP;
    }
    if (ctx->use_g1_iv5_lock && cv5 == B3_IV[5] &&
        ((tA.a2 & H16B_IV5_A2_MASK) != H16B_IV5_A2_VAL ||
         (tA.d2 ^ tB.d2) != H16B_IV5_D2_DX)) {
      if (emit_multi_word_cut(ctx, idx_g1, 4, km, vb, false, cut)) return SHAMAN_FIBER_DROP;
    }
  }
  return SHAMAN_FIBER_PASS;
}

// Check R0_Diag G2 pre-m13: because a1_G2 and a2_G2 carry zero differential,
// b1_G2_B - b1_G2_A MUST equal -dm[13] independently of m[13]!
ShamanFiberStatus check_r0_diag_g2(const H78Ctx *ctx, const uint32_t *km,
                                   const uint32_t *vb, ShamanCutOut *cut) {
  if (!ctx->use_r0_diag_g2) return SHAMAN_FIBER_PASS;
  uint32_t cv[8], mA[16];
  for (int i = 0; i < 8; i++) {
    if (!word_complete(ctx, km, ctx->cv_idx[i], ctx->base_cv[i], cv[i], vb)) return SHAMAN_FIBER_PASS;
  }
  for (int i = 0; i < 8; i++) {
    if (!word_complete(ctx, km, ctx->m_idx[i], ctx->base_m[i], mA[i], vb)) return SHAMAN_FIBER_PASS;
  }
  uint32_t m12 = 0u;
  if (!word_complete(ctx, km, ctx->m_idx[12], ctx->base_m[12], m12, vb)) return SHAMAN_FIBER_PASS;

  const DmVec dm = mode_dm(ctx->mode);
  uint32_t mB[16]{};
  for (int i = 0; i < 8; i++) mB[i] = mA[i];
  mB[2] += dm.dm2;
  mB[3] += dm.dm3;

  uint32_t vA[16] = {
      cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
      B3_IV[0], B3_IV[1], B3_IV[2], B3_IV[3], 0u, 0u, 64u, ctx->flags
  };
  uint32_t vB[16];
  std::memcpy(vB, vA, sizeof(vA));
  for (int k = 0; k < 4; k++) {
    g_call(vA, B3_GS[k][0], B3_GS[k][1], B3_GS[k][2], B3_GS[k][3],
           mA[B3_GS[k][4]], mA[B3_GS[k][5]]);
    g_call(vB, B3_GS[k][0], B3_GS[k][1], B3_GS[k][2], B3_GS[k][3],
           mB[B3_GS[k][4]], mB[B3_GS[k][5]]);
  }
  // R0_Diag G2 uses (s[2], s[7], s[8], s[13], m[12], m[13]) directly after R0_Col!
  const uint32_t a1A = vA[2] + vA[7] + m12;
  const uint32_t d1A = ror32(vA[13] ^ a1A, 16);
  const uint32_t c1A = vA[8] + d1A;
  const uint32_t b1A = ror32(vA[7] ^ c1A, 12);

  const uint32_t a1B = vB[2] + vB[7] + m12;
  const uint32_t d1B = ror32(vB[13] ^ a1B, 16);
  const uint32_t c1B = vB[8] + d1B;
  const uint32_t b1B = ror32(vB[7] ^ c1B, 12);

  const uint32_t need_b1_dm = (uint32_t)(0u - dm.dm13);
  if (a1A != a1B || (uint32_t)(b1B - b1A) != need_b1_dm) {
    // Only the 17 word indices contributing to (s2, s7, s8, s13, m12):
    const int idxs[17] = {
        ctx->cv_idx[0], ctx->cv_idx[1], ctx->cv_idx[2], ctx->cv_idx[3],
        ctx->cv_idx[4], ctx->cv_idx[5], ctx->cv_idx[6], ctx->cv_idx[7],
        ctx->m_idx[0], ctx->m_idx[1], ctx->m_idx[2], ctx->m_idx[3],
        ctx->m_idx[4], ctx->m_idx[5], ctx->m_idx[6], ctx->m_idx[7],
        ctx->m_idx[12]
    };
    if (emit_multi_word_cut(ctx, idxs, 17, km, vb, false, cut)) return SHAMAN_FIBER_DROP;
  }
  return SHAMAN_FIBER_PASS;
}

void *h78_init(const ShamanTrunkSchema *schema, const char *plugin_args) {
  if (!schema || schema->n_words > SHAMAN_FIBER_MAX_TRUNK_WORDS) return nullptr;
  auto *ctx = new H78Ctx();
  for (int i = 0; i < 8; i++) {
    ctx->cv_idx[i] = -1;
    ctx->base_cv[i] = B3_IV[i];
  }
  for (int i = 0; i < 16; i++) {
    ctx->m_idx[i] = -1;
    ctx->base_m[i] = 0u;
  }

  // Mode selection (meta then plugin_args override).
  std::string mode_s = get_meta(schema, "mode");
  std::string mode_arg;
  if (find_arg_val(plugin_args, "mode", mode_arg)) mode_s = mode_arg;
  if (mode_s.empty() || mode_s == "4mask") {
    ctx->mode = MODE_4MASK;
    ctx->flags = 10u;
  } else if (mode_s == "0fff_1001") {
    ctx->mode = MODE_0FFF_1001;
    ctx->flags = 11u;
  } else {
    std::fprintf(stderr, "fiber_blake3_r3_h78: unknown mode '%s' (expected 4mask or 0fff_1001)\n",
                 mode_s.c_str());
    delete ctx;
    return nullptr;
  }

  // Map trunk words.
  ctx->n_words = schema->n_words;
  for (uint32_t w = 0; w < schema->n_words; w++) {
    ctx->words[w] = schema->words[w];
    const char *nm = schema->words[w].name ? schema->words[w].name : "";
    for (int i = 0; i < 8; i++) {
      char buf[16];
      snprintf(buf, sizeof buf, "cv%d", i);
      if (std::strcmp(nm, buf) == 0) ctx->cv_idx[i] = (int)w;
    }
    for (int i = 0; i < 16; i++) {
      char buf[16];
      snprintf(buf, sizeof buf, "m%d", i);
      if (std::strcmp(nm, buf) == 0) ctx->m_idx[i] = (int)w;
    }
  }

  // Base constants from c fiber_meta.
  for (int i = 0; i < 8; i++) {
    char key[16];
    snprintf(key, sizeof key, "cv%d", i);
    std::string s = get_meta(schema, key);
    if (!s.empty()) {
      uint64_t v = 0;
      if (!parse_u64_strict(s, v) || v > 0xFFFFFFFFULL) { delete ctx; return nullptr; }
      ctx->base_cv[i] = (uint32_t)v;
      ctx->cv_in_meta[i] = true;
    }
  }
  for (int i = 0; i < 16; i++) {
    char key[16];
    snprintf(key, sizeof key, "m%d", i);
    std::string s = get_meta(schema, key);
    if (!s.empty()) {
      uint64_t v = 0;
      if (!parse_u64_strict(s, v) || v > 0xFFFFFFFFULL) { delete ctx; return nullptr; }
      ctx->base_m[i] = (uint32_t)v;
      ctx->m_in_meta[i] = true;
    }
  }

  std::string fl = get_meta(schema, "flags");
  if (!fl.empty()) {
    uint64_t v = 0;
    if (!parse_u64_strict(fl, v) || v > 0xFFFFFFFFULL) { delete ctx; return nullptr; }
    ctx->flags = (uint32_t)v;
  }
  std::string ct = get_meta(schema, "cv0_tgt");
  if (!ct.empty()) {
    uint64_t v = 0;
    if (!parse_u64_strict(ct, v) || v > 0xFFFFFFFFULL) { delete ctx; return nullptr; }
    ctx->cv0_tgt = (uint32_t)v;
    ctx->require_cv0_tgt = true;
  }
  std::string ul = get_meta(schema, "u10_lo");
  if (!ul.empty()) {
    uint64_t v = 0;
    if (!parse_u64_strict(ul, v) || v > 0xFFFFFFFFULL) { delete ctx; return nullptr; }
    ctx->u10_lo = (uint32_t)v;
    ctx->has_u10_lo = true;
  }
  std::string us = get_meta(schema, "u10_span");
  if (!us.empty()) {
    uint64_t v = 0;
    if (!parse_u64_strict(us, v) || v == 0 || v > 0x100000000ULL) { delete ctx; return nullptr; }
    ctx->u10_span64 = v;
    ctx->has_u10_span = true;
  }

  // Parse plugin_args strictly.
  bool pres = false;
  uint32_t tmp32 = 0;
  uint64_t tmp64 = 0;
  auto bad_arg = [&](const char *k) -> void * {
    std::fprintf(stderr, "fiber_blake3_r3_h78: invalid arg '%s'\n", k);
    delete ctx;
    return nullptr;
  };
  if (!parse_arg_u32_strict(plugin_args, "flags", tmp32, pres)) return bad_arg("flags");
  if (pres) ctx->flags = tmp32;
  if (!parse_arg_u32_strict(plugin_args, "pair_filter", tmp32, pres)) return bad_arg("pair_filter");
  if (pres) {
    if (tmp32 != 0u && tmp32 != 1u && tmp32 != 2u && tmp32 != 8u) return bad_arg("pair_filter");
    ctx->pair_filter = tmp32;
  }
  if (!parse_arg_u32_strict(plugin_args, "exact_cv5_alg", tmp32, pres)) return bad_arg("exact_cv5_alg");
  if (pres) ctx->exact_cv5_alg = (tmp32 != 0u);
  if (!parse_arg_u32_strict(plugin_args, "exact_g1_c2_alg", tmp32, pres)) return bad_arg("exact_g1_c2_alg");
  if (pres) ctx->exact_g1_c2_alg = (tmp32 != 0u);
  if (!parse_arg_u32_strict(plugin_args, "use_h89_g1_g4", tmp32, pres)) return bad_arg("use_h89_g1_g4");
  if (pres) ctx->use_h89_g1_g4 = (tmp32 != 0u);
  if (!parse_arg_u32_strict(plugin_args, "use_m3_lock", tmp32, pres)) return bad_arg("use_m3_lock");
  if (pres) ctx->use_m3_lock = (tmp32 != 0u);
  if (!parse_arg_u32_strict(plugin_args, "use_g1_iv5_lock", tmp32, pres)) return bad_arg("use_g1_iv5_lock");
  if (pres) ctx->use_g1_iv5_lock = (tmp32 != 0u);
  if (!parse_arg_u32_strict(plugin_args, "use_0fff_g1_dm", tmp32, pres)) return bad_arg("use_0fff_g1_dm");
  if (pres) ctx->use_0fff_g1_dm = (tmp32 != 0u);
  if (!parse_arg_u32_strict(plugin_args, "use_r0_diag_g2", tmp32, pres)) return bad_arg("use_r0_diag_g2");
  if (pres) ctx->use_r0_diag_g2 = (tmp32 != 0u);
  if (!parse_arg_u32_strict(plugin_args, "use_m2_a1_kick", tmp32, pres)) return bad_arg("use_m2_a1_kick");
  if (pres) ctx->use_m2_a1_kick = (tmp32 != 0u);
  if (!parse_arg_u32_strict(plugin_args, "use_r0_g1_inv", tmp32, pres)) return bad_arg("use_r0_g1_inv");
  if (pres) ctx->use_r0_g1_inv = (tmp32 != 0u);
  if (!parse_arg_u32_strict(plugin_args, "promote_on_g1", tmp32, pres)) return bad_arg("promote_on_g1");
  if (pres) ctx->promote_on_g1 = (tmp32 != 0u);
  if (!parse_arg_u32_strict(plugin_args, "max_cut_lits", tmp32, pres)) return bad_arg("max_cut_lits");
  if (pres) {
    if (tmp32 == 0u || tmp32 > SHAMAN_FIBER_MAX_CUT_LITS_HARD_CAP) return bad_arg("max_cut_lits");
    ctx->max_cut_lits = tmp32;
  }
  if (!parse_arg_u32_strict(plugin_args, "t2_probe", tmp32, pres)) return bad_arg("t2_probe");
  if (pres) ctx->t2_probe = tmp32;
  if (!parse_arg_u32_strict(plugin_args, "cv0_tgt", tmp32, pres)) return bad_arg("cv0_tgt");
  if (pres) { ctx->cv0_tgt = tmp32; ctx->require_cv0_tgt = true; }
  if (!parse_arg_u32_strict(plugin_args, "u10_lo", tmp32, pres)) return bad_arg("u10_lo");
  if (pres) { ctx->u10_lo = tmp32; ctx->has_u10_lo = true; }
  if (!parse_arg_u64_strict(plugin_args, "u10_span", tmp64, pres)) return bad_arg("u10_span");
  if (pres) {
    if (tmp64 == 0 || tmp64 > 0x100000000ULL) return bad_arg("u10_span");
    ctx->u10_span64 = tmp64;
    ctx->has_u10_span = true;
  }
  if (!parse_arg_u32_strict(plugin_args, "strict_exact_only", tmp32, pres)) return bad_arg("strict_exact_only");
  if (pres && tmp32 != 0u) {
    ctx->pair_filter = 0u;
    ctx->use_m2_a1_kick = false;
    ctx->use_r0_g1_inv = false;
    ctx->use_m3_lock = false;
    ctx->use_g1_iv5_lock = false;
    ctx->use_0fff_g1_dm = false;
  }
  ctx->all_words_bound = true;
  for (int i = 0; i < 8; i++) {
    if (ctx->cv_idx[i] < 0 && !ctx->cv_in_meta[i]) ctx->all_words_bound = false;
  }
  for (int i = 0; i < 16; i++) {
    if (ctx->m_idx[i] < 0 && !ctx->m_in_meta[i]) ctx->all_words_bound = false;
  }
  return ctx;
}

int h78_kat_selftest(void *vctx) {
  (void)vctx;
  // KAT 1: BLAKE3 3-round compression determinism & sensitivity.
  uint32_t m_seq[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
  uint32_t m_flip[16];
  std::memcpy(m_flip, m_seq, sizeof(m_seq));
  m_flip[1] ^= 1u;
  uint32_t s0[16], s1[16];
  compress_r3_full(B3_IV, m_seq, 11u, s0);
  compress_r3_full(B3_IV, m_flip, 11u, s1);
  if (std::memcmp(s0, s1, sizeof(s0)) == 0) return 1;

  // KAT 2: Mode 1 4mask — fresh H70 free-CV witness h70_s2_d10 (ZERO @omergoldz reuse!).
  static const uint32_t k_cv[8] = {
      0x843F167Eu, 0x322997FDu, 0x6805EE51u, 0x418386F9u,
      0x571B54EEu, 0x882B598Au, 0x9F9A1AC6u, 0xB39AB3E4u
  };
  static const uint32_t k_mA[16] = {
      0x4EF092E0u, 0x59FBF2B2u, 0x3781F669u, 0xF194FDD9u,
      0x23316BF7u, 0xA4C3A899u, 0xDF6D7320u, 0x3E5B95B1u,
      0x3C9C0ACEu, 0x79D7932Cu, 0x322BC987u, 0x4848674Au,
      0xDA0C4D03u, 0xF454BD82u, 0x80B2628Bu, 0x60794965u
  };
  const DmVec dm4 = mode_dm(MODE_4MASK);
  uint32_t k_mB[16];
  apply_dm(k_mA, dm4, k_mB);
  compress_r3_full(k_cv, k_mA, 10u, s0);
  compress_r3_full(k_cv, k_mB, 10u, s1);
  if (std::memcmp(s0, s1, sizeof(s0)) != 0) return 2;

  // Verify H78 closed-form (m[2], m[3]) round-trip + CV1[5] theorems + H89 gauge-free split.
  uint32_t rec_m2 = 0u, rec_m3 = 0u;
  closed_form_m2_m3(k_cv[1], k_cv[5], H78_PAIRS[0].a1, H78_PAIRS[0].a2, rec_m2, rec_m3);
  if (rec_m2 != k_mA[2] || rec_m3 != k_mA[3]) return 3;
  if (h78_cv5_fertility_score(k_cv[5]) <= 0.0) return 4;
  if ((H89_G1_FREE_CV5_MASK & H78_CV5_MASK15) != 0u) return 5;

  // Verify H89 G1-gauge invariance on all 12 bits of 0x9d80e188 (with compensating m2, m3).
  GTrace gA0 = g_step(k_cv[1], k_cv[5], B3_IV[1], 0u, k_mA[2], k_mA[3]);
  GTrace gB0 = g_step(k_cv[1], k_cv[5], B3_IV[1], 0u, k_mB[2], k_mB[3]);
  if (!h78_g1_invariants_ok(gA0, gB0)) return 6;
  for (int b = 0; b < 32; b++) {
    if (((H89_G1_FREE_CV5_MASK >> b) & 1u) == 0u) continue;
    uint32_t cv5_p = k_cv[5] ^ (1u << b);
    uint32_t sh2 = k_cv[5] - cv5_p;
    uint32_t a1p = k_cv[1] + cv5_p + (k_mA[2] + sh2);
    uint32_t d1p = ror32(a1p, 16);
    uint32_t c1p = B3_IV[1] + d1p;
    uint32_t b1p = ror32(cv5_p ^ c1p, 12);
    uint32_t sh3 = (gA0.a1 + gA0.b1) - (a1p + b1p);
    GTrace gAp = g_step(k_cv[1], cv5_p, B3_IV[1], 0u, k_mA[2] + sh2, k_mA[3] + sh3);
    GTrace gBp = g_step(k_cv[1], cv5_p, B3_IV[1], 0u, k_mB[2] + sh2, k_mB[3] + sh3);
    if ((uint32_t)(gBp.a2 - gAp.a2) != (uint32_t)(gB0.a2 - gA0.a2) ||
        (uint32_t)(gBp.b2 - gAp.b2) != (uint32_t)(gB0.b2 - gA0.b2) ||
        (uint32_t)(gBp.c2 - gAp.c2) != (uint32_t)(gB0.c2 - gA0.c2) ||
        (uint32_t)(gBp.d2 - gAp.d2) != (uint32_t)(gB0.d2 - gA0.d2)) {
      return 7;
    }
  }

  // KAT 3: Mode 1 half-round differential invariants + sensitivity check.
  HalfRoundDiffs d4 = trace_r3_diffs(k_cv, k_mA, 10u, dm4);
  if (!d4.full_collision || d4.r0_diag_v5_dx != 0x110F2F80u ||
      d4.r0_diag_v7_dm != 0x00001DD0u || d4.r1_col_u5_dx != 0xE5F00221u ||
      d4.r1_diag_w0_dx != 0x22100000u || d4.r1_diag_w10_dx != 0x22100000u ||
      d4.r2_col_z2_dx != 0x22300000u) {
    return 8;
  }
  uint32_t m_bad[16];
  std::memcpy(m_bad, k_mA, sizeof(m_bad));
  m_bad[1] ^= 0x00010000u;
  if (trace_r3_diffs(k_cv, m_bad, 10u, dm4).full_collision) return 9;

  // KAT 4: Mode 2 0fff_1001 — H16b 128/256-bit IV[4,5,6,7] flags=11 witness.
  static const uint32_t o_cv[8] = {
      0x7D0715CAu, 0x877D235Du, 0xB75295FFu, 0x65C5DBA7u,
      0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
  };
  static const uint32_t o_mA[16] = {
      0x690E4F1Du, 0xEE369533u, 0xDDF8F359u, 0x078065EDu,
      0x2D609189u, 0x61D75692u, 0xEBAF451Fu, 0x31B4D20Du,
      0x14B4B362u, 0xF1495A28u, 0x3C04BC81u, 0x1BA03ED4u,
      0xD7C9A904u, 0x4D27B3E3u, 0xDC9EFBF4u, 0x3C427ED6u
  };
  const DmVec dm0f = mode_dm(MODE_0FFF_1001);
  if ((o_mA[3] & H16B_M3_LOCK_MASK) != H16B_M3_LOCK_VAL) return 10;
  HalfRoundDiffs d0f = trace_r3_diffs(o_cv, o_mA, 11u, dm0f);
  if (!d0f.full_collision || d0f.r0_col_c2_xor != 0u ||
      d0f.r0_diag_v7_dm != 0x00000FFFu ||
      d0f.r1_diag_w0_dm != H16B_W0_DM ||
      d0f.r1_diag_w10_dp != H16B_W10_DP ||
      d0f.r2_col_z2_dx != H16B_Z2_DX ||
      d0f.r2_col_z2_dm != H16B_Z2_DM) {
    return 11;
  }
  GTrace oG1A = g_step(o_cv[1], o_cv[5], B3_IV[1], 0u, o_mA[2], o_mA[3]);
  GTrace oG1B = g_step(o_cv[1], o_cv[5], B3_IV[1], 0u, o_mA[2] + dm0f.dm2, o_mA[3] + dm0f.dm3);
  if (oG1A.a1 != H16B_IV5_A1 || (oG1A.a2 & H16B_IV5_A2_MASK) != H16B_IV5_A2_VAL ||
      (uint32_t)(oG1B.c1 - oG1A.c1) != H16B_G1_C1_DM ||
      (uint32_t)(oG1B.d2 - oG1A.d2) != H16B_G1_D2_DM) {
    return 12;
  }

  // KAT 5: cv0 + m0 = const slide bijection & 128-bit hash sensitivity.
  SlideInvariants inv = compute_slide_invariants(k_cv, k_mA, 10u, dm4);
  uint32_t rm0 = 0u, rcv0 = 0u;
  recover_m0_cv0(inv, inv.true_u10, rm0, rcv0);
  if (rm0 != k_mA[0] || rcv0 != k_cv[0] || !g4_pass_scalar(inv, inv.true_u10, dm4.dm3)) return 13;
  uint64_t h1l = 0, h1h = 0, h2l = 0, h2h = 0;
  hash_trunk_128(MODE_4MASK, 10u, k_cv, k_mA, false, h1l, h1h);
  hash_trunk_128(MODE_4MASK, 10u, k_cv, m_bad, false, h2l, h2h);
  if (h1l == h2l && h1h == h2h) return 14;

  return 0;
}

ShamanFiberStatus h78_tier0(void *vctx, const ShamanTrunkState *st, ShamanCutOut *cut) {
  auto *ctx = static_cast<H78Ctx *>(vctx);
  if (!ctx || !st || !cut) return SHAMAN_FIBER_PASS;
  ctx->t0_calls.fetch_add(1, std::memory_order_relaxed);

  // NOTE: FiberEngine::invoke_tier0() only consumes a returned cut/kick when
  // status == SHAMAN_FIBER_UNSAT_CUT && cut->len > 0. Heuristic kicks keep
  // cut->kind = SHAMAN_CUT_DIVERSITY_KICK and cut->is_forgettable = 1 so the
  // engine strictly treats them as forgettable kicks and downgrades UNSAT->UNKNOWN.
  auto finish_cut = [&](ShamanFiberStatus r) -> ShamanFiberStatus {
    if (r != SHAMAN_FIBER_PASS && cut->len > 0) {
      ctx->t0_cuts.fetch_add(1, std::memory_order_relaxed);
      return SHAMAN_FIBER_UNSAT_CUT;
    }
    return SHAMAN_FIBER_PASS;
  };

  ShamanFiberStatus r = check_cv5_exact_theorems(ctx, st->known_mask, st->val_bits, cut);
  if (r != SHAMAN_FIBER_PASS) return finish_cut(r);
  r = check_0fff_m3_lock(ctx, st->known_mask, st->val_bits, cut);
  if (r != SHAMAN_FIBER_PASS) return finish_cut(r);
  r = check_r0_col_g1(ctx, st->known_mask, st->val_bits, cut);
  if (r != SHAMAN_FIBER_PASS) return finish_cut(r);
  r = check_r0_diag_g2(ctx, st->known_mask, st->val_bits, cut);
  if (r != SHAMAN_FIBER_PASS) return finish_cut(r);
  return SHAMAN_FIBER_PASS;
}

static bool write_win_json(char *buf, size_t cap, const char *stage, PluginMode mode,
                           uint32_t flags, const uint32_t cv[8], const uint32_t mA[16],
                           const DmVec &dm) {
  if (!buf || cap == 0) return false;
  uint32_t mB[16];
  apply_dm(mA, dm, mB);
  int n = snprintf(
      buf, cap,
      "{\"stage\":\"%s\",\"mode\":\"%s\",\"flags\":%u,\"verified\":true,"
      "\"cv\":[\"0x%08x\",\"0x%08x\",\"0x%08x\",\"0x%08x\",\"0x%08x\",\"0x%08x\",\"0x%08x\",\"0x%08x\"],"
      "\"mA\":[\"0x%08x\",\"0x%08x\",\"0x%08x\",\"0x%08x\",\"0x%08x\",\"0x%08x\",\"0x%08x\",\"0x%08x\","
      "\"0x%08x\",\"0x%08x\",\"0x%08x\",\"0x%08x\",\"0x%08x\",\"0x%08x\",\"0x%08x\",\"0x%08x\"],"
      "\"mB\":[\"0x%08x\",\"0x%08x\",\"0x%08x\",\"0x%08x\",\"0x%08x\",\"0x%08x\",\"0x%08x\",\"0x%08x\","
      "\"0x%08x\",\"0x%08x\",\"0x%08x\",\"0x%08x\",\"0x%08x\",\"0x%08x\",\"0x%08x\",\"0x%08x\"]}",
      stage, mode == MODE_0FFF_1001 ? "0fff_1001" : "4mask", flags,
      cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
      mA[0], mA[1], mA[2], mA[3], mA[4], mA[5], mA[6], mA[7],
      mA[8], mA[9], mA[10], mA[11], mA[12], mA[13], mA[14], mA[15],
      mB[0], mB[1], mB[2], mB[3], mB[4], mB[5], mB[6], mB[7],
      mB[8], mB[9], mB[10], mB[11], mB[12], mB[13], mB[14], mB[15]);
  return n > 0 && (size_t)n < cap;
}

ShamanFiberStatus h78_tier1(void *vctx,
                            const ShamanTrunkState *st,
                            double *fertility_out,
                            uint64_t *trunk_hash64_out,
                            ShamanCutOut *cut,
                            ShamanFiberSurvivor *surv) {
  auto *ctx = static_cast<H78Ctx *>(vctx);
  if (!ctx || !st || !cut) return SHAMAN_FIBER_DROP;
  ctx->t1_calls.fetch_add(1, std::memory_order_relaxed);

  uint32_t cv[8], mA[16];
  load_all_words(ctx, st->val_bits, cv, mA);
  const DmVec dm = mode_dm(ctx->mode);
  const bool slide_mode = ctx->has_u10_lo && ctx->has_u10_span && ctx->cv_idx[0] >= 0;

  uint64_t h_lo = 0, h_hi = 0;
  hash_trunk_128(ctx->mode, ctx->flags, cv, mA, slide_mode, h_lo, h_hi);
  if (trunk_hash64_out) *trunk_hash64_out = h_lo;
  if (surv) surv->trunk_hash64_hi = h_hi;

  // 1) Direct full-collision check against unmodified BLAKE3 3-round compression.
  //    Strictly gated on all_words_bound so undeclared words are never silently treated as 0!
  HalfRoundDiffs d{};
  if (ctx->all_words_bound) {
    d = trace_r3_diffs(cv, mA, ctx->flags, dm);
    if (d.full_collision && (!ctx->require_cv0_tgt || cv[0] == ctx->cv0_tgt)) {
      ctx->wins.fetch_add(1, std::memory_order_relaxed);
      if (fertility_out) *fertility_out = 1000.0;
      if (surv) {
        surv->valid = 1;
        surv->score = 1000.0;
        surv->trunk_hash64 = h_lo;
        snprintf(surv->metadata_json, sizeof surv->metadata_json,
                 "{\"stage\":\"tier1_win\",\"mode\":\"%s\",\"flags\":%u,\"cv5\":\"0x%08x\",\"m2\":\"0x%08x\",\"m3\":\"0x%08x\"}",
                 ctx->mode == MODE_0FFF_1001 ? "0fff_1001" : "4mask",
                 ctx->flags, cv[5], mA[2], mA[3]);
      }
      return SHAMAN_FIBER_SAT_WIN;
    }
  }

  // 2) Run incremental Tier-0 oracle checks on the complete model (guaranteed falsified cuts!).
  auto finish_t1_cut = [&](ShamanFiberStatus r) -> ShamanFiberStatus {
    if (fertility_out) *fertility_out = 0.0;
    return (r != SHAMAN_FIBER_PASS && cut->len > 0) ? SHAMAN_FIBER_UNSAT_CUT : SHAMAN_FIBER_DROP;
  };
  ShamanFiberStatus r = check_cv5_exact_theorems(ctx, st->known_mask, st->val_bits, cut);
  if (r != SHAMAN_FIBER_PASS) return finish_t1_cut(r);
  r = check_0fff_m3_lock(ctx, st->known_mask, st->val_bits, cut);
  if (r != SHAMAN_FIBER_PASS) return finish_t1_cut(r);
  r = check_r0_col_g1(ctx, st->known_mask, st->val_bits, cut);
  if (r != SHAMAN_FIBER_PASS) return finish_t1_cut(r);
  r = check_r0_diag_g2(ctx, st->known_mask, st->val_bits, cut);
  if (r != SHAMAN_FIBER_PASS) return finish_t1_cut(r);

  // 3) Slide-mode G4 scan (when cv0 is free and explicit u10_lo/u10_span are configured).
  if (slide_mode) {
    SlideInvariants inv = compute_slide_invariants(cv, mA, ctx->flags, dm);
    const bool full_exhaustive = (ctx->u10_span64 == 0x100000000ULL);
    uint64_t g4_hits = 0;
    for (uint64_t i = 0; i < ctx->u10_span64; i++) {
      if (g4_pass_scalar(inv, (uint32_t)(ctx->u10_lo + (uint32_t)i), dm.dm3)) {
        g4_hits++;
        if (!full_exhaustive && g4_hits >= 16u && ctx->u10_span64 > 65536ULL) break;
      }
    }
    double fert = (double)g4_hits;
    if (ctx->mode == MODE_4MASK) fert += h78_cv5_fertility_score(cv[5]);
    if (fertility_out) *fertility_out = fert;
    if (g4_hits == 0) {
      cut->len = 0;
      cut->kind = SHAMAN_CUT_DIVERSITY_KICK;
      cut->is_forgettable = 1;
      return SHAMAN_FIBER_DROP;
    }
    if (surv) {
      surv->valid = 1;
      surv->score = fert;
      surv->trunk_hash64 = h_lo;
      snprintf(surv->metadata_json, sizeof surv->metadata_json,
               "{\"stage\":\"tier1_slide_promote\",\"g4_hits\":%llu,\"sum\":\"0x%08x\",\"cv5\":\"0x%08x\"}",
               (unsigned long long)g4_hits, inv.sum_cv0_m0, cv[5]);
    }
    cut->len = 0;
    cut->kind = SHAMAN_CUT_DIVERSITY_KICK;
    cut->is_forgettable = 1;
    return SHAMAN_FIBER_PROMOTE;
  }

  // 4) Non-slide fixed-CV1 / std-IV mode:
  //    If schema didn't bind all 24 words (cv0..cv7, m0..m15), we cannot verify full R2
  //    collision here; emit a clean diagnostic DROP instead of falsely rejecting a valid CNF model!
  if (!ctx->all_words_bound) {
    if (fertility_out) *fertility_out = 0.0;
    if (surv) {
      surv->valid = 1;
      surv->score = 0.0;
      surv->trunk_hash64 = h_lo;
      snprintf(surv->metadata_json, sizeof surv->metadata_json,
               "{\"stage\":\"tier1_incomplete_schema\",\"note\":\"bind_all_cv0_7_m0_15\"}");
    }
    cut->len = 0;
    cut->kind = SHAMAN_CUT_DIVERSITY_KICK;
    cut->is_forgettable = 1;
    return SHAMAN_FIBER_DROP;
  }
  double score = (ctx->mode == MODE_4MASK) ? h78_cv5_fertility_score(cv[5]) : 10.0;
  if (ctx->mode == MODE_4MASK) {
    if (d.r0_diag_v5_dx == 0x110F2F80u) score += 20.0;
    if (d.r0_diag_v7_dm == 0x00001DD0u) score += 20.0;
    if (d.r1_col_u5_dx == 0xE5F00221u) score += 25.0;
    if (d.r1_diag_w0_dx == 0x22100000u) score += 25.0;
    if (d.r1_diag_w10_dx == 0x22100000u && d.r1_diag_w10_dp == 0x22100000u) score += 30.0;
    if (d.r2_col_z2_dx == 0x22300000u && d.r2_col_z2_dm == 0x1DD00000u) score += 40.0;
  } else {
    if (d.r0_diag_v7_dm == 0x00000FFFu) score += 20.0;
    if (d.r1_diag_w0_dm == H16B_W0_DM) score += 25.0;
    if (d.r1_diag_w10_dp == H16B_W10_DP) score += 30.0;
    if (d.r2_col_z2_dx == H16B_Z2_DX && d.r2_col_z2_dm == H16B_Z2_DM) score += 40.0;
  }
  if (fertility_out) *fertility_out = score;
  cut->len = 0;
  cut->kind = SHAMAN_CUT_DIVERSITY_KICK;
  cut->is_forgettable = 1;
  if (ctx->promote_on_g1) {
    if (surv) {
      surv->valid = 1;
      surv->score = score;
      surv->trunk_hash64 = h_lo;
      snprintf(surv->metadata_json, sizeof surv->metadata_json,
               "{\"stage\":\"tier1_promote\",\"mode\":\"%s\",\"z2_dx\":\"0x%08x\",\"w10_dp\":\"0x%08x\",\"m2\":\"0x%08x\",\"m3\":\"0x%08x\"}",
               ctx->mode == MODE_0FFF_1001 ? "0fff_1001" : "4mask",
               d.r2_col_z2_dx, d.r1_diag_w10_dp, mA[2], mA[3]);
    }
    return SHAMAN_FIBER_PROMOTE;
  }
  return SHAMAN_FIBER_DROP;
}

ShamanFiberStatus h78_tier2(void *vctx,
                            const ShamanTrunkSnapshot *snap,
                            ShamanCutOut *cut,
                            ShamanFiberSurvivor *surv,
                            char *witness_json,
                            size_t witness_cap) {
  auto *ctx = static_cast<H78Ctx *>(vctx);
  if (!ctx || !snap) return SHAMAN_FIBER_DROP;
  ctx->t2_calls.fetch_add(1, std::memory_order_relaxed);
  (void)cut;

  uint32_t cv[8], mA[16];
  load_all_words(ctx, snap->val_bits, cv, mA);
  const DmVec dm = mode_dm(ctx->mode);
  const bool slide_mode = ctx->has_u10_lo && ctx->has_u10_span && ctx->cv_idx[0] >= 0;

  // Direct verification first (only when all 24 words are bound in trunk or meta).
  HalfRoundDiffs d0{};
  if (ctx->all_words_bound) {
    d0 = trace_r3_diffs(cv, mA, ctx->flags, dm);
    if (d0.full_collision && (!ctx->require_cv0_tgt || cv[0] == ctx->cv0_tgt)) {
    ctx->wins.fetch_add(1, std::memory_order_relaxed);
    (void)write_win_json(witness_json, witness_cap, "tier2_direct_win", ctx->mode, ctx->flags, cv, mA, dm);
    if (surv) {
      surv->valid = 1;
      surv->exhaustive = 0;
      surv->score = 10000.0;
      surv->trunk_hash64 = snap->trunk_hash64;
      surv->trunk_hash64_hi = snap->trunk_hash64_hi;
      surv->has_witness_trunk = 1;
      std::memcpy(surv->witness_known_mask, snap->known_mask, sizeof(surv->witness_known_mask));
      std::memcpy(surv->witness_val_bits, snap->val_bits, sizeof(surv->witness_val_bits));
      snprintf(surv->metadata_json, sizeof surv->metadata_json,
               "{\"stage\":\"tier2_direct_win\",\"mode\":\"%s\",\"flags\":%u}",
               ctx->mode == MODE_0FFF_1001 ? "0fff_1001" : "4mask", ctx->flags);
    }
    return SHAMAN_FIBER_SAT_WIN;
    }
  }

  // Case A: cv0-free u10 slide scan (exact cv0 + m0 = const gauge).
  if (slide_mode) {
    SlideInvariants inv = compute_slide_invariants(cv, mA, ctx->flags, dm);
    const bool full_exhaustive = (ctx->u10_span64 == 0x100000000ULL);
    uint64_t g4_hits = 0, full_hits = 0;
    bool cancelled = false;
    for (uint64_t i = 0; i < ctx->u10_span64; i++) {
      if ((i & 4095ULL) == 0ULL && snap_cancelled(snap)) {
        cancelled = true;
        break;
      }
      uint32_t u10 = ctx->u10_lo + (uint32_t)i;
      if (!g4_pass_scalar(inv, u10, dm.dm3)) continue;
      g4_hits++;
      uint32_t cand_m0 = 0u, cand_cv0 = 0u;
      recover_m0_cv0(inv, u10, cand_m0, cand_cv0);
      uint32_t t_cv[8], t_mA[16];
      std::memcpy(t_cv, cv, sizeof(t_cv));
      std::memcpy(t_mA, mA, sizeof(t_mA));
      t_cv[0] = cand_cv0;
      t_mA[0] = cand_m0;
      if (trace_r3_diffs(t_cv, t_mA, ctx->flags, dm).full_collision) {
        full_hits++;
        if (!ctx->require_cv0_tgt || cand_cv0 == ctx->cv0_tgt) {
          ctx->wins.fetch_add(1, std::memory_order_relaxed);
          (void)write_win_json(witness_json, witness_cap, "tier2_slide_win", ctx->mode, ctx->flags, t_cv, t_mA, dm);
          if (surv) {
            surv->valid = 1;
            surv->exhaustive = 0;
            surv->score = 10000.0;
            surv->trunk_hash64 = snap->trunk_hash64;
            surv->trunk_hash64_hi = snap->trunk_hash64_hi;
            // Note: do NOT claim witness_trunk if cv0/m0 were modified relative to fixed CNF units.
            surv->has_witness_trunk = 0;
            snprintf(surv->metadata_json, sizeof surv->metadata_json,
                     "{\"stage\":\"tier2_slide_win\",\"g4_hits\":%llu,\"full_hits\":%llu,\"cv0\":\"0x%08x\",\"m0\":\"0x%08x\"}",
                     (unsigned long long)g4_hits, (unsigned long long)full_hits, cand_cv0, cand_m0);
          }
          return SHAMAN_FIBER_SAT_WIN;
        }
      }
    }
    const bool complete = full_exhaustive && !cancelled;
    if (surv) {
      surv->valid = 1;
      surv->exhaustive = complete ? 1 : 0;
      surv->score = (double)full_hits * 10.0 + (double)g4_hits;
      surv->trunk_hash64 = snap->trunk_hash64;
      surv->trunk_hash64_hi = snap->trunk_hash64_hi;
      snprintf(surv->metadata_json, sizeof surv->metadata_json,
               "{\"stage\":\"%s\",\"g4_hits\":%llu,\"full_hits\":%llu,\"u10_span\":%llu}",
               cancelled ? "tier2_cancelled" : (complete ? "tier2_exhausted" : "tier2_incomplete"),
               (unsigned long long)g4_hits, (unsigned long long)full_hits,
               (unsigned long long)ctx->u10_span64);
    }
    return SHAMAN_FIBER_DROP;
  }

  // Case B: Fixed-CV1 / std-IV bounded local probe (only mutating words allowed by t2_probe).
  bool cancelled = false;
  uint64_t tested = 0;
  if (ctx->t2_probe > 0u) {
    // Probe H78 closed-form (m[2], m[3]) repair pairs (Mode 1) and m[13]/m[1] offsets.
    uint32_t t_mA[16];
    std::memcpy(t_mA, mA, sizeof(t_mA));
    const uint32_t pairs = (ctx->mode == MODE_4MASK) ? 8u : 1u;
    for (uint32_t p = 0; p < pairs && !cancelled; p++) {
      if (ctx->mode == MODE_4MASK) {
        closed_form_m2_m3(cv[1], cv[5], H78_PAIRS[p].a1, H78_PAIRS[p].a2, t_mA[2], t_mA[3]);
      }
      uint32_t budget = ctx->t2_probe / pairs;
      if (budget == 0u) budget = 1u;
      for (uint32_t i = 0; i < budget; i++) {
        if ((i & 4095u) == 0u && snap_cancelled(snap)) {
          cancelled = true;
          break;
        }
        // Only perturb non-trunk free message words? We mark has_witness_trunk=0 so
        // engine strictly verifies CNF consistency before accepting any Tier-2 win!
        t_mA[1] = mA[1] + i;
        tested++;
        if (trace_r3_diffs(cv, t_mA, ctx->flags, dm).full_collision) {
          ctx->wins.fetch_add(1, std::memory_order_relaxed);
          (void)write_win_json(witness_json, witness_cap, "tier2_probe_win", ctx->mode, ctx->flags, cv, t_mA, dm);
          if (surv) {
            surv->valid = 1;
            surv->exhaustive = 0;
            surv->score = 10000.0;
            surv->trunk_hash64 = snap->trunk_hash64;
            surv->trunk_hash64_hi = snap->trunk_hash64_hi;
            surv->has_witness_trunk = 0;
            snprintf(surv->metadata_json, sizeof surv->metadata_json,
                     "{\"stage\":\"tier2_probe_win\",\"tested\":%llu,\"pair\":%u}",
                     (unsigned long long)tested, p);
          }
          return SHAMAN_FIBER_SAT_WIN;
        }
      }
    }
  }

  if (surv) {
    surv->valid = 1;
    surv->exhaustive = 0;
    surv->score = (ctx->mode == MODE_4MASK) ? h78_cv5_fertility_score(cv[5]) : 1.0;
    surv->trunk_hash64 = snap->trunk_hash64;
    surv->trunk_hash64_hi = snap->trunk_hash64_hi;
    snprintf(surv->metadata_json, sizeof surv->metadata_json,
             "{\"stage\":\"%s\",\"tested\":%llu,\"z2_dx\":\"0x%08x\",\"w10_dp\":\"0x%08x\"}",
             cancelled ? "tier2_cancelled" : "tier2_no_hit",
             (unsigned long long)tested, d0.r2_col_z2_dx, d0.r1_diag_w10_dp);
  }
  return SHAMAN_FIBER_DROP;
}

void h78_shutdown(void *vctx) {
  delete static_cast<H78Ctx *>(vctx);
}

const ShamanFiberPluginV1 kPlugin = {
    SHAMAN_FIBER_ABI_VERSION,
    "fiber_blake3_r3_h78",
    "1.0.0",
    h78_init,
    h78_kat_selftest,
    h78_tier0,
    h78_tier1,
    h78_tier2,
    h78_shutdown,
    (uint32_t)sizeof(ShamanFiberPluginV1),
    SHAMAN_FIBER_FLAG_TIER01_THREAD_SAFE,
    nullptr,
};

}  // namespace

extern "C" const ShamanFiberPluginV1 *shaman_fiber_plugin_v1(void) {
  return &kPlugin;
}
