// ew_adder.hpp -- Exact O(1) 6-operand virtual EW derived adder:
//   E[i+4] == A[i] + E[i] + Sigma1(E[i+3]) + Ch(E[i+3..i+1]) + K[i] + W[i]  (mod 2^32)
// Eliminates hidden intermediate word T1[i] between Eq1 (add_T) and Eq2 (add_E),
// closing the 62.4% root propagation blind spot discovered in exotic_rebuttal_and_v2
// ("virtual-source redatuming" / Seismic Interferometry over Z_{2^32}).
//
// Exact ripple-carry state per computation: c in {0, 1, 2, 3, 4, 5} (since max
// column sum of 6 operand bits + carry-in 5 is 11, giving carry-out 11>>1 = 5).
// Pair state s = c + 6*c' in {0..35} fits in a single uint64_t (ALL_STATES).
// Operand sum bitboard P(p, p') has p, p' in {0..6}, fitting in uint64_t at stride 8
// using the exact same sum_add / sum_sub primitives from pairtab.hpp.
#pragma once
#include "pairtab.hpp"
#include <cstdint>

namespace shaman {

struct EwTables {
  // fwd_fin[frow (0..63)][z0 (0..1)][prow (0..127)] -> 6-bit mask of reachable c_out (0..5)
  alignas(64) uint8_t fwd_fin[64][2][128];
  // inv_c[arow (0..63)][z0 (0..1)][prow (0..127)] -> 6-bit mask of c in 0..5 with some p in prow reaching arow with bit z0
  alignas(64) uint8_t inv_c[64][2][128];
  // inv_p[arow (0..63)][z0 (0..1)][frow (0..63)] -> 7-bit mask of p in 0..6 with some c in frow reaching arow with bit z0
  alignas(64) uint8_t inv_p[64][2][64];
  EwTables();
};

extern const EwTables EW_TAB;

struct EwMasks {
  Mask op[6][32];
  Mask z[32];
};

// Compute 6-operand column sum bitboard P (p + 8*p', 0 <= p, p' <= 6).
static inline uint64_t ew_col_sum(Mask m0, Mask m1, Mask m2, Mask m3, Mask m4, Mask m5) {
  uint64_t S = TAB.sum2[m0 | ((unsigned)m1 << 4)];
  S = sum_add(S, m2);
  S = sum_add(S, m3);
  S = sum_add(S, m4);
  S = sum_add(S, m5);
  return S;
}

// Exact O(1) forward carry step: states Fin (36-bit) x operand sums P (7x7 at stride 8) x output mask mz -> Fout (36-bit).
static inline uint64_t ew_step_fwd(uint64_t Fin, uint64_t P, Mask mz) {
  if (__builtin_expect(!Fin || !P || !mz, 0)) return 0;
  // Exact O(1) full-open fast path: if all 36 carry states enter, all z are allowed,
  // and P covers [0..5]x[0..5], then for any (co,co') in [0..5]^2 choosing c=p=co, c'=p'=co'
  // gives (p+c)>>1 = co and (p'+c')>>1 = co', so Fout == ALL_STATES is guaranteed!
  static constexpr uint64_t FULL_5X5 = 0x00003F3F3F3F3F3FULL;
  if (mz == 0xFu) {
    if (Fin == ALL_STATES && (P & FULL_5X5) == FULL_5X5) return ALL_STATES;
    static constexpr uint64_t LO_5X5 = 0x000000001F7DF7DFULL;
    static constexpr uint64_t HI_5X5 = 0x0000000FBEFBEF80ULL;
    static constexpr uint64_t P_1_6  = 0x007E7E7E7E7E7E00ULL;
    if (Fin == LO_5X5 && P == FULL_5X5) return LO_5X5;
    if (Fin == HI_5X5 && P == P_1_6) return HI_5X5;
  }

  // Extract active p2 rows once (bitmask of 0..6) — avoids empty-row inner iterations!
  uint8_t prows[7];
  uint8_t p2_even = 0, p2_odd = 0;
  for (int p2 = 0; p2 < 7; ++p2) {
    const uint8_t pr = (uint8_t)((P >> (8 * p2)) & 127u);
    prows[p2] = pr;
    if (pr) {
      if (p2 & 1) p2_odd |= (uint8_t)(1u << p2);
      else p2_even |= (uint8_t)(1u << p2);
    }
  }
  const Mask mz_z1_0 = (Mask)(mz & 3u);
  const Mask mz_z1_1 = (Mask)((mz >> 2) & 3u);
  uint64_t Fout = 0;

  // Fast single-state check (very common on col 0 and concrete columns)
  for (int c2 = 0; c2 < 6; ++c2) {
    const uint8_t frow = (uint8_t)((Fin >> (6 * c2)) & 63u);
    if (!frow) continue;
    // z1 = (p2 + c2) & 1:
    //   if c2 is even: p2_even -> z1=0, p2_odd -> z1=1
    //   if c2 is odd : p2_odd  -> z1=0, p2_even -> z1=1
    const uint8_t p_for_z0 = (c2 & 1) ? p2_odd : p2_even;
    const uint8_t p_for_z1 = (c2 & 1) ? p2_even : p2_odd;
    if (mz_z1_0) {
      for (uint8_t pm = p_for_z0; pm; pm &= (uint8_t)(pm - 1)) {
        const int p2 = __builtin_ctz((unsigned)pm);
        const uint8_t prow = prows[p2];
        uint8_t out_c = 0;
        if (mz_z1_0 & 1u) out_c |= EW_TAB.fwd_fin[frow][0][prow];
        if (mz_z1_0 & 2u) out_c |= EW_TAB.fwd_fin[frow][1][prow];
        if (out_c) Fout |= (uint64_t)out_c << (6 * ((p2 + c2) >> 1));
      }
    }
    if (mz_z1_1) {
      for (uint8_t pm = p_for_z1; pm; pm &= (uint8_t)(pm - 1)) {
        const int p2 = __builtin_ctz((unsigned)pm);
        const uint8_t prow = prows[p2];
        uint8_t out_c = 0;
        if (mz_z1_1 & 1u) out_c |= EW_TAB.fwd_fin[frow][0][prow];
        if (mz_z1_1 & 2u) out_c |= EW_TAB.fwd_fin[frow][1][prow];
        if (out_c) Fout |= (uint64_t)out_c << (6 * ((p2 + c2) >> 1));
      }
    }
  }
  return Fout;
}

// Exact O(1) backward carry step: returns alive_in (subset of Fin), need_P (subset of P), nz (subset of mz).
static inline void ew_step_bwd(uint64_t Fin, uint64_t P, Mask mz, uint64_t AliveOut,
                               uint64_t &alive_in, uint64_t &need_P, Mask &nz) {
  alive_in = 0;
  need_P = 0;
  nz = 0;
  if (__builtin_expect(!Fin || !P || !mz || !AliveOut, 0)) return;
  // Exact O(1) full-open fast path (verified against brute force):
  static constexpr uint64_t FULL_5X5 = 0x00003F3F3F3F3F3FULL;
  if (Fin == ALL_STATES && AliveOut == ALL_STATES && mz == 0xFu && (P & FULL_5X5) == FULL_5X5) {
    alive_in = ALL_STATES;
    need_P = P;
    nz = 0xFu;
    return;
  }

  uint8_t prows[7];
  uint8_t p2_even = 0, p2_odd = 0;
  for (int p2 = 0; p2 < 7; ++p2) {
    const uint8_t pr = (uint8_t)((P >> (8 * p2)) & 127u);
    prows[p2] = pr;
    if (pr) {
      if (p2 & 1) p2_odd |= (uint8_t)(1u << p2);
      else p2_even |= (uint8_t)(1u << p2);
    }
  }
  uint8_t arows[6];
  for (int co2 = 0; co2 < 6; ++co2) arows[co2] = (uint8_t)((AliveOut >> (6 * co2)) & 63u);

  const Mask mz_z1_0 = (Mask)(mz & 3u);
  const Mask mz_z1_1 = (Mask)((mz >> 2) & 3u);

  for (int c2 = 0; c2 < 6; ++c2) {
    const uint8_t frow = (uint8_t)((Fin >> (6 * c2)) & 63u);
    if (!frow) continue;
    const uint8_t p_for_z0 = (c2 & 1) ? p2_odd : p2_even;
    const uint8_t p_for_z1 = (c2 & 1) ? p2_even : p2_odd;
    uint8_t acc_c = 0;
    if (mz_z1_0) {
      for (uint8_t pm = p_for_z0; pm; pm &= (uint8_t)(pm - 1)) {
        const int p2 = __builtin_ctz((unsigned)pm);
        const uint8_t arow = arows[(p2 + c2) >> 1];
        if (!arow) continue;
        const uint8_t prow = prows[p2];
        uint8_t alive_p = 0;
        if (mz_z1_0 & 1u) {
          const uint8_t vc = (uint8_t)(frow & EW_TAB.inv_c[arow][0][prow]);
          if (vc) {
            nz |= 1u;
            acc_c |= vc;
            alive_p |= (uint8_t)(prow & EW_TAB.inv_p[arow][0][vc]);
          }
        }
        if (mz_z1_0 & 2u) {
          const uint8_t vc = (uint8_t)(frow & EW_TAB.inv_c[arow][1][prow]);
          if (vc) {
            nz |= 2u;
            acc_c |= vc;
            alive_p |= (uint8_t)(prow & EW_TAB.inv_p[arow][1][vc]);
          }
        }
        if (alive_p) need_P |= (uint64_t)alive_p << (8 * p2);
      }
    }
    if (mz_z1_1) {
      for (uint8_t pm = p_for_z1; pm; pm &= (uint8_t)(pm - 1)) {
        const int p2 = __builtin_ctz((unsigned)pm);
        const uint8_t arow = arows[(p2 + c2) >> 1];
        if (!arow) continue;
        const uint8_t prow = prows[p2];
        uint8_t alive_p = 0;
        if (mz_z1_1 & 1u) {
          const uint8_t vc = (uint8_t)(frow & EW_TAB.inv_c[arow][0][prow]);
          if (vc) {
            nz |= 4u;
            acc_c |= vc;
            alive_p |= (uint8_t)(prow & EW_TAB.inv_p[arow][0][vc]);
          }
        }
        if (mz_z1_1 & 2u) {
          const uint8_t vc = (uint8_t)(frow & EW_TAB.inv_c[arow][1][prow]);
          if (vc) {
            nz |= 8u;
            acc_c |= vc;
            alive_p |= (uint8_t)(prow & EW_TAB.inv_p[arow][1][vc]);
          }
        }
        if (alive_p) need_P |= (uint64_t)alive_p << (8 * p2);
      }
    }
    if (acc_c) alive_in |= (uint64_t)acc_c << (6 * c2);
  }
}

bool ew_feasible(const EwMasks &in, int lo, int hi);
bool ew_filter(const EwMasks &in, int lo, int hi, EwMasks &out);
bool ew_filter_bruteforce(const EwMasks &in, int width, EwMasks &out);

} // namespace shaman
