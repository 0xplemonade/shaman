// pairtab.hpp -- exact reasoning primitives over "pair bits".
//
// A pair bit is one bit position seen in both SHA-256 computations at once:
// (x, x') with x from the first message and x' from the second.  Its domain is
// a 4-bit mask over the pair values k = x + 2*x':
//
//   k = 0 : (0,0)   '0'        k = 1 : (1,0)   'u'
//   k = 2 : (0,1)   'n'        k = 3 : (1,1)   '1'
//
// Everything in this file is a pure function of masks.  Nothing here knows
// about CNF variables, the trail or CaDiCaL, which is what makes it testable
// against brute force (see tests/test_pairtab.cpp).
#pragma once
#include <cstdint>
#include <cstring>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace shaman {

typedef uint8_t Mask;
static const Mask M_ALL = 0xF;
static const Mask M_ZERO = 0x1; // the constant pair (0,0)

// Mask implied by one assigned CNF variable of a pair bit.
// role 0 = value in first message (f), 1 = value in second message (g),
// role 2 = XOR difference (d = f xor g).
static const Mask ROLE_MASK[3][2] = {
    {0x5, 0xA}, // f = 0 -> {0,2},  f = 1 -> {1,3}
    {0x3, 0xC}, // g = 0 -> {0,1},  g = 1 -> {2,3}
    {0x9, 0x6}, // d = 0 -> {0,3},  d = 1 -> {1,2}
};

enum Fn3 { FN_XOR3 = 0, FN_CH = 1, FN_MAJ = 2 };

static inline int fn3_eval(int fn, int a, int b, int c) {
  switch (fn) {
  case FN_XOR3: return a ^ b ^ c;
  case FN_CH:   return (a & b) | ((a ^ 1) & c);
  default:      return (a & b) | (a & c) | (b & c);
  }
}

// ---------------------------------------------------------------------------
// Sum bitmaps.  A set of pairs (s, s') with 0 <= s, s' <= 7 is one uint64_t,
// bit index s + 8*s'.
// ---------------------------------------------------------------------------
static const uint64_t COL0 = 0x0101010101010101ULL;
static const int PAIR_SHIFT[4] = {0, 1, 8, 9};

static inline uint64_t sum_add(uint64_t S, Mask m) {
  const uint64_t S1 = S << 1;
  const uint64_t lo = (-(uint64_t)(m & 1) & S) | (-(uint64_t)((m >> 1) & 1) & S1);
  const uint64_t hi = (-(uint64_t)((m >> 2) & 1) & S) | (-(uint64_t)((m >> 3) & 1) & S1);
  return lo | (hi << 8);
}
// {x : x + v in N for some v in m}
static inline uint64_t sum_sub(uint64_t N, Mask m) {
  const uint64_t N1 = (N & ~COL0) >> 1;
  const uint64_t lo = (-(uint64_t)(m & 1) & N) | (-(uint64_t)((m >> 1) & 1) & N1);
  const uint64_t hi = (-(uint64_t)((m >> 2) & 1) & N) | (-(uint64_t)((m >> 3) & 1) & N1);
  return lo | (hi >> 8);
}

struct Tables {
  // Bitwise functions: index = ma | mb<<4 | mc<<8 | mo<<12, value = the four
  // pruned masks packed the same way.  A zero nibble means conflict.
  uint16_t fn3[3][65536];
  // Totals (S, S') whose bit b (0: sum, 1: low carry, 2: high carry) has the
  // pair value v, and the OR of those over a mask.
  alignas(64) uint64_t bitv[3][4];
  uint64_t bitm[3][16];
  // Two-operand sum bitboard LUT: sum2[m0 | (m1 << 4)] = sum_add(sum_add(1, m0), m1).
  alignas(64) uint64_t sum2[256];
  // Boundary carry-in (c, c') mask for (mt, mT2): bound_c[(mt << 4) | mT2].
  alignas(64) uint16_t bound_c[256];
  // 4-lane 64-bit sign masks for AVX2 masking without broadcast+cmp.
  alignas(64) int64_t lane_mask4[16][4];
  // L1-resident bitwise-function tables (1 KB total vs 384 KB TAB.fn3).
  alignas(64) uint8_t xor2[256];
  alignas(64) uint64_t fn3_ma[16], fn3_mb[16], fn3_mc[16];
  alignas(64) uint64_t fn3_mo[3][16];
  // [fn][0..3] = c-lane masks (0xFFFF << 16*k), [fn][4..7] = single-output masks for fn.
  alignas(64) uint64_t fn3_co[3][8];
  // Carry state of one computation between two adder columns:
  //   c in {0,1,2}: carry arriving in the next column (t[j] + T[j-1])
  //   p in {0,1}  : high carry still pending for the column after (T[j])
  // state = c + 3*p, pair state = s + 6*s' (36 pair states, one uint64_t).
  uint8_t ns[2][8];      // ns[p][S]: next state after total S with pending p
  uint8_t nsf[2][256];   // nsf[p][byte]: next states for a set of totals
  alignas(64) uint8_t inv[2][64];    // inv[p][set]: totals S whose next state is in set
  uint16_t inv2[2][64];  // inv[p][set] * 0x0101u (two identical bytes)
  Tables();
};

extern const Tables TAB;

// L1-resident exact 3-input bitwise pair-domain propagator (same semantics as TAB.fn3[fn][idx],
// touching ~1 KB in L1d instead of 384 KB). Returns packed (na | nb<<4 | nc<<8 | no<<12), 0 on conflict.
static inline unsigned fn3_eval_fast(int fn, Mask ma, Mask mb, Mask mc, Mask mo) {
  if (fn == FN_XOR3) {
    const Mask ab = TAB.xor2[((unsigned) ma << 4) | mb];
    const Mask cd = TAB.xor2[((unsigned) mc << 4) | mo];
    const Mask inter = ab & cd;
    if (__builtin_expect(inter == 0xFu, 1))
      return (unsigned) ma | ((unsigned) mb << 4) | ((unsigned) mc << 8) | ((unsigned) mo << 12);
    if (__builtin_expect(!inter, 0)) return 0;
    const Mask na = ma & TAB.xor2[((unsigned) mb << 4) | cd];
    const Mask nb = mb & TAB.xor2[((unsigned) ma << 4) | cd];
    const Mask nc = mc & TAB.xor2[((unsigned) mo << 4) | ab];
    const Mask no = mo & TAB.xor2[((unsigned) mc << 4) | ab];
    return (unsigned) na | ((unsigned) nb << 4) | ((unsigned) nc << 8) | ((unsigned) no << 12);
  }
  const uint64_t v = TAB.fn3_ma[ma] & TAB.fn3_mb[mb] & TAB.fn3_mc[mc] & TAB.fn3_mo[fn][mo];
  if (__builtin_expect(!v, 0)) return 0;
  const uint64_t v32 = v | (v >> 32);
  const uint64_t v16 = v32 | (v32 >> 16);
  const uint64_t v8 = v16 | (v16 >> 8);
  const Mask na = (Mask) ((v8 | (v8 >> 4)) & 0xFu);
  uint32_t b4 = (uint32_t) v16;
  b4 |= b4 >> 1;
  b4 |= b4 >> 2;
  const Mask nb = (Mask) ((((b4 & 0x1111u) * 0x1248u) >> 12) & 0xFu);
#if defined(__AVX512F__) && defined(__AVX512VL__)
  const uint8_t co = (uint8_t) _mm512_test_epi64_mask(_mm512_set1_epi64((long long) v),
                                                      _mm512_load_si512(TAB.fn3_co[fn]));
  const Mask nc = (Mask) (co & 0xFu);
  const Mask no = (Mask) (co >> 4);
#elif defined(__AVX2__)
  const __m256i vv = _mm256_set1_epi64x((long long) v);
  const __m256i zero = _mm256_setzero_si256();
  const __m256i eqc = _mm256_cmpeq_epi64(_mm256_and_si256(vv, _mm256_load_si256((const __m256i *) TAB.fn3_co[fn])), zero);
  const __m256i eqo = _mm256_cmpeq_epi64(_mm256_and_si256(vv, _mm256_load_si256((const __m256i *) (TAB.fn3_co[fn] + 4))), zero);
  const Mask nc = (Mask) ((~_mm256_movemask_pd(_mm256_castsi256_pd(eqc))) & 0xFu);
  const Mask no = (Mask) ((~_mm256_movemask_pd(_mm256_castsi256_pd(eqo))) & 0xFu);
#else
  const Mask nc = (Mask) (((v & 0xFFFFULL) != 0)
                        | (((v & 0xFFFF0000ULL) != 0) << 1)
                        | (((v & 0xFFFF00000000ULL) != 0) << 2)
                        | (((v >> 48) != 0) << 3));
  const Mask no = (Mask) (((v & TAB.fn3_co[fn][4]) != 0)
                        | (((v & TAB.fn3_co[fn][5]) != 0) << 1)
                        | (((v & TAB.fn3_co[fn][6]) != 0) << 2)
                        | (((v & TAB.fn3_co[fn][7]) != 0) << 3));
#endif
  return (unsigned) na | ((unsigned) nb << 4) | ((unsigned) nc << 8) | ((unsigned) no << 12);
}

static inline uint64_t ok_totals(Mask mz, Mask mt, Mask mT) {
  return TAB.bitm[0][mz] & TAB.bitm[1][mt] & TAB.bitm[2][mT];
}

static const uint64_t ALL_STATES = (1ULL << 36) - 1;

static inline uint64_t pack8_carry(uint64_t m) {
  return (m & 7ULL) | ((m >> 3) & 0x38ULL) | ((m >> 6) & 0xC0ULL);
}
static inline uint64_t unpack8_carry(unsigned k) {
  return (uint64_t) ((k & 7u) | ((k & 0x38u) << 3) | ((k & 0xC0u) << 6));
}

// Collapse an 8x8 totals bitboard into the 36-bit (p=0, p2=0) carry-state mask.
// Note: this map is an exact OR-homomorphism: tb(A | B) == tb(A) | tb(B).
static inline uint64_t tot_to_base_states(uint64_t tot) {
  const uint64_t t2 = tot | (tot >> 1);
#if defined(__BMI2__) && !defined(__znver1__) && !defined(__znver2__) && !defined(__tune_znver1__) && !defined(__tune_znver2__)
  const uint64_t t4 = t2 | (t2 >> 8);
  return _pdep_u64(_pext_u64(t4, 0x0055005500550055ULL), 0x1B6C06DBULL);
#else
  const uint64_t t4 = (t2 | (t2 >> 8)) & 0x0055005500550055ULL;
  const uint64_t r4 = ((t4 | (t4 >> 1)) & 0x000B000B000B000BULL)
                    | ((t4 >> 2) & 0x0010001000100010ULL);
  const uint64_t r2 = (r4 | (r4 >> 10)) & 0x000006DB000006DBULL;
  return (uint64_t) (uint32_t) r2 | (r2 >> 14);
#endif
}

static inline uint64_t shift_or_9_single(uint64_t m, uint64_t P) {
  if (m == 0x71C7ULL) {
    const uint64_t Px = P | (P << 1) | (P << 2);
    return Px | (Px << 8) | (Px << 16);
  }
  static const uint8_t SH_OF_IDX[16] = {0, 1, 2, 0, 0, 0, 8, 9, 10, 0, 0, 0, 16, 17, 18, 0};
  if ((m & (m - 1)) == 0) return P << SH_OF_IDX[__builtin_ctzll(m)];
  const uint64_t P1 = P << 1, P2 = P << 2;
  const uint64_t r0 = (-(uint64_t)(m & 1) & P)
                    | (-(uint64_t)((m >> 1) & 1) & P1)
                    | (-(uint64_t)((m >> 2) & 1) & P2);
  const uint64_t r1 = (-(uint64_t)((m >> 6) & 1) & P)
                    | (-(uint64_t)((m >> 7) & 1) & P1)
                    | (-(uint64_t)((m >> 8) & 1) & P2);
  const uint64_t r2 = (-(uint64_t)((m >> 12) & 1) & P)
                    | (-(uint64_t)((m >> 13) & 1) & P1)
                    | (-(uint64_t)((m >> 14) & 1) & P2);
  return r0 | (r1 << 8) | (r2 << 16);
}

// One forward step: states before column j -> states before column j+1.
// Uses the exact 4-quadrant OR-homomorphism of tot_to_base_states:
//   Fout = tb(T00) | (tb(T10) << 1) | (tb(T01) << 6) | (tb(T11) << 7)
// where T_{p,p'} = (OR_{idx in m_{p,p'}} (P << sh[idx])) & OK.
static inline uint64_t step_fwd(uint64_t Fin, uint64_t P, uint64_t OK) {
  // Fast path (~18-22% of calls, 100% of E adders): only (p=0, p'=0) quadrant active.
  if (!(Fin & ~0x71C7ULL)) {
    if (!Fin) return 0;
    const uint64_t T = shift_or_9_single(Fin, P) & OK;
    return T ? tot_to_base_states(T) : 0;
  }

#if defined(__AVX512F__) && defined(__AVX512VL__)
  // Build the 8-entry row lookup table U[0..7] directly inside one ZMM register,
  // extract all 4 quadrants via one vpsrlvq, and look up all 3 rows with two vpermq ops.
  const uint64_t P1 = P << 1, P2 = P << 2;
  const __m256i vLo = _mm256_set_epi64x((long long) (P | P1), (long long) P1, (long long) P, 0LL);
  const __m256i vHi = _mm256_or_si256(vLo, _mm256_set1_epi64x((long long) P2));
  const __m512i vU = _mm512_inserti64x4(_mm512_castsi256_si512(vLo), vHi, 1);
  const __m256i vm = _mm256_srlv_epi64(_mm256_set1_epi64x((long long) Fin), _mm256_set_epi64x(21, 18, 3, 0));
  const __m256i v7 = _mm256_set1_epi64x(7LL);
  const __m256i vr0 = _mm256_and_si256(vm, v7);
  const __m256i vr1 = _mm256_and_si256(_mm256_srli_epi64(vm, 6), v7);
  const __m256i vr2 = _mm256_and_si256(_mm256_srli_epi64(vm, 12), v7);
  const __m512i v01 = _mm512_permutexvar_epi64(_mm512_inserti64x4(_mm512_castsi256_si512(vr0), vr1, 1), vU);
  const __m256i vP0 = _mm512_castsi512_si256(v01);
  const __m256i vP1 = _mm512_extracti64x4_epi64(v01, 1);
  const __m256i vP2 = _mm512_castsi512_si256(_mm512_permutexvar_epi64(_mm512_castsi256_si512(vr2), vU));
  const __m256i vT = _mm256_and_si256(
      _mm256_ternarylogic_epi64(vP0, _mm256_slli_epi64(vP1, 8), _mm256_slli_epi64(vP2, 16), 0xFE),
      _mm256_set1_epi64x((long long) OK));
  const __m256i vt2 = _mm256_or_si256(vT, _mm256_srli_epi64(vT, 1));
  const __m256i vt4 = _mm256_ternarylogic_epi64(
      vt2, _mm256_srli_epi64(vt2, 8), _mm256_set1_epi64x(0x0055005500550055LL), 0xA8);
  const __m256i vlo = _mm256_ternarylogic_epi64(
      vt4, _mm256_srli_epi64(vt4, 1), _mm256_set1_epi64x(0x000B000B000B000BLL), 0xA8);
  const __m256i vr4 = _mm256_ternarylogic_epi64(
      vlo, _mm256_srli_epi64(vt4, 2), _mm256_set1_epi64x(0x0010001000100010LL), 0xF8);
  const __m256i vr2b = _mm256_ternarylogic_epi64(
      vr4, _mm256_srli_epi64(vr4, 10), _mm256_set1_epi64x(0x000006DB000006DBLL), 0xA8);
  const __m256i vtb = _mm256_ternarylogic_epi64(
      vr2b, _mm256_set1_epi64x(0x6DBLL), _mm256_srli_epi64(vr2b, 14), 0xEA);
  const __m256i vout = _mm256_sllv_epi64(vtb, _mm256_set_epi64x(7, 6, 1, 0));
  const __m128i lo = _mm256_castsi256_si128(vout);
  const __m128i hi = _mm256_extracti128_si256(vout, 1);
  const __m128i or128 = _mm_or_si128(lo, hi);
  return (uint64_t) _mm_cvtsi128_si64(or128) | (uint64_t) _mm_extract_epi64(or128, 1);
#elif defined(__AVX2__)
  // Pure-register AVX2 4-quadrant convolution using 8x32-bit vpermd LUT (zero stack, zero canary).
  const uint64_t P1 = P << 1, P2 = P << 2, P01 = P | P1;
  const __m128i u_lo0 = _mm_set_epi32((int) (uint32_t) P01, (int) (uint32_t) P1, (int) (uint32_t) P, 0);
  const __m128i u_hi0 = _mm_set_epi32((int) (uint32_t) (P01 >> 32), (int) (uint32_t) (P1 >> 32), (int) (uint32_t) (P >> 32), 0);
  const __m256i vU_lo = _mm256_inserti128_si256(_mm256_castsi128_si256(u_lo0),
                                                _mm_or_si128(u_lo0, _mm_set1_epi32((int) (uint32_t) P2)), 1);
  const __m256i vU_hi = _mm256_inserti128_si256(_mm256_castsi128_si256(u_hi0),
                                                _mm_or_si128(u_hi0, _mm_set1_epi32((int) (uint32_t) (P2 >> 32))), 1);
  // Low 18 bits of Fin hold (m00, m10); high 18 bits hold (m01, m11).
  const __m128i f_lo = _mm_set1_epi32((int) (uint32_t) Fin);
  const __m128i f_hi = _mm_set1_epi32((int) (uint32_t) (Fin >> 18));
  const __m256i vf = _mm256_inserti128_si256(_mm256_castsi128_si256(f_lo), f_hi, 1);
  const __m256i v7 = _mm256_set1_epi32(7);
  // idx01 = [r0_q0, r0_q1, r1_q0, r1_q1 | r0_q2, r0_q3, r1_q2, r1_q3]
  const __m256i idx01 = _mm256_and_si256(_mm256_srlv_epi32(vf, _mm256_set_epi32(9, 6, 3, 0, 9, 6, 3, 0)), v7);
  const __m256i idx2  = _mm256_and_si256(_mm256_srlv_epi32(vf, _mm256_set_epi32(0, 0, 15, 12, 0, 0, 15, 12)), v7);
  const __m256i lo01 = _mm256_permutevar8x32_epi32(vU_lo, idx01);
  const __m256i hi01 = _mm256_permutevar8x32_epi32(vU_hi, idx01);
  const __m256i vP0 = _mm256_unpacklo_epi32(lo01, hi01);
  const __m256i vP1 = _mm256_unpackhi_epi32(lo01, hi01);
  const __m256i lo2 = _mm256_permutevar8x32_epi32(vU_lo, idx2);
  const __m256i hi2 = _mm256_permutevar8x32_epi32(vU_hi, idx2);
  const __m256i vP2 = _mm256_unpacklo_epi32(lo2, hi2);
  const __m256i vT = _mm256_and_si256(
      _mm256_or_si256(_mm256_or_si256(vP0, _mm256_slli_epi64(vP1, 8)), _mm256_slli_epi64(vP2, 16)),
      _mm256_set1_epi64x((long long) OK));
  const __m256i vt2 = _mm256_or_si256(vT, _mm256_srli_epi64(vT, 1));
  const __m256i vt4 = _mm256_and_si256(_mm256_or_si256(vt2, _mm256_srli_epi64(vt2, 8)),
                                       _mm256_set1_epi64x(0x0055005500550055LL));
  const __m256i vr4 = _mm256_or_si256(
      _mm256_and_si256(_mm256_or_si256(vt4, _mm256_srli_epi64(vt4, 1)),
                       _mm256_set1_epi64x(0x000B000B000B000BLL)),
      _mm256_and_si256(_mm256_srli_epi64(vt4, 2),
                       _mm256_set1_epi64x(0x0010001000100010LL)));
  const __m256i vr2 = _mm256_and_si256(_mm256_or_si256(vr4, _mm256_srli_epi64(vr4, 10)),
                                       _mm256_set1_epi64x(0x000006DB000006DBLL));
  const __m256i vtb = _mm256_or_si256(_mm256_and_si256(vr2, _mm256_set1_epi64x(0x6DBLL)),
                                      _mm256_srli_epi64(vr2, 14));
  const __m256i vout = _mm256_sllv_epi64(vtb, _mm256_set_epi64x(7, 6, 1, 0));
  const __m128i lo = _mm256_castsi256_si128(vout);
  const __m128i hi = _mm256_extracti128_si256(vout, 1);
  const __m128i or128 = _mm_or_si128(lo, hi);
  return (uint64_t) _mm_cvtsi128_si64(or128) | (uint64_t) _mm_extract_epi64(or128, 1);
#else
  const uint64_t m00 = Fin & 0x71C7ULL;
  const uint64_t m10 = (Fin >> 3) & 0x71C7ULL;
  const uint64_t m01 = (Fin >> 18) & 0x71C7ULL;
  const uint64_t m11 = (Fin >> 21) & 0x71C7ULL;
  const uint64_t T00 = m00 ? (shift_or_9_single(m00, P) & OK) : 0;
  const uint64_t T10 = m10 ? (shift_or_9_single(m10, P) & OK) : 0;
  const uint64_t T01 = m01 ? (shift_or_9_single(m01, P) & OK) : 0;
  const uint64_t T11 = m11 ? (shift_or_9_single(m11, P) & OK) : 0;
  uint64_t Fout = T00 ? tot_to_base_states(T00) : 0;
  if (T10) Fout |= tot_to_base_states(T10) << 1;
  if (T01) Fout |= tot_to_base_states(T01) << 6;
  if (T11) Fout |= tot_to_base_states(T11) << 7;
  return Fout;
#endif
}

// G[p][p2] = totals (S, S') whose successor state lies in Bout.
static inline void make_G(uint64_t Bout, uint64_t G[2][2]) {
  const unsigned s0 = (unsigned) (Bout & 63u);
  const unsigned s1 = (unsigned) ((Bout >> 6) & 63u);
  const unsigned s2 = (unsigned) ((Bout >> 12) & 63u);
  const unsigned s3 = (unsigned) ((Bout >> 18) & 63u);
  const unsigned s4 = (unsigned) ((Bout >> 24) & 63u);
  const unsigned s5 = (unsigned) ((Bout >> 30) & 63u);
  for (int p = 0; p < 2; p++) {
    G[p][0] = (uint64_t) TAB.inv2[p][s0]
            | ((uint64_t) TAB.inv2[p][s1] << 16)
            | ((uint64_t) TAB.inv2[p][s3] << 32)
            | ((uint64_t) TAB.inv2[p][s4] << 48);
    G[p][1] = (uint64_t) TAB.inv2[p][s1]
            | ((uint64_t) TAB.inv2[p][s2] << 16)
            | ((uint64_t) TAB.inv2[p][s4] << 32)
            | ((uint64_t) TAB.inv2[p][s5] << 48);
  }
}

static inline uint64_t make_G00(uint64_t Bout) {
  const unsigned s0 = (unsigned) (Bout & 63u);
  const unsigned s1 = (unsigned) ((Bout >> 6) & 63u);
  const unsigned s3 = (unsigned) ((Bout >> 18) & 63u);
  const unsigned s4 = (unsigned) ((Bout >> 24) & 63u);
  return (uint64_t) TAB.inv2[0][s0]
       | ((uint64_t) TAB.inv2[0][s1] << 16)
       | ((uint64_t) TAB.inv2[0][s3] << 32)
       | ((uint64_t) TAB.inv2[0][s4] << 48);
}

// Extract 4-bit (nz, nt, nT) output masks from a 64-bit reachability bitmap.
static inline void extract_reach_masks(uint64_t reach, Mask &nz, Mask &nt, Mask &nT) {
#if defined(__AVX512F__) && defined(__AVX512VL__)
  const __m512i vreach = _mm512_set1_epi64((long long) reach);
  const __m512i vb01 = _mm512_loadu_si512(TAB.bitv[0]); // bitv[0][0..3] and bitv[1][0..3]
  const __m256i vb2 = _mm256_loadu_si256((const __m256i *) TAB.bitv[2]);
  const uint8_t m01 = (uint8_t) _mm512_test_epi64_mask(vreach, vb01);
  nz = (Mask) (m01 & 0xFu);
  nt = (Mask) (m01 >> 4);
  nT = (Mask) _mm256_test_epi64_mask(_mm512_castsi512_si256(vreach), vb2);
#elif defined(__AVX2__)
  const __m256i vreach = _mm256_set1_epi64x((long long) reach);
  const __m256i zero = _mm256_setzero_si256();
  auto test4 = [&](const uint64_t *p) -> Mask {
    const __m256i vb = _mm256_loadu_si256((const __m256i *) p);
    const __m256i eq = _mm256_cmpeq_epi64(_mm256_and_si256(vreach, vb), zero);
    return (Mask) ((~_mm256_movemask_pd(_mm256_castsi256_pd(eq))) & 0xF);
  };
  nz = test4(TAB.bitv[0]);
  nt = test4(TAB.bitv[1]);
  nT = test4(TAB.bitv[2]);
#else
  Mask z = 0, t = 0, T = 0;
  for (int v = 0; v < 4; v++) {
    if (reach & TAB.bitv[0][v]) z |= (Mask) (1 << v);
    if (reach & TAB.bitv[1][v]) t |= (Mask) (1 << v);
    if (reach & TAB.bitv[2][v]) T |= (Mask) (1 << v);
  }
  nz = z; nt = t; nT = T;
#endif
}

// Fast backward step when all forward successors survive (A[j+1] == F[j+1]),
// or when only one pending-carry quadrant is active (OK already intersected with G[p][p']).
// Avoids make_G and 4-quadrant masking completely (>92% of all backward steps).
template <bool NEED_REACH = true>
static inline uint64_t step_bwd_full(uint64_t Fj, uint64_t P, uint64_t OK,
                                     uint64_t &reach, uint64_t &Aop) {
  static const uint8_t SH_OF_IDX[16] = {0, 1, 2, 0, 0, 0, 8, 9, 10, 0, 0, 0, 16, 17, 18, 0};
  const uint64_t any = (Fj | (Fj >> 3) | (Fj >> 18) | (Fj >> 21)) & 0x71C7ULL;
  if (!any) { if constexpr (NEED_REACH) reach = 0; Aop = 0; return 0; }

  if (any == 0x71C7ULL) {
    if constexpr (NEED_REACH) {
      const uint64_t Px = P | (P << 1) | (P << 2);
      reach = (Px | (Px << 8) | (Px << 16)) & OK;
    }
    const uint64_t OKx = OK | (OK >> 1) | (OK >> 2);
    Aop = P & (OKx | (OKx >> 8) | (OKx >> 16));
    if (OK == ~0ULL) return Fj;
#if defined(__AVX512F__) && defined(__AVX512VL__)
    const __m512i vsh = _mm512_set_epi64(17, 16, 10, 9, 8, 2, 1, 0);
    const __m512i vPsh = _mm512_sllv_epi64(_mm512_set1_epi64((long long) P), vsh);
    const __mmask8 ka = _mm512_test_epi64_mask(vPsh, _mm512_set1_epi64((long long) OK));
    const bool a8 = ((P << 18) & OK) != 0;
    if (__builtin_expect(ka == 0xFFu && a8, 1)) return Fj;
    const uint64_t alive_any = unpack8_carry((unsigned) ka) | (a8 ? (1ULL << 14) : 0);
    return Fj & (alive_any | (alive_any << 3) | (alive_any << 18) | (alive_any << 21));
#elif defined(__AVX2__)
    const __m256i vP = _mm256_set1_epi64x((long long) P);
    const __m256i vOK = _mm256_set1_epi64x((long long) OK);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i v0 = _mm256_and_si256(_mm256_sllv_epi64(vP, _mm256_set_epi64x(8, 2, 1, 0)), vOK);
    const __m256i v1 = _mm256_and_si256(_mm256_sllv_epi64(vP, _mm256_set_epi64x(17, 16, 10, 9)), vOK);
    const unsigned a0 = (unsigned) (~_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(v0, zero)))) & 0xFu;
    const unsigned a1 = (unsigned) (~_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(v1, zero)))) & 0xFu;
    const bool a8 = ((P << 18) & OK) != 0;
    if (__builtin_expect((a0 & a1) == 0xFu && a8, 1)) return Fj;
    const uint64_t alive_any = unpack8_carry(a0 | (a1 << 4)) | (a8 ? (1ULL << 14) : 0);
    return Fj & (alive_any | (alive_any << 3) | (alive_any << 18) | (alive_any << 21));
#else
    uint64_t alive_any = 0;
    static const uint8_t ALL9[9] = {0, 1, 2, 6, 7, 8, 12, 13, 14};
    for (int i = 0; i < 9; i++) {
      const int idx = ALL9[i];
      if ((P << SH_OF_IDX[idx]) & OK) alive_any |= 1ULL << idx;
    }
    if (alive_any == 0x71C7ULL) return Fj;
    return Fj & (alive_any | (alive_any << 3) | (alive_any << 18) | (alive_any << 21));
#endif
  }

  if ((any & (any - 1)) == 0) {
    const int idx = __builtin_ctzll(any);
    const int sh = SH_OF_IDX[idx];
    const uint64_t base = (P << sh) & OK;
    if constexpr (NEED_REACH) reach = base;
    Aop = base >> sh;
    return base ? Fj : 0;
  }

#if defined(__AVX512F__) && defined(__AVX512VL__)
  const __m512i vsh = _mm512_set_epi64(17, 16, 10, 9, 8, 2, 1, 0);
  const __mmask8 kany = (__mmask8) pack8_carry(any);
  const __m512i vbase = _mm512_maskz_and_epi64(
      kany, _mm512_sllv_epi64(_mm512_set1_epi64((long long) P), vsh), _mm512_set1_epi64((long long) OK));
  const __mmask8 ka = _mm512_test_epi64_mask(vbase, vbase);
  uint64_t r_acc = NEED_REACH ? (uint64_t) _mm512_reduce_or_epi64(vbase) : 0;
  uint64_t a_acc = (uint64_t) _mm512_reduce_or_epi64(_mm512_srlv_epi64(vbase, vsh));
  uint64_t alive_any = unpack8_carry((unsigned) ka);
  if ((any >> 14) & 1) {
    const uint64_t b8 = (P << 18) & OK;
    if (b8) {
      alive_any |= 1ULL << 14;
      if constexpr (NEED_REACH) r_acc |= b8;
      a_acc |= b8 >> 18;
    }
  }
  if constexpr (NEED_REACH) reach = r_acc;
  Aop = a_acc;
  if (alive_any == any) return Fj;
  return Fj & (alive_any | (alive_any << 3) | (alive_any << 18) | (alive_any << 21));
#elif defined(__AVX2__)
  const __m256i vP = _mm256_set1_epi64x((long long) P);
  const __m256i vOK = _mm256_set1_epi64x((long long) OK);
  const __m256i zero = _mm256_setzero_si256();
  const unsigned k8 = (unsigned) pack8_carry(any);
  __m256i vr = zero, va = zero;
  unsigned a0 = 0, a1 = 0;
  if (const unsigned k0 = k8 & 0xFu) {
    const __m256i vsh0 = _mm256_set_epi64x(8, 2, 1, 0);
    const __m256i lm = _mm256_load_si256((const __m256i *) TAB.lane_mask4[k0]);
    const __m256i vb = _mm256_and_si256(_mm256_and_si256(_mm256_sllv_epi64(vP, vsh0), vOK), lm);
    a0 = (unsigned) (~_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(vb, zero)))) & 0xFu;
    if constexpr (NEED_REACH) vr = vb;
    va = _mm256_srlv_epi64(vb, vsh0);
  }
  if (const unsigned k1 = k8 >> 4) {
    const __m256i vsh1 = _mm256_set_epi64x(17, 16, 10, 9);
    const __m256i lm = _mm256_load_si256((const __m256i *) TAB.lane_mask4[k1]);
    const __m256i vb = _mm256_and_si256(_mm256_and_si256(_mm256_sllv_epi64(vP, vsh1), vOK), lm);
    a1 = (unsigned) (~_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(vb, zero)))) & 0xFu;
    if constexpr (NEED_REACH) vr = _mm256_or_si256(vr, vb);
    va = _mm256_or_si256(va, _mm256_srlv_epi64(vb, vsh1));
  }
  auto red_or256 = [](const __m256i v) -> uint64_t {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    const __m128i o = _mm_or_si128(lo, hi);
    return (uint64_t) _mm_cvtsi128_si64(o) | (uint64_t) _mm_extract_epi64(o, 1);
  };
  uint64_t r_acc = NEED_REACH ? red_or256(vr) : 0;
  uint64_t a_acc = red_or256(va);
  uint64_t alive_any = unpack8_carry(a0 | (a1 << 4));
  if ((any >> 14) & 1) {
    const uint64_t b8 = (P << 18) & OK;
    if (b8) {
      alive_any |= 1ULL << 14;
      if constexpr (NEED_REACH) r_acc |= b8;
      a_acc |= b8 >> 18;
    }
  }
  if constexpr (NEED_REACH) reach = r_acc;
  Aop = a_acc;
  if (alive_any == any) return Fj;
  return Fj & (alive_any | (alive_any << 3) | (alive_any << 18) | (alive_any << 21));
#else
  uint64_t alive_any = 0, r_acc = 0, a_acc = 0;
  for (uint64_t a = any; a; a &= a - 1) {
    const int idx = __builtin_ctzll(a);
    const int sh = SH_OF_IDX[idx];
    const uint64_t base = (P << sh) & OK;
    if (base) {
      alive_any |= 1ULL << idx;
      if constexpr (NEED_REACH) r_acc |= base;
      a_acc |= base >> sh;
    }
  }
  if constexpr (NEED_REACH) reach = r_acc;
  Aop = a_acc;
  if (alive_any == any) return Fj;
  return Fj & (alive_any | (alive_any << 3) | (alive_any << 18) | (alive_any << 21));
#endif
}

// One backward step: states of Fj that reach G through (P, OK).
// Returns alive_in and sets `reach` (allowed totals) and `Aop` (allowed operand sums).
template <bool NEED_REACH = true>
static inline uint64_t step_bwd(uint64_t Fj, uint64_t P, uint64_t OK, const uint64_t G[2][2],
                                uint64_t &reach, uint64_t &Aop) {
  const uint64_t m00 = Fj & 0x71C7ULL;
  const uint64_t m10 = (Fj >> 3) & 0x71C7ULL;
  const uint64_t m01 = (Fj >> 18) & 0x71C7ULL;
  const uint64_t m11 = (Fj >> 21) & 0x71C7ULL;
  if (!(m10 | m01 | m11)) return step_bwd_full<NEED_REACH>(Fj, P, OK & G[0][0], reach, Aop);
  const uint64_t any = m00 | m10 | m01 | m11;
  uint64_t alive_in = 0, r_acc = 0, a_acc = 0;

#if defined(__AVX512F__) && defined(__AVX512VL__)
  // Quadrant-outer 8-lane AVX-512: zero stack spills, single final reduction for reach & Aop.
  const __m512i vsh = _mm512_set_epi64(17, 16, 10, 9, 8, 2, 1, 0);
  if (any & 0x31C7ULL) {
    const __m512i vbase = _mm512_and_si512(
        _mm512_sllv_epi64(_mm512_set1_epi64((long long) P), vsh),
        _mm512_set1_epi64((long long) OK));
    __m512i vreach = _mm512_setzero_si512();
    auto do_quad = [&](uint64_t mq, uint64_t Gq, int qoff) {
      const uint64_t m8 = mq & 0x31C7ULL;
      if (!m8) return;
      const __m512i vt = _mm512_maskz_and_epi64((__mmask8) pack8_carry(m8), vbase, _mm512_set1_epi64((long long) Gq));
      const __mmask8 ka = _mm512_test_epi64_mask(vt, vt);
      alive_in |= unpack8_carry((unsigned) ka) << qoff;
      vreach = _mm512_or_si512(vreach, vt);
    };
    do_quad(m00, G[0][0], 0);
    do_quad(m10, G[1][0], 3);
    do_quad(m01, G[0][1], 18);
    do_quad(m11, G[1][1], 21);
    if constexpr (NEED_REACH) r_acc = (uint64_t) _mm512_reduce_or_epi64(vreach);
    a_acc = (uint64_t) _mm512_reduce_or_epi64(_mm512_srlv_epi64(vreach, vsh));
  }
  if ((any >> 14) & 1) {
    const uint64_t base = (P << 18) & OK;
    if (base) {
      uint64_t r8 = 0;
      if ((m00 >> 14) & 1) { uint64_t t = base & G[0][0]; if (t) { alive_in |= 1ULL << 14; r8 |= t; } }
      if ((m10 >> 14) & 1) { uint64_t t = base & G[1][0]; if (t) { alive_in |= 1ULL << 17; r8 |= t; } }
      if ((m01 >> 14) & 1) { uint64_t t = base & G[0][1]; if (t) { alive_in |= 1ULL << 32; r8 |= t; } }
      if ((m11 >> 14) & 1) { uint64_t t = base & G[1][1]; if (t) { alive_in |= 1ULL << 35; r8 |= t; } }
      if constexpr (NEED_REACH) r_acc |= r8;
      a_acc |= r8 >> 18;
    }
  }
#elif defined(__AVX2__)
  const __m256i vP = _mm256_set1_epi64x((long long) P);
  const __m256i vOK = _mm256_set1_epi64x((long long) OK);
  const __m256i zero = _mm256_setzero_si256();
  __m256i vr = zero, va = zero;
  if (any & 0x0047ULL) {
    const __m256i vsh0 = _mm256_set_epi64x(8, 2, 1, 0);
    const __m256i vbase0 = _mm256_and_si256(_mm256_sllv_epi64(vP, vsh0), vOK);
    __m256i vr0 = zero;
    auto do_g0 = [&](uint64_t mq, uint64_t Gq, int qoff) {
      const unsigned k0 = (unsigned) ((mq & 7ULL) | ((mq >> 3) & 8ULL));
      if (!k0) return;
      const __m256i lm = _mm256_load_si256((const __m256i *) TAB.lane_mask4[k0]);
      const __m256i vt = _mm256_and_si256(_mm256_and_si256(vbase0, _mm256_set1_epi64x((long long) Gq)), lm);
      const unsigned a0 = (unsigned) (~_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(vt, zero)))) & 0xFu;
      alive_in |= unpack8_carry(a0) << qoff;
      vr0 = _mm256_or_si256(vr0, vt);
    };
    do_g0(m00, G[0][0], 0);
    do_g0(m10, G[1][0], 3);
    do_g0(m01, G[0][1], 18);
    do_g0(m11, G[1][1], 21);
    if constexpr (NEED_REACH) vr = vr0;
    va = _mm256_srlv_epi64(vr0, vsh0);
  }
  if (any & 0x3180ULL) {
    const __m256i vsh1 = _mm256_set_epi64x(17, 16, 10, 9);
    const __m256i vbase1 = _mm256_and_si256(_mm256_sllv_epi64(vP, vsh1), vOK);
    __m256i vr1 = zero;
    auto do_g1 = [&](uint64_t mq, uint64_t Gq, int qoff) {
      const unsigned k1 = (unsigned) (((mq >> 7) & 3ULL) | ((mq >> 10) & 0xCULL));
      if (!k1) return;
      const __m256i lm = _mm256_load_si256((const __m256i *) TAB.lane_mask4[k1]);
      const __m256i vt = _mm256_and_si256(_mm256_and_si256(vbase1, _mm256_set1_epi64x((long long) Gq)), lm);
      const unsigned a1 = (unsigned) (~_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(vt, zero)))) & 0xFu;
      alive_in |= unpack8_carry(a1 << 4) << qoff;
      vr1 = _mm256_or_si256(vr1, vt);
    };
    do_g1(m00, G[0][0], 0);
    do_g1(m10, G[1][0], 3);
    do_g1(m01, G[0][1], 18);
    do_g1(m11, G[1][1], 21);
    if constexpr (NEED_REACH) vr = _mm256_or_si256(vr, vr1);
    va = _mm256_or_si256(va, _mm256_srlv_epi64(vr1, vsh1));
  }
  auto red_or256 = [](const __m256i v) -> uint64_t {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    const __m128i o = _mm_or_si128(lo, hi);
    return (uint64_t) _mm_cvtsi128_si64(o) | (uint64_t) _mm_extract_epi64(o, 1);
  };
  if constexpr (NEED_REACH) r_acc = red_or256(vr);
  a_acc = red_or256(va);
  if ((any >> 14) & 1) {
    const uint64_t base = (P << 18) & OK;
    if (base) {
      uint64_t r8 = 0;
      if ((m00 >> 14) & 1) { uint64_t t = base & G[0][0]; if (t) { alive_in |= 1ULL << 14; r8 |= t; } }
      if ((m10 >> 14) & 1) { uint64_t t = base & G[1][0]; if (t) { alive_in |= 1ULL << 17; r8 |= t; } }
      if ((m01 >> 14) & 1) { uint64_t t = base & G[0][1]; if (t) { alive_in |= 1ULL << 32; r8 |= t; } }
      if ((m11 >> 14) & 1) { uint64_t t = base & G[1][1]; if (t) { alive_in |= 1ULL << 35; r8 |= t; } }
      if constexpr (NEED_REACH) r_acc |= r8;
      a_acc |= r8 >> 18;
    }
  }
#else
  static const uint8_t SH_OF_IDX[16] = {0, 1, 2, 0, 0, 0, 8, 9, 10, 0, 0, 0, 16, 17, 18, 0};
  for (uint64_t a = any; a; a &= a - 1) {
    const int idx = __builtin_ctzll(a);
    const int sh = SH_OF_IDX[idx];
    const uint64_t base = (P << sh) & OK;
    if (!base) continue;
    const unsigned q4 = (unsigned) (((m00 >> idx) & 1ULL)
                                  | (((m10 >> idx) & 1ULL) << 1)
                                  | (((m01 >> idx) & 1ULL) << 2)
                                  | (((m11 >> idx) & 1ULL) << 3));
    for (unsigned qm = q4; qm; qm &= qm - 1) {
      const int q = __builtin_ctz(qm);
      const uint64_t tot = base & G[q & 1][q >> 1];
      if (tot) {
        static const uint8_t QOFF[4] = {0, 3, 18, 21};
        alive_in |= 1ULL << (idx + QOFF[q]);
        if constexpr (NEED_REACH) r_acc |= tot;
        a_acc |= tot >> sh;
      }
    }
  }
#endif
  if constexpr (NEED_REACH) reach = r_acc;
  Aop = a_acc;
  return alive_in;
}

// Carry states before a column that agree with the masks of the carries
// entering it: t of the column below, T of two below, and the still pending
// T of the column below.
static inline uint64_t boundary_states(Mask mt, Mask mT2, Mask mp) {
  const uint64_t bc = TAB.bound_c[((unsigned) mt << 4) | (unsigned) mT2];
  return (-(uint64_t)(mp & 1) & bc)
       | (-(uint64_t)((mp >> 1) & 1) & (bc << 3))
       | (-(uint64_t)((mp >> 2) & 1) & (bc << 18))
       | (-(uint64_t)((mp >> 3) & 1) & (bc << 21));
}

// ---------------------------------------------------------------------------
// A whole modular addition  z = op[0] + ... + op[n-1]  (mod 2^32) for both
// computations at once, in the column-compressor form used by the encoder:
//
//   column j:  sum_k op[k][j] + t[j-1] + T[j-2]  =  z[j] + 2*t[j] + 4*T[j]
//
// hasT bit j says whether column j has a high carry output.
// ---------------------------------------------------------------------------
struct AdderMasks {
  int n;         // number of operands (2..5)
  uint32_t hasT; // bit j set: column j produces T[j]
  Mask op[5][32];
  Mask z[32], t[32], T[32];
};

// Exact domain filtering of columns lo..hi (inclusive).  Columns outside the
// window are ignored except for the carry masks on its lower boundary
// (t[lo-1], T[lo-2], T[lo-1]), which are treated as inputs.  With lo = 0 and
// hi = 31 this is exact for the whole addition.  Returns false on conflict.
// On success `out` holds the pruned masks for every pair bit of the window
// (and the boundary carries); entries outside are copied from `in`.
bool adder_filter(const AdderMasks &in, int lo, int hi, AdderMasks &out);

// Is there any assignment of the window's columns inside the masks?  (The
// forward half of adder_filter; no pruned masks are produced.)
bool adder_feasible(const AdderMasks &in, int lo, int hi);

// Reference implementation by exhaustive enumeration, for tests only.
bool adder_filter_bruteforce(const AdderMasks &in, int width, AdderMasks &out);

} // namespace shaman
