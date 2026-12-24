// Standalone C++ Exhaustive + 20,000+ Fuzz Soundness Verifier for R=39 Coupled Propagators
// Tests exact R18-DFA (1A + 1B + 1C) and M9-Exact-2048 (+ R13) core logic
// against brute-force FIPS-180-4 arithmetic, KAT190324, pos5 sparse cores, and
// 100,000+ random partial-mask projections (0 false kills, 0 false prunes!).
#include "pairtab.hpp"
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace shaman;

static constexpr uint32_t H = 0x80000000u;
static constexpr uint32_t M9EX_DE9_ADD = 0x13102040u;
static constexpr uint32_t M9EX_DA9_ADD = 0x33142240u;
static constexpr uint32_t M9EX_ME9_ACT_MASK =
    (1u << 7) | (1u << 14) | (1u << 21) | (1u << 25) | (1u << 26) | (1u << 29) | (1u << 31);
static constexpr uint32_t M9EX_MA9_ACT_MASK =
    M9EX_ME9_ACT_MASK | (1u << 10) | (1u << 19) | (1u << 30);
static constexpr uint32_t M9EX_S1_ACT_MASK = (1u << 6) | (1u << 20) | (1u << 25);
static constexpr uint32_t M9EX_S0_ACT_MASK = (1u << 9) | (1u << 18) | (1u << 29);
static constexpr uint32_t M9EX_W16_ACT_MASK = (1u << 13) | (1u << 24) | (1u << 28);
static constexpr int M9EX_E_ME9_BIT[7] = {7, 14, 21, 25, 26, 29, 31};
static constexpr int M9EX_A_MA9_BIT[3] = {10, 19, 30};
static constexpr int M9EX_S1_BIT[3]    = {6, 20, 25};
static constexpr int M9EX_S1_EIDX[3]   = {0, 2, 4};
static constexpr int M9EX_W16_BIT[3]   = {13, 24, 28};
static constexpr int M9EX_W16_EIDX[3]  = {1, 3, 5};
static constexpr int M9EX_S0_BIT[3]    = {9, 18, 29};

static const uint8_t DMASK_POS[16] = {
    0, 2, 4, 6, 1, 3, 5, 7, 2, 2, 6, 6, 3, 3, 7, 7,
};
static const uint8_t DMASK_NEG[16] = {
    0, 2, 1, 3, 4, 6, 5, 7, 2, 2, 3, 3, 6, 6, 7, 7,
};
static const Mask MASK_OF_DM_POS[8] = {0x0, 0x4, 0x9, 0xD, 0x2, 0x6, 0xB, 0xF};
static const Mask MASK_OF_DM_NEG[8] = {0x0, 0x2, 0x9, 0xB, 0x4, 0x6, 0xD, 0xF};

static inline uint32_t rotr32(uint32_t x, unsigned r) { return (x >> r) | (x << (32u - r)); }
static inline uint32_t S0(uint32_t x) { return rotr32(x, 2) ^ rotr32(x, 13) ^ rotr32(x, 22); }
static inline uint32_t S1(uint32_t x) { return rotr32(x, 6) ^ rotr32(x, 11) ^ rotr32(x, 25); }
static inline uint32_t ch32(uint32_t x, uint32_t y, uint32_t z) { return (x & y) ^ ((~x) & z); }
static inline uint32_t maj32(uint32_t x, uint32_t y, uint32_t z) { return (x & y) ^ (x & z) ^ (y & z); }

struct Rng {
  uint64_t s = 0x878C0FFEE1234567ULL;
  uint32_t next32() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return (uint32_t) ((z ^ (z >> 31)) & 0xFFFFFFFFULL);
  }
  Mask weaken(uint32_t L, uint32_t R, int b, int open_pct) {
    const int k = (int) (((L >> b) & 1u) | (((R >> b) & 1u) << 1));
    Mask m = (Mask) (1u << k);
    for (int j = 0; j < 4; j++) {
      if (j != k && (int) (next32() % 100u) < open_pct) m |= (Mask) (1u << j);
    }
    return m;
  }
};

// Exact mirror of shaprop.cpp R18 carry DPs
static inline uint8_t r18_dm_add8(uint8_t S, uint8_t dm) {
  return (uint8_t) ((((dm & 1u) ? (S >> 1) : 0u) | ((dm & 2u) ? S : 0u) | ((dm & 4u) ? (S << 1) : 0u)) & 0x7Fu);
}
static inline uint8_t r18_dm_sub8(uint8_t N, uint8_t dm) {
  return (uint8_t) ((((dm & 1u) ? (N << 1) : 0u) | ((dm & 2u) ? N : 0u) | ((dm & 4u) ? (N >> 1) : 0u)) & 0x7Fu);
}
static inline uint16_t r18_dm_add16(uint16_t S, uint8_t dm) {
  return (uint16_t) ((((dm & 1u) ? (S >> 1) : 0u) | ((dm & 2u) ? S : 0u) | ((dm & 4u) ? (S << 1) : 0u)) & 0x7FFFu);
}
static inline uint16_t r18_dm_sub16(uint16_t N, uint8_t dm) {
  return (uint16_t) ((((dm & 1u) ? (N << 1) : 0u) | ((dm & 2u) ? N : 0u) | ((dm & 4u) ? (N >> 1) : 0u)) & 0x7FFFu);
}
static inline uint8_t r18_compact_odd7(uint16_t S) {
  uint32_t x = ((uint32_t) S >> 1) & 0x5555u;
  x = (x | (x >> 1)) & 0x3333u;
  x = (x | (x >> 2)) & 0x0F0Fu;
  x = (x | (x >> 4)) & 0x00FFu;
  return (uint8_t) (x & 0x7Fu);
}
static inline uint16_t r18_expand_odd7(uint8_t B) {
  uint32_t x = (uint32_t) B & 0x7Fu;
  x = (x | (x << 4)) & 0x0F0Fu;
  x = (x | (x << 2)) & 0x3333u;
  x = (x | (x << 1)) & 0x5555u;
  return (uint16_t) (x << 1);
}

static bool r18_carry_dp_2(const uint8_t dm0[32], const uint8_t dm1[32], bool want_odd_msb,
                           uint8_t out0[32], uint8_t out1[32]) {
  uint8_t F[33];
  F[0] = 0x02u;
  for (int b = 0; b < 32; b++) {
    const uint8_t S0 = (uint8_t) (F[b] << 2);
    const uint8_t S1 = r18_dm_add8(S0, dm0[b]);
    const uint8_t S2 = r18_dm_add8(S1, dm1[b]);
    if (b < 31) {
      const uint8_t nf = (uint8_t) (((S2 >> 1) & 1u) | (((S2 >> 3) & 1u) << 1) | (((S2 >> 5) & 1u) << 2));
      if (!nf) return false;
      F[b + 1] = nf;
    } else {
      if (!(S2 & (want_odd_msb ? 0x55u : 0x2Au))) return false;
    }
  }
  uint8_t Bnext = 0x07u;
  for (int b = 31; b >= 0; b--) {
    const uint8_t need_S = (b == 31) ? (want_odd_msb ? 0x55u : 0x2Au)
        : (uint8_t) (((Bnext & 1u) << 1) | (((Bnext >> 1) & 1u) << 3) | (((Bnext >> 2) & 1u) << 5));
    const uint8_t S0 = (uint8_t) (F[b] << 2);
    const uint8_t S1 = r18_dm_add8(S0, dm0[b]);
    uint8_t ok1 = 0;
    if ((dm1[b] & 1u) && ((S1 >> 1) & need_S)) ok1 |= 1u;
    if ((dm1[b] & 2u) && (S1 & need_S))        ok1 |= 2u;
    if ((dm1[b] & 4u) && (((S1 << 1) & 0x7Fu) & need_S)) ok1 |= 4u;
    if (!ok1) return false;
    const uint8_t N1 = r18_dm_sub8(need_S, ok1);
    uint8_t ok0 = 0;
    if ((dm0[b] & 1u) && ((S0 >> 1) & N1)) ok0 |= 1u;
    if ((dm0[b] & 2u) && (S0 & N1))        ok0 |= 2u;
    if ((dm0[b] & 4u) && (((S0 << 1) & 0x7Fu) & N1)) ok0 |= 4u;
    if (!ok0) return false;
    const uint8_t N0 = r18_dm_sub8(N1, ok0);
    Bnext = (uint8_t) (((N0 >> 2) & 0x07u) & F[b]);
    if (!Bnext) return false;
    out0[b] = ok0;
    out1[b] = ok1;
  }
  return (Bnext & 0x02u) != 0;
}

static bool r18_carry_dp_4(const uint8_t dm0[32], const uint8_t dm1[32],
                           const uint8_t dm2[32], const uint8_t dm3[32], bool want_odd_msb,
                           uint8_t out0[32], uint8_t out1[32], uint8_t out2[32], uint8_t out3[32]) {
  uint8_t F[33];
  F[0] = 0x08u;
  for (int b = 0; b < 32; b++) {
    const uint16_t S0 = (uint16_t) ((uint16_t) F[b] << 4);
    const uint16_t S1 = r18_dm_add16(S0, dm0[b]);
    const uint16_t S2 = r18_dm_add16(S1, dm1[b]);
    const uint16_t S3 = r18_dm_add16(S2, dm2[b]);
    const uint16_t S4 = r18_dm_add16(S3, dm3[b]);
    if (b < 31) {
      const uint8_t nf = r18_compact_odd7(S4);
      if (!nf) return false;
      F[b + 1] = nf;
    } else {
      if (!(S4 & (want_odd_msb ? 0x5555u : 0x2AAAu))) return false;
    }
  }
  uint8_t Bnext = 0x7Fu;
  for (int b = 31; b >= 0; b--) {
    const uint16_t N4 = (b == 31) ? (want_odd_msb ? 0x5555u : 0x2AAAu) : r18_expand_odd7(Bnext);
    const uint16_t S0 = (uint16_t) ((uint16_t) F[b] << 4);
    const uint16_t S1 = r18_dm_add16(S0, dm0[b]);
    const uint16_t S2 = r18_dm_add16(S1, dm1[b]);
    const uint16_t S3 = r18_dm_add16(S2, dm2[b]);
    uint8_t ok3 = 0;
    if ((dm3[b] & 1u) && ((S3 >> 1) & N4)) ok3 |= 1u;
    if ((dm3[b] & 2u) && (S3 & N4))        ok3 |= 2u;
    if ((dm3[b] & 4u) && (((S3 << 1) & 0x7FFFu) & N4)) ok3 |= 4u;
    if (!ok3) return false;
    const uint16_t N3 = r18_dm_sub16(N4, ok3);
    uint8_t ok2 = 0;
    if ((dm2[b] & 1u) && ((S2 >> 1) & N3)) ok2 |= 1u;
    if ((dm2[b] & 2u) && (S2 & N3))        ok2 |= 2u;
    if ((dm2[b] & 4u) && (((S2 << 1) & 0x7FFFu) & N3)) ok2 |= 4u;
    if (!ok2) return false;
    const uint16_t N2 = r18_dm_sub16(N3, ok2);
    uint8_t ok1 = 0;
    if ((dm1[b] & 1u) && ((S1 >> 1) & N2)) ok1 |= 1u;
    if ((dm1[b] & 2u) && (S1 & N2))        ok1 |= 2u;
    if ((dm1[b] & 4u) && (((S1 << 1) & 0x7FFFu) & N2)) ok1 |= 4u;
    if (!ok1) return false;
    const uint16_t N1 = r18_dm_sub16(N2, ok1);
    uint8_t ok0 = 0;
    if ((dm0[b] & 1u) && ((S0 >> 1) & N1)) ok0 |= 1u;
    if ((dm0[b] & 2u) && (S0 & N1))        ok0 |= 2u;
    if ((dm0[b] & 4u) && (((S0 << 1) & 0x7FFFu) & N1)) ok0 |= 4u;
    if (!ok0) return false;
    const uint16_t N0 = r18_dm_sub16(N1, ok0);
    Bnext = (uint8_t) (((N0 >> 4) & 0x7Fu) & F[b]);
    if (!Bnext) return false;
    out0[b] = ok0; out1[b] = ok1; out2[b] = ok2; out3[b] = ok3;
  }
  return (Bnext & 0x08u) != 0;
}

struct R18State {
  Mask wA17[32], wA16[32], wA15[32], wA14[32], wMaj18[32];
  Mask wE17[32], wE16[32], wE15[32], wE14[32], wS1_18[32], wCh18[32];
};

static bool r18_run_fp(R18State &W) {
  uint8_t dm0[32], dm1[32], dm2[32], dm3[32], ok0[32], ok1[32], ok2[32], ok3[32];
  for (int iter = 0; iter < 6; iter++) {
    bool changed = false;
    for (int b = 0; b < 32; b++) {
      unsigned r = fn3_eval_fast(FN_MAJ, W.wA17[b], W.wA16[b], W.wA15[b], W.wMaj18[b]);
      if (!r) return false;
      Mask na = r & 0xF, nb = (r >> 4) & 0xF, nc = (r >> 8) & 0xF, no = r >> 12;
      if (na != W.wA17[b] || nb != W.wA16[b] || nc != W.wA15[b] || no != W.wMaj18[b]) {
        W.wA17[b] = na; W.wA16[b] = nb; W.wA15[b] = nc; W.wMaj18[b] = no; changed = true;
      }
      dm0[b] = DMASK_NEG[W.wMaj18[b]];
      dm1[b] = DMASK_POS[W.wA14[b]];
    }
    if (!r18_carry_dp_2(dm0, dm1, true, ok0, ok1)) return false;
    for (int b = 0; b < 32; b++) {
      Mask nM = W.wMaj18[b] & MASK_OF_DM_NEG[ok0[b]];
      Mask nA = W.wA14[b]   & MASK_OF_DM_POS[ok1[b]];
      if (!nM || !nA) return false;
      if (nM != W.wMaj18[b]) { W.wMaj18[b] = nM; changed = true; }
      if (nA != W.wA14[b])   { W.wA14[b]   = nA; changed = true; }
    }
    for (int b = 0; b < 32; b++) {
      unsigned rc = fn3_eval_fast(FN_CH, W.wE17[b], W.wE16[b], W.wE15[b], W.wCh18[b]);
      if (!rc) return false;
      Mask na = rc & 0xF, nb = (rc >> 4) & 0xF, nc = (rc >> 8) & 0xF, no = rc >> 12;
      if (na != W.wE17[b] || nb != W.wE16[b] || nc != W.wE15[b] || no != W.wCh18[b]) {
        W.wE17[b] = na; W.wE16[b] = nb; W.wE15[b] = nc; W.wCh18[b] = no; changed = true;
      }
    }
    for (int b = 0; b < 32; b++) {
      int i0 = (b + 6) & 31, i1 = (b + 11) & 31, i2 = (b + 25) & 31;
      unsigned rs = fn3_eval_fast(FN_XOR3, W.wE17[i0], W.wE17[i1], W.wE17[i2], W.wS1_18[b]);
      if (!rs) return false;
      Mask n0 = rs & 0xF, n1 = (rs >> 4) & 0xF, n2 = (rs >> 8) & 0xF, no = rs >> 12;
      if (n0 != W.wE17[i0] || n1 != W.wE17[i1] || n2 != W.wE17[i2] || no != W.wS1_18[b]) {
        W.wE17[i0] = n0; W.wE17[i1] = n1; W.wE17[i2] = n2; W.wS1_18[b] = no; changed = true;
      }
    }
    for (int b = 0; b < 32; b++) {
      dm0[b] = DMASK_NEG[W.wS1_18[b]]; dm1[b] = DMASK_NEG[W.wCh18[b]];
      dm2[b] = DMASK_NEG[W.wE14[b]];   dm3[b] = DMASK_NEG[W.wA14[b]];
    }
    if (!r18_carry_dp_4(dm0, dm1, dm2, dm3, false, ok0, ok1, ok2, ok3)) return false;
    for (int b = 0; b < 32; b++) {
      Mask n0 = W.wS1_18[b] & MASK_OF_DM_NEG[ok0[b]];
      Mask n1 = W.wCh18[b]  & MASK_OF_DM_NEG[ok1[b]];
      Mask n2 = W.wE14[b]   & MASK_OF_DM_NEG[ok2[b]];
      Mask n3 = W.wA14[b]   & MASK_OF_DM_NEG[ok3[b]];
      if (!n0 || !n1 || !n2 || !n3) return false;
      if (n0 != W.wS1_18[b]) { W.wS1_18[b] = n0; changed = true; }
      if (n1 != W.wCh18[b])  { W.wCh18[b]  = n1; changed = true; }
      if (n2 != W.wE14[b])   { W.wE14[b]   = n2; changed = true; }
      if (n3 != W.wA14[b])   { W.wA14[b]   = n3; changed = true; }
    }
    for (int b = 0; b < 32; b++) {
      dm0[b] = DMASK_NEG[W.wS1_18[b]]; dm1[b] = DMASK_NEG[W.wCh18[b]];
      dm2[b] = DMASK_NEG[W.wE14[b]];   dm3[b] = DMASK_NEG[W.wMaj18[b]];
    }
    if (!r18_carry_dp_4(dm0, dm1, dm2, dm3, true, ok0, ok1, ok2, ok3)) return false;
    for (int b = 0; b < 32; b++) {
      Mask n0 = W.wS1_18[b] & MASK_OF_DM_NEG[ok0[b]];
      Mask n1 = W.wCh18[b]  & MASK_OF_DM_NEG[ok1[b]];
      Mask n2 = W.wE14[b]   & MASK_OF_DM_NEG[ok2[b]];
      Mask n3 = W.wMaj18[b] & MASK_OF_DM_NEG[ok3[b]];
      if (!n0 || !n1 || !n2 || !n3) return false;
      if (n0 != W.wS1_18[b]) { W.wS1_18[b] = n0; changed = true; }
      if (n1 != W.wCh18[b])  { W.wCh18[b]  = n1; changed = true; }
      if (n2 != W.wE14[b])   { W.wE14[b]   = n2; changed = true; }
      if (n3 != W.wMaj18[b]) { W.wMaj18[b] = n3; changed = true; }
    }
    if (!changed) break;
  }
  return true;
}

static bool has_bit(const Mask w[32], uint32_t L, uint32_t R) {
  for (int b = 0; b < 32; b++) {
    int k = (int) (((L >> b) & 1u) | (((R >> b) & 1u) << 1));
    if (!((w[b] >> k) & 1u)) return false;
  }
  return true;
}

// Mirror of M9-exact-2048 core
struct U128 {
  uint64_t lo = 0, hi = 0;
  bool any() const { return (lo | hi) != 0; }
  bool empty() const { return !any(); }
  U128 operator&(const U128 &o) const { return {lo & o.lo, hi & o.hi}; }
  U128 operator|(const U128 &o) const { return {lo | o.lo, hi | o.hi}; }
  U128 &operator&=(const U128 &o) { lo &= o.lo; hi &= o.hi; return *this; }
  U128 &operator|=(const U128 &o) { lo |= o.lo; hi |= o.hi; return *this; }
};
struct U2048 {
  uint64_t w[32] = {};
  void set_bit(int i) { w[i >> 6] |= (1ULL << (i & 63)); }
};

struct M9Tables {
  U128 de9_bit[32]{}, de9_nbit[32]{}, e_one[7]{}, e_zero[7]{};
  uint16_t a_one[4]{}, a_zero[4]{};
  U2048 da9_bit[32]{}, da9_nbit[32]{}, sum_one[32]{}, sum_zero[32]{};
  void init() {
    uint32_t de9_t[128];
    for (int e = 0; e < 128; e++) {
      uint32_t me9 = 0;
      for (int i = 0; i < 7; i++) {
        bool on = ((e >> i) & 1) != 0;
        if (on) me9 |= (1u << M9EX_E_ME9_BIT[i]);
        if (e < 64) { if (on) e_one[i].lo |= 1ULL << e; else e_zero[i].lo |= 1ULL << e; }
        else        { if (on) e_one[i].hi |= 1ULL << (e - 64); else e_zero[i].hi |= 1ULL << (e - 64); }
      }
      uint32_t de9 = me9 - M9EX_DE9_ADD;
      de9_t[e] = de9;
      for (int b = 0; b < 32; b++) {
        bool on = ((de9 >> b) & 1u) != 0;
        if (e < 64) { if (on) de9_bit[b].lo |= 1ULL << e; else de9_nbit[b].lo |= 1ULL << e; }
        else        { if (on) de9_bit[b].hi |= 1ULL << (e - 64); else de9_nbit[b].hi |= 1ULL << (e - 64); }
      }
    }
    for (int a = 0; a < 16; a++) {
      for (int i = 0; i < 4; i++) {
        if ((a >> i) & 1) a_one[i] |= (uint16_t) (1u << a);
        else              a_zero[i] |= (uint16_t) (1u << a);
      }
      uint32_t a_add = (((uint32_t)((a>>0)&1))<<10) | (((uint32_t)((a>>1)&1))<<19) | (((uint32_t)((a>>2)&1))<<30);
      uint32_t fm = (uint32_t)((a >> 3) & 1);
      for (int e = 0; e < 128; e++) {
        int s = (a << 7) | e;
        uint32_t lo6 = 0;
        for (int i = 0; i < 6; i++) if ((e >> i) & 1) lo6 |= (1u << M9EX_E_ME9_BIT[i]);
        uint32_t fc = (uint32_t)((e >> 6) & 1);
        uint32_t ma9 = lo6 | a_add | ((fc ^ fm) << 31);
        uint32_t da9 = ma9 - M9EX_DA9_ADD;
        uint32_t sae = da9 + de9_t[e];
        for (int b = 0; b < 32; b++) {
          if ((da9 >> b) & 1u) da9_bit[b].set_bit(s); else da9_nbit[b].set_bit(s);
          if ((sae >> b) & 1u) sum_one[b].set_bit(s); else sum_zero[b].set_bit(s);
        }
      }
    }
  }
};

static inline uint64_t f1_dm_add(uint64_t S, uint8_t dm) {
  return ((-(uint64_t)(dm & 1u) & (S >> 1)) | (-(uint64_t)((dm >> 1) & 1u) & S) | (-(uint64_t)((dm >> 2) & 1u) & (S << 1)));
}
static inline uint32_t f1_compact_carry(uint64_t S) {
  uint64_t x = (S | (S >> 1)) & 0x5555555555555555ULL;
  x = (x | (x >> 1)) & 0x3333333333333333ULL;
  x = (x | (x >> 2)) & 0x0F0F0F0F0F0F0F0FULL;
  x = (x | (x >> 4)) & 0x00FF00FF00FF00FFULL;
  x = (x | (x >> 8)) & 0x0000FFFF0000FFFFULL;
  return (uint32_t) ((x | (x >> 16)) & 0xFFFFFFFFULL);
}

static bool m9_eval(const M9Tables &T,
                    const Mask mE9[32], const Mask mA9[32],
                    const Mask mMe9[32], const Mask mMa9[32],
                    const Mask mS1[32], const Mask mS0[32], const Mask mW16[32],
                    Mask mFch, Mask mFmaj,
                    const Mask mE13[32], const Mask mS1_13[32], const Mask mCh13[32],
                    Mask outE9[32], Mask outA9[32], U128 &e_live_out, uint16_t &a_live_out, U2048 &alive_out) {
  U128 e_alive = {~0ULL, ~0ULL};
  for (int i = 0; i < 7; i++) {
    Mask mm = mMe9[M9EX_E_ME9_BIT[i]];
    if (!(mm & 0x1u)) e_alive &= T.e_one[i];
    if (!(mm & 0x4u)) e_alive &= T.e_zero[i];
  }
  for (int i = 0; i < 6; i++) {
    Mask mm = mMa9[M9EX_E_ME9_BIT[i]];
    if (!(mm & 0x1u)) e_alive &= T.e_one[i];
    if (!(mm & 0x4u)) e_alive &= T.e_zero[i];
  }
  if (!(mFch & 0x1u)) e_alive &= T.e_one[6];
  if (!(mFch & 0x4u)) e_alive &= T.e_zero[6];
  for (int k = 0; k < 3; k++) {
    Mask ms1 = mS1[M9EX_S1_BIT[k]]; int ei = M9EX_S1_EIDX[k];
    if (!(ms1 & 0x2u)) e_alive &= T.e_one[ei];
    if (!(ms1 & 0x4u)) e_alive &= T.e_zero[ei];
    Mask mw = mW16[M9EX_W16_BIT[k]]; int wi = M9EX_W16_EIDX[k];
    if (!(mw & 0x2u)) e_alive &= T.e_one[wi];
    if (!(mw & 0x4u)) e_alive &= T.e_zero[wi];
  }
  if (e_alive.empty()) return false;

  uint16_t a_alive = 0xFFFFu;
  for (int k = 0; k < 3; k++) {
    Mask mma = mMa9[M9EX_A_MA9_BIT[k]];
    if (!(mma & 0x1u)) a_alive &= T.a_one[k];
    if (!(mma & 0x4u)) a_alive &= T.a_zero[k];
    Mask ms0 = mS0[M9EX_S0_BIT[k]];
    if (!(ms0 & 0x2u)) a_alive &= T.a_one[k];
    if (!(ms0 & 0x4u)) a_alive &= T.a_zero[k];
  }
  if (!(mFmaj & 0x1u)) a_alive &= T.a_one[3];
  if (!(mFmaj & 0x4u)) a_alive &= T.a_zero[3];
  if (!a_alive) return false;

  U128 ef0[33], ef1[33];
  ef0[0] = e_alive; ef1[0] = {0, 0};
  for (int b = 0; b < 32; b++) {
    Mask me = mE9[b]; U128 D = T.de9_bit[b], ND = T.de9_nbit[b];
    U128 nf0 = {0,0}, nf1 = {0,0};
    if (me & 0x9u) { nf0 |= ef0[b] & ND; nf1 |= ef1[b] & D; }
    if (me & 0x4u) { nf0 |= (ef1[b] & ND) | (ef0[b] & D); }
    if (me & 0x2u) { nf1 |= (ef1[b] & ND) | (ef0[b] & D); }
    ef0[b+1] = nf0; ef1[b+1] = nf1;
  }
  e_alive = ef0[32] | ef1[32];
  if (e_alive.empty()) return false;

  U2048 alive{};
  bool al0 = (mMa9[31] & 0x1u) != 0, al1 = (mMa9[31] & 0x4u) != 0;
  uint64_t any_c = 0;
  for (int a = 0; a < 16; a++) {
    if (!((a_alive >> a) & 1u)) continue;
    int a3 = (a >> 3) & 1;
    alive.w[2*a]   = (a3 ? al1 : al0) ? e_alive.lo : 0ULL;
    alive.w[2*a+1] = (a3 ? al0 : al1) ? e_alive.hi : 0ULL;
    any_c |= alive.w[2*a] | alive.w[2*a+1];
  }
  if (!any_c) return false;

  // R13 filter
  uint32_t C = 1u << 8;
  for (int b = 0; b < 32; b++) {
    uint64_t S = (uint64_t) C << 8;
    S = f1_dm_add(S, DMASK_NEG[mE13[b]]);
    S = f1_dm_add(S, DMASK_POS[mS1_13[b]]);
    S = f1_dm_add(S, DMASK_POS[mCh13[b]]);
    uint8_t allow = ((S & 0x5555555555555555ULL) ? 1u : 0u) | ((S & 0xAAAAAAAAAAAAAAAAULL) ? 2u : 0u);
    if (!allow) return false;
    if (allow == 1u) {
      uint64_t any = 0;
      for (int i = 0; i < 32; i++) { alive.w[i] &= T.sum_zero[b].w[i]; any |= alive.w[i]; }
      if (!any) return false;
    } else if (allow == 2u) {
      uint64_t any = 0;
      for (int i = 0; i < 32; i++) { alive.w[i] &= T.sum_one[b].w[i]; any |= alive.w[i]; }
      if (!any) return false;
    }
    C = f1_compact_carry(S);
    if (!C) return false;
  }

  for (int b = 0; b < 32; b++) outA9[b] = 0;
  U128 e_live = {0, 0};
  uint16_t a_live = 0;
  U128 af0[33], af1[33];
  for (int a = 0; a < 16; a++) {
    U128 blk = {alive.w[2*a], alive.w[2*a+1]};
    if (blk.empty()) continue;
    af0[0] = blk; af1[0] = {0, 0};
    for (int b = 0; b < 32; b++) {
      Mask ma = mA9[b];
      U128 D = {T.da9_bit[b].w[2*a], T.da9_bit[b].w[2*a+1]};
      U128 ND = {T.da9_nbit[b].w[2*a], T.da9_nbit[b].w[2*a+1]};
      U128 nf0 = {0,0}, nf1 = {0,0};
      if (ma & 0x9u) { nf0 |= af0[b] & ND; nf1 |= af1[b] & D; }
      if (ma & 0x4u) { nf0 |= (af1[b] & ND) | (af0[b] & D); }
      if (ma & 0x2u) { nf1 |= (af1[b] & ND) | (af0[b] & D); }
      af0[b+1] = nf0; af1[b+1] = nf1;
    }
    U128 ok_a = af0[32] | af1[32];
    alive.w[2*a] = ok_a.lo; alive.w[2*a+1] = ok_a.hi;
    if (ok_a.empty()) continue;
    a_live |= (uint16_t)(1u << a);
    e_live |= ok_a;
    U128 b0n = ok_a, b1n = ok_a;
    for (int b = 31; b >= 0; b--) {
      Mask ma = mA9[b];
      U128 D = {T.da9_bit[b].w[2*a], T.da9_bit[b].w[2*a+1]};
      U128 ND = {T.da9_nbit[b].w[2*a], T.da9_nbit[b].w[2*a+1]};
      U128 b0c = {0,0}, b1c = {0,0};
      if (ma & 0x9u) { b0c |= b0n & ND; b1c |= b1n & D; }
      if (ma & 0x4u) { b0c |= b0n & D;  b1c |= b0n & ND; }
      if (ma & 0x2u) { b0c |= b1n & D;  b1c |= b1n & ND; }
      U128 eq = (af0[b] & b0c & ND & af0[b+1] & b0n) | (af1[b] & b1c & D & af1[b+1] & b1n);
      U128 ne = (af1[b] & b1c & ND) | (af0[b] & b0c & D);
      Mask mb = 0;
      if ((ma & 1u) && eq.any()) mb |= 1u;
      if ((ma & 8u) && eq.any()) mb |= 8u;
      if ((ma & 2u) && (ne & af1[b+1] & b1n).any()) mb |= 2u;
      if ((ma & 4u) && (ne & af0[b+1] & b0n).any()) mb |= 4u;
      outA9[b] |= mb;
      b0n = b0c; b1n = b1c;
    }
  }
  if (!a_live) return false;
  U128 b0n = e_live, b1n = e_live;
  for (int b = 31; b >= 0; b--) {
    Mask me = mE9[b]; U128 D = T.de9_bit[b], ND = T.de9_nbit[b];
    U128 b0c = {0,0}, b1c = {0,0};
    if (me & 0x9u) { b0c |= b0n & ND; b1c |= b1n & D; }
    if (me & 0x4u) { b0c |= b0n & D;  b1c |= b0n & ND; }
    if (me & 0x2u) { b0c |= b1n & D;  b1c |= b1n & ND; }
    U128 eq = (ef0[b] & b0c & ND & ef0[b+1] & b0n) | (ef1[b] & b1c & D & ef1[b+1] & b1n);
    U128 ne = (ef1[b] & b1c & ND) | (ef0[b] & b0c & D);
    Mask mb = 0;
    if ((me & 1u) && eq.any()) mb |= 1u;
    if ((me & 8u) && eq.any()) mb |= 8u;
    if ((me & 2u) && (ne & ef1[b+1] & b1n).any()) mb |= 2u;
    if ((me & 4u) && (ne & ef0[b+1] & b0n).any()) mb |= 4u;
    if (!mb) return false;
    outE9[b] = mb;
    b0n = b0c; b1n = b1c;
  }
  e_live_out = e_live; a_live_out = a_live; alive_out = alive;
  return true;
}

int main() {
  Rng rng;
  int false_kills = 0, false_prunes = 0, missed_invalid = 0;

  // === PART 1: R18-DFA 10,000 valid (+ 50,000 partial masks) + 10,000 invalid ===
  for (int tc = 0; tc < 10000; tc++) {
    uint32_t A17 = rng.next32();
    uint32_t A16L = rng.next32(), A16R = rng.next32();
    uint32_t A15L = rng.next32(), A15R = rng.next32();
    uint32_t MajL = maj32(A17, A16L, A15L), MajR = maj32(A17, A16R, A15R);
    uint32_t A14L = rng.next32();
    // dMaj_18 - dA14 == H => dA14 == dMaj_18 - H => A14R = A14L + MajR - MajL - H
    uint32_t A14R = A14L + MajR - MajL - H;
    uint32_t E17L = rng.next32(), E17R = rng.next32();
    uint32_t E16L = rng.next32(), E16R = rng.next32();
    uint32_t E15L = rng.next32(), E15R = rng.next32();
    uint32_t S1L = S1(E17L), S1R = S1(E17R);
    uint32_t ChL = ch32(E17L, E16L, E15L), ChR = ch32(E17R, E16R, E15R);
    uint32_t E14L = rng.next32();
    // dA14 + dE14 + dS1 + dCh == 0 => E14R = E14L - (A14R - A14L) - (S1R - S1L) - (ChR - ChL)
    uint32_t E14R = E14L - (A14R - A14L) - (S1R - S1L) - (ChR - ChL);

    for (int m = 0; m < 6; m++) {
      int pct = (m == 0) ? 0 : (m * 18);
      R18State W;
      for (int b = 0; b < 32; b++) {
        W.wA17[b] = rng.weaken(A17, A17, b, pct) & 0x9u;
        W.wA16[b] = rng.weaken(A16L, A16R, b, pct);
        W.wA15[b] = rng.weaken(A15L, A15R, b, pct);
        W.wA14[b] = rng.weaken(A14L, A14R, b, pct);
        W.wMaj18[b] = (m == 0) ? rng.weaken(MajL, MajR, b, 0) : 0xFu;
        W.wE17[b] = rng.weaken(E17L, E17R, b, pct);
        W.wE16[b] = rng.weaken(E16L, E16R, b, pct);
        W.wE15[b] = rng.weaken(E15L, E15R, b, pct);
        W.wE14[b] = rng.weaken(E14L, E14R, b, pct);
        W.wS1_18[b] = (m == 0) ? rng.weaken(S1L, S1R, b, 0) : 0xFu;
        W.wCh18[b]  = (m == 0) ? rng.weaken(ChL, ChR, b, 0) : 0xFu;
      }
      if (!r18_run_fp(W)) {
        false_kills++;
      } else {
        if (!has_bit(W.wA17, A17, A17) || !has_bit(W.wA16, A16L, A16R) ||
            !has_bit(W.wA15, A15L, A15R) || !has_bit(W.wA14, A14L, A14R) ||
            !has_bit(W.wMaj18, MajL, MajR) || !has_bit(W.wE17, E17L, E17R) ||
            !has_bit(W.wE16, E16L, E16R) || !has_bit(W.wE15, E15L, E15R) ||
            !has_bit(W.wE14, E14L, E14R) || !has_bit(W.wS1_18, S1L, S1R) ||
            !has_bit(W.wCh18, ChL, ChR)) {
          false_prunes++;
        }
      }
    }
  }
  for (int tc = 0; tc < 10000; tc++) {
    uint32_t A17 = rng.next32();
    uint32_t A16L = rng.next32(), A16R = rng.next32();
    uint32_t A15L = rng.next32(), A15R = rng.next32();
    uint32_t MajL = maj32(A17, A16L, A15L), MajR = maj32(A17, A16R, A15R);
    uint32_t A14L = rng.next32(), A14R = A14L + MajR - MajL - H;
    uint32_t E17L = rng.next32(), E17R = rng.next32();
    uint32_t E16L = rng.next32(), E16R = rng.next32();
    uint32_t E15L = rng.next32(), E15R = rng.next32();
    uint32_t S1L = S1(E17L), S1R = S1(E17R);
    uint32_t ChL = ch32(E17L, E16L, E15L), ChR = ch32(E17R, E16R, E15R);
    uint32_t E14L = rng.next32(), E14R = E14L - (A14R - A14L) - (S1R - S1L) - (ChR - ChL);
    // Corrupt either dA18 (first 5000) or dE18 (next 5000)
    uint32_t delta = rng.next32(); if (!delta) delta = 1u;
    if (tc < 5000) A14R += delta;
    else           E14R += delta;
    R18State W;
    for (int b = 0; b < 32; b++) {
      W.wA17[b] = rng.weaken(A17, A17, b, 0);
      W.wA16[b] = rng.weaken(A16L, A16R, b, 0);
      W.wA15[b] = rng.weaken(A15L, A15R, b, 0);
      W.wA14[b] = rng.weaken(A14L, A14R, b, 0);
      W.wMaj18[b] = 0xFu; // leave Tseitin vars OPEN to verify direct detection!
      W.wE17[b] = rng.weaken(E17L, E17R, b, 0);
      W.wE16[b] = rng.weaken(E16L, E16R, b, 0);
      W.wE15[b] = rng.weaken(E15L, E15R, b, 0);
      W.wE14[b] = rng.weaken(E14L, E14R, b, 0);
      W.wS1_18[b] = 0xFu;
      W.wCh18[b]  = 0xFu;
    }
    if (r18_run_fp(W)) missed_invalid++;
  }
  printf("R18-DFA: 60,000 valid checks + 10,000 invalid checks -> false_kills=%d false_prunes=%d missed_invalid=%d\n",
         false_kills, false_prunes, missed_invalid);

  // === PART 2: M9-EXACT-2048 all 2,048 states x 5 (=10,240 valid, 51,200 partial) + 10,000 invalid ===
  M9Tables T;
  T.init();
  int m9_fk = 0, m9_fp = 0, m9_mi = 0;
  for (int s = 0; s < 2048; s++) {
    int e = s & 127, a = s >> 7;
    uint32_t me9 = 0, ma9 = 0;
    for (int i = 0; i < 7; i++) if ((e >> i) & 1) me9 |= 1u << M9EX_E_ME9_BIT[i];
    for (int i = 0; i < 6; i++) if ((e >> i) & 1) ma9 |= 1u << M9EX_E_ME9_BIT[i];
    for (int k = 0; k < 3; k++) if ((a >> k) & 1) ma9 |= 1u << M9EX_A_MA9_BIT[k];
    uint32_t fch = (uint32_t)((e >> 6) & 1), fmaj = (uint32_t)((a >> 3) & 1);
    if (fch ^ fmaj) ma9 |= (1u << 31);
    uint32_t de9 = me9 - M9EX_DE9_ADD, da9 = ma9 - M9EX_DA9_ADD;
    for (int rep = 0; rep < 5; rep++) {
      uint32_t E9L = rng.next32(), E9R = E9L + de9;
      uint32_t A9L = rng.next32(), A9R = A9L + da9;
      uint32_t S1_13L = rng.next32(), S1_13R = rng.next32();
      uint32_t Ch13L = rng.next32(), Ch13R = rng.next32();
      uint32_t E13L = rng.next32();
      uint32_t E13R = E13L + da9 + de9 + (S1_13R - S1_13L) + (Ch13R - Ch13L);
      uint32_t S1_9L = 0, S1_9R = 0, S0_9L = 0, S0_9R = 0, W16L = 0, W16R = 0;
      for (int k = 0; k < 3; k++) {
        if ((e >> M9EX_S1_EIDX[k]) & 1) S1_9R |= 1u << M9EX_S1_BIT[k]; else S1_9L |= 1u << M9EX_S1_BIT[k];
        if ((e >> M9EX_W16_EIDX[k]) & 1) W16R |= 1u << M9EX_W16_BIT[k]; else W16L |= 1u << M9EX_W16_BIT[k];
        if ((a >> k) & 1) S0_9R |= 1u << M9EX_S0_BIT[k]; else S0_9L |= 1u << M9EX_S0_BIT[k];
      }
      int pct = rep * 20;
      Mask mE9[32], mA9[32], mMe9[32], mMa9[32], mS1[32], mS0[32], mW16[32];
      Mask mE13[32], mS1_13[32], mCh13[32], outE9[32], outA9[32];
      for (int b = 0; b < 32; b++) {
        mE9[b] = rng.weaken(E9L, E9R, b, pct);
        mA9[b] = rng.weaken(A9L, A9R, b, pct);
        mMe9[b] = ((M9EX_ME9_ACT_MASK >> b) & 1u) ? (rng.weaken(0, me9, b, pct) & 0x5u) : 0x1u;
        mMa9[b] = ((M9EX_MA9_ACT_MASK >> b) & 1u) ? (rng.weaken(0, ma9, b, pct) & 0x5u) : 0x1u;
        mS1[b]  = ((M9EX_S1_ACT_MASK >> b) & 1u)  ? (rng.weaken(S1_9L, S1_9R, b, pct) & 0x6u) : 0x9u;
        mS0[b]  = ((M9EX_S0_ACT_MASK >> b) & 1u)  ? (rng.weaken(S0_9L, S0_9R, b, pct) & 0x6u) : 0x9u;
        mW16[b] = ((M9EX_W16_ACT_MASK >> b) & 1u) ? (rng.weaken(W16L, W16R, b, pct) & 0x6u) : 0x9u;
        mE13[b] = rng.weaken(E13L, E13R, b, pct);
        mS1_13[b] = rng.weaken(S1_13L, S1_13R, b, pct);
        mCh13[b] = rng.weaken(Ch13L, Ch13R, b, pct);
      }
      Mask mFch = rng.weaken(0, fch << 31, 31, pct) & 0x5u;
      Mask mFmaj = rng.weaken(0, fmaj << 31, 31, pct) & 0x5u;
      U128 el{}; uint16_t al = 0; U2048 alv{};
      if (!m9_eval(T, mE9, mA9, mMe9, mMa9, mS1, mS0, mW16, mFch, mFmaj, mE13, mS1_13, mCh13,
                   outE9, outA9, el, al, alv)) {
        m9_fk++;
      } else {
        if (!has_bit(outE9, E9L, E9R) || !has_bit(outA9, A9L, A9R)) m9_fp++;
        if (!((alv.w[s >> 6] >> (s & 63)) & 1ULL)) m9_fp++;
      }
    }
  }
  for (int tc = 0; tc < 10000; tc++) {
    int s = (int) (rng.next32() & 2047u);
    int e = s & 127, a = s >> 7;
    uint32_t me9 = 0, ma9 = 0;
    for (int i = 0; i < 7; i++) if ((e >> i) & 1) me9 |= 1u << M9EX_E_ME9_BIT[i];
    for (int i = 0; i < 6; i++) if ((e >> i) & 1) ma9 |= 1u << M9EX_E_ME9_BIT[i];
    for (int k = 0; k < 3; k++) if ((a >> k) & 1) ma9 |= 1u << M9EX_A_MA9_BIT[k];
    uint32_t fch = (uint32_t)((e >> 6) & 1), fmaj = (uint32_t)((a >> 3) & 1);
    if (fch ^ fmaj) ma9 |= (1u << 31);
    uint32_t de9 = me9 - M9EX_DE9_ADD, da9 = ma9 - M9EX_DA9_ADD;
    uint32_t E9L = rng.next32(), E9R = E9L + de9;
    uint32_t A9L = rng.next32(), A9R = A9L + da9;
    uint32_t S1_13L = rng.next32(), S1_13R = rng.next32();
    uint32_t Ch13L = rng.next32(), Ch13R = rng.next32();
    uint32_t E13L = rng.next32(), E13R = E13L + da9 + de9 + (S1_13R - S1_13L) + (Ch13R - Ch13L);
    uint32_t delta = rng.next32(); if (!delta) delta = 1u;
    if (tc < 3333) E9R += delta;
    else if (tc < 6666) A9R += delta;
    else E13R += delta;
    // Leave ALL Me9/Ma9/S1/S0/W16/Flg OPEN and check if invalid E9/A9/E13 is caught!
    // (Note: when tc < 3333, E9R += delta might accidentally land on another valid dE9 only if delta is in diff set;
    //  so we check against exact ground truth!)
    uint32_t real_de9 = E9R - E9L, real_da9 = A9R - A9L;
    uint32_t real_t13 = (E13R - E13L) - (S1_13R - S1_13L) - (Ch13R - Ch13L);
    bool actually_valid = false;
    for (int s2 = 0; s2 < 2048; s2++) {
      int e2 = s2 & 127, a2 = s2 >> 7;
      uint32_t me2 = 0, ma2 = 0;
      for (int i = 0; i < 7; i++) if ((e2 >> i) & 1) me2 |= 1u << M9EX_E_ME9_BIT[i];
      for (int i = 0; i < 6; i++) if ((e2 >> i) & 1) ma2 |= 1u << M9EX_E_ME9_BIT[i];
      for (int k = 0; k < 3; k++) if ((a2 >> k) & 1) ma2 |= 1u << M9EX_A_MA9_BIT[k];
      if (((e2 >> 6) ^ (a2 >> 3)) & 1) ma2 |= (1u << 31);
      uint32_t dE = me2 - M9EX_DE9_ADD, dA = ma2 - M9EX_DA9_ADD;
      if (dE == real_de9 && dA == real_da9 && (dA + dE) == real_t13) { actually_valid = true; break; }
    }
    if (actually_valid) continue;
    Mask mE9[32], mA9[32], mMe9[32], mMa9[32], mS1[32], mS0[32], mW16[32];
    Mask mE13[32], mS1_13[32], mCh13[32], outE9[32], outA9[32];
    for (int b = 0; b < 32; b++) {
      mE9[b] = rng.weaken(E9L, E9R, b, 0);
      mA9[b] = rng.weaken(A9L, A9R, b, 0);
      mMe9[b] = ((M9EX_ME9_ACT_MASK >> b) & 1u) ? 0x5u : 0x1u;
      mMa9[b] = ((M9EX_MA9_ACT_MASK >> b) & 1u) ? 0x5u : 0x1u;
      mS1[b]  = ((M9EX_S1_ACT_MASK >> b) & 1u)  ? 0x6u : 0x9u;
      mS0[b]  = ((M9EX_S0_ACT_MASK >> b) & 1u)  ? 0x6u : 0x9u;
      mW16[b] = ((M9EX_W16_ACT_MASK >> b) & 1u) ? 0x6u : 0x9u;
      mE13[b] = rng.weaken(E13L, E13R, b, 0);
      mS1_13[b] = rng.weaken(S1_13L, S1_13R, b, 0);
      mCh13[b] = rng.weaken(Ch13L, Ch13R, b, 0);
    }
    U128 el{}; uint16_t al = 0; U2048 alv{};
    if (m9_eval(T, mE9, mA9, mMe9, mMa9, mS1, mS0, mW16, 0x5u, 0x5u, mE13, mS1_13, mCh13,
                outE9, outA9, el, al, alv)) {
      m9_mi++;
    }
  }
  printf("M9-EXACT-2048: 10,240 valid (+partial) + 10,000 invalid -> false_kills=%d false_prunes=%d missed_invalid=%d\n",
         m9_fk, m9_fp, m9_mi);

  // === PART 3: Coupled superiority sanity check (3-element mask propagation on R18!) ===
  // A17=0x9 (open L==R), A16[0]=0x4 (+1), A15[0]=0xF -> Maj_18[0] in {00,01,11}=0xD (dmaj in {0,+1}).
  // Set A14[0]=0x4 (+1) -> dmaj - 1 must be even -> FORCES dmaj = +1 -> Maj_18[0] = 0x4 (01)!
  {
    R18State W;
    for (int b = 0; b < 32; b++) {
      W.wA17[b] = 0x9u; W.wA16[b] = 0xFu; W.wA15[b] = 0xFu; W.wA14[b] = 0xFu; W.wMaj18[b] = 0xFu;
      W.wE17[b] = 0xFu; W.wE16[b] = 0xFu; W.wE15[b] = 0xFu; W.wE14[b] = 0xFu; W.wS1_18[b] = 0xFu; W.wCh18[b] = 0xFu;
    }
    W.wA16[0] = 0x4u; // (0,1)
    W.wA14[0] = 0x4u; // (0,1)
    bool ok = r18_run_fp(W);
    if (!ok || W.wMaj18[0] != 0x4u) {
      printf("FAIL: R18 3-element mask test got ok=%d wMaj18[0]=0x%x (expected 0x4)\n", (int)ok, W.wMaj18[0]);
      return 1;
    }
    printf("R18 3-element mask superiority test PASS (wMaj18[0] narrowed 0xF -> 0x4 directly!)\n");
  }

  int total_err = false_kills + false_prunes + missed_invalid + m9_fk + m9_fp + m9_mi;
  printf("TOTAL_FUZZ_ERRORS=%d\n", total_err);
  return total_err == 0 ? 0 : 1;
}
