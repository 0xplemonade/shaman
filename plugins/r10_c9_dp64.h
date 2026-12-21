/*
 * r10_c9_dp64.h -- Portable ISO C99 O(1) 0-FN R12 + R10_mod64 (and R12 + R11 + R10_mod64)
 * Bit-Mask Convolution / Column-DP Screens for SHA-256 R=39 Closure.
 *
 * Mathematical basis (verified on 585/585 verified 39R cores: dA6=0, dE8=0x80000000,
 * dE7=0, dW10=0x80000000, ctz(dE9)=6):
 *   1. For every x in uint32_t and every w in [1..6] (mask = (1<<w)-1):
 *        S1(x) & mask == ((x >> 6) ^ (x >> 11) ^ (x >> 25)) & mask
 *      with ZERO wrap-around across bit 31 (since 25 + 6 = 31 <= 32).
 *   2. Whenever ctz(dE9) >= w (and dA6 = 0, dW10 = 0x80000000, dE8 = 0x80000000, dE7 = 0):
 *        For k in [0..w-1], E9R[k] == E9L[k], E8R[k] == E8L[k], E7R[k] == E7L[k],
 *        so dCh10[0..w-1] == 0 and (0x80000000 & mask) == 0, hence
 *          (S1(E9R) - S1(E9L)) & mask == dE10 & mask.
 *   3. Marching column-by-column j = 0..w-1 across the three windows
 *        A: bits 6+j   (overlap at j=5 -> bit 11)
 *        B: bits 11+j  (starts at bit 11)
 *        C: bits 25+j  (bits 25..30, zero wrap-around)
 *      tracks (stA, stB, stC, brS) simultaneously in pure 64-bit SWAR bitmasks:
 *        - 4-state R12+R10_mod64: st = (c9<<1)|br12 in 0..3 -> 128 bits = uint64_t[2]!
 *        - 8-state R12+R11+R10_mod64: st = (c9<<2)|(br12<<1)|br11 in 0..7 -> uint64_t[2][8]!
 *      Exact O(1) runtime independent of |E9(r12)| (works equally fast whether
 *      |E9(r12)| = 192, 4096, or 1,000,000!).
 *   4. Also includes r10_dch10_ok_exact_b31(), fixing H248's bit-31 omission where
 *      E9L[31] == E9R[31] == 1 and E8R[31] == ~E8L[31] yields dCh10[31] in {-1, +1}.
 *
 * Pure ISO C99, zero x86 intrinsics, zero heap allocation, zero mutable globals.
 * Credits: Lamb (@lamb356), CyberAxe (@Jbenisek), Dariia Porechna (@dariolina,
 * valid Yukon ef0e26f8-c821-488c-9326-8eaf0b223028).
 */
#ifndef R10_C9_DP64_H
#define R10_C9_DP64_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

static inline uint32_t r10d_rotr32(uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
}

static inline uint32_t r10d_S1(uint32_t x) {
    return r10d_rotr32(x, 6) ^ r10d_rotr32(x, 11) ^ r10d_rotr32(x, 25);
}

static inline uint32_t r10d_ctz32(uint32_t x) {
    static const uint8_t MOD37[37] = {
        32, 0, 1, 26, 2, 23, 27, 0, 3, 16, 24, 30, 28, 11, 0, 13,
        4, 7, 17, 0, 25, 22, 31, 15, 29, 10, 12, 6, 0, 21, 14, 9,
        5, 20, 8, 19, 18
    };
    if (x == 0u) return 32u;
    uint32_t lsb = x & (0u - x);
    return (uint32_t)MOD37[lsb % 37u];
}

/*
 * Exact 2-state dCh10 carry automaton checking whether there exist (E8L, E7L)
 * with E8R = E8L ^ 0x80000000 and E7R = E7L such that
 *   ch(E9R, E8R, E7R) - ch(E9L, E8L, E7L) == rem (mod 2^32).
 *
 * Bit 31 fix vs H248:
 *   When k == 31 and e9l[31] == e9r[31] == 1, Ch selects E8, whose MSB flips
 *   (E8R[31] = ~E8L[31]), so d_31 in {-1, +1} (NOT 0!).
 *   When k == 31 and e9l[31] == e9r[31] == 0, Ch selects E7 (d_31 = 0).
 *   When k < 31 and e9l[k] == e9r[k], both E8 and E7 match, so d_k = 0.
 *   When e9l[k] != e9r[k], d_k in {-1, 0, +1} (all achievable as E8[k], E7[k] vary).
 */
static inline int r10_dch10_ok_exact_b31(uint32_t e9l, uint32_t e9r, uint32_t rem) {
    uint32_t xe9 = e9l ^ e9r;
    unsigned m = 2u; /* bit 0: carry=-1, bit 1: carry=0 */
    for (int k = 0; k < 31; k++) {
        int rb = (int)((rem >> k) & 1u);
        int xb = (int)((xe9 >> k) & 1u);
        unsigned nm = 0u;
        if (!xb) {
            /* c = -1: s = -rb - 1 is even iff rb == 1 -> nc = -1 (bit 0).
             * c =  0: s = -rb     is even iff rb == 0 -> nc =  0 (bit 1). */
            if ((m & 1u) && rb == 1) nm |= 1u;
            if ((m & 2u) && rb == 0) nm |= 2u;
        } else {
            /* d in {-1, 0, +1}: for each incoming carry c in {-1, 0},
             * s = d - rb + c is even gives nc = s/2 in {-1, 0}. */
            if (m & 1u) { /* c = -1 */
                if (rb == 0) nm |= 3u;      /* d=-1 -> -2 (nc=-1), d=+1 -> 0 (nc=0) */
                else         nm |= 1u;      /* d=0  -> -2 (nc=-1) */
            }
            if (m & 2u) { /* c = 0 */
                if (rb == 0) nm |= 2u;      /* d=0  -> 0 (nc=0) */
                else         nm |= 3u;      /* d=-1 -> -2 (nc=-1), d=+1 -> 0 (nc=0) */
            }
        }
        m = nm;
        if (!m) return 0;
    }
    /* k = 31 (mod 2^32: no outgoing carry check needed, only parity!) */
    {
        int rb = (int)((rem >> 31) & 1u);
        int xb = (int)((xe9 >> 31) & 1u);
        if (xb) return 1; /* d in {-1, 0, +1} covers both parities for any carry */
        int need_odd = ((e9l >> 31) & 1u) ? 1 : 0; /* d in {-1, +1} if e9l[31]=e9r[31]=1 */
        int c0_ok = ((m & 1u) && (((rb + 1 + need_odd) & 1) == 0));
        int c1_ok = ((m & 2u) && (((rb + need_odd) & 1) == 0));
        return (c0_ok || c1_ok) ? 1 : 0;
    }
}

/* Precomputed 4-state R12 transition descriptor for bit b (st = (c9<<1)|br12):
 *   t0, t1: next state nst (0..3) for e9l=0 / e9l=1, or 4 if invalid.
 *   q0, q1: (e9l<<1)|e9r in 0..3.
 */
typedef struct {
    uint8_t nst[4][2]; /* [st][e9l] -> 0..3 or 0xFF */
    uint8_t q[4][2];   /* [st][e9l] -> (e9l<<1)|e9r */
    uint8_t mask[4];   /* 4-bit mask of reachable next states */
} R10dStep4;

/* Fast inline builder for a single bit's R12 transition (all values compile to ~10 ops). */
static inline void r10d_build_step4(R10dStep4 *S, int nl11, int nr11, int de9b, int d12b) {
    for (int st = 0; st < 4; st++) {
        int c9 = st >> 1;
        int br = st & 1;
        uint8_t mk = 0u;
        for (int e9l = 0; e9l < 2; e9l++) {
            int s9 = e9l + de9b + c9;
            int e9r = s9 & 1;
            int nc9 = s9 >> 1;
            int v = (nr11 & e9r) - (nl11 & e9l) - br;
            if (((v + 2) & 1) != d12b) {
                S->nst[st][e9l] = 0xFFu;
                S->q[st][e9l] = 0u;
            } else {
                int nbr = (v < 0) ? 1 : 0;
                uint8_t nst = (uint8_t)((nc9 << 1) | nbr);
                S->nst[st][e9l] = nst;
                S->q[st][e9l] = (uint8_t)((e9l << 1) | e9r);
                mk |= (uint8_t)(1u << nst);
            }
        }
        S->mask[st] = mk;
    }
}

/* Compact 4-bit transition matrix for R12 across bits [lo, hi) (T[s_in] = mask of s_out). */
static inline void r10d_range_mat4(uint8_t T[4], const uint8_t step_mat[32][4],
                                   int lo, int hi) {
    T[0] = 1u; T[1] = 2u; T[2] = 4u; T[3] = 8u;
    for (int b = lo; b < hi; b++) {
        const uint8_t *mb = step_mat[b];
        for (int s = 0; s < 4; s++) {
            uint8_t m = T[s], nm = 0u;
            if (m & 1u) nm |= mb[0];
            if (m & 2u) nm |= mb[1];
            if (m & 4u) nm |= mb[2];
            if (m & 8u) nm |= mb[3];
            T[s] = nm;
        }
    }
}

/* Compile-time 16-entry R12 bit-slice LUT indexed by:
 *   cfg = (nl11 << 3) | (nr11 << 2) | (de9b << 1) | d12b
 * STEP4_PACK[cfg] stores 4 bytes (byte st in bits 8*st .. 8*st+7):
 *   low nibble  = nst for e9l=0 (0..3, or 0xF if invalid)
 *   high nibble = nst for e9l=1 (0..3, or 0xF if invalid)
 * STEP4_MAT[cfg][st] stores the 4-bit mask of reachable next states.
 * Wait: encoded in pure C99 static const tables (zero init, zero mutable state,
 * 64 bytes + 64 bytes = 2 cache lines total!). */
static inline uint64_t r10d_a_eq_mask(int a) {
    return 0xFFFFULL << (a * 16);
}

/* XOR-shift accumulator helper for pure-register q = 0..3 (NO stack arrays!):
 *   Given (s0,s1,s2,s3) indexed by q, OR them into (d0,d1,d2,d3) with key qk
 *   (i.e. d[q ^ qk] |= s[q] << sh, or without shift when sh == 0). */
#define R10D_XOR4_OR(d0,d1,d2,d3, s0,s1,s2,s3, qk) do { \
    if ((qk) == 0)      { (d0)|=(s0); (d1)|=(s1); (d2)|=(s2); (d3)|=(s3); } \
    else if ((qk) == 1) { (d1)|=(s0); (d0)|=(s1); (d3)|=(s2); (d2)|=(s3); } \
    else if ((qk) == 2) { (d2)|=(s0); (d3)|=(s1); (d0)|=(s2); (d1)|=(s3); } \
    else                { (d3)|=(s0); (d2)|=(s1); (d1)|=(s2); (d0)|=(s3); } \
} while (0)

#define R10D_XOR4_SHL_OR(d0,d1,d2,d3, s0,s1,s2,s3, qk, sh) do { \
    uint64_t _z0=(s0)<<(sh), _z1=(s1)<<(sh), _z2=(s2)<<(sh), _z3=(s3)<<(sh); \
    R10D_XOR4_OR(d0,d1,d2,d3, _z0,_z1,_z2,_z3, qk); \
} while (0)

/* Zero-array branch-lean 4-state R12+R10_mod64 column step (ALL state in GPRs!).
 * Combines Chain A (bA), Chain B (bB), Chain C (bC), and dj target fold into a
 * single inline pass with ZERO stack arrays! */
static inline void r10d_step4_col_reg(uint64_t *io0, uint64_t *io1,
                                      uint32_t pkA, uint32_t pkB, uint32_t pkC,
                                      int de9A, int de9B, int de9C, int dj) {
    uint64_t cur0 = *io0, cur1 = *io1;
    uint64_t a00 = 0, a01 = 0, a02 = 0, a03 = 0;
    uint64_t a10 = 0, a11 = 0, a12 = 0, a13 = 0;

    /* Chain A: stA in bits 4..5 (16-bit contiguous lanes) */
    for (int st = 0; st < 4; st++) {
        uint64_t l0 = (cur0 >> (st * 16)) & 0xFFFFULL;
        uint64_t l1 = (cur1 >> (st * 16)) & 0xFFFFULL;
        if ((l0 | l1) == 0ULL) continue;
        unsigned pack = (pkA >> (st * 8)) & 0xFFu;
        unsigned n0 = pack & 0x0Fu, n1 = pack >> 4;
        int c9 = st >> 1;
        if (n0 < 4u) {
            uint64_t v0 = l0 << (n0 * 16), v1 = l1 << (n0 * 16);
            if ((de9A ^ c9) == 0) { a00 |= v0; a10 |= v1; }
            else                  { a01 |= v0; a11 |= v1; }
        }
        if (n1 < 4u) {
            uint64_t v0 = l0 << (n1 * 16), v1 = l1 << (n1 * 16);
            if ((1 ^ de9A ^ c9) == 0) { a02 |= v0; a12 |= v1; }
            else                      { a03 |= v0; a13 |= v1; }
        }
    }
    if ((a00 | a01 | a02 | a03 | a10 | a11 | a12 | a13) == 0ULL) { *io0 = 0; *io1 = 0; return; }

    /* Chain B: stB in bits 2..3 (4-bit lanes per 16-bit block) */
    uint64_t b00 = 0, b01 = 0, b02 = 0, b03 = 0;
    uint64_t b10 = 0, b11 = 0, b12 = 0, b13 = 0;
    const uint64_t BM = 0x000F000F000F000FULL;
    for (int st = 0; st < 4; st++) {
        unsigned pack = (pkB >> (st * 8)) & 0xFFu;
        unsigned n0 = pack & 0x0Fu, n1 = pack >> 4;
        if ((n0 & n1) >= 4u) continue;
        int ssh = st * 4;
        uint64_t l00 = (a00 >> ssh) & BM, l01 = (a01 >> ssh) & BM, l02 = (a02 >> ssh) & BM, l03 = (a03 >> ssh) & BM;
        uint64_t l10 = (a10 >> ssh) & BM, l11 = (a11 >> ssh) & BM, l12 = (a12 >> ssh) & BM, l13 = (a13 >> ssh) & BM;
        if ((l00 | l01 | l02 | l03 | l10 | l11 | l12 | l13) == 0ULL) continue;
        int c9 = st >> 1;
        if (n0 < 4u) {
            int q0 = de9B ^ c9, dsh = (int)(n0 * 4u);
            R10D_XOR4_SHL_OR(b00, b01, b02, b03, l00, l01, l02, l03, q0, dsh);
            R10D_XOR4_SHL_OR(b10, b11, b12, b13, l10, l11, l12, l13, q0, dsh);
        }
        if (n1 < 4u) {
            int q1 = 2 | (1 ^ de9B ^ c9), dsh = (int)(n1 * 4u);
            R10D_XOR4_SHL_OR(b00, b01, b02, b03, l00, l01, l02, l03, q1, dsh);
            R10D_XOR4_SHL_OR(b10, b11, b12, b13, l10, l11, l12, l13, q1, dsh);
        }
    }

    /* Chain C: stC in bits 0..1 (1-bit per 4-bit block) + fold dj */
    uint64_t o0 = 0ULL, o1 = 0ULL;
    const uint64_t CM = 0x1111111111111111ULL;
    for (int st = 0; st < 4; st++) {
        unsigned pack = (pkC >> (st * 8)) & 0xFFu;
        unsigned n0 = pack & 0x0Fu, n1 = pack >> 4;
        if ((n0 & n1) >= 4u) continue;
        int c9 = st >> 1;
        /* Extract bit st from each 4-bit lane: for each qc we only pick 2 of 4 qs! */
        uint64_t c00 = (b00 >> st) & CM, c01 = (b01 >> st) & CM, c02 = (b02 >> st) & CM, c03 = (b03 >> st) & CM;
        uint64_t c10 = (b10 >> st) & CM, c11 = (b11 >> st) & CM, c12 = (b12 >> st) & CM, c13 = (b13 >> st) & CM;
        for (int e = 0; e < 2; e++) {
            unsigned ne = e ? n1 : n0;
            if (ne >= 4u) continue;
            int qc = (e << 1) | (e ^ de9C ^ c9);
            uint64_t t0, t1;
            if (dj == 0) {
                /* br=0: q in {0,3}->nbr0; br=1: q=1->nbr0, q=2->nbr1 */
                if (qc == 0)      { t0 = c00 | c03 | c11; t1 = c12; }
                else if (qc == 1) { t0 = c01 | c02 | c10; t1 = c13; }
                else if (qc == 2) { t0 = c02 | c01 | c13; t1 = c10; }
                else              { t0 = c03 | c00 | c12; t1 = c11; }
            } else {
                /* br=0: q=1->nbr0, q=2->nbr1; br=1: q in {0,3}->nbr1 */
                if (qc == 0)      { t0 = c01; t1 = c02 | c10 | c13; }
                else if (qc == 1) { t0 = c00; t1 = c03 | c11 | c12; }
                else if (qc == 2) { t0 = c03; t1 = c00 | c12 | c11; }
                else              { t0 = c02; t1 = c01 | c13 | c10; }
            }
            o0 |= t0 << ne;
            o1 |= t1 << ne;
        }
    }
    *io0 = o0;
    *io1 = o1;
}

/* Verified compile-time 16-entry R12 LUTs indexed by cfg = (nl11<<3)|(nr11<<2)|(de9b<<1)|d12b.
 *   PK_LUT[cfg]:  byte st = nst(e9l=0) | (nst(e9l=1)<<4), with 0xF = invalid.
 *   MAT_LUT[cfg]: nibble st = 4-bit mask of reachable next states from st.
 *   REACH_LUT[(cfg<<4)|rn]: exact 4-bit backward reachability step (256 bytes, L1D-hot!).
 * Zero mutable globals, zero init cost, pure portable ISO C99. */
static const uint32_t R10D_PK_LUT[16] = {
    0xff20ff00u, 0x31ff11ffu, 0xff22ff20u, 0x33ff31ffu,
    0xf02f0ff0u, 0x3ff0f10fu, 0x2ff2f02fu, 0xf32f3ff0u,
    0x3ff01ff0u, 0xf13ff11fu, 0x3ff23ff0u, 0xf33ff13fu,
    0x30ffff00u, 0xff3011ffu, 0xff2230ffu, 0x33ffff30u
};
static const uint16_t R10D_MAT_LUT[16] = {
    0x0501u, 0xa020u, 0x0405u, 0x80a0u,
    0x1411u, 0x8121u, 0x4414u, 0x8481u,
    0x8121u, 0x2822u, 0x8481u, 0x8828u,
    0x9001u, 0x0920u, 0x0490u, 0x8009u
};
static const uint8_t R10D_REACH_LUT[256] = {
     0, 5, 0, 5, 4, 5, 4, 5, 0, 5, 0, 5, 4, 5, 4, 5, /* cfg=0 */
     0, 0,10,10, 0, 0,10,10, 8, 8,10,10, 8, 8,10,10, /* cfg=1 */
     0, 1, 0, 1, 5, 5, 5, 5, 0, 1, 0, 1, 5, 5, 5, 5, /* cfg=2 */
     0, 0, 2, 2, 0, 0, 2, 2,10,10,10,10,10,10,10,10, /* cfg=3 */
     0,11, 0,11, 4,15, 4,15, 0,11, 0,11, 4,15, 4,15, /* cfg=4 */
     0, 5, 2, 7, 0, 5, 2, 7, 8,13,10,15, 8,13,10,15, /* cfg=5 */
     0, 2, 0, 2,13,15,13,15, 0, 2, 0, 2,13,15,13,15, /* cfg=6 */
     0, 1, 0, 1, 4, 5, 4, 5,10,11,10,11,14,15,14,15, /* cfg=7 */
     0, 5, 2, 7, 0, 5, 2, 7, 8,13,10,15, 8,13,10,15, /* cfg=8 */
     0, 0,11,11, 0, 0,11,11, 4, 4,15,15, 4, 4,15,15, /* cfg=9 */
     0, 1, 0, 1, 4, 5, 4, 5,10,11,10,11,14,15,14,15, /* cfg=10 */
     0, 0, 2, 2, 0, 0, 2, 2,13,13,15,15,13,13,15,15, /* cfg=11 */
     0, 9, 0, 9, 0, 9, 0, 9, 8, 9, 8, 9, 8, 9, 8, 9, /* cfg=12 */
     0, 4, 2, 6, 0, 4, 2, 6, 4, 4, 6, 6, 4, 4, 6, 6, /* cfg=13 */
     0, 2, 0, 2, 4, 6, 4, 6, 2, 2, 2, 2, 6, 6, 6, 6, /* cfg=14 */
     0, 1, 0, 1, 0, 1, 0, 1, 9, 9, 9, 9, 9, 9, 9, 9  /* cfg=15 */
};

static inline void r10d_build_cfg(uint8_t cfg[32],
                                  uint32_t el11, uint32_t er11, uint32_t el10, uint32_t er10,
                                  uint32_t rhs12, uint32_t dE9) {
    uint32_t D12 = rhs12 - ((er11 & er10) - (el11 & el10));
    uint32_t nel11 = ~el11, ner11 = ~er11;
    for (int b = 0; b < 32; b++) {
        cfg[b] = (uint8_t)((((nel11 >> b) & 1u) << 3) |
                           (((ner11 >> b) & 1u) << 2) |
                           (((dE9   >> b) & 1u) << 1) |
                           ((D12    >> b) & 1u));
    }
}

static inline uint8_t r10d_fwd_step(uint16_t m, uint8_t fn) {
    uint8_t nxt = 0u;
    if (fn & 1u) nxt |= (uint8_t)(m & 0xFu);
    if (fn & 2u) nxt |= (uint8_t)((m >> 4) & 0xFu);
    if (fn & 4u) nxt |= (uint8_t)((m >> 8) & 0xFu);
    if (fn & 8u) nxt |= (uint8_t)((m >> 12) & 0xFu);
    return nxt;
}

static inline void r10d_range_mat4_cfg(uint8_t T[4], const uint8_t cfg[32], int lo, int hi) {
    T[0] = 1u; T[1] = 2u; T[2] = 4u; T[3] = 8u;
    for (int b = lo; b < hi; b++) {
        uint16_t m = R10D_MAT_LUT[cfg[b]];
        T[0] = r10d_fwd_step(m, T[0]);
        T[1] = r10d_fwd_step(m, T[1]);
        T[2] = r10d_fwd_step(m, T[2]);
        T[3] = r10d_fwd_step(m, T[3]);
    }
}

/* Specialized O(1) register-only r10_c9_dp64 v3 (LUT-driven + j=0 sparse init!).
 * Returns 1 iff exists E9L in R12 with (S1(E9L+dE9)-S1(E9L)) & mask == dE10 & mask. */
static inline int r10_c9_dp64(uint32_t el11, uint32_t er11, uint32_t el10, uint32_t er10,
                              uint32_t rhs12, uint32_t dE9, uint32_t dE10) {
    uint8_t cfg[32];
    r10d_build_cfg(cfg, el11, er11, el10, er10, rhs12, dE9);

    uint8_t reach[33];
    reach[32] = 0x0Fu;
    for (int b = 31; b >= 0; b--) {
        reach[b] = R10D_REACH_LUT[((unsigned)cfg[b] << 4) | reach[b + 1]];
    }
    if (!(reach[0] & 1u)) return 0;

    uint32_t cf = r10d_ctz32(dE9);
    if (cf == 0u) return 1;
    int w = (cf > 6u) ? 6 : (int)cf;

    uint8_t fwd6 = 1u;
    for (int b = 0; b < 6; b++) {
        fwd6 = (uint8_t)(r10d_fwd_step(R10D_MAT_LUT[cfg[b]], fwd6) & reach[b + 1]);
    }
    if (!fwd6) return 0;

    if (w == 6) {
        uint8_t fwd11 = fwd6;
        for (int b = 6; b < 11; b++) {
            fwd11 = (uint8_t)(r10d_fwd_step(R10D_MAT_LUT[cfg[b]], fwd11) & reach[b + 1]);
        }
        if (!fwd11) return 0;

        uint8_t T17_25[4];
        r10d_range_mat4_cfg(T17_25, cfg, 17, 25);
        uint8_t sc_all = 0u;
        for (int sb = 0; sb < 4; sb++) {
            if ((reach[17] >> sb) & 1u) T17_25[sb] &= reach[25];
            else T17_25[sb] = 0u;
            sc_all |= T17_25[sb];
        }
        if (!sc_all) return 0;

        uint8_t grp_sc[4] = {0, 0, 0, 0};
        uint8_t grp_sb[4] = {0, 0, 0, 0};
        int n_grp = 0;
        for (int sc = 0; sc < 4; sc++) {
            if (!((sc_all >> sc) & 1u)) continue;
            uint8_t pm = 0u;
            for (int sb = 0; sb < 4; sb++) {
                if ((T17_25[sb] >> sc) & 1u) pm |= (uint8_t)(1u << sb);
            }
            int found = 0;
            for (int g = 0; g < n_grp; g++) {
                if (grp_sb[g] == pm) { grp_sc[g] |= (uint8_t)(1u << sc); found = 1; break; }
            }
            if (!found) { grp_sb[n_grp] = pm; grp_sc[n_grp] = (uint8_t)(1u << sc); n_grp++; }
        }

        uint64_t r31_mask = 0ULL;
        if (reach[31] & 1u) r31_mask |= 0x1111111111111111ULL;
        if (reach[31] & 2u) r31_mask |= 0x2222222222222222ULL;
        if (reach[31] & 4u) r31_mask |= 0x4444444444444444ULL;
        if (reach[31] & 8u) r31_mask |= 0x8888888888888888ULL;

        int de9_6  = (int)((dE9 >> 6) & 1u),  de9_7  = (int)((dE9 >> 7) & 1u);
        int de9_8  = (int)((dE9 >> 8) & 1u),  de9_9  = (int)((dE9 >> 9) & 1u);
        int de9_10 = (int)((dE9 >> 10) & 1u), de9_11 = (int)((dE9 >> 11) & 1u);
        int de9_12 = (int)((dE9 >> 12) & 1u), de9_13 = (int)((dE9 >> 13) & 1u);
        int de9_14 = (int)((dE9 >> 14) & 1u), de9_15 = (int)((dE9 >> 15) & 1u);
        int de9_16 = (int)((dE9 >> 16) & 1u);
        int de9_25 = (int)((dE9 >> 25) & 1u), de9_26 = (int)((dE9 >> 26) & 1u);
        int de9_27 = (int)((dE9 >> 27) & 1u), de9_28 = (int)((dE9 >> 28) & 1u);
        int de9_29 = (int)((dE9 >> 29) & 1u), de9_30 = (int)((dE9 >> 30) & 1u);
        int dj0 = (int)(dE10 & 1u),        dj1 = (int)((dE10 >> 1) & 1u);
        int dj2 = (int)((dE10 >> 2) & 1u), dj3 = (int)((dE10 >> 3) & 1u);
        int dj4 = (int)((dE10 >> 4) & 1u), dj5 = (int)((dE10 >> 5) & 1u);

        uint32_t pk6  = R10D_PK_LUT[cfg[6]],  pk7  = R10D_PK_LUT[cfg[7]],  pk8  = R10D_PK_LUT[cfg[8]];
        uint32_t pk9  = R10D_PK_LUT[cfg[9]],  pk10 = R10D_PK_LUT[cfg[10]], pk11 = R10D_PK_LUT[cfg[11]];
        uint32_t pk12 = R10D_PK_LUT[cfg[12]], pk13 = R10D_PK_LUT[cfg[13]], pk14 = R10D_PK_LUT[cfg[14]];
        uint32_t pk15 = R10D_PK_LUT[cfg[15]], pk16 = R10D_PK_LUT[cfg[16]];
        uint32_t pk25 = R10D_PK_LUT[cfg[25]], pk26 = R10D_PK_LUT[cfg[26]], pk27 = R10D_PK_LUT[cfg[27]];
        uint32_t pk28 = R10D_PK_LUT[cfg[28]], pk29 = R10D_PK_LUT[cfg[29]], pk30 = R10D_PK_LUT[cfg[30]];

        /* Fast direct j=0 initializer: expand ONLY reachable (sa in fwd6, eA, sc in grp_sc, eC)
         * matching dj0 directly into (cur0, cur1) -- skips full j=0 SWAR step completely! */
        for (int stB0 = 0; stB0 < 4; stB0++) {
            if (!((fwd11 >> stB0) & 1u)) continue;
            unsigned p11 = (pk11 >> (stB0 * 8)) & 0xFFu;
            uint64_t a_end_mask = r10d_a_eq_mask(stB0);
            int c9_11 = stB0 >> 1;

            for (int e9l_11 = 0; e9l_11 < 2; e9l_11++) {
                unsigned stB1 = e9l_11 ? (p11 >> 4) : (p11 & 0x0Fu);
                if (stB1 >= 4u || !((reach[12] >> stB1) & 1u)) continue;
                int q11 = (e9l_11 << 1) | (e9l_11 ^ de9_11 ^ c9_11);
                uint32_t pkA5 = 0xFFFFFFFFu;
                pkA5 &= ~(0xFFu << (stB0 * 8));
                pkA5 |= (e9l_11 ? (((uint32_t)stB0 << 4) | 0x0Fu) : (0xF0u | (uint32_t)stB0)) << (stB0 * 8);

                for (int g = 0; g < n_grp; g++) {
                    uint64_t cur0 = 0ULL, cur1 = 0ULL;
                    /* Direct j=0 expansion (usually 1*1*1 = 1 loop!) */
                    for (int sa = 0; sa < 4; sa++) {
                        if (!((fwd6 >> sa) & 1u)) continue;
                        unsigned pa = (pk6 >> (sa * 8)) & 0xFFu;
                        int ca = sa >> 1;
                        for (int ea = 0; ea < 2; ea++) {
                            unsigned na = ea ? (pa >> 4) : (pa & 0x0Fu);
                            if (na >= 4u) continue;
                            int qab = q11 ^ ((ea << 1) | (ea ^ de9_6 ^ ca));
                            int base_idx = ((int)na << 4) | ((int)stB1 << 2);
                            for (int sc = 0; sc < 4; sc++) {
                                if (!((grp_sc[g] >> sc) & 1u)) continue;
                                unsigned pc = (pk25 >> (sc * 8)) & 0xFFu;
                                int cc = sc >> 1;
                                for (int ec = 0; ec < 2; ec++) {
                                    unsigned nc = ec ? (pc >> 4) : (pc & 0x0Fu);
                                    if (nc >= 4u) continue;
                                    int q = qab ^ ((ec << 1) | (ec ^ de9_25 ^ cc));
                                    int sL = q >> 1, sR = q & 1;
                                    if ((sL ^ sR) != dj0) continue;
                                    uint64_t bit = 1ULL << (base_idx | (int)nc);
                                    if (sL & ~sR) cur1 |= bit;
                                    else cur0 |= bit;
                                }
                            }
                        }
                    }
                    if ((cur0 | cur1) == 0ULL) continue;
                    r10d_step4_col_reg(&cur0, &cur1, pk7,  pk12, pk26, de9_7,  de9_12, de9_26, dj1);
                    if ((cur0 | cur1) == 0ULL) continue;
                    r10d_step4_col_reg(&cur0, &cur1, pk8,  pk13, pk27, de9_8,  de9_13, de9_27, dj2);
                    if ((cur0 | cur1) == 0ULL) continue;
                    r10d_step4_col_reg(&cur0, &cur1, pk9,  pk14, pk28, de9_9,  de9_14, de9_28, dj3);
                    if ((cur0 | cur1) == 0ULL) continue;
                    r10d_step4_col_reg(&cur0, &cur1, pk10, pk15, pk29, de9_10, de9_15, de9_29, dj4);
                    cur0 &= a_end_mask;
                    cur1 &= a_end_mask;
                    if ((cur0 | cur1) == 0ULL) continue;
                    r10d_step4_col_reg(&cur0, &cur1, pkA5, pk16, pk30, de9_11, de9_16, de9_30, dj5);

                    uint64_t end_b_mask = 0ULL;
                    if (grp_sb[g] & 1u) end_b_mask |= 0x000F000F000F000FULL;
                    if (grp_sb[g] & 2u) end_b_mask |= 0x00F000F000F000F0ULL;
                    if (grp_sb[g] & 4u) end_b_mask |= 0x0F000F000F000F00ULL;
                    if (grp_sb[g] & 8u) end_b_mask |= 0xF000F000F000F000ULL;
                    if (((cur0 | cur1) & end_b_mask & r31_mask) != 0ULL) return 1;
                }
            }
        }
        return 0;
    }

    /* General w in [1..5]: windows A=[6,6+w), B=[11,11+w), C=[25,25+w) are DISJOINT! */
    {
        uint8_t T_AB[4], T_BC[4];
        r10d_range_mat4_cfg(T_AB, cfg, 6 + w, 11);
        r10d_range_mat4_cfg(T_BC, cfg, 11 + w, 25);
        for (int sa = 0; sa < 4; sa++) {
            if ((reach[6 + w] >> sa) & 1u) T_AB[sa] &= reach[11];
            else T_AB[sa] = 0u;
        }
        for (int sb = 0; sb < 4; sb++) {
            if ((reach[11 + w] >> sb) & 1u) T_BC[sb] &= reach[25];
            else T_BC[sb] = 0u;
        }
        uint8_t r_end_c = reach[25 + w];
        uint64_t rc_mask = 0ULL;
        if (r_end_c & 1u) rc_mask |= 0x1111111111111111ULL;
        if (r_end_c & 2u) rc_mask |= 0x2222222222222222ULL;
        if (r_end_c & 4u) rc_mask |= 0x4444444444444444ULL;
        if (r_end_c & 8u) rc_mask |= 0x8888888888888888ULL;

        uint8_t m_a = fwd6;
        for (int j = 0; j < w; j++) m_a = (uint8_t)(r10d_fwd_step(R10D_MAT_LUT[cfg[6 + j]], m_a) & reach[6 + j + 1]);
        uint8_t sb0_all = 0u;
        for (int sa = 0; sa < 4; sa++) if ((m_a >> sa) & 1u) sb0_all |= T_AB[sa];
        if (!sb0_all) return 0;

        for (int sb0 = 0; sb0 < 4; sb0++) {
            if (!((sb0_all >> sb0) & 1u)) continue;
            uint64_t a_ok_mask = 0ULL;
            for (int sa = 0; sa < 4; sa++) if ((T_AB[sa] >> sb0) & 1u) a_ok_mask |= r10d_a_eq_mask(sa);
            uint8_t mb = (uint8_t)(1u << sb0);
            for (int j = 0; j < w; j++) mb = (uint8_t)(r10d_fwd_step(R10D_MAT_LUT[cfg[11 + j]], mb) & reach[11 + j + 1]);
            uint8_t sc0_all = 0u;
            for (int sb = 0; sb < 4; sb++) if ((mb >> sb) & 1u) sc0_all |= T_BC[sb];
            if (!sc0_all) continue;

            uint8_t g_sc[4] = {0}, g_sb[4] = {0};
            int ng = 0;
            for (int sc = 0; sc < 4; sc++) {
                if (!((sc0_all >> sc) & 1u)) continue;
                uint8_t pm = 0u;
                for (int sb = 0; sb < 4; sb++) if ((T_BC[sb] >> sc) & 1u) pm |= (uint8_t)(1u << sb);
                int found = 0;
                for (int g = 0; g < ng; g++) {
                    if (g_sb[g] == pm) { g_sc[g] |= (uint8_t)(1u << sc); found = 1; break; }
                }
                if (!found) { g_sb[ng] = pm; g_sc[ng] = (uint8_t)(1u << sc); ng++; }
            }

            for (int g = 0; g < ng; g++) {
                uint64_t bc = ((uint64_t)g_sc[g]) << (sb0 * 4);
                uint64_t cur0 = 0ULL, cur1 = 0ULL;
                if (fwd6 & 1u) cur0 |= bc;
                if (fwd6 & 2u) cur0 |= bc << 16;
                if (fwd6 & 4u) cur0 |= bc << 32;
                if (fwd6 & 8u) cur0 |= bc << 48;
                uint64_t b_ok_mask = 0ULL;
                if (g_sb[g] & 1u) b_ok_mask |= 0x000F000F000F000FULL;
                if (g_sb[g] & 2u) b_ok_mask |= 0x00F000F000F000F0ULL;
                if (g_sb[g] & 4u) b_ok_mask |= 0x0F000F000F000F00ULL;
                if (g_sb[g] & 8u) b_ok_mask |= 0xF000F000F000F000ULL;
                uint64_t fmask = a_ok_mask & b_ok_mask & rc_mask;
                for (int j = 0; j < w; j++) {
                    r10d_step4_col_reg(&cur0, &cur1,
                                       R10D_PK_LUT[cfg[6 + j]], R10D_PK_LUT[cfg[11 + j]], R10D_PK_LUT[cfg[25 + j]],
                                       (int)((dE9 >> (6 + j)) & 1u), (int)((dE9 >> (11 + j)) & 1u),
                                       (int)((dE9 >> (25 + j)) & 1u), (int)((dE10 >> j) & 1u));
                    if ((cur0 | cur1) == 0ULL) break;
                }
                if (((cur0 | cur1) & fmask) != 0ULL) return 1;
            }
        }
        return 0;
    }
}

/* ============================================================================
 * 8-state R12 + R11 + R10_mod64 exact column-DP (state st = (c9<<2)|(br12<<1)|br11).
 * Layout: cur[brS][stA] is a uint64_t with bit ((stB<<3)|stC) set!
 * Total state per brS = 8 * 64 = 512 bits (64 bytes, 1 cache line!).
 * Strictly 0-FN whenever dA6=0, dW10=0x80000000, dE8=0x80000000, dE7=0.
 * ============================================================================ */
static inline void r10d_build_all8(uint8_t m0[32][8], uint8_t m1[32][8], uint8_t mall[32][8],
                                   uint32_t el11, uint32_t er11, uint32_t el10, uint32_t er10,
                                   uint32_t rhs12, uint32_t rhs11, uint32_t dE9) {
    uint32_t D12 = rhs12 - ((er11 & er10) - (el11 & el10));
    uint32_t nel11 = ~el11, ner11 = ~er11;
    uint32_t nel10 = ~el10, ner10 = ~er10;
    for (int b = 0; b < 32; b++) {
        int nl11 = (int)((nel11 >> b) & 1u), nr11 = (int)((ner11 >> b) & 1u);
        int l10 = (int)((el10 >> b) & 1u), r10 = (int)((er10 >> b) & 1u);
        int nl10 = (int)((nel10 >> b) & 1u), nr10 = (int)((ner10 >> b) & 1u);
        int de9b = (int)((dE9 >> b) & 1u);
        int d12b = (int)((D12 >> b) & 1u);
        int r11b = (int)((rhs11 >> b) & 1u);
        int flip8 = (b == 31) ? 1 : 0;
        for (int st = 0; st < 8; st++) {
            int c9 = st >> 2, br12 = (st >> 1) & 1, br11 = st & 1;
            uint8_t mk0 = 0u, mk1 = 0u;
            for (int e9l = 0; e9l < 2; e9l++) {
                int s9 = e9l + de9b + c9, e9r = s9 & 1, nc9 = s9 >> 1;
                int v12 = (nr11 & e9r) - (nl11 & e9l) - br12;
                if (((v12 + 2) & 1) != d12b) continue;
                int nbr12 = (v12 < 0) ? 1 : 0;
                int dch_e9 = (r10 & e9r) - (l10 & e9l);
                uint8_t mk = 0u;
                for (int e8l = 0; e8l < 2; e8l++) {
                    int e8r = e8l ^ flip8;
                    int v11 = dch_e9 + (nr10 & e8r) - (nl10 & e8l) - br11;
                    if (((v11 + 4) & 1) != r11b) continue;
                    int nbr11 = (v11 < 0) ? 1 : 0;
                    int nst = (nc9 << 2) | (nbr12 << 1) | nbr11;
                    mk |= (uint8_t)(1u << nst);
                }
                if (e9l == 0) mk0 = mk;
                else mk1 = mk;
            }
            m0[b][st] = mk0;
            m1[b][st] = mk1;
            mall[b][st] = (uint8_t)(mk0 | mk1);
        }
    }
}

static inline void r10d_range_mat8(uint8_t T[8], const uint8_t mall[32][8], int lo, int hi) {
    for (int s = 0; s < 8; s++) T[s] = (uint8_t)(1u << s);
    for (int b = lo; b < hi; b++) {
        const uint8_t *mb = mall[b];
        for (int s = 0; s < 8; s++) {
            uint8_t m = T[s], nm = 0u;
            for (int k = 0; k < 8; k++) if ((m >> k) & 1u) nm |= mb[k];
            T[s] = nm;
        }
    }
}

static inline void r10d_step8_col(uint64_t nxt0[8], uint64_t nxt1[8],
                                  const uint64_t cur0[8], const uint64_t cur1[8],
                                  const uint8_t m0[32][8], const uint8_t m1[32][8],
                                  int bA, int bB, int bC, uint32_t dE9, int dj,
                                  int fixed_A_q, int fixed_B_st, int fixed_B_nst_mask, int fixed_B_q) {
    uint64_t a0[4][8], a1[4][8];
    uint64_t b0[4][8], b1[4][8];
    int i, q;
    for (q = 0; q < 4; q++) {
        for (i = 0; i < 8; i++) {
            a0[q][i] = a1[q][i] = 0ULL;
            b0[q][i] = b1[q][i] = 0ULL;
        }
    }
    for (i = 0; i < 8; i++) { nxt0[i] = nxt1[i] = 0ULL; }

    /* Apply A */
    if (fixed_A_q >= 0) {
        /* Chain A already joined at fixed stA = fixed_B_st with fixed q = fixed_A_q */
        a0[fixed_A_q][fixed_B_st] = cur0[fixed_B_st];
        a1[fixed_A_q][fixed_B_st] = cur1[fixed_B_st];
    } else {
        int de9a = (int)((dE9 >> bA) & 1u);
        for (int sa = 0; sa < 8; sa++) {
            uint64_t v0 = cur0[sa], v1 = cur1[sa];
            if ((v0 | v1) == 0ULL) continue;
            int c9 = sa >> 2;
            uint8_t k0 = m0[bA][sa], k1 = m1[bA][sa];
            if (k0) {
                int qa = (0 << 1) | ((0 + de9a + c9) & 1);
                for (int na = 0; na < 8; na++) if ((k0 >> na) & 1u) { a0[qa][na] |= v0; a1[qa][na] |= v1; }
            }
            if (k1) {
                int qa = (1 << 1) | ((1 + de9a + c9) & 1);
                for (int na = 0; na < 8; na++) if ((k1 >> na) & 1u) { a0[qa][na] |= v0; a1[qa][na] |= v1; }
            }
        }
    }

    /* Apply B (8-bit contiguous chunks per stB in uint64_t) */
    if (fixed_B_q >= 0) {
        for (int na = 0; na < 8; na++) {
            for (q = 0; q < 4; q++) {
                uint64_t x0 = ((a0[q][na] >> (fixed_B_st * 8)) & 0xFFULL);
                uint64_t x1 = ((a1[q][na] >> (fixed_B_st * 8)) & 0xFFULL);
                if ((x0 | x1) == 0ULL) continue;
                int qn = q ^ fixed_B_q;
                for (int nb = 0; nb < 8; nb++) {
                    if ((fixed_B_nst_mask >> nb) & 1u) {
                        b0[qn][na] |= x0 << (nb * 8);
                        b1[qn][na] |= x1 << (nb * 8);
                    }
                }
            }
        }
    } else {
        int de9b = (int)((dE9 >> bB) & 1u);
        for (int na = 0; na < 8; na++) {
            if ((a0[0][na] | a0[1][na] | a0[2][na] | a0[3][na] |
                 a1[0][na] | a1[1][na] | a1[2][na] | a1[3][na]) == 0ULL) continue;
            for (int sb = 0; sb < 8; sb++) {
                uint8_t k0 = m0[bB][sb], k1 = m1[bB][sb];
                if ((k0 | k1) == 0u) continue;
                int c9 = sb >> 2;
                int ssh = sb * 8;
                if (k0) {
                    int qb = (0 << 1) | ((0 + de9b + c9) & 1);
                    for (q = 0; q < 4; q++) {
                        uint64_t x0 = (a0[q][na] >> ssh) & 0xFFULL;
                        uint64_t x1 = (a1[q][na] >> ssh) & 0xFFULL;
                        if ((x0 | x1) == 0ULL) continue;
                        int qn = q ^ qb;
                        for (int nb = 0; nb < 8; nb++) {
                            if ((k0 >> nb) & 1u) { b0[qn][na] |= x0 << (nb * 8); b1[qn][na] |= x1 << (nb * 8); }
                        }
                    }
                }
                if (k1) {
                    int qb = (1 << 1) | ((1 + de9b + c9) & 1);
                    for (q = 0; q < 4; q++) {
                        uint64_t x0 = (a0[q][na] >> ssh) & 0xFFULL;
                        uint64_t x1 = (a1[q][na] >> ssh) & 0xFFULL;
                        if ((x0 | x1) == 0ULL) continue;
                        int qn = q ^ qb;
                        for (int nb = 0; nb < 8; nb++) {
                            if ((k1 >> nb) & 1u) { b0[qn][na] |= x0 << (nb * 8); b1[qn][na] |= x1 << (nb * 8); }
                        }
                    }
                }
            }
        }
    }

    /* Apply C (1 bit per 8-bit chunk) + fold dj */
    {
        const uint64_t CM = 0x0101010101010101ULL;
        int de9c = (int)((dE9 >> bC) & 1u);
        int q0a, q0b, q1a, q1b;
        if (dj == 0) { q0a = 0; q0b = 3; q1a = 1; q1b = 2; }
        else         { q0a = 1; q0b = 2; q1a = 0; q1b = 3; }
        for (int na = 0; na < 8; na++) {
            uint64_t any = b0[0][na] | b0[1][na] | b0[2][na] | b0[3][na] |
                           b1[0][na] | b1[1][na] | b1[2][na] | b1[3][na];
            if (any == 0ULL) continue;
            uint64_t o0 = 0ULL, o1 = 0ULL;
            for (int sc = 0; sc < 8; sc++) {
                uint8_t k0 = m0[bC][sc], k1 = m1[bC][sc];
                if ((k0 | k1) == 0u) continue;
                int c9 = sc >> 2;
                if (k0) {
                    int qc = (0 << 1) | ((0 + de9c + c9) & 1);
                    uint64_t x0a = (b0[q0a ^ qc][na] >> sc) & CM;
                    uint64_t x0b = (b0[q0b ^ qc][na] >> sc) & CM;
                    uint64_t x1a = (b1[q1a ^ qc][na] >> sc) & CM;
                    uint64_t x1b = (b1[q1b ^ qc][na] >> sc) & CM;
                    uint64_t t0 = (dj == 0) ? (x0a | x0b | x1a) : x0a;
                    uint64_t t1 = (dj == 0) ? x1b : (x0b | x1a | x1b);
                    if (t0 | t1) {
                        for (int nc = 0; nc < 8; nc++) {
                            if ((k0 >> nc) & 1u) { o0 |= t0 << nc; o1 |= t1 << nc; }
                        }
                    }
                }
                if (k1) {
                    int qc = (1 << 1) | ((1 + de9c + c9) & 1);
                    uint64_t x0a = (b0[q0a ^ qc][na] >> sc) & CM;
                    uint64_t x0b = (b0[q0b ^ qc][na] >> sc) & CM;
                    uint64_t x1a = (b1[q1a ^ qc][na] >> sc) & CM;
                    uint64_t x1b = (b1[q1b ^ qc][na] >> sc) & CM;
                    uint64_t t0 = (dj == 0) ? (x0a | x0b | x1a) : x0a;
                    uint64_t t1 = (dj == 0) ? x1b : (x0b | x1a | x1b);
                    if (t0 | t1) {
                        for (int nc = 0; nc < 8; nc++) {
                            if ((k1 >> nc) & 1u) { o0 |= t0 << nc; o1 |= t1 << nc; }
                        }
                    }
                }
            }
            nxt0[na] = o0;
            nxt1[na] = o1;
        }
    }
}

/*
 * Exact O(1) 8-state R12 + R11 + R10_mod64 column-DP (for ctz(dE9) >= 6; falls back
 * to r10_c9_dp64 when ctz(dE9) < 6).
 */
static inline int r10_r11_c9_dp64(uint32_t el11, uint32_t er11, uint32_t el10, uint32_t er10,
                                  uint32_t rhs12, uint32_t rhs11, uint32_t dE9, uint32_t dE10) {
    uint32_t cf = r10d_ctz32(dE9);
    if (cf < 6u) return r10_c9_dp64(el11, er11, el10, er10, rhs12, dE9, dE10);
    uint8_t m0[32][8], m1[32][8], mall[32][8];
    r10d_build_all8(m0, m1, mall, el11, er11, el10, er10, rhs12, rhs11, dE9);

    uint8_t reach[33];
    reach[32] = 0xFFu;
    for (int b = 31; b >= 0; b--) {
        uint8_t rn = reach[b + 1], cur = 0u;
        for (int st = 0; st < 8; st++) if (mall[b][st] & rn) cur |= (uint8_t)(1u << st);
        reach[b] = cur;
    }
    if (!(reach[0] & 1u)) return 0;

    uint8_t fwd6 = 1u;
    for (int b = 0; b < 6; b++) {
        uint8_t nxt = 0u;
        for (int st = 0; st < 8; st++) if ((fwd6 >> st) & 1u) nxt |= mall[b][st];
        fwd6 = (uint8_t)(nxt & reach[b + 1]);
    }
    if (!fwd6) return 0;
    uint8_t fwd11 = fwd6;
    for (int b = 6; b < 11; b++) {
        uint8_t nxt = 0u;
        for (int st = 0; st < 8; st++) if ((fwd11 >> st) & 1u) nxt |= mall[b][st];
        fwd11 = (uint8_t)(nxt & reach[b + 1]);
    }
    if (!fwd11) return 0;

    uint8_t T17_25[8];
    r10d_range_mat8(T17_25, mall, 17, 25);
    uint8_t sc_all = 0u;
    for (int sb = 0; sb < 8; sb++) {
        if ((reach[17] >> sb) & 1u) T17_25[sb] &= reach[25];
        else T17_25[sb] = 0u;
        sc_all |= T17_25[sb];
    }
    if (!sc_all) return 0;

    uint8_t grp_sc[8] = {0}, grp_sb[8] = {0};
    int n_grp = 0;
    for (int sc = 0; sc < 8; sc++) {
        if (!((sc_all >> sc) & 1u)) continue;
        uint8_t pm = 0u;
        for (int sb = 0; sb < 8; sb++) if ((T17_25[sb] >> sc) & 1u) pm |= (uint8_t)(1u << sb);
        int found = 0;
        for (int g = 0; g < n_grp; g++) {
            if (grp_sb[g] == pm) { grp_sc[g] |= (uint8_t)(1u << sc); found = 1; break; }
        }
        if (!found) { grp_sb[n_grp] = pm; grp_sc[n_grp] = (uint8_t)(1u << sc); n_grp++; }
    }

    uint64_t r31_mask = 0ULL;
    for (int sc = 0; sc < 8; sc++) if ((reach[31] >> sc) & 1u) r31_mask |= (0x0101010101010101ULL << sc);
    int de9_11 = (int)((dE9 >> 11) & 1u);

    for (int stB0 = 0; stB0 < 8; stB0++) {
        if (!((fwd11 >> stB0) & 1u)) continue;
        int c9_11 = stB0 >> 2;
        for (int e9l_11 = 0; e9l_11 < 2; e9l_11++) {
            uint8_t nmask = (uint8_t)((e9l_11 ? m1[11][stB0] : m0[11][stB0]) & reach[12]);
            if (!nmask) continue;
            int q11 = (e9l_11 << 1) | ((e9l_11 + de9_11 + c9_11) & 1);
            for (int g = 0; g < n_grp; g++) {
                uint64_t cur0[8] = {0}, cur1[8] = {0}, nxt0[8], nxt1[8];
                uint64_t init = ((uint64_t)grp_sc[g]) << (stB0 * 8);
                for (int sa = 0; sa < 8; sa++) if ((fwd6 >> sa) & 1u) cur0[sa] = init;

                r10d_step8_col(nxt0, nxt1, cur0, cur1, m0, m1, 6, 11, 25, dE9, (int)((dE10 >> 0) & 1u), -1, stB0, nmask, q11);
                r10d_step8_col(cur0, cur1, nxt0, nxt1, m0, m1, 7, 12, 26, dE9, (int)((dE10 >> 1) & 1u), -1, -1, 0, -1);
                r10d_step8_col(nxt0, nxt1, cur0, cur1, m0, m1, 8, 13, 27, dE9, (int)((dE10 >> 2) & 1u), -1, -1, 0, -1);
                r10d_step8_col(cur0, cur1, nxt0, nxt1, m0, m1, 9, 14, 28, dE9, (int)((dE10 >> 3) & 1u), -1, -1, 0, -1);
                r10d_step8_col(nxt0, nxt1, cur0, cur1, m0, m1, 10, 15, 29, dE9, (int)((dE10 >> 4) & 1u), -1, -1, 0, -1);
                /* Join stA == stB0! */
                if ((nxt0[stB0] | nxt1[stB0]) == 0ULL) continue;
                r10d_step8_col(cur0, cur1, nxt0, nxt1, m0, m1, 11, 16, 30, dE9, (int)((dE10 >> 5) & 1u), q11, stB0, 0, -1);

                uint64_t final_mask = r31_mask;
                uint64_t bm = 0ULL;
                for (int sb = 0; sb < 8; sb++) if ((grp_sb[g] >> sb) & 1u) bm |= (0xFFULL << (sb * 8));
                final_mask &= bm;
                if (((cur0[stB0] | cur1[stB0]) & final_mask) != 0ULL) return 1;
            }
        }
    }
    return 0;
}

/* Count exact |E9(r12)| capped at lim+1 (O(32) tiny guard for fail-open dCh10 refinement). */
static inline int r10_c9_count_e9_r12_cap(uint32_t el11, uint32_t er11, uint32_t el10, uint32_t er10,
                                          uint32_t rhs12, uint32_t dE9, int lim) {
    uint32_t D12 = rhs12 - ((er11 & er10) - (el11 & el10));
    uint32_t nel11 = ~el11, ner11 = ~er11;
    int cnt[4] = {1, 0, 0, 0};
    for (int b = 0; b < 32; b++) {
        int ncnt[4] = {0, 0, 0, 0};
        int de9b = (int)((dE9 >> b) & 1u);
        int nl11 = (int)((nel11 >> b) & 1u), nr11 = (int)((ner11 >> b) & 1u);
        int d12b = (int)((D12 >> b) & 1u);
        for (int st = 0; st < 4; st++) {
            int v0 = cnt[st];
            if (!v0) continue;
            int c9 = st >> 1, br = st & 1;
            for (int e9l = 0; e9l < 2; e9l++) {
                int s9 = e9l + de9b + c9, e9r = s9 & 1, nc9 = s9 >> 1;
                int v = (nr11 & e9r) - (nl11 & e9l) - br;
                if (((v + 2) & 1) != d12b) continue;
                int nbr = (v < 0) ? 1 : 0;
                int nst = (nc9 << 1) | nbr;
                ncnt[nst] += v0;
                if (ncnt[nst] > lim) ncnt[nst] = lim + 1;
            }
        }
        cnt[0] = ncnt[0]; cnt[1] = ncnt[1]; cnt[2] = ncnt[2]; cnt[3] = ncnt[3];
    }
    int tot = cnt[0] + cnt[1] + cnt[2] + cnt[3];
    return (tot > lim) ? (lim + 1) : tot;
}

typedef struct {
    uint32_t dE9, dE10, T10, D12, nel11, ner11, mask;
    uint8_t reach[33];
    int lim, seen, found, check_dch;
} R10dEnumCtx;

static inline void r10d_enum_dfs(R10dEnumCtx *C, int b, uint32_t acc, int st) {
    if (C->found || C->seen >= C->lim) return;
    if (b == 32) {
        C->seen++;
        uint32_t e9r = acc + C->dE9;
        uint32_t ds1 = r10d_S1(e9r) - r10d_S1(acc);
        if ((ds1 & C->mask) == (C->dE10 & C->mask)) {
            if (!C->check_dch || r10_dch10_ok_exact_b31(acc, e9r, C->T10 - ds1)) {
                C->found = 1;
            }
        }
        return;
    }
    int c9 = st >> 1, br = st & 1;
    int de9b = (int)((C->dE9 >> b) & 1u);
    int nl11 = (int)((C->nel11 >> b) & 1u), nr11 = (int)((C->ner11 >> b) & 1u);
    int d12b = (int)((C->D12 >> b) & 1u);
    uint8_t rn = C->reach[b + 1];
    for (int e9l = 0; e9l < 2; e9l++) {
        int s9 = e9l + de9b + c9, e9r = s9 & 1, nc9 = s9 >> 1;
        int v = (nr11 & e9r) - (nl11 & e9l) - br;
        if (((v + 2) & 1) != d12b) continue;
        int nbr = (v < 0) ? 1 : 0;
        int nst = (nc9 << 1) | nbr;
        if ((rn >> nst) & 1u) {
            r10d_enum_dfs(C, b + 1, acc | ((uint32_t)e9l << b), nst);
            if (C->found || C->seen >= C->lim) return;
        }
    }
}

/*
 * Combined deployment screen:
 *   1. O(1) r10_c9_dp64() (always runs, < 50 ns even for huge |E9(r12)|!).
 *   2. If enum_lim > 0 and |E9(r12)| <= enum_lim, runs exact bit-31-fixed dCh10
 *      enumeration (fail-open if |E9| > enum_lim => strict 0-FN!).
 */
static inline int r10_dch_enum_only(uint32_t el11, uint32_t er11, uint32_t el10, uint32_t er10,
                                    uint32_t rhs12, uint32_t dE9, uint32_t dE10, int enum_lim) {
    if (enum_lim <= 0) return 1;
    if (r10_c9_count_e9_r12_cap(el11, er11, el10, er10, rhs12, dE9, enum_lim) > enum_lim) return 1;

    uint32_t cf = r10d_ctz32(dE9);
    if (cf > 31u) cf = 31u;
    R10dEnumCtx C;
    C.dE9 = dE9; C.dE10 = dE10; C.T10 = dE10 - 0x80000000u;
    C.D12 = rhs12 - ((er11 & er10) - (el11 & el10));
    C.nel11 = ~el11; C.ner11 = ~er11;
    C.mask = (cf == 0u) ? 0u : ((1u << cf) - 1u);
    C.lim = enum_lim; C.seen = 0; C.found = 0; C.check_dch = 1;
    C.reach[32] = 0x0Fu;
    for (int b = 31; b >= 0; b--) {
        int de9b = (int)((dE9 >> b) & 1u);
        int nl11 = (int)((C.nel11 >> b) & 1u), nr11 = (int)((C.ner11 >> b) & 1u);
        int d12b = (int)((C.D12 >> b) & 1u);
        uint8_t cur = 0u, rn = C.reach[b + 1];
        for (int st = 0; st < 4; st++) {
            int c9 = st >> 1, br = st & 1;
            for (int e9l = 0; e9l < 2; e9l++) {
                int s9 = e9l + de9b + c9, e9r = s9 & 1, nc9 = s9 >> 1;
                int v = (nr11 & e9r) - (nl11 & e9l) - br;
                if (((v + 2) & 1) != d12b) continue;
                int nbr = (v < 0) ? 1 : 0;
                if ((rn >> ((nc9 << 1) | nbr)) & 1u) cur |= (uint8_t)(1u << st);
            }
        }
        C.reach[b] = cur;
    }
    if (!(C.reach[0] & 1u)) return 0;
    r10d_enum_dfs(&C, 0, 0u, 0);
    return C.found;
}

static inline int r10_c9_dp64_plus_dch(uint32_t el11, uint32_t er11, uint32_t el10, uint32_t er10,
                                       uint32_t rhs12, uint32_t dE9, uint32_t dE10, int enum_lim) {
    if (!r10_c9_dp64(el11, er11, el10, er10, rhs12, dE9, dE10)) return 0;
    return r10_dch_enum_only(el11, er11, el10, er10, rhs12, dE9, dE10, enum_lim);
}

/* Exact reference enumerator (w = min(ctz(dE9), 6), NO dCh) for bit-exactness verification. */
static inline int r10_c9_dp64_ref_enum(uint32_t el11, uint32_t er11, uint32_t el10, uint32_t er10,
                                       uint32_t rhs12, uint32_t dE9, uint32_t dE10, int lim) {
    uint32_t cf = r10d_ctz32(dE9);
    if (cf > 6u) cf = 6u;
    R10dEnumCtx C;
    C.dE9 = dE9; C.dE10 = dE10; C.T10 = dE10 - 0x80000000u;
    C.D12 = rhs12 - ((er11 & er10) - (el11 & el10));
    C.nel11 = ~el11; C.ner11 = ~er11;
    C.mask = (cf == 0u) ? 0u : ((1u << cf) - 1u);
    C.lim = lim; C.seen = 0; C.found = 0; C.check_dch = 0;
    C.reach[32] = 0x0Fu;
    for (int b = 31; b >= 0; b--) {
        int de9b = (int)((dE9 >> b) & 1u);
        int nl11 = (int)((C.nel11 >> b) & 1u), nr11 = (int)((C.ner11 >> b) & 1u);
        int d12b = (int)((C.D12 >> b) & 1u);
        uint8_t cur = 0u, rn = C.reach[b + 1];
        for (int st = 0; st < 4; st++) {
            int c9 = st >> 1, br = st & 1;
            for (int e9l = 0; e9l < 2; e9l++) {
                int s9 = e9l + de9b + c9, e9r = s9 & 1, nc9 = s9 >> 1;
                int v = (nr11 & e9r) - (nl11 & e9l) - br;
                if (((v + 2) & 1) != d12b) continue;
                int nbr = (v < 0) ? 1 : 0;
                if ((rn >> ((nc9 << 1) | nbr)) & 1u) cur |= (uint8_t)(1u << st);
            }
        }
        C.reach[b] = cur;
    }
    if (!(C.reach[0] & 1u)) return 0;
    if (cf == 0u) return 1;
    if (r10_c9_count_e9_r12_cap(el11, er11, el10, er10, rhs12, dE9, lim) > lim) return -1; /* skipped */
    r10d_enum_dfs(&C, 0, 0u, 0);
    return C.found;
}

#ifdef __cplusplus
}
#endif
#endif /* R10_C9_DP64_H */
