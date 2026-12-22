/*
 * dp20_r12_r11_w16_m9_dfa.h -- Standalone ISO C99 Constructive DFA Pack for SHA-256 R=39:
 *   1. bad_c10_3bit(): 1-cycle 0-FN prefilter (Lamb @lamb356)
 *   2. j8_dw27_naf_overlap(): NAF overlap scorer for s1(nw17L)[12,14,21] coset ranking
 *   3. r12_r11_dp20_depth() & solve_r12_r11_dp20_rand():
 *        Exact 20-state (R12 \cap R11_exact) E9L constructive sampler preserving
 *        W16L, E12L, EL11, EL10, dE9, Step-16, T2 (xA8..xA5), dW[31]==0, and M9.
 *   4. w16_dfa2048_m9_sample():
 *        Exact 2048-state (uint32_t[8][8]) M9-safe w16 DFA tracking
 *        s0(nw16L)[17,25,27] x S0(na8L)[9,18,29] (100% M9 validity, 30.7x live w16 lift).
 *   5. R39A2ChampionSpec: Evolved Track-A2 controller parameter spec
 *        (g16_dp20_posthook_every_scar: 215x KAT32 cold-start, 12.87x train lift,
 *        1.59x held-out lift over identical-dp20 imperative-DFA baseline).
 *
 * Portable ISO C99: zero x86/AVX intrinsics, zero heap allocations, zero UB.
 * Compile check:
 *   gcc -std=c99 -O2 -march=x86-64 -Wall -Wextra -Wpedantic -Werror ...
 *
 * Attribution:
 *   Dariia Porechna (@dariolina, valid Yukon submission ef0e26f8-c821-488c-9326-8eaf0b223028),
 *   Lamb (@lamb356), Jeremy Benisek (CyberAxe, @Jbenisek), Devon Jonte (@devonjonte), @omergoldz.
 */
#ifndef DP20_R12_R11_W16_M9_DFA_H
#define DP20_R12_R11_W16_M9_DFA_H

#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define R39DFA_H32 0x80000000u

static inline uint32_t r39dfa_rotr32(uint32_t x, unsigned int n) {
    return n ? ((x >> n) | (x << (32u - n))) : x;
}
static inline uint32_t r39dfa_S0(uint32_t x) {
    return r39dfa_rotr32(x, 2u) ^ r39dfa_rotr32(x, 13u) ^ r39dfa_rotr32(x, 22u);
}
static inline uint32_t r39dfa_S1(uint32_t x) {
    return r39dfa_rotr32(x, 6u) ^ r39dfa_rotr32(x, 11u) ^ r39dfa_rotr32(x, 25u);
}
static inline uint32_t r39dfa_s0(uint32_t x) {
    return r39dfa_rotr32(x, 7u) ^ r39dfa_rotr32(x, 18u) ^ (x >> 3u);
}
static inline uint32_t r39dfa_s1(uint32_t x) {
    return r39dfa_rotr32(x, 17u) ^ r39dfa_rotr32(x, 19u) ^ (x >> 10u);
}
static inline uint32_t r39dfa_ch32(uint32_t e, uint32_t f, uint32_t g) {
    return (e & f) ^ ((~e) & g);
}
static inline uint32_t r39dfa_maj32(uint32_t a, uint32_t b, uint32_t c) {
    return (a & b) ^ (a & c) ^ (b & c);
}
static inline int r39dfa_floor_div2(int v) {
    return (v >= 0) ? (v / 2) : ((v - 1) / 2);
}
static inline int r39dfa_ctz32(uint32_t m) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctz(m);
#else
    int n = 0;
    while ((m & 1u) == 0u) { m >>= 1u; n++; }
    return n;
#endif
}
static inline int r39dfa_popcnt32(uint32_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcount(x);
#else
    int c = 0;
    while (x) { x &= x - 1u; c++; }
    return c;
#endif
}
static inline uint32_t r39dfa_mask_b(int B) {
    return (B >= 32) ? 0xffffffffu : ((1u << (unsigned int)B) - 1u);
}
static inline uint64_t r39dfa_xs64(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27u)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31u);
}
static inline int r39dfa_pick_bit(uint64_t *rng, uint32_t mask) {
    int n = r39dfa_popcnt32(mask);
    if (n <= 0) return -1;
    int idx = (int)((uint32_t)(r39dfa_xs64(rng) >> 32u) % (uint32_t)n);
    while (mask) {
        int b = r39dfa_ctz32(mask);
        mask &= mask - 1u;
        if (idx-- == 0) return b;
    }
    return -1;
}

/* ============================================================================
 * 1. Lamb's 1-Cycle 0-FN bad_c10_3bit Prefilter
 * ============================================================================ */
static inline uint32_t r39dfa_bad_c10_3bit(uint32_t r0, uint32_t xe9) {
    return r0 & (~xe9) & (xe9 << 1u) & (r0 << 1u) & (~(xe9 << 2u));
}

/* ============================================================================
 * 2. NAF Overlap Scorer for W17 Mode-C dW12 Cosets
 * ============================================================================ */
static inline double r39dfa_j8_dw27_naf_overlap(uint32_t dW12, uint32_t dS1_16) {
    uint32_t d12 = (dW12 & R39DFA_H32) ? (0u - dW12) : dW12;
    uint32_t naf12 = (d12 + (d12 << 1u)) ^ d12;
    uint32_t img = r39dfa_rotr32(naf12, 7u) | r39dfa_rotr32(naf12, 18u) | (naf12 >> 3u);
    uint32_t ds1 = (dS1_16 & R39DFA_H32) ? (0u - dS1_16) : dS1_16;
    uint32_t nafs1 = (ds1 + (ds1 << 1u)) ^ ds1;
    int tot = r39dfa_popcnt32(nafs1);
    if (tot <= 0) return 1.0;
    return (double)r39dfa_popcnt32(nafs1 & img) / (double)tot;
}

/* ============================================================================
 * 3. Exact 20-State (R12 \cap R11_exact) E9L Constructive Sampler (dp20)
 *    State index: c9*10 + br*5 + (c11 + 2), with c9 in {0,1}, br in {0,1}, c11 in {-2..2}.
 * ============================================================================ */
static inline int r39dfa_r12_r11_dp20_depth(uint32_t el11, uint32_t er11,
                                            uint32_t el10, uint32_t er10,
                                            uint32_t dE9, uint32_t rhs12, uint32_t rhs11) {
    uint32_t D12 = rhs12 - ((er11 & er10) - (el11 & el10));
    uint32_t nel11 = ~el11, ner11 = ~er11;
    uint32_t xe10 = el10 ^ er10, m10 = (~el10) & er10;
    uint32_t z31_10 = ((~el10) & (~er10)) & R39DFA_H32;
    uint32_t mask = (1u << 2u);
    for (int b = 0; b < 32; b++) {
        unsigned int ub = (unsigned int)b;
        int de9b = (int)((dE9 >> ub) & 1u);
        int nl11 = (int)((nel11 >> ub) & 1u), nr11 = (int)((ner11 >> ub) & 1u);
        int d12b = (int)((D12 >> ub) & 1u);
        int e10lb = (int)((el10 >> ub) & 1u), e10rb = (int)((er10 >> ub) & 1u);
        int xe10b = (int)((xe10 >> ub) & 1u), s0bb = (int)((rhs11 >> ub) & 1u);
        int m10b = (int)((m10 >> ub) & 1u), z31b = (int)((z31_10 >> ub) & 1u);
        uint32_t nm = 0u, m = mask;
        while (m) {
            int s = r39dfa_ctz32(m);
            m &= m - 1u;
            int c9 = (s >= 10) ? 1 : 0, r = s - c9 * 10;
            int br = (r >= 5) ? 1 : 0, c11 = (r - br * 5) - 2;
            for (int e9lb = 0; e9lb < 2; e9lb++) {
                int s9 = e9lb + de9b + c9, e9rb = s9 & 1, nc9 = s9 >> 1;
                int v12 = (nr11 & e9rb) - (nl11 & e9lb) - br;
                if (((v12 + 2) & 1) != d12b) continue;
                int nbr = (v12 < 0) ? 1 : 0;
                int val11 = s0bb - (e10rb & e9rb) + (e10lb & e9lb) + m10b - z31b + c11;
                if (!xe10b && (val11 & 1) != 0) continue;
                int nc11 = r39dfa_floor_div2(val11);
                if (nc11 < -2 || nc11 > 2) continue;
                nm |= (1u << (unsigned int)(nc9 * 10 + nbr * 5 + (nc11 + 2)));
            }
        }
        if (!nm) return b;
        mask = nm;
    }
    return 32;
}

static inline int r39dfa_solve_r12_r11_dp20_rand(uint32_t el11, uint32_t er11,
                                                 uint32_t el10, uint32_t er10,
                                                 uint32_t dE9, uint32_t rhs12, uint32_t rhs11,
                                                 int B, uint64_t *rng, uint32_t *out_e9l) {
    uint32_t D12 = rhs12 - ((er11 & er10) - (el11 & el10));
    uint32_t nel11 = ~el11, ner11 = ~er11;
    uint32_t xe10 = el10 ^ er10, m10 = (~el10) & er10;
    uint32_t z31_10 = ((~el10) & (~er10)) & R39DFA_H32;
    uint32_t fwd[33];
    fwd[0] = (1u << 2u);
    for (int b = 0; b < 32; b++) {
        unsigned int ub = (unsigned int)b;
        int de9b = (int)((dE9 >> ub) & 1u);
        int nl11 = (int)((nel11 >> ub) & 1u), nr11 = (int)((ner11 >> ub) & 1u);
        int d12b = (int)((D12 >> ub) & 1u);
        int e10lb = (int)((el10 >> ub) & 1u), e10rb = (int)((er10 >> ub) & 1u);
        int xe10b = (int)((xe10 >> ub) & 1u), s0bb = (int)((rhs11 >> ub) & 1u);
        int m10b = (int)((m10 >> ub) & 1u), z31b = (int)((z31_10 >> ub) & 1u);
        uint32_t nm = 0u, m = fwd[b];
        while (m) {
            int s = r39dfa_ctz32(m);
            m &= m - 1u;
            int c9 = (s >= 10) ? 1 : 0, r = s - c9 * 10;
            int br = (r >= 5) ? 1 : 0, c11 = (r - br * 5) - 2;
            for (int e9lb = 0; e9lb < 2; e9lb++) {
                int s9 = e9lb + de9b + c9, e9rb = s9 & 1, nc9 = s9 >> 1;
                int v12 = (nr11 & e9rb) - (nl11 & e9lb) - br;
                if (((v12 + 2) & 1) != d12b) continue;
                int nbr = (v12 < 0) ? 1 : 0;
                if (b < B) {
                    int val11 = s0bb - (e10rb & e9rb) + (e10lb & e9lb) + m10b - z31b + c11;
                    if (!xe10b && (val11 & 1) != 0) continue;
                    int nc11 = r39dfa_floor_div2(val11);
                    if (nc11 < -2 || nc11 > 2) continue;
                    nm |= (1u << (unsigned int)(nc9 * 10 + nbr * 5 + (nc11 + 2)));
                } else {
                    nm |= (1u << (unsigned int)(nc9 * 10 + nbr * 5 + 2));
                }
            }
        }
        if (!nm) return 0;
        fwd[b + 1] = nm;
    }
    int cur = r39dfa_pick_bit(rng, fwd[32]);
    if (cur < 0) return 0;
    uint32_t e9l = 0u;
    for (int b = 31; b >= 0; b--) {
        unsigned int ub = (unsigned int)b;
        int de9b = (int)((dE9 >> ub) & 1u);
        int nl11 = (int)((nel11 >> ub) & 1u), nr11 = (int)((ner11 >> ub) & 1u);
        int d12b = (int)((D12 >> ub) & 1u);
        int e10lb = (int)((el10 >> ub) & 1u), e10rb = (int)((er10 >> ub) & 1u);
        int xe10b = (int)((xe10 >> ub) & 1u), s0bb = (int)((rhs11 >> ub) & 1u);
        int m10b = (int)((m10 >> ub) & 1u), z31b = (int)((z31_10 >> ub) & 1u);
        int p_st[40], p_e9[40], np = 0;
        uint32_t m = fwd[b];
        while (m) {
            int s = r39dfa_ctz32(m);
            m &= m - 1u;
            int c9 = (s >= 10) ? 1 : 0, r = s - c9 * 10;
            int br = (r >= 5) ? 1 : 0, c11 = (r - br * 5) - 2;
            for (int e9lb = 0; e9lb < 2; e9lb++) {
                int s9 = e9lb + de9b + c9, e9rb = s9 & 1, nc9 = s9 >> 1;
                int v12 = (nr11 & e9rb) - (nl11 & e9lb) - br;
                if (((v12 + 2) & 1) != d12b) continue;
                int nbr = (v12 < 0) ? 1 : 0;
                int nst;
                if (b < B) {
                    int val11 = s0bb - (e10rb & e9rb) + (e10lb & e9lb) + m10b - z31b + c11;
                    if (!xe10b && (val11 & 1) != 0) continue;
                    int nc11 = r39dfa_floor_div2(val11);
                    if (nc11 < -2 || nc11 > 2) continue;
                    nst = nc9 * 10 + nbr * 5 + (nc11 + 2);
                } else {
                    nst = nc9 * 10 + nbr * 5 + 2;
                }
                if (nst == cur && np < 40) { p_st[np] = s; p_e9[np] = e9lb; np++; }
            }
        }
        if (np == 0) return 0;
        int pick = (np > 1) ? (int)((uint32_t)(r39dfa_xs64(rng) >> 32u) % (uint32_t)np) : 0;
        if (p_e9[pick]) e9l |= (1u << ub);
        cur = p_st[pick];
    }
    *out_e9l = e9l;
    return 1;
}

/* ============================================================================
 * 4. Exact 2048-State M9-Safe w16 DFA (s0(nw16L)[17,25,27] x S0(na8L)[9,18,29])
 *    Guarantees: Step-16 exact, xA8 == H32, xA7 == 0, dW[31] == 0, and M9 trunk valid!
 * ============================================================================ */
typedef struct {
    uint32_t K_eL, K_eR, K_aL;
    uint32_t tgt;
    uint32_t e14L, e14R, e13L, e13R;
    uint32_t a10L, a10R, a9L, a9R;
    uint32_t xw16_mask, w16_req_val;
    int req_s0_p;
    uint8_t ok_m9_mask; /* bit m in 0..7 set iff S0(na8L)[9,18,29]==m yields valid M9 dS1_8 */
} W16M9DFAParams;

static inline uint8_t r39dfa_w16_s0_par_bit(int b) {
    uint32_t y0 = r39dfa_s0(1u << (unsigned int)b);
    return (uint8_t)(((y0 >> 17u) & 1u) | (((y0 >> 25u) & 1u) << 1u) | (((y0 >> 27u) & 1u) << 2u));
}

/* S0(x)[9] = x[11]^x[22]^x[31], S0(x)[18] = x[8]^x[20]^x[31], S0(x)[29] = x[10]^x[19]^x[31] */
static inline uint8_t r39dfa_m9_a8_par_bit(int b) {
    uint8_t p = 0u;
    if (b == 11 || b == 22 || b == 31) p |= 1u;
    if (b == 8  || b == 20 || b == 31) p |= 2u;
    if (b == 10 || b == 19 || b == 31) p |= 4u;
    return p;
}

static inline uint8_t r39dfa_compute_ok_m9_mask(uint32_t dA9, uint32_t dW16) {
    uint8_t ok = 0u;
    for (int i = 0; i < 8; i++) {
        int s9  = (i & 1) ? -1 : 1;
        int s18 = (i & 2) ? -1 : 1;
        int s29 = (i & 4) ? -1 : 1;
        uint32_t ds0 = (uint32_t)(s9 * (1 << 9) + s18 * (1 << 18) + s29 * (1 << 29));
        uint32_t tgt = (((dA9 - ds0) & 0x7fffffffu) - dW16) & 0x7fffffffu;
        for (int j = 0; j < 8; j++) {
            int s6  = (j & 1) ? -1 : 1;
            int s20 = (j & 2) ? -1 : 1;
            int s25 = (j & 4) ? -1 : 1;
            uint32_t ds1 = (uint32_t)(s6 * (1 << 6) + s20 * (1 << 20) + s25 * (1 << 25));
            if ((ds1 & 0x7fffffffu) == tgt) {
                ok |= (uint8_t)(1u << (unsigned int)i);
                break;
            }
        }
    }
    return ok;
}

static inline int r39dfa_w16_m9_step_state(const W16M9DFAParams *p, int b, int st, int w,
                                           int *out_naL) {
    unsigned int ub = (unsigned int)b;
    int bL = (st >> 4) & 1;
    int bR = (st >> 3) & 1;
    int bA = (st >> 2) & 1;
    int ceq = (st & 3) - 2;

    int vL = (int)((p->K_eL >> ub) & 1u) - w - bL;
    int neL = vL & 1, nbL = (vL < 0) ? 1 : 0;
    int vR = (int)((p->K_eR >> ub) & 1u) - w - bR;
    int neR = vR & 1, nbR = (vR < 0) ? 1 : 0;
    int vA = (int)((p->K_aL >> ub) & 1u) - w - bA;
    int naL = vA & 1, nbA = (vA < 0) ? 1 : 0;
    int naR = naL ^ ((b == 31) ? 1 : 0);

    int fL = (int)((p->e14L >> ub) & 1u), gL = (int)((p->e13L >> ub) & 1u);
    int fR = (int)((p->e14R >> ub) & 1u), gR = (int)((p->e13R >> ub) & 1u);
    int cL = (fL & gL) ^ ((1 - fL) & neL);
    int cR = (fR & gR) ^ ((1 - fR) & neR);

    int a10l = (int)((p->a10L >> ub) & 1u), a10r = (int)((p->a10R >> ub) & 1u);
    int a9l  = (int)((p->a9L  >> ub) & 1u), a9r  = (int)((p->a9R  >> ub) & 1u);
    int mL = (a10l & a9l) ^ (a10l & naL) ^ (a9l & naL);
    int mR = (a10r & a9r) ^ (a10r & naR) ^ (a9r & naR);

    int tb = (int)((p->tgt >> ub) & 1u);
    int diff = (cR - cL) - (mR - mL) + ceq;
    if ((diff & 1) != tb) return -1;
    int nceq = (diff - tb) >> 1;
    if (nceq < -2 || nceq > 1) return -1;
    *out_naL = naL;
    return (((nbL << 1) | nbR) << 3) | (nbA << 2) | (nceq + 2);
}

static inline int r39dfa_w16_dfa2048_m9_sample(const W16M9DFAParams *p, uint64_t *rng,
                                               uint32_t *out_w16) {
    uint32_t fwd[33][8][8];
    uint8_t s0_lut[32], m9_lut[32];
    memset(fwd, 0, sizeof(fwd));
    for (int i = 0; i < 32; i++) {
        s0_lut[i] = r39dfa_w16_s0_par_bit(i);
        m9_lut[i] = r39dfa_m9_a8_par_bit(i);
    }
    fwd[0][0][0] = (1u << 2u);
    for (int b = 0; b < 32; b++) {
        unsigned int ub = (unsigned int)b;
        int fixed = (int)((p->xw16_mask >> ub) & 1u);
        int fval  = (int)((p->w16_req_val >> ub) & 1u);
        int w_lo = fixed ? fval : 0;
        int w_hi = fixed ? fval : 1;
        uint8_t par = s0_lut[b];
        uint8_t pm9 = m9_lut[b];
        int any = 0;
        for (int s = 0; s < 8; s++) {
            for (int mp = 0; mp < 8; mp++) {
                uint32_t m = fwd[b][s][mp];
                while (m) {
                    int st = r39dfa_ctz32(m);
                    m &= m - 1u;
                    for (int w = w_lo; w <= w_hi; w++) {
                        int naL = 0;
                        int ns = r39dfa_w16_m9_step_state(p, b, st, w, &naL);
                        if (ns >= 0) {
                            int nsp = w ? (s ^ par) : s;
                            int nmp = naL ? (mp ^ pm9) : mp;
                            fwd[b + 1][nsp][nmp] |= (1u << (unsigned int)ns);
                            any = 1;
                        }
                    }
                }
            }
        }
        if (!any) return 0;
    }

    int rp = p->req_s0_p & 7;
    uint32_t end_m8[8];
    int tot_end = 0;
    for (int mp = 0; mp < 8; mp++) {
        end_m8[mp] = ((p->ok_m9_mask >> (unsigned int)mp) & 1u) ? fwd[32][rp][mp] : 0u;
        tot_end += r39dfa_popcnt32(end_m8[mp]);
    }
    if (tot_end <= 0) return 0;
    int pick_flat = (int)((uint32_t)(r39dfa_xs64(rng) >> 32u) % (uint32_t)tot_end);
    int cur_s = rp, cur_mp = 0, cur_st = -1;
    for (int mp = 0; mp < 8; mp++) {
        int c = r39dfa_popcnt32(end_m8[mp]);
        if (pick_flat < c) {
            cur_mp = mp;
            uint32_t mm = end_m8[mp];
            int idx = pick_flat;
            while (mm) {
                int st = r39dfa_ctz32(mm);
                mm &= mm - 1u;
                if (idx-- == 0) { cur_st = st; break; }
            }
            break;
        }
        pick_flat -= c;
    }
    if (cur_st < 0) return 0;

    uint32_t nw = 0u;
    for (int b = 31; b >= 0; b--) {
        unsigned int ub = (unsigned int)b;
        int fixed = (int)((p->xw16_mask >> ub) & 1u);
        int fval  = (int)((p->w16_req_val >> ub) & 1u);
        int w_lo = fixed ? fval : 0;
        int w_hi = fixed ? fval : 1;
        uint8_t par = s0_lut[b];
        uint8_t pm9 = m9_lut[b];
        uint32_t pick_s = 0u, pick_mp = 0u, pick_st = 0u, pick_w = 0u;
        uint32_t count = 0u;
        for (int w = w_lo; w <= w_hi; w++) {
            int ps = w ? (cur_s ^ par) : cur_s;
            for (int naL_want = 0; naL_want < 2; naL_want++) {
                int pmp = naL_want ? (cur_mp ^ pm9) : cur_mp;
                uint32_t m = fwd[b][ps][pmp];
                while (m) {
                    int st = r39dfa_ctz32(m);
                    m &= m - 1u;
                    int naL = 0;
                    if (r39dfa_w16_m9_step_state(p, b, st, w, &naL) == cur_st && naL == naL_want) {
                        count++;
                        /* Reservoir pick for uniform predecessor selection */
                        if (count == 1u || ((uint32_t)(r39dfa_xs64(rng) >> 32u) % count) == 0u) {
                            pick_s = (uint32_t)ps;
                            pick_mp = (uint32_t)pmp;
                            pick_st = (uint32_t)st;
                            pick_w = (uint32_t)w;
                        }
                    }
                }
            }
        }
        if (count == 0u) return 0;
        if (pick_w) nw |= (1u << ub);
        cur_s = (int)pick_s;
        cur_mp = (int)pick_mp;
        cur_st = (int)pick_st;
    }
    if (cur_s != 0 || cur_mp != 0 || cur_st != 2) return 0;
    *out_w16 = nw;
    return 1;
}

static inline int r39dfa_verify_m9_a8_parity(uint32_t na8L, uint32_t dA9, uint32_t dW16) {
    uint32_t dS0 = r39dfa_S0(na8L ^ R39DFA_H32) - r39dfa_S0(na8L);
    uint32_t tgt = (((dA9 - dS0) & 0x7fffffffu) - dW16) & 0x7fffffffu;
    for (int j = 0; j < 8; j++) {
        int s6  = (j & 1) ? -1 : 1;
        int s20 = (j & 2) ? -1 : 1;
        int s25 = (j & 4) ? -1 : 1;
        uint32_t ds1 = (uint32_t)(s6 * (1 << 6) + s20 * (1 << 20) + s25 * (1 << 25));
        if ((ds1 & 0x7fffffffu) == tgt) return 1;
    }
    return 0;
}

/* ============================================================================
 * 5. Evolved Track-A2 Controller Specification (g16_dp20_posthook_every_scar)
 * ============================================================================ */
typedef struct {
    const char *name;
    int el11_retries;
    int w16_m9_samples;
    int badc10_r13_retries;
    int e9_badc10_tries;
    int use_dp20_e9;
    int dp20_bc10_retries;
    int align_rem10_all;
    int e9_bc10_prefilt_smooth;
    double w16_beta_keep;
    double w16_beta_s1;
    double w17_beta_quiet;
    int w16_prob_waste;
    int w17_prob_waste;
    int w16_prob_scar;
    int w17_prob_scar;
    int w16_prob_smooth;
    int burst_smooth;
    int burst_scar;
} R39A2ChampionSpec;

static inline R39A2ChampionSpec r39dfa_a2_champion_spec(void) {
    R39A2ChampionSpec cfg;
    cfg.name = "g16_dp20_posthook_every_scar";
    cfg.el11_retries = 3;
    cfg.w16_m9_samples = 10;
    cfg.badc10_r13_retries = 2;
    cfg.e9_badc10_tries = 8;
    cfg.use_dp20_e9 = 2;
    cfg.dp20_bc10_retries = 4;
    cfg.align_rem10_all = 1;
    cfg.e9_bc10_prefilt_smooth = 1;
    cfg.w16_beta_keep = 1.2;
    cfg.w16_beta_s1 = 1.5;
    cfg.w17_beta_quiet = 1.6;
    cfg.w16_prob_waste = 30;
    cfg.w17_prob_waste = 14;
    cfg.w16_prob_scar = 34;
    cfg.w17_prob_scar = 14;
    cfg.w16_prob_smooth = 10;
    cfg.burst_smooth = 8;
    cfg.burst_scar = 6;
    return cfg;
}

#ifdef __cplusplus
}
#endif

#endif /* DP20_R12_R11_W16_M9_DFA_H */
