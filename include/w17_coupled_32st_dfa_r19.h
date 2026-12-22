/*
 * w17_coupled_32st_dfa_r19.h -- Standalone ISO C99 Header-Only
 * 32-State (uint32_t) & 256-State (uint32_t[8], 8/8 dW12 Cosets)
 * Coupled (T2_18 \cap Ch18 \cap xE17 \cap R19_MSB) W17 DFA for SHA-256 R=39.
 *
 * Enforces the exact R19-preserving bit-31 transition guard:
 *   nA17[31] == AL16[31]  <=>  nw17L[31] == (K_a[31] ^ AL16[31] ^ ca_31)
 *
 * Eliminates the 50% unguarded R19 MSB leak (32,768/65,536 -> 32,768/32,768 valid)
 * while keeping all 8/8 dW12 cosets alive via s1(w17L)[12, 14, 21].
 *
 * Portable ISO C99: zero x86/AVX intrinsics, zero UB, zero heap required for core API.
 * Compile check:
 *   gcc -std=c99 -O2 -march=x86-64 -Wall -Wextra -Wpedantic -Werror ...
 *
 * Attribution:
 *   Dariia Porechna (@dariolina, valid Yukon submission ef0e26f8-c821-488c-9326-8eaf0b223028),
 *   Lamb (@lamb356), Jeremy Benisek (CyberAxe, @Jbenisek), Devon Jonte (@devonjonte), @omergoldz.
 */
#ifndef W17_COUPLED_32ST_DFA_R19_H
#define W17_COUPLED_32ST_DFA_R19_H

#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define W17C_H32 0x80000000u
#define W17C_K16 0xe49b69c1u
#define W17C_K17 0xefbe4786u

static inline uint32_t w17c_rotr32(uint32_t x, unsigned int n) {
    return n ? ((x >> n) | (x << (32u - n))) : x;
}
static inline uint32_t w17c_S0(uint32_t x) {
    return w17c_rotr32(x, 2u) ^ w17c_rotr32(x, 13u) ^ w17c_rotr32(x, 22u);
}
static inline uint32_t w17c_S1(uint32_t x) {
    return w17c_rotr32(x, 6u) ^ w17c_rotr32(x, 11u) ^ w17c_rotr32(x, 25u);
}
static inline uint32_t w17c_s1(uint32_t x) {
    return w17c_rotr32(x, 17u) ^ w17c_rotr32(x, 19u) ^ (x >> 10u);
}
static inline uint32_t w17c_ch32(uint32_t x, uint32_t y, uint32_t z) {
    return (x & y) ^ ((~x) & z);
}
static inline uint32_t w17c_maj32(uint32_t x, uint32_t y, uint32_t z) {
    return (x & y) ^ (x & z) ^ (y & z);
}

static inline uint8_t w17c_s1_par_bit(int b) {
    uint32_t y = w17c_s1(1u << (unsigned int)b);
    return (uint8_t)(((y >> 12u) & 1u) | (((y >> 14u) & 1u) << 1u) | (((y >> 21u) & 1u) << 2u));
}

static inline int w17c_s1_coset(uint32_t w17) {
    uint32_t y = w17c_s1(w17);
    return (int)(((y >> 12u) & 1u) | (((y >> 14u) & 1u) << 1u) | (((y >> 21u) & 1u) << 2u));
}

/* Exact 0.42b Mode-C 0xC0 carry-lockstep filter:
 * Returns 1 iff bits [7:6] of A17 differ from K_a = A17 - W17L (unlocks all 8/8 cosets). */
static inline int w17c_0xc0_coset_unlocked(uint32_t a17, uint32_t w17L) {
    return ((((a17 - w17L) ^ a17) & 0x000000C0u) != 0u) ? 1 : 0;
}

static inline uint64_t w17c_xs64(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27u)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31u);
}

static inline int w17c_ctz32(uint32_t m) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctz(m);
#else
    int n = 0;
    while ((m & 1u) == 0u) { m >>= 1u; n++; }
    return n;
#endif
}

typedef struct {
    uint32_t K_a, K_eL, K_eR;
    uint32_t tgt_maj, tgt_ch;
    uint32_t a16L, a16R, a15L, a15R;
    uint32_t e16L, e16R, e15L, e15R;
    uint32_t e17L_orig, e17R_orig, xE17;
    uint32_t a17_orig, w17L_orig;
    uint32_t dA14, dE14, dS1_orig;
    int w17_b31;
    int b31_free;           /* 1: allow nw17L[31] in {0,1} (subject to R19 guard if enabled) */
    int enforce_signed_e17; /* 1: exact (eL,eR) on xE17 bits; 0: only eL^eR == xE17 */
    int enforce_r19_msb;    /* 1: enforce nw17L[31] == (K_a[31] ^ AL16[31] ^ ca_31) */
} W17CoupledParams;

static inline void w17c_build(W17CoupledParams *p,
                              uint32_t a14L, uint32_t a14R, uint32_t a15L, uint32_t a15R,
                              uint32_t a16L, uint32_t a16R, uint32_t a17,
                              uint32_t e15L, uint32_t e15R, uint32_t e16L, uint32_t e16R,
                              uint32_t e17L, uint32_t e17R, uint32_t w17L,
                              uint32_t dE14_val, int b31_free, int enforce_signed_e17,
                              int enforce_r19_msb) {
    memset(p, 0, sizeof(*p));
    p->K_a  = a17  - w17L;
    p->K_eL = e17L - w17L;
    p->K_eR = e17R - w17L;
    p->dA14 = a14R - a14L;
    p->dE14 = dE14_val;
    p->dS1_orig = w17c_S1(e17R) - w17c_S1(e17L);
    p->tgt_maj = p->dA14 + W17C_H32;
    p->tgt_ch  = 0u - p->dA14 - p->dE14 - p->dS1_orig;
    p->a16L = a16L; p->a16R = a16R; p->a15L = a15L; p->a15R = a15R;
    p->e16L = e16L; p->e16R = e16R; p->e15L = e15L; p->e15R = e15R;
    p->e17L_orig = e17L; p->e17R_orig = e17R;
    p->xE17 = e17L ^ e17R;
    p->a17_orig = a17; p->w17L_orig = w17L;
    p->w17_b31 = (int)((w17L >> 31u) & 1u);
    p->b31_free = b31_free;
    p->enforce_signed_e17 = enforce_signed_e17;
    p->enforce_r19_msb = enforce_r19_msb;
}

static inline int w17c_step(const W17CoupledParams *p, int b, int st, int w) {
    unsigned int ub = (unsigned int)b;
    int ca  = (st >> 4) & 1;
    int ceL = (st >> 3) & 1;
    int ceR = (st >> 2) & 1;
    int cm  = ((st >> 1) & 1) - 1;
    int cch = (st & 1) - 1;

    /* Exact R19-preserving bit-31 guard: nw17L[31] == (K_a[31] ^ AL16[31] ^ ca_31) */
    if (b == 31 && p->enforce_r19_msb) {
        int req_w = (int)(((p->K_a >> 31u) ^ (p->a16L >> 31u)) & 1u) ^ ca;
        if (w != req_w) return -1;
    }

    int sa = (int)((p->K_a >> ub) & 1u) + w + ca;
    int na = sa & 1, nca = sa >> 1;

    int seL = (int)((p->K_eL >> ub) & 1u) + w + ceL;
    int neL = seL & 1, nceL = seL >> 1;

    int seR = (int)((p->K_eR >> ub) & 1u) + w + ceR;
    int neR = seR & 1, nceR = seR >> 1;

    if ((p->xE17 >> ub) & 1u) {
        if (p->enforce_signed_e17) {
            if (neL != (int)((p->e17L_orig >> ub) & 1u)) return -1;
            if (neR != (int)((p->e17R_orig >> ub) & 1u)) return -1;
        } else {
            if ((neL ^ neR) != 1) return -1;
        }
    } else {
        if (neL != neR) return -1;
    }

    int a16l = (int)((p->a16L >> ub) & 1u), a16r = (int)((p->a16R >> ub) & 1u);
    int a15l = (int)((p->a15L >> ub) & 1u), a15r = (int)((p->a15R >> ub) & 1u);
    int mL = (na & a16l) ^ (na & a15l) ^ (a16l & a15l);
    int mR = (na & a16r) ^ (na & a15r) ^ (a16r & a15r);
    int tm = (int)((p->tgt_maj >> ub) & 1u);
    int dm = (mR - mL) + cm;
    if ((dm & 1) != tm) return -1;
    int ncm = (dm - tm) >> 1;
    if (ncm < -1 || ncm > 0) return -1;

    int e16l = (int)((p->e16L >> ub) & 1u), e16r = (int)((p->e16R >> ub) & 1u);
    int e15l = (int)((p->e15L >> ub) & 1u), e15r = (int)((p->e15R >> ub) & 1u);
    int cL = (neL & e16l) ^ ((1 - neL) & e15l);
    int cR = (neR & e16r) ^ ((1 - neR) & e15r);
    int tc = (int)((p->tgt_ch >> ub) & 1u);
    int dc = (cR - cL) + cch;
    if ((dc & 1) != tc) return -1;
    int ncch = (dc - tc) >> 1;
    if (ncch < -1 || ncch > 0) return -1;

    return (nca << 4) | (nceL << 3) | (nceR << 2) | ((ncm + 1) << 1) | (ncch + 1);
}

static inline uint64_t w17c_dfa256_count_and_fwd(const W17CoupledParams *p, int nbits,
                                                   uint32_t fwd_out[33][8], uint64_t coset_cnt[8],
                                                   uint64_t dp_out[33][8][32]) {
    uint64_t dp[8][32], ndp[8][32];
    uint32_t reach[8];
    uint8_t par_lut[32];
    memset(dp, 0, sizeof(dp));
    memset(reach, 0, sizeof(reach));
    for (int i = 0; i < 32; i++) par_lut[i] = w17c_s1_par_bit(i);
    /* Start state: ca=0, ceL=0, ceR=0, cm=0, cch=0 -> st=3 */
    reach[0] = 1u << 3u;
    dp[0][3] = 1ULL;
    if (fwd_out) memcpy(fwd_out[0], reach, sizeof(reach));
    if (dp_out) memcpy(dp_out[0], dp, sizeof(dp));
    for (int b = 0; b < nbits; b++) {
        memset(ndp, 0, sizeof(ndp));
        uint32_t nreach[8];
        memset(nreach, 0, sizeof(nreach));
        int w_lo = (b == 31 && !p->b31_free) ? p->w17_b31 : 0;
        int w_hi = (b == 31 && !p->b31_free) ? p->w17_b31 : 1;
        uint8_t par = par_lut[b];
        for (int s = 0; s < 8; s++) {
            uint32_t m = reach[s];
            while (m) {
                int st = w17c_ctz32(m);
                m &= m - 1u;
                uint64_t c = dp[s][st];
                for (int w = w_lo; w <= w_hi; w++) {
                    int ns = w17c_step(p, b, st, w);
                    if (ns >= 0) {
                        int np = w ? (s ^ par) : s;
                        ndp[np][ns] += c;
                        nreach[np] |= (1u << (unsigned int)ns);
                    }
                }
            }
        }
        memcpy(dp, ndp, sizeof(dp));
        memcpy(reach, nreach, sizeof(nreach));
        if (fwd_out) memcpy(fwd_out[b + 1], reach, sizeof(reach));
        if (dp_out) memcpy(dp_out[b + 1], dp, sizeof(dp));
    }
    uint64_t tot = 0ULL;
    for (int s = 0; s < 8; s++) {
        uint64_t cs = 0ULL;
        for (int st = 0; st < 32; st++) cs += dp[s][st];
        if (coset_cnt) coset_cnt[s] = cs;
        tot += cs;
    }
    return tot;
}

static inline uint64_t w17c_dfa256_enum_coset(const W17CoupledParams *p,
                                              uint32_t fwd[33][8],
                                              int coset, uint32_t *out_w, uint64_t max_out) {
    if (coset >= 0 && !fwd[32][coset]) return 0ULL;
    uint8_t par_lut[32];
    uint32_t bwd[33][8];
    for (int i = 0; i < 32; i++) par_lut[i] = w17c_s1_par_bit(i);
    memset(bwd, 0, sizeof(bwd));
    if (coset < 0) {
        for (int s = 0; s < 8; s++) bwd[32][s] = fwd[32][s];
    } else {
        bwd[32][coset] = fwd[32][coset];
    }
    for (int b = 31; b >= 0; b--) {
        int w_lo = (b == 31 && !p->b31_free) ? p->w17_b31 : 0;
        int w_hi = (b == 31 && !p->b31_free) ? p->w17_b31 : 1;
        uint8_t par = par_lut[b];
        for (int s = 0; s < 8; s++) {
            uint32_t m = fwd[b][s];
            while (m) {
                int st = w17c_ctz32(m);
                m &= m - 1u;
                for (int w = w_lo; w <= w_hi; w++) {
                    int ns = w17c_step(p, b, st, w);
                    if (ns >= 0) {
                        int np = w ? (s ^ par) : s;
                        if ((bwd[b + 1][np] >> (unsigned int)ns) & 1u) {
                            bwd[b][s] |= (1u << (unsigned int)st);
                            break;
                        }
                    }
                }
            }
        }
    }
    if (!((bwd[0][0] >> 3u) & 1u)) return 0ULL;
    typedef struct { uint8_t b, s, st, w_next; uint32_t acc; } Frame;
    Frame stk[40];
    int sp = 0;
    stk[sp].b = 0; stk[sp].s = 0; stk[sp].st = 3; stk[sp].w_next = 0; stk[sp].acc = 0u;
    sp++;
    uint64_t emitted = 0ULL;
    while (sp > 0 && emitted < max_out) {
        Frame *f = &stk[sp - 1];
        if (f->b == 32) {
            out_w[emitted++] = f->acc;
            sp--;
            continue;
        }
        int b = f->b;
        int w_hi = (b == 31 && !p->b31_free) ? p->w17_b31 : 1;
        if (f->w_next == 0 && b == 31 && !p->b31_free && p->w17_b31 == 1) f->w_next = 1;
        if (f->w_next > w_hi) { sp--; continue; }
        int w = f->w_next++;
        int ns = w17c_step(p, b, f->st, w);
        if (ns >= 0) {
            int np = w ? (f->s ^ par_lut[b]) : f->s;
            if ((bwd[b + 1][np] >> (unsigned int)ns) & 1u) {
                stk[sp].b = (uint8_t)(b + 1);
                stk[sp].s = (uint8_t)np;
                stk[sp].st = (uint8_t)ns;
                stk[sp].w_next = 0;
                stk[sp].acc = f->acc | ((uint32_t)w << (unsigned int)b);
                sp++;
            }
        }
    }
    return emitted;
}

static inline int w17c_sample_coset_uniform(const W17CoupledParams *p,
                                            uint64_t dp[33][8][32],
                                            int coset, uint64_t *rng, uint32_t *out_w) {
    uint64_t tot = 0ULL;
    uint8_t par_lut[32];
    for (int i = 0; i < 32; i++) par_lut[i] = w17c_s1_par_bit(i);
    for (int st = 0; st < 32; st++) tot += dp[32][coset][st];
    if (tot == 0ULL) return 0;

    uint64_t r = w17c_xs64(rng) % tot;
    int cur_st = -1;
    int cur_s = coset;
    uint64_t acc = 0ULL;
    for (int st = 0; st < 32; st++) {
        acc += dp[32][coset][st];
        if (r < acc) { cur_st = st; break; }
    }
    if (cur_st < 0) return 0;

    uint32_t nw = 0u;
    for (int b = 31; b >= 0; b--) {
        int w_lo = (b == 31 && !p->b31_free) ? p->w17_b31 : 0;
        int w_hi = (b == 31 && !p->b31_free) ? p->w17_b31 : 1;
        uint8_t par = par_lut[b];
        uint64_t wsum = 0ULL;
        for (int ps = 0; ps < 8; ps++) {
            for (int pst = 0; pst < 32; pst++) {
                uint64_t c = dp[b][ps][pst];
                if (!c) continue;
                for (int w = w_lo; w <= w_hi; w++) {
                    int np = w ? (ps ^ par) : ps;
                    if (np != cur_s) continue;
                    if (w17c_step(p, b, pst, w) == cur_st) wsum += c;
                }
            }
        }
        if (wsum == 0ULL) return 0;
        uint64_t rr = w17c_xs64(rng) % wsum;
        uint64_t a2 = 0ULL;
        int found = 0;
        for (int ps = 0; ps < 8 && !found; ps++) {
            for (int pst = 0; pst < 32 && !found; pst++) {
                uint64_t c = dp[b][ps][pst];
                if (!c) continue;
                for (int w = w_lo; w <= w_hi; w++) {
                    int np = w ? (ps ^ par) : ps;
                    if (np != cur_s) continue;
                    if (w17c_step(p, b, pst, w) == cur_st) {
                        a2 += c;
                        if (rr < a2) {
                            if (w) nw |= (1u << (unsigned int)b);
                            cur_s = ps;
                            cur_st = pst;
                            found = 1;
                            break;
                        }
                    }
                }
            }
        }
        if (!found) return 0;
    }
    if (cur_s != 0 || cur_st != 3) return 0;
    *out_w = nw;
    return 1;
}

static inline int w17c_check_fips_16_17_18(
    const W17CoupledParams *p,
    uint32_t al14, uint32_t ar14, uint32_t al15, uint32_t ar15, uint32_t al16, uint32_t ar16,
    uint32_t el14, uint32_t er14, uint32_t el15, uint32_t er15, uint32_t el16, uint32_t er16,
    uint32_t el13, uint32_t er13, uint32_t al13, uint32_t ar13, uint32_t al12, uint32_t ar12,
    uint32_t el12, uint32_t er12, uint32_t w16l, uint32_t w16r,
    uint32_t nw17L, int check_s16, int check_r19_msb
) {
    uint32_t dw = nw17L - p->w17L_orig;
    uint32_t nA17 = p->a17_orig + dw;
    uint32_t nEL17 = p->e17L_orig + dw;
    uint32_t nER17 = p->e17R_orig + dw;
    uint32_t nw17R = nw17L ^ W17C_H32;
    if (check_r19_msb && ((nA17 >> 31u) != (al16 >> 31u))) return 0;
    if (check_s16) {
        uint32_t t1_16L = el12 + w17c_S1(el15) + w17c_ch32(el15, el14, el13) + W17C_K16 + w16l;
        uint32_t t1_16R = er12 + w17c_S1(er15) + w17c_ch32(er15, er14, er13) + W17C_K16 + w16r;
        if ((al12 + t1_16L) != el16 || (ar12 + t1_16R) != er16) return 0;
    }
    uint32_t s17_t1L = el13 + w17c_S1(el16) + w17c_ch32(el16, el15, el14) + W17C_K17 + nw17L;
    uint32_t s17_t1R = er13 + w17c_S1(er16) + w17c_ch32(er16, er15, er14) + W17C_K17 + nw17R;
    if ((al13 + s17_t1L) != nEL17 || (ar13 + s17_t1R) != nER17) return 0;
    if ((nA17 - nEL17) != (p->a17_orig - p->e17L_orig)) return 0;
    if ((nA17 - nER17) != (p->a17_orig - p->e17R_orig)) return 0;
    uint32_t t1_18L = el14 + w17c_S1(nEL17) + w17c_ch32(nEL17, el16, el15);
    uint32_t t1_18R = er14 + w17c_S1(nER17) + w17c_ch32(nER17, er16, er15);
    uint32_t t2_18L = w17c_S0(nA17) + w17c_maj32(nA17, al16, al15);
    uint32_t t2_18R = w17c_S0(nA17) + w17c_maj32(nA17, ar16, ar15);
    uint32_t dE18 = (ar14 + t1_18R) - (al14 + t1_18L);
    uint32_t dA18 = (t1_18R + t2_18R) - (t1_18L + t2_18L);
    if (dE18 != 0u || dA18 != W17C_H32) return 0;
    if ((nEL17 ^ nER17) != p->xE17) return 0;
    return 1;
}

#ifdef __cplusplus
}
#endif

#endif /* W17_COUPLED_32ST_DFA_R19_H */
