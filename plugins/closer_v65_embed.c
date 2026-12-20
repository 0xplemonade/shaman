/* ============================================================================
 * s8_14_closer_v5_128_lut_carw12.c (H57 Ultimate Merged Closer)
 *   0. H64 S2<->S3-det causal prefix fusion (H48 det-only 16-state uint16_t + causal carries + b==0 odd dE11)
 *   0b. S46 v6.5: S1 floor cracked. Batched joint (W17L x E14L) trie DFS over a lazily-compiled exact S1 automaton
 *       (W17L enters S1 only through a borrow chain; ~100-300 distinct (layer,state) pairs per cap). Candidates are
 *       sorted by rev32(W17L), S1 leaves are collected per LNS mask and re-ordered, then S2..S6 run in the ORIGINAL
 *       order, so every counter after S1, every WIN line and every JSON file is bit-identical to v6 (verified).
 *       --s1-joint=0 restores the legacy path; --s1-block=N; --s1-verify=1 re-derives every leaf prelude (debug).
 *       NOTE: S1(nodes=..) now counts JOINT trie nodes (semantics changed); S1_JOINT_DIAG prints the new counters.
 *   1. H48 exact COUPLED_128 Moore quotient (2 x uint64_t) + 4.125 KB tropical max_rem_hw[33][128]
 *   2. Neon progressive ok_ds1_05 (USE_DS1_MASK=1, 2,119x S4 cut on 190324)
 *   3. H31/H43 8 KB OR-linear LUT_S4_BIT[256][4] + 128 B LUT_R12_NIB[64] + 16 B R13 prefilter
 *   4. H53 carried-W12 BITS9 unlock (--allow-carried-w12=0|1, exact ds0(W12)==-dW11 + M9, 0% FN/FP)
 *
 * Pure-C 6-Stage Zero-Rotation S8..14 Closer (0 SAT calls for t = 8..13!)
 * combining:
 *   - Cyberaxe's 6-Stage Zero-Rotation Backward/Forward S8..14 Closer:
 *       Stage 1 (dfs_el14): EL[14] (xE14 completely free!), exact V8 dA8==H + CONE6
 *       Stage 2 (dfs_w16l): W16L via exact D11==0 + dW31 + S0(A8L) + hw(xE12) cap
 *       Stage 3 (dfs_el11): Lamb Law B odd-dE11 gate (ctz(dE11)==0) + exact A7 = EL11 + K_A7
 *                           -> exact D10==0 + r13 carry mask (48-state backward Viterbi DP)
 *                           with Lamb's max_hw(xE11)-first stratified extraction & <min_he11 skip
 *       Stage 4 (dfs_el10): 50-op LUT_R12 uint64_t forward filter (0%-FN, dp4 gate!) + exact
 *                           A6 = EL10 + K_A6 + r13 + r12 + Step-9 m31 (128-state DP)
 *       Stage 5 (dfs_el9):  uint16_t LUT_R11 forward filter + n19==0 (r12) + r11
 *                           mask + 4 exact 0%-FN disjoint-block S1(E9) r10 filters
 *       Stage 6 (dfs_el8):  uint16_t LUT_R10 forward filter + n18==0 (r11, dp12!) +
 *                           modular W12L = C12L - EL8 zero-carry {12,14,21} +
 *                           r10 E7 mask + incremental b=21,23,25,27,29,31 BITS9
 *                           s0(W12L)==s1(W16L) tap pruning + S1(EL8)[6,20,25] check (M9!)
 *   - Full 39-round schedule lift (zero-carry T1 W11L + W8L lift -> dW[26]==0x80000000,
 *     dW[27..38]==0!) + independent unmodified FIPS-180-4 Steps 0..38 verification!
 *   - Built-in Lamb Section-4 4-bit E15 (xE17 & ~xE15) LNS + free-bit W17L gauge re-rolling
 *     (preserving all active S17* generators, P(R18..25), and A11L==A11R!) + batch mode.
 *
 * Credits:
 *   - Cyberaxe (@Jbenisek): 6-stage zero-rotation S8..14 closer architecture
 *   - Lamb: |S12| Superconductor law, Waves 36-41 Goldilocks DNA Laws A/B/C, max_hw Viterbi,
 *           4-bit E15 LNS collapse, zero-reopen goldmine triage
 *   - Dariia Porechna (@dariolina, valid Yukon ef0e26f8-c821-488c-9326-8eaf0b223028)
 *   - S45 (S2<->S3-det exact fusion), H64 (fused-S2 port), H57 (COUPLED_128 + LUT + carried-W12), H38 (W17L-independent z31),
 *     H55 (s3_r8_lut): the shoulders v6.5 stands on; S46 (Sonnet 5.5): the joint S1 automaton.
 *
 * Build (single-threaded):
 *   CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 chrt -i 0 nice -n 19 \
 *     gcc -O3 -Wall -Wextra -Werror s8_14_zero_rot_closer.c -o s8_14_zero_rot_closer
 * ============================================================================ */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
#include "closer_v65_embed.h"

#ifndef USE_DS1_MASK
#define USE_DS1_MASK 1
#endif
#ifndef USE_R13_PREFILTER
#define USE_R13_PREFILTER 0
#endif
#ifndef FUSE_S3DET
#define FUSE_S3DET 1
#endif
#ifndef FUSE_S3DET_MODE
/* 16 = exact H48 det-only 16-state uint16_t quotient (default); 48 = 48-state uint64_t */
#define FUSE_S3DET_MODE 16
#endif
#ifndef FUSE_ODD_B0
/* 1 = prune even dE11 at b==0 when require_odd_de11=1 (0 FN exact!) */
#define FUSE_ODD_B0 1
#endif

static const uint32_t K39[39] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu
};

static const uint32_t T1_SET[8] = {
    0x3ffe7cbfu, 0x3ffe7cc1u, 0x40017cbfu, 0x40017cc1u,
    0xbffe7cbfu, 0xbffe7cc1u, 0xc0017cbfu, 0xc0017cc1u
};

static inline uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
static inline uint32_t S0(uint32_t x) { return rotr32(x, 2) ^ rotr32(x, 13) ^ rotr32(x, 22); }
static inline uint32_t S1(uint32_t x) { return rotr32(x, 6) ^ rotr32(x, 11) ^ rotr32(x, 25); }
static inline uint32_t s0(uint32_t x) { return rotr32(x, 7) ^ rotr32(x, 18) ^ (x >> 3); }
static inline uint32_t s1(uint32_t x) { return rotr32(x, 17) ^ rotr32(x, 19) ^ (x >> 10); }
static inline uint32_t ch32(uint32_t e, uint32_t f, uint32_t g) { return (e & f) ^ (~e & g); }
static inline uint32_t maj32(uint32_t a, uint32_t b, uint32_t c) { return (a & b) ^ (a & c) ^ (b & c); }

static inline int is_t1(uint32_t d) {
    for (int i = 0; i < 8; i++) if (d == T1_SET[i]) return 1;
    return 0;
}

static inline uint32_t xorshift32(uint32_t *st) {
    uint32_t x = *st;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return *st = x;
}

static const uint32_t H32 = 0x80000000u;
static const uint32_t Z0  = 0x06020000u;
static const uint32_t BITS9_MASK = 0x14044aa8u;
static const uint32_t CONE6_MASK =
    (1u << 6) | (1u << 9) | (1u << 18) | (1u << 20) | (1u << 25) | (1u << 29);

static uint32_t S0_INV_COL[32];
static uint8_t  LUT_R12[64][16];
static uint8_t  LUT_R11[64][4];
static uint8_t  LUT_R10[64][4];
static uint16_t LUT_S5_FWD[256][4][16];
static uint64_t LUT_S4_BIT[256][4];   /* Exact 8 KB OR-linear Stage-4 transition table (down from 128 KB!) */
static uint16_t LUT_R12_NIB[64];      /* 128 B: 4x 4-bit nmr12 masks indexed by (e11l,e11r,e10l,e10r,de9b,r12b) */
#if USE_R13_PREFILTER
static uint32_t R13_NM0_B0, R13_NM0_B1, R13_NM1_B0, R13_NM1_B1; /* 16 B bit-packed R13 prefilter */
#endif

static const uint32_t B9_TAP_MASK =
    (1u << 0)  | (1u << 1)  | (1u << 3)  | (1u << 4)  | (1u << 6)  |
    (1u << 8)  | (1u << 10) | (1u << 16) | (1u << 17) | (1u << 18) |
    (1u << 23) | (1u << 25) | (1u << 27) | (1u << 29) | (1u << 31);

static const uint64_t B9_M0[6] = {
    0x5555555555555555ULL, 0x3333333333333333ULL, 0x0f0f0f0f0f0f0f0fULL,
    0x00ff00ff00ff00ffULL, 0x0000ffff0000ffffULL, 0x00000000ffffffffULL
};

static inline uint64_t b9_upd(uint64_t m, int k, int w, int t_eq) {
    uint64_t s = (uint64_t)(1 << k);
    uint64_t ok = (w ^ t_eq) ? ((m >> s) & B9_M0[k]) : (m & B9_M0[k]);
    return w ? (ok << s) : ok;
}
static inline uint64_t b9_close(uint64_t m, int k, int w, int t_eq) {
    uint64_t s = (uint64_t)(1 << k);
    return (w ^ t_eq) ? ((m >> s) & B9_M0[k]) : (m & B9_M0[k]);
}
static inline uint64_t b9_step(uint64_t m, int b, int w, const int T[9]) {
    switch (b) {
        case 0:  return w ? (m << 4) : m;
        case 1:  return w ? (m << 2) : m;
        case 3:  return w ? (m << 8) : m;
        case 4:  return w ? (m << 1) : m;
        case 6:  return b9_upd(m, 0, w, T[0]);
        case 8:  return w ? (m << 16) : m;
        case 10: return b9_upd(m, 0, w, T[1]);
        case 16: return w ? (m << 32) : m;
        case 17: return b9_close(m, 2, w, T[5]);
        case 18: return b9_upd(m, 1, w, T[3]);
        case 23: return b9_close(m, 4, w, T[7]);
        case 25: return b9_close(m, 0, w, T[2]);
        case 27: return b9_close(m, 5, w, T[8]);
        case 29: return b9_close(m, 1, w, T[4]);
        case 31: return b9_close(m, 3, w, T[6]);
        default: return m;
    }
}
static inline uint64_t b9_rev_open(uint64_t m, int k, int w) {
    uint64_t s = (uint64_t)(1 << k);
    return w ? ((m >> s) & B9_M0[k]) : (m & B9_M0[k]);
}
static inline uint64_t b9_rev_upd(uint64_t m, int k, int w, int t_eq) {
    uint64_t s = (uint64_t)(1 << k);
    uint64_t ok = w ? ((m >> s) & B9_M0[k]) : (m & B9_M0[k]);
    return (w ^ t_eq) ? (ok << s) : ok;
}
static inline uint64_t b9_rev_close(uint64_t m, int k, int w, int t_eq) {
    uint64_t s = (uint64_t)(1 << k);
    return (w ^ t_eq) ? (m << s) : m;
}
static inline uint64_t b9_rev_step(uint64_t m, int b, int w, const int T[9]) {
    switch (b) {
        case 0:  return b9_rev_open(m, 2, w);
        case 1:  return b9_rev_open(m, 1, w);
        case 3:  return b9_rev_open(m, 3, w);
        case 4:  return b9_rev_open(m, 0, w);
        case 6:  return b9_rev_upd(m, 0, w, T[0]);
        case 8:  return b9_rev_open(m, 4, w);
        case 10: return b9_rev_upd(m, 0, w, T[1]);
        case 16: return b9_rev_open(m, 5, w);
        case 17: return b9_rev_close(m, 2, w, T[5]);
        case 18: return b9_rev_upd(m, 1, w, T[3]);
        case 23: return b9_rev_close(m, 4, w, T[7]);
        case 25: return b9_rev_close(m, 0, w, T[2]);
        case 27: return b9_rev_close(m, 5, w, T[8]);
        case 29: return b9_rev_close(m, 1, w, T[4]);
        case 31: return b9_rev_close(m, 3, w, T[6]);
        default: return m;
    }
}

static void init_tables(void) {
    uint64_t mat[32];
    for (int i = 0; i < 32; i++) mat[i] = 0;
    for (int j = 0; j < 32; j++) {
        uint32_t y = s0(1u << j);
        for (int i = 0; i < 32; i++) if ((y >> i) & 1u) mat[i] |= (1ull << j);
        mat[j] |= (1ull << (32 + j));
    }
    for (int col = 0; col < 32; col++) {
        int piv = -1;
        for (int r = col; r < 32; r++) if ((mat[r] >> col) & 1ull) { piv = r; break; }
        if (piv < 0) { fprintf(stderr, "FATAL: s0 singular\n"); exit(2); }
        uint64_t tmp = mat[col]; mat[col] = mat[piv]; mat[piv] = tmp;
        for (int r = 0; r < 32; r++) if (r != col && ((mat[r] >> col) & 1ull)) mat[r] ^= mat[col];
    }
    for (int j = 0; j < 32; j++) {
        uint32_t col_vec = 0;
        for (int i = 0; i < 32; i++) if ((mat[i] >> (32 + j)) & 1ull) col_vec |= (1u << i);
        S0_INV_COL[j] = col_vec;
    }
    uint32_t testv[3] = {0x12345678u, 0xdeadbeefu, 0xa5a5a5a5u};
    for (int t = 0; t < 3; t++) {
        uint32_t y = testv[t], x = 0;
        for (int j = 0; j < 32; j++) if ((y >> j) & 1u) x ^= S0_INV_COL[j];
        if (s0(x) != y) { fprintf(stderr, "FATAL: s0_inv selftest failed\n"); exit(2); }
    }
    for (int cfg = 0; cfg < 64; cfg++) {
        int e11l = (cfg >> 5) & 1, e11r = (cfg >> 4) & 1;
        int e10l = (cfg >> 3) & 1, e10r = (cfg >> 2) & 1;
        int de9b = (cfg >> 1) & 1, r12b = cfg & 1;
        for (int mr12 = 0; mr12 < 16; mr12++) {
            int nm = 0;
            for (int s = 0; s < 4; s++) {
                if (!((mr12 >> s) & 1)) continue;
                int ce9 = s >> 1, cr12 = (s & 1) - 1;
                for (int e9l = 0; e9l < 2; e9l++) {
                    int se9 = e9l + de9b + ce9;
                    int e9r = se9 & 1, nce9 = se9 >> 1;
                    int s12 = ((e11r ? e10r : e9r) - (e11l ? e10l : e9l)) - r12b + cr12;
                    if (!(s12 & 1)) {
                        int ncr12 = s12 >> 1;
                        if (ncr12 >= -1 && ncr12 <= 0) nm |= (1 << ((nce9 << 1) | (ncr12 + 1)));
                    }
                }
            }
            LUT_R12[cfg][mr12] = (uint8_t)nm;
        }
    }
    for (int cfg = 0; cfg < 64; cfg++) {
        int is31 = (cfg >> 5) & 1;
        int e10l = (cfg >> 4) & 1, e10r = (cfg >> 3) & 1;
        int e9l  = (cfg >> 2) & 1, e9r  = (cfg >> 1) & 1;
        int r11b = cfg & 1;
        for (int mr11 = 0; mr11 < 4; mr11++) {
            int nm = 0;
            for (int ci = 0; ci < 2; ci++) {
                if (!((mr11 >> ci) & 1)) continue;
                int c = ci - 1;
                for (int e8l = 0; e8l < 2; e8l++) {
                    int e8r = e8l ^ is31;
                    int s11 = ((e10r ? e9r : e8r) - (e10l ? e9l : e8l)) - r11b + c;
                    if (!(s11 & 1)) {
                        int nc = s11 >> 1;
                        if (nc >= -1 && nc <= 0) nm |= (1 << (nc + 1));
                    }
                }
            }
            LUT_R11[cfg][mr11] = (uint8_t)nm;
        }
    }
    for (int cfg = 0; cfg < 64; cfg++) {
        int e9l  = (cfg >> 4) & 1, e9r  = (cfg >> 3) & 1;
        int e8l  = (cfg >> 2) & 1, e8r  = (cfg >> 1) & 1;
        int r10b = cfg & 1;
        for (int mr10 = 0; mr10 < 4; mr10++) {
            int nm = 0;
            for (int ci = 0; ci < 2; ci++) {
                if (!((mr10 >> ci) & 1)) continue;
                int c = ci - 1;
                for (int e7 = 0; e7 < 2; e7++) {
                    int s10 = ((e9r ? e8r : e7) - (e9l ? e8l : e7)) - r10b + c;
                    if (!(s10 & 1)) {
                        int nc = s10 >> 1;
                        if (nc >= -1 && nc <= 0) nm |= (1 << (nc + 1));
                    }
                }
            }
            LUT_R10[cfg][mr10] = (uint8_t)nm;
        }
    }
    /* Fast nibble LUT for Stage-5 reach5 forward check (cfg = is31|de9b|e11l|e11r|e10l|e10r|r12b|r11b) */
    for (int cfg = 0; cfg < 256; cfg++) {
        int is31 = (cfg >> 7) & 1, de9b = (cfg >> 6) & 1;
        int e11l = (cfg >> 5) & 1, e11r = (cfg >> 4) & 1;
        int e10l = (cfg >> 3) & 1, e10r = (cfg >> 2) & 1;
        int r12b = (cfg >> 1) & 1, r11b = cfg & 1;
        for (int nib = 0; nib < 4; nib++) {
            int ce9 = nib >> 1, cr12 = (nib & 1) - 1;
            uint16_t single[4] = {0, 0, 0, 0};
            for (int mr11 = 1; mr11 < 4; mr11++) {
                uint16_t out = 0;
                for (int e9l = 0; e9l < 2; e9l++) {
                    int se9 = e9l + de9b + ce9;
                    int e9r = se9 & 1, nce9 = se9 >> 1;
                    int s12 = ((e11r ? e10r : e9r) - (e11l ? e10l : e9l)) - r12b + cr12;
                    if (s12 & 1) continue;
                    int ncr12 = s12 >> 1;
                    if (ncr12 < -1 || ncr12 > 0) continue;
                    int nmr11 = LUT_R11[(is31 << 5) | (e10l << 4) | (e10r << 3) | (e9l << 2) | (e9r << 1) | r11b][mr11];
                    if (nmr11) out |= (uint16_t)(1u << ((nce9 << 3) | ((ncr12 + 1) << 2) | nmr11));
                }
                single[mr11] = out;
            }
            for (int v = 0; v < 16; v++) {
                uint16_t out = 0;
                for (int mr11 = 1; mr11 < 4; mr11++) if ((v >> mr11) & 1) out |= single[mr11];
                LUT_S5_FWD[cfg][nib][v] = out;
            }
        }
    }
    /* 128 B R12 nibble table (OR-linear basis for s=0..3) */
    for (int rcfg = 0; rcfg < 64; rcfg++) {
        uint16_t packed = 0;
        for (int s = 0; s < 4; s++) {
            packed |= (uint16_t)((uint32_t)LUT_R12[rcfg][1 << s] << (s * 4));
        }
        LUT_R12_NIB[rcfg] = packed;
    }
    #if USE_R13_PREFILTER
    /* 16 B bit-packed R13 transition tables */
    R13_NM0_B0 = R13_NM0_B1 = R13_NM1_B0 = R13_NM1_B1 = 0u;
    for (int p5 = 0; p5 < 32; p5++) {
        int e12l = (p5 >> 4) & 1, e12r = (p5 >> 3) & 1;
        int e11l = (p5 >> 2) & 1, e11r = (p5 >> 1) & 1;
        int r13b = p5 & 1;
        uint32_t nm0 = 0, nm1 = 0;
        for (int ci = 0; ci < 2; ci++) {
            int cr = ci - 1;
            uint32_t nm = 0;
            for (int e10l = 0; e10l < 2; e10l++) {
                int ch13l = e12l ? e11l : e10l;
                for (int e10r = 0; e10r < 2; e10r++) {
                    int s = ((e12r ? e11r : e10r) - ch13l) - r13b + cr;
                    if (!(s & 1)) {
                        int nc = s >> 1;
                        if (nc == -1) nm |= 1u;
                        else if (nc == 0) nm |= 2u;
                    }
                }
            }
            if (ci == 0) nm0 = nm; else nm1 = nm;
        }
        if (nm0 & 1u) R13_NM0_B0 |= (1u << p5);
        if (nm0 & 2u) R13_NM0_B1 |= (1u << p5);
        if (nm1 & 1u) R13_NM1_B0 |= (1u << p5);
        if (nm1 & 2u) R13_NM1_B1 |= (1u << p5);
    }
    #endif
    /* Exact 8 KB OR-linear LUT_S4_BIT[256][4] (down from 128 KB LUT_S4_STEP!) */
    for (int cfg = 0; cfg < 256; cfg++) {
        int e12l   = (cfg >> 7) & 1, e12r   = (cfg >> 6) & 1;
        int e11l   = (cfg >> 5) & 1, e11r   = (cfg >> 4) & 1;
        int de10b  = (cfg >> 3) & 1, r13b   = (cfg >> 2) & 1;
        int r12b   = (cfg >> 1) & 1, de9_lo = cfg & 1;
        int e11_cfg = (e11l << 5) | (e11r << 4);
        for (int hi = 0; hi < 4; hi++) {
            int ce10 = hi >> 1, cr13 = (hi & 1) - 1;
            uint32_t halves[2] = {0u, 0u};
            for (int e10l = 0; e10l < 2; e10l++) {
                int se10 = e10l + de10b + ce10;
                int e10r = se10 & 1, nce10 = se10 >> 1;
                int dch13 = (e12r ? e11r : e10r) - (e12l ? e11l : e10l);
                int s13 = dch13 - r13b + cr13;
                if (s13 & 1) continue;
                int ncr13 = s13 >> 1;
                if (ncr13 < -1 || ncr13 > 0) continue;
                int rcfg = e11_cfg | (e10l << 3) | (e10r << 2) | (de9_lo << 1) | r12b;
                uint32_t tbl = (uint32_t)LUT_R12[rcfg][1]
                             | ((uint32_t)LUT_R12[rcfg][2] << 8)
                             | ((uint32_t)LUT_R12[rcfg][4] << 16)
                             | ((uint32_t)LUT_R12[rcfg][8] << 24);
                if (tbl) {
                    uint32_t dst_hi = (uint32_t)((nce10 << 1) | (ncr13 + 1));
                    halves[e10l] = tbl | (dst_hi << 4);
                }
            }
            LUT_S4_BIT[cfg][hi] = ((uint64_t)halves[1] << 32) | (uint64_t)halves[0];
        }
    }
    /* Exhaustive 16,384-pair self-test: LUT_S4_BIT MUST match reference bit-for-bit! */
    for (int cfg = 0; cfg < 256; cfg++) {
        int e12l   = (cfg >> 7) & 1, e12r   = (cfg >> 6) & 1;
        int e11l   = (cfg >> 5) & 1, e11r   = (cfg >> 4) & 1;
        int de10b  = (cfg >> 3) & 1, r13b   = (cfg >> 2) & 1;
        int r12b   = (cfg >> 1) & 1, de9_lo = cfg & 1;
        int e11_cfg = (e11l << 5) | (e11r << 4);
        for (int st = 0; st < 64; st++) {
            int ce10 = st >> 5, cr13 = ((st >> 4) & 1) - 1, mr12 = st & 15;
            uint64_t ref = 0;
            if (mr12) {
                for (int e10l = 0; e10l < 2; e10l++) {
                    int se10 = e10l + de10b + ce10;
                    int e10r = se10 & 1, nce10 = se10 >> 1;
                    int dch13 = (e12r ? e11r : e10r) - (e12l ? e11l : e10l);
                    int s13 = dch13 - r13b + cr13;
                    if (s13 & 1) continue;
                    int ncr13 = s13 >> 1;
                    if (ncr13 < -1 || ncr13 > 0) continue;
                    int nmr12 = LUT_R12[e11_cfg | (e10l << 3) | (e10r << 2) | (de9_lo << 1) | r12b][mr12];
                    if (nmr12) ref |= 1ull << ((nce10 << 5) | ((ncr13 + 1) << 4) | nmr12);
                }
            }
            uint64_t got = 0;
            if (mr12) {
                uint64_t e = LUT_S4_BIT[cfg][st >> 4];
                uint32_t m4 = (uint32_t)mr12;
                uint32_t expand = ((m4 * 0x00204081u) & 0x01010101u) * 0xfu;
                uint32_t h0 = (uint32_t)e;
                if (h0) {
                    uint32_t x = h0 & expand; x |= x >> 16; x |= x >> 8;
                    uint32_t nm = x & 0xfu;
                    if (nm) got |= 1ull << ((h0 & 0x30u) | nm);
                }
                uint32_t h1 = (uint32_t)(e >> 32);
                if (h1) {
                    uint32_t x = h1 & expand; x |= x >> 16; x |= x >> 8;
                    uint32_t nm = x & 0xfu;
                    if (nm) got |= 1ull << ((h1 & 0x30u) | nm);
                }
            }
            if (got != ref) {
                fprintf(stderr, "FATAL: LUT_S4_BIT mismatch cfg=%d st=%d got=%016llx ref=%016llx\n",
                        cfg, st, (unsigned long long)got, (unsigned long long)ref);
                exit(2);
            }
        }
    }
}

/* Branchless OR-linear evaluation of 4x4-bit basis nibbles against 4-bit mask mr12 */
static const uint16_t M4_EXPAND16[16] = {
    0x0000u,0x000fu,0x00f0u,0x00ffu,0x0f00u,0x0f0fu,0x0ff0u,0x0fffu,
    0xf000u,0xf00fu,0xf0f0u,0xf0ffu,0xff00u,0xff0fu,0xfff0u,0xffffu
};
static inline uint32_t s4_or_eval(uint32_t tbl, uint32_t mr12) {
    uint32_t x = tbl & M4_EXPAND16[mr12];
    x |= x >> 8;
    x |= x >> 4;
    return x & 0xfu;
}
/* Exact 8 KB L1D-resident OR-linear Stage-4 transition step */
static inline uint64_t s4_fwd_step(int cfg, uint64_t cur) {
    const uint64_t *row = LUT_S4_BIT[cfg];
    uint64_t nxt = 0;
    for (int hi = 0; hi < 4; hi++) {
        uint32_t lane = (uint32_t)((cur >> (hi * 16)) & 0xfffeu);
        if (!lane) continue;
        uint64_t entry = row[hi];
        if (!entry) continue;
        uint32_t h0 = (uint32_t)entry;
        uint32_t h1 = (uint32_t)(entry >> 32);
        uint32_t d0 = h0 & 0x30u, d1 = h1 & 0x30u;
        while (lane) {
            uint32_t m4 = (uint32_t)__builtin_ctz(lane);
            lane &= lane - 1u;
            uint32_t expand = ((m4 * 0x00204081u) & 0x01010101u) * 0xfu;
            if (h0) {
                uint32_t x = h0 & expand; x |= x >> 16; x |= x >> 8;
                uint32_t nm = x & 0xfu;
                if (nm) nxt |= 1ull << (d0 | nm);
            }
            if (h1) {
                uint32_t x = h1 & expand; x |= x >> 16; x |= x >> 8;
                uint32_t nm = x & 0xfu;
                if (nm) nxt |= 1ull << (d1 | nm);
            }
        }
    }
    return nxt;
}

static inline uint32_t s0_inv(uint32_t y) {
    uint32_t x = 0;
    while (y) { int j = __builtin_ctz(y); x ^= S0_INV_COL[j]; y &= y - 1u; }
    return x;
}

static int decode_cone6(uint32_t z31) {
    for (int m = 0; m < 64; m++) {
        int32_t v = 0;
        v += (m &  1) ? -(1 << 9)  : +(1 << 9);
        v += (m &  2) ? -(1 << 18) : +(1 << 18);
        v += (m &  4) ? -(1 << 29) : +(1 << 29);
        v += (m &  8) ? -(1 << 6)  : +(1 << 6);
        v += (m & 16) ? -(1 << 20) : +(1 << 20);
        v += (m & 32) ? -(1 << 25) : +(1 << 25);
        if (((uint32_t)v & 0x7fffffffu) == z31) return m;
    }
    return -1;
}

static int min_hw_delta(uint32_t d) {
    int dp0 = 0, dp1 = 100;
    for (int b = 0; b < 32; b++) {
        int db = (int)((d >> b) & 1u);
        int ndp0 = 100, ndp1 = 100;
        for (int c = 0; c < 2; c++) {
            int cur = c ? dp1 : dp0;
            if (cur >= 100) continue;
            for (int xb = 0; xb < 2; xb++) {
                int s = xb + db + c;
                int nc = s >> 1, nw = cur + (xb ^ (s & 1));
                if (nc == 0) { if (nw < ndp0) ndp0 = nw; }
                else         { if (nw < ndp1) ndp1 = nw; }
            }
        }
        dp0 = ndp0; dp1 = ndp1;
    }
    return (dp0 < dp1) ? dp0 : dp1;
}

typedef struct {
    /* Stage-A cap inputs */
    uint32_t AL14, AR14, AL15, AR15, AL16, AR16, A17;
    uint32_t EL15, ER15, EL16, ER16, EL17, ER17, W17L, W17R;
    uint32_t dA14, dE14, dE15, dW16, dW12;
    uint32_t A13L, A13R, A12L, A12R, A11L, A11R;
    uint32_t w16_fix_val, w12_zc_val;

    /* Stage 1 constants */
    uint32_t c10L, c10R, K_E13L, K_E13R, K_A9L, K_A9R, K_U12L, K_U12R, K_V8L, K_V8R, K_V8L_adj;

    /* Stage 1 -> Stage 2 state */
    uint32_t EL14, ER14, A10L, A10R, E13L, E13R, A9L, A9R, U12L, U12R, V8L, V8R;
    uint32_t dA10, dS0_A10, dS1_E14, RHS_D11;
    int s0_a8_req, s1_e8_req;

    /* Stage 2 -> Stage 3 state */
    uint32_t W16L, W16R, E12L, E12R, A8L, A8R;
    uint32_t dE11, dW11, s1_w16L;
    uint32_t K_A7, RHS_D10, K_dE10, dE9_lo31, base9_full, RHS_r13_full0;
    int      top_a9_s0;
    int8_t   max_rem_hw[33][128]; /* Exact backward max-plus tropical bound: 4,224 B = 4.125 KB */
    int8_t   min_rem_hw[33][128]; /* Exact backward min-plus bound: 4,224 B = 4.125 KB */
    uint64_t s3_ds1_b6_kill, s3_ds1_hi_kill, s3_de10_assert_fail;
    uint64_t s3_dfs_nodes, s3_trop_prunes, s3_bit_reach_calls;

    /* Stage 3 -> Stage 4 state */
    uint32_t EL11, ER11, A7, K_A6, dE10, RHS_r12;
    int      a7_31_xor_top;
    uint8_t  reach4[33][128];

    /* Stage 4 -> Stage 5 state */
    uint32_t EL10, ER10, A6, dE9, RHS_r11, T10;
    int      c31_req;
    uint8_t  reach5[33][16];

    /* Stage 5 -> Stage 6 state */
    uint32_t EL9, ER9, RHS_r10, C12L, KC12;
    int      B9_T[9];
    uint8_t  reach6[33][16];
    uint64_t fwd3[33][24];
    uint64_t rev3[33][24];

    /* Config / limits */
    int max_he12;
    int min_he11;
    int require_odd_de11;
    int allow_carried_w12;
    int max_wins;
    uint64_t lim_s1_leaves;
    uint64_t lim_s2_leaves;
    uint64_t lim_el11_per_w16;
    uint64_t lim_el10_per_el11;
    uint64_t lim_el9_per_el10;
    uint64_t lim_dp12_per_parent;
    uint64_t lim_el8_per_el9;
    double   max_secs;
    struct timespec t_start;
    int      timed_out;

    /* Per-stage & Lamb dp4/dp12/M9 counters */
    uint64_t s1_nodes, s1_leaves;
    uint64_t s2_nodes, s2_leaves;
    uint64_t s3_calls, s3_even_skip, s3_unsat, s3_skipped_lt_min, s3_ge20_w16, s3_leaves;
    uint64_t s4_calls, s4_fast_fail, s4_reach_fail, s4_dp4_pass, s4_leaves;
    uint64_t s5_calls, s5_reach_fail, s5_m3_fail, s5_m4_fail, s5_m4_pass, s5_blk_prunes, s5_r10_pass, s5_leaves;
    uint64_t s6_calls, s6_reach_fail, s6_dp12_pass, s6_dp12_parents, s6_dp12_parents_uniq, s6_m9_hits, s6_bits9_hits, s6_nodes, s6_leaves;
    int      wins, wins_full39;
    int      wins_cf, wins_car, full39_cf, full39_car;
    uint64_t s6_b9_cf, s6_b9_car, s6_m9_cf, s6_m9_car;
    uint64_t s5_ns, s6_ns;
    uint64_t s3_r13_kill;
    uint64_t s2_fuse_pruned, s2_odd_pruned;
    uint32_t f_rhs_d10, f_ka7c, f_neg_ds0;
    uint32_t f_k_de10;
    int      max_hw_e11_seen, max_hw_e11_odd_seen;
    int      lns_idx, reroll_idx;
    uint64_t uniq_w17, uniq_ge20, w17_phase1_done, w17_phase2_done;
    uint64_t w17_space_p, w17_space_f;

    uint64_t cur_el11, cur_el10, cur_el9, cur_dp12_parent, cur_el8;
    uint64_t dp12_ht[16384];
    uint8_t  dp12_ht_used[16384];
    uint64_t ge20_ht_a[131072];
    uint32_t ge20_ht_b[131072];
    uint8_t  ge20_ht_used[131072];
    uint32_t w17_ht[131072];
    uint8_t  w17_ht_used[131072];
    const char *out_dir;
    const char *tag;
    closer_v65_cancel_fn ext_cancel;
    const void *ext_cancel_cookie;
    int ext_cancelled;
    int silent;
    CloserV65Win first_win;
} CloserCtx;

static inline uint64_t smix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline void record_uniq_ge20(CloserCtx *C, uint32_t w17l, uint32_t el14, uint32_t w16l) {
    uint64_t ka = ((uint64_t)w17l << 32) | (uint64_t)el14;
    uint32_t kb = w16l;
    uint32_t mask = 131072u - 1u;
    uint32_t idx = (uint32_t)(smix64(ka ^ smix64((uint64_t)kb)) & mask);
    for (uint32_t p = 0; p < 1024u; p++) {
        uint32_t s = (idx + p) & mask;
        if (!C->ge20_ht_used[s]) {
            C->ge20_ht_used[s] = 1;
            C->ge20_ht_a[s] = ka;
            C->ge20_ht_b[s] = kb;
            C->uniq_ge20++;
            return;
        }
        if (C->ge20_ht_a[s] == ka && C->ge20_ht_b[s] == kb) return;
    }
}

static inline void record_uniq_w17(CloserCtx *C, uint32_t w17l) {
    uint32_t mask = 131072u - 1u;
    uint32_t idx = (uint32_t)(smix64((uint64_t)w17l) & mask);
    for (uint32_t p = 0; p < 1024u; p++) {
        uint32_t s = (idx + p) & mask;
        if (!C->w17_ht_used[s]) {
            C->w17_ht_used[s] = 1;
            C->w17_ht[s] = w17l;
            C->uniq_w17++;
            return;
        }
        if (C->w17_ht[s] == w17l) return;
    }
}

static inline double elapsed_sec(const struct timespec *t0) {
    struct timespec t1;
    clock_gettime(CLOCK_MONOTONIC, &t1);
    return (double)(t1.tv_sec - t0->tv_sec) + 1e-9 * (double)(t1.tv_nsec - t0->tv_nsec);
}

static inline int check_stop(CloserCtx *C) {
    if (C->wins >= C->max_wins) return 1;
    if (C->timed_out) return 1;
    if (((C->s1_nodes + C->s2_nodes + C->s4_calls + C->s5_calls + C->s6_nodes) & 0xfffu) == 0u) {
        if (C->ext_cancel && C->ext_cancel(C->ext_cancel_cookie)) {
            C->ext_cancelled = 1;
            C->timed_out = 1;
            return 1;
        }
        if (C->max_secs > 0.0 && elapsed_sec(&C->t_start) >= C->max_secs) {
            C->timed_out = 1;
            return 1;
        }
    }
    return 0;
}

/* ============================================================================
 * Extract E7 (preferring zero-carry T1 W11L!) + W8L lift for FULL 39R schedule
 * (dW[26] == 0x80000000 && dW[27..38] == 0) + independent FIPS-180-4 replay!
 * ============================================================================ */
static int verify_and_emit_core(CloserCtx *C, uint32_t EL8) {
    uint32_t ER8 = EL8 ^ H32;
    uint32_t W12L = C->C12L - EL8;
    uint32_t W12R = W12L + C->dW12;

    uint32_t C_W11 = C->EL11 - C->A7 - S1(C->EL10) - ch32(C->EL10, C->EL9, EL8) - K39[11];
    uint32_t w11_zc_val = (~C->s1_w16L) & BITS9_MASK;

    /* 1a. Try 4-state DP for zero-carry W11L = C_W11 - E7 (W11L ^ W11R == 0x14044aa8) */
    uint8_t rE7_zc[33][4];
    memset(rE7_zc, 0, sizeof(rE7_zc));
    for (int st = 0; st < 4; st++) rE7_zc[32][st] = 1;
    for (int b = 31; b >= 0; b--) {
        int e9l = (int)((C->EL9 >> b) & 1u), e9r = (int)((C->ER9 >> b) & 1u);
        int e8l = (int)((EL8 >> b) & 1u),    e8r = (int)((ER8 >> b) & 1u);
        int rhs = (int)((C->RHS_r10 >> b) & 1u);
        int cw  = (int)((C_W11 >> b) & 1u);
        int is9 = (int)((BITS9_MASK >> b) & 1u);
        int zcv = (int)((w11_zc_val >> b) & 1u);
        for (int ci = 0; ci < 2; ci++) {
            int c10 = ci - 1;
            for (int cb = 0; cb < 2; cb++) {
                int ok = 0;
                for (int e7 = 0; e7 < 2 && !ok; e7++) {
                    int sw = cw + (1 - e7) + cb;
                    if (is9 && (sw & 1) != zcv) continue;
                    int ncb = sw >> 1;
                    int s = ((e9r ? e8r : e7) - (e9l ? e8l : e7)) - rhs + c10;
                    if ((s & 1) == 0) {
                        int nc10 = s >> 1;
                        if (nc10 >= -1 && nc10 <= 0 && rE7_zc[b + 1][((nc10 + 1) << 1) | ncb]) ok = 1;
                    }
                }
                rE7_zc[b][(ci << 1) | cb] = (uint8_t)ok;
            }
        }
    }

    uint32_t E7 = 0;
    int got_e7 = 0, got_t1 = 0;
    uint32_t rng = 0x9e3779b9u ^ EL8 ^ C->EL9 ^ C->EL11;
    if (!rng) rng = 1u;

    if (rE7_zc[0][3]) { /* c10=0 (ci=1), cb=1 */
        uint32_t best_e7 = 0;
        for (int trial = 0; trial < 4096; trial++) {
            uint32_t e7_cur = 0;
            int c10 = 0, cb = 1, ok = 1;
            uint32_t pref = (trial == 0) ? 0u : xorshift32(&rng);
            for (int b = 0; b < 32; b++) {
                int e9l = (int)((C->EL9 >> b) & 1u), e9r = (int)((C->ER9 >> b) & 1u);
                int e8l = (int)((EL8 >> b) & 1u),    e8r = (int)((ER8 >> b) & 1u);
                int rhs = (int)((C->RHS_r10 >> b) & 1u);
                int cw  = (int)((C_W11 >> b) & 1u);
                int is9 = (int)((BITS9_MASK >> b) & 1u);
                int zcv = (int)((w11_zc_val >> b) & 1u);
                int p0 = (int)((pref >> b) & 1u);
                int picked = -1;
                for (int k = 0; k < 2; k++) {
                    int e7 = p0 ^ k;
                    int sw = cw + (1 - e7) + cb;
                    if (is9 && (sw & 1) != zcv) continue;
                    int ncb = sw >> 1;
                    int s = ((e9r ? e8r : e7) - (e9l ? e8l : e7)) - rhs + c10;
                    if ((s & 1) == 0) {
                        int nc10 = s >> 1;
                        if (nc10 >= -1 && nc10 <= 0 && rE7_zc[b + 1][((nc10 + 1) << 1) | ncb]) {
                            picked = e7; c10 = nc10; cb = ncb; break;
                        }
                    }
                }
                if (picked < 0) { ok = 0; break; }
                e7_cur |= ((uint32_t)picked << b);
            }
            if (!ok) continue;
            if (!got_e7) { best_e7 = e7_cur; got_e7 = 1; }
            uint32_t w11l_t = C_W11 - e7_cur;
            uint32_t ds0_11 = s0(w11l_t + C->dW11) - s0(w11l_t);
            if (is_t1(ds0_11)) { best_e7 = e7_cur; got_t1 = 1; break; }
        }
        E7 = best_e7;
    }

    if (!got_e7) {
        /* Fallback: general 2-state E7 extractor (still 100% valid for Steps 0..25!) */
        uint8_t rE7[33][2];
        memset(rE7, 0, sizeof(rE7));
        rE7[32][0] = 1; rE7[32][1] = 1;
        for (int b = 31; b >= 0; b--) {
            int e9l = (int)((C->EL9 >> b) & 1u), e9r = (int)((C->ER9 >> b) & 1u);
            int e8l = (int)((EL8 >> b) & 1u),    e8r = (int)((ER8 >> b) & 1u);
            int rhs = (int)((C->RHS_r10 >> b) & 1u);
            for (int ci = 0; ci < 2; ci++) {
                int c = ci - 1, ok = 0;
                for (int e7 = 0; e7 < 2; e7++) {
                    int s = ((e9r ? e8r : e7) - (e9l ? e8l : e7)) - rhs + c;
                    if ((s & 1) == 0) {
                        int nc = s >> 1;
                        if (nc >= -1 && nc <= 0 && rE7[b + 1][nc + 1]) { ok = 1; break; }
                    }
                }
                rE7[b][ci] = (uint8_t)ok;
            }
        }
        if (!rE7[0][1]) return 0;
        int c10 = 0;
        for (int b = 0; b < 32; b++) {
            int e9l = (int)((C->EL9 >> b) & 1u), e9r = (int)((C->ER9 >> b) & 1u);
            int e8l = (int)((EL8 >> b) & 1u),    e8r = (int)((ER8 >> b) & 1u);
            int rhs = (int)((C->RHS_r10 >> b) & 1u);
            int picked = -1;
            for (int e7 = 0; e7 < 2; e7++) {
                int s = ((e9r ? e8r : e7) - (e9l ? e8l : e7)) - rhs + c10;
                if ((s & 1) == 0) {
                    int nc = s >> 1;
                    if (nc >= -1 && nc <= 0 && rE7[b + 1][nc + 1]) { picked = e7; c10 = nc; break; }
                }
            }
            if (picked < 0) return 0;
            E7 |= ((uint32_t)picked << b);
        }
    }

    /* 2. Reconstruct W15, W14, W13, W11 */
    uint32_t W15  = C->EL15 - C->A11L - C->EL11 - S1(C->EL14) - ch32(C->EL14, C->E13L, C->E12L) - K39[15];
    uint32_t W14  = C->EL14 - C->A10L - C->EL10 - S1(C->E13L) - ch32(C->E13L, C->E12L, C->EL11) - K39[14];
    uint32_t W13  = C->E13L - C->A9L  - C->EL9  - S1(C->E12L) - ch32(C->E12L, C->EL11, C->EL10) - K39[13];
    uint32_t W11L = C_W11 - E7;
    uint32_t W11R = W11L + C->dW11;

    /* 3. Reconstruct W10L */
    uint32_t C10L = C->EL10 - C->A6 - S1(C->EL9) - ch32(C->EL9, EL8, E7) - K39[10];
    uint32_t want_e6_31 = (((E7 >> 31) & 1u) ^ (uint32_t)C->c31_req);
    uint32_t want_s0_13 = ((C->W16L >> 13) & 1u) ^ 1u;
    uint32_t want_s0_24 = ((C->W16L >> 24) & 1u) ^ 1u;
    uint32_t want_s0_28 = ((C->W16L >> 28) & 1u) ^ 1u;
    uint32_t W10L = 0;
    int w10_ok = 0;
    for (uint32_t trial = 0; trial < 32 && !w10_ok; trial++) {
        uint32_t cand = ((trial & 1u) << 31) | ((trial >> 1) << 21);
        uint32_t s0c = s0(cand);
        if (((s0c >> 13) & 1u) != want_s0_13) cand ^= (1u << 16);
        if (((s0c >> 24) & 1u) != want_s0_24) cand ^= (1u << 10);
        if (((s0c >> 28) & 1u) != want_s0_28) cand ^= (1u << 3);
        if ((((C10L - cand) >> 31) & 1u) == want_e6_31) { W10L = cand; w10_ok = 1; }
    }
    if (!w10_ok) return 0;
    uint32_t W10R = W10L ^ H32;
    uint32_t E6 = C10L - W10L;

    /* 4. Reconstruct W9L */
    uint32_t W9L = C->W16L ^ (1u << 20) ^ (1u << 11) ^ (1u << 30);
    uint32_t W9R = W9L ^ 0x11002000u;
    uint32_t A5 = C->EL9 - C->A9L + S0(C->A8L) + maj32(C->A8L, C->A7, C->A6);
    uint32_t E5 = C->EL9 - A5 - S1(EL8) - ch32(EL8, E7, E6) - K39[9] - W9L;

    /* 5. Precompute W16..W22 (independent of W8L!) and lift W8L for dW[26]==H && dW[27..38]==0! */
    uint32_t mL[16], mR[16];
    mL[1] = 0; mL[3] = 0; mL[4] = 0; mL[5] = 0; mL[6] = 0; mL[7] = 0;
    mL[0] = C->W16L - s1(W14) - W9L;
    mL[2] = s0_inv(C->W17L - s1(W15) - W10L);
    mL[9] = W9L; mL[10] = W10L; mL[11] = W11L; mL[12] = W12L;
    mL[13] = W13; mL[14] = W14; mL[15] = W15;

    uint32_t w18 = s1(C->W16L) + W11L + s0(mL[3]) + mL[2];
    uint32_t w19 = s1(C->W17L) + W12L + s0(mL[4]) + mL[3];
    uint32_t w20 = s1(w18)     + W13  + s0(mL[5]) + mL[4];
    uint32_t w22 = s1(w20)     + W15  + s0(mL[7]) + mL[6];
    uint32_t base24 = s1(w22) + C->W17L + s0(W9L);
    uint32_t ds0_11 = s0(W11R) - s0(W11L);
    uint32_t need_ds1_24 = 0u - ds0_11;
    uint32_t base26 = w19 + s0(W11L) + W10L;

    uint32_t W8L = C->W17L; /* fallback already guarantees dW[23] == 0 */
    int full39_lifted = 0;
    if (got_t1) {
        for (int trial = 0; trial < 131072; trial++) {
            uint32_t cand = xorshift32(&rng);
            uint32_t s0c = s0(cand);
            if (((s0c >> 13) & 1u) != want_s0_13) cand ^= (1u << 16);
            if (((s0c >> 24) & 1u) != want_s0_24) cand ^= (1u << 10);
            if (((s0c >> 28) & 1u) != want_s0_28) cand ^= (1u << 3);
            uint32_t w24L = base24 + cand;
            if ((s1(w24L + Z0) - s1(w24L)) != need_ds1_24) continue;
            uint32_t w26L = s1(w24L) + base26;
            if (((s1(w26L ^ H32) - s1(w26L)) + C->dW12) == 0u) {
                W8L = cand;
                full39_lifted = 1;
                break;
            }
        }
    }
    uint32_t W8R = W8L ^ H32;
    uint32_t A4 = EL8 - C->A8L + S0(C->A7) + maj32(C->A7, C->A6, A5);
    uint32_t E4 = EL8 - A4 - S1(E7) - ch32(E7, E6, E5) - K39[8] - W8L;

    mL[8] = W8L;
    for (int i = 0; i < 8; i++) mR[i] = mL[i];
    mR[8] = W8R; mR[9] = W9R; mR[10] = W10R; mR[11] = W11R;
    mR[12] = W12R; mR[13] = W13; mR[14] = W14; mR[15] = W15;

    /* 6. Step backwards t = 7 down to 0 to get exact semi-free-start cv */
    uint32_t A_back[12], E_back[12];
    A_back[7 + 4] = C->A7; A_back[6 + 4] = C->A6; A_back[5 + 4] = A5; A_back[4 + 4] = A4;
    E_back[7 + 4] = E7;    E_back[6 + 4] = E6;    E_back[5 + 4] = E5; E_back[4 + 4] = E4;
    for (int t = 7; t >= 0; t--) {
        uint32_t a1 = A_back[t - 1 + 4], a2 = A_back[t - 2 + 4], a3 = A_back[t - 3 + 4];
        uint32_t e1 = E_back[t - 1 + 4], e2 = E_back[t - 2 + 4], e3 = E_back[t - 3 + 4];
        uint32_t t2 = S0(a1) + maj32(a1, a2, a3);
        uint32_t t1 = A_back[t + 4] - t2;
        A_back[t - 4 + 4] = E_back[t + 4] - t1;
        E_back[t - 4 + 4] = t1 - S1(e1) - ch32(e1, e2, e3) - K39[t] - mL[t];
    }
    uint32_t cv[8] = {
        A_back[3], A_back[2], A_back[1], A_back[0],
        E_back[3], E_back[2], E_back[1], E_back[0]
    };

    /* 7. INDEPENDENT UNMODIFIED FIPS-180-4 FORWARD REPLAY Steps 0..38! */
    uint32_t wL[39], wR[39];
    for (int i = 0; i < 16; i++) { wL[i] = mL[i]; wR[i] = mR[i]; }
    for (int t = 16; t < 39; t++) {
        wL[t] = s1(wL[t - 2]) + wL[t - 7] + s0(wL[t - 15]) + wL[t - 16];
        wR[t] = s1(wR[t - 2]) + wR[t - 7] + s0(wR[t - 15]) + wR[t - 16];
    }
    uint32_t aL = cv[0], bL = cv[1], cL = cv[2], dL = cv[3], eL = cv[4], fL = cv[5], gL = cv[6], hL = cv[7];
    uint32_t aR = cv[0], bR = cv[1], cR = cv[2], dR = cv[3], eR = cv[4], fR = cv[5], gR = cv[6], hR = cv[7];
    uint32_t AL_out[39], EL_out[39], AR_out[39], ER_out[39];
    for (int t = 0; t < 39; t++) {
        uint32_t t1L = hL + S1(eL) + ch32(eL, fL, gL) + K39[t] + wL[t];
        uint32_t t2L = S0(aL) + maj32(aL, bL, cL);
        hL = gL; gL = fL; fL = eL; eL = dL + t1L;
        dL = cL; cL = bL; bL = aL; aL = t1L + t2L;
        AL_out[t] = aL; EL_out[t] = eL;

        uint32_t t1R = hR + S1(eR) + ch32(eR, fR, gR) + K39[t] + wR[t];
        uint32_t t2R = S0(aR) + maj32(aR, bR, cR);
        hR = gR; gR = fR; fR = eR; eR = dR + t1R;
        dR = cR; cR = bR; bR = aR; aR = t1R + t2R;
        AR_out[t] = aR; ER_out[t] = eR;
    }

    for (int t = 0; t < 8; t++) {
        if (AL_out[t] != AR_out[t] || EL_out[t] != ER_out[t]) {
            fprintf(stderr, "FIPS FAIL pre_0_7 at t=%d\n", t); return 0;
        }
    }
    if (AL_out[17] != AR_out[17] || (AR_out[18] - AL_out[18]) != H32 || EL_out[18] != ER_out[18]) {
        fprintf(stderr, "FIPS FAIL step18\n"); return 0;
    }
    int quiet[8] = {18, 19, 20, 21, 22, 23, 25, 27};
    for (int i = 0; i < 8; i++) {
        if (wR[quiet[i]] != wL[quiet[i]]) {
            fprintf(stderr, "FIPS FAIL quiet W[%d]\n", quiet[i]); return 0;
        }
    }
    if ((wR[24] - wL[24]) != Z0) { fprintf(stderr, "FIPS FAIL dW24\n"); return 0; }
    if ((s0(wR[16]) - s0(wL[16])) != (uint32_t)(0u - Z0)) { fprintf(stderr, "FIPS FAIL ds0_w16\n"); return 0; }
    if ((s0(wR[17]) - s0(wL[17])) != (uint32_t)(0u - (wR[16] - wL[16]))) { fprintf(stderr, "FIPS FAIL ds0_w17\n"); return 0; }

    int full39_ok = ((wR[26] - wL[26]) == H32);
    for (int t = 27; t < 39 && full39_ok; t++) if (wR[t] != wL[t]) full39_ok = 0;
    if (full39_lifted && !full39_ok) {
        fprintf(stderr, "INTERNAL WARN: full39_lifted but check failed!\n");
    }

    uint32_t xW12 = W12L ^ W12R;
    int is_car_w12 = (xW12 != 0x00205000u);
    C->wins++;
    if (full39_ok) C->wins_full39++;
    if (is_car_w12) { C->wins_car++; if (full39_ok) C->full39_car++; }
    else { C->wins_cf++; if (full39_ok) C->full39_cf++; }
    int hw_e11 = __builtin_popcount(C->EL11 ^ C->ER11);
    int hw_e12 = __builtin_popcount(C->E12L ^ C->E12R);
    int hw_e9  = __builtin_popcount(C->EL9 ^ C->ER9);
    uint32_t S12 = (C->EL11 ^ C->ER11) | (C->EL11 & (C->EL10 ^ C->ER10)) | (~C->EL11 & (C->EL9 ^ C->ER9));
    int pop_S12 = __builtin_popcount(S12);
    if (!C->first_win.valid) {
        C->first_win.valid = 1;
        C->first_win.full39_ok = full39_ok;
        C->first_win.carried_w12 = is_car_w12;
        C->first_win.hw_xE11 = hw_e11;
        C->first_win.ctz_dE11 = C->dE11 ? __builtin_ctz(C->dE11) : 32;
        C->first_win.pop_S12 = pop_S12;
        C->first_win.hw_xE12 = hw_e12;
        C->first_win.hw_xE9 = hw_e9;
        C->first_win.lns_idx = C->lns_idx;
        C->first_win.reroll_idx = C->reroll_idx;
        for (int i = 0; i < 8; i++) C->first_win.cv[i] = cv[i];
        for (int i = 0; i < 16; i++) { C->first_win.mL[i] = mL[i]; C->first_win.mR[i] = mR[i]; }
        C->first_win.xE17 = C->EL17 ^ C->ER17;
        C->first_win.xW12 = xW12;
        C->first_win.dW11 = wR[11] - wL[11];
        C->first_win.dW12 = wR[12] - wL[12];
        C->first_win.dW24 = wR[24] - wL[24];
        C->first_win.dW26 = wR[26] - wL[26];
    }
    if (!C->silent) {
        printf("WIN #%d | FIPS_0_25=1 FULL39_SCHED=%d (dW26=%08x) | hwE11=%d ctz11=%d |S12|=%d hwE12=%d hwE9=%d | lns=%d rr=%d | EL14=%08x W16L=%08x EL11=%08x EL10=%08x EL9=%08x EL8=%08x W12L=%08x | t=%.4fs\n",
               C->wins, full39_ok, wR[26] - wL[26], hw_e11, C->dE11 ? __builtin_ctz(C->dE11) : 32,
               pop_S12, hw_e12, hw_e9, C->lns_idx, C->reroll_idx,
               C->EL14, C->W16L, C->EL11, C->EL10, C->EL9, EL8, W12L, elapsed_sec(&C->t_start));
        fflush(stdout);
    }

    if (C->out_dir && C->out_dir[0]) {
        char path[512];
        snprintf(path, sizeof(path), "%s/core_%s_win%03d.json", C->out_dir, C->tag ? C->tag : "run", C->wins);
        FILE *fp = fopen(path, "w");
        if (fp) {
            fprintf(fp, "{\n");
            fprintf(fp, "  \"verified_fips_180_4_steps_0_25\": true,\n");
            fprintf(fp, "  \"full_39r_dw26_H_dw27_38_zero\": %s,\n", full39_ok ? "true" : "false");
            fprintf(fp, "  \"tag\": \"%s\",\n", C->tag ? C->tag : "run");
            fprintf(fp, "  \"win_index\": %d, \"lns_idx\": %d, \"reroll_idx\": %d,\n", C->wins, C->lns_idx, C->reroll_idx);
            fprintf(fp, "  \"hw_xE11\": %d, \"ctz_dE11\": %d, \"pop_S12\": %d, \"hw_xE12\": %d, \"hw_xE9\": %d,\n",
                    hw_e11, C->dE11 ? __builtin_ctz(C->dE11) : 32, pop_S12, hw_e12, hw_e9);
            fprintf(fp, "  \"cv\": [%u,%u,%u,%u,%u,%u,%u,%u],\n",
                    cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7]);
            fprintf(fp, "  \"mL\": [");
            for (int i = 0; i < 16; i++) fprintf(fp, "%u%s", mL[i], i < 15 ? "," : "");
            fprintf(fp, "],\n  \"mR\": [");
            for (int i = 0; i < 16; i++) fprintf(fp, "%u%s", mR[i], i < 15 ? "," : "");
            fprintf(fp, "],\n");
            fprintf(fp, "  \"xE17\": \"0x%08x\", \"xW12\": \"0x%08x\", \"carried_w12\": %s, \"dW11\": \"0x%08x\", \"dW12\": \"0x%08x\", \"dW24\": \"0x%08x\", \"dW26\": \"0x%08x\"\n",
                    C->EL17 ^ C->ER17, xW12, is_car_w12 ? "true" : "false", wR[11] - wL[11], wR[12] - wL[12], wR[24] - wL[24], wR[26] - wL[26]);
            fprintf(fp, "}\n");
            fclose(fp);
        }
    }
    return 1;
}

/* ============================================================================
 * STAGE 6 (dfs_el8)
 * ============================================================================ */
static void dfs_el8(CloserCtx *C, int b, uint32_t e8l_acc, uint32_t w12l_acc,
                    int c_r11, int c_w12, int m_r10) {
    if (check_stop(C) || C->cur_el8 >= C->lim_el8_per_el9) return;
    C->s6_nodes++;
    if (b == 32) {
        C->s6_leaves++;
        C->cur_el8++;
        verify_and_emit_core(C, e8l_acc);
        return;
    }
    int e10l = (int)((C->EL10 >> b) & 1u), e10r = (int)((C->ER10 >> b) & 1u);
    int e9l  = (int)((C->EL9  >> b) & 1u), e9r  = (int)((C->ER9  >> b) & 1u);
    int r11  = (int)((C->RHS_r11 >> b) & 1u);
    int r10  = (int)((C->RHS_r10 >> b) & 1u);
    int c12b = (int)((C->C12L >> b) & 1u);
    int allow_car = C->allow_carried_w12;
    int is_zc = !allow_car && (b == 12 || b == 14 || b == 21);
    int zc_v  = (int)((C->w12_zc_val >> b) & 1u);

    for (int e8l = 0; e8l < 2; e8l++) {
        int e8r = e8l ^ (b == 31 ? 1 : 0);
        int sw = c12b + (1 - e8l) + c_w12;
        int w12b = sw & 1, nc_w12 = sw >> 1;
        if (is_zc && w12b != zc_v) continue;

        int s11 = ((e10r ? e9r : e8r) - (e10l ? e9l : e8l)) - r11 + c_r11;
        if (s11 & 1) continue;
        int nc_r11 = s11 >> 1;
        if (nc_r11 < -1 || nc_r11 > 0) continue;

        int nm_r10 = LUT_R10[(e9l << 4) | (e9r << 3) | (e8l << 2) | (e8r << 1) | r10][m_r10];
        if (!nm_r10) continue;
        if (!C->reach6[b + 1][((nc_r11 + 1) << 3) | (nc_w12 << 2) | nm_r10]) continue;

        uint32_t nw12 = w12l_acc | ((uint32_t)w12b << b);
        uint32_t ne8  = e8l_acc  | ((uint32_t)e8l  << b);

        if (!allow_car) {
            if (b == 6) {
                /* 0-FN reduced BITS9 (j3^j7^j18 eliminates w12[10,25], z14 fixed!): w12[4]^w12[6] */
                if ((int)(((nw12 >> 4) ^ (nw12 >> 6)) & 1u) != C->B9_T[0]) continue;
            } else if (b == 10) {
                /* 0-FN reduced BITS9 (j3 with z21 fixed!): w12[6]^w12[10] */
                if ((int)(((nw12 >> 6) ^ (nw12 >> 10)) & 1u) != C->B9_T[1]) continue;
            } else if (b == 17) {
                /* 0-FN reduced BITS9 (j14 with z21 fixed!): w12[0]^w12[17] */
                if ((int)((nw12 ^ (nw12 >> 17)) & 1u) != C->B9_T[5]) continue;
            } else if (b == 18) {
                /* 0-FN incremental M9: S1(E8)[6]^S1(E8)[25] eliminates e8[31] */
                if ((((ne8 >> 4) ^ (ne8 >> 12) ^ (ne8 >> 17) ^ (ne8 >> 18)) & 1u) !=
                    (uint32_t)((C->s1_e8_req & 1) ^ ((C->s1_e8_req >> 2) & 1))) continue;
                /* 0-FN reduced BITS9 (j11^j26 eliminates w12[29], z12/z14 fixed!): w12[1]^w12[18] */
                if ((int)(((nw12 >> 1) ^ (nw12 >> 18)) & 1u) != C->B9_T[3]) continue;
            } else if (b == 23) {
                if ((int)(((nw12 >> 8) ^ (nw12 >> 23)) & 1u) != C->B9_T[7]) continue;
            } else if (b == 25) {
                if ((int)(((nw12 >> 10) ^ (nw12 >> 25)) & 1u) != C->B9_T[2]) continue;
            } else if (b == 26) {
                /* 0-FN incremental M9: S1(E8)[6]^S1(E8)[20] eliminates e8[31] */
                if ((((ne8 >> 12) ^ (ne8 >> 13) ^ (ne8 >> 17) ^ (ne8 >> 26)) & 1u) !=
                    (uint32_t)((C->s1_e8_req & 1) ^ ((C->s1_e8_req >> 1) & 1))) continue;
            } else if (b == 27) {
                if ((int)(((nw12 >> 16) ^ (nw12 >> 27)) & 1u) != C->B9_T[8]) continue;
            } else if (b == 29) {
                if ((int)(((nw12 >> 18) ^ (nw12 >> 29)) & 1u) != C->B9_T[4]) continue;
            } else if (b == 31) {
                if ((int)(((nw12 >> 3) ^ (nw12 >> 31)) & 1u) != C->B9_T[6]) continue;
                C->s6_bits9_hits++;
                C->s6_b9_cf++;
                if ((((ne8 >> 12) ^ (ne8 >> 17) ^ (ne8 >> 31)) & 1u) != (uint32_t)(C->s1_e8_req & 1)) continue;
                if ((((ne8 >> 26) ^ (ne8 >> 31) ^ (ne8 >> 13)) & 1u) != (uint32_t)((C->s1_e8_req >> 1) & 1)) continue;
                if ((((ne8 >> 31) ^ (ne8 >> 4)  ^ (ne8 >> 18)) & 1u) != (uint32_t)((C->s1_e8_req >> 2) & 1)) continue;
                C->s6_m9_hits++;
                C->s6_m9_cf++;
            }
        } else {
            /* H53 carried-W12 unlock mode: exact M9 + exact algebraic ds0(W12) == -dW11 (0% FN, 0% FP!) */
            if (b == 18) {
                if ((((ne8 >> 4) ^ (ne8 >> 12) ^ (ne8 >> 17) ^ (ne8 >> 18)) & 1u) !=
                    (uint32_t)((C->s1_e8_req & 1) ^ ((C->s1_e8_req >> 2) & 1))) continue;
            } else if (b == 26) {
                if ((((ne8 >> 12) ^ (ne8 >> 13) ^ (ne8 >> 17) ^ (ne8 >> 26)) & 1u) !=
                    (uint32_t)((C->s1_e8_req & 1) ^ ((C->s1_e8_req >> 1) & 1))) continue;
            } else if (b == 31) {
                uint32_t w12r = nw12 + C->dW12;
                if ((s0(w12r) - s0(nw12)) != (uint32_t)(0u - C->dW11)) continue;
                int is_car = ((nw12 ^ w12r) != 0x00205000u);
                C->s6_bits9_hits++;
                if (is_car) C->s6_b9_car++; else C->s6_b9_cf++;
                if ((((ne8 >> 12) ^ (ne8 >> 17) ^ (ne8 >> 31)) & 1u) != (uint32_t)(C->s1_e8_req & 1)) continue;
                if ((((ne8 >> 26) ^ (ne8 >> 31) ^ (ne8 >> 13)) & 1u) != (uint32_t)((C->s1_e8_req >> 1) & 1)) continue;
                if ((((ne8 >> 31) ^ (ne8 >> 4)  ^ (ne8 >> 18)) & 1u) != (uint32_t)((C->s1_e8_req >> 2) & 1)) continue;
                C->s6_m9_hits++;
                if (is_car) C->s6_m9_car++; else C->s6_m9_cf++;
            }
        }

        dfs_el8(C, b + 1, ne8, nw12, nc_r11, nc_w12, nm_r10);
        if (check_stop(C) || C->cur_el8 >= C->lim_el8_per_el9) return;
    }
}

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void run_stage6_inner(CloserCtx *C, uint32_t el9, uint32_t er9) {
    C->s6_calls++;
    C->EL9 = el9; C->ER9 = er9;
    C->RHS_r10 = C->dE10 - (S1(er9) - S1(el9)) - H32;
    C->C12L = C->E12L - C->A8L - S1(C->EL11) - ch32(C->EL11, C->EL10, el9) - K39[12];

    uint16_t cur = (uint16_t)(1u << ((1 << 3) | (1 << 2) | (1 << 1)));
    for (int b = 0; b < 32 && cur; b++) {
        int e10l = (int)((C->EL10 >> b) & 1u), e10r = (int)((C->ER10 >> b) & 1u);
        int e9l  = (int)((el9 >> b) & 1u),     e9r  = (int)((er9 >> b) & 1u);
        int r11  = (int)((C->RHS_r11 >> b) & 1u);
        int r10  = (int)((C->RHS_r10 >> b) & 1u);
        int c12b = (int)((C->C12L >> b) & 1u);
        int is_zc = !C->allow_carried_w12 && (b == 12 || b == 14 || b == 21);
        int zc_v  = (int)((C->w12_zc_val >> b) & 1u);
        uint16_t nxt = 0, m = cur;
        while (m) {
            int st = __builtin_ctz((unsigned)m);
            m &= (uint16_t)(m - 1u);
            int cr11 = (st >> 3) - 1, cw12 = (st >> 2) & 1, mr10 = st & 3;
            for (int e8l = 0; e8l < 2; e8l++) {
                int e8r = e8l ^ (b == 31 ? 1 : 0);
                int sw = c12b + (1 - e8l) + cw12;
                if (is_zc && (sw & 1) != zc_v) continue;
                int ncw12 = sw >> 1;
                int s11 = ((e10r ? e9r : e8r) - (e10l ? e9l : e8l)) - r11 + cr11;
                if (s11 & 1) continue;
                int ncr11 = s11 >> 1;
                if (ncr11 < -1 || ncr11 > 0) continue;
                int nmr10 = LUT_R10[(e9l << 4) | (e9r << 3) | (e8l << 2) | (e8r << 1) | r10][mr10];
                if (nmr10) nxt |= (uint16_t)(1u << (((ncr11 + 1) << 3) | (ncw12 << 2) | nmr10));
            }
        }
        cur = nxt;
    }
    if (!cur) { C->s6_reach_fail++; return; }
    if (C->cur_dp12_parent == 0) {
        C->s6_dp12_parents++;
        uint64_t pk = (((uint64_t)C->EL11) << 32) | (uint64_t)C->EL10;
        pk ^= (((uint64_t)C->W16L) << 32 | (uint64_t)C->RHS_r11) * 0x9e3779b97f4a7c15ULL;
        pk ^= (((uint64_t)C->KC12) << 32 | (uint64_t)C->w12_zc_val) * 0xbf58476d1ce4e5b9ULL;
        uint32_t h = (uint32_t)((pk ^ (pk >> 33)) * 0xff51afd7ed558ccdULL >> 50) & 16383u;
        int found = 0;
        for (int probe = 0; probe < 32; probe++) {
            uint32_t idx = (h + (uint32_t)probe) & 16383u;
            if (!C->dp12_ht_used[idx]) {
                C->dp12_ht_used[idx] = 1;
                C->dp12_ht[idx] = pk;
                C->s6_dp12_parents_uniq++;
                break;
            }
            if (C->dp12_ht[idx] == pk) { found = 1; break; }
        }
        if (found) {
            C->cur_dp12_parent = C->lim_dp12_per_parent;
            return;
        }
    }
    C->cur_dp12_parent++;
    C->s6_dp12_pass++;

    memset(C->reach6, 0, sizeof(C->reach6));
    for (int st = 0; st < 16; st++) if (st & 3) C->reach6[32][st] = 1;
    for (int b = 31; b >= 0; b--) {
        int e10l = (int)((C->EL10 >> b) & 1u), e10r = (int)((C->ER10 >> b) & 1u);
        int e9l  = (int)((el9 >> b) & 1u),     e9r  = (int)((er9 >> b) & 1u);
        int r11  = (int)((C->RHS_r11 >> b) & 1u);
        int r10  = (int)((C->RHS_r10 >> b) & 1u);
        int c12b = (int)((C->C12L >> b) & 1u);
        int is_zc = !C->allow_carried_w12 && (b == 12 || b == 14 || b == 21);
        int zc_v  = (int)((C->w12_zc_val >> b) & 1u);
        for (int cr11_i = 0; cr11_i < 2; cr11_i++) {
            int cr11 = cr11_i - 1;
            for (int cw12 = 0; cw12 < 2; cw12++) {
                for (int mr10 = 1; mr10 < 4; mr10++) {
                    int ok = 0;
                    for (int e8l = 0; e8l < 2 && !ok; e8l++) {
                        int e8r = e8l ^ (b == 31 ? 1 : 0);
                        int sw = c12b + (1 - e8l) + cw12;
                        if (is_zc && (sw & 1) != zc_v) continue;
                        int ncw12 = sw >> 1;
                        int s11 = ((e10r ? e9r : e8r) - (e10l ? e9l : e8l)) - r11 + cr11;
                        if (s11 & 1) continue;
                        int ncr11 = s11 >> 1;
                        if (ncr11 < -1 || ncr11 > 0) continue;
                        int nmr10 = LUT_R10[(e9l << 4) | (e9r << 3) | (e8l << 2) | (e8r << 1) | r10][mr10];
                        if (nmr10 && C->reach6[b + 1][((ncr11 + 1) << 3) | (ncw12 << 2) | nmr10]) ok = 1;
                    }
                    C->reach6[b][(cr11_i << 3) | (cw12 << 2) | mr10] = (uint8_t)ok;
                }
            }
        }
    }
    C->cur_el8 = 0;
    dfs_el8(C, 0, 0u, 0u, 0, 1, (1 << 1));
}

static void run_stage6(CloserCtx *C, uint32_t el9, uint32_t er9) {
    uint64_t t0 = now_ns();
    run_stage6_inner(C, el9, er9);
    C->s6_ns += (now_ns() - t0);
}

/* ============================================================================
 * STAGE 5 (dfs_el9)
 * ============================================================================ */
static inline int step_r10_blk(int mask4, int s1l, int s1r, int t10b, int xe9b) {
    int nm = 0;
    int d_lo = xe9b ? -1 : 0, d_hi = xe9b ? 1 : 0;
    int base = s1r - s1l - t10b;
    for (int ci = 0; ci < 4; ci++) {
        if (!((mask4 >> ci) & 1)) continue;
        int c = ci - 2;
        for (int d = d_lo; d <= d_hi; d++) {
            int v = d + base + c;
            if (!(v & 1)) {
                int nc = v >> 1;
                if (nc >= -2 && nc <= 1) nm |= (1 << (nc + 2));
            }
        }
    }
    return nm;
}

static inline void compute_b9_targets(const CloserCtx *C, int T[9]) {
    uint32_t s1 = C->s1_w16L;
    int z12 = (int)((C->w12_zc_val >> 12) & 1u);
    int z14 = (int)((C->w12_zc_val >> 14) & 1u);
    int z21 = (int)((C->w12_zc_val >> 21) & 1u);
    int j3  = (int)((s1 >> 3)  & 1u), j5  = (int)((s1 >> 5)  & 1u);
    int j7  = (int)((s1 >> 7)  & 1u), j9  = (int)((s1 >> 9)  & 1u);
    int j11 = (int)((s1 >> 11) & 1u), j14 = (int)((s1 >> 14) & 1u);
    int j18 = (int)((s1 >> 18) & 1u), j26 = (int)((s1 >> 26) & 1u);
    int j28 = (int)((s1 >> 28) & 1u);
    T[0] = j3 ^ j7 ^ j18 ^ z14;    /* w12[4]  ^ w12[6]  */
    T[1] = j3 ^ z21;               /* w12[6]  ^ w12[10] */
    T[2] = j7 ^ z14;               /* w12[10] ^ w12[25] */
    T[3] = j11 ^ j26 ^ z12 ^ z14;  /* w12[1]  ^ w12[18] */
    T[4] = j11 ^ z14;              /* w12[18] ^ w12[29] */
    T[5] = j14 ^ z21;              /* w12[0]  ^ w12[17] */
    T[6] = j28 ^ z14;              /* w12[3]  ^ w12[31] */
    T[7] = j5 ^ z12;               /* w12[8]  ^ w12[23] */
    T[8] = j9 ^ z12;               /* w12[16] ^ w12[27] */
}

/* Sparse live-state M3 forward DP: exact r12 + r11 + w12_zc{12,14,21} + all 9 BITS9 eqs! */
static int run_s5_m3_fwd(CloserCtx *C, uint32_t dE9_full) {
    uint64_t *cur = C->fwd3[0];
    memset(cur, 0, sizeof(C->fwd3[0]));
    /* ce9=0, cr12=0(i=1), cr11=0(i=1), cw=2 -> st = 0*12 + 1*6 + 1*3 + 2 = 11 */
    cur[11] = 1ULL;
    uint32_t live = (1u << 11);
    const int *T = C->B9_T;
    const uint32_t KC12 = C->KC12;

    for (int b = 0; b < 32; b++) {
        uint64_t *nxt = C->fwd3[b + 1];
        memset(nxt, 0, sizeof(C->fwd3[b + 1]));
        uint32_t nlive = 0;
        int de9b = (int)((dE9_full >> b) & 1u);
        int e11l = (int)((C->EL11 >> b) & 1u), e11r = (int)((C->ER11 >> b) & 1u);
        int e10l = (int)((C->EL10 >> b) & 1u), e10r = (int)((C->ER10 >> b) & 1u);
        int r12b = (int)((C->RHS_r12 >> b) & 1u), r11b = (int)((C->RHS_r11 >> b) & 1u);
        int kc12b = (int)((KC12 >> b) & 1u);
        int is_zc = !C->allow_carried_w12 && (b == 12 || b == 14 || b == 21), zc_v = (int)((C->w12_zc_val >> b) & 1u);
        int is31 = (b == 31);
        int is_tap = !C->allow_carried_w12 && (int)((B9_TAP_MASK >> b) & 1u);

        uint32_t mm = live;
        while (mm) {
            int st = __builtin_ctz(mm);
            mm &= mm - 1u;
            uint64_t mask = cur[st];
            int ce9 = st >= 12;
            int rem = st - (ce9 ? 12 : 0);
            int cr12_i = rem >= 6; rem -= cr12_i ? 6 : 0;
            int cr12 = cr12_i - 1;
            int cr11_i = rem >= 3;
            int cw = rem - (cr11_i ? 3 : 0);
            int cr11 = cr11_i - 1;

            for (int e9l = 0; e9l < 2; e9l++) {
                int se9 = e9l + de9b + ce9, e9r = se9 & 1, nce9 = se9 >> 1;
                int s12 = ((e11r ? e10r : e9r) - (e11l ? e10l : e9l)) - r12b + cr12;
                if (s12 & 1) continue;
                int ncr12 = s12 >> 1; if (ncr12 < -1 || ncr12 > 0) continue;
                int base_st = (nce9 ? 12 : 0) + (ncr12 == 0 ? 6 : 0);
                int kbase = kc12b + (1 - (e11l ? e10l : e9l)) + cw;
                for (int e8l = 0; e8l < 2; e8l++) {
                    int e8r = e8l ^ is31;
                    int s11 = ((e10r ? e9r : e8r) - (e10l ? e9l : e8l)) - r11b + cr11;
                    if (s11 & 1) continue;
                    int ncr11 = s11 >> 1; if (ncr11 < -1 || ncr11 > 0) continue;
                    int sw = kbase + (1 - e8l);
                    int w12b = sw & 1;
                    if (is_zc && w12b != zc_v) continue;
                    uint64_t nm = is_tap ? b9_step(mask, b, w12b, T) : mask;
                    if (!nm) continue;
                    int d = base_st + (ncr11 == 0 ? 3 : 0) + (sw >> 1);
                    nxt[d] |= nm;
                    nlive |= (1u << d);
                }
            }
        }
        if (!nlive) return 0;
        cur = nxt;
        live = nlive;
    }
    return 1;
}

/* Sparse live-state M4 forward DP: exact M3 + M9 (S1(EL8)[6,20,25]).
 * Computes b=0..16 ONCE (independent of u=e8[31]), then b=17..31 for u=0 (and u=1 only if u=0 fails)! */
static int run_s5_m4_fwd(const CloserCtx *C, uint32_t dE9_full) {
    uint64_t bufA[192], bufB[192], saved17[192];
    uint8_t  lmbA[24], lmbB[24], saved_lmb17[24];
    uint64_t *cur = bufA, *nxt = bufB;
    uint8_t *lmb = lmbA, *nlmb = lmbB;
    memset(cur, 0, sizeof(bufA));
    memset(lmb, 0, sizeof(lmbA));
    cur[11 * 8] = 1ULL;
    lmb[11] = 1u;
    uint32_t live = (1u << 11);
    const int *T = C->B9_T;
    const uint32_t KC12 = C->KC12;

    for (int b = 0; b < 17; b++) {
        memset(nxt, 0, sizeof(bufB));
        memset(nlmb, 0, sizeof(lmbB));
        uint32_t nlive = 0;
        int de9b = (int)((dE9_full >> b) & 1u);
        int e11l = (int)((C->EL11 >> b) & 1u), e11r = (int)((C->ER11 >> b) & 1u);
        int e10l = (int)((C->EL10 >> b) & 1u), e10r = (int)((C->ER10 >> b) & 1u);
        int r12b = (int)((C->RHS_r12 >> b) & 1u), r11b = (int)((C->RHS_r11 >> b) & 1u);
        int kc12b = (int)((KC12 >> b) & 1u);
        int is_zc = !C->allow_carried_w12 && (b == 12 || b == 14), zc_v = (int)((C->w12_zc_val >> b) & 1u);
        int is_tap = !C->allow_carried_w12 && (int)((B9_TAP_MASK >> b) & 1u);

        uint32_t mm = live;
        while (mm) {
            int st = __builtin_ctz(mm);
            mm &= mm - 1u;
            int ce9 = st >= 12;
            int rem = st - (ce9 ? 12 : 0);
            int cr12_i = rem >= 6; rem -= cr12_i ? 6 : 0;
            int cr12 = cr12_i - 1;
            int cr11_i = rem >= 3;
            int cw = rem - (cr11_i ? 3 : 0);
            int cr11 = cr11_i - 1;
            uint32_t mbm = lmb[st];
            while (mbm) {
                int mb = __builtin_ctz(mbm);
                mbm &= mbm - 1u;
                uint64_t mask = cur[st * 8 + mb];
                for (int e9l = 0; e9l < 2; e9l++) {
                    int se9 = e9l + de9b + ce9, e9r = se9 & 1, nce9 = se9 >> 1;
                    int s12 = ((e11r ? e10r : e9r) - (e11l ? e10l : e9l)) - r12b + cr12;
                    if (s12 & 1) continue;
                    int ncr12 = s12 >> 1; if (ncr12 < -1 || ncr12 > 0) continue;
                    int base_st = (nce9 ? 12 : 0) + (ncr12 == 0 ? 6 : 0);
                    int kbase = kc12b + (1 - (e11l ? e10l : e9l)) + cw;
                    for (int e8l = 0; e8l < 2; e8l++) {
                        int s11 = ((e10r ? e9r : e8l) - (e10l ? e9l : e8l)) - r11b + cr11;
                        if (s11 & 1) continue;
                        int ncr11 = s11 >> 1; if (ncr11 < -1 || ncr11 > 0) continue;
                        int sw = kbase + (1 - e8l);
                        int w12b = sw & 1;
                        if (is_zc && w12b != zc_v) continue;
                        uint64_t nm = is_tap ? b9_step(mask, b, w12b, T) : mask;
                        if (!nm) continue;
                        int nmb = mb;
                        if (b == 4) nmb |= e8l;
                        else if (b == 12) nmb |= (e8l << 1);
                        else if (b == 13) nmb |= (e8l << 2);
                        int d = base_st + (ncr11 == 0 ? 3 : 0) + (sw >> 1);
                        nxt[d * 8 + nmb] |= nm;
                        nlmb[d] |= (uint8_t)(1u << nmb);
                        nlive |= (1u << d);
                    }
                }
            }
        }
        if (!nlive) return 0;
        uint64_t *tp = cur; cur = nxt; nxt = tp;
        uint8_t  *tl = lmb; lmb = nlmb; nlmb = tl;
        live = nlive;
    }

    uint32_t saved_live17 = live;
    memcpy(saved17, cur, sizeof(saved17));
    memcpy(saved_lmb17, lmb, sizeof(saved_lmb17));
    int r0 = C->s1_e8_req & 1, r1 = (C->s1_e8_req >> 1) & 1, r2 = (C->s1_e8_req >> 2) & 1;

    for (int u = 0; u < 2; u++) {
        if (u == 1) {
            memcpy(bufA, saved17, sizeof(saved17));
            memcpy(lmbA, saved_lmb17, sizeof(saved_lmb17));
            cur = bufA; nxt = bufB; lmb = lmbA; nlmb = lmbB;
            live = saved_live17;
        }
        int m_p0 = r2 ^ u, m_p1 = r1 ^ u, m_p2 = r0 ^ u;
        int ok = 1;
        for (int b = 17; b < 32; b++) {
            memset(nxt, 0, sizeof(bufB));
            memset(nlmb, 0, sizeof(lmbB));
            uint32_t nlive = 0;
            int de9b = (int)((dE9_full >> b) & 1u);
            int e11l = (int)((C->EL11 >> b) & 1u), e11r = (int)((C->ER11 >> b) & 1u);
            int e10l = (int)((C->EL10 >> b) & 1u), e10r = (int)((C->ER10 >> b) & 1u);
            int r12b = (int)((C->RHS_r12 >> b) & 1u), r11b = (int)((C->RHS_r11 >> b) & 1u);
            int kc12b = (int)((KC12 >> b) & 1u);
            int is_zc = !C->allow_carried_w12 && (b == 21), zc_v = (int)((C->w12_zc_val >> b) & 1u);
            int is31 = (b == 31);
            int is_tap = !C->allow_carried_w12 && (int)((B9_TAP_MASK >> b) & 1u);
            int e8_lo = is31 ? u : 0, e8_hi = is31 ? u : 1;

            uint32_t mm = live;
            while (mm) {
                int st = __builtin_ctz(mm);
                mm &= mm - 1u;
                int ce9 = st >= 12;
                int rem = st - (ce9 ? 12 : 0);
                int cr12_i = rem >= 6; rem -= cr12_i ? 6 : 0;
                int cr12 = cr12_i - 1;
                int cr11_i = rem >= 3;
                int cw = rem - (cr11_i ? 3 : 0);
                int cr11 = cr11_i - 1;
                uint32_t mbm = lmb[st];
                while (mbm) {
                    int mb = __builtin_ctz(mbm);
                    mbm &= mbm - 1u;
                    uint64_t mask = cur[st * 8 + mb];
                    for (int e9l = 0; e9l < 2; e9l++) {
                        int se9 = e9l + de9b + ce9, e9r = se9 & 1, nce9 = se9 >> 1;
                        int s12 = ((e11r ? e10r : e9r) - (e11l ? e10l : e9l)) - r12b + cr12;
                        if (s12 & 1) continue;
                        int ncr12 = s12 >> 1; if (ncr12 < -1 || ncr12 > 0) continue;
                        int base_st = (nce9 ? 12 : 0) + (ncr12 == 0 ? 6 : 0);
                        int kbase = kc12b + (1 - (e11l ? e10l : e9l)) + cw;
                        for (int e8l = e8_lo; e8l <= e8_hi; e8l++) {
                            int nmb = mb;
                            if (b == 17) { if (((nmb >> 1) & 1) != (e8l ^ m_p2)) continue; nmb &= ~2; }
                            else if (b == 18) { if ((nmb & 1) != (e8l ^ m_p0)) continue; nmb &= ~1; }
                            else if (b == 26) { if (((nmb >> 2) & 1) != (e8l ^ m_p1)) continue; nmb &= ~4; }
                            int e8r = e8l ^ is31;
                            int s11 = ((e10r ? e9r : e8r) - (e10l ? e9l : e8l)) - r11b + cr11;
                            if (s11 & 1) continue;
                            int ncr11 = s11 >> 1; if (ncr11 < -1 || ncr11 > 0) continue;
                            int sw = kbase + (1 - e8l);
                            int w12b = sw & 1;
                            if (is_zc && w12b != zc_v) continue;
                            uint64_t nm = is_tap ? b9_step(mask, b, w12b, T) : mask;
                            if (!nm) continue;
                            int d = base_st + (ncr11 == 0 ? 3 : 0) + (sw >> 1);
                            nxt[d * 8 + nmb] |= nm;
                            nlmb[d] |= (uint8_t)(1u << nmb);
                            nlive |= (1u << d);
                        }
                    }
                }
            }
            if (!nlive) { ok = 0; break; }
            uint64_t *tp = cur; cur = nxt; nxt = tp;
            uint8_t  *tl = lmb; lmb = nlmb; nlmb = tl;
            live = nlive;
        }
        if (ok) return 1;
    }
    return 0;
}

static void build_s5_rev3(CloserCtx *C, uint32_t dE9_full) {
    for (int st = 0; st < 24; st++) C->rev3[32][st] = (C->fwd3[32][st] != 0) ? 1ULL : 0ULL;
    const int *T = C->B9_T;
    const uint32_t KC12 = C->KC12;
    for (int b = 31; b >= 0; b--) {
        int de9b = (int)((dE9_full >> b) & 1u);
        int e11l = (int)((C->EL11 >> b) & 1u), e11r = (int)((C->ER11 >> b) & 1u);
        int e10l = (int)((C->EL10 >> b) & 1u), e10r = (int)((C->ER10 >> b) & 1u);
        int r12b = (int)((C->RHS_r12 >> b) & 1u), r11b = (int)((C->RHS_r11 >> b) & 1u);
        int kc12b = (int)((KC12 >> b) & 1u);
        int is_zc = !C->allow_carried_w12 && (b == 12 || b == 14 || b == 21), zc_v = (int)((C->w12_zc_val >> b) & 1u);
        int is31 = (b == 31);
        int is_tap = !C->allow_carried_w12 && (int)((B9_TAP_MASK >> b) & 1u);
        const uint64_t *fcur = C->fwd3[b];
        const uint64_t *rnxt = C->rev3[b + 1];
        uint64_t *rcur = C->rev3[b];
        for (int st = 0; st < 24; st++) {
            uint64_t fm = fcur[st];
            if (!fm) { rcur[st] = 0; continue; }
            int ce9 = st >= 12;
            int rem = st - (ce9 ? 12 : 0);
            int cr12_i = rem >= 6; rem -= cr12_i ? 6 : 0;
            int cr12 = cr12_i - 1;
            int cr11_i = rem >= 3;
            int cw = rem - (cr11_i ? 3 : 0);
            int cr11 = cr11_i - 1;
            uint64_t rmask = 0;
            for (int e9l = 0; e9l < 2; e9l++) {
                int se9 = e9l + de9b + ce9, e9r = se9 & 1, nce9 = se9 >> 1;
                int s12 = ((e11r ? e10r : e9r) - (e11l ? e10l : e9l)) - r12b + cr12;
                if (s12 & 1) continue;
                int ncr12 = s12 >> 1; if (ncr12 < -1 || ncr12 > 0) continue;
                int base_st = (nce9 ? 12 : 0) + (ncr12 == 0 ? 6 : 0);
                int kbase = kc12b + (1 - (e11l ? e10l : e9l)) + cw;
                for (int e8l = 0; e8l < 2; e8l++) {
                    int e8r = e8l ^ is31;
                    int s11 = ((e10r ? e9r : e8r) - (e10l ? e9l : e8l)) - r11b + cr11;
                    if (s11 & 1) continue;
                    int ncr11 = s11 >> 1; if (ncr11 < -1 || ncr11 > 0) continue;
                    int sw = kbase + (1 - e8l);
                    int w12b = sw & 1;
                    if (is_zc && w12b != zc_v) continue;
                    uint64_t rn = rnxt[base_st + (ncr11 == 0 ? 3 : 0) + (sw >> 1)];
                    if (!rn) continue;
                    rmask |= is_tap ? b9_rev_step(rn, b, w12b, T) : rn;
                }
            }
            rcur[st] = rmask & fm;
        }
    }
}

static void dfs_el9(CloserCtx *C, int b, uint32_t e9l_acc, uint32_t e9r_acc,
                    int c_e9, int c_r12,
                    int mA, int mB, int mC, int mD,
                    uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3, uint64_t s4, uint64_t s5) {
    if (check_stop(C) || C->cur_el9 >= C->lim_el9_per_el10 || C->cur_dp12_parent >= C->lim_dp12_per_parent) return;
    if (b == 32) {
        C->s5_leaves++;
        uint32_t rhs10 = C->dE10 - (S1(e9r_acc) - S1(e9l_acc)) - H32;
        uint32_t xe9 = e9l_acc ^ e9r_acc;
        int m = (1 << 1);
        for (int k = 0; k < 31 && m; k++) {
            int rb = (int)((rhs10 >> k) & 1u), xb = (int)((xe9 >> k) & 1u);
            int nm = 0;
            for (int ci = 0; ci < 2; ci++) {
                if (!((m >> ci) & 1)) continue;
                int c = ci - 1;
                if (!xb) {
                    int s = -rb + c;
                    if (!(s & 1)) { int nc = s >> 1; if (nc >= -1 && nc <= 0) nm |= (1 << (nc + 1)); }
                } else {
                    for (int d = -1; d <= 1; d++) {
                        int s = d - rb + c;
                        if (!(s & 1)) { int nc = s >> 1; if (nc >= -1 && nc <= 0) nm |= (1 << (nc + 1)); }
                    }
                }
            }
            m = nm;
        }
        if (!m) return;
        C->s5_r10_pass++;
        C->cur_el9++;
        run_stage6(C, e9l_acc, e9r_acc);
        return;
    }

    int de9b = (int)((C->dE9 >> b) & 1u);
    int e11l = (int)((C->EL11 >> b) & 1u), e11r = (int)((C->ER11 >> b) & 1u);
    int e10l = (int)((C->EL10 >> b) & 1u), e10r = (int)((C->ER10 >> b) & 1u);
    int r12b = (int)((C->RHS_r12 >> b) & 1u);
    int r11b = (int)((C->RHS_r11 >> b) & 1u);
    int kc12b = (int)((C->KC12 >> b) & 1u);
    int is_zc = !C->allow_carried_w12 && (b == 12 || b == 14 || b == 21), zc_v = (int)((C->w12_zc_val >> b) & 1u);
    int is31 = (b == 31) ? 1 : 0;
    int is_tap = !C->allow_carried_w12 && (int)((B9_TAP_MASK >> b) & 1u);

    for (int e9l = 0; e9l < 2; e9l++) {
        int se9 = e9l + de9b + c_e9;
        int e9r = se9 & 1, nc_e9 = se9 >> 1;

        int s12 = ((e11r ? e10r : e9r) - (e11l ? e10l : e9l)) - r12b + c_r12;
        if (s12 & 1) continue;
        int nc_r12 = s12 >> 1;
        if (nc_r12 < -1 || nc_r12 > 0) continue;

        const uint64_t *rv = &C->rev3[b + 1][(nc_e9 ? 12 : 0) + (nc_r12 == 0 ? 6 : 0)];
        if (!(rv[0] | rv[1] | rv[2] | rv[3] | rv[4] | rv[5])) continue;

        uint64_t n0 = 0, n1 = 0, n2 = 0, n3 = 0, n4 = 0, n5 = 0;
        int kbase = kc12b + (1 - (e11l ? e10l : e9l));
        /* Unrolled exact transition over (cr11 in {-1,0}, cw in {0,1,2}) x e8l in {0,1} */
        for (int e8l = 0; e8l < 2; e8l++) {
            int e8r = e8l ^ is31;
            int ebase = kbase + (1 - e8l);
            int d11 = ((e10r ? e9r : e8r) - (e10l ? e9l : e8l)) - r11b;
            /* ci=0 (cr11=-1) -> s11 = d11 - 1; valid iff s11 in {-2, 0} */
            if ((s0 | s1 | s2) && !((d11 - 1) & 1)) {
                int ncr11 = (d11 - 1) >> 1;
                if (ncr11 >= -1 && ncr11 <= 0) {
                    int nci3 = (ncr11 == 0) ? 3 : 0;
                    if (s0) {
                        int w0 = ebase & 1;
                        if (!is_zc || w0 == zc_v) {
                            uint64_t rm = rv[nci3 + (ebase >> 1)];
                            if (rm) {
                                uint64_t nm = (is_tap ? b9_step(s0, b, w0, C->B9_T) : s0) & rm;
                                int d = nci3 + (ebase >> 1);
                                if (d == 0) n0 |= nm; else if (d == 1) n1 |= nm; else if (d == 2) n2 |= nm; else if (d == 3) n3 |= nm; else if (d == 4) n4 |= nm; else n5 |= nm;
                            }
                        }
                    }
                    if (s1) {
                        int sw = ebase + 1, w1 = sw & 1;
                        if (!is_zc || w1 == zc_v) {
                            int d = nci3 + (sw >> 1);
                            uint64_t rm = rv[d];
                            if (rm) {
                                uint64_t nm = (is_tap ? b9_step(s1, b, w1, C->B9_T) : s1) & rm;
                                if (d == 0) n0 |= nm; else if (d == 1) n1 |= nm; else if (d == 2) n2 |= nm; else if (d == 3) n3 |= nm; else if (d == 4) n4 |= nm; else n5 |= nm;
                            }
                        }
                    }
                    if (s2) {
                        int sw = ebase + 2, w2 = sw & 1;
                        if (!is_zc || w2 == zc_v) {
                            int d = nci3 + (sw >> 1);
                            uint64_t rm = rv[d];
                            if (rm) {
                                uint64_t nm = (is_tap ? b9_step(s2, b, w2, C->B9_T) : s2) & rm;
                                if (d == 1) n1 |= nm; else if (d == 2) n2 |= nm; else if (d == 4) n4 |= nm; else n5 |= nm;
                            }
                        }
                    }
                }
            }
            /* ci=1 (cr11=0) -> s11 = d11; valid iff s11 in {-2, 0} */
            if ((s3 | s4 | s5) && !(d11 & 1)) {
                int ncr11 = d11 >> 1;
                if (ncr11 >= -1 && ncr11 <= 0) {
                    int nci3 = (ncr11 == 0) ? 3 : 0;
                    if (s3) {
                        int w0 = ebase & 1;
                        if (!is_zc || w0 == zc_v) {
                            int d = nci3 + (ebase >> 1);
                            uint64_t rm = rv[d];
                            if (rm) {
                                uint64_t nm = (is_tap ? b9_step(s3, b, w0, C->B9_T) : s3) & rm;
                                if (d == 0) n0 |= nm; else if (d == 1) n1 |= nm; else if (d == 2) n2 |= nm; else if (d == 3) n3 |= nm; else if (d == 4) n4 |= nm; else n5 |= nm;
                            }
                        }
                    }
                    if (s4) {
                        int sw = ebase + 1, w1 = sw & 1;
                        if (!is_zc || w1 == zc_v) {
                            int d = nci3 + (sw >> 1);
                            uint64_t rm = rv[d];
                            if (rm) {
                                uint64_t nm = (is_tap ? b9_step(s4, b, w1, C->B9_T) : s4) & rm;
                                if (d == 0) n0 |= nm; else if (d == 1) n1 |= nm; else if (d == 2) n2 |= nm; else if (d == 3) n3 |= nm; else if (d == 4) n4 |= nm; else n5 |= nm;
                            }
                        }
                    }
                    if (s5) {
                        int sw = ebase + 2, w2 = sw & 1;
                        if (!is_zc || w2 == zc_v) {
                            int d = nci3 + (sw >> 1);
                            uint64_t rm = rv[d];
                            if (rm) {
                                uint64_t nm = (is_tap ? b9_step(s5, b, w2, C->B9_T) : s5) & rm;
                                if (d == 1) n1 |= nm; else if (d == 2) n2 |= nm; else if (d == 4) n4 |= nm; else n5 |= nm;
                            }
                        }
                    }
                }
            }
        }
        if (!(n0 | n1 | n2 | n3 | n4 | n5)) continue;

        uint32_t nl = e9l_acc | ((uint32_t)e9l << b);
        uint32_t nr = e9r_acc | ((uint32_t)e9r << b);

        int nmA = mA, nmB = mB, nmC = mC, nmD = mD;
        if (b >= 18) {
            int k = b - 11;
            int s1l = (int)(((nl >> (k + 6)) ^ (nl >> (k + 11)) ^ (nl >> (k - 7))) & 1u);
            int s1r = (int)(((nr >> (k + 6)) ^ (nr >> (k + 11)) ^ (nr >> (k - 7))) & 1u);
            nmA = step_r10_blk(nmA, s1l, s1r, (int)((C->T10 >> k) & 1u), (int)(((nl ^ nr) >> k) & 1u));
            if (!nmA) { C->s5_blk_prunes++; continue; }
        }
        if (b >= 25) {
            int k = b - 25;
            int s1l = (int)(((nl >> (k + 6)) ^ (nl >> (k + 11)) ^ (nl >> (k + 25))) & 1u);
            int s1r = (int)(((nr >> (k + 6)) ^ (nr >> (k + 11)) ^ (nr >> (k + 25))) & 1u);
            nmB = step_r10_blk(nmB, s1l, s1r, (int)((C->T10 >> k) & 1u), (int)(((nl ^ nr) >> k) & 1u));
            if (!nmB) { C->s5_blk_prunes++; continue; }
        }
        if (b >= 26 && b <= 30) {
            int k = b;
            int s1l = (int)(((nl >> (k - 26)) ^ (nl >> (k - 21)) ^ (nl >> (k - 7))) & 1u);
            int s1r = (int)(((nr >> (k - 26)) ^ (nr >> (k - 21)) ^ (nr >> (k - 7))) & 1u);
            nmD = step_r10_blk(nmD, s1l, s1r, (int)((C->T10 >> k) & 1u), (int)(((nl ^ nr) >> k) & 1u));
            if (!nmD) { C->s5_blk_prunes++; continue; }
        }
        if (b >= 27) {
            int k = b - 6;
            int s1l = (int)(((nl >> (k + 6)) ^ (nl >> (k - 21)) ^ (nl >> (k - 7))) & 1u);
            int s1r = (int)(((nr >> (k + 6)) ^ (nr >> (k - 21)) ^ (nr >> (k - 7))) & 1u);
            nmC = step_r10_blk(nmC, s1l, s1r, (int)((C->T10 >> k) & 1u), (int)(((nl ^ nr) >> k) & 1u));
            if (!nmC) { C->s5_blk_prunes++; continue; }
        }

        dfs_el9(C, b + 1, nl, nr, nc_e9, nc_r12, nmA, nmB, nmC, nmD, n0, n1, n2, n3, n4, n5);
        if (check_stop(C) || C->cur_el9 >= C->lim_el9_per_el10 || C->cur_dp12_parent >= C->lim_dp12_per_parent) return;
    }
}


/* Fast cw12-free exact (r12 + r11 + M9) forward DP using a single uint64_t bitboard per bit!
 * State index = (ce9 << 2) | (cr12_i << 1) | cr11_i in 0..7; M9 mask mb in 0..7 -> bit (st*8 + mb).
 * Exact 0% FN, ~10x faster than carrying unused cw12 in 192x uint64_t! */
static int run_s5_m4_fwd_carw12(const CloserCtx *C, uint32_t dE9_full) {
    uint64_t cur = 1ULL << (((0 << 2) | (1 << 1) | 1) * 8);
    uint64_t buf_hi = 0ULL;
    for (int b = 0; b < 17; b++) {
        uint64_t nxt = 0ULL;
        int de9b = (int)((dE9_full >> b) & 1u);
        int e11l = (int)((C->EL11 >> b) & 1u), e11r = (int)((C->ER11 >> b) & 1u);
        int e10l = (int)((C->EL10 >> b) & 1u), e10r = (int)((C->ER10 >> b) & 1u);
        int r12b = (int)((C->RHS_r12 >> b) & 1u), r11b = (int)((C->RHS_r11 >> b) & 1u);
        uint64_t m = cur;
        while (m) {
            int idx = __builtin_ctzll(m); m &= m - 1ULL;
            int st = idx >> 3, mb = idx & 7;
            int ce9 = st >> 2, cr12 = ((st >> 1) & 1) - 1, cr11 = (st & 1) - 1;
            for (int e9l = 0; e9l < 2; e9l++) {
                int se9 = e9l + de9b + ce9, e9r = se9 & 1, nce9 = se9 >> 1;
                int s12 = ((e11r ? e10r : e9r) - (e11l ? e10l : e9l)) - r12b + cr12;
                if (s12 & 1) continue;
                int ncr12 = s12 >> 1; if (ncr12 < -1 || ncr12 > 0) continue;
                int base_st = (nce9 << 2) | ((ncr12 + 1) << 1);
                for (int e8l = 0; e8l < 2; e8l++) {
                    int s11 = ((e10r ? e9r : e8l) - (e10l ? e9l : e8l)) - r11b + cr11;
                    if (s11 & 1) continue;
                    int ncr11 = s11 >> 1; if (ncr11 < -1 || ncr11 > 0) continue;
                    int nmb = mb;
                    if (b == 4) nmb |= e8l;
                    else if (b == 12) nmb |= (e8l << 1);
                    else if (b == 13) nmb |= (e8l << 2);
                    nxt |= 1ULL << (((base_st | (ncr11 + 1)) << 3) | nmb);
                }
            }
        }
        if (!nxt) return 0;
        cur = nxt;
    }
    buf_hi = cur;
    int r0 = C->s1_e8_req & 1, r1 = (C->s1_e8_req >> 1) & 1, r2 = (C->s1_e8_req >> 2) & 1;
    for (int u = 0; u < 2; u++) {
        cur = buf_hi;
        int m_p0 = r2 ^ u, m_p1 = r1 ^ u, m_p2 = r0 ^ u;
        for (int b = 17; b < 32 && cur; b++) {
            uint64_t nxt = 0ULL;
            int de9b = (int)((dE9_full >> b) & 1u);
            int e11l = (int)((C->EL11 >> b) & 1u), e11r = (int)((C->ER11 >> b) & 1u);
            int e10l = (int)((C->EL10 >> b) & 1u), e10r = (int)((C->ER10 >> b) & 1u);
            int r12b = (int)((C->RHS_r12 >> b) & 1u), r11b = (int)((C->RHS_r11 >> b) & 1u);
            int is31 = (b == 31);
            int e8_lo = is31 ? u : 0, e8_hi = is31 ? u : 1;
            uint64_t m = cur;
            while (m) {
                int idx = __builtin_ctzll(m); m &= m - 1ULL;
                int st = idx >> 3, mb = idx & 7;
                int ce9 = st >> 2, cr12 = ((st >> 1) & 1) - 1, cr11 = (st & 1) - 1;
                for (int e9l = 0; e9l < 2; e9l++) {
                    int se9 = e9l + de9b + ce9, e9r = se9 & 1, nce9 = se9 >> 1;
                    int s12 = ((e11r ? e10r : e9r) - (e11l ? e10l : e9l)) - r12b + cr12;
                    if (s12 & 1) continue;
                    int ncr12 = s12 >> 1; if (ncr12 < -1 || ncr12 > 0) continue;
                    int base_st = (nce9 << 2) | ((ncr12 + 1) << 1);
                    for (int e8l = e8_lo; e8l <= e8_hi; e8l++) {
                        int nmb = mb;
                        if (b == 17) { if (((nmb >> 1) & 1) != (e8l ^ m_p2)) continue; nmb &= ~2; }
                        else if (b == 18) { if ((nmb & 1) != (e8l ^ m_p0)) continue; nmb &= ~1; }
                        else if (b == 26) { if (((nmb >> 2) & 1) != (e8l ^ m_p1)) continue; nmb &= ~4; }
                        int e8r = e8l ^ is31;
                        int s11 = ((e10r ? e9r : e8r) - (e10l ? e9l : e8l)) - r11b + cr11;
                        if (s11 & 1) continue;
                        int ncr11 = s11 >> 1; if (ncr11 < -1 || ncr11 > 0) continue;
                        nxt |= 1ULL << (((base_st | (ncr11 + 1)) << 3) | nmb);
                    }
                }
            }
            cur = nxt;
        }
        if (cur) return 1;
    }
    return 0;
}

static void build_s5_reach5_carw12(CloserCtx *C, uint32_t dE9_full) {
    memset(C->reach5[32], 0, 16);
    for (int st = 0; st < 16; st++) if (st & 3) C->reach5[32][st] = 1;
    for (int b = 31; b >= 0; b--) {
        int de9b = (int)((dE9_full >> b) & 1u);
        int e11l = (int)((C->EL11 >> b) & 1u), e11r = (int)((C->ER11 >> b) & 1u);
        int e10l = (int)((C->EL10 >> b) & 1u), e10r = (int)((C->ER10 >> b) & 1u);
        int r12b = (int)((C->RHS_r12 >> b) & 1u), r11b = (int)((C->RHS_r11 >> b) & 1u);
        int is31 = (b == 31);
        for (int ce9 = 0; ce9 < 2; ce9++) {
            for (int cr12_i = 0; cr12_i < 2; cr12_i++) {
                int cr12 = cr12_i - 1;
                for (int mr11 = 1; mr11 < 4; mr11++) {
                    int ok = 0;
                    for (int e9l = 0; e9l < 2 && !ok; e9l++) {
                        int se9 = e9l + de9b + ce9, e9r = se9 & 1, nce9 = se9 >> 1;
                        int s12 = ((e11r ? e10r : e9r) - (e11l ? e10l : e9l)) - r12b + cr12;
                        if (s12 & 1) continue;
                        int ncr12 = s12 >> 1; if (ncr12 < -1 || ncr12 > 0) continue;
                        int nmr11 = LUT_R11[(is31 << 5) | (e10l << 4) | (e10r << 3) | (e9l << 2) | (e9r << 1) | r11b][mr11];
                        if (nmr11 && C->reach5[b + 1][(nce9 << 3) | ((ncr12 + 1) << 2) | nmr11]) ok = 1;
                    }
                    C->reach5[b][(ce9 << 3) | (cr12_i << 2) | mr11] = (uint8_t)ok;
                }
            }
        }
    }
}

static void dfs_el9_carw12(CloserCtx *C, int b, uint32_t e9l_acc, uint32_t e9r_acc,
                           int c_e9, int c_r12, int m_r11,
                           int mA, int mB, int mC, int mD) {
    if (check_stop(C) || C->cur_el9 >= C->lim_el9_per_el10 || C->cur_dp12_parent >= C->lim_dp12_per_parent) return;
    if (b == 32) {
        C->s5_leaves++;
        uint32_t rhs10 = C->dE10 - (S1(e9r_acc) - S1(e9l_acc)) - H32;
        uint32_t xe9 = e9l_acc ^ e9r_acc;
        int m = (1 << 1);
        for (int k = 0; k < 31 && m; k++) {
            int rb = (int)((rhs10 >> k) & 1u), xb = (int)((xe9 >> k) & 1u);
            int nm = 0;
            for (int ci = 0; ci < 2; ci++) {
                if (!((m >> ci) & 1)) continue;
                int c = ci - 1;
                if (!xb) {
                    int s = -rb + c;
                    if (!(s & 1)) { int nc = s >> 1; if (nc >= -1 && nc <= 0) nm |= (1 << (nc + 1)); }
                } else {
                    for (int d = -1; d <= 1; d++) {
                        int s = d - rb + c;
                        if (!(s & 1)) { int nc = s >> 1; if (nc >= -1 && nc <= 0) nm |= (1 << (nc + 1)); }
                    }
                }
            }
            m = nm;
        }
        if (!m) return;
        C->s5_r10_pass++;
        C->cur_el9++;
        run_stage6(C, e9l_acc, e9r_acc);
        return;
    }
    int de9b = (int)((C->dE9 >> b) & 1u);
    int e11l = (int)((C->EL11 >> b) & 1u), e11r = (int)((C->ER11 >> b) & 1u);
    int e10l = (int)((C->EL10 >> b) & 1u), e10r = (int)((C->ER10 >> b) & 1u);
    int r12b = (int)((C->RHS_r12 >> b) & 1u);
    int r11b = (int)((C->RHS_r11 >> b) & 1u);
    int is31 = (b == 31) ? 1 : 0;
    for (int e9l = 0; e9l < 2; e9l++) {
        int se9 = e9l + de9b + c_e9;
        int e9r = se9 & 1, nc_e9 = se9 >> 1;
        int s12 = ((e11r ? e10r : e9r) - (e11l ? e10l : e9l)) - r12b + c_r12;
        if (s12 & 1) continue;
        int nc_r12 = s12 >> 1; if (nc_r12 < -1 || nc_r12 > 0) continue;
        int nm_r11 = LUT_R11[(is31 << 5) | (e10l << 4) | (e10r << 3) | (e9l << 2) | (e9r << 1) | r11b][m_r11];
        if (!nm_r11 || !C->reach5[b + 1][(nc_e9 << 3) | ((nc_r12 + 1) << 2) | nm_r11]) continue;
        uint32_t nl = e9l_acc | ((uint32_t)e9l << b);
        uint32_t nr = e9r_acc | ((uint32_t)e9r << b);
        int nmA = mA, nmB = mB, nmC = mC, nmD = mD;
        if (b >= 18) {
            int k = b - 11;
            int s1l = (int)(((nl >> (k + 6)) ^ (nl >> (k + 11)) ^ (nl >> (k - 7))) & 1u);
            int s1r = (int)(((nr >> (k + 6)) ^ (nr >> (k + 11)) ^ (nr >> (k - 7))) & 1u);
            nmA = step_r10_blk(nmA, s1l, s1r, (int)((C->T10 >> k) & 1u), (int)(((nl ^ nr) >> k) & 1u));
            if (!nmA) { C->s5_blk_prunes++; continue; }
        }
        if (b >= 25) {
            int k = b - 25;
            int s1l = (int)(((nl >> (k + 6)) ^ (nl >> (k + 11)) ^ (nl >> (k + 25))) & 1u);
            int s1r = (int)(((nr >> (k + 6)) ^ (nr >> (k + 11)) ^ (nr >> (k + 25))) & 1u);
            nmB = step_r10_blk(nmB, s1l, s1r, (int)((C->T10 >> k) & 1u), (int)(((nl ^ nr) >> k) & 1u));
            if (!nmB) { C->s5_blk_prunes++; continue; }
        }
        if (b >= 26 && b <= 30) {
            int k = b;
            int s1l = (int)(((nl >> (k - 26)) ^ (nl >> (k - 21)) ^ (nl >> (k - 7))) & 1u);
            int s1r = (int)(((nr >> (k - 26)) ^ (nr >> (k - 21)) ^ (nr >> (k - 7))) & 1u);
            nmD = step_r10_blk(nmD, s1l, s1r, (int)((C->T10 >> k) & 1u), (int)(((nl ^ nr) >> k) & 1u));
            if (!nmD) { C->s5_blk_prunes++; continue; }
        }
        if (b >= 27) {
            int k = b - 6;
            int s1l = (int)(((nl >> (k + 6)) ^ (nl >> (k - 21)) ^ (nl >> (k - 7))) & 1u);
            int s1r = (int)(((nr >> (k + 6)) ^ (nr >> (k - 21)) ^ (nr >> (k - 7))) & 1u);
            nmC = step_r10_blk(nmC, s1l, s1r, (int)((C->T10 >> k) & 1u), (int)(((nl ^ nr) >> k) & 1u));
            if (!nmC) { C->s5_blk_prunes++; continue; }
        }
        dfs_el9_carw12(C, b + 1, nl, nr, nc_e9, nc_r12, nm_r11, nmA, nmB, nmC, nmD);
        if (check_stop(C) || C->cur_el9 >= C->lim_el9_per_el10 || C->cur_dp12_parent >= C->lim_dp12_per_parent) return;
    }
}

static void run_stage5_inner(CloserCtx *C, uint32_t el10, uint32_t er10, uint32_t dE9_full) {
    C->s5_calls++;
    uint32_t RHS_r11 = C->dE11 - (S1(er10) - S1(el10)) - C->dW11;
    uint32_t RHS_r12 = C->RHS_r12;
    uint32_t EL11 = C->EL11, ER11 = C->ER11;

    /* Branchless L1-resident nibble-LUT reach5 forward filter (0 loops, 0 branches!) */
    uint16_t cur = (uint16_t)(1u << 6); /* ce9=0, cr12=0(i=1), mr11=(1<<1)=2 */
    for (int b = 0; b < 32; b++) {
        int cfg = ((b == 31) << 7)
                | (int)(((dE9_full >> b) & 1u) << 6)
                | (int)(((EL11 >> b) & 1u) << 5)
                | (int)(((ER11 >> b) & 1u) << 4)
                | (int)(((el10 >> b) & 1u) << 3)
                | (int)(((er10 >> b) & 1u) << 2)
                | (int)(((RHS_r12 >> b) & 1u) << 1)
                | (int)((RHS_r11 >> b) & 1u);
        cur = (uint16_t)(
            LUT_S5_FWD[cfg][0][cur & 15u] |
            LUT_S5_FWD[cfg][1][(cur >> 4) & 15u] |
            LUT_S5_FWD[cfg][2][(cur >> 8) & 15u] |
            LUT_S5_FWD[cfg][3][cur >> 12]);
        if (!cur) { C->s5_reach_fail++; return; }
    }

    C->EL10 = el10; C->ER10 = er10;
    C->A6   = el10 + C->K_A6;
    C->dE9  = dE9_full;
    C->RHS_r11 = RHS_r11;
    C->T10 = C->dE10 ^ H32;
    uint32_t ds1_e8 = (uint32_t)(
        ((C->s1_e8_req & 1) ? -(1 << 6)  : +(1 << 6)) +
        ((C->s1_e8_req & 2) ? -(1 << 20) : +(1 << 20)) +
        ((C->s1_e8_req & 4) ? -(1 << 25) : +(1 << 25)));
    C->c31_req = (int)((dE9_full - C->dW16 - ds1_e8) >> 31) & 1;

    /* 0-FN Exact (EL11, EL10) parent pre-filters M3 (BITS9+r11+w12_zc) -> M4 (+M9)! */
    C->KC12 = C->E12L - C->A8L - S1(C->EL11) - K39[12];
    compute_b9_targets(C, C->B9_T);

    if (C->allow_carried_w12) {
        if (!run_s5_m4_fwd_carw12(C, dE9_full)) { C->s5_m4_fail++; return; }
        C->s5_m4_pass++;
        build_s5_reach5_carw12(C, dE9_full);
        C->cur_el9 = 0;
        C->cur_dp12_parent = 0;
        dfs_el9_carw12(C, 0, 0u, 0u, 0, 0, (1 << 1), 0xF, (1 << 2), 0xF, 0xF);
        return;
    }
    if (!run_s5_m3_fwd(C, dE9_full)) { C->s5_m3_fail++; return; }
    if (!run_s5_m4_fwd(C, dE9_full)) { C->s5_m4_fail++; return; }
    C->s5_m4_pass++;

    /* Exact REV3 backward table subsumes reach5 & LUT_R11 inside dfs_el9! */
    build_s5_rev3(C, dE9_full);
    C->cur_el9 = 0;
    C->cur_dp12_parent = 0;
    dfs_el9(C, 0, 0u, 0u, 0, 0, 0xF, (1 << 2), 0xF, 0xF, 0, 0, 0, 0, 0, C->rev3[0][11]);
}

static void run_stage5(CloserCtx *C, uint32_t el10, uint32_t er10, uint32_t dE9_full) {
    uint64_t t0 = now_ns();
    run_stage5_inner(C, el10, er10, dE9_full);
    C->s5_ns += (now_ns() - t0);
}

/* ============================================================================
 * STAGE 4 (dfs_el10)
 * ============================================================================ */
static void dfs_el10(CloserCtx *C, int b, uint32_t e10l_acc, uint32_t e10r_acc,
                     int c_e10, int c_a6, int c_r13, int m_r12, uint32_t dE9_31_bit) {
    if (check_stop(C) || C->cur_el10 >= C->lim_el10_per_el11) return;
    if (b == 32) {
        uint32_t dE9_full = C->dE9_lo31 | (dE9_31_bit << 31);
        C->s4_leaves++;
        C->cur_el10++;
        run_stage5(C, e10l_acc, e10r_acc, dE9_full);
        return;
    }
    int de10b = (int)((C->dE10 >> b) & 1u);
    int ka6b  = (int)((C->K_A6 >> b) & 1u);
    int e12l  = (int)((C->E12L >> b) & 1u), e12r = (int)((C->E12R >> b) & 1u);
    int e11l  = (int)((C->EL11 >> b) & 1u), e11r = (int)((C->ER11 >> b) & 1u);
    int r13b  = (int)((C->RHS_r13_full0 >> b) & 1u);
    int r12b  = (int)((C->RHS_r12 >> b) & 1u);

    for (int e10l = 0; e10l < 2; e10l++) {
        int se10 = e10l + de10b + c_e10;
        int e10r = se10 & 1, nc_e10 = se10 >> 1;

        int sa6 = e10l + ka6b + c_a6;
        int a6b = sa6 & 1, nc_a6 = sa6 >> 1;

        int dch13 = (e12r ? e11r : e10r) - (e12l ? e11l : e10l);
        int nc_r13 = 0, de9b = 0;
        if (b < 31) {
            int s13 = dch13 - r13b + c_r13;
            if (s13 & 1) continue;
            nc_r13 = s13 >> 1;
            if (nc_r13 < -1 || nc_r13 > 0) continue;
            de9b = (int)((C->dE9_lo31 >> b) & 1u);
        } else {
            int s13 = dch13 + c_r13;
            de9b = r13b ^ (s13 & 1);
            if (a6b != (C->a7_31_xor_top ^ de9b)) continue;
            nc_r13 = 0;
        }

        int nm_r12 = LUT_R12[(e11l << 5) | (e11r << 4) | (e10l << 3) | (e10r << 2) | (de9b << 1) | r12b][m_r12];
        if (!nm_r12) continue;
        if (!C->reach4[b + 1][(nc_e10 << 6) | (nc_a6 << 5) | ((nc_r13 + 1) << 4) | nm_r12]) continue;

        dfs_el10(C, b + 1,
                 e10l_acc | ((uint32_t)e10l << b),
                 e10r_acc | ((uint32_t)e10r << b),
                 nc_e10, nc_a6, nc_r13, nm_r12, (b == 31) ? (uint32_t)de9b : dE9_31_bit);
        if (check_stop(C) || C->cur_el10 >= C->lim_el10_per_el11) return;
    }
}

static void run_stage4(CloserCtx *C, uint32_t el11, uint32_t er11) {
    C->s4_calls++;
    C->EL11 = el11; C->ER11 = er11;
    C->dE10 = C->dE14 - C->dA10 - (S1(C->E13R) - S1(C->E13L))
              - (ch32(C->E13R, C->E12R, er11) - ch32(C->E13L, C->E12L, el11));
    C->RHS_r12 = (C->E12R - C->E12L) - (S1(er11) - S1(el11)) - C->dW12;

    /* Stage-4 forward reachability using 8 KB L1D-resident OR-linear LUT_S4_BIT[256][4] */
    uint64_t cur = 1ull << ((0 << 5) | (1 << 4) | (1 << 1));
    const uint32_t s4_e12l = C->E12L, s4_e12r = C->E12R;
    const uint32_t s4_de10 = C->dE10, s4_r13 = C->RHS_r13_full0, s4_r12 = C->RHS_r12, s4_de9 = C->dE9_lo31;
    for (int b = 0; b < 31 && cur; b++) {
        int cfg = (int)(((s4_e12l >> b) & 1u) << 7)
                | (int)(((s4_e12r >> b) & 1u) << 6)
                | (int)(((el11 >> b) & 1u) << 5)
                | (int)(((er11 >> b) & 1u) << 4)
                | (int)(((s4_de10 >> b) & 1u) << 3)
                | (int)(((s4_r13 >> b) & 1u) << 2)
                | (int)(((s4_r12 >> b) & 1u) << 1)
                | (int)((s4_de9 >> b) & 1u);
        cur = s4_fwd_step(cfg, cur);
    }
    if (cur) {
        const int b = 31;
        int de10b = (int)((C->dE10 >> b) & 1u);
        int e12l  = (int)((C->E12L >> b) & 1u), e12r = (int)((C->E12R >> b) & 1u);
        int e11l  = (int)((el11 >> b) & 1u),    e11r = (int)((er11 >> b) & 1u);
        int r13b  = (int)((C->RHS_r13_full0 >> b) & 1u);
        int r12b  = (int)((C->RHS_r12 >> b) & 1u);
        int e11_cfg = (e11l << 5) | (e11r << 4);
        uint64_t nxt = 0, m = cur;
        while (m) {
            int st = __builtin_ctzll(m); m &= m - 1ull;
            int ce10 = st >> 5, cr13 = ((st >> 4) & 1) - 1, mr12 = st & 15;
            for (int e10l = 0; e10l < 2; e10l++) {
                int se10 = e10l + de10b + ce10, e10r = se10 & 1, nce10 = se10 >> 1;
                int dch13 = (e12r ? e11r : e10r) - (e12l ? e11l : e10l);
                int de9b = r13b ^ ((dch13 + cr13) & 1);
                int nmr12 = (int)s4_or_eval(LUT_R12_NIB[e11_cfg | (e10l << 3) | (e10r << 2) | (de9b << 1) | r12b], (uint32_t)mr12);
                if (nmr12) nxt |= 1ull << ((nce10 << 5) | (1 << 4) | nmr12);
            }
        }
        cur = nxt;
    }
    if (!cur) { C->s4_fast_fail++; return; }

    C->A7   = el11 + C->K_A7;
    C->K_A6 = S0(C->A9L) + maj32(C->A9L, C->A8L, C->A7) - C->A10L;
    C->a7_31_xor_top = ((int)((C->A7 >> 31) & 1u)) ^ C->top_a9_s0;

    memset(C->reach4, 0, sizeof(C->reach4));
    for (int st = 0; st < 128; st++) if (st & 15) C->reach4[32][st] = 1;
    for (int b = 31; b >= 0; b--) {
        int de10b = (int)((C->dE10 >> b) & 1u);
        int ka6b  = (int)((C->K_A6 >> b) & 1u);
        int e12l  = (int)((C->E12L >> b) & 1u), e12r = (int)((C->E12R >> b) & 1u);
        int e11l  = (int)((el11 >> b) & 1u),    e11r = (int)((er11 >> b) & 1u);
        int r13b  = (int)((C->RHS_r13_full0 >> b) & 1u);
        int r12b  = (int)((C->RHS_r12 >> b) & 1u);
        int de9_lo = (b < 31) ? (int)((C->dE9_lo31 >> b) & 1u) : 0;
        int e11_cfg = (e11l << 5) | (e11r << 4);
        for (int ce10 = 0; ce10 < 2; ce10++) {
            for (int ca6 = 0; ca6 < 2; ca6++) {
                for (int cr13_i = 0; cr13_i < 2; cr13_i++) {
                    int cr13 = cr13_i - 1;
                    for (int mr12 = 1; mr12 < 16; mr12++) {
                        int ok = 0;
                        for (int e10l = 0; e10l < 2 && !ok; e10l++) {
                            int se10 = e10l + de10b + ce10;
                            int e10r = se10 & 1, nce10 = se10 >> 1;
                            int sa6  = e10l + ka6b + ca6;
                            int a6b  = sa6 & 1, nca6 = sa6 >> 1;
                            int dch13 = (e12r ? e11r : e10r) - (e12l ? e11l : e10l);
                            int ncr13, de9b;
                            if (b < 31) {
                                int s13 = dch13 - r13b + cr13;
                                if (s13 & 1) continue;
                                ncr13 = s13 >> 1;
                                if (ncr13 < -1 || ncr13 > 0) continue;
                                de9b = de9_lo;
                            } else {
                                int s13 = dch13 + cr13;
                                de9b = r13b ^ (s13 & 1);
                                if (a6b != (C->a7_31_xor_top ^ de9b)) continue;
                                ncr13 = 0;
                            }
                            int nmr12 = (int)s4_or_eval(LUT_R12_NIB[e11_cfg | (e10l << 3) | (e10r << 2) | (de9b << 1) | r12b], (uint32_t)mr12);
                            if (nmr12 && C->reach4[b + 1][(nce10 << 6) | (nca6 << 5) | ((ncr13 + 1) << 4) | nmr12]) ok = 1;
                        }
                        C->reach4[b][(ce10 << 6) | (ca6 << 5) | (cr13_i << 4) | mr12] = (uint8_t)ok;
                    }
                }
            }
        }
    }
    int init4 = (0 << 6) | (0 << 5) | (1 << 4) | (1 << 1);
    if (!C->reach4[0][init4]) { C->s4_reach_fail++; return; }
    C->s4_dp4_pass++;
    C->cur_el10 = 0;
    dfs_el10(C, 0, 0u, 0u, 0, 0, 0, (1 << 1), 0u);
}

/* ============================================================================
 * STAGE 3 (dfs_el11): EXACT 128-STATE MOORE BISIMULATION OF COUPLED_192
 *   Exact quotient 192 -> 128 states (2 x uint64_t, 1.50x lossless compression;
 *   112 globally reachable!) via c_sum = c_dE10 + c_e10 in {-1, 0, 1, 2}.
 *   Preserves exact accept/reject, exact hw(xE11), AND exact transition counts!
 *   Plus exact backward max-plus tropical pruner max_rem_hw[33][128] (4.125 KB int8).
 * ============================================================================ */

/* Map (det in 0..47, nr in 0..3) -> exact Moore bisimulation state s128 in 0..127:
 *   c_e11 = (s128 >> 6) & 1       in {0, 1}
 *   c_a7  = (s128 >> 5) & 1       in {0, 1}
 *   c_d10 = ((s128 >> 3) & 3) - 2 in {-2, -1, 0, 1}
 *   c_sum = ((s128 >> 1) & 3) - 1 in {-1, 0, 1, 2}   (= c_dE10 + c_e10)
 *   c_r13 = (s128 & 1) - 1        in {-1, 0}
 */
static inline int s128_pack(int c_e11, int c_a7, int c_d10, int c_sum, int c_r13) {
    return (c_e11 << 6) | (c_a7 << 5) | ((c_d10 + 2) << 3) | ((c_sum + 1) << 1) | (c_r13 + 1);
}

static inline int stage3_step_det(const CloserCtx *C, int b, int det, int e11l,
                                  int *out_e11r, int *out_de10b, int *out_det) {
    int c_dE10 = (det % 3) - 1;
    int t = det / 3;
    int c_d10 = (t & 3) - 2;
    int c_a7  = (t >> 2) & 1;
    int c_e11 = (t >> 3) & 1;

    int se = e11l + (int)((C->dE11 >> b) & 1u) + c_e11;
    int e11r = se & 1, nc_e11 = se >> 1;
    int sa7 = e11l + (int)((C->K_A7 >> b) & 1u) + c_a7;
    int a7b = sa7 & 1, nc_a7 = sa7 >> 1;

    int e13l = (int)((C->E13L >> b) & 1u), e13r = (int)((C->E13R >> b) & 1u);
    int e12l = (int)((C->E12L >> b) & 1u), e12r = (int)((C->E12R >> b) & 1u);
    int a9l  = (int)((C->A9L  >> b) & 1u), a9r  = (int)((C->A9R  >> b) & 1u);
    int a8l  = (int)((C->A8L  >> b) & 1u), a8r  = (int)((C->A8R  >> b) & 1u);

    int dch14 = (e13r ? e12r : e11r) - (e13l ? e12l : e11l);
    int dmaj10 = ((a9r & a8r) | ((a9r | a8r) & a7b)) - ((a9l & a8l) | ((a9l | a8l) & a7b));
    int sd10 = dch14 - dmaj10 - (int)((C->RHS_D10 >> b) & 1u) + c_d10;
    if (sd10 & 1) return 0;
    int nc_d10 = ((sd10 + 8) >> 1) - 4; /* exact floor/trunc div for even sd10 in {-4,-2,0,2}, UB-free C99 */
    if (nc_d10 < -2 || nc_d10 > 1) return 0;

    int sdE10 = (int)((C->K_dE10 >> b) & 1u) - dmaj10 + c_dE10;
    int de10b = sdE10 & 1;
    int nc_dE10 = ((sdE10 + 8) >> 1) - 4; /* exact floor division on {-1, 0, 1}, UB-free C99 */

    *out_e11r = e11r;
    *out_de10b = de10b;
    *out_det = ((((nc_e11 << 1) | nc_a7) << 2) | (nc_d10 + 2)) * 3 + (nc_dE10 + 1);
    return 1;
}

/* Exact COUPLED_128 step from state s128 in 0..127 and input e11l in {0, 1}:
 * Returns 4-bit mask over ((nc_sum + 1) << 1) | (nc_r13 + 1)? No, returns exact
 * count of valid transitions (0..2) with packed s128 next states in out_ns[0..1].
 * At b == 31: skips (e10l, r13) coupling exactly matching closer_192.c! */
static inline int stage3_step_128(
    int b, int s128, int e11l,
    int de11b, int ka7b, int e13l, int e12l, int e13r, int e12r,
    int mj_l_and, int mj_l_or, int mj_r_and, int mj_r_or,
    int rhs_d10b, int kde10b, int r13b,
    int *out_xbit, int out_ns[2]
) {
    int c_e11 = (s128 >> 6) & 1;
    int c_a7  = (s128 >> 5) & 1;
    int c_d10 = ((s128 >> 3) & 3) - 2;
    int c_sum = ((s128 >> 1) & 3) - 1;
    int c_r13 = (s128 & 1) - 1;

    int se = e11l + de11b + c_e11;
    int e11r = se & 1, nc_e11 = se >> 1;
    int sa7 = e11l + ka7b + c_a7;
    int a7b = sa7 & 1, nc_a7 = sa7 >> 1;

    int dch14 = (e13r ? e12r : e11r) - (e13l ? e12l : e11l);
    int dmaj10 = (mj_r_and | (mj_r_or & a7b)) - (mj_l_and | (mj_l_or & a7b));
    int sd10 = dch14 - dmaj10 - rhs_d10b + c_d10;
    if (sd10 & 1) return 0;
    int nc_d10 = ((sd10 + 8) >> 1) - 4;
    if (nc_d10 < -2 || nc_d10 > 1) return 0;

    *out_xbit = e11l ^ e11r;
    int base = (nc_e11 << 6) | (nc_a7 << 5) | ((nc_d10 + 2) << 3);

    if (b == 31) {
        /* At b==31 stage3_nr_mask is identity and all b==32 states are accepting
         * (rem_hw == 0, Z_32 == 1.0); c_sum/c_r13 have zero effect at b==32. */
        out_ns[0] = base | (1 << 1) | 1;
        return 1;
    }

    int ksum = kde10b - dmaj10 + c_sum;
    int cnt = 0;
    int dch13_0 = (e12r ? e11r : (ksum & 1)) - (e12l ? e11l : 0);
    int s13_0 = dch13_0 - r13b + c_r13;
    if (!(s13_0 & 1)) {
        int nc_r13 = ((s13_0 + 8) >> 1) - 4;
        if (nc_r13 >= -1 && nc_r13 <= 0) {
            int nc_sum = ((ksum + 8) >> 1) - 4;
            out_ns[cnt++] = base | ((nc_sum + 1) << 1) | (nc_r13 + 1);
        }
    }
    int dch13_1 = (e12r ? e11r : ((ksum + 1) & 1)) - (e12l ? e11l : 1);
    int s13_1 = dch13_1 - r13b + c_r13;
    if (!(s13_1 & 1)) {
        int nc_r13 = ((s13_1 + 8) >> 1) - 4;
        if (nc_r13 >= -1 && nc_r13 <= 0) {
            int nc_sum = ((ksum + 9) >> 1) - 4;
            out_ns[cnt++] = base | ((nc_sum + 1) << 1) | (nc_r13 + 1);
        }
    }
    return cnt;
}

static inline int stage3_128_step_c_sum_mask(
    const CloserCtx *C, int b, int e11l, int e11r, int de10b, int m_nr
) {
    if (b == 31) return m_nr;
    int e12l = (int)((C->E12L >> b) & 1u), e12r = (int)((C->E12R >> b) & 1u);
    int r13b = (int)((C->RHS_r13_full0 >> b) & 1u);
    int nm = 0;
    for (int nr = 0; nr < 4; nr++) {
        if (!((m_nr >> nr) & 1)) continue;
        int ce10 = nr >> 1;
        int cr13 = (nr & 1) - 1;
        for (int e10l = 0; e10l < 2; e10l++) {
            int se10 = e10l + de10b + ce10;
            int e10r = se10 & 1, nce10 = se10 >> 1;
            int dch13 = (e12r ? e11r : e10r) - (e12l ? e11l : e10l);
            int s13 = dch13 - r13b + cr13;
            if (!(s13 & 1)) {
                int ncr13 = ((s13 + 8) >> 1) - 4;
                if (ncr13 >= -1 && ncr13 <= 0)
                    nm |= 1 << ((nce10 << 1) | (ncr13 + 1));
            }
        }
    }
    return nm;
}

/* Pack (ndet, nnr) -> exact s128 index using c_sum = c_dE10 + c_e10! */
static inline int det_nr_to_s128(int det, int nr) {
    int c_dE10 = (det % 3) - 1;
    int t = det / 3;
    int c_d10 = (t & 3) - 2;
    int c_a7  = (t >> 2) & 1;
    int c_e11 = (t >> 3) & 1;
    int c_e10 = nr >> 1;
    int c_r13 = (nr & 1) - 1;
    return s128_pack(c_e11, c_a7, c_d10, c_dE10 + c_e10, c_r13);
}

#ifdef USE_DS1_MASK
static inline uint64_t compute_ok_ds1_05(const CloserCtx *C, uint32_t el11_6, uint32_t er11_6, uint32_t de10_6) {
    uint32_t base_r12_05 = ((C->E12R - C->E12L) - C->dW12) & 63u;
    uint64_t ok_mask = 0ull;
    int cfg_base[6];
    for (int b = 0; b < 6; b++) {
        cfg_base[b] = (int)(((C->E12L >> b) & 1u) << 7)
                    | (int)(((C->E12R >> b) & 1u) << 6)
                    | (int)(((el11_6 >> b) & 1u) << 5)
                    | (int)(((er11_6 >> b) & 1u) << 4)
                    | (int)(((de10_6 >> b) & 1u) << 3)
                    | (int)(((C->RHS_r13_full0 >> b) & 1u) << 2)
                    | (int)((C->dE9_lo31 >> b) & 1u);
    }
    for (uint32_t delta = 0; delta < 64u; delta++) {
        uint32_t rhs12 = (base_r12_05 - delta) & 63u;
        uint64_t cur = 1ull << ((0 << 5) | (1 << 4) | (1 << 1));
        for (int b = 0; b < 6 && cur; b++) {
            int cfg = cfg_base[b] | (int)(((rhs12 >> b) & 1u) << 1);
            cur = s4_fwd_step(cfg, cur);
        }
        if (cur) ok_mask |= (1ull << delta);
    }
    return ok_mask;
}
#endif

static void dfs_el11_strat(CloserCtx *C, int b, uint32_t e11l_acc, uint32_t e11r_acc, uint32_t de10_acc,
                           int det, int m_nr, int hw_so_far, int want_hw, uint64_t ok_ds1_05) {
    if (check_stop(C) || C->cur_el11 >= C->lim_el11_per_w16) return;
    C->s3_dfs_nodes++;
#ifdef USE_DS1_MASK
    if (b == 6) {
        ok_ds1_05 = compute_ok_ds1_05(C, e11l_acc, e11r_acc, de10_acc);
        if (!ok_ds1_05) { C->s3_ds1_b6_kill++; return; }
    } else if (b >= 26 && b <= 31) {
        int k = b - 25;
        uint32_t kmask = (1u << k) - 1u;
        uint32_t s1l = ((e11l_acc >> 6) ^ (e11l_acc >> 11) ^ (e11l_acc >> 25)) & kmask;
        uint32_t s1r = ((e11r_acc >> 6) ^ (e11r_acc >> 11) ^ (e11r_acc >> 25)) & kmask;
        uint32_t dmod = (s1r - s1l) & kmask;
        uint64_t kept = 0ull;
        for (uint32_t d = dmod; d < 64u; d += (1u << k)) {
            if ((ok_ds1_05 >> d) & 1ull) kept |= (1ull << d);
        }
        if (!kept) { C->s3_ds1_hi_kill++; return; }
        ok_ds1_05 = kept;
    }
#else
    (void)ok_ds1_05;
#endif
    if (b == 32) {
        if (hw_so_far == want_hw) {
            uint32_t exact_dE10 = C->dE14 - C->dA10 - (S1(C->E13R) - S1(C->E13L))
                                - (ch32(C->E13R, C->E12R, e11r_acc) - ch32(C->E13L, C->E12L, e11l_acc));
            if (de10_acc != exact_dE10) C->s3_de10_assert_fail++;
            C->s3_leaves++;
            C->cur_el11++;
            run_stage4(C, e11l_acc, e11r_acc);
        }
        return;
    }
    int ord[2] = {0, 1}, e11r_v[2], de10_v[2], ndet_v[2], nm_v[2], ok_v[2], score_v[2];
    const int8_t *rmax = C->max_rem_hw[b + 1];
    const int8_t *rmin = C->min_rem_hw[b + 1];
    for (int bit = 0; bit < 2; bit++) {
        ok_v[bit] = stage3_step_det(C, b, det, bit, &e11r_v[bit], &de10_v[bit], &ndet_v[bit]);
        if (ok_v[bit]) {
            nm_v[bit] = stage3_128_step_c_sum_mask(C, b, bit, e11r_v[bit], de10_v[bit], m_nr);
            if (!nm_v[bit]) { ok_v[bit] = 0; continue; }
            int c_dE10 = (ndet_v[bit] % 3) - 1;
            int t = ndet_v[bit] / 3;
            int base128 = ((t >> 3) << 6) | (((t >> 2) & 1) << 5) | ((t & 3) << 3);
            int vmax = -1, vmin = 127;
            for (int nr = 0; nr < 4; nr++) {
                if (!((nm_v[bit] >> nr) & 1)) continue;
                int s128 = base128 | ((c_dE10 + (nr >> 1) + 1) << 1) | (nr & 1);
                int vm = rmax[s128];
                int vn = rmin[s128];
                if (vm > vmax) vmax = vm;
                if (vn < vmin) vmin = vn;
            }
            int nhw = hw_so_far + (bit ^ e11r_v[bit]);
#ifdef DISABLE_TROP_PRUNE
            (void)nhw;
            if (vmax < 0) ok_v[bit] = 0;
            else score_v[bit] = (bit ^ e11r_v[bit]) * 64 + vmax;
#else
            if (vmax < 0 || nhw + vmax < want_hw || nhw + vmin > want_hw) {
                if (vmax >= 0) C->s3_trop_prunes++;
                ok_v[bit] = 0;
            } else {
                score_v[bit] = (bit ^ e11r_v[bit]) * 64 + vmax;
            }
#endif
        }
    }
    if (ok_v[1] && (!ok_v[0] || score_v[1] > score_v[0])) { ord[0] = 1; ord[1] = 0; }
    for (int i = 0; i < 2; i++) {
        int bit = ord[i];
        if (!ok_v[bit]) continue;
        dfs_el11_strat(C, b + 1,
                       e11l_acc | ((uint32_t)bit << b),
                       e11r_acc | ((uint32_t)e11r_v[bit] << b),
                       de10_acc | ((uint32_t)de10_v[bit] << b),
                       ndet_v[bit], nm_v[bit], hw_so_far + (bit ^ e11r_v[bit]), want_hw, ok_ds1_05);
        if (check_stop(C) || C->cur_el11 >= C->lim_el11_per_w16) return;
    }
}

static void run_stage3(CloserCtx *C, uint32_t w16l, uint32_t e12l, uint32_t e12r, uint32_t a8l) {
    C->s3_calls++;
    uint32_t a8r = a8l ^ H32;
    uint32_t dE11 = 0u - (C->dS0_A10 + (maj32(C->A10R, C->A9R, a8r) - maj32(C->A10L, C->A9L, a8l)));
    int is_odd = (int)(dE11 & 1u);
    if (C->require_odd_de11 && !is_odd) {
        C->s3_even_skip++;
        return;
    }

    C->W16L = w16l; C->W16R = w16l ^ 0x11002000u;
    C->E12L = e12l; C->E12R = e12r;
    C->A8L  = a8l;  C->A8R  = a8r;
    C->dE11 = dE11;
    C->dW11 = 0u - (s1(C->W16R) - s1(C->W16L));
    C->s1_w16L = s1(C->W16L);

    C->K_A7 = S0(C->A10L) + maj32(C->A10L, C->A9L, C->A8L) - C->A11L;
    C->RHS_D10 = C->dE14 - 2u * C->dA10 - (S1(C->E13R) - S1(C->E13L)) + (S0(C->A9R) - S0(C->A9L));
    C->K_dE10 = C->dA10 - (S0(C->A9R) - S0(C->A9L));
    uint32_t diff_a9_s0 = (C->A9R - C->A9L) - (S0(C->A8R) - S0(C->A8L));
    C->dE9_lo31 = diff_a9_s0 & 0x7fffffffu;
    C->top_a9_s0 = (int)((diff_a9_s0 >> 31) & 1u);
    C->base9_full = (C->E13R - C->E13L) - (C->A9R - C->A9L) - (S1(e12r) - S1(e12l));
    C->RHS_r13_full0 = C->base9_full - C->dE9_lo31;

    /* Precompute per-bit maj masks once per run_stage3 call */
    const uint32_t mj_la = C->A9L & C->A8L, mj_lo = C->A9L | C->A8L;
    const uint32_t mj_ra = C->A9R & C->A8R, mj_ro = C->A9R | C->A8R;

#if USE_R13_PREFILTER
    /* Optional 1-register uint32_t exact 16-byte R13 prefilter (disabled by default: COUPLED_128 is faster!) */
    {
        uint32_t fc = 1u << 5; /* ce11=0, ca7=0, cd10_i=2, cr13_i=1 */
        for (int b = 0; b < 32 && fc; b++) {
            uint32_t de11_b = (dE11 >> b) & 1u;
            uint32_t ka7_b  = (C->K_A7 >> b) & 1u;
            uint32_t e13l_b = (C->E13L >> b) & 1u, e13r_b = (C->E13R >> b) & 1u;
            uint32_t e12l_b = (e12l >> b) & 1u, e12r_b = (e12r >> b) & 1u;
            uint32_t a9l_b  = (C->A9L >> b) & 1u, a9r_b = (C->A9R >> b) & 1u;
            uint32_t a8l_b  = (a8l >> b) & 1u, a8r_b = (a8r >> b) & 1u;
            uint32_t rhs_b  = (C->RHS_D10 >> b) & 1u;
            uint32_t r13_b  = (C->RHS_r13_full0 >> b) & 1u;
            uint32_t r13_pref = (e12l_b << 4) | (e12r_b << 3) | r13_b;
            uint32_t mjl_and = a9l_b & a8l_b, mjl_or = a9l_b | a8l_b;
            uint32_t mjr_and = a9r_b & a8r_b, mjr_or = a9r_b | a8r_b;
            uint32_t nf = 0u;
            for (uint32_t ce11 = 0; ce11 < 2; ce11++) {
                for (uint32_t e11l = 0; e11l < 2; e11l++) {
                    uint32_t se = e11l + ce11 + de11_b, e11r = se & 1u, nce11 = se >> 1;
                    uint32_t ch14l = e13l_b ? e12l_b : e11l;
                    uint32_t ch14r = e13r_b ? e12r_b : e11r;
                    uint32_t p5 = r13_pref | (e11l << 2) | (e11r << 1);
                    uint32_t nm0 = (b < 31) ? (((R13_NM0_B0 >> p5) & 1u) | (((R13_NM0_B1 >> p5) & 1u) << 1)) : 1u;
                    uint32_t nm1 = (b < 31) ? (((R13_NM1_B0 >> p5) & 1u) | (((R13_NM1_B1 >> p5) & 1u) << 1)) : 2u;
                    uint32_t b_base = (4u + ch14r) - ch14l - rhs_b;
                    for (uint32_t ca7 = 0; ca7 < 2; ca7++) {
                        uint32_t m8 = (fc >> ((ce11 << 4) | (ca7 << 3))) & 0xffu;
                        if (!m8) continue;
                        uint32_t sa7 = e11l + ca7 + ka7_b, a7b = sa7 & 1u, nca7 = sa7 >> 1;
                        uint32_t mjl = mjl_and | (mjl_or & a7b);
                        uint32_t mjr = mjr_and | (mjr_or & a7b);
                        uint32_t b_u4 = b_base + mjl - mjr;
                        uint32_t odd = b_u4 & 1u;
                        uint32_t nj_lo = ((b_u4 + odd) >> 1) - 1u;
                        uint32_t m8_s = m8 >> (odd << 1);
                        uint32_t m8_d = ((m8_s & 0x03u) | ((m8_s >> 2) & 0x0cu)) << (nj_lo << 1);
                        uint32_t m8_out = ((m8_d & 0x55u) * nm0) | (((m8_d >> 1) & 0x55u) * nm1);
                        nf |= (m8_out << ((nce11 << 4) | (nca7 << 3)));
                    }
                }
            }
            fc = nf;
        }
        if (!fc) { C->s3_r13_kill++; C->s3_unsat++; return; }
    }
#endif

    /* Forward 128-state (2 x uint64_t, EXACT Moore quotient!) bitset reachability */
    const int init_det = 7; /* c_e11=0, c_a7=0, c_d10=0, c_dE10=0 */
    const int init_nr  = 1; /* c_e10=0, c_r13=0 */
    const int init128  = s128_pack(0, 0, 0, 0, 0); /* 19 */
    uint64_t fwd_mask[33][2];
    uint64_t f0 = (1ull << init128), f1 = 0ull;
    fwd_mask[0][0] = f0; fwd_mask[0][1] = f1;

    for (int b = 0; b < 32; b++) {
        int de11b   = (int)((dE11 >> b) & 1u);
        int ka7b    = (int)((C->K_A7 >> b) & 1u);
        int e13l    = (int)((C->E13L >> b) & 1u), e13r = (int)((C->E13R >> b) & 1u);
        int e12l_b  = (int)((C->E12L >> b) & 1u), e12r_b = (int)((C->E12R >> b) & 1u);
        int mla     = (int)((mj_la >> b) & 1u),   mlo  = (int)((mj_lo >> b) & 1u);
        int mra     = (int)((mj_ra >> b) & 1u),   mro  = (int)((mj_ro >> b) & 1u);
        int rhs_d10 = (int)((C->RHS_D10 >> b) & 1u);
        int kde10   = (int)((C->K_dE10 >> b) & 1u);
        int r13b    = (int)((C->RHS_r13_full0 >> b) & 1u);

        uint64_t n0 = 0ull, n1 = 0ull;
        uint64_t m = f0;
        while (m) {
            int s = __builtin_ctzll(m);
            m &= m - 1ull;
            int xbit, ns[2];
            int k0 = stage3_step_128(b, s, 0, de11b, ka7b, e13l, e12l_b, e13r, e12r_b,
                                     mla, mlo, mra, mro, rhs_d10, kde10, r13b, &xbit, ns);
            for (int j = 0; j < k0; j++) {
                if (ns[j] < 64) n0 |= 1ull << ns[j]; else n1 |= 1ull << (ns[j] - 64);
            }
            int k1 = stage3_step_128(b, s, 1, de11b, ka7b, e13l, e12l_b, e13r, e12r_b,
                                     mla, mlo, mra, mro, rhs_d10, kde10, r13b, &xbit, ns);
            for (int j = 0; j < k1; j++) {
                if (ns[j] < 64) n0 |= 1ull << ns[j]; else n1 |= 1ull << (ns[j] - 64);
            }
        }
        m = f1;
        while (m) {
            int s = 64 + __builtin_ctzll(m);
            m &= m - 1ull;
            int xbit, ns[2];
            int k0 = stage3_step_128(b, s, 0, de11b, ka7b, e13l, e12l_b, e13r, e12r_b,
                                     mla, mlo, mra, mro, rhs_d10, kde10, r13b, &xbit, ns);
            for (int j = 0; j < k0; j++) {
                if (ns[j] < 64) n0 |= 1ull << ns[j]; else n1 |= 1ull << (ns[j] - 64);
            }
            int k1 = stage3_step_128(b, s, 1, de11b, ka7b, e13l, e12l_b, e13r, e12r_b,
                                     mla, mlo, mra, mro, rhs_d10, kde10, r13b, &xbit, ns);
            for (int j = 0; j < k1; j++) {
                if (ns[j] < 64) n0 |= 1ull << ns[j]; else n1 |= 1ull << (ns[j] - 64);
            }
        }
        f0 = n0; f1 = n1;
        fwd_mask[b + 1][0] = f0; fwd_mask[b + 1][1] = f1;
        if (!(f0 | f1)) { C->s3_unsat++; return; }
    }

    /* Sparse exact backward Max-Plus & Min-Plus Tropical DP ONLY over forward-reachable 128 states! */
    for (int st = 0; st < 128; st++) {
        C->max_rem_hw[32][st] = 0;
        C->min_rem_hw[32][st] = 0;
    }
    for (int b = 31; b >= 0; b--) {
        int de11b   = (int)((dE11 >> b) & 1u);
        int ka7b    = (int)((C->K_A7 >> b) & 1u);
        int e13l    = (int)((C->E13L >> b) & 1u), e13r = (int)((C->E13R >> b) & 1u);
        int e12l_b  = (int)((C->E12L >> b) & 1u), e12r_b = (int)((C->E12R >> b) & 1u);
        int mla     = (int)((mj_la >> b) & 1u),   mlo  = (int)((mj_lo >> b) & 1u);
        int mra     = (int)((mj_ra >> b) & 1u),   mro  = (int)((mj_ro >> b) & 1u);
        int rhs_d10 = (int)((C->RHS_D10 >> b) & 1u);
        int kde10   = (int)((C->K_dE10 >> b) & 1u);
        int r13b    = (int)((C->RHS_r13_full0 >> b) & 1u);
        int8_t *nxt_max = C->max_rem_hw[b + 1];
        int8_t *nxt_min = C->min_rem_hw[b + 1];
        int8_t *cur_max = C->max_rem_hw[b];
        int8_t *cur_min = C->min_rem_hw[b];
        memset(cur_max, -1, 128);
        memset(cur_min, 127, 128);
        for (int w = 0; w < 2; w++) {
            uint64_t m = fwd_mask[b][w];
            while (m) {
                int s = (w << 6) | __builtin_ctzll(m);
                m &= m - 1ull;
                int best_max = -1, best_min = 127;
                for (int bit = 0; bit < 2; bit++) {
                    int xbit, ns[2];
                    int k = stage3_step_128(b, s, bit, de11b, ka7b, e13l, e12l_b, e13r, e12r_b,
                                            mla, mlo, mra, mro, rhs_d10, kde10, r13b, &xbit, ns);
                    for (int j = 0; j < k; j++) {
                        int nst = ns[j];
                        int vm = nxt_max[nst];
                        if (vm >= 0 && vm + xbit > best_max) best_max = vm + xbit;
                        int vn = nxt_min[nst];
                        if (vn < 127 && vn + xbit < best_min) best_min = vn + xbit;
                    }
                }
                cur_max[s] = (int8_t)best_max;
                cur_min[s] = (int8_t)best_min;
            }
        }
    }

    int max_hw = C->max_rem_hw[0][init128];
    if (max_hw < 0) { C->s3_unsat++; return; }
    if (max_hw > C->max_hw_e11_seen) C->max_hw_e11_seen = max_hw;
    if (is_odd && max_hw > C->max_hw_e11_odd_seen) C->max_hw_e11_odd_seen = max_hw;
    if (max_hw >= 20 && is_odd) {
        C->s3_ge20_w16++;
        record_uniq_ge20(C, C->W17L, C->EL14, C->W16L);
    }
    if (max_hw < C->min_he11) { C->s3_skipped_lt_min++; return; }

    C->cur_el11 = 0;
    for (int want_hw = max_hw; want_hw >= C->min_he11; want_hw--) {
        if (want_hw < C->min_rem_hw[0][init128]) break;
        dfs_el11_strat(C, 0, 0u, 0u, 0u, init_det, 1 << init_nr, 0, want_hw, ~0ull);
        if (check_stop(C) || C->cur_el11 >= C->lim_el11_per_w16) break;
    }
}


/* ============================================================================
 * FUSED S2 <-> S3-DET CAUSAL PREFIX PRUNING (v6: H64)
 *   - Default FUSE_S3DET_MODE == 16: H48 exact Moore quotient of 48-state
 *     stage3_step_det (c_dE10 drops out since nc_dE10 in {-1,0,1} never fails!)
 *     State s16 = (c_e11 << 3) | (c_a7 << 2) | (c_d10 + 2) in uint16_t.
 *   - Optional FUSE_S3DET_MODE == 48: exact 48-state uint64_t (parity check).
 *   - Incremental causal carries for dE11 and K_A7 (no 32-bit maj32 per node!).
 *   - Optional FUSE_ODD_B0: prune even dE11 at b==0 when require_odd_de11=1.
 * ============================================================================ */
#if FUSE_S3DET
static inline void s2_fuse_prep(CloserCtx *C) {
    C->f_rhs_d10 = C->dE14 - 2u * C->dA10 - (S1(C->E13R) - S1(C->E13L)) + (S0(C->A9R) - S0(C->A9L));
    C->f_k_de10  = C->dA10 - (S0(C->A9R) - S0(C->A9L));
    C->f_ka7c    = S0(C->A10L) - C->A11L;
    C->f_neg_ds0 = 0u - C->dS0_A10;
}

#if FUSE_S3DET_MODE == 16
#define FUSE_MASK_T uint16_t
#define FUSE_INIT_MASK ((uint16_t)(1u << 2)) /* c_e11=0, c_a7=0, c_d10=0 */

static inline uint16_t s2_det16_step(
    uint16_t dcur,
    int dE11b, int KA7b,
    int e13l, int e12l, int e13r, int e12r,
    int a9l, int a8l, int a9r, int a8r,
    int rhs10b
) {
    uint32_t dnx = 0u;
    int mla = a9l & a8l, mlo = a9l | a8l;
    int mra = a9r & a8r, mro = a9r | a8r;
    int ch14l_e0 = e13l ? e12l : 0;
    int ch14l_e1 = e13l ? e12l : 1;
    int ch14r_e0 = e13r ? e12r : 0;
    int ch14r_e1 = e13r ? e12r : 1;

    for (int i = 0; i < 4; i++) {
        uint32_t m4 = ((uint32_t)dcur >> (i << 2)) & 0xfu;
        if (!m4) continue;
        int c_e11 = i >> 1;
        int c_a7  = i & 1;

        /* e11l = 0 */
        {
            int se = dE11b + c_e11;
            int e11r = se & 1, nc_e11 = se >> 1;
            int sa7 = KA7b + c_a7;
            int a7b = sa7 & 1, nc_a7 = sa7 >> 1;
            int dch14 = (e11r ? ch14r_e1 : ch14r_e0) - ch14l_e0;
            int dmaj10 = (mra | (mro & a7b)) - (mla | (mlo & a7b));
            int delta = dch14 - dmaj10 - rhs10b; /* in {-3..2} */
            int odd = (delta + 4) & 1;
            int sh  = (delta + 3) >> 1;
            uint32_t t = (m4 >> odd) & 0x5u;
            uint32_t out4 = ((t | (t >> 1)) & 3u) << sh;
            dnx |= out4 << ((nc_e11 << 3) | (nc_a7 << 2));
        }
        /* e11l = 1 */
        {
            int se = 1 + dE11b + c_e11;
            int e11r = se & 1, nc_e11 = se >> 1;
            int sa7 = 1 + KA7b + c_a7;
            int a7b = sa7 & 1, nc_a7 = sa7 >> 1;
            int dch14 = (e11r ? ch14r_e1 : ch14r_e0) - ch14l_e1;
            int dmaj10 = (mra | (mro & a7b)) - (mla | (mlo & a7b));
            int delta = dch14 - dmaj10 - rhs10b; /* in {-3..2} */
            int odd = (delta + 4) & 1;
            int sh  = (delta + 3) >> 1;
            uint32_t t = (m4 >> odd) & 0x5u;
            uint32_t out4 = ((t | (t >> 1)) & 3u) << sh;
            dnx |= out4 << ((nc_e11 << 3) | (nc_a7 << 2));
        }
    }
    return (uint16_t)dnx;
}

#elif FUSE_S3DET_MODE == 48
#define FUSE_MASK_T uint64_t
#define FUSE_INIT_MASK (1ull << 7) /* c_e11=0, c_a7=0, c_d10=0, c_dE10=0 */

static inline int s2_det48_step_bits(
    int det, int e11l, int dE11b, int KA7b,
    int e13l, int e13r, int e12l, int e12r,
    int a9l, int a9r, int a8l, int a8r,
    int rhs10b, int kde10b, int *out_ndet
) {
    int c_dE10 = (det % 3) - 1;
    int t = det / 3;
    int c_d10 = (t & 3) - 2;
    int c_a7  = (t >> 2) & 1;
    int c_e11 = (t >> 3) & 1;
    int se = e11l + dE11b + c_e11;
    int e11r = se & 1, nc_e11 = se >> 1;
    int sa7 = e11l + KA7b + c_a7;
    int a7b = sa7 & 1, nc_a7 = sa7 >> 1;
    int dch14 = (e13r ? e12r : e11r) - (e13l ? e12l : e11l);
    int dmaj10 = ((a9r & a8r) | ((a9r | a8r) & a7b)) - ((a9l & a8l) | ((a9l | a8l) & a7b));
    int sd10 = dch14 - dmaj10 - rhs10b + c_d10;
    if (sd10 & 1) return 0;
    int nc_d10 = ((sd10 + 8) >> 1) - 4;
    if (nc_d10 < -2 || nc_d10 > 1) return 0;
    int sdE10 = kde10b - dmaj10 + c_dE10;
    int nc_dE10 = ((sdE10 + 8) >> 1) - 4;
    *out_ndet = ((((nc_e11 << 1) | nc_a7) << 2) | (nc_d10 + 2)) * 3 + (nc_dE10 + 1);
    return 1;
}
#else
#error "FUSE_S3DET_MODE must be 16 or 48"
#endif

#define FUSE_ARGS , FUSE_MASK_T dcur, int c_de11, int c_ka7
#define FUSE_INIT_ARGS , FUSE_INIT_MASK, 1, 0
#define FUSE_PREP(C) s2_fuse_prep(C)
#else
#define FUSE_ARGS
#define FUSE_INIT_ARGS
#define FUSE_PREP(C) ((void)0)
#endif

/* ============================================================================
 * STAGE 2 (dfs_w16l)
 * ============================================================================ */
static void dfs_w16l(CloserCtx *C, int b, uint32_t w16l_acc, uint32_t e12l_acc, uint32_t e12r_acc, uint32_t a8l_acc,
                     int c_a8l, int c_e12l, int c_e12r, int c_d11, int he12 FUSE_ARGS) {
    if (check_stop(C) || C->s2_leaves >= C->lim_s2_leaves) return;
    C->s2_nodes++;
    if (b == 32) {
        C->s2_leaves++;
        run_stage3(C, w16l_acc, e12l_acc, e12r_acc, a8l_acc);
        return;
    }
    int v8lb  = (int)((C->V8L  >> b) & 1u);
    int u12lb = (int)((C->U12L >> b) & 1u), u12rb = (int)((C->U12R >> b) & 1u);
    int a10lb = (int)((C->A10L >> b) & 1u), a10rb = (int)((C->A10R >> b) & 1u);
    int a9lb  = (int)((C->A9L  >> b) & 1u), a9rb  = (int)((C->A9R  >> b) & 1u);
    int e14lb = (int)((C->EL14 >> b) & 1u), e14rb = (int)((C->ER14 >> b) & 1u);
    int e13lb = (int)((C->E13L >> b) & 1u), e13rb = (int)((C->E13R >> b) & 1u);
    int rhsb  = (int)((C->RHS_D11 >> b) & 1u);

    int is_fix = (b == 13 || b == 24 || b == 28);
    int w_lo = is_fix ? (int)((C->w16_fix_val >> b) & 1u) : 0;
    int w_hi = is_fix ? w_lo : 1;

    for (int w16l = w_lo; w16l <= w_hi; w16l++) {
        int w16r = w16l ^ is_fix;
        int sa8 = v8lb + (1 - w16l) + c_a8l;
        int a8l = sa8 & 1, nc_a8l = sa8 >> 1;
        int a8r = a8l ^ (b == 31 ? 1 : 0);

        int se12l = u12lb + (1 - w16l) + c_e12l;
        int e12l = se12l & 1, nc_e12l = se12l >> 1;
        int se12r = u12rb + (1 - w16r) + c_e12r;
        int e12r = se12r & 1, nc_e12r = se12r >> 1;

        int nhe12 = he12 + (e12l ^ e12r);
        if (nhe12 > C->max_he12) continue;

        int mjl = (a10lb & a9lb) | ((a10lb | a9lb) & a8l);
        int mjr = (a10rb & a9rb) | ((a10rb | a9rb) & a8r);
        int sd = (mjr - mjl) - ((e14rb ? e13rb : e12r) - (e14lb ? e13lb : e12l)) - rhsb + c_d11;
        if (sd & 1) continue;
        int nc_d11 = sd >> 1;

        uint32_t nw16 = w16l_acc | ((uint32_t)w16l << b);
        uint32_t na8  = a8l_acc  | ((uint32_t)a8l  << b);

        if (b == 11) {
            if ((((nw16 >> 0) ^ (nw16 >> 11) ^ (C->w16_fix_val >> 28)) & 1u) != 0u) continue;
        } else if (b == 20) {
            if ((((C->w16_fix_val >> 24) ^ (nw16 >> 3) ^ (nw16 >> 20)) & 1u) != 1u) continue;
            if ((((na8 >> 8) ^ (na8 >> 10) ^ (na8 >> 19) ^ (na8 >> 20)) & 1u) !=
                (uint32_t)(((C->s0_a8_req >> 1) & 1) ^ ((C->s0_a8_req >> 2) & 1))) continue;
        } else if (b == 22) {
            if ((((na8 >> 10) ^ (na8 >> 11) ^ (na8 >> 19) ^ (na8 >> 22)) & 1u) !=
                (uint32_t)((C->s0_a8_req & 1) ^ ((C->s0_a8_req >> 2) & 1))) continue;
        } else if (b == 24) {
            if ((((nw16 >> 24) ^ (nw16 >> 3) ^ (nw16 >> 20)) & 1u) != 1u) continue;
        } else if (b == 28) {
            if ((((nw16 >> 0) ^ (nw16 >> 11) ^ (nw16 >> 28)) & 1u) != 0u) continue;
        } else if (b == 30) {
            if ((((nw16 >> 2) ^ (nw16 >> 13) ^ (nw16 >> 30)) & 1u) != 1u) continue;
        } else if (b == 31) {
            if ((((na8 >> 11) ^ (na8 >> 22) ^ (na8 >> 31)) & 1u) != (uint32_t)(C->s0_a8_req & 1)) continue;
            if ((((na8 >> 20) ^ (na8 >> 31) ^ (na8 >> 8))  & 1u) != (uint32_t)((C->s0_a8_req >> 1) & 1)) continue;
            if ((((na8 >> 31) ^ (na8 >> 10) ^ (na8 >> 19)) & 1u) != (uint32_t)((C->s0_a8_req >> 2) & 1)) continue;
        }

#if FUSE_S3DET
        int s_de11 = (int)((C->f_neg_ds0 >> b) & 1u) + mjl + (mjr ^ 1) + c_de11;
        int dE11b  = s_de11 & 1;
        int nc_de11 = s_de11 >> 1;
#if FUSE_ODD_B0
        if (b == 0 && C->require_odd_de11 && !dE11b) { C->s2_odd_pruned++; continue; }
#endif
        int s_ka7 = (int)((C->f_ka7c >> b) & 1u) + mjl + c_ka7;
        int KA7b  = s_ka7 & 1;
        int nc_ka7 = s_ka7 >> 1;
        int rhs10b = (int)((C->f_rhs_d10 >> b) & 1u);
#if FUSE_S3DET_MODE == 16
        uint16_t dnx = s2_det16_step(dcur, dE11b, KA7b, e13lb, e12l, e13rb, e12r, a9lb, a8l, a9rb, a8r, rhs10b);
#else
        int kde10b = (int)((C->f_k_de10 >> b) & 1u);
        uint64_t dnx = 0ull;
        uint64_t dm = dcur;
        while (dm) {
            int det = __builtin_ctzll(dm);
            dm &= dm - 1ull;
            int ndet;
            if (s2_det48_step_bits(det, 0, dE11b, KA7b, e13lb, e13rb, e12l, e12r, a9lb, a9rb, a8l, a8r, rhs10b, kde10b, &ndet))
                dnx |= 1ull << ndet;
            if (s2_det48_step_bits(det, 1, dE11b, KA7b, e13lb, e13rb, e12l, e12r, a9lb, a9rb, a8l, a8r, rhs10b, kde10b, &ndet))
                dnx |= 1ull << ndet;
        }
#endif
        if (!dnx) { C->s2_fuse_pruned++; continue; }
#endif
        dfs_w16l(C, b + 1, nw16,
                 e12l_acc | ((uint32_t)e12l << b),
                 e12r_acc | ((uint32_t)e12r << b),
                 na8, nc_a8l, nc_e12l, nc_e12r, nc_d11, nhe12
#if FUSE_S3DET
                 , dnx, nc_de11, nc_ka7
#endif
                 );
        if (check_stop(C) || C->s2_leaves >= C->lim_s2_leaves) return;
    }
}

/* ============================================================================
 * STAGE 1 (dfs_el14)
 * ============================================================================ */
static void dfs_el14(
    CloserCtx *C, int b, uint32_t e14l_acc,
    int c_e14, int c_a10l, int c_a10r, int c_e13l, int c_e13r,
    int c_a9l, int c_a9r, int c_z, int cone_m,
    int c_u12l, int c_u12r, int c_v8l, int c_v8r,
    uint32_t a10l_acc, uint32_t a10r_acc, uint32_t e13l_acc, uint32_t e13r_acc,
    uint32_t a9l_acc, uint32_t a9r_acc, uint32_t u12l_acc, uint32_t u12r_acc,
    uint32_t v8r_acc
) {
    if (check_stop(C) || C->s1_leaves >= C->lim_s1_leaves) return;
    C->s1_nodes++;
    if (b == 32) {
        uint32_t z31 = (a9r_acc - a9l_acc - C->dW16) & 0x7fffffffu;
        int m6 = decode_cone6(z31);
        if (m6 < 0) return;
        uint32_t dE12 = u12r_acc - u12l_acc - C->dW16;
        if (min_hw_delta(dE12) > C->max_he12) return;

        C->s1_leaves++;
        C->EL14 = e14l_acc; C->ER14 = e14l_acc + C->dE14;
        C->A10L = a10l_acc; C->A10R = a10r_acc;
        C->E13L = e13l_acc; C->E13R = e13r_acc;
        C->A9L  = a9l_acc;  C->A9R  = a9r_acc;
        C->U12L = u12l_acc; C->U12R = u12r_acc;
        C->V8R  = v8r_acc;  C->V8L  = v8r_acc - C->dW16 - H32;
        C->s0_a8_req = m6 & 7;
        C->s1_e8_req = (m6 >> 3) & 7;
        C->dA10 = a10r_acc - a10l_acc;
        C->dS0_A10 = S0(a10r_acc) - S0(a10l_acc);
        C->dS1_E14 = S1(C->ER14) - S1(C->EL14);
        C->RHS_D11 = 0u - (C->dE15 + C->dS0_A10 - C->dS1_E14);

        FUSE_PREP(C);
        dfs_w16l(C, 0, 0u, 0u, 0u, 0u, 1, 1, 1, 0, 0 FUSE_INIT_ARGS);
        return;
    }

    int de14_b  = (int)((C->dE14   >> b) & 1u);
    int c10l_b  = (int)((C->c10L   >> b) & 1u), c10r_b  = (int)((C->c10R   >> b) & 1u);
    int e16l_b  = (int)((C->EL16   >> b) & 1u), e16r_b  = (int)((C->ER16   >> b) & 1u);
    int e15l_b  = (int)((C->EL15   >> b) & 1u), e15r_b  = (int)((C->ER15   >> b) & 1u);
    int a12l_b  = (int)((C->A12L   >> b) & 1u), a12r_b  = (int)((C->A12R   >> b) & 1u);
    int a11l_b  = (int)((C->A11L   >> b) & 1u), a11r_b  = (int)((C->A11R   >> b) & 1u);
    int ke13l_b = (int)((C->K_E13L >> b) & 1u), ke13r_b = (int)((C->K_E13R >> b) & 1u);
    int ka9l_b  = (int)((C->K_A9L  >> b) & 1u), ka9r_b  = (int)((C->K_A9R  >> b) & 1u);
    int ku12l_b = (int)((C->K_U12L >> b) & 1u), ku12r_b = (int)((C->K_U12R >> b) & 1u);
    int kv8la_b = (int)((C->K_V8L_adj >> b) & 1u), kv8r_b = (int)((C->K_V8R >> b) & 1u);
    int dw16_b  = (int)((C->dW16   >> b) & 1u);
    int is_cone = (int)((CONE6_MASK >> b) & 1u);

    for (int e14l_b = 0; e14l_b < 2; e14l_b++) {
        int se = e14l_b + de14_b + c_e14, e14r_b = se & 1, nc_e14 = se >> 1;
        int sl = e14l_b + c10l_b + c_a10l, a10l_b = sl & 1, nc_a10l = sl >> 1;
        int sr = e14r_b + c10r_b + c_a10r, a10r_b = sr & 1, nc_a10r = sr >> 1;

        int chl16 = e16l_b ? e15l_b : e14l_b, chr16 = e16r_b ? e15r_b : e14r_b;
        int se13l = ke13l_b + (1 - chl16) + c_e13l, e13l_b = se13l & 1, nc_e13l = se13l >> 1;
        int se13r = ke13r_b + (1 - chr16) + c_e13r, e13r_b = se13r & 1, nc_e13r = se13r >> 1;

        int mjl12 = (a12l_b & a11l_b) | ((a12l_b | a11l_b) & a10l_b);
        int mjr12 = (a12r_b & a11r_b) | ((a12r_b | a11r_b) & a10r_b);
        int sa9l = ka9l_b + e13l_b + mjl12 + c_a9l, a9l_b = sa9l & 1, nc_a9l = sa9l >> 1;
        int sa9r = ka9r_b + e13r_b + mjr12 + c_a9r, a9r_b = sa9r & 1, nc_a9r = sa9r >> 1;

        int sz = a9r_b + (1 - a9l_b) + (1 - dw16_b) + c_z;
        int zb = sz & 1, nc_z = sz >> 1;

        int ncone_m = cone_m;
        if (b < 31) {
            ncone_m = 0;
            for (int ci = 0; ci < 3; ci++) {
                if (!((cone_m >> ci) & 1)) continue;
                int cval = ci - 1;
                if (is_cone) {
                    int v1 = zb - 1 + cval;
                    if (!(v1 & 1)) { int nc = v1 >> 1; if (nc >= -1 && nc <= 1) ncone_m |= 1 << (nc + 1); }
                    int v2 = zb + 1 + cval;
                    if (!(v2 & 1)) { int nc = v2 >> 1; if (nc >= -1 && nc <= 1) ncone_m |= 1 << (nc + 1); }
                } else {
                    int v0 = zb + cval;
                    if (!(v0 & 1)) { int nc = v0 >> 1; if (nc >= -1 && nc <= 1) ncone_m |= 1 << (nc + 1); }
                }
            }
            if (!ncone_m) continue;
        }

        int chl15 = e15l_b ? e14l_b : e13l_b, chr15 = e15r_b ? e14r_b : e13r_b;
        int su12l = ku12l_b + (1 - chl15) + c_u12l, u12l_b = su12l & 1, nc_u12l = su12l >> 1;
        int su12r = ku12r_b + (1 - chr15) + c_u12r, u12r_b = su12r & 1, nc_u12r = su12r >> 1;

        int mjl11 = (a11l_b & a10l_b) | ((a11l_b | a10l_b) & a9l_b);
        int mjr11 = (a11r_b & a10r_b) | ((a11r_b | a10r_b) & a9r_b);
        int sv8l = kv8la_b + u12l_b + mjl11 + c_v8l, v8la_b = sv8l & 1, nc_v8l = sv8l >> 1;
        int sv8r = kv8r_b  + u12r_b + mjr11 + c_v8r, v8r_b  = sv8r & 1, nc_v8r = sv8r >> 1;

        if (v8la_b != v8r_b) continue;

        dfs_el14(C, b + 1, e14l_acc | ((uint32_t)e14l_b << b),
                 nc_e14, nc_a10l, nc_a10r, nc_e13l, nc_e13r,
                 nc_a9l, nc_a9r, nc_z, ncone_m,
                 nc_u12l, nc_u12r, nc_v8l, nc_v8r,
                 a10l_acc | ((uint32_t)a10l_b << b), a10r_acc | ((uint32_t)a10r_b << b),
                 e13l_acc | ((uint32_t)e13l_b << b), e13r_acc | ((uint32_t)e13r_b << b),
                 a9l_acc  | ((uint32_t)a9l_b  << b), a9r_acc  | ((uint32_t)a9r_b  << b),
                 u12l_acc | ((uint32_t)u12l_b << b), u12r_acc | ((uint32_t)u12r_b << b),
                 v8r_acc  | ((uint32_t)v8r_b  << b));
        if (check_stop(C) || C->s1_leaves >= C->lim_s1_leaves) return;
    }
}

static int s1_prelude(CloserCtx *C) {
    C->dA14 = C->AR14 - C->AL14;
    C->dE15 = C->ER15 - C->EL15;
    C->W17R = C->W17L ^ H32;

    uint32_t dA14_chk = (maj32(C->A17, C->AR16, C->AR15) - maj32(C->A17, C->AL16, C->AL15)) - H32;
    if (C->dA14 != dA14_chk) {
        if (!C->silent) fprintf(stderr, "ERROR: dA14 mismatch (%08x != %08x)\n", C->dA14, dA14_chk);
        return -1;
    }
    C->dE14 = 0u - (C->dA14 + (S1(C->ER17) - S1(C->EL17)) + (ch32(C->ER17, C->ER16, C->ER15) - ch32(C->EL17, C->EL16, C->EL15)));

    uint32_t t2_17L = S0(C->AL16) + maj32(C->AL16, C->AL15, C->AL14);
    uint32_t t2_17R = S0(C->AR16) + maj32(C->AR16, C->AR15, C->AR14);
    C->A13L = C->EL17 - C->A17 + t2_17L; C->A13R = C->ER17 - C->A17 + t2_17R;
    uint32_t t2_16L = S0(C->AL15) + maj32(C->AL15, C->AL14, C->A13L);
    uint32_t t2_16R = S0(C->AR15) + maj32(C->AR15, C->AR14, C->A13R);
    C->A12L = C->EL16 - C->AL16 + t2_16L; C->A12R = C->ER16 - C->AR16 + t2_16R;
    uint32_t t2_15L = S0(C->AL14) + maj32(C->AL14, C->A13L, C->A12L);
    uint32_t t2_15R = S0(C->AR14) + maj32(C->AR14, C->A13R, C->A12R);
    C->A11L = C->EL15 - C->AL15 + t2_15L; C->A11R = C->ER15 - C->AR15 + t2_15R;

    if (C->A11L != C->A11R) {
        if (!C->silent) fprintf(stderr, "ERROR: A11L != A11R (%08x != %08x)\n", C->A11L, C->A11R);
        return -1;
    }

    uint32_t s0w17 = s0(C->W17L), s1w17 = s1(C->W17L);
    C->dW16 = 0u - (s0(C->W17R) - s0w17);
    C->dW12 = 0u - (s1(C->W17R) - s1w17);
    C->w16_fix_val = (~s0w17) & 0x11002000u;
    C->w12_zc_val  = (~s1w17) & 0x00205000u;

    C->c10L = S0(C->A13L) + maj32(C->A13L, C->A12L, C->A11L) - C->AL14;
    C->c10R = S0(C->A13R) + maj32(C->A13R, C->A12R, C->A11R) - C->AR14;
    C->K_E13L = C->A17 - t2_17L - S1(C->EL16) - K39[17] - C->W17L;
    C->K_E13R = C->A17 - t2_17R - S1(C->ER16) - K39[17] - C->W17R;
    C->K_A9L  = S0(C->A12L) - C->A13L; C->K_A9R  = S0(C->A12R) - C->A13R;
    C->K_U12L = C->AL16 - t2_16L - S1(C->EL15) - K39[16];
    C->K_U12R = C->AR16 - t2_16R - S1(C->ER15) - K39[16];
    C->K_V8L  = S0(C->A11L) - C->A12L; C->K_V8R  = S0(C->A11R) - C->A12R;
    C->K_V8L_adj = C->K_V8L + C->dW16 + H32;

    return 0;
}


static int run_single_shot(CloserCtx *C) {
    int rc_pre = s1_prelude(C);
    if (rc_pre < 0) return rc_pre;
    dfs_el14(C, 0, 0u, 0, 0, 0, 1, 1, 0, 0, 2, (1 << 1), 1, 1, 0, 0,
             0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    return C->wins;
}

/* ============================================================================
 * S46 / v6.5 — S1 FLOOR: lazily-compiled EXACT S1 automaton + joint (W17L x E14L) trie DFS.
 *
 * S1 (dfs_el14) is a bit-serial automaton over E14L whose per-bit constants depend on the cap/mask and on W17L
 * ONLY through K_E13L = CL0 - W17L and K_E13R = CR0 - (W17L ^ H32) (a borrow chain).  Everything else is a
 * function of 13 tiny carries.  The step of ONE layer is memoised per (layer, state, e14l bit, w17l bit) in
 * per-layer tables (built lazily from the SAME step code as dfs_el14, bit-for-bit transcribed), and ONE DFS
 * over (W17L prefix x E14L prefix) is run for a whole block of W17L candidates sorted by rev32(W17L), so that
 * all candidates sharing a low-bit prefix share every S1 node.  Leaves are collected, put back into the
 * ORIGINAL (candidate, mask, E14L-DFS) order, and executed with all S1 words re-derived by word arithmetic.
 * => bit-identical S2..S6 work, in the identical order, on the identical S1 leaves (zero FN by construction;
 *    verified in tests, see REPORT.md).
 *
 * Credits: Dariia Porechna (@dariolina, valid Yukon ef0e26f8-c821-488c-9326-8eaf0b223028), Lamb (@lamb356),
 *          CyberAxe (@Jbenisek); S2<->S3-det fusion baseline: S45 / H64.
 * ========================================================================== */
#define S1D_UNKNOWN 0xFFFFFFFEu
#define S1D_DEAD    0xFFFFFFFFu

typedef struct {
    uint32_t dE14, c10L, c10R, EL16, ER16, EL15, ER15, A12L, A12R, A11L, A11R;
    uint32_t K_A9L, K_A9R, K_U12L, K_U12R, K_V8L_adj, K_V8R, dW16, CL0, CR0;
    uint32_t *keys[33];
    uint32_t *rows[33];
    uint32_t  n[33], cap[33];
    uint32_t *hv[33];          /* open addressing: slot -> sid+1 (0 = empty); key looked up in keys[b][sid] */
    uint32_t  hmask[33];
    uint64_t  fills;
    uint32_t  sid0;
    int       ready;
} S1Dfa;

static inline uint32_t s1d_pack(int c_e14, int c_a10l, int c_a10r, int c_e13l, int c_e13r, int c_a9l, int c_a9r,
                                int c_z, int cone_m, int c_u12l, int c_u12r, int c_v8l, int c_v8r, int bl, int br) {
    return (uint32_t)c_e14 | ((uint32_t)c_a10l << 1) | ((uint32_t)c_a10r << 2) | ((uint32_t)c_e13l << 3) |
           ((uint32_t)c_e13r << 4) | ((uint32_t)c_a9l << 5) | ((uint32_t)c_a9r << 7) | ((uint32_t)c_z << 9) |
           ((uint32_t)cone_m << 11) | ((uint32_t)c_u12l << 14) | ((uint32_t)c_u12r << 15) |
           ((uint32_t)c_v8l << 16) | ((uint32_t)c_v8r << 18) | ((uint32_t)bl << 20) | ((uint32_t)br << 21);
}

/* exact transcription of one dfs_el14 layer (carries in/out) with the K_E13L/R bits from the borrow chain.
 * returns 1 if alive and stores the next packed state. */
static int s1d_step(const S1Dfa *D, int b, uint32_t st, int e14l_b, int w_b, uint32_t *out) {
    int c_e14  = (int)(st & 1u), c_a10l = (int)((st >> 1) & 1u), c_a10r = (int)((st >> 2) & 1u);
    int c_e13l = (int)((st >> 3) & 1u), c_e13r = (int)((st >> 4) & 1u);
    int c_a9l  = (int)((st >> 5) & 3u), c_a9r  = (int)((st >> 7) & 3u), c_z = (int)((st >> 9) & 3u);
    int cone_m = (int)((st >> 11) & 7u);
    int c_u12l = (int)((st >> 14) & 1u), c_u12r = (int)((st >> 15) & 1u);
    int c_v8l  = (int)((st >> 16) & 3u), c_v8r  = (int)((st >> 18) & 3u);
    int bl = (int)((st >> 20) & 1u), br = (int)((st >> 21) & 1u);

    int de14_b  = (int)((D->dE14 >> b) & 1u);
    int c10l_b  = (int)((D->c10L >> b) & 1u), c10r_b = (int)((D->c10R >> b) & 1u);
    int e16l_b  = (int)((D->EL16 >> b) & 1u), e16r_b = (int)((D->ER16 >> b) & 1u);
    int e15l_b  = (int)((D->EL15 >> b) & 1u), e15r_b = (int)((D->ER15 >> b) & 1u);
    int a12l_b  = (int)((D->A12L >> b) & 1u), a12r_b = (int)((D->A12R >> b) & 1u);
    int a11l_b  = (int)((D->A11L >> b) & 1u), a11r_b = (int)((D->A11R >> b) & 1u);
    int ka9l_b  = (int)((D->K_A9L >> b) & 1u), ka9r_b = (int)((D->K_A9R >> b) & 1u);
    int ku12l_b = (int)((D->K_U12L >> b) & 1u), ku12r_b = (int)((D->K_U12R >> b) & 1u);
    int kv8la_b = (int)((D->K_V8L_adj >> b) & 1u), kv8r_b = (int)((D->K_V8R >> b) & 1u);
    int dw16_b  = (int)((D->dW16 >> b) & 1u);
    int is_cone = (int)((CONE6_MASK >> b) & 1u);
    int cl0b = (int)((D->CL0 >> b) & 1u), cr0b = (int)((D->CR0 >> b) & 1u);

    int dl = cl0b - w_b - bl;           int ke13l_b = dl & 1, nbl = (dl < 0);
    int wrb = w_b ^ (b == 31);
    int dr = cr0b - wrb - br;           int ke13r_b = dr & 1, nbr = (dr < 0);

    int se = e14l_b + de14_b + c_e14, e14r_b = se & 1, nc_e14 = se >> 1;
    int sl = e14l_b + c10l_b + c_a10l, a10l_b = sl & 1, nc_a10l = sl >> 1;
    int sr = e14r_b + c10r_b + c_a10r, a10r_b = sr & 1, nc_a10r = sr >> 1;
    int chl16 = e16l_b ? e15l_b : e14l_b, chr16 = e16r_b ? e15r_b : e14r_b;
    int se13l = ke13l_b + (1 - chl16) + c_e13l, e13l_b = se13l & 1, nc_e13l = se13l >> 1;
    int se13r = ke13r_b + (1 - chr16) + c_e13r, e13r_b = se13r & 1, nc_e13r = se13r >> 1;
    int mjl12 = (a12l_b & a11l_b) | ((a12l_b | a11l_b) & a10l_b);
    int mjr12 = (a12r_b & a11r_b) | ((a12r_b | a11r_b) & a10r_b);
    int sa9l = ka9l_b + e13l_b + mjl12 + c_a9l, a9l_b = sa9l & 1, nc_a9l = sa9l >> 1;
    int sa9r = ka9r_b + e13r_b + mjr12 + c_a9r, a9r_b = sa9r & 1, nc_a9r = sa9r >> 1;
    int sz = a9r_b + (1 - a9l_b) + (1 - dw16_b) + c_z;
    int zb = sz & 1, nc_z = sz >> 1;
    int ncone_m = cone_m;
    if (b < 31) {
        ncone_m = 0;
        for (int ci = 0; ci < 3; ci++) {
            if (!((cone_m >> ci) & 1)) continue;
            int cval = ci - 1;
            if (is_cone) {
                int v1 = zb - 1 + cval;
                if (!(v1 & 1)) { int nc = v1 >> 1; if (nc >= -1 && nc <= 1) ncone_m |= 1 << (nc + 1); }
                int v2 = zb + 1 + cval;
                if (!(v2 & 1)) { int nc = v2 >> 1; if (nc >= -1 && nc <= 1) ncone_m |= 1 << (nc + 1); }
            } else {
                int v0 = zb + cval;
                if (!(v0 & 1)) { int nc = v0 >> 1; if (nc >= -1 && nc <= 1) ncone_m |= 1 << (nc + 1); }
            }
        }
        if (!ncone_m) return 0;
    }
    int chl15 = e15l_b ? e14l_b : e13l_b, chr15 = e15r_b ? e14r_b : e13r_b;
    int su12l = ku12l_b + (1 - chl15) + c_u12l, u12l_b = su12l & 1, nc_u12l = su12l >> 1;
    int su12r = ku12r_b + (1 - chr15) + c_u12r, u12r_b = su12r & 1, nc_u12r = su12r >> 1;
    int mjl11 = (a11l_b & a10l_b) | ((a11l_b | a10l_b) & a9l_b);
    int mjr11 = (a11r_b & a10r_b) | ((a11r_b | a10r_b) & a9r_b);
    int sv8l = kv8la_b + u12l_b + mjl11 + c_v8l, v8la_b = sv8l & 1, nc_v8l = sv8l >> 1;
    int sv8r = kv8r_b + u12r_b + mjr11 + c_v8r, v8r_b = sv8r & 1, nc_v8r = sv8r >> 1;
    if (v8la_b != v8r_b) return 0;
    *out = s1d_pack(nc_e14, nc_a10l, nc_a10r, nc_e13l, nc_e13r, nc_a9l, nc_a9r, nc_z, ncone_m,
                    nc_u12l, nc_u12r, nc_v8l, nc_v8r, nbl, nbr);
    return 1;
}

static void s1d_free(S1Dfa *D) {
    for (int b = 0; b <= 32; b++) { free(D->keys[b]); free(D->rows[b]); free(D->hv[b]); D->keys[b] = NULL; D->rows[b] = NULL; D->hv[b] = NULL; }
    D->ready = 0;
}

static uint32_t s1d_intern(S1Dfa *D, int b, uint32_t key);

/* (re)initialise for the constants currently in C (call right after s1_prelude with C->W17L = reference W17L). */
static void s1d_init(S1Dfa *D, const CloserCtx *C) {
    if (D->ready) s1d_free(D);
    memset(D, 0, sizeof *D);
    D->dE14 = C->dE14; D->c10L = C->c10L; D->c10R = C->c10R; D->EL16 = C->EL16; D->ER16 = C->ER16;
    D->EL15 = C->EL15; D->ER15 = C->ER15; D->A12L = C->A12L; D->A12R = C->A12R; D->A11L = C->A11L; D->A11R = C->A11R;
    D->K_A9L = C->K_A9L; D->K_A9R = C->K_A9R; D->K_U12L = C->K_U12L; D->K_U12R = C->K_U12R;
    D->K_V8L_adj = C->K_V8L_adj; D->K_V8R = C->K_V8R; D->dW16 = C->dW16;
    D->CL0 = C->K_E13L + C->W17L; D->CR0 = C->K_E13R + C->W17R;
    for (int b = 0; b <= 32; b++) {
        D->cap[b] = 64; D->n[b] = 0;
        D->keys[b] = (uint32_t *)malloc(sizeof(uint32_t) * D->cap[b]);
        D->rows[b] = (uint32_t *)malloc(sizeof(uint32_t) * 4u * D->cap[b]);
        D->hmask[b] = 255u;
        D->hv[b] = (uint32_t *)calloc(D->hmask[b] + 1u, sizeof(uint32_t));
        if (!D->keys[b] || !D->rows[b] || !D->hv[b]) { fprintf(stderr, "s1d_init: out of memory\n"); exit(7); }
    }
    D->ready = 1;
    D->sid0 = s1d_intern(D, 0, s1d_pack(0, 0, 0, 1, 1, 0, 0, 2, (1 << 1), 1, 1, 0, 0, 0, 0));
}

static void s1d_rehash(S1Dfa *D, int b) {
    uint32_t nm = (D->hmask[b] << 1) | 1u;
    uint32_t *nh = (uint32_t *)calloc(nm + 1u, sizeof(uint32_t));
    if (!nh) { fprintf(stderr, "s1d_rehash: out of memory\n"); exit(7); }
    for (uint32_t s = 0; s < D->n[b]; s++) {
        uint32_t h = (D->keys[b][s] * 0x9E3779B1u) >> 7; h &= nm;
        while (nh[h]) h = (h + 1u) & nm;
        nh[h] = s + 1u;
    }
    free(D->hv[b]); D->hv[b] = nh; D->hmask[b] = nm;
}
static uint32_t s1d_intern(S1Dfa *D, int b, uint32_t key) {
    uint32_t m = D->hmask[b];
    uint32_t h = (key * 0x9E3779B1u) >> 7; h &= m;
    while (D->hv[b][h]) {
        uint32_t s = D->hv[b][h] - 1u;
        if (D->keys[b][s] == key) return s;
        h = (h + 1u) & m;
    }
    if (D->n[b] == D->cap[b]) {
        D->cap[b] <<= 1;
        D->keys[b] = (uint32_t *)realloc(D->keys[b], sizeof(uint32_t) * D->cap[b]);
        D->rows[b] = (uint32_t *)realloc(D->rows[b], sizeof(uint32_t) * 4u * D->cap[b]);
        if (!D->keys[b] || !D->rows[b]) { fprintf(stderr, "s1d_intern: out of memory\n"); exit(7); }
    }
    uint32_t s = D->n[b]++;
    D->keys[b][s] = key;
    for (int i = 0; i < 4; i++) D->rows[b][4u * s + (uint32_t)i] = S1D_UNKNOWN;
    D->hv[b][h] = s + 1u;
    if (D->n[b] * 2u > D->hmask[b]) s1d_rehash(D, b);
    return s;
}

static uint32_t s1d_fill(S1Dfa *D, int b, uint32_t sid, int idx) {
    D->fills++;
    uint32_t key = D->keys[b][sid], nk;
    uint32_t v = S1D_DEAD;
    if (s1d_step(D, b, key, idx >> 1, idx & 1, &nk)) v = s1d_intern(D, b + 1, nk);
    D->rows[b][4u * sid + (uint32_t)idx] = v;
    return v;
}

static inline uint32_t s1d_next(S1Dfa *D, int b, uint32_t sid, int e, int w) {
    uint32_t v = D->rows[b][4u * sid + (uint32_t)((e << 1) | w)];
    if (__builtin_expect(v == S1D_UNKNOWN, 0)) v = s1d_fill(D, b, sid, (e << 1) | w);
    return v;
}

/* ---- leaf helpers: exact table-driven replacements of decode_cone6 / min_hw_delta ---- */
static uint32_t S1D_CONE_Z[64];                 /* z31 value per m */
static uint16_t S1D_CONE_HT[256];               /* open addressing: z31 -> m+1 */
static uint8_t  S1D_MHW[256][2][2];             /* [byte][cin][cout] -> min cost (0..8), 255 = impossible */
static uint8_t  S1X_REV8[256];
static int      S1D_TABLES_READY = 0;

static void s1d_tables_init(void) {
    if (S1D_TABLES_READY) return;
    memset(S1D_CONE_HT, 0, sizeof S1D_CONE_HT);
    for (int m = 0; m < 64; m++) {
        int32_t v = 0;
        v += (m &  1) ? -(1 << 9)  : +(1 << 9);
        v += (m &  2) ? -(1 << 18) : +(1 << 18);
        v += (m &  4) ? -(1 << 29) : +(1 << 29);
        v += (m &  8) ? -(1 << 6)  : +(1 << 6);
        v += (m & 16) ? -(1 << 20) : +(1 << 20);
        v += (m & 32) ? -(1 << 25) : +(1 << 25);
        uint32_t z = (uint32_t)v & 0x7fffffffu;
        S1D_CONE_Z[m] = z;
        uint32_t h = (z * 0x9E3779B1u) >> 24;
        while (S1D_CONE_HT[h]) h = (h + 1u) & 255u;
        S1D_CONE_HT[h] = (uint16_t)(m + 1);
    }
    for (int d8 = 0; d8 < 256; d8++)
        for (int cin = 0; cin < 2; cin++) {
            int best[2] = {255, 255};
            for (int x = 0; x < 256; x++) {
                int c = cin, cost = 0;
                for (int k = 0; k < 8; k++) {
                    int xb = (x >> k) & 1, db = (d8 >> k) & 1;
                    int s = xb + db + c;
                    cost += xb ^ (s & 1);
                    c = s >> 1;
                }
                if (cost < best[c]) best[c] = cost;
            }
            S1D_MHW[d8][cin][0] = (uint8_t)best[0];
            S1D_MHW[d8][cin][1] = (uint8_t)best[1];
        }
    for (int i = 0; i < 256; i++) {
        unsigned r = 0;
        for (int k = 0; k < 8; k++) if ((i >> k) & 1) r |= 1u << (7 - k);
        S1X_REV8[i] = (uint8_t)r;
    }
    S1D_TABLES_READY = 1;
}
static inline int s1d_decode_cone6(uint32_t z31) {
    uint32_t h = (z31 * 0x9E3779B1u) >> 24;
    for (;;) {
        uint16_t t = S1D_CONE_HT[h];
        if (!t) return -1;
        if (S1D_CONE_Z[t - 1] == z31) return (int)t - 1;
        h = (h + 1u) & 255u;
    }
}
static inline int s1d_min_hw_delta(uint32_t d) {
    int c0 = 0, c1 = 1000;             /* cost with carry 0 / carry 1 into the next byte; start with carry 0 */
    for (int k = 0; k < 4; k++) {
        uint32_t byte = (d >> (8 * k)) & 255u;
        int n0 = 1000, n1 = 1000;
        for (int cin = 0; cin < 2; cin++) {
            int cur = cin ? c1 : c0;
            if (cur >= 1000) continue;
            for (int cout = 0; cout < 2; cout++) {
                int t = S1D_MHW[byte][cin][cout];
                if (t == 255) continue;
                int v = cur + t;
                if (cout) { if (v < n1) n1 = v; } else { if (v < n0) n0 = v; }
            }
        }
        c0 = n0; c1 = n1;
    }
    return (c0 < c1) ? c0 : c1;
}
static inline uint32_t s1x_rev32(uint32_t x) {
    return ((uint32_t)S1X_REV8[x & 255u] << 24) | ((uint32_t)S1X_REV8[(x >> 8) & 255u] << 16) |
           ((uint32_t)S1X_REV8[(x >> 16) & 255u] << 8) | (uint32_t)S1X_REV8[x >> 24];
}

/* ---- per-mask snapshot of the prelude (everything run_single_shot's prelude derives that does NOT depend on
 *      W17L beyond the validated s0(W17L)[28,24,13] invariants) ---- */
typedef struct {
    uint32_t EL15, ER15, dA14, dE15, dE14, A13L, A13R, A12L, A12R, A11L, A11R;
    uint32_t dW16, w16_fix_val, c10L, c10R, K_A9L, K_A9R, K_U12L, K_U12R, K_V8L, K_V8R, K_V8L_adj;
    int ready;
    S1Dfa D;
} S1Mask;

static void s1x_snap(S1Mask *M, const CloserCtx *C) {
    M->EL15 = C->EL15; M->ER15 = C->ER15; M->dA14 = C->dA14; M->dE15 = C->dE15; M->dE14 = C->dE14;
    M->A13L = C->A13L; M->A13R = C->A13R; M->A12L = C->A12L; M->A12R = C->A12R; M->A11L = C->A11L; M->A11R = C->A11R;
    M->dW16 = C->dW16; M->w16_fix_val = C->w16_fix_val; M->c10L = C->c10L; M->c10R = C->c10R;
    M->K_A9L = C->K_A9L; M->K_A9R = C->K_A9R; M->K_U12L = C->K_U12L; M->K_U12R = C->K_U12R;
    M->K_V8L = C->K_V8L; M->K_V8R = C->K_V8R; M->K_V8L_adj = C->K_V8L_adj;
}
static inline void s1x_apply(CloserCtx *C, const S1Mask *M) {
    C->EL15 = M->EL15; C->ER15 = M->ER15; C->dA14 = M->dA14; C->dE15 = M->dE15; C->dE14 = M->dE14;
    C->A13L = M->A13L; C->A13R = M->A13R; C->A12L = M->A12L; C->A12R = M->A12R; C->A11L = M->A11L; C->A11R = M->A11R;
    C->dW16 = M->dW16; C->w16_fix_val = M->w16_fix_val; C->c10L = M->c10L; C->c10R = M->c10R;
    C->K_A9L = M->K_A9L; C->K_A9R = M->K_A9R; C->K_U12L = M->K_U12L; C->K_U12R = M->K_U12R;
    C->K_V8L = M->K_V8L; C->K_V8R = M->K_V8R; C->K_V8L_adj = M->K_V8L_adj;
}

/* ---- joint DFS (candidate-list mode): cand[] sorted by rev32 (LSB-first trie order), unique ---- */
typedef struct { uint32_t e14l, posli; } S1Leaf;

typedef struct {
    CloserCtx *C;
    S1Dfa *D;
    const uint32_t *cand;      /* sorted by rev32 */
    const uint32_t *pos;       /* parallel position-in-block */
    uint32_t li;               /* LNS mask index */
    uint64_t nodes, checks, leaves;
    int stop;
    S1Leaf *lb; size_t lb_n, lb_cap;   /* leaf buffer (shared across masks of a block) */
} S1Joint;

/* leaf check (exactly dfs_el14's leaf tests): returns m6 >= 0 when the leaf survives, else -1 */
static inline int s1x_leaf_check(const S1Dfa *D, int max_he12, uint32_t w17l, uint32_t e14l) {
    uint32_t w17r = w17l ^ H32;
    uint32_t ke13l = D->CL0 - w17l, ke13r = D->CR0 - w17r;
    uint32_t e14r = e14l + D->dE14;
    uint32_t a10l = e14l + D->c10L, a10r = e14r + D->c10R;
    uint32_t e13l = ke13l - ch32(D->EL16, D->EL15, e14l);
    uint32_t e13r = ke13r - ch32(D->ER16, D->ER15, e14r);
    uint32_t a9l = D->K_A9L + e13l + maj32(D->A12L, D->A11L, a10l);
    uint32_t a9r = D->K_A9R + e13r + maj32(D->A12R, D->A11R, a10r);
    uint32_t z31 = (a9r - a9l - D->dW16) & 0x7fffffffu;
    int m6 = s1d_decode_cone6(z31);
    if (m6 < 0) return -1;
    uint32_t u12l = D->K_U12L - ch32(D->EL15, e14l, e13l);
    uint32_t u12r = D->K_U12R - ch32(D->ER15, e14r, e13r);
    uint32_t dE12 = u12r - u12l - D->dW16;
    if (s1d_min_hw_delta(dE12) > max_he12) return -1;
    return m6;
}

static inline void s1x_collect(S1Joint *J, uint32_t w17l, uint32_t e14l, uint32_t pos) {
    J->checks++;
    if (s1x_leaf_check(J->D, J->C->max_he12, w17l, e14l) < 0) return;
    J->leaves++;
    if (J->lb_n == J->lb_cap) {
        J->lb_cap = J->lb_cap ? J->lb_cap * 2u : 4096u;
        J->lb = (S1Leaf *)realloc(J->lb, J->lb_cap * sizeof(S1Leaf));
        if (!J->lb) { fprintf(stderr, "s1x_collect: out of memory\n"); exit(7); }
    }
    J->lb[J->lb_n].e14l = e14l;
    J->lb[J->lb_n].posli = (pos << 5) | J->li;
    J->lb_n++;
}

static void s1j_list(S1Joint *J, int b, uint32_t sid, int lo, int hi, uint32_t e14acc) {
    J->nodes++;
    if (b == 32) { s1x_collect(J, J->cand[lo], e14acc, J->pos[lo]); return; }
    if (__builtin_expect((J->nodes & 0xfffu) == 0u, 0)) {
        CloserCtx *C = J->C;
        if (C->ext_cancel && C->ext_cancel(C->ext_cancel_cookie)) { C->ext_cancelled = 1; C->timed_out = 1; }
        else if (C->max_secs > 0.0 && elapsed_sec(&C->t_start) >= C->max_secs) C->timed_out = 1;
        if (C->timed_out || C->wins >= C->max_wins) J->stop = 1;
    }
    if (J->stop) return;
    int mid;
    if (hi - lo == 1) { mid = ((J->cand[lo] >> b) & 1u) ? lo : hi; }
    else {
        int l = lo, h = hi;                      /* first index with bit b set */
        while (l < h) { int m = (l + h) >> 1; if ((J->cand[m] >> b) & 1u) h = m; else l = m + 1; }
        mid = l;
    }
    S1Dfa *D = J->D;
    for (int w = 0; w < 2; w++) {
        int plo = w ? mid : lo, phi = w ? hi : mid;
        if (plo == phi) continue;
        for (int e = 0; e < 2; e++) {
            uint32_t nsid = s1d_next(D, b, sid, e, w);
            if (nsid == S1D_DEAD) continue;
            s1j_list(J, b + 1, nsid, plo, phi, e14acc | ((uint32_t)e << b));
            if (J->stop) return;
        }
    }
}

/* sort the block's candidates by rev32 (LSB-first trie order); carries the block position.  A/B: n*8 B scratch. */
static void s1x_sort_cands(const uint32_t *cv, int n, uint64_t *A, uint64_t *B, uint32_t *sc, uint32_t *sp) {
    for (int i = 0; i < n; i++) A[i] = ((uint64_t)s1x_rev32(cv[i]) << 32) | (uint32_t)i;
    for (int pass = 0; pass < 4; pass++) {
        uint32_t cnt[257];
        memset(cnt, 0, sizeof cnt);
        int sh = 32 + 8 * pass;
        for (int i = 0; i < n; i++) cnt[((A[i] >> sh) & 255u) + 1u]++;
        for (int k = 0; k < 256; k++) cnt[k + 1] += cnt[k];
        for (int i = 0; i < n; i++) B[cnt[(A[i] >> sh) & 255u]++] = A[i];
        uint64_t *t = A; A = B; B = t;
    }
    for (int i = 0; i < n; i++) { sp[i] = (uint32_t)A[i]; sc[i] = cv[sp[i]]; }   /* even #passes: result is in the caller's A */
}

/* stable LSD radix sort of the leaf buffer by posli (generation order is kept within equal posli) */
static void s1x_sort_leaves(S1Leaf *L, S1Leaf *T, size_t n, uint32_t maxkey) {
    int bits = 32 - __builtin_clz(maxkey | 1u);
    S1Leaf *A = L, *B = T;
    for (int sh = 0; sh < bits; sh += 11) {
        uint32_t cnt[2049];
        memset(cnt, 0, sizeof cnt);
        for (size_t i = 0; i < n; i++) cnt[((A[i].posli >> sh) & 2047u) + 1u]++;
        for (int k = 0; k < 2048; k++) cnt[k + 1] += cnt[k];
        for (size_t i = 0; i < n; i++) B[cnt[(A[i].posli >> sh) & 2047u]++] = A[i];
        S1Leaf *t = A; A = B; B = t;
    }
    if (A != L) memcpy(L, A, n * sizeof(S1Leaf));
}

/* run S2.. for one S1 leaf, re-deriving every S1 word by word arithmetic (== what dfs_el14's leaf publishes). */
static _Thread_local int g_s1x_verify = 0;

static void s1x_leaf_exec(CloserCtx *C, const S1Mask *M, uint32_t w17l, uint32_t e14l, uint32_t rr, uint32_t li) {
    const S1Dfa *D = &M->D;
    s1x_apply(C, M);
    C->lns_idx = (int)li;
    uint32_t w17r = w17l ^ H32;
    uint32_t ke13l = D->CL0 - w17l, ke13r = D->CR0 - w17r;
    uint32_t s1w17 = s1(w17l);
    C->W17L = w17l; C->W17R = w17r; C->reroll_idx = (int)rr;
    C->dW12 = 0u - (s1(w17r) - s1w17);
    C->w12_zc_val = (~s1w17) & 0x00205000u;
    C->K_E13L = ke13l; C->K_E13R = ke13r;
    if (g_s1x_verify) {
        /* zero-trust: the snapshot + derived values must equal the true prelude for THIS (W17L, mask) */
        uint32_t v[25] = { C->dA14, C->dE15, C->W17R, C->dE14, C->A13L, C->A13R, C->A12L, C->A12R, C->A11L, C->A11R,
                           C->dW16, C->dW12, C->w16_fix_val, C->w12_zc_val, C->c10L, C->c10R, C->K_E13L, C->K_E13R,
                           C->K_A9L, C->K_A9R, C->K_U12L, C->K_U12R, C->K_V8L, C->K_V8R, C->K_V8L_adj };
        if (s1_prelude(C) < 0) { fprintf(stderr, "S1X VERIFY: prelude error at leaf\n"); abort(); }
        uint32_t t[25] = { C->dA14, C->dE15, C->W17R, C->dE14, C->A13L, C->A13R, C->A12L, C->A12R, C->A11L, C->A11R,
                           C->dW16, C->dW12, C->w16_fix_val, C->w12_zc_val, C->c10L, C->c10R, C->K_E13L, C->K_E13R,
                           C->K_A9L, C->K_A9R, C->K_U12L, C->K_U12R, C->K_V8L, C->K_V8R, C->K_V8L_adj };
        for (int i = 0; i < 25; i++)
            if (v[i] != t[i]) { fprintf(stderr, "S1X VERIFY: prelude field %d mismatch %08x != %08x (w17l=%08x li=%u)\n", i, v[i], t[i], w17l, li); abort(); }
    }
    uint32_t e14r = e14l + D->dE14;
    uint32_t a10l = e14l + D->c10L, a10r = e14r + D->c10R;
    uint32_t e13l = ke13l - ch32(D->EL16, D->EL15, e14l);
    uint32_t e13r = ke13r - ch32(D->ER16, D->ER15, e14r);
    uint32_t a9l = D->K_A9L + e13l + maj32(D->A12L, D->A11L, a10l);
    uint32_t a9r = D->K_A9R + e13r + maj32(D->A12R, D->A11R, a10r);
    uint32_t z31 = (a9r - a9l - D->dW16) & 0x7fffffffu;
    int m6 = s1d_decode_cone6(z31);
    if (m6 < 0) { fprintf(stderr, "S1X: internal error (collected leaf fails cone6)\n"); abort(); }
    uint32_t u12l = D->K_U12L - ch32(D->EL15, e14l, e13l);
    uint32_t u12r = D->K_U12R - ch32(D->ER15, e14r, e13r);
    uint32_t v8r = D->K_V8R + u12r + maj32(D->A11R, a10r, a9r);

    C->s1_leaves++;
    C->EL14 = e14l; C->ER14 = e14r;
    C->A10L = a10l; C->A10R = a10r;
    C->E13L = e13l; C->E13R = e13r;
    C->A9L = a9l;   C->A9R = a9r;
    C->U12L = u12l; C->U12R = u12r;
    C->V8R = v8r;   C->V8L = v8r - C->dW16 - H32;
    C->s0_a8_req = m6 & 7;
    C->s1_e8_req = (m6 >> 3) & 7;
    C->dA10 = a10r - a10l;
    C->dS0_A10 = S0(a10r) - S0(a10l);
    C->dS1_E14 = S1(C->ER14) - S1(C->EL14);
    C->RHS_D11 = 0u - (C->dE15 + C->dS0_A10 - C->dS1_E14);
    FUSE_PREP(C);
    dfs_w16l(C, 0, 0u, 0u, 0u, 0u, 1, 1, 1, 0, 0 FUSE_INIT_ARGS);
}

/* stats (per cap; reset at the start of every joint run) */
typedef struct {
    uint64_t blocks, cands, nodes, checks, leaves, fills, states, masks_init, maxleafbuf, s1_us;
} S1XStats;
static _Thread_local S1XStats g_s1x;
static _Thread_local int g_s1_joint = 1;
static _Thread_local int g_s1_block = 4096;

static int run_cap_with_lns_legacy(CloserCtx *C, int do_e15_lns, int n_reroll_w17, uint32_t w17_lock_mask) {
    clock_gettime(CLOCK_MONOTONIC, &C->t_start);
    uint32_t orig_el15 = C->EL15, orig_er15 = C->ER15, orig_w17l = C->W17L;

    /* 4-bit E15 LNS mask: bits where xE17 == 1 and xE15 == 0 (preserves dE15, P(R18..25), S17*, A11L==A11R!) */
    uint32_t lns_mask = (C->EL17 ^ C->ER17) & ~(orig_el15 ^ orig_er15);
    int lns_bits[32], nlns = 0;
    if (do_e15_lns) {
        for (int b = 0; b < 32 && nlns < 5; b++) if ((lns_mask >> b) & 1u) lns_bits[nlns++] = b;
    }
    int n_lns_masks = 1 << nlns;
    uint32_t free_w17_mask = (~w17_lock_mask) & 0x7fffffffu;
    uint32_t e15_11 = orig_el15 & orig_er15;
    uint32_t pref_mask = free_w17_mask & e15_11;
    if (__builtin_popcount(pref_mask) < 6) pref_mask = free_w17_mask;

    /* Pick 3 disjoint free fixup bits for s0(W17L)[28, 24, 13] so dW16 & |S17*| stay 100% invariant! */
    const int fix_pairs[3][2] = {{3, 14}, {10, 27}, {16, 20}};
    const int fix_s0bit[3]    = {28, 24, 13};
    int fix_b[3] = {-1, -1, -1};
    uint32_t fix_used = 0u;
    for (int k = 0; k < 3; k++) {
        int a = fix_pairs[k][0], b = fix_pairs[k][1];
        int a_free = (int)((free_w17_mask >> a) & 1u), b_free = (int)((free_w17_mask >> b) & 1u);
        int a_e15  = (int)((e15_11 >> a) & 1u),        b_e15  = (int)((e15_11 >> b) & 1u);
        if (a_free && a_e15) fix_b[k] = a;
        else if (b_free && b_e15) fix_b[k] = b;
        else if (a_free) fix_b[k] = a;
        else if (b_free) fix_b[k] = b;
        if (fix_b[k] >= 0) fix_used |= (1u << fix_b[k]);
    }
    uint32_t want_s0 = s0(orig_w17l) & 0x11002000u;

    /* Extract disjoint bit positions for exact zero-duplicate 2-phase W17L enumeration:
     *   Phase 1: exhaust pref_mask & ~fix_used deterministically ONCE (capped at min(2^p_free, 32768))
     *   Phase 2: switch 100% to free_w17_mask & ~fix_used via full-period LCG mod 2^f_free,
     *            strictly skipping any delta already in pref_mask -> 0.000% duplicate revisits! */
    uint32_t pm = pref_mask & ~fix_used;
    uint32_t fm = free_w17_mask & ~fix_used;
    int p_bits[32], f_bits[32];
    int p_free = 0, f_free = 0;
    for (int b = 0; b < 31; b++) {
        if ((pm >> b) & 1u) p_bits[p_free++] = b;
    }
    for (int i = 0; i < p_free; i++) f_bits[f_free++] = p_bits[i];
    for (int b = 0; b < 31; b++) {
        if (((fm & ~pm) >> b) & 1u) f_bits[f_free++] = b;
    }
    int pm_eq_fm = (pm == fm);
    uint64_t total_p = (p_free >= 31) ? (1ULL << 31) : (1ULL << p_free);
    uint64_t total_f = (f_free >= 31) ? (1ULL << 31) : (1ULL << f_free);
    C->w17_space_p = total_p;
    C->w17_space_f = total_f;

    uint64_t budget = (n_reroll_w17 < 0) ? 1ULL : ((uint64_t)n_reroll_w17 + 1ULL);
    const uint64_t PHASE1_CAP = 32768ULL;
    uint64_t phase1_n = (total_p < PHASE1_CAP) ? total_p : PHASE1_CAP;
    if (phase1_n > budget) phase1_n = budget;

    uint32_t p_mask = (p_free == 0) ? 0u : (uint32_t)(total_p - 1ULL);
    uint32_t f_mask = (f_free == 0) ? 0u : (uint32_t)(total_f - 1ULL);
    uint32_t p_state = 0u;
    uint64_t rr_done = 0ULL;

    /* Helper macro to apply fixup bits and run one unique W17L across LNS masks */
    #define RUN_ONE_W17(DELTA_EXPR, PHASE_CTR, RR_IDX) do {                         \
        uint32_t _cand = orig_w17l ^ (DELTA_EXPR);                                  \
        uint32_t _diff_s0 = (s0(_cand) & 0x11002000u) ^ want_s0;                    \
        int _s0_ok = 1;                                                             \
        for (int _k = 0; _k < 3; _k++) {                                            \
            if ((_diff_s0 >> fix_s0bit[_k]) & 1u) {                                 \
                if (fix_b[_k] >= 0) _cand ^= (1u << fix_b[_k]);                     \
                else { _s0_ok = 0; break; }                                         \
            }                                                                       \
        }                                                                           \
        if (!_s0_ok) break;                                                         \
        C->W17L = _cand;                                                            \
        C->reroll_idx = (int)(RR_IDX);                                              \
        C->uniq_w17++;                                                              \
        (PHASE_CTR)++;                                                              \
        for (int _li = 0; _li < n_lns_masks && !check_stop(C); _li++) {             \
            if ((RR_IDX) > 16ULL && __builtin_popcount((unsigned)_li) > 1) continue;\
            C->lns_idx = _li;                                                       \
            uint32_t _fm = 0u;                                                      \
            for (int _j = 0; _j < nlns; _j++) if ((_li >> _j) & 1) _fm |= (1u << lns_bits[_j]); \
            C->EL15 = orig_el15 ^ _fm;                                              \
            C->ER15 = orig_er15 ^ _fm;                                              \
            int _rc = run_single_shot(C);                                           \
            if (_rc < 0) return _rc;                                                \
        }                                                                           \
    } while (0)

    /* Phase 1: Deterministic zero-duplicate sweep of pref_mask & ~fix_used (p_state=0 -> orig_w17l first!) */
    for (uint64_t i = 0; i < phase1_n && !check_stop(C); i++) {
        uint32_t idx = p_state;
        p_state = (p_state * 1664525u + 1013904223u) & p_mask;
        uint32_t delta = 0u;
        for (int k = 0; k < p_free; k++) {
            if ((idx >> k) & 1u) delta |= (1u << p_bits[k]);
        }
        RUN_ONE_W17(delta, C->w17_phase1_done, rr_done);
        rr_done++;
    }

    /* Phase 2: 100% bijective/non-repeating full free_w17_mask & ~fix_used (ZERO overlap with Phase 1!) */
    if (rr_done < budget && !check_stop(C)) {
        if (pm_eq_fm) {
            /* Continue the exact Phase-1 LCG seamlessly over remaining pref==free space */
            for (uint64_t i = phase1_n; i < total_p && rr_done < budget && !check_stop(C); i++) {
                uint32_t idx = p_state;
                p_state = (p_state * 1664525u + 1013904223u) & p_mask;
                uint32_t delta = 0u;
                for (int k = 0; k < p_free; k++) {
                    if ((idx >> k) & 1u) delta |= (1u << p_bits[k]);
                }
                RUN_ONE_W17(delta, C->w17_phase2_done, rr_done);
                rr_done++;
            }
        } else {
            uint32_t f_state = 0u;
            for (uint64_t j = 0; j < total_f && rr_done < budget && !check_stop(C); j++) {
                uint32_t idx = f_state;
                f_state = (f_state * 1664525u + 1013904223u) & f_mask;
                /* First p_free bit positions of idx encode pref_mask; skip iff all extra bits are 0 */
                if ((idx >> p_free) == 0u) continue;
                uint32_t delta = 0u;
                for (int k = 0; k < f_free; k++) {
                    if ((idx >> k) & 1u) delta |= (1u << f_bits[k]);
                }
                RUN_ONE_W17(delta, C->w17_phase2_done, rr_done);
                rr_done++;
            }
        }
    }
    #undef RUN_ONE_W17
    return C->wins;
}



/* ============================================================================
 * v6.5 joint driver: SAME W17L stream / LNS masks / reroll indices as run_cap_with_lns_legacy, but S1 is run as
 * ONE joint DFS per (block, mask) and the S1 leaves are then executed in the ORIGINAL order
 * (candidate-major, mask, E14L-DFS order) => S2..S6 see the identical leaf sequence (bit-identical results).
 * ========================================================================== */
static inline uint32_t s1x_expand(uint32_t idx, const int *bits, int n) {
    uint32_t delta = 0u;
    for (int k = 0; k < n; k++) if ((idx >> k) & 1u) delta |= (1u << bits[k]);
    return delta;
}

static int run_cap_with_lns_joint(CloserCtx *C, int do_e15_lns, int n_reroll_w17, uint32_t w17_lock_mask) {
    clock_gettime(CLOCK_MONOTONIC, &C->t_start);
    uint32_t orig_el15 = C->EL15, orig_er15 = C->ER15, orig_w17l = C->W17L;

    /* 4-bit E15 LNS mask: bits where xE17 == 1 and xE15 == 0 (preserves dE15, P(R18..25), S17*, A11L==A11R!) */
    uint32_t lns_mask = (C->EL17 ^ C->ER17) & ~(orig_el15 ^ orig_er15);
    int lns_bits[32], nlns = 0;
    if (do_e15_lns) {
        for (int b = 0; b < 32 && nlns < 5; b++) if ((lns_mask >> b) & 1u) lns_bits[nlns++] = b;
    }
    int n_lns_masks = 1 << nlns;
    uint32_t free_w17_mask = (~w17_lock_mask) & 0x7fffffffu;
    uint32_t e15_11 = orig_el15 & orig_er15;
    uint32_t pref_mask = free_w17_mask & e15_11;
    if (__builtin_popcount(pref_mask) < 6) pref_mask = free_w17_mask;

    /* Pick 3 disjoint free fixup bits for s0(W17L)[28, 24, 13] so dW16 & |S17*| stay 100% invariant! */
    const int fix_pairs[3][2] = {{3, 14}, {10, 27}, {16, 20}};
    const int fix_s0bit[3]    = {28, 24, 13};
    int fix_b[3] = {-1, -1, -1};
    uint32_t fix_used = 0u;
    for (int k = 0; k < 3; k++) {
        int a = fix_pairs[k][0], b = fix_pairs[k][1];
        int a_free = (int)((free_w17_mask >> a) & 1u), b_free = (int)((free_w17_mask >> b) & 1u);
        int a_e15  = (int)((e15_11 >> a) & 1u),        b_e15  = (int)((e15_11 >> b) & 1u);
        if (a_free && a_e15) fix_b[k] = a;
        else if (b_free && b_e15) fix_b[k] = b;
        else if (a_free) fix_b[k] = a;
        else if (b_free) fix_b[k] = b;
        if (fix_b[k] >= 0) fix_used |= (1u << fix_b[k]);
    }
    uint32_t want_s0 = s0(orig_w17l) & 0x11002000u;

    /* Extract disjoint bit positions for exact zero-duplicate 2-phase W17L enumeration:
     *   Phase 1: exhaust pref_mask & ~fix_used deterministically ONCE (capped at min(2^p_free, 32768))
     *   Phase 2: switch 100% to free_w17_mask & ~fix_used via full-period LCG mod 2^f_free,
     *            strictly skipping any delta already in pref_mask -> 0.000% duplicate revisits! */
    uint32_t pm = pref_mask & ~fix_used;
    uint32_t fm = free_w17_mask & ~fix_used;
    int p_bits[32], f_bits[32];
    int p_free = 0, f_free = 0;
    for (int b = 0; b < 31; b++) {
        if ((pm >> b) & 1u) p_bits[p_free++] = b;
    }
    for (int i = 0; i < p_free; i++) f_bits[f_free++] = p_bits[i];
    for (int b = 0; b < 31; b++) {
        if (((fm & ~pm) >> b) & 1u) f_bits[f_free++] = b;
    }
    int pm_eq_fm = (pm == fm);
    uint64_t total_p = (p_free >= 31) ? (1ULL << 31) : (1ULL << p_free);
    uint64_t total_f = (f_free >= 31) ? (1ULL << 31) : (1ULL << f_free);
    C->w17_space_p = total_p;
    C->w17_space_f = total_f;

    uint64_t budget = (n_reroll_w17 < 0) ? 1ULL : ((uint64_t)n_reroll_w17 + 1ULL);
    const uint64_t PHASE1_CAP = 32768ULL;
    uint64_t phase1_n = (total_p < PHASE1_CAP) ? total_p : PHASE1_CAP;
    if (phase1_n > budget) phase1_n = budget;

    uint32_t p_mask = (p_free == 0) ? 0u : (uint32_t)(total_p - 1ULL);
    uint32_t f_mask = (f_free == 0) ? 0u : (uint32_t)(total_f - 1ULL);
    uint32_t p_state = 0u;
    uint64_t rr_done = 0ULL;
    memset(&g_s1x, 0, sizeof g_s1x);
    const int B = (g_s1_block < 16) ? 16 : (g_s1_block > (1 << 20) ? (1 << 20) : g_s1_block);
    uint32_t *cv  = (uint32_t *)malloc(sizeof(uint32_t) * (size_t)B);
    uint32_t *crr = (uint32_t *)malloc(sizeof(uint32_t) * (size_t)B);
    uint8_t  *cph = (uint8_t *)malloc((size_t)B);
    uint32_t *sc  = (uint32_t *)malloc(sizeof(uint32_t) * (size_t)B);
    uint32_t *sp  = (uint32_t *)malloc(sizeof(uint32_t) * (size_t)B);
    uint32_t *fc  = (uint32_t *)malloc(sizeof(uint32_t) * (size_t)B);
    uint32_t *fp  = (uint32_t *)malloc(sizeof(uint32_t) * (size_t)B);
    uint64_t *sa  = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)B);
    uint64_t *sb  = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)B);
    S1Mask   *M   = (S1Mask *)calloc((size_t)n_lns_masks, sizeof(S1Mask));
    if (!cv || !crr || !cph || !sc || !sp || !fc || !fp || !sa || !sb || !M) { fprintf(stderr, "joint: out of memory\n"); exit(7); }
    S1Joint J; memset(&J, 0, sizeof J);
    J.C = C;
    S1Leaf *tmpl = NULL; size_t tmpl_cap = 0;
    int rc_out = 0;
    /* the invariants the per-mask snapshot relies on (run_cap_with_lns fixes s0(W17L)[28,24,13] for every candidate) */
    const uint32_t ref_dW16 = 0u - (s0(orig_w17l ^ H32) - s0(orig_w17l));
    const uint32_t ref_fix  = (~s0(orig_w17l)) & 0x11002000u;

    int stage = 0;                 /* 0: phase-1 loop, 1: phase-2 decision, 2: phase-2 (pref==free), 3: phase-2 (f-LCG), 4: done */
    uint64_t gi = 0, gj = 0;
    uint32_t f_state = 0u;
    int finished = 0;
    int cur_B = (B < 64) ? B : 64;       /* adaptive blocks 64,128,..,B: an early stop wastes at most one small block of S1 */
    while (!finished && !check_stop(C)) {
        if (C->ext_cancel && C->ext_cancel(C->ext_cancel_cookie)) { C->ext_cancelled = 1; C->timed_out = 1; break; }
        if (C->max_secs > 0.0 && elapsed_sec(&C->t_start) >= C->max_secs) { C->timed_out = 1; break; }
        /* ---- (1) gather the next block of candidates, exactly as the legacy loops visit them ---- */
        int n = 0;
        while (n < cur_B && stage < 4) {
            uint32_t delta = 0u; int ph = 0;
            if (stage == 0) {
                if (gi >= phase1_n) { stage = 1; continue; }
                uint32_t idx = p_state;
                p_state = (p_state * 1664525u + 1013904223u) & p_mask;
                delta = s1x_expand(idx, p_bits, p_free);
                gi++; ph = 1;
            } else if (stage == 1) {
                if (rr_done < budget) {
                    if (pm_eq_fm) { gi = phase1_n; stage = 2; } else { gj = 0; f_state = 0u; stage = 3; }
                } else stage = 4;
                continue;
            } else if (stage == 2) {
                if (!(gi < total_p && rr_done < budget)) { stage = 4; continue; }
                uint32_t idx = p_state;
                p_state = (p_state * 1664525u + 1013904223u) & p_mask;
                delta = s1x_expand(idx, p_bits, p_free);
                gi++; ph = 2;
            } else {
                if (!(gj < total_f && rr_done < budget)) { stage = 4; continue; }
                uint32_t idx = f_state;
                f_state = (f_state * 1664525u + 1013904223u) & f_mask;
                gj++;
                if ((idx >> p_free) == 0u) continue;     /* legacy: skipped without consuming an rr index */
                delta = s1x_expand(idx, f_bits, f_free);
                ph = 2;
            }
            uint32_t _cand = orig_w17l ^ delta;
            uint32_t _diff_s0 = (s0(_cand) & 0x11002000u) ^ want_s0;
            int _s0_ok = 1;
            for (int _k = 0; _k < 3; _k++) {
                if ((_diff_s0 >> fix_s0bit[_k]) & 1u) {
                    if (fix_b[_k] >= 0) _cand ^= (1u << fix_b[_k]);
                    else { _s0_ok = 0; break; }
                }
            }
            if (!_s0_ok) { rr_done++; continue; }        /* legacy: break out of RUN_ONE_W17, then rr_done++ */
            if ((0u - (s0(_cand ^ H32) - s0(_cand))) != ref_dW16 || ((~s0(_cand)) & 0x11002000u) != ref_fix) {
                fprintf(stderr, "S1X: FATAL dW16/w16_fix invariant violated for candidate %08x (rr=%llu)\n", _cand, (unsigned long long)rr_done);
                exit(9);
            }
            cv[n] = _cand; crr[n] = (uint32_t)rr_done; cph[n] = (uint8_t)ph; n++;
            rr_done++;
        }
        if (n == 0) break;
        g_s1x.blocks++; g_s1x.cands += (uint64_t)n;

        /* ---- (2) sort the block by rev32(W17L); ONE joint DFS per admissible LNS mask ---- */
        s1x_sort_cands(cv, n, sa, sb, sc, sp);
        J.lb_n = 0;
        int stopS1 = 0;
        for (int li = 0; li < n_lns_masks && !stopS1; li++) {
            const uint32_t *jc = sc, *jp = sp; int m = n;
            if (__builtin_popcount((unsigned)li) > 1) {  /* legacy: masks with >1 bit only for rr <= 16 */
                m = 0;
                for (int i = 0; i < n; i++) if ((uint64_t)crr[sp[i]] <= 16ULL) { fc[m] = sc[i]; fp[m] = sp[i]; m++; }
                jc = fc; jp = fp;
            }
            if (m == 0) continue;
            S1Mask *Mi = &M[li];
            if (!Mi->ready) {
                uint32_t _fm = 0u;
                for (int _j = 0; _j < nlns; _j++) if ((li >> _j) & 1) _fm |= (1u << lns_bits[_j]);
                C->EL15 = orig_el15 ^ _fm;
                C->ER15 = orig_er15 ^ _fm;
                C->W17L = orig_w17l;
                int _rc = s1_prelude(C);
                if (_rc < 0) { rc_out = _rc; stopS1 = 2; break; }
                s1x_snap(Mi, C);
                s1d_init(&Mi->D, C);
                Mi->ready = 1;
                g_s1x.masks_init++;
            }
            J.D = &Mi->D; J.cand = jc; J.pos = jp; J.li = (uint32_t)li; J.stop = 0;
            uint64_t nodes0 = J.nodes;
            s1j_list(&J, 0, Mi->D.sid0, 0, m, 0u);
            C->s1_nodes += J.nodes - nodes0;
            if (J.stop) stopS1 = 1;
        }
        if (stopS1 == 2) break;                      /* prelude error: legacy returns it out of run_single_shot */
        if (stopS1) break;                           /* time-out while collecting: nothing of this block was executed */
        if (J.lb_n > g_s1x.maxleafbuf) g_s1x.maxleafbuf = J.lb_n;

        /* ---- (3) restore the ORIGINAL execution order: (candidate position, mask, E14L-DFS order) ---- */
        if (J.lb_n > tmpl_cap) {
            tmpl_cap = J.lb_cap;
            tmpl = (S1Leaf *)realloc(tmpl, tmpl_cap * sizeof(S1Leaf));
            if (!tmpl) { fprintf(stderr, "joint: out of memory\n"); exit(7); }
        }
        s1x_sort_leaves(J.lb, tmpl, J.lb_n, ((uint32_t)(n - 1) << 5) | 31u);

        /* ---- (4) execute S2.. in the original order ---- */
        int last_pos = -1, stopped = 0;
        for (size_t k = 0; k < J.lb_n; k++) {
            if (check_stop(C) || C->s1_leaves >= C->lim_s1_leaves) { stopped = 1; break; }
            uint32_t posli = J.lb[k].posli;
            int p = (int)(posli >> 5); uint32_t li = posli & 31u;
            last_pos = p;
            s1x_leaf_exec(C, &M[li], cv[p], J.lb[k].e14l, crr[p], li);
        }
        if (!stopped && check_stop(C)) stopped = 1;
        int upto = stopped ? (last_pos + 1) : n;     /* a stop: count only the candidates the legacy loop had started */
        C->uniq_w17 += (uint64_t)upto;
        for (int i = 0; i < upto; i++) { if (cph[i] == 1) C->w17_phase1_done++; else C->w17_phase2_done++; }
        if (stopped) break;
        if (stage >= 4) break;
        if (cur_B < B) { cur_B *= 2; if (cur_B > B) cur_B = B; }
    }
    g_s1x.nodes = J.nodes; g_s1x.checks = J.checks; g_s1x.leaves = J.leaves;
    for (int li = 0; li < n_lns_masks; li++) if (M[li].ready) {
        g_s1x.fills += M[li].D.fills;
        for (int b = 0; b <= 32; b++) g_s1x.states += M[li].D.n[b];
        s1d_free(&M[li].D);
    }
    free(J.lb); free(tmpl);
    free(cv); free(crr); free(cph); free(sc); free(sp); free(fc); free(fp); free(sa); free(sb); free(M);
    if (rc_out < 0) return rc_out;
    return C->wins;
}

static int run_cap_with_lns(CloserCtx *C, int do_e15_lns, int n_reroll_w17, uint32_t w17_lock_mask) {
    if (!g_s1_joint) return run_cap_with_lns_legacy(C, do_e15_lns, n_reroll_w17, w17_lock_mask);
    return run_cap_with_lns_joint(C, do_e15_lns, n_reroll_w17, w17_lock_mask);
}

static int run_tpu_direct_candidate(CloserCtx *C, uint32_t el14_cand, uint32_t w16l_cand) {
    C->dA14 = C->AR14 - C->AL14;
    C->dE15 = C->ER15 - C->EL15;
    C->W17R = C->W17L ^ H32;
    uint32_t dA14_chk = (maj32(C->A17, C->AR16, C->AR15) - maj32(C->A17, C->AL16, C->AL15)) - H32;
    if (C->dA14 != dA14_chk) return -1;
    C->dE14 = 0u - (C->dA14 + (S1(C->ER17) - S1(C->EL17)) + (ch32(C->ER17, C->ER16, C->ER15) - ch32(C->EL17, C->EL16, C->EL15)));

    uint32_t t2_17L = S0(C->AL16) + maj32(C->AL16, C->AL15, C->AL14);
    uint32_t t2_17R = S0(C->AR16) + maj32(C->AR16, C->AR15, C->AR14);
    C->A13L = C->EL17 - C->A17 + t2_17L; C->A13R = C->ER17 - C->A17 + t2_17R;
    uint32_t t2_16L = S0(C->AL15) + maj32(C->AL15, C->AL14, C->A13L);
    uint32_t t2_16R = S0(C->AR15) + maj32(C->AR15, C->AR14, C->A13R);
    C->A12L = C->EL16 - C->AL16 + t2_16L; C->A12R = C->ER16 - C->AR16 + t2_16R;
    uint32_t t2_15L = S0(C->AL14) + maj32(C->AL14, C->A13L, C->A12L);
    uint32_t t2_15R = S0(C->AR14) + maj32(C->AR14, C->A13R, C->A12R);
    C->A11L = C->EL15 - C->AL15 + t2_15L; C->A11R = C->ER15 - C->AR15 + t2_15R;
    if (C->A11L != C->A11R) return -1;

    uint32_t s0w17 = s0(C->W17L), s1w17 = s1(C->W17L);
    C->dW16 = 0u - (s0(C->W17R) - s0w17);
    C->dW12 = 0u - (s1(C->W17R) - s1w17);
    C->w16_fix_val = (~s0w17) & 0x11002000u;
    C->w12_zc_val  = (~s1w17) & 0x00205000u;

    C->c10L = S0(C->A13L) + maj32(C->A13L, C->A12L, C->A11L) - C->AL14;
    C->c10R = S0(C->A13R) + maj32(C->A13R, C->A12R, C->A11R) - C->AR14;
    C->K_E13L = C->A17 - t2_17L - S1(C->EL16) - K39[17] - C->W17L;
    C->K_E13R = C->A17 - t2_17R - S1(C->ER16) - K39[17] - C->W17R;
    C->K_A9L  = S0(C->A12L) - C->A13L; C->K_A9R  = S0(C->A12R) - C->A13R;
    C->K_U12L = C->AL16 - t2_16L - S1(C->EL15) - K39[16];
    C->K_U12R = C->AR16 - t2_16R - S1(C->ER15) - K39[16];
    C->K_V8L  = S0(C->A11L) - C->A12L; C->K_V8R  = S0(C->A11R) - C->A12R;
    C->K_V8L_adj = C->K_V8L + C->dW16 + H32;

    C->EL14 = el14_cand; C->ER14 = el14_cand + C->dE14;
    C->A10L = C->EL14 + C->c10L; C->A10R = C->ER14 + C->c10R;
    C->E13L = C->K_E13L - ch32(C->EL16, C->EL15, C->EL14);
    C->E13R = C->K_E13R - ch32(C->ER16, C->ER15, C->ER14);
    C->A9L  = C->K_A9L + C->E13L + maj32(C->A12L, C->A11L, C->A10L);
    C->A9R  = C->K_A9R + C->E13R + maj32(C->A12R, C->A11R, C->A10R);
    uint32_t z31 = (C->A9R - C->A9L - C->dW16) & 0x7fffffffu;
    int m6 = decode_cone6(z31);
    if (m6 < 0) return 0;
    C->U12L = C->K_U12L - ch32(C->EL15, C->EL14, C->E13L);
    C->U12R = C->K_U12R - ch32(C->ER15, C->ER14, C->E13R);
    C->V8L  = C->K_V8L + C->U12L + maj32(C->A11L, C->A10L, C->A9L);
    C->V8R  = C->K_V8R + C->U12R + maj32(C->A11R, C->A10R, C->A9R);
    if ((C->V8R - C->V8L) != (C->dW16 + H32)) return 0;

    C->s0_a8_req = m6 & 7; C->s1_e8_req = (m6 >> 3) & 7;
    C->dA10 = C->A10R - C->A10L;
    C->dS0_A10 = S0(C->A10R) - S0(C->A10L);
    C->dS1_E14 = S1(C->ER14) - S1(C->EL14);
    C->RHS_D11 = 0u - (C->dE15 + C->dS0_A10 - C->dS1_E14);
    C->s1_leaves++;

    if (w16l_cand == 0xffffffffu) {
        FUSE_PREP(C);
        dfs_w16l(C, 0, 0u, 0u, 0u, 0u, 1, 1, 1, 0, 0 FUSE_INIT_ARGS);
        return C->wins;
    }
    uint32_t w16r = w16l_cand ^ 0x11002000u;
    if ((w16l_cand & 0x11002000u) != C->w16_fix_val) return 0;
    uint32_t s0w16 = s0(w16l_cand);
    if (((s0w16 >> 17) & 1u) != 1u || ((s0w16 >> 25) & 1u) != 0u || ((s0w16 >> 27) & 1u) != 1u) return 0;
    uint32_t a8l = C->V8L - w16l_cand, a8r = a8l ^ H32;
    uint32_t e12l = C->U12L - w16l_cand, e12r = C->U12R - w16r;
    if (__builtin_popcount(e12l ^ e12r) > C->max_he12) return 0;
    uint32_t dmaj11 = maj32(C->A10R, C->A9R, a8r) - maj32(C->A10L, C->A9L, a8l);
    uint32_t dch15  = ch32(C->ER14, C->E13R, e12r) - ch32(C->EL14, C->E13L, e12l);
    if ((dmaj11 - dch15) != C->RHS_D11) return 0;
    uint32_t s0a8 = S0(a8l);
    if (((s0a8 >> 9) & 1u) != (uint32_t)(C->s0_a8_req & 1)) return 0;
    if (((s0a8 >> 18) & 1u) != (uint32_t)((C->s0_a8_req >> 1) & 1)) return 0;
    if (((s0a8 >> 29) & 1u) != (uint32_t)((C->s0_a8_req >> 2) & 1)) return 0;
    C->s2_leaves++;
    run_stage3(C, w16l_cand, e12l, e12r, a8l);
    return C->wins;
}

static void print_summary(const CloserCtx *C, int rc) {
    double dt = elapsed_sec(&C->t_start);
    printf("S3_128_DIAG tag=%s r13_kill=%llu dfs_nodes=%llu trop_prunes=%llu ds1_b6_kill=%llu ds1_hi_kill=%llu de10_assert_fail=%llu\n", C->tag, (unsigned long long)C->s3_r13_kill, (unsigned long long)C->s3_dfs_nodes, (unsigned long long)C->s3_trop_prunes, (unsigned long long)C->s3_ds1_b6_kill, (unsigned long long)C->s3_ds1_hi_kill, (unsigned long long)C->s3_de10_assert_fail);
    printf("S2_FUSE_DIAG tag=%s fuse=%d mode=%d odd_b0=%d s2_fuse_pruned=%llu s2_odd_pruned=%llu\n", C->tag, (int)(FUSE_S3DET), (int)(FUSE_S3DET_MODE), (int)(FUSE_ODD_B0), (unsigned long long)C->s2_fuse_pruned, (unsigned long long)C->s2_odd_pruned);
    printf("S1_JOINT_DIAG tag=%s joint=%d block=%d blocks=%llu cands=%llu joint_nodes=%llu leaf_checks=%llu leaves=%llu masks=%llu dfa_states=%llu dfa_fills=%llu leafbuf_max=%llu\n",
           C->tag, g_s1_joint, g_s1_block, (unsigned long long)g_s1x.blocks, (unsigned long long)g_s1x.cands, (unsigned long long)g_s1x.nodes,
           (unsigned long long)g_s1x.checks, (unsigned long long)g_s1x.leaves, (unsigned long long)g_s1x.masks_init,
           (unsigned long long)g_s1x.states, (unsigned long long)g_s1x.fills, (unsigned long long)g_s1x.maxleafbuf);
    printf("CARW12_DIAG tag=%s allow_carried_w12=%d wins_cf=%d wins_car=%d full39_cf=%d full39_car=%d b9_cf=%llu b9_car=%llu m9_cf=%llu m9_car=%llu s5_ms=%.4f s6_ms=%.4f\n",
           C->tag, C->allow_carried_w12, C->wins_cf, C->wins_car, C->full39_cf, C->full39_car,
           (unsigned long long)C->s6_b9_cf, (unsigned long long)C->s6_b9_car,
           (unsigned long long)C->s6_m9_cf, (unsigned long long)C->s6_m9_car,
           (double)C->s5_ns * 1e-6, (double)C->s6_ns * 1e-6);
    printf("SUMMARY tag=%s rc=%d wins=%d full39=%d max_hwE11=%d max_hwE11_odd=%d timed_out=%d wall=%.4fs | "
           "S1(nodes=%llu leaves=%llu) S2(nodes=%llu leaves=%llu) "
           "S3(calls=%llu even_skip=%llu unsat=%llu skip_lt=%llu ge20_w16=%llu leaves=%llu) "
           "S4(calls=%llu ffail=%llu rfail=%llu dp4=%llu leaves=%llu) "
           "S5(calls=%llu rfail=%llu m3fail=%llu m4fail=%llu m4pass=%llu blk_prune=%llu leaves=%llu r10ok=%llu) "
           "S6(calls=%llu rfail=%llu dp12=%llu dp12_parents=%llu dp12_uniq=%llu b9_hits=%llu m9_hits=%llu nodes=%llu leaves=%llu) "
           "uniq_w17=%llu uniq_ge20=%llu p1=%llu p2=%llu pspace=%llu fspace=%llu\n",
           C->tag, rc, C->wins, C->wins_full39, C->max_hw_e11_seen, C->max_hw_e11_odd_seen, C->timed_out, dt,
           (unsigned long long)C->s1_nodes, (unsigned long long)C->s1_leaves,
           (unsigned long long)C->s2_nodes, (unsigned long long)C->s2_leaves,
           (unsigned long long)C->s3_calls, (unsigned long long)C->s3_even_skip, (unsigned long long)C->s3_unsat,
           (unsigned long long)C->s3_skipped_lt_min, (unsigned long long)C->s3_ge20_w16, (unsigned long long)C->s3_leaves,
           (unsigned long long)C->s4_calls, (unsigned long long)C->s4_fast_fail, (unsigned long long)C->s4_reach_fail,
           (unsigned long long)C->s4_dp4_pass, (unsigned long long)C->s4_leaves,
           (unsigned long long)C->s5_calls, (unsigned long long)C->s5_reach_fail,
           (unsigned long long)C->s5_m3_fail, (unsigned long long)C->s5_m4_fail, (unsigned long long)C->s5_m4_pass,
           (unsigned long long)C->s5_blk_prunes, (unsigned long long)C->s5_leaves, (unsigned long long)C->s5_r10_pass,
           (unsigned long long)C->s6_calls, (unsigned long long)C->s6_reach_fail, (unsigned long long)C->s6_dp12_pass,
           (unsigned long long)C->s6_dp12_parents, (unsigned long long)C->s6_dp12_parents_uniq,
           (unsigned long long)C->s6_bits9_hits, (unsigned long long)C->s6_m9_hits,
           (unsigned long long)C->s6_nodes, (unsigned long long)C->s6_leaves,
           (unsigned long long)C->uniq_w17, (unsigned long long)C->uniq_ge20,
           (unsigned long long)C->w17_phase1_done, (unsigned long long)C->w17_phase2_done,
           (unsigned long long)C->w17_space_p, (unsigned long long)C->w17_space_f);
    fflush(stdout);
}


/* Silence unused helper warnings cleanly when compiled as an embedded library. */
__attribute__((unused)) static void closer_v65_unused_refs(void) {
    (void)&print_summary;
    (void)&run_tpu_direct_candidate;
}

static pthread_once_t g_closer_v65_once = PTHREAD_ONCE_INIT;
static int g_closer_v65_init_rc = 0;

static void closer_v65_do_init_once(void) {
    init_tables();
    s1d_tables_init();
    g_closer_v65_init_rc = 0;
}

int closer_v65_lib_init(void) {
    pthread_once(&g_closer_v65_once, closer_v65_do_init_once);
    return g_closer_v65_init_rc;
}

struct CloserV65Handle {
    CloserCtx ctx;
};

CloserV65Handle *closer_v65_handle_create(void) {
    if (closer_v65_lib_init() != 0) return NULL;
    CloserV65Handle *h = (CloserV65Handle *)calloc(1, sizeof(CloserV65Handle));
    return h;
}

void closer_v65_handle_destroy(CloserV65Handle *h) {
    free(h);
}

int closer_v65_lib_probe(CloserV65Handle *h,
                         const uint32_t w14[14],
                         const CloserV65Params *p,
                         CloserV65Result *out) {
    if (!h || !w14 || !p || !out) return -1;
    if (closer_v65_lib_init() != 0) return -2;
    memset(out, 0, sizeof(*out));
    CloserCtx *C = &h->ctx;
    memset(C, 0, sizeof(*C));
    C->AL14 = w14[0];  C->AR14 = w14[1];
    C->AL15 = w14[2];  C->AR15 = w14[3];
    C->AL16 = w14[4];  C->AR16 = w14[5];
    C->A17  = w14[6];
    C->EL15 = w14[7];  C->ER15 = w14[8];
    C->EL16 = w14[9];  C->ER16 = w14[10];
    C->EL17 = w14[11]; C->ER17 = w14[12];
    C->W17L = w14[13];

    C->max_he12 = p->max_he12;
    C->min_he11 = p->min_he11;
    C->require_odd_de11 = p->req_odd;
    C->max_wins = (p->max_wins > 0) ? p->max_wins : 1;
    C->max_secs = p->max_secs;
    C->allow_carried_w12 = p->allow_carried_w12;
    C->lim_el11_per_w16 = p->lim_el11_per_w16 ? p->lim_el11_per_w16 : 65536ULL;
    C->lim_el10_per_el11 = p->lim_el10_per_el11 ? p->lim_el10_per_el11 : 65536ULL;
    C->lim_el9_per_el10 = p->lim_el9_per_el10 ? p->lim_el9_per_el10 : 16384ULL;
    C->lim_el8_per_el9 = p->lim_el8_per_el9 ? p->lim_el8_per_el9 : 64ULL;
    C->lim_dp12_per_parent = p->lim_dp12_per_parent;
    C->lim_s1_leaves = p->lim_s1_leaves ? p->lim_s1_leaves : 100000000ULL;
    C->lim_s2_leaves = p->lim_s2_leaves ? p->lim_s2_leaves : 100000000ULL;
    C->ext_cancel = p->cancel_fn;
    C->ext_cancel_cookie = p->cancel_cookie;
    C->silent = 1;
    C->out_dir = NULL;
    C->tag = "fiber_v65";

    g_s1_joint = p->s1_joint ? 1 : 0;
    g_s1_block = (p->s1_block >= 16) ? p->s1_block : 4096;
    g_s1x_verify = 0;

    int rc = run_cap_with_lns(C, p->do_e15_lns, p->n_reroll_w17, p->w17_lock_mask);
    double dt = elapsed_sec(&C->t_start);

    out->rc = rc;
    out->wins = C->wins;
    out->wins_full39 = C->wins_full39;
    out->wins_cf = C->wins_cf;
    out->wins_car = C->wins_car;
    out->full39_cf = C->full39_cf;
    out->full39_car = C->full39_car;
    out->timed_out = C->timed_out;
    out->cancelled = C->ext_cancelled;
    out->max_hw_e11 = C->max_hw_e11_seen;
    out->max_hw_e11_odd = C->max_hw_e11_odd_seen;
    out->wall_s = dt;
    out->s1_nodes = C->s1_nodes;
    out->s1_leaves = C->s1_leaves;
    out->s2_nodes = C->s2_nodes;
    out->s2_leaves = C->s2_leaves;
    out->s3_calls = C->s3_calls;
    out->s3_even_skip = C->s3_even_skip;
    out->s3_unsat = C->s3_unsat;
    out->s3_sat = (C->s3_calls >= C->s3_even_skip + C->s3_unsat)
                      ? (C->s3_calls - C->s3_even_skip - C->s3_unsat)
                      : 0ULL;
    out->s3_skip_lt = C->s3_skipped_lt_min;
    out->s3_ge20_w16 = C->s3_ge20_w16;
    out->s3_leaves = C->s3_leaves;
    out->s4_calls = C->s4_calls;
    out->s4_dp4_pass = C->s4_dp4_pass;
    out->s4_leaves = C->s4_leaves;
    out->s5_calls = C->s5_calls;
    out->s5_leaves = C->s5_leaves;
    out->s6_calls = C->s6_calls;
    out->s6_dp12_pass = C->s6_dp12_pass;
    out->s6_b9_hits = C->s6_bits9_hits;
    out->s6_m9_hits = C->s6_m9_hits;
    out->s6_leaves = C->s6_leaves;
    out->uniq_w17 = C->uniq_w17;
    out->uniq_ge20 = C->uniq_ge20;
    out->first_win = C->first_win;
    return rc;
}
