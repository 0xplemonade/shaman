/* ============================================================================
 * closer_v7p2_jointe8.c (H158: v7p1 + Lamb Wave 62B JointE8DP + +2^21 dW12_tgt + Markov P(E7|S1_pin))
 *   v7p3_audited = v7p2_jointe8 + H171 explicit dW12==-ds1(W17), dW31/dW32 checks,
 *                  exact 6-word dp12_ht parent dedup (65536 slots, 0 collision risk),
 *                  --require-full39=0|1, --prefer-s14-neg-s12=0|1, W64 xor4/e12_00/hwA10 telemetry.
 *   Credits: Lamb (@lamb356), Dariia Porechna (@dariolina, Yukon ef0e26f8-c821-488c-9326-8eaf0b223028),
 *            CyberAxe (@Jbenisek).
 *   v7p1 = v7_e15fix + H123 dE15 borrow-preservation guard + H123 W17L-LNS (--w17-lns=0|1)
 *        + Lamb exact 0-FN lo_ctz==0 (lo6==0) gate + 128 B LUT_R10_BLK + m9_constr diagnostics
 *        + explicit Wave 61B 3-constraint assertions inside verify_and_emit_core.
 *   Explicit Attribution:
 *     - Lamb (@lamb356)
 *     - Dariia Porechna (@dariolina, valid Yukon submission ef0e26f8-c821-488c-9326-8eaf0b223028)
 *     - CyberAxe (@Jbenisek)
 *     - Devon Jonte (devonjonte/hash-collision-frontier)
 *   v7 = S46 closer_v6.5 + H90 (Joint-S1 MN + EXACT64_A8_FULL + W24xW11xW12) + H55 (s3_r8_lut)
 *   Base v6.5 notes:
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
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
#include "closer_v7p8_wave84.h"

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
#ifndef USE_S3_R8_LUT
/* 1 = H55 ShinkaEvolve 18 KB byte-parallel COUPLED_128 transition LUT */
#define USE_S3_R8_LUT 1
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
static uint8_t  LUT_R10_BLK[8][16];   /* 128 B: exact 4-state r10 block transition, idx=((s1r-s1l-t10b+2)<<1)|xe9b */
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
    /* 128 B exact r10 block transition LUT: base = s1r - s1l - t10b in {-2..1}, xe9b in {0,1} */
    for (int bi = 0; bi < 4; bi++) {
        int base = bi - 2;
        for (int xb = 0; xb < 2; xb++) {
            int d_lo = xb ? -1 : 0, d_hi = xb ? 1 : 0;
            for (int m4 = 0; m4 < 16; m4++) {
                int nm = 0;
                for (int ci = 0; ci < 4; ci++) {
                    if (!((m4 >> ci) & 1)) continue;
                    int c = ci - 2;
                    for (int d = d_lo; d <= d_hi; d++) {
                        int v = d + base + c;
                        if (!(v & 1)) {
                            int nc = v >> 1;
                            if (nc >= -2 && nc <= 1) nm |= (1 << (nc + 2));
                        }
                    }
                }
                LUT_R10_BLK[(bi << 1) | xb][m4] = (uint8_t)nm;
            }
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

/* ============================================================================
 * H90 Exact W24 (+Z0 = 0x06020000) Distribution Table & Exact GF(2) Sampler
 *   Computed deterministically in ~1-2 ms at startup (only when needed).
 *   Self-verified: sum of multiplicities == 2^32, |outputs| == 155,392.
 * ============================================================================ */
#define W24_HT_BITS 19
#define W24_HT_SIZE (1u << W24_HT_BITS)
#define W24_HT_MASK (W24_HT_SIZE - 1u)

static uint32_t g_w24_keys[W24_HT_SIZE];
static uint32_t g_w24_cnts[W24_HT_SIZE];
static uint8_t  g_w24_used[W24_HT_SIZE];
static uint32_t g_w24_unique = 0u;
static uint64_t g_w24_total  = 0ULL;
static int      g_w24_ready  = 0;

static uint32_t g_M_s1[32];
/* Store admissible dx for Z0 so exact GF(2) sampling of w24L works for rare needs too */
#define W24_MAX_DX 2048
static uint32_t g_w24_dx_list[W24_MAX_DX];
static int      g_w24_dx_n = 0;

static inline void w24_ht_add(uint32_t key, uint32_t cnt) {
    uint32_t h = (key * 0x9e3779b1u) >> (32 - W24_HT_BITS);
    for (;;) {
        if (!g_w24_used[h]) {
            g_w24_used[h] = 1;
            g_w24_keys[h] = key;
            g_w24_cnts[h] = cnt;
            g_w24_unique++;
            g_w24_total += (uint64_t)cnt;
            return;
        }
        if (g_w24_keys[h] == key) {
            g_w24_cnts[h] += cnt;
            g_w24_total += (uint64_t)cnt;
            return;
        }
        h = (h + 1u) & W24_HT_MASK;
    }
}

static inline int w24_ht_contains(uint32_t key) {
    uint32_t h = (key * 0x9e3779b1u) >> (32 - W24_HT_BITS);
    while (g_w24_used[h]) {
        if (g_w24_keys[h] == key) return 1;
        h = (h + 1u) & W24_HT_MASK;
    }
    return 0;
}

static void w24_enum_dx(uint32_t d, int b, int c_prev, uint32_t acc) {
    if (b == 32) {
        if (g_w24_dx_n < W24_MAX_DX) g_w24_dx_list[g_w24_dx_n++] = acc;
        else { fprintf(stderr, "FATAL: W24_MAX_DX overflow\n"); exit(2); }
        return;
    }
    int db = (int)((d >> b) & 1u);
    for (int delta_b = 0; delta_b < 2; delta_b++) {
        int gb = db ^ delta_b;
        if (b == 0 && gb != 0) continue;
        if (b > 0 && (c_prev ^ gb) == 1 && ((acc >> (b - 1)) & 1u) == 0u) continue;
        w24_enum_dx(d, b + 1, gb, acc | ((uint32_t)delta_b << b));
    }
}

static void init_w24_table(void) {
    if (g_w24_ready) return;
    memset(g_w24_used, 0, sizeof(g_w24_used));
    g_w24_unique = 0u;
    g_w24_total = 0ULL;
    g_w24_dx_n = 0;

    for (int r = 0; r < 32; r++) {
        uint32_t row = 0u;
        for (int c = 0; c < 32; c++) {
            if ((s1(1u << c) >> r) & 1u) row |= (1u << c);
        }
        g_M_s1[r] = row;
    }
    w24_enum_dx(Z0, 0, 0, 0u);

    for (int di = 0; di < g_w24_dx_n; di++) {
        uint32_t dx = g_w24_dx_list[di];
        uint32_t dy = s1(dx);
        int ones_x[32], nx = 0;
        int ones_y[32], ny = 0;
        for (int b = 0; b < 31; b++) {
            if ((dx >> b) & 1u) ones_x[nx++] = b;
            if ((dy >> b) & 1u) ones_y[ny++] = b;
        }
        uint32_t gin = Z0 ^ dx;

        uint32_t piv_row[32], piv_fm[32];
        uint8_t  piv_cb[32], piv_has[32];
        memset(piv_has, 0, sizeof(piv_has));
        int npiv = 0;

        uint32_t syz_fm[64];
        uint8_t  syz_cb[64];
        int nsyz = 0;

        for (int i = 0; i < nx; i++) {
            int b = ones_x[i];
            uint32_t row = 1u << b;
            uint8_t cb = (uint8_t)((gin >> (b + 1)) & 1u);
            uint32_t fm = 0u;
            while (row) {
                int msb = 31 - __builtin_clz(row);
                if (piv_has[msb]) { row ^= piv_row[msb]; cb ^= piv_cb[msb]; fm ^= piv_fm[msb]; }
                else { piv_has[msb] = 1; piv_row[msb] = row; piv_cb[msb] = cb; piv_fm[msb] = fm; npiv++; break; }
            }
            if (!row) { syz_fm[nsyz] = fm; syz_cb[nsyz] = cb; nsyz++; }
        }
        for (int i = 0; i < ny; i++) {
            int b = ones_y[i];
            uint32_t row = g_M_s1[b];
            uint8_t cb = 0u;
            uint32_t fm = 1u << i;
            while (row) {
                int msb = 31 - __builtin_clz(row);
                if (piv_has[msb]) { row ^= piv_row[msb]; cb ^= piv_cb[msb]; fm ^= piv_fm[msb]; }
                else { piv_has[msb] = 1; piv_row[msb] = row; piv_cb[msb] = cb; piv_fm[msb] = fm; npiv++; break; }
            }
            if (!row) { syz_fm[nsyz] = fm; syz_cb[nsyz] = cb; nsyz++; }
        }

        uint32_t gpiv_fm[32];
        uint8_t  gpiv_cb[32], gpiv_has[32];
        memset(gpiv_has, 0, sizeof(gpiv_has));
        int ok = 1;
        for (int i = 0; i < nsyz; i++) {
            uint32_t fm = syz_fm[i];
            uint8_t cb = syz_cb[i];
            while (fm) {
                int msb = 31 - __builtin_clz(fm);
                if (gpiv_has[msb]) { fm ^= gpiv_fm[msb]; cb ^= gpiv_cb[msb]; }
                else { gpiv_has[msb] = 1; gpiv_fm[msb] = fm; gpiv_cb[msb] = cb; break; }
            }
            if (!fm && cb) { ok = 0; break; }
        }
        if (!ok) continue;

        uint32_t cnt = (npiv == 0) ? 0u : (1u << (32 - npiv)); /* Z0 has npiv >= 1 always */
        if (npiv == 0) { fprintf(stderr, "FATAL: npiv==0 in init_w24_table\n"); exit(2); }
        int free_bits[32], nfree = 0;
        int piv_order[32], npord = 0;
        for (int i = 0; i < ny; i++) {
            if (!gpiv_has[i]) free_bits[nfree++] = i;
        }
        for (int i = 31; i >= 0; i--) {
            if (gpiv_has[i]) piv_order[npord++] = i;
        }
        uint32_t nmask = 1u << nfree;
        for (uint32_t mask = 0; mask < nmask; mask++) {
            uint32_t gvec = 0u;
            for (int j = 0; j < nfree; j++) {
                if ((mask >> j) & 1u) gvec |= (1u << free_bits[j]);
            }
            for (int j = 0; j < npord; j++) {
                int pb = piv_order[j];
                uint32_t par = (uint32_t)__builtin_popcount(gvec & (gpiv_fm[pb] ^ (1u << pb))) & 1u;
                if ((uint32_t)gpiv_cb[pb] ^ par) gvec |= (1u << pb);
            }
            uint32_t gword = 0u, cur_g = 0u;
            int iy = 0;
            for (int b = 0; b < 32; b++) {
                gword |= (cur_g << b);
                if (iy < ny && b == ones_y[iy]) {
                    cur_g = (gvec >> iy) & 1u;
                    iy++;
                }
            }
            w24_ht_add(gword ^ dy, cnt);
        }
    }
    if (g_w24_total != (1ULL << 32) || g_w24_unique != 155392u) {
        fprintf(stderr, "FATAL: W24 table selftest failed: total=%llu unique=%u\n",
                (unsigned long long)g_w24_total, g_w24_unique);
        exit(2);
    }
    /* Verify every T1_SET element satisfies W24 membership */
    for (int i = 0; i < 8; i++) {
        uint32_t neg = 0u - T1_SET[i];
        if (!w24_ht_contains(neg)) {
            fprintf(stderr, "FATAL: W24 table missing -T1_SET[%d]=%08x\n", i, neg);
            exit(2);
        }
    }
    g_w24_ready = 1;
}

/* Exact GF(2) solver for D_{s1}(w24L; Z0) == need, testing up to max_samples solutions
 * against s0(W8L)[13,24,28] and (s1(w26L^H32)-s1(w26L))+dW12 == 0!
 * Guarantees exact solution discovery even for ultra-rare carried-W24 classes! */
static int solve_w8_exact_gf2(
    uint32_t need, uint32_t base24, uint32_t base26, uint32_t dW12,
    uint32_t want_s0_13, uint32_t want_s0_24, uint32_t want_s0_28,
    uint32_t *rng, uint32_t *out_w8l
) {
    for (int di = 0; di < g_w24_dx_n; di++) {
        uint32_t dx = g_w24_dx_list[di];
        uint32_t dy = s1(dx);
        uint32_t gword = need ^ dy;
        /* gword must be constant on every run between consecutive 1-bits of dy (bit 31 unconstrained) */
        int ok = 1;
        uint32_t cur_g = 0u;
        for (int b = 0; b < 32; b++) {
            if (((gword >> b) & 1u) != cur_g) { ok = 0; break; }
            if (b < 31 && ((dy >> b) & 1u)) cur_g = (gword >> (b + 1)) & 1u;
        }
        if (!ok) continue;

        uint32_t gin = Z0 ^ dx;
        uint32_t piv_row[32];
        uint8_t  piv_rhs[32], piv_has[32];
        memset(piv_has, 0, sizeof(piv_has));

        for (int b = 0; b < 31 && ok; b++) {
            if (!((dx >> b) & 1u)) continue;
            uint32_t row = 1u << b;
            uint8_t rhs = (uint8_t)((gin >> (b + 1)) & 1u);
            while (row) {
                int msb = 31 - __builtin_clz(row);
                if (piv_has[msb]) { row ^= piv_row[msb]; rhs ^= piv_rhs[msb]; }
                else { piv_has[msb] = 1; piv_row[msb] = row; piv_rhs[msb] = rhs; break; }
            }
            if (!row && rhs) ok = 0;
        }
        for (int b = 0; b < 31 && ok; b++) {
            if (!((dy >> b) & 1u)) continue;
            uint32_t row = g_M_s1[b];
            uint8_t rhs = (uint8_t)((gword >> (b + 1)) & 1u);
            while (row) {
                int msb = 31 - __builtin_clz(row);
                if (piv_has[msb]) { row ^= piv_row[msb]; rhs ^= piv_rhs[msb]; }
                else { piv_has[msb] = 1; piv_row[msb] = row; piv_rhs[msb] = rhs; break; }
            }
            if (!row && rhs) ok = 0;
        }
        if (!ok) continue;

        int free_bits[32], nfree = 0;
        int piv_order[32], npord = 0;
        for (int b = 0; b < 32; b++) {
            if (!piv_has[b]) free_bits[nfree++] = b;
            else piv_order[npord++] = b;
        }
        /* Sample up to 256 solutions (or ALL if nfree <= 8) from this exact coset */
        uint32_t max_tr = (nfree <= 8) ? (1u << nfree) : 256u;
        for (uint32_t tr = 0; tr < max_tr; tr++) {
            uint32_t rbits = (nfree <= 8) ? tr : xorshift32(rng);
            uint32_t w24L = 0u;
            for (int j = 0; j < nfree; j++) {
                if ((rbits >> j) & 1u) w24L |= (1u << free_bits[j]);
            }
            for (int j = npord - 1; j >= 0; j--) {
                int pb = piv_order[j];
                uint32_t par = (uint32_t)__builtin_popcount(w24L & (piv_row[pb] ^ (1u << pb))) & 1u;
                if ((uint32_t)piv_rhs[pb] ^ par) w24L |= (1u << pb);
            }
            if ((s1(w24L + Z0) - s1(w24L)) != need) continue;
            uint32_t cand = w24L - base24;
            uint32_t s0c = s0(cand);
            if (((s0c >> 13) & 1u) != want_s0_13) continue;
            if (((s0c >> 24) & 1u) != want_s0_24) continue;
            if (((s0c >> 28) & 1u) != want_s0_28) continue;
            uint32_t w26L = s1(w24L) + base26;
            if (((s1(w26L ^ H32) - s1(w26L)) + dW12) == 0u) {
                *out_w8l = cand;
                return 1;
            }
        }
    }
    return 0;
}

#if USE_S3_R8_LUT
/* H55 ShinkaEvolve byte-parallel exact 8-state (c_sum, c_r13) Moore transition LUTs */
static uint8_t s3_r8_lut[72][256];
static int8_t  s3_r_next0[72][8];
static int8_t  s3_r_next1[72][8];
static int     s3_lut_inited = 0;

static void s3_init_luts(void) {
    if (s3_lut_inited) return;
    for (int ki = 0; ki < 4; ki++) {
        int k0 = ki - 1;
        for (int cl = 0; cl < 3; cl++) {
            for (int cr = 0; cr < 3; cr++) {
                for (int r13b = 0; r13b < 2; r13b++) {
                    int cfg = ki * 18 + (cl * 3 + cr) * 2 + r13b;
                    uint8_t single[8];
                    for (int r = 0; r < 8; r++) {
                        int c_sum = (r >> 1) - 1;
                        int c_r13 = (r & 1) - 1;
                        int ksum = k0 + c_sum;
                        uint8_t om = 0u;
                        int8_t n0 = -1, n1 = -1;
                        for (int e10l = 0; e10l < 2; e10l++) {
                            int tr = (cr == 0) ? ((ksum + e10l) & 1) : (cr - 1);
                            int tl = (cl == 0) ? e10l : (cl - 1);
                            int s13 = (tr - tl) - r13b + c_r13;
                            if (!(s13 & 1)) {
                                int nc_r13 = ((s13 + 8) >> 1) - 4;
                                if (nc_r13 >= -1 && nc_r13 <= 0) {
                                    int nc_sum = ((ksum + e10l + 8) >> 1) - 4;
                                    int nr = ((nc_sum + 1) << 1) | (nc_r13 + 1);
                                    om |= (uint8_t)(1u << nr);
                                    if (n0 < 0) n0 = (int8_t)nr;
                                    else if (nr != n0) n1 = (int8_t)nr;
                                }
                            }
                        }
                        single[r] = om;
                        s3_r_next0[cfg][r] = n0;
                        s3_r_next1[cfg][r] = n1;
                    }
                    for (int m = 0; m < 256; m++) {
                        uint8_t om = 0u;
                        for (int r = 0; r < 8; r++) {
                            if ((m >> r) & 1) om |= single[r];
                        }
                        s3_r8_lut[cfg][m] = om;
                    }
                }
            }
        }
    }
    s3_lut_inited = 1;
}
#endif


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
    uint8_t  r12_reach[33];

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
    int allow_carried_w24_w11;
    int max_wins;
    int full39_t1, full39_keepw11_carw24, full39_carw11_t1, full39_carw11_carw24, full39_fail;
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
    uint64_t s5_lo_ctz_kill, s6_lo_ctz_kill;
    uint64_t ok26_dw11_calls, ok26_dw11_kills, ok26_w11_chk, ok26_w11_dead;
    uint64_t f3_calls, f3_kills, f3_ns;
    uint64_t f3ac_calls, f3ac_kills, f3ac_ns;
    uint64_t zeff_calls, zeff_kills;
    uint64_t v76_b0_calls, v76_b0_kills;
    uint64_t v76_ctz_calls, v76_ctz_kills;
    uint64_t v76_dp8_calls, v76_dp8_kills, v76_dw18_0_hits;
    uint64_t v76_xe10_ctz0, v76_xe10_hw_ge20, v76_xe10_hw_ge22;
    uint64_t v76_xe10_hw_hist[33];
    int      v76_max_hw_e10;
    uint64_t v77_r10dp64_calls, v77_r10dp64_kills, v77_r10dp64_pass;
    uint64_t v77_r10pre4_kills, v77_r10enum_kills;
    uint64_t v77_dch10_calls, v77_dch10_kills;
    uint64_t v77_xe11_hw_hist[33];
    uint64_t v77_xe11_hw_le18, v77_xe11_hw_ge20;
    int      v77_min_hw_e11, v77_max_hw_e11;
    /* Wave-84 closer_v7p8_wave84 telemetry & zero-malloc caches */
    uint64_t v84_s3_exact_calls, v84_s3_exact_kills, v84_s3_exact_mismatches;
    uint64_t v84_pmask_restarts_run, v84_el11_p20_uniq, v84_el11_dedup_skips;
    uint64_t v84_coset_checks, v84_coset_dedup_kills;
    uint32_t v84_pmask11_cur;
    int      v84_pmask_ri;
    int      v84_el11_dedup_on;
    uint32_t v84_el11_ht[2048];
    uint8_t  v84_el11_hu[2048];
    uint32_t v84_p20_ht[4096];
    uint8_t  v84_p20_hu[4096];
    uint64_t v84_coset_key[4096];
    uint8_t  v84_coset_st[4096]; /* 0=empty, 1=b11_unsat, 2=b11_ok */
    uint64_t f2acm9_calls, f2acm9_kills, f2u2_calls, f2u2_kills, f2ac_ns;
    uint64_t f1_checks, f1_kills;
    uint64_t gapjump_checks, gapjump_kills;
    uint64_t mitm4_calls, mitm4_pass, mitm4_e8_checked, mitm4_ns;
    uint64_t mitm4_d12_z_hits, mitm4_d12_nz_hits, mitm4_xw_uniq_total;
    uint32_t mitm4_xw_seen[32];
    int      mitm4_xw_cnt;
    uint64_t e15_lns_guard_skip;
    uint64_t w61b_fail, w61b_dw9_32_ok;
    uint64_t j8_calls, j8_pass, j8_e8_checked, j8_ds0_hits, j8_pos21_s6, j8_neg21_s6, j8_pos21_wins, j8_neg21_wins;
    uint64_t w64_xor4_s6, w64_nxor4_s6, w64_xor4_wins, w64_nxor4_wins;
    uint64_t w64_e12_00_lt14_wins, w64_dw12_fail, w64_dw31_32_fail, w64_full39_rejected;
    uint64_t w64_dp12_ht_collisions, w64_dp12_ht_full;
    int      w64_e12_00_min, w64_e12_00_max, w64_hw_a10_min, w64_hw_a10_max;
    double   j8_sum_p_e7, j8_sum_eq_d27z;
    uint64_t mc_de9_le12, mc_de9_ge13, mc_xe10_le12, mc_xe10_ge13;
    uint64_t mc_xe9_le12, mc_xe9_ge13, mc_s12_le12, mc_s12_ge13;
    uint64_t w17_lns_seeds, w17_lns_mut_ok, w17_lns_mut_fb;
    uint64_t s3_r13_kill;
    uint64_t s2_fuse_pruned, s2_odd_pruned;
    uint32_t f_rhs_d10, f_ka7c, f_neg_ds0;
    uint32_t f_k_de10;
    int      max_hw_e11_seen, max_hw_e11_odd_seen;
    int      lns_idx, reroll_idx;
    uint64_t uniq_w17, uniq_ge20, w17_phase1_done, w17_phase2_done;
    uint64_t w17_space_p, w17_space_f;

    uint64_t cur_el11, cur_el10, cur_el9, cur_dp12_parent, cur_el8;
    uint32_t dp12_ht_k[65536][6];
    uint8_t  dp12_ht_used[65536];
    uint64_t ge20_ht_a[131072];
    uint32_t ge20_ht_b[131072];
    uint8_t  ge20_ht_used[131072];
    uint32_t w17_ht[131072];
    uint8_t  w17_ht_used[131072];
    const char *out_dir;
    const char *tag;
    closer_v7p5_cancel_fn ext_cancel;
    const void *ext_cancel_cookie;
    int ext_cancelled;
    int silent;
    CloserV75Win first_win;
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


static _Thread_local int g_ok26_screen = 1;
static _Thread_local int g_f3_r13 = 1;
static _Thread_local int g_f2_ac = 1;
static _Thread_local int g_gapjump = 1;
static _Thread_local int g_mitm4 = 1;
static _Thread_local int g_mitm4_d12_nonzero = 1;
static _Thread_local int g_f3_ac_r11_b31 = 1;
static _Thread_local int g_zeff_screen = 1;
static _Thread_local int g_v76_b0_parity = 1;
static _Thread_local int g_v76_ctz_prefix = 1;
static _Thread_local int g_v76_r12_r11_dp8 = 1;
static _Thread_local int g_v77_r10_dp64 = 1;
static _Thread_local int g_v77_r10_pre4 = 1;
static _Thread_local int g_v77_r10_dch_enum_lim = 0;
static _Thread_local int g_v77_dch10_b31 = 1;
static _Thread_local int g_v84_s3_mode = 2; /* 0=LUT ref, 1=0-B ALU, 2=72-B seed72 */
static _Thread_local int g_v84_pmask_restarts = 1;
static _Thread_local uint64_t g_v84_pmask_seed = 0ULL;
static _Thread_local int g_v84_coset_dedup = 0;

static inline uint64_t v84_smix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline void v84_record_p20(CloserCtx *C, uint32_t el11) {
    uint32_t p20 = el11 & 0x000fffffu;
    uint32_t h = (uint32_t)(v84_smix64((uint64_t)p20) & 4095u);
    for (int step = 0; step < 32; step++) {
        uint32_t idx = (h + (uint32_t)step) & 4095u;
        if (!C->v84_p20_hu[idx]) {
            C->v84_p20_hu[idx] = 1u;
            C->v84_p20_ht[idx] = p20;
            C->v84_el11_p20_uniq++;
            return;
        }
        if (C->v84_p20_ht[idx] == p20) return;
    }
}

/* Returns 1 if newly inserted, 0 if duplicate (skips duplicate EL11 across pmask11 restarts). */
static inline int v84_mark_el11(CloserCtx *C, uint32_t el11) {
    uint32_t h = (uint32_t)(v84_smix64((uint64_t)el11) & 2047u);
    for (int step = 0; step < 32; step++) {
        uint32_t idx = (h + (uint32_t)step) & 2047u;
        if (!C->v84_el11_hu[idx]) {
            C->v84_el11_hu[idx] = 1u;
            C->v84_el11_ht[idx] = el11;
            return 1;
        }
        if (C->v84_el11_ht[idx] == el11) return 0;
    }
    return 1; /* table probe saturated: fail-open (0-FN) */
}

/* Exact 0-FN b<=11 m5_a17 coset invariance screen (64-state uint64_t DP over b=0..11).
 * Depends ONLY on (lns_idx, el14, w17l & 0xfff) since ds1(W17) mod 4096 == 0 and
 * dW16 / w16_fix_val / RHS_D11 / V8[0..11] / U12[0..11] / E13[0..11] / A9[0..11] are
 * 100% invariant across all W17L' = W17L + d_a17 with d_a17 == 0 (mod 4096). */
static int v84_s2_b11_feasible(uint32_t v8l, uint32_t u12l, uint32_t u12r,
                               uint32_t a10l, uint32_t a10r, uint32_t a9l, uint32_t a9r,
                               uint32_t el14, uint32_t er14, uint32_t e13l, uint32_t e13r,
                               uint32_t rhs_d11, uint32_t neg_ds0_a10, int req_odd) {
    /* State bit: (c_a8l<<5) | (c_e12l<<4) | (c_e12r<<3) | ((c_d11+2)<<1) | w16_b0
     * c_d11 in {-2,-1,0,1} (exact closure for sd in {-5..3}). */
    uint64_t cur = (1ULL << ((1u<<5)|(1u<<4)|(1u<<3)|(2u<<1)|0u));
    /* Note: initialize c_a8l=1, c_e12l=1, c_e12r=1, c_d11=0 matching dfs_w16l init! */
    for (int b = 0; b <= 11; b++) {
        uint64_t nxt = 0ULL;
        int v8lb  = (int)((v8l  >> b) & 1u);
        int u12lb = (int)((u12l >> b) & 1u), u12rb = (int)((u12r >> b) & 1u);
        int a10lb = (int)((a10l >> b) & 1u), a10rb = (int)((a10r >> b) & 1u);
        int a9lb  = (int)((a9l  >> b) & 1u), a9rb  = (int)((a9r  >> b) & 1u);
        int e14lb = (int)((el14 >> b) & 1u), e14rb = (int)((er14 >> b) & 1u);
        int e13lb = (int)((e13l >> b) & 1u), e13rb = (int)((e13r >> b) & 1u);
        int rhsb  = (int)((rhs_d11 >> b) & 1u);
        int nds0b = (int)((neg_ds0_a10 >> b) & 1u);
        uint64_t m = cur;
        while (m) {
            int s = (int)v76_ctz32((uint32_t)m);
            if ((uint32_t)m == 0u) s = 32 + (int)v76_ctz32((uint32_t)(m >> 32));
            m &= m - 1ULL;
            int w0 = s & 1;
            int cd11 = ((s >> 1) & 3) - 2;
            int ce12r = (s >> 3) & 1;
            int ce12l = (s >> 4) & 1;
            int ca8l  = (s >> 5) & 1;
            for (int w16l = 0; w16l <= 1; w16l++) {
                int w16r = w16l; /* b <= 11 has no fixed flip bits (fix bits are 13, 24, 28) */
                int sa8 = v8lb + (1 - w16l) + ca8l;
                int a8l = sa8 & 1, nca8l = sa8 >> 1;
                int se12l = u12lb + (1 - w16l) + ce12l;
                int e12l = se12l & 1, nce12l = se12l >> 1;
                int se12r = u12rb + (1 - w16r) + ce12r;
                int e12r = se12r & 1, nce12r = se12r >> 1;
                int mjl = (a10lb & a9lb) | ((a10lb | a9lb) & a8l);
                int mjr = (a10rb & a9rb) | ((a10rb | a9rb) & a8l);
                int sd = (mjr - mjl) - ((e14rb ? e13rb : e12r) - (e14lb ? e13lb : e12l)) - rhsb + cd11;
                if (sd & 1) continue;
                int ncd11 = (sd + 8) / 2 - 4;
                if (ncd11 < -2 || ncd11 > 1) continue;
                if (b == 0 && req_odd) {
                    int sde11 = nds0b + mjl + (mjr ^ 1) + 1;
                    if (!(sde11 & 1)) continue;
                }
                int nw0 = (b == 0) ? w16l : w0;
                /* Note: b==11 check uses w16_fix_val[28]; checked by caller since invariant */
                nxt |= 1ULL << ((nca8l << 5) | (nce12l << 4) | (nce12r << 3) | ((ncd11 + 2) << 1) | nw0);
            }
        }
        cur = nxt;
        if (!cur) return 0;
    }
    return 1;
}
static _Thread_local const char *g_v76_out_dir = NULL;
static _Thread_local const char *g_v76_tag = NULL;

static _Thread_local FILE *g_s4_fp = NULL;
static _Thread_local uint64_t g_s4_cnt = 0, g_s4_max = 65536;
static _Thread_local int g_s4_skip_s5 = 0;
static _Thread_local FILE *g_s6_fp = NULL;
static _Thread_local uint64_t g_s6_cnt = 0;

static _Thread_local int g_prefer_s14_neg_s12 = 0;
static _Thread_local int g_require_full39 = 0;
static inline int w64_w17_xor4(uint32_t w17l) {
    return (int)(((w17l >> 1) ^ (w17l >> 22) ^ (w17l >> 24) ^ (w17l >> 29)) & 1u);
}
static inline int dp12_parent_seen_or_insert(CloserCtx *C) {
    uint32_t k0 = C->EL11, k1 = C->EL10, k2 = C->W16L, k3 = C->RHS_r11, k4 = C->KC12, k5 = C->w12_zc_val;
    uint64_t pk = (((uint64_t)k0) << 32) | (uint64_t)k1;
    pk ^= (((uint64_t)k2) << 32 | (uint64_t)k3) * 0x9e3779b97f4a7c15ULL;
    pk ^= (((uint64_t)k4) << 32 | (uint64_t)k5) * 0xbf58476d1ce4e5b9ULL;
    uint32_t h = (uint32_t)(((pk ^ (pk >> 33)) * 0xff51afd7ed558ccdULL) >> 48) & 65535u;
    for (int probe = 0; probe < 64; probe++) {
        uint32_t idx = (h + (uint32_t)probe) & 65535u;
        if (!C->dp12_ht_used[idx]) {
            C->dp12_ht_used[idx] = 1;
            C->dp12_ht_k[idx][0] = k0; C->dp12_ht_k[idx][1] = k1;
            C->dp12_ht_k[idx][2] = k2; C->dp12_ht_k[idx][3] = k3;
            C->dp12_ht_k[idx][4] = k4; C->dp12_ht_k[idx][5] = k5;
            C->s6_dp12_parents_uniq++;
            return 0;
        }
        if (C->dp12_ht_k[idx][0] == k0 && C->dp12_ht_k[idx][1] == k1 &&
            C->dp12_ht_k[idx][2] == k2 && C->dp12_ht_k[idx][3] == k3 &&
            C->dp12_ht_k[idx][4] == k4 && C->dp12_ht_k[idx][5] == k5) {
            return 1;
        }
        C->w64_dp12_ht_collisions++;
    }
    C->w64_dp12_ht_full++;
    return 0; /* conservative 0-FN: do not falsely dedup on table saturation */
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
            if (trial == 0 && g_ok26_screen && g_w24_ready) {
                C->ok26_w11_chk++;
                if (!w24_ht_contains(0u - ds0_11)) C->ok26_w11_dead++;
            }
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
    int lift_cat = 0; /* 0=fail, 1=orig_t1, 2=keepW11_carW24, 3=carW11_t1, 4=carW11_carW24 */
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
                lift_cat = 1;
                break;
            }
        }
    }
    if (C->allow_carried_w24_w11 && !full39_lifted) {
        if (!g_w24_ready) init_w24_table();
        /* Helper lambda-style block: test current (W11L, W10L, W9L, E7, E6, E5) with carried W24! */
        if (w24_ht_contains(need_ds1_24)) {
            uint32_t w8_try = 0u;
            for (int trial = 0; trial < 8192; trial++) {
                uint32_t cand = xorshift32(&rng);
                uint32_t s0c = s0(cand);
                if (((s0c >> 13) & 1u) != want_s0_13) cand ^= (1u << 16);
                if (((s0c >> 24) & 1u) != want_s0_24) cand ^= (1u << 10);
                if (((s0c >> 28) & 1u) != want_s0_28) cand ^= (1u << 3);
                uint32_t w24L = base24 + cand;
                if ((s1(w24L + Z0) - s1(w24L)) != need_ds1_24) continue;
                uint32_t w26L = s1(w24L) + base26;
                if (((s1(w26L ^ H32) - s1(w26L)) + C->dW12) == 0u) {
                    w8_try = cand;
                    full39_lifted = 1;
                    break;
                }
            }
            if (!full39_lifted && solve_w8_exact_gf2(need_ds1_24, base24, base26, C->dW12,
                                                     want_s0_13, want_s0_24, want_s0_28, &rng, &w8_try)) {
                full39_lifted = 1;
            }
            if (full39_lifted) {
                W8L = w8_try;
                lift_cat = is_t1(ds0_11) ? 1 : 2;
            }
        }
        /* Step B: Try additional zero-carry W11L (rE7_zc) matching ALL_W24 */
        if (!full39_lifted && rE7_zc[0][3]) {
            for (int trial = 0; trial < 4096 && !full39_lifted; trial++) {
                uint32_t e7_cur = 0u;
                int c10 = 0, cb = 1, ok = 1;
                uint32_t pref = xorshift32(&rng);
                for (int b = 0; b < 32; b++) {
                    int e9l = (int)((C->EL9 >> b) & 1u), e9r = (int)((C->ER9 >> b) & 1u);
                    int e8l = (int)((EL8 >> b) & 1u),    e8r = (int)((ER8 >> b) & 1u);
                    int rhs = (int)((C->RHS_r10 >> b) & 1u);
                    int cw  = (int)((C_W11 >> b) & 1u);
                    int is9 = (int)((BITS9_MASK >> b) & 1u);
                    int zcv = (int)((w11_zc_val >> b) & 1u);
                    int p0  = (int)((pref >> b) & 1u);
                    int picked = -1;
                    for (int k = 0; k < 2; k++) {
                        int e7b = p0 ^ k;
                        int sw = cw + (1 - e7b) + cb;
                        if (is9 && (sw & 1) != zcv) continue;
                        int ncb = sw >> 1;
                        int s = ((e9r ? e8r : e7b) - (e9l ? e8l : e7b)) - rhs + c10;
                        if ((s & 1) == 0) {
                            int nc10 = s >> 1;
                            if (nc10 >= -1 && nc10 <= 0 && rE7_zc[b + 1][((nc10 + 1) << 1) | ncb]) {
                                picked = e7b; c10 = nc10; cb = ncb; break;
                            }
                        }
                    }
                    if (picked < 0) { ok = 0; break; }
                    e7_cur |= ((uint32_t)picked << b);
                }
                if (!ok) continue;
                uint32_t w11l_t = C_W11 - e7_cur;
                uint32_t w11r_t = w11l_t + C->dW11;
                uint32_t ds0_t = s0(w11r_t) - s0(w11l_t);
                uint32_t need_t = 0u - ds0_t;
                if (!w24_ht_contains(need_t)) continue;
                uint32_t C10L_t = C->EL10 - C->A6 - S1(C->EL9) - ch32(C->EL9, EL8, e7_cur) - K39[10];
                uint32_t want_e6_t = (((e7_cur >> 31) & 1u) ^ (uint32_t)C->c31_req);
                uint32_t W10L_t = 0u; int w10_ok_t = 0;
                for (uint32_t tr2 = 0; tr2 < 32 && !w10_ok_t; tr2++) {
                    uint32_t cand = ((tr2 & 1u) << 31) | ((tr2 >> 1) << 21);
                    uint32_t s0c = s0(cand);
                    if (((s0c >> 13) & 1u) != want_s0_13) cand ^= (1u << 16);
                    if (((s0c >> 24) & 1u) != want_s0_24) cand ^= (1u << 10);
                    if (((s0c >> 28) & 1u) != want_s0_28) cand ^= (1u << 3);
                    if ((((C10L_t - cand) >> 31) & 1u) == want_e6_t) { W10L_t = cand; w10_ok_t = 1; }
                }
                if (!w10_ok_t) continue;
                uint32_t m2_t = s0_inv(C->W17L - s1(W15) - W10L_t);
                uint32_t w18_t = s1(C->W16L) + w11l_t + m2_t;
                uint32_t w20_t = s1(w18_t) + W13;
                uint32_t w22_t = s1(w20_t) + W15;
                uint32_t b24_t = s1(w22_t) + C->W17L + s0(W9L);
                uint32_t b26_t = w19 + s0(w11l_t) + W10L_t;
                uint32_t w8_try = 0u;
                int hit_w8 = 0;
                for (int tr3 = 0; tr3 < 4096; tr3++) {
                    uint32_t cand = xorshift32(&rng);
                    uint32_t s0c = s0(cand);
                    if (((s0c >> 13) & 1u) != want_s0_13) cand ^= (1u << 16);
                    if (((s0c >> 24) & 1u) != want_s0_24) cand ^= (1u << 10);
                    if (((s0c >> 28) & 1u) != want_s0_28) cand ^= (1u << 3);
                    uint32_t w24L = b24_t + cand;
                    if ((s1(w24L + Z0) - s1(w24L)) != need_t) continue;
                    uint32_t w26L = s1(w24L) + b26_t;
                    if (((s1(w26L ^ H32) - s1(w26L)) + C->dW12) == 0u) {
                        w8_try = cand; hit_w8 = 1; break;
                    }
                }
                if (!hit_w8 && solve_w8_exact_gf2(need_t, b24_t, b26_t, C->dW12,
                                                  want_s0_13, want_s0_24, want_s0_28, &rng, &w8_try)) {
                    hit_w8 = 1;
                }
                if (hit_w8) {
                    E7 = e7_cur; W11L = w11l_t; W11R = w11r_t;
                    W10L = W10L_t; W10R = W10L_t ^ H32;
                    E6 = C10L_t - W10L;
                    E5 = C->EL9 - A5 - S1(EL8) - ch32(EL8, E7, E6) - K39[9] - W9L;
                    mL[2] = m2_t; mL[10] = W10L; mL[11] = W11L;
                    W8L = w8_try; full39_lifted = 1;
                    lift_cat = is_t1(ds0_t) ? 1 : 2;
                    break;
                }
            }
        }
        /* Step C: General carried-W11 (2-state rE7 DP) x ALL_W24 (155,392 outputs) x carried-W12! */
        if (!full39_lifted) {
            uint8_t rE7_gen[33][2];
            memset(rE7_gen, 0, sizeof(rE7_gen));
            rE7_gen[32][0] = 1; rE7_gen[32][1] = 1;
            for (int b = 31; b >= 0; b--) {
                int e9l = (int)((C->EL9 >> b) & 1u), e9r = (int)((C->ER9 >> b) & 1u);
                int e8l = (int)((EL8 >> b) & 1u),    e8r = (int)((ER8 >> b) & 1u);
                int rhs = (int)((C->RHS_r10 >> b) & 1u);
                for (int ci = 0; ci < 2; ci++) {
                    int c = ci - 1, ok = 0;
                    for (int e7b = 0; e7b < 2; e7b++) {
                        int s = ((e9r ? e8r : e7b) - (e9l ? e8l : e7b)) - rhs + c;
                        if ((s & 1) == 0) {
                            int nc = s >> 1;
                            if (nc >= -1 && nc <= 0 && rE7_gen[b + 1][nc + 1]) { ok = 1; break; }
                        }
                    }
                    rE7_gen[b][ci] = (uint8_t)ok;
                }
            }
            if (rE7_gen[0][1]) {
                for (int trial = 0; trial < 32768 && !full39_lifted; trial++) {
                    uint32_t e7_cur = 0u;
                    int c10 = 0, ok = 1;
                    uint32_t pref = xorshift32(&rng);
                    for (int b = 0; b < 32; b++) {
                        int e9l = (int)((C->EL9 >> b) & 1u), e9r = (int)((C->ER9 >> b) & 1u);
                        int e8l = (int)((EL8 >> b) & 1u),    e8r = (int)((ER8 >> b) & 1u);
                        int rhs = (int)((C->RHS_r10 >> b) & 1u);
                        int p0  = (int)((pref >> b) & 1u);
                        int picked = -1;
                        for (int k = 0; k < 2; k++) {
                            int e7b = p0 ^ k;
                            int s = ((e9r ? e8r : e7b) - (e9l ? e8l : e7b)) - rhs + c10;
                            if ((s & 1) == 0) {
                                int nc = s >> 1;
                                if (nc >= -1 && nc <= 0 && rE7_gen[b + 1][nc + 1]) {
                                    picked = e7b; c10 = nc; break;
                                }
                            }
                        }
                        if (picked < 0) { ok = 0; break; }
                        e7_cur |= ((uint32_t)picked << b);
                    }
                    if (!ok) continue;
                    uint32_t w11l_t = C_W11 - e7_cur;
                    uint32_t w11r_t = w11l_t + C->dW11;
                    uint32_t ds0_t = s0(w11r_t) - s0(w11l_t);
                    uint32_t need_t = 0u - ds0_t;
                    if (!w24_ht_contains(need_t)) continue;
                    uint32_t C10L_t = C->EL10 - C->A6 - S1(C->EL9) - ch32(C->EL9, EL8, e7_cur) - K39[10];
                    uint32_t want_e6_t = (((e7_cur >> 31) & 1u) ^ (uint32_t)C->c31_req);
                    uint32_t W10L_t = 0u; int w10_ok_t = 0;
                    for (uint32_t tr2 = 0; tr2 < 32 && !w10_ok_t; tr2++) {
                        uint32_t cand = ((tr2 & 1u) << 31) | ((tr2 >> 1) << 21);
                        uint32_t s0c = s0(cand);
                        if (((s0c >> 13) & 1u) != want_s0_13) cand ^= (1u << 16);
                        if (((s0c >> 24) & 1u) != want_s0_24) cand ^= (1u << 10);
                        if (((s0c >> 28) & 1u) != want_s0_28) cand ^= (1u << 3);
                        if ((((C10L_t - cand) >> 31) & 1u) == want_e6_t) { W10L_t = cand; w10_ok_t = 1; }
                    }
                    if (!w10_ok_t) continue;
                    uint32_t m2_t = s0_inv(C->W17L - s1(W15) - W10L_t);
                    uint32_t w18_t = s1(C->W16L) + w11l_t + m2_t;
                    uint32_t w20_t = s1(w18_t) + W13;
                    uint32_t w22_t = s1(w20_t) + W15;
                    uint32_t b24_t = s1(w22_t) + C->W17L + s0(W9L);
                    uint32_t b26_t = w19 + s0(w11l_t) + W10L_t;
                    uint32_t w8_try = 0u;
                    int hit_w8 = 0;
                    for (int tr3 = 0; tr3 < 4096; tr3++) {
                        uint32_t cand = xorshift32(&rng);
                        uint32_t s0c = s0(cand);
                        if (((s0c >> 13) & 1u) != want_s0_13) cand ^= (1u << 16);
                        if (((s0c >> 24) & 1u) != want_s0_24) cand ^= (1u << 10);
                        if (((s0c >> 28) & 1u) != want_s0_28) cand ^= (1u << 3);
                        uint32_t w24L = b24_t + cand;
                        if ((s1(w24L + Z0) - s1(w24L)) != need_t) continue;
                        uint32_t w26L = s1(w24L) + b26_t;
                        if (((s1(w26L ^ H32) - s1(w26L)) + C->dW12) == 0u) {
                            w8_try = cand; hit_w8 = 1; break;
                        }
                    }
                    if (!hit_w8 && solve_w8_exact_gf2(need_t, b24_t, b26_t, C->dW12,
                                                      want_s0_13, want_s0_24, want_s0_28, &rng, &w8_try)) {
                        hit_w8 = 1;
                    }
                    if (hit_w8) {
                        E7 = e7_cur; W11L = w11l_t; W11R = w11r_t;
                        W10L = W10L_t; W10R = W10L_t ^ H32;
                        E6 = C10L_t - W10L;
                        E5 = C->EL9 - A5 - S1(EL8) - ch32(EL8, E7, E6) - K39[9] - W9L;
                        mL[2] = m2_t; mL[10] = W10L; mL[11] = W11L;
                        W8L = w8_try; full39_lifted = 1;
                        int is_cf11 = ((W11L ^ W11R) == BITS9_MASK);
                        int in_t1_t = is_t1(ds0_t);
                        if (is_cf11 && in_t1_t) lift_cat = 1;
                        else if (is_cf11) lift_cat = 2;
                        else if (in_t1_t) lift_cat = 3;
                        else lift_cat = 4;
                        break;
                    }
                }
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
    /* Explicit Wave 61B 3-constraint hard assertions (exact 0-FN invariant check): */
    /*   (a) dW10 == H32 and xE8 == H32 (coupled E8/E7) */
    /*   (b) dW9 == dW16 mod 2^31 (and mod 2^32 tracked) */
    /*   (c) exact T2[10..11] / dA11 == dA7 == dA6 == dA5 == 0 and xA8 == H32 */
    if ((wR[10] - wL[10]) != H32 || (EL_out[8] ^ ER_out[8]) != H32) {
        C->w61b_fail++;
        fprintf(stderr, "WAVE61B FAIL (a) dW10=%08x xE8=%08x\n", wR[10]-wL[10], EL_out[8]^ER_out[8]);
        return 0;
    }
    if (((wR[9] - wL[9]) & 0x7fffffffu) != ((wR[16] - wL[16]) & 0x7fffffffu)) {
        C->w61b_fail++;
        fprintf(stderr, "WAVE61B FAIL (b) dW9=%08x dW16=%08x\n", wR[9]-wL[9], wR[16]-wL[16]);
        return 0;
    }
    if ((wR[9] - wL[9]) == (wR[16] - wL[16])) C->w61b_dw9_32_ok++;
    if (AL_out[11] != AR_out[11] || AL_out[7] != AR_out[7] || AL_out[6] != AR_out[6] ||
        AL_out[5] != AR_out[5] || (AL_out[8] ^ AR_out[8]) != H32) {
        C->w61b_fail++;
        fprintf(stderr, "WAVE61B FAIL (c) dA11=%08x dA7=%08x dA6=%08x dA5=%08x xA8=%08x\n",
                AR_out[11]-AL_out[11], AR_out[7]-AL_out[7], AR_out[6]-AL_out[6], AR_out[5]-AL_out[5], AL_out[8]^AR_out[8]);
        return 0;
    }

    /* H171 explicit dW12 == -ds1(W[17]) hard assertion (matches verify_39r_fips.py) */
    if (((wR[12] - wL[12]) + (s1(wR[17]) - s1(wL[17]))) != 0u) {
        C->w64_dw12_fail++;
        fprintf(stderr, "W64 FAIL dW12=%08x != -ds1(W17)=%08x\n",
                wR[12] - wL[12], (uint32_t)(0u - (s1(wR[17]) - s1(wL[17]))));
        return 0;
    }

    int full39_ok = ((wR[26] - wL[26]) == H32);
    for (int t = 27; t < 39 && full39_ok; t++) if (wR[t] != wL[t]) full39_ok = 0;
    if (full39_ok && (wR[31] != wL[31] || wR[32] != wL[32])) {
        C->w64_dw31_32_fail++;
        fprintf(stderr, "W64 FAIL dW31=%08x dW32=%08x\n", wR[31] - wL[31], wR[32] - wL[32]);
        return 0;
    }
    if (full39_lifted && !full39_ok) {
        fprintf(stderr, "INTERNAL WARN: full39_lifted but check failed!\n");
    }
    if (g_require_full39 && !full39_ok) {
        C->w64_full39_rejected++;
        return 0;
    }

    uint32_t xW12 = W12L ^ W12R;
    int is_car_w12 = (xW12 != 0x00205000u);
    int _e12_00 = __builtin_popcount((~EL_out[12]) & (~ER_out[12]));
    int _hw_a10 = __builtin_popcount(AL_out[10] ^ AR_out[10]);
    if (C->wins == 0) {
        C->w64_e12_00_min = C->w64_e12_00_max = _e12_00;
        C->w64_hw_a10_min = C->w64_hw_a10_max = _hw_a10;
    } else {
        if (_e12_00 < C->w64_e12_00_min) C->w64_e12_00_min = _e12_00;
        if (_e12_00 > C->w64_e12_00_max) C->w64_e12_00_max = _e12_00;
        if (_hw_a10 < C->w64_hw_a10_min) C->w64_hw_a10_min = _hw_a10;
        if (_hw_a10 > C->w64_hw_a10_max) C->w64_hw_a10_max = _hw_a10;
    }
    if (_e12_00 < 14) C->w64_e12_00_lt14_wins++;
    C->wins++;
    if (C->dW12 < H32) C->j8_pos21_wins++; else C->j8_neg21_wins++;
    if (w64_w17_xor4(wL[17])) C->w64_xor4_wins++; else C->w64_nxor4_wins++;
    if (full39_ok) {
        C->wins_full39++;
        if (lift_cat == 1) C->full39_t1++;
        else if (lift_cat == 2) C->full39_keepw11_carw24++;
        else if (lift_cat == 3) C->full39_carw11_t1++;
        else if (lift_cat == 4) C->full39_carw11_carw24++;
    } else {
        C->full39_fail++;
    }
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

static inline int w61_mconstr(uint32_t m) {
    return __builtin_popcount((~(m | (m << 1))) & 0x7fffffffu);
}

static _Thread_local int g_joint_e8 = 1;
static _Thread_local int g_prefer_pos21 = 0;

static double j8_markov2_p_e7(uint32_t e9l, uint32_t e9r, uint32_t rhs10) {
    uint32_t dE9 = e9r - e9l;
    int c9 = dE9 ? __builtin_ctz(dE9) : 32;
    if (c9 > 31) c9 = 31;
    if (c9 > 0 && (rhs10 & ((1u << c9) - 1u)) != 0u) return 0.0;
    double p0 = 1.0, p1 = 0.0;
    for (int b = 0; b < 31; b++) {
        int a9l = (int)((e9l >> b) & 1u), a9r = (int)((e9r >> b) & 1u);
        int rb  = (int)((rhs10 >> b) & 1u);
        double np0 = 0.0, np1 = 0.0;
        if (a9l == a9r) { if (rb == 0) np0 = p0; else np1 = p1; }
        else if (rb == 0) { np0 = p0 + 0.5 * p1; np1 = 0.5 * p1; }
        else { np0 = 0.5 * p0; np1 = 0.5 * p0 + p1; }
        if (np0 == 0.0 && np1 == 0.0) return 0.0;
        p0 = np0; p1 = np1;
    }
    int a9l = (int)((e9l >> 31) & 1u), a9r = (int)((e9r >> 31) & 1u), rb = (int)((rhs10 >> 31) & 1u);
    if (a9l == 0 && a9r == 0) return rb ? p1 : p0;
    if (a9l == 1 && a9r == 1) return rb ? p0 : p1;
    return p0 + p1;
}

static inline uint32_t j8_step_lo(uint32_t cur, int b, int a10l, int a10r, int a9l, int a9r, int r11b, int r10b) {
    uint32_t nxt = 0u, m = cur;
    while (m) {
        int st = __builtin_ctz(m); m &= m - 1u;
        int br18 = (st >> 4) & 1, b10 = (st >> 3) & 1, pm = st & 7;
        for (int e8 = 0; e8 < 2; e8++) {
            int d11 = (a10r ? a9r : e8) - (a10l ? a9l : e8) - br18;
            if ((d11 & 1) != r11b) continue;
            int nbr18 = (d11 < 0) ? 1 : 0;
            int nb10 = b10;
            if (a9l == a9r) { if (b10 != r10b) continue; }
            else if (b10 != r10b) nb10 = 1 - (e8 ^ a9l);
            int npm = pm;
            if (b == 4) npm |= e8;
            else if (b == 12) npm |= (e8 << 1);
            else if (b == 13) npm |= (e8 << 2);
            nxt |= 1u << ((nbr18 << 4) | (nb10 << 3) | npm);
        }
    }
    return nxt;
}

static inline uint32_t j8_step_hi(uint32_t cur, int b, int a10l, int a10r, int a9l, int a9r, int r11b, int r10b,
                                  int t6, int t20, int t25) {
    uint32_t nxt = 0u, m = cur;
    while (m) {
        int st = __builtin_ctz(m); m &= m - 1u;
        int br18 = (st >> 4) & 1, b10 = (st >> 3) & 1, pm = st & 7;
        for (int e8 = 0; e8 < 2; e8++) {
            int npm = pm;
            if (b == 17) { if (((npm >> 1) & 1) != (e8 ^ t6))  continue; npm &= ~2; }
            else if (b == 18) { if ((npm & 1)        != (e8 ^ t25)) continue; npm &= ~1; }
            else if (b == 26) { if (((npm >> 2) & 1) != (e8 ^ t20)) continue; npm &= ~4; }
            int d11 = (a10r ? a9r : e8) - (a10l ? a9l : e8) - br18;
            if ((d11 & 1) != r11b) continue;
            int nbr18 = (d11 < 0) ? 1 : 0;
            int nb10 = b10;
            if (a9l == a9r) { if (b10 != r10b) continue; }
            else if (b10 != r10b) nb10 = 1 - (e8 ^ a9l);
            nxt |= 1u << ((nbr18 << 4) | (nb10 << 3) | npm);
        }
    }
    return nxt;
}

static void j8_dfs_enum(CloserCtx *C, const uint32_t live[33], int u, int t6, int t20, int t25,
                        uint32_t ds1_w16, int b, int st, uint32_t e8_acc) {
    if (check_stop(C) || (C->lim_el8_per_el9 > 0 && C->cur_el8 >= C->lim_el8_per_el9)) return;
    C->s6_nodes++;
    if (b == 31) {
        uint32_t e8l = e8_acc | ((uint32_t)u << 31);
        uint32_t wl12 = C->C12L - e8l;
        uint32_t wr12 = wl12 + C->dW12;
        C->j8_e8_checked++;
        if ((s0(wr12) - s0(wl12)) != ds1_w16) return;
        int is_car = ((wl12 ^ wr12) != 0x00205000u);
        if (!C->allow_carried_w12 && is_car) return;
        C->j8_ds0_hits++;
        C->s6_bits9_hits++;
        C->s6_m9_hits++;
        if (is_car) { C->s6_b9_car++; C->s6_m9_car++; }
        else        { C->s6_b9_cf++;  C->s6_m9_cf++;  }
        C->s6_leaves++;
        C->cur_el8++;
        verify_and_emit_core(C, e8l);
        return;
    }
    int br18 = (st >> 4) & 1, b10 = (st >> 3) & 1, pm = st & 7;
    int a10l = (int)((C->EL10 >> b) & 1u), a10r = (int)((C->ER10 >> b) & 1u);
    int a9l  = (int)((C->EL9  >> b) & 1u), a9r  = (int)((C->ER9  >> b) & 1u);
    int r11b = (int)((C->RHS_r11 >> b) & 1u), r10b = (int)((C->RHS_r10 >> b) & 1u);
    uint32_t lv = live[b + 1];
    for (int e8 = 0; e8 < 2; e8++) {
        int npm = pm;
        if (b == 4) npm |= e8;
        else if (b == 12) npm |= (e8 << 1);
        else if (b == 13) npm |= (e8 << 2);
        else if (b == 17) { if (((npm >> 1) & 1) != (e8 ^ t6))  continue; npm &= ~2; }
        else if (b == 18) { if ((npm & 1)        != (e8 ^ t25)) continue; npm &= ~1; }
        else if (b == 26) { if (((npm >> 2) & 1) != (e8 ^ t20)) continue; npm &= ~4; }
        int d11 = (a10r ? a9r : e8) - (a10l ? a9l : e8) - br18;
        if ((d11 & 1) != r11b) continue;
        int nbr18 = (d11 < 0) ? 1 : 0;
        int nb10 = b10;
        if (a9l == a9r) { if (b10 != r10b) continue; }
        else if (b10 != r10b) nb10 = 1 - (e8 ^ a9l);
        int nst = (nbr18 << 4) | (nb10 << 3) | npm;
        if ((lv >> nst) & 1u) {
            j8_dfs_enum(C, live, u, t6, t20, t25, ds1_w16, b + 1, nst, e8_acc | ((uint32_t)e8 << b));
            if (check_stop(C) || (C->lim_el8_per_el9 > 0 && C->cur_el8 >= C->lim_el8_per_el9)) return;
        }
    }
}


/* ============================================================================
 * WAVE-78 "VOLTRON" 5-MULTIPLIER MODULE (Portable C99, x86_64 & aarch64 clean!)
 *   Attribution:
 *     - Lamb (@lamb356)
 *     - CyberAxe (@Jbenisek)
 *     - Dariia Porechna (@dariolina, Yukon ef0e26f8-c821-488c-9326-8eaf0b223028)
 * ============================================================================ */

/* H195b L1-resident LUTs (272 B core + 256 B pair LUT = 528 B total!) */
static uint8_t V75_LUT_XOR4[16][16];
static uint8_t V75_LUT_ALLOW_DK[16];
static uint8_t V75_LUT_DK3[16];       /* e_r - e_l sign convention for v75_f3_ac_r11_b31_check */
static uint8_t V75_LUT_DCH10[2][4];   /* [is31][e9l<<1|e9r] -> 3-bit mask over (dch+1) */
static uint8_t V75_LUT_DCH11[2][16];  /* [is31][e10l<<3|e10r<<2|e9l<<1|e9r] -> 3-bit mask over (dch+1) */
static uint8_t V75_LUT_E9_FROM_E8[256];
static uint8_t V75_LUT_E8_FROM_E9[16];

/* Exact 512-bit ok26 / F_11 LUT over all 2^9 = 512 values of dW11 = -ds1(W16, 0x11002000).
 * Exhaustively verified via Z3: ALL 512/512 admit exact (W11L, W24L) solutions to
 * ds0(W11L, dW11) + ds1(W24L, +0x06020000) == 0 (both any11+any24 AND cf11+cf24!).
 * Kept as an explicit audited 0-FN check (NO lossy T1_SET-only truncation!). */
static const uint64_t V75_OK26_DW11_LUT[8] = {
    0xffffffffffffffffULL, 0xffffffffffffffffULL,
    0xffffffffffffffffULL, 0xffffffffffffffffULL,
    0xffffffffffffffffULL, 0xffffffffffffffffULL,
    0xffffffffffffffffULL, 0xffffffffffffffffULL
};

static void v75_init_luts(void) {
    for (unsigned a = 0; a < 16u; a++) {
        for (unsigned b = 0; b < 16u; b++) {
            uint8_t r = 0u;
            for (unsigned i = 0; i < 4u; i++) {
                if (!((a >> i) & 1u)) continue;
                for (unsigned j = 0; j < 4u; j++) {
                    if (!((b >> j) & 1u)) continue;
                    r |= (uint8_t)(1u << (i ^ j));
                }
            }
            V75_LUT_XOR4[a][b] = r;
        }
        uint8_t ad = 0u;
        for (unsigned v = 0; v < 4u; v++) {
            if (!((a >> v) & 1u)) continue;
            int dk = (int)(v >> 1) - (int)(v & 1u);
            ad |= (uint8_t)(1u << (dk + 1));
        }
        V75_LUT_ALLOW_DK[a] = ad;
        uint8_t e8 = 0u;
        if (a & 1u) e8 |= 0x03u;
        if (a & 2u) e8 |= 0x0cu;
        if (a & 4u) e8 |= 0x30u;
        if (a & 8u) e8 |= 0xc0u;
        V75_LUT_E8_FROM_E9[a] = e8;
    }
    for (unsigned p = 0; p < 256u; p++) {
        uint8_t e9 = 0u;
        if (p & 0x03u) e9 |= 1u;
        if (p & 0x0cu) e9 |= 2u;
        if (p & 0x30u) e9 |= 4u;
        if (p & 0xc0u) e9 |= 8u;
        V75_LUT_E9_FROM_E8[p] = e9;
    }
    /* Wave-81 LUTs for F3_ac+R11+b31 (e_r - e_l convention, matching H207 Lean 4 proofs). */
    for (unsigned a = 0; a < 16u; a++) {
        V75_LUT_DK3[a] = (uint8_t)(((a & 4u) ? 1u : 0u) | ((a & 9u) ? 2u : 0u) | ((a & 2u) ? 4u : 0u));
    }
    for (int is31 = 0; is31 < 2; is31++) {
        for (int p = 0; p < 4; p++) {
            int e9l = p >> 1, e9r = p & 1;
            uint8_t m = 0u;
            for (int e8l = 0; e8l < 2; e8l++) {
                int e8r = e8l ^ is31;
                for (int e7 = 0; e7 < 2; e7++) {
                    int d = (e9r ? e8r : e7) - (e9l ? e8l : e7);
                    m |= (uint8_t)(1u << (d + 1));
                }
            }
            V75_LUT_DCH10[is31][p] = m;
        }
        for (int p = 0; p < 16; p++) {
            int e10l = (p >> 3) & 1, e10r = (p >> 2) & 1, e9l = (p >> 1) & 1, e9r = p & 1;
            uint8_t m = 0u;
            for (int e8l = 0; e8l < 2; e8l++) {
                int e8r = e8l ^ is31;
                int d = (e10r ? e9r : e8r) - (e10l ? e9l : e8l);
                m |= (uint8_t)(1u << (d + 1));
            }
            V75_LUT_DCH11[is31][p] = m;
        }
    }
}

/* Wave-81 pure-C99 Lean-4-proved 0-FN screens (portable bitwise C99, zero heap, zero intrinsics/asm).
 * Exact active mask for dw18ChTerm is (el10 ^ er10) across ALL 32 bits (no bit-31 exception). */
static inline uint32_t v75_true_active_mask_inline(uint32_t el10, uint32_t er10) {
    return el10 ^ er10;
}

static inline int v75_zeff_screen_inline(uint32_t el10, uint32_t er10, int c9, uint32_t rhs11) {
    uint32_t lomask = (c9 >= 31) ? 0x7fffffffu : ((c9 <= 0) ? 0u : ((1u << c9) - 1u));
    uint32_t z = (((~el10) & (~er10)) | ((~(el10 ^ er10)) & lomask)) & 0x7fffffffu;
    uint32_t adj = z & ((z << 1) & 0x7ffffffeu);
    uint32_t diff = rhs11 ^ (rhs11 << 1);
    return ((diff & adj) == 0u) && !((z & 1u) && (rhs11 & 1u));
}

static inline int v75_zero_run_screen_inline(uint32_t xe10, uint32_t rbase, uint32_t target) {
    uint32_t d = rbase - target;
    uint32_t z = (~xe10) & 0x7fffffffu;
    uint32_t adj = z & ((z << 1) & 0x7ffffffeu);
    uint32_t diff = d ^ (d << 1);
    return ((diff & adj) == 0u) && !((z & 1u) && (d & 1u));
}

uint32_t v75_true_active_mask(uint32_t el10, uint32_t er10) {
    return v75_true_active_mask_inline(el10, er10);
}

int v75_zeff_screen(uint32_t el10, uint32_t er10, int c9, uint32_t rhs11) {
    return v75_zeff_screen_inline(el10, er10, c9, rhs11);
}

int v75_zero_run_screen(uint32_t xe10, uint32_t rbase, uint32_t target) {
    return v75_zero_run_screen_inline(xe10, rbase, target);
}

/* ============================================================================
 * Wave-82 / H238 closer_v7p6_ch18v21: Pure portable C99 (ZERO x86 intrinsics,
 * ZERO __builtin_*) CH18V21 / H231 Stage-4/5 0-FN gates & 8-state r12R11Dp8!
 *   - Credits: Lamb (@lamb356), Dariia Porechna (@dariolina, valid Yukon
 *     ef0e26f8-c821-488c-9326-8eaf0b223028), CyberAxe (@Jbenisek),
 *     H207 / H213 / H219b / H231.
 * ============================================================================ */
static uint8_t V76_DP8_NIB[256][2][16];

static inline uint32_t v76_ctz32_inline(uint32_t x) {
    if (x == 0u) return 32u;
    uint32_t n = 0u;
    if ((x & 0x0000ffffu) == 0u) { n += 16u; x >>= 16; }
    if ((x & 0x000000ffu) == 0u) { n += 8u;  x >>= 8;  }
    if ((x & 0x0000000fu) == 0u) { n += 4u;  x >>= 4;  }
    if ((x & 0x00000003u) == 0u) { n += 2u;  x >>= 2;  }
    if ((x & 0x00000001u) == 0u) { n += 1u; }
    return n;
}

static inline uint32_t v76_popcount32_inline(uint32_t x) {
    x = x - ((x >> 1) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    x = (x + (x >> 4)) & 0x0f0f0f0fu;
    x = x + (x >> 8);
    x = x + (x >> 16);
    return x & 0x3fu;
}

static inline int v76_b0_parity_ok_inline(uint32_t el10, uint32_t er10,
                                          uint32_t dE9_full, uint32_t rhs11) {
    /* When xE10[0] == 0:
     *   el10[0] == er10[0] == 0 => dCh11[0] = E8R[0] - E8L[0] = 0.
     *   el10[0] == er10[0] == 1 => dCh11[0] = E9R[0] - E9L[0] = dE9[0] (mod 2).
     * Unconditionally 0-FN for ALL (el10, er10, dE9_full, rhs11)! */
    if (((el10 ^ er10) & 1u) != 0u) return 1;
    return (((rhs11 ^ (el10 & dE9_full)) & 1u) == 0u) ? 1 : 0;
}

static inline int v76_ctz_prefix_ok_inline(uint32_t xe10, int c9, uint32_t rhs11) {
    int c10 = (int)v76_ctz32_inline(xe10);
    int p = c10;
    if (c9 < p) p = c9;
    if (p > 31) p = 31;
    if (p <= 0) return 1;
    uint32_t mask = (1u << (unsigned)p) - 1u;
    return ((rhs11 & mask) == 0u) ? 1 : 0;
}

static inline int v76_zeff_screen_inline(uint32_t el10, uint32_t er10, int c9, uint32_t rhs11) {
    uint32_t lomask = (c9 >= 31) ? 0x7fffffffu : ((c9 <= 0) ? 0u : ((1u << (unsigned)c9) - 1u));
    uint32_t z = (((~el10) & (~er10)) | ((~(el10 ^ er10)) & lomask)) & 0x7fffffffu;
    uint32_t adj = z & ((z << 1) & 0x7ffffffeu);
    uint32_t diff = rhs11 ^ (rhs11 << 1);
    return (((diff & adj) == 0u) && !((z & 1u) && (rhs11 & 1u))) ? 1 : 0;
}

static inline int v76_dp8_step_state(int cfg, int st) {
    int is31  = (cfg >> 7) & 1;
    int de9b  = (cfg >> 6) & 1;
    int nl11  = (cfg >> 5) & 1;
    int nr11  = (cfg >> 4) & 1;
    int e10lb = (cfg >> 3) & 1;
    int e10rb = (cfg >> 2) & 1;
    int d12b  = (cfg >> 1) & 1;
    int d11b  = cfg & 1;
    int nl10  = e10lb ^ 1;
    int nr10  = e10rb ^ 1;
    int c9    = (st >> 2) & 1;
    int br12  = (st >> 1) & 1;
    int br11  = st & 1;
    int out   = 0;
    for (int e9l = 0; e9l < 2; e9l++) {
        int s9 = e9l + de9b + c9;
        int e9r = s9 & 1;
        int nc9 = s9 >> 1;
        int v12 = (nr11 & e9r) - (nl11 & e9l) - br12;
        if (((v12 + 2) & 1) != d12b) continue;
        int nbr12 = (v12 < 0) ? 1 : 0;
        int base11 = (e10rb & e9r) - (e10lb & e9l) - br11;
        for (int e8l = 0; e8l < 2; e8l++) {
            int e8r = e8l ^ is31;
            int v11 = base11 + (nr10 & e8r) - (nl10 & e8l);
            if (((v11 + 2) & 1) != d11b) continue;
            int nbr11 = (v11 < 0) ? 1 : 0;
            out |= (1 << ((nc9 << 2) | (nbr12 << 1) | nbr11));
        }
    }
    return out;
}

static void v76_init_dp8_luts(void) {
    for (int cfg = 0; cfg < 256; cfg++) {
        int tr[8];
        for (int st = 0; st < 8; st++) tr[st] = v76_dp8_step_state(cfg, st);
        for (int nib = 0; nib < 2; nib++) {
            for (int v = 0; v < 16; v++) {
                int out = 0;
                for (int i = 0; i < 4; i++) {
                    if ((v >> i) & 1) out |= tr[nib * 4 + i];
                }
                V76_DP8_NIB[cfg][nib][v] = (uint8_t)out;
            }
        }
    }
}

static inline int v76_r12_r11_dp8_ref_inline(uint32_t el11, uint32_t er11,
                                             uint32_t el10, uint32_t er10,
                                             uint32_t rhs12, uint32_t rhs11,
                                             uint32_t dE9_full, uint32_t T) {
    uint32_t D12 = rhs12 - ((er11 & er10) - (el11 & el10));
    uint32_t D11 = rhs11 - T;
    uint32_t nel11 = ~el11, ner11 = ~er11;
    uint32_t cur = 1u; /* state (c9=0, br12=0, br11=0) */
    for (int b = 0; b < 32; b++) {
        int cfg = ((b == 31 ? 1 : 0) << 7)
                | ((int)((dE9_full >> (unsigned)b) & 1u) << 6)
                | ((int)((nel11 >> (unsigned)b) & 1u) << 5)
                | ((int)((ner11 >> (unsigned)b) & 1u) << 4)
                | ((int)((el10 >> (unsigned)b) & 1u) << 3)
                | ((int)((er10 >> (unsigned)b) & 1u) << 2)
                | ((int)((D12 >> (unsigned)b) & 1u) << 1)
                |  (int)((D11 >> (unsigned)b) & 1u);
        uint32_t nxt = 0u;
        for (int st = 0; st < 8; st++) {
            if ((cur >> (unsigned)st) & 1u) {
                nxt |= (uint32_t)v76_dp8_step_state(cfg, st);
            }
        }
        cur = nxt;
        if (cur == 0u) return 0;
    }
    return 1;
}

static inline int v76_r12_r11_dp8_fast_inline(uint32_t el11, uint32_t er11,
                                              uint32_t el10, uint32_t er10,
                                              uint32_t rhs12, uint32_t rhs11,
                                              uint32_t dE9_full, uint32_t T) {
    uint32_t D12 = rhs12 - ((er11 & er10) - (el11 & el10));
    uint32_t D11 = rhs11 - T;
    uint32_t nel11 = ~el11, ner11 = ~er11;
    uint32_t cur = 1u;
    for (int b = 0; b < 31; b++) {
        uint32_t cfg = (((dE9_full >> (unsigned)b) & 1u) << 6)
                     | (((nel11 >> (unsigned)b) & 1u) << 5)
                     | (((ner11 >> (unsigned)b) & 1u) << 4)
                     | (((el10 >> (unsigned)b) & 1u) << 3)
                     | (((er10 >> (unsigned)b) & 1u) << 2)
                     | (((D12 >> (unsigned)b) & 1u) << 1)
                     |  ((D11 >> (unsigned)b) & 1u);
        cur = (uint32_t)(V76_DP8_NIB[cfg][0][cur & 15u] | V76_DP8_NIB[cfg][1][cur >> 4]);
        if (cur == 0u) return 0;
    }
    {
        uint32_t cfg = 128u
                     | (((dE9_full >> 31) & 1u) << 6)
                     | (((nel11 >> 31) & 1u) << 5)
                     | (((ner11 >> 31) & 1u) << 4)
                     | (((el10 >> 31) & 1u) << 3)
                     | (((er10 >> 31) & 1u) << 2)
                     | (((D12 >> 31) & 1u) << 1)
                     |  ((D11 >> 31) & 1u);
        cur = (uint32_t)(V76_DP8_NIB[cfg][0][cur & 15u] | V76_DP8_NIB[cfg][1][cur >> 4]);
    }
    return (cur != 0u) ? 1 : 0;
}

uint32_t v76_ctz32(uint32_t x) { return v76_ctz32_inline(x); }
uint32_t v76_popcount32(uint32_t x) { return v76_popcount32_inline(x); }
int v76_b0_parity_ok(uint32_t el10, uint32_t er10, uint32_t dE9_full, uint32_t rhs11) {
    return v76_b0_parity_ok_inline(el10, er10, dE9_full, rhs11);
}
int v76_ctz_prefix_ok(uint32_t xe10, int c9, uint32_t rhs11) {
    return v76_ctz_prefix_ok_inline(xe10, c9, rhs11);
}
int v76_zeff_screen(uint32_t el10, uint32_t er10, int c9, uint32_t rhs11) {
    return v76_zeff_screen_inline(el10, er10, c9, rhs11);
}
int v76_r12_r11_dp8_ref(uint32_t el11, uint32_t er11, uint32_t el10, uint32_t er10,
                        uint32_t rhs12, uint32_t rhs11, uint32_t dE9_full, uint32_t T) {
    return v76_r12_r11_dp8_ref_inline(el11, er11, el10, er10, rhs12, rhs11, dE9_full, T);
}
int v76_r12_r11_dp8(uint32_t el11, uint32_t er11, uint32_t el10, uint32_t er10,
                    uint32_t rhs12, uint32_t rhs11, uint32_t dE9_full, uint32_t T) {
    if (closer_v7p5_lib_init() != 0) return 1;
    return v76_r12_r11_dp8_fast_inline(el11, er11, el10, er10, rhs12, rhs11, dE9_full, T);
}
int v76_s4_priority_score(uint32_t el10, uint32_t er10) {
    uint32_t xe10 = el10 ^ er10;
    int hw = (int)v76_popcount32_inline(xe10);
    int ctz0 = (xe10 & 1u) ? 100 : 0;
    return ctz0 + hw;
}
int closer_v7p6_check_lut_s5_fwd(uint32_t el11, uint32_t er11, uint32_t el10, uint32_t er10,
                                 uint32_t rhs12, uint32_t rhs11, uint32_t dE9_full) {
    if (closer_v7p5_lib_init() != 0) return 1;
    uint16_t cur = (uint16_t)(1u << 6);
    for (int b = 0; b < 32; b++) {
        int cfg = ((b == 31) << 7)
                | (int)(((dE9_full >> (unsigned)b) & 1u) << 6)
                | (int)(((el11 >> (unsigned)b) & 1u) << 5)
                | (int)(((er11 >> (unsigned)b) & 1u) << 4)
                | (int)(((el10 >> (unsigned)b) & 1u) << 3)
                | (int)(((er10 >> (unsigned)b) & 1u) << 2)
                | (int)(((rhs12 >> (unsigned)b) & 1u) << 1)
                | (int)((rhs11 >> (unsigned)b) & 1u);
        cur = (uint16_t)(
            LUT_S5_FWD[cfg][0][cur & 15u] |
            LUT_S5_FWD[cfg][1][(cur >> 4) & 15u] |
            LUT_S5_FWD[cfg][2][(cur >> 8) & 15u] |
            LUT_S5_FWD[cfg][3][cur >> 12]);
        if (!cur) return 0;
    }
    return 1;
}

/* Wave-81 F3_ac+R11+b31 Stage-4 iterative arc-consistency filter (zero heap, Lean-4 proved 0-FN).
 * Note: rhs_r11_s4 MUST be (dE11 - dW11), NOT subtracting dS1(E10). */
static inline uint8_t v75_b10_step_u8(uint8_t dchm, uint8_t dkm, int de10b, int cb10, int is31, int sub_b31) {
    uint8_t out = 0u;
    for (int dki = 0; dki < 3; dki++) {
        if (!((dkm >> dki) & 1u)) continue;
        int dk = dki - 1;
        for (int dci = 0; dci < 3; dci++) {
            if (!((dchm >> dci) & 1u)) continue;
            int s = (dci - 1) + dk - de10b - sub_b31 + cb10;
            if (s & 1) continue;
            if (is31) return 1u;
            int nc = ((s + 8) >> 1) - 4;
            if (nc >= -2 && nc <= 1) out |= (uint8_t)(1u << (nc + 2));
        }
    }
    return out;
}

static int v75_f3_ac_r11_b31_check_inner(uint32_t el11, uint32_t er11, uint32_t e12l, uint32_t e12r,
                                         uint32_t rhs_r13, uint32_t rhs_r12, uint32_t rhs_r11_s4,
                                         uint32_t de9_lo31, uint32_t dE10, uint32_t k_a6,
                                         int a7_31_xor_top, int use_r11, int use_ac, int use_b31) {
    const int n_bits = use_b31 ? 32 : 31;
    uint8_t avail_10[32], avail_9[32];
    uint16_t avail_pair[32];
    for (int b = 0; b < 32; b++) { avail_10[b] = 0xFu; avail_9[b] = 0xFu; avail_pair[b] = 0xFFFFu; }

    uint64_t fwd[33][2], bwd[33][2];
    uint8_t rfwd[33], rbwd[33];

    const int max_it = use_ac ? 6 : 1;
    for (int it = 0; it < max_it; it++) {
        uint8_t dk9_ok[32], dk10_ok[32];
        if (it == 0) {
            for (int b = 0; b < 32; b++) { dk9_ok[b] = 7u; dk10_ok[b] = 7u; }
        } else {
            for (int b = 0; b < 32; b++) {
                int p0 = (b + 6) & 31, p1 = (b + 11) & 31, p2 = (b + 25) & 31;
                uint8_t m9 = V75_LUT_XOR4[V75_LUT_XOR4[avail_9[p0]][avail_9[p1]]][avail_9[p2]];
                dk9_ok[b] = V75_LUT_DK3[m9];
                if (!dk9_ok[b]) return 0;
                if (use_r11) {
                    uint8_t m10 = V75_LUT_XOR4[V75_LUT_XOR4[avail_10[p0]][avail_10[p1]]][avail_10[p2]];
                    dk10_ok[b] = V75_LUT_DK3[m10];
                    if (!dk10_ok[b]) return 0;
                }
            }
        }

        fwd[0][0] = 1ULL << ((0 << 5) | (1 << 4) | (1 << 3) | (2 << 1) | 0);
        fwd[0][1] = 0ULL;
        for (int b = 0; b < n_bits; b++) {
            int de10b = (int)((dE10 >> b) & 1u), r13b = (int)((rhs_r13 >> b) & 1u);
            int r12b = (int)((rhs_r12 >> b) & 1u), ka6b = (int)((k_a6 >> b) & 1u);
            int e12l_b = (int)((e12l >> b) & 1u), e12r_b = (int)((e12r >> b) & 1u);
            int e11l_b = (int)((el11 >> b) & 1u), e11r_b = (int)((er11 >> b) & 1u);
            int de9b = (b < 31) ? (int)((de9_lo31 >> b) & 1u) : 0;
            int is31 = (b == 31);
            uint8_t dk9m = dk9_ok[b];
            uint16_t ap = avail_pair[b];
            uint64_t n0 = 0ULL, n1 = 0ULL;
            uint8_t b10t[4][4];
            for (int p9 = 0; p9 < 4; p9++)
                for (int cbi = 0; cbi < 4; cbi++)
                    b10t[p9][cbi] = v75_b10_step_u8(V75_LUT_DCH10[is31][p9], dk9m, de10b, cbi - 2, is31, is31);

            for (int ca6 = 0; ca6 < (use_b31 ? 2 : 1); ca6++) {
                uint64_t m = fwd[b][ca6];
                while (m) {
                    int s = __builtin_ctzll(m); m &= m - 1ULL;
                    int br10 = s & 1;
                    int cbi  = (s >> 1) & 3;
                    int cr12 = ((s >> 3) & 1) - 1;
                    int cr13 = ((s >> 4) & 1) - 1;
                    int ce10 = s >> 5;
                    for (int e10l = 0; e10l < 2; e10l++) {
                        int se10 = e10l + de10b + ce10;
                        int e10r = se10 & 1, nce10 = se10 >> 1;
                        int sa6 = e10l + ka6b + ca6;
                        int a6b = sa6 & 1, nca6 = use_b31 ? (sa6 >> 1) : 0;
                        int dch13 = (e12r_b ? e11r_b : e10r) - (e12l_b ? e11l_b : e10l);
                        int ncr13 = 0, de9_use = de9b;
                        if (!is31) {
                            int s13 = dch13 - r13b + cr13;
                            if (s13 & 1) continue;
                            ncr13 = ((s13 + 8) >> 1) - 4;
                            if (ncr13 < -1 || ncr13 > 0) continue;
                        } else {
                            de9_use = r13b ^ ((dch13 + cr13) & 1);
                            if (a6b != (a7_31_xor_top ^ de9_use)) continue;
                        }
                        for (int e9l = 0; e9l < 2; e9l++) {
                            int se9 = e9l + de9_use + br10;
                            int e9r = se9 & 1, nbr10 = se9 >> 1;
                            int pidx = (e10l << 3) | (e10r << 2) | (e9l << 1) | e9r;
                            if (!((ap >> pidx) & 1u)) continue;
                            int dch12 = (e11r_b ? e10r : e9r) - (e11l_b ? e10l : e9l);
                            int s12 = dch12 - r12b + cr12;
                            if (s12 & 1) continue;
                            int ncr12 = is31 ? 0 : (((s12 + 8) >> 1) - 4);
                            if (ncr12 < -1 || ncr12 > 0) continue;
                            uint8_t bm = b10t[(e9l << 1) | e9r][cbi];
                            if (!bm) continue;
                            if (is31) {
                                n0 |= 1ULL;
                            } else {
                                int base = (nce10 << 5) | ((ncr13 + 1) << 4) | ((ncr12 + 1) << 3) | nbr10;
                                uint64_t out = 0ULL;
                                for (int ncbi = 0; ncbi < 4; ncbi++)
                                    if ((bm >> ncbi) & 1u) out |= 1ULL << (base | (ncbi << 1));
                                if (nca6) n1 |= out; else n0 |= out;
                            }
                        }
                    }
                }
            }
            fwd[b + 1][0] = n0; fwd[b + 1][1] = n1;
            if (!(n0 | n1)) return 0;
        }
        if (!use_ac && !use_r11) return 1;

        bwd[n_bits][0] = fwd[n_bits][0]; bwd[n_bits][1] = fwd[n_bits][1];
        uint16_t new_pair[32];
        for (int b = 0; b < 32; b++) new_pair[b] = (b >= n_bits) ? avail_pair[b] : 0u;
        for (int b = n_bits - 1; b >= 0; b--) {
            int de10b = (int)((dE10 >> b) & 1u), r13b = (int)((rhs_r13 >> b) & 1u);
            int r12b = (int)((rhs_r12 >> b) & 1u), ka6b = (int)((k_a6 >> b) & 1u);
            int e12l_b = (int)((e12l >> b) & 1u), e12r_b = (int)((e12r >> b) & 1u);
            int e11l_b = (int)((el11 >> b) & 1u), e11r_b = (int)((er11 >> b) & 1u);
            int de9b = (b < 31) ? (int)((de9_lo31 >> b) & 1u) : 0;
            int is31 = (b == 31);
            uint8_t dk9m = dk9_ok[b];
            uint16_t ap = avail_pair[b], pm = 0u;
            uint8_t b10t[4][4];
            for (int p9 = 0; p9 < 4; p9++)
                for (int cbi = 0; cbi < 4; cbi++)
                    b10t[p9][cbi] = v75_b10_step_u8(V75_LUT_DCH10[is31][p9], dk9m, de10b, cbi - 2, is31, is31);
            uint64_t r0 = 0ULL, r1 = 0ULL;
            for (int ca6 = 0; ca6 < (use_b31 ? 2 : 1); ca6++) {
                uint64_t m = fwd[b][ca6];
                while (m) {
                    int s = __builtin_ctzll(m); m &= m - 1ULL;
                    int br10 = s & 1, cbi = (s >> 1) & 3;
                    int cr12 = ((s >> 3) & 1) - 1, cr13 = ((s >> 4) & 1) - 1, ce10 = s >> 5;
                    int keep = 0;
                    for (int e10l = 0; e10l < 2; e10l++) {
                        int se10 = e10l + de10b + ce10; int e10r = se10 & 1, nce10 = se10 >> 1;
                        int sa6 = e10l + ka6b + ca6; int a6b = sa6 & 1, nca6 = use_b31 ? (sa6 >> 1) : 0;
                        int dch13 = (e12r_b ? e11r_b : e10r) - (e12l_b ? e11l_b : e10l);
                        int ncr13 = 0, de9_use = de9b;
                        if (!is31) {
                            int s13 = dch13 - r13b + cr13;
                            if (s13 & 1) continue;
                            ncr13 = ((s13 + 8) >> 1) - 4;
                            if (ncr13 < -1 || ncr13 > 0) continue;
                        } else {
                            de9_use = r13b ^ ((dch13 + cr13) & 1);
                            if (a6b != (a7_31_xor_top ^ de9_use)) continue;
                        }
                        for (int e9l = 0; e9l < 2; e9l++) {
                            int se9 = e9l + de9_use + br10; int e9r = se9 & 1, nbr10 = se9 >> 1;
                            int pidx = (e10l << 3) | (e10r << 2) | (e9l << 1) | e9r;
                            if (!((ap >> pidx) & 1u)) continue;
                            int dch12 = (e11r_b ? e10r : e9r) - (e11l_b ? e10l : e9l);
                            int s12 = dch12 - r12b + cr12;
                            if (s12 & 1) continue;
                            int ncr12 = is31 ? 0 : (((s12 + 8) >> 1) - 4);
                            if (ncr12 < -1 || ncr12 > 0) continue;
                            uint8_t bm = b10t[(e9l << 1) | e9r][cbi];
                            if (!bm) continue;
                            int hit = 0;
                            if (is31) {
                                hit = (bwd[b + 1][0] & 1ULL) != 0ULL;
                            } else {
                                uint64_t nb = bwd[b + 1][nca6];
                                int base = (nce10 << 5) | ((ncr13 + 1) << 4) | ((ncr12 + 1) << 3) | nbr10;
                                for (int ncbi = 0; ncbi < 4; ncbi++)
                                    if (((bm >> ncbi) & 1u) && ((nb >> (base | (ncbi << 1))) & 1ULL)) { hit = 1; break; }
                            }
                            if (hit) { keep = 1; pm |= (uint16_t)(1u << pidx); }
                        }
                    }
                    if (keep) { if (ca6) r1 |= 1ULL << s; else r0 |= 1ULL << s; }
                }
            }
            bwd[b][0] = r0; bwd[b][1] = r1; new_pair[b] = pm;
            if (!(r0 | r1)) return 0;
        }
        for (int b = 0; b < 32; b++) avail_pair[b] = new_pair[b];

        if (use_r11) {
            rfwd[0] = (uint8_t)(1u << 2);
            for (int b = 0; b < n_bits; b++) {
                int r11b = (int)((rhs_r11_s4 >> b) & 1u);
                int is31 = (b == 31);
                uint8_t dkm = dk10_ok[b];
                uint16_t ap = avail_pair[b];
                uint8_t dch_union = 0u;
                for (int p = 0; p < 16; p++) if ((ap >> p) & 1u) dch_union |= V75_LUT_DCH11[is31][p];
                uint8_t nm = 0u;
                for (int cbi = 0; cbi < 4; cbi++) {
                    if (!((rfwd[b] >> cbi) & 1u)) continue;
                    nm |= v75_b10_step_u8(dch_union, dkm, r11b, cbi - 2, is31, 0);
                }
                rfwd[b + 1] = nm;
                if (!nm) return 0;
            }
            if (!use_ac) return 1;
            rbwd[n_bits] = rfwd[n_bits];
            for (int b = n_bits - 1; b >= 0; b--) {
                int r11b = (int)((rhs_r11_s4 >> b) & 1u);
                int is31 = (b == 31);
                uint8_t dkm = dk10_ok[b];
                uint16_t ap = avail_pair[b], pm = 0u;
                uint8_t rb = 0u;
                for (int cbi = 0; cbi < 4; cbi++) {
                    if (!((rfwd[b] >> cbi) & 1u)) continue;
                    int keep = 0;
                    for (int p = 0; p < 16; p++) {
                        if (!((ap >> p) & 1u)) continue;
                        uint8_t out = v75_b10_step_u8(V75_LUT_DCH11[is31][p], dkm, r11b, cbi - 2, is31, 0);
                        if (is31 ? (out != 0u) : ((out & rbwd[b + 1]) != 0u)) {
                            keep = 1; pm |= (uint16_t)(1u << p);
                        }
                    }
                    if (keep) rb |= (uint8_t)(1u << cbi);
                }
                rbwd[b] = rb; avail_pair[b] = pm;
                if (!rb) return 0;
            }
        }

        int changed = 0;
        for (int b = 0; b < n_bits; b++) {
            uint8_t na10 = 0u, na9 = 0u;
            uint16_t ap = avail_pair[b];
            for (int p = 0; p < 16; p++) if ((ap >> p) & 1u) {
                na10 |= (uint8_t)(1u << (p >> 2));
                na9  |= (uint8_t)(1u << (p & 3));
            }
            if (na10 != avail_10[b] || na9 != avail_9[b]) changed = 1;
            avail_10[b] = na10; avail_9[b] = na9;
        }
        if (!use_ac || !changed) break;
    }
    return 1;
}

int v75_f3_ac_r11_b31_check(uint32_t el11, uint32_t er11, uint32_t e12l, uint32_t e12r,
                            uint32_t rhs_r13, uint32_t rhs_r12, uint32_t rhs_r11_s4,
                            uint32_t de9_lo31, uint32_t dE10, uint32_t k_a6,
                            int a7_31_xor_top, int use_r11, int use_ac, int use_b31) {
    if (closer_v7p5_lib_init() != 0) return 1;
    return v75_f3_ac_r11_b31_check_inner(el11, er11, e12l, e12r, rhs_r13, rhs_r12,
                                         rhs_r11_s4, de9_lo31, dE10, k_a6, a7_31_xor_top,
                                         use_r11, use_ac, use_b31);
}

static inline int v75_fdiv2(int t) {
    return (t >= 0) ? (t / 2) : ((t - 1) / 2);
}

static inline unsigned v75_ctz32(uint32_t x) {
    return x ? (unsigned)__builtin_ctz(x) : 32u;
}

/* Multiplier 1: exact 9-bit sign-index of dW11 = -ds1(W16, 0x11002000) -> 0..511 */
static inline int v75_ok26_dw11_idx(uint32_t dw11) {
    static const unsigned TAPS[9] = {3u, 5u, 7u, 9u, 11u, 14u, 18u, 26u, 28u};
    uint32_t ds1 = 0u - dw11;
    uint32_t acc = 0u;
    int idx = 0;
    for (int i = 0; i < 9; i++) {
        unsigned b = TAPS[i];
        uint32_t mask = (b + 2u < 32u) ? ((1u << (b + 2u)) - 1u) : 0xffffffffu;
        uint32_t rem = (ds1 - acc) & mask;
        if ((rem >> (b + 1u)) & 1u) {
            idx |= (1 << i);
            acc -= (1u << b);
        } else {
            acc += (1u << b);
        }
    }
    if ((0u - acc) != dw11) return -1;
    return idx;
}

static inline int v75_ok26_dw11_check(uint32_t dw11) {
    int idx = v75_ok26_dw11_idx(dw11);
    if (idx < 0) return 1; /* Defensive 0-FN fallback for non-standard dW11 */
    return (int)((V75_OK26_DW11_LUT[idx >> 6] >> (idx & 63)) & 1ULL);
}

/* Shared exact dp6_b10 check using H195b's 272 B L1 LUTs */
static inline int v75_dp6_b10_check(const uint8_t pm[32], uint32_t dE10, unsigned c9) {
    uint8_t cur_m = (uint8_t)(1u << 2); /* c=0 (idx 1), br10=0 */
    for (unsigned k = 0; k < 32u; k++) {
        uint8_t p12 = V75_LUT_XOR4[pm[(k + 6u) & 31u]][pm[(k + 11u) & 31u]];
        uint8_t ad = V75_LUT_ALLOW_DK[V75_LUT_XOR4[p12][pm[(k + 25u) & 31u]]];
        int de10k = (int)((dE10 >> k) & 1u);
        int hk = (k == 31u) ? 1 : 0;
        uint8_t pxk = pm[k];
        int can_00 = (pxk & 1u) != 0u;
        int can_11 = (pxk & 8u) != 0u;
        int can_x0 = can_00 || can_11;
        int can_x1 = (pxk & 6u) != 0u;
        uint8_t nxt_m = 0u;
        for (int st = 0; st < 6; st++) {
            if (!((cur_m >> st) & 1u)) continue;
            int c = (st >> 1) - 1;
            int br10 = st & 1;
            for (int dk = -1; dk <= 1; dk++) {
                if (!((ad >> (dk + 1)) & 1u)) continue;
                int t = de10k + dk - hk + c;
                int rk = t & 1;
                int nc = v75_fdiv2(t);
                if (k < 31u && (nc < -1 || nc > 1)) continue;
                if (k < c9 && rk != 0) continue;
                if (k < 31u) {
                    if (can_x0 && br10 == rk)
                        nxt_m |= (uint8_t)(1u << (((nc + 1) << 1) | br10));
                    if (can_x1) {
                        if (br10 == rk)
                            nxt_m |= (uint8_t)(1u << (((nc + 1) << 1) | br10));
                        else {
                            nxt_m |= (uint8_t)(1u << (((nc + 1) << 1) | 0));
                            nxt_m |= (uint8_t)(1u << (((nc + 1) << 1) | 1));
                        }
                    }
                } else {
                    if ((can_00 && br10 == rk) || (can_11 && br10 != rk) || can_x1)
                        nxt_m |= 1u;
                }
            }
        }
        cur_m = nxt_m;
        if (!cur_m) return 0;
    }
    return 1;
}

/* Multiplier 2: H188b Stage-4 pre-EL10 F3_r13 (16->6 state, 0 FN!) */
static inline unsigned v75_pack16(int ce10, int cr13, int ce9, int cr12) {
    return (unsigned)((ce10 << 3) | ((cr13 + 1) << 2) | (ce9 << 1) | (cr12 + 1));
}

static int v75_f3_r13_check(uint32_t el11, uint32_t er11, uint32_t e12l, uint32_t e12r,
                            uint32_t rhs13_0, uint32_t rhs12, uint32_t de9_lo31, uint32_t dE10) {
    uint16_t fwd[33];
    fwd[0] = (uint16_t)(1u << v75_pack16(0, 0, 0, 0));
    for (unsigned b = 0; b < 32u; b++) {
        int de10b = (int)((dE10 >> b) & 1u);
        int r13b = (int)((rhs13_0 >> b) & 1u), r12b = (int)((rhs12 >> b) & 1u);
        int e12lb = (int)((e12l >> b) & 1u), e12rb = (int)((e12r >> b) & 1u);
        int e11lb = (int)((el11 >> b) & 1u), e11rb = (int)((er11 >> b) & 1u);
        int d0 = (b < 31u) ? (int)((de9_lo31 >> b) & 1u) : 0;
        int d1 = (b < 31u) ? d0 : 1;
        uint16_t cur = fwd[b], nxt = 0u;
        while (cur) {
            int st = __builtin_ctz((unsigned)cur);
            cur &= (uint16_t)(cur - 1u);
            int ce10 = (st >> 3) & 1, cr13 = ((st >> 2) & 1) - 1;
            int ce9 = (st >> 1) & 1, cr12 = (st & 1) - 1;
            for (int e10l = 0; e10l < 2; e10l++) {
                int se10 = e10l + de10b + ce10;
                int e10r = se10 & 1, nce10 = se10 >> 1;
                int dch13 = (e12rb ? e11rb : e10r) - (e12lb ? e11lb : e10l);
                for (int de9b = d0; de9b <= d1; de9b++) {
                    int ncr13;
                    if (b < 31u) {
                        int s13 = dch13 - r13b + cr13;
                        if (s13 & 1) continue;
                        ncr13 = v75_fdiv2(s13);
                        if (ncr13 != -1 && ncr13 != 0) continue;
                    } else {
                        if ((r13b ^ ((dch13 + cr13) & 1)) != de9b) continue;
                        ncr13 = 0;
                    }
                    for (int e9l = 0; e9l < 2; e9l++) {
                        int se9 = e9l + de9b + ce9;
                        int e9r = se9 & 1, nce9 = se9 >> 1;
                        int s12 = (e11rb ? e10r : e9r) - (e11lb ? e10l : e9l) - r12b + cr12;
                        if (s12 & 1) continue;
                        int ncr12 = v75_fdiv2(s12);
                        if (ncr12 == -1 || ncr12 == 0)
                            nxt |= (uint16_t)(1u << v75_pack16(nce10, ncr13, nce9, ncr12));
                    }
                }
            }
        }
        fwd[b + 1u] = nxt;
        if (!nxt) return 0;
    }
    uint16_t bwd[33];
    uint8_t pm[32];
    bwd[32] = fwd[32];
    for (int b = 31; b >= 0; b--) {
        unsigned bu = (unsigned)b;
        int de10b = (int)((dE10 >> bu) & 1u);
        int r13b = (int)((rhs13_0 >> bu) & 1u), r12b = (int)((rhs12 >> bu) & 1u);
        int e12lb = (int)((e12l >> bu) & 1u), e12rb = (int)((e12r >> bu) & 1u);
        int e11lb = (int)((el11 >> bu) & 1u), e11rb = (int)((er11 >> bu) & 1u);
        int d0 = (bu < 31u) ? (int)((de9_lo31 >> bu) & 1u) : 0;
        int d1 = (bu < 31u) ? d0 : 1;
        uint16_t cur = fwd[bu], bnxt = bwd[bu + 1u], bcur = 0u;
        uint8_t p = 0u;
        while (cur) {
            int st = __builtin_ctz((unsigned)cur);
            cur &= (uint16_t)(cur - 1u);
            int ce10 = (st >> 3) & 1, cr13 = ((st >> 2) & 1) - 1;
            int ce9 = (st >> 1) & 1, cr12 = (st & 1) - 1;
            for (int e10l = 0; e10l < 2; e10l++) {
                int se10 = e10l + de10b + ce10;
                int e10r = se10 & 1, nce10 = se10 >> 1;
                int dch13 = (e12rb ? e11rb : e10r) - (e12lb ? e11lb : e10l);
                for (int de9b = d0; de9b <= d1; de9b++) {
                    int ncr13;
                    if (bu < 31u) {
                        int s13 = dch13 - r13b + cr13;
                        if (s13 & 1) continue;
                        ncr13 = v75_fdiv2(s13);
                        if (ncr13 != -1 && ncr13 != 0) continue;
                    } else {
                        if ((r13b ^ ((dch13 + cr13) & 1)) != de9b) continue;
                        ncr13 = 0;
                    }
                    for (int e9l = 0; e9l < 2; e9l++) {
                        int se9 = e9l + de9b + ce9;
                        int e9r = se9 & 1, nce9 = se9 >> 1;
                        int s12 = (e11rb ? e10r : e9r) - (e11lb ? e10l : e9l) - r12b + cr12;
                        if (s12 & 1) continue;
                        int ncr12 = v75_fdiv2(s12);
                        if ((ncr12 == -1 || ncr12 == 0) &&
                            ((bnxt >> v75_pack16(nce10, ncr13, nce9, ncr12)) & 1u)) {
                            bcur |= (uint16_t)(1u << st);
                            p |= (uint8_t)(1u << ((e9l << 1) | e9r));
                        }
                    }
                }
            }
        }
        bwd[bu] = bcur;
        pm[bu] = p;
    }
    if (!(bwd[0] & (1u << v75_pack16(0, 0, 0, 0)))) return 0;
    unsigned c9 = v75_ctz32(de9_lo31 & 0x7fffffffu);
    if (c9 > 31u) c9 = 31u;
    return v75_dp6_b10_check(pm, dE10, c9);
}

/* Multiplier 3: H195b 199.4x Stage-5 F2_ac+M9 -> F2_ac+M9_u2 (ZERO dE16/cf16/cf12 assumptions!) */
static inline int v75_r12r11_ac_pass(uint32_t el11, uint32_t er11, uint32_t el10, uint32_t er10,
                                     uint32_t rhs12, uint32_t rhs11, uint32_t dE9,
                                     const uint8_t avail[32], uint8_t out_pm[32]) {
    uint8_t fwd[33];
    fwd[0] = (uint8_t)(1u << 3);
    for (unsigned b = 0; b < 32u; b++) {
        int de9b = (int)((dE9 >> b) & 1u);
        int e11l = (int)((el11 >> b) & 1u), e11r = (int)((er11 >> b) & 1u);
        int e10l = (int)((el10 >> b) & 1u), e10r = (int)((er10 >> b) & 1u);
        int r12b = (int)((rhs12 >> b) & 1u), r11b = (int)((rhs11 >> b) & 1u);
        int is31 = (b == 31u) ? 1 : 0;
        uint8_t av = avail[b], cur = fwd[b], nxt = 0u;
        for (int st = 0; st < 8; st++) {
            if (!((cur >> st) & 1u)) continue;
            int ce9 = st >> 2, cr12 = ((st >> 1) & 1) - 1, cr11 = (st & 1) - 1;
            for (int e9l = 0; e9l < 2; e9l++) {
                int se = e9l + de9b + ce9, e9r = se & 1, nce = se >> 1;
                int s12 = (e11r ? e10r : e9r) - (e11l ? e10l : e9l) - r12b + cr12;
                if (s12 & 1) continue;
                int ncr12 = v75_fdiv2(s12);
                if (ncr12 < -1 || ncr12 > 0) continue;
                for (int e8l = 0; e8l < 2; e8l++) {
                    if (!((av >> ((e9l << 2) | (e9r << 1) | e8l)) & 1u)) continue;
                    int e8r = e8l ^ is31;
                    int s11 = (e10r ? e9r : e8r) - (e10l ? e9l : e8l) - r11b + cr11;
                    if (s11 & 1) continue;
                    int ncr11 = v75_fdiv2(s11);
                    if (ncr11 < -1 || ncr11 > 0) continue;
                    nxt |= (uint8_t)(1u << ((nce << 2) | ((ncr12 + 1) << 1) | (ncr11 + 1)));
                }
            }
        }
        fwd[b + 1u] = nxt;
        if (!nxt) return 0;
    }
    uint8_t bwd[33];
    bwd[32] = fwd[32];
    for (int b = 31; b >= 0; b--) {
        unsigned bu = (unsigned)b;
        int de9b = (int)((dE9 >> bu) & 1u);
        int e11l = (int)((el11 >> bu) & 1u), e11r = (int)((er11 >> bu) & 1u);
        int e10l = (int)((el10 >> bu) & 1u), e10r = (int)((er10 >> bu) & 1u);
        int r12b = (int)((rhs12 >> bu) & 1u), r11b = (int)((rhs11 >> bu) & 1u);
        int is31 = (bu == 31u) ? 1 : 0;
        uint8_t av = avail[bu], cur = fwd[bu], bnxt = bwd[bu + 1u], bcur = 0u, p = 0u;
        for (int st = 0; st < 8; st++) {
            if (!((cur >> st) & 1u)) continue;
            int ce9 = st >> 2, cr12 = ((st >> 1) & 1) - 1, cr11 = (st & 1) - 1;
            for (int e9l = 0; e9l < 2; e9l++) {
                int se = e9l + de9b + ce9, e9r = se & 1, nce = se >> 1;
                int s12 = (e11r ? e10r : e9r) - (e11l ? e10l : e9l) - r12b + cr12;
                if (s12 & 1) continue;
                int ncr12 = v75_fdiv2(s12);
                if (ncr12 < -1 || ncr12 > 0) continue;
                for (int e8l = 0; e8l < 2; e8l++) {
                    int bi = (e9l << 2) | (e9r << 1) | e8l;
                    if (!((av >> bi) & 1u)) continue;
                    int e8r = e8l ^ is31;
                    int s11 = (e10r ? e9r : e8r) - (e10l ? e9l : e8l) - r11b + cr11;
                    if (s11 & 1) continue;
                    int ncr11 = v75_fdiv2(s11);
                    if (ncr11 < -1 || ncr11 > 0) continue;
                    int nst = (nce << 2) | ((ncr12 + 1) << 1) | (ncr11 + 1);
                    if ((bnxt >> nst) & 1u) {
                        bcur |= (uint8_t)(1u << st);
                        p |= (uint8_t)(1u << bi);
                    }
                }
            }
        }
        bwd[bu] = bcur;
        out_pm[bu] = p;
    }
    return (bwd[0] & (1u << 3)) != 0u;
}

static inline int v75_m9_tighten(int s1_req, uint8_t avail[32]) {
    if (s1_req < 0) return 1;
    static const unsigned POS[3][3] = {{12u, 17u, 31u}, {26u, 31u, 13u}, {31u, 4u, 18u}};
    for (int i = 0; i < 3; i++) {
        unsigned a = POS[i][0], b = POS[i][1], c = POS[i][2];
        int req = (s1_req >> i) & 1;
        unsigned ma = ((avail[a] & 0x55u) ? 1u : 0u) | ((avail[a] & 0xaau) ? 2u : 0u);
        unsigned mb = ((avail[b] & 0x55u) ? 1u : 0u) | ((avail[b] & 0xaau) ? 2u : 0u);
        unsigned mc = ((avail[c] & 0x55u) ? 1u : 0u) | ((avail[c] & 0xaau) ? 2u : 0u);
        unsigned na = 0u, nb = 0u, nc = 0u;
        for (unsigned va = 0; va < 2u; va++) {
            if (!((ma >> va) & 1u)) continue;
            for (unsigned vb = 0; vb < 2u; vb++) {
                if (!((mb >> vb) & 1u)) continue;
                unsigned vc = (unsigned)req ^ va ^ vb;
                if ((mc >> vc) & 1u) {
                    na |= 1u << va;
                    nb |= 1u << vb;
                    nc |= 1u << vc;
                }
            }
        }
        if (!na || !nb || !nc) return 0;
        avail[a] &= (uint8_t)(((na & 1u) ? 0x55u : 0u) | ((na & 2u) ? 0xaau : 0u));
        avail[b] &= (uint8_t)(((nb & 1u) ? 0x55u : 0u) | ((nb & 2u) ? 0xaau : 0u));
        avail[c] &= (uint8_t)(((nc & 1u) ? 0x55u : 0u) | ((nc & 2u) ? 0xaau : 0u));
        if (!avail[a] || !avail[b] || !avail[c]) return 0;
    }
    return 1;
}

static inline int v75_dp6_e8_ac_pass(uint32_t dE10, unsigned c9,
                                     const uint8_t avail[32], uint8_t out_av[32],
                                     int do_bwd) {
    uint8_t pm_e9[32];
    for (unsigned b = 0; b < 32u; b++) pm_e9[b] = V75_LUT_E9_FROM_E8[avail[b]];
    uint8_t fwd[33], ad_arr[32];
    fwd[0] = (uint8_t)(1u << 2);
    for (unsigned k = 0; k < 32u; k++) {
        uint8_t p1 = pm_e9[(k + 6u) & 31u];
        uint8_t p2 = pm_e9[(k + 11u) & 31u];
        uint8_t p3 = pm_e9[(k + 25u) & 31u];
        uint8_t ad = V75_LUT_ALLOW_DK[V75_LUT_XOR4[V75_LUT_XOR4[p1][p2]][p3]];
        ad_arr[k] = ad;
        int de10k = (int)((dE10 >> k) & 1u), hk = (k == 31u) ? 1 : 0, is31 = hk;
        uint8_t pk8 = avail[k], cur = fwd[k], nxt = 0u;
        for (int st = 0; st < 6; st++) {
            if (!((cur >> st) & 1u)) continue;
            int c = (st >> 1) - 1, br10 = st & 1;
            for (int dk = -1; dk <= 1; dk++) {
                if (!((ad >> (dk + 1)) & 1u)) continue;
                int t = de10k + dk - hk + c, rk = t & 1, nc = v75_fdiv2(t);
                if (k < 31u && (nc < -1 || nc > 1)) continue;
                if (k < c9 && rk != 0) continue;
                uint8_t m8 = pk8;
                while (m8) {
                    int idx = __builtin_ctz((unsigned)m8);
                    m8 &= (uint8_t)(m8 - 1u);
                    int e9l = idx >> 2, e9r = (idx >> 1) & 1, e8l = idx & 1, e8r = e8l ^ is31;
                    for (int e7 = 0; e7 < 2; e7++) {
                        int s = (e9r ? e8r : e7) - (e9l ? e8l : e7) - rk - br10;
                        if (s & 1) continue;
                        int nbr = -(s >> 1);
                        if (nbr == 0 || nbr == 1) {
                            nxt |= (k < 31u) ? (uint8_t)(1u << (((nc + 1) << 1) | nbr)) : 1u;
                        }
                    }
                }
            }
        }
        fwd[k + 1u] = nxt;
        if (!nxt) return 0;
    }
    if (!do_bwd) return 1;
    uint8_t bwd[33], new_av[32];
    uint8_t new_p1[32] = {0}, new_p2[32] = {0}, new_p3[32] = {0};
    bwd[32] = fwd[32];
    for (int k = 31; k >= 0; k--) {
        unsigned ku = (unsigned)k;
        uint8_t p1 = pm_e9[(ku + 6u) & 31u];
        uint8_t p2 = pm_e9[(ku + 11u) & 31u];
        uint8_t p3 = pm_e9[(ku + 25u) & 31u];
        uint8_t ad = ad_arr[ku];
        int de10k = (int)((dE10 >> ku) & 1u), hk = (ku == 31u) ? 1 : 0, is31 = hk;
        uint8_t pk8 = avail[ku], cur = fwd[ku], bnxt = bwd[ku + 1u];
        uint8_t bcur = 0u, used_dk = 0u, used_idx = 0u;
        for (int st = 0; st < 6; st++) {
            if (!((cur >> st) & 1u)) continue;
            int c = (st >> 1) - 1, br10 = st & 1;
            for (int dk = -1; dk <= 1; dk++) {
                if (!((ad >> (dk + 1)) & 1u)) continue;
                int t = de10k + dk - hk + c, rk = t & 1, nc = v75_fdiv2(t);
                if (ku < 31u && (nc < -1 || nc > 1)) continue;
                if (ku < c9 && rk != 0) continue;
                uint8_t m8 = pk8;
                while (m8) {
                    int idx = __builtin_ctz((unsigned)m8);
                    m8 &= (uint8_t)(m8 - 1u);
                    int e9l = idx >> 2, e9r = (idx >> 1) & 1, e8l = idx & 1, e8r = e8l ^ is31;
                    for (int e7 = 0; e7 < 2; e7++) {
                        int s = (e9r ? e8r : e7) - (e9l ? e8l : e7) - rk - br10;
                        if (s & 1) continue;
                        int nbr = -(s >> 1);
                        if (nbr == 0 || nbr == 1) {
                            unsigned nst = (ku < 31u) ? (unsigned)(((nc + 1) << 1) | nbr) : 0u;
                            if ((bnxt >> nst) & 1u) {
                                bcur |= (uint8_t)(1u << st);
                                used_dk |= (uint8_t)(1u << (dk + 1));
                                used_idx |= (uint8_t)(1u << idx);
                            }
                        }
                    }
                }
            }
        }
        bwd[ku] = bcur;
        new_av[ku] = used_idx;
        if (used_dk == 7u) {
            new_p1[(ku + 6u) & 31u] |= p1;
            new_p2[(ku + 11u) & 31u] |= p2;
            new_p3[(ku + 25u) & 31u] |= p3;
        } else {
            uint8_t u1 = 0u, u2 = 0u, u3 = 0u;
            for (int v1 = 0; v1 < 4; v1++) {
                if (!((p1 >> v1) & 1u)) continue;
                for (int v2 = 0; v2 < 4; v2++) {
                    if (!((p2 >> v2) & 1u)) continue;
                    int v12 = v1 ^ v2;
                    for (int v3 = 0; v3 < 4; v3++) {
                        if (!((p3 >> v3) & 1u)) continue;
                        int v = v12 ^ v3;
                        int dk = (v >> 1) - (v & 1);
                        if ((used_dk >> (dk + 1)) & 1u) {
                            u1 |= (uint8_t)(1u << v1);
                            u2 |= (uint8_t)(1u << v2);
                            u3 |= (uint8_t)(1u << v3);
                        }
                    }
                }
            }
            new_p1[(ku + 6u) & 31u] |= u1;
            new_p2[(ku + 11u) & 31u] |= u2;
            new_p3[(ku + 25u) & 31u] |= u3;
        }
    }
    if (!(bwd[0] & (1u << 2))) return 0;
    for (unsigned b = 0; b < 32u; b++) {
        uint8_t ep = (uint8_t)(new_p1[b] & new_p2[b] & new_p3[b]);
        uint8_t nv = (uint8_t)(new_av[b] & V75_LUT_E8_FROM_E9[ep]);
        if (!nv) return 0;
        out_av[b] = nv;
    }
    return 1;
}

static int v75_f2_ac_core(uint32_t el11, uint32_t er11, uint32_t el10, uint32_t er10,
                          uint32_t rhs12, uint32_t rhs11, uint32_t dE9, uint32_t dE10,
                          int s1_req, int max_iters, int u_pin) {
    uint8_t avail[32];
    memset(avail, 0xff, 32u);
    if (u_pin == 0) avail[31] = 0x55u;
    else if (u_pin == 1) avail[31] = 0xaau;
    unsigned c9 = v75_ctz32(dE9);
    if (c9 > 31u) c9 = 31u;
    for (int it = 0; it < max_iters; it++) {
        uint8_t old_av[32], pm[32], new_av[32];
        memcpy(old_av, avail, 32u);
        if (!v75_r12r11_ac_pass(el11, er11, el10, er10, rhs12, rhs11, dE9, avail, pm)) return 0;
        for (unsigned b = 0; b < 32u; b++) {
            avail[b] &= pm[b];
            if (!avail[b]) return 0;
        }
        if (!v75_m9_tighten(s1_req, avail)) return 0;
        int do_bwd = (it + 1 < max_iters) ? 1 : 0;
        if (!v75_dp6_e8_ac_pass(dE10, c9, avail, new_av, do_bwd)) return 0;
        if (!do_bwd) return 1;
        int changed = 0;
        for (unsigned b = 0; b < 32u; b++) {
            avail[b] &= new_av[b];
            if (!avail[b]) return 0;
            if (avail[b] != old_av[b]) changed = 1;
        }
        if (!changed) break;
    }
    return 1;
}

static inline int v75_f2_ac_m9_check(uint32_t el11, uint32_t er11, uint32_t el10, uint32_t er10,
                                     uint32_t rhs12, uint32_t rhs11, uint32_t dE9, uint32_t dE10, int s1_req) {
    return v75_f2_ac_core(el11, er11, el10, er10, rhs12, rhs11, dE9, dE10, s1_req, 6, -1);
}

static inline int v75_f2_ac_m9_u2_check(uint32_t el11, uint32_t er11, uint32_t el10, uint32_t er10,
                                        uint32_t rhs12, uint32_t rhs11, uint32_t dE9, uint32_t dE10, int s1_req) {
    if (v75_f2_ac_core(el11, er11, el10, er10, rhs12, rhs11, dE9, dE10, s1_req, 6, 0)) return 1;
    return v75_f2_ac_core(el11, er11, el10, er10, rhs12, rhs11, dE9, dE10, s1_req, 6, 1);
}

/* Multiplier 4: CyberAxe b=18 -> 25..31 Gap-Jump (r12_reach[33] + exact 16-state (ce9, cr12, c_s10) lookahead!)
 * Note: specializes to exact 8-state (ce9, cr12, bw_s1) whenever k < ctz(dE9) (xe9[k] == 0 => dCh10[k] == 0).
 *
 * WAVE-80 SAFETY INVARIANT (Lamb @lamb356 catch):
 *   This gap-jump assumes Stage-5 r12 is EXACTLY closed with dW[9] == 0 (d12 == 0 residual),
 *   i.e. Ch(E11, E10, E9) == rhs12 with zero unclosed d12/dW[9] term. NEVER enable or call
 *   v75_gapjump_b18_ok on an unclosed d12 != 0 / dW[9] != 0 path (on Wave-80 GPU tests,
 *   gj_s5=1 on d12 != 0 dropped 11/11 valid candidates). Passing d12_residual != 0 fails open. */
static void v75_build_r12_reach(uint8_t r12_reach[33], uint32_t el11, uint32_t er11,
                                uint32_t el10, uint32_t er10, uint32_t rhs12, uint32_t dE9) {
    r12_reach[32] = 0x0fu;
    for (int b = 31; b >= 0; b--) {
        int e11l = (int)((el11 >> b) & 1u), e11r = (int)((er11 >> b) & 1u);
        int e10l = (int)((el10 >> b) & 1u), e10r = (int)((er10 >> b) & 1u);
        int de9b = (int)((dE9 >> b) & 1u), r12b = (int)((rhs12 >> b) & 1u);
        int cfg = (e11l << 5) | (e11r << 4) | (e10l << 3) | (e10r << 2) | (de9b << 1) | r12b;
        uint8_t nxt = r12_reach[b + 1], cur = 0u;
        for (int st = 0; st < 4; st++) {
            if (LUT_R12[cfg][1 << st] & nxt) cur |= (uint8_t)(1u << st);
        }
        r12_reach[b] = cur;
    }
}

static inline int v75_gapjump_b18_ok(const uint8_t r12_reach[33],
                                     uint32_t el11, uint32_t er11,
                                     uint32_t el10, uint32_t er10,
                                     uint32_t rhs12, uint32_t dE9, uint32_t dE10,
                                     uint32_t e9l_acc, uint32_t e9r_acc,
                                     int c_e9, int c_r12,
                                     uint32_t d12_residual) {
    /* Wave-80 fail-open guard: valid ONLY when Stage-5 dW[9] == 0 (d12_residual == 0). */
    if (d12_residual != 0u) return 1;
    /* 1. Jump b = 18..24 using exact 4-state LUT_R12 ∩ r12_reach */
    uint8_t m4 = (uint8_t)(1u << ((c_e9 << 1) | (c_r12 + 1)));
    for (int b = 18; b < 25; b++) {
        int cfg = (int)(((el11 >> b) & 1u) << 5)
                | (int)(((er11 >> b) & 1u) << 4)
                | (int)(((el10 >> b) & 1u) << 3)
                | (int)(((er10 >> b) & 1u) << 2)
                | (int)(((dE9 >> b) & 1u) << 1)
                | (int)((rhs12 >> b) & 1u);
        m4 = (uint8_t)(LUT_R12[cfg][m4] & r12_reach[b + 1]);
        if (!m4) return 0;
    }
    /* 2. Exact 16-state (ce9, cr12, c_s10 in {-2,-1,0,1}) lookahead over b = 25..31 (k = 0..6):
     *    S1(e9r)[k] - S1(e9l)[k] + dCh10[k] - dE10[k] + c_s10 == 2 * nc_s10
     *    For k < c9 (xe9[k] == 0): dCh10[k] == 0, reducing strictly to bw_s1 in {0, 1}! */
    uint16_t m16 = 0u;
    for (int s4 = 0; s4 < 4; s4++) {
        if ((m4 >> s4) & 1u) m16 |= (uint16_t)(1u << ((s4 << 2) | 2)); /* c_s10 = 0 (idx 2) */
    }
    for (int k = 0; k < 7; k++) {
        int b = k + 25;
        int e11l = (int)((el11 >> b) & 1u), e11r = (int)((er11 >> b) & 1u);
        int e10l = (int)((el10 >> b) & 1u), e10r = (int)((er10 >> b) & 1u);
        int de9b = (int)((dE9 >> b) & 1u),  r12b = (int)((rhs12 >> b) & 1u);
        int pL = (int)(((e9l_acc >> (k + 6)) ^ (e9l_acc >> (k + 11))) & 1u);
        int pR = (int)(((e9r_acc >> (k + 6)) ^ (e9r_acc >> (k + 11))) & 1u);
        int xe9k = (int)(((e9l_acc ^ e9r_acc) >> k) & 1u);
        int de10k = (int)((dE10 >> k) & 1u);
        int d_lo = xe9k ? -1 : 0, d_hi = xe9k ? 1 : 0;
        uint8_t rr = r12_reach[b + 1];
        uint16_t nm16 = 0u, mm = m16;
        while (mm) {
            int st = __builtin_ctz((unsigned)mm);
            mm &= (uint16_t)(mm - 1u);
            int ce9 = st >> 3, cr12 = ((st >> 2) & 1) - 1, cs10 = (st & 3) - 2;
            for (int e9l = 0; e9l < 2; e9l++) {
                int se9 = e9l + de9b + ce9, e9r = se9 & 1, nce9 = se9 >> 1;
                int s12 = ((e11r ? e10r : e9r) - (e11l ? e10l : e9l)) - r12b + cr12;
                if (s12 & 1) continue;
                int ncr12 = s12 >> 1;
                if (ncr12 < -1 || ncr12 > 0) continue;
                int ns4 = (nce9 << 1) | (ncr12 + 1);
                if (!((rr >> ns4) & 1u)) continue;
                int ds1 = (pR ^ e9r) - (pL ^ e9l);
                for (int dch = d_lo; dch <= d_hi; dch++) {
                    int s = ds1 + dch - de10k + cs10;
                    if (!(s & 1)) {
                        int nc = v75_fdiv2(s);
                        if (nc >= -2 && nc <= 1) nm16 |= (uint16_t)(1u << ((ns4 << 2) | (nc + 2)));
                    }
                }
            }
        }
        m16 = nm16;
        if (!m16) return 0;
    }
    return 1;
}

/* Multiplier 5: Exact zero-dup 2-state xW12 carry-mask automaton + 32-state f12 ∩ maj11 verifier
 *             + H186 exact fused 4-state (bw, c10) + S1_pin T=0 Inverse-MITM! */
static inline unsigned v75_carry_pow_step(int db, unsigned m, int xb) {
    unsigned has0 = m & 1u, has1 = (m >> 1) & 1u, out = 0u;
    if (has0 && (db == xb))        out |= db ? 3u : 1u;
    if (has1 && ((db ^ 1) == xb))  out |= db ? 2u : 3u;
    return out;
}

static int v75_xw12_valid(uint32_t dW12, uint32_t xW12) {
    unsigned m = 1u;
    for (unsigned b = 0; b < 32u && m; b++) {
        m = v75_carry_pow_step((int)((dW12 >> b) & 1u), m, (int)((xW12 >> b) & 1u));
    }
    return m != 0u;
}

static void v75_enum_xw12_rec(uint32_t dW12, unsigned b, unsigned m, uint32_t acc,
                              uint32_t *out, size_t max_out, size_t *cnt) {
    if (!m) return;
    if (b == 32u) {
        if (*cnt < max_out) out[*cnt] = acc;
        (*cnt)++;
        return;
    }
    int db = (int)((dW12 >> b) & 1u);
    unsigned m0 = v75_carry_pow_step(db, m, 0);
    if (m0) v75_enum_xw12_rec(dW12, b + 1u, m0, acc, out, max_out, cnt);
    unsigned m1 = v75_carry_pow_step(db, m, 1);
    if (m1) v75_enum_xw12_rec(dW12, b + 1u, m1, acc | (1u << b), out, max_out, cnt);
}

static int v75_f12_maj11_check(uint32_t el11, uint32_t er11, uint32_t dE9, uint32_t dE10,
                               uint32_t rhs12, uint32_t a11, uint32_t a10l, uint32_t a10r,
                               uint32_t a9l, uint32_t a9r, uint32_t rhsMaj,
                               uint32_t dW12, uint32_t xW12) {
    uint32_t cur = 1u << ((1u << 4) | (1u << 3));
    for (unsigned b = 0; b < 32u && cur; b++) {
        int e11lb = (int)((el11 >> b) & 1u), e11rb = (int)((er11 >> b) & 1u);
        int de9b = (int)((dE9 >> b) & 1u), de10b = (int)((dE10 >> b) & 1u);
        int r12b = (int)((rhs12 >> b) & 1u);
        int a11b = (int)((a11 >> b) & 1u);
        int a10lb = (int)((a10l >> b) & 1u), a10rb = (int)((a10r >> b) & 1u);
        int a9lb = (int)((a9l >> b) & 1u), a9rb = (int)((a9r >> b) & 1u);
        int rmajb = (int)((rhsMaj >> b) & 1u);
        int dw12b = (int)((dW12 >> b) & 1u), xb = (int)((xW12 >> b) & 1u);
        int dmaj11 = (a11b ? (a10rb | a9rb) : (a10rb & a9rb)) -
                     (a11b ? (a10lb | a9lb) : (a10lb & a9lb));
        uint32_t nxt = 0u, m = cur;
        while (m) {
            int st = __builtin_ctz(m); m &= m - 1u;
            int cf12 = ((st >> 4) & 1) - 1;
            int cmaj = ((st >> 3) & 1) - 1;
            int smaj = dmaj11 - rmajb + cmaj;
            if (smaj & 1) continue;
            int ncmaj = v75_fdiv2(smaj);
            if (ncmaj != -1 && ncmaj != 0) continue;
            int ce9 = (st >> 2) & 1, ce10 = (st >> 1) & 1, cw12 = st & 1;
            int wmask = 0;
            for (int w12lb = 0; w12lb < 2; w12lb++) {
                int sw = w12lb + dw12b + cw12;
                int w12rb = sw & 1;
                if ((w12lb ^ w12rb) == xb) wmask |= 1 << (sw >> 1);
            }
            if (!wmask) continue;
            for (int e9l = 0; e9l < 2; e9l++) {
                int se9 = e9l + de9b + ce9;
                int e9r = se9 & 1, nce9 = se9 >> 1;
                for (int e10l = 0; e10l < 2; e10l++) {
                    int se10 = e10l + de10b + ce10;
                    int e10r = se10 & 1, nce10 = se10 >> 1;
                    int s12 = (e11rb ? e10r : e9r) - (e11lb ? e10l : e9l) - r12b + cf12;
                    if (s12 & 1) continue;
                    int ncf12 = v75_fdiv2(s12);
                    if (ncf12 != -1 && ncf12 != 0) continue;
                    unsigned base = (unsigned)(((ncf12 + 1) << 4) | ((ncmaj + 1) << 3) | (nce9 << 2) | (nce10 << 1));
                    if (wmask & 1) nxt |= 1u << base;
                    if (wmask & 2) nxt |= 1u << (base | 1u);
                }
            }
        }
        cur = nxt;
    }
    return cur != 0u;
}

static inline uint32_t v75_mitm4_step(uint32_t cur, int b, int nl, int nr, int db, int rb,
                                      int e9lb, int e9rb, int t6, int t20, int t25) {
    uint32_t nxt = 0u, m = cur;
    while (m) {
        int st = __builtin_ctz(m); m &= m - 1u;
        int bw = (st >> 4) & 1, c10 = ((st >> 3) & 1) - 1, pm = st & 7;
        for (int e8b = 0; e8b < 2; e8b++) {
            int npm = pm;
            if (b == 17)      { if (((npm >> 1) & 1) != (e8b ^ t6))  continue; npm &= ~2; }
            else if (b == 18) { if ((npm & 1)        != (e8b ^ t25)) continue; npm &= ~1; }
            else if (b == 26) { if (((npm >> 2) & 1) != (e8b ^ t20)) continue; npm &= ~4; }
            int v = (nr & e8b) - (nl & e8b) - bw;
            if ((v & 1) != db) continue;
            int nbw = (v < 0) ? 1 : 0;
            if (b == 4) npm |= e8b;
            else if (b == 12) npm |= (e8b << 1);
            else if (b == 13) npm |= (e8b << 2);
            for (int e7b = 0; e7b < 2; e7b++) {
                int s = ((e9rb ? e8b : e7b) - (e9lb ? e8b : e7b)) - rb + c10;
                if ((s & 1) == 0) {
                    int nc = v75_fdiv2(s);
                    if (nc == -1 || nc == 0) nxt |= 1u << ((nbw << 4) | ((nc + 1) << 3) | npm);
                }
            }
        }
    }
    return nxt;
}

static int v75_cmp_u32(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

static inline uint32_t v75_rng32(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *st = x;
    return (uint32_t)((x * 2685821657736338717ULL) >> 32);
}

/* Comprehensive standalone 0-FN self-test for ALL 5 Voltron multipliers! */
static int v75_selftest_voltron(void) {
    int any_fail = 0;
    uint64_t rng = 0x20261221cafebabeULL;

    /* 1. Multiplier 1: ok26 dW11 512-bit LUT + random valid eq26 witness check */
    int ok26_fn = 0, ok26_bad_idx = 0;
    static const unsigned TAPS11[9] = {3u, 5u, 7u, 9u, 11u, 14u, 18u, 26u, 28u};
    for (int idx = 0; idx < 512; idx++) {
        uint32_t ds1 = 0u;
        for (int j = 0; j < 9; j++) ds1 += ((idx >> j) & 1) ? (uint32_t)(0u - (1u << TAPS11[j])) : (1u << TAPS11[j]);
        uint32_t dw11 = 0u - ds1;
        if (v75_ok26_dw11_idx(dw11) != idx) ok26_bad_idx++;
        if (!v75_ok26_dw11_check(dw11)) ok26_fn++;
    }
    printf("SELFTEST_M1_OK26 lut_entries=512 bad_idx=%d fn=%d\n", ok26_bad_idx, ok26_fn);
    if (ok26_bad_idx || ok26_fn) any_fail = 1;

    /* 2 & 3. Multiplier 2 (F3_r13) + Multiplier 3 (F2_ac+M9 & F2_ac+M9_u2) on 100k valid R7..R12 tuples */
    int f3_fn = 0, f2m9_fn = 0, f2u2_fn = 0, f1_fn = 0, f1_cnt = 0;
    for (int i = 0; i < 100000; i++) {
        uint32_t e12l = v75_rng32(&rng), e12r = v75_rng32(&rng);
        uint32_t e11l = v75_rng32(&rng), e11r = v75_rng32(&rng);
        uint32_t e8l = v75_rng32(&rng), e8r = e8l ^ H32;
        uint32_t e7 = v75_rng32(&rng);
        uint32_t e9l = v75_rng32(&rng);
        uint32_t dE9 = (i & 3) ? ((v75_rng32(&rng) & ~0x3fu) + (S1(e8r) - S1(e8l))) : v75_rng32(&rng);
        uint32_t e9r = e9l + dE9;
        uint32_t dE10 = (S1(e9r) - S1(e9l)) + (ch32(e9r, e8r, e7) - ch32(e9l, e8l, e7)) + H32;
        uint32_t e10l = v75_rng32(&rng), e10r = e10l + dE10;
        uint32_t dw11 = v75_rng32(&rng);
        uint32_t dE11 = (S1(e10r) - S1(e10l)) + (ch32(e10r, e9r, e8r) - ch32(e10l, e9l, e8l)) + dw11;
        uint32_t e11_l2 = v75_rng32(&rng), e11_r2 = e11_l2 + dE11;
        uint32_t rhs11 = dE11 - (S1(e10r) - S1(e10l)) - dw11;
        uint32_t rhs12 = ch32(e11_r2, e10r, e9r) - ch32(e11_l2, e10l, e9l);
        uint32_t rhs13_0 = (ch32(e12r, e11r, e10r) - ch32(e12l, e11l, e10l)) - (dE9 & H32);
        uint32_t rhs12_f3 = ch32(e11r, e10r, e9r) - ch32(e11l, e10l, e9l);
        uint32_t s1_8 = S1(e8l);
        int s1_req = (int)(((s1_8 >> 6) & 1u) | (((s1_8 >> 20) & 1u) << 1) | (((s1_8 >> 25) & 1u) << 2));
        if (!v75_f3_r13_check(e11l, e11r, e12l, e12r, rhs13_0, rhs12_f3, dE9 & 0x7fffffffu, dE10)) f3_fn++;
        if (!v75_f2_ac_m9_check(e11_l2, e11_r2, e10l, e10r, rhs12, rhs11, dE9, dE10, s1_req)) f2m9_fn++;
        if (!v75_f2_ac_m9_u2_check(e11_l2, e11_r2, e10l, e10r, rhs12, rhs11, dE9, dE10, s1_req)) f2u2_fn++;
        if ((dE9 & 0x7fu) == 0x40u) {
            f1_cnt++;
            uint32_t x9 = e9l ^ e9r;
            if ((dE10 & 1u) != (1u ^ ((x9 >> 11) & 1u) ^ ((x9 >> 25) & 1u))) f1_fn++;
        }
    }
    printf("SELFTEST_M2_M3 trials=100000 f3_fn=%d f2acm9_fn=%d f2u2_fn=%d f1_fn=%d/%d\n",
           f3_fn, f2m9_fn, f2u2_fn, f1_fn, f1_cnt);
    if (f3_fn || f2m9_fn || f2u2_fn || f1_fn) any_fail = 1;

    /* 4. Multiplier 4: gap-jump b=18 -> 25..31 across 100,000 random valid dfs_el9 tuples incl. edge c9! */
    int gj_fn = 0;
    for (int i = 0; i < 100000; i++) {
        uint32_t el11 = v75_rng32(&rng), er11 = v75_rng32(&rng);
        uint32_t el10 = v75_rng32(&rng), er10 = v75_rng32(&rng);
        uint32_t e8l = v75_rng32(&rng), e8r = e8l ^ H32;
        uint32_t e7 = v75_rng32(&rng);
        uint32_t e9l = v75_rng32(&rng);
        uint32_t dE9;
        int mode = i & 15;
        if (mode == 0) dE9 = 0u;
        else if (mode == 1) dE9 = H32;
        else if (mode == 2) dE9 = 1u;
        else if (mode == 3) dE9 = (v75_rng32(&rng) & ~0x3fu) | 0x40u;
        else if (mode == 4) dE9 = (v75_rng32(&rng) & ~0x7fu) | 0x80u;
        else if (mode == 5) dE9 = (v75_rng32(&rng) & ~0x3fffu) | 0x4000u;
        else if (mode == 6) dE9 = 0xffffffc0u;
        else if (mode == 7) dE9 = 1u << (unsigned)(v75_rng32(&rng) & 31u);
        else dE9 = v75_rng32(&rng);
        uint32_t e9r = e9l + dE9;
        uint32_t rhs12 = ch32(er11, er10, e9r) - ch32(el11, el10, e9l);
        uint32_t dE10 = (S1(e9r) - S1(e9l)) + (ch32(e9r, e8r, e7) - ch32(e9l, e8l, e7)) + H32;
        uint8_t r12_reach[33];
        v75_build_r12_reach(r12_reach, el11, er11, el10, er10, rhs12, dE9);
        int ce9 = 0, cr12 = 0;
        for (int b = 0; b < 18; b++) {
            int e9lb = (int)((e9l >> b) & 1u);
            int se = e9lb + (int)((dE9 >> b) & 1u) + ce9;
            int e9rb = se & 1; ce9 = se >> 1;
            int s12 = (((er11 >> b) & 1u) ? (int)((er10 >> b) & 1u) : e9rb)
                    - (((el11 >> b) & 1u) ? (int)((el10 >> b) & 1u) : e9lb)
                    - (int)((rhs12 >> b) & 1u) + cr12;
            cr12 = s12 >> 1;
        }
        uint32_t e9l_acc = e9l & 0x3ffffu, e9r_acc = e9r & 0x3ffffu;
        if (!v75_gapjump_b18_ok(r12_reach, el11, er11, el10, er10, rhs12, dE9, dE10,
                                e9l_acc, e9r_acc, ce9, cr12, 0u)) {
            gj_fn++;
        }
        /* Verify Wave-80 fail-open guard: unclosed d12_residual != 0 must never prune. */
        if (i == 0 && !v75_gapjump_b18_ok(r12_reach, el11, er11, el10, er10, rhs12, dE9, dE10,
                                          e9l_acc, e9r_acc, ce9, cr12, 1u)) {
            gj_fn++;
        }
    }
    printf("SELFTEST_M4_GAPJUMP trials=100000 fn=%d\n", gj_fn);
    if (gj_fn) any_fail = 1;

    /* 5. Multiplier 5: zero-dup xW12 counts + 32-state f12 ∩ maj11 + 4-state (bw, c10) MITM T=0 */
    static const int EXPECTED[8] = {250, 223, 167, 185, 185, 167, 223, 250};
    uint32_t buf[512];
    int idx = 0, xw_bad = 0;
    for (int s12 = -1; s12 <= 1; s12 += 2) {
        for (int s14 = -1; s14 <= 1; s14 += 2) {
            for (int s21 = -1; s21 <= 1; s21 += 2) {
                uint32_t d = (uint32_t)(s12 * (1 << 12) + s14 * (1 << 14) + s21 * (1 << 21));
                size_t cnt = 0;
                v75_enum_xw12_rec(d, 0u, 1u, 0u, buf, 512, &cnt);
                int dups = 0;
                if (cnt <= 512) {
                    qsort(buf, cnt, sizeof(uint32_t), v75_cmp_u32);
                    for (size_t i = 1; i < cnt; i++) if (buf[i] == buf[i - 1]) dups++;
                }
                if ((int)cnt != EXPECTED[idx] || dups != 0) xw_bad++;
                idx++;
            }
        }
    }
    int fn_32 = 0, fn_mitm4 = 0;
    for (int i = 0; i < 10000; i++) {
        uint32_t el11 = v75_rng32(&rng), er11 = v75_rng32(&rng);
        uint32_t e10l = v75_rng32(&rng), e10r = v75_rng32(&rng);
        uint32_t e9l = v75_rng32(&rng), e9r = v75_rng32(&rng);
        uint32_t a11 = v75_rng32(&rng), a10l = v75_rng32(&rng), a10r = v75_rng32(&rng);
        uint32_t a9l = v75_rng32(&rng), a9r = v75_rng32(&rng);
        uint32_t w12l = v75_rng32(&rng), dW12 = 0xffdfb000u, xW12 = w12l ^ (w12l + dW12);
        uint32_t r12 = ch32(er11, e10r, e9r) - ch32(el11, e10l, e9l);
        uint32_t rmaj = maj32(a11, a10r, a9r) - maj32(a11, a10l, a9l);
        if (!v75_f12_maj11_check(el11, er11, e9r - e9l, e10r - e10l, r12,
                                 a11, a10l, a10r, a9l, a9r, rmaj, dW12, xW12)) fn_32++;
        /* MITM4 T=0 exact check: valid (e10, e9, e8, e7) with dW18 == 0! */
        uint32_t e8l = v75_rng32(&rng), e8r = e8l ^ H32, e7 = v75_rng32(&rng);
        uint32_t rhs11 = ch32(e10r, e9r, e8r) - ch32(e10l, e9l, e8l);
        uint32_t rhs10 = ch32(e9r, e8r, e7) - ch32(e9l, e8l, e7);
        uint32_t nL = ~e10l, nR = ~e10r;
        uint32_t D_tgt = rhs11 - ((e10r & e9r) - (e10l & e9l));
        uint32_t s1_8 = S1(e8l);
        int u = (int)(e8l >> 31);
        int r6 = (int)((s1_8 >> 6) & 1u), r20 = (int)((s1_8 >> 20) & 1u), r25 = (int)((s1_8 >> 25) & 1u);
        int t6 = r6 ^ u, t20 = r20 ^ u, t25 = r25 ^ u;
        uint32_t m = 1u << 8;
        for (int b = 0; b < 31 && m; b++) {
            m = v75_mitm4_step(m, b, (int)((nL >> b) & 1u), (int)((nR >> b) & 1u),
                               (int)((D_tgt >> b) & 1u), (int)((rhs10 >> b) & 1u),
                               (int)((e9l >> b) & 1u), (int)((e9r >> b) & 1u), t6, t20, t25);
        }
        int ok31 = 0;
        while (m && !ok31) {
            int st = __builtin_ctz(m); m &= m - 1u;
            int bw = (st >> 4) & 1, c10 = ((st >> 3) & 1) - 1;
            int v = (int)((nR >> 31) & (uint32_t)(u ^ 1)) - (int)((nL >> 31) & (uint32_t)u) - bw;
            if ((v & 1) != (int)((D_tgt >> 31) & 1u)) continue;
            for (int e7b = 0; e7b < 2; e7b++) {
                int s = ((((e9r >> 31) & 1u) ? (u ^ 1) : e7b) - (((e9l >> 31) & 1u) ? u : e7b))
                        - (int)((rhs10 >> 31) & 1u) + c10;
                if ((s & 1) == 0) {
                    int nc = v75_fdiv2(s);
                    if (nc == -1 || nc == 0) { ok31 = 1; break; }
                }
            }
        }
        if (!ok31) fn_mitm4++;
    }
    printf("SELFTEST_M5_MITM4_D12 xw12_bad=%d f12_maj11_fn=%d mitm4_t0_fn=%d\n",
           xw_bad, fn_32, fn_mitm4);
    if (xw_bad || fn_32 || fn_mitm4) any_fail = 1;

    /* 6. Wave-81: trueActiveMask (all 32 bits, no bit-31 exception) + zeffScreen + zeroRunScreen (1.2M!) */
    int w81_ze_fn = 0, w81_zr_fn = 0, w81_am_fn = 0, w81_adv_ze = 0, w81_adv_zr = 0;
    for (int i = 0; i < 1000000; i++) {
        uint32_t el10 = v75_rng32(&rng), er10 = v75_rng32(&rng);
        uint32_t el9 = v75_rng32(&rng), er9 = v75_rng32(&rng);
        uint32_t e8l = v75_rng32(&rng);
        uint32_t de9 = er9 - el9;
        int c9 = de9 ? __builtin_ctz(de9) : 32;
        uint32_t rhs11 = ch32(er10, er9, e8l ^ H32) - ch32(el10, el9, e8l);
        uint32_t rb = rhs11 - ((er10 & er9) - (el10 & el9));
        uint32_t T = v75_rng32(&rng);
        if (!v75_zeff_screen_inline(el10, er10, c9, rhs11)) w81_ze_fn++;
        if (!v75_zeff_screen_inline(el10, er10, c9, (rhs11 + T) - T)) w81_ze_fn++;
        if (!v75_zero_run_screen_inline(el10 ^ er10, rb + T, T)) w81_zr_fn++;
        uint32_t m = v75_true_active_mask_inline(el10, er10);
        uint32_t e8b = e8l & m;
        uint32_t tA = ((~er10) & (e8l ^ H32)) - ((~el10) & e8l);
        uint32_t tB = ((~er10) & (e8b ^ H32)) - ((~el10) & e8b);
        if (tA != tB) w81_am_fn++;
    }
    static const int CS_ADV[7] = {0, 1, 6, 13, 14, 31, 32};
    for (int i = 0; i < 200000; i++) {
        int c9_t = CS_ADV[i % 7];
        uint32_t el10 = v75_rng32(&rng), er10 = v75_rng32(&rng);
        if (i % 6 == 0) { el10 = 0u; er10 = 0u; }
        else if (i % 6 == 1) { el10 = 0xffffffffu; er10 = 0xffffffffu; }
        else if (i % 6 == 2) { el10 &= 0x0000ffffu; er10 = el10; }
        else if (i % 6 == 3) { el10 = H32; er10 = H32; }
        else if (i % 6 == 4) { el10 = 0xffffffffu; er10 = 0u; }
        uint32_t el9 = v75_rng32(&rng);
        uint32_t de9 = (c9_t == 32) ? 0u : ((v75_rng32(&rng) | 1u) << c9_t);
        uint32_t er9 = el9 + de9;
        uint32_t e8l = v75_rng32(&rng);
        uint32_t rhs11 = ch32(er10, er9, e8l ^ H32) - ch32(el10, el9, e8l);
        uint32_t rb = rhs11 - ((er10 & er9) - (el10 & el9));
        if (!v75_zeff_screen_inline(el10, er10, de9 ? __builtin_ctz(de9) : 32, rhs11)) w81_adv_ze++;
        if (!v75_zero_run_screen_inline(el10 ^ er10, rb, 0u)) w81_adv_zr++;
    }
    /* Explicit bit-31 (0,0) check proving trueActiveMask = el10 ^ er10 with NO bit-31 exception! */
    uint32_t t31_0 = ((~0u) & (0u ^ H32)) - ((~0u) & 0u);
    uint32_t t31_1 = ((~0u) & (H32 ^ H32)) - ((~0u) & H32);
    if (t31_0 != t31_1 || v75_true_active_mask_inline(0u, 0u) != 0u) w81_am_fn++;
    printf("SELFTEST_W81_ZEFF rand=1000000 adv=200000 ze_fn=%d zr_fn=%d am_fn=%d adv_ze=%d adv_zr=%d\n",
           w81_ze_fn, w81_zr_fn, w81_am_fn, w81_adv_ze, w81_adv_zr);
    if (w81_ze_fn || w81_zr_fn || w81_am_fn || w81_adv_ze || w81_adv_zr) any_fail = 1;

    /* 7. Wave-81: F3_ac+R11+b31 Stage-4 iterative AC (100k random + 50k adversarial valid R7..R13 tuples!) */
    int f3ac_rand_fn = 0, f3ac_adv_fn = 0;
    for (int t = 0; t < 150000; t++) {
        int adv = (t >= 100000);
        uint32_t a7 = v75_rng32(&rng), a8l = v75_rng32(&rng), a8r = a8l ^ H32;
        uint32_t a9l = v75_rng32(&rng), a9r = adv ? ((v75_rng32(&rng) & ~0x3fu) | (a9l & 0x3fu)) : v75_rng32(&rng);
        uint32_t e7 = v75_rng32(&rng), e8l = v75_rng32(&rng), e8r = e8l ^ H32;
        uint32_t e9l = v75_rng32(&rng);
        if (adv && (t & 1)) { e7 = 0u; e8l = 0xffffffffu; e8r = 0x7fffffffu; }
        uint32_t diff_a9_s0 = (a9r - a9l) - (S0(a8r) - S0(a8l));
        uint32_t dE9_lo = diff_a9_s0 & 0x7fffffffu;
        if (adv) dE9_lo = (dE9_lo & ~0x7fu) | 0x40u;
        uint32_t top = (diff_a9_s0 >> 31) & 1u;
        uint32_t a10l = v75_rng32(&rng);
        uint32_t K_A6 = S0(a9l) + maj32(a9l, a8l, a7) - a10l;
        uint32_t a6 = v75_rng32(&rng);
        uint32_t dE9_31 = top ^ ((a7 >> 31) & 1u) ^ ((a6 >> 31) & 1u);
        uint32_t dE9 = dE9_lo | (dE9_31 << 31);
        uint32_t e9r = e9l + dE9;
        uint32_t dE10 = (S1(e9r) - S1(e9l)) + (ch32(e9r, e8r, e7) - ch32(e9l, e8l, e7)) + H32;
        uint32_t e10l = a6 - K_A6, e10r = e10l + dE10;
        uint32_t dW11 = v75_rng32(&rng);
        uint32_t dE11 = (S1(e10r) - S1(e10l)) + (ch32(e10r, e9r, e8r) - ch32(e10l, e9l, e8l)) + dW11;
        uint32_t e11l = v75_rng32(&rng), e11r = e11l + dE11;
        uint32_t dW12 = adv ? 0xffdfb000u : v75_rng32(&rng);
        uint32_t e12l = v75_rng32(&rng);
        uint32_t dE12 = (S1(e11r) - S1(e11l)) + (ch32(e11r, e10r, e9r) - ch32(e11l, e10l, e9l)) + dW12;
        uint32_t e12r = e12l + dE12;
        uint32_t RHS_r12 = dE12 - (S1(e11r) - S1(e11l)) - dW12;
        uint32_t RHS_r11_s4 = dE11 - dW11;
        uint32_t RHS_r13 = (ch32(e12r, e11r, e10r) - ch32(e12l, e11l, e10l)) - (dE9_31 << 31);
        int a7x = (int)(((a7 >> 31) & 1u) ^ top);
        if (!v75_f3_ac_r11_b31_check_inner(e11l, e11r, e12l, e12r, RHS_r13, RHS_r12,
                                           RHS_r11_s4, dE9_lo, dE10, K_A6, a7x, 1, 1, 1)) {
            if (adv) f3ac_adv_fn++; else f3ac_rand_fn++;
        }
    }
    printf("SELFTEST_W81_F3AC_R11_B31 rand_100k_fn=%d adv_50k_fn=%d\n", f3ac_rand_fn, f3ac_adv_fn);
    if (f3ac_rand_fn || f3ac_adv_fn) any_fail = 1;

    printf("SELFTEST_VOLTRON %s\n", any_fail ? "FAIL" : "PASS");
    return any_fail ? 1 : 0;
}


static void v75_mitm4_dfs(CloserCtx *C, const uint32_t live[32],
                          uint32_t nL, uint32_t nR, uint32_t D_tgt,
                          int u, int t6, int t20, int t25, uint32_t ds1_w16,
                          int b, uint32_t mask, uint32_t e8_acc) {
    if (check_stop(C) || (C->lim_el8_per_el9 > 0 && C->cur_el8 >= C->lim_el8_per_el9)) return;
    C->s6_nodes++;
    if (b == 31) {
        uint32_t e8l = e8_acc | ((uint32_t)u << 31);
        uint32_t wl12 = C->C12L - e8l;
        uint32_t wr12 = wl12 + C->dW12;
        C->j8_e8_checked++;
        C->mitm4_e8_checked++;
        if ((s0(wr12) - s0(wl12)) != ds1_w16) return;
        uint32_t xW12 = wl12 ^ wr12;
        int is_car = (xW12 != 0x00205000u);
        if (!C->allow_carried_w12 && !g_mitm4_d12_nonzero && is_car) return;
        if (is_car) {
            if (!v75_xw12_valid(C->dW12, xW12)) return;
            uint32_t r12_chk = ch32(C->ER11, C->ER10, C->ER9) - ch32(C->EL11, C->EL10, C->EL9);
            uint32_t rmaj_chk = maj32(C->A11R, C->A10R, C->A9R) - maj32(C->A11L, C->A10L, C->A9L);
            if (!v75_f12_maj11_check(C->EL11, C->ER11, C->ER9 - C->EL9, C->ER10 - C->EL10,
                                     r12_chk, C->A11L, C->A10L, C->A10R, C->A9L, C->A9R,
                                     rmaj_chk, C->dW12, xW12)) return;
            C->mitm4_d12_nz_hits++;
        } else {
            C->mitm4_d12_z_hits++;
        }
        int seen_x = 0;
        for (int xi = 0; xi < C->mitm4_xw_cnt; xi++) {
            if (C->mitm4_xw_seen[xi] == xW12) { seen_x = 1; break; }
        }
        if (!seen_x && C->mitm4_xw_cnt < 32) {
            C->mitm4_xw_seen[C->mitm4_xw_cnt++] = xW12;
            C->mitm4_xw_uniq_total++;
        }
        C->j8_ds0_hits++;
        C->s6_bits9_hits++;
        C->s6_m9_hits++;
        if (is_car) { C->s6_b9_car++; C->s6_m9_car++; }
        else        { C->s6_b9_cf++;  C->s6_m9_cf++;  }
        C->s6_leaves++;
        C->cur_el8++;
        verify_and_emit_core(C, e8l);
        return;
    }
    int nl = (int)((nL >> b) & 1u), nr = (int)((nR >> b) & 1u);
    int db = (int)((D_tgt >> b) & 1u), rb = (int)((C->RHS_r10 >> b) & 1u);
    int e9lb = (int)((C->EL9 >> b) & 1u), e9rb = (int)((C->ER9 >> b) & 1u);
    uint32_t lv = live[b + 1];
    for (int e8b = 0; e8b < 2; e8b++) {
        uint32_t nm = 0u, m = mask;
        while (m) {
            int st = __builtin_ctz(m); m &= m - 1u;
            int bw = (st >> 4) & 1, c10 = ((st >> 3) & 1) - 1, pm = st & 7;
            int npm = pm;
            if (b == 17)      { if (((npm >> 1) & 1) != (e8b ^ t6))  continue; npm &= ~2; }
            else if (b == 18) { if ((npm & 1)        != (e8b ^ t25)) continue; npm &= ~1; }
            else if (b == 26) { if (((npm >> 2) & 1) != (e8b ^ t20)) continue; npm &= ~4; }
            int v = (nr & e8b) - (nl & e8b) - bw;
            if ((v & 1) != db) continue;
            int nbw = (v < 0) ? 1 : 0;
            if (b == 4) npm |= e8b;
            else if (b == 12) npm |= (e8b << 1);
            else if (b == 13) npm |= (e8b << 2);
            for (int e7b = 0; e7b < 2; e7b++) {
                int s = ((e9rb ? e8b : e7b) - (e9lb ? e8b : e7b)) - rb + c10;
                if ((s & 1) == 0) {
                    int nc = v75_fdiv2(s);
                    if (nc == -1 || nc == 0) nm |= 1u << ((nbw << 4) | ((nc + 1) << 3) | npm);
                }
            }
        }
        nm &= lv;
        if (nm) {
            v75_mitm4_dfs(C, live, nL, nR, D_tgt, u, t6, t20, t25, ds1_w16,
                          b + 1, nm, e8_acc | ((uint32_t)e8b << b));
            if (check_stop(C) || (C->lim_el8_per_el9 > 0 && C->cur_el8 >= C->lim_el8_per_el9)) return;
        }
    }
}

static void run_stage6_mitm4(CloserCtx *C, uint32_t el9, uint32_t er9) {
    uint64_t t0 = now_ns();
    C->j8_calls++;
    C->mitm4_calls++;
    if (C->dW12 < H32) C->j8_pos21_s6++; else C->j8_neg21_s6++;
    if (w64_w17_xor4(C->W17L)) C->w64_xor4_s6++; else C->w64_nxor4_s6++;
    double p_e7 = j8_markov2_p_e7(el9, er9, C->RHS_r10);
    C->j8_sum_p_e7 += p_e7;
    C->j8_sum_eq_d27z += (double)(1u << 29) * p_e7 * 0.000314;

    uint32_t nL = ~C->EL10, nR = ~C->ER10;
    uint32_t R_base = C->RHS_r11 - ((C->ER10 & er9) - (C->EL10 & el9));
    uint32_t D_tgt = R_base; /* T = 0 (mod_naf == 0, dW18 == 0)! */

    uint32_t fwd_lo[18];
    uint32_t cur = 1u << 8; /* bw=0, c10=0, pm=0 */
    fwd_lo[0] = cur;
    for (int b = 0; b < 17; b++) {
        cur = v75_mitm4_step(cur, b,
            (int)((nL >> b) & 1u), (int)((nR >> b) & 1u),
            (int)((D_tgt >> b) & 1u), (int)((C->RHS_r10 >> b) & 1u),
            (int)((el9 >> b) & 1u), (int)((er9 >> b) & 1u), 0, 0, 0);
        if (!cur) { C->s6_reach_fail++; C->mitm4_ns += (now_ns() - t0); return; }
        fwd_lo[b + 1] = cur;
    }

    int r6 = C->s1_e8_req & 1, r20 = (C->s1_e8_req >> 1) & 1, r25 = (C->s1_e8_req >> 2) & 1;
    uint32_t fwd_u[2][32];
    uint32_t lv31[2] = {0u, 0u};
    int u_mask = 0;
    for (int u = 0; u < 2; u++) {
        int t6 = r6 ^ u, t20 = r20 ^ u, t25 = r25 ^ u;
        uint32_t cu = cur;
        fwd_u[u][17] = cu;
        for (int b = 17; b < 31 && cu; b++) {
            cu = v75_mitm4_step(cu, b,
                (int)((nL >> b) & 1u), (int)((nR >> b) & 1u),
                (int)((D_tgt >> b) & 1u), (int)((C->RHS_r10 >> b) & 1u),
                (int)((el9 >> b) & 1u), (int)((er9 >> b) & 1u), t6, t20, t25);
            fwd_u[u][b + 1] = cu;
        }
        if (!cu) continue;
        int nl = (int)((nL >> 31) & 1u), nr = (int)((nR >> 31) & 1u);
        int db = (int)((D_tgt >> 31) & 1u), rb = (int)((C->RHS_r10 >> 31) & 1u);
        int e9lb = (int)((el9 >> 31) & 1u), e9rb = (int)((er9 >> 31) & 1u);
        uint32_t lv = 0u, m = cu;
        while (m) {
            int st = __builtin_ctz(m); m &= m - 1u;
            int bw = (st >> 4) & 1, c10 = ((st >> 3) & 1) - 1;
            int v = (nr & (u ^ 1)) - (nl & u) - bw;
            if ((v & 1) != db) continue;
            for (int e7b = 0; e7b < 2; e7b++) {
                int s = ((e9rb ? (u ^ 1) : e7b) - (e9lb ? u : e7b)) - rb + c10;
                if ((s & 1) == 0) {
                    int nc = v75_fdiv2(s);
                    if (nc == -1 || nc == 0) { lv |= 1u << st; break; }
                }
            }
        }
        if (lv) { lv31[u] = lv; u_mask |= (1 << u); }
    }
    if (!u_mask) { C->s6_reach_fail++; C->mitm4_ns += (now_ns() - t0); return; }

    if (C->cur_dp12_parent == 0) {
        C->s6_dp12_parents++;
        if (dp12_parent_seen_or_insert(C)) {
            C->cur_dp12_parent = C->lim_dp12_per_parent;
            C->mitm4_ns += (now_ns() - t0);
            return;
        }
    }
    C->cur_dp12_parent++;
    C->s6_dp12_pass++;
    C->j8_pass++;
    C->mitm4_pass++;
    C->mitm4_xw_cnt = 0;

    if (g_s6_fp && g_s6_cnt < 16384) {
        g_s6_cnt++;
        fprintf(g_s6_fp,
            "{\"k\":\"S6\",\"tag\":\"%s\",\"j8\":1,\"mitm4\":1,"
            "\"AL14\":%u,\"AR14\":%u,\"AL15\":%u,\"AR15\":%u,\"AL16\":%u,\"AR16\":%u,\"A17\":%u,"
            "\"EL15\":%u,\"ER15\":%u,\"EL16\":%u,\"ER16\":%u,\"EL17\":%u,\"ER17\":%u,\"W17L\":%u,\"W16L\":%u,"
            "\"E12L\":%u,\"E12R\":%u,\"A8L\":%u,\"EL11\":%u,\"ER11\":%u,\"EL10\":%u,\"ER10\":%u,\"EL9\":%u,\"ER9\":%u,"
            "\"dW12\":%u,\"dW16\":%u,\"dW11\":%u,\"RHS_r11\":%u,\"RHS_r10\":%u,\"s1_req\":%d}\n",
            C->tag ? C->tag : "cap",
            C->AL14, C->AR14, C->AL15, C->AR15, C->AL16, C->AR16, C->A17,
            C->EL15, C->ER15, C->EL16, C->ER16, C->EL17, C->ER17, C->W17L, C->W16L,
            C->E12L, C->E12R, C->A8L, C->EL11, C->ER11, C->EL10, C->ER10, el9, er9,
            C->dW12, C->dW16, C->dW11, C->RHS_r11, C->RHS_r10, C->s1_e8_req);
        fflush(g_s6_fp);
    }

    uint32_t ds1_w16 = 0u - C->dW11;
    C->cur_el8 = 0;
    for (int u = 0; u < 2; u++) {
        if (!((u_mask >> u) & 1)) continue;
        int t6 = r6 ^ u, t20 = r20 ^ u, t25 = r25 ^ u;
        uint32_t live[32];
        for (int b = 0; b < 17; b++) fwd_u[u][b] = fwd_lo[b];
        live[31] = lv31[u];
        for (int b = 30; b >= 0; b--) {
            int bnl = (int)((nL >> b) & 1u), bnr = (int)((nR >> b) & 1u);
            int bdb = (int)((D_tgt >> b) & 1u), brb = (int)((C->RHS_r10 >> b) & 1u);
            int be9l = (int)((el9 >> b) & 1u), be9r = (int)((er9 >> b) & 1u);
            uint32_t nlv = live[b + 1], blv = 0u, bm = fwd_u[u][b];
            while (bm) {
                int st = __builtin_ctz(bm); bm &= bm - 1u;
                if (v75_mitm4_step(1u << st, b, bnl, bnr, bdb, brb, be9l, be9r, t6, t20, t25) & nlv)
                    blv |= 1u << st;
            }
            live[b] = blv;
        }
        if (live[0] & (1u << 8)) {
            v75_mitm4_dfs(C, live, nL, nR, D_tgt, u, t6, t20, t25, ds1_w16, 0, 1u << 8, 0u);
        }
    }
    C->mitm4_ns += (now_ns() - t0);
}

static void run_stage6_jointe8(CloserCtx *C, uint32_t el9, uint32_t er9) {
    C->j8_calls++;
    if (C->dW12 < H32) C->j8_pos21_s6++; else C->j8_neg21_s6++;
    if (w64_w17_xor4(C->W17L)) C->w64_xor4_s6++; else C->w64_nxor4_s6++;
    double p_e7 = j8_markov2_p_e7(el9, er9, C->RHS_r10);
    C->j8_sum_p_e7 += p_e7;
    C->j8_sum_eq_d27z += (double)(1u << 29) * p_e7 * 0.000314;

    uint32_t fwd_lo[18], fwd_u[2][33];
    uint32_t cur = 1u;
    fwd_lo[0] = cur;
    for (int b = 0; b < 17; b++) {
        cur = j8_step_lo(cur, b,
            (int)((C->EL10 >> b) & 1u), (int)((C->ER10 >> b) & 1u),
            (int)((el9 >> b) & 1u),     (int)((er9 >> b) & 1u),
            (int)((C->RHS_r11 >> b) & 1u), (int)((C->RHS_r10 >> b) & 1u));
        if (!cur) { C->s6_reach_fail++; return; }
        fwd_lo[b + 1] = cur;
    }
    int r6 = C->s1_e8_req & 1, r20 = (C->s1_e8_req >> 1) & 1, r25 = (C->s1_e8_req >> 2) & 1;
    int u_mask = 0;
    for (int u = 0; u < 2; u++) {
        int t6 = r6 ^ u, t20 = r20 ^ u, t25 = r25 ^ u;
        uint32_t cu = cur;
        fwd_u[u][17] = cu;
        for (int b = 17; b < 31 && cu; b++) {
            cu = j8_step_hi(cu, b,
                (int)((C->EL10 >> b) & 1u), (int)((C->ER10 >> b) & 1u),
                (int)((el9 >> b) & 1u),     (int)((er9 >> b) & 1u),
                (int)((C->RHS_r11 >> b) & 1u), (int)((C->RHS_r10 >> b) & 1u),
                t6, t20, t25);
            fwd_u[u][b + 1] = cu;
        }
        if (cu) {
            int a10l = (int)((C->EL10 >> 31) & 1u), a10r = (int)((C->ER10 >> 31) & 1u);
            int a9l  = (int)((el9 >> 31) & 1u),     a9r  = (int)((er9 >> 31) & 1u);
            int r11b = (int)((C->RHS_r11 >> 31) & 1u), r10b = (int)((C->RHS_r10 >> 31) & 1u);
            uint32_t fin = 0u, m = cu;
            while (m) {
                int st = __builtin_ctz(m); m &= m - 1u;
                int br18 = (st >> 4) & 1, b10 = (st >> 3) & 1;
                int d11 = (a10r ? a9r : (u ^ 1)) - (a10l ? a9l : u) - br18;
                if ((d11 & 1) != r11b) continue;
                if (a9l == 0 && a9r == 0 && b10 != r10b) continue;
                if (a9l == 1 && a9r == 1 && b10 == r10b) continue;
                fin |= 1u << st;
            }
            fwd_u[u][32] = fin;
            if (fin) u_mask |= (1 << u);
        }
    }
    if (!u_mask) { C->s6_reach_fail++; return; }

    /* Exact 6-word dp12_parent dedup (zero 64-bit hash collision risk, no pin_w16_only / el9+wl12 inflation) */
    if (C->cur_dp12_parent == 0) {
        C->s6_dp12_parents++;
        if (dp12_parent_seen_or_insert(C)) { C->cur_dp12_parent = C->lim_dp12_per_parent; return; }
    }
    C->cur_dp12_parent++;
    C->s6_dp12_pass++;
    C->j8_pass++;
    if (g_s6_fp && g_s6_cnt < 16384) {
        g_s6_cnt++;
        fprintf(g_s6_fp,
            "{\"k\":\"S6\",\"tag\":\"%s\",\"j8\":1,\"mitm4\":0,"
            "\"AL14\":%u,\"AR14\":%u,\"AL15\":%u,\"AR15\":%u,\"AL16\":%u,\"AR16\":%u,\"A17\":%u,"
            "\"EL15\":%u,\"ER15\":%u,\"EL16\":%u,\"ER16\":%u,\"EL17\":%u,\"ER17\":%u,\"W17L\":%u,\"W16L\":%u,"
            "\"E12L\":%u,\"E12R\":%u,\"A8L\":%u,\"EL11\":%u,\"ER11\":%u,\"EL10\":%u,\"ER10\":%u,\"EL9\":%u,\"ER9\":%u,"
            "\"dW12\":%u,\"dW16\":%u,\"dW11\":%u,\"RHS_r11\":%u,\"RHS_r10\":%u,\"s1_req\":%d}\n",
            C->tag ? C->tag : "cap",
            C->AL14, C->AR14, C->AL15, C->AR15, C->AL16, C->AR16, C->A17,
            C->EL15, C->ER15, C->EL16, C->ER16, C->EL17, C->ER17, C->W17L, C->W16L,
            C->E12L, C->E12R, C->A8L, C->EL11, C->ER11, C->EL10, C->ER10, el9, er9,
            C->dW12, C->dW16, C->dW11, C->RHS_r11, C->RHS_r10, C->s1_e8_req);
        fflush(g_s6_fp);
    }

    uint32_t ds1_w16 = 0u - C->dW11;
    C->cur_el8 = 0;
    for (int u = 0; u < 2; u++) {
        if (!((u_mask >> u) & 1)) continue;
        int t6 = r6 ^ u, t20 = r20 ^ u, t25 = r25 ^ u;
        uint32_t live[33];
        for (int b = 0; b < 17; b++) fwd_u[u][b] = fwd_lo[b];
        live[32] = fwd_u[u][32];
        live[31] = fwd_u[u][32];
        for (int b = 30; b >= 0; b--) {
            int a10l = (int)((C->EL10 >> b) & 1u), a10r = (int)((C->ER10 >> b) & 1u);
            int a9l  = (int)((el9 >> b) & 1u),     a9r  = (int)((er9 >> b) & 1u);
            int r11b = (int)((C->RHS_r11 >> b) & 1u), r10b = (int)((C->RHS_r10 >> b) & 1u);
            uint32_t nl = live[b + 1], lv = 0u, m = fwd_u[u][b];
            while (m) {
                int st = __builtin_ctz(m); m &= m - 1u;
                int br18 = (st >> 4) & 1, b10 = (st >> 3) & 1, pm = st & 7;
                for (int e8 = 0; e8 < 2; e8++) {
                    int npm = pm;
                    if (b == 4) npm |= e8;
                    else if (b == 12) npm |= (e8 << 1);
                    else if (b == 13) npm |= (e8 << 2);
                    else if (b == 17) { if (((npm >> 1) & 1) != (e8 ^ t6))  continue; npm &= ~2; }
                    else if (b == 18) { if ((npm & 1)        != (e8 ^ t25)) continue; npm &= ~1; }
                    else if (b == 26) { if (((npm >> 2) & 1) != (e8 ^ t20)) continue; npm &= ~4; }
                    int d11 = (a10r ? a9r : e8) - (a10l ? a9l : e8) - br18;
                    if ((d11 & 1) != r11b) continue;
                    int nbr18 = (d11 < 0) ? 1 : 0;
                    int nb10 = b10;
                    if (a9l == a9r) { if (b10 != r10b) continue; }
                    else if (b10 != r10b) nb10 = 1 - (e8 ^ a9l);
                    int nst = (nbr18 << 4) | (nb10 << 3) | npm;
                    if ((nl >> nst) & 1u) { lv |= 1u << st; break; }
                }
            }
            live[b] = lv;
        }
        if (live[0] & 1u) j8_dfs_enum(C, live, u, t6, t20, t25, ds1_w16, 0, 0, 0u);
    }
}

static void run_stage6_inner(CloserCtx *C, uint32_t el9, uint32_t er9) {
    C->s6_calls++;
    C->EL9 = el9; C->ER9 = er9;
    C->RHS_r10 = C->dE10 - (S1(er9) - S1(el9)) - H32;
    /* Lamb exact 0-FN lo_ctz == 0 gate (lo6 == 0 when ctz(dE9) == 6): */
    /* For b < min(ctz(dE9), 31), xE9[b] == 0 and xE8[b] == 0 and dE7 == 0 => dCh10[b] == 0 => RHS_r10[b] == 0! */
    {
        uint32_t _dE9 = er9 - el9;
        int _c9 = _dE9 ? __builtin_ctz(_dE9) : 32;
        int _c9f = (_c9 < 31) ? _c9 : 31;
        if (_c9f > 0 && (C->RHS_r10 & ((1u << _c9f) - 1u)) != 0u) {
            C->s6_lo_ctz_kill++;
            return;
        }
        /* Non-pruning m9_constr diagnostics (NEVER skips mc >= 13 -> strictly 0% FN!): */
        uint32_t _x11 = C->EL11 ^ C->ER11, _x10 = C->EL10 ^ C->ER10, _x9 = el9 ^ er9;
        uint32_t _s12 = _x11 | (C->EL11 & _x10) | ((~C->EL11) & _x9);
        if (w61_mconstr(_dE9) <= 12) C->mc_de9_le12++; else C->mc_de9_ge13++;
        if (w61_mconstr(_x10) <= 12) C->mc_xe10_le12++; else C->mc_xe10_ge13++;
        if (w61_mconstr(_x9)  <= 12) C->mc_xe9_le12++;  else C->mc_xe9_ge13++;
        if (w61_mconstr(_s12) <= 12) C->mc_s12_le12++;  else C->mc_s12_ge13++;
    }
    C->C12L = C->E12L - C->A8L - S1(C->EL11) - ch32(C->EL11, C->EL10, el9) - K39[12];
    if (g_s6_fp && g_s6_cnt < 16384) {
        g_s6_cnt++;
        fprintf(g_s6_fp,
            "{\"k\":\"S6_RAW\",\"tag\":\"%s\",\"j8\":0,"
            "\"AL14\":%u,\"AR14\":%u,\"AL15\":%u,\"AR15\":%u,\"AL16\":%u,\"AR16\":%u,\"A17\":%u,"
            "\"EL15\":%u,\"ER15\":%u,\"EL16\":%u,\"ER16\":%u,\"EL17\":%u,\"ER17\":%u,\"W17L\":%u,\"W16L\":%u,"
            "\"E12L\":%u,\"E12R\":%u,\"A8L\":%u,\"EL11\":%u,\"ER11\":%u,\"EL10\":%u,\"ER10\":%u,\"EL9\":%u,\"ER9\":%u,"
            "\"dW12\":%u,\"dW16\":%u,\"dW11\":%u,\"RHS_r11\":%u,\"RHS_r10\":%u,\"s1_req\":%d}\n",
            C->tag ? C->tag : "cap",
            C->AL14, C->AR14, C->AL15, C->AR15, C->AL16, C->AR16, C->A17,
            C->EL15, C->ER15, C->EL16, C->ER16, C->EL17, C->ER17, C->W17L, C->W16L,
            C->E12L, C->E12R, C->A8L, C->EL11, C->ER11, C->EL10, C->ER10, el9, er9,
            C->dW12, C->dW16, C->dW11, C->RHS_r11, C->RHS_r10, C->s1_e8_req);
        fflush(g_s6_fp);
    }
    if (g_mitm4) { run_stage6_mitm4(C, el9, er9); return; }
    if (g_joint_e8) { run_stage6_jointe8(C, el9, er9); return; }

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
        if (dp12_parent_seen_or_insert(C)) {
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
    return (int)LUT_R10_BLK[((s1r - s1l - t10b + 2) << 1) | xe9b][mask4];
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
    /* Wave-80 guard (Lamb @lamb356): dfs_el9 enforces exact closed C->RHS_r12 = dE12 - dS1(E11) - dW12
     * with dW[9] == 0 (d12_residual == 0). Never invoke gapjump on an unclosed d12 != 0 / dW[9] != 0 path. */
    const uint32_t d12_residual = 0u;
    if (g_gapjump && b == 18 && d12_residual == 0u) {
        C->gapjump_checks++;
        if (!v75_gapjump_b18_ok(C->r12_reach, C->EL11, C->ER11, C->EL10, C->ER10,
                                C->RHS_r12, C->dE9, C->dE10, e9l_acc, e9r_acc, c_e9, c_r12,
                                d12_residual)) {
            C->gapjump_kills++;
            return;
        }
    }
    if (b == 32) {
        C->s5_leaves++;
        uint32_t rhs10 = C->dE10 - (S1(e9r_acc) - S1(e9l_acc)) - H32;
        {
            uint32_t _dE9 = e9r_acc - e9l_acc;
            uint32_t _c9 = r10d_ctz32(_dE9);
            uint32_t _c9f = (_c9 < 31u) ? _c9 : 31u;
            if (_c9f > 0u && (rhs10 & ((1u << _c9f) - 1u)) != 0u) {
                C->s5_lo_ctz_kill++;
                return;
            }
        }
        if (g_v77_dch10_b31) {
            C->v77_dch10_calls++;
            if (!r10_dch10_ok_exact_b31(e9l_acc, e9r_acc, rhs10)) {
                C->v77_dch10_kills++;
                return;
            }
        } else {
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
        }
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
        if (g_f2_ac && b == 25 && (C->dE9 & 0x7fu) == 0x40u) {
            C->f1_checks++;
            uint32_t _x9 = nl ^ nr;
            if ((C->dE10 & 1u) != (1u ^ ((_x9 >> 11) & 1u) ^ ((_x9 >> 25) & 1u))) {
                C->f1_kills++;
                continue;
            }
        }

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
    /* Wave-80 guard (Lamb @lamb356): dfs_el9_carw12 enforces exact closed C->RHS_r12 = dE12 - dS1(E11) - dW12
     * with dW[9] == 0 (d12_residual == 0). Never invoke gapjump on an unclosed d12 != 0 / dW[9] != 0 path. */
    const uint32_t d12_residual = 0u;
    if (g_gapjump && b == 18 && d12_residual == 0u) {
        C->gapjump_checks++;
        if (!v75_gapjump_b18_ok(C->r12_reach, C->EL11, C->ER11, C->EL10, C->ER10,
                                C->RHS_r12, C->dE9, C->dE10, e9l_acc, e9r_acc, c_e9, c_r12,
                                d12_residual)) {
            C->gapjump_kills++;
            return;
        }
    }
    if (b == 32) {
        C->s5_leaves++;
        uint32_t rhs10 = C->dE10 - (S1(e9r_acc) - S1(e9l_acc)) - H32;
        {
            uint32_t _dE9 = e9r_acc - e9l_acc;
            uint32_t _c9 = r10d_ctz32(_dE9);
            uint32_t _c9f = (_c9 < 31u) ? _c9 : 31u;
            if (_c9f > 0u && (rhs10 & ((1u << _c9f) - 1u)) != 0u) {
                C->s5_lo_ctz_kill++;
                return;
            }
        }
        if (g_v77_dch10_b31) {
            C->v77_dch10_calls++;
            if (!r10_dch10_ok_exact_b31(e9l_acc, e9r_acc, rhs10)) {
                C->v77_dch10_kills++;
                return;
            }
        } else {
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
        }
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
        if (g_f2_ac && b == 25 && (C->dE9 & 0x7fu) == 0x40u) {
            C->f1_checks++;
            uint32_t _x9 = nl ^ nr;
            if ((C->dE10 & 1u) != (1u ^ ((_x9 >> 11) & 1u) ^ ((_x9 >> 25) & 1u))) {
                C->f1_kills++;
                continue;
            }
        }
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
    if (g_s4_fp && g_s4_cnt < g_s4_max) {
        g_s4_cnt++;
        uint32_t r13_inv_mask = ~(C->E12L ^ C->E12R) & ~(el10 ^ er10);
        fprintf(g_s4_fp,
            "{\"k\":\"S4\",\"tag\":\"%s\","
            "\"AL14\":%u,\"AR14\":%u,\"AL15\":%u,\"AR15\":%u,\"AL16\":%u,\"AR16\":%u,\"A17\":%u,"
            "\"EL15\":%u,\"ER15\":%u,\"EL16\":%u,\"ER16\":%u,\"EL17\":%u,\"ER17\":%u,\"W17L\":%u,\"W16L\":%u,"
            "\"EL11\":%u,\"ER11\":%u,\"EL10\":%u,\"ER10\":%u,\"dE9\":%u,\"RHS_r12\":%u,\"RHS_r11\":%u,"
            "\"dE10\":%u,\"dE11\":%u,\"E12L\":%u,\"E12R\":%u,\"A8L\":%u,\"dW12\":%u,\"dW16\":%u,\"dW11\":%u,"
            "\"K_A6\":%u,\"a7_31_xor_top\":%d,\"s1_req\":%d,\"r13_inv_mask\":%u}\n",
            C->tag ? C->tag : "cap",
            C->AL14, C->AR14, C->AL15, C->AR15, C->AL16, C->AR16, C->A17,
            C->EL15, C->ER15, C->EL16, C->ER16, C->EL17, C->ER17, C->W17L, C->W16L,
            EL11, ER11, el10, er10, dE9_full, RHS_r12, RHS_r11,
            C->dE10, C->dE11, C->E12L, C->E12R, C->A8L, C->dW12, C->dW16, C->dW11,
            C->K_A6, C->a7_31_xor_top, C->s1_e8_req, r13_inv_mask);
    }
    if (g_s4_skip_s5) { return; }

    /* Wave-82 / H238 closer_v7p6 telemetry (hw(xE10) & ctz(xE10)==0) + 0-FN gate cascade. */
    {
        uint32_t xe10 = el10 ^ er10;
        int hw10 = (int)v76_popcount32_inline(xe10);
        int c10 = (int)v76_ctz32_inline(xe10);
        int c9 = (int)v76_ctz32_inline(dE9_full);
        C->v76_xe10_hw_hist[hw10]++;
        if (hw10 > C->v76_max_hw_e10) C->v76_max_hw_e10 = hw10;
        if (c10 == 0) C->v76_xe10_ctz0++;
        if (hw10 >= 20) C->v76_xe10_hw_ge20++;
        if (hw10 >= 22) C->v76_xe10_hw_ge22++;
        {
            uint32_t xe11 = EL11 ^ ER11;
            int hw11 = (int)v76_popcount32_inline(xe11);
            C->v77_xe11_hw_hist[hw11]++;
            if (hw11 < C->v77_min_hw_e11) C->v77_min_hw_e11 = hw11;
            if (hw11 > C->v77_max_hw_e11) C->v77_max_hw_e11 = hw11;
            if (hw11 <= 18) C->v77_xe11_hw_le18++;
            if (hw11 >= 20) C->v77_xe11_hw_ge20++;
        }

        /* (a) Exact O(1) bit-0 parity gate (kills 84.04% of dead sub75_dp4_seeds). */
        if (g_v76_b0_parity) {
            C->v76_b0_calls++;
            if (!v76_b0_parity_ok_inline(el10, er10, dE9_full, RHS_r11)) {
                C->v76_b0_kills++;
                return;
            }
        }
        /* (b) Exact ctz(xE10) low-prefix freeze + zeffScreen (kills 100% of dead sub75_dp4_seeds/d706). */
        if (g_v76_ctz_prefix) {
            C->v76_ctz_calls++;
            if (!v76_ctz_prefix_ok_inline(xe10, c9, RHS_r11)) {
                C->v76_ctz_kills++;
                return;
            }
        }
        if (g_zeff_screen) {
            C->zeff_calls++;
            if (!v76_zeff_screen_inline(el10, er10, c9, RHS_r11)) {
                C->zeff_kills++;
                return;
            }
        }
    }

    /* (c) Exact 8-state r12R11Dp8 Carry-DP (8 KB L1D nibble-LUT, 2 lookups/bit; replaces 32 KB LUT_S5_FWD). */
    if (g_v76_r12_r11_dp8) {
        C->v76_dp8_calls++;
        if (!v76_r12_r11_dp8_fast_inline(EL11, ER11, el10, er10, RHS_r12, RHS_r11, dE9_full, 0u)) {
            C->v76_dp8_kills++;
            C->s5_reach_fail++;
            return;
        }
        C->v76_dw18_0_hits++;
    } else {
        /* Legacy Wave-81 L1-resident nibble-LUT reach5 forward filter */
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
        C->v76_dw18_0_hits++;
    }

    /* Wave-83 / H257: O(1) 0-FN R12 + R11 + R10_mod64 column-DP immediately after r12R11Dp8.
     * Strictly gated on ctz(dE9) >= 6 && d12_residual == 0 (fail-open otherwise). */
    if (g_v77_r10_dp64) {
        const uint32_t d12_residual = 0u;
        if (d12_residual == 0u && r10d_ctz32(dE9_full) >= 6u) {
            C->v77_r10dp64_calls++;
            if (g_v77_r10_pre4 && !r10_c9_dp64(EL11, ER11, el10, er10, RHS_r12, dE9_full, C->dE10)) {
                C->v77_r10pre4_kills++;
                C->v77_r10dp64_kills++;
                return;
            }
            if (!r10_r11_c9_dp64(EL11, ER11, el10, er10, RHS_r12, RHS_r11, dE9_full, C->dE10)) {
                C->v77_r10dp64_kills++;
                return;
            }
            if (g_v77_r10_dch_enum_lim > 0 &&
                !r10_dch_enum_only(EL11, ER11, el10, er10, RHS_r12, dE9_full, C->dE10, g_v77_r10_dch_enum_lim)) {
                C->v77_r10enum_kills++;
                C->v77_r10dp64_kills++;
                return;
            }
            C->v77_r10dp64_pass++;
        } else {
            C->v77_r10dp64_pass++; /* fail-open */
        }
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

    if (g_f2_ac) {
        uint64_t _tf2 = now_ns();
        C->f2acm9_calls++;
        int _ok_ac = v75_f2_ac_m9_check(EL11, ER11, el10, er10, RHS_r12, RHS_r11, dE9_full, C->dE10, C->s1_e8_req);
        if (!_ok_ac) {
            C->f2ac_ns += (now_ns() - _tf2);
            C->f2acm9_kills++;
            C->s5_m4_fail++;
            return;
        }
        C->f2u2_calls++;
        int _ok_u2 = v75_f2_ac_m9_u2_check(EL11, ER11, el10, er10, RHS_r12, RHS_r11, dE9_full, C->dE10, C->s1_e8_req);
        C->f2ac_ns += (now_ns() - _tf2);
        if (!_ok_u2) {
            C->f2u2_kills++;
            C->s5_m4_fail++;
            return;
        }
    }

    if (C->allow_carried_w12) {
        if (!run_s5_m4_fwd_carw12(C, dE9_full)) { C->s5_m4_fail++; return; }
        C->s5_m4_pass++;
        build_s5_reach5_carw12(C, dE9_full);
        if (g_gapjump) v75_build_r12_reach(C->r12_reach, EL11, ER11, el10, er10, RHS_r12, dE9_full);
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
    if (g_gapjump) v75_build_r12_reach(C->r12_reach, EL11, ER11, el10, er10, RHS_r12, dE9_full);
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
    if (g_f3_r13) {
        uint64_t _tf3 = now_ns();
        C->f3_calls++;
        int _ok3 = v75_f3_r13_check(el11, er11, C->E12L, C->E12R,
                                    C->RHS_r13_full0, C->RHS_r12,
                                    C->dE9_lo31 & 0x7fffffffu, C->dE10);
        C->f3_ns += (now_ns() - _tf3);
        if (!_ok3) { C->f3_kills++; return; }
    }

    C->A7   = el11 + C->K_A7;
    C->K_A6 = S0(C->A9L) + maj32(C->A9L, C->A8L, C->A7) - C->A10L;
    C->a7_31_xor_top = ((int)((C->A7 >> 31) & 1u)) ^ C->top_a9_s0;

    if (g_f3_ac_r11_b31) {
        uint64_t _tf3ac = now_ns();
        C->f3ac_calls++;
        int _ok3ac = v75_f3_ac_r11_b31_check_inner(el11, er11, C->E12L, C->E12R,
                                                   C->RHS_r13_full0, C->RHS_r12,
                                                   C->dE11 - C->dW11,
                                                   C->dE9_lo31 & 0x7fffffffu, C->dE10,
                                                   C->K_A6, C->a7_31_xor_top, 1, 1, 1);
        C->f3ac_ns += (now_ns() - _tf3ac);
        if (!_ok3ac) { C->f3ac_kills++; return; }
    }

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
            if (C->v84_el11_dedup_on && !v84_mark_el11(C, e11l_acc)) {
                C->v84_el11_dedup_skips++;
                return;
            }
            v84_record_p20(C, e11l_acc);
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
    if (C->v84_pmask_ri > 0 && ok_v[0] && ok_v[1]) {
        int pref = (int)((C->v84_pmask11_cur >> b) & 1u);
        ord[0] = pref;
        ord[1] = pref ^ 1;
    } else if (ok_v[1] && (!ok_v[0] || score_v[1] > score_v[0])) {
        ord[0] = 1; ord[1] = 0;
    }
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
    if (g_ok26_screen) {
        C->ok26_dw11_calls++;
        if (!v75_ok26_dw11_check(C->dW11)) { C->ok26_dw11_kills++; return; }
    }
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

    if (g_v84_s3_mode == 1 || g_v84_s3_mode == 2) {
        int s3_ok;
        C->v84_s3_exact_calls++;
        if (g_v84_s3_mode == 2) {
            s3_ok = s3_exact_128_u64x2_core_seed72(
                dE11, C->K_A7, C->E13L, C->E13R, C->E12L, C->E12R,
                C->A9L, C->A9R, C->A8L, C->A8R,
                C->RHS_D10, C->K_dE10, C->RHS_r13_full0,
                C->require_odd_de11, NULL
            );
        } else {
            s3_ok = s3_exact_128_u64x2_core(
                dE11, C->K_A7, C->E13L, C->E13R, C->E12L, C->E12R,
                C->A9L, C->A9R, C->A8L, C->A8R,
                C->RHS_D10, C->K_dE10, C->RHS_r13_full0,
                C->require_odd_de11, NULL
            );
        }
        if (!s3_ok) {
            C->v84_s3_exact_kills++;
            C->s3_unsat++;
            return;
        }
    }

    const int init_det = 7; /* c_e11=0, c_a7=0, c_d10=0, c_dE10=0 */
    const int init_nr  = 1; /* c_e10=0, c_r13=0 */
    const int init128  = s128_pack(0, 0, 0, 0, 0); /* 19 */
    uint64_t fwd_mask[33][2];
    uint64_t f0 = (1ull << init128), f1 = 0ull;
    fwd_mask[0][0] = f0; fwd_mask[0][1] = f1;

#if USE_S3_R8_LUT
    /* H55 ShinkaEvolve byte-parallel exact 128-state Moore forward/backward DP */
    for (int b = 0; b < 31; b++) {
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
        for (int c_e11 = 0; c_e11 < 2; c_e11++) {
            uint64_t fw = c_e11 ? f1 : f0;
            if (!fw) continue;
            for (int c_a7 = 0; c_a7 < 2; c_a7++) {
                uint32_t sl = (uint32_t)(fw >> (c_a7 << 5));
                if (!sl) continue;
                for (int e11l = 0; e11l < 2; e11l++) {
                    int se = e11l + de11b + c_e11;
                    int e11r = se & 1, nc_e11 = se >> 1;
                    int sa7 = e11l + ka7b + c_a7;
                    int a7b = sa7 & 1, nc_a7 = sa7 >> 1;
                    int dch14 = (e13r ? e12r_b : e11r) - (e13l ? e12l_b : e11l);
                    int dmaj10 = (mra | (mro & a7b)) - (mla | (mlo & a7b));
                    int sd_base = dch14 - dmaj10 - rhs_d10;
                    int in_sh0 = ((sd_base + 4) & 1) << 3;
                    int out_cd0 = (sd_base + 3) >> 1;
                    uint32_t m0 = (sl >> in_sh0) & 0xFFu;
                    uint32_t m1 = (sl >> (in_sh0 + 16)) & 0xFFu;
                    if (m0 | m1) {
                        int cl = e12l_b ? (1 + e11l) : 0;
                        int cr = e12r_b ? (1 + e11r) : 0;
                        int cfg = (kde10 - dmaj10 + 1) * 18 + (cl * 3 + cr) * 2 + r13b;
                        const uint8_t *lut = s3_r8_lut[cfg];
                        uint32_t pair = (uint32_t)lut[m0] | ((uint32_t)lut[m1] << 8);
                        uint64_t shifted = (uint64_t)pair << ((nc_a7 << 5) | (out_cd0 << 3));
                        if (nc_e11) n1 |= shifted; else n0 |= shifted;
                    }
                }
            }
        }
        f0 = n0; f1 = n1;
        fwd_mask[b + 1][0] = f0; fwd_mask[b + 1][1] = f1;
        if (!(f0 | f1)) { C->s3_unsat++; return; }
    }
    {
        int de11b   = (int)((dE11 >> 31) & 1u);
        int ka7b    = (int)((C->K_A7 >> 31) & 1u);
        int e13l    = (int)((C->E13L >> 31) & 1u), e13r = (int)((C->E13R >> 31) & 1u);
        int e12l_b  = (int)((C->E12L >> 31) & 1u), e12r_b = (int)((C->E12R >> 31) & 1u);
        int mla     = (int)((mj_la >> 31) & 1u),   mlo  = (int)((mj_lo >> 31) & 1u);
        int mra     = (int)((mj_ra >> 31) & 1u),   mro  = (int)((mj_ro >> 31) & 1u);
        int rhs_d10 = (int)((C->RHS_D10 >> 31) & 1u);
        uint64_t n0 = 0ull, n1 = 0ull;
        for (int c_e11 = 0; c_e11 < 2; c_e11++) {
            uint64_t fw = c_e11 ? f1 : f0;
            if (!fw) continue;
            for (int c_a7 = 0; c_a7 < 2; c_a7++) {
                uint32_t sl = (uint32_t)(fw >> (c_a7 << 5));
                if (!sl) continue;
                for (int e11l = 0; e11l < 2; e11l++) {
                    int se = e11l + de11b + c_e11;
                    int e11r = se & 1, nc_e11 = se >> 1;
                    int sa7 = e11l + ka7b + c_a7;
                    int a7b = sa7 & 1, nc_a7 = sa7 >> 1;
                    int dch14 = (e13r ? e12r_b : e11r) - (e13l ? e12l_b : e11l);
                    int dmaj10 = (mra | (mro & a7b)) - (mla | (mlo & a7b));
                    int sd_base = dch14 - dmaj10 - rhs_d10;
                    int in_sh0 = ((sd_base + 4) & 1) << 3;
                    int out_cd0 = (sd_base + 3) >> 1;
                    uint32_t m0 = (sl >> in_sh0) & 0xFFu;
                    uint32_t m1 = (sl >> (in_sh0 + 16)) & 0xFFu;
                    if (m0 | m1) {
                        uint32_t pair = (m0 ? 0x08u : 0u) | (m1 ? 0x0800u : 0u);
                        uint64_t shifted = (uint64_t)pair << ((nc_a7 << 5) | (out_cd0 << 3));
                        if (nc_e11) n1 |= shifted; else n0 |= shifted;
                    }
                }
            }
        }
        f0 = n0; f1 = n1;
        fwd_mask[32][0] = f0; fwd_mask[32][1] = f1;
        if (!(f0 | f1)) { C->s3_unsat++; return; }
    }
    memset(C->max_rem_hw[32], 0, 128);
    memset(C->min_rem_hw[32], 0, 128);
    {
        int de11b   = (int)((dE11 >> 31) & 1u);
        int ka7b    = (int)((C->K_A7 >> 31) & 1u);
        int e13l    = (int)((C->E13L >> 31) & 1u), e13r = (int)((C->E13R >> 31) & 1u);
        int e12l_b  = (int)((C->E12L >> 31) & 1u), e12r_b = (int)((C->E12R >> 31) & 1u);
        int mla     = (int)((mj_la >> 31) & 1u),   mlo  = (int)((mj_lo >> 31) & 1u);
        int mra     = (int)((mj_ra >> 31) & 1u),   mro  = (int)((mj_ro >> 31) & 1u);
        int rhs_d10 = (int)((C->RHS_D10 >> 31) & 1u);
        int8_t *cur_max = C->max_rem_hw[31];
        int8_t *cur_min = C->min_rem_hw[31];
        memset(cur_max, -1, 128);
        memset(cur_min, 127, 128);
        for (int c_e11 = 0; c_e11 < 2; c_e11++) {
            uint64_t fw = fwd_mask[31][c_e11];
            if (!fw) continue;
            for (int c_a7 = 0; c_a7 < 2; c_a7++) {
                uint32_t sl = (uint32_t)(fw >> (c_a7 << 5));
                if (!sl) continue;
                for (int e11l = 0; e11l < 2; e11l++) {
                    int se = e11l + de11b + c_e11;
                    int e11r = se & 1;
                    int sa7 = e11l + ka7b + c_a7;
                    int a7b = sa7 & 1;
                    int dch14 = (e13r ? e12r_b : e11r) - (e13l ? e12l_b : e11l);
                    int dmaj10 = (mra | (mro & a7b)) - (mla | (mlo & a7b));
                    int sd_base = dch14 - dmaj10 - rhs_d10;
                    int in_cd0 = (sd_base + 4) & 1;
                    int xbit = e11l ^ e11r;
                    for (int j = 0; j < 2; j++) {
                        int in_cd = in_cd0 + (j << 1);
                        uint32_t m = (sl >> (in_cd << 3)) & 0xFFu;
                        if (!m) continue;
                        int base_in = (c_e11 << 6) | (c_a7 << 5) | (in_cd << 3);
                        while (m) {
                            int r = __builtin_ctz(m);
                            m &= m - 1u;
                            int s = base_in | r;
                            if (xbit > cur_max[s]) cur_max[s] = (int8_t)xbit;
                            if (xbit < cur_min[s]) cur_min[s] = (int8_t)xbit;
                        }
                    }
                }
            }
        }
    }
    for (int b = 30; b >= 0; b--) {
        int de11b   = (int)((dE11 >> b) & 1u);
        int ka7b    = (int)((C->K_A7 >> b) & 1u);
        int e13l    = (int)((C->E13L >> b) & 1u), e13r = (int)((C->E13R >> b) & 1u);
        int e12l_b  = (int)((C->E12L >> b) & 1u), e12r_b = (int)((C->E12R >> b) & 1u);
        int mla     = (int)((mj_la >> b) & 1u),   mlo  = (int)((mj_lo >> b) & 1u);
        int mra     = (int)((mj_ra >> b) & 1u),   mro  = (int)((mj_ro >> b) & 1u);
        int rhs_d10 = (int)((C->RHS_D10 >> b) & 1u);
        int kde10   = (int)((C->K_dE10 >> b) & 1u);
        int r13b    = (int)((C->RHS_r13_full0 >> b) & 1u);
        const int8_t *nxt_max = C->max_rem_hw[b + 1];
        const int8_t *nxt_min = C->min_rem_hw[b + 1];
        int8_t *cur_max = C->max_rem_hw[b];
        int8_t *cur_min = C->min_rem_hw[b];
        memset(cur_max, -1, 128);
        memset(cur_min, 127, 128);
        for (int c_e11 = 0; c_e11 < 2; c_e11++) {
            uint64_t fw = fwd_mask[b][c_e11];
            if (!fw) continue;
            for (int c_a7 = 0; c_a7 < 2; c_a7++) {
                uint32_t sl = (uint32_t)(fw >> (c_a7 << 5));
                if (!sl) continue;
                for (int e11l = 0; e11l < 2; e11l++) {
                    int se = e11l + de11b + c_e11;
                    int e11r = se & 1, nc_e11 = se >> 1;
                    int sa7 = e11l + ka7b + c_a7;
                    int a7b = sa7 & 1, nc_a7 = sa7 >> 1;
                    int dch14 = (e13r ? e12r_b : e11r) - (e13l ? e12l_b : e11l);
                    int dmaj10 = (mra | (mro & a7b)) - (mla | (mlo & a7b));
                    int sd_base = dch14 - dmaj10 - rhs_d10;
                    int in_cd0 = (sd_base + 4) & 1;
                    int out_cd0 = (sd_base + 3) >> 1;
                    int xbit = e11l ^ e11r;
                    int cl = e12l_b ? (1 + e11l) : 0;
                    int cr = e12r_b ? (1 + e11r) : 0;
                    int cfg = (kde10 - dmaj10 + 1) * 18 + (cl * 3 + cr) * 2 + r13b;
                    const int8_t *n0_tab = s3_r_next0[cfg];
                    const int8_t *n1_tab = s3_r_next1[cfg];
                    int ng0 = (nc_e11 << 6) | (nc_a7 << 5) | (out_cd0 << 3);
                    for (int j = 0; j < 2; j++) {
                        int in_cd = in_cd0 + (j << 1);
                        uint32_t m = (sl >> (in_cd << 3)) & 0xFFu;
                        if (!m) continue;
                        int base_in = (c_e11 << 6) | (c_a7 << 5) | (in_cd << 3);
                        const int8_t *nm_tab = nxt_max + ng0 + (j << 3);
                        const int8_t *nn_tab = nxt_min + ng0 + (j << 3);
                        while (m) {
                            int r = __builtin_ctz(m);
                            m &= m - 1u;
                            int r0 = n0_tab[r];
                            if (r0 < 0) continue;
                            int s = base_in | r;
                            int bmax = cur_max[s], bmin = cur_min[s];
                            int vm = nm_tab[r0]; if (vm >= 0 && vm + xbit > bmax) bmax = vm + xbit;
                            int vn = nn_tab[r0]; if (vn < 127 && vn + xbit < bmin) bmin = vn + xbit;
                            int r1 = n1_tab[r];
                            if (r1 >= 0) {
                                vm = nm_tab[r1]; if (vm >= 0 && vm + xbit > bmax) bmax = vm + xbit;
                                vn = nn_tab[r1]; if (vn < 127 && vn + xbit < bmin) bmin = vn + xbit;
                            }
                            cur_max[s] = (int8_t)bmax;
                            cur_min[s] = (int8_t)bmin;
                        }
                    }
                }
            }
        }
    }
#else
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
            int s = __builtin_ctzll(m); m &= m - 1ull;
            int xbit, ns[2];
            int k0 = stage3_step_128(b, s, 0, de11b, ka7b, e13l, e12l_b, e13r, e12r_b,
                                     mla, mlo, mra, mro, rhs_d10, kde10, r13b, &xbit, ns);
            for (int j = 0; j < k0; j++) { if (ns[j] < 64) n0 |= 1ull << ns[j]; else n1 |= 1ull << (ns[j] - 64); }
            int k1 = stage3_step_128(b, s, 1, de11b, ka7b, e13l, e12l_b, e13r, e12r_b,
                                     mla, mlo, mra, mro, rhs_d10, kde10, r13b, &xbit, ns);
            for (int j = 0; j < k1; j++) { if (ns[j] < 64) n0 |= 1ull << ns[j]; else n1 |= 1ull << (ns[j] - 64); }
        }
        m = f1;
        while (m) {
            int s = 64 + __builtin_ctzll(m); m &= m - 1ull;
            int xbit, ns[2];
            int k0 = stage3_step_128(b, s, 0, de11b, ka7b, e13l, e12l_b, e13r, e12r_b,
                                     mla, mlo, mra, mro, rhs_d10, kde10, r13b, &xbit, ns);
            for (int j = 0; j < k0; j++) { if (ns[j] < 64) n0 |= 1ull << ns[j]; else n1 |= 1ull << (ns[j] - 64); }
            int k1 = stage3_step_128(b, s, 1, de11b, ka7b, e13l, e12l_b, e13r, e12r_b,
                                     mla, mlo, mra, mro, rhs_d10, kde10, r13b, &xbit, ns);
            for (int j = 0; j < k1; j++) { if (ns[j] < 64) n0 |= 1ull << ns[j]; else n1 |= 1ull << (ns[j] - 64); }
        }
        f0 = n0; f1 = n1;
        fwd_mask[b + 1][0] = f0; fwd_mask[b + 1][1] = f1;
        if (!(f0 | f1)) { C->s3_unsat++; return; }
    }
    for (int st = 0; st < 128; st++) { C->max_rem_hw[32][st] = 0; C->min_rem_hw[32][st] = 0; }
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
        int8_t *nxt_max = C->max_rem_hw[b + 1], *nxt_min = C->min_rem_hw[b + 1];
        int8_t *cur_max = C->max_rem_hw[b], *cur_min = C->min_rem_hw[b];
        memset(cur_max, -1, 128); memset(cur_min, 127, 128);
        for (int w = 0; w < 2; w++) {
            uint64_t m = fwd_mask[b][w];
            while (m) {
                int s = (w << 6) | __builtin_ctzll(m); m &= m - 1ull;
                int best_max = -1, best_min = 127;
                for (int bit = 0; bit < 2; bit++) {
                    int xbit, ns[2];
                    int k = stage3_step_128(b, s, bit, de11b, ka7b, e13l, e12l_b, e13r, e12r_b,
                                            mla, mlo, mra, mro, rhs_d10, kde10, r13b, &xbit, ns);
                    for (int j = 0; j < k; j++) {
                        int nst = ns[j];
                        int vm = nxt_max[nst]; if (vm >= 0 && vm + xbit > best_max) best_max = vm + xbit;
                        int vn = nxt_min[nst]; if (vn < 127 && vn + xbit < best_min) best_min = vn + xbit;
                    }
                }
                cur_max[s] = (int8_t)best_max; cur_min[s] = (int8_t)best_min;
            }
        }
    }
#endif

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
    {
        int n_rst = (g_v84_pmask_restarts > 1) ? g_v84_pmask_restarts : 1;
        if (n_rst > 64) n_rst = 64;
        uint64_t total_lim = C->lim_el11_per_w16;
        uint64_t base_q = total_lim / (uint64_t)n_rst;
        if (base_q < 1ULL) base_q = 1ULL;
        int hw_lo = C->min_he11;
        if (C->min_rem_hw[0][init128] > hw_lo) hw_lo = C->min_rem_hw[0][init128];
        int n_hw = (max_hw >= hw_lo) ? (max_hw - hw_lo + 1) : 0;
        uint64_t seed_base = g_v84_pmask_seed ? g_v84_pmask_seed : 0x9e3779b97f4a7c15ULL;
        uint64_t prng = seed_base ^ v84_smix64(((uint64_t)C->W17L << 32) ^ w16l)
                      ^ v84_smix64(((uint64_t)e12l << 32) ^ e12r) ^ (uint64_t)a8l;
        C->v84_el11_dedup_on = (n_rst > 1) ? 1 : 0;
        if (C->v84_el11_dedup_on) memset(C->v84_el11_hu, 0, sizeof(C->v84_el11_hu));
        for (int ri = 0; ri < n_rst && !check_stop(C) && C->cur_el11 < total_lim; ri++) {
            uint64_t rlim = (ri == n_rst - 1) ? total_lim : ((uint64_t)(ri + 1) * base_q);
            if (rlim > total_lim) rlim = total_lim;
            C->lim_el11_per_w16 = rlim;
            C->v84_pmask_ri = ri;
            C->v84_pmask11_cur = (ri == 0) ? 0u : (uint32_t)v84_smix64(prng + (uint64_t)(ri + 1) * 0xd1b54a32d192ed03ULL);
            C->v84_pmask_restarts_run++;
            if (ri == 0) {
                for (int want_hw = max_hw; want_hw >= hw_lo; want_hw--) {
                    dfs_el11_strat(C, 0, 0u, 0u, 0u, init_det, 1 << init_nr, 0, want_hw, ~0ull);
                    if (check_stop(C) || C->cur_el11 >= rlim) break;
                }
                /* If restart 0 exhausted the entire fiber without hitting rlim, stop cleanly. */
                if (C->cur_el11 < rlim) {
                    C->lim_el11_per_w16 = total_lim;
                    break;
                }
            } else if (n_hw > 0) {
                int hw_off = (int)(v84_smix64(prng ^ (uint64_t)(ri * 1315423911u)) % (uint64_t)n_hw);
                for (int hi = 0; hi < n_hw; hi++) {
                    int want_hw = hw_lo + ((hw_off + hi) % n_hw);
                    dfs_el11_strat(C, 0, 0u, 0u, 0u, init_det, 1 << init_nr, 0, want_hw, ~0ull);
                    if (check_stop(C) || C->cur_el11 >= rlim) break;
                }
            }
        }
        C->lim_el11_per_w16 = total_lim;
        C->v84_pmask_ri = 0;
        C->v84_pmask11_cur = 0u;
        C->v84_el11_dedup_on = 0;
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
    if (g_v84_coset_dedup && ((C->dW12 & 0xfffu) == 0u)) {
        uint64_t ckey = ((uint64_t)(uint32_t)(C->lns_idx & 0x3ff) << 44)
                      | ((uint64_t)C->EL14 << 12)
                      | (uint64_t)(C->W17L & 0xfffu);
        uint32_t cidx = (uint32_t)(v84_smix64(ckey) & 4095u);
        uint8_t cst = (C->v84_coset_key[cidx] == ckey) ? C->v84_coset_st[cidx] : 0u;
        if (cst == 1u) {
            C->v84_coset_dedup_kills++;
            return;
        }
        if (cst == 0u) {
            C->v84_coset_checks++;
            int ok11 = v84_s2_b11_feasible(C->V8L, C->U12L, C->U12R, C->A10L, C->A10R, C->A9L, C->A9R,
                                           C->EL14, C->ER14, C->E13L, C->E13R,
                                           C->RHS_D11, 0u - C->dS0_A10, C->require_odd_de11);
            C->v84_coset_key[cidx] = ckey;
            C->v84_coset_st[cidx] = ok11 ? 2u : 1u;
            if (!ok11) {
                C->v84_coset_dedup_kills++;
                return;
            }
        }
    }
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

    /* H123/H141 E15 LNS mask: bits where xE17 == 0 and xE15 == 0 (preserves dE15, dCh18/dE14, P(R18..25), S17*, A11L==A11R!) */
    uint32_t lns_mask = ~(C->EL17 ^ C->ER17) & ~(orig_el15 ^ orig_er15);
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
            uint32_t _nel15 = orig_el15 ^ _fm, _ner15 = orig_er15 ^ _fm;            \
            if ((_ner15 - _nel15) != (orig_er15 - orig_el15) ||                     \
                (_nel15 ^ _ner15) != (orig_el15 ^ orig_er15)) {                     \
                C->e15_lns_guard_skip++; continue;                                  \
            }                                                                       \
            C->EL15 = _nel15;                                                       \
            C->ER15 = _ner15;                                                       \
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

    /* H123/H141 E15 LNS mask: bits where xE17 == 0 and xE15 == 0 (preserves dE15, dCh18/dE14, P(R18..25), S17*, A11L==A11R!) */
    uint32_t lns_mask = ~(C->EL17 ^ C->ER17) & ~(orig_el15 ^ orig_er15);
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
                uint32_t _nel15 = orig_el15 ^ _fm, _ner15 = orig_er15 ^ _fm;
                if ((_ner15 - _nel15) != (orig_er15 - orig_el15) ||
                    (_nel15 ^ _ner15) != (orig_el15 ^ orig_er15)) {
                    C->e15_lns_guard_skip++; continue;
                }
                C->EL15 = _nel15;
                C->ER15 = _ner15;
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


/* ============================================================================
 * v7 ENGINE 1: H90 Deterministic Minimal-State Joint-S1 Myhill-Nerode Automaton
 *   - Subset-determinizes lumped carry lc in {-2..1} into 4-bit mask lcm in 1..15!
 *     => 100% deterministic (nxt[sid][4]), ZERO duplicate (W17L, EL14) leaves,
 *        EXACT ascending EL14 DFS order (byte-identical WIN JSONs vs v6.5 on fixed W17L!).
 *   - Exact backward liveness + layered Myhill-Nerode partition refinement (51-226 states!).
 *   - Supports:
 *       (a) Single-W17L exact run (n_reroll == 0, !exhaustive)
 *       (b) Bounded live-W17L triage (n_reroll > 0, !exhaustive, orig_w17l bit first!)
 *       (c) Full exhaustive 2^24 unlocked-W17L sweep (n_reroll < 0 or --exhaustive-w17=1)
 *       (d) Multi-LNS E15 masks (popcount 0, 1, then >= 2)
 *   - Cleanly falls back to S46 run_cap_with_lns_joint if JA overflows J_MAX_ST.
 * ============================================================================ */
static _Thread_local int      g_joint_s1 = 1;
static _Thread_local int      g_w17_lns = 0;
static _Thread_local int      g_exhaustive_w17 = 0;
static _Thread_local int      g_allow_carried_w24_w11 = 1;
static _Thread_local int      g_prescreen_only = 0;
static _Thread_local uint64_t g_min_in64 = 0ULL;

static _Thread_local uint64_t g_js1_raw_nodes = 0, g_js1_live_nodes = 0, g_js1_mn_nodes = 0;
static _Thread_local uint64_t g_js1_exact_pairs = 0;
static _Thread_local double   g_js1_build_ms = 0.0;
static _Thread_local int      g_js1_ovf = 0, g_js1_ran = 0;

#define J_MAX_ST 2048
#define J_HT_SZ  8192
#define J_HT_MSK (J_HT_SZ - 1)

typedef struct {
    uint32_t key[J_MAX_ST];
    int      ht_idx[J_HT_SZ];
    int      n;
    int16_t  nxt[J_MAX_ST][4]; /* deterministic: inp = (wb<<1)|e14lb */
    uint8_t  live[J_MAX_ST];
    int16_t  cls[J_MAX_ST];
} JLayer;

typedef struct {
    int16_t nxt[J_MAX_ST][4];
    int     n;
} JMinLayer;

typedef struct {
    JLayer    L[33];
    JMinLayer M[33];
    uint32_t  orig_w17l, lock_mask, K_E13L0, K_E13R0;
    double    build_ms;
    int       raw_nodes, live_nodes, mn_nodes;
    uint64_t  total_pairs;
    int       overflow;
    int       min_init; /* root class id in M[0], -1 if empty */
} JAutomaton;

static _Thread_local JAutomaton *g_JA = NULL;
static _Thread_local uint64_t g_js1_ways[33][J_MAX_ST];

static inline uint32_t jpack_det(
    int ce14, int ca10l, int ca10r, int ce13l, int ce13r,
    int ca9l, int ca9r, int lcm, int cu12l, int cu12r, int lv, int p3
) {
    return (uint32_t)ce14
        | ((uint32_t)ca10l << 1)  | ((uint32_t)ca10r << 2)
        | ((uint32_t)ce13l << 3)  | ((uint32_t)ce13r << 5)
        | ((uint32_t)ca9l  << 7)  | ((uint32_t)ca9r  << 9)
        | ((uint32_t)lcm   << 11) /* 4 bits: mask over lc in {-2,-1,0,1} */
        | ((uint32_t)cu12l << 15) | ((uint32_t)cu12r << 16)
        | ((uint32_t)(lv + 2) << 17) /* 3 bits: lv+2 in 0..4 */
        | ((uint32_t)p3    << 20); /* 3 bits */
}

static inline int jlayer_get_or_add(JLayer *ly, uint32_t k, int *ovf) {
    uint32_t h = ((k * 0x9e3779b1u) >> 19) & J_HT_MSK;
    while (ly->ht_idx[h] >= 0) {
        int id = ly->ht_idx[h];
        if (ly->key[id] == k) return id;
        h = (h + 1) & J_HT_MSK;
    }
    if (ly->n >= J_MAX_ST) { *ovf = 1; return -1; }
    int id = ly->n++;
    ly->key[id] = k;
    ly->ht_idx[h] = id;
    ly->nxt[id][0] = ly->nxt[id][1] = ly->nxt[id][2] = ly->nxt[id][3] = -1;
    return id;
}

static void j_build(const CloserCtx *C, uint32_t w17_lock_mask) {
    if (!g_JA) {
        g_JA = (JAutomaton *)malloc(sizeof(JAutomaton));
        if (!g_JA) { fprintf(stderr, "FATAL: OOM allocating JAutomaton\n"); exit(7); }
    }
    double t0 = (double)now_ns() * 1e-6;
    JAutomaton *JA = g_JA;
    JA->overflow = 0; JA->raw_nodes = 0; JA->live_nodes = 0; JA->mn_nodes = 0;
    JA->total_pairs = 0ULL; JA->min_init = -1;
    for (int b = 0; b <= 32; b++) {
        JA->L[b].n = 0;
        JA->M[b].n = 0;
        memset(JA->L[b].ht_idx, -1, sizeof(JA->L[b].ht_idx));
    }
    JA->orig_w17l = C->W17L;
    JA->lock_mask = w17_lock_mask | H32;
    uint32_t s0w17 = s0(C->W17L);
    int w31 = (int)((C->W17L >> 31) & 1u);
    int s0_req[3];
    s0_req[0] = (int)((s0w17 >> 13) & 1u) ^ w31;
    s0_req[1] = (int)((s0w17 >> 24) & 1u) ^ w31;
    s0_req[2] = (int)((s0w17 >> 28) & 1u) ^ w31;
    JA->K_E13L0 = C->K_E13L + C->W17L;
    JA->K_E13R0 = C->K_E13R + (C->W17L ^ H32);

    /* Initial lcm: lc == 0 -> bit (0 + 2) = 2 -> mask 4 */
    jlayer_get_or_add(&JA->L[0], jpack_det(0,0,0, 2,2, 0,0, 4, 1,1, 0, 0), &JA->overflow);

    for (int b = 0; b < 32 && !JA->overflow; b++) {
        JLayer *cur = &JA->L[b], *nxt = &JA->L[b + 1];
        int locked = (int)((JA->lock_mask >> b) & 1u);
        int w_lo = locked ? (int)((JA->orig_w17l >> b) & 1u) : 0;
        int w_hi = locked ? w_lo : 1;
        int e16lb = (int)((C->EL16 >> b) & 1u), e16rb = (int)((C->ER16 >> b) & 1u);
        int e15lb = (int)((C->EL15 >> b) & 1u), e15rb = (int)((C->ER15 >> b) & 1u);
        int a12lb = (int)((C->A12L >> b) & 1u), a12rb = (int)((C->A12R >> b) & 1u);
        int a11lb = (int)((C->A11L >> b) & 1u), a11rb = (int)((C->A11R >> b) & 1u);
        int dw16b = (int)((C->dW16 >> b) & 1u);
        int de14b = (int)((C->dE14 >> b) & 1u);
        int c10lb = (int)((C->c10L >> b) & 1u), c10rb = (int)((C->c10R >> b) & 1u);
        int ke13l0b = (int)((JA->K_E13L0 >> b) & 1u), ke13r0b = (int)((JA->K_E13R0 >> b) & 1u);
        int ka9lb = (int)((C->K_A9L >> b) & 1u), ka9rb = (int)((C->K_A9R >> b) & 1u);
        int ku12lb = (int)((C->K_U12L >> b) & 1u), ku12rb = (int)((C->K_U12R >> b) & 1u);
        int kv8diff = (int)((C->K_V8R >> b) & 1u) - (int)((C->K_V8L_adj >> b) & 1u);
        int is_cone = (b < 31) && ((CONE6_MASK >> b) & 1u);

        for (int sid = 0; sid < cur->n && !JA->overflow; sid++) {
            uint32_t st = cur->key[sid];
            int ce14  = (int)(st & 1u);
            int ca10l = (int)((st >> 1) & 1u), ca10r = (int)((st >> 2) & 1u);
            int ce13l = (int)((st >> 3) & 3u), ce13r = (int)((st >> 5) & 3u);
            int ca9l  = (int)((st >> 7) & 3u), ca9r  = (int)((st >> 9) & 3u);
            int lcm   = (int)((st >> 11) & 15u);
            int cu12l = (int)((st >> 15) & 1u), cu12r = (int)((st >> 16) & 1u);
            int lv    = (int)((st >> 17) & 7u) - 2;
            int p3    = (int)((st >> 20) & 7u);

            for (int wb = w_lo; wb <= w_hi; wb++) {
                int np3 = p3;
                if (b == 3)  np3 ^= (wb << 2);
                else if (b == 10) np3 ^= (wb << 1);
                else if (b == 14) { if (((np3 >> 2) & 1) != (wb ^ s0_req[2])) continue; np3 &= ~4; }
                else if (b == 16) np3 ^= wb;
                else if (b == 20) { if ((np3 & 1) != (wb ^ s0_req[0])) continue; np3 &= ~1; }
                else if (b == 27) { if (((np3 >> 1) & 1) != (wb ^ s0_req[1])) continue; np3 &= ~2; }
                int w17rb = wb ^ (b == 31 ? 1 : 0);

                for (int e14lb = 0; e14lb < 2; e14lb++) {
                    int se = e14lb + de14b + ce14, e14rb = se & 1, nce14 = se >> 1;
                    int sl = e14lb + c10lb + ca10l, a10lb = sl & 1, nca10l = sl >> 1;
                    int sr = e14rb + c10rb + ca10r, a10rb = sr & 1, nca10r = sr >> 1;
                    int chl16 = e16lb ? e15lb : e14lb, chr16 = e16rb ? e15rb : e14rb;
                    int se13l = ke13l0b + (1 - wb) + (1 - chl16) + ce13l, e13lb = se13l & 1, nce13l = se13l >> 1;
                    int se13r = ke13r0b + (1 - w17rb) + (1 - chr16) + ce13r, e13rb = se13r & 1, nce13r = se13r >> 1;
                    int mjl12 = (a12lb & a11lb) | ((a12lb | a11lb) & a10lb);
                    int mjr12 = (a12rb & a11rb) | ((a12rb | a11rb) & a10rb);
                    int sa9l = ka9lb + e13lb + mjl12 + ca9l, a9lb = sa9l & 1, nca9l = sa9l >> 1;
                    int sa9r = ka9rb + e13rb + mjr12 + ca9r, a9rb = sa9r & 1, nca9r = sa9r >> 1;
                    int chl15 = e15lb ? e14lb : e13lb, chr15 = e15rb ? e14rb : e13rb;
                    int su12l = ku12lb + (1 - chl15) + cu12l, u12lb = su12l & 1, ncu12l = su12l >> 1;
                    int su12r = ku12rb + (1 - chr15) + cu12r, u12rb = su12r & 1, ncu12r = su12r >> 1;
                    int mjl11 = (a11lb & a10lb) | ((a11lb | a10lb) & a9lb);
                    int mjr11 = (a11rb & a10rb) | ((a11rb | a10rb) & a9rb);
                    int sv = kv8diff + (u12rb - u12lb) + (mjr11 - mjl11) + lv;
                    if (sv & 1) continue;
                    int nlv = ((sv + 8) >> 1) - 4;
                    if (nlv < -2 || nlv > 2) continue;

                    int nlcm = 0;
                    if (b < 31) {
                        int base_sc = a9rb - a9lb - dw16b;
                        for (int lci = 0; lci < 4; lci++) {
                            if (!((lcm >> lci) & 1)) continue;
                            int sc = base_sc + (lci - 2);
                            if (is_cone) {
                                if (!(sc & 1)) continue;
                                int n0 = ((sc + 1 + 8) >> 1) - 4;
                                int n1 = ((sc - 1 + 8) >> 1) - 4;
                                if (n0 >= -2 && n0 <= 1) nlcm |= (1 << (n0 + 2));
                                if (n1 >= -2 && n1 <= 1) nlcm |= (1 << (n1 + 2));
                            } else {
                                if (sc & 1) continue;
                                int n0 = ((sc + 8) >> 1) - 4;
                                if (n0 >= -2 && n0 <= 1) nlcm |= (1 << (n0 + 2));
                            }
                        }
                        if (!nlcm) continue;
                    } else {
                        nlcm = 4;
                    }

                    uint32_t nk = jpack_det(nce14, nca10l, nca10r, nce13l, nce13r,
                                            nca9l, nca9r, nlcm, ncu12l, ncu12r, nlv, (b < 31) ? np3 : 0);
                    int nid = jlayer_get_or_add(nxt, nk, &JA->overflow);
                    if (nid >= 0) cur->nxt[sid][(wb << 1) | e14lb] = (int16_t)nid;
                }
            }
        }
    }

    if (JA->overflow) {
        JA->build_ms = (double)now_ns() * 1e-6 - t0;
        return;
    }

    /* Backward liveness + exact pair count + EXACT layered Myhill-Nerode quotient! */
    for (int sid = 0; sid < JA->L[32].n; sid++) {
        JA->L[32].live[sid] = 1;
        JA->L[32].cls[sid]  = 0;
        g_js1_ways[32][sid] = 1ULL;
    }
    JA->raw_nodes  = JA->L[32].n;
    JA->live_nodes = JA->L[32].n;
    if (JA->L[32].n > 0) {
        JA->M[32].n = 1;
        JA->M[32].nxt[0][0] = JA->M[32].nxt[0][1] = JA->M[32].nxt[0][2] = JA->M[32].nxt[0][3] = -1;
        JA->mn_nodes = 1;
    }

    for (int b = 31; b >= 0; b--) {
        JLayer *cur = &JA->L[b], *nxt = &JA->L[b + 1];
        JMinLayer *mc = &JA->M[b];
        JA->raw_nodes += cur->n;
        uint64_t uniq_sig[J_MAX_ST];
        int ncls = 0;
        for (int sid = 0; sid < cur->n; sid++) {
            uint64_t sig = 0ULL;
            int16_t row[4] = {-1, -1, -1, -1};
            uint8_t lv = 0;
            uint64_t ways = 0ULL;
            for (int inp = 0; inp < 4; inp++) {
                int nid = cur->nxt[sid][inp];
                if (nid >= 0 && nxt->live[nid]) {
                    lv = 1;
                    ways += g_js1_ways[b + 1][nid];
                    int c = nxt->cls[nid];
                    row[inp] = (int16_t)c;
                    sig |= ((uint64_t)(c + 1) << (inp * 16));
                }
            }
            cur->live[sid] = lv;
            g_js1_ways[b][sid] = ways;
            if (!lv) { cur->cls[sid] = -1; continue; }
            JA->live_nodes++;
            int f = -1;
            for (int j = 0; j < ncls; j++) if (uniq_sig[j] == sig) { f = j; break; }
            if (f < 0) {
                f = ncls;
                uniq_sig[ncls++] = sig;
                for (int inp = 0; inp < 4; inp++) mc->nxt[f][inp] = row[inp];
            }
            cur->cls[sid] = (int16_t)f;
        }
        mc->n = ncls;
        JA->mn_nodes += ncls;
    }

    JA->total_pairs = (JA->L[0].n > 0 && JA->L[0].live[0]) ? g_js1_ways[0][0] : 0ULL;
    JA->min_init    = (JA->L[0].n > 0 && JA->L[0].live[0]) ? JA->L[0].cls[0] : -1;
    JA->build_ms    = (double)now_ns() * 1e-6 - t0;
}

typedef struct {
    int      cap_live_w17;
    uint64_t max_live_w17;
    int      rr_cur;
    uint32_t orig_w17l;
    uint64_t cur_uniq_w17;
    uint32_t seen_w17[131072];
    uint8_t  seen_used[131072];
} JS1RunCfg;

static inline int js1_track_w17(JS1RunCfg *rc, uint32_t w17l) {
    uint32_t mask = 131072u - 1u;
    uint32_t idx = (uint32_t)(smix64((uint64_t)w17l) & mask);
    for (uint32_t p = 0; p < 1024u; p++) {
        uint32_t s = (idx + p) & mask;
        if (!rc->seen_used[s]) {
            if (rc->cap_live_w17 && rc->cur_uniq_w17 >= rc->max_live_w17) return 0;
            rc->seen_used[s] = 1;
            rc->seen_w17[s] = w17l;
            rc->cur_uniq_w17++;
            rc->rr_cur = (int)(rc->cur_uniq_w17 - 1ULL);
            return 1;
        }
        if (rc->seen_w17[s] == w17l) return 1;
    }
    return 1;
}

static void j_dfs_exec(CloserCtx *C, JS1RunCfg *rc, int b, int cid, uint32_t w17l_acc, uint32_t e14l_acc) {
    if (check_stop(C) || C->s1_leaves >= C->lim_s1_leaves) return;
    if (rc->cap_live_w17 && rc->cur_uniq_w17 >= rc->max_live_w17) return;
    C->s1_nodes++;
    if (b == 32) {
        uint32_t el14 = e14l_acc, er14 = el14 + C->dE14;
        uint32_t w17l = w17l_acc, w17r = w17l ^ H32;
        uint32_t a10l = el14 + C->c10L, a10r = er14 + C->c10R;
        uint32_t e13l = (g_JA->K_E13L0 - w17l) - ch32(C->EL16, C->EL15, el14);
        uint32_t e13r = (g_JA->K_E13R0 - w17r) - ch32(C->ER16, C->ER15, er14);
        uint32_t a9l  = C->K_A9L + e13l + maj32(C->A12L, C->A11L, a10l);
        uint32_t a9r  = C->K_A9R + e13r + maj32(C->A12R, C->A11R, a10r);
        uint32_t z31  = (a9r - a9l - C->dW16) & 0x7fffffffu;
        int m6 = s1d_decode_cone6(z31);
        if (m6 < 0) return;
        uint32_t u12l = C->K_U12L - ch32(C->EL15, el14, e13l);
        uint32_t u12r = C->K_U12R - ch32(C->ER15, er14, e13r);
        uint32_t dE12 = u12r - u12l - C->dW16;
        if (s1d_min_hw_delta(dE12) > C->max_he12) return;
        if (rc->cap_live_w17 && !js1_track_w17(rc, w17l)) return;
        uint32_t v8r  = C->K_V8R + u12r + maj32(C->A11R, a10r, a9r);
        uint32_t v8l  = v8r - C->dW16 - H32;
        uint32_t s1w17 = s1(w17l);
        C->W17L = w17l; C->W17R = w17r;
        C->dW12 = 0u - (s1(w17r) - s1w17);
        C->w12_zc_val = (~s1w17) & 0x00205000u;
        C->K_E13L = g_JA->K_E13L0 - w17l;
        C->K_E13R = g_JA->K_E13R0 - w17r;
        C->reroll_idx = rc->cap_live_w17 ? rc->rr_cur : 0;
        C->s1_leaves++;
        C->EL14 = el14; C->ER14 = er14;
        C->A10L = a10l; C->A10R = a10r;
        C->E13L = e13l; C->E13R = e13r;
        C->A9L  = a9l;  C->A9R  = a9r;
        C->U12L = u12l; C->U12R = u12r;
        C->V8R  = v8r;  C->V8L  = v8l;
        C->s0_a8_req = m6 & 7;
        C->s1_e8_req = (m6 >> 3) & 7;
        C->dA10 = a10r - a10l;
        C->dS0_A10 = S0(a10r) - S0(a10l);
        C->dS1_E14 = S1(er14) - S1(el14);
        C->RHS_D11 = 0u - (C->dE15 + C->dS0_A10 - C->dS1_E14);
        FUSE_PREP(C);
        dfs_w16l(C, 0, 0u, 0u, 0u, 0u, 1, 1, 1, 0, 0 FUSE_INIT_ARGS);
        return;
    }
    const JMinLayer *mc = &g_JA->M[b];
    int wb0 = (int)((rc->orig_w17l >> b) & 1u);
    if (g_prefer_pos21 && b == 6 && ((s1(rc->orig_w17l) >> 21) & 1u) == 0u) wb0 ^= 1;
    if (g_prefer_s14_neg_s12 && b == 1 && !w64_w17_xor4(rc->orig_w17l)) wb0 ^= 1;
    int w_ord[2] = {wb0, wb0 ^ 1};
    for (int wi = 0; wi < 2; wi++) {
        int wb = w_ord[wi];
        int n0 = mc->nxt[cid][(wb << 1) | 0];
        int n1 = mc->nxt[cid][(wb << 1) | 1];
        if (n0 < 0 && n1 < 0) continue;
        uint32_t nw = w17l_acc | ((uint32_t)wb << b);
        if (n0 >= 0) {
            j_dfs_exec(C, rc, b + 1, n0, nw, e14l_acc);
            if (check_stop(C) || C->s1_leaves >= C->lim_s1_leaves) return;
            if (rc->cap_live_w17 && rc->cur_uniq_w17 >= rc->max_live_w17) return;
        }
        if (n1 >= 0) {
            j_dfs_exec(C, rc, b + 1, n1, nw, e14l_acc | (1u << b));
            if (check_stop(C) || C->s1_leaves >= C->lim_s1_leaves) return;
            if (rc->cap_live_w17 && rc->cur_uniq_w17 >= rc->max_live_w17) return;
        }
    }
}


/* ============================================================================
 * H123 W17L-LNS Ordering / Elite Beam inside Joint-S1 Minimal Automaton (0% FN in exhaustive mode!)
 *   - Activated strictly when g_w17_lns == 1 AND cap_live == 1 (n_reroll > 0 && !exhaustive).
 *   - Never alters exhaustive=1 or n_reroll==0 (100% parity with v7_e15fix!).
 *   - Uses g_JA->M[0..32] (150-419 states) for O(32) alive check & O(32) alive sampling.
 * ========================================================================== */
static inline uint64_t lns_sm64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static inline uint32_t lns_r32(uint64_t *s) { return (uint32_t)lns_sm64(s); }

static int j_is_w17_alive(uint32_t w17l) {
    if (g_JA->min_init < 0) return 0;
    uint64_t cur[32];
    memset(cur, 0, sizeof(cur));
    int max_n = g_JA->min_init + 1;
    cur[g_JA->min_init >> 6] |= 1ULL << (g_JA->min_init & 63);
    for (int b = 0; b < 32; b++) {
        uint64_t nxt[32];
        int nw = (max_n + 63) >> 6;
        if (nw > 32) nw = 32;
        memset(nxt, 0, sizeof(nxt));
        const JMinLayer *mc = &g_JA->M[b];
        int wb = (int)((w17l >> b) & 1u);
        int any = 0, nmax = 0;
        for (int wi = 0; wi < nw; wi++) {
            uint64_t m = cur[wi];
            while (m) {
                int cid = (wi << 6) | __builtin_ctzll(m);
                m &= m - 1ULL;
                int n0 = mc->nxt[cid][(wb << 1) | 0];
                int n1 = mc->nxt[cid][(wb << 1) | 1];
                if (n0 >= 0) { nxt[n0 >> 6] |= 1ULL << (n0 & 63); any = 1; if (n0 + 1 > nmax) nmax = n0 + 1; }
                if (n1 >= 0) { nxt[n1 >> 6] |= 1ULL << (n1 & 63); any = 1; if (n1 + 1 > nmax) nmax = n1 + 1; }
            }
        }
        if (!any) return 0;
        memcpy(cur, nxt, sizeof(cur));
        max_n = nmax;
    }
    return 1;
}

static uint32_t j_sample_alive_w17(uint64_t *rng) {
    int cid = g_JA->min_init;
    uint32_t w = 0u;
    for (int b = 0; b < 32; b++) {
        const JMinLayer *mc = &g_JA->M[b];
        int opts[4], nopt = 0;
        for (int inp = 0; inp < 4; inp++) {
            if (mc->nxt[cid][inp] >= 0) opts[nopt++] = inp;
        }
        int pick = opts[lns_r32(rng) % (uint32_t)nopt];
        if (pick & 2) w |= (1u << b);
        cid = mc->nxt[cid][pick];
    }
    return w;
}

static inline uint32_t j_pick_hw_mask(uint32_t free_w17, int d, uint64_t *rng) {
    uint32_t m = 0u;
    int nf = __builtin_popcount(free_w17);
    if (d > nf) d = nf;
    if (nf == 0) return 0u;
    uint32_t bits[32]; int nb = 0;
    uint32_t tmp = free_w17;
    while (tmp) { int p = __builtin_ctz(tmp); bits[nb++] = 1u << p; tmp &= tmp - 1u; }
    int picked = 0;
    while (picked < d) {
        uint32_t bm = bits[lns_r32(rng) % (uint32_t)nb];
        if (!(m & bm)) { m |= bm; picked++; }
    }
    return m;
}

static void j_exec_w17_leaf(CloserCtx *C, JS1RunCfg *rc, uint32_t w17l, uint32_t el14) {
    uint32_t er14 = el14 + C->dE14;
    uint32_t w17r = w17l ^ H32;
    uint32_t a10l = el14 + C->c10L, a10r = er14 + C->c10R;
    uint32_t e13l = (g_JA->K_E13L0 - w17l) - ch32(C->EL16, C->EL15, el14);
    uint32_t e13r = (g_JA->K_E13R0 - w17r) - ch32(C->ER16, C->ER15, er14);
    uint32_t a9l  = C->K_A9L + e13l + maj32(C->A12L, C->A11L, a10l);
    uint32_t a9r  = C->K_A9R + e13r + maj32(C->A12R, C->A11R, a10r);
    uint32_t z31  = (a9r - a9l - C->dW16) & 0x7fffffffu;
    int m6 = s1d_decode_cone6(z31);
    if (m6 < 0) return;
    uint32_t u12l = C->K_U12L - ch32(C->EL15, el14, e13l);
    uint32_t u12r = C->K_U12R - ch32(C->ER15, er14, e13r);
    uint32_t dE12 = u12r - u12l - C->dW16;
    if (s1d_min_hw_delta(dE12) > C->max_he12) return;
    if (rc->cap_live_w17 && !js1_track_w17(rc, w17l)) return;
    uint32_t v8r  = C->K_V8R + u12r + maj32(C->A11R, a10r, a9r);
    uint32_t v8l  = v8r - C->dW16 - H32;
    uint32_t s1w17 = s1(w17l);
    C->W17L = w17l; C->W17R = w17r;
    C->dW12 = 0u - (s1(w17r) - s1w17);
    C->w12_zc_val = (~s1w17) & 0x00205000u;
    C->K_E13L = g_JA->K_E13L0 - w17l;
    C->K_E13R = g_JA->K_E13R0 - w17r;
    C->reroll_idx = rc->cap_live_w17 ? rc->rr_cur : 0;
    C->s1_leaves++;
    C->EL14 = el14; C->ER14 = er14;
    C->A10L = a10l; C->A10R = a10r;
    C->E13L = e13l; C->E13R = e13r;
    C->A9L  = a9l;  C->A9R  = a9r;
    C->U12L = u12l; C->U12R = u12r;
    C->V8R  = v8r;  C->V8L  = v8l;
    C->s0_a8_req = m6 & 7;
    C->s1_e8_req = (m6 >> 3) & 7;
    C->dA10 = a10r - a10l;
    C->dS0_A10 = S0(a10r) - S0(a10l);
    C->dS1_E14 = S1(er14) - S1(el14);
    C->RHS_D11 = 0u - (C->dE15 + C->dS0_A10 - C->dS1_E14);
    if (g_v84_coset_dedup && ((C->dW12 & 0xfffu) == 0u)) {
        uint64_t ckey = ((uint64_t)(uint32_t)(C->lns_idx & 0x3ff) << 44)
                      | ((uint64_t)C->EL14 << 12)
                      | (uint64_t)(C->W17L & 0xfffu);
        uint32_t cidx = (uint32_t)(v84_smix64(ckey) & 4095u);
        uint8_t cst = (C->v84_coset_key[cidx] == ckey) ? C->v84_coset_st[cidx] : 0u;
        if (cst == 1u) {
            C->v84_coset_dedup_kills++;
            return;
        }
        if (cst == 0u) {
            C->v84_coset_checks++;
            int ok11 = v84_s2_b11_feasible(C->V8L, C->U12L, C->U12R, C->A10L, C->A10R, C->A9L, C->A9R,
                                           C->EL14, C->ER14, C->E13L, C->E13R,
                                           C->RHS_D11, 0u - C->dS0_A10, C->require_odd_de11);
            C->v84_coset_key[cidx] = ckey;
            C->v84_coset_st[cidx] = ok11 ? 2u : 1u;
            if (!ok11) {
                C->v84_coset_dedup_kills++;
                return;
            }
        }
    }
    FUSE_PREP(C);
    dfs_w16l(C, 0, 0u, 0u, 0u, 0u, 1, 1, 1, 0, 0 FUSE_INIT_ARGS);
}

static void j_exec_single_w17_rec(CloserCtx *C, JS1RunCfg *rc, int b, int cid, uint32_t w17l, uint32_t e14l_acc) {
    if (check_stop(C) || C->s1_leaves >= C->lim_s1_leaves) return;
    C->s1_nodes++;
    if (b == 32) {
        j_exec_w17_leaf(C, rc, w17l, e14l_acc);
        return;
    }
    const JMinLayer *mc = &g_JA->M[b];
    int wb = (int)((w17l >> b) & 1u);
    int n0 = mc->nxt[cid][(wb << 1) | 0];
    int n1 = mc->nxt[cid][(wb << 1) | 1];
    if (n0 >= 0) {
        j_exec_single_w17_rec(C, rc, b + 1, n0, w17l, e14l_acc);
        if (check_stop(C) || C->s1_leaves >= C->lim_s1_leaves) return;
    }
    if (n1 >= 0) {
        j_exec_single_w17_rec(C, rc, b + 1, n1, w17l, e14l_acc | (1u << b));
    }
}

static void j_dfs_w17lns(CloserCtx *C, JS1RunCfg *rc, uint32_t free_w17) {
    uint64_t rng = 0x202612202bULL ^ ((uint64_t)rc->orig_w17l << 17) ^ (uint64_t)C->EL15 ^ ((uint64_t)C->ER15 << 32);
    uint64_t max_w = rc->max_live_w17;
    uint32_t ht_sz = 1024u;
    while ((uint64_t)ht_sz < max_w * 4ULL && ht_sz < (1u << 20)) ht_sz <<= 1;
    uint32_t ht_msk = ht_sz - 1u;
    uint32_t *ht = (uint32_t *)malloc((size_t)ht_sz * sizeof(uint32_t));
    uint8_t  *hu = (uint8_t *)calloc((size_t)ht_sz, 1);
    if (!ht || !hu) { free(ht); free(hu); j_dfs_exec(C, rc, 0, g_JA->min_init, 0u, 0u); return; }

    uint32_t pool[64]; double psc[64]; int npool = 0;
    double best_sc = 0.0;
    uint64_t tried = 0ULL;

    /* Helper macro to dedup, execute one alive W17L, and update elite pool */
    #define LNS_EVAL_ONE(WVAL) do {                                                                 \
        uint32_t _w = (WVAL);                                                                       \
        uint32_t _h = (uint32_t)(smix64((uint64_t)_w) & ht_msk);                                    \
        int _dup = 0;                                                                               \
        while (hu[_h]) { if (ht[_h] == _w) { _dup = 1; break; } _h = (_h + 1u) & ht_msk; }          \
        if (_dup) break;                                                                            \
        hu[_h] = 1; ht[_h] = _w;                                                                    \
        uint64_t _l10 = C->s1_leaves, _l20 = C->s2_leaves;                                          \
        uint64_t _s30 = C->s3_calls - C->s3_even_skip - C->s3_unsat;                                \
        int _odd0 = C->max_hw_e11_odd_seen;                                                         \
        int _w0 = C->wins;                                                                          \
        /* Temporarily pause rc->cap_live_w17 inside j_exec_w17_leaf so ALL E14L leaves of this _w run! */ \
        int _save_cap = rc->cap_live_w17; rc->cap_live_w17 = 0;                                     \
        rc->rr_cur = (int)rc->cur_uniq_w17;                                                         \
        j_exec_single_w17_rec(C, rc, 0, g_JA->min_init, _w, 0u);                                    \
        rc->cap_live_w17 = _save_cap;                                                               \
        tried++;                                                                                    \
        if (C->s1_leaves > _l10) {                                                                  \
            rc->cur_uniq_w17++;                                                                     \
            uint64_t _dl2 = C->s2_leaves - _l20;                                                    \
            uint64_t _ds3 = (C->s3_calls - C->s3_even_skip - C->s3_unsat) - _s30;                   \
            int _dodd = (C->max_hw_e11_odd_seen > _odd0) ? C->max_hw_e11_odd_seen : 0;              \
            double _sc = (double)_dl2 + 20.0 * (double)_ds3 + 10.0 * (double)_dodd + 1000.0 * (double)(C->wins - _w0); \
            if (_sc > best_sc) best_sc = _sc;                                                       \
            if (npool < 64) { pool[npool] = _w; psc[npool] = _sc; npool++; }                        \
            else {                                                                                  \
                int _wi = 0; for (int _i = 1; _i < 64; _i++) if (psc[_i] < psc[_wi]) _wi = _i;     \
                if (_sc > psc[_wi]) { pool[_wi] = _w; psc[_wi] = _sc; }                             \
            }                                                                                       \
        }                                                                                           \
    } while (0)

    if (j_is_w17_alive(rc->orig_w17l)) { C->w17_lns_seeds++; LNS_EVAL_ONE(rc->orig_w17l); }
    int seed_target = (int)((max_w < 64ULL) ? max_w : 64ULL);
    int seed_stall = 0;
    while (npool < seed_target && rc->cur_uniq_w17 < max_w && seed_stall < 1024 &&
           !check_stop(C) && C->s1_leaves < C->lim_s1_leaves) {
        uint64_t prev_t = tried;
        uint32_t _ws = j_sample_alive_w17(&rng);
        LNS_EVAL_ONE(_ws);
        if (tried == prev_t) seed_stall++; else { seed_stall = 0; C->w17_lns_seeds++; }
    }
    int dup_stall = 0;
    while (rc->cur_uniq_w17 < max_w && dup_stall < 4096 &&
           !check_stop(C) && C->s1_leaves < C->lim_s1_leaves) {
        uint32_t cand = 0u;
        int found = 0;
        /* Mutate 1..2 unlocked bits around elite pool (75% when hot, 50% while cold) */
        int use_mut = (npool > 0) && ((best_sc > 0.0) ? ((lns_r32(&rng) & 3u) != 0u) : ((lns_r32(&rng) & 1u) != 0u));
        if (use_mut) {
            int a = (int)(lns_r32(&rng) % (uint32_t)npool);
            int b = (int)(lns_r32(&rng) % (uint32_t)npool);
            int pi = (psc[a] >= psc[b]) ? a : b;
            for (int t = 0; t < 24; t++) {
                uint32_t w = pool[pi] ^ j_pick_hw_mask(free_w17, 1 + (int)(lns_r32(&rng) & 1u), &rng);
                if (!j_is_w17_alive(w)) continue;
                uint32_t h = (uint32_t)(smix64((uint64_t)w) & ht_msk);
                int dup = 0;
                while (hu[h]) { if (ht[h] == w) { dup = 1; break; } h = (h + 1u) & ht_msk; }
                if (!dup) { cand = w; found = 1; C->w17_lns_mut_ok++; break; }
            }
        }
        if (!found) {
            cand = j_sample_alive_w17(&rng);
            C->w17_lns_mut_fb++;
        }
        uint64_t prev_t = tried;
        LNS_EVAL_ONE(cand);
        if (tried == prev_t) dup_stall++; else dup_stall = 0;
    }
    #undef LNS_EVAL_ONE
    free(ht);
    free(hu);
}

static int run_cap_with_h90_joint_s1(CloserCtx *C, int do_e15_lns, int n_reroll_w17, uint32_t w17_lock_mask) {
    clock_gettime(CLOCK_MONOTONIC, &C->t_start);
    uint32_t orig_el15 = C->EL15, orig_er15 = C->ER15, orig_w17l = C->W17L;
    int exhaustive = g_exhaustive_w17 || (n_reroll_w17 < 0);
    /* If n_reroll_w17 == 0 and !exhaustive: run exact single orig_w17l (v6.5 parity on kat190324!) */
    uint32_t eff_lock = (!exhaustive && n_reroll_w17 == 0) ? 0x7fffffffu : (w17_lock_mask | H32);

    uint32_t free_w17_mask = (~eff_lock) & 0x7fffffffu;
    C->w17_space_p = (free_w17_mask == 0u) ? 1ULL : (1ULL << __builtin_popcount(free_w17_mask));
    C->w17_space_f = C->w17_space_p;

    uint32_t lns_mask = ~(C->EL17 ^ C->ER17) & ~(orig_el15 ^ orig_er15);
    int lns_bits[32], nlns = 0;
    if (do_e15_lns) {
        for (int b = 0; b < 32 && nlns < 5; b++) if ((lns_mask >> b) & 1u) lns_bits[nlns++] = b;
    }
    int n_lns_masks = 1 << nlns;
    /* Order E15 LNS masks by popcount (0, 1, 2, ...) so triage hits highest-yield masks first */
    int lns_order[32], n_ord = 0;
    for (int pc = 0; pc <= nlns; pc++) {
        for (int li = 0; li < n_lns_masks; li++) {
            if (__builtin_popcount((unsigned)li) == pc) lns_order[n_ord++] = li;
        }
    }

    static _Thread_local JS1RunCfg rc_buf;
    int cap_live = (!exhaustive && n_reroll_w17 > 0) ? 1 : 0;
    memset(&rc_buf, 0, sizeof(rc_buf));
    rc_buf.cap_live_w17 = cap_live;
    rc_buf.max_live_w17 = cap_live ? ((uint64_t)n_reroll_w17 + 1ULL) : 0ULL;
    rc_buf.orig_w17l = orig_w17l;

    g_js1_raw_nodes = 0; g_js1_live_nodes = 0; g_js1_mn_nodes = 0;
    g_js1_exact_pairs = 0; g_js1_build_ms = 0.0; g_js1_ovf = 0; g_js1_ran = 1;

    for (int oi = 0; oi < n_ord && !check_stop(C); oi++) {
        int li = lns_order[oi];
        if (cap_live && rc_buf.cur_uniq_w17 >= rc_buf.max_live_w17) break;
        C->lns_idx = li;
        uint32_t _fm = 0u;
        for (int j = 0; j < nlns; j++) if ((li >> j) & 1) _fm |= (1u << lns_bits[j]);
        uint32_t _nel15 = orig_el15 ^ _fm, _ner15 = orig_er15 ^ _fm;
        if ((_ner15 - _nel15) != (orig_er15 - orig_el15) ||
            (_nel15 ^ _ner15) != (orig_el15 ^ orig_er15)) {
            C->e15_lns_guard_skip++; continue;
        }
        C->EL15 = _nel15;
        C->ER15 = _ner15;
        C->W17L = orig_w17l;
        int rc_pre = s1_prelude(C);
        if (rc_pre < 0) return rc_pre;
        j_build(C, eff_lock);
        g_js1_raw_nodes   += (uint64_t)g_JA->raw_nodes;
        g_js1_live_nodes  += (uint64_t)g_JA->live_nodes;
        g_js1_mn_nodes    += (uint64_t)g_JA->mn_nodes;
        g_js1_exact_pairs += g_JA->total_pairs;
        g_js1_build_ms    += g_JA->build_ms;
        if (g_JA->overflow) {
            g_js1_ovf = 1;
            C->EL15 = orig_el15; C->ER15 = orig_er15; C->W17L = orig_w17l;
            if (!C->silent) fprintf(stderr, "WARN: Joint-S1 overflow on %s (li=%d), falling back to S46 v6.5 trie\n", C->tag, li);
            return run_cap_with_lns_joint(C, do_e15_lns, (n_reroll_w17 < 0) ? 1000000 : n_reroll_w17, w17_lock_mask);
        }
        if (g_JA->min_init >= 0) {
            if (g_w17_lns && cap_live && rc_buf.max_live_w17 <= 262144ULL && free_w17_mask != 0u) {
                j_dfs_w17lns(C, &rc_buf, free_w17_mask);
            } else {
                j_dfs_exec(C, &rc_buf, 0, g_JA->min_init, 0u, 0u);
            }
        }
    }
    C->uniq_w17 = cap_live ? rc_buf.cur_uniq_w17 : (eff_lock == 0x7fffffffu ? 1ULL : g_js1_exact_pairs);
    C->w17_phase1_done = C->uniq_w17;
    return C->wins;
}

/* ============================================================================
 * v7 ENGINE 2: H90 EXACT64_A8_FULL (~100 ms Goldmine Pre-Screen Oracle)
 *   NOTE: Exact for the 64 carry-free (xA10==2^k10, xE14==2^k14) sign vectors.
 *   Never drops out64 during default full close (--min-in64=0, default).
 *   Allocated lazily and freed at exit (0 B leak under LSan).
 * ============================================================================ */
#define PS_HT_SIZE (1u << 21)
#define PS_HT_MASK (PS_HT_SIZE - 1u)
#define PS_MAX_LIST 1048576

typedef struct {
    uint64_t keys[PS_HT_SIZE];
    uint64_t vals[PS_HT_SIZE];
    uint8_t  used[PS_HT_SIZE];
    uint64_t list[PS_MAX_LIST];
    int n, ovf;
} PSMap;

static _Thread_local PSMap *g_psM0 = NULL, *g_psM1 = NULL;

static void ps_free(void) {
    free(g_psM0); g_psM0 = NULL;
    free(g_psM1); g_psM1 = NULL;
    free(g_JA);   g_JA   = NULL;
}

static inline void ps_clear(PSMap *M) {
    for (int i = 0; i < M->n; i++) {
        uint32_t h = (uint32_t)(((M->list[i] * 0x9e3779b97f4a7c15ULL) >> 43) & PS_HT_MASK);
        while (M->used[h]) { M->used[h] = 0; h = (h + 1u) & PS_HT_MASK; }
    }
    M->n = 0; M->ovf = 0;
}
static inline void ps_add(PSMap *M, uint64_t k, uint64_t v) {
    uint32_t h = (uint32_t)(((k * 0x9e3779b97f4a7c15ULL) >> 43) & PS_HT_MASK);
    while (M->used[h]) {
        if (M->keys[h] == k) { M->vals[h] += v; return; }
        h = (h + 1u) & PS_HT_MASK;
    }
    M->used[h] = 1; M->keys[h] = k; M->vals[h] = v;
    if (M->n < PS_MAX_LIST) M->list[M->n++] = k;
    else M->ovf = 1;
}
static inline uint64_t ps_get(const PSMap *M, uint64_t k) {
    uint32_t h = (uint32_t)(((k * 0x9e3779b97f4a7c15ULL) >> 43) & PS_HT_MASK);
    while (M->used[h]) {
        if (M->keys[h] == k) return M->vals[h];
        h = (h + 1u) & PS_HT_MASK;
    }
    return 0ULL;
}
static inline uint64_t ps_pack(
    int ce14, int ca10l, int ca10r, int ce13l, int ce13r,
    int ca9l, int ca9r, int lc, int cu12l, int cu12r, int cv8r, int cv8l,
    int ca8l, int ce12l, int ce12r, int cd11, int he12,
    int p16, int pw17, int pa8, int pm10, int pm14, int c9, int c18, uint64_t a1019
) {
    return (uint64_t)ce14
        | ((uint64_t)ca10l << 1)  | ((uint64_t)ca10r << 2)
        | ((uint64_t)ce13l << 3)  | ((uint64_t)ce13r << 5)
        | ((uint64_t)ca9l  << 7)  | ((uint64_t)ca9r  << 9)
        | ((uint64_t)(lc + 2) << 11)
        | ((uint64_t)cu12l << 13) | ((uint64_t)cu12r << 14)
        | ((uint64_t)cv8r  << 15) | ((uint64_t)cv8l  << 17)
        | ((uint64_t)ca8l  << 19)
        | ((uint64_t)ce12l << 21) | ((uint64_t)ce12r << 22)
        | ((uint64_t)(cd11 + 2) << 23)
        | ((uint64_t)he12  << 26)
        | ((uint64_t)p16   << 31)
        | ((uint64_t)pw17  << 34)
        | ((uint64_t)pa8   << 37)
        | ((uint64_t)pm10  << 39)
        | ((uint64_t)pm14  << 42)
        | ((uint64_t)c9    << 45)
        | ((uint64_t)c18   << 46)
        | (a1019 << 47);
}

static uint64_t run_exact64_prescreen(CloserCtx *C, uint32_t w17_lock_mask, int *out_ovf, double *out_ms, int *out_mst) {
    double t0 = (double)now_ns() * 1e-6;
    *out_ovf = 0; *out_mst = 0;
    if (!g_psM0) g_psM0 = (PSMap *)calloc(1, sizeof(PSMap));
    if (!g_psM1) g_psM1 = (PSMap *)calloc(1, sizeof(PSMap));
    if (!g_psM0 || !g_psM1) { fprintf(stderr, "FATAL: OOM allocating PSMap\n"); exit(7); }

    if (s1_prelude(C) < 0) { *out_ms = (double)now_ns() * 1e-6 - t0; return 0ULL; }
    uint32_t dA10 = C->dE14 + (C->c10R - C->c10L);
    if (dA10 == 0u || C->dE14 == 0u) { *out_ms = (double)now_ns() * 1e-6 - t0; return 0ULL; }
    int k10 = __builtin_ctz(dA10);
    int k14 = __builtin_ctz(C->dE14);
    uint32_t m10 = 1u << k10, m14 = 1u << k14;
    if ((dA10 != m10 && dA10 != (0u - m10)) || (C->dE14 != m14 && C->dE14 != (0u - m14))) {
        *out_ms = (double)now_ns() * 1e-6 - t0;
        return 0ULL;
    }

    int r10[3] = {(k10 - 2) & 31, (k10 - 13) & 31, (k10 - 22) & 31};
    int r14[3] = {(k14 - 6) & 31, (k14 - 11) & 31, (k14 - 25) & 31};
    uint32_t tap10[32] = {0}, tap14[32] = {0};
    int close10[3] = {0,0,0}, close14[3] = {0,0,0};
    for (int j = 0; j < 3; j++) {
        int a[3] = {(r10[j]+2)&31, (r10[j]+13)&31, (r10[j]+22)&31};
        int mx = a[0]; if (a[1]>mx) mx=a[1]; if (a[2]>mx) mx=a[2]; close10[j] = mx;
        for (int t = 0; t < 3; t++) tap10[a[t]] |= (1u << j);
        int e[3] = {(r14[j]+6)&31, (r14[j]+11)&31, (r14[j]+25)&31};
        mx = e[0]; if (e[1]>mx) mx=e[1]; if (e[2]>mx) mx=e[2]; close14[j] = mx;
        for (int t = 0; t < 3; t++) tap14[e[t]] |= (1u << j);
    }
    int a10_need_k10 = (dA10 == m10) ? 0 : 1;
    int e14_need_k14 = (C->dE14 == m14) ? 0 : 1;
    uint32_t s0w17 = s0(C->W17L);
    int w31 = (int)((C->W17L >> 31) & 1u);
    int s0_req[3];
    s0_req[0] = (int)((s0w17 >> 13) & 1u) ^ w31;
    s0_req[1] = (int)((s0w17 >> 24) & 1u) ^ w31;
    s0_req[2] = (int)((s0w17 >> 28) & 1u) ^ w31;
    uint32_t K_E13L0 = C->K_E13L + C->W17L;
    uint32_t K_E13R0 = C->K_E13R + (C->W17L ^ H32);
    int s0_w16_t17 = 1 ^ (int)((C->w16_fix_val >> 24) & 1u);
    int s0_w16_t25 = 0 ^ (int)((C->w16_fix_val >> 28) & 1u);
    int s0_w16_t27 = 1 ^ (int)((C->w16_fix_val >> 13) & 1u);
    int req_odd = C->require_odd_de11;
    int max_he = C->max_he12;
    if (max_he > 31) max_he = 31;

    uint64_t total = 0ULL;
    int max_st = 0, ovf = 0;
    for (int m_s0 = 0; m_s0 < 8 && !ovf; m_s0++) {
        uint32_t dS0 = 0u;
        for (int j = 0; j < 3; j++) dS0 += ((m_s0 >> j) & 1) ? (0u - (1u << r10[j])) : (1u << r10[j]);
        int odd_need = 1 ^ (int)(dS0 & 1u);
        for (int m_s1 = 0; m_s1 < 8 && !ovf; m_s1++) {
            uint32_t dS1 = 0u;
            for (int j = 0; j < 3; j++) dS1 += ((m_s1 >> j) & 1) ? (0u - (1u << r14[j])) : (1u << r14[j]);
            uint32_t RHS_D11 = 0u - (C->dE15 + dS0 - dS1);
            PSMap *cur = g_psM0, *nxt = g_psM1;
            ps_clear(cur);
            ps_add(cur, ps_pack(0,0,0, 2,2, 0,0, 0, 1,1, 0,0, 2,1,1, 0, 0, 0,0,0,0,0,0,0, 0ULL), 1ULL);
            for (int b = 0; b < 32 && cur->n > 0; b++) {
                ps_clear(nxt);
                int locked = (int)((w17_lock_mask >> b) & 1u) || (b == 31);
                int w_lo = locked ? (int)((C->W17L >> b) & 1u) : 0;
                int w_hi = locked ? w_lo : 1;
                int is_fix16 = (b == 13 || b == 24 || b == 28);
                int w16_lo = is_fix16 ? (int)((C->w16_fix_val >> b) & 1u) : 0;
                int w16_hi = is_fix16 ? w16_lo : 1;
                int e16lb = (int)((C->EL16 >> b) & 1u), e16rb = (int)((C->ER16 >> b) & 1u);
                int e15lb = (int)((C->EL15 >> b) & 1u), e15rb = (int)((C->ER15 >> b) & 1u);
                int a12lb = (int)((C->A12L >> b) & 1u), a12rb = (int)((C->A12R >> b) & 1u);
                int a11lb = (int)((C->A11L >> b) & 1u), a11rb = (int)((C->A11R >> b) & 1u);
                int dw16b = (int)((C->dW16 >> b) & 1u);
                int is_cone = (b < 31) && ((CONE6_MASK >> b) & 1u);
                int rhs11b = (int)((RHS_D11 >> b) & 1u);
                uint32_t t10 = tap10[b], t14 = tap14[b];

                for (int i = 0; i < cur->n; i++) {
                    uint64_t st = cur->list[i];
                    uint64_t cnt = ps_get(cur, st);
                    int ce14  = (int)(st & 1u);
                    int ca10l = (int)((st >> 1) & 1u), ca10r = (int)((st >> 2) & 1u);
                    int ce13l = (int)((st >> 3) & 3u), ce13r = (int)((st >> 5) & 3u);
                    int ca9l  = (int)((st >> 7) & 3u), ca9r  = (int)((st >> 9) & 3u);
                    int lc    = (int)((st >> 11) & 3u) - 2;
                    int cu12l = (int)((st >> 13) & 1u), cu12r = (int)((st >> 14) & 1u);
                    int cv8r  = (int)((st >> 15) & 3u), cv8l  = (int)((st >> 17) & 3u);
                    int ca8l  = (int)((st >> 19) & 3u);
                    int ce12l = (int)((st >> 21) & 1u), ce12r = (int)((st >> 22) & 1u);
                    int cd11  = (int)((st >> 23) & 7u) - 2;
                    int he12  = (int)((st >> 26) & 31u);
                    int p16   = (int)((st >> 31) & 7u);
                    int pw17  = (int)((st >> 34) & 7u);
                    int pa8   = (int)((st >> 37) & 3u);
                    int pm10  = (int)((st >> 39) & 7u);
                    int pm14  = (int)((st >> 42) & 7u);
                    int c9    = (int)((st >> 45) & 1u);
                    int c18   = (int)((st >> 46) & 1u);
                    uint64_t a1019_in = (st >> 47) & 1ULL;

                    for (int wb = w_lo; wb <= w_hi; wb++) {
                        int npw17 = pw17;
                        if (b == 3)  npw17 ^= (wb << 2);
                        else if (b == 10) npw17 ^= (wb << 1);
                        else if (b == 14) { if (((npw17 >> 2) & 1) != (wb ^ s0_req[2])) continue; npw17 &= ~4; }
                        else if (b == 16) npw17 ^= wb;
                        else if (b == 20) { if ((npw17 & 1) != (wb ^ s0_req[0])) continue; npw17 &= ~1; }
                        else if (b == 27) { if (((npw17 >> 1) & 1) != (wb ^ s0_req[1])) continue; npw17 &= ~2; }
                        int w17rb = wb ^ (b == 31 ? 1 : 0);

                        for (int e14lb = 0; e14lb < 2; e14lb++) {
                            int se = e14lb + (int)((C->dE14 >> b) & 1u) + ce14;
                            int e14rb = se & 1, nce14 = se >> 1;
                            if ((e14lb ^ e14rb) != (int)((m14 >> b) & 1u)) continue;
                            if (b == k14 && e14lb != e14_need_k14) continue;
                            int npm14 = e14lb ? (pm14 ^ (int)t14) : pm14;
                            int ok14 = 1;
                            for (int j = 0; j < 3; j++) if (b == close14[j]) {
                                if (((npm14 >> j) & 1) != ((m_s1 >> j) & 1)) { ok14 = 0; break; }
                                npm14 &= ~(1 << j);
                            }
                            if (!ok14) continue;

                            int sl = e14lb + (int)((C->c10L >> b) & 1u) + ca10l;
                            int a10lb = sl & 1, nca10l = sl >> 1;
                            int sr = e14rb + (int)((C->c10R >> b) & 1u) + ca10r;
                            int a10rb = sr & 1, nca10r = sr >> 1;
                            if ((a10lb ^ a10rb) != (int)((m10 >> b) & 1u)) continue;
                            if (b == k10 && a10lb != a10_need_k10) continue;
                            int npm10 = a10lb ? (pm10 ^ (int)t10) : pm10;
                            int ok10 = 1;
                            for (int j = 0; j < 3; j++) if (b == close10[j]) {
                                if (((npm10 >> j) & 1) != ((m_s0 >> j) & 1)) { ok10 = 0; break; }
                                npm10 &= ~(1 << j);
                            }
                            if (!ok10) continue;

                            int chl16 = e16lb ? e15lb : e14lb, chr16 = e16rb ? e15rb : e14rb;
                            int se13l = (int)((K_E13L0 >> b) & 1u) + (1 - wb) + (1 - chl16) + ce13l;
                            int e13lb = se13l & 1, nce13l = se13l >> 1;
                            int se13r = (int)((K_E13R0 >> b) & 1u) + (1 - w17rb) + (1 - chr16) + ce13r;
                            int e13rb = se13r & 1, nce13r = se13r >> 1;
                            int mjl12 = (a12lb & a11lb) | ((a12lb | a11lb) & a10lb);
                            int mjr12 = (a12rb & a11rb) | ((a12rb | a11rb) & a10rb);
                            int sa9l = (int)((C->K_A9L >> b) & 1u) + e13lb + mjl12 + ca9l;
                            int a9lb = sa9l & 1, nca9l = sa9l >> 1;
                            int sa9r = (int)((C->K_A9R >> b) & 1u) + e13rb + mjr12 + ca9r;
                            int a9rb = sa9r & 1, nca9r = sa9r >> 1;
                            int sc = a9rb - a9lb - dw16b + lc;
                            if (b < 31 && is_cone && !(sc & 1)) continue;
                            if (b < 31 && !is_cone && (sc & 1)) continue;

                            int chl15 = e15lb ? e14lb : e13lb, chr15 = e15rb ? e14rb : e13rb;
                            int su12l = (int)((C->K_U12L >> b) & 1u) + (1 - chl15) + cu12l;
                            int u12lb = su12l & 1, ncu12l = su12l >> 1;
                            int su12r = (int)((C->K_U12R >> b) & 1u) + (1 - chr15) + cu12r;
                            int u12rb = su12r & 1, ncu12r = su12r >> 1;
                            int mjl11 = (a11lb & a10lb) | ((a11lb | a10lb) & a9lb);
                            int mjr11 = (a11rb & a10rb) | ((a11rb | a10rb) & a9rb);
                            int svl = (int)((C->K_V8L_adj >> b) & 1u) + u12lb + mjl11 + cv8l;
                            int svr = (int)((C->K_V8R >> b) & 1u) + u12rb + mjr11 + cv8r;
                            if ((svl & 1) != (svr & 1)) continue;
                            int v8lb = svl & 1, ncv8l = svl >> 1, ncv8r = svr >> 1;

                            for (int w16l = w16_lo; w16l <= w16_hi; w16l++) {
                                int np16 = p16;
                                if (b == 0) np16 ^= (w16l << 1);
                                else if (b == 2) np16 ^= (w16l << 2);
                                else if (b == 3) np16 ^= w16l;
                                else if (b == 11) { if (((np16 >> 1) & 1) != (w16l ^ s0_w16_t25)) continue; np16 &= ~2; }
                                else if (b == 20) { if ((np16 & 1) != (w16l ^ s0_w16_t17)) continue; np16 &= ~1; }
                                else if (b == 30) { if (((np16 >> 2) & 1) != (w16l ^ s0_w16_t27)) continue; np16 &= ~4; }
                                int w16r = w16l ^ is_fix16;
                                int sa8 = v8lb + (1 - w16l) + (1 - dw16b) + (b == 31 ? 1 : 0) + ca8l;
                                int a8lb = sa8 & 1, nca8l = sa8 >> 1;
                                int a8rb = a8lb ^ (b == 31 ? 1 : 0);
                                if (b == 31 && a8lb != c9) continue;
                                int se12l = u12lb + (1 - w16l) + ce12l, e12lb = se12l & 1, nce12l = se12l >> 1;
                                int se12r = u12rb + (1 - w16r) + ce12r, e12rb = se12r & 1, nce12r = se12r >> 1;
                                int nhe = he12 + (e12lb ^ e12rb);
                                if (nhe > max_he) continue;
                                int mj11l = (a10lb & a9lb) | ((a10lb | a9lb) & a8lb);
                                int mj11r = (a10rb & a9rb) | ((a10rb | a9rb) & a8rb);
                                if (req_odd && b == 0 && (mj11l ^ mj11r) != odd_need) continue;
                                int sd = (mj11r - mj11l) - ((e14rb ? e13rb : e12rb) - (e14lb ? e13lb : e12lb)) - rhs11b + cd11;
                                if (sd & 1) continue;
                                int ncd11 = ((sd + 8) >> 1) - 4;
                                if (ncd11 < -2 || ncd11 > 2) continue;

                                int npa8 = pa8, nc9 = c9, nc18 = c18;
                                if (b == 8 || b == 20) npa8 ^= a8lb;
                                else if (b == 11 || b == 22) npa8 ^= (a8lb << 1);
                                else if (b == 10 || b == 19) npa8 ^= (a8lb | (a8lb << 1));
                                uint64_t a1019 = a1019_in ^ ((b == 10 || b == 19) ? (uint64_t)a8lb : 0ULL);

                                if (b < 31 && is_cone) {
                                    for (int cs = -1; cs <= 1; cs += 2) {
                                        int cb = (cs == -1) ? 1 : 0;
                                        int t_c9 = nc9, t_c18 = nc18, t_pa8 = npa8;
                                        if (b == 9) t_c9 = cb;
                                        else if (b == 18) t_c18 = cb;
                                        else if (b == 29) {
                                            if ((t_pa8 & 1) != (t_c18 ^ cb)) continue;
                                            if (((t_pa8 >> 1) & 1) != (t_c9 ^ cb)) continue;
                                            t_c9 = cb ^ (int)a1019_in;
                                            t_c18 = 0; t_pa8 = 0;
                                        }
                                        int nlc = ((sc - cs + 8) >> 1) - 4;
                                        if (nlc >= -2 && nlc <= 1) {
                                            ps_add(nxt, ps_pack(nce14,nca10l,nca10r,nce13l,nce13r,nca9l,nca9r,nlc,ncu12l,ncu12r,ncv8r,ncv8l,nca8l,nce12l,nce12r,ncd11,nhe,np16,npw17,t_pa8,npm10,npm14,t_c9,t_c18,a1019), cnt);
                                        }
                                    }
                                } else {
                                    int nlc = (b < 31) ? (((sc + 8) >> 1) - 4) : 0;
                                    if (nlc >= -2 && nlc <= 1) {
                                        ps_add(nxt, ps_pack(nce14,nca10l,nca10r,nce13l,nce13r,nca9l,nca9r,nlc,ncu12l,ncu12r,ncv8r,ncv8l,nca8l,nce12l,nce12r,ncd11,nhe,np16,npw17,npa8,npm10,npm14,nc9,nc18,a1019), cnt);
                                    }
                                }
                            }
                        }
                    }
                }
                PSMap *t = cur; cur = nxt; nxt = t;
                if (cur->n > max_st) max_st = cur->n;
                if (cur->ovf) { ovf = 1; break; }
            }
            if (!ovf && cur->n > 0) {
                for (int i = 0; i < cur->n; i++) total += ps_get(cur, cur->list[i]);
            }
        }
    }
    *out_ovf = ovf; *out_ms = (double)now_ns() * 1e-6 - t0; *out_mst = max_st;
    return total;
}

static int run_cap_with_lns(CloserCtx *C, int do_e15_lns, int n_reroll_w17, uint32_t w17_lock_mask) {
    g_js1_ran = 0;
    if (g_prescreen_only || g_min_in64 > 0ULL) {
        int ps_ovf = 0, ps_mst = 0;
        double ps_ms = 0.0;
        uint64_t in64 = run_exact64_prescreen(C, w17_lock_mask, &ps_ovf, &ps_ms, &ps_mst);
        int skip = (!g_prescreen_only && !ps_ovf && in64 < g_min_in64) ? 1 : 0;
        printf("PRESCREEN_V7 in64=%llu ms=%.3f tag=%s max_st=%d ovf=%d skip=%d\n",
               (unsigned long long)in64, ps_ms, C->tag ? C->tag : "cap", ps_mst, ps_ovf, skip);
        fflush(stdout);
        if (g_prescreen_only || skip) {
            clock_gettime(CLOCK_MONOTONIC, &C->t_start);
            return 0;
        }
    }
    if (g_joint_s1) return run_cap_with_h90_joint_s1(C, do_e15_lns, n_reroll_w17, w17_lock_mask);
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
    printf("V7P1_W61_DIAG tag=%s s5_lo_ctz_kill=%llu s6_lo_ctz_kill=%llu e15_lns_guard_skip=%llu w61b_fail=%llu w61b_dw9_32_ok=%llu "
           "mc_de9(le12=%llu,ge13=%llu) mc_xe10(le12=%llu,ge13=%llu) mc_xe9(le12=%llu,ge13=%llu) mc_s12(le12=%llu,ge13=%llu) "
           "w17_lns=%d w17_lns_seeds=%llu w17_lns_mut_ok=%llu w17_lns_mut_fb=%llu\n",
           C->tag, (unsigned long long)C->s5_lo_ctz_kill, (unsigned long long)C->s6_lo_ctz_kill,
           (unsigned long long)C->e15_lns_guard_skip, (unsigned long long)C->w61b_fail, (unsigned long long)C->w61b_dw9_32_ok,
           (unsigned long long)C->mc_de9_le12, (unsigned long long)C->mc_de9_ge13,
           (unsigned long long)C->mc_xe10_le12, (unsigned long long)C->mc_xe10_ge13,
           (unsigned long long)C->mc_xe9_le12, (unsigned long long)C->mc_xe9_ge13,
           (unsigned long long)C->mc_s12_le12, (unsigned long long)C->mc_s12_ge13,
           g_w17_lns, (unsigned long long)C->w17_lns_seeds, (unsigned long long)C->w17_lns_mut_ok, (unsigned long long)C->w17_lns_mut_fb);
    if (g_js1_ran) {
        printf("JOINT_S1_DIAG tag=%s joint_s1=1 exh=%d build_ms=%.3f raw_nodes=%llu live_nodes=%llu mn_nodes=%llu exact_all_pairs=%llu ovf=%d\n",
               C->tag, g_exhaustive_w17, g_js1_build_ms,
               (unsigned long long)g_js1_raw_nodes, (unsigned long long)g_js1_live_nodes,
               (unsigned long long)g_js1_mn_nodes, (unsigned long long)g_js1_exact_pairs, g_js1_ovf);
    }
    printf("JOINT_E8_DIAG tag=%s joint_e8=%d prefer_pos21=%d j8_calls=%llu j8_pass=%llu j8_e8_checked=%llu j8_ds0_hits=%llu avg_p_e7=%.6f eq_d27z=%.1f pos21_s6=%llu neg21_s6=%llu pos21_wins=%llu neg21_wins=%llu\n",
           C->tag, g_joint_e8, g_prefer_pos21,
           (unsigned long long)C->j8_calls, (unsigned long long)C->j8_pass,
           (unsigned long long)C->j8_e8_checked, (unsigned long long)C->j8_ds0_hits,
           C->j8_calls ? C->j8_sum_p_e7 / (double)C->j8_calls : 0.0, C->j8_sum_eq_d27z,
           (unsigned long long)C->j8_pos21_s6, (unsigned long long)C->j8_neg21_s6,
           (unsigned long long)C->j8_pos21_wins, (unsigned long long)C->j8_neg21_wins);
    printf("W64_AUDIT_DIAG tag=%s require_full39=%d prefer_s14_neg_s12=%d xor4_s6=%llu nxor4_s6=%llu xor4_wins=%llu nxor4_wins=%llu e12_00_min=%d e12_00_max=%d e12_00_lt14_wins=%llu hw_a10_min=%d hw_a10_max=%d dw12_fail=%llu dw31_32_fail=%llu full39_rejected=%llu dp12_ht_collisions=%llu dp12_ht_full=%llu\n",
           C->tag, g_require_full39, g_prefer_s14_neg_s12,
           (unsigned long long)C->w64_xor4_s6, (unsigned long long)C->w64_nxor4_s6,
           (unsigned long long)C->w64_xor4_wins, (unsigned long long)C->w64_nxor4_wins,
           C->w64_e12_00_min, C->w64_e12_00_max, (unsigned long long)C->w64_e12_00_lt14_wins,
           C->w64_hw_a10_min, C->w64_hw_a10_max,
           (unsigned long long)C->w64_dw12_fail, (unsigned long long)C->w64_dw31_32_fail,
           (unsigned long long)C->w64_full39_rejected,
           (unsigned long long)C->w64_dp12_ht_collisions, (unsigned long long)C->w64_dp12_ht_full);
    printf("CARW24_W11_DIAG tag=%s allow_carried_w24_w11=%d full39_t1=%d full39_keepw11_carw24=%d full39_carw11_t1=%d full39_carw11_carw24=%d full39_fail=%d\n",
           C->tag, C->allow_carried_w24_w11, C->full39_t1, C->full39_keepw11_carw24,
           C->full39_carw11_t1, C->full39_carw11_carw24, C->full39_fail);
    printf("VOLTRON_DIAG tag=%s ok26=%d f3=%d f2ac=%d gapjump=%d mitm4=%d mitm4_d12_nz=%d "
           "ok26_dw11_calls=%llu ok26_dw11_kills=%llu ok26_w11_chk=%llu ok26_w11_dead=%llu "
           "f3_calls=%llu f3_kills=%llu f3_ms=%.4f "
           "f2acm9_calls=%llu f2acm9_kills=%llu f2u2_calls=%llu f2u2_kills=%llu f2ac_ms=%.4f "
           "f1_checks=%llu f1_kills=%llu gapjump_checks=%llu gapjump_kills=%llu "
           "mitm4_calls=%llu mitm4_pass=%llu mitm4_e8_chk=%llu mitm4_ms=%.4f mitm4_us_per_s6=%.4f "
           "mitm4_d12_z=%llu mitm4_d12_nz_hits=%llu mitm4_xw_uniq=%llu "
           "f3ac=%d f3ac_calls=%llu f3ac_kills=%llu f3ac_ms=%.4f "
           "zeff=%d zeff_calls=%llu zeff_kills=%llu\n",
           C->tag, g_ok26_screen, g_f3_r13, g_f2_ac, g_gapjump, g_mitm4, g_mitm4_d12_nonzero,
           (unsigned long long)C->ok26_dw11_calls, (unsigned long long)C->ok26_dw11_kills,
           (unsigned long long)C->ok26_w11_chk, (unsigned long long)C->ok26_w11_dead,
           (unsigned long long)C->f3_calls, (unsigned long long)C->f3_kills, (double)C->f3_ns * 1e-6,
           (unsigned long long)C->f2acm9_calls, (unsigned long long)C->f2acm9_kills,
           (unsigned long long)C->f2u2_calls, (unsigned long long)C->f2u2_kills, (double)C->f2ac_ns * 1e-6,
           (unsigned long long)C->f1_checks, (unsigned long long)C->f1_kills,
           (unsigned long long)C->gapjump_checks, (unsigned long long)C->gapjump_kills,
           (unsigned long long)C->mitm4_calls, (unsigned long long)C->mitm4_pass,
           (unsigned long long)C->mitm4_e8_checked, (double)C->mitm4_ns * 1e-6,
           C->mitm4_calls ? ((double)C->mitm4_ns * 1e-3 / (double)C->mitm4_calls) : 0.0,
           (unsigned long long)C->mitm4_d12_z_hits, (unsigned long long)C->mitm4_d12_nz_hits,
           (unsigned long long)C->mitm4_xw_uniq_total,
           g_f3_ac_r11_b31, (unsigned long long)C->f3ac_calls, (unsigned long long)C->f3ac_kills,
           (double)C->f3ac_ns * 1e-6,
           g_zeff_screen, (unsigned long long)C->zeff_calls, (unsigned long long)C->zeff_kills);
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
__attribute__((unused)) static void closer_v7p5_unused_refs(void) {
    (void)&print_summary;
    (void)&run_tpu_direct_candidate;
    (void)&ps_free;
    (void)g_allow_carried_w24_w11;
}

static pthread_once_t g_closer_v7p5_once = PTHREAD_ONCE_INIT;
static int g_closer_v7p5_init_rc = 0;

static void closer_v7p5_do_init_once(void) {
    v75_init_luts();
    v76_init_dp8_luts();
    init_tables();
    s1d_tables_init();
#if USE_S3_R8_LUT
    s3_init_luts();
#endif
    init_w24_table();
    g_closer_v7p5_init_rc = 0;
}

static uint64_t v76_xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

int closer_v7p6_selftest(void) {
    if (closer_v7p5_lib_init() != 0) return -1;
    uint64_t rng = 0x20261221cafebabeULL;
    /* 1. Soundness (0-FN) on 200,000 random valid (E11,E10,E9,E8) tuples across b0, ctz, zeff, dp8_ref, dp8_fast, LUT_S5_FWD. */
    for (int i = 0; i < 200000; i++) {
        uint32_t el11 = (uint32_t)v76_xorshift64(&rng);
        uint32_t er11 = (uint32_t)v76_xorshift64(&rng);
        uint32_t el10 = (uint32_t)v76_xorshift64(&rng);
        uint32_t er10 = (uint32_t)v76_xorshift64(&rng);
        uint32_t e9l  = (uint32_t)v76_xorshift64(&rng);
        uint32_t e9r  = (uint32_t)v76_xorshift64(&rng);
        uint32_t e8l  = (uint32_t)v76_xorshift64(&rng);
        uint32_t e8r  = e8l ^ H32;
        uint32_t T    = (i & 3) ? 0u : (uint32_t)v76_xorshift64(&rng);
        /* Inject low-bit ctz patterns on half of trials. */
        if (i & 1) {
            int c = i & 7;
            uint32_t m = (c == 0) ? 0u : ((1u << (unsigned)c) - 1u);
            er10 = (er10 & ~m) | (el10 & m);
            er11 = (er11 & ~m) | (el11 & m);
            e9r  = (e9r & ~m) | (e9l & m);
        }
        uint32_t dE9 = e9r - e9l;
        uint32_t rhs12 = ch32(er11, er10, e9r) - ch32(el11, el10, e9l);
        uint32_t rhs11_dch = ch32(er10, e9r, e8r) - ch32(el10, e9l, e8l);
        uint32_t rhs11 = rhs11_dch + T;
        int c9 = (int)v76_ctz32_inline(dE9);
        if (!v76_b0_parity_ok_inline(el10, er10, dE9, rhs11_dch)) return 1;
        if (!v76_ctz_prefix_ok_inline(el10 ^ er10, c9, rhs11_dch)) return 2;
        if (!v76_zeff_screen_inline(el10, er10, c9, rhs11_dch)) return 3;
        if (!v76_r12_r11_dp8_ref_inline(el11, er11, el10, er10, rhs12, rhs11, dE9, T)) return 4;
        if (!v76_r12_r11_dp8_fast_inline(el11, er11, el10, er10, rhs12, rhs11, dE9, T)) return 5;
        if (T == 0u && !closer_v7p6_check_lut_s5_fwd(el11, er11, el10, er10, rhs12, rhs11, dE9)) return 6;
    }
    /* 2. Exact equivalence between dp8_fast, dp8_ref, and LUT_S5_FWD on 200,000 arbitrary queries. */
    for (int i = 0; i < 200000; i++) {
        uint32_t el11 = (uint32_t)v76_xorshift64(&rng);
        uint32_t er11 = (uint32_t)v76_xorshift64(&rng);
        uint32_t el10 = (uint32_t)v76_xorshift64(&rng);
        uint32_t er10 = (uint32_t)v76_xorshift64(&rng);
        uint32_t rhs12 = (uint32_t)v76_xorshift64(&rng);
        uint32_t rhs11 = (uint32_t)v76_xorshift64(&rng);
        uint32_t dE9   = (uint32_t)v76_xorshift64(&rng);
        uint32_t T     = (i & 1) ? 0u : (uint32_t)v76_xorshift64(&rng);
        if ((i & 7) == 0) dE9 = 0u;
        if ((i & 7) == 1) dE9 = H32;
        if ((i & 7) == 2) { el10 &= ~0x3fu; er10 = el10; }
        int r_ref  = v76_r12_r11_dp8_ref_inline(el11, er11, el10, er10, rhs12, rhs11, dE9, T);
        int r_fast = v76_r12_r11_dp8_fast_inline(el11, er11, el10, er10, rhs12, rhs11, dE9, T);
        if (r_ref != r_fast) return 7;
        if (T == 0u) {
            int r_s5 = closer_v7p6_check_lut_s5_fwd(el11, er11, el10, er10, rhs12, rhs11, dE9);
            if (r_ref != r_s5) return 8;
        }
        /* Whenever dp8 passes at T==0, b0, ctz_prefix, and zeff MUST also pass (0-FN chain consistency). */
        if (T == 0u && r_fast) {
            int c9 = (int)v76_ctz32_inline(dE9);
            if (!v76_b0_parity_ok_inline(el10, er10, dE9, rhs11)) return 9;
            if (!v76_ctz_prefix_ok_inline(el10 ^ er10, c9, rhs11)) return 10;
            if (!v76_zeff_screen_inline(el10, er10, c9, rhs11)) return 11;
        }
    }
    /* 3. Verify portable ctz32 and popcount32 against brute-force bit loops on edge cases + 10k random. */
    uint32_t edges[10] = {0u, 1u, 2u, 3u, 0x80000000u, 0xffffffffu, 0x00010000u, 0x01000000u, 0x55555555u, 0xaaaaaaaau};
    for (int i = 0; i < 10010; i++) {
        uint32_t x = (i < 10) ? edges[i] : (uint32_t)v76_xorshift64(&rng);
        uint32_t bc = 0u, bp = 0u;
        if (x == 0u) bc = 32u;
        else { while (((x >> bc) & 1u) == 0u) bc++; }
        for (int b = 0; b < 32; b++) bp += (x >> (unsigned)b) & 1u;
        if (v76_ctz32_inline(x) != bc) return 12;
        if (v76_popcount32_inline(x) != bp) return 13;
    }
    return 0;
}


int v77_r10_dp64_gate(uint32_t el11, uint32_t er11, uint32_t el10, uint32_t er10,
                      uint32_t rhs12, uint32_t rhs11, uint32_t dE9_full, uint32_t dE10,
                      uint32_t d12_residual, int use_pre4, int dch_enum_lim) {
    /* Fail-open guard: strictly gated on d12_residual == 0u && ctz(dE9) >= 6u. */
    if (d12_residual != 0u) return 1;
    if (r10d_ctz32(dE9_full) < 6u) return 1;
    if (use_pre4 && !r10_c9_dp64(el11, er11, el10, er10, rhs12, dE9_full, dE10)) return 0;
    if (!r10_r11_c9_dp64(el11, er11, el10, er10, rhs12, rhs11, dE9_full, dE10)) return 0;
    if (dch_enum_lim > 0 &&
        !r10_dch_enum_only(el11, er11, el10, er10, rhs12, dE9_full, dE10, dch_enum_lim)) return 0;
    return 1;
}

static int v77_dch10_b31_ref_bruteforce(uint32_t e9l, uint32_t e9r, uint32_t rem) {
    /* Exact 2-state carry automaton checking all 4 bit-31 cases explicitly. */
    uint32_t dp = 2u; /* bit0: carry=-1, bit1: carry=0 */
    for (int k = 0; k < 31; k++) {
        int rb = (int)((rem >> (unsigned)k) & 1u);
        int l9 = (int)((e9l >> (unsigned)k) & 1u);
        int r9 = (int)((e9r >> (unsigned)k) & 1u);
        uint32_t ndp = 0u;
        for (int ci = 0; ci < 2; ci++) {
            if (!((dp >> (unsigned)ci) & 1u)) continue;
            int c = ci - 1;
            for (int e8l = 0; e8l < 2; e8l++) {
                for (int e7 = 0; e7 < 2; e7++) {
                    int chl = l9 ? e8l : e7;
                    int chr = r9 ? e8l : e7;
                    int s = (chr - chl) - rb + c;
                    if ((s & 1) == 0) {
                        int nc = ((s + 8) >> 1) - 4;
                        if (nc >= -1 && nc <= 0) ndp |= 1u << (unsigned)(nc + 1);
                    }
                }
            }
        }
        dp = ndp;
        if (!dp) return 0;
    }
    /* Bit 31: e8r = e8l ^ 1 */
    {
        int rb = (int)((rem >> 31) & 1u);
        int l9 = (int)((e9l >> 31) & 1u);
        int r9 = (int)((e9r >> 31) & 1u);
        for (int ci = 0; ci < 2; ci++) {
            if (!((dp >> (unsigned)ci) & 1u)) continue;
            int c = ci - 1;
            for (int e8l = 0; e8l < 2; e8l++) {
                int e8r = e8l ^ 1;
                for (int e7 = 0; e7 < 2; e7++) {
                    int chl = l9 ? e8l : e7;
                    int chr = r9 ? e8r : e7;
                    int s = (chr - chl) - rb + c;
                    if ((s & 1) == 0) return 1;
                }
            }
        }
    }
    return 0;
}

static int v77_r10_r11_ref_enum(uint32_t el11, uint32_t er11, uint32_t el10, uint32_t er10,
                                uint32_t rhs12, uint32_t rhs11, uint32_t dE9, uint32_t dE10, int lim) {
    /* Exhaustive reference for R12 + R11 + R10_mod64 (when |E9(r12)| <= lim). */
    if (r10_c9_count_e9_r12_cap(el11, er11, el10, er10, rhs12, dE9, lim) > lim) return -1;
    uint32_t D12 = rhs12 - ((er11 & er10) - (el11 & el10));
    uint32_t nel11 = ~el11, ner11 = ~er11;
    uint8_t reach[33];
    reach[32] = 0x0Fu;
    for (int b = 31; b >= 0; b--) {
        int de9b = (int)((dE9 >> (unsigned)b) & 1u);
        int nl11 = (int)((nel11 >> (unsigned)b) & 1u), nr11 = (int)((ner11 >> (unsigned)b) & 1u);
        int d12b = (int)((D12 >> (unsigned)b) & 1u);
        uint8_t cur = 0u, rn = reach[b + 1];
        for (int st = 0; st < 4; st++) {
            int c9 = st >> 1, br = st & 1;
            for (int e9l = 0; e9l < 2; e9l++) {
                int s9 = e9l + de9b + c9, e9r = s9 & 1, nc9 = s9 >> 1;
                int v = (nr11 & e9r) - (nl11 & e9l) - br;
                if (((v + 2) & 1) != d12b) continue;
                int nbr = (v < 0) ? 1 : 0;
                if ((rn >> (unsigned)((nc9 << 1) | nbr)) & 1u) cur |= (uint8_t)(1u << (unsigned)st);
            }
        }
        reach[b] = cur;
    }
    if (!(reach[0] & 1u)) return 0;
    /* Simple stack DFS over R12 valid E9L */
    uint32_t acc[33];
    uint8_t st_s[33], e_s[33];
    int sp = 0;
    acc[0] = 0u; st_s[0] = 0u; e_s[0] = 0u;
    int seen = 0;
    while (sp >= 0) {
        if (sp == 32) {
            uint32_t e9l = acc[32];
            uint32_t e9r = e9l + dE9;
            uint32_t ds1 = r10d_S1(e9r) - r10d_S1(e9l);
            seen++;
            if ((ds1 & 0x3Fu) == (dE10 & 0x3Fu)) {
                /* Check R11 (ch(er10,e9r,e8r) - ch(el10,e9l,e8l) == rhs11 mod 2^32) */
                uint32_t m = 2u; /* carry = 0 */
                for (int k = 0; k < 32 && m; k++) {
                    int rb = (int)((rhs11 >> (unsigned)k) & 1u);
                    int l10 = (int)((el10 >> (unsigned)k) & 1u), r10 = (int)((er10 >> (unsigned)k) & 1u);
                    int l9 = (int)((e9l >> (unsigned)k) & 1u), r9 = (int)((e9r >> (unsigned)k) & 1u);
                    int flip8 = (k == 31) ? 1 : 0;
                    uint32_t nm = 0u;
                    for (int ci = 0; ci < 2; ci++) {
                        if (!((m >> (unsigned)ci) & 1u)) continue;
                        int c = ci - 1;
                        for (int e8l = 0; e8l < 2; e8l++) {
                            int e8r = e8l ^ flip8;
                            int chl = l10 ? l9 : e8l;
                            int chr = r10 ? r9 : e8r;
                            int s = (chr - chl) - rb + c;
                            if ((s & 1) == 0) {
                                int nc = ((s + 8) >> 1) - 4;
                                if (nc >= -1 && nc <= 0) nm |= 1u << (unsigned)(nc + 1);
                            }
                        }
                    }
                    m = nm;
                }
                if (m) return 1;
            }
            if (seen > lim) return -1;
            sp--;
            continue;
        }
        int e = e_s[sp];
        if (e >= 2) { sp--; continue; }
        e_s[sp] = (uint8_t)(e + 1);
        int st = st_s[sp];
        int c9 = st >> 1, br = st & 1;
        int de9b = (int)((dE9 >> (unsigned)sp) & 1u);
        int nl11 = (int)((nel11 >> (unsigned)sp) & 1u), nr11 = (int)((ner11 >> (unsigned)sp) & 1u);
        int d12b = (int)((D12 >> (unsigned)sp) & 1u);
        int s9 = e + de9b + c9, e9r = s9 & 1, nc9 = s9 >> 1;
        int v = (nr11 & e9r) - (nl11 & e) - br;
        if (((v + 2) & 1) != d12b) continue;
        int nbr = (v < 0) ? 1 : 0;
        int nst = (nc9 << 1) | nbr;
        if (!((reach[sp + 1] >> (unsigned)nst) & 1u)) continue;
        acc[sp + 1] = acc[sp] | ((uint32_t)e << (unsigned)sp);
        st_s[sp + 1] = (uint8_t)nst;
        e_s[sp + 1] = 0u;
        sp++;
    }
    return 0;
}

int closer_v7p7_selftest(void) {
    if (closer_v7p5_lib_init() != 0) return -1;
    uint64_t rng = 0x20261221d10c964ULL;
    /* 1. Critical 4-case bit-31 dCh10 truth table + 20k brute-force equivalence + 50k planted 0-FN. */
    {
        uint32_t e9_b31[4][2] = {
            {0x00000000u, 0x00000000u},
            {0x00000000u, 0x80000000u},
            {0x80000000u, 0x00000000u},
            {0x80000000u, 0x80000000u},
        };
        /* Case (0,0): rem=0 ok, rem=H fail; Case (1,1): rem=H ok, rem=0 fail;
         * Cases (0,1),(1,0): both rem=0 and rem=H ok! */
        if (!r10_dch10_ok_exact_b31(e9_b31[0][0], e9_b31[0][1], 0u)) return 101;
        if ( r10_dch10_ok_exact_b31(e9_b31[0][0], e9_b31[0][1], H32)) return 102;
        if (!r10_dch10_ok_exact_b31(e9_b31[1][0], e9_b31[1][1], 0u)) return 103;
        if (!r10_dch10_ok_exact_b31(e9_b31[1][0], e9_b31[1][1], H32)) return 104;
        if (!r10_dch10_ok_exact_b31(e9_b31[2][0], e9_b31[2][1], 0u)) return 105;
        if (!r10_dch10_ok_exact_b31(e9_b31[2][0], e9_b31[2][1], H32)) return 106;
        if ( r10_dch10_ok_exact_b31(e9_b31[3][0], e9_b31[3][1], 0u)) return 107;
        if (!r10_dch10_ok_exact_b31(e9_b31[3][0], e9_b31[3][1], H32)) return 108;
    }
    for (int i = 0; i < 20000; i++) {
        uint32_t e9l = (uint32_t)v76_xorshift64(&rng);
        uint32_t e9r = (uint32_t)v76_xorshift64(&rng);
        uint32_t rem = (uint32_t)v76_xorshift64(&rng);
        if ((i & 3) == 0) { e9l |= H32; e9r |= H32; }
        if ((i & 3) == 1) { e9l &= ~H32; e9r &= ~H32; }
        if (r10_dch10_ok_exact_b31(e9l, e9r, rem) != v77_dch10_b31_ref_bruteforce(e9l, e9r, rem)) {
            return 109;
        }
    }
    /* 2. Planted 0-FN across ALL gates including ctz(dE9) in 0..10 and dE9==0 / dE9==H32. */
    for (int i = 0; i < 50000; i++) {
        uint32_t el11 = (uint32_t)v76_xorshift64(&rng);
        uint32_t er11 = (uint32_t)v76_xorshift64(&rng);
        uint32_t el10 = (uint32_t)v76_xorshift64(&rng);
        uint32_t er10 = (uint32_t)v76_xorshift64(&rng);
        uint32_t e9l  = (uint32_t)v76_xorshift64(&rng);
        uint32_t e9r  = (uint32_t)v76_xorshift64(&rng);
        uint32_t e8l  = (uint32_t)v76_xorshift64(&rng);
        uint32_t e8r  = e8l ^ H32;
        uint32_t e7   = (uint32_t)v76_xorshift64(&rng);
        if ((i & 15) == 0) e9r = e9l;
        else if ((i & 15) == 1) e9r = e9l + H32;
        else {
            int c = (i & 7) + 4;
            uint32_t m = (1u << (unsigned)c) - 1u;
            e9r = (e9r & ~m) | (e9l & m);
        }
        uint32_t dE9 = e9r - e9l;
        uint32_t rhs12 = ch32(er11, er10, e9r) - ch32(el11, el10, e9l);
        uint32_t rhs11 = ch32(er10, e9r, e8r) - ch32(el10, e9l, e8l);
        uint32_t dch10 = ch32(e9r, e8r, e7) - ch32(e9l, e8l, e7);
        uint32_t dE10 = (r10d_S1(e9r) - r10d_S1(e9l)) + dch10 + H32;
        if (!r10_dch10_ok_exact_b31(e9l, e9r, dch10)) return 110;
        if (!r10_c9_dp64(el11, er11, el10, er10, rhs12, dE9, dE10)) return 111;
        if (!r10_r11_c9_dp64(el11, er11, el10, er10, rhs12, rhs11, dE9, dE10)) return 112;
        if (!v77_r10_dp64_gate(el11, er11, el10, er10, rhs12, rhs11, dE9, dE10, 0u, 1, 512)) return 113;
        /* Fail-open check: d12_residual != 0 MUST ALWAYS pass even with bogus dE10. */
        if (!v77_r10_dp64_gate(el11, er11, el10, er10, rhs12, rhs11, dE9, dE10 ^ 0x3fu, 1u, 1, 512)) return 114;
    }
    /* 3. Exact equivalence vs exhaustive enumerators on 10,000 random ctz>=6 small-|E9| queries. */
    int eq4_checked = 0, eq8_checked = 0;
    for (int i = 0; i < 10000; i++) {
        uint32_t el11 = (uint32_t)v76_xorshift64(&rng);
        uint32_t er11 = (uint32_t)v76_xorshift64(&rng);
        uint32_t el10 = (uint32_t)v76_xorshift64(&rng);
        uint32_t er10 = (uint32_t)v76_xorshift64(&rng);
        /* Bias hw(xE11) around 18..24 so |E9(r12)| <= 4096 frequently. */
        er11 = el11 ^ (er11 | (uint32_t)v76_xorshift64(&rng));
        uint32_t rhs12 = (uint32_t)v76_xorshift64(&rng);
        uint32_t rhs11 = (uint32_t)v76_xorshift64(&rng);
        uint32_t dE9   = ((uint32_t)v76_xorshift64(&rng) & ~0x3fu) | ((i & 3) ? 0x40u : 0u);
        uint32_t dE10  = (uint32_t)v76_xorshift64(&rng);
        int ref4 = r10_c9_dp64_ref_enum(el11, er11, el10, er10, rhs12, dE9, dE10, 4096);
        if (ref4 >= 0) {
            eq4_checked++;
            if (r10_c9_dp64(el11, er11, el10, er10, rhs12, dE9, dE10) != ref4) return 115;
        }
        int ref8 = v77_r10_r11_ref_enum(el11, er11, el10, er10, rhs12, rhs11, dE9, dE10, 4096);
        if (ref8 >= 0) {
            eq8_checked++;
            if (r10_r11_c9_dp64(el11, er11, el10, er10, rhs12, rhs11, dE9, dE10) != ref8) return 116;
        }
    }
    if (eq4_checked < 1000 || eq8_checked < 1000) return 117;
    return 0;
}

int closer_v7p5_lib_init(void) {
    pthread_once(&g_closer_v7p5_once, closer_v7p5_do_init_once);
    return g_closer_v7p5_init_rc;
}

int closer_v7p5_lib_selftest_voltron(void) {
    if (closer_v7p5_lib_init() != 0) return -1;
    g_ok26_screen = 1;
    g_f3_r13 = 1;
    g_f2_ac = 1;
    g_gapjump = 1;
    g_mitm4 = 1;
    g_mitm4_d12_nonzero = 1;
    g_f3_ac_r11_b31 = 1;
    g_zeff_screen = 1;
    g_v76_b0_parity = 1;
    g_v76_ctz_prefix = 1;
    g_v76_r12_r11_dp8 = 1;
    g_v77_r10_dp64 = 1;
    g_v77_r10_pre4 = 1;
    g_v77_r10_dch_enum_lim = 0;
    g_v77_dch10_b31 = 1;
    return v75_selftest_voltron();
}

struct CloserV75Handle {
    CloserCtx ctx;
    JAutomaton *ja;
    PSMap *psM0;
    PSMap *psM1;
};

CloserV75Handle *closer_v7p5_handle_create(void) {
    if (closer_v7p5_lib_init() != 0) return NULL;
    CloserV75Handle *h = (CloserV75Handle *)calloc(1, sizeof(CloserV75Handle));
    return h;
}

void closer_v7p5_handle_destroy(CloserV75Handle *h) {
    if (!h) return;
    free(h->ja);
    free(h->psM0);
    free(h->psM1);
    free(h);
}

void closer_v7p6_set_io(const char *out_dir, const char *tag) {
    g_v76_out_dir = out_dir;
    g_v76_tag = tag;
}

int closer_v7p5_lib_probe(CloserV75Handle *h,
                          const uint32_t w14[14],
                          const CloserV75Params *p,
                          CloserV75Result *out) {
    if (!h || !w14 || !p || !out) return -1;
    if (closer_v7p5_lib_init() != 0) return -2;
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
    C->allow_carried_w24_w11 = p->allow_carried_w24_w11;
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
    C->out_dir = g_v76_out_dir;
    C->tag = g_v76_tag ? g_v76_tag : "fiber_w79_voltron";

    /* Bind per-handle scratch buffers to TLS so zero cross-thread aliasing and zero leaks. */
    g_JA = h->ja;
    g_psM0 = h->psM0;
    g_psM1 = h->psM1;

    g_ok26_screen = p->ok26_screen ? 1 : 0;
    g_f3_r13 = p->f3_r13 ? 1 : 0;
    g_f2_ac = p->f2_ac ? 1 : 0;
    g_gapjump = p->gapjump ? 1 : 0;
    g_mitm4 = p->mitm4 ? 1 : 0;
    g_mitm4_d12_nonzero = p->mitm4_d12_nonzero ? 1 : 0;
    g_f3_ac_r11_b31 = p->f3_ac_r11_b31 ? 1 : 0;
    g_zeff_screen = p->zeff_screen ? 1 : 0;
    g_v76_b0_parity = p->v76_b0_parity ? 1 : 0;
    g_v76_ctz_prefix = p->v76_ctz_prefix ? 1 : 0;
    g_v76_r12_r11_dp8 = p->v76_r12_r11_dp8 ? 1 : 0;
    g_v77_r10_dp64 = p->v77_r10_dp64 ? 1 : 0;
    g_v77_r10_pre4 = p->v77_r10_pre4 ? 1 : 0;
    g_v77_r10_dch_enum_lim = (p->v77_r10_dch_enum_lim > 0) ? p->v77_r10_dch_enum_lim : 0;
    g_v77_dch10_b31 = p->v77_dch10_b31 ? 1 : 0;
    g_v84_s3_mode = (p->v84_s3_mode >= 0 && p->v84_s3_mode <= 2) ? p->v84_s3_mode : 2;
    g_v84_pmask_restarts = (p->v84_pmask_restarts > 1) ? p->v84_pmask_restarts : 1;
    g_v84_pmask_seed = p->v84_pmask_seed;
    g_v84_coset_dedup = p->v84_coset_dedup ? 1 : 0;
    C->v77_min_hw_e11 = 33;
    g_joint_s1 = p->joint_s1 ? 1 : 0;
    g_joint_e8 = p->joint_e8 ? 1 : 0;
    g_w17_lns = p->w17_lns ? 1 : 0;
    g_exhaustive_w17 = p->exhaustive_w17 ? 1 : 0;
    g_s1_joint = p->s1_joint ? 1 : 0;
    g_s1_block = (p->s1_block >= 16) ? p->s1_block : 4096;
    g_prefer_s14_neg_s12 = p->prefer_s14_neg_s12 ? 1 : 0;
    g_prefer_pos21 = p->prefer_pos21 ? 1 : 0;
    g_require_full39 = p->require_full39 ? 1 : 0;
    g_prescreen_only = 0;
    g_min_in64 = 0ULL;
    g_s1x_verify = 0;
    g_s4_fp = NULL;
    g_s4_cnt = 0;
    g_s4_max = 0;
    g_s4_skip_s5 = 0;
    g_s6_fp = NULL;
    g_s6_cnt = 0;

    int rc = run_cap_with_lns(C, p->do_e15_lns, p->n_reroll_w17, p->w17_lock_mask);
    double dt = elapsed_sec(&C->t_start);

    /* Save back lazily-allocated scratch buffers so handle_destroy frees them cleanly. */
    h->ja = g_JA;
    h->psM0 = g_psM0;
    h->psM1 = g_psM1;
    g_JA = NULL;
    g_psM0 = NULL;
    g_psM1 = NULL;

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
    out->s5_m4pass = C->s5_m4_pass;
    out->s5_leaves = C->s5_leaves;
    out->s5_r10ok = C->s5_r10_pass;
    out->s6_calls = C->s6_calls;
    out->s6_dp12_pass = C->s6_dp12_pass;
    out->s6_dp12_parents_uniq = C->s6_dp12_parents_uniq;
    out->s6_b9_hits = C->s6_bits9_hits;
    out->s6_m9_hits = C->s6_m9_hits;
    out->s6_leaves = C->s6_leaves;
    out->ok26_dw11_calls = C->ok26_dw11_calls;
    out->ok26_dw11_kills = C->ok26_dw11_kills;
    out->ok26_w11_chk = C->ok26_w11_chk;
    out->ok26_w11_dead = C->ok26_w11_dead;
    out->f3_calls = C->f3_calls;
    out->f3_kills = C->f3_kills;
    out->f2acm9_calls = C->f2acm9_calls;
    out->f2acm9_kills = C->f2acm9_kills;
    out->f2u2_calls = C->f2u2_calls;
    out->f2u2_kills = C->f2u2_kills;
    out->gapjump_checks = C->gapjump_checks;
    out->gapjump_kills = C->gapjump_kills;
    out->mitm4_calls = C->mitm4_calls;
    out->mitm4_pass = C->mitm4_pass;
    out->mitm4_d12_z = C->mitm4_d12_z_hits;
    out->mitm4_d12_nz_hits = C->mitm4_d12_nz_hits;
    out->mitm4_xw_uniq = C->mitm4_xw_uniq_total;
    out->f3ac_calls = C->f3ac_calls;
    out->f3ac_kills = C->f3ac_kills;
    out->zeff_calls = C->zeff_calls;
    out->zeff_kills = C->zeff_kills;
    out->v76_b0_calls = C->v76_b0_calls;
    out->v76_b0_kills = C->v76_b0_kills;
    out->v76_ctz_calls = C->v76_ctz_calls;
    out->v76_ctz_kills = C->v76_ctz_kills;
    out->v76_dp8_calls = C->v76_dp8_calls;
    out->v76_dp8_kills = C->v76_dp8_kills;
    out->v76_dw18_0_hits = C->v76_dw18_0_hits;
    out->v76_xe10_ctz0 = C->v76_xe10_ctz0;
    out->v76_xe10_hw_ge20 = C->v76_xe10_hw_ge20;
    out->v76_xe10_hw_ge22 = C->v76_xe10_hw_ge22;
    memcpy(out->v76_xe10_hw_hist, C->v76_xe10_hw_hist, sizeof(out->v76_xe10_hw_hist));
    out->v76_max_hw_e10 = C->v76_max_hw_e10;
    out->v77_r10dp64_calls = C->v77_r10dp64_calls;
    out->v77_r10dp64_kills = C->v77_r10dp64_kills;
    out->v77_r10dp64_pass = C->v77_r10dp64_pass;
    out->v77_r10pre4_kills = C->v77_r10pre4_kills;
    out->v77_r10enum_kills = C->v77_r10enum_kills;
    out->v77_dch10_calls = C->v77_dch10_calls;
    out->v77_dch10_kills = C->v77_dch10_kills;
    memcpy(out->v77_xe11_hw_hist, C->v77_xe11_hw_hist, sizeof(out->v77_xe11_hw_hist));
    out->v77_xe11_hw_le18 = C->v77_xe11_hw_le18;
    out->v77_xe11_hw_ge20 = C->v77_xe11_hw_ge20;
    out->v77_min_hw_e11 = (C->s5_calls > 0 && C->v77_min_hw_e11 <= 32) ? C->v77_min_hw_e11 : 0;
    out->v77_max_hw_e11 = C->v77_max_hw_e11;
    out->v84_s3_exact_calls = C->v84_s3_exact_calls;
    out->v84_s3_exact_kills = C->v84_s3_exact_kills;
    out->v84_s3_exact_mismatches = C->v84_s3_exact_mismatches;
    out->v84_pmask_restarts_run = C->v84_pmask_restarts_run;
    out->v84_el11_p20_uniq = C->v84_el11_p20_uniq;
    out->v84_el11_dedup_skips = C->v84_el11_dedup_skips;
    out->v84_coset_checks = C->v84_coset_checks;
    out->v84_coset_dedup_kills = C->v84_coset_dedup_kills;
    out->w61b_fail = C->w61b_fail;
    out->dw12_fail = C->w64_dw12_fail;
    out->dp12_ht_collisions = C->w64_dp12_ht_collisions;
    out->uniq_w17 = C->uniq_w17;
    out->uniq_ge20 = C->uniq_ge20;
    out->first_win = C->first_win;
    return rc;
}


/* ============================================================================
 * WAVE-84 (closer_v7p8_wave84) EXPORTS & SELF-TEST
 * ============================================================================ */
static int v78_s3_r8_lut_ref(
    uint32_t dE11, uint32_t K_A7,
    uint32_t E13L, uint32_t E13R,
    uint32_t E12L, uint32_t E12R,
    uint32_t A9L,  uint32_t A9R,
    uint32_t A8L,  uint32_t A8R,
    uint32_t RHS_D10, uint32_t K_dE10, uint32_t RHS_r13,
    int req_odd
) {
    if (req_odd && !(dE11 & 1u)) return 0;
#if USE_S3_R8_LUT
    s3_init_luts();
    uint32_t mj_la = A9L & A8L, mj_lo = A9L | A8L;
    uint32_t mj_ra = A9R & A8R, mj_ro = A9R | A8R;
    uint64_t f0 = (1ULL << 19), f1 = 0ULL;
    for (int b = 0; b < 32; b++) {
        int de11b = (int)((dE11 >> b) & 1u);
        int ka7b  = (int)((K_A7 >> b) & 1u);
        int e13l  = (int)((E13L >> b) & 1u), e13r = (int)((E13R >> b) & 1u);
        int e12lb = (int)((E12L >> b) & 1u), e12rb = (int)((E12R >> b) & 1u);
        int mla   = (int)((mj_la >> b) & 1u), mlo = (int)((mj_lo >> b) & 1u);
        int mra   = (int)((mj_ra >> b) & 1u), mro = (int)((mj_ro >> b) & 1u);
        int rhs10 = (int)((RHS_D10 >> b) & 1u);
        int kde10 = (int)((K_dE10 >> b) & 1u);
        int r13b  = (int)((RHS_r13 >> b) & 1u);
        uint64_t n0 = 0ULL, n1 = 0ULL;
        for (int c_e11 = 0; c_e11 < 2; c_e11++) {
            uint64_t fw = c_e11 ? f1 : f0;
            if (!fw) continue;
            for (int c_a7 = 0; c_a7 < 2; c_a7++) {
                uint32_t sl = (uint32_t)(fw >> (c_a7 << 5));
                if (!sl) continue;
                for (int e11l = 0; e11l < 2; e11l++) {
                    int se = e11l + de11b + c_e11;
                    int e11r = se & 1, nc_e11 = se >> 1;
                    int sa7 = e11l + ka7b + c_a7;
                    int a7b = sa7 & 1, nc_a7 = sa7 >> 1;
                    int dch14 = (e13r ? e12rb : e11r) - (e13l ? e12lb : e11l);
                    int dmaj10 = (mra | (mro & a7b)) - (mla | (mlo & a7b));
                    int sd_base = dch14 - dmaj10 - rhs10;
                    int in_sh0 = ((sd_base + 4) & 1) << 3;
                    int out_cd0 = (sd_base + 3) >> 1;
                    uint32_t m0 = (sl >> in_sh0) & 0xFFu;
                    uint32_t m1 = (sl >> (in_sh0 + 16)) & 0xFFu;
                    if (m0 | m1) {
                        uint32_t pair;
                        if (b < 31) {
                            int cl = e12lb ? (1 + e11l) : 0;
                            int cr = e12rb ? (1 + e11r) : 0;
                            int cfg = (kde10 - dmaj10 + 1) * 18 + (cl * 3 + cr) * 2 + r13b;
                            const uint8_t *lut = s3_r8_lut[cfg];
                            pair = (uint32_t)lut[m0] | ((uint32_t)lut[m1] << 8);
                        } else {
                            pair = (m0 ? 0x08u : 0u) | (m1 ? 0x0800u : 0u);
                        }
                        uint64_t shifted = (uint64_t)pair << ((nc_a7 << 5) | (out_cd0 << 3));
                        if (nc_e11) n1 |= shifted; else n0 |= shifted;
                    }
                }
            }
        }
        f0 = n0; f1 = n1;
        if (!(f0 | f1)) return 0;
    }
    return 1;
#else
    return s3_exact_128_u64x2_core(dE11, K_A7, E13L, E13R, E12L, E12R,
                                   A9L, A9R, A8L, A8R, RHS_D10, K_dE10, RHS_r13,
                                   req_odd, NULL);
#endif
}

int closer_v7p8_s3_exact_check(int mode, uint32_t dE11, uint32_t K_A7,
                               uint32_t E13L, uint32_t E13R,
                               uint32_t E12L, uint32_t E12R,
                               uint32_t A9L, uint32_t A9R,
                               uint32_t A8L, uint32_t A8R,
                               uint32_t RHS_D10, uint32_t K_dE10, uint32_t RHS_r13,
                               int req_odd) {
    if (mode == 0) {
        return v78_s3_r8_lut_ref(dE11, K_A7, E13L, E13R, E12L, E12R,
                                 A9L, A9R, A8L, A8R, RHS_D10, K_dE10, RHS_r13, req_odd);
    }
    if (mode == 1) {
        return s3_exact_128_u64x2_core(dE11, K_A7, E13L, E13R, E12L, E12R,
                                       A9L, A9R, A8L, A8R, RHS_D10, K_dE10, RHS_r13,
                                       req_odd, NULL);
    }
    return s3_exact_128_u64x2_core_seed72(dE11, K_A7, E13L, E13R, E12L, E12R,
                                          A9L, A9R, A8L, A8R, RHS_D10, K_dE10, RHS_r13,
                                          req_odd, NULL);
}

int closer_v7p8_selftest(void) {
    int any_fail = 0;
    uint64_t rng = 0x2026122184cafe01ULL;
    /* 1. Exhaustive 18,432 (cfg, m) check of s3_exact_128_u64x2 ALU, SWAR64, seed72 vs s3_r8_lut */
    int lut_mm = 0;
#if USE_S3_R8_LUT
    s3_init_luts();
    for (uint32_t k0_u = 0u; k0_u < 4u; k0_u++) {
        for (uint32_t cl = 0u; cl < 3u; cl++) {
            for (uint32_t cr = 0u; cr < 3u; cr++) {
                for (uint32_t r13b = 0u; r13b < 2u; r13b++) {
                    int cfg = (int)(k0_u * 18u + (cl * 3u + cr) * 2u + r13b);
                    for (uint32_t m = 0u; m < 256u; m++) {
                        uint32_t m2 = m ^ 0x5au;
                        uint32_t x = m | (m2 << 16);
                        uint32_t want = (uint32_t)s3_r8_lut[cfg][m] | ((uint32_t)s3_r8_lut[cfg][m2] << 8);
                        if (s3e128_r8_pair_alu_u32(x, k0_u, cl, cr, r13b) != want) lut_mm++;
                        if (s3e128_r8_pair_swar64(x, k0_u, cl, cr, r13b) != want) lut_mm++;
                        if (s3e128_r8_pair_seed72(x, k0_u, cl, cr, r13b) != want) lut_mm++;
                    }
                }
            }
        }
    }
#endif
    /* 2. 50,000 random 32-bit Stage-3 tuples comparing ALU/SWAR64/seed72 vs s3_r8_lut_ref */
    int rand_mm = 0;
    for (int i = 0; i < 50000; i++) {
        uint32_t dE11 = v75_rng32(&rng), ka7 = v75_rng32(&rng);
        uint32_t e13l = v75_rng32(&rng), e13r = v75_rng32(&rng);
        uint32_t e12l = v75_rng32(&rng), e12r = v75_rng32(&rng);
        uint32_t a9l = v75_rng32(&rng), a9r = v75_rng32(&rng);
        uint32_t a8l = v75_rng32(&rng), a8r = a8l ^ H32;
        uint32_t rhs10 = v75_rng32(&rng), kde10 = v75_rng32(&rng), r13 = v75_rng32(&rng);
        int ro = i & 1;
        int ref = v78_s3_r8_lut_ref(dE11, ka7, e13l, e13r, e12l, e12r, a9l, a9r, a8l, a8r, rhs10, kde10, r13, ro);
        int g1 = s3_exact_128_u64x2_core(dE11, ka7, e13l, e13r, e12l, e12r, a9l, a9r, a8l, a8r, rhs10, kde10, r13, ro, NULL);
        int g2 = s3_exact_128_u64x2_core_swar64(dE11, ka7, e13l, e13r, e12l, e12r, a9l, a9r, a8l, a8r, rhs10, kde10, r13, ro, NULL);
        int g3 = s3_exact_128_u64x2_core_seed72(dE11, ka7, e13l, e13r, e12l, e12r, a9l, a9r, a8l, a8r, rhs10, kde10, r13, ro, NULL);
        if (g1 != ref || g2 != ref || g3 != ref) rand_mm++;
    }
    /* 3. 20,000 planted valid b<=11 tuples checking v84_s2_b11_feasible has 0 FN + coset invariance! */
    int b11_fn = 0, coset_bad = 0;
    for (int i = 0; i < 20000; i++) {
        uint32_t w16l = v75_rng32(&rng), w16r = w16l ^ 0x11002000u;
        uint32_t a8l = v75_rng32(&rng), a8r = a8l ^ H32;
        uint32_t e12l = v75_rng32(&rng), e12r = v75_rng32(&rng);
        uint32_t e13l = v75_rng32(&rng), e13r = v75_rng32(&rng);
        uint32_t e14l = v75_rng32(&rng), e14r = v75_rng32(&rng);
        uint32_t a10l = v75_rng32(&rng), a10r = v75_rng32(&rng);
        uint32_t a9l = v75_rng32(&rng), a9r = v75_rng32(&rng);
        uint32_t v8l = a8l + w16l;
        uint32_t u12l = e12l + w16l, u12r = e12r + w16r;
        uint32_t dS0_A10 = S0(a10r) - S0(a10l);
        uint32_t dE11 = 0u - (dS0_A10 + (maj32(a10r, a9r, a8r) - maj32(a10l, a9l, a8l)));
        uint32_t dCh = ch32(e14r, e13r, e12r) - ch32(e14l, e13l, e12l);
        uint32_t rhs_d11 = (maj32(a10r, a9r, a8r) - maj32(a10l, a9l, a8l)) - dCh;
        int ok = v84_s2_b11_feasible(v8l, u12l, u12r, a10l, a10r, a9l, a9r,
                                     e14l, e14r, e13l, e13r, rhs_d11, 0u - dS0_A10, (int)(dE11 & 1u));
        if (!ok) b11_fn++;
        uint32_t w17l = v75_rng32(&rng);
        uint32_t w17l_2 = w17l + (v75_rng32(&rng) << 12);
        if (((s1(w17l ^ H32) - s1(w17l)) & 0xfffu) != 0u) coset_bad++;
        if (((s1(w17l_2 ^ H32) - s1(w17l_2)) & 0xfffu) != 0u) coset_bad++;
    }
    printf("SELFTEST_V7P8_WAVE84 lut18432_mm=%d rand50k_mm=%d b11_20k_fn=%d coset_b11_bad=%d\n",
           lut_mm, rand_mm, b11_fn, coset_bad);
    if (lut_mm || rand_mm || b11_fn || coset_bad) any_fail = 1;
    return any_fail;
}
