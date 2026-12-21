/*
 * tests/test_s3_exact_128.c -- Self-contained strict ISO C99 verification suite
 * for include/s3_exact_128_u64x2.h (register-only exact 128-state Stage-3 filter).
 *
 * Verifies with zero external fixture files (compiles cleanly under
 * -std=c99 -O2 -Wall -Wextra -Wpedantic -Werror and -march=x86-64 0-AVX):
 *   1. s3e128_expand4_u32 exactness for all 16 inputs (0..15).
 *   2. Exhaustive 18,432 (k0_u, cl, cr, r13b, m) check of ALU, SWAR64, seed72,
 *      and seed136 pair evaluators against an independent algebraic reference.
 *   3. 25,000 random 32-bit Stage-3 tuples comparing ALU, branchless, SWAR64,
 *      seed72, and seed136 cores (return value + exact abort_bit) against an
 *      independent 128-state bit-by-bit reference transition.
 *   4. Planted valid Stage-3 tuples (0 FN) for both odd dE11 (req_odd=0/1) and
 *      even dE11 (b0b0: req_odd=0 accepts, req_odd=1 rejects with abort_bit=-1).
 *   5. Drop-in wrapper API parity: s3_exact_128_u64x2 vs s3_exact_128_u64x2_seed136
 *      (including *is_odd_out).
 *
 * Attribution:
 *   - Lamb (@lamb356): Wave 85-92 b0b0 highway, Z_NEW 9-XOR-ZC, Coset Invariance.
 *   - CyberAxe (@Jbenisek): 6-stage zero-rotation closer, pmask11 restarts, R5 W24.
 *   - Dariia Porechna (@dariolina, valid Yukon ef0e26f8-c821-488c-9326-8eaf0b223028):
 *     foundational SHA-256 Double-Claw / < 2^80 collision track.
 *   - Devon Jonte (devonjonte/hash-collision-frontier): BLAKE3 differential lineage.
 */
#include "s3_exact_128_u64x2.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static uint64_t rng_next(uint64_t *st) {
    uint64_t z = (*st += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static uint32_t rng_u32(uint64_t *st) {
    return (uint32_t)(rng_next(st) >> 32);
}

static uint32_t ch32_ref(uint32_t e, uint32_t f, uint32_t g) {
    return (e & f) ^ ((~e) & g);
}

static void fail(const char *msg, int line) {
    fprintf(stderr, "FAIL line %d: %s\n", line, msg);
    exit(1);
}

#define CHECK(cond, msg) do { if (!(cond)) fail((msg), __LINE__); } while (0)

/* Independent reference 8-state (c_sum in {-1..2}, c_r13 in {-1,0}) byte transition. */
static uint8_t ref_r8_byte(uint32_t k0_u, uint32_t cl, uint32_t cr, uint32_t r13b, uint32_t m) {
    int k0 = (int)k0_u - 1;
    uint32_t out = 0u;
    int r;
    for (r = 0; r < 8; r++) {
        int c_sum, c_r13, ksum, e10l;
        if (!((m >> r) & 1u)) continue;
        c_sum = (r >> 1) - 1;
        c_r13 = (r & 1) - 1;
        ksum = k0 + c_sum;
        for (e10l = 0; e10l < 2; e10l++) {
            int tr = (cr == 0u) ? ((ksum + e10l) & 1) : ((int)cr - 1);
            int tl = (cl == 0u) ? e10l : ((int)cl - 1);
            int s13 = (tr - tl) - (int)r13b + c_r13;
            if ((s13 & 1) == 0) {
                int nc_r13 = ((s13 + 8) >> 1) - 4;
                if (nc_r13 >= -1 && nc_r13 <= 0) {
                    int nc_sum = ((ksum + e10l + 8) >> 1) - 4;
                    int nr = ((nc_sum + 1) << 1) | (nc_r13 + 1);
                    out |= 1u << nr;
                }
            }
        }
    }
    return (uint8_t)out;
}

/* Independent reference 128-state Stage-3 Moore automaton. */
static int ref_s3_128(
    uint32_t dE11, uint32_t K_A7,
    uint32_t E13L, uint32_t E13R,
    uint32_t E12L, uint32_t E12R,
    uint32_t A9L,  uint32_t A9R,
    uint32_t A8L,  uint32_t A8R,
    uint32_t RHS_D10, uint32_t K_dE10, uint32_t RHS_r13,
    int req_odd, int *out_abort_bit
) {
    uint32_t mj_la = A9L & A8L, mj_lo = A9L | A8L;
    uint32_t mj_ra = A9R & A8R, mj_ro = A9R | A8R;
    uint64_t f0 = S3E128_INIT0, f1 = S3E128_INIT1;
    int b;
    if (req_odd && !(dE11 & 1u)) {
        if (out_abort_bit) *out_abort_bit = -1;
        return 0;
    }
    for (b = 0; b < 32; b++) {
        uint32_t de11b = (dE11 >> b) & 1u, ka7b = (K_A7 >> b) & 1u;
        uint32_t e13l = (E13L >> b) & 1u, e13r = (E13R >> b) & 1u;
        uint32_t e12l = (E12L >> b) & 1u, e12r = (E12R >> b) & 1u;
        uint32_t mla = (mj_la >> b) & 1u, mlo = (mj_lo >> b) & 1u;
        uint32_t mra = (mj_ra >> b) & 1u, mro = (mj_ro >> b) & 1u;
        uint32_t rhs10 = (RHS_D10 >> b) & 1u;
        uint32_t kde10 = (K_dE10 >> b) & 1u, r13b = (RHS_r13 >> b) & 1u;
        uint64_t n0 = 0ULL, n1 = 0ULL;
        uint32_t c_e11;
        for (c_e11 = 0u; c_e11 < 2u; c_e11++) {
            uint64_t fw = c_e11 ? f1 : f0;
            uint32_t c_a7;
            if (!fw) continue;
            for (c_a7 = 0u; c_a7 < 2u; c_a7++) {
                uint32_t sl = (uint32_t)(fw >> (c_a7 << 5));
                uint32_t e11l;
                if (!sl) continue;
                for (e11l = 0u; e11l < 2u; e11l++) {
                    uint32_t se = e11l + de11b + c_e11;
                    uint32_t e11r = se & 1u, nc_e11 = se >> 1;
                    uint32_t sa7 = e11l + ka7b + c_a7;
                    uint32_t a7b = sa7 & 1u, nc_a7 = sa7 >> 1;
                    int dch14 = (int)(e13r ? e12r : e11r) - (int)(e13l ? e12l : e11l);
                    int dmaj10 = (int)(mra | (mro & a7b)) - (int)(mla | (mlo & a7b));
                    int sd_base = dch14 - dmaj10 - (int)rhs10;
                    uint32_t in_sh0 = (uint32_t)(((sd_base + 4) & 1) << 3);
                    uint32_t out_cd0 = (uint32_t)((sd_base + 3) >> 1);
                    uint32_t m0 = (sl >> in_sh0) & 0xFFu;
                    uint32_t m1 = (sl >> (in_sh0 + 16u)) & 0xFFu;
                    if (m0 | m1) {
                        uint32_t pair;
                        uint64_t shifted;
                        if (b < 31) {
                            uint32_t k0_u = (uint32_t)((int)kde10 - dmaj10 + 1);
                            uint32_t cl = e12l ? (1u + e11l) : 0u;
                            uint32_t cr = e12r ? (1u + e11r) : 0u;
                            pair = (uint32_t)ref_r8_byte(k0_u, cl, cr, r13b, m0)
                                 | ((uint32_t)ref_r8_byte(k0_u, cl, cr, r13b, m1) << 8);
                        } else {
                            pair = (m0 ? 0x08u : 0u) | (m1 ? 0x0800u : 0u);
                        }
                        shifted = (uint64_t)pair << ((nc_a7 << 5) | (out_cd0 << 3));
                        if (nc_e11) n1 |= shifted; else n0 |= shifted;
                    }
                }
            }
        }
        f0 = n0;
        f1 = n1;
        if (!(f0 | f1)) {
            if (out_abort_bit) *out_abort_bit = b;
            return 0;
        }
    }
    if (out_abort_bit) *out_abort_bit = 32;
    return 1;
}

int main(void) {
    uint64_t rng = 0x2026122100840128ULL;
    uint32_t k0_u, cl, cr, r13b, m, n;
    int i, sat_cnt = 0, odd_planted = 0, even_planted = 0;

    /* 1. Exhaustive 4-bit expander check */
    for (n = 0u; n < 16u; n++) {
#if S3E128_ENABLE_SEED72
        CHECK(s3e128_expand4_u32(n) == S3E128_M4_EXP32[n], "expand4 mismatch");
#endif
    }

    /* 2. Exhaustive 18,432 (cfg, m) check across all evaluators */
    for (k0_u = 0u; k0_u < 4u; k0_u++) {
        for (cl = 0u; cl < 3u; cl++) {
            for (cr = 0u; cr < 3u; cr++) {
                for (r13b = 0u; r13b < 2u; r13b++) {
                    for (m = 0u; m < 256u; m++) {
                        uint32_t m2 = m ^ 0x5au;
                        uint32_t x = m | (m2 << 16);
                        uint32_t want = (uint32_t)ref_r8_byte(k0_u, cl, cr, r13b, m)
                                      | ((uint32_t)ref_r8_byte(k0_u, cl, cr, r13b, m2) << 8);
                        CHECK(s3e128_r8_pair_alu_u32(x, k0_u, cl, cr, r13b) == want, "ALU pair mismatch");
                        CHECK(s3e128_r8_pair_swar64(x, k0_u, cl, cr, r13b) == want, "SWAR64 pair mismatch");
#if S3E128_ENABLE_SEED72
                        CHECK(s3e128_r8_pair_seed72(x, k0_u, cl, cr, r13b) == want, "seed72 pair mismatch");
                        CHECK(s3e128_r8_pair_seed136(x, k0_u, cl, cr, r13b) == want, "seed136 pair mismatch");
#endif
                    }
                }
            }
        }
    }

    /* 3. 25,000 random 32-bit Stage-3 tuples (verifying both result & abort_bit) */
    for (i = 0; i < 25000; i++) {
        uint32_t dE11 = rng_u32(&rng), K_A7 = rng_u32(&rng);
        uint32_t E13L = rng_u32(&rng), E13R = rng_u32(&rng);
        uint32_t E12L = rng_u32(&rng), E12R = rng_u32(&rng);
        uint32_t A9L = rng_u32(&rng), A9R = rng_u32(&rng);
        uint32_t A8L = rng_u32(&rng), A8R = A8L ^ S3E128_H32;
        uint32_t RHS_D10 = rng_u32(&rng), K_dE10 = rng_u32(&rng), RHS_r13 = rng_u32(&rng);
        int req_odd = i & 1;
        int ab_ref = -99, ab_alu = -99, ab_bl = -99, ab_sw = -99;
        int ref = ref_s3_128(dE11, K_A7, E13L, E13R, E12L, E12R, A9L, A9R, A8L, A8R, RHS_D10, K_dE10, RHS_r13, req_odd, &ab_ref);
        int alu = s3_exact_128_u64x2_core(dE11, K_A7, E13L, E13R, E12L, E12R, A9L, A9R, A8L, A8R, RHS_D10, K_dE10, RHS_r13, req_odd, &ab_alu);
        int bl  = s3_exact_128_u64x2_core_branchless(dE11, K_A7, E13L, E13R, E12L, E12R, A9L, A9R, A8L, A8R, RHS_D10, K_dE10, RHS_r13, req_odd, &ab_bl);
        int sw  = s3_exact_128_u64x2_core_swar64(dE11, K_A7, E13L, E13R, E12L, E12R, A9L, A9R, A8L, A8R, RHS_D10, K_dE10, RHS_r13, req_odd, &ab_sw);
        CHECK(alu == ref && ab_alu == ab_ref, "ALU core/abort mismatch");
        CHECK(bl  == ref && ab_bl  == ab_ref, "branchless core/abort mismatch");
        CHECK(sw  == ref && ab_sw  == ab_ref, "SWAR64 core/abort mismatch");
#if S3E128_ENABLE_SEED72
        {
            int ab_s72 = -99, ab_s136 = -99;
            int s72  = s3_exact_128_u64x2_core_seed72(dE11, K_A7, E13L, E13R, E12L, E12R, A9L, A9R, A8L, A8R, RHS_D10, K_dE10, RHS_r13, req_odd, &ab_s72);
            int s136 = s3_exact_128_u64x2_core_seed136(dE11, K_A7, E13L, E13R, E12L, E12R, A9L, A9R, A8L, A8R, RHS_D10, K_dE10, RHS_r13, req_odd, &ab_s136);
            CHECK(s72  == ref && ab_s72  == ab_ref, "seed72 core/abort mismatch");
            CHECK(s136 == ref && ab_s136 == ab_ref, "seed136 core/abort mismatch");
        }
#endif
        sat_cnt += ref;
    }

    /* 4. Planted valid Stage-3 tuples (both odd dE11 and even b0b0 dE11) + wrapper parity */
    for (i = 0; i < 4000; i++) {
        uint32_t E13L = rng_u32(&rng), E13R = rng_u32(&rng);
        uint32_t E12L = rng_u32(&rng), E12R = rng_u32(&rng);
        uint32_t E11L = rng_u32(&rng), E11R = rng_u32(&rng);
        uint32_t E10L = rng_u32(&rng);
        uint32_t A10L = rng_u32(&rng), A10R = rng_u32(&rng);
        uint32_t A9L = rng_u32(&rng), A9R = rng_u32(&rng);
        uint32_t A8L = rng_u32(&rng), A8R = A8L ^ S3E128_H32;
        uint32_t A11L = rng_u32(&rng);
        uint32_t dS0_A10 = s3e128_S0(A10R) - s3e128_S0(A10L);
        uint32_t dMaj10 = s3e128_maj32(A10R, A9R, A8R) - s3e128_maj32(A10L, A9L, A8L);
        uint32_t dE11 = 0u - (dS0_A10 + dMaj10);
        uint32_t dA10 = A10R - A10L;
        uint32_t dS0_A9 = s3e128_S0(A9R) - s3e128_S0(A9L);
        uint32_t A7, dMaj9, dE10, E10R, dE14, odd_w, odd_w2, ab;
        int r0;
        E11R = E11L + dE11;
        A7 = s3e128_S0(A10L) + s3e128_maj32(A10L, A9L, A8L) - A11L + E11L;
        dMaj9 = s3e128_maj32(A9R, A8R, A7) - s3e128_maj32(A9L, A8L, A7);
        dE10 = dA10 - dS0_A9 - dMaj9;
        E10R = E10L + dE10;
        dE14 = (dA10 << 1) + (s3e128_S1(E13R) - s3e128_S1(E13L)) - dS0_A9
             + (ch32_ref(E13R, E12R, E11R) - ch32_ref(E13L, E12L, E11L)) - dMaj9;
        /* Consistent RHS_r13 derived directly from Ch(E12, E11, E10) */
        {
            uint32_t K_A7 = s3e128_S0(A10L) + s3e128_maj32(A10L, A9L, A8L) - A11L;
            uint32_t RHS_D10 = dE14 - (dA10 << 1) - (s3e128_S1(E13R) - s3e128_S1(E13L)) + dS0_A9;
            uint32_t K_dE10 = dA10 - dS0_A9;
            uint32_t RHS_r13 = ch32_ref(E12R, E11R, E10R) - ch32_ref(E12L, E11L, E10L);
            int ab_core = -99;
            CHECK(s3_exact_128_u64x2_core(dE11, K_A7, E13L, E13R, E12L, E12R,
                                          A9L, A9R, A8L, A8R, RHS_D10, K_dE10, RHS_r13,
                                          0, &ab_core) == 1 && ab_core == 32,
                  "planted valid core FN (req_odd=0)");
            if (dE11 & 1u) {
                odd_planted++;
                CHECK(s3_exact_128_u64x2_core(dE11, K_A7, E13L, E13R, E12L, E12R,
                                              A9L, A9R, A8L, A8R, RHS_D10, K_dE10, RHS_r13,
                                              1, &ab_core) == 1 && ab_core == 32,
                      "planted odd core FN (req_odd=1)");
            } else {
                even_planted++;
                CHECK(s3_exact_128_u64x2_core(dE11, K_A7, E13L, E13R, E12L, E12R,
                                              A9L, A9R, A8L, A8R, RHS_D10, K_dE10, RHS_r13,
                                              1, &ab_core) == 0 && ab_core == -1,
                      "even dE11 must reject under req_odd=1 with abort_bit=-1");
            }
        }
        /* Wrapper API parity (including b0b0 req_odd=0/1 behavior) */
        odd_w = 99u; odd_w2 = 99u;
        r0 = s3_exact_128_u64x2(A10L, A10R, A9L, A9R, A8L, E13L, E13R, E12L, E12R, A11L,
                                dE14, dA10, dS0_A10, 0, (int *)&odd_w);
#if S3E128_ENABLE_SEED72
        {
            int r1 = s3_exact_128_u64x2_seed136(A10L, A10R, A9L, A9R, A8L, E13L, E13R, E12L, E12R, A11L,
                                                dE14, dA10, dS0_A10, 0, (int *)&odd_w2);
            CHECK(r0 == r1 && odd_w == odd_w2, "wrapper ALU vs seed136 mismatch (req_odd=0)");
        }
#endif
        CHECK(odd_w == (dE11 & 1u), "is_odd_out mismatch");
        ab = (uint32_t)s3_exact_128_u64x2(A10L, A10R, A9L, A9R, A8L, E13L, E13R, E12L, E12R, A11L,
                                           dE14, dA10, dS0_A10, 1, (int *)&odd_w2);
        if (!(dE11 & 1u)) {
            CHECK(ab == 0u, "wrapper req_odd=1 must reject even dE11");
        } else {
            CHECK((int)ab == r0, "wrapper req_odd=1 must match req_odd=0 on odd dE11");
        }
    }

    printf("[S3-EXACT-128] PASS: expand4=16/16 lut=18432/18432 rand=25000(sat=%d) planted=4000(odd=%d,even=%d) seed72=%d\n",
           sat_cnt, odd_planted, even_planted, S3E128_ENABLE_SEED72);
    return 0;
}
