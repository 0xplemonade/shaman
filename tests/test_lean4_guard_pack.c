/*
 * tests/test_lean4_guard_pack.c — Self-contained ISO C99 verification suite
 * for include/lean4_0fn_guard_pack.h (247-clause Lean-4-proved 0-FN pack).
 *
 * Verifies:
 *   1. Master clause-count constants (47 + 60 + 70 + 70 = 247).
 *   2. SHA-256 R=39 Stage-4/5 guards (b0_parity, mod8/mod16, zeff_screen,
 *      r11_dp_exact, stacked_s4, r11_r12_w_b0/exact): 0 FN across 50,000 valid
 *      tuples spanning c9 in {0,1,6,13,14,31,32} + targeted dead-case kills
 *      (including bit-31 parity flip and ctz/mod8/mod16 kills).
 *   3. SHA-256 43R SFS guards (addxor_b0_parity, addxor_exact Lipmaa-Moriai,
 *      dead_rot_b0, basec_sum_zero, sfs43_stacked): 0 FN across 50,000 valid
 *      pairs + exactness check against brute force on 6-bit words.
 *   4. BLAKE3 r=3 G-function & real-IV guards: 0 FN across 20,000 valid G calls
 *      + differential b0 parity + explicit rejection tests.
 *   5. SHA-3-256 chi_5 guards: exhaustive 32x32 = 1,024 (dx, dy) DDT verification
 *      (bitmap parity, 317 surviving / 707 killed, exact MUS & affine kill
 *      counts) + exhaustive 1,024 bilinear y0 checks.
 *
 * Attribution:
 *   Dariia Porechna (@dariolina, valid Yukon ef0e26f8-c821-488c-9326-8eaf0b223028),
 *   Lamb (@lamb356), CyberAxe (@Jbenisek), Devon Jonte, Omer Goldzweig (@omergoldz),
 *   Zz-Crypt.
 */
#include "lean4_0fn_guard_pack.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static uint32_t ctz32_ref(uint32_t x) {
    uint32_t c = 0u;
    if (x == 0u) return 32u;
    while (((x >> c) & 1u) == 0u) c++;
    return c;
}

static uint32_t ch32(uint32_t e, uint32_t f, uint32_t g) {
    return (e & f) ^ ((~e) & g);
}

static void fail(const char *msg, int line) {
    fprintf(stderr, "FAIL line %d: %s\n", line, msg);
    exit(1);
}

#define CHECK(cond, msg) do { if (!(cond)) fail((msg), __LINE__); } while (0)

static void test_constants(void) {
    CHECK(L4GP_WAVE_H218_CLAUSES + L4GP_WAVE_H224_CLAUSES +
          L4GP_WAVE_H233B_CLAUSES + L4GP_WAVE_H242_CLAUSES == L4GP_MASTER_TOTAL_CLAUSES,
          "wave counts must sum to 247");
    CHECK(L4GP_MASTER_TOTAL_CLAUSES == 247u, "expected 247 master clauses");
}

static void test_sha256_r39(uint64_t *rng) {
    static const uint32_t C9_CASES[7] = {0u, 1u, 6u, 13u, 14u, 31u, 32u};
    const uint32_t H = 0x80000000u;
    int i;
    int zeff_kills = 0, dp_kills = 0;

    for (i = 0; i < 50000; i++) {
        uint32_t el10 = (uint32_t)xorshift64(rng);
        uint32_t er10 = (uint32_t)xorshift64(rng);
        uint32_t e9l  = (uint32_t)xorshift64(rng);
        uint32_t e9r  = (uint32_t)xorshift64(rng);
        uint32_t e8l  = (uint32_t)xorshift64(rng);
        uint32_t e8r  = e8l ^ H;
        uint32_t c9   = C9_CASES[i % 7];
        if (c9 == 32u) {
            e9r = e9l;
        } else if (c9 > 0u) {
            uint32_t mask = (1u << c9) - 1u;
            e9r = (e9r & ~mask) | (e9l & mask);
            e9r ^= (1u << c9);
        }
        if ((i & 3) == 0) {
            /* Force low frozen xE10 zero-runs to exercise b0/mod8/mod16/zeff. */
            uint32_t p = (uint32_t)(i & 7);
            uint32_t pm = (p == 0u) ? 0u : ((1u << p) - 1u);
            er10 = (er10 & ~pm) | (el10 & pm);
        }
        if ((i & 31) == 0) {
            /* Exercise bit-31 (0,0) parity flip. */
            el10 &= ~H;
            er10 &= ~H;
        }
        uint32_t dE9 = e9r - e9l;
        uint32_t c9_eff = ctz32_ref(dE9);
        uint32_t rhs_r11 = ch32(er10, e9r, e8r) - ch32(el10, e9l, e8l);
        uint32_t dW11 = (uint32_t)xorshift64(rng);
        uint32_t dE11 = rhs_r11 + dW11 + (l4gp_sha_S1(er10) - l4gp_sha_S1(el10));
        uint32_t wL12 = (uint32_t)xorshift64(rng);
        uint32_t wR12 = (uint32_t)xorshift64(rng);
        uint32_t dW11_exact = 0u - (l4gp_sha_s0(wR12) - l4gp_sha_s0(wL12));

        if (c9_eff >= 1u) {
            CHECK(l4gp_sha256_r39_e202_b0_parity(el10, er10, dE11, dW11) == 1, "e202_b0 FN");
            CHECK(l4gp_sha256_r39_b0_parity_rhs(el10, er10, rhs_r11) == 1, "b0_parity_rhs FN");
        }
        if (c9_eff >= 3u) {
            CHECK(l4gp_sha256_r39_zeff_mod8_ctz3(el10, er10, rhs_r11) == 1, "mod8 FN");
        }
        if (c9_eff >= 4u) {
            CHECK(l4gp_sha256_r39_zeff_mod16_ctz4(el10, er10, rhs_r11) == 1, "mod16 FN");
        }
        CHECK(l4gp_sha256_r39_zeff_screen(el10, er10, c9_eff, rhs_r11) == 1, "zeff_screen FN");
        CHECK(l4gp_sha256_r39_r11_dp_exact(el10, er10, c9_eff, rhs_r11) == 1, "r11_dp_exact FN");
        if (c9_eff >= 1u) {
            CHECK(l4gp_sha256_r39_stacked_s4(el10, er10, c9_eff, rhs_r11) == 1, "stacked_s4 FN");
        }
        CHECK(l4gp_sha256_r39_r11_r12_w_b0(dW11_exact, wL12, wR12) == 1, "r11_r12_w_b0 FN");
        CHECK(l4gp_sha256_r39_r11_r12_w_exact(dW11_exact, wL12, wR12) == 1, "r11_r12_w_exact FN");
    }

    /* Targeted dead-case rejection checks (including bit-31 parity flip!). */
    CHECK(l4gp_sha256_r39_b0_parity_rhs(0u, 0u, 1u) == 0, "b0 should kill odd rhs");
    CHECK(l4gp_sha256_r39_zeff_mod8_ctz3(0x00000000u, 0x00000008u, 4u) == 0, "mod8 kill");
    CHECK(l4gp_sha256_r39_zeff_mod16_ctz4(0x00000000u, 0x00000010u, 8u) == 0, "mod16 kill");
    CHECK(l4gp_sha256_r39_zeff_screen(0u, 0u, 6u, 0x00000001u) == 0, "zeff kill");
    /* All-zero (el10=er10=0) => dCh[0..30]=0, dCh[31]=±1 => rhs=0 is UNSAT at bit 31! */
    CHECK(l4gp_sha256_r39_r11_dp_exact(0u, 0u, 6u, 0u) == 0, "r11_dp_exact msb31 flip kill");
    CHECK(l4gp_sha256_r39_r11_dp_exact(0u, 0u, 6u, H) == 1, "r11_dp_exact msb31 valid");
    CHECK(l4gp_sha256_r39_r11_r12_w_b0(1u, 0u, 0u) == 0, "r11_r12_w_b0 kill");

    for (i = 0; i < 4096; i++) {
        uint32_t el10 = (uint32_t)xorshift64(rng);
        uint32_t er10 = (uint32_t)xorshift64(rng);
        uint32_t rhs  = (uint32_t)xorshift64(rng);
        if (!l4gp_sha256_r39_zeff_screen(el10, er10, 6u, rhs)) zeff_kills++;
        if (!l4gp_sha256_r39_r11_dp_exact(el10, er10, 6u, rhs)) dp_kills++;
    }
    CHECK(zeff_kills > 2000 && dp_kills >= zeff_kills, "random kill sanity");
    printf("[GUARD-PACK] SHA-256 R=39: 50000 valid 0-FN, zeff_rand_kill=%d/4096 dp_rand_kill=%d/4096\n",
           zeff_kills, dp_kills);
}

static void test_sfs43(uint64_t *rng) {
    int i;
    int rand_kills = 0;

    for (i = 0; i < 50000; i++) {
        uint32_t e  = (uint32_t)xorshift64(rng);
        uint32_t dk = (uint32_t)xorshift64(rng);
        uint32_t xm = (e + dk) ^ e;
        uint32_t dw18 = (uint32_t)xorshift64(rng);
        uint32_t dw16 = (uint32_t)xorshift64(rng);
        uint32_t base_c = 0u - (dw18 + dw16);
        CHECK(l4gp_sfs43_addxor_b0_parity(dk, xm) == 1, "sfs43 b0 FN");
        CHECK(l4gp_sfs43_addxor_exact(dk, xm) == 1, "sfs43 addxor_exact FN");
        CHECK(l4gp_sfs43_basec_sum_zero(dw18, dw16, base_c) == 1, "sfs43 basec FN");
        CHECK(l4gp_sfs43_stacked(dk, xm, dw18, dw16, base_c) == 1, "sfs43 stacked FN");
    }

    /* Brute-force exactness check of 32-bit Lipmaa-Moriai add_xor on low 6-bit dk (dk<64, xm<128):
     * because dk[6]==0, any carry out of bit 5 sets xm[6]=1 and stops before bit 7. */
    for (uint32_t dk = 0u; dk < 64u; dk++) {
        for (uint32_t xm = 0u; xm < 128u; xm++) {
            int exists = 0;
            for (uint32_t e = 0u; e < 128u; e++) {
                if (((e + dk) ^ e) == xm) {
                    exists = 1;
                    break;
                }
            }
            CHECK(l4gp_sfs43_addxor_exact(dk, xm) == exists, "addxor_exact IFF mismatch on 6-bit");
        }
    }

    CHECK(l4gp_sfs43_dead_rot_b0(0u, 1u) == 0, "dead_rot_b0 kill");
    CHECK(l4gp_sfs43_dead_rot_b0(1u, 1u) == 1, "dead_rot_b0 pass");
    CHECK(l4gp_sfs43_basec_sum_zero(1u, 2u, 0u) == 0, "basec_sum_zero kill");

    for (i = 0; i < 65536; i++) {
        uint32_t dk = (uint32_t)xorshift64(rng);
        uint32_t xm = (uint32_t)xorshift64(rng);
        if (!l4gp_sfs43_addxor_exact(dk, xm)) rand_kills++;
    }
    CHECK(rand_kills > 65000, "addxor_exact should kill >99% random pairs");
    printf("[GUARD-PACK] SHA-256 43R SFS: 50000 valid 0-FN, IFF=8192/8192, rand_kill=%d/65536\n",
           rand_kills);
}

static void test_blake3(uint64_t *rng) {
    int i;
    int hi9_kills = 0;

    for (i = 0; i < 20000; i++) {
        uint32_t a = (uint32_t)xorshift64(rng);
        uint32_t b = (uint32_t)xorshift64(rng);
        uint32_t c = (uint32_t)xorshift64(rng);
        uint32_t d = (uint32_t)xorshift64(rng);
        uint32_t mx = (uint32_t)xorshift64(rng);
        uint32_t my = (uint32_t)xorshift64(rng);
        uint32_t a1 = a + b + mx;
        uint32_t d1 = l4gp_rotr32(d ^ a1, 16u);
        uint32_t c1 = c + d1;
        uint32_t b1 = l4gp_rotr32(b ^ c1, 12u);
        uint32_t a2 = a1 + b1 + my;
        uint32_t d2 = l4gp_rotr32(d1 ^ a2, 8u);
        uint32_t c2 = c1 + d2;
        uint32_t b2 = l4gp_rotr32(b1 ^ c2, 7u);

        CHECK(l4gp_blake3_g_rot8_c2_seam(d1, a2, c1, d2, c2) == 1, "b3 rot8 seam FN");
        CHECK(l4gp_blake3_r3_stacked_universal(a, b, c, d, mx, my, a1, d1, c1, b1, a2, d2, c2, b2) == 1,
              "b3 stacked universal FN");
        CHECK(l4gp_blake3_r3_stacked_universal(a, b, c, d, mx, my, a1, d1, c1, b1, a2, d2, c2 ^ 1u, b2) == 0,
              "b3 stacked should reject corrupted c2");

        uint32_t aB = (uint32_t)xorshift64(rng);
        uint32_t bB = (uint32_t)xorshift64(rng);
        uint32_t mB = (uint32_t)xorshift64(rng);
        uint32_t a1B = aB + bB + mB;
        CHECK(l4gp_blake3_add3_diff_b0_parity(aB - a, bB - b, mB - mx, a1B - a1) == 1,
              "b3 diff b0 parity FN");

        if (!l4gp_blake3_r0c0_c2_hi9_realiv((uint32_t)xorshift64(rng))) hi9_kills++;
    }

    CHECK(l4gp_blake3_add3_carry_mus_bit(0u, 0u, 0u, 0u, 1u, 1u) == 0, "add3_carry_mus kill");
    CHECK(l4gp_blake3_add3_carry_mus_bit(0u, 1u, 0u, 0u, 1u, 1u) == 1, "add3_carry_mus pass");
    CHECK(l4gp_blake3_r0c0_c2_b20_21_xor1(0x00200000u) == 1, "b20_21 xor1 pass");
    CHECK(l4gp_blake3_r0c0_c2_b20_21_xor1(0x00300000u) == 0, "b20_21 xor1 kill");
    CHECK(l4gp_blake3_r0c0_c2_hi9_realiv(0x7C000000u) == 1, "hi9 realiv pass");
    CHECK(l4gp_blake3_r0c0_c2_hi9_realiv(0x00000000u) == 0, "hi9 realiv kill");
    CHECK(l4gp_blake3_r0c2_c2_b0_realiv(0x00000002u) == 1, "r0c2 b0 pass");
    CHECK(l4gp_blake3_r0c2_c2_b0_realiv(0x00000003u) == 0, "r0c2 b0 kill");
    CHECK(hi9_kills > 19800, "hi9 realiv should kill ~99.8% random");
    printf("[GUARD-PACK] BLAKE3 r=3: 20000 valid 0-FN, hi9_rand_kill=%d/20000\n", hi9_kills);
}

static void test_sha3_chi5(void) {
    uint32_t ddt[32] = {0};
    int surv = 0, kill_bij = 0, kill_mus = 0, kill_aff = 0, kill_ddt = 0;
    uint32_t a, b, dx, dy;

    /* Build ground-truth DDT bitmap and check bilinear parity exhaustively. */
    for (a = 0u; a < 32u; a++) {
        uint8_t ya = l4gp_chi5((uint8_t)a);
        for (b = 0u; b < 32u; b++) {
            uint8_t yb = l4gp_chi5((uint8_t)b);
            uint8_t dx_ab = (uint8_t)(a ^ b);
            uint8_t dy_ab = (uint8_t)(ya ^ yb);
            uint8_t q = (uint8_t)(ya ^ yb ^ l4gp_chi5(dx_ab) ^ l4gp_chi5(0u));
            ddt[dx_ab] |= (1u << dy_ab);
            CHECK(l4gp_sha3_chi5_bilin_y0_ok((uint8_t)a, (uint8_t)b, q) == 1, "chi5 bilin_y0 FN");
        }
    }

    for (dx = 0u; dx < 32u; dx++) {
        CHECK(ddt[dx] == L4GP_CHI5_DDT_MASK[dx], "L4GP_CHI5_DDT_MASK mismatch");
        for (dy = 0u; dy < 32u; dy++) {
            int feas = (int)((ddt[dx] >> dy) & 1u);
            int p_bij = l4gp_sha3_chi5_biject_zero((uint8_t)dx, (uint8_t)dy);
            int p_mus = l4gp_sha3_chi5_ddt_mus_cyclic((uint8_t)dx, (uint8_t)dy);
            int p_aff = l4gp_sha3_chi5_affine_law((uint8_t)dx, (uint8_t)dy);
            int p_ddt = l4gp_sha3_chi5_stacked(L4GP_CHI5_DDT_MASK, (uint8_t)dx, (uint8_t)dy);
            if (feas) {
                CHECK(p_bij && p_mus && p_aff && p_ddt, "chi5 0-FN violation on feasible (dx, dy)");
                surv++;
            }
            if (!p_bij) kill_bij++;
            if (!p_mus) kill_mus++;
            if (!p_aff) kill_aff++;
            if (!p_ddt) kill_ddt++;
            CHECK(p_ddt == feas, "chi5 stacked must match exact DDT");
        }
    }

    CHECK(surv == 317 && kill_ddt == 707, "expected 317 surviving / 707 killed chi5 DDT pairs");
    CHECK(kill_bij == 62 && kill_mus == 231 && kill_aff == 451, "expected exact chi5 kill counts");
    printf("[GUARD-PACK] SHA-3 chi_5: exhaustive 1024/1024 0-FN, surv=317 kill=707 (bij=%d mus=%d aff=%d)\n",
           kill_bij, kill_mus, kill_aff);
}

int main(void) {
    uint64_t rng = 0x2026122182cafe01ULL;
    test_constants();
    test_sha256_r39(&rng);
    test_sfs43(&rng);
    test_blake3(&rng);
    test_sha3_chi5();
    printf("TEST_LEAN4_GUARD_PACK PASS (0 FN, 0 failures)\n");
    return 0;
}
