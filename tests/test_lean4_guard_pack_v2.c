/*
 * tests/test_lean4_guard_pack_v2.c — Self-contained ISO C99 verification suite
 * for include/lean4_0fn_guard_pack_v2.h (405-clause Lean-4-proved 0-FN pack,
 * 100% backward-compatible with v1).
 *
 * Verifies with zero external fixture files (strict -std=c99 -O3 -Wall -Wextra
 * -Werror -pedantic and ASan+UBSan clean):
 *   1. Header version & master clause-count constants (47+60+70+70+78+80 = 405;
 *      136+102+98+41+28 = 405).
 *   2. SHA-256 R=39 v1 + v2 guards (b0, mod8/mod16, zeff, r11_dp_exact,
 *      r10_c9_b0_ok, r9_mod4/mod64, xa14_msb31_maj, joint_e8_low9, stacked_s4_v2):
 *      0 FN across 50,000 valid synthetic tuples + targeted kill & fail-open checks.
 *   3. SHA-256 R=38 Table 5 guards (q19_6bit across all 32 bit flips, dw25_bit0_odd):
 *      0 FN across 20,000 valid synthetic tuples + exact rejection checks.
 *   4. SHA-256 43R SFS v1 + v2 guards (addxor_exact Lipmaa-Moriai IFF, soliton
 *      0x00182087 b0, rotl4_24 MSB wrap + frozen carry-30): 0 FN + exact kills.
 *   5. BLAKE3 r=3 v1 + v2 guards (G seams, real-IV hi9/c2b0, R1_D4 band & dd1
 *      31-bit mask, G0-comp b2/cv4 parity): 0 FN + exact rejection checks.
 *   6. SHA-3-256 chi_5 / chi_5^{-1} / ker(theta) / RC[4] guards: exhaustive
 *      32x32 = 1,024 DDT transpose & kill counts (317 surv / 707 kill for both
 *      forward and inverse, 512/512 for 2-col ker(theta), 2/10 for RC[4] ox34).
 *
 * Attribution:
 *   Dariia Porechna (@dariolina, valid Yukon ef0e26f8-c821-488c-9326-8eaf0b223028),
 *   Lamb (@lamb356), CyberAxe (@Jbenisek), Devon Jonte, Omer Goldzweig (@omergoldz),
 *   Zz-Crypt.
 */
#include "lean4_0fn_guard_pack_v2.h"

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
    CHECK(L4GP_HEADER_VERSION == 2u, "expected header version 2");
    CHECK(L4GP_WAVE_H218_CLAUSES + L4GP_WAVE_H224_CLAUSES +
          L4GP_WAVE_H233B_CLAUSES + L4GP_WAVE_H242_CLAUSES == L4GP_V1_V4_TOTAL_CLAUSES,
          "v1..v4 wave counts must sum to 247");
    CHECK(L4GP_V1_V4_TOTAL_CLAUSES + L4GP_WAVE_H249_CLAUSES + L4GP_WAVE_H253_CLAUSES
          == L4GP_MASTER_TOTAL_CLAUSES,
          "v1..v6 wave counts must sum to 405");
    CHECK(L4GP_MASTER_TOTAL_CLAUSES == 405u, "expected 405 master clauses");
    CHECK(L4GP_PRIM_SHA256_R39 + L4GP_PRIM_SHA3_R6_R7 + L4GP_PRIM_BLAKE3_R3 +
          L4GP_PRIM_SHA256_SFS43 + L4GP_PRIM_SHA256_R38 == 405u,
          "primitive counts must sum to 405");
}

static void test_sha256_r39_v2(uint64_t *rng) {
    static const uint32_t C9_CASES[7] = {0u, 1u, 6u, 13u, 14u, 31u, 32u};
    const uint32_t H = 0x80000000u;
    int i;
    int r10_kills = 0;

    for (i = 0; i < 50000; i++) {
        uint32_t el11 = (uint32_t)xorshift64(rng);
        uint32_t er11 = (uint32_t)xorshift64(rng);
        uint32_t el10 = (uint32_t)xorshift64(rng);
        uint32_t er10 = (uint32_t)xorshift64(rng);
        uint32_t e9l  = (uint32_t)xorshift64(rng);
        uint32_t e9r  = (uint32_t)xorshift64(rng);
        uint32_t e8l  = (uint32_t)xorshift64(rng);
        uint32_t e8r  = e8l ^ H;
        uint32_t e7   = (uint32_t)xorshift64(rng);
        uint32_t e6   = (uint32_t)xorshift64(rng);
        uint32_t a8l  = (uint32_t)xorshift64(rng);
        uint32_t a8r  = a8l ^ H;
        uint32_t a7   = (uint32_t)xorshift64(rng);
        uint32_t a6   = (uint32_t)xorshift64(rng);
        uint32_t c9   = C9_CASES[i % 7];
        if (c9 == 32u) {
            e9r = e9l;
        } else if (c9 > 0u) {
            uint32_t mask = (1u << c9) - 1u;
            e9r = (e9r & ~mask) | (e9l & mask);
            e9r ^= (1u << c9);
        }
        uint32_t dE9 = e9r - e9l;
        uint32_t c9_eff = ctz32_ref(dE9);
        uint32_t rhs_r12 = ch32(er11, er10, e9r) - ch32(el11, el10, e9l);
        uint32_t rhs_r11 = ch32(er10, e9r, e8r) - ch32(el10, e9l, e8l);
        uint32_t dch10 = ch32(e9r, e8r, e7) - ch32(e9l, e8l, e7);
        uint32_t dE10 = (l4gp_sha_S1(e9r) - l4gp_sha_S1(e9l)) + dch10 + H;
        uint32_t dW9 = (uint32_t)xorshift64(rng);
        uint32_t dE9_r9 = dW9 + (l4gp_sha_S1(e8r) - l4gp_sha_S1(e8l))
                        + (ch32(e8r, e7, e6) - ch32(e8l, e7, e6));
        uint32_t a9l = (uint32_t)xorshift64(rng);
        uint32_t dA9 = dE9 + (l4gp_sha_S0(a8r) - l4gp_sha_S0(a8l))
                     + (l4gp_sha_maj(a8r, a7, a6) - l4gp_sha_maj(a8l, a7, a6));
        uint32_t a9r = a9l + dA9;

        uint32_t a14l = (uint32_t)xorshift64(rng);
        uint32_t a14r = a14l ^ H;
        uint32_t a13l = (uint32_t)xorshift64(rng);
        uint32_t a13r = (uint32_t)xorshift64(rng);
        uint32_t a12l = (uint32_t)xorshift64(rng);
        uint32_t a12r = (uint32_t)xorshift64(rng);
        a13r = (a13r & 0x7FFFFFFFu) | (a13l & H);
        a12r = (a12r & 0x7FFFFFFFu) | (a12l & H);
        uint32_t majL = l4gp_sha_maj(a14l, a13l, a12l);
        uint32_t majR = l4gp_sha_maj(a14r, a13r, a12r);
        uint32_t dmaj = majR - majL;
        uint32_t br31 = ((majR ^ majL ^ dmaj) >> 31u) & 1u;

        if (c9_eff >= 1u) {
            CHECK(l4gp_sha256_r39_stacked_s4(el10, er10, c9_eff, rhs_r11) == 1, "v1 stacked_s4 FN");
        }
        CHECK(l4gp_sha256_r39_r10_c9_b0_ok(el11, er11, el10, er10, rhs_r12, dE9, dE10) == 1,
              "r10_c9_b0_ok FN");
        /* Fail-open when dE9 is odd even with inverted dE10 bit 0 */
        if ((dE9 & 1u) != 0u) {
            CHECK(l4gp_sha256_r39_r10_c9_b0_ok(el11, er11, el10, er10, rhs_r12, dE9, dE10 ^ 1u) == 1,
                  "r10_c9_b0_ok must fail open when dE9 odd");
        }
        if (c9_eff >= 1u) {
            CHECK(l4gp_sha256_r39_stacked_s4_v2(el11, er11, el10, er10, rhs_r12, rhs_r11, c9_eff, dE9, dE10) == 1,
                  "stacked_s4_v2 FN");
        }
        CHECK(l4gp_sha256_r39_r9_mod4_ok(dE9_r9, dW9) == 1, "r9_mod4 FN");
        CHECK(l4gp_sha256_r39_r9_mod64_ok(dE9_r9, dW9) == 1, "r9_mod64 FN");
        CHECK(l4gp_sha256_r39_xa14_msb31_maj_ok(a14l, a14r, a13l, a13r, a12l, a12r,
                                                (dmaj >> 31u) & 1u, br31) == 1,
              "xa14_msb31_maj FN");
        /* Fail-open when xA14[31] == 0 */
        CHECK(l4gp_sha256_r39_xa14_msb31_maj_ok(a14l, a14l, a13l, a13r, a12l, a12r,
                                                ((dmaj >> 31u) & 1u) ^ 1u, br31) == 1,
              "xa14_msb31_maj must fail open when xA14[31]==0");
        CHECK(l4gp_sha256_r39_joint_e8_low9_ok(a9l, a9r, dE9) == 1, "joint_e8_low9 FN");
    }

    CHECK(l4gp_sha256_r39_r9_mod4_ok(0u, 2u) == 0, "r9_mod4 kill");
    CHECK(l4gp_sha256_r39_r9_mod64_ok(0u, 32u) == 0, "r9_mod64 kill");
    CHECK(l4gp_sha256_r39_joint_e8_low9_ok(0u, 256u, 0u) == 0, "joint_e8_low9 kill");
    CHECK(l4gp_sha256_r39_xa14_msb31_maj_ok(0u, H, 0u, 0u, 0u, 0u, 1u, 0u) == 0, "xa14_msb31_maj kill");
    CHECK(l4gp_sha256_r39_r10_c9_b0_ok(0u, 0u, 0u, 0u, 0u, 0x40u, 1u) == 0, "r10_c9_b0 kill");

    for (i = 0; i < 4096; i++) {
        uint32_t el11 = (uint32_t)xorshift64(rng);
        uint32_t er11 = (uint32_t)xorshift64(rng);
        uint32_t el10 = (uint32_t)xorshift64(rng);
        uint32_t er10 = (uint32_t)xorshift64(rng);
        uint32_t rhs12 = (uint32_t)xorshift64(rng);
        uint32_t dE9 = (uint32_t)xorshift64(rng) & ~0x3Fu;
        uint32_t dE10 = (uint32_t)xorshift64(rng);
        if (!l4gp_sha256_r39_r10_c9_b0_ok(el11, er11, el10, er10, rhs12, dE9, dE10)) r10_kills++;
    }
    CHECK(r10_kills > 100, "r10_c9_b0 should kill random dead candidates");
    printf("[GUARD-PACK-V2] SHA-256 R=39: 50000 valid 0-FN, r10_rand_kill=%d/4096\n", r10_kills);
}

static void test_sha256_r38_table5(uint64_t *rng) {
    int i;
    uint32_t b;
    for (i = 0; i < 20000; i++) {
        uint32_t e18  = (uint32_t)xorshift64(rng);
        uint32_t e17L = (uint32_t)xorshift64(rng);
        uint32_t e16L = (uint32_t)xorshift64(rng);
        uint32_t e17R = e17L ^ L4GP_R38_T5_XE17_DOM;
        uint32_t e16R = e16L ^ L4GP_R38_T5_XE16_DOM;
        uint32_t chL  = ch32(e18, e17L, e16L);
        uint32_t chR  = ch32(e18, e17R, e16R);
        CHECK(l4gp_sha256_r38_table5_q19_6bit_ok(e18, chL, chR) == 1, "r38 q19_6bit FN");
        if (i < 64) {
            for (b = 0u; b < 32u; b++) {
                CHECK(l4gp_sha256_r38_table5_q19_6bit_ok(e18, chL, chR ^ (1u << b)) == 0,
                      "r38 q19_6bit must reject every 1-bit flip");
            }
        }
        uint32_t w10L = (uint32_t)xorshift64(rng);
        uint32_t w23L = (uint32_t)xorshift64(rng);
        uint32_t w10R = w10L ^ L4GP_R38_T5_XOR10;
        uint32_t w23R = w23L ^ L4GP_R38_T5_XOR23;
        CHECK(l4gp_sha256_r38_dw25_bit0_odd_ok(w10L, w10R, w23L, w23R) == 1, "r38 dw25_bit0_odd FN");
    }
    CHECK(l4gp_sha256_r38_dw25_bit0_odd_ok(0u, 0u, 0u, 0u) == 0, "r38 dw25_bit0_odd kill");
    printf("[GUARD-PACK-V2] SHA-256 R=38 Table5: 20000 valid 0-FN, 32/32 bit-flip rejects\n");
}

static void test_sfs43_v2(uint64_t *rng) {
    uint32_t e0, f0, g0, a, b, c;
    int i, rand_kills = 0;
    for (e0 = 0u; e0 < 2u; e0++) {
        for (f0 = 0u; f0 < 2u; f0++) {
            for (g0 = 0u; g0 < 2u; g0++) {
                uint32_t chL = e0 ? f0 : g0;
                uint32_t chR = (!e0) ? f0 : g0;
                CHECK(l4gp_sha256_sfs43_soliton_00182087_b0_ok(f0, g0, chL ^ chR) == 1,
                      "sfs43 soliton FN");
                CHECK(l4gp_sha256_sfs43_soliton_00182087_b0_ok(f0, g0, (chL ^ chR) ^ 1u) == 0,
                      "sfs43 soliton kill");
            }
        }
    }
    for (a = 0u; a < 2u; a++) {
        for (b = 0u; b < 2u; b++) {
            for (c = 0u; c < 2u; c++) {
                uint32_t s = a ^ (b ^ 1u) ^ c;
                CHECK(l4gp_sha256_sfs43_rotl4_24_wrap_ok(s, s, c, c, 1u) == 1, "sfs43 rotl4_24 FN");
                CHECK(l4gp_sha256_sfs43_rotl4_24_wrap_ok(s, s ^ 1u, c, c, 0u) == 0, "sfs43 rotl4_24 sign kill");
                CHECK(l4gp_sha256_sfs43_rotl4_24_wrap_ok(s, s, c, c ^ 1u, 1u) == 0, "sfs43 rotl4_24 c30 kill");
            }
        }
    }
    for (i = 0; i < 20000; i++) {
        uint32_t e = (uint32_t)xorshift64(rng);
        uint32_t dk = (uint32_t)xorshift64(rng);
        uint32_t dw18 = (uint32_t)xorshift64(rng);
        uint32_t dw16 = (uint32_t)xorshift64(rng);
        CHECK(l4gp_sfs43_stacked(dk, (e + dk) ^ e, dw18, dw16, 0u - (dw18 + dw16)) == 1,
              "sfs43 stacked FN");
        if (!l4gp_sfs43_addxor_exact((uint32_t)xorshift64(rng), (uint32_t)xorshift64(rng))) rand_kills++;
    }
    CHECK(rand_kills > 19900, "addxor_exact >99% random kill");
    printf("[GUARD-PACK-V2] SHA-256 43R SFS v2: 20000 valid 0-FN, rand_kill=%d/20000\n", rand_kills);
}

static void test_blake3_v2(uint64_t *rng) {
    int i;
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
        CHECK(l4gp_blake3_r3_stacked_universal(a, b, c, d, mx, my, a1, d1, c1, b1, a2, d2, c2, b2) == 1,
              "b3 stacked universal FN");
        /* G0-comp invariant pair preserving c1, c2 */
        uint32_t bR = (uint32_t)xorshift64(rng);
        uint32_t b1R = l4gp_rotr32(bR ^ c1, 12u);
        uint32_t b2R = l4gp_rotr32(b1R ^ c2, 7u);
        CHECK(l4gp_blake3_r3_g0_comp_b2_cv4_parity_ok(b2, b2R, b, bR) == 1, "b3 g0_comp FN");
        CHECK(l4gp_blake3_r3_g0_comp_b2_cv4_parity_ok(b2, b2R ^ 1u, b, bR) == 0, "b3 g0_comp kill");
    }
    CHECK(l4gp_blake3_r3_r1d4_a1_band_ok(0x03F80000u, 0x00000000u, 0x0007F800u, 0x01F80000u) == 1,
          "b3 r1d4 band pass");
    CHECK(l4gp_blake3_r3_r1d4_a1_band_ok(0x03F00000u, 0x00000000u, 0x0007F800u, 0x01F80000u) == 0,
          "b3 r1d4 band kill");
    CHECK(l4gp_blake3_r3_r1d4_dd1_mask_ok(0x00000000u, 0x87F80000u) == 1, "b3 r1d4 dd1 pass");
    CHECK(l4gp_blake3_r3_r1d4_dd1_mask_ok(0x08000000u, 0x87F80000u) == 1, "b3 r1d4 dd1 bit27 dc pass");
    CHECK(l4gp_blake3_r3_r1d4_dd1_mask_ok(0x00000000u, 0x07F80000u) == 0, "b3 r1d4 dd1 kill");
    CHECK(l4gp_blake3_r0c0_c2_hi9_realiv(0x7C000000u) == 1, "b3 hi9 pass");
    CHECK(l4gp_blake3_r0c0_c2_hi9_realiv(0u) == 0, "b3 hi9 kill");
    printf("[GUARD-PACK-V2] BLAKE3 r=3 v2: 20000 valid 0-FN, band/dd1/g0comp PASS\n");
}

static void test_sha3_v2(void) {
    uint32_t ddt[32] = {0};
    uint32_t a, b, dx, dy;
    int surv = 0, kill_inv = 0, kill_kt = 0, kt_single_even = 0, kill_rc4 = 0;

    for (a = 0u; a < 32u; a++) {
        uint8_t ya = l4gp_chi5((uint8_t)a);
        if (l4gp_sha3_ker_theta_single_col_even((uint8_t)a)) kt_single_even++;
        for (b = 0u; b < 32u; b++) {
            uint8_t yb = l4gp_chi5((uint8_t)b);
            uint8_t dx_ab = (uint8_t)(a ^ b);
            uint8_t dy_ab = (uint8_t)(ya ^ yb);
            ddt[dx_ab] |= (1u << dy_ab);
            CHECK(l4gp_sha3_chi5inv_diff_possible_u5(dx_ab, dy_ab) == 1, "chi5inv FN");
            int exact_kt = ((l4gp_pop5((uint8_t)a) ^ l4gp_pop5((uint8_t)b)) & 1u) == 0u;
            int got_kt = l4gp_sha3_ker_theta_col_parity_ok((uint8_t)a, (uint8_t)b);
            CHECK(got_kt == exact_kt, "ker_theta 2col mismatch");
            if (!got_kt) kill_kt++;
        }
    }
    for (dx = 0u; dx < 32u; dx++) {
        CHECK(ddt[dx] == L4GP_CHI5_DDT_MASK[dx], "chi5 fwd DDT mismatch");
        for (dy = 0u; dy < 32u; dy++) {
            int fwd = l4gp_sha3_chi5_ddt_exact_tbl(L4GP_CHI5_DDT_MASK, (uint8_t)dx, (uint8_t)dy);
            int inv = l4gp_sha3_chi5inv_diff_possible_u5((uint8_t)dx, (uint8_t)dy);
            CHECK(fwd == inv, "chi5inv must equal transpose of chi5 fwd DDT");
            if (inv) surv++;
            else kill_inv++;
        }
    }
    for (a = 0u; a < 2u; a++) {
        for (b = 0u; b < 5u; b++) {
            int ok = l4gp_sha3_r7_rc4_ox34_b0_ok((uint8_t)a, (uint8_t)b);
            int want = !(a == 1u && (b == 3u || b == 4u));
            CHECK(ok == want, "rc4 ox34 mismatch");
            if (!ok) kill_rc4++;
        }
    }
    CHECK(surv == 317 && kill_inv == 707, "expected 317/707 chi5inv DDT");
    CHECK(kt_single_even == 16 && kill_kt == 512, "expected 16 single / 512 2col ker_theta");
    CHECK(kill_rc4 == 2, "expected 2/10 rc4 ox34 kills");
    printf("[GUARD-PACK-V2] SHA-3 v2: chi5inv=317/707, ker_theta=512/1024, rc4=2/10 (0 FN)\n");
}

int main(void) {
    uint64_t rng = 0x2026122183cafe02ULL;
    test_constants();
    test_sha256_r39_v2(&rng);
    test_sha256_r38_table5(&rng);
    test_sfs43_v2(&rng);
    test_blake3_v2(&rng);
    test_sha3_v2();
    printf("TEST_LEAN4_GUARD_PACK_V2 PASS (0 FN, 0 failures)\n");
    return 0;
}
