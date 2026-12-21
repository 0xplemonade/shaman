/*
 * tests/test_dw18_modnaf1_inv.c -- Self-contained strict ISO C99 verification
 * suite for include/dw18_modnaf1_inv.h (exact O(1) algebraic & O(32)
 * carry-automaton preimage inverters for SHA-256 R=39 dW[18] T=0 and
 * mod_naf <= 1, plus joint R10 dCh10 carry intersection).
 *
 * Verifies with zero external fixture files (compiles cleanly under
 * -std=c99 -O2 -Wall -Wextra -Wpedantic -Werror and -march=x86-64 0-AVX):
 *   1. Exhaustive E8L brute-force parity (256 random (E10L, E10R, rBase) tuples
 *      with hw(xE10) <= 12 covering all 4 bit-31 combos) for dw18_exact_t0_inv
 *      (O(1) & O(32)), exact affine fiber reconstruction & cardinality,
 *      dw18_modnaf1_dp / dw18_modnaf1_fast / dw18_modnaf1_mask + witness
 *      verification.
 *   2. Exhaustive joint (E8L, E7L) brute-force parity (64 tuples including
 *      bit-31 E8R[31] = ~E8L[31] and all (E9L[31], E9R[31]) combos, planted
 *      SAT & random UNSAT) for dw18_t0_with_r10_carry_dp, singlepass, witness,
 *      and dw18_modnaf1_with_r10_carry_dp.
 *   3. 10,000 random 32-bit parity checks between O(1) closed form and O(32)
 *      carry automata (0 mismatches), plus edge cases (xE10=0, xE10=~0,
 *      s0=0, s0=~0, bad=MSB, H219 sign wrapper).
 *   4. Constructive real-core anchor witness check (0 failures).
 *
 * Attribution:
 *   - Lamb (@lamb356): Waves 64-84 JointE8DP, eq_d27z, ctz freeze, and
 *     dW[18] Inverse-MITM telescope.
 *   - CyberAxe (@Jbenisek): start_step=13 6-stage zero-rotation closer.
 *   - Dariia Porechna (@dariolina, valid Yukon submission
 *     ef0e26f8-c821-488c-9326-8eaf0b223028): foundational SHA-256
 *     Double-Claw / < 2^80 collision track.
 *   - Devon Jonte (devonjonte/hash-collision-frontier): BLAKE3 differential
 *     frontier lineage.
 */
#include "dw18_modnaf1_inv.h"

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

static void fail(const char *msg, int line) {
    fprintf(stderr, "FAIL line %d: %s\n", line, msg);
    exit(1);
}

#define CHECK(cond, msg) do { if (!(cond)) fail((msg), __LINE__); } while (0)

static int is_modnaf1_u32(uint32_t d) {
    if (d == 0u) return 1;
    if ((d & (d - 1u)) == 0u) return 1;           /* +2^j */
    uint32_t nd = 0u - d;
    if ((nd & (nd - 1u)) == 0u) return 1;         /* -2^j */
    return 0;
}

static uint32_t mask_bits_of_diff(uint32_t d) {
    uint32_t m = 0u;
    if (d == 0u) m |= 1u;
    if (d != 0u && (d & (d - 1u)) == 0u) m |= 2u;
    {
        uint32_t nd = 0u - d;
        if (nd != 0u && (nd & (nd - 1u)) == 0u) m |= 4u;
    }
    return m;
}

static uint32_t signed_pow2(int sign, uint32_t j) {
    if (sign == 0) return 0u;
    CHECK(j < 32u, "witness j out of range");
    return (sign > 0) ? (1u << j) : (0u - (1u << j));
}

static uint32_t sample_sparse_mask(uint64_t *st, unsigned max_hw, int force_b31) {
    unsigned hw = (unsigned)(rng_u32(st) % (max_hw + 1u));
    uint32_t mask = 0u;
    unsigned i;
    if (force_b31 == 1) {
        mask |= DW18I_H32;
        if (hw > 0u) hw--;
    }
    for (i = 0u; i < hw * 4u && dw18i_popcnt32(mask) < hw + (force_b31 == 1 ? 1u : 0u); i++) {
        unsigned b = (unsigned)(rng_u32(st) % (force_b31 == 0 ? 31u : 32u));
        mask |= (1u << b);
    }
    return mask;
}

static uint32_t spread_bits(uint32_t idx, const uint8_t *pos, unsigned n) {
    uint32_t v = 0u;
    unsigned i;
    for (i = 0u; i < n; i++) {
        if ((idx >> i) & 1u) v |= (1u << pos[i]);
    }
    return v;
}

static unsigned collect_bits(uint32_t mask, uint8_t out_pos[32]) {
    unsigned n = 0u, b;
    for (b = 0u; b < 32u; b++) {
        if ((mask >> b) & 1u) out_pos[n++] = (uint8_t)b;
    }
    return n;
}

static uint32_t r10_dch10_eval(uint32_t e9l, uint32_t e9r, uint32_t e8l, uint32_t e7l) {
    return dw18i_ch32(e9r, e8l ^ DW18I_H32, e7l) - dw18i_ch32(e9l, e8l, e7l);
}

static void verify_witness_dw18(uint32_t el10, uint32_t er10, uint32_t r_base,
                                uint32_t mask_o1) {
    uint32_t e8l = 0u, j = 0u;
    int sign = 0;
    int w_ok = dw18_modnaf1_witness(el10, er10, r_base, &e8l, &sign, &j);
    CHECK(w_ok == (mask_o1 != 0u), "dw18_modnaf1_witness reachability mismatch");
    if (w_ok) {
        uint32_t expected_d = signed_pow2(sign, j);
        uint32_t got_d = dw18i_ch_term(el10, er10, e8l) + r_base;
        CHECK(sign == 0 || sign == 1 || sign == -1, "invalid witness sign");
        CHECK(got_d == expected_d, "dw18_modnaf1_witness equation mismatch");
        CHECK((mask_o1 & mask_bits_of_diff(got_d)) != 0u,
              "dw18_modnaf1_witness mask bit mismatch");
        if (mask_o1 & 1u) CHECK(sign == 0, "witness should prefer sign=0");
        else if (mask_o1 & 2u) CHECK(sign == 1, "witness should prefer sign=+1");
        else CHECK(sign == -1, "witness must return sign=-1");
    }
}

/* Test 1: 256 random sparse (hw(xE10) <= 12) exhaustive E8L brute-force parity. */
static void test_exhaustive_dw18_bf(uint64_t *st) {
    unsigned t;
    uint64_t total_evals = 0ULL;
    for (t = 0u; t < 256u; t++) {
        int b31_mode = (int)(t & 3u); /* 0:00, 1:01, 2:10, 3:11 */
        int xe_b31 = ((b31_mode == 1) || (b31_mode == 2)) ? 1 : 0;
        uint32_t xe10 = sample_sparse_mask(st, 12u, xe_b31);
        uint32_t el10 = rng_u32(st);
        uint32_t er10;
        uint32_t r_base;
        uint8_t pos[32];
        unsigned hw;
        uint32_t cnt, total;
        int bf_t0 = 0;
        uint32_t bf_t0_count = 0u;
        uint32_t bf_naf_mask = 0u;
        uint32_t m_o1 = 0u, v_o1 = 0u, m_o32 = 0u, v_o32 = 0u;
        int ok_o1, ok_o32, naf_o32, naf_o1;
        uint32_t mask_o1;

        if (b31_mode == 0 || b31_mode == 1) el10 &= ~DW18I_H32;
        else                                 el10 |= DW18I_H32;
        er10 = el10 ^ xe10;
        CHECK(((el10 ^ er10) == xe10), "xe10 construction mismatch");

        /* Mix random r_base, exact T=0 planted r_base, and +-2^j planted r_base. */
        if ((t % 4u) == 0u) {
            uint32_t e8p = rng_u32(st);
            r_base = 0u - dw18i_ch_term(el10, er10, e8p);
        } else if ((t % 4u) == 1u) {
            uint32_t e8p = rng_u32(st);
            uint32_t jj = rng_u32(st) & 31u;
            uint32_t dd = (rng_u32(st) & 1u) ? (1u << jj) : (0u - (1u << jj));
            r_base = dd - dw18i_ch_term(el10, er10, e8p);
        } else {
            r_base = rng_u32(st);
        }

        hw = collect_bits(xe10, pos);
        total = 1u << hw;
        ok_o1 = dw18_exact_t0_inv(el10, er10, r_base, &m_o1, &v_o1);
        ok_o32 = dw18_exact_t0_inv_auto(el10, er10, r_base, &m_o32, &v_o32);
        naf_o32 = dw18_modnaf1_dp(el10, er10, r_base);
        mask_o1 = dw18_modnaf1_mask(el10, er10, r_base);
        naf_o1 = dw18_modnaf1_fast(el10, er10, r_base);

        CHECK(ok_o1 == ok_o32, "t0 O(1) vs O(32) mismatch");
        CHECK(m_o1 == xe10 && m_o32 == xe10, "t0 fiber mask != xE10");
        if (ok_o1) {
            CHECK((v_o1 & xe10) == v_o1, "t0 O(1) val outside xE10");
            CHECK((v_o32 & xe10) == v_o32, "t0 O(32) val outside xE10");
            CHECK(v_o1 == v_o32, "t0 O(1) vs O(32) fiber val mismatch");
        }

        for (cnt = 0u; cnt < total; cnt++) {
            uint32_t e8l = spread_bits(cnt, pos, hw);
            uint32_t val = dw18i_ch_term(el10, er10, e8l) + r_base;
            int is_t0 = (val == 0u);
            if (is_t0) {
                bf_t0 = 1;
                bf_t0_count++;
                CHECK(ok_o1 && ((e8l & m_o1) == v_o1), "missed valid T=0 E8L in affine fiber");
            } else {
                CHECK(!ok_o1 || ((e8l & m_o1) != v_o1), "false positive E8L in affine fiber");
            }
            if (is_modnaf1_u32(val)) {
                bf_naf_mask |= mask_bits_of_diff(val);
            }
            total_evals++;
        }

        CHECK(ok_o1 == bf_t0, "t0 SAT mismatch vs brute force");
        if (bf_t0) {
            uint64_t expected_proj = 1ULL;
            CHECK(bf_t0_count == expected_proj, "projected T=0 fiber count != 1");
            CHECK(dw18i_fiber_card(el10, er10) == (1ULL << (32u - hw)),
                  "fiber cardinality formula mismatch");
        }
        CHECK(mask_o1 == bf_naf_mask, "modnaf1_mask mismatch vs brute force");
        CHECK(naf_o1 == (bf_naf_mask != 0u), "modnaf1_fast mismatch vs brute force");
        CHECK(naf_o32 == (bf_naf_mask != 0u), "modnaf1_dp mismatch vs brute force");
        verify_witness_dw18(el10, er10, r_base, mask_o1);
    }
    printf("  [PASS] exhaustive dw18 BF (256 tuples, %llu E8L evals)\n",
           (unsigned long long)total_evals);
}

/* Test 2: 64 exhaustive joint (E8L, E7L) brute-force parity cases incl. bit-31. */
static void test_exhaustive_joint_r10_bf(uint64_t *st) {
    unsigned t;
    uint64_t total_pairs = 0ULL;
    for (t = 0u; t < 64u; t++) {
        unsigned e10_b31 = (t >> 0u) & 3u;
        unsigned e9_b31  = (t >> 2u) & 3u; /* covers 00, 01, 10, 11 (incl. 11: d_31=1-2u) */
        int xe_b31 = (e10_b31 == 1u || e10_b31 == 2u) ? 1 : 0;
        int d9_b31 = (e9_b31 == 1u || e9_b31 == 2u) ? 1 : 0;
        uint32_t xe10 = sample_sparse_mask(st, 6u, xe_b31);
        uint32_t d9   = sample_sparse_mask(st, 4u, d9_b31);
        uint32_t union_e8 = xe10 | d9;
        uint32_t el10 = rng_u32(st), e9l = rng_u32(st);
        uint32_t er10, e9r, r_base, rem10;
        uint8_t pos_e8[32], pos_e7[32];
        unsigned n8, n7;
        uint32_t i8, i7;
        int bf_t0_r10 = 0, bf_naf_r10 = 0;
        uint32_t m_dp = 0u, v_dp = 0u, we8 = 0u, we7 = 0u;
        int dp_ok, sp_ok, wit_ok, naf_r10_ok;

        /* Cap combined E8 mask so exhaustive (E8L, E7L) stays < 0.05s. */
        while (dw18i_popcnt32(union_e8) > 10u) {
            uint32_t drop = xe10 & (0u - xe10);
            if (drop == DW18I_H32) break;
            if (drop == 0u) break;
            xe10 &= ~drop;
            union_e8 = xe10 | d9;
        }
        if (e10_b31 == 0u || e10_b31 == 1u) el10 &= ~DW18I_H32;
        else                                 el10 |= DW18I_H32;
        if (e9_b31 == 0u || e9_b31 == 1u) e9l &= ~DW18I_H32;
        else                               e9l |= DW18I_H32;
        er10 = el10 ^ xe10;
        e9r  = e9l ^ d9;

        if ((t & 1u) == 0u) {
            /* Plant joint T=0 + R10 witness. */
            uint32_t pe8 = rng_u32(st);
            uint32_t pe7 = rng_u32(st);
            r_base = 0u - dw18i_ch_term(el10, er10, pe8);
            rem10  = r10_dch10_eval(e9l, e9r, pe8, pe7);
        } else if ((t & 3u) == 1u) {
            /* Plant T=0 witness with random rem10 (exercises joint kills). */
            uint32_t pe8 = rng_u32(st);
            r_base = 0u - dw18i_ch_term(el10, er10, pe8);
            rem10  = rng_u32(st);
        } else {
            /* Plant mod_naf=1 (nonzero) + R10 witness. */
            uint32_t pe8 = rng_u32(st);
            uint32_t pe7 = rng_u32(st);
            uint32_t jj  = rng_u32(st) & 31u;
            uint32_t dd  = (rng_u32(st) & 1u) ? (1u << jj) : (0u - (1u << jj));
            r_base = dd - dw18i_ch_term(el10, er10, pe8);
            rem10  = r10_dch10_eval(e9l, e9r, pe8, pe7);
        }

        n8 = collect_bits(union_e8, pos_e8);
        n7 = collect_bits(d9, pos_e7);
        for (i8 = 0u; i8 < (1u << n8); i8++) {
            uint32_t e8l = spread_bits(i8, pos_e8, n8);
            uint32_t dw = dw18i_ch_term(el10, er10, e8l) + r_base;
            int is_t0 = (dw == 0u);
            int is_naf = is_modnaf1_u32(dw);
            if (!is_naf) {
                total_pairs += (1ULL << n7);
                continue;
            }
            for (i7 = 0u; i7 < (1u << n7); i7++) {
                uint32_t e7l = spread_bits(i7, pos_e7, n7);
                total_pairs++;
                if (r10_dch10_eval(e9l, e9r, e8l, e7l) == rem10) {
                    if (is_t0) bf_t0_r10 = 1;
                    bf_naf_r10 = 1;
                }
            }
        }

        dp_ok = dw18_t0_with_r10_carry_dp(el10, er10, e9l, e9r, r_base, rem10, &m_dp, &v_dp);
        sp_ok = dw18_t0_with_r10_carry_singlepass(el10, er10, e9l, e9r, r_base, rem10);
        wit_ok = dw18_t0_with_r10_carry_witness(el10, er10, e9l, e9r, r_base, rem10, &we8, &we7);
        naf_r10_ok = dw18_modnaf1_with_r10_carry_dp(el10, er10, e9l, e9r, r_base, rem10);

        CHECK(dp_ok == bf_t0_r10, "joint T0+R10 dp mismatch vs brute force");
        CHECK(sp_ok == bf_t0_r10, "joint T0+R10 singlepass mismatch vs brute force");
        CHECK(wit_ok == bf_t0_r10, "joint T0+R10 witness mismatch vs brute force");
        CHECK(naf_r10_ok == bf_naf_r10, "joint modnaf1+R10 dp mismatch vs brute force");
        CHECK(m_dp == xe10, "joint T0+R10 mask mismatch");
        if (dp_ok) {
            CHECK(dw18i_ch_term(el10, er10, we8) + r_base == 0u,
                  "joint witness fails dW18 T=0");
            CHECK((we8 & m_dp) == v_dp, "joint witness outside affine fiber");
            CHECK(r10_dch10_eval(e9l, e9r, we8, we7) == rem10,
                  "joint witness fails R10 dCh10");
        }
    }
    printf("  [PASS] exhaustive joint (E8L, E7L) R10 BF (64 tuples, %llu pairs)\n",
           (unsigned long long)total_pairs);
}

/* Test 3: 10,000 random 32-bit O(1) vs O(32) parity + edge cases. */
static void test_random_parity_10k(uint64_t *st) {
    unsigned i;
    uint32_t t0_sat = 0u, naf_sat = 0u, joint_sat = 0u;
    for (i = 0u; i < 10000u; i++) {
        uint32_t el10 = rng_u32(st);
        uint32_t er10 = rng_u32(st);
        uint32_t e9l  = rng_u32(st);
        uint32_t e9r  = rng_u32(st);
        uint32_t r_base, rem10;
        uint32_t m1 = 0u, v1 = 0u, m2 = 0u, v2 = 0u;
        int ok1, ok2, naf_dp, naf_fast;
        uint32_t naf_mask;
        int jdp, jsp, jwit, jnaf;
        uint32_t we8 = 0u, we7 = 0u;

        if ((i % 5u) == 0u) {
            uint32_t pe8 = rng_u32(st), pe7 = rng_u32(st);
            r_base = 0u - dw18i_ch_term(el10, er10, pe8);
            rem10  = ((i % 10u) == 0u) ? r10_dch10_eval(e9l, e9r, pe8, pe7) : rng_u32(st);
        } else if ((i % 5u) == 1u) {
            uint32_t pe8 = rng_u32(st);
            uint32_t jj  = rng_u32(st) & 31u;
            uint32_t dd  = (rng_u32(st) & 1u) ? (1u << jj) : (0u - (1u << jj));
            r_base = dd - dw18i_ch_term(el10, er10, pe8);
            rem10  = rng_u32(st);
        } else if ((i % 5u) == 2u) {
            /* Force sparse xE10 to hit both SAT and UNSAT in mod_naf<=1. */
            er10 = el10 ^ (rng_u32(st) & rng_u32(st));
            r_base = rng_u32(st);
            rem10 = rng_u32(st);
        } else {
            r_base = rng_u32(st);
            rem10 = rng_u32(st);
        }

        ok1 = dw18_exact_t0_inv(el10, er10, r_base, &m1, &v1);
        ok2 = dw18_exact_t0_inv_auto(el10, er10, r_base, &m2, &v2);
        CHECK(ok1 == ok2 && m1 == m2, "10k t0 O(1) vs O(32) mismatch");
        if (ok1) {
            uint32_t sample_e8 = (rng_u32(st) & (~m1)) | v1;
            t0_sat++;
            CHECK(v1 == v2, "10k t0 fiber val mismatch");
            CHECK(dw18i_ch_term(el10, er10, sample_e8) + r_base == 0u,
                  "10k affine fiber sample failed T=0");
            /* Verify H219 sign wrapper equivalence: (-r_base) - ch == (-target). */
            {
                uint32_t wm = 0u, wv = 0u;
                uint32_t tgt = rng_u32(st);
                int wok = dw18_exact_val_inv(el10, er10, tgt - r_base, tgt, &wm, &wv);
                CHECK(wok == 1 && wm == m1 && wv == v1, "H219 wrapper mismatch");
            }
        }

        naf_dp = dw18_modnaf1_dp(el10, er10, r_base);
        naf_mask = dw18_modnaf1_mask(el10, er10, r_base);
        naf_fast = dw18_modnaf1_fast(el10, er10, r_base);
        CHECK(naf_dp == naf_fast, "10k modnaf1 dp vs fast mismatch");
        CHECK(naf_fast == (naf_mask != 0u), "10k modnaf1 fast vs mask mismatch");
        CHECK(((naf_mask & 1u) != 0u) == (ok1 != 0), "10k modnaf1 bit0 vs t0 mismatch");
        if (naf_fast) naf_sat++;
        verify_witness_dw18(el10, er10, r_base, naf_mask);

        jdp  = dw18_t0_with_r10_carry_dp(el10, er10, e9l, e9r, r_base, rem10, &m1, &v1);
        jsp  = dw18_t0_with_r10_carry_singlepass(el10, er10, e9l, e9r, r_base, rem10);
        jwit = dw18_t0_with_r10_carry_witness(el10, er10, e9l, e9r, r_base, rem10, &we8, &we7);
        jnaf = dw18_modnaf1_with_r10_carry_dp(el10, er10, e9l, e9r, r_base, rem10);
        CHECK(jdp == jsp && jdp == jwit, "10k joint T0+R10 dp/singlepass/witness mismatch");
        if (jdp) {
            joint_sat++;
            CHECK(jnaf == 1, "10k joint T0 SAT must imply modnaf1+R10 SAT");
            CHECK(dw18i_ch_term(el10, er10, we8) + r_base == 0u,
                  "10k joint witness fails T=0");
            CHECK(r10_dch10_eval(e9l, e9r, we8, we7) == rem10,
                  "10k joint witness fails R10 dCh10");
        }
        if (jnaf) CHECK(naf_fast == 1, "10k joint modnaf1+R10 SAT must imply modnaf1 SAT");
    }
    printf("  [PASS] 10,000 random 32-bit parity checks (t0_sat=%u naf_sat=%u joint_sat=%u)\n",
           t0_sat, naf_sat, joint_sat);
}

/* Test 4: Boundary edge cases (xE10=0, xE10=~0, s0=0, s0=~0, bad=MSB, H219 sign). */
static void test_edge_cases(void) {
    static const uint32_t corners[] = {
        0x00000000u, 0xffffffffu, 0x80000000u, 0x7fffffffu,
        0x00000001u, 0xfffffffeu, 0xaaaaaaaau, 0x55555555u
    };
    unsigned a, b, c;
    for (a = 0u; a < sizeof(corners) / sizeof(corners[0]); a++) {
        for (b = 0u; b < sizeof(corners) / sizeof(corners[0]); b++) {
            uint32_t el10 = corners[a];
            uint32_t er10 = corners[b];
            for (c = 0u; c < sizeof(corners) / sizeof(corners[0]); c++) {
                uint32_t rb = corners[c];
                uint32_t m1 = 0u, v1 = 0u, m2 = 0u, v2 = 0u;
                int ok1 = dw18_exact_t0_inv(el10, er10, rb, &m1, &v1);
                int ok2 = dw18_exact_t0_inv_auto(el10, er10, rb, &m2, &v2);
                uint32_t nmask = dw18_modnaf1_mask(el10, er10, rb);
                int ndp = dw18_modnaf1_dp(el10, er10, rb);
                CHECK(ok1 == ok2 && m1 == m2 && (!ok1 || v1 == v2), "edge case t0 mismatch");
                CHECK((nmask != 0u) == (ndp != 0), "edge case modnaf1 mismatch");
                CHECK(((nmask & 1u) != 0u) == (ok1 != 0), "edge case bit0 mismatch");
                verify_witness_dw18(el10, er10, rb, nmask);
            }
        }
    }
    /* Explicit bit-31 carry boundary: e9l[31] = e9r[31] = 1 => d_31 = 1 - 2*u. */
    CHECK(dw18i_r10_dch10_masked_ok(DW18I_H32, DW18I_H32, DW18I_H32, DW18I_H32, 0u) == 1,
          "bit-31 e9l=e9r=1 u=0 should match rem10=H32");
    CHECK(dw18i_r10_dch10_masked_ok(DW18I_H32, DW18I_H32, DW18I_H32, DW18I_H32, DW18I_H32) == 1,
          "bit-31 e9l=e9r=1 u=1 should match rem10=H32");
    CHECK(dw18i_r10_dch10_masked_ok(DW18I_H32, DW18I_H32, 0u, DW18I_H32, 0u) == 0,
          "bit-31 e9l=e9r=1 rem10=0 must fail");
    /* Exact cardinality bounds: hw=0 -> 2^32, hw=32 -> 1. */
    CHECK(dw18i_fiber_card(0x12345678u, 0x12345678u) == (1ULL << 32), "hw=0 card != 2^32");
    CHECK(dw18i_fiber_card(0x12345678u, ~0x12345678u) == 1ULL, "hw=32 card != 1");
    printf("  [PASS] 512 boundary edge cases + bit-31 R10 & fiber card checks\n");
}

/* Test 5: Exact constructive real-core anchor witness check. */
static void test_real_core0_anchor(void) {
    const uint32_t el10  = 0xf8c59781u;
    const uint32_t er10  = 0x66360a36u;
    const uint32_t e9l   = 0xb253f164u;
    const uint32_t e9r   = 0x23441124u;
    const uint32_t e8l   = 0x3024f156u;
    const uint32_t rbase = 0x701f6f16u;
    const uint32_t rem10 = 0x6f163fc0u;
    const uint32_t exp_xe10 = 0x9ef39db7u;
    const uint32_t exp_val  = 0x10209116u;
    uint32_t m1 = 0u, v1 = 0u, m2 = 0u, v2 = 0u, we8 = 0u, we7 = 0u, j = 0u;
    int sign = 0;

    CHECK(dw18_exact_t0_inv(el10, er10, rbase, &m1, &v1) == 1, "core0 t0 O(1) failed");
    CHECK(dw18_exact_t0_inv_auto(el10, er10, rbase, &m2, &v2) == 1, "core0 t0 O(32) failed");
    CHECK(m1 == exp_xe10 && m2 == exp_xe10, "core0 xE10 mismatch");
    CHECK(v1 == exp_val && v2 == exp_val, "core0 fixed_val mismatch");
    CHECK((e8l & m1) == v1, "core0 witness outside fiber");
    CHECK(dw18i_ch_term(el10, er10, e8l) + rbase == 0u, "core0 witness fails T=0");

    CHECK(dw18_modnaf1_fast(el10, er10, rbase) == 1, "core0 modnaf1 O(1) failed");
    CHECK(dw18_modnaf1_dp(el10, er10, rbase) == 1, "core0 modnaf1 O(32) failed");
    CHECK((dw18_modnaf1_mask(el10, er10, rbase) & 1u) == 1u, "core0 modnaf1 bit0 missing");
    CHECK(dw18_modnaf1_witness(el10, er10, rbase, &we8, &sign, &j) == 1, "core0 naf wit failed");
    CHECK(sign == 0 && (we8 & m1) == v1, "core0 naf witness mismatch");

    CHECK(dw18_t0_with_r10_carry_dp(el10, er10, e9l, e9r, rbase, rem10, &m1, &v1) == 1,
          "core0 joint T0+R10 dp failed");
    CHECK(dw18_t0_with_r10_carry_singlepass(el10, er10, e9l, e9r, rbase, rem10) == 1,
          "core0 joint T0+R10 singlepass failed");
    CHECK(dw18_t0_with_r10_carry_witness(el10, er10, e9l, e9r, rbase, rem10, &we8, &we7) == 1,
          "core0 joint T0+R10 witness failed");
    CHECK(dw18i_ch_term(el10, er10, we8) + rbase == 0u, "core0 joint wit fails T=0");
    CHECK(r10_dch10_eval(e9l, e9r, we8, we7) == rem10, "core0 joint wit fails R10 dCh10");
    CHECK(dw18_modnaf1_with_r10_carry_dp(el10, er10, e9l, e9r, rbase, rem10) == 1,
          "core0 joint modnaf1+R10 failed");
    printf("  [PASS] constructive real-core #0 witness anchor\n");
}

int main(void) {
    uint64_t rng = 0x51a728d40c9be3f1ULL;
    printf("test_dw18_modnaf1_inv: running...\n");
    test_exhaustive_dw18_bf(&rng);
    test_exhaustive_joint_r10_bf(&rng);
    test_random_parity_10k(&rng);
    test_edge_cases();
    test_real_core0_anchor();
    printf("test_dw18_modnaf1_inv: ALL PASS (0 mismatches, 0 failures)\n");
    return 0;
}
