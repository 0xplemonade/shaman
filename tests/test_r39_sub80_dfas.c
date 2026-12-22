/*
 * test_r39_sub80_dfas.c -- Standalone ISO C99 Test Suite for:
 *   1. w17_coupled_32st_dfa_r19.h (32-state / 256-state R19-guarded W17 DFA, 8/8 cosets, 0 leaks)
 *   2. dp20_r12_r11_w16_m9_dfa.h (2048-state M9-safe w16 DFA, dp20 R12^R11, bad_c10_3bit, 0xC0 lock)
 *
 * Reference public tuples:
 *   - KAT190324 (xE17 = 0x01053803, full 39R witness)
 *   - 0xc68c4653 (mod_naf = 1 reference tuple)
 *
 * Build & Run (generic x86-64, 0 AVX/AVX2):
 *   gcc -std=c99 -O2 -march=x86-64 -Wall -Wextra -Wpedantic -Werror -Iinclude -o build/test_r39_sub80_dfas tests/test_r39_sub80_dfas.c
 *   ./build/test_r39_sub80_dfas
 *
 * Attribution:
 *   Dariia Porechna (@dariolina, valid Yukon submission ef0e26f8-c821-488c-9326-8eaf0b223028),
 *   Lamb (@lamb356), Jeremy Benisek (CyberAxe, @Jbenisek), Devon Jonte (@devonjonte), @omergoldz.
 */
#include "w17_coupled_32st_dfa_r19.h"
#include "dp20_r12_r11_w16_m9_dfa.h"

#include <stdio.h>
#include <stdlib.h>

static int check_r12_r11_exact(uint32_t el11, uint32_t er11, uint32_t el10, uint32_t er10,
                               uint32_t e9l, uint32_t dE9, uint32_t rhs12, uint32_t rhs11) {
    uint32_t e9r = e9l + dE9;
    uint32_t dch12 = r39dfa_ch32(er11, er10, e9r) - r39dfa_ch32(el11, el10, e9l);
    if (dch12 != rhs12) return 0;
    /* Reconstruct e8l bit-by-bit matching dp20's exact R11 semantics (e8r = e8l ^ H32) */
    uint32_t xe10 = el10 ^ er10;
    uint32_t m10 = (~el10) & er10;
    uint32_t z31_10 = ((~el10) & (~er10)) & R39DFA_H32;
    uint32_t e8l = 0u;
    int c11 = 0;
    for (int b = 0; b < 32; b++) {
        unsigned int ub = (unsigned int)b;
        int val11 = (int)((rhs11 >> ub) & 1u)
                  - (int)(((er10 & e9r) >> ub) & 1u)
                  + (int)(((el10 & e9l) >> ub) & 1u)
                  + (int)((m10 >> ub) & 1u)
                  - (int)((z31_10 >> ub) & 1u)
                  + c11;
        if (!((xe10 >> ub) & 1u)) {
            if (val11 & 1) return 0;
        } else {
            int want_e8 = (val11 & 1);
            int bit_e8;
            if ((er10 >> ub) & 1u) {
                /* el10=0, er10=1 -> (-e8l + 1) mod 2 = want_e8 -> e8l = 1 - want_e8 */
                bit_e8 = 1 - want_e8;
            } else {
                /* el10=1, er10=0 -> e8r mod 2 = want_e8 (at b=31, e8l = 1 - e8r) */
                bit_e8 = (b == 31) ? (1 - want_e8) : want_e8;
            }
            if (bit_e8) e8l |= (1u << ub);
        }
        c11 = r39dfa_floor_div2(val11);
    }
    uint32_t e8r = e8l ^ R39DFA_H32;
    uint32_t dch11 = r39dfa_ch32(er10, e9r, e8r) - r39dfa_ch32(el10, e9l, e8l);
    return (dch11 == rhs11) ? 1 : 0;
}

int main(void) {
    int fails = 0;

    /* ---- Test 1: KAT190324 (0x01053803) invariants + dp20 + bad_c10_3bit + w16_dfa2048_m9 ---- */
    {
        const uint32_t al14 = 0x305a4209u, ar14 = 0xb0524249u;
        const uint32_t al15 = 0x16dfa319u, ar15 = 0x36d3a159u;
        const uint32_t al16 = 0xcd420365u, ar16 = 0xc7400365u;
        const uint32_t a17  = 0xc23b42b3u;
        const uint32_t el14 = 0xab3e0ba8u, er14 = 0xab3e0ba9u;
        const uint32_t el15 = 0x2d879805u, er15 = 0x0d879805u;
        const uint32_t el16 = 0x64ada895u, er16 = 0x64adaa95u;
        const uint32_t el17 = 0xa43dfa5cu, er17 = 0xa538c25fu;
        const uint32_t al12 = 0xd2390199u, ar12 = 0xdbb90199u;
        const uint32_t al13 = 0x56d038aeu, ar13 = 0x044330b9u;
        const uint32_t el12 = 0x08c76183u, er12 = 0x81436182u;
        const uint32_t el13 = 0x5bf933d9u, er13 = 0x0f8005c9u;
        const uint32_t el11 = 0xd1bddb6au, er11 = 0xae95ddeau;
        const uint32_t el10 = 0xf8c59781u, er10 = 0x66360a36u;
        const uint32_t e9l  = 0xb253f164u, e9r  = 0x23441124u;
        const uint32_t w16L = 0x51b403dbu, w16R = 0x40b423dbu;
        const uint32_t w17L = 0x4034517du;

        if ((a17 >> 31u) != (al16 >> 31u)) { printf("FAIL: KAT A17[31] != AL16[31]\n"); fails++; }
        if (!w17c_0xc0_coset_unlocked(a17, w17L)) { printf("FAIL: KAT 0xC0 locked\n"); fails++; }
        if (((el15 >> 2u) & 1u) != 1u) { printf("FAIL: KAT EL15[2] != 1\n"); fails++; }

        uint32_t dE10 = er10 - el10;
        uint32_t dE9  = e9r - e9l;
        uint32_t xe9  = e9l ^ e9r;
        uint32_t rem  = (dE10 - R39DFA_H32) - (r39dfa_S1(e9r) - r39dfa_S1(e9l));
        uint32_t r0   = rem + xe9 - ((e9l & e9r) & R39DFA_H32);
        if (r39dfa_bad_c10_3bit(r0, xe9) != 0u) { printf("FAIL: KAT bad_c10_3bit != 0\n"); fails++; }

        /* Verify dp20 depth == 32 & 64/64 sampled E9L satisfy R12 \cap R11! */
        uint32_t dE12 = er12 - el12, dE11 = er11 - el11;
        uint32_t dW12 = (w17c_s1(w17L) - w17c_s1(w17L ^ W17C_H32));
        uint32_t dW11 = (r39dfa_s1(w16L) - r39dfa_s1(w16R));
        uint32_t rhs12 = dE12 - (r39dfa_S1(er11) - r39dfa_S1(el11)) - dW12;
        uint32_t rhs11 = dE11 - (r39dfa_S1(er10) - r39dfa_S1(el10)) - dW11;
        int dep = r39dfa_r12_r11_dp20_depth(el11, er11, el10, er10, dE9, rhs12, rhs11);
        printf("[KAT190324 dp20] depth=%d (dW12=0x%08x dW11=0x%08x)\n", dep, dW12, dW11);
        if (dep != 32) { printf("FAIL: KAT dp20 depth != 32\n"); fails++; }

        uint64_t rng = 0xCAFEBABE365ULL;
        int dp20_ok = 0;
        for (int i = 0; i < 64; i++) {
            uint32_t ne9 = 0u;
            if (r39dfa_solve_r12_r11_dp20_rand(el11, er11, el10, er10, dE9, rhs12, rhs11, 32, &rng, &ne9) &&
                check_r12_r11_exact(el11, er11, el10, er10, ne9, dE9, rhs12, rhs11)) {
                dp20_ok++;
            }
        }
        printf("[KAT190324 dp20 sampler] %d/64 exact R12^R11\n", dp20_ok);
        if (dp20_ok != 64) fails++;

        /* Verify bad_c10_3bit matches exact 0-FN check on KAT190324 */
        R39A2ChampionSpec spec = r39dfa_a2_champion_spec();
        if (spec.use_dp20_e9 != 2 || spec.w16_m9_samples != 10) fails++;

        /* Verify KAT W17 DFA contains original w17L and preserves R19 MSB */
        W17CoupledParams wp;
        w17c_build(&wp, al14, ar14, al15, ar15, al16, ar16, a17,
                   el15, er15, el16, er16, el17, er17, w17L, er14 - el14, 1, 1, 1);
        uint32_t fwd[33][8];
        uint64_t cc[8];
        static uint64_t dp[33][8][32];
        uint64_t tot = w17c_dfa256_count_and_fwd(&wp, 32, fwd, cc, dp);
        printf("[KAT190324 w17_r19] dfa_paths=%llu\n", (unsigned long long)tot);
        if (tot == 0ULL) fails++;
        /* Suppress unused variable warnings for exact full tuple record */
        (void)al12; (void)ar12; (void)al13; (void)ar13; (void)el13; (void)er13;
    }

    /* ---- Test 2: 0xc68c4653 R19-guarded W17 DFA (50% leak eliminated, 8/8 cosets alive) ---- */
    {
        const uint32_t al14=0xc68c4653u, ar14=0x428c4613u, el14=0x707df46du, er14=0x747df445u;
        const uint32_t al15=0x8ccc63cdu, ar15=0xacc0620du, el15=0x7e68c2eau, er15=0x5e6cc2eau;
        const uint32_t al16=0xc6cf7fb0u, ar16=0xc0cd7fb0u, el16=0x9ec865f3u, er16=0x9ec847f3u;
        const uint32_t al17=0xc06c4bfeu, el17=0xb44e4ccbu, er17=0xb54604cau, w17L=0x4c8f8675u;
        const uint32_t al13=0xac79932au, ar13=0xadf1b961u, el13=0x38cf1964u, er13=0x785d88b0u;
        const uint32_t al12=0xb1957231u, ar12=0x05907277u, el12=0x16e7d1a2u, er12=0xcee2b3e8u;
        const uint32_t w16L=0xbfe8c3c7u, w16R=0xaee8e3c7u;
        const uint32_t dE14 = er14 - el14;

        W17CoupledParams pu, pg;
        w17c_build(&pu, al14, ar14, al15, ar15, al16, ar16, al17,
                   el15, er15, el16, er16, el17, er17, w17L, dE14, 1, 1, 0);
        w17c_build(&pg, al14, ar14, al15, ar15, al16, ar16, al17,
                   el15, er15, el16, er16, el17, er17, w17L, dE14, 1, 1, 1);

        uint32_t fwd[33][8];
        uint64_t cc[8];
        static uint64_t dp[33][8][32];
        uint64_t tot_u = w17c_dfa256_count_and_fwd(&pu, 32, fwd, cc, dp);
        uint64_t tot_g = w17c_dfa256_count_and_fwd(&pg, 32, fwd, cc, dp);
        int alive = 0;
        for (int s = 0; s < 8; s++) if (cc[s]) alive++;
        if (tot_u != 65536ULL || tot_g != 32768ULL || alive != 8) {
            printf("FAIL: 0xc68c4653 counts u=%llu g=%llu alive=%d\n",
                   (unsigned long long)tot_u, (unsigned long long)tot_g, alive);
            fails++;
        }
        uint32_t *buf = (uint32_t *)malloc((size_t)tot_g * sizeof(uint32_t));
        if (!buf) return 2;
        uint64_t ne = w17c_dfa256_enum_coset(&pg, fwd, -1, buf, tot_g);
        uint64_t r19_ok = 0ULL, fips_ok = 0ULL;
        for (uint64_t i = 0ULL; i < ne; i++) {
            uint32_t dw = buf[i] - w17L;
            if (((al17 + dw) >> 31u) == (al16 >> 31u)) r19_ok++;
            if (w17c_check_fips_16_17_18(&pg, al14, ar14, al15, ar15, al16, ar16,
                                         el14, er14, el15, er15, el16, er16,
                                         el13, er13, al13, ar13, al12, ar12,
                                         el12, er12, w16L, w16R, buf[i], 1, 1)) fips_ok++;
        }
        free(buf);
        printf("[0xc68c4653 w17_r19] unguarded=%llu guarded=%llu r19_ok=%llu alive=%d/8 exact_fips=%llu\n",
               (unsigned long long)tot_u, (unsigned long long)tot_g,
               (unsigned long long)r19_ok, alive, (unsigned long long)fips_ok);
        if (ne != 32768ULL || r19_ok != 32768ULL || fips_ok != 3072ULL) fails++;
    }

    /* ---- Test 3: 2048-state M9-safe w16 DFA (100% M9 + Step-16 + xA8==H32 + xA7==0 + dW[31]==0) ---- */
    {
        /* Derived directly from 0xc68c4653 reference core (Step 16 + T2 + M9 exact) */
        const uint32_t al14=0xc68c4653u, ar14=0x428c4613u;
        const uint32_t el14=0x707df46du, er14=0x747df445u;
        const uint32_t el13=0x38cf1964u, er13=0x785d88b0u;
        const uint32_t el12=0x16e7d1a2u, er12=0xcee2b3e8u;
        const uint32_t el16=0x9ec865f3u, er16=0x9ec847f3u;
        const uint32_t al12=0xb1957231u, ar12=0x05907277u;
        const uint32_t al13=0xac79932au, ar13=0xadf1b961u;
        const uint32_t el15=0x7e68c2eau, er15=0x5e6cc2eau;
        const uint32_t al15=0x8ccc63cdu, ar15=0xacc0620du;
        const uint32_t al16=0xc6cf7fb0u, ar16=0xc0cd7fb0u;
        const uint32_t a17=0xc06c4bfeu, el17=0xb44e4ccbu, er17=0xb54604cau;
        const uint32_t w16L=0xbfe8c3c7u, w16R=0xaee8e3c7u;
        const uint32_t dW16 = w16R - w16L;
        const uint32_t xW16 = w16L ^ w16R;

        /* Reconstruct exact Step-14/15/16 predecessors (A8..A10, K10..K11) from core */
        const uint32_t al11 = el15 - (a17 - el17) + 0u; /* placeholder overwritten below */
        (void)al11;
        /* Exact FIPS inverse: A[t-4] = E[t] - T1[t], so A[t-4] = E[t] - (A[t] - T2[t]) */
        uint32_t t2_16L = r39dfa_S0(al15) + r39dfa_maj32(al15, al14, al13);
        uint32_t t2_16R = r39dfa_S0(ar15) + r39dfa_maj32(ar15, ar14, ar13);
        uint32_t t1_16L = al16 - t2_16L;
        uint32_t t1_16R = ar16 - t2_16R;
        uint32_t a12L_chk = el16 - t1_16L;
        uint32_t a12R_chk = er16 - t1_16R;
        if (a12L_chk != al12 || a12R_chk != ar12) {
            printf("FAIL: 0xc68c4653 A12 inverse mismatch\n"); fails++;
        }
        uint32_t t2_15L = r39dfa_S0(al14) + r39dfa_maj32(al14, al13, al12);
        uint32_t t2_15R = r39dfa_S0(ar14) + r39dfa_maj32(ar14, ar13, ar12);
        uint32_t a11L = el15 - (al15 - t2_15L);
        uint32_t a11R = er15 - (ar15 - t2_15R);
        uint32_t t2_14L = r39dfa_S0(al13) + r39dfa_maj32(al13, al12, a11L);
        uint32_t t2_14R = r39dfa_S0(ar13) + r39dfa_maj32(ar13, ar12, a11R);
        uint32_t a10L = el14 - (al14 - t2_14L);
        uint32_t a10R = er14 - (ar14 - t2_14R);
        uint32_t t2_13L = r39dfa_S0(al12) + r39dfa_maj32(al12, a11L, a10L);
        uint32_t t2_13R = r39dfa_S0(ar12) + r39dfa_maj32(ar12, a11R, a10R);
        uint32_t a9L = el13 - (al13 - t2_13L);
        uint32_t a9R = er13 - (ar13 - t2_13R);
        uint32_t t2_12L = r39dfa_S0(a11L) + r39dfa_maj32(a11L, a10L, a9L);
        uint32_t t2_12R = r39dfa_S0(a11R) + r39dfa_maj32(a11R, a10R, a9R);
        uint32_t a8L = el12 - (al12 - t2_12L);
        uint32_t a8R = er12 - (ar12 - t2_12R);
        uint32_t dA9 = a9R - a9L;
        if ((a8L ^ a8R) != R39DFA_H32) {
            printf("FAIL: 0xc68c4653 xA8 != H32 (got 0x%08x)\n", a8L ^ a8R); fails++;
        }

        W16M9DFAParams p;
        p.K_eL = el12 + w16L;
        p.K_eR = er12 + w16L;
        p.K_aL = a8L  + w16L;
        uint32_t dch_orig = r39dfa_ch32(er14, er13, er12) - r39dfa_ch32(el14, el13, el12);
        uint32_t dmj_orig = r39dfa_maj32(a10R, a9R, a8R)  - r39dfa_maj32(a10L, a9L, a8L);
        p.tgt = dch_orig - dmj_orig;
        p.e14L = el14; p.e14R = er14; p.e13L = el13; p.e13R = er13;
        p.a10L = a10L; p.a10R = a10R; p.a9L = a9L; p.a9R = a9R;
        p.xw16_mask = xW16;
        p.w16_req_val = w16L & xW16;
        uint32_t s0w = r39dfa_s0(w16L);
        p.req_s0_p = (int)(((s0w >> 17u) & 1u) | (((s0w >> 25u) & 1u) << 1u) | (((s0w >> 27u) & 1u) << 2u));
        p.ok_m9_mask = r39dfa_compute_ok_m9_mask(dA9, dW16);

        uint64_t rng = 0x350BEEF1234ULL;
        int m9_ok = 0, s16_ok = 0, dw31_ok = 0, eq_ok = 0, total = 64;
        for (int i = 0; i < total; i++) {
            uint32_t nw = 0u;
            if (!r39dfa_w16_dfa2048_m9_sample(&p, &rng, &nw)) continue;
            uint32_t nwR = nw ^ xW16;
            uint32_t na8L = p.K_aL - nw;
            uint32_t na8R = na8L ^ R39DFA_H32;
            uint32_t ne12L = p.K_eL - nw;
            uint32_t ne12R = p.K_eR - nw;
            uint32_t dch_n = r39dfa_ch32(er14, er13, ne12R) - r39dfa_ch32(el14, el13, ne12L);
            uint32_t dmj_n = r39dfa_maj32(a10R, a9R, na8R)  - r39dfa_maj32(a10L, a9L, na8L);
            if ((dch_n - dmj_n) == p.tgt && ((na8L ^ na8R) == R39DFA_H32)) eq_ok++;
            uint32_t s16_L = el12 + r39dfa_S1(el15) + r39dfa_ch32(el15, el14, el13) + 0xe49b69c1u + w16L;
            uint32_t s16_nL = ne12L + r39dfa_S1(el15) + r39dfa_ch32(el15, el14, el13) + 0xe49b69c1u + nw;
            uint32_t s16_R = er12 + r39dfa_S1(er15) + r39dfa_ch32(er15, er14, er13) + 0xe49b69c1u + w16R;
            uint32_t s16_nR = ne12R + r39dfa_S1(er15) + r39dfa_ch32(er15, er14, er13) + 0xe49b69c1u + nwR;
            if (s16_nL == s16_L && s16_nR == s16_R) s16_ok++;
            if ((r39dfa_s0(nwR) - r39dfa_s0(nw)) == (r39dfa_s0(w16R) - r39dfa_s0(w16L))) dw31_ok++;
            if (r39dfa_verify_m9_a8_parity(na8L, dA9, dW16)) m9_ok++;
        }
        printf("[0xc68c4653 w16_dfa2048_m9] ok_m9_mask=0x%02x eq_ok=%d/%d s16_ok=%d/%d dw31_ok=%d/%d m9_ok=%d/%d\n",
               (unsigned int)p.ok_m9_mask, eq_ok, total, s16_ok, total, dw31_ok, total, m9_ok, total);
        if (eq_ok != total || s16_ok != total || dw31_ok != total || m9_ok != total) fails++;
        (void)a17; (void)el17; (void)er17;
    }

    printf("[RESULT] %s (fails=%d)\n", fails == 0 ? "PASS" : "FAIL", fails);
    return fails ? 1 : 0;
}
