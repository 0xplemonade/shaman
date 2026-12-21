/*
 * tests/test_closer_v7p8.c -- Self-contained Wave-84 closer_v7p8 verification test.
 *
 * Verifies:
 *   1. closer_v7p5_lib_init(), closer_v7p5_lib_selftest_voltron(),
 *      closer_v7p6_selftest(), closer_v7p7_selftest(), closer_v7p8_selftest() == 0.
 *   2. closer_v7p5_lib_probe() with Wave-84 flags (v84_s3_mode=2 seed72,
 *      v84_pmask_restarts=4, v84_coset_dedup=1, req_odd=0 for b0b0 compatibility)
 *      finds a full39 FIPS-180-4 verified win on KAT190324.
 *
 * Attribution:
 *   - Lamb (@lamb356): Wave 85-92 b0b0 highway, Z_NEW 9-XOR-ZC, Coset Invariance.
 *   - CyberAxe (@Jbenisek): 6-stage zero-rotation closer, pmask11 restarts, R5 W24.
 *   - Dariia Porechna (@dariolina, valid Yukon ef0e26f8-c821-488c-9326-8eaf0b223028):
 *     foundational SHA-256 Double-Claw / < 2^80 collision track.
 *   - Devon Jonte (devonjonte/hash-collision-frontier): BLAKE3 differential lineage.
 */
#include "closer_v7p8_wave84.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static void check(int cond, const char *msg, int line) {
    if (!cond) {
        fprintf(stderr, "FAIL line %d: %s\n", line, msg);
        exit(1);
    }
}

#define CHECK(c, m) check((c), (m), __LINE__)

int main(void) {
    static const uint32_t KAT190324_W14[14] = {
        0x305a4209u, 0xb0524249u, 0x16dfa319u, 0x36d3a159u,
        0xcd420365u, 0xc7400365u, 0xc23b42b3u,
        0x2d879805u, 0x0d879805u, 0x64ada895u, 0x64adaa95u,
        0xa43dfa5cu, 0xa538c25fu, 0x4034517du
    };
    CloserV75Handle *h;
    CloserV75Params p = {0};
    CloserV75Result res = {0};

    CHECK(closer_v7p5_lib_init() == 0, "lib_init");
    CHECK(closer_v7p5_lib_selftest_voltron() == 0, "selftest_voltron");
    CHECK(closer_v7p6_selftest() == 0, "v7p6_selftest");
    CHECK(closer_v7p7_selftest() == 0, "v7p7_selftest");
    CHECK(closer_v7p8_selftest() == 0, "v7p8_selftest");

    h = closer_v7p5_handle_create();
    CHECK(h != NULL, "handle_create");

    p.max_he12 = 22;
    p.min_he11 = 1;
    p.req_odd = 0; /* b0b0 / even-dE11 support */
    p.max_wins = 200;
    p.max_secs = 15.0;
    p.do_e15_lns = 0;
    p.n_reroll_w17 = 0;
    p.allow_carried_w12 = 1;
    p.allow_carried_w24_w11 = 1;
    p.joint_s1 = 1;
    p.joint_e8 = 1;
    p.w17_lns = 0;
    p.s1_joint = 1;
    p.s1_block = 4096;
    p.prefer_s14_neg_s12 = 0;
    p.require_full39 = 0;
    p.ok26_screen = 1;
    p.f3_r13 = 1;
    p.f2_ac = 1;
    p.gapjump = 1;
    p.mitm4 = 1;
    p.mitm4_d12_nonzero = 1;
    p.f3_ac_r11_b31 = 1;
    p.zeff_screen = 1;
    p.v76_b0_parity = 1;
    p.v76_ctz_prefix = 1;
    p.v76_r12_r11_dp8 = 1;
    p.v77_r10_dp64 = 1;
    p.v77_r10_pre4 = 1;
    p.v77_dch10_b31 = 1;
    p.lim_el11_per_w16 = 65536ULL;
    p.lim_el10_per_el11 = 65536ULL;
    p.lim_el9_per_el10 = 16384ULL;
    p.lim_el8_per_el9 = 64ULL;
    p.lim_dp12_per_parent = 32ULL;
    p.v84_s3_mode = 2; /* seed72 */
    p.v84_pmask_restarts = 4;
    p.v84_pmask_seed = 0x2026122184ULL;
    p.v84_coset_dedup = 1;

    closer_v7p5_lib_probe(h, KAT190324_W14, &p, &res);
    CHECK(res.wins == 124 && res.wins_full39 == 124, "KAT190324 124/124 full39 wins under req_odd=0 + v84");
    CHECK(res.v84_s3_exact_calls > 0 && res.v84_pmask_restarts_run > 0, "v84 telemetry populated");
    CHECK(res.w61b_fail == 0 && res.dw12_fail == 0, "zero w61b/dw12 failures");

    closer_v7p5_handle_destroy(h);
    printf("[CLOSER-V7P8] PASS: KAT190324 wins=%d full39=%d s3_calls=%llu s3_kills=%llu pmask_rst=%llu coset_chk=%llu coset_kills=%llu\n",
           res.wins, res.wins_full39,
           (unsigned long long)res.v84_s3_exact_calls,
           (unsigned long long)res.v84_s3_exact_kills,
           (unsigned long long)res.v84_pmask_restarts_run,
           (unsigned long long)res.v84_coset_checks,
           (unsigned long long)res.v84_coset_dedup_kills);
    return 0;
}
