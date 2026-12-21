/* closer_v7p8_wave84.h -- Wave-84 Zero-FN Closer API (derives from closer_v7p7_r10dp64.h).
 *
 * Wave-84 Upgrades (100% backward-compatible with closer_v7p7_r10dp64):
 *   1. H265 register-only exact 128-state S3 filter (s3_exact_128_u64x2.h):
 *      v84_s3_mode = 0 (s3_r8_lut ref), 1 (0-B ALU), 2 (72-B seed72 const-mem, default).
 *   2. 16x randomized 32-bit pmask11 restarts (v84_pmask_restarts, deterministic seeded PRNG)
 *      preventing EL11[0..19] prefix freeze when EL11 fibers exceed lim_el11_per_w16.
 *   3. b <= 11 m5_a17 coset invariance dedup (v84_coset_dedup) keyed by (lns_idx, el14, w17l & 0xfff)
 *      exploiting ds1(W17) mod 4096 == 0 (0-FN, skips provably dead cosets).
 *   4. Retains ALL proven Wave-83 0-FN screens (r10_r11_c9_dp64 + r10_dch10_ok_exact_b31,
 *      f3_ac_r11_b31, zeffScreen, d12_residual==0 fail-open gap-jump) and does NOT hard-drop
 *      he12 >= 15 or T1-only ok26.
 *
 * Attribution:
 *   - Lamb (@lamb356): Wave 85-91 Z_NEW 9-XOR-ZC, CH18V30_Z0, m5_a17 Coset Invariance,
 *     he12 >= 15 safety catch.
 *   - CyberAxe (@Jbenisek): pmask11 restart catch, T1-only ok26 safety catch, R5 W24 closure,
 *     start_step=13 closer.
 *   - Dariia Porechna (@dariolina, valid Yukon ef0e26f8-c821-488c-9326-8eaf0b223028):
 *     foundational SHA-256 Double-Claw / < 2^80 collision track.
 *   - Devon Jonte (devonjonte/hash-collision-frontier): BLAKE3 differential lineage.
 */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "r10_c9_dp64.h"
#include "s3_exact_128_u64x2.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef int (*closer_v7p5_cancel_fn)(const void *cookie);

typedef struct {
    int valid;
    int full39_ok;
    int carried_w12;
    int hw_xE11;
    int ctz_dE11;
    int pop_S12;
    int hw_xE12;
    int hw_xE9;
    int lns_idx;
    int reroll_idx;
    uint32_t cv[8];
    uint32_t mL[16];
    uint32_t mR[16];
    uint32_t xE17;
    uint32_t xW12;
    uint32_t dW11;
    uint32_t dW12;
    uint32_t dW24;
    uint32_t dW26;
} CloserV75Win;

typedef struct {
    int max_he12;
    int min_he11;
    int req_odd;
    int max_wins;
    double max_secs;
    int do_e15_lns;
    int n_reroll_w17;
    int allow_carried_w12;
    int allow_carried_w24_w11;
    int joint_s1;
    int joint_e8;
    int w17_lns;
    int exhaustive_w17;
    int s1_joint;
    int s1_block;
    int prefer_s14_neg_s12;
    int prefer_pos21;
    int require_full39;
    int ok26_screen;
    int f3_r13;
    int f2_ac;
    int gapjump;
    int mitm4;
    int mitm4_d12_nonzero;
    int f3_ac_r11_b31;
    int zeff_screen;
    int v76_b0_parity;
    int v76_ctz_prefix;
    int v76_r12_r11_dp8;
    int v77_r10_dp64;
    int v77_r10_pre4;
    int v77_r10_dch_enum_lim;
    int v77_dch10_b31;
    /* Wave-84 closer_v7p8_wave84 fields (0-initialized stays safe/backward-compatible) */
    int v84_s3_mode;          /* 0=s3_r8_lut ref, 1=s3_exact_128 ALU (0 B), 2=s3_exact_128 seed72 (72 B) */
    int v84_pmask_restarts;   /* <=1: single pass (pmask11=0); >1: R randomized pmask11 restarts (e.g. 16) */
    uint64_t v84_pmask_seed;  /* 0 uses fixed deterministic seed */
    int v84_coset_dedup;      /* 1: enable b<=11 m5_a17 coset invariance dedup (0-FN) */
    uint64_t lim_el11_per_w16;
    uint64_t lim_el10_per_el11;
    uint64_t lim_el9_per_el10;
    uint64_t lim_el8_per_el9;
    uint64_t lim_dp12_per_parent;
    uint64_t lim_s1_leaves;
    uint64_t lim_s2_leaves;
    uint32_t w17_lock_mask;
    closer_v7p5_cancel_fn cancel_fn;
    const void *cancel_cookie;
} CloserV75Params;

typedef struct {
    int rc;
    int wins;
    int wins_full39;
    int wins_cf;
    int wins_car;
    int full39_cf;
    int full39_car;
    int timed_out;
    int cancelled;
    int max_hw_e11;
    int max_hw_e11_odd;
    double wall_s;
    uint64_t s1_nodes, s1_leaves;
    uint64_t s2_nodes, s2_leaves;
    uint64_t s3_calls, s3_even_skip, s3_unsat, s3_sat, s3_skip_lt, s3_ge20_w16, s3_leaves;
    uint64_t s4_calls, s4_dp4_pass, s4_leaves;
    uint64_t s5_calls, s5_m4pass, s5_leaves, s5_r10ok;
    uint64_t s6_calls, s6_dp12_pass, s6_dp12_parents_uniq, s6_b9_hits, s6_m9_hits, s6_leaves;
    uint64_t ok26_dw11_calls, ok26_dw11_kills, ok26_w11_chk, ok26_w11_dead;
    uint64_t f3_calls, f3_kills;
    uint64_t f2acm9_calls, f2acm9_kills, f2u2_calls, f2u2_kills;
    uint64_t gapjump_checks, gapjump_kills;
    uint64_t mitm4_calls, mitm4_pass, mitm4_d12_z, mitm4_d12_nz_hits, mitm4_xw_uniq;
    uint64_t f3ac_calls, f3ac_kills;
    uint64_t zeff_calls, zeff_kills;
    uint64_t v76_b0_calls, v76_b0_kills;
    uint64_t v76_ctz_calls, v76_ctz_kills;
    uint64_t v76_dp8_calls, v76_dp8_kills, v76_dw18_0_hits;
    uint64_t v76_xe10_ctz0, v76_xe10_hw_ge20, v76_xe10_hw_ge22;
    uint64_t v76_xe10_hw_hist[33];
    int v76_max_hw_e10;
    uint64_t v77_r10dp64_calls, v77_r10dp64_kills, v77_r10dp64_pass;
    uint64_t v77_r10pre4_kills, v77_r10enum_kills;
    uint64_t v77_dch10_calls, v77_dch10_kills;
    uint64_t v77_xe11_hw_hist[33];
    uint64_t v77_xe11_hw_le18, v77_xe11_hw_ge20;
    int v77_min_hw_e11, v77_max_hw_e11;
    /* Wave-84 closer_v7p8_wave84 telemetry */
    uint64_t v84_s3_exact_calls, v84_s3_exact_kills, v84_s3_exact_mismatches;
    uint64_t v84_pmask_restarts_run, v84_el11_p20_uniq, v84_el11_dedup_skips;
    uint64_t v84_coset_checks, v84_coset_dedup_kills;
    uint64_t w61b_fail, dw12_fail, dp12_ht_collisions;
    uint64_t uniq_w17, uniq_ge20;
    CloserV75Win first_win;
} CloserV75Result;

int closer_v7p5_lib_init(void);
int closer_v7p5_lib_selftest_voltron(void);

uint32_t v75_true_active_mask(uint32_t el10, uint32_t er10);
int v75_zeff_screen(uint32_t el10, uint32_t er10, int c9, uint32_t rhs11);
int v75_zero_run_screen(uint32_t xe10, uint32_t rbase, uint32_t target);
int v75_f3_ac_r11_b31_check(uint32_t el11, uint32_t er11, uint32_t e12l, uint32_t e12r,
                            uint32_t rhs_r13, uint32_t rhs_r12, uint32_t rhs_r11_s4,
                            uint32_t de9_lo31, uint32_t dE10, uint32_t k_a6,
                            int a7_31_xor_top, int use_r11, int use_ac, int use_b31);

uint32_t v76_ctz32(uint32_t x);
uint32_t v76_popcount32(uint32_t x);
int v76_b0_parity_ok(uint32_t el10, uint32_t er10, uint32_t dE9_full, uint32_t rhs11);
int v76_ctz_prefix_ok(uint32_t xe10, int c9, uint32_t rhs11);
int v76_zeff_screen(uint32_t el10, uint32_t er10, int c9, uint32_t rhs11);
int v76_r12_r11_dp8_ref(uint32_t el11, uint32_t er11, uint32_t el10, uint32_t er10,
                        uint32_t rhs12, uint32_t rhs11, uint32_t dE9_full, uint32_t T);
int v76_r12_r11_dp8(uint32_t el11, uint32_t er11, uint32_t el10, uint32_t er10,
                    uint32_t rhs12, uint32_t rhs11, uint32_t dE9_full, uint32_t T);
int v76_s4_priority_score(uint32_t el10, uint32_t er10);
int closer_v7p6_selftest(void);
int closer_v7p6_check_lut_s5_fwd(uint32_t el11, uint32_t er11, uint32_t el10, uint32_t er10,
                                 uint32_t rhs12, uint32_t rhs11, uint32_t dE9_full);
void closer_v7p6_set_io(const char *out_dir, const char *tag);

int v77_r10_dp64_gate(uint32_t el11, uint32_t er11, uint32_t el10, uint32_t er10,
                      uint32_t rhs12, uint32_t rhs11, uint32_t dE9_full, uint32_t dE10,
                      uint32_t d12_residual, int use_pre4, int dch_enum_lim);
int closer_v7p7_selftest(void);

/* Wave-84 API */
int closer_v7p8_s3_exact_check(int mode, uint32_t dE11, uint32_t K_A7,
                               uint32_t E13L, uint32_t E13R,
                               uint32_t E12L, uint32_t E12R,
                               uint32_t A9L, uint32_t A9R,
                               uint32_t A8L, uint32_t A8R,
                               uint32_t RHS_D10, uint32_t K_dE10, uint32_t RHS_r13,
                               int req_odd);
int closer_v7p8_selftest(void);

typedef struct CloserV75Handle CloserV75Handle;
CloserV75Handle *closer_v7p5_handle_create(void);
void closer_v7p5_handle_destroy(CloserV75Handle *h);

int closer_v7p5_lib_probe(CloserV75Handle *h,
                          const uint32_t w14[14],
                          const CloserV75Params *params,
                          CloserV75Result *out);

#ifdef __cplusplus
}
#endif
