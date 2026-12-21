/* Embedded Wave-79/81/82/83 Voltron + closer_v7p6 (r12R11Dp8) + closer_v7p7 (r10dp64) C99 closer library. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "r10_c9_dp64.h"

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
    /* Voltron multiplier toggles (all default 1 via --voltron=1) */
    int ok26_screen;
    int f3_r13;
    int f2_ac;
    int gapjump;
    int mitm4;
    int mitm4_d12_nonzero;
    /* Wave-81 Lean-4-proved 0-FN multiplier toggles (default 1 via --voltron=1) */
    int f3_ac_r11_b31;
    int zeff_screen;
    /* Wave-82 / H238 CH18V21 / v7p6 Lean-4-proved 0-FN Stage-4/5 toggles (default 1) */
    int v76_b0_parity;
    int v76_ctz_prefix;
    int v76_r12_r11_dp8;
    /* Wave-83 / H257 closer_v7p7_r10dp64 Lean-4-proved 0-FN Stage-5 toggles */
    int v77_r10_dp64;         /* enable r10_r11_c9_dp64 after dp8 (gated on ctz>=6 && d12_res==0) */
    int v77_r10_pre4;         /* optional fast 4-state r10_c9_dp64 pre-filter before 8-state */
    int v77_r10_dch_enum_lim; /* optional fail-open |E9|<=lim dCh10 pre-screen (0 disables) */
    int v77_dch10_b31;        /* replace k<31 leaf dCh10 loop with exact bit-31 r10_dch10_ok_exact_b31 */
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
    /* Wave-83 / H257 closer_v7p7_r10dp64 telemetry */
    uint64_t v77_r10dp64_calls, v77_r10dp64_kills, v77_r10dp64_pass;
    uint64_t v77_r10pre4_kills, v77_r10enum_kills;
    uint64_t v77_dch10_calls, v77_dch10_kills;
    uint64_t v77_xe11_hw_hist[33];
    uint64_t v77_xe11_hw_le18, v77_xe11_hw_ge20;
    int v77_min_hw_e11, v77_max_hw_e11;
    uint64_t w61b_fail, dw12_fail, dp12_ht_collisions;
    uint64_t uniq_w17, uniq_ge20;
    CloserV75Win first_win;
} CloserV75Result;

/* Thread-safe one-time table init (returns 0 on success). */
int closer_v7p5_lib_init(void);

/* Run built-in Voltron kernel self-test (returns 0 on PASS). */
int closer_v7p5_lib_selftest_voltron(void);

/* Wave-81 pure-C99 Lean-4-proved 0-FN Stage-4/5/6 screens (thread-safe, zero heap):
 *   - v75_true_active_mask: exact active E8L mask (el10 ^ er10) across ALL 32 bits
 *     (no bit-31 exception; |Im(dW[18])| = 2^popcount(el10 ^ er10)).
 *   - v75_zeff_screen: 0.17 ns/call E9-free screen for dW[18] == T using rhs11 = dCh(E10,E9,E8) - T;
 *     0-FN whenever ctz(xE9) >= min(c9, 31) (pass c9 = 32 when dE9 == 0).
 *   - v75_zero_run_screen: 3-instruction screen for fixed (xe10, rbase, target).
 *   - v75_f3_ac_r11_b31_check: iterative arc-consistency across (R13, R12, B10, R11, dS1(E9), dS1(E10))
 *     + exact bit-31 A6/dE9[31] coupling. Note: rhs_r11_s4 MUST be (dE11 - dW11), NOT subtracting dS1(E10).
 *   Credits: Lamb (@lamb356), Dariia Porechna (@dariolina, Yukon ef0e26f8-c821-488c-9326-8eaf0b223028),
 *   CyberAxe (@Jbenisek). */
uint32_t v75_true_active_mask(uint32_t el10, uint32_t er10);
int v75_zeff_screen(uint32_t el10, uint32_t er10, int c9, uint32_t rhs11);
int v75_zero_run_screen(uint32_t xe10, uint32_t rbase, uint32_t target);
int v75_f3_ac_r11_b31_check(uint32_t el11, uint32_t er11, uint32_t e12l, uint32_t e12r,
                            uint32_t rhs_r13, uint32_t rhs_r12, uint32_t rhs_r11_s4,
                            uint32_t de9_lo31, uint32_t dE10, uint32_t k_a6,
                            int a7_31_xor_top, int use_r11, int use_ac, int use_b31);

/* Wave-82 / H238 closer_v7p6 portable C99 (zero x86 intrinsics) Lean-4-proved 0-FN API:
 *   - v76_ctz32 / v76_popcount32: pure bitwise C99 helpers (no intrinsics).
 *   - v76_b0_parity_ok: O(1) exact bit-0 parity screen (kills 84.04% of dead sub75_dp4_seeds).
 *   - v76_ctz_prefix_ok: exact ctz(xE10) low-prefix freeze screen (kills 87.32% cumul.).
 *   - v76_zeff_screen: portable C99 5-cycle E9-free zero-run screen (kills 100% of dead E202/d706).
 *   - v76_r12_r11_dp8_ref: crystal-clear 8-state (c9, br12, br11) Carry-DP matching Lean 4.
 *   - v76_r12_r11_dp8: 8 KB L1D-resident nibble-LUT fast 8-state DP (0-FN, exact match to ref).
 *   - v76_s4_priority_score: CH18V21 ranking score (ctz(xE10)==0 + hw(xE10)).
 *   - closer_v7p6_selftest: fuzz + edge verification of all v76 gates vs ref & LUT_S5_FWD. */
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

/* Wave-83 / H257 closer_v7p7_r10dp64 API (portable ISO C99, zero x86 intrinsics).
 * Gate is strictly 0-FN and fails open whenever d12_residual != 0u or ctz(dE9) < 6u. */
int v77_r10_dp64_gate(uint32_t el11, uint32_t er11, uint32_t el10, uint32_t er10,
                      uint32_t rhs12, uint32_t rhs11, uint32_t dE9_full, uint32_t dE10,
                      uint32_t d12_residual, int use_pre4, int dch_enum_lim);
int closer_v7p7_selftest(void);

/* Opaque reusable per-thread scratch context. */
typedef struct CloserV75Handle CloserV75Handle;
CloserV75Handle *closer_v7p5_handle_create(void);
void closer_v7p5_handle_destroy(CloserV75Handle *h);

/* Thread-safe probe of a single 14-word cap (uses caller's handle). */
int closer_v7p5_lib_probe(CloserV75Handle *h,
                          const uint32_t w14[14],
                          const CloserV75Params *params,
                          CloserV75Result *out);

#ifdef __cplusplus
}
#endif
