/*
 * lean4_0fn_guard_pack.h — Portable Zero-Dependency C99 0-FN Guard Pack (H243)
 *
 * Consolidates the highest-impact bitwise 0-FN guards extracted from 247
 * zero-overlap, MUS-minimal, Lean-4-proved (leap, 0 imports, 0 bad axioms)
 * auto-mined UNSAT-obstruction clauses across H218 (47) + H224 (60) +
 * H233b (70) + H242 (70) = 247 theorems.
 *
 * Portability: Strict ISO C99 (-std=c99 -O3 -Wall -Wextra -Werror -pedantic).
 * Zero x86 intrinsics, zero heap allocation, zero UB. Ready for x86_64,
 * aarch64, CUDA __host__ __device__, and JAX/Pallas kernel lowering.
 *
 * Return convention: every guard returns 1 if candidate SURVIVES (feasible),
 * 0 if PROVED UNSAT (safe to prune with zero false negatives in its contract).
 *
 * Attribution:
 *   - Dariia Porechna (@dariolina, valid Yukon ef0e26f8-c821-488c-9326-8eaf0b223028)
 *   - Lamb (@lamb356)
 *   - CyberAxe (@Jbenisek)
 *   - Devon Jonte (devonjonte/hash-collision-frontier)
 *   - Omer Goldzweig (@omergoldz)
 *   - Zz-Crypt (SHA-3-256 r=6)
 */

#ifndef LEAN4_0FN_GUARD_PACK_H
#define LEAN4_0FN_GUARD_PACK_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__CUDACC__)
#define L4GP_INLINE __host__ __device__ static inline
#else
#define L4GP_INLINE static inline
#endif

#define L4GP_MASTER_TOTAL_CLAUSES   247u
#define L4GP_WAVE_H218_CLAUSES       47u
#define L4GP_WAVE_H224_CLAUSES       60u
#define L4GP_WAVE_H233B_CLAUSES      70u
#define L4GP_WAVE_H242_CLAUSES       70u

#define L4GP_BLAKE3_IV0             0x6A09E667u

/* Portable 32-bit helpers (shift amounts strictly in [1..31]). */
L4GP_INLINE uint32_t l4gp_rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

L4GP_INLINE uint32_t l4gp_sha_S1(uint32_t x) {
    return l4gp_rotr32(x, 6u) ^ l4gp_rotr32(x, 11u) ^ l4gp_rotr32(x, 25u);
}

L4GP_INLINE uint32_t l4gp_sha_s0(uint32_t x) {
    return l4gp_rotr32(x, 7u) ^ l4gp_rotr32(x, 18u) ^ (x >> 3u);
}

/* =========================================================================
 * 1. SHA-256 R=39 (CH18V20 / CH18V21 / Stage-4 / Stage-5) — 0-FN Guards
 * ========================================================================= */

/*
 * H242: mus_sha256_v21_e202_b0_parity_01..02
 * H242: mus_sha256_v21_ctz_xE10_ge1_b0_01..02
 * Contract: dW[18]=0, dE8=0x80000000, c9 >= 1 (i.e. dE9[0]=0; K31-NAF5 has c9=6),
 * RHS_r11 = dE11 - dW11 - dS1(E10).
 * If bit 0 of xE10 (= EL10 ^ ER10) is 0, then RHS_r11 bit 0 MUST be 0.
 * (For unconditional odd-dE9 support, see v76_b0_parity_ok in plugins/closer_v7p5_embed.h.)
 */
L4GP_INLINE int l4gp_sha256_r39_e202_b0_parity(
    uint32_t el10, uint32_t er10, uint32_t dE11, uint32_t dW11
) {
    uint32_t xe0 = (el10 ^ er10) & 1u;
    uint32_t ds1_0 = (l4gp_sha_S1(er10) - l4gp_sha_S1(el10)) & 1u;
    uint32_t rhs0 = (dE11 ^ dW11 ^ ds1_0) & 1u;
    return (xe0 | (rhs0 ^ 1u)) != 0u;
}

/*
 * Same theorem using precomputed RHS_r11 = dE11 - dW11 - dS1(E10) (c9 >= 1, dE9[0]=0).
 * H242: mus_sha256_v21_ctz_xE10_ge1_b0_01..02
 */
L4GP_INLINE int l4gp_sha256_r39_b0_parity_rhs(
    uint32_t el10, uint32_t er10, uint32_t rhs_r11
) {
    uint32_t xe0 = (el10 ^ er10) & 1u;
    return (!xe0 && (rhs_r11 & 1u)) ? 0 : 1;
}

/*
 * H233b: mus_sha256_dw18_zeff_mod8_ctz3_01..02
 * Contract: c9 >= 3 (K31-NAF5 has c9 = 6), dW[18] = 0, dE8 = 0x80000000.
 * If (xE10 & 7) == 0, bits 0..2 are frozen and RHS_r11 mod 8 MUST be 0.
 */
L4GP_INLINE int l4gp_sha256_r39_zeff_mod8_ctz3(
    uint32_t el10, uint32_t er10, uint32_t rhs_r11
) {
    if (((el10 ^ er10) & 0x7u) == 0u && (rhs_r11 & 0x7u) != 0u) {
        return 0;
    }
    return 1;
}

/*
 * H233b: mus_sha256_dw18_zeff_mod16_ctz4_01..02
 * H242:  mus_sha256_v21_ctz_xE10_ge2_b01_01..02
 * Contract: c9 >= 4 (K31-NAF5 has c9 = 6), dW[18] = 0, dE8 = 0x80000000.
 * If (xE10 & 0xF) == 0, bits 0..3 are frozen and RHS_r11 mod 16 MUST be 0.
 */
L4GP_INLINE int l4gp_sha256_r39_zeff_mod16_ctz4(
    uint32_t el10, uint32_t er10, uint32_t rhs_r11
) {
    if (((el10 ^ er10) & 0xFu) == 0u && (rhs_r11 & 0xFu) != 0u) {
        return 0;
    }
    return 1;
}

/*
 * H218 / H233b / H242: Full bitwise 5-op z_eff_screen (O(1), branchless core).
 * Generalizes b0_parity, mod4/mod8/mod16 frozen remainders, and ALL interior
 * frozen zero-runs in bits [0..30] simultaneously!
 * Contract: c9 in [0..31] (K31-NAF5 uses c9 = 6), dW[18] = 0, dE8 = 0x80000000.
 * Zero false negatives proved against arbitrary 32-bit E10L, E10R, RHS_r11.
 */
L4GP_INLINE int l4gp_sha256_r39_zeff_screen(
    uint32_t el10, uint32_t er10, uint32_t c9, uint32_t rhs_r11
) {
    uint32_t lomask = (c9 >= 31u) ? 0x7FFFFFFFu
                    : ((c9 == 0u) ? 0u : ((1u << c9) - 1u));
    uint32_t ze = (((~el10) & (~er10)) | ((~(el10 ^ er10)) & lomask)) & 0x7FFFFFFFu;
    uint32_t adj = ze & ((ze << 1u) & 0x7FFFFFFEu);
    uint32_t diff = rhs_r11 ^ ((rhs_r11 << 1u) & 0xFFFFFFFFu);
    if ((diff & adj) != 0u) {
        return 0;
    }
    if ((ze & 1u) != 0u && (rhs_r11 & 1u) != 0u) {
        return 0;
    }
    return 1;
}

/*
 * H233b: mus_sha256_r11_b31_dch_lock_01..02
 * H242:  mus_sha256_v21_dp8_b31_e8_flip_01..02
 *        mus_sha256_v21_dp8_br11_active_step_01..02
 *        mus_sha256_v21_dp8_br11_frozen_step_01..02
 * Exact 2-state borrow-DP feasibility check for Round 11 (dW[18]=0, dE8=0x80000000,
 * bits 0..c9-1 free on E9L/E9R, E8L free with E8R = E8L ^ 0x80000000).
 * Per bit i in [0..30]:
 *   - (e10L[i], e10R[i]) = (0,0): dCh[i] = 0 (borrow-in == borrow-out, so D[i] == br[i]).
 *   - (e10L[i], e10R[i]) = (1,1) with i < c9: e9R[i] = e9L[i] => dCh[i] = 0.
 *   - (0,1)/(1,0) or (1,1) with i >= c9: dCh[i] in {-1, 0, +1}.
 * At bit 31 (MSB, dE8[31] = 1 flips e8R[31] = 1 - e8L[31]):
 *   - (0,0): dCh[31] = e8R[31] - e8L[31] in {-1, +1} (odd parity => D[31] == 1 ^ br[31]).
 *   - (1,1) with c9 == 32: e9R[31] = e9L[31] => dCh[31] = 0.
 *   - Otherwise: covers both parities.
 * Tracks reachable borrow bitmask in a single uint32_t `br` (bit 0 = br=0, bit 1 = br=1).
 * 0/585 FN exact wordwise complement to zeff_screen (also checks MSB31 parity flip!).
 */
L4GP_INLINE int l4gp_sha256_r39_r11_dp_exact(
    uint32_t el10, uint32_t er10, uint32_t c9, uint32_t rhs_r11
) {
    uint32_t br_mask = 1u; /* bit 0: borrow 0 reachable; bit 1: borrow 1 reachable */
    uint32_t i;
    for (i = 0u; i < 31u; i++) {
        uint32_t l = (el10 >> i) & 1u;
        uint32_t r = (er10 >> i) & 1u;
        uint32_t di = (rhs_r11 >> i) & 1u;
        uint32_t nxt = 0u;
        if (l == 0u && r == 0u) {
            /* e8R=e8L => dCh[i] = 0; equation: 0 - br == di (mod 2), n_br = br */
            if ((br_mask & 1u) != 0u && di == 0u) nxt |= 1u;
            if ((br_mask & 2u) != 0u && di == 1u) nxt |= 2u;
        } else if (l == 1u && r == 1u && i < c9) {
            /* e9R=e9L (below dE9 ctz band c9) => dCh[i] = 0 */
            if ((br_mask & 1u) != 0u && di == 0u) nxt |= 1u;
            if ((br_mask & 2u) != 0u && di == 1u) nxt |= 2u;
        } else {
            /* dCh[i] in {-1, 0, +1}:
             *   dCh=0  -> D=0-br (same br)
             *   dCh=+1 -> D=1-br (if br=0: D=1, n_br=0; if br=1: D=0, n_br=0)
             *   dCh=-1 -> D=-1-br (if br=0: D=1, n_br=1; if br=1: D=0, n_br=1)
             */
            if ((br_mask & 1u) != 0u) {
                if (di == 0u) nxt |= 1u;
                else          nxt |= 3u;
            }
            if ((br_mask & 2u) != 0u) {
                if (di == 0u) nxt |= 3u;
                else          nxt |= 2u;
            }
        }
        br_mask = nxt;
        if (br_mask == 0u) {
            return 0;
        }
    }
    /* Bit 31 (MSB, dE8[31] = 1 flips e8R[31] = 1 - e8L[31]): */
    {
        uint32_t l = (el10 >> 31u) & 1u;
        uint32_t r = (er10 >> 31u) & 1u;
        uint32_t d31 = (rhs_r11 >> 31u) & 1u;
        if (l == 0u && r == 0u) {
            /* dCh[31] = e8R[31] - e8L[31] = ±1 (odd!), so D[31] == 1 ^ br[31]! */
            uint32_t need_br = d31 ^ 1u;
            return ((br_mask >> need_br) & 1u) != 0u;
        }
        if (l == 1u && r == 1u && 31u < c9) {
            /* e9R[31]=e9L[31] (only when c9 == 32) => dCh[31] = 0 */
            return ((br_mask >> d31) & 1u) != 0u;
        }
        /* Active (0,1)/(1,0) or (1,1) with free e9[31]: covers both parities. */
        return 1;
    }
}

/*
 * H218: mus_sha256_r11_r12_w_carry_01..03
 * Contract: dW[11] = -(s0(W12R) - s0(W12L)) mod 2^32.
 * Exact bit-0 parity (1-cycle): (dW11 ^ s0(W12R) ^ s0(W12L)) & 1 == 0.
 */
L4GP_INLINE int l4gp_sha256_r39_r11_r12_w_b0(
    uint32_t dW11, uint32_t wL12, uint32_t wR12
) {
    return (((dW11 ^ l4gp_sha_s0(wR12) ^ l4gp_sha_s0(wL12)) & 1u) == 0u);
}

/*
 * H218: mus_sha256_r11_r12_w_carry_01..03 (full 32-bit exact identity)
 */
L4GP_INLINE int l4gp_sha256_r39_r11_r12_w_exact(
    uint32_t dW11, uint32_t wL12, uint32_t wR12
) {
    uint32_t rhs = (0u - (l4gp_sha_s0(wR12) - l4gp_sha_s0(wL12)));
    return dW11 == rhs;
}

/*
 * Stacked combined SHA-256 R=39 Stage-4 guard (H218 + H233b + H242):
 * Fast-rejects at bit 0 (1 cycle), then 5-op bitwise zeffScreen (c9=6),
 * then exact 32-bit R11 MSB31 borrow-DP check (0/585 FN!).
 */
L4GP_INLINE int l4gp_sha256_r39_stacked_s4(
    uint32_t el10, uint32_t er10, uint32_t c9, uint32_t rhs_r11
) {
    if (!l4gp_sha256_r39_b0_parity_rhs(el10, er10, rhs_r11)) return 0;
    if (!l4gp_sha256_r39_zeff_screen(el10, er10, c9, rhs_r11)) return 0;
    if (!l4gp_sha256_r39_r11_dp_exact(el10, er10, c9, rhs_r11)) return 0;
    return 1;
}

/* =========================================================================
 * 2. SHA-256 43R/44R SFS (Lipmaa-Moriai add_xor & base_c) — 0-FN Guards
 * ========================================================================= */

/*
 * H242: mus_sha256_sfs43_addxor_b0_parity_01..02
 * Exact bit-0 parity of exists E, (E + DK) ^ E == xm.
 * Necessary & sufficient bit-0 condition: xm[0] == dk[0].
 */
L4GP_INLINE int l4gp_sfs43_addxor_b0_parity(uint32_t dk, uint32_t xm) {
    return ((dk ^ xm) & 1u) == 0u;
}

/*
 * H242: mus_sha256_sfs43_addxor_carry_hi_01..02
 *       mus_sha256_sfs43_addxor_e_link_01..02
 *       mus_sha256_sfs43_addxor_xm_sub_dk_01..02
 * Universal 3-op bitwise Lipmaa-Moriai add_xor feasibility (exact IFF!).
 * Checks exists E:BitVec 32, ((E + dk) ^ E) == xm.
 * Verified 0/13 FN on 8 rot25+_e1f7 + 5 H237 43R cores & Lean-4-proved!
 */
L4GP_INLINE int l4gp_sfs43_addxor_exact(uint32_t dk, uint32_t xm) {
    uint32_t c = xm ^ dk;
    if ((c & 1u) != 0u) return 0;
    if (((c >> 1u) & ~(dk | c)) != 0u) return 0;
    if (((dk & c & ~(c >> 1u)) & 0x7FFFFFFFu) != 0u) return 0;
    return 1;
}

/*
 * H242: mus_sha256_sfs43_wrap_dead_c0_01..02
 * Dead-rotation bit-0 obstruction: when xE[0] == 0 and dS1[0] == 1, carry-0 is UNSAT.
 */
L4GP_INLINE int l4gp_sfs43_dead_rot_b0(uint32_t xe, uint32_t ds1) {
    return !(((xe & 1u) == 0u) && ((ds1 & 1u) == 1u));
}

/*
 * H242: mus_sha256_sfs43_basec_b9_carry_01..02 & b12_carry_01..02
 * Universal 32-bit identity: base_c + dW18 + dW16 == 0 (mod 2^32).
 */
L4GP_INLINE int l4gp_sfs43_basec_sum_zero(
    uint32_t dw18, uint32_t dw16, uint32_t base_c
) {
    return (uint32_t)(dw18 + dw16 + base_c) == 0u;
}

/*
 * Stacked combined 43R SFS guard (H242):
 * Checks add_xor bit-0 parity, full 32-bit Lipmaa-Moriai add_xor, and base_c sum.
 */
L4GP_INLINE int l4gp_sfs43_stacked(
    uint32_t dk, uint32_t xm, uint32_t dw18, uint32_t dw16, uint32_t base_c
) {
    if (!l4gp_sfs43_addxor_b0_parity(dk, xm)) return 0;
    if (!l4gp_sfs43_addxor_exact(dk, xm)) return 0;
    if (!l4gp_sfs43_basec_sum_zero(dw18, dw16, base_c)) return 0;
    return 1;
}

/* =========================================================================
 * 3. BLAKE3 r=3 (Universal G-Function / Feedforward + Real-IV) — 0-FN
 * ========================================================================= */

/*
 * H218: mus_blake3_add3_carry_mus_01..04
 * Exact bitwise check for o = a + b + k (mod 2^32) carry chain consistency:
 * verifies every bit slice satisfies 0 <= (a[i] + b[i] + k[i] + c[i]) <= 3
 * and c[i+1] = maj/high-carry; for wordwise fast filter, checks exact equality
 * (a + b + k) == o (1 cycle).
 */
L4GP_INLINE int l4gp_blake3_add3_word_ok(
    uint32_t a, uint32_t b, uint32_t k, uint32_t o
) {
    return (uint32_t)(a + b + k) == o;
}

/*
 * H218: Universal add3 carry-transition bit-slice guard (per-bit c0 -> c1):
 * Rejects impossible (a, b, s, c0, c1) where c1 != carry_out(a, b, c0) or
 * wait: for 3-input sum s = (a+b+m) mod 2^32, carry c[i] in {0, 1, 2} satisfies:
 *   c[i+1] = 0 => a+b+c[i] <= 1 (i.e. if o[i]=0? no: a+b+s+c0 <= 2 when o=1)
 * Here we encode the exact 4 H218 MUS clauses (mus_blake3_add3_carry_mus_01..04)
 * on a 1-bit slice (a, b, s=m[i], c0, c1, o1=next_carry_hi_bit):
 *   (a | c1 | ~o1) & (a | ~c0 | ~o1) & (a | ~o1 | ~s) & (a | b | ~o1).
 */
L4GP_INLINE int l4gp_blake3_add3_carry_mus_bit(
    uint32_t a, uint32_t b, uint32_t s, uint32_t c0, uint32_t c1, uint32_t o1
) {
    uint32_t na = a ^ 1u, no1 = o1 ^ 1u;
    if (o1 == 0u) return 1;
    if (a != 0u) return 1;
    /* All 4 H218 clauses fire when a==0 && o1==1: require c1==1 && c0==0 && s==0 && b==1 */
    (void)na; (void)no1;
    return (c1 != 0u) && (c0 == 0u) && (s == 0u) && (b != 0u);
}

/*
 * H242: mus_blake3_r0c0_c2_b20_21_band_01..02
 * Verified 120/120 (0 FN across 72 b0_236 + 32 g123 + 16 freecv)!
 * Enforces R0_C0.c2[21] != R0_C0.c2[20].
 */
L4GP_INLINE int l4gp_blake3_r0c0_c2_b20_21_xor1(uint32_t r0c0_c2) {
    return (((r0c0_c2 >> 21u) ^ (r0c0_c2 >> 20u)) & 1u) == 1u;
}

/*
 * H242: mus_blake3_r0c0_d2_rot8_c2_seam_01..02
 * Universal BLAKE3 G-function seam (0/120 FN, universal over all 2^128 inputs):
 *   d2 == rotr32(d1 ^ a2, 8) AND c2 == c1 + d2 (mod 2^32).
 */
L4GP_INLINE int l4gp_blake3_g_rot8_c2_seam(
    uint32_t d1, uint32_t a2, uint32_t c1, uint32_t d2, uint32_t c2
) {
    uint32_t d2_exp = l4gp_rotr32(d1 ^ a2, 8u);
    return (d2 == d2_exp) && (c2 == (uint32_t)(c1 + d2_exp));
}

/*
 * H224: mus_blake3_rot16/12/8/7 seams (universal G-function half-step & full-step)
 * Checks d1 = rotr(d^a1,16), c1 = c+d1, b1 = rotr(b^c1,12), d2 = rotr(d1^a2,8),
 * c2 = c1+d2, b2 = rotr(b1^c2,7) simultaneously (0/120 FN, universal).
 */
L4GP_INLINE int l4gp_blake3_g_rot_seams_exact(
    uint32_t a1, uint32_t b_in, uint32_t c_in, uint32_t d_in,
    uint32_t d1, uint32_t c1, uint32_t b1,
    uint32_t a2, uint32_t d2, uint32_t c2, uint32_t b2
) {
    if (d1 != l4gp_rotr32(d_in ^ a1, 16u)) return 0;
    if (c1 != (uint32_t)(c_in + d1)) return 0;
    if (b1 != l4gp_rotr32(b_in ^ c1, 12u)) return 0;
    if (d2 != l4gp_rotr32(d1 ^ a2, 8u)) return 0;
    if (c2 != (uint32_t)(c1 + d2)) return 0;
    if (b2 != l4gp_rotr32(b1 ^ c2, 7u)) return 0;
    return 1;
}

/*
 * H233b: mus_blake3_ff_add3_bit0_flip_01..02 & msb31_add2_parity_01..02
 * Universal differential feedforward / G-function bit-0 parity law:
 * If delta_a = aB - aA, delta_b = bB - bA, delta_m = mB - mA,
 * then (a1B - a1A) & 1 == (delta_a ^ delta_b ^ delta_m) & 1.
 */
L4GP_INLINE int l4gp_blake3_add3_diff_b0_parity(
    uint32_t da, uint32_t db, uint32_t dm, uint32_t da1
) {
    return (((da ^ db ^ dm ^ da1) & 1u) == 0u);
}

/*
 * H242: mus_blake3_r0c0_c2_hi9_sub_iv0_01..02 (real-IV contract: 104/104 on
 * b0_236 + g123; NOT universal on freecv where 5/16 differ!)
 * Enforces (R0_C0.c2 & 0x7FC00000) == 0x7C000000.
 */
L4GP_INLINE int l4gp_blake3_r0c0_c2_hi9_realiv(uint32_t r0c0_c2) {
    return (r0c0_c2 & 0x7FC00000u) == 0x7C000000u;
}

/*
 * H242: mus_blake3_r0c2_c2_b0_zero_carry_01..02 (real-IV contract: 104/104 on
 * b0_236 + g123; 15/16 on freecv).
 */
L4GP_INLINE int l4gp_blake3_r0c2_c2_b0_realiv(uint32_t r0c2_c2) {
    return (r0c2_c2 & 1u) == 0u;
}

/*
 * Stacked combined universal BLAKE3 r=3 G-function guard (0/120 FN across ALL
 * 72 b0_236 + 32 g123 + 16 freecv witnesses).
 */
L4GP_INLINE int l4gp_blake3_r3_stacked_universal(
    uint32_t a_in, uint32_t b_in, uint32_t c_in, uint32_t d_in,
    uint32_t mx, uint32_t my,
    uint32_t a1, uint32_t d1, uint32_t c1, uint32_t b1,
    uint32_t a2, uint32_t d2, uint32_t c2, uint32_t b2
) {
    if (!l4gp_blake3_add3_word_ok(a_in, b_in, mx, a1)) return 0;
    if (!l4gp_blake3_add3_word_ok(a1, b1, my, a2)) return 0;
    if (!l4gp_blake3_g_rot_seams_exact(a1, b_in, c_in, d_in, d1, c1, b1, a2, d2, c2, b2)) return 0;
    return 1;
}

/* =========================================================================
 * 4. SHA-3-256 r=6 / r=7 (chi_5 DDT=0, inv-DDT=0, Bilinear, RowPack) — 0-FN
 * ========================================================================= */

/* 5-bit Keccak chi_5 S-box (lanes x = 0..4 packed in bits 0..4). */
L4GP_INLINE uint8_t l4gp_chi5(uint8_t x) {
    uint8_t x1 = (uint8_t)(((x >> 1u) | ((x & 1u) << 4u)) & 0x1Fu);
    uint8_t x2 = (uint8_t)(((x >> 2u) | ((x & 3u) << 3u)) & 0x1Fu);
    return (uint8_t)((x ^ ((uint8_t)(~x1 & 0x1Fu) & x2)) & 0x1Fu);
}

/*
 * Exact 1024-bit (32 x 32) chi_5 DDT feasibility bitmap in pure portable C99
 * (computed inline without globals — 128 bytes total in registers/L1!).
 * Or fast O(1) algebraic check:
 * H218: mus_sha3_chi5_ddt_mus_01..04 (dx0 | dx1 | dx2 | ~dy0, cyclic x5!)
 * If dx[i]==0 && dx[i+1]==0 && dx[i+2]==0, then dy[i] MUST be 0!
 */
L4GP_INLINE int l4gp_sha3_chi5_ddt_mus_cyclic(uint8_t dx, uint8_t dy) {
    uint8_t x = (uint8_t)(dx & 0x1Fu);
    uint8_t y = (uint8_t)(dy & 0x1Fu);
    /* Mask of positions i where (dx[i], dx[i+1], dx[i+2]) == (0,0,0). */
    uint8_t x1 = (uint8_t)(((x >> 1u) | ((x & 1u) << 4u)) & 0x1Fu);
    uint8_t x2 = (uint8_t)(((x >> 2u) | ((x & 3u) << 3u)) & 0x1Fu);
    uint8_t z3 = (uint8_t)(~(x | x1 | x2) & 0x1Fu);
    return (z3 & y) == 0u;
}

/*
 * H224: mus_sha3_chi5_inv_ddt_mus_01..02
 * For backward R4->R2 chi_5^-1 propagation: if dx == 0 then dy == 0,
 * and if dy == 0 then dx == 0 (bijectivity of chi_5).
 */
L4GP_INLINE int l4gp_sha3_chi5_biject_zero(uint8_t dx, uint8_t dy) {
    uint8_t x = (uint8_t)(dx & 0x1Fu);
    uint8_t y = (uint8_t)(dy & 0x1Fu);
    return ((x == 0u) == (y == 0u));
}

/*
 * H224: mus_sha3_chi5_dx03/05/07/0f_rowpack
 * Exact 5-bit chi_5 affine-coset linear check (H218 + H224 + H233b + H242):
 * For any fixed input difference dx, dy = chi5(a) ^ chi5(a^dx) lies in an
 * exact affine subspace of GF(2)^5 characterized by:
 *   dx[i+1]==0 && dx[i+2]==0 => dy[i] == dx[i]!
 * Note: strictly subsumes H218 DDT_MUS (when dx[i]==0 too) AND kills H224
 * row-pack forbidden dy bits in 4 bitwise ops!
 */
L4GP_INLINE int l4gp_sha3_chi5_affine_law(uint8_t dx, uint8_t dy) {
    uint8_t x = (uint8_t)(dx & 0x1Fu);
    uint8_t y = (uint8_t)(dy & 0x1Fu);
    uint8_t x1 = (uint8_t)(((x >> 1u) | ((x & 1u) << 4u)) & 0x1Fu);
    uint8_t x2 = (uint8_t)(((x >> 2u) | ((x & 3u) << 3u)) & 0x1Fu);
    uint8_t lin_pos = (uint8_t)(~(x1 | x2) & 0x1Fu);
    return ((y ^ x) & lin_pos) == 0u;
}

/*
 * H242: mus_sha3_bilin_pair_y0_eval_01..02 & qvec4/qvec3 linearizability guard
 * Exact chi_5 DDT feasibility bitmap (32 x uint32_t = 128 B in L1, 317/1024
 * feasible, 707/1024 = 69.04% killed, 0/317 FN — verified exhaustively).
 */
static const uint32_t L4GP_CHI5_DDT_MASK[32] = {
    0x00000001u, 0x02020202u, 0x000C000Cu, 0x0C0C0C0Cu,
    0x000000F0u, 0xA0A05050u, 0x00F000F0u, 0xF0F0F0F0u,
    0x00005500u, 0xA00AA00Au, 0x99009900u, 0x60066006u,
    0x0000FF00u, 0x0AA00550u, 0xFF00FF00u, 0x0FF00FF0u,
    0x11110000u, 0x22222222u, 0xCC0000CCu, 0xCCCCCCCCu,
    0xC3C30000u, 0x41418282u, 0x3C00003Cu, 0x3C3C3C3Cu,
    0x55550000u, 0xAAAAAAAAu, 0x00999900u, 0x66666666u,
    0xFFFF0000u, 0x5555AAAAu, 0x00FFFF00u, 0x96696996u
};

L4GP_INLINE int l4gp_sha3_chi5_ddt_exact_tbl(
    const uint32_t ddt_mask[32], uint8_t dx, uint8_t dy
) {
    return ((ddt_mask[dx & 0x1Fu] >> (dy & 0x1Fu)) & 1u) != 0u;
}

/*
 * H242: mus_sha3_bilin_pair_y0_eval_01..02
 * Exact alternating bilinear form chi_5 parity:
 *   chi5(a) ^ chi5(b) ^ chi5(a^b) ^ chi5(0) for lane 0 is
 *   ((a1&b2) ^ (a2&b1)) — verifies a^b nonlinear cross-term in 3 ops!
 */
L4GP_INLINE int l4gp_sha3_chi5_bilin_y0_ok(uint8_t a, uint8_t b, uint8_t q0) {
    uint8_t a1 = (uint8_t)((a >> 1u) & 1u);
    uint8_t a2 = (uint8_t)((a >> 2u) & 1u);
    uint8_t b1 = (uint8_t)((b >> 1u) & 1u);
    uint8_t b2 = (uint8_t)((b >> 2u) & 1u);
    uint8_t exp = (uint8_t)((a1 & b2) ^ (a2 & b1));
    return (q0 & 1u) == exp;
}

/*
 * Stacked combined SHA-3-256 chi_5 differential guard (H218 + H224 + H233b + H242):
 * Runs bijectivity -> DDT MUS cyclic -> affine-coset law -> exact 1KB/128B table.
 */
L4GP_INLINE int l4gp_sha3_chi5_stacked(
    const uint32_t ddt_mask[32], uint8_t dx, uint8_t dy
) {
    if (!l4gp_sha3_chi5_biject_zero(dx, dy)) return 0;
    if (!l4gp_sha3_chi5_ddt_mus_cyclic(dx, dy)) return 0;
    if (!l4gp_sha3_chi5_affine_law(dx, dy)) return 0;
    if (!l4gp_sha3_chi5_ddt_exact_tbl(ddt_mask, dx, dy)) return 0;
    return 1;
}

#ifdef __cplusplus
}
#endif

#endif /* LEAN4_0FN_GUARD_PACK_H */
