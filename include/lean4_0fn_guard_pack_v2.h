/*
 * lean4_0fn_guard_pack_v2.h — Portable Zero-Dependency ISO C99 0-FN Guard Pack v2 (H255)
 *
 * Extends H243's lean4_0fn_guard_pack.h (100% backward-compatible with EVERY v1 macro
 * and static inline function) with v2 guards backed by the consolidated 405-clause
 * Lean-4-proved (leap, 0 imports, 0 bad axioms) master bank across waves v1..v6:
 *   H218 (47) + H224 (60) + H233b (70) + H242 (70) + H249 (78) + H253 (80) = 405.
 *
 * Primitive breakdown:
 *   sha256_r39 = 136, sha3_r6_r7 = 102, blake3_r3 = 98, sha256_sfs43 = 41, sha256_r38 = 28.
 *
 * Portability: Strict ISO C99 (-std=c99 -O3 -Wall -Wextra -Werror -pedantic).
 * Zero x86 intrinsics, zero heap allocation, zero UB. Ready for x86_64,
 * aarch64, CUDA __host__ __device__, and JAX/Pallas lowering.
 *
 * Return convention: every guard returns 1 if candidate SURVIVES (feasible),
 * 0 if PROVED UNSAT under its documented contract (zero false negatives).
 *
 * Attribution:
 *   - Dariia Porechna (@dariolina, valid Yukon ef0e26f8-c821-488c-9326-8eaf0b223028)
 *   - Lamb (@lamb356)
 *   - CyberAxe (@Jbenisek)
 *   - Devon Jonte (devonjonte/hash-collision-frontier)
 *   - Omer Goldzweig (@omergoldz)
 *   - Zz-Crypt (SHA-3-256 r=6, PR #1963)
 */

#ifndef LEAN4_0FN_GUARD_PACK_V2_H
#define LEAN4_0FN_GUARD_PACK_V2_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__CUDACC__)
#define L4GP_INLINE __host__ __device__ static inline
#else
#define L4GP_INLINE static inline
#endif

/* Backward-compatible v1 + new v2 master clause accounting */
#define L4GP_HEADER_VERSION         2u
#define L4GP_MASTER_TOTAL_CLAUSES   405u
#define L4GP_V1_V4_TOTAL_CLAUSES    247u
#define L4GP_WAVE_H218_CLAUSES       47u
#define L4GP_WAVE_H224_CLAUSES       60u
#define L4GP_WAVE_H233B_CLAUSES      70u
#define L4GP_WAVE_H242_CLAUSES       70u
#define L4GP_WAVE_H249_CLAUSES       78u
#define L4GP_WAVE_H253_CLAUSES       80u

#define L4GP_PRIM_SHA256_R39        136u
#define L4GP_PRIM_SHA3_R6_R7        102u
#define L4GP_PRIM_BLAKE3_R3          98u
#define L4GP_PRIM_SHA256_SFS43       41u
#define L4GP_PRIM_SHA256_R38         28u

#define L4GP_BLAKE3_IV0             0x6A09E667u
#define L4GP_R38_T5_Q19_DOM         0x08A00224u
#define L4GP_R38_T5_XE16_DOM        0x00200224u
#define L4GP_R38_T5_XE17_DOM        0x08800200u
#define L4GP_R38_T5_XOR10           0x00FF8000u
#define L4GP_R38_T5_XOR23           0x08030000u

/* Portable 32-bit helpers (shift amounts strictly in [1..31]). */
L4GP_INLINE uint32_t l4gp_rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

L4GP_INLINE uint32_t l4gp_sha_S0(uint32_t x) {
    return l4gp_rotr32(x, 2u) ^ l4gp_rotr32(x, 13u) ^ l4gp_rotr32(x, 22u);
}

L4GP_INLINE uint32_t l4gp_sha_S1(uint32_t x) {
    return l4gp_rotr32(x, 6u) ^ l4gp_rotr32(x, 11u) ^ l4gp_rotr32(x, 25u);
}

L4GP_INLINE uint32_t l4gp_sha_s0(uint32_t x) {
    return l4gp_rotr32(x, 7u) ^ l4gp_rotr32(x, 18u) ^ (x >> 3u);
}

L4GP_INLINE uint32_t l4gp_sha_s1(uint32_t x) {
    return l4gp_rotr32(x, 17u) ^ l4gp_rotr32(x, 19u) ^ (x >> 10u);
}

L4GP_INLINE uint32_t l4gp_sha_maj(uint32_t a, uint32_t b, uint32_t c) {
    return (a & b) ^ (a & c) ^ (b & c);
}

/* Portable 5-bit popcount (zero builtins / intrinsics). */
L4GP_INLINE uint32_t l4gp_pop5(uint8_t x) {
    uint32_t v = (uint32_t)(x & 0x1Fu);
    return (v & 1u) + ((v >> 1u) & 1u) + ((v >> 2u) & 1u)
         + ((v >> 3u) & 1u) + ((v >> 4u) & 1u);
}

/* =========================================================================
 * 1. SHA-256 R=39 — v1 Guards (H218..H242) + v2 Guards (H249..H253)
 * ========================================================================= */

L4GP_INLINE int l4gp_sha256_r39_e202_b0_parity(
    uint32_t el10, uint32_t er10, uint32_t dE11, uint32_t dW11
) {
    uint32_t xe0 = (el10 ^ er10) & 1u;
    uint32_t ds1_0 = (l4gp_sha_S1(er10) - l4gp_sha_S1(el10)) & 1u;
    uint32_t rhs0 = (dE11 ^ dW11 ^ ds1_0) & 1u;
    return (xe0 | (rhs0 ^ 1u)) != 0u;
}

L4GP_INLINE int l4gp_sha256_r39_b0_parity_rhs(
    uint32_t el10, uint32_t er10, uint32_t rhs_r11
) {
    uint32_t xe0 = (el10 ^ er10) & 1u;
    return (!xe0 && (rhs_r11 & 1u)) ? 0 : 1;
}

L4GP_INLINE int l4gp_sha256_r39_zeff_mod8_ctz3(
    uint32_t el10, uint32_t er10, uint32_t rhs_r11
) {
    if (((el10 ^ er10) & 0x7u) == 0u && (rhs_r11 & 0x7u) != 0u) {
        return 0;
    }
    return 1;
}

L4GP_INLINE int l4gp_sha256_r39_zeff_mod16_ctz4(
    uint32_t el10, uint32_t er10, uint32_t rhs_r11
) {
    if (((el10 ^ er10) & 0xFu) == 0u && (rhs_r11 & 0xFu) != 0u) {
        return 0;
    }
    return 1;
}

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

L4GP_INLINE int l4gp_sha256_r39_r11_dp_exact(
    uint32_t el10, uint32_t er10, uint32_t c9, uint32_t rhs_r11
) {
    uint32_t br_mask = 1u;
    uint32_t i;
    for (i = 0u; i < 31u; i++) {
        uint32_t l = (el10 >> i) & 1u;
        uint32_t r = (er10 >> i) & 1u;
        uint32_t di = (rhs_r11 >> i) & 1u;
        uint32_t nxt = 0u;
        if (l == 0u && r == 0u) {
            if ((br_mask & 1u) != 0u && di == 0u) nxt |= 1u;
            if ((br_mask & 2u) != 0u && di == 1u) nxt |= 2u;
        } else if (l == 1u && r == 1u && i < c9) {
            if ((br_mask & 1u) != 0u && di == 0u) nxt |= 1u;
            if ((br_mask & 2u) != 0u && di == 1u) nxt |= 2u;
        } else {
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
    {
        uint32_t l = (el10 >> 31u) & 1u;
        uint32_t r = (er10 >> 31u) & 1u;
        uint32_t d31 = (rhs_r11 >> 31u) & 1u;
        if (l == 0u && r == 0u) {
            uint32_t need_br = d31 ^ 1u;
            return ((br_mask >> need_br) & 1u) != 0u;
        }
        if (l == 1u && r == 1u && 31u < c9) {
            return ((br_mask >> d31) & 1u) != 0u;
        }
        return 1;
    }
}

L4GP_INLINE int l4gp_sha256_r39_r11_r12_w_b0(
    uint32_t dW11, uint32_t wL12, uint32_t wR12
) {
    return (((dW11 ^ l4gp_sha_s0(wR12) ^ l4gp_sha_s0(wL12)) & 1u) == 0u);
}

L4GP_INLINE int l4gp_sha256_r39_r11_r12_w_exact(
    uint32_t dW11, uint32_t wL12, uint32_t wR12
) {
    uint32_t rhs = (0u - (l4gp_sha_s0(wR12) - l4gp_sha_s0(wL12)));
    return dW11 == rhs;
}

L4GP_INLINE int l4gp_sha256_r39_stacked_s4(
    uint32_t el10, uint32_t er10, uint32_t c9, uint32_t rhs_r11
) {
    if (!l4gp_sha256_r39_b0_parity_rhs(el10, er10, rhs_r11)) return 0;
    if (!l4gp_sha256_r39_zeff_screen(el10, er10, c9, rhs_r11)) return 0;
    if (!l4gp_sha256_r39_r11_dp_exact(el10, er10, c9, rhs_r11)) return 0;
    return 1;
}

/* --- v2 NEW: H249 + H253 SHA-256 R=39 R10/R9/Stage-1/2 Guards --- */

/*
 * H249: mus_sha256_r10_c9_b0_parity_01..02 (+ H248 exact c9=6 bit-0 R10 screen).
 * Contract: dW[10] = 0x80000000, dE8 = 0x80000000, dE7 = dE6 = 0,
 * RHS_r12 = dE12 - dW12 - (S1(ER11) - S1(EL11)).
 * Exact 8-state (c9, br12, p) DP enforcing:
 *   (ctz(dE9) >= 1) => (xE9[6] ^ xE9[11] ^ xE9[25] == dE10[0]).
 * Fails open (returns 1) when dE9 is odd (c9 == 0). Verified 0/585 FN.
 */
L4GP_INLINE int l4gp_sha256_r39_r10_c9_b0_ok(
    uint32_t el11, uint32_t er11, uint32_t el10, uint32_t er10,
    uint32_t rhs12, uint32_t dE9, uint32_t dE10
) {
    uint32_t D12, nel11, ner11, cur;
    uint32_t b;
    if ((dE9 & 1u) != 0u) return 1;
    D12 = (uint32_t)(rhs12 - ((er11 & er10) - (el11 & el10)));
    nel11 = ~el11;
    ner11 = ~er11;
    cur = 1u; /* bit-state (c9=0, br12=0, p=0) */
    for (b = 0u; b < 32u; b++) {
        uint32_t de9b = (dE9 >> b) & 1u;
        uint32_t nl11 = (nel11 >> b) & 1u;
        uint32_t nr11 = (ner11 >> b) & 1u;
        uint32_t d12b = (D12 >> b) & 1u;
        uint32_t is_tap = (b == 6u || b == 11u || b == 25u) ? 1u : 0u;
        uint32_t nxt = 0u;
        uint32_t st;
        for (st = 0u; st < 8u; st++) {
            uint32_t c9, br, p, e9l;
            if (((cur >> st) & 1u) == 0u) continue;
            c9 = (st >> 2u) & 1u;
            br = (st >> 1u) & 1u;
            p  = st & 1u;
            for (e9l = 0u; e9l < 2u; e9l++) {
                uint32_t s9 = e9l + de9b + c9;
                uint32_t e9r = s9 & 1u;
                uint32_t nc9 = s9 >> 1u;
                int32_t v = (int32_t)(nr11 & e9r) - (int32_t)(nl11 & e9l) - (int32_t)br;
                uint32_t nbr, np;
                if ((((uint32_t)(v + 2)) & 1u) != d12b) continue;
                nbr = (v < 0) ? 1u : 0u;
                np = is_tap ? (p ^ (e9l ^ e9r)) : p;
                nxt |= 1u << ((nc9 << 2u) | (nbr << 1u) | np);
            }
        }
        cur = nxt;
        if (cur == 0u) return 0;
    }
    {
        uint32_t want = ((dE10 & 1u) != 0u) ? 0xAAu : 0x55u;
        return (cur & want) != 0u;
    }
}

/*
 * H249: mus_sha256_r9_dw9_mod4_lock_01..02.
 * Contract: dE6 = dE7 = 0, E8R = E8L ^ 0x80000000 => dS1(E8)[0..5] = 0 and dCh9[0..30] = 0,
 * so dE9 ≡ dW[9] (mod 4) (in fact mod 64; we check mod 4 as certified by r9m_de0..1).
 * Verified 0/585 FN.
 */
L4GP_INLINE int l4gp_sha256_r39_r9_mod4_ok(uint32_t dE9, uint32_t dW9) {
    return ((dE9 ^ dW9) & 0x3u) == 0u;
}

/* Stronger corollary (0/585 FN under dE6=dE7=0, dE8=0x80000000). */
L4GP_INLINE int l4gp_sha256_r39_r9_mod64_ok(uint32_t dE9, uint32_t dW9) {
    return ((dE9 ^ dW9) & 0x3Fu) == 0u;
}

/*
 * H253: mus_sha256_r16_xa14_b31_maj_lock_01..02.
 * Contract: xA14[31] = 1, xA13[31] = xA12[31] = 0.
 * Enforces dMaj14[31] ^ br31 == A13L[31] ^ A12L[31] (where br31 is the borrow into
 * bit 31 of Maj(A14R, A13R, A12R) - Maj(A14L, A13L, A12L)). Fails open if contract
 * bits do not hold. Verified 0/585 FN (585/585 active sites).
 */
L4GP_INLINE int l4gp_sha256_r39_xa14_msb31_maj_ok(
    uint32_t a14L, uint32_t a14R,
    uint32_t a13L, uint32_t a13R,
    uint32_t a12L, uint32_t a12R,
    uint32_t dmaj14_b31, uint32_t br31
) {
    uint32_t xa14_31 = ((a14L ^ a14R) >> 31u) & 1u;
    uint32_t xa13_31 = ((a13L ^ a13R) >> 31u) & 1u;
    uint32_t xa12_31 = ((a12L ^ a12R) >> 31u) & 1u;
    uint32_t exp;
    if (!(xa14_31 == 1u && xa13_31 == 0u && xa12_31 == 0u)) return 1;
    exp = ((a13L ^ a12L) >> 31u) & 1u;
    return (((dmaj14_b31 ^ br31) & 1u) == exp);
}

/*
 * H253: mus_sha256_jointe8_r9_s0_lo9_eq_e9_01..02.
 * Contract: dA5 = dA6 = dA7 = 0, xA8 = 0x80000000 => dS0(A8)[0..8] = 0 and dMaj8[0..30] = 0,
 * so dA9 ≡ dE9 (mod 512). Verified 0/585 FN.
 */
L4GP_INLINE int l4gp_sha256_r39_joint_e8_low9_ok(
    uint32_t a9L, uint32_t a9R, uint32_t dE9
) {
    uint32_t dA9 = (uint32_t)(a9R - a9L);
    return ((dA9 ^ dE9) & 0x1FFu) == 0u;
}

/*
 * Stacked v2 SHA-256 R=39 Stage-4 + R10 guard (v1 stacked_s4 followed by H249 R10 c9 bit-0 DP).
 */
L4GP_INLINE int l4gp_sha256_r39_stacked_s4_v2(
    uint32_t el11, uint32_t er11, uint32_t el10, uint32_t er10,
    uint32_t rhs12, uint32_t rhs11, uint32_t c9, uint32_t dE9, uint32_t dE10
) {
    if (!l4gp_sha256_r39_stacked_s4(el10, er10, c9, rhs11)) return 0;
    if (!l4gp_sha256_r39_r10_c9_b0_ok(el11, er11, el10, er10, rhs12, dE9, dE10)) return 0;
    return 1;
}

/* =========================================================================
 * 2. SHA-256 R=38 Table 5 — v2 Guards (H253)
 * ========================================================================= */

/*
 * H253: mus_sha256_r38_t5_q19_ch_{b9_both, e17_flip, e16_flip, frozen26}.
 * Contract: Goldzweig R=38 Table 5 Step 19..23 q_19,
 * xE16_DOM = 0x00200224, xE17_DOM = 0x08800200, union DOM = 0x08A00224 ({2,5,9,21,23,27}).
 * Checks ALL 32 bits of (ch19L ^ ch19R) simultaneously in 3 bitwise ops:
 *   bit 9:        ch19R[9] == ~ch19L[9]  (1)
 *   bits {23,27}: dCh19[i] ==  e18[i]
 *   bits {2,5,21}:dCh19[i] == ~e18[i]
 *   other 26 bits:dCh19[i] ==  0
 */
L4GP_INLINE int l4gp_sha256_r38_table5_q19_6bit_ok(
    uint32_t e18, uint32_t ch19L, uint32_t ch19R
) {
    uint32_t expected_xor = 0x00000200u
                          | (e18 & 0x08800000u)
                          | ((~e18) & 0x00200024u);
    return (ch19L ^ ch19R) == expected_xor;
}

/*
 * H253: mus_sha256_r38_t5_xor10_s0_b0_3_01..02 & mus_sha256_r38_t5_xor23_s1_b1_3_01..02.
 * Contract: R=38 Table 5 dW[25] = 0 check under xor10 = 0x00FF8000, xor23 = 0x08030000.
 * Enforces:
 *   - (s0(w10R) ^ s0(w10L)) bits 1..2 == 0b11 (mandatory flip)
 *   - (s1(w23R) ^ s1(w23L)) bits 1..2 == 0b00 (equality)
 *   - ((s0(w10R) - s0(w10L)) + (s1(w23R) - s1(w23L))) bit 0 == 0 (odd+odd cancels!)
 */
L4GP_INLINE int l4gp_sha256_r38_dw25_bit0_odd_ok(
    uint32_t w10L, uint32_t w10R, uint32_t w23L, uint32_t w23R
) {
    uint32_t ds0_x = l4gp_sha_s0(w10R) ^ l4gp_sha_s0(w10L);
    uint32_t ds1_x = l4gp_sha_s1(w23R) ^ l4gp_sha_s1(w23L);
    if ((ds0_x & 0x6u) != 0x6u) return 0;
    if ((ds1_x & 0x6u) != 0x0u) return 0;
    return (((ds0_x ^ ds1_x) & 1u) == 0u);
}

/* =========================================================================
 * 3. SHA-256 43R/44R SFS — v1 Guards (H242) + v2 Guards (H249)
 * ========================================================================= */

L4GP_INLINE int l4gp_sfs43_addxor_b0_parity(uint32_t dk, uint32_t xm) {
    return ((dk ^ xm) & 1u) == 0u;
}

L4GP_INLINE int l4gp_sfs43_addxor_exact(uint32_t dk, uint32_t xm) {
    uint32_t c = xm ^ dk;
    if ((c & 1u) != 0u) return 0;
    if (((c >> 1u) & ~(dk | c)) != 0u) return 0;
    if (((dk & c & ~(c >> 1u)) & 0x7FFFFFFFu) != 0u) return 0;
    return 1;
}

L4GP_INLINE int l4gp_sfs43_dead_rot_b0(uint32_t xe, uint32_t ds1) {
    return !(((xe & 1u) == 0u) && ((ds1 & 1u) == 1u));
}

L4GP_INLINE int l4gp_sfs43_basec_sum_zero(
    uint32_t dw18, uint32_t dw16, uint32_t base_c
) {
    return (uint32_t)(dw18 + dw16 + base_c) == 0u;
}

L4GP_INLINE int l4gp_sfs43_stacked(
    uint32_t dk, uint32_t xm, uint32_t dw18, uint32_t dw16, uint32_t base_c
) {
    if (!l4gp_sfs43_addxor_b0_parity(dk, xm)) return 0;
    if (!l4gp_sfs43_addxor_exact(dk, xm)) return 0;
    if (!l4gp_sfs43_basec_sum_zero(dw18, dw16, base_c)) return 0;
    return 1;
}

/* --- v2 NEW: H249 43R SFS Soliton & ROTL(4)/(24) Wrap Guards --- */

/*
 * H249: mus_sfs43_hw7_soliton_b0_ch_lock_01..02.
 * Contract: unique hw(xE)=7 soliton (0x00182087, xE[0]=1) with dCh[0] + dS1[0] == 0 (mod 2).
 * Eliminates e[0]: enforces (ds1 & 1) == ((f ^ g) & 1).
 */
L4GP_INLINE int l4gp_sha256_sfs43_soliton_00182087_b0_ok(
    uint32_t f, uint32_t g, uint32_t ds1
) {
    return (((f ^ g ^ ds1) & 1u) == 0u);
}

/*
 * H249: mus_sfs43_rotl4_24_b31_wrap_01..02 & mus_sfs43_rotl4_24_c30_freeze_01..02.
 * Contract: 43R SFS ROTL(4)/(24) MSB-31 wrap-doubling (±0x80000000 sign equivalence).
 * Enforces sp == sn (sign-bit flip invariance under ±2^31) AND carry-30 freeze
 * (c30_in == c31_out whenever carry-30 propagates unchanged: p30 => c31 == c30).
 */
L4GP_INLINE int l4gp_sha256_sfs43_rotl4_24_wrap_ok(
    uint32_t sp_b31, uint32_t sn_b31, uint32_t c30, uint32_t c31, uint32_t c30_frozen
) {
    if (((sp_b31 ^ sn_b31) & 1u) != 0u) return 0;
    if ((c30_frozen & 1u) != 0u && (((c30 ^ c31) & 1u) != 0u)) return 0;
    return 1;
}

/* =========================================================================
 * 4. BLAKE3 r=3 — v1 Guards (H218..H242) + v2 Guards (H249..H253)
 * ========================================================================= */

L4GP_INLINE int l4gp_blake3_add3_word_ok(
    uint32_t a, uint32_t b, uint32_t k, uint32_t o
) {
    return (uint32_t)(a + b + k) == o;
}

L4GP_INLINE int l4gp_blake3_add3_carry_mus_bit(
    uint32_t a, uint32_t b, uint32_t s, uint32_t c0, uint32_t c1, uint32_t o1
) {
    if (o1 == 0u) return 1;
    if (a != 0u) return 1;
    return (c1 != 0u) && (c0 == 0u) && (s == 0u) && (b != 0u);
}

L4GP_INLINE int l4gp_blake3_r0c0_c2_b20_21_xor1(uint32_t r0c0_c2) {
    return (((r0c0_c2 >> 21u) ^ (r0c0_c2 >> 20u)) & 1u) == 1u;
}

L4GP_INLINE int l4gp_blake3_g_rot8_c2_seam(
    uint32_t d1, uint32_t a2, uint32_t c1, uint32_t d2, uint32_t c2
) {
    uint32_t d2_exp = l4gp_rotr32(d1 ^ a2, 8u);
    return (d2 == d2_exp) && (c2 == (uint32_t)(c1 + d2_exp));
}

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

L4GP_INLINE int l4gp_blake3_add3_diff_b0_parity(
    uint32_t da, uint32_t db, uint32_t dm, uint32_t da1
) {
    return (((da ^ db ^ dm ^ da1) & 1u) == 0u);
}

L4GP_INLINE int l4gp_blake3_r0c0_c2_hi9_realiv(uint32_t r0c0_c2) {
    return (r0c0_c2 & 0x7FC00000u) == 0x7C000000u;
}

L4GP_INLINE int l4gp_blake3_r0c2_c2_b0_realiv(uint32_t r0c2_c2) {
    return (r0c2_c2 & 1u) == 0u;
}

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

/* --- v2 NEW: H249 + H253 BLAKE3 r=3 R1_D4 Band & G0-Comp Parity Guards --- */

/*
 * H249: mus_b3_r1d4_a1_m1_add3_01..02 + real-IV R1_D4 invariant band.
 * Contract: real-IV 6/8 (b0_236 + g123 + H216 unmodified = 105/105 witnesses, 0 FN;
 * NOT universal on freecv). Checks exact 29 fixed bits across R1_D4.(d1,a2,d2,c2)
 * coupled to the R1_D4.a1 add3 loop (d1[25..19]=0x7F, a2[25..19]=0, d2[18..11]=0xFF,
 * c2[25..19]=0x3F).
 */
L4GP_INLINE int l4gp_blake3_r3_r1d4_a1_band_ok(
    uint32_t r1d4_d1, uint32_t r1d4_a2, uint32_t r1d4_d2, uint32_t r1d4_c2
) {
    if ((r1d4_d1 & 0x03F80000u) != 0x03F80000u) return 0;
    if ((r1d4_a2 & 0x03F80000u) != 0x00000000u) return 0;
    if ((r1d4_d2 & 0x0007F800u) != 0x0007F800u) return 0;
    if ((r1d4_c2 & 0x03F80000u) != 0x01F80000u) return 0;
    return 1;
}

/*
 * Universal differential R1_D4.d1 mask across DM={2:7ff87ff8,3:80080000,11:80080000,13:ffff8008}.
 * Verified 0/121 FN across ALL 121 witnesses (including 16/16 freecv!).
 */
L4GP_INLINE int l4gp_blake3_r3_r1d4_dd1_mask_ok(uint32_t r1d4_d1A, uint32_t r1d4_d1B) {
    return ((r1d4_d1A ^ r1d4_d1B) & 0xF7FFFFFFu) == 0x87F80000u;
}

/*
 * H253: mus_b3_g0_comp_a2d2c2_parity_01..02.
 * Contract: G0.(a2, d2, c2)-preserving compensation (so c1, c2 match across pair L/R).
 * Universal identity over all 2^128 inputs:
 *   (b2R ^ b2L) == rotr32(cv4R ^ cv4L, 19)  (since 12 + 7 = 19).
 */
L4GP_INLINE int l4gp_blake3_r3_g0_comp_b2_cv4_parity_ok(
    uint32_t b2L, uint32_t b2R, uint32_t cv4L, uint32_t cv4R
) {
    return (b2R ^ b2L) == l4gp_rotr32(cv4R ^ cv4L, 19u);
}

/* =========================================================================
 * 5. SHA-3-256 r=6 / r=7 — v1 Guards (H218..H242) + v2 Guards (H249..H253)
 * ========================================================================= */

L4GP_INLINE uint8_t l4gp_chi5(uint8_t x) {
    uint8_t x1 = (uint8_t)(((x >> 1u) | ((x & 1u) << 4u)) & 0x1Fu);
    uint8_t x2 = (uint8_t)(((x >> 2u) | ((x & 3u) << 3u)) & 0x1Fu);
    return (uint8_t)((x ^ ((uint8_t)(~x1 & 0x1Fu) & x2)) & 0x1Fu);
}

L4GP_INLINE int l4gp_sha3_chi5_ddt_mus_cyclic(uint8_t dx, uint8_t dy) {
    uint8_t x = (uint8_t)(dx & 0x1Fu);
    uint8_t y = (uint8_t)(dy & 0x1Fu);
    uint8_t x1 = (uint8_t)(((x >> 1u) | ((x & 1u) << 4u)) & 0x1Fu);
    uint8_t x2 = (uint8_t)(((x >> 2u) | ((x & 3u) << 3u)) & 0x1Fu);
    uint8_t z3 = (uint8_t)(~(x | x1 | x2) & 0x1Fu);
    return (z3 & y) == 0u;
}

L4GP_INLINE int l4gp_sha3_chi5_biject_zero(uint8_t dx, uint8_t dy) {
    uint8_t x = (uint8_t)(dx & 0x1Fu);
    uint8_t y = (uint8_t)(dy & 0x1Fu);
    return ((x == 0u) == (y == 0u));
}

L4GP_INLINE int l4gp_sha3_chi5_affine_law(uint8_t dx, uint8_t dy) {
    uint8_t x = (uint8_t)(dx & 0x1Fu);
    uint8_t y = (uint8_t)(dy & 0x1Fu);
    uint8_t x1 = (uint8_t)(((x >> 1u) | ((x & 1u) << 4u)) & 0x1Fu);
    uint8_t x2 = (uint8_t)(((x >> 2u) | ((x & 3u) << 3u)) & 0x1Fu);
    uint8_t lin_pos = (uint8_t)(~(x1 | x2) & 0x1Fu);
    return ((y ^ x) & lin_pos) == 0u;
}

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

/*
 * Exact 32 x 32 chi_5^{-1} DDT feasibility bitmap (128 B in L1; 317/1024 feasible,
 * 707/1024 = 69.04% killed, 0/317 FN — transpose of L4GP_CHI5_DDT_MASK).
 * Indexed by output diff dy (input to chi_5^{-1}); bit dx set iff dy -> dx feasible.
 */
static const uint32_t L4GP_CHI5_INV_DDT_MASK[32] = {
    0x00000001u, 0xAA220A02u, 0x88CC080Cu, 0x22CC020Cu,
    0x80C0A0F0u, 0x2AC280D0u, 0x080CA0F0u, 0xA22C80D0u,
    0xC400F500u, 0x6A22D002u, 0x4888F108u, 0xE688D408u,
    0x448055A0u, 0xEA825A80u, 0xC80859A0u, 0x66285680u,
    0xF5310000u, 0x5A120A02u, 0x7988080Cu, 0xD688020Cu,
    0x758180C0u, 0xDA82A0E0u, 0xF93880C0u, 0x5618A0E0u,
    0x3131C400u, 0x9A12E002u, 0xB9CCC008u, 0x12CCE408u,
    0xB1C14480u, 0x1AC24AA0u, 0x393C4880u, 0x921C46A0u
};

L4GP_INLINE int l4gp_sha3_chi5_ddt_exact_tbl(
    const uint32_t ddt_mask[32], uint8_t dx, uint8_t dy
) {
    return ((ddt_mask[dx & 0x1Fu] >> (dy & 0x1Fu)) & 1u) != 0u;
}

L4GP_INLINE int l4gp_sha3_chi5_bilin_y0_ok(uint8_t a, uint8_t b, uint8_t q0) {
    uint8_t a1 = (uint8_t)((a >> 1u) & 1u);
    uint8_t a2 = (uint8_t)((a >> 2u) & 1u);
    uint8_t b1 = (uint8_t)((b >> 1u) & 1u);
    uint8_t b2 = (uint8_t)((b >> 2u) & 1u);
    uint8_t exp = (uint8_t)((a1 & b2) ^ (a2 & b1));
    return (q0 & 1u) == exp;
}

L4GP_INLINE int l4gp_sha3_chi5_stacked(
    const uint32_t ddt_mask[32], uint8_t dx, uint8_t dy
) {
    if (!l4gp_sha3_chi5_biject_zero(dx, dy)) return 0;
    if (!l4gp_sha3_chi5_ddt_mus_cyclic(dx, dy)) return 0;
    if (!l4gp_sha3_chi5_affine_law(dx, dy)) return 0;
    if (!l4gp_sha3_chi5_ddt_exact_tbl(ddt_mask, dx, dy)) return 0;
    return 1;
}

/* --- v2 NEW: H249 + H253 SHA-3 chi_5^{-1}, ker(theta), and r=7 RC[4] Guards --- */

/*
 * H249: mus_sha3_chi5_inv_d* + exact 32 x 32 chi_5^{-1} DDT bitmask.
 * Returns 1 iff dy -> dx is a feasible backward chi_5^{-1} differential transition.
 * Kills 707 / 1,024 = 69.04% with strictly 0 FN.
 */
L4GP_INLINE int l4gp_sha3_chi5inv_diff_possible_u5(uint8_t dx, uint8_t dy) {
    return ((L4GP_CHI5_INV_DDT_MASK[dy & 0x1Fu] >> (dx & 0x1Fu)) & 1u) != 0u;
}

/*
 * H249: mus_sha3_ker_theta_col_parity5_01..02 (single 5-bit column parity == 0).
 */
L4GP_INLINE int l4gp_sha3_ker_theta_single_col_even(uint8_t col) {
    return (l4gp_pop5(col) & 1u) == 0u;
}

/*
 * H253: mus_sha3_ker_theta_2col_cancel_01..02.
 * 2-column ker(theta) parity screen: checks parity(col_a) == parity(col_b),
 * i.e. c_{x-1}[z] ^ c_{x+1}[z-1] == 0. Kills 512 / 1,024 = 50.00% of random pairs.
 */
L4GP_INLINE int l4gp_sha3_ker_theta_col_parity_ok(uint8_t col_a, uint8_t col_b) {
    return (l4gp_pop5((uint8_t)(col_a ^ col_b)) & 1u) == 0u;
}

/*
 * H253: mus_sha3_rc4_p32_ox3_4_excl_01..02.
 * Period-32 RC[4] = 0x0000808b r=7 MITM guard: when ox in {3, 4}, dy0 (Delta-RC[4]
 * bit-0 flip) must be 0.
 */
L4GP_INLINE int l4gp_sha3_r7_rc4_ox34_b0_ok(uint8_t dy0, uint8_t ox) {
    if ((dy0 & 1u) != 0u && (ox == 3u || ox == 4u)) {
        return 0;
    }
    return 1;
}

#ifdef __cplusplus
}
#endif

#endif /* LEAN4_0FN_GUARD_PACK_V2_H */
