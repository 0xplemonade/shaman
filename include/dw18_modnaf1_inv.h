/*
 * dw18_modnaf1_inv.h -- Exact O(32) Carry-Automaton & O(1) Algebraic Preimage
 * Inverters for SHA-256 R=39 dW[18] (T = 0 and all mod_naf <= 1 targets), plus
 * Joint R10 dCh10 Carry Intersection (with exact bit-31 E8R[31] = ~E8L[31]).
 *
 * Algebraic Identity (all 32 bits, zero bit-31 exception):
 *   dw18ChTerm(E10L, E10R, E8L)
 *     = ((~E10R) & (E8L ^ 0x80000000)) - ((~E10L) & E8L)   (mod 2^32)
 *     = ((E8L ^ flip) & xE10) - M + Z31                    (mod 2^32)
 *   where:
 *     xE10 = E10L ^ E10R
 *     P    = E10L & (~E10R)
 *     M    = (~E10L) & E10R
 *     Z31  = ((~E10L) & (~E10R)) & 0x80000000
 *     flip = M | (P & 0x80000000).
 *
 * Sign Conventions (explicit to prevent ambiguity):
 *   - Primary API (matches C2 spec):
 *       dw18ChTerm(E10L, E10R, E8L) + r_base == target   (mod 2^32)
 *     Set S0 = (0u - r_base) + M - Z31. Then:
 *       dw18ChTerm(E10L, E10R, E8L) + r_base == target
 *       <==> ((E8L ^ flip) & xE10) == S0 + target   (mod 2^32).
 *   - H219 wrapper:
 *       dw18Val(E10L, E10R, r_base_h219, E8L)
 *         = r_base_h219 - dw18ChTerm(E10L, E10R, E8L) == target_h219
 *       <==> dw18ChTerm + (-r_base_h219) == -target_h219.
 *     For target == 0 and for the symmetric set mod_naf <= 1 = {0} U {+-2^j},
 *     negating target leaves membership invariant.
 *
 * Portability:
 *   Strict ISO C99 (-std=c99 -O3 -Wall -Wextra -Wpedantic -Werror), zero x86
 *   intrinsics, zero heap allocation, zero mutable globals, CUDA-portable via
 *   DW18I_HD macro (__host__ __device__ __forceinline__ under __CUDACC__).
 *
 * Attribution:
 *   - Lamb (@lamb356): Waves 64-83 JointE8DP, eq_d27z, ctz freeze, and
 *     dW[18] Inverse-MITM telescope.
 *   - CyberAxe (@Jbenisek): start_step=13 6-stage zero-rotation closer.
 *   - Dariia Porechna (@dariolina, valid Yukon submission
 *     ef0e26f8-c821-488c-9326-8eaf0b223028): foundational SHA-256
 *     Double-Claw / < 2^80 collision track.
 *   - Devon Jonte (devonjonte/hash-collision-frontier): BLAKE3 differential
 *     frontier lineage.
 */
#ifndef DW18_MODNAF1_INV_H
#define DW18_MODNAF1_INV_H

#include <stdint.h>

#ifdef __CUDACC__
#define DW18I_HD __host__ __device__ __forceinline__
#else
#define DW18I_HD static inline
#endif

#define DW18I_H32 0x80000000u

#ifdef __cplusplus
extern "C" {
#endif

/* ---------- Portable bit primitives (ISO C99 + CUDA) ---------- */

DW18I_HD uint32_t dw18i_rotr32(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32u - n));
}

DW18I_HD uint32_t dw18i_S1(uint32_t x) {
    return dw18i_rotr32(x, 6u) ^ dw18i_rotr32(x, 11u) ^ dw18i_rotr32(x, 25u);
}

DW18I_HD uint32_t dw18i_ch32(uint32_t e, uint32_t f, uint32_t g) {
    return (e & f) ^ ((~e) & g);
}

DW18I_HD uint32_t dw18i_ctz32(uint32_t x) {
    static const uint8_t MOD37[37] = {
        32, 0, 1, 26, 2, 23, 27, 0, 3, 16, 24, 30, 28, 11, 0, 13,
        4, 7, 17, 0, 25, 22, 31, 15, 29, 10, 12, 6, 0, 21, 14, 9,
        5, 20, 8, 19, 18
    };
    if (x == 0u) return 32u;
    return (uint32_t)MOD37[(x & (0u - x)) % 37u];
}

DW18I_HD uint32_t dw18i_msb32(uint32_t x) {
    uint32_t r = 0u;
    if (x >= 0x00010000u) { x >>= 16u; r += 16u; }
    if (x >= 0x00000100u) { x >>= 8u;  r += 8u;  }
    if (x >= 0x00000010u) { x >>= 4u;  r += 4u;  }
    if (x >= 0x00000004u) { x >>= 2u;  r += 2u;  }
    if (x >= 0x00000002u) { r += 1u; }
    return r;
}

DW18I_HD uint32_t dw18i_popcnt32(uint32_t x) {
    x -= (x >> 1u) & 0x55555555u;
    x = (x & 0x33333333u) + ((x >> 2u) & 0x33333333u);
    x = (x + (x >> 4u)) & 0x0f0f0f0fu;
    return (x * 0x01010101u) >> 24u;
}

DW18I_HD uint32_t dw18i_ch_term(uint32_t el10, uint32_t er10, uint32_t e8l) {
    return ((~er10) & (e8l ^ DW18I_H32)) - ((~el10) & e8l);
}

DW18I_HD void dw18i_params(uint32_t el10, uint32_t er10,
                           uint32_t *xe10, uint32_t *M,
                           uint32_t *Z31, uint32_t *flip) {
    uint32_t p = el10 & (~er10);
    uint32_t m = (~el10) & er10;
    *xe10 = el10 ^ er10;
    *M = m;
    *Z31 = ((~el10) & (~er10)) & DW18I_H32;
    *flip = m | (p & DW18I_H32);
}

DW18I_HD uint64_t dw18i_fiber_card(uint32_t el10, uint32_t er10) {
    uint32_t hw = dw18i_popcnt32(el10 ^ er10);
    return (uint64_t)1u << (32u - hw);
}

/* ---------- (a) Exact T = 0 Affine-Fiber Preimage Inverters ---------- */

/*
 * (a1) O(1) exact algebraic inverter solving:
 *        dw18ChTerm(el10, er10, e8l) + r_base == 0  (mod 2^32).
 *      Returns 1 iff a solution exists, and writes the exact affine fiber
 *      (out_e8l_mask = el10 ^ er10, out_e8l_val) such that e8l is a solution
 *      iff (e8l & out_e8l_mask) == out_e8l_val (cardinality 2^(32 - hw(xE10))).
 */
DW18I_HD int dw18_exact_t0_inv(uint32_t el10, uint32_t er10, uint32_t r_base,
                               uint32_t *out_e8l_mask, uint32_t *out_e8l_val) {
    uint32_t xe10, m, z31, flip;
    dw18i_params(el10, er10, &xe10, &m, &z31, &flip);
    uint32_t s0 = (0u - r_base) + m - z31;
    if ((s0 & (~xe10)) != 0u) {
        if (out_e8l_mask) *out_e8l_mask = xe10;
        if (out_e8l_val)  *out_e8l_val  = 0u;
        return 0;
    }
    if (out_e8l_mask) *out_e8l_mask = xe10;
    if (out_e8l_val)  *out_e8l_val  = (s0 ^ flip) & xe10;
    return 1;
}

/*
 * (a2) Exact O(32) 2-state carry automaton (direct bit-by-bit semantics on
 *      dw18ChTerm + r_base == 0 mod 2^32, no algebraic shortcut). Used to
 *      cross-check dw18_exact_t0_inv and match the Lean 4 bit-step automaton.
 */
DW18I_HD int dw18_exact_t0_inv_auto(uint32_t el10, uint32_t er10, uint32_t r_base,
                                    uint32_t *out_e8l_mask, uint32_t *out_e8l_val) {
    uint32_t nl = ~el10, nr = ~er10;
    uint32_t xe10 = el10 ^ er10;
    /* borrow bw in {0, 1} for: ((~er10)&(e8l^H32)) - ((~el10)&e8l) == -r_base */
    uint32_t target = 0u - r_base;
    /* Forward reachability: bit 0 = bw=0, bit 1 = bw=1 */
    uint32_t m = 1u;
    uint32_t val = 0u;
    for (uint32_t k = 0u; k < 31u; k++) {
        int nlk = (int)((nl >> k) & 1u);
        int nrk = (int)((nr >> k) & 1u);
        int tk  = (int)((target >> k) & 1u);
        uint32_t nm = 0u;
        int chosen_u = 0;
        for (int bw = 0; bw < 2; bw++) {
            if (!((m >> bw) & 1u)) continue;
            for (int u = 0; u < 2; u++) {
                int v = (nrk & u) - (nlk & u) - bw;
                if ((v & 1) == tk) {
                    int nbw = (v < 0) ? 1 : 0;
                    nm |= (uint32_t)(1u << nbw);
                    if ((xe10 >> k) & 1u) chosen_u = u;
                }
            }
        }
        if (nm == 0u) {
            if (out_e8l_mask) *out_e8l_mask = xe10;
            if (out_e8l_val)  *out_e8l_val  = 0u;
            return 0;
        }
        m = nm;
        if ((xe10 >> k) & 1u) val |= ((uint32_t)chosen_u << k);
    }
    /* Bit 31: E8R[31] = E8L[31] ^ 1, no outgoing borrow mod 2^32 */
    {
        int nl31 = (int)((nl >> 31u) & 1u);
        int nr31 = (int)((nr >> 31u) & 1u);
        int t31  = (int)((target >> 31u) & 1u);
        int ok = 0, chosen_u = 0;
        for (int bw = 0; bw < 2; bw++) {
            if (!((m >> bw) & 1u)) continue;
            for (int u = 0; u < 2; u++) {
                int v = (nr31 & (u ^ 1)) - (nl31 & u) - bw;
                if ((v & 1) == t31) {
                    ok = 1;
                    if (xe10 & DW18I_H32) chosen_u = u;
                }
            }
        }
        if (!ok) {
            if (out_e8l_mask) *out_e8l_mask = xe10;
            if (out_e8l_val)  *out_e8l_val  = 0u;
            return 0;
        }
        if (xe10 & DW18I_H32) val |= ((uint32_t)chosen_u << 31u);
    }
    if (out_e8l_mask) *out_e8l_mask = xe10;
    if (out_e8l_val)  *out_e8l_val  = val;
    return 1;
}

/* H219 sign wrapper: r_base_h219 - dw18ChTerm(el10, er10, e8l) == target */
DW18I_HD int dw18_exact_val_inv(uint32_t el10, uint32_t er10,
                                uint32_t r_base_h219, uint32_t target,
                                uint32_t *out_e8l_mask, uint32_t *out_e8l_val) {
    return dw18_exact_t0_inv(el10, er10, target - r_base_h219,
                             out_e8l_mask, out_e8l_val);
}

/* ---------- (b) Exact mod_naf <= 1 Preimage Automata & Closed Form ---------- */

/*
 * (b1) Exact O(32) 5-state bit-parallel carry automaton deciding whether ANY E8L
 *      satisfies dw18ChTerm(el10, er10, E8L) + r_base in {0} U {+-2^j : 0<=j<32}.
 *      Uses S0 = -r_base + M - Z31 and solves exists z, (z & ~xE10) == 0 and
 *      z == S0 + d (mod 2^32) with d in {0} U {+-2^j}.
 *
 *      State bitmask (5 bits in a single uint32_t):
 *        bit 0: mode =  0 (unspent), c = 0
 *        bit 1: mode = +1 (spent +2^j), carry = 0
 *        bit 2: mode = +1 (spent +2^j), carry = 1
 *        bit 3: mode = -1 (spent -2^j), borrow = 0
 *        bit 4: mode = -1 (spent -2^j), borrow = 1
 */
DW18I_HD int dw18_modnaf1_dp(uint32_t el10, uint32_t er10, uint32_t r_base) {
    uint32_t xe10, m, z31, flip;
    dw18i_params(el10, er10, &xe10, &m, &z31, &flip);
    uint32_t s0 = (0u - r_base) + m - z31;
    uint32_t st = 1u; /* start in (mode=0, carry=0) */
    for (uint32_t k = 0u; k < 32u; k++) {
        uint32_t sb = (s0 >> k) & 1u;
        uint32_t xb = (xe10 >> k) & 1u;
        /* Branchless masks:
         *   allow_eq = 1 iff z_k = sb is allowed     (sb == 0 || xb == 1)
         *   allow_fl = 1 iff z_k = sb ^ 1 is allowed (sb == 1 || xb == 1) */
        uint32_t allow_eq = (sb ^ 1u) | xb;
        uint32_t allow_fl = sb | xb;
        uint32_t eq_m = 0u - allow_eq;
        uint32_t fl_m = 0u - allow_fl;
        uint32_t add_bit = 1u << (1u + sb);        /* bit 1 (c=0) if sb=0, bit 2 (c=1) if sb=1 */
        uint32_t sub_bit = 1u << (4u - sb);        /* bit 4 (b=1) if sb=0, bit 3 (b=0) if sb=1 */
        uint32_t s0_m = 0u - (st & 1u);
        uint32_t s1_m = 0u - ((st >> 1u) & 1u);
        uint32_t s2_m = 0u - ((st >> 2u) & 1u);
        uint32_t s3_m = 0u - ((st >> 3u) & 1u);
        uint32_t s4_m = 0u - ((st >> 4u) & 1u);
        uint32_t nst =
            (s0_m & ((1u & eq_m) | ((add_bit | sub_bit) & fl_m))) |
            (s1_m & (2u & eq_m)) |
            (s2_m & (add_bit & fl_m)) |
            (s3_m & (8u & eq_m)) |
            (s4_m & (sub_bit & fl_m));
        st = nst;
        if (st == 0u) return 0;
    }
    return 1;
}

/*
 * (b2) Exact O(1) closed-form classification returning a 3-bit mask for
 *      dw18ChTerm(el10, er10, E8L) + r_base == d (mod 2^32):
 *        bit 0: d = 0 reachable
 *        bit 1: exists j in [0..31], d = +2^j reachable
 *        bit 2: exists j in [0..31], d = -2^j reachable
 *      Exact mathematical equivalence to dw18_modnaf1_dp (bit0|bit1|bit2 != 0).
 */
DW18I_HD uint32_t dw18_modnaf1_mask(uint32_t el10, uint32_t er10, uint32_t r_base) {
    uint32_t xe10, m, z31, flip;
    dw18i_params(el10, er10, &xe10, &m, &z31, &flip);
    uint32_t s0 = (0u - r_base) + m - z31;
    uint32_t bad = s0 & (~xe10);
    uint32_t res = 0u;

    if (bad == 0u) {
        res |= 1u; /* d = 0 */
        /* d = +2^j: either set some zero of s0 inside xe10, or wrap bit 31 */
        if ((((~s0) & xe10) != 0u) || ((s0 & DW18I_H32) != 0u)) res |= 2u;
        /* d = -2^j: if s0 != 0 clear any 1-bit; if s0 == 0 need xe10[31] == 1 */
        if ((s0 != 0u) || ((xe10 & DW18I_H32) != 0u)) res |= 4u;
        return res;
    }
    /* d = +2^j with bad != 0: s0 must be all-1s on [lo..hi], and the lowest
     * 0-bit of s0 above hi (if any) must lie in xe10. */
    {
        uint32_t lo = dw18i_ctz32(bad);
        uint32_t hi = dw18i_msb32(bad);
        uint32_t hi_mask = (hi == 31u) ? 0xffffffffu : ((1u << (hi + 1u)) - 1u);
        uint32_t lo_mask = (lo == 0u)  ? 0u          : ((1u << lo) - 1u);
        uint32_t span = hi_mask ^ lo_mask;
        if (((~s0) & span) == 0u) {
            if (hi == 31u) {
                res |= 2u;
            } else {
                uint32_t above = 0xffffffffu << (hi + 1u);
                uint32_t t = (~s0) & above;
                if (t == 0u || (((t & (0u - t)) & xe10) != 0u)) res |= 2u;
            }
        }
    }
    /* d = -2^j with bad != 0: reachable iff popcount(bad) == 1 (pick j = ctz(bad)). */
    if ((bad & (bad - 1u)) == 0u) res |= 4u;
    return res;
}

DW18I_HD int dw18_modnaf1_fast(uint32_t el10, uint32_t er10, uint32_t r_base) {
    return (dw18_modnaf1_mask(el10, er10, r_base) != 0u) ? 1 : 0;
}

/*
 * (b3) Exact O(32) witness reconstruction via the 5-state carry automaton.
 *      If reachable, returns 1 and sets (*out_e8l, *out_sign in {0,+1,-1},
 *      *out_j in [0..31]) satisfying:
 *        dw18ChTerm(el10, er10, *out_e8l) + r_base
 *          == (out_sign == 0 ? 0 : (out_sign > 0 ? (1u << out_j) : (0u - (1u << out_j)))).
 *      Prefers sign = 0, then +1, then -1.
 */
DW18I_HD int dw18_modnaf1_witness(uint32_t el10, uint32_t er10, uint32_t r_base,
                                  uint32_t *out_e8l, int *out_sign, uint32_t *out_j) {
    uint32_t xe10, m, z31, flip;
    dw18i_params(el10, er10, &xe10, &m, &z31, &flip);
    uint32_t s0 = (0u - r_base) + m - z31;
    uint8_t fwd[33];
    fwd[0] = 1u;
    for (uint32_t k = 0u; k < 32u; k++) {
        uint32_t st = (uint32_t)fwd[k];
        uint32_t sb = (s0 >> k) & 1u;
        uint32_t xb = (xe10 >> k) & 1u;
        uint32_t nst = 0u;
        if (st & 1u) {
            if (sb == 0u || xb) nst |= 1u;
            if (sb == 1u || xb) nst |= (1u << (1u + sb));
            if (sb == 1u || xb) nst |= (1u << (3u + (1u - sb)));
        }
        if ((st & 2u) && (sb == 0u || xb)) nst |= 2u;
        if ((st & 4u) && (sb == 1u || xb)) nst |= (1u << (1u + sb));
        if ((st & 8u) && (sb == 0u || xb)) nst |= 8u;
        if ((st & 16u) && (sb == 1u || xb)) nst |= (1u << (3u + (1u - sb)));
        fwd[k + 1u] = (uint8_t)nst;
        if (nst == 0u) return 0;
    }
    /* Choose accepting final state (prefer mode=0, then +1, then -1) */
    uint32_t cur = 0u;
    for (uint32_t s = 0u; s < 5u; s++) {
        if ((fwd[32] >> s) & 1u) { cur = s; break; }
    }
    uint32_t z = 0u;
    int sign = 0;
    uint32_t j_hit = 0u;
    for (int ki = 31; ki >= 0; ki--) {
        uint32_t k = (uint32_t)ki;
        uint32_t st = (uint32_t)fwd[k];
        uint32_t sb = (s0 >> k) & 1u;
        uint32_t xb = (xe10 >> k) & 1u;
        uint32_t prev = 0u, zk = 0u;
        int found = 0;
        if (cur == 0u) {
            prev = 0u; zk = sb; found = 1;
        } else if (cur == 1u || cur == 2u) {
            /* Try continuing from mode=+1 first */
            if ((st & 2u) && cur == 1u && (sb == 0u || xb)) { prev = 1u; zk = sb; found = 1; }
            else if ((st & 4u) && (1u + sb) == cur && (sb == 1u || xb)) { prev = 2u; zk = sb ^ 1u; found = 1; }
            else if ((st & 1u) && (1u + sb) == cur && (sb == 1u || xb)) {
                prev = 0u; zk = sb ^ 1u; sign = 1; j_hit = k; found = 1;
            }
        } else {
            /* cur in {3, 4}: try continuing from mode=-1 first */
            if ((st & 8u) && cur == 3u && (sb == 0u || xb)) { prev = 3u; zk = sb; found = 1; }
            else if ((st & 16u) && (3u + (1u - sb)) == cur && (sb == 1u || xb)) { prev = 4u; zk = sb ^ 1u; found = 1; }
            else if ((st & 1u) && (3u + (1u - sb)) == cur && (sb == 1u || xb)) {
                prev = 0u; zk = sb ^ 1u; sign = -1; j_hit = k; found = 1;
            }
        }
        if (!found) return 0;
        z |= (zk << k);
        cur = prev;
    }
    if (out_e8l)  *out_e8l  = (z ^ flip) & xe10;
    if (out_sign) *out_sign = sign;
    if (out_j)    *out_j    = j_hit;
    return 1;
}

/* ---------- (c) Joint dW[18] + R10 Exact dCh10 Carry Intersection ---------- */

/*
 * Exact R10 dCh10 carry check for a partially pinned E8L:
 *   e8l_mask[k] == 1 fixes E8L[k] = e8l_val[k]; e8l_mask[k] == 0 leaves E8L[k] free.
 *   Checks whether there exist (E8L, E7L) with (E8L & e8l_mask) == (e8l_val & e8l_mask),
 *   E8R = E8L ^ 0x80000000, E7R = E7L, such that:
 *     ch(e9r, E8R, E7R) - ch(e9l, E8L, E7L) == rem10  (mod 2^32).
 *   Exact at bit 31 (including e9l[31] == e9r[31] == 1 => d_31 = 1 - 2*u).
 */
DW18I_HD int dw18i_r10_dch10_masked_ok(uint32_t e9l, uint32_t e9r, uint32_t rem10,
                                       uint32_t e8l_mask, uint32_t e8l_val) {
    /* Carry state bitmask: bit 0 => c = -1, bit 1 => c = 0. Start at c = 0 (m = 2). */
    uint32_t m = 2u;
    for (uint32_t k = 0u; k < 31u; k++) {
        int l9 = (int)((e9l >> k) & 1u);
        int r9 = (int)((e9r >> k) & 1u);
        int rb = (int)((rem10 >> k) & 1u);
        uint32_t nm = 0u;
        if (l9 == r9) {
            /* d_k = 0 identically for all (E8L[k], E7L[k]) */
            if ((m & 1u) && ((-rb - 1) & 1) == 0) nm |= 1u; /* (-2)>>1 = -1 */
            if ((m & 2u) && (rb == 0))            nm |= 2u; /* 0>>1 = 0 */
        } else {
            int fx = (int)((e8l_mask >> k) & 1u);
            if (!fx) {
                /* d_k in {-1, 0, +1} */
                if (m & 1u) nm |= (rb == 0) ? 3u : 1u;
                if (m & 2u) nm |= (rb == 0) ? 2u : 3u;
            } else {
                int fv = (int)((e8l_val >> k) & 1u);
                /* (l9=1,r9=0): d = e7 - fv; (l9=0,r9=1): d = fv - e7.
                 * d in {0,+1} iff (l9 ^ fv) == 1; else d in {-1,0}. */
                int pos_mode = l9 ^ fv;
                if (pos_mode) {
                    if (m & 1u) nm |= (rb == 0) ? 2u : 1u; /* rb=0: d=1->nc=0; rb=1: d=0->nc=-1 */
                    if (m & 2u) nm |= 2u;                   /* rb=0: d=0->nc=0; rb=1: d=1->nc=0 */
                } else {
                    if (m & 1u) nm |= 1u;                   /* rb=0: d=-1->nc=-1; rb=1: d=0->nc=-1 */
                    if (m & 2u) nm |= (rb == 0) ? 2u : 1u; /* rb=0: d=0->nc=0; rb=1: d=-1->nc=-1 */
                }
            }
        }
        m = nm;
        if (m == 0u) return 0;
    }
    /* Bit 31: E8R[31] = E8L[31] ^ 1, no outgoing carry mod 2^32. */
    {
        int l9 = (int)((e9l >> 31u) & 1u);
        int r9 = (int)((e9r >> 31u) & 1u);
        int rb = (int)((rem10 >> 31u) & 1u);
        if (l9 != r9) return 1; /* e7[31] free covers both parities even if u is fixed */
        /* l9 == r9: need_odd = l9 (0 if both 0, 1 if both 1 since d_31 = 1 - 2*u) */
        int c0_ok = ((m & 1u) && (((rb + 1 + l9) & 1) == 0));
        int c1_ok = ((m & 2u) && (((rb + l9) & 1) == 0));
        return (c0_ok || c1_ok) ? 1 : 0;
    }
}

/*
 * (c1) Joint exact dw18ChTerm + r_base == 0 AND R10 dCh10 carry check in O(32).
 *      Returns 1 iff there exists (E8L, E7L) satisfying BOTH equations
 *      simultaneously; also outputs the pinned E8L affine fiber (mask, val).
 */
DW18I_HD int dw18_t0_with_r10_carry_dp(uint32_t el10, uint32_t er10,
                                       uint32_t e9l, uint32_t e9r,
                                       uint32_t r_base, uint32_t rem10,
                                       uint32_t *out_e8l_mask,
                                       uint32_t *out_e8l_val) {
    uint32_t mask, val;
    if (!dw18_exact_t0_inv(el10, er10, r_base, &mask, &val)) {
        if (out_e8l_mask) *out_e8l_mask = mask;
        if (out_e8l_val)  *out_e8l_val  = 0u;
        return 0;
    }
    if (out_e8l_mask) *out_e8l_mask = mask;
    if (out_e8l_val)  *out_e8l_val  = val;
    return dw18i_r10_dch10_masked_ok(e9l, e9r, rem10, mask, val);
}

/*
 * (c2) Single-pass fused O(32) joint (dw18ChTerm + r_base == 0) AND R10 dCh10
 *      automaton (carry_dw18 in {0,1} x carry_r10 in {-1,0} = 4-bit state mask,
 *      no algebraic pre-pass). Exact equivalence to dw18_t0_with_r10_carry_dp.
 */
DW18I_HD int dw18_t0_with_r10_carry_singlepass(uint32_t el10, uint32_t er10,
                                               uint32_t e9l, uint32_t e9r,
                                               uint32_t r_base, uint32_t rem10) {
    uint32_t nl = ~el10, nr = ~er10;
    uint32_t tgt = 0u - r_base;
    /* State bit (bw_dw << 1) | ci_r10, where bw_dw in {0,1}, ci_r10=0 (c=-1), 1 (c=0).
     * Initial state: bw_dw = 0, c = 0 => state 1 (mask = 1u << 1 = 2u). */
    uint32_t st = 2u;
    for (uint32_t k = 0u; k < 31u; k++) {
        int nlk = (int)((nl >> k) & 1u);
        int nrk = (int)((nr >> k) & 1u);
        int tk  = (int)((tgt >> k) & 1u);
        int l9  = (int)((e9l >> k) & 1u);
        int r9  = (int)((e9r >> k) & 1u);
        int rb  = (int)((rem10 >> k) & 1u);
        uint32_t nst = 0u;
        for (int s = 0; s < 4; s++) {
            if (!((st >> s) & 1u)) continue;
            int bw = s >> 1;
            int c10 = (s & 1) - 1;
            for (int u = 0; u < 2; u++) {
                int vdw = (nrk & u) - (nlk & u) - bw;
                if ((vdw & 1) != tk) continue;
                int nbw = (vdw < 0) ? 1 : 0;
                for (int e7 = 0; e7 < 2; e7++) {
                    int d10 = (r9 ? u : e7) - (l9 ? u : e7);
                    int s10 = d10 - rb + c10;
                    if (s10 & 1) continue;
                    int nc10 = s10 >> 1;
                    if (nc10 < -1 || nc10 > 0) continue;
                    nst |= (uint32_t)(1u << ((nbw << 1) | (nc10 + 1)));
                    if (l9 == r9) break; /* e7 cancels when l9 == r9 */
                }
            }
        }
        st = nst;
        if (st == 0u) return 0;
    }
    /* Bit 31: E8R[31] = E8L[31] ^ 1, no outgoing carries mod 2^32. */
    {
        int nl31 = (int)((nl >> 31u) & 1u);
        int nr31 = (int)((nr >> 31u) & 1u);
        int t31  = (int)((tgt >> 31u) & 1u);
        int l9   = (int)((e9l >> 31u) & 1u);
        int r9   = (int)((e9r >> 31u) & 1u);
        int rb   = (int)((rem10 >> 31u) & 1u);
        for (int s = 0; s < 4; s++) {
            if (!((st >> s) & 1u)) continue;
            int bw = s >> 1;
            int c10 = (s & 1) - 1;
            for (int u = 0; u < 2; u++) {
                int vdw = (nr31 & (u ^ 1)) - (nl31 & u) - bw;
                if ((vdw & 1) != t31) continue;
                for (int e7 = 0; e7 < 2; e7++) {
                    int d10 = (r9 ? (u ^ 1) : e7) - (l9 ? u : e7);
                    int s10 = d10 - rb + c10;
                    if ((s10 & 1) == 0) return 1;
                }
            }
        }
    }
    return 0;
}

/*
 * (c3) Joint witness reconstruction returning concrete (E8L, E7L) satisfying
 *      BOTH dw18ChTerm(el10, er10, E8L) + r_base == 0 AND
 *      ch(e9r, E8L ^ 0x80000000, E7L) - ch(e9l, E8L, E7L) == rem10 (mod 2^32).
 */
DW18I_HD int dw18_t0_with_r10_carry_witness(uint32_t el10, uint32_t er10,
                                            uint32_t e9l, uint32_t e9r,
                                            uint32_t r_base, uint32_t rem10,
                                            uint32_t *out_e8l, uint32_t *out_e7l) {
    uint32_t mask, val;
    if (!dw18_exact_t0_inv(el10, er10, r_base, &mask, &val)) return 0;
    uint8_t fwd[33];
    fwd[0] = 2u; /* c = 0 */
    for (uint32_t k = 0u; k < 31u; k++) {
        int l9 = (int)((e9l >> k) & 1u), r9 = (int)((e9r >> k) & 1u), rb = (int)((rem10 >> k) & 1u);
        int fx = (int)((mask >> k) & 1u), fv = (int)((val >> k) & 1u);
        uint32_t m = (uint32_t)fwd[k], nm = 0u;
        for (int ci = 0; ci < 2; ci++) {
            if (!((m >> ci) & 1u)) continue;
            int c = ci - 1;
            int u_lo = fx ? fv : 0, u_hi = fx ? fv : 1;
            for (int u = u_lo; u <= u_hi; u++) {
                for (int e7 = 0; e7 < 2; e7++) {
                    int d = (r9 ? u : e7) - (l9 ? u : e7);
                    int s = d - rb + c;
                    if (s & 1) continue;
                    int nc = s >> 1;
                    if (nc >= -1 && nc <= 0) nm |= (uint32_t)(1u << (nc + 1));
                }
            }
        }
        fwd[k + 1u] = (uint8_t)nm;
        if (nm == 0u) return 0;
    }
    /* Pick bit 31 transition */
    uint32_t e8l = val & mask, e7l = 0u;
    int need_ci = -1;
    {
        int l9 = (int)((e9l >> 31u) & 1u), r9 = (int)((e9r >> 31u) & 1u), rb = (int)((rem10 >> 31u) & 1u);
        int fx = (int)((mask >> 31u) & 1u), fv = (int)((val >> 31u) & 1u);
        uint32_t m = (uint32_t)fwd[31];
        int u_lo = fx ? fv : 0, u_hi = fx ? fv : 1;
        for (int ci = 0; ci < 2 && need_ci < 0; ci++) {
            if (!((m >> ci) & 1u)) continue;
            int c = ci - 1;
            for (int u = u_lo; u <= u_hi && need_ci < 0; u++) {
                for (int e7 = 0; e7 < 2; e7++) {
                    int d = (r9 ? (u ^ 1) : e7) - (l9 ? u : e7);
                    if (((d - rb + c) & 1) == 0) {
                        need_ci = ci;
                        if (!fx) e8l |= ((uint32_t)u << 31u);
                        e7l |= ((uint32_t)e7 << 31u);
                        break;
                    }
                }
            }
        }
    }
    if (need_ci < 0) return 0;
    for (int ki = 30; ki >= 0; ki--) {
        uint32_t k = (uint32_t)ki;
        int l9 = (int)((e9l >> k) & 1u), r9 = (int)((e9r >> k) & 1u), rb = (int)((rem10 >> k) & 1u);
        int fx = (int)((mask >> k) & 1u), fv = (int)((val >> k) & 1u);
        uint32_t m = (uint32_t)fwd[k];
        int u_lo = fx ? fv : 0, u_hi = fx ? fv : 1;
        int prev_ci = -1;
        for (int ci = 0; ci < 2 && prev_ci < 0; ci++) {
            if (!((m >> ci) & 1u)) continue;
            int c = ci - 1;
            for (int u = u_lo; u <= u_hi && prev_ci < 0; u++) {
                for (int e7 = 0; e7 < 2; e7++) {
                    int d = (r9 ? u : e7) - (l9 ? u : e7);
                    int s = d - rb + c;
                    if (s & 1) continue;
                    int nc = s >> 1;
                    if (nc == need_ci - 1) {
                        prev_ci = ci;
                        if (!fx) e8l |= ((uint32_t)u << k);
                        e7l |= ((uint32_t)e7 << k);
                        break;
                    }
                }
            }
        }
        if (prev_ci < 0) return 0;
        need_ci = prev_ci;
    }
    if (out_e8l) *out_e8l = e8l;
    if (out_e7l) *out_e7l = e7l;
    return 1;
}

/*
 * (c4) Joint mod_naf <= 1 AND R10 dCh10 carry check.
 *      Tests target = 0 and all feasible d = +-2^j whose affine E8L fiber
 *      is non-empty, returning 1 iff at least one survives R10 dCh10.
 */
DW18I_HD int dw18_modnaf1_with_r10_carry_dp(uint32_t el10, uint32_t er10,
                                            uint32_t e9l, uint32_t e9r,
                                            uint32_t r_base, uint32_t rem10) {
    uint32_t xe10, m, z31, flip;
    dw18i_params(el10, er10, &xe10, &m, &z31, &flip);
    uint32_t s0 = (0u - r_base) + m - z31;
    uint32_t nxe = ~xe10;
    if ((s0 & nxe) == 0u) {
        if (dw18i_r10_dch10_masked_ok(e9l, e9r, rem10, xe10, (s0 ^ flip) & xe10))
            return 1;
    }
    for (uint32_t j = 0u; j < 32u; j++) {
        uint32_t p = 1u << j;
        uint32_t sp = s0 + p;
        if ((sp & nxe) == 0u) {
            if (dw18i_r10_dch10_masked_ok(e9l, e9r, rem10, xe10, (sp ^ flip) & xe10))
                return 1;
        }
        if (j < 31u) {
            uint32_t sm = s0 - p;
            if ((sm & nxe) == 0u) {
                if (dw18i_r10_dch10_masked_ok(e9l, e9r, rem10, xe10, (sm ^ flip) & xe10))
                    return 1;
            }
        }
    }
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* DW18_MODNAF1_INV_H */
