/*
 * s3_exact_128_u64x2.h -- Register-Only Exact 128-State Stage-3 Filter (H265, Moonshot AK)
 *
 * Drop-in strict ISO C99 + CUDA (__host__ __device__) replacement for the loose
 * 32-state GPU Stage-3 filter (s3_fast_sat_u32_dev in h38_x2k_fused_v6.cu).
 *
 * Exact state layout (identical bit encoding to closer_v7p7's USE_S3_R8_LUT):
 *   2 x uint64_t (lo, hi): 128-state Moore bisimulation of COUPLED_192 (0 FP, 0 FN!)
 *     lo: c_e11 = 0, hi: c_e11 = 1
 *     bit position inside uint64_t: (c_a7 << 5) | ((c_d10 + 2) << 3) | ((c_sum + 1) << 1) | (c_r13 + 1)
 *       c_e11 in {0, 1}
 *       c_a7  in {0, 1}
 *       c_d10 in {-2, -1, 0, 1}   (carry of D10 = ch14 - maj10 - RHS_D10)
 *       c_sum in {-1,  0, 1, 2}   (c_sum = c_dE10 + c_e10, dropped by 32-state GPU filter!)
 *       c_r13 in {-1,  0}         (carry of R13 = ch13 - RHS_r13)
 *
 * Key properties:
 *   - 0 bytes LUT / shared memory / constant memory / stack array (pure 2-register ALU!)
 *   - 0 shared-memory bank conflicts, 0 local-memory spill
 *   - 0 signed-shift UB (strict ISO C99 + -fsanitize=address,undefined clean)
 *   - Early exit on empty frontier: if ((f0 | f1) == 0ULL) return 0;
 *   - Optional abort_bit output (0..31 when killed at bit b, -1 when killed by req_odd, 32 when SAT)
 *
 * Core bit-parallel algebraic identity (exact, zero table):
 *   For fixed (k0 = kde10 - dmaj10, cl, cr, r13b) and each (e10l, cs_par) in {0,1}^2:
 *     t      = k0 + e10l + cs_par - 1          in {-2..3}
 *     ncs_lo = ((t + 4) >> 1) - 1              in {0, 1, 2}
 *     (and for cs = cs_par + 2, ncs_hi = ncs_lo + 1 ALWAYS, since floor((x+2)/2) = floor(x/2) + 1!)
 *     tr     = cr ? (cr - 1) : ((t + 4) & 1)
 *     tl     = cl ? (cl - 1) : e10l
 *     du     = tr - tl - r13b + 2              in {0, 1, 2, 3}
 *     in_cr  = (du ^ 1) & 1
 *     out_cr = du >> 1
 *     in_sh  = (cs_par << 1) | in_cr           in {0..3}
 *     out_sh = (ncs_lo << 1) | out_cr          in {0..5}
 *     Both byte 0 (m0) and byte 2 (m1) of x = (sl >> in_sh0) & 0x00FF00FFu execute in parallel:
 *       u = (x >> in_sh) & 0x00110011u
 *       v = (u | (u >> 2)) & 0x00050005u
 *       out |= v << out_sh
 *
 * Credits:
 *   - Lamb (@lamb356)
 *   - CyberAxe (@Jbenisek)
 *   - Dariia Porechna (@dariolina, valid Yukon ef0e26f8-c821-488c-9326-8eaf0b223028)
 *   - Devon Jonte (devonjonte/hash-collision-frontier)
 */
#ifndef S3_EXACT_128_U64X2_H
#define S3_EXACT_128_U64X2_H

#include <stdint.h>

#ifdef __CUDACC__
#define S3E128_HD __host__ __device__ __forceinline__
#else
#define S3E128_HD static inline
#endif

#define S3E128_H32   0x80000000u
#define S3E128_INIT0 (1ULL << 19) /* c_e11=0, c_a7=0, c_d10=0 (idx 2), c_sum=0 (idx 1), c_r13=0 (idx 1) */
#define S3E128_INIT1 0ULL

S3E128_HD uint32_t s3e128_rotr32(uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
}
S3E128_HD uint32_t s3e128_S0(uint32_t x) {
    return s3e128_rotr32(x, 2) ^ s3e128_rotr32(x, 13) ^ s3e128_rotr32(x, 22);
}
S3E128_HD uint32_t s3e128_S1(uint32_t x) {
    return s3e128_rotr32(x, 6) ^ s3e128_rotr32(x, 11) ^ s3e128_rotr32(x, 25);
}
S3E128_HD uint32_t s3e128_maj32(uint32_t a, uint32_t b, uint32_t c) {
    return (a & b) ^ (a & c) ^ (b & c);
}

/* Single (e10l, cs_par) bit-parallel update on two 8-bit lanes packed at bytes 0 and 2. */
S3E128_HD uint32_t s3e128_r8_pair_term(
    uint32_t x, uint32_t k0_u, uint32_t cl, uint32_t cr, uint32_t r13b,
    uint32_t e10l, uint32_t cs_par
) {
    /* k0_u = (uint32_t)(kde10 - dmaj10 + 1) in {0, 1, 2, 3}, so t_u = k0_u + e10l + cs_par + 2 = t + 4 in {2..7} */
    uint32_t t_u    = k0_u + e10l + cs_par + 2u;
    uint32_t ncs_lo = (t_u >> 1) - 1u;                 /* in {0, 1, 2} */
    uint32_t tr     = cr ? (cr - 1u) : (t_u & 1u);     /* in {0, 1} */
    uint32_t tl     = cl ? (cl - 1u) : e10l;           /* in {0, 1} */
    uint32_t du     = (tr + 2u) - tl - r13b;           /* in {0, 1, 2, 3} */
    uint32_t in_cr  = (du ^ 1u) & 1u;                  /* in {0, 1} */
    uint32_t out_cr = du >> 1;                         /* in {0, 1} */
    uint32_t in_sh  = (cs_par << 1) | in_cr;           /* in {0..3} */
    uint32_t out_sh = (ncs_lo << 1) | out_cr;          /* in {0..5} */
    uint32_t u      = (x >> in_sh) & 0x00110011u;
    uint32_t v      = (u | (u >> 2)) & 0x00050005u;
    return v << out_sh;
}

/* Exact register-only (0 B memory!) 8-bit x 2 lane transition matching s3_r8_lut[cfg][m0] | (s3_r8_lut[cfg][m1] << 8).
 * Input x = (sl >> in_sh0) & 0x00FF00FFu.
 * k0_u = (uint32_t)(kde10 - dmaj10 + 1) in {0..3}.
 * cl   = e12l_b ? (1u + e11l) : 0u      in {0..2}.
 * cr   = e12r_b ? (1u + e11r) : 0u      in {0..2}.
 * r13b in {0, 1}. */
S3E128_HD uint32_t s3e128_r8_pair_alu_u32(
    uint32_t x, uint32_t k0_u, uint32_t cl, uint32_t cr, uint32_t r13b
) {
    uint32_t out = s3e128_r8_pair_term(x, k0_u, cl, cr, r13b, 0u, 0u)
                 | s3e128_r8_pair_term(x, k0_u, cl, cr, r13b, 0u, 1u)
                 | s3e128_r8_pair_term(x, k0_u, cl, cr, r13b, 1u, 0u)
                 | s3e128_r8_pair_term(x, k0_u, cl, cr, r13b, 1u, 1u);
    return (out & 0x00FFu) | ((out >> 8) & 0xFF00u);
}

/* 64-bit SWAR pair variant: runs (e10l=0, e10l=1) simultaneously in upper/lower 32-bit halves (CPU-64b fast path). */
S3E128_HD uint32_t s3e128_r8_pair_swar64(
    uint32_t x, uint32_t k0_u, uint32_t cl, uint32_t cr, uint32_t r13b
) {
    uint32_t out = 0u;
    /* Factor 2 x cs_par: within each cs_par, shift/OR two e10l values in 32-bit registers with zero 64-bit shift penalty on GPU,
     * and exploit shared x when computing t_u for both e10l=0 and e10l=1. */
    uint32_t tl0 = cl ? (cl - 1u) : 0u;
    uint32_t tl1 = cl ? (cl - 1u) : 1u;
    uint32_t t0_0 = k0_u + 2u;          /* e10l=0, cs_par=0 */
    uint32_t t0_1 = k0_u + 3u;          /* e10l=0, cs_par=1 (== e10l=1, cs_par=0!) */
    uint32_t t1_1 = k0_u + 4u;          /* e10l=1, cs_par=1 */
    uint32_t tr00 = cr ? (cr - 1u) : (t0_0 & 1u);
    uint32_t tr01 = cr ? (cr - 1u) : (t0_1 & 1u);
    uint32_t tr11 = cr ? (cr - 1u) : (t1_1 & 1u);
    uint32_t d0 = (tr00 + 2u) - tl0 - r13b;
    uint32_t d1 = (tr01 + 2u) - tl0 - r13b;
    uint32_t d2 = (tr01 + 2u) - tl1 - r13b;
    uint32_t d3 = (tr11 + 2u) - tl1 - r13b;

    uint64_t X = (uint64_t)x;
    uint64_t acc = 0ULL;
    {
        uint32_t s0 = (d0 ^ 1u) & 1u, o0 = ((t0_0 >> 1) - 1u) * 2u | (d0 >> 1);
        uint32_t s1 = 2u | ((d1 ^ 1u) & 1u), o1 = ((t0_1 >> 1) - 1u) * 2u | (d1 >> 1);
        uint64_t u = ((X >> s0) | ((X >> s1) << 32)) & 0x0011001100110011ULL;
        uint64_t v = (u | (u >> 2)) & 0x0005000500050005ULL;
        acc |= ((v & 0xFFFFFFFFULL) << o0) | ((v >> 32) << o1);
    }
    {
        uint32_t s2 = (d2 ^ 1u) & 1u, o2 = ((t0_1 >> 1) - 1u) * 2u | (d2 >> 1);
        uint32_t s3 = 2u | ((d3 ^ 1u) & 1u), o3 = ((t1_1 >> 1) - 1u) * 2u | (d3 >> 1);
        uint64_t u = ((X >> s2) | ((X >> s3) << 32)) & 0x0011001100110011ULL;
        uint64_t v = (u | (u >> 2)) & 0x0005000500050005ULL;
        acc |= ((v & 0xFFFFFFFFULL) << o2) | ((v >> 32) << o3);
    }
    out = (uint32_t)acc | (uint32_t)(acc >> 32);
    return (out & 0x00FFu) | ((out >> 8) & 0xFF00u);
}

/* Single-bit exact 128-state transition (pure registers, zero memory, zero UB).
 * Set is_msb = 1 at bit b == 31, else 0. */
S3E128_HD void s3e128_step_bit_u64x2(
    uint64_t f0, uint64_t f1,
    uint32_t de11b, uint32_t ka7b,
    uint32_t e13l, uint32_t e13r,
    uint32_t e12l, uint32_t e12r,
    uint32_t mla, uint32_t mlo, uint32_t mra, uint32_t mro,
    uint32_t rhs_d10, uint32_t kde10, uint32_t r13b,
    int is_msb,
    uint64_t *out_n0, uint64_t *out_n1
) {
    uint64_t n0 = 0ULL, n1 = 0ULL;
    uint32_t c_e11;
    for (c_e11 = 0u; c_e11 < 2u; c_e11++) {
        uint64_t fw = c_e11 ? f1 : f0;
        if (!fw) continue;
        uint32_t c_a7;
        for (c_a7 = 0u; c_a7 < 2u; c_a7++) {
            uint32_t sl = (uint32_t)(fw >> (c_a7 << 5));
            if (!sl) continue;
            uint32_t e11l;
            for (e11l = 0u; e11l < 2u; e11l++) {
                uint32_t se = e11l + de11b + c_e11;
                uint32_t e11r = se & 1u, nc_e11 = se >> 1;
                uint32_t sa7 = e11l + ka7b + c_a7;
                uint32_t a7b = sa7 & 1u, nc_a7 = sa7 >> 1;
                uint32_t ch14r = e13r ? e12r : e11r;
                uint32_t ch14l = e13l ? e12l : e11l;
                uint32_t mjr = mra | (mro & a7b);
                uint32_t mjl = mla | (mlo & a7b);
                /* sd_base = (ch14r - ch14l) - (mjr - mjl) - rhs_d10 in {-3..2}
                 * sd_u = sd_base + 4 in {1..6} (always >= 1, zero signed shift UB!) */
                uint32_t sd_u = (4u + ch14r + mjl) - (ch14l + mjr + rhs_d10);
                uint32_t in_sh0 = (sd_u & 1u) << 3;
                uint32_t out_cd0 = (sd_u - 1u) >> 1; /* in {0, 1, 2} */
                uint32_t x = (sl >> in_sh0) & 0x00FF00FFu;
                if (x) {
                    uint32_t pair;
                    if (!is_msb) {
                        /* k0_u = (kde10 - dmaj10) + 1 = kde10 + mjl + 1 - mjr in {0..3} */
                        uint32_t k0_u = (kde10 + 1u + mjl) - mjr;
                        uint32_t cl = e12l ? (1u + e11l) : 0u;
                        uint32_t cr = e12r ? (1u + e11r) : 0u;
                        pair = s3e128_r8_pair_alu_u32(x, k0_u, cl, cr, r13b);
                    } else {
                        pair = ((x & 0x000000FFu) ? 0x0008u : 0u)
                             | ((x & 0x00FF0000u) ? 0x0800u : 0u);
                    }
                    uint64_t shifted = (uint64_t)pair << ((nc_a7 << 5) | (out_cd0 << 3));
                    if (nc_e11) n1 |= shifted; else n0 |= shifted;
                }
            }
        }
    }
    *out_n0 = n0;
    *out_n1 = n1;
}

/* Branchless single-bit variant (no inner if/continue — ideal for divergent CUDA warps). */
S3E128_HD void s3e128_step_bit_u64x2_branchless(
    uint64_t f0, uint64_t f1,
    uint32_t de11b, uint32_t ka7b,
    uint32_t e13l, uint32_t e13r,
    uint32_t e12l, uint32_t e12r,
    uint32_t mla, uint32_t mlo, uint32_t mra, uint32_t mro,
    uint32_t rhs_d10, uint32_t kde10, uint32_t r13b,
    int is_msb,
    uint64_t *out_n0, uint64_t *out_n1
) {
    uint64_t n0 = 0ULL, n1 = 0ULL;
    uint32_t c_e11;
    for (c_e11 = 0u; c_e11 < 2u; c_e11++) {
        uint64_t fw = c_e11 ? f1 : f0;
        uint32_t c_a7;
        for (c_a7 = 0u; c_a7 < 2u; c_a7++) {
            uint32_t sl = (uint32_t)(fw >> (c_a7 << 5));
            uint32_t e11l;
            for (e11l = 0u; e11l < 2u; e11l++) {
                uint32_t se = e11l + de11b + c_e11;
                uint32_t e11r = se & 1u, nc_e11 = se >> 1;
                uint32_t sa7 = e11l + ka7b + c_a7;
                uint32_t a7b = sa7 & 1u, nc_a7 = sa7 >> 1;
                uint32_t ch14r = e13r ? e12r : e11r;
                uint32_t ch14l = e13l ? e12l : e11l;
                uint32_t mjr = mra | (mro & a7b);
                uint32_t mjl = mla | (mlo & a7b);
                uint32_t sd_u = (4u + ch14r + mjl) - (ch14l + mjr + rhs_d10);
                uint32_t in_sh0 = (sd_u & 1u) << 3;
                uint32_t out_cd0 = (sd_u - 1u) >> 1;
                uint32_t x = (sl >> in_sh0) & 0x00FF00FFu;
                uint32_t pair;
                if (!is_msb) {
                    uint32_t k0_u = (kde10 + 1u + mjl) - mjr;
                    uint32_t cl = e12l ? (1u + e11l) : 0u;
                    uint32_t cr = e12r ? (1u + e11r) : 0u;
                    pair = s3e128_r8_pair_alu_u32(x, k0_u, cl, cr, r13b);
                } else {
                    pair = ((x & 0x000000FFu) ? 0x0008u : 0u)
                         | ((x & 0x00FF0000u) ? 0x0800u : 0u);
                }
                uint64_t shifted = (uint64_t)pair << ((nc_a7 << 5) | (out_cd0 << 3));
                uint64_t mask1 = 0ULL - (uint64_t)nc_e11;
                n0 |= shifted & ~mask1;
                n1 |= shifted &  mask1;
            }
        }
    }
    *out_n0 = n0;
    *out_n1 = n1;
}

/* Core exact 128-state Stage-3 filter (works for BOTH dA11=0 and dA11!=0 cores!).
 * Returns 1 iff reachable state set at bit 32 is non-empty (0 FP, 0 FN vs closer_v7p7 USE_S3_R8_LUT).
 * Optional out_abort_bit: -1 (req_odd reject), 0..31 (dead at bit b), 32 (SAT). */
S3E128_HD int s3_exact_128_u64x2_core(
    uint32_t dE11, uint32_t K_A7,
    uint32_t E13L, uint32_t E13R,
    uint32_t E12L, uint32_t E12R,
    uint32_t A9L,  uint32_t A9R,
    uint32_t A8L,  uint32_t A8R,
    uint32_t RHS_D10, uint32_t K_dE10, uint32_t RHS_r13,
    int req_odd, int *out_abort_bit
) {
    if (req_odd && !(dE11 & 1u)) {
        if (out_abort_bit) *out_abort_bit = -1;
        return 0;
    }
    uint32_t mj_la = A9L & A8L, mj_lo = A9L | A8L;
    uint32_t mj_ra = A9R & A8R, mj_ro = A9R | A8R;
    uint64_t f0 = S3E128_INIT0, f1 = S3E128_INIT1;
    int b;
    for (b = 0; b < 32; b++) {
        uint64_t n0, n1;
        s3e128_step_bit_u64x2(
            f0, f1,
            (dE11 >> b) & 1u, (K_A7 >> b) & 1u,
            (E13L >> b) & 1u, (E13R >> b) & 1u,
            (E12L >> b) & 1u, (E12R >> b) & 1u,
            (mj_la >> b) & 1u, (mj_lo >> b) & 1u,
            (mj_ra >> b) & 1u, (mj_ro >> b) & 1u,
            (RHS_D10 >> b) & 1u, (K_dE10 >> b) & 1u, (RHS_r13 >> b) & 1u,
            (b == 31),
            &n0, &n1
        );
        f0 = n0; f1 = n1;
        if (!(f0 | f1)) {
            if (out_abort_bit) *out_abort_bit = b;
            return 0;
        }
    }
    if (out_abort_bit) *out_abort_bit = 32;
    return 1;
}

/* Branchless core variant (zero inner ifs; early exit per bit). */
S3E128_HD int s3_exact_128_u64x2_core_branchless(
    uint32_t dE11, uint32_t K_A7,
    uint32_t E13L, uint32_t E13R,
    uint32_t E12L, uint32_t E12R,
    uint32_t A9L,  uint32_t A9R,
    uint32_t A8L,  uint32_t A8R,
    uint32_t RHS_D10, uint32_t K_dE10, uint32_t RHS_r13,
    int req_odd, int *out_abort_bit
) {
    if (req_odd && !(dE11 & 1u)) {
        if (out_abort_bit) *out_abort_bit = -1;
        return 0;
    }
    uint32_t mj_la = A9L & A8L, mj_lo = A9L | A8L;
    uint32_t mj_ra = A9R & A8R, mj_ro = A9R | A8R;
    uint64_t f0 = S3E128_INIT0, f1 = S3E128_INIT1;
    int b;
    for (b = 0; b < 32; b++) {
        uint64_t n0, n1;
        s3e128_step_bit_u64x2_branchless(
            f0, f1,
            (dE11 >> b) & 1u, (K_A7 >> b) & 1u,
            (E13L >> b) & 1u, (E13R >> b) & 1u,
            (E12L >> b) & 1u, (E12R >> b) & 1u,
            (mj_la >> b) & 1u, (mj_lo >> b) & 1u,
            (mj_ra >> b) & 1u, (mj_ro >> b) & 1u,
            (RHS_D10 >> b) & 1u, (K_dE10 >> b) & 1u, (RHS_r13 >> b) & 1u,
            (b == 31),
            &n0, &n1
        );
        f0 = n0; f1 = n1;
        if (!(f0 | f1)) {
            if (out_abort_bit) *out_abort_bit = b;
            return 0;
        }
    }
    if (out_abort_bit) *out_abort_bit = 32;
    return 1;
}

/* SWAR64 core variant (uses s3e128_r8_pair_swar64 for 64-bit CPUs). */
S3E128_HD int s3_exact_128_u64x2_core_swar64(
    uint32_t dE11, uint32_t K_A7,
    uint32_t E13L, uint32_t E13R,
    uint32_t E12L, uint32_t E12R,
    uint32_t A9L,  uint32_t A9R,
    uint32_t A8L,  uint32_t A8R,
    uint32_t RHS_D10, uint32_t K_dE10, uint32_t RHS_r13,
    int req_odd, int *out_abort_bit
) {
    if (req_odd && !(dE11 & 1u)) {
        if (out_abort_bit) *out_abort_bit = -1;
        return 0;
    }
    uint32_t mj_la = A9L & A8L, mj_lo = A9L | A8L;
    uint32_t mj_ra = A9R & A8R, mj_ro = A9R | A8R;
    uint64_t f0 = S3E128_INIT0, f1 = S3E128_INIT1;
    int b;
    for (b = 0; b < 32; b++) {
        uint32_t de11b = (dE11 >> b) & 1u, ka7b = (K_A7 >> b) & 1u;
        uint32_t e13l = (E13L >> b) & 1u, e13r = (E13R >> b) & 1u;
        uint32_t e12l = (E12L >> b) & 1u, e12r = (E12R >> b) & 1u;
        uint32_t mla = (mj_la >> b) & 1u, mlo = (mj_lo >> b) & 1u;
        uint32_t mra = (mj_ra >> b) & 1u, mro = (mj_ro >> b) & 1u;
        uint32_t rhs_d10 = (RHS_D10 >> b) & 1u;
        uint32_t kde10 = (K_dE10 >> b) & 1u, r13b = (RHS_r13 >> b) & 1u;
        uint64_t n0 = 0ULL, n1 = 0ULL;
        uint32_t c_e11;
        for (c_e11 = 0u; c_e11 < 2u; c_e11++) {
            uint64_t fw = c_e11 ? f1 : f0;
            if (!fw) continue;
            uint32_t c_a7;
            for (c_a7 = 0u; c_a7 < 2u; c_a7++) {
                uint32_t sl = (uint32_t)(fw >> (c_a7 << 5));
                if (!sl) continue;
                uint32_t e11l;
                for (e11l = 0u; e11l < 2u; e11l++) {
                    uint32_t se = e11l + de11b + c_e11;
                    uint32_t e11r = se & 1u, nc_e11 = se >> 1;
                    uint32_t sa7 = e11l + ka7b + c_a7;
                    uint32_t a7b = sa7 & 1u, nc_a7 = sa7 >> 1;
                    uint32_t ch14r = e13r ? e12r : e11r;
                    uint32_t ch14l = e13l ? e12l : e11l;
                    uint32_t mjr = mra | (mro & a7b);
                    uint32_t mjl = mla | (mlo & a7b);
                    uint32_t sd_u = (4u + ch14r + mjl) - (ch14l + mjr + rhs_d10);
                    uint32_t in_sh0 = (sd_u & 1u) << 3;
                    uint32_t out_cd0 = (sd_u - 1u) >> 1;
                    uint32_t x = (sl >> in_sh0) & 0x00FF00FFu;
                    if (x) {
                        uint32_t pair;
                        if (b < 31) {
                            uint32_t k0_u = (kde10 + 1u + mjl) - mjr;
                            uint32_t cl = e12l ? (1u + e11l) : 0u;
                            uint32_t cr = e12r ? (1u + e11r) : 0u;
                            pair = s3e128_r8_pair_swar64(x, k0_u, cl, cr, r13b);
                        } else {
                            pair = ((x & 0x000000FFu) ? 0x0008u : 0u)
                                 | ((x & 0x00FF0000u) ? 0x0800u : 0u);
                        }
                        uint64_t shifted = (uint64_t)pair << ((nc_a7 << 5) | (out_cd0 << 3));
                        if (nc_e11) n1 |= shifted; else n0 |= shifted;
                    }
                }
            }
        }
        f0 = n0; f1 = n1;
        if (!(f0 | f1)) {
            if (out_abort_bit) *out_abort_bit = b;
            return 0;
        }
    }
    if (out_abort_bit) *out_abort_bit = 32;
    return 1;
}

/* Optional tiny 72 B (18 x uint32_t) exact matrix seed table: 256x smaller than
 * closer_v7p7's 18,432 B s3_r8_lut! Zero shared memory, zero bank conflicts.
 * Set S3E128_ENABLE_SEED72=0 to compile strictly 0-byte table-free. */
#ifndef S3E128_ENABLE_SEED72
#define S3E128_ENABLE_SEED72 1
#endif

#if S3E128_ENABLE_SEED72
#ifdef __CUDACC__
__device__ __constant__ static const uint32_t S3E128_SEED18[18] = {
#else
static const uint32_t S3E128_SEED18[18] = {
#endif
    0x00060200u, 0x06000001u, 0x02040201u, 0x04010101u, 0x08020202u, 0x02040201u,
    0x08020202u, 0x02040201u, 0x0a000200u, 0x00050001u, 0x000a0002u, 0x0a000200u,
    0x02040201u, 0x04010101u, 0x00050001u, 0x05000100u, 0x0a000200u, 0x00050001u
};

#ifdef __CUDACC__
__device__ __constant__ static const uint32_t S3E128_M4_EXP32[16] = {
#else
static const uint32_t S3E128_M4_EXP32[16] = {
#endif
    0x00000000u, 0x000000ffu, 0x0000ff00u, 0x0000ffffu,
    0x00ff0000u, 0x00ff00ffu, 0x00ffff00u, 0x00ffffffu,
    0xff000000u, 0xff0000ffu, 0xff00ff00u, 0xff00ffffu,
    0xffff0000u, 0xffff00ffu, 0xffffff00u, 0xffffffffu
};

/* 0-byte 3-op 4-bit-to-32-bit byte mask expander: exact for all n in 0..15. */
S3E128_HD uint32_t s3e128_expand4_u32(uint32_t n) {
    return (((n & 15u) * 0x00204081u) & 0x01010101u) * 0xFFu;
}

/* Reconstructs bytes 0..3 (lo) and 4..7 (lo << 2, zero byte bleed!) of the exact 64-bit
 * R8 Boolean transition matrix from the 72-byte SEED18 table for any (k0_u, cl, cr, r13b). */
S3E128_HD uint32_t s3e128_r8_mat_lo32(uint32_t k0_u, uint32_t cl, uint32_t cr, uint32_t r13b) {
    uint32_t s = S3E128_SEED18[(cl * 3u + cr) * 2u + r13b];
    if (k0_u & 1u) s = (s >> 16) | (s << 18);
    return s << (k0_u & 2u);
}

/* Pure 32-bit pair evaluator using ONLY 72 bytes of constant memory (0 B M4 table). */
S3E128_HD uint32_t s3e128_r8_pair_seed72(
    uint32_t x, uint32_t k0_u, uint32_t cl, uint32_t cr, uint32_t r13b
) {
    uint32_t s  = s3e128_r8_mat_lo32(k0_u, cl, cr, r13b);
    uint32_t s2 = s << 2;
    uint32_t m0 = x & 0xFFu;
    uint32_t m1 = (x >> 16) & 0xFFu;
    uint32_t y0 = (s & s3e128_expand4_u32(m0)) | (s2 & s3e128_expand4_u32(m0 >> 4));
    uint32_t y1 = (s & s3e128_expand4_u32(m1)) | (s2 & s3e128_expand4_u32(m1 >> 4));
    y0 |= y0 >> 16; y0 |= y0 >> 8;
    y1 |= y1 >> 16; y1 |= y1 >> 8;
    return (y0 & 0xFFu) | ((y1 & 0xFFu) << 8);
}

/* Pure 32-bit pair evaluator using 136 bytes of constant memory (72 B SEED18 + 64 B M4_EXP32). */
S3E128_HD uint32_t s3e128_r8_pair_seed136(
    uint32_t x, uint32_t k0_u, uint32_t cl, uint32_t cr, uint32_t r13b
) {
    uint32_t s  = s3e128_r8_mat_lo32(k0_u, cl, cr, r13b);
    uint32_t s2 = s << 2;
    uint32_t m0 = x & 0xFFu;
    uint32_t m1 = (x >> 16) & 0xFFu;
    uint32_t y0 = (s & S3E128_M4_EXP32[m0 & 15u]) | (s2 & S3E128_M4_EXP32[m0 >> 4]);
    uint32_t y1 = (s & S3E128_M4_EXP32[m1 & 15u]) | (s2 & S3E128_M4_EXP32[m1 >> 4]);
    y0 |= y0 >> 16; y0 |= y0 >> 8;
    y1 |= y1 >> 16; y1 |= y1 >> 8;
    return (y0 & 0xFFu) | ((y1 & 0xFFu) << 8);
}

S3E128_HD int s3_exact_128_u64x2_core_seed72(
    uint32_t dE11, uint32_t K_A7,
    uint32_t E13L, uint32_t E13R,
    uint32_t E12L, uint32_t E12R,
    uint32_t A9L,  uint32_t A9R,
    uint32_t A8L,  uint32_t A8R,
    uint32_t RHS_D10, uint32_t K_dE10, uint32_t RHS_r13,
    int req_odd, int *out_abort_bit
) {
    if (req_odd && !(dE11 & 1u)) {
        if (out_abort_bit) *out_abort_bit = -1;
        return 0;
    }
    uint32_t mj_la = A9L & A8L, mj_lo = A9L | A8L;
    uint32_t mj_ra = A9R & A8R, mj_ro = A9R | A8R;
    uint64_t f0 = S3E128_INIT0, f1 = S3E128_INIT1;
    int b;
    for (b = 0; b < 32; b++) {
        uint32_t de11b = (dE11 >> b) & 1u, ka7b = (K_A7 >> b) & 1u;
        uint32_t e13l = (E13L >> b) & 1u, e13r = (E13R >> b) & 1u;
        uint32_t e12l = (E12L >> b) & 1u, e12r = (E12R >> b) & 1u;
        uint32_t mla = (mj_la >> b) & 1u, mlo = (mj_lo >> b) & 1u;
        uint32_t mra = (mj_ra >> b) & 1u, mro = (mj_ro >> b) & 1u;
        uint32_t rhs_d10 = (RHS_D10 >> b) & 1u;
        uint32_t kde10 = (K_dE10 >> b) & 1u, r13b = (RHS_r13 >> b) & 1u;
        uint64_t n0 = 0ULL, n1 = 0ULL;
        uint32_t c_e11;
        for (c_e11 = 0u; c_e11 < 2u; c_e11++) {
            uint64_t fw = c_e11 ? f1 : f0;
            if (!fw) continue;
            uint32_t c_a7;
            for (c_a7 = 0u; c_a7 < 2u; c_a7++) {
                uint32_t sl = (uint32_t)(fw >> (c_a7 << 5));
                if (!sl) continue;
                uint32_t e11l;
                for (e11l = 0u; e11l < 2u; e11l++) {
                    uint32_t se = e11l + de11b + c_e11;
                    uint32_t e11r = se & 1u, nc_e11 = se >> 1;
                    uint32_t sa7 = e11l + ka7b + c_a7;
                    uint32_t a7b = sa7 & 1u, nc_a7 = sa7 >> 1;
                    uint32_t ch14r = e13r ? e12r : e11r;
                    uint32_t ch14l = e13l ? e12l : e11l;
                    uint32_t mjr = mra | (mro & a7b);
                    uint32_t mjl = mla | (mlo & a7b);
                    uint32_t sd_u = (4u + ch14r + mjl) - (ch14l + mjr + rhs_d10);
                    uint32_t in_sh0 = (sd_u & 1u) << 3;
                    uint32_t out_cd0 = (sd_u - 1u) >> 1;
                    uint32_t x = (sl >> in_sh0) & 0x00FF00FFu;
                    if (x) {
                        uint32_t pair;
                        if (b < 31) {
                            uint32_t k0_u = (kde10 + 1u + mjl) - mjr;
                            uint32_t cl = e12l ? (1u + e11l) : 0u;
                            uint32_t cr = e12r ? (1u + e11r) : 0u;
                            pair = s3e128_r8_pair_seed72(x, k0_u, cl, cr, r13b);
                        } else {
                            pair = ((x & 0x000000FFu) ? 0x0008u : 0u)
                                 | ((x & 0x00FF0000u) ? 0x0800u : 0u);
                        }
                        uint64_t shifted = (uint64_t)pair << ((nc_a7 << 5) | (out_cd0 << 3));
                        if (nc_e11) n1 |= shifted; else n0 |= shifted;
                    }
                }
            }
        }
        f0 = n0; f1 = n1;
        if (!(f0 | f1)) {
            if (out_abort_bit) *out_abort_bit = b;
            return 0;
        }
    }
    if (out_abort_bit) *out_abort_bit = 32;
    return 1;
}

S3E128_HD int s3_exact_128_u64x2_core_seed136(
    uint32_t dE11, uint32_t K_A7,
    uint32_t E13L, uint32_t E13R,
    uint32_t E12L, uint32_t E12R,
    uint32_t A9L,  uint32_t A9R,
    uint32_t A8L,  uint32_t A8R,
    uint32_t RHS_D10, uint32_t K_dE10, uint32_t RHS_r13,
    int req_odd, int *out_abort_bit
) {
    if (req_odd && !(dE11 & 1u)) {
        if (out_abort_bit) *out_abort_bit = -1;
        return 0;
    }
    uint32_t mj_la = A9L & A8L, mj_lo = A9L | A8L;
    uint32_t mj_ra = A9R & A8R, mj_ro = A9R | A8R;
    uint64_t f0 = S3E128_INIT0, f1 = S3E128_INIT1;
    int b;
    for (b = 0; b < 32; b++) {
        uint32_t de11b = (dE11 >> b) & 1u, ka7b = (K_A7 >> b) & 1u;
        uint32_t e13l = (E13L >> b) & 1u, e13r = (E13R >> b) & 1u;
        uint32_t e12l = (E12L >> b) & 1u, e12r = (E12R >> b) & 1u;
        uint32_t mla = (mj_la >> b) & 1u, mlo = (mj_lo >> b) & 1u;
        uint32_t mra = (mj_ra >> b) & 1u, mro = (mj_ro >> b) & 1u;
        uint32_t rhs_d10 = (RHS_D10 >> b) & 1u;
        uint32_t kde10 = (K_dE10 >> b) & 1u, r13b = (RHS_r13 >> b) & 1u;
        uint64_t n0 = 0ULL, n1 = 0ULL;
        uint32_t c_e11;
        for (c_e11 = 0u; c_e11 < 2u; c_e11++) {
            uint64_t fw = c_e11 ? f1 : f0;
            if (!fw) continue;
            uint32_t c_a7;
            for (c_a7 = 0u; c_a7 < 2u; c_a7++) {
                uint32_t sl = (uint32_t)(fw >> (c_a7 << 5));
                if (!sl) continue;
                uint32_t e11l;
                for (e11l = 0u; e11l < 2u; e11l++) {
                    uint32_t se = e11l + de11b + c_e11;
                    uint32_t e11r = se & 1u, nc_e11 = se >> 1;
                    uint32_t sa7 = e11l + ka7b + c_a7;
                    uint32_t a7b = sa7 & 1u, nc_a7 = sa7 >> 1;
                    uint32_t ch14r = e13r ? e12r : e11r;
                    uint32_t ch14l = e13l ? e12l : e11l;
                    uint32_t mjr = mra | (mro & a7b);
                    uint32_t mjl = mla | (mlo & a7b);
                    uint32_t sd_u = (4u + ch14r + mjl) - (ch14l + mjr + rhs_d10);
                    uint32_t in_sh0 = (sd_u & 1u) << 3;
                    uint32_t out_cd0 = (sd_u - 1u) >> 1;
                    uint32_t x = (sl >> in_sh0) & 0x00FF00FFu;
                    if (x) {
                        uint32_t pair;
                        if (b < 31) {
                            uint32_t k0_u = (kde10 + 1u + mjl) - mjr;
                            uint32_t cl = e12l ? (1u + e11l) : 0u;
                            uint32_t cr = e12r ? (1u + e11r) : 0u;
                            pair = s3e128_r8_pair_seed136(x, k0_u, cl, cr, r13b);
                        } else {
                            pair = ((x & 0x000000FFu) ? 0x0008u : 0u)
                                 | ((x & 0x00FF0000u) ? 0x0800u : 0u);
                        }
                        uint64_t shifted = (uint64_t)pair << ((nc_a7 << 5) | (out_cd0 << 3));
                        if (nc_e11) n1 |= shifted; else n0 |= shifted;
                    }
                }
            }
        }
        f0 = n0; f1 = n1;
        if (!(f0 | f1)) {
            if (out_abort_bit) *out_abort_bit = b;
            return 0;
        }
    }
    if (out_abort_bit) *out_abort_bit = 32;
    return 1;
}

/* Drop-in SEED136 wrapper matching s3_fast_sat_u32_dev signature. */
S3E128_HD int s3_exact_128_u64x2_seed136(
    uint32_t A10L, uint32_t A10R, uint32_t A9L, uint32_t A9R, uint32_t A8L,
    uint32_t E13L, uint32_t E13R, uint32_t E12L, uint32_t E12R, uint32_t A11L,
    uint32_t dE14, uint32_t dA10, uint32_t dS0_A10, int req_odd, int *is_odd_out
) {
    uint32_t A8R = A8L ^ S3E128_H32;
    uint32_t dE11 = 0u - (dS0_A10 + (s3e128_maj32(A10R, A9R, A8R) - s3e128_maj32(A10L, A9L, A8L)));
    int is_odd = (int)(dE11 & 1u);
    if (is_odd_out) *is_odd_out = is_odd;
    if (req_odd && !is_odd) return 0;

    uint32_t K_A7 = s3e128_S0(A10L) + s3e128_maj32(A10L, A9L, A8L) - A11L;
    uint32_t dS0_A9 = s3e128_S0(A9R) - s3e128_S0(A9L);
    uint32_t RHS_D10 = dE14 - (dA10 << 1) - (s3e128_S1(E13R) - s3e128_S1(E13L)) + dS0_A9;
    uint32_t K_dE10 = dA10 - dS0_A9;
    uint32_t diff_a9_s0 = (A9R - A9L) - (s3e128_S0(A8R) - s3e128_S0(A8L));
    uint32_t base9_full = (E13R - E13L) - (A9R - A9L) - (s3e128_S1(E12R) - s3e128_S1(E12L));
    uint32_t RHS_r13 = base9_full - (diff_a9_s0 & 0x7fffffffu);

    return s3_exact_128_u64x2_core_seed136(
        dE11, K_A7, E13L, E13R, E12L, E12R, A9L, A9R, A8L, A8R,
        RHS_D10, K_dE10, RHS_r13, 0, (int *)0
    );
}
#endif /* S3E128_ENABLE_SEED72 */

/* Exact drop-in replacement for h38_x2k_fused_v6.cu's s3_fast_sat_u32_dev! (0 B tables!)
 * Signature matches s3_fast_sat_u32_dev identically (except C99 pointer *is_odd_out). */
S3E128_HD int s3_exact_128_u64x2(
    uint32_t A10L, uint32_t A10R, uint32_t A9L, uint32_t A9R, uint32_t A8L,
    uint32_t E13L, uint32_t E13R, uint32_t E12L, uint32_t E12R, uint32_t A11L,
    uint32_t dE14, uint32_t dA10, uint32_t dS0_A10, int req_odd, int *is_odd_out
) {
    uint32_t A8R = A8L ^ S3E128_H32;
    uint32_t dE11 = 0u - (dS0_A10 + (s3e128_maj32(A10R, A9R, A8R) - s3e128_maj32(A10L, A9L, A8L)));
    int is_odd = (int)(dE11 & 1u);
    if (is_odd_out) *is_odd_out = is_odd;
    if (req_odd && !is_odd) return 0;

    uint32_t K_A7 = s3e128_S0(A10L) + s3e128_maj32(A10L, A9L, A8L) - A11L;
    uint32_t dS0_A9 = s3e128_S0(A9R) - s3e128_S0(A9L);
    uint32_t RHS_D10 = dE14 - (dA10 << 1) - (s3e128_S1(E13R) - s3e128_S1(E13L)) + dS0_A9;
    uint32_t K_dE10 = dA10 - dS0_A9;
    uint32_t diff_a9_s0 = (A9R - A9L) - (s3e128_S0(A8R) - s3e128_S0(A8L));
    uint32_t base9_full = (E13R - E13L) - (A9R - A9L) - (s3e128_S1(E12R) - s3e128_S1(E12L));
    uint32_t RHS_r13 = base9_full - (diff_a9_s0 & 0x7fffffffu);

    return s3_exact_128_u64x2_core(
        dE11, K_A7, E13L, E13R, E12L, E12R, A9L, A9R, A8L, A8R,
        RHS_D10, K_dE10, RHS_r13, 0, (int *)0
    );
}

#endif /* S3_EXACT_128_U64X2_H */
