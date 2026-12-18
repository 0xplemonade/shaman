// gpu_pure12k_vram_dpll_s21.cu — Massive-Parallel VRAM-Stack Randomized Backtracking 4BP DPLL Solver
// Upgraded with opt-in exact Steps 19..21 Back-Boundary Propagator (--s21 / --s21-posz / --s21-k30 / --s21-k30-noc)
// and exact per-word GF(2) RREF WEQ propagation (--gf2-weq, auto-enabled with --s21*).
//
// Default behavior (without --s21* / --gf2-weq) is 100% identical to gpu_pure12k_vram_dpll.cu.
//
// Compile:
//   nvcc -O3 -arch=sm_61 -I. gpu_pure12k_vram_dpll_s21.cu -o gpu_pure12k_vram_dpll_s21
//   nvcc -O3 -arch=sm_75 -I. gpu_pure12k_vram_dpll_s21.cu -o gpu_pure12k_vram_dpll_s21_sm75

#include "sha256_4bp.cuh"
#ifndef S21_CPU_UNIT_TEST
#include <cuda_runtime.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>

using namespace sha256_4bp;

#ifdef __CUDACC__
#define HD_NOINLINE __host__ __device__ __noinline__
#else
#define HD_NOINLINE inline
#endif

#ifndef S21_CPU_UNIT_TEST
#define CUDA_CHECK(call) do {                                                        \
    cudaError_t err__ = (call);                                                      \
    if (err__ != cudaSuccess) {                                                      \
        std::fprintf(stderr, "CUDA error at %s:%d: %s\n",                            \
                     __FILE__, __LINE__, cudaGetErrorString(err__));                 \
        std::exit(1);                                                                \
    }                                                                                \
} while (0)
#endif

struct Core11C {
    Word4BP A[15]; // A[4..18]
    Word4BP E[15]; // E[4..18]
    Word4BP W[11]; // W[8..18]
};

enum S21Mode : int {
    S21_OFF       = 0, // Default: 100% identical to gpu_pure12k_vram_dpll.cu
    S21_B31_NEGZ  = 1, // --s21       : b=31 negZ (dE20=+0x06020000, E19@{6,20}, S0d18@{9,18,29}, A17[31]==A16[31])
    S21_B31_POSZ  = 2, // --s21-posz  : b=31 posZ (dE20=-0x06020000, E19@{6,20}, S0d18@{9,18,29}, A17[31]==A16[31])
    S21_B30_NEGZ  = 3, // --s21-k30   : b=30 negZ (dE20=+0x03010000, E19@{5,19}, S0d18@{8,17,28}+{9,18,29}?, A17[30]==A16[30])
    S21_B30_NOC   = 4, // --s21-k30-noc: b=30 negZ strict no-carry A18 (S0d18@{8,17,28} only, A17[30]==A16[30])
    S21_B31_NEG6  = 5, // --s21-neg6  : b=31 negZ dE18=-2^6 (E18_sel[6]=u, dS1(E18_sel) in Step 19b/19c)
    S21_B29_POSZ  = 6, // --s21-b29   : b=29 posZ (dE20=+0x01808000, E19@{4,18}, S0d18@{7,16,27}, A17[29]==A16[29])
    S21_B31_HFLIP = 7  // --s21-hflip : b=31 H-Flip (A16 dual-ZC dA16(L-R)=0x86020000, skip A17[31]==A16[31], Row-20 RHS=0x80000000)
};

static constexpr int MAX_WEQS      = 96;
static constexpr int MAX_MDIFS     = 32;
static constexpr int MAX_WEQ_PER_W = 24;
static constexpr int MAX_HW_CONSTR = 32;

#ifndef S21_CPU_UNIT_TEST
__device__ __constant__ int      D_NUM_WEQS = 0;
__device__ __constant__ uint8_t  D_WEQ_WIDX[MAX_WEQS];
__device__ __constant__ uint8_t  D_WEQ_RHS[MAX_WEQS];
__device__ __constant__ uint32_t D_WEQ_MASK[MAX_WEQS];
__device__ __constant__ int      D_NUM_MDIFS = 0;
__device__ __constant__ uint8_t  D_MDIF_REG[MAX_MDIFS];
__device__ __constant__ uint8_t  D_MDIF_IDX[MAX_MDIFS];
__device__ __constant__ uint32_t D_MDIF_VAL[MAX_MDIFS];
__device__ __constant__ uint8_t  D_HAS_MDIF[3][15];
__device__ __constant__ uint32_t D_VAL_MDIF[3][15];

// Per-word host-RREF grouped WEQ tables for exact GF(2) RREF propagation
__device__ __constant__ uint8_t  D_WGRP_CNT[11];
__device__ __constant__ uint32_t D_WGRP_MASK[11][MAX_WEQ_PER_W];
__device__ __constant__ uint32_t D_WGRP_RHS[11];
__device__ __constant__ int      D_WGRP_OVERFLOW = 0;

// MAXHW / MINHW per-word active-bit bounds
__device__ __constant__ int      D_NUM_MAXHW = 0;
__device__ __constant__ uint8_t  D_MAXHW_REG[MAX_HW_CONSTR];
__device__ __constant__ uint8_t  D_MAXHW_IDX[MAX_HW_CONSTR];
__device__ __constant__ uint8_t  D_MAXHW_CAP[MAX_HW_CONSTR];
__device__ __constant__ int      D_NUM_MINHW = 0;
__device__ __constant__ uint8_t  D_MINHW_REG[MAX_HW_CONSTR];
__device__ __constant__ uint8_t  D_MINHW_IDX[MAX_HW_CONSTR];
__device__ __constant__ uint8_t  D_MINHW_FLR[MAX_HW_CONSTR];
#endif

static int      H_NUM_WEQS = 0;
static uint8_t  H_WEQ_WIDX[MAX_WEQS], H_WEQ_RHS[MAX_WEQS];
static uint32_t H_WEQ_MASK[MAX_WEQS];
static int      H_NUM_MDIFS = 0;
static uint8_t  H_MDIF_REG[MAX_MDIFS], H_MDIF_IDX[MAX_MDIFS];
static uint32_t H_MDIF_VAL[MAX_MDIFS];
static uint8_t  H_HAS_MDIF[3][15];
static uint32_t H_VAL_MDIF[3][15];

static uint8_t  H_WGRP_CNT[11];
static uint32_t H_WGRP_MASK[11][MAX_WEQ_PER_W];
static uint32_t H_WGRP_RHS[11];
static int      H_WGRP_OVERFLOW = 0;

static int      H_NUM_MAXHW = 0;
static uint8_t  H_MAXHW_REG[MAX_HW_CONSTR], H_MAXHW_IDX[MAX_HW_CONSTR], H_MAXHW_CAP[MAX_HW_CONSTR];
static int      H_NUM_MINHW = 0;
static uint8_t  H_MINHW_REG[MAX_HW_CONSTR], H_MINHW_IDX[MAX_HW_CONSTR], H_MINHW_FLR[MAX_HW_CONSTR];

static void reset_host_constraints() {
    H_NUM_WEQS = 0;
    H_NUM_MDIFS = 0;
    H_WGRP_OVERFLOW = 0;
    H_NUM_MAXHW = 0;
    H_NUM_MINHW = 0;
    std::memset(H_HAS_MDIF, 0, sizeof(H_HAS_MDIF));
    std::memset(H_VAL_MDIF, 0, sizeof(H_VAL_MDIF));
    std::memset(H_WGRP_CNT, 0, sizeof(H_WGRP_CNT));
    std::memset(H_WGRP_MASK, 0, sizeof(H_WGRP_MASK));
    std::memset(H_WGRP_RHS, 0, sizeof(H_WGRP_RHS));
}

// Host-side GF(2) RREF pre-reduction per W[8..18] word.
// Returns true if the WEQ system is statically inconsistent (0 == 1).
static bool build_host_wgrp_tables() {
    std::memset(H_WGRP_CNT, 0, sizeof(H_WGRP_CNT));
    std::memset(H_WGRP_MASK, 0, sizeof(H_WGRP_MASK));
    std::memset(H_WGRP_RHS, 0, sizeof(H_WGRP_RHS));
    H_WGRP_OVERFLOW = 0;

    for (int widx = 0; widx < 11; ++widx) {
        std::vector<uint64_t> rows;
        for (int k = 0; k < H_NUM_WEQS; ++k) {
            if (H_WEQ_WIDX[k] == widx) {
                rows.push_back((uint64_t)H_WEQ_MASK[k] | ((uint64_t)(H_WEQ_RHS[k] & 1u) << 32));
            }
        }
        if (rows.empty()) continue;

        int npiv = 0;
        for (int col = 0; col < 32 && npiv < (int)rows.size(); ++col) {
            int sel = -1;
            for (int r = npiv; r < (int)rows.size(); ++r) {
                if ((rows[r] >> col) & 1ULL) { sel = r; break; }
            }
            if (sel < 0) continue;
            std::swap(rows[npiv], rows[sel]);
            for (int r = 0; r < (int)rows.size(); ++r) {
                if (r != npiv && ((rows[r] >> col) & 1ULL)) rows[r] ^= rows[npiv];
            }
            ++npiv;
        }
        for (int r = npiv; r < (int)rows.size(); ++r) {
            if ((rows[r] & 0xFFFFFFFFULL) == 0ULL && ((rows[r] >> 32) & 1ULL)) {
                return true; // static 0 == 1 contradiction in WEQs!
            }
        }
        int keep = npiv;
        if (keep > MAX_WEQ_PER_W) {
            keep = MAX_WEQ_PER_W;
            H_WGRP_OVERFLOW = 1;
        }
        H_WGRP_CNT[widx] = (uint8_t)keep;
        uint32_t rh = 0u;
        for (int i = 0; i < keep; ++i) {
            H_WGRP_MASK[widx][i] = (uint32_t)(rows[i] & 0xFFFFFFFFULL);
            if ((rows[i] >> 32) & 1ULL) rh |= (1u << i);
        }
        H_WGRP_RHS[widx] = rh;
    }
    return false;
}

HD bool get_mdif(int reg, int idx, uint32_t &out_val) {
#ifdef __CUDA_ARCH__
    if (D_HAS_MDIF[reg][idx]) { out_val = D_VAL_MDIF[reg][idx]; return true; }
#else
    if (H_HAS_MDIF[reg][idx]) { out_val = H_VAL_MDIF[reg][idx]; return true; }
#endif
    return false;
}

struct WProjTables {
    uint32_t *w16_lo2hi, *w16_hi2lo, *w12_lo2hi, *w12_hi2lo;
    int has_w16, has_w12;
};

HD bool apply_half_proj(Word4BP &w, const uint32_t *lo2hi, const uint32_t *hi2lo, uint32_t &chg) {
    uint32_t can0 = w.m00 | w.m01, can1 = w.m10 | w.m11, unk = can0 & can1;
    if ((unk & 0xFFFFu) == 0u) {
        uint32_t pk = lo2hi[can1 & 0xFFFFu];
        uint32_t hi_or = (pk >> 16) & 0xFFFFu, hi_and = pk & 0xFFFFu;
        if (hi_or == 0u && hi_and == 0xFFFFu) return true;
        uint32_t must0 = (~hi_or & 0xFFFFu) << 16, must1 = (hi_and & 0xFFFFu) << 16;
        uint32_t prev = w.m00 ^ w.m01 ^ w.m10 ^ w.m11;
        w.m10 &= ~must0; w.m11 &= ~must0; w.m00 &= ~must1; w.m01 &= ~must1;
        if ((w.m00 | w.m01 | w.m10 | w.m11) != 0xFFFFFFFFu) return true;
        chg |= prev ^ (w.m00 ^ w.m01 ^ w.m10 ^ w.m11);
    }
    can0 = w.m00 | w.m01; can1 = w.m10 | w.m11; unk = can0 & can1;
    if ((unk >> 16) == 0u) {
        uint32_t pk = hi2lo[(can1 >> 16) & 0xFFFFu];
        uint32_t lo_or = (pk >> 16) & 0xFFFFu, lo_and = pk & 0xFFFFu;
        if (lo_or == 0u && lo_and == 0xFFFFu) return true;
        uint32_t must0 = (~lo_or & 0xFFFFu), must1 = (lo_and & 0xFFFFu);
        uint32_t prev = w.m00 ^ w.m01 ^ w.m10 ^ w.m11;
        w.m10 &= ~must0; w.m11 &= ~must0; w.m00 &= ~must1; w.m01 &= ~must1;
        if ((w.m00 | w.m01 | w.m10 | w.m11) != 0xFFFFFFFFu) return true;
        chg |= prev ^ (w.m00 ^ w.m01 ^ w.m10 ^ w.m11);
    }
    return false;
}

// Exact GF(2) Gauss-Jordan RREF propagator on a single 32-bit W[widx] word (up to 24 rows).
// Strictly dominates both per-row (nu <= 1) parity checks and 16-bit half-projection tables!
HD_NOINLINE bool prop_weq_gf2_word(Word4BP &w, int widx, uint32_t &chg) {
#ifdef __CUDA_ARCH__
    int m = (int)D_WGRP_CNT[widx];
    uint32_t rhs_bits = D_WGRP_RHS[widx];
#else
    int m = (int)H_WGRP_CNT[widx];
    uint32_t rhs_bits = H_WGRP_RHS[widx];
#endif
    if (m <= 0) return false;

    uint32_t can0 = w.m00 | w.m01;
    uint32_t can1 = w.m10 | w.m11;
    if ((can0 | can1) != 0xFFFFFFFFu) return true;
    uint32_t unk_all = can0 & can1;
    uint32_t val1_all = can1 & (~can0);

    uint32_t rm[MAX_WEQ_PER_W];
    uint32_t rh = 0u;
    for (int i = 0; i < m; ++i) {
#ifdef __CUDA_ARCH__
        uint32_t em = D_WGRP_MASK[widx][i];
#else
        uint32_t em = H_WGRP_MASK[widx][i];
#endif
        rm[i] = em & unk_all;
        uint32_t r = ((rhs_bits >> i) & 1u) ^ ((uint32_t)popc32(em & val1_all) & 1u);
        rh |= (r << i);
    }

    // In-place full Gauss-Jordan RREF (lowest-set-bit pivot, zero row swaps)
    for (int i = 0; i < m; ++i) {
        uint32_t ri = rm[i];
        if (ri == 0u) {
            if ((rh >> i) & 1u) return true; // exact GF(2) contradiction: 0 == 1!
            continue;
        }
        uint32_t pbit = ri & (0u - ri);
        uint32_t rhs_i = (rh >> i) & 1u;
        for (int j = 0; j < m; ++j) {
            if (j != i && (rm[j] & pbit)) {
                rm[j] ^= ri;
                rh ^= (rhs_i << j);
            }
        }
    }

    // Extract contradictions & ALL unit-implied W_L bits simultaneously
    uint32_t must0 = 0u, must1 = 0u;
    for (int i = 0; i < m; ++i) {
        uint32_t ri = rm[i];
        if (ri == 0u) {
            if ((rh >> i) & 1u) return true;
        } else if ((ri & (ri - 1u)) == 0u) {
            if ((rh >> i) & 1u) must1 |= ri;
            else                must0 |= ri;
        }
    }
    if (must0 & must1) return true;
    uint32_t forced = must0 | must1;
    if (forced) {
        w.m10 &= ~must0; w.m11 &= ~must0;
        w.m00 &= ~must1; w.m01 &= ~must1;
        if ((w.m00 | w.m01 | w.m10 | w.m11) != 0xFFFFFFFFu) return true;
        chg |= forced;
    }
    return false;
}

HD bool prop_w_and_mdif(Core11C &st, const WProjTables &wt, uint32_t &chg, int gf2_weq = 0) {
#ifdef __CUDA_ARCH__
    int n_eq = D_NUM_WEQS, n_md = D_NUM_MDIFS, ovf = D_WGRP_OVERFLOW;
#else
    int n_eq = H_NUM_WEQS, n_md = H_NUM_MDIFS, ovf = H_WGRP_OVERFLOW;
#endif
    if (gf2_weq) {
        for (int widx = 0; widx < 11; ++widx) {
#ifdef __CUDA_ARCH__
            if (D_WGRP_CNT[widx] > 0)
#else
            if (H_WGRP_CNT[widx] > 0)
#endif
            {
                if (prop_weq_gf2_word(st.W[widx], widx, chg)) return true;
            }
        }
    }
    if (!gf2_weq || ovf) {
        for (int k = 0; k < n_eq; ++k) {
#ifdef __CUDA_ARCH__
            uint8_t widx = D_WEQ_WIDX[k], rhs = D_WEQ_RHS[k]; uint32_t m = D_WEQ_MASK[k];
#else
            uint8_t widx = H_WEQ_WIDX[k], rhs = H_WEQ_RHS[k]; uint32_t m = H_WEQ_MASK[k];
#endif
            Word4BP &w = st.W[widx];
            uint32_t can0 = w.m00 | w.m01, can1 = w.m10 | w.m11, unk = m & can0 & can1;
            int nu = popc32(unk);
            if (nu == 0) {
                if ((popc32(m & can1) & 1) != (int)rhs) return true;
            } else if (nu == 1) {
                int par = popc32((m ^ unk) & can1) & 1;
                if (par ^ (int)rhs) { w.m00 &= ~unk; w.m01 &= ~unk; }
                else                { w.m10 &= ~unk; w.m11 &= ~unk; }
                if (((w.m00 | w.m01 | w.m10 | w.m11) & unk) == 0u) return true;
                chg |= unk;
            }
        }
        if (wt.has_w16 && apply_half_proj(st.W[8], wt.w16_lo2hi, wt.w16_hi2lo, chg)) return true;
        if (wt.has_w12 && apply_half_proj(st.W[4], wt.w12_lo2hi, wt.w12_hi2lo, chg)) return true;
    }
    for (int k = 0; k < n_md; ++k) {
#ifdef __CUDA_ARCH__
        uint8_t reg = D_MDIF_REG[k], idx = D_MDIF_IDX[k]; uint32_t dv = D_MDIF_VAL[k];
#else
        uint8_t reg = H_MDIF_REG[k], idx = H_MDIF_IDX[k]; uint32_t dv = H_MDIF_VAL[k];
#endif
        Word4BP &w = (reg == 0) ? st.A[idx] : ((reg == 1) ? st.E[idx] : st.W[idx]);
        if (prop_mod_diff(w, dv, chg)) return true;
    }
#ifdef __CUDA_ARCH__
    int n_maxhw = D_NUM_MAXHW, n_minhw = D_NUM_MINHW;
#else
    int n_maxhw = H_NUM_MAXHW, n_minhw = H_NUM_MINHW;
#endif
    for (int k = 0; k < n_maxhw; ++k) {
#ifdef __CUDA_ARCH__
        uint8_t reg = D_MAXHW_REG[k], idx = D_MAXHW_IDX[k]; int cap = (int)D_MAXHW_CAP[k];
#else
        uint8_t reg = H_MAXHW_REG[k], idx = H_MAXHW_IDX[k]; int cap = (int)H_MAXHW_CAP[k];
#endif
        Word4BP &w = (reg == 0) ? st.A[idx] : ((reg == 1) ? st.E[idx] : st.W[idx]);
        uint32_t eq_can = w.m00 | w.m11;
        int def_act = popc32(~eq_can);
        if (def_act > cap) return true;
        if (def_act == cap) {
            uint32_t clr = eq_can & (w.m01 | w.m10);
            if (clr) {
                w.m01 &= ~eq_can; w.m10 &= ~eq_can;
                if ((w.m00 | w.m01 | w.m10 | w.m11) != 0xFFFFFFFFu) return true;
                chg |= clr;
            }
        }
    }
    for (int k = 0; k < n_minhw; ++k) {
#ifdef __CUDA_ARCH__
        uint8_t reg = D_MINHW_REG[k], idx = D_MINHW_IDX[k]; int flr = (int)D_MINHW_FLR[k];
#else
        uint8_t reg = H_MINHW_REG[k], idx = H_MINHW_IDX[k]; int flr = (int)H_MINHW_FLR[k];
#endif
        Word4BP &w = (reg == 0) ? st.A[idx] : ((reg == 1) ? st.E[idx] : st.W[idx]);
        uint32_t df_can = w.m01 | w.m10;
        int can_act = popc32(df_can);
        if (can_act < flr) return true;
        if (can_act == flr) {
            uint32_t clr = df_can & (w.m00 | w.m11);
            if (clr) {
                w.m00 &= ~df_can; w.m11 &= ~df_can;
                if ((w.m00 | w.m01 | w.m10 | w.m11) != 0xFFFFFFFFu) return true;
                chg |= clr;
            }
        }
    }
    return false;
}

// Exact uint64_t-bitmask signed-carry DP for sum_{i=0}^{k-1} s_i * (L_i - R_i) + const_delta == 0 (mod 2^32)!
// Zero-spill template<int K>: nvcc fully unrolls K terms into registers + SWAR Morton carry pack/spread!
template<int K>
HD bool prop_delta_carry_dp_k(Word4BP **terms, const int *signs, uint32_t &chg, uint32_t const_delta = 0u) {
    static constexpr int OFF = 24;
    uint64_t cin[33];
    cin[0] = 1ULL << OFF;

    uint32_t eq_m[K], u_m[K], n_m[K];
#ifdef __CUDACC__
    #pragma unroll
#endif
    for (int i = 0; i < K; ++i) {
        eq_m[i] = terms[i]->m00 | terms[i]->m11;
        u_m[i]  = terms[i]->m10;
        n_m[i]  = terms[i]->m01;
    }

    for (int b = 0; b < 32; ++b) {
        uint64_t reach = ((const_delta >> b) & 1u) ? (cin[b] << 1) : cin[b];
#ifdef __CUDACC__
        #pragma unroll
#endif
        for (int i = 0; i < K; ++i) {
            uint64_t nxt = 0ULL;
            int s = signs[i];
            if ((eq_m[i] >> b) & 1u) nxt |= reach;
            if ((u_m[i]  >> b) & 1u) nxt |= (s > 0) ? (reach << s) : (reach >> (-s));
            if ((n_m[i]  >> b) & 1u) nxt |= (s > 0) ? (reach >> s) : (reach << (-s));
            reach = nxt;
            if (!reach) return true;
        }
        uint64_t x = reach & 0x0000555555555554ULL;
        x = (x | (x >> 1))  & 0x3333333333333333ULL;
        x = (x | (x >> 2))  & 0x0F0F0F0F0F0F0F0FULL;
        x = (x | (x >> 4))  & 0x00FF00FF00FF00FFULL;
        x = (x | (x >> 8))  & 0x0000FFFF0000FFFFULL;
        x = (x | (x >> 16)) & 0x00000000FFFFFFFFULL;
        uint64_t co = x << 12;
        if (!co) return true;
        cin[b + 1] = co;
    }

    uint64_t cout = cin[32];
    uint32_t keep_eq[K], keep_u[K], keep_n[K];
#ifdef __CUDACC__
    #pragma unroll
#endif
    for (int i = 0; i < K; ++i) { keep_eq[i] = 0u; keep_u[i] = 0u; keep_n[i] = 0u; }

    for (int b = 31; b >= 0; --b) {
        uint64_t y = (cout >> 12) & 0x00FFFFFFULL;
        y = (y | (y << 16)) & 0x0000FFFF0000FFFFULL;
        y = (y | (y << 8))  & 0x00FF00FF00FF00FFULL;
        y = (y | (y << 4))  & 0x0F0F0F0F0F0F0F0FULL;
        y = (y | (y << 2))  & 0x3333333333333333ULL;
        uint64_t tgt = (y | (y << 1)) & 0x0000555555555554ULL;
        uint64_t pref[K + 1], suf[K + 1];
        uint32_t cb = (const_delta >> b) & 1u;
        pref[0] = cb ? (cin[b] << 1) : cin[b];
#ifdef __CUDACC__
        #pragma unroll
#endif
        for (int i = 0; i < K; ++i) {
            uint64_t r = pref[i], nxt = 0ULL;
            int s = signs[i];
            if ((eq_m[i] >> b) & 1u) nxt |= r;
            if ((u_m[i]  >> b) & 1u) nxt |= (s > 0) ? (r << s) : (r >> (-s));
            if ((n_m[i]  >> b) & 1u) nxt |= (s > 0) ? (r >> s) : (r << (-s));
            pref[i + 1] = nxt;
        }
        suf[K] = tgt;
#ifdef __CUDACC__
        #pragma unroll
#endif
        for (int i = K - 1; i >= 0; --i) {
            uint64_t r = suf[i + 1], prv = 0ULL;
            int s = signs[i];
            if ((eq_m[i] >> b) & 1u) prv |= r;
            if ((u_m[i]  >> b) & 1u) prv |= (s > 0) ? (r >> s) : (r << (-s));
            if ((n_m[i]  >> b) & 1u) prv |= (s > 0) ? (r << s) : (r >> (-s));
            suf[i] = prv;
        }
#ifdef __CUDACC__
        #pragma unroll
#endif
        for (int i = 0; i < K; ++i) {
            uint64_t p = pref[i], sf = suf[i + 1];
            int s = signs[i];
            if (((eq_m[i] >> b) & 1u) && (p & sf)) keep_eq[i] |= (1u << b);
            if ((u_m[i] >> b) & 1u) {
                uint64_t ps = (s > 0) ? (p << s) : (p >> (-s));
                if (ps & sf) keep_u[i] |= (1u << b);
            }
            if ((n_m[i] >> b) & 1u) {
                uint64_t ps = (s > 0) ? (p >> s) : (p << (-s));
                if (ps & sf) keep_n[i] |= (1u << b);
            }
        }
        cout = cin[b] & (cb ? (suf[0] >> 1) : suf[0]);
        if (!cout) return true;
    }

#ifdef __CUDACC__
    #pragma unroll
#endif
    for (int i = 0; i < K; ++i) {
        Word4BP mask = {keep_eq[i], keep_n[i], keep_u[i], keep_eq[i]};
        if (terms[i]->intersect(mask, chg)) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Opt-in Exact Steps 19..21 Back-Boundary Propagator (--s21 / --s21-posz / --s21-k30)
// ---------------------------------------------------------------------------

HD Word4BP make_4bp_masks(uint32_t u_m, uint32_t n_m, uint32_t x_m, uint32_t q_m = 0u) {
    uint32_t eq_m = ~(u_m | n_m | x_m | q_m);
    return {
        eq_m | q_m,
        n_m | x_m | q_m,
        u_m | x_m | q_m,
        eq_m | q_m
    };
}

HD Word4BP word_union4(const Word4BP &a, const Word4BP &b) {
    return {a.m00 | b.m00, a.m01 | b.m01, a.m10 | b.m10, a.m11 | b.m11};
}

// Enforce x_L[bit] == y_L[bit] (for Step-19 dMaj(A18, A17, A16)[maj_bit] == 0: AL[17][b] == AL[16][b]).
HD bool prop_eq_L_bit(Word4BP &x, Word4BP &y, int bit, uint32_t &chg) {
    uint32_t bm = 1u << bit;
    uint32_t xL0 = (x.m00 | x.m01) & bm, xL1 = (x.m10 | x.m11) & bm;
    uint32_t yL0 = (y.m00 | y.m01) & bm, yL1 = (y.m10 | y.m11) & bm;
    uint32_t both0 = xL0 & yL0;
    uint32_t both1 = xL1 & yL1;
    if ((both0 | both1) == 0u) return true;
    if (!both0) {
        uint32_t ox = x.m00 | x.m01, oy = y.m00 | y.m01;
        x.m00 &= ~bm; x.m01 &= ~bm;
        y.m00 &= ~bm; y.m01 &= ~bm;
        chg |= ((ox ^ (x.m00 | x.m01)) | (oy ^ (y.m00 | y.m01))) & bm;
    }
    if (!both1) {
        uint32_t ox = x.m10 | x.m11, oy = y.m10 | y.m11;
        x.m10 &= ~bm; x.m11 &= ~bm;
        y.m10 &= ~bm; y.m11 &= ~bm;
        chg |= ((ox ^ (x.m10 | x.m11)) | (oy ^ (y.m10 | y.m11))) & bm;
    }
    return x.has_conflict() || y.has_conflict();
}

// Exact single-branch Steps 19..21 4BP propagator (fixed E20 dual-zc branch + fixed or free E19_s).
// Equations (all in 4BP delta = L - R mod 2^32):
//   Step 19a: dA15 - dE19 - dS0(A18) == 0
//   Step 19b: dE15 + dCh(E18_sel, E17, E16) + dS0(A18) == 0
//   Step 19c: dA15 + dE15 + dCh(E18_sel, E17, E16) - dE19 == 0
//   Step 20 : dE16 + dS1(E19) + dCh(E19, E18_sel, E17) == rhs20 (0 for STD, 0x80000000 for H-Flip)
//   Step 21 : dE17 + dS1(E20) + dCh(E20, E19, E18_sel) == 0
HD_NOINLINE bool prop_s21_branch(
    Word4BP &a15, Word4BP &e15, Word4BP &e16, Word4BP &e17,
    Word4BP e18s, Word4BP e19s, Word4BP e20s, Word4BP s0d, bool has_s1_18,
    uint32_t rhs20,
    bool has_ma15, uint32_t ma15,
    bool has_me15, uint32_t me15,
    bool has_me16, uint32_t me16,
    bool has_me17, uint32_t me17
) {
    Word4BP s1_20 = Word4BP::any(), ch21 = Word4BP::any();
    Word4BP s1_19 = Word4BP::any(), ch20 = Word4BP::any();
    Word4BP s1_18 = has_s1_18 ? Word4BP::any() : Word4BP::equal();
    Word4BP ch19  = Word4BP::any();

    for (int it = 0; it < 4; ++it) {
        Word4BP oa15 = a15, oe15 = e15, oe16 = e16, oe17 = e17;
        Word4BP oe18 = e18s, oe19 = e19s, oe20 = e20s, os0 = s0d;
        uint32_t d = 0u;

        // Step 19a: dA15 - dE19 - dS0(A18) == 0
        if (has_ma15) {
            Word4BP *t2[2] = {&e19s, &s0d}; const int s2[2] = {-1, -1};
            if (prop_delta_carry_dp_k<2>(t2, s2, d, ma15)) return true;
        }
        {
            Word4BP *t3[3] = {&a15, &e19s, &s0d}; const int s3[3] = {+1, -1, -1};
            if (prop_delta_carry_dp_k<3>(t3, s3, d, 0u)) return true;
        }
        if (has_ma15 && prop_mod_diff(a15, ma15, d)) return true;

        // Step 21: dE17 + dS1(E20) + dCh(E20, E19, E18_sel) == 0
        if (prop_rot3_xor_in(e20s, s1_20, 6, 11, 25, d)) return true;
        if (prop_ch(e20s, e19s, e18s, ch21, d)) return true;
        if (has_me17) {
            Word4BP *t2[2] = {&s1_20, &ch21}; const int s2[2] = {+1, +1};
            if (prop_delta_carry_dp_k<2>(t2, s2, d, me17)) return true;
        }
        {
            Word4BP *t3[3] = {&e17, &s1_20, &ch21}; const int s3[3] = {+1, +1, +1};
            if (prop_delta_carry_dp_k<3>(t3, s3, d, 0u)) return true;
        }
        if (has_me17 && prop_mod_diff(e17, me17, d)) return true;
        if (prop_rot3_xor_in(e20s, s1_20, 6, 11, 25, d)) return true;
        if (prop_ch(e20s, e19s, e18s, ch21, d)) return true;

        // Step 20: dE16 + dS1(E19) + dCh(E19, E18_sel, E17) == rhs20 (since rhs20 in {0, 0x80000000}, -rhs20 == +rhs20 mod 2^32!)
        if (prop_rot3_xor_in(e19s, s1_19, 6, 11, 25, d)) return true;
        if (prop_ch(e19s, e18s, e17, ch20, d)) return true;
        if (has_me16) {
            Word4BP *t2[2] = {&s1_19, &ch20}; const int s2[2] = {+1, +1};
            if (prop_delta_carry_dp_k<2>(t2, s2, d, me16 + rhs20)) return true;
        }
        {
            Word4BP *t3[3] = {&e16, &s1_19, &ch20}; const int s3[3] = {+1, +1, +1};
            if (prop_delta_carry_dp_k<3>(t3, s3, d, rhs20)) return true;
        }
        if (has_me16 && prop_mod_diff(e16, me16, d)) return true;
        if (prop_rot3_xor_in(e19s, s1_19, 6, 11, 25, d)) return true;
        if (prop_ch(e19s, e18s, e17, ch20, d)) return true;

        // Step 19b & 19c: dE15 + dS1(E18_sel) + dCh19 + dS0 == 0 AND dA15 + dE15 + dS1(E18_sel) + dCh19 - dE19 == 0
        if (has_s1_18 && prop_rot3_xor_in(e18s, s1_18, 6, 11, 25, d)) return true;
        if (prop_ch(e18s, e17, e16, ch19, d)) return true;
        if (!has_s1_18) {
            if (has_me15) {
                Word4BP *t2[2] = {&ch19, &s0d}; const int s2[2] = {+1, +1};
                if (prop_delta_carry_dp_k<2>(t2, s2, d, me15)) return true;
            }
            {
                Word4BP *t3[3] = {&e15, &ch19, &s0d}; const int s3[3] = {+1, +1, +1};
                if (prop_delta_carry_dp_k<3>(t3, s3, d, 0u)) return true;
            }
            if (has_ma15) {
                Word4BP *t3[3] = {&e15, &ch19, &e19s}; const int s3[3] = {+1, +1, -1};
                if (prop_delta_carry_dp_k<3>(t3, s3, d, ma15)) return true;
            }
            {
                Word4BP *t4[4] = {&a15, &e15, &ch19, &e19s}; const int s4[4] = {+1, +1, +1, -1};
                if (prop_delta_carry_dp_k<4>(t4, s4, d, 0u)) return true;
            }
        } else {
            if (has_me15) {
                Word4BP *t3[3] = {&s1_18, &ch19, &s0d}; const int s3[3] = {+1, +1, +1};
                if (prop_delta_carry_dp_k<3>(t3, s3, d, me15)) return true;
            }
            {
                Word4BP *t4[4] = {&e15, &s1_18, &ch19, &s0d}; const int s4[4] = {+1, +1, +1, +1};
                if (prop_delta_carry_dp_k<4>(t4, s4, d, 0u)) return true;
            }
            if (has_ma15) {
                Word4BP *t4[4] = {&e15, &s1_18, &ch19, &e19s}; const int s4[4] = {+1, +1, +1, -1};
                if (prop_delta_carry_dp_k<4>(t4, s4, d, ma15)) return true;
            }
            {
                Word4BP *t5[5] = {&a15, &e15, &s1_18, &ch19, &e19s}; const int s5[5] = {+1, +1, +1, +1, -1};
                if (prop_delta_carry_dp_k<5>(t5, s5, d, 0u)) return true;
            }
            if (prop_rot3_xor_in(e18s, s1_18, 6, 11, 25, d)) return true;
        }
        if (has_me15 && prop_mod_diff(e15, me15, d)) return true;
        if (has_ma15 && prop_mod_diff(a15, ma15, d)) return true;
        if (prop_ch(e18s, e17, e16, ch19, d)) return true;

        uint32_t diff = word_diff(oa15, a15) | word_diff(oe15, e15) | word_diff(oe16, e16) | word_diff(oe17, e17)
                      | word_diff(oe18, e18s) | word_diff(oe19, e19s) | word_diff(oe20, e20s) | word_diff(os0, s0d);
        if (diff == 0u) break;
    }
    return false;
}

// Constructive disjunction across the 2 exact E20 dual-zc branches (and optionally filtered E19 sign pairs).
HD_NOINLINE bool prop_s21_full(Core11C &st, int s21_mode, uint32_t &chg, bool split_e19 = false) {
    if (s21_mode == S21_OFF) return false;

    const bool is_b31 = (s21_mode == S21_B31_NEGZ || s21_mode == S21_B31_POSZ || s21_mode == S21_B31_NEG6 || s21_mode == S21_B31_HFLIP);
    const bool is_b29 = (s21_mode == S21_B29_POSZ);
    const bool is_hflip = (s21_mode == S21_B31_HFLIP);
    const uint32_t rhs20 = is_hflip ? 0x80000000u : 0u;
    const int maj_bit = is_b31 ? 31 : (is_b29 ? 29 : 30);
    if (is_hflip) {
        // A16 dual-ZC H-Flip: dA16(R-L) = (-0x06020000)^0x80000000 = 0x79fe0000 => dA16(L-R) = 0x86020000,
        // xA16 in {0x86020000, 0x8a020000}. Skip A17[31] == A16[31] lock (A18[31] opposes A16[31] freely!).
        Word4BP a16_hf0 = make_4bp_masks((1u << 17) | (1u << 25) | (1u << 26), 0u, 1u << 31);
        Word4BP a16_hf1 = make_4bp_masks((1u << 17) | (1u << 27), (1u << 25), 1u << 31);
        if (st.A[12].intersect(word_union4(a16_hf0, a16_hf1), chg)) return true;
        if (prop_mod_diff(st.A[12], 0x86020000u, chg)) return true;
    } else {
        if (prop_eq_L_bit(st.A[12], st.A[13], maj_bit, chg)) return true;
    }

    const int b_lo = is_b31 ? 6 : (is_b29 ? 4 : 5);
    const int b_hi = is_b31 ? 20 : (is_b29 ? 18 : 19);
    const bool has_s1_18 = (s21_mode == S21_B31_NEG6);
    Word4BP e18_base = has_s1_18 ? make_4bp_masks(1u << 6, 0u, 0u) : Word4BP::equal();
    Word4BP e19_base = make_4bp_masks(0u, 0u, (1u << b_lo) | (1u << b_hi));
    Word4BP s0d_base;
    Word4BP e20_br[2];

    if (s21_mode == S21_B31_NEGZ || s21_mode == S21_B31_NEG6 || s21_mode == S21_B31_HFLIP) {
        s0d_base  = make_4bp_masks(0u, 0u, (1u << 9) | (1u << 18) | (1u << 29));
        e20_br[0] = make_4bp_masks((1u << 17) | (1u << 25) | (1u << 26), 0u, 0u);
        e20_br[1] = make_4bp_masks((1u << 17) | (1u << 27), (1u << 25), 0u);
    } else if (s21_mode == S21_B31_POSZ) {
        s0d_base  = make_4bp_masks(0u, 0u, (1u << 9) | (1u << 18) | (1u << 29));
        e20_br[0] = make_4bp_masks(0u, (1u << 17) | (1u << 25) | (1u << 26), 0u);
        e20_br[1] = make_4bp_masks((1u << 25), (1u << 17) | (1u << 27), 0u);
    } else if (s21_mode == S21_B29_POSZ) {
        s0d_base  = make_4bp_masks(0u, 0u, (1u << 7) | (1u << 16) | (1u << 27));
        e20_br[0] = make_4bp_masks((1u << 15) | (1u << 23) | (1u << 24), 0u, 0u);
        e20_br[1] = make_4bp_masks((1u << 15) | (1u << 25), (1u << 23), 0u);
    } else if (s21_mode == S21_B30_NOC) {
        s0d_base  = make_4bp_masks(0u, 0u, (1u << 8) | (1u << 17) | (1u << 28));
        e20_br[0] = make_4bp_masks((1u << 16) | (1u << 24) | (1u << 25), 0u, 0u);
        e20_br[1] = make_4bp_masks((1u << 16) | (1u << 26), (1u << 24), 0u);
    } else { // S21_B30_NEGZ: sound for both allow_a18_carry=False and True
        s0d_base  = make_4bp_masks(0u, 0u, (1u << 8) | (1u << 17) | (1u << 28),
                                   (1u << 9) | (1u << 18) | (1u << 29));
        e20_br[0] = make_4bp_masks((1u << 16) | (1u << 24) | (1u << 25), 0u, 0u);
        e20_br[1] = make_4bp_masks((1u << 16) | (1u << 26), (1u << 24), 0u);
    }

    uint32_t ma15 = 0u, me15 = 0u, me16 = 0u, me17 = 0u;
    bool has_ma15 = get_mdif(0, 11, ma15);
    bool has_me15 = get_mdif(1, 11, me15);
    bool has_me16 = get_mdif(1, 12, me16);
    bool has_me17 = get_mdif(1, 13, me17);

    // Pre-filter e19_base & s0d_base via Step 19a (fast-fails A15 contradictions immediately!)
    {
        uint32_t d = 0u;
        if (has_ma15) {
            Word4BP *t2[2] = {&e19_base, &s0d_base}; const int s2[2] = {-1, -1};
            if (prop_delta_carry_dp_k<2>(t2, s2, d, ma15)) return true;
        }
        Word4BP *t3[3] = {&st.A[11], &e19_base, &s0d_base}; const int s3[3] = {+1, -1, -1};
        if (prop_delta_carry_dp_k<3>(t3, s3, chg, 0u)) return true;
    }

    Word4BP u_a15 = {0u, 0u, 0u, 0u};
    Word4BP u_e15 = {0u, 0u, 0u, 0u};
    Word4BP u_e16 = {0u, 0u, 0u, 0u};
    Word4BP u_e17 = {0u, 0u, 0u, 0u};
    int alive = 0;

    if (!split_e19) {
        for (int br = 0; br < 2; ++br) {
            Word4BP a15 = st.A[11], e15 = st.E[11], e16 = st.E[12], e17 = st.E[13];
            if (!prop_s21_branch(a15, e15, e16, e17, e18_base, e19_base, e20_br[br], s0d_base, has_s1_18, rhs20,
                                 has_ma15, ma15, has_me15, me15, has_me16, me16, has_me17, me17)) {
                u_a15 = word_union4(u_a15, a15);
                u_e15 = word_union4(u_e15, e15);
                u_e16 = word_union4(u_e16, e16);
                u_e17 = word_union4(u_e17, e17);
                ++alive;
            }
        }
    } else {
        for (int s_lo = 0; s_lo < 2; ++s_lo) {
            uint32_t plo = s_lo ? (e19_base.m10 & (1u << b_lo)) : (e19_base.m01 & (1u << b_lo));
            if (!plo) continue;
            for (int s_hi = 0; s_hi < 2; ++s_hi) {
                uint32_t phi = s_hi ? (e19_base.m10 & (1u << b_hi)) : (e19_base.m01 & (1u << b_hi));
                if (!phi) continue;
                uint32_t um = (s_lo ? (1u << b_lo) : 0u) | (s_hi ? (1u << b_hi) : 0u);
                uint32_t nm = (s_lo ? 0u : (1u << b_lo)) | (s_hi ? 0u : (1u << b_hi));
                Word4BP e19_c = make_4bp_masks(um, nm, 0u);
                for (int br = 0; br < 2; ++br) {
                    Word4BP a15 = st.A[11], e15 = st.E[11], e16 = st.E[12], e17 = st.E[13];
                    if (!prop_s21_branch(a15, e15, e16, e17, e18_base, e19_c, e20_br[br], s0d_base, has_s1_18, rhs20,
                                         has_ma15, ma15, has_me15, me15, has_me16, me16, has_me17, me17)) {
                        u_a15 = word_union4(u_a15, a15);
                        u_e15 = word_union4(u_e15, e15);
                        u_e16 = word_union4(u_e16, e16);
                        u_e17 = word_union4(u_e17, e17);
                        ++alive;
                    }
                }
            }
        }
    }

    if (alive == 0) return true;
    if (st.A[11].intersect(u_a15, chg)) return true;
    if (st.E[11].intersect(u_e15, chg)) return true;
    if (st.E[12].intersect(u_e16, chg)) return true;
    if (st.E[13].intersect(u_e17, chg)) return true;
    return false;
}

HD bool prop_comp_step_c11(Core11C &st, int t, uint32_t &chg) {
    Word4BP &a_m4 = st.A[t - 8], &a_m3 = st.A[t - 7], &a_m2 = st.A[t - 6], &a_m1 = st.A[t - 5], &a_0 = st.A[t - 4];
    Word4BP &e_m4 = st.E[t - 8], &e_m3 = st.E[t - 7], &e_m2 = st.E[t - 6], &e_m1 = st.E[t - 5], &e_0 = st.E[t - 4];
    Word4BP &w_t  = st.W[t - 8];
    Word4BP oa4=a_m4, oa3=a_m3, oa2=a_m2, oa1=a_m1, oa0=a_0, oe4=e_m4, oe3=e_m3, oe2=e_m2, oe1=e_m1, oe0=e_0, owt=w_t;
    uint32_t d = 0;
    Word4BP t1 = Word4BP::any();
    if (prop_add(a_m4, t1, e_0, d)) return true;
    Word4BP S0 = Word4BP::any(), Mj = Word4BP::any(), t2 = Word4BP::any();
    if (prop_rot3_xor_in(a_m1, S0, 2, 13, 22, d)) return true;
    if (prop_maj(a_m1, a_m2, a_m3, Mj, d)) return true;
    if (prop_add(S0, Mj, t2, d)) return true;
    if (prop_add(t1, t2, a_0, d)) return true;
    if (prop_add(S0, Mj, t2, d)) return true;
    if (prop_rot3_xor_in(a_m1, S0, 2, 13, 22, d)) return true;
    if (prop_maj(a_m1, a_m2, a_m3, Mj, d)) return true;
    if (prop_add(a_m4, t1, e_0, d)) return true;

    Word4BP S1 = Word4BP::any(), Ch = Word4BP::any();
    Word4BP k_w = Word4BP::from_const(get_sha256_k(t));
    Word4BP hk = Word4BP::any(), hkw = Word4BP::any(), sc = Word4BP::any();
    if (prop_rot3_xor_in(e_m1, S1, 6, 11, 25, d)) return true;
    if (prop_ch(e_m1, e_m2, e_m3, Ch, d)) return true;
    if (prop_add(e_m4, k_w, hk, d)) return true;
    if (prop_add(hk, w_t, hkw, d)) return true;
    if (prop_add(S1, Ch, sc, d)) return true;
    if (prop_add(hkw, sc, t1, d)) return true;

    uint32_t w_mv = 0u;
    get_mdif(2, t - 8, w_mv);
    {
        Word4BP *et[5] = {&a_m4, &e_m4, &S1, &Ch, &e_0}; const int es[5] = {+1,+1,+1,+1,-1};
        if (prop_delta_carry_dp_k<5>(et, es, d, w_mv)) return true;
        Word4BP *c7[6] = {&e_m4, &S1, &Ch, &S0, &Mj, &a_0}; const int s7[6] = {+1,+1,+1,+1,+1,-1};
        if (prop_delta_carry_dp_k<6>(c7, s7, d, w_mv)) return true;
    }
    {
        Word4BP *at[5] = {&e_0, &a_m4, &S0, &Mj, &a_0}; const int as[5] = {+1,-1,+1,+1,-1};
        if (prop_delta_carry_dp_k<5>(at, as, d, 0u)) return true;
    }

    if (prop_add(hkw, sc, t1, d)) return true;
    if (prop_add(S1, Ch, sc, d)) return true;
    if (prop_add(hk, w_t, hkw, d)) return true;
    if (prop_add(e_m4, k_w, hk, d)) return true;
    if (prop_rot3_xor_in(e_m1, S1, 6, 11, 25, d)) return true;
    if (prop_ch(e_m1, e_m2, e_m3, Ch, d)) return true;
    if (prop_rot3_xor_in(a_m1, S0, 2, 13, 22, d)) return true;
    if (prop_maj(a_m1, a_m2, a_m3, Mj, d)) return true;
    if (prop_add(a_m4, t1, e_0, d)) return true;

    chg |= word_diff(oa4,a_m4)|word_diff(oa3,a_m3)|word_diff(oa2,a_m2)|word_diff(oa1,a_m1)|word_diff(oa0,a_0)
         | word_diff(oe4,e_m4)|word_diff(oe3,e_m3)|word_diff(oe2,e_m2)|word_diff(oe1,e_m1)|word_diff(oe0,e_0)|word_diff(owt,w_t);
    return false;
}

HD bool prop_cross_e2(Core11C &st, int t, uint32_t &chg) {
    uint32_t d = 0;
    Word4BP S0_t=Word4BP::any(), Mj_t=Word4BP::any(), S0_p=Word4BP::any(), Mj_p=Word4BP::any(), S1_p=Word4BP::any(), Ch_p=Word4BP::any();
    if (prop_rot3_xor_in(st.A[t-5], S0_t, 2, 13, 22, d)) return true;
    if (prop_maj(st.A[t-5], st.A[t-6], st.A[t-7], Mj_t, d)) return true;
    if (prop_rot3_xor_in(st.A[t-1], S0_p, 2, 13, 22, d)) return true;
    if (prop_maj(st.A[t-1], st.A[t-2], st.A[t-3], Mj_p, d)) return true;
    if (prop_rot3_xor_in(st.E[t-1], S1_p, 6, 11, 25, d)) return true;
    if (prop_ch(st.E[t-1], st.E[t-2], st.E[t-3], Ch_p, d)) return true;
    Word4BP oa0=st.A[t-4], oap=st.A[t], oam=st.A[t-8], oep=st.E[t], owp=st.W[t-4];
    uint32_t wp_mv = 0u;
    get_mdif(2, t - 4, wp_mv);
    {
        uint32_t neg_w = 0u - wp_mv;
        Word4BP *t_arr[7] = {&st.E[t], &st.A[t-8], &S0_t, &Mj_t, &S1_p, &Ch_p, &st.A[t-4]};
        const int s_arr[7] = {+1, -1, +1, +1, -1, -1, -2};
        if (prop_delta_carry_dp_k<7>(t_arr, s_arr, d, neg_w)) return true;
        Word4BP *d_arr[9] = {&st.A[t], &st.A[t-4], &st.A[t-8], &S0_p, &Mj_p, &S0_t, &Mj_t, &S1_p, &Ch_p};
        const int ds[9]   = {+1,-1,-1,-1,-1,+1,+1,-1,-1};
        if (prop_delta_carry_dp_k<9>(d_arr, ds, d, neg_w)) return true;
    }
    if (d) {
        if (prop_rot3_xor_in(st.A[t-5], S0_t, 2, 13, 22, chg)) return true;
        if (prop_maj(st.A[t-5], st.A[t-6], st.A[t-7], Mj_t, chg)) return true;
        if (prop_rot3_xor_in(st.A[t-1], S0_p, 2, 13, 22, chg)) return true;
        if (prop_maj(st.A[t-1], st.A[t-2], st.A[t-3], Mj_p, chg)) return true;
        if (prop_rot3_xor_in(st.E[t-1], S1_p, 6, 11, 25, chg)) return true;
        if (prop_ch(st.E[t-1], st.E[t-2], st.E[t-3], Ch_p, chg)) return true;
    }
    chg |= word_diff(oa0,st.A[t-4])|word_diff(oap,st.A[t])|word_diff(oam,st.A[t-8])|word_diff(oep,st.E[t])|word_diff(owp,st.W[t-4]);
    return false;
}

HD uint32_t s21_boundary_sig_diff(const Core11C &st,
                                  const Word4BP &pa15, const Word4BP &pa16, const Word4BP &pa17,
                                  const Word4BP &pe15, const Word4BP &pe16, const Word4BP &pe17) {
    return word_diff(pa15, st.A[11]) | word_diff(pa16, st.A[12]) | word_diff(pa17, st.A[13])
         | word_diff(pe15, st.E[11]) | word_diff(pe16, st.E[12]) | word_diff(pe17, st.E[13]);
}

HD bool prop_c11_full(Core11C &st, const WProjTables &wt, int max_sweeps,
                      int s21_mode = S21_OFF, int gf2_weq = 0, bool split_e19 = false) {
    Word4BP pa15 = st.A[11], pa16 = st.A[12], pa17 = st.A[13];
    Word4BP pe15 = st.E[11], pe16 = st.E[12], pe17 = st.E[13];

    for (int sw = 0; sw < max_sweeps; ++sw) {
        uint32_t chg = 0;
        if (prop_w_and_mdif(st, wt, chg, gf2_weq)) return true;
        if (s21_mode != S21_OFF) {
            if (sw == 0 || s21_boundary_sig_diff(st, pa15, pa16, pa17, pe15, pe16, pe17) != 0u) {
                if (prop_s21_full(st, s21_mode, chg, split_e19)) return true;
                pa15 = st.A[11]; pa16 = st.A[12]; pa17 = st.A[13];
                pe15 = st.E[11]; pe16 = st.E[12]; pe17 = st.E[13];
            }
        }
        for (int t = 8; t <= 18; ++t) if (prop_comp_step_c11(st, t, chg)) return true;
        if (s21_mode != S21_OFF) {
            if (s21_boundary_sig_diff(st, pa15, pa16, pa17, pe15, pe16, pe17) != 0u) {
                if (prop_s21_full(st, s21_mode, chg, split_e19)) return true;
                pa15 = st.A[11]; pa16 = st.A[12]; pa17 = st.A[13];
                pe15 = st.E[11]; pe16 = st.E[12]; pe17 = st.E[13];
            }
        }
        for (int t = 8; t <= 14; ++t) if (prop_cross_e2(st, t, chg)) return true;
        for (int t = 18; t >= 8; --t) if (prop_comp_step_c11(st, t, chg)) return true;
        if (prop_w_and_mdif(st, wt, chg, gf2_weq)) return true;
        if (chg == 0u) return false;
    }
    return false;
}

HD uint32_t get_m4(const Word4BP &w, int b) {
    return (((w.m00>>b)&1u)<<0)|(((w.m01>>b)&1u)<<1)|(((w.m10>>b)&1u)<<2)|(((w.m11>>b)&1u)<<3);
}

static bool parse_gc_word_strict(const std::string &s, Word4BP &w) {
    if (s.size() != 32) return false;
    w.m00=w.m01=w.m10=w.m11=0u;
    for (int i=0;i<32;++i) {
        char c=s[i]; int b=31-i; uint32_t m=0u;
        switch(c) {
            case '-': case '=': m=0x9u; break; case '0': m=0x1u; break; case '1': m=0x8u; break;
            case 'u': m=0x4u; break; case 'n': m=0x2u; break; case 'x': m=0x6u; break;
            case '?': m=0xFu; break; case '3': m=0x3u; break; case '5': m=0x5u; break;
            case '7': m=0x7u; break; case 'A': case 'a': m=0xAu; break; case 'B': case 'b': m=0xBu; break;
            case 'C': case 'c': m=0xCu; break; case 'D': case 'd': m=0xDu; break; case 'E': case 'e': m=0xEu; break;
            default: return false;
        }
        w.m00|=((m>>0)&1u)<<b; w.m01|=((m>>1)&1u)<<b; w.m10|=((m>>2)&1u)<<b; w.m11|=((m>>3)&1u)<<b;
    }
    return true;
}

#ifdef S21_CPU_UNIT_TEST
static Word4BP parse_gc_word(const std::string &s) {
    Word4BP w{};
    if (!parse_gc_word_strict(s, w)) {
        std::fprintf(stderr, "ERROR: invalid 4BP pattern '%s'\n", s.c_str());
        std::exit(2);
    }
    return w;
}
#endif

static bool parse_hex32_strict(const std::string &s, uint32_t &out) {
    if (s.empty()) return false;
    size_t pos = 0;
    try {
        unsigned long long v = std::stoull(s, &pos, 16);
        if (pos != s.size() || v > 0xFFFFFFFFULL) return false;
        out = (uint32_t)v;
        return true;
    } catch (...) {
        return false;
    }
}

static bool parse_int_strict(const std::string &s, int &out) {
    if (s.empty()) return false;
    size_t pos = 0;
    try {
        long long v = std::stoll(s, &pos, 10);
        if (pos != s.size() || v < -2147483648LL || v > 2147483647LL) return false;
        out = (int)v;
        return true;
    } catch (...) {
        return false;
    }
}

#ifndef S21_CPU_UNIT_TEST
static bool parse_u32_strict(const std::string &s, uint32_t &out) {
    if (s.empty() || s[0] == '-') return false;
    size_t pos = 0;
    try {
        unsigned long long v = std::stoull(s, &pos, 10);
        if (pos != s.size() || v > 0xFFFFFFFFULL) return false;
        out = (uint32_t)v;
        return true;
    } catch (...) {
        return false;
    }
}
#endif

static std::string word_to_str(const Word4BP &w) {
    static const char T2[16]={'#','0','n','3','u','5','x','7','1','-','A','B','C','D','E','?'};
    std::string s(32,'?');
    for (int i=0;i<32;++i) {
        int b=31-i;
        uint32_t m=(((w.m00>>b)&1u)<<0)|(((w.m01>>b)&1u)<<1)|(((w.m10>>b)&1u)<<2)|(((w.m11>>b)&1u)<<3);
        s[i]=T2[m&15u];
    }
    return s;
}

#ifndef S21_CPU_UNIT_TEST
static bool dump_c11(const Core11C &st, const std::string &path) {
    std::ofstream ofs(path);
    if (!ofs.is_open()) return false;
    for (int r=4;r<=18;++r) ofs<<"A "<<(r<10?" ":"")<<r<<": "<<word_to_str(st.A[r-4])<<"\n";
    for (int r=4;r<=18;++r) ofs<<"E "<<(r<10?" ":"")<<r<<": "<<word_to_str(st.E[r-4])<<"\n";
    for (int r=8;r<=18;++r) ofs<<"W "<<(r<10?" ":"")<<r<<": "<<word_to_str(st.W[r-8])<<"\n";
    ofs.flush();
    return ofs.good();
}
#endif

static inline int host_ctz32(uint32_t x) {
#if defined(_MSC_VER)
    static const int debruijn[32] = {
        0, 1, 28, 2, 29, 14, 24, 3, 30, 22, 20, 15, 25, 17, 4, 8,
        31, 27, 13, 23, 21, 19, 16, 7, 26, 12, 18, 6, 11, 5, 10, 9
    };
    return debruijn[((uint32_t)((x & (0u - x)) * 0x077CB531u)) >> 27];
#else
    return __builtin_ctz(x);
#endif
}

static bool build_half_proj_tables(int widx, std::vector<uint32_t> &lo2hi, std::vector<uint32_t> &hi2lo) {
    std::vector<uint32_t> masks; std::vector<uint8_t> rhss;
    for (int k=0;k<H_NUM_WEQS;++k) if (H_WEQ_WIDX[k]==widx) { masks.push_back(H_WEQ_MASK[k]); rhss.push_back(H_WEQ_RHS[k]); }
    if (masks.empty()) return false;
    std::vector<uint64_t> rows;
    for (size_t i=0;i<masks.size();++i) rows.push_back((uint64_t)masks[i]|((uint64_t)rhss[i]<<32));
    int piv_col[32], npiv=0;
    for (int col=31;col>=0&&npiv<(int)rows.size();--col) {
        int sel=-1; for (int r=npiv;r<(int)rows.size();++r) if ((rows[r]>>col)&1ULL) { sel=r; break; }
        if (sel<0) continue;
        std::swap(rows[npiv],rows[sel]);
        for (int r=0;r<(int)rows.size();++r) if (r!=npiv&&((rows[r]>>col)&1ULL)) rows[r]^=rows[npiv];
        piv_col[npiv++]=col;
    }
    uint32_t is_piv=0u, x0=0u;
    for (int i=0;i<npiv;++i) { is_piv|=(1u<<piv_col[i]); if ((rows[i]>>32)&1ULL) x0|=(1u<<piv_col[i]); }
    std::vector<uint32_t> basis;
    for (int col=0;col<32;++col) {
        if ((is_piv>>col)&1u) continue;
        uint32_t v=(1u<<col); for (int i=0;i<npiv;++i) if ((rows[i]>>col)&1ULL) v|=(1u<<piv_col[i]);
        basis.push_back(v);
    }
    if ((int)basis.size()>22) return false;
    std::vector<uint16_t> l2h_or(65536,0), l2h_and(65536,0xFFFFu), h2l_or(65536,0), h2l_and(65536,0xFFFFu);
    uint32_t N=1u<<basis.size(), cur=x0;
    for (uint32_t g=0;g<N;++g) {
        uint16_t lo=(uint16_t)(cur&0xFFFFu), hi=(uint16_t)(cur>>16);
        l2h_or[lo]|=hi; l2h_and[lo]&=hi; h2l_or[hi]|=lo; h2l_and[hi]&=lo;
        if (g+1u<N) cur^=basis[host_ctz32(g+1u)];
    }
    lo2hi.resize(65536); hi2lo.resize(65536);
    for (int i=0;i<65536;++i) { lo2hi[i]=((uint32_t)l2h_or[i]<<16)|l2h_and[i]; hi2lo[i]=((uint32_t)h2l_or[i]<<16)|h2l_and[i]; }
    return true;
}

static std::string H_SPEC_S21_TAG;
static inline int parse_s21_tag(const std::string &tag) {
    if (tag == "b31_negz" || tag == "b31") return S21_B31_NEGZ;
    if (tag == "b31_posz") return S21_B31_POSZ;
    if (tag == "b30_negz" || tag == "b30") return S21_B30_NEGZ;
    if (tag == "b30_noc") return S21_B30_NOC;
    if (tag == "b31_neg6") return S21_B31_NEG6;
    if (tag == "b29_posz" || tag == "b29") return S21_B29_POSZ;
    if (tag == "b31_hflip") return S21_B31_HFLIP;
    return -1;
}

static bool load_spec_file(const std::string &spec_path, Core11C &root, bool init_any = true) {
    if (init_any) {
        reset_host_constraints();
        H_SPEC_S21_TAG.clear();
        for (int i=0;i<15;++i){root.A[i]=Word4BP::any(); root.E[i]=Word4BP::any();}
        for (int i=0;i<11;++i) root.W[i]=Word4BP::any();
    }
    std::ifstream ifs(spec_path);
    if (!ifs.is_open()) return false;
    bool seen_word[3][15] = {};
    std::string line;
    int line_no = 0;
    while (std::getline(ifs, line)) {
        ++line_no;
        auto hash = line.find('#');
        if (hash != std::string::npos) line = line.substr(0, hash);
        for (char &c:line) if (c==':') c=' ';
        std::istringstream iss(line); std::string reg; if (!(iss>>reg)) continue;
        if (reg=="LO"||reg=="HI"||reg=="EXP") continue;
        if (reg=="S21") {
            std::string tag, extra;
            if (!(iss>>tag) || (iss>>extra) || parse_s21_tag(tag) < 0) {
                std::fprintf(stderr, "ERROR [%s:%d]: invalid S21 directive\n", spec_path.c_str(), line_no);
                return false;
            }
            if (!H_SPEC_S21_TAG.empty() && H_SPEC_S21_TAG != tag) {
                std::fprintf(stderr, "ERROR [%s:%d]: conflicting duplicate S21 directive ('%s' vs '%s')\n",
                             spec_path.c_str(), line_no, H_SPEC_S21_TAG.c_str(), tag.c_str());
                return false;
            }
            H_SPEC_S21_TAG = tag;
            continue;
        }
        if (reg=="MAXHW" || reg=="MINHW") {
            std::string rn, stp_s, hw_s, extra;
            int stp=0, hw=0;
            if (!(iss>>rn>>stp_s>>hw_s) || (iss>>extra) || !(rn=="A"||rn=="E"||rn=="W")
                || !parse_int_strict(stp_s, stp) || !parse_int_strict(hw_s, hw)) {
                std::fprintf(stderr, "ERROR [%s:%d]: malformed %s line\n", spec_path.c_str(), line_no, reg.c_str());
                return false;
            }
            uint8_t rc=(rn=="A")?0:((rn=="E")?1:2);
            int lo_stp=(rc==2)?8:4, hi_stp=18;
            if (stp<lo_stp || stp>hi_stp || hw<0 || hw>32) {
                std::fprintf(stderr, "ERROR [%s:%d]: %s out-of-range (%s %d %d)\n",
                             spec_path.c_str(), line_no, reg.c_str(), rn.c_str(), stp, hw);
                return false;
            }
            int idx = stp - lo_stp;
            if (reg=="MAXHW") {
                if (H_NUM_MAXHW >= MAX_HW_CONSTR) {
                    std::fprintf(stderr, "ERROR [%s:%d]: MAXHW capacity exceeded\n", spec_path.c_str(), line_no);
                    return false;
                }
                H_MAXHW_REG[H_NUM_MAXHW]=rc; H_MAXHW_IDX[H_NUM_MAXHW]=(uint8_t)idx;
                H_MAXHW_CAP[H_NUM_MAXHW]=(uint8_t)hw; H_NUM_MAXHW++;
            } else {
                if (H_NUM_MINHW >= MAX_HW_CONSTR) {
                    std::fprintf(stderr, "ERROR [%s:%d]: MINHW capacity exceeded\n", spec_path.c_str(), line_no);
                    return false;
                }
                H_MINHW_REG[H_NUM_MINHW]=rc; H_MINHW_IDX[H_NUM_MINHW]=(uint8_t)idx;
                H_MINHW_FLR[H_NUM_MINHW]=(uint8_t)hw; H_NUM_MINHW++;
            }
            continue;
        }
        if (reg=="WEQ") {
            std::string ws_s, mh, rhs_s, extra;
            int ws=0, rhs=0; uint32_t mask=0;
            if (!(iss>>ws_s>>mh>>rhs_s) || (iss>>extra) || !parse_int_strict(ws_s, ws)
                || !parse_hex32_strict(mh, mask) || !parse_int_strict(rhs_s, rhs)
                || ws<8 || ws>18 || (rhs!=0 && rhs!=1) || H_NUM_WEQS>=MAX_WEQS) {
                std::fprintf(stderr, "ERROR [%s:%d]: malformed or overflowing WEQ line\n", spec_path.c_str(), line_no);
                return false;
            }
            H_WEQ_WIDX[H_NUM_WEQS]=(uint8_t)(ws-8); H_WEQ_MASK[H_NUM_WEQS]=mask;
            H_WEQ_RHS[H_NUM_WEQS]=(uint8_t)rhs; H_NUM_WEQS++;
            continue;
        }
        if (reg=="MDIF") {
            std::string rn, stp_s, dh, extra;
            int stp=0; uint32_t dv=0;
            if (!(iss>>rn>>stp_s>>dh) || (iss>>extra) || !(rn=="A"||rn=="E"||rn=="W")
                || !parse_int_strict(stp_s, stp) || !parse_hex32_strict(dh, dv)) {
                std::fprintf(stderr, "ERROR [%s:%d]: malformed MDIF line\n", spec_path.c_str(), line_no);
                return false;
            }
            uint8_t rc=(rn=="A")?0:((rn=="E")?1:2);
            int lo_stp=(rc==2)?8:4, hi_stp=18;
            if (stp<lo_stp || stp>hi_stp) {
                std::fprintf(stderr, "ERROR [%s:%d]: MDIF step out of range (%s %d)\n",
                             spec_path.c_str(), line_no, rn.c_str(), stp);
                return false;
            }
            int idx = stp - lo_stp;
            if (H_HAS_MDIF[rc][idx]) {
                if (H_VAL_MDIF[rc][idx] != dv) {
                    std::fprintf(stderr, "ERROR [%s:%d]: conflicting duplicate MDIF for %s %d\n",
                                 spec_path.c_str(), line_no, rn.c_str(), stp);
                    return false;
                }
                continue;
            }
            if (H_NUM_MDIFS >= MAX_MDIFS) {
                std::fprintf(stderr, "ERROR [%s:%d]: MDIF capacity exceeded\n", spec_path.c_str(), line_no);
                return false;
            }
            H_MDIF_REG[H_NUM_MDIFS]=rc; H_MDIF_IDX[H_NUM_MDIFS]=(uint8_t)idx;
            H_MDIF_VAL[H_NUM_MDIFS]=dv; H_NUM_MDIFS++;
            H_HAS_MDIF[rc][idx] = 1; H_VAL_MDIF[rc][idx] = dv;
            continue;
        }
        if (reg!="A" && reg!="E" && reg!="W") {
            std::fprintf(stderr, "ERROR [%s:%d]: unknown spec directive '%s'\n",
                         spec_path.c_str(), line_no, reg.c_str());
            return false;
        }
        std::string r_s, pat, extra;
        int r=0; Word4BP w{};
        if (!(iss>>r_s>>pat) || (iss>>extra) || !parse_int_strict(r_s, r) || !parse_gc_word_strict(pat, w)) {
            std::fprintf(stderr, "ERROR [%s:%d]: invalid word spec line\n", spec_path.c_str(), line_no);
            return false;
        }
        uint8_t rc=(reg=="A")?0:((reg=="E")?1:2);
        int lo_r=(rc==2)?8:4, hi_r=18;
        if (r<lo_r || r>hi_r) {
            std::fprintf(stderr, "ERROR [%s:%d]: word step out of range (%s %d)\n",
                         spec_path.c_str(), line_no, reg.c_str(), r);
            return false;
        }
        int idx = r - lo_r;
        if (seen_word[rc][idx]) {
            std::fprintf(stderr, "ERROR [%s:%d]: duplicate word specification for %s %d\n",
                         spec_path.c_str(), line_no, reg.c_str(), r);
            return false;
        }
        seen_word[rc][idx] = true;
        if (rc==0) root.A[idx]=w;
        else if (rc==1) root.E[idx]=w;
        else root.W[idx]=w;
    }
    if (ifs.bad()) {
        std::fprintf(stderr, "ERROR [%s]: I/O failure while reading spec\n", spec_path.c_str());
        return false;
    }
    return true;
}

static void count_open_and_dom(const Core11C &st, int &out_oa, int &out_oe, int &out_dom_a, int &out_dom_e) {
    int oa = 0, oe = 0, da = 0, de = 0;
    for (int idx = 4; idx <= 14; ++idx) {
        const Word4BP &wa = st.A[idx], &we = st.E[idx];
        uint32_t aeq = wa.m00 | wa.m11, eeq = we.m00 | we.m11;
        oa += popc32((aeq & (wa.m01 | wa.m10)) | (wa.m01 & wa.m10));
        oe += popc32((eeq & (we.m01 | we.m10)) | (we.m01 & we.m10));
        da += wa.total_domain_size();
        de += we.total_domain_size();
    }
    out_oa = oa; out_oe = oe; out_dom_a = da; out_dom_e = de;
}

#ifndef S21_CPU_UNIT_TEST

__device__ __forceinline__ uint32_t xorshift32(uint32_t &s) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s;
}

// Per-worker stack frame: save Core11C + branching decision (key, next_mask_order, tried_idx)
static constexpr int MAX_DEPTH = 260;
struct StackMeta {
    uint16_t key;
    uint8_t  order[3]; // 0:'-' (0x9), 1:'u' (0x4), 2:'n' (0x2)
    uint8_t  next_i;
};

__device__ int pick_mrv_rand(const Core11C &st, uint32_t &rng, int max_hw_a, int max_hw_e, int max_val01,
                             int &out_open, int &out_hwa, int &out_hwe) {
    int oa = 0, oe = 0, hwa = 0, hwe = 0, v01 = 0;
    for (int idx = 0; idx <= 14; ++idx) {
        const Word4BP &wa = st.A[idx], &we = st.E[idx];
        v01 += __popc((wa.m00 ^ wa.m11) & ~(wa.m01 | wa.m10));
        v01 += __popc((we.m00 ^ we.m11) & ~(we.m01 | we.m10));
        if (idx >= 4) {
            hwa += __popc(~(wa.m00 | wa.m11));
            hwe += __popc(~(we.m00 | we.m11));
            uint32_t aeq = wa.m00 | wa.m11, eeq = we.m00 | we.m11;
            oa += __popc((aeq & (wa.m01 | wa.m10)) | (wa.m01 & wa.m10));
            oe += __popc((eeq & (we.m01 | we.m10)) | (we.m01 & we.m10));
        }
    }
    out_open = oa + oe; out_hwa = hwa; out_hwe = hwe;
    if (hwa > max_hw_a || hwe > max_hw_e || v01 > max_val01) return -2; // HW / val01 bound pruned!
    if (oa + oe == 0) return -1; // COMPLETE LEAF!!

    int best_key = -1, best_prio = -1000000;
    // Randomized MRV: strongly prefer 2-option bits (forced sign or forced diff!), with slight random round preference!
    int rnd_mode = (int)(xorshift32(rng) & 3u);
    for (int reg = 0; reg < 2; ++reg) {
        for (int idx = 4; idx <= 14; ++idx) {
            const Word4BP &w = (reg == 0) ? st.A[idx] : st.E[idx];
            uint32_t eq = w.m00 | w.m11;
            uint32_t om = (eq & (w.m01 | w.m10)) | (w.m01 & w.m10);
            if (!om) continue;
            // Round priority varies by worker mode (0=outside-in, 1=forward, 2=backward, 3=A-heavy)
            int r = idx + 4; // 8..18
            int rp = 0;
            if (rnd_mode == 0)      rp = (r <= 10 || r >= 14) ? 80 : 40;
            else if (rnd_mode == 1) rp = (20 - r) * 8;
            else if (rnd_mode == 2) rp = r * 8;
            else                    rp = (reg == 0 ? 70 : 30) + ((r >= 13) ? 20 : 0);
            while (om) {
                int b = __ffs(om) - 1; om &= om - 1;
                uint32_t m = get_m4(w, b);
                int opts = ((m & 0x9u) != 0) + ((m & 0x4u) != 0) + ((m & 0x2u) != 0);
                int pc = __popc(m);
                int jitter = (int)(xorshift32(rng) & 63u);
                // Crucial: 2-option bits (MRV=2) ALWAYS prioritized (+3000), plus 1-bit domain tie-break + jitter!
                int pr = (opts == 2 ? 3000 : 0) + (4 - pc) * 400 + rp * 4 + jitter;
                if (pr > best_prio) { best_prio = pr; best_key = (reg << 10) | (idx << 5) | b; }
            }
        }
    }
    return best_key;
}

__global__ void kernel_dpll_workers(
    const Core11C *__restrict__ d_root,
    Core11C *__restrict__ d_stacks,   // [n_workers * MAX_DEPTH]
    StackMeta *__restrict__ d_meta,   // [n_workers * MAX_DEPTH]
    Core11C *__restrict__ d_leaves,
    uint32_t *__restrict__ d_leaf_cnt, uint32_t max_leaves,
    uint32_t *__restrict__ d_best_open,
    uint64_t *__restrict__ d_stats,   // [0]=nodes, [1]=backtracks, [2]=restarts
    WProjTables wt, int n_workers, int max_steps, int restart_bt,
    int max_sweeps, int max_hw_a, int max_hw_e, int max_val01, int near_open_thresh,
    int s21_mode, int gf2_weq, int split_e19, uint32_t base_seed
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_workers) return;

    uint32_t rng = base_seed ^ ((uint32_t)(tid + 1) * 0x9E3779B9u);
    if (rng == 0u) rng = 1u;
    Core11C *stk = d_stacks + (size_t)tid * MAX_DEPTH;
    StackMeta *sm = d_meta + (size_t)tid * MAX_DEPTH;

    Core11C cur = *d_root;
    int sp = 0;
    int bt_since_rst = 0;
    uint64_t loc_nodes = 0, loc_bt = 0, loc_rst = 0;
    uint32_t loc_min_open = 9999u;
    // Per-worker sparsity preference: probability (out of 256) of trying '-' first (spread across 160..240!)
    uint32_t p_eq = 160u + ((uint32_t)tid % 81u);

    for (int step = 0; step < max_steps; ++step) {
        if (atomicAdd(d_leaf_cnt, 0u) >= max_leaves) break;
        int open = 0, hwa = 0, hwe = 0;
        int key = pick_mrv_rand(cur, rng, max_hw_a, max_hw_e, max_val01, open, hwa, hwe);
        if (open < (int)loc_min_open && key != -2) loc_min_open = (uint32_t)open;

        if (key == -1 || (key >= 0 && open <= near_open_thresh)) {
            uint32_t slot = atomicAdd(d_leaf_cnt, 1u);
            if (slot < max_leaves) d_leaves[slot] = cur;
            break; // Always stop this worker after 1 dump so every dumped leaf is 100% unique!
        }

        bool conflict = (key == -2) || (sp >= MAX_DEPTH - 1);
        bool pushed_here = false;
        if (!conflict) {
            // Setup new stack frame at sp
            int reg = (key >> 10) & 1, idx = (key >> 5) & 31, bit = key & 31;
            const Word4BP &w = (reg == 0) ? cur.A[idx] : cur.E[idx];
            uint32_t m = get_m4(w, bit);
            uint8_t ord[3]; int n_ord = 0;
            bool eq_first = (xorshift32(rng) & 255u) < p_eq;
            uint8_t u_or_n0 = (xorshift32(rng) & 1u) ? 1 : 2;
            uint8_t u_or_n1 = 3 - u_or_n0;
            uint8_t cand3[3];
            if (eq_first) { cand3[0] = 0; cand3[1] = u_or_n0; cand3[2] = u_or_n1; }
            else          { cand3[0] = u_or_n0; cand3[1] = 0; cand3[2] = u_or_n1; }
            for (int k = 0; k < 3; ++k) {
                uint32_t want = (cand3[k] == 0) ? 0x9u : ((cand3[k] == 1) ? 0x4u : 0x2u);
                if (m & want) ord[n_ord++] = cand3[k];
            }
            if (n_ord == 0) {
                conflict = true;
            } else {
                stk[sp] = cur;
                sm[sp].key = (uint16_t)key;
                sm[sp].order[0] = ord[0];
                sm[sp].order[1] = (n_ord > 1) ? ord[1] : 255;
                sm[sp].order[2] = (n_ord > 2) ? ord[2] : 255;
                sm[sp].next_i = 1;
                pushed_here = true;
                // Apply ord[0]
                Word4BP &wm = (reg == 0) ? cur.A[idx] : cur.E[idx];
                uint32_t want = (ord[0] == 0) ? 0x9u : ((ord[0] == 1) ? 0x4u : 0x2u);
                uint32_t nm = m & want, clr = ~(1u << bit);
                wm.m00 = (wm.m00 & clr) | (((nm>>0)&1u)<<bit);
                wm.m01 = (wm.m01 & clr) | (((nm>>1)&1u)<<bit);
                wm.m10 = (wm.m10 & clr) | (((nm>>2)&1u)<<bit);
                wm.m11 = (wm.m11 & clr) | (((nm>>3)&1u)<<bit);
                loc_nodes++;
                if (!prop_c11_full(cur, wt, max_sweeps, s21_mode, gf2_weq, split_e19 != 0)) {
                    sp++;
                    continue;
                }
                conflict = true;
            }
        }

        // Backtrack loop!
        if (conflict) {
            loc_bt++; bt_since_rst++;
            if (bt_since_rst >= restart_bt) {
                cur = *d_root; sp = 0; bt_since_rst = 0; loc_rst++;
                p_eq = 150u + (xorshift32(rng) % 95u);
                continue;
            }
            bool resumed = false;
            int f = pushed_here ? sp : (sp - 1);
            while (f >= 0) {
                sp = f;
                while (sm[sp].next_i < 3 && sm[sp].order[sm[sp].next_i] != 255) {
                    uint8_t br = sm[sp].order[sm[sp].next_i++];
                    cur = stk[sp];
                    int fk = (int)sm[sp].key;
                    int reg = (fk >> 10) & 1, idx = (fk >> 5) & 31, bit = fk & 31;
                    if (idx >= 15) continue;
                    Word4BP &wm = (reg == 0) ? cur.A[idx] : cur.E[idx];
                    uint32_t m = get_m4(wm, bit);
                    uint32_t want = (br == 0) ? 0x9u : ((br == 1) ? 0x4u : 0x2u);
                    uint32_t nm = m & want, clr = ~(1u << bit);
                    if (!nm) continue;
                    wm.m00 = (wm.m00 & clr) | (((nm>>0)&1u)<<bit);
                    wm.m01 = (wm.m01 & clr) | (((nm>>1)&1u)<<bit);
                    wm.m10 = (wm.m10 & clr) | (((nm>>2)&1u)<<bit);
                    wm.m11 = (wm.m11 & clr) | (((nm>>3)&1u)<<bit);
                    loc_nodes++;
                    if (!prop_c11_full(cur, wt, max_sweeps, s21_mode, gf2_weq, split_e19 != 0)) {
                        sp++;
                        resumed = true;
                        break;
                    }
                    loc_bt++; bt_since_rst++;
                }
                if (resumed) break;
                sm[sp].next_i = 0;
                f = sp - 1;
            }
            if (!resumed) {
                cur = *d_root; sp = 0; bt_since_rst = 0; loc_rst++;
            }
        }
    }
    atomicMin(d_best_open, loc_min_open);
    atomicAdd((unsigned long long*)&d_stats[0], (unsigned long long)loc_nodes);
    atomicAdd((unsigned long long*)&d_stats[1], (unsigned long long)loc_bt);
    atomicAdd((unsigned long long*)&d_stats[2], (unsigned long long)loc_rst);
}

static const char *s21_mode_name(int m) {
    switch (m) {
        case S21_OFF:      return "OFF";
        case S21_B31_NEGZ: return "b31_negZ";
        case S21_B31_POSZ: return "b31_posZ";
        case S21_B30_NEGZ: return "b30_negZ";
        case S21_B30_NOC:  return "b30_noc";
        case S21_B31_NEG6: return "b31_neg6";
        case S21_B29_POSZ:  return "b29_posZ";
        case S21_B31_HFLIP: return "b31_hflip";
        default:            return "?";
    }
}

int main(int argc, char **argv) {
    std::string spec_path, out_dir = "./gpu_dpll_leaves";
    int n_workers = 0, max_leaves = 32, max_hw_a = 52, max_hw_e = 110, max_val01 = 60, max_sweeps = 5;
    int near_open = 0, restart_bt = 200, max_steps = 4000, rounds = 10;
    int s21_mode = S21_OFF, gf2_weq = -1, split_e19 = 0;
    uint32_t seed = 42;
    bool cli_s21_set = false;
    for (int i=1;i<argc;++i) {
        std::string a=argv[i];
        auto nv=[&]()->std::string{
            if (i+1>=argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        auto parse_i = [&](const char *flag, int &dst, int lo, int hi) {
            std::string v = nv();
            if (!parse_int_strict(v, dst) || dst < lo || dst > hi) {
                std::fprintf(stderr, "Invalid integer for %s: '%s' (expected [%d..%d])\n", flag, v.c_str(), lo, hi);
                std::exit(2);
            }
        };
        if (a=="--spec") spec_path=nv(); else if (a=="--out") out_dir=nv();
        else if (a=="--workers") parse_i("--workers", n_workers, 0, 131072);
        else if (a=="--max-leaves") parse_i("--max-leaves", max_leaves, 1, 65536);
        else if (a=="--max-hw-a") parse_i("--max-hw-a", max_hw_a, 0, 512);
        else if (a=="--max-hw-e") parse_i("--max-hw-e", max_hw_e, 0, 512);
        else if (a=="--max-val01") parse_i("--max-val01", max_val01, 0, 1024);
        else if (a=="--sweeps") parse_i("--sweeps", max_sweeps, 1, 128);
        else if (a=="--near-open") parse_i("--near-open", near_open, 0, 1024);
        else if (a=="--restart-bt") parse_i("--restart-bt", restart_bt, 1, 1000000);
        else if (a=="--steps") parse_i("--steps", max_steps, 1, 10000000);
        else if (a=="--rounds") parse_i("--rounds", rounds, 1, 1000000);
        else if (a=="--seed") {
            std::string v = nv();
            if (!parse_u32_strict(v, seed)) {
                std::fprintf(stderr, "Invalid uint32 for --seed: '%s'\n", v.c_str());
                return 2;
            }
        }
        else if (a=="--s21") { s21_mode=S21_B31_NEGZ; cli_s21_set=true; }
        else if (a=="--s21-posz") { s21_mode=S21_B31_POSZ; cli_s21_set=true; }
        else if (a=="--s21-k30") { s21_mode=S21_B30_NEGZ; cli_s21_set=true; }
        else if (a=="--s21-k30-noc") { s21_mode=S21_B30_NOC; cli_s21_set=true; }
        else if (a=="--s21-neg6") { s21_mode=S21_B31_NEG6; cli_s21_set=true; }
        else if (a=="--s21-b29") { s21_mode=S21_B29_POSZ; cli_s21_set=true; }
        else if (a=="--s21-hflip") { s21_mode=S21_B31_HFLIP; cli_s21_set=true; }
        else if (a=="--s21-split-e19") split_e19=1;
        else if (a=="--gf2-weq") gf2_weq=1;
        else if (a=="--no-gf2-weq") gf2_weq=0;
        else {
            std::fprintf(stderr, "Unknown option: %s\n", a.c_str());
            return 2;
        }
    }
    if (spec_path.empty()) {
        std::fprintf(stderr, "Usage: %s --spec <file.spec> [--s21|--s21-posz|--s21-k30|--s21-k30-noc|--s21-neg6|--s21-b29|--s21-hflip] [--s21-split-e19] [--gf2-weq|--no-gf2-weq] ...\n", argv[0]);
        return 2;
    }

    size_t vfree=0, vtot=0; CUDA_CHECK(cudaMemGetInfo(&vfree, &vtot));
    if (n_workers == 0) {
        size_t per_w = (size_t)MAX_DEPTH * (sizeof(Core11C) + sizeof(StackMeta));
        size_t max_fit = (per_w > 0) ? ((size_t)(vfree * 0.65) / per_w) : 0;
        if (max_fit < 64) {
            std::fprintf(stderr, "ERROR: insufficient free GPU VRAM (%zu bytes) for worker stacks\n", vfree);
            return 2;
        }
        size_t auto_w = std::min<size_t>(max_fit, 32768);
        auto_w = (auto_w / 64) * 64;
        if (auto_w < 64) auto_w = 64;
        n_workers = (int)auto_w;
    }

    Core11C root{};
    H_SPEC_S21_TAG.clear();
    if (!load_spec_file(spec_path, root, true)) {
        std::fprintf(stderr, "Failed to open spec: %s\n", spec_path.c_str());
        return 2;
    }
    if (!H_SPEC_S21_TAG.empty()) {
        int spec_mode = parse_s21_tag(H_SPEC_S21_TAG);
        if (spec_mode >= 0) {
            if (!cli_s21_set) {
                s21_mode = spec_mode;
            } else if (s21_mode != spec_mode) {
                std::fprintf(stderr, "ERROR: spec header 'S21 %s' conflicts with CLI mode '%s'\n",
                             H_SPEC_S21_TAG.c_str(), s21_mode_name(s21_mode));
                return 2;
            }
        }
    }
    if (gf2_weq < 0) gf2_weq = (s21_mode != S21_OFF) ? 1 : 0;
    if (gf2_weq && build_host_wgrp_tables()) {
        std::printf("ROOT CONTRADICTION (WEQ GF2)!\n");
        return 20;
    }

    std::vector<uint32_t> h16_lh, h16_hl, h12_lh, h12_hl;
    bool has16=build_half_proj_tables(8,h16_lh,h16_hl), has12=build_half_proj_tables(4,h12_lh,h12_hl);
    WProjTables h_wt{has16?h16_lh.data():nullptr,has16?h16_hl.data():nullptr,has12?h12_lh.data():nullptr,has12?h12_hl.data():nullptr,has16?1:0,has12?1:0};
    if (prop_c11_full(root, h_wt, 24, s21_mode, gf2_weq, split_e19 != 0)) {
        std::printf("ROOT CONTRADICTION!\n");
        return 20;
    }
    int root_oa=0, root_oe=0, root_da=0, root_de=0;
    count_open_and_dom(root, root_oa, root_oe, root_da, root_de);

    CUDA_CHECK(cudaMemcpyToSymbol(D_NUM_WEQS, &H_NUM_WEQS, sizeof(int)));
    if (H_NUM_WEQS>0) {
        CUDA_CHECK(cudaMemcpyToSymbol(D_WEQ_WIDX, H_WEQ_WIDX, H_NUM_WEQS));
        CUDA_CHECK(cudaMemcpyToSymbol(D_WEQ_RHS,  H_WEQ_RHS,  H_NUM_WEQS));
        CUDA_CHECK(cudaMemcpyToSymbol(D_WEQ_MASK, H_WEQ_MASK, H_NUM_WEQS*sizeof(uint32_t)));
    }
    CUDA_CHECK(cudaMemcpyToSymbol(D_NUM_MDIFS, &H_NUM_MDIFS, sizeof(int)));
    if (H_NUM_MDIFS>0) {
        CUDA_CHECK(cudaMemcpyToSymbol(D_MDIF_REG, H_MDIF_REG, H_NUM_MDIFS));
        CUDA_CHECK(cudaMemcpyToSymbol(D_MDIF_IDX, H_MDIF_IDX, H_NUM_MDIFS));
        CUDA_CHECK(cudaMemcpyToSymbol(D_MDIF_VAL, H_MDIF_VAL, H_NUM_MDIFS*sizeof(uint32_t)));
    }
    CUDA_CHECK(cudaMemcpyToSymbol(D_HAS_MDIF, H_HAS_MDIF, sizeof(H_HAS_MDIF)));
    CUDA_CHECK(cudaMemcpyToSymbol(D_VAL_MDIF, H_VAL_MDIF, sizeof(H_VAL_MDIF)));
    CUDA_CHECK(cudaMemcpyToSymbol(D_WGRP_CNT, H_WGRP_CNT, sizeof(H_WGRP_CNT)));
    CUDA_CHECK(cudaMemcpyToSymbol(D_WGRP_MASK, H_WGRP_MASK, sizeof(H_WGRP_MASK)));
    CUDA_CHECK(cudaMemcpyToSymbol(D_WGRP_RHS, H_WGRP_RHS, sizeof(H_WGRP_RHS)));
    CUDA_CHECK(cudaMemcpyToSymbol(D_WGRP_OVERFLOW, &H_WGRP_OVERFLOW, sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(D_NUM_MAXHW, &H_NUM_MAXHW, sizeof(int)));
    if (H_NUM_MAXHW>0) {
        CUDA_CHECK(cudaMemcpyToSymbol(D_MAXHW_REG, H_MAXHW_REG, H_NUM_MAXHW));
        CUDA_CHECK(cudaMemcpyToSymbol(D_MAXHW_IDX, H_MAXHW_IDX, H_NUM_MAXHW));
        CUDA_CHECK(cudaMemcpyToSymbol(D_MAXHW_CAP, H_MAXHW_CAP, H_NUM_MAXHW));
    }
    CUDA_CHECK(cudaMemcpyToSymbol(D_NUM_MINHW, &H_NUM_MINHW, sizeof(int)));
    if (H_NUM_MINHW>0) {
        CUDA_CHECK(cudaMemcpyToSymbol(D_MINHW_REG, H_MINHW_REG, H_NUM_MINHW));
        CUDA_CHECK(cudaMemcpyToSymbol(D_MINHW_IDX, H_MINHW_IDX, H_NUM_MINHW));
        CUDA_CHECK(cudaMemcpyToSymbol(D_MINHW_FLR, H_MINHW_FLR, H_NUM_MINHW));
    }

    WProjTables d_wt{nullptr,nullptr,nullptr,nullptr,has16?1:0,has12?1:0};
    if (has16) {
        CUDA_CHECK(cudaMalloc(&d_wt.w16_lo2hi,65536*4)); CUDA_CHECK(cudaMalloc(&d_wt.w16_hi2lo,65536*4));
        CUDA_CHECK(cudaMemcpy(d_wt.w16_lo2hi,h16_lh.data(),65536*4,cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wt.w16_hi2lo,h16_hl.data(),65536*4,cudaMemcpyHostToDevice));
    }
    if (has12) {
        CUDA_CHECK(cudaMalloc(&d_wt.w12_lo2hi,65536*4)); CUDA_CHECK(cudaMalloc(&d_wt.w12_hi2lo,65536*4));
        CUDA_CHECK(cudaMemcpy(d_wt.w12_lo2hi,h12_lh.data(),65536*4,cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wt.w12_hi2lo,h12_hl.data(),65536*4,cudaMemcpyHostToDevice));
    }

    double vgb = (double)((size_t)n_workers * MAX_DEPTH * (sizeof(Core11C) + sizeof(StackMeta))) / 1073741824.0;
    std::printf("=== GPU VRAM DPLL-S21: %s | s21=%s gf2weq=%d split19=%d | rootOpen=%d (A=%d,E=%d) | workers=%d (%.2f GB VRAM) | WEQs=%d MDIFs=%d MAXHW=%d MINHW=%d | maxHwA=%d maxHwE=%d maxV01=%d near=%d ===\n",
                spec_path.c_str(), s21_mode_name(s21_mode), gf2_weq, split_e19, root_oa+root_oe, root_oa, root_oe,
                n_workers, vgb, H_NUM_WEQS, H_NUM_MDIFS, H_NUM_MAXHW, H_NUM_MINHW, max_hw_a, max_hw_e, max_val01, near_open);

    Core11C *d_root, *d_stacks, *d_leaves; StackMeta *d_meta;
    uint32_t *d_leaf_cnt, *d_best_open; uint64_t *d_stats;
    CUDA_CHECK(cudaMalloc(&d_root, sizeof(Core11C)));
    CUDA_CHECK(cudaMalloc(&d_stacks, (size_t)n_workers * MAX_DEPTH * sizeof(Core11C)));
    CUDA_CHECK(cudaMalloc(&d_meta,   (size_t)n_workers * MAX_DEPTH * sizeof(StackMeta)));
    CUDA_CHECK(cudaMemset(d_meta, 0, (size_t)n_workers * MAX_DEPTH * sizeof(StackMeta)));
    CUDA_CHECK(cudaMalloc(&d_leaves, (size_t)max_leaves * sizeof(Core11C)));
    CUDA_CHECK(cudaMalloc(&d_leaf_cnt, 4)); CUDA_CHECK(cudaMalloc(&d_best_open, 4));
    CUDA_CHECK(cudaMalloc(&d_stats, 3 * sizeof(uint64_t)));

    CUDA_CHECK(cudaMemcpy(d_root, &root, sizeof(Core11C), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_leaf_cnt, 0, 4));
    uint32_t big = 9999u; CUDA_CHECK(cudaMemcpy(d_best_open, &big, 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_stats, 0, 3 * sizeof(uint64_t)));

    auto t0 = std::chrono::steady_clock::now();
    for (int rnd = 1; rnd <= rounds; ++rnd) {
        int blk = 64, grd = (n_workers + blk - 1) / blk;
        kernel_dpll_workers<<<grd, blk>>>(
            d_root, d_stacks, d_meta, d_leaves, d_leaf_cnt, (uint32_t)max_leaves,
            d_best_open, d_stats, d_wt, n_workers, max_steps, restart_bt,
            max_sweeps, max_hw_a, max_hw_e, max_val01, near_open,
            s21_mode, gf2_weq, split_e19, seed + (uint32_t)rnd * 1000003u
        );
        CUDA_CHECK(cudaDeviceSynchronize());
        uint32_t hl=0, bo=9999; uint64_t st[3]={0,0,0};
        CUDA_CHECK(cudaMemcpy(&hl, d_leaf_cnt, 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&bo, d_best_open, 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(st, d_stats, 24, cudaMemcpyDeviceToHost));
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("  [rnd %2d] leaves=%3u bestOpen=%3u | nodes=%.2fM (%.2fM/s) bt=%.2fM rst=%.2fM t=%.2fs\n",
                    rnd, hl, bo, st[0]/1e6, st[0]/(sec*1e6+1e-9), st[1]/1e6, st[2]/1e6, sec);
        std::fflush(stdout);
        if (hl >= (uint32_t)max_leaves) break;
    }

    uint32_t hl=0; CUDA_CHECK(cudaMemcpy(&hl, d_leaf_cnt, 4, cudaMemcpyDeviceToHost));
    uint32_t nd = std::min(hl, (uint32_t)max_leaves);
    if (nd > 0) {
        std::vector<Core11C> leaves(nd);
        CUDA_CHECK(cudaMemcpy(leaves.data(), d_leaves, (size_t)nd * sizeof(Core11C), cudaMemcpyDeviceToHost));
        std::filesystem::create_directories(out_dir);
        for (uint32_t i=0;i<nd;++i) {
            std::string lp = out_dir + "/dpll_leaf_" + std::to_string(i+1) + ".txt";
            if (!dump_c11(leaves[i], lp)) {
                std::fprintf(stderr, "ERROR: failed to write leaf file: %s\n", lp.c_str());
                return 1;
            }
        }
        std::printf("=== DUMPED %u DPLL LEAVES (reserved=%u) to %s ===\n", nd, hl, out_dir.c_str());
    }
    return 0;
}

#endif // S21_CPU_UNIT_TEST
