// mps_fwi_blackwell.cu
// Native Zero-Spill CUDA C++17 Exact-Carry MPS-Viterbi (chi = 2, 3, 4, 5, 30)
// + Bunks (1995) Multi-Scale Seismic FWI Continuation
// + Branchless Elser RRR / Luke RAAR / Hybrid Portfolio
// + Top-1% Population Elitism / Replica Exchange
// + Exact On-GPU uint32 FIPS-180-4 Differential Violation Energy (__popc)
//
// Engineered for NVIDIA RTX PRO 6000 Blackwell (sm_120, 188 SMs, 98 GiB GDDR7)
// and bit-exact verified on local GTX 1070 Ti (sm_61).
//
// Zero-spill architecture:
//   - All O(32) Viterbi DP accumulators stay strictly in FP32 scalar registers
//     (zero dynamic local arrays -> 0 B stack frame, 0 B spill stores/loads).
//   - All 32-bit Viterbi backpointers for add2/eq3/wsched/eq1 pack directly
//     into uint32_t bitplane registers; joint3 (chi=30) uses 37.5 KB bank-free
//     SMEM per warp with outer-factored c1p=0..4 sweeps and 3-bit compressed
//     g2/g3 arg tables.
//   - 100% coalesced SoA particle layout x[rep * B + p], vbar[var * B + p]
//     with fused P_A -> RRR/RAAR in-place update and zero xB/xA/w_rep buffers.
//   - CUDA Graph replay for zero-overhead 16-iter bursts.

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

using u8  = uint8_t;
using i8  = int8_t;
using u32 = uint32_t;
using u64 = uint64_t;

static constexpr float MPS_NEG_INF = -1.0e30f;
static constexpr float MPS_VALID   = -0.5e30f;

#define CUDA_CHECK(expr)                                                                   \
    do {                                                                                   \
        cudaError_t _err = (expr);                                                         \
        if (_err != cudaSuccess) {                                                         \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n",                           \
                         #expr, __FILE__, __LINE__, cudaGetErrorString(_err));             \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

// ============================================================================
// Device Math & Exact Bit-Local Folding Primitives (Zero Local Arrays!)
// ============================================================================
__device__ __forceinline__ u32 rotr32(u32 x, int n) {
    return (x >> n) | (x << (32 - n));
}
__device__ __forceinline__ u32 S0_u32(u32 x) {
    return rotr32(x, 2) ^ rotr32(x, 13) ^ rotr32(x, 22);
}
__device__ __forceinline__ u32 S1_u32(u32 x) {
    return rotr32(x, 6) ^ rotr32(x, 11) ^ rotr32(x, 25);
}
__device__ __forceinline__ u32 s0_u32(u32 x) {
    return rotr32(x, 7) ^ rotr32(x, 18) ^ (x >> 3);
}
__device__ __forceinline__ u32 s1_u32(u32 x) {
    return rotr32(x, 17) ^ rotr32(x, 19) ^ (x >> 10);
}
__device__ __forceinline__ u32 Ch_u32(u32 e, u32 f, u32 g) {
    return (e & f) ^ ((~e) & g);
}
__device__ __forceinline__ u32 Maj_u32(u32 a, u32 b, u32 c) {
    return (a & b) ^ (a & c) ^ (b & c);
}

__device__ __forceinline__ u64 splitmix64_dev(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float u64_to_unit_f32(u64 z) {
    return (float)((u32)(z >> 40)) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float u64_to_pm1_f32(u64 z) {
    return 2.0f * u64_to_unit_f32(z) - 1.0f;
}

__device__ __forceinline__ void bit_scores(float q, i8 pin, float &s0, float &s1) {
    s0 = (pin == 1) ? MPS_NEG_INF : -q;
    s1 = (pin == 0) ? MPS_NEG_INF :  q;
}

__device__ __forceinline__ float valid_guard(float v) {
    return (v > MPS_VALID) ? v : MPS_NEG_INF;
}

__device__ __forceinline__ void load_slot_q(
    int r, i8 sgn, int bit, int p, int B,
    const float *__restrict__ x,
    const float *__restrict__ vbar,
    const int *__restrict__ rep_var,
    const float *__restrict__ base_w,
    const float *__restrict__ rep_boost_base_w,
    const int *__restrict__ rep_round_dist,
    const float *__restrict__ alpha_bit_env, // [32 * B]
    const float *__restrict__ bnd_lut,       // [9 * B]
    float &q_out
) {
    if (r < 0) {
        q_out = 0.0f;
        return;
    }
    int v = __ldg(&rep_var[r]);
    float xr  = x[(size_t)r * B + p];
    float xbr = vbar[(size_t)v * B + p];
    int d = __ldg(&rep_round_dist[r]);
    float wt = __ldg(&base_w[r])
             + __ldg(&rep_boost_base_w[r]) * alpha_bit_env[(size_t)bit * B + p] * bnd_lut[(size_t)d * B + p];
    q_out = (float)sgn * wt * (2.0f * xbr - xr);
}

__device__ __forceinline__ void apply_slot_update(
    int r, i8 sgn, u32 out_bit, int p, int B,
    float beta_p, float omb_raar_p,
    float *__restrict__ x,
    const float *__restrict__ vbar,
    const int *__restrict__ rep_var,
    float &sq_acc
) {
    if (r < 0) return;
    int v = __ldg(&rep_var[r]);
    size_t idx = (size_t)r * B + p;
    float xr  = x[idx];
    float xbr = vbar[(size_t)v * B + p];
    float raw_spin = out_bit ? 1.0f : -1.0f;
    float xar = (float)sgn * raw_spin;
    float diff = xar - xbr;
    sq_acc += diff * diff;
    x[idx] = xr + beta_p * diff - omb_raar_p * (xr - xbr);
}

// Exact bit-local Maj(a1, a2, a3) folding (zero local arrays)
__device__ __forceinline__ void best_maj_scalar(
    float q1, float q2, float q3,
    i8 p1, i8 p2, i8 p3,
    float &m0_sc, u32 &m0_bits,
    float &m1_sc, u32 &m1_bits
) {
    float f1_0, f1_1, f2_0, f2_1, f3_0, f3_1;
    bit_scores(q1, p1, f1_0, f1_1);
    bit_scores(q2, p2, f2_0, f2_1);
    bit_scores(q3, p3, f3_0, f3_1);

    // Maj = 0: (0,0,0)=0, (0,0,1)=4, (0,1,0)=2, (1,0,0)=1
    float c0 = f1_0 + f2_0 + f3_0;
    float c1 = f1_0 + f2_0 + f3_1;
    float c2 = f1_0 + f2_1 + f3_0;
    float c3 = f1_1 + f2_0 + f3_0;
    float bm = c0; u32 bb = 0u;
    if (c1 > bm) { bm = c1; bb = 4u; }
    if (c2 > bm) { bm = c2; bb = 2u; }
    if (c3 > bm) { bm = c3; bb = 1u; }
    m0_sc = valid_guard(bm);
    m0_bits = bb;

    // Maj = 1: (0,1,1)=6, (1,0,1)=5, (1,1,0)=3, (1,1,1)=7
    float d0 = f1_0 + f2_1 + f3_1;
    float d1 = f1_1 + f2_0 + f3_1;
    float d2 = f1_1 + f2_1 + f3_0;
    float d3 = f1_1 + f2_1 + f3_1;
    bm = d0; bb = 6u;
    if (d1 > bm) { bm = d1; bb = 5u; }
    if (d2 > bm) { bm = d2; bb = 3u; }
    if (d3 > bm) { bm = d3; bb = 7u; }
    m1_sc = valid_guard(bm);
    m1_bits = bb;
}

// Exact bit-local Ch(e1, e2, e3) = (e1 ? e2 : e3) folding (zero local arrays)
__device__ __forceinline__ void best_ch_scalar(
    float q1, float q2, float q3,
    i8 p1, i8 p2, i8 p3,
    float &c0_sc, u32 &c0_bits,
    float &c1_sc, u32 &c1_bits
) {
    float f1_0, f1_1, f2_0, f2_1, f3_0, f3_1;
    bit_scores(q1, p1, f1_0, f1_1);
    bit_scores(q2, p2, f2_0, f2_1);
    bit_scores(q3, p3, f3_0, f3_1);

    // Ch = 0: (0,0,0)=0, (0,1,0)=2, (1,0,0)=1, (1,0,1)=5
    float a0 = f1_0 + f2_0 + f3_0;
    float a1 = f1_0 + f2_1 + f3_0;
    float a2 = f1_1 + f2_0 + f3_0;
    float a3 = f1_1 + f2_0 + f3_1;
    float bm = a0; u32 bb = 0u;
    if (a1 > bm) { bm = a1; bb = 2u; }
    if (a2 > bm) { bm = a2; bb = 1u; }
    if (a3 > bm) { bm = a3; bb = 5u; }
    c0_sc = valid_guard(bm);
    c0_bits = bb;

    // Ch = 1: (0,0,1)=4, (0,1,1)=6, (1,1,0)=3, (1,1,1)=7
    float b0 = f1_0 + f2_0 + f3_1;
    float b1 = f1_0 + f2_1 + f3_1;
    float b2 = f1_1 + f2_1 + f3_0;
    float b3 = f1_1 + f2_1 + f3_1;
    bm = b0; bb = 4u;
    if (b1 > bm) { bm = b1; bb = 6u; }
    if (b2 > bm) { bm = b2; bb = 3u; }
    if (b3 > bm) { bm = b3; bb = 7u; }
    c1_sc = valid_guard(bm);
    c1_bits = bb;
}

// Exact bit-local 4-operand sum S = b0+b1+b2+b3 in 0..4 (zero local arrays)
__device__ __forceinline__ void sum4_scalar(
    float f0_0, float f0_1, float f1_0, float f1_1,
    float f2_0, float f2_1, float f3_0, float f3_1,
    float &ss0, float &ss1, float &ss2, float &ss3, float &ss4,
    u32 &cd1, u32 &cd2, u32 &cd3
) {
    ss0 = valid_guard(f0_0 + f1_0 + f2_0 + f3_0);
    ss4 = valid_guard(f0_1 + f1_1 + f2_1 + f3_1);

    // S = 1: codes 1(1000), 2(0100), 4(0010), 8(0001)
    {
        float v0 = f0_1 + f1_0 + f2_0 + f3_0;
        float v1 = f0_0 + f1_1 + f2_0 + f3_0;
        float v2 = f0_0 + f1_0 + f2_1 + f3_0;
        float v3 = f0_0 + f1_0 + f2_0 + f3_1;
        float bm = v0; u32 bc = 1u;
        if (v1 > bm) { bm = v1; bc = 2u; }
        if (v2 > bm) { bm = v2; bc = 4u; }
        if (v3 > bm) { bm = v3; bc = 8u; }
        ss1 = valid_guard(bm); cd1 = bc;
    }
    // S = 2: codes 3(1100), 5(1010), 9(1001), 6(0110), 10(0101), 12(0011)
    {
        float v0 = f0_1 + f1_1 + f2_0 + f3_0;
        float v1 = f0_1 + f1_0 + f2_1 + f3_0;
        float v2 = f0_1 + f1_0 + f2_0 + f3_1;
        float v3 = f0_0 + f1_1 + f2_1 + f3_0;
        float v4 = f0_0 + f1_1 + f2_0 + f3_1;
        float v5 = f0_0 + f1_0 + f2_1 + f3_1;
        float bm = v0; u32 bc = 3u;
        if (v1 > bm) { bm = v1; bc = 5u; }
        if (v2 > bm) { bm = v2; bc = 9u; }
        if (v3 > bm) { bm = v3; bc = 6u; }
        if (v4 > bm) { bm = v4; bc = 10u; }
        if (v5 > bm) { bm = v5; bc = 12u; }
        ss2 = valid_guard(bm); cd2 = bc;
    }
    // S = 3: codes 7(1110), 11(1101), 13(1011), 14(0111)
    {
        float v0 = f0_1 + f1_1 + f2_1 + f3_0;
        float v1 = f0_1 + f1_1 + f2_0 + f3_1;
        float v2 = f0_1 + f1_0 + f2_1 + f3_1;
        float v3 = f0_0 + f1_1 + f2_1 + f3_1;
        float bm = v0; u32 bc = 7u;
        if (v1 > bm) { bm = v1; bc = 11u; }
        if (v2 > bm) { bm = v2; bc = 13u; }
        if (v3 > bm) { bm = v3; bc = 14u; }
        ss3 = valid_guard(bm); cd3 = bc;
    }
}

// ============================================================================
// Kernel 0: Update per-particle Bunks (1995) Seismic FWI Envelope & Beta
//           Called once every eval_every=16 iterations!
// ============================================================================
__global__ void k_update_fwi_env(
    int B,
    const int *__restrict__ age,
    const float *__restrict__ beta_start,
    const float *__restrict__ beta_end,
    const float *__restrict__ raar_mix,
    const float *__restrict__ fwi_gain,
    const float *__restrict__ fwi_iters,
    const float *__restrict__ anneal_iters,
    float *__restrict__ alpha_bit_env, // [32 * B]
    float *__restrict__ bnd_lut,       // [9 * B]
    float *__restrict__ beta_cur,      // [B]
    float *__restrict__ omb_raar_cur   // [B] = raar_mix * (1 - beta_cur)
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= B) return;

    float cur_a = (float)age[p];
    float f_fwi = fminf(fmaxf(cur_a / fmaxf(fwi_iters[p], 1.0f), 0.0f), 1.0f);
    float alpha = fwi_gain[p] * (1.0f - f_fwi);
    float sig_b = 4.0f + 28.0f * f_fwi;
    float sig_r = 1.8f + 10.0f * f_fwi;
    float len_t = 1.2f + 12.0f * f_fwi;
    float inv_sig_b = 1.0f / sig_b;
    float inv_2sr2  = 1.0f / (2.0f * sig_r * sig_r);
    float inv_len_t = 1.0f / len_t;

    // 9 boundary-distance LUT entries (step_dist in 0..8)
    #pragma unroll
    for (int d = 0; d < 9; ++d) {
        bnd_lut[(size_t)d * B + p] = expf(-(float)d * inv_len_t);
    }

    // 32 bit-position chirped-pulse dispersion weights: R_Sigma = {0,2,6,11,13,22,25}
    for (int b = 0; b < 32; ++b) {
        float lsb = expf(-(float)b * inv_sig_b);
        int d0 = b;                    d0 = min(d0, 32 - d0);
        int d1 = abs(b - 2);           d1 = min(d1, 32 - d1);
        int d2 = abs(b - 6);           d2 = min(d2, 32 - d2);
        int d3 = abs(b - 11);          d3 = min(d3, 32 - d3);
        int d4 = abs(b - 13);          d4 = min(d4, 32 - d4);
        int d5 = abs(b - 22);          d5 = min(d5, 32 - d5);
        int d6 = abs(b - 25);          d6 = min(d6, 32 - d6);
        int dmin = min(min(min(d0, d1), min(d2, d3)), min(min(d4, d5), d6));
        float best_tap = expf(-(float)(dmin * dmin) * inv_2sr2);
        alpha_bit_env[(size_t)b * B + p] = alpha * (0.5f * lsb + 0.5f * best_tap);
    }

    float f_b = fminf(fmaxf(cur_a / fmaxf(anneal_iters[p], 1.0f), 0.0f), 1.0f);
    float bc = beta_start[p] + (beta_end[p] - beta_start[p]) * f_b;
    beta_cur[p] = bc;
    omb_raar_cur[p] = raar_mix[p] * (1.0f - bc);
}

// ============================================================================
// Kernel 1: Exact Weighted Box-Constrained Consensus P_B^W (Zero Scatter!)
//           Grid: (ceil(B/256), ceil(n_vars/4))
// ============================================================================
__global__ void __launch_bounds__(256) k_pb_consensus(
    int B, int n_vars,
    const float *__restrict__ x,
    float *__restrict__ vbar,
    const int *__restrict__ var_rep_begin,
    const int *__restrict__ var_rep_idx,
    const int *__restrict__ var_round_dist,
    const int *__restrict__ rep_bit_pos,
    const float *__restrict__ base_w,
    const float *__restrict__ rep_boost_base_w,
    const float *__restrict__ alpha_bit_env,
    const float *__restrict__ bnd_lut
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= B) return;

    int v_base = blockIdx.y * 4;
    #pragma unroll
    for (int vi = 0; vi < 4; ++vi) {
        int v = v_base + vi;
        if (v >= n_vars) break;
        int beg = __ldg(&var_rep_begin[v]);
        int end = __ldg(&var_rep_begin[v + 1]);
        if (beg == end) {
            vbar[(size_t)v * B + p] = 0.0f;
            continue;
        }
        int d = __ldg(&var_round_dist[v]);
        float bnd = bnd_lut[(size_t)d * B + p];
        float num = 0.0f;
        float den = 0.0f;
        for (int k = beg; k < end; ++k) {
            int r = __ldg(&var_rep_idx[k]);
            int bit = __ldg(&rep_bit_pos[r]);
            float w = __ldg(&base_w[r])
                    + __ldg(&rep_boost_base_w[r]) * alpha_bit_env[(size_t)bit * B + p] * bnd;
            num += w * x[(size_t)r * B + p];
            den += w;
        }
        float mean = (den > 0.0f) ? (num / den) : 0.0f;
        mean = fminf(1.0f, fmaxf(-1.0f, mean));
        vbar[(size_t)v * B + p] = mean;
    }
}

// ============================================================================
// Kernel 2: Exact SmallGate Projection (XOR3 S0/S1/s0/s1 + MASK4BP) + Update
//           Grid: (ceil(B/256), ceil(n_sg/8))
// ============================================================================
__global__ void __launch_bounds__(256) k_small_gates(
    int B, int n_sg,
    float *__restrict__ x,
    const float *__restrict__ vbar,
    const int *__restrict__ rep_var,
    const int *__restrict__ rep_bit_pos,
    const int *__restrict__ rep_round_dist,
    const float *__restrict__ base_w,
    const float *__restrict__ rep_boost_base_w,
    const float *__restrict__ alpha_bit_env,
    const float *__restrict__ bnd_lut,
    const float *__restrict__ beta_cur,
    const float *__restrict__ omb_raar_cur,
    const u8 *__restrict__ sg_arity,
    const u8 *__restrict__ sg_n_valid,
    const int *__restrict__ sg_rep_idx,    // [n_sg * 4]
    const u8 *__restrict__ sg_valid_bits,  // [n_sg * 8]
    float *__restrict__ d_sq_diff          // optional (nullptr when not measuring)
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= B) return;

    float beta_p = beta_cur[p];
    float omb_raar_p = omb_raar_cur[p];
    float sq_acc = 0.0f;

    int g_base = blockIdx.y * 8;
    for (int gi = 0; gi < 8; ++gi) {
        int g = g_base + gi;
        if (g >= n_sg) break;

        int ar = (int)__ldg(&sg_arity[g]);
        int nv = (int)__ldg(&sg_n_valid[g]);
        int r0 = __ldg(&sg_rep_idx[g * 4 + 0]);
        int r1 = (ar > 1) ? __ldg(&sg_rep_idx[g * 4 + 1]) : -1;
        int r2 = (ar > 2) ? __ldg(&sg_rep_idx[g * 4 + 2]) : -1;
        int r3 = (ar > 3) ? __ldg(&sg_rep_idx[g * 4 + 3]) : -1;

        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        int bit = __ldg(&rep_bit_pos[r0]);
        float ab = alpha_bit_env[(size_t)bit * B + p];

        auto load_sg = [&](int r) -> float {
            int v = __ldg(&rep_var[r]);
            int d = __ldg(&rep_round_dist[r]);
            float xr = x[(size_t)r * B + p];
            float xbr = vbar[(size_t)v * B + p];
            float wt = __ldg(&base_w[r]) + __ldg(&rep_boost_base_w[r]) * ab * bnd_lut[(size_t)d * B + p];
            return wt * (2.0f * xbr - xr);
        };
        q0 = load_sg(r0);
        if (ar > 1) q1 = load_sg(r1);
        if (ar > 2) q2 = load_sg(r2);
        if (ar > 3) q3 = load_sg(r3);

        float best_dot = MPS_NEG_INF;
        u8 best_bm = __ldg(&sg_valid_bits[g * 8 + 0]);
        for (int vi = 0; vi < nv; ++vi) {
            u8 bm = __ldg(&sg_valid_bits[g * 8 + vi]);
            float dot = (bm & 1u) ? q0 : -q0;
            if (ar > 1) dot += (bm & 2u) ? q1 : -q1;
            if (ar > 2) dot += (bm & 4u) ? q2 : -q2;
            if (ar > 3) dot += (bm & 8u) ? q3 : -q3;
            if (dot > best_dot) {
                best_dot = dot;
                best_bm = bm;
            }
        }

        apply_slot_update(r0, 1, (best_bm >> 0) & 1u, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        if (ar > 1) apply_slot_update(r1, 1, (best_bm >> 1) & 1u, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        if (ar > 2) apply_slot_update(r2, 1, (best_bm >> 2) & 1u, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        if (ar > 3) apply_slot_update(r3, 1, (best_bm >> 3) & 1u, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
    }
    if (d_sq_diff) atomicAdd(&d_sq_diff[p], sq_acc);
}

// ============================================================================
// Kernel 3: Exact O(32) MPS_ADD2 (chi = 2): a + b === z (mod 2^32)
//           Zero local arrays -> 6 uint32_t backpointer regs -> 0 B spill!
// ============================================================================
__global__ void __launch_bounds__(256) k_mps_add2(
    int B,
    float *__restrict__ x,
    const float *__restrict__ vbar,
    const int *__restrict__ rep_var,
    const int *__restrict__ rep_round_dist,
    const float *__restrict__ base_w,
    const float *__restrict__ rep_boost_base_w,
    const float *__restrict__ alpha_bit_env,
    const float *__restrict__ bnd_lut,
    const float *__restrict__ beta_cur,
    const float *__restrict__ omb_raar_cur,
    const int *__restrict__ f_rep, // [n_add2 * 3 * 32]
    const i8 *__restrict__ f_sgn,
    const i8 *__restrict__ f_pin,
    float *__restrict__ d_sq_diff
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= B) return;
    int f = blockIdx.y;
    int base_off = f * 3 * 32;

    float dp0 = 0.0f, dp1 = MPS_NEG_INF;
    u32 bp0_cin = 0u, bp0_a = 0u, bp0_b = 0u;
    u32 bp1_cin = 0u, bp1_a = 0u, bp1_b = 0u;

    for (int bit = 0; bit < 32; ++bit) {
        float qa, qb, qz;
        int ra = __ldg(&f_rep[base_off + 0 * 32 + bit]);
        int rb = __ldg(&f_rep[base_off + 1 * 32 + bit]);
        int rz = __ldg(&f_rep[base_off + 2 * 32 + bit]);
        load_slot_q(ra, __ldg(&f_sgn[base_off + 0 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, qa);
        load_slot_q(rb, __ldg(&f_sgn[base_off + 1 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, qb);
        load_slot_q(rz, __ldg(&f_sgn[base_off + 2 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, qz);

        float fa0, fa1, fb0, fb1, fz0, fz1;
        bit_scores(qa, __ldg(&f_pin[base_off + 0 * 32 + bit]), fa0, fa1);
        bit_scores(qb, __ldg(&f_pin[base_off + 1 * 32 + bit]), fb0, fb1);
        bit_scores(qz, __ldg(&f_pin[base_off + 2 * 32 + bit]), fz0, fz1);

        // S = a + b in {0, 1, 2}
        float s0 = valid_guard(fa0 + fb0);
        float c10 = fa0 + fb1;
        float c11 = fa1 + fb0;
        u32 s1_a = (c11 > c10) ? 1u : 0u;
        u32 s1_b = 1u - s1_a;
        float s1 = valid_guard(fmaxf(c10, c11));
        float s2 = valid_guard(fa1 + fb1);

        // cout = 0: (cin=0,S=0,z=0), (cin=0,S=1,z=1), (cin=1,S=0,z=1)
        float dn0 = MPS_NEG_INF;
        u32 c0_cin = 0u, c0_a = 0u, c0_b = 0u;
        {
            float v = dp0 + s0 + fz0;
            if (v > dn0) { dn0 = v; c0_cin = 0u; c0_a = 0u; c0_b = 0u; }
            v = dp0 + s1 + fz1;
            if (v > dn0) { dn0 = v; c0_cin = 0u; c0_a = s1_a; c0_b = s1_b; }
            v = dp1 + s0 + fz1;
            if (v > dn0) { dn0 = v; c0_cin = 1u; c0_a = 0u; c0_b = 0u; }
        }
        // cout = 1: (cin=0,S=2,z=0), (cin=1,S=1,z=0), (cin=1,S=2,z=1)
        float dn1 = MPS_NEG_INF;
        u32 c1_cin = 0u, c1_a = 0u, c1_b = 0u;
        {
            float v = dp0 + s2 + fz0;
            if (v > dn1) { dn1 = v; c1_cin = 0u; c1_a = 1u; c1_b = 1u; }
            v = dp1 + s1 + fz0;
            if (v > dn1) { dn1 = v; c1_cin = 1u; c1_a = s1_a; c1_b = s1_b; }
            v = dp1 + s2 + fz1;
            if (v > dn1) { dn1 = v; c1_cin = 1u; c1_a = 1u; c1_b = 1u; }
        }
        dp0 = valid_guard(dn0);
        dp1 = valid_guard(dn1);
        bp0_cin |= (c0_cin << bit); bp0_a |= (c0_a << bit); bp0_b |= (c0_b << bit);
        bp1_cin |= (c1_cin << bit); bp1_a |= (c1_a << bit); bp1_b |= (c1_b << bit);
    }

    float beta_p = beta_cur[p];
    float omb_raar_p = omb_raar_cur[p];
    float sq_acc = 0.0f;

    u32 c = (dp1 > dp0) ? 1u : 0u;
    for (int bit = 31; bit >= 0; --bit) {
        u32 prev_c = ((c ? bp1_cin : bp0_cin) >> bit) & 1u;
        u32 oa     = ((c ? bp1_a   : bp0_a)   >> bit) & 1u;
        u32 ob     = ((c ? bp1_b   : bp0_b)   >> bit) & 1u;
        u32 oz     = (prev_c ^ oa ^ ob) & 1u;

        apply_slot_update(__ldg(&f_rep[base_off + 0 * 32 + bit]), __ldg(&f_sgn[base_off + 0 * 32 + bit]), oa, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        apply_slot_update(__ldg(&f_rep[base_off + 1 * 32 + bit]), __ldg(&f_sgn[base_off + 1 * 32 + bit]), ob, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        apply_slot_update(__ldg(&f_rep[base_off + 2 * 32 + bit]), __ldg(&f_sgn[base_off + 2 * 32 + bit]), oz, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        c = prev_c;
    }
    if (d_sq_diff) atomicAdd(&d_sq_diff[p], sq_acc);
}

// ============================================================================
// Kernel 4: Exact O(32) MPS_EQ3 (chi = 3): T1 + S0 + Maj(A1, A2, A3) === A0
//           Slots: 0=T1, 1=S0, 2=A1, 3=A2, 4=A3, 5=A0
//           Zero local arrays -> 21 uint32_t backpointer regs -> 0 B spill!
// ============================================================================
__global__ void __launch_bounds__(256) k_mps_eq3(
    int B,
    float *__restrict__ x,
    const float *__restrict__ vbar,
    const int *__restrict__ rep_var,
    const int *__restrict__ rep_round_dist,
    const float *__restrict__ base_w,
    const float *__restrict__ rep_boost_base_w,
    const float *__restrict__ alpha_bit_env,
    const float *__restrict__ bnd_lut,
    const float *__restrict__ beta_cur,
    const float *__restrict__ omb_raar_cur,
    const int *__restrict__ f_rep, // [n_eq3 * 6 * 32]
    const i8 *__restrict__ f_sgn,
    const i8 *__restrict__ f_pin,
    float *__restrict__ d_sq_diff
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= B) return;
    int f = blockIdx.y;
    int base_off = f * 6 * 32;

    float dp0 = 0.0f, dp1 = MPS_NEG_INF, dp2 = MPS_NEG_INF;
    u32 m0_a1 = 0u, m0_a2 = 0u, m0_a3 = 0u;
    u32 m1_a1 = 0u, m1_a2 = 0u, m1_a3 = 0u;
    // Per cout in {0,1,2}: cin_lo, cin_hi, t1, s0, m
    u32 b0_c0 = 0u, b0_c1 = 0u, b0_t1 = 0u, b0_s0 = 0u, b0_m = 0u;
    u32 b1_c0 = 0u, b1_c1 = 0u, b1_t1 = 0u, b1_s0 = 0u, b1_m = 0u;
    u32 b2_c0 = 0u, b2_c1 = 0u, b2_t1 = 0u, b2_s0 = 0u, b2_m = 0u;

    for (int bit = 0; bit < 32; ++bit) {
        float qt1, qs0, qa1, qa2, qa3, qa0;
        load_slot_q(__ldg(&f_rep[base_off + 0 * 32 + bit]), __ldg(&f_sgn[base_off + 0 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, qt1);
        load_slot_q(__ldg(&f_rep[base_off + 1 * 32 + bit]), __ldg(&f_sgn[base_off + 1 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, qs0);
        load_slot_q(__ldg(&f_rep[base_off + 2 * 32 + bit]), __ldg(&f_sgn[base_off + 2 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, qa1);
        load_slot_q(__ldg(&f_rep[base_off + 3 * 32 + bit]), __ldg(&f_sgn[base_off + 3 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, qa2);
        load_slot_q(__ldg(&f_rep[base_off + 4 * 32 + bit]), __ldg(&f_sgn[base_off + 4 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, qa3);
        load_slot_q(__ldg(&f_rep[base_off + 5 * 32 + bit]), __ldg(&f_sgn[base_off + 5 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, qa0);

        float m0_sc, m1_sc; u32 mb0, mb1;
        best_maj_scalar(qa1, qa2, qa3,
                        __ldg(&f_pin[base_off + 2 * 32 + bit]),
                        __ldg(&f_pin[base_off + 3 * 32 + bit]),
                        __ldg(&f_pin[base_off + 4 * 32 + bit]),
                        m0_sc, mb0, m1_sc, mb1);
        m0_a1 |= ((mb0 & 1u) << bit); m0_a2 |= (((mb0 >> 1) & 1u) << bit); m0_a3 |= (((mb0 >> 2) & 1u) << bit);
        m1_a1 |= ((mb1 & 1u) << bit); m1_a2 |= (((mb1 >> 1) & 1u) << bit); m1_a3 |= (((mb1 >> 2) & 1u) << bit);

        float ft0, ft1, fs0, fs1, fa0, fa1;
        bit_scores(qt1, __ldg(&f_pin[base_off + 0 * 32 + bit]), ft0, ft1);
        bit_scores(qs0, __ldg(&f_pin[base_off + 1 * 32 + bit]), fs0, fs1);
        bit_scores(qa0, __ldg(&f_pin[base_off + 5 * 32 + bit]), fa0, fa1);

        // Collapse U = t1 + s0 + m in 0..3; code = t1 | (s0<<1) | (m<<2)
        float u0 = valid_guard(ft0 + fs0 + m0_sc);
        float u3 = valid_guard(ft1 + fs1 + m1_sc);
        float u1; u32 cd1;
        {
            float v0 = ft1 + fs0 + m0_sc; // 1
            float v1 = ft0 + fs1 + m0_sc; // 2
            float v2 = ft0 + fs0 + m1_sc; // 4
            float bm = v0; u32 bc = 1u;
            if (v1 > bm) { bm = v1; bc = 2u; }
            if (v2 > bm) { bm = v2; bc = 4u; }
            u1 = valid_guard(bm); cd1 = bc;
        }
        float u2; u32 cd2;
        {
            float v0 = ft1 + fs1 + m0_sc; // 3
            float v1 = ft1 + fs0 + m1_sc; // 5
            float v2 = ft0 + fs1 + m1_sc; // 6
            float bm = v0; u32 bc = 3u;
            if (v1 > bm) { bm = v1; bc = 5u; }
            if (v2 > bm) { bm = v2; bc = 6u; }
            u2 = valid_guard(bm); cd2 = bc;
        }

        // cout = 0: tot in {0, 1} -> (0,0,a0=0), (0,1,a0=1), (1,0,a0=1)
        float dn0 = MPS_NEG_INF; u32 k0_cin = 0u, k0_cd = 0u;
        {
            float v = dp0 + u0 + fa0; if (v > dn0) { dn0 = v; k0_cin = 0u; k0_cd = 0u; }
            v = dp0 + u1 + fa1;       if (v > dn0) { dn0 = v; k0_cin = 0u; k0_cd = cd1; }
            v = dp1 + u0 + fa1;       if (v > dn0) { dn0 = v; k0_cin = 1u; k0_cd = 0u; }
        }
        // cout = 1: tot in {2, 3} -> (0,2,0),(0,3,1),(1,1,0),(1,2,1),(2,0,0),(2,1,1)
        float dn1 = MPS_NEG_INF; u32 k1_cin = 0u, k1_cd = 0u;
        {
            float v = dp0 + u2 + fa0; if (v > dn1) { dn1 = v; k1_cin = 0u; k1_cd = cd2; }
            v = dp0 + u3 + fa1;       if (v > dn1) { dn1 = v; k1_cin = 0u; k1_cd = 7u; }
            v = dp1 + u1 + fa0;       if (v > dn1) { dn1 = v; k1_cin = 1u; k1_cd = cd1; }
            v = dp1 + u2 + fa1;       if (v > dn1) { dn1 = v; k1_cin = 1u; k1_cd = cd2; }
            v = dp2 + u0 + fa0;       if (v > dn1) { dn1 = v; k1_cin = 2u; k1_cd = 0u; }
            v = dp2 + u1 + fa1;       if (v > dn1) { dn1 = v; k1_cin = 2u; k1_cd = cd1; }
        }
        // cout = 2: tot in {4, 5} -> (1,3,0),(2,2,0),(2,3,1)
        float dn2 = MPS_NEG_INF; u32 k2_cin = 1u, k2_cd = 7u;
        {
            float v = dp1 + u3 + fa0; if (v > dn2) { dn2 = v; k2_cin = 1u; k2_cd = 7u; }
            v = dp2 + u2 + fa0;       if (v > dn2) { dn2 = v; k2_cin = 2u; k2_cd = cd2; }
            v = dp2 + u3 + fa1;       if (v > dn2) { dn2 = v; k2_cin = 2u; k2_cd = 7u; }
        }

        dp0 = valid_guard(dn0); dp1 = valid_guard(dn1); dp2 = valid_guard(dn2);
        b0_c0 |= ((k0_cin & 1u) << bit); b0_c1 |= (((k0_cin >> 1) & 1u) << bit);
        b0_t1 |= ((k0_cd & 1u) << bit);  b0_s0 |= (((k0_cd >> 1) & 1u) << bit); b0_m |= (((k0_cd >> 2) & 1u) << bit);
        b1_c0 |= ((k1_cin & 1u) << bit); b1_c1 |= (((k1_cin >> 1) & 1u) << bit);
        b1_t1 |= ((k1_cd & 1u) << bit);  b1_s0 |= (((k1_cd >> 1) & 1u) << bit); b1_m |= (((k1_cd >> 2) & 1u) << bit);
        b2_c0 |= ((k2_cin & 1u) << bit); b2_c1 |= (((k2_cin >> 1) & 1u) << bit);
        b2_t1 |= ((k2_cd & 1u) << bit);  b2_s0 |= (((k2_cd >> 1) & 1u) << bit); b2_m |= (((k2_cd >> 2) & 1u) << bit);
    }

    float beta_p = beta_cur[p];
    float omb_raar_p = omb_raar_cur[p];
    float sq_acc = 0.0f;

    u32 c = 0u;
    float best_dp = dp0;
    if (dp1 > best_dp) { best_dp = dp1; c = 1u; }
    if (dp2 > best_dp) { c = 2u; }

    for (int bit = 31; bit >= 0; --bit) {
        u32 prev_c, ot1, os0, om;
        if (c == 0u) {
            prev_c = ((b0_c0 >> bit) & 1u) | (((b0_c1 >> bit) & 1u) << 1);
            ot1 = (b0_t1 >> bit) & 1u; os0 = (b0_s0 >> bit) & 1u; om = (b0_m >> bit) & 1u;
        } else if (c == 1u) {
            prev_c = ((b1_c0 >> bit) & 1u) | (((b1_c1 >> bit) & 1u) << 1);
            ot1 = (b1_t1 >> bit) & 1u; os0 = (b1_s0 >> bit) & 1u; om = (b1_m >> bit) & 1u;
        } else {
            prev_c = ((b2_c0 >> bit) & 1u) | (((b2_c1 >> bit) & 1u) << 1);
            ot1 = (b2_t1 >> bit) & 1u; os0 = (b2_s0 >> bit) & 1u; om = (b2_m >> bit) & 1u;
        }
        u32 oa0 = (prev_c + ot1 + os0 + om) & 1u;
        u32 oa1 = ((om ? m1_a1 : m0_a1) >> bit) & 1u;
        u32 oa2 = ((om ? m1_a2 : m0_a2) >> bit) & 1u;
        u32 oa3 = ((om ? m1_a3 : m0_a3) >> bit) & 1u;

        apply_slot_update(__ldg(&f_rep[base_off + 0 * 32 + bit]), __ldg(&f_sgn[base_off + 0 * 32 + bit]), ot1, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        apply_slot_update(__ldg(&f_rep[base_off + 1 * 32 + bit]), __ldg(&f_sgn[base_off + 1 * 32 + bit]), os0, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        apply_slot_update(__ldg(&f_rep[base_off + 2 * 32 + bit]), __ldg(&f_sgn[base_off + 2 * 32 + bit]), oa1, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        apply_slot_update(__ldg(&f_rep[base_off + 3 * 32 + bit]), __ldg(&f_sgn[base_off + 3 * 32 + bit]), oa2, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        apply_slot_update(__ldg(&f_rep[base_off + 4 * 32 + bit]), __ldg(&f_sgn[base_off + 4 * 32 + bit]), oa3, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        apply_slot_update(__ldg(&f_rep[base_off + 5 * 32 + bit]), __ldg(&f_sgn[base_off + 5 * 32 + bit]), oa0, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        c = prev_c;
    }
    if (d_sq_diff) atomicAdd(&d_sq_diff[p], sq_acc);
}

// ============================================================================
// Kernel 5: Exact O(32) MPS_WSCHED (chi = 4): W16 + s0 + W7 + s1 === W0
//           Slots: 0=W16, 1=s0, 2=W7, 3=s1, 4=W0
//           Zero local arrays -> 24 uint32_t backpointer regs -> 0 B spill!
// ============================================================================
__global__ void __launch_bounds__(256) k_mps_wsched(
    int B,
    float *__restrict__ x,
    const float *__restrict__ vbar,
    const int *__restrict__ rep_var,
    const int *__restrict__ rep_round_dist,
    const float *__restrict__ base_w,
    const float *__restrict__ rep_boost_base_w,
    const float *__restrict__ alpha_bit_env,
    const float *__restrict__ bnd_lut,
    const float *__restrict__ beta_cur,
    const float *__restrict__ omb_raar_cur,
    const int *__restrict__ f_rep, // [n_wsched * 5 * 32]
    const i8 *__restrict__ f_sgn,
    const i8 *__restrict__ f_pin,
    float *__restrict__ d_sq_diff
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= B) return;
    int f = blockIdx.y;
    int base_off = f * 5 * 32;

    float dp0 = 0.0f, dp1 = MPS_NEG_INF, dp2 = MPS_NEG_INF, dp3 = MPS_NEG_INF;
    u32 s1_0 = 0u, s1_1 = 0u, s1_2 = 0u, s1_3 = 0u;
    u32 s2_0 = 0u, s2_1 = 0u, s2_2 = 0u, s2_3 = 0u;
    u32 s3_0 = 0u, s3_1 = 0u, s3_2 = 0u, s3_3 = 0u;
    // Per cout in {0..3}: cin_lo, cin_hi, w0
    u32 b0_c0 = 0u, b0_c1 = 0u, b0_z = 0u;
    u32 b1_c0 = 0u, b1_c1 = 0u, b1_z = 0u;
    u32 b2_c0 = 0u, b2_c1 = 0u, b2_z = 0u;
    u32 b3_c0 = 0u, b3_c1 = 0u, b3_z = 0u;

    for (int bit = 0; bit < 32; ++bit) {
        float q0, q1, q2, q3, q4;
        load_slot_q(__ldg(&f_rep[base_off + 0 * 32 + bit]), __ldg(&f_sgn[base_off + 0 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, q0);
        load_slot_q(__ldg(&f_rep[base_off + 1 * 32 + bit]), __ldg(&f_sgn[base_off + 1 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, q1);
        load_slot_q(__ldg(&f_rep[base_off + 2 * 32 + bit]), __ldg(&f_sgn[base_off + 2 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, q2);
        load_slot_q(__ldg(&f_rep[base_off + 3 * 32 + bit]), __ldg(&f_sgn[base_off + 3 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, q3);
        load_slot_q(__ldg(&f_rep[base_off + 4 * 32 + bit]), __ldg(&f_sgn[base_off + 4 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, q4);

        float f0_0, f0_1, f1_0, f1_1, f2_0, f2_1, f3_0, f3_1, fz0, fz1;
        bit_scores(q0, __ldg(&f_pin[base_off + 0 * 32 + bit]), f0_0, f0_1);
        bit_scores(q1, __ldg(&f_pin[base_off + 1 * 32 + bit]), f1_0, f1_1);
        bit_scores(q2, __ldg(&f_pin[base_off + 2 * 32 + bit]), f2_0, f2_1);
        bit_scores(q3, __ldg(&f_pin[base_off + 3 * 32 + bit]), f3_0, f3_1);
        bit_scores(q4, __ldg(&f_pin[base_off + 4 * 32 + bit]), fz0, fz1);

        float ss0, ss1, ss2, ss3, ss4; u32 cd1, cd2, cd3;
        sum4_scalar(f0_0, f0_1, f1_0, f1_1, f2_0, f2_1, f3_0, f3_1, ss0, ss1, ss2, ss3, ss4, cd1, cd2, cd3);

        s1_0 |= ((cd1 & 1u) << bit); s1_1 |= (((cd1 >> 1) & 1u) << bit); s1_2 |= (((cd1 >> 2) & 1u) << bit); s1_3 |= (((cd1 >> 3) & 1u) << bit);
        s2_0 |= ((cd2 & 1u) << bit); s2_1 |= (((cd2 >> 1) & 1u) << bit); s2_2 |= (((cd2 >> 2) & 1u) << bit); s2_3 |= (((cd2 >> 3) & 1u) << bit);
        s3_0 |= ((cd3 & 1u) << bit); s3_1 |= (((cd3 >> 1) & 1u) << bit); s3_2 |= (((cd3 >> 2) & 1u) << bit); s3_3 |= (((cd3 >> 3) & 1u) << bit);

        // cout = 0: tot in {0, 1}
        float dn0 = MPS_NEG_INF; u32 k0_c = 0u, k0_z = 0u;
        {
            float v = dp0 + ss0 + fz0; if (v > dn0) { dn0 = v; k0_c = 0u; k0_z = 0u; }
            v = dp0 + ss1 + fz1;       if (v > dn0) { dn0 = v; k0_c = 0u; k0_z = 1u; }
            v = dp1 + ss0 + fz1;       if (v > dn0) { dn0 = v; k0_c = 1u; k0_z = 1u; }
        }
        // cout = 1: tot in {2, 3}
        float dn1 = MPS_NEG_INF; u32 k1_c = 0u, k1_z = 0u;
        {
            float v = dp0 + ss2 + fz0; if (v > dn1) { dn1 = v; k1_c = 0u; k1_z = 0u; }
            v = dp0 + ss3 + fz1;       if (v > dn1) { dn1 = v; k1_c = 0u; k1_z = 1u; }
            v = dp1 + ss1 + fz0;       if (v > dn1) { dn1 = v; k1_c = 1u; k1_z = 0u; }
            v = dp1 + ss2 + fz1;       if (v > dn1) { dn1 = v; k1_c = 1u; k1_z = 1u; }
            v = dp2 + ss0 + fz0;       if (v > dn1) { dn1 = v; k1_c = 2u; k1_z = 0u; }
            v = dp2 + ss1 + fz1;       if (v > dn1) { dn1 = v; k1_c = 2u; k1_z = 1u; }
            v = dp3 + ss0 + fz1;       if (v > dn1) { dn1 = v; k1_c = 3u; k1_z = 1u; }
        }
        // cout = 2: tot in {4, 5}
        float dn2 = MPS_NEG_INF; u32 k2_c = 0u, k2_z = 0u;
        {
            float v = dp0 + ss4 + fz0; if (v > dn2) { dn2 = v; k2_c = 0u; k2_z = 0u; }
            v = dp1 + ss3 + fz0;       if (v > dn2) { dn2 = v; k2_c = 1u; k2_z = 0u; }
            v = dp1 + ss4 + fz1;       if (v > dn2) { dn2 = v; k2_c = 1u; k2_z = 1u; }
            v = dp2 + ss2 + fz0;       if (v > dn2) { dn2 = v; k2_c = 2u; k2_z = 0u; }
            v = dp2 + ss3 + fz1;       if (v > dn2) { dn2 = v; k2_c = 2u; k2_z = 1u; }
            v = dp3 + ss1 + fz0;       if (v > dn2) { dn2 = v; k2_c = 3u; k2_z = 0u; }
            v = dp3 + ss2 + fz1;       if (v > dn2) { dn2 = v; k2_c = 3u; k2_z = 1u; }
        }
        // cout = 3: tot in {6, 7}
        float dn3 = MPS_NEG_INF; u32 k3_c = 2u, k3_z = 0u;
        {
            float v = dp2 + ss4 + fz0; if (v > dn3) { dn3 = v; k3_c = 2u; k3_z = 0u; }
            v = dp3 + ss3 + fz0;       if (v > dn3) { dn3 = v; k3_c = 3u; k3_z = 0u; }
            v = dp3 + ss4 + fz1;       if (v > dn3) { dn3 = v; k3_c = 3u; k3_z = 1u; }
        }

        dp0 = valid_guard(dn0); dp1 = valid_guard(dn1); dp2 = valid_guard(dn2); dp3 = valid_guard(dn3);
        b0_c0 |= ((k0_c & 1u) << bit); b0_c1 |= (((k0_c >> 1) & 1u) << bit); b0_z |= (k0_z << bit);
        b1_c0 |= ((k1_c & 1u) << bit); b1_c1 |= (((k1_c >> 1) & 1u) << bit); b1_z |= (k1_z << bit);
        b2_c0 |= ((k2_c & 1u) << bit); b2_c1 |= (((k2_c >> 1) & 1u) << bit); b2_z |= (k2_z << bit);
        b3_c0 |= ((k3_c & 1u) << bit); b3_c1 |= (((k3_c >> 1) & 1u) << bit); b3_z |= (k3_z << bit);
    }

    float beta_p = beta_cur[p];
    float omb_raar_p = omb_raar_cur[p];
    float sq_acc = 0.0f;

    u32 c = 0u; float best_dp = dp0;
    if (dp1 > best_dp) { best_dp = dp1; c = 1u; }
    if (dp2 > best_dp) { best_dp = dp2; c = 2u; }
    if (dp3 > best_dp) { c = 3u; }

    for (int bit = 31; bit >= 0; --bit) {
        u32 prev_c, oz;
        if (c == 0u)      { prev_c = ((b0_c0 >> bit) & 1u) | (((b0_c1 >> bit) & 1u) << 1); oz = (b0_z >> bit) & 1u; }
        else if (c == 1u) { prev_c = ((b1_c0 >> bit) & 1u) | (((b1_c1 >> bit) & 1u) << 1); oz = (b1_z >> bit) & 1u; }
        else if (c == 2u) { prev_c = ((b2_c0 >> bit) & 1u) | (((b2_c1 >> bit) & 1u) << 1); oz = (b2_z >> bit) & 1u; }
        else              { prev_c = ((b3_c0 >> bit) & 1u) | (((b3_c1 >> bit) & 1u) << 1); oz = (b3_z >> bit) & 1u; }

        int S = (int)(2u * c + oz) - (int)prev_c;
        u32 o0, o1, o2, o3;
        if (S <= 0)      { o0 = 0u; o1 = 0u; o2 = 0u; o3 = 0u; }
        else if (S == 1) { o0 = (s1_0 >> bit) & 1u; o1 = (s1_1 >> bit) & 1u; o2 = (s1_2 >> bit) & 1u; o3 = (s1_3 >> bit) & 1u; }
        else if (S == 2) { o0 = (s2_0 >> bit) & 1u; o1 = (s2_1 >> bit) & 1u; o2 = (s2_2 >> bit) & 1u; o3 = (s2_3 >> bit) & 1u; }
        else if (S == 3) { o0 = (s3_0 >> bit) & 1u; o1 = (s3_1 >> bit) & 1u; o2 = (s3_2 >> bit) & 1u; o3 = (s3_3 >> bit) & 1u; }
        else             { o0 = 1u; o1 = 1u; o2 = 1u; o3 = 1u; }

        apply_slot_update(__ldg(&f_rep[base_off + 0 * 32 + bit]), __ldg(&f_sgn[base_off + 0 * 32 + bit]), o0, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        apply_slot_update(__ldg(&f_rep[base_off + 1 * 32 + bit]), __ldg(&f_sgn[base_off + 1 * 32 + bit]), o1, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        apply_slot_update(__ldg(&f_rep[base_off + 2 * 32 + bit]), __ldg(&f_sgn[base_off + 2 * 32 + bit]), o2, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        apply_slot_update(__ldg(&f_rep[base_off + 3 * 32 + bit]), __ldg(&f_sgn[base_off + 3 * 32 + bit]), o3, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        apply_slot_update(__ldg(&f_rep[base_off + 4 * 32 + bit]), __ldg(&f_sgn[base_off + 4 * 32 + bit]), oz, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        c = prev_c;
    }
    if (d_sq_diff) atomicAdd(&d_sq_diff[p], sq_acc);
}

// ============================================================================
// Kernel 6: Exact O(32) MPS_EQ1 (chi = 5):
//           E4 + S1 + Ch(E1, E2, E3) + W + K_const === T1 (mod 2^32)
//           Slots: 0=E4, 1=S1, 2=E1, 3=E2, 4=E3, 5=W, 6=T1
//           Zero local arrays -> 33 uint32_t backpointer regs -> 0 B spill!
// ============================================================================
__device__ __forceinline__ void eq1_cand(
    float dp_c, float s_val, float ft1_v, u32 cin_v, u32 t1_v,
    float &best_dn, u32 &best_cin, u32 &best_t1
) {
    float v = dp_c + s_val + ft1_v;
    if (v > best_dn) {
        best_dn = v;
        best_cin = cin_v;
        best_t1 = t1_v;
    }
}

__global__ void __launch_bounds__(256, 2) k_mps_eq1(
    int B,
    float *__restrict__ x,
    const float *__restrict__ vbar,
    const int *__restrict__ rep_var,
    const int *__restrict__ rep_round_dist,
    const float *__restrict__ base_w,
    const float *__restrict__ rep_boost_base_w,
    const float *__restrict__ alpha_bit_env,
    const float *__restrict__ bnd_lut,
    const float *__restrict__ beta_cur,
    const float *__restrict__ omb_raar_cur,
    const int *__restrict__ f_rep, // [n_eq1 * 7 * 32]
    const i8 *__restrict__ f_sgn,
    const i8 *__restrict__ f_pin,
    const u32 *__restrict__ f_K,   // [n_eq1]
    float *__restrict__ d_sq_diff
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= B) return;
    int f = blockIdx.y;
    int base_off = f * 7 * 32;
    u32 K_const = __ldg(&f_K[f]);

    float dp0 = 0.0f, dp1 = MPS_NEG_INF, dp2 = MPS_NEG_INF, dp3 = MPS_NEG_INF, dp4 = MPS_NEG_INF;

    // 6 regs for Ch(E1, E2, E3)
    u32 c0_e1 = 0u, c0_e2 = 0u, c0_e3 = 0u;
    u32 c1_e1 = 0u, c1_e2 = 0u, c1_e3 = 0u;
    // 12 regs for S in {1, 2, 3}
    u32 s1_0 = 0u, s1_1 = 0u, s1_2 = 0u, s1_3 = 0u;
    u32 s2_0 = 0u, s2_1 = 0u, s2_2 = 0u, s2_3 = 0u;
    u32 s3_0 = 0u, s3_1 = 0u, s3_2 = 0u, s3_3 = 0u;
    // 15 regs for compressed (cin, t1) across cout in {0..4}:
    //   cout=0: cin in {0,1} (1b) + t1 (1b) = 2 regs
    //   cout=1: cin in {0..3} (2b) + t1 (1b) = 3 regs
    //   cout=2: cin in {0..4} (3b) + t1 (1b) = 4 regs
    //   cout=3: cin in {0..4} (3b) + t1 (1b) = 4 regs
    //   cout=4: cin in {3,4} (1b: cin==4) + t1 (1b) = 2 regs
    u32 b0_c0 = 0u, b0_t1 = 0u;
    u32 b1_c0 = 0u, b1_c1 = 0u, b1_t1 = 0u;
    u32 b2_c0 = 0u, b2_c1 = 0u, b2_c2 = 0u, b2_t1 = 0u;
    u32 b3_c0 = 0u, b3_c1 = 0u, b3_c2 = 0u, b3_t1 = 0u;
    u32 b4_c4 = 0u, b4_t1 = 0u;

    for (int bit = 0; bit < 32; ++bit) {
        u32 kb = (K_const >> bit) & 1u;

        float qe4, qs1, qe1, qe2, qe3, qw, qt1;
        load_slot_q(__ldg(&f_rep[base_off + 0 * 32 + bit]), __ldg(&f_sgn[base_off + 0 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, qe4);
        load_slot_q(__ldg(&f_rep[base_off + 1 * 32 + bit]), __ldg(&f_sgn[base_off + 1 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, qs1);
        load_slot_q(__ldg(&f_rep[base_off + 2 * 32 + bit]), __ldg(&f_sgn[base_off + 2 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, qe1);
        load_slot_q(__ldg(&f_rep[base_off + 3 * 32 + bit]), __ldg(&f_sgn[base_off + 3 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, qe2);
        load_slot_q(__ldg(&f_rep[base_off + 4 * 32 + bit]), __ldg(&f_sgn[base_off + 4 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, qe3);
        load_slot_q(__ldg(&f_rep[base_off + 5 * 32 + bit]), __ldg(&f_sgn[base_off + 5 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, qw);
        load_slot_q(__ldg(&f_rep[base_off + 6 * 32 + bit]), __ldg(&f_sgn[base_off + 6 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, qt1);

        float ch0_sc, ch1_sc; u32 cb0, cb1;
        best_ch_scalar(qe1, qe2, qe3,
                       __ldg(&f_pin[base_off + 2 * 32 + bit]),
                       __ldg(&f_pin[base_off + 3 * 32 + bit]),
                       __ldg(&f_pin[base_off + 4 * 32 + bit]),
                       ch0_sc, cb0, ch1_sc, cb1);
        c0_e1 |= ((cb0 & 1u) << bit); c0_e2 |= (((cb0 >> 1) & 1u) << bit); c0_e3 |= (((cb0 >> 2) & 1u) << bit);
        c1_e1 |= ((cb1 & 1u) << bit); c1_e2 |= (((cb1 >> 1) & 1u) << bit); c1_e3 |= (((cb1 >> 2) & 1u) << bit);

        float fe4_0, fe4_1, fs1_0, fs1_1, fw_0, fw_1, ft1_0, ft1_1;
        bit_scores(qe4, __ldg(&f_pin[base_off + 0 * 32 + bit]), fe4_0, fe4_1);
        bit_scores(qs1, __ldg(&f_pin[base_off + 1 * 32 + bit]), fs1_0, fs1_1);
        bit_scores(qw,  __ldg(&f_pin[base_off + 5 * 32 + bit]), fw_0,  fw_1);
        bit_scores(qt1, __ldg(&f_pin[base_off + 6 * 32 + bit]), ft1_0, ft1_1);

        float ss0, ss1, ss2, ss3, ss4; u32 cd1, cd2, cd3;
        sum4_scalar(fe4_0, fe4_1, fs1_0, fs1_1, ch0_sc, ch1_sc, fw_0, fw_1, ss0, ss1, ss2, ss3, ss4, cd1, cd2, cd3);

        s1_0 |= ((cd1 & 1u) << bit); s1_1 |= (((cd1 >> 1) & 1u) << bit); s1_2 |= (((cd1 >> 2) & 1u) << bit); s1_3 |= (((cd1 >> 3) & 1u) << bit);
        s2_0 |= ((cd2 & 1u) << bit); s2_1 |= (((cd2 >> 1) & 1u) << bit); s2_2 |= (((cd2 >> 2) & 1u) << bit); s2_3 |= (((cd2 >> 3) & 1u) << bit);
        s3_0 |= ((cd3 & 1u) << bit); s3_1 |= (((cd3 >> 1) & 1u) << bit); s3_2 |= (((cd3 >> 2) & 1u) << bit); s3_3 |= (((cd3 >> 3) & 1u) << bit);

        // Pre-shifted sum scores for B = 2*cout + t1 - cin: S = B - kb
        float sb0 = kb ? MPS_NEG_INF : ss0;
        float sb1 = kb ? ss0 : ss1;
        float sb2 = kb ? ss1 : ss2;
        float sb3 = kb ? ss2 : ss3;
        float sb4 = kb ? ss3 : ss4;
        float sb5 = kb ? ss4 : MPS_NEG_INF;

        // cout = 0: B = t1 - cin in {0, 1}
        float dn0 = MPS_NEG_INF; u32 k0_c = 0u, k0_t = 0u;
        eq1_cand(dp0, sb0, ft1_0, 0u, 0u, dn0, k0_c, k0_t);
        eq1_cand(dp0, sb1, ft1_1, 0u, 1u, dn0, k0_c, k0_t);
        eq1_cand(dp1, sb0, ft1_1, 1u, 1u, dn0, k0_c, k0_t);

        // cout = 1: B = 2 + t1 - cin in {0..3}
        float dn1 = MPS_NEG_INF; u32 k1_c = 0u, k1_t = 0u;
        eq1_cand(dp0, sb2, ft1_0, 0u, 0u, dn1, k1_c, k1_t);
        eq1_cand(dp0, sb3, ft1_1, 0u, 1u, dn1, k1_c, k1_t);
        eq1_cand(dp1, sb1, ft1_0, 1u, 0u, dn1, k1_c, k1_t);
        eq1_cand(dp1, sb2, ft1_1, 1u, 1u, dn1, k1_c, k1_t);
        eq1_cand(dp2, sb0, ft1_0, 2u, 0u, dn1, k1_c, k1_t);
        eq1_cand(dp2, sb1, ft1_1, 2u, 1u, dn1, k1_c, k1_t);
        eq1_cand(dp3, sb0, ft1_1, 3u, 1u, dn1, k1_c, k1_t);

        // cout = 2: B = 4 + t1 - cin in {0..5}
        float dn2 = MPS_NEG_INF; u32 k2_c = 0u, k2_t = 0u;
        eq1_cand(dp0, sb4, ft1_0, 0u, 0u, dn2, k2_c, k2_t);
        eq1_cand(dp0, sb5, ft1_1, 0u, 1u, dn2, k2_c, k2_t);
        eq1_cand(dp1, sb3, ft1_0, 1u, 0u, dn2, k2_c, k2_t);
        eq1_cand(dp1, sb4, ft1_1, 1u, 1u, dn2, k2_c, k2_t);
        eq1_cand(dp2, sb2, ft1_0, 2u, 0u, dn2, k2_c, k2_t);
        eq1_cand(dp2, sb3, ft1_1, 2u, 1u, dn2, k2_c, k2_t);
        eq1_cand(dp3, sb1, ft1_0, 3u, 0u, dn2, k2_c, k2_t);
        eq1_cand(dp3, sb2, ft1_1, 3u, 1u, dn2, k2_c, k2_t);
        eq1_cand(dp4, sb0, ft1_0, 4u, 0u, dn2, k2_c, k2_t);
        eq1_cand(dp4, sb1, ft1_1, 4u, 1u, dn2, k2_c, k2_t);

        // cout = 3: B = 6 + t1 - cin in {2..5}
        float dn3 = MPS_NEG_INF; u32 k3_c = 1u, k3_t = 0u;
        eq1_cand(dp1, sb5, ft1_0, 1u, 0u, dn3, k3_c, k3_t);
        eq1_cand(dp2, sb4, ft1_0, 2u, 0u, dn3, k3_c, k3_t);
        eq1_cand(dp2, sb5, ft1_1, 2u, 1u, dn3, k3_c, k3_t);
        eq1_cand(dp3, sb3, ft1_0, 3u, 0u, dn3, k3_c, k3_t);
        eq1_cand(dp3, sb4, ft1_1, 3u, 1u, dn3, k3_c, k3_t);
        eq1_cand(dp4, sb2, ft1_0, 4u, 0u, dn3, k3_c, k3_t);
        eq1_cand(dp4, sb3, ft1_1, 4u, 1u, dn3, k3_c, k3_t);

        // cout = 4: B = 8 + t1 - cin in {4, 5}
        float dn4 = MPS_NEG_INF; u32 k4_c = 3u, k4_t = 0u;
        eq1_cand(dp3, sb5, ft1_0, 3u, 0u, dn4, k4_c, k4_t);
        eq1_cand(dp4, sb4, ft1_0, 4u, 0u, dn4, k4_c, k4_t);
        eq1_cand(dp4, sb5, ft1_1, 4u, 1u, dn4, k4_c, k4_t);

        dp0 = valid_guard(dn0); dp1 = valid_guard(dn1); dp2 = valid_guard(dn2);
        dp3 = valid_guard(dn3); dp4 = valid_guard(dn4);

        b0_c0 |= ((k0_c & 1u) << bit); b0_t1 |= (k0_t << bit);
        b1_c0 |= ((k1_c & 1u) << bit); b1_c1 |= (((k1_c >> 1) & 1u) << bit); b1_t1 |= (k1_t << bit);
        b2_c0 |= ((k2_c & 1u) << bit); b2_c1 |= (((k2_c >> 1) & 1u) << bit); b2_c2 |= (((k2_c >> 2) & 1u) << bit); b2_t1 |= (k2_t << bit);
        b3_c0 |= ((k3_c & 1u) << bit); b3_c1 |= (((k3_c >> 1) & 1u) << bit); b3_c2 |= (((k3_c >> 2) & 1u) << bit); b3_t1 |= (k3_t << bit);
        b4_c4 |= ((k4_c == 4u ? 1u : 0u) << bit); b4_t1 |= (k4_t << bit);
    }

    float beta_p = beta_cur[p];
    float omb_raar_p = omb_raar_cur[p];
    float sq_acc = 0.0f;

    u32 c = 0u; float best_dp = dp0;
    if (dp1 > best_dp) { best_dp = dp1; c = 1u; }
    if (dp2 > best_dp) { best_dp = dp2; c = 2u; }
    if (dp3 > best_dp) { best_dp = dp3; c = 3u; }
    if (dp4 > best_dp) { c = 4u; }

    for (int bit = 31; bit >= 0; --bit) {
        u32 kb = (K_const >> bit) & 1u;
        u32 prev_c, ot1;
        if (c == 0u) {
            prev_c = (b0_c0 >> bit) & 1u;
            ot1    = (b0_t1 >> bit) & 1u;
        } else if (c == 1u) {
            prev_c = ((b1_c0 >> bit) & 1u) | (((b1_c1 >> bit) & 1u) << 1);
            ot1    = (b1_t1 >> bit) & 1u;
        } else if (c == 2u) {
            prev_c = ((b2_c0 >> bit) & 1u) | (((b2_c1 >> bit) & 1u) << 1) | (((b2_c2 >> bit) & 1u) << 2);
            ot1    = (b2_t1 >> bit) & 1u;
        } else if (c == 3u) {
            prev_c = ((b3_c0 >> bit) & 1u) | (((b3_c1 >> bit) & 1u) << 1) | (((b3_c2 >> bit) & 1u) << 2);
            ot1    = (b3_t1 >> bit) & 1u;
        } else {
            prev_c = 3u + ((b4_c4 >> bit) & 1u);
            ot1    = (b4_t1 >> bit) & 1u;
        }

        int S = (int)(2u * c + ot1) - (int)prev_c - (int)kb;
        u32 oe4, os1, och, ow;
        if (S <= 0)      { oe4 = 0u; os1 = 0u; och = 0u; ow = 0u; }
        else if (S == 1) { oe4 = (s1_0 >> bit) & 1u; os1 = (s1_1 >> bit) & 1u; och = (s1_2 >> bit) & 1u; ow = (s1_3 >> bit) & 1u; }
        else if (S == 2) { oe4 = (s2_0 >> bit) & 1u; os1 = (s2_1 >> bit) & 1u; och = (s2_2 >> bit) & 1u; ow = (s2_3 >> bit) & 1u; }
        else if (S == 3) { oe4 = (s3_0 >> bit) & 1u; os1 = (s3_1 >> bit) & 1u; och = (s3_2 >> bit) & 1u; ow = (s3_3 >> bit) & 1u; }
        else             { oe4 = 1u; os1 = 1u; och = 1u; ow = 1u; }

        u32 oe1 = ((och ? c1_e1 : c0_e1) >> bit) & 1u;
        u32 oe2 = ((och ? c1_e2 : c0_e2) >> bit) & 1u;
        u32 oe3 = ((och ? c1_e3 : c0_e3) >> bit) & 1u;

        apply_slot_update(__ldg(&f_rep[base_off + 0 * 32 + bit]), __ldg(&f_sgn[base_off + 0 * 32 + bit]), oe4, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        apply_slot_update(__ldg(&f_rep[base_off + 1 * 32 + bit]), __ldg(&f_sgn[base_off + 1 * 32 + bit]), os1, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        apply_slot_update(__ldg(&f_rep[base_off + 2 * 32 + bit]), __ldg(&f_sgn[base_off + 2 * 32 + bit]), oe1, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        apply_slot_update(__ldg(&f_rep[base_off + 3 * 32 + bit]), __ldg(&f_sgn[base_off + 3 * 32 + bit]), oe2, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        apply_slot_update(__ldg(&f_rep[base_off + 4 * 32 + bit]), __ldg(&f_sgn[base_off + 4 * 32 + bit]), oe3, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        apply_slot_update(__ldg(&f_rep[base_off + 5 * 32 + bit]), __ldg(&f_sgn[base_off + 5 * 32 + bit]), ow,  p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        apply_slot_update(__ldg(&f_rep[base_off + 6 * 32 + bit]), __ldg(&f_sgn[base_off + 6 * 32 + bit]), ot1, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        c = prev_c;
    }
    if (d_sq_diff) atomicAdd(&d_sq_diff[p], sq_acc);
}

// ============================================================================
// Kernel 7: Exact O(32) Factored Max-Plus MPS_JOINT3 (chi = 30 = 5x2x3)
//           Simultaneous Eq1 + Eq2 + Eq3 + Ch + Maj (eliminates unconstrained T1!)
//           Slots: 0..4=E4..E0, 5..9=A4..A0, 10=W, 11=S1, 12=S0, 13=T1
//           blockDim.x = 32 (1 coalesced warp), dynamic SMEM = 38,400 bytes -> 0 B spill!
// ============================================================================
__global__ void __launch_bounds__(32) k_mps_joint3(
    int B,
    float *__restrict__ x,
    const float *__restrict__ vbar,
    const int *__restrict__ rep_var,
    const int *__restrict__ rep_round_dist,
    const float *__restrict__ base_w,
    const float *__restrict__ rep_boost_base_w,
    const float *__restrict__ alpha_bit_env,
    const float *__restrict__ bnd_lut,
    const float *__restrict__ beta_cur,
    const float *__restrict__ omb_raar_cur,
    const int *__restrict__ f_rep, // [n_joint3 * 14 * 32]
    const i8 *__restrict__ f_sgn,
    const i8 *__restrict__ f_pin,
    const u32 *__restrict__ f_K,   // [n_joint3]
    float *__restrict__ d_sq_diff
) {
    extern __shared__ u8 smem_raw[];
    float *dp_cur = reinterpret_cast<float *>(smem_raw);             // 30 * 32 floats (3840 B)
    float *dp_nxt = dp_cur + 30 * 32;                                // 30 * 32 floats (3840 B)
    u8    *bp_pak = reinterpret_cast<u8 *>(dp_nxt + 30 * 32);        // 32 * 30 * 32 B (30720 B)

    int lane = threadIdx.x;
    int p = blockIdx.x * 32 + lane;
    if (p >= B) return;
    int f = blockIdx.y;
    int base_off = f * 14 * 32;
    u32 K_const = __ldg(&f_K[f]);

    dp_cur[0 * 32 + lane] = 0.0f;
    for (int st = 1; st < 30; ++st) dp_cur[st * 32 + lane] = MPS_NEG_INF;

    // 30 uint32_t bitplane backpointer registers for bit-local recovery
    u32 c0_e1 = 0u, c0_e2 = 0u, c0_e3 = 0u, c1_e1 = 0u, c1_e2 = 0u, c1_e3 = 0u;
    u32 m0_a1 = 0u, m0_a2 = 0u, m0_a3 = 0u, m1_a1 = 0u, m1_a2 = 0u, m1_a3 = 0u;
    u32 s1_0 = 0u, s1_1 = 0u, s1_2 = 0u, s1_3 = 0u;
    u32 s2_0 = 0u, s2_1 = 0u, s2_2 = 0u, s2_3 = 0u;
    u32 s3_0 = 0u, s3_1 = 0u, s3_2 = 0u, s3_3 = 0u;
    u32 u1_s0 = 0u;
    u32 g2_d0_e0 = 0u;
    u32 g3_d0_a0 = 0u, g3_d1_a0 = 0u;

    for (int bit = 0; bit < 32; ++bit) {
        int kb = (int)((K_const >> bit) & 1u);

        // Load all 14 slot reflected fields
        float qE4, qE3, qE2, qE1, qE0, qA4, qA3, qA2, qA1, qA0, qW, qS1, qS0, qT1;
        load_slot_q(__ldg(&f_rep[base_off +  0 * 32 + bit]), __ldg(&f_sgn[base_off +  0 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, qE4);
        load_slot_q(__ldg(&f_rep[base_off +  1 * 32 + bit]), __ldg(&f_sgn[base_off +  1 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, qE3);
        load_slot_q(__ldg(&f_rep[base_off +  2 * 32 + bit]), __ldg(&f_sgn[base_off +  2 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, qE2);
        load_slot_q(__ldg(&f_rep[base_off +  3 * 32 + bit]), __ldg(&f_sgn[base_off +  3 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, qE1);
        load_slot_q(__ldg(&f_rep[base_off +  4 * 32 + bit]), __ldg(&f_sgn[base_off +  4 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, qE0);
        load_slot_q(__ldg(&f_rep[base_off +  5 * 32 + bit]), __ldg(&f_sgn[base_off +  5 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, qA4);
        load_slot_q(__ldg(&f_rep[base_off +  6 * 32 + bit]), __ldg(&f_sgn[base_off +  6 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, qA3);
        load_slot_q(__ldg(&f_rep[base_off +  7 * 32 + bit]), __ldg(&f_sgn[base_off +  7 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, qA2);
        load_slot_q(__ldg(&f_rep[base_off +  8 * 32 + bit]), __ldg(&f_sgn[base_off +  8 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, qA1);
        load_slot_q(__ldg(&f_rep[base_off +  9 * 32 + bit]), __ldg(&f_sgn[base_off +  9 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, qA0);
        load_slot_q(__ldg(&f_rep[base_off + 10 * 32 + bit]), __ldg(&f_sgn[base_off + 10 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, qW);
        load_slot_q(__ldg(&f_rep[base_off + 11 * 32 + bit]), __ldg(&f_sgn[base_off + 11 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, qS1);
        load_slot_q(__ldg(&f_rep[base_off + 12 * 32 + bit]), __ldg(&f_sgn[base_off + 12 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, qS0);
        load_slot_q(__ldg(&f_rep[base_off + 13 * 32 + bit]), __ldg(&f_sgn[base_off + 13 * 32 + bit]), bit, p, B, x, vbar, rep_var, base_w, rep_boost_base_w, rep_round_dist, alpha_bit_env, bnd_lut, qT1);

        // 1. Fold Ch(E1,E2,E3) and S = E4 + S1 + Ch + W
        float ch0_sc, ch1_sc; u32 cb0, cb1;
        best_ch_scalar(qE1, qE2, qE3,
                       __ldg(&f_pin[base_off + 3 * 32 + bit]),
                       __ldg(&f_pin[base_off + 2 * 32 + bit]),
                       __ldg(&f_pin[base_off + 1 * 32 + bit]),
                       ch0_sc, cb0, ch1_sc, cb1);
        c0_e1 |= ((cb0 & 1u) << bit); c0_e2 |= (((cb0 >> 1) & 1u) << bit); c0_e3 |= (((cb0 >> 2) & 1u) << bit);
        c1_e1 |= ((cb1 & 1u) << bit); c1_e2 |= (((cb1 >> 1) & 1u) << bit); c1_e3 |= (((cb1 >> 2) & 1u) << bit);

        float fE4_0, fE4_1, fS1_0, fS1_1, fW_0, fW_1;
        bit_scores(qE4, __ldg(&f_pin[base_off +  0 * 32 + bit]), fE4_0, fE4_1);
        bit_scores(qS1, __ldg(&f_pin[base_off + 11 * 32 + bit]), fS1_0, fS1_1);
        bit_scores(qW,  __ldg(&f_pin[base_off + 10 * 32 + bit]), fW_0,  fW_1);

        float ss0, ss1, ss2, ss3, ss4; u32 cd1, cd2, cd3;
        sum4_scalar(fE4_0, fE4_1, fS1_0, fS1_1, ch0_sc, ch1_sc, fW_0, fW_1, ss0, ss1, ss2, ss3, ss4, cd1, cd2, cd3);
        s1_0 |= ((cd1 & 1u) << bit); s1_1 |= (((cd1 >> 1) & 1u) << bit); s1_2 |= (((cd1 >> 2) & 1u) << bit); s1_3 |= (((cd1 >> 3) & 1u) << bit);
        s2_0 |= ((cd2 & 1u) << bit); s2_1 |= (((cd2 >> 1) & 1u) << bit); s2_2 |= (((cd2 >> 2) & 1u) << bit); s2_3 |= (((cd2 >> 3) & 1u) << bit);
        s3_0 |= ((cd3 & 1u) << bit); s3_1 |= (((cd3 >> 1) & 1u) << bit); s3_2 |= (((cd3 >> 2) & 1u) << bit); s3_3 |= (((cd3 >> 3) & 1u) << bit);

        // 2. Fold Maj(A1,A2,A3) and U = S0 + Maj in {0, 1, 2}
        float mj0_sc, mj1_sc; u32 mb0, mb1;
        best_maj_scalar(qA1, qA2, qA3,
                        __ldg(&f_pin[base_off + 8 * 32 + bit]),
                        __ldg(&f_pin[base_off + 7 * 32 + bit]),
                        __ldg(&f_pin[base_off + 6 * 32 + bit]),
                        mj0_sc, mb0, mj1_sc, mb1);
        m0_a1 |= ((mb0 & 1u) << bit); m0_a2 |= (((mb0 >> 1) & 1u) << bit); m0_a3 |= (((mb0 >> 2) & 1u) << bit);
        m1_a1 |= ((mb1 & 1u) << bit); m1_a2 |= (((mb1 >> 1) & 1u) << bit); m1_a3 |= (((mb1 >> 2) & 1u) << bit);

        float fS0_0, fS0_1, fA4_0, fA4_1, fE0_0, fE0_1, fA0_0, fA0_1, fT1_0, fT1_1;
        bit_scores(qS0, __ldg(&f_pin[base_off + 12 * 32 + bit]), fS0_0, fS0_1);
        bit_scores(qA4, __ldg(&f_pin[base_off +  5 * 32 + bit]), fA4_0, fA4_1);
        bit_scores(qE0, __ldg(&f_pin[base_off +  4 * 32 + bit]), fE0_0, fE0_1);
        bit_scores(qA0, __ldg(&f_pin[base_off +  9 * 32 + bit]), fA0_0, fA0_1);
        bit_scores(qT1, __ldg(&f_pin[base_off + 13 * 32 + bit]), fT1_0, fT1_1);

        float us0 = valid_guard(fS0_0 + mj0_sc);
        float u1a = fS0_0 + mj1_sc;
        float u1b = fS0_1 + mj0_sc;
        u32 u1_pick_s0 = (u1b > u1a) ? 1u : 0u;
        float us1 = valid_guard(fmaxf(u1a, u1b));
        float us2 = valid_guard(fS0_1 + mj1_sc);
        u1_s0 |= (u1_pick_s0 << bit);

        // Compressed g2 scores by d2 = a4 - e0 = 2*c2p - c2 - t1 in {-1, 0, +1}
        float g2_m1 = valid_guard(fA4_0 + fE0_1);
        float g2_p1 = valid_guard(fA4_1 + fE0_0);
        float g2_0a = fA4_0 + fE0_0;
        float g2_0b = fA4_1 + fE0_1;
        u32 g2_pick = (g2_0b > g2_0a) ? 1u : 0u;
        float g2_0  = valid_guard(fmaxf(g2_0a, g2_0b));
        g2_d0_e0 |= (g2_pick << bit);

        // Compressed g3 scores by d3 = U - a0 = 2*c3p - c3 - t1 in {-1, 0, 1, 2}
        float g3_m1 = valid_guard(us0 + fA0_1);
        float g3_p2 = valid_guard(us2 + fA0_0);
        float g3_0a = us0 + fA0_0;
        float g3_0b = us1 + fA0_1;
        u32 g3_0pick = (g3_0b > g3_0a) ? 1u : 0u;
        float g3_0  = valid_guard(fmaxf(g3_0a, g3_0b));
        g3_d0_a0 |= (g3_0pick << bit);

        float g3_1a = us1 + fA0_0;
        float g3_1b = us2 + fA0_1;
        u32 g3_1pick = (g3_1b > g3_1a) ? 1u : 0u;
        float g3_1  = valid_guard(fmaxf(g3_1a, g3_1b));
        g3_d1_a0 |= (g3_1pick << bit);

        for (int st = 0; st < 30; ++st) {
            dp_nxt[st * 32 + lane] = MPS_NEG_INF;
            bp_pak[(bit * 30 + st) * 32 + lane] = 0u;
        }

        // Factored 3-sweep max-plus contraction: outer loop over (t1, c1p) -> ZERO 30-element scratch arrays!
        i8 kT1 = __ldg(&f_pin[base_off + 13 * 32 + bit]);
        for (int t1 = 0; t1 <= 1; ++t1) {
            if (kT1 >= 0 && kT1 != t1) continue;
            float t1_bias = t1 ? fT1_1 : fT1_0;
            // g2(c2, c2p) for this t1:
            float g2_00 = (t1 == 0) ? g2_0  : g2_m1;
            float g2_01 = (t1 == 0) ? MPS_NEG_INF : g2_p1;
            float g2_10 = (t1 == 0) ? g2_m1 : MPS_NEG_INF;
            float g2_11 = (t1 == 0) ? g2_p1 : g2_0;
            // g3(c3, c3p) for this t1: d3 = 2*c3p - c3 - t1
            auto get_g3 = [&](int c3, int c3p) -> float {
                int d3 = (c3p << 1) - c3 - t1;
                if (d3 == -1) return g3_m1;
                if (d3 ==  0) return g3_0;
                if (d3 ==  1) return g3_1;
                if (d3 ==  2) return g3_p2;
                return MPS_NEG_INF;
            };
            auto get_s = [&](int S) -> float {
                if (S == 0) return ss0;
                if (S == 1) return ss1;
                if (S == 2) return ss2;
                if (S == 3) return ss3;
                if (S == 4) return ss4;
                return MPS_NEG_INF;
            };

            for (int c1p = 0; c1p < 5; ++c1p) {
                // Precompute g1_c[c1] = s_sc[2*c1p + t1 - c1 - kb]
                float g1_0 = get_s((c1p << 1) + t1 - 0 - kb);
                float g1_1 = get_s((c1p << 1) + t1 - 1 - kb);
                float g1_2 = get_s((c1p << 1) + t1 - 2 - kb);
                float g1_3 = get_s((c1p << 1) + t1 - 3 - kb);
                float g1_4 = get_s((c1p << 1) + t1 - 4 - kb);

                // Sweep 1 for this c1p: 6 scalars A(c2, c3) & arg1(c2, c3)
                auto sweep1 = [&](int c23, float &out_v, u32 &out_a1) {
                    float bm = MPS_NEG_INF; u32 ba = 0u;
                    float v;
                    if (g1_0 > MPS_VALID) { v = dp_cur[(0 * 6 + c23) * 32 + lane] + g1_0; if (v > bm) { bm = v; ba = 0u; } }
                    if (g1_1 > MPS_VALID) { v = dp_cur[(1 * 6 + c23) * 32 + lane] + g1_1; if (v > bm) { bm = v; ba = 1u; } }
                    if (g1_2 > MPS_VALID) { v = dp_cur[(2 * 6 + c23) * 32 + lane] + g1_2; if (v > bm) { bm = v; ba = 2u; } }
                    if (g1_3 > MPS_VALID) { v = dp_cur[(3 * 6 + c23) * 32 + lane] + g1_3; if (v > bm) { bm = v; ba = 3u; } }
                    if (g1_4 > MPS_VALID) { v = dp_cur[(4 * 6 + c23) * 32 + lane] + g1_4; if (v > bm) { bm = v; ba = 4u; } }
                    out_v = valid_guard(bm); out_a1 = ba;
                };
                float a00, a01, a02, a10, a11, a12;
                u32   p00, p01, p02, p10, p11, p12;
                sweep1(0, a00, p00); sweep1(1, a01, p01); sweep1(2, a02, p02);
                sweep1(3, a10, p10); sweep1(4, a11, p11); sweep1(5, a12, p12);

                // Sweep 2 for this c1p: 6 scalars B(c2p, c3) & arg2(c2p, c3)
                auto sweep2 = [&](float av0, float av1, float gw0, float gw1, float &out_v, u32 &out_a2) {
                    float v0 = (gw0 > MPS_VALID) ? (av0 + gw0) : MPS_NEG_INF;
                    float v1 = (gw1 > MPS_VALID) ? (av1 + gw1) : MPS_NEG_INF;
                    if (v1 > v0) { out_v = valid_guard(v1); out_a2 = 1u; }
                    else         { out_v = valid_guard(v0); out_a2 = 0u; }
                };
                float b00, b01, b02, b10, b11, b12;
                u32   q00, q01, q02, q10, q11, q12;
                sweep2(a00, a10, g2_00, g2_10, b00, q00);
                sweep2(a01, a11, g2_00, g2_10, b01, q01);
                sweep2(a02, a12, g2_00, g2_10, b02, q02);
                sweep2(a00, a10, g2_01, g2_11, b10, q10);
                sweep2(a01, a11, g2_01, g2_11, b11, q11);
                sweep2(a02, a12, g2_01, g2_11, b12, q12);

                // Sweep 3 for this c1p: update dp_nxt[c1p*6 + c2p*3 + c3p]
                auto sweep3_c2p = [&](int c2p, float bv0, float bv1, float bv2, u32 qv0, u32 qv1, u32 qv2) {
                    for (int c3p = 0; c3p < 3; ++c3p) {
                        float w0 = get_g3(0, c3p), w1 = get_g3(1, c3p), w2 = get_g3(2, c3p);
                        float bm = MPS_NEG_INF; u32 a3 = 0u;
                        float v;
                        if (w0 > MPS_VALID) { v = bv0 + w0; if (v > bm) { bm = v; a3 = 0u; } }
                        if (w1 > MPS_VALID) { v = bv1 + w1; if (v > bm) { bm = v; a3 = 1u; } }
                        if (w2 > MPS_VALID) { v = bv2 + w2; if (v > bm) { bm = v; a3 = 2u; } }
                        if (bm > MPS_VALID) {
                            float tot = bm + t1_bias;
                            int st_out = c1p * 6 + c2p * 3 + c3p;
                            if (tot > dp_nxt[st_out * 32 + lane]) {
                                dp_nxt[st_out * 32 + lane] = tot;
                                u32 a2 = (a3 == 0u) ? qv0 : ((a3 == 1u) ? qv1 : qv2);
                                u32 a1;
                                if (a2 == 0u) a1 = (a3 == 0u) ? p00 : ((a3 == 1u) ? p01 : p02);
                                else          a1 = (a3 == 0u) ? p10 : ((a3 == 1u) ? p11 : p12);
                                u32 prev_st = a1 * 6u + a2 * 3u + a3;
                                bp_pak[(bit * 30 + st_out) * 32 + lane] = (u8)(prev_st | ((u32)t1 << 5));
                            }
                        }
                    }
                };
                sweep3_c2p(0, b00, b01, b02, q00, q01, q02);
                sweep3_c2p(1, b10, b11, b12, q10, q11, q12);
            }
        }

        for (int st = 0; st < 30; ++st) {
            dp_cur[st * 32 + lane] = valid_guard(dp_nxt[st * 32 + lane]);
        }
    }

    int st = 0;
    float best_dp = dp_cur[0 * 32 + lane];
    for (int i = 1; i < 30; ++i) {
        float v = dp_cur[i * 32 + lane];
        if (v > best_dp) { best_dp = v; st = i; }
    }

    float beta_p = beta_cur[p];
    float omb_raar_p = omb_raar_cur[p];
    float sq_acc = 0.0f;

    for (int bit = 31; bit >= 0; --bit) {
        int kb = (int)((K_const >> bit) & 1u);
        u8 pak = bp_pak[(bit * 30 + st) * 32 + lane];
        int prev = (int)(pak & 31u);
        u32 ot1  = (u32)((pak >> 5) & 1u);

        int c1p = st / 6, remp = st % 6; int c2p = remp / 3, c3p = remp % 3;
        int c1  = prev / 6, rem = prev % 6; int c2  = rem / 3,  c3  = rem % 3;

        // Recover Eq1
        int S = (c1p << 1) + (int)ot1 - c1 - kb;
        u32 oe4, os1, och, ow;
        if (S <= 0)      { oe4 = 0u; os1 = 0u; och = 0u; ow = 0u; }
        else if (S == 1) { oe4 = (s1_0 >> bit) & 1u; os1 = (s1_1 >> bit) & 1u; och = (s1_2 >> bit) & 1u; ow = (s1_3 >> bit) & 1u; }
        else if (S == 2) { oe4 = (s2_0 >> bit) & 1u; os1 = (s2_1 >> bit) & 1u; och = (s2_2 >> bit) & 1u; ow = (s2_3 >> bit) & 1u; }
        else if (S == 3) { oe4 = (s3_0 >> bit) & 1u; os1 = (s3_1 >> bit) & 1u; och = (s3_2 >> bit) & 1u; ow = (s3_3 >> bit) & 1u; }
        else             { oe4 = 1u; os1 = 1u; och = 1u; ow = 1u; }
        u32 oe1 = ((och ? c1_e1 : c0_e1) >> bit) & 1u;
        u32 oe2 = ((och ? c1_e2 : c0_e2) >> bit) & 1u;
        u32 oe3 = ((och ? c1_e3 : c0_e3) >> bit) & 1u;

        // Recover Eq2
        int d2 = (c2p << 1) - c2 - (int)ot1;
        u32 oa4, oe0;
        if (d2 == -1)     { oa4 = 0u; oe0 = 1u; }
        else if (d2 == 1) { oa4 = 1u; oe0 = 0u; }
        else              { oe0 = (g2_d0_e0 >> bit) & 1u; oa4 = oe0; }

        // Recover Eq3
        int d3 = (c3p << 1) - c3 - (int)ot1;
        u32 oa0, U;
        if (d3 == -1)     { oa0 = 1u; U = 0u; }
        else if (d3 == 0) { oa0 = (g3_d0_a0 >> bit) & 1u; U = oa0; }
        else if (d3 == 1) { oa0 = (g3_d1_a0 >> bit) & 1u; U = 1u + oa0; }
        else              { oa0 = 0u; U = 2u; }
        u32 os0, omj;
        if (U == 0u)      { os0 = 0u; omj = 0u; }
        else if (U == 2u) { os0 = 1u; omj = 1u; }
        else              { os0 = (u1_s0 >> bit) & 1u; omj = 1u - os0; }
        u32 oa1 = ((omj ? m1_a1 : m0_a1) >> bit) & 1u;
        u32 oa2 = ((omj ? m1_a2 : m0_a2) >> bit) & 1u;
        u32 oa3 = ((omj ? m1_a3 : m0_a3) >> bit) & 1u;

        // Slots: 0..4=E4..E0, 5..9=A4..A0, 10=W, 11=S1, 12=S0, 13=T1
        apply_slot_update(__ldg(&f_rep[base_off +  0 * 32 + bit]), __ldg(&f_sgn[base_off +  0 * 32 + bit]), oe4, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        apply_slot_update(__ldg(&f_rep[base_off +  1 * 32 + bit]), __ldg(&f_sgn[base_off +  1 * 32 + bit]), oe3, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        apply_slot_update(__ldg(&f_rep[base_off +  2 * 32 + bit]), __ldg(&f_sgn[base_off +  2 * 32 + bit]), oe2, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        apply_slot_update(__ldg(&f_rep[base_off +  3 * 32 + bit]), __ldg(&f_sgn[base_off +  3 * 32 + bit]), oe1, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        apply_slot_update(__ldg(&f_rep[base_off +  4 * 32 + bit]), __ldg(&f_sgn[base_off +  4 * 32 + bit]), oe0, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        apply_slot_update(__ldg(&f_rep[base_off +  5 * 32 + bit]), __ldg(&f_sgn[base_off +  5 * 32 + bit]), oa4, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        apply_slot_update(__ldg(&f_rep[base_off +  6 * 32 + bit]), __ldg(&f_sgn[base_off +  6 * 32 + bit]), oa3, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        apply_slot_update(__ldg(&f_rep[base_off +  7 * 32 + bit]), __ldg(&f_sgn[base_off +  7 * 32 + bit]), oa2, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        apply_slot_update(__ldg(&f_rep[base_off +  8 * 32 + bit]), __ldg(&f_sgn[base_off +  8 * 32 + bit]), oa1, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        apply_slot_update(__ldg(&f_rep[base_off +  9 * 32 + bit]), __ldg(&f_sgn[base_off +  9 * 32 + bit]), oa0, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        apply_slot_update(__ldg(&f_rep[base_off + 10 * 32 + bit]), __ldg(&f_sgn[base_off + 10 * 32 + bit]), ow,  p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        apply_slot_update(__ldg(&f_rep[base_off + 11 * 32 + bit]), __ldg(&f_sgn[base_off + 11 * 32 + bit]), os1, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        apply_slot_update(__ldg(&f_rep[base_off + 12 * 32 + bit]), __ldg(&f_sgn[base_off + 12 * 32 + bit]), os0, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        apply_slot_update(__ldg(&f_rep[base_off + 13 * 32 + bit]), __ldg(&f_sgn[base_off + 13 * 32 + bit]), ot1, p, B, beta_p, omb_raar_p, x, vbar, rep_var, sq_acc);
        st = prev;
    }
    if (d_sq_diff) atomicAdd(&d_sq_diff[p], sq_acc);
}

// ============================================================================
// Kernel 8: Exact On-GPU uint32 FIPS-180-4 Differential Violation Energy (__popc)
//           Zero local arrays -> bank-free dynamic SMEM (6 * n_win * blockDim * 4 B)
//           Updates best_E, best_open_L/R, improved_flag, best_res, and d_e0_count!
// ============================================================================
__global__ void k_eval_exact(
    int B, int n_win, int n_open, int n_rounds, int n_wsched, int has_t1_masks,
    int n_reps, int eval_every,
    const float *__restrict__ vbar,
    const int *__restrict__ open_L_var,
    const i8  *__restrict__ open_L_sgn,
    const u8  *__restrict__ open_L_const,
    const int *__restrict__ open_R_var,
    const i8  *__restrict__ open_R_sgn,
    const u8  *__restrict__ open_R_const,
    const u8  *__restrict__ open_masks,
    const int *__restrict__ open_reg_id,
    const int *__restrict__ open_win_idx,
    const u32 *__restrict__ base_AL, const u32 *__restrict__ base_AR,
    const u32 *__restrict__ base_EL, const u32 *__restrict__ base_ER,
    const u32 *__restrict__ base_WL, const u32 *__restrict__ base_WR,
    const int *__restrict__ round_win_idx,
    const u32 *__restrict__ round_K,
    const u8  *__restrict__ round_T1_masks,
    const int *__restrict__ wsched_win_idx,
    const float *__restrict__ d_sq_diff,
    int *__restrict__ cur_E,
    int *__restrict__ best_E,
    float *__restrict__ best_res,
    u32 *__restrict__ best_open_L, // [n_open * B]
    u32 *__restrict__ best_open_R, // [n_open * B]
    u8  *__restrict__ improved_flag,
    int *__restrict__ age,
    int *__restrict__ d_e0_count,
    int advance_age
) {
    extern __shared__ u32 smem_w[];
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int p = blockIdx.x * bdim + tid;
    if (p >= B) return;

    u32 *AL = smem_w + (0 * n_win) * bdim;
    u32 *AR = smem_w + (1 * n_win) * bdim;
    u32 *EL = smem_w + (2 * n_win) * bdim;
    u32 *ER = smem_w + (3 * n_win) * bdim;
    u32 *WL = smem_w + (4 * n_win) * bdim;
    u32 *WR = smem_w + (5 * n_win) * bdim;

    for (int w = 0; w < n_win; ++w) {
        AL[w * bdim + tid] = __ldg(&base_AL[w]);
        AR[w * bdim + tid] = __ldg(&base_AR[w]);
        EL[w * bdim + tid] = __ldg(&base_EL[w]);
        ER[w * bdim + tid] = __ldg(&base_ER[w]);
        WL[w * bdim + tid] = __ldg(&base_WL[w]);
        WR[w * bdim + tid] = __ldg(&base_WR[w]);
    }

    int E = 0;
    for (int i = 0; i < n_open; ++i) {
        u32 oL = 0u, oR = 0u;
        int off = i * 32;
        for (int b = 0; b < 32; ++b) {
            int vL = __ldg(&open_L_var[off + b]);
            u32 bL = (vL >= 0)
                ? ((vbar[(size_t)vL * B + p] * (float)__ldg(&open_L_sgn[off + b]) >= 0.0f) ? 1u : 0u)
                : (u32)__ldg(&open_L_const[off + b]);
            int vR = __ldg(&open_R_var[off + b]);
            u32 bR = (vR >= 0)
                ? ((vbar[(size_t)vR * B + p] * (float)__ldg(&open_R_sgn[off + b]) >= 0.0f) ? 1u : 0u)
                : (u32)__ldg(&open_R_const[off + b]);
            oL |= (bL << b);
            oR |= (bR << b);
            u32 pv = (bL << 1) | bR;
            u32 om = (u32)__ldg(&open_masks[off + b]);
            if (!((om >> pv) & 1u)) E += 2;
        }
        int reg = __ldg(&open_reg_id[i]);
        int w = __ldg(&open_win_idx[i]);
        if (reg == 0)      { AL[w * bdim + tid] = oL; AR[w * bdim + tid] = oR; }
        else if (reg == 1) { EL[w * bdim + tid] = oL; ER[w * bdim + tid] = oR; }
        else               { WL[w * bdim + tid] = oL; WR[w * bdim + tid] = oR; }
    }

    for (int r = 0; r < n_rounds; ++r) {
        int w = __ldg(&round_win_idx[r]);
        u32 K = __ldg(&round_K[r]);
        u32 e0L = EL[w * bdim + tid], e1L = EL[(w - 1) * bdim + tid], e2L = EL[(w - 2) * bdim + tid], e3L = EL[(w - 3) * bdim + tid], e4L = EL[(w - 4) * bdim + tid];
        u32 e0R = ER[w * bdim + tid], e1R = ER[(w - 1) * bdim + tid], e2R = ER[(w - 2) * bdim + tid], e3R = ER[(w - 3) * bdim + tid], e4R = ER[(w - 4) * bdim + tid];
        u32 a0L = AL[w * bdim + tid], a1L = AL[(w - 1) * bdim + tid], a2L = AL[(w - 2) * bdim + tid], a3L = AL[(w - 3) * bdim + tid], a4L = AL[(w - 4) * bdim + tid];
        u32 a0R = AR[w * bdim + tid], a1R = AR[(w - 1) * bdim + tid], a2R = AR[(w - 2) * bdim + tid], a3R = AR[(w - 3) * bdim + tid], a4R = AR[(w - 4) * bdim + tid];
        u32 wL  = WL[w * bdim + tid], wR  = WR[w * bdim + tid];

        u32 t1L = e0L - a4L;
        u32 t1R = e0R - a4R;
        if (has_t1_masks) {
            int roff = r * 32;
            for (int b = 0; b < 32; ++b) {
                u32 tm = (u32)__ldg(&round_T1_masks[roff + b]);
                if (tm != 0xFu) {
                    u32 pv = (((t1L >> b) & 1u) << 1) | ((t1R >> b) & 1u);
                    if (!((tm >> pv) & 1u)) E += 1;
                }
            }
        }

        u32 R1L = t1L - e4L - Ch_u32(e1L, e2L, e3L) - K - wL;
        u32 R1R = t1R - e4R - Ch_u32(e1R, e2R, e3R) - K - wR;
        E += __popc(R1L ^ S1_u32(e1L)) + __popc(R1R ^ S1_u32(e1R));

        u32 R0L = a0L - t1L - Maj_u32(a1L, a2L, a3L);
        u32 R0R = a0R - t1R - Maj_u32(a1R, a2R, a3R);
        E += __popc(R0L ^ S0_u32(a1L)) + __popc(R0R ^ S0_u32(a1R));
    }

    for (int ws = 0; ws < n_wsched; ++ws) {
        int w = __ldg(&wsched_win_idx[ws]);
        u32 predL = WL[(w - 16) * bdim + tid] + s0_u32(WL[(w - 15) * bdim + tid])
                  + WL[(w -  7) * bdim + tid] + s1_u32(WL[(w -  2) * bdim + tid]);
        u32 predR = WR[(w - 16) * bdim + tid] + s0_u32(WR[(w - 15) * bdim + tid])
                  + WR[(w -  7) * bdim + tid] + s1_u32(WR[(w -  2) * bdim + tid]);
        E += __popc(WL[w * bdim + tid] ^ predL) + __popc(WR[w * bdim + tid] ^ predR);
    }

    cur_E[p] = E;
    if (d_sq_diff) {
        float rms = sqrtf(d_sq_diff[p] / (float)max(1, n_reps));
        if (rms < best_res[p]) best_res[p] = rms;
    }
    if (advance_age) age[p] += eval_every;

    if (E < best_E[p]) {
        best_E[p] = E;
        improved_flag[p] = 1u;
        for (int i = 0; i < n_open; ++i) {
            int reg = __ldg(&open_reg_id[i]);
            int w = __ldg(&open_win_idx[i]);
            u32 oL = (reg == 0) ? AL[w * bdim + tid] : ((reg == 1) ? EL[w * bdim + tid] : WL[w * bdim + tid]);
            u32 oR = (reg == 0) ? AR[w * bdim + tid] : ((reg == 1) ? ER[w * bdim + tid] : WR[w * bdim + tid]);
            best_open_L[(size_t)i * B + p] = oL;
            best_open_R[(size_t)i * B + p] = oR;
        }
    } else {
        improved_flag[p] = 0u;
    }

    if (E == 0) atomicAdd(d_e0_count, 1);
}

// Coalesced best_x snapshot only for particles whose best_E just improved
__global__ void __launch_bounds__(256) k_copy_best_x(
    int B, int n_reps,
    const float *__restrict__ x,
    float *__restrict__ best_x,
    const u8 *__restrict__ improved_flag
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= B || !improved_flag[p]) return;
    int r_base = blockIdx.y * 8;
    for (int ri = 0; ri < 8; ++ri) {
        int r = r_base + ri;
        if (r >= n_reps) break;
        size_t idx = (size_t)r * B + p;
        best_x[idx] = x[idx];
    }
}

// ============================================================================
// Kernel 9: Top-1% Population Elitism / Replica Exchange (Coherent Variable Flips!)
//           Tier 0: 1-4 bit micro-polish (targets E=1 -> E=0!)
//           Tier 1: 4-12 bit local basin hop
//           Tier 2: 14-36 bit macro escape + FWI clock reset
//           src == -2: fresh cold explorer restart in [-1, 1]
// ============================================================================
__global__ void __launch_bounds__(256) k_elitism_var_flips(
    int B, int n_vars, u64 seed_step,
    const int *__restrict__ reseed_src,
    const u8  *__restrict__ reseed_tier,
    i8 *__restrict__ var_flip // [n_vars * B] (+1 or -1)
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= B) return;
    int src = reseed_src[p];
    if (src < 0) return;

    u8 tier = reseed_tier[p];
    float mean_flips = (tier == 0u) ? 2.5f : ((tier == 1u) ? 8.0f : 24.0f);
    float p_flip = fminf(0.45f, mean_flips / (float)max(1, n_vars));

    int v_base = blockIdx.y * 8;
    for (int vi = 0; vi < 8; ++vi) {
        int v = v_base + vi;
        if (v >= n_vars) break;
        u64 h = splitmix64_dev(seed_step ^ ((u64)p * 0x9e3779b97f4a7c15ULL) ^ ((u64)v * 0xbf58476d1ce4e5b9ULL));
        float u = u64_to_unit_f32(h);
        var_flip[(size_t)v * B + p] = (u < p_flip) ? (i8)-1 : (i8)1;
    }
}

__global__ void __launch_bounds__(256) k_elitism_apply_x(
    int B, int n_reps, u64 seed_step,
    float *__restrict__ x,
    const float *__restrict__ best_x,
    const int *__restrict__ rep_var,
    const int *__restrict__ reseed_src,
    const u8  *__restrict__ reseed_tier,
    const i8  *__restrict__ var_flip
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= B) return;
    int src = reseed_src[p];
    if (src == -1) return;

    u8 tier = reseed_tier[p];
    float sig = (tier == 0u) ? 0.06f : ((tier == 1u) ? 0.16f : 0.32f);

    int r_base = blockIdx.y * 8;
    for (int ri = 0; ri < 8; ++ri) {
        int r = r_base + ri;
        if (r >= n_reps) break;
        u64 h = splitmix64_dev(seed_step ^ ((u64)p * 0x94d049bb133111ebULL) ^ ((u64)r * 0x517cc1b727220a95ULL));
        if (src == -2) {
            x[(size_t)r * B + p] = u64_to_pm1_f32(h);
        } else {
            int v = __ldg(&rep_var[r]);
            float fl = (float)var_flip[(size_t)v * B + p];
            // Irwin-Hall approximate Gaussian (sum of 3 uniforms in [-1,1]) scaled to std ~ sig
            float g = (u64_to_pm1_f32(h) + u64_to_pm1_f32(splitmix64_dev(h)) + u64_to_pm1_f32(splitmix64_dev(h ^ 0x12345ULL))) * (sig * 0.57735027f);
            float val = best_x[(size_t)r * B + src] * fl + g;
            x[(size_t)r * B + p] = fminf(1.5f, fmaxf(-1.5f, val));
        }
    }
}

__global__ void k_elitism_update_meta(
    int B,
    const int *__restrict__ reseed_src,
    const u8  *__restrict__ reseed_tier,
    int *__restrict__ age,
    int *__restrict__ best_E
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= B) return;
    int src = reseed_src[p];
    if (src == -1) return;
    if (src == -2 || reseed_tier[p] == 2u) age[p] = 0;
    best_E[p] = 99999;
}

// ============================================================================
// Kernel 10: Standalone GPU Unit-Test Kernels for Exhaustive Operator Exactness
//            Verifies add2/eq3/wsched/eq1/joint3 bit-exactness directly on GPU!
// ============================================================================
__global__ void k_test_mps_ops(
    int op_kind, // 0=add2, 1=eq3, 2=wsched, 3=eq1, 4=joint3
    int N, int W,
    const float *__restrict__ q_in,   // [N, S, W]
    const i8    *__restrict__ pin_in, // [N, S, W]
    const u32   *__restrict__ K_in,   // [N]
    u8          *__restrict__ bits_out, // [N, S, W]
    float       *__restrict__ score_out // [N]
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    if (op_kind == 0) { // add2 (S=3)
        const float *q = q_in + idx * 3 * W;
        const i8 *pin = pin_in + idx * 3 * W;
        u8 *out = bits_out + idx * 3 * W;
        float dp0 = 0.0f, dp1 = MPS_NEG_INF;
        u32 bp0_cin = 0u, bp0_a = 0u, bp0_b = 0u, bp1_cin = 0u, bp1_a = 0u, bp1_b = 0u;
        for (int bit = 0; bit < W; ++bit) {
            float fa0, fa1, fb0, fb1, fz0, fz1;
            bit_scores(q[0 * W + bit], pin[0 * W + bit], fa0, fa1);
            bit_scores(q[1 * W + bit], pin[1 * W + bit], fb0, fb1);
            bit_scores(q[2 * W + bit], pin[2 * W + bit], fz0, fz1);
            float s0 = valid_guard(fa0 + fb0);
            float c10 = fa0 + fb1, c11 = fa1 + fb0;
            u32 s1_a = (c11 > c10) ? 1u : 0u, s1_b = 1u - s1_a;
            float s1 = valid_guard(fmaxf(c10, c11));
            float s2 = valid_guard(fa1 + fb1);
            float dn0 = MPS_NEG_INF; u32 c0_c = 0u, c0_a = 0u, c0_b = 0u;
            { float v = dp0 + s0 + fz0; if (v > dn0) { dn0 = v; c0_c = 0u; c0_a = 0u; c0_b = 0u; }
              v = dp0 + s1 + fz1; if (v > dn0) { dn0 = v; c0_c = 0u; c0_a = s1_a; c0_b = s1_b; }
              v = dp1 + s0 + fz1; if (v > dn0) { dn0 = v; c0_c = 1u; c0_a = 0u; c0_b = 0u; } }
            float dn1 = MPS_NEG_INF; u32 c1_c = 0u, c1_a = 0u, c1_b = 0u;
            { float v = dp0 + s2 + fz0; if (v > dn1) { dn1 = v; c1_c = 0u; c1_a = 1u; c1_b = 1u; }
              v = dp1 + s1 + fz0; if (v > dn1) { dn1 = v; c1_c = 1u; c1_a = s1_a; c1_b = s1_b; }
              v = dp1 + s2 + fz1; if (v > dn1) { dn1 = v; c1_c = 1u; c1_a = 1u; c1_b = 1u; } }
            dp0 = valid_guard(dn0); dp1 = valid_guard(dn1);
            bp0_cin |= (c0_c << bit); bp0_a |= (c0_a << bit); bp0_b |= (c0_b << bit);
            bp1_cin |= (c1_c << bit); bp1_a |= (c1_a << bit); bp1_b |= (c1_b << bit);
        }
        u32 c = (dp1 > dp0) ? 1u : 0u;
        score_out[idx] = c ? dp1 : dp0;
        for (int bit = W - 1; bit >= 0; --bit) {
            u32 pc = ((c ? bp1_cin : bp0_cin) >> bit) & 1u;
            u32 oa = ((c ? bp1_a : bp0_a) >> bit) & 1u;
            u32 ob = ((c ? bp1_b : bp0_b) >> bit) & 1u;
            u32 oz = (pc ^ oa ^ ob) & 1u;
            out[0 * W + bit] = (u8)oa; out[1 * W + bit] = (u8)ob; out[2 * W + bit] = (u8)oz;
            c = pc;
        }
    } else if (op_kind == 1) { // eq3 (S=6)
        const float *q = q_in + idx * 6 * W;
        const i8 *pin = pin_in + idx * 6 * W;
        u8 *out = bits_out + idx * 6 * W;
        float dp0 = 0.0f, dp1 = MPS_NEG_INF, dp2 = MPS_NEG_INF;
        u32 m0_a1 = 0u, m0_a2 = 0u, m0_a3 = 0u, m1_a1 = 0u, m1_a2 = 0u, m1_a3 = 0u;
        u32 b0_c0 = 0u, b0_c1 = 0u, b0_t1 = 0u, b0_s0 = 0u, b0_m = 0u;
        u32 b1_c0 = 0u, b1_c1 = 0u, b1_t1 = 0u, b1_s0 = 0u, b1_m = 0u;
        u32 b2_c0 = 0u, b2_c1 = 0u, b2_t1 = 0u, b2_s0 = 0u, b2_m = 0u;
        for (int bit = 0; bit < W; ++bit) {
            float m0_sc, m1_sc; u32 mb0, mb1;
            best_maj_scalar(q[2 * W + bit], q[3 * W + bit], q[4 * W + bit],
                            pin[2 * W + bit], pin[3 * W + bit], pin[4 * W + bit],
                            m0_sc, mb0, m1_sc, mb1);
            m0_a1 |= ((mb0 & 1u) << bit); m0_a2 |= (((mb0 >> 1) & 1u) << bit); m0_a3 |= (((mb0 >> 2) & 1u) << bit);
            m1_a1 |= ((mb1 & 1u) << bit); m1_a2 |= (((mb1 >> 1) & 1u) << bit); m1_a3 |= (((mb1 >> 2) & 1u) << bit);
            float ft0, ft1, fs0, fs1, fa0, fa1;
            bit_scores(q[0 * W + bit], pin[0 * W + bit], ft0, ft1);
            bit_scores(q[1 * W + bit], pin[1 * W + bit], fs0, fs1);
            bit_scores(q[5 * W + bit], pin[5 * W + bit], fa0, fa1);
            float u0 = valid_guard(ft0 + fs0 + m0_sc);
            float u3 = valid_guard(ft1 + fs1 + m1_sc);
            float u1; u32 cd1;
            { float v0 = ft1 + fs0 + m0_sc, v1 = ft0 + fs1 + m0_sc, v2 = ft0 + fs0 + m1_sc;
              float bm = v0; u32 bc = 1u; if (v1 > bm) { bm = v1; bc = 2u; } if (v2 > bm) { bm = v2; bc = 4u; }
              u1 = valid_guard(bm); cd1 = bc; }
            float u2; u32 cd2;
            { float v0 = ft1 + fs1 + m0_sc, v1 = ft1 + fs0 + m1_sc, v2 = ft0 + fs1 + m1_sc;
              float bm = v0; u32 bc = 3u; if (v1 > bm) { bm = v1; bc = 5u; } if (v2 > bm) { bm = v2; bc = 6u; }
              u2 = valid_guard(bm); cd2 = bc; }
            float dn0 = MPS_NEG_INF; u32 k0_cin = 0u, k0_cd = 0u;
            { float v = dp0 + u0 + fa0; if (v > dn0) { dn0 = v; k0_cin = 0u; k0_cd = 0u; }
              v = dp0 + u1 + fa1; if (v > dn0) { dn0 = v; k0_cin = 0u; k0_cd = cd1; }
              v = dp1 + u0 + fa1; if (v > dn0) { dn0 = v; k0_cin = 1u; k0_cd = 0u; } }
            float dn1 = MPS_NEG_INF; u32 k1_cin = 0u, k1_cd = 0u;
            { float v = dp0 + u2 + fa0; if (v > dn1) { dn1 = v; k1_cin = 0u; k1_cd = cd2; }
              v = dp0 + u3 + fa1; if (v > dn1) { dn1 = v; k1_cin = 0u; k1_cd = 7u; }
              v = dp1 + u1 + fa0; if (v > dn1) { dn1 = v; k1_cin = 1u; k1_cd = cd1; }
              v = dp1 + u2 + fa1; if (v > dn1) { dn1 = v; k1_cin = 1u; k1_cd = cd2; }
              v = dp2 + u0 + fa0; if (v > dn1) { dn1 = v; k1_cin = 2u; k1_cd = 0u; }
              v = dp2 + u1 + fa1; if (v > dn1) { dn1 = v; k1_cin = 2u; k1_cd = cd1; } }
            float dn2 = MPS_NEG_INF; u32 k2_cin = 1u, k2_cd = 7u;
            { float v = dp1 + u3 + fa0; if (v > dn2) { dn2 = v; k2_cin = 1u; k2_cd = 7u; }
              v = dp2 + u2 + fa0; if (v > dn2) { dn2 = v; k2_cin = 2u; k2_cd = cd2; }
              v = dp2 + u3 + fa1; if (v > dn2) { dn2 = v; k2_cin = 2u; k2_cd = 7u; } }
            dp0 = valid_guard(dn0); dp1 = valid_guard(dn1); dp2 = valid_guard(dn2);
            b0_c0 |= ((k0_cin & 1u) << bit); b0_c1 |= (((k0_cin >> 1) & 1u) << bit);
            b0_t1 |= ((k0_cd & 1u) << bit); b0_s0 |= (((k0_cd >> 1) & 1u) << bit); b0_m |= (((k0_cd >> 2) & 1u) << bit);
            b1_c0 |= ((k1_cin & 1u) << bit); b1_c1 |= (((k1_cin >> 1) & 1u) << bit);
            b1_t1 |= ((k1_cd & 1u) << bit); b1_s0 |= (((k1_cd >> 1) & 1u) << bit); b1_m |= (((k1_cd >> 2) & 1u) << bit);
            b2_c0 |= ((k2_cin & 1u) << bit); b2_c1 |= (((k2_cin >> 1) & 1u) << bit);
            b2_t1 |= ((k2_cd & 1u) << bit); b2_s0 |= (((k2_cd >> 1) & 1u) << bit); b2_m |= (((k2_cd >> 2) & 1u) << bit);
        }
        u32 c = 0u; float bsc = dp0;
        if (dp1 > bsc) { bsc = dp1; c = 1u; }
        if (dp2 > bsc) { bsc = dp2; c = 2u; }
        score_out[idx] = bsc;
        for (int bit = W - 1; bit >= 0; --bit) {
            u32 prev_c, ot1, os0, om;
            if (c == 0u)      { prev_c = ((b0_c0 >> bit) & 1u) | (((b0_c1 >> bit) & 1u) << 1); ot1 = (b0_t1 >> bit) & 1u; os0 = (b0_s0 >> bit) & 1u; om = (b0_m >> bit) & 1u; }
            else if (c == 1u) { prev_c = ((b1_c0 >> bit) & 1u) | (((b1_c1 >> bit) & 1u) << 1); ot1 = (b1_t1 >> bit) & 1u; os0 = (b1_s0 >> bit) & 1u; om = (b1_m >> bit) & 1u; }
            else              { prev_c = ((b2_c0 >> bit) & 1u) | (((b2_c1 >> bit) & 1u) << 1); ot1 = (b2_t1 >> bit) & 1u; os0 = (b2_s0 >> bit) & 1u; om = (b2_m >> bit) & 1u; }
            out[0 * W + bit] = (u8)ot1; out[1 * W + bit] = (u8)os0;
            out[2 * W + bit] = (u8)(((om ? m1_a1 : m0_a1) >> bit) & 1u);
            out[3 * W + bit] = (u8)(((om ? m1_a2 : m0_a2) >> bit) & 1u);
            out[4 * W + bit] = (u8)(((om ? m1_a3 : m0_a3) >> bit) & 1u);
            out[5 * W + bit] = (u8)((prev_c + ot1 + os0 + om) & 1u);
            c = prev_c;
        }
    } else if (op_kind == 2) { // wsched (S=5)
        const float *q = q_in + idx * 5 * W;
        const i8 *pin = pin_in + idx * 5 * W;
        u8 *out = bits_out + idx * 5 * W;
        float dp0 = 0.0f, dp1 = MPS_NEG_INF, dp2 = MPS_NEG_INF, dp3 = MPS_NEG_INF;
        u32 s1_0 = 0u, s1_1 = 0u, s1_2 = 0u, s1_3 = 0u;
        u32 s2_0 = 0u, s2_1 = 0u, s2_2 = 0u, s2_3 = 0u;
        u32 s3_0 = 0u, s3_1 = 0u, s3_2 = 0u, s3_3 = 0u;
        u32 b0_c0 = 0u, b0_c1 = 0u, b0_z = 0u, b1_c0 = 0u, b1_c1 = 0u, b1_z = 0u;
        u32 b2_c0 = 0u, b2_c1 = 0u, b2_z = 0u, b3_c0 = 0u, b3_c1 = 0u, b3_z = 0u;
        for (int bit = 0; bit < W; ++bit) {
            float f0_0, f0_1, f1_0, f1_1, f2_0, f2_1, f3_0, f3_1, fz0, fz1;
            bit_scores(q[0 * W + bit], pin[0 * W + bit], f0_0, f0_1);
            bit_scores(q[1 * W + bit], pin[1 * W + bit], f1_0, f1_1);
            bit_scores(q[2 * W + bit], pin[2 * W + bit], f2_0, f2_1);
            bit_scores(q[3 * W + bit], pin[3 * W + bit], f3_0, f3_1);
            bit_scores(q[4 * W + bit], pin[4 * W + bit], fz0, fz1);
            float ss0, ss1, ss2, ss3, ss4; u32 cd1, cd2, cd3;
            sum4_scalar(f0_0, f0_1, f1_0, f1_1, f2_0, f2_1, f3_0, f3_1, ss0, ss1, ss2, ss3, ss4, cd1, cd2, cd3);
            s1_0 |= ((cd1 & 1u) << bit); s1_1 |= (((cd1 >> 1) & 1u) << bit); s1_2 |= (((cd1 >> 2) & 1u) << bit); s1_3 |= (((cd1 >> 3) & 1u) << bit);
            s2_0 |= ((cd2 & 1u) << bit); s2_1 |= (((cd2 >> 1) & 1u) << bit); s2_2 |= (((cd2 >> 2) & 1u) << bit); s2_3 |= (((cd2 >> 3) & 1u) << bit);
            s3_0 |= ((cd3 & 1u) << bit); s3_1 |= (((cd3 >> 1) & 1u) << bit); s3_2 |= (((cd3 >> 2) & 1u) << bit); s3_3 |= (((cd3 >> 3) & 1u) << bit);
            float dn0 = MPS_NEG_INF; u32 k0_c = 0u, k0_z = 0u;
            { float v = dp0 + ss0 + fz0; if (v > dn0) { dn0 = v; k0_c = 0u; k0_z = 0u; }
              v = dp0 + ss1 + fz1; if (v > dn0) { dn0 = v; k0_c = 0u; k0_z = 1u; }
              v = dp1 + ss0 + fz1; if (v > dn0) { dn0 = v; k0_c = 1u; k0_z = 1u; } }
            float dn1 = MPS_NEG_INF; u32 k1_c = 0u, k1_z = 0u;
            { float v = dp0 + ss2 + fz0; if (v > dn1) { dn1 = v; k1_c = 0u; k1_z = 0u; }
              v = dp0 + ss3 + fz1; if (v > dn1) { dn1 = v; k1_c = 0u; k1_z = 1u; }
              v = dp1 + ss1 + fz0; if (v > dn1) { dn1 = v; k1_c = 1u; k1_z = 0u; }
              v = dp1 + ss2 + fz1; if (v > dn1) { dn1 = v; k1_c = 1u; k1_z = 1u; }
              v = dp2 + ss0 + fz0; if (v > dn1) { dn1 = v; k1_c = 2u; k1_z = 0u; }
              v = dp2 + ss1 + fz1; if (v > dn1) { dn1 = v; k1_c = 2u; k1_z = 1u; }
              v = dp3 + ss0 + fz1; if (v > dn1) { dn1 = v; k1_c = 3u; k1_z = 1u; } }
            float dn2 = MPS_NEG_INF; u32 k2_c = 0u, k2_z = 0u;
            { float v = dp0 + ss4 + fz0; if (v > dn2) { dn2 = v; k2_c = 0u; k2_z = 0u; }
              v = dp1 + ss3 + fz0; if (v > dn2) { dn2 = v; k2_c = 1u; k2_z = 0u; }
              v = dp1 + ss4 + fz1; if (v > dn2) { dn2 = v; k2_c = 1u; k2_z = 1u; }
              v = dp2 + ss2 + fz0; if (v > dn2) { dn2 = v; k2_c = 2u; k2_z = 0u; }
              v = dp2 + ss3 + fz1; if (v > dn2) { dn2 = v; k2_c = 2u; k2_z = 1u; }
              v = dp3 + ss1 + fz0; if (v > dn2) { dn2 = v; k2_c = 3u; k2_z = 0u; }
              v = dp3 + ss2 + fz1; if (v > dn2) { dn2 = v; k2_c = 3u; k2_z = 1u; } }
            float dn3 = MPS_NEG_INF; u32 k3_c = 2u, k3_z = 0u;
            { float v = dp2 + ss4 + fz0; if (v > dn3) { dn3 = v; k3_c = 2u; k3_z = 0u; }
              v = dp3 + ss3 + fz0; if (v > dn3) { dn3 = v; k3_c = 3u; k3_z = 0u; }
              v = dp3 + ss4 + fz1; if (v > dn3) { dn3 = v; k3_c = 3u; k3_z = 1u; } }
            dp0 = valid_guard(dn0); dp1 = valid_guard(dn1); dp2 = valid_guard(dn2); dp3 = valid_guard(dn3);
            b0_c0 |= ((k0_c & 1u) << bit); b0_c1 |= (((k0_c >> 1) & 1u) << bit); b0_z |= (k0_z << bit);
            b1_c0 |= ((k1_c & 1u) << bit); b1_c1 |= (((k1_c >> 1) & 1u) << bit); b1_z |= (k1_z << bit);
            b2_c0 |= ((k2_c & 1u) << bit); b2_c1 |= (((k2_c >> 1) & 1u) << bit); b2_z |= (k2_z << bit);
            b3_c0 |= ((k3_c & 1u) << bit); b3_c1 |= (((k3_c >> 1) & 1u) << bit); b3_z |= (k3_z << bit);
        }
        u32 c = 0u; float bsc = dp0;
        if (dp1 > bsc) { bsc = dp1; c = 1u; }
        if (dp2 > bsc) { bsc = dp2; c = 2u; }
        if (dp3 > bsc) { bsc = dp3; c = 3u; }
        score_out[idx] = bsc;
        for (int bit = W - 1; bit >= 0; --bit) {
            u32 pc, oz;
            if (c == 0u)      { pc = ((b0_c0 >> bit) & 1u) | (((b0_c1 >> bit) & 1u) << 1); oz = (b0_z >> bit) & 1u; }
            else if (c == 1u) { pc = ((b1_c0 >> bit) & 1u) | (((b1_c1 >> bit) & 1u) << 1); oz = (b1_z >> bit) & 1u; }
            else if (c == 2u) { pc = ((b2_c0 >> bit) & 1u) | (((b2_c1 >> bit) & 1u) << 1); oz = (b2_z >> bit) & 1u; }
            else              { pc = ((b3_c0 >> bit) & 1u) | (((b3_c1 >> bit) & 1u) << 1); oz = (b3_z >> bit) & 1u; }
            int S = (int)(2u * c + oz) - (int)pc;
            u32 o0, o1, o2, o3;
            if (S <= 0)      { o0 = 0u; o1 = 0u; o2 = 0u; o3 = 0u; }
            else if (S == 1) { o0 = (s1_0 >> bit) & 1u; o1 = (s1_1 >> bit) & 1u; o2 = (s1_2 >> bit) & 1u; o3 = (s1_3 >> bit) & 1u; }
            else if (S == 2) { o0 = (s2_0 >> bit) & 1u; o1 = (s2_1 >> bit) & 1u; o2 = (s2_2 >> bit) & 1u; o3 = (s2_3 >> bit) & 1u; }
            else if (S == 3) { o0 = (s3_0 >> bit) & 1u; o1 = (s3_1 >> bit) & 1u; o2 = (s3_2 >> bit) & 1u; o3 = (s3_3 >> bit) & 1u; }
            else             { o0 = 1u; o1 = 1u; o2 = 1u; o3 = 1u; }
            out[0 * W + bit] = (u8)o0; out[1 * W + bit] = (u8)o1; out[2 * W + bit] = (u8)o2; out[3 * W + bit] = (u8)o3; out[4 * W + bit] = (u8)oz;
            c = pc;
        }
    } else if (op_kind == 3) { // eq1 (S=7)
        const float *q = q_in + idx * 7 * W;
        const i8 *pin = pin_in + idx * 7 * W;
        u8 *out = bits_out + idx * 7 * W;
        u32 K_const = K_in[idx];
        float dp0 = 0.0f, dp1 = MPS_NEG_INF, dp2 = MPS_NEG_INF, dp3 = MPS_NEG_INF, dp4 = MPS_NEG_INF;
        u32 c0_e1 = 0u, c0_e2 = 0u, c0_e3 = 0u, c1_e1 = 0u, c1_e2 = 0u, c1_e3 = 0u;
        u32 s1_0 = 0u, s1_1 = 0u, s1_2 = 0u, s1_3 = 0u;
        u32 s2_0 = 0u, s2_1 = 0u, s2_2 = 0u, s2_3 = 0u;
        u32 s3_0 = 0u, s3_1 = 0u, s3_2 = 0u, s3_3 = 0u;
        u32 b0_c0 = 0u, b0_t1 = 0u;
        u32 b1_c0 = 0u, b1_c1 = 0u, b1_t1 = 0u;
        u32 b2_c0 = 0u, b2_c1 = 0u, b2_c2 = 0u, b2_t1 = 0u;
        u32 b3_c0 = 0u, b3_c1 = 0u, b3_c2 = 0u, b3_t1 = 0u;
        u32 b4_c4 = 0u, b4_t1 = 0u;
        for (int bit = 0; bit < W; ++bit) {
            u32 kb = (K_const >> bit) & 1u;
            float ch0_sc, ch1_sc; u32 cb0, cb1;
            best_ch_scalar(q[2 * W + bit], q[3 * W + bit], q[4 * W + bit],
                           pin[2 * W + bit], pin[3 * W + bit], pin[4 * W + bit],
                           ch0_sc, cb0, ch1_sc, cb1);
            c0_e1 |= ((cb0 & 1u) << bit); c0_e2 |= (((cb0 >> 1) & 1u) << bit); c0_e3 |= (((cb0 >> 2) & 1u) << bit);
            c1_e1 |= ((cb1 & 1u) << bit); c1_e2 |= (((cb1 >> 1) & 1u) << bit); c1_e3 |= (((cb1 >> 2) & 1u) << bit);
            float fe4_0, fe4_1, fs1_0, fs1_1, fw_0, fw_1, ft1_0, ft1_1;
            bit_scores(q[0 * W + bit], pin[0 * W + bit], fe4_0, fe4_1);
            bit_scores(q[1 * W + bit], pin[1 * W + bit], fs1_0, fs1_1);
            bit_scores(q[5 * W + bit], pin[5 * W + bit], fw_0,  fw_1);
            bit_scores(q[6 * W + bit], pin[6 * W + bit], ft1_0, ft1_1);
            float ss0, ss1, ss2, ss3, ss4; u32 cd1, cd2, cd3;
            sum4_scalar(fe4_0, fe4_1, fs1_0, fs1_1, ch0_sc, ch1_sc, fw_0, fw_1, ss0, ss1, ss2, ss3, ss4, cd1, cd2, cd3);
            s1_0 |= ((cd1 & 1u) << bit); s1_1 |= (((cd1 >> 1) & 1u) << bit); s1_2 |= (((cd1 >> 2) & 1u) << bit); s1_3 |= (((cd1 >> 3) & 1u) << bit);
            s2_0 |= ((cd2 & 1u) << bit); s2_1 |= (((cd2 >> 1) & 1u) << bit); s2_2 |= (((cd2 >> 2) & 1u) << bit); s2_3 |= (((cd2 >> 3) & 1u) << bit);
            s3_0 |= ((cd3 & 1u) << bit); s3_1 |= (((cd3 >> 1) & 1u) << bit); s3_2 |= (((cd3 >> 2) & 1u) << bit); s3_3 |= (((cd3 >> 3) & 1u) << bit);
            float sb0 = kb ? MPS_NEG_INF : ss0, sb1 = kb ? ss0 : ss1, sb2 = kb ? ss1 : ss2, sb3 = kb ? ss2 : ss3, sb4 = kb ? ss3 : ss4, sb5 = kb ? ss4 : MPS_NEG_INF;
            float dn0 = MPS_NEG_INF; u32 k0_c = 0u, k0_t = 0u;
            eq1_cand(dp0, sb0, ft1_0, 0u, 0u, dn0, k0_c, k0_t); eq1_cand(dp0, sb1, ft1_1, 0u, 1u, dn0, k0_c, k0_t); eq1_cand(dp1, sb0, ft1_1, 1u, 1u, dn0, k0_c, k0_t);
            float dn1 = MPS_NEG_INF; u32 k1_c = 0u, k1_t = 0u;
            eq1_cand(dp0, sb2, ft1_0, 0u, 0u, dn1, k1_c, k1_t); eq1_cand(dp0, sb3, ft1_1, 0u, 1u, dn1, k1_c, k1_t); eq1_cand(dp1, sb1, ft1_0, 1u, 0u, dn1, k1_c, k1_t);
            eq1_cand(dp1, sb2, ft1_1, 1u, 1u, dn1, k1_c, k1_t); eq1_cand(dp2, sb0, ft1_0, 2u, 0u, dn1, k1_c, k1_t); eq1_cand(dp2, sb1, ft1_1, 2u, 1u, dn1, k1_c, k1_t); eq1_cand(dp3, sb0, ft1_1, 3u, 1u, dn1, k1_c, k1_t);
            float dn2 = MPS_NEG_INF; u32 k2_c = 0u, k2_t = 0u;
            eq1_cand(dp0, sb4, ft1_0, 0u, 0u, dn2, k2_c, k2_t); eq1_cand(dp0, sb5, ft1_1, 0u, 1u, dn2, k2_c, k2_t); eq1_cand(dp1, sb3, ft1_0, 1u, 0u, dn2, k2_c, k2_t);
            eq1_cand(dp1, sb4, ft1_1, 1u, 1u, dn2, k2_c, k2_t); eq1_cand(dp2, sb2, ft1_0, 2u, 0u, dn2, k2_c, k2_t); eq1_cand(dp2, sb3, ft1_1, 2u, 1u, dn2, k2_c, k2_t);
            eq1_cand(dp3, sb1, ft1_0, 3u, 0u, dn2, k2_c, k2_t); eq1_cand(dp3, sb2, ft1_1, 3u, 1u, dn2, k2_c, k2_t); eq1_cand(dp4, sb0, ft1_0, 4u, 0u, dn2, k2_c, k2_t); eq1_cand(dp4, sb1, ft1_1, 4u, 1u, dn2, k2_c, k2_t);
            float dn3 = MPS_NEG_INF; u32 k3_c = 1u, k3_t = 0u;
            eq1_cand(dp1, sb5, ft1_0, 1u, 0u, dn3, k3_c, k3_t); eq1_cand(dp2, sb4, ft1_0, 2u, 0u, dn3, k3_c, k3_t); eq1_cand(dp2, sb5, ft1_1, 2u, 1u, dn3, k3_c, k3_t);
            eq1_cand(dp3, sb3, ft1_0, 3u, 0u, dn3, k3_c, k3_t); eq1_cand(dp3, sb4, ft1_1, 3u, 1u, dn3, k3_c, k3_t); eq1_cand(dp4, sb2, ft1_0, 4u, 0u, dn3, k3_c, k3_t); eq1_cand(dp4, sb3, ft1_1, 4u, 1u, dn3, k3_c, k3_t);
            float dn4 = MPS_NEG_INF; u32 k4_c = 3u, k4_t = 0u;
            eq1_cand(dp3, sb5, ft1_0, 3u, 0u, dn4, k4_c, k4_t); eq1_cand(dp4, sb4, ft1_0, 4u, 0u, dn4, k4_c, k4_t); eq1_cand(dp4, sb5, ft1_1, 4u, 1u, dn4, k4_c, k4_t);
            dp0 = valid_guard(dn0); dp1 = valid_guard(dn1); dp2 = valid_guard(dn2); dp3 = valid_guard(dn3); dp4 = valid_guard(dn4);
            b0_c0 |= ((k0_c & 1u) << bit); b0_t1 |= (k0_t << bit);
            b1_c0 |= ((k1_c & 1u) << bit); b1_c1 |= (((k1_c >> 1) & 1u) << bit); b1_t1 |= (k1_t << bit);
            b2_c0 |= ((k2_c & 1u) << bit); b2_c1 |= (((k2_c >> 1) & 1u) << bit); b2_c2 |= (((k2_c >> 2) & 1u) << bit); b2_t1 |= (k2_t << bit);
            b3_c0 |= ((k3_c & 1u) << bit); b3_c1 |= (((k3_c >> 1) & 1u) << bit); b3_c2 |= (((k3_c >> 2) & 1u) << bit); b3_t1 |= (k3_t << bit);
            b4_c4 |= ((k4_c == 4u ? 1u : 0u) << bit); b4_t1 |= (k4_t << bit);
        }
        u32 c = 0u; float bsc = dp0;
        if (dp1 > bsc) { bsc = dp1; c = 1u; } if (dp2 > bsc) { bsc = dp2; c = 2u; }
        if (dp3 > bsc) { bsc = dp3; c = 3u; } if (dp4 > bsc) { bsc = dp4; c = 4u; }
        score_out[idx] = bsc;
        for (int bit = W - 1; bit >= 0; --bit) {
            u32 kb = (K_const >> bit) & 1u, pc, ot1;
            if (c == 0u)      { pc = (b0_c0 >> bit) & 1u; ot1 = (b0_t1 >> bit) & 1u; }
            else if (c == 1u) { pc = ((b1_c0 >> bit) & 1u) | (((b1_c1 >> bit) & 1u) << 1); ot1 = (b1_t1 >> bit) & 1u; }
            else if (c == 2u) { pc = ((b2_c0 >> bit) & 1u) | (((b2_c1 >> bit) & 1u) << 1) | (((b2_c2 >> bit) & 1u) << 2); ot1 = (b2_t1 >> bit) & 1u; }
            else if (c == 3u) { pc = ((b3_c0 >> bit) & 1u) | (((b3_c1 >> bit) & 1u) << 1) | (((b3_c2 >> bit) & 1u) << 2); ot1 = (b3_t1 >> bit) & 1u; }
            else              { pc = 3u + ((b4_c4 >> bit) & 1u); ot1 = (b4_t1 >> bit) & 1u; }
            int S = (int)(2u * c + ot1) - (int)pc - (int)kb;
            u32 oe4, os1, och, ow;
            if (S <= 0)      { oe4 = 0u; os1 = 0u; och = 0u; ow = 0u; }
            else if (S == 1) { oe4 = (s1_0 >> bit) & 1u; os1 = (s1_1 >> bit) & 1u; och = (s1_2 >> bit) & 1u; ow = (s1_3 >> bit) & 1u; }
            else if (S == 2) { oe4 = (s2_0 >> bit) & 1u; os1 = (s2_1 >> bit) & 1u; och = (s2_2 >> bit) & 1u; ow = (s2_3 >> bit) & 1u; }
            else if (S == 3) { oe4 = (s3_0 >> bit) & 1u; os1 = (s3_1 >> bit) & 1u; och = (s3_2 >> bit) & 1u; ow = (s3_3 >> bit) & 1u; }
            else             { oe4 = 1u; os1 = 1u; och = 1u; ow = 1u; }
            out[0 * W + bit] = (u8)oe4; out[1 * W + bit] = (u8)os1;
            out[2 * W + bit] = (u8)(((och ? c1_e1 : c0_e1) >> bit) & 1u);
            out[3 * W + bit] = (u8)(((och ? c1_e2 : c0_e2) >> bit) & 1u);
            out[4 * W + bit] = (u8)(((och ? c1_e3 : c0_e3) >> bit) & 1u);
            out[5 * W + bit] = (u8)ow; out[6 * W + bit] = (u8)ot1;
            c = pc;
        }
    }
}

__global__ void __launch_bounds__(32) k_test_mps_joint3(
    int N, int W,
    const float *__restrict__ q_in,
    const i8    *__restrict__ pin_in,
    const u32   *__restrict__ K_in,
    u8          *__restrict__ bits_out,
    float       *__restrict__ score_out
) {
    extern __shared__ u8 smem_raw[];
    float *dp_cur = reinterpret_cast<float *>(smem_raw);
    float *dp_nxt = dp_cur + 30 * 32;
    u8    *bp_pak = reinterpret_cast<u8 *>(dp_nxt + 30 * 32);

    int lane = threadIdx.x;
    int idx = blockIdx.x * 32 + lane;
    if (idx >= N) return;

    const float *q = q_in + idx * 14 * W;
    const i8 *pin = pin_in + idx * 14 * W;
    u8 *out = bits_out + idx * 14 * W;
    u32 K_const = K_in[idx];

    dp_cur[0 * 32 + lane] = 0.0f;
    for (int st = 1; st < 30; ++st) dp_cur[st * 32 + lane] = MPS_NEG_INF;

    u32 c0_e1 = 0u, c0_e2 = 0u, c0_e3 = 0u, c1_e1 = 0u, c1_e2 = 0u, c1_e3 = 0u;
    u32 m0_a1 = 0u, m0_a2 = 0u, m0_a3 = 0u, m1_a1 = 0u, m1_a2 = 0u, m1_a3 = 0u;
    u32 s1_0 = 0u, s1_1 = 0u, s1_2 = 0u, s1_3 = 0u;
    u32 s2_0 = 0u, s2_1 = 0u, s2_2 = 0u, s2_3 = 0u;
    u32 s3_0 = 0u, s3_1 = 0u, s3_2 = 0u, s3_3 = 0u;
    u32 u1_s0 = 0u, g2_d0_e0 = 0u, g3_d0_a0 = 0u, g3_d1_a0 = 0u;

    for (int bit = 0; bit < W; ++bit) {
        int kb = (int)((K_const >> bit) & 1u);
        float ch0_sc, ch1_sc; u32 cb0, cb1;
        best_ch_scalar(q[3 * W + bit], q[2 * W + bit], q[1 * W + bit],
                       pin[3 * W + bit], pin[2 * W + bit], pin[1 * W + bit], ch0_sc, cb0, ch1_sc, cb1);
        c0_e1 |= ((cb0 & 1u) << bit); c0_e2 |= (((cb0 >> 1) & 1u) << bit); c0_e3 |= (((cb0 >> 2) & 1u) << bit);
        c1_e1 |= ((cb1 & 1u) << bit); c1_e2 |= (((cb1 >> 1) & 1u) << bit); c1_e3 |= (((cb1 >> 2) & 1u) << bit);

        float fE4_0, fE4_1, fS1_0, fS1_1, fW_0, fW_1;
        bit_scores(q[ 0 * W + bit], pin[ 0 * W + bit], fE4_0, fE4_1);
        bit_scores(q[11 * W + bit], pin[11 * W + bit], fS1_0, fS1_1);
        bit_scores(q[10 * W + bit], pin[10 * W + bit], fW_0,  fW_1);
        float ss0, ss1, ss2, ss3, ss4; u32 cd1, cd2, cd3;
        sum4_scalar(fE4_0, fE4_1, fS1_0, fS1_1, ch0_sc, ch1_sc, fW_0, fW_1, ss0, ss1, ss2, ss3, ss4, cd1, cd2, cd3);
        s1_0 |= ((cd1 & 1u) << bit); s1_1 |= (((cd1 >> 1) & 1u) << bit); s1_2 |= (((cd1 >> 2) & 1u) << bit); s1_3 |= (((cd1 >> 3) & 1u) << bit);
        s2_0 |= ((cd2 & 1u) << bit); s2_1 |= (((cd2 >> 1) & 1u) << bit); s2_2 |= (((cd2 >> 2) & 1u) << bit); s2_3 |= (((cd2 >> 3) & 1u) << bit);
        s3_0 |= ((cd3 & 1u) << bit); s3_1 |= (((cd3 >> 1) & 1u) << bit); s3_2 |= (((cd3 >> 2) & 1u) << bit); s3_3 |= (((cd3 >> 3) & 1u) << bit);

        float mj0_sc, mj1_sc; u32 mb0, mb1;
        best_maj_scalar(q[8 * W + bit], q[7 * W + bit], q[6 * W + bit],
                        pin[8 * W + bit], pin[7 * W + bit], pin[6 * W + bit], mj0_sc, mb0, mj1_sc, mb1);
        m0_a1 |= ((mb0 & 1u) << bit); m0_a2 |= (((mb0 >> 1) & 1u) << bit); m0_a3 |= (((mb0 >> 2) & 1u) << bit);
        m1_a1 |= ((mb1 & 1u) << bit); m1_a2 |= (((mb1 >> 1) & 1u) << bit); m1_a3 |= (((mb1 >> 2) & 1u) << bit);

        float fS0_0, fS0_1, fA4_0, fA4_1, fE0_0, fE0_1, fA0_0, fA0_1, fT1_0, fT1_1;
        bit_scores(q[12 * W + bit], pin[12 * W + bit], fS0_0, fS0_1);
        bit_scores(q[ 5 * W + bit], pin[ 5 * W + bit], fA4_0, fA4_1);
        bit_scores(q[ 4 * W + bit], pin[ 4 * W + bit], fE0_0, fE0_1);
        bit_scores(q[ 9 * W + bit], pin[ 9 * W + bit], fA0_0, fA0_1);
        bit_scores(q[13 * W + bit], pin[13 * W + bit], fT1_0, fT1_1);

        float us0 = valid_guard(fS0_0 + mj0_sc);
        float u1a = fS0_0 + mj1_sc, u1b = fS0_1 + mj0_sc;
        u32 u1_pick_s0 = (u1b > u1a) ? 1u : 0u;
        float us1 = valid_guard(fmaxf(u1a, u1b));
        float us2 = valid_guard(fS0_1 + mj1_sc);
        u1_s0 |= (u1_pick_s0 << bit);

        float g2_m1 = valid_guard(fA4_0 + fE0_1), g2_p1 = valid_guard(fA4_1 + fE0_0);
        float g2_0a = fA4_0 + fE0_0, g2_0b = fA4_1 + fE0_1;
        u32 g2_pick = (g2_0b > g2_0a) ? 1u : 0u;
        float g2_0 = valid_guard(fmaxf(g2_0a, g2_0b));
        g2_d0_e0 |= (g2_pick << bit);

        float g3_m1 = valid_guard(us0 + fA0_1), g3_p2 = valid_guard(us2 + fA0_0);
        float g3_0a = us0 + fA0_0, g3_0b = us1 + fA0_1;
        u32 g3_0pick = (g3_0b > g3_0a) ? 1u : 0u;
        float g3_0 = valid_guard(fmaxf(g3_0a, g3_0b));
        g3_d0_a0 |= (g3_0pick << bit);

        float g3_1a = us1 + fA0_0, g3_1b = us2 + fA0_1;
        u32 g3_1pick = (g3_1b > g3_1a) ? 1u : 0u;
        float g3_1 = valid_guard(fmaxf(g3_1a, g3_1b));
        g3_d1_a0 |= (g3_1pick << bit);

        for (int st = 0; st < 30; ++st) { dp_nxt[st * 32 + lane] = MPS_NEG_INF; bp_pak[(bit * 30 + st) * 32 + lane] = 0u; }

        i8 kT1 = pin[13 * W + bit];
        for (int t1 = 0; t1 <= 1; ++t1) {
            if (kT1 >= 0 && kT1 != t1) continue;
            float t1_bias = t1 ? fT1_1 : fT1_0;
            float g2_00 = (t1 == 0) ? g2_0 : g2_m1, g2_01 = (t1 == 0) ? MPS_NEG_INF : g2_p1;
            float g2_10 = (t1 == 0) ? g2_m1 : MPS_NEG_INF, g2_11 = (t1 == 0) ? g2_p1 : g2_0;
            auto get_g3 = [&](int c3, int c3p) -> float {
                int d3 = (c3p << 1) - c3 - t1;
                if (d3 == -1) return g3_m1; if (d3 == 0) return g3_0;
                if (d3 ==  1) return g3_1;  if (d3 == 2) return g3_p2;
                return MPS_NEG_INF;
            };
            auto get_s = [&](int S) -> float {
                if (S == 0) return ss0; if (S == 1) return ss1; if (S == 2) return ss2;
                if (S == 3) return ss3; if (S == 4) return ss4;
                return MPS_NEG_INF;
            };
            for (int c1p = 0; c1p < 5; ++c1p) {
                float g1_0 = get_s((c1p << 1) + t1 - 0 - kb);
                float g1_1 = get_s((c1p << 1) + t1 - 1 - kb);
                float g1_2 = get_s((c1p << 1) + t1 - 2 - kb);
                float g1_3 = get_s((c1p << 1) + t1 - 3 - kb);
                float g1_4 = get_s((c1p << 1) + t1 - 4 - kb);
                auto sweep1 = [&](int c23, float &ov, u32 &oa1) {
                    float bm = MPS_NEG_INF; u32 ba = 0u; float v;
                    if (g1_0 > MPS_VALID) { v = dp_cur[(0 * 6 + c23) * 32 + lane] + g1_0; if (v > bm) { bm = v; ba = 0u; } }
                    if (g1_1 > MPS_VALID) { v = dp_cur[(1 * 6 + c23) * 32 + lane] + g1_1; if (v > bm) { bm = v; ba = 1u; } }
                    if (g1_2 > MPS_VALID) { v = dp_cur[(2 * 6 + c23) * 32 + lane] + g1_2; if (v > bm) { bm = v; ba = 2u; } }
                    if (g1_3 > MPS_VALID) { v = dp_cur[(3 * 6 + c23) * 32 + lane] + g1_3; if (v > bm) { bm = v; ba = 3u; } }
                    if (g1_4 > MPS_VALID) { v = dp_cur[(4 * 6 + c23) * 32 + lane] + g1_4; if (v > bm) { bm = v; ba = 4u; } }
                    ov = valid_guard(bm); oa1 = ba;
                };
                float a00, a01, a02, a10, a11, a12; u32 p00, p01, p02, p10, p11, p12;
                sweep1(0, a00, p00); sweep1(1, a01, p01); sweep1(2, a02, p02);
                sweep1(3, a10, p10); sweep1(4, a11, p11); sweep1(5, a12, p12);
                auto sweep2 = [&](float av0, float av1, float gw0, float gw1, float &ov, u32 &oa2) {
                    float v0 = (gw0 > MPS_VALID) ? (av0 + gw0) : MPS_NEG_INF;
                    float v1 = (gw1 > MPS_VALID) ? (av1 + gw1) : MPS_NEG_INF;
                    if (v1 > v0) { ov = valid_guard(v1); oa2 = 1u; } else { ov = valid_guard(v0); oa2 = 0u; }
                };
                float b00, b01, b02, b10, b11, b12; u32 q00, q01, q02, q10, q11, q12;
                sweep2(a00, a10, g2_00, g2_10, b00, q00); sweep2(a01, a11, g2_00, g2_10, b01, q01); sweep2(a02, a12, g2_00, g2_10, b02, q02);
                sweep2(a00, a10, g2_01, g2_11, b10, q10); sweep2(a01, a11, g2_01, g2_11, b11, q11); sweep2(a02, a12, g2_01, g2_11, b12, q12);
                auto sweep3_c2p = [&](int c2p, float bv0, float bv1, float bv2, u32 qv0, u32 qv1, u32 qv2) {
                    for (int c3p = 0; c3p < 3; ++c3p) {
                        float w0 = get_g3(0, c3p), w1 = get_g3(1, c3p), w2 = get_g3(2, c3p);
                        float bm = MPS_NEG_INF; u32 a3 = 0u; float v;
                        if (w0 > MPS_VALID) { v = bv0 + w0; if (v > bm) { bm = v; a3 = 0u; } }
                        if (w1 > MPS_VALID) { v = bv1 + w1; if (v > bm) { bm = v; a3 = 1u; } }
                        if (w2 > MPS_VALID) { v = bv2 + w2; if (v > bm) { bm = v; a3 = 2u; } }
                        if (bm > MPS_VALID) {
                            float tot = bm + t1_bias;
                            int st_out = c1p * 6 + c2p * 3 + c3p;
                            if (tot > dp_nxt[st_out * 32 + lane]) {
                                dp_nxt[st_out * 32 + lane] = tot;
                                u32 a2 = (a3 == 0u) ? qv0 : ((a3 == 1u) ? qv1 : qv2);
                                u32 a1 = (a2 == 0u) ? ((a3 == 0u) ? p00 : ((a3 == 1u) ? p01 : p02))
                                                    : ((a3 == 0u) ? p10 : ((a3 == 1u) ? p11 : p12));
                                bp_pak[(bit * 30 + st_out) * 32 + lane] = (u8)((a1 * 6u + a2 * 3u + a3) | ((u32)t1 << 5));
                            }
                        }
                    }
                };
                sweep3_c2p(0, b00, b01, b02, q00, q01, q02);
                sweep3_c2p(1, b10, b11, b12, q10, q11, q12);
            }
        }
        for (int st = 0; st < 30; ++st) dp_cur[st * 32 + lane] = valid_guard(dp_nxt[st * 32 + lane]);
    }

    int st = 0; float bsc = dp_cur[0 * 32 + lane];
    for (int i = 1; i < 30; ++i) { float v = dp_cur[i * 32 + lane]; if (v > bsc) { bsc = v; st = i; } }
    score_out[idx] = bsc;
    for (int bit = W - 1; bit >= 0; --bit) {
        int kb = (int)((K_const >> bit) & 1u);
        u8 pak = bp_pak[(bit * 30 + st) * 32 + lane];
        int prev = (int)(pak & 31u); u32 ot1 = (u32)((pak >> 5) & 1u);
        int c1p = st / 6, remp = st % 6; int c2p = remp / 3, c3p = remp % 3;
        int c1  = prev / 6, rem = prev % 6; int c2  = rem / 3,  c3  = rem % 3;
        int S = (c1p << 1) + (int)ot1 - c1 - kb;
        u32 oe4, os1, och, ow;
        if (S <= 0)      { oe4 = 0u; os1 = 0u; och = 0u; ow = 0u; }
        else if (S == 1) { oe4 = (s1_0 >> bit) & 1u; os1 = (s1_1 >> bit) & 1u; och = (s1_2 >> bit) & 1u; ow = (s1_3 >> bit) & 1u; }
        else if (S == 2) { oe4 = (s2_0 >> bit) & 1u; os1 = (s2_1 >> bit) & 1u; och = (s2_2 >> bit) & 1u; ow = (s2_3 >> bit) & 1u; }
        else if (S == 3) { oe4 = (s3_0 >> bit) & 1u; os1 = (s3_1 >> bit) & 1u; och = (s3_2 >> bit) & 1u; ow = (s3_3 >> bit) & 1u; }
        else             { oe4 = 1u; os1 = 1u; och = 1u; ow = 1u; }
        int d2 = (c2p << 1) - c2 - (int)ot1;
        u32 oa4 = (d2 == -1) ? 0u : ((d2 == 1) ? 1u : ((g2_d0_e0 >> bit) & 1u));
        u32 oe0 = (d2 == -1) ? 1u : ((d2 == 1) ? 0u : oa4);
        int d3 = (c3p << 1) - c3 - (int)ot1;
        u32 oa0, U;
        if (d3 == -1)     { oa0 = 1u; U = 0u; }
        else if (d3 == 0) { oa0 = (g3_d0_a0 >> bit) & 1u; U = oa0; }
        else if (d3 == 1) { oa0 = (g3_d1_a0 >> bit) & 1u; U = 1u + oa0; }
        else              { oa0 = 0u; U = 2u; }
        u32 os0 = (U == 0u) ? 0u : ((U == 2u) ? 1u : ((u1_s0 >> bit) & 1u));
        u32 omj = (U == 0u) ? 0u : ((U == 2u) ? 1u : (1u - os0));
        out[ 0 * W + bit] = (u8)oe4;
        out[ 1 * W + bit] = (u8)(((och ? c1_e3 : c0_e3) >> bit) & 1u);
        out[ 2 * W + bit] = (u8)(((och ? c1_e2 : c0_e2) >> bit) & 1u);
        out[ 3 * W + bit] = (u8)(((och ? c1_e1 : c0_e1) >> bit) & 1u);
        out[ 4 * W + bit] = (u8)oe0;
        out[ 5 * W + bit] = (u8)oa4;
        out[ 6 * W + bit] = (u8)(((omj ? m1_a3 : m0_a3) >> bit) & 1u);
        out[ 7 * W + bit] = (u8)(((omj ? m1_a2 : m0_a2) >> bit) & 1u);
        out[ 8 * W + bit] = (u8)(((omj ? m1_a1 : m0_a1) >> bit) & 1u);
        out[ 9 * W + bit] = (u8)oa0;
        out[10 * W + bit] = (u8)ow;
        out[11 * W + bit] = (u8)os1;
        out[12 * W + bit] = (u8)os0;
        out[13 * W + bit] = (u8)ot1;
        st = prev;
    }
}

// ============================================================================
// Host Binary Graph Loader (.mpsbin) & GPU Mirror
// ============================================================================
struct MpsGroupHost {
    int nf = 0;
    int n_slots = 0;
    bool has_k = false;
    std::vector<int> rep_idx;
    std::vector<i8>  sgn;
    std::vector<i8>  pin;
    std::vector<u32> K_const;
};

struct MpsGraphHost {
    int mode = 0;
    int n_vars = 0, n_reps = 0, n_win = 0, n_open = 0, n_rounds = 0, n_wsched = 0, max_deg = 0;
    int n_sg = 0, n_add2 = 0, n_eq3 = 0, n_eq1 = 0, n_wsched_f = 0, n_joint3 = 0;
    int has_t1_masks = 0;

    std::vector<int>   var_round_dist;
    std::vector<float> var_stiff;
    std::vector<float> var_prior_spin;
    std::vector<int>   var_rep_begin;
    std::vector<int>   var_rep_idx;

    std::vector<int> rep_var;
    std::vector<int> rep_bit_pos;
    std::vector<int> rep_round_dist;
    std::vector<u8>  rep_is_mps;

    std::vector<u8>  sg_arity;
    std::vector<u8>  sg_n_valid;
    std::vector<int> sg_rep_idx;
    std::vector<u8>  sg_valid_bits;

    MpsGroupHost add2, eq3, eq1, wsched, joint3;

    std::vector<int> open_L_var, open_R_var;
    std::vector<i8>  open_L_sgn, open_R_sgn;
    std::vector<u8>  open_L_const, open_R_const, open_masks;
    std::vector<int> open_reg_id, open_win_idx;
    std::vector<u32> base_AL, base_AR, base_EL, base_ER, base_WL, base_WR;
    std::vector<int> round_win_idx;
    std::vector<u32> round_K;
    std::vector<u8>  round_T1_masks;
    std::vector<int> wsched_win_idx;
};

template <typename T>
static void read_vec(std::ifstream &in, std::vector<T> &v, size_t n) {
    v.resize(n);
    if (n > 0) {
        in.read(reinterpret_cast<char *>(v.data()), (std::streamsize)(n * sizeof(T)));
        if (!in) {
            std::fprintf(stderr, "Unexpected EOF reading %zu elements\n", n);
            std::exit(1);
        }
    }
}

static MpsGraphHost load_mpsbin(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "Failed to open graph binary: %s\n", path.c_str());
        std::exit(1);
    }
    char magic[8];
    in.read(magic, 8);
    if (std::memcmp(magic, "MPSB0001", 8) != 0) {
        std::fprintf(stderr, "Bad magic in %s\n", path.c_str());
        std::exit(1);
    }
    MpsGraphHost g;
    int hdr[15];
    in.read(reinterpret_cast<char *>(hdr), sizeof(hdr));
    g.mode         = hdr[0];
    g.n_vars       = hdr[1];
    g.n_reps       = hdr[2];
    g.n_win        = hdr[3];
    g.n_open       = hdr[4];
    g.n_rounds     = hdr[5];
    g.n_wsched     = hdr[6];
    g.max_deg      = hdr[7];
    g.n_sg         = hdr[8];
    g.n_add2       = hdr[9];
    g.n_eq3        = hdr[10];
    g.n_eq1        = hdr[11];
    g.n_wsched_f   = hdr[12];
    g.n_joint3     = hdr[13];
    g.has_t1_masks = hdr[14];

    read_vec(in, g.var_round_dist, (size_t)g.n_vars);
    read_vec(in, g.var_stiff,      (size_t)g.n_vars);
    read_vec(in, g.var_prior_spin, (size_t)g.n_vars);
    read_vec(in, g.var_rep_begin,  (size_t)g.n_vars + 1);
    read_vec(in, g.var_rep_idx,    (size_t)g.n_reps);

    read_vec(in, g.rep_var,        (size_t)g.n_reps);
    read_vec(in, g.rep_bit_pos,    (size_t)g.n_reps);
    read_vec(in, g.rep_round_dist, (size_t)g.n_reps);
    read_vec(in, g.rep_is_mps,     (size_t)g.n_reps);

    read_vec(in, g.sg_arity,       (size_t)g.n_sg);
    read_vec(in, g.sg_n_valid,     (size_t)g.n_sg);
    read_vec(in, g.sg_rep_idx,     (size_t)g.n_sg * 4);
    read_vec(in, g.sg_valid_bits,  (size_t)g.n_sg * 8);

    auto read_grp = [&](MpsGroupHost &grp, int nf, int ns, bool has_k) {
        grp.nf = nf; grp.n_slots = ns; grp.has_k = has_k;
        read_vec(in, grp.rep_idx, (size_t)nf * ns * 32);
        read_vec(in, grp.sgn,     (size_t)nf * ns * 32);
        read_vec(in, grp.pin,     (size_t)nf * ns * 32);
        if (has_k) read_vec(in, grp.K_const, (size_t)nf);
    };
    read_grp(g.add2,   g.n_add2,     3,  false);
    read_grp(g.eq3,    g.n_eq3,      6,  false);
    read_grp(g.eq1,    g.n_eq1,      7,  true);
    read_grp(g.wsched, g.n_wsched_f, 5,  false);
    read_grp(g.joint3, g.n_joint3,   14, true);

    read_vec(in, g.open_L_var,     (size_t)g.n_open * 32);
    read_vec(in, g.open_L_sgn,     (size_t)g.n_open * 32);
    read_vec(in, g.open_L_const,   (size_t)g.n_open * 32);
    read_vec(in, g.open_R_var,     (size_t)g.n_open * 32);
    read_vec(in, g.open_R_sgn,     (size_t)g.n_open * 32);
    read_vec(in, g.open_R_const,   (size_t)g.n_open * 32);
    read_vec(in, g.open_masks,     (size_t)g.n_open * 32);
    read_vec(in, g.open_reg_id,    (size_t)g.n_open);
    read_vec(in, g.open_win_idx,   (size_t)g.n_open);

    read_vec(in, g.base_AL, (size_t)g.n_win); read_vec(in, g.base_AR, (size_t)g.n_win);
    read_vec(in, g.base_EL, (size_t)g.n_win); read_vec(in, g.base_ER, (size_t)g.n_win);
    read_vec(in, g.base_WL, (size_t)g.n_win); read_vec(in, g.base_WR, (size_t)g.n_win);

    read_vec(in, g.round_win_idx,  (size_t)g.n_rounds);
    read_vec(in, g.round_K,        (size_t)g.n_rounds);
    read_vec(in, g.round_T1_masks, (size_t)g.n_rounds * 32);
    read_vec(in, g.wsched_win_idx, (size_t)g.n_wsched);
    return g;
}

template <typename T>
static T *upload_vec(const std::vector<T> &v) {
    if (v.empty()) return nullptr;
    T *ptr = nullptr;
    CUDA_CHECK(cudaMalloc(&ptr, v.size() * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return ptr;
}

struct MpsGroupDev {
    int nf = 0;
    int *rep = nullptr;
    i8  *sgn = nullptr;
    i8  *pin = nullptr;
    u32 *K   = nullptr;
    void upload(const MpsGroupHost &h) {
        nf = h.nf;
        rep = upload_vec(h.rep_idx);
        sgn = upload_vec(h.sgn);
        pin = upload_vec(h.pin);
        if (h.has_k) K = upload_vec(h.K_const);
    }
    void free_all() {
        if (rep) cudaFree(rep);
        if (sgn) cudaFree(sgn);
        if (pin) cudaFree(pin);
        if (K)   cudaFree(K);
    }
};

struct MpsGraphDev {
    int *var_round_dist = nullptr, *var_rep_begin = nullptr, *var_rep_idx = nullptr;
    int *rep_var = nullptr, *rep_bit_pos = nullptr, *rep_round_dist = nullptr;
    float *base_w = nullptr, *rep_boost_base_w = nullptr;
    u8 *sg_arity = nullptr, *sg_n_valid = nullptr, *sg_valid_bits = nullptr;
    int *sg_rep_idx = nullptr;
    MpsGroupDev add2, eq3, eq1, wsched, joint3;
    int *open_L_var = nullptr, *open_R_var = nullptr, *open_reg_id = nullptr, *open_win_idx = nullptr;
    i8  *open_L_sgn = nullptr, *open_R_sgn = nullptr;
    u8  *open_L_const = nullptr, *open_R_const = nullptr, *open_masks = nullptr;
    u32 *base_AL = nullptr, *base_AR = nullptr, *base_EL = nullptr, *base_ER = nullptr, *base_WL = nullptr, *base_WR = nullptr;
    int *round_win_idx = nullptr, *wsched_win_idx = nullptr;
    u32 *round_K = nullptr;
    u8  *round_T1_masks = nullptr;

    void upload(const MpsGraphHost &h, bool use_stiffness, float stiff_gain) {
        var_round_dist = upload_vec(h.var_round_dist);
        var_rep_begin  = upload_vec(h.var_rep_begin);
        var_rep_idx    = upload_vec(h.var_rep_idx);
        rep_var        = upload_vec(h.rep_var);
        rep_bit_pos    = upload_vec(h.rep_bit_pos);
        rep_round_dist = upload_vec(h.rep_round_dist);

        std::vector<float> bw(h.n_reps, 1.0f), bbw(h.n_reps, 1.0f);
        for (int r = 0; r < h.n_reps; ++r) {
            float w = 1.0f;
            if (use_stiffness) {
                float s = h.var_stiff[h.rep_var[r]];
                w = 1.0f + stiff_gain * s * s;
            }
            bw[r] = w;
            bbw[r] = w * (h.rep_is_mps[r] ? 1.15f : 0.85f);
        }
        base_w           = upload_vec(bw);
        rep_boost_base_w = upload_vec(bbw);

        sg_arity      = upload_vec(h.sg_arity);
        sg_n_valid    = upload_vec(h.sg_n_valid);
        sg_rep_idx    = upload_vec(h.sg_rep_idx);
        sg_valid_bits = upload_vec(h.sg_valid_bits);

        add2.upload(h.add2);
        eq3.upload(h.eq3);
        eq1.upload(h.eq1);
        wsched.upload(h.wsched);
        joint3.upload(h.joint3);

        open_L_var   = upload_vec(h.open_L_var);   open_L_sgn   = upload_vec(h.open_L_sgn);   open_L_const = upload_vec(h.open_L_const);
        open_R_var   = upload_vec(h.open_R_var);   open_R_sgn   = upload_vec(h.open_R_sgn);   open_R_const = upload_vec(h.open_R_const);
        open_masks   = upload_vec(h.open_masks);   open_reg_id  = upload_vec(h.open_reg_id);  open_win_idx = upload_vec(h.open_win_idx);
        base_AL      = upload_vec(h.base_AL);      base_AR      = upload_vec(h.base_AR);
        base_EL      = upload_vec(h.base_EL);      base_ER      = upload_vec(h.base_ER);
        base_WL      = upload_vec(h.base_WL);      base_WR      = upload_vec(h.base_WR);
        round_win_idx  = upload_vec(h.round_win_idx);
        round_K        = upload_vec(h.round_K);
        round_T1_masks = upload_vec(h.round_T1_masks);
        wsched_win_idx = upload_vec(h.wsched_win_idx);
    }

    void free_all() {
        auto f = [](auto *&p) { if (p) { cudaFree(p); p = nullptr; } };
        f(var_round_dist); f(var_rep_begin); f(var_rep_idx);
        f(rep_var); f(rep_bit_pos); f(rep_round_dist);
        f(base_w); f(rep_boost_base_w);
        f(sg_arity); f(sg_n_valid); f(sg_rep_idx); f(sg_valid_bits);
        add2.free_all(); eq3.free_all(); eq1.free_all(); wsched.free_all(); joint3.free_all();
        f(open_L_var); f(open_L_sgn); f(open_L_const);
        f(open_R_var); f(open_R_sgn); f(open_R_const);
        f(open_masks); f(open_reg_id); f(open_win_idx);
        f(base_AL); f(base_AR); f(base_EL); f(base_ER); f(base_WL); f(base_WR);
        f(round_win_idx); f(round_K); f(round_T1_masks); f(wsched_win_idx);
    }
};

// Host SplitMix64 for reproducible schedules & elitism selection
struct HostRng {
    u64 s;
    explicit HostRng(u64 seed) : s(seed) {}
    u64 next() {
        u64 z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }
    float uniform_f(float lo, float hi) { return lo + (hi - lo) * (float)uniform(); }
};

// Launch one complete P_B -> {P_A + RRR/RAAR} step onto stream
static void launch_one_iter(
    cudaStream_t stream,
    const MpsGraphHost &gh, const MpsGraphDev &gd,
    int B,
    float *d_x, float *d_vbar,
    const float *d_alpha_bit_env, const float *d_bnd_lut,
    const float *d_beta_cur, const float *d_omb_raar_cur,
    float *d_sq_diff
) {
    int bx256 = (B + 255) / 256;
    // 1. Exact P_B^W
    if (gh.n_vars > 0) {
        dim3 grid_pb(bx256, (gh.n_vars + 3) / 4);
        k_pb_consensus<<<grid_pb, 256, 0, stream>>>(
            B, gh.n_vars, d_x, d_vbar,
            gd.var_rep_begin, gd.var_rep_idx, gd.var_round_dist, gd.rep_bit_pos,
            gd.base_w, gd.rep_boost_base_w, d_alpha_bit_env, d_bnd_lut
        );
    }
    // 2. Exact P_A^{MPS, W} + fused RRR/RAAR update across all disjoint factor groups
    if (gh.n_eq1 > 0) {
        dim3 g1(bx256, gh.n_eq1);
        k_mps_eq1<<<g1, 256, 0, stream>>>(
            B, d_x, d_vbar, gd.rep_var, gd.rep_round_dist, gd.base_w, gd.rep_boost_base_w,
            d_alpha_bit_env, d_bnd_lut, d_beta_cur, d_omb_raar_cur,
            gd.eq1.rep, gd.eq1.sgn, gd.eq1.pin, gd.eq1.K, d_sq_diff
        );
    }
    if (gh.n_joint3 > 0) {
        dim3 gj((B + 31) / 32, gh.n_joint3);
        size_t smem_j3 = (30 * 2 * sizeof(float) + 32 * 30 * sizeof(u8)) * 32;
        k_mps_joint3<<<gj, 32, smem_j3, stream>>>(
            B, d_x, d_vbar, gd.rep_var, gd.rep_round_dist, gd.base_w, gd.rep_boost_base_w,
            d_alpha_bit_env, d_bnd_lut, d_beta_cur, d_omb_raar_cur,
            gd.joint3.rep, gd.joint3.sgn, gd.joint3.pin, gd.joint3.K, d_sq_diff
        );
    }
    if (gh.n_wsched_f > 0) {
        dim3 gw(bx256, gh.n_wsched_f);
        k_mps_wsched<<<gw, 256, 0, stream>>>(
            B, d_x, d_vbar, gd.rep_var, gd.rep_round_dist, gd.base_w, gd.rep_boost_base_w,
            d_alpha_bit_env, d_bnd_lut, d_beta_cur, d_omb_raar_cur,
            gd.wsched.rep, gd.wsched.sgn, gd.wsched.pin, d_sq_diff
        );
    }
    if (gh.n_eq3 > 0) {
        dim3 g3(bx256, gh.n_eq3);
        k_mps_eq3<<<g3, 256, 0, stream>>>(
            B, d_x, d_vbar, gd.rep_var, gd.rep_round_dist, gd.base_w, gd.rep_boost_base_w,
            d_alpha_bit_env, d_bnd_lut, d_beta_cur, d_omb_raar_cur,
            gd.eq3.rep, gd.eq3.sgn, gd.eq3.pin, d_sq_diff
        );
    }
    if (gh.n_add2 > 0) {
        dim3 g2(bx256, gh.n_add2);
        k_mps_add2<<<g2, 256, 0, stream>>>(
            B, d_x, d_vbar, gd.rep_var, gd.rep_round_dist, gd.base_w, gd.rep_boost_base_w,
            d_alpha_bit_env, d_bnd_lut, d_beta_cur, d_omb_raar_cur,
            gd.add2.rep, gd.add2.sgn, gd.add2.pin, d_sq_diff
        );
    }
    if (gh.n_sg > 0) {
        dim3 gsg(bx256, (gh.n_sg + 7) / 8);
        k_small_gates<<<gsg, 256, 0, stream>>>(
            B, gh.n_sg, d_x, d_vbar, gd.rep_var, gd.rep_bit_pos, gd.rep_round_dist,
            gd.base_w, gd.rep_boost_base_w, d_alpha_bit_env, d_bnd_lut,
            d_beta_cur, d_omb_raar_cur, gd.sg_arity, gd.sg_n_valid, gd.sg_rep_idx, gd.sg_valid_bits,
            d_sq_diff
        );
    }
}

// ============================================================================
// Mode 1: GPU Operator Exactness Test Harness (--test-ops)
// ============================================================================
static int run_test_ops_mode(const std::string &in_path, const std::string &out_path) {
    std::ifstream in(in_path, std::ios::binary);
    if (!in) { std::fprintf(stderr, "Cannot open %s\n", in_path.c_str()); return 1; }
    int hdr[4]; // op_kind, N, S, W
    in.read(reinterpret_cast<char *>(hdr), sizeof(hdr));
    int op_kind = hdr[0], N = hdr[1], S = hdr[2], W = hdr[3];
    std::vector<float> q((size_t)N * S * W);
    std::vector<i8> pin((size_t)N * S * W);
    std::vector<u32> K((size_t)N, 0u);
    in.read(reinterpret_cast<char *>(q.data()), (std::streamsize)(q.size() * sizeof(float)));
    in.read(reinterpret_cast<char *>(pin.data()), (std::streamsize)(pin.size() * sizeof(i8)));
    in.read(reinterpret_cast<char *>(K.data()), (std::streamsize)(K.size() * sizeof(u32)));

    float *d_q = upload_vec(q);
    i8 *d_pin = upload_vec(pin);
    u32 *d_K = upload_vec(K);
    u8 *d_bits = nullptr;
    float *d_sc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_bits, (size_t)N * S * W));
    CUDA_CHECK(cudaMalloc(&d_sc, (size_t)N * sizeof(float)));

    if (op_kind == 4) {
        size_t smem_j3 = (30 * 2 * sizeof(float) + 32 * 30 * sizeof(u8)) * 32;
        k_test_mps_joint3<<<(N + 31) / 32, 32, smem_j3>>>(N, W, d_q, d_pin, d_K, d_bits, d_sc);
    } else {
        k_test_mps_ops<<<(N + 255) / 256, 256>>>(op_kind, N, W, d_q, d_pin, d_K, d_bits, d_sc);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<u8> h_bits((size_t)N * S * W);
    std::vector<float> h_sc((size_t)N);
    CUDA_CHECK(cudaMemcpy(h_bits.data(), d_bits, h_bits.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_sc.data(), d_sc, h_sc.size() * sizeof(float), cudaMemcpyDeviceToHost));

    std::ofstream out(out_path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(h_sc.data()), (std::streamsize)(h_sc.size() * sizeof(float)));
    out.write(reinterpret_cast<const char *>(h_bits.data()), (std::streamsize)(h_bits.size() * sizeof(u8)));

    cudaFree(d_q); cudaFree(d_pin); cudaFree(d_K); cudaFree(d_bits); cudaFree(d_sc);
    return 0;
}

// ============================================================================
// Mode 2: Parity Evaluation & 1-Step Dynamics Verification (--parity)
// ============================================================================
static int run_parity_mode(const std::string &graph_path, const std::string &in_path, const std::string &out_path) {
    MpsGraphHost gh = load_mpsbin(graph_path);
    MpsGraphDev gd;
    gd.upload(gh, false, 0.0f);

    std::ifstream in(in_path, std::ios::binary);
    int hdr[3]; // B, do_step (0=eval vbar only, 1=run 1 step on x then eval), use_fwi
    float f_hdr[3]; // beta, raar_mix, fwi_frac
    in.read(reinterpret_cast<char *>(hdr), sizeof(hdr));
    in.read(reinterpret_cast<char *>(f_hdr), sizeof(f_hdr));
    int B = hdr[0], do_step = hdr[1], use_fwi = hdr[2];
    float beta = f_hdr[0], raar_mix = f_hdr[1], fwi_frac = f_hdr[2];

    std::vector<float> h_vbar((size_t)gh.n_vars * B, 0.0f);
    std::vector<float> h_x;
    if (do_step) {
        h_x.resize((size_t)gh.n_reps * B);
        in.read(reinterpret_cast<char *>(h_x.data()), (std::streamsize)(h_x.size() * sizeof(float)));
    } else {
        in.read(reinterpret_cast<char *>(h_vbar.data()), (std::streamsize)(h_vbar.size() * sizeof(float)));
    }

    float *d_vbar = upload_vec(h_vbar);
    float *d_x = do_step ? upload_vec(h_x) : nullptr;
    float *d_alpha_bit_env = nullptr, *d_bnd_lut = nullptr, *d_beta = nullptr, *d_omb = nullptr;
    float *d_sq = nullptr, *d_best_res = nullptr;
    int *d_cur_E = nullptr, *d_best_E = nullptr, *d_age = nullptr, *d_e0 = nullptr;
    u32 *d_best_L = nullptr, *d_best_R = nullptr;
    u8 *d_imp = nullptr;

    CUDA_CHECK(cudaMalloc(&d_cur_E, (size_t)B * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_best_E, (size_t)B * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_best_res, (size_t)B * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_best_L, (size_t)gh.n_open * B * sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_best_R, (size_t)gh.n_open * B * sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_imp, (size_t)B * sizeof(u8)));
    CUDA_CHECK(cudaMalloc(&d_age, (size_t)B * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_e0, sizeof(int)));
    std::vector<int> init_bE(B, 999999);
    std::vector<float> init_res(B, 999.0f);
    CUDA_CHECK(cudaMemcpy(d_best_E, init_bE.data(), (size_t)B * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_best_res, init_res.data(), (size_t)B * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_e0, 0, sizeof(int)));

    if (do_step) {
        CUDA_CHECK(cudaMalloc(&d_alpha_bit_env, (size_t)32 * B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bnd_lut, (size_t)9 * B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_beta, (size_t)B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_omb, (size_t)B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sq, (size_t)B * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_sq, 0, (size_t)B * sizeof(float)));

        std::vector<int> h_age(B, (int)std::round(fwi_frac * 1000.0f));
        std::vector<float> h_bs(B, beta), h_be(B, beta), h_rm(B, raar_mix);
        std::vector<float> h_fg(B, use_fwi ? 2.8f : 0.0f), h_fi(B, 1000.0f), h_ai(B, 1000.0f);
        CUDA_CHECK(cudaMemcpy(d_age, h_age.data(), (size_t)B * sizeof(int), cudaMemcpyHostToDevice));
        float *d_bs = upload_vec(h_bs), *d_be = upload_vec(h_be), *d_rm = upload_vec(h_rm);
        float *d_fg = upload_vec(h_fg), *d_fi = upload_vec(h_fi), *d_ai = upload_vec(h_ai);

        k_update_fwi_env<<<(B + 255) / 256, 256>>>(B, d_age, d_bs, d_be, d_rm, d_fg, d_fi, d_ai, d_alpha_bit_env, d_bnd_lut, d_beta, d_omb);
        launch_one_iter(0, gh, gd, B, d_x, d_vbar, d_alpha_bit_env, d_bnd_lut, d_beta, d_omb, d_sq);
        CUDA_CHECK(cudaDeviceSynchronize());
        cudaFree(d_bs); cudaFree(d_be); cudaFree(d_rm); cudaFree(d_fg); cudaFree(d_fi); cudaFree(d_ai);
    }

    int eval_bdim = (gh.n_win <= 24) ? 64 : 32;
    size_t smem_eval = (size_t)6 * gh.n_win * eval_bdim * sizeof(u32);
    k_eval_exact<<<(B + eval_bdim - 1) / eval_bdim, eval_bdim, smem_eval>>>(
        B, gh.n_win, gh.n_open, gh.n_rounds, gh.n_wsched, gh.has_t1_masks,
        gh.n_reps, 1, d_vbar,
        gd.open_L_var, gd.open_L_sgn, gd.open_L_const,
        gd.open_R_var, gd.open_R_sgn, gd.open_R_const,
        gd.open_masks, gd.open_reg_id, gd.open_win_idx,
        gd.base_AL, gd.base_AR, gd.base_EL, gd.base_ER, gd.base_WL, gd.base_WR,
        gd.round_win_idx, gd.round_K, gd.round_T1_masks, gd.wsched_win_idx,
        d_sq, d_cur_E, d_best_E, d_best_res, d_best_L, d_best_R, d_imp, d_age, d_e0, 0
    );
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int> h_E(B);
    std::vector<u32> h_oL((size_t)gh.n_open * B), h_oR((size_t)gh.n_open * B);
    CUDA_CHECK(cudaMemcpy(h_E.data(), d_cur_E, (size_t)B * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_oL.data(), d_best_L, h_oL.size() * sizeof(u32), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_oR.data(), d_best_R, h_oR.size() * sizeof(u32), cudaMemcpyDeviceToHost));

    std::ofstream out(out_path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(h_E.data()), (std::streamsize)(h_E.size() * sizeof(int)));
    out.write(reinterpret_cast<const char *>(h_oL.data()), (std::streamsize)(h_oL.size() * sizeof(u32)));
    out.write(reinterpret_cast<const char *>(h_oR.data()), (std::streamsize)(h_oR.size() * sizeof(u32)));
    if (do_step) {
        CUDA_CHECK(cudaMemcpy(h_x.data(), d_x, h_x.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_vbar.data(), d_vbar, h_vbar.size() * sizeof(float), cudaMemcpyDeviceToHost));
        out.write(reinterpret_cast<const char *>(h_x.data()), (std::streamsize)(h_x.size() * sizeof(float)));
        out.write(reinterpret_cast<const char *>(h_vbar.data()), (std::streamsize)(h_vbar.size() * sizeof(float)));
    }

    if (d_x) cudaFree(d_x);
    if (d_alpha_bit_env) cudaFree(d_alpha_bit_env);
    if (d_bnd_lut) cudaFree(d_bnd_lut);
    if (d_beta) cudaFree(d_beta);
    if (d_omb) cudaFree(d_omb);
    if (d_sq) cudaFree(d_sq);
    cudaFree(d_vbar); cudaFree(d_cur_E); cudaFree(d_best_E); cudaFree(d_best_res);
    cudaFree(d_best_L); cudaFree(d_best_R); cudaFree(d_imp); cudaFree(d_age); cudaFree(d_e0);
    gd.free_all();
    return 0;
}

// ============================================================================
// Mode 3: Full High-Throughput Production Solver (CUDA Graph + Elitism + Witness Dump)
// ============================================================================
struct SolveOpts {
    std::string graph_path;
    std::string algo = "rrr"; // rrr | raar | hybrid
    std::string out_json;
    std::string hit_dir;
    int B = 4096;
    int max_iters = 100000;
    int chunk_iters = 128;
    int eval_every = 16;
    int exchange_every = 4;
    int patience = 4;
    float beta = 0.50f;
    float beta_end = -1.0f;
    float elite_frac = 0.01f;
    float replace_frac = 0.30f;
    float cold_frac = 0.25f;
    double max_seconds = 30.0;
    u64 seed = 2026ULL;
    bool use_fwi = true;
    bool use_stiffness = false;
    bool warm_init = false;
    bool diverse_schedule = true;
    bool enable_elitism = true;
    bool stop_on_e0 = true;
    bool use_graph = true;
};

static void write_witness_json(
    const std::string &path, int E, int pid, int iter, double wall_s,
    int n_open, const std::vector<u32> &oL, const std::vector<u32> &oR
) {
    std::ofstream out(path);
    if (!out) return;
    out << "{\n";
    out << "  \"exact_E\": " << E << ",\n";
    out << "  \"particle_id\": " << pid << ",\n";
    out << "  \"iter\": " << iter << ",\n";
    out << "  \"wall_s\": " << wall_s << ",\n";
    out << "  \"open_L\": [";
    for (int i = 0; i < n_open; ++i) out << (i ? ", " : "") << oL[i];
    out << "],\n  \"open_R\": [";
    for (int i = 0; i < n_open; ++i) out << (i ? ", " : "") << oR[i];
    out << "]\n}\n";
}

static int run_solve_mode(const SolveOpts &opt) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    MpsGraphHost gh = load_mpsbin(opt.graph_path);
    MpsGraphDev gd;
    gd.upload(gh, opt.use_stiffness, 2.0f);

    int B = opt.B;
    int eval_every = std::max(1, opt.eval_every);
    int chunk_iters = std::max(eval_every, (opt.chunk_iters / eval_every) * eval_every);
    int n_eval_blocks = chunk_iters / eval_every;
    int fwi_iters_nom = std::max(chunk_iters, (int)(0.55 * std::min(opt.max_iters, 8000)));
    int anneal_iters_nom = std::max(chunk_iters, std::min(opt.max_iters, 8000));

    std::printf("==========================================================================\n");
    std::printf(" Blackwell Native CUDA MPS-Viterbi + FWI + RRR/RAAR Smasher\n");
    std::printf(" GPU       : %s (sm_%d%d, %d SMs, %.1f GiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    std::printf(" Graph     : mode=%s n_vars=%d n_reps=%d R=%d Wsched=%d sg=%d add2=%d eq3=%d eq1=%d ws=%d j3=%d\n",
                gh.mode ? "mps_joint3" : "mps_multi", gh.n_vars, gh.n_reps, gh.n_rounds, gh.n_wsched,
                gh.n_sg, gh.n_add2, gh.n_eq3, gh.n_eq1, gh.n_wsched_f, gh.n_joint3);
    std::printf(" Config    : B=%d algo=%s beta=%.3f beta_end=%.3f fwi=%d elitism=%d graph=%d budget=%.1fs\n",
                B, opt.algo.c_str(), opt.beta, opt.beta_end, (int)opt.use_fwi, (int)opt.enable_elitism,
                (int)opt.use_graph, opt.max_seconds);
    std::printf("==========================================================================\n");
    std::fflush(stdout);

    HostRng rng(opt.seed);

    // Initialize x [n_reps, B]
    std::vector<float> h_x((size_t)gh.n_reps * B);
    for (int r = 0; r < gh.n_reps; ++r) {
        int v = gh.rep_var[r];
        float ps = gh.var_prior_spin[v];
        float st = gh.var_stiff[v];
        for (int p = 0; p < B; ++p) {
            float u = rng.uniform_f(-1.0f, 1.0f);
            if (opt.warm_init) {
                float val = (0.4f + 0.5f * st) * ps + (0.65f - 0.35f * st) * u;
                h_x[(size_t)r * B + p] = std::max(-1.0f, std::min(1.0f, val));
            } else {
                h_x[(size_t)r * B + p] = u;
            }
        }
    }

    // Build per-particle schedules
    std::vector<float> h_bs(B), h_be(B), h_rm(B), h_fg(B), h_fi(B), h_ai(B);
    HostRng srng(opt.seed + 1337ULL);
    for (int p = 0; p < B; ++p) {
        if (!opt.diverse_schedule) {
            h_bs[p] = opt.beta;
            h_be[p] = (opt.beta_end > 0.0f) ? opt.beta_end : opt.beta;
            h_rm[p] = (opt.algo == "raar") ? 1.0f : 0.0f;
            h_fg[p] = opt.use_fwi ? 2.8f : 0.0f;
            h_fi[p] = (float)fwi_iters_nom;
            h_ai[p] = (float)anneal_iters_nom;
        } else {
            if (opt.algo == "rrr") {
                float lo = std::max(0.35f, opt.beta - 0.15f);
                float hi = std::min(0.88f, std::max(opt.beta + 0.25f, 0.80f));
                h_bs[p] = (p < std::max(1, B / 8)) ? opt.beta : srng.uniform_f(lo, hi);
                h_be[p] = h_bs[p];
                h_rm[p] = 0.0f;
            } else if (opt.algo == "raar") {
                float lo = std::max(0.75f, opt.beta - 0.06f);
                float hi = std::min(0.96f, opt.beta + 0.03f);
                h_bs[p] = (p < std::max(1, B / 8)) ? opt.beta : srng.uniform_f(lo, hi);
                float be_nom = (opt.beta_end > 0.0f) ? opt.beta_end : std::max(0.72f, opt.beta - 0.14f);
                h_be[p] = std::max(0.70f, std::min(0.96f, h_bs[p] - srng.uniform_f(0.0f, std::max(0.02f, opt.beta - be_nom + 0.04f))));
                h_rm[p] = 1.0f;
            } else { // hybrid: 70% RRR + 30% RAAR
                int n_rrr = (int)std::round(0.70 * B);
                if (p < n_rrr) {
                    h_bs[p] = srng.uniform_f(0.42f, 0.85f);
                    h_be[p] = h_bs[p];
                    h_rm[p] = 0.0f;
                } else {
                    h_bs[p] = srng.uniform_f(0.86f, 0.95f);
                    h_be[p] = srng.uniform_f(0.74f, 0.88f);
                    h_rm[p] = 1.0f;
                }
            }
            if (opt.use_fwi) {
                h_fg[p] = (srng.uniform() < 0.20) ? 0.0f : srng.uniform_f(1.6f, 3.4f);
                h_fi[p] = std::max(64.0f, srng.uniform_f(0.35f * fwi_iters_nom, 1.35f * fwi_iters_nom));
            } else {
                h_fg[p] = 0.0f;
                h_fi[p] = (float)fwi_iters_nom;
            }
            h_ai[p] = (float)anneal_iters_nom;
        }
    }

    // Allocate device state
    float *d_x = upload_vec(h_x);
    float *d_best_x = upload_vec(h_x);
    float *d_vbar = nullptr, *d_alpha_bit_env = nullptr, *d_bnd_lut = nullptr;
    float *d_beta_cur = nullptr, *d_omb_raar_cur = nullptr, *d_sq_diff = nullptr, *d_best_res = nullptr;
    CUDA_CHECK(cudaMalloc(&d_vbar,          (size_t)gh.n_vars * B * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_alpha_bit_env, (size_t)32 * B * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bnd_lut,       (size_t)9 * B * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_beta_cur,      (size_t)B * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_omb_raar_cur,  (size_t)B * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sq_diff,       (size_t)B * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_best_res,      (size_t)B * sizeof(float)));

    float *d_bs = upload_vec(h_bs), *d_be = upload_vec(h_be), *d_rm = upload_vec(h_rm);
    float *d_fg = upload_vec(h_fg), *d_fi = upload_vec(h_fi), *d_ai = upload_vec(h_ai);

    int *d_cur_E = nullptr, *d_best_E = nullptr, *d_age = nullptr, *d_e0_count = nullptr;
    u32 *d_best_L = nullptr, *d_best_R = nullptr;
    u8  *d_imp = nullptr;
    int *d_reseed_src = nullptr;
    u8  *d_reseed_tier = nullptr;
    i8  *d_var_flip = nullptr;

    CUDA_CHECK(cudaMalloc(&d_cur_E,       (size_t)B * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_best_E,      (size_t)B * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_age,         (size_t)B * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_e0_count,    sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_best_L,      (size_t)gh.n_open * B * sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_best_R,      (size_t)gh.n_open * B * sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_imp,         (size_t)B * sizeof(u8)));
    CUDA_CHECK(cudaMalloc(&d_reseed_src,  (size_t)B * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_reseed_tier, (size_t)B * sizeof(u8)));
    CUDA_CHECK(cudaMalloc(&d_var_flip,    (size_t)gh.n_vars * B * sizeof(i8)));

    std::vector<int> h_best_E(B, 99999), h_cur_E(B, 99999), h_prev_best_E(B, 99999), h_stall(B, 0);
    std::vector<float> h_best_res(B, 999.0f);
    CUDA_CHECK(cudaMemcpy(d_best_E, h_best_E.data(), (size_t)B * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_best_res, h_best_res.data(), (size_t)B * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_age, 0, (size_t)B * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_e0_count, 0, sizeof(int)));

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    int bx256 = (B + 255) / 256;
    int eval_bdim = (gh.n_win <= 24) ? 64 : 32;
    size_t smem_eval = (size_t)6 * gh.n_win * eval_bdim * sizeof(u32);

    auto launch_eval_block = [&](cudaStream_t st) {
        k_update_fwi_env<<<bx256, 256, 0, st>>>(
            B, d_age, d_bs, d_be, d_rm, d_fg, d_fi, d_ai,
            d_alpha_bit_env, d_bnd_lut, d_beta_cur, d_omb_raar_cur
        );
        for (int it = 0; it < eval_every - 1; ++it) {
            launch_one_iter(st, gh, gd, B, d_x, d_vbar, d_alpha_bit_env, d_bnd_lut, d_beta_cur, d_omb_raar_cur, nullptr);
        }
        CUDA_CHECK(cudaMemsetAsync(d_sq_diff, 0, (size_t)B * sizeof(float), st));
        launch_one_iter(st, gh, gd, B, d_x, d_vbar, d_alpha_bit_env, d_bnd_lut, d_beta_cur, d_omb_raar_cur, d_sq_diff);
        k_eval_exact<<<(B + eval_bdim - 1) / eval_bdim, eval_bdim, smem_eval, st>>>(
            B, gh.n_win, gh.n_open, gh.n_rounds, gh.n_wsched, gh.has_t1_masks,
            gh.n_reps, eval_every, d_vbar,
            gd.open_L_var, gd.open_L_sgn, gd.open_L_const,
            gd.open_R_var, gd.open_R_sgn, gd.open_R_const,
            gd.open_masks, gd.open_reg_id, gd.open_win_idx,
            gd.base_AL, gd.base_AR, gd.base_EL, gd.base_ER, gd.base_WL, gd.base_WR,
            gd.round_win_idx, gd.round_K, gd.round_T1_masks, gd.wsched_win_idx,
            d_sq_diff, d_cur_E, d_best_E, d_best_res, d_best_L, d_best_R, d_imp, d_age, d_e0_count, 1
        );
        dim3 gcp(bx256, (gh.n_reps + 7) / 8);
        k_copy_best_x<<<gcp, 256, 0, st>>>(B, gh.n_reps, d_x, d_best_x, d_imp);
    };

    // Optionally capture ONE chunk (n_eval_blocks * eval_every iterations) as a CUDA Graph!
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    if (opt.use_graph) {
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (int blk = 0; blk < n_eval_blocks; ++blk) launch_eval_block(stream);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
    }

    auto t_start = std::chrono::steady_clock::now();
    auto elap = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count(); };

    int global_best_E = 99999;
    float global_best_res = 999.0f;
    std::vector<u32> global_best_L(gh.n_open, 0u), global_best_R(gh.n_open, 0u);
    int total_iters = 0;
    int total_exchanges = 0;
    int e0_hits = 0;
    double first_e0_s = -1.0;

    struct TrajRec { int chunk, iter, best_E, p01_E, med_E, exch, cold; double wall_s, chunk_s, sweeps_s; float best_res; };
    std::vector<TrajRec> traj;

    int n_chunks = std::max(1, (opt.max_iters + chunk_iters - 1) / chunk_iters);
    std::vector<int> order(B), ranks(B), reseed_src(B);
    std::vector<u8> reseed_tier(B);
    std::vector<int> sorted_E(B);
    int K_elite   = std::max(1, (int)std::round(opt.elite_frac * B));
    int K_replace = std::max(0, (int)std::round(opt.replace_frac * B));
    int K_cold    = std::max(0, (int)std::round(opt.cold_frac * B));

    for (int ch = 1; ch <= n_chunks; ++ch) {
        if (elap() >= opt.max_seconds) break;
        double t_ch0 = elap();

        if (opt.use_graph) {
            CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
        } else {
            for (int blk = 0; blk < n_eval_blocks; ++blk) launch_eval_block(stream);
        }
        CUDA_CHECK(cudaMemcpyAsync(h_best_E.data(), d_best_E, (size_t)B * sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_cur_E.data(),  d_cur_E,  (size_t)B * sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_best_res.data(), d_best_res, (size_t)B * sizeof(float), cudaMemcpyDeviceToHost, stream));
        int h_e0_cnt = 0;
        CUDA_CHECK(cudaMemcpyAsync(&h_e0_cnt, d_e0_count, sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        double t_ch1 = elap();
        total_iters += chunk_iters;

        int min_bE = 999999, best_pid = 0;
        float min_res = 999.0f;
        for (int p = 0; p < B; ++p) {
            if (h_best_E[p] < h_prev_best_E[p]) h_stall[p] = 0;
            else h_stall[p]++;
            h_prev_best_E[p] = h_best_E[p];
            if (h_best_E[p] < min_bE) { min_bE = h_best_E[p]; best_pid = p; }
            if (h_best_res[p] < min_res) min_res = h_best_res[p];
        }
        if (min_res < global_best_res) global_best_res = min_res;

        if (min_bE < global_best_E) {
            global_best_E = min_bE;
            for (int i = 0; i < gh.n_open; ++i) {
                CUDA_CHECK(cudaMemcpy(&global_best_L[i], d_best_L + (size_t)i * B + best_pid, sizeof(u32), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&global_best_R[i], d_best_R + (size_t)i * B + best_pid, sizeof(u32), cudaMemcpyDeviceToHost));
            }
            if (global_best_E == 0) {
                e0_hits++;
                if (first_e0_s < 0.0) first_e0_s = t_ch1;
                if (!opt.hit_dir.empty()) {
                    char buf[256];
                    std::snprintf(buf, sizeof(buf), "%s/hit_E0_iter%d_pid%d.json", opt.hit_dir.c_str(), total_iters, best_pid);
                    write_witness_json(buf, 0, best_pid, total_iters, t_ch1, gh.n_open, global_best_L, global_best_R);
                }
            }
        }

        // Top-1% Population Elitism / Replica Exchange
        int n_exch = 0, n_cold = 0;
        if (opt.enable_elitism && global_best_E > 0 && (ch % opt.exchange_every == 0)) {
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                if (h_best_E[a] != h_best_E[b]) return h_best_E[a] < h_best_E[b];
                return h_cur_E[a] < h_cur_E[b];
            });
            for (int rk = 0; rk < B; ++rk) ranks[order[rk]] = rk;
            for (int p = 0; p < B; ++p) {
                reseed_src[p] = -1;
                reseed_tier[p] = 0u;
                if (ranks[p] < K_elite || h_best_E[p] == 0) continue;
                bool is_explorer = (p >= B - K_cold);
                if (!is_explorer && ranks[p] >= B - K_replace && h_stall[p] >= opt.patience) {
                    int e_pick = order[(int)(rng.next() % (u64)K_elite)];
                    reseed_src[p] = e_pick;
                    int rmod = p % 20;
                    reseed_tier[p] = (rmod < 8) ? 0u : ((rmod < 15) ? 1u : 2u); // 40% micro, 35% local, 25% macro
                    h_stall[p] = 0;
                    h_prev_best_E[p] = 99999;
                    n_exch++;
                } else if (is_explorer && h_stall[p] >= opt.patience * 2) {
                    reseed_src[p] = -2;
                    reseed_tier[p] = 2u;
                    h_stall[p] = 0;
                    h_prev_best_E[p] = 99999;
                    n_cold++;
                }
            }
            if (n_exch > 0 || n_cold > 0) {
                total_exchanges++;
                u64 step_seed = opt.seed ^ ((u64)ch * 0xd6e8feb86659fd93ULL);
                CUDA_CHECK(cudaMemcpyAsync(d_reseed_src,  reseed_src.data(),  (size_t)B * sizeof(int), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_reseed_tier, reseed_tier.data(), (size_t)B * sizeof(u8),  cudaMemcpyHostToDevice, stream));
                dim3 gvf(bx256, (gh.n_vars + 7) / 8);
                k_elitism_var_flips<<<gvf, 256, 0, stream>>>(B, gh.n_vars, step_seed, d_reseed_src, d_reseed_tier, d_var_flip);
                dim3 gax(bx256, (gh.n_reps + 7) / 8);
                k_elitism_apply_x<<<gax, 256, 0, stream>>>(B, gh.n_reps, step_seed, d_x, d_best_x, gd.rep_var, d_reseed_src, d_reseed_tier, d_var_flip);
                k_elitism_update_meta<<<bx256, 256, 0, stream>>>(B, d_reseed_src, d_reseed_tier, d_age, d_best_E);
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
        }

        // Percentiles & telemetry
        sorted_E = h_best_E;
        std::sort(sorted_E.begin(), sorted_E.end());
        int p01_E = sorted_E[std::max(0, (int)(0.01 * B))];
        int med_E = sorted_E[B / 2];
        double dt = std::max(1e-6, t_ch1 - t_ch0);
        double sweeps_s = ((double)B * chunk_iters) / dt;
        traj.push_back({ch, total_iters, global_best_E, p01_E, med_E, n_exch, n_cold, t_ch1, dt, sweeps_s, global_best_res});

        if (ch <= 3 || ch % 10 == 0 || global_best_E == 0 || (ch == n_chunks)) {
            std::printf("  [chunk %4d | iter %7d | %6.2fs] best_E=%3d p01=%3d med=%3d res=%.4f rate=%6.2fM sweeps/s (%.1f it/s) exch=%d/%d\n",
                        ch, total_iters, t_ch1, global_best_E, p01_E, med_E, global_best_res,
                        sweeps_s / 1e6, (double)chunk_iters / dt, n_exch, n_cold);
            std::fflush(stdout);
        }

        if (opt.stop_on_e0 && global_best_E == 0) break;
    }

    double total_wall = elap();
    double steady_dt = 0.0;
    int steady_iters = 0;
    for (size_t i = (traj.size() > 1 ? 1 : 0); i < traj.size(); ++i) {
        steady_dt += traj[i].chunk_s;
        steady_iters += chunk_iters;
    }
    double steady_iters_s = (steady_dt > 0.0) ? ((double)steady_iters / steady_dt) : ((double)total_iters / std::max(1e-6, total_wall));
    double steady_sweeps_s = steady_iters_s * (double)B;

    std::printf("[DONE] best_E=%d wall=%.3fs iters=%d steady=%.1f iters/s (%.2fM particle-sweeps/s) first_e0=%.3fs\n",
                global_best_E, total_wall, total_iters, steady_iters_s, steady_sweeps_s / 1e6, first_e0_s);

    if (!opt.out_json.empty()) {
        std::ofstream jo(opt.out_json);
        jo << "{\n";
        jo << "  \"gpu_name\": \"" << prop.name << "\",\n";
        jo << "  \"sm\": \"sm_" << prop.major << prop.minor << "\",\n";
        jo << "  \"sm_count\": " << prop.multiProcessorCount << ",\n";
        jo << "  \"mode\": \"" << (gh.mode ? "mps_joint3" : "mps_multi") << "\",\n";
        jo << "  \"algo\": \"" << opt.algo << "\",\n";
        jo << "  \"beta\": " << opt.beta << ",\n";
        jo << "  \"beta_end\": " << opt.beta_end << ",\n";
        jo << "  \"use_fwi\": " << (opt.use_fwi ? "true" : "false") << ",\n";
        jo << "  \"enable_elitism\": " << (opt.enable_elitism ? "true" : "false") << ",\n";
        jo << "  \"batch_size\": " << B << ",\n";
        jo << "  \"n_vars\": " << gh.n_vars << ",\n";
        jo << "  \"n_reps\": " << gh.n_reps << ",\n";
        jo << "  \"iters_completed\": " << total_iters << ",\n";
        jo << "  \"total_particle_sweeps\": " << ((u64)total_iters * (u64)B) << ",\n";
        jo << "  \"total_wall_s\": " << total_wall << ",\n";
        jo << "  \"first_e0_s\": " << first_e0_s << ",\n";
        jo << "  \"steady_iters_per_s\": " << steady_iters_s << ",\n";
        jo << "  \"steady_particle_sweeps_per_s\": " << steady_sweeps_s << ",\n";
        jo << "  \"best_E\": " << global_best_E << ",\n";
        jo << "  \"best_res\": " << global_best_res << ",\n";
        jo << "  \"e0_hits\": " << e0_hits << ",\n";
        jo << "  \"total_exchanges\": " << total_exchanges << ",\n";
        jo << "  \"best_open_L\": [";
        for (int i = 0; i < gh.n_open; ++i) jo << (i ? ", " : "") << global_best_L[i];
        jo << "],\n  \"best_open_R\": [";
        for (int i = 0; i < gh.n_open; ++i) jo << (i ? ", " : "") << global_best_R[i];
        jo << "],\n  \"trajectory\": [\n";
        for (size_t i = 0; i < traj.size(); ++i) {
            const auto &tr = traj[i];
            jo << "    {\"chunk\": " << tr.chunk << ", \"iter\": " << tr.iter
               << ", \"wall_s\": " << tr.wall_s << ", \"chunk_s\": " << tr.chunk_s
               << ", \"best_E\": " << tr.best_E << ", \"p01_E\": " << tr.p01_E
               << ", \"med_E\": " << tr.med_E << ", \"best_res\": " << tr.best_res
               << ", \"sweeps_per_s\": " << tr.sweeps_s << ", \"exch\": " << tr.exch
               << ", \"cold\": " << tr.cold << "}" << (i + 1 < traj.size() ? "," : "") << "\n";
        }
        jo << "  ]\n}\n";
    }

    if (graph_exec) cudaGraphExecDestroy(graph_exec);
    if (graph) cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    cudaFree(d_x); cudaFree(d_best_x); cudaFree(d_vbar);
    cudaFree(d_alpha_bit_env); cudaFree(d_bnd_lut); cudaFree(d_beta_cur); cudaFree(d_omb_raar_cur);
    cudaFree(d_sq_diff); cudaFree(d_best_res);
    cudaFree(d_bs); cudaFree(d_be); cudaFree(d_rm); cudaFree(d_fg); cudaFree(d_fi); cudaFree(d_ai);
    cudaFree(d_cur_E); cudaFree(d_best_E); cudaFree(d_age); cudaFree(d_e0_count);
    cudaFree(d_best_L); cudaFree(d_best_R); cudaFree(d_imp);
    cudaFree(d_reseed_src); cudaFree(d_reseed_tier); cudaFree(d_var_flip);
    gd.free_all();
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 4 && std::string(argv[1]) == "--test-ops") {
        return run_test_ops_mode(argv[2], argv[3]);
    }
    if (argc >= 5 && std::string(argv[1]) == "--parity") {
        return run_parity_mode(argv[2], argv[3], argv[4]);
    }
    SolveOpts opt;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char *flag) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", flag); std::exit(1); }
            return std::string(argv[++i]);
        };
        if (a == "--graph")           opt.graph_path = need("--graph");
        else if (a == "--algo")       opt.algo = need("--algo");
        else if (a == "--out-json")   opt.out_json = need("--out-json");
        else if (a == "--hit-dir")    opt.hit_dir = need("--hit-dir");
        else if (a == "--batch-size") opt.B = std::atoi(need("--batch-size").c_str());
        else if (a == "--max-iters")  opt.max_iters = std::atoi(need("--max-iters").c_str());
        else if (a == "--chunk-iters") opt.chunk_iters = std::atoi(need("--chunk-iters").c_str());
        else if (a == "--eval-every") opt.eval_every = std::atoi(need("--eval-every").c_str());
        else if (a == "--exchange-every") opt.exchange_every = std::atoi(need("--exchange-every").c_str());
        else if (a == "--patience")   opt.patience = std::atoi(need("--patience").c_str());
        else if (a == "--beta")       opt.beta = std::strtof(need("--beta").c_str(), nullptr);
        else if (a == "--beta-end")   opt.beta_end = std::strtof(need("--beta-end").c_str(), nullptr);
        else if (a == "--elite-frac") opt.elite_frac = std::strtof(need("--elite-frac").c_str(), nullptr);
        else if (a == "--replace-frac") opt.replace_frac = std::strtof(need("--replace-frac").c_str(), nullptr);
        else if (a == "--max-seconds") opt.max_seconds = std::strtod(need("--max-seconds").c_str(), nullptr);
        else if (a == "--seed")       opt.seed = std::strtoull(need("--seed").c_str(), nullptr, 10);
        else if (a == "--no-fwi")     opt.use_fwi = false;
        else if (a == "--stiffness")  opt.use_stiffness = true;
        else if (a == "--warm-init")  opt.warm_init = true;
        else if (a == "--no-diverse") opt.diverse_schedule = false;
        else if (a == "--no-elitism") opt.enable_elitism = false;
        else if (a == "--keep-going") opt.stop_on_e0 = false;
        else if (a == "--no-graph")   opt.use_graph = false;
        else { std::fprintf(stderr, "Unknown arg: %s\n", a.c_str()); return 1; }
    }
    if (opt.graph_path.empty()) {
        std::fprintf(stderr, "Usage: %s --graph <file.mpsbin> [options]\n", argv[0]);
        return 1;
    }
    return run_solve_mode(opt);
}
