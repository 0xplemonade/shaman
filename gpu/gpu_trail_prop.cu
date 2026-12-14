// gpu_trail_prop.cu — Pure-GPU 4-Bitplane Generalized-Condition SHA-256 Propagator,
// Parallel LNS / Cube-and-Conquer Filter, and Warp-Cooperative Kogge-Stone Benchmark.
//
// Targets:
//   - Primary:  NVIDIA RTX PRO 6000 Blackwell / RTX 5090 (sm_120, CUDA 12.8+)
//   - Datacenter/Colab: H100 (sm_90), L4 (sm_89), A100 (sm_80), GTX 1070 Ti (sm_61)
//
// Compile examples:
//   RTX PRO 6000 / RTX 5090 (Blackwell):
//     nvcc -O3 -std=c++17 -arch=sm_120 --ptxas-options=-v gpu_trail_prop.cu -o gpu_trail_prop_sm120
//   Local GTX 1070 Ti (Pascal):
//     nvcc -O3 -std=c++17 -arch=sm_61  --ptxas-options=-v gpu_trail_prop.cu -o gpu_trail_prop_sm61
//   Multi-arch Colab fatbinary:
//     nvcc -O3 -std=c++17 \
//       -gencode arch=compute_80,code=sm_80 \
//       -gencode arch=compute_89,code=sm_89 \
//       -gencode arch=compute_90,code=sm_90 \
//       -gencode arch=compute_120,code=sm_120 \
//       gpu_trail_prop.cu -o gpu_trail_prop
//
// Implements & benchmarks BOTH GPU architectural mappings head-to-head:
//   1. Mapping B (1 thread = 1 state, 4-bitplane word-parallel LOP3.LUT + SHF.R):
//      - Kernel 1A: Full 39/40-step SHA-256 LNS / Cube-and-Conquer filter with
//        warp-aggregated compaction (__ballot_sync / __popc / single leader atomicAdd).
//      - Kernel 1B: Shared-memory-resident 40-step message-schedule propagator
//        (640 B/thread -> 40 KB/block in SMEM, zero global memory traffic inside loop).
//   2. Mapping A (1 warp = 1 state, register-resident 32-lane Kogge-Stone bmul4):
//      - Kernel 2: Exact 32-bit modular addition carry-pair DP via 5-step warp-shuffle
//        Kogge-Stone + 8 KB constant-memory transition LUT, verified bit-exact against
//        sha256_4bp::prop_add and benchmarked for exact warp-cooperative throughput.

#include "sha256_4bp.cuh"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cassert>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace sha256_4bp;

#define CUDA_CHECK(call) do {                                                        \
    cudaError_t err__ = (call);                                                      \
    if (err__ != cudaSuccess) {                                                      \
        std::fprintf(stderr, "CUDA error at %s:%d: %s\n",                            \
                     __FILE__, __LINE__, cudaGetErrorString(err__));                 \
        std::exit(1);                                                                \
    }                                                                                \
} while (0)

// ---------------------------------------------------------------------------
// Constant memory: base characteristic state + branching descriptor + Mapping A LUT
// ---------------------------------------------------------------------------
__constant__ TrailState4BP c_base_state;
__constant__ Word4BP       c_base_sched[MAX_STEPS];

struct BranchBit {
    uint8_t reg;  // 0 = A (index step+4), 1 = E (index step+4), 2 = W (index step)
    uint8_t step; // word index inside array
    uint8_t bit;  // 0..31
    uint8_t pad;
};

static constexpr int MAX_BRANCH_BITS = 16;
__constant__ BranchBit c_branch_bits[MAX_BRANCH_BITS];

// Mapping A: 8 KB constant-memory LUT for 4x4 carry-pair transition matrix M[mx][my][mz]
// Index = (mx << 8) | (my << 4) | mz  (16^3 = 4096 entries x 2 bytes = 8 KB)
__constant__ uint16_t c_add_mat_lut[4096];

struct CubeResult {
    uint32_t branch_id;
    uint16_t sweeps;
    uint16_t fixed_val_bits;
    uint32_t domain_size;
};

__device__ __forceinline__ void apply_bit_choice(Word4BP &w, uint8_t bit, uint32_t mask4) {
    uint32_t clr = ~(1u << bit);
    w.m00 = (w.m00 & clr) | (((mask4 >> 0) & 1u) << bit);
    w.m01 = (w.m01 & clr) | (((mask4 >> 1) & 1u) << bit);
    w.m10 = (w.m10 & clr) | (((mask4 >> 2) & 1u) << bit);
    w.m11 = (w.m11 & clr) | (((mask4 >> 3) & 1u) << bit);
}

// ---------------------------------------------------------------------------
// Kernel 1A (Mapping B): Full 39/40-Step 4-Bitplane LNS / Cube Filter
// 1 thread = 1 candidate cube / LNS branch, warp-compacted survivor output.
// ---------------------------------------------------------------------------
__global__ void kernel_4bp_full_cube_filter(
    uint32_t n_branches,
    int n_branch_bits,
    int n_steps,
    int comp_lo,
    int comp_hi,
    int max_sweeps,
    int mode_val_split,   // 0: split bit into {'0'(0x1), '1'(0x8)} (2^k); 1: split into {'=', 'u', 'n'} (base-3)
    CubeResult *__restrict__ out_survivors,
    uint32_t *__restrict__ out_count,
    uint32_t max_out,
    uint64_t *__restrict__ total_sweeps_acc
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    bool active = (tid < n_branches);
    bool survived = false;
    int sweeps = 0;
    uint16_t fixed_vals = 0;
    uint32_t dom_sz = 0;

    if (active) {
        // Load base state from read-only constant cache into per-thread local/L1/L2 buffer
        TrailState4BP st = c_base_state;

        // Apply candidate cube/LNS branch decisions
        uint32_t code = tid;
        for (int k = 0; k < n_branch_bits; ++k) {
            BranchBit bb = c_branch_bits[k];
            uint32_t choice_mask;
            if (mode_val_split == 0) {
                choice_mask = (code & 1u) ? 0x8u : 0x1u; // '1' vs '0'
                code >>= 1;
            } else {
                uint32_t r = code % 3u;
                code /= 3u;
                choice_mask = (r == 0u) ? 0x9u : ((r == 1u) ? 0x4u : 0x2u); // '=', 'u', 'n'
            }
            Word4BP *target = (bb.reg == 0) ? &st.A[bb.step]
                            : ((bb.reg == 1) ? &st.E[bb.step] : &st.W[bb.step]);
            // Intersect with existing mask so we never widen an already-constrained bit
            Word4BP tmp = Word4BP::any();
            apply_bit_choice(tmp, bb.bit, choice_mask);
            uint32_t dummy = 0;
            if (target->intersect(tmp, dummy)) {
                sweeps = 0;
                goto done_prop;
            }
        }

        if (!propagate_full(st, n_steps, comp_lo, comp_hi, max_sweeps, &sweeps)) {
            survived = true;
            uint32_t fv = 0, ds = 0;
            for (int t = comp_lo; t <= comp_hi; ++t) {
                fv += st.A[t + 4].count_fixed_val_bits() + st.E[t + 4].count_fixed_val_bits();
                ds += st.A[t + 4].total_domain_size() + st.E[t + 4].total_domain_size();
            }
            fixed_vals = (uint16_t)fv;
            dom_sz = ds;
        }
    }

done_prop:
    // Warp-aggregated compaction (__ballot_sync + __popc + 1 leader atomicAdd per warp)
    unsigned smask = __ballot_sync(0xFFFFFFFFu, survived);
    if (smask) {
        int lane = threadIdx.x & 31;
        int leader = __ffs(smask) - 1;
        uint32_t base = 0;
        if (lane == leader) {
            base = atomicAdd(out_count, (uint32_t)__popc(smask));
        }
        base = __shfl_sync(0xFFFFFFFFu, base, leader);
        uint32_t rank = (uint32_t)__popc(smask & ((1u << lane) - 1u));
        if (survived && (base + rank) < max_out) {
            out_survivors[base + rank] = {tid, (uint16_t)sweeps, fixed_vals, dom_sz};
        }
    }

    // Warp-reduced sweep telemetry (avoids global atomic storm)
    unsigned sw_sum = (unsigned)sweeps;
    for (int off = 16; off > 0; off >>= 1) {
        sw_sum += __shfl_down_sync(0xFFFFFFFFu, sw_sum, off);
    }
    if ((threadIdx.x & 31) == 0 && sw_sum > 0) {
        atomicAdd((unsigned long long *)total_sweeps_acc, (unsigned long long)sw_sum);
    }
}

// ---------------------------------------------------------------------------
// Kernel 1B (Mapping B, SMEM-Resident): 40-Step Schedule-Only 4-Bitplane Propagator
// Stores W[0..39] (640 bytes/thread) directly in Shared Memory!
// 64 threads/block x 640 B = 40 KB SMEM -> fits in sm_61 (48 KB) and sm_120 (128 KB, 2+ blocks/SM).
// ---------------------------------------------------------------------------
static constexpr int SCHED_BLOCK_THREADS = 64;

__global__ void kernel_4bp_sched_smem(
    uint32_t n_branches,
    int n_branch_bits,
    int n_steps,
    int max_sweeps,
    int mode_val_split,
    CubeResult *__restrict__ out_survivors,
    uint32_t *__restrict__ out_count,
    uint32_t max_out,
    uint64_t *__restrict__ total_sweeps_acc
) {
    __shared__ Word4BP s_W[SCHED_BLOCK_THREADS][MAX_STEPS];

    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    Word4BP *W = s_W[threadIdx.x];

    bool active = (tid < n_branches);
    bool survived = false;
    int sweeps = 0;
    uint16_t fixed_vals = 0;
    uint32_t dom_sz = 0;

    if (active) {
        for (int t = 0; t < MAX_STEPS; ++t) W[t] = c_base_sched[t];

        uint32_t code = tid;
        for (int k = 0; k < n_branch_bits; ++k) {
            BranchBit bb = c_branch_bits[k];
            uint32_t choice_mask;
            if (mode_val_split == 0) {
                choice_mask = (code & 1u) ? 0x8u : 0x1u;
                code >>= 1;
            } else {
                uint32_t r = code % 3u;
                code /= 3u;
                choice_mask = (r == 0u) ? 0x9u : ((r == 1u) ? 0x4u : 0x2u);
            }
            Word4BP tmp = Word4BP::any();
            apply_bit_choice(tmp, bb.bit, choice_mask);
            uint32_t dummy = 0;
            if (W[bb.step].intersect(tmp, dummy)) {
                sweeps = 0;
                goto done_sched;
            }
        }

        if (!propagate_schedule_only(W, n_steps, max_sweeps, &sweeps)) {
            survived = true;
            uint32_t fv = 0, ds = 0;
            for (int t = 0; t < n_steps; ++t) {
                fv += W[t].count_fixed_val_bits();
                ds += W[t].total_domain_size();
            }
            fixed_vals = (uint16_t)fv;
            dom_sz = ds;
        }
    }

done_sched:
    unsigned smask = __ballot_sync(0xFFFFFFFFu, survived);
    if (smask) {
        int lane = threadIdx.x & 31;
        int leader = __ffs(smask) - 1;
        uint32_t base = 0;
        if (lane == leader) {
            base = atomicAdd(out_count, (uint32_t)__popc(smask));
        }
        base = __shfl_sync(0xFFFFFFFFu, base, leader);
        uint32_t rank = (uint32_t)__popc(smask & ((1u << lane) - 1u));
        if (survived && (base + rank) < max_out) {
            out_survivors[base + rank] = {tid, (uint16_t)sweeps, fixed_vals, dom_sz};
        }
    }

    unsigned sw_sum = (unsigned)sweeps;
    for (int off = 16; off > 0; off >>= 1) {
        sw_sum += __shfl_down_sync(0xFFFFFFFFu, sw_sum, off);
    }
    if ((threadIdx.x & 31) == 0 && sw_sum > 0) {
        atomicAdd((unsigned long long *)total_sweeps_acc, (unsigned long long)sw_sum);
    }
}

// ---------------------------------------------------------------------------
// Mapping A (1 Warp = 1 State): Register-Resident 32-Lane Kogge-Stone bmul4 ADD
// Lane t (0..31) owns bit t of (X, Y, Z) as 4-bit nibbles (mx, my, mz).
// ---------------------------------------------------------------------------

// Branchless 4x4 Boolean matrix product A * B packed in low 16 bits (row i, col j -> bit 4*i+j)
__device__ __forceinline__ uint32_t bmul4(uint32_t A, uint32_t B) {
    uint32_t r0 = ((B >>  0) & 0xFu) * 0x1111u;
    uint32_t r1 = ((B >>  4) & 0xFu) * 0x1111u;
    uint32_t r2 = ((B >>  8) & 0xFu) * 0x1111u;
    uint32_t r3 = ((B >> 12) & 0xFu) * 0x1111u;
    uint32_t c0 = ((A >>  0) & 0x1111u) * 0xFu;
    uint32_t c1 = ((A >>  1) & 0x1111u) * 0xFu;
    uint32_t c2 = ((A >>  2) & 0x1111u) * 0xFu;
    uint32_t c3 = ((A >>  3) & 0x1111u) * 0xFu;
    return lop3_and_or(c0, r0, lop3_and_or(c1, r1, lop3_and_or(c2, r2, c3 & r3)));
}

// Exact warp-cooperative 32-bit modular addition Z = X + Y (mod 2^32).
// Returns true (uniform across warp) iff contradiction detected at any bit.
__device__ __forceinline__ bool warp_prop_add(uint32_t &mx, uint32_t &my, uint32_t &mz, int lane) {
    uint32_t M = c_add_mat_lut[(mx << 8) | (my << 4) | mz];

    // Forward Kogge-Stone prefix product P[t] = M[0] * ... * M[t] (5 warp shuffles)
    uint32_t P = M;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, P, d);
        if (lane >= d) P = bmul4(prev, P);
    }
    uint32_t P_prev = __shfl_up_sync(0xFFFFFFFFu, P, 1);
    uint32_t cin_mask = (lane == 0) ? 0x1u : (P_prev & 0xFu);

    // Backward Kogge-Stone suffix product S[t] = M[t] * ... * M[31] (5 warp shuffles)
    uint32_t S = M;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        uint32_t next = __shfl_down_sync(0xFFFFFFFFu, S, d);
        if (lane + d < 32) S = bmul4(S, next);
    }
    uint32_t S_next = __shfl_down_sync(0xFFFFFFFFu, S, 1);
    uint32_t cout_mask = 0xFu;
    if (lane < 31) {
        cout_mask = (((S_next >>  0) & 0xFu) ? 1u : 0u)
                  | (((S_next >>  4) & 0xFu) ? 2u : 0u)
                  | (((S_next >>  8) & 0xFu) ? 4u : 0u)
                  | (((S_next >> 12) & 0xFu) ? 8u : 0u);
    }

    // Lane-local exact refinement of (mx, my, mz) given (cin_mask, cout_mask)
    uint32_t nx = 0, ny = 0, nz = 0;
    #pragma unroll
    for (int cin = 0; cin < 4; ++cin) {
        if (!((cin_mask >> cin) & 1u)) continue;
        int cL = cin >> 1, cR = cin & 1;
        #pragma unroll
        for (int px = 0; px < 4; ++px) {
            if (!((mx >> px) & 1u)) continue;
            int xL = px >> 1, xR = px & 1;
            #pragma unroll
            for (int py = 0; py < 4; ++py) {
                if (!((my >> py) & 1u)) continue;
                int sL = xL + (py >> 1) + cL;
                int sR = xR + (py & 1) + cR;
                int pz = ((sL & 1) << 1) | (sR & 1);
                int co = ((sL >> 1) << 1) | (sR >> 1);
                if (((mz >> pz) & 1u) && ((cout_mask >> co) & 1u)) {
                    nx |= 1u << px;
                    ny |= 1u << py;
                    nz |= 1u << pz;
                }
            }
        }
    }
    mx = nx; my = ny; mz = nz;
    return __any_sync(0xFFFFFFFFu, (nx == 0u) || (ny == 0u) || (nz == 0u));
}

// Kernel 2A: Parity verification of Mapping A (warp_prop_add) on N 32-bit addition instances
__global__ void kernel_warp_add_verify(
    const Word4BP *__restrict__ in_x,
    const Word4BP *__restrict__ in_y,
    const Word4BP *__restrict__ in_z,
    Word4BP *__restrict__ out_x,
    Word4BP *__restrict__ out_y,
    Word4BP *__restrict__ out_z,
    uint8_t *__restrict__ out_conf,
    int n_instances
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_instances) return;

    auto extract = [lane](const Word4BP &w) -> uint32_t {
        return (((w.m00 >> lane) & 1u) << 0)
             | (((w.m01 >> lane) & 1u) << 1)
             | (((w.m10 >> lane) & 1u) << 2)
             | (((w.m11 >> lane) & 1u) << 3);
    };

    uint32_t mx = extract(in_x[warp_id]);
    uint32_t my = extract(in_y[warp_id]);
    uint32_t mz = extract(in_z[warp_id]);
    bool conf = warp_prop_add(mx, my, mz, lane);

    auto pack = [&](uint32_t m) -> Word4BP {
        return {
            __ballot_sync(0xFFFFFFFFu, (m >> 0) & 1u),
            __ballot_sync(0xFFFFFFFFu, (m >> 1) & 1u),
            __ballot_sync(0xFFFFFFFFu, (m >> 2) & 1u),
            __ballot_sync(0xFFFFFFFFu, (m >> 3) & 1u)
        };
    };
    Word4BP ox = pack(mx), oy = pack(my), oz = pack(mz);
    if (lane == 0) {
        out_x[warp_id] = ox;
        out_y[warp_id] = oy;
        out_z[warp_id] = oz;
        out_conf[warp_id] = conf ? 1 : 0;
    }
}

// Kernel 2B: Throughput micro-benchmark of Mapping A (1 warp = 1 state, register-resident
// Kogge-Stone 32-bit ADD calls, matching Pick 3 of neon_gpu_view.md)
__global__ void kernel_warp_add_bench(int n_iters, uint32_t *__restrict__ sink) {
    int lane = threadIdx.x & 31;
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t mx = 0x9u; // '='
    uint32_t my = ((lane + gid) & 3u) == 0u ? 0x4u : 0x9u; // sparse 'u'
    uint32_t mz = 0xFu; // '?'
    uint32_t acc = 0;
    for (int it = 0; it < n_iters; ++it) {
        uint32_t x = mx, y = my, z = mz;
        bool c = warp_prop_add(x, y, z, lane);
        acc ^= (x << 8) | (y << 4) | z | (c ? 1u : 0u);
        // Perturb slightly so compiler cannot hoist loop
        my = ((my ^ (acc & 0xFu)) | 0x1u) & 0xFu;
        mz = 0xFu;
    }
    if (lane == 0) sink[gid >> 5] = acc;
}

// ---------------------------------------------------------------------------
// Host helpers: build LUT, load public 20-step SFS & generic 40-step schedule, verify GPU == CPU bit-exact!
// ---------------------------------------------------------------------------

static void init_add_mat_lut() {
    uint16_t lut[4096];
    for (int mx = 0; mx < 16; ++mx)
    for (int my = 0; my < 16; ++my)
    for (int mz = 0; mz < 16; ++mz) {
        uint16_t mat = 0;
        for (int cin = 0; cin < 4; ++cin) {
            int cL = cin >> 1, cR = cin & 1;
            for (int px = 0; px < 4; ++px) if ((mx >> px) & 1)
            for (int py = 0; py < 4; ++py) if ((my >> py) & 1) {
                int sL = (px >> 1) + (py >> 1) + cL;
                int sR = (px & 1) + (py & 1) + cR;
                int pz = ((sL & 1) << 1) | (sR & 1);
                int co = ((sL >> 1) << 1) | (sR >> 1);
                if ((mz >> pz) & 1) mat |= (uint16_t)(1u << (4 * cin + co));
            }
        }
        lut[(mx << 8) | (my << 4) | mz] = mat;
    }
    CUDA_CHECK(cudaMemcpyToSymbol(c_add_mat_lut, lut, sizeof(lut)));
}

static Word4BP parse_signed_row_host(const std::string &s) {
    Word4BP w = {0, 0, 0, 0};
    for (int i = 0; i < 32; ++i) {
        int b = 31 - i;
        uint32_t bit = 1u << b;
        switch (s[i]) {
            case '=': case '-': w.m00 |= bit; w.m11 |= bit; break;
            case 'u': w.m10 |= bit; break;
            case 'n': w.m01 |= bit; break;
            case '0': w.m00 |= bit; break;
            case '1': w.m11 |= bit; break;
            case 'x': w.m01 |= bit; w.m10 |= bit; break;
            case '?': w.m00 |= bit; w.m01 |= bit; w.m10 |= bit; w.m11 |= bit; break;
        }
    }
    return w;
}


static constexpr int MAX_STATE = MAX_STEPS + 4;

static void sha256_trace_host(const uint32_t cv[8], const uint32_t M[16], int steps,
                              uint32_t W[MAX_STEPS], uint32_t A[MAX_STATE], uint32_t E[MAX_STATE]) {
    for (int i = 0; i < 16; ++i) W[i] = M[i];
    for (int t = 16; t < steps; ++t) {
        uint32_t s0 = rotr32(W[t - 15], 7) ^ rotr32(W[t - 15], 18) ^ (W[t - 15] >> 3);
        uint32_t s1 = rotr32(W[t - 2], 17) ^ rotr32(W[t - 2], 19) ^ (W[t - 2] >> 10);
        W[t] = s1 + W[t - 7] + s0 + W[t - 16];
    }
    uint32_t a = cv[0], b = cv[1], c = cv[2], d = cv[3];
    uint32_t e = cv[4], f = cv[5], g = cv[6], h = cv[7];
    A[3] = a; A[2] = b; A[1] = c; A[0] = d;
    E[3] = e; E[2] = f; E[1] = g; E[0] = h;
    for (int t = 0; t < steps; ++t) {
        uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + s1 + ch + SHA256_K[t] + W[t];
        uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = s0 + mj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
        A[t + 4] = a;
        E[t + 4] = e;
    }
}

static TrailState4BP build_sfs20_state() {
    // Published 20-step semi-free-start SHA-256 collision (nahiyan/sha256-data sfs/cadical-p seed 1)
    const uint32_t cv[8] = {
        0x21935633u, 0xeb7bfac1u, 0x88395f21u, 0x17161ab3u,
        0x595d1f7du, 0x909ea0d3u, 0x6e8d8032u, 0xc9868e3cu
    };
    const uint32_t mL[16] = {
        0x5e0e2701u, 0x000004b1u, 0x1e06a808u, 0x10660046u,
        0x00102179u, 0xdc4f3300u, 0x6a074623u, 0xf66f3fe2u,
        0x509f96d1u, 0x7078b87fu, 0xc1567da0u, 0xbe6b87f4u,
        0x22968bd2u, 0x099a9590u, 0xa3fd046du, 0x7689a924u
    };
    const uint32_t mR[16] = {
        0x5e0e2701u, 0x000004b1u, 0x1e06a808u, 0x10660046u,
        0x00102179u, 0xe1cf3300u, 0xe89b261fu, 0xf66f3fe2u,
        0x961f96d1u, 0x7078b87fu, 0xc1567da0u, 0xbe6b87f4u,
        0x22968bd2u, 0x041a9590u, 0xa3fd046du, 0x7689a924u
    };
    uint32_t wL[MAX_STEPS], aL[MAX_STATE], eL[MAX_STATE];
    uint32_t wR[MAX_STEPS], aR[MAX_STATE], eR[MAX_STATE];
    sha256_trace_host(cv, mL, 20, wL, aL, eL);
    sha256_trace_host(cv, mR, 20, wR, aR, eR);

    TrailState4BP st;
    for (int i = 0; i < MAX_STATE; ++i) { st.A[i] = Word4BP::any(); st.E[i] = Word4BP::any(); }
    for (int i = 0; i < MAX_STEPS; ++i) { st.W[i] = Word4BP::any(); st.T1[i] = Word4BP::any(); }
    auto signed_word = [](uint32_t l, uint32_t r) -> Word4BP {
        uint32_t eq = ~(l ^ r);
        return {eq, (~l) & r, l & (~r), eq};
    };
    for (int i = 0; i < 24; ++i) {
        st.A[i] = signed_word(aL[i], aR[i]);
        st.E[i] = signed_word(eL[i], eR[i]);
    }
    for (int t = 0; t < 20; ++t) st.W[t] = signed_word(wL[t], wR[t]);
    return st;
}

static void build_generic_40step_sched(Word4BP W[MAX_STEPS]) {
    uint32_t WL[MAX_STEPS], WR[MAX_STEPS];
    uint64_t s = 0x243f6a8885a308d3ULL;
    auto r32 = [&]() -> uint32_t {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return (uint32_t)((z ^ (z >> 31)) >> 32);
    };
    for (int i = 0; i < 16; ++i) { WL[i] = r32(); WR[i] = WL[i]; }
    WR[6] ^= 0x80000000u;
    WR[9] ^= 0x00000001u;
    WR[14] ^= 0x00010000u;
    for (int t = 16; t < MAX_STEPS; ++t) {
        WL[t] = (rotr32(WL[t-2],17)^rotr32(WL[t-2],19)^(WL[t-2]>>10)) + WL[t-7]
              + (rotr32(WL[t-15],7)^rotr32(WL[t-15],18)^(WL[t-15]>>3)) + WL[t-16];
        WR[t] = (rotr32(WR[t-2],17)^rotr32(WR[t-2],19)^(WR[t-2]>>10)) + WR[t-7]
              + (rotr32(WR[t-15],7)^rotr32(WR[t-15],18)^(WR[t-15]>>3)) + WR[t-16];
    }
    for (int t = 0; t < MAX_STEPS; ++t) {
        uint32_t eq = ~(WL[t] ^ WR[t]);
        W[t] = {eq, (~WL[t]) & WR[t], WL[t] & (~WR[t]), eq};
    }
}

static TrailState4BP load_char_state(const char *path, int steps) {
    TrailState4BP st;
    for (int i = 0; i < MAX_STATE; ++i) { st.A[i] = Word4BP::any(); st.E[i] = Word4BP::any(); }
    for (int i = 0; i < MAX_STEPS; ++i) { st.W[i] = Word4BP::any(); st.T1[i] = Word4BP::any(); }
    std::ifstream in(path);
    if (!in) { std::fprintf(stderr, "Cannot open %s\n", path); std::exit(1); }
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        auto colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::istringstream hs(line.substr(0, colon));
        std::string reg; int idx = 0;
        hs >> reg >> idx;
        std::string row = line.substr(colon + 1);
        auto pos = row.find_first_not_of(" \t");
        if (pos == std::string::npos || row.size() < pos + 32) continue;
        Word4BP w = parse_signed_row_host(row.substr(pos, 32));
        if (reg == "A" && idx + 4 >= 0 && idx + 4 < MAX_STATE) st.A[idx + 4] = w;
        else if (reg == "E" && idx + 4 >= 0 && idx + 4 < MAX_STATE) st.E[idx + 4] = w;
        else if (reg == "W" && idx >= 0 && idx < steps) st.W[idx] = w;
    }
    return st;
}

int main(int argc, char **argv) {
    const char *char_path = (argc > 1) ? argv[1] : nullptr;

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== GPU Device: %s (sm_%d%d, %d SMs, %.1f MB VRAM, %.1f KB SMEM/block, %d KB L2) ===\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                prop.totalGlobalMem / (1024.0 * 1024.0),
                prop.sharedMemPerBlock / 1024.0,
                prop.l2CacheSize / 1024);
    std::printf("State sizes: TrailState4BP = %zu B, Schedule W[40] = %zu B\n\n",
                sizeof(TrailState4BP), sizeof(Word4BP) * MAX_STEPS);

    init_add_mat_lut();

    // -----------------------------------------------------------------------
    // Test 1: Mapping A (warp_prop_add Kogge-Stone) bit-exactness vs CPU prop_add
    // -----------------------------------------------------------------------
    {
        const int N = 4096;
        std::vector<Word4BP> hx(N), hy(N), hz(N), gx(N), gy(N), gz(N);
        std::vector<uint8_t> gc(N);
        uint64_t s = 0x123456789abcdef0ULL;
        auto r32 = [&]() -> uint32_t {
            uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return (uint32_t)((z ^ (z >> 31)) >> 32);
        };
        auto rand_w = [&]() -> Word4BP {
            Word4BP w = {r32(), r32(), r32(), r32()};
            uint32_t empty = ~(w.m00 | w.m01 | w.m10 | w.m11);
            w.m00 |= empty; w.m11 |= empty;
            return w;
        };
        for (int i = 0; i < N; ++i) { hx[i] = rand_w(); hy[i] = rand_w(); hz[i] = rand_w(); }

        Word4BP *dx, *dy, *dz, *dox, *doy, *doz;
        uint8_t *doc;
        CUDA_CHECK(cudaMalloc(&dx, N * sizeof(Word4BP)));
        CUDA_CHECK(cudaMalloc(&dy, N * sizeof(Word4BP)));
        CUDA_CHECK(cudaMalloc(&dz, N * sizeof(Word4BP)));
        CUDA_CHECK(cudaMalloc(&dox, N * sizeof(Word4BP)));
        CUDA_CHECK(cudaMalloc(&doy, N * sizeof(Word4BP)));
        CUDA_CHECK(cudaMalloc(&doz, N * sizeof(Word4BP)));
        CUDA_CHECK(cudaMalloc(&doc, N));
        CUDA_CHECK(cudaMemcpy(dx, hx.data(), N * sizeof(Word4BP), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dy, hy.data(), N * sizeof(Word4BP), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dz, hz.data(), N * sizeof(Word4BP), cudaMemcpyHostToDevice));

        int warps_per_block = 8;
        int grid = (N + warps_per_block - 1) / warps_per_block;
        kernel_warp_add_verify<<<grid, warps_per_block * 32>>>(dx, dy, dz, dox, doy, doz, doc, N);
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemcpy(gx.data(), dox, N * sizeof(Word4BP), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gy.data(), doy, N * sizeof(Word4BP), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gz.data(), doz, N * sizeof(Word4BP), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gc.data(), doc, N, cudaMemcpyDeviceToHost));

        int sat_cnt = 0, unsat_cnt = 0;
        for (int i = 0; i < N; ++i) {
            Word4BP cx = hx[i], cy = hy[i], cz = hz[i];
            uint32_t chg = 0;
            bool cc = prop_add(cx, cy, cz, chg);
            assert(cc == (gc[i] != 0));
            if (!cc) {
                ++sat_cnt;
                assert(cx.m00 == gx[i].m00 && cx.m01 == gx[i].m01 && cx.m10 == gx[i].m10 && cx.m11 == gx[i].m11);
                assert(cy.m00 == gy[i].m00 && cy.m01 == gy[i].m01 && cy.m10 == gy[i].m10 && cy.m11 == gy[i].m11);
                assert(cz.m00 == gz[i].m00 && cz.m01 == gz[i].m01 && cz.m10 == gz[i].m10 && cz.m11 == gz[i].m11);
            } else {
                ++unsat_cnt;
            }
        }
        std::printf("[PASS] Mapping A (warp Kogge-Stone bmul4) vs CPU prop_add: %d/%d bit-exact (%d sat, %d unsat)\n",
                    N, N, sat_cnt, unsat_cnt);
        CUDA_CHECK(cudaFree(dx)); CUDA_CHECK(cudaFree(dy)); CUDA_CHECK(cudaFree(dz));
        CUDA_CHECK(cudaFree(dox)); CUDA_CHECK(cudaFree(doy)); CUDA_CHECK(cudaFree(doz));
        CUDA_CHECK(cudaFree(doc));
    }

    // -----------------------------------------------------------------------
    // Test 2: Mapping B Full-Trail Cube Filter (GPU vs CPU parity + throughput)
    // Uses published 20-step SFS collision (or optional CLI characteristic file)
    // -----------------------------------------------------------------------
    {
        int steps = char_path ? 39 : 20;
        int s_lo = char_path ? 8 : 5;
        int s_hi = char_path ? 26 : 19;
        TrailState4BP base = char_path ? load_char_state(char_path, steps) : build_sfs20_state();
        // Free an open middle-out LNS window to '?' and branch over {'=', 'u', 'n'} -> 3^10 = 59,049 LNS cubes
        int f0 = char_path ? 16 : 6;
        int f1 = char_path ? 18 : 14;
        for (int t = f0; t <= f1; ++t) base.E[t + 4] = Word4BP::any();
        if (!char_path) {
            for (int t = f0; t <= f1; ++t) {
                base.A[t + 4] = Word4BP::any();
                base.W[t] = Word4BP::any();
            }
        }
        int init_sw = 0;
        assert(!propagate_full(base, steps, s_lo, s_hi, 16, &init_sw));

        BranchBit bbits[MAX_BRANCH_BITS];
        int nb = 0;
        for (int t = f0; t <= f1 && nb < 10; ++t) {
            int per_step = 0;
            for (int b = 0; b < 32 && nb < 10; ++b) {
                uint32_t m = (((base.E[t+4].m00 >> b) & 1u) << 0) | (((base.E[t+4].m01 >> b) & 1u) << 1)
                           | (((base.E[t+4].m10 >> b) & 1u) << 2) | (((base.E[t+4].m11 >> b) & 1u) << 3);
                if (m == 0xFu) {
                    bbits[nb++] = {1, (uint8_t)(t + 4), (uint8_t)b, 0};
                    if (++per_step >= 2 && t < f1) break;
                }
            }
        }
        if (nb < 10) {
            std::fprintf(stderr, "Test 2 found only %d open bits in E[%d..%d]\n", nb, f0, f1);
            return 1;
        }
        assert(nb == 10);
        uint32_t n_branches = 59049u;

        CUDA_CHECK(cudaMemcpyToSymbol(c_base_state, &base, sizeof(TrailState4BP)));
        CUDA_CHECK(cudaMemcpyToSymbol(c_branch_bits, bbits, nb * sizeof(BranchBit)));

        CubeResult *d_out;
        uint32_t *d_cnt;
        uint64_t *d_sw;
        CUDA_CHECK(cudaMalloc(&d_out, n_branches * sizeof(CubeResult)));
        CUDA_CHECK(cudaMalloc(&d_cnt, sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_sw, sizeof(uint64_t)));

        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        int block = 128;
        int grid = (n_branches + block - 1) / block;

        CUDA_CHECK(cudaMemset(d_cnt, 0, sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_sw, 0, sizeof(uint64_t)));
        kernel_4bp_full_cube_filter<<<grid, block>>>(n_branches, nb, steps, s_lo, s_hi, 8, 1, d_out, d_cnt, n_branches, d_sw);
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemset(d_cnt, 0, sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_sw, 0, sizeof(uint64_t)));
        CUDA_CHECK(cudaEventRecord(ev0));
        kernel_4bp_full_cube_filter<<<grid, block>>>(n_branches, nb, steps, s_lo, s_hi, 8, 1, d_out, d_cnt, n_branches, d_sw);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));

        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        uint32_t h_cnt = 0;
        uint64_t h_sw = 0;
        CUDA_CHECK(cudaMemcpy(&h_cnt, d_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_sw, d_sw, sizeof(uint64_t), cudaMemcpyDeviceToHost));

        std::vector<CubeResult> h_out(h_cnt);
        if (h_cnt > 0) CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_cnt * sizeof(CubeResult), cudaMemcpyDeviceToHost));
        std::vector<uint8_t> gpu_surv(n_branches, 0);
        for (const auto &r : h_out) gpu_surv[r.branch_id] = 1;

        for (uint32_t cid = 0; cid < 256; ++cid) {
            TrailState4BP cst = base;
            uint32_t code = cid;
            bool ok = true;
            for (int k = 0; k < nb; ++k) {
                uint32_t r = code % 3u; code /= 3u;
                uint32_t mask4 = (r == 0u) ? 0x9u : ((r == 1u) ? 0x4u : 0x2u);
                Word4BP tmp = Word4BP::any();
                uint32_t clr = ~(1u << bbits[k].bit);
                tmp.m00 = (tmp.m00 & clr) | (((mask4 >> 0) & 1u) << bbits[k].bit);
                tmp.m01 = (tmp.m01 & clr) | (((mask4 >> 1) & 1u) << bbits[k].bit);
                tmp.m10 = (tmp.m10 & clr) | (((mask4 >> 2) & 1u) << bbits[k].bit);
                tmp.m11 = (tmp.m11 & clr) | (((mask4 >> 3) & 1u) << bbits[k].bit);
                uint32_t dummy = 0;
                if (cst.E[bbits[k].step].intersect(tmp, dummy)) { ok = false; break; }
            }
            if (ok) ok = !propagate_full(cst, steps, s_lo, s_hi, 8);
            assert((ok ? 1 : 0) == gpu_surv[cid]);
        }

        double cubes_per_s = n_branches / (ms * 1e-3);
        double kill_pct = 100.0 * (1.0 - (double)h_cnt / n_branches);
        std::printf("[PASS] Kernel 1A-LNS (Mapping B, %d-step LNS Cube Filter, 3^10 = %u cubes):\n"
                    "       GPU==CPU parity verified on 256/256 cubes;\n"
                    "       killed %.2f%% (%u / %u survivors), avg %.2f sweeps/cube;\n"
                    "       elapsed = %.2f ms -> %.2f M cubes/s on %s\n",
                    steps, n_branches, kill_pct, h_cnt, n_branches, (double)h_sw / n_branches,
                    ms, cubes_per_s / 1e6, prop.name);

        CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_cnt)); CUDA_CHECK(cudaFree(d_sw));
        CUDA_CHECK(cudaEventDestroy(ev0)); CUDA_CHECK(cudaEventDestroy(ev1));
    }

    // -----------------------------------------------------------------------
    // Test 3: Mapping B SMEM-Resident 40-Step Generic Schedule Cube Filter
    // -----------------------------------------------------------------------
    {
        Word4BP baseW[MAX_STEPS];
        build_generic_40step_sched(baseW);
        baseW[28] = Word4BP::any();
        baseW[29] = Word4BP::any();
        baseW[30] = Word4BP::any();
        int init_sw = 0;
        assert(!propagate_schedule_only(baseW, 40, 16, &init_sw));

        BranchBit bbits[MAX_BRANCH_BITS];
        int nb = 0;
        const int target_words[3] = {28, 29, 30};
        for (int wi = 0; wi < 3 && nb < 10; ++wi) {
            int t = target_words[wi];
            for (int b = 0; b < 32 && nb < 10; ++b) {
                uint32_t m = (((baseW[t].m00 >> b) & 1u) << 0) | (((baseW[t].m01 >> b) & 1u) << 1)
                           | (((baseW[t].m10 >> b) & 1u) << 2) | (((baseW[t].m11 >> b) & 1u) << 3);
                if (m == 0xFu) {
                    bbits[nb++] = {2, (uint8_t)t, (uint8_t)b, 0};
                    if ((nb == 3 && wi == 0) || (nb == 7 && wi == 1)) break;
                }
            }
        }
        assert(nb == 10);
        uint32_t n_branches = 59049u;

        CUDA_CHECK(cudaMemcpyToSymbol(c_base_sched, baseW, sizeof(baseW)));
        CUDA_CHECK(cudaMemcpyToSymbol(c_branch_bits, bbits, nb * sizeof(BranchBit)));

        CubeResult *d_out;
        uint32_t *d_cnt;
        uint64_t *d_sw;
        CUDA_CHECK(cudaMalloc(&d_out, n_branches * sizeof(CubeResult)));
        CUDA_CHECK(cudaMalloc(&d_cnt, sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_sw, sizeof(uint64_t)));

        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        int grid = (n_branches + SCHED_BLOCK_THREADS - 1) / SCHED_BLOCK_THREADS;

        CUDA_CHECK(cudaMemset(d_cnt, 0, sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_sw, 0, sizeof(uint64_t)));
        kernel_4bp_sched_smem<<<grid, SCHED_BLOCK_THREADS>>>(n_branches, nb, 40, 8, 1, d_out, d_cnt, n_branches, d_sw);
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemset(d_cnt, 0, sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_sw, 0, sizeof(uint64_t)));
        CUDA_CHECK(cudaEventRecord(ev0));
        kernel_4bp_sched_smem<<<grid, SCHED_BLOCK_THREADS>>>(n_branches, nb, 40, 8, 1, d_out, d_cnt, n_branches, d_sw);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));

        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        uint32_t h_cnt = 0;
        uint64_t h_sw = 0;
        CUDA_CHECK(cudaMemcpy(&h_cnt, d_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_sw, d_sw, sizeof(uint64_t), cudaMemcpyDeviceToHost));

        std::vector<CubeResult> h_out(h_cnt);
        if (h_cnt > 0) CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_cnt * sizeof(CubeResult), cudaMemcpyDeviceToHost));
        std::vector<uint8_t> gpu_surv(n_branches, 0);
        for (const auto &r : h_out) gpu_surv[r.branch_id] = 1;

        for (uint32_t cid = 0; cid < 256; ++cid) {
            Word4BP cW[MAX_STEPS];
            std::memcpy(cW, baseW, sizeof(cW));
            uint32_t code = cid;
            bool ok = true;
            for (int k = 0; k < nb; ++k) {
                uint32_t r = code % 3u; code /= 3u;
                uint32_t mask4 = (r == 0u) ? 0x9u : ((r == 1u) ? 0x4u : 0x2u);
                Word4BP tmp = Word4BP::any();
                uint32_t clr = ~(1u << bbits[k].bit);
                tmp.m00 = (tmp.m00 & clr) | (((mask4 >> 0) & 1u) << bbits[k].bit);
                tmp.m01 = (tmp.m01 & clr) | (((mask4 >> 1) & 1u) << bbits[k].bit);
                tmp.m10 = (tmp.m10 & clr) | (((mask4 >> 2) & 1u) << bbits[k].bit);
                tmp.m11 = (tmp.m11 & clr) | (((mask4 >> 3) & 1u) << bbits[k].bit);
                uint32_t dummy = 0;
                if (cW[bbits[k].step].intersect(tmp, dummy)) { ok = false; break; }
            }
            if (ok) ok = !propagate_schedule_only(cW, 40, 8);
            assert((ok ? 1 : 0) == gpu_surv[cid]);
        }

        double cubes_per_s = n_branches / (ms * 1e-3);
        double kill_pct = 100.0 * (1.0 - (double)h_cnt / n_branches);
        std::printf("[PASS] Kernel 1B (Mapping B, SMEM-Resident 40-step Schedule Filter, 3^10 = %u cubes):\n"
                    "       GPU==CPU parity verified on 256/256 cubes;\n"
                    "       killed %.2f%% (%u / %u survivors), avg %.2f sweeps/cube;\n"
                    "       elapsed = %.2f ms -> %.2f M cubes/s on %s\n",
                    n_branches, kill_pct, h_cnt, n_branches, (double)h_sw / n_branches,
                    ms, cubes_per_s / 1e6, prop.name);

        CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_cnt)); CUDA_CHECK(cudaFree(d_sw));
        CUDA_CHECK(cudaEventDestroy(ev0)); CUDA_CHECK(cudaEventDestroy(ev1));
    }

    // -----------------------------------------------------------------------
    // Test 4: Mapping A (1 Warp = 1 State, Register-Resident Kogge-Stone) Throughput Benchmark
    // -----------------------------------------------------------------------
    {
        int n_warps = prop.multiProcessorCount * 64;
        int n_iters = 4096;
        uint32_t *d_sink;
        CUDA_CHECK(cudaMalloc(&d_sink, n_warps * sizeof(uint32_t)));
        int warps_per_block = 8;
        int grid = (n_warps + warps_per_block - 1) / warps_per_block;

        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        kernel_warp_add_bench<<<grid, warps_per_block * 32>>>(256, d_sink);
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaEventRecord(ev0));
        kernel_warp_add_bench<<<grid, warps_per_block * 32>>>(n_iters, d_sink);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));

        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        double adds_per_s = ((double)n_warps * n_iters) / (ms * 1e-3);
        std::printf("[BENCH] Kernel 2B (Mapping A, Register-Resident Warp Kogge-Stone ADD):\n"
                    "       %d warps x %d adds in %.2f ms -> %.2f M exact 32-bit adds/s on %s\n",
                    n_warps, n_iters, ms, adds_per_s / 1e6, prop.name);
        CUDA_CHECK(cudaFree(d_sink));
        CUDA_CHECK(cudaEventDestroy(ev0)); CUDA_CHECK(cudaEventDestroy(ev1));
    }

    return 0;
}
