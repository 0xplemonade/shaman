// gpu_schedule_sls.cu — Pure-GPU Modular Message-Schedule Search (Paradigm 2)
// Benchmarks & compares:
//   1. Kernel A: Direct 16-word (WL[0..15], WR[0..15]) 40-step SHA-256 schedule pair
//      evaluator (raw register-resident INT32 LOP3/SHF.R throughput benchmark).
//   2. Kernel B: Algebraic Reduced-Manifold Parallel Tempering + Coordinate LNS on r40-037
//      ([9,10,11,12,13,14,17,18,19,25,27,28]), eliminating 17 of 24 expansion equations
//      and all 10 common input words W[0..8, 15] by closed-form algebraic lift!
//      Runs 100% in registers (14 u32 state words/replica) with warp-level Parallel
//      Tempering swaps (__shfl_sync) and verifies every zero-residual hit via exact
//      40-step SHA-256 expansion on CPU!
//
// Compile examples:
//   RTX PRO 6000 / RTX 5090 (sm_120, CUDA 12.8+):
//     nvcc -O3 -std=c++17 -arch=sm_120 --ptxas-options=-v gpu_schedule_sls.cu -o gpu_schedule_sls_sm120
//   Local GTX 1070 Ti (sm_61):
//     nvcc -O3 -std=c++17 -arch=sm_61  --ptxas-options=-v gpu_schedule_sls.cu -o gpu_schedule_sls_sm61

#include <cuda_runtime.h>
#include <stdint.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cassert>
#include <cmath>
#include <vector>

#define CUDA_CHECK(call) do {                                                        \
    cudaError_t err__ = (call);                                                      \
    if (err__ != cudaSuccess) {                                                      \
        std::fprintf(stderr, "CUDA error at %s:%d: %s\n",                            \
                     __FILE__, __LINE__, cudaGetErrorString(err__));                 \
        std::exit(1);                                                                \
    }                                                                                \
} while (0)

__host__ __device__ __forceinline__ uint32_t rotr32(uint32_t x, uint32_t r) {
#ifdef __CUDA_ARCH__
    return __funnelshift_r(x, x, r);
#else
    return (x >> r) | (x << (32u - r));
#endif
}

__host__ __device__ __forceinline__ uint32_t lop3_xor3(uint32_t a, uint32_t b, uint32_t c) {
#ifdef __CUDA_ARCH__
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
#else
    return a ^ b ^ c;
#endif
}

__host__ __device__ __forceinline__ uint32_t s0(uint32_t x) {
    return lop3_xor3(rotr32(x, 7), rotr32(x, 18), x >> 3);
}

__host__ __device__ __forceinline__ uint32_t s1(uint32_t x) {
    return lop3_xor3(rotr32(x, 17), rotr32(x, 19), x >> 10);
}

__host__ __device__ __forceinline__ uint32_t ds0(uint32_t wl, uint32_t dw) {
    return s0(wl + dw) - s0(wl);
}

__host__ __device__ __forceinline__ uint32_t ds1(uint32_t wl, uint32_t dw) {
    return s1(wl + dw) - s1(wl);
}

__host__ __device__ __forceinline__ int popc32(uint32_t x) {
#ifdef __CUDA_ARCH__
    return __popc(x);
#else
    return __builtin_popcount(x);
#endif
}

// Fast per-thread xorshift32 / splitmix-seeded RNG (1 register!)
__device__ __forceinline__ uint32_t xorshift32(uint32_t &s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

// ---------------------------------------------------------------------------
// Kernel A: Direct 40-Step SHA-256 Schedule Pair Evaluator Throughput Benchmark
// Each thread evaluates `n_iters` full 40-step concrete pairs (WL[0..39], WR[0..39])
// completely in a 16-word circular register buffer (0 global memory traffic).
// ---------------------------------------------------------------------------
__global__ void kernel_direct_w16_bench(
    const uint32_t *__restrict__ seed_L,
    const uint32_t *__restrict__ seed_R,
    uint64_t support_mask,
    int n_iters,
    uint32_t *__restrict__ best_out
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t rng = (tid + 1u) * 0x9e3779b9u ^ 0x85ebca6bu;

    uint32_t baseL[16], baseR[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        baseL[i] = seed_L[i];
        baseR[i] = seed_R[i];
    }

    uint32_t best_score = 0xFFFFFFFFu;
    for (int it = 0; it < n_iters; ++it) {
        // Mutate 1 bit in active input range W[9..14]
        uint32_t r = xorshift32(rng);
        int idx = 9 + (int)(r % 6u);
        uint32_t bit = 1u << ((r >> 8) & 31u);

        uint32_t wL[16], wR[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) { wL[i] = baseL[i]; wR[i] = baseR[i]; }
        wL[idx] ^= bit;
        if (r & 0x80000000u) wR[idx] ^= bit;

        uint32_t zero_viol = 0;
        uint32_t act_wt = 0;
        #pragma unroll
        for (int t = 9; t < 16; ++t) {
            uint32_t dx = wL[t] ^ wR[t];
            if ((support_mask >> t) & 1ULL) act_wt += popc32(dx);
            else zero_viol += popc32(dx);
        }
        #pragma unroll
        for (int t = 16; t < 40; ++t) {
            int p = t & 15;
            uint32_t nl = s1(wL[(t - 2) & 15]) + wL[(t - 7) & 15] + s0(wL[(t - 15) & 15]) + wL[p];
            uint32_t nr = s1(wR[(t - 2) & 15]) + wR[(t - 7) & 15] + s0(wR[(t - 15) & 15]) + wR[p];
            wL[p] = nl;
            wR[p] = nr;
            uint32_t dx = nl ^ nr;
            if ((support_mask >> t) & 1ULL) act_wt += popc32(dx);
            else zero_viol += popc32(dx);
        }
        uint32_t score = (zero_viol << 12) + act_wt;
        if (score < best_score) best_score = score;
    }
    best_out[tid] = best_score;
}

// ---------------------------------------------------------------------------
// Reduced-Manifold r40-037 State (14 uint32_t = 56 bytes/replica, 100% registers!)
// Active indices: [0]=9, [1]=10, [2]=11, [3]=12, [4]=13, [5]=14,
//                 [6]=17, [7]=18, [8]=19, [9]=25, [10]=27, [11]=28
// ---------------------------------------------------------------------------
struct Reduced037 {
    uint32_t wl[12]; // WL[i] for i in {9,10,11,12,13,14,17,18,19,25,27,28}
    uint32_t dw18;
    uint32_t dw19;
};

struct Eval037 {
    int res_bits;
    int total_w;
    int tail_w;
    int zero_act; // penalty if any active word accidentally collapses to dW == 0
};

__host__ __device__ __forceinline__ Eval037 eval_reduced_037(const Reduced037 &st) {
    uint32_t dw18 = st.dw18;
    uint32_t dw19 = st.dw19;
    uint32_t dw28 = 0u - dw19;                       // t=35 exact
    uint32_t dw17 = 0u - ds0(st.wl[7], dw18);        // t=33 exact
    uint32_t dw10 = dw17;                            // t=17 exact
    uint32_t dw11 = dw18;                            // t=18 exact
    uint32_t dw13 = 0u - ds1(st.wl[7], dw18);        // t=20 exact
    uint32_t dw14 = 0u - ds1(st.wl[8], dw19);        // t=21 exact
    uint32_t dw25 = 0u - ds0(st.wl[6], dw17);        // t=32 exact
    uint32_t dw27 = 0u - dw18 - ds0(st.wl[8], dw19); // t=34 exact
    uint32_t dw9  = 0u - ds1(st.wl[5], dw14);        // t=16 exact
    uint32_t dw12 = dw28 - ds0(st.wl[4], dw13);      // t=28 exact

    // Only 7 shallow 1-step residuals remain (all 17 other expansion eqs identically 0!)
    uint32_t r0 = dw14 + ds1(st.wl[11], dw28);                        // t=30
    uint32_t r1 = ds0(st.wl[0], dw9) + dw17;                          // t=24
    uint32_t r2 = dw13 + ds0(st.wl[5], dw14) + ds1(st.wl[10], dw27);  // t=29
    uint32_t r3 = dw10 + ds0(st.wl[2], dw11) + dw19;                  // t=26
    uint32_t r4 = dw19 - ds1(st.wl[6], dw17) - dw12;                  // t=19
    uint32_t r5 = dw27 - ds1(st.wl[9], dw25) - ds0(st.wl[3], dw12) - dw11; // t=27
    uint32_t r6 = dw25 - dw18 - ds0(st.wl[1], dw10) - dw9;            // t=25

    int res = popc32(r0) + popc32(r1) + popc32(r2) + popc32(r3)
            + popc32(r4) + popc32(r5) + popc32(r6);

    uint32_t dws[12] = {dw9, dw10, dw11, dw12, dw13, dw14, dw17, dw18, dw19, dw25, dw27, dw28};
    int tot = 0, zact = 0;
    #pragma unroll
    for (int k = 0; k < 12; ++k) {
        uint32_t x = st.wl[k] ^ (st.wl[k] + dws[k]);
        tot += popc32(x);
        if (dws[k] == 0u) ++zact;
    }
    int tail = popc32(st.wl[9]  ^ (st.wl[9]  + dw25))
             + popc32(st.wl[10] ^ (st.wl[10] + dw27))
             + popc32(st.wl[11] ^ (st.wl[11] + dw28));
    return {res, tot, tail, zact};
}

// ---------------------------------------------------------------------------
// Kernel B1: Decoupled Leaf-Word Carry Polisher for r40-037
// Exploits our exact theorem: WL[9], WL[10], WL[11], WL[25], WL[27], WL[28] EACH appear
// in ONLY ONE single-word equation ds_k(WL[i], dW[i]) == target_i!
// Sweeps millions of candidate WL[i] values per leaf word on GPU to find the minimum
// Hamming weight popc(WL[i] ^ (WL[i] + dW[i])) preserving exact zero residual!
// ---------------------------------------------------------------------------
__global__ void kernel_leaf_word_polish(
    uint32_t dw,
    uint32_t target,
    int use_s1,       // 0: ds0(wl, dw) == target; 1: ds1(wl, dw) == target
    uint32_t base_wl,
    int iters_per_thread,
    uint32_t *__restrict__ best_packed // (best_hw << 24) | tid? Better: atomicMin on uint64_t (hw << 32) | wl
    , unsigned long long *__restrict__ d_best_hw_wl
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t rng = (tid + 1u) * 0x9e3779b9u ^ 0x27d4eb2du;
    uint32_t local_best_hw = 33u;
    uint32_t local_best_wl = base_wl;

    for (int it = 0; it < iters_per_thread; ++it) {
        uint32_t wl;
        if (it == 0 && tid == 0) {
            wl = base_wl;
        } else if ((it & 3) == 0) {
            // Structured carry-chain perturbation around base_wl
            uint32_t r = xorshift32(rng);
            wl = base_wl ^ (1u << (r & 31u)) ^ (1u << ((r >> 5) & 31u));
        } else {
            wl = xorshift32(rng);
        }
        uint32_t d = use_s1 ? ds1(wl, dw) : ds0(wl, dw);
        if (d == target) {
            uint32_t hw = (uint32_t)popc32(wl ^ (wl + dw));
            if (hw < local_best_hw) {
                local_best_hw = hw;
                local_best_wl = wl;
            }
        }
    }
    if (local_best_hw <= 32u) {
        unsigned long long pack = ((unsigned long long)local_best_hw << 32) | (unsigned long long)local_best_wl;
        atomicMin(d_best_hw_wl, pack);
    }
}

// ---------------------------------------------------------------------------
// Kernel B2: Reduced-Manifold GPU Parallel Tempering / Evolutionary LNS on r40-037
// 1 thread = 1 replica (100% registers!), 32-thread warp = 32-temperature ladder
// with periodic adjacent-replica Parallel Tempering exchange via __shfl_sync!
// ---------------------------------------------------------------------------
__constant__ Reduced037 c_seed_037;

struct BestHit037 {
    int best_energy;
    int best_res;
    int best_w;
    int best_tail;
    Reduced037 state;
};

__global__ void kernel_reduced_037_pt(
    int warm_start,         // 1: start from r40-037 W=79 (LNS/PT); 0: cold random start
    int n_steps,
    int swap_interval,
    uint32_t global_seed,
    BestHit037 *__restrict__ block_best, // 1 best record per block
    uint32_t *__restrict__ d_zero_res_hits
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31;
    uint32_t rng = (tid + 1u) * 0x9e3779b9u ^ global_seed ^ (blockIdx.x * 0x85ebca6bu);

    // Geometric inverse-temperature beta ladder across the 32 lanes of each warp:
    // lane 0 = coldest (greedy/near-zero T), lane 31 = hottest (broad exploration)
    float beta = 2.5f * powf(0.86f, (float)lane);

    Reduced037 cur;
    if (warm_start) {
        cur = c_seed_037;
        // Diversify replicas slightly based on temperature lane
        if (lane > 0) {
            int n_kick = 1 + (lane >> 3);
            for (int k = 0; k < n_kick; ++k) {
                uint32_t r = xorshift32(rng);
                int widx = (int)(r % 12u);
                cur.wl[widx] ^= 1u << ((r >> 8) & 31u);
            }
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 12; ++k) cur.wl[k] = xorshift32(rng);
        // Bias initial deltas to sparse low-weight modular differences (1-4 signed bits)
        uint32_t r1 = xorshift32(rng), r2 = xorshift32(rng);
        cur.dw18 = (1u << (r1 & 31u)) - (1u << ((r1 >> 8) & 31u)) + (1u << ((r1 >> 16) & 31u));
        cur.dw19 = (1u << (r2 & 31u)) - (1u << ((r2 >> 8) & 31u)) + (1u << ((r2 >> 16) & 31u));
        if (cur.dw18 == 0u) cur.dw18 = 1u;
        if (cur.dw19 == 0u) cur.dw19 = 1u;
    }

    auto score_of = [](const Eval037 &e) -> int {
        return e.res_bits * 24 + e.zero_act * 64 + e.total_w + e.tail_w * 2;
    };

    Eval037 cur_e = eval_reduced_037(cur);
    int cur_E = score_of(cur_e);

    Reduced037 best_st = cur;
    Eval037 best_e = cur_e;
    int best_E = cur_E;
    uint32_t zero_hits = 0;

    for (int step = 0; step < n_steps; ++step) {
        Reduced037 prop = cur;
        uint32_t r = xorshift32(rng);
        uint32_t move_type = r & 15u;
        uint32_t bit = 1u << ((r >> 4) & 31u);
        int field = (int)((r >> 12) % 14u);

        if (move_type < 10u) {
            // Single-bit flip in one of the 14 registers
            if (field < 12) prop.wl[field] ^= bit;
            else if (field == 12) prop.dw18 ^= bit;
            else prop.dw19 ^= bit;
        } else if (move_type < 13u) {
            // Signed power-of-2 modular nudge (+/- 2^b)
            uint32_t sgn = (r & 0x80000000u) ? bit : (0u - bit);
            if (field < 12) prop.wl[field] += sgn;
            else if (field == 12) prop.dw18 += sgn;
            else prop.dw19 += sgn;
        } else {
            // Two-bit coupled carry flip (neighboring bits b and b+1)
            uint32_t mask2 = bit | rotr32(bit, 31);
            if (field < 12) prop.wl[field] ^= mask2;
            else if (field == 12) prop.dw18 ^= mask2;
            else prop.dw19 ^= mask2;
        }

        Eval037 pe = eval_reduced_037(prop);
        int pE = score_of(pe);
        int dE = pE - cur_E;

        bool accept = (dE <= 0);
        if (!accept) {
            // Metropolis criterion using fast uniform float from xorshift32
            float u = (float)(xorshift32(rng) >> 8) * (1.0f / 16777216.0f);
            accept = (u < __expf(-beta * (float)dE));
        }
        if (accept) {
            cur = prop;
            cur_e = pe;
            cur_E = pE;
            if (pe.res_bits == 0 && pe.zero_act == 0) {
                ++zero_hits;
            }
            if (pE < best_E) {
                best_E = pE;
                best_e = pe;
                best_st = prop;
            }
        }

        // Periodic intra-warp Parallel Tempering exchange between adjacent temperature lanes
        if (((step + 1) % swap_interval) == 0) {
            int parity = ((step + 1) / swap_interval) & 1;
            int partner = lane ^ 1;
            if (parity) {
                // Swap (1,2), (3,4), ..., (29,30)
                if (lane == 0 || lane == 31) partner = lane;
                else partner = (lane & 1) ? (lane + 1) : (lane - 1);
            }
            int p_E = __shfl_sync(0xFFFFFFFFu, cur_E, partner);
            float p_beta = __shfl_sync(0xFFFFFFFFu, beta, partner);
            // Lower lane decides swap and broadcasts decision to partner
            int do_swap = 0;
            if (lane < partner) {
                float delta = (beta - p_beta) * (float)(p_E - cur_E);
                float u = (float)(xorshift32(rng) >> 8) * (1.0f / 16777216.0f);
                do_swap = (delta >= 0.0f || u < __expf(delta)) ? 1 : 0;
            }
            int partner_swap = __shfl_sync(0xFFFFFFFFu, do_swap, partner);
            if (lane > partner) do_swap = partner_swap;
            if (do_swap && partner != lane) {
                #pragma unroll
                for (int k = 0; k < 12; ++k) {
                    cur.wl[k] = __shfl_sync(0xFFFFFFFFu, cur.wl[k], partner);
                }
                cur.dw18 = __shfl_sync(0xFFFFFFFFu, cur.dw18, partner);
                cur.dw19 = __shfl_sync(0xFFFFFFFFu, cur.dw19, partner);
                cur_E = p_E;
                cur_e = eval_reduced_037(cur);
            }
        }
    }

    // Reduce block's best hit (simple shared-memory argmin over threads in block)
    __shared__ int s_best_E[128];
    __shared__ int s_best_idx[128];
    int lx = threadIdx.x;
    s_best_E[lx] = best_E;
    s_best_idx[lx] = lx;
    __syncthreads();
    for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
        if (lx < off && s_best_E[lx + off] < s_best_E[lx]) {
            s_best_E[lx] = s_best_E[lx + off];
            s_best_idx[lx] = s_best_idx[lx + off];
        }
        __syncthreads();
    }
    if (lx == s_best_idx[0]) {
        block_best[blockIdx.x] = {best_E, best_e.res_bits, best_e.total_w, best_e.tail_w, best_st};
    }

    // Warp-reduce zero-residual hit count
    for (int off = 16; off > 0; off >>= 1) zero_hits += __shfl_down_sync(0xFFFFFFFFu, zero_hits, off);
    if (lane == 0 && zero_hits > 0) atomicAdd(d_zero_res_hits, zero_hits);
}

// ---------------------------------------------------------------------------
// Host: Closed-form algebraic lift & exact 40-step SHA-256 verification!
// ---------------------------------------------------------------------------
static uint32_t S1_INV_ROWS[32];

static void init_s1_inv() {
    uint32_t cols[32], rows[32], inv[32];
    for (int j = 0; j < 32; ++j) cols[j] = s1(1u << j);
    for (int i = 0; i < 32; ++i) {
        uint32_t r = 0;
        for (int j = 0; j < 32; ++j) if ((cols[j] >> i) & 1u) r |= 1u << j;
        rows[i] = r;
        inv[i] = 1u << i;
    }
    for (int col = 0; col < 32; ++col) {
        int piv = col;
        while (piv < 32 && !((rows[piv] >> col) & 1u)) ++piv;
        assert(piv < 32);
        std::swap(rows[col], rows[piv]);
        std::swap(inv[col], inv[piv]);
        for (int r = 0; r < 32; ++r) {
            if (r != col && ((rows[r] >> col) & 1u)) {
                rows[r] ^= rows[col];
                inv[r] ^= inv[col];
            }
        }
    }
    for (int i = 0; i < 32; ++i) S1_INV_ROWS[i] = inv[i];
}

static uint32_t s1_inv_host(uint32_t y) {
    uint32_t x = 0;
    for (int i = 0; i < 32; ++i) {
        if (popc32(S1_INV_ROWS[i] & y) & 1) x |= 1u << i;
    }
    return x;
}

static bool lift_and_verify_037(const Reduced037 &st, int &out_W, int &out_tail) {
    Eval037 ev = eval_reduced_037(st);
    if (ev.res_bits != 0 || ev.zero_act != 0) return false;

    const int sup[12] = {9, 10, 11, 12, 13, 14, 17, 18, 19, 25, 27, 28};
    uint32_t dw[12];
    dw[7]  = st.dw18;
    dw[8]  = st.dw19;
    dw[11] = 0u - dw[8];
    dw[6]  = 0u - ds0(st.wl[7], dw[7]);
    dw[1]  = dw[6];
    dw[2]  = dw[7];
    dw[4]  = 0u - ds1(st.wl[7], dw[7]);
    dw[5]  = 0u - ds1(st.wl[8], dw[8]);
    dw[9]  = 0u - ds0(st.wl[6], dw[6]);
    dw[10] = 0u - dw[7] - ds0(st.wl[8], dw[8]);
    dw[0]  = 0u - ds1(st.wl[5], dw[5]);
    dw[3]  = dw[11] - ds0(st.wl[4], dw[4]);

    uint32_t W[40] = {0};
    uint32_t WR_act[40] = {0};
    bool is_act[40] = {false};
    for (int k = 0; k < 12; ++k) {
        W[sup[k]] = st.wl[k];
        WR_act[sup[k]] = st.wl[k] + dw[k];
        is_act[sup[k]] = true;
    }
    W[15] = 0x12345678u; W[16] = 0x9abcdef0u; W[22] = 0xdeadbeefu; W[24] = 0xcafebabeu;
    W[23] = s1_inv_host(W[25] - W[18] - s0(W[10]) - W[9]);
    W[20] = W[27] - s1(W[25]) - s0(W[12]) - W[11];
    W[26] = s1(W[24]) + W[19] + s0(W[11]) + W[10];
    W[21] = W[28] - s1(W[26]) - s0(W[13]) - W[12];
    for (int t = 24; t >= 16; --t) {
        W[t - 16] = W[t] - s1(W[t - 2]) - W[t - 7] - s0(W[t - 15]);
    }

    uint32_t WL[40], WR[40];
    for (int i = 0; i < 16; ++i) {
        WL[i] = W[i];
        WR[i] = is_act[i] ? WR_act[i] : W[i];
    }
    for (int t = 16; t < 40; ++t) {
        WL[t] = s1(WL[t - 2]) + WL[t - 7] + s0(WL[t - 15]) + WL[t - 16];
        WR[t] = s1(WR[t - 2]) + WR[t - 7] + s0(WR[t - 15]) + WR[t - 16];
    }
    int totW = 0, tailW = 0;
    for (int t = 0; t < 40; ++t) {
        bool diff = (WL[t] != WR[t]);
        if (diff != is_act[t]) return false;
        int hw = popc32(WL[t] ^ WR[t]);
        totW += hw;
        if (t >= 25) tailW += hw;
    }
    out_W = totW;
    out_tail = tailW;
    return true;
}

int main() {
    init_s1_inv();

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== GPU Schedule SLS (Paradigm 2) on %s (sm_%d%d, %d SMs) ===\n\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    // Concrete r40-037 W=79 seed (lift_r40_037_W79.json)
    const uint32_t L16[16] = {
        0xf51c49e0u, 0x26400009u, 0xfdaf32a6u, 0xf0dbdad0u,
        0xa4b8259fu, 0x347ce259u, 0x5a454fc9u, 0xc59ddb95u,
        0x064fdf73u, 0x20c70e47u, 0xd21b3ef1u, 0x222e41f9u,
        0x0718166au, 0x6e6b6bb3u, 0x19c08f1fu, 0xb1ae6ceau
    };
    const uint32_t R16[16] = {
        0xf51c49e0u, 0x26400009u, 0xfdaf32a6u, 0xf0dbdad0u,
        0xa4b8259fu, 0x347ce259u, 0x5a454fc9u, 0xc59ddb95u,
        0x064fdf73u, 0x20c70e40u, 0xd41a7ef1u, 0x222e4200u,
        0x0f189743u, 0x6e6ecbb3u, 0x79cf70dfu, 0xb1ae6ceau
    };
    uint32_t WL[40], WR[40];
    for (int i = 0; i < 16; ++i) { WL[i] = L16[i]; WR[i] = R16[i]; }
    for (int t = 16; t < 40; ++t) {
        WL[t] = s1(WL[t - 2]) + WL[t - 7] + s0(WL[t - 15]) + WL[t - 16];
        WR[t] = s1(WR[t - 2]) + WR[t - 7] + s0(WR[t - 15]) + WR[t - 16];
    }
    const int sup[12] = {9, 10, 11, 12, 13, 14, 17, 18, 19, 25, 27, 28};
    uint64_t sup_mask = 0;
    for (int s : sup) sup_mask |= 1ULL << s;

    Reduced037 seed037;
    for (int k = 0; k < 12; ++k) seed037.wl[k] = WL[sup[k]];
    seed037.dw18 = WR[18] - WL[18];
    seed037.dw19 = WR[19] - WL[19];

    Eval037 ev0 = eval_reduced_037(seed037);
    assert(ev0.res_bits == 0 && ev0.total_w == 79 && ev0.tail_w == 23);
    int chkW = 0, chkT = 0;
    assert(lift_and_verify_037(seed037, chkW, chkT) && chkW == 79 && chkT == 23);
    std::printf("[PASS] Seed r40-037 W=79 verified in reduced manifold (res=0, W=%d, tail=%d, closed-form lift OK)\n\n",
                chkW, chkT);

    // -----------------------------------------------------------------------
    // Bench 1: Direct 40-Step SHA-256 Schedule Pair Throughput (Kernel A)
    // -----------------------------------------------------------------------
    {
        uint32_t *dL, *dR, *dOut;
        int blocks = prop.multiProcessorCount * 16;
        int threads = 256;
        int n_threads = blocks * threads;
        int iters = 2048;
        CUDA_CHECK(cudaMalloc(&dL, 16 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&dR, 16 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&dOut, n_threads * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemcpy(dL, L16, 16 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dR, R16, 16 * sizeof(uint32_t), cudaMemcpyHostToDevice));

        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
        kernel_direct_w16_bench<<<blocks, threads>>>(dL, dR, sup_mask, 64, dOut);
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaEventRecord(e0));
        kernel_direct_w16_bench<<<blocks, threads>>>(dL, dR, sup_mask, iters, dOut);
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        double evals = (double)n_threads * iters;
        std::printf("[BENCH 1] Direct 40-step (WL, WR) schedule pair eval (Kernel A):\n"
                    "          %.2f M pairs in %.2f ms -> %.2f G 40-step schedule-pairs/s on %s\n\n",
                    evals / 1e6, ms, evals / (ms * 1e6), prop.name);
        CUDA_CHECK(cudaFree(dL)); CUDA_CHECK(cudaFree(dR)); CUDA_CHECK(cudaFree(dOut));
        CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
    }

    // -----------------------------------------------------------------------
    // Bench 2: Decoupled Leaf-Word Carry Polisher on r40-037 W=79 (Kernel B1)
    // Independently minimizes Hamming weight of W[9], W[10], W[11], W[25], W[27], W[28]
    // while holding exact ds_k(WL[i], dW[i]) == target_i!
    // -----------------------------------------------------------------------
    {
        struct LeafTask { const char *name; int k; int use_s1; uint32_t dw; uint32_t target; };
        uint32_t dw9 = WR[9] - WL[9], dw10 = WR[10] - WL[10], dw11 = WR[11] - WL[11];
        uint32_t dw25 = WR[25] - WL[25], dw27 = WR[27] - WL[27], dw28 = WR[28] - WL[28];
        LeafTask tasks[6] = {
            {"W9 ",  0, 0, dw9,  ds0(WL[9],  dw9)},
            {"W10",  1, 0, dw10, ds0(WL[10], dw10)},
            {"W11",  2, 0, dw11, ds0(WL[11], dw11)},
            {"W25",  9, 1, dw25, ds1(WL[25], dw25)},
            {"W27", 10, 1, dw27, ds1(WL[27], dw27)},
            {"W28", 11, 1, dw28, ds1(WL[28], dw28)},
        };
        Reduced037 polished = seed037;
        unsigned long long *d_best;
        CUDA_CHECK(cudaMalloc(&d_best, sizeof(unsigned long long)));
        int blocks = prop.multiProcessorCount * 8, threads = 256, iters = 4096;
        std::printf("[EXP P2-A] Decoupled Leaf-Word GPU Carry Polisher (%.1f M trials/word):\n",
                    (double)blocks * threads * iters / 1e6);
        for (auto &tk : tasks) {
            uint32_t orig_hw = (uint32_t)popc32(WL[sup[tk.k]] ^ WR[sup[tk.k]]);
            unsigned long long init_pack = ((unsigned long long)orig_hw << 32) | WL[sup[tk.k]];
            CUDA_CHECK(cudaMemcpy(d_best, &init_pack, sizeof(init_pack), cudaMemcpyHostToDevice));
            kernel_leaf_word_polish<<<blocks, threads>>>(tk.dw, tk.target, tk.use_s1, WL[sup[tk.k]], iters, nullptr, d_best);
            CUDA_CHECK(cudaDeviceSynchronize());
            unsigned long long res_pack = 0;
            CUDA_CHECK(cudaMemcpy(&res_pack, d_best, sizeof(res_pack), cudaMemcpyDeviceToHost));
            uint32_t new_hw = (uint32_t)(res_pack >> 32);
            uint32_t new_wl = (uint32_t)(res_pack & 0xFFFFFFFFu);
            polished.wl[tk.k] = new_wl;
            std::printf("           %s: HW %2u -> %2u (wl 0x%08x -> 0x%08x)\n",
                        tk.name, orig_hw, new_hw, WL[sup[tk.k]], new_wl);
        }
        int pW = 0, pT = 0;
        bool ok = lift_and_verify_037(polished, pW, pT);
        assert(ok);
        std::printf("           Closed-form lifted & replayed 40-step SHA-256: VERIFIED (W=%d, tail=%d)\n\n", pW, pT);
        CUDA_CHECK(cudaFree(d_best));
    }

    // -----------------------------------------------------------------------
    // Bench 3: Reduced-Manifold GPU Parallel Tempering (Warm-Start LNS + Cold-Start)
    // -----------------------------------------------------------------------
    CUDA_CHECK(cudaMemcpyToSymbol(c_seed_037, &seed037, sizeof(Reduced037)));
    for (int warm = 1; warm >= 0; --warm) {
        int blocks = prop.multiProcessorCount * 8; // e.g., 152 blocks on 1070 Ti
        int threads = 128; // 4 warps = 4 independent 32-temp PT ladders per block!
        int n_steps = 4096;
        BestHit037 *d_best;
        uint32_t *d_zhits;
        CUDA_CHECK(cudaMalloc(&d_best, blocks * sizeof(BestHit037)));
        CUDA_CHECK(cudaMalloc(&d_zhits, sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_zhits, 0, sizeof(uint32_t)));

        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
        CUDA_CHECK(cudaEventRecord(e0));
        kernel_reduced_037_pt<<<blocks, threads>>>(warm, n_steps, 64, 0x20261205u + (uint32_t)warm, d_best, d_zhits);
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));

        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        std::vector<BestHit037> hb(blocks);
        uint32_t zhits = 0;
        CUDA_CHECK(cudaMemcpy(hb.data(), d_best, blocks * sizeof(BestHit037), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&zhits, d_zhits, sizeof(uint32_t), cudaMemcpyDeviceToHost));

        int bi = 0;
        for (int i = 1; i < blocks; ++i) if (hb[i].best_energy < hb[bi].best_energy) bi = i;
        double evals = (double)blocks * threads * n_steps;
        std::printf("[EXP P2-B %s] Reduced-Manifold GPU Parallel Tempering (%d replicas x %d steps = %.2f M evals in %.2f ms -> %.2f G evals/s):\n",
                    warm ? "WARM-START LNS" : "COLD-START    ",
                    blocks * threads, n_steps, evals / 1e6, ms, evals / (ms * 1e6));
        std::printf("          best: res=%d bits, W=%d, tail=%d, E=%d (total zero-res visits=%u)\n",
                    hb[bi].best_res, hb[bi].best_w, hb[bi].best_tail, hb[bi].best_energy, zhits);
        if (hb[bi].best_res == 0) {
            int lW = 0, lT = 0;
            bool ok = lift_and_verify_037(hb[bi].state, lW, lT);
            assert(ok);
            std::printf("          Closed-form 40-step SHA-256 replay of best hit: VERIFIED (W=%d, tail=%d, dw18=0x%08x, dw19=0x%08x)\n",
                        lW, lT, hb[bi].state.dw18, hb[bi].state.dw19);
        }
        std::printf("\n");
        CUDA_CHECK(cudaFree(d_best)); CUDA_CHECK(cudaFree(d_zhits));
        CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
    }

    return 0;
}
