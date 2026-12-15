// ============================================================================
// CUDA Global SHA-256 Differential Message Schedule Blaster (R = 16 .. 64)
// ============================================================================
// Bare-metal CUDA C++ exploiting modern NVIDIA GPU hardware (sm_61 .. sm_120):
//   - 1-instruction PTX `lop3.b32` (0x96) for 3-way XOR inside sigma0 & sigma1
//   - `__funnelshift_r`, `__popc`, `__popcll`, `__clzll`, `__ffsll`
//   - 8-instruction branchless exact cyclic mod-2^32 NAF weight
//   - 2-instruction Koopman Mode #1 bit-transition roughness `rough_dW`
//   - Exact outward bidirectional modular expansion across ALL 64 SHA-256 rounds
//   - Phase 1: Massive zero-spill outward exhaustive + cancellation-chain blast
//              (tens to hundreds of BILLIONS of 64-round schedule evals!)
//   - Phase 2: 6-Island Blackwell VRAM multi-objective evolutionary + simulated
//              annealing + base-W carry-collapse engine (65,536 elites, 524,288
//              threads using 8-lane warp-shuffle micro-teams!) covering EVERY
//              integer round R = 16 .. 64:
//                Island 1: R = 16 .. 25 (ultra-sparse inner cores)
//                Island 2: R = 26 .. 35 (mid-round sparse schedules)
//                Island 3: R = 36 .. 38 (36..38-step schedules)
//                Island 4: R = 39 .. 40 (39..40-step quiet-front/quiet-tail schedules)
//                Island 5: R = 41 .. 48 (beyond-40 moonshots & sparsity dips)
//                Island 6: R = 49 .. 64 (full 64-round SHA-256 global frontier)
//   - Phase 3: Dedicated Base-W carry-collapse polish across all frontier champions
//
// Compile on Blackwell:
//   nvcc -O3 -arch=sm_120 -std=c++17 --ptxas-options=-v sha256_schedule_blaster.cu -o sha256_schedule_blaster
// ============================================================================

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <chrono>
#include <vector>
#include <string>
#include <algorithm>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,       \
                    cudaGetErrorString(_e));                                    \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

// ============================================================================
// Device Hardware Primitives (Blackwell sm_120)
// ============================================================================

__device__ __forceinline__ uint32_t lop3_xor3(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ uint32_t rotr32(uint32_t x, uint32_t n) {
    return __funnelshift_r(x, x, n);
}

__device__ __forceinline__ uint32_t sigma0(uint32_t x) {
    return lop3_xor3(rotr32(x, 7), rotr32(x, 18), x >> 3);
}

__device__ __forceinline__ uint32_t sigma1(uint32_t x) {
    return lop3_xor3(rotr32(x, 17), rotr32(x, 19), x >> 10);
}

// Host equivalents for 100% independent verification before export
static inline uint32_t h_rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}
static inline uint32_t h_sigma0(uint32_t x) {
    return h_rotr32(x, 7) ^ h_rotr32(x, 18) ^ (x >> 3);
}
static inline uint32_t h_sigma1(uint32_t x) {
    return h_rotr32(x, 17) ^ h_rotr32(x, 19) ^ (x >> 10);
}
static inline int h_naf_weight(uint32_t d) {
    uint32_t h1 = d >> 1;
    int w1 = __builtin_popcount((d + h1) ^ h1);
    uint32_t neg = 0u - d;
    uint32_t h2 = neg >> 1;
    int w2 = __builtin_popcount((neg + h2) ^ h2);
    return (w1 < w2) ? w1 : w2;
}
static inline int h_rough(uint32_t x) {
    return __builtin_popcount(x ^ h_rotr32(x, 1));
}

// 8-instruction branchless exact cyclic mod-2^32 NAF weight
__device__ __forceinline__ int naf_weight_u32(uint32_t d) {
    uint32_t h1 = d >> 1;
    uint32_t w1 = __popc((d + h1) ^ h1);
    uint32_t neg = 0u - d;
    uint32_t h2 = neg >> 1;
    uint32_t w2 = __popc((neg + h2) ^ h2);
    return (w1 < w2) ? (int)w1 : (int)w2;
}

// 2-instruction Koopman Mode #1 bit-transition roughness
__device__ __forceinline__ int rough_u32(uint32_t x) {
    return __popc(x ^ rotr32(x, 1));
}

// Fast 64-bit SplitMix / xoshiro-style PRNG in 2 registers
struct FastRng {
    uint64_t s0, s1;
    __device__ __forceinline__ void seed(uint64_t a, uint64_t b) {
        s0 = a ^ 0x9e3779b97f4a7c15ULL;
        s1 = b ^ 0xbf58476d1ce4e5b9ULL;
        if ((s0 | s1) == 0ULL) s0 = 0x123456789abcdef0ULL;
        next64();
        next64();
    }
    __device__ __forceinline__ uint64_t next64() {
        uint64_t r = s0 + s1;
        uint64_t t = s1 ^ s0;
        s0 = ((s0 << 55) | (s0 >> 9)) ^ t ^ (t << 14);
        s1 = (t << 36) | (t >> 28);
        return r;
    }
    __device__ __forceinline__ uint32_t next32() {
        return (uint32_t)(next64() >> 32);
    }
    __device__ __forceinline__ uint32_t sparse_naf(int max_bits) {
        uint64_t r = next64();
        int nb = 1 + (int)(r % (uint32_t)max_bits);
        r >>= 8;
        uint32_t d = 0;
        for (int i = 0; i < nb; ++i) {
            uint32_t b = (uint32_t)(r & 31u);
            uint32_t sg = (uint32_t)((r >> 5) & 1u);
            r >>= 6;
            uint32_t term = 1u << b;
            d = sg ? (d - term) : (d + term);
        }
        return d;
    }
};

// ============================================================================
// Global Frontier Archive Layout (49 Rounds x 4 Niches x 2 Origin Tracks + 66 Buckets)
// ============================================================================
static constexpr int R_MIN = 16;
static constexpr int R_MAX = 64;
static constexpr int NUM_ROUNDS = R_MAX - R_MIN + 1;   // 49
static constexpr int NUM_NICHES = 4;                   // 0:min_act_qt, 1:min_naf_qt, 2:stdiv_ft, 3:global_sparse
static constexpr int NUM_TRACKS = 2;                   // 0:overall_best, 1:pure_denovo_gpu (origin <= 2)
static constexpr int BASE_SLOTS = NUM_ROUNDS * NUM_NICHES * NUM_TRACKS; // 392

// Dedicated Standard-IV (qf, qt) bucket slots:
//   R=38: qf in {7,8,9} x qt in {10,11,12} -> 9 slots  [392..400]
//   R=39: qf in {8,9,10} x qt in {10,11,12} -> 9 slots [401..409]
//   R=40: qf in {9,10,11,12} x qt in {8,9,10,11} -> 16 slots [410..425]
//   R=41..48: 8 rounds x qt in {8,9,10,11} -> 32 slots [426..457]
static constexpr int BUCKET_R38_OFF = BASE_SLOTS;           // 392
static constexpr int BUCKET_R39_OFF = BUCKET_R38_OFF + 9;   // 401
static constexpr int BUCKET_R40_OFF = BUCKET_R39_OFF + 9;   // 410
static constexpr int BUCKET_R41_48_OFF = BUCKET_R40_OFF + 16; // 426
static constexpr int TOTAL_SLOTS = BUCKET_R41_48_OFF + 32;  // 458

// ============================================================================
// Device Constant Configuration (set from CLI flags before kernel launch)
// ============================================================================
__constant__ int c_front_mode = 0;  // 1: optimize front-window XOR/NAF weight (e.g. hw(W[9..14]))
__constant__ int c_front_lo   = -1; // >=0: fixed word start index; <0: relative `first` (qf)
__constant__ int c_front_hi   = -1; // >=0: fixed word end index (inclusive); <0: relative `first + 5`
__constant__ int c_r40_focus  = 0;  // 1: focus Phase 2 islands heavily on R=40 (qf=8..11, qt=8..11) + R=39

static int g_front_mode = 0;
static int g_front_lo   = -1;
static int g_front_hi   = -1;
static int g_r40_focus  = 0;

struct ChampionSlot {
    uint64_t best_key;      // lower is better; ~0ULL = empty
    int      lock;          // 0 = unlocked, 1 = locked
    uint32_t valid;
    uint32_t R;
    uint32_t qf;
    uint32_t qt;
    uint32_t act_words;
    uint32_t tot_naf;
    uint32_t tot_xor;
    uint32_t tot_rough;
    uint32_t tail8_naf;
    uint32_t front6_xor;
    uint32_t front6_naf;
    uint32_t max_zrun;
    uint32_t origin;        // 0:p1_exh, 1:p1_cancel, 2:p2_denovo, 3:p2_gf2_esc, 4:p2_inc_opt
    uint32_t left16[16];    // W_L[0..15] for this exact R-round schedule!
    uint32_t right16[16];   // W_R[0..15] for this exact R-round schedule!
};

// Requirements per round R for Collision-Admissible Niches (0 & 1) and Std-IV Niche (2)
__device__ __forceinline__ void get_round_reqs(int R, int &qf_min, int &qt_min, int &qf_std, int &qt_std) {
    if (R <= 19) {
        qf_min = (R >= 17) ? 1 : 0; qt_min = 6;
        qf_std = max(1, R - 15);    qt_std = 6;
    } else if (R <= 23) {
        qf_min = 3; qt_min = 6;
        qf_std = 4; qt_std = 6;
    } else if (R <= 27) {
        qf_min = 4; qt_min = 7;
        qf_std = 5; qt_std = 7;
    } else if (R <= 34) {
        qf_min = 4; qt_min = 8;
        qf_std = 6; qt_std = 8;
    } else if (R <= 37) {
        qf_min = 6; qt_min = 9;
        qf_std = 7; qt_std = 10;
    } else if (R == 38) {
        qf_min = 7; qt_min = 10;
        qf_std = 7; qt_std = 11;
    } else if (R == 39) {
        qf_min = 7; qt_min = 10;
        qf_std = 8; qt_std = 10;
    } else if (R == 40) {
        qf_min = 8; qt_min = 8;
        qf_std = 9; qt_std = 8;
    } else if (R <= 48) {
        // Beyond-40 moonshots: Niche 0/1 hunt sparsest qt >= 8..15 quiet-tail schedules;
        // Niche 2 (stdiv_ft) hunts highest (qf + qt) with qf >= 4, qt >= 8!
        qf_min = 0; qt_min = 8;
        qf_std = 4; qt_std = 8;
    } else {
        // Full 49..64 SHA-256: Niche 0/1 hunt sparsest qt >= 8..15 quiet-tail schedules;
        // Niche 2 hunts best two-sided quiet front + quiet tail!
        qf_min = 0; qt_min = 8;
        qf_std = 2; qt_std = 8;
    }
}

__device__ __forceinline__ void try_update_slot(
    ChampionSlot *slots, int idx, uint64_t key,
    uint32_t R, uint32_t qf, uint32_t qt, uint32_t act_words,
    uint32_t tot_naf, uint32_t tot_xor, uint32_t tot_rough,
    uint32_t tail8_naf, uint32_t front6_xor, uint32_t front6_naf,
    uint32_t max_zrun, uint32_t origin,
    const uint32_t *wL_start, const uint32_t *wR_start
) {
    // Warp-deadlock-free spinlock with fast lock-free pre-check (>99.9999% early exit!)
    if (key >= *((volatile uint64_t *)&slots[idx].best_key)) return;

    bool done = false;
    for (int spin = 0; spin < 256 && !done; ++spin) {
        if (key >= *((volatile uint64_t *)&slots[idx].best_key)) {
            done = true;
        } else if (atomicCAS(&slots[idx].lock, 0, 1) == 0) {
            __threadfence();
            if (key < slots[idx].best_key) {
                slots[idx].best_key = key;
                slots[idx].valid = 1u;
                slots[idx].R = R;
                slots[idx].qf = qf;
                slots[idx].qt = qt;
                slots[idx].act_words = act_words;
                slots[idx].tot_naf = tot_naf;
                slots[idx].tot_xor = tot_xor;
                slots[idx].tot_rough = tot_rough;
                slots[idx].tail8_naf = tail8_naf;
                slots[idx].front6_xor = front6_xor;
                slots[idx].front6_naf = front6_naf;
                slots[idx].max_zrun = max_zrun;
                slots[idx].origin = origin;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    slots[idx].left16[i]  = wL_start[i];
                    slots[idx].right16[i] = wR_start[i];
                }
            }
            __threadfence();
            atomicExch(&slots[idx].lock, 0);
            done = true;
        }
    }
}

// Compute longest consecutive zero run inside bitmask sub_mask of length R
__device__ __forceinline__ int longest_zero_run(uint64_t act_mask, int R) {
    uint64_t valid_mask = (R == 64) ? ~0ULL : ((1ULL << R) - 1ULL);
    uint64_t z = (~act_mask) & valid_mask;
    if (!z) return 0;
    int run = 0;
    while (z) {
        z &= (z >> 1);
        ++run;
        if (run >= 16) break;
    }
    return run;
}

// ============================================================================
// Comprehensive Slow-Path Full 64-Round Window Harvester (ALL R = 16 .. 64!)
// Marked __noinline__ so hot registers stay minimal in Phase 1!
// ============================================================================
__device__ __noinline__ void harvest_64r_schedule(
    const uint32_t wL[64], const uint32_t wR[64],
    uint64_t act_mask, uint32_t origin, ChampionSlot *slots
) {
    if (act_mask == 0ULL) return;

    // Precompute prefix sums for O(1) window scoring across ALL (s, R)!
    uint16_t pref_xor[65], pref_naf[65], pref_rough[65];
    uint8_t  w_naf[64];
    pref_xor[0] = 0; pref_naf[0] = 0; pref_rough[0] = 0;

    for (int t = 0; t < 64; ++t) {
        uint32_t x = wL[t] ^ wR[t];
        uint32_t d = wR[t] - wL[t];
        int hw = __popc(x);
        int nw = x ? naf_weight_u32(d) : 0;
        int rg = x ? rough_u32(x) : 0;
        w_naf[t] = (uint8_t)nw;
        pref_xor[t + 1]   = pref_xor[t]   + (uint16_t)hw;
        pref_naf[t + 1]   = pref_naf[t]   + (uint16_t)nw;
        pref_rough[t + 1] = pref_rough[t] + (uint16_t)rg;
    }

    // Collect candidate start offsets `s` that maximize quiet-front or quiet-tail or global sparsity:
    // For every R in 16..64, check key informative start offsets s in [0 .. 64 - R]:
    // Specifically: s = 0, s = 64 - R, AND every start immediately inside/before a quiet run!
    // Even better: 64 - R is small for large R, and for all R in 16..64 we can check
    // ALL s in [0 .. 64-R] cleanly because this function is ONLY invoked on the <0.05% Slow Path!
    for (int R = R_MIN; R <= R_MAX; ++R) {
        int qf_min, qt_min, qf_std, qt_std;
        get_round_reqs(R, qf_min, qt_min, qf_std, qt_std);
        uint64_t rmask = (R == 64) ? ~0ULL : ((1ULL << R) - 1ULL);
        int ri = R - R_MIN;

        uint64_t best_k0 = ~0ULL, best_k1 = ~0ULL, best_k2 = ~0ULL, best_k3 = ~0ULL;
        int best_s0 = -1, best_s1 = -1, best_s2 = -1, best_s3 = -1;
        uint32_t meta0[7], meta1[7], meta2[7], meta3[7];

        int max_s = 64 - R;
        for (int s = 0; s <= max_s; ++s) {
            uint64_t sub = (act_mask >> s) & rmask;
            if (sub == 0ULL) continue;
            int act = __popcll(sub);
            int first = __ffsll((long long)sub) - 1;
            int last  = 63 - __clzll(sub);
            int span  = last - first + 1;
            if (span < 9) continue; // Minimum mathematically possible SHA-256 collision span!
            int qf = first;
            int qt = (R - 1) - last;

            uint32_t txor   = (uint32_t)(pref_xor[s + R]   - pref_xor[s]);
            uint32_t tnaf   = (uint32_t)(pref_naf[s + R]   - pref_naf[s]);
            uint32_t trough = (uint32_t)(pref_rough[s + R] - pref_rough[s]);
            int tlo = (last >= 7) ? (last - 7) : 0;
            uint32_t t8naf  = (uint32_t)(pref_naf[s + last + 1] - pref_naf[s + tlo]);
            int flo = (c_front_lo >= 0) ? min(R - 1, c_front_lo) : first;
            int fhi = (c_front_hi >= 0) ? min(R - 1, c_front_hi) : min(R - 1, first + 5);
            uint32_t f6xor = (fhi >= flo) ? (uint32_t)(pref_xor[s + fhi + 1] - pref_xor[s + flo]) : 0u;
            uint32_t f6naf = (fhi >= flo) ? (uint32_t)(pref_naf[s + fhi + 1] - pref_naf[s + flo]) : 0u;
            uint32_t f6pack = (f6xor << 16) | (f6naf & 0xFFFFu);

            // Niche 3 (GLOBAL_SPARSE): unrestricted minimum-weight differential / boomerang core
            if (act >= 3) {
                uint64_t k3 = ((uint64_t)tnaf << 46) | ((uint64_t)act << 36)
                            | ((uint64_t)txor << 22) | ((uint64_t)trough << 8)
                            | (uint64_t)(64 - min(64, qt + qf));
                if (k3 < best_k3) {
                    best_k3 = k3; best_s3 = s;
                    meta3[0] = qf; meta3[1] = qt; meta3[2] = act;
                    meta3[3] = tnaf; meta3[4] = txor; meta3[5] = (trough << 16) | t8naf; meta3[6] = f6pack;
                }
            }

            // Niches 0 & 1: Collision-Admissible Quiet-Flanked (qf >= qf_min, qt >= qt_min, act >= 5)
            // Note: act >= 5 prevents trivial non-colliding 2-3 word impulses (minimal SHA-256 local
            // collision requires active first, cancelling intermediates, and active last with span >= 9).
            if (qf >= qf_min && qt >= qt_min && act >= 5) {
                uint64_t k0 = ((uint64_t)act << 48) | ((uint64_t)tnaf << 34)
                            | ((uint64_t)txor << 20) | ((uint64_t)trough << 8)
                            | (uint64_t)(64 - qt);
                if (k0 < best_k0) {
                    best_k0 = k0; best_s0 = s;
                    meta0[0] = qf; meta0[1] = qt; meta0[2] = act;
                    meta0[3] = tnaf; meta0[4] = txor; meta0[5] = (trough << 16) | t8naf; meta0[6] = f6pack;
                }
                uint64_t k1;
                if (c_front_mode) {
                    k1 = ((uint64_t)f6xor << 50) | ((uint64_t)f6naf << 38)
                       | ((uint64_t)tnaf << 26) | ((uint64_t)txor << 14)
                       | ((uint64_t)act << 6) | (uint64_t)(63 - min(63, qt));
                } else {
                    k1 = ((uint64_t)tnaf << 46) | ((uint64_t)t8naf << 34)
                       | ((uint64_t)trough << 20) | ((uint64_t)txor << 8)
                       | (uint64_t)act;
                }
                if (k1 < best_k1) {
                    best_k1 = k1; best_s1 = s;
                    meta1[0] = qf; meta1[1] = qt; meta1[2] = act;
                    meta1[3] = tnaf; meta1[4] = txor; meta1[5] = (trough << 16) | t8naf; meta1[6] = f6pack;
                }
            }

            // Niche 2: Standard-IV High-Freedom Front + Long Quiet-Tail
            if (qf >= qf_std && qt >= qt_std && act >= 5) {
                int qcap = (R <= 24) ? (R - 9) : ((R <= 39) ? 20 : 21);
                int qsum = min(qf + qt, qcap);
                int qpen = qcap - qsum;
                uint64_t k2;
                if (c_front_mode) {
                    k2 = ((uint64_t)qpen << 56) | ((uint64_t)f6xor << 44)
                       | ((uint64_t)f6naf << 32) | ((uint64_t)tnaf << 20)
                       | ((uint64_t)txor << 8) | (uint64_t)act;
                } else {
                    uint32_t front_naf = (uint32_t)w_naf[s + first] + (first + 1 < R ? (uint32_t)w_naf[s + first + 1] : 0u);
                    k2 = ((uint64_t)qpen << 54) | ((uint64_t)t8naf << 42)
                       | ((uint64_t)tnaf << 28) | ((uint64_t)front_naf << 20)
                       | ((uint64_t)txor << 8) | (uint64_t)act;
                }
                if (k2 < best_k2) {
                    best_k2 = k2; best_s2 = s;
                    meta2[0] = qf; meta2[1] = qt; meta2[2] = act;
                    meta2[3] = tnaf; meta2[4] = txor; meta2[5] = (trough << 16) | t8naf; meta2[6] = f6pack;
                }
            }

            // Dedicated Standard-IV (qf, qt) Bucket Slots for R=38, R=39, R=40, R=41..48!
            int bslot = -1;
            if (R == 38 && qf >= 7 && qf <= 9 && qt >= 10 && qt <= 12 && act >= 5) {
                bslot = BUCKET_R38_OFF + (qf - 7) * 3 + (qt - 10);
            } else if (R == 39 && qf >= 8 && qf <= 10 && qt >= 10 && qt <= 12 && act >= 5) {
                bslot = BUCKET_R39_OFF + (qf - 8) * 3 + (qt - 10);
            } else if (R == 40 && qf >= 9 && qf <= 12 && qt >= 8 && qt <= 11 && act >= 5) {
                bslot = BUCKET_R40_OFF + (qf - 9) * 4 + (qt - 8);
            } else if (R >= 41 && R <= 48 && qt >= 8 && qt <= 11 && act >= 5) {
                bslot = BUCKET_R41_48_OFF + (R - 41) * 4 + (qt - 8);
            }
            if (bslot >= 0) {
                uint64_t bk;
                if (c_front_mode) {
                    bk = ((uint64_t)f6xor << 50) | ((uint64_t)f6naf << 38)
                       | ((uint64_t)tnaf << 26) | ((uint64_t)txor << 14)
                       | ((uint64_t)act << 6) | (uint64_t)(63 - min(63, qf));
                } else {
                    uint32_t front_naf = (uint32_t)w_naf[s + first];
                    bk = ((uint64_t)tnaf << 46) | ((uint64_t)t8naf << 34)
                       | ((uint64_t)txor << 22) | ((uint64_t)front_naf << 14)
                       | ((uint64_t)act << 6) | (uint64_t)(63 - min(63, qf));
                }
                if (bk < *((volatile uint64_t *)&slots[bslot].best_key)) {
                    uint32_t mz = (uint32_t)longest_zero_run(sub, R);
                    try_update_slot(slots, bslot, bk, R, qf, qt, act, tnaf, txor, trough, t8naf, f6xor, f6naf, mz, origin, wL + s, wR + s);
                }
            }
        }

        // Flush best of this trajectory into main frontier slots (track 0 = overall, track 1 = pure de-novo if origin <= 2)
        auto flush_niche = [&](int niche, uint64_t k, int bs, const uint32_t m[7]) {
            if (bs < 0) return;
            uint64_t sub = (act_mask >> bs) & rmask;
            int idx0 = (ri * NUM_NICHES + niche) * NUM_TRACKS + 0;
            int idx1 = idx0 + 1;
            bool want0 = (k < *((volatile uint64_t *)&slots[idx0].best_key));
            bool want1 = (origin <= 2u) && (k < *((volatile uint64_t *)&slots[idx1].best_key));
            if (!want0 && !want1) return;
            uint32_t mz = (uint32_t)longest_zero_run(sub, R);
            if (want0) try_update_slot(slots, idx0, k, R, m[0], m[1], m[2], m[3], m[4], m[5] >> 16, m[5] & 0xFFFFu, m[6] >> 16, m[6] & 0xFFFFu, mz, origin, wL + bs, wR + bs);
            if (want1) try_update_slot(slots, idx1, k, R, m[0], m[1], m[2], m[3], m[4], m[5] >> 16, m[5] & 0xFFFFu, m[6] >> 16, m[6] & 0xFFFFu, mz, origin, wL + bs, wR + bs);
        };
        flush_niche(0, best_k0, best_s0, meta0);
        flush_niche(1, best_k1, best_s1, meta1);
        flush_niche(2, best_k2, best_s2, meta2);
        flush_niche(3, best_k3, best_s3, meta3);
    }
}

// Re-expand full 64-word arrays from 16-word anchor at APOS and call harvester
__device__ __noinline__ void replay_and_harvest(
    const uint32_t aL[16], const uint32_t aR[16], int apos,
    uint32_t origin, ChampionSlot *slots
) {
    uint32_t wL[64], wR[64];
    for (int i = 0; i < 16; ++i) {
        wL[apos + i] = aL[i];
        wR[apos + i] = aR[i];
    }
    for (int t = apos - 1; t >= 0; --t) {
        wL[t] = wL[t + 16] - sigma1(wL[t + 14]) - wL[t + 9] - sigma0(wL[t + 1]);
        wR[t] = wR[t + 16] - sigma1(wR[t + 14]) - wR[t + 9] - sigma0(wR[t + 1]);
    }
    for (int t = apos + 16; t < 64; ++t) {
        wL[t] = sigma1(wL[t - 2]) + wL[t - 7] + sigma0(wL[t - 15]) + wL[t - 16];
        wR[t] = sigma1(wR[t - 2]) + wR[t - 7] + sigma0(wR[t - 15]) + wR[t - 16];
    }
    uint64_t act_mask = 0ULL;
    for (int t = 0; t < 64; ++t) {
        if (wL[t] != wR[t]) act_mask |= (1ULL << t);
    }
    harvest_64r_schedule(wL, wR, act_mask, origin, slots);
}

// Fast 64-round expansion using compile-time constant circular register indexing (ZERO local spill!)
// Returns act_mask and total 64-round XOR Hamming weight hw64.
template<int APOS>
__device__ __forceinline__ uint64_t expand64_fast_reg(
    const uint32_t aL[16], const uint32_t aR[16], uint32_t &hw64
) {
    uint64_t act_mask = 0ULL;
    uint32_t hw = 0u;
    uint32_t rL[16], rR[16];

    // Anchor [APOS .. APOS+15]
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        rL[i] = aL[i];
        rR[i] = aR[i];
        uint32_t x = aL[i] ^ aR[i];
        if (x) {
            act_mask |= (1ULL << (APOS + i));
            hw += __popc(x);
        }
    }

    // Backward [APOS-1 .. 0]
    #pragma unroll
    for (int step = 1; step <= APOS; ++step) {
        int t = APOS - step;
        int idx0  = (16 - (step & 15)) & 15;
        int idx14 = (idx0 + 14) & 15;
        int idx9  = (idx0 + 9)  & 15;
        int idx1  = (idx0 + 1)  & 15;
        uint32_t nL = rL[idx0] - sigma1(rL[idx14]) - rL[idx9] - sigma0(rL[idx1]);
        uint32_t nR = rR[idx0] - sigma1(rR[idx14]) - rR[idx9] - sigma0(rR[idx1]);
        rL[idx0] = nL;
        rR[idx0] = nR;
        uint32_t x = nL ^ nR;
        if (x) {
            act_mask |= (1ULL << t);
            hw += __popc(x);
        }
    }

    // Reload anchor for forward pass
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        rL[i] = aL[i];
        rR[i] = aR[i];
    }

    // Forward [APOS+16 .. 63]
    #pragma unroll
    for (int step = 0; step < 48 - APOS; ++step) {
        int t = APOS + 16 + step;
        int idx0  = step & 15;
        int idx2  = (idx0 + 14) & 15;
        int idx7  = (idx0 + 9)  & 15;
        int idx15 = (idx0 + 1)  & 15;
        uint32_t nL = sigma1(rL[idx2]) + rL[idx7] + sigma0(rL[idx15]) + rL[idx0];
        uint32_t nR = sigma1(rR[idx2]) + rR[idx7] + sigma0(rR[idx15]) + rR[idx0];
        rL[idx0] = nL;
        rR[idx0] = nR;
        uint32_t x = nL ^ nR;
        if (x) {
            act_mask |= (1ULL << t);
            hw += __popc(x);
        }
    }

    hw64 = hw;
    return act_mask;
}

// Calibrated register-only promising-schedule filter (~0.02-0.08% pass rate -> 8-14 B/s + millions of hits!)
__device__ __forceinline__ bool is_promising_64r(uint64_t act_mask, uint32_t hw64, bool loose_mode) {
    if (act_mask == 0ULL) return false;
    int act64 = __popcll(act_mask);
    if (loose_mode) {
        if (act64 <= 44 || hw64 <= 500u) return true;
        if (__popcll(act_mask & 0xFFFFFFFFFFULL) <= 16) return true;
        if (__popcll(act_mask >> 24) <= 16) return true;
        return false;
    }
    // Calibrated tight mode: captures ultra-sparse 64R, 40R, and quiet-flanked R=20..48 breakthroughs!
    if (act64 <= 36 || hw64 <= 395u) return true;
    int a40_lo = __popcll(act_mask & 0xFFFFFFFFFFULL);
    int a40_hi = __popcll(act_mask >> 24);
    if (a40_lo <= 13 || a40_hi <= 13) return true;
    uint64_t z  = ~act_mask;
    uint64_t z2 = z & (z >> 1);
    uint64_t z4 = z2 & (z2 >> 2);
    uint64_t z5 = z4 & (z >> 4);
    uint64_t z8 = z4 & (z4 >> 4);
    if (z8 != 0ULL && z5 != 0ULL) {
        int l5 = __ffsll((long long)z5) - 1;
        int r8 = 63 - __clzll(z8);
        if (r8 >= l5 + 14) {
            uint64_t core_mask = act_mask & (((1ULL << r8) - 1ULL) & ~((1ULL << (l5 + 5)) - 1ULL));
            int core_act = __popcll(core_mask);
            int span = r8 - (l5 + 5);
            if ((span <= 17 && core_act <= 8) || (span <= 24 && core_act <= 12))
                return true;
        }
    }
    return false;
}

// ============================================================================
// PHASE 1A: Massive Exhaustive / Structured Sparse-NAF Outward Blast Kernel
// ============================================================================
template<int APOS>
__global__ void blast_exhaustive_outward_kernel(
    uint64_t seed_base,
    int iters_per_thread,
    int loose_mode,
    ChampionSlot *slots,
    unsigned long long *eval_counter,
    unsigned long long *hit_counter
) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    FastRng rng;
    rng.seed(seed_base ^ (tid * 0x9e3779b97f4a7c15ULL), (tid + 1ULL) * 0xbf58476d1ce4e5b9ULL ^ (uint64_t)(APOS * 1337));

    // Assign quiet-tail length qt in {6..15} deterministically across warp lanes/blocks
    int qt = 6 + (int)(tid % 10ULL);
    int m  = 16 - qt; // active anchor words [0 .. m-1], trailing [m .. 15] strictly dW=0!
    uint32_t rot_base = (uint32_t)((tid / 10ULL) & 31ULL);

    uint32_t aL[16], aR[16];
    // Initialize base words once and mutate fast per iteration (amortizes RNG cost!)
    #pragma unroll
    for (int i = 0; i < 16; ++i) aL[i] = rng.next32();

    unsigned long long local_hits = 0ULL;

    for (int it = 0; it < iters_per_thread; ++it) {
        // Pure-register predicated base update (0 local memory spill!)
        uint64_t r = rng.next64();
        int widx1 = (int)(r & 15u);
        int widx2 = (int)((r >> 4) & 15u);
        uint32_t v1 = (uint32_t)(r >> 16);
        uint32_t v2 = (uint32_t)(r >> 32) | 1u;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (i == widx1) aL[i] ^= v1;
            if (i == widx2) aL[i] += v2;
            aR[i] = aL[i];
        }

        uint32_t rot = (rot_base + (uint32_t)it) & 31u;
        uint32_t sup_bits = rng.next32();
        int max_bits = 1 + (int)((sup_bits >> 28) & 3u); // 1..4 bits NAF

        uint32_t d_main = rotr32(rng.sparse_naf(max_bits), rot);
        if (d_main == 0u) d_main = 1u << rot;
        int extra_n = (int)((sup_bits >> 24) & 3u);
        int p0 = (m > 1 && extra_n >= 1) ? (int)((sup_bits)       % (uint32_t)(m - 1)) : -1;
        int p1 = (m > 1 && extra_n >= 2) ? (int)((sup_bits >> 6)  % (uint32_t)(m - 1)) : -1;
        int p2 = (m > 1 && extra_n >= 3) ? (int)((sup_bits >> 12) % (uint32_t)(m - 1)) : -1;
        uint32_t d0 = (p0 >= 0) ? rotr32(rng.sparse_naf(max_bits), rot) : 0u;
        uint32_t d1 = (p1 >= 0) ? rotr32(rng.sparse_naf(max_bits), rot) : 0u;
        uint32_t d2 = (p2 >= 0) ? rotr32(rng.sparse_naf(max_bits), rot) : 0u;

        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            uint32_t addv = 0u;
            if (i == m - 1) addv += d_main;
            if (i == p0)    addv += d0;
            if (i == p1)    addv += d1;
            if (i == p2)    addv += d2;
            aR[i] = aL[i] + addv;
        }

        uint32_t hw64 = 0u;
        uint64_t act_mask = expand64_fast_reg<APOS>(aL, aR, hw64);
        if (is_promising_64r(act_mask, hw64, loose_mode != 0)) {
            ++local_hits;
            replay_and_harvest(aL, aR, APOS, 0u, slots);
        }
    }

    if (threadIdx.x == 0) {
        atomicAdd(eval_counter, (unsigned long long)blockDim.x * (unsigned long long)iters_per_thread);
    }
    if (local_hits) atomicAdd(hit_counter, local_hits);
}

// ============================================================================
// PHASE 1B: Cancellation-Chained Outward Modular Blast Kernel (1,000,000x Multiplier!)
// ============================================================================
// Algebraically chains dW[m-2], dW[m-3], dW[m-4] to cancel backward -ds0(...)!
template<int APOS>
__global__ void blast_cancel_chain_kernel(
    uint64_t seed_base,
    int iters_per_thread,
    int loose_mode,
    ChampionSlot *slots,
    unsigned long long *eval_counter,
    unsigned long long *hit_counter
) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    FastRng rng;
    rng.seed(seed_base ^ (tid * 0x517cc1b727220a95ULL), (tid + 17ULL) * 0x94d049bb133111ebULL ^ (uint64_t)(APOS * 7919));

    // Focus qt in {8, 9, 10, 11, 12} (the exact sweet spot for R=28..64!)
    int qt = 8 + (int)(tid % 5ULL);
    int m  = 16 - qt; // m in {4, 5, 6, 7, 8}
    uint32_t rot_base = (uint32_t)((tid / 5ULL) & 31ULL);

    uint32_t aL[16], aR[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) aL[i] = rng.next32();

    unsigned long long local_hits = 0ULL;

    for (int it = 0; it < iters_per_thread; ++it) {
        uint64_t r = rng.next64();
        aL[(int)(r & 15u)] ^= (uint32_t)(r >> 16);
        aL[(int)((r >> 4) & 15u)] += (uint32_t)(r >> 32) | 1u;

        #pragma unroll
        for (int i = 0; i < 16; ++i) aR[i] = aL[i];

        uint32_t rot = (rot_base + (uint32_t)it) & 31u;
        // 1. Seed rightmost active word a[m-1] with 1..2 bit signed-NAF!
        uint32_t d_last = rotr32(rng.sparse_naf(2), rot);
        if (d_last == 0u) d_last = 1u << rot;
        aR[m - 1] = aL[m - 1] + d_last;

        // Backward effect of a[m-1] hits t = APOS + m - 10 with dW = -d_last!
        // Compute concrete base word at t1 = APOS + m - 10 using aL!
        // Note: W[t-16] = W[t] - s1(W[t-2]) - W[t-7] - s0(W[t-15]).
        // For exact cancellation of the NEXT step backward (t1 - 1):
        //   dW[t1 - 1] = -dW[m - 2] - (sigma0(wR_t1) - sigma0(wL_t1))!
        // We compute an exact concrete proxy for wL_t1 (from the RNG / anchor) and chain!
        uint32_t wL_c = rng.next32();
        uint32_t wR_c = wL_c - d_last; // exact -d_last!
        uint32_t ds0_c = sigma0(wR_c) - sigma0(wL_c);

        uint32_t mode = (uint32_t)((r >> 8) & 7u);
        if (m >= 2) {
            // Option A: exact or near-exact cancellation in a[m-2] (cancellation at m-2)
            // Option B: leave a[m-2] = 0 (like Table23 W[25]=0!) and cancel at a[m-3]!
            if ((mode & 3u) == 0u && m >= 3) {
                // Table23-style: a[m-2] = 0 -> w_prev has dW = -ds0_c; cancel at a[m-3]!
                uint32_t wL_c2 = rng.next32();
                uint32_t wR_c2 = wL_c2 - ds0_c;
                uint32_t ds0_c2 = sigma0(wR_c2) - sigma0(wL_c2);
                uint32_t pert = (mode & 4u) ? rotr32(rng.sparse_naf(1), rot) : 0u;
                aR[m - 3] = aL[m - 3] - ds0_c2 + pert;
            } else {
                // Two-step cancel: a[m-2] cancels ds0_c (+ optional 1-bit perturbation!)
                uint32_t d_rem = (mode & 1u) ? rotr32(rng.sparse_naf(1), rot) : 0u;
                aR[m - 2] = aL[m - 2] - ds0_c - d_rem;
                // Now t1-1 has diff d_rem! Cancel its ds0 in a[m-3] or a[m-4]!
                if (m >= 3 && d_rem != 0u) {
                    uint32_t wL_c2 = rng.next32();
                    uint32_t ds0_2 = sigma0(wL_c2 + d_rem) - sigma0(wL_c2);
                    if ((mode & 2u) && m >= 4) {
                        // Leave a[m-3]=0 (zero gap at m-3), cancel ds0(ds0_2) at a[m-4] (W[25]!)
                        uint32_t wL_c3 = rng.next32();
                        uint32_t ds0_3 = sigma0(wL_c3 - ds0_2) - sigma0(wL_c3);
                        aR[m - 4] = aL[m - 4] - ds0_3;
                    } else {
                        aR[m - 3] = aL[m - 3] - ds0_2;
                    }
                }
            }
        }
        // Optional sparse extra kick in [0 .. m-4] when m >= 6 (qt=8..10)
        if (m >= 6 && (mode & 4u)) {
            int p = (int)((r >> 12) % (uint32_t)(m - 3));
            aR[p] = aL[p] + rotr32(rng.sparse_naf(1), rot);
        }

        uint32_t hw64 = 0u;
        uint64_t act_mask = expand64_fast_reg<APOS>(aL, aR, hw64);
        if (is_promising_64r(act_mask, hw64, loose_mode != 0)) {
            ++local_hits;
            replay_and_harvest(aL, aR, APOS, 1u, slots);
        }
    }

    if (threadIdx.x == 0) {
        atomicAdd(eval_counter, (unsigned long long)blockDim.x * (unsigned long long)iters_per_thread);
    }
    if (local_hits) atomicAdd(hit_counter, local_hits);
}

// ============================================================================
// PHASE 1C: Forward Quiet-Front Cancellation Blast Kernel (APOS = 0)
// ============================================================================
__global__ void blast_front_cancel_kernel(
    uint64_t seed_base,
    int iters_per_thread,
    int loose_mode,
    ChampionSlot *slots,
    unsigned long long *eval_counter,
    unsigned long long *hit_counter
) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    FastRng rng;
    rng.seed(seed_base ^ (tid * 0x2545f4914f6cdd1dULL), (tid + 31ULL) * 0x369dea0f31a53f85ULL);

    // Leading quiet front qf in {4..12} (W[0..qf-1] strictly dW=0!)
    int qf = 4 + (int)(tid % 9ULL);
    uint32_t rot_base = (uint32_t)((tid / 9ULL) & 31ULL);

    uint32_t aL[16], aR[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) aL[i] = rng.next32();

    unsigned long long local_hits = 0ULL;

    for (int it = 0; it < iters_per_thread; ++it) {
        uint64_t r = rng.next64();
        aL[(int)(r & 15u)] ^= (uint32_t)(r >> 16);
        aL[(int)((r >> 4) & 15u)] += (uint32_t)(r >> 32) | 1u;

        #pragma unroll
        for (int i = 0; i < 16; ++i) aR[i] = aL[i];

        uint32_t rot = (rot_base + (uint32_t)it) & 31u;
        // Seed W[qf] with 1..2 bit NAF; cancel W[16..23] using W[14], W[15] where possible!
        uint32_t d_f = rotr32(rng.sparse_naf(2), rot);
        if (d_f == 0u) d_f = 1u << rot;
        aR[qf] = aL[qf] + d_f;

        // If qf <= 14, try cancelling W[16] = s1(W[14]) + W[9] + s0(W[1]) + W[0]
        if (qf == 9) {
            // Make W[14] sparse and set W[9] = -ds1(W[14]) -> GUARANTEES dW[16] = 0!
            uint32_t d14 = rotr32(rng.sparse_naf(2), rot);
            if (!d14) d14 = 1u << rot;
            aR[14] = aL[14] + d14;
            uint32_t ds1_14 = sigma1(aR[14]) - sigma1(aL[14]);
            aR[9] = aL[9] - ds1_14;
            // Sparse diffs on 10..13
            for (int k = 10; k <= 13; ++k) {
                if ((r >> (k + 4)) & 1ULL) aR[k] = aL[k] + rotr32(rng.sparse_naf(2), rot);
            }
        } else {
            // General sparse active words in [qf+1 .. 15]
            int n_act = 1 + (int)((r >> 8) & 3u);
            for (int e = 0; e < n_act; ++e) {
                int p = qf + (int)((r >> (12 + e * 4)) % (uint32_t)(16 - qf));
                aR[p] = aL[p] + rotr32(rng.sparse_naf(2), rot);
            }
            // If qf <= 7, enforce dW[qf+8] = -dW[qf] (exact 9-step local collision pair!) half the time
            if (qf <= 7 && ((r >> 30) & 1ULL)) {
                aR[qf + 8] = aL[qf + 8] - (aR[qf] - aL[qf]);
            }
        }

        uint32_t hw64 = 0u;
        uint64_t act_mask = expand64_fast_reg<0>(aL, aR, hw64);
        if (is_promising_64r(act_mask, hw64, loose_mode != 0)) {
            ++local_hits;
            replay_and_harvest(aL, aR, 0, 1u, slots);
        }
    }

    if (threadIdx.x == 0) {
        atomicAdd(eval_counter, (unsigned long long)blockDim.x * (unsigned long long)iters_per_thread);
    }
    if (local_hits) atomicAdd(hit_counter, local_hits);
}

// ============================================================================
// PHASE 2: 6-Island Blackwell VRAM Evolutionary + SA + Carry-Collapse Engine
// ============================================================================
static constexpr int N_ELITES = 65536;
static constexpr int TEAM_SIZE = 8; // 8 warp lanes per elite -> 524,288 threads (100% 188 SM saturation!)

struct EliteState {
    uint32_t wL[16];
    uint32_t wR[16];
    uint32_t R;          // target round in [16..64]
    uint32_t qf_target;  // target quiet front
    uint32_t qt_target;  // target quiet tail
    uint32_t apos;       // anchor position in [0..48] (0 = front-pinned, R-16 = tail-pinned, mid = centered)
    uint32_t pin_mode;   // 0: pin trailing qt in anchor; 1: pin leading qf in anchor; 2: global sparse (pin mid zeros)
    uint32_t origin;     // 2: denovo, 3: gf2_esc, 4: incumbent
    float    energy;     // current SA energy (lower is better)
    uint32_t best_act;
};

struct SeedRecord {
    uint32_t R, qf, qt, apos, origin, pad;
    uint32_t wL[16];
    uint32_t wR[16];
};

// Map elite index e in [0..65535] to one of the 6 Islands:
//   Island 1 (R=16..25):  8,192 elites [0     ..  8191]
//   Island 2 (R=26..35): 10,240 elites [8192  .. 18431]
//   Island 3 (R=36..38): 10,240 elites [18432 .. 28671]
//   Island 4 (R=39..40): 12,288 elites [28672 .. 40959]
//   Island 5 (R=41..48): 12,288 elites [40960 .. 53247]
//   Island 6 (R=49..64): 12,288 elites [53248 .. 65535]
__device__ __host__ __forceinline__ int elite_island(int e) {
    if (e < 8192)  return 0;
    if (e < 18432) return 1;
    if (e < 28672) return 2;
    if (e < 40960) return 3;
    if (e < 53248) return 4;
    return 5;
}

__device__ __host__ __forceinline__ int elite_target_R(int e) {
    if (e < 8192)  return 16 + (e % 10);                  // 16..25
    if (e < 18432) return 26 + ((e - 8192) % 10);         // 26..35
    if (e < 28672) return 36 + ((e - 18432) % 3);         // 36..38
    if (e < 40960) return 39 + ((e - 28672) & 1);         // 39..40
    if (e < 53248) return 41 + ((e - 40960) & 7);         // 41..48
    return 49 + ((e - 53248) & 15);                       // 49..64
}

// Compute exact 64-round expansion & multi-objective SA energy for an elite
__device__ __forceinline__ float eval_elite_64r(
    const uint32_t aL[16], const uint32_t aR[16],
    int apos, int R, int qf_t, int qt_t, int pin_mode,
    uint32_t wL[64], uint32_t wR[64], uint64_t &act_mask, int &out_act
) {
    for (int i = 0; i < 16; ++i) {
        wL[apos + i] = aL[i];
        wR[apos + i] = aR[i];
    }
    for (int t = apos - 1; t >= 0; --t) {
        wL[t] = wL[t + 16] - sigma1(wL[t + 14]) - wL[t + 9] - sigma0(wL[t + 1]);
        wR[t] = wR[t + 16] - sigma1(wR[t + 14]) - wR[t + 9] - sigma0(wR[t + 1]);
    }
    for (int t = apos + 16; t < 64; ++t) {
        wL[t] = sigma1(wL[t - 2]) + wL[t - 7] + sigma0(wL[t - 15]) + wL[t - 16];
        wR[t] = sigma1(wR[t - 2]) + wR[t - 7] + sigma0(wR[t - 15]) + wR[t - 16];
    }

    uint64_t mask = 0ULL;
    int qf_viol_bits = 0, qt_viol_bits = 0;
    int act_R = 0, naf_R = 0, xor_R = 0, rough_R = 0, tail_naf = 0;
    int front_xor = 0, front_naf = 0;
    int first_act = R, last_act = -1;
    int tail_start = (R - qt_t > 8) ? (R - qt_t - 8) : 0;
    int flo = (c_front_lo >= 0) ? min(R - 1, c_front_lo) : qf_t;
    int fhi = (c_front_hi >= 0) ? min(R - 1, c_front_hi) : min(R - 1, qf_t + 5);

    for (int t = 0; t < 64; ++t) {
        uint32_t x = wL[t] ^ wR[t];
        if (x) {
            mask |= (1ULL << t);
            if (t < R) {
                int hw = __popc(x);
                int nw = naf_weight_u32(wR[t] - wL[t]);
                int rg = rough_u32(x);
                ++act_R;
                naf_R += nw;
                xor_R += hw;
                rough_R += rg;
                if (t < first_act) first_act = t;
                if (t > last_act)  last_act = t;
                if (t < qf_t) qf_viol_bits += hw + 4 * nw;
                if (t >= R - qt_t) qt_viol_bits += hw + 4 * nw;
                if (t >= tail_start && t < R - qt_t) tail_naf += nw;
                if (t >= flo && t <= fhi) {
                    front_xor += hw;
                    front_naf += nw;
                }
            }
        }
    }

    act_mask = mask;
    out_act = act_R;
    if (act_R == 0) return 1e9f; // Reject trivial identical pair!

    int span = (last_act >= first_act) ? (last_act - first_act + 1) : 0;
    float span_pen = (span < 9) ? (2000.0f * (float)(9 - span)) : 0.0f;

    if (pin_mode == 2) {
        // Global minimum-weight differential / boomerang core on [0..R-1]
        int zrun = longest_zero_run(mask, R);
        return span_pen + 18.0f * (float)act_R + 5.0f * (float)naf_R
               + 1.6f * (float)xor_R + 0.8f * (float)rough_R - 12.0f * (float)zrun;
    }

    if (c_front_mode) {
        // Front-window density objective: enforce exact quiet-front/quiet-tail first,
        // then aggressively minimize hw(W[flo..fhi]) (e.g., W[9..14] for R=40 qf=9)
        // and front signed-NAF weight while keeping overall schedule sparse!
        float viol = 140.0f * (float)(qf_viol_bits + qt_viol_bits);
        float carry_cascade = (float)(xor_R - naf_R);
        return viol + span_pen
               + 28.0f * (float)front_xor
               + 12.0f * (float)front_naf
               + 10.0f * (float)act_R
               + 2.5f  * (float)naf_R
               + 2.0f  * (float)tail_naf
               + 1.0f  * carry_cascade
               + 0.5f  * (float)rough_R;
    }

    // Quiet-flanked collision schedule energy:
    // Drives quiet-front and quiet-tail violations smoothly to EXACT 0, then minimizes
    // active words + NAF + tail-8 NAF + carry cascade (XOR - NAF) + Koopman roughness!
    float viol = 120.0f * (float)(qf_viol_bits + qt_viol_bits);
    float carry_cascade = (float)(xor_R - naf_R);
    return viol + span_pen
           + 22.0f * (float)act_R
           + 7.0f  * (float)naf_R
           + 8.0f  * (float)tail_naf
           + 2.5f  * carry_cascade
           + 1.0f  * (float)rough_R;
}

// Initialize 65,536 elites across 6 islands (50% de-novo from Phase 1, 30% GF(2) resonance, 20% incumbents)
__global__ void init_elites_kernel(
    EliteState *elites,
    ChampionSlot *slots,
    const SeedRecord *seeds,
    int num_seeds,
    uint64_t seed_base
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= N_ELITES) return;

    FastRng rng;
    rng.seed(seed_base ^ ((uint64_t)e * 0x9e3779b97f4a7c15ULL), ((uint64_t)e + 13ULL) * 0xbf58476d1ce4e5b9ULL);

    int R = elite_target_R(e);
    if (c_r40_focus) {
        // Focus ~75% of elites on R=40 (with 25% on R=38, 39, 41 for cross-round promotion)
        int m8 = e & 7;
        if (m8 < 6)      R = 40;
        else if (m8 == 6) R = 39;
        else              R = ((e >> 3) & 1) ? 38 : 41;
    }
    int ri = R - R_MIN;
    int qf_min, qt_min, qf_std, qt_std;
    get_round_reqs(R, qf_min, qt_min, qf_std, qt_std);

    // Choose target (qf, qt, pin_mode) nicely across the island's sub-population!
    int sub = e / 16;
    int qf_t = qf_std;
    int qt_t = qt_std;
    int pin_mode = 0; // default: tail-pinned at apos = R - 16
    int apos = R - 16;

    if (R == 38) {
        qf_t = 7 + (sub % 3);        // 7, 8, 9
        qt_t = 10 + ((sub / 3) % 3); // 10, 11, 12
    } else if (R == 39) {
        qf_t = 8 + (sub % 3);        // 8, 9, 10
        qt_t = 10 + ((sub / 3) % 3); // 10, 11, 12
    } else if (R == 40) {
        if (c_r40_focus) {
            // Concentrate on r40-003 (qf=9, qt=11) plus neighboring R=40 quiet-flanked buckets
            static const int qf_tab[8] = {9, 9, 9, 9, 9, 10, 10, 11};
            static const int qt_tab[8] = {11, 11, 11, 10, 9, 11, 10, 8};
            int idx8 = sub & 7;
            qf_t = qf_tab[idx8];
            qt_t = qt_tab[idx8];
        } else {
            qf_t = 9 + (sub % 4);        // 9, 10, 11, 12
            qt_t = 8 + ((sub / 4) % 4);  // 8, 9, 10, 11
        }
    } else if (R >= 41 && R <= 48) {
        qf_t = 6 + (sub % 5);        // 6..10
        qt_t = 8 + ((sub / 5) % 4);  // 8..11
        if ((sub & 7) == 7) { pin_mode = 2; apos = (R - 16) / 2; qf_t = 0; qt_t = 0; }
    } else if (R >= 49) {
        if ((sub & 1) == 0) {
            pin_mode = 2; // 50% of Island 6 hunts global minimum-weight 49..64R differentials!
            apos = (R - 16) / 2;
            qf_t = 0; qt_t = 0;
        } else {
            qf_t = 2 + (sub % 7);
            qt_t = 8 + ((sub / 7) % 5); // 8..12
            apos = R - 16;
        }
    } else {
        qf_t = qf_min + (sub % max(1, min(4, R - qt_min - 9 - qf_min + 1)));
        qt_t = qt_min + ((sub / 4) % max(1, min(5, 13 - qt_min)));
        if (qf_t + qt_t > R - 9) qf_t = max(0, R - 9 - qt_t);
    }

    if (pin_mode == 0 && ((c_r40_focus ? ((sub & 1) == 1) : ((sub & 3) == 1))) && qf_t > 0 && qf_t <= 14) {
        pin_mode = 1; // 25% (50% in r40-focus mode) front-pinned at apos = 0!
        apos = 0;
    }

    uint32_t aL[16], aR[16];
    uint32_t origin = 2u;

    // Guarantee EVERY seed in seeds.bin gets >= 1 exact unperturbed elite + multiple carry-diversified copies!
    int bucket10 = e % 10;
    bool loaded = false;

    if (e < num_seeds && num_seeds > 0) {
        // Exact 1-to-1 unperturbed load of EVERY seed record!
        const SeedRecord &sr = seeds[e];
        for (int i = 0; i < 16; ++i) { aL[i] = sr.wL[i]; aR[i] = sr.wR[i]; }
        R = (int)sr.R;
        apos = (int)sr.apos;
        if (apos > 48) apos = 48;
        qf_t = (int)sr.qf;
        qt_t = (int)sr.qt;
        pin_mode = (apos == 0 && qf_t > 0) ? 1 : ((qf_t == 0 && qt_t == 0) ? 2 : 0);
        origin = sr.origin;
        loaded = true;
    } else if (bucket10 >= 5 && num_seeds > 0) {
        uint32_t want_orig = (bucket10 < 8) ? 3u : 4u;
        int start = (int)(rng.next32() % (uint32_t)num_seeds);
        int best_si = -1;
        for (int k = 0; k < num_seeds; ++k) {
            int si = (start + k) % num_seeds;
            if (seeds[si].origin == want_orig && (int)seeds[si].R == R) { best_si = si; break; }
        }
        if (best_si < 0 && want_orig == 4u) {
            for (int k = 0; k < num_seeds; ++k) {
                int si = (start + k) % num_seeds;
                if (seeds[si].origin == 4u) { best_si = si; break; }
            }
        }
        if (best_si >= 0) {
            const SeedRecord &sr = seeds[best_si];
            for (int i = 0; i < 16; ++i) { aL[i] = sr.wL[i]; aR[i] = sr.wR[i]; }
            apos = (int)sr.apos;
            if (apos > 48) apos = 48;
            qf_t = (int)sr.qf;
            qt_t = (int)sr.qt;
            pin_mode = (apos == 0 && qf_t > 0) ? 1 : ((qf_t == 0 && qt_t == 0) ? 2 : 0);
            origin = sr.origin;
            // Quiet-word base shift (preserves ALL dW[0..15] while re-sampling downstream modular carries!)
            if ((e & 7) != 0) {
                for (int j = 0; j < 4; ++j) {
                    int idx = (int)(rng.next32() & 15u);
                    if (aL[idx] == aR[idx]) {
                        uint32_t nv = rng.next32();
                        aL[idx] = nv; aR[idx] = nv;
                    } else {
                        uint32_t d = aR[idx] - aL[idx];
                        aL[idx] ^= (1u << (rng.next32() & 31u));
                        aR[idx] = aL[idx] + d;
                    }
                }
            }
            loaded = true;
        }
    }

    if (!loaded) {
        // Pure de-novo initialization from Phase 1 frontier slots for round R (or neighboring round!)
        int niche = (pin_mode == 2) ? 3 : (sub % 3);
        int sidx = (ri * NUM_NICHES + niche) * NUM_TRACKS + 1; // pure de-novo track!
        if (!slots[sidx].valid) sidx = (ri * NUM_NICHES + 3) * NUM_TRACKS + 1;
        if (slots[sidx].valid) {
            // Expand slot's left16/right16 to 64 words and extract anchor at apos!
            uint32_t tmpL[64], tmpR[64];
            for (int i = 0; i < 16; ++i) { tmpL[i] = slots[sidx].left16[i]; tmpR[i] = slots[sidx].right16[i]; }
            for (int t = 16; t < 64; ++t) {
                tmpL[t] = sigma1(tmpL[t - 2]) + tmpL[t - 7] + sigma0(tmpL[t - 15]) + tmpL[t - 16];
                tmpR[t] = sigma1(tmpR[t - 2]) + tmpR[t - 7] + sigma0(tmpR[t - 15]) + tmpR[t - 16];
            }
            for (int i = 0; i < 16; ++i) { aL[i] = tmpL[apos + i]; aR[i] = tmpR[apos + i]; }
            // Enforce pinned zeros for this elite's mode
            if (pin_mode == 0) {
                int m = max(1, 16 - qt_t);
                for (int i = m; i < 16; ++i) aR[i] = aL[i];
            } else if (pin_mode == 1) {
                int lf = min(15, qf_t);
                for (int i = 0; i < lf; ++i) aR[i] = aL[i];
            }
            // Diversify base W slightly
            if ((e & 3) != 0) {
                int idx = (int)(rng.next32() & 15u);
                uint32_t d = aR[idx] - aL[idx];
                aL[idx] ^= (1u << (rng.next32() & 31u));
                aR[idx] = aL[idx] + d;
            }
            origin = 2u;
            loaded = true;
        }
    }

    if (!loaded) {
        // Fresh random sparse de-novo anchor
        for (int i = 0; i < 16; ++i) { aL[i] = rng.next32(); aR[i] = aL[i]; }
        int m = (pin_mode == 0) ? max(1, 16 - qt_t) : 16;
        int lo = (pin_mode == 1) ? min(15, qf_t) : 0;
        int p = lo + (int)(rng.next32() % (uint32_t)max(1, m - lo));
        aR[p] = aL[p] + (1u << (rng.next32() & 31u));
        origin = 2u;
    }

    uint32_t wL[64], wR[64];
    uint64_t act_mask = 0ULL;
    int act_R = 64;
    float en = eval_elite_64r(aL, aR, apos, R, qf_t, qt_t, pin_mode, wL, wR, act_mask, act_R);
    // Always harvest ALL unperturbed exact seed elites (e < num_seeds) and 1-in-8 others!
    if ((e < num_seeds) || ((e & 7) == 0 && en < 2500.0f)) {
        harvest_64r_schedule(wL, wR, act_mask, origin, slots);
    }

    for (int i = 0; i < 16; ++i) { elites[e].wL[i] = aL[i]; elites[e].wR[i] = aR[i]; }
    elites[e].R = (uint32_t)R;
    elites[e].qf_target = (uint32_t)qf_t;
    elites[e].qt_target = (uint32_t)qt_t;
    elites[e].apos = (uint32_t)apos;
    elites[e].pin_mode = (uint32_t)pin_mode;
    elites[e].origin = origin;
    elites[e].energy = en;
    elites[e].best_act = (uint32_t)act_R;
}

// 8-Lane Warp-Shuffle Multi-Island Evolutionary + SA + Carry-Collapse Kernel!
// Launch: grid = (N_ELITES * TEAM_SIZE) / 256 = 2048 blocks, block = 256 threads (= 524,288 threads!)
__global__ void evolve_islands_kernel(
    EliteState *elites,
    ChampionSlot *slots,
    uint64_t seed_base,
    int steps_per_launch,
    float temperature,
    unsigned long long *eval_counter
) {
    int tid  = blockIdx.x * blockDim.x + threadIdx.x;
    int e    = tid / TEAM_SIZE;
    int lane = tid & (TEAM_SIZE - 1);
    if (e >= N_ELITES) return;

    FastRng rng;
    rng.seed(seed_base ^ ((uint64_t)tid * 0x9e3779b97f4a7c15ULL), ((uint64_t)tid + 99ULL) * 0xbf58476d1ce4e5b9ULL);

    // Load elite state into registers
    uint32_t curL[16], curR[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        curL[i] = elites[e].wL[i];
        curR[i] = elites[e].wR[i];
    }
    int R        = (int)elites[e].R;
    int qf_t     = (int)elites[e].qf_target;
    int qt_t     = (int)elites[e].qt_target;
    int apos     = (int)elites[e].apos;
    int pin_mode = (int)elites[e].pin_mode;
    uint32_t orig = elites[e].origin;
    float cur_en = elites[e].energy;
    int cur_act  = (int)elites[e].best_act;

    int act_lo = (pin_mode == 1) ? min(15, qf_t) : 0;
    int act_hi = (pin_mode == 0) ? max(1, 16 - qt_t) : 16;
    if (act_hi <= act_lo) { act_lo = 0; act_hi = 16; }

    uint32_t wL[64], wR[64];

    for (int st = 0; st < steps_per_launch; ++st) {
        uint32_t candL[16], candR[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) { candL[i] = curL[i]; candR[i] = curR[i]; }

        uint32_t r = rng.next32();
        // 8 specialized lanes per elite:
        //   Lane 0:        Quiet-Word Base-Shift Carry-Collapse (ONLY shifts dW==0 words -> preserves dW[0..15], collapses downstream carries!)
        //   Lanes 1, 2:    Active/All Base-W Carry-Collapse (preserves anchor dW = wR - wL, flips 1..4 base bits!)
        //   Lanes 3, 4, 5: Quiet-Preserving Sparse Signed-NAF / Cancellation Mutation on dW!
        //   Lane 6:        Multi-word bit-rotation / support pruning / local cancellation kick!
        //   Lane 7:        Joint Base-W + 1-bit signed-NAF refinement!
        if (lane == 0) {
            // Quiet-Word Base-Shift Carry-Collapse: pick 1..2 quiet anchor words (wL==wR) and shift BOTH identically!
            int nsh = 1 + (int)(r & 1u);
            for (int f = 0; f < nsh; ++f) {
                uint32_t rr = rng.next32();
                int idx = (int)(rr & 15u);
                if (candL[idx] == candR[idx]) {
                    uint32_t nv = ((rr >> 28) & 1u) ? rng.next32() : (candL[idx] ^ (1u << ((rr >> 4) & 31u)));
                    candL[idx] = nv;
                    candR[idx] = nv;
                } else {
                    uint32_t d = candR[idx] - candL[idx];
                    candL[idx] ^= (1u << ((rr >> 4) & 31u));
                    candR[idx] = candL[idx] + d;
                }
            }
        } else if (lane <= 2) {
            int nflips = (lane == 1) ? 1 : 3;
            for (int f = 0; f < nflips; ++f) {
                uint32_t rr = rng.next32();
                int idx = (int)(rr & 15u);
                uint32_t d = candR[idx] - candL[idx];
                if (lane == 2 && f == 0 && ((rr >> 28) & 1u)) {
                    candL[idx] = rng.next32();
                } else {
                    candL[idx] ^= (1u << ((rr >> 4) & 31u));
                }
                candR[idx] = candL[idx] + d;
            }
        } else if (lane <= 5) {
            int nmut = (lane == 3) ? 1 : 2;
            for (int m = 0; m < nmut; ++m) {
                uint32_t rr = rng.next32();
                int idx = act_lo + (int)((rr & 31u) % (uint32_t)(act_hi - act_lo));
                uint32_t bit = 1u << ((rr >> 8) & 31u);
                if ((rr >> 16) & 1u) candR[idx] += bit;
                else                 candR[idx] -= bit;
            }
            // Enforce non-zero anchor diff
            uint32_t anyd = 0u;
            #pragma unroll
            for (int i = 0; i < 16; ++i) anyd |= (candL[i] ^ candR[i]);
            if (anyd == 0u) candR[act_hi - 1] += 1u << (r & 31u);
        } else if (lane == 6) {
            uint32_t rr = rng.next32();
            if ((rr & 3u) == 0u) {
                // Global bit-rotation of ALL anchor dW by k in 1..31!
                uint32_t k = 1u + ((rr >> 4) % 31u);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    uint32_t d = candR[i] - candL[i];
                    if (d) candR[i] = candL[i] + rotr32(d, k);
                }
            } else if ((rr & 3u) == 1u) {
                // Prune one active anchor word to 0 (encourages lower active word count!)
                int idx = act_lo + (int)(((rr >> 4) & 31u) % (uint32_t)(act_hi - act_lo));
                candR[idx] = candL[idx];
                uint32_t anyd = 0u;
                #pragma unroll
                for (int i = 0; i < 16; ++i) anyd |= (candL[i] ^ candR[i]);
                if (anyd == 0u) candR[act_hi - 1] = curR[act_hi - 1];
            } else {
                // Local cancellation kick: perturb word idx and cancel -ds0 in idx-1 or idx-2
                int idx = act_lo + 1 + (int)(((rr >> 4) & 31u) % (uint32_t)max(1, act_hi - act_lo - 1));
                if (idx >= act_hi) idx = act_hi - 1;
                uint32_t delta = ((rr >> 12) & 1u) ? (1u << ((rr >> 16) & 31u)) : (0u - (1u << ((rr >> 16) & 31u)));
                uint32_t oldR = candR[idx];
                candR[idx] = oldR + delta;
                if (idx > act_lo) {
                    uint32_t ds0_chg = sigma0(candR[idx]) - sigma0(oldR);
                    candR[idx - 1] -= ds0_chg;
                }
            }
        } else {
            // Lane 7: Joint 1-bit base-W carry flip + 1-bit signed-NAF flip
            uint32_t r1 = rng.next32();
            uint32_t r2 = rng.next32();
            int i1 = (int)(r1 & 15u);
            uint32_t d1 = candR[i1] - candL[i1];
            candL[i1] ^= (1u << ((r1 >> 4) & 31u));
            candR[i1] = candL[i1] + d1;
            int i2 = act_lo + (int)((r2 & 31u) % (uint32_t)(act_hi - act_lo));
            uint32_t b2 = 1u << ((r2 >> 8) & 31u);
            candR[i2] = ((r2 >> 16) & 1u) ? (candR[i2] + b2) : (candR[i2] - b2);
            uint32_t anyd = 0u;
            #pragma unroll
            for (int i = 0; i < 16; ++i) anyd |= (candL[i] ^ candR[i]);
            if (anyd == 0u) candR[act_hi - 1] += b2;
        }

        uint64_t act_mask = 0ULL;
        int cand_act = 64;
        float cand_en = eval_elite_64r(candL, candR, apos, R, qf_t, qt_t, pin_mode, wL, wR, act_mask, cand_act);

        // Harvest into global 49-round Schedule Atlas ONLY on strict elite improvement (keeps Phase 2 blazing fast!)
        if (cand_en < cur_en) {
            harvest_64r_schedule(wL, wR, act_mask, orig, slots);
        }

        // 8-lane warp-shuffle argmin to find the winning mutation among the 8 parallel lanes!
        float best_en = cand_en;
        int best_lane = lane;
        unsigned full_mask = 0xFFFFFFFFu;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            float o_en   = __shfl_xor_sync(full_mask, best_en, off, 8);
            int   o_lane = __shfl_xor_sync(full_mask, best_lane, off, 8);
            if (o_en < best_en || (o_en == best_en && o_lane < best_lane)) {
                best_en = o_en;
                best_lane = o_lane;
            }
        }

        // Parallel-Tempering Metropolis SA acceptance made by lane 0, broadcast to all 8 lanes!
        //   e % 4 == 0: T = 0.0 (pure greedy carry-collapse & NAF descent!)
        //   e % 4 == 1: T = 0.12 * temperature (fine-grained low-T modular barrier hopping!)
        //   e % 4 == 2: T = 0.45 * temperature (medium-T support exploration!)
        //   e % 4 == 3: T = 1.00 * temperature (high-T basin escape!)
        int accept = 0;
        if (lane == 0) {
            float my_temp = 0.0f;
            int t_tier = e & 3;
            if (t_tier == 1)      my_temp = 0.12f * temperature;
            else if (t_tier == 2) my_temp = 0.45f * temperature;
            else if (t_tier == 3) my_temp = temperature;

            if (best_en <= cur_en) {
                accept = 1;
            } else if (my_temp > 1e-4f) {
                float prob = expf(-(best_en - cur_en) / my_temp);
                float u = (float)(rng.next32() >> 8) * (1.0f / 16777216.0f);
                if (u < prob) accept = 1;
            }
        }
        accept = __shfl_sync(full_mask, accept, 0, 8);

        if (accept) {
            int win_lane = __shfl_sync(full_mask, best_lane, 0, 8);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                curL[i] = __shfl_sync(full_mask, candL[i], win_lane, 8);
                curR[i] = __shfl_sync(full_mask, candR[i], win_lane, 8);
            }
            cur_en  = __shfl_sync(full_mask, cand_en, win_lane, 8);
            cur_act = __shfl_sync(full_mask, cand_act, win_lane, 8);
        }
    }

    // Lane 0 writes updated elite back to Blackwell L2/VRAM
    if (lane == 0) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            elites[e].wL[i] = curL[i];
            elites[e].wR[i] = curR[i];
        }
        elites[e].energy   = cur_en;
        elites[e].best_act = (uint32_t)cur_act;
    }

    if (threadIdx.x == 0) {
        atomicAdd(eval_counter, (unsigned long long)blockDim.x * (unsigned long long)steps_per_launch);
    }
}

// Inter-Island Migration & Cross-Round Promotion Kernel:
// Replaces stagnant/high-energy elites with shifted/promoted elites from lower islands or same-island winners!
__global__ void migrate_islands_kernel(
    EliteState *elites,
    const ChampionSlot *slots,
    uint64_t seed_base
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= N_ELITES) return;
    // Migrate 12.5% of elites per migration cycle
    if ((e & 7) != (int)(seed_base & 7ULL)) return;

    FastRng rng;
    rng.seed(seed_base ^ ((uint64_t)e * 0x517cc1b727220a95ULL), ((uint64_t)e + 7ULL) * 0x94d049bb133111ebULL);

    // Tournament select a donor from either same island or previous island (cross-round promotion!)
    int isl = elite_island(e);
    int donor = e;
    uint32_t my_orig = elites[e].origin;

    int isl_bounds[7] = {0, 8192, 18432, 28672, 40960, 53248, 65536};
    int src_isl = (isl > 0 && ((rng.next32() & 3u) == 0u)) ? (isl - 1) : isl;
    int lo = isl_bounds[src_isl], hi = isl_bounds[src_isl + 1];

    // Pick best of 4 random donors (respecting pure de-novo barrier: origin<=2 never receives origin>2!)
    float best_e = elites[e].energy;
    for (int k = 0; k < 4; ++k) {
        int cand = lo + (int)(rng.next32() % (uint32_t)(hi - lo));
        if (my_orig <= 2u && elites[cand].origin > 2u) continue;
        if (src_isl == isl && elites[cand].R == elites[e].R && elites[cand].energy < best_e) {
            best_e = elites[cand].energy;
            donor = cand;
        } else if (src_isl < isl && elites[cand].energy < 800.0f) {
            donor = cand;
            break;
        }
    }
    if (donor == e) return;

    // Copy donor (if cross-island, expand & shift to target apos!)
    uint32_t dL[16], dR[16];
    for (int i = 0; i < 16; ++i) { dL[i] = elites[donor].wL[i]; dR[i] = elites[donor].wR[i]; }
    int d_apos = (int)elites[donor].apos;
    int my_apos = (int)elites[e].apos;
    int R = (int)elites[e].R;
    int qf_t = (int)elites[e].qf_target;
    int qt_t = (int)elites[e].qt_target;
    int pin_mode = (int)elites[e].pin_mode;

    if (src_isl < isl) {
        // Cross-round promotion: expand donor's sparse core across 64 words and extract at my_apos!
        uint32_t wL[64], wR[64];
        for (int i = 0; i < 16; ++i) { wL[d_apos + i] = dL[i]; wR[d_apos + i] = dR[i]; }
        for (int t = d_apos - 1; t >= 0; --t) {
            wL[t] = wL[t + 16] - sigma1(wL[t + 14]) - wL[t + 9] - sigma0(wL[t + 1]);
            wR[t] = wR[t + 16] - sigma1(wR[t + 14]) - wR[t + 9] - sigma0(wR[t + 1]);
        }
        for (int t = d_apos + 16; t < 64; ++t) {
            wL[t] = sigma1(wL[t - 2]) + wL[t - 7] + sigma0(wL[t - 15]) + wL[t - 16];
            wR[t] = sigma1(wR[t - 2]) + wR[t - 7] + sigma0(wR[t - 15]) + wR[t - 16];
        }
        for (int i = 0; i < 16; ++i) { dL[i] = wL[my_apos + i]; dR[i] = wR[my_apos + i]; }
        if (pin_mode == 0) {
            int m = max(1, 16 - qt_t);
            for (int i = m; i < 16; ++i) dR[i] = dL[i];
        } else if (pin_mode == 1) {
            int lf = min(15, qf_t);
            for (int i = 0; i < lf; ++i) dR[i] = dL[i];
        }
    } else {
        my_apos = d_apos;
        elites[e].apos = (uint32_t)my_apos;
        elites[e].qf_target = elites[donor].qf_target;
        elites[e].qt_target = elites[donor].qt_target;
        elites[e].pin_mode  = elites[donor].pin_mode;
        qf_t = (int)elites[e].qf_target;
        qt_t = (int)elites[e].qt_target;
        pin_mode = (int)elites[e].pin_mode;
    }

    // Small base-W mutation so the migrated copy explores a new carry basin
    int idx = (int)(rng.next32() & 15u);
    uint32_t diff = dR[idx] - dL[idx];
    dL[idx] ^= (1u << (rng.next32() & 31u));
    dR[idx] = dL[idx] + diff;

    uint32_t wL[64], wR[64];
    uint64_t act_mask = 0ULL;
    int act_R = 64;
    float en = eval_elite_64r(dL, dR, my_apos, R, qf_t, qt_t, pin_mode, wL, wR, act_mask, act_R);
    if (en < elites[e].energy) {
        for (int i = 0; i < 16; ++i) { elites[e].wL[i] = dL[i]; elites[e].wR[i] = dR[i]; }
        elites[e].energy = en;
        elites[e].best_act = (uint32_t)act_R;
        if (elites[donor].origin > elites[e].origin) elites[e].origin = elites[donor].origin;
    }
}

// ============================================================================
// PHASE 3: Dedicated Base-W Carry-Collapse Polish Across ALL 458 Champions!
// ============================================================================
__global__ void polish_champions_kernel(
    ChampionSlot *slots,
    uint64_t seed_base,
    int iters_per_thread,
    unsigned long long *eval_counter
) {
    int sidx = blockIdx.x; // 1 block of 256 threads per champion slot!
    if (sidx >= TOTAL_SLOTS) return;
    if (!slots[sidx].valid) return;

    FastRng rng;
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    rng.seed(seed_base ^ (tid * 0x9e3779b97f4a7c15ULL), (tid + 12345ULL) * 0xbf58476d1ce4e5b9ULL);

    uint32_t baseL[16], baseR[16];
    for (int i = 0; i < 16; ++i) {
        baseL[i] = slots[sidx].left16[i];
        baseR[i] = slots[sidx].right16[i];
    }
    uint32_t orig = slots[sidx].origin;
    int R = (int)slots[sidx].R;
    int qf = (int)slots[sidx].qf;
    int qt = (int)slots[sidx].qt;

    // Also compute tail anchor at apos = R - 16 so half of threads polish from tail & half from front!
    uint32_t fullL[64], fullR[64];
    for (int i = 0; i < 16; ++i) { fullL[i] = baseL[i]; fullR[i] = baseR[i]; }
    for (int t = 16; t < 64; ++t) {
        fullL[t] = sigma1(fullL[t - 2]) + fullL[t - 7] + sigma0(fullL[t - 15]) + fullL[t - 16];
        fullR[t] = sigma1(fullR[t - 2]) + fullR[t - 7] + sigma0(fullR[t - 15]) + fullR[t - 16];
    }

    int use_tail = (threadIdx.x & 1);
    int apos = use_tail ? (R - 16) : 0;
    uint32_t curL[16], curR[16];
    for (int i = 0; i < 16; ++i) {
        curL[i] = fullL[apos + i];
        curR[i] = fullR[apos + i];
    }

    uint32_t wL[64], wR[64];
    uint64_t best_act_m = 0ULL;
    int best_act = 64;
    int pin_mode = use_tail ? 0 : 1;
    if (sidx < BASE_SLOTS && ((sidx / NUM_TRACKS) % NUM_NICHES) == 3) pin_mode = 2;
    float cur_en = eval_elite_64r(curL, curR, apos, R, qf, qt, pin_mode, wL, wR, best_act_m, best_act);

    for (int it = 0; it < iters_per_thread; ++it) {
        uint32_t candL[16], candR[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) { candL[i] = curL[i]; candR[i] = curR[i]; }

        // Pure Base-W Carry-Collapse mutations (85% — half quiet-word base shifts, half active carry-collapse!) + 15% 1-bit dW tweak
        uint32_t r = rng.next32();
        if ((r % 7u) != 0u) {
            int nflips = 1 + (int)((r >> 4) & 3u);
            bool quiet_only = ((r >> 10) & 1u) != 0u;
            for (int f = 0; f < nflips; ++f) {
                uint32_t rr = rng.next32();
                int idx = (int)(rr & 15u);
                if (quiet_only && candL[idx] == candR[idx]) {
                    uint32_t nv = ((rr >> 28) & 1u) ? rng.next32() : (candL[idx] ^ (1u << ((rr >> 4) & 31u)));
                    candL[idx] = nv;
                    candR[idx] = nv;
                } else {
                    uint32_t d = candR[idx] - candL[idx];
                    candL[idx] ^= (1u << ((rr >> 4) & 31u));
                    candR[idx] = candL[idx] + d;
                }
            }
        } else {
            // Mutate an already-active anchor word by +-2^b
            int idx = (int)((r >> 8) & 15u);
            if (candL[idx] != candR[idx]) {
                uint32_t b = 1u << ((r >> 12) & 31u);
                candR[idx] = ((r >> 20) & 1u) ? (candR[idx] + b) : (candR[idx] - b);
            }
        }

        uint64_t act_mask = 0ULL;
        int cand_act = 64;
        float en = eval_elite_64r(candL, candR, apos, R, qf, qt, pin_mode, wL, wR, act_mask, cand_act);
        if (en <= cur_en) {
            for (int i = 0; i < 16; ++i) { curL[i] = candL[i]; curR[i] = candR[i]; }
            cur_en = en;
            harvest_64r_schedule(wL, wR, act_mask, orig, slots);
        }
    }

    if (threadIdx.x == 0) {
        atomicAdd(eval_counter, (unsigned long long)blockDim.x * (unsigned long long)iters_per_thread);
    }
}

// ============================================================================
// Host Utilities: Independent 64-Round SHA-256 Verification & JSON Export
// ============================================================================
static bool verify_slot_host(const ChampionSlot &s) {
    if (!s.valid) return false;
    uint32_t wL[64], wR[64];
    for (int i = 0; i < 16; ++i) { wL[i] = s.left16[i]; wR[i] = s.right16[i]; }
    for (int t = 16; t < 64; ++t) {
        wL[t] = h_sigma1(wL[t - 2]) + wL[t - 7] + h_sigma0(wL[t - 15]) + wL[t - 16];
        wR[t] = h_sigma1(wR[t - 2]) + wR[t - 7] + h_sigma0(wR[t - 15]) + wR[t - 16];
    }
    int R = (int)s.R;
    uint32_t act = 0, tnaf = 0, txor = 0, trough = 0;
    int first = R, last = -1;
    for (int t = 0; t < R; ++t) {
        uint32_t x = wL[t] ^ wR[t];
        if (x) {
            ++act;
            txor += (uint32_t)__builtin_popcount(x);
            tnaf += (uint32_t)h_naf_weight(wR[t] - wL[t]);
            trough += (uint32_t)h_rough(x);
            if (t < first) first = t;
            if (t > last)  last = t;
        }
    }
    uint32_t qf = (uint32_t)first;
    uint32_t qt = (uint32_t)((last >= 0) ? (R - 1 - last) : R);
    int flo = (g_front_lo >= 0) ? std::min(R - 1, g_front_lo) : first;
    int fhi = (g_front_hi >= 0) ? std::min(R - 1, g_front_hi) : std::min(R - 1, first + 5);
    uint32_t f6xor = 0, f6naf = 0;
    for (int t = flo; t <= fhi; ++t) {
        uint32_t x = wL[t] ^ wR[t];
        if (x) {
            f6xor += (uint32_t)__builtin_popcount(x);
            f6naf += (uint32_t)h_naf_weight(wR[t] - wL[t]);
        }
    }
    return (act == s.act_words && qf == s.qf && qt == s.qt &&
            tnaf == s.tot_naf && txor == s.tot_xor && trough == s.tot_rough &&
            f6xor == s.front6_xor && f6naf == s.front6_naf);
}

static std::string slot_label(int idx) {
    static const char *nnames[4] = {"min_act_qt", "min_naf_qt", "stdiv_ft", "global_sparse"};
    static const char *tnames[2] = {"overall", "denovo"};
    char buf[128];
    if (idx < BASE_SLOTS) {
        int ri = idx / (NUM_NICHES * NUM_TRACKS);
        int rem = idx % (NUM_NICHES * NUM_TRACKS);
        int ni = rem / NUM_TRACKS;
        int ti = rem % NUM_TRACKS;
        snprintf(buf, sizeof(buf), "R%02d_%s_%s", R_MIN + ri, nnames[ni], tnames[ti]);
    } else if (idx < BUCKET_R39_OFF) {
        int k = idx - BUCKET_R38_OFF;
        snprintf(buf, sizeof(buf), "R38_bucket_qf%d_qt%d", 7 + k / 3, 10 + k % 3);
    } else if (idx < BUCKET_R40_OFF) {
        int k = idx - BUCKET_R39_OFF;
        snprintf(buf, sizeof(buf), "R39_bucket_qf%d_qt%d", 8 + k / 3, 10 + k % 3);
    } else if (idx < BUCKET_R41_48_OFF) {
        int k = idx - BUCKET_R40_OFF;
        snprintf(buf, sizeof(buf), "R40_bucket_qf%d_qt%d", 9 + k / 4, 8 + k % 4);
    } else {
        int k = idx - BUCKET_R41_48_OFF;
        snprintf(buf, sizeof(buf), "R%02d_bucket_qt%d", 41 + k / 4, 8 + k % 4);
    }
    return std::string(buf);
}

static const char *origin_name(uint32_t o) {
    switch (o) {
        case 0: return "phase1_exhaustive_blast";
        case 1: return "phase1_cancel_blast";
        case 2: return "phase2_denovo_evo";
        case 3: return "phase2_gf2_modular_escape";
        case 4: return "phase2_incumbent_carry_opt";
        default: return "unknown";
    }
}

static void print_usage(const char *prog) {
    printf("Usage: %s [options] [seeds.bin] [atlas_raw.json] [telemetry.jsonl] [budget_sec] [p1_frac] [p2_frac]\n", prog);
    printf("Options:\n");
    printf("  --front-weight-mode   Minimize front-window XOR/NAF weight (default: first 6 active words, e.g. W[9..14] for R=40 qf=9)\n");
    printf("                        Automatically enables --r40-focus unless --all-rounds is passed.\n");
    printf("  --front-lo=N          Fix front window start word index N (e.g. --front-lo=9; default: relative qf)\n");
    printf("  --front-hi=M          Fix front window end word index M inclusive (e.g. --front-hi=14; default: relative qf+5)\n");
    printf("  --r40-focus           Dedicate 75%% of Phase 2 elites to R=40 (qf=9..11, qt=8..11) + 25%% to R=38,39,41\n");
    printf("  --all-rounds          Keep full R=16..64 Phase 2 island allocation even when --front-weight-mode is enabled\n");
    printf("  -h, --help            Show this help message\n");
}

int main(int argc, char **argv) {
    std::vector<const char *> pos;
    bool explicit_all_rounds = false;
    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (strcmp(arg, "--front-weight-mode") == 0) {
            g_front_mode = 1;
        } else if (strncmp(arg, "--front-lo=", 11) == 0) {
            g_front_lo = atoi(arg + 11);
        } else if (strncmp(arg, "--front-hi=", 11) == 0) {
            g_front_hi = atoi(arg + 11);
        } else if (strcmp(arg, "--r40-focus") == 0) {
            g_r40_focus = 1;
        } else if (strcmp(arg, "--all-rounds") == 0) {
            explicit_all_rounds = true;
        } else if (arg[0] == '-' && arg[1] == '-') {
            fprintf(stderr, "Unknown option: %s\n", arg);
            print_usage(argv[0]);
            return 1;
        } else {
            pos.push_back(arg);
        }
    }
    if (g_front_mode && !explicit_all_rounds) g_r40_focus = 1;

    const char *seeds_path = (pos.size() > 0) ? pos[0] : "./seeds.bin";
    const char *out_json   = (pos.size() > 1) ? pos[1] : "./atlas_raw.json";
    const char *out_telem  = (pos.size() > 2) ? pos[2] : "./telemetry.jsonl";
    double budget_sec      = (pos.size() > 3) ? atof(pos[3]) : 280.0; // Default 4m40s (well under 6-8 min cap!)
    double p1_frac         = (pos.size() > 4) ? atof(pos[4]) : (g_front_mode ? 0.25 : 0.45);
    double p2_frac         = (pos.size() > 5) ? atof(pos[5]) : (g_front_mode ? 0.65 : 0.45);

    CUDA_CHECK(cudaMemcpyToSymbol(c_front_mode, &g_front_mode, sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_front_lo,   &g_front_lo,   sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_front_hi,   &g_front_hi,   sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_r40_focus,  &g_r40_focus,  sizeof(int)));

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    size_t mem_free = 0, mem_total = 0;
    CUDA_CHECK(cudaMemGetInfo(&mem_free, &mem_total));
    printf("[GPU-BLAST] GPU: %s | SM %d.%d | SMs=%d | VRAM Free=%.1f / %.1f MiB | Budget=%.1fs | front_mode=%d (lo=%d,hi=%d,r40_focus=%d)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           mem_free / (1024.0 * 1024.0), mem_total / (1024.0 * 1024.0), budget_sec,
           g_front_mode, g_front_lo, g_front_hi, g_r40_focus);
    fflush(stdout);

    // Load seeds.bin
    std::vector<SeedRecord> h_seeds;
    if (FILE *fp = fopen(seeds_path, "rb")) {
        uint32_t cnt = 0;
        if (fread(&cnt, sizeof(uint32_t), 1, fp) == 1 && cnt > 0 && cnt < 1000000) {
            h_seeds.resize(cnt);
            size_t got = fread(h_seeds.data(), sizeof(SeedRecord), cnt, fp);
            h_seeds.resize(got);
        }
        fclose(fp);
    }
    printf("[GPU-BLAST] Loaded %zu seed records from %s\n", h_seeds.size(), seeds_path);
    fflush(stdout);

    // Allocate lean GPU buffers (< 25 MiB total)
    ChampionSlot *d_slots = nullptr;
    EliteState   *d_elites = nullptr;
    SeedRecord   *d_seeds = nullptr;
    unsigned long long *d_evals = nullptr, *d_hits = nullptr;

    CUDA_CHECK(cudaMalloc(&d_slots, sizeof(ChampionSlot) * TOTAL_SLOTS));
    CUDA_CHECK(cudaMalloc(&d_elites, sizeof(EliteState) * N_ELITES));
    CUDA_CHECK(cudaMalloc(&d_evals, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_hits, sizeof(unsigned long long)));
    if (!h_seeds.empty()) {
        CUDA_CHECK(cudaMalloc(&d_seeds, sizeof(SeedRecord) * h_seeds.size()));
        CUDA_CHECK(cudaMemcpy(d_seeds, h_seeds.data(), sizeof(SeedRecord) * h_seeds.size(), cudaMemcpyHostToDevice));
    }

    std::vector<ChampionSlot> h_slots(TOTAL_SLOTS);
    for (int i = 0; i < TOTAL_SLOTS; ++i) {
        memset(&h_slots[i], 0, sizeof(ChampionSlot));
        h_slots[i].best_key = ~0ULL;
    }
    CUDA_CHECK(cudaMemcpy(d_slots, h_slots.data(), sizeof(ChampionSlot) * TOTAL_SLOTS, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_evals, 0, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(d_hits, 0, sizeof(unsigned long long)));

    size_t mem_free_after = 0;
    CUDA_CHECK(cudaMemGetInfo(&mem_free_after, &mem_total));
    double our_vram_mib = (mem_free > mem_free_after) ? (mem_free - mem_free_after) / (1024.0 * 1024.0) : 0.0;
    printf("[GPU-BLAST] Allocated GPU context + buffers: %.1f MiB (free remaining: %.1f MiB)\n",
           our_vram_mib, mem_free_after / (1024.0 * 1024.0));
    fflush(stdout);

    FILE *ft = fopen(out_telem, "w");
    auto t_start = std::chrono::steady_clock::now();
    auto elapsed = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    };

    auto log_telemetry = [&](const char *phase_name, int round_idx) {
        unsigned long long ev = 0, ht = 0;
        CUDA_CHECK(cudaMemcpy(&ev, d_evals, sizeof(ev), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&ht, d_hits, sizeof(ht), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_slots.data(), d_slots, sizeof(ChampionSlot) * TOTAL_SLOTS, cudaMemcpyDeviceToHost));
        double dt = elapsed();
        double bps = (dt > 1e-6) ? ((double)ev / 1e9) / dt : 0.0;

        // Snapshot milestone rounds: 20, 24, 28, 31, 32, 37, 38, 39, 40, 44, 48, 56, 64
        const int ms[13] = {20, 24, 28, 31, 32, 37, 38, 39, 40, 44, 48, 56, 64};
        int filled_49 = 0;
        for (int R = R_MIN; R <= R_MAX; ++R) {
            int i0 = ((R - R_MIN) * NUM_NICHES + 0) * NUM_TRACKS;
            int i3 = ((R - R_MIN) * NUM_NICHES + 3) * NUM_TRACKS;
            if (h_slots[i0].valid || h_slots[i3].valid) ++filled_49;
        }
        printf("[%6.1fs | %-12s #%3d] evals=%7.2fB (%5.2f B/s) hits=%llu filled=%d/49 |",
               dt, phase_name, round_idx, ev / 1e9, bps, ht, filled_49);
        if (ft) {
            fprintf(ft, "{\"t\":%.2f,\"phase\":\"%s\",\"iter\":%d,\"evals\":%llu,\"b_per_s\":%.3f,\"filled_49\":%d,\"milestones\":{",
                    dt, phase_name, round_idx, ev, bps, filled_49);
        }
        for (int k = 0; k < 13; ++k) {
            int R = ms[k];
            int i0 = ((R - R_MIN) * NUM_NICHES + 0) * NUM_TRACKS;
            int i1 = ((R - R_MIN) * NUM_NICHES + 1) * NUM_TRACKS;
            int i3 = ((R - R_MIN) * NUM_NICHES + 3) * NUM_TRACKS;
            const ChampionSlot &s = h_slots[i1].valid ? h_slots[i1] : (h_slots[i0].valid ? h_slots[i0] : h_slots[i3]);
            if (k == 0 || k == 4 || k == 7 || k == 8 || k == 10 || k == 12) {
                if (s.valid) {
                    if (g_front_mode) printf(" R%d:%da/f%u/%dn", R, s.act_words, s.front6_xor, s.tot_naf);
                    else              printf(" R%d:%da/%dn", R, s.act_words, s.tot_naf);
                } else {
                    printf(" R%d:--", R);
                }
            }
            if (ft) {
                fprintf(ft, "%s\"R%d\":{\"valid\":%u,\"act\":%u,\"naf\":%u,\"xor\":%u,\"f6x\":%u,\"qf\":%u,\"qt\":%u,\"g_naf\":%u,\"g_act\":%u}",
                        (k ? "," : ""), R, s.valid, s.act_words, s.tot_naf, s.tot_xor, s.front6_xor, s.qf, s.qt,
                        h_slots[i3].valid ? h_slots[i3].tot_naf : 0u,
                        h_slots[i3].valid ? h_slots[i3].act_words : 0u);
            }
        }
        if (g_front_mode) {
            const ChampionSlot &b911 = h_slots[BUCKET_R40_OFF + 3]; // R40 qf=9, qt=11
            const ChampionSlot &b910 = h_slots[BUCKET_R40_OFF + 2]; // R40 qf=9, qt=10
            if (b911.valid) printf(" | R40(9,11):f6x=%u/a%u/x%u", b911.front6_xor, b911.act_words, b911.tot_xor);
            if (b910.valid) printf(" R40(9,10):f6x=%u/a%u/x%u", b910.front6_xor, b910.act_words, b910.tot_xor);
        }
        printf("\n");
        fflush(stdout);
        if (ft) { fprintf(ft, "}}\n"); fflush(ft); }
    };

    // ========================================================================
    // PHASE 1: Massive Bare-Metal Outward Bidirectional Blast (~45% of budget)
    // ========================================================================
    double p1_end = budget_sec * p1_frac;
    int p1_blocks = prop.multiProcessorCount * 32;
    int p1_tpb    = 256;
    int p1_iters  = (prop.multiProcessorCount >= 64) ? 1024 : 64;
    int w0_iters  = (prop.multiProcessorCount >= 64) ? 16 : 2;
    int p2_steps  = (prop.multiProcessorCount >= 64) ? 48 : 8;

    printf("[GPU-BLAST] === PHASE 1: OUTWARD BIDIRECTIONAL BLAST (grid=%d x %d, %d iters/thr, target %.1fs) ===\n",
           p1_blocks, p1_tpb, p1_iters, p1_end);
    fflush(stdout);

    int wave = 0;
    while (elapsed() < p1_end) {
        uint64_t sb = 0x2026120600000000ULL + (uint64_t)wave * 0x1000003ULL;
        int loose = (wave == 0) ? 1 : 0; // Wave 0 fills all 49 rounds immediately; Waves 1+ run at full speed!
        int iters = (wave == 0) ? w0_iters : p1_iters;
        int kind = wave % 6;
        if (kind == 0)      blast_exhaustive_outward_kernel<24><<<p1_blocks, p1_tpb>>>(sb, iters, loose, d_slots, d_evals, d_hits);
        else if (kind == 1) blast_cancel_chain_kernel<24><<<p1_blocks, p1_tpb>>>(sb, iters, loose, d_slots, d_evals, d_hits);
        else if (kind == 2) blast_exhaustive_outward_kernel<32><<<p1_blocks, p1_tpb>>>(sb, iters, loose, d_slots, d_evals, d_hits);
        else if (kind == 3) blast_cancel_chain_kernel<32><<<p1_blocks, p1_tpb>>>(sb, iters, loose, d_slots, d_evals, d_hits);
        else if (kind == 4) blast_exhaustive_outward_kernel<16><<<p1_blocks, p1_tpb>>>(sb, iters, loose, d_slots, d_evals, d_hits);
        else                blast_front_cancel_kernel<<<p1_blocks, p1_tpb>>>(sb, iters, loose, d_slots, d_evals, d_hits);
        CUDA_CHECK(cudaDeviceSynchronize());
        ++wave;
        if (wave % 6 == 0 || wave == 1 || wave == 2) log_telemetry("phase1_blast", wave);
    }
    unsigned long long p1_evals = 0;
    CUDA_CHECK(cudaMemcpy(&p1_evals, d_evals, sizeof(p1_evals), cudaMemcpyDeviceToHost));
    double p1_sec = elapsed();
    log_telemetry("phase1_done", wave);
    printf("[GPU-BLAST] Phase 1 Complete: %.2f Billion 64R schedules in %.2fs (%.2f B 64R-sched/s!)\n",
           p1_evals / 1e9, p1_sec, (p1_evals / 1e9) / max(p1_sec, 1e-6));
    fflush(stdout);

    // ========================================================================
    // PHASE 2: 6-Island Blackwell VRAM Multi-Objective Evo + SA + Carry-Opt (~45% of budget)
    // ========================================================================
    double p2_start = elapsed();
    double p2_end   = budget_sec * (p1_frac + p2_frac);
    printf("[GPU-BLAST] === PHASE 2: 6-ISLAND EVO/SA/CARRY-OPT (65,536 elites, 524,288 threads, target %.1fs) ===\n",
           p2_end - p2_start);
    fflush(stdout);

    init_elites_kernel<<<N_ELITES / 256, 256>>>(d_elites, d_slots, d_seeds, (int)h_seeds.size(), 0x77771206ULL);
    CUDA_CHECK(cudaDeviceSynchronize());

    int evo_blocks = (N_ELITES * TEAM_SIZE) / 256; // 2048 blocks x 256 threads = 524,288 threads!
    int gen = 0;
    while (elapsed() < p2_end) {
        double frac = (elapsed() - p2_start) / max(1.0, p2_end - p2_start);
        // Periodic re-heating cosine annealing schedule!
        float cycle = (float)fmod(frac * 4.0, 1.0);
        float temp = 45.0f * expf(-4.5f * cycle) + 0.5f;

        uint64_t sb = 0x55AA000000000000ULL + (uint64_t)gen * 0x9e3779b9ULL;
        evolve_islands_kernel<<<evo_blocks, 256>>>(d_elites, d_slots, sb, p2_steps, temp, d_evals);
        CUDA_CHECK(cudaDeviceSynchronize());

        ++gen;
        if (gen % 4 == 0) {
            migrate_islands_kernel<<<N_ELITES / 256, 256>>>(d_elites, d_slots, sb ^ 0xCAFEBABEULL);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        if (gen % 80 == 0 || gen == 1) log_telemetry("phase2_evo", gen);
    }
    log_telemetry("phase2_done", gen);

    // ========================================================================
    // PHASE 3: Dedicated Base-W Carry-Collapse Polish Across ALL 458 Champions (~10% of budget)
    // ========================================================================
    double p3_end = budget_sec;
    printf("[GPU-BLAST] === PHASE 3: BASE-W CARRY-COLLAPSE POLISH (%d champion blocks x 256 thr) ===\n", TOTAL_SLOTS);
    fflush(stdout);
    int pol = 0;
    while (elapsed() < p3_end) {
        uint64_t sb = 0xBEEF000000000000ULL + (uint64_t)pol * 0x1234567ULL;
        polish_champions_kernel<<<TOTAL_SLOTS, 256>>>(d_slots, sb, 512, d_evals);
        CUDA_CHECK(cudaDeviceSynchronize());
        ++pol;
        if (pol % 3 == 0 || pol == 1) log_telemetry("phase3_polish", pol);
    }

    double total_sec = elapsed();
    unsigned long long total_evals = 0, total_hits = 0;
    CUDA_CHECK(cudaMemcpy(&total_evals, d_evals, sizeof(total_evals), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&total_hits, d_hits, sizeof(total_hits), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_slots.data(), d_slots, sizeof(ChampionSlot) * TOTAL_SLOTS, cudaMemcpyDeviceToHost));
    log_telemetry("final", pol);
    if (ft) fclose(ft);

    // ========================================================================
    // Host-Side 100% Bit-Exact SHA-256 Recurrence Verification & JSON Export
    // ========================================================================
    int n_valid = 0, n_verified = 0, n_invalid = 0;
    for (int i = 0; i < TOTAL_SLOTS; ++i) {
        if (!h_slots[i].valid) continue;
        ++n_valid;
        if (verify_slot_host(h_slots[i])) ++n_verified;
        else {
            ++n_invalid;
            fprintf(stderr, "ERROR: Host verification failed on slot %d (%s)!\n", i, slot_label(i).c_str());
        }
    }
    printf("[GPU-BLAST] HOST VERIFY: valid=%d verified=%d invalid=%d | TOTAL=%.2fB 64R-evals in %.2fs (overall %.2f B/s, phase1 %.2f B/s)\n",
           n_valid, n_verified, n_invalid, total_evals / 1e9, total_sec,
           (total_evals / 1e9) / max(total_sec, 1e-6),
           (p1_evals / 1e9) / max(p1_sec, 1e-6));

    FILE *fj = fopen(out_json, "w");
    if (!fj) { fprintf(stderr, "Failed to open %s\n", out_json); return 1; }
    fprintf(fj, "{\n");
    fprintf(fj, "  \"gpu_name\": \"%s\",\n", prop.name);
    fprintf(fj, "  \"compute_capability\": \"%d.%d\",\n", prop.major, prop.minor);
    fprintf(fj, "  \"sm_count\": %d,\n", prop.multiProcessorCount);
    fprintf(fj, "  \"our_vram_mib\": %.2f,\n", our_vram_mib);
    fprintf(fj, "  \"total_wall_seconds\": %.3f,\n", total_sec);
    fprintf(fj, "  \"phase1_wall_seconds\": %.3f,\n", p1_sec);
    fprintf(fj, "  \"phase1_evals_64r\": %llu,\n", p1_evals);
    fprintf(fj, "  \"phase1_billions_per_sec\": %.4f,\n", (p1_evals / 1e9) / max(p1_sec, 1e-6));
    fprintf(fj, "  \"total_evals_64r\": %llu,\n", total_evals);
    fprintf(fj, "  \"total_billions_per_sec\": %.4f,\n", (total_evals / 1e9) / max(total_sec, 1e-6));
    fprintf(fj, "  \"phase1_promising_hits\": %llu,\n", total_hits);
    fprintf(fj, "  \"phase2_generations\": %d,\n", gen);
    fprintf(fj, "  \"phase3_polish_waves\": %d,\n", pol);
    fprintf(fj, "  \"front_weight_mode\": %d,\n", g_front_mode);
    fprintf(fj, "  \"front_lo\": %d,\n", g_front_lo);
    fprintf(fj, "  \"front_hi\": %d,\n", g_front_hi);
    fprintf(fj, "  \"r40_focus\": %d,\n", g_r40_focus);
    fprintf(fj, "  \"valid_slots\": %d,\n", n_valid);
    fprintf(fj, "  \"host_verified_slots\": %d,\n", n_verified);
    fprintf(fj, "  \"host_invalid_slots\": %d,\n", n_invalid);
    fprintf(fj, "  \"slots\": [\n");

    bool first_item = true;
    for (int i = 0; i < TOTAL_SLOTS; ++i) {
        const ChampionSlot &s = h_slots[i];
        if (!s.valid) continue;
        if (!first_item) fprintf(fj, ",\n");
        first_item = false;
        std::string lbl = slot_label(i);
        fprintf(fj, "    {\"slot_id\":%d,\"label\":\"%s\",\"R\":%u,\"qf\":%u,\"qt\":%u,\"act_words\":%u,"
                    "\"tot_naf\":%u,\"tot_xor\":%u,\"tot_rough\":%u,\"tail8_naf\":%u,"
                    "\"front6_xor\":%u,\"front6_naf\":%u,\"max_zrun\":%u,"
                    "\"origin_id\":%u,\"origin\":\"%s\",\"best_key\":%llu,\"left16\":[",
                i, lbl.c_str(), s.R, s.qf, s.qt, s.act_words,
                s.tot_naf, s.tot_xor, s.tot_rough, s.tail8_naf,
                s.front6_xor, s.front6_naf, s.max_zrun,
                s.origin, origin_name(s.origin), (unsigned long long)s.best_key);
        for (int j = 0; j < 16; ++j) fprintf(fj, "%s\"%08x\"", j ? "," : "", s.left16[j]);
        fprintf(fj, "],\"right16\":[");
        for (int j = 0; j < 16; ++j) fprintf(fj, "%s\"%08x\"", j ? "," : "", s.right16[j]);
        fprintf(fj, "]}");
    }
    fprintf(fj, "\n  ]\n}\n");
    fclose(fj);

    cudaFree(d_slots);
    cudaFree(d_elites);
    if (d_seeds) cudaFree(d_seeds);
    cudaFree(d_evals);
    cudaFree(d_hits);
    return (n_invalid == 0) ? 0 : 2;
}
