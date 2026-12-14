// Self-contained CUDA GPU engine for R40 SHA-224 Free-Start Collision Factory
// and R40 Standard-IV S16/S18 Local-Collision Reset Explorer.
//
// Artifacts exploited:
//   1. 40-step SHA-224 free-start collision pair:
//        Active words: W0, W9..W13, W17, W18, W25, W27; dCV = (0^7, +2^28), dW0 = -2^28;
//        Equal states: S0..S8 and S27..S40 (SHA-224 drops CV[7] / H[7]).
//      Neutral degrees of freedom (shifted +1 from R39 W8/W9 -> W9/W10):
//        - W9 in F9 (25 free bits, 8 mask patterns) and W10 in F10 (23 free bits, 8 mask patterns),
//          keeping W11..W24 and S9..S24 locked, with triangular backward solve W8..W0 and
//          backward compression inversion (E6, E5 -> S8..S0 -> CV_L, CV_R = CV_L + (0^7,+2^28)).
//        - In default w25inv mode, valid W25 values passing Gate 1 (dW27), Gate 2 (dW29=0), and
//          Gate 3 (E25 & 0x70000000 == 0x70000000) are inverted via W9 = W25 - c25 - s0(W10),
//          yielding ~6.25% (1 in 16) verified 40-round SHA-224 free-start collisions per trial
//          while tracking the closest CV_L match to real SHA-224 Standard IV.
//   2. R40 Standard-IV S16/S18 local-collision reset witness:
//        Standard-IV pair with W0..W6, W16, W17 common, dW15 = -dW7, equal states S0..S7 and S16..S18.
//      Exact neutral degrees of freedom in W0..W15 preserving S16..S18 == 0 from Standard IV:
//        - E10 neutral bit (bit 14, compensated by W11..W13 -> 2 branches)
//        - E12 (W12) exact 14-bit neutral mask (compensated by W13)
//        - E13 (W13) exact 15-bit neutral mask (~dE11)
//        - W14 full 32-bit neutral word (all mode) or F18 quiet-prefix s1_inv preimages (lc2 mode)
//        - W15 exact F15 solutions preserving s1(W15+dW15)-s1(W15) (1,584 solutions across 2^32)
//      Searches billions of post-S18 trajectories for minimum 40-round output Hamming distance,
//      minimum feed-forward digest Hamming distance, and sparse post-S18 LC2 candidates.
//
// Compile cleanly (zero warnings) for sm_61, sm_80, sm_89, sm_120:
//   nvcc -O3 -std=c++17 -arch=sm_61  gpu/research/a100_r40_lc_gpu.cu -o a100_r40_lc_gpu
//   nvcc -O3 -std=c++17 -arch=sm_80  gpu/research/a100_r40_lc_gpu.cu -o a100_r40_lc_gpu
//   nvcc -O3 -std=c++17 -arch=sm_89  gpu/research/a100_r40_lc_gpu.cu -o a100_r40_lc_gpu
//   nvcc -O3 -std=c++17 -arch=sm_120 gpu/research/a100_r40_lc_gpu.cu -o a100_r40_lc_gpu
//
// Usage:
//   ./a100_r40_lc_gpu                     (runs --selftest + quick --sfs + quick --reset smoke)
//   ./a100_r40_lc_gpu --selftest          (bit-exact CPU-vs-GPU + SHA-256/224 + artifact replay)
//   ./a100_r40_lc_gpu --sfs   [options]   (40-step SHA-224 Free-Start Collision Factory)
//   ./a100_r40_lc_gpu --reset [options]   (R40 Standard-IV S16/S18 Reset Explorer)
//   ./a100_r40_lc_gpu --help              (full CLI option list)

#include <cuda_runtime.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint32_t u32;
typedef uint64_t u64;

#define NR_R40      40
#define MAX_W25     131072u
#define MAX_F15     4096u
#define MAX_PAT_SZ  64u
#define SFS_METRICS 2
#define RST_METRICS 4

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,      \
                    cudaGetErrorString(err__));                                \
            exit(2);                                                           \
        }                                                                      \
    } while (0)

#define ROR32(x, n) (((x) >> (n)) | ((x) << (32 - (n))))
#define ROTL32(x, n) (((x) << (n)) | ((x) >> (32 - (n))))

__host__ __device__ static __forceinline__ u32 big0(u32 x) {
    return ROR32(x, 2) ^ ROR32(x, 13) ^ ROR32(x, 22);
}
__host__ __device__ static __forceinline__ u32 big1(u32 x) {
    return ROR32(x, 6) ^ ROR32(x, 11) ^ ROR32(x, 25);
}
__host__ __device__ static __forceinline__ u32 small0(u32 x) {
    return ROR32(x, 7) ^ ROR32(x, 18) ^ (x >> 3);
}
__host__ __device__ static __forceinline__ u32 small1(u32 x) {
    return ROR32(x, 17) ^ ROR32(x, 19) ^ (x >> 10);
}
__host__ __device__ static __forceinline__ u32 choose(u32 x, u32 y, u32 z) {
    return (x & y) ^ (~x & z);
}
__host__ __device__ static __forceinline__ u32 majority(u32 x, u32 y, u32 z) {
    return (x & y) ^ (x & z) ^ (y & z);
}
__host__ __device__ static __forceinline__ u32 popcnt32(u32 x) {
#ifdef __CUDA_ARCH__
    return (u32)__popc(x);
#else
    return (u32)__builtin_popcount(x);
#endif
}
__device__ static __forceinline__ u32 read_ro_u32(const u32 *p) {
#ifdef __CUDA_ARCH__
    return __ldg(p);
#else
    return *p;
#endif
}

static const u32 H_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

__constant__ u32 D_K[40] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
};

static const u32 H_SHA256_IV[8] = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
};

static const u32 H_SHA224_IV[8] = {
    0xc1059ed8u, 0x367cd507u, 0x3070dd17u, 0xf70e5939u,
    0xffc00b31u, 0x68581511u, 0x64f98fa7u, 0xbefa4fa4u,
};

__constant__ u32 D_SHA256_IV[8] = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
};

__constant__ u32 D_SHA224_IV[8] = {
    0xc1059ed8u, 0x367cd507u, 0x3070dd17u, 0xf70e5939u,
    0xffc00b31u, 0x68581511u, 0x64f98fa7u, 0xbefa4fa4u,
};

/* ---- Deterministic Host + Device PRNG (splitmix64 + xoshiro128++) ---- */

__host__ __device__ static __forceinline__ u64 splitmix64(u64 x) {
    x += UINT64_C(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

typedef struct {
    u32 s[4];
} Rng128;

__host__ __device__ static __forceinline__ void rng128_seed(Rng128 *r, u64 seed, u64 tid) {
    u64 z0 = splitmix64(seed ^ (tid * UINT64_C(0x9e3779b97f4a7c15)));
    u64 z1 = splitmix64(z0);
    r->s[0] = (u32)(z0);
    r->s[1] = (u32)(z0 >> 32);
    r->s[2] = (u32)(z1);
    r->s[3] = (u32)(z1 >> 32);
    if ((r->s[0] | r->s[1] | r->s[2] | r->s[3]) == 0u) {
        r->s[0] = 0x6d2b79f5u;
    }
}

__host__ __device__ static __forceinline__ u32 rng128_next(Rng128 *r) {
    const u32 result = ROTL32(r->s[0] + r->s[3], 7) + r->s[0];
    const u32 t = r->s[1] << 9;
    r->s[2] ^= r->s[0];
    r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2];
    r->s[0] ^= r->s[3];
    r->s[2] ^= t;
    r->s[3] = ROTL32(r->s[3], 11);
    return result;
}

__host__ __device__ static __forceinline__ u32 fast_range32(u32 rand_val, u32 n) {
    return (u32)(((u64)rand_val * (u64)n) >> 32);
}

/* ---- Warp Reductions (sm_61+ compatible) ---- */

__device__ static __forceinline__ u64 warp_reduce_sum_u64(u64 val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ static __forceinline__ u64 warp_reduce_xor_u64(u64 val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val ^= __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

/* ---- SHA-256 Step, Inverse Step, and Host Trace/Verify ---- */

__host__ __device__ static __forceinline__ void sha256_step(
        u32 st[8], u32 w_r, u32 k_r) {
    u32 t1 = st[7] + big1(st[4]) + choose(st[4], st[5], st[6]) + k_r + w_r;
    u32 t2 = big0(st[0]) + majority(st[0], st[1], st[2]);
    st[7] = st[6];
    st[6] = st[5];
    st[5] = st[4];
    st[4] = st[3] + t1;
    st[3] = st[2];
    st[2] = st[1];
    st[1] = st[0];
    st[0] = t1 + t2;
}

__host__ __device__ static __forceinline__ void sha256_inv_step(
        u32 st[8], u32 w_r, u32 k_r) {
    u32 pa = st[1], pb = st[2], pc = st[3];
    u32 pe = st[5], pf = st[6], pg = st[7];
    u32 t2 = big0(pa) + majority(pa, pb, pc);
    u32 t1 = st[0] - t2;
    u32 pd = st[4] - t1;
    u32 ph = t1 - big1(pe) - choose(pe, pf, pg) - k_r - w_r;
    st[0] = pa; st[1] = pb; st[2] = pc; st[3] = pd;
    st[4] = pe; st[5] = pf; st[6] = pg; st[7] = ph;
}

typedef struct {
    u32 w[NR_R40];
    u32 A[NR_R40];
    u32 E[NR_R40];
    u32 st_end[8];
} Trail40;

static void host_trace_40(Trail40 *tr, const u32 cv[8], const u32 msg16[16]) {
    for (int i = 0; i < 16; ++i) tr->w[i] = msg16[i];
    for (int r = 16; r < NR_R40; ++r) {
        tr->w[r] = small1(tr->w[r - 2]) + tr->w[r - 7] + small0(tr->w[r - 15]) + tr->w[r - 16];
    }
    u32 st[8];
    for (int i = 0; i < 8; ++i) st[i] = cv[i];
    for (int r = 0; r < NR_R40; ++r) {
        sha256_step(st, tr->w[r], H_K[r]);
        tr->A[r] = st[0];
        tr->E[r] = st[4];
    }
    for (int i = 0; i < 8; ++i) tr->st_end[i] = st[i];
}

static void host_sha256_compress(const u32 cv[8], const u32 msg16[16], int R, u32 digest[8]) {
    u32 w[64];
    for (int i = 0; i < 16; ++i) w[i] = msg16[i];
    for (int r = 16; r < R; ++r) {
        w[r] = small1(w[r - 2]) + w[r - 7] + small0(w[r - 15]) + w[r - 16];
    }
    u32 st[8];
    for (int i = 0; i < 8; ++i) st[i] = cv[i];
    for (int r = 0; r < R; ++r) {
        sha256_step(st, w[r], H_K[r]);
    }
    for (int i = 0; i < 8; ++i) digest[i] = cv[i] + st[i];
}

static int host_verify_sha224_fs40(const u32 cvL[8], const u32 cvR[8],
                                   const u32 mL[16], const u32 mR[16]) {
    for (int i = 0; i < 7; ++i) {
        if (cvL[i] != cvR[i]) return 0;
    }
    if ((cvR[7] - cvL[7]) != 0x10000000u) return 0;

    Trail40 tL, tR;
    host_trace_40(&tL, cvL, mL);
    host_trace_40(&tR, cvR, mR);

    for (int r = 0; r <= 8; ++r) {
        if (tL.A[r] != tR.A[r] || tL.E[r] != tR.E[r]) return 0;
    }
    for (int r = 27; r < NR_R40; ++r) {
        if (tL.A[r] != tR.A[r] || tL.E[r] != tR.E[r]) return 0;
    }
    for (int i = 0; i < 8; ++i) {
        if (tL.st_end[i] != tR.st_end[i]) return 0;
    }
    for (int i = 0; i < 7; ++i) {
        if ((cvL[i] + tL.st_end[i]) != (cvR[i] + tR.st_end[i])) return 0;
    }
    return 1;
}

/* ============================================================================
 * PART 1: 40-Step SHA-224 Free-Start Collision Factory
 * ============================================================================ */

static const u32 SHA224_BASE_CV_L[8] = {
    0x791c9c6bu, 0xbaa7f900u, 0xf7c53298u, 0x9073cbbdu,
    0xc90690c5u, 0x5591553cu, 0x43a5d984u, 0xaf92402du,
};
static const u32 SHA224_BASE_CV_R[8] = {
    0x791c9c6bu, 0xbaa7f900u, 0xf7c53298u, 0x9073cbbdu,
    0xc90690c5u, 0x5591553cu, 0x43a5d984u, 0xbf92402du,
};
static const u32 SHA224_BASE_M_L[16] = {
    0xf41d61b4u, 0xce033ba2u, 0xdd1bc208u, 0xa268189bu,
    0xee6bda2cu, 0x5ddbe94du, 0x9675bbd3u, 0x32c1ba8au,
    0x7eba797du, 0x88b06a8fu, 0x3bc3015cu, 0xd36f38ccu,
    0xcfcb88e0u, 0x3c70f7f3u, 0xfaa0c1feu, 0x35c62535u,
};
static const u32 SHA224_BASE_M_R[16] = {
    0xe41d61b4u, 0xce033ba2u, 0xdd1bc208u, 0xa268189bu,
    0xee6bda2cu, 0x5ddbe94du, 0x9675bbd3u, 0x32c1ba8au,
    0x7eba797du, 0x98b06a8fu, 0x39e3055cu, 0xc36f38ccu,
    0xce4b002du, 0x3c74f1f3u, 0xfaa0c1feu, 0x35c62535u,
};

enum {
    SFS_MODE_W25INV   = 0,
    SFS_MODE_F9F10    = 1,
    SFS_MODE_FREEBITS = 2
};

enum {
    SFS_CNT_G1        = 0,
    SFS_CNT_G2        = 1,
    SFS_CNT_G3        = 2,
    SFS_CNT_HITS40    = 3,
    SFS_CNT_XOR_CKSUM = 4,
    SFS_CNT_NUM       = 5
};

typedef struct {
    int mode;
    u32 mask9, mask10;
    u32 n9, n10;
    u32 pat9[MAX_PAT_SZ];
    u32 pat10[MAX_PAT_SZ];
    u32 w9_L0, w10_L0, w25_L0;
    u32 dW9, dW10;
    u32 dW25, dW27;
    u32 tgt_s0_9, tgt_s0_10;
    u32 tgt_s1_25, tgt_s1_27;
    u32 c25_base, w27_base;
    u32 e25_base, e25_mask;
    u32 n_w25;
    /* Constants for backward W8..W0 and CV_L reconstruction */
    u32 wL0_11_24[14]; /* wL0[11..24] */
    u32 wR0_11_24[14]; /* wR0[11..24] */
    u32 aL0_5_8[4];    /* A5, A6, A7, A8 */
    u32 eL0_5_8[4];    /* E5, E6, E7, E8 */
} SfsR40Params;

typedef struct {
    u32 w9;
    u32 w10;
    u32 w25;
    u32 hd256;
    u32 hd224;
    u64 tid;
    u64 iter;
} SfsR40Witness;

typedef struct {
    u32 score;
    u32 pad;
    u64 tid;
    u64 iter;
    u32 w9;
    u32 w10;
    u32 w25;
    u32 hd256;
    u32 hd224;
    u32 cvL[8];
} SfsBestResult;

static size_t enumerate_s0_patterns(u32 w0, u32 dW, u32 *out_mask, u32 *pats, size_t max_pats) {
    u32 tgt = small0(w0 + dW) - small0(w0);
    u32 free_mask = 0u;
    for (int b = 0; b < 32; ++b) {
        u32 m = UINT32_C(1) << b;
        u32 wn = w0 ^ m;
        if ((small0(wn + dW) - small0(wn)) == tgt) {
            free_mask |= m;
        }
    }
    u32 mask = ~free_mask;
    *out_mask = mask;
    int pos[32];
    int nbits = 0;
    for (int b = 0; b < 32; ++b) {
        if ((mask >> b) & 1u) pos[nbits++] = b;
    }
    size_t cnt = 0;
    u64 total = UINT64_C(1) << nbits;
    for (u64 idx = 0; idx < total; ++idx) {
        u32 v = 0u;
        for (int k = 0; k < nbits; ++k) {
            if ((idx >> k) & 1ULL) v |= (UINT32_C(1) << pos[k]);
        }
        if ((small0(v + dW) - small0(v)) == tgt) {
            if (pats && cnt < max_pats) pats[cnt] = v;
            ++cnt;
        }
    }
    return cnt;
}

static void build_sfs_r40_params(int mode, SfsR40Params *sp) {
    memset(sp, 0, sizeof(*sp));
    sp->mode = mode;

    Trail40 tL0, tR0;
    host_trace_40(&tL0, SHA224_BASE_CV_L, SHA224_BASE_M_L);
    host_trace_40(&tR0, SHA224_BASE_CV_R, SHA224_BASE_M_R);

    sp->w9_L0 = tL0.w[9];
    sp->w10_L0 = tL0.w[10];
    sp->w25_L0 = tL0.w[25];
    sp->dW9 = tR0.w[9] - tL0.w[9];
    sp->dW10 = tR0.w[10] - tL0.w[10];
    sp->dW25 = tR0.w[25] - tL0.w[25];
    sp->dW27 = tR0.w[27] - tL0.w[27];

    sp->tgt_s0_9 = small0(tR0.w[9]) - small0(tL0.w[9]);
    sp->tgt_s0_10 = small0(tR0.w[10]) - small0(tL0.w[10]);
    sp->tgt_s1_25 = small1(tR0.w[25]) - small1(tL0.w[25]);
    sp->tgt_s1_27 = small1(tR0.w[27]) - small1(tL0.w[27]);

    sp->n9 = (u32)enumerate_s0_patterns(tL0.w[9], sp->dW9, &sp->mask9, sp->pat9, MAX_PAT_SZ);
    sp->n10 = (u32)enumerate_s0_patterns(tL0.w[10], sp->dW10, &sp->mask10, sp->pat10, MAX_PAT_SZ);
    if (sp->n9 == 0 || sp->n9 > MAX_PAT_SZ || sp->n10 == 0 || sp->n10 > MAX_PAT_SZ) {
        fprintf(stderr, "FATAL: unexpected F9/F10 pattern counts (%u, %u)\n", sp->n9, sp->n10);
        exit(3);
    }

    sp->c25_base = small1(tL0.w[23]) + tL0.w[18];
    sp->w27_base = tL0.w[20] + small0(tL0.w[12]) + tL0.w[11];
    sp->e25_base = tL0.A[21] + tL0.E[21] + big1(tL0.E[24])
                 + choose(tL0.E[24], tL0.E[23], tL0.E[22]) + H_K[25];
    sp->e25_mask = tL0.E[23] ^ tR0.E[23]; /* 0x70000000 */

    for (int i = 0; i < 14; ++i) {
        sp->wL0_11_24[i] = tL0.w[11 + i];
        sp->wR0_11_24[i] = tR0.w[11 + i];
    }
    for (int i = 0; i < 4; ++i) {
        sp->aL0_5_8[i] = tL0.A[5 + i];
        sp->eL0_5_8[i] = tL0.E[5 + i];
    }
}

__host__ __device__ static __forceinline__ int sfs_w25_valid(
        const SfsR40Params *sp, u32 w25L) {
    u32 w25R = w25L + sp->dW25;
    if ((small1(w25R) - small1(w25L)) != sp->tgt_s1_25) return 0;
    u32 w27L = small1(w25L) + sp->w27_base;
    u32 w27R = w27L + sp->dW27;
    if ((small1(w27R) - small1(w27L)) != sp->tgt_s1_27) return 0;
    u32 e25 = sp->e25_base + w25L;
    if ((e25 & sp->e25_mask) != sp->e25_mask) return 0;
    return 1;
}

__global__ void kernel_collect_w25(
        SfsR40Params sp,
        u32 start_val,
        u64 count,
        u32 *d_out,
        u32 *d_out_count,
        u32 max_out) {
    u64 tid = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    u64 stride = (u64)gridDim.x * (u64)blockDim.x;
    for (u64 i = tid; i < count; i += stride) {
        u32 w25 = start_val + (u32)i;
        if (sfs_w25_valid(&sp, w25)) {
            u32 slot = atomicAdd(d_out_count, 1u);
            if (slot < max_out) {
                d_out[slot] = w25;
            }
        }
    }
}

static int cmp_u32(const void *pa, const void *pb) {
    u32 a = *(const u32 *)pa;
    u32 b = *(const u32 *)pb;
    return (a > b) - (a < b);
}

static u32 cpu_collect_w25(const SfsR40Params *sp, u32 start_val, u64 count, u32 *out, u32 max_out) {
    u32 found = 0u;
    for (u64 i = 0; i < count; ++i) {
        u32 w25 = start_val + (u32)i;
        if (sfs_w25_valid(sp, w25)) {
            if (out && found < max_out) out[found] = w25;
            ++found;
        }
    }
    u32 stored = (found < max_out) ? found : max_out;
    if (out && stored > 1) qsort(out, stored, sizeof(u32), cmp_u32);
    return found;
}

__host__ __device__ static __forceinline__ void sfs_reconstruct_cv_w(
        const SfsR40Params *sp,
        const u32 *k_tbl,
        const u32 *sha224_iv,
        u32 w9L,
        u32 w10L,
        u32 out_cvL[8],
        u32 *out_hd256,
        u32 *out_hd224) {
    /* Reconstruct W0..W8 backwards from W16..W24 (with W9, W10 modified, W11..W24 locked). */
    u32 w[25];
    w[9] = w9L;
    w[10] = w10L;
    for (int i = 0; i < 14; ++i) w[11 + i] = sp->wL0_11_24[i];
    for (int r = 8; r >= 0; --r) {
        int t = r + 16;
        w[r] = w[t] - small1(w[t - 2]) - w[t - 7] - small0(w[t - 15]);
    }

    /* Absorb c10 into E6 and c9 into E5 to lock S9..S24. */
    u32 c9 = w9L - sp->w9_L0;
    u32 c10 = w10L - sp->w10_L0;
    u32 e6_new = sp->eL0_5_8[1] - c10;
    u32 dch9 = choose(sp->eL0_5_8[3], sp->eL0_5_8[2], e6_new)
             - choose(sp->eL0_5_8[3], sp->eL0_5_8[2], sp->eL0_5_8[1]);
    u32 e5_new = sp->eL0_5_8[0] - c9 - dch9;

    u32 st[8];
    st[0] = sp->aL0_5_8[3]; /* A8 */
    st[1] = sp->aL0_5_8[2]; /* A7 */
    st[2] = sp->aL0_5_8[1]; /* A6 */
    st[3] = sp->aL0_5_8[0]; /* A5 */
    st[4] = sp->eL0_5_8[3]; /* E8 */
    st[5] = sp->eL0_5_8[2]; /* E7 */
    st[6] = e6_new;         /* E6 */
    st[7] = e5_new;         /* E5 */

    for (int r = 8; r >= 0; --r) {
        sha256_inv_step(st, w[r], k_tbl[r]);
    }

    u32 hd224 = 0u;
    for (int i = 0; i < 7; ++i) {
        out_cvL[i] = st[i];
        hd224 += popcnt32(st[i] ^ sha224_iv[i]);
    }
    out_cvL[7] = st[7];
    u32 hd256 = hd224 + popcnt32(st[7] ^ sha224_iv[7]);
    *out_hd256 = hd256;
    *out_hd224 = hd224;
}

static int host_reconstruct_and_verify_sfs_r40(
        const SfsR40Params *sp, u32 w9L, u32 w10L,
        u32 out_cvL[8], u32 out_cvR[8], u32 out_mL[16], u32 out_mR[16],
        u32 *out_hd256, u32 *out_hd224) {
    u32 wL[25], wR[25];
    wL[9] = w9L;
    wR[9] = w9L + sp->dW9;
    wL[10] = w10L;
    wR[10] = w10L + sp->dW10;
    for (int i = 0; i < 14; ++i) {
        wL[11 + i] = sp->wL0_11_24[i];
        wR[11 + i] = sp->wR0_11_24[i];
    }
    for (int r = 8; r >= 0; --r) {
        int t = r + 16;
        wL[r] = wL[t] - small1(wL[t - 2]) - wL[t - 7] - small0(wL[t - 15]);
        wR[r] = wR[t] - small1(wR[t - 2]) - wR[t - 7] - small0(wR[t - 15]);
    }
    for (int r = 1; r <= 8; ++r) {
        if (wL[r] != wR[r]) return 0;
    }
    if ((wR[0] - wL[0]) != 0xf0000000u) return 0;

    u32 hd256 = 0u, hd224 = 0u;
    sfs_reconstruct_cv_w(sp, H_K, H_SHA224_IV, w9L, w10L, out_cvL, &hd256, &hd224);
    for (int i = 0; i < 7; ++i) out_cvR[i] = out_cvL[i];
    out_cvR[7] = out_cvL[7] + 0x10000000u;
    for (int i = 0; i < 16; ++i) {
        out_mL[i] = wL[i];
        out_mR[i] = wR[i];
    }
    *out_hd256 = hd256;
    *out_hd224 = hd224;

    if (!host_verify_sha224_fs40(out_cvL, out_cvR, out_mL, out_mR)) return 0;

    /* Verify S9..S24 and W11..W24 preservation against the base artifact. */
    Trail40 tL0, tR0, tLn, tRn;
    host_trace_40(&tL0, SHA224_BASE_CV_L, SHA224_BASE_M_L);
    host_trace_40(&tR0, SHA224_BASE_CV_R, SHA224_BASE_M_R);
    host_trace_40(&tLn, out_cvL, out_mL);
    host_trace_40(&tRn, out_cvR, out_mR);
    for (int r = 9; r <= 24; ++r) {
        if (tLn.A[r] != tL0.A[r] || tLn.E[r] != tL0.E[r]) return 0;
        if (tRn.A[r] != tR0.A[r] || tRn.E[r] != tR0.E[r]) return 0;
    }
    for (int r = 11; r <= 24; ++r) {
        if (tLn.w[r] != tL0.w[r] || tRn.w[r] != tR0.w[r]) return 0;
    }
    return 1;
}

__host__ __device__ static __forceinline__ int eval_sfs_r40_trial(
        const SfsR40Params *sp,
        const u32 *d_w25,
        Rng128 *rng,
        const u32 *k_tbl,
        const u32 *sha224_iv,
        u32 *c_g1, u32 *c_g2, u32 *c_g3, u32 *c_hits,
        u64 *xor_cksum,
        u32 *out_w9, u32 *out_w10, u32 *out_w25,
        u32 *out_hd256, u32 *out_hd224) {
    u32 w9L = 0u, w10L = 0u, w25L = 0u;
    if (sp->mode == SFS_MODE_W25INV) {
        u32 r0 = rng128_next(rng);
        u32 r1 = rng128_next(rng);
        u32 r2 = rng128_next(rng);
        u32 idx25 = fast_range32(r1, sp->n_w25);
        u32 idx10 = fast_range32(r2, sp->n10);
#ifdef __CUDA_ARCH__
        w25L = read_ro_u32(&d_w25[idx25]);
#else
        w25L = d_w25[idx25];
#endif
        w10L = sp->pat10[idx10] | (r0 & ~sp->mask10);
        w9L = w25L - sp->c25_base - small0(w10L);
        /* Gate 1..3 satisfied by w25L; check F9 condition on w9L (~1/16 pass). */
        if ((small0(w9L + sp->dW9) - small0(w9L)) != sp->tgt_s0_9) return 0;
        ++(*c_g1);
        ++(*c_g2);
        ++(*c_g3);
    } else {
        u32 r0 = rng128_next(rng);
        u32 r1 = rng128_next(rng);
        if (sp->mode == SFS_MODE_FREEBITS) {
            w9L  = (sp->w9_L0  & sp->mask9)  | (r0 & ~sp->mask9);
            w10L = (sp->w10_L0 & sp->mask10) | (r1 & ~sp->mask10);
        } else {
            u32 r2 = rng128_next(rng);
            u32 r3 = rng128_next(rng);
            w9L  = sp->pat9[fast_range32(r2, sp->n9)]   | (r0 & ~sp->mask9);
            w10L = sp->pat10[fast_range32(r3, sp->n10)] | (r1 & ~sp->mask10);
        }
        w25L = sp->c25_base + small0(w10L) + w9L;
        u32 w25R = w25L + sp->dW25;
        if ((small1(w25R) - small1(w25L)) != sp->tgt_s1_25) return 0;
        ++(*c_g1);
        u32 w27L = small1(w25L) + sp->w27_base;
        u32 w27R = w27L + sp->dW27;
        if ((small1(w27R) - small1(w27L)) != sp->tgt_s1_27) return 0;
        ++(*c_g2);
        u32 e25 = sp->e25_base + w25L;
        if ((e25 & sp->e25_mask) != sp->e25_mask) return 0;
        ++(*c_g3);
    }

    u32 cvL[8];
    u32 hd256 = 0u, hd224 = 0u;
    sfs_reconstruct_cv_w(sp, k_tbl, sha224_iv, w9L, w10L, cvL, &hd256, &hd224);

    ++(*c_hits);
    *xor_cksum ^= splitmix64(((u64)w9L << 32) ^ (u64)w10L ^ (u64)cvL[0] ^ ((u64)cvL[7] << 17));
    *out_w9 = w9L;
    *out_w10 = w10L;
    *out_w25 = w25L;
    *out_hd256 = hd256;
    *out_hd224 = hd224;
    return 1;
}

__global__ void kernel_sfs_r40(
        SfsR40Params sp,
        const u32 * __restrict__ d_w25,
        u64 seed,
        u64 total_trials,
        unsigned long long *d_counts,
        SfsR40Witness *d_wits,
        u32 *d_wit_count,
        u32 max_wits,
        SfsBestResult *d_block_best) {
    __shared__ u32 s_score[256];
    __shared__ u32 s_tidx[256];

    u64 tid = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    u64 nthreads = (u64)gridDim.x * (u64)blockDim.x;
    u64 base_iters = total_trials / nthreads;
    u64 rem = total_trials % nthreads;
    u64 my_iters = base_iters + (tid < rem ? 1ULL : 0ULL);

    Rng128 rng;
    rng128_seed(&rng, seed, tid);

    u32 c_g1 = 0u, c_g2 = 0u, c_g3 = 0u, c_hits = 0u;
    u64 xor_cksum = 0ULL;

    u32 best256_sc = 0xffffffffu, best256_w9 = 0u, best256_w10 = 0u, best256_w25 = 0u, best256_h224 = 0u;
    u64 best256_it = 0ULL;
    u32 best224_sc = 0xffffffffu, best224_w9 = 0u, best224_w10 = 0u, best224_w25 = 0u, best224_h256 = 0u;
    u64 best224_it = 0ULL;

    for (u64 it = 0; it < my_iters; ++it) {
        u32 w9 = 0u, w10 = 0u, w25 = 0u, hd256 = 0u, hd224 = 0u;
        if (eval_sfs_r40_trial(&sp, d_w25, &rng, D_K, D_SHA224_IV,
                               &c_g1, &c_g2, &c_g3, &c_hits, &xor_cksum,
                               &w9, &w10, &w25, &hd256, &hd224)) {
            if (hd256 < best256_sc) {
                best256_sc = hd256;
                best256_h224 = hd224;
                best256_w9 = w9;
                best256_w10 = w10;
                best256_w25 = w25;
                best256_it = it;
            }
            if (hd224 < best224_sc) {
                best224_sc = hd224;
                best224_h256 = hd256;
                best224_w9 = w9;
                best224_w10 = w10;
                best224_w25 = w25;
                best224_it = it;
            }
            if (max_wits > 0u && *d_wit_count < max_wits) {
                u32 slot = atomicAdd(d_wit_count, 1u);
                if (slot < max_wits) {
                    d_wits[slot].w9 = w9;
                    d_wits[slot].w10 = w10;
                    d_wits[slot].w25 = w25;
                    d_wits[slot].hd256 = hd256;
                    d_wits[slot].hd224 = hd224;
                    d_wits[slot].tid = tid;
                    d_wits[slot].iter = it;
                }
            }
        }
    }

    u64 r_g1   = warp_reduce_sum_u64((u64)c_g1);
    u64 r_g2   = warp_reduce_sum_u64((u64)c_g2);
    u64 r_g3   = warp_reduce_sum_u64((u64)c_g3);
    u64 r_hits = warp_reduce_sum_u64((u64)c_hits);
    u64 r_ck   = warp_reduce_xor_u64(xor_cksum);
    if ((threadIdx.x & 31u) == 0u) {
        if (r_g1)   atomicAdd(&d_counts[SFS_CNT_G1],        (unsigned long long)r_g1);
        if (r_g2)   atomicAdd(&d_counts[SFS_CNT_G2],        (unsigned long long)r_g2);
        if (r_g3)   atomicAdd(&d_counts[SFS_CNT_G3],        (unsigned long long)r_g3);
        if (r_hits) atomicAdd(&d_counts[SFS_CNT_HITS40],    (unsigned long long)r_hits);
        if (r_ck)   atomicXor(&d_counts[SFS_CNT_XOR_CKSUM], (unsigned long long)r_ck);
    }

    /* Deterministic per-block reduction for Metric 0 (min_hd256) and Metric 1 (min_hd224). */
    for (int m = 0; m < SFS_METRICS; ++m) {
        u32 my_sc = (m == 0) ? best256_sc : best224_sc;
        s_score[threadIdx.x] = my_sc;
        s_tidx[threadIdx.x] = threadIdx.x;
        __syncthreads();
        for (u32 stride = blockDim.x >> 1; stride > 0u; stride >>= 1) {
            if (threadIdx.x < stride) {
                u32 sa = s_score[threadIdx.x];
                u32 sb = s_score[threadIdx.x + stride];
                u32 ta = s_tidx[threadIdx.x];
                u32 tb = s_tidx[threadIdx.x + stride];
                if (sb < sa || (sb == sa && tb < ta)) {
                    s_score[threadIdx.x] = sb;
                    s_tidx[threadIdx.x] = tb;
                }
            }
            __syncthreads();
        }
        if (threadIdx.x == s_tidx[0]) {
            SfsBestResult *out = &d_block_best[(size_t)blockIdx.x * SFS_METRICS + (size_t)m];
            out->score = my_sc;
            out->tid = tid;
            if (m == 0) {
                out->iter = best256_it;
                out->w9 = best256_w9;
                out->w10 = best256_w10;
                out->w25 = best256_w25;
                out->hd256 = best256_sc;
                out->hd224 = best256_h224;
            } else {
                out->iter = best224_it;
                out->w9 = best224_w9;
                out->w10 = best224_w10;
                out->w25 = best224_w25;
                out->hd256 = best224_h256;
                out->hd224 = best224_sc;
            }
            if (my_sc != 0xffffffffu) {
                u32 dummy256 = 0u, dummy224 = 0u;
                sfs_reconstruct_cv_w(&sp, D_K, D_SHA224_IV, out->w9, out->w10,
                                     out->cvL, &dummy256, &dummy224);
            }
        }
        __syncthreads();
    }
}

static int cmp_sfs_witness(const void *pa, const void *pb) {
    const SfsR40Witness *a = (const SfsR40Witness *)pa;
    const SfsR40Witness *b = (const SfsR40Witness *)pb;
    if (a->tid != b->tid) return a->tid < b->tid ? -1 : 1;
    if (a->iter != b->iter) return a->iter < b->iter ? -1 : 1;
    return 0;
}

static int sfs_best_better(const SfsBestResult *a, const SfsBestResult *b) {
    if (a->score != b->score) return a->score < b->score;
    return a->tid < b->tid;
}

static void cpu_sfs_r40_reference(
        const SfsR40Params *sp,
        const u32 *h_w25,
        u32 grid, u32 block,
        u64 seed, u64 total_trials,
        u64 counts_out[SFS_CNT_NUM],
        SfsR40Witness *wits_out, u32 *wit_count_out, u32 max_wits,
        SfsBestResult best_out[SFS_METRICS]) {
    memset(counts_out, 0, sizeof(u64) * SFS_CNT_NUM);
    *wit_count_out = 0u;
    for (int m = 0; m < SFS_METRICS; ++m) {
        best_out[m].score = 0xffffffffu;
        best_out[m].tid = UINT64_MAX;
    }

    u64 nthreads = (u64)grid * (u64)block;
    u64 base_iters = total_trials / nthreads;
    u64 rem = total_trials % nthreads;

    for (u64 tid = 0; tid < nthreads; ++tid) {
        u64 my_iters = base_iters + (tid < rem ? 1ULL : 0ULL);
        Rng128 rng;
        rng128_seed(&rng, seed, tid);

        u32 c_g1 = 0u, c_g2 = 0u, c_g3 = 0u, c_hits = 0u;
        u64 xor_cksum = 0ULL;
        u32 b256_sc = 0xffffffffu, b256_w9 = 0u, b256_w10 = 0u, b256_w25 = 0u, b256_h224 = 0u;
        u64 b256_it = 0ULL;
        u32 b224_sc = 0xffffffffu, b224_w9 = 0u, b224_w10 = 0u, b224_w25 = 0u, b224_h256 = 0u;
        u64 b224_it = 0ULL;

        for (u64 it = 0; it < my_iters; ++it) {
            u32 w9 = 0u, w10 = 0u, w25 = 0u, hd256 = 0u, hd224 = 0u;
            if (eval_sfs_r40_trial(sp, h_w25, &rng, H_K, H_SHA224_IV,
                                   &c_g1, &c_g2, &c_g3, &c_hits, &xor_cksum,
                                   &w9, &w10, &w25, &hd256, &hd224)) {
                if (hd256 < b256_sc) {
                    b256_sc = hd256; b256_h224 = hd224;
                    b256_w9 = w9; b256_w10 = w10; b256_w25 = w25; b256_it = it;
                }
                if (hd224 < b224_sc) {
                    b224_sc = hd224; b224_h256 = hd256;
                    b224_w9 = w9; b224_w10 = w10; b224_w25 = w25; b224_it = it;
                }
                if (max_wits > 0u) {
                    u32 idx = *wit_count_out;
                    if (idx < max_wits) {
                        wits_out[idx].w9 = w9;
                        wits_out[idx].w10 = w10;
                        wits_out[idx].w25 = w25;
                        wits_out[idx].hd256 = hd256;
                        wits_out[idx].hd224 = hd224;
                        wits_out[idx].tid = tid;
                        wits_out[idx].iter = it;
                    }
                    ++(*wit_count_out);
                }
            }
        }
        counts_out[SFS_CNT_G1]        += c_g1;
        counts_out[SFS_CNT_G2]        += c_g2;
        counts_out[SFS_CNT_G3]        += c_g3;
        counts_out[SFS_CNT_HITS40]    += c_hits;
        counts_out[SFS_CNT_XOR_CKSUM] ^= xor_cksum;

        if (b256_sc != 0xffffffffu) {
            SfsBestResult cand;
            memset(&cand, 0, sizeof(cand));
            cand.score = b256_sc; cand.tid = tid; cand.iter = b256_it;
            cand.w9 = b256_w9; cand.w10 = b256_w10; cand.w25 = b256_w25;
            cand.hd256 = b256_sc; cand.hd224 = b256_h224;
            if (sfs_best_better(&cand, &best_out[0])) {
                u32 d0 = 0u, d1 = 0u;
                sfs_reconstruct_cv_w(sp, H_K, H_SHA224_IV, cand.w9, cand.w10, cand.cvL, &d0, &d1);
                best_out[0] = cand;
            }
        }
        if (b224_sc != 0xffffffffu) {
            SfsBestResult cand;
            memset(&cand, 0, sizeof(cand));
            cand.score = b224_sc; cand.tid = tid; cand.iter = b224_it;
            cand.w9 = b224_w9; cand.w10 = b224_w10; cand.w25 = b224_w25;
            cand.hd256 = b224_h256; cand.hd224 = b224_sc;
            if (sfs_best_better(&cand, &best_out[1])) {
                u32 d0 = 0u, d1 = 0u;
                sfs_reconstruct_cv_w(sp, H_K, H_SHA224_IV, cand.w9, cand.w10, cand.cvL, &d0, &d1);
                best_out[1] = cand;
            }
        }
    }
}

/* ============================================================================
 * PART 2: R40 Standard-IV S16/S18 Local-Collision Reset Explorer
 * ============================================================================ */

static const u32 RESET_BASE_M_L[16] = {
    0x76bae93du, 0x13877f11u, 0xfbd7f985u, 0x301b3f3au,
    0x96721b04u, 0x52253e59u, 0x18861381u, 0xb691d71eu,
    0x07fa518au, 0x042801a5u, 0x00f037cbu, 0x2ddea748u,
    0x728069f4u, 0x77ec5001u, 0xa535f00cu, 0x15f2dcb8u,
};
static const u32 RESET_BASE_M_R[16] = {
    0x76bae93du, 0x13877f11u, 0xfbd7f985u, 0x301b3f3au,
    0x96721b04u, 0x52253e59u, 0x18861381u, 0x2370d5fdu,
    0x74d95069u, 0x042801a5u, 0xa141075fu, 0x82dccaeeu,
    0x728069f4u, 0x06595028u, 0xa535f00cu, 0xa913ddd9u,
};

enum {
    RESET_MODE_ALL = 0,
    RESET_MODE_LC2 = 1
};

enum {
    RST_CNT_EVALUATED = 0,
    RST_CNT_OUT_LE80  = 1,
    RST_CNT_W_LE220   = 2,
    RST_CNT_W_LE192   = 3,
    RST_CNT_ACT_LE12  = 4,
    RST_CNT_XOR_CKSUM = 5,
    RST_CNT_NUM       = 6
};

#define MAX_E10_BRANCHES 4
#define MAX_F18_PREIMG   16

typedef struct {
    int mode;
    u32 num_branches;
    u32 br_mL[MAX_E10_BRANCHES][16];
    u32 br_mR[MAX_E10_BRANCHES][16];
    u32 br_st11[MAX_E10_BRANCHES][8];
    u32 br_E12[MAX_E10_BRANCHES];
    u32 br_n_w14[MAX_E10_BRANCHES];
    u32 br_w14_lc2[MAX_E10_BRANCHES][MAX_F18_PREIMG];
    u32 e12_free_mask;
    u32 e13_free_mask;
    u32 e13_fixed_val;
    u32 n_f15;
} ResetR40Params;

typedef struct {
    u32 score;
    u32 branch;
    u64 tid;
    u64 iter;
    u32 e12_new;
    u32 e13_new;
    u32 w14_new;
    u32 w15_L;
    u32 out_hw;
    u32 ff_hw;
    u32 w18_38_hw;
    u32 w18_39_hw;
    u32 active_w18_38;
} ResetBestResult;

/* Compute exact GF(2) inverse of small1(x) = ror(x,17) ^ ror(x,19) ^ (x>>10). */
static void compute_small1_inv_rows(u32 inv_rows[32]) {
    u32 mat[32];
    for (int r = 0; r < 32; ++r) {
        u32 row = 0u;
        for (int c = 0; c < 32; ++c) {
            u32 y = small1(UINT32_C(1) << c);
            if ((y >> r) & 1u) row |= (UINT32_C(1) << c);
        }
        mat[r] = row;
        inv_rows[r] = UINT32_C(1) << r;
    }
    for (int col = 0; col < 32; ++col) {
        int piv = -1;
        for (int r = col; r < 32; ++r) {
            if ((mat[r] >> col) & 1u) { piv = r; break; }
        }
        if (piv < 0) {
            fprintf(stderr, "FATAL: small1 matrix singular\n");
            exit(3);
        }
        if (piv != col) {
            u32 tmp = mat[col]; mat[col] = mat[piv]; mat[piv] = tmp;
            tmp = inv_rows[col]; inv_rows[col] = inv_rows[piv]; inv_rows[piv] = tmp;
        }
        for (int r = 0; r < 32; ++r) {
            if (r != col && ((mat[r] >> col) & 1u)) {
                mat[r] ^= mat[col];
                inv_rows[r] ^= inv_rows[col];
            }
        }
    }
}

static u32 apply_small1_inv(const u32 inv_rows[32], u32 y) {
    u32 x = 0u;
    for (int r = 0; r < 32; ++r) {
        if (popcnt32(inv_rows[r] & y) & 1u) x |= (UINT32_C(1) << r);
    }
    return x;
}

__host__ __device__ static __forceinline__ int f15_valid(u32 w15L, u32 dW15, u32 tgt_s1_15) {
    return (small1(w15L + dW15) - small1(w15L)) == tgt_s1_15;
}

__global__ void kernel_collect_f15(
        u32 dW15, u32 tgt_s1_15,
        u32 start_val, u64 count,
        u32 *d_out, u32 *d_out_count, u32 max_out) {
    u64 tid = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    u64 stride = (u64)gridDim.x * (u64)blockDim.x;
    for (u64 i = tid; i < count; i += stride) {
        u32 x = start_val + (u32)i;
        if (f15_valid(x, dW15, tgt_s1_15)) {
            u32 slot = atomicAdd(d_out_count, 1u);
            if (slot < max_out) d_out[slot] = x;
        }
    }
}

static u32 cpu_collect_f15_ball3(u32 base_w15L, u32 dW15, u32 tgt_s1_15, u32 *out, u32 max_out) {
    u32 cnt = 0u;
    auto push_unique = [&](u32 val) {
        if (!f15_valid(val, dW15, tgt_s1_15)) return;
        for (u32 i = 0; i < cnt && i < max_out; ++i) {
            if (out[i] == val) return;
        }
        if (cnt < max_out) out[cnt] = val;
        ++cnt;
    };
    push_unique(base_w15L);
    for (int b1 = 0; b1 < 32; ++b1) {
        u32 x1 = base_w15L ^ (UINT32_C(1) << b1);
        push_unique(x1);
        for (int b2 = b1 + 1; b2 < 32; ++b2) {
            u32 x2 = x1 ^ (UINT32_C(1) << b2);
            push_unique(x2);
            for (int b3 = b2 + 1; b3 < 32; ++b3) {
                push_unique(x2 ^ (UINT32_C(1) << b3));
            }
        }
    }
    if (cnt > 1) qsort(out, cnt < max_out ? cnt : max_out, sizeof(u32), cmp_u32);
    return cnt;
}

static u32 cpu_collect_f15_range(u32 dW15, u32 tgt_s1_15, u32 start_val, u64 count,
                                 u32 *out, u32 max_out) {
    u32 found = 0u;
    for (u64 i = 0; i < count; ++i) {
        u32 x = start_val + (u32)i;
        if (f15_valid(x, dW15, tgt_s1_15)) {
            if (out && found < max_out) out[found] = x;
            ++found;
        }
    }
    u32 stored = (found < max_out) ? found : max_out;
    if (out && stored > 1) qsort(out, stored, sizeof(u32), cmp_u32);
    return found;
}

static int load_witness_json(const char *path, u32 mL[16], u32 mR[16]) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return 0;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0 || sz > 1048576L) { fclose(fp); return 0; }
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(fp); return 0; }
    size_t rd = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    buf[rd] = '\0';

    auto parse_arr = [&](const char *key, u32 out[16]) -> int {
        const char *p = strstr(buf, key);
        if (!p) return 0;
        p = strchr(p, '[');
        if (!p) return 0;
        ++p;
        for (int i = 0; i < 16; ++i) {
            const char *q1 = strchr(p, '"');
            if (!q1) return 0;
            const char *q2 = strchr(q1 + 1, '"');
            if (!q2) return 0;
            char hexbuf[16];
            size_t len = (size_t)(q2 - (q1 + 1));
            if (len == 0 || len >= sizeof(hexbuf)) return 0;
            memcpy(hexbuf, q1 + 1, len);
            hexbuf[len] = '\0';
            out[i] = (u32)strtoul(hexbuf, NULL, 16);
            p = q2 + 1;
        }
        return 1;
    };

    int ok = parse_arr("\"L\"", mL) && parse_arr("\"R\"", mR);
    free(buf);
    return ok;
}

static int host_verify_reset_pair(const u32 mL[16], const u32 mR[16],
                                  u32 *out_hw, u32 *ff_hw,
                                  u32 *w18_38_hw, u32 *w18_39_hw,
                                  u32 *active_w18_38) {
    for (int i = 0; i <= 6; ++i) {
        if (mL[i] != mR[i]) return 0;
    }
    if (((mR[7] - mL[7]) + (mR[15] - mL[15])) != 0u) return 0;

    Trail40 tL, tR;
    host_trace_40(&tL, H_SHA256_IV, mL);
    host_trace_40(&tR, H_SHA256_IV, mR);

    if (tL.w[16] != tR.w[16] || tL.w[17] != tR.w[17]) return 0;
    for (int r = 15; r <= 17; ++r) {
        if (tL.A[r] != tR.A[r] || tL.E[r] != tR.E[r]) return 0;
    }
    for (int r = 12; r <= 14; ++r) {
        if (tL.A[r] != tR.A[r] || tL.E[r] != tR.E[r]) return 0;
    }

    u32 ohw = 0u, fhw = 0u;
    for (int i = 0; i < 8; ++i) {
        ohw += popcnt32(tL.st_end[i] ^ tR.st_end[i]);
        fhw += popcnt32((H_SHA256_IV[i] + tL.st_end[i]) ^ (H_SHA256_IV[i] + tR.st_end[i]));
    }
    u32 whw38 = 0u, act = 0u;
    for (int r = 18; r <= 38; ++r) {
        u32 dx = tL.w[r] ^ tR.w[r];
        if (dx != 0u) {
            ++act;
            whw38 += popcnt32(dx);
        }
    }
    u32 whw39 = whw38 + popcnt32(tL.w[39] ^ tR.w[39]);
    *out_hw = ohw;
    *ff_hw = fhw;
    *w18_38_hw = whw38;
    *w18_39_hw = whw39;
    *active_w18_38 = act;
    return 1;
}

static void build_reset_r40_params(
        const u32 base_mL[16], const u32 base_mR[16],
        int mode, u32 n_f15, ResetR40Params *rp) {
    memset(rp, 0, sizeof(*rp));
    rp->mode = mode;
    rp->n_f15 = n_f15;

    Trail40 tL0, tR0;
    host_trace_40(&tL0, H_SHA256_IV, base_mL);
    host_trace_40(&tR0, H_SHA256_IV, base_mR);

    u32 dE10_mod = tR0.E[10] - tL0.E[10];
    u32 dS1_10   = big1(tR0.E[10]) - big1(tL0.E[10]);
    u32 dCh11_0  = choose(tR0.E[10], tR0.E[9], tR0.E[8]) - choose(tL0.E[10], tL0.E[9], tL0.E[8]);
    u32 dCh12_0  = choose(tR0.E[11], tR0.E[10], tR0.E[9]) - choose(tL0.E[11], tL0.E[10], tL0.E[9]);
    u32 dCh13_0  = choose(tR0.E[12], tR0.E[11], tR0.E[10]) - choose(tL0.E[12], tL0.E[11], tL0.E[10]);

    u32 e10_neutral_mask = 0u;
    for (int b = 0; b < 32; ++b) {
        u32 m = UINT32_C(1) << b;
        u32 eLn = tL0.E[10] ^ m;
        u32 eRn = eLn + dE10_mod;
        if ((big1(eRn) - big1(eLn)) != dS1_10) continue;
        if ((choose(eRn, tR0.E[9], tR0.E[8]) - choose(eLn, tL0.E[9], tL0.E[8])) != dCh11_0) continue;
        if ((choose(tR0.E[11], eRn, tR0.E[9]) - choose(tL0.E[11], eLn, tL0.E[9])) != dCh12_0) continue;
        if ((choose(tR0.E[12], tR0.E[11], eRn) - choose(tL0.E[12], tL0.E[11], eLn)) != dCh13_0) continue;
        e10_neutral_mask |= m;
    }

    int e10_bits[32], n_e10_bits = 0;
    for (int b = 0; b < 32; ++b) {
        if ((e10_neutral_mask >> b) & 1u) e10_bits[n_e10_bits++] = b;
    }
    if (n_e10_bits > 2) n_e10_bits = 2; /* keep up to 4 branches */
    u32 n_br = UINT32_C(1) << n_e10_bits;

    /* Exact E12 and E13 neutral masks (invariant across all E10 branches since E11, E10 diffs stay identical). */
    u32 dE11_xor = tL0.E[11] ^ tR0.E[11];
    u32 dE10_xor = tL0.E[10] ^ tR0.E[10];
    rp->e12_free_mask = (~(dE11_xor | dE10_xor)) | (~((tL0.E[11] ^ tL0.E[10]) | (tR0.E[11] ^ tR0.E[10])));
    rp->e13_free_mask = ~dE11_xor;
    rp->e13_fixed_val = tL0.E[13] & dE11_xor;

    u32 inv_s1[32];
    compute_small1_inv_rows(inv_s1);

    /* Compute F18 valid W18 values from branch 0 (invariant across all E10 branches). */
    u32 f18_vals[MAX_F18_PREIMG];
    u32 f18_cnt = 0u;
    {
        u32 wL16_0 = base_mL[9] + small0(base_mL[1]) + base_mL[0];
        u32 wL18_0 = base_mL[11] + small0(base_mL[3]) + base_mL[2];
        u32 w18_0 = small1(small1(base_mL[14]) + wL16_0) + wL18_0;
        u32 dW18 = base_mR[11] - base_mL[11];
        u32 tgt_s1_18 = -(base_mR[13] - base_mL[13]);
        u32 free18 = 0u;
        for (int b = 0; b < 32; ++b) {
            u32 wn = w18_0 ^ (UINT32_C(1) << b);
            if ((small1(wn + dW18) - small1(wn)) == tgt_s1_18) free18 |= (UINT32_C(1) << b);
        }
        int pos18[32], nb18 = 0;
        for (int b = 0; b < 32; ++b) {
            if ((free18 >> b) & 1u) pos18[nb18++] = b;
        }
        if (nb18 > 4) nb18 = 4;
        for (u32 idx = 0u; idx < (UINT32_C(1) << nb18) && f18_cnt < MAX_F18_PREIMG; ++idx) {
            u32 w18 = w18_0;
            for (int k = 0; k < nb18; ++k) {
                if ((idx >> k) & 1u) w18 ^= (UINT32_C(1) << pos18[k]);
            }
            if ((small1(w18 + dW18) - small1(w18)) == tgt_s1_18) {
                f18_vals[f18_cnt++] = w18;
            }
        }
    }

    for (u32 bi = 0u; bi < n_br; ++bi) {
        u32 xor10 = 0u;
        for (int k = 0; k < n_e10_bits; ++k) {
            if ((bi >> k) & 1u) xor10 |= (UINT32_C(1) << e10_bits[k]);
        }
        u32 ml[16], mr[16];
        for (int i = 0; i < 16; ++i) {
            ml[i] = base_mL[i];
            mr[i] = base_mR[i];
        }
        u32 e10L_new = tL0.E[10] ^ xor10;
        u32 d10 = e10L_new - tL0.E[10];
        ml[10] += d10;
        mr[10] += d10;

        u32 st[8];
        for (int i = 0; i < 8; ++i) st[i] = H_SHA256_IV[i];
        for (int r = 0; r <= 10; ++r) sha256_step(st, ml[r], H_K[r]);
        for (int r = 11; r <= 13; ++r) {
            u32 t1_base = st[7] + big1(st[4]) + choose(st[4], st[5], st[6]) + H_K[r] + ml[r];
            u32 e_cur = st[3] + t1_base;
            u32 dt = tL0.E[r] - e_cur;
            ml[r] += dt;
            mr[r] += dt;
            sha256_step(st, ml[r], H_K[r]);
        }

        /* Recompute st11 on this branch (state after step 11). */
        u32 st11[8];
        for (int i = 0; i < 8; ++i) st11[i] = H_SHA256_IV[i];
        for (int r = 0; r <= 11; ++r) sha256_step(st11, ml[r], H_K[r]);
        u32 st12[8];
        for (int i = 0; i < 8; ++i) st12[i] = st11[i];
        sha256_step(st12, ml[12], H_K[12]);

        for (int i = 0; i < 16; ++i) {
            rp->br_mL[bi][i] = ml[i];
            rp->br_mR[bi][i] = mr[i];
        }
        for (int i = 0; i < 8; ++i) rp->br_st11[bi][i] = st11[i];
        rp->br_E12[bi] = st12[4];

        /* Invert F18 -> W14 on this branch (guarantees dW19=dW20=dW21=dW22=0). */
        u32 wL16_base_no14 = ml[9] + small0(ml[1]) + ml[0];
        u32 wL18_base_no16 = ml[11] + small0(ml[3]) + ml[2];
        for (u32 k = 0u; k < f18_cnt; ++k) {
            u32 w16 = apply_small1_inv(inv_s1, f18_vals[k] - wL18_base_no16);
            u32 w14 = apply_small1_inv(inv_s1, w16 - wL16_base_no14);
            rp->br_w14_lc2[bi][k] = w14;
        }
        rp->br_n_w14[bi] = f18_cnt;
    }
    rp->num_branches = n_br;
}

__host__ __device__ static __forceinline__ void eval_reset_r40_trial(
        const ResetR40Params *rp,
        const u32 *f15_tbl,
        Rng128 *rng,
        const u32 *k_tbl,
        const u32 *std_iv,
        u32 *out_branch,
        u32 *out_e12,
        u32 *out_e13,
        u32 *out_w14,
        u32 *out_w15,
        u32 *out_ohw,
        u32 *out_fhw,
        u32 *out_whw38,
        u32 *out_whw39,
        u32 *out_act,
        u32 *out_lc2_sc) {
    u32 r0 = rng128_next(rng);
    u32 r1 = rng128_next(rng);
    u32 r2 = rng128_next(rng);
    u32 r3 = rng128_next(rng);
    u32 r4 = rng128_next(rng);

    u32 bi = (rp->num_branches > 1u) ? fast_range32(r4, rp->num_branches) : 0u;
    u32 e12_new = (rp->br_E12[bi] & ~rp->e12_free_mask) | (r0 & rp->e12_free_mask);
    u32 e13_new = rp->e13_fixed_val | (r1 & rp->e13_free_mask);
    u32 w14_new = (rp->mode == RESET_MODE_LC2)
                ? rp->br_w14_lc2[bi][fast_range32(r2, rp->br_n_w14[bi])]
                : r2;
    u32 w15_idx = fast_range32(r3, rp->n_f15);
    u32 w15_L = f15_tbl[w15_idx];

    u32 wL[16], wR[16];
    for (int i = 0; i < 16; ++i) {
        wL[i] = rp->br_mL[bi][i];
        wR[i] = rp->br_mR[bi][i];
    }
    u32 d12 = e12_new - rp->br_E12[bi];
    wL[12] += d12;
    wR[12] += d12;

    u32 stL[8];
    for (int i = 0; i < 8; ++i) stL[i] = rp->br_st11[bi][i];
    sha256_step(stL, wL[12], k_tbl[12]);

    /* Step 13: adjust W13 so stL[4] (E13) equals e13_new. */
    u32 t1_13_base = stL[7] + big1(stL[4]) + choose(stL[4], stL[5], stL[6]) + k_tbl[13] + wL[13];
    u32 d13 = e13_new - (stL[3] + t1_13_base);
    wL[13] += d13;
    wR[13] += d13;
    {
        u32 t1 = t1_13_base + d13;
        u32 t2 = big0(stL[0]) + majority(stL[0], stL[1], stL[2]);
        stL[7] = stL[6]; stL[6] = stL[5]; stL[5] = stL[4]; stL[4] = stL[3] + t1;
        stL[3] = stL[2]; stL[2] = stL[1]; stL[1] = stL[0]; stL[0] = t1 + t2;
    }

    wL[14] = w14_new;
    wR[14] = w14_new;
    u32 d15 = w15_L - wL[15];
    wL[15] += d15;
    wR[15] += d15;

    /* Steps 14..17 in single lane (S14..S17 are 100% equal in L and R). */
    sha256_step(stL, wL[14], k_tbl[14]);
    sha256_step(stL, wL[15], k_tbl[15]);
    for (int r = 16; r <= 17; ++r) {
        int idx = r & 15;
        wL[idx] = small1(wL[(r - 2) & 15]) + wL[(r - 7) & 15] + small0(wL[(r - 15) & 15]) + wL[idx];
        wR[idx] = small1(wR[(r - 2) & 15]) + wR[(r - 7) & 15] + small0(wR[(r - 15) & 15]) + wR[idx];
        sha256_step(stL, wL[idx], k_tbl[r]);
    }

    u32 stR[8];
    for (int i = 0; i < 8; ++i) stR[i] = stL[i];

    u32 whw38 = 0u, act = 0u;
    for (int r = 18; r <= 38; ++r) {
        int idx = r & 15;
        u32 wl = small1(wL[(r - 2) & 15]) + wL[(r - 7) & 15] + small0(wL[(r - 15) & 15]) + wL[idx];
        u32 wr = small1(wR[(r - 2) & 15]) + wR[(r - 7) & 15] + small0(wR[(r - 15) & 15]) + wR[idx];
        wL[idx] = wl;
        wR[idx] = wr;
        u32 dx = wl ^ wr;
        if (dx != 0u) {
            ++act;
            whw38 += popcnt32(dx);
        }
        sha256_step(stL, wl, k_tbl[r]);
        sha256_step(stR, wr, k_tbl[r]);
    }
    /* Step 39 */
    {
        int r = 39;
        int idx = r & 15;
        u32 wl = small1(wL[(r - 2) & 15]) + wL[(r - 7) & 15] + small0(wL[(r - 15) & 15]) + wL[idx];
        u32 wr = small1(wR[(r - 2) & 15]) + wR[(r - 7) & 15] + small0(wR[(r - 15) & 15]) + wR[idx];
        u32 whw39 = whw38 + popcnt32(wl ^ wr);
        sha256_step(stL, wl, k_tbl[r]);
        sha256_step(stR, wr, k_tbl[r]);

        u32 ohw = 0u, fhw = 0u;
        for (int i = 0; i < 8; ++i) {
            ohw += popcnt32(stL[i] ^ stR[i]);
            fhw += popcnt32((std_iv[i] + stL[i]) ^ (std_iv[i] + stR[i]));
        }
        *out_branch = bi;
        *out_e12 = e12_new;
        *out_e13 = e13_new;
        *out_w14 = w14_new;
        *out_w15 = w15_L;
        *out_ohw = ohw;
        *out_fhw = fhw;
        *out_whw38 = whw38;
        *out_whw39 = whw39;
        *out_act = act;
        *out_lc2_sc = (act << 16) | (whw38 & 0xffffu);
    }
}

__global__ void kernel_reset_r40(
        ResetR40Params rp,
        const u32 * __restrict__ d_f15,
        u64 seed,
        u64 total_trials,
        unsigned long long *d_counts,
        ResetBestResult *d_block_best) {
    extern __shared__ u32 smem[];
    u32 *s_f15 = smem;
    u32 *s_score = smem + rp.n_f15;
    u32 *s_tidx = s_score + blockDim.x;

    for (u32 i = threadIdx.x; i < rp.n_f15; i += blockDim.x) {
        s_f15[i] = d_f15[i];
    }
    __syncthreads();

    u64 tid = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    u64 nthreads = (u64)gridDim.x * (u64)blockDim.x;
    u64 base_iters = total_trials / nthreads;
    u64 rem = total_trials % nthreads;
    u64 my_iters = base_iters + (tid < rem ? 1ULL : 0ULL);

    Rng128 rng;
    rng128_seed(&rng, seed, tid);

    u32 c_eval = 0u, c_out80 = 0u, c_w220 = 0u, c_w192 = 0u, c_act12 = 0u;
    u64 xor_cksum = 0ULL;

    ResetBestResult best[RST_METRICS];
    for (int m = 0; m < RST_METRICS; ++m) {
        best[m].score = 0xffffffffu;
        best[m].tid = tid;
    }

    for (u64 it = 0; it < my_iters; ++it) {
        u32 bi = 0u, e12 = 0u, e13 = 0u, w14 = 0u, w15 = 0u;
        u32 ohw = 0u, fhw = 0u, whw38 = 0u, whw39 = 0u, act = 0u, lc2_sc = 0u;
        eval_reset_r40_trial(&rp, s_f15, &rng, D_K, D_SHA256_IV,
                             &bi, &e12, &e13, &w14, &w15,
                             &ohw, &fhw, &whw38, &whw39, &act, &lc2_sc);
        ++c_eval;
        if (ohw <= 80u) ++c_out80;
        if (whw38 <= 220u) ++c_w220;
        if (whw38 <= 192u) ++c_w192;
        if (act <= 12u) ++c_act12;
        xor_cksum ^= splitmix64(((u64)ohw << 48) ^ ((u64)fhw << 32) ^ ((u64)whw38 << 16) ^ (u64)w14 ^ (u64)e13);

        u32 scs[RST_METRICS] = {ohw, fhw, whw38, lc2_sc};
        for (int m = 0; m < RST_METRICS; ++m) {
            if (scs[m] < best[m].score) {
                best[m].score = scs[m];
                best[m].branch = bi;
                best[m].tid = tid;
                best[m].iter = it;
                best[m].e12_new = e12;
                best[m].e13_new = e13;
                best[m].w14_new = w14;
                best[m].w15_L = w15;
                best[m].out_hw = ohw;
                best[m].ff_hw = fhw;
                best[m].w18_38_hw = whw38;
                best[m].w18_39_hw = whw39;
                best[m].active_w18_38 = act;
            }
        }
    }

    u64 r0 = warp_reduce_sum_u64((u64)c_eval);
    u64 r1 = warp_reduce_sum_u64((u64)c_out80);
    u64 r2 = warp_reduce_sum_u64((u64)c_w220);
    u64 r3 = warp_reduce_sum_u64((u64)c_w192);
    u64 r4 = warp_reduce_sum_u64((u64)c_act12);
    u64 r5 = warp_reduce_xor_u64(xor_cksum);
    if ((threadIdx.x & 31u) == 0u) {
        if (r0) atomicAdd(&d_counts[RST_CNT_EVALUATED], (unsigned long long)r0);
        if (r1) atomicAdd(&d_counts[RST_CNT_OUT_LE80],  (unsigned long long)r1);
        if (r2) atomicAdd(&d_counts[RST_CNT_W_LE220],   (unsigned long long)r2);
        if (r3) atomicAdd(&d_counts[RST_CNT_W_LE192],   (unsigned long long)r3);
        if (r4) atomicAdd(&d_counts[RST_CNT_ACT_LE12],  (unsigned long long)r4);
        if (r5) atomicXor(&d_counts[RST_CNT_XOR_CKSUM], (unsigned long long)r5);
    }

    for (int m = 0; m < RST_METRICS; ++m) {
        u32 my_sc = best[m].score;
        s_score[threadIdx.x] = my_sc;
        s_tidx[threadIdx.x] = threadIdx.x;
        __syncthreads();
        for (u32 stride = blockDim.x >> 1; stride > 0u; stride >>= 1) {
            if (threadIdx.x < stride) {
                u32 sa = s_score[threadIdx.x];
                u32 sb = s_score[threadIdx.x + stride];
                u32 ta = s_tidx[threadIdx.x];
                u32 tb = s_tidx[threadIdx.x + stride];
                if (sb < sa || (sb == sa && tb < ta)) {
                    s_score[threadIdx.x] = sb;
                    s_tidx[threadIdx.x] = tb;
                }
            }
            __syncthreads();
        }
        if (threadIdx.x == s_tidx[0]) {
            d_block_best[(size_t)blockIdx.x * RST_METRICS + (size_t)m] = best[m];
        }
        __syncthreads();
    }
}

static int reset_best_better(const ResetBestResult *a, const ResetBestResult *b) {
    if (a->score != b->score) return a->score < b->score;
    return a->tid < b->tid;
}

static void host_reconstruct_reset_m(
        const ResetR40Params *rp, const ResetBestResult *br,
        u32 out_mL[16], u32 out_mR[16]) {
    u32 bi = br->branch;
    for (int i = 0; i < 16; ++i) {
        out_mL[i] = rp->br_mL[bi][i];
        out_mR[i] = rp->br_mR[bi][i];
    }
    u32 d12 = br->e12_new - rp->br_E12[bi];
    out_mL[12] += d12;
    out_mR[12] += d12;
    u32 st[8];
    for (int i = 0; i < 8; ++i) st[i] = rp->br_st11[bi][i];
    sha256_step(st, out_mL[12], H_K[12]);
    u32 t1_13_base = st[7] + big1(st[4]) + choose(st[4], st[5], st[6]) + H_K[13] + out_mL[13];
    u32 d13 = br->e13_new - (st[3] + t1_13_base);
    out_mL[13] += d13;
    out_mR[13] += d13;
    out_mL[14] = br->w14_new;
    out_mR[14] = br->w14_new;
    u32 d15 = br->w15_L - out_mL[15];
    out_mL[15] += d15;
    out_mR[15] += d15;
}

static void cpu_reset_r40_reference(
        const ResetR40Params *rp,
        const u32 *h_f15,
        u32 grid, u32 block,
        u64 seed, u64 total_trials,
        u64 counts_out[RST_CNT_NUM],
        ResetBestResult best_out[RST_METRICS]) {
    memset(counts_out, 0, sizeof(u64) * RST_CNT_NUM);
    for (int m = 0; m < RST_METRICS; ++m) {
        best_out[m].score = 0xffffffffu;
        best_out[m].tid = UINT64_MAX;
    }

    u64 nthreads = (u64)grid * (u64)block;
    u64 base_iters = total_trials / nthreads;
    u64 rem = total_trials % nthreads;

    for (u64 tid = 0; tid < nthreads; ++tid) {
        u64 my_iters = base_iters + (tid < rem ? 1ULL : 0ULL);
        Rng128 rng;
        rng128_seed(&rng, seed, tid);

        u32 c_eval = 0u, c_out80 = 0u, c_w220 = 0u, c_w192 = 0u, c_act12 = 0u;
        u64 xor_cksum = 0ULL;

        ResetBestResult tbest[RST_METRICS];
        for (int m = 0; m < RST_METRICS; ++m) {
            tbest[m].score = 0xffffffffu;
            tbest[m].tid = tid;
        }

        for (u64 it = 0; it < my_iters; ++it) {
            u32 bi = 0u, e12 = 0u, e13 = 0u, w14 = 0u, w15 = 0u;
            u32 ohw = 0u, fhw = 0u, whw38 = 0u, whw39 = 0u, act = 0u, lc2_sc = 0u;
            eval_reset_r40_trial(rp, h_f15, &rng, H_K, H_SHA256_IV,
                                 &bi, &e12, &e13, &w14, &w15,
                                 &ohw, &fhw, &whw38, &whw39, &act, &lc2_sc);
            ++c_eval;
            if (ohw <= 80u) ++c_out80;
            if (whw38 <= 220u) ++c_w220;
            if (whw38 <= 192u) ++c_w192;
            if (act <= 12u) ++c_act12;
            xor_cksum ^= splitmix64(((u64)ohw << 48) ^ ((u64)fhw << 32) ^ ((u64)whw38 << 16) ^ (u64)w14 ^ (u64)e13);

            u32 scs[RST_METRICS] = {ohw, fhw, whw38, lc2_sc};
            for (int m = 0; m < RST_METRICS; ++m) {
                if (scs[m] < tbest[m].score) {
                    tbest[m].score = scs[m];
                    tbest[m].branch = bi;
                    tbest[m].tid = tid;
                    tbest[m].iter = it;
                    tbest[m].e12_new = e12;
                    tbest[m].e13_new = e13;
                    tbest[m].w14_new = w14;
                    tbest[m].w15_L = w15;
                    tbest[m].out_hw = ohw;
                    tbest[m].ff_hw = fhw;
                    tbest[m].w18_38_hw = whw38;
                    tbest[m].w18_39_hw = whw39;
                    tbest[m].active_w18_38 = act;
                }
            }
        }
        counts_out[RST_CNT_EVALUATED] += c_eval;
        counts_out[RST_CNT_OUT_LE80]  += c_out80;
        counts_out[RST_CNT_W_LE220]   += c_w220;
        counts_out[RST_CNT_W_LE192]   += c_w192;
        counts_out[RST_CNT_ACT_LE12]  += c_act12;
        counts_out[RST_CNT_XOR_CKSUM] ^= xor_cksum;
        for (int m = 0; m < RST_METRICS; ++m) {
            if (reset_best_better(&tbest[m], &best_out[m])) best_out[m] = tbest[m];
        }
    }
}

/* ============================================================================
 * GPU Launch Helpers, Runners, and Self-Test Suite
 * ============================================================================ */

static void get_launch_dims(int sm_mult, u32 *out_grid, u32 *out_block) {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    *out_block = 256u;
    *out_grid = (u32)(prop.multiProcessorCount * sm_mult);
}

static void print_gpu_info(void) {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    printf("gpu device=%d name=\"%s\" cc=%d.%d sms=%d mem_mib=%.0f\n",
           dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           (double)prop.totalGlobalMem / (1024.0 * 1024.0));
}

static u32 gpu_collect_w25_range(const SfsR40Params *sp, u32 start_val, u64 count,
                                 u32 *h_out, u32 max_out, double *out_ms) {
    u32 *d_out = NULL, *d_cnt = NULL;
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)max_out * sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_cnt, sizeof(u32)));
    CUDA_CHECK(cudaMemset(d_cnt, 0, sizeof(u32)));

    u32 grid = 0u, block = 0u;
    get_launch_dims(16, &grid, &block);

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));
    kernel_collect_w25<<<grid, block>>>(*sp, start_val, count, d_out, d_cnt, max_out);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    if (out_ms) *out_ms = (double)ms;
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));

    u32 found = 0u;
    CUDA_CHECK(cudaMemcpy(&found, d_cnt, sizeof(u32), cudaMemcpyDeviceToHost));
    u32 stored = (found < max_out) ? found : max_out;
    if (stored > 0u) {
        CUDA_CHECK(cudaMemcpy(h_out, d_out, (size_t)stored * sizeof(u32), cudaMemcpyDeviceToHost));
        qsort(h_out, stored, sizeof(u32), cmp_u32);
    }
    cudaFree(d_out);
    cudaFree(d_cnt);
    return found;
}

static u32 gpu_collect_f15_range(u32 dW15, u32 tgt_s1_15, u32 start_val, u64 count,
                                 u32 *h_out, u32 max_out, double *out_ms) {
    u32 *d_out = NULL, *d_cnt = NULL;
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)max_out * sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_cnt, sizeof(u32)));
    CUDA_CHECK(cudaMemset(d_cnt, 0, sizeof(u32)));

    u32 grid = 0u, block = 0u;
    get_launch_dims(16, &grid, &block);

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));
    kernel_collect_f15<<<grid, block>>>(dW15, tgt_s1_15, start_val, count, d_out, d_cnt, max_out);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    if (out_ms) *out_ms = (double)ms;
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));

    u32 found = 0u;
    CUDA_CHECK(cudaMemcpy(&found, d_cnt, sizeof(u32), cudaMemcpyDeviceToHost));
    u32 stored = (found < max_out) ? found : max_out;
    if (stored > 0u) {
        CUDA_CHECK(cudaMemcpy(h_out, d_out, (size_t)stored * sizeof(u32), cudaMemcpyDeviceToHost));
        qsort(h_out, stored, sizeof(u32), cmp_u32);
    }
    cudaFree(d_out);
    cudaFree(d_cnt);
    return found;
}

static int run_selftest(u64 seed) {
    printf("=== SELF-TEST (SHA-256/224 KATs + Artifact Replay + Bit-Exact CPU-vs-GPU) ===\n");
    print_gpu_info();

    /* 1. Standard 64-round SHA-256("abc") and SHA-224("abc") KATs */
    {
        u32 msg[16] = {0};
        msg[0] = 0x61626380u;
        msg[15] = 24u;
        u32 d256[8], d224[8];
        host_sha256_compress(H_SHA256_IV, msg, 64, d256);
        host_sha256_compress(H_SHA224_IV, msg, 64, d224);
        static const u32 exp256[8] = {
            0xba7816bfu, 0x8f01cfeau, 0x414140deu, 0x5dae2223u,
            0xb00361a3u, 0x96177a9cu, 0xb410ff61u, 0xf20015adu
        };
        static const u32 exp224[7] = {
            0x23097d22u, 0x3405d822u, 0x8642a477u, 0xbda255b3u,
            0x2aadbce4u, 0xbda0b3f7u, 0xe36c9da7u
        };
        for (int i = 0; i < 8; ++i) {
            if (d256[i] != exp256[i]) {
                fprintf(stderr, "FAIL: SHA-256(\"abc\") mismatch at word %d\n", i);
                return 1;
            }
        }
        for (int i = 0; i < 7; ++i) {
            if (d224[i] != exp224[i]) {
                fprintf(stderr, "FAIL: SHA-224(\"abc\") mismatch at word %d\n", i);
                return 1;
            }
        }
        printf("[PASS] sha256_64_abc & sha224_64_abc vectors\n");
    }

    /* 2. Built-in R40 SHA-224 free-start collision artifact replay */
    {
        if (!host_verify_sha224_fs40(SHA224_BASE_CV_L, SHA224_BASE_CV_R,
                                     SHA224_BASE_M_L, SHA224_BASE_M_R)) {
            fprintf(stderr, "FAIL: SHA-224 R40 base free-start artifact failed replay\n");
            return 1;
        }
        printf("[PASS] sha224_r40_base_fs_artifact_replay (dCV=(0^7,+2^28), dW0=-2^28, S0..S8 & S27..S40 equal)\n");
    }

    /* 3. Built-in R40 Standard-IV S16/S18 merge witness replay */
    {
        u32 ohw = 0u, fhw = 0u, whw38 = 0u, whw39 = 0u, act = 0u;
        if (!host_verify_reset_pair(RESET_BASE_M_L, RESET_BASE_M_R,
                                    &ohw, &fhw, &whw38, &whw39, &act)) {
            fprintf(stderr, "FAIL: R40 S16/S18 base witness failed replay\n");
            return 1;
        }
        if (ohw != 130u || whw38 != 264u) {
            fprintf(stderr, "FAIL: R40 S16/S18 base metrics mismatch ohw=%u(130) whw38=%u(264)\n",
                    ohw, whw38);
            return 1;
        }
        printf("[PASS] r40_s16_s18_base_witness_replay (S16..S18=0, out_hw=%u, ff_hw=%u, W18..38_hw=%u, act=%u)\n",
               ohw, fhw, whw38, act);
    }

    /* 4. Part 1 (SHA-224 R40 SFS Factory): W25 collector + w25inv + f9f10 bit-exact CPU vs GPU */
    {
        SfsR40Params sp;
        build_sfs_r40_params(SFS_MODE_W25INV, &sp);

        const u32 w25_start = sp.w25_L0 - 2097152u;
        const u64 w25_sweep = 4194304ULL;
        u32 *h_w25_gpu = (u32 *)malloc(MAX_W25 * sizeof(u32));
        u32 *h_w25_cpu = (u32 *)malloc(MAX_W25 * sizeof(u32));
        u32 cnt_gpu = gpu_collect_w25_range(&sp, w25_start, w25_sweep, h_w25_gpu, MAX_W25, NULL);
        u32 cnt_cpu = cpu_collect_w25(&sp, w25_start, w25_sweep, h_w25_cpu, MAX_W25);
        if (cnt_gpu != cnt_cpu || cnt_gpu == 0u || cnt_gpu > MAX_W25) {
            fprintf(stderr, "FAIL: W25 collector mismatch gpu=%u cpu=%u\n", cnt_gpu, cnt_cpu);
            return 1;
        }
        for (u32 i = 0; i < cnt_gpu; ++i) {
            if (h_w25_gpu[i] != h_w25_cpu[i]) {
                fprintf(stderr, "FAIL: W25 table mismatch at %u: gpu=%08x cpu=%08x\n",
                        i, h_w25_gpu[i], h_w25_cpu[i]);
                return 1;
            }
        }
        printf("[PASS] sfs_w25_collector_bit_exact (sweep=%" PRIu64 ", valid_w25=%u)\n",
               w25_sweep, cnt_gpu);

        u32 *d_w25 = NULL;
        CUDA_CHECK(cudaMalloc(&d_w25, (size_t)cnt_gpu * sizeof(u32)));
        CUDA_CHECK(cudaMemcpy(d_w25, h_w25_gpu, (size_t)cnt_gpu * sizeof(u32), cudaMemcpyHostToDevice));

        const u32 grid = 32u, block = 128u;
        const u32 max_wits = 8192u;
        unsigned long long *d_counts = NULL;
        SfsR40Witness *d_wits = NULL;
        u32 *d_wit_cnt = NULL;
        SfsBestResult *d_block_best = NULL;
        CUDA_CHECK(cudaMalloc(&d_counts, SFS_CNT_NUM * sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_wits, max_wits * sizeof(SfsR40Witness)));
        CUDA_CHECK(cudaMalloc(&d_wit_cnt, sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_block_best, (size_t)grid * SFS_METRICS * sizeof(SfsBestResult)));

        SfsR40Witness *h_wits_gpu = (SfsR40Witness *)malloc(max_wits * sizeof(SfsR40Witness));
        SfsR40Witness *h_wits_cpu = (SfsR40Witness *)malloc(max_wits * sizeof(SfsR40Witness));
        SfsBestResult *h_bblk = (SfsBestResult *)malloc((size_t)grid * SFS_METRICS * sizeof(SfsBestResult));

        const int modes[2] = {SFS_MODE_W25INV, SFS_MODE_F9F10};
        const u64 m_trials[2] = {65536ULL, 524288ULL};
        for (int mi = 0; mi < 2; ++mi) {
            build_sfs_r40_params(modes[mi], &sp);
            sp.n_w25 = cnt_gpu;
            u64 sseed = seed ^ ((u64)mi * UINT64_C(0x517cc1b727220a95) + 17ULL);

            CUDA_CHECK(cudaMemset(d_counts, 0, SFS_CNT_NUM * sizeof(unsigned long long)));
            CUDA_CHECK(cudaMemset(d_wit_cnt, 0, sizeof(u32)));
            kernel_sfs_r40<<<grid, block>>>(
                sp, d_w25, sseed, m_trials[mi], d_counts, d_wits, d_wit_cnt, max_wits, d_block_best);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());

            unsigned long long h_gpu_cnt[SFS_CNT_NUM];
            u32 gpu_wcnt = 0u;
            CUDA_CHECK(cudaMemcpy(h_gpu_cnt, d_counts, sizeof(h_gpu_cnt), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&gpu_wcnt, d_wit_cnt, sizeof(u32), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_bblk, d_block_best,
                                  (size_t)grid * SFS_METRICS * sizeof(SfsBestResult),
                                  cudaMemcpyDeviceToHost));
            u32 stored = (gpu_wcnt < max_wits) ? gpu_wcnt : max_wits;
            if (stored > 0u) {
                CUDA_CHECK(cudaMemcpy(h_wits_gpu, d_wits, (size_t)stored * sizeof(SfsR40Witness),
                                      cudaMemcpyDeviceToHost));
                qsort(h_wits_gpu, stored, sizeof(SfsR40Witness), cmp_sfs_witness);
            }

            SfsBestResult gpu_best[SFS_METRICS];
            for (int m = 0; m < SFS_METRICS; ++m) {
                gpu_best[m].score = 0xffffffffu;
                gpu_best[m].tid = UINT64_MAX;
                for (u32 b = 0; b < grid; ++b) {
                    const SfsBestResult *c = &h_bblk[(size_t)b * SFS_METRICS + (size_t)m];
                    if (sfs_best_better(c, &gpu_best[m])) gpu_best[m] = *c;
                }
            }

            u64 h_cpu_cnt[SFS_CNT_NUM];
            u32 cpu_wcnt = 0u;
            SfsBestResult cpu_best[SFS_METRICS];
            cpu_sfs_r40_reference(&sp, h_w25_gpu, grid, block, sseed, m_trials[mi],
                                  h_cpu_cnt, h_wits_cpu, &cpu_wcnt, max_wits, cpu_best);

            for (int k = 0; k < SFS_CNT_NUM; ++k) {
                if ((u64)h_gpu_cnt[k] != h_cpu_cnt[k]) {
                    fprintf(stderr, "FAIL: SFS mode=%d count[%d] mismatch gpu=%" PRIu64 " cpu=%" PRIu64 "\n",
                            modes[mi], k, (u64)h_gpu_cnt[k], h_cpu_cnt[k]);
                    return 1;
                }
            }
            if (gpu_wcnt != cpu_wcnt || stored == 0u) {
                fprintf(stderr, "FAIL: SFS mode=%d witness count gpu=%u cpu=%u\n",
                        modes[mi], gpu_wcnt, cpu_wcnt);
                return 1;
            }
            for (int m = 0; m < SFS_METRICS; ++m) {
                if (gpu_best[m].score != cpu_best[m].score ||
                    gpu_best[m].tid != cpu_best[m].tid ||
                    gpu_best[m].iter != cpu_best[m].iter ||
                    memcmp(gpu_best[m].cvL, cpu_best[m].cvL, sizeof(gpu_best[m].cvL)) != 0) {
                    fprintf(stderr, "FAIL: SFS mode=%d best[%d] mismatch!\n", modes[mi], m);
                    return 1;
                }
            }
            for (u32 i = 0; i < stored; ++i) {
                if (h_wits_gpu[i].w9 != h_wits_cpu[i].w9 ||
                    h_wits_gpu[i].w10 != h_wits_cpu[i].w10 ||
                    h_wits_gpu[i].hd256 != h_wits_cpu[i].hd256 ||
                    h_wits_gpu[i].hd224 != h_wits_cpu[i].hd224 ||
                    h_wits_gpu[i].tid != h_wits_cpu[i].tid ||
                    h_wits_gpu[i].iter != h_wits_cpu[i].iter) {
                    fprintf(stderr, "FAIL: SFS witness %u mismatch\n", i);
                    return 1;
                }
                u32 cvL[8], cvR[8], mL[16], mR[16], r256 = 0u, r224 = 0u;
                if (!host_reconstruct_and_verify_sfs_r40(&sp, h_wits_gpu[i].w9, h_wits_gpu[i].w10,
                                                         cvL, cvR, mL, mR, &r256, &r224)) {
                    fprintf(stderr, "FAIL: SFS witness %u failed independent 40-round replay\n", i);
                    return 1;
                }
                if (r256 != h_wits_gpu[i].hd256 || r224 != h_wits_gpu[i].hd224) {
                    fprintf(stderr, "FAIL: SFS witness %u HD mismatch\n", i);
                    return 1;
                }
            }
            printf("[PASS] sfs_r40_bit_exact mode=%-7s trials=%" PRIu64 " hits40=%" PRIu64
                   " verified_wits=%u best_hd256=%u best_hd224=%u cksum=%016" PRIx64 "\n",
                   modes[mi] == SFS_MODE_W25INV ? "w25inv" : "f9f10",
                   m_trials[mi], (u64)h_gpu_cnt[SFS_CNT_HITS40], stored,
                   gpu_best[0].score, gpu_best[1].score, (u64)h_gpu_cnt[SFS_CNT_XOR_CKSUM]);
        }

        free(h_w25_gpu); free(h_w25_cpu);
        free(h_wits_gpu); free(h_wits_cpu); free(h_bblk);
        cudaFree(d_w25); cudaFree(d_counts); cudaFree(d_wits);
        cudaFree(d_wit_cnt); cudaFree(d_block_best);
    }

    /* 5. Part 2 (R40 S16/S18 Reset Explorer): F15 collector + all & lc2 bit-exact CPU vs GPU */
    {
        u32 dW15 = RESET_BASE_M_R[15] - RESET_BASE_M_L[15];
        u32 tgt_s1_15 = small1(RESET_BASE_M_R[15]) - small1(RESET_BASE_M_L[15]);
        u32 f15_start = RESET_BASE_M_L[15] - 1048576u;
        u64 f15_sweep = 4194304ULL;
        u32 *h_f15_gpu = (u32 *)malloc(MAX_F15 * sizeof(u32));
        u32 *h_f15_cpu = (u32 *)malloc(MAX_F15 * sizeof(u32));
        u32 fg = gpu_collect_f15_range(dW15, tgt_s1_15, f15_start, f15_sweep, h_f15_gpu, MAX_F15, NULL);
        u32 fc = cpu_collect_f15_range(dW15, tgt_s1_15, f15_start, f15_sweep, h_f15_cpu, MAX_F15);
        if (fg != fc || fg == 0u || memcmp(h_f15_gpu, h_f15_cpu, fg * sizeof(u32)) != 0) {
            fprintf(stderr, "FAIL: F15 range collector mismatch gpu=%u cpu=%u\n", fg, fc);
            return 1;
        }
        u32 n_f15 = cpu_collect_f15_ball3(RESET_BASE_M_L[15], dW15, tgt_s1_15, h_f15_cpu, MAX_F15);
        printf("[PASS] reset_f15_collector_bit_exact (range_hits=%u, ball3_f15=%u)\n", fg, n_f15);

        u32 *d_f15 = NULL;
        CUDA_CHECK(cudaMalloc(&d_f15, (size_t)n_f15 * sizeof(u32)));
        CUDA_CHECK(cudaMemcpy(d_f15, h_f15_cpu, (size_t)n_f15 * sizeof(u32), cudaMemcpyHostToDevice));

        const u32 grid = 32u, block = 128u;
        unsigned long long *d_counts = NULL;
        ResetBestResult *d_block_best = NULL;
        CUDA_CHECK(cudaMalloc(&d_counts, RST_CNT_NUM * sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_block_best, (size_t)grid * RST_METRICS * sizeof(ResetBestResult)));
        ResetBestResult *h_bblk = (ResetBestResult *)malloc((size_t)grid * RST_METRICS * sizeof(ResetBestResult));

        const int rmodes[2] = {RESET_MODE_ALL, RESET_MODE_LC2};
        const u64 rtrials = 65536ULL;
        for (int mi = 0; mi < 2; ++mi) {
            ResetR40Params rp;
            build_reset_r40_params(RESET_BASE_M_L, RESET_BASE_M_R, rmodes[mi], n_f15, &rp);
            u64 rseed = seed ^ ((u64)mi * UINT64_C(0x9e3779b97f4a7c15) + 99ULL);

            size_t smem = ((size_t)n_f15 + 2u * (size_t)block) * sizeof(u32);
            CUDA_CHECK(cudaMemset(d_counts, 0, RST_CNT_NUM * sizeof(unsigned long long)));
            kernel_reset_r40<<<grid, block, smem>>>(rp, d_f15, rseed, rtrials, d_counts, d_block_best);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());

            unsigned long long h_gpu_cnt[RST_CNT_NUM];
            CUDA_CHECK(cudaMemcpy(h_gpu_cnt, d_counts, sizeof(h_gpu_cnt), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_bblk, d_block_best,
                                  (size_t)grid * RST_METRICS * sizeof(ResetBestResult),
                                  cudaMemcpyDeviceToHost));

            ResetBestResult gpu_best[RST_METRICS];
            for (int m = 0; m < RST_METRICS; ++m) {
                gpu_best[m].score = 0xffffffffu;
                gpu_best[m].tid = UINT64_MAX;
                for (u32 b = 0; b < grid; ++b) {
                    const ResetBestResult *c = &h_bblk[(size_t)b * RST_METRICS + (size_t)m];
                    if (reset_best_better(c, &gpu_best[m])) gpu_best[m] = *c;
                }
            }

            u64 h_cpu_cnt[RST_CNT_NUM];
            ResetBestResult cpu_best[RST_METRICS];
            cpu_reset_r40_reference(&rp, h_f15_cpu, grid, block, rseed, rtrials, h_cpu_cnt, cpu_best);

            for (int k = 0; k < RST_CNT_NUM; ++k) {
                if ((u64)h_gpu_cnt[k] != h_cpu_cnt[k]) {
                    fprintf(stderr, "FAIL: Reset mode=%d count[%d] mismatch gpu=%" PRIu64 " cpu=%" PRIu64 "\n",
                            rmodes[mi], k, (u64)h_gpu_cnt[k], h_cpu_cnt[k]);
                    return 1;
                }
            }
            for (int m = 0; m < RST_METRICS; ++m) {
                if (gpu_best[m].score != cpu_best[m].score ||
                    gpu_best[m].tid != cpu_best[m].tid ||
                    gpu_best[m].iter != cpu_best[m].iter ||
                    gpu_best[m].w14_new != cpu_best[m].w14_new) {
                    fprintf(stderr, "FAIL: Reset mode=%d best[%d] mismatch!\n", rmodes[mi], m);
                    return 1;
                }
                u32 mL[16], mR[16], ohw = 0u, fhw = 0u, whw38 = 0u, whw39 = 0u, act = 0u;
                host_reconstruct_reset_m(&rp, &gpu_best[m], mL, mR);
                if (!host_verify_reset_pair(mL, mR, &ohw, &fhw, &whw38, &whw39, &act)) {
                    fprintf(stderr, "FAIL: Reset mode=%d best[%d] failed 40-round S16..S18 replay!\n",
                            rmodes[mi], m);
                    return 1;
                }
                if (ohw != gpu_best[m].out_hw || fhw != gpu_best[m].ff_hw ||
                    whw38 != gpu_best[m].w18_38_hw || act != gpu_best[m].active_w18_38) {
                    fprintf(stderr, "FAIL: Reset mode=%d best[%d] metric mismatch!\n", rmodes[mi], m);
                    return 1;
                }
                if (rmodes[mi] == RESET_MODE_LC2) {
                    Trail40 tL, tR;
                    host_trace_40(&tL, H_SHA256_IV, mL);
                    host_trace_40(&tR, H_SHA256_IV, mR);
                    for (int r = 19; r <= 22; ++r) {
                        if (tL.w[r] != tR.w[r]) {
                            fprintf(stderr, "FAIL: LC2 mode disturbed W%d\n", r);
                            return 1;
                        }
                    }
                }
            }
            printf("[PASS] reset_r40_bit_exact mode=%-3s trials=%" PRIu64 " branches=%u"
                   " best_out_hw=%u best_ff_hw=%u best_w18_38=%u best_act=%u cksum=%016" PRIx64 "\n",
                   rmodes[mi] == RESET_MODE_ALL ? "all" : "lc2",
                   rtrials, rp.num_branches,
                   gpu_best[0].out_hw, gpu_best[1].ff_hw,
                   gpu_best[2].w18_38_hw, gpu_best[3].active_w18_38,
                   (u64)h_gpu_cnt[RST_CNT_XOR_CKSUM]);
        }

        free(h_f15_gpu); free(h_f15_cpu); free(h_bblk);
        cudaFree(d_f15); cudaFree(d_counts); cudaFree(d_block_best);
    }

    printf("=== SELF-TEST ALL PASSED (BIT-EXACT) ===\n\n");
    return 0;
}

static int run_sfs_factory(int mode, u64 trials, u64 seed, u64 w25_sweep, int max_print) {
    const char *mname = (mode == SFS_MODE_W25INV) ? "w25inv"
                      : (mode == SFS_MODE_F9F10) ? "f9f10" : "freebits";
    printf("=== R40 SHA-224 FREE-START COLLISION FACTORY (mode=%s trials=%" PRIu64 " seed=%" PRIu64 ") ===\n",
           mname, trials, seed);
    print_gpu_info();

    SfsR40Params sp;
    build_sfs_r40_params(mode, &sp);

    u32 *h_w25 = (u32 *)malloc(MAX_W25 * sizeof(u32));
    u32 *d_w25 = NULL;
    double w25_ms = 0.0;
    if (mode == SFS_MODE_W25INV) {
        u32 found = gpu_collect_w25_range(&sp, 0u, w25_sweep, h_w25, MAX_W25, &w25_ms);
        sp.n_w25 = (found < MAX_W25) ? found : MAX_W25;
        if (sp.n_w25 == 0u) {
            fprintf(stderr, "ERROR: no valid W25 found in sweep=%" PRIu64 "\n", w25_sweep);
            free(h_w25);
            return 1;
        }
        CUDA_CHECK(cudaMalloc(&d_w25, (size_t)sp.n_w25 * sizeof(u32)));
        CUDA_CHECK(cudaMemcpy(d_w25, h_w25, (size_t)sp.n_w25 * sizeof(u32), cudaMemcpyHostToDevice));
        printf("w25_table: sweep=%" PRIu64 " found=%u stored=%u (%.2f ms)\n",
               w25_sweep, found, sp.n_w25, w25_ms);
    } else {
        sp.n_w25 = 1u;
        CUDA_CHECK(cudaMalloc(&d_w25, sizeof(u32)));
        CUDA_CHECK(cudaMemset(d_w25, 0, sizeof(u32)));
    }

    u32 grid = 0u, block = 0u;
    get_launch_dims(16, &grid, &block);

    u32 max_wits = (max_print > 0) ? (u32)(max_print < 4096 ? max_print : 4096) : 1u;
    unsigned long long *d_counts = NULL;
    SfsR40Witness *d_wits = NULL;
    u32 *d_wit_cnt = NULL;
    SfsBestResult *d_block_best = NULL;
    CUDA_CHECK(cudaMalloc(&d_counts, SFS_CNT_NUM * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_wits, (size_t)max_wits * sizeof(SfsR40Witness)));
    CUDA_CHECK(cudaMalloc(&d_wit_cnt, sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_block_best, (size_t)grid * SFS_METRICS * sizeof(SfsBestResult)));
    CUDA_CHECK(cudaMemset(d_counts, 0, SFS_CNT_NUM * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(d_wit_cnt, 0, sizeof(u32)));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));
    kernel_sfs_r40<<<grid, block>>>(
        sp, d_w25, seed, trials, d_counts, d_wits, d_wit_cnt, max_wits, d_block_best);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    double gpu_sec = (double)ms * 1e-3;
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));

    unsigned long long h_cnt[SFS_CNT_NUM];
    u32 wit_cnt = 0u;
    CUDA_CHECK(cudaMemcpy(h_cnt, d_counts, sizeof(h_cnt), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&wit_cnt, d_wit_cnt, sizeof(u32), cudaMemcpyDeviceToHost));

    SfsBestResult *h_bblk = (SfsBestResult *)malloc((size_t)grid * SFS_METRICS * sizeof(SfsBestResult));
    CUDA_CHECK(cudaMemcpy(h_bblk, d_block_best,
                          (size_t)grid * SFS_METRICS * sizeof(SfsBestResult),
                          cudaMemcpyDeviceToHost));
    SfsBestResult best[SFS_METRICS];
    for (int m = 0; m < SFS_METRICS; ++m) {
        best[m].score = 0xffffffffu;
        best[m].tid = UINT64_MAX;
        for (u32 b = 0; b < grid; ++b) {
            const SfsBestResult *c = &h_bblk[(size_t)b * SFS_METRICS + (size_t)m];
            if (sfs_best_better(c, &best[m])) best[m] = *c;
        }
    }

    u32 stored = (wit_cnt < max_wits) ? wit_cnt : max_wits;
    SfsR40Witness *h_wits = (SfsR40Witness *)malloc((stored ? stored : 1u) * sizeof(SfsR40Witness));
    if (stored > 0u) {
        CUDA_CHECK(cudaMemcpy(h_wits, d_wits, (size_t)stored * sizeof(SfsR40Witness), cudaMemcpyDeviceToHost));
        qsort(h_wits, stored, sizeof(SfsR40Witness), cmp_sfs_witness);
    }

    u64 hits = (u64)h_cnt[SFS_CNT_HITS40];
    double rate_trials = gpu_sec > 0.0 ? (double)trials / gpu_sec : 0.0;
    double rate_cols = gpu_sec > 0.0 ? (double)hits / gpu_sec : 0.0;
    printf("SFS_R40_SUMMARY mode=%s trials=%" PRIu64 " g1=%" PRIu64 " g2=%" PRIu64
           " g3=%" PRIu64 " verified_hits40=%" PRIu64 " hit_rate=%.4f%%\n",
           mname, trials, (u64)h_cnt[SFS_CNT_G1], (u64)h_cnt[SFS_CNT_G2],
           (u64)h_cnt[SFS_CNT_G3], hits, 100.0 * (double)hits / (double)trials);
    printf("  gpu_kernel_sec=%.4f trial_rate=%.2f M/s collisions_per_sec=%.2f M/s (%.0f/s)\n",
           gpu_sec, rate_trials / 1e6, rate_cols / 1e6, rate_cols);

    const char *blabels[SFS_METRICS] = {"closest_cvL_256bit", "closest_cvL_224bit"};
    for (int m = 0; m < SFS_METRICS; ++m) {
        if (best[m].score == 0xffffffffu) continue;
        u32 cvL[8], cvR[8], mL[16], mR[16], r256 = 0u, r224 = 0u;
        if (!host_reconstruct_and_verify_sfs_r40(&sp, best[m].w9, best[m].w10,
                                                 cvL, cvR, mL, mR, &r256, &r224)) {
            fprintf(stderr, "ERROR: SFS best[%d] failed host 40-round SHA-224 verification!\n", m);
            return 1;
        }
        printf("  [%s] verify40=PASS hd256=%u/256 hd224=%u/224 w9=%08x w10=%08x w25=%08x\n",
               blabels[m], r256, r224, best[m].w9, best[m].w10, best[m].w25);
        printf("    cvL=");
        for (int i = 0; i < 8; ++i) printf("%s%08x", i ? " " : "", cvL[i]);
        printf("\n    cvR=");
        for (int i = 0; i < 8; ++i) printf("%s%08x", i ? " " : "", cvR[i]);
        printf("\n    mL =");
        for (int i = 0; i < 16; ++i) printf("%s%08x", i ? " " : "", mL[i]);
        printf("\n    mR =");
        for (int i = 0; i < 16; ++i) printf("%s%08x", i ? " " : "", mR[i]);
        printf("\n");
    }

    u32 to_print = ((u32)max_print < stored) ? (u32)max_print : stored;
    for (u32 i = 0; i < to_print; ++i) {
        u32 cvL[8], cvR[8], mL[16], mR[16], r256 = 0u, r224 = 0u;
        if (!host_reconstruct_and_verify_sfs_r40(&sp, h_wits[i].w9, h_wits[i].w10,
                                                 cvL, cvR, mL, mR, &r256, &r224)) {
            fprintf(stderr, "ERROR: witness %u failed 40-round replay!\n", i);
            return 1;
        }
        printf("  sample[%u] verify40=PASS steps9_24=LOCKED w9=%08x w10=%08x hd256=%u hd224=%u\n",
               i, h_wits[i].w9, h_wits[i].w10, r256, r224);
    }
    printf("\n");

    free(h_w25); free(h_bblk); free(h_wits);
    cudaFree(d_w25); cudaFree(d_counts); cudaFree(d_wits);
    cudaFree(d_wit_cnt); cudaFree(d_block_best);
    return 0;
}

static int run_reset_explorer(const char *witness_path, int mode, u64 trials, u64 seed, u64 f15_sweep) {
    u32 base_mL[16], base_mR[16];
    if (witness_path) {
        if (!load_witness_json(witness_path, base_mL, base_mR)) {
            fprintf(stderr, "ERROR: failed to load witness JSON: %s\n", witness_path);
            return 2;
        }
    } else {
        memcpy(base_mL, RESET_BASE_M_L, sizeof(base_mL));
        memcpy(base_mR, RESET_BASE_M_R, sizeof(base_mR));
    }

    u32 base_ohw = 0u, base_fhw = 0u, base_whw38 = 0u, base_whw39 = 0u, base_act = 0u;
    if (!host_verify_reset_pair(base_mL, base_mR, &base_ohw, &base_fhw,
                                &base_whw38, &base_whw39, &base_act)) {
        fprintf(stderr, "ERROR: input witness does not satisfy R40 S16..S18 Standard-IV reset!\n");
        return 1;
    }

    const char *mname = (mode == RESET_MODE_LC2) ? "lc2" : "all";
    printf("=== R40 STANDARD-IV S16/S18 RESET EXPLORER (mode=%s trials=%" PRIu64 " seed=%" PRIu64 ") ===\n",
           mname, trials, seed);
    print_gpu_info();
    printf("baseline: out_hw=%u ff_hw=%u W18..38_hw=%u W18..39_hw=%u active_W18..38=%u\n",
           base_ohw, base_fhw, base_whw38, base_whw39, base_act);

    u32 dW15 = base_mR[15] - base_mL[15];
    u32 tgt_s1_15 = small1(base_mR[15]) - small1(base_mL[15]);
    u32 *h_f15 = (u32 *)malloc(MAX_F15 * sizeof(u32));
    double f15_ms = 0.0;
    u32 found_f15 = gpu_collect_f15_range(dW15, tgt_s1_15, 0u, f15_sweep, h_f15, MAX_F15, &f15_ms);
    u32 n_f15 = (found_f15 < MAX_F15) ? found_f15 : MAX_F15;
    if (n_f15 == 0u) {
        n_f15 = cpu_collect_f15_ball3(base_mL[15], dW15, tgt_s1_15, h_f15, MAX_F15);
    }

    ResetR40Params rp;
    build_reset_r40_params(base_mL, base_mR, mode, n_f15, &rp);
    printf("neutral_space: e10_branches=%u e12_bits=%u e13_bits=%u w14=%s f15_sols=%u (sweep=%" PRIu64 ", %.2f ms)\n",
           rp.num_branches, popcnt32(rp.e12_free_mask), popcnt32(rp.e13_free_mask),
           mode == RESET_MODE_LC2 ? "F18_quiet_prefix" : "full_32bit",
           n_f15, f15_sweep, f15_ms);

    u32 *d_f15 = NULL;
    CUDA_CHECK(cudaMalloc(&d_f15, (size_t)n_f15 * sizeof(u32)));
    CUDA_CHECK(cudaMemcpy(d_f15, h_f15, (size_t)n_f15 * sizeof(u32), cudaMemcpyHostToDevice));

    u32 grid = 0u, block = 0u;
    get_launch_dims(16, &grid, &block);

    unsigned long long *d_counts = NULL;
    ResetBestResult *d_block_best = NULL;
    CUDA_CHECK(cudaMalloc(&d_counts, RST_CNT_NUM * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_block_best, (size_t)grid * RST_METRICS * sizeof(ResetBestResult)));
    CUDA_CHECK(cudaMemset(d_counts, 0, RST_CNT_NUM * sizeof(unsigned long long)));

    size_t smem = ((size_t)n_f15 + 2u * (size_t)block) * sizeof(u32);
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));
    kernel_reset_r40<<<grid, block, smem>>>(rp, d_f15, seed, trials, d_counts, d_block_best);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    double gpu_sec = (double)ms * 1e-3;
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));

    unsigned long long h_cnt[RST_CNT_NUM];
    CUDA_CHECK(cudaMemcpy(h_cnt, d_counts, sizeof(h_cnt), cudaMemcpyDeviceToHost));
    ResetBestResult *h_bblk = (ResetBestResult *)malloc((size_t)grid * RST_METRICS * sizeof(ResetBestResult));
    CUDA_CHECK(cudaMemcpy(h_bblk, d_block_best,
                          (size_t)grid * RST_METRICS * sizeof(ResetBestResult),
                          cudaMemcpyDeviceToHost));

    ResetBestResult best[RST_METRICS];
    for (int m = 0; m < RST_METRICS; ++m) {
        best[m].score = 0xffffffffu;
        best[m].tid = UINT64_MAX;
        for (u32 b = 0; b < grid; ++b) {
            const ResetBestResult *c = &h_bblk[(size_t)b * RST_METRICS + (size_t)m];
            if (reset_best_better(c, &best[m])) best[m] = *c;
        }
    }

    double rate = gpu_sec > 0.0 ? (double)trials / gpu_sec : 0.0;
    printf("RESET_R40_SUMMARY mode=%s trials=%" PRIu64 " out<=80=%" PRIu64
           " W18..38<=220=%" PRIu64 " W18..38<=192=%" PRIu64 " act<=12=%" PRIu64 "\n",
           mname, trials,
           (u64)h_cnt[RST_CNT_OUT_LE80], (u64)h_cnt[RST_CNT_W_LE220],
           (u64)h_cnt[RST_CNT_W_LE192], (u64)h_cnt[RST_CNT_ACT_LE12]);
    printf("  gpu_kernel_sec=%.4f gpu_throughput=%.2f M_traj/sec (%.3f B/s)\n",
           gpu_sec, rate / 1e6, rate / 1e9);

    const char *rlabels[RST_METRICS] = {
        "min_out_hw", "min_feedfwd_hw", "min_W18_38_hw", "sparsest_LC2"
    };
    for (int m = 0; m < RST_METRICS; ++m) {
        u32 mL[16], mR[16], ohw = 0u, fhw = 0u, whw38 = 0u, whw39 = 0u, act = 0u;
        host_reconstruct_reset_m(&rp, &best[m], mL, mR);
        if (!host_verify_reset_pair(mL, mR, &ohw, &fhw, &whw38, &whw39, &act)) {
            fprintf(stderr, "ERROR: reset best[%d] failed host S16..S18 verification!\n", m);
            return 1;
        }
        Trail40 tL, tR;
        host_trace_40(&tL, H_SHA256_IV, mL);
        host_trace_40(&tR, H_SHA256_IV, mR);
        printf("  [%s] verify_S16_18=PASS out_hw=%u ff_hw=%u W18..38_hw=%u W18..39_hw=%u act=%u active=[",
               rlabels[m], ohw, fhw, whw38, whw39, act);
        int first = 1;
        for (int r = 18; r <= 38; ++r) {
            if (tL.w[r] != tR.w[r]) {
                printf("%s%d", first ? "" : ",", r);
                first = 0;
            }
        }
        printf("]\n    mL=");
        for (int i = 0; i < 16; ++i) printf("%s%08x", i ? " " : "", mL[i]);
        printf("\n    mR=");
        for (int i = 0; i < 16; ++i) printf("%s%08x", i ? " " : "", mR[i]);
        printf("\n");
    }
    printf("\n");

    free(h_f15); free(h_bblk);
    cudaFree(d_f15); cudaFree(d_counts); cudaFree(d_block_best);
    return 0;
}

static void print_usage(const char *prog) {
    printf("Usage: %s [MODE] [OPTIONS]\n"
           "Modes (default: runs --selftest + quick --sfs + quick --reset):\n"
           "  --selftest                   CPU-vs-GPU bit-exact + KAT + replay verification\n"
           "  --sfs                        40-step SHA-224 Free-Start Collision Factory\n"
           "  --reset                      R40 Standard-IV S16/S18 Local-Collision Reset Explorer\n"
           "  --all                        Run --selftest, --sfs, and --reset\n"
           "Options:\n"
           "  --trials N                   GPU trials per kernel (default: 50000000)\n"
           "  --seed S                     64-bit PRNG seed (default: 2026120540)\n"
           "  --sfs-mode w25inv|f9f10|freebits   SHA-224 SFS sampling mode (default: w25inv)\n"
           "  --w25-sweep N                W25 table sweep range up to 2^32 (default: 4294967296)\n"
           "  --max-print K                Sampled SFS collisions to print (default: 5)\n"
           "  --reset-mode all|lc2         Reset explorer neutral space (default: all)\n"
           "  --f15-sweep N                F15 table sweep range up to 2^32 (default: 4294967296)\n"
           "  --witness PATH               Optional r40_s16_merge_witness.json path\n",
           prog);
}

int main(int argc, char **argv) {
    int do_selftest = 0, do_sfs = 0, do_reset = 0;
    u64 trials = 0ULL;
    u64 seed = UINT64_C(2026120540);
    int sfs_mode = SFS_MODE_W25INV;
    u64 w25_sweep = UINT64_C(4294967296);
    int max_print = 5;
    int reset_mode = RESET_MODE_ALL;
    u64 f15_sweep = UINT64_C(4294967296);
    const char *witness_path = NULL;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (strcmp(argv[i], "--selftest") == 0) {
            do_selftest = 1;
        } else if (strcmp(argv[i], "--sfs") == 0) {
            do_sfs = 1;
        } else if (strcmp(argv[i], "--reset") == 0) {
            do_reset = 1;
        } else if (strcmp(argv[i], "--all") == 0) {
            do_selftest = 1; do_sfs = 1; do_reset = 1;
        } else if (strcmp(argv[i], "--trials") == 0 && i + 1 < argc) {
            trials = strtoull(argv[++i], NULL, 0);
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            seed = strtoull(argv[++i], NULL, 0);
        } else if (strcmp(argv[i], "--sfs-mode") == 0 && i + 1 < argc) {
            const char *m = argv[++i];
            if (strcmp(m, "w25inv") == 0) sfs_mode = SFS_MODE_W25INV;
            else if (strcmp(m, "f9f10") == 0) sfs_mode = SFS_MODE_F9F10;
            else if (strcmp(m, "freebits") == 0) sfs_mode = SFS_MODE_FREEBITS;
            else { fprintf(stderr, "unknown --sfs-mode: %s\n", m); return 2; }
        } else if (strcmp(argv[i], "--w25-sweep") == 0 && i + 1 < argc) {
            w25_sweep = strtoull(argv[++i], NULL, 0);
        } else if (strcmp(argv[i], "--max-print") == 0 && i + 1 < argc) {
            max_print = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--reset-mode") == 0 && i + 1 < argc) {
            const char *m = argv[++i];
            if (strcmp(m, "all") == 0) reset_mode = RESET_MODE_ALL;
            else if (strcmp(m, "lc2") == 0) reset_mode = RESET_MODE_LC2;
            else { fprintf(stderr, "unknown --reset-mode: %s\n", m); return 2; }
        } else if (strcmp(argv[i], "--f15-sweep") == 0 && i + 1 < argc) {
            f15_sweep = strtoull(argv[++i], NULL, 0);
        } else if (strcmp(argv[i], "--witness") == 0 && i + 1 < argc) {
            witness_path = argv[++i];
        } else {
            fprintf(stderr, "unknown argument: %s\n", argv[i]);
            print_usage(argv[0]);
            return 2;
        }
    }

    if (!do_selftest && !do_sfs && !do_reset) {
        do_selftest = 1;
        do_sfs = 1;
        do_reset = 1;
    }

    if (do_selftest) {
        if (run_selftest(seed) != 0) return 1;
    }
    if (do_sfs) {
        u64 sfs_trials = trials ? trials : 50000000ULL;
        if (run_sfs_factory(sfs_mode, sfs_trials, seed, w25_sweep, max_print) != 0) return 1;
    }
    if (do_reset) {
        u64 rst_trials = trials ? trials : 50000000ULL;
        if (run_reset_explorer(witness_path, reset_mode, rst_trials, seed, f15_sweep) != 0) return 1;
    }
    return 0;
}
