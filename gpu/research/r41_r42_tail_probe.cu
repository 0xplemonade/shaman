// r41_r42_tail_probe.cu
//
// Verified C/CUDA tail-survival & SFS-neutral-bit probe tool for lifted post-R40
// SHA-256 message-schedule differentials (R=41..42 lifted trails).
//
// Target lifted trails:
//   1. sfs_open_f4_t12_r42  (R=42 SFS,    W=166, tail=1,  qt=14, support=[4..18, 27])
//   2. std_pin_r41_nin7     (R=41 Std-IV, W=125, tail=6,  qt=11, support=[8..13, 15..17, 20, 26, 28, 29])
//      (+ optional comparison variants std_pin_r41_nin7_w110 [tail=18] and r41_nin7_push60 [tail=14])
//   3. sfs_t23shift_r41     (R=41 SFS,    W=89,  tail=16, qt=12, support=[0, 1, 10..14, 18, 19, 26, 28])
//   4. s16_t8_r42           (R=42 Std-IV, W=141, tail=11, qt=12, support=[7..10, 12..15, 19, 20, 27, 29])
//
// Compile examples (CUDA 12.8+, clean for Pascal sm_61, Ada/L4 sm_89, Blackwell sm_120):
//   nvcc -O3 -std=c++17 -arch=sm_61  gpu/research/r41_r42_tail_probe.cu -o r41_r42_tail_probe_sm61
//   nvcc -O3 -std=c++17 -arch=sm_89  gpu/research/r41_r42_tail_probe.cu -o r41_r42_tail_probe_sm89
//   nvcc -O3 -std=c++17 -arch=sm_120 gpu/research/r41_r42_tail_probe.cu -o r41_r42_tail_probe_sm120
//
// Usage:
//   ./r41_r42_tail_probe                 (runs --selftest + full Probe 1, 2, 3)
//   ./r41_r42_tail_probe --selftest      (CPU replay + bit-exact CPU-vs-GPU parity verification)
//   ./r41_r42_tail_probe --probe-words   (Probe 1: message-word & window quiet-tail survival)
//   ./r41_r42_tail_probe --probe-sfs     (Probe 2: SFS backward-inversion neighborhood & compression tail)
//   ./r41_r42_tail_probe --all-lifts     (Include extra r41_nin7 comparison lifts)
//   ./r41_r42_tail_probe --trials N      (Deep-probe GPU trials per word/window; default 4194304)
//   ./r41_r42_tail_probe --sweep N       (Sweep GPU trials per (s,k,mode); default 65536)
//   ./r41_r42_tail_probe --seed S        (64-bit RNG seed; default 20261205)
//   ./r41_r42_tail_probe --help          (Show usage)

#include <cuda_runtime.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef uint32_t u32;
typedef uint64_t u64;

#define MAX_R 48
#define NUM_PRIMARY_LIFTS 4
#define NUM_TOTAL_LIFTS 6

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

__host__ __device__ static __forceinline__ int popcnt32(u32 x) {
#ifdef __CUDA_ARCH__
    return __popc(x);
#else
    return __builtin_popcount(x);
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

__constant__ u32 D_K[64] = {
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

static const u32 H_IV[8] = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
};

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* ---- Deterministic host+device PRNG (splitmix64 + xoshiro128++) ---- */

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

/* ---- Warp reductions (sm_61+ compatible) ---- */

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

__device__ static __forceinline__ u32 warp_reduce_min_u32(u32 val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        u32 other = __shfl_down_sync(0xffffffffu, val, offset);
        if (other < val) val = other;
    }
    return val;
}

/* ---- Built-in Lifted Schedules from verified_lifts_manifest.json ---- */

typedef struct {
    const char *name;
    const char *manifest_name;
    const char *category;
    int R;
    int expected_w;
    int expected_first;
    int expected_last;
    int expected_qt;
    int expected_total_W;
    int expected_tail_W;
    u32 left16[16];
    u32 right16[16];
} LiftSpec;

static const LiftSpec LIFTS[NUM_TOTAL_LIFTS] = {
    {
        "sfs_open_f4_t12_r42",
        "lift_sfs_open_f4_t12_r42",
        "R42 SFS (tail=1, qt=14)",
        42, 16, 4, 27, 14, 166, 1,
        {0xccd57cf3u, 0x3512f244u, 0x6de9f3fdu, 0x5b3db35eu,
         0xbb06f02fu, 0xc50a286au, 0x5db750f4u, 0x1117e727u,
         0x9767e7a5u, 0x63cd1309u, 0xe21130b8u, 0x01047453u,
         0x95df8246u, 0x2a0e398du, 0xb3914ef6u, 0xd42d7c67u},
        {0xccd57cf3u, 0x3512f244u, 0x6de9f3fdu, 0x5b3db35eu,
         0xbc069c6eu, 0xbc5ffd6au, 0x78b770f4u, 0xd153a306u,
         0x293d821du, 0xd7cb2f8cu, 0xcbe6fb04u, 0xffa645afu,
         0xbc0d6866u, 0x32965dfdu, 0xb7916ef6u, 0x6fad0c64u},
    },
    {
        "std_pin_r41_nin7",
        "lift_r41_nin7_tailmin",
        "R41 Std-IV (tail=6, qt=11)",
        41, 13, 8, 29, 11, 125, 6,
        {0x91854ef9u, 0x0dd5fa91u, 0x00f687eau, 0x231a371au,
         0x87e776c9u, 0x28511af2u, 0x16ad88b5u, 0x45b6268cu,
         0xe1a6115bu, 0xa6001bb9u, 0x558157ebu, 0x1311de48u,
         0x5a5117afu, 0x1afd661cu, 0xa9a84080u, 0xe71cdcceu},
        {0x91854ef9u, 0x0dd5fa91u, 0x00f687eau, 0x231a371au,
         0x87e776c9u, 0x28511af2u, 0x16ad88b5u, 0x45b6268cu,
         0xce51df9cu, 0x7defe641u, 0x2361cf63u, 0x32a8c097u,
         0x2e50cfa3u, 0x9afd661cu, 0xa9a84080u, 0xe6fd0cceu},
    },
    {
        "sfs_t23shift_r41",
        "lift_sfs_t23shift_r41",
        "R41 SFS (W=89, tail=16, qt=12)",
        41, 11, 0, 28, 12, 89, 16,
        {0x1f0f1eb1u, 0xe97a95bcu, 0xe7b3364du, 0x519c3013u,
         0x12c1f04fu, 0x45c9bc70u, 0x0b245fb9u, 0x79708ea4u,
         0x3247b4dfu, 0xddcb5a77u, 0x5c4acf99u, 0x03d3ff03u,
         0x58ac769bu, 0x597d18d4u, 0xffd43ea7u, 0x674473c4u},
        {0x3f0f1eb0u, 0xed7a95bcu, 0xe7b3364du, 0x519c3013u,
         0x12c1f04fu, 0x45c9bc70u, 0x0b245fb9u, 0x79708ea4u,
         0x3247b4dfu, 0xddcb5a77u, 0x584acf99u, 0x044c0003u,
         0x5029c4b2u, 0x58dd79bfu, 0xda80c2a5u, 0x674473c4u},
    },
    {
        "s16_t8_r42",
        "lift_s16_t8_r42",
        "R42 Std-IV (tail=11, qt=12)",
        42, 12, 7, 29, 12, 141, 11,
        {0x40ef730cu, 0x377b516bu, 0x8bf06658u, 0x3bfa64ebu,
         0xffa54138u, 0x37f84fd0u, 0x0e307956u, 0x313b0e9du,
         0xc8bdd0d0u, 0xb2ddaef4u, 0xe12fdf81u, 0x622da5cdu,
         0xdf42965cu, 0x916fd941u, 0x492372c1u, 0x288972fdu},
        {0x40ef730cu, 0x377b516bu, 0x8bf06658u, 0x3bfa64ebu,
         0xffa54138u, 0x37f84fd0u, 0x0e307956u, 0x01fbafaau,
         0x711daccfu, 0x966ba70bu, 0xd033877fu, 0x622da5cdu,
         0xf03eee5eu, 0x90bf9d51u, 0xee1e790du, 0x430bbf8cu},
    },
    /* Optional comparison lifts from manifest */
    {
        "std_pin_r41_nin7_w110",
        "lift_std_pin_r41_nin7",
        "R41 Std-IV (W=110, tail=18, qt=11)",
        41, 13, 8, 29, 11, 110, 18,
        {0x9536f241u, 0xb36ca27au, 0x6d721801u, 0x404cf44du,
         0xceae695bu, 0x1df3e85bu, 0x151f35f0u, 0x609e7eacu,
         0x207821ffu, 0x3549c7eau, 0xb559d3a1u, 0x75eee7abu,
         0x5b3f3d0du, 0xa3668298u, 0xdfb54fbdu, 0x04fed3dfu},
        {0x9536f241u, 0xb36ca27au, 0x6d721801u, 0x404cf44du,
         0xceae695bu, 0x1df3e85bu, 0x151f35f0u, 0x609e7eacu,
         0x3d7020e7u, 0x658cd94bu, 0xb172d6a9u, 0x36a664cau,
         0xda8de4ffu, 0x23668298u, 0xdfb54fbdu, 0x051e83dfu},
    },
    {
        "r41_nin7_push60",
        "lift_r41_nin7_push60",
        "R41 Std-IV (W=110, tail=14, qt=11)",
        41, 13, 8, 29, 11, 110, 14,
        {0xe59205f0u, 0xcf3de296u, 0x2cc85f30u, 0x769ffbb6u,
         0x25bde1b5u, 0x18040a6du, 0x35637c44u, 0xd3054332u,
         0x18fdb4afu, 0xcaaa5ef7u, 0x070768a3u, 0xa38a83a6u,
         0x497f95adu, 0x65b960c7u, 0x18bd2133u, 0xb13d82fdu},
        {0xe59205f0u, 0xcf3de296u, 0x2cc85f30u, 0x769ffbb6u,
         0x25bde1b5u, 0x18040a6du, 0x35637c44u, 0xd3054332u,
         0xf941b48fu, 0x8cb69f12u, 0x26f620abu, 0x0b547df9u,
         0x8b821dacu, 0xe5b960c7u, 0x18bd2133u, 0xb15d32fdu},
    },
};

/* ---- SHA-256 Schedule & Compression Primitives ---- */

__host__ __device__ static __forceinline__ void sha256_expand_window(
        const u32 win16[16], int s, int R, u32 w[MAX_R]) {
    for (int i = 0; i < 16; ++i) {
        w[s + i] = win16[i];
    }
    for (int r = s - 1; r >= 0; --r) {
        int t = r + 16;
        w[r] = w[t] - small1(w[t - 2]) - w[t - 7] - small0(w[t - 15]);
    }
    for (int r = s + 16; r < R; ++r) {
        w[r] = small1(w[r - 2]) + w[r - 7] + small0(w[r - 15]) + w[r - 16];
    }
}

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
    /* Given state AFTER step r -> recover state BEFORE step r */
    u32 pa = st[1], pb = st[2], pc = st[3];
    u32 pe = st[5], pf = st[6], pg = st[7];
    u32 t2 = big0(pa) + majority(pa, pb, pc);
    u32 t1 = st[0] - t2;
    u32 pd = st[4] - t1;
    u32 ph = t1 - big1(pe) - choose(pe, pf, pg) - k_r - w_r;
    st[0] = pa; st[1] = pb; st[2] = pc; st[3] = pd;
    st[4] = pe; st[5] = pf; st[6] = pg; st[7] = ph;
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

typedef struct {
    const LiftSpec *spec;
    int R;
    int first;
    int last;
    int qt;
    u32 wL0[MAX_R];
    u32 wR0[MAX_R];
    u32 dw_mod0[MAX_R];
    u32 dw_xor0[MAX_R];
    u32 free_s0[MAX_R];
    u32 free_s1[MAX_R];
    int n_free_s0[MAX_R];
    int n_free_s1[MAX_R];
} PreparedLift;

static void prepare_lift(const LiftSpec *spec, PreparedLift *pl) {
    memset(pl, 0, sizeof(*pl));
    pl->spec = spec;
    pl->R = spec->R;
    sha256_expand_window(spec->left16, 0, spec->R, pl->wL0);
    sha256_expand_window(spec->right16, 0, spec->R, pl->wR0);

    int first = -1, last = -1, active_cnt = 0, total_hw = 0, tail_hw = 0;
    for (int r = 0; r < spec->R; ++r) {
        pl->dw_mod0[r] = pl->wR0[r] - pl->wL0[r];
        pl->dw_xor0[r] = pl->wR0[r] ^ pl->wL0[r];
        if (pl->dw_xor0[r] != 0u) {
            if (first < 0) first = r;
            last = r;
            ++active_cnt;
            total_hw += popcnt32(pl->dw_xor0[r]);
        }
        /* Compute 1-bit-flip free masks for s0 and s1 around base (wL0[r], wR0[r]) */
        u32 ds0_base = small0(pl->wR0[r]) - small0(pl->wL0[r]);
        u32 ds1_base = small1(pl->wR0[r]) - small1(pl->wL0[r]);
        u32 fs0 = 0u, fs1 = 0u;
        for (int b = 0; b < 32; ++b) {
            u32 m = UINT32_C(1) << b;
            if ((small0(pl->wR0[r] ^ m) - small0(pl->wL0[r] ^ m)) == ds0_base) {
                fs0 |= m;
            }
            if ((small1(pl->wR0[r] ^ m) - small1(pl->wL0[r] ^ m)) == ds1_base) {
                fs1 |= m;
            }
        }
        pl->free_s0[r] = fs0;
        pl->free_s1[r] = fs1;
        pl->n_free_s0[r] = popcnt32(fs0);
        pl->n_free_s1[r] = popcnt32(fs1);
    }
    for (int r = (last >= 7 ? last - 7 : 0); r <= last; ++r) {
        tail_hw += popcnt32(pl->dw_xor0[r]);
    }
    int qt = spec->R - 1 - last;
    if (active_cnt != spec->expected_w || first != spec->expected_first ||
        last != spec->expected_last || qt != spec->expected_qt ||
        total_hw != spec->expected_total_W || tail_hw != spec->expected_tail_W) {
        fprintf(stderr,
                "FATAL: lift %s replay mismatch: w=%d(%d) first=%d(%d) last=%d(%d) qt=%d(%d) W=%d(%d) tail=%d(%d)\n",
                spec->name, active_cnt, spec->expected_w, first, spec->expected_first,
                last, spec->expected_last, qt, spec->expected_qt,
                total_hw, spec->expected_total_W, tail_hw, spec->expected_tail_W);
        exit(3);
    }
    pl->first = first;
    pl->last = last;
    pl->qt = qt;
}

/* ---- Probe 1: Message-Word & Window Perturbation Survival Kernel ---- */

enum {
    PERTURB_ADD32  = 0,
    PERTURB_XOR32  = 1,
    PERTURB_FREES0 = 2
};

enum {
    WCNT_PRE_QT_MOD  = 0,
    WCNT_PRE_QT_XOR  = 1,
    WCNT_QT_ZERO     = 2,
    WCNT_EXACT_ALL   = 3,
    WCNT_STD_PREFIX  = 4,
    WCNT_STD_ALL     = 5,
    WCNT_SUP_EXACT   = 6,
    WCNT_QT_ACT_SUM  = 7,
    WCNT_QT_HW_SUM   = 8,
    WCNT_XOR_CKSUM   = 9,
    WCNT_NUM         = 10
};

typedef struct {
    int R;
    int first;
    int last;
    int s;
    int j;         /* word index inside window [0..15], so k = s + j */
    int mode;      /* PERTURB_ADD32 / PERTURB_XOR32 / PERTURB_FREES0 */
    u32 free_mask; /* used when mode == PERTURB_FREES0 */
    u32 wL_win[16];
    u32 wR_win[16];
    u32 dw_mod0[MAX_R];
    u32 dw_xor0[MAX_R];
    u32 sup_nonzero[MAX_R];
} WordProbeParams;

static void build_word_probe_params(const PreparedLift *pl, int s, int j, int mode, WordProbeParams *wp) {
    memset(wp, 0, sizeof(*wp));
    wp->R = pl->R;
    wp->first = pl->first;
    wp->last = pl->last;
    wp->s = s;
    wp->j = j;
    wp->mode = mode;
    int k = s + j;
    wp->free_mask = pl->free_s0[k];
    for (int i = 0; i < 16; ++i) {
        wp->wL_win[i] = pl->wL0[s + i];
        wp->wR_win[i] = pl->wR0[s + i];
    }
    for (int r = 0; r < pl->R; ++r) {
        wp->dw_mod0[r] = pl->dw_mod0[r];
        wp->dw_xor0[r] = pl->dw_xor0[r];
        wp->sup_nonzero[r] = (pl->dw_xor0[r] != 0u) ? 1u : 0u;
    }
}

__host__ __device__ static __forceinline__ void eval_word_probe_trial(
        const WordProbeParams *wp,
        u32 rand_delta,
        u64 tid,
        u64 iter,
        u32 *c_pre_mod,
        u32 *c_pre_xor,
        u32 *c_qt_zero,
        u32 *c_exact_all,
        u32 *c_std_prefix,
        u32 *c_std_all,
        u32 *c_sup_exact,
        u64 *sum_qt_act,
        u64 *sum_qt_hw,
        u64 *xor_cksum) {
    u32 winL[16], winR[16];
    for (int i = 0; i < 16; ++i) {
        winL[i] = wp->wL_win[i];
        winR[i] = wp->wR_win[i];
    }
    int j = wp->j;
    if (wp->mode == PERTURB_ADD32) {
        winL[j] += rand_delta;
        winR[j] += rand_delta;
    } else if (wp->mode == PERTURB_XOR32) {
        winL[j] ^= rand_delta;
        winR[j] ^= rand_delta;
    } else {
        u32 dwk = winR[j] - winL[j];
        u32 nl = winL[j] ^ (rand_delta & wp->free_mask);
        winL[j] = nl;
        winR[j] = nl + dwk;
    }

    u32 wL[MAX_R], wR[MAX_R];
    sha256_expand_window(winL, wp->s, wp->R, wL);
    sha256_expand_window(winR, wp->s, wp->R, wR);

    int pre_mod = 1, pre_xor = 1, qt_zero = 1, std_ok = 1, sup_ok = 1;
    u32 qt_act = 0, qt_hw = 0;
    for (int r = 0; r < wp->R; ++r) {
        u32 dx = wL[r] ^ wR[r];
        u32 dm = wR[r] - wL[r];
        if (r < wp->first && dx != 0u) std_ok = 0;
        if (r <= wp->last) {
            if (dm != wp->dw_mod0[r]) pre_mod = 0;
            if (dx != wp->dw_xor0[r]) pre_xor = 0;
        } else {
            if (dx != 0u) {
                qt_zero = 0;
                ++qt_act;
                qt_hw += (u32)popcnt32(dx);
            }
        }
        if (((dx != 0u) ? 1u : 0u) != wp->sup_nonzero[r]) sup_ok = 0;
    }

    if (pre_mod) ++(*c_pre_mod);
    if (pre_xor) ++(*c_pre_xor);
    if (qt_zero) ++(*c_qt_zero);
    if (pre_mod && qt_zero) {
        ++(*c_exact_all);
        *xor_cksum ^= splitmix64(((u64)tid << 32) ^ iter ^ ((u64)rand_delta << 17) ^ wL[wp->R - 1]);
    }
    if (std_ok) ++(*c_std_prefix);
    if (pre_mod && qt_zero && std_ok) ++(*c_std_all);
    if (sup_ok) ++(*c_sup_exact);
    *sum_qt_act += qt_act;
    *sum_qt_hw += qt_hw;
}

__global__ void kernel_word_tail_probe(
        WordProbeParams wp,
        u64 seed,
        u64 total_trials,
        unsigned long long *d_counts) {
    u64 tid = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    u64 nthreads = (u64)gridDim.x * (u64)blockDim.x;
    u64 base_iters = total_trials / nthreads;
    u64 rem = total_trials % nthreads;
    u64 my_iters = base_iters + (tid < rem ? 1ULL : 0ULL);

    Rng128 rng;
    rng128_seed(&rng, seed, tid);

    u32 c_pre_mod = 0, c_pre_xor = 0, c_qt_zero = 0, c_exact_all = 0;
    u32 c_std_prefix = 0, c_std_all = 0, c_sup_exact = 0;
    u64 sum_qt_act = 0, sum_qt_hw = 0, xor_cksum = 0;

    for (u64 it = 0; it < my_iters; ++it) {
        u32 d = rng128_next(&rng);
        eval_word_probe_trial(&wp, d, tid, it,
                              &c_pre_mod, &c_pre_xor, &c_qt_zero, &c_exact_all,
                              &c_std_prefix, &c_std_all, &c_sup_exact,
                              &sum_qt_act, &sum_qt_hw, &xor_cksum);
    }

    u64 r0 = warp_reduce_sum_u64((u64)c_pre_mod);
    u64 r1 = warp_reduce_sum_u64((u64)c_pre_xor);
    u64 r2 = warp_reduce_sum_u64((u64)c_qt_zero);
    u64 r3 = warp_reduce_sum_u64((u64)c_exact_all);
    u64 r4 = warp_reduce_sum_u64((u64)c_std_prefix);
    u64 r5 = warp_reduce_sum_u64((u64)c_std_all);
    u64 r6 = warp_reduce_sum_u64((u64)c_sup_exact);
    u64 r7 = warp_reduce_sum_u64(sum_qt_act);
    u64 r8 = warp_reduce_sum_u64(sum_qt_hw);
    u64 r9 = warp_reduce_xor_u64(xor_cksum);

    if ((threadIdx.x & 31u) == 0u) {
        if (r0) atomicAdd(&d_counts[WCNT_PRE_QT_MOD], (unsigned long long)r0);
        if (r1) atomicAdd(&d_counts[WCNT_PRE_QT_XOR], (unsigned long long)r1);
        if (r2) atomicAdd(&d_counts[WCNT_QT_ZERO],    (unsigned long long)r2);
        if (r3) atomicAdd(&d_counts[WCNT_EXACT_ALL],  (unsigned long long)r3);
        if (r4) atomicAdd(&d_counts[WCNT_STD_PREFIX], (unsigned long long)r4);
        if (r5) atomicAdd(&d_counts[WCNT_STD_ALL],    (unsigned long long)r5);
        if (r6) atomicAdd(&d_counts[WCNT_SUP_EXACT],  (unsigned long long)r6);
        if (r7) atomicAdd(&d_counts[WCNT_QT_ACT_SUM], (unsigned long long)r7);
        if (r8) atomicAdd(&d_counts[WCNT_QT_HW_SUM],  (unsigned long long)r8);
        if (r9) atomicXor(&d_counts[WCNT_XOR_CKSUM],  (unsigned long long)r9);
    }
}

static void cpu_word_tail_probe(
        const WordProbeParams *wp,
        u32 grid, u32 block,
        u64 seed, u64 total_trials,
        u64 out[WCNT_NUM]) {
    memset(out, 0, sizeof(u64) * WCNT_NUM);
    u64 nthreads = (u64)grid * (u64)block;
    u64 base_iters = total_trials / nthreads;
    u64 rem = total_trials % nthreads;

    for (u64 tid = 0; tid < nthreads; ++tid) {
        u64 my_iters = base_iters + (tid < rem ? 1ULL : 0ULL);
        Rng128 rng;
        rng128_seed(&rng, seed, tid);
        u32 c_pre_mod = 0, c_pre_xor = 0, c_qt_zero = 0, c_exact_all = 0;
        u32 c_std_prefix = 0, c_std_all = 0, c_sup_exact = 0;
        u64 sum_qt_act = 0, sum_qt_hw = 0, xor_cksum = 0;
        for (u64 it = 0; it < my_iters; ++it) {
            u32 d = rng128_next(&rng);
            eval_word_probe_trial(wp, d, tid, it,
                                  &c_pre_mod, &c_pre_xor, &c_qt_zero, &c_exact_all,
                                  &c_std_prefix, &c_std_all, &c_sup_exact,
                                  &sum_qt_act, &sum_qt_hw, &xor_cksum);
        }
        out[WCNT_PRE_QT_MOD] += c_pre_mod;
        out[WCNT_PRE_QT_XOR] += c_pre_xor;
        out[WCNT_QT_ZERO]    += c_qt_zero;
        out[WCNT_EXACT_ALL]  += c_exact_all;
        out[WCNT_STD_PREFIX] += c_std_prefix;
        out[WCNT_STD_ALL]    += c_std_all;
        out[WCNT_SUP_EXACT]  += c_sup_exact;
        out[WCNT_QT_ACT_SUM] += sum_qt_act;
        out[WCNT_QT_HW_SUM]  += sum_qt_hw;
        out[WCNT_XOR_CKSUM]  ^= xor_cksum;
    }
}

/* ---- Probe 2: SFS Backward-Inversion Neighborhood & Compression Kernel ---- */

enum {
    SCNT_S0_OK       = 0,
    SCNT_PRE_QT_MOD  = 1,
    SCNT_QT_ZERO     = 2,
    SCNT_EXACT_ALL   = 3,
    SCNT_CV_EQUAL    = 4,
    SCNT_LOCK_OK     = 5,
    SCNT_SFS_VALID   = 6,
    SCNT_COLLISION_R = 7,
    SCNT_MIN_END_HW  = 8,
    SCNT_XOR_CKSUM   = 9,
    SCNT_NUM         = 10
};

typedef struct {
    int R;
    int first;
    int last;
    int s;          /* window start >= 4 for SFS CV inversion, or 0 for direct W[0..15] */
    int pair_mode;  /* 0: perturb (W_s, W_{s+1}) inside free_s0; 1: perturb single W_{s+j_off} */
    int j_off;      /* offset inside [0..15] when pair_mode == 1 */
    int use_free;   /* 1: mask with free_s0; 0: full 32-bit delta */
    u32 free_a;
    u32 free_b;
    u32 ds0_a_tgt;
    u32 ds0_b_tgt;
    u32 base_cv[8];
    u32 stL_s_minus_1[8]; /* state AFTER step s-1 on base L */
    u32 stR_s_minus_1[8]; /* state AFTER step s-1 on base R */
    u32 stL_s15[8];       /* state AFTER step s+15 on base L (for lock verification) */
    u32 stR_s15[8];       /* state AFTER step s+15 on base R (for lock verification) */
    u32 wL_win[16];
    u32 wR_win[16];
    u32 dw_mod0[MAX_R];
} SfsProbeParams;

static void build_sfs_probe_params(
        const PreparedLift *pl,
        const u32 base_cv[8],
        int s,
        int pair_mode,
        int j_off,
        int use_free,
        SfsProbeParams *sp) {
    memset(sp, 0, sizeof(*sp));
    sp->R = pl->R;
    sp->first = pl->first;
    sp->last = pl->last;
    sp->s = s;
    sp->pair_mode = pair_mode;
    sp->j_off = j_off;
    sp->use_free = use_free;

    int ka = (pair_mode == 0) ? s : (s + j_off);
    int kb = (pair_mode == 0) ? (s + 1) : (s + j_off);
    sp->free_a = pl->free_s0[ka];
    sp->free_b = pl->free_s0[kb];
    sp->ds0_a_tgt = small0(pl->wR0[ka]) - small0(pl->wL0[ka]);
    sp->ds0_b_tgt = small0(pl->wR0[kb]) - small0(pl->wL0[kb]);

    for (int i = 0; i < 8; ++i) sp->base_cv[i] = base_cv[i];
    u32 stL[8], stR[8];
    for (int i = 0; i < 8; ++i) {
        stL[i] = base_cv[i];
        stR[i] = base_cv[i];
    }
    for (int r = 0; r < s; ++r) {
        sha256_step(stL, pl->wL0[r], H_K[r]);
        sha256_step(stR, pl->wR0[r], H_K[r]);
    }
    for (int i = 0; i < 8; ++i) {
        sp->stL_s_minus_1[i] = stL[i];
        sp->stR_s_minus_1[i] = stR[i];
    }
    for (int r = s; r < s + 16; ++r) {
        sha256_step(stL, pl->wL0[r], H_K[r]);
        sha256_step(stR, pl->wR0[r], H_K[r]);
    }
    for (int i = 0; i < 8; ++i) {
        sp->stL_s15[i] = stL[i];
        sp->stR_s15[i] = stR[i];
    }
    for (int i = 0; i < 16; ++i) {
        sp->wL_win[i] = pl->wL0[s + i];
        sp->wR_win[i] = pl->wR0[s + i];
    }
    for (int r = 0; r < pl->R; ++r) sp->dw_mod0[r] = pl->dw_mod0[r];
}

/* SFS backward inversion for any s >= 4 when modifying (W[s], W[s+1]) */
__host__ __device__ static __forceinline__ void invert_sfs_lane(
        const u32 st_s_minus_1[8],
        const u32 w[MAX_R],
        int s,
        u32 c_s,
        u32 c_s1,
        const u32 *k_tbl,
        u32 out_cv[8]) {
    u32 st[8];
    for (int i = 0; i < 8; ++i) st[i] = st_s_minus_1[i];
    /* st[4..7] = (E_{s-1}, E_{s-2}, E_{s-3}, E_{s-4}) */
    u32 e_m1 = st[4];
    u32 e_m2 = st[5];
    u32 e_m3 = st[6];
    u32 e_m4 = st[7];
    u32 e_m3_new = e_m3 - c_s1;
    u32 dch = choose(e_m1, e_m2, e_m3_new) - choose(e_m1, e_m2, e_m3);
    u32 e_m4_new = e_m4 - c_s - dch;
    st[6] = e_m3_new;
    st[7] = e_m4_new;
    for (int r = s - 1; r >= 0; --r) {
        sha256_inv_step(st, w[r], k_tbl[r]);
    }
    for (int i = 0; i < 8; ++i) out_cv[i] = st[i];
}

__host__ __device__ static __forceinline__ void eval_sfs_probe_trial(
        const SfsProbeParams *sp,
        u32 r0,
        u32 r1,
        u64 tid,
        u64 iter,
        const u32 *k_tbl,
        u32 *c_s0_ok,
        u32 *c_pre_mod,
        u32 *c_qt_zero,
        u32 *c_exact_all,
        u32 *c_cv_eq,
        u32 *c_lock_ok,
        u32 *c_sfs_valid,
        u32 *c_coll_r,
        u32 *min_end_hw,
        u64 *xor_cksum) {
    u32 winL[16], winR[16];
    for (int i = 0; i < 16; ++i) {
        winL[i] = sp->wL_win[i];
        winR[i] = sp->wR_win[i];
    }

    int s0_ok = 1;
    if (sp->pair_mode == 0) {
        u32 dw0 = winR[0] - winL[0];
        u32 dw1 = winR[1] - winL[1];
        u32 m0 = sp->use_free ? (r0 & sp->free_a) : r0;
        u32 m1 = sp->use_free ? (r1 & sp->free_b) : r1;
        winL[0] ^= m0;
        winR[0] = winL[0] + dw0;
        winL[1] ^= m1;
        winR[1] = winL[1] + dw1;
        if ((small0(winR[0]) - small0(winL[0])) != sp->ds0_a_tgt) s0_ok = 0;
        if ((small0(winR[1]) - small0(winL[1])) != sp->ds0_b_tgt) s0_ok = 0;
    } else {
        int j = sp->j_off;
        u32 dwj = winR[j] - winL[j];
        u32 mj = sp->use_free ? (r0 & sp->free_a) : r0;
        winL[j] ^= mj;
        winR[j] = winL[j] + dwj;
        if ((small0(winR[j]) - small0(winL[j])) != sp->ds0_a_tgt) s0_ok = 0;
    }
    if (s0_ok) ++(*c_s0_ok);

    u32 wL[MAX_R], wR[MAX_R];
    sha256_expand_window(winL, sp->s, sp->R, wL);
    sha256_expand_window(winR, sp->s, sp->R, wR);

    int pre_mod = 1, qt_zero = 1;
    for (int r = 0; r < sp->R; ++r) {
        if (r <= sp->last) {
            if ((wR[r] - wL[r]) != sp->dw_mod0[r]) pre_mod = 0;
        } else {
            if (wL[r] != wR[r]) qt_zero = 0;
        }
    }
    if (pre_mod) ++(*c_pre_mod);
    if (qt_zero) ++(*c_qt_zero);
    int exact_all = (pre_mod && qt_zero);
    if (exact_all) ++(*c_exact_all);

    u32 cvL[8], cvR[8];
    if (sp->pair_mode == 0 && sp->s >= 4) {
        u32 cL0 = winL[0] - sp->wL_win[0];
        u32 cL1 = winL[1] - sp->wL_win[1];
        u32 cR0 = winR[0] - sp->wR_win[0];
        u32 cR1 = winR[1] - sp->wR_win[1];
        invert_sfs_lane(sp->stL_s_minus_1, wL, sp->s, cL0, cL1, k_tbl, cvL);
        invert_sfs_lane(sp->stR_s_minus_1, wR, sp->s, cR0, cR1, k_tbl, cvR);
    } else {
        for (int i = 0; i < 8; ++i) {
            cvL[i] = sp->base_cv[i];
            cvR[i] = sp->base_cv[i];
        }
    }

    u32 cv_diff = 0u;
    for (int i = 0; i < 8; ++i) cv_diff |= (cvL[i] ^ cvR[i]);
    int cv_eq = (cv_diff == 0u);
    if (cv_eq) ++(*c_cv_eq);

    /* Forward run 0..R-1 and verify S_{s+15} locking + R-round output difference */
    u32 stL[8], stR[8];
    for (int i = 0; i < 8; ++i) {
        stL[i] = cvL[i];
        stR[i] = cvR[i];
    }
    for (int r = 0; r < sp->s + 16; ++r) {
        sha256_step(stL, wL[r], k_tbl[r]);
        sha256_step(stR, wR[r], k_tbl[r]);
    }
    u32 lock_diff = 0u;
    for (int i = 0; i < 8; ++i) {
        lock_diff |= (stL[i] ^ sp->stL_s15[i]) | (stR[i] ^ sp->stR_s15[i]);
    }
    int lock_ok = (lock_diff == 0u);
    if (lock_ok) ++(*c_lock_ok);

    for (int r = sp->s + 16; r < sp->R; ++r) {
        sha256_step(stL, wL[r], k_tbl[r]);
        sha256_step(stR, wR[r], k_tbl[r]);
    }

    u32 end_hw = 0u;
    for (int i = 0; i < 8; ++i) end_hw += (u32)popcnt32(stL[i] ^ stR[i]);
    if (end_hw < *min_end_hw) *min_end_hw = end_hw;
    if (end_hw == 0u) ++(*c_coll_r);

    if (exact_all && cv_eq) {
        ++(*c_sfs_valid);
        *xor_cksum ^= splitmix64(((u64)tid << 32) ^ iter ^ ((u64)cvL[0] << 11) ^ end_hw);
    }
}

__global__ void kernel_sfs_neighborhood(
        SfsProbeParams sp,
        u64 seed,
        u64 total_trials,
        unsigned long long *d_counts) {
    u64 tid = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    u64 nthreads = (u64)gridDim.x * (u64)blockDim.x;
    u64 base_iters = total_trials / nthreads;
    u64 rem = total_trials % nthreads;
    u64 my_iters = base_iters + (tid < rem ? 1ULL : 0ULL);

    Rng128 rng;
    rng128_seed(&rng, seed, tid);

    u32 c_s0 = 0, c_pre = 0, c_qt = 0, c_all = 0, c_cveq = 0, c_lock = 0, c_sfs = 0, c_coll = 0;
    u32 min_hw = 256u;
    u64 xor_cksum = 0;

    for (u64 it = 0; it < my_iters; ++it) {
        u32 r0 = rng128_next(&rng);
        u32 r1 = rng128_next(&rng);
        eval_sfs_probe_trial(&sp, r0, r1, tid, it, D_K,
                             &c_s0, &c_pre, &c_qt, &c_all, &c_cveq, &c_lock, &c_sfs, &c_coll,
                             &min_hw, &xor_cksum);
    }

    u64 q0 = warp_reduce_sum_u64((u64)c_s0);
    u64 q1 = warp_reduce_sum_u64((u64)c_pre);
    u64 q2 = warp_reduce_sum_u64((u64)c_qt);
    u64 q3 = warp_reduce_sum_u64((u64)c_all);
    u64 q4 = warp_reduce_sum_u64((u64)c_cveq);
    u64 q5 = warp_reduce_sum_u64((u64)c_lock);
    u64 q6 = warp_reduce_sum_u64((u64)c_sfs);
    u64 q7 = warp_reduce_sum_u64((u64)c_coll);
    u32 q8 = warp_reduce_min_u32(min_hw);
    u64 q9 = warp_reduce_xor_u64(xor_cksum);

    if ((threadIdx.x & 31u) == 0u) {
        if (q0) atomicAdd(&d_counts[SCNT_S0_OK],       (unsigned long long)q0);
        if (q1) atomicAdd(&d_counts[SCNT_PRE_QT_MOD],  (unsigned long long)q1);
        if (q2) atomicAdd(&d_counts[SCNT_QT_ZERO],     (unsigned long long)q2);
        if (q3) atomicAdd(&d_counts[SCNT_EXACT_ALL],   (unsigned long long)q3);
        if (q4) atomicAdd(&d_counts[SCNT_CV_EQUAL],    (unsigned long long)q4);
        if (q5) atomicAdd(&d_counts[SCNT_LOCK_OK],     (unsigned long long)q5);
        if (q6) atomicAdd(&d_counts[SCNT_SFS_VALID],   (unsigned long long)q6);
        if (q7) atomicAdd(&d_counts[SCNT_COLLISION_R], (unsigned long long)q7);
        atomicMin((unsigned int *)&d_counts[SCNT_MIN_END_HW], (unsigned int)q8);
        if (q9) atomicXor(&d_counts[SCNT_XOR_CKSUM],   (unsigned long long)q9);
    }
}

static void cpu_sfs_neighborhood(
        const SfsProbeParams *sp,
        u32 grid, u32 block,
        u64 seed, u64 total_trials,
        u64 out[SCNT_NUM]) {
    memset(out, 0, sizeof(u64) * SCNT_NUM);
    out[SCNT_MIN_END_HW] = 256u;

    u64 nthreads = (u64)grid * (u64)block;
    u64 base_iters = total_trials / nthreads;
    u64 rem = total_trials % nthreads;

    for (u64 tid = 0; tid < nthreads; ++tid) {
        u64 my_iters = base_iters + (tid < rem ? 1ULL : 0ULL);
        Rng128 rng;
        rng128_seed(&rng, seed, tid);
        u32 c_s0 = 0, c_pre = 0, c_qt = 0, c_all = 0, c_cveq = 0, c_lock = 0, c_sfs = 0, c_coll = 0;
        u32 min_hw = 256u;
        u64 xor_cksum = 0;
        for (u64 it = 0; it < my_iters; ++it) {
            u32 r0 = rng128_next(&rng);
            u32 r1 = rng128_next(&rng);
            eval_sfs_probe_trial(sp, r0, r1, tid, it, H_K,
                                 &c_s0, &c_pre, &c_qt, &c_all, &c_cveq, &c_lock, &c_sfs, &c_coll,
                                 &min_hw, &xor_cksum);
        }
        out[SCNT_S0_OK]       += c_s0;
        out[SCNT_PRE_QT_MOD]  += c_pre;
        out[SCNT_QT_ZERO]     += c_qt;
        out[SCNT_EXACT_ALL]   += c_all;
        out[SCNT_CV_EQUAL]    += c_cveq;
        out[SCNT_LOCK_OK]     += c_lock;
        out[SCNT_SFS_VALID]   += c_sfs;
        out[SCNT_COLLISION_R] += c_coll;
        if (min_hw < out[SCNT_MIN_END_HW]) out[SCNT_MIN_END_HW] = min_hw;
        out[SCNT_XOR_CKSUM] ^= xor_cksum;
    }
}

/* ---- Probe 2B: Compression Quiet-Tail & Late-Bump Survival Kernel ---- */

enum {
    CCNT_QT_ZERO               = 0,
    CCNT_QT_COLL_FROM_QT_START = 1, /* dS[last+1]==0 -> dS[R]==0 under neutral W perturb */
    CCNT_LAST_BUMP_ABSORB_COLL = 2, /* dE_{last-4}=-dW_{last}, dS_{last-3..last} check */
    CCNT_LATE_DIFF_HW_SUM      = 3,
    CCNT_XOR_CKSUM             = 4,
    CCNT_NUM                   = 5
};

typedef struct {
    int R;
    int last;
    int s_win;
    int j_off;
    u32 wL_win[16];
    u32 wR_win[16];
    u32 dw_last_mod;
} CompressTailParams;

static void build_compress_tail_params(const PreparedLift *pl, int s_win, int j_off, CompressTailParams *cp) {
    memset(cp, 0, sizeof(*cp));
    cp->R = pl->R;
    cp->last = pl->last;
    cp->s_win = s_win;
    cp->j_off = j_off;
    for (int i = 0; i < 16; ++i) {
        cp->wL_win[i] = pl->wL0[s_win + i];
        cp->wR_win[i] = pl->wR0[s_win + i];
    }
    cp->dw_last_mod = pl->wR0[pl->last] - pl->wL0[pl->last];
}

__host__ __device__ static __forceinline__ void eval_compress_tail_trial(
        const CompressTailParams *cp,
        Rng128 *rng,
        u64 tid,
        u64 iter,
        const u32 *k_tbl,
        u32 *c_qt_zero,
        u32 *c_qt_coll,
        u32 *c_bump_coll,
        u64 *sum_late_hw,
        u64 *xor_cksum) {
    u32 winL[16], winR[16];
    for (int i = 0; i < 16; ++i) {
        winL[i] = cp->wL_win[i];
        winR[i] = cp->wR_win[i];
    }
    u32 delta = rng128_next(rng);
    winL[cp->j_off] += delta;
    winR[cp->j_off] += delta;

    u32 wL[MAX_R], wR[MAX_R];
    sha256_expand_window(winL, cp->s_win, cp->R, wL);
    sha256_expand_window(winR, cp->s_win, cp->R, wR);

    int qt_ok = 1;
    for (int r = cp->last + 1; r < cp->R; ++r) {
        if (wL[r] != wR[r]) qt_ok = 0;
    }
    if (qt_ok) ++(*c_qt_zero);

    u32 stL[8], stR[8];
    for (int i = 0; i < 8; ++i) {
        u32 v = rng128_next(rng);
        stL[i] = v;
        stR[i] = v;
    }

    /* 1. Start equal at last + 1 (quiet tail entry) and run across quiet tail */
    for (int r = cp->last + 1; r < cp->R; ++r) {
        sha256_step(stL, wL[r], k_tbl[r]);
        sha256_step(stR, wR[r], k_tbl[r]);
    }
    u32 diff_qt = 0u;
    for (int i = 0; i < 8; ++i) diff_qt |= (stL[i] ^ stR[i]);
    if (diff_qt == 0u) {
        ++(*c_qt_coll);
        *xor_cksum ^= splitmix64(((u64)tid << 32) ^ iter ^ stL[0]);
    }

    /* 2. Test single-step cancellation at step `last` via H_{last-1} (= E_{last-4}) = -dW_{last} */
    /* Start equal except H_in (= st[7]) carrying -dW_last, and run step `last`..`R-1` */
    u32 bL[8], bR[8];
    for (int i = 0; i < 8; ++i) {
        u32 v = rng128_next(rng);
        bL[i] = v;
        bR[i] = v;
    }
    bR[7] = bL[7] - (wR[cp->last] - wL[cp->last]);
    for (int r = cp->last; r < cp->R; ++r) {
        sha256_step(bL, wL[r], k_tbl[r]);
        sha256_step(bR, wR[r], k_tbl[r]);
    }
    u32 bump_hw = 0u;
    for (int i = 0; i < 8; ++i) bump_hw += (u32)popcnt32(bL[i] ^ bR[i]);
    if (bump_hw == 0u) ++(*c_bump_coll);
    *sum_late_hw += bump_hw;
}

__global__ void kernel_compress_tail(
        CompressTailParams cp,
        u64 seed,
        u64 total_trials,
        unsigned long long *d_counts) {
    u64 tid = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    u64 nthreads = (u64)gridDim.x * (u64)blockDim.x;
    u64 base_iters = total_trials / nthreads;
    u64 rem = total_trials % nthreads;
    u64 my_iters = base_iters + (tid < rem ? 1ULL : 0ULL);

    Rng128 rng;
    rng128_seed(&rng, seed, tid);

    u32 c_qtz = 0, c_qt = 0, c_bump = 0;
    u64 sum_hw = 0, xor_cksum = 0;

    for (u64 it = 0; it < my_iters; ++it) {
        eval_compress_tail_trial(&cp, &rng, tid, it, D_K,
                                 &c_qtz, &c_qt, &c_bump, &sum_hw, &xor_cksum);
    }

    u64 qz = warp_reduce_sum_u64((u64)c_qtz);
    u64 q0 = warp_reduce_sum_u64((u64)c_qt);
    u64 q1 = warp_reduce_sum_u64((u64)c_bump);
    u64 q2 = warp_reduce_sum_u64(sum_hw);
    u64 q3 = warp_reduce_xor_u64(xor_cksum);

    if ((threadIdx.x & 31u) == 0u) {
        if (qz) atomicAdd(&d_counts[CCNT_QT_ZERO],               (unsigned long long)qz);
        if (q0) atomicAdd(&d_counts[CCNT_QT_COLL_FROM_QT_START], (unsigned long long)q0);
        if (q1) atomicAdd(&d_counts[CCNT_LAST_BUMP_ABSORB_COLL], (unsigned long long)q1);
        if (q2) atomicAdd(&d_counts[CCNT_LATE_DIFF_HW_SUM],      (unsigned long long)q2);
        if (q3) atomicXor(&d_counts[CCNT_XOR_CKSUM],             (unsigned long long)q3);
    }
}

static void cpu_compress_tail(
        const CompressTailParams *cp,
        u32 grid, u32 block,
        u64 seed, u64 total_trials,
        u64 out[CCNT_NUM]) {
    memset(out, 0, sizeof(u64) * CCNT_NUM);
    u64 nthreads = (u64)grid * (u64)block;
    u64 base_iters = total_trials / nthreads;
    u64 rem = total_trials % nthreads;

    for (u64 tid = 0; tid < nthreads; ++tid) {
        u64 my_iters = base_iters + (tid < rem ? 1ULL : 0ULL);
        Rng128 rng;
        rng128_seed(&rng, seed, tid);
        u32 c_qtz = 0, c_qt = 0, c_bump = 0;
        u64 sum_hw = 0, xor_cksum = 0;
        for (u64 it = 0; it < my_iters; ++it) {
            eval_compress_tail_trial(cp, &rng, tid, it, H_K,
                                     &c_qtz, &c_qt, &c_bump, &sum_hw, &xor_cksum);
        }
        out[CCNT_QT_ZERO]               += c_qtz;
        out[CCNT_QT_COLL_FROM_QT_START] += c_qt;
        out[CCNT_LAST_BUMP_ABSORB_COLL] += c_bump;
        out[CCNT_LATE_DIFF_HW_SUM]      += sum_hw;
        out[CCNT_XOR_CKSUM]             ^= xor_cksum;
    }
}

/* ---- GPU Device Info & Launch Helpers ---- */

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

/* ---- Self-Test Suite ---- */

static int run_selftest(const PreparedLift lifts[], int num_lifts, u64 seed) {
    printf("=== SELF-TEST (CPU Replay + SFS Inversion + Bit-Exact CPU-vs-GPU Parity) ===\n");
    print_gpu_info();

    /* 1. Standard 64-round SHA-256("abc") test */
    {
        u32 msg[16] = {0};
        msg[0] = 0x61626380u;
        msg[15] = 24u;
        u32 digest[8];
        host_sha256_compress(H_IV, msg, 64, digest);
        static const u32 expected[8] = {
            0xba7816bfu, 0x8f01cfeau, 0x414140deu, 0x5dae2223u,
            0xb00361a3u, 0x96177a9cu, 0xb410ff61u, 0xf20015adu
        };
        for (int i = 0; i < 8; ++i) {
            if (digest[i] != expected[i]) {
                fprintf(stderr, "FAIL: SHA-256(\"abc\") mismatch at word %d\n", i);
                return 1;
            }
        }
        printf("[PASS] sha256_64_abc_vector\n");
    }

    /* 2. Independent raw hex replay of all built-in lifted schedules */
    for (int i = 0; i < num_lifts; ++i) {
        const PreparedLift *pl = &lifts[i];
        /* Also test sha256_expand_window invertibility from arbitrary window s = 8 */
        u32 win8[16], rec[MAX_R];
        for (int j = 0; j < 16; ++j) win8[j] = pl->wL0[8 + j];
        sha256_expand_window(win8, 8, pl->R, rec);
        for (int r = 0; r < pl->R; ++r) {
            if (rec[r] != pl->wL0[r]) {
                fprintf(stderr, "FAIL: window backward/forward invertibility on %s r=%d\n", pl->spec->name, r);
                return 1;
            }
        }
        printf("[PASS] lift_replay %-22s R=%d w=%2d first=%2d last=%2d qt=%2d W=%3d tail=%2d\n",
               pl->spec->name, pl->R, pl->spec->expected_w, pl->first, pl->last, pl->qt,
               pl->spec->expected_total_W, pl->spec->expected_tail_W);
    }

    /* 3. Verify SFS backward inversion locks S_{s..s+15} identically for s >= 4 */
    {
        const PreparedLift *pl = &lifts[0]; /* sfs_open_f4_t12_r42 (first=4) */
        SfsProbeParams sp;
        build_sfs_probe_params(pl, H_IV, 4, 0, 0, 1, &sp);
        u64 trials = 16384ULL;
        u64 out[SCNT_NUM];
        cpu_sfs_neighborhood(&sp, 16, 128, seed, trials, out);
        if (out[SCNT_LOCK_OK] != trials || out[SCNT_CV_EQUAL] != trials) {
            fprintf(stderr, "FAIL: SFS lock/CV parity failed on sfs_open_f4_t12_r42 s=4: lock=%" PRIu64 " cv_eq=%" PRIu64 "\n",
                    out[SCNT_LOCK_OK], out[SCNT_CV_EQUAL]);
            return 1;
        }
        printf("[PASS] sfs_backward_inversion_lock (s=4, trials=%" PRIu64 ", lock_ok=100%%, cv_eq=100%%)\n", trials);
    }

    /* 4. Bit-exact CPU-vs-GPU parity for all 3 kernels */
    const u32 grid = 32, block = 128;
    const u64 trials = 262144ULL;

    /* 4a. Kernel 1 (kernel_word_tail_probe) */
    {
        unsigned long long *d_wcnt = NULL;
        CUDA_CHECK(cudaMalloc(&d_wcnt, WCNT_NUM * sizeof(unsigned long long)));

        struct { int idx; int s; int j; int mode; } k1_cases[4] = {
            {0, 3, 0, PERTURB_ADD32},  /* sfs_open_f4_t12_r42 s=3 W3 (has ~7% survivors) */
            {0, 0, 13, PERTURB_XOR32}, /* sfs_open_f4_t12_r42 s=0 W13 */
            {2, 10, 5, PERTURB_ADD32}, /* sfs_t23shift_r41 s=10 W15 (100% qt survival) */
            {3, 7, 10, PERTURB_ADD32}, /* s16_t8_r42 s=7 W17 (100% full survival) */
        };
        for (int ci = 0; ci < 4; ++ci) {
            const PreparedLift *pl = &lifts[k1_cases[ci].idx];
            WordProbeParams wp;
            build_word_probe_params(pl, k1_cases[ci].s, k1_cases[ci].j, k1_cases[ci].mode, &wp);
            u64 kseed = seed ^ (UINT64_C(0x1111111111111111) * (u64)(ci + 1));

            CUDA_CHECK(cudaMemset(d_wcnt, 0, WCNT_NUM * sizeof(unsigned long long)));
            kernel_word_tail_probe<<<grid, block>>>(wp, kseed, trials, d_wcnt);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());

            unsigned long long h_gpu[WCNT_NUM];
            CUDA_CHECK(cudaMemcpy(h_gpu, d_wcnt, sizeof(h_gpu), cudaMemcpyDeviceToHost));
            u64 h_cpu[WCNT_NUM];
            cpu_word_tail_probe(&wp, grid, block, kseed, trials, h_cpu);

            for (int k = 0; k < WCNT_NUM; ++k) {
                if ((u64)h_gpu[k] != h_cpu[k]) {
                    fprintf(stderr, "FAIL: Kernel 1 CPU-vs-GPU mismatch case=%d idx=%d gpu=%" PRIu64 " cpu=%" PRIu64 "\n",
                            ci, k, (u64)h_gpu[k], h_cpu[k]);
                    return 1;
                }
            }
            printf("[PASS] kernel1_word_probe_bit_exact %-18s s=%2d W%-2d trials=%" PRIu64 " pre_mod=%" PRIu64 " qt=%" PRIu64 " all=%" PRIu64 " cksum=%016" PRIx64 "\n",
                   pl->spec->name, wp.s, wp.s + wp.j, trials,
                   (u64)h_gpu[WCNT_PRE_QT_MOD], (u64)h_gpu[WCNT_QT_ZERO], (u64)h_gpu[WCNT_EXACT_ALL],
                   (u64)h_gpu[WCNT_XOR_CKSUM]);
        }
        CUDA_CHECK(cudaFree(d_wcnt));
    }

    /* 4b. Kernel 2 (kernel_sfs_neighborhood) */
    {
        unsigned long long *d_scnt = NULL;
        CUDA_CHECK(cudaMalloc(&d_scnt, SCNT_NUM * sizeof(unsigned long long)));

        struct { int idx; int s; int pmode; int joff; int use_free; } k2_cases[3] = {
            {0, 4, 0, 0, 1},  /* sfs_open_f4_t12_r42 s=4 (W4,W5) free */
            {2, 10, 0, 0, 1}, /* sfs_t23shift_r41 s=10 (W10,W11) free */
            {3, 7, 1, 10, 0}, /* s16_t8_r42 s=7 W17 full */
        };
        for (int ci = 0; ci < 3; ++ci) {
            const PreparedLift *pl = &lifts[k2_cases[ci].idx];
            SfsProbeParams sp;
            build_sfs_probe_params(pl, H_IV, k2_cases[ci].s, k2_cases[ci].pmode, k2_cases[ci].joff, k2_cases[ci].use_free, &sp);
            u64 kseed = seed ^ (UINT64_C(0x2222222222222222) * (u64)(ci + 1));

            unsigned long long h_init[SCNT_NUM] = {0};
            h_init[SCNT_MIN_END_HW] = 256ULL;
            CUDA_CHECK(cudaMemcpy(d_scnt, h_init, sizeof(h_init), cudaMemcpyHostToDevice));
            kernel_sfs_neighborhood<<<grid, block>>>(sp, kseed, trials, d_scnt);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());

            unsigned long long h_gpu[SCNT_NUM];
            CUDA_CHECK(cudaMemcpy(h_gpu, d_scnt, sizeof(h_gpu), cudaMemcpyDeviceToHost));
            u64 h_cpu[SCNT_NUM];
            cpu_sfs_neighborhood(&sp, grid, block, kseed, trials, h_cpu);

            for (int k = 0; k < SCNT_NUM; ++k) {
                if ((u64)h_gpu[k] != h_cpu[k]) {
                    fprintf(stderr, "FAIL: Kernel 2 CPU-vs-GPU mismatch case=%d idx=%d gpu=%" PRIu64 " cpu=%" PRIu64 "\n",
                            ci, k, (u64)h_gpu[k], h_cpu[k]);
                    return 1;
                }
            }
            printf("[PASS] kernel2_sfs_bit_exact %-18s s=%2d trials=%" PRIu64 " sfs_valid=%" PRIu64 " lock=%" PRIu64 " min_hw=%" PRIu64 " cksum=%016" PRIx64 "\n",
                   pl->spec->name, sp.s, trials,
                   (u64)h_gpu[SCNT_SFS_VALID], (u64)h_gpu[SCNT_LOCK_OK],
                   (u64)h_gpu[SCNT_MIN_END_HW], (u64)h_gpu[SCNT_XOR_CKSUM]);
        }
        CUDA_CHECK(cudaFree(d_scnt));
    }

    /* 4c. Kernel 3 (kernel_compress_tail) */
    {
        unsigned long long *d_ccnt = NULL;
        CUDA_CHECK(cudaMalloc(&d_ccnt, CCNT_NUM * sizeof(unsigned long long)));
        const PreparedLift *pl = &lifts[3]; /* s16_t8_r42 s=7 W17 */
        CompressTailParams cp;
        build_compress_tail_params(pl, 7, 10, &cp);
        u64 kseed = seed ^ UINT64_C(0x3333333333333333);

        CUDA_CHECK(cudaMemset(d_ccnt, 0, CCNT_NUM * sizeof(unsigned long long)));
        kernel_compress_tail<<<grid, block>>>(cp, kseed, trials, d_ccnt);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        unsigned long long h_gpu[CCNT_NUM];
        CUDA_CHECK(cudaMemcpy(h_gpu, d_ccnt, sizeof(h_gpu), cudaMemcpyDeviceToHost));
        u64 h_cpu[CCNT_NUM];
        cpu_compress_tail(&cp, grid, block, kseed, trials, h_cpu);

        for (int k = 0; k < CCNT_NUM; ++k) {
            if ((u64)h_gpu[k] != h_cpu[k]) {
                fprintf(stderr, "FAIL: Kernel 3 CPU-vs-GPU mismatch idx=%d gpu=%" PRIu64 " cpu=%" PRIu64 "\n",
                        k, (u64)h_gpu[k], h_cpu[k]);
                return 1;
            }
        }
        printf("[PASS] kernel3_compress_tail_bit_exact %-18s trials=%" PRIu64 " qt_coll=%" PRIu64 " bump_coll=%" PRIu64 " cksum=%016" PRIx64 "\n",
               pl->spec->name, trials, (u64)h_gpu[CCNT_QT_COLL_FROM_QT_START],
               (u64)h_gpu[CCNT_LAST_BUMP_ABSORB_COLL], (u64)h_gpu[CCNT_XOR_CKSUM]);
        CUDA_CHECK(cudaFree(d_ccnt));
    }

    printf("=== SELF-TEST PASSED ===\n\n");
    return 0;
}

/* ---- Probe 1 Execution: Word & Window Quiet-Tail Survival ---- */

static void run_gpu_word_probe(
        const PreparedLift *pl, int s, int j, int mode,
        u32 grid, u32 block, u64 seed, u64 trials,
        unsigned long long *d_wcnt, u64 out[WCNT_NUM], double *out_sec) {
    WordProbeParams wp;
    build_word_probe_params(pl, s, j, mode, &wp);
    CUDA_CHECK(cudaMemset(d_wcnt, 0, WCNT_NUM * sizeof(unsigned long long)));
    double t0 = now_sec();
    kernel_word_tail_probe<<<grid, block>>>(wp, seed, trials, d_wcnt);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    *out_sec = now_sec() - t0;
    unsigned long long tmp[WCNT_NUM];
    CUDA_CHECK(cudaMemcpy(tmp, d_wcnt, sizeof(tmp), cudaMemcpyDeviceToHost));
    for (int i = 0; i < WCNT_NUM; ++i) out[i] = (u64)tmp[i];
}

static void print_rate_row(const char *tag, int s, int k, int free_s0_bits, const u64 c[WCNT_NUM], u64 trials) {
    double p_pre = (double)c[WCNT_PRE_QT_MOD] / (double)trials;
    double p_qt  = (double)c[WCNT_QT_ZERO]    / (double)trials;
    double p_all = (double)c[WCNT_EXACT_ALL]  / (double)trials;
    double p_std = (double)c[WCNT_STD_ALL]    / (double)trials;
    double p_sup = (double)c[WCNT_SUP_EXACT]  / (double)trials;
    double mean_act = (double)c[WCNT_QT_ACT_SUM] / (double)trials;
    double mean_hw  = (double)c[WCNT_QT_HW_SUM]  / (double)trials;
    printf("  %-10s s=%2d W%-2d fs0=%2db | pre_mod=%9.6f qt_zero=%9.6f exact_all=%9.6f std_all=%9.6f sup=%9.6f | qt_act=%5.2f qt_hw=%6.2f\n",
           tag, s, k, free_s0_bits, p_pre, p_qt, p_all, p_std, p_sup, mean_act, mean_hw);
}

static void run_probe_words(const PreparedLift lifts[], int num_lifts, u64 sweep_trials, u64 deep_trials, u64 seed) {
    printf("=== PROBE 1: MESSAGE-WORD & SFS-WINDOW QUIET-TAIL SURVIVAL ===\n");
    print_gpu_info();
    u32 grid = 0, block = 0;
    get_launch_dims(8, &grid, &block);

    unsigned long long *d_wcnt = NULL;
    CUDA_CHECK(cudaMalloc(&d_wcnt, WCNT_NUM * sizeof(unsigned long long)));

    double total_gpu_sec = 0.0;
    u64 total_evals = 0;

    for (int li = 0; li < num_lifts; ++li) {
        const PreparedLift *pl = &lifts[li];
        printf("\n--- Trail [%d] %s | %s | support=[", li, pl->spec->name, pl->spec->category);
        for (int r = 0; r < pl->R; ++r) {
            if (pl->dw_xor0[r] != 0u) printf("%s%d", (r == pl->first ? "" : ","), r);
        }
        printf("] ---\n");

        /* 1A. Exhaustive single-bit flip audit on W[0..15] */
        printf("  [1A] Input window W[0..15] single-bit audit (32 bits) + deep GPU ADD32/FREES0 (%" PRIu64 " trials/word):\n", deep_trials);
        for (int k = 0; k < 16; ++k) {
            int xor_1b_pre = 0, xor_1b_qt = 0, add_1b_pre = 0, add_1b_qt = 0;
            for (int b = 0; b < 32; ++b) {
                u32 bit = UINT32_C(1) << b;
                u32 wL_in[16], wR_in[16], wL[MAX_R], wR[MAX_R];
                /* XOR single bit */
                for (int i = 0; i < 16; ++i) { wL_in[i] = pl->wL0[i]; wR_in[i] = pl->wR0[i]; }
                wL_in[k] ^= bit; wR_in[k] ^= bit;
                sha256_expand_window(wL_in, 0, pl->R, wL);
                sha256_expand_window(wR_in, 0, pl->R, wR);
                int pre_ok = 1, qt_ok = 1;
                for (int r = 0; r <= pl->last; ++r) if ((wR[r] - wL[r]) != pl->dw_mod0[r]) pre_ok = 0;
                for (int r = pl->last + 1; r < pl->R; ++r) if (wL[r] != wR[r]) qt_ok = 0;
                if (pre_ok) ++xor_1b_pre;
                if (qt_ok)  ++xor_1b_qt;
                /* ADD single bit */
                for (int i = 0; i < 16; ++i) { wL_in[i] = pl->wL0[i]; wR_in[i] = pl->wR0[i]; }
                wL_in[k] += bit; wR_in[k] += bit;
                sha256_expand_window(wL_in, 0, pl->R, wL);
                sha256_expand_window(wR_in, 0, pl->R, wR);
                pre_ok = 1; qt_ok = 1;
                for (int r = 0; r <= pl->last; ++r) if ((wR[r] - wL[r]) != pl->dw_mod0[r]) pre_ok = 0;
                for (int r = pl->last + 1; r < pl->R; ++r) if (wL[r] != wR[r]) qt_ok = 0;
                if (pre_ok) ++add_1b_pre;
                if (qt_ok)  ++add_1b_qt;
            }
            u64 c_add[WCNT_NUM], c_free[WCNT_NUM];
            double dt_add = 0.0, dt_free = 0.0;
            u64 s1 = seed ^ ((u64)li << 24) ^ (u64)(k * 131 + 1);
            run_gpu_word_probe(pl, 0, k, PERTURB_ADD32, grid, block, s1, deep_trials, d_wcnt, c_add, &dt_add);
            total_gpu_sec += dt_add; total_evals += deep_trials;

            int show_free = (pl->dw_xor0[k] != 0u && pl->n_free_s0[k] > 0);
            if (show_free) {
                run_gpu_word_probe(pl, 0, k, PERTURB_FREES0, grid, block, s1 ^ 0x9999ULL, deep_trials, d_wcnt, c_free, &dt_free);
                total_gpu_sec += dt_free; total_evals += deep_trials;
            }
            if (xor_1b_pre || xor_1b_qt || add_1b_pre || add_1b_qt ||
                c_add[WCNT_PRE_QT_MOD] || c_add[WCNT_QT_ZERO] ||
                (show_free && (c_free[WCNT_PRE_QT_MOD] || c_free[WCNT_QT_ZERO])) ||
                pl->dw_xor0[k] == 0u) {
                printf("    W%2d (dW=%08x hw=%2d fs0=%2db) 1b[xor=%2d/%2d add=%2d/%2d] GPU_ADD32[pre=%.6f qt=%.6f all=%.6f qt_hw=%5.2f]",
                       k, pl->dw_xor0[k], popcnt32(pl->dw_xor0[k]), pl->n_free_s0[k],
                       xor_1b_pre, xor_1b_qt, add_1b_pre, add_1b_qt,
                       (double)c_add[WCNT_PRE_QT_MOD] / (double)deep_trials,
                       (double)c_add[WCNT_QT_ZERO] / (double)deep_trials,
                       (double)c_add[WCNT_EXACT_ALL] / (double)deep_trials,
                       (double)c_add[WCNT_QT_HW_SUM] / (double)deep_trials);
                if (show_free) {
                    printf(" FREES0[pre=%.6f qt=%.6f all=%.6f]",
                           (double)c_free[WCNT_PRE_QT_MOD] / (double)deep_trials,
                           (double)c_free[WCNT_QT_ZERO] / (double)deep_trials,
                           (double)c_free[WCNT_EXACT_ALL] / (double)deep_trials);
                }
                printf("\n");
            }
        }

        /* 1B. Full shifted-window sweep s in [0..R-16], j in [0..15] (perturbing W[s+j]) */
        printf("  [1B] Shifted-window sweep (s=0..%d, %" PRIu64 " trials/pair) -> best window per pre-qt word k (0..%d), then deep GPU check:\n",
               pl->R - 16, sweep_trials, pl->last);

        typedef struct { int has; int s; int j; int mode; u64 pre_mod; u64 qt_zero; u64 exact_all; u64 std_all; int win_cnt; } BestPerWord;
        BestPerWord best_add[MAX_R];
        BestPerWord best_free[MAX_R];
        memset(best_add, 0, sizeof(best_add));
        memset(best_free, 0, sizeof(best_free));

        for (int s = 0; s <= pl->R - 16; ++s) {
            for (int j = 0; j < 16; ++j) {
                int k = s + j;
                if (k > pl->last) continue; /* focus on pre-quiet-tail message words */
                u64 c_sw[WCNT_NUM];
                double dt = 0.0;
                u64 s_rng = seed ^ ((u64)li << 28) ^ ((u64)s << 12) ^ ((u64)j << 4) ^ 0x5555ULL;
                run_gpu_word_probe(pl, s, j, PERTURB_ADD32, grid, block, s_rng, sweep_trials, d_wcnt, c_sw, &dt);
                total_gpu_sec += dt; total_evals += sweep_trials;

                if (c_sw[WCNT_EXACT_ALL] > 0 || c_sw[WCNT_PRE_QT_MOD] == sweep_trials ||
                    c_sw[WCNT_QT_ZERO] == sweep_trials) {
                    BestPerWord *bw = &best_add[k];
                    bw->win_cnt++;
                    /* Prefer higher std_all, then exact_all, then pre_mod, then qt_zero, then smaller s */
                    int better = !bw->has ||
                        (c_sw[WCNT_STD_ALL] > bw->std_all) ||
                        (c_sw[WCNT_STD_ALL] == bw->std_all && c_sw[WCNT_EXACT_ALL] > bw->exact_all) ||
                        (c_sw[WCNT_STD_ALL] == bw->std_all && c_sw[WCNT_EXACT_ALL] == bw->exact_all &&
                         (c_sw[WCNT_PRE_QT_MOD] + c_sw[WCNT_QT_ZERO] > bw->pre_mod + bw->qt_zero));
                    if (better) {
                        bw->has = 1; bw->s = s; bw->j = j; bw->mode = PERTURB_ADD32;
                        bw->pre_mod = c_sw[WCNT_PRE_QT_MOD]; bw->qt_zero = c_sw[WCNT_QT_ZERO];
                        bw->exact_all = c_sw[WCNT_EXACT_ALL]; bw->std_all = c_sw[WCNT_STD_ALL];
                    }
                }
                /* Also check FREES0 if active word with free_s0 >= 1 */
                if (pl->dw_xor0[k] != 0u && pl->n_free_s0[k] >= 1) {
                    u64 c_fr[WCNT_NUM];
                    run_gpu_word_probe(pl, s, j, PERTURB_FREES0, grid, block, s_rng ^ 0xAAAAULL, sweep_trials, d_wcnt, c_fr, &dt);
                    total_gpu_sec += dt; total_evals += sweep_trials;
                    if (c_fr[WCNT_EXACT_ALL] > 0) {
                        BestPerWord *bw = &best_free[k];
                        bw->win_cnt++;
                        int better = !bw->has || (c_fr[WCNT_STD_ALL] > bw->std_all) ||
                            (c_fr[WCNT_STD_ALL] == bw->std_all && c_fr[WCNT_EXACT_ALL] > bw->exact_all);
                        if (better) {
                            bw->has = 1; bw->s = s; bw->j = j; bw->mode = PERTURB_FREES0;
                            bw->pre_mod = c_fr[WCNT_PRE_QT_MOD]; bw->qt_zero = c_fr[WCNT_QT_ZERO];
                            bw->exact_all = c_fr[WCNT_EXACT_ALL]; bw->std_all = c_fr[WCNT_STD_ALL];
                        }
                    }
                }
            }
        }

        int shown = 0;
        for (int k = 0; k <= pl->last; ++k) {
            if (best_add[k].has) {
                BestPerWord *bw = &best_add[k];
                u64 c_deep[WCNT_NUM];
                double dt = 0.0;
                u64 dseed = seed ^ ((u64)li << 30) ^ ((u64)bw->s << 16) ^ ((u64)bw->j << 8) ^ (u64)bw->mode;
                run_gpu_word_probe(pl, bw->s, bw->j, bw->mode, grid, block, dseed, deep_trials, d_wcnt, c_deep, &dt);
                total_gpu_sec += dt; total_evals += deep_trials;
                print_rate_row("ADD32", bw->s, k, pl->n_free_s0[k], c_deep, deep_trials);
                ++shown;
            }
        }
        for (int k = 0; k <= pl->last; ++k) {
            if (best_free[k].has && !best_add[k].has) {
                BestPerWord *bw = &best_free[k];
                u64 c_deep[WCNT_NUM];
                double dt = 0.0;
                u64 dseed = seed ^ ((u64)li << 30) ^ ((u64)bw->s << 16) ^ ((u64)bw->j << 8) ^ (u64)bw->mode;
                run_gpu_word_probe(pl, bw->s, bw->j, bw->mode, grid, block, dseed, deep_trials, d_wcnt, c_deep, &dt);
                total_gpu_sec += dt; total_evals += deep_trials;
                print_rate_row("FREES0", bw->s, k, pl->n_free_s0[k], c_deep, deep_trials);
                ++shown;
            }
        }
        if (shown == 0) {
            printf("    (no pre-quiet-tail neutral words passed sweep threshold)\n");
        }
    }

    printf("\n[Probe 1 GPU Summary] total_evals=%" PRIu64 " kernel_time=%.3fs throughput=%.2f M_evals/s\n\n",
           total_evals, total_gpu_sec,
           total_gpu_sec > 0.0 ? ((double)total_evals / total_gpu_sec) / 1e6 : 0.0);
    CUDA_CHECK(cudaFree(d_wcnt));
}

/* ---- Probe 2 Execution: SFS Neighborhood & Compression Tail Survival ---- */

static void run_probe_sfs(const PreparedLift lifts[], int num_lifts, u64 deep_trials, u64 seed) {
    printf("=== PROBE 2: SFS BACKWARD-INVERSION NEIGHBORHOOD & COMPRESSION TAIL AUDIT ===\n");
    print_gpu_info();
    u32 grid = 0, block = 0;
    get_launch_dims(8, &grid, &block);

    unsigned long long *d_scnt = NULL, *d_ccnt = NULL;
    CUDA_CHECK(cudaMalloc(&d_scnt, SCNT_NUM * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_ccnt, CCNT_NUM * sizeof(unsigned long long)));

    double total_gpu_sec = 0.0;
    u64 total_evals = 0;

    for (int li = 0; li < num_lifts; ++li) {
        const PreparedLift *pl = &lifts[li];
        printf("\n--- Trail [%d] %s (%s) ---\n", li, pl->spec->name, pl->spec->category);

        /* Choose SFS candidate configurations per trail */
        struct SfsTestCfg {
            const char *label;
            int s;
            int pmode;
            int j_off;
            int use_free;
        } cfgs[6];
        int n_cfgs = 0;

        if (pl->first >= 4) {
            cfgs[n_cfgs++] = (struct SfsTestCfg){"head_pair_Ws_Ws1_free", pl->first, 0, 0, 1};
            cfgs[n_cfgs++] = (struct SfsTestCfg){"head_pair_Ws_Ws1_full", pl->first, 0, 0, 0};
        }
        if (strcmp(pl->spec->name, "sfs_open_f4_t12_r42") == 0) {
            cfgs[n_cfgs++] = (struct SfsTestCfg){"s=0_W13_free_s0",   0, 1, 13, 1};
            cfgs[n_cfgs++] = (struct SfsTestCfg){"s=3_W3_neutral",    3, 1,  0, 0};
            cfgs[n_cfgs++] = (struct SfsTestCfg){"s=4_W19_neutral",   4, 1, 15, 0};
        } else if (strcmp(pl->spec->name, "sfs_t23shift_r41") == 0) {
            cfgs[n_cfgs++] = (struct SfsTestCfg){"s=10_T23shift_pair_free", 10, 0, 0, 1};
            cfgs[n_cfgs++] = (struct SfsTestCfg){"s=10_W10_free_s0",        10, 1, 0, 1};
            cfgs[n_cfgs++] = (struct SfsTestCfg){"s=10_W20_no_w01_touch",   10, 1, 10, 0};
            cfgs[n_cfgs++] = (struct SfsTestCfg){"s=10_W23_no_w01_touch",   10, 1, 13, 0};
        } else if (strcmp(pl->spec->name, "s16_t8_r42") == 0) {
            cfgs[n_cfgs++] = (struct SfsTestCfg){"s=7_W17_exact_32b", 7, 1, 10, 0};
            cfgs[n_cfgs++] = (struct SfsTestCfg){"s=8_W17_exact_32b", 8, 1,  9, 0};
        } else {
            /* std_pin_r41_nin7 & variants */
            cfgs[n_cfgs++] = (struct SfsTestCfg){"s=8_W14_neutral", 8, 1,  6, 0};
            cfgs[n_cfgs++] = (struct SfsTestCfg){"s=8_W18_neutral", 8, 1, 10, 0};
            cfgs[n_cfgs++] = (struct SfsTestCfg){"s=8_W23_neutral", 8, 1, 15, 0};
        }

        for (int ci = 0; ci < n_cfgs; ++ci) {
            SfsProbeParams sp;
            build_sfs_probe_params(pl, H_IV, cfgs[ci].s, cfgs[ci].pmode, cfgs[ci].j_off, cfgs[ci].use_free, &sp);

            unsigned long long h_init[SCNT_NUM] = {0};
            h_init[SCNT_MIN_END_HW] = 256ULL;
            CUDA_CHECK(cudaMemcpy(d_scnt, h_init, sizeof(h_init), cudaMemcpyHostToDevice));

            u64 kseed = seed ^ ((u64)li << 20) ^ ((u64)ci << 10) ^ UINT64_C(0x77777777);
            double t0 = now_sec();
            kernel_sfs_neighborhood<<<grid, block>>>(sp, kseed, deep_trials, d_scnt);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            double dt = now_sec() - t0;
            total_gpu_sec += dt;
            total_evals += deep_trials;

            unsigned long long h_gpu[SCNT_NUM];
            CUDA_CHECK(cudaMemcpy(h_gpu, d_scnt, sizeof(h_gpu), cudaMemcpyDeviceToHost));

            int ka = (cfgs[ci].pmode == 0) ? cfgs[ci].s : (cfgs[ci].s + cfgs[ci].j_off);
            int kb = (cfgs[ci].pmode == 0) ? (cfgs[ci].s + 1) : -1;
            int dom_bits = cfgs[ci].use_free
                ? (pl->n_free_s0[ka] + (kb >= 0 ? pl->n_free_s0[kb] : 0))
                : (32 + (kb >= 0 ? 32 : 0));

            double p_sfs = (double)h_gpu[SCNT_SFS_VALID] / (double)deep_trials;
            double eff_log2 = (p_sfs > 0.0) ? ((double)dom_bits + log2(p_sfs)) : -1.0;

            printf("  %-24s s=%2d dom=%2db | s0_ok=%7.5f pre=%7.5f qt=%7.5f all=%7.5f cv_eq=%7.5f lock=%7.5f sfs_ok=%7.5f eff_log2=%5.2f collR=%" PRIu64 " min_hw=%3" PRIu64 "\n",
                   cfgs[ci].label, cfgs[ci].s, dom_bits,
                   (double)h_gpu[SCNT_S0_OK]      / (double)deep_trials,
                   (double)h_gpu[SCNT_PRE_QT_MOD] / (double)deep_trials,
                   (double)h_gpu[SCNT_QT_ZERO]    / (double)deep_trials,
                   (double)h_gpu[SCNT_EXACT_ALL]  / (double)deep_trials,
                   (double)h_gpu[SCNT_CV_EQUAL]   / (double)deep_trials,
                   (double)h_gpu[SCNT_LOCK_OK]    / (double)deep_trials,
                   p_sfs, eff_log2,
                   (u64)h_gpu[SCNT_COLLISION_R],
                   (u64)h_gpu[SCNT_MIN_END_HW]);
        }

        /* 2B. Compression Quiet-Tail & Late-Bump Survival Check */
        {
            int s_win = (pl->first >= 4) ? pl->first : 10;
            int j_off = (strcmp(pl->spec->name, "s16_t8_r42") == 0) ? 10 :
                        (strcmp(pl->spec->name, "sfs_t23shift_r41") == 0) ? 13 : 15;
            CompressTailParams cp;
            build_compress_tail_params(pl, s_win, j_off, &cp);
            CUDA_CHECK(cudaMemset(d_ccnt, 0, CCNT_NUM * sizeof(unsigned long long)));
            double t0 = now_sec();
            kernel_compress_tail<<<grid, block>>>(cp, seed ^ ((u64)li + 999ULL), deep_trials, d_ccnt);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            double dt = now_sec() - t0;
            total_gpu_sec += dt;
            total_evals += deep_trials;

            unsigned long long h_c[CCNT_NUM];
            CUDA_CHECK(cudaMemcpy(h_c, d_ccnt, sizeof(h_c), cudaMemcpyDeviceToHost));
            double p_qtz = (double)h_c[CCNT_QT_ZERO] / (double)deep_trials;
            double p_qtc = (double)h_c[CCNT_QT_COLL_FROM_QT_START] / (double)deep_trials;
            double p_cond = (h_c[CCNT_QT_ZERO] > 0) ? ((double)h_c[CCNT_QT_COLL_FROM_QT_START] / (double)h_c[CCNT_QT_ZERO]) : 0.0;
            printf("  %-24s s=%2d W%-2d       | qt_zero=%8.6f qt_coll=%8.6f coll|qt=%8.6f bump_absorb=%8.6f mean_end_hw=%6.2f\n",
                   "compress_qt_tail_check", s_win, s_win + j_off,
                   p_qtz, p_qtc, p_cond,
                   (double)h_c[CCNT_LAST_BUMP_ABSORB_COLL] / (double)deep_trials,
                   (double)h_c[CCNT_LATE_DIFF_HW_SUM]      / (double)deep_trials);
        }
    }

    printf("\n[Probe 2 GPU Summary] total_evals=%" PRIu64 " kernel_time=%.3fs throughput=%.2f M_evals/s\n\n",
           total_evals, total_gpu_sec,
           total_gpu_sec > 0.0 ? ((double)total_evals / total_gpu_sec) / 1e6 : 0.0);

    CUDA_CHECK(cudaFree(d_scnt));
    CUDA_CHECK(cudaFree(d_ccnt));
}

static void print_usage(const char *prog) {
    printf("Usage: %s [options]\n"
           "  --selftest        Run CPU replay + bit-exact CPU-vs-GPU parity verification\n"
           "  --probe-words     Run Probe 1 (message-word & shifted-window quiet-tail survival)\n"
           "  --probe-sfs       Run Probe 2 (SFS backward-inversion neighborhood & compression tail)\n"
           "  --all-lifts       Include extra r41_nin7 comparison lifts (6 lifts total vs 4 primary)\n"
           "  --sweep N         Sweep trials per (s,k,mode) in Probe 1 (default 65536)\n"
           "  --trials N        Deep GPU trials per candidate (default 4194304)\n"
           "  --seed S          64-bit deterministic seed (default 20261205)\n"
           "  --help            Show this help\n",
           prog);
}

int main(int argc, char **argv) {
    int do_selftest = 0, do_words = 0, do_sfs = 0, all_lifts = 0;
    u64 sweep_trials = 65536ULL;
    u64 deep_trials = 4194304ULL;
    u64 seed = UINT64_C(20261205);

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--selftest") == 0) {
            do_selftest = 1;
        } else if (strcmp(argv[i], "--probe-words") == 0) {
            do_words = 1;
        } else if (strcmp(argv[i], "--probe-sfs") == 0) {
            do_sfs = 1;
        } else if (strcmp(argv[i], "--all-lifts") == 0) {
            all_lifts = 1;
        } else if (strcmp(argv[i], "--sweep") == 0 && i + 1 < argc) {
            sweep_trials = strtoull(argv[++i], NULL, 0);
        } else if (strcmp(argv[i], "--trials") == 0 && i + 1 < argc) {
            deep_trials = strtoull(argv[++i], NULL, 0);
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            seed = strtoull(argv[++i], NULL, 0);
        } else if (strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }
    }

    if (!do_selftest && !do_words && !do_sfs) {
        do_selftest = 1;
        do_words = 1;
        do_sfs = 1;
    }

    int num_lifts = all_lifts ? NUM_TOTAL_LIFTS : NUM_PRIMARY_LIFTS;
    PreparedLift lifts[NUM_TOTAL_LIFTS];
    for (int i = 0; i < num_lifts; ++i) {
        prepare_lift(&LIFTS[i], &lifts[i]);
    }

    if (do_selftest) {
        if (run_selftest(lifts, num_lifts, seed) != 0) return 1;
    }
    if (do_words) {
        run_probe_words(lifts, num_lifts, sweep_trials, deep_trials, seed);
    }
    if (do_sfs) {
        run_probe_sfs(lifts, num_lifts, deep_trials, seed);
    }
    return 0;
}
