// Self-contained CUDA tool for R39 18-carrier signed-disjoint hull SMC
// (Tree C early-abort: dW26 -> dW28 -> E24 -> E25 -> E26 -> full 39-round check)
// and R39 SFS W8/W9 neutral-bit collision search.
//
// Self-contained CUDA port of the R39 signed-hull SMC + Tree-C early-abort + SFS W8/W9 search.
//
// Compile examples:
//   nvcc -O3 -arch=sm_61  gpu/research/cuda_r39_hull_sfs.cu -o cuda_r39_hull_sfs
//   nvcc -O3 -arch=sm_89  gpu/research/cuda_r39_hull_sfs.cu -o cuda_r39_hull_sfs
//   nvcc -O3 -arch=sm_120 gpu/research/cuda_r39_hull_sfs.cu -o cuda_r39_hull_sfs
//
// Usage:
//   ./cuda_r39_hull_sfs                       (runs --selftest + quick hull + quick sfs smoke)
//   ./cuda_r39_hull_sfs --selftest            (bit-exact CPU-vs-GPU + 0-lost-hits verification)
//   ./cuda_r39_hull_sfs --hull [options]      (18-carrier signed-disjoint hull SMC)
//   ./cuda_r39_hull_sfs --sfs  [options]      (SFS W8/W9 neutral-bit collision finder)
//   ./cuda_r39_hull_sfs --help                (full option list)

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

#define NR 40
#define HULL_CARRIERS 18
#define NUM_PAIRS 4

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

static const u32 H_IV[8] = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
};

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* ---- Deterministic host+device PRNG (splitmix64 seed + xoshiro128++) ---- */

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

/* ---- Host xoshiro256** RNG for build_carrier (exact match to smc39_signed_hull.c) ---- */

static u64 h_rng_state[4];

static inline u64 rotl64(u64 x, int k) {
    return (x << k) | (x >> (64 - k));
}

static u64 h_random64(void) {
    u64 result = rotl64(h_rng_state[1] * 5, 7) * 9;
    u64 t = h_rng_state[1] << 17;
    h_rng_state[2] ^= h_rng_state[0];
    h_rng_state[3] ^= h_rng_state[1];
    h_rng_state[1] ^= h_rng_state[2];
    h_rng_state[0] ^= h_rng_state[3];
    h_rng_state[2] ^= t;
    h_rng_state[3] = rotl64(h_rng_state[3], 45);
    return result;
}

static inline u32 h_random32(void) {
    return (u32)(h_random64() >> 32);
}

static u64 h_uniform_below(u64 n) {
    u64 threshold = (u64)(-(int64_t)n) % n;
    for (;;) {
        u64 r = h_random64();
        if (r >= threshold) return r % n;
    }
}

static void h_seed_rng(u64 seed) {
    for (int i = 0; i < 4; ++i) {
        u64 z = (seed += UINT64_C(0x9e3779b97f4a7c15));
        z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
        h_rng_state[i] = z ^ (z >> 31);
    }
}

/* ---- Built-in R39 Base Pairs & 18 Signed-Disjoint Carriers ---- */

typedef struct {
    const char *name;
    u32 cv[8];
    u32 mx[16];
    u32 delta[16];
    u32 pin16, pin17;
    u32 mask8, mask9, target8, target9;
} BasePair;

static const BasePair BASE_PAIRS[NUM_PAIRS] = {
    {
        "baseline",
        {0xaa79ff87u, 0x65c5bb49u, 0xd0a84bfdu, 0x90ccc398u,
         0xfac64fb6u, 0x4ff7998au, 0xb1af5ec5u, 0xaa1ed4d5u},
        {0x8334d670u, 0x3813877eu, 0xf19d46d5u, 0x77556fc4u,
         0x902f98c7u, 0x0500282cu, 0xa4235533u, 0x9100e365u,
         0xa76f5fe2u, 0x5eb3226du, 0xdd603088u, 0x00a467b3u,
         0xa95af91eu, 0xb06304adu, 0x43660038u, 0xd80d950fu},
        {0, 0, 0, 0, 0, 0, 0, 0,
         0x40000000u, 0xf7801000u, 0xc0000000u, 0x0601dcd4u,
         0xffefe800u, 0, 0, 0},
        0x9776869eu, 0x771adf7eu,
        0xcc19e60cu, 0xf9983c0fu, 0x087ff000u, 0x03010000u
    },
    {
        "seed_57",
        {0xc0380069u, 0x2e3a01b5u, 0x29052230u, 0x95e85c45u,
         0xf58ba804u, 0x4ffa3d19u, 0x15fcc55au, 0xc399e4bau},
        {0x5b34f9ceu, 0x573ddf26u, 0x4ffbc4dcu, 0x131701d9u,
         0x55d02fb0u, 0x01ae6adau, 0x6c51e5e5u, 0x4c05331bu,
         0xaad09460u, 0x6fb3835fu, 0x44dfd57fu, 0x310477b9u,
         0xaad6fa22u, 0xb01f06c1u, 0x43660040u, 0x4891770fu},
        {0, 0, 0, 0, 0, 0, 0, 0,
         0x40000000u, 0xf7801000u, 0xc0000000u, 0x0601dcd4u,
         0xffefe800u, 0, 0, 0},
        0x9776869eu, 0x771adf7eu,
        0xcc19e60cu, 0xf9983c0fu, 0x087ff000u, 0x03010000u
    },
    {
        "id351",
        {0x39270038u, 0x48b1db34u, 0x2a52ee53u, 0x3ccebf95u,
         0x0c46e14cu, 0x1be67eceu, 0xc419180au, 0xd107377eu},
        {0xe3da7e02u, 0x00325ad5u, 0xac6246b3u, 0x86b50b22u,
         0xe958b1feu, 0x255d831fu, 0xef60aa41u, 0x3370e523u,
         0xb7793b56u, 0x08cfe0c8u, 0x40476f09u, 0x16ecf668u,
         0xe81e9d82u, 0xaa6e62c3u, 0x43768778u, 0x4890b65cu},
        {0, 0, 0, 0, 0, 0, 0, 0,
         0x40000000u, 0xf7801000u, 0xc0000000u, 0x0601dcd4u,
         0xffefe800u, 0, 0, 0},
        0x9776869eu, 0x771adf7eu,
        0xcc19e60cu, 0xf9983c0fu, 0x087ff000u, 0x03010000u
    },
    {
        "table23",
        {0xb21e3e63u, 0xd12deef2u, 0x71a28861u, 0x1c40a0d4u,
         0x15bb07fbu, 0xb326f54cu, 0x020b80ddu, 0x0e6446c1u},
        {0x5ee50e16u, 0xb5a4f02bu, 0xa58b289eu, 0xf713de5du,
         0x3b96d2dbu, 0x215da7e2u, 0x3674669au, 0x2ca65d8du,
         0xa99c40e3u, 0x1fae8a20u, 0x42e88746u, 0x01003fbbu,
         0xe8d6fe22u, 0xb06304c1u, 0x43660040u, 0x4891771fu},
        {0, 0, 0, 0, 0, 0, 0, 0,
         0x40000000u, 0xf7801000u, 0xc0000000u, 0x0601dcd4u,
         0xffefe800u, 0, 0, 0},
        0x9776869eu, 0x771adf7eu,
        0xcc19e60cu, 0xf9983c0fu, 0x087ff000u, 0x03010000u
    },
};

static const BasePair *find_base_pair(const char *name) {
    for (int i = 0; i < NUM_PAIRS; ++i) {
        if (strcmp(BASE_PAIRS[i].name, name) == 0) return &BASE_PAIRS[i];
    }
    return NULL;
}

typedef struct {
    int kind1, row1, bit1, kind2, row2, bit2, expected;
} Relation;

static const Relation TABLE23_RELATIONS18[9] = {
    {0, 17, 16, 0, 18, 16, 0}, {0, 17, 24, 0, 18, 24, 0},
    {0, 17, 26, 0, 18, 26, 0}, {0, 17, 30, 0, 18, 30, 0},
    {0, 18, 10, 0, 17, 21, 0}, {0, 18, 7,  0, 18, 19, 1},
    {0, 18, 9,  0, 18, 18, 1}, {1, 17, 5,  1, 18, 5,  0},
    {1, 17, 19, 1, 18, 19, 0},
};

typedef struct {
    const char *name;
    const char *a18;
    const char *e18;
    const char *e19;
    const char *e20;
    const char *e22;
    const char *e23;
    const char *w24;
    const char *w26;
    int use_relations18;
    int stage0_batches;
    int stage1_batches;
    int stage2_batches;
} CarrierSpec;

#define ROW_EQ  "================================"
#define ROW_A18_C0 "=u=============================="
#define ROW_A18_UN "un=============================="
#define ROW_A18_NN "nn=============================="
#define ROW_E18    "0=======0=====100==000=0=======0"
#define ROW_E19    "============u=============n====="
#define ROW_E20_C0 "======uu=======u================"
#define ROW_E20_7  "=====unu=======u================"
#define ROW_E22_C0 "=u=============================="
#define ROW_E22_NN "nn=============================="
#define ROW_E22_UN "un=============================="
#define ROW_E23_Z  "=0=============================="
#define ROW_W24    "======nn=======n================"
#define ROW_W26    "=n=============================="

/* Exact 18-carrier signed-disjoint hull for the R39 Table-23 family */
static const CarrierSpec HULL18_SPECS[HULL_CARRIERS] = {
    {"C0_strict",                          ROW_A18_C0, ROW_E18, ROW_E19, ROW_E20_C0, ROW_E22_C0, ROW_E23_Z, ROW_W24, ROW_W26, 1, 1, 5, 3},
    {"a18_un_e18fix",                      ROW_A18_UN, ROW_E18, ROW_E19, ROW_E20_C0, ROW_E22_C0, ROW_E23_Z, ROW_W24, ROW_W26, 0, 4, 5, 3},
    {"e22_nn_e23zero",                     ROW_A18_C0, ROW_E18, ROW_E19, ROW_E20_C0, ROW_E22_NN, ROW_E23_Z, ROW_W24, ROW_W26, 1, 1, 5, 3},
    {"e22_un_e23free",                     ROW_A18_C0, ROW_E18, ROW_E19, ROW_E20_C0, ROW_E22_UN, ROW_EQ,    ROW_W24, ROW_W26, 1, 1, 5, 3},
    {"e20_7",                              ROW_A18_C0, ROW_E18, ROW_E19, ROW_E20_7,  ROW_E22_C0, ROW_E23_Z, ROW_W24, ROW_W26, 1, 1, 5, 3},
    {"a18_nn_e18fix",                      ROW_A18_NN, ROW_E18, ROW_E19, ROW_E20_C0, ROW_E22_C0, ROW_E23_Z, ROW_W24, ROW_W26, 0, 4, 5, 3},
    {"a18_un_e18fix+e22_un_e23free",       ROW_A18_UN, ROW_E18, ROW_E19, ROW_E20_C0, ROW_E22_UN, ROW_EQ,    ROW_W24, ROW_W26, 0, 4, 5, 3},
    {"a18_un_e18fix+e20_7",                ROW_A18_UN, ROW_E18, ROW_E19, ROW_E20_7,  ROW_E22_C0, ROW_E23_Z, ROW_W24, ROW_W26, 0, 4, 5, 3},
    {"a18_un_e18fix+e22_nn_e23zero",       ROW_A18_UN, ROW_E18, ROW_E19, ROW_E20_C0, ROW_E22_NN, ROW_E23_Z, ROW_W24, ROW_W26, 0, 4, 5, 3},
    {"e20_7+e22_un_e23zero",               ROW_A18_C0, ROW_E18, ROW_E19, ROW_E20_7,  ROW_E22_UN, ROW_E23_Z, ROW_W24, ROW_W26, 1, 1, 5, 3},
    {"e20_7+e22_nn_e23free",               ROW_A18_C0, ROW_E18, ROW_E19, ROW_E20_7,  ROW_E22_NN, ROW_EQ,    ROW_W24, ROW_W26, 1, 1, 5, 3},
    {"a18_nn_e18fix+e22_un_e23free",       ROW_A18_NN, ROW_E18, ROW_E19, ROW_E20_C0, ROW_E22_UN, ROW_EQ,    ROW_W24, ROW_W26, 0, 4, 5, 3},
    {"a18_nn_e18fix+e22_nn_e23zero",       ROW_A18_NN, ROW_E18, ROW_E19, ROW_E20_C0, ROW_E22_NN, ROW_E23_Z, ROW_W24, ROW_W26, 0, 4, 5, 3},
    {"a18_nn_e18fix+e20_7",                ROW_A18_NN, ROW_E18, ROW_E19, ROW_E20_7,  ROW_E22_C0, ROW_E23_Z, ROW_W24, ROW_W26, 0, 4, 5, 3},
    {"a18_un_e18fix+e20_7+e22_nn_e23zero", ROW_A18_UN, ROW_E18, ROW_E19, ROW_E20_7,  ROW_E22_NN, ROW_E23_Z, ROW_W24, ROW_W26, 0, 4, 5, 3},
    {"a18_un_e18fix+e20_7+e22_un_e23zero", ROW_A18_UN, ROW_E18, ROW_E19, ROW_E20_7,  ROW_E22_UN, ROW_E23_Z, ROW_W24, ROW_W26, 0, 4, 5, 3},
    {"a18_nn_e18fix+e20_7+e22_nn_e23free", ROW_A18_NN, ROW_E18, ROW_E19, ROW_E20_7,  ROW_E22_NN, ROW_EQ,    ROW_W24, ROW_W26, 0, 4, 5, 3},
    {"a18_nn_e18fix+e20_7+e22_un_e23free", ROW_A18_NN, ROW_E18, ROW_E19, ROW_E20_7,  ROW_E22_UN, ROW_EQ,    ROW_W24, ROW_W26, 0, 4, 5, 3},
};

/* ---- Signed cells & SHA-256 trail helpers ---- */

typedef struct {
    u32 fixed_mask;
    u32 fixed_value;
    u32 xor_value;
} Cell;

typedef struct {
    u32 a[NR + 4];
    u32 e[NR + 4];
    u32 w[NR];
} Trail;

typedef struct {
    Trail x, y;
} Pair;

#define A_AT(t, r) ((t)->a[(r) + 4])
#define E_AT(t, r) ((t)->e[(r) + 4])

static Cell parse_cell(const char *pattern) {
    Cell c = {0, 0, 0};
    for (int i = 0; i < 32; ++i) {
        u32 bit = UINT32_C(1) << (31 - i);
        char p = pattern[i];
        if (p == '0' || p == '1' || p == 'u' || p == 'n') c.fixed_mask |= bit;
        if (p == '1' || p == 'u') c.fixed_value |= bit;
        if (p == 'u' || p == 'n') c.xor_value |= bit;
    }
    return c;
}

__host__ __device__ static __forceinline__ int cell_holds(Cell c, u32 x, u32 y) {
    return (x & c.fixed_mask) == c.fixed_value && (x ^ y) == c.xor_value;
}

static void init_carrier_cells(const CarrierSpec *spec, Cell cell_a[NR], Cell cell_e[NR], Cell cell_w[NR]) {
    Cell eq = parse_cell(ROW_EQ);
    for (int row = 0; row < NR; ++row) {
        cell_a[row] = eq;
        cell_e[row] = eq;
        cell_w[row] = eq;
    }
    cell_a[18] = parse_cell(spec->a18);
    cell_e[18] = parse_cell(spec->e18);
    cell_e[19] = parse_cell(spec->e19);
    cell_e[20] = parse_cell(spec->e20);
    cell_e[22] = parse_cell(spec->e22);
    cell_e[23] = parse_cell(spec->e23);
    cell_w[24] = parse_cell(spec->w24);
    cell_w[26] = parse_cell(spec->w26);
}

static void allowed_pairs(Cell c, int bit, int out[4]) {
    for (int i = 0; i < 4; ++i) out[i] = 0;
    unsigned xb_fixed = (c.fixed_mask >> bit) & 1u;
    unsigned xv = (c.fixed_value >> bit) & 1u;
    unsigned d = (c.xor_value >> bit) & 1u;
    for (unsigned x = 0; x <= 1; ++x) {
        if (xb_fixed && x != xv) continue;
        out[(x << 1) | (x ^ d)] = 1;
    }
}

static int cells_disjoint_witness(Cell p, Cell q) {
    for (int b = 31; b >= 0; --b) {
        int ap[4], aq[4];
        allowed_pairs(p, b, ap);
        allowed_pairs(q, b, aq);
        int inter = 0;
        for (int i = 0; i < 4; ++i) inter |= ap[i] & aq[i];
        if (!inter) return 1;
    }
    return 0;
}

static int verify_hull18_disjoint(int *pairs_checked, int *pairs_disjoint) {
    Cell ca[HULL_CARRIERS][NR], ce[HULL_CARRIERS][NR], cw[HULL_CARRIERS][NR];
    for (int i = 0; i < HULL_CARRIERS; ++i) {
        init_carrier_cells(&HULL18_SPECS[i], ca[i], ce[i], cw[i]);
    }
    int checked = 0, ok_count = 0;
    for (int i = 0; i < HULL_CARRIERS; ++i) {
        for (int j = i + 1; j < HULL_CARRIERS; ++j) {
            ++checked;
            int found = 0;
            for (int r = 18; r <= 23 && !found; ++r) {
                if (cells_disjoint_witness(ca[i][r], ca[j][r]) ||
                    cells_disjoint_witness(ce[i][r], ce[j][r])) {
                    found = 1;
                }
            }
            if (found) ++ok_count;
        }
    }
    *pairs_checked = checked;
    *pairs_disjoint = ok_count;
    return checked == ok_count;
}

static void host_sha256_compress(const u32 cv[8], const u32 msg[16], int steps, u32 out_digest[8]) {
    u32 w[64];
    for (int i = 0; i < 16; ++i) w[i] = msg[i];
    for (int i = 16; i < steps; ++i) {
        w[i] = small1(w[i - 2]) + w[i - 7] + small0(w[i - 15]) + w[i - 16];
    }
    u32 a = cv[0], b = cv[1], c = cv[2], d = cv[3];
    u32 e = cv[4], f = cv[5], g = cv[6], h = cv[7];
    for (int r = 0; r < steps; ++r) {
        u32 t1 = h + big1(e) + choose(e, f, g) + H_K[r] + w[r];
        u32 t2 = big0(a) + majority(a, b, c);
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    out_digest[0] = a + cv[0]; out_digest[1] = b + cv[1];
    out_digest[2] = c + cv[2]; out_digest[3] = d + cv[3];
    out_digest[4] = e + cv[4]; out_digest[5] = f + cv[5];
    out_digest[6] = g + cv[6]; out_digest[7] = h + cv[7];
}

static int host_verify_collision_n(const u32 cv[8], const u32 mx[16], const u32 my[16], int steps) {
    int same = 1;
    for (int i = 0; i < 16; ++i) {
        if (mx[i] != my[i]) { same = 0; break; }
    }
    if (same) return 0;
    u32 dx[8], dy[8];
    host_sha256_compress(cv, mx, steps, dx);
    host_sha256_compress(cv, my, steps, dy);
    for (int i = 0; i < 8; ++i) {
        if (dx[i] != dy[i]) return 0;
    }
    return 1;
}

static void host_step(Trail *t, int row) {
    u32 next_e = A_AT(t, row - 4) + E_AT(t, row - 4) + big1(E_AT(t, row - 1))
               + choose(E_AT(t, row - 1), E_AT(t, row - 2), E_AT(t, row - 3))
               + H_K[row] + t->w[row];
    E_AT(t, row) = next_e;
    A_AT(t, row) = next_e - A_AT(t, row - 4) + big0(A_AT(t, row - 1))
                 + majority(A_AT(t, row - 1), A_AT(t, row - 2), A_AT(t, row - 3));
}

static void host_trace(Trail *t, const u32 cv[8], const u32 message[16]) {
    memset(t, 0, sizeof(*t));
    for (int i = 0; i < 4; ++i) {
        A_AT(t, -1 - i) = cv[i];
        E_AT(t, -1 - i) = cv[4 + i];
    }
    for (int i = 0; i < 16; ++i) t->w[i] = message[i];
    for (int i = 16; i < NR; ++i) {
        t->w[i] = small1(t->w[i - 2]) + t->w[i - 7] + small0(t->w[i - 15]) + t->w[i - 16];
    }
    for (int i = 0; i < NR; ++i) host_step(t, i);
}

/* ---- SMC Carrier Builder (rows 18..23, exact match to smc39_signed_hull.c) ---- */

static u32 schedule_difference(const Pair *p, const u32 delta[16], int row) {
    return small1(p->y.w[row - 2]) - small1(p->x.w[row - 2])
         + p->y.w[row - 7] - p->x.w[row - 7]
         + small0(p->y.w[row - 15]) - small0(p->x.w[row - 15])
         + delta[row - 16];
}

typedef struct {
    u32 cx, rx, de, da, dw, cy;
} RowTerms;

static RowTerms row_terms(const Pair *p, const u32 delta[16], int row) {
    RowTerms out;
    u32 rx = A_AT(&p->x, row - 4) + E_AT(&p->x, row - 4) + big1(E_AT(&p->x, row - 1))
           + choose(E_AT(&p->x, row - 1), E_AT(&p->x, row - 2), E_AT(&p->x, row - 3));
    u32 ry = A_AT(&p->y, row - 4) + E_AT(&p->y, row - 4) + big1(E_AT(&p->y, row - 1))
           + choose(E_AT(&p->y, row - 1), E_AT(&p->y, row - 2), E_AT(&p->y, row - 3));
    u32 cx = (u32)(0u - A_AT(&p->x, row - 4)) + big0(A_AT(&p->x, row - 1))
           + majority(A_AT(&p->x, row - 1), A_AT(&p->x, row - 2), A_AT(&p->x, row - 3));
    u32 cy = (u32)(0u - A_AT(&p->y, row - 4)) + big0(A_AT(&p->y, row - 1))
           + majority(A_AT(&p->y, row - 1), A_AT(&p->y, row - 2), A_AT(&p->y, row - 3));
    out.dw = schedule_difference(p, delta, row);
    out.de = ry - rx + out.dw;
    out.da = out.de + cy - cx;
    out.cx = cx;
    out.rx = rx + H_K[row];
    out.cy = cy;
    return out;
}

static void set_row(Pair *p, const u32 delta[16], int row, u32 x_e) {
    RowTerms c = row_terms(p, delta, row);
    E_AT(&p->x, row) = x_e;
    p->x.w[row] = x_e - c.rx;
    A_AT(&p->x, row) = x_e + c.cx;
    E_AT(&p->y, row) = x_e + c.de;
    p->y.w[row] = p->x.w[row] + c.dw;
    A_AT(&p->y, row) = E_AT(&p->y, row) + c.cy;
}

static int addition_can_realize(Cell c, u32 modular_difference) {
    unsigned carries = 1;
    for (int bit = 0; bit < 32; ++bit) {
        unsigned next = 0;
        unsigned db = (modular_difference >> bit) & 1u;
        for (unsigned carry = 0; carry <= 1; ++carry) {
            if (!(carries & (1u << carry))) continue;
            for (unsigned xb = 0; xb <= 1; ++xb) {
                if ((c.fixed_mask >> bit) & 1u) {
                    if (xb != ((c.fixed_value >> bit) & 1u)) continue;
                }
                if ((db ^ carry) != ((c.xor_value >> bit) & 1u)) continue;
                next |= 1u << ((xb & db) | (xb & carry) | (db & carry));
            }
        }
        carries = next;
        if (!carries) return 0;
    }
    return 1;
}

static u32 state_word(const Pair *p, int kind, int row) {
    return kind == 0 ? A_AT(&p->x, row) : E_AT(&p->x, row);
}

static int row_holds(const Pair *p, const Cell cell_a[NR], const Cell cell_e[NR],
                     int use_relations18, int row) {
    if (!cell_holds(cell_a[row], A_AT(&p->x, row), A_AT(&p->y, row))) return 0;
    if (!cell_holds(cell_e[row], E_AT(&p->x, row), E_AT(&p->y, row))) return 0;
    if (p->x.w[row] != p->y.w[row]) return 0;
    if (row == 18 && use_relations18) {
        for (size_t i = 0; i < 9; ++i) {
            Relation r = TABLE23_RELATIONS18[i];
            u32 lhs = (state_word(p, r.kind1, r.row1) >> r.bit1) & 1u;
            u32 rhs = (state_word(p, r.kind2, r.row2) >> r.bit2) & 1u;
            if ((int)(lhs ^ rhs) != r.expected) return 0;
        }
    }
    return 1;
}

static inline void set_row_with_terms(Pair *p, int row, u32 x_e, RowTerms c) {
    E_AT(&p->x, row) = x_e;
    p->x.w[row] = x_e - c.rx;
    A_AT(&p->x, row) = x_e + c.cx;
    E_AT(&p->y, row) = x_e + c.de;
    p->y.w[row] = p->x.w[row] + c.dw;
    A_AT(&p->y, row) = E_AT(&p->y, row) + c.cy;
}

static int propose_precomputed(const Pair *source, RowTerms c, const BasePair *bp,
                               const Cell cell_a[NR], const Cell cell_e[NR],
                               int use_relations18, int row, Pair *candidate) {
    u32 x_e = (h_random32() & ~cell_e[row].fixed_mask) | cell_e[row].fixed_value;
    u32 y_e = x_e + c.de;
    u32 x_a = x_e + c.cx;
    u32 y_a = x_a + c.da;
    if ((x_e ^ y_e) != cell_e[row].xor_value) return 0;
    if ((x_a & cell_a[row].fixed_mask) != cell_a[row].fixed_value) return 0;
    if ((x_a ^ y_a) != cell_a[row].xor_value) return 0;

    *candidate = *source;
    set_row_with_terms(candidate, row, x_e, c);
    if (!row_holds(candidate, cell_a, cell_e, use_relations18, row)) return 0;

    if (row < 23) {
        RowTerms next = row_terms(candidate, bp->delta, row + 1);
        if (next.dw != 0) return 0;
        if (!addition_can_realize(cell_a[row + 1], next.da)) return 0;
        if (!addition_can_realize(cell_e[row + 1], next.de)) return 0;
    }
    if (row < 22 && schedule_difference(candidate, bp->delta, row + 2) != 0) return 0;
    return 1;
}

typedef struct {
    Pair *items;
    size_t count;
    size_t capacity;
} PairVector;

static void append_pair(PairVector *v, const Pair *p) {
    if (v->count == v->capacity) {
        size_t next = v->capacity ? v->capacity * 2 : 4096;
        Pair *grown = (Pair *)realloc(v->items, next * sizeof(*grown));
        if (!grown) { perror("realloc"); exit(2); }
        v->items = grown;
        v->capacity = next;
    }
    v->items[v->count++] = *p;
}

static Pair initial_pair_for(const BasePair *bp) {
    Pair p;
    u32 my[16];
    for (int i = 0; i < 16; ++i) my[i] = bp->mx[i] + bp->delta[i];
    host_trace(&p.x, bp->cv, bp->mx);
    host_trace(&p.y, bp->cv, my);
    set_row(&p, bp->delta, 16, bp->pin16);
    set_row(&p, bp->delta, 17, bp->pin17);
    return p;
}

static int build_carrier(const BasePair *bp, const CarrierSpec *spec,
                         Pair *particles, int particle_count,
                         double *log_probability, size_t survivor_counts[6]) {
    static const int stage_l[6] = {512, 2048, 2048, 128, 256, 4};
    const int stage_batches[6] = {
        spec->stage0_batches, spec->stage1_batches, spec->stage2_batches, 1, 1, 1
    };
    Cell cell_a[NR], cell_e[NR], cell_w[NR];
    init_carrier_cells(spec, cell_a, cell_e, cell_w);

    Pair base = initial_pair_for(bp);
    for (int i = 0; i < particle_count; ++i) particles[i] = base;
    *log_probability = 0.0;

    PairVector pool = {NULL, 0, 0};
    for (int row = 18; row <= 23; ++row) {
        int index = row - 18;
        int draws = stage_l[index] * stage_batches[index];
        pool.count = 0;
        for (int p = 0; p < particle_count; ++p) {
            RowTerms c = row_terms(&particles[p], bp->delta, row);
            if (c.dw != 0) continue;
            for (int d = 0; d < draws; ++d) {
                Pair candidate;
                if (propose_precomputed(&particles[p], c, bp, cell_a, cell_e,
                                        spec->use_relations18, row, &candidate)) {
                    append_pair(&pool, &candidate);
                }
            }
        }
        survivor_counts[index] = pool.count;
        if (pool.count == 0) {
            free(pool.items);
            return 0;
        }
        int fixed_bits = 0;
        for (int b = 0; b < 32; ++b) {
            if ((cell_e[row].fixed_mask >> b) & 1u) ++fixed_bits;
        }
        *log_probability += log2((double)pool.count / ((double)particle_count * draws)) - fixed_bits;
        for (int p = 0; p < particle_count; ++p) {
            particles[p] = pool.items[h_uniform_below(pool.count)];
        }
    }
    free(pool.items);
    return 1;
}

static size_t enumerate_patterns(u32 mask, u32 delta_w, u32 target, u32 *out, size_t cap) {
    u32 subset = 0;
    size_t count = 0;
    do {
        u32 diff = small0(subset + delta_w) - small0(subset);
        if (diff == target) {
            if (out) {
                if (count >= cap) {
                    fprintf(stderr, "pattern buffer overflow\n");
                    exit(2);
                }
                out[count] = subset;
            }
            ++count;
        }
        subset = (subset - mask) & mask;
    } while (subset != 0);
    return count;
}

/* ---- Kernel 1 Data Structures: Compact Particles + Tree C Hull SMC ---- */

typedef struct {
    u32 cx24;
    u32 cx26;
} HotParticle;

typedef struct {
    u32 cx25;
    u32 cy25;
    u32 ax[8];
    u32 ay[8];
    u32 w18_23[6];
} ColdParticle;

typedef struct {
    u32 mask8, mask9;
    u32 n8, n9;
    u32 dW8, dW9;
    u32 dW24_fixed;
    u32 target_dw26;
    u32 target_s1_24;
    u32 target_s1_26;
    u32 wx10_17[8];
    u32 wy10_17[8];
    Cell cell_a[15]; /* rows 24..38 */
    Cell cell_e[15]; /* rows 24..38 */
    Cell cell_w[15]; /* rows 24..38 */
} HullParams;

enum {
    HULL_CNT_PASS_DW26 = 0,
    HULL_CNT_PASS_DW28 = 1,
    HULL_CNT_PASS_E24  = 2,
    HULL_CNT_PASS_E25  = 3,
    HULL_CNT_PASS_E26  = 4,
    HULL_CNT_HITS39    = 5,
    HULL_CNT_REC39     = 6,
    HULL_CNT_LOW8      = 7,
    HULL_CNT_LOW12     = 8,
    HULL_CNT_LOW16     = 9,
    HULL_CNT_FULL      = 10,
    HULL_CNT_XOR_CKSUM = 11,
    HULL_CNT_NUM       = 12
};

static void build_hull_params(const BasePair *bp, const CarrierSpec *spec,
                              u32 n8, u32 n9, HullParams *hp) {
    memset(hp, 0, sizeof(*hp));
    Trail tx, ty;
    u32 my[16];
    for (int i = 0; i < 16; ++i) my[i] = bp->mx[i] + bp->delta[i];
    host_trace(&tx, bp->cv, bp->mx);
    host_trace(&ty, bp->cv, my);

    hp->mask8 = bp->mask8;
    hp->mask9 = bp->mask9;
    hp->n8 = n8;
    hp->n9 = n9;
    hp->dW8 = bp->delta[8];
    hp->dW9 = bp->delta[9];
    u32 dW17 = bp->pin17 + (ty.w[17] - tx.w[17]) - bp->pin17; /* ty.w[17] - tx.w[17] */
    /* Note: set_row(&p, 17, bp->pin17) preserves p->y.w[17] - p->x.w[17] == schedule_difference(17) == ty.w[17] - tx.w[17] */
    hp->dW24_fixed = dW17 + bp->target9 + hp->dW8;
    hp->target_dw26 = (u32)(0u - dW17);

    u32 d_c26 = small0(ty.w[11]) - small0(tx.w[11]) + bp->delta[10];
    hp->target_s1_24 = hp->target_dw26 - d_c26;

    u32 d_c28 = small0(ty.w[13]) - small0(tx.w[13]) + bp->delta[12];
    hp->target_s1_26 = (u32)(0u - d_c28);

    for (int i = 0; i < 8; ++i) {
        hp->wx10_17[i] = tx.w[10 + i];
        hp->wy10_17[i] = ty.w[10 + i];
    }

    Cell ca[NR], ce[NR], cw[NR];
    init_carrier_cells(spec, ca, ce, cw);
    for (int r = 24; r <= 38; ++r) {
        hp->cell_a[r - 24] = ca[r];
        hp->cell_e[r - 24] = ce[r];
        hp->cell_w[r - 24] = cw[r];
    }
}

static void pack_particles(const Pair *particles, int particle_count,
                           HotParticle *hot, ColdParticle *cold) {
    for (int i = 0; i < particle_count; ++i) {
        const Pair *p = &particles[i];
        hot[i].cx24 = small1(p->x.w[22]) + p->x.w[17];
        hot[i].cx26 = p->x.w[19] + small0(p->x.w[11]) + p->x.w[10];

        cold[i].cx25 = small1(p->x.w[23]) + p->x.w[18] + small0(p->x.w[10]);
        cold[i].cy25 = small1(p->y.w[23]) + p->y.w[18] + small0(p->y.w[10]);
        for (int k = 0; k < 4; ++k) {
            cold[i].ax[k]     = A_AT(&p->x, 23 - k);
            cold[i].ax[4 + k] = E_AT(&p->x, 23 - k);
            cold[i].ay[k]     = A_AT(&p->y, 23 - k);
            cold[i].ay[4 + k] = E_AT(&p->y, 23 - k);
        }
        for (int k = 0; k < 6; ++k) {
            cold[i].w18_23[k] = p->x.w[18 + k];
        }
    }
}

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

__host__ __device__ static __forceinline__ void sha_step_pair(
        u32 ax[8], u32 ay[8], u32 wx, u32 wy, u32 k_val) {
    u32 tx1 = ax[7] + big1(ax[4]) + choose(ax[4], ax[5], ax[6]) + k_val + wx;
    u32 tx2 = big0(ax[0]) + majority(ax[0], ax[1], ax[2]);
    u32 ty1 = ay[7] + big1(ay[4]) + choose(ay[4], ay[5], ay[6]) + k_val + wy;
    u32 ty2 = big0(ay[0]) + majority(ay[0], ay[1], ay[2]);

    ax[7] = ax[6]; ax[6] = ax[5]; ax[5] = ax[4]; ax[4] = ax[3] + tx1;
    ax[3] = ax[2]; ax[2] = ax[1]; ax[1] = ax[0]; ax[0] = tx1 + tx2;

    ay[7] = ay[6]; ay[6] = ay[5]; ay[5] = ay[4]; ay[4] = ay[3] + ty1;
    ay[3] = ay[2]; ay[2] = ay[1]; ay[1] = ay[0]; ay[0] = ty1 + ty2;
}

/* Shared host+device Tree-C trial evaluator for bit-exact CPU-vs-GPU parity */
__host__ __device__ static __forceinline__ void eval_hull_trial_tree_c(
        const HullParams *hp,
        const HotParticle *hot,
        const ColdParticle *cold,
        const u32 *pat8,
        const u32 *pat9,
        u32 particle_count,
        Rng128 *rng,
        u32 *c_dw26, u32 *c_dw28, u32 *c_e24, u32 *c_e25, u32 *c_e26,
        u32 *c_hits39, u32 *c_rec39,
        u32 *c_low8, u32 *c_low12, u32 *c_low16, u32 *c_full,
        u64 *xor_cksum,
        const u32 *k_tbl) {
    u32 r0 = rng128_next(rng);
    u32 r1 = rng128_next(rng);
    u32 r2 = rng128_next(rng);
    u32 r3 = rng128_next(rng);
    u32 r4 = rng128_next(rng);

    u32 pid  = fast_range32(r2, particle_count);
    u32 idx8 = fast_range32(r3, hp->n8);
    u32 idx9 = fast_range32(r4, hp->n9);

    u32 wx8 = pat8[idx8] | (r0 & ~hp->mask8);
    u32 wx9 = pat9[idx9] | (r1 & ~hp->mask9);

    HotParticle hp_p = hot[pid];

    /* Checkpoint 1: dW26 == target_dw26 (kills 99.61%) */
    u32 wx24 = hp_p.cx24 + small0(wx9) + wx8;
    u32 wy24 = wx24 + hp->dW24_fixed;
    if ((small1(wy24) - small1(wx24)) != hp->target_s1_24) return;
    ++(*c_dw26);

    /* Checkpoint 2: dW28 == 0 (kills 93.0% of C1 survivors) */
    u32 wx26 = small1(wx24) + hp_p.cx26;
    u32 wy26 = wx26 + hp->target_dw26;
    if ((small1(wy26) - small1(wx26)) != hp->target_s1_26) return;
    ++(*c_dw28);

    /* Checkpoint 3: Step 24 (A24 == A24' && E24 == E24') */
    ColdParticle cp = cold[pid];
    u32 ax[8], ay[8];
    for (int i = 0; i < 8; ++i) {
        ax[i] = cp.ax[i];
        ay[i] = cp.ay[i];
    }

    sha_step_pair(ax, ay, wx24, wy24, k_tbl[24]);
    if (ax[0] != ay[0] || ax[4] != ay[4]) return;
    ++(*c_e24);
    int rec_ok = cell_holds(hp->cell_a[0], ax[0], ay[0]) &
                 cell_holds(hp->cell_e[0], ax[4], ay[4]) &
                 cell_holds(hp->cell_w[0], wx24, wy24);

    /* Checkpoint 4: W25 + Step 25 */
    u32 wy9 = wx9 + hp->dW9;
    u32 wx25 = cp.cx25 + wx9;
    u32 wy25 = cp.cy25 + wy9;
    sha_step_pair(ax, ay, wx25, wy25, k_tbl[25]);
    if (ax[0] != ay[0] || ax[4] != ay[4]) return;
    ++(*c_e25);
    rec_ok &= cell_holds(hp->cell_a[1], ax[0], ay[0]) &
              cell_holds(hp->cell_e[1], ax[4], ay[4]) &
              cell_holds(hp->cell_w[1], wx25, wy25);

    /* Checkpoint 5: Step 26 */
    sha_step_pair(ax, ay, wx26, wy26, k_tbl[26]);
    if (ax[0] != ay[0] || ax[4] != ay[4]) return;
    ++(*c_e26);
    rec_ok &= cell_holds(hp->cell_a[2], ax[0], ay[0]) &
              cell_holds(hp->cell_e[2], ax[4], ay[4]) &
              cell_holds(hp->cell_w[2], wx26, wy26);

    /* Full 27..38 + W39 verification (only ~0.013% of trials!) */
    u32 wx[NR], wy[NR];
    wx[8] = wx8; wy[8] = wx8 + hp->dW8;
    wx[9] = wx9; wy[9] = wy9;
    for (int i = 0; i < 8; ++i) {
        wx[10 + i] = hp->wx10_17[i];
        wy[10 + i] = hp->wy10_17[i];
    }
    for (int i = 0; i < 6; ++i) {
        wx[18 + i] = cp.w18_23[i];
        wy[18 + i] = cp.w18_23[i];
    }
    wx[24] = wx24; wy[24] = wy24;
    wx[25] = wx25; wy[25] = wy25;
    wx[26] = wx26; wy[26] = wy26;

    for (int row = 27; row <= 38; ++row) {
        wx[row] = small1(wx[row - 2]) + wx[row - 7] + small0(wx[row - 15]) + wx[row - 16];
        wy[row] = small1(wy[row - 2]) + wy[row - 7] + small0(wy[row - 15]) + wy[row - 16];
        sha_step_pair(ax, ay, wx[row], wy[row], k_tbl[row]);
        rec_ok &= cell_holds(hp->cell_a[row - 24], ax[0], ay[0]) &
                  cell_holds(hp->cell_e[row - 24], ax[4], ay[4]) &
                  cell_holds(hp->cell_w[row - 24], wx[row], wy[row]);
    }

    u32 diff = 0;
    for (int i = 0; i < 8; ++i) diff |= ax[i] ^ ay[i];
    if (diff != 0) return;

    ++(*c_hits39);
    if (rec_ok) ++(*c_rec39);

    u32 wx39 = small1(wx[37]) + wx[32] + small0(wx[24]) + wx[23];
    u32 wy39 = small1(wy[37]) + wy[32] + small0(wy[24]) + wy[23];
    u32 extra = wx39 ^ wy39;
    if ((extra & 0xffu) == 0u) ++(*c_low8);
    if ((extra & 0xfffu) == 0u) ++(*c_low12);
    if ((extra & 0xffffu) == 0u) ++(*c_low16);
    if (extra == 0u) ++(*c_full);
    *xor_cksum ^= (((u64)wx24 << 32) | (u64)pid) ^ ((u64)wx8 << 16) ^ (u64)wx9;
}

__global__ void kernel_hull_tree_c(
        HullParams hp,
        const HotParticle * __restrict__ hot,
        const ColdParticle * __restrict__ cold,
        const u32 * __restrict__ d_pat8,
        const u32 * __restrict__ d_pat9,
        u32 particle_count,
        u64 seed,
        u64 total_trials,
        unsigned long long *d_counts) {
    extern __shared__ u32 smem[];
    u32 *s_pat8 = smem;
    u32 *s_pat9 = smem + hp.n8;

    for (u32 i = threadIdx.x; i < hp.n8; i += blockDim.x) {
        s_pat8[i] = d_pat8[i];
    }
    for (u32 i = threadIdx.x; i < hp.n9; i += blockDim.x) {
        s_pat9[i] = d_pat9[i];
    }
    __syncthreads();

    u64 tid = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    u64 nthreads = (u64)gridDim.x * (u64)blockDim.x;
    u64 base_iters = total_trials / nthreads;
    u64 rem = total_trials % nthreads;
    u64 my_iters = base_iters + (tid < rem ? 1ULL : 0ULL);

    Rng128 rng;
    rng128_seed(&rng, seed, tid);

    u32 c_dw26 = 0, c_dw28 = 0, c_e24 = 0, c_e25 = 0, c_e26 = 0;
    u32 c_hits39 = 0, c_rec39 = 0;
    u32 c_low8 = 0, c_low12 = 0, c_low16 = 0, c_full = 0;
    u64 xor_cksum = 0;

    for (u64 it = 0; it < my_iters; ++it) {
        eval_hull_trial_tree_c(&hp, hot, cold, s_pat8, s_pat9, particle_count, &rng,
                               &c_dw26, &c_dw28, &c_e24, &c_e25, &c_e26,
                               &c_hits39, &c_rec39,
                               &c_low8, &c_low12, &c_low16, &c_full,
                               &xor_cksum, D_K);
    }

    u64 r_dw26   = warp_reduce_sum_u64((u64)c_dw26);
    u64 r_dw28   = warp_reduce_sum_u64((u64)c_dw28);
    u64 r_e24    = warp_reduce_sum_u64((u64)c_e24);
    u64 r_e25    = warp_reduce_sum_u64((u64)c_e25);
    u64 r_e26    = warp_reduce_sum_u64((u64)c_e26);
    u64 r_hits39 = warp_reduce_sum_u64((u64)c_hits39);
    u64 r_rec39  = warp_reduce_sum_u64((u64)c_rec39);
    u64 r_low8   = warp_reduce_sum_u64((u64)c_low8);
    u64 r_low12  = warp_reduce_sum_u64((u64)c_low12);
    u64 r_low16  = warp_reduce_sum_u64((u64)c_low16);
    u64 r_full   = warp_reduce_sum_u64((u64)c_full);
    u64 r_cksum  = warp_reduce_xor_u64(xor_cksum);

    if ((threadIdx.x & 31u) == 0u) {
        if (r_dw26)   atomicAdd(&d_counts[HULL_CNT_PASS_DW26], (unsigned long long)r_dw26);
        if (r_dw28)   atomicAdd(&d_counts[HULL_CNT_PASS_DW28], (unsigned long long)r_dw28);
        if (r_e24)    atomicAdd(&d_counts[HULL_CNT_PASS_E24],  (unsigned long long)r_e24);
        if (r_e25)    atomicAdd(&d_counts[HULL_CNT_PASS_E25],  (unsigned long long)r_e25);
        if (r_e26)    atomicAdd(&d_counts[HULL_CNT_PASS_E26],  (unsigned long long)r_e26);
        if (r_hits39) atomicAdd(&d_counts[HULL_CNT_HITS39],    (unsigned long long)r_hits39);
        if (r_rec39)  atomicAdd(&d_counts[HULL_CNT_REC39],     (unsigned long long)r_rec39);
        if (r_low8)   atomicAdd(&d_counts[HULL_CNT_LOW8],      (unsigned long long)r_low8);
        if (r_low12)  atomicAdd(&d_counts[HULL_CNT_LOW12],     (unsigned long long)r_low12);
        if (r_low16)  atomicAdd(&d_counts[HULL_CNT_LOW16],     (unsigned long long)r_low16);
        if (r_full)   atomicAdd(&d_counts[HULL_CNT_FULL],      (unsigned long long)r_full);
        if (r_cksum)  atomicXor(&d_counts[HULL_CNT_XOR_CKSUM], (unsigned long long)r_cksum);
    }
}

/* Host reference unpruned evaluator (exact full 24..38 trace on every trial) */
static void cpu_hull_reference(
        const HullParams *hp,
        const HotParticle *hot,
        const ColdParticle *cold,
        const Pair *particles,
        const u32 *pat8,
        const u32 *pat9,
        u32 particle_count,
        u32 grid, u32 block,
        u64 seed, u64 total_trials,
        u64 pruned_out[HULL_CNT_NUM],
        u64 unpruned_hits_out[6]) {
    memset(pruned_out, 0, sizeof(u64) * HULL_CNT_NUM);
    memset(unpruned_hits_out, 0, sizeof(u64) * 6); /* hits39, rec39, low8, low12, low16, full */

    u64 nthreads = (u64)grid * (u64)block;
    u64 base_iters = total_trials / nthreads;
    u64 rem = total_trials % nthreads;

    for (u64 tid = 0; tid < nthreads; ++tid) {
        u64 my_iters = base_iters + (tid < rem ? 1ULL : 0ULL);
        Rng128 rng_pruned, rng_unpruned;
        rng128_seed(&rng_pruned, seed, tid);
        rng_unpruned = rng_pruned;

        u32 c_dw26 = 0, c_dw28 = 0, c_e24 = 0, c_e25 = 0, c_e26 = 0;
        u32 c_hits39 = 0, c_rec39 = 0;
        u32 c_low8 = 0, c_low12 = 0, c_low16 = 0, c_full = 0;
        u64 xor_cksum = 0;

        for (u64 it = 0; it < my_iters; ++it) {
            eval_hull_trial_tree_c(hp, hot, cold, pat8, pat9, particle_count, &rng_pruned,
                                   &c_dw26, &c_dw28, &c_e24, &c_e25, &c_e26,
                                   &c_hits39, &c_rec39,
                                   &c_low8, &c_low12, &c_low16, &c_full,
                                   &xor_cksum, H_K);

            /* Independent full unpruned trace from Pair particles[pid] */
            u32 r0 = rng128_next(&rng_unpruned);
            u32 r1 = rng128_next(&rng_unpruned);
            u32 r2 = rng128_next(&rng_unpruned);
            u32 r3 = rng128_next(&rng_unpruned);
            u32 r4 = rng128_next(&rng_unpruned);
            u32 pid  = fast_range32(r2, particle_count);
            u32 idx8 = fast_range32(r3, hp->n8);
            u32 idx9 = fast_range32(r4, hp->n9);

            const Pair *p = &particles[pid];
            u32 wx[NR], wy[NR];
            memcpy(wx, p->x.w, 24 * sizeof(u32));
            memcpy(wy, p->y.w, 24 * sizeof(u32));
            wx[8] = pat8[idx8] | (r0 & ~hp->mask8);
            wx[9] = pat9[idx9] | (r1 & ~hp->mask9);
            wy[8] = wx[8] + hp->dW8;
            wy[9] = wx[9] + hp->dW9;
            for (int r = 24; r < NR; ++r) {
                wx[r] = small1(wx[r - 2]) + wx[r - 7] + small0(wx[r - 15]) + wx[r - 16];
                wy[r] = small1(wy[r - 2]) + wy[r - 7] + small0(wy[r - 15]) + wy[r - 16];
            }
            u32 ax[8] = {A_AT(&p->x, 23), A_AT(&p->x, 22), A_AT(&p->x, 21), A_AT(&p->x, 20),
                         E_AT(&p->x, 23), E_AT(&p->x, 22), E_AT(&p->x, 21), E_AT(&p->x, 20)};
            u32 ay[8] = {A_AT(&p->y, 23), A_AT(&p->y, 22), A_AT(&p->y, 21), A_AT(&p->y, 20),
                         E_AT(&p->y, 23), E_AT(&p->y, 22), E_AT(&p->y, 21), E_AT(&p->y, 20)};
            int rec_ok = 1;
            for (int r = 24; r <= 38; ++r) {
                sha_step_pair(ax, ay, wx[r], wy[r], H_K[r]);
                rec_ok &= cell_holds(hp->cell_a[r - 24], ax[0], ay[0]);
                rec_ok &= cell_holds(hp->cell_e[r - 24], ax[4], ay[4]);
                rec_ok &= cell_holds(hp->cell_w[r - 24], wx[r], wy[r]);
            }
            u32 diff = 0;
            for (int i = 0; i < 8; ++i) diff |= ax[i] ^ ay[i];
            if (diff == 0) {
                ++unpruned_hits_out[0];
                if (rec_ok) ++unpruned_hits_out[1];
                u32 extra = wx[39] ^ wy[39];
                if ((extra & 0xffu) == 0u) ++unpruned_hits_out[2];
                if ((extra & 0xfffu) == 0u) ++unpruned_hits_out[3];
                if ((extra & 0xffffu) == 0u) ++unpruned_hits_out[4];
                if (extra == 0u) ++unpruned_hits_out[5];
            }
        }
        pruned_out[HULL_CNT_PASS_DW26] += c_dw26;
        pruned_out[HULL_CNT_PASS_DW28] += c_dw28;
        pruned_out[HULL_CNT_PASS_E24]  += c_e24;
        pruned_out[HULL_CNT_PASS_E25]  += c_e25;
        pruned_out[HULL_CNT_PASS_E26]  += c_e26;
        pruned_out[HULL_CNT_HITS39]    += c_hits39;
        pruned_out[HULL_CNT_REC39]     += c_rec39;
        pruned_out[HULL_CNT_LOW8]      += c_low8;
        pruned_out[HULL_CNT_LOW12]     += c_low12;
        pruned_out[HULL_CNT_LOW16]     += c_low16;
        pruned_out[HULL_CNT_FULL]      += c_full;
        pruned_out[HULL_CNT_XOR_CKSUM] ^= xor_cksum;
    }
}

/* ---- Kernel 2 Data Structures: SFS W8/W9 Neutral-Bit Collision Finder ---- */

typedef struct {
    u32 mask8, mask9;
    u32 n8, n9;
    u32 wx0_8, wx0_9;
    u32 dW8, dW9;
    u32 dW24, dW26;
    u32 c24_base, w26_base;
    u32 target_s1_24, target_s1_26;
    u32 c25_x_base, c25_y_base;
    u32 ax_init[8], ay_init[8];
    u32 wx10_23[14], wy10_23[14];
    int free_only;
} SfsParams;

typedef struct {
    u32 w8;
    u32 w9;
    u32 w24_xor;
    u64 tid;
    u64 iter;
} SfsWitness;

enum {
    SFS_CNT_GATE1_DW26 = 0,
    SFS_CNT_GATE2_DW28 = 1,
    SFS_CNT_GATE3_S27  = 2,
    SFS_CNT_HITS39     = 3,
    SFS_CNT_XOR_CKSUM  = 4,
    SFS_CNT_NUM        = 5
};

static void build_sfs_params(const BasePair *bp, u32 n8, u32 n9, int free_only, SfsParams *sp) {
    memset(sp, 0, sizeof(*sp));
    Trail tx, ty;
    u32 my[16];
    for (int i = 0; i < 16; ++i) my[i] = bp->mx[i] + bp->delta[i];
    host_trace(&tx, bp->cv, bp->mx);
    host_trace(&ty, bp->cv, my);

    sp->mask8 = bp->mask8;
    sp->mask9 = bp->mask9;
    sp->n8 = n8;
    sp->n9 = n9;
    sp->wx0_8 = tx.w[8];
    sp->wx0_9 = tx.w[9];
    sp->dW8 = bp->delta[8];
    sp->dW9 = bp->delta[9];
    sp->dW24 = ty.w[24] - tx.w[24];
    sp->dW26 = ty.w[26] - tx.w[26];
    sp->c24_base = small1(tx.w[22]) + tx.w[17];
    sp->w26_base = tx.w[19] + small0(tx.w[11]) + tx.w[10];

    u32 t11 = small0(ty.w[11]) - small0(tx.w[11]);
    sp->target_s1_24 = sp->dW26 - (ty.w[19] - tx.w[19]) - t11 - bp->delta[10];
    sp->target_s1_26 = (u32)(0u - (small0(ty.w[13]) - small0(tx.w[13]) + bp->delta[12]));

    sp->c25_x_base = small1(tx.w[23]) + tx.w[18] + small0(tx.w[10]);
    sp->c25_y_base = small1(ty.w[23]) + ty.w[18] + small0(ty.w[10]);

    for (int i = 0; i < 4; ++i) {
        sp->ax_init[i]     = A_AT(&tx, 23 - i);
        sp->ax_init[4 + i] = E_AT(&tx, 23 - i);
        sp->ay_init[i]     = A_AT(&ty, 23 - i);
        sp->ay_init[4 + i] = E_AT(&ty, 23 - i);
    }
    for (int i = 0; i < 14; ++i) {
        sp->wx10_23[i] = tx.w[10 + i];
        sp->wy10_23[i] = ty.w[10 + i];
    }
    sp->free_only = free_only;
}

__host__ __device__ static __forceinline__ int eval_sfs_trial(
        const SfsParams *sp,
        const u32 *pat8,
        const u32 *pat9,
        Rng128 *rng,
        u32 *c_gate1, u32 *c_gate2, u32 *c_gate3, u32 *c_hits39,
        u64 *xor_cksum,
        u32 *out_w8, u32 *out_w9, u32 *out_w24_xor,
        const u32 *k_tbl) {
    u32 r0 = rng128_next(rng);
    u32 r1 = rng128_next(rng);
    u32 w8, w9;
    if (sp->free_only) {
        w8 = (sp->wx0_8 & sp->mask8) | (r0 & ~sp->mask8);
        w9 = (sp->wx0_9 & sp->mask9) | (r1 & ~sp->mask9);
    } else {
        u32 r2 = rng128_next(rng);
        u32 r3 = rng128_next(rng);
        u32 idx8 = fast_range32(r2, sp->n8);
        u32 idx9 = fast_range32(r3, sp->n9);
        w8 = pat8[idx8] | (r0 & ~sp->mask8);
        w9 = pat9[idx9] | (r1 & ~sp->mask9);
    }

    if (w8 == sp->wx0_8 && w9 == sp->wx0_9) return 0;

    u32 w24_x = sp->c24_base + small0(w9) + w8;
    u32 w24_y = w24_x + sp->dW24;

    /* Gate 1: dW26 */
    if ((small1(w24_y) - small1(w24_x)) != sp->target_s1_24) return 0;
    ++(*c_gate1);

    /* Gate 2: dW28 */
    u32 w26_x = small1(w24_x) + sp->w26_base;
    u32 w26_y = w26_x + sp->dW26;
    if ((small1(w26_y) - small1(w26_x)) != sp->target_s1_26) return 0;
    ++(*c_gate2);

    /* Gate 3: Steps 24..26 -> S27_x == S27_y */
    u32 ax[8], ay[8];
    for (int i = 0; i < 8; ++i) {
        ax[i] = sp->ax_init[i];
        ay[i] = sp->ay_init[i];
    }
    sha_step_pair(ax, ay, w24_x, w24_y, k_tbl[24]);
    if (ax[0] != ay[0] || ax[4] != ay[4]) return 0;

    u32 w9_y = w9 + sp->dW9;
    u32 w25_x = sp->c25_x_base + w9;
    u32 w25_y = sp->c25_y_base + w9_y;
    sha_step_pair(ax, ay, w25_x, w25_y, k_tbl[25]);
    if (ax[0] != ay[0] || ax[4] != ay[4]) return 0;

    sha_step_pair(ax, ay, w26_x, w26_y, k_tbl[26]);
    if (ax[0] != ay[0] || ax[4] != ay[4]) return 0;
    ++(*c_gate3);

    /* Full 27..38 replay verification */
    u32 wx[39], wy[39];
    wx[8] = w8; wy[8] = w8 + sp->dW8;
    wx[9] = w9; wy[9] = w9_y;
    for (int i = 0; i < 14; ++i) {
        wx[10 + i] = sp->wx10_23[i];
        wy[10 + i] = sp->wy10_23[i];
    }
    wx[24] = w24_x; wy[24] = w24_y;
    wx[25] = w25_x; wy[25] = w25_y;
    wx[26] = w26_x; wy[26] = w26_y;

    for (int r = 27; r <= 38; ++r) {
        wx[r] = small1(wx[r - 2]) + wx[r - 7] + small0(wx[r - 15]) + wx[r - 16];
        wy[r] = small1(wy[r - 2]) + wy[r - 7] + small0(wy[r - 15]) + wy[r - 16];
        sha_step_pair(ax, ay, wx[r], wy[r], k_tbl[r]);
    }
    u32 diff = 0;
    for (int i = 0; i < 8; ++i) diff |= ax[i] ^ ay[i];
    if (diff != 0) return 0;

    ++(*c_hits39);
    *xor_cksum ^= ((u64)w8 << 32) | (u64)w9;
    *out_w8 = w8;
    *out_w9 = w9;
    *out_w24_xor = w24_x ^ w24_y;
    return 1;
}

__global__ void kernel_sfs_w8_w9(
        SfsParams sp,
        const u32 * __restrict__ d_pat8,
        const u32 * __restrict__ d_pat9,
        u64 seed,
        u64 total_trials,
        unsigned long long *d_counts,
        SfsWitness *d_wits,
        u32 *d_wit_count,
        u32 max_wits) {
    extern __shared__ u32 smem[];
    u32 *s_pat8 = smem;
    u32 *s_pat9 = smem + sp.n8;

    if (!sp.free_only) {
        for (u32 i = threadIdx.x; i < sp.n8; i += blockDim.x) s_pat8[i] = d_pat8[i];
        for (u32 i = threadIdx.x; i < sp.n9; i += blockDim.x) s_pat9[i] = d_pat9[i];
        __syncthreads();
    }

    u64 tid = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    u64 nthreads = (u64)gridDim.x * (u64)blockDim.x;
    u64 base_iters = total_trials / nthreads;
    u64 rem = total_trials % nthreads;
    u64 my_iters = base_iters + (tid < rem ? 1ULL : 0ULL);

    Rng128 rng;
    rng128_seed(&rng, seed, tid);

    u32 c_g1 = 0, c_g2 = 0, c_g3 = 0, c_hits = 0;
    u64 xor_cksum = 0;

    for (u64 it = 0; it < my_iters; ++it) {
        u32 w8 = 0, w9 = 0, w24_xor = 0;
        if (eval_sfs_trial(&sp, s_pat8, s_pat9, &rng,
                           &c_g1, &c_g2, &c_g3, &c_hits, &xor_cksum,
                           &w8, &w9, &w24_xor, D_K)) {
            if (*d_wit_count < max_wits) {
                u32 slot = atomicAdd(d_wit_count, 1u);
                if (slot < max_wits) {
                    d_wits[slot].w8 = w8;
                    d_wits[slot].w9 = w9;
                    d_wits[slot].w24_xor = w24_xor;
                    d_wits[slot].tid = tid;
                    d_wits[slot].iter = it;
                }
            }
        }
    }

    u64 r_g1    = warp_reduce_sum_u64((u64)c_g1);
    u64 r_g2    = warp_reduce_sum_u64((u64)c_g2);
    u64 r_g3    = warp_reduce_sum_u64((u64)c_g3);
    u64 r_hits  = warp_reduce_sum_u64((u64)c_hits);
    u64 r_cksum = warp_reduce_xor_u64(xor_cksum);

    if ((threadIdx.x & 31u) == 0u) {
        if (r_g1)    atomicAdd(&d_counts[SFS_CNT_GATE1_DW26], (unsigned long long)r_g1);
        if (r_g2)    atomicAdd(&d_counts[SFS_CNT_GATE2_DW28], (unsigned long long)r_g2);
        if (r_g3)    atomicAdd(&d_counts[SFS_CNT_GATE3_S27],  (unsigned long long)r_g3);
        if (r_hits)  atomicAdd(&d_counts[SFS_CNT_HITS39],     (unsigned long long)r_hits);
        if (r_cksum) atomicXor(&d_counts[SFS_CNT_XOR_CKSUM],  (unsigned long long)r_cksum);
    }
}

/* Host SFS reconstruction & independent 39-round verification (from audit_b_levers.py) */
static int reconstruct_and_verify_sfs(
        const BasePair *bp, u32 new_w8, u32 new_w9,
        u32 out_cv[8], u32 out_mx[16], u32 out_my[16]) {
    Trail tx0, ty0;
    u32 my0[16];
    for (int i = 0; i < 16; ++i) my0[i] = bp->mx[i] + bp->delta[i];
    host_trace(&tx0, bp->cv, bp->mx);
    host_trace(&ty0, bp->cv, my0);

    u32 wR[24], wL[24];
    for (int i = 0; i < 24; ++i) {
        wR[i] = tx0.w[i];
        wL[i] = ty0.w[i];
    }
    wR[8] = new_w8;
    wL[8] = new_w8 + bp->delta[8];
    wR[9] = new_w9;
    wL[9] = new_w9 + bp->delta[9];

    /* Triangular backward solve W7..W0 from W23..W16 */
    for (int r = 7; r >= 0; --r) {
        int t = r + 16;
        wR[r] = wR[t] - small1(wR[t - 2]) - wR[t - 7] - small0(wR[t - 15]);
        wL[r] = wL[t] - small1(wL[t - 2]) - wL[t - 7] - small0(wL[t - 15]);
    }
    for (int r = 0; r < 8; ++r) {
        if (wR[r] != wL[r]) return 0;
    }

    /* Adjust E5 and E4 to absorb W9 and W8 changes while locking S8..S23 */
    u32 c8 = new_w8 - tx0.w[8];
    u32 c9 = new_w9 - tx0.w[9];
    u32 e5_new = E_AT(&tx0, 5) - c9;
    u32 dch8 = choose(E_AT(&tx0, 7), E_AT(&tx0, 6), e5_new)
             - choose(E_AT(&tx0, 7), E_AT(&tx0, 6), E_AT(&tx0, 5));
    u32 e4_new = E_AT(&tx0, 4) - c8 - dch8;

    u32 a = A_AT(&tx0, 7), b = A_AT(&tx0, 6), c = A_AT(&tx0, 5), d = A_AT(&tx0, 4);
    u32 e = E_AT(&tx0, 7), f = E_AT(&tx0, 6), g = e5_new,        h = e4_new;

    /* Invert compression steps 7 down to 0 to recover CV */
    for (int r = 7; r >= 0; --r) {
        u32 pa = b, pb = c, pc = d;
        u32 pe = f, pf = g, pg = h;
        u32 t2 = big0(pa) + majority(pa, pb, pc);
        u32 t1 = a - t2;
        u32 pd = e - t1;
        u32 ph = t1 - big1(pe) - choose(pe, pf, pg) - H_K[r] - wR[r];
        a = pa; b = pb; c = pc; d = pd;
        e = pe; f = pf; g = pg; h = ph;
    }
    out_cv[0] = a; out_cv[1] = b; out_cv[2] = c; out_cv[3] = d;
    out_cv[4] = e; out_cv[5] = f; out_cv[6] = g; out_cv[7] = h;
    for (int i = 0; i < 16; ++i) {
        out_mx[i] = wR[i];
        out_my[i] = wL[i];
    }

    if (!host_verify_collision_n(out_cv, out_mx, out_my, 39)) return 0;

    /* Verify steps 8..23 and W10..23 are 100% preserved in both lanes */
    Trail txn, tyn;
    host_trace(&txn, out_cv, out_mx);
    host_trace(&tyn, out_cv, out_my);
    for (int r = 8; r <= 23; ++r) {
        if (A_AT(&txn, r) != A_AT(&tx0, r) || E_AT(&txn, r) != E_AT(&tx0, r)) return 0;
        if (A_AT(&tyn, r) != A_AT(&ty0, r) || E_AT(&tyn, r) != E_AT(&ty0, r)) return 0;
    }
    for (int r = 10; r <= 23; ++r) {
        if (txn.w[r] != tx0.w[r] || tyn.w[r] != ty0.w[r]) return 0;
    }
    return 1;
}

static int cmp_sfs_witness(const void *pa, const void *pb) {
    const SfsWitness *a = (const SfsWitness *)pa;
    const SfsWitness *b = (const SfsWitness *)pb;
    if (a->tid != b->tid) return a->tid < b->tid ? -1 : 1;
    if (a->iter != b->iter) return a->iter < b->iter ? -1 : 1;
    return 0;
}

static void cpu_sfs_reference(
        const SfsParams *sp,
        const u32 *pat8, const u32 *pat9,
        u32 grid, u32 block,
        u64 seed, u64 total_trials,
        u64 counts_out[SFS_CNT_NUM],
        SfsWitness *wits_out, u32 *wit_count_out, u32 max_wits) {
    memset(counts_out, 0, sizeof(u64) * SFS_CNT_NUM);
    *wit_count_out = 0;
    u64 nthreads = (u64)grid * (u64)block;
    u64 base_iters = total_trials / nthreads;
    u64 rem = total_trials % nthreads;

    for (u64 tid = 0; tid < nthreads; ++tid) {
        u64 my_iters = base_iters + (tid < rem ? 1ULL : 0ULL);
        Rng128 rng;
        rng128_seed(&rng, seed, tid);
        u32 c_g1 = 0, c_g2 = 0, c_g3 = 0, c_hits = 0;
        u64 xor_cksum = 0;

        for (u64 it = 0; it < my_iters; ++it) {
            u32 w8 = 0, w9 = 0, w24_xor = 0;
            if (eval_sfs_trial(sp, pat8, pat9, &rng,
                               &c_g1, &c_g2, &c_g3, &c_hits, &xor_cksum,
                               &w8, &w9, &w24_xor, H_K)) {
                u32 idx = *wit_count_out;
                if (idx < max_wits) {
                    wits_out[idx].w8 = w8;
                    wits_out[idx].w9 = w9;
                    wits_out[idx].w24_xor = w24_xor;
                    wits_out[idx].tid = tid;
                    wits_out[idx].iter = it;
                }
                ++(*wit_count_out);
            }
        }
        counts_out[SFS_CNT_GATE1_DW26] += c_g1;
        counts_out[SFS_CNT_GATE2_DW28] += c_g2;
        counts_out[SFS_CNT_GATE3_S27]  += c_g3;
        counts_out[SFS_CNT_HITS39]     += c_hits;
        counts_out[SFS_CNT_XOR_CKSUM]  ^= xor_cksum;
    }
}

/* ---- GPU Device Selection & Launch Sizing ---- */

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

static int run_selftest(u64 seed) {
    printf("=== SELF-TEST (CPU vs GPU bit-exact + 0-lost-hits + SHA-256 + disjoint) ===\n");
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

    /* 2. Built-in 39-round collision replay for all 4 base pairs */
    for (int i = 0; i < NUM_PAIRS; ++i) {
        const BasePair *bp = &BASE_PAIRS[i];
        u32 my[16];
        for (int j = 0; j < 16; ++j) my[j] = bp->mx[j] + bp->delta[j];
        if (!host_verify_collision_n(bp->cv, bp->mx, my, 39)) {
            fprintf(stderr, "FAIL: base pair %s failed 39-round collision replay\n", bp->name);
            return 1;
        }
    }
    printf("[PASS] builtin_pairs_39_replay (4/4: baseline, seed_57, id351, table23)\n");

    /* 3. 18-carrier signed-disjointness proof */
    {
        int checked = 0, ok_cnt = 0;
        if (!verify_hull18_disjoint(&checked, &ok_cnt)) {
            fprintf(stderr, "FAIL: 18-carrier disjointness %d/%d\n", ok_cnt, checked);
            return 1;
        }
        printf("[PASS] hull18_signed_disjoint (%d/%d pairs proved disjoint)\n", ok_cnt, checked);
    }

    /* 4. Kernel 1 (Hull Tree C) bit-exact CPU-vs-GPU + 0-lost-hits vs unpruned */
    {
        const BasePair *bp = &BASE_PAIRS[0]; /* baseline */
        size_t n8 = enumerate_patterns(bp->mask8, bp->delta[8], bp->target8, NULL, 0);
        size_t n9 = enumerate_patterns(bp->mask9, bp->delta[9], bp->target9, NULL, 0);
        u32 *pat8 = (u32 *)malloc(n8 * sizeof(u32));
        u32 *pat9 = (u32 *)malloc(n9 * sizeof(u32));
        enumerate_patterns(bp->mask8, bp->delta[8], bp->target8, pat8, n8);
        enumerate_patterns(bp->mask9, bp->delta[9], bp->target9, pat9, n9);

        u32 *d_pat8 = NULL, *d_pat9 = NULL;
        CUDA_CHECK(cudaMalloc(&d_pat8, n8 * sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_pat9, n9 * sizeof(u32)));
        CUDA_CHECK(cudaMemcpy(d_pat8, pat8, n8 * sizeof(u32), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pat9, pat9, n9 * sizeof(u32), cudaMemcpyHostToDevice));

        const int test_carriers[4] = {0, 1, 3, 4}; /* C0_strict, a18_un_e18fix, e22_un_e23free, e20_7 */
        const u32 P = 128;
        const u32 grid = 32, block = 128;
        Pair *particles = (Pair *)malloc(P * sizeof(Pair));
        HotParticle *h_hot = (HotParticle *)malloc(P * sizeof(HotParticle));
        ColdParticle *h_cold = (ColdParticle *)malloc(P * sizeof(ColdParticle));

        HotParticle *d_hot = NULL;
        ColdParticle *d_cold = NULL;
        unsigned long long *d_counts = NULL;
        CUDA_CHECK(cudaMalloc(&d_hot, P * sizeof(HotParticle)));
        CUDA_CHECK(cudaMalloc(&d_cold, P * sizeof(ColdParticle)));
        CUDA_CHECK(cudaMalloc(&d_counts, HULL_CNT_NUM * sizeof(unsigned long long)));

        size_t smem_bytes = (n8 + n9) * sizeof(u32);
        u64 total_hits_checked = 0;

        for (int ci = 0; ci < 4; ++ci) {
            int cid = test_carriers[ci];
            const CarrierSpec *spec = &HULL18_SPECS[cid];
            h_seed_rng(seed + (u64)cid * UINT64_C(0x9e3779b97f4a7c15));
            double clog2 = -INFINITY;
            size_t surv[6] = {0};
            if (!build_carrier(bp, spec, particles, (int)P, &clog2, surv)) {
                fprintf(stderr, "FAIL: build_carrier failed for %s\n", spec->name);
                return 1;
            }
            HullParams hp;
            build_hull_params(bp, spec, (u32)n8, (u32)n9, &hp);
            pack_particles(particles, (int)P, h_hot, h_cold);

            CUDA_CHECK(cudaMemcpy(d_hot, h_hot, P * sizeof(HotParticle), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_cold, h_cold, P * sizeof(ColdParticle), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_counts, 0, HULL_CNT_NUM * sizeof(unsigned long long)));

            /* Run 1,048,576 trials for C0_strict (catches ~135 real collisions!) and 262,144 for others */
            u64 trials = (cid == 0) ? 1048576ULL : 262144ULL;
            u64 kseed = seed ^ ((u64)cid * UINT64_C(0x517cc1b727220a95) + 77ULL);

            kernel_hull_tree_c<<<grid, block, smem_bytes>>>(
                hp, d_hot, d_cold, d_pat8, d_pat9, P, kseed, trials, d_counts);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());

            unsigned long long h_gpu[HULL_CNT_NUM];
            CUDA_CHECK(cudaMemcpy(h_gpu, d_counts, sizeof(h_gpu), cudaMemcpyDeviceToHost));

            u64 h_cpu_pruned[HULL_CNT_NUM], h_cpu_unpruned[6];
            cpu_hull_reference(&hp, h_hot, h_cold, particles, pat8, pat9, P,
                               grid, block, kseed, trials, h_cpu_pruned, h_cpu_unpruned);

            for (int k = 0; k < HULL_CNT_NUM; ++k) {
                if ((u64)h_gpu[k] != h_cpu_pruned[k]) {
                    fprintf(stderr, "FAIL: Kernel 1 CPU-vs-GPU mismatch carrier=%s idx=%d gpu=%" PRIu64 " cpu=%" PRIu64 "\n",
                            spec->name, k, (u64)h_gpu[k], h_cpu_pruned[k]);
                    return 1;
                }
            }
            if ((u64)h_gpu[HULL_CNT_HITS39] != h_cpu_unpruned[0] ||
                (u64)h_gpu[HULL_CNT_REC39]  != h_cpu_unpruned[1] ||
                (u64)h_gpu[HULL_CNT_LOW8]   != h_cpu_unpruned[2] ||
                (u64)h_gpu[HULL_CNT_LOW12]  != h_cpu_unpruned[3] ||
                (u64)h_gpu[HULL_CNT_LOW16]  != h_cpu_unpruned[4] ||
                (u64)h_gpu[HULL_CNT_FULL]   != h_cpu_unpruned[5]) {
                fprintf(stderr, "FAIL: Kernel 1 Tree-C lost hits on %s: gpu_hits=%" PRIu64 " unpruned=%" PRIu64 "\n",
                        spec->name, (u64)h_gpu[HULL_CNT_HITS39], h_cpu_unpruned[0]);
                return 1;
            }
            total_hits_checked += (u64)h_gpu[HULL_CNT_HITS39];
            printf("[PASS] kernel1_hull_bit_exact carrier=%-16s trials=%" PRIu64 " dw26=%" PRIu64
                   " dw28=%" PRIu64 " e24=%" PRIu64 " e25=%" PRIu64 " e26=%" PRIu64
                   " hits39=%" PRIu64 " (0 lost vs unpruned, cksum=%016" PRIx64 ")\n",
                   spec->name, trials,
                   (u64)h_gpu[HULL_CNT_PASS_DW26], (u64)h_gpu[HULL_CNT_PASS_DW28],
                   (u64)h_gpu[HULL_CNT_PASS_E24],  (u64)h_gpu[HULL_CNT_PASS_E25],
                   (u64)h_gpu[HULL_CNT_PASS_E26],  (u64)h_gpu[HULL_CNT_HITS39],
                   (u64)h_gpu[HULL_CNT_XOR_CKSUM]);
        }
        if (total_hits_checked == 0) {
            fprintf(stderr, "FAIL: expected >0 hits in Kernel 1 selftest\n");
            return 1;
        }

        /* 5. Kernel 2 (SFS W8/W9) bit-exact CPU-vs-GPU self-test (both f8f9 & freebits) */
        const u32 max_wits = 512;
        SfsWitness *d_wits = NULL;
        u32 *d_wit_count = NULL;
        unsigned long long *d_sfs_counts = NULL;
        CUDA_CHECK(cudaMalloc(&d_wits, max_wits * sizeof(SfsWitness)));
        CUDA_CHECK(cudaMalloc(&d_wit_count, sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_sfs_counts, SFS_CNT_NUM * sizeof(unsigned long long)));

        SfsWitness *h_gpu_wits = (SfsWitness *)malloc(max_wits * sizeof(SfsWitness));
        SfsWitness *h_cpu_wits = (SfsWitness *)malloc(max_wits * sizeof(SfsWitness));

        for (int free_only = 0; free_only <= 1; ++free_only) {
            SfsParams sp;
            build_sfs_params(bp, (u32)n8, (u32)n9, free_only, &sp);
            u64 trials = 524288ULL;
            u64 sseed = seed ^ (UINT64_C(0x123456789abcdef0) + (u64)free_only);

            CUDA_CHECK(cudaMemset(d_sfs_counts, 0, SFS_CNT_NUM * sizeof(unsigned long long)));
            CUDA_CHECK(cudaMemset(d_wit_count, 0, sizeof(u32)));

            size_t sfs_smem = free_only ? 0 : smem_bytes;
            kernel_sfs_w8_w9<<<grid, block, sfs_smem>>>(
                sp, d_pat8, d_pat9, sseed, trials, d_sfs_counts, d_wits, d_wit_count, max_wits);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());

            unsigned long long h_gpu_cnt[SFS_CNT_NUM];
            u32 gpu_wit_cnt = 0;
            CUDA_CHECK(cudaMemcpy(h_gpu_cnt, d_sfs_counts, sizeof(h_gpu_cnt), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&gpu_wit_cnt, d_wit_count, sizeof(u32), cudaMemcpyDeviceToHost));
            u32 stored = gpu_wit_cnt < max_wits ? gpu_wit_cnt : max_wits;
            if (stored > 0) {
                CUDA_CHECK(cudaMemcpy(h_gpu_wits, d_wits, stored * sizeof(SfsWitness), cudaMemcpyDeviceToHost));
                qsort(h_gpu_wits, stored, sizeof(SfsWitness), cmp_sfs_witness);
            }

            u64 h_cpu_cnt[SFS_CNT_NUM];
            u32 cpu_wit_cnt = 0;
            cpu_sfs_reference(&sp, pat8, pat9, grid, block, sseed, trials,
                              h_cpu_cnt, h_cpu_wits, &cpu_wit_cnt, max_wits);

            for (int k = 0; k < SFS_CNT_NUM; ++k) {
                if ((u64)h_gpu_cnt[k] != h_cpu_cnt[k]) {
                    fprintf(stderr, "FAIL: Kernel 2 (%s) CPU-vs-GPU count mismatch idx=%d gpu=%" PRIu64 " cpu=%" PRIu64 "\n",
                            free_only ? "freebits" : "f8f9", k, (u64)h_gpu_cnt[k], h_cpu_cnt[k]);
                    return 1;
                }
            }
            if (gpu_wit_cnt != cpu_wit_cnt) {
                fprintf(stderr, "FAIL: Kernel 2 witness count mismatch gpu=%u cpu=%u\n", gpu_wit_cnt, cpu_wit_cnt);
                return 1;
            }
            if (stored == 0) {
                fprintf(stderr, "FAIL: expected >0 SFS collisions in selftest\n");
                return 1;
            }
            for (u32 w = 0; w < stored; ++w) {
                if (h_gpu_wits[w].w8 != h_cpu_wits[w].w8 ||
                    h_gpu_wits[w].w9 != h_cpu_wits[w].w9 ||
                    h_gpu_wits[w].w24_xor != h_cpu_wits[w].w24_xor ||
                    h_gpu_wits[w].tid != h_cpu_wits[w].tid ||
                    h_gpu_wits[w].iter != h_cpu_wits[w].iter) {
                    fprintf(stderr, "FAIL: Kernel 2 witness %u bit-exact mismatch!\n", w);
                    return 1;
                }
                u32 cv[8], mx[16], my[16];
                if (!reconstruct_and_verify_sfs(bp, h_gpu_wits[w].w8, h_gpu_wits[w].w9, cv, mx, my)) {
                    fprintf(stderr, "FAIL: Kernel 2 witness %u failed independent 39-round SFS replay!\n", w);
                    return 1;
                }
            }
            printf("[PASS] kernel2_sfs_bit_exact mode=%-8s trials=%" PRIu64 " g1_dw26=%" PRIu64
                   " g2_dw28=%" PRIu64 " g3_s27=%" PRIu64 " hits39=%" PRIu64
                   " verified_wits=%u cksum=%016" PRIx64 "\n",
                   free_only ? "freebits" : "f8f9", trials,
                   (u64)h_gpu_cnt[SFS_CNT_GATE1_DW26], (u64)h_gpu_cnt[SFS_CNT_GATE2_DW28],
                   (u64)h_gpu_cnt[SFS_CNT_GATE3_S27],  (u64)h_gpu_cnt[SFS_CNT_HITS39],
                   stored, (u64)h_gpu_cnt[SFS_CNT_XOR_CKSUM]);
        }

        free(h_gpu_wits); free(h_cpu_wits);
        cudaFree(d_wits); cudaFree(d_wit_count); cudaFree(d_sfs_counts);
        free(particles); free(h_hot); free(h_cold);
        free(pat8); free(pat9);
        cudaFree(d_hot); cudaFree(d_cold); cudaFree(d_counts);
        cudaFree(d_pat8); cudaFree(d_pat9);
    }

    printf("=== SELF-TEST ALL PASSED (BIT-EXACT) ===\n\n");
    return 0;
}

/* ---- Kernel 1 Runner: 18-Carrier Signed-Disjoint Hull SMC ---- */

static int run_hull_smc(const BasePair *bp, int num_carriers, u64 trials_per_carrier,
                        int particle_count, u64 seed) {
    if (num_carriers < 1 || num_carriers > HULL_CARRIERS) num_carriers = HULL_CARRIERS;
    printf("=== HULL SMC (pair=%s carriers=%d trials_per_carrier=%" PRIu64
           " total_trials=%" PRIu64 " particles=%d seed=%" PRIu64 ") ===\n",
           bp->name, num_carriers, trials_per_carrier,
           (u64)num_carriers * trials_per_carrier, particle_count, seed);
    print_gpu_info();

    int checked = 0, ok_cnt = 0;
    if (!verify_hull18_disjoint(&checked, &ok_cnt)) {
        fprintf(stderr, "ERROR: pairwise disjointness failed (%d/%d)\n", ok_cnt, checked);
        return 1;
    }
    printf("pairwise_disjoint=1 (%d/%d pairs proved disjoint)\n", ok_cnt, checked);

    size_t n8 = enumerate_patterns(bp->mask8, bp->delta[8], bp->target8, NULL, 0);
    size_t n9 = enumerate_patterns(bp->mask9, bp->delta[9], bp->target9, NULL, 0);
    u32 *pat8 = (u32 *)malloc(n8 * sizeof(u32));
    u32 *pat9 = (u32 *)malloc(n9 * sizeof(u32));
    enumerate_patterns(bp->mask8, bp->delta[8], bp->target8, pat8, n8);
    enumerate_patterns(bp->mask9, bp->delta[9], bp->target9, pat9, n9);

    u32 *d_pat8 = NULL, *d_pat9 = NULL;
    CUDA_CHECK(cudaMalloc(&d_pat8, n8 * sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_pat9, n9 * sizeof(u32)));
    CUDA_CHECK(cudaMemcpy(d_pat8, pat8, n8 * sizeof(u32), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pat9, pat9, n9 * sizeof(u32), cudaMemcpyHostToDevice));

    Pair *particles = (Pair *)malloc((size_t)particle_count * sizeof(Pair));
    HotParticle *h_hot = (HotParticle *)malloc((size_t)particle_count * sizeof(HotParticle));
    ColdParticle *h_cold = (ColdParticle *)malloc((size_t)particle_count * sizeof(ColdParticle));

    HotParticle *d_hot = NULL;
    ColdParticle *d_cold = NULL;
    unsigned long long *d_counts = NULL;
    CUDA_CHECK(cudaMalloc(&d_hot, (size_t)particle_count * sizeof(HotParticle)));
    CUDA_CHECK(cudaMalloc(&d_cold, (size_t)particle_count * sizeof(ColdParticle)));
    CUDA_CHECK(cudaMalloc(&d_counts, HULL_CNT_NUM * sizeof(unsigned long long)));

    u32 grid = 0, block = 0;
    get_launch_dims(16, &grid, &block);
    size_t smem_bytes = (n8 + n9) * sizeof(u32);

    double total_build_sec = 0.0;
    double total_gpu_sec = 0.0;
    long double hull_p_sum = 0.0L;
    long double c0_p = 0.0L;
    u64 grand_trials = 0, grand_hits = 0, grand_rec = 0;
    u64 grand_dw26 = 0, grand_dw28 = 0, grand_e24 = 0, grand_e25 = 0, grand_e26 = 0;

    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    for (int cid = 0; cid < num_carriers; ++cid) {
        const CarrierSpec *spec = &HULL18_SPECS[cid];
        double tb0 = now_sec();
        h_seed_rng(seed + (u64)cid * UINT64_C(0x9e3779b97f4a7c15));
        double carrier_log2 = -INFINITY;
        size_t surv[6] = {0};
        int alive = build_carrier(bp, spec, particles, particle_count, &carrier_log2, surv);
        total_build_sec += now_sec() - tb0;

        if (!alive) {
            printf("carrier[%2d] %-35s DEAD in build_carrier\n", cid, spec->name);
            continue;
        }

        HullParams hp;
        build_hull_params(bp, spec, (u32)n8, (u32)n9, &hp);
        pack_particles(particles, particle_count, h_hot, h_cold);

        CUDA_CHECK(cudaMemcpy(d_hot, h_hot, (size_t)particle_count * sizeof(HotParticle), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cold, h_cold, (size_t)particle_count * sizeof(ColdParticle), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_counts, 0, HULL_CNT_NUM * sizeof(unsigned long long)));

        u64 kseed = seed ^ ((u64)cid * UINT64_C(0x517cc1b727220a95) + 0x9e3779b97f4a7c15ULL);
        CUDA_CHECK(cudaEventRecord(ev_start));
        kernel_hull_tree_c<<<grid, block, smem_bytes>>>(
            hp, d_hot, d_cold, d_pat8, d_pat9, (u32)particle_count, kseed, trials_per_carrier, d_counts);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev_stop));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));

        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        double gpu_sec = (double)ms * 1e-3;
        total_gpu_sec += gpu_sec;

        unsigned long long h_cnt[HULL_CNT_NUM];
        CUDA_CHECK(cudaMemcpy(h_cnt, d_counts, sizeof(h_cnt), cudaMemcpyDeviceToHost));

        u64 hits = (u64)h_cnt[HULL_CNT_HITS39];
        u64 rec  = (u64)h_cnt[HULL_CNT_REC39];
        long double p_c = hits ? exp2l((long double)carrier_log2) * (long double)hits / (long double)trials_per_carrier : 0.0L;
        hull_p_sum += p_c;
        if (cid == 0) c0_p = p_c;

        grand_trials += trials_per_carrier;
        grand_hits   += hits;
        grand_rec    += rec;
        grand_dw26   += (u64)h_cnt[HULL_CNT_PASS_DW26];
        grand_dw28   += (u64)h_cnt[HULL_CNT_PASS_DW28];
        grand_e24    += (u64)h_cnt[HULL_CNT_PASS_E24];
        grand_e25    += (u64)h_cnt[HULL_CNT_PASS_E25];
        grand_e26    += (u64)h_cnt[HULL_CNT_PASS_E26];

        double rate_m = gpu_sec > 0.0 ? ((double)trials_per_carrier / gpu_sec) / 1e6 : 0.0;
        printf("carrier[%2d] %-35s clog2=%.4f hits=%8" PRIu64 " rec=%7" PRIu64
               " log2_p=%8.4f rate=%8.2f M/s (%.1f ms)\n",
               cid, spec->name, carrier_log2, hits, rec,
               p_c > 0.0L ? (double)log2l(p_c) : -INFINITY, rate_m, (double)ms);
    }

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));

    double agg_rate = total_gpu_sec > 0.0 ? (double)grand_trials / total_gpu_sec : 0.0;
    long double gain_bits = (hull_p_sum > 0.0L && c0_p > 0.0L) ? log2l(hull_p_sum / c0_p) : 0.0L;
    printf("\nHULL_SUMMARY pair=%s carriers=%d total_trials=%" PRIu64 " total_hits39=%" PRIu64
           " total_recorded39=%" PRIu64 "\n",
           bp->name, num_carriers, grand_trials, grand_hits, grand_rec);
    printf("  treeC_survival=[dw26=%.6f, dw28=%.6f, e24=%.6f, e25=%.6f, e26=%.6f]\n",
           (double)grand_dw26 / (double)grand_trials,
           (double)grand_dw28 / (double)grand_trials,
           (double)grand_e24  / (double)grand_trials,
           (double)grand_e25  / (double)grand_trials,
           (double)grand_e26  / (double)grand_trials);
    printf("  C0_log2=%.5Lf hull%d_log2=%.5Lf gain_vs_C0=%+.5Lf bits\n",
           c0_p > 0.0L ? log2l(c0_p) : -INFINITY,
           num_carriers,
           hull_p_sum > 0.0L ? log2l(hull_p_sum) : -INFINITY,
           gain_bits);
    printf("  build_carrier_sec=%.4f gpu_kernel_sec=%.4f gpu_throughput=%.2f M_trials/sec (%.3f B/s)\n\n",
           total_build_sec, total_gpu_sec, agg_rate / 1e6, agg_rate / 1e9);

    free(particles); free(h_hot); free(h_cold);
    free(pat8); free(pat9);
    cudaFree(d_hot); cudaFree(d_cold); cudaFree(d_counts);
    cudaFree(d_pat8); cudaFree(d_pat9);
    return 0;
}

/* ---- Kernel 2 Runner: SFS W8/W9 Neutral-Bit Collision Finder ---- */

static int run_sfs_finder(const BasePair *bp, u64 trials, u64 seed,
                          int free_only, int max_print) {
    printf("=== SFS W8/W9 NEUTRAL-BIT COLLISION FINDER (pair=%s mode=%s trials=%" PRIu64 " seed=%" PRIu64 ") ===\n",
           bp->name, free_only ? "freebits" : "f8f9", trials, seed);
    print_gpu_info();

    size_t n8 = enumerate_patterns(bp->mask8, bp->delta[8], bp->target8, NULL, 0);
    size_t n9 = enumerate_patterns(bp->mask9, bp->delta[9], bp->target9, NULL, 0);
    u32 *pat8 = (u32 *)malloc(n8 * sizeof(u32));
    u32 *pat9 = (u32 *)malloc(n9 * sizeof(u32));
    enumerate_patterns(bp->mask8, bp->delta[8], bp->target8, pat8, n8);
    enumerate_patterns(bp->mask9, bp->delta[9], bp->target9, pat9, n9);

    u32 *d_pat8 = NULL, *d_pat9 = NULL;
    CUDA_CHECK(cudaMalloc(&d_pat8, n8 * sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_pat9, n9 * sizeof(u32)));
    CUDA_CHECK(cudaMemcpy(d_pat8, pat8, n8 * sizeof(u32), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pat9, pat9, n9 * sizeof(u32), cudaMemcpyHostToDevice));

    SfsParams sp;
    build_sfs_params(bp, (u32)n8, (u32)n9, free_only, &sp);

    u32 max_wits = (max_print > 0) ? (u32)(max_print < 4096 ? max_print : 4096) : 1u;
    SfsWitness *d_wits = NULL;
    u32 *d_wit_count = NULL;
    unsigned long long *d_counts = NULL;
    CUDA_CHECK(cudaMalloc(&d_wits, max_wits * sizeof(SfsWitness)));
    CUDA_CHECK(cudaMalloc(&d_wit_count, sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_counts, SFS_CNT_NUM * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(d_counts, 0, SFS_CNT_NUM * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(d_wit_count, 0, sizeof(u32)));

    u32 grid = 0, block = 0;
    get_launch_dims(16, &grid, &block);
    size_t smem_bytes = free_only ? 0 : (n8 + n9) * sizeof(u32);

    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));
    CUDA_CHECK(cudaEventRecord(ev_start));

    kernel_sfs_w8_w9<<<grid, block, smem_bytes>>>(
        sp, d_pat8, d_pat9, seed, trials, d_counts, d_wits, d_wit_count, max_wits);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev_stop));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
    double gpu_sec = (double)ms * 1e-3;
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));

    unsigned long long h_cnt[SFS_CNT_NUM];
    u32 wit_cnt = 0;
    CUDA_CHECK(cudaMemcpy(h_cnt, d_counts, sizeof(h_cnt), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&wit_cnt, d_wit_count, sizeof(u32), cudaMemcpyDeviceToHost));

    u32 stored = wit_cnt < max_wits ? wit_cnt : max_wits;
    SfsWitness *h_wits = (SfsWitness *)malloc((stored ? stored : 1u) * sizeof(SfsWitness));
    if (stored > 0) {
        CUDA_CHECK(cudaMemcpy(h_wits, d_wits, stored * sizeof(SfsWitness), cudaMemcpyDeviceToHost));
        qsort(h_wits, stored, sizeof(SfsWitness), cmp_sfs_witness);
    }

    u64 hits = (u64)h_cnt[SFS_CNT_HITS39];
    double rate_trials = gpu_sec > 0.0 ? (double)trials / gpu_sec : 0.0;
    double rate_cols   = gpu_sec > 0.0 ? (double)hits / gpu_sec : 0.0;
    double emp_log2    = hits ? log2((double)hits / (double)trials) : -INFINITY;

    printf("SFS_SUMMARY pair=%s mode=%s trials=%" PRIu64 " g1_dw26=%" PRIu64
           " g2_dw28=%" PRIu64 " g3_s27=%" PRIu64 " hits39=%" PRIu64
           " rate_log2=%.4f\n",
           bp->name, free_only ? "freebits" : "f8f9", trials,
           (u64)h_cnt[SFS_CNT_GATE1_DW26], (u64)h_cnt[SFS_CNT_GATE2_DW28],
           (u64)h_cnt[SFS_CNT_GATE3_S27], hits, emp_log2);
    printf("  gpu_kernel_sec=%.4f gpu_throughput=%.2f M_trials/sec (%.3f B/s) collisions_per_sec=%.1f\n",
           gpu_sec, rate_trials / 1e6, rate_trials / 1e9, rate_cols);

    u32 to_print = (u32)max_print < stored ? (u32)max_print : stored;
    for (u32 i = 0; i < to_print; ++i) {
        u32 cv[8], mx[16], my[16];
        int ok = reconstruct_and_verify_sfs(bp, h_wits[i].w8, h_wits[i].w9, cv, mx, my);
        if (!ok) {
            fprintf(stderr, "ERROR: witness %u failed host 39-round SFS verification!\n", i);
            return 1;
        }
        printf("  collision[%u] verify39=PASS steps8_23=PRESERVED w8=%08x w9=%08x w24_xor=%08x\n",
               i, h_wits[i].w8, h_wits[i].w9, h_wits[i].w24_xor);
        printf("    cv=");
        for (int j = 0; j < 8; ++j) printf("%s%08x", j ? " " : "", cv[j]);
        printf("\n    mx=");
        for (int j = 0; j < 16; ++j) printf("%s%08x", j ? " " : "", mx[j]);
        printf("\n    my=");
        for (int j = 0; j < 16; ++j) printf("%s%08x", j ? " " : "", my[j]);
        printf("\n");
    }
    printf("\n");

    free(h_wits);
    free(pat8); free(pat9);
    cudaFree(d_wits); cudaFree(d_wit_count); cudaFree(d_counts);
    cudaFree(d_pat8); cudaFree(d_pat9);
    return 0;
}

static void print_usage(const char *prog) {
    printf("Usage: %s [MODE] [OPTIONS]\n"
           "Modes (default: runs --selftest + quick --hull + quick --sfs):\n"
           "  --selftest                Run CPU-vs-GPU bit-exact + 0-lost-hits verification\n"
           "  --hull                    Run GPU 18-carrier signed-disjoint hull SMC (Tree C)\n"
           "  --sfs                     Run GPU SFS W8/W9 neutral-bit collision finder\n"
           "  --all                     Run --selftest, --hull, and --sfs\n"
           "Options:\n"
           "  --pair NAME               baseline | seed_57 | id351 | table23 (default: baseline)\n"
           "  --trials N                Hull: trials per carrier (default: 50000000); SFS: total trials (default: 50000000)\n"
           "  --carriers K              Number of hull carriers 1..18 (default: 18)\n"
           "  --particles P             SMC particles per carrier (default: 500)\n"
           "  --seed S                  64-bit PRNG seed (default: 2026120531)\n"
           "  --sfs-mode f8f9|freebits  SFS sampling domain (default: f8f9)\n"
           "  --max-print K             Number of verified SFS collisions to print (default: 5)\n",
           prog);
}

int main(int argc, char **argv) {
    int do_selftest = 0, do_hull = 0, do_sfs = 0;
    const char *pair_name = "baseline";
    u64 trials = 0;
    int num_carriers = HULL_CARRIERS;
    int particles = 500;
    u64 seed = UINT64_C(2026120531);
    int free_only = 0;
    int max_print = 5;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (strcmp(argv[i], "--selftest") == 0) {
            do_selftest = 1;
        } else if (strcmp(argv[i], "--hull") == 0) {
            do_hull = 1;
        } else if (strcmp(argv[i], "--sfs") == 0) {
            do_sfs = 1;
        } else if (strcmp(argv[i], "--all") == 0) {
            do_selftest = 1; do_hull = 1; do_sfs = 1;
        } else if (strcmp(argv[i], "--pair") == 0 && i + 1 < argc) {
            pair_name = argv[++i];
        } else if (strcmp(argv[i], "--trials") == 0 && i + 1 < argc) {
            trials = strtoull(argv[++i], NULL, 0);
        } else if (strcmp(argv[i], "--carriers") == 0 && i + 1 < argc) {
            num_carriers = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--particles") == 0 && i + 1 < argc) {
            particles = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            seed = strtoull(argv[++i], NULL, 0);
        } else if (strcmp(argv[i], "--sfs-mode") == 0 && i + 1 < argc) {
            const char *m = argv[++i];
            if (strcmp(m, "f8f9") == 0) free_only = 0;
            else if (strcmp(m, "freebits") == 0) free_only = 1;
            else {
                fprintf(stderr, "unknown --sfs-mode: %s\n", m);
                return 2;
            }
        } else if (strcmp(argv[i], "--max-print") == 0 && i + 1 < argc) {
            max_print = atoi(argv[++i]);
        } else {
            fprintf(stderr, "unknown argument: %s\n", argv[i]);
            print_usage(argv[0]);
            return 2;
        }
    }

    if (!do_selftest && !do_hull && !do_sfs) {
        do_selftest = 1;
        do_hull = 1;
        do_sfs = 1;
    }

    const BasePair *bp = find_base_pair(pair_name);
    if (!bp) {
        fprintf(stderr, "unknown pair: %s (use baseline, seed_57, id351, table23)\n", pair_name);
        return 2;
    }
    if (particles <= 0) {
        fprintf(stderr, "invalid --particles: %d\n", particles);
        return 2;
    }

    if (do_selftest) {
        if (run_selftest(seed) != 0) return 1;
    }
    if (do_hull) {
        u64 hull_trials = trials ? trials : 20000000ULL;
        if (run_hull_smc(bp, num_carriers, hull_trials, particles, seed) != 0) return 1;
    }
    if (do_sfs) {
        u64 sfs_trials = trials ? trials : 50000000ULL;
        if (run_sfs_finder(bp, sfs_trials, seed, free_only, max_print) != 0) return 1;
    }
    return 0;
}
