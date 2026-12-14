// cegis_gpu.cu: Zero-Spill, Zero-Stack-Frame GPU CEGIS Superoptimizer for RTX PRO 6000 Blackwell (sm_120)
// Campaigns:
//   A:  Packed-lane SWAR straight-line superoptimizer (16x16b, 12x21b, 11x22b) with shared-memory live CE bank
//   B1: Non-contiguous zero-borrow (A_mask, B_mask, XOR-guard) miner (SHA-256 R38/R39/R40 + BLAKE3-R2 ARX)
//   B2: Non-contiguous stored-bit carry-bootstrap hitting-set miner (s0(u)-u, s1(u)-u, S0(a)+Maj, 11-eq/9-eq)
//   C:  Bit-sliced Boolean DAG & MITM superoptimizer (SHA3-256 R6/R7 CHI + SHA-256 R39 caps-v7)
//
// Safety: Strictly <= 512 MiB VRAM (well under 4 GiB cap), single-threaded host wrapper, 0 spills, 0 stack frame.

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <inttypes.h>

typedef uint8_t  u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;

#define CUDA_CHECK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
        exit(1); \
    } \
} while (0)

__host__ __device__ __forceinline__ u32 rotr32(u32 x, u32 n) {
    return (x >> n) | (x << (32u - n));
}
__host__ __device__ __forceinline__ u32 sha_s0(u32 x) {
    return rotr32(x, 7u) ^ rotr32(x, 18u) ^ (x >> 3u);
}
__host__ __device__ __forceinline__ u32 sha_s1(u32 x) {
    return rotr32(x, 17u) ^ rotr32(x, 19u) ^ (x >> 10u);
}
__host__ __device__ __forceinline__ u32 sha_S0(u32 x) {
    return rotr32(x, 2u) ^ rotr32(x, 13u) ^ rotr32(x, 22u);
}
__host__ __device__ __forceinline__ u32 sha_maj(u32 x, u32 y, u32 z) {
    return (x & y) ^ (x & z) ^ (y & z);
}
__host__ __device__ __forceinline__ u64 splitmix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// ============================================================================
// CAMPAIGN A: GPU Packed-Lane SWAR Straight-Line Superoptimizer (0 stack, 0 spill)
// ============================================================================
// Instructions packed into 16 bits: op(3b) | srcA(3b) | srcB(5b)
//   op: 0=ADD, 1=SUB, 2=AND, 3=OR, 4=XOR, 5=ANDN(~a&b), 6=SHR(shift_a), 7=SHL(shift_b)
//   srcA: 0=d, 1=q0, 2=r0, 3=r1, 4=r2, 5=r3, 6=r4
//   srcB: 0=d, 1=q0, 2=q1, 3=r0, 4=r1, 5=r2, 6=r3, 7=r4, 8..23=const_pool[0..15]

struct SwarCE {
    u64 d;
    u64 d_hi;
    u64 q0;
    u64 q0_hi;
    u64 q1;
    u64 q1_hi;
    u32 expect;
    u32 pad;
};

struct SwarProg {
    u16 instr[6];
    u8  len;
    u8  invert_out;
    u8  guard_bit;
    u8  pad;
    u32 score;
};

struct SwarConstPool {
    u64 lo[16];
    u64 hi[16];
};

__device__ __forceinline__ u64 pick_srcA64(u32 s, u64 d, u64 q0, u64 r0, u64 r1, u64 r2, u64 r3, u64 r4) {
    switch (s) {
        case 0u: return d;
        case 1u: return q0;
        case 2u: return r0;
        case 3u: return r1;
        case 4u: return r2;
        case 5u: return r3;
        default: return r4;
    }
}

__device__ __forceinline__ u64 pick_srcB64(u32 s, u64 d, u64 q0, u64 q1, u64 r0, u64 r1, u64 r2, u64 r3, u64 r4, const u64 *sm_clo) {
    if (s >= 8u) return sm_clo[s - 8u];
    switch (s) {
        case 0u: return d;
        case 1u: return q0;
        case 2u: return q1;
        case 3u: return r0;
        case 4u: return r1;
        case 5u: return r2;
        case 6u: return r3;
        default: return r4;
    }
}

__device__ __forceinline__ u64 eval_swar_op64(u32 op, u64 a, u64 b, u32 sh_r, u32 sh_l, u64 wmask) {
    switch (op) {
        case 0u: return (a + b) & wmask;
        case 1u: return (a - b) & wmask;
        case 2u: return a & b;
        case 3u: return a | b;
        case 4u: return a ^ b;
        case 5u: return ((~a) & b) & wmask;
        case 6u: return a >> sh_r;
        default: return (a << sh_l) & wmask;
    }
}

__device__ __forceinline__ void u96_op(
    u32 op, u64 alo, u64 ahi, u64 blo, u64 bhi, u32 sh_r, u32 sh_l, u64 himask, u64 &olo, u64 &ohi
) {
    switch (op) {
        case 0u: {
            u64 s = alo + blo;
            olo = s;
            ohi = (ahi + bhi + (s < alo ? 1ULL : 0ULL)) & himask;
            break;
        }
        case 1u: {
            u64 s = alo - blo;
            olo = s;
            ohi = (ahi - bhi - (alo < blo ? 1ULL : 0ULL)) & himask;
            break;
        }
        case 2u: olo = alo & blo; ohi = ahi & bhi; break;
        case 3u: olo = alo | blo; ohi = ahi | bhi; break;
        case 4u: olo = alo ^ blo; ohi = ahi ^ bhi; break;
        case 5u: olo = (~alo) & blo; ohi = ((~ahi) & bhi) & himask; break;
        case 6u: olo = (alo >> sh_r) | (ahi << (64u - sh_r)); ohi = ahi >> sh_r; break;
        default: olo = alo << sh_l; ohi = ((ahi << sh_l) | (alo >> (64u - sh_l))) & himask; break;
    }
}

__global__ void swar_superopt_kernel64(
    const SwarCE * __restrict__ d_ce,
    u32 n_ce,
    SwarConstPool cpool,
    u32 W,
    u32 max_len,
    u32 n_consts,
    u32 sh_r,
    u32 sh_l,
    u64 seed,
    u64 n_cands,
    SwarProg * __restrict__ d_out,
    u32 * __restrict__ d_out_cnt,
    u32 max_out,
    u64 * __restrict__ d_eval_count
) {
    // Cache first 256 CEs + const pool in fast shared memory!
    __shared__ u64 sm_d[256];
    __shared__ u64 sm_q0[256];
    __shared__ u64 sm_q1[256];
    __shared__ u32 sm_exp[256];
    __shared__ u64 sm_clo[16];

    u32 sm_n = (n_ce < 256u) ? n_ce : 256u;
    for (u32 i = threadIdx.x; i < sm_n; i += blockDim.x) {
        sm_d[i] = d_ce[i].d;
        sm_q0[i] = d_ce[i].q0;
        sm_q1[i] = d_ce[i].q1;
        sm_exp[i] = d_ce[i].expect;
    }
    if (threadIdx.x < 16u) sm_clo[threadIdx.x] = cpool.lo[threadIdx.x];
    __syncthreads();

    u64 tid = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 stride = (u64)gridDim.x * blockDim.x;
    u64 local_evals = 0;

    u64 wmask = (3u * W == 64u) ? ~0ULL : ((1ULL << (3u * W)) - 1ULL);
    u32 gbit = W - 1u;

    for (u64 cid = tid; cid < n_cands; cid += stride) {
        u64 rng = splitmix64(seed ^ (cid * 0x9e3779b97f4a7c15ULL));
        u32 len_sel = (u32)(rng & 15u);
        u32 len = (len_sel < 2u) ? 3u : ((len_sel < 7u) ? 4u : ((len_sel < 13u) ? 5u : max_len));
        if (len > max_len) len = max_len;
        if (len < 3u) len = 3u;
        rng = splitmix64(rng);

        u16 i0 = 0, i1 = 0, i2 = 0, i3 = 0, i4 = 0, i5 = 0;
        u32 add_ops = 0;
        for (u32 k = 0; k < len; ++k) {
            u32 r = (u32)(rng & 0xffffu);
            rng = splitmix64(rng);
            u32 op = r & 7u;
            if (k + 1u == len && op >= 6u) op &= 3u;
            if (op <= 1u) add_ops++;
            u32 nA = 2u + k;
            u32 sA = (k == 0u) ? 0u : ((r >> 3) % nA);
            if (k > 0u && ((r >> 7) & 3u) != 0u) sA = 1u + k;
            u32 sB;
            u32 bm = (r >> 9) & 7u;
            if (op >= 6u) sB = 0u;
            else if (bm < 4u) sB = 8u + ((r >> 12) % n_consts);
            else if (bm == 4u) sB = 1u;
            else if (bm == 5u) sB = 2u;
            else if (bm == 6u) sB = 0u;
            else sB = (k > 0u) ? (3u + ((r >> 12) % k)) : 1u;
            u16 enc = (u16)(op | (sA << 3) | (sB << 6));
            if (k == 0u) i0 = enc;
            else if (k == 1u) i1 = enc;
            else if (k == 2u) i2 = enc;
            else if (k == 3u) i3 = enc;
            else if (k == 4u) i4 = enc;
            else i5 = enc;
        }

        u32 ok_pos = 1u, ok_neg = 1u;
        for (u32 ci = 0; ci < n_ce; ++ci) {
            local_evals++;
            u64 d  = (ci < sm_n) ? sm_d[ci] : d_ce[ci].d;
            u64 q0 = (ci < sm_n) ? sm_q0[ci] : d_ce[ci].q0;
            u64 q1 = (ci < sm_n) ? sm_q1[ci] : d_ce[ci].q1;
            u32 exp = (ci < sm_n) ? sm_exp[ci] : d_ce[ci].expect;

            u64 r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, fin = 0;
            // Unrolled straight-line execution in pure registers!
            r0 = eval_swar_op64(i0 & 7u, pick_srcA64((i0 >> 3) & 7u, d, q0, 0,0,0,0,0),
                                pick_srcB64((i0 >> 6) & 31u, d, q0, q1, 0,0,0,0,0, sm_clo), sh_r, sh_l, wmask);
            r1 = eval_swar_op64(i1 & 7u, pick_srcA64((i1 >> 3) & 7u, d, q0, r0,0,0,0,0),
                                pick_srcB64((i1 >> 6) & 31u, d, q0, q1, r0,0,0,0,0, sm_clo), sh_r, sh_l, wmask);
            r2 = eval_swar_op64(i2 & 7u, pick_srcA64((i2 >> 3) & 7u, d, q0, r0,r1,0,0,0),
                                pick_srcB64((i2 >> 6) & 31u, d, q0, q1, r0,r1,0,0,0, sm_clo), sh_r, sh_l, wmask);
            fin = r2;
            if (len >= 4u) {
                r3 = eval_swar_op64(i3 & 7u, pick_srcA64((i3 >> 3) & 7u, d, q0, r0,r1,r2,0,0),
                                    pick_srcB64((i3 >> 6) & 31u, d, q0, q1, r0,r1,r2,0,0, sm_clo), sh_r, sh_l, wmask);
                fin = r3;
            }
            if (len >= 5u) {
                r4 = eval_swar_op64(i4 & 7u, pick_srcA64((i4 >> 3) & 7u, d, q0, r0,r1,r2,r3,0),
                                    pick_srcB64((i4 >> 6) & 31u, d, q0, q1, r0,r1,r2,r3,0, sm_clo), sh_r, sh_l, wmask);
                fin = r4;
            }
            if (len >= 6u) {
                fin = eval_swar_op64(i5 & 7u, pick_srcA64((i5 >> 3) & 7u, d, q0, r0,r1,r2,r3,r4),
                                     pick_srcB64((i5 >> 6) & 31u, d, q0, q1, r0,r1,r2,r3,r4, sm_clo), sh_r, sh_l, wmask);
            }

            u32 got = (u32)(((fin >> gbit) & 1ULL)
                    | (((fin >> (W + gbit)) & 1ULL) << 1)
                    | (((fin >> (2u * W + gbit)) & 1ULL) << 2));
            if (got != exp) ok_pos = 0u;
            if ((got ^ 7u) != exp) ok_neg = 0u;
            if ((ok_pos | ok_neg) == 0u) break;
        }

        if (ok_pos | ok_neg) {
            u32 idx = atomicAdd(d_out_cnt, 1u);
            if (idx < max_out) {
                SwarProg p;
                p.instr[0] = i0; p.instr[1] = i1; p.instr[2] = i2;
                p.instr[3] = i3; p.instr[4] = i4; p.instr[5] = i5;
                p.len = (u8)len;
                p.invert_out = ok_pos ? 0u : 1u;
                p.guard_bit = (u8)gbit;
                p.pad = 0u;
                p.score = (len + 1u) * 100u + add_ops * 10u;
                d_out[idx] = p;
            }
        }
    }
    atomicAdd((unsigned long long *)d_eval_count, (unsigned long long)local_evals);
}

// 96-bit (3x22b = 66b exact!) SWAR superoptimizer kernel in pure registers (0 stack, 0 spill!)
__global__ void swar_superopt_kernel96(
    const SwarCE * __restrict__ d_ce,
    u32 n_ce,
    SwarConstPool cpool,
    u32 W,
    u32 max_len,
    u32 n_consts,
    u32 sh_r,
    u32 sh_l,
    u64 seed,
    u64 n_cands,
    SwarProg * __restrict__ d_out,
    u32 * __restrict__ d_out_cnt,
    u32 max_out,
    u64 * __restrict__ d_eval_count
) {
    __shared__ u64 sm_clo[16];
    __shared__ u64 sm_chi[16];
    if (threadIdx.x < 16u) {
        sm_clo[threadIdx.x] = cpool.lo[threadIdx.x];
        sm_chi[threadIdx.x] = cpool.hi[threadIdx.x];
    }
    __syncthreads();

    u64 tid = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 stride = (u64)gridDim.x * blockDim.x;
    u64 local_evals = 0;

    u64 himask = (1ULL << (3u * W - 64u)) - 1ULL;
    u32 gbit = W - 1u;
    u32 b0 = gbit, b1 = W + gbit, b2 = 2u * W + gbit;

    for (u64 cid = tid; cid < n_cands; cid += stride) {
        u64 rng = splitmix64(seed ^ (cid * 0x517cc1b727220a95ULL));
        u32 len_sel = (u32)(rng & 15u);
        u32 len = (len_sel < 2u) ? 3u : ((len_sel < 7u) ? 4u : ((len_sel < 13u) ? 5u : max_len));
        if (len > max_len) len = max_len;
        if (len < 3u) len = 3u;
        rng = splitmix64(rng);

        u16 i0 = 0, i1 = 0, i2 = 0, i3 = 0, i4 = 0, i5 = 0;
        u32 add_ops = 0;
        for (u32 k = 0; k < len; ++k) {
            u32 r = (u32)(rng & 0xffffu);
            rng = splitmix64(rng);
            u32 op = r & 7u;
            if (k + 1u == len && op >= 6u) op &= 3u;
            if (op <= 1u) add_ops++;
            u32 nA = 2u + k;
            u32 sA = (k == 0u) ? 0u : ((r >> 3) % nA);
            if (k > 0u && ((r >> 7) & 3u) != 0u) sA = 1u + k;
            u32 sB;
            u32 bm = (r >> 9) & 7u;
            if (op >= 6u) sB = 0u;
            else if (bm < 4u) sB = 8u + ((r >> 12) % n_consts);
            else if (bm == 4u) sB = 1u;
            else if (bm == 5u) sB = 2u;
            else if (bm == 6u) sB = 0u;
            else sB = (k > 0u) ? (3u + ((r >> 12) % k)) : 1u;
            u16 enc = (u16)(op | (sA << 3) | (sB << 6));
            if (k == 0u) i0 = enc;
            else if (k == 1u) i1 = enc;
            else if (k == 2u) i2 = enc;
            else if (k == 3u) i3 = enc;
            else if (k == 4u) i4 = enc;
            else i5 = enc;
        }

        u32 ok_pos = 1u, ok_neg = 1u;
        for (u32 ci = 0; ci < n_ce; ++ci) {
            local_evals++;
            u64 dlo = d_ce[ci].d, dhi = d_ce[ci].d_hi;
            u64 q0lo = d_ce[ci].q0, q0hi = d_ce[ci].q0_hi;
            u64 q1lo = d_ce[ci].q1, q1hi = d_ce[ci].q1_hi;
            u32 exp = d_ce[ci].expect;

            u64 r0l=0,r0h=0, r1l=0,r1h=0, r2l=0,r2h=0, r3l=0,r3h=0, r4l=0,r4h=0, fl=0,fh=0;
            auto step = [&](u16 ins, u64 &ol, u64 &oh) {
                u32 op = ins & 7u, sA = (ins >> 3) & 7u, sB = (ins >> 6) & 31u;
                u64 al = pick_srcA64(sA, dlo, q0lo, r0l, r1l, r2l, r3l, r4l);
                u64 ah = pick_srcA64(sA, dhi, q0hi, r0h, r1h, r2h, r3h, r4h);
                u64 bl = pick_srcB64(sB, dlo, q0lo, q1lo, r0l, r1l, r2l, r3l, r4l, sm_clo);
                u64 bh = pick_srcB64(sB, dhi, q0hi, q1hi, r0h, r1h, r2h, r3h, r4h, sm_chi);
                u96_op(op, al, ah, bl, bh, sh_r, sh_l, himask, ol, oh);
            };
            step(i0, r0l, r0h);
            step(i1, r1l, r1h);
            step(i2, r2l, r2h);
            fl = r2l; fh = r2h;
            if (len >= 4u) { step(i3, r3l, r3h); fl = r3l; fh = r3h; }
            if (len >= 5u) { step(i4, r4l, r4h); fl = r4l; fh = r4h; }
            if (len >= 6u) { step(i5, fl, fh); }

            u32 m0 = (b0 < 64u) ? (u32)((fl >> b0) & 1ULL) : (u32)((fh >> (b0 - 64u)) & 1ULL);
            u32 m1 = (b1 < 64u) ? (u32)((fl >> b1) & 1ULL) : (u32)((fh >> (b1 - 64u)) & 1ULL);
            u32 m2 = (b2 < 64u) ? (u32)((fl >> b2) & 1ULL) : (u32)((fh >> (b2 - 64u)) & 1ULL);
            u32 got = m0 | (m1 << 1) | (m2 << 2);
            if (got != exp) ok_pos = 0u;
            if ((got ^ 7u) != exp) ok_neg = 0u;
            if ((ok_pos | ok_neg) == 0u) break;
        }

        if (ok_pos | ok_neg) {
            u32 idx = atomicAdd(d_out_cnt, 1u);
            if (idx < max_out) {
                SwarProg p;
                p.instr[0] = i0; p.instr[1] = i1; p.instr[2] = i2;
                p.instr[3] = i3; p.instr[4] = i4; p.instr[5] = i5;
                p.len = (u8)len;
                p.invert_out = ok_pos ? 0u : 1u;
                p.guard_bit = (u8)gbit;
                p.pad = 0u;
                p.score = (len + 1u) * 100u + add_ops * 10u;
                d_out[idx] = p;
            }
        }
    }
    atomicAdd((unsigned long long *)d_eval_count, (unsigned long long)local_evals);
}

// ============================================================================
// CAMPAIGN B1: Zero-Stack-Frame Non-Contiguous Zero-Borrow Miner
// ============================================================================
struct ZbCE {
    u32 a_raw;
    u32 b_raw;
    u32 d_raw;
    u32 pad;
};

struct ZbCand {
    u32 a_mask;
    u32 a_val;
    u32 b_mask;
    u32 b_val;
    u32 xor_spec;
    u32 cost;
    u32 dim_a;
    u32 dim_b;
};

struct ZbTargetSpec {
    u32 target_id;
    u32 dW;
    u32 T;
    u32 base_a_mask;
    u32 base_b_mask;
    u32 x0_dst, x0_src, x0_pol;
    u32 x1_dst, x1_src, x1_pol;
    u32 x2_dst, x2_src, x2_pol;
    u32 n_xors;
};

__device__ __forceinline__ u32 eval_zb_target(u32 tid, u32 dW, u32 T, u32 A, u32 B, u32 D) {
    if (tid <= 5u) {
        u32 w = A - B;
        return ((sha_s0(w + dW) - sha_s0(w)) == T) ? 1u : 0u;
    } else if (tid <= 8u) {
        u32 w = A - B;
        return (((w + dW) ^ w) == T) ? 1u : 0u;
    } else {
        // BLAKE3-R2 2-step chained G transition with 1-bit D[2]=A[2] carry-decoupling:
        u32 D_eff = (D & ~(1u << 2)) | (((A >> 2) & 1u) << 2);
        u32 d1_x = rotr32(D_eff ^ A, 16u);
        u32 d1_y = rotr32(D_eff ^ (A + dW), 16u);
        u32 c1_x = B + d1_x;
        u32 c1_y = B + d1_y;
        return ((c1_x ^ c1_y) == T) ? 1u : 0u;
    }
}

__global__ void zeroborrow_miner_kernel(
    const ZbCE * __restrict__ d_ce,
    u32 n_ce,
    ZbTargetSpec spec,
    u32 max_total_eqs,
    u64 seed,
    u64 n_cands,
    ZbCand * __restrict__ d_out,
    u32 * __restrict__ d_out_cnt,
    u32 max_out,
    u64 * __restrict__ d_eval_count
) {
    __shared__ u32 sm_a[512];
    __shared__ u32 sm_b[512];
    __shared__ u32 sm_d[512];
    u32 sm_n = (n_ce < 512u) ? n_ce : 512u;
    for (u32 i = threadIdx.x; i < sm_n; i += blockDim.x) {
        sm_a[i] = d_ce[i].a_raw;
        sm_b[i] = d_ce[i].b_raw;
        sm_d[i] = d_ce[i].d_raw;
    }
    __syncthreads();

    u64 tid = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 stride = (u64)gridDim.x * blockDim.x;
    u64 local_evals = 0;

    for (u64 cid = tid; cid < n_cands; cid += stride) {
        u64 rng = splitmix64(seed ^ (cid * 0x9e3779b97f4a7c15ULL));
        u32 mode = (u32)(rng & 3u);
        rng = splitmix64(rng);

        u32 a_mask = 0u, a_val = 0u, b_mask = 0u, b_val = 0u;
        u32 xor_en = 0u;

        if (spec.base_a_mask != 0u && mode < 3u) {
            u32 drop_a = (u32)(rng & 0xffffffffu);
            u32 drop_b = (u32)(rng >> 32);
            rng = splitmix64(rng);
            u32 m2_a = (u32)(rng & 0xffffffffu);
            u32 m2_b = (u32)(rng >> 32);
            rng = splitmix64(rng);

            u32 sparse_da = drop_a & m2_a;
            u32 sparse_db = drop_b & m2_b;
            if (mode == 1u) { sparse_da &= (u32)(rng & 0xffffffffu); sparse_db &= (u32)(rng >> 32); }
            rng = splitmix64(rng);

            a_mask = (spec.base_a_mask & ~sparse_da);
            b_mask = (spec.base_b_mask & ~sparse_db);
            if (mode == 2u) {
                a_mask |= (1u << (rng & 31u));
                b_mask |= (1u << ((rng >> 5) & 31u));
                if ((rng >> 10) & 1u) a_mask |= (1u << ((rng >> 11) & 31u));
                if ((rng >> 16) & 1u) b_mask |= (1u << ((rng >> 17) & 31u));
            }
            rng = splitmix64(rng);
            u32 rv_a = (u32)(rng & 0xffffffffu);
            u32 rv_b = (u32)(rng >> 32);
            rng = splitmix64(rng);
            u32 flip_a = rv_a & (u32)(rng & 0xffffffffu) & (u32)(splitmix64(rng) & 0xffffffffu);
            u32 flip_b = rv_b & (u32)(rng >> 32) & (u32)(splitmix64(rng ^ 1ULL) >> 32);
            a_val = a_mask & ~flip_a;
            b_val = b_mask & flip_b;
            if ((rng & 3u) == 0u) {
                a_val = rv_a & a_mask;
                b_val = rv_b & b_mask;
            }
        } else {
            u32 m1 = (u32)(rng & 0xffffffffu), m2 = (u32)(rng >> 32);
            rng = splitmix64(rng);
            u32 m3 = (u32)(rng & 0xffffffffu), m4 = (u32)(rng >> 32);
            rng = splitmix64(rng);
            a_mask = m1 & m2;
            b_mask = m3 & m4;
            if (rng & 1u) { a_mask &= (u32)(rng >> 8); b_mask &= (u32)(rng >> 32); }
            rng = splitmix64(rng);
            a_val = (u32)(rng & 0xffffffffu) & a_mask;
            b_val = (u32)(rng >> 32) & b_mask;
        }

        if (spec.n_xors > 0u) {
            xor_en = (u32)((rng >> 24) & ((1u << spec.n_xors) - 1u));
            if (((rng >> 28) & 3u) != 0u) xor_en = (1u << spec.n_xors) - 1u;
            if ((xor_en & 1u) && spec.n_xors >= 1u) { u32 bt = 1u << spec.x0_dst; a_mask &= ~bt; b_mask &= ~bt; a_val &= ~bt; b_val &= ~bt; }
            if ((xor_en & 2u) && spec.n_xors >= 2u) { u32 bt = 1u << spec.x1_dst; a_mask &= ~bt; b_mask &= ~bt; a_val &= ~bt; b_val &= ~bt; }
            if ((xor_en & 4u) && spec.n_xors >= 3u) { u32 bt = 1u << spec.x2_dst; a_mask &= ~bt; b_mask &= ~bt; a_val &= ~bt; b_val &= ~bt; }
        }

        u32 nx = __popc(xor_en);
        u32 eq_a = __popc(a_mask) + nx;
        u32 eq_b = __popc(b_mask) + nx;
        u32 total_eq = eq_a + eq_b;
        if (total_eq == 0u || total_eq > max_total_eqs) continue;

        u32 ok = 1u;
        for (u32 ci = 0; ci < n_ce; ++ci) {
            local_evals++;
            u32 ar = (ci < sm_n) ? sm_a[ci] : d_ce[ci].a_raw;
            u32 br = (ci < sm_n) ? sm_b[ci] : d_ce[ci].b_raw;
            u32 dr = (ci < sm_n) ? sm_d[ci] : d_ce[ci].d_raw;
            u32 A = (ar & ~a_mask) | a_val;
            u32 B = (br & ~b_mask) | b_val;
            if (xor_en & 1u) {
                B = (B & ~(1u << spec.x0_dst)) | (((B >> spec.x0_src) & 1u) << spec.x0_dst);
                A = (A & ~(1u << spec.x0_dst)) | ((((A >> spec.x0_src) & 1u) ^ spec.x0_pol) << spec.x0_dst);
            }
            if (xor_en & 2u) {
                B = (B & ~(1u << spec.x1_dst)) | (((B >> spec.x1_src) & 1u) << spec.x1_dst);
                A = (A & ~(1u << spec.x1_dst)) | ((((A >> spec.x1_src) & 1u) ^ spec.x1_pol) << spec.x1_dst);
            }
            if (xor_en & 4u) {
                B = (B & ~(1u << spec.x2_dst)) | (((B >> spec.x2_src) & 1u) << spec.x2_dst);
                A = (A & ~(1u << spec.x2_dst)) | ((((A >> spec.x2_src) & 1u) ^ spec.x2_pol) << spec.x2_dst);
            }
            if (!eval_zb_target(spec.target_id, spec.dW, spec.T, A, B, dr)) {
                ok = 0u;
                break;
            }
        }

        if (ok) {
            u32 idx = atomicAdd(d_out_cnt, 1u);
            if (idx < max_out) {
                ZbCand c;
                c.a_mask = a_mask; c.a_val = a_val;
                c.b_mask = b_mask; c.b_val = b_val;
                c.xor_spec = xor_en; c.cost = total_eq;
                c.dim_a = 32u - eq_a; c.dim_b = 32u - eq_b;
                d_out[idx] = c;
            }
        }
    }
    atomicAdd((unsigned long long *)d_eval_count, (unsigned long long)local_evals);
}

// ============================================================================
// CAMPAIGN B2: Zero-Stack-Frame Non-Contiguous Carry-Bootstrap Hitting-Set Miner
// ============================================================================
__global__ void bootstrap_screen_kernel(
    const u32 * __restrict__ d_diffs,
    u32 n_diffs,
    u32 min_k,
    u32 max_k,
    u32 forced_lo_bits,
    u64 seed,
    u64 n_cands,
    u32 * __restrict__ d_out_masks,
    u32 * __restrict__ d_out_cnt,
    u32 max_out,
    u64 * __restrict__ d_eval_count
) {
    __shared__ u32 smem_diffs[4096];
    u32 sm_n = (n_diffs < 4096u) ? n_diffs : 4096u;
    for (u32 i = threadIdx.x; i < sm_n; i += blockDim.x) smem_diffs[i] = d_diffs[i];
    __syncthreads();

    u64 tid = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 stride = (u64)gridDim.x * blockDim.x;
    u64 local_evals = 0;

    u32 span_k = (max_k >= min_k) ? (max_k - min_k + 1u) : 1u;

    for (u64 cid = tid; cid < n_cands; cid += stride) {
        u64 rng = splitmix64(seed ^ (cid * 0x9e3779b97f4a7c15ULL));
        u32 target_k = min_k + (u32)(rng % span_k);
        rng = splitmix64(rng);

        u32 S = forced_lo_bits;
        u32 cur_k = __popc(S);
        if ((rng & 1u) && forced_lo_bits == 0u) {
            u32 p = (u32)((rng >> 1) % (target_k + 1u));
            if (p > 0u) S = (p == 32u) ? ~0u : ((1u << p) - 1u);
            cur_k = p;
        }
        rng = splitmix64(rng);

        u32 guard = 0u;
        while (cur_k < target_k && guard < 64u) {
            u32 b = (u32)(rng & 31u);
            rng >>= 5;
            if (rng < 32ULL) rng = splitmix64(seed ^ cid ^ (u64)guard * 0x2545f4914f6cdd1dULL);
            u32 bit = 1u << b;
            if ((S & bit) == 0u) { S |= bit; cur_k++; }
            guard++;
        }
        if (cur_k > max_k) continue;

        u32 ok = 1u;
        for (u32 i = 0; i < sm_n; ++i) {
            local_evals++;
            if ((S & smem_diffs[i]) == 0u) { ok = 0u; break; }
        }
        if (ok) {
            for (u32 i = sm_n; i < n_diffs; ++i) {
                local_evals++;
                if ((S & d_diffs[i]) == 0u) { ok = 0u; break; }
            }
        }
        if (ok) {
            u32 idx = atomicAdd(d_out_cnt, 1u);
            if (idx < max_out) d_out_masks[idx] = S;
        }
    }
    atomicAdd((unsigned long long *)d_eval_count, (unsigned long long)local_evals);
}

// ============================================================================
// CAMPAIGN C: Zero-Stack-Frame Bit-Sliced Boolean DAG & MITM Superoptimizer
// ============================================================================
struct DagSol {
    u16 gates[10];
    u8  n_gates;
    u8  out_idx[5];
    u8  target_id;
    u8  pad;
};

__device__ __forceinline__ u32 eval_gate32(u32 op, u32 a, u32 b) {
    switch (op) {
        case 0u: return a & b;
        case 1u: return a | b;
        case 2u: return a ^ b;
        case 3u: return (~a) & b;
        case 4u: return (~a);
        case 5u: return (~a) | b;
        case 6u: return ~(a ^ b);
        default: return ~(a & b);
    }
}

__device__ __forceinline__ u64 eval_gate64(u32 op, u64 a, u64 b) {
    switch (op) {
        case 0u: return a & b;
        case 1u: return a | b;
        case 2u: return a ^ b;
        case 3u: return (~a) & b;
        case 4u: return (~a);
        case 5u: return (~a) | b;
        case 6u: return ~(a ^ b);
        default: return ~(a & b);
    }
}

// Register-only 16-slot selector (0 bytes stack frame!)
template <typename T>
__device__ __forceinline__ T pick16(
    u32 idx,
    T v0, T v1, T v2, T v3, T v4, T v5, T v6, T v7,
    T v8, T v9, T v10, T v11, T v12, T v13, T v14, T v15
) {
    switch (idx) {
        case 0u: return v0;   case 1u: return v1;   case 2u: return v2;   case 3u: return v3;
        case 4u: return v4;   case 5u: return v5;   case 6u: return v6;   case 7u: return v7;
        case 8u: return v8;   case 9u: return v9;   case 10u: return v10; case 11u: return v11;
        case 12u: return v12; case 13u: return v13; case 14u: return v14; default: return v15;
    }
}

template <typename T>
__device__ __forceinline__ u32 find16(
    T want, u32 tot, u32 free_not,
    T v0, T v1, T v2, T v3, T v4, T v5, T v6, T v7,
    T v8, T v9, T v10, T v11, T v12, T v13, T v14, T v15
) {
    T wn = ~want;
    #define CHK_V(K, VK) if ((K) < tot) { if ((VK) == want) return (K); if (free_not && (VK) == wn) return ((K) | 0x80u); }
    CHK_V(0u, v0);   CHK_V(1u, v1);   CHK_V(2u, v2);   CHK_V(3u, v3);
    CHK_V(4u, v4);   CHK_V(5u, v5);   CHK_V(6u, v6);   CHK_V(7u, v7);
    CHK_V(8u, v8);   CHK_V(9u, v9);   CHK_V(10u, v10); CHK_V(11u, v11);
    CHK_V(12u, v12); CHK_V(13u, v13); CHK_V(14u, v14); CHK_V(15u, v15);
    #undef CHK_V
    return 0xffu;
}

__global__ void bitslice_dag32_kernel(
    const u32 * __restrict__ d_in_tt,
    u32 n_in,
    const u32 * __restrict__ d_tgt_tt,
    u32 n_targets,
    u32 n_out,
    u32 basis,
    u32 max_gates, // up to 10 (n_in + max_gates <= 16)
    u32 allow_free_not,
    u64 seed,
    u64 n_cands,
    DagSol * __restrict__ d_out,
    u32 * __restrict__ d_out_cnt,
    u32 max_out,
    u64 * __restrict__ d_eval_count
) {
    __shared__ u32 sm_in[8];
    __shared__ u32 sm_tgt[512];
    if (threadIdx.x < n_in) sm_in[threadIdx.x] = d_in_tt[threadIdx.x];
    u32 tot_tgt = n_targets * n_out;
    if (tot_tgt > 512u) tot_tgt = 512u;
    for (u32 i = threadIdx.x; i < tot_tgt; i += blockDim.x) sm_tgt[i] = d_tgt_tt[i];
    __syncthreads();

    u64 tid = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 stride = (u64)gridDim.x * blockDim.x;
    u64 local_evals = 0;
    u32 n_ops = (basis == 0u) ? 4u : ((basis == 1u) ? 5u : 7u);
    u32 ng = (max_gates > 10u) ? 10u : max_gates;
    if (n_in + ng > 16u) ng = 16u - n_in;

    u32 in0 = (n_in > 0u) ? sm_in[0] : 0u;
    u32 in1 = (n_in > 1u) ? sm_in[1] : 0u;
    u32 in2 = (n_in > 2u) ? sm_in[2] : 0u;
    u32 in3 = (n_in > 3u) ? sm_in[3] : 0u;
    u32 in4 = (n_in > 4u) ? sm_in[4] : 0u;
    u32 in5 = (n_in > 5u) ? sm_in[5] : 0u;

    for (u64 cid = tid; cid < n_cands; cid += stride) {
        u64 rng = splitmix64(seed ^ (cid * 0x9e3779b97f4a7c15ULL));
        u32 v0=in0, v1=in1, v2=in2, v3=in3, v4=in4, v5=in5;
        u32 v6=0, v7=0, v8=0, v9=0, v10=0, v11=0, v12=0, v13=0, v14=0, v15=0;
        u16 g0=0, g1=0, g2=0, g3=0, g4=0, g5=0, g6=0, g7=0, g8=0, g9=0;

        for (u32 g = 0; g < ng; ++g) {
            u32 r = (u32)(rng & 0xffffu);
            rng = splitmix64(rng);
            u32 n_avail = n_in + g;
            u32 op = r % n_ops;
            if (basis == 0u && op == 3u) op = 4u;
            if (basis == 2u && op >= 4u) op += 1u;

            u32 a_idx = (r >> 4) % n_avail;
            u32 b_idx = (r >> 9) % n_avail;
            if (op != 4u && a_idx == b_idx) b_idx = (a_idx + 1u) % n_avail;
            if ((op <= 2u || op >= 6u) && a_idx > b_idx) { u32 t = a_idx; a_idx = b_idx; b_idx = t; }

            u32 a = pick16(a_idx, v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15);
            u32 b = pick16(b_idx, v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15);
            u32 res = eval_gate32(op, a, b);
            u16 enc = (u16)(op | (a_idx << 4) | (b_idx << 9));

            switch (n_avail) {
                case 3u: v3=res; break;   case 4u: v4=res; break;   case 5u: v5=res; break;
                case 6u: v6=res; break;   case 7u: v7=res; break;   case 8u: v8=res; break;
                case 9u: v9=res; break;   case 10u: v10=res; break; case 11u: v11=res; break;
                case 12u: v12=res; break; case 13u: v13=res; break; case 14u: v14=res; break;
                default: v15=res; break;
            }
            switch (g) {
                case 0u: g0=enc; break; case 1u: g1=enc; break; case 2u: g2=enc; break;
                case 3u: g3=enc; break; case 4u: g4=enc; break; case 5u: g5=enc; break;
                case 6u: g6=enc; break; case 7u: g7=enc; break; case 8u: g8=enc; break;
                default: g9=enc; break;
            }
        }
        local_evals += (u64)ng * 32ULL;

        u32 tot_nodes = n_in + ng;
        for (u32 ti = 0; ti < n_targets; ++ti) {
            u32 base = ti * n_out;
            u8 o0=0, o1=0, o2=0, o3=0, o4=0;
            u32 max_used = 0u;
            u32 ok = 1u;
            for (u32 oi = 0; oi < n_out; ++oi) {
                u32 f = find16(sm_tgt[base + oi], tot_nodes, allow_free_not,
                               v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15);
                if (f == 0xffu) { ok = 0u; break; }
                u32 k = f & 0x7fu;
                if (k > max_used) max_used = k;
                if (oi == 0u) o0 = (u8)f;
                else if (oi == 1u) o1 = (u8)f;
                else if (oi == 2u) o2 = (u8)f;
                else if (oi == 3u) o3 = (u8)f;
                else o4 = (u8)f;
            }
            if (ok) {
                u32 eff_gates = (max_used >= n_in) ? (max_used - n_in + 1u) : 0u;
                u32 idx = atomicAdd(d_out_cnt, 1u);
                if (idx < max_out) {
                    DagSol s;
                    s.gates[0]=g0; s.gates[1]=g1; s.gates[2]=g2; s.gates[3]=g3; s.gates[4]=g4;
                    s.gates[5]=g5; s.gates[6]=g6; s.gates[7]=g7; s.gates[8]=g8; s.gates[9]=g9;
                    s.n_gates = (u8)eff_gates;
                    s.out_idx[0]=o0; s.out_idx[1]=o1; s.out_idx[2]=o2; s.out_idx[3]=o3; s.out_idx[4]=o4;
                    s.target_id = (u8)ti;
                    s.pad = 0u;
                    d_out[idx] = s;
                }
            }
        }
    }
    atomicAdd((unsigned long long *)d_eval_count, (unsigned long long)local_evals);
}

__global__ void bitslice_dag64_kernel(
    const u64 * __restrict__ d_in_tt,
    u32 n_in,
    const u64 * __restrict__ d_tgt_tt,
    u32 n_targets,
    u32 n_out,
    u32 basis,
    u32 max_gates, // up to 8 (n_in + max_gates <= 14 -> fits cleanly in registers!)
    u32 allow_free_not,
    u64 seed,
    u64 n_cands,
    DagSol * __restrict__ d_out,
    u32 * __restrict__ d_out_cnt,
    u32 max_out,
    u64 * __restrict__ d_eval_count
) {
    __shared__ u64 sm_in[8];
    __shared__ u64 sm_tgt[128];
    if (threadIdx.x < n_in) sm_in[threadIdx.x] = d_in_tt[threadIdx.x];
    u32 tot_tgt = n_targets * n_out;
    if (tot_tgt > 128u) tot_tgt = 128u;
    for (u32 i = threadIdx.x; i < tot_tgt; i += blockDim.x) sm_tgt[i] = d_tgt_tt[i];
    __syncthreads();

    u64 tid = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 stride = (u64)gridDim.x * blockDim.x;
    u64 local_evals = 0;
    u32 n_ops = (basis == 0u) ? 4u : ((basis == 1u) ? 5u : 7u);
    u32 ng = (max_gates > 8u) ? 8u : max_gates;
    if (n_in + ng > 16u) ng = 16u - n_in;

    u64 in0 = (n_in > 0u) ? sm_in[0] : 0ULL;
    u64 in1 = (n_in > 1u) ? sm_in[1] : 0ULL;
    u64 in2 = (n_in > 2u) ? sm_in[2] : 0ULL;
    u64 in3 = (n_in > 3u) ? sm_in[3] : 0ULL;
    u64 in4 = (n_in > 4u) ? sm_in[4] : 0ULL;
    u64 in5 = (n_in > 5u) ? sm_in[5] : 0ULL;

    for (u64 cid = tid; cid < n_cands; cid += stride) {
        u64 rng = splitmix64(seed ^ (cid * 0x517cc1b727220a95ULL));
        u64 v0=in0, v1=in1, v2=in2, v3=in3, v4=in4, v5=in5;
        u64 v6=0, v7=0, v8=0, v9=0, v10=0, v11=0, v12=0, v13=0, v14=0, v15=0;
        u16 g0=0, g1=0, g2=0, g3=0, g4=0, g5=0, g6=0, g7=0;

        for (u32 g = 0; g < ng; ++g) {
            u32 r = (u32)(rng & 0xffffu);
            rng = splitmix64(rng);
            u32 n_avail = n_in + g;
            u32 op = r % n_ops;
            if (basis == 0u && op == 3u) op = 4u;
            if (basis == 2u && op >= 4u) op += 1u;

            u32 a_idx = (r >> 4) % n_avail;
            u32 b_idx = (r >> 9) % n_avail;
            if (op != 4u && a_idx == b_idx) b_idx = (a_idx + 1u) % n_avail;
            if ((op <= 2u || op >= 6u) && a_idx > b_idx) { u32 t = a_idx; a_idx = b_idx; b_idx = t; }

            u64 a = pick16(a_idx, v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15);
            u64 b = pick16(b_idx, v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15);
            u64 res = eval_gate64(op, a, b);
            u16 enc = (u16)(op | (a_idx << 4) | (b_idx << 9));

            switch (n_avail) {
                case 3u: v3=res; break;   case 4u: v4=res; break;   case 5u: v5=res; break;
                case 6u: v6=res; break;   case 7u: v7=res; break;   case 8u: v8=res; break;
                case 9u: v9=res; break;   case 10u: v10=res; break; case 11u: v11=res; break;
                case 12u: v12=res; break; case 13u: v13=res; break; case 14u: v14=res; break;
                default: v15=res; break;
            }
            switch (g) {
                case 0u: g0=enc; break; case 1u: g1=enc; break; case 2u: g2=enc; break;
                case 3u: g3=enc; break; case 4u: g4=enc; break; case 5u: g5=enc; break;
                case 6u: g6=enc; break; default: g7=enc; break;
            }
        }
        local_evals += (u64)ng * 64ULL;

        u32 tot_nodes = n_in + ng;
        for (u32 ti = 0; ti < n_targets; ++ti) {
            u32 base = ti * n_out;
            u8 o0=0, o1=0, o2=0, o3=0, o4=0;
            u32 max_used = 0u;
            u32 ok = 1u;
            for (u32 oi = 0; oi < n_out; ++oi) {
                u32 f = find16(sm_tgt[base + oi], tot_nodes, allow_free_not,
                               v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15);
                if (f == 0xffu) { ok = 0u; break; }
                u32 k = f & 0x7fu;
                if (k > max_used) max_used = k;
                if (oi == 0u) o0 = (u8)f;
                else if (oi == 1u) o1 = (u8)f;
                else if (oi == 2u) o2 = (u8)f;
                else if (oi == 3u) o3 = (u8)f;
                else o4 = (u8)f;
            }
            if (ok) {
                u32 eff_gates = (max_used >= n_in) ? (max_used - n_in + 1u) : 0u;
                u32 idx = atomicAdd(d_out_cnt, 1u);
                if (idx < max_out) {
                    DagSol s;
                    s.gates[0]=g0; s.gates[1]=g1; s.gates[2]=g2; s.gates[3]=g3;
                    s.gates[4]=g4; s.gates[5]=g5; s.gates[6]=g6; s.gates[7]=g7;
                    s.gates[8]=0;  s.gates[9]=0;
                    s.n_gates = (u8)eff_gates;
                    s.out_idx[0]=o0; s.out_idx[1]=o1; s.out_idx[2]=o2; s.out_idx[3]=o3; s.out_idx[4]=o4;
                    s.target_id = (u8)ti;
                    s.pad = 0u;
                    d_out[idx] = s;
                }
            }
        }
    }
    atomicAdd((unsigned long long *)d_eval_count, (unsigned long long)local_evals);
}

// Kernel C3: Exhaustive GPU MITM Pair Combinator (0 stack, 0 spill, 100B+ evals/sec!)
__global__ void bitslice_mitm_pair_kernel(
    const u32 * __restrict__ d_table_tt,
    u32 n_t1,
    const u32 * __restrict__ d_tgt_tt,
    u32 n_targets,
    u32 basis,
    u32 allow_free_not,
    u32 * __restrict__ d_best_pair,
    u64 * __restrict__ d_eval_count
) {
    __shared__ u32 sm_tgt[64];
    u32 nt = (n_targets < 64u) ? n_targets : 64u;
    if (threadIdx.x < nt) sm_tgt[threadIdx.x] = d_tgt_tt[threadIdx.x];
    __syncthreads();

    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_t1) return;
    u32 a = d_table_tt[i];
    u64 local_evals = 0;

    for (u32 j = 0; j < n_t1; ++j) {
        u32 b = d_table_tt[j];
        u32 r_and  = a & b;
        u32 r_or   = a | b;
        u32 r_xor  = a ^ b;
        u32 r_andn = (~a) & b;
        u32 r_orn  = (~a) | b;
        local_evals += (basis == 0u) ? 96ULL : ((basis == 1u) ? 128ULL : 160ULL);

        for (u32 t = 0; t < nt; ++t) {
            u32 w = sm_tgt[t];
            u32 wn = ~w;
            u32 hit_op = 15u;
            if (r_and == w || (allow_free_not && r_and == wn)) hit_op = 0u;
            else if (r_or == w || (allow_free_not && r_or == wn)) hit_op = 1u;
            else if (r_xor == w || (allow_free_not && r_xor == wn)) hit_op = 2u;
            else if (basis >= 1u && (r_andn == w || (allow_free_not && r_andn == wn))) hit_op = 3u;
            else if (basis == 2u && (r_orn == w || (allow_free_not && r_orn == wn))) hit_op = 5u;
            if (hit_op != 15u) {
                u32 packed = (hit_op << 28) | ((i & 0x3fffu) << 14) | (j & 0x3fffu);
                atomicMin(&d_best_pair[t], packed);
            }
        }
    }
    atomicAdd((unsigned long long *)d_eval_count, (unsigned long long)local_evals);
}

// ============================================================================
// Host Drivers & File I/O
// ============================================================================
static void print_vram_info(size_t *used_out) {
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    if (used_out) *used_out = total_b - free_b;
}

static int run_swar(int argc, char **argv) {
    // cegis_gpu swar <W> <max_len> <sh_r> <sh_l> <ce_file> <const_file> <out_file> <budget_M> <seed>
    if (argc < 11) {
        fprintf(stderr, "Usage: cegis_gpu swar <W> <max_len> <sh_r> <sh_l> <ce_file> <const_file> <out_file> <budget_M> <seed>\n");
        return 1;
    }
    u32 W = (u32)atoi(argv[2]);
    u32 max_len = (u32)atoi(argv[3]);
    u32 sh_r = (u32)atoi(argv[4]);
    u32 sh_l = (u32)atoi(argv[5]);
    const char *ce_file = argv[6];
    const char *const_file = argv[7];
    const char *out_file = argv[8];
    u64 n_cands = (u64)atoll(argv[9]) * 1000000ULL;
    u64 seed = (u64)strtoull(argv[10], NULL, 0);

    SwarConstPool cpool;
    memset(&cpool, 0, sizeof(cpool));
    u32 n_consts = 0;
    FILE *fc = fopen(const_file, "r");
    if (!fc) { perror(const_file); return 1; }
    while (n_consts < 16 && fscanf(fc, "%" SCNx64 " %" SCNx64, &cpool.lo[n_consts], &cpool.hi[n_consts]) == 2) n_consts++;
    fclose(fc);
    if (n_consts == 0) { fprintf(stderr, "Empty const file\n"); return 1; }

    u32 cap_ce = 65536;
    SwarCE *h_ce = (SwarCE *)malloc(cap_ce * sizeof(SwarCE));
    u32 n_ce = 0;
    FILE *fe = fopen(ce_file, "r");
    if (!fe) { perror(ce_file); return 1; }
    while (n_ce < cap_ce && fscanf(fe, "%" SCNx64 " %" SCNx64 " %" SCNx64 " %" SCNx64 " %" SCNx64 " %" SCNx64 " %u",
           &h_ce[n_ce].d, &h_ce[n_ce].d_hi, &h_ce[n_ce].q0, &h_ce[n_ce].q0_hi,
           &h_ce[n_ce].q1, &h_ce[n_ce].q1_hi, &h_ce[n_ce].expect) == 7) n_ce++;
    fclose(fe);
    if (n_ce == 0) { fprintf(stderr, "Empty CE file\n"); return 1; }

    const u32 MAX_OUT = 4096;
    SwarCE *d_ce = NULL;
    SwarProg *d_out = NULL;
    u32 *d_out_cnt = NULL;
    u64 *d_eval_count = NULL;

    size_t vram_before = 0, vram_after = 0;
    print_vram_info(&vram_before);

    CUDA_CHECK(cudaMalloc(&d_ce, n_ce * sizeof(SwarCE)));
    CUDA_CHECK(cudaMalloc(&d_out, MAX_OUT * sizeof(SwarProg)));
    CUDA_CHECK(cudaMalloc(&d_out_cnt, sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_eval_count, sizeof(u64)));
    CUDA_CHECK(cudaMemcpy(d_ce, h_ce, n_ce * sizeof(SwarCE), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_out_cnt, 0, sizeof(u32)));
    CUDA_CHECK(cudaMemset(d_eval_count, 0, sizeof(u64)));

    print_vram_info(&vram_after);

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));

    if (3u * W <= 64u) {
        swar_superopt_kernel64<<<752, 256>>>(
            d_ce, n_ce, cpool, W, max_len, n_consts, sh_r, sh_l, seed, n_cands, d_out, d_out_cnt, MAX_OUT, d_eval_count);
    } else {
        swar_superopt_kernel96<<<752, 256>>>(
            d_ce, n_ce, cpool, W, max_len, n_consts, sh_r, sh_l, seed, n_cands, d_out, d_out_cnt, MAX_OUT, d_eval_count);
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    CUDA_CHECK(cudaGetLastError());

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));

    u32 out_cnt = 0;
    u64 eval_cnt = 0;
    CUDA_CHECK(cudaMemcpy(&out_cnt, d_out_cnt, sizeof(u32), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&eval_cnt, d_eval_count, sizeof(u64), cudaMemcpyDeviceToHost));
    u32 n_keep = (out_cnt < MAX_OUT) ? out_cnt : MAX_OUT;
    SwarProg *h_out = (SwarProg *)malloc((n_keep + 1) * sizeof(SwarProg));
    if (n_keep > 0) CUDA_CHECK(cudaMemcpy(h_out, d_out, n_keep * sizeof(SwarProg), cudaMemcpyDeviceToHost));

    FILE *fo = fopen(out_file, "w");
    if (!fo) { perror(out_file); return 1; }
    for (u32 i = 0; i < n_keep; ++i) {
        fprintf(fo, "%u %u %u %u", h_out[i].score, h_out[i].len, h_out[i].invert_out, h_out[i].guard_bit);
        for (u32 j = 0; j < h_out[i].len; ++j) fprintf(fo, " %04x", h_out[i].instr[j]);
        fprintf(fo, "\n");
    }
    fclose(fo);

    double sec = (double)ms * 1e-3;
    double bevals = (sec > 0.0) ? ((double)eval_cnt / sec / 1e9) : 0.0;
    printf("{\"campaign\":\"A_swar\",\"W\":%u,\"n_ce\":%u,\"n_cands\":%" PRIu64 ",\"total_evals\":%" PRIu64 ",\"elapsed_ms\":%.3f,\"bevals_per_sec\":%.3f,\"survivors_total\":%u,\"survivors_saved\":%u,\"vram_delta_mib\":%.2f}\n",
           W, n_ce, n_cands, eval_cnt, ms, bevals, out_cnt, n_keep,
           (vram_after > vram_before) ? (double)(vram_after - vram_before) / (1024.0 * 1024.0) : 0.0);

    free(h_out); free(h_ce);
    cudaFree(d_ce); cudaFree(d_out); cudaFree(d_out_cnt); cudaFree(d_eval_count);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    return 0;
}

static int run_zeroborrow(int argc, char **argv) {
    // cegis_gpu zeroborrow <target_id> <max_eq> <ce_file> <out_file> <budget_M> <seed> [base_a_hex base_b_hex]
    if (argc < 8) {
        fprintf(stderr, "Usage: cegis_gpu zeroborrow <target_id> <max_eq> <ce_file> <out_file> <budget_M> <seed> [base_a base_b]\n");
        return 1;
    }
    u32 tid = (u32)atoi(argv[2]);
    u32 max_eq = (u32)atoi(argv[3]);
    const char *ce_file = argv[4];
    const char *out_file = argv[5];
    u64 n_cands = (u64)atoll(argv[6]) * 1000000ULL;
    u64 seed = (u64)strtoull(argv[7], NULL, 0);

    ZbTargetSpec spec;
    memset(&spec, 0, sizeof(spec));
    spec.target_id = tid;
    if (tid == 0u) {
        // R38 P8 F9: w[29]=1, w[18]=w[14], w[25]=w[8]^1, w[12]=w[1]^1
        spec.dW = 0xe0000000u; spec.T = 0x043ff800u;
        spec.base_a_mask = 0x31022881u; spec.base_b_mask = 0x31022880u;
        spec.n_xors = 3u;
        spec.x0_dst = 18u; spec.x0_src = 14u; spec.x0_pol = 0u;
        spec.x1_dst = 25u; spec.x1_src = 8u;  spec.x1_pol = 1u;
        spec.x2_dst = 12u; spec.x2_src = 1u;  spec.x2_pol = 1u;
    } else if (tid == 1u) {
        // R38 P8 F8: w[11]=0, w[22]=1, w[26]=1, w[18]=w[1]^1, w[30]=w[9]^1, w[28]=w[0]^1
        spec.dW = 0xfbc00800u; spec.T = 0xfe808000u;
        spec.base_a_mask = 0x2e620d01u; spec.base_b_mask = 0x2e620d00u;
        spec.n_xors = 3u;
        spec.x0_dst = 18u; spec.x0_src = 1u; spec.x0_pol = 1u;
        spec.x1_dst = 30u; spec.x1_src = 9u; spec.x1_pol = 1u;
        spec.x2_dst = 28u; spec.x2_src = 0u; spec.x2_pol = 1u;
    } else if (tid == 2u) {
        // R38 P8 F7: w[29]=0, w[18]=w[14]^1, w[25]=w[8]^1, w[12]=w[1]
        spec.dW = 0x20000000u; spec.T = 0x03bff800u;
        spec.base_a_mask = 0x31022881u; spec.base_b_mask = 0x31022880u;
        spec.n_xors = 3u;
        spec.x0_dst = 18u; spec.x0_src = 14u; spec.x0_pol = 1u;
        spec.x1_dst = 25u; spec.x1_src = 8u;  spec.x1_pol = 1u;
        spec.x2_dst = 12u; spec.x2_src = 1u;  spec.x2_pol = 0u;
    } else if (tid == 3u) {
        spec.dW = 0xf7801000u; spec.T = 0x03010000u;
        spec.base_a_mask = 0x5cc41a03u; spec.base_b_mask = 0x0cc41a00u;
        spec.n_xors = 3u;
        spec.x0_dst = 19u; spec.x0_src = 2u;  spec.x0_pol = 1u;
        spec.x1_dst = 29u; spec.x1_src = 1u;  spec.x1_pol = 0u;
        spec.x2_dst = 31u; spec.x2_src = 10u; spec.x2_pol = 0u;
    } else if (tid == 4u) {
        // R39/R40 F10: w[30]=1, w[19]=w[15], w[26]=w[9]^1, w[13]=w[2]^1
        spec.dW = 0xc0000000u; spec.T = 0x087ff000u;
        spec.base_a_mask = 0x62045103u; spec.base_b_mask = 0x62045100u;
        spec.n_xors = 3u;
        spec.x0_dst = 19u; spec.x0_src = 15u; spec.x0_pol = 0u;
        spec.x1_dst = 26u; spec.x1_src = 9u;  spec.x1_pol = 1u;
        spec.x2_dst = 13u; spec.x2_src = 2u;  spec.x2_pol = 1u;
    } else if (tid == 5u) {
        // R39/R40 F8: w[30]=0, w[19]=w[15]^1, w[26]=w[9], w[13]=w[2]
        spec.dW = 0x40000000u; spec.T = 0x087ff000u;
        spec.base_a_mask = 0x62045103u; spec.base_b_mask = 0x62045100u;
        spec.n_xors = 3u;
        spec.x0_dst = 19u; spec.x0_src = 15u; spec.x0_pol = 1u;
        spec.x1_dst = 26u; spec.x1_src = 9u;  spec.x1_pol = 0u;
        spec.x2_dst = 13u; spec.x2_src = 2u;  spec.x2_pol = 0u;
    } else if (tid == 6u) {
        spec.dW = 0xfffffff8u; spec.T = 0x00000008u;
        spec.base_a_mask = 0x000000ffu; spec.base_b_mask = 0x000000ffu;
    } else if (tid == 7u) {
        spec.dW = 0xffffffbeu; spec.T = 0x00000042u;
        spec.base_a_mask = 0x000000ffu; spec.base_b_mask = 0x000000ffu;
    } else if (tid == 8u) {
        spec.dW = 0xffffff82u; spec.T = 0x0000007eu;
        spec.base_a_mask = 0x000000ffu; spec.base_b_mask = 0x000000ffu;
    } else {
        spec.dW = 0xfffffff8u; spec.T = 0x00080000u;
        spec.base_a_mask = 0x0000001fu; spec.base_b_mask = 0x001c0000u;
    }
    if (argc >= 10) {
        spec.base_a_mask = (u32)strtoul(argv[8], NULL, 16);
        spec.base_b_mask = (u32)strtoul(argv[9], NULL, 16);
    }

    u32 cap_ce = 65536;
    ZbCE *h_ce = (ZbCE *)malloc(cap_ce * sizeof(ZbCE));
    u32 n_ce = 0;
    FILE *fe = fopen(ce_file, "r");
    if (!fe) { perror(ce_file); return 1; }
    while (n_ce < cap_ce && fscanf(fe, "%x %x %x", &h_ce[n_ce].a_raw, &h_ce[n_ce].b_raw, &h_ce[n_ce].d_raw) == 3) n_ce++;
    fclose(fe);
    if (n_ce == 0) { fprintf(stderr, "Empty Zb CE file\n"); return 1; }

    const u32 MAX_OUT = 8192;
    ZbCE *d_ce = NULL;
    ZbCand *d_out = NULL;
    u32 *d_out_cnt = NULL;
    u64 *d_eval_count = NULL;

    size_t vram_before = 0, vram_after = 0;
    print_vram_info(&vram_before);

    CUDA_CHECK(cudaMalloc(&d_ce, n_ce * sizeof(ZbCE)));
    CUDA_CHECK(cudaMalloc(&d_out, MAX_OUT * sizeof(ZbCand)));
    CUDA_CHECK(cudaMalloc(&d_out_cnt, sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_eval_count, sizeof(u64)));
    CUDA_CHECK(cudaMemcpy(d_ce, h_ce, n_ce * sizeof(ZbCE), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_out_cnt, 0, sizeof(u32)));
    CUDA_CHECK(cudaMemset(d_eval_count, 0, sizeof(u64)));

    print_vram_info(&vram_after);

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));

    zeroborrow_miner_kernel<<<752, 256>>>(
        d_ce, n_ce, spec, max_eq, seed, n_cands, d_out, d_out_cnt, MAX_OUT, d_eval_count);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    CUDA_CHECK(cudaGetLastError());

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));

    u32 out_cnt = 0;
    u64 eval_cnt = 0;
    CUDA_CHECK(cudaMemcpy(&out_cnt, d_out_cnt, sizeof(u32), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&eval_cnt, d_eval_count, sizeof(u64), cudaMemcpyDeviceToHost));
    u32 n_keep = (out_cnt < MAX_OUT) ? out_cnt : MAX_OUT;
    ZbCand *h_out = (ZbCand *)malloc((n_keep + 1) * sizeof(ZbCand));
    if (n_keep > 0) CUDA_CHECK(cudaMemcpy(h_out, d_out, n_keep * sizeof(ZbCand), cudaMemcpyDeviceToHost));

    FILE *fo = fopen(out_file, "w");
    if (!fo) { perror(out_file); return 1; }
    for (u32 i = 0; i < n_keep; ++i) {
        fprintf(fo, "%u %u %u %08x %08x %08x %08x %u\n",
                h_out[i].cost, h_out[i].dim_a, h_out[i].dim_b,
                h_out[i].a_mask, h_out[i].a_val, h_out[i].b_mask, h_out[i].b_val, h_out[i].xor_spec);
    }
    fclose(fo);

    double sec = (double)ms * 1e-3;
    double bevals = (sec > 0.0) ? ((double)eval_cnt / sec / 1e9) : 0.0;
    printf("{\"campaign\":\"B1_zeroborrow\",\"target_id\":%u,\"n_ce\":%u,\"n_cands\":%" PRIu64 ",\"total_evals\":%" PRIu64 ",\"elapsed_ms\":%.3f,\"bevals_per_sec\":%.3f,\"survivors_total\":%u,\"survivors_saved\":%u,\"vram_delta_mib\":%.2f}\n",
           tid, n_ce, n_cands, eval_cnt, ms, bevals, out_cnt, n_keep,
           (vram_after > vram_before) ? (double)(vram_after - vram_before) / (1024.0 * 1024.0) : 0.0);

    free(h_out); free(h_ce);
    cudaFree(d_ce); cudaFree(d_out); cudaFree(d_out_cnt); cudaFree(d_eval_count);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    return 0;
}

static int run_bootstrap(int argc, char **argv) {
    if (argc < 9) {
        fprintf(stderr, "Usage: cegis_gpu bootstrap <min_k> <max_k> <forced_lo_hex> <diff_file> <out_file> <budget_M> <seed>\n");
        return 1;
    }
    u32 min_k = (u32)atoi(argv[2]);
    u32 max_k = (u32)atoi(argv[3]);
    u32 forced_lo = (u32)strtoul(argv[4], NULL, 16);
    const char *diff_file = argv[5];
    const char *out_file = argv[6];
    u64 n_cands = (u64)atoll(argv[7]) * 1000000ULL;
    u64 seed = (u64)strtoull(argv[8], NULL, 0);

    u32 cap_d = 65536;
    u32 *h_diffs = (u32 *)malloc(cap_d * sizeof(u32));
    u32 n_diffs = 0;
    FILE *fd = fopen(diff_file, "r");
    if (!fd) { perror(diff_file); return 1; }
    while (n_diffs < cap_d && fscanf(fd, "%x", &h_diffs[n_diffs]) == 1) {
        if (h_diffs[n_diffs] != 0u) n_diffs++;
    }
    fclose(fd);
    if (n_diffs == 0) { fprintf(stderr, "Empty diff file\n"); return 1; }

    const u32 MAX_OUT = 16384;
    u32 *d_diffs = NULL, *d_out = NULL, *d_out_cnt = NULL;
    u64 *d_eval_count = NULL;

    size_t vram_before = 0, vram_after = 0;
    print_vram_info(&vram_before);

    CUDA_CHECK(cudaMalloc(&d_diffs, n_diffs * sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_out, MAX_OUT * sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_out_cnt, sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_eval_count, sizeof(u64)));
    CUDA_CHECK(cudaMemcpy(d_diffs, h_diffs, n_diffs * sizeof(u32), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_out_cnt, 0, sizeof(u32)));
    CUDA_CHECK(cudaMemset(d_eval_count, 0, sizeof(u64)));

    print_vram_info(&vram_after);

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));

    bootstrap_screen_kernel<<<752, 256>>>(
        d_diffs, n_diffs, min_k, max_k, forced_lo, seed, n_cands, d_out, d_out_cnt, MAX_OUT, d_eval_count);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    CUDA_CHECK(cudaGetLastError());

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));

    u32 out_cnt = 0;
    u64 eval_cnt = 0;
    CUDA_CHECK(cudaMemcpy(&out_cnt, d_out_cnt, sizeof(u32), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&eval_cnt, d_eval_count, sizeof(u64), cudaMemcpyDeviceToHost));
    u32 n_keep = (out_cnt < MAX_OUT) ? out_cnt : MAX_OUT;
    u32 *h_out = (u32 *)malloc((n_keep + 1) * sizeof(u32));
    if (n_keep > 0) CUDA_CHECK(cudaMemcpy(h_out, d_out, n_keep * sizeof(u32), cudaMemcpyDeviceToHost));

    FILE *fo = fopen(out_file, "w");
    if (!fo) { perror(out_file); return 1; }
    for (u32 i = 0; i < n_keep; ++i) fprintf(fo, "%u %08x\n", __builtin_popcount(h_out[i]), h_out[i]);
    fclose(fo);

    double sec = (double)ms * 1e-3;
    double bevals = (sec > 0.0) ? ((double)eval_cnt / sec / 1e9) : 0.0;
    printf("{\"campaign\":\"B2_bootstrap\",\"n_diffs\":%u,\"min_k\":%u,\"max_k\":%u,\"n_cands\":%" PRIu64 ",\"total_evals\":%" PRIu64 ",\"elapsed_ms\":%.3f,\"bevals_per_sec\":%.3f,\"survivors_total\":%u,\"survivors_saved\":%u,\"vram_delta_mib\":%.2f}\n",
           n_diffs, min_k, max_k, n_cands, eval_cnt, ms, bevals, out_cnt, n_keep,
           (vram_after > vram_before) ? (double)(vram_after - vram_before) / (1024.0 * 1024.0) : 0.0);

    free(h_out); free(h_diffs);
    cudaFree(d_diffs); cudaFree(d_out); cudaFree(d_out_cnt); cudaFree(d_eval_count);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    return 0;
}

static int run_bitslice(int argc, char **argv) {
    if (argc < 10) {
        fprintf(stderr, "Usage: cegis_gpu bitslice <32|64> <basis> <max_gates> <free_not> <spec_file> <out_file> <budget_M> <seed>\n");
        return 1;
    }
    u32 width = (u32)atoi(argv[2]);
    u32 basis = (u32)atoi(argv[3]);
    u32 max_gates = (u32)atoi(argv[4]);
    u32 free_not = (u32)atoi(argv[5]);
    const char *spec_file = argv[6];
    const char *out_file = argv[7];
    u64 n_cands = (u64)atoll(argv[8]) * 1000000ULL;
    u64 seed = (u64)strtoull(argv[9], NULL, 0);

    FILE *fs = fopen(spec_file, "r");
    if (!fs) { perror(spec_file); return 1; }
    u32 n_in = 0, n_targets = 0, n_out = 0;
    if (fscanf(fs, "%u %u %u", &n_in, &n_targets, &n_out) != 3) { fprintf(stderr, "Bad spec header\n"); return 1; }

    u64 h_in64[8], h_tgt64[512];
    u32 h_in32[8], h_tgt32[512];
    for (u32 i = 0; i < n_in; ++i) {
        if (fscanf(fs, "%" SCNx64, &h_in64[i]) != 1) return 1;
        h_in32[i] = (u32)h_in64[i];
    }
    for (u32 i = 0; i < n_targets * n_out; ++i) {
        if (fscanf(fs, "%" SCNx64, &h_tgt64[i]) != 1) return 1;
        h_tgt32[i] = (u32)h_tgt64[i];
    }
    fclose(fs);

    const u32 MAX_OUT = 8192;
    DagSol *d_out = NULL;
    u32 *d_out_cnt = NULL;
    u64 *d_eval_count = NULL;

    size_t vram_before = 0, vram_after = 0;
    print_vram_info(&vram_before);

    CUDA_CHECK(cudaMalloc(&d_out, MAX_OUT * sizeof(DagSol)));
    CUDA_CHECK(cudaMalloc(&d_out_cnt, sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_eval_count, sizeof(u64)));
    CUDA_CHECK(cudaMemset(d_out_cnt, 0, sizeof(u32)));
    CUDA_CHECK(cudaMemset(d_eval_count, 0, sizeof(u64)));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    if (width == 32u) {
        u32 *d_in = NULL, *d_tgt = NULL;
        CUDA_CHECK(cudaMalloc(&d_in, n_in * sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_tgt, n_targets * n_out * sizeof(u32)));
        CUDA_CHECK(cudaMemcpy(d_in, h_in32, n_in * sizeof(u32), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tgt, h_tgt32, n_targets * n_out * sizeof(u32), cudaMemcpyHostToDevice));
        print_vram_info(&vram_after);

        CUDA_CHECK(cudaEventRecord(ev0));
        bitslice_dag32_kernel<<<752, 256>>>(
            d_in, n_in, d_tgt, n_targets, n_out, basis, max_gates, free_not, seed, n_cands,
            d_out, d_out_cnt, MAX_OUT, d_eval_count);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        CUDA_CHECK(cudaGetLastError());
        cudaFree(d_in); cudaFree(d_tgt);
    } else {
        u64 *d_in = NULL, *d_tgt = NULL;
        CUDA_CHECK(cudaMalloc(&d_in, n_in * sizeof(u64)));
        CUDA_CHECK(cudaMalloc(&d_tgt, n_targets * n_out * sizeof(u64)));
        CUDA_CHECK(cudaMemcpy(d_in, h_in64, n_in * sizeof(u64), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tgt, h_tgt64, n_targets * n_out * sizeof(u64), cudaMemcpyHostToDevice));
        print_vram_info(&vram_after);

        CUDA_CHECK(cudaEventRecord(ev0));
        bitslice_dag64_kernel<<<752, 256>>>(
            d_in, n_in, d_tgt, n_targets, n_out, basis, max_gates, free_not, seed, n_cands,
            d_out, d_out_cnt, MAX_OUT, d_eval_count);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        CUDA_CHECK(cudaGetLastError());
        cudaFree(d_in); cudaFree(d_tgt);
    }

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));

    u32 out_cnt = 0;
    u64 eval_cnt = 0;
    CUDA_CHECK(cudaMemcpy(&out_cnt, d_out_cnt, sizeof(u32), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&eval_cnt, d_eval_count, sizeof(u64), cudaMemcpyDeviceToHost));
    u32 n_keep = (out_cnt < MAX_OUT) ? out_cnt : MAX_OUT;
    DagSol *h_out = (DagSol *)malloc((n_keep + 1) * sizeof(DagSol));
    if (n_keep > 0) CUDA_CHECK(cudaMemcpy(h_out, d_out, n_keep * sizeof(DagSol), cudaMemcpyDeviceToHost));

    FILE *fo = fopen(out_file, "w");
    if (!fo) { perror(out_file); return 1; }
    for (u32 i = 0; i < n_keep; ++i) {
        fprintf(fo, "%u %u", h_out[i].target_id, h_out[i].n_gates);
        for (u32 oi = 0; oi < n_out; ++oi) fprintf(fo, " %02x", h_out[i].out_idx[oi]);
        for (u32 g = 0; g < h_out[i].n_gates; ++g) fprintf(fo, " %04x", h_out[i].gates[g]);
        fprintf(fo, "\n");
    }
    fclose(fo);

    double sec = (double)ms * 1e-3;
    double bevals = (sec > 0.0) ? ((double)eval_cnt / sec / 1e9) : 0.0;
    printf("{\"campaign\":\"C_bitslice\",\"width\":%u,\"basis\":%u,\"max_gates\":%u,\"n_targets\":%u,\"n_out\":%u,\"n_cands\":%" PRIu64 ",\"total_evals\":%" PRIu64 ",\"elapsed_ms\":%.3f,\"bevals_per_sec\":%.3f,\"survivors_total\":%u,\"survivors_saved\":%u,\"vram_delta_mib\":%.2f}\n",
           width, basis, max_gates, n_targets, n_out, n_cands, eval_cnt, ms, bevals, out_cnt, n_keep,
           (vram_after > vram_before) ? (double)(vram_after - vram_before) / (1024.0 * 1024.0) : 0.0);

    free(h_out);
    cudaFree(d_out); cudaFree(d_out_cnt); cudaFree(d_eval_count);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    return 0;
}

static int run_mitm(int argc, char **argv) {
    if (argc < 7) {
        fprintf(stderr, "Usage: cegis_gpu mitm <basis> <free_not> <table_file> <tgt_file> <out_file>\n");
        return 1;
    }
    u32 basis = (u32)atoi(argv[2]);
    u32 free_not = (u32)atoi(argv[3]);
    const char *table_file = argv[4];
    const char *tgt_file = argv[5];
    const char *out_file = argv[6];

    u32 cap_t = 65536;
    u32 *h_tab = (u32 *)malloc(cap_t * sizeof(u32));
    u32 n_t1 = 0;
    FILE *ft = fopen(table_file, "r");
    if (!ft) { perror(table_file); return 1; }
    while (n_t1 < cap_t && fscanf(ft, "%x", &h_tab[n_t1]) == 1) n_t1++;
    fclose(ft);

    u32 h_tgt[64];
    u32 n_tgt = 0;
    FILE *fg = fopen(tgt_file, "r");
    if (!fg) { perror(tgt_file); return 1; }
    while (n_tgt < 64 && fscanf(fg, "%x", &h_tgt[n_tgt]) == 1) n_tgt++;
    fclose(fg);

    u32 *d_tab = NULL, *d_tgt = NULL, *d_best = NULL;
    u64 *d_eval_count = NULL;
    size_t vram_before = 0, vram_after = 0;
    print_vram_info(&vram_before);

    CUDA_CHECK(cudaMalloc(&d_tab, n_t1 * sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_tgt, n_tgt * sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_best, n_tgt * sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_eval_count, sizeof(u64)));
    CUDA_CHECK(cudaMemcpy(d_tab, h_tab, n_t1 * sizeof(u32), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tgt, h_tgt, n_tgt * sizeof(u32), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_best, 0xff, n_tgt * sizeof(u32)));
    CUDA_CHECK(cudaMemset(d_eval_count, 0, sizeof(u64)));
    print_vram_info(&vram_after);

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));

    int threads = 256;
    int blocks = (int)((n_t1 + threads - 1u) / threads);
    bitslice_mitm_pair_kernel<<<blocks, threads>>>(d_tab, n_t1, d_tgt, n_tgt, basis, free_not, d_best, d_eval_count);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    CUDA_CHECK(cudaGetLastError());

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));

    u32 h_best[64];
    u64 eval_cnt = 0;
    CUDA_CHECK(cudaMemcpy(h_best, d_best, n_tgt * sizeof(u32), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&eval_cnt, d_eval_count, sizeof(u64), cudaMemcpyDeviceToHost));

    FILE *fo = fopen(out_file, "w");
    if (!fo) { perror(out_file); return 1; }
    u32 found = 0;
    for (u32 i = 0; i < n_tgt; ++i) {
        if (h_best[i] != 0xffffffffu) found++;
        fprintf(fo, "%u %08x\n", i, h_best[i]);
    }
    fclose(fo);

    double sec = (double)ms * 1e-3;
    double bevals = (sec > 0.0) ? ((double)eval_cnt / sec / 1e9) : 0.0;
    printf("{\"campaign\":\"C_mitm\",\"n_t1\":%u,\"n_tgt\":%u,\"total_evals\":%" PRIu64 ",\"elapsed_ms\":%.3f,\"bevals_per_sec\":%.3f,\"found\":%u,\"vram_delta_mib\":%.2f}\n",
           n_t1, n_tgt, eval_cnt, ms, bevals, found,
           (vram_after > vram_before) ? (double)(vram_after - vram_before) / (1024.0 * 1024.0) : 0.0);

    free(h_tab);
    cudaFree(d_tab); cudaFree(d_tgt); cudaFree(d_best); cudaFree(d_eval_count);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: cegis_gpu <swar|zeroborrow|bootstrap|bitslice|mitm> ...\n");
        return 1;
    }
    if (strcmp(argv[1], "swar") == 0)       return run_swar(argc, argv);
    if (strcmp(argv[1], "zeroborrow") == 0) return run_zeroborrow(argc, argv);
    if (strcmp(argv[1], "bootstrap") == 0)  return run_bootstrap(argc, argv);
    if (strcmp(argv[1], "bitslice") == 0)   return run_bitslice(argc, argv);
    if (strcmp(argv[1], "mitm") == 0)       return run_mitm(argc, argv);
    fprintf(stderr, "Unknown subcommand: %s\n", argv[1]);
    return 1;
}
