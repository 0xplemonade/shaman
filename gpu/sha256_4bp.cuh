// sha256_4bp.cuh — Exact 4-Bitplane Generalized-Condition SHA-256 Propagator
// Shared __host__ __device__ core for CUDA (sm_61..sm_120) and C++17 CPU reference.
//
// Representation:
//   Each 32-bit word X is stored as 4 x uint32_t bitplanes (m00, m01, m10, m11).
//   Bit j (0 = LSB .. 31 = MSB) of:
//     m00 : (L_j=0, R_j=0) allowed   [symbol '0']
//     m01 : (L_j=0, R_j=1) allowed   [symbol 'n', matching trail-rs / pairs.py]
//     m10 : (L_j=1, R_j=0) allowed   [symbol 'u', matching trail-rs / pairs.py]
//     m11 : (L_j=1, R_j=1) allowed   [symbol '1']
//
//   Standard Mendel-Nad-Schlaffer / trail-rs symbols:
//     '=' or '-' : (1,0,0,1)   'u' : (0,0,1,0)   'n' : (0,1,0,0)
//     '0'        : (1,0,0,0)   '1' : (0,0,0,1)   'x' : (0,1,1,0)
//     '?'        : (1,1,1,1)   '#' : (0,0,0,0) [contradiction]
//
// All bit-local operations (XOR, ROTR, SHR, Ch, Maj, and carry-pair DP for 32-bit
// modular addition) execute word-parallel across all 32 bits simultaneously using
// LOP3.LUT and SHF.R (__funnelshift_r) on NVIDIA GPUs (sm_50..sm_120).

#pragma once

#include <stdint.h>

#ifdef __CUDACC__
#define HD __host__ __device__ __forceinline__
#else
#define HD inline
#endif

namespace sha256_4bp {

// First 40 SHA-256 round constants K[0..39]
static constexpr uint32_t SHA256_K[40] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u
};

#ifdef __CUDACC__
__device__ __constant__ static const uint32_t D_SHA256_K[40] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u
};
#endif

HD uint32_t get_sha256_k(int t) {
#ifdef __CUDA_ARCH__
    return D_SHA256_K[t];
#else
    return SHA256_K[t];
#endif
}

// ---------------------------------------------------------------------------
// Hardware bitwise primitives (explicit LOP3.LUT & SHF.R on CUDA)
// ---------------------------------------------------------------------------

// (a & b) | c  -> LOP3 imm = (0xF0 & 0xCC) | 0xAA = 0xEA
HD uint32_t lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
#ifdef __CUDA_ARCH__
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
#else
    return (a & b) | c;
#endif
}

// a | b | c -> LOP3 imm = 0xFE
HD uint32_t lop3_or3(uint32_t a, uint32_t b, uint32_t c) {
#ifdef __CUDA_ARCH__
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xFE;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
#else
    return a | b | c;
#endif
}

// a & b & c -> LOP3 imm = 0x80
HD uint32_t lop3_and3(uint32_t a, uint32_t b, uint32_t c) {
#ifdef __CUDA_ARCH__
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0x80;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
#else
    return a & b & c;
#endif
}

// a ^ b ^ c -> LOP3 imm = 0x96
HD uint32_t lop3_xor3(uint32_t a, uint32_t b, uint32_t c) {
#ifdef __CUDA_ARCH__
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
#else
    return a ^ b ^ c;
#endif
}

// (a | b) & c -> LOP3 imm = (0xF0 | 0xCC) & 0xAA = 0xA8
HD uint32_t lop3_or_and(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xA8;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
#else
    return (a | b) & c;
#endif
}

// (e & f) | (~e & g) -> LOP3 imm = 0xCA
HD uint32_t lop3_ch(uint32_t e, uint32_t f, uint32_t g) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xCA;" : "=r"(r) : "r"(e), "r"(f), "r"(g));
    return r;
#else
    return (e & f) | ((~e) & g);
#endif
}

// (a & b) | (a & c) | (b & c) -> LOP3 imm = 0xE8
HD uint32_t lop3_maj(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xE8;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
#else
    return (a & b) | (a & c) | (b & c);
#endif
}

// a & b & ~c -> LOP3 imm = 0x40
HD uint32_t lop3_and_not(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0x40;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
#else
    return a & b & (~c);
#endif
}

// a & ~(b | c) -> LOP3 imm = 0x10
HD uint32_t lop3_and_not2(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0x10;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
#else
    return a & (~(b | c));
#endif
}

// (a & ~b) | c -> LOP3 imm = 0xBA
HD uint32_t lop3_and_not_or(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xBA;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
#else
    return (a & (~b)) | c;
#endif
}

// (a ^ b) | c -> LOP3 imm = 0xBE
HD uint32_t lop3_xor_or(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xBE;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
#else
    return (a ^ b) | c;
#endif
}

HD uint32_t rotr32(uint32_t x, uint32_t r) {
#ifdef __CUDA_ARCH__
    return __funnelshift_r(x, x, r);
#else
    return (x >> r) | (x << (32u - r));
#endif
}

HD uint32_t rotl32(uint32_t x, uint32_t r) {
#ifdef __CUDA_ARCH__
    return __funnelshift_l(x, x, r);
#else
    return (x << r) | (x >> (32u - r));
#endif
}

HD int popc32(uint32_t x) {
#ifdef __CUDA_ARCH__
    return __popc(x);
#elif defined(_MSC_VER)
    x = x - ((x >> 1) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    return (int)((((x + (x >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24);
#else
    return __builtin_popcount(x);
#endif
}

// ---------------------------------------------------------------------------
// 4-Bitplane Generalized-Condition Word (16 bytes)
// ---------------------------------------------------------------------------
struct Word4BP {
    uint32_t m00;
    uint32_t m01;
    uint32_t m10;
    uint32_t m11;

    HD static Word4BP any() { return {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu}; }
    HD static Word4BP equal() { return {0xFFFFFFFFu, 0u, 0u, 0xFFFFFFFFu}; }
    HD static Word4BP from_const(uint32_t v) { return {~v, 0u, 0u, v}; }
    HD static Word4BP from_pair(uint32_t L, uint32_t R) {
        return {(~L) & (~R), (~L) & R, L & (~R), L & R};
    }

    HD uint32_t valid_bits() const {
        return lop3_or3(m00, m01, m10) | m11;
    }

    HD bool has_conflict() const {
        return valid_bits() != 0xFFFFFFFFu;
    }

    HD bool contains_pair(uint32_t L, uint32_t R) const {
        uint32_t b00 = (~L) & (~R);
        uint32_t b01 = (~L) & R;
        uint32_t b10 = L & (~R);
        uint32_t b11 = L & R;
        uint32_t hit = lop3_and_or(b00, m00, lop3_and_or(b01, m01, lop3_and_or(b10, m10, b11 & m11)));
        return hit == 0xFFFFFFFFu;
    }

    // Intersect in-place; sets changed_acc |= diff_bits and returns true if conflict arises.
    HD bool intersect(const Word4BP &o, uint32_t &changed_acc) {
        uint32_t n00 = m00 & o.m00;
        uint32_t n01 = m01 & o.m01;
        uint32_t n10 = m10 & o.m10;
        uint32_t n11 = m11 & o.m11;
        changed_acc = lop3_and_not_or(m00, o.m00, changed_acc);
        changed_acc = lop3_and_not_or(m01, o.m01, changed_acc);
        changed_acc = lop3_and_not_or(m10, o.m10, changed_acc);
        changed_acc = lop3_and_not_or(m11, o.m11, changed_acc);
        m00 = n00; m01 = n01; m10 = n10; m11 = n11;
        return has_conflict();
    }

    // Count how many bits are fixed to concrete '0' or '1' (singleton equal).
    HD int count_fixed_val_bits() const {
        uint32_t df = m01 | m10;
        uint32_t only0 = lop3_and_not2(m00, m11, df);
        uint32_t only1 = lop3_and_not2(m11, m00, df);
        return popc32(only0 | only1);
    }

    // Count total allowed options across all 32 bits (32 = fully concrete, 128 = all '?').
    HD int total_domain_size() const {
        return popc32(m00) + popc32(m01) + popc32(m10) + popc32(m11);
    }

    // True iff every bit j has a uniquely determined signed difference (L_j - R_j in {-1, 0, +1}),
    // so the 32-bit modular difference delta = L - R (mod 2^32) is exact!
    HD bool has_exact_delta() const {
        uint32_t eq_p = m00 | m11;
        uint32_t df_p = m01 | m10;
        return ((eq_p & df_p) == 0u) && ((m01 & m10) == 0u);
    }

    // Exact modular difference L - R (mod 2^32), valid when has_exact_delta() is true.
    HD uint32_t exact_delta() const {
        return m10 - m01;
    }
};

// ---------------------------------------------------------------------------
// Rotations & Shifts
// ---------------------------------------------------------------------------

HD Word4BP rotr4(const Word4BP &x, uint32_t r) {
    return {rotr32(x.m00, r), rotr32(x.m01, r), rotr32(x.m10, r), rotr32(x.m11, r)};
}

HD Word4BP rotl4(const Word4BP &x, uint32_t r) {
    return {rotl32(x.m00, r), rotl32(x.m01, r), rotl32(x.m10, r), rotl32(x.m11, r)};
}

HD Word4BP shr4(const Word4BP &x, uint32_t s) {
    uint32_t top = ~0u << (32u - s);
    return {(x.m00 >> s) | top, x.m01 >> s, x.m10 >> s, x.m11 >> s};
}

// Backward projection of Y = SHR(X, s) onto X
HD Word4BP shr4_back(const Word4BP &y, uint32_t s) {
    uint32_t lo = (1u << s) - 1u;
    return {(y.m00 << s) | lo, (y.m01 << s) | lo, (y.m10 << s) | lo, (y.m11 << s) | lo};
}

// ---------------------------------------------------------------------------
// Exact 2-Input XOR: Z = X ^ Y (forward + backward arc-consistent)
// ---------------------------------------------------------------------------

HD Word4BP xor2_fwd(const Word4BP &x, const Word4BP &y) {
    Word4BP z;
    z.m00 = lop3_and_or(x.m00, y.m00, lop3_and_or(x.m01, y.m01, lop3_and_or(x.m10, y.m10, x.m11 & y.m11)));
    z.m01 = lop3_and_or(x.m00, y.m01, lop3_and_or(x.m01, y.m00, lop3_and_or(x.m10, y.m11, x.m11 & y.m10)));
    z.m10 = lop3_and_or(x.m00, y.m10, lop3_and_or(x.m01, y.m11, lop3_and_or(x.m10, y.m00, x.m11 & y.m01)));
    z.m11 = lop3_and_or(x.m00, y.m11, lop3_and_or(x.m01, y.m10, lop3_and_or(x.m10, y.m01, x.m11 & y.m00)));
    return z;
}

HD bool prop_xor2(Word4BP &x, Word4BP &y, Word4BP &z, uint32_t &chg) {
    if (z.intersect(xor2_fwd(x, y), chg)) return true;
    if (x.intersect(xor2_fwd(z, y), chg)) return true;
    if (y.intersect(xor2_fwd(z, x), chg)) return true;
    return false;
}

// Exact SHA-256 linear diffusion maps:
//   Sigma0(x) = ROTR(x,2)  ^ ROTR(x,13) ^ ROTR(x,22)
//   Sigma1(x) = ROTR(x,6)  ^ ROTR(x,11) ^ ROTR(x,25)
//   sigma0(x) = ROTR(x,7)  ^ ROTR(x,18) ^ SHR(x,3)
//   sigma1(x) = ROTR(x,17) ^ ROTR(x,19) ^ SHR(x,10)
HD bool prop_rot3_xor(Word4BP &x, Word4BP &out, uint32_t r1, uint32_t r2, uint32_t r3, uint32_t &chg) {
    Word4BP a = rotr4(x, r1);
    Word4BP b = rotr4(x, r2);
    Word4BP c = rotr4(x, r3);
    Word4BP u = xor2_fwd(a, b);
    uint32_t dummy = 0;
    if (out.intersect(xor2_fwd(u, c), chg)) return true;
    if (u.intersect(xor2_fwd(out, c), dummy)) return true;
    if (c.intersect(xor2_fwd(out, u), dummy)) return true;
    if (a.intersect(xor2_fwd(u, b), dummy)) return true;
    if (b.intersect(xor2_fwd(u, a), dummy)) return true;
    if (x.intersect(rotl4(a, r1), chg)) return true;
    if (x.intersect(rotl4(b, r2), chg)) return true;
    if (x.intersect(rotl4(c, r3), chg)) return true;
    return false;
}

HD bool prop_rot2_shr_xor(Word4BP &x, Word4BP &out, uint32_t r1, uint32_t r2, uint32_t s3, uint32_t &chg) {
    Word4BP a = rotr4(x, r1);
    Word4BP b = rotr4(x, r2);
    Word4BP c = shr4(x, s3);
    Word4BP u = xor2_fwd(a, b);
    uint32_t dummy = 0;
    if (out.intersect(xor2_fwd(u, c), chg)) return true;
    if (u.intersect(xor2_fwd(out, c), dummy)) return true;
    if (c.intersect(xor2_fwd(out, u), dummy)) return true;
    if (a.intersect(xor2_fwd(u, b), dummy)) return true;
    if (b.intersect(xor2_fwd(u, a), dummy)) return true;
    if (x.intersect(rotl4(a, r1), chg)) return true;
    if (x.intersect(rotl4(b, r2), chg)) return true;
    if (x.intersect(shr4_back(c, s3), chg)) return true;
    return false;
}

// ---------------------------------------------------------------------------
// Exact Ch(E, F, G) = (E & F) ^ (~E & G) = Z (forward + backward)
// ---------------------------------------------------------------------------

HD bool prop_ch(Word4BP &e, Word4BP &f, Word4BP &g, Word4BP &z, uint32_t &chg) {
    uint32_t fL0 = f.m00 | f.m01, fL1 = f.m10 | f.m11;
    uint32_t fR0 = f.m00 | f.m10, fR1 = f.m01 | f.m11;
    uint32_t gL0 = g.m00 | g.m01, gL1 = g.m10 | g.m11;
    uint32_t gR0 = g.m00 | g.m10, gR1 = g.m01 | g.m11;
    uint32_t f_any = fL0 | fL1;
    uint32_t g_any = gL0 | gL1;
    uint32_t e00f = e.m00 & f_any;
    uint32_t e11g = e.m11 & g_any;

    Word4BP zf;
    zf.m00 = lop3_and_or(e00f, g.m00, lop3_and_or(e11g, f.m00, lop3_and_or(e.m01, gL0 & fR0, lop3_and3(e.m10, fL0, gR0))));
    zf.m01 = lop3_and_or(e00f, g.m01, lop3_and_or(e11g, f.m01, lop3_and_or(e.m01, gL0 & fR1, lop3_and3(e.m10, fL0, gR1))));
    zf.m10 = lop3_and_or(e00f, g.m10, lop3_and_or(e11g, f.m10, lop3_and_or(e.m01, gL1 & fR0, lop3_and3(e.m10, fL1, gR0))));
    zf.m11 = lop3_and_or(e00f, g.m11, lop3_and_or(e11g, f.m11, lop3_and_or(e.m01, gL1 & fR1, lop3_and3(e.m10, fL1, gR1))));
    if (z.intersect(zf, chg)) return true;

    // Exact backward projection onto E, F, G simultaneously
    uint32_t gz_match = lop3_and_or(g.m00, z.m00, lop3_and_or(g.m01, z.m01, lop3_and_or(g.m10, z.m10, g.m11 & z.m11)));
    uint32_t fz_match = lop3_and_or(f.m00, z.m00, lop3_and_or(f.m01, z.m01, lop3_and_or(f.m10, z.m10, f.m11 & z.m11)));

    uint32_t z01_gL0 = lop3_and_or(z.m00, fR0, z.m01 & fR1);
    uint32_t z01_gL1 = lop3_and_or(z.m10, fR0, z.m11 & fR1);
    uint32_t z01_fR0 = lop3_and_or(z.m00, gL0, z.m10 & gL1);
    uint32_t z01_fR1 = lop3_and_or(z.m01, gL0, z.m11 & gL1);

    uint32_t z10_fL0 = lop3_and_or(z.m00, gR0, z.m01 & gR1);
    uint32_t z10_fL1 = lop3_and_or(z.m10, gR0, z.m11 & gR1);
    uint32_t z10_gR0 = lop3_and_or(z.m00, fL0, z.m10 & fL1);
    uint32_t z10_gR1 = lop3_and_or(z.m01, fL0, z.m11 & fL1);

    uint32_t e00_s = e00f & gz_match;
    uint32_t e11_s = e11g & fz_match;
    uint32_t e01_s = e.m01 & lop3_and_or(z01_gL0, gL0, z01_gL1 & gL1);
    uint32_t e10_s = e.m10 & lop3_and_or(z10_fL0, fL0, z10_fL1 & fL1);

    Word4BP es = {e00_s, e01_s, e10_s, e11_s};
    Word4BP fs = {
        lop3_and_or(e11g, z.m00, lop3_and_or(e.m01, z01_fR0, lop3_and_or(e.m10, z10_fL0, e00_s))),
        lop3_and_or(e11g, z.m01, lop3_and_or(e.m01, z01_fR1, lop3_and_or(e.m10, z10_fL0, e00_s))),
        lop3_and_or(e11g, z.m10, lop3_and_or(e.m01, z01_fR0, lop3_and_or(e.m10, z10_fL1, e00_s))),
        lop3_and_or(e11g, z.m11, lop3_and_or(e.m01, z01_fR1, lop3_and_or(e.m10, z10_fL1, e00_s)))
    };
    Word4BP gs = {
        lop3_and_or(e00f, z.m00, lop3_and_or(e.m01, z01_gL0, lop3_and_or(e.m10, z10_gR0, e11_s))),
        lop3_and_or(e00f, z.m01, lop3_and_or(e.m01, z01_gL0, lop3_and_or(e.m10, z10_gR1, e11_s))),
        lop3_and_or(e00f, z.m10, lop3_and_or(e.m01, z01_gL1, lop3_and_or(e.m10, z10_gR0, e11_s))),
        lop3_and_or(e00f, z.m11, lop3_and_or(e.m01, z01_gL1, lop3_and_or(e.m10, z10_gR1, e11_s)))
    };

    if (e.intersect(es, chg)) return true;
    if (f.intersect(fs, chg)) return true;
    if (g.intersect(gs, chg)) return true;
    return false;
}

// ---------------------------------------------------------------------------
// Exact Maj(A, B, C) = (A & B) | (A & C) | (B & C) = Z (forward + backward)
// ---------------------------------------------------------------------------

struct MajModes {
    uint32_t m00, m01, m10, m11, m0c, m1c, mc0, mc1, mcc;
};

HD MajModes compute_maj_modes(const Word4BP &a, const Word4BP &b) {
    MajModes m;
    m.m00 = a.m00 & b.m00;
    m.m01 = a.m01 & b.m01;
    m.m10 = a.m10 & b.m10;
    m.m11 = a.m11 & b.m11;
    m.m0c = lop3_and_or(a.m00, b.m01, a.m01 & b.m00);
    m.m1c = lop3_and_or(a.m10, b.m11, a.m11 & b.m10);
    m.mc0 = lop3_and_or(a.m00, b.m10, a.m10 & b.m00);
    m.mc1 = lop3_and_or(a.m01, b.m11, a.m11 & b.m01);
    m.mcc = lop3_and_or(a.m00, b.m11, lop3_and_or(a.m11, b.m00, lop3_and_or(a.m01, b.m10, a.m10 & b.m01)));
    return m;
}

HD Word4BP maj_back_one(const Word4BP &a, const Word4BP &b, const Word4BP &z) {
    MajModes m = compute_maj_modes(a, b);
    uint32_t any_c = lop3_and_or(m.m00, z.m00, lop3_and_or(m.m01, z.m01, lop3_and_or(m.m10, z.m10, m.m11 & z.m11)));
    uint32_t nR0 = lop3_and_or(m.m0c, z.m00, m.m1c & z.m10);
    uint32_t nR1 = lop3_and_or(m.m0c, z.m01, m.m1c & z.m11);
    uint32_t nL0 = lop3_and_or(m.mc0, z.m00, m.mc1 & z.m01);
    uint32_t nL1 = lop3_and_or(m.mc0, z.m10, m.mc1 & z.m11);
    return {
        lop3_and_or(m.mcc, z.m00, lop3_or3(any_c, nR0, nL0)),
        lop3_and_or(m.mcc, z.m01, lop3_or3(any_c, nR1, nL0)),
        lop3_and_or(m.mcc, z.m10, lop3_or3(any_c, nR0, nL1)),
        lop3_and_or(m.mcc, z.m11, lop3_or3(any_c, nR1, nL1))
    };
}

HD bool prop_maj(Word4BP &a, Word4BP &b, Word4BP &c, Word4BP &z, uint32_t &chg) {
    MajModes m = compute_maj_modes(a, b);
    uint32_t cL0 = c.m00 | c.m01, cL1 = c.m10 | c.m11;
    uint32_t cR0 = c.m00 | c.m10, cR1 = c.m01 | c.m11;
    uint32_t c_any = cL0 | cL1;

    Word4BP zf = {
        lop3_and_or(m.m00, c_any, lop3_and_or(m.m0c, cR0, lop3_and_or(m.mc0, cL0, m.mcc & c.m00))),
        lop3_and_or(m.m01, c_any, lop3_and_or(m.m0c, cR1, lop3_and_or(m.mc1, cL0, m.mcc & c.m01))),
        lop3_and_or(m.m10, c_any, lop3_and_or(m.m1c, cR0, lop3_and_or(m.mc0, cL1, m.mcc & c.m10))),
        lop3_and_or(m.m11, c_any, lop3_and_or(m.m1c, cR1, lop3_and_or(m.mc1, cL1, m.mcc & c.m11)))
    };
    if (z.intersect(zf, chg)) return true;

    // Symmetric backward refinement of A, B, C from pre-update (A, B, C) and refined Z
    Word4BP cs = maj_back_one(a, b, z);
    Word4BP bs = maj_back_one(a, c, z);
    Word4BP as = maj_back_one(b, c, z);
    if (a.intersect(as, chg)) return true;
    if (b.intersect(bs, chg)) return true;
    if (c.intersect(cs, chg)) return true;
    return false;
}

// ---------------------------------------------------------------------------
// Exact 32-bit Modular Addition: Z = (X + Y) mod 2^32
// Word-parallel 4-bitplane Carry-Pair DP (exact forward + backward arc consistency)
// ---------------------------------------------------------------------------
// Carry index encoding: p = (cL << 1) | cR in {0=00, 1=01, 2=10, 3=11}.
// Sum bucket encoding:  sL = xL + yL in {0,1,2}, sR = xR + yR in {0,1,2}.
// Index idx(sL, sR) = 3*sL + sR in {0..8}.

HD bool prop_add(Word4BP &x, Word4BP &y, Word4BP &z, uint32_t &chg) {
    // 1. 9 sum-bucket bitplanes S[3*sL + sR]
    uint32_t S0 = x.m00 & y.m00;                                                               // (0,0)
    uint32_t S1 = lop3_and_or(x.m00, y.m01, x.m01 & y.m00);                                    // (0,1)
    uint32_t S2 = x.m01 & y.m01;                                                               // (0,2)
    uint32_t S3 = lop3_and_or(x.m00, y.m10, x.m10 & y.m00);                                    // (1,0)
    uint32_t S4 = lop3_and_or(x.m00, y.m11, lop3_and_or(x.m11, y.m00, lop3_and_or(x.m01, y.m10, x.m10 & y.m01))); // (1,1)
    uint32_t S5 = lop3_and_or(x.m01, y.m11, x.m11 & y.m01);                                    // (1,2)
    uint32_t S6 = x.m10 & y.m10;                                                               // (2,0)
    uint32_t S7 = lop3_and_or(x.m10, y.m11, x.m11 & y.m10);                                    // (2,1)
    uint32_t S8 = x.m11 & y.m11;                                                               // (2,2)

    // 2. 16 carry-transition bitplanes T[cin][cout] across all 32 bits in parallel
    // Single-lane (cin,co) -> allowed (s, z):
    //   (0,0): (0,0), (1,1)    (0,1): (2,0)    (1,0): (0,1)    (1,1): (1,0), (2,1)
    uint32_t T[4][4];
    // cin=00 (0,0)
    T[0][0] = lop3_and_or(S0, z.m00, lop3_and_or(S1, z.m01, lop3_and_or(S3, z.m10, S4 & z.m11)));
    T[0][1] = lop3_and_or(S2, z.m00, S5 & z.m10);
    T[0][2] = lop3_and_or(S6, z.m00, S7 & z.m01);
    T[0][3] = S8 & z.m00;
    // cin=01 (0,1)
    T[1][0] = lop3_and_or(S0, z.m01, S3 & z.m11);
    T[1][1] = lop3_and_or(S1, z.m00, lop3_and_or(S2, z.m01, lop3_and_or(S4, z.m10, S5 & z.m11)));
    T[1][2] = S6 & z.m01;
    T[1][3] = lop3_and_or(S7, z.m00, S8 & z.m01);
    // cin=10 (1,0)
    T[2][0] = lop3_and_or(S0, z.m10, S1 & z.m11);
    T[2][1] = S2 & z.m10;
    T[2][2] = lop3_and_or(S3, z.m00, lop3_and_or(S4, z.m01, lop3_and_or(S6, z.m10, S7 & z.m11)));
    T[2][3] = lop3_and_or(S5, z.m00, S8 & z.m10);
    // cin=11 (1,1)
    T[3][0] = S0 & z.m11;
    T[3][1] = lop3_and_or(S1, z.m10, S2 & z.m11);
    T[3][2] = lop3_and_or(S3, z.m01, S6 & z.m11);
    T[3][3] = lop3_and_or(S4, z.m00, lop3_and_or(S5, z.m01, lop3_and_or(S7, z.m10, S8 & z.m11)));

    // 3. Forward carry-in reachability from cin[bit 0] = {00}
    // Downward fixed-point iteration from top: converges in 1-3 steps on sparse/equal words,
    // and bounded at <= 32 iterations on the DAG bit 0 -> bit 31.
    uint32_t cin0 = 0xFFFFFFFFu, cin1 = 0xFFFFFFFEu, cin2 = 0xFFFFFFFEu, cin3 = 0xFFFFFFFEu;
#ifdef __CUDACC__
    #pragma unroll 1
#endif
    for (int iter = 0; iter < 32; ++iter) {
        uint32_t n0 = (lop3_and_or(cin0, T[0][0], lop3_and_or(cin1, T[1][0], lop3_and_or(cin2, T[2][0], cin3 & T[3][0]))) << 1) | 1u;
        uint32_t n1 =  lop3_and_or(cin0, T[0][1], lop3_and_or(cin1, T[1][1], lop3_and_or(cin2, T[2][1], cin3 & T[3][1]))) << 1;
        uint32_t n2 =  lop3_and_or(cin0, T[0][2], lop3_and_or(cin1, T[1][2], lop3_and_or(cin2, T[2][2], cin3 & T[3][2]))) << 1;
        uint32_t n3 =  lop3_and_or(cin0, T[0][3], lop3_and_or(cin1, T[1][3], lop3_and_or(cin2, T[2][3], cin3 & T[3][3]))) << 1;
        uint32_t diff = (cin0 ^ n0) | (cin1 ^ n1) | (cin2 ^ n2) | (cin3 ^ n3);
        cin0 = n0; cin1 = n1; cin2 = n2; cin3 = n3;
        if ((lop3_or3(cin0, cin1, cin2) | cin3) != 0xFFFFFFFFu) return true;
        if (diff == 0u) break;
    }

    // 4. Backward carry-out reachability from cout[bit 31] = {00, 01, 10, 11}
    uint32_t co0 = 0xFFFFFFFFu, co1 = 0xFFFFFFFFu, co2 = 0xFFFFFFFFu, co3 = 0xFFFFFFFFu;
#ifdef __CUDACC__
    #pragma unroll 1
#endif
    for (int iter = 0; iter < 32; ++iter) {
        uint32_t n0 = (lop3_and_or(co0, T[0][0], lop3_and_or(co1, T[0][1], lop3_and_or(co2, T[0][2], co3 & T[0][3]))) >> 1) | 0x80000000u;
        uint32_t n1 = (lop3_and_or(co0, T[1][0], lop3_and_or(co1, T[1][1], lop3_and_or(co2, T[1][2], co3 & T[1][3]))) >> 1) | 0x80000000u;
        uint32_t n2 = (lop3_and_or(co0, T[2][0], lop3_and_or(co1, T[2][1], lop3_and_or(co2, T[2][2], co3 & T[2][3]))) >> 1) | 0x80000000u;
        uint32_t n3 = (lop3_and_or(co0, T[3][0], lop3_and_or(co1, T[3][1], lop3_and_or(co2, T[3][2], co3 & T[3][3]))) >> 1) | 0x80000000u;
        uint32_t diff = (co0 ^ n0) | (co1 ^ n1) | (co2 ^ n2) | (co3 ^ n3);
        co0 = n0; co1 = n1; co2 = n2; co3 = n3;
        if ((lop3_or3(co0, co1, co2) | co3) != 0xFFFFFFFFu) return true;
        if (diff == 0u) break;
    }

    // 5. Pairwise valid carry transitions CC[cin][cout] = cin[p] & cout[q]
    uint32_t C00 = cin0 & co0, C01 = cin0 & co1, C02 = cin0 & co2, C03 = cin0 & co3;
    uint32_t C10 = cin1 & co0, C11 = cin1 & co1, C12 = cin1 & co2, C13 = cin1 & co3;
    uint32_t C20 = cin2 & co0, C21 = cin2 & co1, C22 = cin2 & co2, C23 = cin2 & co3;
    uint32_t C30 = cin3 & co0, C31 = cin3 & co1, C32 = cin3 & co2, C33 = cin3 & co3;

    // 6. Refine Z from (S, CC)
    // Unique (cin, co) per (sL, zL):
    //   s=0,z=0 -> (0,0)  s=0,z=1 -> (1,0)
    //   s=1,z=0 -> (1,1)  s=1,z=1 -> (0,0)
    //   s=2,z=0 -> (0,1)  s=2,z=1 -> (1,1)
    Word4BP zf;
    zf.m00 = lop3_and_or(S0, C00, lop3_and_or(S1, C11, lop3_and_or(S2, C01,
             lop3_and_or(S3, C22, lop3_and_or(S4, C33, lop3_and_or(S5, C23,
             lop3_and_or(S6, C02, lop3_and_or(S7, C13, S8 & C03))))))));
    zf.m01 = lop3_and_or(S0, C10, lop3_and_or(S1, C00, lop3_and_or(S2, C11,
             lop3_and_or(S3, C32, lop3_and_or(S4, C22, lop3_and_or(S5, C33,
             lop3_and_or(S6, C12, lop3_and_or(S7, C02, S8 & C13))))))));
    zf.m10 = lop3_and_or(S0, C20, lop3_and_or(S1, C31, lop3_and_or(S2, C21,
             lop3_and_or(S3, C00, lop3_and_or(S4, C11, lop3_and_or(S5, C01,
             lop3_and_or(S6, C22, lop3_and_or(S7, C33, S8 & C23))))))));
    zf.m11 = lop3_and_or(S0, C30, lop3_and_or(S1, C20, lop3_and_or(S2, C31,
             lop3_and_or(S3, C10, lop3_and_or(S4, C00, lop3_and_or(S5, C11,
             lop3_and_or(S6, C32, lop3_and_or(S7, C22, S8 & C33))))))));
    if (z.intersect(zf, chg)) return true;

    // 7. Refine S_ok[0..8] from (Z, CC) and project back to X and Y
    uint32_t K0 = lop3_and_or(z.m00, C00, lop3_and_or(z.m01, C10, lop3_and_or(z.m10, C20, z.m11 & C30)));
    uint32_t K1 = lop3_and_or(z.m00, C11, lop3_and_or(z.m01, C00, lop3_and_or(z.m10, C31, z.m11 & C20)));
    uint32_t K2 = lop3_and_or(z.m00, C01, lop3_and_or(z.m01, C11, lop3_and_or(z.m10, C21, z.m11 & C31)));
    uint32_t K3 = lop3_and_or(z.m00, C22, lop3_and_or(z.m01, C32, lop3_and_or(z.m10, C00, z.m11 & C10)));
    uint32_t K4 = lop3_and_or(z.m00, C33, lop3_and_or(z.m01, C22, lop3_and_or(z.m10, C11, z.m11 & C00)));
    uint32_t K5 = lop3_and_or(z.m00, C23, lop3_and_or(z.m01, C33, lop3_and_or(z.m10, C01, z.m11 & C11)));
    uint32_t K6 = lop3_and_or(z.m00, C02, lop3_and_or(z.m01, C12, lop3_and_or(z.m10, C22, z.m11 & C32)));
    uint32_t K7 = lop3_and_or(z.m00, C13, lop3_and_or(z.m01, C02, lop3_and_or(z.m10, C33, z.m11 & C22)));
    uint32_t K8 = lop3_and_or(z.m00, C03, lop3_and_or(z.m01, C13, lop3_and_or(z.m10, C23, z.m11 & C33)));

    Word4BP xs = {
        lop3_and_or(y.m00, K0, lop3_and_or(y.m01, K1, lop3_and_or(y.m10, K3, y.m11 & K4))),
        lop3_and_or(y.m00, K1, lop3_and_or(y.m01, K2, lop3_and_or(y.m10, K4, y.m11 & K5))),
        lop3_and_or(y.m00, K3, lop3_and_or(y.m01, K4, lop3_and_or(y.m10, K6, y.m11 & K7))),
        lop3_and_or(y.m00, K4, lop3_and_or(y.m01, K5, lop3_and_or(y.m10, K7, y.m11 & K8)))
    };
    Word4BP ys = {
        lop3_and_or(x.m00, K0, lop3_and_or(x.m01, K1, lop3_and_or(x.m10, K3, x.m11 & K4))),
        lop3_and_or(x.m00, K1, lop3_and_or(x.m01, K2, lop3_and_or(x.m10, K4, x.m11 & K5))),
        lop3_and_or(x.m00, K3, lop3_and_or(x.m01, K4, lop3_and_or(x.m10, K6, x.m11 & K7))),
        lop3_and_or(x.m00, K4, lop3_and_or(x.m01, K5, lop3_and_or(x.m10, K7, x.m11 & K8)))
    };
    if (x.intersect(xs, chg)) return true;
    if (y.intersect(ys, chg)) return true;
    return false;
}

// ---------------------------------------------------------------------------
// Exact 2-State Carry DP for Fixed Modular Difference: X_L - X_R == delta (mod 2^32)
// Eliminates multi-operand adder-tree carry-recombination loss AND strictly generalizes
// smc39_hull.c's addition_can_realize() to 4-bitplane generalized conditions.
// ---------------------------------------------------------------------------
HD bool prop_mod_diff(Word4BP &x, uint32_t delta, uint32_t &chg) {
    uint32_t eq = x.m00 | x.m11;
    uint32_t nd = ~delta;
    uint32_t T00 = lop3_and_or(nd, eq, delta & x.m10);
    uint32_t T01 = delta & x.m01;
    uint32_t T10 = nd & x.m10;
    uint32_t T11 = lop3_and_or(nd, x.m01, delta & eq);

    uint32_t cin0 = 0xFFFFFFFFu, cin1 = 0xFFFFFFFEu;
#ifdef __CUDACC__
    #pragma unroll 1
#endif
    for (int iter = 0; iter < 32; ++iter) {
        uint32_t n0 = (lop3_and_or(cin0, T00, cin1 & T10) << 1) | 1u;
        uint32_t n1 =  lop3_and_or(cin0, T01, cin1 & T11) << 1;
        uint32_t diff = (cin0 ^ n0) | (cin1 ^ n1);
        cin0 = n0; cin1 = n1;
        if ((cin0 | cin1) != 0xFFFFFFFFu) return true;
        if (diff == 0u) break;
    }

    uint32_t co0 = 0xFFFFFFFFu, co1 = 0xFFFFFFFFu;
#ifdef __CUDACC__
    #pragma unroll 1
#endif
    for (int iter = 0; iter < 32; ++iter) {
        uint32_t n0 = (lop3_and_or(co0, T00, co1 & T01) >> 1) | 0x80000000u;
        uint32_t n1 = (lop3_and_or(co0, T10, co1 & T11) >> 1) | 0x80000000u;
        uint32_t diff = (co0 ^ n0) | (co1 ^ n1);
        co0 = n0; co1 = n1;
        if ((co0 | co1) != 0xFFFFFFFFu) return true;
        if (diff == 0u) break;
    }

    uint32_t C00 = cin0 & co0, C01 = cin0 & co1;
    uint32_t C10 = cin1 & co0, C11 = cin1 & co1;
    uint32_t ok_eq = lop3_and_or(nd, C00, delta & C11);
    uint32_t ok_u  = lop3_and_or(nd, C10, delta & C00);
    uint32_t ok_n  = lop3_and_or(nd, C11, delta & C01);
    Word4BP mask = {ok_eq, ok_n, ok_u, ok_eq};
    return x.intersect(mask, chg);
}

// Helper: enforce exact modular sum identity sum(pos_terms) - sum(neg_terms) == 0 (mod 2^32)
// whenever >= k-1 of the k terms have exact_delta(). Returns true on conflict.
HD bool prop_linear_delta_sum(Word4BP **terms, const int *signs, int k, uint32_t &chg) {
    int unknown_idx = -1;
    int unknown_cnt = 0;
    uint32_t acc = 0u;
    for (int i = 0; i < k; ++i) {
        if (terms[i]->has_exact_delta()) {
            uint32_t d = terms[i]->exact_delta();
            acc = (signs[i] > 0) ? (acc + d) : (acc - d);
        } else {
            unknown_idx = i;
            ++unknown_cnt;
        }
    }
    if (unknown_cnt == 0) {
        return acc != 0u; // exact modular-difference contradiction!
    }
    if (unknown_cnt == 1) {
        // signs[u] * delta[u] + acc == 0  =>  delta[u] = -signs[u] * acc
        uint32_t req = (signs[unknown_idx] > 0) ? (0u - acc) : acc;
        return prop_mod_diff(*terms[unknown_idx], req, chg);
    }
    return false;
}

// ---------------------------------------------------------------------------
// SHA-256 Step & Message-Expansion Propagators
// ---------------------------------------------------------------------------
// State convention matching pairs.py & smc39_hull.c:
//   A[t + 4] holds a_t for t = -4 .. N-1 (CV: a_{-1}=A[3], b=A[2], c=A[1], d=A[0])
//   E[t + 4] holds e_t for t = -4 .. N-1 (CV: e_{-1}=E[3], f=E[2], g=E[1], h=E[0])
//   W[t]     holds W_t for t = 0 .. N-1
//   T1[t]    holds T1_t = E[t-4] + Sigma1(E[t-1]) + Ch(E[t-1..t-3]) + K[t] + W[t]

static constexpr int MAX_STEPS = 40;

struct TrailState4BP {
    Word4BP A[MAX_STEPS + 4];
    Word4BP E[MAX_STEPS + 4];
    Word4BP W[MAX_STEPS];
    Word4BP T1[MAX_STEPS];
};

// Helper versions that only flag `chg` on persistent operand x (not ephemeral `out`)
HD bool prop_rot3_xor_in(Word4BP &x, Word4BP &out, uint32_t r1, uint32_t r2, uint32_t r3, uint32_t &chg) {
    Word4BP a = rotr4(x, r1);
    Word4BP b = rotr4(x, r2);
    Word4BP c = rotr4(x, r3);
    Word4BP u = xor2_fwd(a, b);
    uint32_t dummy = 0;
    if (out.intersect(xor2_fwd(u, c), dummy)) return true;
    if (u.intersect(xor2_fwd(out, c), dummy)) return true;
    if (c.intersect(xor2_fwd(out, u), dummy)) return true;
    if (a.intersect(xor2_fwd(u, b), dummy)) return true;
    if (b.intersect(xor2_fwd(u, a), dummy)) return true;
    if (x.intersect(rotl4(a, r1), chg)) return true;
    if (x.intersect(rotl4(b, r2), chg)) return true;
    if (x.intersect(rotl4(c, r3), chg)) return true;
    return false;
}

HD bool prop_rot2_shr_xor_in(Word4BP &x, Word4BP &out, uint32_t r1, uint32_t r2, uint32_t s3, uint32_t &chg) {
    Word4BP a = rotr4(x, r1);
    Word4BP b = rotr4(x, r2);
    Word4BP c = shr4(x, s3);
    Word4BP u = xor2_fwd(a, b);
    uint32_t dummy = 0;
    if (out.intersect(xor2_fwd(u, c), dummy)) return true;
    if (u.intersect(xor2_fwd(out, c), dummy)) return true;
    if (c.intersect(xor2_fwd(out, u), dummy)) return true;
    if (a.intersect(xor2_fwd(u, b), dummy)) return true;
    if (b.intersect(xor2_fwd(u, a), dummy)) return true;
    if (x.intersect(rotl4(a, r1), chg)) return true;
    if (x.intersect(rotl4(b, r2), chg)) return true;
    if (x.intersect(shr4_back(c, s3), chg)) return true;
    return false;
}

// Propagate message expansion equation W[t] = s1(W[t-2]) + W[t-7] + s0(W[t-15]) + W[t-16]
HD bool prop_msg_step(Word4BP W[MAX_STEPS], int t, uint32_t &chg) {
    Word4BP s1 = Word4BP::any();
    Word4BP s0 = Word4BP::any();
    uint32_t d = 0;
    // Forward pass through s1, s0, and 2-level binary adder tree
    if (prop_rot2_shr_xor_in(W[t - 2], s1, 17, 19, 10, chg)) return true;
    if (prop_rot2_shr_xor_in(W[t - 15], s0, 7, 18, 3, chg)) return true;

    Word4BP u = Word4BP::any();
    Word4BP v = Word4BP::any();
    if (prop_add(s1, W[t - 7], u, d)) return true;
    if (prop_add(s0, W[t - 16], v, d)) return true;
    Word4BP wt_old = W[t];
    if (prop_add(u, v, W[t], d)) return true;
    chg |= (wt_old.m00 ^ W[t].m00) | (wt_old.m01 ^ W[t].m01) | (wt_old.m10 ^ W[t].m10) | (wt_old.m11 ^ W[t].m11);

    // Exact multi-operand modular-difference consistency: s1 + W[t-7] + s0 + W[t-16] - W[t] == 0
    {
        Word4BP w7_old = W[t - 7], w16_old = W[t - 16], wt2_old = W[t];
        Word4BP *terms[5] = {&s1, &W[t - 7], &s0, &W[t - 16], &W[t]};
        const int signs[5] = {+1, +1, +1, +1, -1};
        if (prop_linear_delta_sum(terms, signs, 5, d)) return true;
        chg |= (w7_old.m00 ^ W[t-7].m00) | (w7_old.m01 ^ W[t-7].m01) | (w7_old.m10 ^ W[t-7].m10) | (w7_old.m11 ^ W[t-7].m11);
        chg |= (w16_old.m00 ^ W[t-16].m00) | (w16_old.m01 ^ W[t-16].m01) | (w16_old.m10 ^ W[t-16].m10) | (w16_old.m11 ^ W[t-16].m11);
        chg |= (wt2_old.m00 ^ W[t].m00) | (wt2_old.m01 ^ W[t].m01) | (wt2_old.m10 ^ W[t].m10) | (wt2_old.m11 ^ W[t].m11);
    }

    // Backward pass from refined (u, v) back into (s1, W[t-7], s0, W[t-16]) and (W[t-2], W[t-15])
    {
        Word4BP w7_old = W[t - 7], w16_old = W[t - 16];
        if (prop_add(s1, W[t - 7], u, d)) return true;
        if (prop_add(s0, W[t - 16], v, d)) return true;
        chg |= (w7_old.m00 ^ W[t-7].m00) | (w7_old.m01 ^ W[t-7].m01) | (w7_old.m10 ^ W[t-7].m10) | (w7_old.m11 ^ W[t-7].m11);
        chg |= (w16_old.m00 ^ W[t-16].m00) | (w16_old.m01 ^ W[t-16].m01) | (w16_old.m10 ^ W[t-16].m10) | (w16_old.m11 ^ W[t-16].m11);
    }
    if (prop_rot2_shr_xor_in(W[t - 2], s1, 17, 19, 10, chg)) return true;
    if (prop_rot2_shr_xor_in(W[t - 15], s0, 7, 18, 3, chg)) return true;
    return false;
}

HD uint32_t word_diff(const Word4BP &a, const Word4BP &b) {
    uint32_t d = a.m00 ^ b.m00;
    d = lop3_xor_or(a.m01, b.m01, d);
    d = lop3_xor_or(a.m10, b.m10, d);
    d = lop3_xor_or(a.m11, b.m11, d);
    return d;
}

// Propagate SHA-256 compression step t (0 <= t < N):
//   T1[t] = E[t-4] + K[t] + W[t] + Sigma1(E[t-1]) + Ch(E[t-1], E[t-2], E[t-3])
//   E[t]  = A[t-4] + T1[t]
//   T2    = Sigma0(A[t-1]) + Maj(A[t-1], A[t-2], A[t-3])
//   A[t]  = T1[t] + T2
HD bool prop_comp_step(TrailState4BP &st, int t, uint32_t &chg) {
    Word4BP &a_m4 = st.A[t];     // A[t-4]
    Word4BP &a_m3 = st.A[t + 1]; // A[t-3]
    Word4BP &a_m2 = st.A[t + 2]; // A[t-2]
    Word4BP &a_m1 = st.A[t + 3]; // A[t-1]
    Word4BP &a_0  = st.A[t + 4]; // A[t]

    Word4BP &e_m4 = st.E[t];     // E[t-4]
    Word4BP &e_m3 = st.E[t + 1]; // E[t-3]
    Word4BP &e_m2 = st.E[t + 2]; // E[t-2]
    Word4BP &e_m1 = st.E[t + 3]; // E[t-1]
    Word4BP &e_0  = st.E[t + 4]; // E[t]

    Word4BP &w_t  = st.W[t];
    Word4BP &t1   = st.T1[t];

    // Snapshot persistent words so `chg` ONLY tracks genuine persistent-state shrinkage!
    Word4BP oa4 = a_m4, oa3 = a_m3, oa2 = a_m2, oa1 = a_m1, oa0 = a_0;
    Word4BP oe4 = e_m4, oe3 = e_m3, oe2 = e_m2, oe1 = e_m1, oe0 = e_0;
    Word4BP owt = w_t, ot1 = t1;

    uint32_t d = 0;

    // 1. E[t] = A[t-4] + T1[t] (tightens T1[t] immediately before T1 breakdown!)
    if (prop_add(a_m4, t1, e_0, d)) return true;

    // 2. T2 = Sigma0(A[t-1]) + Maj(A[t-1], A[t-2], A[t-3]), A[t] = T1[t] + T2
    Word4BP S0 = Word4BP::any();
    Word4BP Mj = Word4BP::any();
    Word4BP t2 = Word4BP::any();
    if (prop_rot3_xor_in(a_m1, S0, 2, 13, 22, d)) return true;
    if (prop_maj(a_m1, a_m2, a_m3, Mj, d)) return true;
    if (prop_add(S0, Mj, t2, d)) return true;
    if (prop_add(t1, t2, a_0, d)) return true;
    // Backward through T2 -> S0, Mj -> A[t-1..t-3]
    if (prop_add(S0, Mj, t2, d)) return true;
    if (prop_rot3_xor_in(a_m1, S0, 2, 13, 22, d)) return true;
    if (prop_maj(a_m1, a_m2, a_m3, Mj, d)) return true;

    // Re-tighten E[t] = A[t-4] + T1[t] after T1 refinement from A[t]
    if (prop_add(a_m4, t1, e_0, d)) return true;

    // 3. T1[t] = ((E[t-4] + K[t]) + W[t]) + (Sigma1(E[t-1]) + Ch(E[t-1], E[t-2], E[t-3]))
    Word4BP S1 = Word4BP::any();
    Word4BP Ch = Word4BP::any();
    Word4BP k_w = Word4BP::from_const(get_sha256_k(t));
    Word4BP hk = Word4BP::any();
    Word4BP hkw = Word4BP::any();
    Word4BP sc = Word4BP::any();

    if (prop_rot3_xor_in(e_m1, S1, 6, 11, 25, d)) return true;
    if (prop_ch(e_m1, e_m2, e_m3, Ch, d)) return true;
    if (prop_add(e_m4, k_w, hk, d)) return true;
    if (prop_add(hk, w_t, hkw, d)) return true;
    if (prop_add(S1, Ch, sc, d)) return true;
    if (prop_add(hkw, sc, t1, d)) return true;

    // Exact multi-operand modular-difference checks bypassing T1/T2 intermediate marginalization:
    //   (a) E[t] = A[t-4] + E[t-4] + W[t] + S1 + Ch (+ K[t], delta=0)
    //   (b) A[t] = E[t] - A[t-4] + S0 + Mj
    {
        Word4BP *et[6] = {&a_m4, &e_m4, &w_t, &S1, &Ch, &e_0};
        const int es[6] = {+1, +1, +1, +1, +1, -1};
        if (prop_linear_delta_sum(et, es, 6, d)) return true;

        Word4BP *at[5] = {&e_0, &a_m4, &S0, &Mj, &a_0};
        const int as[5] = {+1, -1, +1, +1, -1};
        if (prop_linear_delta_sum(at, as, 5, d)) return true;
    }

    // Backward through T1 tree
    if (prop_add(hkw, sc, t1, d)) return true;
    if (prop_add(S1, Ch, sc, d)) return true;
    if (prop_add(hk, w_t, hkw, d)) return true;
    if (prop_add(e_m4, k_w, hk, d)) return true;
    if (prop_rot3_xor_in(e_m1, S1, 6, 11, 25, d)) return true;
    if (prop_ch(e_m1, e_m2, e_m3, Ch, d)) return true;
    if (prop_rot3_xor_in(a_m1, S0, 2, 13, 22, d)) return true;
    if (prop_maj(a_m1, a_m2, a_m3, Mj, d)) return true;

    // Final cross-sync E[t] = A[t-4] + T1[t]
    if (prop_add(a_m4, t1, e_0, d)) return true;

    chg |= word_diff(oa4, a_m4) | word_diff(oa3, a_m3) | word_diff(oa2, a_m2) | word_diff(oa1, a_m1) | word_diff(oa0, a_0)
         | word_diff(oe4, e_m4) | word_diff(oe3, e_m3) | word_diff(oe2, e_m2) | word_diff(oe1, e_m1) | word_diff(oe0, e_0)
         | word_diff(owt, w_t)  | word_diff(ot1, t1);
    return false;
}

// Lockstep forward-backward propagation sweep over compression steps [comp_lo..comp_hi]
// and message schedule steps [16..n_steps-1]. Returns true on contradiction.
HD bool propagate_schedule_only(Word4BP W[MAX_STEPS], int n_steps, int max_sweeps, int *out_sweeps = nullptr) {
    for (int sw = 0; sw < max_sweeps; ++sw) {
        uint32_t chg = 0;
        for (int t = 16; t < n_steps; ++t) {
            if (prop_msg_step(W, t, chg)) {
                if (out_sweeps) *out_sweeps = sw + 1;
                return true;
            }
        }
        for (int t = n_steps - 1; t >= 16; --t) {
            if (prop_msg_step(W, t, chg)) {
                if (out_sweeps) *out_sweeps = sw + 1;
                return true;
            }
        }
        if (chg == 0u) {
            if (out_sweeps) *out_sweeps = sw + 1;
            return false;
        }
    }
    if (out_sweeps) *out_sweeps = max_sweeps;
    return false;
}

HD bool propagate_full(TrailState4BP &st, int n_steps, int comp_lo, int comp_hi, int max_sweeps, int *out_sweeps = nullptr) {
    for (int sw = 0; sw < max_sweeps; ++sw) {
        uint32_t chg = 0;
        // Forward schedule
        for (int t = 16; t < n_steps; ++t) {
            if (prop_msg_step(st.W, t, chg)) {
                if (out_sweeps) *out_sweeps = sw + 1;
                return true;
            }
        }
        // Forward compression
        for (int t = comp_lo; t <= comp_hi; ++t) {
            if (prop_comp_step(st, t, chg)) {
                if (out_sweeps) *out_sweeps = sw + 1;
                return true;
            }
        }
        // Backward compression
        for (int t = comp_hi; t >= comp_lo; --t) {
            if (prop_comp_step(st, t, chg)) {
                if (out_sweeps) *out_sweeps = sw + 1;
                return true;
            }
        }
        // Backward schedule
        for (int t = n_steps - 1; t >= 16; --t) {
            if (prop_msg_step(st.W, t, chg)) {
                if (out_sweeps) *out_sweeps = sw + 1;
                return true;
            }
        }
        if (chg == 0u) {
            if (out_sweeps) *out_sweeps = sw + 1;
            return false;
        }
    }
    if (out_sweeps) *out_sweeps = max_sweeps;
    return false;
}

} // namespace sha256_4bp
