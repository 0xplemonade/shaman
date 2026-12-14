// sha_nnue.hpp -- "SHA-Fish" Stockfish-style Incremental INT16/INT8 NNUE Core
// Header-only C++17 with 0-LSB exact parity across Scalar, AVX2, and AVX-512 (VNNI-ready).
//
// Authors: 0xplemonade + AI research assistants
// License: MIT (part of 0xplemonade/shaman)
//
// Architecture:
//   1. Sparse Feature Transformer (FT):
//        N_BASE_FEAT = 40 rounds * 3 regs (A,E,W) * 32 bits * 4 states = 15,360
//          f_base = ((t * 3 + reg) * 32 + bit) * 4 + state4
//          state4 in {0: '=' (0x9), 1: '0'/'1' (0x1/0x8), 2: 'u' (0x4), 3: 'n' (0x2)}
//          Open '?' (0xF) cells are INACTIVE and contribute zero ops.
//        N_CTX_FEAT  = 1,024 compact L1/L2-hot local-context & HalfKP-style pair features:
//          [15360..15455] ( 96): Zonal state density (reg, bit_bucket, state4)
//          [15456..15743] (288): Horizontal carry-adjacent bit pairs (bit, bit+1)
//          [15744..16031] (288): Cross-register column pairs (A,E), (E,W), (A,W)
//          [16032..16319] (288): Vertical step-adjacent pairs (t, t+1)
//          [16320..16367] ( 48): SHA-256 K[t] bit & edge-bit (LSB/MSB) interaction
//          [16368..16379] ( 12): Unsigned diff 'x' (0x6) zonal indicators
//          [16380..16383] (  4): Reserved (always zero)
//        Total N_FEAT = 16,384; Accumulator: alignas(64) int16_t acc[256] (512 B).
//   2. True O(1) Incremental Push / Pop / Assign / Unassign / Replace:
//        - Level-stack snapshot: push_level() copies 512 B (16 AVX2 / 8 AVX-512 regs);
//          pop_to_level(lvl) restores in O(1) (~1 ns) on arbitrary multi-level backjumps.
//        - Exact-inverse delta updates: on_assign(f) (+= FT_W[f]) and on_unassign(f)
//          (-= FT_W[f]) use well-defined modulo-2^16 arithmetic (0-LSB exact inverse,
//          zero drift across arbitrary assign/unassign/backjump sequences).
//        - Fused on_replace(old_f, new_f) does acc += FT_W[new_f] - FT_W[old_f] in 1 pass.
//   3. Ultra-fast INT8 Value + Policy-Gate Head (evaluate()):
//        - SCReLU: act[i] = (clamp(acc[i], 0, 1024)^2) >> 14 in [0, 64] (exact mulhi_epu16)
//        - L1 (256 -> 32): Branchless 4-way int16-merged transposed vpmaddubsw/dpbusd
//          (L1_W in [-63, 63] => 4 * (64*63*2) = 32,256 < 32,767 => ZERO saturation => 0-LSB exact!)
//        - L1 Act: CReLU: h1[j] = clamp(max(0, h1_raw[j]) >> 4, 0, 127)
//        - L2 (32 -> 3): 3 INT8xUINT8 dot products -> int32_t q_out[3] -> 3 floats:
//            0: score_survival   (predicted log10(conflicts + 1) / realizability value)
//            1: score_dead_prob  (doomed / fast-UNSAT subtree probability = sigmoid(raw1))
//            2: score_spine_bias (quiet UNSAT < 0 vs active SAT spine > 0 regime gate)

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace sha_nnue {

// ============================================================================
// Constants & Dimensions
// ============================================================================
static constexpr int MAX_ROUNDS   = 40;
static constexpr int N_REGS       = 3;   // 0 = A, 1 = E, 2 = W
static constexpr int N_BITS       = 32;
static constexpr int N_STATE4     = 4;   // 0:'=', 1:'0'/'1', 2:'u', 3:'n'

static constexpr int N_BASE_FEAT  = MAX_ROUNDS * N_REGS * N_BITS * N_STATE4; // 15,360
static constexpr int N_CTX_FEAT   = 1024;
static constexpr int N_FEAT       = N_BASE_FEAT + N_CTX_FEAT;                // 16,384

static constexpr int CTX_OFF_ZONE  = N_BASE_FEAT;         // +96  -> 15456
static constexpr int CTX_OFF_HPAIR = CTX_OFF_ZONE + 96;   // +288 -> 15744
static constexpr int CTX_OFF_CPAIR = CTX_OFF_HPAIR + 288; // +288 -> 16032
static constexpr int CTX_OFF_VPAIR = CTX_OFF_CPAIR + 288; // +288 -> 16320
static constexpr int CTX_OFF_KEDGE = CTX_OFF_VPAIR + 288; // +48  -> 16368
static constexpr int CTX_OFF_XDIFF = CTX_OFF_KEDGE + 48;  // +12  -> 16380

static constexpr int ACC_DIM      = 256;
static constexpr int L1_DIM       = 32;
static constexpr int OUT_DIM      = 3;

// Quantization constants (exact powers of 2 for bit-exact integer parity!)
static constexpr int16_t QA        = 1024;  // FT accumulator scale (1 LSB = 1/1024)
static constexpr int     ACT_SCALE = 64;    // SCReLU output scale [0, 64] (enables 4-way int16 merge!)
static constexpr int     SCRELU_R  = 14;    // (clamp(acc,0,1024)^2) >> 14 -> [0, 64] via mulhi_epu16
static constexpr int     QW1       = 32;    // L1 weight scale (int8 in [-63, 63] => 4*64*63*2=32256<32767!)
static constexpr int     L1_W_MAX  = 63;    // Strict int8 bound guaranteeing 0-LSB 4-way int16 merge
static constexpr int     L1_SHIFT  = 4;     // h1_raw (scale 64*32=2048) >> 4 -> scale 128
static constexpr int     H1_SCALE  = 128;   // L1 CReLU scale [0, 127]
static constexpr int     QW2       = 64;    // L2 weight scale (int8 in [-127, 127])
static constexpr float   OUT_INV_SCALE = 1.0f / static_cast<float>(H1_SCALE * QW2); // 1 / 8192.0f

// Cell 4-state encoding
static constexpr int8_t STATE_OPEN    = -1;
static constexpr int8_t STATE_EQ      = 0;  // '=' / '-' (4BP 0x9)
static constexpr int8_t STATE_FIXED01 = 1;  // '0' or '1' (4BP 0x1 or 0x8)
static constexpr int8_t STATE_U       = 2;  // 'u' (4BP 0x4, Shaman 0x2)
static constexpr int8_t STATE_N       = 3;  // 'n' (4BP 0x2, Shaman 0x4)

static constexpr uint32_t INVALID_FEAT = 0xFFFFFFFFu;

// Standard SHA-256 round constants K[0..63]
static constexpr uint32_t SHA256_K[64] = {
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

// O(1) LUT: standard 4BP mask (bit0='0', bit1='n', bit2='u', bit3='1') -> state4
static constexpr int8_t MASK4BP_TO_STATE4[16] = {
    -1, // 0x0 (empty/conflict)
     1, // 0x1 ('0' -> STATE_FIXED01)
     3, // 0x2 ('n' -> STATE_N)
    -1, // 0x3
     2, // 0x4 ('u' -> STATE_U)
    -1, // 0x5
    -1, // 0x6 ('x' -> handled via optional x-diff context bucket)
    -1, // 0x7
     1, // 0x8 ('1' -> STATE_FIXED01)
     0, // 0x9 ('=' -> STATE_EQ)
    -1, // 0xA
    -1, // 0xB
    -1, // 0xC
    -1, // 0xD
    -1, // 0xE
    -1, // 0xF ('?' -> STATE_OPEN)
};

// O(1) LUT: Shaman internal pairtab Mask (bit0='0', bit1='u', bit2='n', bit3='1') -> state4
static constexpr int8_t SHAMAN_MASK_TO_STATE4[16] = {
    -1, // 0x0
     1, // 0x1 ('0')
     2, // 0x2 ('u' in shaman::Mask!)
    -1, // 0x3
     3, // 0x4 ('n' in shaman::Mask!)
    -1, // 0x5
    -1, // 0x6 ('x')
    -1, // 0x7
     1, // 0x8 ('1')
     0, // 0x9 ('=')
    -1, // 0xA
    -1, // 0xB
    -1, // 0xC
    -1, // 0xD
    -1, // 0xE
    -1, // 0xF ('?')
};

// Active pair-type LUT: maps (s_a in 0..3, s_b in 0..3) -> [0..11] if (s_a >= 2 || s_b >= 2), else -1
static constexpr int8_t ACTIVE_PAIR12[4][4] = {
    {-1, -1,  0,  1}, // s_a = '='  : (=,u)->0, (=,n)->1
    {-1, -1,  2,  3}, // s_a = '0/1': (01,u)->2, (01,n)->3
    { 4,  6,  8,  9}, // s_a = 'u'  : (u,=)->4, (u,01)->6, (u,u)->8, (u,n)->9 (NAF)
    { 5,  7, 10, 11}, // s_a = 'n'  : (n,=)->5, (n,01)->7, (n,u)->10 (NAF), (n,n)->11
};

enum class Backend {
  Auto,
  Scalar,
  AVX2,
  AVX512
};

enum class ActMode {
  SCReLU,
  CReLU
};

// ============================================================================
// Feature Index Helpers (Bit-Exact Parity with Python Exporter)
// ============================================================================
static inline constexpr uint32_t base_feature_index(int t, int reg, int bit, int state4) noexcept {
  return static_cast<uint32_t>(((t * N_REGS + reg) * N_BITS + bit) * N_STATE4 + state4);
}

static inline constexpr uint32_t ctx_zone_feature(int reg, int bit, int state4) noexcept {
  const int bkt = bit >> 2; // 0..7
  return static_cast<uint32_t>(CTX_OFF_ZONE + (reg * 8 + bkt) * 4 + state4);
}

static inline constexpr uint32_t ctx_hpair_feature(int reg, int bit_lo, int s_lo, int s_hi) noexcept {
  if (s_lo < 0 || s_hi < 0) return INVALID_FEAT;
  const int8_t p12 = ACTIVE_PAIR12[s_lo][s_hi];
  if (p12 < 0) return INVALID_FEAT;
  const int bkt = bit_lo >> 2; // 0..7
  return static_cast<uint32_t>(CTX_OFF_HPAIR + (reg * 8 + bkt) * 12 + p12);
}

// reg_pair: 0 = (A, E), 1 = (E, W), 2 = (A, W)
static inline constexpr uint32_t ctx_cpair_feature(int reg_pair, int bit, int s0, int s1) noexcept {
  if (s0 < 0 || s1 < 0) return INVALID_FEAT;
  const int8_t p12 = ACTIVE_PAIR12[s0][s1];
  if (p12 < 0) return INVALID_FEAT;
  const int bkt = bit >> 2;
  return static_cast<uint32_t>(CTX_OFF_CPAIR + (reg_pair * 8 + bkt) * 12 + p12);
}

static inline constexpr uint32_t ctx_vpair_feature(int reg, int bit, int s_t, int s_t1) noexcept {
  if (s_t < 0 || s_t1 < 0) return INVALID_FEAT;
  const int8_t p12 = ACTIVE_PAIR12[s_t][s_t1];
  if (p12 < 0) return INVALID_FEAT;
  const int bkt = bit >> 2;
  return static_cast<uint32_t>(CTX_OFF_VPAIR + (reg * 8 + bkt) * 12 + p12);
}

static inline constexpr uint32_t ctx_kedge_feature(int t, int reg, int bit, int state4) noexcept {
  const int kbit = static_cast<int>((SHA256_K[t & 63] >> bit) & 1u);
  const int edge = (bit == 0 || bit == 31) ? 1 : 0;
  return static_cast<uint32_t>(CTX_OFF_KEDGE + ((reg * 4 + state4) * 2 + kbit) * 2 + edge);
}

static inline constexpr uint32_t ctx_xdiff_feature(int reg, int bit) noexcept {
  return static_cast<uint32_t>(CTX_OFF_XDIFF + reg * 4 + (bit >> 3));
}

// ============================================================================
// Evaluation Output & Quantized Weights Container
// ============================================================================
struct EvalResult {
  int32_t q_out[OUT_DIM] = {0, 0, 0}; // Exact quantized integer head outputs (for 0-LSB checks)
  float score_survival   = 0.0f;      // Predicted log10(conflicts + 1) / realizability value
  float score_dead_prob  = 0.5f;      // Predicted P(doomed / fast-UNSAT subtree) in (0, 1)
  float score_spine_bias = 0.0f;      // Quiet UNSAT (< 0) vs active SAT spine (> 0) logit
};

struct alignas(64) Weights {
  // Feature Transformer: 16,384 x 256 int16_t = 8.0 MiB (hot subset L1/L2 resident)
  alignas(64) int16_t ft_w[N_FEAT][ACC_DIM];
  alignas(64) int16_t ft_b[ACC_DIM];

  // L1 (256 -> 32): row-major reference + Stockfish 4-byte transposed SIMD layout
  alignas(64) int8_t  l1_w[L1_DIM][ACC_DIM];
  alignas(64) int8_t  l1_wt[ACC_DIM / 4][L1_DIM][4];
  alignas(64) int32_t l1_b[L1_DIM];

  // L2 (32 -> 3): row-major (32 bytes = 1 AVX2 register per output!)
  alignas(64) int8_t  l2_w[OUT_DIM][L1_DIM];
  alignas(64) int32_t l2_b[OUT_DIM];

  // Output calibration (affine maps on q_out[k] * OUT_INV_SCALE)
  float out_scale[OUT_DIM] = {OUT_INV_SCALE, OUT_INV_SCALE, OUT_INV_SCALE};
  float out_bias[OUT_DIM]  = {0.0f, 0.0f, 0.0f};

  void clear() noexcept {
    std::memset(ft_w, 0, sizeof(ft_w));
    std::memset(ft_b, 0, sizeof(ft_b));
    std::memset(l1_w, 0, sizeof(l1_w));
    std::memset(l1_wt, 0, sizeof(l1_wt));
    std::memset(l1_b, 0, sizeof(l1_b));
    std::memset(l2_w, 0, sizeof(l2_w));
    std::memset(l2_b, 0, sizeof(l2_b));
    for (int k = 0; k < OUT_DIM; ++k) {
      out_scale[k] = OUT_INV_SCALE;
      out_bias[k]  = 0.0f;
    }
  }

  // Must be called after populating l1_w to build the SIMD-transposed l1_wt[64][32][4].
  void prepare_transposed_l1() noexcept {
    for (int k = 0; k < ACC_DIM / 4; ++k) {
      for (int j = 0; j < L1_DIM; ++j) {
        l1_wt[k][j][0] = l1_w[j][4 * k + 0];
        l1_wt[k][j][1] = l1_w[j][4 * k + 1];
        l1_wt[k][j][2] = l1_w[j][4 * k + 2];
        l1_wt[k][j][3] = l1_w[j][4 * k + 3];
      }
    }
  }
};

// ============================================================================
// Low-Level Bit-Exact Kernels (Scalar / AVX2 / AVX-512)
// ============================================================================
namespace detail {

static inline float fast_sigmoid(float x) noexcept {
  if (x >= 0.0f) {
    const float z = std::exp(-x);
    return 1.0f / (1.0f + z);
  } else {
    const float z = std::exp(x);
    return z / (1.0f + z);
  }
}

// --- SCALAR KERNELS (100% UB-free, bit-exact reference) ---------------------
static inline void copy_i16_scalar(int16_t * __restrict__ dst,
                                   const int16_t * __restrict__ src) noexcept {
  std::memcpy(dst, src, static_cast<size_t>(ACC_DIM) * sizeof(int16_t));
}

static inline void add_i16_scalar(int16_t * __restrict__ dst,
                                  const int16_t * __restrict__ w) noexcept {
  for (int i = 0; i < ACC_DIM; ++i) {
    dst[i] = static_cast<int16_t>(
        static_cast<uint16_t>(dst[i]) + static_cast<uint16_t>(w[i]));
  }
}

static inline void sub_i16_scalar(int16_t * __restrict__ dst,
                                  const int16_t * __restrict__ w) noexcept {
  for (int i = 0; i < ACC_DIM; ++i) {
    dst[i] = static_cast<int16_t>(
        static_cast<uint16_t>(dst[i]) - static_cast<uint16_t>(w[i]));
  }
}

static inline void replace_i16_scalar(int16_t * __restrict__ dst,
                                      const int16_t * __restrict__ old_w,
                                      const int16_t * __restrict__ new_w) noexcept {
  for (int i = 0; i < ACC_DIM; ++i) {
    const uint16_t delta = static_cast<uint16_t>(new_w[i]) - static_cast<uint16_t>(old_w[i]);
    dst[i] = static_cast<int16_t>(static_cast<uint16_t>(dst[i]) + delta);
  }
}

template <ActMode Act>
static inline void eval_head_scalar(const int16_t * __restrict__ acc,
                                    const Weights &w,
                                    int32_t out_q[OUT_DIM]) noexcept {
  alignas(64) uint8_t act[ACC_DIM];
  if constexpr (Act == ActMode::SCReLU) {
    for (int i = 0; i < ACC_DIM; ++i) {
      int32_t v = acc[i];
      if (v < 0) v = 0;
      else if (v > QA) v = QA;
      act[i] = static_cast<uint8_t>((v * v) >> SCRELU_R);
    }
  } else {
    for (int i = 0; i < ACC_DIM; ++i) {
      int32_t v = acc[i];
      if (v < 0) v = 0;
      else if (v > QA) v = QA;
      act[i] = static_cast<uint8_t>(v >> 4); // [0, 64]
    }
  }

  alignas(64) uint8_t h1[L1_DIM];
  for (int j = 0; j < L1_DIM; ++j) {
    int32_t sum = w.l1_b[j];
    const int8_t *row = w.l1_w[j];
    for (int i = 0; i < ACC_DIM; ++i) {
      sum += static_cast<int32_t>(act[i]) * static_cast<int32_t>(row[i]);
    }
    int32_t y = (sum > 0) ? (sum >> L1_SHIFT) : 0;
    if (y > 127) y = 127;
    h1[j] = static_cast<uint8_t>(y);
  }

  for (int k = 0; k < OUT_DIM; ++k) {
    int32_t sum = w.l2_b[k];
    const int8_t *row = w.l2_w[k];
    for (int j = 0; j < L1_DIM; ++j) {
      sum += static_cast<int32_t>(h1[j]) * static_cast<int32_t>(row[j]);
    }
    out_q[k] = sum;
  }
}

// --- AVX2 KERNELS (16 x 256-bit YMM registers for 256 x int16_t) ------------
#if defined(__AVX2__)
static inline void copy_i16_avx2(int16_t * __restrict__ dst,
                                 const int16_t * __restrict__ src) noexcept {
  const auto *s = reinterpret_cast<const __m256i *>(src);
  auto *d = reinterpret_cast<__m256i *>(dst);
  for (int i = 0; i < ACC_DIM / 16; i += 4) {
    const __m256i v0 = _mm256_load_si256(s + i + 0);
    const __m256i v1 = _mm256_load_si256(s + i + 1);
    const __m256i v2 = _mm256_load_si256(s + i + 2);
    const __m256i v3 = _mm256_load_si256(s + i + 3);
    _mm256_store_si256(d + i + 0, v0);
    _mm256_store_si256(d + i + 1, v1);
    _mm256_store_si256(d + i + 2, v2);
    _mm256_store_si256(d + i + 3, v3);
  }
}

static inline void add_i16_avx2(int16_t * __restrict__ dst,
                                const int16_t * __restrict__ w) noexcept {
  auto *d = reinterpret_cast<__m256i *>(dst);
  const auto *s = reinterpret_cast<const __m256i *>(w);
  for (int i = 0; i < ACC_DIM / 16; i += 4) {
    const __m256i a0 = _mm256_add_epi16(_mm256_load_si256(d + i + 0), _mm256_load_si256(s + i + 0));
    const __m256i a1 = _mm256_add_epi16(_mm256_load_si256(d + i + 1), _mm256_load_si256(s + i + 1));
    const __m256i a2 = _mm256_add_epi16(_mm256_load_si256(d + i + 2), _mm256_load_si256(s + i + 2));
    const __m256i a3 = _mm256_add_epi16(_mm256_load_si256(d + i + 3), _mm256_load_si256(s + i + 3));
    _mm256_store_si256(d + i + 0, a0);
    _mm256_store_si256(d + i + 1, a1);
    _mm256_store_si256(d + i + 2, a2);
    _mm256_store_si256(d + i + 3, a3);
  }
}

static inline void sub_i16_avx2(int16_t * __restrict__ dst,
                                const int16_t * __restrict__ w) noexcept {
  auto *d = reinterpret_cast<__m256i *>(dst);
  const auto *s = reinterpret_cast<const __m256i *>(w);
  for (int i = 0; i < ACC_DIM / 16; i += 4) {
    const __m256i a0 = _mm256_sub_epi16(_mm256_load_si256(d + i + 0), _mm256_load_si256(s + i + 0));
    const __m256i a1 = _mm256_sub_epi16(_mm256_load_si256(d + i + 1), _mm256_load_si256(s + i + 1));
    const __m256i a2 = _mm256_sub_epi16(_mm256_load_si256(d + i + 2), _mm256_load_si256(s + i + 2));
    const __m256i a3 = _mm256_sub_epi16(_mm256_load_si256(d + i + 3), _mm256_load_si256(s + i + 3));
    _mm256_store_si256(d + i + 0, a0);
    _mm256_store_si256(d + i + 1, a1);
    _mm256_store_si256(d + i + 2, a2);
    _mm256_store_si256(d + i + 3, a3);
  }
}

static inline void replace_i16_avx2(int16_t * __restrict__ dst,
                                    const int16_t * __restrict__ old_w,
                                    const int16_t * __restrict__ new_w) noexcept {
  auto *d = reinterpret_cast<__m256i *>(dst);
  const auto *o = reinterpret_cast<const __m256i *>(old_w);
  const auto *n = reinterpret_cast<const __m256i *>(new_w);
  for (int i = 0; i < ACC_DIM / 16; i += 4) {
    const __m256i d0 = _mm256_sub_epi16(_mm256_load_si256(n + i + 0), _mm256_load_si256(o + i + 0));
    const __m256i d1 = _mm256_sub_epi16(_mm256_load_si256(n + i + 1), _mm256_load_si256(o + i + 1));
    const __m256i d2 = _mm256_sub_epi16(_mm256_load_si256(n + i + 2), _mm256_load_si256(o + i + 2));
    const __m256i d3 = _mm256_sub_epi16(_mm256_load_si256(n + i + 3), _mm256_load_si256(o + i + 3));
    _mm256_store_si256(d + i + 0, _mm256_add_epi16(_mm256_load_si256(d + i + 0), d0));
    _mm256_store_si256(d + i + 1, _mm256_add_epi16(_mm256_load_si256(d + i + 1), d1));
    _mm256_store_si256(d + i + 2, _mm256_add_epi16(_mm256_load_si256(d + i + 2), d2));
    _mm256_store_si256(d + i + 3, _mm256_add_epi16(_mm256_load_si256(d + i + 3), d3));
  }
}

static inline int32_t hsum_epi32_avx2(__m256i v) noexcept {
  const __m128i lo = _mm256_castsi256_si128(v);
  const __m128i hi = _mm256_extracti128_si256(v, 1);
  __m128i s = _mm_add_epi32(lo, hi);
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
  return _mm_cvtsi128_si32(s);
}

template <ActMode Act>
static inline void eval_head_avx2(const int16_t * __restrict__ acc,
                                  const Weights &w,
                                  int32_t out_q[OUT_DIM]) noexcept {
  alignas(64) uint32_t act32[ACC_DIM / 4];
  const __m256i zero = _mm256_setzero_si256();
  const auto *a_vec = reinterpret_cast<const __m256i *>(acc);
  auto *out_vec = reinterpret_cast<__m256i *>(act32);

  // Step 1: SCReLU ((clamp(acc, 0, 1024)^2) >> 14) or CReLU (clamp(acc, 0, 1024) >> 4) -> uint8[256] in [0, 64]
  const __m256i c_qa = _mm256_set1_epi16(QA);
  if constexpr (Act == ActMode::SCReLU) {
    for (int i = 0; i < ACC_DIM / 32; ++i) {
      __m256i v0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(a_vec + 2 * i + 0), zero), c_qa);
      __m256i v1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(a_vec + 2 * i + 1), zero), c_qa);
      // Exact (v * v) >> 14 via ((v << 1) * (v << 1)) >> 16 using mulhi_epu16 (0-LSB exact for v in [0, 1024]!)
      v0 = _mm256_slli_epi16(v0, 1);
      v1 = _mm256_slli_epi16(v1, 1);
      v0 = _mm256_mulhi_epu16(v0, v0);
      v1 = _mm256_mulhi_epu16(v1, v1);
      const __m256i packed = _mm256_packus_epi16(v0, v1);
      _mm256_store_si256(out_vec + i, _mm256_permute4x64_epi64(packed, 0xD8));
    }
  } else {
    for (int i = 0; i < ACC_DIM / 32; ++i) {
      __m256i v0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(a_vec + 2 * i + 0), zero), c_qa);
      __m256i v1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(a_vec + 2 * i + 1), zero), c_qa);
      v0 = _mm256_srli_epi16(v0, 4);
      v1 = _mm256_srli_epi16(v1, 4);
      const __m256i packed = _mm256_packus_epi16(v0, v1);
      _mm256_store_si256(out_vec + i, _mm256_permute4x64_epi64(packed, 0xD8));
    }
  }

  // Step 2: L1 (256 -> 32) Branchless 4-way int16-merged transposed maddubs!
  // Because act in [0, 64] and L1_W in [-63, 63], each maddubs pair is in [-8064, +8064],
  // so summing 4 chunks in int16 stays in [-32256, +32256] (ZERO overflow, 4x fewer vpmaddwd!).
  const auto *b_vec = reinterpret_cast<const __m256i *>(w.l1_b);
  __m256i sum0 = _mm256_load_si256(b_vec + 0);
  __m256i sum1 = _mm256_load_si256(b_vec + 1);
  __m256i sum2 = _mm256_load_si256(b_vec + 2);
  __m256i sum3 = _mm256_load_si256(b_vec + 3);
  const __m256i ones16 = _mm256_set1_epi16(1);

  for (int k = 0; k < ACC_DIM / 4; k += 4) {
    const __m256i a0 = _mm256_set1_epi32(static_cast<int>(act32[k + 0]));
    const __m256i a1 = _mm256_set1_epi32(static_cast<int>(act32[k + 1]));
    const __m256i a2 = _mm256_set1_epi32(static_cast<int>(act32[k + 2]));
    const __m256i a3 = _mm256_set1_epi32(static_cast<int>(act32[k + 3]));

    const auto *wt0 = reinterpret_cast<const __m256i *>(w.l1_wt[k + 0]);
    const auto *wt1 = reinterpret_cast<const __m256i *>(w.l1_wt[k + 1]);
    const auto *wt2 = reinterpret_cast<const __m256i *>(w.l1_wt[k + 2]);
    const auto *wt3 = reinterpret_cast<const __m256i *>(w.l1_wt[k + 3]);

    // Group 0 (outputs 0..7)
    {
      const __m256i q01 = _mm256_add_epi16(_mm256_maddubs_epi16(a0, _mm256_load_si256(wt0 + 0)),
                                           _mm256_maddubs_epi16(a1, _mm256_load_si256(wt1 + 0)));
      const __m256i q23 = _mm256_add_epi16(_mm256_maddubs_epi16(a2, _mm256_load_si256(wt2 + 0)),
                                           _mm256_maddubs_epi16(a3, _mm256_load_si256(wt3 + 0)));
      sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(_mm256_add_epi16(q01, q23), ones16));
    }
    // Group 1 (outputs 8..15)
    {
      const __m256i q01 = _mm256_add_epi16(_mm256_maddubs_epi16(a0, _mm256_load_si256(wt0 + 1)),
                                           _mm256_maddubs_epi16(a1, _mm256_load_si256(wt1 + 1)));
      const __m256i q23 = _mm256_add_epi16(_mm256_maddubs_epi16(a2, _mm256_load_si256(wt2 + 1)),
                                           _mm256_maddubs_epi16(a3, _mm256_load_si256(wt3 + 1)));
      sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(_mm256_add_epi16(q01, q23), ones16));
    }
    // Group 2 (outputs 16..23)
    {
      const __m256i q01 = _mm256_add_epi16(_mm256_maddubs_epi16(a0, _mm256_load_si256(wt0 + 2)),
                                           _mm256_maddubs_epi16(a1, _mm256_load_si256(wt1 + 2)));
      const __m256i q23 = _mm256_add_epi16(_mm256_maddubs_epi16(a2, _mm256_load_si256(wt2 + 2)),
                                           _mm256_maddubs_epi16(a3, _mm256_load_si256(wt3 + 2)));
      sum2 = _mm256_add_epi32(sum2, _mm256_madd_epi16(_mm256_add_epi16(q01, q23), ones16));
    }
    // Group 3 (outputs 24..31)
    {
      const __m256i q01 = _mm256_add_epi16(_mm256_maddubs_epi16(a0, _mm256_load_si256(wt0 + 3)),
                                           _mm256_maddubs_epi16(a1, _mm256_load_si256(wt1 + 3)));
      const __m256i q23 = _mm256_add_epi16(_mm256_maddubs_epi16(a2, _mm256_load_si256(wt2 + 3)),
                                           _mm256_maddubs_epi16(a3, _mm256_load_si256(wt3 + 3)));
      sum3 = _mm256_add_epi32(sum3, _mm256_madd_epi16(_mm256_add_epi16(q01, q23), ones16));
    }
  }

  // Step 3: L1 CReLU: clamp(max(0, sum) >> L1_SHIFT, 0, 127) -> single 256-bit uint8[32] vector!
  const __m256i c_127_32 = _mm256_set1_epi32(127);
  sum0 = _mm256_min_epi32(_mm256_srli_epi32(_mm256_max_epi32(sum0, zero), L1_SHIFT), c_127_32);
  sum1 = _mm256_min_epi32(_mm256_srli_epi32(_mm256_max_epi32(sum1, zero), L1_SHIFT), c_127_32);
  sum2 = _mm256_min_epi32(_mm256_srli_epi32(_mm256_max_epi32(sum2, zero), L1_SHIFT), c_127_32);
  sum3 = _mm256_min_epi32(_mm256_srli_epi32(_mm256_max_epi32(sum3, zero), L1_SHIFT), c_127_32);

  // Pack 32 x int32 (in [0, 127]) -> 32 x uint8 in exact canonical order [0..31]
  const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(sum0, sum1), 0xD8);
  const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(sum2, sum3), 0xD8);
  const __m256i h1_u8 = _mm256_permute4x64_epi64(_mm256_packus_epi16(p01, p23), 0xD8);

  // Step 4: L2 (32 -> 3): 3 single-register dot products!
  for (int k = 0; k < OUT_DIM; ++k) {
    const __m256i w2 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w.l2_w[k]));
    const __m256i prod16 = _mm256_maddubs_epi16(h1_u8, w2);
    const __m256i prod32 = _mm256_madd_epi16(prod16, ones16);
    out_q[k] = w.l2_b[k] + hsum_epi32_avx2(prod32);
  }
}
#endif // __AVX2__

// --- AVX-512 KERNELS (8 x 512-bit ZMM registers, VNNI-ready) ----------------
#if defined(__AVX512F__) && defined(__AVX512BW__)
static inline void copy_i16_avx512(int16_t * __restrict__ dst,
                                   const int16_t * __restrict__ src) noexcept {
  const auto *s = reinterpret_cast<const __m512i *>(src);
  auto *d = reinterpret_cast<__m512i *>(dst);
  for (int i = 0; i < ACC_DIM / 32; i += 4) {
    const __m512i v0 = _mm512_load_si512(s + i + 0);
    const __m512i v1 = _mm512_load_si512(s + i + 1);
    const __m512i v2 = _mm512_load_si512(s + i + 2);
    const __m512i v3 = _mm512_load_si512(s + i + 3);
    _mm512_store_si512(d + i + 0, v0);
    _mm512_store_si512(d + i + 1, v1);
    _mm512_store_si512(d + i + 2, v2);
    _mm512_store_si512(d + i + 3, v3);
  }
}

static inline void add_i16_avx512(int16_t * __restrict__ dst,
                                  const int16_t * __restrict__ w) noexcept {
  auto *d = reinterpret_cast<__m512i *>(dst);
  const auto *s = reinterpret_cast<const __m512i *>(w);
  for (int i = 0; i < ACC_DIM / 32; i += 4) {
    const __m512i a0 = _mm512_add_epi16(_mm512_load_si512(d + i + 0), _mm512_load_si512(s + i + 0));
    const __m512i a1 = _mm512_add_epi16(_mm512_load_si512(d + i + 1), _mm512_load_si512(s + i + 1));
    const __m512i a2 = _mm512_add_epi16(_mm512_load_si512(d + i + 2), _mm512_load_si512(s + i + 2));
    const __m512i a3 = _mm512_add_epi16(_mm512_load_si512(d + i + 3), _mm512_load_si512(s + i + 3));
    _mm512_store_si512(d + i + 0, a0);
    _mm512_store_si512(d + i + 1, a1);
    _mm512_store_si512(d + i + 2, a2);
    _mm512_store_si512(d + i + 3, a3);
  }
}

static inline void sub_i16_avx512(int16_t * __restrict__ dst,
                                  const int16_t * __restrict__ w) noexcept {
  auto *d = reinterpret_cast<__m512i *>(dst);
  const auto *s = reinterpret_cast<const __m512i *>(w);
  for (int i = 0; i < ACC_DIM / 32; i += 4) {
    const __m512i a0 = _mm512_sub_epi16(_mm512_load_si512(d + i + 0), _mm512_load_si512(s + i + 0));
    const __m512i a1 = _mm512_sub_epi16(_mm512_load_si512(d + i + 1), _mm512_load_si512(s + i + 1));
    const __m512i a2 = _mm512_sub_epi16(_mm512_load_si512(d + i + 2), _mm512_load_si512(s + i + 2));
    const __m512i a3 = _mm512_sub_epi16(_mm512_load_si512(d + i + 3), _mm512_load_si512(s + i + 3));
    _mm512_store_si512(d + i + 0, a0);
    _mm512_store_si512(d + i + 1, a1);
    _mm512_store_si512(d + i + 2, a2);
    _mm512_store_si512(d + i + 3, a3);
  }
}

static inline void replace_i16_avx512(int16_t * __restrict__ dst,
                                      const int16_t * __restrict__ old_w,
                                      const int16_t * __restrict__ new_w) noexcept {
  auto *d = reinterpret_cast<__m512i *>(dst);
  const auto *o = reinterpret_cast<const __m512i *>(old_w);
  const auto *n = reinterpret_cast<const __m512i *>(new_w);
  for (int i = 0; i < ACC_DIM / 32; i += 4) {
    const __m512i d0 = _mm512_sub_epi16(_mm512_load_si512(n + i + 0), _mm512_load_si512(o + i + 0));
    const __m512i d1 = _mm512_sub_epi16(_mm512_load_si512(n + i + 1), _mm512_load_si512(o + i + 1));
    const __m512i d2 = _mm512_sub_epi16(_mm512_load_si512(n + i + 2), _mm512_load_si512(o + i + 2));
    const __m512i d3 = _mm512_sub_epi16(_mm512_load_si512(n + i + 3), _mm512_load_si512(o + i + 3));
    _mm512_store_si512(d + i + 0, _mm512_add_epi16(_mm512_load_si512(d + i + 0), d0));
    _mm512_store_si512(d + i + 1, _mm512_add_epi16(_mm512_load_si512(d + i + 1), d1));
    _mm512_store_si512(d + i + 2, _mm512_add_epi16(_mm512_load_si512(d + i + 2), d2));
    _mm512_store_si512(d + i + 3, _mm512_add_epi16(_mm512_load_si512(d + i + 3), d3));
  }
}

template <ActMode Act>
static inline void eval_head_avx512(const int16_t * __restrict__ acc,
                                    const Weights &w,
                                    int32_t out_q[OUT_DIM]) noexcept {
  alignas(64) uint32_t act32[ACC_DIM / 4];
  const __m512i zero = _mm512_setzero_si512();
  const __m512i perm_idx = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);
  const auto *a_vec = reinterpret_cast<const __m512i *>(acc);
  auto *out_vec = reinterpret_cast<__m512i *>(act32);

  const __m512i c_qa = _mm512_set1_epi16(QA);
  if constexpr (Act == ActMode::SCReLU) {
    for (int i = 0; i < ACC_DIM / 64; ++i) {
      __m512i v0 = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(a_vec + 2 * i + 0), zero), c_qa);
      __m512i v1 = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(a_vec + 2 * i + 1), zero), c_qa);
      v0 = _mm512_slli_epi16(v0, 1);
      v1 = _mm512_slli_epi16(v1, 1);
      v0 = _mm512_mulhi_epu16(v0, v0);
      v1 = _mm512_mulhi_epu16(v1, v1);
      const __m512i packed = _mm512_packus_epi16(v0, v1);
      _mm512_store_si512(out_vec + i, _mm512_permutexvar_epi64(perm_idx, packed));
    }
  } else {
    for (int i = 0; i < ACC_DIM / 64; ++i) {
      __m512i v0 = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(a_vec + 2 * i + 0), zero), c_qa);
      __m512i v1 = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(a_vec + 2 * i + 1), zero), c_qa);
      v0 = _mm512_srli_epi16(v0, 4);
      v1 = _mm512_srli_epi16(v1, 4);
      const __m512i packed = _mm512_packus_epi16(v0, v1);
      _mm512_store_si512(out_vec + i, _mm512_permutexvar_epi64(perm_idx, packed));
    }
  }

  // L1 (256 -> 32): ALL 32 int32 accumulators live in just 2 ZMM registers!
  const auto *b_vec = reinterpret_cast<const __m512i *>(w.l1_b);
  __m512i sum0 = _mm512_load_si512(b_vec + 0);
  __m512i sum1 = _mm512_load_si512(b_vec + 1);
#if defined(__AVX512VNNI__)
  for (int k = 0; k < ACC_DIM / 4; ++k) {
    const __m512i av = _mm512_set1_epi32(static_cast<int>(act32[k]));
    const auto *wt = reinterpret_cast<const __m512i *>(w.l1_wt[k]);
    sum0 = _mm512_dpbusd_epi32(sum0, av, _mm512_load_si512(wt + 0));
    sum1 = _mm512_dpbusd_epi32(sum1, av, _mm512_load_si512(wt + 1));
  }
#else
  const __m512i ones16 = _mm512_set1_epi16(1);
  for (int k = 0; k < ACC_DIM / 4; k += 4) {
    const __m512i a0 = _mm512_set1_epi32(static_cast<int>(act32[k + 0]));
    const __m512i a1 = _mm512_set1_epi32(static_cast<int>(act32[k + 1]));
    const __m512i a2 = _mm512_set1_epi32(static_cast<int>(act32[k + 2]));
    const __m512i a3 = _mm512_set1_epi32(static_cast<int>(act32[k + 3]));
    const auto *wt0 = reinterpret_cast<const __m512i *>(w.l1_wt[k + 0]);
    const auto *wt1 = reinterpret_cast<const __m512i *>(w.l1_wt[k + 1]);
    const auto *wt2 = reinterpret_cast<const __m512i *>(w.l1_wt[k + 2]);
    const auto *wt3 = reinterpret_cast<const __m512i *>(w.l1_wt[k + 3]);
    {
      const __m512i q01 = _mm512_add_epi16(_mm512_maddubs_epi16(a0, _mm512_load_si512(wt0 + 0)),
                                           _mm512_maddubs_epi16(a1, _mm512_load_si512(wt1 + 0)));
      const __m512i q23 = _mm512_add_epi16(_mm512_maddubs_epi16(a2, _mm512_load_si512(wt2 + 0)),
                                           _mm512_maddubs_epi16(a3, _mm512_load_si512(wt3 + 0)));
      sum0 = _mm512_add_epi32(sum0, _mm512_madd_epi16(_mm512_add_epi16(q01, q23), ones16));
    }
    {
      const __m512i q01 = _mm512_add_epi16(_mm512_maddubs_epi16(a0, _mm512_load_si512(wt0 + 1)),
                                           _mm512_maddubs_epi16(a1, _mm512_load_si512(wt1 + 1)));
      const __m512i q23 = _mm512_add_epi16(_mm512_maddubs_epi16(a2, _mm512_load_si512(wt2 + 1)),
                                           _mm512_maddubs_epi16(a3, _mm512_load_si512(wt3 + 1)));
      sum1 = _mm512_add_epi32(sum1, _mm512_madd_epi16(_mm512_add_epi16(q01, q23), ones16));
    }
  }
#endif

  // L1 CReLU -> uint8[32] in canonical linear order using exact AVX-512 cvtusepi32
  const __m512i c_127_32 = _mm512_set1_epi32(127);
  sum0 = _mm512_min_epi32(_mm512_srli_epi32(_mm512_max_epi32(sum0, zero), L1_SHIFT), c_127_32);
  sum1 = _mm512_min_epi32(_mm512_srli_epi32(_mm512_max_epi32(sum1, zero), L1_SHIFT), c_127_32);

  const __m128i lo16 = _mm512_cvtepi32_epi8(sum0);
  const __m128i hi16 = _mm512_cvtepi32_epi8(sum1);
  const __m256i h1_u8 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo16), hi16, 1);

#if !(defined(__AVX512VL__) && defined(__AVX512VNNI__))
  const __m256i ones16_256 = _mm256_set1_epi16(1);
#endif
  for (int k = 0; k < OUT_DIM; ++k) {
    const __m256i w2 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w.l2_w[k]));
#if defined(__AVX512VL__) && defined(__AVX512VNNI__)
    const __m256i prod32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), h1_u8, w2);
#else
    const __m256i prod16 = _mm256_maddubs_epi16(h1_u8, w2);
    const __m256i prod32 = _mm256_madd_epi16(prod16, ones16_256);
#endif
    out_q[k] = w.l2_b[k] + hsum_epi32_avx2(prod32);
  }
}
#endif // __AVX512F__ && __AVX512BW__

// Compile-time backend dispatch (resolves Backend::Auto cleanly)
template <Backend B>
struct Dispatch {
  static constexpr Backend resolved() noexcept {
    if constexpr (B != Backend::Auto) {
      return B;
    } else {
#if defined(__AVX512F__) && defined(__AVX512BW__)
      return Backend::AVX512;
#elif defined(__AVX2__)
      return Backend::AVX2;
#else
      return Backend::Scalar;
#endif
    }
  }

  static inline void copy_i16(int16_t *dst, const int16_t *src) noexcept {
    constexpr Backend R = resolved();
    if constexpr (R == Backend::AVX512) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
      copy_i16_avx512(dst, src);
#else
      copy_i16_scalar(dst, src);
#endif
    } else if constexpr (R == Backend::AVX2) {
#if defined(__AVX2__)
      copy_i16_avx2(dst, src);
#else
      copy_i16_scalar(dst, src);
#endif
    } else {
      copy_i16_scalar(dst, src);
    }
  }

  static inline void add_i16(int16_t *dst, const int16_t *w) noexcept {
    constexpr Backend R = resolved();
    if constexpr (R == Backend::AVX512) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
      add_i16_avx512(dst, w);
#else
      add_i16_scalar(dst, w);
#endif
    } else if constexpr (R == Backend::AVX2) {
#if defined(__AVX2__)
      add_i16_avx2(dst, w);
#else
      add_i16_scalar(dst, w);
#endif
    } else {
      add_i16_scalar(dst, w);
    }
  }

  static inline void sub_i16(int16_t *dst, const int16_t *w) noexcept {
    constexpr Backend R = resolved();
    if constexpr (R == Backend::AVX512) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
      sub_i16_avx512(dst, w);
#else
      sub_i16_scalar(dst, w);
#endif
    } else if constexpr (R == Backend::AVX2) {
#if defined(__AVX2__)
      sub_i16_avx2(dst, w);
#else
      sub_i16_scalar(dst, w);
#endif
    } else {
      sub_i16_scalar(dst, w);
    }
  }

  static inline void replace_i16(int16_t *dst, const int16_t *old_w, const int16_t *new_w) noexcept {
    constexpr Backend R = resolved();
    if constexpr (R == Backend::AVX512) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
      replace_i16_avx512(dst, old_w, new_w);
#else
      replace_i16_scalar(dst, old_w, new_w);
#endif
    } else if constexpr (R == Backend::AVX2) {
#if defined(__AVX2__)
      replace_i16_avx2(dst, old_w, new_w);
#else
      replace_i16_scalar(dst, old_w, new_w);
#endif
    } else {
      replace_i16_scalar(dst, old_w, new_w);
    }
  }

  template <ActMode Act>
  static inline void eval_head(const int16_t *acc, const Weights &w, int32_t out_q[OUT_DIM]) noexcept {
    constexpr Backend R = resolved();
    if constexpr (R == Backend::AVX512) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
      eval_head_avx512<Act>(acc, w, out_q);
#else
      eval_head_scalar<Act>(acc, w, out_q);
#endif
    } else if constexpr (R == Backend::AVX2) {
#if defined(__AVX2__)
      eval_head_avx2<Act>(acc, w, out_q);
#else
      eval_head_scalar<Act>(acc, w, out_q);
#endif
    } else {
      eval_head_scalar<Act>(acc, w, out_q);
    }
  }
};

} // namespace detail

// ============================================================================
// Core Incremental Accumulator Engine (Stockfish-style CDCL Trail Stack)
// ============================================================================
template <Backend B = Backend::Auto, ActMode Act = ActMode::SCReLU>
class ShaNnue {
public:
  struct alignas(64) AccLine {
    int16_t v[ACC_DIM];
  };

  explicit ShaNnue(const Weights *weights = nullptr, size_t initial_stack_cap = 256)
      : w_(weights), level_(0) {
    stack_.resize(std::max<size_t>(initial_stack_cap, 16));
    reset();
  }

  void bind_weights(const Weights *weights) noexcept {
    w_ = weights;
    reset();
  }

  void reset() noexcept {
    level_ = 0;
    if (w_ != nullptr) {
      detail::Dispatch<B>::copy_i16(stack_[0].v, w_->ft_b);
    } else {
      std::memset(stack_[0].v, 0, sizeof(stack_[0].v));
    }
  }

  // O(1) push: copies 512 B (16 AVX2 / 8 AVX-512 regs) to level+1
  inline void push_level() {
    const size_t next = level_ + 1;
    if (__builtin_expect(next >= stack_.size(), 0)) {
      stack_.resize(stack_.size() * 2);
    }
    detail::Dispatch<B>::copy_i16(stack_[next].v, stack_[level_].v);
    level_ = next;
  }

  // O(1) pop / multi-level CDCL backjump: single index assignment (~1 ns)!
  inline void pop_to_level(size_t new_level) noexcept {
    if (new_level < level_) {
      level_ = new_level;
    }
  }

  inline void pop_level() noexcept {
    if (level_ > 0) --level_;
  }

  inline size_t current_level() const noexcept { return level_; }

  // Exact-inverse O(1) incremental feature add: acc += FT_W[feat_idx]
  inline void on_assign(uint32_t feat_idx) noexcept {
    detail::Dispatch<B>::add_i16(stack_[level_].v, w_->ft_w[feat_idx]);
  }

  // Exact-inverse O(1) incremental feature remove: acc -= FT_W[feat_idx]
  inline void on_unassign(uint32_t feat_idx) noexcept {
    detail::Dispatch<B>::sub_i16(stack_[level_].v, w_->ft_w[feat_idx]);
  }

  // Fused single-pass replacement: acc += FT_W[new_feat] - FT_W[old_feat]
  inline void on_replace(uint32_t old_feat, uint32_t new_feat) noexcept {
    detail::Dispatch<B>::replace_i16(stack_[level_].v, w_->ft_w[old_feat], w_->ft_w[new_feat]);
  }

  // Direct pointer to live accumulator (for verification & telemetry)
  inline const int16_t *accumulator() const noexcept { return stack_[level_].v; }
  inline int16_t *accumulator_mut() noexcept { return stack_[level_].v; }

  // Full scratch recomputation from an explicit list of active features (for parity audit)
  void refresh_from_features(const uint32_t *feats, size_t n_feats) noexcept {
    detail::Dispatch<B>::copy_i16(stack_[level_].v, w_->ft_b);
    for (size_t i = 0; i < n_feats; ++i) {
      detail::Dispatch<B>::add_i16(stack_[level_].v, w_->ft_w[feats[i]]);
    }
  }

  // Ultra-fast INT8 head evaluation (<150 ns target on Ryzen 7 AVX2!)
  inline EvalResult evaluate() const noexcept {
    EvalResult res;
    detail::Dispatch<B>::template eval_head<Act>(stack_[level_].v, *w_, res.q_out);
    const float raw0 = static_cast<float>(res.q_out[0]) * w_->out_scale[0] + w_->out_bias[0];
    const float raw1 = static_cast<float>(res.q_out[1]) * w_->out_scale[1] + w_->out_bias[1];
    const float raw2 = static_cast<float>(res.q_out[2]) * w_->out_scale[2] + w_->out_bias[2];
    res.score_survival   = raw0;
    res.score_dead_prob  = detail::fast_sigmoid(raw1);
    res.score_spine_bias = raw2;
    return res;
  }

  static const char *backend_name() noexcept {
    constexpr Backend R = detail::Dispatch<B>::resolved();
    if constexpr (R == Backend::AVX512) {
#if defined(__AVX512VNNI__)
      return "AVX-512-VNNI";
#else
      return "AVX-512";
#endif
    } else if constexpr (R == Backend::AVX2) {
      return "AVX2";
    } else {
      return "Scalar";
    }
  }

private:
  const Weights *w_;
  size_t level_;
  std::vector<AccLine> stack_;
};

// ============================================================================
// High-Level Incremental SHA-256 Board Tracker (Base + Optional Pair Context)
//   Supports BOTH:
//     - Stack-snapshot backtrack (backtrack_stack: O(1) accumulator pop + cell undo)
//     - Exact-inverse unassign backtrack (backtrack_unassign: on_unassign per delta)
// ============================================================================
template <Backend B = Backend::Auto, ActMode Act = ActMode::SCReLU>
class ShaNnueBoard {
public:
  struct UndoEntry {
    uint8_t t;
    uint8_t reg;
    uint8_t bit;
    uint8_t old_mask4bp;
  };

  explicit ShaNnueBoard(const Weights *weights = nullptr,
                        bool enable_pair_context = true,
                        bool use_stack_snapshots = true)
      : nnue_(weights),
        enable_ctx_(enable_pair_context),
        use_stack_(use_stack_snapshots) {
    undo_log_.reserve(4096);
    undo_lim_.reserve(256);
    reset();
  }

  void reset() noexcept {
    std::memset(cell_state_, STATE_OPEN, sizeof(cell_state_));
    std::memset(cell_mask4bp_, 0x0F, sizeof(cell_mask4bp_));
    undo_log_.clear();
    undo_lim_.clear();
    nnue_.reset();
  }

  inline void push_level() {
    undo_lim_.push_back(undo_log_.size());
    if (use_stack_) {
      nnue_.push_level();
    }
  }

  // Update a cell using its standard 4BP mask (0x1='0', 0x2='n', 0x4='u', 0x8='1', 0x9='=', 0x6='x', 0xF='?')
  inline void set_cell_4bp(int t, int reg, int bit, uint8_t new_mask4bp, bool record_undo = true) {
    if (static_cast<unsigned>(t) >= MAX_ROUNDS ||
        static_cast<unsigned>(reg) >= N_REGS ||
        static_cast<unsigned>(bit) >= N_BITS) {
      return;
    }
    const uint8_t old_mask = cell_mask4bp_[t][reg][bit];
    if (old_mask == new_mask4bp) return;

    const int8_t old_s = cell_state_[t][reg][bit];
    const int8_t new_s = MASK4BP_TO_STATE4[new_mask4bp & 0x0Fu];
    const bool old_x = (old_mask == 0x06u);
    const bool new_x = (new_mask4bp == 0x06u);

    if (record_undo) {
      undo_log_.push_back(UndoEntry{
          static_cast<uint8_t>(t),
          static_cast<uint8_t>(reg),
          static_cast<uint8_t>(bit),
          old_mask,
      });
    }

    cell_mask4bp_[t][reg][bit] = new_mask4bp;
    if (old_s == new_s && old_x == new_x) return;

    apply_cell_delta(t, reg, bit, old_s, new_s, old_x, new_x);
  }

  // Direct helper for Shaman's internal pairtab::Mask (zero-cost LUT!)
  inline void set_cell_shaman_mask(int t, int reg, int bit, uint8_t shaman_mask, bool record_undo = true) {
    const uint8_t m4 = static_cast<uint8_t>(
        (shaman_mask & 0x9u) | ((shaman_mask & 0x2u) << 1) | ((shaman_mask & 0x4u) >> 1));
    set_cell_4bp(t, reg, bit, m4, record_undo);
  }

  // Backtrack to `new_level`:
  //   - If use_stack_ == true: restores accumulator in O(1) via pop_to_level(new_level)
  //     and restores only the tiny cell_state_/cell_mask4bp_ bytes from undo_log_.
  //   - If use_stack_ == false: replays exact-inverse on_unassign/on_assign via undo_log_.
  inline void backtrack(size_t new_level) noexcept {
    if (new_level >= undo_lim_.size()) return;
    const size_t target = undo_lim_[new_level];
    if (use_stack_) {
      nnue_.pop_to_level(new_level);
      while (undo_log_.size() > target) {
        const UndoEntry e = undo_log_.back();
        undo_log_.pop_back();
        cell_mask4bp_[e.t][e.reg][e.bit] = e.old_mask4bp;
        cell_state_[e.t][e.reg][e.bit] = MASK4BP_TO_STATE4[e.old_mask4bp & 0x0Fu];
      }
    } else {
      while (undo_log_.size() > target) {
        const UndoEntry e = undo_log_.back();
        undo_log_.pop_back();
        const uint8_t cur_mask = cell_mask4bp_[e.t][e.reg][e.bit];
        const int8_t cur_s = cell_state_[e.t][e.reg][e.bit];
        const int8_t old_s = MASK4BP_TO_STATE4[e.old_mask4bp & 0x0Fu];
        const bool cur_x = (cur_mask == 0x06u);
        const bool old_x = (e.old_mask4bp == 0x06u);
        cell_mask4bp_[e.t][e.reg][e.bit] = e.old_mask4bp;
        if (cur_s != old_s || cur_x != old_x) {
          apply_cell_delta(e.t, e.reg, e.bit, cur_s, old_s, cur_x, old_x);
        }
      }
    }
    undo_lim_.resize(new_level);
  }

  // Load an entire 16-step window `masks4bp[3][16][32]` starting at absolute step `r0`
  void load_window16(const uint8_t masks4bp[3][16][32], int r0) {
    reset();
    for (int reg = 0; reg < N_REGS; ++reg) {
      for (int s = 0; s < 16; ++s) {
        const int t = r0 + s;
        if (t < 0 || t >= MAX_ROUNDS) continue;
        for (int b = 0; b < N_BITS; ++b) {
          set_cell_4bp(t, reg, b, masks4bp[reg][s][b], false);
        }
      }
    }
  }

  // Scratch recomputation of ALL active features from current cell_mask4bp_ (for 0-LSB verification!)
  void collect_active_features(std::vector<uint32_t> &out) const {
    out.clear();
    for (int t = 0; t < MAX_ROUNDS; ++t) {
      for (int reg = 0; reg < N_REGS; ++reg) {
        for (int b = 0; b < N_BITS; ++b) {
          const int8_t s = cell_state_[t][reg][b];
          if (s >= 0) {
            out.push_back(base_feature_index(t, reg, b, s));
            if (enable_ctx_) {
              out.push_back(ctx_zone_feature(reg, b, s));
              out.push_back(ctx_kedge_feature(t, reg, b, s));
            }
          } else if (enable_ctx_ && cell_mask4bp_[t][reg][b] == 0x06u) {
            out.push_back(ctx_xdiff_feature(reg, b));
          }
        }
      }
    }
    if (!enable_ctx_) return;

    // Horizontal bit pairs (b, b+1)
    for (int t = 0; t < MAX_ROUNDS; ++t) {
      for (int reg = 0; reg < N_REGS; ++reg) {
        for (int b = 0; b < N_BITS - 1; ++b) {
          const uint32_t f = ctx_hpair_feature(reg, b, cell_state_[t][reg][b], cell_state_[t][reg][b + 1]);
          if (f != INVALID_FEAT) out.push_back(f);
        }
      }
    }
    // Cross-register column pairs: 0=(A,E), 1=(E,W), 2=(A,W)
    for (int t = 0; t < MAX_ROUNDS; ++t) {
      for (int b = 0; b < N_BITS; ++b) {
        const int8_t sa = cell_state_[t][0][b];
        const int8_t se = cell_state_[t][1][b];
        const int8_t sw = cell_state_[t][2][b];
        uint32_t f;
        if ((f = ctx_cpair_feature(0, b, sa, se)) != INVALID_FEAT) out.push_back(f);
        if ((f = ctx_cpair_feature(1, b, se, sw)) != INVALID_FEAT) out.push_back(f);
        if ((f = ctx_cpair_feature(2, b, sa, sw)) != INVALID_FEAT) out.push_back(f);
      }
    }
    // Vertical step pairs (t, t+1)
    for (int t = 0; t < MAX_ROUNDS - 1; ++t) {
      for (int reg = 0; reg < N_REGS; ++reg) {
        for (int b = 0; b < N_BITS; ++b) {
          const uint32_t f = ctx_vpair_feature(reg, b, cell_state_[t][reg][b], cell_state_[t + 1][reg][b]);
          if (f != INVALID_FEAT) out.push_back(f);
        }
      }
    }
  }

  inline EvalResult evaluate() const noexcept { return nnue_.evaluate(); }
  inline const ShaNnue<B, Act> &engine() const noexcept { return nnue_; }
  inline ShaNnue<B, Act> &engine_mut() noexcept { return nnue_; }
  inline size_t level() const noexcept { return undo_lim_.size(); }

private:
  inline void toggle_pair(uint32_t old_f, uint32_t new_f) noexcept {
    if (old_f == new_f) return;
    if (old_f != INVALID_FEAT && new_f != INVALID_FEAT) {
      nnue_.on_replace(old_f, new_f);
    } else if (old_f != INVALID_FEAT) {
      nnue_.on_unassign(old_f);
    } else {
      nnue_.on_assign(new_f);
    }
  }

  inline void apply_cell_delta(int t, int reg, int bit,
                               int8_t old_s, int8_t new_s,
                               bool old_x, bool new_x) noexcept {
    // 1. Update cell_state_ after capturing old/new deltas
    // Base 1-cell feature
    if (old_s >= 0 && new_s >= 0) {
      nnue_.on_replace(base_feature_index(t, reg, bit, old_s),
                       base_feature_index(t, reg, bit, new_s));
    } else if (old_s >= 0) {
      nnue_.on_unassign(base_feature_index(t, reg, bit, old_s));
    } else if (new_s >= 0) {
      nnue_.on_assign(base_feature_index(t, reg, bit, new_s));
    }

    if (!enable_ctx_) {
      cell_state_[t][reg][bit] = new_s;
      return;
    }

    // 2. Zonal density + K-bit/edge interaction (1 cell -> O(1))
    if (old_s >= 0 && new_s >= 0) {
      nnue_.on_replace(ctx_zone_feature(reg, bit, old_s), ctx_zone_feature(reg, bit, new_s));
      nnue_.on_replace(ctx_kedge_feature(t, reg, bit, old_s), ctx_kedge_feature(t, reg, bit, new_s));
    } else if (old_s >= 0) {
      nnue_.on_unassign(ctx_zone_feature(reg, bit, old_s));
      nnue_.on_unassign(ctx_kedge_feature(t, reg, bit, old_s));
    } else if (new_s >= 0) {
      nnue_.on_assign(ctx_zone_feature(reg, bit, new_s));
      nnue_.on_assign(ctx_kedge_feature(t, reg, bit, new_s));
    }

    // 3. Unsigned 'x' (0x6) indicator
    if (old_x != new_x) {
      const uint32_t fx = ctx_xdiff_feature(reg, bit);
      if (new_x) nnue_.on_assign(fx);
      else nnue_.on_unassign(fx);
    }

    // 4. Horizontal carry-adjacent bit pairs: (bit-1, bit) and (bit, bit+1)
    if (old_s != new_s) {
      if (bit > 0) {
        const int8_t sl = cell_state_[t][reg][bit - 1];
        toggle_pair(ctx_hpair_feature(reg, bit - 1, sl, old_s),
                    ctx_hpair_feature(reg, bit - 1, sl, new_s));
      }
      if (bit + 1 < N_BITS) {
        const int8_t sr = cell_state_[t][reg][bit + 1];
        toggle_pair(ctx_hpair_feature(reg, bit, old_s, sr),
                    ctx_hpair_feature(reg, bit, new_s, sr));
      }

      // 5. Cross-register column pairs at (t, bit): 0=(A,E), 1=(E,W), 2=(A,W)
      if (reg == 0) { // A changed -> (A,E) and (A,W)
        const int8_t se = cell_state_[t][1][bit];
        const int8_t sw = cell_state_[t][2][bit];
        toggle_pair(ctx_cpair_feature(0, bit, old_s, se), ctx_cpair_feature(0, bit, new_s, se));
        toggle_pair(ctx_cpair_feature(2, bit, old_s, sw), ctx_cpair_feature(2, bit, new_s, sw));
      } else if (reg == 1) { // E changed -> (A,E) and (E,W)
        const int8_t sa = cell_state_[t][0][bit];
        const int8_t sw = cell_state_[t][2][bit];
        toggle_pair(ctx_cpair_feature(0, bit, sa, old_s), ctx_cpair_feature(0, bit, sa, new_s));
        toggle_pair(ctx_cpair_feature(1, bit, old_s, sw), ctx_cpair_feature(1, bit, new_s, sw));
      } else { // W changed -> (E,W) and (A,W)
        const int8_t sa = cell_state_[t][0][bit];
        const int8_t se = cell_state_[t][1][bit];
        toggle_pair(ctx_cpair_feature(1, bit, se, old_s), ctx_cpair_feature(1, bit, se, new_s));
        toggle_pair(ctx_cpair_feature(2, bit, sa, old_s), ctx_cpair_feature(2, bit, sa, new_s));
      }

      // 6. Vertical step-adjacent pairs: (t-1, t) and (t, t+1)
      if (t > 0) {
        const int8_t sp = cell_state_[t - 1][reg][bit];
        toggle_pair(ctx_vpair_feature(reg, bit, sp, old_s),
                    ctx_vpair_feature(reg, bit, sp, new_s));
      }
      if (t + 1 < MAX_ROUNDS) {
        const int8_t sn = cell_state_[t + 1][reg][bit];
        toggle_pair(ctx_vpair_feature(reg, bit, old_s, sn),
                    ctx_vpair_feature(reg, bit, new_s, sn));
      }
    }

    cell_state_[t][reg][bit] = new_s;
  }

  ShaNnue<B, Act> nnue_;
  bool enable_ctx_;
  bool use_stack_;
  int8_t cell_state_[MAX_ROUNDS][N_REGS][N_BITS];
  uint8_t cell_mask4bp_[MAX_ROUNDS][N_REGS][N_BITS];
  std::vector<UndoEntry> undo_log_;
  std::vector<size_t> undo_lim_;
};

} // namespace sha_nnue
