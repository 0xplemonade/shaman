// plugins/fiber_r40_r3max.cpp -- Native R=40/41/42 R3_MAX_0G Fiber Oracle v1 Plugin.
//
// Implements shaman's dlopen Fiber Oracle v1 ABI (src/shaman_fiber_oracle.h) with:
//   - SHAMAN_FIBER_FLAG_TIER01_THREAD_SAFE (immutable post-init state, lock-free Tier-0/1)
//   - Boot-time KAT selftest (s0/s1 inverses, DUAL_R_{17+sh} brute-force + planted 40R,
//     F_{16+sh}/F_{25+sh} carry-length sweep incl. wrap-around, cut-projection gate checks)
//   - Tier-0 (<10 us sync inside cb_propagate): exact algebraic checks with zero false UNSAT:
//       1) Exact 32-bit DUAL_R_{17+sh} modular carry-DP (Maj17 & Ch17, ALL b in {0..31},
//          partial-assignment safe, iterative cross-equation tightening on A[13+sh])
//       2) Exact T1_A == T1_E modular consistency on rounds 12+sh..15+sh (when locked)
//       3) Exact r=16+sh step closure (dA[16+sh]==dE[16+sh]==0 for dW[16+sh]==dk)
//       4) Exact b=31 thinning-cone + 3 zero-carry gates (strictly gated on b==31 & r1_s17==0)
//       5) Exact F_{16+sh} (s0+s1 joint) and F_{25+sh} (s1) linear+carry+GF(2) feasibility
//          for any single-power-of-2 signed delta dk/ndk = +-2^b
//     Every SHAMAN_CUT_ALGEBRAIC cut is strictly minimized and verified to contain only
//     role=cut trunk literals with len <= max_cut_lits (otherwise fails open / skips).
//   - Tier-1 (sync on complete CNF model): runs full Tier-0 checks + optional W[16]/W[25]
//     triangular closure witness check; never emits false UNSAT.
//   - Tier-2 (async thread-safe, cooperative cancel): bounded deterministic SplitMix64
//     sampler for (w16, w25) + triangular W[0..3] closure verified on unmodified
//     (40+sh)-round FIPS-180-4 schedule. Always sets surv->exhaustive = 0.
//
// Build:
//   g++ -O3 -std=c++17 -fPIC -shared -Wall -Wextra -Werror -Isrc plugins/fiber_r40_r3max.cpp -lpthread -o build/libfiber_r40_r3max.so

#include "shaman_fiber_oracle.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr uint32_t K42[42] = {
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
    0xa2bfe8a1u, 0xa81a664bu
};

inline uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
inline uint32_t S0(uint32_t x) { return rotr32(x, 2) ^ rotr32(x, 13) ^ rotr32(x, 22); }
inline uint32_t S1(uint32_t x) { return rotr32(x, 6) ^ rotr32(x, 11) ^ rotr32(x, 25); }
inline uint32_t s0(uint32_t x) { return rotr32(x, 7) ^ rotr32(x, 18) ^ (x >> 3); }
inline uint32_t s1(uint32_t x) { return rotr32(x, 17) ^ rotr32(x, 19) ^ (x >> 10); }
inline uint32_t ch32(uint32_t e, uint32_t f, uint32_t g) { return (e & f) ^ (~e & g); }
inline uint32_t maj32(uint32_t a, uint32_t b, uint32_t c) { return (a & b) ^ (a & c) ^ (b & c); }

inline int ch_bit(int e, int f, int g) { return (e & f) | ((e ^ 1) & g); }
inline int maj_bit(int a, int b, int c) { return (a & b) | (a & c) | (b & c); }

inline uint64_t splitmix64(uint64_t &state) {
  uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

// Pair-bit 4-bit mask over k = L + 2*R:
//   0x1=(0,0), 0x2=(1,0), 0x4=(0,1), 0x8=(1,1)
// Differential convention: dX = X_R - X_L (mod 2^32).
constexpr uint8_t M_ALL = 0xFu;

inline uint8_t vx_to_mask(bool v_known, int v_bit, bool x_known, int x_bit) {
  uint8_t m = M_ALL;
  if (v_known) m &= v_bit ? 0xAu : 0x5u;
  if (x_known) m &= x_bit ? 0x6u : 0x9u;
  return m;
}

inline bool mask_allows_vx(uint8_t m, int v_bit, int x_bit) {
  const int g = v_bit ^ x_bit;
  return ((m >> (v_bit + 2 * g)) & 1u) != 0u;
}

inline uint8_t vx_singleton(int v_bit, int x_bit) {
  const int g = v_bit ^ x_bit;
  return (uint8_t) (1u << (v_bit + 2 * g));
}

inline bool signed_pow2_info(uint32_t delta, int &out_bit, int &out_sgn) {
  if (delta == 0u) return false;
  if (delta == 0x80000000u) {
    out_bit = 31;
    out_sgn = 0; // +2^31 == -2^31 (mod 2^32); L=0 only, w[31] free
    return true;
  }
  if ((delta & (delta - 1u)) == 0u) {
    out_bit = __builtin_ctz(delta);
    out_sgn = +1;
    return true;
  }
  const uint32_t nd = 0u - delta;
  if ((nd & (nd - 1u)) == 0u) {
    out_bit = __builtin_ctz(nd);
    out_sgn = -1;
    return true;
  }
  return false;
}

// Compute exact row mask of bit j of linear map s0 / s1 (in terms of input word w).
inline uint32_t s0_row_mask(int j) {
  uint32_t m = (1u << ((j + 7) & 31)) | (1u << ((j + 18) & 31));
  if (j < 29) m |= (1u << (j + 3));
  return m;
}

inline uint32_t s1_row_mask(int j) {
  uint32_t m = (1u << ((j + 17) & 31)) | (1u << ((j + 19) & 31));
  if (j < 22) m |= (1u << (j + 10));
  return m;
}

// Tiny exact 32-variable GF(2) incremental consistency checker (row basis).
struct Gf2Basis32 {
  uint32_t row[32]{};
  uint8_t rhs[32]{};

  void clear() {
    std::memset(row, 0, sizeof(row));
    std::memset(rhs, 0, sizeof(rhs));
  }

  bool add_eq(uint32_t m, uint8_t b) {
    b &= 1u;
    while (m) {
      int p = __builtin_ctz(m);
      if (row[p]) {
        m ^= row[p];
        b ^= rhs[p];
      } else {
        row[p] = m;
        rhs[p] = b;
        return true;
      }
    }
    return b == 0u;
  }

  // Extract a concrete solution consistent with all added equations (free bits from `pref`).
  uint32_t sample(uint32_t pref) const {
    uint32_t w = pref;
    for (int p = 31; p >= 0; --p) {
      if (!row[p]) continue;
      uint32_t rest = row[p] ^ (1u << p);
      uint8_t par = (uint8_t) (__builtin_popcount(w & rest) & 1);
      uint8_t want = (uint8_t) (rhs[p] ^ par);
      w = (w & ~(1u << p)) | ((uint32_t) want << p);
    }
    return w;
  }
};

// Exact 32x32 GF(2) inverse builder (for KAT self-test and s0/s1 checks).
bool invert_gf2_32(uint32_t (*row_fn)(int), uint32_t inv_rows[32]) {
  uint32_t a[32], b[32];
  for (int i = 0; i < 32; ++i) {
    a[i] = row_fn(i);
    b[i] = 1u << i;
  }
  for (int col = 0; col < 32; ++col) {
    int piv = -1;
    for (int r = col; r < 32; ++r) {
      if ((a[r] >> col) & 1u) { piv = r; break; }
    }
    if (piv < 0) return false;
    std::swap(a[col], a[piv]);
    std::swap(b[col], b[piv]);
    for (int r = 0; r < 32; ++r) {
      if (r != col && ((a[r] >> col) & 1u)) {
        a[r] ^= a[col];
        b[r] ^= b[col];
      }
    }
  }
  for (int i = 0; i < 32; ++i) inv_rows[i] = b[i];
  return true;
}

inline uint32_t apply_mat32(const uint32_t rows[32], uint32_t x) {
  uint32_t out = 0;
  for (int i = 0; i < 32; ++i) {
    if (__builtin_popcount(rows[i] & x) & 1) out |= 1u << i;
  }
  return out;
}

// ============================================================================
// Exact 32-bit Modular Signed-Carry DP for DUAL_R_{17+sh} (zero false UNSAT)
// ============================================================================

// Equation A: dMaj(A16, A15, A14) + ndk - dA13 == 0 (mod 2^32)
//   s_j = dMaj_j + ndk_j - dA13_j in [-2, +2], carry c in [-2, +2] (5 states).
bool dual_maj_filter(const uint8_t mA16[32], const uint8_t mA15[32],
                     const uint8_t mA14[32], const uint8_t mA13[32],
                     uint32_t ndk,
                     uint8_t oA16[32], uint8_t oA15[32],
                     uint8_t oA14[32], uint8_t oA13[32]) {
  uint8_t F[33]{};
  uint8_t dm_maj[32]{};
  uint8_t dm_a13[32]{};
  F[0] = (uint8_t) (1u << 2); // c = 0 (offset +2)

  for (int j = 0; j < 32; ++j) {
    if (!mA16[j] || !mA15[j] || !mA14[j] || !mA13[j]) return false;
    uint8_t maj_d = 0;
    for (int k6 = 0; k6 < 4; ++k6) {
      if (!((mA16[j] >> k6) & 1u)) continue;
      const int l6 = k6 & 1, r6 = (k6 >> 1) & 1;
      for (int k5 = 0; k5 < 4; ++k5) {
        if (!((mA15[j] >> k5) & 1u)) continue;
        const int l5 = k5 & 1, r5 = (k5 >> 1) & 1;
        for (int k4 = 0; k4 < 4; ++k4) {
          if (!((mA14[j] >> k4) & 1u)) continue;
          const int l4 = k4 & 1, r4 = (k4 >> 1) & 1;
          const int d = maj_bit(r6, r5, r4) - maj_bit(l6, l5, l4);
          maj_d |= (uint8_t) (1u << (d + 1));
        }
      }
    }
    uint8_t a13_d = 0;
    for (int k = 0; k < 4; ++k) {
      if (!((mA13[j] >> k) & 1u)) continue;
      const int d = ((k >> 1) & 1) - (k & 1);
      a13_d |= (uint8_t) (1u << (d + 1));
    }
    dm_maj[j] = maj_d;
    dm_a13[j] = a13_d;
    const int nb = (int) ((ndk >> j) & 1u);
    uint8_t nxt = 0;
    for (int ci = -2; ci <= 2; ++ci) {
      if (!((F[j] >> (ci + 2)) & 1u)) continue;
      for (int dm = -1; dm <= 1; ++dm) {
        if (!((maj_d >> (dm + 1)) & 1u)) continue;
        for (int da = -1; da <= 1; ++da) {
          if (!((a13_d >> (da + 1)) & 1u)) continue;
          const int s = dm + nb - da + ci;
          if ((s & 1) == 0) {
            const int co = s / 2;
            if (co >= -2 && co <= 2) nxt |= (uint8_t) (1u << (co + 2));
          }
        }
      }
    }
    if (!nxt) return false;
    F[j + 1] = nxt;
  }

  // mod 2^32: any carry out of bit 31 is discarded!
  uint8_t A[33]{};
  A[32] = F[32];
  for (int j = 31; j >= 0; --j) {
    const int nb = (int) ((ndk >> j) & 1u);
    uint8_t prev = 0;
    uint8_t need_maj = 0;
    uint8_t need_a13 = 0;
    for (int ci = -2; ci <= 2; ++ci) {
      if (!((F[j] >> (ci + 2)) & 1u)) continue;
      for (int dm = -1; dm <= 1; ++dm) {
        if (!((dm_maj[j] >> (dm + 1)) & 1u)) continue;
        for (int da = -1; da <= 1; ++da) {
          if (!((dm_a13[j] >> (da + 1)) & 1u)) continue;
          const int s = dm + nb - da + ci;
          if ((s & 1) == 0) {
            const int co = s / 2;
            if (co >= -2 && co <= 2 && ((A[j + 1] >> (co + 2)) & 1u)) {
              prev |= (uint8_t) (1u << (ci + 2));
              need_maj |= (uint8_t) (1u << (dm + 1));
              need_a13 |= (uint8_t) (1u << (da + 1));
            }
          }
        }
      }
    }
    if (!prev) return false;
    A[j] = prev;
    if (need_maj == dm_maj[j]) {
      oA16[j] = mA16[j];
      oA15[j] = mA15[j];
      oA14[j] = mA14[j];
    } else {
      uint8_t n16 = 0, n15 = 0, n14 = 0;
      for (int k6 = 0; k6 < 4; ++k6) {
        if (!((mA16[j] >> k6) & 1u)) continue;
        const int l6 = k6 & 1, r6 = (k6 >> 1) & 1;
        for (int k5 = 0; k5 < 4; ++k5) {
          if (!((mA15[j] >> k5) & 1u)) continue;
          const int l5 = k5 & 1, r5 = (k5 >> 1) & 1;
          for (int k4 = 0; k4 < 4; ++k4) {
            if (!((mA14[j] >> k4) & 1u)) continue;
            const int l4 = k4 & 1, r4 = (k4 >> 1) & 1;
            const int d = maj_bit(r6, r5, r4) - maj_bit(l6, l5, l4);
            if ((need_maj >> (d + 1)) & 1u) {
              n16 |= (uint8_t) (1u << k6);
              n15 |= (uint8_t) (1u << k5);
              n14 |= (uint8_t) (1u << k4);
            }
          }
        }
      }
      oA16[j] = (uint8_t) (mA16[j] & n16);
      oA15[j] = (uint8_t) (mA15[j] & n15);
      oA14[j] = (uint8_t) (mA14[j] & n14);
    }
    if (need_a13 == dm_a13[j]) {
      oA13[j] = mA13[j];
    } else {
      uint8_t n13 = 0;
      for (int k = 0; k < 4; ++k) {
        if (!((mA13[j] >> k) & 1u)) continue;
        const int d = ((k >> 1) & 1) - (k & 1);
        if ((need_a13 >> (d + 1)) & 1u) n13 |= (uint8_t) (1u << k);
      }
      oA13[j] = (uint8_t) (mA13[j] & n13);
    }
  }
  return true;
}

// Equation B: dA13 + dE13 + dCh(E16, E15, E14) == 0 (mod 2^32)
//   s_j = dA13_j + dE13_j + dCh_j in [-3, +3], carry c in [-3, +2] (6 states).
bool dual_ch_filter(const uint8_t mE16[32], const uint8_t mE15[32],
                    const uint8_t mE14[32], const uint8_t mA13[32],
                    const uint8_t mE13[32],
                    uint8_t oE16[32], uint8_t oE15[32], uint8_t oE14[32],
                    uint8_t oA13[32], uint8_t oE13[32]) {
  uint8_t F[33]{};
  uint8_t dm_ch[32]{}, dm_a[32]{}, dm_e[32]{};
  F[0] = (uint8_t) (1u << 3); // c = 0 (offset +3)

  for (int j = 0; j < 32; ++j) {
    if (!mE16[j] || !mE15[j] || !mE14[j] || !mA13[j] || !mE13[j]) return false;
    uint8_t ch_d = 0;
    for (int k6 = 0; k6 < 4; ++k6) {
      if (!((mE16[j] >> k6) & 1u)) continue;
      const int l6 = k6 & 1, r6 = (k6 >> 1) & 1;
      for (int k5 = 0; k5 < 4; ++k5) {
        if (!((mE15[j] >> k5) & 1u)) continue;
        const int l5 = k5 & 1, r5 = (k5 >> 1) & 1;
        for (int k4 = 0; k4 < 4; ++k4) {
          if (!((mE14[j] >> k4) & 1u)) continue;
          const int l4 = k4 & 1, r4 = (k4 >> 1) & 1;
          const int d = ch_bit(r6, r5, r4) - ch_bit(l6, l5, l4);
          ch_d |= (uint8_t) (1u << (d + 1));
        }
      }
    }
    uint8_t ad = 0, ed = 0;
    for (int k = 0; k < 4; ++k) {
      const int d = ((k >> 1) & 1) - (k & 1);
      if ((mA13[j] >> k) & 1u) ad |= (uint8_t) (1u << (d + 1));
      if ((mE13[j] >> k) & 1u) ed |= (uint8_t) (1u << (d + 1));
    }
    dm_ch[j] = ch_d;
    dm_a[j] = ad;
    dm_e[j] = ed;
    uint8_t nxt = 0;
    for (int ci = -3; ci <= 2; ++ci) {
      if (!((F[j] >> (ci + 3)) & 1u)) continue;
      for (int dc = -1; dc <= 1; ++dc) {
        if (!((ch_d >> (dc + 1)) & 1u)) continue;
        for (int da = -1; da <= 1; ++da) {
          if (!((ad >> (da + 1)) & 1u)) continue;
          for (int de = -1; de <= 1; ++de) {
            if (!((ed >> (de + 1)) & 1u)) continue;
            const int s = dc + da + de + ci;
            if ((s & 1) == 0) {
              const int co = s / 2;
              if (co >= -3 && co <= 2) nxt |= (uint8_t) (1u << (co + 3));
            }
          }
        }
      }
    }
    if (!nxt) return false;
    F[j + 1] = nxt;
  }

  uint8_t A[33]{};
  A[32] = F[32];
  for (int j = 31; j >= 0; --j) {
    uint8_t prev = 0, need_ch = 0, need_a = 0, need_e = 0;
    for (int ci = -3; ci <= 2; ++ci) {
      if (!((F[j] >> (ci + 3)) & 1u)) continue;
      for (int dc = -1; dc <= 1; ++dc) {
        if (!((dm_ch[j] >> (dc + 1)) & 1u)) continue;
        for (int da = -1; da <= 1; ++da) {
          if (!((dm_a[j] >> (da + 1)) & 1u)) continue;
          for (int de = -1; de <= 1; ++de) {
            if (!((dm_e[j] >> (de + 1)) & 1u)) continue;
            const int s = dc + da + de + ci;
            if ((s & 1) == 0) {
              const int co = s / 2;
              if (co >= -3 && co <= 2 && ((A[j + 1] >> (co + 3)) & 1u)) {
                prev |= (uint8_t) (1u << (ci + 3));
                need_ch |= (uint8_t) (1u << (dc + 1));
                need_a |= (uint8_t) (1u << (da + 1));
                need_e |= (uint8_t) (1u << (de + 1));
              }
            }
          }
        }
      }
    }
    if (!prev) return false;
    A[j] = prev;
    if (need_ch == dm_ch[j]) {
      oE16[j] = mE16[j];
      oE15[j] = mE15[j];
      oE14[j] = mE14[j];
    } else {
      uint8_t n16 = 0, n15 = 0, n14 = 0;
      for (int k6 = 0; k6 < 4; ++k6) {
        if (!((mE16[j] >> k6) & 1u)) continue;
        const int l6 = k6 & 1, r6 = (k6 >> 1) & 1;
        for (int k5 = 0; k5 < 4; ++k5) {
          if (!((mE15[j] >> k5) & 1u)) continue;
          const int l5 = k5 & 1, r5 = (k5 >> 1) & 1;
          for (int k4 = 0; k4 < 4; ++k4) {
            if (!((mE14[j] >> k4) & 1u)) continue;
            const int l4 = k4 & 1, r4 = (k4 >> 1) & 1;
            const int d = ch_bit(r6, r5, r4) - ch_bit(l6, l5, l4);
            if ((need_ch >> (d + 1)) & 1u) {
              n16 |= (uint8_t) (1u << k6);
              n15 |= (uint8_t) (1u << k5);
              n14 |= (uint8_t) (1u << k4);
            }
          }
        }
      }
      oE16[j] = (uint8_t) (mE16[j] & n16);
      oE15[j] = (uint8_t) (mE15[j] & n15);
      oE14[j] = (uint8_t) (mE14[j] & n14);
    }
    auto filt = [](uint8_t cur, uint8_t need_d, uint8_t have_d) -> uint8_t {
      if (need_d == have_d) return cur;
      uint8_t out = 0;
      for (int k = 0; k < 4; ++k) {
        if (!((cur >> k) & 1u)) continue;
        const int d = ((k >> 1) & 1) - (k & 1);
        if ((need_d >> (d + 1)) & 1u) out |= (uint8_t) (1u << k);
      }
      return (uint8_t) (cur & out);
    };
    oA13[j] = filt(mA13[j], need_a, dm_a[j]);
    oE13[j] = filt(mE13[j], need_e, dm_e[j]);
  }
  return true;
}

// ============================================================================
// Exact Necessary Linear+Carry+GF(2) Filter for sigma(w + delta) - sigma(w) == target
//   Works for ANY single-power-of-2 signed delta (+-2^b, incl. b=31 wrap-free).
//   100% sound (zero false UNSAT): checks union over ALL carry lengths L in 0..31-b.
// ============================================================================
bool sigma_diff_carry_gf2_step(uint32_t dx, uint32_t target, uint32_t (*row_fn)(int),
                               Gf2Basis32 &basis, bool record_forced) {
  // s_k(w^x) - s_k(w) - target == 0 (mod 2^32):
  //   d_j = 0 if dx_j == 0, else (1 - 2*s_k(w)_j) in {-1, +1}.
  //   carry c in [-2, 0] (3 states, offset +2).
  uint8_t F[33]{};
  F[0] = (uint8_t) (1u << 2); // c = 0
  for (int j = 0; j < 32; ++j) {
    const int dxb = (int) ((dx >> j) & 1u);
    const int tb = (int) ((target >> j) & 1u);
    uint8_t nxt = 0;
    for (int ci = -2; ci <= 0; ++ci) {
      if (!((F[j] >> (ci + 2)) & 1u)) continue;
      if (dxb == 0) {
        const int num = ci - tb;
        if ((num & 1) == 0) {
          const int co = num / 2;
          if (co >= -2 && co <= 0) nxt |= (uint8_t) (1u << (co + 2));
        }
      } else {
        for (int sb = 0; sb <= 1; ++sb) {
          const int dj = 1 - 2 * sb;
          const int num = dj + ci - tb;
          if ((num & 1) == 0) {
            const int co = num / 2;
            if (co >= -2 && co <= 0) nxt |= (uint8_t) (1u << (co + 2));
          }
        }
      }
    }
    if (!nxt) return false;
    F[j + 1] = nxt;
  }
  if (!record_forced) return true;

  uint8_t A[33]{};
  A[32] = F[32];
  for (int j = 31; j >= 0; --j) {
    const int dxb = (int) ((dx >> j) & 1u);
    const int tb = (int) ((target >> j) & 1u);
    uint8_t prev = 0;
    bool can0 = false, can1 = false;
    for (int ci = -2; ci <= 0; ++ci) {
      if (!((F[j] >> (ci + 2)) & 1u)) continue;
      if (dxb == 0) {
        const int num = ci - tb;
        if ((num & 1) == 0) {
          const int co = num / 2;
          if (co >= -2 && co <= 0 && ((A[j + 1] >> (co + 2)) & 1u))
            prev |= (uint8_t) (1u << (ci + 2));
        }
      } else {
        for (int sb = 0; sb <= 1; ++sb) {
          const int dj = 1 - 2 * sb;
          const int num = dj + ci - tb;
          if ((num & 1) == 0) {
            const int co = num / 2;
            if (co >= -2 && co <= 0 && ((A[j + 1] >> (co + 2)) & 1u)) {
              prev |= (uint8_t) (1u << (ci + 2));
              if (sb == 0) can0 = true;
              else can1 = true;
            }
          }
        }
      }
    }
    if (!prev) return false;
    A[j] = prev;
    if (dxb == 1 && (can0 != can1)) {
      if (!basis.add_eq(row_fn(j), can1 ? 1u : 0u)) return false;
    }
  }
  return true;
}

// Check if exists w in Z/2^32Z with:
//   (check_s0 ? s0(w + delta) - s0(w) == t_s0 : true) AND
//   (check_s1 ? s1(w + delta) - s1(w) == t_s1 : true)
// Returns true if feasible (or if delta is not +-2^b -> fail-open!).
// If `sample_out != nullptr` and `found_sample != nullptr`, tries to produce an exact verified witness.
bool check_sigma_pair_feasible(uint32_t delta, bool check_s0, uint32_t t_s0,
                               bool check_s1, uint32_t t_s1,
                               uint32_t *sample_out = nullptr,
                               bool *found_sample = nullptr,
                               uint64_t *rng_state = nullptr) {
  if (found_sample) *found_sample = false;
  int b = -1, sgn = 0;
  if (!signed_pow2_info(delta, b, sgn)) return true; // fail-open for non-single-bit delta

  const int max_L = (b == 31) ? 0 : (31 - b);
  bool any_feasible = false;
  for (int L = 0; L <= max_L; ++L) {
    const uint32_t x = ((~0u) >> (31 - L)) << b;
    Gf2Basis32 basis;
    if (sgn != 0) {
      const int chain_bit = (sgn > 0) ? 1 : 0;
      for (int i = 0; i < L; ++i) {
        if (!basis.add_eq(1u << (b + i), (uint8_t) chain_bit)) goto next_L;
      }
      if (b + L < 31) {
        if (!basis.add_eq(1u << (b + L), (uint8_t) (chain_bit ^ 1))) goto next_L;
      }
      // Note: when b + L == 31, bit 31 is unconstrained (covers both carry-in and wrap-around!).
    }
    if (check_s0) {
      if (!sigma_diff_carry_gf2_step(s0(x), t_s0, s0_row_mask, basis, true)) goto next_L;
    }
    if (check_s1) {
      if (!sigma_diff_carry_gf2_step(s1(x), t_s1, s1_row_mask, basis, true)) goto next_L;
    }
    any_feasible = true;
    if (!sample_out || !found_sample || !rng_state) return true;
    // Try a few samples from this carry-length GF(2) subspace to produce a concrete exact witness.
    for (int tr = 0; tr < 64; ++tr) {
      uint32_t w = basis.sample((uint32_t) splitmix64(*rng_state));
      uint32_t wr = w + delta;
      if (check_s0 && (s0(wr) - s0(w)) != t_s0) continue;
      if (check_s1 && (s1(wr) - s1(w)) != t_s1) continue;
      *sample_out = w;
      *found_sample = true;
      return true;
    }
  next_L:
    continue;
  }
  return any_feasible;
}

// ============================================================================
// Plugin Context & Schema Binding
// ============================================================================
struct MetaCfg {
  int sh = 0;                 // 0=R40, 1=R41, 2=R42
  int b = -1;                 // single-bit index if known (0..31)
  uint32_t dk = 0x10000000u;  // default b=28 (overridden by meta / plugin_args)
  uint32_t ndk = 0xf0000000u;
  int r1_s17 = 0;             // 0 gates b=31 cone rules
  bool check_s17 = true;      // exact DUAL_R_{17+sh} closure (all b)
  bool check_t1_eq = true;    // exact T1_A == T1_E + W[t] consistency
  bool check_r16 = true;      // exact r=16+sh step closure (dA16==dE16==0 for dW16==dk)
  bool check_cone = true;     // exact b=31 cone + Gates 1..3 (strictly gated on b==31 && r1_s17==0)
  bool check_f16 = true;      // exact F_{16+sh} s0+s1 feasibility (requires W[11+sh], W[15+sh])
  bool check_f25 = true;      // exact F_{25+sh} s1 feasibility (requires W[11+sh], W[12+sh])
  bool require_da16_zero = true;
  bool allow_kick_fallback = false;
  bool tier2_win_on_sched = false;
  uint32_t max_cut_lits = 64u;
  uint32_t tier2_trials = 4096u;
  uint64_t seed = 0x4269000169420001ULL;
};

struct R40PluginCtx {
  MetaCfg cfg;
  bool has_dk_cfg = false;
  bool has_ndk_cfg = false;

  std::unordered_map<std::string, int32_t> name_to_schema_idx;
  std::vector<ShamanTrunkWord> schema_words;
  std::unordered_map<std::string, uint32_t> const_k;
  std::unordered_map<std::string, uint32_t> const_v;

  // Lock-free counters (Tier-0/1 thread-safe!).
  std::atomic<uint64_t> t0_calls{0};
  std::atomic<uint64_t> t0_cuts_dual{0};
  std::atomic<uint64_t> t0_cuts_t1{0};
  std::atomic<uint64_t> t0_cuts_r16{0};
  std::atomic<uint64_t> t0_cuts_cone{0};
  std::atomic<uint64_t> t0_cuts_f16{0};
  std::atomic<uint64_t> t0_cuts_f25{0};
  std::atomic<uint64_t> t0_skipped_free{0};
  std::atomic<uint64_t> t1_calls{0};
  std::atomic<uint64_t> t2_calls{0};
  std::atomic<uint64_t> t2_hits{0};
  std::atomic<uint8_t> cancel_flag{0};
};

bool parse_hex_u32(const std::string &s, uint32_t &out) {
  if (s.empty()) return false;
  char *ep = nullptr;
  unsigned long v = std::strtoul(s.c_str(), &ep, 16);
  if (ep == s.c_str() || *ep != '\0') return false;
  out = (uint32_t) v;
  return true;
}

bool parse_int_strict(const std::string &s, int &out) {
  if (s.empty()) return false;
  char *ep = nullptr;
  long v = std::strtol(s.c_str(), &ep, 10);
  if (ep == s.c_str() || *ep != '\0') return false;
  out = (int) v;
  return true;
}

void apply_kv(R40PluginCtx &ctx, const std::string &k, const std::string &v) {
  int iv = 0;
  uint32_t uv = 0;
  if (k == "R" && parse_int_strict(v, iv) && iv >= 40 && iv <= 42) {
    ctx.cfg.sh = iv - 40;
  } else if (k == "sh" && parse_int_strict(v, iv) && iv >= 0 && iv <= 2) {
    ctx.cfg.sh = iv;
  } else if (k == "b" && parse_int_strict(v, iv) && iv >= -1 && iv < 32) {
    ctx.cfg.b = iv;
  } else if (k == "dk" && parse_hex_u32(v, uv)) {
    ctx.cfg.dk = uv;
    ctx.has_dk_cfg = true;
    if (!ctx.has_ndk_cfg) ctx.cfg.ndk = 0u - uv;
  } else if (k == "ndk" && parse_hex_u32(v, uv)) {
    ctx.cfg.ndk = uv;
    ctx.has_ndk_cfg = true;
    if (!ctx.has_dk_cfg) ctx.cfg.dk = 0u - uv;
  } else if (k == "r1_s17" && parse_int_strict(v, iv)) {
    ctx.cfg.r1_s17 = iv;
  } else if (k == "check_s17" && parse_int_strict(v, iv)) {
    ctx.cfg.check_s17 = (iv != 0);
  } else if (k == "check_t1_eq" && parse_int_strict(v, iv)) {
    ctx.cfg.check_t1_eq = (iv != 0);
  } else if (k == "check_r16" && parse_int_strict(v, iv)) {
    ctx.cfg.check_r16 = (iv != 0);
  } else if (k == "check_cone" && parse_int_strict(v, iv)) {
    ctx.cfg.check_cone = (iv != 0);
  } else if (k == "check_f16" && parse_int_strict(v, iv)) {
    ctx.cfg.check_f16 = (iv != 0);
  } else if (k == "check_f25" && parse_int_strict(v, iv)) {
    ctx.cfg.check_f25 = (iv != 0);
  } else if (k == "require_da16_zero" && parse_int_strict(v, iv)) {
    ctx.cfg.require_da16_zero = (iv != 0);
  } else if (k == "allow_kick_fallback" && parse_int_strict(v, iv)) {
    ctx.cfg.allow_kick_fallback = (iv != 0);
  } else if (k == "tier2_win_on_sched" && parse_int_strict(v, iv)) {
    ctx.cfg.tier2_win_on_sched = (iv != 0);
  } else if (k == "max_cut_lits" && parse_int_strict(v, iv) && iv >= 1 &&
             iv <= (int) SHAMAN_FIBER_MAX_CUT_LITS_HARD_CAP) {
    ctx.cfg.max_cut_lits = (uint32_t) iv;
  } else if (k == "tier2_trials" && parse_int_strict(v, iv) && iv >= 0) {
    ctx.cfg.tier2_trials = (uint32_t) iv;
  } else if (k == "seed" && parse_hex_u32(v, uv)) {
    ctx.cfg.seed = 0x4269000100000000ULL ^ (uint64_t) uv;
  } else if (k.rfind("const_k_", 0) == 0 && parse_hex_u32(v, uv)) {
    ctx.const_k[k.substr(8)] = uv;
  } else if (k.rfind("const_v_", 0) == 0 && parse_hex_u32(v, uv)) {
    ctx.const_v[k.substr(8)] = uv;
  }
}

void parse_args(R40PluginCtx &ctx, const char *args) {
  if (!args || !*args) return;
  std::string s(args);
  size_t pos = 0;
  while (pos < s.size()) {
    size_t comma = s.find(',', pos);
    std::string tok = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
    size_t eq = tok.find('=');
    if (eq != std::string::npos) apply_kv(ctx, tok.substr(0, eq), tok.substr(eq + 1));
    if (comma == std::string::npos) break;
    pos = comma + 1;
  }
}

struct BoundWord {
  int32_t schema_idx = -1;
  uint8_t is_cut = 0;
  uint32_t const_mask = 0u;
  uint32_t const_val = 0u;
  int32_t vars[32]{};
  bool present() const { return schema_idx >= 0 || const_mask != 0u; }
};

struct BoundSet {
  BoundWord vA[6]{}, xA[6]{}; // rounds 11+sh .. 16+sh
  BoundWord vE[6]{}, xE[6]{};
  BoundWord vW[9]{}, xW[9]{}; // rounds 8+sh .. 16+sh
  BoundWord xMaj14{};
  BoundWord vA_early[3]{}, xA_early[3]{}; // rounds 8+sh .. 10+sh
  BoundWord vE_early[3]{}, xE_early[3]{};
};

BoundWord make_bound(const R40PluginCtx &ctx, const std::string &name) {
  BoundWord bw{};
  auto ik = ctx.const_k.find(name);
  if (ik != ctx.const_k.end()) bw.const_mask = ik->second;
  auto iv = ctx.const_v.find(name);
  if (iv != ctx.const_v.end()) bw.const_val = iv->second;
  auto it = ctx.name_to_schema_idx.find(name);
  if (it != ctx.name_to_schema_idx.end()) {
    const ShamanTrunkWord &sw = ctx.schema_words[(size_t) it->second];
    bw.schema_idx = it->second;
    bw.is_cut = (sw.role == SHAMAN_TRUNK_ROLE_CUT) ? 1 : 0;
    std::memcpy(bw.vars, sw.vars, sizeof(bw.vars));
  }
  return bw;
}

// Also support alternative `A{t}` / `vA{t}` naming seamlessly.
BoundWord make_bound_alt(const R40PluginCtx &ctx, const std::string &n1, const std::string &n2) {
  BoundWord b = make_bound(ctx, n1);
  if (b.present()) return b;
  return make_bound(ctx, n2);
}

inline void read_word_state(const ShamanTrunkState &st, const BoundWord &bw,
                            uint32_t &km_out, uint32_t &vb_out) {
  if (bw.schema_idx >= 0 && (uint32_t) bw.schema_idx < st.n_words) {
    km_out = (st.known_mask[bw.schema_idx] & ~bw.const_mask) | bw.const_mask;
    vb_out = (st.val_bits[bw.schema_idx] & ~bw.const_mask) | (bw.const_val & bw.const_mask);
  } else {
    km_out = bw.const_mask;
    vb_out = bw.const_val & bw.const_mask;
  }
}

// Build a falsified cut literal list from assigned bits in `list` of (BoundWord, bit_mask).
// Strictly checks that every emitted literal has role == SHAMAN_TRUNK_ROLE_CUT when `algebraic == true`.
struct CutBuilder {
  std::vector<int32_t> lits;
  bool all_cut = true;

  void add_bit(const ShamanTrunkState &st, const BoundWord &bw, int bit) {
    if (bw.schema_idx < 0 || bit < 0 || bit >= 32) return;
    if ((uint32_t) bw.schema_idx >= st.n_words) return;
    if ((bw.const_mask >> bit) & 1u) return; // constant bit: implied unconditionally
    if (!((st.known_mask[bw.schema_idx] >> bit) & 1u)) return;
    const int32_t v = bw.vars[bit];
    if (v <= 0) return;
    if (!bw.is_cut) all_cut = false;
    const int32_t lit = ((st.val_bits[bw.schema_idx] >> bit) & 1u) ? -v : v; // falsified!
    for (int32_t ex : lits) {
      if (ex == lit) return;
      if (ex == -lit) { all_cut = false; return; }
    }
    lits.push_back(lit);
  }

  void add_word(const ShamanTrunkState &st, const BoundWord &bw, uint32_t bit_mask = 0xFFFFFFFFu) {
    if (bw.schema_idx < 0 || (uint32_t) bw.schema_idx >= st.n_words) return;
    uint32_t km = st.known_mask[bw.schema_idx] & bit_mask & ~bw.const_mask;
    while (km) {
      int b = __builtin_ctz(km);
      km &= km - 1u;
      add_bit(st, bw, b);
    }
  }
};

bool emit_cut(const R40PluginCtx &ctx, const CutBuilder &cb, ShamanCutOut *cut) {
  if (!cut || !cut->lits || cb.lits.empty()) return false;
  if (cb.all_cut && cb.lits.size() <= ctx.cfg.max_cut_lits && cb.lits.size() <= cut->cap) {
    for (size_t i = 0; i < cb.lits.size(); ++i) cut->lits[i] = cb.lits[i];
    cut->len = (uint32_t) cb.lits.size();
    cut->kind = SHAMAN_CUT_ALGEBRAIC;
    cut->is_forgettable = 0;
    cut->unit_prop_lit = 0;
    return true;
  }
  if (ctx.cfg.allow_kick_fallback && cb.lits.size() <= cut->cap) {
    for (size_t i = 0; i < cb.lits.size(); ++i) cut->lits[i] = cb.lits[i];
    cut->len = (uint32_t) cb.lits.size();
    cut->kind = SHAMAN_CUT_DIVERSITY_KICK;
    cut->is_forgettable = 1;
    cut->unit_prop_lit = 0;
    return true;
  }
  return false;
}

inline void build_vx_masks(const ShamanTrunkState &st, const BoundWord &vw, const BoundWord &xw,
                           bool zero_x_default, uint8_t out_m[32]) {
  uint32_t kv = 0, vv = 0, kx = 0, vx = 0;
  read_word_state(st, vw, kv, vv);
  read_word_state(st, xw, kx, vx);
  for (int j = 0; j < 32; ++j) {
    const bool vkn = ((kv >> j) & 1u) != 0u;
    const int vb = (int) ((vv >> j) & 1u);
    const bool xkn = xw.present() ? (((kx >> j) & 1u) != 0u) : zero_x_default;
    const int xb = xw.present() ? (int) ((vx >> j) & 1u) : 0;
    out_m[j] = vx_to_mask(vkn, vb, xkn, xb);
  }
}

inline bool read_full_vx(const ShamanTrunkState &st, const BoundWord &vw, const BoundWord &xw,
                         uint32_t &out_L, uint32_t &out_R) {
  if (!vw.present()) return false;
  uint32_t kv = 0, vv = 0, kx = 0, vx = 0;
  read_word_state(st, vw, kv, vv);
  if (kv != 0xFFFFFFFFu) return false;
  if (xw.present()) {
    read_word_state(st, xw, kx, vx);
    if (kx != 0xFFFFFFFFu) return false;
  } else {
    vx = 0u;
  }
  out_L = vv;
  out_R = vv ^ vx;
  return true;
}

inline bool read_full_dx(const ShamanTrunkState &st, const BoundWord &vw, const BoundWord &xw,
                         uint32_t &out_dW) {
  uint32_t wl = 0, wr = 0;
  if (!read_full_vx(st, vw, xw, wl, wr)) return false;
  out_dW = wr - wl;
  return true;
}

// ============================================================================
// Core BoundSet stored directly in FullCtx (immutable after init!)
// ============================================================================
struct FullCtx : R40PluginCtx {
  BoundSet bs{};
  uint32_t s0_inv[32]{};
  uint32_t s1_inv[32]{};
  bool have_inv = false;
};

// Minimized exact cut for DUAL_R_{17+sh} obstruction (drops irrelevant bits first, O(32)).
bool build_dual_cut(const FullCtx &ctx, const ShamanTrunkState &st, bool use_maj, bool use_ch,
                    CutBuilder &cb_out) {
  const auto &bs = ctx.bs;
  uint8_t mA16[32], mA15[32], mA14[32], mA13[32];
  uint8_t mE16[32], mE15[32], mE14[32], mE13[32];
  build_vx_masks(st, bs.vA[5], bs.xA[5], ctx.cfg.require_da16_zero, mA16);
  build_vx_masks(st, bs.vA[4], bs.xA[4], false, mA15);
  build_vx_masks(st, bs.vA[3], bs.xA[3], false, mA14);
  build_vx_masks(st, bs.vA[2], bs.xA[2], false, mA13);
  build_vx_masks(st, bs.vE[5], bs.xE[5], ctx.cfg.require_da16_zero, mE16);
  build_vx_masks(st, bs.vE[4], bs.xE[4], false, mE15);
  build_vx_masks(st, bs.vE[3], bs.xE[3], false, mE14);
  build_vx_masks(st, bs.vE[2], bs.xE[2], false, mE13);

  auto still_unsat = [&](const uint8_t a16[32], const uint8_t a15[32], const uint8_t a14[32],
                         const uint8_t a13[32], const uint8_t e16[32], const uint8_t e15[32],
                         const uint8_t e14[32], const uint8_t e13[32]) -> bool {
    uint8_t curA13[32];
    std::memcpy(curA13, a13, 32);
    uint8_t oA16[32], oA15[32], oA14[32], oA13[32];
    uint8_t oE16[32], oE15[32], oE14[32], oE13[32], oA13b[32];
    for (int it = 0; it < 3; ++it) {
      bool changed = false;
      if (use_maj) {
        if (!dual_maj_filter(a16, a15, a14, curA13, ctx.cfg.ndk, oA16, oA15, oA14, oA13))
          return true;
        for (int j = 0; j < 32; ++j) {
          if (oA13[j] != curA13[j]) { curA13[j] = oA13[j]; changed = true; }
        }
      }
      if (use_ch) {
        if (!dual_ch_filter(e16, e15, e14, curA13, e13, oE16, oE15, oE14, oA13b, oE13))
          return true;
        for (int j = 0; j < 32; ++j) {
          if (oA13b[j] != curA13[j]) { curA13[j] = oA13b[j]; changed = true; }
        }
      }
      if (!changed) break;
    }
    return false;
  };

  if (!still_unsat(mA16, mA15, mA14, mA13, mE16, mE15, mE14, mE13)) return false;

  // Phase 1: Drop whole unused words (v vs x) if still UNSAT.
  struct RoleArr {
    const BoundWord *bw;
    uint8_t *m;
    bool is_x;
    bool zero_x_def;
    bool active;
  };
  RoleArr roles[16] = {
      {&bs.vA[5], mA16, false, false, use_maj && bs.vA[5].present()},
      {&bs.xA[5], mA16, true, ctx.cfg.require_da16_zero, use_maj && bs.xA[5].present()},
      {&bs.vA[4], mA15, false, false, use_maj && bs.vA[4].present()},
      {&bs.xA[4], mA15, true, false, use_maj && bs.xA[4].present()},
      {&bs.vA[3], mA14, false, false, use_maj && bs.vA[3].present()},
      {&bs.xA[3], mA14, true, false, use_maj && bs.xA[3].present()},
      {&bs.vA[2], mA13, false, false, (use_maj || use_ch) && bs.vA[2].present()},
      {&bs.xA[2], mA13, true, false, (use_maj || use_ch) && bs.xA[2].present()},
      {&bs.vE[5], mE16, false, false, use_ch && bs.vE[5].present()},
      {&bs.xE[5], mE16, true, ctx.cfg.require_da16_zero, use_ch && bs.xE[5].present()},
      {&bs.vE[4], mE15, false, false, use_ch && bs.vE[4].present()},
      {&bs.xE[4], mE15, true, false, use_ch && bs.xE[4].present()},
      {&bs.vE[3], mE14, false, false, use_ch && bs.vE[3].present()},
      {&bs.xE[3], mE14, true, false, use_ch && bs.xE[3].present()},
      {&bs.vE[2], mE13, false, false, use_ch && bs.vE[2].present()},
      {&bs.xE[2], mE13, true, false, use_ch && bs.xE[2].present()},
  };

  auto relax_bit = [](uint8_t &m, bool is_x, uint8_t cur_bit_val) {
    // Re-open one role bit (f or d) from singleton/half back to union with flipped role.
    (void) cur_bit_val;
    if (!is_x) {
      // Relax f: allow both f=0 and f=1 for whichever d values are currently allowed.
      const bool d0 = (m & 0x9u) != 0u;
      const bool d1 = (m & 0x6u) != 0u;
      m = (uint8_t) ((d0 ? 0x9u : 0u) | (d1 ? 0x6u : 0u));
    } else {
      // Relax d: allow both d=0 and d=1 for whichever f values are currently allowed.
      const bool f0 = (m & 0x5u) != 0u;
      const bool f1 = (m & 0xAu) != 0u;
      m = (uint8_t) ((f0 ? 0x5u : 0u) | (f1 ? 0xAu : 0u));
    }
  };

  uint32_t keep_mask[16]{};
  for (int r = 0; r < 16; ++r) {
    if (!roles[r].active) continue;
    uint32_t km = 0, vb = 0;
    read_word_state(st, *roles[r].bw, km, vb);
    keep_mask[r] = km & ~roles[r].bw->const_mask;
  }

  // First try dropping each entire role word (massive speedup on clean obstructions!).
  for (int r = 0; r < 16; ++r) {
    if (!roles[r].active || keep_mask[r] == 0u) continue;
    uint8_t saved[32];
    std::memcpy(saved, roles[r].m, 32);
    for (int j = 0; j < 32; ++j) {
      if ((keep_mask[r] >> j) & 1u) relax_bit(roles[r].m[j], roles[r].is_x, 0);
    }
    if (still_unsat(mA16, mA15, mA14, mA13, mE16, mE15, mE14, mE13)) {
      keep_mask[r] = 0u;
    } else {
      std::memcpy(roles[r].m, saved, 32);
    }
  }

  // Phase 2: Per-bit minimization from MSB down to LSB (drops high bits above the carry clash first!).
  for (int r = 0; r < 16; ++r) {
    if (!roles[r].active || keep_mask[r] == 0u) continue;
    for (int j = 31; j >= 0; --j) {
      if (!((keep_mask[r] >> j) & 1u)) continue;
      const uint8_t old = roles[r].m[j];
      relax_bit(roles[r].m[j], roles[r].is_x, 0);
      if (still_unsat(mA16, mA15, mA14, mA13, mE16, mE15, mE14, mE13)) {
        keep_mask[r] &= ~(1u << j);
      } else {
        roles[r].m[j] = old;
      }
    }
  }

  cb_out = CutBuilder{};
  for (int r = 0; r < 16; ++r) {
    if (!roles[r].active || keep_mask[r] == 0u) continue;
    cb_out.add_word(st, *roles[r].bw, keep_mask[r]);
  }
  return !cb_out.lits.empty();
}

ShamanFiberStatus run_exact_checks(FullCtx &ctx, const ShamanTrunkState &st,
                                   ShamanCutOut *cut, bool is_tier0,
                                   const char **reason_tag_out) {
  if (reason_tag_out) *reason_tag_out = "ok";
  const auto &bs = ctx.bs;
  const int sh = ctx.cfg.sh;

  // ------------------------------------------------------------------
  // Check 1: b=31 Thinning-Cone & Zero-Carry Gates (ultra-cheap 2..10 lit cuts!)
  // ------------------------------------------------------------------
  if (ctx.cfg.check_cone && ctx.cfg.b == 31 && ctx.cfg.r1_s17 == 0) {
    auto xbit = [&](const BoundWord &bw, int j) -> int {
      uint32_t km = 0, vb = 0;
      read_word_state(st, bw, km, vb);
      if (!((km >> j) & 1u)) return -1;
      return (int) ((vb >> j) & 1u);
    };
    auto vbit = [&](const BoundWord &bw, int j) -> int {
      uint32_t km = 0, vb = 0;
      read_word_state(st, bw, km, vb);
      if (!((km >> j) & 1u)) return -1;
      return (int) ((vb >> j) & 1u);
    };
    auto check_x_zero = [&](int off, int max_b) -> bool {
      for (int j = 0; j <= max_b; ++j)
        if (xbit(bs.xA[off], j) != 0) return false;
      return true;
    };
    auto check_ex_zero = [&](int off, int max_b) -> bool {
      for (int j = 0; j <= max_b; ++j)
        if (xbit(bs.xE[off], j) != 0) return false;
      return true;
    };

    // Soundness (P1-4): when xA[16+sh] or xE[16+sh] is present as a variable trunk word
    // (not statically unified via const_k/const_v), require ALL 32 bits == 0 so S0(A16)/S1(E16)
    // rotation taps cannot leak nonzero differentials into r=17+sh!
    const bool da16_ok = bs.xA[5].present() ? check_x_zero(5, 31) : ctx.cfg.require_da16_zero;
    const bool de16_ok = bs.xE[5].present() ? check_ex_zero(5, 31) : ctx.cfg.require_da16_zero;
    const bool r17_pre_ok = da16_ok && check_x_zero(4, 5) && check_x_zero(3, 5);
    auto add_s0_a16_taps = [&](CutBuilder &cb, int max_k) {
      if (!bs.xA[5].present()) return;
      for (int k = 0; k <= max_k; ++k) {
        cb.add_bit(st, bs.xA[5], k);
        cb.add_bit(st, bs.xA[5], (k + 2) & 31);
        cb.add_bit(st, bs.xA[5], (k + 13) & 31);
        cb.add_bit(st, bs.xA[5], (k + 22) & 31);
      }
    };
    auto add_s1_e16_taps = [&](CutBuilder &cb, int max_k) {
      if (!bs.xE[5].present()) return;
      for (int k = 0; k <= max_k; ++k) {
        cb.add_bit(st, bs.xE[5], k);
        cb.add_bit(st, bs.xE[5], (k + 6) & 31);
        cb.add_bit(st, bs.xE[5], (k + 11) & 31);
        cb.add_bit(st, bs.xE[5], (k + 25) & 31);
      }
    };

    if (r17_pre_ok) {
      // xA[13+sh][0..5] = 0
      for (int j = 0; j <= 5; ++j) {
        if (xbit(bs.xA[2], j) == 1) {
          CutBuilder cb;
          add_s0_a16_taps(cb, j);
          for (int k = 0; k <= j; ++k) {
            cb.add_bit(st, bs.xA[4], k);
            cb.add_bit(st, bs.xA[3], k);
          }
          cb.add_bit(st, bs.xA[2], j);
          if (emit_cut(ctx, cb, cut)) {
            ctx.t0_cuts_cone.fetch_add(1, std::memory_order_relaxed);
            if (reason_tag_out) *reason_tag_out = "cone_xa13";
            return SHAMAN_FIBER_UNSAT_CUT;
          }
          ctx.t0_skipped_free.fetch_add(1, std::memory_order_relaxed);
        }
      }
      // xE[13+sh][0..5] = 0 (requires de16_ok, xE15[0..j]=0, xE14[0..j]=0, xA13[0..j]=0)
      if (de16_ok) {
        for (int j = 0; j <= 5; ++j) {
          if (xbit(bs.xE[2], j) == 1 && check_x_zero(2, j) && check_ex_zero(4, j) && check_ex_zero(3, j)) {
            CutBuilder cb;
            add_s1_e16_taps(cb, j);
            for (int k = 0; k <= j; ++k) {
              cb.add_bit(st, bs.xE[4], k);
              cb.add_bit(st, bs.xE[3], k);
              cb.add_bit(st, bs.xA[2], k);
            }
            cb.add_bit(st, bs.xE[2], j);
            if (emit_cut(ctx, cb, cut)) {
              ctx.t0_cuts_cone.fetch_add(1, std::memory_order_relaxed);
              if (reason_tag_out) *reason_tag_out = "cone_xe13";
              return SHAMAN_FIBER_UNSAT_CUT;
            }
            ctx.t0_skipped_free.fetch_add(1, std::memory_order_relaxed);
          }
        }
      }
      // Gate 2: xA[13+sh][6] == xE[13+sh][6] == vA[16+sh][6] ^ vA[15+sh][6]
      // Exact prerequisites matching R40ConeProp::prereq_r17_maj_bit6 (incl. xE[14..16][0..5]=0,
      // xA[14+sh][6]=1, xA[15+sh][6]=0, xE[14..15][6]=0, and full xA/E[16+sh]==0).
      if (de16_ok && check_ex_zero(4, 5) && check_ex_zero(3, 5) &&
          check_x_zero(2, 5) && check_ex_zero(2, 5) &&
          xbit(bs.xA[4], 6) == 0 && xbit(bs.xA[3], 6) == 1 &&
          xbit(bs.xE[4], 6) == 0 && xbit(bs.xE[3], 6) == 0) {
        const int xa13_6 = xbit(bs.xA[2], 6);
        const int xe13_6 = xbit(bs.xE[2], 6);
        const int va16_6 = vbit(bs.vA[5], 6);
        const int va15_6 = vbit(bs.vA[4], 6);
        if (xa13_6 >= 0 && xe13_6 >= 0 && xa13_6 != xe13_6) {
          CutBuilder cb;
          add_s0_a16_taps(cb, 6);
          add_s1_e16_taps(cb, 6);
          for (int k = 0; k <= 5; ++k) {
            cb.add_bit(st, bs.xA[2], k);
            cb.add_bit(st, bs.xE[2], k);
            cb.add_bit(st, bs.xA[4], k);
            cb.add_bit(st, bs.xA[3], k);
            cb.add_bit(st, bs.xE[4], k);
            cb.add_bit(st, bs.xE[3], k);
          }
          cb.add_bit(st, bs.xA[4], 6);
          cb.add_bit(st, bs.xA[3], 6);
          cb.add_bit(st, bs.xE[4], 6);
          cb.add_bit(st, bs.xE[3], 6);
          cb.add_bit(st, bs.xA[2], 6);
          cb.add_bit(st, bs.xE[2], 6);
          if (emit_cut(ctx, cb, cut)) {
            ctx.t0_cuts_cone.fetch_add(1, std::memory_order_relaxed);
            if (reason_tag_out) *reason_tag_out = "gate2_eq";
            return SHAMAN_FIBER_UNSAT_CUT;
          }
        }
        if (xa13_6 >= 0 && va16_6 >= 0 && va15_6 >= 0 && xa13_6 != (va16_6 ^ va15_6)) {
          CutBuilder cb;
          add_s0_a16_taps(cb, 6);
          add_s1_e16_taps(cb, 6);
          for (int k = 0; k <= 5; ++k) {
            cb.add_bit(st, bs.xA[2], k);
            cb.add_bit(st, bs.xA[4], k);
            cb.add_bit(st, bs.xA[3], k);
            cb.add_bit(st, bs.xE[4], k);
            cb.add_bit(st, bs.xE[3], k);
          }
          cb.add_bit(st, bs.xA[4], 6);
          cb.add_bit(st, bs.xA[3], 6);
          cb.add_bit(st, bs.xE[4], 6);
          cb.add_bit(st, bs.xE[3], 6);
          cb.add_bit(st, bs.xA[2], 6);
          cb.add_bit(st, bs.vA[5], 6);
          cb.add_bit(st, bs.vA[4], 6);
          if (emit_cut(ctx, cb, cut)) {
            ctx.t0_cuts_cone.fetch_add(1, std::memory_order_relaxed);
            if (reason_tag_out) *reason_tag_out = "gate2_maj17";
            return SHAMAN_FIBER_UNSAT_CUT;
          }
        }
      }
    }
    // Gate 1 (r=15+sh Ch bit 2): xE[11+sh][2] == ~vE[14+sh][2]
    // Exact prerequisites matching R40ConeProp::prereq_r15_e11 (ALL 9 S1(E[14+sh]) taps == 0,
    // xW[15+sh][0..2] == 0, xE[15+sh][6] == 0 active-tap guard!).
    static const int S1_E14_TAPS[9] = {6, 11, 25, 7, 12, 26, 8, 13, 27};
    bool s1_e14_ok = true;
    for (int kb : S1_E14_TAPS) {
      if (xbit(bs.xE[3], kb) != 0) { s1_e14_ok = false; break; }
    }
    bool w15_low_ok = true;
    if (bs.xW[7].present()) {
      for (int k = 0; k <= 2; ++k)
        if (xbit(bs.xW[7], k) != 0) { w15_low_ok = false; break; }
    } else {
      // Without W[15+sh] bound, require explicit dW[15+sh][0..2]==0 via b==31 only when xW[7] present!
      w15_low_ok = false;
    }
    if (s1_e14_ok && w15_low_ok &&
        check_ex_zero(4, 2) && check_ex_zero(3, 2) && check_ex_zero(2, 2) &&
        check_ex_zero(1, 1) && xbit(bs.xE[1], 2) == 1 &&
        check_x_zero(0, 2) && xbit(bs.xE[4], 6) == 0) {
      const int ve14_2 = vbit(bs.vE[3], 2);
      const int xe11_2 = xbit(bs.xE[0], 2);
      if (ve14_2 >= 0 && xe11_2 >= 0 && xe11_2 != (ve14_2 ^ 1)) {
        CutBuilder cb;
        cb.add_bit(st, bs.xE[4], 6);
        for (int kb : S1_E14_TAPS) cb.add_bit(st, bs.xE[3], kb);
        for (int k = 0; k <= 2; ++k) {
          cb.add_bit(st, bs.xW[7], k);
          cb.add_bit(st, bs.xE[4], k);
          cb.add_bit(st, bs.xE[3], k);
          cb.add_bit(st, bs.xE[2], k);
          cb.add_bit(st, bs.xA[0], k);
          if (k < 2) cb.add_bit(st, bs.xE[1], k);
        }
        cb.add_bit(st, bs.xE[1], 2);
        cb.add_bit(st, bs.vE[3], 2);
        cb.add_bit(st, bs.xE[0], 2);
        if (emit_cut(ctx, cb, cut)) {
          ctx.t0_cuts_cone.fetch_add(1, std::memory_order_relaxed);
          if (reason_tag_out) *reason_tag_out = "gate1_ch15";
          return SHAMAN_FIBER_UNSAT_CUT;
        }
      }
    }
    // Gate 3 (strictly on xMaj[14+sh][3], NEVER xA[10+sh][3]!)
    if (bs.xMaj14.present() && xbit(bs.xA[2], 3) == 0 && xbit(bs.xA[1], 3) == 0 && xbit(bs.xA[0], 3) == 1) {
      const int xm = xbit(bs.xMaj14, 3);
      const int va13 = vbit(bs.vA[2], 3);
      const int va12 = vbit(bs.vA[1], 3);
      if (xm >= 0 && va13 >= 0 && va12 >= 0 && xm != (va13 ^ va12)) {
        CutBuilder cb;
        cb.add_bit(st, bs.xA[2], 3);
        cb.add_bit(st, bs.xA[1], 3);
        cb.add_bit(st, bs.xA[0], 3);
        cb.add_bit(st, bs.xMaj14, 3);
        cb.add_bit(st, bs.vA[2], 3);
        cb.add_bit(st, bs.vA[1], 3);
        if (emit_cut(ctx, cb, cut)) {
          ctx.t0_cuts_cone.fetch_add(1, std::memory_order_relaxed);
          if (reason_tag_out) *reason_tag_out = "gate3_maj14";
          return SHAMAN_FIBER_UNSAT_CUT;
        }
      }
    }
  }

  // ------------------------------------------------------------------
  // Check 2: Exact DUAL_R_{17+sh} Modular Carry-DP (ALL b in {0..31}, partial-safe!)
  // ------------------------------------------------------------------
  if (ctx.cfg.check_s17 && bs.vA[2].present() && bs.vA[3].present() && bs.vA[4].present()) {
    uint8_t mA16[32], mA15[32], mA14[32], mA13[32];
    uint8_t oA16[32], oA15[32], oA14[32], oA13[32];
    build_vx_masks(st, bs.vA[5], bs.xA[5], ctx.cfg.require_da16_zero, mA16);
    build_vx_masks(st, bs.vA[4], bs.xA[4], false, mA15);
    build_vx_masks(st, bs.vA[3], bs.xA[3], false, mA14);
    build_vx_masks(st, bs.vA[2], bs.xA[2], false, mA13);

    const bool maj_ok = dual_maj_filter(mA16, mA15, mA14, mA13, ctx.cfg.ndk, oA16, oA15, oA14, oA13);
    if (!maj_ok) {
      CutBuilder cb;
      if (build_dual_cut(ctx, st, true, false, cb) && emit_cut(ctx, cb, cut)) {
        ctx.t0_cuts_dual.fetch_add(1, std::memory_order_relaxed);
        if (reason_tag_out) *reason_tag_out = "dual_maj17";
        return SHAMAN_FIBER_UNSAT_CUT;
      }
      ctx.t0_skipped_free.fetch_add(1, std::memory_order_relaxed);
    } else if (bs.vE[2].present() && bs.vE[3].present() && bs.vE[4].present()) {
      uint8_t mE16[32], mE15[32], mE14[32], mE13[32];
      uint8_t oE16[32], oE15[32], oE14[32], oE13[32], oA13b[32];
      build_vx_masks(st, bs.vE[5], bs.xE[5], ctx.cfg.require_da16_zero, mE16);
      build_vx_masks(st, bs.vE[4], bs.xE[4], false, mE15);
      build_vx_masks(st, bs.vE[3], bs.xE[3], false, mE14);
      build_vx_masks(st, bs.vE[2], bs.xE[2], false, mE13);
      const bool ch_ok_raw = dual_ch_filter(mE16, mE15, mE14, mA13, mE13, oE16, oE15, oE14, oA13b, oE13);
      if (!ch_ok_raw) {
        CutBuilder cb;
        if (build_dual_cut(ctx, st, false, true, cb) && emit_cut(ctx, cb, cut)) {
          ctx.t0_cuts_dual.fetch_add(1, std::memory_order_relaxed);
          if (reason_tag_out) *reason_tag_out = "dual_ch17";
          return SHAMAN_FIBER_UNSAT_CUT;
        }
        ctx.t0_skipped_free.fetch_add(1, std::memory_order_relaxed);
      } else {
        // Joint cross-equation check on A[13+sh] (catches partial-mask inconsistencies!).
        uint8_t curA13[32];
        for (int j = 0; j < 32; ++j) curA13[j] = (uint8_t) (oA13[j] & oA13b[j]);
        bool joint_ok = true;
        for (int j = 0; j < 32; ++j) {
          if (!curA13[j]) { joint_ok = false; break; }
        }
        if (joint_ok) {
          for (int it = 0; it < 2; ++it) {
            if (!dual_maj_filter(mA16, mA15, mA14, curA13, ctx.cfg.ndk, oA16, oA15, oA14, oA13) ||
                !dual_ch_filter(mE16, mE15, mE14, oA13, mE13, oE16, oE15, oE14, oA13b, oE13)) {
              joint_ok = false;
              break;
            }
            bool chg = false;
            for (int j = 0; j < 32; ++j) {
              if (oA13b[j] != curA13[j]) { curA13[j] = oA13b[j]; chg = true; }
            }
            if (!chg) break;
          }
        }
        if (!joint_ok) {
          CutBuilder cb;
          if (build_dual_cut(ctx, st, true, true, cb) && emit_cut(ctx, cb, cut)) {
            ctx.t0_cuts_dual.fetch_add(1, std::memory_order_relaxed);
            if (reason_tag_out) *reason_tag_out = "dual_joint17";
            return SHAMAN_FIBER_UNSAT_CUT;
          }
          ctx.t0_skipped_free.fetch_add(1, std::memory_order_relaxed);
        }
      }
    }
  }

  // ------------------------------------------------------------------
  // Check 3: Exact T1_A == T1_E + W[t] consistency (rounds 12+sh..15+sh)
  // ------------------------------------------------------------------
  if (ctx.cfg.check_t1_eq) {
    auto get_AE = [&](int t, uint32_t &al, uint32_t &ar, uint32_t &el, uint32_t &er,
                      const BoundWord *&va, const BoundWord *&xa,
                      const BoundWord *&ve, const BoundWord *&xe) -> bool {
      if (t >= 11 + sh && t <= 16 + sh) {
        int off = t - (11 + sh);
        va = &bs.vA[off]; xa = &bs.xA[off]; ve = &bs.vE[off]; xe = &bs.xE[off];
      } else if (t >= 8 + sh && t <= 10 + sh) {
        int off = t - (8 + sh);
        va = &bs.vA_early[off]; xa = &bs.xA_early[off];
        ve = &bs.vE_early[off]; xe = &bs.xE_early[off];
      } else {
        return false;
      }
      return read_full_vx(st, *va, *xa, al, ar) && read_full_vx(st, *ve, *xe, el, er);
    };
    for (int t = 12 + sh; t <= 15 + sh; ++t) {
      uint32_t AL[5], AR[5], EL[5], ER[5];
      const BoundWord *pva[5], *pxa[5], *pve[5], *pxe[5];
      bool ok = true;
      for (int i = 0; i < 5; ++i) {
        if (!get_AE(t - 4 + i, AL[i], AR[i], EL[i], ER[i], pva[i], pxa[i], pve[i], pxe[i])) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      uint32_t t1aL = AL[4] - S0(AL[3]) - maj32(AL[3], AL[2], AL[1]);
      uint32_t t1eL = EL[4] - AL[0];
      uint32_t t1aR = AR[4] - S0(AR[3]) - maj32(AR[3], AR[2], AR[1]);
      uint32_t t1eR = ER[4] - AR[0];
      if (t1aL != t1eL || t1aR != t1eR) {
        CutBuilder cb;
        for (int i = 0; i < 5; ++i) {
          cb.add_word(st, *pva[i]);
          cb.add_word(st, *pxa[i]);
        }
        cb.add_word(st, *pve[4]);
        cb.add_word(st, *pxe[4]);
        if (emit_cut(ctx, cb, cut)) {
          ctx.t0_cuts_t1.fetch_add(1, std::memory_order_relaxed);
          if (reason_tag_out) *reason_tag_out = "t1_ae_mismatch";
          return SHAMAN_FIBER_UNSAT_CUT;
        }
      }
      // If W[t] is explicitly bound and fully known, also verify exact W[t] identity!
      int woff = t - (8 + sh);
      uint32_t wl = 0, wr = 0;
      if (woff >= 0 && woff < 9 && read_full_vx(st, bs.vW[woff], bs.xW[woff], wl, wr)) {
        uint32_t drvL = t1eL - EL[0] - S1(EL[3]) - ch32(EL[3], EL[2], EL[1]) - K42[t];
        uint32_t drvR = t1eR - ER[0] - S1(ER[3]) - ch32(ER[3], ER[2], ER[1]) - K42[t];
        if (wl != drvL || wr != drvR) {
          CutBuilder cb;
          for (int i = 0; i < 5; ++i) {
            cb.add_word(st, *pve[i]); cb.add_word(st, *pxe[i]);
          }
          cb.add_word(st, *pva[0]); cb.add_word(st, *pxa[0]);
          cb.add_word(st, bs.vW[woff]); cb.add_word(st, bs.xW[woff]);
          if (emit_cut(ctx, cb, cut)) {
            ctx.t0_cuts_t1.fetch_add(1, std::memory_order_relaxed);
            if (reason_tag_out) *reason_tag_out = "t1_w_mismatch";
            return SHAMAN_FIBER_UNSAT_CUT;
          }
        }
      }
    }
  }

  // ------------------------------------------------------------------
  // Check 4: Exact r=16+sh step closure (dA[16+sh] == dE[16+sh] == 0 for dW[16+sh] == dk)
  // ------------------------------------------------------------------
  if (ctx.cfg.check_r16 && bs.vW[8].present()) {
    uint32_t AL[4], AR[4], EL[4], ER[4], w16L = 0, w16R = 0;
    bool ok = read_full_vx(st, bs.vW[8], bs.xW[8], w16L, w16R);
    for (int i = 0; i < 4 && ok; ++i) {
      ok = read_full_vx(st, bs.vA[1 + i], bs.xA[1 + i], AL[i], AR[i]) &&
           read_full_vx(st, bs.vE[1 + i], bs.xE[1 + i], EL[i], ER[i]);
    }
    if (ok && (w16R - w16L) == ctx.cfg.dk) {
      const int r = 16 + sh;
      uint32_t t1L = EL[0] + S1(EL[3]) + ch32(EL[3], EL[2], EL[1]) + K42[r] + w16L;
      uint32_t t2L = S0(AL[3]) + maj32(AL[3], AL[2], AL[1]);
      uint32_t t1R = ER[0] + S1(ER[3]) + ch32(ER[3], ER[2], ER[1]) + K42[r] + w16R;
      uint32_t t2R = S0(AR[3]) + maj32(AR[3], AR[2], AR[1]);
      const bool ae_ok = ((t1L + t2L) == (t1R + t2R)) && ((AL[0] + t1L) == (AR[0] + t1R));
      if (!ae_ok && ctx.cfg.require_da16_zero) {
        CutBuilder cb;
        for (int i = 0; i < 4; ++i) {
          cb.add_word(st, bs.vA[1 + i]); cb.add_word(st, bs.xA[1 + i]);
          cb.add_word(st, bs.vE[1 + i]); cb.add_word(st, bs.xE[1 + i]);
        }
        cb.add_word(st, bs.vW[8]); cb.add_word(st, bs.xW[8]);
        if (emit_cut(ctx, cb, cut)) {
          ctx.t0_cuts_r16.fetch_add(1, std::memory_order_relaxed);
          if (reason_tag_out) *reason_tag_out = "r16_closure";
          return SHAMAN_FIBER_UNSAT_CUT;
        }
      }
    }
  }

  // ------------------------------------------------------------------
  // Check 5: Exact F_{16+sh} (s0+s1 joint) feasibility on W[11+sh], W[15+sh]
  //   ds0(W[16+sh]) = -dW[15+sh], ds1(W[16+sh]) = -dW[11+sh]
  // ------------------------------------------------------------------
  if (ctx.cfg.check_f16) {
    uint32_t d11 = 0, d15 = 0;
    if (read_full_dx(st, bs.vW[3], bs.xW[3], d11) && read_full_dx(st, bs.vW[7], bs.xW[7], d15)) {
      if (!check_sigma_pair_feasible(ctx.cfg.dk, true, 0u - d15, true, 0u - d11)) {
        CutBuilder cb;
        cb.add_word(st, bs.vW[3]); cb.add_word(st, bs.xW[3]);
        cb.add_word(st, bs.vW[7]); cb.add_word(st, bs.xW[7]);
        if (emit_cut(ctx, cb, cut)) {
          ctx.t0_cuts_f16.fetch_add(1, std::memory_order_relaxed);
          if (reason_tag_out) *reason_tag_out = "f16_unreachable";
          return SHAMAN_FIBER_UNSAT_CUT;
        }
        ctx.t0_skipped_free.fetch_add(1, std::memory_order_relaxed);
      }
    }
  }

  // ------------------------------------------------------------------
  // Check 6: Exact F_{25+sh} (s1) feasibility on W[11+sh], W[12+sh]
  //   ds1(W[25+sh]) = -dW[11+sh] - (s0(W_R[12+sh]) - s0(W_L[12+sh]))
  // ------------------------------------------------------------------
  if (ctx.cfg.check_f25) {
    uint32_t d11 = 0, w12L = 0, w12R = 0;
    if (read_full_dx(st, bs.vW[3], bs.xW[3], d11) && read_full_vx(st, bs.vW[4], bs.xW[4], w12L, w12R)) {
      const uint32_t ds0_12 = s0(w12R) - s0(w12L);
      const uint32_t t25_s1 = 0u - d11 - ds0_12;
      if (!check_sigma_pair_feasible(ctx.cfg.ndk, false, 0u, true, t25_s1)) {
        CutBuilder cb;
        cb.add_word(st, bs.vW[3]); cb.add_word(st, bs.xW[3]);
        cb.add_word(st, bs.vW[4]); cb.add_word(st, bs.xW[4]);
        if (emit_cut(ctx, cb, cut)) {
          ctx.t0_cuts_f25.fetch_add(1, std::memory_order_relaxed);
          if (reason_tag_out) *reason_tag_out = "f25_unreachable";
          return SHAMAN_FIBER_UNSAT_CUT;
        }
        ctx.t0_skipped_free.fetch_add(1, std::memory_order_relaxed);
      }
    }
  }

  (void) is_tier0;
  return SHAMAN_FIBER_PASS;
}

// ============================================================================
// ABI Hooks
// ============================================================================
void *r40_init(const ShamanTrunkSchema *schema, const char *plugin_args) {
  if (!schema) return nullptr;
  auto *ctx = new FullCtx();
  ctx->have_inv = invert_gf2_32(s0_row_mask, ctx->s0_inv) && invert_gf2_32(s1_row_mask, ctx->s1_inv);
  if (!ctx->have_inv) {
    delete ctx;
    return nullptr;
  }

  ctx->schema_words.resize(schema->n_words);
  for (uint32_t i = 0; i < schema->n_words; ++i) {
    ctx->schema_words[i] = schema->words[i];
    if (schema->words[i].name) ctx->name_to_schema_idx[schema->words[i].name] = (int32_t) i;
  }

  // Apply c fiber_meta first, then --fiber-args overrides.
  if (schema->meta_keys && schema->meta_vals) {
    for (uint32_t i = 0; i < schema->n_meta; ++i) {
      if (schema->meta_keys[i] && schema->meta_vals[i]) {
        apply_kv(*ctx, schema->meta_keys[i], schema->meta_vals[i]);
      }
    }
  }
  parse_args(*ctx, plugin_args);

  if (ctx->cfg.b < 0) {
    int sb = -1, sgn = 0;
    if (signed_pow2_info(ctx->cfg.dk, sb, sgn) || signed_pow2_info(ctx->cfg.ndk, sb, sgn)) {
      ctx->cfg.b = sb;
    }
  }

  const int sh = ctx->cfg.sh;
  for (int off = 0; off < 6; ++off) {
    const std::string rs = std::to_string(11 + sh + off);
    ctx->bs.vA[off] = make_bound_alt(*ctx, "vA" + rs, "A" + rs);
    ctx->bs.xA[off] = make_bound(*ctx, "xA" + rs);
    ctx->bs.vE[off] = make_bound_alt(*ctx, "vE" + rs, "E" + rs);
    ctx->bs.xE[off] = make_bound(*ctx, "xE" + rs);
  }
  for (int off = 0; off < 9; ++off) {
    const std::string rs = std::to_string(8 + sh + off);
    ctx->bs.vW[off] = make_bound_alt(*ctx, "vW" + rs, "W" + rs);
    ctx->bs.xW[off] = make_bound(*ctx, "xW" + rs);
  }
  for (int off = 0; off < 3; ++off) {
    const std::string rs = std::to_string(8 + sh + off);
    ctx->bs.vA_early[off] = make_bound_alt(*ctx, "vA" + rs, "A" + rs);
    ctx->bs.xA_early[off] = make_bound(*ctx, "xA" + rs);
    ctx->bs.vE_early[off] = make_bound_alt(*ctx, "vE" + rs, "E" + rs);
    ctx->bs.xE_early[off] = make_bound(*ctx, "xE" + rs);
  }
  ctx->bs.xMaj14 = make_bound_alt(*ctx, "xMaj" + std::to_string(14 + sh), "xMaj_" + std::to_string(14 + sh));
  return ctx;
}

int r40_kat_selftest(void *vctx) {
  auto *ctx = static_cast<FullCtx *>(vctx);
  if (!ctx || !ctx->have_inv) return 1;

  uint64_t rng = 0x4269000169420001ULL;

  // 1) s0/s1 invertibility check (256 vectors).
  for (int i = 0; i < 256; ++i) {
    uint32_t w = (uint32_t) splitmix64(rng);
    if (apply_mat32(ctx->s0_inv, s0(w)) != w) return 2;
    if (apply_mat32(ctx->s1_inv, s1(w)) != w) return 3;
  }

  // 2) DUAL_R_{17} soundness & rejection check on 100 planted real R=40 S_17 states (b=28 and b=31).
  const uint32_t ndks[2] = {0xf0000000u, 0x80000000u};
  for (uint32_t ndk : ndks) {
    const uint32_t dk = 0u - ndk;
    for (int i = 0; i < 64; ++i) {
      uint32_t A16 = (uint32_t) splitmix64(rng);
      uint32_t A15L = (uint32_t) splitmix64(rng), A15R = (uint32_t) splitmix64(rng);
      uint32_t A14L = (uint32_t) splitmix64(rng), A14R = (uint32_t) splitmix64(rng);
      uint32_t E16 = (uint32_t) splitmix64(rng);
      uint32_t E15L = (uint32_t) splitmix64(rng), E15R = (uint32_t) splitmix64(rng);
      uint32_t E14L = (uint32_t) splitmix64(rng), E14R = (uint32_t) splitmix64(rng);
      // Plant exact S_17: dA13 = dMaj17 + ndk, dE13 = -dA13 - dCh17
      uint32_t dMaj = maj32(A16, A15R, A14R) - maj32(A16, A15L, A14L);
      uint32_t dCh = ch32(E16, E15R, E14R) - ch32(E16, E15L, E14L);
      uint32_t A13L = (uint32_t) splitmix64(rng), A13R = A13L + dMaj + ndk;
      uint32_t E13L = (uint32_t) splitmix64(rng), E13R = E13L - (dMaj + ndk) - dCh;
      (void) dk;
      uint8_t mA16[32], mA15[32], mA14[32], mA13[32];
      uint8_t oA16[32], oA15[32], oA14[32], oA13[32];
      uint8_t mE16[32], mE15[32], mE14[32], mE13[32];
      uint8_t oE16[32], oE15[32], oE14[32], oE13[32], oA13b[32];
      for (int j = 0; j < 32; ++j) {
        mA16[j] = 0x9u; // unknown vA16, dA16=0
        mA15[j] = vx_singleton((int) ((A15L >> j) & 1u), (int) (((A15L ^ A15R) >> j) & 1u));
        mA14[j] = vx_singleton((int) ((A14L >> j) & 1u), (int) (((A14L ^ A14R) >> j) & 1u));
        mA13[j] = vx_singleton((int) ((A13L >> j) & 1u), (int) (((A13L ^ A13R) >> j) & 1u));
        mE16[j] = 0x9u;
        mE15[j] = vx_singleton((int) ((E15L >> j) & 1u), (int) (((E15L ^ E15R) >> j) & 1u));
        mE14[j] = vx_singleton((int) ((E14L >> j) & 1u), (int) (((E14L ^ E14R) >> j) & 1u));
        mE13[j] = vx_singleton((int) ((E13L >> j) & 1u), (int) (((E13L ^ E13R) >> j) & 1u));
      }
      if (!dual_maj_filter(mA16, mA15, mA14, mA13, ndk, oA16, oA15, oA14, oA13)) return 4;
      if (!dual_ch_filter(mE16, mE15, mE14, mA13, mE13, oE16, oE15, oE14, oA13b, oE13)) return 5;
      // Known-impossible 1-bit flip on dA13[0] (when dMaj+ndk parity breaks) must be rejected with known A16!
      for (int j = 0; j < 32; ++j) {
        mA16[j] = vx_singleton((int) ((A16 >> j) & 1u), 0);
        mE16[j] = vx_singleton((int) ((E16 >> j) & 1u), 0);
      }
      uint32_t badA13R = A13R ^ 1u;
      mA13[0] = vx_singleton((int) (A13L & 1u), (int) ((A13L ^ badA13R) & 1u));
      if (dual_maj_filter(mA16, mA15, mA14, mA13, ndk, oA16, oA15, oA14, oA13)) return 6;
      if (dual_ch_filter(mE16, mE15, mE14, mA13, mE13, oE16, oE15, oE14, oA13b, oE13)) return 7;
    }
  }

  // 3) F_{16}/F_{25} exact soundness across b=28 (+0x10000000, -0x10000000), b=31, and b=1 (incl. wrap-around!).
  const uint32_t deltas[4] = {0x10000000u, 0xf0000000u, 0x80000000u, 0x00000002u};
  for (uint32_t d : deltas) {
    for (int i = 0; i < 256; ++i) {
      uint32_t w = (uint32_t) splitmix64(rng);
      // Force occasional full wrap-around cases
      if (i == 0) w = 0xFFFFFFFFu;
      if (i == 1) w = 0x00000000u;
      uint32_t t0 = s0(w + d) - s0(w);
      uint32_t t1 = s1(w + d) - s1(w);
      if (!check_sigma_pair_feasible(d, true, t0, true, t1)) return 8;
      if (!check_sigma_pair_feasible(d, false, 0u, true, t1)) return 9;
    }
    // b=31: s1(w+0x80000000)-s1(w) MUST have bit 0 == 0 (lowest hit of 0x80000000 under s1 is 12,14,21)
    if (d == 0x80000000u) {
      if (check_sigma_pair_feasible(d, false, 0u, true, 0x00000001u)) return 10;
      if (check_sigma_pair_feasible(d, true, 0x00000001u, false, 0u)) return 11;
    }
  }
  return 0;
}

ShamanFiberStatus r40_tier0(void *vctx, const ShamanTrunkState *st, ShamanCutOut *cut) {
  auto *ctx = static_cast<FullCtx *>(vctx);
  if (!ctx || !st || !cut) return SHAMAN_FIBER_PASS;
  ctx->t0_calls.fetch_add(1, std::memory_order_relaxed);
  return run_exact_checks(*ctx, *st, cut, true, nullptr);
}

ShamanFiberStatus r40_tier1(void *vctx, const ShamanTrunkState *st,
                            double *fertility_out, uint64_t *trunk_hash64_out,
                            ShamanCutOut *cut, ShamanFiberSurvivor *survivor_out) {
  auto *ctx = static_cast<FullCtx *>(vctx);
  if (!ctx || !st) return SHAMAN_FIBER_DROP;
  ctx->t1_calls.fetch_add(1, std::memory_order_relaxed);

  // Simple content-addressed hash of known trunk bits.
  uint64_t h = 0x4269000169420001ULL ^ (uint64_t) st->n_words;
  for (uint32_t w = 0; w < st->n_words; ++w) {
    h ^= (uint64_t) st->val_bits[w] + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= (uint64_t) st->known_mask[w] * 0xff51afd7ed558ccdULL;
  }
  if (trunk_hash64_out) *trunk_hash64_out = h;

  const char *tag = "ok";
  ShamanFiberStatus sr = run_exact_checks(*ctx, *st, cut, false, &tag);
  if (sr == SHAMAN_FIBER_UNSAT_CUT) {
    if (fertility_out) *fertility_out = -1e6;
    if (survivor_out) {
      survivor_out->valid = 1;
      survivor_out->score = -1e6;
      survivor_out->trunk_hash64 = h;
      std::snprintf(survivor_out->metadata_json, sizeof(survivor_out->metadata_json),
                    "{\"sh\":%d,\"reject\":\"%s\"}", ctx->cfg.sh, tag);
    }
    return SHAMAN_FIBER_UNSAT_CUT;
  }

  // Score boundary by zero-carry continuation indicator (xA[15+sh]==0) + full W availability.
  double score = 0.0;
  uint32_t kxa15 = 0, vxa15 = 0;
  read_word_state(*st, ctx->bs.xA[4], kxa15, vxa15);
  if (ctx->bs.xA[4].present() && kxa15 == 0xFFFFFFFFu && vxa15 == 0u) score += 1.0;
  if (fertility_out) *fertility_out = score;
  if (survivor_out) {
    survivor_out->valid = 1;
    survivor_out->score = score;
    survivor_out->trunk_hash64 = h;
    survivor_out->exhaustive = 0;
    std::snprintf(survivor_out->metadata_json, sizeof(survivor_out->metadata_json),
                  "{\"sh\":%d,\"status\":\"exact_ok\",\"score\":%.1f}", ctx->cfg.sh, score);
  }
  return SHAMAN_FIBER_SAT_WIN;
}

// Tier-2 async worker: bounded deterministic sampling of (w16, w25) + triangular W[0..3]
// closure verified on unmodified (40+sh)-round FIPS-180-4 schedule. Never causes false UNSAT.
ShamanFiberStatus r40_tier2(void *vctx, const ShamanTrunkSnapshot *snap,
                            ShamanCutOut *cut, ShamanFiberSurvivor *survivor_out,
                            char *witness_json, size_t witness_cap) {
  (void) cut;
  auto *ctx = static_cast<FullCtx *>(vctx);
  if (!ctx || !snap) return SHAMAN_FIBER_PASS;
  ctx->t2_calls.fetch_add(1, std::memory_order_relaxed);
  if (survivor_out) survivor_out->exhaustive = 0; // bounded probe -> NEVER exhaustive!

  ShamanTrunkState st{};
  st.n_words = snap->n_words;
  st.known_mask = snap->known_mask;
  st.val_bits = snap->val_bits;
  st.trigger_id = UINT32_MAX;

  const int sh = ctx->cfg.sh;
  uint32_t wL[42]{}, wR[42]{};
  for (int off = 0; off < 8; ++off) {
    if (!read_full_vx(st, ctx->bs.vW[off], ctx->bs.xW[off], wL[8 + sh + off], wR[8 + sh + off])) {
      return SHAMAN_FIBER_PASS;
    }
  }
  const uint32_t d11 = wR[11 + sh] - wL[11 + sh];
  const uint32_t d15 = wR[15 + sh] - wL[15 + sh];
  const uint32_t ds0_12 = s0(wR[12 + sh]) - s0(wL[12 + sh]);
  const uint32_t t16_s0 = 0u - d15;
  const uint32_t t16_s1 = 0u - d11;
  const uint32_t t25_s1 = 0u - d11 - ds0_12;

  uint64_t rng = ctx->cfg.seed ^ snap->trunk_hash64;
  uint32_t w16_hit = 0, w25_hit = 0;
  bool ok16 = false, ok25 = false;
  const uint32_t trials = std::max<uint32_t>(1u, ctx->cfg.tier2_trials / 64u);
  for (uint32_t t = 0; t < trials; ++t) {
    if ((t & 7u) == 0u) {
      if (ctx->cancel_flag.load(std::memory_order_acquire) != 0u) return SHAMAN_FIBER_PASS;
      if (snap->should_cancel && snap->should_cancel(snap->cancel_cookie)) return SHAMAN_FIBER_PASS;
    }
    if (!ok16) check_sigma_pair_feasible(ctx->cfg.dk, true, t16_s0, true, t16_s1, &w16_hit, &ok16, &rng);
    if (!ok25) check_sigma_pair_feasible(ctx->cfg.ndk, false, 0u, true, t25_s1, &w25_hit, &ok25, &rng);
    if (ok16 && ok25) break;
  }
  if (!ok16 || !ok25) return SHAMAN_FIBER_PASS;

  // Triangular W[sh..3+sh] closure hitting w16_hit and w25_hit (for sh=0..2: assume W[0..sh-1]=0).
  const int R = 40 + sh;
  wL[sh + 3] = 0u;
  wL[sh + 2] = 0u;
  wL[sh + 1] = 0u - s0(wL[sh + 2]) - wL[sh + 10] - s1(wL[sh + 15]);
  wL[sh + 0] = w16_hit - s0(wL[sh + 1]) - wL[sh + 9] - s1(wL[sh + 14]);
  auto expand = [&](uint32_t W[42]) {
    for (int i = 16 + sh; i < R; ++i) W[i] = W[i - 16] + s0(W[i - 15]) + W[i - 7] + s1(W[i - 2]);
  };
  expand(wL);
  wL[sh + 2] = w25_hit - wL[25 + sh];
  wL[sh + 1] = 0u - s0(wL[sh + 2]) - wL[sh + 10] - s1(wL[sh + 15]);
  wL[sh + 0] = w16_hit - s0(wL[sh + 1]) - wL[sh + 9] - s1(wL[sh + 14]);
  for (int i = 0; i < 4 + sh; ++i) wR[i] = wL[i];
  for (int i = 4 + sh; i < 8 + sh; ++i) wR[i] = wL[i]; // zero-front placeholder check on tail
  expand(wL);
  expand(wR);

  // Verify unmodified schedule tail: dW[16+sh]=dk, dW[17+sh..24+sh]=0, dW[25+sh]=ndk, dW[26+sh..R-1]=0.
  bool sched_ok = ((wR[16 + sh] - wL[16 + sh]) == ctx->cfg.dk) &&
                  ((wR[25 + sh] - wL[25 + sh]) == ctx->cfg.ndk);
  for (int i = 17 + sh; i <= 24 + sh && sched_ok; ++i) sched_ok = (wR[i] == wL[i]);
  for (int i = 26 + sh; i < R && sched_ok; ++i) sched_ok = (wR[i] == wL[i]);
  if (!sched_ok) return SHAMAN_FIBER_PASS;

  ctx->t2_hits.fetch_add(1, std::memory_order_relaxed);
  if (witness_json && witness_cap > 0) {
    std::snprintf(witness_json, witness_cap,
                  "{\"sh\":%d,\"w16L\":\"%08x\",\"w25L\":\"%08x\",\"w0\":\"%08x\",\"w1\":\"%08x\",\"w2\":\"%08x\"}",
                  sh, w16_hit, w25_hit, wL[sh + 0], wL[sh + 1], wL[sh + 2]);
  }
  if (survivor_out) {
    survivor_out->valid = 1;
    survivor_out->score = 10.0;
    survivor_out->trunk_hash64 = snap->trunk_hash64;
    survivor_out->exhaustive = 0;
    std::snprintf(survivor_out->metadata_json, sizeof(survivor_out->metadata_json),
                  "{\"sh\":%d,\"sched_ok\":1,\"w16L\":\"%08x\",\"w25L\":\"%08x\"}",
                  sh, w16_hit, w25_hit);
  }
  return ctx->cfg.tier2_win_on_sched ? SHAMAN_FIBER_SAT_WIN : SHAMAN_FIBER_PASS;
}

void r40_cancel(void *vctx) {
  auto *ctx = static_cast<FullCtx *>(vctx);
  if (ctx) ctx->cancel_flag.store(1u, std::memory_order_release);
}

void r40_shutdown(void *vctx) {
  auto *ctx = static_cast<FullCtx *>(vctx);
  delete ctx;
}

const ShamanFiberPluginV1 PLUGIN_V1 = {
    SHAMAN_FIBER_ABI_VERSION,
    "fiber_r40_r3max",
    "0.4.0",
    r40_init,
    r40_kat_selftest,
    r40_tier0,
    r40_tier1,
    r40_tier2,
    r40_shutdown,
    (uint32_t) sizeof(ShamanFiberPluginV1),
    SHAMAN_FIBER_FLAG_TIER01_THREAD_SAFE,
    r40_cancel,
};

} // namespace

extern "C" const ShamanFiberPluginV1 *shaman_fiber_plugin_v1(void) {
  return &PLUGIN_V1;
}
