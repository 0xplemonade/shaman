// plugins/fiber_fuse_sfs_mitm.cpp -- Closed-Loop Fiber Oracle Plugin for
// CyberAxe's FUSE-28 (41R), FUSE-29 (42R), and Generalized FUSE-R (43R/44R)
// SHA-256 Semi-Free-Start (SFS) Collision Architecture.
//
// Turns CyberAxe's open-loop "CaDiCaL fixes rounds tp..tp+4 base core; GPU
// stages do the rest" pipeline into a CLOSED-LOOP shaman Fiber Oracle engine:
//   - Tier-0 (<10 us): exact carry-realization pruning on A1[tp+3]
//     ((A1[tp+3] + DK) ^ A1[tp+3] == xE) and Ch-absorption bits on E[tp+2].
//   - Tier-1 (sync inside cb_check_found_model): exact C1..C5 + S1_A
//     (W[kick+6]=0) base-core verification (emitting permanent projected
//     SHAMAN_CUT_ALGEBRAIC cuts on role=cut core words for exact violations!),
//     plus fast Stage-1/Stage-2/Stage-4 backward-cascade fertility scoring
//     (emitting forgettable SHAMAN_CUT_DIVERSITY_KICK kicks for low-fertility
//     cores, or promoting high-fertility cores into Tier-2).
//   - Tier-2 (async worker pool, thread-safe, cooperative cancellation):
//     * In kat_mode=1: runs unmodified FIPS 180-4 SHA-256 (primes-derived K/IV)
//       on the supplied (cv, m1, m2) witness and returns SHAMAN_FIBER_SAT_WIN
//       only if C_R(cv,m1)==C_R(cv,m2), m1!=m2, dS[kick+1..R]==0, and the core
//       matches the CNF trunk assignment bit-identically.
//     * In harvest mode: executes a deep Rao-Blackwellized C99 Stage-1/Stage-2
//       backward-cascade compatibility & Stage-4 W[p] fertility sweep
//       (W[tp+2]->W[tp+1] ds0, W[tp+1]->-dW[tn-1] ds1, W[tn..tn-3] front chain,
//       round tn+2 dA[tn-2]/Ch neck density, W[p+15] Stage-4 tgt_s0_Wp),
//       persists top GPU/Trillium-ready base cores to ledger + export_jsonl,
//       and kicks dead/weak base cores asynchronously back into shaman!
//
// Soundness note:
//   Only mathematically exact C1..C5 / S1_A / Tier-0 carry-realization
//   violations emit SHAMAN_CUT_ALGEBRAIC (is_forgettable=0). All heuristic /
//   sampled fertility drops emit SHAMAN_CUT_DIVERSITY_KICK (is_forgettable=1)
//   with surv->exhaustive = 0, so shaman never claims false UNSAT.
//
// Credits & Attribution:
//   Jeremy Benisek (CyberAxe @Jbenisek) & the HashSmash team / co-op group
//   (Kestrel, Cairn, Axiom, Aurelia, LODESTAR, _geeknik_, zooko, Frosty40,
//    privacymage, Plemonade, Dariia Porechna @dariolina [Yukon submission
//    ef0e26f8-c821-488c-9326-8eaf0b223028], Lamb @lamb356 [Cube-and-Scan async
//    architecture critique]), AIMind (FUSE-27 40R SFS), Li-Liu-Wang (EUROCRYPT
//   2024 39-step SFS), and Mendel-Nad-Schlaeffer (EUROCRYPT 2013 38-step SFS).
#include "shaman_fiber_oracle.h"

#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

namespace {

static inline uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
static inline uint32_t S0_fn(uint32_t x) { return rotr32(x, 2) ^ rotr32(x, 13) ^ rotr32(x, 22); }
static inline uint32_t S1_fn(uint32_t x) { return rotr32(x, 6) ^ rotr32(x, 11) ^ rotr32(x, 25); }
static inline uint32_t s0_fn(uint32_t x) { return rotr32(x, 7) ^ rotr32(x, 18) ^ (x >> 3); }
static inline uint32_t s1_fn(uint32_t x) { return rotr32(x, 17) ^ rotr32(x, 19) ^ (x >> 10); }
static inline uint32_t Ch_fn(uint32_t e, uint32_t f, uint32_t g) { return (e & f) ^ (~e & g); }
static inline uint32_t Maj_fn(uint32_t a, uint32_t b, uint32_t c) { return (a & b) ^ (a & c) ^ (b & c); }

static inline uint64_t splitmix64(uint64_t &x) {
  uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

// Pure ISO C++17 (no __uint128_t) helper checking whether mid^3 <= p * 2^96.
// For p <= 311, p * 2^96 < 2^105, so mid < 2^35.
static bool cube_le_p_shl96(uint64_t mid, uint64_t p) {
  // Compute mid^2 <= 2^70 as (hi, lo) in base 2^64.
  uint64_t a0 = mid & 0xFFFFFFFFULL, a1 = mid >> 32;
  uint64_t p00 = a0 * a0;
  uint64_t p01 = a0 * a1;
  uint64_t p11 = a1 * a1;
  uint64_t lo = p00 + (p01 << 33);
  uint64_t c0 = (lo < p00) ? 1ULL : 0ULL;
  uint64_t hi = p11 + (p01 >> 31) + c0; // mid^2 = hi * 2^64 + lo, hi < 2^6

  // Multiply (hi * 2^64 + lo) * mid = b2 * 2^128 + b1 * 2^64 + b0 (only b0, b1, b2 matter).
  // Split lo into lo0, lo1 (32-bit limbs) and mid into a0, a1.
  uint64_t lo0 = lo & 0xFFFFFFFFULL, lo1 = lo >> 32;
  uint64_t t00 = lo0 * a0;
  uint64_t t01 = lo0 * a1;
  uint64_t t10 = lo1 * a0;
  uint64_t t11 = lo1 * a1;
  uint64_t mid_sum = t01 + t10;
  uint64_t mid_c = (mid_sum < t01) ? (1ULL << 32) : 0ULL;
  uint64_t w0 = t00 + (mid_sum << 32);
  uint64_t w0c = (w0 < t00) ? 1ULL : 0ULL;
  uint64_t w1 = t11 + (mid_sum >> 32) + mid_c + w0c;
  uint64_t hi_lo = hi * a0;
  uint64_t hi_a1 = hi * a1; // hi < 64, a1 < 16 => hi_a1 < 1024
  uint64_t w1_add = w1 + hi_lo;
  uint64_t w1c = (w1_add < w1) ? 1ULL : 0ULL;
  uint64_t hi_a1_lo = hi_a1 << 32;
  uint64_t w1_final = w1_add + hi_a1_lo;
  uint64_t w1c2 = (w1_final < w1_add) ? 1ULL : 0ULL;
  uint64_t w2 = (hi_a1 >> 32) + w1c + w1c2; // total = w2 * 2^128 + w1_final * 2^64 + w0

  // Compare against p * 2^96 = (p << 32) * 2^64 + 0.
  if (w2 != 0ULL) return false;
  uint64_t rhs1 = p << 32;
  if (w1_final < rhs1) return true;
  if (w1_final > rhs1) return false;
  return w0 == 0ULL;
}

static bool sq_le_p_shl64(uint64_t mid, uint64_t p) {
  uint64_t a0 = mid & 0xFFFFFFFFULL, a1 = mid >> 32;
  uint64_t p00 = a0 * a0;
  uint64_t p01 = a0 * a1;
  uint64_t p11 = a1 * a1;
  uint64_t lo = p00 + (p01 << 33);
  uint64_t c0 = (lo < p00) ? 1ULL : 0ULL;
  uint64_t hi = p11 + (p01 >> 31) + c0;
  if (hi < p) return true;
  if (hi > p) return false;
  return lo == 0ULL;
}

struct Sha256Consts {
  uint32_t K[64]{};
  uint32_t IV[8]{};
  bool ready = false;
};

static const Sha256Consts &get_fips_consts() {
  static Sha256Consts sc;
  static std::mutex mu;
  std::lock_guard<std::mutex> lk(mu);
  if (sc.ready) return sc;
  uint64_t primes[64]{};
  int np = 0;
  for (uint64_t c = 2; np < 64; c++) {
    bool ok = true;
    for (int i = 0; i < np; i++) {
      if (primes[i] * primes[i] > c) break;
      if (c % primes[i] == 0) { ok = false; break; }
    }
    if (ok) primes[np++] = c;
  }
  for (int i = 0; i < 64; i++) {
    uint64_t lo = 0, hi = (1ULL << 36);
    while (lo < hi) {
      uint64_t mid = lo + (hi - lo + 1ULL) / 2ULL;
      if (cube_le_p_shl96(mid, primes[i])) lo = mid;
      else hi = mid - 1ULL;
    }
    sc.K[i] = (uint32_t) lo;
  }
  for (int i = 0; i < 8; i++) {
    uint64_t lo = 0, hi = (1ULL << 35);
    while (lo < hi) {
      uint64_t mid = lo + (hi - lo + 1ULL) / 2ULL;
      if (sq_le_p_shl64(mid, primes[i])) lo = mid;
      else hi = mid - 1ULL;
    }
    sc.IV[i] = (uint32_t) lo;
  }
  sc.ready = true;
  return sc;
}

static void sha256_schedule(const uint32_t block[16], int rounds, uint32_t w[64]) {
  for (int i = 0; i < 16; i++) w[i] = block[i];
  int lim = rounds < 16 ? 16 : (rounds > 64 ? 64 : rounds);
  for (int i = 16; i < lim; i++) {
    w[i] = w[i - 16] + s0_fn(w[i - 15]) + w[i - 7] + s1_fn(w[i - 2]);
  }
}

static void sha256_compress_reduced(const uint32_t cv[8], const uint32_t block[16],
                                    int rounds, uint32_t out[8],
                                    uint32_t *A_hist = nullptr, uint32_t *E_hist = nullptr) {
  const Sha256Consts &sc = get_fips_consts();
  uint32_t w[64]{};
  sha256_schedule(block, rounds, w);
  uint32_t a = cv[0], b = cv[1], c = cv[2], d = cv[3];
  uint32_t e = cv[4], f = cv[5], g = cv[6], h = cv[7];
  for (int t = 0; t < rounds; t++) {
    uint32_t t1 = h + S1_fn(e) + Ch_fn(e, f, g) + sc.K[t] + w[t];
    uint32_t t2 = S0_fn(a) + Maj_fn(a, b, c);
    h = g; g = f; f = e; e = d + t1;
    d = c; c = b; b = a; a = t1 + t2;
    if (A_hist) A_hist[t] = a;
    if (E_hist) E_hist[t] = e;
  }
  out[0] = cv[0] + a; out[1] = cv[1] + b; out[2] = cv[2] + c; out[3] = cv[3] + d;
  out[4] = cv[4] + e; out[5] = cv[5] + f; out[6] = cv[6] + g; out[7] = cv[7] + h;
}

static bool sha256_verify_sfs_pair(const uint32_t cv[8], const uint32_t m1[16], const uint32_t m2[16],
                                   int rounds, int kick_round, uint32_t out_common[8],
                                   int *first_diff_r = nullptr, int *last_diff_r = nullptr) {
  if (rounds < 1 || rounds > 64) return false;
  if (std::memcmp(m1, m2, 16 * sizeof(uint32_t)) == 0) return false;
  uint32_t o1[8]{}, o2[8]{}, A1[64]{}, E1[64]{}, A2[64]{}, E2[64]{};
  sha256_compress_reduced(cv, m1, rounds, o1, A1, E1);
  sha256_compress_reduced(cv, m2, rounds, o2, A2, E2);
  if (std::memcmp(o1, o2, sizeof(o1)) != 0) return false;
  int fd = -1, ld = -1;
  for (int t = 0; t < rounds; t++) {
    bool diff = false;
    for (int j = 0; j < 4 && t - j >= 0; j++) {
      if (A1[t - j] != A2[t - j] || E1[t - j] != E2[t - j]) { diff = true; break; }
    }
    if (diff) {
      if (fd < 0) fd = t;
      ld = t;
    }
  }
  if (first_diff_r) *first_diff_r = fd;
  if (last_diff_r) *last_diff_r = ld;
  if (kick_round >= 0 && ld >= kick_round) return false;
  if (out_common) std::memcpy(out_common, o1, sizeof(o1));
  return true;
}

static bool sha256_digest_eq_hex(const uint32_t out[8], const char *hex64) {
  char buf[65]{};
  for (int i = 0; i < 8; i++) snprintf(buf + i * 8, 9, "%08x", out[i]);
  return std::strncmp(buf, hex64, 64) == 0;
}

static void sha256_msg_kat(const uint8_t *msg, size_t len, uint32_t out[8]) {
  const Sha256Consts &sc = get_fips_consts();
  uint8_t blk_bytes[64]{};
  if (len > 0) std::memcpy(blk_bytes, msg, len);
  blk_bytes[len] = 0x80u;
  uint64_t bitlen = (uint64_t) len * 8ULL;
  for (int i = 0; i < 8; i++) blk_bytes[56 + i] = (uint8_t) ((bitlen >> (56 - 8 * i)) & 0xFFu);
  uint32_t blk[16]{};
  for (int i = 0; i < 16; i++) {
    blk[i] = ((uint32_t) blk_bytes[i * 4] << 24) | ((uint32_t) blk_bytes[i * 4 + 1] << 16) |
             ((uint32_t) blk_bytes[i * 4 + 2] << 8) | (uint32_t) blk_bytes[i * 4 + 3];
  }
  sha256_compress_reduced(sc.IV, blk, 64, out);
}

// Exact modular-addition XOR-mask carry realization:
// returns number of forced input bits (log2 P = -forced), or -1 if impossible.
static int add_xor_forced_bits(uint32_t d, uint32_t x) {
  if ((d & 1u) != (x & 1u)) return -1;
  int forced = 0;
  for (int i = 0; i < 31; i++) {
    uint32_t di = (d >> i) & 1u;
    uint32_t ci = di ^ ((x >> i) & 1u);
    uint32_t cn = ((d >> (i + 1)) & 1u) ^ ((x >> (i + 1)) & 1u);
    if (di == ci) {
      if (cn != di) return -1;
    } else {
      forced++;
    }
  }
  return forced;
}

static inline double prob_xor_mask(uint32_t d, uint32_t x) {
  int f = add_xor_forced_bits(d, x);
  return (f < 0) ? 0.0 : std::ldexp(1.0, -f);
}

// Precomputed GF(2) inverse tables for s0 and s1 (both bijections on GF(2)^32).
struct InvSigmaTables {
  uint32_t inv_s0[32]{};
  uint32_t inv_s1[32]{};
  bool ready = false;
};

static void build_inv_table(int is_s1, uint32_t inv_col[32]) {
  uint64_t mat[32]{};
  for (int r = 0; r < 32; r++) {
    uint64_t row = 0;
    for (int c = 0; c < 32; c++) {
      uint32_t y = is_s1 ? s1_fn(1u << c) : s0_fn(1u << c);
      if ((y >> r) & 1u) row |= (1ULL << c);
    }
    row |= (1ULL << (32 + r));
    mat[r] = row;
  }
  for (int c = 0; c < 32; c++) {
    int piv = -1;
    for (int r = c; r < 32; r++) {
      if ((mat[r] >> c) & 1ULL) { piv = r; break; }
    }
    if (piv < 0) return;
    uint64_t tmp = mat[c]; mat[c] = mat[piv]; mat[piv] = tmp;
    for (int r = 0; r < 32; r++) {
      if (r != c && ((mat[r] >> c) & 1ULL)) mat[r] ^= mat[c];
    }
  }
  for (int c = 0; c < 32; c++) {
    uint32_t col = 0;
    for (int r = 0; r < 32; r++) {
      if ((mat[r] >> (32 + c)) & 1ULL) col |= (1u << r);
    }
    inv_col[c] = col;
  }
}

static const InvSigmaTables &get_inv_sigma() {
  static InvSigmaTables tbl;
  static std::mutex mu;
  std::lock_guard<std::mutex> lk(mu);
  if (tbl.ready) return tbl;
  build_inv_table(0, tbl.inv_s0);
  build_inv_table(1, tbl.inv_s1);
  tbl.ready = true;
  return tbl;
}

static inline uint32_t apply_inv_sigma(const uint32_t inv_col[32], uint32_t y) {
  uint32_t out = 0;
  while (y) {
    int b = __builtin_ctz(y);
    y &= y - 1u;
    out ^= inv_col[b];
  }
  return out;
}

// Minimum Non-Adjacent Form (signed-digit) weight mod 2^32.
static int naf_weight_u32(uint32_t x) {
  int64_t v = (x >= 0x80000000u) ? ((int64_t) x - (1LL << 32)) : (int64_t) x;
  int w = 0;
  while (v != 0) {
    if (v & 1) {
      int64_t d = 2 - (v & 3);
      v -= d;
      w++;
    }
    v >>= 1;
  }
  return w;
}

static inline bool snap_cancelled(const ShamanTrunkSnapshot *snap, const std::atomic<uint8_t> *ext_cancel) {
  if (ext_cancel && ext_cancel->load(std::memory_order_acquire) != 0u) return true;
  if (snap && snap->should_cancel && snap->should_cancel(snap->cancel_cookie) != 0) return true;
  return false;
}

// Rao-Blackwellized exact differential probability estimator for:
//   Pr_w[ s(w) - s(w - d_in) == tgt (mod 2^32) ]
// Automatically chooses backward (s^{-1}) sampling when naf(tgt) < naf(d_in)
// (10^5-10^6x lower variance for low-weight targets like -dW[tn-1]!) and
// forward sampling when naf(d_in) <= naf(tgt) (optimal for -DK, dW[tn]).
struct RbDsResult {
  double prob = 0.0;
  double log2p = -64.0;
  uint32_t nonzero_samples = 0;
  uint32_t best_w1 = 0;
  int best_bits = -1;
  bool used_bwd = false;
  bool cancelled = false;
};

static RbDsResult rb_ds_prob(int is_s1, uint32_t d_in, uint32_t tgt, uint32_t n_samples,
                             uint64_t seed, const ShamanTrunkSnapshot *snap,
                             const std::atomic<uint8_t> *ext_cancel) {
  RbDsResult res;
  if (n_samples == 0) return res;
  const bool use_bwd = (naf_weight_u32(tgt) < naf_weight_u32(d_in));
  res.used_bwd = use_bwd;
  const InvSigmaTables &inv = get_inv_sigma();
  const uint32_t *ic = is_s1 ? inv.inv_s1 : inv.inv_s0;

  uint64_t rng = seed ? seed : 0x9e3779b97f4a7c15ULL;
  double acc = 0.0;
  for (uint32_t i = 0; i < n_samples; i++) {
    if ((i & 4095u) == 0u && snap_cancelled(snap, ext_cancel)) {
      res.cancelled = true;
      break;
    }
    int fb = -1;
    uint32_t w_rec = 0;
    if (use_bwd) {
      uint32_t u = (uint32_t) splitmix64(rng);
      uint32_t sx = u ^ (u - tgt);
      uint32_t x = apply_inv_sigma(ic, sx);
      fb = add_xor_forced_bits(d_in, x);
      w_rec = u; // record output-side u (use s^{-1}(u) if caller reconstructs w)
    } else {
      uint32_t w = (uint32_t) splitmix64(rng);
      uint32_t x = w ^ (w - d_in);
      uint32_t sx = is_s1 ? s1_fn(x) : s0_fn(x);
      fb = add_xor_forced_bits(tgt, sx);
      w_rec = w;
    }
    if (fb >= 0) {
      res.nonzero_samples++;
      acc += std::ldexp(1.0, -fb);
      int match_bits = 32 - fb;
      if (match_bits > res.best_bits) {
        res.best_bits = match_bits;
        res.best_w1 = w_rec;
      }
    }
  }
  if (!res.cancelled && n_samples > 0) {
    res.prob = acc / (double) n_samples;
    res.log2p = (res.prob > 0.0) ? std::log2(res.prob) : -48.0;
  }
  return res;
}

// Compute 128-bit quotient trunk hash over the 11 core state words (plus e_m3 if role=cut / strict_em3).
static void hash_core_128(int rounds, int kick, uint32_t dk, uint32_t xe,
                          uint32_t dw_tn, uint32_t dw_tn1, uint32_t dw_tn2,
                          const uint32_t core12[12], bool include_em3,
                          uint64_t &lo_out, uint64_t &hi_out) {
  uint64_t h1 = 14695981039346656037ULL;
  uint64_t h2 = 0x9E3779B97F4A7C15ULL;
  auto mix32 = [&](uint32_t v) {
    for (int i = 0; i < 4; i++) {
      uint8_t b = (uint8_t) ((v >> (8 * i)) & 0xFFu);
      h1 ^= b; h1 *= 1099511628211ULL;
      h2 ^= (uint64_t) b + 0xA5u; h2 *= 0x100000001b3ULL;
      h2 = (h2 << 11) | (h2 >> 53);
    }
  };
  mix32(0xF05E2901u);
  mix32((uint32_t) rounds);
  mix32((uint32_t) kick);
  mix32(dk); mix32(xe); mix32(dw_tn); mix32(dw_tn1); mix32(dw_tn2);
  const int n = include_em3 ? 12 : 11;
  for (int i = 0; i < n; i++) mix32(core12[i]);
  h1 ^= h1 >> 33; h1 *= 0xff51afd7ed558ccdULL; h1 ^= h1 >> 33;
  h2 ^= h2 >> 33; h2 *= 0xc4ceb9fe1a85ec53ULL; h2 ^= h2 >> 33;
  lo_out = h1;
  hi_out = h2 ? h2 : 1ULL;
}

static std::string get_meta(const ShamanTrunkSchema *schema, const char *key) {
  for (uint32_t i = 0; i < schema->n_meta; i++) {
    if (schema->meta_keys[i] && std::strcmp(schema->meta_keys[i], key) == 0) {
      return schema->meta_vals[i] ? std::string(schema->meta_vals[i]) : std::string();
    }
  }
  return {};
}

static std::string get_arg_str(const char *args, const char *key) {
  if (!args || !*args) return {};
  std::string s(args);
  std::string prefix = std::string(key) + "=";
  size_t pos = 0;
  while (pos < s.size()) {
    size_t comma = s.find(',', pos);
    std::string item = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
    if (item.rfind(prefix, 0) == 0) return item.substr(prefix.size());
    if (comma == std::string::npos) break;
    pos = comma + 1;
  }
  return {};
}

static bool parse_u64(const std::string &val, uint64_t &out) {
  if (val.empty()) return false;
  char *ep = nullptr;
  errno = 0;
  unsigned long long v = std::strtoull(val.c_str(), &ep, 0);
  if (errno || ep == val.c_str() || *ep != '\0') return false;
  out = (uint64_t) v;
  return true;
}

static bool parse_u32(const std::string &val, uint32_t &out) {
  uint64_t v = 0;
  if (!parse_u64(val, v) || v > 0xFFFFFFFFULL) return false;
  out = (uint32_t) v;
  return true;
}

static bool parse_i32(const std::string &val, int &out) {
  if (val.empty()) return false;
  char *ep = nullptr;
  errno = 0;
  long v = std::strtol(val.c_str(), &ep, 0);
  if (errno || ep == val.c_str() || *ep != '\0' || v < -2147483647L || v > 2147483647L) return false;
  out = (int) v;
  return true;
}

static bool parse_f64(const std::string &val, double &out) {
  if (val.empty()) return false;
  char *ep = nullptr;
  errno = 0;
  double v = std::strtod(val.c_str(), &ep);
  if (errno || ep == val.c_str() || *ep != '\0' || !std::isfinite(v)) return false;
  out = v;
  return true;
}

enum WordSlot {
  W_AP3 = 0, W_AP2, W_AP1, W_AP0, W_AM1, W_AM2,
  W_EP2, W_EP1, W_EP0, W_EM1, W_EM2,
  W_EM3,
  W_COUNT
};

static const char *const kWordNames[W_COUNT] = {
    "a_p3", "a_p2", "a_p1", "a_p0", "a_m1", "a_m2",
    "e_p2", "e_p1", "e_p0", "e_m1", "e_m2",
    "e_m3"
};

struct CoreEval {
  bool c1_ok = false;
  bool c2_a_ok = false;
  bool c3_a_ok = false;
  bool c3_e_ok = false;
  bool c3_link_ok = false;
  bool c4_a_ok = false;
  bool c4_e_ok = false;
  bool c5_ok = false;
  bool s1a_ok = false;
  bool s1b_exact_ok = false;
  bool core_ok = false;
  bool all_hard_ok = false;

  uint32_t a2_p3 = 0, X = 0, a2_p0 = 0, e2_p0 = 0, xA_tp = 0, xE_tp = 0;
  uint32_t a1_m3 = 0, a1_m4 = 0, a2_m4 = 0, xA_tn1 = 0, dA_tn2 = 0;
  uint32_t w1_tp2 = 0, w2_tp2 = 0, dw_tp1 = 0, w1_tp1 = 0, w2_tp1 = 0;
  uint32_t dw_tp = 0, tgt_s1_tp = 0;
  uint32_t ds1_tp2 = 0, tgt_s0_wp = 0;
  uint32_t ds1_tp1_inst = 0;

  int forced_ap3 = -1;
  int forced_da_tn1 = -1;
  int forced_w_tp2_in = -1;
  int forced_w_tp2_out = -1;
  int hw_xa_tp = 32;
  int hw_xe_tp = 32;
  int hw_xa_tn1 = 32;
  int naf_da_tn2 = 32;
  int naf_dw_tp1 = 32;
  int naf_dw_tp = 32;
  int naf_tgt_wp = 32;
  int ch_slots_tn2 = 0;

  double lp_s0_tp2_inst = -64.0;
  double lp_da_tn1 = -64.0;
  double lp_wp_peak = -64.0;
  double lp_da_tn2_peak = -64.0;
  double lp_s1_tp1_rb = -64.0;
  double lp_s0_tp2_rb = -64.0;
  double lp_s1_tp_rb = -64.0;
  uint32_t s1_rb_nz = 0;
  uint32_t s0_rb_nz = 0;
  uint32_t s1_tp_nz = 0;
  uint32_t s1_best_w1 = 0;
  int s1_best_bits = -1;
  double composite_score = -999.0;
};

struct FuseCtx {
  int rounds = 42;
  int p = 5;
  int tn = 13;
  int tp = 16;
  int kick = 27;
  uint32_t dk = 0;
  uint32_t xe = 0;
  uint32_t dw_tn = 0;
  uint32_t dw_tn1 = 0;
  uint32_t dw_tn2 = 0;
  uint32_t dw_tn3 = 0;
  bool with_s1a = true;
  bool kat_mode = false;
  bool strict_em3 = false;
  bool kick_basin = false;
  bool has_wit = false;
  uint32_t wit_cv[8]{};
  uint32_t wit_m1[16]{};
  uint32_t wit_m2[16]{};
  std::string kernel_label;

  double tier1_min_fert = -999.0;
  double tier2_min_score = -999.0;
  uint32_t tier1_mc = 2048;
  uint32_t tier2_mc = 65536;
  uint32_t max_cut_lits = 64;

  // Precomputed front-chain log2 probability for the configured kernel.
  double lp_front_tn = 0.0;
  double lp_front_tn1 = 0.0;
  double lp_front_tn2 = 0.0;
  double lp_front_total = 0.0;

  int w_idx[W_COUNT];
  ShamanTrunkWord words[SHAMAN_FIBER_MAX_TRUNK_WORDS]{};
  uint32_t n_words = 0;

  std::string export_jsonl_path;
  FILE *export_fp = nullptr;
  std::mutex export_mu;

  std::atomic<uint8_t> cancel_flag{0};
  std::atomic<uint64_t> t0_cuts{0};
  std::atomic<uint64_t> t1_checks{0};
  std::atomic<uint64_t> t1_alg_cuts{0};
  std::atomic<uint64_t> t1_drops{0};
  std::atomic<uint64_t> t1_promotes{0};
  std::atomic<uint64_t> t2_sweeps{0};
  std::atomic<uint64_t> t2_kept{0};
  std::atomic<uint64_t> t2_kicked{0};
};

static CoreEval eval_fuse_core(const FuseCtx *ctx, const uint32_t vals[W_COUNT],
                               uint32_t mc_samples, uint64_t seed,
                               const ShamanTrunkSnapshot *snap, bool *was_cancelled = nullptr) {
  const Sha256Consts &sc = get_fips_consts();
  CoreEval ev;
  const uint32_t a_p3 = vals[W_AP3];
  const uint32_t a_p2 = vals[W_AP2];
  const uint32_t a_p1 = vals[W_AP1];
  const uint32_t a_p0 = vals[W_AP0];
  const uint32_t a_m1 = vals[W_AM1];
  const uint32_t a_m2 = vals[W_AM2];
  const uint32_t e_p2 = vals[W_EP2];
  const uint32_t e_p1 = vals[W_EP1];
  const uint32_t e_p0 = vals[W_EP0];
  const uint32_t e_m1 = vals[W_EM1];
  const uint32_t e_m2 = vals[W_EM2];
  const uint32_t e_m3 = vals[W_EM3];

  // C1: A2[tp+3] = A1[tp+3] + DK, XOR == xe.
  ev.a2_p3 = a_p3 + ctx->dk;
  ev.forced_ap3 = add_xor_forced_bits(ctx->dk, ctx->xe);
  ev.c1_ok = ((a_p3 ^ ev.a2_p3) == ctx->xe) && (ev.forced_ap3 >= 0);

  // C5 (round tp+4): X = dT2[tp+4] = T2(a1_p3, a_p2, a_p1) - T2(a2_p3, a_p2, a_p1).
  uint32_t t2_1_p4 = S0_fn(a_p3) + Maj_fn(a_p3, a_p2, a_p1);
  uint32_t t2_2_p4 = S0_fn(ev.a2_p3) + Maj_fn(ev.a2_p3, a_p2, a_p1);
  ev.X = t2_1_p4 - t2_2_p4;
  ev.c5_ok = (ev.X != 0u);
  ev.a2_p0 = a_p0 - ev.X;
  ev.e2_p0 = e_p0 + ev.X;
  ev.xA_tp = a_p0 ^ ev.a2_p0;
  ev.xE_tp = e_p0 ^ ev.e2_p0;

  // C4 (round tp+3).
  uint32_t dmaj_c4 = Maj_fn(a_p2, a_p1, a_p0) - Maj_fn(a_p2, a_p1, ev.a2_p0);
  ev.c4_a_ok = (dmaj_c4 == (uint32_t) (0u - ctx->dk));
  ev.c4_e_ok = (Ch_fn(e_p2, e_p1, e_p0) == Ch_fn(e_p2, e_p1, ev.e2_p0));

  // C3 (round tp+2).
  ev.c3_a_ok = (Maj_fn(a_p1, a_p0, a_m1) == Maj_fn(a_p1, ev.a2_p0, a_m1));
  uint32_t dch_c3 = Ch_fn(e_p1, e_p0, e_m1) - Ch_fn(e_p1, ev.e2_p0, e_m1);
  ev.c3_e_ok = (dch_c3 == ctx->dk);
  uint32_t t1_p2 = a_p2 - (S0_fn(a_p1) + Maj_fn(a_p1, a_p0, a_m1));
  ev.c3_link_ok = ((e_p2 - t1_p2) == a_m2);

  // C2 (round tp+1).
  uint32_t t2_1_c2 = S0_fn(a_p0) + Maj_fn(a_p0, a_m1, a_m2);
  uint32_t t2_2_c2 = S0_fn(ev.a2_p0) + Maj_fn(ev.a2_p0, a_m1, a_m2);
  ev.c2_a_ok = (t2_1_c2 == t2_2_c2);

  // Derived backward words.
  uint32_t t1_p1 = a_p1 - t2_1_c2;
  ev.a1_m3 = e_p1 - t1_p1;
  uint32_t t2_p0 = S0_fn(a_m1) + Maj_fn(a_m1, a_m2, ev.a1_m3);
  ev.a1_m4 = e_p0 - (a_p0 - t2_p0);
  ev.a2_m4 = ev.e2_p0 - (ev.a2_p0 - t2_p0);
  ev.xA_tn1 = ev.a1_m4 ^ ev.a2_m4;
  ev.dA_tn2 = Maj_fn(a_m2, ev.a1_m3, ev.a1_m4) - Maj_fn(a_m2, ev.a1_m3, ev.a2_m4);

  ev.w1_tp2 = t1_p2 - e_m2 - S1_fn(e_p1) - Ch_fn(e_p1, e_p0, e_m1) - sc.K[ctx->tp + 2];
  ev.w2_tp2 = ev.w1_tp2 + ctx->dk;
  uint32_t sc1 = S1_fn(e_p0) + Ch_fn(e_p0, e_m1, e_m2);
  uint32_t sc2 = S1_fn(ev.e2_p0) + Ch_fn(ev.e2_p0, e_m1, e_m2);
  ev.dw_tp1 = (uint32_t) (0u - (sc1 - sc2));

  uint32_t neg_dw_tp1 = (uint32_t) (0u - ev.dw_tp1);
  ev.s1a_ok = ((s0_fn(ev.w1_tp2) - s0_fn(ev.w2_tp2)) == neg_dw_tp1);

  ev.w1_tp1 = t1_p1 - e_m3 - S1_fn(e_p0) - Ch_fn(e_p0, e_m1, e_m2) - sc.K[ctx->tp + 1];
  ev.w2_tp1 = ev.w1_tp1 - ev.dw_tp1;
  ev.ds1_tp1_inst = s1_fn(ev.w1_tp1) - s1_fn(ev.w2_tp1);
  ev.s1b_exact_ok = (ev.ds1_tp1_inst == (uint32_t) (0u - ctx->dw_tn1));
  // W[kick+5] = 0 => dW[tp] = -ds0(W[tp+1]); W[tp+2] = -DK => ds1(W[tp]) = -DK - dW[tn-2].
  ev.dw_tp = (uint32_t) (0u - (s0_fn(ev.w1_tp1) - s0_fn(ev.w2_tp1)));
  ev.tgt_s1_tp = (uint32_t) (0u - ctx->dk - ctx->dw_tn2);
  ev.naf_dw_tp = naf_weight_u32(ev.dw_tp);

  ev.ds1_tp2 = s1_fn(ev.w1_tp2) - s1_fn(ev.w2_tp2);
  ev.tgt_s0_wp = (uint32_t) (0u - (ev.ds1_tp2 + ctx->dw_tn));

  ev.core_ok = ev.c1_ok && ev.c2_a_ok && ev.c3_a_ok && ev.c3_e_ok && ev.c3_link_ok &&
               ev.c4_a_ok && ev.c4_e_ok && ev.c5_ok;
  ev.all_hard_ok = ev.core_ok && (!ctx->with_s1a || ev.s1a_ok) &&
                   (!ctx->strict_em3 || ev.s1b_exact_ok);

  // Structural & exact carry-transition backward-cascade metrics.
  uint32_t xw_tp2 = ev.w1_tp2 ^ ev.w2_tp2;
  ev.forced_w_tp2_in = add_xor_forced_bits((uint32_t) (0u - ctx->dk), xw_tp2);
  ev.forced_w_tp2_out = add_xor_forced_bits(neg_dw_tp1, s0_fn(xw_tp2));
  ev.lp_s0_tp2_inst = (ev.forced_w_tp2_in >= 0 && ev.forced_w_tp2_out >= 0)
      ? -(double) (ev.forced_w_tp2_in + ev.forced_w_tp2_out)
      : -64.0;
  ev.forced_da_tn1 = add_xor_forced_bits((uint32_t) (0u - 2u * ev.X), ev.xA_tn1);
  ev.lp_da_tn1 = (ev.forced_da_tn1 >= 0) ? -(double) ev.forced_da_tn1 : -64.0;
  ev.hw_xa_tp = __builtin_popcount(ev.xA_tp);
  ev.hw_xe_tp = __builtin_popcount(ev.xE_tp);
  ev.hw_xa_tn1 = __builtin_popcount(ev.xA_tn1);
  ev.naf_da_tn2 = naf_weight_u32(ev.dA_tn2);
  ev.naf_dw_tp1 = naf_weight_u32(ev.dw_tp1);
  ev.naf_tgt_wp = naf_weight_u32(ev.tgt_s0_wp);
  ev.ch_slots_tn2 = __builtin_popcount(~e_m2);
  ev.lp_wp_peak = -(double) ev.naf_tgt_wp;
  ev.lp_da_tn2_peak = -(double) ev.naf_da_tn2;

  if (mc_samples > 0 && ev.core_ok) {
    uint32_t neg_dw_tn1 = (uint32_t) (0u - ctx->dw_tn1);
    RbDsResult r1 = rb_ds_prob(1, ev.dw_tp1, neg_dw_tn1, mc_samples, seed ^ 0x1111u, snap, &ctx->cancel_flag);
    if (r1.cancelled) {
      if (was_cancelled) *was_cancelled = true;
      return ev;
    }
    ev.lp_s1_tp1_rb = r1.log2p;
    ev.s1_rb_nz = r1.nonzero_samples;
    ev.s1_best_w1 = r1.best_w1;
    ev.s1_best_bits = r1.best_bits;

    RbDsResult r0 = rb_ds_prob(0, (uint32_t) (0u - ctx->dk), neg_dw_tp1, mc_samples, seed ^ 0x2222u, snap, &ctx->cancel_flag);
    if (r0.cancelled) {
      if (was_cancelled) *was_cancelled = true;
      return ev;
    }
    ev.lp_s0_tp2_rb = r0.log2p;
    if (ev.s1b_exact_ok && ctx->dw_tn2 != 0u) {
      RbDsResult r2 = rb_ds_prob(1, ev.dw_tp, ev.tgt_s1_tp, mc_samples, seed ^ 0x3333u, snap, &ctx->cancel_flag);
      if (r2.cancelled) {
        if (was_cancelled) *was_cancelled = true;
        return ev;
      }
      ev.lp_s1_tp_rb = r2.log2p;
      ev.s1_tp_nz = r2.nonzero_samples;
    }
  }

  // Physically grounded composite backward-cascade fertility score (higher is better):
  //   Stage-1 W[tp+2]->W[tp+1] instance carry cost (lp_s0_tp2_inst, typ -24..-44)
  // + Stage-1 W[tp+1]->-dW[tn-1] RB/NAF compatibility (lp_s1_tp1_rb if sampled, else -naf_dw_tp1)
  // + Stage-2 neck A[tn-1] carry freedom & dA[tn-2] NAF cost & Ch absorption slots
  // + Stage-4 W[p] ds0 peak cost (lp_wp_peak = -naf_tgt_wp)
  // + Core carry compactness (-0.5 * (hw(xA_tp) + hw(xE_tp)))
  // Notice: ZERO dependence on CyberAxe's CV/M1/M2! Higher = strictly sparser/more compatible!
  double s1_term = (mc_samples > 0) ? (0.5 * ev.lp_s1_tp1_rb) : (-(double) ev.naf_dw_tp1);
  if (mc_samples > 0 && ev.s1b_exact_ok && ctx->dw_tn2 != 0u) s1_term += 0.25 * ev.lp_s1_tp_rb;
  double s2_term = 0.5 * ev.lp_da_tn1 + ev.lp_da_tn2_peak + 0.15 * (double) ev.ch_slots_tn2;
  double s4_term = ev.lp_wp_peak;
  double core_term = -0.5 * (double) (ev.hw_xa_tp + ev.hw_xe_tp);
  ev.composite_score = ev.lp_s0_tp2_inst + s1_term + s2_term + s4_term + core_term;
  if (!std::isfinite(ev.composite_score)) ev.composite_score = -999.0;
  return ev;
}

static bool emit_word_cut(const FuseCtx *ctx, const ShamanTrunkState *st,
                          const uint32_t *word_slots, uint32_t n_slots,
                          bool algebraic, ShamanCutOut *cut) {
  if (!cut || !cut->lits || cut->cap == 0) return false;
  uint32_t n = 0;
  for (uint32_t k = 0; k < n_slots; k++) {
    uint32_t slot = word_slots[k];
    if (slot >= W_COUNT) continue;
    int wi = ctx->w_idx[slot];
    if (wi < 0 || (uint32_t) wi >= st->n_words) continue;
    if (algebraic && ctx->words[wi].role != SHAMAN_TRUNK_ROLE_CUT) continue;
    uint32_t km = st->known_mask[wi];
    uint32_t vb = st->val_bits[wi];
    for (int b = 0; b < 32; b++) {
      int32_t v = ctx->words[wi].vars[b];
      if (v > 0 && ((km >> b) & 1u)) {
        if (n >= cut->cap || (algebraic && n >= ctx->max_cut_lits)) return false;
        cut->lits[n++] = ((vb >> b) & 1u) ? -v : v;
      }
    }
  }
  if (n == 0) return false;
  cut->len = n;
  cut->kind = algebraic ? SHAMAN_CUT_ALGEBRAIC : SHAMAN_CUT_DIVERSITY_KICK;
  cut->is_forgettable = algebraic ? 0 : 1;
  cut->unit_prop_lit = 0;
  return true;
}

static void load_trunk_vals(const FuseCtx *ctx, const uint32_t *val_bits, uint32_t n_words,
                            uint32_t vals[W_COUNT]) {
  for (int s = 0; s < W_COUNT; s++) {
    int wi = ctx->w_idx[s];
    vals[s] = (wi >= 0 && (uint32_t) wi < n_words) ? val_bits[wi] : 0u;
  }
}

static void write_export_record(FuseCtx *ctx, const char *status_tag, uint64_t h_lo, uint64_t h_hi,
                                const uint32_t vals[W_COUNT], const CoreEval &ev) {
  if (!ctx->export_fp) return;
  std::lock_guard<std::mutex> lk(ctx->export_mu);
  std::fprintf(
      ctx->export_fp,
      "{\"status\":\"%s\",\"kernel\":\"%s\",\"rounds\":%d,\"p\":%d,\"tn\":%d,\"tp\":%d,\"kick\":%d,"
      "\"dk\":\"0x%08x\",\"xe\":\"0x%08x\",\"dw_tn\":\"0x%08x\",\"dw_tn1\":\"0x%08x\",\"dw_tn2\":\"0x%08x\",\"dw_tn3\":\"0x%08x\","
      "\"hash128\":\"0x%016llx%016llx\",\"score\":%.4f,"
      "\"core_ok\":%s,\"s1a_ok\":%s,\"s1b_exact_ok\":%s,"
      "\"A1\":{\"p3\":\"0x%08x\",\"p2\":\"0x%08x\",\"p1\":\"0x%08x\",\"p0\":\"0x%08x\",\"m1\":\"0x%08x\",\"m2\":\"0x%08x\",\"m3_derived\":\"0x%08x\",\"m4_derived\":\"0x%08x\"},"
      "\"E1\":{\"p2\":\"0x%08x\",\"p1\":\"0x%08x\",\"p0\":\"0x%08x\",\"m1\":\"0x%08x\",\"m2\":\"0x%08x\",\"m3\":\"0x%08x\"},"
      "\"derived\":{\"X\":\"0x%08x\",\"W1_tp2\":\"0x%08x\",\"dW_tp1\":\"0x%08x\",\"W1_tp1\":\"0x%08x\",\"dW_tp\":\"0x%08x\",\"tgt_s1_tp\":\"0x%08x\",\"dA_tn2\":\"0x%08x\",\"tgt_s0_Wp\":\"0x%08x\"},"
      "\"metrics\":{\"lp_s0_tp2_inst\":%.2f,\"lp_s0_tp2_rb\":%.2f,\"lp_s1_tp1_rb\":%.2f,\"s1_rb_nz\":%u,\"s1_best_bits\":%d,\"lp_s1_tp_rb\":%.2f,\"s1_tp_nz\":%u,"
      "\"lp_da_tn1\":%.2f,\"lp_da_tn2_peak\":%.2f,\"lp_wp_peak\":%.2f,\"lp_front_total\":%.2f,"
      "\"hw_xa_tp\":%d,\"hw_xe_tp\":%d,\"hw_xa_tn1\":%d,\"naf_dw_tp1\":%d,\"naf_dw_tp\":%d,\"naf_da_tn2\":%d,\"naf_tgt_wp\":%d,\"ch_slots_tn2\":%d}}\n",
      status_tag, ctx->kernel_label.c_str(), ctx->rounds, ctx->p, ctx->tn, ctx->tp, ctx->kick,
      ctx->dk, ctx->xe, ctx->dw_tn, ctx->dw_tn1, ctx->dw_tn2, ctx->dw_tn3,
      (unsigned long long) h_hi, (unsigned long long) h_lo, ev.composite_score,
      ev.core_ok ? "true" : "false", ev.s1a_ok ? "true" : "false", ev.s1b_exact_ok ? "true" : "false",
      vals[W_AP3], vals[W_AP2], vals[W_AP1], vals[W_AP0], vals[W_AM1], vals[W_AM2], ev.a1_m3, ev.a1_m4,
      vals[W_EP2], vals[W_EP1], vals[W_EP0], vals[W_EM1], vals[W_EM2], vals[W_EM3],
      ev.X, ev.w1_tp2, ev.dw_tp1, ev.w1_tp1, ev.dw_tp, ev.tgt_s1_tp, ev.dA_tn2, ev.tgt_s0_wp,
      ev.lp_s0_tp2_inst, ev.lp_s0_tp2_rb, ev.lp_s1_tp1_rb, ev.s1_rb_nz, ev.s1_best_bits, ev.lp_s1_tp_rb, ev.s1_tp_nz,
      ev.lp_da_tn1, ev.lp_da_tn2_peak, ev.lp_wp_peak, ctx->lp_front_total,
      ev.hw_xa_tp, ev.hw_xe_tp, ev.hw_xa_tn1, ev.naf_dw_tp1, ev.naf_dw_tp, ev.naf_da_tn2, ev.naf_tgt_wp, ev.ch_slots_tn2);
  std::fflush(ctx->export_fp);
}

static bool extract_core_from_sfs(const uint32_t cv[8], const uint32_t m1[16], int rounds, int tp,
                                  uint32_t vals[W_COUNT]) {
  uint32_t o1[8]{}, A1[64]{}, E1[64]{};
  if (tp < 3 || tp + 4 >= rounds || rounds > 64) return false;
  sha256_compress_reduced(cv, m1, rounds, o1, A1, E1);
  vals[W_AP3] = A1[tp + 3];
  vals[W_AP2] = A1[tp + 2];
  vals[W_AP1] = A1[tp + 1];
  vals[W_AP0] = A1[tp];
  vals[W_AM1] = A1[tp - 1];
  vals[W_AM2] = A1[tp - 2];
  vals[W_EP2] = E1[tp + 2];
  vals[W_EP1] = E1[tp + 1];
  vals[W_EP0] = E1[tp];
  vals[W_EM1] = E1[tp - 1];
  vals[W_EM2] = E1[tp - 2];
  vals[W_EM3] = E1[tp - 3];
  return true;
}

static std::string sanitize_label(const std::string &s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char ch : s) {
    if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
        (ch >= '0' && ch <= '9') || ch == '_' || ch == '-' || ch == '.') {
      out.push_back((char) ch);
    }
    if (out.size() >= 48) break;
  }
  return out.empty() ? "FUSE-R" : out;
}

void *fuse_init(const ShamanTrunkSchema *schema, const char *plugin_args) {
  if (!schema || schema->n_words == 0 || schema->n_words > SHAMAN_FIBER_MAX_TRUNK_WORDS) return nullptr;
  auto *ctx = new FuseCtx();
  for (int i = 0; i < W_COUNT; i++) ctx->w_idx[i] = -1;
  ctx->n_words = schema->n_words;
  for (uint32_t w = 0; w < schema->n_words; w++) {
    ctx->words[w] = schema->words[w];
    const char *nm = schema->words[w].name ? schema->words[w].name : "";
    for (int s = 0; s < W_COUNT; s++) {
      if (std::strcmp(nm, kWordNames[s]) == 0) ctx->w_idx[s] = (int) w;
    }
  }
  // Require all 11 core cut words to be declared.
  for (int s = 0; s <= W_EM2; s++) {
    if (ctx->w_idx[s] < 0) {
      std::fprintf(stderr, "fiber_fuse_sfs_mitm: missing required trunk word '%s'\n", kWordNames[s]);
      delete ctx;
      return nullptr;
    }
  }

  // Load kernel parameters from c fiber_meta (then allow plugin_args overrides).
  auto load_i = [&](const char *k, int &dst) {
    std::string a = get_arg_str(plugin_args, k);
    std::string v = a.empty() ? get_meta(schema, k) : a;
    if (!v.empty()) (void) parse_i32(v, dst);
  };
  auto load_u32 = [&](const char *k, uint32_t &dst) {
    std::string a = get_arg_str(plugin_args, k);
    std::string v = a.empty() ? get_meta(schema, k) : a;
    if (!v.empty()) (void) parse_u32(v, dst);
  };
  auto load_f = [&](const char *k, double &dst) {
    std::string a = get_arg_str(plugin_args, k);
    std::string v = a.empty() ? get_meta(schema, k) : a;
    if (!v.empty()) (void) parse_f64(v, dst);
  };

  load_i("rounds", ctx->rounds);
  load_i("p", ctx->p);
  load_i("kick", ctx->kick);
  ctx->tn = ctx->kick - 14;
  ctx->tp = ctx->kick - 11;
  load_i("tn", ctx->tn);
  load_i("tp", ctx->tp);
  load_u32("dk", ctx->dk);
  load_u32("xe", ctx->xe);
  load_u32("dw_tn", ctx->dw_tn);
  load_u32("dw_tn1", ctx->dw_tn1);
  load_u32("dw_tn2", ctx->dw_tn2);
  load_u32("dw_tn3", ctx->dw_tn3);

  uint32_t u_s1a = ctx->with_s1a ? 1u : 0u;
  load_u32("with_s1a", u_s1a); ctx->with_s1a = (u_s1a != 0u);
  uint32_t u_kat = 0u;
  load_u32("kat_mode", u_kat); ctx->kat_mode = (u_kat != 0u);
  uint32_t u_em3 = 0u;
  load_u32("strict_em3", u_em3); ctx->strict_em3 = (u_em3 != 0u);
  std::string km_str = get_arg_str(plugin_args, "kick_mode");
  if (km_str == "basin") ctx->kick_basin = true;
  load_f("min_fertility", ctx->tier1_min_fert);
  load_f("tier2_min_score", ctx->tier2_min_score);
  load_u32("tier1_mc", ctx->tier1_mc);
  load_u32("tier2_mc", ctx->tier2_mc);
  load_u32("max_cut_lits", ctx->max_cut_lits);
  if (ctx->max_cut_lits < 32u) ctx->max_cut_lits = 32u;
  if (ctx->tier1_mc > 65536u) ctx->tier1_mc = 65536u;
  if (ctx->tier2_mc > 1048576u) ctx->tier2_mc = 1048576u;

  std::string lbl_a = get_arg_str(plugin_args, "kernel_label");
  std::string lbl = lbl_a.empty() ? get_meta(schema, "kernel_label") : lbl_a;
  ctx->kernel_label = sanitize_label(lbl);

  if (ctx->rounds < 24 || ctx->rounds > 64 || ctx->kick < 15 || ctx->kick >= ctx->rounds ||
      ctx->tn < 1 || ctx->tp < 3 || ctx->tp + 4 >= ctx->rounds || ctx->dk == 0u || ctx->xe == 0u) {
    std::fprintf(stderr, "fiber_fuse_sfs_mitm: invalid kernel parameters (R=%d tn=%d tp=%d kick=%d dk=0x%08x xe=0x%08x)\n",
                 ctx->rounds, ctx->tn, ctx->tp, ctx->kick, ctx->dk, ctx->xe);
    delete ctx;
    return nullptr;
  }

  // Optional witness metadata strictly for explicit positive-control kat_mode=1 verification.
  if (ctx->kat_mode) {
    bool all_ok = true;
    for (int i = 0; i < 8; i++) {
      char k[32]; snprintf(k, sizeof k, "wit_cv%d", i);
      if (!parse_u32(get_meta(schema, k), ctx->wit_cv[i])) all_ok = false;
    }
    for (int i = 0; i < 16; i++) {
      char k1[32], k2[32];
      snprintf(k1, sizeof k1, "wit_m1_%d", i);
      snprintf(k2, sizeof k2, "wit_m2_%d", i);
      if (!parse_u32(get_meta(schema, k1), ctx->wit_m1[i])) all_ok = false;
      if (!parse_u32(get_meta(schema, k2), ctx->wit_m2[i])) all_ok = false;
    }
    ctx->has_wit = all_ok;
    if (!all_ok) {
      std::fprintf(stderr, "fiber_fuse_sfs_mitm: kat_mode=1 requires wit_cv0..7, wit_m1_0..15, wit_m2_0..15\n");
      delete ctx;
      return nullptr;
    }
  }

  // Precompute front-cascade kernel log2 probability (purely from public dW[tn..tn-3] & DK).
  if (ctx->dw_tn != 0u && ctx->dw_tn1 != 0u) {
    ctx->lp_front_tn = rb_ds_prob(0, ctx->dw_tn, (uint32_t) (0u - ctx->dw_tn1), 8192u, 0xF101u, nullptr, nullptr).log2p;
  }
  if (ctx->dw_tn1 != 0u && ctx->dw_tn2 != 0u) {
    ctx->lp_front_tn1 = rb_ds_prob(0, ctx->dw_tn1, (uint32_t) (ctx->dk - ctx->dw_tn2), 8192u, 0xF102u, nullptr, nullptr).log2p;
  }
  if (ctx->dw_tn2 != 0u && ctx->dw_tn3 != 0u) {
    ctx->lp_front_tn2 = rb_ds_prob(0, ctx->dw_tn2, (uint32_t) (0u - ctx->dw_tn3), 8192u, 0xF103u, nullptr, nullptr).log2p;
  }
  ctx->lp_front_total = ctx->lp_front_tn + ctx->lp_front_tn1 + ctx->lp_front_tn2;

  std::string exp_path = get_arg_str(plugin_args, "export_jsonl");
  if (!exp_path.empty()) {
    ctx->export_fp = std::fopen(exp_path.c_str(), "a");
    if (!ctx->export_fp) {
      std::fprintf(stderr, "fiber_fuse_sfs_mitm: failed to open export_jsonl '%s': %s\n",
                   exp_path.c_str(), std::strerror(errno));
      delete ctx;
      return nullptr;
    }
    ctx->export_jsonl_path = exp_path;
  }
  return ctx;
}

int fuse_kat_selftest(void *vctx) {
  (void) vctx;
  // 1) Self-check prime-derived FIPS 180-4 SHA-256 against "" and "abc".
  uint32_t d_empty[8]{}, d_abc[8]{};
  sha256_msg_kat(nullptr, 0, d_empty);
  if (!sha256_digest_eq_hex(d_empty, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")) return 1;
  const uint8_t abc[3] = {'a', 'b', 'c'};
  sha256_msg_kat(abc, 3, d_abc);
  if (!sha256_digest_eq_hex(d_abc, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")) return 2;

  // 2) Positive-control KAT #1: CyberAxe 41R FUSE-28 witness (unmodified FIPS 180-4 + base core).
  static const uint32_t k41_cv[8] = {
      0xa0845427u, 0x3c3f373du, 0xe9ff29bfu, 0xc6f90092u,
      0x16317adcu, 0xae51506eu, 0xe4000012u, 0x6de0db77u
  };
  static const uint32_t k41_m1[16] = {
      0x0de7d18du, 0x039780f5u, 0x6e7d461au, 0x488f5710u,
      0x3386bd44u, 0x18913cfdu, 0x377ef351u, 0xfa08c899u,
      0x8d952e02u, 0x3da457d9u, 0x7a3baa4cu, 0x9dee4f7cu,
      0xcf44f2b2u, 0x7313181du, 0x10a9763cu, 0xf23902cau
  };
  static const uint32_t k41_m2[16] = {
      0x0de7d18du, 0x039780f5u, 0x6e7d461au, 0x488f5710u,
      0xbb25b907u, 0xfbb03080u, 0x68ee981eu, 0x20e1ccfau,
      0x5c5922d4u, 0x7b4257a5u, 0x7f3ba26cu, 0x8cee6f7cu,
      0x4f44f2b2u, 0x8eef077fu, 0xae145d04u, 0x5bf961bfu
  };
  uint32_t out41[8]{}, out42_fail[8]{};
  int fd = -1, ld = -1;
  if (!sha256_verify_sfs_pair(k41_cv, k41_m1, k41_m2, 41, 26, out41, &fd, &ld)) return 3;
  if (!sha256_digest_eq_hex(out41, "7e329c32621ac7a0b6e5260a4ca33a3643d03847a2e39b76e787b53a8fd81407")) return 4;
  if (fd != 4 || ld != 25) return 5;
  if (sha256_verify_sfs_pair(k41_cv, k41_m1, k41_m2, 42, -1, out42_fail)) return 6;

  FuseCtx k41_ctx{};
  k41_ctx.rounds = 41; k41_ctx.p = 4; k41_ctx.tn = 12; k41_ctx.tp = 15; k41_ctx.kick = 26;
  k41_ctx.dk = 0x00fe07e0u; k41_ctx.xe = 0x01060860u;
  k41_ctx.dw_tn = 0x80000000u; k41_ctx.dw_tn1 = 0x10ffe000u; k41_ctx.dw_tn2 = 0xfb0007e0u;
  k41_ctx.with_s1a = true; k41_ctx.strict_em3 = true;
  uint32_t c41[W_COUNT]{};
  if (!extract_core_from_sfs(k41_cv, k41_m1, 41, 15, c41)) return 7;
  CoreEval e41 = eval_fuse_core(&k41_ctx, c41, 0, 1, nullptr);
  if (!e41.all_hard_ok) return 8;
  // Stage-4 schedule check on 41R W[4]: ds0(W[4]) == tgt_s0_wp.
  if ((s0_fn(k41_m1[4]) - s0_fn(k41_m2[4])) != e41.tgt_s0_wp) return 9;
  // Negative control: 1-bit flips MUST fail exact verification!
  uint32_t bad41[W_COUNT]{};
  std::memcpy(bad41, c41, sizeof(bad41));
  bad41[W_AP3] ^= 1u;
  if (eval_fuse_core(&k41_ctx, bad41, 0, 1, nullptr).all_hard_ok) return 10;
  std::memcpy(bad41, c41, sizeof(bad41));
  bad41[W_EM3] ^= 0x80000000u;
  if (eval_fuse_core(&k41_ctx, bad41, 0, 1, nullptr).s1b_exact_ok) return 11;

  // 3) Positive-control KAT #2: CyberAxe 42R FUSE-29 witness (unmodified FIPS 180-4 + base core).
  static const uint32_t k42_cv[8] = {
      0x53e514ceu, 0x493b6689u, 0x4f739e5cu, 0x7cd8dea8u,
      0xafffaa0du, 0xd6507902u, 0xf47cfbffu, 0xb0c04c85u
  };
  static const uint32_t k42_m1[16] = {
      0xcafaab95u, 0xf06a6f4cu, 0xcc554a8eu, 0x5e7422bbu,
      0xfb5c4dcfu, 0x5f628df0u, 0x18824fc6u, 0x81a89d06u,
      0x1e3584d0u, 0x04a3c844u, 0x3b733a9bu, 0x4e843baeu,
      0x6386f489u, 0x6e32691fu, 0xb4de3856u, 0xff44a7ccu
  };
  static const uint32_t k42_m2[16] = {
      0xcafaab95u, 0xf06a6f4cu, 0xcc554a8eu, 0x5e7422bbu,
      0xfb5c4dcfu, 0xb69d3009u, 0xcaff776eu, 0x388dbbe3u,
      0x525d009cu, 0x702cce48u, 0x3b223a9du, 0x4e043aaeu,
      0xe3873089u, 0x6e30691fu, 0x6162bec8u, 0xd7a700ecu
  };
  uint32_t out42[8]{}, out43_fail[8]{};
  if (!sha256_verify_sfs_pair(k42_cv, k42_m1, k42_m2, 42, 27, out42, &fd, &ld)) return 12;
  if (!sha256_digest_eq_hex(out42, "7de1c76100a2687ca27c259819cbdb9ba39c5bf63da80a4c81b1c8e375d02cdc")) return 13;
  if (fd != 5 || ld != 26) return 14;
  if (sha256_verify_sfs_pair(k42_cv, k42_m1, k42_m2, 43, -1, out43_fail)) return 15;

  FuseCtx k42_ctx{};
  k42_ctx.rounds = 42; k42_ctx.p = 5; k42_ctx.tn = 13; k42_ctx.tp = 16; k42_ctx.kick = 27;
  k42_ctx.dk = 0xe07ffc08u; k42_ctx.xe = 0x21800418u;
  k42_ctx.dw_tn = 0x00020000u; k42_ctx.dw_tn1 = 0x7fffc400u; k42_ctx.dw_tn2 = 0x00800100u;
  k42_ctx.with_s1a = true; k42_ctx.strict_em3 = true;
  uint32_t c42[W_COUNT]{};
  if (!extract_core_from_sfs(k42_cv, k42_m1, 42, 16, c42)) return 16;
  CoreEval e42 = eval_fuse_core(&k42_ctx, c42, 0, 2, nullptr);
  if (!e42.all_hard_ok) return 17;
  if ((s0_fn(k42_m1[5]) - s0_fn(k42_m2[5])) != e42.tgt_s0_wp) return 18;
  uint32_t bad42[W_COUNT]{};
  std::memcpy(bad42, c42, sizeof(bad42));
  bad42[W_EP2] ^= (1u << 23);
  if (eval_fuse_core(&k42_ctx, bad42, 0, 2, nullptr).all_hard_ok) return 19;

  // 4) Verify quotient hash ignores e_m3 (free gauge word) and tracks all 11 core cut words.
  uint64_t lo1 = 0, hi1 = 0, lo2 = 0, hi2 = 0, lo3 = 0, hi3 = 0;
  hash_core_128(42, 27, k42_ctx.dk, k42_ctx.xe, k42_ctx.dw_tn, k42_ctx.dw_tn1, k42_ctx.dw_tn2, c42, false, lo1, hi1);
  uint32_t c42_g[W_COUNT]{};
  std::memcpy(c42_g, c42, sizeof(c42_g));
  c42_g[W_EM3] ^= 0x12345678u;
  hash_core_128(42, 27, k42_ctx.dk, k42_ctx.xe, k42_ctx.dw_tn, k42_ctx.dw_tn1, k42_ctx.dw_tn2, c42_g, false, lo2, hi2);
  if (lo1 != lo2 || hi1 != hi2) return 20;
  c42_g[W_AP0] ^= 1u;
  hash_core_128(42, 27, k42_ctx.dk, k42_ctx.xe, k42_ctx.dw_tn, k42_ctx.dw_tn1, k42_ctx.dw_tn2, c42_g, false, lo3, hi3);
  if (lo1 == lo3 && hi1 == hi3) return 21;

  // 5) Verify GF(2) inverse tables for s0/s1, exact dW[tp], and backward RB s1 compatibility on 41R & 42R.
  if (e41.dw_tp != 0x963fa10bu || e42.dw_tp != 0x66de5144u) return 26;
  const InvSigmaTables &inv = get_inv_sigma();
  const uint32_t tv[4] = {0x12345678u, 0xdeadbeefu, 0x80003c00u, 0xef002000u};
  for (uint32_t x : tv) {
    if (apply_inv_sigma(inv.inv_s0, s0_fn(x)) != x) return 22;
    if (apply_inv_sigma(inv.inv_s1, s1_fn(x)) != x) return 23;
  }
  RbDsResult r41_s1 = rb_ds_prob(1, e41.dw_tp1, (uint32_t) (0u - k41_ctx.dw_tn1), 8192u, 41u, nullptr, nullptr);
  if (!r41_s1.used_bwd || r41_s1.nonzero_samples == 0 || r41_s1.prob <= 0.0) return 24;
  RbDsResult r42_s1 = rb_ds_prob(1, e42.dw_tp1, (uint32_t) (0u - k42_ctx.dw_tn1), 8192u, 42u, nullptr, nullptr);
  if (!r42_s1.used_bwd || r42_s1.nonzero_samples == 0 || r42_s1.prob <= 0.0) return 25;

  return 0;
}

ShamanFiberStatus fuse_tier0(void *vctx, const ShamanTrunkState *st, ShamanCutOut *cut) {
  auto *ctx = static_cast<FuseCtx *>(vctx);
  if (!ctx || !st || !cut) return SHAMAN_FIBER_PASS;
  // Exact carry-realization pruning on a_p3: (a_p3 + DK) ^ a_p3 == xe.
  // Bit b of a_p3 is forced iff d_b != cin_b and b < 31, where cin_b = d_b ^ xe_b.
  int wi = ctx->w_idx[W_AP3];
  if (wi >= 0 && (uint32_t) wi < st->n_words && ctx->words[wi].role == SHAMAN_TRUNK_ROLE_CUT) {
    uint32_t km = st->known_mask[wi];
    uint32_t vb = st->val_bits[wi];
    for (int b = 0; b < 31; b++) {
      if (!((km >> b) & 1u)) continue;
      uint32_t di = (ctx->dk >> b) & 1u;
      uint32_t xi = (ctx->xe >> b) & 1u;
      uint32_t ci = di ^ xi;
      if (di == ci) continue; // a_p3[b] free
      uint32_t cn = ((ctx->dk >> (b + 1)) & 1u) ^ ((ctx->xe >> (b + 1)) & 1u);
      int32_t v = ctx->words[wi].vars[b];
      if (((vb >> b) & 1u) != cn && v > 0 && cut->cap >= 1) {
        cut->lits[0] = ((vb >> b) & 1u) ? -v : v;
        cut->len = 1;
        cut->kind = SHAMAN_CUT_ALGEBRAIC;
        cut->is_forgettable = 0;
        cut->unit_prop_lit = 0;
        ctx->t0_cuts.fetch_add(1, std::memory_order_relaxed);
        return SHAMAN_FIBER_UNSAT_CUT;
      }
    }
  }
  return SHAMAN_FIBER_PASS;
}

ShamanFiberStatus fuse_tier1(void *vctx,
                             const ShamanTrunkState *st,
                             double *fertility_out,
                             uint64_t *trunk_hash64_out,
                             ShamanCutOut *cut,
                             ShamanFiberSurvivor *surv) {
  auto *ctx = static_cast<FuseCtx *>(vctx);
  if (!ctx || !st || !cut) return SHAMAN_FIBER_DROP;
  ctx->t1_checks.fetch_add(1, std::memory_order_relaxed);

  uint32_t vals[W_COUNT]{};
  load_trunk_vals(ctx, st->val_bits, st->n_words, vals);
  uint64_t h_lo = 0, h_hi = 0;
  hash_core_128(ctx->rounds, ctx->kick, ctx->dk, ctx->xe, ctx->dw_tn, ctx->dw_tn1, ctx->dw_tn2,
                vals, ctx->strict_em3, h_lo, h_hi);
  if (trunk_hash64_out) *trunk_hash64_out = h_lo;
  if (surv) surv->trunk_hash64_hi = h_hi;

  uint32_t seed = (uint32_t) (h_lo ^ (h_lo >> 32));
  CoreEval ev = eval_fuse_core(ctx, vals, ctx->kat_mode ? 0u : ctx->tier1_mc, seed, nullptr);

  // Permanent projected algebraic cuts for mathematically exact C1..C5 / S1_A / S1_B violations.
  if (!ev.c1_ok) {
    static const uint32_t sl[1] = {W_AP3};
    ctx->t1_alg_cuts.fetch_add(1, std::memory_order_relaxed);
    if (fertility_out) *fertility_out = -1000.0;
    if (emit_word_cut(ctx, st, sl, 1, true, cut)) return SHAMAN_FIBER_UNSAT_CUT;
    return SHAMAN_FIBER_DROP;
  }
  if (!ev.c5_ok) {
    static const uint32_t sl[3] = {W_AP3, W_AP2, W_AP1};
    ctx->t1_alg_cuts.fetch_add(1, std::memory_order_relaxed);
    if (fertility_out) *fertility_out = -1000.0;
    if (emit_word_cut(ctx, st, sl, 3, true, cut)) return SHAMAN_FIBER_UNSAT_CUT;
    return SHAMAN_FIBER_DROP;
  }
  if (!ev.c4_a_ok || !ev.c3_a_ok || !ev.c2_a_ok || !ev.c3_link_ok ||
      !ev.c4_e_ok || !ev.c3_e_ok || (ctx->with_s1a && !ev.s1a_ok)) {
    static const uint32_t sl[11] = {
        W_AP3, W_AP2, W_AP1, W_AP0, W_AM1, W_AM2,
        W_EP2, W_EP1, W_EP0, W_EM1, W_EM2
    };
    ctx->t1_alg_cuts.fetch_add(1, std::memory_order_relaxed);
    if (fertility_out) *fertility_out = -1000.0;
    if (emit_word_cut(ctx, st, sl, 11, true, cut)) return SHAMAN_FIBER_UNSAT_CUT;
    return SHAMAN_FIBER_DROP;
  }
  if (ctx->strict_em3 && !ev.s1b_exact_ok) {
    static const uint32_t sl[12] = {
        W_AP3, W_AP2, W_AP1, W_AP0, W_AM1, W_AM2,
        W_EP2, W_EP1, W_EP0, W_EM1, W_EM2, W_EM3
    };
    ctx->t1_alg_cuts.fetch_add(1, std::memory_order_relaxed);
    if (fertility_out) *fertility_out = -1000.0;
    if (emit_word_cut(ctx, st, sl, 12, true, cut)) return SHAMAN_FIBER_UNSAT_CUT;
    return SHAMAN_FIBER_DROP;
  }

  // In explicit kat_mode, promote matching witness core into Tier-2 for full FIPS 180-4 verification.
  static const uint32_t sl_all11[11] = {
      W_AP3, W_AP2, W_AP1, W_AP0, W_AM1, W_AM2,
      W_EP2, W_EP1, W_EP0, W_EM1, W_EM2
  };
  static const uint32_t sl_basin[3] = {W_AP3, W_AP2, W_AP1};
  const uint32_t *kick_sl = ctx->kick_basin ? sl_basin : sl_all11;
  const uint32_t kick_n = ctx->kick_basin ? 3u : 11u;

  if (ctx->kat_mode && ctx->has_wit) {
    ctx->t1_promotes.fetch_add(1, std::memory_order_relaxed);
    if (fertility_out) *fertility_out = 1000.0;
    if (surv) {
      surv->valid = 1;
      surv->score = 1000.0;
      surv->trunk_hash64 = h_lo;
      snprintf(surv->metadata_json, sizeof surv->metadata_json,
               "{\"stage\":\"tier1_kat_promote\",\"kernel\":\"%s\",\"rounds\":%d,\"score\":%.2f,\"lp_s0_tp2\":%.1f,\"naf_wp\":%d}",
               ctx->kernel_label.c_str(), ctx->rounds, ev.composite_score, ev.lp_s0_tp2_inst, ev.naf_tgt_wp);
    }
    (void) emit_word_cut(ctx, st, sl_all11, 11, false, cut);
    return SHAMAN_FIBER_PROMOTE;
  }

  // Heuristic / sampled Stage-1/Stage-2 fertility gate (always forgettable DIVERSITY_KICK!).
  if (fertility_out) *fertility_out = ev.composite_score;
  if (ev.composite_score < ctx->tier1_min_fert) {
    ctx->t1_drops.fetch_add(1, std::memory_order_relaxed);
    if (surv) {
      surv->valid = 1;
      surv->score = ev.composite_score;
      surv->trunk_hash64 = h_lo;
      snprintf(surv->metadata_json, sizeof surv->metadata_json,
               "{\"stage\":\"tier1_drop\",\"kernel\":\"%s\",\"score\":%.2f,\"lp_s0_tp2\":%.1f,\"lp_s1_tp1\":%.1f,\"naf_da_tn2\":%d,\"naf_wp\":%d,\"hw_xa\":%d,\"hw_xe\":%d}",
               ctx->kernel_label.c_str(), ev.composite_score, ev.lp_s0_tp2_inst,
               ev.lp_s1_tp1_rb, ev.naf_da_tn2, ev.naf_tgt_wp, ev.hw_xa_tp, ev.hw_xe_tp);
    }
    (void) emit_word_cut(ctx, st, kick_sl, kick_n, false, cut);
    return SHAMAN_FIBER_DROP;
  }

  ctx->t1_promotes.fetch_add(1, std::memory_order_relaxed);
  if (surv) {
    surv->valid = 1;
    surv->score = ev.composite_score;
    surv->trunk_hash64 = h_lo;
    snprintf(surv->metadata_json, sizeof surv->metadata_json,
             "{\"stage\":\"tier1_promote\",\"kernel\":\"%s\",\"score\":%.2f,\"lp_s0_tp2\":%.1f,\"lp_s1_tp1\":%.1f,\"naf_da_tn2\":%d,\"naf_wp\":%d,\"hw_xa\":%d,\"hw_xe\":%d}",
             ctx->kernel_label.c_str(), ev.composite_score, ev.lp_s0_tp2_inst,
             ev.lp_s1_tp1_rb, ev.naf_da_tn2, ev.naf_tgt_wp, ev.hw_xa_tp, ev.hw_xe_tp);
  }
  (void) emit_word_cut(ctx, st, kick_sl, kick_n, false, cut);
  return SHAMAN_FIBER_PROMOTE;
}

ShamanFiberStatus fuse_tier2(void *vctx,
                             const ShamanTrunkSnapshot *snap,
                             ShamanCutOut *cut,
                             ShamanFiberSurvivor *surv,
                             char *witness_json,
                             size_t witness_cap) {
  auto *ctx = static_cast<FuseCtx *>(vctx);
  if (!ctx || !snap) return SHAMAN_FIBER_DROP;
  ctx->t2_sweeps.fetch_add(1, std::memory_order_relaxed);

  uint32_t vals[W_COUNT]{};
  load_trunk_vals(ctx, snap->val_bits, snap->n_words, vals);

  // Mode A: Full unmodified FIPS 180-4 SHA-256 verification for positive-control KAT mode.
  if (ctx->kat_mode && ctx->has_wit) {
    uint32_t exp_core[W_COUNT]{};
    uint32_t out_common[8]{};
    int fd = -1, ld = -1;
    bool sfs_ok = sha256_verify_sfs_pair(ctx->wit_cv, ctx->wit_m1, ctx->wit_m2,
                                         ctx->rounds, ctx->kick, out_common, &fd, &ld);
    bool core_match = extract_core_from_sfs(ctx->wit_cv, ctx->wit_m1, ctx->rounds, ctx->tp, exp_core) &&
                      (std::memcmp(exp_core, vals, sizeof(exp_core)) == 0);
    CoreEval ev = eval_fuse_core(ctx, vals, ctx->tier2_mc, snap->trunk_hash64 ^ 0x4B4154u, snap);
    bool s1b_ok = ev.s1b_exact_ok;
    if (sfs_ok && core_match && ev.all_hard_ok && s1b_ok) {
      if (witness_json && witness_cap > 0) {
        char dhex[65]{};
        for (int i = 0; i < 8; i++) snprintf(dhex + i * 8, 9, "%08x", out_common[i]);
        snprintf(witness_json, witness_cap,
                 "{\"kernel\":\"%s\",\"rounds\":%d,\"kick\":%d,\"first_diff\":%d,\"last_diff\":%d,"
                 "\"digest\":\"%s\",\"core_ok\":true,\"s1a_ok\":true,\"s1b_exact_ok\":true,"
                 "\"score\":%.4f,\"lp_s0_tp2_inst\":%.2f,\"lp_s1_tp1_rb\":%.2f,\"lp_wp_peak\":%.2f,\"verified\":true}",
                 ctx->kernel_label.c_str(), ctx->rounds, ctx->kick, fd, ld, dhex,
                 ev.composite_score, ev.lp_s0_tp2_inst, ev.lp_s1_tp1_rb, ev.lp_wp_peak);
      }
      write_export_record(ctx, "KAT_VERIFIED_WIN", snap->trunk_hash64, snap->trunk_hash64_hi, vals, ev);
      if (surv) {
        surv->valid = 1;
        surv->score = 10000.0;
        surv->trunk_hash64 = snap->trunk_hash64;
        surv->trunk_hash64_hi = snap->trunk_hash64_hi;
        surv->has_witness_trunk = 1;
        for (uint32_t w = 0; w < snap->n_words && w < SHAMAN_FIBER_MAX_TRUNK_WORDS; w++) {
          surv->witness_known_mask[w] = snap->known_mask[w];
          surv->witness_val_bits[w] = snap->val_bits[w];
        }
        snprintf(surv->metadata_json, sizeof surv->metadata_json,
                 "{\"stage\":\"tier2_kat_win\",\"kernel\":\"%s\",\"rounds\":%d,\"score\":%.2f,\"verified\":true}",
                 ctx->kernel_label.c_str(), ctx->rounds, ev.composite_score);
      }
      return SHAMAN_FIBER_SAT_WIN;
    }
    if (surv) {
      surv->valid = 1;
      surv->exhaustive = 0;
      surv->score = -1000.0;
      surv->trunk_hash64 = snap->trunk_hash64;
      snprintf(surv->metadata_json, sizeof surv->metadata_json,
               "{\"stage\":\"tier2_kat_reject\",\"sfs_ok\":%s,\"core_match\":%s,\"all_hard_ok\":%s,\"s1b_ok\":%s}",
               sfs_ok ? "true" : "false", core_match ? "true" : "false",
               ev.all_hard_ok ? "true" : "false", s1b_ok ? "true" : "false");
    }
    return SHAMAN_FIBER_DROP;
  }

  // Mode B: Deep C99 Stage-1/Stage-2 backward-cascade & Stage-4 W[p] fertility sweep.
  bool cancelled = false;
  CoreEval ev = eval_fuse_core(ctx, vals, ctx->tier2_mc, snap->trunk_hash64, snap, &cancelled);
  if (cancelled) {
    if (surv) {
      surv->valid = 1;
      surv->exhaustive = 0;
      surv->score = 0.0;
      surv->trunk_hash64 = snap->trunk_hash64;
      snprintf(surv->metadata_json, sizeof surv->metadata_json, "{\"stage\":\"tier2_cancelled\"}");
    }
    return SHAMAN_FIBER_DROP;
  }

  const bool kept = ev.all_hard_ok && (ev.composite_score >= ctx->tier2_min_score);
  if (kept) {
    ctx->t2_kept.fetch_add(1, std::memory_order_relaxed);
    write_export_record(ctx, "FERTILE_BASE_CORE", snap->trunk_hash64, snap->trunk_hash64_hi, vals, ev);
  } else {
    ctx->t2_kicked.fetch_add(1, std::memory_order_relaxed);
  }

  // Always return a projected diversity kick on the 11 role=cut core words if rejected
  // (never permanent ALGEBRAIC for sampled/heuristic fertility checks!).
  if (!kept && cut && cut->lits && cut->cap > 0) {
    ShamanTrunkState st_view{};
    st_view.n_words = snap->n_words;
    st_view.known_mask = snap->known_mask;
    st_view.val_bits = snap->val_bits;
    st_view.trigger_id = UINT32_MAX;
    static const uint32_t sl_all11[11] = {
        W_AP3, W_AP2, W_AP1, W_AP0, W_AM1, W_AM2,
        W_EP2, W_EP1, W_EP0, W_EM1, W_EM2
    };
    static const uint32_t sl_basin[3] = {W_AP3, W_AP2, W_AP1};
    (void) emit_word_cut(ctx, &st_view, ctx->kick_basin ? sl_basin : sl_all11,
                         ctx->kick_basin ? 3u : 11u, false, cut);
  }

  if (surv) {
    surv->valid = 1;
    // Heuristic / RB-sampled backward-cascade scoring is NOT an exhaustive UNSAT proof.
    surv->exhaustive = 0;
    surv->score = ev.composite_score;
    surv->trunk_hash64 = snap->trunk_hash64;
    surv->trunk_hash64_hi = snap->trunk_hash64_hi;
    snprintf(surv->metadata_json, sizeof surv->metadata_json,
             "{\"stage\":\"%s\",\"kernel\":\"%s\",\"rounds\":%d,\"score\":%.2f,"
             "\"lp_s0_tp2\":%.1f,\"lp_s1_tp1\":%.1f,\"s1_nz\":%u,\"lp_s1_tp\":%.1f,\"s1_tp_nz\":%u,"
             "\"lp_da_tn1\":%.1f,\"naf_da_tn2\":%d,\"naf_wp\":%d,\"hw_xa\":%d,\"hw_xe\":%d,\"ch_tn2\":%d,"
             "\"w1_tp2\":\"0x%08x\",\"dw_tp1\":\"0x%08x\",\"dw_tp\":\"0x%08x\",\"tgt_wp\":\"0x%08x\"}",
             kept ? "tier2_fertile_kept" : "tier2_low_fert_kick",
             ctx->kernel_label.c_str(), ctx->rounds, ev.composite_score,
             ev.lp_s0_tp2_inst, ev.lp_s1_tp1_rb, ev.s1_rb_nz, ev.lp_s1_tp_rb, ev.s1_tp_nz,
             ev.lp_da_tn1, ev.naf_da_tn2, ev.naf_tgt_wp, ev.hw_xa_tp, ev.hw_xe_tp, ev.ch_slots_tn2,
             ev.w1_tp2, ev.dw_tp1, ev.dw_tp, ev.tgt_s0_wp);
  }
  return SHAMAN_FIBER_DROP;
}

void fuse_cancel(void *vctx) {
  auto *ctx = static_cast<FuseCtx *>(vctx);
  if (ctx) ctx->cancel_flag.store(1u, std::memory_order_release);
}

void fuse_shutdown(void *vctx) {
  auto *ctx = static_cast<FuseCtx *>(vctx);
  if (!ctx) return;
  if (ctx->export_fp) {
    std::fclose(ctx->export_fp);
    ctx->export_fp = nullptr;
  }
  std::fprintf(stderr,
               "fiber_fuse_sfs_mitm summary: kernel=%s R=%d kick=%d t0_cuts=%llu t1_checks=%llu "
               "t1_alg=%llu t1_drops=%llu t1_promotes=%llu t2_sweeps=%llu t2_kept=%llu t2_kicked=%llu\n",
               ctx->kernel_label.c_str(), ctx->rounds, ctx->kick,
               (unsigned long long) ctx->t0_cuts.load(std::memory_order_relaxed),
               (unsigned long long) ctx->t1_checks.load(std::memory_order_relaxed),
               (unsigned long long) ctx->t1_alg_cuts.load(std::memory_order_relaxed),
               (unsigned long long) ctx->t1_drops.load(std::memory_order_relaxed),
               (unsigned long long) ctx->t1_promotes.load(std::memory_order_relaxed),
               (unsigned long long) ctx->t2_sweeps.load(std::memory_order_relaxed),
               (unsigned long long) ctx->t2_kept.load(std::memory_order_relaxed),
               (unsigned long long) ctx->t2_kicked.load(std::memory_order_relaxed));
  delete ctx;
}

const ShamanFiberPluginV1 kPlugin = {
    SHAMAN_FIBER_ABI_VERSION,
    "fiber_fuse_sfs_mitm",
    "1.0.0",
    fuse_init,
    fuse_kat_selftest,
    fuse_tier0,
    fuse_tier1,
    fuse_tier2,
    fuse_shutdown,
    (uint32_t) sizeof(ShamanFiberPluginV1),
    SHAMAN_FIBER_FLAG_TIER01_THREAD_SAFE,
    fuse_cancel,
};

} // namespace

extern "C" const ShamanFiberPluginV1 *shaman_fiber_plugin_v1(void) {
  return &kPlugin;
}
