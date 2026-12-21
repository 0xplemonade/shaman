// plugins/fiber_sha256_w79_voltron.cpp -- Closed-Loop Wave-79 <75g R=39
// Voltron Fiber Oracle v2 Plugin for shaman (Fiber Oracle v1 dlopen ABI).
//
// Embeds the thread-safe Wave-78/79 closer_v7p5_voltron engine:
//   - M1: Audited 0-FN ok26 / dW11 & W11L ALL_W24 screen
//   - M2: F3_r13 Stage-4 pre-EL10 16->6 DP (272 B L1 LUTs)
//   - M3: F2_ac+M9_u2 Stage-5 filter (199.4x m4pass kill on kat190324)
//   - M4: CyberAxe b=18->25..31 gap-jump (82.5% live / 96.95% baseline kill)
//   - M5: Exact zero-dup d12 + 4-state (bw, c10) T=0 Inverse-MITM
//
// Unlocked <75g invariants (configurable via c fiber_meta / --fiber-args):
//   - min_e12_00 = 0 (no legacy e12_00 >= 14 trap)
//   - hw(xA10) in [1..4] (unlocked from legacy fixed xA10 == 0x2000)
//   - hw(xA14) in [1..3] and xA14[31] == 1 (zero-carry MSB law)
//   - max_he12 = 22 (unlocked)
//   - Supports E202 (dE16 == 0xffffe202, w16[13] == 1, mc <= 10) and B104 (mc >= 11)
//   - Skips ctz(xE12) == 6 freeze theorem when forbid_ctz12_6=1
//
// Smart CDCL Feedback Loop:
//   - Keys cap state on block_mode (default `cap6` = (AL14, AR14, AL15, AR15, AL16, AR16);
//     optional `cap6_e16`, `cap6_w16`, `cap6_e12`, `cap14`, `trunk7`).
//   - When a candidate cap finishes with s2L == 0 (or da6 == 0 when block_on=da6, or dp4 == 0
//     when block_on=dp4), marks the cap DEAD and injects a forgettable blocking/diversity
//     clause (SHAMAN_CUT_DIVERSITY_KICK, is_forgettable=1) on those core variables back into
//     CaDiCaL so SHAMAN explores strictly fresh distinct caps without clone collapse and
//     never wastes cycles re-deriving dead caps.
//   - Always sets surv->exhaustive = 0 so bounded probes never cause false UNSAT.
//
// Boot KAT:
//   1. Runs closer_v7p5_lib_selftest_voltron() (must return 0).
//   2. Runs embedded Voltron closer on kat190324 (--voltron=1, --allow-carried-w12=1,
//      --allow-carried-w24-w11=1, --joint-s1=1, --joint-e8=1) and asserts exact
//      124/124 wins and 124/124 full39, w61b_fail == 0, dw12_fail == 0,
//      dp12_ht_collisions == 0, independent unmodified FIPS-180-4 Steps 0..38 replay,
//      and 1-bit corruption rejection.
//
// Credits & explicit attribution:
//   - Lamb (@lamb356): Waves 64-79 E202, w16[13]=1, mc<=10, ctz=0, JointE8DP,
//     F3_r13/F2_ac+M9_u2, exact 4-state (bw, c10) T=0 Inverse-MITM, P1_R1.
//   - Dariia Porechna (@dariolina, valid Yukon submission
//     ef0e26f8-c821-488c-9326-8eaf0b223028): SHA-256 Double-Claw / <2^80 track.
//   - CyberAxe (@Jbenisek): start_step=13 6-stage zero-rotation closer,
//     xA14[31]==1 zero-carry MSB law, b=18->25..31 gap-jump, unconstrained xE15.

#include "shaman_fiber_oracle.h"
#include "closer_v7p5_embed.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <sstream>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

constexpr uint32_t H32 = 0x80000000u;
constexpr uint32_t Z0 = 0x06020000u;

constexpr uint32_t K39[39] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu
};

constexpr uint32_t S17_GEN_MASK[25] = {
    (1u << 0), (1u << 2), (1u << 4), (1u << 5), (1u << 7),
    (1u << 9), (1u << 11), (1u << 12), (1u << 13), (1u << 15),
    (1u << 17), (1u << 18), (1u << 19), (1u << 21), (1u << 23),
    (1u << 25), (1u << 26), (1u << 28), (1u << 30),
    (1u << 10) | (1u << 27),
    (1u << 3) | (1u << 14),
    (1u << 22) | (1u << 29),
    (1u << 1) | (1u << 24),
    (1u << 6) | (1u << 8),
    (1u << 16) | (1u << 20),
};

// Embedded KAT190324 vector (expected: 124/124 wins, 124/124 full39 with Voltron + carried-W12/W24/W11).
constexpr uint32_t KAT190324_W14[14] = {
    0x305a4209u, 0xb0524249u, 0x16dfa319u, 0x36d3a159u,
    0xcd420365u, 0xc7400365u, 0xc23b42b3u,
    0x2d879805u, 0x0d879805u, 0x64ada895u, 0x64adaa95u,
    0xa43dfa5cu, 0xa538c25fu, 0x4034517du
};

inline uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
inline uint32_t S0(uint32_t x) { return rotr32(x, 2) ^ rotr32(x, 13) ^ rotr32(x, 22); }
inline uint32_t S1(uint32_t x) { return rotr32(x, 6) ^ rotr32(x, 11) ^ rotr32(x, 25); }
inline uint32_t s0(uint32_t x) { return rotr32(x, 7) ^ rotr32(x, 18) ^ (x >> 3); }
inline uint32_t s1(uint32_t x) { return rotr32(x, 17) ^ rotr32(x, 19) ^ (x >> 10); }
inline uint32_t ch32(uint32_t e, uint32_t f, uint32_t g) { return (e & f) ^ (~e & g); }
inline uint32_t maj32(uint32_t a, uint32_t b, uint32_t c) { return (a & b) ^ (a & c) ^ (b & c); }
inline int pop32(uint32_t x) { return __builtin_popcount(x); }
inline int ctz32(uint32_t x) { return x ? __builtin_ctz(x) : 32; }

struct Sha256 {
  uint32_t h[8];
  uint8_t buf[64];
  uint64_t total = 0;
  size_t blen = 0;

  Sha256() {
    h[0] = 0x6a09e667u; h[1] = 0xbb67ae85u; h[2] = 0x3c6ef372u; h[3] = 0xa54ff53au;
    h[4] = 0x510e527fu; h[5] = 0x9b05688cu; h[6] = 0x1f83d9abu; h[7] = 0x5be0cd19u;
  }

  void compress(const uint8_t b[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
      w[i] = ((uint32_t) b[4 * i] << 24) | ((uint32_t) b[4 * i + 1] << 16) |
             ((uint32_t) b[4 * i + 2] << 8) | (uint32_t) b[4 * i + 3];
    }
    for (int i = 16; i < 64; i++) {
      w[i] = w[i - 16] + s0(w[i - 15]) + w[i - 7] + s1(w[i - 2]);
    }
    uint32_t a = h[0], bb = h[1], c = h[2], d = h[3];
    uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
    static constexpr uint32_t K64[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    for (int i = 0; i < 64; i++) {
      uint32_t t1 = hh + S1(e) + ch32(e, f, g) + K64[i] + w[i];
      uint32_t t2 = S0(a) + maj32(a, bb, c);
      hh = g; g = f; f = e; e = d + t1;
      d = c; c = bb; bb = a; a = t1 + t2;
    }
    h[0] += a; h[1] += bb; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }

  void update(const void *p, size_t n) {
    const uint8_t *s = static_cast<const uint8_t *>(p);
    total += n;
    while (n > 0) {
      size_t take = std::min(n, 64 - blen);
      std::memcpy(buf + blen, s, take);
      blen += take;
      s += take;
      n -= take;
      if (blen == 64) { compress(buf); blen = 0; }
    }
  }

  void update_u32(uint32_t v) {
    uint8_t b[4] = {
        (uint8_t) (v & 0xffu), (uint8_t) ((v >> 8) & 0xffu),
        (uint8_t) ((v >> 16) & 0xffu), (uint8_t) ((v >> 24) & 0xffu)
    };
    update(b, 4);
  }

  void final128(uint64_t &lo, uint64_t &hi) {
    uint64_t bits = total * 8ULL;
    uint8_t pad = 0x80u, zero = 0x00u;
    update(&pad, 1);
    while (blen != 56) update(&zero, 1);
    uint8_t len_be[8];
    for (int i = 0; i < 8; i++) len_be[i] = (uint8_t) ((bits >> ((7 - i) * 8)) & 0xffu);
    update(len_be, 8);
    lo = ((uint64_t) h[0] << 32) | h[1];
    hi = ((uint64_t) h[2] << 32) | h[3];
  }
};

struct Key128 {
  uint64_t lo = 0;
  uint64_t hi = 0;
  bool operator==(const Key128 &o) const { return lo == o.lo && hi == o.hi; }
};

struct Key128Hash {
  size_t operator()(const Key128 &k) const noexcept {
    uint64_t x = k.lo ^ (k.hi * 0x9E3779B97F4A7C15ULL + (k.lo << 6) + (k.lo >> 2));
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return (size_t) x;
  }
};

// Independent unmodified FIPS-180-4 Steps 0..38 verifier (zero-trust check).
bool fips180_4_verify_win(const uint32_t cv[8], const uint32_t mL[16], const uint32_t mR[16],
                          bool &full39_out) {
  full39_out = false;
  uint32_t wL[39], wR[39];
  for (int i = 0; i < 16; i++) { wL[i] = mL[i]; wR[i] = mR[i]; }
  for (int i = 16; i < 39; i++) {
    wL[i] = s1(wL[i - 2]) + wL[i - 7] + s0(wL[i - 15]) + wL[i - 16];
    wR[i] = s1(wR[i - 2]) + wR[i - 7] + s0(wR[i - 15]) + wR[i - 16];
  }
  uint32_t aL = cv[0], bL = cv[1], cL = cv[2], dL = cv[3];
  uint32_t eL = cv[4], fL = cv[5], gL = cv[6], hL = cv[7];
  uint32_t aR = cv[0], bR = cv[1], cR = cv[2], dR = cv[3];
  uint32_t eR = cv[4], fR = cv[5], gR = cv[6], hR = cv[7];
  uint32_t AL[39], EL[39], AR[39], ER[39];
  for (int t = 0; t < 39; t++) {
    uint32_t t1L = hL + S1(eL) + ch32(eL, fL, gL) + K39[t] + wL[t];
    uint32_t t2L = S0(aL) + maj32(aL, bL, cL);
    hL = gL; gL = fL; fL = eL; eL = dL + t1L;
    dL = cL; cL = bL; bL = aL; aL = t1L + t2L;
    AL[t] = aL; EL[t] = eL;

    uint32_t t1R = hR + S1(eR) + ch32(eR, fR, gR) + K39[t] + wR[t];
    uint32_t t2R = S0(aR) + maj32(aR, bR, cR);
    hR = gR; gR = fR; fR = eR; eR = dR + t1R;
    dR = cR; cR = bR; bR = aR; aR = t1R + t2R;
    AR[t] = aR; ER[t] = eR;
  }
  for (int t = 0; t < 8; t++) {
    if (AL[t] != AR[t] || EL[t] != ER[t]) return false;
  }
  if (AL[17] != AR[17] || (AR[18] - AL[18]) != H32 || EL[18] != ER[18]) return false;
  static constexpr int quiet[8] = {18, 19, 20, 21, 22, 23, 25, 27};
  for (int q : quiet) {
    if (wR[q] != wL[q]) return false;
  }
  if ((wR[24] - wL[24]) != Z0) return false;
  if ((s0(wR[16]) - s0(wL[16])) != (uint32_t)(0u - Z0)) return false;
  if ((s0(wR[17]) - s0(wL[17])) != (uint32_t)(0u - (wR[16] - wL[16]))) return false;
  if (((wR[12] - wL[12]) + (s1(wR[17]) - s1(wL[17]))) != 0u) return false;

  bool f39 = ((wR[26] - wL[26]) == H32);
  for (int t = 27; t < 39 && f39; t++) {
    if (wR[t] != wL[t]) f39 = false;
  }
  full39_out = f39;
  return true;
}

inline Key128 hash_cap6(const uint32_t w14[14]) {
  // Canonical 6-word cap key: (AL14, AR14, AL15, AR15, AL16, AR16)
  Sha256 sha;
  sha.update("W79C6", 5);
  for (int i = 0; i < 6; i++) sha.update_u32(w14[i]);
  Key128 k;
  sha.final128(k.lo, k.hi);
  if (k.hi == 0) k.hi = 1;
  return k;
}

inline Key128 hash_w14_full(const uint32_t w14[14]) {
  Sha256 sha;
  sha.update("W79W14", 6);
  for (int i = 0; i < 14; i++) sha.update_u32(w14[i]);
  Key128 k;
  sha.final128(k.lo, k.hi);
  if (k.hi == 0) k.hi = 1;
  return k;
}

std::string get_meta(const ShamanTrunkSchema *schema, const char *key) {
  for (uint32_t i = 0; i < schema->n_meta; i++) {
    if (schema->meta_keys[i] && std::strcmp(schema->meta_keys[i], key) == 0) {
      return schema->meta_vals[i] ? std::string(schema->meta_vals[i]) : std::string();
    }
  }
  return {};
}

bool parse_arg_str(const char *args, const char *key, std::string &out) {
  if (!args || !*args) return false;
  std::string s(args);
  std::string prefix = std::string(key) + "=";
  size_t pos = 0;
  while (pos < s.size()) {
    size_t comma = s.find(',', pos);
    std::string item = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
    if (item.rfind(prefix, 0) == 0) {
      out = item.substr(prefix.size());
      return true;
    }
    if (comma == std::string::npos) break;
    pos = comma + 1;
  }
  return false;
}

bool parse_arg_u64(const char *args, const char *key, uint64_t &out) {
  std::string v;
  if (!parse_arg_str(args, key, v) || v.empty()) return false;
  char *ep = nullptr;
  unsigned long long x = std::strtoull(v.c_str(), &ep, 0);
  if (ep == v.c_str() || *ep != '\0') return false;
  out = (uint64_t) x;
  return true;
}

bool parse_arg_i64(const char *args, const char *key, int64_t &out) {
  std::string v;
  if (!parse_arg_str(args, key, v) || v.empty()) return false;
  char *ep = nullptr;
  long long x = std::strtoll(v.c_str(), &ep, 0);
  if (ep == v.c_str() || *ep != '\0') return false;
  out = (int64_t) x;
  return true;
}

bool parse_arg_double(const char *args, const char *key, double &out) {
  std::string v;
  if (!parse_arg_str(args, key, v) || v.empty()) return false;
  char *ep = nullptr;
  double x = std::strtod(v.c_str(), &ep);
  if (ep == v.c_str() || *ep != '\0' || !std::isfinite(x)) return false;
  out = x;
  return true;
}

bool write_line_append(const std::string &path, const std::string &line, std::mutex &mu) {
  if (path.empty()) return true;
  std::lock_guard<std::mutex> lk(mu);
  int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC | O_NOFOLLOW, 0644);
  if (fd < 0) return false;
  const char *p = line.data();
  size_t rem = line.size();
  while (rem > 0) {
    ssize_t n = ::write(fd, p, rem);
    if (n < 0) {
      if (errno == EINTR) continue;
      ::close(fd);
      return false;
    }
    p += n;
    rem -= (size_t) n;
  }
  ::close(fd);
  return true;
}

enum BlockMode : uint8_t {
  BM_CAP6 = 0,       // (AL14, AR14, AL15, AR15, AL16, AR16)
  BM_CAP6_E16 = 1,   // cap6 + (EL16, ER16)
  BM_CAP6_W16 = 2,   // cap6 + WL16
  BM_CAP6_E12 = 3,   // cap6 + (EL12, ER12)
  BM_CAP14 = 4,      // all 14 words (AL14..WL17)
  BM_TRUNK7 = 5,     // legacy 7-word trunk (AL17, AL16, AR16, EL17, ER17, EL16, ER16)
};

enum BlockOn : uint8_t {
  BO_S2 = 0,         // kill when s2_leaves == 0
  BO_DA6 = 1,        // kill when s2_leaves == 0 || s3_sat (da6) == 0
  BO_DP4 = 2,        // kill when s4_dp4_pass == 0
};

struct CapRec {
  enum State : uint8_t {
    ST_PROBING = 0,
    ST_DEAD = 1,
    ST_FERTILE = 2,
    ST_DONE = 3
  };
  State state = ST_PROBING;
  uint32_t budget_m = 0;
  uint32_t emitted = 0;
  uint32_t probed = 0;
  uint32_t inflight = 0;
  uint32_t best_tier = 0;  // 0=dead, 1=s2, 2=da6/s3_sat, 3=ge20, 4=dp4, 5=win
  uint64_t best_s2 = 0;
  uint64_t best_da6 = 0;
  uint64_t best_ge20 = 0;
  uint64_t best_dp4 = 0;
  std::unordered_set<uint64_t> seen_e15;
  bool dead_kick_broadcast = false;
};

struct HandlePool {
  std::mutex mu;
  std::vector<CloserV75Handle *> free_list;

  CloserV75Handle *acquire() {
    {
      std::lock_guard<std::mutex> lk(mu);
      if (!free_list.empty()) {
        CloserV75Handle *h = free_list.back();
        free_list.pop_back();
        return h;
      }
    }
    return closer_v7p5_handle_create();
  }

  void release(CloserV75Handle *h) {
    if (!h) return;
    std::lock_guard<std::mutex> lk(mu);
    free_list.push_back(h);
  }

  ~HandlePool() {
    for (auto *h : free_list) closer_v7p5_handle_destroy(h);
    free_list.clear();
  }
};

struct W79Ctx {
  // Word index map into schema->words[]
  int idx_AL14 = -1, idx_AR14 = -1, idx_AL15 = -1, idx_AR15 = -1;
  int idx_AL16 = -1, idx_AR16 = -1, idx_AL17 = -1;
  int idx_EL15 = -1, idx_ER15 = -1, idx_EL16 = -1, idx_ER16 = -1;
  int idx_EL17 = -1, idx_ER17 = -1, idx_WL17 = -1;
  int idx_AL8 = -1, idx_AR8 = -1, idx_AL9 = -1, idx_AR9 = -1;
  int idx_AL10 = -1, idx_AR10 = -1, idx_AL11 = -1, idx_AR11 = -1;
  int idx_EL12 = -1, idx_ER12 = -1, idx_EL14 = -1, idx_ER14 = -1;
  int idx_WL16 = -1, idx_WR16 = -1, idx_S17G = -1;
  std::vector<ShamanTrunkWord> words;

  // Unlocked Wave-79 <75g DNA constraints (overridable via c fiber_meta / --fiber-args)
  uint32_t hw_a14_min = 1, hw_a14_max = 3;
  bool require_xa14_msb1 = true;
  uint32_t hw_a10_min = 1, hw_a10_max = 4;
  uint32_t hw_e14_max = 2;
  uint32_t hw_e16_max = 5;
  uint32_t max_he12 = 22;
  uint32_t min_e12_00 = 0;         // UNLOCKED (<75g: NO e12_00 >= 14 trap!)
  bool forbid_ctz12_6 = true;      // Lamb freeze theorem: ctz(xE12) == 6
  int ctz_e12_max = -1;            // -1 = unconstrained; 0 for E202, 2/3 for B104
  int w16_b13_req = -1;            // -1 = unconstrained; 1 for E202
  bool has_de16_exact = false;
  uint32_t de16_exact = 0u;
  bool require_xor4 = false;
  int hw_e15_max = -1;             // -1 = unconstrained

  // closer_v7p5_voltron probe config
  uint32_t probe_rr = 1;           // 1 => orig W17L fast exact check (or >1 to reroll)
  double probe_max_secs = 2.0;
  int probe_max_he12 = 22;
  int probe_min_he11 = 18;
  int probe_req_odd = 1;
  int probe_e15_lns = 0;
  int probe_allow_car = 1;
  int probe_allow_car_w24_w11 = 1;
  int probe_joint_s1 = 1;
  int probe_joint_e8 = 1;
  int probe_w17_lns = 1;
  int probe_s1_joint = 1;
  int probe_s1_block = 4096;
  int probe_pref_s14_neg_s12 = 1;
  int probe_pref_pos21 = 0;
  int probe_require_full39 = 0;
  int ok26_screen = 1;
  int f3_r13 = 1;
  int f2_ac = 1;
  int gapjump = 1;
  int mitm4 = 1;
  int mitm4_d12_nonzero = 1;
  int f3_ac_r11_b31 = 1;
  int zeff_screen = 1;
  int v76_b0_parity = 1;
  int v76_ctz_prefix = 1;
  int v76_r12_r11_dp8 = 1;
  int v77_r10_dp64 = 1;
  int v77_r10_pre4 = 1;
  int v77_r10_dch_enum_lim = 0;
  int v77_dch10_b31 = 1;
  uint64_t lim11 = 65536ULL, lim10 = 65536ULL, lim9 = 16384ULL, lim8 = 64ULL, lim_dp12 = 32ULL;

  // Smart CDCL feedback configuration
  BlockMode block_mode = BM_CAP6;
  BlockOn block_on = BO_S2;
  uint32_t m_s2 = 4;               // E15 cousins budget on s2L > 0 (1 = probe cap once)
  uint32_t m_da6 = 16;             // s3_sat (da6) > 0
  uint32_t m_ge20 = 40;            // ge20_w16 > 0
  uint32_t m_dp4 = 200;            // dp4 > 0
  bool full_cap_always = false;    // 1 => always block cap key even when fertile
  bool alg_block_dead = false;     // 1 => emit permanent (is_forgettable=0) SHAMAN_CUT_ALGEBRAIC cap6 block (taint-tracked -> no false UNSAT!)
  bool sync_probe = false;         // 1 => run Voltron closer inline inside Tier-1
  bool kat_fast = false;
  bool use_w17_lock = true;

  std::string goldmine_ledger;
  std::string caps_log;
  std::string stats_file;
  std::string cohort = "CH18V18";

  // Thread-safe runtime state
  HandlePool handles;
  std::mutex mu;
  std::unordered_map<Key128, CapRec, Key128Hash> caps;
  std::unordered_set<Key128, Key128Hash> seen_w14;
  std::atomic<bool> cancel_req{false};

  std::mutex gm_log_mu;
  std::mutex caps_log_mu;

  // Telemetry counters
  std::atomic<uint64_t> t1_calls{0};
  std::atomic<uint64_t> dna_ok{0};
  std::atomic<uint64_t> dna_fail{0};
  std::atomic<uint64_t> dup_w14{0};
  std::atomic<uint64_t> dup_e15{0};
  std::atomic<uint64_t> dead_short_circuit{0};
  std::atomic<uint64_t> done_short_circuit{0};
  std::atomic<uint64_t> block_kicks_t1{0};
  std::atomic<uint64_t> block_kicks_t2{0};
  std::atomic<uint64_t> storm_e15_kicks{0};
  std::atomic<uint64_t> t2_probed{0};
  std::atomic<uint64_t> t2_dead{0};
  std::atomic<uint64_t> t2_nz_s2{0};
  std::atomic<uint64_t> t2_nz_da6{0};
  std::atomic<uint64_t> t2_nz_ge20{0};
  std::atomic<uint64_t> t2_nz_dp4{0};
  std::atomic<uint64_t> t2_tot_s2_leaves{0};
  std::atomic<uint64_t> t2_tot_da6{0};
  std::atomic<uint64_t> t2_tot_ge20{0};
  std::atomic<uint64_t> t2_tot_dp4{0};
  std::atomic<uint64_t> t2_tot_m4pass{0};
  std::atomic<uint64_t> t2_tot_dp12{0};
  std::atomic<uint64_t> t2_tot_b9{0};
  std::atomic<uint64_t> t2_tot_m9{0};
  std::atomic<uint64_t> t2_tot_f3_kills{0};
  std::atomic<uint64_t> t2_tot_f2_kills{0};
  std::atomic<uint64_t> t2_tot_f2u2_kills{0};
  std::atomic<uint64_t> t2_tot_gj_kills{0};
  std::atomic<uint64_t> t2_tot_mitm4_calls{0};
  std::atomic<uint64_t> t2_tot_mitm4_nz{0};
  std::atomic<uint64_t> t2_tot_f3ac_kills{0};
  std::atomic<uint64_t> t2_tot_zeff_kills{0};
  std::atomic<uint64_t> t2_tot_v76_b0_kills{0};
  std::atomic<uint64_t> t2_tot_v76_ctz_kills{0};
  std::atomic<uint64_t> t2_tot_v76_dp8_kills{0};
  std::atomic<uint64_t> t2_tot_v77_r10dp64_kills{0};
  std::atomic<uint64_t> t2_tot_v77_r10pre4_kills{0};
  std::atomic<uint64_t> t2_tot_v77_r10enum_kills{0};
  std::atomic<uint64_t> t2_tot_v77_dch10_kills{0};
  std::atomic<uint64_t> t2_tot_wins{0};
  std::atomic<uint64_t> t2_tot_full39{0};
  std::atomic<uint64_t> t2_fips_fp{0};
  std::atomic<uint64_t> t2_w61b_fail{0};
  std::atomic<uint64_t> t2_dw12_fail{0};
  std::atomic<uint64_t> t2_timed_out{0};
  std::atomic<uint64_t> t2_cancelled{0};
  std::atomic<uint64_t> t2_probe_us{0};
  std::atomic<uint32_t> t2_max_hw{0};
  std::atomic<uint32_t> t2_max_odd{0};
  std::atomic<uint64_t> kat_wins{0};
  std::atomic<uint64_t> kat_full39{0};
  std::atomic<int> kat_selftest_rc{99};
  double kat_wall_s = 0.0;
};

void extract_cap(const W79Ctx *ctx, const uint32_t *vb, uint32_t n_words,
                 uint32_t w14[14], uint32_t &w17_lock) {
  auto getw = [&](int idx) -> uint32_t {
    return (idx >= 0 && (uint32_t) idx < n_words) ? vb[idx] : 0u;
  };
  w14[0] = getw(ctx->idx_AL14);
  w14[1] = getw(ctx->idx_AR14);
  w14[2] = getw(ctx->idx_AL15);
  w14[3] = getw(ctx->idx_AR15);
  w14[4] = getw(ctx->idx_AL16);
  w14[5] = getw(ctx->idx_AR16);
  w14[6] = getw(ctx->idx_AL17);
  w14[7] = getw(ctx->idx_EL15);
  w14[8] = getw(ctx->idx_ER15);
  w14[9] = getw(ctx->idx_EL16);
  w14[10] = getw(ctx->idx_ER16);
  w14[11] = getw(ctx->idx_EL17);
  w14[12] = getw(ctx->idx_ER17);
  w14[13] = getw(ctx->idx_WL17);

  w17_lock = 0u;
  if (ctx->use_w17_lock && ctx->idx_S17G >= 0 && (uint32_t) ctx->idx_S17G < n_words) {
    uint32_t gbits = vb[ctx->idx_S17G];
    for (int i = 0; i < 25; i++) {
      if ((gbits >> i) & 1u) w17_lock |= S17_GEN_MASK[i];
    }
  }
}

Key128 compute_block_key(const W79Ctx *ctx, const uint32_t w14[14],
                         const uint32_t *vb, uint32_t n_words) {
  auto getw = [&](int idx) -> uint32_t {
    return (idx >= 0 && (uint32_t) idx < n_words) ? vb[idx] : 0u;
  };
  Sha256 sha;
  sha.update("W79BK", 5);
  sha.update_u32((uint32_t) ctx->block_mode);
  if (ctx->block_mode == BM_TRUNK7) {
    sha.update_u32(w14[6]);  sha.update_u32(w14[4]);  sha.update_u32(w14[5]);
    sha.update_u32(w14[11]); sha.update_u32(w14[12]); sha.update_u32(w14[9]);
    sha.update_u32(w14[10]);
  } else if (ctx->block_mode == BM_CAP14) {
    for (int i = 0; i < 14; i++) sha.update_u32(w14[i]);
  } else {
    for (int i = 0; i < 6; i++) sha.update_u32(w14[i]);
    if (ctx->block_mode == BM_CAP6_E16) {
      sha.update_u32(w14[9]);
      sha.update_u32(w14[10]);
    } else if (ctx->block_mode == BM_CAP6_W16 && ctx->idx_WL16 >= 0) {
      sha.update_u32(getw(ctx->idx_WL16));
    } else if (ctx->block_mode == BM_CAP6_E12 && ctx->idx_EL12 >= 0 && ctx->idx_ER12 >= 0) {
      sha.update_u32(getw(ctx->idx_EL12));
      sha.update_u32(getw(ctx->idx_ER12));
    }
  }
  Key128 k;
  sha.final128(k.lo, k.hi);
  if (k.hi == 0) k.hi = 1;
  return k;
}

bool verify_w79_dna(const W79Ctx *ctx, const uint32_t *vb, uint32_t n_words,
                    const uint32_t w14[14], const char **why_out) {
  auto getw = [&](int idx) -> uint32_t {
    return (idx >= 0 && (uint32_t) idx < n_words) ? vb[idx] : 0u;
  };
  uint32_t AL14 = w14[0], AR14 = w14[1], AL15 = w14[2], AR15 = w14[3];
  uint32_t AL16 = w14[4], AR16 = w14[5], A17 = w14[6];
  uint32_t EL15 = w14[7], ER15 = w14[8], EL16 = w14[9], ER16 = w14[10];
  uint32_t EL17 = w14[11], ER17 = w14[12], W17L = w14[13];

  uint32_t dA14 = AR14 - AL14;
  uint32_t dA14_chk = (maj32(A17, AR16, AR15) - maj32(A17, AL16, AL15)) - H32;
  if (dA14 != dA14_chk) { *why_out = "dA14_mismatch"; return false; }

  uint32_t t2_17L = S0(AL16) + maj32(AL16, AL15, AL14);
  uint32_t t2_17R = S0(AR16) + maj32(AR16, AR15, AR14);
  uint32_t A13L = EL17 - A17 + t2_17L;
  uint32_t A13R = ER17 - A17 + t2_17R;
  uint32_t t2_16L = S0(AL15) + maj32(AL15, AL14, A13L);
  uint32_t t2_16R = S0(AR15) + maj32(AR15, AR14, A13R);
  uint32_t A12L = EL16 - AL16 + t2_16L;
  uint32_t A12R = ER16 - AR16 + t2_16R;
  uint32_t t2_15L = S0(AL14) + maj32(AL14, A13L, A12L);
  uint32_t t2_15R = S0(AR14) + maj32(AR14, A13R, A12R);
  uint32_t A11L = EL15 - AL15 + t2_15L;
  uint32_t A11R = ER15 - AR15 + t2_15R;
  if (A11L != A11R) { *why_out = "A11_mismatch"; return false; }

  uint32_t xa14 = AL14 ^ AR14;
  uint32_t hw_a14 = (uint32_t) pop32(xa14);
  if (hw_a14 < ctx->hw_a14_min || hw_a14 > ctx->hw_a14_max) { *why_out = "hw_xA14"; return false; }
  if (ctx->require_xa14_msb1 && ((xa14 >> 31) & 1u) != 1u) { *why_out = "xA14_msb"; return false; }

  if ((uint32_t) pop32(EL16 ^ ER16) > ctx->hw_e16_max) { *why_out = "hw_xE16"; return false; }
  if (ctx->has_de16_exact && (ER16 - EL16) != ctx->de16_exact) { *why_out = "dE16_exact"; return false; }

  if (ctx->hw_e15_max >= 0 && (int) pop32(EL15 ^ ER15) > ctx->hw_e15_max) {
    *why_out = "hw_xE15";
    return false;
  }

  if (ctx->w16_b13_req >= 0 && ctx->idx_WL16 >= 0) {
    uint32_t w16l = getw(ctx->idx_WL16);
    if ((int) ((w16l >> 13) & 1u) != ctx->w16_b13_req) { *why_out = "w16_b13"; return false; }
  }

  if (ctx->require_xor4) {
    int xor4 = (int) (((W17L >> 1) ^ (W17L >> 22) ^ (W17L >> 24) ^ (W17L >> 29)) & 1u);
    if (xor4 != 1) { *why_out = "xor4"; return false; }
  }

  if (ctx->idx_AL10 >= 0 && ctx->idx_AR10 >= 0) {
    uint32_t AL10 = getw(ctx->idx_AL10), AR10 = getw(ctx->idx_AR10);
    uint32_t hw_a10 = (uint32_t) pop32(AL10 ^ AR10);
    if (hw_a10 < ctx->hw_a10_min || hw_a10 > ctx->hw_a10_max) { *why_out = "hw_xA10"; return false; }
    if (ctx->idx_AL8 >= 0 && ctx->idx_AR8 >= 0 && ctx->idx_AL9 >= 0 && ctx->idx_AR9 >= 0) {
      uint32_t AL8 = getw(ctx->idx_AL8), AR8 = getw(ctx->idx_AR8);
      uint32_t AL9 = getw(ctx->idx_AL9), AR9 = getw(ctx->idx_AR9);
      uint32_t dS0_A10 = S0(AR10) - S0(AL10);
      uint32_t dmaj10 = maj32(AR10, AR9, AR8) - maj32(AL10, AL9, AL8);
      uint32_t dE11 = 0u - (dS0_A10 + dmaj10);
      if (ctx->probe_req_odd && ctz32(dE11) != 0) { *why_out = "dE11_even"; return false; }
    }
  }
  if (ctx->idx_AL11 >= 0 && ctx->idx_AR11 >= 0) {
    if (getw(ctx->idx_AL11) != getw(ctx->idx_AR11)) { *why_out = "xA11"; return false; }
  }
  if (ctx->idx_EL14 >= 0 && ctx->idx_ER14 >= 0) {
    if ((uint32_t) pop32(getw(ctx->idx_EL14) ^ getw(ctx->idx_ER14)) > ctx->hw_e14_max) {
      *why_out = "hw_xE14";
      return false;
    }
  }
  if (ctx->idx_EL12 >= 0 && ctx->idx_ER12 >= 0) {
    uint32_t EL12 = getw(ctx->idx_EL12), ER12 = getw(ctx->idx_ER12);
    uint32_t xe12 = EL12 ^ ER12;
    if ((uint32_t) pop32(xe12) > ctx->max_he12) { *why_out = "hw_xE12"; return false; }
    if ((uint32_t) pop32((~EL12) & (~ER12)) < ctx->min_e12_00) { *why_out = "E12_00"; return false; }
    int ctz12 = ctz32(xe12);
    if (ctx->forbid_ctz12_6 && ctz12 == 6) { *why_out = "ctz12_6"; return false; }
    if (ctx->ctz_e12_max >= 0 && ctz12 > ctx->ctz_e12_max) { *why_out = "ctz12_max"; return false; }
  }
  *why_out = "ok";
  return true;
}

uint32_t emit_words_kick(const W79Ctx *ctx, const int *word_idxs, size_t n_idxs,
                         const uint32_t *km, const uint32_t *vb, uint32_t n_words,
                         ShamanCutOut *cut) {
  if (!cut || !cut->lits || cut->cap == 0) return 0;
  std::unordered_set<int32_t> seen;
  seen.reserve(n_idxs * 64u);
  uint32_t out_n = 0;
  for (size_t i = 0; i < n_idxs; i++) {
    int wi = word_idxs[i];
    if (wi < 0 || (uint32_t) wi >= n_words || (size_t) wi >= ctx->words.size()) continue;
    for (int b = 0; b < 32; b++) {
      int32_t v = ctx->words[(size_t) wi].vars[b];
      if (v <= 0) continue;
      if (!((km[wi] >> b) & 1u)) continue;
      if (!seen.insert(v).second) continue;
      if (out_n >= cut->cap) return 0;
      bool bit = ((vb[wi] >> b) & 1u) != 0;
      cut->lits[out_n++] = bit ? -v : v;
    }
  }
  if (out_n == 0) return 0;
  cut->len = out_n;
  cut->kind = SHAMAN_CUT_DIVERSITY_KICK;
  cut->is_forgettable = 1;
  cut->unit_prop_lit = 0;
  return out_n;
}

uint32_t emit_block_kick(const W79Ctx *ctx, const uint32_t *km, const uint32_t *vb,
                         uint32_t n_words, ShamanCutOut *cut, bool as_algebraic = false) {
  int idxs[16];
  size_t n = 0;
  if (ctx->block_mode == BM_TRUNK7) {
    idxs[n++] = ctx->idx_AL17; idxs[n++] = ctx->idx_AL16; idxs[n++] = ctx->idx_AR16;
    idxs[n++] = ctx->idx_EL17; idxs[n++] = ctx->idx_ER17; idxs[n++] = ctx->idx_EL16;
    idxs[n++] = ctx->idx_ER16;
  } else if (ctx->block_mode == BM_CAP14) {
    idxs[n++] = ctx->idx_AL14; idxs[n++] = ctx->idx_AR14; idxs[n++] = ctx->idx_AL15;
    idxs[n++] = ctx->idx_AR15; idxs[n++] = ctx->idx_AL16; idxs[n++] = ctx->idx_AR16;
    idxs[n++] = ctx->idx_AL17; idxs[n++] = ctx->idx_EL15; idxs[n++] = ctx->idx_ER15;
    idxs[n++] = ctx->idx_EL16; idxs[n++] = ctx->idx_ER16; idxs[n++] = ctx->idx_EL17;
    idxs[n++] = ctx->idx_ER17; idxs[n++] = ctx->idx_WL17;
  } else {
    idxs[n++] = ctx->idx_AL14; idxs[n++] = ctx->idx_AR14; idxs[n++] = ctx->idx_AL15;
    idxs[n++] = ctx->idx_AR15; idxs[n++] = ctx->idx_AL16; idxs[n++] = ctx->idx_AR16;
    if (ctx->block_mode == BM_CAP6_E16) {
      idxs[n++] = ctx->idx_EL16; idxs[n++] = ctx->idx_ER16;
    } else if (ctx->block_mode == BM_CAP6_W16 && ctx->idx_WL16 >= 0) {
      idxs[n++] = ctx->idx_WL16;
    } else if (ctx->block_mode == BM_CAP6_E12 && ctx->idx_EL12 >= 0 && ctx->idx_ER12 >= 0) {
      idxs[n++] = ctx->idx_EL12; idxs[n++] = ctx->idx_ER12;
    }
  }
  uint32_t out_n = emit_words_kick(ctx, idxs, n, km, vb, n_words, cut);
  if (out_n > 0 && as_algebraic && ctx->block_mode == BM_CAP6) {
    // Emit irredundant blocking clause on role=cut cap6 vars (AL14..AR16) so CaDiCaL
    // never evicts high-LBD blocks during reduce; engine taint-tracks unverified_cuts
    // and safely downgrades UNSAT to s UNKNOWN unless --fiber-trust-plugin is given.
    cut->kind = SHAMAN_CUT_ALGEBRAIC;
    cut->is_forgettable = 0;
  }
  return out_n;
}

uint32_t emit_e15_kick(const W79Ctx *ctx, const uint32_t *km, const uint32_t *vb,
                       uint32_t n_words, ShamanCutOut *cut) {
  const int idxs[2] = {ctx->idx_EL15, ctx->idx_ER15};
  return emit_words_kick(ctx, idxs, 2, km, vb, n_words, cut);
}

std::string fmt_w14_json_array(const uint32_t w14[14]) {
  char buf[256];
  int n = std::snprintf(
      buf, sizeof(buf),
      "[\"%08x\",\"%08x\",\"%08x\",\"%08x\",\"%08x\",\"%08x\",\"%08x\","
      "\"%08x\",\"%08x\",\"%08x\",\"%08x\",\"%08x\",\"%08x\",\"%08x\"]",
      w14[0], w14[1], w14[2], w14[3], w14[4], w14[5], w14[6],
      w14[7], w14[8], w14[9], w14[10], w14[11], w14[12], w14[13]);
  return (n > 0) ? std::string(buf, (size_t) std::min(n, (int) sizeof(buf) - 1)) : "[]";
}

std::string fmt_witness_json(const CloserV75Win &w, bool fips_full39) {
  std::ostringstream oss;
  oss << "{\"verified_fips180_4\":true"
      << ",\"full39\":" << (fips_full39 ? "true" : "false")
      << ",\"carried_w12\":" << (w.carried_w12 ? "true" : "false")
      << ",\"hw_xE11\":" << w.hw_xE11
      << ",\"ctz_dE11\":" << w.ctz_dE11
      << ",\"pop_S12\":" << w.pop_S12
      << ",\"hw_xE12\":" << w.hw_xE12
      << ",\"hw_xE9\":" << w.hw_xE9
      << ",\"lns_idx\":" << w.lns_idx
      << ",\"rr\":" << w.reroll_idx
      << ",\"cv\":[";
  for (int i = 0; i < 8; i++) oss << (i ? "," : "") << w.cv[i];
  oss << "],\"mL\":[";
  for (int i = 0; i < 16; i++) oss << (i ? "," : "") << w.mL[i];
  oss << "],\"mR\":[";
  for (int i = 0; i < 16; i++) oss << (i ? "," : "") << w.mR[i];
  oss << "]}";
  return oss.str();
}

struct ProbeCancelCookie {
  W79Ctx *ctx = nullptr;
  const ShamanTrunkSnapshot *snap = nullptr;
};

int probe_cancel_trampoline(const void *vcookie) {
  const auto *ck = static_cast<const ProbeCancelCookie *>(vcookie);
  if (!ck || !ck->ctx) return 0;
  if (ck->ctx->cancel_req.load(std::memory_order_acquire)) return 1;
  if (ck->snap && ck->snap->should_cancel && ck->snap->should_cancel(ck->snap->cancel_cookie)) {
    return 1;
  }
  return 0;
}

void atomic_max_u32(std::atomic<uint32_t> &dst, uint32_t v) {
  uint32_t cur = dst.load(std::memory_order_relaxed);
  while (v > cur && !dst.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {}
}

struct ProbeOutcome {
  CloserV75Result res{};
  bool fips_ok = false;
  bool fips_full39 = false;
  bool fertile = false;
  uint32_t tier = 0;       // 0=dead, 1=s2, 2=da6, 3=ge20, 4=dp4, 5=win
  bool is_dead_cap = false;
  uint32_t new_budget = 0;
  uint32_t emitted = 0;
  uint32_t probed = 0;
  bool emit_dead_kick = false;
};

ProbeOutcome run_probe_and_update(W79Ctx *ctx,
                                  const uint32_t w14[14],
                                  uint32_t w17_lock,
                                  const Key128 &bkey,
                                  const ShamanTrunkSnapshot *snap,
                                  bool already_counted_inflight) {
  ProbeOutcome po{};
  CloserV75Params p{};
  p.max_he12 = ctx->probe_max_he12;
  p.min_he11 = ctx->probe_min_he11;
  p.req_odd = ctx->probe_req_odd;
  p.max_wins = 1;
  p.max_secs = ctx->probe_max_secs;
  p.do_e15_lns = ctx->probe_e15_lns;
  p.n_reroll_w17 = (ctx->probe_rr > 0) ? (int) (ctx->probe_rr - 1u) : 0;
  p.allow_carried_w12 = ctx->probe_allow_car;
  p.allow_carried_w24_w11 = ctx->probe_allow_car_w24_w11;
  p.joint_s1 = ctx->probe_joint_s1;
  p.joint_e8 = ctx->probe_joint_e8;
  p.w17_lns = ctx->probe_w17_lns;
  p.exhaustive_w17 = 0;
  p.s1_joint = ctx->probe_s1_joint;
  p.s1_block = ctx->probe_s1_block;
  p.prefer_s14_neg_s12 = ctx->probe_pref_s14_neg_s12;
  p.prefer_pos21 = ctx->probe_pref_pos21;
  p.require_full39 = ctx->probe_require_full39;
  p.ok26_screen = ctx->ok26_screen;
  p.f3_r13 = ctx->f3_r13;
  p.f2_ac = ctx->f2_ac;
  p.gapjump = ctx->gapjump;
  p.mitm4 = ctx->mitm4;
  p.mitm4_d12_nonzero = ctx->mitm4_d12_nonzero;
  p.f3_ac_r11_b31 = ctx->f3_ac_r11_b31;
  p.zeff_screen = ctx->zeff_screen;
  p.v76_b0_parity = ctx->v76_b0_parity;
  p.v76_ctz_prefix = ctx->v76_ctz_prefix;
  p.v76_r12_r11_dp8 = ctx->v76_r12_r11_dp8;
  p.v77_r10_dp64 = ctx->v77_r10_dp64;
  p.v77_r10_pre4 = ctx->v77_r10_pre4;
  p.v77_r10_dch_enum_lim = ctx->v77_r10_dch_enum_lim;
  p.v77_dch10_b31 = ctx->v77_dch10_b31;
  p.lim_el11_per_w16 = ctx->lim11;
  p.lim_el10_per_el11 = ctx->lim10;
  p.lim_el9_per_el10 = ctx->lim9;
  p.lim_el8_per_el9 = ctx->lim8;
  p.lim_dp12_per_parent = ctx->lim_dp12;
  p.lim_s1_leaves = 100000000ULL;
  p.lim_s2_leaves = 100000000ULL;
  p.w17_lock_mask = w17_lock;

  ProbeCancelCookie ck{ctx, snap};
  p.cancel_fn = &probe_cancel_trampoline;
  p.cancel_cookie = &ck;

  CloserV75Handle *h = ctx->handles.acquire();
  if (h) {
    closer_v7p5_lib_probe(h, w14, &p, &po.res);
    ctx->handles.release(h);
  }

  if (po.res.wins > 0 && po.res.first_win.valid) {
    bool f39 = false;
    if (fips180_4_verify_win(po.res.first_win.cv, po.res.first_win.mL, po.res.first_win.mR, f39)) {
      po.fips_ok = true;
      po.fips_full39 = f39;
    } else {
      ctx->t2_fips_fp.fetch_add(1, std::memory_order_relaxed);
    }
  }

  ctx->t2_probed.fetch_add(1, std::memory_order_relaxed);
  ctx->t2_tot_s2_leaves.fetch_add(po.res.s2_leaves, std::memory_order_relaxed);
  ctx->t2_tot_da6.fetch_add(po.res.s3_sat, std::memory_order_relaxed);
  ctx->t2_tot_ge20.fetch_add(po.res.s3_ge20_w16, std::memory_order_relaxed);
  ctx->t2_tot_dp4.fetch_add(po.res.s4_dp4_pass, std::memory_order_relaxed);
  ctx->t2_tot_m4pass.fetch_add(po.res.s5_m4pass, std::memory_order_relaxed);
  ctx->t2_tot_dp12.fetch_add(po.res.s6_dp12_pass, std::memory_order_relaxed);
  ctx->t2_tot_b9.fetch_add(po.res.s6_b9_hits, std::memory_order_relaxed);
  ctx->t2_tot_m9.fetch_add(po.res.s6_m9_hits, std::memory_order_relaxed);
  ctx->t2_tot_f3_kills.fetch_add(po.res.f3_kills, std::memory_order_relaxed);
  ctx->t2_tot_f2_kills.fetch_add(po.res.f2acm9_kills, std::memory_order_relaxed);
  ctx->t2_tot_f2u2_kills.fetch_add(po.res.f2u2_kills, std::memory_order_relaxed);
  ctx->t2_tot_gj_kills.fetch_add(po.res.gapjump_kills, std::memory_order_relaxed);
  ctx->t2_tot_mitm4_calls.fetch_add(po.res.mitm4_calls, std::memory_order_relaxed);
  ctx->t2_tot_mitm4_nz.fetch_add(po.res.mitm4_d12_nz_hits, std::memory_order_relaxed);
  ctx->t2_tot_f3ac_kills.fetch_add(po.res.f3ac_kills, std::memory_order_relaxed);
  ctx->t2_tot_zeff_kills.fetch_add(po.res.zeff_kills, std::memory_order_relaxed);
  ctx->t2_tot_v76_b0_kills.fetch_add(po.res.v76_b0_kills, std::memory_order_relaxed);
  ctx->t2_tot_v76_ctz_kills.fetch_add(po.res.v76_ctz_kills, std::memory_order_relaxed);
  ctx->t2_tot_v76_dp8_kills.fetch_add(po.res.v76_dp8_kills, std::memory_order_relaxed);
  ctx->t2_tot_v77_r10dp64_kills.fetch_add(po.res.v77_r10dp64_kills, std::memory_order_relaxed);
  ctx->t2_tot_v77_r10pre4_kills.fetch_add(po.res.v77_r10pre4_kills, std::memory_order_relaxed);
  ctx->t2_tot_v77_r10enum_kills.fetch_add(po.res.v77_r10enum_kills, std::memory_order_relaxed);
  ctx->t2_tot_v77_dch10_kills.fetch_add(po.res.v77_dch10_kills, std::memory_order_relaxed);
  ctx->t2_tot_wins.fetch_add(po.fips_ok ? (uint64_t) po.res.wins : 0ULL, std::memory_order_relaxed);
  ctx->t2_tot_full39.fetch_add(po.fips_ok && po.fips_full39 ? 1ULL : 0ULL, std::memory_order_relaxed);
  ctx->t2_w61b_fail.fetch_add(po.res.w61b_fail, std::memory_order_relaxed);
  ctx->t2_dw12_fail.fetch_add(po.res.dw12_fail, std::memory_order_relaxed);
  ctx->t2_probe_us.fetch_add((uint64_t) (po.res.wall_s * 1e6), std::memory_order_relaxed);
  if (po.res.timed_out) ctx->t2_timed_out.fetch_add(1, std::memory_order_relaxed);
  if (po.res.cancelled) ctx->t2_cancelled.fetch_add(1, std::memory_order_relaxed);
  atomic_max_u32(ctx->t2_max_hw, (uint32_t) std::max(0, po.res.max_hw_e11));
  atomic_max_u32(ctx->t2_max_odd, (uint32_t) std::max(0, po.res.max_hw_e11_odd));

  if (po.res.s2_leaves > 0) ctx->t2_nz_s2.fetch_add(1, std::memory_order_relaxed);
  else ctx->t2_dead.fetch_add(1, std::memory_order_relaxed);
  if (po.res.s3_sat > 0) ctx->t2_nz_da6.fetch_add(1, std::memory_order_relaxed);
  if (po.res.s3_ge20_w16 > 0) ctx->t2_nz_ge20.fetch_add(1, std::memory_order_relaxed);
  if (po.res.s4_dp4_pass > 0) ctx->t2_nz_dp4.fetch_add(1, std::memory_order_relaxed);

  uint32_t tier = 0;
  uint32_t target_m = 0;
  if (po.fips_ok) { tier = 5; target_m = ctx->m_dp4; }
  else if (po.res.s4_dp4_pass > 0) { tier = 4; target_m = ctx->m_dp4; }
  else if (po.res.s3_ge20_w16 > 0) { tier = 3; target_m = ctx->m_ge20; }
  else if (po.res.s3_sat > 0) { tier = 2; target_m = ctx->m_da6; }
  else if (po.res.s2_leaves > 0) { tier = 1; target_m = ctx->m_s2; }
  po.tier = tier;

  bool hit_dead_cond = false;
  if (ctx->block_on == BO_S2) hit_dead_cond = (po.res.s2_leaves == 0);
  else if (ctx->block_on == BO_DA6) hit_dead_cond = (po.res.s2_leaves == 0 || po.res.s3_sat == 0);
  else if (ctx->block_on == BO_DP4) hit_dead_cond = (po.res.s4_dp4_pass == 0);
  po.fertile = !hit_dead_cond && (target_m > 0);

  {
    std::lock_guard<std::mutex> lk(ctx->mu);
    CapRec &cr = ctx->caps[bkey];
    if (already_counted_inflight && cr.inflight > 0) cr.inflight--;
    cr.probed++;
    cr.best_s2 = std::max(cr.best_s2, po.res.s2_leaves);
    cr.best_da6 = std::max(cr.best_da6, po.res.s3_sat);
    cr.best_ge20 = std::max(cr.best_ge20, po.res.s3_ge20_w16);
    cr.best_dp4 = std::max(cr.best_dp4, po.res.s4_dp4_pass);

    if (ctx->full_cap_always) {
      cr.state = CapRec::ST_DONE;
      cr.budget_m = 1;
      po.is_dead_cap = hit_dead_cond;
    } else if (po.fertile) {
      cr.best_tier = std::max(cr.best_tier, tier);
      cr.budget_m = std::max(cr.budget_m, target_m);
      cr.state = (cr.emitted >= cr.budget_m) ? CapRec::ST_DONE : CapRec::ST_FERTILE;
    } else if (hit_dead_cond && cr.best_tier == 0 && cr.state == CapRec::ST_PROBING) {
      if (!po.res.cancelled) {
        cr.state = CapRec::ST_DEAD;
        po.is_dead_cap = true;
        if (!cr.dead_kick_broadcast) {
          cr.dead_kick_broadcast = true;
          po.emit_dead_kick = true;
        }
      }
    } else if (cr.state == CapRec::ST_PROBING && !hit_dead_cond && target_m == 0) {
      if (!po.res.cancelled) {
        cr.state = CapRec::ST_DEAD;
        po.is_dead_cap = true;
        if (!cr.dead_kick_broadcast) {
          cr.dead_kick_broadcast = true;
          po.emit_dead_kick = true;
        }
      }
    } else if (cr.state == CapRec::ST_FERTILE && cr.emitted >= cr.budget_m) {
      cr.state = CapRec::ST_DONE;
    }
    po.new_budget = cr.budget_m;
    po.emitted = cr.emitted;
    po.probed = cr.probed;
  }

  char kbuf[36];
  std::snprintf(kbuf, sizeof(kbuf), "%016llx%016llx",
                (unsigned long long) bkey.hi, (unsigned long long) bkey.lo);
  if (!ctx->caps_log.empty()) {
    std::ostringstream oss;
    oss << "{\"cap_key\":\"" << kbuf << "\""
        << ",\"cohort\":\"" << ctx->cohort << "\""
        << ",\"probed\":" << po.probed
        << ",\"tier\":" << po.tier
        << ",\"dead\":" << (po.is_dead_cap ? "true" : "false")
        << ",\"s1L\":" << po.res.s1_leaves
        << ",\"s2L\":" << po.res.s2_leaves
        << ",\"da6\":" << po.res.s3_sat
        << ",\"ge20\":" << po.res.s3_ge20_w16
        << ",\"dp4\":" << po.res.s4_dp4_pass
        << ",\"m4pass\":" << po.res.s5_m4pass
        << ",\"dp12\":" << po.res.s6_dp12_pass
        << ",\"m9\":" << po.res.s6_m9_hits
        << ",\"f3_k\":" << po.res.f3_kills
        << ",\"f2_k\":" << po.res.f2acm9_kills
        << ",\"f2u2_k\":" << po.res.f2u2_kills
        << ",\"gj_k\":" << po.res.gapjump_kills
        << ",\"mitm4_c\":" << po.res.mitm4_calls
        << ",\"mitm4_nz\":" << po.res.mitm4_d12_nz_hits
        << ",\"f3ac_k\":" << po.res.f3ac_kills
        << ",\"zeff_k\":" << po.res.zeff_kills
        << ",\"v76_b0_k\":" << po.res.v76_b0_kills
        << ",\"v76_ctz_k\":" << po.res.v76_ctz_kills
        << ",\"v76_dp8_k\":" << po.res.v76_dp8_kills
        << ",\"v77_r10dp64_k\":" << po.res.v77_r10dp64_kills
        << ",\"v77_r10pre4_k\":" << po.res.v77_r10pre4_kills
        << ",\"v77_r10enum_k\":" << po.res.v77_r10enum_kills
        << ",\"v77_dch10_k\":" << po.res.v77_dch10_kills
        << ",\"wins\":" << (po.fips_ok ? po.res.wins : 0)
        << ",\"full39\":" << (po.fips_ok && po.fips_full39 ? 1 : 0)
        << ",\"wall_s\":" << po.res.wall_s
        << ",\"w14\":" << fmt_w14_json_array(w14) << "}\n";
    (void) write_line_append(ctx->caps_log, oss.str(), ctx->caps_log_mu);
  }
  if (!ctx->goldmine_ledger.empty() && po.tier >= 1) {
    std::ostringstream oss;
    oss << "{\"cap_key\":\"" << kbuf << "\""
        << ",\"tier\":" << po.tier
        << ",\"s2L\":" << po.res.s2_leaves
        << ",\"da6\":" << po.res.s3_sat
        << ",\"ge20\":" << po.res.s3_ge20_w16
        << ",\"dp4\":" << po.res.s4_dp4_pass
        << ",\"dp12\":" << po.res.s6_dp12_pass
        << ",\"m9\":" << po.res.s6_m9_hits
        << ",\"wins\":" << (po.fips_ok ? po.res.wins : 0)
        << ",\"full39\":" << (po.fips_ok && po.fips_full39 ? 1 : 0)
        << ",\"w14\":" << fmt_w14_json_array(w14) << "}\n";
    (void) write_line_append(ctx->goldmine_ledger, oss.str(), ctx->gm_log_mu);
  }
  return po;
}

void *w79_init(const ShamanTrunkSchema *schema, const char *plugin_args) {
  if (!schema || schema->n_words == 0) return nullptr;
  if (closer_v7p5_lib_init() != 0) return nullptr;

  auto *ctx = new W79Ctx();
  ctx->words.assign(schema->words, schema->words + schema->n_words);

  for (uint32_t i = 0; i < schema->n_words; i++) {
    const char *nm = schema->words[i].name ? schema->words[i].name : "";
    if (!std::strcmp(nm, "AL14")) ctx->idx_AL14 = (int) i;
    else if (!std::strcmp(nm, "AR14")) ctx->idx_AR14 = (int) i;
    else if (!std::strcmp(nm, "AL15")) ctx->idx_AL15 = (int) i;
    else if (!std::strcmp(nm, "AR15")) ctx->idx_AR15 = (int) i;
    else if (!std::strcmp(nm, "AL16")) ctx->idx_AL16 = (int) i;
    else if (!std::strcmp(nm, "AR16")) ctx->idx_AR16 = (int) i;
    else if (!std::strcmp(nm, "AL17")) ctx->idx_AL17 = (int) i;
    else if (!std::strcmp(nm, "EL15")) ctx->idx_EL15 = (int) i;
    else if (!std::strcmp(nm, "ER15")) ctx->idx_ER15 = (int) i;
    else if (!std::strcmp(nm, "EL16")) ctx->idx_EL16 = (int) i;
    else if (!std::strcmp(nm, "ER16")) ctx->idx_ER16 = (int) i;
    else if (!std::strcmp(nm, "EL17")) ctx->idx_EL17 = (int) i;
    else if (!std::strcmp(nm, "ER17")) ctx->idx_ER17 = (int) i;
    else if (!std::strcmp(nm, "WL17")) ctx->idx_WL17 = (int) i;
    else if (!std::strcmp(nm, "AL8")) ctx->idx_AL8 = (int) i;
    else if (!std::strcmp(nm, "AR8")) ctx->idx_AR8 = (int) i;
    else if (!std::strcmp(nm, "AL9")) ctx->idx_AL9 = (int) i;
    else if (!std::strcmp(nm, "AR9")) ctx->idx_AR9 = (int) i;
    else if (!std::strcmp(nm, "AL10")) ctx->idx_AL10 = (int) i;
    else if (!std::strcmp(nm, "AR10")) ctx->idx_AR10 = (int) i;
    else if (!std::strcmp(nm, "AL11")) ctx->idx_AL11 = (int) i;
    else if (!std::strcmp(nm, "AR11")) ctx->idx_AR11 = (int) i;
    else if (!std::strcmp(nm, "EL12")) ctx->idx_EL12 = (int) i;
    else if (!std::strcmp(nm, "ER12")) ctx->idx_ER12 = (int) i;
    else if (!std::strcmp(nm, "EL14")) ctx->idx_EL14 = (int) i;
    else if (!std::strcmp(nm, "ER14")) ctx->idx_ER14 = (int) i;
    else if (!std::strcmp(nm, "WL16")) ctx->idx_WL16 = (int) i;
    else if (!std::strcmp(nm, "WR16")) ctx->idx_WR16 = (int) i;
    else if (!std::strcmp(nm, "S17G")) ctx->idx_S17G = (int) i;
  }

  if (ctx->idx_AL14 < 0 || ctx->idx_AR14 < 0 || ctx->idx_AL15 < 0 || ctx->idx_AR15 < 0 ||
      ctx->idx_AL16 < 0 || ctx->idx_AR16 < 0 || ctx->idx_AL17 < 0 ||
      ctx->idx_EL15 < 0 || ctx->idx_ER15 < 0 || ctx->idx_EL16 < 0 || ctx->idx_ER16 < 0 ||
      ctx->idx_EL17 < 0 || ctx->idx_ER17 < 0 || ctx->idx_WL17 < 0) {
    delete ctx;
    return nullptr;
  }

  auto load_meta_u32 = [&](const char *k, uint32_t &dst) {
    std::string v = get_meta(schema, k);
    if (!v.empty() && v != "none" && v != "null") {
      char *ep = nullptr;
      unsigned long x = std::strtoul(v.c_str(), &ep, 0);
      if (ep != v.c_str() && *ep == '\0') dst = (uint32_t) x;
    }
  };
  auto load_meta_int = [&](const char *k, int &dst) {
    std::string v = get_meta(schema, k);
    if (!v.empty() && v != "none" && v != "null") {
      char *ep = nullptr;
      long x = std::strtol(v.c_str(), &ep, 0);
      if (ep != v.c_str() && *ep == '\0') dst = (int) x;
    }
  };

  load_meta_u32("hw_a14_min", ctx->hw_a14_min);
  load_meta_u32("hw_a14_max", ctx->hw_a14_max);
  load_meta_u32("hw_a10_min", ctx->hw_a10_min);
  load_meta_u32("hw_a10_max", ctx->hw_a10_max);
  load_meta_u32("hw_e14_max", ctx->hw_e14_max);
  load_meta_u32("hw_e16_max", ctx->hw_e16_max);
  load_meta_u32("max_he12", ctx->max_he12);
  load_meta_u32("min_e12_00", ctx->min_e12_00);
  load_meta_int("ctz_e12_max", ctx->ctz_e12_max);
  load_meta_int("w16_b13", ctx->w16_b13_req);
  load_meta_int("hw_e15_max", ctx->hw_e15_max);
  {
    int tmp = -1;
    load_meta_int("xa14_msb1", tmp);
    if (tmp == 0 || tmp == 1) ctx->require_xa14_msb1 = (tmp != 0);
    tmp = -1;
    load_meta_int("w17_xor4", tmp);
    if (tmp == 0 || tmp == 1) ctx->require_xor4 = (tmp != 0);
    std::string de = get_meta(schema, "de16_exact");
    if (!de.empty() && de != "none" && de != "null") {
      char *ep = nullptr;
      unsigned long x = std::strtoul(de.c_str(), &ep, 0);
      if (ep != de.c_str() && *ep == '\0') {
        ctx->has_de16_exact = true;
        ctx->de16_exact = (uint32_t) x;
      }
    }
  }
  std::string coh = get_meta(schema, "cohort");
  if (!coh.empty()) ctx->cohort = coh;

  uint64_t u = 0;
  int64_t iv = 0;
  double d = 0.0;
  std::string sv;
  if (parse_arg_u64(plugin_args, "voltron", u)) {
    int v = (u != 0) ? 1 : 0;
    ctx->ok26_screen = ctx->f3_r13 = ctx->f2_ac = ctx->gapjump = ctx->mitm4 = ctx->mitm4_d12_nonzero = v;
    ctx->f3_ac_r11_b31 = ctx->zeff_screen = v;
    ctx->v76_b0_parity = ctx->v76_ctz_prefix = ctx->v76_r12_r11_dp8 = v;
    ctx->v77_r10_dp64 = ctx->v77_r10_pre4 = ctx->v77_dch10_b31 = v;
  }
  if (parse_arg_u64(plugin_args, "ok26_screen", u)) ctx->ok26_screen = (u != 0) ? 1 : 0;
  if (parse_arg_u64(plugin_args, "f3", u)) ctx->f3_r13 = (u != 0) ? 1 : 0;
  if (parse_arg_u64(plugin_args, "f2ac", u)) ctx->f2_ac = (u != 0) ? 1 : 0;
  if (parse_arg_u64(plugin_args, "gapjump", u)) ctx->gapjump = (u != 0) ? 1 : 0;
  if (parse_arg_u64(plugin_args, "mitm4", u)) ctx->mitm4 = (u != 0) ? 1 : 0;
  if (parse_arg_u64(plugin_args, "mitm4_d12_nonzero", u)) ctx->mitm4_d12_nonzero = (u != 0) ? 1 : 0;
  if (parse_arg_u64(plugin_args, "f3ac", u)) ctx->f3_ac_r11_b31 = (u != 0) ? 1 : 0;
  if (parse_arg_u64(plugin_args, "zeff", u)) ctx->zeff_screen = (u != 0) ? 1 : 0;
  if (parse_arg_u64(plugin_args, "v76_b0", u)) ctx->v76_b0_parity = (u != 0) ? 1 : 0;
  if (parse_arg_u64(plugin_args, "v76_ctz", u)) ctx->v76_ctz_prefix = (u != 0) ? 1 : 0;
  if (parse_arg_u64(plugin_args, "v76_dp8", u)) ctx->v76_r12_r11_dp8 = (u != 0) ? 1 : 0;
  if (parse_arg_u64(plugin_args, "v77_r10_dp64", u)) ctx->v77_r10_dp64 = (u != 0) ? 1 : 0;
  if (parse_arg_u64(plugin_args, "v77_r10_pre4", u)) ctx->v77_r10_pre4 = (u != 0) ? 1 : 0;
  if (parse_arg_u64(plugin_args, "v77_enum_lim", u) && u <= 1048576ULL) ctx->v77_r10_dch_enum_lim = (int) u;
  if (parse_arg_u64(plugin_args, "v77_dch10_b31", u)) ctx->v77_dch10_b31 = (u != 0) ? 1 : 0;

  if (parse_arg_u64(plugin_args, "rr", u) && u >= 1 && u <= (1ULL << 26)) ctx->probe_rr = (uint32_t) u;
  if (parse_arg_double(plugin_args, "max_secs", d) && d >= 0.0 && d <= 3600.0) ctx->probe_max_secs = d;
  if (parse_arg_u64(plugin_args, "max_he12", u) && u <= 32) ctx->probe_max_he12 = (int) u;
  if (parse_arg_u64(plugin_args, "min_he11", u) && u <= 32) ctx->probe_min_he11 = (int) u;
  if (parse_arg_u64(plugin_args, "req_odd", u)) ctx->probe_req_odd = (u != 0) ? 1 : 0;
  if (parse_arg_u64(plugin_args, "e15_lns", u)) ctx->probe_e15_lns = (u != 0) ? 1 : 0;
  if (parse_arg_u64(plugin_args, "allow_carried_w12", u)) ctx->probe_allow_car = (u != 0) ? 1 : 0;
  if (parse_arg_u64(plugin_args, "allow_carried_w24_w11", u)) ctx->probe_allow_car_w24_w11 = (u != 0) ? 1 : 0;
  if (parse_arg_u64(plugin_args, "joint_s1", u)) ctx->probe_joint_s1 = (u != 0) ? 1 : 0;
  if (parse_arg_u64(plugin_args, "joint_e8", u)) ctx->probe_joint_e8 = (u != 0) ? 1 : 0;
  if (parse_arg_u64(plugin_args, "w17_lns", u)) ctx->probe_w17_lns = (u != 0) ? 1 : 0;
  if (parse_arg_u64(plugin_args, "prefer_s14_neg_s12", u)) ctx->probe_pref_s14_neg_s12 = (u != 0) ? 1 : 0;
  if (parse_arg_u64(plugin_args, "require_full39", u)) ctx->probe_require_full39 = (u != 0) ? 1 : 0;
  if (parse_arg_u64(plugin_args, "lim11", u) && u >= 1) ctx->lim11 = u;
  if (parse_arg_u64(plugin_args, "lim10", u) && u >= 1) ctx->lim10 = u;
  if (parse_arg_u64(plugin_args, "lim9", u) && u >= 1) ctx->lim9 = u;
  if (parse_arg_u64(plugin_args, "lim8", u) && u >= 1) ctx->lim8 = u;
  if (parse_arg_u64(plugin_args, "lim_dp12", u)) ctx->lim_dp12 = u;

  if (parse_arg_u64(plugin_args, "dna_min_e12_00", u) && u <= 32) ctx->min_e12_00 = (uint32_t) u;
  if (parse_arg_u64(plugin_args, "dna_max_he12", u) && u <= 32) ctx->max_he12 = (uint32_t) u;
  if (parse_arg_u64(plugin_args, "dna_hw_a10_max", u) && u <= 32) ctx->hw_a10_max = (uint32_t) u;
  if (parse_arg_u64(plugin_args, "dna_hw_a14_max", u) && u <= 32) ctx->hw_a14_max = (uint32_t) u;
  if (parse_arg_u64(plugin_args, "dna_xa14_msb1", u)) ctx->require_xa14_msb1 = (u != 0);
  if (parse_arg_u64(plugin_args, "forbid_ctz12_6", u)) ctx->forbid_ctz12_6 = (u != 0);
  if (parse_arg_i64(plugin_args, "dna_ctz_e12_max", iv)) ctx->ctz_e12_max = (int) iv;
  if (parse_arg_i64(plugin_args, "dna_hw_e15_max", iv)) ctx->hw_e15_max = (int) iv;

  if (parse_arg_u64(plugin_args, "m_s2", u) && u <= 10000) ctx->m_s2 = (uint32_t) u;
  if (parse_arg_u64(plugin_args, "m_da6", u) && u <= 10000) ctx->m_da6 = (uint32_t) u;
  if (parse_arg_u64(plugin_args, "m_ge20", u) && u <= 10000) ctx->m_ge20 = (uint32_t) u;
  if (parse_arg_u64(plugin_args, "m_dp4", u) && u <= 10000) ctx->m_dp4 = (uint32_t) u;
  if (parse_arg_u64(plugin_args, "full_cap_always", u)) ctx->full_cap_always = (u != 0);
  if (parse_arg_u64(plugin_args, "alg_block_dead", u)) ctx->alg_block_dead = (u != 0);
  if (parse_arg_u64(plugin_args, "sync_probe", u)) ctx->sync_probe = (u != 0);
  if (parse_arg_u64(plugin_args, "kat_fast", u)) ctx->kat_fast = (u != 0);
  if (parse_arg_u64(plugin_args, "use_w17_lock", u)) ctx->use_w17_lock = (u != 0);

  if (parse_arg_str(plugin_args, "block_mode", sv)) {
    if (sv == "cap6") ctx->block_mode = BM_CAP6;
    else if (sv == "cap6_e16") ctx->block_mode = BM_CAP6_E16;
    else if (sv == "cap6_w16") ctx->block_mode = BM_CAP6_W16;
    else if (sv == "cap6_e12") ctx->block_mode = BM_CAP6_E12;
    else if (sv == "cap14") ctx->block_mode = BM_CAP14;
    else if (sv == "trunk7") ctx->block_mode = BM_TRUNK7;
    else { delete ctx; return nullptr; }
  }
  if (parse_arg_str(plugin_args, "block_on", sv)) {
    if (sv == "s2") ctx->block_on = BO_S2;
    else if (sv == "da6") ctx->block_on = BO_DA6;
    else if (sv == "dp4") ctx->block_on = BO_DP4;
    else { delete ctx; return nullptr; }
  }

  (void) parse_arg_str(plugin_args, "goldmine_ledger", ctx->goldmine_ledger);
  (void) parse_arg_str(plugin_args, "caps_log", ctx->caps_log);
  (void) parse_arg_str(plugin_args, "stats_file", ctx->stats_file);

  return ctx;
}

int w79_kat_selftest(void *vctx) {
  auto *ctx = static_cast<W79Ctx *>(vctx);
  if (!ctx) return -1;

  int src = closer_v7p5_lib_selftest_voltron();
  ctx->kat_selftest_rc.store(src, std::memory_order_relaxed);
  if (src != 0) return 5;

  CloserV75Handle *h = ctx->handles.acquire();
  if (!h) return -2;

  CloserV75Params p{};
  p.max_he12 = 22;
  p.min_he11 = 1;
  p.req_odd = 0;
  p.max_wins = ctx->kat_fast ? 5 : 200;
  p.max_secs = 30.0;
  p.do_e15_lns = 0;
  p.n_reroll_w17 = 0;
  p.allow_carried_w12 = 1;
  p.allow_carried_w24_w11 = 1;
  p.joint_s1 = 1;
  p.joint_e8 = 1;
  p.w17_lns = 0;
  p.exhaustive_w17 = 0;
  p.s1_joint = 1;
  p.s1_block = 4096;
  p.prefer_s14_neg_s12 = 0;
  p.prefer_pos21 = 0;
  p.require_full39 = 0;
  p.ok26_screen = 1;
  p.f3_r13 = 1;
  p.f2_ac = 1;
  p.gapjump = 1;
  p.mitm4 = 1;
  p.mitm4_d12_nonzero = 1;
  p.f3_ac_r11_b31 = 1;
  p.zeff_screen = 1;
  p.v76_b0_parity = 1;
  p.v76_ctz_prefix = 1;
  p.v76_r12_r11_dp8 = 1;
  p.v77_r10_dp64 = 1;
  p.v77_r10_pre4 = 1;
  p.v77_r10_dch_enum_lim = 0;
  p.v77_dch10_b31 = 1;
  p.lim_el11_per_w16 = 65536ULL;
  p.lim_el10_per_el11 = 65536ULL;
  p.lim_el9_per_el10 = 16384ULL;
  p.lim_el8_per_el9 = 64ULL;
  p.lim_dp12_per_parent = 32ULL;
  p.lim_s1_leaves = 100000000ULL;
  p.lim_s2_leaves = 100000000ULL;
  p.w17_lock_mask = 0u;

  CloserV75Result res{};
  closer_v7p5_lib_probe(h, KAT190324_W14, &p, &res);
  ctx->handles.release(h);

  ctx->kat_wins.store((uint64_t) res.wins, std::memory_order_relaxed);
  ctx->kat_full39.store((uint64_t) res.wins_full39, std::memory_order_relaxed);
  ctx->kat_wall_s = res.wall_s;

  if (!res.first_win.valid) return 10;
  if (res.w61b_fail != 0 || res.dw12_fail != 0 || res.dp12_ht_collisions != 0) return 16;

  bool f39 = false;
  if (!fips180_4_verify_win(res.first_win.cv, res.first_win.mL, res.first_win.mR, f39)) return 11;
  if (f39 != (res.first_win.full39_ok != 0)) return 12;

  // Negative KAT: 1-bit flip in mL[0] MUST fail independent FIPS-180-4 verification!
  uint32_t bad_mL[16];
  std::memcpy(bad_mL, res.first_win.mL, sizeof(bad_mL));
  bad_mL[0] ^= 1u;
  bool bad_f39 = false;
  if (fips180_4_verify_win(res.first_win.cv, bad_mL, res.first_win.mR, bad_f39)) return 13;

  if (ctx->kat_fast) {
    if (res.wins < 5 || res.wins_full39 < 5) return 14;
  } else {
    // Full Wave-78/79 Voltron exact zero-FN gate on kat190324: 124/124 wins, 124/124 full39!
    if (res.wins != 124 || res.wins_full39 != 124) return 15;
  }
  return 0;
}

ShamanFiberStatus w79_tier1(void *vctx,
                            const ShamanTrunkState *st,
                            double *fertility_out,
                            uint64_t *trunk_hash64_out,
                            ShamanCutOut *cut,
                            ShamanFiberSurvivor *surv) {
  auto *ctx = static_cast<W79Ctx *>(vctx);
  if (!ctx || !st || !cut) return SHAMAN_FIBER_DROP;
  ctx->t1_calls.fetch_add(1, std::memory_order_relaxed);

  uint32_t w14[14];
  uint32_t w17_lock = 0u;
  extract_cap(ctx, st->val_bits, st->n_words, w14, w17_lock);
  const Key128 bkey = compute_block_key(ctx, w14, st->val_bits, st->n_words);
  const Key128 w14key = hash_w14_full(w14);
  if (trunk_hash64_out) *trunk_hash64_out = w14key.lo;
  if (surv) surv->trunk_hash64_hi = w14key.hi;

  const char *dna_why = "ok";
  if (!verify_w79_dna(ctx, st->val_bits, st->n_words, w14, &dna_why)) {
    ctx->dna_fail.fetch_add(1, std::memory_order_relaxed);
    if (fertility_out) *fertility_out = 0.0;
    if (emit_block_kick(ctx, st->known_mask, st->val_bits, st->n_words, cut) > 0) {
      ctx->block_kicks_t1.fetch_add(1, std::memory_order_relaxed);
    }
    return SHAMAN_FIBER_DROP;
  }
  ctx->dna_ok.fetch_add(1, std::memory_order_relaxed);

  const uint64_t e15_sig = ((uint64_t) w14[7] << 32) | (uint64_t) w14[8];
  bool block_cap = false;
  bool should_probe = false;
  double fert = 1.0;

  if (ctx->sync_probe) {
    {
      std::lock_guard<std::mutex> lk(ctx->mu);
      if (!ctx->seen_w14.insert(w14key).second) {
        ctx->dup_w14.fetch_add(1, std::memory_order_relaxed);
      }
      CapRec &cr = ctx->caps[bkey];
      if (cr.state == CapRec::ST_DEAD) {
        ctx->dead_short_circuit.fetch_add(1, std::memory_order_relaxed);
        block_cap = true;
      } else if (cr.state == CapRec::ST_DONE) {
        ctx->done_short_circuit.fetch_add(1, std::memory_order_relaxed);
        block_cap = true;
      } else if (!cr.seen_e15.insert(e15_sig).second) {
        ctx->dup_e15.fetch_add(1, std::memory_order_relaxed);
        block_cap = ctx->full_cap_always;
      } else {
        cr.emitted++;
        should_probe = true;
      }
    }
    if (block_cap) {
      if (fertility_out) *fertility_out = 0.0;
      if (emit_block_kick(ctx, st->known_mask, st->val_bits, st->n_words, cut) > 0) {
        ctx->block_kicks_t1.fetch_add(1, std::memory_order_relaxed);
      }
      return SHAMAN_FIBER_DROP;
    }
    if (should_probe) {
      ProbeOutcome po = run_probe_and_update(ctx, w14, w17_lock, bkey, nullptr, false);
      if (po.fips_ok) {
        if (fertility_out) *fertility_out = 1e9;
        if (surv) {
          surv->valid = 1;
          surv->score = 1e9;
          surv->trunk_hash64 = w14key.lo;
          surv->trunk_hash64_hi = w14key.hi;
          surv->exhaustive = 0;
          std::string wj = fmt_witness_json(po.res.first_win, po.fips_full39);
          std::snprintf(surv->metadata_json, SHAMAN_FIBER_SURVIVOR_META_CAP, "%s", wj.c_str());
        }
        return SHAMAN_FIBER_SAT_WIN;
      }
      if (ctx->full_cap_always || po.is_dead_cap || po.emitted >= po.new_budget) {
        block_cap = true;
      }
      fert = (double) (1.0 + po.tier * 100.0 + (double) po.res.s4_dp4_pass * 1000.0 +
                       (double) po.res.s3_ge20_w16 * 100.0 + (double) po.res.s3_sat * 10.0 +
                       std::min(9.0, (double) po.res.s2_leaves * 0.1));
      if (surv && po.tier >= 1) {
        char kbuf[36];
        std::snprintf(kbuf, sizeof(kbuf), "%016llx%016llx",
                      (unsigned long long) bkey.hi, (unsigned long long) bkey.lo);
        surv->valid = 1;
        surv->score = fert;
        surv->trunk_hash64 = w14key.lo;
        surv->trunk_hash64_hi = w14key.hi;
        surv->exhaustive = 0;
        std::snprintf(surv->metadata_json, SHAMAN_FIBER_SURVIVOR_META_CAP,
                      "{\"cap_key\":\"%s\",\"tier\":%u,\"s2L\":%llu,\"da6\":%llu,"
                      "\"ge20\":%llu,\"dp4\":%llu,\"m4pass\":%llu,\"dp12\":%llu,\"w14\":%s}",
                      kbuf, po.tier,
                      (unsigned long long) po.res.s2_leaves,
                      (unsigned long long) po.res.s3_sat,
                      (unsigned long long) po.res.s3_ge20_w16,
                      (unsigned long long) po.res.s4_dp4_pass,
                      (unsigned long long) po.res.s5_m4pass,
                      (unsigned long long) po.res.s6_dp12_pass,
                      fmt_w14_json_array(w14).c_str());
      }
    }
    if (fertility_out) *fertility_out = fert;
    if (block_cap) {
      if (emit_block_kick(ctx, st->known_mask, st->val_bits, st->n_words, cut) > 0) {
        ctx->block_kicks_t1.fetch_add(1, std::memory_order_relaxed);
      }
    } else {
      if (emit_e15_kick(ctx, st->known_mask, st->val_bits, st->n_words, cut) > 0) {
        ctx->storm_e15_kicks.fetch_add(1, std::memory_order_relaxed);
      }
    }
    return SHAMAN_FIBER_DROP;
  }

  // Async Tier-2 path (default: non-blocking CaDiCaL SAT generation + Voltron async Tier-2!)
  {
    std::lock_guard<std::mutex> lk(ctx->mu);
    if (!ctx->seen_w14.insert(w14key).second) {
      ctx->dup_w14.fetch_add(1, std::memory_order_relaxed);
    }
    CapRec &cr = ctx->caps[bkey];
    if (cr.state == CapRec::ST_DEAD) {
      ctx->dead_short_circuit.fetch_add(1, std::memory_order_relaxed);
      block_cap = true;
    } else if (cr.state == CapRec::ST_DONE) {
      ctx->done_short_circuit.fetch_add(1, std::memory_order_relaxed);
      block_cap = true;
    } else if (ctx->full_cap_always) {
      if (cr.seen_e15.insert(e15_sig).second) {
        cr.emitted++;
        cr.inflight++;
        should_probe = true;
      }
      block_cap = true;
    } else if (!cr.seen_e15.insert(e15_sig).second) {
      ctx->dup_e15.fetch_add(1, std::memory_order_relaxed);
      block_cap = true;
    } else {
      cr.emitted++;
      cr.inflight++;
      should_probe = true;
      if (cr.state == CapRec::ST_FERTILE && cr.emitted >= cr.budget_m) {
        cr.state = CapRec::ST_DONE;
        block_cap = true;
      }
      fert = (double) (1.0 + cr.best_tier * 100.0 + cr.best_dp4 * 1000.0 + cr.best_ge20 * 100.0);
    }
  }

  if (fertility_out) *fertility_out = fert;
  const bool use_alg = ctx->alg_block_dead && (ctx->block_mode == BM_CAP6);
  if (block_cap) {
    if (emit_block_kick(ctx, st->known_mask, st->val_bits, st->n_words, cut, use_alg) > 0) {
      ctx->block_kicks_t1.fetch_add(1, std::memory_order_relaxed);
    }
    if (!should_probe && use_alg && cut->len > 0) return SHAMAN_FIBER_UNSAT_CUT;
  } else {
    if (emit_e15_kick(ctx, st->known_mask, st->val_bits, st->n_words, cut) > 0) {
      ctx->storm_e15_kicks.fetch_add(1, std::memory_order_relaxed);
    }
  }
  return should_probe ? SHAMAN_FIBER_PROMOTE : SHAMAN_FIBER_DROP;
}

ShamanFiberStatus w79_tier2(void *vctx,
                            const ShamanTrunkSnapshot *snap,
                            ShamanCutOut *cut,
                            ShamanFiberSurvivor *surv,
                            char *witness_json,
                            size_t witness_cap) {
  auto *ctx = static_cast<W79Ctx *>(vctx);
  if (!ctx || !snap || !cut || !surv) return SHAMAN_FIBER_DROP;
  surv->exhaustive = 0;

  uint32_t w14[14];
  uint32_t w17_lock = 0u;
  extract_cap(ctx, snap->val_bits, snap->n_words, w14, w17_lock);
  const Key128 bkey = compute_block_key(ctx, w14, snap->val_bits, snap->n_words);
  const Key128 w14key = hash_w14_full(w14);

  ProbeOutcome po = run_probe_and_update(ctx, w14, w17_lock, bkey, snap, /*already_counted_inflight=*/true);

  if (po.fips_ok) {
    std::string wj = fmt_witness_json(po.res.first_win, po.fips_full39);
    if (witness_json && witness_cap > 0) {
      std::snprintf(witness_json, witness_cap, "%s", wj.c_str());
    }
    surv->valid = 1;
    surv->score = 1e9;
    surv->trunk_hash64 = w14key.lo;
    surv->trunk_hash64_hi = w14key.hi;
    surv->exhaustive = 0;
    surv->has_witness_trunk = 1;
    for (uint32_t w = 0; w < snap->n_words && w < SHAMAN_FIBER_MAX_TRUNK_WORDS; w++) {
      surv->witness_known_mask[w] = snap->known_mask[w];
      surv->witness_val_bits[w] = snap->val_bits[w];
    }
    std::snprintf(surv->metadata_json, SHAMAN_FIBER_SURVIVOR_META_CAP, "%s", wj.c_str());
    return SHAMAN_FIBER_SAT_WIN;
  }

  // Smart CDCL feedback: broadcast dead-cap blocking clause asynchronously back into CaDiCaL!
  if (po.emit_dead_kick) {
    const bool use_alg = ctx->alg_block_dead && (ctx->block_mode == BM_CAP6);
    if (emit_block_kick(ctx, snap->known_mask, snap->val_bits, snap->n_words, cut, use_alg) > 0) {
      ctx->block_kicks_t2.fetch_add(1, std::memory_order_relaxed);
    }
  } else {
    cut->len = 0;
  }

  char kbuf[36];
  std::snprintf(kbuf, sizeof(kbuf), "%016llx%016llx",
                (unsigned long long) bkey.hi, (unsigned long long) bkey.lo);
  surv->valid = (po.tier >= 1) ? 1 : 0;
  surv->score = (double) (po.tier * 100.0 + (double) po.res.s4_dp4_pass * 1000.0 +
                          (double) po.res.s3_ge20_w16 * 100.0 + (double) po.res.s3_sat * 10.0 +
                          std::min(9.0, (double) po.res.s2_leaves * 0.1));
  surv->trunk_hash64 = w14key.lo;
  surv->trunk_hash64_hi = w14key.hi;
  surv->exhaustive = 0;
  std::snprintf(surv->metadata_json, SHAMAN_FIBER_SURVIVOR_META_CAP,
                "{\"cap_key\":\"%s\",\"tier\":%u,\"s2L\":%llu,\"da6\":%llu,"
                "\"ge20\":%llu,\"dp4\":%llu,\"m4pass\":%llu,\"dp12\":%llu,\"dead\":%s,\"w14\":%s}",
                kbuf, po.tier,
                (unsigned long long) po.res.s2_leaves,
                (unsigned long long) po.res.s3_sat,
                (unsigned long long) po.res.s3_ge20_w16,
                (unsigned long long) po.res.s4_dp4_pass,
                (unsigned long long) po.res.s5_m4pass,
                (unsigned long long) po.res.s6_dp12_pass,
                po.is_dead_cap ? "true" : "false",
                fmt_w14_json_array(w14).c_str());

  return po.fertile ? SHAMAN_FIBER_PROMOTE : SHAMAN_FIBER_DROP;
}

void w79_tier2_cancel(void *vctx) {
  auto *ctx = static_cast<W79Ctx *>(vctx);
  if (!ctx) return;
  ctx->cancel_req.store(true, std::memory_order_release);
}

void w79_shutdown(void *vctx) {
  auto *ctx = static_cast<W79Ctx *>(vctx);
  if (!ctx) return;

  if (!ctx->stats_file.empty()) {
    uint64_t n_caps = 0, n_dead = 0, n_fertile = 0, n_done = 0, n_w14 = 0;
    {
      std::lock_guard<std::mutex> lk(ctx->mu);
      n_caps = (uint64_t) ctx->caps.size();
      n_w14 = (uint64_t) ctx->seen_w14.size();
      for (const auto &kv : ctx->caps) {
        if (kv.second.state == CapRec::ST_DEAD) n_dead++;
        if (kv.second.best_tier >= 1) n_fertile++;
        if (kv.second.state == CapRec::ST_DONE) n_done++;
      }
    }
    const char *bm_name = "cap6";
    if (ctx->block_mode == BM_CAP6_E16) bm_name = "cap6_e16";
    else if (ctx->block_mode == BM_CAP6_W16) bm_name = "cap6_w16";
    else if (ctx->block_mode == BM_CAP6_E12) bm_name = "cap6_e12";
    else if (ctx->block_mode == BM_CAP14) bm_name = "cap14";
    else if (ctx->block_mode == BM_TRUNK7) bm_name = "trunk7";
    const char *bo_name = (ctx->block_on == BO_DA6) ? "da6" : (ctx->block_on == BO_DP4 ? "dp4" : "s2");

    std::ostringstream oss;
    oss << "{\n"
        << "  \"mode\": \"" << (ctx->sync_probe ? "sync" : "async_tier2") << "\",\n"
        << "  \"cohort\": \"" << ctx->cohort << "\",\n"
        << "  \"block_mode\": \"" << bm_name << "\",\n"
        << "  \"block_on\": \"" << bo_name << "\",\n"
        << "  \"full_cap_always\": " << (ctx->full_cap_always ? "true" : "false") << ",\n"
        << "  \"alg_block_dead\": " << (ctx->alg_block_dead ? "true" : "false") << ",\n"
        << "  \"voltron\": {\"ok26\":" << ctx->ok26_screen << ",\"f3\":" << ctx->f3_r13
        << ",\"f2ac\":" << ctx->f2_ac << ",\"gapjump\":" << ctx->gapjump
        << ",\"mitm4\":" << ctx->mitm4 << ",\"mitm4_d12_nz\":" << ctx->mitm4_d12_nonzero
        << ",\"f3ac\":" << ctx->f3_ac_r11_b31 << ",\"zeff\":" << ctx->zeff_screen
        << ",\"v76_b0\":" << ctx->v76_b0_parity << ",\"v76_ctz\":" << ctx->v76_ctz_prefix
        << ",\"v76_dp8\":" << ctx->v76_r12_r11_dp8
        << ",\"v77_r10_dp64\":" << ctx->v77_r10_dp64
        << ",\"v77_r10_pre4\":" << ctx->v77_r10_pre4
        << ",\"v77_enum_lim\":" << ctx->v77_r10_dch_enum_lim
        << ",\"v77_dch10_b31\":" << ctx->v77_dch10_b31 << "},\n"
        << "  \"kat_selftest_rc\": " << ctx->kat_selftest_rc.load() << ",\n"
        << "  \"kat_wins\": " << ctx->kat_wins.load() << ",\n"
        << "  \"kat_full39\": " << ctx->kat_full39.load() << ",\n"
        << "  \"kat_wall_s\": " << ctx->kat_wall_s << ",\n"
        << "  \"t1_calls\": " << ctx->t1_calls.load() << ",\n"
        << "  \"dna_ok\": " << ctx->dna_ok.load() << ",\n"
        << "  \"dna_fail\": " << ctx->dna_fail.load() << ",\n"
        << "  \"distinct_w14\": " << n_w14 << ",\n"
        << "  \"distinct_caps\": " << n_caps << ",\n"
        << "  \"dead_caps\": " << n_dead << ",\n"
        << "  \"fertile_caps\": " << n_fertile << ",\n"
        << "  \"done_caps\": " << n_done << ",\n"
        << "  \"dup_w14\": " << ctx->dup_w14.load() << ",\n"
        << "  \"dup_e15\": " << ctx->dup_e15.load() << ",\n"
        << "  \"dead_short_circuit\": " << ctx->dead_short_circuit.load() << ",\n"
        << "  \"done_short_circuit\": " << ctx->done_short_circuit.load() << ",\n"
        << "  \"block_kicks_t1\": " << ctx->block_kicks_t1.load() << ",\n"
        << "  \"block_kicks_t2\": " << ctx->block_kicks_t2.load() << ",\n"
        << "  \"storm_e15_kicks\": " << ctx->storm_e15_kicks.load() << ",\n"
        << "  \"t2_probed\": " << ctx->t2_probed.load() << ",\n"
        << "  \"t2_dead\": " << ctx->t2_dead.load() << ",\n"
        << "  \"t2_nz_s2\": " << ctx->t2_nz_s2.load() << ",\n"
        << "  \"t2_nz_da6\": " << ctx->t2_nz_da6.load() << ",\n"
        << "  \"t2_nz_ge20\": " << ctx->t2_nz_ge20.load() << ",\n"
        << "  \"t2_nz_dp4\": " << ctx->t2_nz_dp4.load() << ",\n"
        << "  \"t2_tot_s2_leaves\": " << ctx->t2_tot_s2_leaves.load() << ",\n"
        << "  \"t2_tot_da6\": " << ctx->t2_tot_da6.load() << ",\n"
        << "  \"t2_tot_ge20\": " << ctx->t2_tot_ge20.load() << ",\n"
        << "  \"t2_tot_dp4\": " << ctx->t2_tot_dp4.load() << ",\n"
        << "  \"t2_tot_m4pass\": " << ctx->t2_tot_m4pass.load() << ",\n"
        << "  \"t2_tot_dp12\": " << ctx->t2_tot_dp12.load() << ",\n"
        << "  \"t2_tot_b9\": " << ctx->t2_tot_b9.load() << ",\n"
        << "  \"t2_tot_m9\": " << ctx->t2_tot_m9.load() << ",\n"
        << "  \"t2_tot_f3_kills\": " << ctx->t2_tot_f3_kills.load() << ",\n"
        << "  \"t2_tot_f2_kills\": " << ctx->t2_tot_f2_kills.load() << ",\n"
        << "  \"t2_tot_f2u2_kills\": " << ctx->t2_tot_f2u2_kills.load() << ",\n"
        << "  \"t2_tot_gj_kills\": " << ctx->t2_tot_gj_kills.load() << ",\n"
        << "  \"t2_tot_mitm4_calls\": " << ctx->t2_tot_mitm4_calls.load() << ",\n"
        << "  \"t2_tot_mitm4_nz\": " << ctx->t2_tot_mitm4_nz.load() << ",\n"
        << "  \"t2_tot_f3ac_kills\": " << ctx->t2_tot_f3ac_kills.load() << ",\n"
        << "  \"t2_tot_zeff_kills\": " << ctx->t2_tot_zeff_kills.load() << ",\n"
        << "  \"t2_tot_v76_b0_kills\": " << ctx->t2_tot_v76_b0_kills.load() << ",\n"
        << "  \"t2_tot_v76_ctz_kills\": " << ctx->t2_tot_v76_ctz_kills.load() << ",\n"
        << "  \"t2_tot_v76_dp8_kills\": " << ctx->t2_tot_v76_dp8_kills.load() << ",\n"
        << "  \"t2_tot_v77_r10dp64_kills\": " << ctx->t2_tot_v77_r10dp64_kills.load() << ",\n"
        << "  \"t2_tot_v77_r10pre4_kills\": " << ctx->t2_tot_v77_r10pre4_kills.load() << ",\n"
        << "  \"t2_tot_v77_r10enum_kills\": " << ctx->t2_tot_v77_r10enum_kills.load() << ",\n"
        << "  \"t2_tot_v77_dch10_kills\": " << ctx->t2_tot_v77_dch10_kills.load() << ",\n"
        << "  \"t2_tot_wins\": " << ctx->t2_tot_wins.load() << ",\n"
        << "  \"t2_tot_full39\": " << ctx->t2_tot_full39.load() << ",\n"
        << "  \"t2_fips_fp\": " << ctx->t2_fips_fp.load() << ",\n"
        << "  \"t2_w61b_fail\": " << ctx->t2_w61b_fail.load() << ",\n"
        << "  \"t2_dw12_fail\": " << ctx->t2_dw12_fail.load() << ",\n"
        << "  \"t2_timed_out\": " << ctx->t2_timed_out.load() << ",\n"
        << "  \"t2_cancelled\": " << ctx->t2_cancelled.load() << ",\n"
        << "  \"t2_probe_s\": " << ((double) ctx->t2_probe_us.load() * 1e-6) << ",\n"
        << "  \"t2_max_hw\": " << ctx->t2_max_hw.load() << ",\n"
        << "  \"t2_max_odd\": " << ctx->t2_max_odd.load() << "\n"
        << "}\n";
    int fd = ::open(ctx->stats_file.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd >= 0) {
      std::string s = oss.str();
      const char *p = s.data();
      size_t rem = s.size();
      while (rem > 0) {
        ssize_t n = ::write(fd, p, rem);
        if (n < 0) { if (errno == EINTR) continue; break; }
        p += n; rem -= (size_t) n;
      }
      ::close(fd);
    }
  }
  delete ctx;
}

const ShamanFiberPluginV1 kPlugin = {
    SHAMAN_FIBER_ABI_VERSION,
    "fiber_sha256_w79_voltron",
    "2.0.0",
    &w79_init,
    &w79_kat_selftest,
    nullptr,
    &w79_tier1,
    &w79_tier2,
    &w79_shutdown,
    (uint32_t) sizeof(ShamanFiberPluginV1),
    0u,
    &w79_tier2_cancel,
};

} // namespace

extern "C" const ShamanFiberPluginV1 *shaman_fiber_plugin_v1(void) {
  return &kPlugin;
}
