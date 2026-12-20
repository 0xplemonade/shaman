// shaman_fiber_engine.hpp -- 3-Tier Sync/Async IPASIR-UP Fiber Oracle Engine,
// Fingerprinted Content-Addressed Persistent Survivor Ledger, Strict Projected
// Benders Cut Gate, Taint-Tracked Sound UNSAT Guard, and Cooperative Cancel.
//
// Zero modifications required to stock CaDiCaL 3.1.0.
//
// Credits & lineage:
//   Built for the shaman ecosystem alongside cryptanalytic work by
//   Dariia Porechna (@dariolina, Yukon ef0e26f8-c821-488c-9326-8eaf0b223028),
//   Lamb (@lamb356, Cube-and-Scan async architecture critique),
//   CyberAxe (@Jbenisek), Devon Jonte (devonjonte/hash-collision-frontier),
//   and @omergoldz.
#pragma once
#include "cadical.hpp"
#include "model.hpp"
#include "shaman_fiber_oracle.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <dlfcn.h>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <queue>
#include <sstream>
#include <string>
#include <sys/file.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace shaman {

struct FiberConfig {
  std::string plugin_path;
  std::string plugin_args;
  std::string ledger_path;
  std::string audit_path;
  int threads = 1;
  uint32_t max_cut_lits = SHAMAN_FIBER_DEFAULT_MAX_CUT_LITS;
  size_t max_queue = 4096;
  bool run_kat = true;       // Boot-time KAT enabled by default
  bool kat_verbose = false;  // Explicit --fiber-kat flag
  bool no_dedup = false;
  bool trust_plugin = false; // Opt-in --fiber-trust-plugin (default: downgrade tainted UNSAT -> UNKNOWN)
};

struct FiberCut {
  std::vector<int32_t> lits;
  bool is_forgettable = true;
  uint32_t kind = SHAMAN_CUT_DIVERSITY_KICK;
};

struct FiberStats {
  std::atomic<uint64_t> tier0_calls{0};
  std::atomic<uint64_t> tier0_cuts{0};
  std::atomic<uint64_t> tier1_calls{0};
  std::atomic<uint64_t> tier1_wins{0};
  std::atomic<uint64_t> tier1_unsat_cuts{0};
  std::atomic<uint64_t> tier1_promotes{0};
  std::atomic<uint64_t> tier1_drops{0};
  std::atomic<uint64_t> tier2_enqueued{0};
  std::atomic<uint64_t> tier2_completed{0};
  std::atomic<uint64_t> tier2_wins{0};
  std::atomic<uint64_t> tier2_cuts{0};
  std::atomic<uint64_t> tier2_dropped_queue_full{0};
  std::atomic<uint64_t> dedup_hits{0};
  std::atomic<uint64_t> dedup_loaded{0};
  std::atomic<uint64_t> survivors_written{0};
  std::atomic<uint64_t> algebraic_cuts_accepted{0};
  std::atomic<uint64_t> diversity_kicks_accepted{0};
  std::atomic<uint64_t> cuts_rejected_invalid{0};
  std::atomic<uint64_t> cuts_rejected_oversize{0};
  std::atomic<uint64_t> async_cuts_emitted{0};
};

struct FiberTaint {
  std::atomic<uint64_t> unverified_cuts{0};
  std::atomic<uint64_t> kicks{0};
  std::atomic<uint64_t> ledger_skips{0};
  std::atomic<uint64_t> plugin_faults{0};
  std::atomic<uint64_t> incomplete_scans{0};
  std::atomic<uint64_t> ledger_io_errors{0};
  std::atomic<uint64_t> cancelled_jobs{0};
};

namespace fiber_detail {

inline uint64_t now_ns() {
  using namespace std::chrono;
  return (uint64_t) duration_cast<nanoseconds>(system_clock::now().time_since_epoch()).count();
}

inline double steady_wall_seconds() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// Self-contained FIPS 180-4 SHA-256 (zero external crypto dependencies).
class Sha256 {
public:
  Sha256() { reset(); }

  void reset() {
    h_[0] = 0x6a09e667u; h_[1] = 0xbb67ae85u; h_[2] = 0x3c6ef372u; h_[3] = 0xa54ff53au;
    h_[4] = 0x510e527fu; h_[5] = 0x9b05688cu; h_[6] = 0x1f83d9abu; h_[7] = 0x5be0cd19u;
    total_bytes_ = 0;
    buf_len_ = 0;
  }

  void update(const void *data, size_t len) {
    const uint8_t *p = static_cast<const uint8_t *>(data);
    total_bytes_ += (uint64_t) len;
    if (buf_len_ > 0) {
      size_t take = std::min(len, 64 - buf_len_);
      std::memcpy(buf_ + buf_len_, p, take);
      buf_len_ += take;
      p += take;
      len -= take;
      if (buf_len_ == 64) {
        compress(buf_);
        buf_len_ = 0;
      }
    }
    while (len >= 64) {
      compress(p);
      p += 64;
      len -= 64;
    }
    if (len > 0) {
      std::memcpy(buf_, p, len);
      buf_len_ = len;
    }
  }

  void update_u32(uint32_t v) {
    uint8_t b[4] = {
        (uint8_t) (v & 0xFFu), (uint8_t) ((v >> 8) & 0xFFu),
        (uint8_t) ((v >> 16) & 0xFFu), (uint8_t) ((v >> 24) & 0xFFu)
    };
    update(b, 4);
  }

  void update_u64(uint64_t v) {
    update_u32((uint32_t) (v & 0xFFFFFFFFu));
    update_u32((uint32_t) (v >> 32));
  }

  void update_str(const std::string &s) {
    update_u64((uint64_t) s.size());
    if (!s.empty()) update(s.data(), s.size());
  }

  void final_bytes(uint8_t out[32]) {
    uint64_t bit_len = total_bytes_ * 8ULL;
    uint8_t pad = 0x80u;
    update(&pad, 1);
    uint8_t zero = 0x00u;
    while (buf_len_ != 56) update(&zero, 1);
    uint8_t len_be[8];
    for (int i = 0; i < 8; i++) len_be[i] = (uint8_t) ((bit_len >> ((7 - i) * 8)) & 0xFFu);
    update(len_be, 8);
    for (int i = 0; i < 8; i++) {
      out[4 * i + 0] = (uint8_t) ((h_[i] >> 24) & 0xFFu);
      out[4 * i + 1] = (uint8_t) ((h_[i] >> 16) & 0xFFu);
      out[4 * i + 2] = (uint8_t) ((h_[i] >> 8) & 0xFFu);
      out[4 * i + 3] = (uint8_t) (h_[i] & 0xFFu);
    }
  }

  std::string final_hex() {
    uint8_t dig[32];
    final_bytes(dig);
    static const char hex[] = "0123456789abcdef";
    std::string s(64, '0');
    for (int i = 0; i < 32; i++) {
      s[(size_t) (2 * i)] = hex[(dig[i] >> 4) & 0xFu];
      s[(size_t) (2 * i + 1)] = hex[dig[i] & 0xFu];
    }
    return s;
  }

private:
  static inline uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

  void compress(const uint8_t block[64]) {
    static const uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
      w[i] = ((uint32_t) block[4 * i] << 24) | ((uint32_t) block[4 * i + 1] << 16) |
             ((uint32_t) block[4 * i + 2] << 8) | (uint32_t) block[4 * i + 3];
    }
    for (int i = 16; i < 64; i++) {
      uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
    uint32_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
    for (int i = 0; i < 64; i++) {
      uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      uint32_t ch = (e & f) ^ (~e & g);
      uint32_t t1 = hh + S1 + ch + K[i] + w[i];
      uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t t2 = S0 + maj;
      hh = g; g = f; f = e; e = d + t1;
      d = c; c = b; b = a; a = t1 + t2;
    }
    h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
    h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
  }

  uint32_t h_[8]{};
  uint8_t buf_[64]{};
  uint64_t total_bytes_ = 0;
  size_t buf_len_ = 0;
};

struct DedupKey {
  uint64_t lo = 0;
  uint64_t hi = 0;
  bool operator==(const DedupKey &o) const { return lo == o.lo && hi == o.hi; }
};

struct DedupKeyHash {
  size_t operator()(const DedupKey &k) const noexcept {
    uint64_t x = k.lo ^ (k.hi * 0x9E3779B97F4A7C15ULL + 0x9E3779B97F4A7C15ULL + (k.lo << 6) + (k.lo >> 2));
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return (size_t) x;
  }
};

inline DedupKey hash_trunk_words_128(const uint32_t *val_bits, uint32_t n_words) {
  Sha256 sha;
  sha.update("trunk128", 8);
  sha.update_u32(n_words);
  for (uint32_t w = 0; w < n_words; w++) sha.update_u32(val_bits[w]);
  uint8_t dig[32];
  sha.final_bytes(dig);
  DedupKey k{};
  for (int i = 0; i < 8; i++) {
    k.lo |= ((uint64_t) dig[i]) << (i * 8);
    k.hi |= ((uint64_t) dig[8 + i]) << (i * 8);
  }
  return k;
}

inline uint64_t hash_cut_lits(const std::vector<int32_t> &lits) {
  std::vector<int32_t> sorted = lits;
  std::sort(sorted.begin(), sorted.end());
  uint64_t h = 14695981039346656037ULL;
  auto mix = [&](uint32_t x) {
    for (int b = 0; b < 4; b++) {
      h ^= (x >> (b * 8)) & 0xFFu;
      h *= 1099511628211ULL;
    }
  };
  mix((uint32_t) sorted.size());
  for (int32_t l : sorted) mix((uint32_t) l);
  return h;
}

inline std::string sanitize_single_line(const char *raw, size_t max_len) {
  if (!raw) return "";
  size_t n = ::strnlen(raw, max_len);
  std::string out;
  out.reserve(n);
  for (size_t i = 0; i < n; i++) {
    unsigned char c = (unsigned char) raw[i];
    if (c < 0x20 || c == 0x7f) out.push_back(' ');
    else out.push_back((char) c);
  }
  return out;
}

inline std::string json_escape(const std::string &s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
    case '\"': out += "\\\""; break;
    case '\\': out += "\\\\"; break;
    case '\b': out += "\\b"; break;
    case '\f': out += "\\f"; break;
    case '\n': out += "\\n"; break;
    case '\r': out += "\\r"; break;
    case '\t': out += "\\t"; break;
    default:
      if (c < 0x20 || c == 0x7f) {
        char buf[8];
        snprintf(buf, sizeof buf, "\\u%04x", (unsigned) c);
        out += buf;
      } else {
        out.push_back((char) c);
      }
    }
  }
  return out;
}

// Strict single-line RFC 8259 JSON grammar validator (forbids all raw control chars <0x20 and 0x7f).
class StrictJsonValidator {
public:
  explicit StrictJsonValidator(const std::string &s) : s_(s) {}

  bool is_valid_object() {
    for (unsigned char c : s_) {
      if (c < 0x20 || c == 0x7f) return false;
    }
    skip_sp();
    if (!parse_object(0)) return false;
    skip_sp();
    return pos_ == s_.size();
  }

private:
  static constexpr int MAX_DEPTH = 16;

  void skip_sp() {
    while (pos_ < s_.size() && s_[pos_] == ' ') pos_++;
  }

  bool parse_value(int depth) {
    if (depth > MAX_DEPTH) return false;
    skip_sp();
    if (pos_ >= s_.size()) return false;
    char c = s_[pos_];
    if (c == '{') return parse_object(depth + 1);
    if (c == '[') return parse_array(depth + 1);
    if (c == '"') return parse_string();
    if (c == 't') return match_lit("true");
    if (c == 'f') return match_lit("false");
    if (c == 'n') return match_lit("null");
    if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
    return false;
  }

  bool match_lit(const char *lit) {
    size_t n = std::strlen(lit);
    if (s_.size() - pos_ < n) return false;
    if (s_.compare(pos_, n, lit) != 0) return false;
    pos_ += n;
    return true;
  }

  bool parse_string() {
    if (pos_ >= s_.size() || s_[pos_] != '"') return false;
    pos_++;
    while (pos_ < s_.size()) {
      unsigned char c = (unsigned char) s_[pos_++];
      if (c == '"') return true;
      if (c < 0x20 || c == 0x7f) return false;
      if (c == '\\') {
        if (pos_ >= s_.size()) return false;
        char e = s_[pos_++];
        if (e == '"' || e == '\\' || e == '/' || e == 'b' || e == 'f' || e == 'n' || e == 'r' || e == 't') {
          continue;
        }
        if (e == 'u') {
          if (s_.size() - pos_ < 4) return false;
          for (int k = 0; k < 4; k++) {
            char h = s_[pos_++];
            bool is_hex = (h >= '0' && h <= '9') || (h >= 'a' && h <= 'f') || (h >= 'A' && h <= 'F');
            if (!is_hex) return false;
          }
          continue;
        }
        return false;
      }
    }
    return false;
  }

  bool parse_number() {
    if (pos_ < s_.size() && s_[pos_] == '-') pos_++;
    if (pos_ >= s_.size()) return false;
    if (s_[pos_] == '0') {
      pos_++;
    } else if (s_[pos_] >= '1' && s_[pos_] <= '9') {
      while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') pos_++;
    } else {
      return false;
    }
    if (pos_ < s_.size() && s_[pos_] == '.') {
      pos_++;
      if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') return false;
      while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') pos_++;
    }
    if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
      pos_++;
      if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) pos_++;
      if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') return false;
      while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') pos_++;
    }
    return true;
  }

  bool parse_array(int depth) {
    if (depth > MAX_DEPTH || pos_ >= s_.size() || s_[pos_] != '[') return false;
    pos_++;
    skip_sp();
    if (pos_ < s_.size() && s_[pos_] == ']') { pos_++; return true; }
    for (;;) {
      if (!parse_value(depth)) return false;
      skip_sp();
      if (pos_ >= s_.size()) return false;
      if (s_[pos_] == ']') { pos_++; return true; }
      if (s_[pos_] != ',') return false;
      pos_++;
    }
  }

  bool parse_object(int depth) {
    if (depth > MAX_DEPTH || pos_ >= s_.size() || s_[pos_] != '{') return false;
    pos_++;
    skip_sp();
    if (pos_ < s_.size() && s_[pos_] == '}') { pos_++; return true; }
    for (;;) {
      skip_sp();
      if (!parse_string()) return false;
      skip_sp();
      if (pos_ >= s_.size() || s_[pos_] != ':') return false;
      pos_++;
      if (!parse_value(depth)) return false;
      skip_sp();
      if (pos_ >= s_.size()) return false;
      if (s_[pos_] == '}') { pos_++; return true; }
      if (s_[pos_] != ',') return false;
      pos_++;
    }
  }

  const std::string &s_;
  size_t pos_ = 0;
};

inline std::string sanitize_json_object(const char *raw, size_t max_len) {
  if (!raw || max_len == 0) return "{}";
  size_t n = ::strnlen(raw, max_len);
  if (n == 0) return "{}";
  std::string s(raw, n);
  size_t a = 0;
  while (a < s.size() && s[a] == ' ') a++;
  size_t b = s.size();
  while (b > a && s[b - 1] == ' ') b--;
  if (a == b) return "{}";
  std::string trimmed = s.substr(a, b - a);
  StrictJsonValidator v(trimmed);
  if (v.is_valid_object()) return trimmed;
  return "{\"raw\":\"" + json_escape(s) + "\"}";
}

struct ParsedLedgerRow {
  std::string type;
  std::string status;
  std::string fp;
  bool has_complete = false;
  bool complete = false;
  bool has_hash64 = false;
  uint64_t hash64 = 0;
  bool has_hash128 = false;
  DedupKey hash128{};
};

inline bool parse_hex64(const std::string &s, uint64_t &out) {
  if (s.empty()) return false;
  char *ep = nullptr;
  errno = 0;
  unsigned long long v = std::strtoull(s.c_str(), &ep, 0);
  if (errno || ep == s.c_str() || *ep != '\0') return false;
  out = (uint64_t) v;
  return true;
}

inline bool parse_hex128(const std::string &s, DedupKey &out) {
  std::string hex = s;
  if (hex.size() >= 2 && hex[0] == '0' && (hex[1] == 'x' || hex[1] == 'X')) hex = hex.substr(2);
  if (hex.size() != 32) return false;
  uint64_t hi = 0, lo = 0;
  for (int i = 0; i < 16; i++) {
    auto nib = [](char c, uint64_t &d) -> bool {
      if (c >= '0' && c <= '9') { d = (uint64_t) (c - '0'); return true; }
      if (c >= 'a' && c <= 'f') { d = (uint64_t) (10 + c - 'a'); return true; }
      if (c >= 'A' && c <= 'F') { d = (uint64_t) (10 + c - 'A'); return true; }
      return false;
    };
    uint64_t dh = 0, dl = 0;
    if (!nib(hex[(size_t) i], dh) || !nib(hex[(size_t) (16 + i)], dl)) return false;
    hi = (hi << 4) | dh;
    lo = (lo << 4) | dl;
  }
  out.hi = hi;
  out.lo = lo;
  return true;
}

// Extract ONLY top-level keys from a strictly validated JSON object (immune to nested/raw injection).
inline bool parse_ledger_row_top_level(const std::string &line, ParsedLedgerRow &row) {
  StrictJsonValidator val(line);
  if (!val.is_valid_object()) return false;

  size_t pos = 0;
  auto skip_sp = [&]() { while (pos < line.size() && line[pos] == ' ') pos++; };
  auto read_raw_string = [&](std::string &out) -> bool {
    if (pos >= line.size() || line[pos] != '"') return false;
    pos++;
    out.clear();
    while (pos < line.size()) {
      char c = line[pos++];
      if (c == '"') return true;
      if (c == '\\') {
        if (pos >= line.size()) return false;
        char e = line[pos++];
        switch (e) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u':
          if (line.size() - pos < 4) return false;
          pos += 4;
          out.push_back('?');
          break;
        default: return false;
        }
      } else {
        out.push_back(c);
      }
    }
    return false;
  };
  auto skip_value = [&]() {
    skip_sp();
    if (pos >= line.size()) return;
    char c = line[pos];
    if (c == '"') {
      std::string dummy;
      (void) read_raw_string(dummy);
      return;
    }
    if (c == '{' || c == '[') {
      int depth = 0;
      bool in_str = false;
      while (pos < line.size()) {
        char ch = line[pos++];
        if (in_str) {
          if (ch == '\\' && pos < line.size()) pos++;
          else if (ch == '"') in_str = false;
        } else {
          if (ch == '"') in_str = true;
          else if (ch == '{' || ch == '[') depth++;
          else if (ch == '}' || ch == ']') {
            depth--;
            if (depth == 0) return;
          }
        }
      }
      return;
    }
    while (pos < line.size() && line[pos] != ',' && line[pos] != '}' && line[pos] != ' ') pos++;
  };

  skip_sp();
  if (pos >= line.size() || line[pos] != '{') return false;
  pos++;
  skip_sp();
  if (pos < line.size() && line[pos] == '}') return true;
  while (pos < line.size()) {
    skip_sp();
    std::string key;
    if (!read_raw_string(key)) return false;
    skip_sp();
    if (pos >= line.size() || line[pos] != ':') return false;
    pos++;
    skip_sp();
    if (key == "type" && pos < line.size() && line[pos] == '"') {
      (void) read_raw_string(row.type);
    } else if (key == "status" && pos < line.size() && line[pos] == '"') {
      (void) read_raw_string(row.status);
    } else if (key == "fp" && pos < line.size() && line[pos] == '"') {
      (void) read_raw_string(row.fp);
    } else if (key == "complete") {
      if (line.compare(pos, 4, "true") == 0) {
        row.has_complete = true; row.complete = true; pos += 4;
      } else if (line.compare(pos, 5, "false") == 0) {
        row.has_complete = true; row.complete = false; pos += 5;
      } else {
        skip_value();
      }
    } else if (key == "trunk_hash64" && pos < line.size() && line[pos] == '"') {
      std::string v;
      if (read_raw_string(v) && parse_hex64(v, row.hash64)) row.has_hash64 = true;
    } else if (key == "trunk_hash128" && pos < line.size() && line[pos] == '"') {
      std::string v;
      if (read_raw_string(v) && parse_hex128(v, row.hash128)) row.has_hash128 = true;
    } else {
      skip_value();
    }
    skip_sp();
    if (pos < line.size() && line[pos] == ',') { pos++; continue; }
    if (pos < line.size() && line[pos] == '}') return true;
    return false;
  }
  return false;
}

inline bool write_all_fd(int fd, const char *data, size_t len) {
  size_t off = 0;
  while (off < len) {
    ssize_t n = ::write(fd, data + off, len - off);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    off += (size_t) n;
  }
  return true;
}

} // namespace fiber_detail

class FiberEngine {
public:
  FiberStats stats;
  FiberTaint taint;

  FiberEngine() = default;
  ~FiberEngine() { shutdown(); }

  FiberEngine(const FiberEngine &) = delete;
  FiberEngine &operator=(const FiberEngine &) = delete;

  static int should_cancel_trampoline(const void *cookie) {
    if (!cookie) return 0;
    const auto *eng = static_cast<const FiberEngine *>(cookie);
    return eng->should_stop() ? 1 : 0;
  }

  void set_external_stop(const std::atomic<int> *sig_flag, double deadline_wall) {
    ext_sig_stop_.store(sig_flag, std::memory_order_release);
    deadline_wall_.store(deadline_wall, std::memory_order_release);
  }

  bool should_stop() const {
    if (cancel_flag_.load(std::memory_order_acquire) != 0u) return true;
    if (win_flag_.load(std::memory_order_acquire)) return true;
    if (stop_flag_.load(std::memory_order_acquire)) return true;
    const std::atomic<int> *sf = ext_sig_stop_.load(std::memory_order_acquire);
    if (sf && sf->load(std::memory_order_relaxed) != 0) return true;
    double dl = deadline_wall_.load(std::memory_order_acquire);
    if (dl > 0.0 && fiber_detail::steady_wall_seconds() > dl) return true;
    return false;
  }

  bool run_is_clean() const {
    return taint.unverified_cuts.load(std::memory_order_acquire) == 0 &&
           taint.kicks.load(std::memory_order_acquire) == 0 &&
           taint.ledger_skips.load(std::memory_order_acquire) == 0 &&
           taint.plugin_faults.load(std::memory_order_acquire) == 0 &&
           taint.incomplete_scans.load(std::memory_order_acquire) == 0 &&
           taint.ledger_io_errors.load(std::memory_order_acquire) == 0 &&
           taint.cancelled_jobs.load(std::memory_order_acquire) == 0 &&
           stats.tier2_dropped_queue_full.load(std::memory_order_acquire) == 0;
  }

  bool has_hard_unsat_blocker() const {
    return stats.tier2_dropped_queue_full.load(std::memory_order_acquire) > 0 ||
           taint.cancelled_jobs.load(std::memory_order_acquire) > 0 ||
           taint.incomplete_scans.load(std::memory_order_acquire) > 0 ||
           taint.plugin_faults.load(std::memory_order_acquire) > 0 ||
           taint.ledger_io_errors.load(std::memory_order_acquire) > 0;
  }

  bool init(const Cnf &cnf, const FiberConfig &cfg, std::string &err) {
    cfg_ = cfg;
    nvars_ = cnf.nvars;
    // Hard defensive bounds even when invoked directly via C++ API (P1-3 / P3-5).
    cfg_.threads = std::max(1, std::min(256, cfg_.threads));
    if (cfg_.max_cut_lits == 0) cfg_.max_cut_lits = SHAMAN_FIBER_DEFAULT_MAX_CUT_LITS;
    cfg_.max_cut_lits = std::max<uint32_t>(1u, std::min<uint32_t>(SHAMAN_FIBER_MAX_CUT_LITS_HARD_CAP, cfg_.max_cut_lits));
    cfg_.max_queue = std::max<size_t>(1u, std::min<size_t>(65536u, cfg_.max_queue));

    // Deferred DIMACS c fiber_* parse errors (P3-3: only fatal when --fiber-plugin is requested).
    if (!cnf.fiber.parse_errors.empty()) {
      err = cnf.fiber.parse_errors[0];
      return false;
    }
    if (cnf.fiber.trunks.empty()) {
      err = "CNF contains no 'c fiber_trunk' directives";
      return false;
    }
    if (cnf.fiber.trunks.size() > SHAMAN_FIBER_MAX_TRUNK_WORDS) {
      err = "too many c fiber_trunk words (max " + std::to_string(SHAMAN_FIBER_MAX_TRUNK_WORDS) + ")";
      return false;
    }

    // Build schema & trunk variable membership sets (with role=cut vs role=free, P2-1, P3-3).
    words_.clear();
    word_names_.clear();
    trunk_var_set_.clear();
    cut_var_set_.clear();
    free_var_set_.clear();
    var_to_slots_.assign((size_t) nvars_ + 1, {});
    word_expected_.assign(cnf.fiber.trunks.size(), 0);
    std::unordered_map<std::string, uint32_t> name_to_idx;

    for (size_t wi = 0; wi < cnf.fiber.trunks.size(); wi++) {
      const auto &spec = cnf.fiber.trunks[wi];
      if (name_to_idx.count(spec.name) != 0) {
        err = "duplicate c fiber_trunk name '" + spec.name + "'";
        return false;
      }
      word_names_.push_back(spec.name);
      name_to_idx[spec.name] = (uint32_t) wi;
      ShamanTrunkWord sw{};
      sw.name = nullptr; // patched after vector stops reallocating
      sw.role = (spec.role == 1) ? (uint32_t) SHAMAN_TRUNK_ROLE_FREE : (uint32_t) SHAMAN_TRUNK_ROLE_CUT;
      uint32_t expected = 0;
      for (int b = 0; b < 32; b++) {
        int32_t v = spec.vars[(size_t) b];
        if (v < 0 || v > nvars_) {
          err = "c fiber_trunk '" + spec.name + "' references out-of-range var " + std::to_string(v) +
                " (nvars=" + std::to_string(nvars_) + ")";
          return false;
        }
        sw.vars[b] = v;
        if (v > 0) {
          trunk_var_set_.insert(v);
          if (sw.role == (uint32_t) SHAMAN_TRUNK_ROLE_FREE) free_var_set_.insert(v);
          else cut_var_set_.insert(v);
          var_to_slots_[(size_t) v].push_back({(uint16_t) wi, (uint8_t) b});
          expected++;
        }
      }
      if (expected == 0) {
        err = "c fiber_trunk '" + spec.name + "' has zero positive CNF variables";
        return false;
      }
      word_expected_[wi] = expected;
      words_.push_back(sw);
    }
    // If a variable was explicitly marked role=free in any word, forbid it from ALGEBRAIC cuts.
    for (int32_t fv : free_var_set_) cut_var_set_.erase(fv);

    for (size_t wi = 0; wi < words_.size(); wi++) words_[wi].name = word_names_[wi].c_str();
    trunk_vars_sorted_.assign(trunk_var_set_.begin(), trunk_var_set_.end());
    std::sort(trunk_vars_sorted_.begin(), trunk_vars_sorted_.end());
    cut_vars_sorted_.assign(cut_var_set_.begin(), cut_var_set_.end());
    std::sort(cut_vars_sorted_.begin(), cut_vars_sorted_.end());

    // Metadata pointers.
    meta_keys_str_.clear();
    meta_vals_str_.clear();
    for (const auto &kv : cnf.fiber.meta) {
      meta_keys_str_.push_back(kv.first);
      meta_vals_str_.push_back(kv.second);
    }
    meta_keys_ptr_.clear();
    meta_vals_ptr_.clear();
    for (size_t i = 0; i < meta_keys_str_.size(); i++) {
      meta_keys_ptr_.push_back(meta_keys_str_[i].c_str());
      meta_vals_ptr_.push_back(meta_vals_str_[i].c_str());
    }

    // Trigger masks (max 64 triggers, reject duplicate trigger IDs, P3-3).
    trigger_masks_.clear();
    word_triggers_.assign(words_.size(), {});
    std::unordered_set<uint32_t> seen_trigger_ids;
    for (const auto &tr : cnf.fiber.triggers) {
      if (tr.id >= SHAMAN_FIBER_MAX_TRIGGERS) {
        err = "c fiber_trigger id out of range (max 63)";
        return false;
      }
      if (!seen_trigger_ids.insert(tr.id).second) {
        err = "duplicate c fiber_trigger id " + std::to_string(tr.id);
        return false;
      }
      if (tr.id >= trigger_masks_.size()) trigger_masks_.resize((size_t) tr.id + 1, 0ULL);
      uint64_t mask = 0;
      for (const auto &wn : tr.word_names) {
        auto it = name_to_idx.find(wn);
        if (it == name_to_idx.end()) {
          err = "c fiber_trigger references unknown trunk word '" + wn + "'";
          return false;
        }
        mask |= (1ULL << it->second);
      }
      trigger_masks_[tr.id] = mask;
    }
    trigger_word_counts_.assign(trigger_masks_.size(), 0);
    for (size_t tid = 0; tid < trigger_masks_.size(); tid++) {
      uint64_t m = trigger_masks_[tid];
      uint32_t cnt = 0;
      for (size_t wi = 0; wi < words_.size(); wi++) {
        if ((m >> wi) & 1ULL) {
          word_triggers_[wi].push_back((uint32_t) tid);
          cnt++;
        }
      }
      trigger_word_counts_[tid] = cnt;
    }

    // dlopen plugin & validate ABI BEFORE computing run fingerprint / loading ledger.
    dl_handle_ = ::dlopen(cfg_.plugin_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!dl_handle_) {
      err = "dlopen failed for '" + cfg_.plugin_path + "': " + std::string(dlerror() ? dlerror() : "unknown error");
      return false;
    }
    dlerror();
    void *sym = ::dlsym(dl_handle_, SHAMAN_FIBER_ENTRY_SYMBOL);
    const char *dl_err = dlerror();
    if (dl_err || !sym) {
      err = "missing entry symbol '" SHAMAN_FIBER_ENTRY_SYMBOL "' in '" + cfg_.plugin_path + "'";
      shutdown();
      return false;
    }
    shaman_fiber_entry_fn entry = reinterpret_cast<shaman_fiber_entry_fn>(sym);
    try {
      plugin_ = entry();
    } catch (...) {
      err = "plugin entry function threw an uncaught C++ exception";
      shutdown();
      return false;
    }
    if (!plugin_) {
      err = "plugin entry returned NULL";
      shutdown();
      return false;
    }
    if (plugin_->abi_version != SHAMAN_FIBER_ABI_VERSION) {
      err = "ABI version mismatch: expected " + std::to_string(SHAMAN_FIBER_ABI_VERSION) +
            ", got " + std::to_string(plugin_->abi_version);
      shutdown();
      return false;
    }
    if (plugin_->struct_size != 0 && plugin_->struct_size != sizeof(ShamanFiberPluginV1)) {
      err = "ABI struct_size mismatch: expected " + std::to_string(sizeof(ShamanFiberPluginV1)) +
            ", got " + std::to_string(plugin_->struct_size);
      shutdown();
      return false;
    }
    if (!plugin_->init || !plugin_->tier1_trunk_check || !plugin_->shutdown) {
      err = "plugin missing required hooks (init, tier1_trunk_check, shutdown)";
      shutdown();
      return false;
    }
    plugin_flags_ = (plugin_->struct_size == sizeof(ShamanFiberPluginV1)) ? plugin_->flags : 0u;
    tier01_thread_safe_ = (plugin_flags_ & SHAMAN_FIBER_FLAG_TIER01_THREAD_SAFE) != 0u;
    plugin_name_safe_ = fiber_detail::sanitize_single_line(
        plugin_->name ? plugin_->name : "unknown", 256);
    plugin_version_safe_ = fiber_detail::sanitize_single_line(
        plugin_->version_tag ? plugin_->version_tag : "0", 128);

    // Compute cryptographic SHA-256 run fingerprint (P0-2).
    run_fp_ = compute_run_fingerprint(cnf);

    // Open persistent ledger (load fingerprint-verified EXHAUSTED_UNSAT dedup set, repair torn tail, open O_APPEND).
    if (!cfg_.ledger_path.empty()) {
      if (!load_and_open_ledger(cfg_.ledger_path, err)) {
        shutdown();
        return false;
      }
    }

    // Open optional algebraic cut audit log.
    if (!cfg_.audit_path.empty()) {
      int afd = ::open(cfg_.audit_path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC | O_NOFOLLOW, 0644);
      if (afd < 0) {
        err = "cannot open --fiber-audit '" + cfg_.audit_path + "': " + strerror(errno);
        shutdown();
        return false;
      }
      audit_fp_ = ::fdopen(afd, "a");
      if (!audit_fp_) {
        ::close(afd);
        err = "fdopen failed for --fiber-audit '" + cfg_.audit_path + "'";
        shutdown();
        return false;
      }
    }

    ShamanTrunkSchema schema{};
    schema.words = words_.data();
    schema.n_words = (uint32_t) words_.size();
    schema.meta_keys = meta_keys_ptr_.empty() ? nullptr : meta_keys_ptr_.data();
    schema.meta_vals = meta_vals_ptr_.empty() ? nullptr : meta_vals_ptr_.data();
    schema.n_meta = (uint32_t) meta_keys_ptr_.size();
    schema.n_triggers = (uint32_t) trigger_masks_.size();
    schema.trigger_word_masks = trigger_masks_.empty() ? nullptr : trigger_masks_.data();

    try {
      ctx_ = plugin_->init(&schema, cfg_.plugin_args.c_str());
    } catch (...) {
      err = "plugin init() threw an uncaught C++ exception";
      shutdown();
      return false;
    }
    if (!ctx_) {
      err = "plugin init() returned NULL";
      shutdown();
      return false;
    }

    initialized_ = true;
    return true;
  }

  bool run_kat_selftest(std::string &err) {
    if (!initialized_) { err = "fiber engine not initialized"; return false; }

    // 0) Verify built-in SHA-256 against FIPS 180-4 "abc" test vector.
    {
      fiber_detail::Sha256 sha;
      sha.update("abc", 3);
      if (sha.final_hex() != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") {
        err = "engine KAT failed: SHA-256 FIPS test vector mismatch";
        return false;
      }
    }

    if (plugin_->kat_selftest) {
      int rc = -1;
      try {
        rc = plugin_->kat_selftest(ctx_);
      } catch (...) {
        err = "plugin kat_selftest() threw an uncaught C++ exception";
        return false;
      }
      if (rc != 0) {
        err = "plugin kat_selftest() failed with rc=" + std::to_string(rc);
        return false;
      }
    }

    // Engine-side cut-gate self-test:
    // 1) Out-of-trunk literal MUST be rejected.
    {
      int32_t bad_lits[1] = {nvars_ + 1};
      ShamanCutOut co{};
      co.lits = bad_lits;
      co.cap = 1;
      co.len = 1;
      co.kind = SHAMAN_CUT_ALGEBRAIC;
      co.is_forgettable = 0;
      FiberCut fc;
      if (validate_cut_impl(co, fc, /*count_stats=*/false, nullptr)) {
        err = "engine KAT failed: accepted out-of-trunk cut literal";
        return false;
      }
    }
    // 2) Oversized SHAMAN_CUT_ALGEBRAIC (> max_cut_lits) MUST be rejected.
    {
      std::vector<int32_t> big;
      big.reserve(cfg_.max_cut_lits + 1);
      for (uint32_t i = 0; i <= cfg_.max_cut_lits; i++) {
        big.push_back((i < cut_vars_sorted_.size()) ? cut_vars_sorted_[i] : (nvars_ + 1));
      }
      ShamanCutOut co{};
      co.lits = big.data();
      co.cap = (uint32_t) big.size();
      co.len = (uint32_t) big.size();
      co.kind = SHAMAN_CUT_ALGEBRAIC;
      co.is_forgettable = 0;
      FiberCut fc;
      if (validate_cut_impl(co, fc, /*count_stats=*/false, nullptr)) {
        err = "engine KAT failed: accepted oversized algebraic cut";
        return false;
      }
    }
    // 3) Valid single role=cut trunk literal (if any) MUST be accepted as algebraic.
    if (!cut_vars_sorted_.empty()) {
      int32_t ok_lits[1] = {cut_vars_sorted_[0]};
      ShamanCutOut co{};
      co.lits = ok_lits;
      co.cap = 1;
      co.len = 1;
      co.kind = SHAMAN_CUT_ALGEBRAIC;
      co.is_forgettable = 0;
      FiberCut fc;
      if (!validate_cut_impl(co, fc, /*count_stats=*/false, nullptr) || fc.is_forgettable) {
        err = "engine KAT failed: rejected valid algebraic trunk cut";
        return false;
      }
    }
    // 4) role=free literal MUST be rejected in ALGEBRAIC cuts (P2-1).
    if (!free_var_set_.empty()) {
      int32_t free_lit[1] = {*free_var_set_.begin()};
      ShamanCutOut co{};
      co.lits = free_lit;
      co.cap = 1;
      co.len = 1;
      co.kind = SHAMAN_CUT_ALGEBRAIC;
      co.is_forgettable = 0;
      FiberCut fc;
      if (validate_cut_impl(co, fc, /*count_stats=*/false, nullptr)) {
        err = "engine KAT failed: accepted role=free literal in algebraic cut";
        return false;
      }
    }
    return true;
  }

  void start_workers() {
    if (!initialized_ || !plugin_->tier2_async_scan || workers_started_) return;
    stop_flag_.store(false, std::memory_order_release);
    cancel_flag_.store(0u, std::memory_order_release);
    workers_started_ = true;
    int nt = std::max(1, cfg_.threads);
    workers_.reserve((size_t) nt);
    for (int i = 0; i < nt; i++) {
      workers_.emplace_back([this]() { worker_loop(); });
    }
  }

  void cancel_all() {
    cancel_flag_.store(1u, std::memory_order_release);
    uint64_t dropped = 0;
    {
      std::lock_guard<std::mutex> lk(q_mutex_);
      dropped = (uint64_t) pq_.size();
      while (!pq_.empty()) pq_.pop();
    }
    if (dropped > 0) taint.cancelled_jobs.fetch_add(dropped, std::memory_order_relaxed);
    if (ctx_ && plugin_ && plugin_->struct_size == sizeof(ShamanFiberPluginV1) && plugin_->tier2_cancel) {
      try {
        plugin_->tier2_cancel(ctx_);
      } catch (...) {
        taint.plugin_faults.fetch_add(1, std::memory_order_relaxed);
      }
    }
    q_cv_.notify_all();
    q_drained_cv_.notify_all();
  }

  // Wait for queued/in-flight Tier-2 jobs to finish, cancelling immediately on WIN,
  // external signal, or wall-clock deadline (P1-2).
  void drain_workers(double deadline_wall = 0.0) {
    if (!workers_started_) return;
    const double eff_dl = (deadline_wall > 0.0) ? deadline_wall : deadline_wall_.load(std::memory_order_acquire);
    std::unique_lock<std::mutex> lk(q_mutex_);
    for (;;) {
      if ((pq_.empty() && active_workers_ == 0) ||
          win_flag_.load(std::memory_order_acquire) ||
          cancel_flag_.load(std::memory_order_acquire) != 0u) {
        break;
      }
      const std::atomic<int> *sf = ext_sig_stop_.load(std::memory_order_acquire);
      const bool sig_hit = (sf && sf->load(std::memory_order_relaxed) != 0);
      const bool dl_hit = (eff_dl > 0.0 && fiber_detail::steady_wall_seconds() >= eff_dl);
      if (sig_hit || dl_hit) {
        lk.unlock();
        cancel_all();
        return;
      }
      q_drained_cv_.wait_for(lk, std::chrono::milliseconds(10));
    }
  }

  void stop_workers() {
    if (!workers_started_) return;
    cancel_all();
    {
      std::lock_guard<std::mutex> lk(q_mutex_);
      stop_flag_.store(true, std::memory_order_release);
    }
    q_cv_.notify_all();
    for (auto &t : workers_) {
      if (t.joinable()) t.join();
    }
    workers_.clear();
    workers_started_ = false;
  }

  void shutdown() {
    stop_workers();
    if (ctx_ && plugin_ && plugin_->shutdown) {
      try {
        plugin_->shutdown(ctx_);
      } catch (...) {
        taint.plugin_faults.fetch_add(1, std::memory_order_relaxed);
      }
      ctx_ = nullptr;
    }
    if (audit_fp_) {
      std::fclose(audit_fp_);
      audit_fp_ = nullptr;
    }
    if (ledger_fd_ >= 0) {
      ::close(ledger_fd_);
      ledger_fd_ = -1;
    }
    if (dl_handle_) {
      ::dlclose(dl_handle_);
      dl_handle_ = nullptr;
    }
    plugin_ = nullptr;
    initialized_ = false;
  }

  // Register every declared fiber_trunk variable as observed with CaDiCaL.
  void register_observed_vars(CaDiCaL::Solver *solver) const {
    if (!solver) return;
    for (int32_t v : trunk_vars_sorted_) solver->add_observed_var(v);
  }

  size_t register_tracker() {
    std::lock_guard<std::mutex> lk(cut_mutex_);
    size_t id = tracker_async_cuts_.size();
    tracker_async_cuts_.emplace_back();
    return id;
  }

  bool is_initialized() const { return initialized_; }
  bool has_tier2() const { return plugin_ && plugin_->tier2_async_scan != nullptr; }
  bool has_win() const { return win_flag_.load(std::memory_order_acquire); }
  bool had_dropped_jobs() const { return stats.tier2_dropped_queue_full.load(std::memory_order_acquire) > 0; }
  uint32_t n_words() const { return (uint32_t) words_.size(); }
  uint32_t n_triggers() const { return (uint32_t) trigger_masks_.size(); }
  uint32_t max_cut_lits() const { return cfg_.max_cut_lits; }
  int nvars() const { return nvars_; }
  const char *plugin_name() const { return plugin_name_safe_.c_str(); }
  const char *plugin_version() const { return plugin_version_safe_.c_str(); }
  const std::string &run_fingerprint() const { return run_fp_; }
  uint64_t ledger_fp_mismatches() const { return ledger_fp_mismatches_; }
  const std::vector<int32_t> &trunk_vars() const { return trunk_vars_sorted_; }
  const std::vector<ShamanTrunkWord> &words() const { return words_; }
  const std::vector<uint32_t> &word_expected() const { return word_expected_; }
  const std::vector<uint32_t> &trigger_word_counts() const { return trigger_word_counts_; }
  const std::vector<std::vector<uint32_t>> &word_triggers() const { return word_triggers_; }
  const std::vector<std::vector<std::pair<uint16_t, uint8_t>>> &var_to_slots() const { return var_to_slots_; }

  std::string win_witness_json() const {
    std::lock_guard<std::mutex> lk(win_mutex_);
    return win_witness_json_;
  }
  uint64_t win_trunk_hash64() const {
    std::lock_guard<std::mutex> lk(win_mutex_);
    return win_trunk_hash64_;
  }
  std::string win_source() const {
    std::lock_guard<std::mutex> lk(win_mutex_);
    return win_source_;
  }
  int win_worker_id() const {
    std::lock_guard<std::mutex> lk(win_mutex_);
    return win_worker_id_;
  }

  // Verify every all-known-trunk clause of the CNF against the recorded win trunk assignment (P1-4).
  bool verify_win_trunk_clauses(const Cnf &cnf, long &falsified_out, size_t &checked_out,
                                std::vector<int32_t> &trunk_model_lits) const {
    falsified_out = 0;
    checked_out = 0;
    trunk_model_lits.clear();
    std::array<uint32_t, SHAMAN_FIBER_MAX_TRUNK_WORDS> km{};
    std::array<uint32_t, SHAMAN_FIBER_MAX_TRUNK_WORDS> vb{};
    uint32_t nw = 0;
    {
      std::lock_guard<std::mutex> lk(win_mutex_);
      if (!win_has_trunk_) return true;
      km = win_known_mask_;
      vb = win_val_bits_;
      nw = std::min<uint32_t>(win_n_words_, (uint32_t) words_.size());
    }
    std::vector<int8_t> val((size_t) nvars_ + 1, 0);
    for (uint32_t w = 0; w < nw; w++) {
      for (int b = 0; b < 32; b++) {
        int32_t v = words_[w].vars[b];
        if (v <= 0 || v > nvars_) continue;
        if (!((km[w] >> b) & 1u)) continue;
        int8_t s = ((vb[w] >> b) & 1u) ? 1 : -1;
        if (val[(size_t) v] != 0 && val[(size_t) v] != s) {
          // Contradictory witness bits on aliased trunk variable.
          falsified_out++;
        }
        val[(size_t) v] = s;
      }
    }
    for (int32_t v : trunk_vars_sorted_) {
      if (v > 0 && v <= nvars_ && val[(size_t) v] != 0) {
        trunk_model_lits.push_back(val[(size_t) v] > 0 ? v : -v);
      }
    }
    // Check every CNF clause whose variables are all assigned in val[].
    bool all_known = true;
    bool sat = false;
    bool any_lit = false;
    for (int l : cnf.lits) {
      if (l == 0) {
        if (any_lit && all_known) {
          checked_out++;
          if (!sat) falsified_out++;
        }
        all_known = true;
        sat = false;
        any_lit = false;
      } else {
        any_lit = true;
        int v = l < 0 ? -l : l;
        if (v <= 0 || v > nvars_ || val[(size_t) v] == 0) {
          all_known = false;
        } else if (!sat) {
          if ((l > 0 && val[(size_t) v] > 0) || (l < 0 && val[(size_t) v] < 0)) sat = true;
        }
      }
    }
    return falsified_out == 0;
  }

  // Validate a cut against the strict trunk-projection, role, size, and optional falsified-by-model rules.
  bool validate_cut(const ShamanCutOut &co, FiberCut &out,
                    const std::vector<int8_t> *must_be_falsified_by = nullptr) {
    return validate_cut_impl(co, out, /*count_stats=*/true, must_be_falsified_by);
  }

  // Run Tier-0 hook (sync, called inside cb_propagate).
  bool invoke_tier0(const ShamanTrunkState &st, std::vector<int32_t> &cut_buf, FiberCut &out_cut) {
    if (!plugin_ || !plugin_->tier0_sync_propagate || should_stop()) return false;
    stats.tier0_calls.fetch_add(1, std::memory_order_relaxed);
    if (cut_buf.empty()) cut_buf.resize(std::max<uint32_t>(cfg_.max_cut_lits, 2048u), 0);
    int32_t *const lits0 = cut_buf.data();
    const uint32_t cap0 = (uint32_t) cut_buf.size();
    ShamanCutOut co{};
    co.lits = lits0;
    co.cap = cap0;
    co.len = 0;
    co.kind = SHAMAN_CUT_ALGEBRAIC;
    co.is_forgettable = 0;

    ShamanFiberStatus status = SHAMAN_FIBER_PASS;
    {
      std::unique_lock<std::mutex> t01_lk(tier01_mutex_, std::defer_lock);
      if (!tier01_thread_safe_) t01_lk.lock();
      try {
        status = plugin_->tier0_sync_propagate(ctx_, &st, &co);
      } catch (...) {
        taint.plugin_faults.fetch_add(1, std::memory_order_relaxed);
        return false;
      }
    }
    if (co.lits != lits0 || co.cap != cap0 || co.len > cap0) {
      taint.plugin_faults.fetch_add(1, std::memory_order_relaxed);
      stats.cuts_rejected_invalid.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
    if (status == SHAMAN_FIBER_UNSAT_CUT && co.len > 0) {
      if (validate_cut(co, out_cut, nullptr)) {
        stats.tier0_cuts.fetch_add(1, std::memory_order_relaxed);
        if (!out_cut.is_forgettable) record_audit_cut("tier0", out_cut);
        return true;
      }
    }
    return false;
  }

  // Run Tier-1 hook (sync, called inside cb_check_found_model).
  // Returns true if the model is accepted (SAT_WIN), false otherwise (pushes falsified cut/kick to out_cut).
  bool invoke_tier1(const ShamanTrunkState &st, const std::vector<int8_t> &mval,
                    const std::vector<int32_t> &full_trunk_kick, std::vector<int32_t> &cut_buf,
                    int worker_id, FiberCut &out_cut) {
    stats.tier1_calls.fetch_add(1, std::memory_order_relaxed);
    if (cut_buf.empty()) cut_buf.resize(std::max<uint32_t>(cfg_.max_cut_lits, 2048u), 0);
    int32_t *const lits0 = cut_buf.data();
    const uint32_t cap0 = (uint32_t) cut_buf.size();
    ShamanCutOut co{};
    co.lits = lits0;
    co.cap = cap0;
    co.len = 0;
    co.kind = SHAMAN_CUT_ALGEBRAIC;
    co.is_forgettable = 0;
    ShamanFiberSurvivor surv{};
    double fertility = 0.0;
    const fiber_detail::DedupKey def_key = fiber_detail::hash_trunk_words_128(st.val_bits, st.n_words);
    uint64_t trunk_hash = def_key.lo;

    ShamanFiberStatus status = SHAMAN_FIBER_DROP;
    {
      std::unique_lock<std::mutex> t01_lk(tier01_mutex_, std::defer_lock);
      if (!tier01_thread_safe_) t01_lk.lock();
      try {
        status = plugin_->tier1_trunk_check(ctx_, &st, &fertility, &trunk_hash, &co, &surv);
      } catch (...) {
        taint.plugin_faults.fetch_add(1, std::memory_order_relaxed);
        status = SHAMAN_FIBER_DROP;
        co.len = 0;
        surv.valid = 0;
      }
    }
    // Enforce memory-safety invariants on every plugin-writable output (P1-3).
    surv.metadata_json[sizeof(surv.metadata_json) - 1] = '\0';
    if (co.lits != lits0 || co.cap != cap0 || co.len > cap0) {
      taint.plugin_faults.fetch_add(1, std::memory_order_relaxed);
      stats.cuts_rejected_invalid.fetch_add(1, std::memory_order_relaxed);
      co.lits = lits0;
      co.cap = cap0;
      co.len = 0;
    }
    if (!std::isfinite(fertility)) {
      taint.plugin_faults.fetch_add(1, std::memory_order_relaxed);
      fertility = 0.0;
    }
    if (surv.valid && !std::isfinite(surv.score)) {
      taint.plugin_faults.fetch_add(1, std::memory_order_relaxed);
      surv.score = 0.0;
    }

    // Build 128-bit dedup key:
    //  - If plugin populated surv.trunk_hash64_hi != 0, use (trunk_hash, surv.trunk_hash64_hi).
    //  - Else if plugin left trunk_hash at engine's default def_key.lo, use full 128-bit def_key.
    //  - Else (legacy 64-bit custom quotient hash plugin): use (trunk_hash, 0).
    fiber_detail::DedupKey key{};
    key.lo = trunk_hash;
    if (surv.trunk_hash64_hi != 0) key.hi = surv.trunk_hash64_hi;
    else if (trunk_hash == def_key.lo) key.hi = def_key.hi;
    else key.hi = 0;

    auto emit_fallback_kick = [&]() {
      out_cut.lits = full_trunk_kick;
      out_cut.kind = SHAMAN_CUT_DIVERSITY_KICK;
      out_cut.is_forgettable = true;
      stats.diversity_kicks_accepted.fetch_add(1, std::memory_order_relaxed);
      taint.kicks.fetch_add(1, std::memory_order_relaxed);
    };

    if (status == SHAMAN_FIBER_SAT_WIN) {
      stats.tier1_wins.fetch_add(1, std::memory_order_relaxed);
      const char *meta_or_empty = surv.valid ? surv.metadata_json : "{\"tier\":\"tier1\"}";
      append_ledger("WIN", key, fertility, meta_or_empty, nullptr, false, /*sync_durable=*/true);
      record_win(key.lo, "tier1", surv.valid ? surv.metadata_json : "{}",
                 st.known_mask, st.val_bits, st.n_words, worker_id);
      return true;
    }

    if (status == SHAMAN_FIBER_UNSAT_CUT) {
      stats.tier1_unsat_cuts.fetch_add(1, std::memory_order_relaxed);
      if (surv.valid) {
        fiber_detail::DedupKey sk = key;
        if (surv.trunk_hash64) sk.lo = surv.trunk_hash64;
        append_ledger("SURVIVOR", sk, surv.score, surv.metadata_json, nullptr, false, false);
      }
      if (co.len > 0 && validate_cut(co, out_cut, &mval)) {
        if (!out_cut.is_forgettable) record_audit_cut("tier1", out_cut);
      } else {
        emit_fallback_kick();
      }
      return false;
    }

    if (status == SHAMAN_FIBER_PROMOTE) {
      stats.tier1_promotes.fetch_add(1, std::memory_order_relaxed);
      bool from_loaded_ledger = false;
      bool novel = try_mark_seen(key, from_loaded_ledger);
      if (!novel) {
        stats.dedup_hits.fetch_add(1, std::memory_order_relaxed);
        if (from_loaded_ledger) taint.ledger_skips.fetch_add(1, std::memory_order_relaxed);
      } else {
        // Write SURVIVOR row ONLY for novel promoted trunks (fixes P0-2/P2-2 amplification).
        if (surv.valid) {
          fiber_detail::DedupKey sk = key;
          if (surv.trunk_hash64) sk.lo = surv.trunk_hash64;
          append_ledger("SURVIVOR", sk, surv.score, surv.metadata_json, nullptr, false, false);
        }
        if (plugin_->tier2_async_scan) {
          ShamanTrunkSnapshot snap{};
          snap.trunk_hash64 = key.lo;
          snap.trunk_hash64_hi = key.hi;
          snap.fertility = fertility;
          snap.n_words = std::min<uint32_t>(st.n_words, SHAMAN_FIBER_MAX_TRUNK_WORDS);
          for (uint32_t w = 0; w < snap.n_words; w++) {
            snap.known_mask[w] = st.known_mask[w];
            snap.val_bits[w] = st.val_bits[w];
          }
          snap.should_cancel = &FiberEngine::should_cancel_trampoline;
          snap.cancel_cookie = static_cast<const void *>(this);
          if (!enqueue_tier2(snap)) {
            // Queue full -> un-mark dedup key so it isn't permanently poisoned (P3-9).
            unmark_seen(key);
          }
        } else {
          append_ledger("PROMOTED", key, fertility,
                        surv.valid ? surv.metadata_json : "{\"tier\":\"tier1_only\"}", nullptr, false, false);
        }
      }
      if (co.len > 0 && validate_cut(co, out_cut, &mval)) {
        if (!out_cut.is_forgettable) record_audit_cut("tier1_promote", out_cut);
      } else {
        emit_fallback_kick();
      }
      return false;
    }

    // SHAMAN_FIBER_DROP or PASS returned from Tier-1 -> transient diversity kick.
    stats.tier1_drops.fetch_add(1, std::memory_order_relaxed);
    if (surv.valid) {
      fiber_detail::DedupKey sk = key;
      if (surv.trunk_hash64) sk.lo = surv.trunk_hash64;
      append_ledger("SURVIVOR", sk, surv.score, surv.metadata_json, nullptr, false, false);
    }
    if (co.len > 0 && co.is_forgettable != 0 && validate_cut(co, out_cut, &mval)) {
      return false;
    }
    emit_fallback_kick();
    return false;
  }

  // Non-blocking pop of any cut produced by Tier-2 async workers for this tracker (P2-3 broadcast).
  bool pop_async_cut(size_t tracker_id, FiberCut &out) {
    std::lock_guard<std::mutex> lk(cut_mutex_);
    if (tracker_id >= tracker_async_cuts_.size() || tracker_async_cuts_[tracker_id].empty()) return false;
    out = std::move(tracker_async_cuts_[tracker_id].front());
    tracker_async_cuts_[tracker_id].pop_front();
    stats.async_cuts_emitted.fetch_add(1, std::memory_order_relaxed);
    return true;
  }

  // Check if a 64-bit trunk hash is already in the dedup set (testing helper).
  bool is_seen(uint64_t h_lo, uint64_t h_hi = 0) const {
    if (cfg_.no_dedup) return false;
    std::lock_guard<std::mutex> lk(dedup_mutex_);
    return dedup_set_.count(fiber_detail::DedupKey{h_lo, h_hi}) != 0;
  }

private:
  struct Tier2Job {
    uint64_t seq = 0;
    ShamanTrunkSnapshot snap{};
    bool operator<(const Tier2Job &o) const {
      // Strict weak order even if fertility were ever non-finite (P3-4).
      double a = std::isfinite(snap.fertility) ? snap.fertility : -std::numeric_limits<double>::infinity();
      double b = std::isfinite(o.snap.fertility) ? o.snap.fertility : -std::numeric_limits<double>::infinity();
      if (a != b) return a < b; // max-heap
      return seq > o.seq;       // FIFO tie-break
    }
  };

  std::string compute_run_fingerprint(const Cnf &cnf) const {
    fiber_detail::Sha256 sha;
    const char domain[] = "shaman-fiber-ledger-v2";
    sha.update(domain, sizeof(domain) - 1);
    sha.update_u32(SHAMAN_FIBER_ABI_VERSION);
    sha.update_str(plugin_name_safe_);
    sha.update_str(plugin_version_safe_);
    sha.update_str(cfg_.plugin_args);
    sha.update_u32((uint32_t) cnf.nvars);
    sha.update_u64((uint64_t) cnf.nclauses());
    sha.update_u64((uint64_t) cnf.lits.size());
    for (int l : cnf.lits) sha.update_u32((uint32_t) l);
    sha.update_u32((uint32_t) words_.size());
    for (size_t wi = 0; wi < words_.size(); wi++) {
      sha.update_str(word_names_[wi]);
      sha.update_u32(words_[wi].role);
      for (int b = 0; b < 32; b++) sha.update_u32((uint32_t) words_[wi].vars[b]);
    }
    sha.update_u32((uint32_t) meta_keys_str_.size());
    for (size_t i = 0; i < meta_keys_str_.size(); i++) {
      sha.update_str(meta_keys_str_[i]);
      sha.update_str(meta_vals_str_[i]);
    }
    sha.update_u32((uint32_t) trigger_masks_.size());
    for (uint64_t m : trigger_masks_) sha.update_u64(m);
    return sha.final_hex();
  }

  bool validate_cut_impl(const ShamanCutOut &co, FiberCut &out, bool count_stats,
                         const std::vector<int8_t> *must_be_falsified_by) {
    out.lits.clear();
    if (!co.lits || co.len == 0 || co.len > co.cap) {
      if (count_stats) {
        stats.cuts_rejected_invalid.fetch_add(1, std::memory_order_relaxed);
        taint.plugin_faults.fetch_add(1, std::memory_order_relaxed);
      }
      return false;
    }
    const bool algebraic = (co.kind == SHAMAN_CUT_ALGEBRAIC && co.is_forgettable == 0);
    if (algebraic && co.len > cfg_.max_cut_lits) {
      if (count_stats) {
        stats.cuts_rejected_oversize.fetch_add(1, std::memory_order_relaxed);
        taint.plugin_faults.fetch_add(1, std::memory_order_relaxed);
      }
      return false;
    }

    std::vector<int32_t> dedup;
    dedup.reserve(co.len);
    std::unordered_set<int32_t> seen_lits;
    seen_lits.reserve((size_t) co.len * 2u);
    bool unit_present = (co.unit_prop_lit == 0);
    for (uint32_t i = 0; i < co.len; i++) {
      int32_t lit = co.lits[i];
      if (lit == 0 || lit == INT_MIN) {
        if (count_stats) {
          stats.cuts_rejected_invalid.fetch_add(1, std::memory_order_relaxed);
          taint.plugin_faults.fetch_add(1, std::memory_order_relaxed);
        }
        return false;
      }
      int32_t v = lit < 0 ? -lit : lit;
      // Role-aware membership gate (P2-1): ALGEBRAIC cuts must project strictly onto role=cut vars.
      const auto &allowed = algebraic ? cut_var_set_ : trunk_var_set_;
      if (v <= 0 || v > nvars_ || allowed.count(v) == 0) {
        if (count_stats) {
          stats.cuts_rejected_invalid.fetch_add(1, std::memory_order_relaxed);
          taint.plugin_faults.fetch_add(1, std::memory_order_relaxed);
        }
        return false;
      }
      if (seen_lits.count(-lit)) {
        if (count_stats) {
          stats.cuts_rejected_invalid.fetch_add(1, std::memory_order_relaxed);
          taint.plugin_faults.fetch_add(1, std::memory_order_relaxed);
        }
        return false;
      }
      // Strict falsified-by-model gate for Tier-1 cuts (P1-1).
      if (must_be_falsified_by) {
        if ((size_t) v >= must_be_falsified_by->size()) {
          if (count_stats) {
            stats.cuts_rejected_invalid.fetch_add(1, std::memory_order_relaxed);
            taint.plugin_faults.fetch_add(1, std::memory_order_relaxed);
          }
          return false;
        }
        int8_t s = (*must_be_falsified_by)[(size_t) v];
        bool lit_is_false = (s != 0) && ((lit > 0) ? (s < 0) : (s > 0));
        if (!lit_is_false) {
          if (count_stats) {
            stats.cuts_rejected_invalid.fetch_add(1, std::memory_order_relaxed);
            taint.plugin_faults.fetch_add(1, std::memory_order_relaxed);
          }
          return false;
        }
      }
      if (lit == co.unit_prop_lit) unit_present = true;
      if (seen_lits.insert(lit).second) dedup.push_back(lit);
    }
    if (!unit_present || dedup.empty()) {
      if (count_stats) {
        stats.cuts_rejected_invalid.fetch_add(1, std::memory_order_relaxed);
        taint.plugin_faults.fetch_add(1, std::memory_order_relaxed);
      }
      return false;
    }
    if (algebraic && dedup.size() > cfg_.max_cut_lits) {
      if (count_stats) {
        stats.cuts_rejected_oversize.fetch_add(1, std::memory_order_relaxed);
        taint.plugin_faults.fetch_add(1, std::memory_order_relaxed);
      }
      return false;
    }
    out.lits = std::move(dedup);
    out.is_forgettable = !algebraic;
    out.kind = algebraic ? SHAMAN_CUT_ALGEBRAIC : SHAMAN_CUT_DIVERSITY_KICK;
    if (count_stats) {
      if (algebraic) {
        stats.algebraic_cuts_accepted.fetch_add(1, std::memory_order_relaxed);
        taint.unverified_cuts.fetch_add(1, std::memory_order_relaxed);
      } else {
        stats.diversity_kicks_accepted.fetch_add(1, std::memory_order_relaxed);
        taint.kicks.fetch_add(1, std::memory_order_relaxed);
      }
    }
    return true;
  }

  bool try_mark_seen(const fiber_detail::DedupKey &k, bool &from_loaded_ledger) {
    from_loaded_ledger = false;
    if (cfg_.no_dedup) return true;
    std::lock_guard<std::mutex> lk(dedup_mutex_);
    if (!dedup_set_.insert(k).second) {
      from_loaded_ledger = (loaded_dedup_set_.count(k) != 0);
      return false;
    }
    return true;
  }

  void unmark_seen(const fiber_detail::DedupKey &k) {
    if (cfg_.no_dedup) return;
    std::lock_guard<std::mutex> lk(dedup_mutex_);
    if (loaded_dedup_set_.count(k) == 0) dedup_set_.erase(k);
  }

  bool load_and_open_ledger(const std::string &path, std::string &err) {
    static constexpr size_t MAX_LEDGER_LINE = 65536u;
    bool has_torn_tail = false;
    bool found_matching_header = false;
    uint64_t loaded = 0;
    uint64_t fp_mismatches = 0;

    int rfd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (rfd < 0) {
      if (errno != ENOENT) {
        err = "cannot open --fiber-ledger '" + path + "' for reading: " + strerror(errno);
        return false;
      }
    } else {
      struct stat rst{};
      const bool is_reg = (::fstat(rfd, &rst) == 0 && S_ISREG(rst.st_mode));
      char chunk[16384];
      std::string line;
      bool discarding_long = false;
      for (; is_reg;) {
        ssize_t n = ::read(rfd, chunk, sizeof chunk);
        if (n < 0) {
          if (errno == EINTR) continue;
          ::close(rfd);
          err = "I/O error reading --fiber-ledger '" + path + "': " + strerror(errno);
          return false;
        }
        if (n == 0) break;
        for (ssize_t i = 0; i < n; i++) {
          char ch = chunk[i];
          if (ch == '\n') {
            if (!discarding_long && !line.empty()) {
              if (!line.empty() && line.back() == '\r') line.pop_back();
              fiber_detail::ParsedLedgerRow row;
              if (fiber_detail::parse_ledger_row_top_level(line, row)) {
                if (row.type == "HEADER" || row.status == "HEADER") {
                  if (row.fp == run_fp_) found_matching_header = true;
                  else fp_mismatches++;
                } else if (row.fp != run_fp_) {
                  fp_mismatches++;
                } else if (row.status == "EXHAUSTED_UNSAT" && row.has_complete && row.complete) {
                  fiber_detail::DedupKey dk{};
                  bool have_key = false;
                  if (row.has_hash128) {
                    dk = row.hash128;
                    have_key = true;
                  } else if (row.has_hash64) {
                    dk.lo = row.hash64;
                    dk.hi = 0;
                    have_key = true;
                  }
                  if (have_key && !cfg_.no_dedup) {
                    std::lock_guard<std::mutex> lk(dedup_mutex_);
                    if (dedup_set_.insert(dk).second) {
                      loaded_dedup_set_.insert(dk);
                      loaded++;
                    }
                  }
                }
              }
            }
            line.clear();
            discarding_long = false;
          } else if (!discarding_long) {
            if (line.size() < MAX_LEDGER_LINE) line.push_back(ch);
            else discarding_long = true;
          }
        }
      }
      if (!line.empty() || discarding_long) has_torn_tail = true;
      ::close(rfd);
    }

    stats.dedup_loaded.store(loaded, std::memory_order_relaxed);
    ledger_fp_mismatches_ = fp_mismatches;

    // Repair torn tail atomically under flock (P2-2): truncate incomplete trailing bytes back to last '\n'.
    bool fallback_nl = false;
    if (has_torn_tail) {
      int tfd = ::open(path.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW);
      if (tfd >= 0) {
        (void) ::flock(tfd, LOCK_EX);
        struct stat st{};
        if (::fstat(tfd, &st) == 0 && st.st_size > 0) {
          off_t sz = st.st_size;
          off_t scan = std::min<off_t>(sz, (off_t) (MAX_LEDGER_LINE + 16));
          off_t start = sz - scan;
          std::vector<char> tail((size_t) scan);
          if (::pread(tfd, tail.data(), (size_t) scan, start) == scan) {
            if (tail.back() != '\n') {
              off_t trunc_to = start;
              for (off_t j = scan - 1; j >= 0; j--) {
                if (tail[(size_t) j] == '\n') { trunc_to = start + j + 1; break; }
              }
              if (::ftruncate(tfd, trunc_to) == 0) {
                (void) ::fdatasync(tfd);
              } else {
                fallback_nl = true;
              }
            }
          } else {
            fallback_nl = true;
          }
        }
        (void) ::flock(tfd, LOCK_UN);
        ::close(tfd);
      } else {
        fallback_nl = true;
      }
    }

    ledger_fd_ = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC | O_NOFOLLOW, 0644);
    if (ledger_fd_ < 0) {
      err = "cannot open --fiber-ledger '" + path + "' for append: " + strerror(errno);
      return false;
    }
    if (fallback_nl) {
      if (!fiber_detail::write_all_fd(ledger_fd_, "\n", 1)) {
        taint.ledger_io_errors.fetch_add(1, std::memory_order_relaxed);
      }
    }
    if (!found_matching_header) {
      std::ostringstream hdr;
      hdr << "{\"ts_ns\":" << fiber_detail::now_ns()
          << ",\"type\":\"HEADER\",\"status\":\"HEADER\",\"ledger_v\":2"
          << ",\"fp\":\"" << run_fp_
          << "\",\"trunk_hash64\":\"0x0000000000000000\""
          << ",\"plugin\":\"" << fiber_detail::json_escape(plugin_name_safe_)
          << "\",\"version\":\"" << fiber_detail::json_escape(plugin_version_safe_)
          << "\",\"metadata\":{\"ledger_v\":2}}\n";
      std::string hline = hdr.str();
      std::lock_guard<std::mutex> lk(ledger_mutex_);
      if (!fiber_detail::write_all_fd(ledger_fd_, hline.data(), hline.size())) {
        report_ledger_io_error("write");
      }
    }
    return true;
  }

  void append_ledger(const char *status, const fiber_detail::DedupKey &key, double score,
                     const char *metadata_json, const char *witness_json,
                     bool complete, bool sync_durable) {
    if (ledger_fd_ < 0) return;
    char hbuf[32];
    snprintf(hbuf, sizeof hbuf, "0x%016llx", (unsigned long long) key.lo);
    char h128[40];
    snprintf(h128, sizeof h128, "0x%016llx%016llx",
             (unsigned long long) key.hi, (unsigned long long) key.lo);
    if (!std::isfinite(score)) score = 0.0;
    char sbuf[64];
    snprintf(sbuf, sizeof sbuf, "%.6g", score);
    std::string meta = fiber_detail::sanitize_json_object(metadata_json, SHAMAN_FIBER_SURVIVOR_META_CAP);
    std::ostringstream oss;
    oss << "{\"ts_ns\":" << fiber_detail::now_ns()
        << ",\"ledger_v\":2"
        << ",\"fp\":\"" << run_fp_
        << "\",\"status\":\"" << status
        << "\",\"complete\":" << (complete ? "true" : "false")
        << ",\"trunk_hash64\":\"" << hbuf
        << "\",\"trunk_hash128\":\"" << h128
        << "\",\"score\":" << sbuf
        << ",\"plugin\":\"" << fiber_detail::json_escape(plugin_name_safe_)
        << "\",\"metadata\":" << meta;
    if (witness_json && *witness_json) {
      oss << ",\"witness\":" << fiber_detail::sanitize_json_object(witness_json, 4096);
    }
    oss << "}\n";
    std::string line = oss.str();
    std::lock_guard<std::mutex> lk(ledger_mutex_);
    if (fiber_detail::write_all_fd(ledger_fd_, line.data(), line.size())) {
      stats.survivors_written.fetch_add(1, std::memory_order_relaxed);
      if (sync_durable) {
        if (::fdatasync(ledger_fd_) != 0 && errno != EINVAL && errno != EROFS) {
          report_ledger_io_error("fdatasync");
        }
      }
    } else {
      report_ledger_io_error("write");
    }
  }

  void report_ledger_io_error(const char *op) {
    uint64_t prev = taint.ledger_io_errors.fetch_add(1, std::memory_order_relaxed);
    if (prev == 0) {
      std::fprintf(stderr, "shaman: warning: --fiber-ledger %s failed (%s); tainting run\n",
                   op, std::strerror(errno));
    }
  }

  void record_audit_cut(const char *tier, const FiberCut &cut) {
    if (!audit_fp_) return;
    const uint64_t ch = fiber_detail::hash_cut_lits(cut.lits);
    std::lock_guard<std::mutex> lk(audit_mutex_);
    if (audit_seen_hashes_.size() < 262144u) {
      if (!audit_seen_hashes_.insert(ch).second) return; // deduplicate identical algebraic cuts
    }
    if (audit_written_ >= 1000000u) return; // hard safety cap against runaway logs
    audit_written_++;
    std::fprintf(audit_fp_, "%s alg %zu", tier, cut.lits.size());
    for (int32_t l : cut.lits) std::fprintf(audit_fp_, " %d", l);
    std::fputc('\n', audit_fp_);
    std::fflush(audit_fp_);
  }

  void record_win(uint64_t trunk_hash, const char *source, const char *witness_json,
                  const uint32_t *km, const uint32_t *vb, uint32_t nw, int worker_id) {
    {
      std::lock_guard<std::mutex> lk(win_mutex_);
      if (!win_flag_.load(std::memory_order_relaxed)) {
        win_trunk_hash64_ = trunk_hash;
        win_source_ = source ? source : "";
        win_worker_id_ = worker_id;
        std::string wclean = fiber_detail::sanitize_json_object(witness_json, 4096);
        win_witness_json_ = fiber_detail::sanitize_single_line(wclean.c_str(), wclean.size());
        win_n_words_ = std::min<uint32_t>(nw, SHAMAN_FIBER_MAX_TRUNK_WORDS);
        win_has_trunk_ = (km != nullptr && vb != nullptr && win_n_words_ > 0);
        if (win_has_trunk_) {
          for (uint32_t w = 0; w < win_n_words_; w++) {
            win_known_mask_[w] = km[w];
            win_val_bits_[w] = vb[w];
          }
        }
        win_flag_.store(true, std::memory_order_release);
      }
    }
    cancel_all();
  }

  bool enqueue_tier2(const ShamanTrunkSnapshot &snap) {
    if (should_stop()) return false;
    if (!workers_started_) start_workers();
    {
      std::lock_guard<std::mutex> lk(q_mutex_);
      if (cancel_flag_.load(std::memory_order_acquire) != 0u || stop_flag_.load(std::memory_order_acquire)) {
        return false;
      }
      if (pq_.size() >= cfg_.max_queue) {
        stats.tier2_dropped_queue_full.fetch_add(1, std::memory_order_relaxed);
        return false;
      }
      Tier2Job job;
      job.seq = next_seq_++;
      job.snap = snap;
      pq_.push(job);
      stats.tier2_enqueued.fetch_add(1, std::memory_order_relaxed);
    }
    q_cv_.notify_one();
    return true;
  }

  void broadcast_async_cut(const FiberCut &fc) {
    std::lock_guard<std::mutex> clk(cut_mutex_);
    for (auto &dq : tracker_async_cuts_) {
      if (dq.size() < 4096u) dq.push_back(fc);
    }
  }

  void worker_loop() {
    std::vector<int32_t> cut_buf(std::max<uint32_t>(cfg_.max_cut_lits, 2048u), 0);
    std::vector<char> witness_buf(4096, 0);
    int32_t *const lits0 = cut_buf.data();
    const uint32_t cap0 = (uint32_t) cut_buf.size();

    for (;;) {
      Tier2Job job{};
      {
        std::unique_lock<std::mutex> lk(q_mutex_);
        q_cv_.wait(lk, [this]() {
          return stop_flag_.load(std::memory_order_acquire) ||
                 cancel_flag_.load(std::memory_order_acquire) != 0u ||
                 !pq_.empty();
        });
        if (stop_flag_.load(std::memory_order_acquire) ||
            cancel_flag_.load(std::memory_order_acquire) != 0u) {
          uint64_t disc = (uint64_t) pq_.size();
          while (!pq_.empty()) pq_.pop();
          if (disc > 0) taint.cancelled_jobs.fetch_add(disc, std::memory_order_relaxed);
          if (active_workers_ == 0) q_drained_cv_.notify_all();
          break;
        }
        if (pq_.empty()) continue;
        job = pq_.top();
        pq_.pop();
        active_workers_++;
      }

      if (should_stop()) {
        taint.cancelled_jobs.fetch_add(1, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(q_mutex_);
        active_workers_--;
        if (pq_.empty() && active_workers_ == 0) q_drained_cv_.notify_all();
        continue;
      }

      ShamanCutOut co{};
      co.lits = lits0;
      co.cap = cap0;
      co.len = 0;
      co.kind = SHAMAN_CUT_ALGEBRAIC;
      co.is_forgettable = 0;
      ShamanFiberSurvivor surv{};
      witness_buf[0] = '\0';
      witness_buf.back() = '\0';

      ShamanFiberStatus st = SHAMAN_FIBER_DROP;
      try {
        st = plugin_->tier2_async_scan(
            ctx_, &job.snap, &co, &surv, witness_buf.data(), witness_buf.size());
      } catch (...) {
        taint.plugin_faults.fetch_add(1, std::memory_order_relaxed);
        st = SHAMAN_FIBER_DROP;
        co.len = 0;
        surv.valid = 0;
        surv.exhaustive = 0;
        witness_buf[0] = '\0';
      }

      // Enforce plugin-boundary memory safety (P1-3).
      surv.metadata_json[sizeof(surv.metadata_json) - 1] = '\0';
      witness_buf.back() = '\0';
      if (co.lits != lits0 || co.cap != cap0 || co.len > cap0) {
        taint.plugin_faults.fetch_add(1, std::memory_order_relaxed);
        stats.cuts_rejected_invalid.fetch_add(1, std::memory_order_relaxed);
        co.lits = lits0;
        co.cap = cap0;
        co.len = 0;
      }

      const fiber_detail::DedupKey key{job.snap.trunk_hash64, job.snap.trunk_hash64_hi};

      if (st == SHAMAN_FIBER_SAT_WIN) {
        stats.tier2_wins.fetch_add(1, std::memory_order_relaxed);
        const char *wj = (witness_buf[0] != '\0') ? witness_buf.data()
                       : (surv.valid ? surv.metadata_json : "{}");
        const uint32_t *wkm = surv.has_witness_trunk ? surv.witness_known_mask : job.snap.known_mask;
        const uint32_t *wvb = surv.has_witness_trunk ? surv.witness_val_bits : job.snap.val_bits;
        append_ledger("WIN", key,
                      surv.valid ? surv.score : job.snap.fertility,
                      surv.valid ? surv.metadata_json : "{\"tier\":\"tier2\"}", wj,
                      false, /*sync_durable=*/true);
        record_win(job.snap.trunk_hash64, "tier2", wj, wkm, wvb, job.snap.n_words, -1);
      } else {
        if (co.len > 0) {
          FiberCut fc;
          if (validate_cut(co, fc, nullptr)) {
            stats.tier2_cuts.fetch_add(1, std::memory_order_relaxed);
            if (!fc.is_forgettable) record_audit_cut("tier2", fc);
            broadcast_async_cut(fc);
          }
        }
        const bool was_cancelled = should_stop();
        const bool is_exhaustive = (surv.exhaustive != 0) && !was_cancelled;
        if (!is_exhaustive) {
          taint.incomplete_scans.fetch_add(1, std::memory_order_relaxed);
          append_ledger("INCOMPLETE", key,
                        surv.valid ? surv.score : job.snap.fertility,
                        surv.valid ? surv.metadata_json : "{\"tier\":\"tier2\"}", nullptr,
                        /*complete=*/false, /*sync_durable=*/false);
        } else {
          append_ledger("EXHAUSTED_UNSAT", key,
                        surv.valid ? surv.score : job.snap.fertility,
                        surv.valid ? surv.metadata_json : "{\"tier\":\"tier2\"}", nullptr,
                        /*complete=*/true, /*sync_durable=*/true);
        }
      }

      stats.tier2_completed.fetch_add(1, std::memory_order_relaxed);
      {
        std::lock_guard<std::mutex> lk(q_mutex_);
        active_workers_--;
        if (pq_.empty() && active_workers_ == 0) q_drained_cv_.notify_all();
      }
    }
  }

  FiberConfig cfg_;
  int nvars_ = 0;
  bool initialized_ = false;
  void *dl_handle_ = nullptr;
  const ShamanFiberPluginV1 *plugin_ = nullptr;
  void *ctx_ = nullptr;
  uint32_t plugin_flags_ = 0;
  bool tier01_thread_safe_ = false;
  std::string plugin_name_safe_ = "unknown";
  std::string plugin_version_safe_ = "0";
  std::string run_fp_;
  uint64_t ledger_fp_mismatches_ = 0;

  std::vector<std::string> word_names_;
  std::vector<ShamanTrunkWord> words_;
  std::vector<uint32_t> word_expected_;
  std::vector<std::string> meta_keys_str_;
  std::vector<std::string> meta_vals_str_;
  std::vector<const char *> meta_keys_ptr_;
  std::vector<const char *> meta_vals_ptr_;
  std::vector<uint64_t> trigger_masks_;
  std::vector<uint32_t> trigger_word_counts_;
  std::vector<std::vector<uint32_t>> word_triggers_;
  std::vector<std::vector<std::pair<uint16_t, uint8_t>>> var_to_slots_;
  std::unordered_set<int32_t> trunk_var_set_;
  std::unordered_set<int32_t> cut_var_set_;
  std::unordered_set<int32_t> free_var_set_;
  std::vector<int32_t> trunk_vars_sorted_;
  std::vector<int32_t> cut_vars_sorted_;

  std::mutex tier01_mutex_;

  mutable std::mutex dedup_mutex_;
  std::unordered_set<fiber_detail::DedupKey, fiber_detail::DedupKeyHash> dedup_set_;
  std::unordered_set<fiber_detail::DedupKey, fiber_detail::DedupKeyHash> loaded_dedup_set_;

  std::mutex ledger_mutex_;
  int ledger_fd_ = -1;

  std::mutex audit_mutex_;
  FILE *audit_fp_ = nullptr;
  std::unordered_set<uint64_t> audit_seen_hashes_;
  uint64_t audit_written_ = 0;

  mutable std::mutex win_mutex_;
  std::atomic<bool> win_flag_{false};
  uint64_t win_trunk_hash64_ = 0;
  std::string win_source_;
  std::string win_witness_json_;
  int win_worker_id_ = -1;
  bool win_has_trunk_ = false;
  uint32_t win_n_words_ = 0;
  std::array<uint32_t, SHAMAN_FIBER_MAX_TRUNK_WORDS> win_known_mask_{};
  std::array<uint32_t, SHAMAN_FIBER_MAX_TRUNK_WORDS> win_val_bits_{};

  std::mutex cut_mutex_;
  std::vector<std::deque<FiberCut>> tracker_async_cuts_;

  std::mutex q_mutex_;
  std::condition_variable q_cv_;
  std::condition_variable q_drained_cv_;
  std::priority_queue<Tier2Job> pq_;
  uint64_t next_seq_ = 0;
  size_t active_workers_ = 0;
  std::atomic<bool> stop_flag_{false};
  std::atomic<uint32_t> cancel_flag_{0};
  std::atomic<const std::atomic<int> *> ext_sig_stop_{nullptr};
  std::atomic<double> deadline_wall_{0.0};
  bool workers_started_ = false;
  std::vector<std::thread> workers_;
};

// Per-solver incremental trunk state tracker (shared by standalone FiberPropagator and ShaProp).
class FiberTracker {
public:
  explicit FiberTracker(FiberEngine *eng, int worker_id = 0) : eng_(eng), worker_id_(worker_id) {
    if (!eng_ || !eng_->is_initialized()) return;
    const uint32_t nw = eng_->n_words();
    const uint32_t nt = eng_->n_triggers();
    known_mask_.assign(nw, 0u);
    val_bits_.assign(nw, 0u);
    word_pop_.assign(nw, 0u);
    trigger_done_.assign(nt, 0u);
    cut_buf_.assign(std::max<uint32_t>(eng_->max_cut_lits(), 2048u), 0);
    tracker_id_ = eng_->register_tracker();
  }

  void notify_assignment(const std::vector<int> &lits) {
    if (!eng_ || !eng_->is_initialized()) return;
    const auto &vslots = eng_->var_to_slots();
    const auto &wexp = eng_->word_expected();
    const auto &wtrig = eng_->word_triggers();
    const auto &tcnt = eng_->trigger_word_counts();
    for (int lit : lits) {
      if (lit == 0 || lit == INT_MIN) continue;
      int v = lit < 0 ? -lit : lit;
      if ((size_t) v >= vslots.size()) continue;
      const auto &slots = vslots[(size_t) v];
      if (slots.empty()) continue;
      bool bit_val = (lit > 0);
      for (const auto &sl : slots) {
        uint16_t wi = sl.first;
        uint8_t b = sl.second;
        uint32_t bm = 1u << b;
        if (known_mask_[wi] & bm) continue; // already tracked
        known_mask_[wi] |= bm;
        if (bit_val) val_bits_[wi] |= bm;
        else val_bits_[wi] &= ~bm;
        trail_.push_back({wi, b});
        if (++word_pop_[wi] == wexp[wi]) {
          for (uint32_t tid : wtrig[wi]) {
            if (++trigger_done_[tid] == tcnt[tid]) trigger_fire_mask_ |= (1ULL << tid);
          }
        }
      }
    }
  }

  void notify_new_decision_level() {
    if (!eng_ || !eng_->is_initialized()) return;
    lim_.push_back(trail_.size());
  }

  void notify_backtrack(size_t new_level) {
    if (!eng_ || !eng_->is_initialized()) return;
    if (new_level >= lim_.size()) return;
    const size_t target = lim_[new_level];
    lim_.resize(new_level);
    const auto &wexp = eng_->word_expected();
    const auto &wtrig = eng_->word_triggers();
    const auto &tcnt = eng_->trigger_word_counts();
    while (trail_.size() > target) {
      auto e = trail_.back();
      trail_.pop_back();
      uint16_t wi = e.first;
      uint8_t b = e.second;
      uint32_t bm = 1u << b;
      bool was_full = (word_pop_[wi] == wexp[wi]);
      known_mask_[wi] &= ~bm;
      val_bits_[wi] &= ~bm;
      word_pop_[wi]--;
      if (was_full) {
        for (uint32_t tid : wtrig[wi]) {
          if (trigger_done_[tid] == tcnt[tid]) trigger_fire_mask_ &= ~(1ULL << tid);
          trigger_done_[tid]--;
        }
      }
    }
  }

  // Called inside cb_propagate(): runs Tier-0 on any newly completed trigger groups.
  void run_tier0() {
    if (!eng_ || !eng_->is_initialized() || trigger_fire_mask_ == 0ULL || eng_->should_stop()) return;
    uint64_t mask = trigger_fire_mask_;
    trigger_fire_mask_ = 0ULL;
    while (mask) {
      uint32_t tid = (uint32_t) __builtin_ctzll(mask);
      mask &= (mask - 1ULL);
      ShamanTrunkState st{};
      st.n_words = eng_->n_words();
      st.known_mask = known_mask_.data();
      st.val_bits = val_bits_.data();
      st.trigger_id = tid;
      FiberCut fc;
      if (eng_->invoke_tier0(st, cut_buf_, fc)) {
        if (!fc.is_forgettable) {
          uint64_t ch = fiber_detail::hash_cut_lits(fc.lits);
          if (emitted_alg_hashes_.size() < 262144u && !emitted_alg_hashes_.insert(ch).second) {
            continue; // skip duplicate permanent cut already emitted to this solver
          }
        }
        sync_cuts_.push_back(std::move(fc));
      }
    }
  }

  // Called inside cb_check_found_model(): builds complete trunk state from model & runs Tier-1.
  bool check_model(const std::vector<int> &model) {
    if (!eng_ || !eng_->is_initialized()) return true;
    // Immediately honor --time, --cpu-time, WIN, or SIGINT/SIGTERM (P1-1 / P1-2).
    // main.cpp verifies fiber_eng.has_win() before accepting SAT (downgrades to UNKNOWN otherwise).
    if (eng_->should_stop()) return true;
    // CaDiCaL passes an empty model only on a re-ask after a non-falsified external clause (P1-1).
    // Never invoke the plugin with an all-unknown phantom trunk.
    if (model.empty()) {
      eng_->taint.plugin_faults.fetch_add(1, std::memory_order_relaxed);
      return true;
    }

    const uint32_t nw = eng_->n_words();
    const auto &words = eng_->words();
    std::vector<int8_t> mval((size_t) eng_->nvars() + 1, 0);
    for (int lit : model) {
      if (lit == 0 || lit == INT_MIN) continue;
      int v = lit < 0 ? -lit : lit;
      if (v > 0 && v <= eng_->nvars()) mval[(size_t) v] = (lit > 0) ? 1 : -1;
    }
    std::vector<uint32_t> km(nw, 0u), vb(nw, 0u);
    std::vector<int32_t> full_kick;
    full_kick.reserve(eng_->trunk_vars().size());
    std::unordered_set<int32_t> kicked_vars;
    kicked_vars.reserve(eng_->trunk_vars().size() * 2u);
    for (uint32_t w = 0; w < nw; w++) {
      for (int b = 0; b < 32; b++) {
        int32_t v = words[w].vars[b];
        if (v <= 0 || v > eng_->nvars()) continue;
        int8_t s = mval[(size_t) v];
        if (s != 0) {
          km[w] |= (1u << b);
          if (s > 0) vb[w] |= (1u << b);
          if (kicked_vars.insert(v).second) full_kick.push_back(s > 0 ? -v : v);
        }
      }
    }
    if (full_kick.empty()) {
      eng_->taint.plugin_faults.fetch_add(1, std::memory_order_relaxed);
      return true;
    }

    ShamanTrunkState st{};
    st.n_words = nw;
    st.known_mask = km.data();
    st.val_bits = vb.data();
    st.trigger_id = UINT32_MAX;
    FiberCut fc;
    if (eng_->invoke_tier1(st, mval, full_kick, cut_buf_, worker_id_, fc)) return true;

    // Anti-livelock guard: cap consecutive identical Tier-1 clauses (P1-1).
    if (!fc.lits.empty()) {
      const uint64_t ch = fiber_detail::hash_cut_lits(fc.lits);
      if (ch == last_t1_cut_hash_) {
        if (++same_t1_cut_streak_ > 4u) {
          eng_->taint.plugin_faults.fetch_add(1, std::memory_order_relaxed);
          return true;
        }
      } else {
        last_t1_cut_hash_ = ch;
        same_t1_cut_streak_ = 1u;
      }
      // Push to FRONT so CaDiCaL receives this guaranteed-falsified clause first.
      sync_cuts_.push_front(std::move(fc));
    }
    return false;
  }

  bool has_external_clause(bool &is_forgettable) {
    if (!eng_ || !eng_->is_initialized()) return false;
    if (!sync_cuts_.empty()) {
      cur_cut_ = std::move(sync_cuts_.front());
      sync_cuts_.pop_front();
      cur_pos_ = 0;
      is_forgettable = cur_cut_.is_forgettable;
      return true;
    }
    if (eng_->should_stop()) return false;
    while (eng_->pop_async_cut(tracker_id_, cur_cut_)) {
      if (!cur_cut_.is_forgettable) {
        uint64_t ch = fiber_detail::hash_cut_lits(cur_cut_.lits);
        if (emitted_alg_hashes_.size() < 262144u && !emitted_alg_hashes_.insert(ch).second) {
          continue; // skip duplicate permanent async cut
        }
      }
      cur_pos_ = 0;
      is_forgettable = cur_cut_.is_forgettable;
      return true;
    }
    return false;
  }

  int next_external_clause_lit() {
    if (cur_pos_ < cur_cut_.lits.size()) return cur_cut_.lits[cur_pos_++];
    cur_cut_.lits.clear();
    cur_pos_ = 0;
    return 0;
  }

private:
  FiberEngine *eng_ = nullptr;
  int worker_id_ = 0;
  size_t tracker_id_ = 0;
  std::vector<uint32_t> known_mask_;
  std::vector<uint32_t> val_bits_;
  std::vector<uint32_t> word_pop_;
  std::vector<uint32_t> trigger_done_;
  uint64_t trigger_fire_mask_ = 0ULL;
  std::vector<std::pair<uint16_t, uint8_t>> trail_;
  std::vector<size_t> lim_;
  std::vector<int32_t> cut_buf_;
  std::unordered_set<uint64_t> emitted_alg_hashes_;
  uint64_t last_t1_cut_hash_ = 0;
  uint32_t same_t1_cut_streak_ = 0;
  std::deque<FiberCut> sync_cuts_;
  FiberCut cur_cut_;
  size_t cur_pos_ = 0;
};

// Standalone IPASIR-UP propagator for any DIMACS CNF with c fiber_trunk tags.
class FiberPropagator : public CaDiCaL::ExternalPropagator {
public:
  explicit FiberPropagator(FiberEngine *eng, int worker_id = 0)
      : eng_(eng), tracker_(eng, worker_id) {
    is_lazy = false;
    are_reasons_forgettable = true;
  }

  // Must be called AFTER solver->connect_external_propagator(this).
  void register_observed(CaDiCaL::Solver *solver) const {
    if (eng_) eng_->register_observed_vars(solver);
  }

  void notify_assignment(const std::vector<int> &lits) override { tracker_.notify_assignment(lits); }
  void notify_new_decision_level() override { tracker_.notify_new_decision_level(); }
  void notify_backtrack(size_t new_level) override { tracker_.notify_backtrack(new_level); }
  int cb_propagate() override { tracker_.run_tier0(); return 0; }
  bool cb_check_found_model(const std::vector<int> &model) override { return tracker_.check_model(model); }
  bool cb_has_external_clause(bool &is_forgettable) override {
    return tracker_.has_external_clause(is_forgettable);
  }
  int cb_add_external_clause_lit() override { return tracker_.next_external_clause_lit(); }

private:
  FiberEngine *eng_ = nullptr;
  FiberTracker tracker_;
};

} // namespace shaman
