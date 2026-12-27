// tests/test_r3max_xor.cpp -- Comprehensive soundness & fuzz verifier for:
//   (U2) R3MaxXorProp : exhaustive small systems + 100,000 random partial
//                       assignments on a 140-row R3_MAX_0G-scale GF(2) system
//                       (0 false UNSAT, 0 unsound unit/conflict reasons, verified
//                       against an independent GF(2) entailment oracle!) +
//                       c q_xor parser tests + optional audit CNF/clauses dump.
//   (U3) R40ConeProp  : 30,000 valid random r=14+sh..17+sh states (sh=0,1,2)
//                       under partial masks + active-tap xE[15+sh][6]=1 (Trap 1) regression
//                       + xE[12+sh][3] borrow regression + Gate 3 regression +
//                       DUAL_R_{17+sh} negative mutant & reason verification.
//   (U4) TopoPrior    : topo_prior_*.txt + C prior header loading,
//                       polarity/priority ordering, max_confl handoff, cube reset.
//
// Compile & run:
//   g++ -O3 -std=c++17 -Wall -Wextra -Werror -Isrc tests/test_r3max_xor.cpp src/r3max_prop.cpp src/pairtab.cpp -o build/test_r3max_xor && ./build/test_r3max_xor
// Optional audit dump for build/audit verification:
//   ./build/test_r3max_xor --dump-audit /tmp/r3max_xor_test.cnf /tmp/r3max_xor_reasons.txt
#include "r3max_prop.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <string>
#include <unistd.h>
#include <vector>

using namespace shaman;

static int g_fails = 0;
#define CHECK(cond, ...)                                                       \
  do {                                                                         \
    if (!(cond)) {                                                             \
      if (++g_fails <= 25) {                                                   \
        fprintf(stderr, "FAIL: ");                                             \
        fprintf(stderr, __VA_ARGS__);                                          \
        fprintf(stderr, "\n");                                                 \
      }                                                                        \
    }                                                                          \
  } while (0)

struct SplitMix64 {
  uint64_t s;
  explicit SplitMix64(uint64_t seed) : s(seed) {}
  uint64_t next64() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  uint32_t next32() { return (uint32_t) (next64() & 0xFFFFFFFFu); }
  uint32_t range(uint32_t n) { return n ? (next32() % n) : 0u; }
};

static inline uint32_t rotr32(uint32_t x, unsigned r) {
  return (x >> r) | (x << (32u - r));
}
static inline uint32_t S0(uint32_t x) { return rotr32(x, 2) ^ rotr32(x, 13) ^ rotr32(x, 22); }
static inline uint32_t S1(uint32_t x) { return rotr32(x, 6) ^ rotr32(x, 11) ^ rotr32(x, 25); }
static inline uint32_t s0(uint32_t x) { return rotr32(x, 7) ^ rotr32(x, 18) ^ (x >> 3); }
static inline uint32_t ch32(uint32_t x, uint32_t y, uint32_t z) { return (x & y) ^ ((~x) & z); }
static inline uint32_t maj32(uint32_t x, uint32_t y, uint32_t z) { return (x & y) ^ (x & z) ^ (y & z); }

// Independent fresh GF(2) entailment oracle:
// Proves `rows |= clause` iff `rows AND (AND_{l in clause} -l)` is UNSAT over GF(2).
static bool gf2_entails_clause(const std::vector<std::pair<uint8_t, std::vector<int>>> &rows,
                               int nvars, const std::vector<int> &clause) {
  std::vector<int8_t> fix((size_t) nvars + 1u, 0);
  for (int l : clause) {
    const int v = l < 0 ? -l : l;
    const int8_t neg_s = l > 0 ? -1 : 1; // falsifying value of l
    if (v <= 0 || v > nvars) return false;
    if (fix[(size_t) v] != 0 && fix[(size_t) v] != neg_s) return true; // tautological clause
    fix[(size_t) v] = neg_s;
  }
  const size_t nw = ((size_t) nvars + 64u) / 64u;
  const size_t m = rows.size();
  std::vector<uint64_t> mat(m * nw, 0ULL);
  std::vector<uint8_t> rhs(m, 0);
  size_t ar = 0;
  for (size_t i = 0; i < m; ++i) {
    uint8_t r = rows[i].first & 1u;
    uint64_t *mr = &mat[ar * nw];
    bool any = false;
    for (int v : rows[i].second) {
      if (fix[(size_t) v] != 0) {
        if (fix[(size_t) v] > 0) r ^= 1u;
      } else {
        mr[(size_t) v >> 6] |= 1ULL << (v & 63);
        any = true;
      }
    }
    if (!any) {
      if (r) return true; // UNSAT => clause is entailed!
      continue;
    }
    rhs[ar++] = r;
  }
  // Standard forward Gaussian elimination
  size_t rank = 0;
  for (int col = 1; col <= nvars && rank < ar; ++col) {
    const size_t cw = (size_t) col >> 6;
    const uint64_t cm = 1ULL << (col & 63);
    size_t piv = ar;
    for (size_t i = rank; i < ar; ++i) {
      if (mat[i * nw + cw] & cm) { piv = i; break; }
    }
    if (piv == ar) continue;
    if (piv != rank) {
      for (size_t w = 0; w < nw; ++w) std::swap(mat[piv * nw + w], mat[rank * nw + w]);
      std::swap(rhs[piv], rhs[rank]);
    }
    const uint64_t *pr = &mat[rank * nw];
    const uint8_t prhs = rhs[rank];
    for (size_t i = rank + 1; i < ar; ++i) {
      uint64_t *mi = &mat[i * nw];
      if (!(mi[cw] & cm)) continue;
      for (size_t w = 0; w < nw; ++w) mi[w] ^= pr[w];
      rhs[i] ^= prhs;
    }
    ++rank;
  }
  for (size_t i = rank; i < ar; ++i) {
    if (rhs[i]) return true; // 0 == 1 => UNSAT => clause is entailed!
  }
  return false; // satisfiable counterexample exists => NOT entailed!
}

// Check that a clause is falsified on the given partial assignment.
static bool clause_is_falsified(const std::vector<int> &clause, const std::vector<int8_t> &val) {
  for (int l : clause) {
    const int v = l < 0 ? -l : l;
    const int8_t need = l > 0 ? -1 : 1;
    if (v <= 0 || (size_t) v >= val.size() || val[(size_t) v] != need) return false;
  }
  return true;
}

// Check that a unit reason clause contains `lit`, is currently unit on `lit`,
// and every other literal precedes `lit` chronologically on the trail.
static bool unit_reason_is_exact(const std::vector<int> &clause, int lit,
                                 const std::vector<int8_t> &val,
                                 const std::vector<uint32_t> &stamp, uint32_t bound) {
  bool seen_lit = false;
  for (int l : clause) {
    if (l == lit) {
      if (seen_lit) return false;
      seen_lit = true;
      continue;
    }
    const int v = l < 0 ? -l : l;
    const int8_t need = l > 0 ? -1 : 1;
    if (v <= 0 || (size_t) v >= val.size()) return false;
    if (val[(size_t) v] != need) return false;
    if (stamp[(size_t) v] >= bound) return false;
  }
  return seen_lit;
}

static void test_xor_parser_and_root_unsat() {
  R3MaxXorProp xp;
  std::string err;
  CHECK(xp.parse_q_xor_line("c q_xor 1 2 -3 2 5 0", 16, err), "parse valid: %s", err.c_str());
  // 2 cancels 2, -3 flips rhs 1->0, leaving {3, 5} rhs=0
  CHECK(xp.num_rows() == 1, "expected 1 normalized row, got %zu", xp.num_rows());
  CHECK(xp.rows()[0].rhs == 0, "expected rhs=0 after -3 flip");
  CHECK(xp.rows()[0].vars == (std::vector<int>{3, 5}), "expected {3,5}");

  // 7 ^ -7 == 1 != 0 -> root UNSAT!
  R3MaxXorProp xp_neq;
  CHECK(xp_neq.parse_q_xor_line("c q_xor 0 7 -7", 16, err), "parse 7^-7==0: %s", err.c_str());
  xp_neq.finalize(16);
  CHECK(xp_neq.has_root_unsat(), "7^-7==0 must trigger root_unsat");
  R3MaxXorProp xp_taut;
  CHECK(xp_taut.parse_q_xor_line("c q_xor 0 7 7", 16, err), "parse tautology");
  xp_taut.finalize(16);
  CHECK(xp_taut.num_rows() == 0 && !xp_taut.has_root_unsat(), "7^7==0 is tautology");

  R3MaxXorProp xp_unsat;
  CHECK(xp_unsat.parse_q_xor_line("c q_xor 1 7 7", 16, err), "parse empty unsat");
  xp_unsat.finalize(16);
  CHECK(xp_unsat.has_root_unsat(), "7^7==1 must trigger root_unsat");
  std::vector<R3PropEvent> evs;
  CHECK(xp_unsat.propagate(evs) && evs.size() == 1 && evs[0].is_conflict && evs[0].clause.empty(),
        "root_unsat must emit empty conflict clause");

  // Malformed rejection tests
  R3MaxXorProp xp_bad;
  CHECK(!xp_bad.parse_q_xor_line("c q_xor 2 1 2", 16, err), "reject rhs=2");
  CHECK(!xp_bad.parse_q_xor_line("c q_xor 0 99", 16, err), "reject out-of-range var");
  CHECK(!xp_bad.parse_q_xor_line("c q_xor", 16, err), "reject missing rhs");
  CHECK(!xp_bad.parse_q_xor_line("c q_xor 1 abc", 16, err), "reject non-int lit");

  // Check multi-word comb (>128 rows) exact reconstruction
  R3MaxXorProp xp_big;
  for (int i = 1; i <= 150; ++i) {
    CHECK(xp_big.add_xor(i & 1, {i, i + 1}, err), "add chain row %d: %s", i, err.c_str());
  }
  xp_big.finalize(160);
  xp_big.notify_new_decision_level();
  xp_big.notify_assignment(1); // pins entire 151-var chain!
  int prop_cnt = 0;
  for (int step = 0; step < 200; ++step) {
    evs.clear();
    if (!xp_big.propagate(evs)) break;
    for (const auto &e : evs) {
      CHECK(!e.is_conflict, "chain should not conflict");
      xp_big.commit_unit(e.lit, e.tag);
      xp_big.notify_assignment(e.lit);
      prop_cnt++;
    }
  }
  CHECK(prop_cnt == 150, "150-row chain should propagate all 150 vars, got %d", prop_cnt);
  // Check var 151 has exact value and valid reason
  std::vector<int> reason;
  CHECK(xp_big.explain(xp_big.var_val(151) > 0 ? 151 : -151, reason, false), "explain var 151");
  CHECK(reason.size() == 2, "chain reason for 151 should have length 2, got %zu", reason.size());
  printf("[PASS] U2 parser + root_unsat + 150-row multi-word comb chain test\n");
}

static void test_xor_bruteforce_exhaustive() {
  SplitMix64 rng(4269);
  int checked_assigns = 0, checked_reasons = 0, checked_confl = 0, ge_only_hits = 0;

  for (int sys = 0; sys < 25; ++sys) {
    const int n = 6 + (int) rng.range(5); // 6..10 vars (up to 1024 truth rows)
    const int m = 3 + (int) rng.range(6); // 3..8 equations
    std::vector<std::pair<uint8_t, std::vector<int>>> raw_rows;
    R3MaxXorProp xp;
    std::string err;
    for (int i = 0; i < m; ++i) {
      std::vector<int> vars;
      for (int v = 1; v <= n; ++v) {
        if (rng.range(100) < 40) vars.push_back(v);
      }
      if (vars.empty()) vars.push_back(1 + (int) rng.range((uint32_t) n));
      const uint8_t rhs = (uint8_t) (rng.next32() & 1u);
      raw_rows.push_back({rhs, vars});
      CHECK(xp.add_xor(rhs, vars, err), "bf add_xor: %s", err.c_str());
    }
    xp.finalize(n);

    // Brute-force enumerate all satisfying assignments of raw_rows
    std::vector<uint32_t> sols;
    for (uint32_t a = 0; a < (1u << n); ++a) {
      bool ok = true;
      for (const auto &rw : raw_rows) {
        uint8_t p = 0;
        for (int v : rw.second) p ^= (uint8_t) ((a >> (v - 1)) & 1u);
        if (p != rw.first) { ok = false; break; }
      }
      if (ok) sols.push_back(a);
    }

    // Test 200 random partial assignments per system (including backtrack sequences)
    for (int trial = 0; trial < 200; ++trial) {
      xp.reset_assignments();
      std::vector<int8_t> val((size_t) n + 1u, 0);
      std::vector<uint32_t> stamp((size_t) n + 1u, 0);
      uint32_t cur_st = 0;
      const uint64_t ge_before = xp.stats().ge_props + xp.stats().ge_confl;

      std::vector<int> order(n);
      for (int i = 0; i < n; ++i) order[i] = i + 1;
      for (int i = n - 1; i > 0; --i) std::swap(order[i], order[rng.range((uint32_t) (i + 1))]);

      const int depth = 1 + (int) rng.range((uint32_t) n);
      bool hit_confl = false;
      for (int d = 0; d < depth && !hit_confl; ++d) {
        const int v = order[d];
        if (val[(size_t) v] != 0) continue;
        const int sgn = (rng.next32() & 1u) ? 1 : -1;
        xp.notify_new_decision_level();
        xp.notify_assignment(sgn * v);
        val[(size_t) v] = (int8_t) sgn;
        stamp[(size_t) v] = ++cur_st;
        checked_assigns++;

        for (int iter = 0; iter < 32 && !hit_confl; ++iter) {
          std::vector<R3PropEvent> evs;
          if (!xp.propagate(evs)) break;
          for (const auto &e : evs) {
            if (e.is_conflict) {
              // Verify conflict clause holds on EVERY solution in sols and is falsified now!
              CHECK(clause_is_falsified(e.clause, val), "bf confl clause not falsified (sys=%d)", sys);
              for (uint32_t a : sols) {
                bool sat = false;
                for (int l : e.clause) {
                  const int lv = l < 0 ? -l : l;
                  const bool bit = ((a >> (lv - 1)) & 1u) != 0;
                  if (bit == (l > 0)) { sat = true; break; }
                }
                CHECK(sat, "bf UNSOUND CONFLICT CLAUSE on sys=%d trial=%d", sys, trial);
              }
              checked_confl++;
              hit_confl = true;
              break;
            }
            const int uv = e.lit < 0 ? -e.lit : e.lit;
            const int8_t us = e.lit > 0 ? 1 : -1;
            if (val[(size_t) uv] == us) continue;
            std::vector<int> reason;
            if (val[(size_t) uv] == -us) {
              xp.commit_clash(e.lit, e.tag);
              CHECK(xp.explain(e.lit, reason, false), "bf clash explain failed");
              CHECK(clause_is_falsified(reason, val), "bf clash reason not falsified");
              for (uint32_t a : sols) {
                bool sat = false;
                for (int l : reason) {
                  const int lv = l < 0 ? -l : l;
                  if ((((a >> (lv - 1)) & 1u) != 0) == (l > 0)) { sat = true; break; }
                }
                CHECK(sat, "bf UNSOUND CLASH REASON on sys=%d trial=%d", sys, trial);
              }
              checked_confl++;
              hit_confl = true;
              break;
            }
            xp.commit_unit(e.lit, e.tag);
            xp.notify_assignment(e.lit);
            val[(size_t) uv] = us;
            stamp[(size_t) uv] = ++cur_st;
            CHECK(xp.explain(e.lit, reason, false), "bf unit explain failed");
            CHECK(unit_reason_is_exact(reason, e.lit, val, stamp, stamp[(size_t) uv]),
                  "bf unit reason not chronologically unit");
            for (uint32_t a : sols) {
              bool sat = false;
              for (int l : reason) {
                const int lv = l < 0 ? -l : l;
                if ((((a >> (lv - 1)) & 1u) != 0) == (l > 0)) { sat = true; break; }
              }
              CHECK(sat, "bf UNSOUND UNIT REASON on sys=%d trial=%d", sys, trial);
            }
            checked_reasons++;
          }
        }
      }
      if (xp.stats().ge_props + xp.stats().ge_confl > ge_before) ge_only_hits++;
      // Verify: if consistent with some solution in sols, NO conflict occurred!
      if (hit_confl) {
        for (uint32_t a : sols) {
          bool agrees = true;
          for (int v = 1; v <= n; ++v) {
            if (val[(size_t) v] != 0) {
              const bool bit = ((a >> (v - 1)) & 1u) != 0;
              if (bit != (val[(size_t) v] > 0)) { agrees = false; break; }
            }
          }
          CHECK(!agrees, "bf FALSE UNSAT on valid partial assignment (sys=%d trial=%d)", sys, trial);
        }
      }
    }
  }
  printf("[PASS] U2 brute-force exhaustive: %d assigns, %d unit reasons, %d conflicts, %d GE-only hits, fails=%d\n",
         checked_assigns, checked_reasons, checked_confl, ge_only_hits, g_fails);
}

// Build a realistic 140-row, 256-var R3_MAX_0G-style affine GF(2) schedule system
// (8 words x 32 bits = W[4..11] using real s0/s1 taps + cross-word zero-carry rows).
static void build_r3max_140_system(SplitMix64 &rng, int &out_nvars,
                                   std::vector<int8_t> &out_sol,
                                   std::vector<std::pair<uint8_t, std::vector<int>>> &out_rows) {
  out_nvars = 256; // 8 words * 32 bits, vars 1..256
  out_sol.assign((size_t) out_nvars + 1u, -1);
  for (int v = 1; v <= out_nvars; ++v) out_sol[(size_t) v] = (rng.next32() & 1u) ? 1 : -1;
  out_rows.clear();

  auto push_row = [&](const std::vector<int> &raw_vars) {
    std::vector<int> vars = raw_vars;
    std::sort(vars.begin(), vars.end());
    std::vector<int> norm;
    for (size_t i = 0; i < vars.size();) {
      size_t j = i + 1;
      while (j < vars.size() && vars[j] == vars[i]) ++j;
      if ((j - i) & 1u) norm.push_back(vars[i]);
      i = j;
    }
    if (norm.empty()) return;
    uint8_t rhs = 0;
    for (int v : norm) if (out_sol[(size_t) v] > 0) rhs ^= 1u;
    out_rows.push_back({rhs, norm});
  };
  auto wbit = [](int w, int b) { return 1 + w * 32 + (b & 31); };

  // 1) s0/s1-style weight-3..6 intra-word & cross-word equations (~110 rows)
  for (int w = 0; w < 8; ++w) {
    for (int k = 0; k < 10; ++k) {
      const int b = (k * 3 + w) & 31;
      std::vector<int> vs = {wbit(w, b + 7), wbit(w, b + 18)};
      if (b + 3 < 32) vs.push_back(wbit(w, b + 3));
      if (w + 1 < 8) vs.push_back(wbit(w + 1, b));
      push_row(vs);
    }
  }
  for (int w = 0; w < 6; ++w) {
    for (int k = 0; k < 8; ++k) {
      const int b = (k * 4 + w) & 31;
      std::vector<int> vs = {wbit(w, b + 17), wbit(w, b + 19), wbit(w + 2, b)};
      if (b + 10 < 32) vs.push_back(wbit(w, b + 10));
      push_row(vs);
    }
  }
  // 2) Random sparse cross-word parity rows up to 140 total
  while (out_rows.size() < 140u) {
    const int k = 3 + (int) rng.range(5);
    std::vector<int> vs;
    for (int i = 0; i < k; ++i) vs.push_back(1 + (int) rng.range((uint32_t) out_nvars));
    push_row(vs);
  }
}

static void test_xor_100k_fuzz() {
  SplitMix64 rng(69420);
  int nvars = 0;
  std::vector<int8_t> sol;
  std::vector<std::pair<uint8_t, std::vector<int>>> raw_rows;
  build_r3max_140_system(rng, nvars, sol, raw_rows);

  R3MaxXorProp xp;
  R3MaxXorOptions opt;
  opt.enable_ge = true;
  opt.selfcheck = true;
  opt.max_ge_rows = 256;
  opt.max_ge_vars = 512;
  xp.set_options(opt);
  std::string err;
  for (const auto &rw : raw_rows) {
    CHECK(xp.add_xor(rw.first, rw.second, err), "100k add_xor: %s", err.c_str());
  }
  xp.finalize(nvars);

  // Full 100,000 random partial-assignment checks (50,000 consistent w/ planted sol,
  // 50,000 unrestricted random w/ backtracks & restarts).
  // Every emitted unit reason & conflict clause is checked against `sol` AND
  // sampled clauses (every 100th + every conflict) are independently verified by
  // fresh GF(2) Gaussian entailment (`gf2_entails_clause`).
  const int TOTAL_TRIALS = 100000;
  uint64_t unit_reasons_checked = 0, confl_checked = 0, oracle_verified = 0;
  uint64_t false_unsat = 0, unsound_reason = 0;

  std::vector<int8_t> val((size_t) nvars + 1u, 0);
  std::vector<uint32_t> stamp((size_t) nvars + 1u, 0);
  std::vector<int> trail;
  std::vector<size_t> lim;
  trail.reserve((size_t) nvars);

  auto pop_to = [&](size_t lvl) {
    if (lvl >= lim.size()) return;
    while (trail.size() > lim[lvl]) {
      const int v = trail.back();
      trail.pop_back();
      val[(size_t) v] = 0;
      stamp[(size_t) v] = 0;
    }
    lim.resize(lvl);
    xp.notify_backtrack(lvl);
  };

  for (int t = 0; t < TOTAL_TRIALS; ++t) {
    const bool use_sol = (t < TOTAL_TRIALS / 2);
    if (t == 0 || t == TOTAL_TRIALS / 2 || (t % 50) == 0) {
      pop_to(0);
      if (lim.size() > 0) pop_to(0);
      xp.reset_assignments();
      std::fill(val.begin(), val.end(), 0);
      std::fill(stamp.begin(), stamp.end(), 0);
      trail.clear();
      lim.clear();
    } else if (!lim.empty() && rng.range(100) < 40) {
      pop_to(rng.range((uint32_t) lim.size()));
    }

    // Pick 1..4 random unassigned variables to assign.
    const int k_add = 1 + (int) rng.range(4);
    bool hit_confl = false;
    for (int j = 0; j < k_add && !hit_confl; ++j) {
      int v = 0;
      for (int tries = 0; tries < 8; ++tries) {
        const int cand = 1 + (int) rng.range((uint32_t) nvars);
        if (val[(size_t) cand] == 0) { v = cand; break; }
      }
      if (!v) break;
      const int8_t sgn = use_sol ? sol[(size_t) v] : ((rng.next32() & 1u) ? 1 : -1);
      xp.notify_new_decision_level();
      lim.push_back(trail.size());
      xp.notify_assignment(sgn * v);
      val[(size_t) v] = sgn;
      trail.push_back(v);
      stamp[(size_t) v] = (uint32_t) trail.size();

      std::vector<R3PropEvent> evs;
      if (xp.propagate(evs)) {
        for (const auto &e : evs) {
          if (e.is_conflict) {
            if (use_sol) { false_unsat++; CHECK(false, "100k FALSE UNSAT at t=%d", t); }
            if (!clause_is_falsified(e.clause, val)) {
              unsound_reason++;
              CHECK(false, "100k conflict clause not falsified at t=%d", t);
            }
            bool sol_sat = false;
            for (int l : e.clause) {
              const int lv = l < 0 ? -l : l;
              if ((sol[(size_t) lv] > 0) == (l > 0)) { sol_sat = true; break; }
            }
            if (!sol_sat) { unsound_reason++; CHECK(false, "100k conflict kills planted sol!"); }
            if (!gf2_entails_clause(raw_rows, nvars, e.clause)) {
              unsound_reason++;
              CHECK(false, "100k GF(2) oracle rejected conflict clause at t=%d", t);
            }
            oracle_verified++;
            confl_checked++;
            hit_confl = true;
            break;
          }
          const int uv = e.lit < 0 ? -e.lit : e.lit;
          const int8_t us = e.lit > 0 ? 1 : -1;
          if (val[(size_t) uv] == us) continue;
          std::vector<int> reason;
          if (val[(size_t) uv] == -us) {
            if (use_sol) { false_unsat++; CHECK(false, "100k FALSE CLASH at t=%d", t); }
            xp.commit_clash(e.lit, e.tag);
            CHECK(xp.explain(e.lit, reason, false), "100k clash explain failed");
            if (!clause_is_falsified(reason, val) || !gf2_entails_clause(raw_rows, nvars, reason)) {
              unsound_reason++;
              CHECK(false, "100k GF(2) oracle rejected clash reason at t=%d", t);
            }
            oracle_verified++;
            confl_checked++;
            hit_confl = true;
            break;
          }
          xp.commit_unit(e.lit, e.tag);
          xp.notify_assignment(e.lit);
          val[(size_t) uv] = us;
          trail.push_back(uv);
          stamp[(size_t) uv] = (uint32_t) trail.size();
          if (use_sol && us != sol[(size_t) uv]) {
            false_unsat++;
            CHECK(false, "100k unit contradicted planted sol at t=%d", t);
          }
          CHECK(xp.explain(e.lit, reason, false), "100k unit explain failed");
          if (!unit_reason_is_exact(reason, e.lit, val, stamp, stamp[(size_t) uv])) {
            unsound_reason++;
            CHECK(false, "100k unit reason chronological mismatch at t=%d", t);
          }
          bool sol_sat = false;
          for (int l : reason) {
            const int lv = l < 0 ? -l : l;
            if ((sol[(size_t) lv] > 0) == (l > 0)) { sol_sat = true; break; }
          }
          if (!sol_sat) { unsound_reason++; CHECK(false, "100k unit reason kills planted sol!"); }
          if ((unit_reasons_checked % 100u) == 0u) {
            if (!gf2_entails_clause(raw_rows, nvars, reason)) {
              unsound_reason++;
              CHECK(false, "100k GF(2) oracle rejected unit reason at t=%d", t);
            }
            oracle_verified++;
          }
          unit_reasons_checked++;
        }
      }
      if (hit_confl && !lim.empty()) pop_to(lim.size() - 1u);
    }
  }
  printf("[PASS] U2 100,000-assignment R3_MAX_0G fuzz (140r/256v): "
         "unit_reasons=%llu confl=%llu oracle_verified=%llu false_unsat=%llu unsound_reasons=%llu "
         "(w2p=%llu w2c=%llu gep=%llu gec=%llu)\n",
         (unsigned long long) unit_reasons_checked,
         (unsigned long long) confl_checked,
         (unsigned long long) oracle_verified,
         (unsigned long long) false_unsat,
         (unsigned long long) unsound_reason,
         (unsigned long long) xp.stats().w2_props,
         (unsigned long long) xp.stats().w2_confl,
         (unsigned long long) xp.stats().ge_props,
         (unsigned long long) xp.stats().ge_confl);
}

static void dump_audit_pair(const char *cnf_path, const char *reasons_path) {
  // Emit a 12-row, 24-var XOR system encoded with exact parity CNF clauses + c q_xor headers,
  // run R3MaxXorProp, and dump every emitted unit & conflict reason clause for `build/audit`.
  SplitMix64 rng(424269);
  const int n = 24, m = 12;
  std::vector<int8_t> sol((size_t) n + 1u, -1);
  for (int v = 1; v <= n; ++v) sol[(size_t) v] = (rng.next32() & 1u) ? 1 : -1;

  struct Row { uint8_t rhs; std::vector<int> vars; };
  std::vector<Row> rows;
  R3MaxXorProp xp;
  std::string err;
  for (int i = 0; i < m; ++i) {
    std::vector<int> vs;
    while (vs.size() < 4u) {
      const int v = 1 + (int) rng.range((uint32_t) n);
      if (std::find(vs.begin(), vs.end(), v) == vs.end()) vs.push_back(v);
    }
    std::sort(vs.begin(), vs.end());
    uint8_t rhs = 0;
    for (int v : vs) if (sol[(size_t) v] > 0) rhs ^= 1u;
    rows.push_back({rhs, vs});
    xp.add_xor(rhs, vs, err);
  }
  xp.finalize(n);

  FILE *cf = fopen(cnf_path, "w");
  if (!cf) { CHECK(false, "cannot open %s", cnf_path); return; }
  for (const auto &rw : rows) {
    fprintf(cf, "c q_xor %d", (int) rw.rhs);
    for (int v : rw.vars) fprintf(cf, " %d", v);
    fprintf(cf, "\n");
  }
  fprintf(cf, "p cnf %d %d\n", n, m * 8);
  for (const auto &rw : rows) {
    for (int mask = 0; mask < 16; ++mask) {
      if ((__builtin_popcount((unsigned) mask) & 1) == (int) rw.rhs) continue;
      for (int b = 0; b < 4; ++b)
        fprintf(cf, "%d ", ((mask >> b) & 1) ? -rw.vars[(size_t) b] : rw.vars[(size_t) b]);
      fprintf(cf, "0\n");
    }
  }
  fclose(cf);

  FILE *rf = fopen(reasons_path, "w");
  if (!rf) { CHECK(false, "cannot open %s", reasons_path); return; }
  long dumped = 0;
  for (int t = 0; t < 200; ++t) {
    xp.reset_assignments();
    std::vector<int8_t> val((size_t) n + 1u, 0);
    for (int step = 0; step < 12; ++step) {
      const int v = 1 + (int) rng.range((uint32_t) n);
      if (val[(size_t) v] != 0) continue;
      const int8_t sgn = (rng.next32() & 1u) ? 1 : -1;
      xp.notify_new_decision_level();
      xp.notify_assignment(sgn * v);
      val[(size_t) v] = sgn;
      std::vector<R3PropEvent> evs;
      if (!xp.propagate(evs)) continue;
      bool stop = false;
      for (const auto &e : evs) {
        if (e.is_conflict) {
          for (int l : e.clause) fprintf(rf, "%d ", l);
          fprintf(rf, "0\n");
          dumped++;
          stop = true;
          break;
        }
        const int uv = e.lit < 0 ? -e.lit : e.lit;
        const int8_t us = e.lit > 0 ? 1 : -1;
        if (val[(size_t) uv] == us) continue;
        std::vector<int> reason;
        if (val[(size_t) uv] == -us) {
          xp.commit_clash(e.lit, e.tag);
          xp.explain(e.lit, reason, false);
          for (int l : reason) fprintf(rf, "%d ", l);
          fprintf(rf, "0\n");
          dumped++;
          stop = true;
          break;
        }
        xp.commit_unit(e.lit, e.tag);
        xp.notify_assignment(e.lit);
        val[(size_t) uv] = us;
        xp.explain(e.lit, reason, false);
        for (int l : reason) fprintf(rf, "%d ", l);
        fprintf(rf, "0\n");
        dumped++;
      }
      if (stop) break;
    }
  }
  fclose(rf);
  printf("[DUMP] Wrote %s and %s (%ld reason clauses for build/audit)\n",
         cnf_path, reasons_path, dumped);
}

// ============================================================================
// (U3) R40ConeProp Exhaustive Soundness + Regression Tests (sh in {0,1,2})
// ============================================================================
static void test_r40_cone_prop() {
  const uint32_t xA14_hyp = S0(0x80000000u) ^ S1(0x80000000u); // 0x22140240
  const uint32_t xE14_hyp = S0(0x80000000u);                   // 0x20040200
  const uint32_t xE15_hyp = S1(S1(0x80000000u));               // 0x00082200
  const uint32_t s0_b31   = 0x11002000u;                       // {13,24,28}

  int total_valid = 0, total_props = 0, total_g1 = 0, total_g2 = 0, total_g3 = 0, total_dual = 0;

  for (int sh = 0; sh <= 2; ++sh) {
    SplitMix64 rng(4269 + (uint64_t) sh * 69);

    // Allocate clean (v, x) layout for A[11+sh..17+sh], E[11+sh..17+sh], W[15+sh..17+sh], Maj14_3.
    int nv = 0;
    std::array<std::array<ConeBit, 32>, 7> A{}, E{};
    std::array<std::array<ConeBit, 32>, 3> W{};
    for (int off = 0; off < 7; ++off) {
      for (int j = 0; j < 32; ++j) {
        A[(size_t) off][(size_t) j] = ConeBit{++nv, 0, 0, true};
        A[(size_t) off][(size_t) j].d = ++nv;
        E[(size_t) off][(size_t) j] = ConeBit{++nv, 0, 0, true};
        E[(size_t) off][(size_t) j].d = ++nv;
      }
    }
    for (int off = 0; off < 3; ++off) {
      for (int j = 0; j < 32; ++j) {
        W[(size_t) off][(size_t) j] = ConeBit{++nv, 0, 0, true};
        W[(size_t) off][(size_t) j].d = ++nv;
      }
    }
    ConeBit mj14{++nv, 0, 0, true};
    mj14.d = ++nv;

    R40ConeConfig cfg;
    cfg.sh = sh;
    cfg.b = 31;
    cfg.dk = 0x80000000u;
    cfg.ndk = 0x80000000u;
    cfg.has_s17_closure = false;
    cfg.has_dw16_zero = false;
    cfg.has_dw15_zero = false;
    cfg.enable_dual_r17 = true;
    cfg.minimize_reasons = true;
    cfg.selfcheck = true;

    R40ConeProp cp;
    CHECK(cp.init_vx(cfg, nv, A, E, W, mj14), "cone init_vx sh=%d", sh);

    auto assign_word_vx = [&](const std::array<ConeBit, 32> &word, uint32_t v, uint32_t x,
                              int open_pct, std::vector<int8_t> &val, std::vector<uint32_t> &st,
                              uint32_t &cs) {
      for (int j = 0; j < 32; ++j) {
        if ((int) rng.range(100) >= open_pct) {
          const int8_t sv = ((v >> j) & 1u) ? 1 : -1;
          cp.notify_assignment(sv * word[(size_t) j].f);
          val[(size_t) word[(size_t) j].f] = sv;
          st[(size_t) word[(size_t) j].f] = ++cs;
        }
        if ((int) rng.range(100) >= open_pct) {
          const int8_t sx = ((x >> j) & 1u) ? 1 : -1;
          cp.notify_assignment(sx * word[(size_t) j].d);
          val[(size_t) word[(size_t) j].d] = sx;
          st[(size_t) word[(size_t) j].d] = ++cs;
        }
      }
    };

    // 1) 10,000 valid random states per sh (30,000 total!) under varying mask openness
    for (int tc = 0; tc < 10000; ++tc) {
      const bool use_c1 = (rng.range(3) != 0);
      const uint32_t c1b = use_c1 ? 0x80000000u : 0u;
      const uint32_t AL16 = rng.next32(), EL16 = rng.next32();
      const uint32_t A15L = rng.next32(), E15L = rng.next32();
      const uint32_t A14L = rng.next32(), E14L = rng.next32();
      const uint32_t xA15 = c1b, xA14 = xA14_hyp ^ c1b, xE15 = xE15_hyp ^ c1b, xE14 = xE14_hyp ^ c1b;
      const uint32_t A15R = A15L ^ xA15, E15R = E15L ^ xE15, A14R = A14L ^ xA14, E14R = E14L ^ xE14;

      const uint32_t dMaj17 = maj32(AL16, A15R, A14R) - maj32(AL16, A15L, A14L);
      const uint32_t dA13 = dMaj17 + 0x80000000u;
      const uint32_t dCh17 = ch32(EL16, E15R, E14R) - ch32(EL16, E15L, E14L);
      const uint32_t dE13 = 0u - dA13 - dCh17;
      const uint32_t A13L = rng.next32(), E13L = rng.next32();
      const uint32_t A13R = A13L + dA13, E13R = E13L + dE13;
      const uint32_t xA13 = A13L ^ A13R, xE13 = E13L ^ E13R;

      const uint32_t dT2_16 = (S0(A15R) + maj32(A15R, A14R, A13R)) - (S0(A15L) + maj32(A15L, A14L, A13L));
      const uint32_t dA12 = dT2_16;
      const uint32_t dS1_16 = S1(E15R) - S1(E15L);
      const uint32_t dCh16 = ch32(E15R, E14R, E13R) - ch32(E15L, E14L, E13L);
      const uint32_t dE12 = 0u - dA12 - dS1_16 - dCh16 - 0x80000000u;
      const uint32_t A12L = rng.next32(), E12L = rng.next32();
      const uint32_t A12R = A12L + dA12, E12R = E12L + dE12;
      const uint32_t xA12 = A12L ^ A12R, xE12 = E12L ^ E12R;

      uint32_t dW15 = 0;
      for (int kb = 0; kb < 32; ++kb)
        if ((s0_b31 >> kb) & 1u) dW15 += (rng.next32() & 1u) ? (1u << kb) : (0u - (1u << kb));
      const uint32_t dA15 = A15R - A15L, dE15 = E15R - E15L;
      const uint32_t dT2_15 = (S0(A14R) + maj32(A14R, A13R, A12R)) - (S0(A14L) + maj32(A14L, A13L, A12L));
      const uint32_t dA11 = dA15 - dE15 - dT2_15;
      const uint32_t dS1_15 = S1(E14R) - S1(E14L);
      const uint32_t dCh15 = ch32(E14R, E13R, E12R) - ch32(E14L, E13L, E12L);
      const uint32_t dE11 = dE15 - dA11 - dS1_15 - dCh15 - dW15;
      const uint32_t A11L = rng.next32(), E11L = rng.next32();
      const uint32_t A11R = A11L + dA11, E11R = E11L + dE11;
      const uint32_t xA11 = A11L ^ A11R, xE11 = E11L ^ E11R;

      const uint32_t W15L = rng.next32(), W15R = W15L + dW15;
      const uint32_t W16L = rng.next32(), W16R = W16L ^ 0x80000000u;
      const uint32_t W17L = rng.next32(), W17R = W17L;
      const int maj14_L3 = (int) ((maj32(A13L, A12L, A11L) >> 3) & 1u);
      const int maj14_R3 = (int) ((maj32(A13R, A12R, A11R) >> 3) & 1u);

      // Ground-truth assignment vector
      std::vector<int8_t> gt((size_t) nv + 1u, 0);
      auto put_w = [&](const std::array<ConeBit, 32> &word, uint32_t v, uint32_t x) {
        for (int j = 0; j < 32; ++j) {
          gt[(size_t) word[(size_t) j].f] = ((v >> j) & 1u) ? 1 : -1;
          gt[(size_t) word[(size_t) j].d] = ((x >> j) & 1u) ? 1 : -1;
        }
      };
      put_w(A[0], A11L, xA11); put_w(A[1], A12L, xA12); put_w(A[2], A13L, xA13);
      put_w(A[3], A14L, xA14); put_w(A[4], A15L, xA15); put_w(A[5], AL16, 0u);
      put_w(A[6], 0u, 0x80000000u);
      put_w(E[0], E11L, xE11); put_w(E[1], E12L, xE12); put_w(E[2], E13L, xE13);
      put_w(E[3], E14L, xE14); put_w(E[4], E15L, xE15); put_w(E[5], EL16, 0u);
      put_w(E[6], 0u, 0u);
      put_w(W[0], W15L, W15L ^ W15R); put_w(W[1], W16L, W16L ^ W16R); put_w(W[2], W17L, W17L ^ W17R);
      gt[(size_t) mj14.f] = maj14_L3 ? 1 : -1;
      gt[(size_t) mj14.d] = (maj14_L3 ^ maj14_R3) ? 1 : -1;

      cp.reset_assignments();
      std::vector<int8_t> val((size_t) nv + 1u, 0);
      std::vector<uint32_t> st((size_t) nv + 1u, 0);
      uint32_t cs = 0;
      const int open_pct = (tc % 5 == 0) ? 0 : (15 * (tc % 5));
      // Pin closure prerequisites (like S_{17+sh} root units)
      assign_word_vx(A[5], AL16, 0u, 0, val, st, cs);
      assign_word_vx(A[6], 0u, 0x80000000u, 0, val, st, cs);
      assign_word_vx(E[5], EL16, 0u, 0, val, st, cs);
      assign_word_vx(E[6], 0u, 0u, 0, val, st, cs);
      assign_word_vx(W[2], W17L, 0u, 0, val, st, cs);
      assign_word_vx(W[1], W16L, 0x80000000u, 0, val, st, cs);
      assign_word_vx(W[0], W15L, W15L ^ W15R, 0, val, st, cs);
      assign_word_vx(A[4], A15L, xA15, 0, val, st, cs);
      assign_word_vx(A[3], A14L, xA14, 0, val, st, cs);
      assign_word_vx(E[4], E15L, xE15, 0, val, st, cs);
      assign_word_vx(E[3], E14L, xE14, 0, val, st, cs);
      // Leave A[0..2], E[0..2], Maj14 partially open to trigger real propagations!
      assign_word_vx(A[0], A11L, xA11, open_pct, val, st, cs);
      assign_word_vx(A[1], A12L, xA12, open_pct, val, st, cs);
      assign_word_vx(A[2], A13L, xA13, open_pct, val, st, cs);
      assign_word_vx(E[0], E11L, xE11, open_pct, val, st, cs);
      assign_word_vx(E[1], E12L, xE12, open_pct, val, st, cs);
      assign_word_vx(E[2], E13L, xE13, open_pct, val, st, cs);

      std::vector<R3PropEvent> evs;
      if (cp.propagate(evs)) {
        for (const auto &e : evs) {
          CHECK(!e.is_conflict, "cone FALSE UNSAT on valid state sh=%d tc=%d", sh, tc);
          if (e.is_conflict) break;
          const int uv = e.lit < 0 ? -e.lit : e.lit;
          const int8_t us = e.lit > 0 ? 1 : -1;
          if (val[(size_t) uv] == us) continue;
          CHECK(us == gt[(size_t) uv], "cone FALSE PROP sh=%d tc=%d var=%d got=%d gt=%d",
                sh, tc, uv, (int) us, (int) gt[(size_t) uv]);
          cp.commit_unit(e.lit, e.tag);
          cp.notify_assignment(e.lit);
          val[(size_t) uv] = us;
          st[(size_t) uv] = ++cs;
          std::vector<int> reason;
          CHECK(cp.explain(e.lit, reason, false), "cone explain failed sh=%d tc=%d", sh, tc);
          CHECK(unit_reason_is_exact(reason, e.lit, val, st, st[(size_t) uv]),
                "cone unit reason chronological fail sh=%d tc=%d", sh, tc);
          bool gt_sat = false;
          for (int l : reason) {
            const int lv = l < 0 ? -l : l;
            if ((gt[(size_t) lv] > 0) == (l > 0)) { gt_sat = true; break; }
          }
          CHECK(gt_sat, "cone reason falsified by ground truth sh=%d tc=%d", sh, tc);
        }
      }
      total_valid++;
    }
    total_props += (int) cp.stats().cone_props;
    total_g1 += (int) cp.stats().gate1_props;
    total_g2 += (int) cp.stats().gate2_props;
    total_g3 += (int) cp.stats().gate3_props;
    total_dual += (int) cp.stats().dual_props;

    // 2) Active-tap (Trap 1) regression: set xE[15+sh][6] = 1 with xE[12+sh][2] = 0 -> MUST NOT conflict!
    // Disable dual closure for pure cone Trap 1 test.
    R40ConeConfig cfg_nodual = cfg;
    cfg_nodual.enable_dual_r17 = false;
    R40ConeProp cp_r2;
    CHECK(cp_r2.init_vx(cfg_nodual, nv, A, E, W, mj14), "cone trap1 init sh=%d", sh);
    for (int j = 0; j < 32; ++j) {
      cp_r2.notify_assignment(-A[5][(size_t) j].d);
      cp_r2.notify_assignment((j == 31 ? 1 : -1) * A[6][(size_t) j].d);
      cp_r2.notify_assignment(-E[5][(size_t) j].d);
      cp_r2.notify_assignment(-E[6][(size_t) j].d);
      cp_r2.notify_assignment(-W[2][(size_t) j].d);
      cp_r2.notify_assignment((j == 31 ? 1 : -1) * W[1][(size_t) j].d);
      cp_r2.notify_assignment(-W[0][(size_t) j].d);
      cp_r2.notify_assignment(-A[4][(size_t) j].d);
      cp_r2.notify_assignment((((xA14_hyp >> j) & 1u) ? 1 : -1) * A[3][(size_t) j].d);
      const int xe15j = (j == 6) ? 1 : (int) ((xE15_hyp >> j) & 1u);
      cp_r2.notify_assignment((xe15j ? 1 : -1) * E[4][(size_t) j].d);
      cp_r2.notify_assignment((((xE14_hyp >> j) & 1u) ? 1 : -1) * E[3][(size_t) j].d);
      cp_r2.notify_assignment(-A[1][(size_t) j].d);
      cp_r2.notify_assignment(-E[2][(size_t) j].d);
      cp_r2.notify_assignment(-E[1][(size_t) j].d);
    }
    std::vector<R3PropEvent> evs;
    cp_r2.propagate(evs);
    for (const auto &e : evs) {
      CHECK(!e.is_conflict, "Active-tap Trap 1 triggered false conflict sh=%d!", sh);
      CHECK(e.lit != E[1][2].d && e.lit != -E[1][2].d, "Active-tap Trap 1 fired on xE[12+sh][2]!");
    }

    // 3) Trap 2 regression: xE[12+sh][3] = 0 must NOT trigger any conflict!
    cp_r2.reset_assignments();
    for (int j = 0; j < 32; ++j) {
      cp_r2.notify_assignment(-A[5][(size_t) j].d);
      cp_r2.notify_assignment((j == 31 ? 1 : -1) * A[6][(size_t) j].d);
      cp_r2.notify_assignment(-E[5][(size_t) j].d);
      cp_r2.notify_assignment(-E[6][(size_t) j].d);
      cp_r2.notify_assignment(-W[2][(size_t) j].d);
      cp_r2.notify_assignment((j == 31 ? 1 : -1) * W[1][(size_t) j].d);
      cp_r2.notify_assignment(-W[0][(size_t) j].d);
      cp_r2.notify_assignment(-A[4][(size_t) j].d);
      cp_r2.notify_assignment((((xA14_hyp >> j) & 1u) ? 1 : -1) * A[3][(size_t) j].d);
      cp_r2.notify_assignment((((xE15_hyp >> j) & 1u) ? 1 : -1) * E[4][(size_t) j].d);
      cp_r2.notify_assignment((((xE14_hyp >> j) & 1u) ? 1 : -1) * E[3][(size_t) j].d);
      cp_r2.notify_assignment(-A[1][(size_t) j].d);
      cp_r2.notify_assignment(-E[2][(size_t) j].d);
      cp_r2.notify_assignment((j == 2 ? 1 : -1) * E[1][(size_t) j].d); // xE[12+sh][3] = 0!
    }
    evs.clear();
    cp_r2.propagate(evs);
    for (const auto &e : evs) {
      CHECK(!e.is_conflict, "Trap 2 (xE[12+sh][3]=0) triggered false conflict sh=%d!", sh);
    }

    // 3b) Trap 3 regression: Gate 3 strictly enforces xMaj[14+sh][3] == vA[13+sh][3] ^ vA[12+sh][3].
    cp_r2.reset_assignments();
    cp_r2.notify_assignment(-A[2][3].d);
    cp_r2.notify_assignment(-A[1][3].d);
    cp_r2.notify_assignment(A[0][3].d);
    cp_r2.notify_assignment(A[2][3].f);  // vA13[3] = 1
    cp_r2.notify_assignment(-A[1][3].f); // vA12[3] = 0 -> xMaj14[3] must be 1!
    evs.clear();
    cp_r2.propagate(evs);
    bool saw_mj14 = false;
    for (const auto &e : evs) {
      CHECK(!e.is_conflict, "Gate 3 valid test triggered conflict sh=%d!", sh);
      if (e.lit == mj14.d) saw_mj14 = true;
    }
    CHECK(saw_mj14, "Gate 3 failed to propagate +xMaj[14+sh][3] sh=%d!", sh);

    // 4) DUAL_R_{17+sh} negative mutant test: corrupt dA13 by +1 -> MUST detect conflict!
    {
      Mask mA16[32], mA15[32], mA14[32], mA13[32];
      Mask oA16[32], oA15[32], oA14[32], oA13[32];
      const uint32_t AL16 = rng.next32(), A15L = rng.next32(), A14L = rng.next32();
      const uint32_t A15R = A15L, A14R = A14L ^ xA14_hyp;
      const uint32_t dA13_ok = maj32(AL16, A15R, A14R) - maj32(AL16, A15L, A14L) + 0x80000000u;
      const uint32_t A13L = rng.next32(), A13R_bad = A13L + dA13_ok + 1u;
      auto vx_singleton = [](int v_bit, int x_bit) -> Mask {
        const int g_bit = v_bit ^ x_bit;
        return (Mask) (1u << (v_bit + 2 * g_bit));
      };
      for (int j = 0; j < 32; ++j) {
        mA16[j] = vx_singleton((int) ((AL16 >> j) & 1u), 0);
        mA15[j] = vx_singleton((int) ((A15L >> j) & 1u), 0);
        mA14[j] = vx_singleton((int) ((A14L >> j) & 1u), (int) ((xA14_hyp >> j) & 1u));
        mA13[j] = vx_singleton((int) ((A13L >> j) & 1u), (int) (((A13L ^ A13R_bad) >> j) & 1u));
      }
      CHECK(!R40ConeProp::dual_maj_filter(mA16, mA15, mA14, mA13, 0x80000000u,
                                          oA16, oA15, oA14, oA13),
            "DUAL_MAJ failed to catch corrupted dA13 sh=%d!", sh);
    }
  }
  printf("[PASS] U3 R40ConeProp (sh=0,1,2): %d valid states, props=%d (G1=%d G2=%d G3=%d DUAL=%d), "
         "Trap1/Trap2/DUAL-mutant PASS\n",
         total_valid, total_props, total_g1, total_g2, total_g3, total_dual);
}

// ============================================================================
// (U4) TopoPrior Loader & Priority Tests
// ============================================================================
struct StubPhaseSolver {
  std::vector<int> phased;
  std::vector<int> unphased;
  void phase(int l) { phased.push_back(l); }
  void unphase(int v) { unphased.push_back(v); }
};

static void test_topo_prior() {
  const std::string pid_s = std::to_string((long) getpid());
  const std::string p_txt_s = "/tmp/test_topo_prior_u4_" + pid_s + ".txt";
  const std::string p_kc_s  = "/tmp/test_topo_hdr_u4_" + pid_s + ".h";
  const char *p_txt = p_txt_s.c_str();
  const char *p_kc  = p_kc_s.c_str();
  {
    std::ofstream f(p_txt);
    f << "# var label p0 dom_pol bias max_mi\n";
    f << "10 xA[12][5] 0.950000 0 0.900000 0.100000\n";
    f << "11 xE[13][2] 0.150000 1 0.700000 0.800000\n";
    f << "12 vA[14][7] 0.520000 0 0.040000 0.000000\n"; // below 0.10 bias -> no phase set
  }
  {
    std::ofstream f(p_kc);
    f << "#ifndef KC_R41_NATIVE_H\n#define KC_R41_NATIVE_H\n";
    f << "static const uint8_t KC9_R41[2][3] = {{1,13,2},{0,12,5}};\n";
    f << "static const uint8_t KC_CBE8_R41[1][3] = {{1,14,3}};\n";
    f << "#endif\n";
  }

  TopoPrior tp;
  TopoPriorConfig cfg;
  cfg.min_phase_bias = 0.10f;
  cfg.max_confl = 10;
  cfg.phase_release_confl = 4;
  cfg.enable_decide = false; // default off
  tp.set_config(cfg);
  std::string err;
  CHECK(tp.load(p_txt, 1506, err, nullptr), "load topo_prior txt: %s", err.c_str());
  CHECK(tp.entries().size() == 3, "expected 3 entries, got %zu", tp.entries().size());
  // Highest priority: var 11 (4*0.80 + 1*0.70 = 3.90) > var 10 (4*0.10 + 1*0.90 = 1.30) > var 12 (0.04)
  CHECK(tp.entries()[0].var == 11 && tp.entries()[0].dom_pol == 1, "top entry should be +11");
  CHECK(tp.entries()[1].var == 10 && tp.entries()[1].dom_pol == -1, "2nd entry should be -10");

  StubPhaseSolver ss;
  std::vector<int8_t> dphase(1507, -1), static_dp(1507, -1), static_fp(1507, 0);
  tp.apply_phases(&ss, dphase);
  CHECK(ss.phased.size() == 2, "expected 2 phased vars (>=0.10 bias), got %zu", ss.phased.size());
  CHECK(dphase[11] == 1 && dphase[10] == -1, "dphase polarity mismatch");

  std::vector<int8_t> val(1507, 0);
  CHECK(tp.decide(val, dphase, 0) == 0, "enable_decide=false must return 0");
  tp.maybe_release_phases(&ss, 0, static_fp);
  CHECK(ss.unphased.empty(), "should not unphase before phase_release_confl");
  tp.maybe_release_phases(&ss, 4, static_fp);
  CHECK(ss.unphased.size() == 2, "should unphase both vars at phase_release_confl=4");

  cfg.enable_decide = true;
  tp.set_config(cfg);
  tp.reset_cube(&ss, dphase, static_dp, static_fp);
  CHECK(tp.decide(val, dphase, 0) == 11, "first decide should return +11");
  val[11] = 1;
  CHECK(tp.decide(val, dphase, 5) == -10, "second decide should return -10");
  CHECK(tp.decide(val, dphase, 10) == 0, "should hand off at conflict 10");
  tp.reset_cube(&ss, dphase, static_dp, static_fp);
  val[11] = 0;
  CHECK(tp.decide(val, dphase, 100) == 11, "reset_cube should restore active prior");

  TopoPrior tp_kc;
  CHECK(tp_kc.load(p_kc, 1506, err, nullptr), "load kc header: %s", err.c_str());
  CHECK(tp_kc.stats().kc9_loaded == 4 && tp_kc.stats().cbe8_loaded == 2,
        "expected 4 kc9 + 2 cbe8 vars (x & v each), got %llu/%llu",
        (unsigned long long) tp_kc.stats().kc9_loaded,
        (unsigned long long) tp_kc.stats().cbe8_loaded);

  std::remove(p_txt);
  std::remove(p_kc);
  printf("[PASS] U4 TopoPrior loader + polarity + priority + handoff + KC header tests\n");
}

static void test_verify_against_cnf_and_quotient_model() {
  // 1) R3MaxXorProp::verify_against_cnf: direct len<=5, q_xor_atom, Tseitin len=8 chain, wrong RHS mutant.
  auto add_cl = [](Cnf &c, std::initializer_list<int> ls) {
    c.begin.push_back((uint32_t) c.lits.size());
    for (int l : ls) c.lits.push_back(l);
    c.lits.push_back(0);
  };
  auto add_xor3 = [&](Cnf &c, int a, int b, int d, int rhs) {
    for (int m = 0; m < 8; ++m) {
      if ((__builtin_popcount((unsigned) m) & 1) == rhs) continue;
      add_cl(c, {(m & 1) ? -a : a, (m & 2) ? -b : b, (m & 4) ? -d : d});
    }
  };
  {
    Cnf c;
    c.nvars = 12; // 1..8 data vars, 9..11 Tseitin chain vars
    // 1 ^ 2 ^ 3 = 0, 1 ^ 2 ^ 9 = 0 => 9 = 1^2, 9^3^10=0 ... build an 8-var XOR chain!
    add_xor3(c, 1, 2, 9, 0);
    add_xor3(c, 9, 3, 10, 0);
    add_xor3(c, 10, 4, 11, 0);
    add_xor3(c, 11, 5, 6, 1); // 1^2^3^4^5^6 = 1
    add_xor3(c, 6, 7, 8, 0);  // 6^7^8 = 0 => 1^2^3^4^5^7^8 = 1!
    c.q_lines.push_back("c q_xor 0 1 2 9");
    c.q_lines.push_back("c q_xor 1 1 2 3 4 5 7 8");
    c.q_lines.push_back("c q_xor 1 1 2 3 4 5 7 8"); // exact dup must dedup
    c.q_lines.push_back("c q_xor_atom 0 1 2 9");    // ignored when c q_xor present
    c.q_lines.push_back("c q_xor_atom 0 9 3 10");
    R3MaxXorProp xp;
    std::string err;
    CHECK(xp.load_from_cnf(c, err), "load_from_cnf dedup failed: %s", err.c_str());
    CHECK(xp.num_rows() == 2, "expected 2 deduped q_xor rows, got %zu", xp.num_rows());
    CHECK(xp.verify_against_cnf(c, err), "verify_against_cnf rejected valid chain: %s", err.c_str());

    // Fallback: q_xor_atom-only CNF must still load and verify.
    Cnf c_atom = c;
    c_atom.q_lines.clear();
    c_atom.q_lines.push_back("c q_xor_atom 1 1 2 3 4 5 7 8");
    R3MaxXorProp xp_atom;
    CHECK(xp_atom.load_from_cnf(c_atom, err) && xp_atom.num_rows() == 1,
          "q_xor_atom fallback failed: %s", err.c_str());
    CHECK(xp_atom.verify_against_cnf(c_atom, err),
          "verify_against_cnf rejected q_xor_atom fallback: %s", err.c_str());

    // Wrong RHS mutant must be rejected!
    Cnf c_bad = c;
    c_bad.q_lines.clear();
    c_bad.q_lines.push_back("c q_xor 0 1 2 3 4 5 7 8");
    R3MaxXorProp xp_bad;
    CHECK(xp_bad.load_from_cnf(c_bad, err), "load_from_cnf bad failed: %s", err.c_str());
    CHECK(!xp_bad.verify_against_cnf(c_bad, err), "verify_against_cnf accepted wrong-RHS XOR!");

    // Direct bogus row mutant must be rejected!
    Cnf c_bog = c;
    c_bog.q_lines.clear();
    c_bog.q_lines.push_back("c q_xor 0 1 2 3");
    R3MaxXorProp xp_bog;
    CHECK(xp_bog.load_from_cnf(c_bog, err), "load_from_cnf bogus failed: %s", err.c_str());
    CHECK(!xp_bog.verify_against_cnf(c_bog, err), "verify_against_cnf accepted bogus row!");
  }

  // 2) R40ConeProp::init_from_model on quotient M.steps=20 with b=28 (dk=0xf0000000, ndk=0x10000000)
  //    and M.A[t+4]/M.E[t+4] indexing + p.g==0 bases.
  {
    Model M;
    M.steps = 20;
    M.first_step = 0;
    M.is_quotient = true;
    M.A.assign(24, WordPB{});
    M.E.assign(24, WordPB{});
    M.W.assign(20, WordPB{});
    M.pb.push_back(PairBit{0, 0, 0});
    M.base.push_back(M_ZERO);
    int nv = 0;
    auto mk_vx_word = [&](const std::string &nm, bool unified = false) -> WordPB {
      WordPB w{};
      for (int j = 0; j < 32; ++j) {
        PairBit p{++nv, 0, 0};
        if (!unified) p.d = ++nv;
        w[(size_t) j] = (int) M.pb.size();
        M.pb.push_back(p);
        M.base.push_back(unified ? (Mask) 0x9u : M_ALL);
      }
      M.q_words[nm] = w;
      return w;
    };
    auto mk_const_word = [&](const std::string &nm, uint32_t vl, uint32_t vr) -> WordPB {
      WordPB w{};
      for (int j = 0; j < 32; ++j) {
        const int bl = (int) ((vl >> j) & 1u), br = (int) ((vr >> j) & 1u);
        if (bl == 0 && br == 0) { w[(size_t) j] = 0; continue; } // matches real model.cpp const_pb(0)!
        w[(size_t) j] = (int) M.pb.size();
        M.pb.push_back(PairBit{0, 0, 0});
        M.base.push_back((Mask) (1u << (bl + 2 * br)));
      }
      M.q_words[nm] = w;
      return w;
    };
    for (int t = 11; t <= 16; ++t) {
      M.A[(size_t) (t + 4)] = mk_vx_word("A" + std::to_string(t), t == 16);
      M.E[(size_t) (t + 4)] = mk_vx_word("E" + std::to_string(t), t == 16);
    }
    M.W[15] = mk_vx_word("W15");
    M.W[16] = mk_vx_word("W16");
    WordPB wMaj = mk_vx_word("Maj_17");
    WordPB wCh  = mk_vx_word("Ch_17");
    WordPB wNdk = mk_const_word("C_NDK", 0u, 0x10000000u); // b=28, dk=-2^28, ndk=+2^28
    for (int j = 0; j < 32; ++j) {
      Fn3Col cm{}; cm.fn = FN_MAJ;
      cm.in[0] = M.A[20][(size_t) j]; cm.in[1] = M.A[19][(size_t) j]; cm.in[2] = M.A[18][(size_t) j];
      cm.out = wMaj[(size_t) j];
      M.cols.push_back(cm);
      Fn3Col cc{}; cc.fn = FN_CH;
      cc.in[0] = M.E[20][(size_t) j]; cc.in[1] = M.E[19][(size_t) j]; cc.in[2] = M.E[18][(size_t) j];
      cc.out = wCh[(size_t) j];
      M.cols.push_back(cc);
    }
    DeltaRel da{}; da.n = 3; da.neg = (1u << 1) | (1u << 2);
    std::memcpy(da.op[0], M.A[17].data(), 32 * sizeof(int));
    std::memcpy(da.op[1], wMaj.data(), 32 * sizeof(int));
    std::memcpy(da.op[2], wNdk.data(), 32 * sizeof(int));
    M.deltas.push_back(da);
    DeltaRel db{}; db.n = 3; db.neg = 0;
    std::memcpy(db.op[0], M.A[17].data(), 32 * sizeof(int));
    std::memcpy(db.op[1], M.E[17].data(), 32 * sizeof(int));
    std::memcpy(db.op[2], wCh.data(), 32 * sizeof(int));
    M.deltas.push_back(db);

    Cnf meta_cnf;
    meta_cnf.nvars = nv;
    meta_cnf.q_lines.push_back("c q_r40_meta R=40 sh=0 p=4 b=28 dk=f0000000 ndk=10000000 r1_s17=0 k_front=14");

    R40ConeProp cp;
    CHECK(cp.init_from_model(M, nv, -1, true, &meta_cnf), "quotient b=28 init_from_model failed");
    CHECK(cp.config().sh == 0 && cp.config().b == 28 && cp.config().has_s17_closure,
          "quotient b=28 config mismatch (sh=%d b=%d s17=%d)",
          cp.config().sh, cp.config().b, (int) cp.config().has_s17_closure);
    CHECK(cp.config().dk == 0xf0000000u && cp.config().ndk == 0x10000000u,
          "quotient b=28 dk/ndk mismatch");

    // Verify DUAL_R_17 catches a corrupted b=28 dA13 assignment!
    const uint32_t AL16 = 0x12345678u, A15L = 0x9abcdef0u, A14L = 0x0fedcba9u;
    const uint32_t xA15 = 0u, xA14 = 0x22140240u;
    const uint32_t dA13_ok = maj32(AL16, A15L ^ xA15, A14L ^ xA14) - maj32(AL16, A15L, A14L) + 0x10000000u;
    const uint32_t A13L = 0x55555555u, A13R_bad = A13L + dA13_ok + 1u;
    auto assign_m = [&](const WordPB &w, uint32_t v, uint32_t x) {
      for (int j = 0; j < 32; ++j) {
        const PairBit &p = M.pb[(size_t) w[(size_t) j]];
        if (p.f > 0) cp.notify_assignment((((v >> j) & 1u) ? 1 : -1) * p.f);
        if (p.d > 0) cp.notify_assignment((((x >> j) & 1u) ? 1 : -1) * p.d);
      }
    };
    assign_m(M.A[20], AL16, 0u);
    assign_m(M.A[19], A15L, xA15);
    assign_m(M.A[18], A14L, xA14);
    assign_m(M.A[17], A13L, A13L ^ A13R_bad);
    std::vector<R3PropEvent> evs;
    CHECK(cp.propagate(evs) && !evs.empty() && evs.back().is_conflict,
          "quotient b=28 DUAL_R_17 failed to catch corrupted dA13!");

    // Verify TopoPrior remaps vA[13][5] -> M.A[17][5].f (round + 4)!
    const std::string p_mtxt_s = "/tmp/test_topo_prior_m4_" + std::to_string((long) getpid()) + ".txt";
    const char *p_mtxt = p_mtxt_s.c_str();
    {
      std::ofstream f(p_mtxt);
      f << "999 vA[13][5] 0.90 0 0.80 0.50\n";
    }
    TopoPrior tp_m;
    std::string err;
    CHECK(tp_m.load(p_mtxt, nv, err, &M), "TopoPrior load with quotient M failed: %s", err.c_str());
    CHECK(tp_m.entries().size() == 1 && tp_m.entries()[0].var == M.pb[(size_t) M.A[17][5]].f,
          "TopoPrior M.A[round+4] remap mismatch");
    std::remove(p_mtxt);
  }
  printf("[PASS] U2 verify_against_cnf + U3 quotient b=28 M.A[t+4]/S17 + U4 M.A[round+4] tests\n");
}

static void test_stale_clash_trail_order_regression() {
  // Regression for stale clash_lit_ after backtrack:
  // A literal that clashed at a deeper level must NOT keep stale clash_lit_/clash_desc_
  // after backtracking when later re-propagated as a normal unit and explained after
  // additional trail assignments.
  {
    R3MaxXorProp xp;
    std::string err;
    CHECK(xp.add_xor(0, {1, 2, 3}, err), "stale clash xor row1");
    CHECK(xp.add_xor(1, {1, 4, 5}, err), "stale clash xor row2");
    xp.finalize(5);

    // Level 1: force real queued unit +1 via row 2 (4=0, 5=0 => 1=1), then clash with -1.
    xp.notify_new_decision_level();
    xp.notify_assignment(-4);
    xp.notify_assignment(-5);
    std::vector<R3PropEvent> evs;
    CHECK(xp.propagate(evs) && evs.size() == 1 && evs[0].lit == 1, "stale clash xor pre-unit emit");
    xp.notify_assignment(-1);
    xp.commit_clash(1, evs[0].tag); // sets clash_lit_=1, clash_comb_=row2
    std::vector<int> cl;
    // Backtrack to level 0; clash_lit_ must be cleared.
    xp.notify_backtrack(0);

    // Level 1: propagate +1 as a unit via row 1 (2=1, 3=0 => 1=1).
    xp.notify_new_decision_level();
    xp.notify_assignment(2);
    xp.notify_assignment(-3);
    evs.clear();
    CHECK(xp.propagate(evs) && evs.size() == 1 && evs[0].lit == 1, "stale clash xor unit emit");
    xp.commit_unit(1, evs[0].tag);
    xp.notify_assignment(1);
    // Assign 4, 5 AFTER 1 (must NEVER appear in explain(1)!).
    xp.notify_assignment(-4);
    xp.notify_assignment(-5);
    CHECK(xp.explain(1, cl, true), "stale clash xor explain(1) failed");
    for (int a : cl) {
      const int av = a < 0 ? -a : a;
      CHECK(av != 4 && av != 5 && xp.var_stamp(av) < xp.var_stamp(1),
            "stale clash xor trail-order leak: lit=%d", a);
    }
  }
  {
    // R40ConeProp regression: clash on xA13[17] (var 1203 analog) -> backtrack -> unit -> assign vE13[14] (1232 analog)
    int nv = 0;
    std::array<std::array<ConeBit, 32>, 7> A{}, E{};
    std::array<std::array<ConeBit, 32>, 3> W{};
    for (int off = 0; off < 7; ++off) {
      for (int j = 0; j < 32; ++j) {
        A[(size_t) off][(size_t) j] = ConeBit{++nv, 0, 0, true};
        A[(size_t) off][(size_t) j].d = ++nv;
        E[(size_t) off][(size_t) j] = ConeBit{++nv, 0, 0, true};
        E[(size_t) off][(size_t) j].d = ++nv;
      }
    }
    R40ConeConfig cfg;
    cfg.sh = 0;
    cfg.b = 28;
    cfg.dk = 0x10000000u;
    cfg.ndk = 0xf0000000u;
    cfg.has_s17_closure = true;
    cfg.r1_s17_zero = true;
    cfg.enable_dual_r17 = true;
    cfg.selfcheck = true;
    R40ConeProp cp;
    CHECK(cp.init_vx(cfg, nv, A, E, W, ConeBit{}), "stale clash cone init");

    const uint32_t AL16 = 0x12345678u, A15L = 0x9abcdef0u, A14L = 0x0fedcba9u;
    const uint32_t xA14 = 0x22140240u;
    const uint32_t dMaj = maj32(AL16, A15L, A14L ^ xA14) - maj32(AL16, A15L, A14L);
    const uint32_t dA13 = dMaj + cfg.ndk;
    const uint32_t A13L = 0u;
    const uint32_t xA13 = A13L ^ (A13L + dA13);
    const int lit_x17 = (((xA13 >> 17) & 1u) ? 1 : -1) * A[2][17].d;

    // Level 1: create real clash on lit_x17 by forcing opposite xA13[17].
    cp.notify_new_decision_level();
    std::vector<int8_t> val((size_t) nv + 1u, 0);
    std::vector<uint32_t> st((size_t) nv + 1u, 0);
    uint32_t cs = 0;
    auto put_w = [&](const std::array<ConeBit, 32> &w, uint32_t v, uint32_t x, int skip_d_bit = -1) {
      for (int j = 0; j < 32; ++j) {
        const int lv = (((v >> j) & 1u) ? 1 : -1) * w[(size_t) j].f;
        cp.notify_assignment(lv);
        val[(size_t) w[(size_t) j].f] = lv > 0 ? 1 : -1;
        st[(size_t) w[(size_t) j].f] = ++cs;
        if (j != skip_d_bit) {
          const int ld = (((x >> j) & 1u) ? 1 : -1) * w[(size_t) j].d;
          cp.notify_assignment(ld);
          val[(size_t) w[(size_t) j].d] = ld > 0 ? 1 : -1;
          st[(size_t) w[(size_t) j].d] = ++cs;
        }
      }
    };
    put_w(A[5], AL16, 0u);
    put_w(A[4], A15L, 0u);
    put_w(A[3], A14L, xA14);
    put_w(A[2], A13L, xA13 ^ (1u << 17));
    std::vector<R3PropEvent> evs;
    bool saw_confl = false;
    R3PropEvent confl_ev{};
    for (int iter = 0; iter < 8 && !saw_confl; ++iter) {
      evs.clear();
      if (!cp.propagate(evs)) break;
      for (const auto &e : evs) {
        if (e.is_conflict) { saw_confl = true; confl_ev = e; break; }
        const int uv = std::abs(e.lit);
        const int8_t us = e.lit > 0 ? 1 : -1;
        if (val[(size_t) uv] == -us) { saw_confl = true; confl_ev = e; break; }
        if (val[(size_t) uv] == 0) {
          cp.commit_unit(e.lit, e.tag);
          cp.notify_assignment(e.lit);
          val[(size_t) uv] = us;
          st[(size_t) uv] = ++cs;
        }
      }
    }
    CHECK(saw_confl, "stale clash cone conflict");
    // Simulate commit_clash directly on lit_x17 (as happens when a queued unit becomes a clash).
    cp.commit_clash(lit_x17, confl_ev.tag);
    cp.notify_backtrack(0);

    // Level 1: propagate lit_x17 as a normal unit, then assign E13[14].f AFTER lit_x17.
    std::fill(val.begin(), val.end(), 0);
    std::fill(st.begin(), st.end(), 0);
    cs = 0;
    cp.notify_new_decision_level();
    put_w(A[5], AL16, 0u);
    put_w(A[4], A15L, 0u);
    put_w(A[3], A14L, xA14);
    put_w(A[2], A13L, xA13, 17);
    bool saw_x17 = false;
    for (int iter = 0; iter < 8 && !saw_x17; ++iter) {
      evs.clear();
      if (!cp.propagate(evs)) break;
      for (const auto &e : evs) {
        CHECK(!e.is_conflict, "stale clash cone unexpected conflict during unit run");
        const int uv = e.lit < 0 ? -e.lit : e.lit;
        const int8_t us = e.lit > 0 ? 1 : -1;
        if (val[(size_t) uv] == 0) {
          cp.commit_unit(e.lit, e.tag);
          cp.notify_assignment(e.lit);
          val[(size_t) uv] = us;
          st[(size_t) uv] = ++cs;
          if (e.lit == lit_x17) saw_x17 = true;
        }
      }
    }
    CHECK(saw_x17, "stale clash cone did not emit lit_x17");
    const int e14f = E[2][14].f;
    cp.notify_assignment(-e14f);
    val[(size_t) e14f] = -1;
    st[(size_t) e14f] = ++cs;
    std::vector<int> reason;
    CHECK(cp.explain(lit_x17, reason, false), "stale clash cone explain(lit_x17) failed");
    const int vx17 = lit_x17 < 0 ? -lit_x17 : lit_x17;
    CHECK(unit_reason_is_exact(reason, lit_x17, val, st, st[(size_t) vx17]),
          "stale clash cone reason violated trail order");
    for (int l : reason) {
      CHECK(std::abs(l) != e14f, "stale clash cone leaked later var E13[14].f");
    }
  }
  printf("[PASS] U2+U3 stale clash_lit_ backtrack & trail-order regression\n");
}

static void test_xor_peeling_exact_equivalence() {
  // 1) Bit-exact equality between peeled GE (enable_ge_peeling=true) and unpeeled GE
  //    on a realistic 140-row/256-var R3_MAX_0G system across 5,000 random partial assignments,
  //    plus verification of split propagate_2wl() / propagate_ge() and inline has_*_work() guards.
  SplitMix64 rng(426969);
  int nvars = 0;
  std::vector<int8_t> sol;
  std::vector<std::pair<uint8_t, std::vector<int>>> raw_rows;
  build_r3max_140_system(rng, nvars, sol, raw_rows);

  auto make_prop = [&](bool peel) -> R3MaxXorProp {
    R3MaxXorProp xp;
    R3MaxXorOptions opt;
    opt.enable_ge = true;
    opt.enable_ge_peeling = peel;
    opt.selfcheck = true;
    opt.max_ge_rows = 256;
    opt.max_ge_vars = 512;
    xp.set_options(opt);
    std::string err;
    for (const auto &rw : raw_rows) CHECK(xp.add_xor(rw.first, rw.second, err), "peel add_xor");
    xp.finalize(nvars);
    return xp;
  };
  R3MaxXorProp xp_peel = make_prop(true);
  R3MaxXorProp xp_full = make_prop(false);

  auto run_fixpoint = [&](R3MaxXorProp &xp, const std::vector<int> &assigns,
                          bool &out_conflict, std::vector<int> &out_units) {
    xp.reset_assignments();
    std::vector<int8_t> val((size_t) nvars + 1u, 0);
    out_conflict = false;
    out_units.clear();
    xp.notify_new_decision_level();
    for (int l : assigns) {
      const int v = std::abs(l);
      const int8_t s = l > 0 ? 1 : -1;
      if (val[(size_t) v] == s) continue;
      if (val[(size_t) v] == -s) { out_conflict = true; return; }
      val[(size_t) v] = s;
      xp.notify_assignment(l);
    }
    for (int iter = 0; iter < nvars + 4; ++iter) {
      std::vector<R3PropEvent> evs;
      bool got = false;
      if (xp.has_2wl_work()) got = xp.propagate_2wl(evs);
      if (!got && xp.has_ge_work()) got = xp.propagate_ge(evs);
      if (!got) {
        CHECK(!xp.has_2wl_work() && !xp.has_ge_work(), "idle guards must be false after fixpoint");
        break;
      }
      for (const auto &e : evs) {
        if (e.is_conflict) { out_conflict = true; return; }
        const int uv = std::abs(e.lit);
        const int8_t us = e.lit > 0 ? 1 : -1;
        if (val[(size_t) uv] == us) continue;
        if (val[(size_t) uv] == -us) {
          xp.commit_clash(e.lit, e.tag);
          std::vector<int> r;
          CHECK(xp.explain(e.lit, r, false), "peel clash explain");
          out_conflict = true;
          return;
        }
        val[(size_t) uv] = us;
        xp.commit_unit(e.lit, e.tag);
        xp.notify_assignment(e.lit);
        out_units.push_back(e.lit);
      }
    }
    std::sort(out_units.begin(), out_units.end());
  };

  int eq_units = 0, eq_confl = 0;
  for (int t = 0; t < 5000; ++t) {
    const int k = 1 + (int) rng.range(80);
    std::vector<int> assigns;
    assigns.reserve((size_t) k);
    const bool use_sol = (t & 1) == 0;
    for (int i = 0; i < k; ++i) {
      const int v = 1 + (int) rng.range((uint32_t) nvars);
      const int8_t s = use_sol ? sol[(size_t) v] : ((rng.next32() & 1u) ? 1 : -1);
      assigns.push_back(s * v);
    }
    bool c1 = false, c2 = false;
    std::vector<int> u1, u2;
    run_fixpoint(xp_peel, assigns, c1, u1);
    run_fixpoint(xp_full, assigns, c2, u2);
    CHECK(c1 == c2, "peel vs full conflict mismatch at t=%d (peel=%d full=%d)", t, (int) c1, (int) c2);
    if (c1 && c2) {
      eq_confl++;
    } else if (c1 == c2) {
      CHECK(u1 == u2, "peel vs full unit fixpoint mismatch at t=%d (|u1|=%zu |u2|=%zu)",
            t, u1.size(), u2.size());
      eq_units += (int) u1.size();
    }
  }

  // 2) Dense small mixed system (core + peeling tails): seed 6942
  {
    SplitMix64 rng2(6942);
    const int n = 10, m = 9;
    std::vector<std::pair<uint8_t, std::vector<int>>> srows;
    R3MaxXorProp p1, p2;
    R3MaxXorOptions o1, o2;
    o1.enable_ge_peeling = true;
    o2.enable_ge_peeling = false;
    p1.set_options(o1);
    p2.set_options(o2);
    std::string err;
    for (int i = 0; i < m; ++i) {
      std::vector<int> vs;
      for (int v = 1; v <= n; ++v) if (rng2.range(100) < 40) vs.push_back(v);
      if (vs.empty()) vs.push_back(1 + (int) rng2.range((uint32_t) n));
      const uint8_t rhs = (uint8_t) (rng2.next32() & 1u);
      srows.push_back({rhs, vs});
      CHECK(p1.add_xor(rhs, vs, err) && p2.add_xor(rhs, vs, err), "dense peel add");
    }
    p1.finalize(n);
    p2.finalize(n);
    nvars = n;
    for (int t = 0; t < 1000; ++t) {
      std::vector<int> assigns;
      const int k = 1 + (int) rng2.range((uint32_t) n);
      for (int i = 0; i < k; ++i) {
        const int v = 1 + (int) rng2.range((uint32_t) n);
        assigns.push_back(((rng2.next32() & 1u) ? 1 : -1) * v);
      }
      bool c1 = false, c2 = false;
      std::vector<int> u1, u2;
      run_fixpoint(p1, assigns, c1, u1);
      run_fixpoint(p2, assigns, c2, u2);
      CHECK(c1 == c2 && (c1 || u1 == u2), "dense peel vs full mismatch at t=%d", t);
    }
  }
  printf("[PASS] U2 peeling==unpeeled exactness (5,000+1,000 trials): units=%d confl=%d "
         "(ge_runs peel=%llu vs full=%llu)\n",
         eq_units, eq_confl,
         (unsigned long long) xp_peel.stats().ge_runs,
         (unsigned long long) xp_full.stats().ge_runs);
}

static bool ref_dual_maj_filter_noshortcut(const Mask mA16[32], const Mask mA15[32],
                                           const Mask mA14[32], const Mask mA13[32], uint32_t ndk,
                                           Mask outA16[32], Mask outA15[32],
                                           Mask outA14[32], Mask outA13[32]) {
  auto maj1 = [](int a, int b, int c) { return (a & b) | (a & c) | (b & c); };
  auto ok_vx = [](Mask m, int v, int x) { return ((m >> (v + 2 * (v ^ x))) & 1u) != 0; };
  auto vx_s = [](int v, int x) -> Mask { return (Mask) (1u << (v + 2 * (v ^ x))); };
  uint8_t dm_mj[32] = {}, dm_a[32] = {}, F[33] = {};
  F[0] = (uint8_t) (1u << 4);
  for (int j = 0; j < 32; ++j) {
    uint8_t mj = 0, da = 0;
    for (int a16 = 0; a16 <= 1; ++a16) {
      if (!(mA16[j] & ROLE_MASK[0][a16])) continue;
      for (int a15 = 0; a15 <= 1; ++a15) for (int x15 = 0; x15 <= 1; ++x15) {
        if (!ok_vx(mA15[j], a15, x15)) continue;
        for (int a14 = 0; a14 <= 1; ++a14) for (int x14 = 0; x14 <= 1; ++x14) {
          if (!ok_vx(mA14[j], a14, x14)) continue;
          mj |= (uint8_t) (1u << (maj1(a16, a15 ^ x15, a14 ^ x14) - maj1(a16, a15, a14) + 1));
        }
      }
    }
    for (int a13 = 0; a13 <= 1; ++a13) for (int x13 = 0; x13 <= 1; ++x13)
      if (ok_vx(mA13[j], a13, x13)) da |= (uint8_t) (1u << ((a13 ^ x13) - a13 + 1));
    dm_mj[j] = mj; dm_a[j] = da;
    if (!mj || !da) return false;
    const int nk = (int) ((ndk >> j) & 1u);
    uint8_t nf = 0;
    for (int ci = 0; ci < 8; ++ci) if ((F[j] >> ci) & 1u)
      for (int jm = 0; jm < 3; ++jm) if ((mj >> jm) & 1u)
        for (int ja = 0; ja < 3; ++ja) if ((da >> ja) & 1u) {
          const int tot = (ci - 4) + (jm - 1) + nk - (ja - 1);
          if ((tot & 1) == 0) nf |= (uint8_t) (1u << ((tot >> 1) + 4));
        }
    if (!nf) return false;
    F[j + 1] = nf;
  }
  uint8_t B = F[32];
  for (int j = 31; j >= 0; --j) {
    const int nk = (int) ((ndk >> j) & 1u);
    uint8_t nb = 0, nmj = 0, nda = 0;
    for (int ci = 0; ci < 8; ++ci) if ((F[j] >> ci) & 1u)
      for (int jm = 0; jm < 3; ++jm) if ((dm_mj[j] >> jm) & 1u)
        for (int ja = 0; ja < 3; ++ja) if ((dm_a[j] >> ja) & 1u) {
          const int tot = (ci - 4) + (jm - 1) + nk - (ja - 1);
          if ((tot & 1) == 0 && ((B >> ((tot >> 1) + 4)) & 1u)) {
            nb |= (uint8_t) (1u << ci);
            nmj |= (uint8_t) (1u << jm);
            nda |= (uint8_t) (1u << ja);
          }
        }
    if (!nb) return false;
    B = nb;
    Mask n16 = 0, n15 = 0, n14 = 0, n13 = 0;
    for (int a16 = 0; a16 <= 1; ++a16) {
      if (!(mA16[j] & ROLE_MASK[0][a16])) continue;
      for (int a15 = 0; a15 <= 1; ++a15) for (int x15 = 0; x15 <= 1; ++x15) {
        if (!ok_vx(mA15[j], a15, x15)) continue;
        for (int a14 = 0; a14 <= 1; ++a14) for (int x14 = 0; x14 <= 1; ++x14) {
          if (!ok_vx(mA14[j], a14, x14)) continue;
          const int d = maj1(a16, a15 ^ x15, a14 ^ x14) - maj1(a16, a15, a14);
          if ((nmj >> (d + 1)) & 1u) {
            n16 |= (Mask) (mA16[j] & ROLE_MASK[0][a16]);
            n15 |= vx_s(a15, x15);
            n14 |= vx_s(a14, x14);
          }
        }
      }
    }
    for (int a13 = 0; a13 <= 1; ++a13) for (int x13 = 0; x13 <= 1; ++x13) {
      if (!ok_vx(mA13[j], a13, x13)) continue;
      if ((nda >> ((a13 ^ x13) - a13 + 1)) & 1u) n13 |= vx_s(a13, x13);
    }
    outA16[j] = (Mask) (mA16[j] & n16);
    outA15[j] = (Mask) (mA15[j] & n15);
    outA14[j] = (Mask) (mA14[j] & n14);
    outA13[j] = (Mask) (mA13[j] & n13);
  }
  return true;
}

static bool ref_dual_ch_filter_noshortcut(const Mask mE16[32], const Mask mE15[32],
                                          const Mask mE14[32], const Mask mA13[32],
                                          const Mask mE13[32],
                                          Mask outE16[32], Mask outE15[32],
                                          Mask outE14[32], Mask outA13[32], Mask outE13[32]) {
  auto ch1 = [](int e, int f, int g) { return (e & f) | ((e ^ 1) & g); };
  auto ok_vx = [](Mask m, int v, int x) { return ((m >> (v + 2 * (v ^ x))) & 1u) != 0; };
  auto vx_s = [](int v, int x) -> Mask { return (Mask) (1u << (v + 2 * (v ^ x))); };
  uint8_t dm_ch[32] = {}, dm_a[32] = {}, dm_e[32] = {}, F[33] = {};
  F[0] = (uint8_t) (1u << 4);
  for (int j = 0; j < 32; ++j) {
    uint8_t cm = 0, da = 0, de = 0;
    for (int e16 = 0; e16 <= 1; ++e16) {
      if (!(mE16[j] & ROLE_MASK[0][e16])) continue;
      for (int e15 = 0; e15 <= 1; ++e15) for (int x15 = 0; x15 <= 1; ++x15) {
        if (!ok_vx(mE15[j], e15, x15)) continue;
        for (int e14 = 0; e14 <= 1; ++e14) for (int x14 = 0; x14 <= 1; ++x14) {
          if (!ok_vx(mE14[j], e14, x14)) continue;
          cm |= (uint8_t) (1u << (ch1(e16, e15 ^ x15, e14 ^ x14) - ch1(e16, e15, e14) + 1));
        }
      }
    }
    for (int v = 0; v <= 1; ++v) for (int x = 0; x <= 1; ++x) {
      if (ok_vx(mA13[j], v, x)) da |= (uint8_t) (1u << ((v ^ x) - v + 1));
      if (ok_vx(mE13[j], v, x)) de |= (uint8_t) (1u << ((v ^ x) - v + 1));
    }
    dm_ch[j] = cm; dm_a[j] = da; dm_e[j] = de;
    if (!cm || !da || !de) return false;
    uint8_t nf = 0;
    for (int ci = 0; ci < 8; ++ci) if ((F[j] >> ci) & 1u)
      for (int jc = 0; jc < 3; ++jc) if ((cm >> jc) & 1u)
        for (int ja = 0; ja < 3; ++ja) if ((da >> ja) & 1u)
          for (int je = 0; je < 3; ++je) if ((de >> je) & 1u) {
            const int tot = (ci - 4) + (jc - 1) + (ja - 1) + (je - 1);
            if ((tot & 1) == 0) nf |= (uint8_t) (1u << ((tot >> 1) + 4));
          }
    if (!nf) return false;
    F[j + 1] = nf;
  }
  uint8_t B = F[32];
  for (int j = 31; j >= 0; --j) {
    uint8_t nb = 0, nch = 0, nda = 0, nde = 0;
    for (int ci = 0; ci < 8; ++ci) if ((F[j] >> ci) & 1u)
      for (int jc = 0; jc < 3; ++jc) if ((dm_ch[j] >> jc) & 1u)
        for (int ja = 0; ja < 3; ++ja) if ((dm_a[j] >> ja) & 1u)
          for (int je = 0; je < 3; ++je) if ((dm_e[j] >> je) & 1u) {
            const int tot = (ci - 4) + (jc - 1) + (ja - 1) + (je - 1);
            if ((tot & 1) == 0 && ((B >> ((tot >> 1) + 4)) & 1u)) {
              nb |= (uint8_t) (1u << ci);
              nch |= (uint8_t) (1u << jc);
              nda |= (uint8_t) (1u << ja);
              nde |= (uint8_t) (1u << je);
            }
          }
    if (!nb) return false;
    B = nb;
    Mask n16 = 0, n15 = 0, n14 = 0, nA = 0, nE = 0;
    for (int e16 = 0; e16 <= 1; ++e16) {
      if (!(mE16[j] & ROLE_MASK[0][e16])) continue;
      for (int e15 = 0; e15 <= 1; ++e15) for (int x15 = 0; x15 <= 1; ++x15) {
        if (!ok_vx(mE15[j], e15, x15)) continue;
        for (int e14 = 0; e14 <= 1; ++e14) for (int x14 = 0; x14 <= 1; ++x14) {
          if (!ok_vx(mE14[j], e14, x14)) continue;
          const int d = ch1(e16, e15 ^ x15, e14 ^ x14) - ch1(e16, e15, e14);
          if ((nch >> (d + 1)) & 1u) {
            n16 |= (Mask) (mE16[j] & ROLE_MASK[0][e16]);
            n15 |= vx_s(e15, x15);
            n14 |= vx_s(e14, x14);
          }
        }
      }
    }
    for (int v = 0; v <= 1; ++v) for (int x = 0; x <= 1; ++x) {
      if (ok_vx(mA13[j], v, x) && ((nda >> ((v ^ x) - v + 1)) & 1u)) nA |= vx_s(v, x);
      if (ok_vx(mE13[j], v, x) && ((nde >> ((v ^ x) - v + 1)) & 1u)) nE |= vx_s(v, x);
    }
    outE16[j] = (Mask) (mE16[j] & n16);
    outE15[j] = (Mask) (mE15[j] & n15);
    outE14[j] = (Mask) (mE14[j] & n14);
    outA13[j] = (Mask) (mA13[j] & nA);
    outE13[j] = (Mask) (mE13[j] & nE);
  }
  return true;
}

static void test_dual_fast_path_and_explain_dual() {
  // 1) Bit-exact comparison of fast-path dual_{maj,ch}_filter vs no-shortcut reference (5,000 random trials).
  SplitMix64 rng(690042);
  auto rand_mask = [&](int mode) -> Mask {
    if (mode == 0) return M_ALL;
    Mask m = 0;
    while (m == 0) {
      const int k = (int) rng.range(100);
      if (k < 35) m = M_ALL;
      else if (k < 70) m = ROLE_MASK[rng.range(3)][rng.next32() & 1u];
      else m = (Mask) (1u + rng.range(15u));
    }
    return m;
  };
  int maj_ok = 0, maj_infeas = 0, ch_ok = 0, ch_infeas = 0;
  for (int t = 0; t < 5000; ++t) {
    const int mode = (t % 10 == 0) ? 0 : 1;
    const uint32_t ndk = (t % 3 == 0) ? 0x80000000u : ((t % 3 == 1) ? 0x10000000u : rng.next32());
    Mask a16[32], a15[32], a14[32], a13[32], e16[32], e15[32], e14[32], e13[32];
    for (int j = 0; j < 32; ++j) {
      a16[j] = rand_mask(mode); a15[j] = rand_mask(mode);
      a14[j] = rand_mask(mode); a13[j] = rand_mask(mode);
      e16[j] = rand_mask(mode); e15[j] = rand_mask(mode);
      e14[j] = rand_mask(mode); e13[j] = rand_mask(mode);
    }
    Mask fo0[32], fo1[32], fo2[32], fo3[32], fo4[32];
    Mask ro0[32], ro1[32], ro2[32], ro3[32], ro4[32];
    const bool fm = R40ConeProp::dual_maj_filter(a16, a15, a14, a13, ndk, fo0, fo1, fo2, fo3);
    const bool rm = ref_dual_maj_filter_noshortcut(a16, a15, a14, a13, ndk, ro0, ro1, ro2, ro3);
    CHECK(fm == rm, "dual_maj_filter parity-skip bool mismatch at t=%d", t);
    if (fm && rm) {
      maj_ok++;
      for (int j = 0; j < 32; ++j) {
        CHECK(fo0[j] == ro0[j] && fo1[j] == ro1[j] && fo2[j] == ro2[j] && fo3[j] == ro3[j],
              "dual_maj_filter mask mismatch t=%d j=%d", t, j);
      }
    } else maj_infeas++;

    const bool fc = R40ConeProp::dual_ch_filter(e16, e15, e14, a13, e13, fo0, fo1, fo2, fo3, fo4);
    const bool rc = ref_dual_ch_filter_noshortcut(e16, e15, e14, a13, e13, ro0, ro1, ro2, ro3, ro4);
    CHECK(fc == rc, "dual_ch_filter parity-skip bool mismatch at t=%d", t);
    if (fc && rc) {
      ch_ok++;
      for (int j = 0; j < 32; ++j) {
        CHECK(fo0[j] == ro0[j] && fo1[j] == ro1[j] && fo2[j] == ro2[j] &&
              fo3[j] == ro3[j] && fo4[j] == ro4[j],
              "dual_ch_filter mask mismatch t=%d j=%d", t, j);
      }
    } else ch_infeas++;
  }

  // 2) Test explain_dual (window shrink + Fb cache + level-0 skip) + 3-bit dirty_mask_ splitting.
  int nv = 0;
  std::array<std::array<ConeBit, 32>, 7> A{}, E{};
  std::array<std::array<ConeBit, 32>, 3> W{};
  for (int off = 2; off <= 5; ++off) {
    for (int j = 0; j < 32; ++j) {
      A[(size_t) off][(size_t) j] = ConeBit{++nv, 0, 0, true};
      A[(size_t) off][(size_t) j].d = ++nv;
      E[(size_t) off][(size_t) j] = ConeBit{++nv, 0, 0, true};
      E[(size_t) off][(size_t) j].d = ++nv;
    }
  }
  R40ConeConfig cfg;
  cfg.sh = 0; cfg.b = 28; cfg.dk = 0xf0000000u; cfg.ndk = 0x10000000u;
  cfg.has_s17_closure = true; cfg.r1_s17_zero = false;
  cfg.enable_dual_r17 = true; cfg.minimize_reasons = true; cfg.selfcheck = true;
  R40ConeProp cp;
  CHECK(cp.init_vx(cfg, nv, A, E, W, ConeBit{}), "dual explain init");

  // Verify 3-bit dirty_mask_ split: clear initial dirty, touch only A[14] -> 1 dual_eval (maj only).
  std::vector<R3PropEvent> evs;
  cp.propagate(evs);
  CHECK(!cp.has_work(), "cone has_work must be false after idle propagate");
  const uint64_t ev0 = cp.stats().dual_evals;
  cp.notify_assignment(-A[3][0].d);
  CHECK(cp.has_work(), "has_work must be true after A[14] assign");
  cp.propagate(evs);
  CHECK(cp.stats().dual_evals == ev0 + 1u, "A[14]-only assign must run 1 dual eval (maj), got %llu",
        (unsigned long long) (cp.stats().dual_evals - ev0));
  cp.notify_assignment(-E[3][0].d);
  cp.propagate(evs);
  CHECK(cp.stats().dual_evals == ev0 + 2u, "E[14]-only assign must run 1 dual eval (ch), got %llu",
        (unsigned long long) (cp.stats().dual_evals - ev0));

  auto clause_infeas_by_ref = [&](bool is_ch, const std::vector<int> &cl) -> bool {
    Mask w[5][32];
    for (int s = 0; s < 5; ++s) for (int j = 0; j < 32; ++j) w[s][j] = M_ALL;
    std::vector<int8_t> fix((size_t) nv + 1u, 0);
    for (int l : cl) fix[(size_t) std::abs(l)] = (l > 0) ? -1 : 1; // falsify every literal in clause
    auto load = [&](int slot, int j, const ConeBit &cb) {
      if (fix[(size_t) cb.f]) w[slot][j] &= ROLE_MASK[0][fix[(size_t) cb.f] > 0];
      if (fix[(size_t) cb.d]) w[slot][j] &= ROLE_MASK[2][fix[(size_t) cb.d] > 0];
    };
    for (int j = 0; j < 32; ++j) {
      if (!is_ch) {
        load(0, j, A[5][(size_t) j]); load(1, j, A[4][(size_t) j]);
        load(2, j, A[3][(size_t) j]); load(3, j, A[2][(size_t) j]);
      } else {
        load(0, j, E[5][(size_t) j]); load(1, j, E[4][(size_t) j]);
        load(2, j, E[3][(size_t) j]); load(3, j, A[2][(size_t) j]); load(4, j, E[2][(size_t) j]);
      }
    }
    Mask t0[32], t1[32], t2[32], t3[32], t4[32];
    if (!is_ch) return !ref_dual_maj_filter_noshortcut(w[0], w[1], w[2], w[3], cfg.ndk, t0, t1, t2, t3);
    return !ref_dual_ch_filter_noshortcut(w[0], w[1], w[2], w[3], w[4], t0, t1, t2, t3, t4);
  };

  int checked_maj_reasons = 0, checked_ch_reasons = 0, checked_confl_reasons = 0;
  for (int t = 0; t < 1000; ++t) {
    cp.reset_assignments();
    std::vector<int8_t> val((size_t) nv + 1u, 0);
    std::vector<uint32_t> st((size_t) nv + 1u, 0);
    uint32_t cs = 0;
    const uint32_t AL16 = rng.next32(), A15L = rng.next32(), A14L = rng.next32();
    const uint32_t EL16 = rng.next32(), E15L = rng.next32(), E14L = rng.next32();
    const uint32_t xA15 = (rng.range(2) ? 0x10000000u : 0u), xA14 = 0x22140240u;
    const uint32_t xE15 = 0x00082200u, xE14 = 0x20040200u;
    const uint32_t dA13 = maj32(AL16, A15L ^ xA15, A14L ^ xA14) - maj32(AL16, A15L, A14L) + cfg.ndk;
    const uint32_t dCh = ch32(EL16, E15L ^ xE15, E14L ^ xE14) - ch32(EL16, E15L, E14L);
    const uint32_t dE13 = 0u - dA13 - dCh;
    const uint32_t A13L = rng.next32(), E13L = rng.next32();
    const uint32_t xA13 = A13L ^ (A13L + dA13), xE13 = E13L ^ (E13L + dE13);
    const bool corrupt = (t % 5 == 0);
    const uint32_t xA13_use = corrupt ? (xA13 ^ (1u << rng.range(32))) : xA13;

    auto assign_w = [&](const std::array<ConeBit, 32> &w, uint32_t v, uint32_t x, int open_pct) {
      for (int j = 0; j < 32; ++j) {
        if ((int) rng.range(100) >= open_pct) {
          const int8_t sv = ((v >> j) & 1u) ? 1 : -1;
          cp.notify_assignment(sv * w[(size_t) j].f);
          val[(size_t) w[(size_t) j].f] = sv;
          st[(size_t) w[(size_t) j].f] = ++cs;
        }
        if ((int) rng.range(100) >= open_pct) {
          const int8_t sx = ((x >> j) & 1u) ? 1 : -1;
          cp.notify_assignment(sx * w[(size_t) j].d);
          val[(size_t) w[(size_t) j].d] = sx;
          st[(size_t) w[(size_t) j].d] = ++cs;
        }
      }
    };
    // Put half the setup at level 0 and half at level 1 to exercise lvl0_lim skipping!
    assign_w(A[5], AL16, 0u, 0);
    assign_w(E[5], EL16, 0u, 0);
    cp.notify_new_decision_level();
    assign_w(A[4], A15L, xA15, 0);
    assign_w(A[3], A14L, xA14, 0);
    assign_w(E[4], E15L, xE15, 0);
    assign_w(E[3], E14L, xE14, 0);
    const int op = corrupt ? 0 : 25;
    assign_w(A[2], A13L, xA13_use, op);
    assign_w(E[2], E13L, xE13, op);

    evs.clear();
    if (!cp.propagate(evs)) continue;
    for (const auto &e : evs) {
      if (e.is_conflict) {
        CHECK(clause_is_falsified(e.clause, val), "explain_dual confl not falsified t=%d", t);
        CHECK(clause_infeas_by_ref(false, e.clause) || clause_infeas_by_ref(true, e.clause),
              "explain_dual confl rejected by ref filter t=%d", t);
        checked_confl_reasons++;
        break;
      }
      const int uv = std::abs(e.lit);
      const int8_t us = e.lit > 0 ? 1 : -1;
      if (val[(size_t) uv] == us) continue;
      if (val[(size_t) uv] == -us) {
        cp.commit_clash(e.lit, e.tag);
        std::vector<int> reason;
        CHECK(cp.explain(e.lit, reason, false), "explain_dual clash failed t=%d", t);
        CHECK(clause_is_falsified(reason, val), "explain_dual clash not falsified t=%d", t);
        CHECK(clause_infeas_by_ref(false, reason) || clause_infeas_by_ref(true, reason),
              "explain_dual clash rejected by ref filter t=%d", t);
        checked_confl_reasons++;
        break;
      }
      cp.commit_unit(e.lit, e.tag);
      cp.notify_assignment(e.lit);
      val[(size_t) uv] = us;
      st[(size_t) uv] = ++cs;
      std::vector<int> reason;
      CHECK(cp.explain(e.lit, reason, false), "explain_dual unit failed t=%d", t);
      CHECK(unit_reason_is_exact(reason, e.lit, val, st, st[(size_t) uv]),
            "explain_dual unit trail-order fail t=%d", t);
      const bool rm = clause_infeas_by_ref(false, reason);
      const bool rc = clause_infeas_by_ref(true, reason);
      CHECK(rm || rc, "explain_dual unit reason NOT entailed by ref filter t=%d", t);
      if (rm) checked_maj_reasons++;
      else checked_ch_reasons++;
    }
  }
  printf("[PASS] U3 dual parity-skip==ref (5,000 trials: maj=%d/%d ch=%d/%d) + "
         "explain_dual/3-bit dirty_mask_ (maj_r=%d ch_r=%d confl_r=%d)\n",
         maj_ok, maj_infeas, ch_ok, ch_infeas,
         checked_maj_reasons, checked_ch_reasons, checked_confl_reasons);
}

static void test_v5_l2_general_b_and_mod_sigma() {
  // 1) General single-bit kick b in {0, 1, 4, 5, 6, 28, 30}: verify sub-b zero prefix,
  //    kick-bit b 4-case parity lock (RK_GEN_A13_B), E13 parity, A12/E12/A11/E11/Gate1, and explain()!
  auto rotr = [](uint32_t x, int r) { return (x >> r) | (x << (32 - r)); };
  auto s0f = [&](uint32_t x) { return rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3); };
  auto s1f = [&](uint32_t x) { return rotr(x, 17) ^ rotr(x, 19) ^ (x >> 10); };

  const int bs[] = {0, 1, 4, 5, 6, 28, 30};
  int gen_props_tot = 0, gen_confl_tot = 0;
  for (int b : bs) {
    for (int sgn_i = 0; sgn_i < 2; ++sgn_i) {
      const uint32_t dk = sgn_i ? (uint32_t) (0u - (1u << b)) : (1u << b);
      const uint32_t ndk = (uint32_t) (0u - dk);
      std::array<std::array<ConeBit, 32>, 7> A{}, E{};
      std::array<std::array<ConeBit, 32>, 3> W{};
      int nv = 0;
      auto mk_vx = [&]() {
        ConeBit cb; cb.f = ++nv; cb.d = ++nv; cb.is_vx = true; return cb;
      };
      for (int off = 0; off < 7; ++off)
        for (int j = 0; j < 32; ++j) {
          A[(size_t) off][(size_t) j] = mk_vx();
          E[(size_t) off][(size_t) j] = mk_vx();
        }
      for (int off = 0; off < 3; ++off)
        for (int j = 0; j < 32; ++j) W[(size_t) off][(size_t) j] = mk_vx();

      R40ConeConfig cfg;
      cfg.sh = 0; cfg.b = b; cfg.dk = dk; cfg.ndk = ndk;
      cfg.has_s17_closure = true; cfg.r1_s17_zero = true;
      cfg.enable_dual_r17 = false; cfg.selfcheck = true;
      R40ConeProp cp;
      CHECK(cp.init_vx(cfg, nv, A, E, W), "V5-L2 init_vx failed b=%d", b);
      CHECK(cp.s0_shadow_mask() != 0u && cp.s1_shadow_mask() != 0u, "shadow mask zero b=%d", b);

      // Sub-b zero prefix + all 4 cases of (x15[b], x14[b]) at kick bit b!
      for (int cs = 0; cs < 4; ++cs) {
        const int x15 = cs & 1, x14 = (cs >> 1) & 1;
        cp.reset_assignments();
        std::vector<int8_t> val((size_t) nv + 1u, 0);
        std::vector<uint32_t> st((size_t) nv + 1u, 0);
        uint32_t cs_st = 0;
        auto assign = [&](int lit) {
          const int v = std::abs(lit);
          const int8_t s = lit > 0 ? 1 : -1;
          CHECK(val[(size_t) v] == 0, "double assign b=%d cs=%d", b, cs);
          val[(size_t) v] = s;
          st[(size_t) v] = ++cs_st;
          cp.notify_assignment(lit);
        };
        for (int j = 0; j < b; ++j) {
          assign(-A[4][(size_t) j].d);
          assign(-A[3][(size_t) j].d);
        }
        assign(x15 ? A[4][(size_t) b].d : -A[4][(size_t) b].d);
        assign(x14 ? A[3][(size_t) b].d : -A[3][(size_t) b].d);
        const int v16 = (b + cs) & 1;
        const int v15 = ((b >> 1) + cs) & 1;
        const int v14 = ((b + 1) ^ cs) & 1;
        assign(v16 ? A[5][(size_t) b].f : -A[5][(size_t) b].f);
        assign(v15 ? A[4][(size_t) b].f : -A[4][(size_t) b].f);
        assign(v14 ? A[3][(size_t) b].f : -A[3][(size_t) b].f);
        const int xmaj = (int) (maj32((uint32_t) v16, (uint32_t) (v15 ^ x15), (uint32_t) (v14 ^ x14)) ^
                                maj32((uint32_t) v16, (uint32_t) v15, (uint32_t) v14));
        const int want_x13 = xmaj ^ 1;
        std::vector<R3PropEvent> evs;
        CHECK(cp.propagate(evs), "V5-L2 expected props b=%d cs=%d", b, cs);
        bool saw_b = false;
        int sub_z = 0;
        for (const auto &ev : evs) {
          CHECK(!ev.is_conflict, "V5-L2 unexpected conflict b=%d cs=%d", b, cs);
          cp.commit_unit(ev.lit, ev.tag);
          std::vector<int> reason;
          CHECK(cp.explain(ev.lit, reason, false), "V5-L2 explain failed b=%d cs=%d", b, cs);
          CHECK(unit_reason_is_exact(reason, ev.lit, val, st, UINT32_MAX),
                "V5-L2 reason trail fail b=%d cs=%d", b, cs);
          if (ev.lit == (want_x13 ? A[2][(size_t) b].d : -A[2][(size_t) b].d)) saw_b = true;
          for (int j = 0; j < b; ++j)
            if (ev.lit == -A[2][(size_t) j].d) sub_z++;
          gen_props_tot++;
        }
        CHECK(saw_b, "V5-L2 missed RK_GEN_A13_B b=%d cs=%d", b, cs);
        CHECK(sub_z == b, "V5-L2 missed sub-b zero prefix b=%d got=%d", b, sub_z);

        // Flip expected x13[b] -> MUST trigger exact conflict!
        cp.notify_new_decision_level();
        assign(want_x13 ? -A[2][(size_t) b].d : A[2][(size_t) b].d);
        evs.clear();
        CHECK(cp.propagate(evs), "V5-L2 expected conflict b=%d cs=%d", b, cs);
        bool saw_cf = false;
        for (const auto &ev : evs) {
          if (ev.is_conflict) {
            CHECK(clause_is_falsified(ev.clause, val), "V5-L2 conflict not falsified");
            saw_cf = true; gen_confl_tot++; break;
          }
          const int uv = std::abs(ev.lit);
          const int8_t us = ev.lit > 0 ? 1 : -1;
          if (val[(size_t) uv] == -us) {
            cp.commit_clash(ev.lit, ev.tag);
            std::vector<int> reason;
            CHECK(cp.explain(ev.lit, reason, false) && clause_is_falsified(reason, val),
                  "V5-L2 clash reason invalid");
            saw_cf = true; gen_confl_tot++; break;
          }
        }
        CHECK(saw_cf, "V5-L2 failed to catch flipped x13[b] b=%d cs=%d", b, cs);
      }
    }
  }

  // 2) c q_mod_sigma exactness & fuzz: verify against true 32-bit SHA-256 s0/s1 across
  //    dW = ±2^b, b in {0, 1, 4, 5, 6, 28, 30, 31}, including dS = +2*dk (sign-doubling!) and dS = 0!
  SplitMix64 rng(0x42696942ULL);
  int ms_props = 0, ms_confl = 0, ms_sat = 0;
  for (int trial = 0; trial < 200; ++trial) {
    const bool is_s1 = (trial & 1) != 0;
    const int b = (trial < 16) ? (trial / 2 * 4 % 32) : (int) (rng.next32() % 32u);
    const int sgn = ((trial >> 1) & 1) ? -1 : 1;
    const uint32_t dW = (sgn > 0) ? (1u << b) : (uint32_t) (0u - (1u << b));
    const uint32_t wL = rng.next32();
    const uint32_t wR = wL + dW;
    const uint32_t dS = (is_s1 ? s1f(wR) : s0f(wR)) - (is_s1 ? s1f(wL) : s0f(wL));

    std::array<ConeBit, 32> Wb{};
    int nv = 0;
    for (int j = 0; j < 32; ++j) { Wb[(size_t) j] = ConeBit{++nv, 0, 0, true}; Wb[(size_t) j].d = ++nv; }
    R40ConeProp cp;
    std::string err;
    CHECK(cp.add_mod_sigma(is_s1, Wb, dW, dS, err), "add_mod_sigma failed: %s", err.c_str());

    // Valid witness (wL, wL^wR) must NEVER conflict!
    std::vector<int8_t> val((size_t) nv + 1u, 0);
    std::vector<uint32_t> st((size_t) nv + 1u, 0);
    uint32_t cs = 0;
    std::vector<int> lits;
    for (int j = 0; j < 32; ++j) {
      lits.push_back((((wL >> j) & 1u) ? 1 : -1) * Wb[(size_t) j].f);
      lits.push_back(((((wL ^ wR) >> j) & 1u) ? 1 : -1) * Wb[(size_t) j].d);
    }
    // Shuffle assignment order to exercise partial unit propagation & parity forcing.
    for (size_t i = lits.size(); i > 1; --i) std::swap(lits[i - 1], lits[rng.next32() % i]);
    for (size_t i = 0; i < lits.size(); ++i) {
      const int lit = lits[i];
      val[(size_t) std::abs(lit)] = lit > 0 ? 1 : -1;
      st[(size_t) std::abs(lit)] = ++cs;
      cp.notify_assignment(lit);
      std::vector<R3PropEvent> evs;
      if (cp.propagate(evs)) {
        for (const auto &ev : evs) {
          CHECK(!ev.is_conflict, "mod_sigma false conflict trial=%d b=%d s1=%d", trial, b, (int) is_s1);
          const int uv = std::abs(ev.lit);
          const int8_t us = ev.lit > 0 ? 1 : -1;
          const int wbit = (uv - 1) >> 1;
          const bool is_x = ((uv - 1) & 1) != 0;
          const int truth = (int) (((is_x ? (wL ^ wR) : wL) >> wbit) & 1u);
          CHECK((us > 0) == (truth != 0), "mod_sigma WRONG unit trial=%d b=%d bit=%d is_x=%d",
                trial, b, wbit, (int) is_x);
          if (val[(size_t) uv] == 0) {
            cp.commit_unit(ev.lit, ev.tag);
            std::vector<int> reason;
            CHECK(cp.explain(ev.lit, reason, false), "mod_sigma explain failed");
            CHECK(unit_reason_is_exact(reason, ev.lit, val, st, UINT32_MAX),
                  "mod_sigma reason trail fail");
            ms_props++;
          }
        }
      }
    }
    ms_sat++;

    // Mutant test: flip target dS by +2 (keeping parity even) or +1 -> witness must conflict!
    const uint32_t dS_bad = dS + ((trial & 2) ? 1u : 2u);
    R40ConeProp cp_bad;
    CHECK(cp_bad.add_mod_sigma(is_s1, Wb, dW, dS_bad, err), "add_mod_sigma bad failed");
    std::vector<R3PropEvent> evs;
    if (cp_bad.has_root_unsat()) {
      CHECK(cp_bad.propagate(evs) && !evs.empty() && evs[0].is_conflict && evs[0].clause.empty(),
            "mod_sigma root unsat failed");
      ms_confl++;
    } else {
      for (int lit : lits) cp_bad.notify_assignment(lit);
      bool saw_cf = false;
      if (cp_bad.propagate(evs)) {
        for (const auto &ev : evs) {
          if (ev.is_conflict) {
            CHECK(clause_is_falsified(ev.clause, val), "mod_sigma bad conflict not falsified");
            saw_cf = true; break;
          }
          const int uv = std::abs(ev.lit);
          const int8_t us = ev.lit > 0 ? 1 : -1;
          if (val[(size_t) uv] == -us) {
            cp_bad.commit_clash(ev.lit, ev.tag);
            std::vector<int> reason;
            CHECK(cp_bad.explain(ev.lit, reason, false) && clause_is_falsified(reason, val),
                  "mod_sigma bad clash not falsified");
            saw_cf = true; break;
          }
        }
      }
      CHECK(saw_cf, "mod_sigma failed to catch mutant dS_bad trial=%d b=%d", trial, b);
      ms_confl++;
    }
  }
  printf("[PASS] V5-L2 general-b (0,1,4,5,6,28,30): props=%d confl=%d | mod_sigma: sat=%d props=%d confl=%d\n",
         gen_props_tot, gen_confl_tot, ms_sat, ms_props, ms_confl);

  // 2b) Synthetic aliased-tap W16 regression (W16[0]==W16[11], W16[7]==W16[24],
  //     W16[13]==W16[17], all x[j!=28]=0) for BOTH positive (+2^28, 'n'=(0,1)) and negative
  //     (-2^28, 'u'=(1,0)) dW, plus multi-rule DM_MOD_SIGMA draining without stalling rule 1.
  {
    auto make_aliased_w16 = [&](bool neg_dw, int &v0, int &v7, int &v13) {
      std::array<ConeBit, 32> Wb{};
      int nv = 0;
      for (int j = 0; j < 32; ++j) {
        if (j == 28) {
          // 'u'=(1,0) -> f=-2,d=-2 (dW=-2^28); 'n'=(0,1) -> f=-1,d=-2 (dW=+2^28)
          Wb[(size_t) j] = ConeBit{neg_dw ? -2 : -1, 0, -2, true};
        } else if (j == 11) {
          Wb[(size_t) j] = Wb[0];
        } else if (j == 24) {
          Wb[(size_t) j] = Wb[7];
        } else if (j == 17) {
          Wb[(size_t) j] = Wb[13];
        } else {
          Wb[(size_t) j] = ConeBit{++nv, 0, -1, true};
        }
      }
      v0 = Wb[0].f;
      v7 = Wb[7].f;
      v13 = Wb[13].f;
      return Wb;
    };

    std::string err;
    for (int neg = 0; neg <= 1; ++neg) {
      const bool neg_dw = (neg != 0);
      int v0 = 0, v7 = 0, v13 = 0;
      const auto Wb = make_aliased_w16(neg_dw, v0, v7, v13);
      const uint32_t ok_dw = neg_dw ? 0xf0000000u : 0x10000000u;
      const uint32_t ok_ds = neg_dw ? 0xfddffc00u : 0x02200400u;
      const uint32_t bad_dw = neg_dw ? 0x10000000u : 0xf0000000u;
      const uint32_t bad_ds = neg_dw ? 0x02200400u : 0xfddffc00u;

      // Matching (R - L) sign: MUST be SAT for all 8 combos of (v0, v7, v13).
      for (int m = 0; m < 8; ++m) {
        R40ConeProp cp_ok;
        CHECK(cp_ok.add_mod_sigma(false, Wb, ok_dw, ok_ds, err), "aliased ok add_mod_sigma: %s", err.c_str());
        cp_ok.notify_assignment((m & 1) ? v0 : -v0);
        cp_ok.notify_assignment((m & 2) ? v7 : -v7);
        cp_ok.notify_assignment((m & 4) ? v13 : -v13);
        std::vector<R3PropEvent> evs;
        if (cp_ok.propagate(evs)) {
          for (const auto &ev : evs)
            CHECK(!ev.is_conflict, "aliased W16 false UNSAT neg_dw=%d m=%d", neg, m);
        }
      }

      // Opposite (L - R) sign against fixed W16[28]: MUST be root UNSAT with empty conflict clause!
      R40ConeProp cp_opp;
      CHECK(cp_opp.add_mod_sigma(false, Wb, bad_dw, bad_ds, err), "aliased opp add_mod_sigma: %s", err.c_str());
      std::vector<R3PropEvent> evs;
      CHECK(cp_opp.propagate(evs) && !evs.empty() && evs[0].is_conflict && evs[0].clause.empty(),
            "aliased W16 opposite-sign failed to emit root UNSAT neg_dw=%d", neg);

      // Right dW, negated target_dS: conflicts as soon as any aliased tap pair is assigned (v^v^v28 != req).
      R40ConeProp cp_ds;
      CHECK(cp_ds.add_mod_sigma(false, Wb, ok_dw, bad_ds, err), "aliased bad_ds add_mod_sigma: %s", err.c_str());
      cp_ds.notify_assignment(v13);
      evs.clear();
      CHECK(cp_ds.propagate(evs) && !evs.empty() && evs[0].is_conflict,
            "aliased W16 negated-dS failed to conflict on v13=1 neg_dw=%d", neg);
    }

    // Two mod_sigma rules: rule 0 returns early on a unit; rule 1 MUST still fire on the next propagate().
    int nv = 0;
    auto mk_w = [&]() {
      std::array<ConeBit, 32> w{};
      for (int j = 0; j < 32; ++j) { w[(size_t) j] = ConeBit{++nv, 0, 0, true}; w[(size_t) j].d = ++nv; }
      return w;
    };
    const auto W0 = mk_w();
    const auto W1 = mk_w();
    R40ConeProp cp_multi;
    CHECK(cp_multi.add_mod_sigma(false, W0, 0x10000000u, 0x02200400u, err) &&
          cp_multi.add_mod_sigma(false, W1, 0x10000000u, 0x02200400u, err),
          "multi mod_sigma add failed: %s", err.c_str());
    cp_multi.notify_assignment(W0[28].d);
    cp_multi.notify_assignment(-W0[29].d);
    cp_multi.notify_assignment(W1[28].d);
    cp_multi.notify_assignment(-W1[29].d);
    std::vector<R3PropEvent> evs1, evs2;
    CHECK(cp_multi.propagate(evs1), "multi mod_sigma rule 0 failed to fire");
    bool saw_w0 = false, saw_w1 = false;
    for (const auto &ev : evs1) if (!ev.is_conflict && ev.lit == -W0[28].f) saw_w0 = true;
    CHECK(saw_w0, "multi mod_sigma rule 0 did not emit -W0[28].f");
    CHECK(cp_multi.has_work(), "multi mod_sigma dropped DM_MOD_SIGMA before rule 1 ran");
    CHECK(cp_multi.propagate(evs2), "multi mod_sigma rule 1 failed to fire on second propagate");
    for (const auto &ev : evs2) if (!ev.is_conflict && ev.lit == -W1[28].f) saw_w1 = true;
    CHECK(saw_w1, "multi mod_sigma rule 1 did not emit -W1[28].f");
    printf("[PASS] V5-L2 aliased-tap W16 (+2^28/-2^28) + multi-rule DM_MOD_SIGMA regression\n");
  }

  // 3) DM_CONE wakeup gating test:
  //    (a) has_s17_closure=true, b=28: irrelevant v-bits & incomplete prereqs keep has_work()==false & evals==0;
  //        assigning A15[b] last wakes DM_CONE and fires RK_GEN_A13_B.
  //    (b) has_s17_closure=false, b=28: A15[b]/A14[b] alone stay gated until S17 closure bits finish.
  {
    std::array<std::array<ConeBit, 32>, 7> A{}, E{};
    std::array<std::array<ConeBit, 32>, 3> W{};
    int nv = 0;
    auto mk_vx = [&]() { ConeBit cb; cb.f = ++nv; cb.d = ++nv; cb.is_vx = true; return cb; };
    for (int off = 0; off < 7; ++off)
      for (int j = 0; j < 32; ++j) { A[(size_t) off][(size_t) j] = mk_vx(); E[(size_t) off][(size_t) j] = mk_vx(); }
    for (int off = 0; off < 3; ++off)
      for (int j = 0; j < 32; ++j) W[(size_t) off][(size_t) j] = mk_vx();

    R40ConeConfig cfg;
    cfg.sh = 0; cfg.b = 28; cfg.dk = 0x10000000u; cfg.ndk = 0xf0000000u;
    cfg.has_s17_closure = true; cfg.r1_s17_zero = true; cfg.enable_dual_r17 = false; cfg.selfcheck = true;
    R40ConeProp cp;
    CHECK(cp.init_vx(cfg, nv, A, E, W), "DM_CONE gate init (s17=1)");
    std::vector<R3PropEvent> evs;
    cp.propagate(evs);
    CHECK(cp.stats().evals == 0u, "DM_CONE gate must skip idle root eval, got %llu",
          (unsigned long long) cp.stats().evals);
    // Irrelevant v-bits and A14[3]=1 (killing sub-b prefix) must keep DM_CONE asleep.
    cp.notify_assignment(A[0][5].f);
    cp.notify_assignment(A[1][12].f);
    cp.notify_assignment(A[5][10].d);
    cp.notify_assignment(A[3][3].d);
    cp.notify_assignment(-A[3][28].d);
    CHECK(!cp.has_work(), "DM_CONE gate stayed awake without A15[28] or E15[0]");
    cp.propagate(evs);
    CHECK(cp.stats().evals == 0u, "DM_CONE gate bumped evals on gated assign");
    // Now assign sub-b=0 for j<28 and assign A15[28]=0 LAST -> must wake and emit xA13[28]=1.
    cp.reset_assignments();
    cp.propagate(evs);
    // Assign A13[0..27]=0 and A12[0..25]=0 before A15/A14 so Rule 1/4 are already satisfied;
    // then every step stays gated until A15[28] arrives last (waking RK_GEN_A13_B).
    for (int j = 0; j < 28; ++j) cp.notify_assignment(-A[2][(size_t) j].d);
    for (int j = 0; j < 26; ++j) cp.notify_assignment(-A[1][(size_t) j].d);
    for (int j = 0; j < 28; ++j) {
      cp.notify_assignment(-A[4][(size_t) j].d);
      cp.notify_assignment(-A[3][(size_t) j].d);
    }
    cp.notify_assignment(-A[3][28].d);
    CHECK(!cp.has_work(), "DM_CONE gate woke before A15[28] assigned");
    cp.notify_assignment(-A[4][28].d);
    CHECK(cp.has_work(), "DM_CONE gate failed to wake when A15[28] assigned last");
    CHECK(cp.propagate(evs), "DM_CONE gate missed RK_GEN_A13_B propagation");
    bool saw_a13_28 = false;
    for (const auto &ev : evs)
      if (!ev.is_conflict && ev.lit == A[2][28].d) saw_a13_28 = true;
    CHECK(saw_a13_28, "DM_CONE gate did not emit xA13[28]=1");

    // (b) has_s17_closure=false: without S17 closure bits, A15[28]/A14[28] stay gated.
    cfg.has_s17_closure = false;
    CHECK(cp.init_vx(cfg, nv, A, E, W), "DM_CONE gate init (s17=0)");
    evs.clear();
    cp.propagate(evs);
    CHECK(cp.stats().evals == 0u, "DM_CONE gate s17=0 root eval not skipped");
    for (int j = 0; j < 28; ++j) {
      cp.notify_assignment(-A[4][(size_t) j].d);
      cp.notify_assignment(-A[3][(size_t) j].d);
      cp.notify_assignment(-A[2][(size_t) j].d);
    }
    cp.notify_assignment(-A[3][28].d);
    cp.notify_assignment(-A[4][28].d);
    CHECK(!cp.has_work(), "DM_CONE gate woke without S17 closure when has_s17_closure=false");
    for (int j = 0; j < 32; ++j) {
      cp.notify_assignment(-A[5][(size_t) j].d);
      cp.notify_assignment(-E[5][(size_t) j].d);
      cp.notify_assignment(j == 28 ? A[6][(size_t) j].d : -A[6][(size_t) j].d);
      cp.notify_assignment(-E[6][(size_t) j].d);
      cp.notify_assignment(-W[2][(size_t) j].d);
    }
    CHECK(cp.has_work(), "DM_CONE gate failed to wake once S17 closure completed");
    CHECK(cp.propagate(evs), "DM_CONE gate missed prop after S17 closure completed");
    saw_a13_28 = false;
    for (const auto &ev : evs)
      if (!ev.is_conflict && ev.lit == A[2][28].d) saw_a13_28 = true;
    CHECK(saw_a13_28, "DM_CONE gate (s17=0) did not emit xA13[28]=1");
    printf("[PASS] V5-L2 DM_CONE wakeup gating (s17=1 & s17=0 exact wakeup, 0 wasted evals)\n");
  }

  // 4) P0-1 & P0-2 soundness regressions:
  //    (a) RK_GEN_E12_PAR carry counterexample: w16[0]=1, xE15[6]=1 (p=0 at j=0, carry=-1 into j=1!)
  //        with xE12[0]=0, xE12[1]=1 MUST NOT conflict or assert xE12[1]=0.
  //    (b) RK_GEN_E11_PAR / RK_GEN_GATE1_CH15 carry counterexample: w15[0]=1, xE14[6]=1
  //        with xE11[0]=0, xE12[1]=1, vE14[1]=0, xE11[1]=0 MUST NOT falsely conflict at j=1.
  //    (c) RK_GEN_A12_PAR / RK_GEN_A11_PAR two-active-taps: xA15[2]=1, xA15[13]=1, xA15[22]=0
  //        with xA12[0]=0 MUST NOT crash explain() at j=1!
  //    (d) P0-2 certify_s17_closure: non-unified A16 (base=0xF) MUST keep has_s17_closure == false!
  {
    std::array<std::array<ConeBit, 32>, 7> A{}, E{};
    std::array<std::array<ConeBit, 32>, 3> W{};
    int nv = 0;
    auto mk_vx = [&]() { ConeBit cb; cb.f = ++nv; cb.d = ++nv; cb.is_vx = true; return cb; };
    for (int off = 0; off < 7; ++off)
      for (int j = 0; j < 32; ++j) { A[(size_t) off][(size_t) j] = mk_vx(); E[(size_t) off][(size_t) j] = mk_vx(); }
    for (int off = 0; off < 3; ++off)
      for (int j = 0; j < 32; ++j) W[(size_t) off][(size_t) j] = mk_vx();

    R40ConeConfig cfg;
    cfg.sh = 0; cfg.b = 28; cfg.dk = 0x10000000u; cfg.ndk = 0xf0000000u;
    cfg.has_s17_closure = true; cfg.r1_s17_zero = true; cfg.enable_dual_r17 = false; cfg.selfcheck = true;
    R40ConeProp cp;
    CHECK(cp.init_vx(cfg, nv, A, E, W), "P0-1 regression init_vx");

    // (a) E12 carry counterexample: w16[0]=1, xE15[6]=1 => dW16+dS1(E15)=+2 => xE12[0]=0, xE12[1]=1 valid!
    for (int j = 0; j <= 1; ++j) {
      cp.notify_assignment(-A[1][(size_t) j].d);
      cp.notify_assignment(-E[4][(size_t) j].d);
      cp.notify_assignment(-E[3][(size_t) j].d);
      cp.notify_assignment(-E[2][(size_t) j].d);
    }
    cp.notify_assignment(W[1][0].d);   // w16[0] = 1
    cp.notify_assignment(-W[1][1].d);  // w16[1] = 0
    cp.notify_assignment(E[4][6].d);   // S1 tap0 for j=0 is 1
    cp.notify_assignment(-E[4][11].d);
    cp.notify_assignment(-E[4][25].d);
    cp.notify_assignment(-E[4][7].d);  // S1 taps for j=1 all 0
    cp.notify_assignment(-E[4][12].d);
    cp.notify_assignment(-E[4][26].d);
    cp.notify_assignment(-E[1][0].d);  // xE12[0] = 0
    cp.notify_assignment(E[1][1].d);   // xE12[1] = 1 (valid via carry!)
    std::vector<R3PropEvent> evs;
    cp.propagate(evs);
    for (const auto &ev : evs) {
      CHECK(!ev.is_conflict, "P0-1a false conflict on E12 carry counterexample!");
      CHECK(ev.lit != -E[1][1].d, "P0-1a unsound unit -xE12[1] on E12 carry counterexample!");
    }

    // (b) E11/Gate1 carry counterexample: w15[0]=1, xE14[6]=1 => carry into j=1; xE12[1]=1, vE14[1]=0, xE11[1]=0 valid!
    cp.reset_assignments();
    for (int j = 0; j <= 1; ++j) {
      cp.notify_assignment(-E[4][(size_t) j].d);
      cp.notify_assignment(-A[0][(size_t) j].d);
      cp.notify_assignment(-E[3][(size_t) j].d);
      cp.notify_assignment(-E[2][(size_t) j].d);
    }
    cp.notify_assignment(W[0][0].d);   // w15[0] = 1
    cp.notify_assignment(-W[0][1].d);  // w15[1] = 0
    cp.notify_assignment(E[3][6].d);   // S1(E14) tap0 for j=0 is 1
    cp.notify_assignment(-E[3][11].d);
    cp.notify_assignment(-E[3][25].d);
    cp.notify_assignment(-E[3][7].d);  // S1(E14) taps for j=1 all 0
    cp.notify_assignment(-E[3][12].d);
    cp.notify_assignment(-E[3][26].d);
    cp.notify_assignment(-E[1][0].d);  // xE12[0] = 0
    cp.notify_assignment(-E[0][0].d);  // xE11[0] = 0
    cp.notify_assignment(E[1][1].d);   // xE12[1] = 1 (would trigger Gate 1 at j=1 if loop hadn't broken!)
    cp.notify_assignment(-E[3][1].f);  // vE14[1] = 0
    cp.notify_assignment(-E[0][1].d);  // xE11[1] = 0 (valid via carry from j=0!)
    evs.clear();
    cp.propagate(evs);
    for (const auto &ev : evs) {
      CHECK(!ev.is_conflict, "P0-1b false conflict on E11/Gate1 carry counterexample!");
    }

    // (c) A12 two-active-taps: xA15[2]=1, xA15[13]=1, xA15[22]=0 => p=0 at j=0; MUST NOT crash at j=1!
    cp.reset_assignments();
    for (int j = 0; j <= 1; ++j) {
      cp.notify_assignment(-A[4][(size_t) j].d);
      cp.notify_assignment(-A[3][(size_t) j].d);
      cp.notify_assignment(-A[2][(size_t) j].d);
    }
    cp.notify_assignment(A[4][2].d);
    cp.notify_assignment(A[4][13].d);
    cp.notify_assignment(-A[4][22].d);
    cp.notify_assignment(-A[4][3].d);
    cp.notify_assignment(-A[4][14].d);
    cp.notify_assignment(-A[4][23].d);
    cp.notify_assignment(-A[1][0].d);
    evs.clear();
    cp.propagate(evs);
    for (const auto &ev : evs) {
      CHECK(!ev.is_conflict, "P0-1c false conflict on A12 two-active-taps!");
      CHECK(ev.lit != -A[1][1].d, "P0-1c unsound unit -xA12[1] on A12 two-active-taps!");
    }

    // (d) P0-2 certify_s17_closure: non-unified A16 (base=0xF) MUST keep has_s17_closure == false!
    Model Mbad;
    Mbad.is_quotient = true;
    Mbad.steps = 20;
    Mbad.first_step = 0;
    Mbad.pb.push_back(PairBit{0, 0, 0});
    Mbad.base.push_back(0x1u);
    int bnv = 0;
    auto mk_word_bad = [&](bool unified) {
      WordPB w{};
      for (int j = 0; j < 32; ++j) {
        int id = (int) Mbad.pb.size();
        if (unified) {
          Mbad.pb.push_back(PairBit{++bnv, 0, 0});
          Mbad.base.push_back(0x9u);
        } else {
          int vf = ++bnv, xd = ++bnv;
          Mbad.pb.push_back(PairBit{vf, 0, xd});
          Mbad.base.push_back(M_ALL);
        }
        w[(size_t) j] = id;
      }
      return w;
    };
    Mbad.A.resize(22); Mbad.E.resize(22); Mbad.W.resize(18);
    for (int t = 11; t <= 17; ++t) {
      Mbad.A[(size_t) (t + 4)] = mk_word_bad(false); // A16 NOT unified!
      Mbad.E[(size_t) (t + 4)] = mk_word_bad(t == 16);
      Mbad.q_words["A" + std::to_string(t)] = Mbad.A[(size_t) (t + 4)];
      Mbad.q_words["E" + std::to_string(t)] = Mbad.E[(size_t) (t + 4)];
    }
    for (int t = 15; t <= 17; ++t) Mbad.W[(size_t) t] = mk_word_bad(false);
    WordPB wMaj = mk_word_bad(false), wCh = mk_word_bad(false), wNdk{};
    for (int j = 0; j < 32; ++j) {
      int id = (int) Mbad.pb.size();
      Mbad.pb.push_back(PairBit{0, 0, 0});
      Mbad.base.push_back((j == 28) ? 0x4u : 0x1u);
      wNdk[(size_t) j] = id;
    }
    Mbad.q_words["Maj_17"] = wMaj;
    Mbad.q_words["Ch_17"] = wCh;
    Mbad.q_words["C_NDK"] = wNdk;
    for (int j = 0; j < 32; ++j) {
      Fn3Col cm; cm.fn = FN_MAJ; cm.in[0] = Mbad.A[20][(size_t) j]; cm.in[1] = Mbad.A[19][(size_t) j]; cm.in[2] = Mbad.A[18][(size_t) j]; cm.out = wMaj[(size_t) j];
      Mbad.cols.push_back(cm);
      Fn3Col cc; cc.fn = FN_CH; cc.in[0] = Mbad.E[20][(size_t) j]; cc.in[1] = Mbad.E[19][(size_t) j]; cc.in[2] = Mbad.E[18][(size_t) j]; cc.out = wCh[(size_t) j];
      Mbad.cols.push_back(cc);
    }
    DeltaRel da{}, db{};
    da.n = 3; da.neg = 0x6u;
    std::memcpy(da.op[0], Mbad.A[17].data(), 32 * sizeof(int));
    std::memcpy(da.op[1], wMaj.data(), 32 * sizeof(int));
    std::memcpy(da.op[2], wNdk.data(), 32 * sizeof(int));
    db.n = 3; db.neg = 0x0u;
    std::memcpy(db.op[0], Mbad.A[17].data(), 32 * sizeof(int));
    std::memcpy(db.op[1], Mbad.E[17].data(), 32 * sizeof(int));
    std::memcpy(db.op[2], wCh.data(), 32 * sizeof(int));
    Mbad.deltas.push_back(da);
    Mbad.deltas.push_back(db);
    R40ConeProp cp_bad;
    CHECK(cp_bad.init_from_model(Mbad, bnv, 0, true, nullptr), "P0-2 non-unified A16 init_from_model");
    CHECK(!cp_bad.config().has_s17_closure, "P0-2 certify_s17_closure falsely certified non-unified A16!");
    printf("[PASS] P0-1/P0-2 soundness regressions (E12/E11 carry counterexamples, A12 2-taps, non-unified A16 guard)\n");
  }
}

int main(int argc, char **argv) {
  if (argc == 4 && std::strcmp(argv[1], "--dump-audit") == 0) {
    dump_audit_pair(argv[2], argv[3]);
    return g_fails ? 1 : 0;
  }
  test_xor_parser_and_root_unsat();
  test_xor_bruteforce_exhaustive();
  test_xor_100k_fuzz();
  test_xor_peeling_exact_equivalence();
  test_r40_cone_prop();
  test_dual_fast_path_and_explain_dual();
  test_topo_prior();
  test_verify_against_cnf_and_quotient_model();
  test_stale_clash_trail_order_regression();
  test_v5_l2_general_b_and_mod_sigma();
  printf("TOTAL_R3MAX_TEST_FAILS=%d\n", g_fails);
  return g_fails == 0 ? 0 : 1;
}
