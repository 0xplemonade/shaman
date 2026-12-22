// blake3_diff_opt.cpp -- Ultra-fast incremental CaDiCaL 3.1.0 differential-trail
// optimizer for BLAKE3-R (R=1..7) with exact 6-state xdp+3 DFA, exact Lipmaa-Moriai
// xdp+2, persistent Bailleux-Boufkhad Totalizer, exact 9-state xdp+3 verification,
// and diversified multi-threaded incremental bound-tightening portfolio.

#include "cadical.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

static const int PERM[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
static const int G_SCHED[8][4] = {
    {0, 4, 8, 12},  {1, 5, 9, 13},  {2, 6, 10, 14}, {3, 7, 11, 15},
    {0, 5, 10, 15}, {1, 6, 11, 12}, {2, 7, 8, 13},  {3, 4, 9, 14},
};

// Exact 6-state reachability DFA for 3-input modular addition xdp+3(a,b,x -> c) > 0
static const std::vector<std::vector<int>> XDP3_B0 = {
    {2, 6}, {1, 3, 4, -5}, {-1, -2, -4, -6}, {1, 2, 3, -5}, {-1, 5},
    {1, 2, -3, 4}, {-1, -2, -3, -6}, {-1, 2, -3, -4}, {1, -2, -3, -4},
    {2, 3, 4, -5}, {-2, 5}, {3, 6}, {4, 6}, {-4, 5}, {-7},
};
static const std::vector<std::vector<int>> XDP3_MID = {
    {-1, 2, 8, 10}, {4, 6, 7, -10}, {4, 5, 6, -10}, {1, -4, 5, 6, 7},
    {-1, 2, -4, -5, 10}, {-1, 2, -5, -6, 10}, {-1, 2, -4, -7, 10},
    {-1, 2, -4, -6, 10}, {1, -3, -4, 10}, {1, 4, -5, -6, -7},
    {3, 4, 5, 6, 7, -8}, {4, 5, 7, -10}, {3, 6, 7, -10}, {3, 4, 7, -10},
    {1, -4, -5, -6, 7}, {3, 5, 6, -10}, {3, 4, 5, -10}, {1, -4, 5, -6, -7},
    {3, 5, 7, -10}, {2, -4, -5, -6, -7, -8, -10}, {-2, -4, -5, -7, 10},
    {-1, 2, -5, -7, 10}, {1, -3, -7, 10}, {4, -5, -6, -7, 10}, {-4, -5, -6, -9},
    {1, -3, -5, 10}, {1, 4, -5, 6, 7}, {1, 4, 5, 6, -7}, {1, -4, -5, 6, -7},
    {1, 4, 5, -6, 7}, {-1, 2, -6, -7, 10}, {-3, 7, 8}, {3, 4, 6, 9},
    {5, 9, 10}, {-4, -6, -7, -9}, {5, 6, 7, -10}, {3, -4, 8}, {4, -5, 8},
    {6, -7, 8}, {5, -6, 8}, {7, 9, 10}, {-9, -10}, {-2, -3},
};
static const std::vector<std::vector<int>> XDP3_B31 = {
    {-1, 2, 3, 4, 5, 6, 7}, {-1, 2, 3, -4, -5, 6, 7}, {-1, 2, 3, -4, 5, -6, 7},
    {-1, 2, 3, 4, -5, -6, 7}, {-1, 2, 3, -4, 5, 6, -7}, {-1, 2, 3, 4, -5, 6, -7},
    {-1, 2, 3, 4, 5, -6, -7}, {-1, 2, 3, -4, -5, -6, -7}, {1, -4, 5, 6, 7},
    {1, 4, -5, 6, 7}, {1, 4, 5, -6, 7}, {1, -4, -5, -6, 7}, {1, 4, 5, 6, -7},
    {1, -4, -5, 6, -7}, {1, -4, 5, -6, -7}, {1, 4, -5, -6, -7}, {-2, -3},
};

// Exact Lipmaa-Moriai xdp+2(a, b -> g)
static std::pair<bool, int> exact_xdp2(uint32_t a, uint32_t b, uint32_t g) {
  if (((a ^ b ^ g) & 1u) != 0u) return {false, 999};
  uint32_t eq_mask = (~(a ^ b)) & (~(b ^ g));
  uint32_t bad = (eq_mask << 1) & (a ^ b ^ g ^ (b << 1));
  if (bad != 0u) return {false, 999};
  int w = __builtin_popcount((~eq_mask) & 0x7FFFFFFFu);
  return {true, w};
}

// Exact 9-state carry DP for xdp+3(a, b, x -> s)
static double exact_xdp3(uint32_t alpha, uint32_t beta, uint32_t chi, uint32_t sigma) {
  double dp[9] = {1.0, 0, 0, 0, 0, 0, 0, 0, 0};
  for (int j = 0; j < 32; j++) {
    int da = (alpha >> j) & 1;
    int db = (beta >> j) & 1;
    int dx = (chi >> j) & 1;
    int ds = (sigma >> j) & 1;
    double ndp[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int st = 0; st < 9; st++) {
      double p = dp[st];
      if (p == 0.0) continue;
      int c0 = st / 3, c1 = st % 3;
      for (int a = 0; a < 2; a++) {
        for (int b = 0; b < 2; b++) {
          for (int x = 0; x < 2; x++) {
            int s0 = a + b + x + c0;
            int s1 = (a ^ da) + (b ^ db) + (x ^ dx) + c1;
            if (((s0 ^ s1) & 1) == ds) {
              ndp[(s0 >> 1) * 3 + (s1 >> 1)] += p * 0.125;
            }
          }
        }
      }
    }
    std::memcpy(dp, ndp, sizeof(dp));
  }
  double tot = 0.0;
  for (int i = 0; i < 9; i++) tot += dp[i];
  return tot;
}

using Word = std::array<int, 32>;

struct AdderRec {
  bool is_add3;
  int round;
  int g_idx;
  std::string label;
  Word in0, in1, in2, out;
  bool tracked;
};

struct WeightVar {
  int var;
  int round;
  int g_idx;
  int op_idx; // 0=a1, 1=c1, 2=a2, 3=c2
};

struct Formula {
  int nvars = 0;
  std::vector<std::vector<int>> clauses;

  int new_var() { return ++nvars; }
  Word new_word() {
    Word w;
    for (int j = 0; j < 32; j++) w[j] = ++nvars;
    return w;
  }
  void add_clause(std::initializer_list<int> lits) { clauses.emplace_back(lits); }
  void add_clause_vec(const std::vector<int> &v) { clauses.push_back(v); }
  void fix_var(int v, int bit) { clauses.push_back({bit ? v : -v}); }
  void fix_word(const Word &w, uint32_t val) {
    for (int j = 0; j < 32; j++) fix_var(w[j], (int)((val >> j) & 1u));
  }
  void add_xor2(int a, int b, int o) {
    add_clause({-a, -b, -o});
    add_clause({-a, b, o});
    add_clause({a, -b, o});
    add_clause({a, b, -o});
  }
  Word word_xor(const Word &a, const Word &b) {
    Word o = new_word();
    for (int j = 0; j < 32; j++) add_xor2(a[j], b[j], o[j]);
    return o;
  }
  Word word_ror(const Word &w, int r) {
    Word o;
    for (int j = 0; j < 32; j++) o[j] = w[(j + r) & 31];
    return o;
  }
  void apply_table(const std::vector<std::vector<int>> &tab, const int *vs) {
    for (const auto &tmpl : tab) {
      std::vector<int> cl;
      cl.reserve(tmpl.size());
      for (int l : tmpl) cl.push_back(l > 0 ? vs[l - 1] : -vs[-l - 1]);
      clauses.push_back(std::move(cl));
    }
  }

  Word add_xdp3_dfa(const Word &a, const Word &b, const Word &x, bool need_w, int rnd, int g_idx, int op_idx,
                    std::vector<WeightVar> &wvars) {
    Word c = new_word();
    int st[31][3];
    for (int i = 0; i < 31; i++) {
      st[i][0] = new_var();
      st[i][1] = new_var();
      st[i][2] = new_var();
    }
    int v0[7] = {a[0], b[0], x[0], c[0], st[0][0], st[0][1], st[0][2]};
    apply_table(XDP3_B0, v0);
    for (int j = 1; j < 31; j++) {
      int vm[10] = {st[j - 1][0], st[j - 1][1], st[j - 1][2], a[j], b[j], x[j], c[j], st[j][0], st[j][1], st[j][2]};
      apply_table(XDP3_MID, vm);
      if (need_w) {
        int wj = new_var();
        add_clause({-st[j - 1][0], -st[j - 1][1], st[j - 1][2], wj});
        add_clause({-st[j - 1][0], st[j - 1][1], -st[j - 1][2], wj});
        wvars.push_back({wj, rnd, g_idx, op_idx});
      }
    }
    int v31[7] = {st[30][0], st[30][1], st[30][2], a[31], b[31], x[31], c[31]};
    apply_table(XDP3_B31, v31);
    if (need_w) {
      int w31 = new_var();
      add_clause({-st[30][0], -st[30][1], st[30][2], w31});
      add_clause({-st[30][0], st[30][1], -st[30][2], w31});
      wvars.push_back({w31, rnd, g_idx, op_idx});
    }
    return c;
  }

  Word add_xdp2(const Word &a, const Word &b, bool need_w, int rnd, int g_idx, int op_idx,
                std::vector<WeightVar> &wvars) {
    Word c = new_word();
    add_xor2(a[0], b[0], c[0]);
    for (int j = 1; j < 32; j++) {
      int ap = a[j - 1], bp = b[j - 1], cp = c[j - 1];
      int aj = a[j], bj = b[j], cj = c[j];
      add_clause({ap, bp, cp, -aj, bj, cj});
      add_clause({ap, bp, cp, aj, -bj, cj});
      add_clause({ap, bp, cp, aj, bj, -cj});
      add_clause({ap, bp, cp, -aj, -bj, -cj});
      add_clause({-ap, -bp, -cp, aj, bj, cj});
      add_clause({-ap, -bp, -cp, -aj, -bj, cj});
      add_clause({-ap, -bp, -cp, -aj, bj, -cj});
      add_clause({-ap, -bp, -cp, aj, -bj, -cj});
    }
    if (need_w) {
      for (int j = 0; j < 31; j++) {
        int wj = new_var();
        int aj = a[j], bj = b[j], cj = c[j];
        add_clause({wj, -aj, bj});
        add_clause({wj, aj, -bj});
        add_clause({wj, -bj, cj});
        add_clause({wj, bj, -cj});
        wvars.push_back({wj, rnd, g_idx, op_idx});
      }
    }
    return c;
  }

  // Bailleux-Boufkhad Totalizer: returns out[0..m-1] where m=min(n, cap+1)
  // and sum(lits) >= j+1  ==>  out[j] is TRUE.
  // Thus asserting -out[k] enforces sum(lits) <= k!
  std::vector<int> build_totalizer_rec(const std::vector<int> &lits, size_t lo, size_t hi, int cap) {
    size_t len = hi - lo;
    if (len == 0) return {};
    if (len == 1) return {lits[lo]};
    size_t mid = lo + len / 2;
    auto L = build_totalizer_rec(lits, lo, mid, cap);
    auto R = build_totalizer_rec(lits, mid, hi, cap);
    size_t a = L.size(), b = R.size();
    size_t m = std::min(a + b, (size_t)cap + 1);
    std::vector<int> O(m);
    for (size_t i = 0; i < m; i++) O[i] = new_var();
    for (size_t i = 0; i <= a; i++) {
      for (size_t j = 0; j <= b; j++) {
        size_t s = i + j;
        if (s == 0 || s > m) continue;
        if (i == 0) add_clause({-R[j - 1], O[s - 1]});
        else if (j == 0) add_clause({-L[i - 1], O[s - 1]});
        else add_clause({-L[i - 1], -R[j - 1], O[s - 1]});
      }
    }
    return O;
  }

  std::vector<int> build_totalizer(const std::vector<int> &lits, int cap) {
    if (cap < 0) return {};
    return build_totalizer_rec(lits, 0, lits.size(), cap);
  }
};

struct Config {
  int rounds = 2;
  std::string mode = "same64"; // same64, lemma-l, lemma-l-cv, free-cv, flags-diff, ctr-diff
  int start_round = 0;
  std::string start_half = "col"; // col, diag
  int max_weight = 128;
  int max_r[7] = {-1, -1, -1, -1, -1, -1, -1};
  int max_r0c = -1, max_r0d = -1, max_r1c = -1, max_r1d = -1;
  int max_r0_g = -1; // cap every individual G-call in Round 0!
  bool r2_rem5 = false; // for R=2 Lemma-L: only track E1.(a2,c2) + E3.(c1,a2,c2) (excluding free E3.a1, E1.c1)
  int len_diff = -1; // -1 = free 7-bit nonzero (in lemma-l mode)
  int flags_diff = -1;
  bool fact_p = false;
  bool zero_state = false;
  bool msb_only = false;
  int trunc_bits = 256;
  int max_active_words = -1;
  int min_active_words = -1;
  bool has_active_words = false;
  std::vector<int> active_words;
  std::map<int, uint32_t> fix_dm;
  int threads = 8;
  double time_limit = 60.0;
  int seed = 0;
  std::string json_out;
  std::string cnf_out;
  bool optimize = true;
};

struct BuiltModel {
  Formula F;
  std::array<Word, 16> dm;
  std::array<Word, 16> dv_init;
  std::vector<std::pair<std::string, std::array<Word, 16>>> states;
  std::vector<AdderRec> adders;
  std::vector<WeightVar> wvars;
  std::vector<int> tracked_w;
  std::vector<int> tot_out; // out[k] means sum(tracked_w) >= k+1
};

static BuiltModel build_model(const Config &cfg) {
  BuiltModel M;
  Formula &F = M.F;

  for (int i = 0; i < 16; i++) M.dm[i] = F.new_word();
  std::array<Word, 16> dv;
  for (int i = 0; i < 16; i++) dv[i] = F.new_word();
  M.dv_init = dv;

  // Initial state difference constraints by mode
  if (cfg.mode == "same64") {
    for (int i = 0; i < 16; i++) F.fix_word(dv[i], 0);
    std::vector<int> nz;
    for (int i = 0; i < 16; i++)
      for (int j = 0; j < 32; j++) nz.push_back(M.dm[i][j]);
    F.add_clause_vec(nz);
  } else if (cfg.mode == "lemma-l") {
    for (int i = 0; i < 14; i++) F.fix_word(dv[i], 0);
    F.fix_word(dv[15], 0);
    if (cfg.len_diff > 0) {
      F.fix_word(dv[14], (uint32_t)cfg.len_diff);
    } else {
      for (int j = 7; j < 32; j++) F.fix_var(dv[14][j], 0);
      // Exclude dlen == 64 (only realizable by n1=0, n2=64 -> zero free bytes in M1!)
      // Enforce at least one of bits 0..5 is 1!
      std::vector<int> nz(dv[14].begin(), dv[14].begin() + 6);
      F.add_clause_vec(nz);
    }
    for (int i = 0; i < 16; i++) {
      if (i != 4 && i != 5) F.fix_word(M.dm[i], 0);
    }
  } else if (cfg.mode == "lemma-l-cv") {
    // 2-block chunk: Delta CV in v[0..3] cancelled in Round 0 by {w0, w2, w4, w6} -> dX = 0 after R0!
    // We allow free dv[0..3], dv[4..15] = 0, and dm only in {0, 2, 4, 6} (or active_words subset)
    for (int i = 4; i < 16; i++) F.fix_word(dv[i], 0);
    for (int i = 0; i < 16; i++) {
      if (i != 0 && i != 2 && i != 4 && i != 6) F.fix_word(M.dm[i], 0);
    }
    // At least one of dm[0,2,4,6] nonzero
    std::vector<int> nz;
    for (int w : {0, 2, 4, 6})
      for (int j = 0; j < 32; j++) nz.push_back(M.dm[w][j]);
    F.add_clause_vec(nz);
  } else if (cfg.mode == "free-cv") {
    for (int i = 8; i < 16; i++) F.fix_word(dv[i], 0);
    std::vector<int> nz;
    for (int i = 0; i < 8; i++)
      for (int j = 0; j < 32; j++) nz.push_back(dv[i][j]);
    for (int i = 0; i < 16; i++)
      for (int j = 0; j < 32; j++) nz.push_back(M.dm[i][j]);
    F.add_clause_vec(nz);
  } else if (cfg.mode == "flags-diff") {
    for (int i = 0; i < 15; i++) F.fix_word(dv[i], 0);
    if (cfg.flags_diff > 0) F.fix_word(dv[15], (uint32_t)cfg.flags_diff);
    else {
      for (int j = 4; j < 32; j++) F.fix_var(dv[15][j], 0);
      std::vector<int> nz(dv[15].begin(), dv[15].begin() + 4);
      F.add_clause_vec(nz);
    }
    for (int i = 0; i < 16; i++) {
      if (i != 6 && i != 7) F.fix_word(M.dm[i], 0);
    }
  } else if (cfg.mode == "ctr-diff") {
    for (int i = 0; i < 16; i++)
      if (i != 12) F.fix_word(dv[i], 0);
    std::vector<int> nz(dv[12].begin(), dv[12].end());
    F.add_clause_vec(nz);
    for (int i = 0; i < 16; i++) {
      if (i != 0 && i != 1) F.fix_word(M.dm[i], 0);
    }
  } else {
    fprintf(stderr, "Unknown mode: %s\n", cfg.mode.c_str());
    std::exit(2);
  }

  if (cfg.has_active_words) {
    bool act[16] = {};
    for (int w : cfg.active_words)
      if (w >= 0 && w < 16) act[w] = true;
    for (int i = 0; i < 16; i++)
      if (!act[i]) F.fix_word(M.dm[i], 0);
  }
  for (const auto &kv : cfg.fix_dm) {
    if (kv.first >= 0 && kv.first < 16) F.fix_word(M.dm[kv.first], kv.second);
  }
  if (cfg.msb_only) {
    for (int i = 0; i < 16; i++)
      for (int j = 0; j < 31; j++) F.fix_var(M.dm[i][j], 0);
  }
  if (cfg.max_active_words >= 0 || cfg.min_active_words >= 0) {
    std::vector<int> wa(16);
    for (int i = 0; i < 16; i++) {
      wa[i] = F.new_var();
      for (int j = 0; j < 32; j++) F.add_clause({-M.dm[i][j], wa[i]});
      std::vector<int> cl = {-wa[i]};
      for (int j = 0; j < 32; j++) cl.push_back(M.dm[i][j]);
      F.add_clause_vec(cl);
    }
    if (cfg.max_active_words >= 0 && cfg.max_active_words < 16) {
      auto to = F.build_totalizer(wa, cfg.max_active_words);
      F.fix_var(to[(size_t)cfg.max_active_words], 0);
    }
    if (cfg.min_active_words > 0) {
      std::vector<int> nwa(16);
      for (int i = 0; i < 16; i++) nwa[i] = -wa[i];
      int max_zero = 16 - cfg.min_active_words;
      if (max_zero < 16) {
        auto to = F.build_totalizer(nwa, max_zero);
        F.fix_var(to[(size_t)max_zero], 0);
      }
    }
  }

  // Round schedule
  std::vector<std::array<int, 16>> sched(cfg.rounds);
  std::array<int, 16> cur;
  for (int i = 0; i < 16; i++) cur[i] = i;
  for (int r = 0; r < cfg.rounds; r++) {
    sched[r] = cur;
    std::array<int, 16> nxt;
    for (int i = 0; i < 16; i++) nxt[i] = cur[PERM[i]];
    cur = nxt;
  }

  for (int r = 0; r < cfg.rounds; r++) {
    for (int half = 0; half < 2; half++) {
      int g_lo = half * 4, g_hi = g_lo + 4;
      bool track_w = (r > cfg.start_round) ||
                     (r == cfg.start_round && (cfg.start_half == "col" || half == 1));
      bool need_w = track_w || (cfg.max_r[r] >= 0) ||
                    (r == 0 && ((half == 0 && cfg.max_r0c >= 0) || (half == 1 && cfg.max_r0d >= 0) || cfg.max_r0_g >= 0)) ||
                    (r == 1 && ((half == 0 && cfg.max_r1c >= 0) || (half == 1 && cfg.max_r1d >= 0)));

      auto op_tracked = [&](int rr, int gg, int op) -> bool {
        if (!track_w) return false;
        if (cfg.r2_rem5 && rr == 1) {
          // Exclude E3.a1 (g=7, op=0) and E1.c1 (g=5, op=1) — both free via Lemma Q & Q*!
          if ((gg == 7 && op == 0) || (gg == 5 && op == 1)) return false;
        }
        return true;
      };

      for (int g = g_lo; g < g_hi; g++) {
        int a = G_SCHED[g][0], b = G_SCHED[g][1], c = G_SCHED[g][2], d = G_SCHED[g][3];
        const Word &mx = M.dm[sched[r][2 * g]];
        const Word &my = M.dm[sched[r][2 * g + 1]];
        std::string pfx = "r" + std::to_string(r) + "_g" + std::to_string(g);

        Word a1 = F.add_xdp3_dfa(dv[a], dv[b], mx, need_w, r, g, 0, M.wvars);
        M.adders.push_back({true, r, g, pfx + "_a1", dv[a], dv[b], mx, a1, op_tracked(r, g, 0)});
        dv[a] = a1;
        dv[d] = F.word_ror(F.word_xor(dv[d], dv[a]), 16);

        Word c1 = F.add_xdp2(dv[c], dv[d], need_w, r, g, 1, M.wvars);
        M.adders.push_back({false, r, g, pfx + "_c1", dv[c], dv[d], Word{}, c1, op_tracked(r, g, 1)});
        dv[c] = c1;
        dv[b] = F.word_ror(F.word_xor(dv[b], dv[c]), 12);

        Word a2 = F.add_xdp3_dfa(dv[a], dv[b], my, need_w, r, g, 2, M.wvars);
        M.adders.push_back({true, r, g, pfx + "_a2", dv[a], dv[b], my, a2, op_tracked(r, g, 2)});
        dv[a] = a2;
        dv[d] = F.word_ror(F.word_xor(dv[d], dv[a]), 8);

        Word c2 = F.add_xdp2(dv[c], dv[d], need_w, r, g, 3, M.wvars);
        M.adders.push_back({false, r, g, pfx + "_c2", dv[c], dv[d], Word{}, c2, op_tracked(r, g, 3)});
        dv[c] = c2;
        dv[b] = F.word_ror(F.word_xor(dv[b], dv[c]), 7);
      }
      std::string sname = "r" + std::to_string(r) + (half == 0 ? "_col" : "_diag");
      M.states.push_back({sname, dv});
    }
  }

  // Exact Round-0 cancellation pins for Lemma-L families
  if (cfg.mode == "lemma-l" || cfg.mode == "lemma-l-cv" || cfg.mode == "flags-diff" || cfg.mode == "ctr-diff") {
    for (int i = 0; i < 16; i++) {
      F.fix_word(M.states[0].second[i], 0); // r0_col == 0
      F.fix_word(M.states[1].second[i], 0); // r0_diag == 0
    }
  }
  if (cfg.fact_p && cfg.rounds >= 2) {
    F.fix_word(M.states[2].second[7], 0);  // r1_col[7] == 0
    F.fix_word(M.states[2].second[15], 0); // r1_col[15] == 0
  }

  // Final output collision constraint
  if (cfg.zero_state) {
    for (int i = 0; i < 16; i++) F.fix_word(dv[i], 0);
  } else {
    for (int bit = 0; bit < cfg.trunc_bits; bit++) {
      int wi = bit / 32, bi = bit % 32;
      F.add_clause({-dv[wi][bi], dv[wi + 8][bi]});
      F.add_clause({dv[wi][bi], -dv[wi + 8][bi]});
    }
  }

  // Collect tracked weight variables (skip any round already hard-capped to 0!)
  for (const auto &wv : M.wvars) {
    if (cfg.max_r[wv.round] == 0) continue;
    bool track = (wv.round > cfg.start_round) ||
                 (wv.round == cfg.start_round && (cfg.start_half == "col" || wv.g_idx >= 4));
    if (track && cfg.r2_rem5 && wv.round == 1) {
      if ((wv.g_idx == 7 && wv.op_idx == 0) || (wv.g_idx == 5 && wv.op_idx == 1)) track = false;
    }
    if (track) M.tracked_w.push_back(wv.var);
  }

  // Build persistent Totalizer up to cfg.max_weight
  if (cfg.max_weight < (int)M.tracked_w.size()) {
    M.tot_out = F.build_totalizer(M.tracked_w, cfg.max_weight);
    // Add monotonic chain (-O[k+1], O[k]) so unit -O[k] propagates smoothly!
    for (size_t k = 0; k + 1 < M.tot_out.size(); k++) {
      F.add_clause({-M.tot_out[k + 1], M.tot_out[k]});
    }
  }

  auto cap_subset = [&](const std::vector<int> &sub, int cap) {
    if (cap < 0 || sub.empty()) return;
    if (cap == 0) {
      for (int v : sub) F.fix_var(v, 0);
    } else if (cap < (int)sub.size()) {
      auto ro = F.build_totalizer(sub, cap);
      F.fix_var(ro[(size_t)cap], 0);
    }
  };

  // Per-round hard weight caps
  for (int r = 0; r < cfg.rounds; r++) {
    if (cfg.max_r[r] >= 0) {
      std::vector<int> rw;
      for (const auto &wv : M.wvars)
        if (wv.round == r) rw.push_back(wv.var);
      cap_subset(rw, cfg.max_r[r]);
    }
  }
  // Per-half-round and per-G-call hard weight caps
  if (cfg.max_r0c >= 0) {
    std::vector<int> s;
    for (const auto &wv : M.wvars) if (wv.round == 0 && wv.g_idx < 4) s.push_back(wv.var);
    cap_subset(s, cfg.max_r0c);
  }
  if (cfg.max_r0d >= 0) {
    std::vector<int> s;
    for (const auto &wv : M.wvars) if (wv.round == 0 && wv.g_idx >= 4) s.push_back(wv.var);
    cap_subset(s, cfg.max_r0d);
  }
  if (cfg.max_r1c >= 0) {
    std::vector<int> s;
    for (const auto &wv : M.wvars) if (wv.round == 1 && wv.g_idx < 4) s.push_back(wv.var);
    cap_subset(s, cfg.max_r1c);
  }
  if (cfg.max_r1d >= 0) {
    std::vector<int> s;
    for (const auto &wv : M.wvars) if (wv.round == 1 && wv.g_idx >= 4) s.push_back(wv.var);
    cap_subset(s, cfg.max_r1d);
  }
  if (cfg.max_r0_g >= 0) {
    for (int g = 0; g < 8; g++) {
      std::vector<int> s;
      for (const auto &wv : M.wvars) if (wv.round == 0 && wv.g_idx == g) s.push_back(wv.var);
      cap_subset(s, cfg.max_r0_g);
    }
  }

  return M;
}

struct TrailResult {
  int lm_tracked = 0;
  double exact_tracked = 0.0;
  double exact_total = 0.0;
  std::map<int, double> exact_by_r;
  std::map<int, double> exact_by_half; // 2*r + half
  std::map<int, int> lm_by_r;
  std::array<uint32_t, 16> dm;
  std::array<uint32_t, 16> dv_init;
  std::vector<std::pair<std::string, std::array<uint32_t, 16>>> states;
  std::vector<int> active_words;
};

static TrailResult extract_and_verify(const BuiltModel &M, CaDiCaL::Solver *S) {
  auto get_w = [&](const Word &w) -> uint32_t {
    uint32_t val = 0;
    for (int j = 0; j < 32; j++)
      if (S->val(w[j]) > 0) val |= (1u << j);
    return val;
  };
  TrailResult R;
  for (int i = 0; i < 16; i++) {
    R.dm[i] = get_w(M.dm[i]);
    R.dv_init[i] = get_w(M.dv_init[i]);
    if (R.dm[i] != 0) R.active_words.push_back(i);
  }
  for (const auto &st : M.states) {
    std::array<uint32_t, 16> sw;
    for (int i = 0; i < 16; i++) sw[i] = get_w(st.second[i]);
    R.states.push_back({st.first, sw});
  }
  for (int v : M.tracked_w)
    if (S->val(v) > 0) R.lm_tracked++;
  for (const auto &wv : M.wvars)
    if (S->val(wv.var) > 0) R.lm_by_r[wv.round]++;

  for (const auto &ad : M.adders) {
    uint32_t o = get_w(ad.out);
    double cost = 0.0;
    if (!ad.is_add3) {
      auto [ok, w] = exact_xdp2(get_w(ad.in0), get_w(ad.in1), o);
      if (!ok) {
        fprintf(stderr, "FATAL: invalid add2 at %s\n", ad.label.c_str());
        std::exit(4);
      }
      cost = (double)w;
    } else {
      double p = exact_xdp3(get_w(ad.in0), get_w(ad.in1), get_w(ad.in2), o);
      if (p <= 0.0) {
        fprintf(stderr, "FATAL: impossible add3 at %s\n", ad.label.c_str());
        std::exit(4);
      }
      cost = -std::log2(p);
    }
    R.exact_by_r[ad.round] += cost;
    R.exact_by_half[ad.round * 2 + (ad.g_idx >= 4 ? 1 : 0)] += cost;
    R.exact_total += cost;
    if (ad.tracked) R.exact_tracked += cost;
  }
  return R;
}

static void write_trail_json(const std::string &path, const Config &cfg, const TrailResult &R) {
  std::ofstream out(path);
  out << "{\n";
  out << "  \"rounds\": " << cfg.rounds << ",\n";
  out << "  \"mode\": \"" << cfg.mode << "\",\n";
  out << "  \"start_weight_round\": " << cfg.start_round << ",\n";
  out << "  \"start_weight_half\": \"" << cfg.start_half << "\",\n";
  out << "  \"len_diff\": " << R.dv_init[14] << ",\n";
  out << "  \"flags_diff\": " << R.dv_init[15] << ",\n";
  out << "  \"dv_init\": [";
  for (int i = 0; i < 16; i++) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "\"%08x\"", R.dv_init[i]);
    out << (i ? ", " : "") << buf;
  }
  out << "],\n";
  out << "  \"dm\": [";
  for (int i = 0; i < 16; i++) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "\"%08x\"", R.dm[i]);
    out << (i ? ", " : "") << buf;
  }
  out << "],\n";
  out << "  \"active_msg_words\": [";
  for (size_t i = 0; i < R.active_words.size(); i++) out << (i ? ", " : "") << R.active_words[i];
  out << "],\n";
  out << "  \"states\": {\n";
  for (size_t s = 0; s < R.states.size(); s++) {
    out << "    \"" << R.states[s].first << "\": [";
    for (int i = 0; i < 16; i++) {
      char buf[16];
      std::snprintf(buf, sizeof(buf), "\"%08x\"", R.states[s].second[i]);
      out << (i ? ", " : "") << buf;
    }
    out << "]" << (s + 1 < R.states.size() ? "," : "") << "\n";
  }
  out << "  },\n";
  out << "  \"lm_tracked_weight\": " << R.lm_tracked << ",\n";
  out << "  \"exact_xdp_tracked_bits\": " << std::fixed << std::setprecision(4) << R.exact_tracked << ",\n";
  out << "  \"exact_xdp_total_bits\": " << std::fixed << std::setprecision(4) << R.exact_total << ",\n";
  out << "  \"exact_xdp_by_round\": {";
  bool first = true;
  for (const auto &kv : R.exact_by_r) {
    out << (first ? "" : ", ") << "\"" << kv.first << "\": " << std::fixed << std::setprecision(4) << kv.second;
    first = false;
  }
  out << "},\n";
  out << "  \"exact_xdp_by_half\": {";
  first = true;
  for (const auto &kv : R.exact_by_half) {
    int r = kv.first / 2, h = kv.first % 2;
    out << (first ? "" : ", ") << "\"r" << r << (h ? "_diag" : "_col") << "\": " << std::fixed << std::setprecision(4) << kv.second;
    first = false;
  }
  out << "}\n}\n";
}

struct OptStopper : CaDiCaL::Terminator {
  std::atomic<bool> *done_flag;
  std::atomic<int> *global_cap;
  int my_cap;
  std::chrono::steady_clock::time_point deadline;
  unsigned calls = 0;
  OptStopper(std::atomic<bool> *df, std::atomic<int> *gc, int mc, std::chrono::steady_clock::time_point dl)
      : done_flag(df), global_cap(gc), my_cap(mc), deadline(dl) {}
  bool terminate() override {
    if (done_flag->load(std::memory_order_relaxed)) return true;
    if (global_cap->load(std::memory_order_relaxed) < my_cap) return true;
    if (((++calls & 63u) == 0u) && std::chrono::steady_clock::now() >= deadline) return true;
    return false;
  }
};

int main(int argc, char **argv) {
  Config cfg;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto next_s = [&]() {
      if (i + 1 >= argc) { fprintf(stderr, "Missing arg for %s\n", a.c_str()); std::exit(2); }
      return std::string(argv[++i]);
    };
    if (a == "--rounds") cfg.rounds = std::stoi(next_s());
    else if (a == "--mode") cfg.mode = next_s();
    else if (a == "--start-round") cfg.start_round = std::stoi(next_s());
    else if (a == "--start-half") cfg.start_half = next_s();
    else if (a == "--max-weight") cfg.max_weight = std::stoi(next_s());
    else if (a == "--max-r0") cfg.max_r[0] = std::stoi(next_s());
    else if (a == "--max-r1") cfg.max_r[1] = std::stoi(next_s());
    else if (a == "--max-r2") cfg.max_r[2] = std::stoi(next_s());
    else if (a == "--max-r0c") cfg.max_r0c = std::stoi(next_s());
    else if (a == "--max-r0d") cfg.max_r0d = std::stoi(next_s());
    else if (a == "--max-r1c") cfg.max_r1c = std::stoi(next_s());
    else if (a == "--max-r1d") cfg.max_r1d = std::stoi(next_s());
    else if (a == "--max-r0-g") cfg.max_r0_g = std::stoi(next_s());
    else if (a == "--r2-rem5") cfg.r2_rem5 = true;
    else if (a == "--len-diff") cfg.len_diff = std::stoi(next_s());
    else if (a == "--flags-diff") cfg.flags_diff = std::stoi(next_s());
    else if (a == "--fact-p") cfg.fact_p = true;
    else if (a == "--zero-state") cfg.zero_state = true;
    else if (a == "--msb-only") cfg.msb_only = true;
    else if (a == "--trunc-bits") cfg.trunc_bits = std::stoi(next_s());
    else if (a == "--max-active-words") cfg.max_active_words = std::stoi(next_s());
    else if (a == "--min-active-words") cfg.min_active_words = std::stoi(next_s());
    else if (a == "--active-words") {
      cfg.has_active_words = true;
      std::stringstream ss(next_s());
      std::string tok;
      while (std::getline(ss, tok, ','))
        if (!tok.empty()) cfg.active_words.push_back(std::stoi(tok));
    } else if (a == "--fix-dm") {
      std::stringstream ss(next_s());
      std::string tok;
      while (std::getline(ss, tok, ',')) {
        size_t col = tok.find(':');
        if (col != std::string::npos) {
          int wi = std::stoi(tok.substr(0, col));
          uint32_t v = (uint32_t)std::stoul(tok.substr(col + 1), nullptr, 0);
          cfg.fix_dm[wi] = v;
        }
      }
    } else if (a == "--threads") cfg.threads = std::stoi(next_s());
    else if (a == "--time") cfg.time_limit = std::stod(next_s());
    else if (a == "--seed") cfg.seed = std::stoi(next_s());
    else if (a == "--json-out") cfg.json_out = next_s();
    else if (a == "--cnf-out") cfg.cnf_out = next_s();
    else if (a == "--no-optimize") cfg.optimize = false;
    else {
      fprintf(stderr, "Unknown arg: %s\n", a.c_str());
      return 2;
    }
  }

  auto t_start = std::chrono::steady_clock::now();
  BuiltModel M = build_model(cfg);
  double t_build = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

  printf("c blake3_diff_opt: R=%d mode=%s start=r%d_%s cap=%d | vars=%d clauses=%zu tracked_w=%zu (build=%.3fs, threads=%d)\n",
         cfg.rounds, cfg.mode.c_str(), cfg.start_round, cfg.start_half.c_str(), cfg.max_weight,
         M.F.nvars, M.F.clauses.size(), M.tracked_w.size(), t_build, cfg.threads);
  std::fflush(stdout);

  if (!cfg.cnf_out.empty()) {
    std::ofstream out(cfg.cnf_out);
    int extra = (!M.tot_out.empty() && cfg.max_weight < (int)M.tot_out.size()) ? 1 : 0;
    out << "p cnf " << M.F.nvars << " " << (M.F.clauses.size() + (size_t)extra) << "\n";
    for (const auto &cl : M.F.clauses) {
      for (int l : cl) out << l << " ";
      out << "0\n";
    }
    if (extra) out << -M.tot_out[(size_t)cfg.max_weight] << " 0\n";
    printf("c exported DIMACS CNF to %s\n", cfg.cnf_out.c_str());
  }

  std::atomic<int> global_cap(cfg.max_weight);
  std::atomic<bool> done_flag(false);
  std::atomic<bool> proved_opt(false);
  std::mutex best_mtx;
  bool have_best = false;
  int best_lm = cfg.max_weight + 1;
  TrailResult best_res;

  auto deadline = t_start + std::chrono::milliseconds((long long)(cfg.time_limit * 1000.0));

  auto worker = [&](int id) {
    CaDiCaL::Solver *S = new CaDiCaL::Solver;
    S->set("quiet", 1);
    S->set("seed", cfg.seed + id * 1009);
    S->set("phase", 0); // avoid inflated free xdp+2 weight var counts
    // Diversified CaDiCaL 3.1.0 search strategies
    switch (id % 8) {
      case 0: S->set("stabilizeonly", 1); break;
      case 1: S->set("phase", 0); break;
      case 2: S->set("stabilize", 0); break;
      case 3: S->set("phase", 0); S->set("stabilizeonly", 1); break;
      case 4: S->set("shuffle", 1); S->set("shufflerandom", 1); break;
      case 5: S->set("rephase", 0); S->set("phase", 0); break;
      case 6: S->set("walk", 0); S->set("stabilizeonly", 1); break;
      case 7: break;
    }

    for (const auto &cl : M.F.clauses) {
      for (int l : cl) S->add(l);
      S->add(0);
    }

    int applied_cap = (int)M.tot_out.size(); // all tot_out[applied_cap..] have been negated
    auto apply_cap = [&](int c) {
      if (M.tot_out.empty()) return;
      int lim = std::min(applied_cap, (int)M.tot_out.size());
      for (int k = std::max(0, c); k < lim; k++) {
        S->add(-M.tot_out[(size_t)k]);
        S->add(0);
      }
      if (c < applied_cap) applied_cap = c;
    };

    while (!done_flag.load(std::memory_order_relaxed)) {
      if (std::chrono::steady_clock::now() >= deadline) break;
      int cur = global_cap.load(std::memory_order_relaxed);
      if (cur < 0) {
        proved_opt.store(true, std::memory_order_relaxed);
        done_flag.store(true, std::memory_order_relaxed);
        break;
      }
      apply_cap(cur);

      OptStopper st(&done_flag, &global_cap, cur, deadline);
      S->connect_terminator(&st);
      int rc = S->solve();
      S->disconnect_terminator();

      double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
      if (rc == 10) {
        TrailResult R = extract_and_verify(M, S);
        std::lock_guard<std::mutex> g(best_mtx);
        if (R.lm_tracked < best_lm) {
          best_lm = R.lm_tracked;
          best_res = R;
          have_best = true;
          int next_c = best_lm - 1;
          int prev = global_cap.load(std::memory_order_relaxed);
          while (next_c < prev && !global_cap.compare_exchange_weak(prev, next_c)) {}

          printf("[SAT t%d %.2fs] lm_w=%3d exact_tr=%6.2f exact_tot=%6.2f by_r={",
                 id, wall, R.lm_tracked, R.exact_tracked, R.exact_total);
          bool first = true;
          for (const auto &kv : R.exact_by_r) {
            printf("%s%d:%.2f", first ? "" : ", ", kv.first, kv.second);
            first = false;
          }
          printf("} by_h={");
          first = true;
          for (const auto &kv : R.exact_by_half) {
            printf("%sr%d%s:%.1f", first ? "" : ",", kv.first / 2, (kv.first % 2) ? "d" : "c", kv.second);
            first = false;
          }
          printf("} words=[");
          for (size_t i = 0; i < R.active_words.size(); i++) printf("%s%d", i ? "," : "", R.active_words[i]);
          printf("]");
          if (R.dv_init[14]) printf(" dlen=%u", R.dv_init[14]);
          if (R.dv_init[15]) printf(" dflg=%u", R.dv_init[15]);
          printf("\n");
          std::fflush(stdout);

          if (!cfg.json_out.empty()) write_trail_json(cfg.json_out, cfg, R);
          if (!cfg.optimize || best_lm == 0) {
            if (best_lm == 0) proved_opt.store(true, std::memory_order_relaxed);
            done_flag.store(true, std::memory_order_relaxed);
          }
        }
      } else if (rc == 20) {
        // Proved UNSAT for cur! Since unit clauses only enforce sum <= cur,
        // if cur == global_cap (no tighter solution came in), global optimality is PROVED!
        std::lock_guard<std::mutex> g(best_mtx);
        if (cur >= global_cap.load(std::memory_order_relaxed)) {
          proved_opt.store(true, std::memory_order_relaxed);
          done_flag.store(true, std::memory_order_relaxed);
          printf("[UNSAT t%d %.2fs] PROVED NO TRAIL WITH lm_w <= %d!\n", id, wall, cur);
          std::fflush(stdout);
        }
        break;
      } else {
        // Interrupted either by deadline or by another worker tightening global_cap
        if (std::chrono::steady_clock::now() >= deadline) break;
      }
    }
    delete S;
  };

  if (cfg.threads <= 1) {
    worker(0);
  } else {
    std::vector<std::thread> pool;
    for (int i = 0; i < cfg.threads; i++) pool.emplace_back(worker, i);
    for (auto &t : pool) t.join();
  }

  double total_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  if (have_best) {
    printf("c DONE wall=%.2fs status=%s best_lm=%d exact_tr=%.2f exact_tot=%.2f\n",
           total_wall, proved_opt.load() ? "OPTIMAL" : "BOUNDED",
           best_res.lm_tracked, best_res.exact_tracked, best_res.exact_total);
    return 10;
  } else if (proved_opt.load()) {
    printf("c DONE wall=%.2fs status=UNSAT (no trail <= %d)\n", total_wall, cfg.max_weight);
    return 20;
  } else {
    printf("c DONE wall=%.2fs status=UNKNOWN (cap=%d)\n", total_wall, cfg.max_weight);
    return 0;
  }
}
