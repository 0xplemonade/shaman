// Word-wise decisions inside the propagator (ShaProp, --ww-decide), driven by
// a simulated solver.  tests/stub/cadical.hpp stands in for CaDiCaL: nothing
// here solves anything.  The test makes the model of a synthetic encoding
// (the encoder's variable names, no clauses), calls the propagator's
// callbacks in the order CaDiCaL does -- assignments flushed before a new
// decision level and before cb_decide, unnotified ones dropped on backtrack
// -- and checks the decision literals it returns.
//
//   test_ww_prop [check]   targeted tests of modes 3 and 4 and the flags
//                          --ww-bt-clear, --ww-msb-first and --ww-rearm, next
//                          to the legacy behaviour they differ from; of
//                          --char-profile (conflicts counted by how much of
//                          the state characteristic is fixed); then
//                          --ww-rearm against a full scan at every call
//   test_ww_prop trace M S N [bt] [msb] [rearm] [hyp]
//                          one simulated run of N decision calls in mode M
//                          with seed S (restarts, backtracks, cube-style
//                          reruns): prints the counters and a hash of every
//                          decision literal.  tests/ww_prop_baseline.sh runs
//                          it against the sources of the commit before modes
//                          3 and 4 as well: modes 0-2 must print identical
//                          lines.
//   test_ww_prop bench [N] cost of the word-wise engine per call in every
//                          mode, on the same inputs, and of cb_decide in the
//                          simulated runs (a smoke test of cost, not of how
//                          well a mode steers a real search)
//   test_ww_prop audit [N [EVERY [rearm]]]
//                          every mode's decisions next to a scan of all
//                          additions, at every EVERY-th call of N per seed
//                          (rearm: only the --ww-rearm configurations, which
//                          must agree every time)
//
// -DWW_HARNESS_BASELINE compiles against those older sources (trace only).
#include "cadical.hpp"
#include "model.hpp"
#include "shaprop.hpp"
#include "wordwise.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>
#include <x86intrin.h>

using namespace shaman;

static long long fails = 0, checks = 0;
#define CHECK(c, ...)                                                                                              \
  do {                                                                                                             \
    checks++;                                                                                                      \
    if (!(c)) {                                                                                                    \
      if (++fails <= 20) { printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); }                                  \
    }                                                                                                              \
  } while (0)

// The variable names of the Nejati encoder for R steps (free start), each
// word on 96 consecutive variables (f, g, d), and no clauses: all that
// build_nejati_model reads.
static Cnf synthetic_cnf(int R) {
  Cnf c;
  long next = 1;
  auto word = [&](const std::string &stem, int idx) {
    const std::string s = stem + "_" + std::to_string(idx);
    c.names[s + "_f"] = next;
    c.names[s + "_g"] = next + 32;
    c.names["D" + s + "_g"] = next + 64;
    next += 96;
  };
  c.names["order"] = R;
  c.names["full_collision"] = 0;
  for (int k = 0; k < R + 4; k++) {
    word("A", k);
    word("E", k);
  }
  for (int i = 0; i < R; i++) word("W", i);
  for (int i = 16; i < R; i++)
    for (const char *s : {"s0", "s1", "add.W.r0", "add.W.r1"}) word(s, i);
  for (int i = 0; i < R; i++)
    for (const char *s : {"sigma0", "sigma1", "if", "maj", "T", "K", "add.T.r0", "add.T.r1", "add.E.r0", "add.A.r0",
                          "add.A.r1"})
      word(s, i);
  c.nvars = (int) next - 1;
  return c;
}

// The solver's side: its own assignment and trail, and the order of the
// notifications.  Assigning two of f, g, d assigns the third (d = f xor g),
// as unit propagation on the encoding would.
struct Sim {
  const Model &M;
  ShaProp &P;
  std::vector<int8_t> val;
  std::vector<int> trail;
  std::vector<size_t> lim;
  size_t notified = 0;
  Sim(const Model &m, ShaProp &p) : M(m), P(p), val(m.var_pb.size(), 0) {}
  size_t level() const { return lim.size(); }
  void flush() {
    if (notified == trail.size()) return;
    std::vector<int> lits;
    for (size_t i = notified; i < trail.size(); i++) lits.push_back(val[trail[i]] > 0 ? trail[i] : -trail[i]);
    notified = trail.size();
    P.notify_assignment(lits);
  }
  bool assign(int lit) {
    const int v = std::abs(lit);
    if (val[v]) return false;
    val[v] = lit > 0 ? 1 : -1;
    trail.push_back(v);
    const int code = M.var_pb[v];
    if (code >= 0) {
      const PairBit &p = M.pb[code >> 2];
      const int f = val[p.f], g = val[p.g], d = val[p.d];
      if (f && g && !d) assign(f != g ? p.d : -p.d);
      else if (f && d && !g) assign((f > 0) != (d > 0) ? p.g : -p.g);
      else if (g && d && !f) assign((g > 0) != (d > 0) ? p.f : -p.f);
    }
    return true;
  }
  void decide(int lit) {
    flush();
    P.notify_new_decision_level();
    lim.push_back(trail.size());
    assign(lit);
  }
  void backtrack(size_t to) {
    if (to >= lim.size()) return;
    while (trail.size() > lim[to]) {
      val[trail.back()] = 0;
      trail.pop_back();
    }
    lim.resize(to);
    if (notified > trail.size()) notified = trail.size(); // never notified: dropped
    P.notify_backtrack(to);
  }
  int ask() {
    flush();
    return P.cb_decide();
  }
  // External propagation as CaDiCaL runs it: notify, ask for an implied
  // literal and assign it, until there is none.  Returns the literal that
  // was already false (a conflict found by the propagator; its reason clause
  // is fetched as CaDiCaL would), or 0.
  int extprop() {
    for (;;) {
      flush();
      const int lit = P.cb_propagate();
      if (!lit) return 0;
      const int v = std::abs(lit);
      if (!val[v]) assign(lit);
      else if ((val[v] > 0) != (lit > 0)) {
        while (P.cb_add_reason_clause_lit(lit)) {}
        return lit;
      }
    }
  }
};

static const Adder &adder(const Model &M, char kind, int step) {
  for (const Adder &ad : M.adders)
    if (!ad.virt && ad.kind == kind && ad.step == step) return ad;
  fprintf(stderr, "no addition %c of step %d\n", kind, step);
  exit(2);
}

static WordPB word_of(const int *pbs) {
  WordPB w;
  for (int j = 0; j < 32; j++) w[j] = pbs[j];
  return w;
}

// Conditions of a word: `fill` on every bit except the listed (bit, char).
static std::string conds(char fill, std::initializer_list<std::pair<int, char>> bits = {}) {
  std::string s(32, fill);
  for (auto &b : bits) s[31 - b.first] = b.second;
  return s;
}

// Assign the conditions of a word at the current level (string index 0 is
// bit 31): '?' leaves the bit open, '-' d=0, 'x' d=1, 'u' f=1 g=0, 'n' f=0
// g=1, '0' and '1' both values.
static void set_word(Sim &S, const WordPB &w, const std::string &c) {
  for (int b = 0; b < 32; b++) {
    const PairBit &p = S.M.pb[w[b]];
    switch (c[31 - b]) {
    case '-': S.assign(-p.d); break;
    case 'x': S.assign(p.d); break;
    case 'u': S.assign(p.f); S.assign(-p.g); break;
    case 'n': S.assign(-p.f); S.assign(p.g); break;
    case '0': S.assign(-p.f); S.assign(-p.g); break;
    case '1': S.assign(p.f); S.assign(p.g); break;
    default: break;
    }
  }
}

// Every operand and output word of every real addition, once each.
static std::vector<WordPB> all_words(const Model &M) {
  std::vector<WordPB> r;
  std::set<int> seen;
  auto add = [&](const int *pbs) {
    if (seen.insert(pbs[0]).second) r.push_back(word_of(pbs));
  };
  for (const Adder &ad : M.adders) {
    if (ad.virt) continue;
    for (int k = 0; k < ad.n; k++) add(ad.op[k]);
    add(ad.z);
  }
  return r;
}

static PropOptions options(int mode, bool bt = false, bool msb = false, bool rearm = false, bool hyp = false) {
  PropOptions o;
  o.ww = mode;
  o.selfcheck = true; // ww_visit compares its word conditions with the trail
#ifndef WW_HARNESS_BASELINE
  o.ww_bt_clear = bt;
  o.ww_msb_first = msb;
  o.ww_rearm = rearm;
  o.ww_prune_hyp = hyp;
#else
  (void) bt;
  (void) msb;
  (void) rearm;
  (void) hyp;
#endif
  return o;
}

static std::string lit_name(const Model &M, int lit) {
  if (!lit) return "0 (no word-wise decision)";
  const int v = std::abs(lit), code = M.var_pb[v];
  static const char *R = "fgd";
  char b[96];
  snprintf(b, sizeof b, "%s%c of pair bit %d (var %d)", lit > 0 ? "+" : "-", code >= 0 ? R[code & 3] : '?',
           code >= 0 ? code >> 2 : -1, v);
  return b;
}

// ---------------------------------------------------------------------------
// One simulated run.  The root fixes a random characteristic: most A, E and W
// words without differences, some with a few u/n/x, some partly open;
// intermediate words mostly open.  Then: ask for a decision (the solver's own
// when the propagator has none), a few implied literals, and now and then a
// conflict (backtrack to a lower level plus one learnt literal), a restart,
// or a new cube of 1-3 assumption levels after level 0.
// ---------------------------------------------------------------------------
struct TraceResult {
  unsigned long long calls, visits, derived, ww_decisions, nonzero, restarts, cubes, conflicts, hash;
  unsigned long long ticks; // rdtsc ticks inside the word-wise decisions (not printed: not deterministic)
};

// Full-scan audit of a run: at every `every`-th decision call, the decision
// of a scan of all additions -- a fresh propagator with the same options,
// told the current assignment at level 0 -- next to the run's own.  In modes
// 3 and 4 the fresh one has --ww-rearm, so every addition starts marked;
// in modes 1 and 2 it marks every addition the assignment touches, and in
// these runs the root assignment touches every addition (checked).  The
// audit leaves the run itself unchanged.
struct Audit {
  long every = 1;
  bool exact = false; // CHECK that the run decides as the scan does (--ww-rearm)
  unsigned long long calls = 0, eligible = 0, agree = 0, missed = 0, other = 0, spurious = 0;
};

static int full_scan(const Model &M, const PropOptions &o, const Sim &S) {
  PropOptions f = o;
  f.selfcheck = false;
#ifndef WW_HARNESS_BASELINE
  f.ww_bt_clear = false;
  f.ww_rearm = f.ww >= 3;
#endif
  CaDiCaL::Solver solver;
  ShaProp R(&solver, M, f);
  std::vector<int> lits;
  for (int v : S.trail) lits.push_back(S.val[v] > 0 ? v : -v);
  R.notify_assignment(lits);
  return R.cb_decide();
}

static bool every_addition_touched(const Model &M, const Sim &S) {
  for (const Adder &ad : M.adders) {
    if (ad.virt || !strchr("WAET", ad.kind)) continue;
    bool touched = false;
    auto word = [&](const int *pbs) {
      for (int j = 0; j < 32; j++) touched |= S.val[M.pb[pbs[j]].d] != 0;
    };
    for (int k = 0; k < ad.n; k++) word(ad.op[k]);
    word(ad.z);
    if (!touched) return false;
  }
  return true;
}

static void audit_call(const Model &M, const PropOptions &o, const Sim &S, int lit, Audit &a) {
  const int ref = full_scan(M, o, S);
  a.calls++;
  if (ref) a.eligible++;
  if (lit == ref) a.agree++;
  else if (!lit) a.missed++;
  else if (!ref) a.spurious++;
  else a.other++;
  CHECK(ref || !lit, "audit: decided %s where a scan of all additions finds nothing", lit_name(M, lit).c_str());
  if (a.exact)
    CHECK(lit == ref, "audit: decided %s where a scan of all additions decides %s", lit_name(M, lit).c_str(),
          lit_name(M, ref).c_str());
}

static TraceResult trace(const Model &M, const PropOptions &o, unsigned long long seed, long n,
                         Audit *audit = nullptr) {
  CaDiCaL::Solver solver;
  ShaProp P(&solver, M, o);
  Sim S(M, P);
  std::mt19937_64 rng(seed);
  std::vector<int> vars;
  for (size_t v = 1; v < M.var_pb.size(); v++)
    if (M.var_pb[v] >= 0) vars.push_back((int) v);
  auto rnd_lit = [&](int v) {
    const bool diff = (M.var_pb[v] & 3) == 2;
    return (diff ? rng() % 100 < 15 : rng() % 2) ? v : -v;
  };
  auto rnd_free = [&]() {
    for (int tries = 0; tries < 64; tries++) {
      const int v = vars[rng() % vars.size()];
      if (!S.val[v]) return rnd_lit(v);
    }
    return 0;
  };
  std::set<int> state_word;
  for (const WordPB &w : M.A) state_word.insert(w[0]);
  for (const WordPB &w : M.E) state_word.insert(w[0]);
  for (const WordPB &w : M.W) state_word.insert(w[0]);
  for (const WordPB &w : all_words(M)) {
    const unsigned r = (unsigned) (rng() % 10);
    std::string c(32, '?');
    if (state_word.count(w[0])) {
      for (int b = 0; b < 32; b++) c[b] = '-';
      if (r >= 5 && r < 8)
        for (int k = 1 + (int) (rng() % 3); k > 0; k--) c[rng() % 32] = "unx"[rng() % 3];
      else if (r >= 8)
        for (int k = 1 + (int) (rng() % 8); k > 0; k--) c[rng() % 32] = '?';
    } else if (r < 3)
      c = std::string(32, '-');
    set_word(S, w, c);
  }
  if (audit) CHECK(every_addition_touched(M, S), "audit: the root assignment leaves an addition untouched");
  TraceResult t = {};
  uint64_t h = 1469598103934665603ULL;
  for (long it = 0; it < n; it++) {
    int lit = S.ask();
    if (audit && it % audit->every == 0) audit_call(M, o, S, lit, *audit);
    h = (h ^ (uint64_t) (uint32_t) lit) * 1099511628211ULL;
    if (lit) t.nonzero++;
    else lit = rnd_free();
    if (!lit) { // (almost) everything assigned: start over
      S.backtrack(0);
      t.restarts++;
      continue;
    }
    S.decide(lit);
    for (int k = (int) (rng() % 4); k > 0; k--)
      if (const int l = rnd_free()) S.assign(l);
    if (rng() % 3) S.flush(); // the propagator was called before any conflict
    const unsigned r = (unsigned) (rng() % 100);
    if (r < 12 && S.level() > 0) {
      S.backtrack((size_t) (rng() % S.level()));
      if (const int l = rnd_free()) S.assign(l); // the learnt clause's literal
      t.conflicts++;
    } else if (r < 14) {
      S.backtrack(0);
      t.restarts++;
    } else if (r < 15) {
      S.backtrack(0);
      for (int k = 1 + (int) (rng() % 3); k > 0; k--)
        if (const int l = rnd_free()) S.decide(l);
      t.cubes++;
    }
  }
  t.calls = P.stats.ww_calls;
  t.visits = P.stats.ww_visits;
  t.derived = P.stats.ww_derived;
  t.ww_decisions = P.stats.ww_decisions;
  t.hash = h;
  t.ticks = P.stats.ticks_ww;
  return t;
}

static void print_trace(int mode, unsigned long long seed, long n, bool bt, bool msb, bool rearm, bool hyp,
                        const TraceResult &t) {
  printf("trace mode=%d%s%s%s%s seed=%llu calls=%llu ww_decisions=%llu (nonzero %llu) visits=%llu derived=%llu "
         "conflicts=%llu restarts=%llu cubes=%llu decisions_hash=%016llx\n",
         mode, bt ? " bt-clear" : "", msb ? " msb-first" : "", rearm ? " rearm" : "", hyp ? " prune-hyp" : "", seed,
         t.calls, t.ww_decisions,
         t.nonzero, t.visits, t.derived, t.conflicts, t.restarts, t.cubes, t.hash);
  (void) n;
}

#ifndef WW_HARNESS_BASELINE
// The configurations that bench and audit compare.
struct Config { int mode; bool bt, msb, rearm, hyp; };
static const Config CONFIGS[] = {
    {1, false, false, false, false}, {2, false, false, false, false}, {3, false, false, false, false},
    {3, true, false, false, false},  {3, false, true, false, false},  {3, false, false, true, false},
    {3, false, false, false, true},  {4, false, false, false, false}, {4, true, false, false, false},
    {4, false, true, false, false},  {4, false, false, true, false},  {4, false, false, false, true}};
static std::string cname(const Config &c) {
  return "mode " + std::to_string(c.mode) + (c.bt ? " bt-clear" : "") + (c.msb ? " msb-first" : "") +
         (c.rearm ? " rearm" : "") + (c.hyp ? " prune-hyp" : "");
}

// ---------------------------------------------------------------------------
// bench: the engine per mode on identical random inputs, then the word-wise
// part of cb_decide (rdtsc ticks, calibrated against the steady clock) in the
// simulated runs of trace().  A smoke test of cost and activity only: the
// simulated search is random, so it says nothing about how well a mode steers
// a real one.
// ---------------------------------------------------------------------------
static double ticks_per_ns() {
  using namespace std::chrono;
  const uint64_t t0 = __rdtsc();
  const auto w0 = steady_clock::now();
  while (duration<double>(steady_clock::now() - w0).count() < 0.05) {}
  return (double) (__rdtsc() - t0) / duration<double, std::nano>(steady_clock::now() - w0).count();
}

static void bench(const Model &M, long n) {
  using namespace std::chrono;
  std::mt19937_64 rng(7);
  auto rnd_word = [&]() {
    WwWord w;
    const unsigned dens = 1 + (unsigned) (rng() % 40); // percent of open bits
    for (int b = 0; b < 32; b++) {
      const uint32_t m = 1u << b;
      const unsigned r = (unsigned) (rng() % 100);
      if (r < dens) (rng() % 2 ? w.q : w.x) |= m;
      else if (r < dens + 5) (rng() % 2 ? w.u : w.n) |= m;
    }
    return w;
  };
  // The difference of one random pair of values that the conditions allow:
  // a target with a solution (a random target seldom has one, and pruning
  // then stops early).
  auto feasible = [&](const WwWord *w, int nw) {
    uint32_t t = 0;
    for (int i = 0; i < nw; i++)
      for (int b = 0; b < 32; b++) {
        const uint32_t m = 1u << b;
        int d = 0;
        if (w[i].u & m) d = 1;
        else if (w[i].n & m) d = -1;
        else if (w[i].x & m) d = rng() % 2 ? 1 : -1;
        else if (w[i].q & m) d = (int) (rng() % 3) - 1;
        t += d > 0 ? m : d < 0 ? 0u - m : 0u;
      }
    return t;
  };
  const long K = 200000;
  std::vector<WwWord> words((size_t) K * 6);
  std::vector<uint32_t> rnd_target((size_t) K), sat_target((size_t) K);
  for (auto &w : words) w = rnd_word();
  for (long i = 0; i < K; i++) {
    rnd_target[(size_t) i] = (uint32_t) rng();
    sat_target[(size_t) i] = feasible(&words[(size_t) i * 6], 1 + (int) (i & 1));
  }
  static const int NIN[4] = {4, 3, 2, 5};
  static const unsigned PLUS[4] = {0x1A, 0x08, 0x05, 0x11};
  for (int mode = 1; mode <= 4; mode++) {
    WwDerived out[2];
    int idx[2];
    uint64_t sink = 0;
    double tp[2];
    for (int s = 0; s < 2; s++) {
      const std::vector<uint32_t> &target = s ? sat_target : rnd_target;
      const auto t0 = steady_clock::now();
      for (long i = 0; i < K; i++) {
        ww_propagate(&words[(size_t) i * 6], 1 + (int) (i & 1), target[(size_t) i], mode, out);
        sink += out[0].u ^ out[0].n ^ out[0].dash ^ out[0].x;
      }
      tp[s] = duration<double, std::nano>(steady_clock::now() - t0).count() / K;
    }
    long derived = 0;
    const auto t0 = steady_clock::now();
    for (long i = 0; i < K; i++) {
      const int nd = ww_addition(&words[(size_t) i * 6], NIN[i & 3], PLUS[i & 3], mode, idx, out);
      derived += nd > 0;
      sink += nd ? out[0].u ^ out[0].dash : 0;
    }
    const double ta = duration<double, std::nano>(steady_clock::now() - t0).count() / K;
    printf("bench engine mode %d: ww_propagate %.0f ns/call (random targets), %.0f ns/call (feasible targets); "
           "ww_addition %.0f ns/call (%ld of %ld taken)  [%llx]\n",
           mode, tp[0], tp[1], ta, derived, K, (unsigned long long) (sink & 0xF));
  }
  const double tpn = ticks_per_ns();
  for (const Config &c : CONFIGS) {
    unsigned long long calls = 0, dec = 0, visits = 0, ticks = 0;
    for (unsigned long long seed = 1; seed <= 3; seed++) {
      PropOptions o = options(c.mode, c.bt, c.msb, c.rearm, c.hyp);
      o.selfcheck = false;
      const TraceResult t = trace(M, o, seed, n);
      calls += t.calls;
      dec += t.ww_decisions;
      visits += t.visits;
      ticks += t.ticks;
    }
    printf("bench sim %s: %llu calls, %.3f word-wise decisions per call, %.2f visits per call, %.0f ns per call\n",
           cname(c).c_str(), calls, (double) dec / (double) calls, (double) visits / (double) calls,
           (double) ticks / tpn / (double) calls);
  }
}

// audit: how often each mode's word-wise decision differs from a full scan's
// in the simulated runs (missed: none where a scan finds one; other: a later
// addition's while an earlier one could decide).  With --ww-rearm every call
// must agree.
static Audit audit_runs(const Model &M, const Config &c, long n, long every, int seeds) {
  Audit a;
  a.every = every;
  a.exact = c.rearm;
  for (unsigned long long seed = 1; seed <= (unsigned long long) seeds; seed++) {
    PropOptions o = options(c.mode, c.bt, c.msb, c.rearm, c.hyp);
    o.selfcheck = false;
    trace(M, o, seed, n, &a);
  }
  return a;
}

static void print_audit(const Config &c, const Audit &a) {
  printf("audit %s: %llu calls audited, %llu where a full scan decides: %llu missed (%.1f%%), %llu another "
         "addition's (%.1f%%), %llu decided without one\n",
         cname(c).c_str(), a.calls, a.eligible, a.missed,
         a.eligible ? 100.0 * (double) a.missed / (double) a.eligible : 0.0, a.other,
         a.eligible ? 100.0 * (double) a.other / (double) a.eligible : 0.0, a.spurious);
}

// ---------------------------------------------------------------------------
// Targeted tests.  Step 0 of the model: E[4] = A[0] + T[0] ("+.+"), A[4] =
// T[0] + Sigma0 + Maj.  A[4] gets no difference so that the A addition of
// step 0 is complete and skipped; the E addition of step 0 is then the first
// marked one that can yield a decision (W additions read none of these words,
// A additions come before E additions, step 0 before step 4).
// ---------------------------------------------------------------------------
struct Rig {
  CaDiCaL::Solver solver;
  ShaProp P;
  Sim S;
  Rig(const Model &M, const PropOptions &o) : P(&solver, M, o), S(M, P) {}
};

static void step0(Rig &R, const Model &M, const std::string &a0, const std::string &t0, const std::string &e4) {
  const Adder &E0 = adder(M, 'E', 0);
  set_word(R.S, M.A[0], a0);
  set_word(R.S, word_of(E0.op[1]), t0);
  set_word(R.S, M.A[4], conds('-'));
  set_word(R.S, M.E[4], e4);
}

static void test_pd(const Model &M) {
  const PairBit &p = M.pb[M.E[4][5]];
  // dE[4] = dA[0] = +32 and E[4] is '?' at bit 5: modes 1 and 3 derive 'n'
  // there (the low variable is 0; the published quirk), modes 2 and 4 'x'.
  // The original decides d first for a refined bit; the port of mode 1 skips
  // d for 'u' and 'n' and decides g.  Modes 3 and 4 decide d.
  for (int mode = 1; mode <= 4; mode++) {
    Rig R(M, options(mode));
    step0(R, M, conds('-', {{5, 'u'}}), conds('-'), conds('-', {{5, '?'}}));
    const int lit = R.S.ask(), want = mode == 1 ? p.g : p.d;
    CHECK(lit == want, "p.d polarity, '?' -> refined, mode %d: got %s, want %s", mode, lit_name(M, lit).c_str(),
          lit_name(M, want).c_str());
  }
  // The same with g already 0: mode 1 decides -f, which gives '0' (no
  // difference) where the sum needs one; modes 3 and 4 decide d.
  for (int mode = 1; mode <= 4; mode++) {
    Rig R(M, options(mode));
    step0(R, M, conds('-', {{5, 'u'}}), conds('-'), conds('-', {{5, '?'}}));
    R.S.assign(-p.g);
    const int lit = R.S.ask(), want = mode == 1 ? -p.f : p.d;
    CHECK(lit == want, "p.d polarity with g = 0, mode %d: got %s, want %s", mode, lit_name(M, lit).c_str(),
          lit_name(M, want).c_str());
  }
  // An 'x' refined to 'u' (d already 1): every mode decides g = 0 first.
  for (int mode = 1; mode <= 4; mode++) {
    Rig R(M, options(mode));
    step0(R, M, conds('-', {{5, 'u'}}), conds('-'), conds('-', {{5, 'x'}}));
    const int lit = R.S.ask();
    CHECK(lit == -p.g, "'x' -> 'u', mode %d: got %s, want %s", mode, lit_name(M, lit).c_str(),
          lit_name(M, -p.g).c_str());
  }
  // ... and to 'n' (dA[0] = -32): g = 1 first.
  for (int mode = 1; mode <= 4; mode++) {
    Rig R(M, options(mode));
    step0(R, M, conds('-', {{5, 'n'}}), conds('-'), conds('-', {{5, 'x'}}));
    const int lit = R.S.ask();
    CHECK(lit == p.g, "'x' -> 'n', mode %d: got %s, want %s", mode, lit_name(M, lit).c_str(),
          lit_name(M, p.g).c_str());
  }
}

static void test_inout(const Model &M) {
  // A[0] is open ('x' at bit 31, which has no variable) and so is the output
  // E[4] ('?' at bit 3, 'x' at bit 31); dT[0] = +8.  E[4] - A[0] = 8 forces
  // E[4] bit 3 to 'u'.  Modes 1 and 2 skip the addition (an open input with
  // the open output) and decide on E[8] = A[4] + T[4] instead; modes 3 and 4
  // derive 'u' (mode 3: 'n' on the negated word, swapped back) and decide d.
  const PairBit &p = M.pb[M.E[4][3]], &q = M.pb[M.E[8][0]];
  for (int mode = 1; mode <= 4; mode++) {
    Rig R(M, options(mode));
    step0(R, M, conds('-', {{31, 'x'}}), conds('-', {{3, 'u'}}), conds('-', {{3, '?'}, {31, 'x'}}));
    const int lit = R.S.ask(), want = mode <= 2 ? -q.d : p.d;
    CHECK(lit == want, "open input and open output, mode %d: got %s, want %s", mode, lit_name(M, lit).c_str(),
          lit_name(M, want).c_str());
  }
}

static void test_msb(const Model &M) {
  // dE[4] = +4 + 512 and E[4] is '?' at bits 2 and 9: both are refined.
  const PairBit &lo = M.pb[M.E[4][2]], &hi = M.pb[M.E[4][9]];
  struct Case { int mode; bool msb; int want; } cases[] = {
      {1, false, lo.g}, {3, false, lo.d}, {4, false, lo.d}, {3, true, hi.d}, {4, true, hi.d}};
  for (const Case &c : cases) {
    Rig R(M, options(c.mode, false, c.msb));
    step0(R, M, conds('-', {{2, 'u'}, {9, 'u'}}), conds('-'), conds('-', {{2, '?'}, {9, '?'}}));
    const int lit = R.S.ask();
    CHECK(lit == c.want, "bit order, mode %d%s: got %s, want %s", c.mode, c.msb ? " msb-first" : "",
          lit_name(M, lit).c_str(), lit_name(M, c.want).c_str());
  }
}

// No difference anywhere in the words of the additions (carries open):
// nothing is open, so a visit never yields a decision and the visits count
// the marked additions.
static void quiet(Rig &R, const Model &M, const std::set<int> &skip) {
  for (const WordPB &w : all_words(M))
    for (int b = 0; b < 32; b++)
      if (!skip.count(w[b])) R.S.assign(-M.pb[w[b]].d);
}
static void quiet(Rig &R, const Model &M, int skip_pb = -1) { quiet(R, M, std::set<int>{skip_pb}); }

// Visits of the next decision call: the additions marked since the last one
// (none of them yields a decision in these states).
static uint64_t visits_of_next_call(Rig &R, const Model &M, const char *what, int mode) {
  const uint64_t v0 = R.P.stats.ww_visits;
  const int lit = R.S.ask();
  CHECK(lit == 0, "%s, mode %d: unexpected decision %s", what, mode, lit_name(M, lit).c_str());
  return R.P.stats.ww_visits - v0;
}

static void test_marking(const Model &M) {
  const uint64_t nadd = (uint64_t) (M.steps - 16) + 3 * (uint64_t) M.steps; // W from step 16, A, E, T
  const Adder &E0 = adder(M, 'E', 0);
  for (int mode = 1; mode <= 4; mode++) {
    Rig R(M, options(mode));
    const bool clean = mode == 4;
    quiet(R, M);
    // the root assignments turned every '?' into '-': every addition marked
    uint64_t v = visits_of_next_call(R, M, "quiet model", mode);
    CHECK(v == nadd, "quiet model, mode %d: %llu visits, want %llu", mode, (unsigned long long) v,
          (unsigned long long) nadd);
    // '-' -> '1' on A[5] bit 3 (f decided, g follows from d = 0): the legacy
    // marking marks the two additions of A[5] (A of step 1, E of step 5)
    R.S.decide(M.pb[M.A[5][3]].f);
    v = visits_of_next_call(R, M, "dash -> 1 on A[5]", mode);
    CHECK(v == (clean ? 0u : 2u), "dash -> 1 on A[5], mode %d: %llu visits", mode, (unsigned long long) v);
    // the same on W[17] bit 6 (W of step 17, T of step 17)
    R.S.decide(-M.pb[M.W[17][6]].f);
    v = visits_of_next_call(R, M, "dash -> 0 on W[17]", mode);
    CHECK(v == (clean ? 0u : 2u), "dash -> 0 on W[17], mode %d: %llu visits", mode, (unsigned long long) v);
    // a carry of the E addition of step 0 (column 3), which the engine never
    // reads: the legacy marking marks that addition
    R.S.decide(M.pb[E0.t[3]].d);
    v = visits_of_next_call(R, M, "carry", mode);
    CHECK(v == (clean ? 0u : 1u), "carry, mode %d: %llu visits", mode, (unsigned long long) v);
    // backtracking marks nothing
    R.S.backtrack(0);
    v = visits_of_next_call(R, M, "after the backtrack", mode);
    CHECK(v == 0, "after the backtrack, mode %d: %llu visits", mode, (unsigned long long) v);
  }
}

static void test_dead(const Model &M) {
  // E[6] bit 1 (output of E of step 2, input of T of step 6) goes '?' -> 'x'
  // where E[6] = A[2] + T[2] needs no difference: bit 1 of the sum cannot be
  // made.  Modes 1 and 2 skip that column and solve the island above it
  // (the 'x' bit's variable, column 2) on its own: 'n', and they decide g.
  // Modes 3 and 4 stop at bit 1: both marked additions are visited (mode 4
  // marks '?' -> 'x' too) and neither yields a decision.  Then 'x' -> 'u'
  // makes E[6] a known word: two visits, nothing to derive, in every mode.
  const PairBit &p = M.pb[M.E[6][1]];
  for (int mode = 1; mode <= 4; mode++) {
    Rig R(M, options(mode));
    quiet(R, M, M.E[6][1]);
    while (R.S.ask()) {} // every marked addition visited ('?' at bit 1 yields decisions not taken)
    R.S.decide(p.d);
    const uint64_t v0 = R.P.stats.ww_visits;
    const int lit = R.S.ask();
    const uint64_t v = R.P.stats.ww_visits - v0;
    if (mode <= 2)
      CHECK(lit == p.g, "unsatisfiable bit, mode %d: got %s, want %s", mode, lit_name(M, lit).c_str(),
            lit_name(M, p.g).c_str());
    else
      CHECK(lit == 0 && v == 2, "unsatisfiable bit, mode %d: got %s after %llu visits, want none after 2", mode,
            lit_name(M, lit).c_str(), (unsigned long long) v);
    R.S.decide(p.f);
    const uint64_t vu = visits_of_next_call(R, M, "'x' -> 'u'", mode);
    CHECK(vu == 2, "'x' -> 'u', mode %d: %llu visits, want 2", mode, (unsigned long long) vu);
  }
}

static void test_bt_clear(const Model &M) {
  // Everything quiet but A[5] bit 3: the A addition of step 1 (output A[5])
  // derives '-' there and decides -d.  That decision is notified, a conflict
  // undoes it before the next decision call, and the marks it set are still
  // pending.  Without --ww-bt-clear they lead to the same decision again;
  // with it they are gone and the word-wise engine has none.  Modes 1 and 2
  // ignore the flag.
  const PairBit &p = M.pb[M.A[5][3]];
  struct Case { int mode; bool bt; int want; } cases[] = {
      {1, false, -p.d}, {2, false, -p.d}, {2, true, -p.d}, {3, false, -p.d}, {3, true, 0}, {4, false, -p.d}, {4, true, 0}};
  for (const Case &c : cases) {
    Rig R(M, options(c.mode, c.bt));
    quiet(R, M, M.A[5][3]);
    const int first = R.S.ask();
    CHECK(first == -p.d, "bt-clear setup, mode %d: got %s, want %s", c.mode, lit_name(M, first).c_str(),
          lit_name(M, -p.d).c_str());
    R.S.decide(first);
    R.S.flush();
    R.S.backtrack(0);
    const uint64_t v0 = R.P.stats.ww_visits;
    const int lit = R.S.ask();
    CHECK(lit == c.want, "after the backtrack, mode %d%s: got %s, want %s", c.mode, c.bt ? " bt-clear" : "",
          lit_name(M, lit).c_str(), lit_name(M, c.want).c_str());
    if (c.mode >= 3 && c.bt)
      CHECK(R.P.stats.ww_visits == v0, "bt-clear, mode %d: %llu visits after the backtrack", c.mode,
            (unsigned long long) (R.P.stats.ww_visits - v0));
  }
}

static void test_rearm(const Model &M) {
  const PairBit &p = M.pb[M.A[5][3]], &a40 = M.pb[M.A[4][0]];
  for (int mode = 1; mode <= 4; mode++)
    for (int rearm = 0; rearm <= 1; rearm++) {
      const bool on = rearm && mode >= 3; // modes 1 and 2 ignore the flag
      const char *tag = rearm ? " rearm" : "";
      // Nothing assigned: only --ww-rearm visits anything (every addition
      // starts marked).  The first addition that can decide is the A
      // addition of step 0: A[4] is open, its inputs are intermediate words
      // (all '?', read as '-'), so dA[4] = 0 and its bit 0 is '-'.
      {
        Rig R(M, options(mode, false, false, rearm));
        const int lit = R.S.ask(), want = on ? -a40.d : 0;
        CHECK(lit == want, "nothing assigned, mode %d%s: got %s, want %s", mode, tag, lit_name(M, lit).c_str(),
              lit_name(M, want).c_str());
      }
      // The solver backtracks before it tells us of the decision (a conflict
      // in its own propagation), three times.  Without --ww-rearm the A
      // addition of step 1 is spent after the first, the E addition of step
      // 5 (it reads A[5] too) decides the same once, and then nothing is
      // left; with it, the A addition of step 1 decides every time.
      {
        Rig R(M, options(mode, false, false, rearm));
        quiet(R, M, M.A[5][3]);
        for (int k = 0; k < 3; k++) {
          const int lit = R.S.ask(), want = on || k < 2 ? -p.d : 0;
          CHECK(lit == want, "decision %d never told, mode %d%s: got %s, want %s", k, mode, tag,
                lit_name(M, lit).c_str(), lit_name(M, want).c_str());
          if (!lit) break;
          R.S.decide(lit);
          R.S.backtrack(0);
        }
      }
      // A backtrack that only coarsens: the '-' is decided and told, every
      // marked addition is visited (nothing is left to decide), and then a
      // conflict undoes it.  A[5] bit 3 is '?' again, so the A addition of
      // step 1 could decide it again; only --ww-rearm marks it.  With
      // --ww-bt-clear as well (main rejects the pair), --ww-rearm wins.
      for (int bt = 0; bt <= rearm; bt++) {
        Rig R(M, options(mode, bt, false, rearm));
        quiet(R, M, M.A[5][3]);
        R.S.decide(R.S.ask());
        const int none = R.S.ask();
        CHECK(none == 0, "after the '-', mode %d%s%s: got %s, want none", mode, tag, bt ? " bt-clear" : "",
              lit_name(M, none).c_str());
        R.S.backtrack(0);
        const int lit = R.S.ask(), want = on ? -p.d : 0;
        CHECK(lit == want, "after a backtrack that only coarsens, mode %d%s%s: got %s, want %s", mode, tag,
              bt ? " bt-clear" : "", lit_name(M, lit).c_str(), lit_name(M, want).c_str());
      }
    }
}

static void test_prune_hyp(const Model &M) {
  // E[4] = A[0] + T[0], the E addition of step 0: A[0] is 'u' at bits 2 and
  // 10, T[0] (an intermediate word) '?' at bit 1, E[4] '?' at bit 2, and
  // everything else quiet.  T[0]'s '?' is read as '-', so dE[4] = 4 + 1024,
  // which E[4] cannot make: the sum dies at column 10.  Tail pruning keeps
  // the islands of columns 2 and 3 below it, and E[4] bit 2 is refined
  // (mode 4 'x', mode 3 'n'): d = 1.  --ww-prune-hyp drops them, since
  // T[0] may differ at bit 1, and the next marked addition that decides is
  // the T addition of step 4, which reads E[4] as an input and needs no
  // difference from it: '-' at bit 2, d = 0.  (The T addition of step 0
  // refines T[0] bit 1, an intermediate output, and decides nothing.)
  const Adder &E0 = adder(M, 'E', 0);
  const int t01 = E0.op[1][1];
  const PairBit &e = M.pb[M.E[4][2]];
  for (int mode = 3; mode <= 4; mode++)
    for (int hyp = 0; hyp <= 1; hyp++) {
      Rig R(M, options(mode, false, false, false, hyp));
      quiet(R, M, std::set<int>{M.A[0][2], M.A[0][10], t01, M.E[4][2]});
      for (int b : {2, 10}) {
        const PairBit &p = M.pb[M.A[0][b]];
        R.S.assign(p.f);
        R.S.assign(-p.g);
      }
      const uint64_t dead0 = R.P.stats.ww_dead;
      const int lit = R.S.ask(), want = hyp ? -e.d : e.d;
      CHECK(lit == want, "dead sum behind an intermediate '?', mode %d%s: got %s, want %s", mode,
            hyp ? " prune-hyp" : "", lit_name(M, lit).c_str(), lit_name(M, want).c_str());
      CHECK(R.P.stats.ww_dead - dead0 == 1, "dead sum behind an intermediate '?', mode %d%s: %llu dead sums, want 1",
            mode, hyp ? " prune-hyp" : "", (unsigned long long) (R.P.stats.ww_dead - dead0));
    }
}

// ---------------------------------------------------------------------------
// --char-profile: how much of the open state characteristic is fixed at each
// conflict.  The root gives every A and E bit no difference, except that
// A[11] bits 0..7 and E[12] bits 0..23 stay open (32 bits in two open words)
// and A[5] bit 9 is a difference without a sign: 33 open bits.  The buckets
// are sixteenths: of 33 bits, 2 fixed are bucket 0, 3 bucket 1, 8 bucket 3,
// 12 bucket 5, 13 and 14 bucket 6, 15 and 16 bucket 7, 20 bucket 9, 21
// bucket 10; of the 32 open differences, 12 are bucket 6 and 20 bucket 10.
// The hand-built runs observe only (the propagator would add implications of
// its own); the last one propagates for real.
// ---------------------------------------------------------------------------
static void profile_root(Rig &R, const Model &M) {
  for (size_t k = 0; k < M.A.size(); k++)
    for (const WordPB *w : {&M.A[k], &M.E[k]})
      for (int b = 0; b < 32; b++) {
        if ((w == &M.A[11] && b < 8) || (w == &M.E[12] && b < 24)) continue;
        const PairBit &p = M.pb[(*w)[b]];
        R.S.assign(w == &M.A[5] && b == 9 ? p.d : -p.d);
      }
}

// Three more decision levels, none with a difference: E[12] bits 0..7, then
// 8..e12-1, then A[11] bits 0..a11-1.  The propagator is told all of it.
static void profile_levels(Rig &R, const Model &M, int a11 = 8, int e12 = 12) {
  auto level = [&](const WordPB &w, int lo, int hi) {
    R.S.decide(-M.pb[w[lo]].d);
    for (int b = lo + 1; b < hi; b++) R.S.assign(-M.pb[w[b]].d);
  };
  level(M.E[12], 0, 8);
  level(M.E[12], 8, e12);
  level(M.A[11], 0, a11);
  R.S.flush();
}

// Unit propagation finds a conflict (CaDiCaL counts it), then backtracks.
static void bcp_conflict(Rig &R, size_t to) {
  R.solver.stub_conflicts++;
  R.S.backtrack(to);
}

// The search moves on: CaDiCaL asks for propagation (none here: observe-only).
static void forward(Rig &R) {
  R.S.flush();
  const int lit = R.P.cb_propagate();
  CHECK(lit == 0, "char-profile: an observe-only propagator propagates");
}

static uint64_t total(const uint64_t *h) {
  uint64_t s = 0;
  for (int i = 0; i < CharProfile::B; i++) s += h[i];
  return s;
}

#define U(x) ((unsigned long long) (x))

static void test_char_profile(const Model &M) {
  PropOptions o = options(0);
  o.propagate = false;
  o.char_profile = true;
  o.char_window = 2;
  {
    Rig R(M, o);
    profile_root(R, M);
    profile_levels(R, M);
    {
      const CharProfile &p = R.P.char_profile();
      CHECK(p.open_bits == 33 && p.xor_open_bits == 32 && p.words == std::vector<std::string>({"A11", "E12"}),
            "char-profile: %d open bits, %d open differences, %zu open words; want 33, 32, 2 (A11 E12)", p.open_bits,
            p.xor_open_bits, p.words.size());
      CHECK(p.conflicts == 0 && !p.reference, "char-profile: %llu conflicts before any", U(p.conflicts));
    }
    // 20 bits fixed at the conflict, 12 of them below level 3, A[11] complete;
    // 8 left after the backjump.  Then the search moves on and restarts: the
    // restart is no conflict and no part of this one.
    bcp_conflict(R, 1);
    forward(R);
    R.S.backtrack(0);
    {
      const CharProfile &p = R.P.char_profile();
      CHECK(p.conflicts == 1 && p.clashes == 0 && p.other_backtracks == 1, "char-profile: %llu conflicts, %llu "
            "clashes, %llu other backtracks; want 1, 0, 1", U(p.conflicts), U(p.clashes), U(p.other_backtracks));
      CHECK(p.fixed_at[9] == 1 && p.fixed_below[5] == 1 && p.fixed_after[3] == 1 && p.joint_after[9][3] == 1 &&
            p.xor_at[10] == 1, "char-profile: the first conflict is not in buckets 9 (at), 5 (below), 3 (after), 10 (xor)");
      CHECK(p.words_at.size() == 3 && p.words_at[1] == 1 && p.words_after[0] == 1 && p.words_xor_at[1] == 1,
            "char-profile: the first conflict does not have 1 complete word, then 0");
    }
    // conflicts CaDiCaL counts where we see nothing (its inprocessing), then
    // the search moves on and restarts: no conflict of ours
    R.solver.stub_conflicts += 5;
    forward(R);
    profile_levels(R, M);
    R.S.backtrack(0);
    CHECK(R.P.char_profile().conflicts == 1 && R.P.char_profile().other_backtracks == 2,
          "char-profile: a restart after conflicts counted elsewhere: %llu conflicts, %llu other backtracks; want 1, 2",
          U(R.P.char_profile().conflicts), U(R.P.char_profile().other_backtracks));
    // one conflict that backtracks twice: the state after the second counts
    profile_levels(R, M);
    R.solver.stub_conflicts++;
    R.S.backtrack(2);
    R.S.backtrack(1);
    forward(R);
    {
      const CharProfile &p = R.P.char_profile();
      CHECK(p.conflicts == 2 && p.fixed_at[9] == 2 && p.fixed_after[3] == 2 && p.fixed_after[5] == 0 &&
            p.other_backtracks == 2 && p.continued == 1, "char-profile: two backtracks of one conflict: %llu "
            "conflicts, %llu further backtracks, after-buckets 3: %llu, 5: %llu", U(p.conflicts), U(p.continued),
            U(p.fixed_after[3]), U(p.fixed_after[5]));
    }
    // two conflicts with no callback between them: 20 -> 12, then 12 -> 8
    R.S.backtrack(0);
    profile_levels(R, M);
    bcp_conflict(R, 2);
    bcp_conflict(R, 1);
    forward(R);
    {
      const CharProfile &p = R.P.char_profile();
      CHECK(p.conflicts == 4 && p.fixed_at[9] == 3 && p.fixed_at[5] == 1 && p.joint_after[9][5] == 1 &&
            p.joint_after[5][3] == 1, "char-profile: two conflicts back to back: %llu conflicts", U(p.conflicts));
    }
    // the sign of A[5] bit 9 decided first: one more bit fixed, 21 at the conflict, 1 after
    R.S.backtrack(0);
    R.S.decide(M.pb[M.A[5][9]].f);
    profile_levels(R, M);
    bcp_conflict(R, 1);
    forward(R);
    {
      // (of the open differences, 20 of 32 were assigned at four conflicts and 12 at one)
      const CharProfile &p = R.P.char_profile();
      CHECK(p.conflicts == 5 && p.fixed_at[10] == 1 && p.joint_after[10][0] == 1 && p.xor_at[10] == 4 && p.xor_at[6] == 1,
            "char-profile: the sign bit: %llu conflicts, at-bucket 10: %llu, xor-buckets 10: %llu, 6: %llu",
            U(p.conflicts), U(p.fixed_at[10]), U(p.xor_at[10]), U(p.xor_at[6]));
    }
    // where the top level begins: 13 bits below it (bucket 6; 12 would be 5), one more at it.
    // Below the top level so far: 12, 12, 12, then 8 (the second of the two back to back, at
    // level 2), then 13 (the sign bit and levels of 8 and 4 under the last one).
    R.S.backtrack(0);
    profile_levels(R, M, 1, 13);
    bcp_conflict(R, 2);
    forward(R);
    {
      const CharProfile &p = R.P.char_profile();
      CHECK(p.conflicts == 6 && p.fixed_at[6] == 1 && p.fixed_below[6] == 2 && p.fixed_below[5] == 3 &&
            p.fixed_below[3] == 1,
            "char-profile: the top level's first bit: below-buckets 6: %llu, 5: %llu, 3: %llu; want 2, 3, 1",
            U(p.fixed_below[6]), U(p.fixed_below[5]), U(p.fixed_below[3]));
    }
    // A[11] bit 4 a difference without a sign, then the levels: every
    // difference of A[11] is assigned, but the word is not complete.  A[11]
    // was complete at 4 of the 6 conflicts before (not at the second of the
    // two back to back, nor at the last one).
    R.S.backtrack(0);
    R.S.decide(M.pb[M.A[11][4]].d);
    profile_levels(R, M);
    bcp_conflict(R, 1);
    forward(R);
    {
      const CharProfile &p = R.P.char_profile();
      CHECK(p.conflicts == 7 && p.words_at[1] == 4 && p.words_at[0] == 3 && p.words_xor_at[1] == 5 &&
            p.words_xor_at[0] == 2 && p.fixed_at[9] == 4,
            "char-profile: a word with an unsigned difference: complete at %llu conflicts, differences assigned at "
            "%llu; want 4 and 5", U(p.words_at[1]), U(p.words_xor_at[1]));
      // the histograms account for every conflict, and so do the windows of 2
      uint64_t in_windows = 0, in_words = 0;
      size_t consistent = 0;
      for (const CharProfile::Window &w : p.windows) {
        in_windows += w.n;
        consistent += total(w.fixed_at) == w.n;
      }
      for (uint64_t x : p.words_at) in_words += x;
      CHECK(total(p.fixed_at) == 7 && total(p.fixed_after) == 7 && total(p.fixed_below) == 7 && total(p.xor_at) == 7 &&
            in_words == 7 && p.windows.size() == 4 && in_windows == 7 && consistent == 4 && p.windows[0].n == 2 &&
            p.windows[2].n == 2 && p.windows[3].n == 1 && p.other_backtracks == 6 && p.continued == 1 &&
            R.P.stats.backtracks == p.conflicts + p.continued + p.other_backtracks,
            "char-profile: the histograms or the %zu windows do not add up to 7 conflicts", p.windows.size());
    }
  }
  // Against a reference: no difference in any open bit except A[11] bit 3
  // ('u'); A[5] bit 9 is 'n'.  E[12] bit 23 is missing from it, and it claims
  // a difference in A[0] bit 0, which the root fixes to none.
  {
    PropOptions r = o;
    for (int b = 0; b < 8; b++) r.char_reference.push_back(b == 3 ? M.pb[M.A[11][b]].d : -M.pb[M.A[11][b]].d);
    r.char_reference.push_back(M.pb[M.A[11][3]].f);
    for (int b = 0; b < 23; b++) r.char_reference.push_back(-M.pb[M.E[12][b]].d);
    r.char_reference.push_back(M.pb[M.A[5][9]].d);
    r.char_reference.push_back(-M.pb[M.A[5][9]].f);
    r.char_reference.push_back(M.pb[M.A[0][0]].d);
    Rig R(M, r);
    profile_root(R, M);
    // level 3 gives A[11] bit 3 no difference: wrong, after 12 + 3 right bits
    profile_levels(R, M);
    bcp_conflict(R, 2);
    forward(R);
    {
      const CharProfile &p = R.P.char_profile();
      CHECK(p.reference && p.ref_missing == 1 && p.ref_root_conflicts == 1, "char-profile reference: %d open bits "
            "without one, %d root bits against it; want 1 and 1", p.ref_missing, p.ref_root_conflicts);
      CHECK(p.conflicts == 1 && p.wrong[1] == 1 && p.on_path == 0 && p.good_prefix[7] == 1 && p.joint_good[9][7] == 1,
            "char-profile reference: a wrong difference: wrong[1] %llu, on path %llu, good-prefix bucket 7: %llu",
            U(p.wrong[1]), U(p.on_path), U(p.good_prefix[7]));
    }
    // without that bit: nothing wrong, which counts in the last bucket of the good prefix
    R.S.backtrack(0);
    profile_levels(R, M, 3);
    bcp_conflict(R, 2);
    forward(R);
    {
      const CharProfile &p = R.P.char_profile();
      CHECK(p.conflicts == 2 && p.wrong[0] == 1 && p.on_path == 1 && p.good_prefix[7] == 1 && p.good_prefix[16] == 1 &&
            p.joint_good[7][16] == 1,
            "char-profile reference: nothing wrong: wrong[0] %llu, on path %llu, good-prefix buckets 7: %llu, 16: %llu",
            U(p.wrong[0]), U(p.on_path), U(p.good_prefix[7]), U(p.good_prefix[16]));
    }
    // a wrong sign decided first ('u' for the reference's 'n'): the 15 bits fixed after it are not in the good prefix
    R.S.backtrack(0);
    R.S.decide(M.pb[M.A[5][9]].f);
    profile_levels(R, M, 3);
    bcp_conflict(R, 1);
    forward(R);
    {
      const CharProfile &p = R.P.char_profile();
      CHECK(p.conflicts == 3 && p.wrong[1] == 2 && p.on_path == 1 && p.good_prefix[0] == 1 && p.joint_good[7][0] == 1 &&
            p.windows.size() == 2 && p.windows[0].on_path == 1 && p.windows[1].on_path == 0 &&
            total(p.windows[0].good_prefix) == 2,
            "char-profile reference: a wrong sign: wrong[1] %llu, good-prefix bucket 0: %llu", U(p.wrong[1]),
            U(p.good_prefix[0]));
    }
    // a difference where the reference has none, decided first and still
    // without a sign: not fixed, but wrong, and nothing after it is good
    R.S.backtrack(0);
    R.S.decide(M.pb[M.E[12][5]].d);
    profile_levels(R, M, 3);
    bcp_conflict(R, 1);
    forward(R);
    {
      const CharProfile &p = R.P.char_profile();
      CHECK(p.conflicts == 4 && p.fixed_at[6] == 1 && p.wrong[1] == 3 && p.on_path == 1 && p.good_prefix[0] == 2,
            "char-profile reference: a wrong difference without a sign: at-bucket 6: %llu, wrong[1] %llu, good-prefix "
            "bucket 0: %llu", U(p.fixed_at[6]), U(p.wrong[1]), U(p.good_prefix[0]));
    }
  }
  // The wrong bit itself is not in the good prefix: E[12] bit 2 is 'u' in
  // this reference and is the third bit fixed, so 2 good bits (bucket 0; 3
  // would be bucket 1).  This reference is complete and agrees with the root.
  {
    PropOptions r = o;
    for (int b = 0; b < 8; b++) r.char_reference.push_back(-M.pb[M.A[11][b]].d);
    for (int b = 0; b < 24; b++) r.char_reference.push_back(b == 2 ? M.pb[M.E[12][b]].d : -M.pb[M.E[12][b]].d);
    r.char_reference.push_back(M.pb[M.E[12][2]].f);
    r.char_reference.push_back(M.pb[M.A[5][9]].d);
    r.char_reference.push_back(-M.pb[M.A[5][9]].f);
    Rig R(M, r);
    profile_root(R, M);
    profile_levels(R, M);
    bcp_conflict(R, 2);
    forward(R);
    const CharProfile &p = R.P.char_profile();
    CHECK(p.ref_missing == 0 && p.ref_root_conflicts == 0 && p.conflicts == 1 && p.wrong[1] == 1 && p.good_prefix[0] == 1,
          "char-profile reference: the wrong bit in the good prefix: good-prefix buckets 0: %llu, 1: %llu",
          U(p.good_prefix[0]), U(p.good_prefix[1]));
  }
  // A sign that comes later than its difference: E[12] bit 20 is 'n' in this
  // reference.  Its difference is decided first; then 12 bits in two levels;
  // then, at the top level, A[11] bit 0 and the wrong sign 'u'.  The bit is
  // fixed, and wrong, only from the sign on: 12 bits below the top level
  // (bucket 5; 13 would be 6), 13 in the good prefix (bucket 6; not 0).
  {
    PropOptions r = o;
    for (int b = 0; b < 8; b++) r.char_reference.push_back(-M.pb[M.A[11][b]].d);
    for (int b = 0; b < 24; b++) r.char_reference.push_back(b == 20 ? M.pb[M.E[12][b]].d : -M.pb[M.E[12][b]].d);
    r.char_reference.push_back(-M.pb[M.E[12][20]].f);
    r.char_reference.push_back(M.pb[M.A[5][9]].d);
    r.char_reference.push_back(-M.pb[M.A[5][9]].f);
    Rig R(M, r);
    profile_root(R, M);
    R.S.decide(M.pb[M.E[12][20]].d);
    profile_levels(R, M, 1);
    R.S.assign(M.pb[M.E[12][20]].f);
    R.S.flush();
    bcp_conflict(R, 1);
    forward(R);
    const CharProfile &p = R.P.char_profile();
    CHECK(p.conflicts == 1 && p.fixed_at[6] == 1 && p.fixed_below[5] == 1 && p.wrong[1] == 1 && p.good_prefix[6] == 1,
          "char-profile reference: a sign after its difference: at-bucket 6: %llu, below-bucket 5: %llu, good-prefix "
          "bucket 6: %llu", U(p.fixed_at[6]), U(p.fixed_below[5]), U(p.good_prefix[6]));
  }
  // A conflict the propagator finds itself: the first message's Sigma0 bit 0
  // of step 0 is 1 where its three A[3] bits are 0.  CaDiCaL's conflict
  // counter does not move; the false literal from cb_propagate is the sign.
  // (No word has a difference here, so nothing is open: the test is of the
  // counting only.)
  {
    PropOptions c = options(0);
    c.char_profile = true;
    Rig R(M, c);
    int out = 0;
    for (const Fn3Col &col : M.cols)
      if (col.fn == FN_XOR3 && col.in[0] == M.A[3][2] && col.in[1] == M.A[3][13] && col.in[2] == M.A[3][22]) out = col.out;
    quiet(R, M);
    const int root = R.S.extprop();
    CHECK(out && root == 0, "char-profile clash: Sigma0 column %s, root propagation gave %s", out ? "found" : "missing",
          lit_name(M, root).c_str());
    R.S.decide(-M.pb[M.A[3][2]].f);
    R.S.assign(-M.pb[M.A[3][13]].f);
    R.S.assign(-M.pb[M.A[3][22]].f);
    R.S.assign(M.pb[out].f);
    const int clash = R.S.extprop();
    R.S.backtrack(0);
    const int after = R.S.extprop();
    R.S.decide(-M.pb[M.A[3][2]].f);
    R.S.backtrack(0); // a restart
    const CharProfile &p = R.P.char_profile();
    CHECK(clash != 0 && after == 0 && p.conflicts == 1 && p.clashes == 1 && p.other_backtracks == 1 &&
          R.solver.stub_conflicts == 0,
          "char-profile clash: literal %s, %llu conflicts, %llu clashes, %llu other backtracks; want 1, 1, 1",
          lit_name(M, clash).c_str(), U(p.conflicts), U(p.clashes), U(p.other_backtracks));
  }
  // Off, it counts nothing; on, the simulated runs take the same decisions.
  {
    Rig R(M, options(0));
    profile_root(R, M);
    profile_levels(R, M);
    bcp_conflict(R, 1);
    CHECK(R.P.char_profile().conflicts == 0 && R.P.char_profile().open_bits == 0, "char-profile: counts while off");
    for (int mode = 0; mode <= 4; mode++) {
      PropOptions a = options(mode), b = options(mode);
      b.char_profile = true;
      const TraceResult ta = trace(M, a, 1, 5000), tb = trace(M, b, 1, 5000);
      CHECK(ta.hash == tb.hash && ta.visits == tb.visits && ta.ww_decisions == tb.ww_decisions,
            "char-profile changes the decisions of mode %d in the simulated run", mode);
    }
  }
}

// ---------------------------------------------------------------------------
// --char-dump: at chosen sampled conflicts, the trail as the propagator has
// it, and per literal since which sampled conflict it has stood.  The root is
// profile_root's: 1376 literals.  A level here is some bits of one word, none
// with a difference.
// ---------------------------------------------------------------------------
static void dump_level(Rig &R, const Model &M, const WordPB &w, int lo, int hi) {
  R.S.decide(-M.pb[w[lo]].d);
  for (int b = lo + 1; b < hi; b++) R.S.assign(-M.pb[w[b]].d);
  R.S.flush();
}

// every literal of trail[lo, hi) has stood since `want`
static bool since_is(const CharProfile::Dump &d, size_t lo, size_t hi, uint64_t want) {
  if (hi > d.since.size() || d.since.size() != d.trail.size()) return false;
  for (size_t i = lo; i < hi; i++)
    if (d.since[i] != want) return false;
  return true;
}

static void test_char_dump(const Model &M) {
  PropOptions o = options(0);
  o.propagate = false;
  o.char_profile = true;
  o.char_dump_at = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11};
  const size_t ROOT = 1376;
  const int a0 = M.pb[M.A[11][0]].d, e0 = M.pb[M.E[12][0]].d, e8 = M.pb[M.E[12][8]].d, e12 = M.pb[M.E[12][12]].d;
  {
    Rig R(M, o);
    profile_root(R, M);
    dump_level(R, M, M.E[12], 0, 8);
    dump_level(R, M, M.E[12], 8, 12);
    dump_level(R, M, M.A[11], 0, 8);
    CHECK(R.P.char_profile().dumps.empty(), "char-dump: a dump before any conflict");
    // conflict 0: the whole trail, three levels, everything new
    bcp_conflict(R, 1);
    forward(R);
    {
      const CharProfile &p = R.P.char_profile();
      CHECK(p.bits.size() == 33 && p.bits[0].word == "A5" && p.bits[0].bit == 9 && !p.bits[0].xor_open &&
            p.bits[0].d == M.pb[M.A[5][9]].d && p.bits[0].f == M.pb[M.A[5][9]].f && p.bits[0].g == M.pb[M.A[5][9]].g &&
            p.bits[1].word == "A11" && p.bits[1].bit == 0 && p.bits[1].xor_open && p.bits[1].d == a0 &&
            p.bits[9].word == "E12" && p.bits[9].bit == 0 && p.bits[32].word == "E12" && p.bits[32].bit == 23,
            "char-dump: the open bits are not A5 bit 9, A11 bits 0..7, E12 bits 0..23 (%zu bits)", p.bits.size());
      CHECK(p.dumps.size() == 1, "char-dump: %zu dumps after the first conflict; want 1", p.dumps.size());
      if (p.dumps.size() == 1) {
        const CharProfile::Dump &d = p.dumps[0];
        CHECK(d.conflict == 0 && d.solver_conflicts == 1 && d.trail.size() == ROOT + 20 &&
              d.lim == std::vector<uint32_t>({1376, 1384, 1388}),
              "char-dump 0: conflict %llu, CaDiCaL's count %lld, %zu literals, %zu levels; want 0, 1, 1396, 3",
              U(d.conflict), (long long) d.solver_conflicts, d.trail.size(), d.lim.size());
        CHECK(d.trail.size() == ROOT + 20 && d.trail[ROOT] == -e0 && d.trail[ROOT + 8] == -e8 && d.trail[ROOT + 12] == -a0,
              "char-dump 0: the trail is not in the order it was told");
        CHECK(since_is(d, 0, ROOT + 20, 0), "char-dump 0: a literal has not stood since conflict 0");
        CHECK(d.fixed == 20 && d.below == 12 && d.xor_fixed == 20 && d.words == 1 && d.words_xor == 1 && d.wrong == 0,
              "char-dump 0: %d fixed, %d below the top level, %d differences, %d words; want 20, 12, 20, 1", d.fixed,
              d.below, d.xor_fixed, d.words);
      }
    }
    // conflict 1: levels 2 and 3 were undone and are back before it: still since 0
    dump_level(R, M, M.E[12], 8, 12);
    dump_level(R, M, M.A[11], 0, 8);
    bcp_conflict(R, 2);
    forward(R);
    // conflict 2: level 3 is E[12] bit 12 instead, new at this conflict
    dump_level(R, M, M.E[12], 12, 13);
    bcp_conflict(R, 2);
    forward(R);
    // conflict 3: the A[11] bits again, but they were missing at conflict 2
    dump_level(R, M, M.A[11], 0, 8);
    bcp_conflict(R, 2);
    forward(R);
    // conflict 4: A[11] bit 0 with the other value
    R.S.decide(a0);
    R.S.flush();
    bcp_conflict(R, 2);
    forward(R);
    // a restart (no conflict), and the same again before conflict 5
    R.S.backtrack(0);
    dump_level(R, M, M.E[12], 0, 8);
    dump_level(R, M, M.E[12], 8, 12);
    R.S.decide(a0);
    R.S.flush();
    // conflicts 5 and 6 back to back: 6 finds only level 1
    bcp_conflict(R, 1);
    bcp_conflict(R, 0);
    forward(R);
    // conflict 7: level 1 came back at once; level 2 was missing at conflict 6
    dump_level(R, M, M.E[12], 0, 8);
    dump_level(R, M, M.E[12], 8, 12);
    bcp_conflict(R, 0);
    forward(R);
    // conflict 8, and literals told before the search has moved on from it:
    // conflict 9 is the first they stand at
    dump_level(R, M, M.E[12], 0, 8);
    bcp_conflict(R, 0);
    dump_level(R, M, M.A[11], 0, 8);
    forward(R);
    bcp_conflict(R, 0);
    forward(R);
    const CharProfile &p = R.P.char_profile();
    CHECK(p.conflicts == 10 && p.dumps.size() == 10, "char-dump: %llu conflicts, %zu dumps; want 10 and 10 (11 was "
          "asked for and never came)", U(p.conflicts), p.dumps.size());
    if (p.dumps.size() == 10) {
      bool numbered = true;
      for (size_t i = 0; i < 10; i++) numbered = numbered && p.dumps[i].conflict == i && p.dumps[i].solver_conflicts == (int64_t) i + 1;
      CHECK(numbered, "char-dump: the dumps are not conflicts 0..9 in order");
      CHECK(p.dumps[9].trail.size() == ROOT + 8 && p.dumps[9].trail[ROOT] == -a0 && since_is(p.dumps[9], 0, ROOT, 0) &&
            since_is(p.dumps[9], ROOT, ROOT + 8, 9), "char-dump 9: literals told while conflict 8 was still being "
            "counted do not stand since 9");
      CHECK(p.dumps[1].trail.size() == ROOT + 20 && since_is(p.dumps[1], 0, ROOT + 20, 0),
            "char-dump 1: undone and back before the next conflict is not 'since 0'");
      CHECK(p.dumps[2].trail.size() == ROOT + 13 && p.dumps[2].trail[ROOT + 12] == -e12 && since_is(p.dumps[2], 0, ROOT + 12, 0) &&
            since_is(p.dumps[2], ROOT + 12, ROOT + 13, 2), "char-dump 2: the new literal does not stand since 2 (%zu "
            "literals)", p.dumps[2].trail.size());
      CHECK(p.dumps[3].trail.size() == ROOT + 20 && since_is(p.dumps[3], 0, ROOT + 12, 0) &&
            since_is(p.dumps[3], ROOT + 12, ROOT + 20, 3), "char-dump 3: literals missing at conflict 2 do not stand since 3");
      CHECK(p.dumps[4].trail.size() == ROOT + 13 && p.dumps[4].trail[ROOT + 12] == a0 && since_is(p.dumps[4], ROOT + 12, ROOT + 13, 4) &&
            since_is(p.dumps[4], 0, ROOT + 12, 0), "char-dump 4: the other value does not stand since 4");
      CHECK(p.dumps[5].trail.size() == ROOT + 13 && p.dumps[5].trail[ROOT + 12] == a0 && since_is(p.dumps[5], 0, ROOT + 12, 0) &&
            since_is(p.dumps[5], ROOT + 12, ROOT + 13, 4), "char-dump 5: a restart between two conflicts broke a stand");
      CHECK(p.dumps[5].lim == std::vector<uint32_t>({1376, 1384, 1388}) && p.dumps[6].trail.size() == ROOT + 8 &&
            p.dumps[6].lim == std::vector<uint32_t>({1376}) && since_is(p.dumps[6], 0, ROOT + 8, 0),
            "char-dump 6: the second of two conflicts back to back has %zu literals in %zu levels; want 1384 in 1",
            p.dumps[6].trail.size(), p.dumps[6].lim.size());
      CHECK(p.dumps[7].trail.size() == ROOT + 12 && since_is(p.dumps[7], 0, ROOT + 8, 0) &&
            since_is(p.dumps[7], ROOT + 8, ROOT + 12, 7), "char-dump 7: literals missing at conflict 6 do not stand since 7");
      CHECK(p.dumps[6].fixed == 8 && p.dumps[6].below == 0 && p.dumps[7].fixed == 12 && p.dumps[7].below == 8,
            "char-dump 6 and 7: %d and %d fixed, %d and %d below the top level; want 8, 12, 0, 8", p.dumps[6].fixed,
            p.dumps[7].fixed, p.dumps[6].below, p.dumps[7].below);
    }
  }
  // Only the conflicts asked for, and a number asked for twice or out of order is no trouble.
  {
    PropOptions q = o;
    q.char_dump_at = {1, 1, 0, 2};
    Rig R(M, q);
    profile_root(R, M);
    for (int i = 0; i < 4; i++) {
      dump_level(R, M, M.E[12], 0, 8);
      bcp_conflict(R, 0);
      forward(R);
    }
    const CharProfile &p = R.P.char_profile();
    CHECK(p.conflicts == 4 && p.dumps.size() == 2 && p.dumps[0].conflict == 1 && p.dumps[1].conflict == 2,
          "char-dump: asked for 1, 1, 0, 2 of 4 conflicts: %zu dumps; want conflicts 1 and 2", p.dumps.size());
  }
  // Against a reference, the dump carries the wrong bits and the good prefix:
  // A[11] bit 3 is 'u' in it and gets no difference at level 3, after 12 + 3 right bits.
  {
    PropOptions r = o;
    r.char_dump_at = {0};
    for (int b = 0; b < 8; b++) r.char_reference.push_back(b == 3 ? M.pb[M.A[11][b]].d : -M.pb[M.A[11][b]].d);
    r.char_reference.push_back(M.pb[M.A[11][3]].f);
    for (int b = 0; b < 24; b++) r.char_reference.push_back(-M.pb[M.E[12][b]].d);
    r.char_reference.push_back(M.pb[M.A[5][9]].d);
    r.char_reference.push_back(-M.pb[M.A[5][9]].f);
    Rig R(M, r);
    profile_root(R, M);
    profile_levels(R, M);
    bcp_conflict(R, 2);
    forward(R);
    const CharProfile &p = R.P.char_profile();
    CHECK(p.dumps.size() == 1 && p.dumps[0].fixed == 20 && p.dumps[0].wrong == 1 && p.dumps[0].good == 15,
          "char-dump against a reference: %zu dumps, %d wrong, %d in the good prefix; want 1, 1, 15", p.dumps.size(),
          p.dumps.empty() ? -1 : p.dumps[0].wrong, p.dumps.empty() ? -1 : p.dumps[0].good);
  }
  // A conflict the propagator finds itself is numbered like the others.
  {
    PropOptions c = options(0);
    c.char_profile = true;
    c.char_dump_at = {0};
    Rig R(M, c);
    quiet(R, M);
    R.S.extprop();
    const size_t root = R.S.trail.size();
    R.S.decide(-M.pb[M.A[3][2]].f);
    R.S.assign(-M.pb[M.A[3][13]].f);
    R.S.assign(-M.pb[M.A[3][22]].f);
    int out = 0;
    for (const Fn3Col &col : M.cols)
      if (col.fn == FN_XOR3 && col.in[0] == M.A[3][2] && col.in[1] == M.A[3][13] && col.in[2] == M.A[3][22]) out = col.out;
    R.S.assign(M.pb[out].f);
    const int clash = R.S.extprop();
    R.S.backtrack(0);
    const CharProfile &p = R.P.char_profile();
    CHECK(clash != 0 && p.clashes == 1 && p.dumps.size() == 1 && p.dumps[0].conflict == 0 &&
          p.dumps[0].solver_conflicts == 0 && p.dumps[0].lim == std::vector<uint32_t>({(uint32_t) root}) &&
          p.dumps[0].trail.size() > root && p.dumps[0].trail[root] == -M.pb[M.A[3][2]].f,
          "char-dump: the propagator's own conflict: %zu dumps, %llu clashes", p.dumps.size(), U(p.clashes));
  }
  // Without the profile nothing is kept; with dumps asked for, the simulated runs take the same decisions.
  {
    PropOptions off = options(0);
    off.char_dump_at = {0};
    Rig R(M, off);
    profile_root(R, M);
    dump_level(R, M, M.E[12], 0, 8);
    bcp_conflict(R, 0);
    CHECK(R.P.char_profile().dumps.empty() && R.P.char_profile().bits.empty(), "char-dump: keeps a dump while the profile is off");
    for (int mode = 0; mode <= 4; mode++) {
      PropOptions a = options(mode), b = options(mode);
      b.char_profile = true;
      b.char_dump_at = {0, 1, 2, 3, 100, 1000};
      const TraceResult ta = trace(M, a, 1, 5000), tb = trace(M, b, 1, 5000);
      CHECK(ta.hash == tb.hash && ta.visits == tb.visits && ta.ww_decisions == tb.ww_decisions,
            "char-dump changes the decisions of mode %d in the simulated run", mode);
    }
  }
}

// ---------------------------------------------------------------------------
// Imported clauses (ShaProp::import): the propagator hands a source's clauses
// to the solver, one at a time, only at decision level 0 and only if every
// variable of the clause is one it observes.
// ---------------------------------------------------------------------------
struct TestSource : ClauseSource {
  std::vector<std::vector<int>> clauses;
  size_t at = 0;
  bool next(std::vector<int> &c) override {
    if (at >= clauses.size()) return false;
    c = clauses[at++];
    return true;
  }
};

static std::vector<int> take_clause(ShaProp &P) {
  std::vector<int> out;
  for (int guard = 0; guard < 100; guard++) {
    const int lit = P.cb_add_external_clause_lit();
    if (!lit) break;
    out.push_back(lit);
  }
  return out;
}

static void test_import(const Model &M) {
  const int a = M.pb[M.A[3][2]].f, b = M.pb[M.A[3][13]].f, c = M.pb[M.E[5][0]].d, d = M.pb[M.E[6][1]].g;
  const int unseen = (int) M.var_pb.size() + 5; // no such variable: not observed
  bool fg = true;
  {
    Rig R(M, options(0));
    CHECK(!R.P.cb_has_external_clause(fg) && !fg && take_clause(R.P).empty(), "import: a clause without a source");
    TestSource src;
    src.clauses = {{a, -b}, {c, unseen}, {}, {-d}, {b, c, -d}};
    R.P.import = &src;
    CHECK(R.P.cb_has_external_clause(fg) && !fg && take_clause(R.P) == std::vector<int>({a, -b}),
          "import: the first clause is not handed out at level 0");
    CHECK(take_clause(R.P).empty(), "import: a clause is handed out twice");
    R.S.decide(-a);
    CHECK(!R.P.cb_has_external_clause(fg) && src.at == 1, "import: a clause is taken above level 0");
    R.S.backtrack(0);
    CHECK(R.P.cb_has_external_clause(fg) && take_clause(R.P) == std::vector<int>({-d}) && src.at == 4,
          "import: after the backtrack, the next clause is not the one after the clause with a variable the "
          "propagator does not observe and the empty one (source at %zu)", src.at);
    CHECK(R.P.cb_has_external_clause(fg) && take_clause(R.P) == std::vector<int>({b, c, -d}), "import: the last clause");
    CHECK(!R.P.cb_has_external_clause(fg) && R.P.stats.imported == 3 && R.P.stats.import_skipped == 2,
          "import: %llu imported, %llu skipped; want 3 and 2", (unsigned long long) R.P.stats.imported,
          (unsigned long long) R.P.stats.import_skipped);
  }
  {
    Rig R(M, options(0));
    TestSource src;
    src.clauses = {{a}};
    R.P.import = &src;
    R.P.import_forgettable = true;
    fg = false;
    CHECK(R.P.cb_has_external_clause(fg) && fg, "import: the clause is not offered as forgettable when asked so");
  }
  // an observe-only propagator does not track levels: it imports nothing
  {
    PropOptions o = options(0);
    o.propagate = false;
    Rig R(M, o);
    TestSource src;
    src.clauses = {{a}};
    R.P.import = &src;
    CHECK(!R.P.cb_has_external_clause(fg) && src.at == 0, "import: an observe-only propagator imports");
  }
}
#undef U
#endif

int main(int argc, char **argv) {
  const int R = 18; // W additions from step 16 on
  Cnf cnf = synthetic_cnf(R);
  Model M;
  std::string err;
  if (!build_nejati_model(cnf, M, err, true)) {
    fprintf(stderr, "test_ww_prop: %s\n", err.c_str());
    return 2;
  }
  if (argc > 1 && !strcmp(argv[1], "trace")) {
    if (argc < 5) {
      fprintf(stderr, "usage: test_ww_prop trace MODE SEED N [bt] [msb] [rearm]\n");
      return 2;
    }
    const int mode = atoi(argv[2]);
    const unsigned long long seed = strtoull(argv[3], nullptr, 10);
    const long n = atol(argv[4]);
    bool bt = false, msb = false, rearm = false, hyp = false;
    for (int i = 5; i < argc; i++) {
      if (!strcmp(argv[i], "bt")) bt = true;
      if (!strcmp(argv[i], "msb")) msb = true;
      if (!strcmp(argv[i], "rearm")) rearm = true;
      if (!strcmp(argv[i], "hyp")) hyp = true;
    }
    print_trace(mode, seed, n, bt, msb, rearm, hyp, trace(M, options(mode, bt, msb, rearm, hyp), seed, n));
    return 0;
  }
#ifdef WW_HARNESS_BASELINE
  fprintf(stderr, "test_ww_prop: only 'trace' in a baseline build\n");
  return 2;
#else
  if (argc > 1 && !strcmp(argv[1], "bench")) {
    bench(M, argc > 2 ? atol(argv[2]) : 20000);
    return 0;
  }
  if (argc > 1 && !strcmp(argv[1], "audit")) {
    const long n = argc > 2 ? atol(argv[2]) : 20000, every = argc > 3 ? atol(argv[3]) : 10;
    const bool only_rearm = argc > 4 && !strcmp(argv[4], "rearm");
    for (const Config &c : CONFIGS)
      if (!only_rearm) print_audit(c, audit_runs(M, c, n, every, 2));
      else if (c.rearm)
        for (bool msb : {false, true}) {
          const Config cm = {c.mode, false, msb, true, false};
          print_audit(cm, audit_runs(M, cm, n, every, 2));
        }
    printf("%lld checks, %lld failures\n", checks, fails);
    return fails ? 1 : 0;
  }
  test_pd(M);
  test_inout(M);
  test_msb(M);
  test_marking(M);
  test_dead(M);
  test_bt_clear(M);
  test_rearm(M);
  test_prune_hyp(M);
  test_char_profile(M);
  test_char_dump(M);
  test_import(M);
  printf("targeted: %lld checks, %lld failures\n", checks, fails);
  // --ww-rearm decides as a scan of all additions at every call of the
  // simulated runs (backtracks, restarts, cubes, decisions never told)
  for (const Config &c : CONFIGS)
    if (c.rearm) {
      for (bool msb : {false, true}) {
        const Config cm = {c.mode, false, msb, true, false};
        print_audit(cm, audit_runs(M, cm, 1000, 1, 2));
      }
    }
  // modes 3 and 4 under the simulated search, with the propagator's own
  // consistency check on (it aborts on a mismatch)
  struct Flags { bool bt, msb, rearm, hyp; };
  static const Flags FLAGS[] = {{false, false, false, false}, {true, false, false, false}, {false, true, false, false},
                                {true, true, false, false},   {false, false, true, false}, {false, true, true, false},
                                {false, false, false, true},  {true, true, false, true},   {false, false, true, true}};
  for (int mode = 1; mode <= 4; mode++)
    for (const Flags &f : FLAGS) {
      if (mode < 3 && (f.bt || f.msb || f.rearm || f.hyp)) continue;
      for (unsigned long long seed = 1; seed <= 2; seed++)
        print_trace(mode, seed, 20000, f.bt, f.msb, f.rearm, f.hyp,
                    trace(M, options(mode, f.bt, f.msb, f.rearm, f.hyp), seed, 20000));
    }
  printf("%lld checks, %lld failures\n", checks, fails);
  return fails ? 1 : 0;
#endif
}
