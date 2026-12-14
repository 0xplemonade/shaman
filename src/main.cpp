// shaman -- CaDiCaL with an exact SHA-256 pair-domain propagator.
#include "cadical.hpp"
#include "model.hpp"
#include "shaprop.hpp"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <atomic>
#include <mutex>
#include <csignal>
#include <execinfo.h>
#include <unistd.h>
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <thread>
#include <time.h>
#include <vector>

using namespace shaman;

static double cpu_seconds() {
  struct rusage u;
  getrusage(RUSAGE_SELF, &u);
  return u.ru_utime.tv_sec + u.ru_utime.tv_usec * 1e-6 + u.ru_stime.tv_sec + u.ru_stime.tv_usec * 1e-6;
}
static double wall_seconds() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}
static double ticks_per_second() {
  uint64_t t0 = __builtin_ia32_rdtsc();
  double w0 = wall_seconds();
  while (wall_seconds() - w0 < 0.05) {}
  return (double) (__builtin_ia32_rdtsc() - t0) / (wall_seconds() - w0);
}

struct Deadline : CaDiCaL::Terminator {
  double end = 0;
  bool terminate() override { return end > 0 && wall_seconds() > end; }
};

static const uint32_t K256[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
static inline uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

// A file of whitespace-separated literals (0 is skipped).  Every token must
// be an integer with |lit| <= nvars.
static bool read_literals(const std::string &path, int nvars, std::vector<int> &out, std::string &err) {
  FILE *f = fopen(path.c_str(), "r");
  if (!f) { err = "cannot open " + path; return false; }
  char tok[64];
  long n = 0;
  while (fscanf(f, "%63s", tok) == 1) {
    n++;
    char *end = nullptr;
    errno = 0;
    long x = strtol(tok, &end, 10);
    if (errno || end == tok || *end || x < -(long) nvars || x > (long) nvars) {
      fclose(f);
      err = path + ": token " + std::to_string(n) + " (" + tok + ") is not a literal of a variable 1.." +
            std::to_string(nvars);
      return false;
    }
    if (x) out.push_back((int) x);
  }
  bool read_error = ferror(f);  // a directory opens but cannot be read
  fclose(f);
  if (read_error) { err = "cannot read " + path; return false; }
  return true;
}

// Number of input clauses the solver's assignment falsifies.
static long falsified_clauses(CaDiCaL::Solver &S, const Cnf &cnf) {
  long bad = 0;
  bool sat = false;
  for (int l : cnf.lits) {
    if (!l) {
      if (!sat) bad++;
      sat = false;
    } else if (!sat && S.val(l) == l)
      sat = true;
  }
  return bad;
}

// Recompute both step-reduced computations from the chaining value and the
// first 16 message words of the model, compare every word with the model and
// check that the two final states agree while the messages differ.  Both
// computations must start from one chaining value: free in a semi-free-start
// instance, the SHA-256 IV otherwise.
// With need_collision false (--expect=replay, for instances from
// tools/pairspec.py that state their own endpoint) only the replay itself and,
// for a fixed-IV instance, the IV are required; the other facts are printed.
static bool replay(CaDiCaL::Solver &S, const Model &M, bool need_collision) {
  const int R = M.steps;
  bool ok = true;
  uint32_t Wm[2][64], Am[2][68], Em[2][68];
  auto word = [&](const WordPB &w, int copy) {
    uint32_t x = 0;
    for (int j = 0; j < 32; j++) {
      int v = copy ? M.pb[w[j]].g : M.pb[w[j]].f;
      if (S.val(v) > 0) x |= 1u << j;
    }
    return x;
  };
  const int RW = (int) M.W.size();
  const int S0 = M.first_step;
  for (int c = 0; c < 2; c++) {
    for (int i = 0; i < RW; i++) Wm[c][i] = word(M.W[i], c);
    for (int k = S0; k < R + 4; k++) { Am[c][k] = word(M.A[k], c); Em[c][k] = word(M.E[k], c); }
  }
  for (int c = 0; c < 2; c++) {
    uint32_t W[64], A[68], E[68];
    for (int i = 0; i < 16 && i < RW; i++) W[i] = Wm[c][i];
    for (int i = 16; i < RW; i++) {
      uint32_t s0 = rotr(W[i - 15], 7) ^ rotr(W[i - 15], 18) ^ (W[i - 15] >> 3);
      uint32_t s1 = rotr(W[i - 2], 17) ^ rotr(W[i - 2], 19) ^ (W[i - 2] >> 10);
      W[i] = W[i - 16] + s0 + W[i - 7] + s1;
      if (W[i] != Wm[c][i]) ok = false;
    }
    for (int k = S0; k < S0 + 4; k++) { A[k] = Am[c][k]; E[k] = Em[c][k]; }
    for (int i = S0; i < R; i++) {
      uint32_t e = E[i + 3], f = E[i + 2], g = E[i + 1], a = A[i + 3], b = A[i + 2], cc = A[i + 1];
      uint32_t T = E[i] + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K256[i] + W[i];
      E[i + 4] = A[i] + T;
      A[i + 4] = T + (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & cc) ^ (b & cc));
      if (E[i + 4] != Em[c][i + 4] || A[i + 4] != Am[c][i + 4]) ok = false;
    }
    for (int i = S0 - 1; i >= 0; i--) {
      uint32_t e = E[i + 3], f = E[i + 2], g = E[i + 1], a = A[i + 3], b = A[i + 2], cc = A[i + 1];
      uint32_t T2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & cc) ^ (b & cc));
      uint32_t T1 = A[i + 4] - T2;
      A[i] = E[i + 4] - T1;
      E[i] = T1 - (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) - ((e & f) ^ (~e & g)) - K256[i] - W[i];
      Am[c][i] = A[i]; Em[c][i] = E[i];
    }
  }
  bool same_out = true, same_in = true, same_cv = true;
  for (int k = R; k < R + 4; k++)
    if (Am[0][k] != Am[1][k] || Em[0][k] != Em[1][k]) same_out = false;
  for (int i = 0; i < 16 && i < R; i++)
    if (Wm[0][i] != Wm[1][i]) same_in = false;
  for (int k = 0; k < 4; k++)
    if (Am[0][k] != Am[1][k] || Em[0][k] != Em[1][k]) same_cv = false;
  printf("c chaining value (a..h)  :");
  for (int k = 3; k >= 0; k--) printf(" %08x", Am[0][k]);
  for (int k = 3; k >= 0; k--) printf(" %08x", Em[0][k]);
  printf("\n");
  if (!same_cv) {
    printf("c chaining value 2       :");
    for (int k = 3; k >= 0; k--) printf(" %08x", Am[1][k]);
    for (int k = 3; k >= 0; k--) printf(" %08x", Em[1][k]);
    printf("\n");
  }
  for (int c = 0; c < 2; c++) {
    printf("c message %d              :", c + 1);
    for (int i = 0; i < 16 && i < R; i++) printf(" %08x", Wm[c][i]);
    printf("\n");
  }
  // a..h of the chaining value are A[3], A[2], A[1], A[0], E[3], E[2], E[1], E[0]
  static const uint32_t IV[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  bool iv_ok = true;
  if (!M.free_start)
    for (int c = 0; c < 2; c++)
      for (int k = 0; k < 4; k++)
        if (Am[c][3 - k] != IV[k] || Em[c][3 - k] != IV[4 + k]) iv_ok = false;
  printf("c replay of %d steps      : %s\n", R, ok ? "matches the model" : "MISMATCH");
  printf("c states after %d steps   : %s\n", R, same_out ? "equal" : "DIFFERENT");
  printf("c inputs                  : %s%s\n", same_in ? "IDENTICAL messages" : "messages differ",
         same_cv ? ", same chaining value" : ", chaining values differ");
  if (!M.free_start) printf("c chaining value is the IV : %s\n", iv_ok ? "yes" : "NO");
  if (!need_collision) return ok && iv_ok;
  return ok && same_out && same_cv && iv_ok && !same_in;
}

// Print a raw backtrace on fatal signals (no debugger on this host).  The
// addresses can be resolved with addr2line -e <binary> -f -C.
static void crash_handler(int sig) {
  void *frames[64];
  int n = backtrace(frames, 64);
  const char *msg = "\nshaman: fatal signal, backtrace follows\n";
  if (write(2, msg, strlen(msg)) < 0) {}
  backtrace_symbols_fd(frames, n, 2);
  signal(sig, SIG_DFL);
  raise(sig);
}

// --char-profile: the counts, one histogram per line (CharProfile in
// shaprop.hpp).  Every histogram is over the conflicts sampled.  The 17
// buckets are sixteenths of the open bits (the last one: all of them); the
// words histograms go by the number of open words that are complete.
static void print_char_profile(const CharProfile &p, long long cadical_conflicts, unsigned long long backtracks,
                               size_t ref_lits, long ref_false) {
  auto row = [](const std::string &name, const uint64_t *h, size_t n) {
    printf("c char-profile %s:", name.c_str());
    for (size_t i = 0; i < n; i++) printf(" %llu", (unsigned long long) h[i]);
    printf("\n");
  };
  const size_t B = CharProfile::B;
  printf("c --- [ char-profile ] ---\n");
  printf("c char-profile: %zu open words:", p.words.size());
  for (const std::string &w : p.words) printf(" %s", w.c_str());
  printf("; %d open bits, %d of them with an open difference\n", p.open_bits, p.xor_open_bits);
  // CaDiCaL's count has the conflicts unit propagation finds, counts one twice
  // when it strengthens a clause on the fly, and has those of its own
  // inprocessing, which the propagator never sees.
  printf("c char-profile: %llu conflicts sampled, %llu of them found by the propagator; CaDiCaL counted %lld\n",
         (unsigned long long) p.conflicts, (unsigned long long) p.clashes, cadical_conflicts);
  printf("c char-profile: %llu backtracks: %llu first ones of a conflict, %llu further ones, %llu after no conflict "
         "(%s)\n", backtracks, (unsigned long long) p.conflicts, (unsigned long long) p.continued,
         (unsigned long long) p.other_backtracks,
         backtracks == p.conflicts + p.continued + p.other_backtracks ? "adds up" : "DOES NOT ADD UP");
  if (p.reference) {
    printf("c char-profile reference: %zu literals, %d open bits without one, %d bits fixed at the first decision "
           "against it; ", ref_lits, p.ref_missing, p.ref_root_conflicts);
    if (ref_false < 0) printf("no model to compare\n");
    else if (!ref_false) printf("the model agrees with it\n");
    else printf("the model differs from it in %ld literals\n", ref_false);
  }
  row("fixed-at-conflict", p.fixed_at, B);
  row("fixed-below-top-level", p.fixed_below, B);
  row("fixed-after-backjump", p.fixed_after, B);
  row("xor-at-conflict", p.xor_at, B);
  row("words-at-conflict", p.words_at.data(), p.words_at.size());
  row("words-after-backjump", p.words_after.data(), p.words_after.size());
  row("words-xor-at-conflict", p.words_xor_at.data(), p.words_xor_at.size());
  if (p.reference) {
    row("wrong-bits", p.wrong, 8);
    printf("c char-profile on-path: %llu\n", (unsigned long long) p.on_path);
    row("good-prefix", p.good_prefix, B);
  }
  for (size_t i = 0; i < B; i++) row("joint-after " + std::to_string(i), p.joint_after[i], B);
  if (p.reference)
    for (size_t i = 0; i < B; i++) row("joint-good " + std::to_string(i), p.joint_good[i], B);
  for (size_t i = 0; i < p.windows.size(); i++) {
    const CharProfile::Window &w = p.windows[i];
    printf("c char-profile window %zu: %llu %llu |", i, (unsigned long long) w.n, (unsigned long long) w.on_path);
    for (size_t k = 0; k < B; k++) printf(" %llu", (unsigned long long) w.fixed_at[k]);
    printf(" |");
    for (size_t k = 0; k < B; k++) printf(" %llu", (unsigned long long) w.good_prefix[k]);
    printf("\n");
  }
}

// --lemmas: clauses as literals, each ended by 0.
static bool read_clauses(const std::string &path, int nvars, std::vector<int> &out, size_t &clauses, std::string &err) {
  FILE *f = fopen(path.c_str(), "r");
  if (!f) { err = "cannot open " + path; return false; }
  char tok[64];
  long n = 0;
  bool open = false;
  clauses = 0;
  while (fscanf(f, "%63s", tok) == 1) {
    n++;
    char *end = nullptr;
    errno = 0;
    long x = strtol(tok, &end, 10);
    if (errno || end == tok || *end || x < -(long) nvars || x > (long) nvars) {
      fclose(f);
      err = path + ": token " + std::to_string(n) + " (" + tok + ") is not 0 or a literal of a variable 1.." +
            std::to_string(nvars);
      return false;
    }
    out.push_back((int) x);
    open = x != 0;
    if (!x) clauses++;
  }
  bool read_error = ferror(f);
  fclose(f);
  if (read_error) { err = "cannot read " + path; return false; }
  if (open) { err = path + ": the last clause does not end in 0"; return false; }
  return true;
}

// --learned: every clause CaDiCaL learns from a conflict is counted by its
// size; those of at most `max` literals are kept, with CaDiCaL's conflict
// count when they were learned.  It only listens: the search is the same.
struct LearnedDump : CaDiCaL::Learner {
  enum { SIZES = 257 }; // the last entry: 256 literals and more
  CaDiCaL::Solver *S = nullptr;
  int max = 0;
  std::vector<uint64_t> sizes;
  std::vector<int> lits;    // the kept clauses, each ended by 0
  std::vector<int64_t> at;  // per kept clause
  LearnedDump() : sizes(SIZES, 0) {}
  bool learning(int size) override {
    sizes[(size_t) (size >= SIZES ? SIZES - 1 : size < 0 ? 0 : size)]++;
    if (size < 1 || size > max) return false;
    at.push_back(S->get_statistic_value("conflicts"));
    return true;
  }
  void learn(int lit) override { lits.push_back(lit); }
};

// --share: the workers' learned clauses of at most K literals, in the order
// they arrive.  A worker's learner appends; its propagator reads the clauses
// of the other workers from where it left off.
struct Shared {
  std::mutex m;
  std::vector<std::vector<int>> clauses;
  std::vector<int> owner;
};

struct ShareLearner : CaDiCaL::Learner {
  Shared *sh = nullptr;
  int id = 0, max = 0;
  std::vector<int> cur;
  uint64_t exported = 0;
  bool learning(int size) override { return size >= 1 && size <= max; }
  void learn(int lit) override {
    if (lit) {
      cur.push_back(lit);
      return;
    }
    {
      std::lock_guard<std::mutex> g(sh->m);
      sh->clauses.push_back(cur);
      sh->owner.push_back(id);
    }
    exported++;
    cur.clear();
  }
};

struct ShareSource : ClauseSource {
  Shared *sh = nullptr;
  int id = 0;
  bool own = false; // --keep: a worker takes its own clauses back in, and nobody else reads the pool
  size_t at = 0;
  bool next(std::vector<int> &clause) override {
    std::lock_guard<std::mutex> g(sh->m);
    while (at < sh->clauses.size()) {
      const size_t i = at++;
      if ((sh->owner[i] == id) == own) {
        if (own) clause.swap(sh->clauses[i]); // read once: the pool keeps no copy
        else clause = sh->clauses[i];
        return true;
      }
    }
    return false;
  }
};

static bool write_learned(const LearnedDump &d, const std::string &path) {
  FILE *f = fopen(path.c_str(), "w");
  if (!f) return false;
  fprintf(f, "shaman learned 1\nmax %d\nsizes", d.max);
  for (uint64_t x : d.sizes) fprintf(f, " %llu", (unsigned long long) x);
  fprintf(f, "\n");
  size_t k = 0;
  bool start = true;
  for (int lit : d.lits) {
    if (start) fprintf(f, "%lld", (long long) d.at[k++]);
    start = lit == 0;
    fprintf(f, lit ? " %d" : " 0\n", lit);
  }
  fprintf(f, "end %zu\n", k);
  const bool ok = !ferror(f) && k == d.at.size();
  return fclose(f) == 0 && ok;
}

// --char-dump: the open bits, then one block per kept conflict
// (CharProfile::Dump): its numbers, the trail's length at the start of every
// decision level, the trail as literals in order, and per literal the first
// of the unbroken row of sampled conflicts it has stood at.
static bool write_char_dump(const CharProfile &p, const std::string &path) {
  FILE *f = fopen(path.c_str(), "w");
  if (!f) return false;
  fprintf(f, "shaman char-dump 1\nbits %zu\n", p.bits.size());
  for (const CharProfile::Bit &b : p.bits)
    fprintf(f, "%s %d %d %d %d %d\n", b.word.c_str(), b.bit, b.d, b.f, b.g, b.xor_open ? 1 : 0);
  for (const CharProfile::Dump &d : p.dumps) {
    fprintf(f, "dump %llu solver %lld fixed %d below %d xor %d words %d words-xor %d wrong %d good %d trail %zu levels %zu\n",
            (unsigned long long) d.conflict, (long long) d.solver_conflicts, d.fixed, d.below, d.xor_fixed, d.words,
            d.words_xor, d.wrong, d.good, d.trail.size(), d.lim.size());
    fprintf(f, "lim");
    for (uint32_t x : d.lim) fprintf(f, " %u", x);
    fprintf(f, "\nlits");
    for (int x : d.trail) fprintf(f, " %d", x);
    fprintf(f, "\nsince");
    for (uint64_t x : d.since) fprintf(f, " %llu", (unsigned long long) x);
    fprintf(f, "\n");
  }
  fprintf(f, "end %zu\n", p.dumps.size());
  const bool ok = !ferror(f);
  return fclose(f) == 0 && ok;
}

// "3,10-12,40": numbers and inclusive ranges, ascending.
static bool parse_dump_at(const std::string &text, std::vector<uint64_t> &out) {
  const char *q = text.c_str();
  while (*q) {
    char *end = nullptr;
    if (*q < '0' || *q > '9') return false;
    const unsigned long long lo = strtoull(q, &end, 10);
    unsigned long long hi = lo;
    q = end;
    if (*q == '-') {
      q++;
      if (*q < '0' || *q > '9') return false;
      hi = strtoull(q, &end, 10);
      q = end;
    }
    if (hi < lo || hi - lo > 10000000ULL || (!out.empty() && lo <= out.back())) return false;
    for (unsigned long long x = lo; x <= hi; x++) out.push_back(x);
    if (*q == ',') q++;
    else if (*q) return false;
  }
  return !out.empty();
}

static void usage() {
  printf("usage: shaman [options] <file.cnf>\n"
         "  --plain            CaDiCaL without the SHA-256 propagator\n"
         "  --observe-only     connect the propagator, observe the variables, never propagate\n"
         "  --no-bitslice      no XOR3/Ch/Maj bit-slice propagation\n"
         "  --selfcheck        debug: compare the incremental adder state with a recomputation\n"
         "  --no-ae            leave out the derived relation A[i+4] + A[i] - E[i+4] - Sigma0 - Maj = 0 per step\n"
         "                     (on by default; --ae is accepted)\n"
         "  --decide=M         propagator decides first: 1 characteristic (A/E/W differences), 2 all differences\n"
         "  --decide-order=O   0 Mendel (W last step down, then A, E), 1 steps ascending, 2 steps descending\n"
         "  --decide-no-saving always use the initial decision phase (default: last value)\n"
         "  --decide-phases=F  initial decision phases (literals); default: no difference\n"
         "  --ww-decide[=M]    word-wise decisions of cadical-sha256 (Alamgir, Nejati, Bright 2024), asked\n"
         "                     before --decide: 1 as published (same as --ww-decide), 2 with three of its\n"
         "                     quirks fixed, 0 off (default); experimental: 3 is 1 and 4 is 2 with dead-state\n"
         "                     pruning and additions with an open input and the open output, 3 decides d\n"
         "                     first for a refined u/n, 4 marks only on word changes the engine reads\n"
         "  --ww-bt-clear      with --ww-decide=3 or 4: forget the marked additions on every backtrack\n"
         "  --ww-msb-first     with --ww-decide=3 or 4: decide a word's refined bits from the MSB down\n"
         "  --ww-rearm         with --ww-decide=3 or 4, not with --ww-bt-clear: keep every addition that can\n"
         "                     decide marked (backtracking marks too), so the first one in order decides\n"
         "  --ww-prune-hyp     with --ww-decide=3 or 4: a sum without solutions also drops what an intermediate\n"
         "                     word's '?' read as '-' may have caused, not just the columns above its dead one\n"
         "  --char-profile     count, at every conflict, how much of the open state characteristic (the\n"
         "                     differences of the A and E bits and their signs) is fixed; printed as\n"
         "                     'c char-profile' lines.  It only reads: the search is the same.  Needs one\n"
         "                     worker and no --probe\n"
         "  --char-reference=F turns --char-profile on and also compares with the state characteristic in\n"
         "                     F (literals), for example the one this run ends in\n"
         "  --char-dump=F      with --char-dump-at: write to F, for each of those conflicts, everything the\n"
         "                     propagator had been told, in order, and since which conflict each literal\n"
         "                     has stood.  Turns --char-profile on\n"
         "  --char-dump-at=L   the conflicts to write, by their number among those the profile samples\n"
         "                     (from 0): numbers and ranges, ascending, as in 3,10-12,40\n"
         "  --learned=F        write to F every clause of at most --learned-max literals that CaDiCaL learns\n"
         "                     from a conflict, with its conflict count then, and how many clauses of every\n"
         "                     size it learned.  It only listens: the search is the same.  One worker, no --probe\n"
         "  --learned-max=K    the largest clause --learned keeps (default 8)\n"
         "  --lemmas=F         add the clauses in F (literals, each clause ended by 0) to the formula.  They\n"
         "                     must follow from it, as the clauses --learned writes do; nothing checks that\n"
         "  --share=K          with --threads: every worker runs the given configuration, with seeds SEED,\n"
         "                     SEED+1, ..., and the workers share the clauses of at most K literals that\n"
         "                     they learn (0: they share nothing).  A worker takes the others' clauses in at\n"
         "                     decision level 0, and only those over variables the propagator observes.\n"
         "                     Runs with it differ from one to the next: the timing decides who learns what\n"
         "  --keep=K           the search takes every clause of at most K literals that it learns back in as a\n"
         "                     clause of the formula, at decision level 0, so that CaDiCaL does not delete it\n"
         "                     later.  One worker, no --probe, not with --learned\n"
         "  --no-chain         no whole-addition propagation\n"
         "  --gauss            experimental: Gaussian elimination on the Sigma/sigma XOR systems\n"
         "                     (off by default; its reasons have not been audited)\n"
         "  --no-minimize      do not minimise reason clauses\n"
         "  --permanent-reasons CaDiCaL keeps every reason clause (default: it may delete them; --forgettable is accepted)\n"
         "  --no-verify-model  skip the check that the CNF implies the SHA model\n"
         "  --seed=N           CaDiCaL seed\n"
         "  --time=S           wall clock limit in seconds\n"
         "  --cpu-time=S       process CPU time limit in seconds (all workers together)\n"
         "  --threads=N        portfolio of N diversified workers, first answer wins\n"
         "  --probe=R          R lookahead rounds: at the root, then every --probe-interval conflicts\n"
         "  --probe-interval=C conflicts between lookahead rounds (default 20000)\n"
         "  --probe-set=S      variables to probe: diff (XOR differences, default), value, all\n"
         "  --conflicts=N      conflict budget for the final solve call (each probe interval has its own budget)\n"
         "  --cores=a,b,...    pin worker i to the i-th listed CPU\n"
         "  --set NAME=VALUE   CaDiCaL option (repeatable); congruence=0 is the default here,\n"
         "                     --set congruence=1 restores CaDiCaL's congruence closure\n"
         "  --audit=FILE       write every reason clause to FILE (DIMACS clauses)\n"
         "  --phases=FILE      force the decision phase of the listed literals\n"
         "  --assume=FILE      solve under the listed literals as assumptions; on UNSAT print the\n"
         "                     ones used in the refutation on an 'f ... 0' line\n"
         "  --implied=FILE     test every clause of FILE on its own, in one process: does a literal of it\n"
         "                     hold at the root, or does the search under its negation end UNSAT within\n"
         "                     --conflicts=N conflicts? What a test learns stays. No final solve call\n"
         "  --implied-out=F    with --implied: one line per clause, 'r' (a literal holds at the root), 'i'\n"
         "                     (implied), 'n' (a model falsifies it) or 'u' (undecided), and its conflicts\n"
         "  --model            print the model (v lines)\n"
         "  --expect=E         what a SAT answer must be: collision (default: equal final states,\n"
         "                     one chaining value, different messages) or replay (the model only\n"
         "                     has to replay; for tools/pairspec.py instances, checked by its replay)\n"
         "  -q                 no CaDiCaL progress report\n");
}

int main(int argc, char **argv) {
  std::string path, audit_path, phases_path, decide_phases_path, assume_path, char_reference_path, char_dump_path;
  std::string learned_path, lemmas_path, implied_path, implied_out_path;
  int learned_max = 8, share_max = -1, keep_max = 0;
  PropOptions po;
  // Defaults since v10: --ae with forgettable reasons.  With --ae, forgettable
  // reasons used 26% less CPU than permanent ones in a same-time A/B; against
  // the old default, interleaved runs on 21-24 steps gave a geometric-mean CPU
  // ratio of 0.80 (bench/results.tsv, seeds 5-9).
  po.forgettable = true;
  bool plain = false, verify = true, print_model = false, quiet = false, ae_relation = true;
  bool need_collision = true;
  int seed = 0, threads = 1, probe_rounds = 0;
  long probe_interval = 20000, conflict_limit = -1;
  std::string probe_set = "diff";
  std::vector<int> cores;
  double tlimit = 0, cpu_limit = 0;
  std::vector<std::pair<std::string, int>> sets;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--plain") plain = true;
    else if (a == "--observe-only") po.propagate = false;
    else if (a == "--no-bitslice") po.bitslice = false;
    else if (a == "--selfcheck") po.selfcheck = true;
    else if (a == "--ae") ae_relation = true;
    else if (a == "--no-ae") ae_relation = false;
    else if (a.rfind("--decide=", 0) == 0) po.decide = atoi(a.c_str() + 9);
    else if (a.rfind("--decide-order=", 0) == 0) po.decide_order = atoi(a.c_str() + 15);
    else if (a == "--decide-no-saving") po.decide_saving = false;
    else if (a.rfind("--decide-phases=", 0) == 0) decide_phases_path = a.substr(16);
    else if (a == "--ww-decide") po.ww = 1;
    else if (a.rfind("--ww-decide=", 0) == 0) {
      const std::string m = a.substr(12);
      if (m.size() != 1 || m[0] < '0' || m[0] > '4') { fprintf(stderr, "shaman: --ww-decide takes 0 to 4\n"); return 2; }
      po.ww = m[0] - '0';
    }
    else if (a == "--ww-bt-clear") po.ww_bt_clear = true;
    else if (a == "--ww-msb-first") po.ww_msb_first = true;
    else if (a == "--ww-rearm") po.ww_rearm = true;
    else if (a == "--ww-prune-hyp") po.ww_prune_hyp = true;
    else if (a == "--char-profile") po.char_profile = true;
    else if (a.rfind("--char-reference=", 0) == 0) { char_reference_path = a.substr(17); po.char_profile = true; }
    else if (a.rfind("--char-dump=", 0) == 0) { char_dump_path = a.substr(12); po.char_profile = true; }
    else if (a.rfind("--char-dump-at=", 0) == 0) {
      if (!parse_dump_at(a.substr(15), po.char_dump_at)) {
        fprintf(stderr, "shaman: --char-dump-at wants ascending numbers and ranges, as in 3,10-12,40\n");
        return 2;
      }
      po.char_profile = true;
    }
    else if (a.rfind("--learned=", 0) == 0) learned_path = a.substr(10);
    else if (a.rfind("--learned-max=", 0) == 0) learned_max = atoi(a.c_str() + 14);
    else if (a.rfind("--lemmas=", 0) == 0) lemmas_path = a.substr(9);
    else if (a.rfind("--share=", 0) == 0) share_max = atoi(a.c_str() + 8);
    else if (a.rfind("--keep=", 0) == 0) keep_max = atoi(a.c_str() + 7);
    else if (a == "--no-chain") po.chain = false;
    else if (a == "--no-gauss") po.gauss = false;
    else if (a == "--gauss") po.gauss = true;
    else if (a == "--no-minimize") po.minimize = false;
    else if (a == "--forgettable") po.forgettable = true;
    else if (a == "--permanent-reasons") po.forgettable = false;
    else if (a == "--no-verify-model") verify = false;
    else if (a == "--model") print_model = true;
    else if (a.rfind("--assume=", 0) == 0) assume_path = a.substr(9);
    else if (a.rfind("--implied=", 0) == 0) implied_path = a.substr(10);
    else if (a.rfind("--implied-out=", 0) == 0) implied_out_path = a.substr(14);
    else if (a == "--expect=collision") need_collision = true;
    else if (a == "--expect=replay") need_collision = false;
    else if (a == "-q") quiet = true;
    else if (a.rfind("--seed=", 0) == 0) seed = atoi(a.c_str() + 7);
    else if (a.rfind("--time=", 0) == 0) tlimit = atof(a.c_str() + 7);
    else if (a.rfind("--cpu-time=", 0) == 0) cpu_limit = atof(a.c_str() + 11);
    else if (a.rfind("--threads=", 0) == 0) threads = atoi(a.c_str() + 10);
    else if (a.rfind("--probe=", 0) == 0) probe_rounds = atoi(a.c_str() + 8);
    else if (a.rfind("--probe-interval=", 0) == 0) probe_interval = atol(a.c_str() + 17);
    else if (a.rfind("--probe-set=", 0) == 0) probe_set = a.substr(12);
    else if (a.rfind("--conflicts=", 0) == 0) conflict_limit = atol(a.c_str() + 12);
    else if (a.rfind("--cores=", 0) == 0) {
      for (const char *q = a.c_str() + 8; *q;) { cores.push_back(atoi(q)); while (*q && *q != ',') q++; if (*q) q++; }
    }
    else if (a.rfind("--audit=", 0) == 0) audit_path = a.substr(8);
    else if (a.rfind("--phases=", 0) == 0) phases_path = a.substr(9);
    else if (a == "--set" && i + 1 < argc) {
      std::string kv = argv[++i];
      size_t eq = kv.find('=');
      if (eq == std::string::npos) { usage(); return 2; }
      sets.push_back({kv.substr(0, eq), atoi(kv.c_str() + eq + 1)});
    } else if (a == "-h" || a == "--help") { usage(); return 0; }
    else if (!a.empty() && a[0] == '-') { fprintf(stderr, "unknown option %s\n", a.c_str()); usage(); return 2; }
    else path = a;
  }
  signal(SIGSEGV, crash_handler);
  signal(SIGBUS, crash_handler);
  signal(SIGABRT, crash_handler);
  signal(SIGFPE, crash_handler);
  if (path.empty()) { usage(); return 2; }
  if ((po.ww_bt_clear || po.ww_msb_first || po.ww_rearm || po.ww_prune_hyp) && po.ww < 3) {
    fprintf(stderr, "shaman: --ww-bt-clear, --ww-msb-first, --ww-rearm and --ww-prune-hyp need --ww-decide=3 or 4\n");
    return 2;
  }
  if (po.ww_bt_clear && po.ww_rearm) {
    fprintf(stderr, "shaman: --ww-bt-clear and --ww-rearm exclude each other\n");
    return 2;
  }
  if (threads < 1) threads = 1;
  if (po.char_profile && (plain || threads > 1 || probe_rounds > 0)) {
    fprintf(stderr, "shaman: --char-profile needs the propagator, one worker and no --probe\n");
    return 2;
  }
  if (!learned_path.empty() && (threads > 1 || probe_rounds > 0 || learned_max < 1)) {
    fprintf(stderr, "shaman: --learned needs one worker, no --probe and --learned-max of at least 1\n");
    return 2;
  }
  if (share_max >= 0 && (threads < 2 || probe_rounds > 0 || (share_max > 0 && plain) || share_max > 1000)) {
    fprintf(stderr, "shaman: --share needs --threads of at least 2, no --probe, the propagator unless K is 0, and K up to 1000\n");
    return 2;
  }
  if (keep_max && (keep_max < 1 || keep_max > 1000 || threads > 1 || probe_rounds > 0 || plain || !learned_path.empty())) {
    fprintf(stderr, "shaman: --keep needs K from 1 to 1000, one worker, the propagator, no --probe and no --learned\n");
    return 2;
  }
  if (implied_path.empty() != implied_out_path.empty() ||
      (!implied_path.empty() && (threads > 1 || probe_rounds > 0 || !assume_path.empty() || conflict_limit < 1))) {
    fprintf(stderr, "shaman: --implied and --implied-out go together, with one worker, --conflicts of at least 1, "
                    "no --probe and no --assume\n");
    return 2;
  }
  if (char_dump_path.empty() != po.char_dump_at.empty()) {
    fprintf(stderr, "shaman: --char-dump and --char-dump-at go together\n");
    return 2;
  }

  double w0 = wall_seconds();
  Cnf cnf;
  std::string err;
  if (!cnf.load(path, err)) { fprintf(stderr, "shaman: %s\n", err.c_str()); return 2; }
  printf("c shaman: %s: %d variables, %zu clauses (%.1f s)\n", path.c_str(), cnf.nvars, cnf.nclauses(), wall_seconds() - w0);

  Model model;
  bool have_model = false;
  if (!plain) {
    if (!build_nejati_model(cnf, model, err, ae_relation)) {
      fprintf(stderr, "shaman: no SHA-256 model for this CNF (%s); use --plain\n", err.c_str());
      return 2;
    }
    have_model = true;
    printf("c model: %s\n", model.describe().c_str());
    if (verify) {
      double v0 = wall_seconds();
      std::string rep;
      bool ok = verify_model(cnf, model, rep);
      printf("c %s (%.1f s)\n", rep.c_str(), wall_seconds() - v0);
      if (!ok) { fprintf(stderr, "shaman: the CNF does not imply the SHA-256 model; refusing to propagate\n"); return 2; }
    }
  }

  // ---- workers ---------------------------------------------------------
  std::vector<int> forced_phases, decide_phases, assumptions, lemmas, implied;
  if (!assume_path.empty()) {
    if (probe_rounds > 0) { fprintf(stderr, "shaman: --assume does not combine with --probe\n"); return 2; }
    if (!read_literals(assume_path, cnf.nvars, assumptions, err)) { fprintf(stderr, "shaman: %s\n", err.c_str()); return 2; }
    printf("c %zu assumptions from %s\n", assumptions.size(), assume_path.c_str());
  }
  if (!phases_path.empty()) {
    if (!read_literals(phases_path, cnf.nvars, forced_phases, err)) { fprintf(stderr, "shaman: %s\n", err.c_str()); return 2; }
    printf("c forced decision phase for %zu variables from %s\n", forced_phases.size(), phases_path.c_str());
  }
  if (!decide_phases_path.empty()) {
    if (!read_literals(decide_phases_path, cnf.nvars, decide_phases, err)) { fprintf(stderr, "shaman: %s\n", err.c_str()); return 2; }
    printf("c initial propagator decision phase for %zu variables from %s\n", decide_phases.size(), decide_phases_path.c_str());
  }
  if (!lemmas_path.empty()) {
    size_t n = 0;
    if (!read_clauses(lemmas_path, cnf.nvars, lemmas, n, err)) { fprintf(stderr, "shaman: %s\n", err.c_str()); return 2; }
    printf("c lemmas: %zu clauses from %s\n", n, lemmas_path.c_str());
  }
  if (!implied_path.empty()) {
    size_t n = 0;
    if (!read_clauses(implied_path, cnf.nvars, implied, n, err)) { fprintf(stderr, "shaman: %s\n", err.c_str()); return 2; }
    printf("c implied: %zu clauses to test from %s\n", n, implied_path.c_str());
  }
  if (!char_reference_path.empty()) {
    if (!read_literals(char_reference_path, cnf.nvars, po.char_reference, err)) { fprintf(stderr, "shaman: %s\n", err.c_str()); return 2; }
    printf("c char-profile reference: %zu literals from %s\n", po.char_reference.size(), char_reference_path.c_str());
  }
  if (have_model) {
    std::string ww;
    if (po.ww) ww = " ww-decide=" + std::to_string(po.ww);
    if (po.ww_bt_clear) ww += " ww-bt-clear";
    if (po.ww_msb_first) ww += " ww-msb-first";
    if (po.ww_rearm) ww += " ww-rearm";
    if (po.ww_prune_hyp) ww += " ww-prune-hyp";
    if (po.char_profile) ww += " char-profile";
    printf("c propagator: %s%s%s%s%s%s\n", po.propagate ? "" : "observe-only ", po.bitslice ? "bitslice " : "",
           po.chain ? "chain " : "", po.minimize ? "minimize " : "", po.forgettable ? "forgettable" : "permanent-reasons",
           ww.c_str());
  } else
    printf("c propagator: none (plain CaDiCaL %s)\n", CaDiCaL::Solver::version());
  if (threads > 1) printf("c portfolio of %d workers\n", threads);
  fflush(stdout);

  struct Worker {
    int id = 0, res = 0;
    double cpu = 0;
    CaDiCaL::Solver *S = nullptr;
    ShaProp *prop = nullptr;
    std::string config;
    std::vector<int> audit;
    LearnedDump learned;
    ShareLearner slearn;
    ShareSource ssource;
    long long conflicts = 0;
    std::vector<std::pair<char, long long>> implied; // --implied: per clause, the answer and its conflicts
  };
  Shared shared;
  std::vector<Worker> workers((size_t) threads);
  std::atomic<int> winner(-1);
  std::atomic<bool> stop(false), bad_option(false);
  const double deadline = tlimit > 0 ? wall_seconds() + tlimit : 0;
  struct Stop : CaDiCaL::Terminator {
    std::atomic<bool> *flag;
    double end, cpu_end;
    unsigned calls = 0;
    bool terminate() override {
      if (flag->load(std::memory_order_relaxed)) return true;
      if (end > 0 && wall_seconds() > end) return true;
      // getrusage is a system call: look at the CPU clock on every 256th call
      return cpu_end > 0 && (++calls & 255) == 0 && cpu_seconds() > cpu_end;
    }
  };
  auto body = [&](int id) {
    Worker &w = workers[(size_t) id];
    w.id = id;
    if (id < (int) cores.size()) {
      cpu_set_t set;
      CPU_ZERO(&set);
      CPU_SET(cores[(size_t) id], &set);
      pthread_setaffinity_np(pthread_self(), sizeof set, &set);
    }
    CaDiCaL::Solver *S = new CaDiCaL::Solver;
    w.S = S;
    if (quiet || threads > 1) S->set("quiet", 1);
    S->set("seed", seed + id);
    // Congruence closure re-finds the same ~11k gate equivalences every round
    // on these encodings (17 rounds, 186k "congruent" for 40k variables on a
    // 26-step instance) and took ~8% of a full solve; off by default.
    S->set("congruence", 0);
    // Diversification of the portfolio: worker 0 runs the plain configuration.
    char cfg[96];
    snprintf(cfg, sizeof cfg, "seed=%d", seed + id);
    w.config = cfg;
    if (id > 0 && share_max < 0) {
      switch (id % 4) {
      case 1: S->set("phase", 0); w.config += " phase=0"; break;
      case 2: S->set("stabilize", 0); w.config += " stabilize=0"; break;
      case 3: S->set("phase", 0); S->set("shuffle", 1); S->set("shufflerandom", 1); w.config += " phase=0 shuffle"; break;
      default: break;
      }
    }
    for (auto &kv : sets)
      if (!S->set(kv.first.c_str(), kv.second)) { bad_option = true; return; }
    S->resize(cnf.nvars);
    for (int l : cnf.lits) S->add(l);
    for (int l : lemmas) S->add(l);
    if (!learned_path.empty()) {
      w.learned.S = S;
      w.learned.max = learned_max;
      S->connect_learner(&w.learned);
    }
    if (share_max > 0 || keep_max > 0) {
      w.slearn.sh = w.ssource.sh = &shared;
      w.slearn.id = w.ssource.id = id;
      w.slearn.max = keep_max > 0 ? keep_max : share_max;
      w.ssource.own = keep_max > 0;
      S->connect_learner(&w.slearn);
    }
    for (int l : forced_phases) S->phase(l);
    Stop st;
    st.flag = &stop;
    st.end = deadline;
    st.cpu_end = cpu_limit;
    S->connect_terminator(&st);
    if (have_model) {
      w.prop = new ShaProp(S, model, po);
      if (!audit_path.empty()) w.prop->audit = &w.audit;
      if (share_max > 0 || keep_max > 0) w.prop->import = &w.ssource;
      for (int l : decide_phases) w.prop->set_decide_phase(l);
    }
    struct timespec t0, t1;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t0);
    int r = 0;
    if (probe_rounds > 0 && have_model) {
      // Lookahead ("speculative") rounds.  Every candidate literal is assumed
      // in turn and propagated through the CNF and the SHA-256 propagator.
      // A literal whose assumption conflicts is false; a literal implied by
      // both polarities of a candidate is true.  Both are consequences of the
      // formula and are added as unit clauses.
      std::vector<int> cand;
      for (int v = 1; v <= cnf.nvars; v++) {
        int code = model.var_pb[v];
        if (code < 0) continue;
        int role = code & 3;
        if (probe_set == "diff" && role != 2) continue;
        if (probe_set == "value" && role == 2) continue;
        cand.push_back(v);
      }
      const size_t L = 2 * ((size_t) cnf.nvars + 1);
      std::vector<uint32_t> mark(L, 0);
      std::vector<uint8_t> root(L, 0);
      auto idx = [](int lit) { return 2 * (size_t) std::abs(lit) + (lit < 0); };
      uint32_t pid = 0;
      std::vector<int> imp;
      for (int round = 0; round < probe_rounds && !r && !st.terminate(); round++) {
        double p0 = wall_seconds();
        long probes = 0, failed = 0, necessary = 0;
        size_t root_count = 0, implied_total = 0;
        uint64_t notified0 = w.prop->stats.notified;
        // literals implied without assumptions (root level)
        std::fill(root.begin(), root.end(), 0);
        int rr = S->propagate();
        if (rr) { r = rr; break; }
        S->implied(imp);
        for (int x : imp) root[idx(x)] = 1;
        root_count = imp.size();
        for (int v : cand) {
          if (st.terminate()) break;
          if (root[idx(v)] || root[idx(-v)] || S->fixed(v)) continue;
          if (++pid == 0) {
            std::fill(mark.begin(), mark.end(), 0);
            pid = 1;
          }
          S->assume(v);
          int r1 = S->propagate();
          probes++;
          if (r1 == 10) { r = 10; break; }
          if (r1 == 20) { S->add(-v); S->add(0); failed++; root[idx(-v)] = 1; continue; }
          S->implied(imp);
          implied_total += imp.size();
          for (int x : imp) if (!root[idx(x)]) mark[idx(x)] = pid;
          if (st.terminate()) break;
          S->assume(-v);
          int r2 = S->propagate();
          probes++;
          if (r2 == 10) { r = 10; break; }
          if (r2 == 20) { S->add(v); S->add(0); failed++; root[idx(v)] = 1; continue; }
          S->implied(imp);
          implied_total += imp.size();
          for (int x : imp)
            if (!root[idx(x)] && mark[idx(x)] == pid && x != v && x != -v) {
              S->add(x); S->add(0); necessary++; root[idx(x)] = 1;
            }
        }
        if (threads == 1 || id == 0)
          printf("c probe round %d: %ld probes, %ld failed literals, %ld necessary assignments, %.1f s"
                 " (root literals %zu, implied per probe %.1f, propagator notifications %llu)\n", round, probes,
                 failed, necessary, wall_seconds() - p0, root_count, probes ? (double) implied_total / probes : 0.0,
                 (unsigned long long) (w.prop->stats.notified - notified0));
        fflush(stdout);
        if (r || round + 1 == probe_rounds || st.terminate()) break;
        S->limit("conflicts", probe_interval);
        r = S->solve();
      }
    }
    if (!r && !implied.empty()) {
      // --implied.  A first call with no conflict to spend propagates at the
      // root.  Then every clause is tested on its own: a literal that is fixed
      // true makes it true at the root; otherwise its negation is assumed.
      S->limit("conflicts", 0);
      r = S->solve();
      long long before = (long long) S->get_statistic_value("conflicts");
      for (size_t at = 0; !r && at < implied.size() && !st.terminate();) {
        size_t end = at;
        while (implied[end]) end++;
        char what = 'u';
        for (size_t k = at; k < end; k++)
          if (S->fixed(implied[k]) > 0) what = 'r';
        if (what != 'r') {
          for (size_t k = at; k < end; k++) S->assume(-implied[k]);
          S->limit("conflicts", (int) conflict_limit);
          const int t = S->solve();
          what = t == 20 ? 'i' : t == 10 ? 'n' : 'u';
        }
        const long long now = (long long) S->get_statistic_value("conflicts");
        w.implied.push_back({what, now - before});
        before = now;
        at = end + 1;
      }
    } else if (!r && !st.terminate()) {
      if (conflict_limit >= 0) S->limit("conflicts", conflict_limit);
      for (int l : assumptions) S->assume(l);
      r = S->solve();
    }
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t1);
    w.cpu = (double) (t1.tv_sec - t0.tv_sec) + (double) (t1.tv_nsec - t0.tv_nsec) * 1e-9;
    w.res = r;
    w.conflicts = (long long) S->get_statistic_value("conflicts");
    if (r == 10 || r == 20) {
      int expect = -1;
      if (winner.compare_exchange_strong(expect, id)) stop = true;
    }
    S->disconnect_terminator();
  };
  double s0 = wall_seconds();
  if (threads == 1)
    body(0);
  else {
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; t++) pool.emplace_back(body, t);
    for (auto &t : pool) t.join();
  }
  double solve_wall = wall_seconds() - s0;
  if (bad_option) { fprintf(stderr, "shaman: bad CaDiCaL option\n"); return 2; }
  int win = winner.load();
  double total_cpu = 0;
  for (auto &w : workers) total_cpu += w.cpu;
  if (threads > 1) {
    long long all = 0;
    for (auto &w : workers) {
      all += w.conflicts;
      printf("c worker %2d: %-28s %s after %.2f s cpu, %lld conflicts%s\n", w.id, w.config.c_str(),
             w.res == 10 ? "SAT" : w.res == 20 ? "UNSAT" : "stopped", w.cpu, w.conflicts, w.id == win ? "  <- winner" : "");
      if (share_max > 0)
        printf("c worker %2d shared: %llu clauses out, %llu in, %llu left out\n", w.id, (unsigned long long) w.slearn.exported,
               (unsigned long long) (w.prop ? w.prop->stats.imported : 0),
               (unsigned long long) (w.prop ? w.prop->stats.import_skipped : 0));
    }
    printf("c portfolio: %d workers, %lld conflicts in all, %lld by the winner, %.2f s wall\n", threads, all,
           win >= 0 ? workers[(size_t) win].conflicts : -1LL, solve_wall);
    if (share_max >= 0) printf("c share: clauses of at most %d literals, %zu in the pool\n", share_max, shared.clauses.size());
  }
  Worker &W = workers[(size_t) (win < 0 ? 0 : win)];
  CaDiCaL::Solver &S = *W.S;
  int res = W.res;
  if (!quiet && threads == 1) S.statistics();
  if (W.prop) {
    const PropStats &st = W.prop->stats;
    double tps = ticks_per_second();
    printf("c --- [ sha256 propagator%s ] ---\n", threads > 1 ? " (winning worker)" : "");
    printf("c notified %llu  backtracks %llu  cb_propagate %llu\n", (unsigned long long) st.notified,
           (unsigned long long) st.backtracks, (unsigned long long) st.cb_propagate_calls);
    printf("c evals      bitslice %llu  chain %llu (fwd steps %llu, bwd steps %llu)\n", (unsigned long long) st.fn3_evals,
           (unsigned long long) st.chain_evals, (unsigned long long) st.chain_fwd_steps, (unsigned long long) st.chain_bwd_steps);
    printf("c implied    bitslice %llu  chain %llu  derived %llu\n", (unsigned long long) st.props_fn3,
           (unsigned long long) st.props_chain, (unsigned long long) st.props_virtual);
    printf("c conflicts  bitslice %llu  chain %llu  derived %llu\n", (unsigned long long) st.confl_fn3,
           (unsigned long long) st.confl_chain, (unsigned long long) st.confl_virtual);
    printf("c reasons %llu (chain %llu)  avg size %.2f  (%.2f before minimising)  avg window %.2f cols  filter calls %llu\n",
           (unsigned long long) st.reasons, (unsigned long long) st.reason_chain,
           st.reasons ? (double) st.reason_lits / st.reasons : 0.0,
           st.reasons ? (double) st.reason_lits_before / st.reasons : 0.0,
           st.reasons ? (double) st.reason_window_cols / st.reasons : 0.0, (unsigned long long) st.explain_filter_calls);
    printf("c time       notify %.2f s  propagate %.2f s  explain %.2f s\n", st.ticks_notify / tps,
           st.ticks_propagate / tps, st.ticks_explain / tps);
    printf("c propagator decisions %llu  bwd redundant %llu\n", (unsigned long long) st.decisions, (unsigned long long) st.bwd_redundant);
    if (po.ww) {
      const long long dec = (long long) S.get_statistic_value("decisions");
      printf("c ww-decide=%d: %llu of %lld decisions (%.2f%%)  calls %llu  visits %llu  derived %llu  time %.3f s"
             " (%.2f us per call)\n",
             po.ww, (unsigned long long) st.ww_decisions, dec, dec > 0 ? 100.0 * (double) st.ww_decisions / (double) dec : 0.0,
             (unsigned long long) st.ww_calls, (unsigned long long) st.ww_visits, (unsigned long long) st.ww_derived,
             st.ticks_ww / tps, st.ww_calls ? 1e6 * (double) st.ticks_ww / tps / (double) st.ww_calls : 0.0);
      if (po.ww >= 3)
        printf("c ww dead sums %llu (%.2f%% of visits)\n", (unsigned long long) st.ww_dead,
               st.ww_visits ? 100.0 * (double) st.ww_dead / (double) st.ww_visits : 0.0);
    }
    printf("c gauss: runs %llu implied %llu (unused %llu) conflicts %llu\n",
           (unsigned long long) st.gauss_runs, (unsigned long long) st.gauss_implied,
           (unsigned long long) st.gauss_col_implied, (unsigned long long) st.gauss_confl);
    if (po.char_profile) {
      long ref_false = -1; // reference literals the model makes false; -1: no model
      if (res == 10) {
        ref_false = 0;
        for (int l : po.char_reference) ref_false += S.val(l) != l;
      }
      print_char_profile(W.prop->char_profile(), (long long) S.get_statistic_value("conflicts"),
                         (unsigned long long) st.backtracks, po.char_reference.size(), ref_false);
      if (!char_dump_path.empty()) {
        const CharProfile &cp = W.prop->char_profile();
        if (!write_char_dump(cp, char_dump_path)) {
          fprintf(stderr, "shaman: cannot write %s\n", char_dump_path.c_str());
          return 2;
        }
        printf("c char-dump: %zu of the %zu conflicts asked for, written to %s\n", cp.dumps.size(),
               po.char_dump_at.size(), char_dump_path.c_str());
      }
    }
  }
  if (keep_max > 0)
    printf("c keep: %llu clauses of at most %d literals learned, %llu taken back in\n", (unsigned long long) W.slearn.exported,
           keep_max, (unsigned long long) (W.prop ? W.prop->stats.imported : 0));
  if (!learned_path.empty()) {
    const LearnedDump &ld = W.learned;
    uint64_t all = 0;
    for (uint64_t x : ld.sizes) all += x;
    if (!write_learned(ld, learned_path)) {
      fprintf(stderr, "shaman: cannot write %s\n", learned_path.c_str());
      return 2;
    }
    printf("c learned: %llu clauses, %zu of them of at most %d literals, written to %s\n", (unsigned long long) all,
           ld.at.size(), ld.max, learned_path.c_str());
  }
  if (!implied_path.empty()) {
    size_t n[4] = {0, 0, 0, 0};
    FILE *f = fopen(implied_out_path.c_str(), "w");
    bool ok = f != nullptr;
    if (f) {
      if (fprintf(f, "shaman implied 1\n") < 0) ok = false;
      for (auto &x : W.implied) {
        n[x.first == 'r' ? 0 : x.first == 'i' ? 1 : x.first == 'n' ? 2 : 3]++;
        if (fprintf(f, "%c %lld\n", x.first, x.second) < 0) ok = false;
      }
      if (fprintf(f, "end %zu\n", W.implied.size()) < 0) ok = false;
      if (fclose(f) != 0) ok = false;
    }
    if (!ok) {
      fprintf(stderr, "shaman: cannot write %s\n", implied_out_path.c_str());
      return 2;
    }
    printf("c implied: %zu clauses tested with at most %ld conflicts each: %zu true at the root, %zu implied, "
           "%zu falsified by a model, %zu undecided; written to %s\n",
           W.implied.size(), conflict_limit, n[0], n[1], n[2], n[3], implied_out_path.c_str());
  }
  printf("c solve time: %.2f s cpu, %.2f s wall\n", total_cpu, solve_wall);

  if (!audit_path.empty()) {
    // One file per worker: <path> for a single worker, <path>.w<i> otherwise.
    for (auto &w : workers) {
      std::string fn = threads == 1 ? audit_path : audit_path + ".w" + std::to_string(w.id);
      FILE *f = fopen(fn.c_str(), "w");
      long written = 0;
      bool ok = f != nullptr;
      if (f) {
        for (int l : w.audit) {
          if (l) { if (fprintf(f, "%d ", l) < 0) ok = false; }
          else { if (fprintf(f, "0\n") < 0) ok = false; written++; }
        }
        if (fclose(f) != 0) ok = false;
      }
      unsigned long long expect = w.prop ? (unsigned long long) w.prop->stats.reasons : 0ULL;
      printf("c audit: worker %d wrote %ld reason clauses to %s (propagator reported %llu)%s\n", w.id, written,
             fn.c_str(), expect, ok && (unsigned long long) written == expect ? "" : "  WRITE PROBLEM");
      if (!ok || (unsigned long long) written != expect) {
        fprintf(stderr, "shaman: audit file %s incomplete\n", fn.c_str());
        return 3;
      }
    }
  }

  int rc = 0;
  if (res == 10) {
    // Never claim SAT for an assignment that falsifies an input clause.
    long bad = falsified_clauses(S, cnf);
    printf("c model check: %s\n", bad ? (std::to_string(bad) + " input clauses FALSIFIED").c_str()
                                     : "every input clause satisfied");
    bool good = bad == 0;
    if (good && have_model) good = replay(S, model, need_collision);
    printf(bad ? "s UNKNOWN\n" : "s SATISFIABLE\n");
    if (have_model && !bad)
      printf("c %s check: %s\n", need_collision ? "collision" : "replay", good ? "VERIFIED" : "FAILED");
    if (print_model) {
      printf("v");
      for (int v = 1; v <= cnf.nvars; v++) printf(" %d", S.val(v) > 0 ? v : -v);
      printf(" 0\n");
    }
    rc = good ? 10 : 1;
  } else if (res == 20) {
    if (!assumptions.empty()) {
      // The subset of the assumptions CaDiCaL used to refute them (not
      // necessarily minimal).  Empty: the formula is UNSAT on its own.
      std::vector<int> core;
      for (int l : assumptions)
        if (S.failed(l)) core.push_back(l);
      printf("c UNSAT under %zu assumptions; %zu of them failed\n", assumptions.size(), core.size());
      printf("f");
      for (int l : core) printf(" %d", l);
      printf(" 0\n");
    }
    printf("s UNSATISFIABLE\n");
    rc = 20;
  } else {
    printf("s UNKNOWN\n");
    rc = 0;
  }
  fflush(stdout);
  for (auto &w : workers) {
    if (w.prop) { w.S->disconnect_external_propagator(); delete w.prop; }
    delete w.S;
  }
  return rc;
}
