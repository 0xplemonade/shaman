// shaman -- CaDiCaL with an exact SHA-256 pair-domain propagator.
#include "cadical.hpp"
#include "g4_shm_blackboard.hpp"
#include "model.hpp"
#include "round_profile.hpp"
#include "shaman_fiber_engine.hpp"
#include "shaprop.hpp"
#include <algorithm>
#include <cerrno>
#include <cctype>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <atomic>
#include <mutex>
#include <csignal>
#include <execinfo.h>
#include <unistd.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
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
static double thread_cpu_seconds() {
  struct timespec ts;
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
  return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}
static inline uint64_t main_rdtsc() {
#if defined(__x86_64__) || defined(_M_X64)
  return __builtin_ia32_rdtsc();
#elif defined(__aarch64__)
  uint64_t v; asm volatile("mrs %0, cntvct_el0" : "=r"(v)); return v;
#else
  return 0;
#endif
}
static double ticks_per_second() {
  uint64_t t0 = main_rdtsc();
  double w0 = wall_seconds();
  while (wall_seconds() - w0 < 0.05) {}
  double dt = wall_seconds() - w0;
  double rate = (double) (main_rdtsc() - t0) / (dt > 1e-9 ? dt : 1e-9);
  return rate > 1.0 ? rate : 1.0;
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
static long falsified_clauses(CaDiCaL::Solver &S, const Cnf &cnf,
                              const std::vector<uint8_t> *flip_var = nullptr) {
  long bad = 0;
  bool sat = false;
  for (int l : cnf.lits) {
    if (!l) {
      if (!sat) bad++;
      sat = false;
    } else if (!sat) {
      const int v = std::abs(l);
      const int fl = (flip_var && (size_t) v < flip_var->size() && (*flip_var)[(size_t) v]) ? -l : l;
      if (S.val(fl) == fl) sat = true;
    }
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
  if (M.is_quotient) {
    printf("c quotient model: skipping Nejati replay (all CNF clauses verified)\n");
    return true;
  }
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

static std::atomic<int> g_sig_stop{0};
static void interrupt_handler(int sig) {
  int prev = g_sig_stop.exchange(sig, std::memory_order_relaxed);
  if (prev != 0) {
    signal(sig, SIG_DFL);
    raise(sig);
  }
}

static bool parse_long_range(const char *s, long lo, long hi, long &out) {
  if (!s || !*s) return false;
  char *ep = nullptr;
  errno = 0;
  long v = strtol(s, &ep, 10);
  if (errno || ep == s || *ep != '\0' || v < lo || v > hi) return false;
  out = v;
  return true;
}

static uint64_t r40_splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

// Strict 64-bit unsigned seed parser (decimal or 0x-hex) + CaDiCaL [0, 2e9] mapper.
// Preserves 100% bit-exact seeds for all 0 <= s <= 2,000,000,000 while eliminating
// atoi() UB and silent CaDiCaL clamping on seeds > 2e9 or multi-worker offsets.
static bool parse_seed_u64(const char *s, uint64_t &out) {
  if (!s || !*s) return false;
  while (*s == ' ' || *s == '\t') ++s;
  if (!*s || *s == '-') return false;
  if (*s == '+') ++s;
  if (!*s) return false;
  char *ep = nullptr;
  errno = 0;
  const int base = (s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) ? 16 : 10;
  unsigned long long v = strtoull(s, &ep, base);
  if (errno || ep == s || *ep != '\0') return false;
  out = (uint64_t) v;
  return true;
}

static inline int cadical_seed_from_u64(uint64_t s) {
  constexpr uint64_t kCadicalMaxPlus1 = 2000000001ULL; // CaDiCaL OPTION(seed, 0, 0, 2e9)
  return (s < kCadicalMaxPlus1) ? (int) s : (int) (r40_splitmix64(s) % kCadicalMaxPlus1);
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
  ShaProp *seis_prop = nullptr;
  int max = 0;
  bool keep_cur = false;
  std::vector<uint64_t> sizes;
  std::vector<int> lits;    // the kept clauses, each ended by 0
  std::vector<int64_t> at;  // per kept clause
  std::vector<int> cur_seis;
  LearnedDump() : sizes(SIZES, 0) {}
  bool learning(int size) override {
    sizes[(size_t) (size >= SIZES ? SIZES - 1 : size < 0 ? 0 : size)]++;
    keep_cur = (size >= 1 && size <= max);
    if (keep_cur) at.push_back(S->get_statistic_value("conflicts"));
    if (seis_prop && size >= 1) {
      cur_seis.clear();
      if ((int) cur_seis.capacity() < size) cur_seis.reserve((size_t) size);
      return true;
    }
    return keep_cur;
  }
  void learn(int lit) override {
    if (keep_cur) lits.push_back(lit);
    if (seis_prop) {
      if (lit) cur_seis.push_back(lit);
      else seis_prop->on_learn_clause(cur_seis);
    }
  }
};

// --share: the workers' learned clauses of at most K literals, in the order
// they arrive.  A worker's learner appends; its propagator reads the clauses
// of the other workers from where it left off.
struct Shared {
  std::mutex m;
  std::vector<std::vector<int>> clauses;
  std::vector<int> owner;
};

struct SeismicLearner : CaDiCaL::Learner {
  ShaProp *prop = nullptr;
  std::vector<int> cur;
  bool learning(int size) override {
    if (!prop || size < 1) return false;
    cur.clear();
    if ((int) cur.capacity() < size) cur.reserve((size_t) size);
    return true;
  }
  void learn(int lit) override {
    if (lit) cur.push_back(lit);
    else prop->on_learn_clause(cur);
  }
};

// Pure 2-step propositional resolution closure for binary equivalence / XOR gates:
//   (-x v y) & (x v -y) & (x v y v z) & (-x v -y v z)  ==>  (z)
//   (x v y) & (-x v -y) & (x v -y v z) & (-x v y v z)  ==>  (z)
// Closes the common BCP blind spot where locking L == R (or L != R) via binary clauses
// fails to unit-propagate D = 0 (or D = 1) through 4-clause XOR gates, feeding ShaProp
// and --ew-adder all implied root D units automatically with 100% propositional soundness.
static size_t emit_propositional_d_closure(const Cnf &cnf, CaDiCaL::Solver &S, bool log_msg,
                                           const std::vector<uint8_t> *flip_var = nullptr) {
  auto enc_lit = [](int l) -> uint32_t {
    const uint32_t v = (uint32_t) (l < 0 ? -l : l);
    return (v << 1) | (l < 0 ? 1u : 0u);
  };
  auto enc_bin = [&](int a, int b) -> uint64_t {
    uint32_t ea = enc_lit(a), eb = enc_lit(b);
    if (ea > eb) std::swap(ea, eb);
    return ((uint64_t) ea << 32) | (uint64_t) eb;
  };
  auto enc_vpair = [](int va, int vb) -> uint64_t {
    if (va > vb) std::swap(va, vb);
    return ((uint64_t) (uint32_t) va << 32) | (uint64_t) (uint32_t) vb;
  };

  std::unordered_set<int> units;
  std::unordered_set<uint64_t> bins;
  std::vector<uint64_t> cand_vpairs;
  for (size_t i = 0; i < cnf.lits.size();) {
    size_t j = i;
    while (j < cnf.lits.size() && cnf.lits[j] != 0) ++j;
    const size_t len = j - i;
    if (len == 1) {
      units.insert(cnf.lits[i]);
    } else if (len == 2) {
      const int a = cnf.lits[i], b = cnf.lits[i + 1];
      const int va = a < 0 ? -a : a, vb = b < 0 ? -b : b;
      if (va != vb) {
        if (bins.insert(enc_bin(a, b)).second)
          cand_vpairs.push_back(enc_vpair(va, vb));
      }
    }
    i = j + 1;
  }
  if (cand_vpairs.empty()) return 0;

  std::unordered_set<uint64_t> eq_pairs, neq_pairs;
  for (uint64_t vp : cand_vpairs) {
    const int x = (int) (vp >> 32);
    const int y = (int) (vp & 0xFFFFFFFFu);
    if (bins.count(enc_bin(-x, y)) && bins.count(enc_bin(x, -y)))
      eq_pairs.insert(vp);
    if (bins.count(enc_bin(x, y)) && bins.count(enc_bin(-x, -y)))
      neq_pairs.insert(vp);
  }
  if (eq_pairs.empty() && neq_pairs.empty()) return 0;

  // Map (vp, z) -> 2-bit bitmask of required complementary 3-lit XOR clauses.
  struct Key {
    uint64_t vp;
    int z;
    bool operator==(const Key &o) const { return vp == o.vp && z == o.z; }
  };
  struct KeyHash {
    size_t operator()(const Key &k) const {
      uint64_t h = k.vp ^ ((uint64_t) (uint32_t) k.z * 0x9e3779b97f4a7c15ULL);
      h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL;
      h ^= h >> 27; h *= 0x94d049bb133111ebULL;
      return (size_t) (h ^ (h >> 31));
    }
  };
  std::unordered_map<Key, uint8_t, KeyHash> eq_seen, neq_seen;
  std::vector<int> derived;

  for (size_t i = 0; i < cnf.lits.size();) {
    size_t j = i;
    while (j < cnf.lits.size() && cnf.lits[j] != 0) ++j;
    if (j - i == 3) {
      const int cl[3] = {cnf.lits[i], cnf.lits[i + 1], cnf.lits[i + 2]};
      for (int k = 0; k < 3; ++k) {
        int u = cl[(k + 1) % 3], v = cl[(k + 2) % 3];
        const int z = cl[k];
        int vu = u < 0 ? -u : u, vv = v < 0 ? -v : v;
        if (vu == vv) continue;
        if (vu > vv) { std::swap(vu, vv); std::swap(u, v); }
        const uint64_t vp = ((uint64_t) (uint32_t) vu << 32) | (uint64_t) (uint32_t) vv;
        if ((u > 0) == (v > 0)) {
          if (eq_pairs.count(vp)) {
            uint8_t &m = eq_seen[Key{vp, z}];
            const uint8_t prev = m;
            m |= (u > 0) ? 1u : 2u;
            if (prev != 3u && m == 3u && !units.count(z)) {
              units.insert(z);
              derived.push_back(z);
            }
          }
        } else {
          if (neq_pairs.count(vp)) {
            uint8_t &m = neq_seen[Key{vp, z}];
            const uint8_t prev = m;
            m |= (u > 0) ? 1u : 2u;
            if (prev != 3u && m == 3u && !units.count(z)) {
              units.insert(z);
              derived.push_back(z);
            }
          }
        }
      }
    }
    i = j + 1;
  }

  for (int z : derived) {
    const int v = std::abs(z);
    const int fz = (flip_var && (size_t) v < flip_var->size() && (*flip_var)[(size_t) v]) ? -z : z;
    S.add(fz);
    S.add(0);
  }
  if (log_msg && !derived.empty()) {
    printf("c prop-d: derived %zu root units from binary L==R / L!=R XOR closure\n", derived.size());
  }
  return derived.size();
}

// Strictly verified (f <-> g) global involution SR symmetry breaker for UNSIGNED CNFs ONLY.
// Checks EVERY clause in the CNF: if even 1 clause breaks omega(f <-> g), skips with 0 risk!
static bool try_emit_unsigned_fg_sym(const Cnf &cnf, const Model &model, CaDiCaL::Solver &S, bool log_msg) {
  const int nv = cnf.nvars;
  int delta = 0;
  bool uniform_delta = true;
  int npairs = 0;
  for (size_t i = 1; i < model.pb.size(); ++i) {
    const PairBit &p = model.pb[i];
    if (p.f > 0 && p.g > 0 && p.f != p.g && p.f <= nv && p.g <= nv) {
      const int d = p.g - p.f;
      if (d <= 0) { uniform_delta = false; break; }
      if (delta == 0) delta = d;
      else if (d != delta) { uniform_delta = false; break; }
      if (p.f > delta) { uniform_delta = false; break; }
      npairs++;
    }
  }
  if (!uniform_delta || delta <= 0 || 2 * delta > nv || npairs == 0) {
    if (log_msg) printf("c unsigned-fg-sym: skipped (non-uniform f<->g stride)\n");
    return false;
  }
  // Exact full-circuit involution omega_{f<->g}: v <-> v + delta for all v in [1..delta] (covers all Tseitin aux vars too!)
  std::vector<int> sw((size_t) nv + 1u, 0);
  for (int v = 1; v <= nv; ++v) sw[(size_t) v] = v;
  for (int v = 1; v <= delta; ++v) {
    sw[(size_t) v] = v + delta;
    sw[(size_t) (v + delta)] = v;
  }

  // Hash canonical sorted clauses for O(N) exact involution invariance verification
  auto hash_cl = [](const std::vector<int> &cl) -> uint64_t {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int l : cl) {
      uint64_t x = (uint64_t) (int64_t) l + 0x9e3779b97f4a7c15ULL;
      x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
      h ^= x;
      h *= 0x100000001b3ULL;
    }
    return h ^ ((uint64_t) cl.size() * 0x517cc1b727220a95ULL);
  };
  std::vector<std::vector<int>> orig_cls;
  std::unordered_set<uint64_t> hashes;
  hashes.reserve(cnf.nclauses() * 2 + 16);
  std::vector<int> cur;
  std::vector<int8_t> unit_val((size_t) nv + 1u, 0);
  for (int l : cnf.lits) {
    if (l == 0) {
      if (!cur.empty()) {
        std::sort(cur.begin(), cur.end());
        cur.erase(std::unique(cur.begin(), cur.end()), cur.end());
        if (cur.size() == 1u) {
          int v = std::abs(cur[0]);
          if (v <= nv) unit_val[(size_t) v] = (cur[0] > 0) ? 1 : -1;
        }
        hashes.insert(hash_cl(cur));
        orig_cls.push_back(cur);
        cur.clear();
      }
    } else {
      cur.push_back(l);
    }
  }
  // Exact check: every clause's swapped image must exist in hashes (and exact match on collisions)
  size_t broken = 0;
  std::vector<int> img;
  for (const auto &cl : orig_cls) {
    img.clear();
    img.reserve(cl.size());
    bool unchanged = true;
    for (int l : cl) {
      int v = std::abs(l);
      int sv = (v <= nv) ? sw[(size_t) v] : v;
      if (sv != v) unchanged = false;
      img.push_back(l > 0 ? sv : -sv);
    }
    if (unchanged) continue;
    std::sort(img.begin(), img.end());
    if (hashes.find(hash_cl(img)) == hashes.end()) {
      broken++;
      break;
    }
  }
  if (broken > 0) {
    if (log_msg) printf("c unsigned-fg-sym: skipped (CNF breaks f<->g symmetry — signed CNF protected!)\n");
    return false;
  }
  // Prefer an open 'x' bit (d == +1, f/g unassigned), else first open (f, g) pair in A/E/W
  int pick_f = 0, pick_g = 0;
  auto scan_words = [&](const std::vector<WordPB> &words, bool x_only) {
    for (const auto &w : words) {
      for (int b = 0; b < 32; ++b) {
        int pbi = w[b];
        if (pbi <= 0 || (size_t) pbi >= model.pb.size()) continue;
        const PairBit &p = model.pb[(size_t) pbi];
        if (p.f <= 0 || p.g <= 0 || p.f == p.g || p.f > nv || p.g > nv) continue;
        if (unit_val[(size_t) p.f] != 0 || unit_val[(size_t) p.g] != 0) continue;
        if (x_only && (p.d <= 0 || p.d > nv || unit_val[(size_t) p.d] <= 0)) continue;
        pick_f = p.f; pick_g = p.g;
        return;
      }
    }
  };
  scan_words(model.A, true);
  if (!pick_f) scan_words(model.E, true);
  if (!pick_f) scan_words(model.W, true);
  if (!pick_f) scan_words(model.A, false);
  if (!pick_f) scan_words(model.E, false);
  if (!pick_f) scan_words(model.W, false);
  if (!pick_f) {
    if (log_msg) printf("c unsigned-fg-sym: skipped (no open (f,g) pair found)\n");
    return false;
  }
  S.add(-pick_f);
  S.add(pick_g);
  S.add(0);
  if (log_msg) printf("c unsigned-fg-sym: VERIFIED 0 broken clauses -> emitted SR clause (-%d v %d)\n", pick_f, pick_g);
  return true;
}

struct ShareLearner : CaDiCaL::Learner {
  Shared *sh = nullptr;
  ShaProp *seis_prop = nullptr;
  int id = 0, max = 0;
  std::vector<int> cur;
  uint64_t exported = 0;
  bool learning(int size) override {
    if (size < 1) return false;
    const bool want = (size <= max) || (seis_prop != nullptr);
    if (want) cur.clear();
    return want;
  }
  void learn(int lit) override {
    if (lit) {
      cur.push_back(lit);
      return;
    }
    if (seis_prop) seis_prop->on_learn_clause(cur);
    if ((int) cur.size() <= max) {
      std::lock_guard<std::mutex> g(sh->m);
      sh->clauses.push_back(cur);
      sh->owner.push_back(id);
      exported++;
    }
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

// =============================================================================
// Persistent Incremental Assumption-Mode /dev/shm Daemon Worker (Rank #1)
// Loads base CNF + ShaProp ONCE, loops over /dev/shm CubeJobs via S->assume(),
// streams S->failed() UNSAT cores + short bridge learned clauses to GPU b12x,
// and imports GPU 2-SAC / broadcast binary clauses at level 0 via S->add().
// =============================================================================
struct BridgeMap {
  int nvars = 0;
  uint32_t track_lo = 0;
  uint32_t track_hi = 0;
  const Model *model = nullptr;
  std::vector<int32_t> var_to_bridge; // var -> (bit_id << 2) | role (0=f, 1=g, 2=d), or -1
  std::vector<int16_t> var_to_step;   // var -> SHA-256 step, or -99

  void init(const Model &m, int nv, uint32_t t_lo, uint32_t t_hi) {
    model = &m;
    nvars = nv;
    track_lo = t_lo;
    track_hi = t_hi;
    var_to_bridge.assign((size_t) nv + 1, -1);
    var_to_step.assign((size_t) nv + 1, -99);
    for (int s = -4; s < m.steps; ++s) {
      size_t idx = (size_t) (s + 4);
      if (idx >= m.A.size() || idx >= m.E.size()) continue;
      for (uint32_t is_e = 0; is_e < 2u; ++is_e) {
        const WordPB &w = is_e ? m.E[idx] : m.A[idx];
        for (uint32_t b = 0; b < 32u; ++b) {
          int pid = w[b];
          if (pid <= 0 || pid >= (int) m.pb.size()) continue;
          const PairBit &pb = m.pb[pid];
          if (pb.f > 0 && pb.f <= nv && var_to_step[pb.f] == -99) var_to_step[pb.f] = (int16_t) s;
          if (pb.g > 0 && pb.g <= nv && var_to_step[pb.g] == -99) var_to_step[pb.g] = (int16_t) s;
          if (pb.d > 0 && pb.d <= nv && var_to_step[pb.d] == -99) var_to_step[pb.d] = (int16_t) s;
        }
      }
    }
    uint64_t span = (t_hi >= t_lo) ? ((uint64_t) t_hi - (uint64_t) t_lo + 1ULL) : 0ULL;
    if (span > 16ULL) span = 16ULL;
    uint32_t n_tsteps = (uint32_t) span;
    for (uint32_t so = 0; so < n_tsteps; ++so) {
      uint64_t step = (uint64_t) t_lo + so;
      if (step >= (uint64_t) m.steps) continue;
      size_t idx = (size_t) step + 4u;
      if (idx >= m.A.size() || idx >= m.E.size()) continue;
      for (uint32_t is_e = 0; is_e < 2u; ++is_e) {
        const WordPB &w = is_e ? m.E[idx] : m.A[idx];
        for (uint32_t b = 0; b < 32u; ++b) {
          int pid = w[b];
          if (pid <= 0 || pid >= (int) m.pb.size()) continue;
          const PairBit &pb = m.pb[pid];
          uint32_t bid = so * 64u + (is_e ? 32u : 0u) + b;
          if (pb.f > 0 && pb.f <= nv && var_to_bridge[pb.f] < 0)
            var_to_bridge[pb.f] = (int32_t) ((bid << 2) | 0u);
          if (pb.g > 0 && pb.g <= nv && pb.g != pb.f && var_to_bridge[pb.g] < 0)
            var_to_bridge[pb.g] = (int32_t) ((bid << 2) | 1u);
          if (pb.d > 0 && pb.d <= nv && var_to_bridge[pb.d] < 0)
            var_to_bridge[pb.d] = (int32_t) ((bid << 2) | 2u);
        }
      }
    }
  }

  bool lit_to_packed(int lit, uint16_t &out_pk) const {
    int v = std::abs(lit);
    if (v <= 0 || v > nvars) return false;
    int32_t code = var_to_bridge[(size_t) v];
    if (code < 0) return false;
    uint32_t bid = (uint32_t) code >> 2;
    uint32_t role = (uint32_t) code & 3u;
    bool pos = (lit > 0);
    uint32_t sat4 = (role == 0u) ? (pos ? 0xCu : 0x3u)
                  : (role == 1u) ? (pos ? 0xAu : 0x5u)
                                 : (pos ? 0x6u : 0x9u);
    out_pk = (uint16_t) ((bid & 0x3FFu) | ((sat4 & 0xFu) << 10));
    return true;
  }

  // Decode a packed bridge literal into 1 or 2 CaDiCaL disjunctive literals.
  bool packed_to_lits(uint16_t pk, int out_lits[2], int &out_cnt) const {
    out_cnt = 0;
    if (!model) return false;
    uint32_t bid = pk & 0x3FFu;
    uint32_t sat4 = (pk >> 10) & 0xFu;
    uint32_t so = bid / 64u;
    uint32_t rem = bid % 64u;
    bool is_e = (rem >= 32u);
    uint32_t b = rem & 31u;
    size_t idx = (size_t) (track_lo + so) + 4u;
    if (idx >= model->A.size() || idx >= model->E.size()) return false;
    int pid = is_e ? model->E[idx][b] : model->A[idx][b];
    if (pid <= 0 || pid >= (int) model->pb.size()) return false;
    const PairBit &pb = model->pb[pid];
    switch (sat4) {
    case 0xCu: if (pb.f > 0) { out_lits[0] = pb.f; out_cnt = 1; return true; } return false;
    case 0x3u: if (pb.f > 0) { out_lits[0] = -pb.f; out_cnt = 1; return true; } return false;
    case 0xAu: if (pb.g > 0) { out_lits[0] = pb.g; out_cnt = 1; return true; } return false;
    case 0x5u: if (pb.g > 0) { out_lits[0] = -pb.g; out_cnt = 1; return true; } return false;
    case 0x6u: if (pb.d > 0) { out_lits[0] = pb.d; out_cnt = 1; return true; } return false;
    case 0x9u: if (pb.d > 0) { out_lits[0] = -pb.d; out_cnt = 1; return true; } return false;
    case 0xEu: // != (0,0) <=> f v g
      if (pb.f > 0 && pb.g > 0) { out_lits[0] = pb.f; out_lits[1] = pb.g; out_cnt = (pb.f == pb.g) ? 1 : 2; return true; }
      return false;
    case 0xDu: // != (0,1) <=> f v -g
      if (pb.f > 0 && pb.g > 0 && pb.f != pb.g) { out_lits[0] = pb.f; out_lits[1] = -pb.g; out_cnt = 2; return true; }
      return false;
    case 0xBu: // != (1,0) <=> -f v g
      if (pb.f > 0 && pb.g > 0 && pb.f != pb.g) { out_lits[0] = -pb.f; out_lits[1] = pb.g; out_cnt = 2; return true; }
      return false;
    case 0x7u: // != (1,1) <=> -f v -g
      if (pb.f > 0 && pb.g > 0) { out_lits[0] = -pb.f; out_lits[1] = -pb.g; out_cnt = (pb.f == pb.g) ? 1 : 2; return true; }
      return false;
    default:
      return false;
    }
  }

  // Merge same-bit_id disjunctive literals into a compact <=7-bit clause (De Morgan exact).
  bool pack_merged_compact(const std::vector<int> &clause_lits, uint8_t flags, g4_shm::CompactClause &out_cl) const {
    if (clause_lits.empty()) return false;
    uint16_t ubid[7];
    uint8_t usat[7];
    uint8_t n_uniq = 0u;
    for (int lit : clause_lits) {
      uint16_t pk = 0u;
      if (!lit_to_packed(lit, pk)) return false;
      uint16_t bid = pk & 0x3FFu;
      uint8_t sat4 = (uint8_t) ((pk >> 10) & 0xFu);
      bool found = false;
      for (uint8_t k = 0; k < n_uniq; ++k) {
        if (ubid[k] == bid) {
          usat[k] |= sat4;
          if (usat[k] == 0xFu) return false; // tautological clause
          found = true;
          break;
        }
      }
      if (!found) {
        if (n_uniq >= 7u) return false;
        ubid[n_uniq] = bid;
        usat[n_uniq] = sat4;
        n_uniq++;
      }
    }
    if (n_uniq == 0u) return false;
    out_cl = g4_shm::CompactClause{};
    out_cl.len = n_uniq;
    out_cl.flags = flags;
    for (uint8_t k = 0; k < n_uniq; ++k) {
      out_cl.lit_packed[k] = (uint16_t) ((ubid[k] & 0x3FFu) | (((uint16_t) usat[k] & 0xFu) << 10));
    }
    return true;
  }

  // Pack an arbitrary-length disjunctive clause over [track_lo..track_hi] into a 512-byte MaskClause.
  bool pack_mask_clause(const std::vector<int> &clause_lits, g4_shm::MaskClause &out_mcl) const {
    if (clause_lits.empty()) return false;
    memset(&out_mcl, 0, sizeof(out_mcl));
    bool any = false;
    for (int lit : clause_lits) {
      uint16_t pk = 0u;
      if (!lit_to_packed(lit, pk)) return false;
      uint32_t bid = pk & 0x3FFu;
      uint32_t sat4 = (pk >> 10) & 0xFu;
      uint32_t w = bid >> 5;
      uint32_t b = bid & 31u;
      if (w >= 32u) return false;
      uint32_t bit = 1u << b;
      if (sat4 & 1u) out_mcl.words[w][0] |= bit;
      if (sat4 & 2u) out_mcl.words[w][1] |= bit;
      if (sat4 & 4u) out_mcl.words[w][2] |= bit;
      if (sat4 & 8u) out_mcl.words[w][3] |= bit;
      if ((out_mcl.words[w][0] & out_mcl.words[w][1] & out_mcl.words[w][2] & out_mcl.words[w][3] & bit) != 0u) {
        return false; // tautology on this bit
      }
      any = true;
    }
    return any;
  }
};

static inline void sort_u16_small(uint16_t *a, uint8_t n) {
  for (uint8_t i = 1; i < n; ++i) {
    uint16_t key = a[i];
    uint8_t j = i;
    while (j > 0 && a[j - 1] > key) { a[j] = a[j - 1]; --j; }
    a[j] = key;
  }
}

static inline uint64_t hash_compact_clause(const g4_shm::CompactClause &cl) {
  uint64_t h = 0x243F6A8885A308D3ULL ^ ((uint64_t) cl.len << 56);
  for (uint8_t i = 0; i < cl.len; ++i) {
    h ^= (uint64_t) cl.lit_packed[i] + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
  }
  return h ? h : 1ULL;
}

static inline uint64_t hash_mask_clause(const g4_shm::MaskClause &mcl) {
  uint64_t h = 0x6A09E667F3BCC908ULL;
  const uint64_t *p = reinterpret_cast<const uint64_t *>(&mcl.words[0][0]);
  for (size_t i = 0; i < 64u; ++i) {
    uint64_t v = p[i];
    if (v != 0ULL) {
      h ^= v + 0x9E3779B97F4A7C15ULL + ((uint64_t) i << 32) + (h << 6) + (h >> 2);
    }
  }
  return h ? h : 1ULL;
}

static inline void push_rev_clause(g4_shm::Blackboard *bb, const g4_shm::CompactClause &cl) {
  uint32_t idx = g4_shm::atomic_fetch_add_acq_rel(&bb->hdr.rev_cl_write_idx, 1u);
  uint32_t slot = idx & g4_shm::REV_CL_MASK;
  bb->rev_clauses[slot] = cl;
  g4_shm::atomic_store_rel(&bb->rev_cl_ready[slot], idx + 1u);
}

static inline void push_rev_mask_clause(g4_shm::Blackboard *bb, const g4_shm::MaskClause &mcl) {
  uint32_t idx = g4_shm::atomic_fetch_add_acq_rel(&bb->hdr.rev_mask_write_idx, 1u);
  uint32_t slot = idx & g4_shm::REV_MASK_MASK;
  bb->rev_masks[slot] = mcl;
  g4_shm::atomic_store_rel(&bb->rev_mask_ready[slot], idx + 1u);
}

struct BridgeClauseLearner : CaDiCaL::Learner {
  g4_shm::Blackboard *bb = nullptr;
  const BridgeMap *bmap = nullptr;
  ShaProp *seismic_prop = nullptr;
  bool seismic_need_learn = false;
  int max_len = 14;
  uint64_t exported = 0;
  std::vector<int> cur;
  uint64_t dedup[4096] = {0};

  bool learning(int size) override {
    if (size < 1) return false;
    return seismic_need_learn || size <= max_len;
  }

  void learn(int lit) override {
    if (lit != 0) {
      if (seismic_need_learn || (int) cur.size() < max_len) cur.push_back(lit);
      return;
    }
    if (seismic_need_learn && seismic_prop && !cur.empty()) {
      seismic_prop->seismic_on_learn(cur);
    }
    if (!cur.empty() && (int) cur.size() <= max_len && bmap && bb) {
      g4_shm::CompactClause cl{};
      if (bmap->pack_merged_compact(cur, 0x04u, cl)) {
        sort_u16_small(cl.lit_packed, cl.len);
        uint64_t h = hash_compact_clause(cl);
        size_t s = (size_t) (h & 4095ULL);
        if (dedup[s] != h) {
          dedup[s] = h;
          push_rev_clause(bb, cl);
          exported++;
        }
      }
    }
    cur.clear();
  }
};

static inline void cpu_relax_pause() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#endif
}

static int run_daemon_shm_worker(
    const std::string &shm_path, int worker_id, int max_learn,
    const Cnf &cnf, const Model &model, bool have_model,
    const PropOptions &po, const CaDiCaL::AutoModV25Config &v25_cfg,
    uint64_t seed, bool quiet,
    const std::vector<int> &lemmas,
    const std::vector<int> &forced_phases,
    const std::vector<int> &decide_phases,
    const std::vector<std::pair<std::string, int>> &sets,
    const std::vector<int> &cores)
{
  if (!have_model) {
    fprintf(stderr, "shaman: --daemon-shm requires the SHA-256 model (do not use --plain)\n");
    return 2;
  }
  if (worker_id < 0) {
    fprintf(stderr, "shaman: --worker-id must be non-negative (got %d)\n", worker_id);
    return 2;
  }
  if (!cores.empty()) {
    int cidx = cores[(size_t) worker_id % cores.size()];
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cidx, &set);
    pthread_setaffinity_np(pthread_self(), sizeof set, &set);
  }

  int fd = open(shm_path.c_str(), O_RDWR);
  if (fd < 0) {
    fprintf(stderr, "shaman: --daemon-shm cannot open %s: %s\n", shm_path.c_str(), strerror(errno));
    return 2;
  }
  struct stat st_buf{};
  if (fstat(fd, &st_buf) != 0 || st_buf.st_size < 0 ||
      (uint64_t) st_buf.st_size < sizeof(g4_shm::Blackboard)) {
    fprintf(stderr, "shaman: --daemon-shm file %s too small (%lld < %zu)\n",
            shm_path.c_str(), (long long) st_buf.st_size, sizeof(g4_shm::Blackboard));
    close(fd);
    return 2;
  }
  void *mem = mmap(nullptr, sizeof(g4_shm::Blackboard), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  close(fd);
  if (mem == MAP_FAILED) {
    fprintf(stderr, "shaman: --daemon-shm mmap failed: %s\n", strerror(errno));
    return 2;
  }
  auto *bb = reinterpret_cast<g4_shm::Blackboard *>(mem);
  if (bb->hdr.magic != g4_shm::SHM_MAGIC || bb->hdr.version != g4_shm::SHM_VERSION) {
    fprintf(stderr, "shaman: --daemon-shm bad magic/version in %s\n", shm_path.c_str());
    munmap(mem, sizeof(g4_shm::Blackboard));
    return 2;
  }

  BridgeMap bmap;
  bmap.init(model, cnf.nvars, bb->hdr.track_step_lo, bb->hdr.track_step_hi);

  CaDiCaL::Solver *S = new CaDiCaL::Solver;
  if (quiet) S->set("quiet", 1);
  S->set("seed", cadical_seed_from_u64(seed + (uint64_t) worker_id * 1009ULL));
  S->set("congruence", 0);
  // Critical incremental assumption setting: prevent assumption levels from inflating clause LBD!
  if (!S->set("glueassumptions", 1)) {
    fprintf(stderr, "shaman: --daemon-shm failed to set CaDiCaL option glueassumptions=1\n");
    delete S;
    munmap(mem, sizeof(g4_shm::Blackboard));
    return 2;
  }

  // Data-driven 8-arm portfolio diversification across Zen 5 persistent workers
  const int arm = worker_id & 7;
  bool use_diff_phase = false;
  if (!po.spectral_sat) {
    switch (arm) {
    case 0: // ww4/ww-v2 + phase=0 + shuffle + diff-phase
      S->set("phase", 0);
      S->set("shuffle", 1);
      S->set("shufflerandom", 1);
      use_diff_phase = true;
      break;
    case 1: // ww4/ww-v2 + phase=0 (high conf/s + top UNSAT rate!)
      S->set("phase", 0);
      break;
    case 2: // ww-v2 --ww-rearm --ww-prune-hyp + phase=0 + shuffle + diff-phase
      S->set("phase", 0);
      S->set("shuffle", 1);
      S->set("shufflerandom", 1);
      use_diff_phase = true;
      break;
    case 3: // wc-prior / ww-v2 + phase=0 + diff-phase (fast UNSAT suffix)
      S->set("phase", 0);
      use_diff_phase = true;
      break;
    case 4: // wc-prior / ww2 default (balanced phase saving for SAT + UNSAT)
      break;
    case 5: // dir=middle_out / ww-v2 default phase saving
      break;
    case 6: // dir=top / ww3 + phase=0 + diff-phase
      S->set("phase", 0);
      use_diff_phase = true;
      break;
    case 7: // Pure CaDiCaL VSIDS + stabilize=0 (when --spectral-sat is OFF)
      S->set("stabilize", 0);
      break;
    }
  }
  for (auto &kv : sets) {
    if (!S->set(kv.first.c_str(), kv.second)) {
      fprintf(stderr, "shaman: bad CaDiCaL option %s=%d\n", kv.first.c_str(), kv.second);
      delete S;
      munmap(mem, sizeof(g4_shm::Blackboard));
      return 2;
    }
  }
  SwitchTracerHandle *sw_tracer = (po.sw.mode != SW_NONE) ? create_switch_tracer(S) : nullptr;
  S->resize(cnf.nvars);
  for (int l : cnf.lits) S->add(l);
  for (int l : lemmas) S->add(l);
  if (use_diff_phase) {
    for (size_t i = 1; i < model.pb.size(); ++i) {
      if (model.pb[i].d > 0) S->phase(-model.pb[i].d);
    }
  }
  for (int l : forced_phases) S->phase(l);
  if (v25_cfg.any_active()) {
    std::vector<CaDiCaL::ShaVarMeta> vmeta;
    if (v25_cfg.sha_carry_phase) vmeta = build_sha_var_meta(model, cnf.nvars);
    v25_apply_config(S, v25_cfg, vmeta, cnf.nvars);
  }

  BridgeClauseLearner learner;
  learner.bb = bb;
  learner.bmap = &bmap;
  learner.max_len = std::max(1, std::min(7, max_learn)) * 2;
  S->connect_learner(&learner);

  struct DaemonStop : CaDiCaL::Terminator {
    g4_shm::Blackboard *bb = nullptr;
    double cube_end = 0.0;
    unsigned calls = 0;
    bool terminate() override {
      if (g4_shm::atomic_load_acq(&bb->hdr.shutdown_flag) != 0u) return true;
      if (bb->hdr.stop_on_sat && g4_shm::atomic_load_acq(&bb->hdr.sat_found_flag) != 0u) return true;
      if (cube_end > 0.0 && ((++calls & 63u) == 0u) && wall_seconds() > cube_end) return true;
      return false;
    }
  } dstop;
  dstop.bb = bb;
  S->connect_terminator(&dstop);

  ShaProp *prop = new ShaProp(S, model, po);
  if (sw_tracer) prop->attach_switch_tracer(sw_tracer);
  if (po.seismic.needs_learner()) {
    learner.seismic_prop = prop;
    learner.seismic_need_learn = true;
  }
  // Permanent M1/M2 fix: register ALL static daemon forced phases so on_new_cube() restores them!
  if (use_diff_phase) {
    for (size_t i = 1; i < model.pb.size(); ++i) {
      if (model.pb[i].d > 0) prop->record_static_phase(-model.pb[i].d);
    }
  }
  for (int l : forced_phases) prop->record_static_phase(l);
  for (int l : decide_phases) prop->set_decide_phase(l);

  // Signal orchestrator that this worker has finished loading CNF + Model + ShaProp!
  g4_shm::atomic_fetch_add_acq_rel(&bb->hdr.workers_ready, 1u);

  uint32_t scan_seq = g4_shm::atomic_load_acq(&bb->hdr.jobs_base_seq);
  uint32_t fwd_cursor = 0u;
  uint64_t total_imported = 0;
  std::vector<int> cube_assump;
  std::vector<uint8_t> assump_mark((size_t) cnf.nvars + 1u, 0u);
  uint64_t core_dedup[2048] = {0};
  uint64_t mask_dedup[2048] = {0};
  const uint32_t my_arm_bit = 1u << (uint32_t) arm;
  uint32_t idle_us = 100u;
  uint32_t avoid_skips = 0u;

  while (g4_shm::atomic_load_acq(&bb->hdr.shutdown_flag) == 0u) {
    if (bb->hdr.stop_on_sat && g4_shm::atomic_load_acq(&bb->hdr.sat_found_flag) != 0u) {
      usleep(2000);
      continue;
    }

    const bool multi_worker = g4_shm::atomic_load_acq(&bb->hdr.workers_ready) > 1u;
    const bool honor_avoid_now = multi_worker && (avoid_skips < 4u);
    bool claimed = false;
    bool claimed_prio = false;
    bool saw_avoided = false;
    uint32_t job_seq_slot = 0u;

    // 0. Always check Priority Hot-Slot Ring FIRST (GPU-refined elites + Tier-2 escalations!)
    {
      uint32_t p_base = g4_shm::atomic_load_acq(&bb->hdr.prio_base_seq);
      uint32_t p_sub = g4_shm::atomic_load_acq(&bb->hdr.prio_submitted);
      for (uint32_t ps = p_base; ps < p_sub; ++ps) {
        uint32_t slot = ps & g4_shm::PRIO_RING_MASK;
        if (g4_shm::atomic_load_acq(&bb->prio_state[slot]) == g4_shm::JOB_READY) {
          uint32_t am = bb->prio_jobs[slot].avoid_arm_mask;
          if (honor_avoid_now && am != 0u && (am & my_arm_bit) != 0u) { saw_avoided = true; continue; }
          if (g4_shm::atomic_cas_acq_rel(&bb->prio_state[slot], g4_shm::JOB_READY, g4_shm::JOB_CLAIMED)) {
            claimed = true;
            claimed_prio = true;
            job_seq_slot = ps;
            break;
          }
        }
      }
    }

    // 1. Otherwise claim from main job ring using monotonic claim hint to avoid 44-core CAS storms!
    if (!claimed) {
      uint32_t base_seq = g4_shm::atomic_load_acq(&bb->hdr.jobs_base_seq);
      uint32_t hint_seq = g4_shm::atomic_load_acq(&bb->hdr.jobs_claim_hint);
      uint32_t sub_seq = g4_shm::atomic_load_acq(&bb->hdr.jobs_submitted);
      if (scan_seq < base_seq) scan_seq = base_seq;
      if (scan_seq < hint_seq) scan_seq = hint_seq;

      auto try_scan = [&](uint32_t from_seq, uint32_t to_seq, bool honor_avoid) -> bool {
        for (uint32_t s = from_seq; s < to_seq; ++s) {
          uint32_t slot = s & g4_shm::JOB_RING_MASK;
          if (g4_shm::atomic_load_acq(&bb->job_state[slot]) == g4_shm::JOB_READY) {
            uint32_t am = bb->jobs[slot].avoid_arm_mask;
            if (honor_avoid && am != 0u && (am & my_arm_bit) != 0u) { saw_avoided = true; continue; }
            if (g4_shm::atomic_cas_acq_rel(&bb->job_state[slot], g4_shm::JOB_READY, g4_shm::JOB_CLAIMED)) {
              claimed = true;
              job_seq_slot = s;
              scan_seq = s + 1u;
              if (am == 0u) {
                uint32_t cur_h = g4_shm::atomic_load_acq(&bb->hdr.jobs_claim_hint);
                if (cur_h < s + 1u) {
                  g4_shm::atomic_cas_acq_rel(&bb->hdr.jobs_claim_hint, cur_h, s + 1u);
                }
              }
              return true;
            }
          }
        }
        return false;
      };

      if (!try_scan(scan_seq, sub_seq, honor_avoid_now)) {
        // Fallback scan from base_seq (catches formerly JOB_GPU_LOCKED or arm-filtered slots)
        if (base_seq < scan_seq) {
          try_scan(base_seq, std::min(scan_seq, sub_seq), honor_avoid_now);
        }
        if (!claimed) {
          scan_seq = base_seq;
        }
      }
    }

    if (!claimed) {
      if (saw_avoided) avoid_skips++;
      else avoid_skips = 0u;
      for (int sp = 0; sp < 32; ++sp) cpu_relax_pause();
      usleep(saw_avoided ? 200u : idle_us);
      if (idle_us < 1000u) idle_us = std::min(1000u, idle_us * 2u);
      continue;
    }
    idle_us = 100u;
    avoid_skips = 0u;

    g4_shm::atomic_fetch_add_acq_rel(&bb->hdr.active_workers, 1u);
    const uint32_t slot = claimed_prio ? (job_seq_slot & g4_shm::PRIO_RING_MASK)
                                       : (job_seq_slot & g4_shm::JOB_RING_MASK);
    const g4_shm::CubeJob job = claimed_prio ? bb->prio_jobs[slot] : bb->jobs[slot];

    // 1. Drain newly published globally-valid forward clauses (GPU 2-SAC binaries + short cores) at level 0!
    // Re-check ready seq + write cursor after copying to prevent torn reads if the ring wraps.
    uint32_t fwd_avail = g4_shm::atomic_load_acq(&bb->hdr.fwd_cl_write_idx);
    if (fwd_avail >= fwd_cursor && (fwd_avail - fwd_cursor) > g4_shm::FWD_CL_CAP) {
      fwd_cursor = fwd_avail - g4_shm::FWD_CL_CAP;
    }
    while (fwd_cursor < fwd_avail) {
      uint32_t fslot = fwd_cursor & g4_shm::FWD_CL_MASK;
      uint32_t expect_seq = fwd_cursor + 1u;
      if (g4_shm::atomic_load_acq(&bb->fwd_cl_ready[fslot]) != expect_seq) break;
      const g4_shm::CompactClause fcl = bb->fwd_clauses[fslot];
      std::atomic_thread_fence(std::memory_order_acquire);
      uint32_t fwd_after = g4_shm::atomic_load_acq(&bb->hdr.fwd_cl_write_idx);
      if (g4_shm::atomic_load_acq(&bb->fwd_cl_ready[fslot]) != expect_seq ||
          fwd_after < fwd_cursor || (fwd_after - fwd_cursor) >= g4_shm::FWD_CL_CAP) {
        fwd_avail = fwd_after;
        if (fwd_avail >= fwd_cursor && (fwd_avail - fwd_cursor) > g4_shm::FWD_CL_CAP)
          fwd_cursor = fwd_avail - g4_shm::FWD_CL_CAP;
        else
          fwd_cursor++;
        continue;
      }
      fwd_cursor++;
      if (fcl.len >= 1u && fcl.len <= 7u) {
        int lits[14];
        int nl = 0;
        bool ok = true;
        for (uint8_t k = 0; k < fcl.len; ++k) {
          int tmp[2], tc = 0;
          if (!bmap.packed_to_lits(fcl.lit_packed[k], tmp, tc)) { ok = false; break; }
          for (int t = 0; t < tc && nl < 14; ++t) lits[nl++] = tmp[t];
        }
        if (ok && nl > 0) {
          for (int k = 0; k < nl; ++k) S->add(lits[k]);
          S->add(0);
          total_imported++;
        }
      }
    }

    // 2. Translate 4BP cube masks into exact CaDiCaL S->assume() literals!
    double t_cube0 = wall_seconds();
    uint64_t conf0 = (uint64_t) S->get_statistic_value("conflicts");
    uint64_t exp0 = learner.exported;
    cube_assump.clear();
    bool trivial_unsat = (job.flags & 1u) != 0u;

    auto add_lit = [&](int lit) {
      if (lit == 0) return;
      int v = std::abs(lit);
      if (v > cnf.nvars) return;
      uint8_t want = (lit > 0) ? 1u : 2u;
      if (assump_mark[(size_t) v] == 0u) {
        assump_mark[(size_t) v] = want;
        cube_assump.push_back(lit);
      } else if (assump_mark[(size_t) v] != want) {
        trivial_unsat = true;
      }
    };

    const int s_lo = (int) std::max<int64_t>(-4, (int64_t) job.first_step - 4);
    const int s_hi = (int) std::min<int64_t>((int64_t) model.steps - 1, (int64_t) job.last_step);
    for (int s = s_lo; s <= s_hi && !trivial_unsat; ++s) {
      if (job.constraint_mode == 2u && s > (int) job.cut_lo && s < (int) job.cut_hi) continue;
      size_t idx = (size_t) (s + 4);
      if (idx >= g4_shm::MAX_AE_WORDS || idx >= model.A.size() || idx >= model.E.size()) continue;
      for (int is_e = 0; is_e < 2 && !trivial_unsat; ++is_e) {
        const uint32_t *pl = is_e ? job.e_planes[idx] : job.a_planes[idx];
        const WordPB &wp = is_e ? model.E[idx] : model.A[idx];
        for (int b = 0; b < 32; ++b) {
          uint32_t m4 = ((pl[0] >> b) & 1u)
                      | (((pl[1] >> b) & 1u) << 1)
                      | (((pl[2] >> b) & 1u) << 2)
                      | (((pl[3] >> b) & 1u) << 3);
          if (m4 == 0xFu) continue;
          if (m4 == 0u) { trivial_unsat = true; break; }
          int pid = wp[b];
          if (pid <= 0 || pid >= (int) model.pb.size()) continue;
          if ((m4 & model.base[pid]) == 0u) { trivial_unsat = true; break; }
          const PairBit &pb = model.pb[pid];
          bool merged_eq = (pb.d == 0 && pb.f > 0 && (pb.f == pb.g || model.base[pid] == 0x9));
          bool merged_neq = (pb.d == 0 && pb.f > 0 && pb.g == 0 && model.base[pid] == 0x6);

          if (job.constraint_mode == 1u || job.constraint_mode == 2u) {
            // DiffOnly (and OuterOnly on outer steps): constrain ONLY XOR difference pb.d,
            // never concrete f/g polarity (R40-01 fix).
            if ((m4 & 0x6u) == 0u) { // subset of {'0','1'} -> diff == 0
              if (merged_neq) { trivial_unsat = true; break; }
              if (pb.d > 0) add_lit(-pb.d);
            } else if ((m4 & 0x9u) == 0u) { // subset of {'n','u'} -> diff == 1
              if (merged_eq) { trivial_unsat = true; break; }
              if (pb.d > 0) add_lit(pb.d);
            }
            // Otherwise both diff==0 and diff==1 are allowed -> emit nothing
          } else {
            // Full / OuterOnly exact single-literal masks
            switch (m4) {
            case 0x1u: // '0'
              if (merged_neq) { trivial_unsat = true; break; }
              if (pb.f > 0) add_lit(-pb.f);
              if (!merged_eq && pb.g > 0) add_lit(-pb.g);
              if (pb.d > 0) add_lit(-pb.d);
              break;
            case 0x2u: // 'n'
              if (merged_eq) { trivial_unsat = true; break; }
              if (pb.f > 0) add_lit(-pb.f);
              if (pb.g > 0) add_lit(pb.g);
              if (pb.d > 0) add_lit(pb.d);
              break;
            case 0x4u: // 'u'
              if (merged_eq) { trivial_unsat = true; break; }
              if (pb.f > 0) add_lit(pb.f);
              if (pb.g > 0) add_lit(-pb.g);
              if (pb.d > 0) add_lit(pb.d);
              break;
            case 0x8u: // '1'
              if (merged_neq) { trivial_unsat = true; break; }
              if (pb.f > 0) add_lit(pb.f);
              if (!merged_eq && pb.g > 0) add_lit(pb.g);
              if (pb.d > 0) add_lit(-pb.d);
              break;
            case 0x9u: // '='
              if (merged_neq) { trivial_unsat = true; break; }
              if (pb.d > 0) add_lit(-pb.d);
              break;
            case 0x6u: // 'x'
              if (merged_eq) { trivial_unsat = true; break; }
              if (pb.d > 0) add_lit(pb.d);
              break;
            case 0x3u: // L=0
              if (pb.f > 0) add_lit(-pb.f);
              break;
            case 0xCu: // L=1
              if (pb.f > 0) add_lit(pb.f);
              break;
            case 0x5u: // R=0
              if (pb.g > 0) add_lit(-pb.g);
              break;
            case 0xAu: // R=1
              if (pb.g > 0) add_lit(pb.g);
              break;
            default:
              // 3-of-4 mask (0x7, 0xB, 0xD, 0xE): omit (sound superset)
              break;
            }
          }
        }
      }
    }
    for (int l : cube_assump) assump_mark[(size_t) std::abs(l)] = 0u;

    int res = 20;
    if (!trivial_unsat) {
      // Refresh per-cube v2.1 heuristics (WeightCraft / Spectral_Prior / Pincer-MITM bounds)
      prop->on_new_cube(
          (job.first_step < job.last_step) ? (int) job.first_step : -1,
          (job.first_step < job.last_step) ? (int) job.last_step : -1,
          (job.cut_lo < job.cut_hi) ? (int) job.cut_lo : -1,
          (job.cut_lo < job.cut_hi) ? (int) job.cut_hi : -1);
      // Order tracked bridge-window assumptions FIRST so conflicts stay compact inside the tracked window!
      std::stable_partition(cube_assump.begin(), cube_assump.end(), [&](int lit) {
        uint16_t dummy;
        return bmap.lit_to_packed(lit, dummy);
      });
      for (int l : cube_assump) S->assume(l);
      dstop.cube_end = (job.time_limit_ms > 0u) ? (wall_seconds() + (double) job.time_limit_ms * 1e-3) : 0.0;
      dstop.calls = 0;
      if (job.conflict_limit > 0u) S->limit("conflicts", (int64_t) job.conflict_limit);
      res = S->solve();
    }

    uint64_t conf1 = (uint64_t) S->get_statistic_value("conflicts");
    uint32_t wall_ms = (uint32_t) ((wall_seconds() - t_cube0) * 1000.0);

    g4_shm::CubeResult cr{};
    cr.worker_id = (uint32_t) worker_id;
    cr.job_seq = job.job_seq;
    cr.cube_id = job.cube_id;
    cr.wall_ms = wall_ms;
    cr.tier = job.tier;
    cr.conflicts = conf1 - conf0;
    cr.clauses_exported = learner.exported - exp0;
    cr.clauses_imported = total_imported;

    if (res == 10) {
      long bad = falsified_clauses(*S, cnf);
      bool good = (bad == 0) && replay(*S, model, bb->hdr.need_collision != 0u);
      if (good) {
        cr.status = g4_shm::STATUS_SAT_VERIFIED;
        char out_dir[sizeof(bb->hdr.sat_out_dir) + 1];
        std::memcpy(out_dir, bb->hdr.sat_out_dir, sizeof(bb->hdr.sat_out_dir));
        out_dir[sizeof(bb->hdr.sat_out_dir)] = '\0';
        int pn = snprintf(cr.model_path, sizeof(cr.model_path), "%s/SAT_cube%04u_w%02d.log",
                          out_dir, job.cube_id, worker_id);
        if (pn > 0 && (size_t) pn < sizeof(cr.model_path)) {
          FILE *mf = fopen(cr.model_path, "w");
          if (mf) {
            fprintf(mf, "s SATISFIABLE\nv");
            for (int v = 1; v <= cnf.nvars; ++v) fprintf(mf, " %d", S->val(v) > 0 ? v : -v);
            fprintf(mf, " 0\n");
            fclose(mf);
          }
        } else {
          cr.model_path[0] = '\0';
        }
        if (bb->hdr.stop_on_sat) {
          g4_shm::atomic_store_rel(&bb->hdr.sat_found_flag, 1u);
        }
      } else {
        cr.status = g4_shm::STATUS_SAT_REPLAY_FAIL;
      }
    } else if (res == 20) {
      cr.status = g4_shm::STATUS_UNSAT;
      if (!trivial_unsat) {
        std::vector<int> core;
        core.reserve(cube_assump.size());
        for (int l : cube_assump) {
          if (S->failed(l)) core.push_back(l);
        }

        // Fast budgeted core projection & shrinking (<= 30ms) -> collapses 680-lit cores to 17..60 bits
        // so OMMA.SF.16864 wide MaskClauses kill whole sub-islands & <=7-bit cores broadcast across all workers!
        if (!core.empty()) {
          const double shrink_end = wall_seconds() + 0.030;
          dstop.cube_end = shrink_end;
          dstop.calls = 0;

          auto try_prop = [&](const std::vector<int> &sub) -> bool {
            if (sub.empty() || wall_seconds() >= shrink_end) return false;
            for (int l : sub) S->assume(l);
            if (S->propagate() == 20) {
              std::vector<int> nc;
              nc.reserve(sub.size());
              for (int l : sub) if (S->failed(l)) nc.push_back(l);
              core.swap(nc);
              return true;
            }
            return false;
          };

          auto try_solve_budget = [&](const std::vector<int> &sub, int conf_lim) -> bool {
            if (sub.empty() || wall_seconds() >= shrink_end) return false;
            for (int l : sub) S->assume(l);
            S->limit("conflicts", conf_lim);
            if (S->solve() == 20) {
              std::vector<int> nc;
              nc.reserve(sub.size());
              for (int l : sub) if (S->failed(l)) nc.push_back(l);
              core.swap(nc);
              return true;
            }
            return false;
          };

          // 1. Project into tracked window [track_lo..track_hi] so OMMA.SF.16864 can prune all pending cubes!
          std::vector<int> br_sub;
          br_sub.reserve(core.size());
          for (int l : core) {
            uint16_t dummy;
            if (bmap.lit_to_packed(l, dummy)) br_sub.push_back(l);
          }
          if (!br_sub.empty() && br_sub.size() < core.size()) {
            if (!try_prop(br_sub) && wall_ms < 500u) {
              try_solve_budget(br_sub, 32);
            }
          }

          // 2. Fast 0-conflict reverse passes (up to 2) + head-only / tail-only checks!
          for (int pass = 0; pass < 2 && core.size() > 1u && wall_seconds() < shrink_end; ++pass) {
            std::vector<int> rev(core.rbegin(), core.rend());
            size_t before = core.size();
            if (!try_prop(rev) || core.size() >= before) break;
          }
          if (core.size() > 1u && wall_seconds() < shrink_end) {
            std::vector<int> head_sub, tail_sub;
            for (int l : core) {
              int st = bmap.var_to_step[(size_t) std::abs(l)];
              if (st <= (int) job.cut_lo) head_sub.push_back(l);
              if (st >= (int) job.cut_hi) tail_sub.push_back(l);
            }
            if (!head_sub.empty() && head_sub.size() < core.size()) try_prop(head_sub);
            if (core.size() > 1u && !tail_sub.empty() && tail_sub.size() < core.size()) try_prop(tail_sub);
          }

          // 3. Fast 0-conflict step-level deletion (high step down, then low step up — drops whole irrelevant rounds!)
          for (int pass = 0; pass < 2 && core.size() > 1u && wall_seconds() < shrink_end; ++pass) {
            int steps_arr[80];
            int n_steps = 0;
            for (int l : core) {
              int st = bmap.var_to_step[(size_t) std::abs(l)];
              bool seen = false;
              for (int k = 0; k < n_steps; ++k) if (steps_arr[k] == st) { seen = true; break; }
              if (!seen && n_steps < 80) steps_arr[n_steps++] = st;
            }
            if (n_steps <= 1) break;
            std::sort(steps_arr, steps_arr + n_steps);
            bool any_drop = false;
            for (int dir = 0; dir < 2 && core.size() > 1u && wall_seconds() < shrink_end; ++dir) {
              for (int idx = 0; idx < n_steps && core.size() > 1u && wall_seconds() < shrink_end; ++idx) {
                int s_drop = (dir == 0) ? steps_arr[n_steps - 1 - idx] : steps_arr[idx];
                std::vector<int> sub;
                sub.reserve(core.size());
                for (int l : core) if (bmap.var_to_step[(size_t) std::abs(l)] != s_drop) sub.push_back(l);
                if (sub.empty() || sub.size() == core.size()) continue;
                if (try_prop(sub)) any_drop = true;
              }
            }
            if (!any_drop) break;
          }

          // 4. Fast 0-conflict DDMin chunked deletion across ALL core sizes (within remaining 30ms budget!)
          if (core.size() > 1u && wall_seconds() < shrink_end) {
            size_t n_chunks = 2u;
            while (core.size() > 1u && n_chunks <= core.size() && wall_seconds() < shrink_end) {
              bool shrunk = false;
              size_t chunk_sz = (core.size() + n_chunks - 1u) / n_chunks;
              size_t i = 0u;
              while (i < core.size() && wall_seconds() < shrink_end) {
                size_t end_i = std::min(core.size(), i + chunk_sz);
                std::vector<int> sub;
                sub.reserve(core.size() - (end_i - i));
                for (size_t j = 0u; j < core.size(); ++j) if (j < i || j >= end_i) sub.push_back(core[j]);
                if (try_prop(sub)) {
                  shrunk = true;
                  if (core.size() <= 1u) break;
                  chunk_sz = std::max<size_t>(1u, (core.size() + n_chunks - 1u) / n_chunks);
                } else {
                  i = end_i;
                }
              }
              if (!shrunk) {
                if (n_chunks >= core.size()) break;
                n_chunks = std::min(core.size(), n_chunks * 2u);
              } else {
                n_chunks = std::min(core.size(), std::max<size_t>(2u, n_chunks));
              }
            }
          }

          // 5. Tiny conflict-budget head/tail check if core still > 7 lits and time remains
          if (core.size() > 7u && wall_seconds() < shrink_end) {
            std::vector<int> head_sub, tail_sub;
            for (int l : core) {
              int st = bmap.var_to_step[(size_t) std::abs(l)];
              if (st <= (int) job.cut_lo) head_sub.push_back(l);
              if (st >= (int) job.cut_hi) tail_sub.push_back(l);
            }
            if (!head_sub.empty() && head_sub.size() < core.size()) try_solve_budget(head_sub, 25);
            if (core.size() > 7u && !tail_sub.empty() && tail_sub.size() < core.size()) try_solve_budget(tail_sub, 25);
          }

          dstop.cube_end = 0.0;
        }

        cr.core_len = (uint32_t) core.size();
        if (core.empty()) {
          cr.status = g4_shm::STATUS_BASE_UNSAT;
          g4_shm::atomic_store_rel(&bb->hdr.base_unsat_flag, 1u);
        } else {
          // Immediately learn short shrunk UNSAT cores into this worker's own CaDiCaL at level 0!
          if (core.size() <= 24u) {
            for (int l : core) S->add(-l);
            S->add(0);
          }
          std::vector<int> neg_core;
          neg_core.reserve(core.size());
          for (int l : core) neg_core.push_back(-l);

          // Try exporting as CompactClause (<=7 unique bits -> fast GPU + possible fwd broadcast!)
          g4_shm::CompactClause cl{};
          if (bmap.pack_merged_compact(neg_core, 0x01u, cl)) {
            sort_u16_small(cl.lit_packed, cl.len);
            uint64_t h = hash_compact_clause(cl);
            size_t cs = (size_t) (h & 2047ULL);
            if (core_dedup[cs] != h) {
              core_dedup[cs] = h;
              push_rev_clause(bb, cl);
              cr.core_emitted |= 1u;
            }
          } else {
            // Export arbitrary-length tracked-window core (8..1024 bits!) as a 512-byte MaskClause for OMMA.SF.16864!
            g4_shm::MaskClause mcl{};
            if (bmap.pack_mask_clause(neg_core, mcl)) {
              uint64_t mh = hash_mask_clause(mcl);
              size_t ms = (size_t) (mh & 2047ULL);
              if (mask_dedup[ms] != mh) {
                mask_dedup[ms] = mh;
                push_rev_mask_clause(bb, mcl);
                cr.core_emitted |= 2u;
              }
            }
          }
        }
      }
    } else {
      cr.status = g4_shm::STATUS_UNKNOWN;
    }

    if (claimed_prio) {
      g4_shm::atomic_store_rel(&bb->prio_state[slot], g4_shm::JOB_DONE);
    } else {
      g4_shm::atomic_store_rel(&bb->job_state[slot], g4_shm::JOB_DONE);
    }
    uint32_t ridx = g4_shm::atomic_fetch_add_acq_rel(&bb->hdr.res_write_idx, 1u);
    uint32_t rslot = ridx & g4_shm::RES_RING_MASK;
    cr.ready_seq = 0u;
    bb->results[rslot] = cr;
    g4_shm::atomic_store_rel(&bb->results[rslot].ready_seq, ridx + 1u);
    g4_shm::atomic_fetch_add_acq_rel(&bb->hdr.active_workers, (uint32_t) -1);
  }

  S->disconnect_terminator();
  S->disconnect_external_propagator();
  if (sw_tracer) destroy_switch_tracer(S, sw_tracer);
  delete prop;
  delete S;
  munmap(mem, sizeof(g4_shm::Blackboard));
  return 0;
}

// ===========================================================================
// In-process zero-subprocess-overhead benchmark runners (--bench-cubes / --bench-cnfs)
// Strictly measures CLOCK_THREAD_CPUTIME_ID around S->solve().
// ===========================================================================
static int run_inprocess_cube_bench(
    const std::string &cubes_path, const std::string &bench_mode,
    const Cnf &base_cnf, const Model &model, bool have_model,
    const PropOptions &po, const CaDiCaL::AutoModV25Config &v25_cfg,
    bool diff_phase, bool need_collision,
    const std::vector<int> &lemmas, const std::vector<int> &forced_phases,
    const std::vector<int> &decide_phases,
    const std::vector<std::pair<std::string, int>> &sets) {
  std::ifstream in(cubes_path);
  if (!in) {
    fprintf(stderr, "shaman: cannot open --bench-cubes=%s\n", cubes_path.c_str());
    return 2;
  }
  struct CubeItem {
    std::string id;
    double tlim = 6.0;
    uint64_t seed = 1;
    int first = -1, last = -1, cut_lo = -1, cut_hi = -1;
    std::vector<int> lits;
    std::vector<std::vector<int>> extra_clauses;
  };
  std::vector<CubeItem> items;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::vector<std::string> fields;
    size_t st = 0;
    while (true) {
      size_t bar = line.find('|', st);
      if (bar == std::string::npos) { fields.push_back(line.substr(st)); break; }
      fields.push_back(line.substr(st, bar - st));
      st = bar + 1;
    }
    if (fields.size() < 8) continue;
    CubeItem it;
    it.id = fields[0];
    it.tlim = atof(fields[1].c_str());
    {
      uint64_t sv = 1;
      if (parse_seed_u64(fields[2].c_str(), sv)) it.seed = sv;
    }
    it.first = atoi(fields[3].c_str());
    it.last = atoi(fields[4].c_str());
    it.cut_lo = atoi(fields[5].c_str());
    it.cut_hi = atoi(fields[6].c_str());
    std::istringstream ls(fields[7]);
    int l = 0;
    while (ls >> l) if (l != 0) it.lits.push_back(l);
    if (fields.size() >= 9 && !fields[8].empty()) {
      std::istringstream es(fields[8]);
      std::vector<int> cur;
      while (es >> l) {
        if (l == 0) {
          if (!cur.empty()) { it.extra_clauses.push_back(cur); cur.clear(); }
        } else {
          cur.push_back(l);
        }
      }
      if (!cur.empty()) it.extra_clauses.push_back(cur);
    }
    items.push_back(std::move(it));
  }

  std::vector<CaDiCaL::ShaVarMeta> vmeta;
  if (have_model && v25_cfg.sha_carry_phase)
    vmeta = build_sha_var_meta(model, base_cnf.nvars);

  struct BenchStop : CaDiCaL::Terminator {
    double cpu_end = 0.0;
    double wall_end = 0.0;
    unsigned calls = 0;
    bool terminate() override {
      if ((++calls & 63u) == 0u) {
        if (cpu_end > 0.0 && thread_cpu_seconds() >= cpu_end) return true;
        if (wall_end > 0.0 && wall_seconds() >= wall_end) return true;
      }
      return false;
    }
  };

  auto init_solver = [&](uint64_t seed_val, CaDiCaL::Solver *&S, ShaProp *&prop,
                         SwitchTracerHandle *&sw_tr, SeismicLearner &slearn, BenchStop &bst) {
    S = new CaDiCaL::Solver();
    S->set("quiet", 1);
    S->set("congruence", 0);
    if (seed_val) S->set("seed", cadical_seed_from_u64(seed_val));
    for (auto &kv : sets) S->set(kv.first.c_str(), kv.second);
    sw_tr = (have_model && po.sw.mode != SW_NONE) ? create_switch_tracer(S) : nullptr;
    S->resize(base_cnf.nvars);
    for (int l : base_cnf.lits) S->add(l);
    for (int l : lemmas) S->add(l);
    if (have_model && diff_phase) {
      for (size_t i = 1; i < model.pb.size(); ++i)
        if (model.pb[i].d > 0) S->phase(-model.pb[i].d);
    }
    for (int l : forced_phases) S->phase(l);
    if (v25_cfg.any_active()) v25_apply_config(S, v25_cfg, vmeta, base_cnf.nvars);
    S->connect_terminator(&bst);
    prop = nullptr;
    if (have_model) {
      prop = new ShaProp(S, model, po);
      if (sw_tr) prop->attach_switch_tracer(sw_tr);
      if (po.seismic.needs_learner()) {
        slearn.prop = prop;
        S->connect_learner(&slearn);
      }
      if (diff_phase) {
        for (size_t i = 1; i < model.pb.size(); ++i)
          if (model.pb[i].d > 0) prop->record_static_phase(-model.pb[i].d);
      }
      for (int l : forced_phases) prop->record_static_phase(l);
      for (int l : decide_phases) prop->set_decide_phase(l);
    }
  };

  const double bench_tps = po.wc_prior ? ticks_per_second() : 1.0;
  const bool persistent = (bench_mode == "daemon" || bench_mode == "persistent");
  CaDiCaL::Solver *pS = nullptr;
  ShaProp *pProp = nullptr;
  SwitchTracerHandle *pSwTr = nullptr;
  SeismicLearner pSLearn;
  BenchStop pStop;
  int next_act_var = base_cnf.nvars + 1;
  if (persistent && !items.empty()) {
    init_solver(items[0].seed, pS, pProp, pSwTr, pSLearn, pStop);
  }

  for (const auto &it : items) {
    CaDiCaL::Solver *S = pS;
    ShaProp *prop = pProp;
    SwitchTracerHandle *sw_tr = pSwTr;
    SeismicLearner local_slearn;
    BenchStop local_stop;
    BenchStop &bst = persistent ? pStop : local_stop;
    if (!persistent) init_solver(it.seed, S, prop, sw_tr, local_slearn, bst);

    int act_var = 0;
    if (!it.extra_clauses.empty()) {
      if (persistent) {
        act_var = next_act_var++;
        for (const auto &cl : it.extra_clauses) {
          S->add(-act_var);
          for (int lit : cl) S->add(lit);
          S->add(0);
        }
      } else {
        for (const auto &cl : it.extra_clauses) {
          for (int lit : cl) S->add(lit);
          S->add(0);
        }
      }
    }

    if (prop) prop->on_new_cube(it.first, it.last, it.cut_lo, it.cut_hi);
    else if (v25_cfg.any_active()) v25_notify_cube(S, it.first, it.last, it.cut_lo, it.cut_hi);

    if (act_var > 0) S->assume(act_var);
    for (int l : it.lits) S->assume(l);
    const int64_t c0 = S->get_statistic_value("conflicts");
    const int64_t d0 = S->get_statistic_value("decisions");
    const int64_t pr0 = S->get_statistic_value("propagations");
    const CaDiCaL::AutoModV25Stats am0 = v25_read_stats(*S);
    const uint64_t ew0 = prop ? prop->stats.props_ew : 0;
    const uint64_t ewc0 = prop ? prop->stats.confl_ew : 0;
    const uint64_t etas0 = prop ? prop->stats.seismic.etas_restarts : 0;
    const uint64_t sw0 = prop ? prop->stats.sw.switches : 0;
    const uint64_t wce0 = prop ? prop->stats.wc_evals : 0;
    const uint64_t wcd0 = prop ? prop->stats.wc_decisions : 0;
    const uint64_t wct0 = prop ? prop->stats.ticks_wc : 0;

    const double t_cpu0 = thread_cpu_seconds();
    const double t_wall0 = wall_seconds();
    bst.calls = 0;
    bst.cpu_end = (it.tlim > 0.0) ? (t_cpu0 + it.tlim) : 0.0;
    bst.wall_end = (it.tlim > 0.0) ? (t_wall0 + it.tlim * 2.0 + 1.0) : 0.0;
    const int res = S->solve();
    const double cpu_ms = (thread_cpu_seconds() - t_cpu0) * 1e3;
    const double wall_ms = (wall_seconds() - t_wall0) * 1e3;

    const int64_t dc = S->get_statistic_value("conflicts") - c0;
    const int64_t dd = S->get_statistic_value("decisions") - d0;
    const int64_t dpr = S->get_statistic_value("propagations") - pr0;
    const CaDiCaL::AutoModV25Stats am1 = v25_read_stats(*S);
    const double ns_per_confl = (dc > 0) ? (cpu_ms * 1e6 / (double) dc) : 0.0;

    bool sat_ok = false;
    if (res == 10) {
      long bad = falsified_clauses(*S, base_cnf);
      for (int l : it.lits) if (S->val(l) != l) bad++;
      sat_ok = (bad == 0) && (!have_model || replay(*S, model, need_collision));
    }
    const char *st_str = (res == 10) ? "SAT" : (res == 20 ? "UNSAT" : "UNKNOWN");
    const double wc_us = (prop && bench_tps > 0.0) ? (1e6 * (double) (prop->stats.ticks_wc - wct0) / bench_tps) : 0.0;
    printf("BENCH_JSON {\"id\":\"%s\",\"mode\":\"%s\",\"status\":\"%s\",\"verified\":%s,"
           "\"conflicts\":%lld,\"decisions\":%lld,\"propagations\":%lld,"
           "\"cpu_ms\":%.4f,\"wall_ms\":%.4f,\"ns_per_conflict\":%.1f,"
           "\"ew_implied\":%llu,\"ew_confl\":%llu,\"etas_restarts\":%llu,\"sw_switches\":%llu,"
           "\"v25_partial_rst\":%llu,\"v25_rst_f\":%llu,\"v25_rst_s\":%llu,\"v25_phase_ov\":%llu,"
           "\"wc_evals\":%llu,\"wc_dec\":%llu,\"wc_us\":%.2f}\n",
           it.id.c_str(), persistent ? "daemon" : "isolated", st_str,
           sat_ok ? "true" : "false",
           (long long) dc, (long long) dd, (long long) dpr,
           cpu_ms, wall_ms, ns_per_confl,
           (unsigned long long) ((prop ? prop->stats.props_ew : 0) - ew0),
           (unsigned long long) ((prop ? prop->stats.confl_ew : 0) - ewc0),
           (unsigned long long) ((prop ? prop->stats.seismic.etas_restarts : 0) - etas0),
           (unsigned long long) ((prop ? prop->stats.sw.switches : 0) - sw0),
           (unsigned long long) (am1.partial_restarts - am0.partial_restarts),
           (unsigned long long) (am1.restarts_forced - am0.restarts_forced),
           (unsigned long long) (am1.restarts_suppressed - am0.restarts_suppressed),
           (unsigned long long) (am1.phase_overrides - am0.phase_overrides),
           (unsigned long long) ((prop ? prop->stats.wc_evals : 0) - wce0),
           (unsigned long long) ((prop ? prop->stats.wc_decisions : 0) - wcd0),
           wc_us);
    fflush(stdout);

    if (!persistent) {
      if (prop) { S->disconnect_external_propagator(); delete prop; }
      if (sw_tr) destroy_switch_tracer(S, sw_tr);
      delete S;
    } else if (act_var > 0) {
      S->add(-act_var);
      S->add(0);
    }
  }
  if (persistent && pS) {
    if (pProp) { pS->disconnect_external_propagator(); delete pProp; }
    if (pSwTr) destroy_switch_tracer(pS, pSwTr);
    delete pS;
  }
  return 0;
}

static int run_inprocess_cnf_bench(
    const std::string &cnfs_path, bool plain, bool ae_relation, bool elim_e2, bool comp7,
    bool ew_adder, bool w_elim, bool dual_e2, bool unsigned_fg_sym, bool prop_d,
    const PropOptions &po, const CaDiCaL::AutoModV25Config &v25_cfg,
    bool diff_phase, bool need_collision,
    const std::vector<std::pair<std::string, int>> &sets) {
  std::ifstream in(cnfs_path);
  if (!in) {
    fprintf(stderr, "shaman: cannot open --bench-cnfs=%s\n", cnfs_path.c_str());
    return 2;
  }
  struct CnfJob {
    std::string id;
    std::string cnf_path;
    double tlim = 10.0;
    int seed = 1;
    bool collision = true;
  };
  std::vector<CnfJob> jobs;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::vector<std::string> f;
    size_t st = 0;
    while (true) {
      size_t bar = line.find('|', st);
      if (bar == std::string::npos) { f.push_back(line.substr(st)); break; }
      f.push_back(line.substr(st, bar - st));
      st = bar + 1;
    }
    if (f.size() < 4) continue;
    CnfJob j;
    j.id = f[0];
    j.cnf_path = f[1];
    j.tlim = atof(f[2].c_str());
    {
      uint64_t sv = 0;
      if (parse_seed_u64(f[3].c_str(), sv)) j.seed = sv;
    }
    j.collision = (f.size() >= 5) ? (f[4] == "collision") : need_collision;
    jobs.push_back(std::move(j));
  }

  std::string cached_path;
  Cnf cnf;
  Model model;
  bool have_model = false;
  std::vector<CaDiCaL::ShaVarMeta> vmeta;

  struct BenchStop : CaDiCaL::Terminator {
    double cpu_end = 0.0;
    double wall_end = 0.0;
    unsigned calls = 0;
    bool terminate() override {
      if ((++calls & 63u) == 0u) {
        if (cpu_end > 0.0 && thread_cpu_seconds() >= cpu_end) return true;
        if (wall_end > 0.0 && wall_seconds() >= wall_end) return true;
      }
      return false;
    }
  };

  const double bench_tps = po.wc_prior ? ticks_per_second() : 1.0;
  for (const auto &j : jobs) {
    if (j.cnf_path != cached_path) {
      cnf = Cnf();
      model = Model();
      have_model = false;
      std::string err;
      if (!cnf.load(j.cnf_path, err)) {
        fprintf(stderr, "shaman: bench-cnfs load failed for %s: %s\n", j.cnf_path.c_str(), err.c_str());
        return 2;
      }
      if (!plain) {
        if (!build_nejati_model(cnf, model, err, ae_relation, elim_e2, comp7, ew_adder, w_elim, dual_e2)) {
          fprintf(stderr, "shaman: bench-cnfs model failed for %s: %s\n", j.cnf_path.c_str(), err.c_str());
          return 2;
        }
        have_model = true;
      }
      vmeta.clear();
      if (have_model && v25_cfg.sha_carry_phase)
        vmeta = build_sha_var_meta(model, cnf.nvars);
      cached_path = j.cnf_path;
    }

    CaDiCaL::Solver S;
    S.set("quiet", 1);
    S.set("congruence", 0);
    if (j.seed) S.set("seed", cadical_seed_from_u64(j.seed));
    for (auto &kv : sets) S.set(kv.first.c_str(), kv.second);
    SwitchTracerHandle *sw_tr = (have_model && po.sw.mode != SW_NONE) ? create_switch_tracer(&S) : nullptr;
    S.resize(cnf.nvars);
    for (int l : cnf.lits) S.add(l);
    if (prop_d) emit_propositional_d_closure(cnf, S, false);
    if (have_model && unsigned_fg_sym) try_emit_unsigned_fg_sym(cnf, model, S, false);
    if (have_model && diff_phase) {
      for (size_t i = 1; i < model.pb.size(); ++i)
        if (model.pb[i].d > 0) S.phase(-model.pb[i].d);
    }
    if (v25_cfg.any_active()) v25_apply_config(&S, v25_cfg, vmeta, cnf.nvars);
    BenchStop bst;
    S.connect_terminator(&bst);
    SeismicLearner slearn;
    ShaProp *prop = nullptr;
    if (have_model) {
      prop = new ShaProp(&S, model, po);
      if (sw_tr) prop->attach_switch_tracer(sw_tr);
      if (po.seismic.needs_learner()) {
        slearn.prop = prop;
        S.connect_learner(&slearn);
      }
      if (diff_phase) {
        for (size_t i = 1; i < model.pb.size(); ++i)
          if (model.pb[i].d > 0) prop->record_static_phase(-model.pb[i].d);
      }
    }

    const double t_cpu0 = thread_cpu_seconds();
    const double t_wall0 = wall_seconds();
    bst.calls = 0;
    bst.cpu_end = (j.tlim > 0.0) ? (t_cpu0 + j.tlim) : 0.0;
    bst.wall_end = (j.tlim > 0.0) ? (t_wall0 + j.tlim * 2.0 + 1.0) : 0.0;
    const int res = S.solve();
    const double cpu_ms = (thread_cpu_seconds() - t_cpu0) * 1e3;
    const double wall_ms = (wall_seconds() - t_wall0) * 1e3;

    const int64_t dc = S.get_statistic_value("conflicts");
    const int64_t dd = S.get_statistic_value("decisions");
    const int64_t dpr = S.get_statistic_value("propagations");
    const CaDiCaL::AutoModV25Stats am1 = v25_read_stats(S);
    const double ns_per_confl = (dc > 0) ? (cpu_ms * 1e6 / (double) dc) : 0.0;

    bool sat_ok = false;
    if (res == 10) {
      long bad = falsified_clauses(S, cnf);
      sat_ok = (bad == 0) && (!have_model || replay(S, model, j.collision));
    }
    const char *st_str = (res == 10) ? "SAT" : (res == 20 ? "UNSAT" : "UNKNOWN");
    const double wc_us = (prop && bench_tps > 0.0) ? (1e6 * (double) prop->stats.ticks_wc / bench_tps) : 0.0;
    printf("BENCH_JSON {\"id\":\"%s\",\"seed\":%d,\"steps\":%d,\"status\":\"%s\",\"verified\":%s,"
           "\"conflicts\":%lld,\"decisions\":%lld,\"propagations\":%lld,"
           "\"cpu_ms\":%.4f,\"wall_ms\":%.4f,\"ns_per_conflict\":%.1f,"
           "\"ew_implied\":%llu,\"ew_confl\":%llu,\"etas_restarts\":%llu,\"sw_switches\":%llu,"
           "\"v25_partial_rst\":%llu,\"v25_phase_ov\":%llu,"
           "\"wc_evals\":%llu,\"wc_dec\":%llu,\"wc_us\":%.2f}\n",
           j.id.c_str(), j.seed, have_model ? model.steps : 0, st_str,
           sat_ok ? "true" : "false",
           (long long) dc, (long long) dd, (long long) dpr,
           cpu_ms, wall_ms, ns_per_confl,
           (unsigned long long) (prop ? prop->stats.props_ew : 0),
           (unsigned long long) (prop ? prop->stats.confl_ew : 0),
           (unsigned long long) (prop ? prop->stats.seismic.etas_restarts : 0),
           (unsigned long long) (prop ? prop->stats.sw.switches : 0),
           (unsigned long long) am1.partial_restarts,
           (unsigned long long) am1.phase_overrides,
           (unsigned long long) (prop ? prop->stats.wc_evals : 0),
           (unsigned long long) (prop ? prop->stats.wc_decisions : 0),
           wc_us);
    fflush(stdout);
    if (prop) { S.disconnect_external_propagator(); delete prop; }
    if (sw_tr) destroy_switch_tracer(&S, sw_tr);
  }
  return 0;
}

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

static bool model_has_vx_pairbit(const Model &m) {
  for (size_t i = 1; i < m.pb.size(); i++) {
    const PairBit &p = m.pb[i];
    if ((p.f && !p.g) || (!p.f && !p.g && p.d)) return true;
  }
  return false;
}

static void usage() {
  printf("usage: shaman [options] <file.cnf>\n"
         "  --plain            CaDiCaL without the SHA-256 propagator\n"
         "  --auto-plain       fall back to --plain when the CNF lacks SHA-256 model headers\n"
         "  --observe-only     connect the propagator, observe the variables, never propagate\n"
         "  --no-bitslice      no XOR3/Ch/Maj bit-slice propagation\n"
         "  --selfcheck        debug: compare the incremental adder state with a recomputation\n"
         "  --no-ae            leave out the derived relation A[i+4] + A[i] - E[i+4] - Sigma0 - Maj = 0 per step\n"
         "                     (on by default; --ae is accepted)\n"
         "  --decide=M         propagator decides first: 1 characteristic (A/E/W differences), 2 all differences\n"
         "  --dx-first[=all]   alias for --decide=1 (state/msg D vars first) or --decide=2 (=all D vars first)\n"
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
         "  --ww-v2            upgraded word-wise decision engine (no 10-var cap, bit-31 'x', nopen=1..5;\n"
         "                     defaults to --ww-decide=4 if --ww-decide not explicitly set)\n"
         "  --elim-e2          Lean-4 2-step E-eliminated 8-word signed-delta relation (steps i and i+4)\n"
         "  --dual-e2          2-step dual-E-eliminated 10-word A signed-delta relation (all +-1 coeffs)\n"
         "  --comp7            Lean-4 7-word direct A signed-delta relation (eliminating T and K)\n"
         "  --w-elim           Lean-4 W-schedule 5-word, 2-step 8-word, stride-9 & 3-step delta eliminators\n"
         "  --joint-mc         Lean-4 joint (Maj+Sigma0 -> A/V) and (Ch+Sigma1 -> T) bit-column coupling\n"
         "  --joint-delta      coupled 4-column (S1+Ch / S0+Maj) probing on signed-delta relations (fdeltas)\n"
         "  --gauss-stride2    Lean-4 O(1) GF(2) s1 stride-2 & cross-step s0 linear chain propagation\n"
         "  --m9-r10-prop      exact 128-state M9 <-> R10 (dA6=0) bit-automaton propagator + derived R10/11/12 deltas\n"
         "  --r10ab-only       derived eliminated R10ab/R11ab/R12ab DeltaRels only (0%% 128-state automaton overhead)\n"
         "  --m9-cb-decide     prioritize E9L[0..31] LSB-to-MSB + Me9_cf (7 bits) in cb_decide (bounded periodic release)\n"
         "  --f1-r12-dfa       exact 1-byte (8-state, max 5 live) dE10-coupled existential Step-12 Ch DFA propagator\n"
         "  --f1-conflict-only with --f1-r12-dfa: forward 8-state conflict pass only (skip backward unit projection)\n"
         "  --dw27-prop        exact 336-state coupled dW19 + s0(W12) + dW27 (ds0(W12)==ds1(W16)) propagator\n"
         "  --dw27-conflict-only with --dw27-prop: forward conflict pass only (skip backward unit projection)\n"
         "  --r18-dfa          exact Step-18 coupled dA18==H + dE18==0 bit-level DFA propagator\n"
         "  --r18-conflict-only with --r18-dfa: conflict-only mode (skip unit emission)\n"
         "  --m9-exact-2048    exact 256-byte 2048-state M9 tuple bitset propagator\n"
         "  --m9-exact-conflict-only with --m9-exact-2048: conflict-only mode (skip unit emission)\n"
         "  --wc-prior         WeightCraft-SHANet int8 AVX2 neural opening heuristic (top-K bridge cells + phase)\n"
         "  --wc-v2            use 4x TPU v6e-distilled 85.36 KB INT8 WeightCraft v2 (~1.4 us/eval, implies --wc-prior)\n"
         "  --wc-topk=K        number of top bridge cells guided by --wc-prior (default 48)\n"
         "  --wc-max-confl=C   hand off --wc-prior to VSIDS/ww after C opening conflicts (default 64; 0=unlimited)\n"
         "  --wc-reeval=N      re-evaluate live cavity board every N conflicts while dc < wc-max-confl (default 0=root-only)\n"
         "  --wc-no-phase      with --wc-prior: neural priority ordering only (no neural polarity phase)\n"
         "  --dir=MODE         Pincer-MITM directional ordering: default, top, bottom, middle_out, pincer_in,\n"
         "                     entropy_pincer, vertical_lsb, wordwise_pincer (defaults to --ww-decide=4 if unset)\n"
         "  --first-step=S     override active window start step for --dir / --wc-prior / --spectral-sat\n"
         "  --last-step=S      override active window end step\n"
         "  --cut-lo=S         override open cavity lower shoulder step\n"
         "  --cut-hi=S         override open cavity upper shoulder step\n"
         "  --dir-guide=N      shallow directional bit-wise guidance depth trigger (0=off)\n"
         "  --dir-depth=D      max decision level for --dir-guide / wordwise_pincer seam guidance (default 12)\n"
         "  --no-dir-seam-first disable seam-first fallback in wordwise_pincer\n"
         "  --spectral-sat     <1ms analytical Fourier-Null (w=1,4) Spectral_Prior dedicated SAT-Hunter phases\n"
         "  --spectral-thresh=T phase confidence threshold for --spectral-sat (default 0.04)\n"
         "  --pincer-bits=K    Variant 1: Bit-Level Polar Pincer (K=1..15): prioritize low [0..K-1] + high [32-K..31]\n"
         "  --pincer-mode=M    soft (polar weight boost, default) or hard (defer middle [K..31-K] until polar assigned)\n"
         "  --pincer-boost=F   with --pincer-mode=soft: multiplicative polar weight boost (default 4.0; try 4, 16)\n"
         "  --pincer-topk=N    with --pincer-mode=soft: candidate cap (default 64; 0=all)\n"
         "  --pincer-max-confl=C conflict handoff budget for pincer decide (-1=auto: 0 hard, 64 soft/round; 0=unlimited)\n"
         "  --pincer-mrv / --no-pincer-mrv  prefer popcount=2 4BP polar bits first (default on)\n"
         "  --polar-phase=M    Variant 2: Value-Domain Polar Phase Split: off, bimodal, all1, all0, ch_sever\n"
         "  --polar-words=S    words phased by --polar-phase: ae (default), e (E only), aew (A+E+W)\n"
         "  --polar-release-confl=C release forced polar phases after C conflicts (0=persistent, default 0)\n"
         "  --pincer-round     Variant 3: Outward-In Round Pincer (head [first..first+4] + tail [last-6..last] first,\n"
         "                     explicitly deferring congested middle rounds [15..20] & A[20][14..31] knot)\n"
         "  --pincer-round-vals with --pincer-round: also anchor outer head/tail f values when outer d are pinned\n"
         "  --pincer-combo     Variant 4: Combined Multi-Directional Pincer (Pincer-Bit + Polar-Phase + Pincer-Round)\n"
         "  --no-wc-feas-mask  disable WeightCraft E6 'x'-cell feasibility mask (for exact v2.3 parity check)\n"
         "  --ew-adder         Lab B: exact O(1) 6-operand virtual EW adder (eliminates hidden T1[t])\n"
         "  --seismic-etas-restart=N  Lab B: STA/LTA + 3-mode Markovian ETAS/Omori-Utsu surgical restart (0=off, 1=surgical, 2=full)\n"
         "  --seismic-coulomb=M       Lab B: off, anti, constructive, adaptive\n"
         "  --seismic-rtm=N           Lab B: Claerbout RTM + hypoDD relocation (0..2)\n"
         "  --seismic-cdack=N         Lab B: 1-2 hop CDACK causal DAG backprojection (0..1)\n"
         "  --seismic-ch=N            Lab B: Ch steering policy (0=auto, 1=quiet, 2=off)\n"
         "  --automod-g3m1     AutoModSAT G3_M1: native Focused Global EVSIDS (0 VMTF overhead!) + calm-hold + 45%% partial restart\n"
         "  --sha-carry-phase  AutoModSAT G3_M3: shallow bridge carry-diff-0 / deep target phase\n"
         "  --carry-knife=N    Lab C: CDACK Carry-Knife dynamic-'x' heuristic (0=off, 5=CDACK fast closure)\n"
         "  --wavefront-mcao=N Lab C: MCAO + Fink time-reversal wavefront steering (0=off, 1..2)\n"
         "  --bangbang=M       Lab C: Polarized Bang-Bang switching (none|cycle|stagnation|bimodal|uniform; default E=512, K=256)\n"
         "  --bangbang-epoch=E epoch length for --bangbang=cycle|bimodal (default 512)\n"
         "  --bangbang-stag-k=K stagnation trigger K for --bangbang=stagnation (default 256)\n"
         "  --bangbang-telemetry enable research 1-UIP clause-transfer telemetry (default OFF -> <0.9%% overhead)\n"
         "  --nnue             enable 138ns Stockfish-style SHA-NNUE-CF incremental board evaluator (A-lite safe)\n"
         "  --nnue-mode=M      NNUE action mode: observe (default, 0 search change), restart, adaptive\n"
         "  --nnue-surv-drop=F survival drop threshold below root/EMA to trigger soft restart (default 0.45)\n"
         "  --nnue-dead-thresh=F dead_prob override threshold (default 0.85)\n"
         "  --nnue-min-lvl=L   minimum decision level for NNUE restart (default 8)\n"
         "  --nnue-jump=J      backjump depth (0=full level-0 in restart, lim/2 in adaptive; >0: lvl-J)\n"
         "  --nnue-cooldown=C  strict minimum real conflicts between NNUE restarts (default 32, ZERO livelock)\n"
         "  --nnue-eval-every=E evaluate NNUE every E cb_decide calls (default 8)\n"
         "  --nnue-streak=S    consecutive bad evals required in adaptive mode (default 2)\n"
         "  --nnue-no-ctx      disable 1,024 pair-context features (base 15,360 ablation)\n"
         "  --unsigned-fg-sym  strictly verified (f<->g) SR symmetry breaker (auto-skipped on signed CNFs!)\n"
         "  --prop-d / --no-prop-d  auto-derive 2-step propositional root units from binary L==R/L!=R + XOR gates (default on)\n"
         "  --diff-phase       force static initial S->phase(-pb.d) on all difference vars (M1/M2-safe)\n"
         "  --bench-cubes=F    in-process cube suite runner (--bench-mode=isolated|daemon)\n"
         "  --bench-cnfs=F     in-process CNF suite runner (pure thread CPU time)\n"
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
         "  --keep-short-reasons=K  with --forgettable: retain minimized reasons of length <= K permanently (capped at 65536; 0=off)\n"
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
         "  --strict-set       opt-in strict validation for --set (rejects atoi garbage, clamps,\n"
         "                     unknown names, and dead option combos; allows true/false on bool options)\n"
         "  --audit=FILE       write every reason clause to FILE (DIMACS clauses)\n"
         "  --phases=FILE      force the decision phase of the listed literals\n"
         "  --assume=FILE      solve under the listed literals as assumptions; on UNSAT print the\n"
         "                     ones used in the refutation on an 'f ... 0' line\n"
         "  --implied=FILE     test every clause of FILE on its own, in one process: does a literal of it\n"
         "                     hold at the root, or does the search under its negation end UNSAT within\n"
         "                     --conflicts=N conflicts? What a test learns stays. No final solve call\n"
         "  --implied-out=F    with --implied: writes header 'shaman implied 1', then one line per clause:\n"
         "                     'r' (root), 'i' (implied), 'n' (falsified by a model) or 'u' (undecided) + conflicts,\n"
         "                     ending with footer 'end N' (parsers should strip first and last line)\n"
         "  --model            print the model (v lines)\n"
         "  --expect=E         what a SAT answer must be: collision (default: equal final states,\n"
         "                     one chaining value, different messages) or replay (the model only\n"
         "                     has to replay; for tools/pairspec.py instances, checked by its replay)\n"
         "  --fiber-plugin P   dlopen path to a v1 Fiber Oracle plugin (.so) for c fiber_trunk CNFs\n"
         "  --fiber-args S     argument string passed to plugin init()\n"
         "  --fiber-ledger F   persistent fingerprinted JSONL survivor/dedup ledger (v2)\n"
         "  --fiber-audit F    log every accepted SHAMAN_CUT_ALGEBRAIC cut for verification\n"
         "  --fiber-threads N  async Tier-2 worker thread pool size (1..256, default 1)\n"
         "  --fiber-max-cut-lits N  hard cap on literals in SHAMAN_CUT_ALGEBRAIC cuts (1..4096, default 64)\n"
         "  --fiber-max-queue N     bounded Tier-2 priority queue capacity (1..65536, default 4096)\n"
         "  --fiber-kat        run boot-time plugin & cut-gate KAT self-test (enabled by default)\n"
         "  --fiber-no-kat     skip boot-time KAT self-test (testing only)\n"
         "  --fiber-no-dedup   disable trunk dedup hashset (testing only)\n"
         "  --fiber-trust-plugin  allow s UNSATISFIABLE modulo plugin cuts/kicks (default: s UNKNOWN)\n"
         "  --mode=M           round/family mode: auto (default), r39, r40, r41, r42, sfs, generic\n"
         "  --sha-mode=M       runtime profile alias: auto, r39, r40, r40-px, r40-b31, r41,\n"
         "                     r41-fuse28, r42, r42-fuse29, r43..r64, sfs, sfs-40..sfs-64, generic\n"
         "  --rounds=R         override round count (1..64; e.g. 40, 41, 42..48)\n"
         "  --sha-rounds=R / -r R  runtime alias for --rounds=R (1..64)\n"
         "  --mod-sigma / --no-mod-sigma  opt-in/disable c q_mod_sigma constraints (default off)\n"
         "  --shift=SH         override shifted-round offset sh=R-40 (-1=auto, 0..24)\n"
         "  --kick-bit=B       override perturbation bit metadata (-1=auto, 0..31)\n"
         "  --preset=P         solver preset: default, plain (Kissat --plain --phase=0 parity),\n"
         "                     fast (low-overhead deltas+2WL q_xor+cone/dual), prop (full algebraic),\n"
         "                     focused (prop + stabilize=0), turbo (prop + virt-conflict-only + v=0),\n"
         "                     r39-m9 (R=39 Quotient-11R bundle)\n"
         "  --bitslice / --no-bitslice  enable/disable XOR3/Ch/Maj bit-slice propagation\n"
         "  --chain / --no-chain        enable/disable whole-addition carry-DP propagation\n"
         "  --ew / --no-ew              enable/disable 6-operand virtual EW adder propagation\n"
         "  --ew-conflict-only / --no-ew-conflict-only      forward q_ew conflicts only (skip bwd units/reasons)\n"
         "  --ew-bwd-local / --no-ew-bwd-local              1-col A1==F[j+1] local q_ew backward units only\n"
         "  --virt-conflict-only / --no-virt-conflict-only  forward q_ae conflicts only on virtual adders\n"
         "  --r3max-xor / --no-r3max-xor        exact audited c q_xor / c q_xor_atom 2WL(+GE) propagator\n"
         "  --r3max-xor-ge / --no-r3max-xor-ge  enable/disable online GF(2) Gauss-Jordan inside r3max-xor\n"
         "  --shift-cone / --no-shift-cone      exact shifted b=31 cone + DUAL_R_{17+sh} closure propagator\n"
         "  --dual-closure / --no-dual-closure  enable/disable DUAL_R_{17+sh} carry-DP inside shift-cone\n"
         "  --phase-init=M     initial polarity seeding: off, protect_x, all_flip, kc2\n"
         "  --phase-release=P  release seeded phases: first (per-var first assign, default), 0 (off), or C\n"
         "  --kc2=M            online adaptive Keratoconus sculpting: off (default), phase, full\n"
         "  --kc2-probe=C      KC-2 probe2 conflict checkpoint (default 512; probe1=C/2)\n"
         "  --kc2-epoch=E      KC-2 stagnation Zone-C re-sculpt epoch in conflicts (default 2048)\n"
         "  --kc2-preserve-v0 / --kc2-v-flip  preserve neutral v=0 cavity in KC-2 (default on)\n"
         "  --kc2-px-lock / --no-kc2-px-lock  hybrid: phase-lock v=0 cavities & Zone A x=0 in KC-2 (default off)\n"
         "  --kc2-px-release=N release --kc2-px-lock after N conflicts to standard kc2_v0 (0=never, default 0)\n"
         "  --r40-preset[=M]   legacy alias for --preset=plain|prop|focused (defaults phase-init=protect_x)\n"
         "  --r40-phase-release=C  legacy alias for --phase-release=C\n"
         "  --r40-all-flip         legacy alias for --phase-init=all_flip\n"
         "  --r40-cone-prop / --no-r40-cone-prop  legacy alias for --shift-cone / --no-shift-cone\n"
         "  --r40-cone-sh=N        legacy alias for --shift=N\n"
         "  --no-r40-dual-r17      legacy alias for --no-dual-closure\n"
         "  --topo-prior=F     load topography/KC prior file (initial phases released after --topo-phase-release)\n"
         "  --topo-phase / --no-topo-phase      apply/skip initial polarity hints from --topo-prior (default on)\n"
         "  --topo-phase-release=C  release --topo-prior phases after C conflicts (default 16; 0=keep locked)\n"
         "  --topo-decide / --no-topo-decide    enable opt-in --topo-prior cb_decide ordering (default off)\n"
         "  --topo-max-confl=C conflict handoff budget for --topo-decide (default 64; 0=unlimited)\n"
         "  -q                 no CaDiCaL progress report\n");
}

static bool is_known_bool_cadical_opt(const std::string &k) {
  static const std::unordered_set<std::string> kBools = {
      "shuffle", "shufflerandom", "shufflequeue", "shufflescores",
      "stabilizeonly", "stabilize", "congruence", "factor",
      "randec", "randecstable", "randecfocused", "reluctant", "phase",
      "forcephase", "elim", "probe", "restart", "walk", "inprocessing",
      "compact", "vivify", "subsume", "ternary", "transred", "decompose",
      "quiet",
  };
  return kBools.count(k) > 0;
}

static bool parse_set_option_strict(const std::string &kv, std::string &key, int &val) {
  size_t eq = kv.find('=');
  if (eq == std::string::npos || eq == 0 || eq + 1 >= kv.size()) {
    fprintf(stderr, "shaman: invalid --set '%s' (expected NAME=VALUE with integer or true/false)\n", kv.c_str());
    return false;
  }
  key = kv.substr(0, eq);
  std::string raw = kv.substr(eq + 1);
  if (raw == "true" || raw == "false") {
    if (!is_known_bool_cadical_opt(key)) {
      fprintf(stderr, "shaman: boolean literal '%s' is only valid for boolean options, not --set %s\n",
              raw.c_str(), key.c_str());
      return false;
    }
    val = (raw == "true") ? 1 : 0;
  } else {
    if (std::isspace((unsigned char) raw[0])) {
      fprintf(stderr, "shaman: invalid value '%s' for --set %s (expected integer or true/false)\n",
              raw.c_str(), key.c_str());
      return false;
    }
    errno = 0;
    char *end = nullptr;
    long parsed = std::strtol(raw.c_str(), &end, 10);
    if (errno != 0 || end == raw.c_str() || *end != '\0' || parsed < INT_MIN || parsed > INT_MAX) {
      fprintf(stderr, "shaman: invalid value '%s' for --set %s (expected integer or true/false)\n",
              raw.c_str(), key.c_str());
      return false;
    }
    val = (int) parsed;
  }
  if (is_known_bool_cadical_opt(key) && val != 0 && val != 1) {
    fprintf(stderr, "shaman: boolean option --set %s requires 0/1 or false/true (got %d)\n",
            key.c_str(), val);
    return false;
  }
  return true;
}

static bool validate_cadical_sets(const std::vector<std::pair<std::string, int>> &sets) {
  std::unordered_map<std::string, int> eff;
  for (const auto &kv : sets) eff[kv.first] = kv.second;

  auto E   = [&](const char *k, int d) { auto i = eff.find(k); return i == eff.end() ? d : i->second; };
  auto nd  = [&](const char *k, int d) { auto i = eff.find(k); return i != eff.end() && i->second != d; };
  auto bad = [&](const char *m) { fprintf(stderr, "shaman: %s\n", m); return false; };

  // Check unknown option names and silent CaDiCaL range clamps via scratch solver read-back.
  {
    CaDiCaL::Solver chk;
    for (const auto &kv : sets) {
      if (!chk.set(kv.first.c_str(), kv.second)) {
        fprintf(stderr, "shaman: unknown CaDiCaL option '%s'\n", kv.first.c_str());
        return false;
      }
      int got = chk.get(kv.first.c_str());
      if (got != kv.second) {
        fprintf(stderr, "shaman: --set %s=%d out of range (CaDiCaL clamps it to %d)\n",
                kv.first.c_str(), kv.second, got);
        return false;
      }
    }
  }

  for (const char *sub : {"shufflerandom", "shufflequeue", "shufflescores"}) {
    auto it = eff.find(sub);
    if (it != eff.end()) {
      auto sh = eff.find("shuffle");
      if (sh == eff.end()) {
        fprintf(stderr,
                "shaman: --set %s=%d requires explicit --set shuffle=0|1 (or false|true); "
                "CaDiCaL defaults shuffle=0 so omitting it makes %s a silent no-op\n",
                sub, it->second, sub);
        return false;
      }
      if (sh->second == 0 && std::strcmp(sub, "shufflerandom") == 0 && it->second != 0) {
        fprintf(stderr,
                "shaman: --set shufflerandom=%d has no effect with --set shuffle=0\n",
                it->second);
        return false;
      }
    }
  }
  if (E("shuffle", 0) && !E("shufflequeue", 1) && !E("shufflescores", 1))
    return bad("shuffle=1 with queue and scores off shuffles nothing");
  if (E("stabilizeonly", 0) && !E("stabilize", 1))
    return bad("stabilizeonly=1 needs stabilize=1");
  if (!E("stabilize", 1) && (eff.count("reluctantint") || eff.count("reluctantmax") || nd("randecstable", 0)))
    return bad("stabilize=0 makes reluctant*/randecstable no-ops");
  if (!E("reluctant", 1) && (eff.count("reluctantint") || eff.count("reluctantmax")))
    return bad("reluctant=0 makes reluctantint/max no-ops");
  if (E("stabilize", 1) && E("reluctant", 1) && E("reluctantint", 1024) == 0)
    return bad("reluctantint=0 removes restarts from every stable phase");
  if (E("stabilizeonly", 0) && eff.count("randecfocused"))
    return bad("stabilizeonly=1 makes randecfocused a no-op");
  if (!E("elim", 1) && eff.count("elimboundmax"))
    return bad("elim=0 makes elimboundmax a no-op");
  if (!E("chrono", 1) && eff.count("chronolevelim"))
    return bad("chrono=0 makes chronolevelim a no-op");
  if (!E("probe", 1) && eff.count("inprobeint"))
    return bad("probe=0 makes inprobeint a no-op");
  if (E("stabilize", 1) && E("stabilizeonly", 0) && E("reluctant", 1) && E("reluctantint", 1024) != 0 &&
      (eff.count("restartint") || eff.count("restartmarginfocused") || eff.count("restartmarginstable")))
    return bad("restart knobs are dead under stabilizeonly with reluctant doubling");

  auto rd = eff.find("randec");
  if (rd != eff.end() && rd->second == 0) {
    for (const char *sub : {"randecstable", "randecfocused", "randecinit", "randecint", "randeclength"}) {
      auto it = eff.find(sub);
      if (it != eff.end() && it->second != 0) {
        fprintf(stderr, "shaman: --set %s=%d has no effect with --set randec=0\n", sub, it->second);
        return false;
      }
    }
  }
  auto rp = eff.find("rephase");
  auto rpi = eff.find("rephaseint");
  if (rp != eff.end() && rp->second == 0 && rpi != eff.end()) {
    fprintf(stderr, "shaman: --set rephaseint=%d has no effect with --set rephase=0\n", rpi->second);
    return false;
  }

  // Non-fatal warnings for common silent-surprise combinations.
  if (E("shuffle", 0) && !eff.count("shufflerandom")) {
    fprintf(stderr,
            "shaman: warning: --set shuffle=1 without --set shufflerandom=1 uses a fixed, "
            "seed-independent reversal\n");
  }
  if (eff.count("phase") && !E("forcephase", 0)) {
    fprintf(stderr,
            "shaman: warning: --set phase=%d without --set forcephase=1 only sets initial polarity; "
            "saved phases override it after the first conflict\n",
            eff["phase"]);
  }
  return true;
}

int main(int argc, char **argv) {
  std::string path, audit_path, phases_path, decide_phases_path, assume_path, char_reference_path, char_dump_path;
  std::string learned_path, lemmas_path, implied_path, implied_out_path, daemon_shm_path;
  std::string bench_cubes_path, bench_mode = "isolated", bench_cnfs_path;
  FiberConfig fiber_cfg;
  bool any_fiber_opt = false;
  int learned_max = 8, share_max = -1, keep_max = 0, daemon_worker_id = 0, daemon_max_learn = 7;
  PropOptions po;
  CaDiCaL::AutoModV25Config v25_cfg;
  // Defaults since v10: --ae with forgettable reasons.  With --ae, forgettable
  // reasons used 26% less CPU than permanent ones in a same-time A/B; against
  // the old default, interleaved runs on 21-24 steps gave a geometric-mean CPU
  // ratio of 0.80 (bench/results.tsv, seeds 5-9).
  po.forgettable = true;
  bool plain = false, auto_plain = false, verify = true, print_model = false, quiet = false, ae_relation = true;
  bool elim_e2 = false, dual_e2 = false, comp7 = false, ew_adder = false, w_elim = false, unsigned_fg_sym = false, diff_phase = false, prop_d = true;
  RoundCliSpec rcli;
  bool ww_explicit = false;
  bool pincer_bits_explicit = false, polar_phase_explicit = false;
  bool need_collision = true;
  uint64_t seed = 0;
  int threads = 1, probe_rounds = 0;
  long probe_interval = 20000, conflict_limit = -1;
  std::string probe_set = "diff";
  std::vector<int> cores;
  double tlimit = 0, cpu_limit = 0;
  std::vector<std::pair<std::string, int>> sets;
  std::vector<std::string> raw_sets;
  bool strict_set = false;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--plain") { plain = true; rcli.plain_explicit = true; }
    else if (a == "--auto-plain") auto_plain = true;
    else if (a == "--observe-only") po.propagate = false;
    else if (a == "--bitslice") { po.bitslice = true; rcli.bitslice_explicit = true; }
    else if (a == "--no-bitslice") { po.bitslice = false; rcli.bitslice_explicit = true; }
    else if (a == "--selfcheck") po.selfcheck = true;
    else if (a == "--ae") ae_relation = true;
    else if (a == "--no-ae") ae_relation = false;
    else if (a.rfind("--decide=", 0) == 0) po.decide = atoi(a.c_str() + 9);
    else if (a == "--dx-first") po.decide = 1;
    else if (a == "--dx-first=all") po.decide = 2;
    else if (a.rfind("--decide-order=", 0) == 0) po.decide_order = atoi(a.c_str() + 15);
    else if (a == "--decide-no-saving") po.decide_saving = false;
    else if (a.rfind("--decide-phases=", 0) == 0) decide_phases_path = a.substr(16);
    else if (a == "--ww-decide") { po.ww = 1; ww_explicit = true; }
    else if (a.rfind("--ww-decide=", 0) == 0) {
      const std::string m = a.substr(12);
      if (m.size() != 1 || m[0] < '0' || m[0] > '4') { fprintf(stderr, "shaman: --ww-decide takes 0 to 4\n"); return 2; }
      po.ww = m[0] - '0';
      ww_explicit = true;
    }
    else if (a == "--ww-bt-clear") po.ww_bt_clear = true;
    else if (a == "--ww-msb-first") po.ww_msb_first = true;
    else if (a == "--ww-rearm") po.ww_rearm = true;
    else if (a == "--ww-prune-hyp") po.ww_prune_hyp = true;
    else if (a == "--ww-v2") po.ww_v2 = true;
    else if (a == "--elim-e2") elim_e2 = true;
    else if (a == "--dual-e2") dual_e2 = true;
    else if (a == "--comp7") comp7 = true;
    else if (a == "--w-elim") w_elim = true;
    else if (a == "--joint-mc") po.joint_mc = true;
    else if (a == "--joint-delta") po.joint_delta = true;
    else if (a == "--gauss-stride2") po.gauss_stride2 = true;
    else if (a == "--m9-r10-prop") po.m9_r10_prop = true;
    else if (a == "--r10ab-only") po.r10ab_only = true;
    else if (a == "--m9-cb-decide") po.m9_cb_decide = true;
    else if (a == "--f1-r12-dfa") po.f1_r12_dfa = true;
    else if (a == "--f1-conflict-only") { po.f1_conflict_only = true; po.f1_r12_dfa = true; }
    else if (a == "--dw27-prop") po.dw27_prop = true;
    else if (a == "--dw27-conflict-only") { po.dw27_conflict_only = true; po.dw27_prop = true; }
    else if (a == "--r18-dfa") po.r18_dfa = true;
    else if (a == "--r18-conflict-only") { po.r18_conflict_only = true; po.r18_dfa = true; }
    else if (a == "--m9-exact-2048") po.m9_exact_2048 = true;
    else if (a == "--m9-exact-conflict-only") { po.m9_exact_conflict_only = true; po.m9_exact_2048 = true; }
    else if (a == "--wc-prior") po.wc_prior = true;
    else if (a == "--wc-v2") { po.wc_v2 = true; po.wc_prior = true; }
    else if (a.rfind("--wc-topk=", 0) == 0) po.wc_topk = atoi(a.c_str() + 10);
    else if (a.rfind("--wc-max-confl=", 0) == 0) po.wc_max_confl = atoi(a.c_str() + 15);
    else if (a.rfind("--wc-reeval=", 0) == 0) po.wc_reeval_confl = atoi(a.c_str() + 12);
    else if (a.rfind("--wc-reeval-confl=", 0) == 0) po.wc_reeval_confl = atoi(a.c_str() + 18);
    else if (a == "--wc-no-phase") po.wc_neural_phase = false;
    else if (a.rfind("--dir=", 0) == 0) {
      if (!parse_pincer_dir(a.substr(6), po.dir)) {
        fprintf(stderr, "shaman: unknown --dir=%s\n", a.substr(6).c_str());
        return 2;
      }
    }
    else if (a.rfind("--first-step=", 0) == 0) po.first_step = atoi(a.c_str() + 13);
    else if (a.rfind("--last-step=", 0) == 0) po.last_step = atoi(a.c_str() + 12);
    else if (a.rfind("--cut-lo=", 0) == 0) po.cut_lo = atoi(a.c_str() + 9);
    else if (a.rfind("--cut-hi=", 0) == 0) po.cut_hi = atoi(a.c_str() + 9);
    else if (a.rfind("--dir-guide=", 0) == 0) po.dir_guide = atoi(a.c_str() + 12);
    else if (a.rfind("--dir-depth=", 0) == 0) po.dir_depth = atoi(a.c_str() + 12);
    else if (a == "--no-dir-seam-first") po.dir_seam_first = false;
    else if (a == "--spectral-sat") po.spectral_sat = true;
    else if (a.rfind("--spectral-thresh=", 0) == 0) po.spectral_thresh = atof(a.c_str() + 18);
    else if (a.rfind("--pincer-bits=", 0) == 0) {
      po.pincer_bits = atoi(a.c_str() + 14);
      if (po.pincer_bits < 0 || po.pincer_bits > 15) {
        fprintf(stderr, "shaman: --pincer-bits takes 0..15\n");
        return 2;
      }
      pincer_bits_explicit = true;
    }
    else if (a.rfind("--pincer-mode=", 0) == 0) {
      if (!parse_pincer_mode(a.substr(14), po.pincer_mode)) {
        fprintf(stderr, "shaman: unknown --pincer-mode=%s (use soft or hard)\n", a.substr(14).c_str());
        return 2;
      }
    }
    else if (a.rfind("--pincer-boost=", 0) == 0) po.pincer_boost = (float) atof(a.c_str() + 15);
    else if (a.rfind("--pincer-topk=", 0) == 0) po.pincer_topk = atoi(a.c_str() + 14);
    else if (a.rfind("--pincer-max-confl=", 0) == 0) po.pincer_max_confl = atoi(a.c_str() + 19);
    else if (a == "--pincer-mrv") po.pincer_mrv = true;
    else if (a == "--no-pincer-mrv") po.pincer_mrv = false;
    else if (a.rfind("--polar-phase=", 0) == 0) {
      if (!parse_polar_phase(a.substr(14), po.polar_phase)) {
        fprintf(stderr, "shaman: unknown --polar-phase=%s (use off, bimodal, all1, all0, ch_sever)\n", a.substr(14).c_str());
        return 2;
      }
      polar_phase_explicit = true;
    }
    else if (a.rfind("--polar-words=", 0) == 0) {
      if (!parse_polar_scope(a.substr(14), po.polar_scope)) {
        fprintf(stderr, "shaman: unknown --polar-words=%s (use ae, e, aew)\n", a.substr(14).c_str());
        return 2;
      }
    }
    else if (a.rfind("--polar-release-confl=", 0) == 0) po.polar_release_confl = atoi(a.c_str() + 22);
    else if (a == "--pincer-round") po.pincer_round = true;
    else if (a == "--pincer-round-vals") { po.pincer_round = true; po.pincer_round_vals = true; }
    else if (a == "--pincer-combo") po.pincer_combo = true;
    else if (a == "--no-wc-feas-mask") po.wc_feas_mask = false;
    else if (a == "--ew-adder") ew_adder = true;
    else if (a.rfind("--seismic-etas-restart=", 0) == 0) po.seismic.etas_restart = atoi(a.c_str() + 23);
    else if (a.rfind("--seismic-coulomb=", 0) == 0) {
      std::string cm = a.substr(18);
      if (cm == "off" || cm == "0") po.seismic.coulomb_mode = 0;
      else if (cm == "anti" || cm == "shadow" || cm == "1") po.seismic.coulomb_mode = 1;
      else if (cm == "constructive" || cm == "lobe" || cm == "2") po.seismic.coulomb_mode = 2;
      else if (cm == "adaptive" || cm == "bistable" || cm == "3") po.seismic.coulomb_mode = 3;
      else { fprintf(stderr, "shaman: unknown --seismic-coulomb=%s\n", cm.c_str()); return 2; }
    }
    else if (a.rfind("--seismic-rtm=", 0) == 0) po.seismic.rtm_mode = atoi(a.c_str() + 14);
    else if (a.rfind("--seismic-cdack=", 0) == 0) po.seismic.cdack_mode = atoi(a.c_str() + 16);
    else if (a.rfind("--seismic-ch=", 0) == 0) po.seismic.ch_mode = atoi(a.c_str() + 13);
    else if (a.rfind("--seismic-dump-map=", 0) == 0) po.seismic.dump_map_path = a.substr(19);
    else if (a == "--automod-g3m1") { v25_cfg.g3m1 = true; po.automod_g3m1 = true; }
    else if (a == "--sha-carry-phase") { v25_cfg.sha_carry_phase = true; po.automod_sha_carry_phase = true; }
    else if (a.rfind("--carry-knife=", 0) == 0) po.ck.mode = atoi(a.c_str() + 14);
    else if (a.rfind("--wavefront-mcao=", 0) == 0) po.wf.mode = atoi(a.c_str() + 17);
    else if (a.rfind("--bangbang=", 0) == 0 || a.rfind("--switch-mode=", 0) == 0) {
      std::string sm = (a.rfind("--bangbang=", 0) == 0) ? a.substr(11) : a.substr(14);
      if (!parse_switch_mode(sm, po.sw.mode)) {
        fprintf(stderr, "shaman: unknown --bangbang=%s\n", sm.c_str());
        return 2;
      }
    }
    else if (a.rfind("--bangbang-epoch=", 0) == 0) po.sw.epoch = atoi(a.c_str() + 17);
    else if (a.rfind("--switch-epoch=", 0) == 0) po.sw.epoch = atoi(a.c_str() + 15);
    else if (a.rfind("--bangbang-stag-k=", 0) == 0) po.sw.stag_k = atoi(a.c_str() + 18);
    else if (a.rfind("--switch-stag-k=", 0) == 0) po.sw.stag_k = atoi(a.c_str() + 16);
    else if (a.rfind("--switch-evsids=", 0) == 0) po.sw.evsids_mode = atoi(a.c_str() + 16);
    else if (a == "--bangbang-telemetry" || a == "--switch-telemetry") po.sw.telemetry = true;
    else if (a == "--nnue") po.nnue = true;
    else if (a.rfind("--nnue-mode=", 0) == 0) {
      po.nnue = true;
      if (!parse_nnue_mode(a.substr(12), po.nnue_mode)) {
        fprintf(stderr, "shaman: unknown --nnue-mode=%s (use observe, restart, adaptive)\n", a.substr(12).c_str());
        return 2;
      }
    }
    else if (a.rfind("--nnue-surv-drop=", 0) == 0) { po.nnue = true; po.nnue_surv_drop = (float) atof(a.c_str() + 17); }
    else if (a.rfind("--nnue-dead-thresh=", 0) == 0) { po.nnue = true; po.nnue_dead_thresh = (float) atof(a.c_str() + 19); }
    else if (a.rfind("--nnue-min-lvl=", 0) == 0) { po.nnue = true; po.nnue_min_lvl = atoi(a.c_str() + 15); }
    else if (a.rfind("--nnue-jump=", 0) == 0) { po.nnue = true; po.nnue_jump = atoi(a.c_str() + 12); }
    else if (a.rfind("--nnue-cooldown=", 0) == 0) { po.nnue = true; po.nnue_cooldown = atoi(a.c_str() + 16); }
    else if (a.rfind("--nnue-eval-every=", 0) == 0) { po.nnue = true; po.nnue_eval_every = atoi(a.c_str() + 18); }
    else if (a.rfind("--nnue-streak=", 0) == 0) { po.nnue = true; po.nnue_streak = atoi(a.c_str() + 14); }
    else if (a == "--nnue-no-ctx") { po.nnue = true; po.nnue_ctx = false; }
    else if (a == "--unsigned-fg-sym") unsigned_fg_sym = true;
    else if (a == "--prop-d") prop_d = true;
    else if (a == "--no-prop-d") prop_d = false;
    else if (a == "--diff-phase") diff_phase = true;
    else if (a.rfind("--bench-cubes=", 0) == 0) bench_cubes_path = a.substr(14);
    else if (a.rfind("--bench-mode=", 0) == 0) bench_mode = a.substr(13);
    else if (a.rfind("--bench-cnfs=", 0) == 0) bench_cnfs_path = a.substr(13);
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
    else if (a == "--chain") { po.chain = true; rcli.chain_explicit = true; }
    else if (a == "--no-chain") { po.chain = false; rcli.chain_explicit = true; }
    else if (a == "--ew") { po.use_ew = true; rcli.ew_explicit = true; }
    else if (a == "--no-ew") { po.use_ew = false; rcli.ew_explicit = true; }
    else if (a == "--ew-conflict-only") { po.ew_conflict_only = true; rcli.ew_conflict_only_explicit = true; }
    else if (a == "--no-ew-conflict-only") { po.ew_conflict_only = false; rcli.ew_conflict_only_explicit = true; }
    else if (a == "--ew-bwd-local") po.ew_bwd_local = true;
    else if (a == "--no-ew-bwd-local") po.ew_bwd_local = false;
    else if (a == "--virt-conflict-only") { po.virt_conflict_only = true; rcli.virt_conflict_only_explicit = true; }
    else if (a == "--no-virt-conflict-only") { po.virt_conflict_only = false; rcli.virt_conflict_only_explicit = true; }
    else if (a == "--no-gauss") po.gauss = false;
    else if (a == "--gauss") po.gauss = true;
    else if (a == "--no-minimize") po.minimize = false;
    else if (a.rfind("--mode=", 0) == 0) {
      if (!parse_round_mode(a.substr(7), rcli.mode)) {
        fprintf(stderr, "shaman: unknown --mode=%s (use auto, r39, r40, r41, r42, sfs, or generic)\n",
                a.substr(7).c_str());
        return 2;
      }
    }
    else if (a.rfind("--sha-mode=", 0) == 0) {
      std::string sm_err;
      if (!parse_sha_mode(a.substr(11), rcli, sm_err)) {
        fprintf(stderr, "shaman: %s\n", sm_err.c_str());
        return 2;
      }
    }
    else if (a == "--mod-sigma") { po.r40_mod_sigma = true; }
    else if (a == "--no-mod-sigma") { po.r40_mod_sigma = false; }
    else if (a.rfind("--rounds=", 0) == 0 || a.rfind("--sha-rounds=", 0) == 0 ||
             (a == "-r" && i + 1 < argc) ||
             (a.rfind("-r", 0) == 0 && a.size() > 2 && a[2] >= '0' && a[2] <= '9')) {
      const char *rs = (a == "-r") ? argv[++i]
                     : (a.rfind("--sha-rounds=", 0) == 0) ? (a.c_str() + 13)
                     : (a.rfind("--rounds=", 0) == 0) ? (a.c_str() + 9)
                     : (a.c_str() + 2);
      long rv = 0;
      if (!parse_long_range(rs, 1, 64, rv)) {
        fprintf(stderr, "shaman: --rounds/--sha-rounds/-r must be an integer in 1..64\n");
        return 2;
      }
      rcli.rounds_override = (int) rv;
    }
    else if (a == "-r") {
      fprintf(stderr, "shaman: -r requires an integer argument in 1..64\n");
      return 2;
    }
    else if (a.rfind("--shift=", 0) == 0) {
      long sv = 0;
      if (!parse_long_range(a.c_str() + 8, -1, 24, sv)) {
        fprintf(stderr, "shaman: --shift must be an integer in -1..24\n");
        return 2;
      }
      rcli.shift_override = (int) sv;
      po.r40_cone_sh = (int) sv;
    }
    else if (a.rfind("--kick-bit=", 0) == 0) {
      long bv = 0;
      if (!parse_long_range(a.c_str() + 11, -1, 31, bv)) {
        fprintf(stderr, "shaman: --kick-bit must be an integer in -1..31\n");
        return 2;
      }
      rcli.kick_bit_override = (int) bv;
    }
    else if (a.rfind("--preset=", 0) == 0) {
      if (!parse_solver_preset(a.substr(9), rcli.preset)) {
        fprintf(stderr, "shaman: unknown --preset=%s (use default, plain, fast, prop, focused, turbo, or r39-m9)\n",
                a.substr(9).c_str());
        return 2;
      }
      rcli.preset_explicit = true;
    }
    else if (a == "--r40-preset") {
      rcli.preset = SolverPreset::PROP;
      rcli.preset_explicit = true;
      if (!rcli.phase_init_explicit) {
        rcli.phase_init = PhaseInitMode::PROTECT_X;
        rcli.phase_init_explicit = true;
      }
    }
    else if (a.rfind("--r40-preset=", 0) == 0) {
      const std::string pm = a.substr(13);
      if (pm != "plain" && pm != "prop" && pm != "focused") {
        fprintf(stderr, "shaman: unknown --r40-preset=%s (use plain, prop, or focused)\n", pm.c_str());
        return 2;
      }
      parse_solver_preset(pm, rcli.preset);
      rcli.preset_explicit = true;
      if (!rcli.phase_init_explicit) {
        rcli.phase_init = PhaseInitMode::PROTECT_X;
        rcli.phase_init_explicit = true;
      }
    }
    else if (a.rfind("--phase-init=", 0) == 0) {
      if (!parse_phase_init_mode(a.substr(13), rcli.phase_init)) {
        fprintf(stderr, "shaman: unknown --phase-init=%s (use off, protect_x, all_flip, or kc2)\n",
                a.substr(13).c_str());
        return 2;
      }
      rcli.phase_init_explicit = true;
    }
    else if (a.rfind("--kc2=", 0) == 0) {
      if (!parse_kc2_mode(a.substr(6), po.kc2.mode)) {
        fprintf(stderr, "shaman: unknown --kc2=%s (use off, phase, or full)\n", a.substr(6).c_str());
        return 2;
      }
      rcli.kc2_explicit = true;
      if (po.kc2.mode != Kc2Mode::OFF && !rcli.phase_init_explicit) {
        rcli.phase_init = PhaseInitMode::KC2;
        rcli.phase_init_explicit = true;
      }
    }
    else if (a.rfind("--kc2-probe=", 0) == 0) {
      long cv = 0;
      if (!parse_long_range(a.c_str() + 12, 16, 100000000L, cv)) {
        fprintf(stderr, "shaman: --kc2-probe must be an integer in 16..100000000\n");
        return 2;
      }
      po.kc2.probe2_confl = (int) cv;
      po.kc2.probe1_confl = std::max(8, (int) cv / 2);
    }
    else if (a.rfind("--kc2-epoch=", 0) == 0) {
      long ev = 0;
      if (!parse_long_range(a.c_str() + 12, 0, 100000000L, ev)) {
        fprintf(stderr, "shaman: --kc2-epoch must be an integer >= 0\n");
        return 2;
      }
      po.kc2.epoch_confl = (int) ev;
    }
    else if (a == "--kc2-preserve-v0") po.kc2.preserve_v_zero = true;
    else if (a == "--kc2-v-flip") po.kc2.preserve_v_zero = false;
    else if (a == "--kc2-px-lock") { po.kc2.protect_x_v0_lock = true; po.kc2.preserve_v_zero = true; }
    else if (a == "--no-kc2-px-lock") po.kc2.protect_x_v0_lock = false;
    else if (a.rfind("--kc2-px-release=", 0) == 0 || a == "--kc2-px-release") {
      const char *vs = (a == "--kc2-px-release") ? ((i + 1 < argc) ? argv[++i] : nullptr) : (a.c_str() + 17);
      long rv = 0;
      if (!vs || !parse_long_range(vs, 0, 100000000L, rv)) {
        fprintf(stderr, "shaman: --kc2-px-release must be an integer in 0..100000000\n");
        return 2;
      }
      po.kc2.px_release_confl = (int) rv;
      if (rv > 0) { po.kc2.protect_x_v0_lock = true; po.kc2.preserve_v_zero = true; }
    }
    else if (a.rfind("--phase-release=", 0) == 0) {
      const std::string pr = a.substr(16);
      if (pr == "first") {
        rcli.phase_release = -1;
      } else {
        long cv = 0;
        if (!parse_long_range(pr.c_str(), -1, 1000000000L, cv)) {
          fprintf(stderr, "shaman: --phase-release must be 'first', 0, or a positive integer\n");
          return 2;
        }
        rcli.phase_release = (int) cv;
      }
      rcli.phase_release_explicit = true;
    }
    else if (a.rfind("--r40-phase-release=", 0) == 0) {
      long cv = 0;
      if (!parse_long_range(a.c_str() + 20, -1, 1000000000L, cv)) {
        fprintf(stderr, "shaman: --r40-phase-release must be an integer >= -1\n");
        return 2;
      }
      rcli.phase_release = (int) cv;
      rcli.phase_release_explicit = true;
    }
    else if (a == "--r40-all-flip") {
      rcli.phase_init = PhaseInitMode::ALL_FLIP;
      rcli.phase_init_explicit = true;
    }
    else if (a == "--r3max-xor") { po.r3max_xor = true; rcli.r3max_xor_explicit = true; }
    else if (a == "--no-r3max-xor") { po.r3max_xor = false; rcli.r3max_xor_explicit = true; }
    else if (a == "--r3max-xor-ge") { po.r3max_xor_ge = true; rcli.r3max_xor_ge_explicit = true; }
    else if (a == "--no-r3max-xor-ge") { po.r3max_xor_ge = false; rcli.r3max_xor_ge_explicit = true; }
    else if (a == "--shift-cone" || a == "--r40-cone-prop") { po.r40_cone_prop = true; rcli.shift_cone_explicit = true; }
    else if (a == "--no-shift-cone" || a == "--no-r40-cone-prop") { po.r40_cone_prop = false; rcli.shift_cone_explicit = true; }
    else if (a.rfind("--r40-cone-sh=", 0) == 0) {
      long sv = 0;
      if (!parse_long_range(a.c_str() + 14, -1, 24, sv)) {
        fprintf(stderr, "shaman: --r40-cone-sh must be an integer in -1..24\n");
        return 2;
      }
      rcli.shift_override = (int) sv;
      po.r40_cone_sh = (int) sv;
    }
    else if (a == "--dual-closure") { po.r40_dual_r17 = true; rcli.dual_closure_explicit = true; }
    else if (a == "--no-dual-closure" || a == "--no-r40-dual-r17") { po.r40_dual_r17 = false; rcli.dual_closure_explicit = true; }
    else if (a.rfind("--topo-prior=", 0) == 0) po.topo_prior_path = a.substr(13);
    else if (a == "--topo-phase") po.topo_phase = true;
    else if (a == "--no-topo-phase") po.topo_phase = false;
    else if (a.rfind("--topo-phase-release=", 0) == 0) po.topo_phase_release = atoi(a.c_str() + 21);
    else if (a == "--topo-decide") po.topo_decide = true;
    else if (a == "--no-topo-decide") po.topo_decide = false;
    else if (a.rfind("--topo-max-confl=", 0) == 0) po.topo_max_confl = atoi(a.c_str() + 17);
    else if (a == "--forgettable") { po.forgettable = true; rcli.forgettable_explicit = true; }
    else if (a == "--permanent-reasons") { po.forgettable = false; rcli.forgettable_explicit = true; }
    else if (a.rfind("--keep-short-reasons=", 0) == 0) { po.keep_short_reasons = atoi(a.c_str() + 21); rcli.keep_short_explicit = true; }
    else if (a == "--no-verify-model") verify = false;
    else if (a == "--model") print_model = true;
    else if (a.rfind("--assume=", 0) == 0) assume_path = a.substr(9);
    else if (a.rfind("--implied=", 0) == 0) implied_path = a.substr(10);
    else if (a.rfind("--implied-out=", 0) == 0) implied_out_path = a.substr(14);
    else if (a == "--expect=collision") need_collision = true;
    else if (a == "--expect=replay") need_collision = false;
    else if (a == "-q") quiet = true;
    else if (a.rfind("--seed=", 0) == 0) {
      if (!parse_seed_u64(a.c_str() + 7, seed)) {
        fprintf(stderr, "shaman: --seed must be a non-negative 64-bit integer (decimal or 0x-hex)\n");
        return 2;
      }
      if (seed > 2000000000ULL) {
        printf("c note: --seed=%llu exceeds CaDiCaL range [0, 2000000000]; folding via SplitMix64 -> %d\n",
               (unsigned long long) seed, cadical_seed_from_u64(seed));
      }
    }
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
    else if (a.rfind("--daemon-shm=", 0) == 0) daemon_shm_path = a.substr(13);
    else if (a.rfind("--worker-id=", 0) == 0) daemon_worker_id = atoi(a.c_str() + 12);
    else if (a.rfind("--daemon-max-learn=", 0) == 0) daemon_max_learn = atoi(a.c_str() + 19);
    else if (a == "--fiber-plugin" && i + 1 < argc) fiber_cfg.plugin_path = argv[++i];
    else if (a.rfind("--fiber-plugin=", 0) == 0) fiber_cfg.plugin_path = a.substr(15);
    else if (a == "--fiber-args" && i + 1 < argc) { fiber_cfg.plugin_args = argv[++i]; any_fiber_opt = true; }
    else if (a.rfind("--fiber-args=", 0) == 0) { fiber_cfg.plugin_args = a.substr(13); any_fiber_opt = true; }
    else if (a == "--fiber-ledger" && i + 1 < argc) { fiber_cfg.ledger_path = argv[++i]; any_fiber_opt = true; }
    else if (a.rfind("--fiber-ledger=", 0) == 0) { fiber_cfg.ledger_path = a.substr(15); any_fiber_opt = true; }
    else if (a == "--fiber-audit" && i + 1 < argc) { fiber_cfg.audit_path = argv[++i]; any_fiber_opt = true; }
    else if (a.rfind("--fiber-audit=", 0) == 0) { fiber_cfg.audit_path = a.substr(14); any_fiber_opt = true; }
    else if ((a == "--fiber-threads" && i + 1 < argc) || a.rfind("--fiber-threads=", 0) == 0) {
      const char *val = (a == "--fiber-threads") ? argv[++i] : (a.c_str() + 16);
      long nt = 0;
      if (!parse_long_range(val, 1, 256, nt)) {
        fprintf(stderr, "shaman: --fiber-threads must be an integer in 1..256 (got '%s')\n", val);
        return 2;
      }
      fiber_cfg.threads = (int) nt;
      any_fiber_opt = true;
    } else if ((a == "--fiber-max-cut-lits" && i + 1 < argc) || a.rfind("--fiber-max-cut-lits=", 0) == 0) {
      const char *val = (a == "--fiber-max-cut-lits") ? argv[++i] : (a.c_str() + 21);
      long k = 0;
      if (!parse_long_range(val, 1, SHAMAN_FIBER_MAX_CUT_LITS_HARD_CAP, k)) {
        fprintf(stderr, "shaman: --fiber-max-cut-lits must be an integer in 1..%u (got '%s')\n",
                SHAMAN_FIBER_MAX_CUT_LITS_HARD_CAP, val);
        return 2;
      }
      fiber_cfg.max_cut_lits = (uint32_t) k;
      any_fiber_opt = true;
    } else if ((a == "--fiber-max-queue" && i + 1 < argc) || a.rfind("--fiber-max-queue=", 0) == 0) {
      const char *val = (a == "--fiber-max-queue") ? argv[++i] : (a.c_str() + 18);
      long mq = 0;
      if (!parse_long_range(val, 1, 65536, mq)) {
        fprintf(stderr, "shaman: --fiber-max-queue must be an integer in 1..65536 (got '%s')\n", val);
        return 2;
      }
      fiber_cfg.max_queue = (size_t) mq;
      any_fiber_opt = true;
    }
    else if (a == "--fiber-kat") { fiber_cfg.run_kat = true; fiber_cfg.kat_verbose = true; any_fiber_opt = true; }
    else if (a == "--fiber-no-kat") { fiber_cfg.run_kat = false; any_fiber_opt = true; }
    else if (a == "--fiber-no-dedup") { fiber_cfg.no_dedup = true; any_fiber_opt = true; }
    else if (a == "--fiber-trust-plugin") { fiber_cfg.trust_plugin = true; any_fiber_opt = true; }
    else if (a.rfind("--phases=", 0) == 0) phases_path = a.substr(9);
    else if (a == "--strict-set") strict_set = true;
    else if (a == "--set") {
      if (i + 1 >= argc) { fprintf(stderr, "shaman: --set requires NAME=VALUE\n"); return 2; }
      raw_sets.push_back(argv[++i]);
    } else if (a == "-h" || a == "--help") { usage(); return 0; }
    else if (!a.empty() && a[0] == '-') { fprintf(stderr, "unknown option %s\n", a.c_str()); usage(); return 2; }
    else path = a;
  }
  signal(SIGSEGV, crash_handler);
  signal(SIGBUS, crash_handler);
  signal(SIGABRT, crash_handler);
  signal(SIGFPE, crash_handler);
  {
    struct sigaction sa{};
    sa.sa_handler = interrupt_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
  }
  if (strict_set) {
    for (const auto &kv : raw_sets) {
      std::string k;
      int v = 0;
      if (!parse_set_option_strict(kv, k, v)) return 2;
      sets.push_back({k, v});
    }
    if (!validate_cadical_sets(sets)) return 2;
  } else {
    for (const auto &kv : raw_sets) {
      size_t eq = kv.find('=');
      if (eq == std::string::npos) { usage(); return 2; }
      sets.push_back({kv.substr(0, eq), atoi(kv.c_str() + eq + 1)});
    }
  }
  if (path.empty() && bench_cnfs_path.empty()) { usage(); return 2; }
  if (rcli.preset == SolverPreset::PLAIN && !rcli.plain_explicit) plain = true;
  if (po.ww_v2 && !ww_explicit) po.ww = 4;
  if (po.pincer_combo) {
    if (!pincer_bits_explicit) po.pincer_bits = 8;
    if (!polar_phase_explicit) po.polar_phase = PolarPhaseMode::ALL0;
    po.pincer_round = true;
  }
  if (po.dir != PincerDir::DEFAULT && !ww_explicit && po.ww == 0 && po.decide == 0 && po.dir_guide == 0 && !po.wc_prior)
    po.ww = 4;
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
  if (any_fiber_opt && fiber_cfg.plugin_path.empty()) {
    fprintf(stderr, "shaman: --fiber-* options require --fiber-plugin\n");
    return 2;
  }
  if (!fiber_cfg.plugin_path.empty() &&
      (!implied_path.empty() || probe_rounds > 0 || !assume_path.empty() ||
       !learned_path.empty() || !lemmas_path.empty() || share_max >= 0 || keep_max > 0 ||
       !bench_cubes_path.empty() || !daemon_shm_path.empty() || !bench_cnfs_path.empty())) {
    fprintf(stderr, "shaman: --fiber-plugin cannot be combined with --implied/--probe/--assume/--lemmas/--learned/--share/--keep/--bench-cubes/--bench-cnfs/--daemon-shm\n");
    return 2;
  }

#ifndef SHAMAN_CADICAL_V25
  if (v25_cfg.any_active()) {
    fprintf(stderr, "shaman: --automod-g3m1 / --sha-carry-phase require optional patches/cadical_automod_v25.patch + make SHAMAN_CADICAL_V25=1\n");
    return 2;
  }
#endif
  if (!bench_cnfs_path.empty()) {
    return run_inprocess_cnf_bench(bench_cnfs_path, plain, ae_relation, elim_e2, comp7,
                                   ew_adder, w_elim, dual_e2, unsigned_fg_sym, prop_d, po, v25_cfg, diff_phase,
                                   need_collision, sets);
  }

  double w0 = wall_seconds();
  Cnf cnf;
  std::string err;
  if (!cnf.load(path, err)) { fprintf(stderr, "shaman: %s\n", err.c_str()); return 2; }
  printf("c shaman: %s: %d variables, %zu clauses (%.1f s)\n", path.c_str(), cnf.nvars, cnf.nclauses(), wall_seconds() - w0);

  Model model;
  bool have_model = false;
  const bool fiber_requested = !fiber_cfg.plugin_path.empty();
  if (!plain) {
    std::string merr;
    if (!build_nejati_model(cnf, model, merr, ae_relation, elim_e2, comp7, ew_adder, w_elim, dual_e2)) {
      if (fiber_requested) {
        printf("c fiber: standalone mode (no SHA-256 model: %s)\n", merr.c_str());
      } else if (auto_plain) {
        if (share_max > 0 || keep_max > 0 || po.char_profile || po.joint_delta || !daemon_shm_path.empty()) {
          fprintf(stderr, "shaman: no SHA-256 model for this CNF (%s); cannot fall back to --plain with propagator-only options (--share>0/--keep/--char-profile/--joint-delta/--daemon-shm)\n",
                  merr.c_str());
          return 2;
        }
        fprintf(stderr, "c note: no SHA-256 model for this CNF (%s); falling back to --plain\n", merr.c_str());
        plain = true;
      } else {
        fprintf(stderr, "shaman: no SHA-256 model for this CNF (%s); use --plain or --auto-plain\n", merr.c_str());
        return 2;
      }
    } else {
      have_model = true;
      if (po.ww > 0 && model_has_vx_pairbit(model)) {
        fprintf(stderr, "shaman: --ww-decide requires 3-variable (f,g,d) encoding; use --preset=prop / --topo-prior on (v,x) CNFs\n");
        return 2;
      }
      if (po.m9_r10_prop || po.r10ab_only) {
        int nd_added = add_m9_r10_derived_deltas(model);
        if (nd_added > 0)
          printf("c m9-r10-prop: added %d derived R10/R11/R12 eliminated delta relations\n", nd_added);
      }
      printf("c model: %s\n", model.describe().c_str());
      if (po.gauss && model.xsys.empty()) {
        printf("c note: --gauss requested but model has 0 Sigma/sigma XOR systems (no-op)\n");
      }
      if (w_elim && model.deltas.empty()) {
        printf("c note: --w-elim requested but model has 0 delta relations (no-op; R<=16 or missing c q_add/q_delta)\n");
      }
      if (model.is_quotient && (elim_e2 || dual_e2 || comp7 || ew_adder || w_elim) &&
          model.deltas.empty() && model.ews.empty()) {
        printf("c note: c quotient_model 1 uses explicit c q_ae / c q_ew / c q_add / c q_delta directives "
               "(Nejati CLI synthesis flags are only active when emitted in the CNF header)\n");
      }
      if (verify) {
        double v0 = wall_seconds();
        std::string rep;
        bool ok = verify_model(cnf, model, rep);
        printf("c %s (%.1f s)\n", rep.c_str(), wall_seconds() - v0);
        if (!ok) { fprintf(stderr, "shaman: the CNF does not imply the SHA-256 model; refusing to propagate\n"); return 2; }
      }
    }
  }

  const RoundProfile prof = resolve_round_profile(rcli, cnf, have_model ? &model : nullptr);
  apply_profile_to_prop_options(prof, rcli, po, plain);
  if (prof.preset != SolverPreset::NONE || rcli.mode != RoundMode::AUTO ||
      rcli.rounds_override >= 0 || rcli.shift_override >= 0 || rcli.kick_bit_override >= 0 ||
      prof.phase_init != PhaseInitMode::OFF) {
    printf("c round-profile: %s\n", prof.summary().c_str());
  }
  std::vector<uint8_t> r40_plain_is_x;
  bool plain_px_ready = true;
  Model plain_kc2_model;
  R3MaxXorProp plain_kc2_xor;
  bool plain_kc2_ready = false;
  if (!have_model && !fiber_requested && prof.preset == SolverPreset::PLAIN &&
      (prof.phase_init == PhaseInitMode::PROTECT_X || prof.phase_init == PhaseInitMode::KC2)) {
    std::string merr;
    if (build_nejati_model(cnf, plain_kc2_model, merr, false, false, false, false, false, false)) {
      if (prof.phase_init == PhaseInitMode::PROTECT_X) {
        r40_plain_is_x.assign((size_t) cnf.nvars + 1u, 0);
        for (size_t v = 1; v < plain_kc2_model.var_pb.size() && v < r40_plain_is_x.size(); v++)
          if (plain_kc2_model.var_pb[v] >= 0 && (plain_kc2_model.var_pb[v] & 3) == 2) r40_plain_is_x[v] = 1;
      } else {
        std::string xerr;
        if (!plain_kc2_xor.load_from_cnf(cnf, xerr))
          printf("c note: plain KC-2 q_xor load skipped (%s)\n", xerr.c_str());
        plain_kc2_ready = true;
      }
    } else {
      plain_px_ready = false;
      printf("c note: --phase-init=%s could not build model (%s); skipping polarity flip\n",
             phase_init_name(prof.phase_init), merr.c_str());
    }
  }

  FiberEngine fiber_eng;
  bool fiber_active = false;
  if (fiber_requested) {
    if (!fiber_eng.init(cnf, fiber_cfg, err)) {
      fprintf(stderr, "shaman: fiber init failed: %s\n", err.c_str());
      return 2;
    }
    fiber_active = true;
    printf("c fiber: loaded plugin '%s' v%s (abi=%u, words=%u, triggers=%u, threads=%d, max_cut_lits=%u, dedup_loaded=%llu, fp=%.16s)\n",
           fiber_eng.plugin_name(), fiber_eng.plugin_version(), SHAMAN_FIBER_ABI_VERSION,
           fiber_eng.n_words(), fiber_eng.n_triggers(), std::max(1, fiber_cfg.threads),
           fiber_cfg.max_cut_lits,
           (unsigned long long) fiber_eng.stats.dedup_loaded.load(std::memory_order_relaxed),
           fiber_eng.run_fingerprint().c_str());
    if (fiber_eng.ledger_fp_mismatches() > 0) {
      printf("c fiber: ledger fingerprint mismatch, ignored %llu row(s)\n",
             (unsigned long long) fiber_eng.ledger_fp_mismatches());
    }
    if (fiber_cfg.run_kat) {
      if (!fiber_eng.run_kat_selftest(err)) {
        fprintf(stderr, "[FIBER-KAT] FAIL: %s\n", err.c_str());
        return 2;
      }
      printf("[FIBER-KAT] PASS plugin=%s words=%u triggers=%u max_cut_lits=%u\n",
             fiber_eng.plugin_name(), fiber_eng.n_words(), fiber_eng.n_triggers(), fiber_cfg.max_cut_lits);
      fflush(stdout);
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
    if (po.ww_v2) ww += " ww-v2";
    if (elim_e2) ww += " elim-e2";
    if (dual_e2) ww += " dual-e2";
    if (comp7) ww += " comp7";
    if (w_elim) ww += " w-elim";
    if (ew_adder) ww += " ew-adder";
    if (po.ew_conflict_only) ww += " ew-conflict-only";
    if (po.ew_bwd_local) ww += " ew-bwd-local";
    if (po.virt_conflict_only) ww += " virt-conflict-only";
    if (po.seismic.etas_restart) ww += " etas-rst=" + std::to_string(po.seismic.etas_restart);
    if (v25_cfg.g3m1) ww += " automod-g3m1";
    if (v25_cfg.sha_carry_phase) ww += " sha-carry-phase";
    if (po.ck.mode) ww += " carry-knife=" + std::to_string(po.ck.mode);
    if (po.sw.mode != SW_NONE) ww += std::string(" bangbang=") + switch_mode_name(po.sw.mode);
    if (po.wf.mode) ww += " wf-mcao=" + std::to_string(po.wf.mode);
    if (unsigned_fg_sym) ww += " unsigned-fg-sym";
    if (po.joint_mc) ww += " joint-mc";
    if (po.joint_delta) ww += " joint-delta";
    if (po.gauss_stride2) ww += " gauss-stride2";
    if (po.m9_r10_prop) ww += " m9-r10-prop";
    if (po.r10ab_only) ww += " r10ab-only";
    if (po.m9_cb_decide) ww += " m9-cb-decide";
    if (po.f1_r12_dfa) ww += " f1-r12-dfa";
    if (po.f1_conflict_only) ww += " f1-conflict-only";
    if (po.dw27_prop) ww += " dw27-prop";
    if (po.dw27_conflict_only) ww += " dw27-conflict-only";
    if (po.r18_dfa) ww += " r18-dfa";
    if (po.r18_conflict_only) ww += " r18-conflict-only";
    if (po.m9_exact_2048) ww += " m9-exact-2048";
    if (po.m9_exact_conflict_only) ww += " m9-exact-conflict-only";
    if (po.wc_prior) ww += std::string(po.wc_v2 ? " wc-v2(k=" : " wc-prior(k=") + std::to_string(po.wc_topk) + ",c=" + std::to_string(po.wc_max_confl) + (po.wc_reeval_confl > 0 ? ",re=" + std::to_string(po.wc_reeval_confl) : "") + (po.wc_neural_phase ? ")" : ",no-phase)");
    if (po.dir != PincerDir::DEFAULT) ww += std::string(" dir=") + pincer_dir_name(po.dir);
    if (po.spectral_sat) ww += " spectral-sat";
    if (po.nnue) {
      char nb[128];
      snprintf(nb, sizeof(nb), " nnue=%s(drop=%.2f,cd=%d,ev=%d,minL=%d%s)",
               nnue_mode_name(po.nnue_mode), (double) po.nnue_surv_drop, po.nnue_cooldown,
               po.nnue_eval_every, po.nnue_min_lvl, po.nnue_ctx ? "" : ",noctx");
      ww += nb;
    }
    if (po.char_profile) ww += " char-profile";
    printf("c propagator: %s%s%s%s%s%s\n", po.propagate ? "" : "observe-only ", po.bitslice ? "bitslice " : "",
           po.chain ? "chain " : "", po.minimize ? "minimize " : "", po.forgettable ? "forgettable" : "permanent-reasons",
           ww.c_str());
  } else
    printf("c propagator: none (plain CaDiCaL %s)\n", CaDiCaL::Solver::version());
  if (threads > 1) printf("c portfolio of %d workers\n", threads);
  fflush(stdout);

  if (!bench_cubes_path.empty()) {
    return run_inprocess_cube_bench(bench_cubes_path, bench_mode, cnf, model, have_model,
                                    po, v25_cfg, diff_phase, need_collision,
                                    lemmas, forced_phases, decide_phases, sets);
  }

  if (!daemon_shm_path.empty()) {
    return run_daemon_shm_worker(daemon_shm_path, daemon_worker_id, daemon_max_learn,
                                 cnf, model, have_model, po, v25_cfg, seed, quiet,
                                 lemmas, forced_phases, decide_phases, sets, cores);
  }

  std::vector<CaDiCaL::ShaVarMeta> vmeta;
  if (have_model && v25_cfg.sha_carry_phase)
    vmeta = build_sha_var_meta(model, cnf.nvars);

  struct Worker {
    int id = 0, res = 0;
    double cpu = 0;
    CaDiCaL::Solver *S = nullptr;
    ShaProp *prop = nullptr;
    FiberPropagator *fiber_prop = nullptr;
    SwitchTracerHandle *sw_tracer = nullptr;
    std::string config;
    std::vector<int> audit;
    std::vector<uint8_t> flip_var;
    LearnedDump learned;
    ShareLearner slearn;
    ShareSource ssource;
    SeismicLearner seis_learn;
    long long conflicts = 0;
    std::vector<std::pair<char, long long>> implied; // --implied: per clause, the answer and its conflicts
  };
  Shared shared;
  std::vector<Worker> workers((size_t) threads);
  std::atomic<int> winner(-1);
  std::atomic<bool> stop(false), bad_option(false);
  std::mutex r3max_err_mu;
  std::string r3max_err_msg;
  const double deadline = tlimit > 0 ? wall_seconds() + tlimit : 0;
  if (fiber_active) fiber_eng.set_external_stop(&g_sig_stop, deadline);
  struct Stop : CaDiCaL::Terminator {
    std::atomic<bool> *flag;
    FiberEngine *fiber = nullptr;
    double end, cpu_end;
    unsigned calls = 0;
    bool terminate() override {
      if (g_sig_stop.load(std::memory_order_relaxed) != 0) return true;
      if (flag->load(std::memory_order_relaxed)) return true;
      if (fiber && fiber->has_win()) return true;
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
    const uint64_t w_seed_u64 = seed + (uint64_t) id;
    const int w_cadical_seed = cadical_seed_from_u64(w_seed_u64);
    S->set("seed", w_cadical_seed);
    // Congruence closure re-finds the same ~11k gate equivalences every round
    // on these encodings (17 rounds, 186k "congruent" for 40k variables on a
    // 26-step instance) and took ~8% of a full solve; off by default.
    S->set("congruence", 0);
    // Diversification of the portfolio: worker 0 runs the plain configuration.
    char cfg[96];
    snprintf(cfg, sizeof cfg, "seed=%d", w_cadical_seed);
    w.config = cfg;
    const bool shifted_portfolio = (threads > 1 && have_model && prof.is_shifted_fuse &&
                                    !rcli.phase_init_explicit && !rcli.kc2_explicit &&
                                    (prof.preset == SolverPreset::PROP ||
                                     prof.preset == SolverPreset::FOCUSED ||
                                     prof.preset == SolverPreset::TURBO));
    if (!shifted_portfolio && id > 0 && share_max < 0) {
      switch (id % 4) {
      case 1: S->set("phase", 0); w.config += " phase=0"; break;
      case 2: S->set("stabilize", 0); w.config += " stabilize=0"; break;
      case 3: S->set("phase", 0); S->set("shuffle", 1); S->set("shufflerandom", 1); w.config += " phase=0 shuffle"; break;
      default: break;
      }
    }
    if (!prof.cadical_opts.empty()) {
      // Preset CaDiCaL bundle (Kissat --plain --phase=0 parity; applied BEFORE user --set overrides).
      for (const auto &kv : prof.cadical_opts)
        if (!S->set(kv.first.c_str(), kv.second)) { bad_option = true; return; }
      w.config += std::string(" preset=") + solver_preset_name(prof.preset);
    }
    if (shifted_portfolio && (id % 4) == 3) {
      S->set("stabilize", 0);
    }
    if (!prof.optional_cadical_opts.empty()) {
      // Optional CaDiCaL patch knobs (silently skipped on unpatched stock CaDiCaL; before user --set).
      for (const auto &kv : prof.optional_cadical_opts)
        (void) S->set(kv.first.c_str(), kv.second);
    }
    for (auto &kv : sets)
      if (!S->set(kv.first.c_str(), kv.second)) { bad_option = true; return; }
    if (!have_model && !fiber_active && learned_path.empty() && prof.preset == SolverPreset::PLAIN &&
        prof.phase_init != PhaseInitMode::OFF &&
        (prof.phase_init == PhaseInitMode::ALL_FLIP ||
         (prof.phase_init == PhaseInitMode::PROTECT_X && plain_px_ready) ||
         (prof.phase_init == PhaseInitMode::KC2 && plain_kc2_ready))) {
      // Physical in-memory literal flip for --preset=plain: exact parity with Kissat on flipped CNFs
      // (zero S->phase()/S->unphase() collapse on untouched vars and single S->solve() call!).
      // Skipped when --learned=F is active so dumped learned clauses keep original literal signs.
      const uint64_t sbase = ((uint64_t) (uint32_t) w_cadical_seed) << 32;
      std::vector<uint8_t> user_forced((size_t) cnf.nvars + 1u, 0);
      std::vector<int8_t> user_forced_i8((size_t) cnf.nvars + 1u, 0);
      for (int l : forced_phases) {
        const int lv = std::abs(l);
        if (lv > 0 && (size_t) lv < user_forced.size()) {
          user_forced[(size_t) lv] = 1;
          user_forced_i8[(size_t) lv] = (l > 0) ? 1 : -1;
        }
      }
      w.flip_var.assign((size_t) cnf.nvars + 1u, 0);
      if (prof.phase_init == PhaseInitMode::KC2) {
        Kc2Adaptive kc_plain;
        Kc2Config kcfg = po.kc2;
        kcfg.mode = Kc2Mode::PHASE;
        kcfg.seed = (uint32_t) w_cadical_seed;
        std::vector<int8_t> init_sg;
        kc_plain.init_root(cnf, plain_kc2_model, nullptr,
                           plain_kc2_xor.active() ? &plain_kc2_xor : nullptr,
                           kcfg, init_sg, &user_forced_i8);
        for (int v = 1; v <= cnf.nvars && (size_t) v < init_sg.size(); v++)
          if (!user_forced[(size_t) v] && init_sg[(size_t) v] > 0)
            w.flip_var[(size_t) v] = 1;
        if (id == 0) printf("c kc2-plain: %s\n", kc_plain.summary().c_str());
      } else {
        for (int v = 1; v <= cnf.nvars; v++) {
          if (user_forced[(size_t) v]) continue;
          if (prof.phase_init == PhaseInitMode::PROTECT_X &&
              (size_t) v < r40_plain_is_x.size() && r40_plain_is_x[(size_t) v]) continue;
          if (r40_splitmix64(sbase ^ (uint64_t) (uint32_t) v) & 1ULL)
            w.flip_var[(size_t) v] = 1;
        }
      }
    }
    auto flip_lit = [&](int l) -> int {
      if (!l || w.flip_var.empty()) return l;
      const int lv = std::abs(l);
      return ((size_t) lv < w.flip_var.size() && w.flip_var[(size_t) lv]) ? -l : l;
    };
    if (have_model && po.sw.mode != SW_NONE) {
      w.sw_tracer = create_switch_tracer(S);
    }
    S->resize(cnf.nvars);
    for (int l : cnf.lits) S->add(flip_lit(l));
    if (prop_d) emit_propositional_d_closure(cnf, *S, id == 0, w.flip_var.empty() ? nullptr : &w.flip_var);
    for (int l : lemmas) S->add(flip_lit(l));
    if (have_model && unsigned_fg_sym) {
      try_emit_unsigned_fg_sym(cnf, model, *S, id == 0);
    }
    if (have_model && diff_phase) {
      for (size_t i = 1; i < model.pb.size(); ++i)
        if (model.pb[i].d > 0) S->phase(-model.pb[i].d);
    }
    if (v25_cfg.any_active()) v25_apply_config(S, v25_cfg, vmeta, cnf.nvars);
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
    st.fiber = fiber_active ? &fiber_eng : nullptr;
    st.end = deadline;
    st.cpu_end = cpu_limit;
    S->connect_terminator(&st);
    std::vector<int> r40_plain_phased;
    if (have_model) {
      PropOptions po_w = po;
      po_w.r40_seed = w_cadical_seed;
      if (shifted_portfolio) {
        switch (id % 4) {
        case 0:
          po_w.r40_v_init_phase = false;
          po_w.r40_all_flip = false;
          po_w.kc2.mode = Kc2Mode::OFF;
          if (!rcli.virt_conflict_only_explicit) po_w.virt_conflict_only = true;
          if (!rcli.ew_conflict_only_explicit) po_w.ew_conflict_only = true;
          w.config += " p=v0+vco";
          break;
        case 1:
          po_w.r40_v_init_phase = false;
          po_w.r40_all_flip = false;
          po_w.kc2.mode = Kc2Mode::PHASE;
          po_w.kc2.preserve_v_zero = true;
          po_w.kc2.seed = (uint32_t) w_cadical_seed;
          if (!rcli.virt_conflict_only_explicit) po_w.virt_conflict_only = false;
          if (!rcli.ew_conflict_only_explicit) po_w.ew_conflict_only = true;
          w.config += " p=kc2(v0)";
          break;
        case 2:
          po_w.r40_v_init_phase = true;
          po_w.r40_all_flip = false;
          po_w.kc2.mode = Kc2Mode::OFF;
          if (!rcli.virt_conflict_only_explicit) po_w.virt_conflict_only = true;
          if (!rcli.ew_conflict_only_explicit) po_w.ew_conflict_only = true;
          w.config += " p=px+vco";
          break;
        case 3:
          po_w.r40_v_init_phase = true;
          po_w.r40_all_flip = true;
          po_w.kc2.mode = Kc2Mode::OFF;
          w.config += " p=flip+foc";
          break;
        }
      }
      w.prop = new ShaProp(S, model, po_w);
      if (diff_phase) {
        for (size_t i = 1; i < model.pb.size(); ++i)
          if (model.pb[i].d > 0) w.prop->record_static_phase(-model.pb[i].d);
      }
      for (int l : forced_phases) w.prop->record_static_phase(l);
      for (int l : decide_phases) w.prop->set_decide_phase(l);
      std::string rerr;
      if (!w.prop->attach_r3max(cnf, verify, rerr)) {
        std::lock_guard<std::mutex> lk(r3max_err_mu);
        if (r3max_err_msg.empty()) r3max_err_msg = rerr;
        bad_option = true;
        return;
      }
      if (id == 0 && po_w.r40_mod_sigma && w.prop->r40_cone_prop().num_mod_sigmas() > 0) {
        printf("c note: trusting %zu c q_mod_sigma header directive(s) (--mod-sigma; not locally verified against CNF clauses)\n",
               w.prop->r40_cone_prop().num_mod_sigmas());
      }
      if (fiber_active) w.prop->attach_fiber(&fiber_eng, id);
      if (w.sw_tracer) w.prop->attach_switch_tracer(w.sw_tracer);
      if (!audit_path.empty()) w.prop->audit = &w.audit;
      if (share_max > 0 || keep_max > 0) w.prop->import = &w.ssource;
      if (po.seismic.needs_learner() || po_w.kc2.mode != Kc2Mode::OFF) {
        if (share_max > 0 || keep_max > 0) {
          w.slearn.seis_prop = w.prop;
        } else if (!learned_path.empty()) {
          w.learned.seis_prop = w.prop;
        } else {
          w.seis_learn.prop = w.prop;
          S->connect_learner(&w.seis_learn);
        }
      }
    } else if (fiber_active) {
      w.fiber_prop = new FiberPropagator(&fiber_eng, id);
      S->connect_external_propagator(w.fiber_prop);
      w.fiber_prop->register_observed(S);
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
          if (S->fixed(flip_lit(implied[k])) > 0) what = 'r';
        if (what != 'r') {
          for (size_t k = at; k < end; k++) S->assume(-flip_lit(implied[k]));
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
      for (int l : assumptions) S->assume(flip_lit(l));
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
  if (fiber_active && fiber_eng.has_tier2()) fiber_eng.start_workers();
  double s0 = wall_seconds();
  if (threads == 1)
    body(0);
  else {
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; t++) pool.emplace_back(body, t);
    for (auto &t : pool) t.join();
  }
  double solve_wall = wall_seconds() - s0;
  if (bad_option) {
    if (fiber_active) fiber_eng.stop_workers();
    if (!r3max_err_msg.empty())
      fprintf(stderr, "shaman: r3max init/verification failed: %s\n", r3max_err_msg.c_str());
    else
      fprintf(stderr, "shaman: bad CaDiCaL option\n");
    return 2;
  }
  int win = winner.load();
  double total_cpu = 0;
  for (auto &w : workers) total_cpu += w.cpu;
  Worker &W = workers[(size_t) (win < 0 ? 0 : win)];
  CaDiCaL::Solver &S = *W.S;
  int res = W.res;
  const int got_sig = g_sig_stop.load(std::memory_order_relaxed);
  if (fiber_active) {
    // Soundness rule (P0-1 / P1-2): drain Tier-2 up to deadline/signal, and NEVER emit
    // s UNSATISFIABLE (rc 20) unless all injected clauses were exact sound proofs
    // (run_is_clean()) or the user explicitly opted into --fiber-trust-plugin with no hard blocker.
    if (got_sig != 0) {
      printf("c interrupted by signal %d\n", got_sig);
      fiber_eng.cancel_all();
      fiber_eng.stop_workers();
      res = 0;
    } else if (res == 20) {
      fiber_eng.drain_workers(deadline);
      if (fiber_eng.has_win()) {
        res = 10;
      } else if (fiber_eng.has_hard_unsat_blocker() ||
                 (!fiber_eng.run_is_clean() && !fiber_cfg.trust_plugin)) {
        const auto &ft = fiber_eng.taint;
        printf("c fiber: downgraded UNSAT->UNKNOWN (unverified_cuts=%llu kicks=%llu ledger_skips=%llu "
               "incomplete=%llu faults=%llu qdrop=%llu cancelled=%llu io_err=%llu)\n",
               (unsigned long long) ft.unverified_cuts.load(),
               (unsigned long long) ft.kicks.load(),
               (unsigned long long) ft.ledger_skips.load(),
               (unsigned long long) ft.incomplete_scans.load(),
               (unsigned long long) ft.plugin_faults.load(),
               (unsigned long long) fiber_eng.stats.tier2_dropped_queue_full.load(),
               (unsigned long long) ft.cancelled_jobs.load(),
               (unsigned long long) ft.ledger_io_errors.load());
        res = 0;
      } else if (!fiber_eng.run_is_clean() && fiber_cfg.trust_plugin) {
        const auto &ft = fiber_eng.taint;
        printf("c fiber: UNSAT is MODULO PLUGIN (unverified_cuts=%llu kicks=%llu ledger_skips=%llu)\n",
               (unsigned long long) ft.unverified_cuts.load(),
               (unsigned long long) ft.kicks.load(),
               (unsigned long long) ft.ledger_skips.load());
      }
    } else {
      fiber_eng.stop_workers();
      if (fiber_eng.has_win()) res = 10;
    }
    fiber_eng.stop_workers();
  } else if (got_sig != 0 && res == 0) {
    printf("c interrupted by signal %d\n", got_sig);
  }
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
  if (fiber_active) {
    const auto &fs = fiber_eng.stats;
    const auto &ft = fiber_eng.taint;
    printf("c fiber stats: t0=%llu(cuts=%llu) t1=%llu(win=%llu,unsat=%llu,promote=%llu,drop=%llu) "
           "t2=%llu/%llu(win=%llu,cuts=%llu,qdrop=%llu) alg_cuts=%llu kicks=%llu rej_inv=%llu rej_big=%llu "
           "dedup_hits=%llu dedup_loaded=%llu ledger_rows=%llu async_emitted=%llu "
           "faults=%llu incomplete=%llu cancelled=%llu io_err=%llu\n",
           (unsigned long long) fs.tier0_calls.load(), (unsigned long long) fs.tier0_cuts.load(),
           (unsigned long long) fs.tier1_calls.load(), (unsigned long long) fs.tier1_wins.load(),
           (unsigned long long) fs.tier1_unsat_cuts.load(), (unsigned long long) fs.tier1_promotes.load(),
           (unsigned long long) fs.tier1_drops.load(),
           (unsigned long long) fs.tier2_completed.load(), (unsigned long long) fs.tier2_enqueued.load(),
           (unsigned long long) fs.tier2_wins.load(), (unsigned long long) fs.tier2_cuts.load(),
           (unsigned long long) fs.tier2_dropped_queue_full.load(),
           (unsigned long long) fs.algebraic_cuts_accepted.load(),
           (unsigned long long) fs.diversity_kicks_accepted.load(),
           (unsigned long long) fs.cuts_rejected_invalid.load(),
           (unsigned long long) fs.cuts_rejected_oversize.load(),
           (unsigned long long) fs.dedup_hits.load(),
           (unsigned long long) fs.dedup_loaded.load(),
           (unsigned long long) fs.survivors_written.load(),
           (unsigned long long) fs.async_cuts_emitted.load(),
           (unsigned long long) ft.plugin_faults.load(),
           (unsigned long long) ft.incomplete_scans.load(),
           (unsigned long long) ft.cancelled_jobs.load(),
           (unsigned long long) ft.ledger_io_errors.load());
  }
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
    if (!model.deltas.empty())
      printf("c delta: evals %llu implied %llu (elim-e2 %llu, dual-e2 %llu, comp7 %llu, w-elim %llu) conflicts %llu (elim-e2 %llu, dual-e2 %llu, comp7 %llu, w-elim %llu)\n",
             (unsigned long long) st.delta_evals, (unsigned long long) st.props_delta,
             (unsigned long long) st.props_elim_e2, (unsigned long long) st.props_dual_e2,
             (unsigned long long) st.props_comp7, (unsigned long long) st.props_w_elim,
             (unsigned long long) st.confl_delta, (unsigned long long) st.confl_elim_e2,
             (unsigned long long) st.confl_dual_e2, (unsigned long long) st.confl_comp7,
             (unsigned long long) st.confl_w_elim);
    if (po.use_ew && !model.ews.empty())
      printf("c ew-adder: evals %llu implied %llu conflicts %llu\n",
             (unsigned long long) st.ew_evals, (unsigned long long) st.props_ew,
             (unsigned long long) st.confl_ew);
    if (W.prop->r3max_xor_prop().active()) {
      const auto &xs = W.prop->r3max_xor_prop().stats();
      printf("c r3max-xor: rows=%llu active=%llu blocks=%llu w2(p=%llu,c=%llu) ge(runs=%llu,p=%llu,c=%llu) reasons=%llu\n",
             (unsigned long long) xs.rows_orig, (unsigned long long) xs.rows_active,
             (unsigned long long) xs.blocks, (unsigned long long) xs.w2_props,
             (unsigned long long) xs.w2_confl, (unsigned long long) xs.ge_runs,
             (unsigned long long) xs.ge_props, (unsigned long long) xs.ge_confl,
             (unsigned long long) xs.reasons_built);
    }
    if (W.prop->r40_cone_prop().active()) {
      const auto &cs = W.prop->r40_cone_prop().stats();
      printf("c r40-cone: sh=%d b=%d evals=%llu cone(p=%llu,c=%llu,g1=%llu,g2=%llu,g3=%llu) dual(e=%llu,p=%llu,c=%llu)",
             W.prop->r40_cone_prop().config().sh, W.prop->r40_cone_prop().config().b,
             (unsigned long long) cs.evals, (unsigned long long) cs.cone_props,
             (unsigned long long) cs.cone_confl, (unsigned long long) cs.gate1_props,
             (unsigned long long) cs.gate2_props, (unsigned long long) cs.gate3_props,
             (unsigned long long) cs.dual_evals, (unsigned long long) cs.dual_props,
             (unsigned long long) cs.dual_confl);
      if (W.prop->r40_cone_prop().num_mod_sigmas() > 0)
        printf(" ms(n=%zu,e=%llu,p=%llu,c=%llu)",
               W.prop->r40_cone_prop().num_mod_sigmas(),
               (unsigned long long) cs.mod_sigma_evals,
               (unsigned long long) cs.mod_sigma_props,
               (unsigned long long) cs.mod_sigma_confl);
      printf(" reasons=%llu\n", (unsigned long long) cs.reasons_built);
    }
    if (W.prop->topo_prior_ref().stats().entries_loaded > 0) {
      const auto &ts = W.prop->topo_prior_ref().stats();
      printf("c topo-prior: entries=%llu phases=%llu decisions=%llu (kc9=%llu,cbe8=%llu)\n",
             (unsigned long long) ts.entries_loaded, (unsigned long long) ts.phases_applied,
             (unsigned long long) ts.decisions, (unsigned long long) ts.kc9_loaded,
             (unsigned long long) ts.cbe8_loaded);
    }
    if (W.prop->kc2_ref().active()) {
      printf("c kc2: %s\n", W.prop->kc2_ref().summary().c_str());
      const int px_rel = W.prop->kc2_ref().config().px_release_confl;
      if (px_rel > 0)
        printf("c kc2-px-release: target=%d locked=%zu released=%d confl=%lld\n",
               px_rel, W.prop->r40_px_locked_count(),
               W.prop->r40_px_released_confl() >= 0 ? 1 : 0,
               (long long) W.prop->r40_px_released_confl());
    }
    if (po.keep_short_reasons > 0)
      printf("c short-reasons-kept: %llu (<= %d lits)\n",
             (unsigned long long) st.short_reasons_kept, po.keep_short_reasons);
    if (v25_cfg.any_active()) {
      const auto v25s = v25_read_stats(S);
      printf("c automod-v25(g3m1=%d,phase=%d): restarts=%llu partial=%llu forced=%llu suppressed=%llu phase_ov=%llu\n",
             v25_cfg.g3m1 ? 1 : 0, v25_cfg.sha_carry_phase ? 1 : 0,
             (unsigned long long) v25s.restarts_total,
             (unsigned long long) v25s.partial_restarts,
             (unsigned long long) v25s.restarts_forced,
             (unsigned long long) v25s.restarts_suppressed,
             (unsigned long long) v25s.phase_overrides);
    }
    if (po.seismic.active()) {
      const auto &se = st.seismic;
      printf("c seismic(c=%d,ch=%d,rtm=%d,ck=%d,etas=%d): calls %llu tr %llu x_sh %llu (can %llu) x_lb %llu (stk %llu) "
             "x_sv %llu ch_sh %llu ch_tr %llu fresnel %llu hypodd %llu (cxl %llu) bsw %llu erst %llu sw %llu pw %llu "
             "max_etas %.3f max_sl %.3f ema_dpc %.2f time %.3f ms\n",
             po.seismic.coulomb_mode, po.seismic.ch_mode, po.seismic.rtm_mode, po.seismic.cdack_mode, po.seismic.etas_restart,
             (unsigned long long) se.calls, (unsigned long long) se.tr_backprops,
             (unsigned long long) se.dec_x_shadow, (unsigned long long) se.antiphase_cancels,
             (unsigned long long) se.dec_x_lobe, (unsigned long long) se.constructive_stacks,
             (unsigned long long) se.dec_x_saved, (unsigned long long) se.dec_ch_shutter,
             (unsigned long long) se.dec_ch_transmit, (unsigned long long) se.rtm_fresnel_decs,
             (unsigned long long) se.hypodd_relocations, (unsigned long long) se.hypodd_shared_canceled,
             (unsigned long long) se.bistable_switches, (unsigned long long) se.etas_restarts,
             (unsigned long long) se.s_wave_confls, (unsigned long long) se.p_wave_confls,
             se.max_n_etas, se.max_sta_lta, se.last_ema_dpc, 1e3 * (double) se.ticks_seismic / tps);
      W.prop->seismic_dump_diagnostics();
    }
    if (po.ck.mode > 0) {
      printf("c carry-knife=%d: calls %llu xsign_decs %llu reason_bumps %llu time %.3f ms\n",
             po.ck.mode, (unsigned long long) st.ck.calls,
             (unsigned long long) st.ck.xsign_decs,
             (unsigned long long) st.ck.reason_bumps,
             1e3 * (double) st.ck.ticks / tps);
    }
    if (po.sw.mode != SW_NONE) {
      printf("c bangbang=%s(E=%d,K=%d,tel=%d): switches %llu stag_snaps %llu decs %llu hub_boosts %llu phase_shocks %llu time %.3f ms\n",
             switch_mode_name(po.sw.mode), po.sw.epoch, po.sw.stag_k, po.sw.telemetry ? 1 : 0,
             (unsigned long long) st.sw.switches, (unsigned long long) st.sw.stagnation_snaps,
             (unsigned long long) st.sw.decisions_made, (unsigned long long) st.sw.hub_boosts,
             (unsigned long long) st.sw.phase_shocks, 1e3 * (double) st.sw.ticks_switch / tps);
    }
    if (po.joint_mc)
      printf("c joint-mc: evals %llu checks %llu implied %llu conflicts %llu\n",
             (unsigned long long) st.joint_evals, (unsigned long long) st.joint_checks,
             (unsigned long long) st.props_joint, (unsigned long long) st.confl_joint);
    if (po.joint_delta)
      printf("c joint-delta: evals %llu implied %llu conflicts %llu time %.3f ms (checks %llu)\n",
             (unsigned long long) st.joint_delta_evals,
             (unsigned long long) st.props_joint_delta, (unsigned long long) st.confl_joint_delta,
             1e3 * (double) st.ticks_joint_delta / tps,
             (unsigned long long) st.joint_delta_checks);
    if (po.gauss_stride2)
      printf("c gauss-stride2: runs %llu implied %llu conflicts %llu\n",
             (unsigned long long) st.s2_runs, (unsigned long long) st.s2_implied,
             (unsigned long long) st.s2_confl);
    if (po.m9_r10_prop)
      printf("c m9-r10-prop: evals %llu implied %llu conflicts %llu (r10a %llu r10ab %llu ma9 %llu r13 %llu) time %.3f ms\n",
             (unsigned long long) st.m9r10_evals, (unsigned long long) st.m9r10_props,
             (unsigned long long) st.m9r10_confl,
             (unsigned long long) st.m9r10_r10a_kills, (unsigned long long) st.m9r10_r10ab_kills,
             (unsigned long long) st.m9r10_ma9_kills, (unsigned long long) st.m9r10_r13_kills,
             1e3 * (double) st.m9r10_ticks / tps);
    if (po.m9_cb_decide)
      printf("c m9-cb-decide: decisions %llu (e9l %llu me9 %llu) time %.3f ms\n",
             (unsigned long long) st.m9_cb_decisions, (unsigned long long) st.m9_cb_e9l_dec,
             (unsigned long long) st.m9_cb_me9_dec, 1e3 * (double) st.m9_cb_ticks / tps);
    if (po.f1_r12_dfa)
      printf("c f1-r12-dfa: evals %llu implied %llu conflicts %llu time %.3f ms\n",
             (unsigned long long) st.f1_evals, (unsigned long long) st.f1_props,
             (unsigned long long) st.f1_confl, 1e3 * (double) st.f1_ticks / tps);
    if (po.dw27_prop)
      printf("c dw27-prop: evals %llu implied %llu conflicts %llu time %.3f ms\n",
             (unsigned long long) st.dw27_evals, (unsigned long long) st.dw27_props,
             (unsigned long long) st.dw27_confl, 1e3 * (double) st.dw27_ticks / tps);
    if (po.r18_dfa)
      printf("c r18-dfa: evals %llu implied %llu conflicts %llu time %.3f ms\n",
             (unsigned long long) st.r18_evals, (unsigned long long) st.r18_props,
             (unsigned long long) st.r18_confl, 1e3 * (double) st.r18_ticks / tps);
    if (po.m9_exact_2048)
      printf("c m9-exact-2048: evals %llu implied %llu conflicts %llu time %.3f ms\n",
             (unsigned long long) st.m9ex_evals, (unsigned long long) st.m9ex_props,
             (unsigned long long) st.m9ex_confl, 1e3 * (double) st.m9ex_ticks / tps);
    if (po.wc_prior)
      printf("c %s: evals %llu decisions %llu time %.3f ms (%.2f us/eval, cut=%d..%d)\n",
             po.wc_v2 ? "wc-v2" : "wc-prior",
             (unsigned long long) st.wc_evals, (unsigned long long) st.wc_decisions,
             1e3 * (double) st.ticks_wc / tps,
             st.wc_evals ? 1e6 * (double) st.ticks_wc / tps / (double) st.wc_evals : 0.0,
             W.prop->resolved_cut_lo(), W.prop->resolved_cut_hi());
    if (po.dir != PincerDir::DEFAULT)
      printf("c dir=%s: win=[%d..%d] cut=[%d..%d] dir_decisions %llu\n",
             pincer_dir_name(po.dir), W.prop->resolved_first_step(), W.prop->resolved_last_step(),
             W.prop->resolved_cut_lo(), W.prop->resolved_cut_hi(), (unsigned long long) st.dir_decisions);
    if (po.spectral_sat)
      printf("c spectral-sat: evals %llu phases %llu time %.3f ms (cut=%d..%d)\n",
             (unsigned long long) st.spectral_evals, (unsigned long long) st.spectral_phases,
             1e3 * (double) st.ticks_spectral / tps, W.prop->resolved_cut_lo(), W.prop->resolved_cut_hi());
    if (po.nnue) {
      const double ev_n = st.nnue_evals ? (double) st.nnue_evals : 1.0;
      const double upd_ms = 1e3 * (double) st.ticks_nnue_update / tps;
      const double ev_ms = 1e3 * (double) st.ticks_nnue_eval / tps;
      printf("c nnue-cf(%s,%s): updates %llu (%.2f ms) evals %llu (%.2f ms, %.1f ns/eval) restarts %llu live_hits %llu selfchecks %llu | surv root=%.3f mean=%.3f [%.3f..%.3f] dead=%.3f spine=%.3f\n",
             nnue_mode_name(po.nnue_mode), sha_nnue::ShaNnue<>::backend_name(),
             (unsigned long long) st.nnue_updates, upd_ms,
             (unsigned long long) st.nnue_evals, ev_ms,
             st.nnue_evals ? 1e9 * (double) st.ticks_nnue_eval / tps / (double) st.nnue_evals : 0.0,
             (unsigned long long) st.nnue_restarts,
             (unsigned long long) st.nnue_live_hits,
             (unsigned long long) st.nnue_selfchecks,
             st.nnue_root_surv,
             st.nnue_evals ? st.nnue_sum_surv / ev_n : 0.0,
             st.nnue_evals ? st.nnue_min_surv : 0.0,
             st.nnue_evals ? st.nnue_max_surv : 0.0,
             st.nnue_evals ? st.nnue_sum_dead / ev_n : 0.0,
             st.nnue_evals ? st.nnue_sum_spine / ev_n : 0.0);
    }
    if (po.pincer_any())
      printf("c pincer: bits=%d mode=%s boost=%.1f round=%d polar=%s(%s) dec=%llu (lo=%llu hi=%llu mid=%llu | outer_r=%llu mid_r=%llu) polar_vars=%llu (0=%llu 1=%llu ch_sev=%llu rel=%llu) time %.3f ms (win=%d..%d cut=%d..%d)\n",
             po.pincer_bits, pincer_mode_name(po.pincer_mode), (double) po.pincer_boost,
             po.pincer_round ? 1 : 0, polar_phase_name(po.polar_phase), polar_scope_name(po.polar_scope),
             (unsigned long long) st.pincer_decisions,
             (unsigned long long) st.pincer_polar_low_dec,
             (unsigned long long) st.pincer_polar_high_dec,
             (unsigned long long) st.pincer_middle_dec,
             (unsigned long long) st.pincer_round_outer_dec,
             (unsigned long long) st.pincer_round_mid_dec,
             (unsigned long long) st.polar_phase_vars,
             (unsigned long long) st.polar_phase_zeros,
             (unsigned long long) st.polar_phase_ones,
             (unsigned long long) st.polar_phase_ch_severs,
             (unsigned long long) st.polar_phase_released,
             1e3 * (double) st.ticks_pincer / tps,
             W.prop->resolved_first_step(), W.prop->resolved_last_step(),
             W.prop->resolved_cut_lo(), W.prop->resolved_cut_hi());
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
    if (fiber_active && !fiber_eng.has_win()) {
      // Solver exited cb_check_found_model early (deadline, signal, or empty-model fault)
      // without plugin SAT_WIN approval -> never falsely emit s SATISFIABLE.
      printf("c fiber: solver exited without plugin approval (interrupted or fault); downgrading to UNKNOWN\n");
      printf("s UNKNOWN\n");
      rc = 0;
    } else if (fiber_active && fiber_eng.has_win() && fiber_eng.win_source() == "tier2") {
      long bad_trunk = 0;
      size_t checked_trunk = 0;
      std::vector<int32_t> trunk_lits;
      bool trunk_ok = fiber_eng.verify_win_trunk_clauses(cnf, bad_trunk, checked_trunk, trunk_lits);
      if (!trunk_ok) {
        printf("c fiber: Tier-2 claim rejected (%ld of %zu trunk-only CNF clauses falsified)\n",
               bad_trunk, checked_trunk);
        printf("s UNKNOWN\n");
        rc = 0;
      } else {
        printf("c fiber-claim: source=tier2 plugin=%s trunk_clauses=%zu/VERIFIED\n",
               fiber_eng.plugin_name(), checked_trunk);
        printf("c fiber-win: source=tier2 trunk_hash64=0x%016llx witness=%s\n",
               (unsigned long long) fiber_eng.win_trunk_hash64(),
               fiber_eng.win_witness_json().c_str());
        printf("s SATISFIABLE\n");
        if (print_model) {
          printf("v");
          for (int32_t l : trunk_lits) printf(" %d", l);
          printf(" 0\n");
        }
        rc = 10;
      }
    } else {
      // P3-8: For multi-thread Tier-1 wins, read the model from the exact winning solver worker.
      Worker *W_sat = &W;
      if (fiber_active && fiber_eng.has_win() && fiber_eng.win_source() == "tier1") {
        int ww = fiber_eng.win_worker_id();
        if (ww >= 0 && ww < threads && workers[(size_t) ww].res == 10) {
          W_sat = &workers[(size_t) ww];
        } else if (W.res != 10) {
          W_sat = nullptr;
        }
      }
      if (!W_sat) {
        long bad_trunk = 0;
        size_t checked_trunk = 0;
        std::vector<int32_t> trunk_lits;
        bool trunk_ok = fiber_eng.verify_win_trunk_clauses(cnf, bad_trunk, checked_trunk, trunk_lits);
        if (!trunk_ok || have_model) {
          printf("c fiber: Tier-1 winning worker model unavailable for full verification; downgrading to UNKNOWN\n");
          printf("s UNKNOWN\n");
          rc = 0;
        } else {
          printf("c fiber-win: source=tier1 trunk_hash64=0x%016llx witness=%s\n",
                 (unsigned long long) fiber_eng.win_trunk_hash64(),
                 fiber_eng.win_witness_json().c_str());
          printf("s SATISFIABLE\n");
          if (print_model) {
            printf("v");
            for (int32_t l : trunk_lits) printf(" %d", l);
            printf(" 0\n");
          }
          rc = 10;
        }
      } else {
        CaDiCaL::Solver &S_sat = *W_sat->S;
        const std::vector<uint8_t> *fv_ptr = W_sat->flip_var.empty() ? nullptr : &W_sat->flip_var;
        // Never claim SAT for an assignment that falsifies an input clause.
        long bad = falsified_clauses(S_sat, cnf, fv_ptr);
        printf("c model check: %s\n", bad ? (std::to_string(bad) + " input clauses FALSIFIED").c_str()
                                         : "every input clause satisfied");
        bool good = bad == 0;
        if (good && have_model) good = replay(S_sat, model, need_collision);
        if (fiber_active && fiber_eng.has_win()) {
          printf("c fiber-win: source=%s trunk_hash64=0x%016llx witness=%s\n",
                 fiber_eng.win_source().c_str(),
                 (unsigned long long) fiber_eng.win_trunk_hash64(),
                 fiber_eng.win_witness_json().c_str());
        }
        printf(bad ? "s UNKNOWN\n" : "s SATISFIABLE\n");
        if (have_model && !bad)
          printf("c %s check: %s\n", need_collision ? "collision" : "replay", good ? "VERIFIED" : "FAILED");
        if (print_model) {
          printf("v");
          for (int v = 1; v <= cnf.nvars; v++) {
            int lv = S_sat.val(v) > 0 ? v : -v;
            if (fv_ptr && (size_t) v < fv_ptr->size() && (*fv_ptr)[(size_t) v]) lv = -lv;
            printf(" %d", lv);
          }
          printf(" 0\n");
        }
        rc = good ? 10 : 1;
      }
    }
  } else if (res == 20) {
    if (!assumptions.empty()) {
      // The subset of the assumptions CaDiCaL used to refute them (not
      // necessarily minimal).  Empty: the formula is UNSAT on its own.
      std::vector<int> core;
      for (int l : assumptions) {
        const int lv = std::abs(l);
        const int fl = (!W.flip_var.empty() && (size_t) lv < W.flip_var.size() && W.flip_var[(size_t) lv]) ? -l : l;
        if (S.failed(fl)) core.push_back(l);
      }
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
    if (w.fiber_prop) { w.S->disconnect_external_propagator(); delete w.fiber_prop; }
    if (w.sw_tracer) destroy_switch_tracer(w.S, w.sw_tracer);
    delete w.S;
  }
  if (fiber_active) fiber_eng.shutdown();
  return rc;
}
