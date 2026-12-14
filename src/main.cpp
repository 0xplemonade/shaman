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
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <string>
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
  if (M.is_quotient) {
    printf("c quotient model: skipping Nejati replay (verify externally against your SHA-256 spec)\n");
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
    else prop->seismic_on_learn(cur);
  }
};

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
    if (seis_prop) seis_prop->seismic_on_learn(cur);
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
         "  --ww-v2            upgraded word-wise decision engine (no 10-var cap, bit-31 'x', nopen=1..5;\n"
         "                     defaults to --ww-decide=4 if --ww-decide not explicitly set)\n"
         "  --elim-e2          Lean-4 2-step E-eliminated 8-word signed-delta relation (steps i and i+4)\n"
         "  --dual-e2          2-step dual-E-eliminated 10-word A signed-delta relation (all +-1 coeffs)\n"
         "  --comp7            Lean-4 7-word direct A signed-delta relation (eliminating T and K)\n"
         "  --w-elim           Lean-4 W-schedule 5-word and 2-step 8-word delta eliminators\n"
         "  --joint-mc         Lean-4 joint (Maj+Sigma0 -> A/V) and (Ch+Sigma1 -> T) bit-column coupling\n"
         "  --gauss-stride2    Lean-4 O(1) GF(2) s1 stride-2 & cross-step s0 linear chain propagation\n"
         "  --dir=MODE         Pincer-MITM directional ordering: default, top, bottom, middle_out, pincer_in,\n"
         "                     entropy_pincer, vertical_lsb, wordwise_pincer (defaults to --ww-decide=4 if unset)\n"
         "  --first-step=S     override active window start step for --dir / --spectral-sat / pincer heuristics\n"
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
         "  --pincer-round     Variant 3: Outward-In Round Pincer (head + tail outer anchors first)\n"
         "  --pincer-round-vals with --pincer-round: also anchor outer head/tail f values when outer d are pinned\n"
         "  --pincer-combo     Variant 4: Combined Multi-Directional Pincer (Pincer-Bit + Polar-Phase + Pincer-Round)\n"
         "  --ew-adder         exact O(1) 6-operand virtual EW adder (eliminates hidden T1[t])\n"
         "  --seismic-etas-restart=N  STA/LTA + 3-mode Markovian ETAS/Omori-Utsu surgical restart (0=off, 1=surgical, 2=full)\n"
         "  --seismic-coulomb=M       seismic Coulomb phase steering: off, anti, constructive, adaptive\n"
         "  --seismic-rtm=N           Claerbout RTM + hypoDD relocation (0..2)\n"
         "  --seismic-cdack=N         1-2 hop CDACK causal DAG backprojection (0..1)\n"
         "  --seismic-ch=N            Ch steering policy (0=auto, 1=quiet, 2=off)\n"
         "  --carry-knife=N    CDACK Carry-Knife dynamic-'x' heuristic (0=off, 5=CDACK fast closure)\n"
         "  --wavefront-mcao=N MCAO + Fink time-reversal wavefront energy steering (0=off, 1..2)\n"
         "  --bangbang=M       Polarized Bang-Bang switching (none|cycle|stagnation|bimodal|uniform; default E=512, K=256)\n"
         "  --bangbang-epoch=E epoch length for --bangbang=cycle|bimodal (default 512)\n"
         "  --bangbang-stag-k=K stagnation trigger K for --bangbang=stagnation (default 256)\n"
         "  --bangbang-telemetry enable 1-UIP clause-transfer telemetry (default OFF -> <0.9%% overhead)\n"
         "  --unsigned-fg-sym  strictly verified (f<->g) SR symmetry breaker (auto-skipped on signed CNFs!)\n"
         "  --diff-phase       force static initial S->phase(-pb.d) on all difference vars\n"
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
  bool elim_e2 = false, dual_e2 = false, comp7 = false, ew_adder = false, w_elim = false, unsigned_fg_sym = false, diff_phase = false;
  bool ww_explicit = false;
  bool pincer_bits_explicit = false, polar_phase_explicit = false;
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
    else if (a == "--gauss-stride2") po.gauss_stride2 = true;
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
    else if (a == "--unsigned-fg-sym") unsigned_fg_sym = true;
    else if (a == "--diff-phase") diff_phase = true;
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
  if (po.ww_v2 && !ww_explicit) po.ww = 4;
  if (po.pincer_combo) {
    if (!pincer_bits_explicit) po.pincer_bits = 8;
    if (!polar_phase_explicit) po.polar_phase = PolarPhaseMode::ALL0;
    po.pincer_round = true;
  }
  if (po.dir != PincerDir::DEFAULT && !ww_explicit && po.ww == 0 && po.decide == 0 && po.dir_guide == 0)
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

  double w0 = wall_seconds();
  Cnf cnf;
  std::string err;
  if (!cnf.load(path, err)) { fprintf(stderr, "shaman: %s\n", err.c_str()); return 2; }
  printf("c shaman: %s: %d variables, %zu clauses (%.1f s)\n", path.c_str(), cnf.nvars, cnf.nclauses(), wall_seconds() - w0);

  Model model;
  bool have_model = false;
  if (!plain) {
    if (!build_nejati_model(cnf, model, err, ae_relation, elim_e2, comp7, ew_adder, w_elim, dual_e2)) {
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
    if (po.ww_v2) ww += " ww-v2";
    if (elim_e2) ww += " elim-e2";
    if (dual_e2) ww += " dual-e2";
    if (comp7) ww += " comp7";
    if (w_elim) ww += " w-elim";
    if (ew_adder) ww += " ew-adder";
    if (po.seismic.etas_restart) ww += " etas-rst=" + std::to_string(po.seismic.etas_restart);
    if (po.ck.mode) ww += " carry-knife=" + std::to_string(po.ck.mode);
    if (po.sw.mode != SW_NONE) ww += std::string(" bangbang=") + switch_mode_name(po.sw.mode);
    if (po.wf.mode) ww += " wf-mcao=" + std::to_string(po.wf.mode);
    if (unsigned_fg_sym) ww += " unsigned-fg-sym";
    if (po.joint_mc) ww += " joint-mc";
    if (po.gauss_stride2) ww += " gauss-stride2";
    if (po.dir != PincerDir::DEFAULT) ww += std::string(" dir=") + pincer_dir_name(po.dir);
    if (po.spectral_sat) ww += " spectral-sat";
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
    SwitchTracerHandle *sw_tracer = nullptr;
    std::string config;
    std::vector<int> audit;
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
    if (have_model && po.sw.mode != SW_NONE) {
      w.sw_tracer = create_switch_tracer(S);
    }
    S->resize(cnf.nvars);
    for (int l : cnf.lits) S->add(l);
    for (int l : lemmas) S->add(l);
    if (have_model && unsigned_fg_sym) {
      try_emit_unsigned_fg_sym(cnf, model, *S, id == 0);
    }
    if (have_model && diff_phase) {
      for (size_t i = 1; i < model.pb.size(); ++i)
        if (model.pb[i].d > 0) S->phase(-model.pb[i].d);
    }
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
      if (w.sw_tracer) w.prop->attach_switch_tracer(w.sw_tracer);
      if (!audit_path.empty()) w.prop->audit = &w.audit;
      if (share_max > 0 || keep_max > 0) w.prop->import = &w.ssource;
      if (po.seismic.needs_learner()) {
        if (share_max > 0 || keep_max > 0) {
          w.slearn.seis_prop = w.prop;
        } else if (learned_path.empty()) {
          w.seis_learn.prop = w.prop;
          S->connect_learner(&w.seis_learn);
        }
      }
      if (diff_phase) {
        for (size_t i = 1; i < model.pb.size(); ++i)
          if (model.pb[i].d > 0) w.prop->record_static_phase(-model.pb[i].d);
      }
      for (int l : forced_phases) w.prop->record_static_phase(l);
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
    if (!model.deltas.empty())
      printf("c delta: evals %llu implied %llu (elim-e2 %llu, dual-e2 %llu, comp7 %llu, w-elim %llu) conflicts %llu (elim-e2 %llu, dual-e2 %llu, comp7 %llu, w-elim %llu)\n",
             (unsigned long long) st.delta_evals, (unsigned long long) st.props_delta,
             (unsigned long long) st.props_elim_e2, (unsigned long long) st.props_dual_e2,
             (unsigned long long) st.props_comp7, (unsigned long long) st.props_w_elim,
             (unsigned long long) st.confl_delta, (unsigned long long) st.confl_elim_e2,
             (unsigned long long) st.confl_dual_e2, (unsigned long long) st.confl_comp7,
             (unsigned long long) st.confl_w_elim);
    if (!model.ews.empty())
      printf("c ew-adder: evals %llu implied %llu conflicts %llu\n",
             (unsigned long long) st.ew_evals, (unsigned long long) st.props_ew,
             (unsigned long long) st.confl_ew);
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
    if (po.gauss_stride2)
      printf("c gauss-stride2: runs %llu implied %llu conflicts %llu\n",
             (unsigned long long) st.s2_runs, (unsigned long long) st.s2_implied,
             (unsigned long long) st.s2_confl);
    if (po.dir != PincerDir::DEFAULT)
      printf("c dir=%s: win=[%d..%d] cut=[%d..%d] dir_decisions %llu\n",
             pincer_dir_name(po.dir), W.prop->resolved_first_step(), W.prop->resolved_last_step(),
             W.prop->resolved_cut_lo(), W.prop->resolved_cut_hi(), (unsigned long long) st.dir_decisions);
    if (po.spectral_sat)
      printf("c spectral-sat: evals %llu phases %llu time %.3f ms (cut=%d..%d)\n",
             (unsigned long long) st.spectral_evals, (unsigned long long) st.spectral_phases,
             1e3 * (double) st.ticks_spectral / tps, W.prop->resolved_cut_lo(), W.prop->resolved_cut_hi());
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
    if (w.sw_tracer) destroy_switch_tracer(w.S, w.sw_tracer);
    delete w.S;
  }
  return rc;
}
