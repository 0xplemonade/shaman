// blake3_shaman.cpp -- Custom CaDiCaL 3.1.0 + IPASIR-UP pair-domain carry-DP +
// BLAKE3 word-wise modular-difference decision engine + multi-thread clause sharing.
//
// Reuses shaman's exact pair-domain bit-slice (XOR2), whole-addition carry-pair
// forward-backward DP propagator (../src/shaprop.cpp, ../src/pairtab.cpp),
// and word-wise modular-difference decision engine (../src/wordwise.cpp) as a standalone
// BLAKE3 ARX frontend reusing shaman's core pair-domain engine.
//
// Reads standard DIMACS CNF with `c b3_*` metadata lines emitted by gen_blake3_cnf.py.
// Runs shaman::verify_model() before solving to prove every propagator reason clause
// is a logical consequence of the CNF, and verifies every SAT model against all clauses.

#include "cadical.hpp"
#include "model.hpp"
#include "shaprop.hpp"
#include "wordwise.hpp"
#include "shaman_fiber_engine.hpp"
#include <csignal>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace shaman;

// ---------------------------------------------------------------------------
// Multi-threaded clause sharing (--share=K) and permanent retention (--keep=K)
// ---------------------------------------------------------------------------
struct SharedPool {
  std::mutex m;
  std::vector<std::vector<int>> clauses;
  std::vector<int> owner;
};

struct ShareLearner : CaDiCaL::Learner {
  SharedPool *sh = nullptr;
  int id = 0;
  int max_len = 0;
  std::vector<int> cur;
  uint64_t exported = 0;

  bool learning(int size) override { return size >= 1 && size <= max_len; }
  void learn(int lit) override {
    if (lit) {
      cur.push_back(lit);
      return;
    }
    if (!cur.empty() && (int)cur.size() <= max_len) {
      std::lock_guard<std::mutex> g(sh->m);
      sh->clauses.push_back(cur);
      sh->owner.push_back(id);
      exported++;
    }
    cur.clear();
  }
};

struct ShareSource : ClauseSource {
  SharedPool *sh = nullptr;
  int id = 0;
  bool own = false; // --keep: re-import own short clauses permanently at level 0
  size_t at = 0;

  bool next(std::vector<int> &clause) override {
    std::lock_guard<std::mutex> g(sh->m);
    while (at < sh->clauses.size()) {
      const size_t i = at++;
      if ((sh->owner[i] == id) == own) {
        if (own) clause.swap(sh->clauses[i]);
        else clause = sh->clauses[i];
        return true;
      }
    }
    return false;
  }
};

// ---------------------------------------------------------------------------
// Blake3ShaProp: extends ShaProp with generalized BLAKE3 word-wise decisions
// over all 2-input and 3-input BLAKE3 modular adders (including rotated words).
// Pure decision heuristic only — propagates nothing and adds no clauses.
// ---------------------------------------------------------------------------
struct B3WwOpts {
  int mode = 0;          // 0=off, 1..4 (matches shaman --ww-decide)
  bool rearm = false;    // keep marked / rearm on backtrack (modes 3,4)
  bool bt_clear = false; // clear marks on backtrack (modes 3,4)
  bool msb_first = false;
  bool prune_hyp = false;
  bool sparse_msg = false; // treat 3rd input (msg word) '?' as '-' in ww heuristic
};

struct B3WwStats {
  uint64_t calls = 0;
  uint64_t visits = 0;
  uint64_t derived = 0;
  uint64_t decisions = 0;
  uint64_t dead = 0;
};

static inline int b3_ww_cond(int f, int g, int d) {
  if (!d) return 0;
  if (d < 0) return f && f == g ? (f > 0 ? 4 : 3) : 1;
  return f && g && f != g ? (f > 0 ? 5 : 6) : 2;
}
static inline int b3_ww_read(int c) { return (c == 3 || c == 4) ? 1 : c; }

class Blake3ShaProp : public ShaProp {
public:
  B3WwStats ww_stats;

  Blake3ShaProp(CaDiCaL::Solver *s, const Model &model, const PropOptions &po, const B3WwOpts &wo)
      : ShaProp(s, model, po), BM(model), wopt(wo) {
    if (wopt.mode < 3) wopt.bt_clear = wopt.msb_first = wopt.rearm = wopt.prune_hyp = false;
    if (wopt.rearm) wopt.bt_clear = false;
    if (wopt.mode > 0) init_b3_ww();
  }

  void notify_assignment(const std::vector<int> &lits) override {
    if (wopt.mode > 0) {
      for (int lit : lits) {
        int v = lit < 0 ? -lit : lit;
        int8_t s = lit > 0 ? 1 : -1;
        if (v < (int)bval.size() && bval[v] != s) {
          int code = BM.var_pb[(size_t)v];
          if (code >= 0) {
            int pb = code >> 2;
            int role = code & 3;
            mark_change(pb, role, s);
            bval[v] = s;
            btrail.push_back(v);
            update_wwbits(pb, role, s);
          }
        }
      }
    }
    ShaProp::notify_assignment(lits);
  }

  void notify_new_decision_level() override {
    if (wopt.mode > 0) blim.push_back((uint32_t)btrail.size());
    ShaProp::notify_new_decision_level();
  }

  void notify_backtrack(size_t new_level) override {
    if (wopt.mode > 0 && new_level < blim.size()) {
      uint32_t target = blim[new_level];
      blim.resize(new_level);
      while (btrail.size() > target) {
        int v = btrail.back();
        btrail.pop_back();
        int code = BM.var_pb[(size_t)v];
        if (code >= 0) {
          int pb = code >> 2;
          int role = code & 3;
          if (wopt.rearm) mark_change(pb, role, 0);
          bval[v] = 0;
          clear_wwbits(pb, role);
        }
      }
      if (wopt.bt_clear) std::fill(ww_marked.begin(), ww_marked.end(), 0ULL);
    }
    ShaProp::notify_backtrack(new_level);
  }

  int cb_decide() override {
    if (wopt.mode > 0) {
      int lit = run_ww_decide();
      if (lit) return lit;
    }
    return ShaProp::cb_decide();
  }

private:
  struct WwBits {
    uint32_t k[3] = {0, 0, 0};
    uint32_t v[3] = {0, 0, 0};
  };
  struct WwAdd {
    int nin = 0;
    unsigned plus = 0;
    int word[6] = {0, 0, 0, 0, 0, 0};
  };

  const Model &BM;
  B3WwOpts wopt;
  std::vector<int8_t> bval;
  std::vector<int> btrail;
  std::vector<uint32_t> blim;

  std::vector<WwBits> wwbits;
  std::vector<std::array<int, 32>> wwpb;
  std::vector<WwAdd> wwadd;
  // Multi-word CSR: pb -> (word_id << 5 | bit_pos) (handles rotated words safely)
  std::vector<uint32_t> pbe_begin, pbe;
  // Marking CSR: pb -> adder indices
  std::vector<uint32_t> wwm_begin, wwm;
  std::vector<uint64_t> ww_marked;

  void init_b3_ww() {
    bval.assign(BM.var_pb.size(), 0);
    btrail.reserve(BM.var_pb.size());
    blim.reserve(1024);

    // Deduplicate 32-bit words (including rotated views)
    auto find_or_add_word = [&](const int *pbs) -> int {
      for (size_t w = 0; w < wwpb.size(); w++) {
        if (wwpb[w][0] == pbs[0] && std::memcmp(wwpb[w].data(), pbs, 32 * sizeof(int)) == 0) {
          return (int)w;
        }
      }
      std::array<int, 32> a;
      for (int j = 0; j < 32; j++) {
        int pb = pbs[j];
        if (pb <= 0) return -1;
        const PairBit &p = BM.pb[(size_t)pb];
        if (!p.f || !p.g || !p.d) return -1;
        a[(size_t)j] = pb;
      }
      int id = (int)wwpb.size();
      wwpb.push_back(a);
      wwbits.push_back(WwBits());
      return id;
    };

    std::vector<std::vector<uint32_t>> marks(BM.pb.size());
    for (const Adder &ad : BM.adders) {
      if (ad.virt || ad.n < 2 || ad.n > 5) continue;
      WwAdd wa;
      wa.nin = ad.n;
      wa.plus = (1u << (ad.n + 1)) - 1u;
      if (wopt.sparse_msg && ad.n == 3) wa.plus &= ~(1u << 2); // treat msg word '?' as '-' heuristically
      bool ok = true;
      for (int k = 0; k < ad.n; k++) {
        wa.word[k] = find_or_add_word(ad.op[k]);
        if (wa.word[k] < 0) { ok = false; break; }
      }
      if (!ok) continue;
      wa.word[ad.n] = find_or_add_word(ad.z);
      if (wa.word[ad.n] < 0) continue;

      uint32_t q = (uint32_t)wwadd.size();
      wwadd.push_back(wa);
      const bool carries = (wopt.mode != 4);
      for (int j = 0; j < 32; j++) {
        for (int k = 0; k < ad.n; k++) marks[(size_t)ad.op[k][j]].push_back(q);
        marks[(size_t)ad.z[j]].push_back(q);
        if (carries && j <= 30 && ad.t[j] > 0) marks[(size_t)ad.t[j]].push_back(q);
        if (carries && j <= 29 && ((ad.hasT >> j) & 1u) && ad.T[j] > 0) marks[(size_t)ad.T[j]].push_back(q);
      }
    }

    // Build pb -> word-bit occurrences CSR
    std::vector<std::vector<uint32_t>> occ(BM.pb.size());
    for (size_t w = 0; w < wwpb.size(); w++) {
      for (int j = 0; j < 32; j++) {
        occ[(size_t)wwpb[w][(size_t)j]].push_back(((uint32_t)w << 5) | (uint32_t)j);
      }
    }
    pbe_begin.assign(BM.pb.size() + 1, 0);
    for (size_t p = 0; p < BM.pb.size(); p++) {
      pbe_begin[p + 1] = pbe_begin[p] + (uint32_t)occ[p].size();
      pbe.insert(pbe.end(), occ[p].begin(), occ[p].end());
    }

    // Build pb -> adder marks CSR
    wwm_begin.assign(BM.pb.size() + 1, 0);
    for (size_t p = 0; p < BM.pb.size(); p++) {
      auto &v = marks[p];
      std::sort(v.begin(), v.end());
      v.erase(std::unique(v.begin(), v.end()), v.end());
      wwm_begin[p + 1] = wwm_begin[p] + (uint32_t)v.size();
      wwm.insert(wwm.end(), v.begin(), v.end());
    }

    ww_marked.assign((wwadd.size() + 63) / 64, 0ULL);
    if (wopt.rearm) {
      for (size_t q = 0; q < wwadd.size(); q++) ww_marked[q >> 6] |= 1ULL << (q & 63);
    }
  }

  inline void mark_change(int pb, int role, int8_t s) {
    const PairBit &p = BM.pb[(size_t)pb];
    int r[3] = {bval[(size_t)p.f], bval[(size_t)p.g], bval[(size_t)p.d]};
    int before = b3_ww_cond(r[0], r[1], r[2]);
    r[role] = s;
    int after = b3_ww_cond(r[0], r[1], r[2]);
    if (wopt.mode == 4) {
      before = b3_ww_read(before);
      after = b3_ww_read(after);
    }
    if (after != before) {
      for (uint32_t i = wwm_begin[(size_t)pb]; i < wwm_begin[(size_t)pb + 1]; i++) {
        uint32_t q = wwm[i];
        ww_marked[q >> 6] |= 1ULL << (q & 63);
      }
    }
  }

  inline void update_wwbits(int pb, int role, int8_t s) {
    for (uint32_t i = pbe_begin[(size_t)pb]; i < pbe_begin[(size_t)pb + 1]; i++) {
      uint32_t e = pbe[i];
      WwBits &w = wwbits[e >> 5];
      uint32_t m = 1u << (e & 31);
      w.k[role] |= m;
      if (s > 0) w.v[role] |= m;
      else w.v[role] &= ~m;
    }
  }

  inline void clear_wwbits(int pb, int role) {
    for (uint32_t i = pbe_begin[(size_t)pb]; i < pbe_begin[(size_t)pb + 1]; i++) {
      uint32_t e = pbe[i];
      WwBits &w = wwbits[e >> 5];
      uint32_t m = ~(1u << (e & 31));
      w.k[role] &= m;
      w.v[role] &= m;
    }
  }

  int run_ww_decide() {
    ww_stats.calls++;
    int lit = 0;
    for (size_t i = 0; i < ww_marked.size() && !lit; i++) {
      while (ww_marked[i] && !lit) {
        uint64_t bit = ww_marked[i] & (0ULL - ww_marked[i]);
        uint32_t q = (uint32_t)(i * 64 + (size_t)__builtin_ctzll(bit));
        ww_marked[i] &= ~bit;
        lit = visit_ww_adder(q);
        if (lit && wopt.rearm) ww_marked[i] |= bit;
      }
    }
    if (lit) ww_stats.decisions++;
    return lit;
  }

  int visit_ww_adder(uint32_t q) {
    const WwAdd &wa = wwadd[q];
    ww_stats.visits++;
    WwWord w[6];
    for (int k = 0; k <= wa.nin; k++) {
      const WwBits &b = wwbits[(size_t)wa.word[k]];
      uint32_t d1 = b.k[2] & b.v[2];
      uint32_t fg = b.k[0] & b.k[1] & d1;
      w[k].q = ~b.k[2];
      w[k].u = fg & b.v[0] & ~b.v[1];
      w[k].n = fg & ~b.v[0] & b.v[1];
      w[k].x = d1 & ~(w[k].u | w[k].n);
    }
    int idx[2];
    WwDerived out[2];
    bool dead = false;
    int nd = ww_addition(w, wa.nin, wa.plus, wopt.mode, idx, out, wopt.prune_hyp, &dead);
    if (nd) ww_stats.derived++;
    if (dead) ww_stats.dead++;
    const bool dfirst = wopt.mode >= 3;
    for (int i = 0; i < nd; i++) {
      if (!((wa.plus >> idx[i]) & 1u)) continue;
      const std::array<int, 32> &pbs = wwpb[(size_t)wa.word[idx[i]]];
      const WwDerived &o = out[i];
      for (uint32_t chg = o.u | o.n | o.dash | o.x; chg;) {
        int j = wopt.msb_first ? (31 - __builtin_clz(chg)) : __builtin_ctz(chg);
        uint32_t m = 1u << j;
        chg &= ~m;
        const PairBit &p = BM.pb[(size_t)pbs[(size_t)j]];
        int c[3] = {0, 0, 0};
        if (o.x & m) c[0] = p.d;
        else if (o.dash & m) c[0] = -p.d;
        else {
          bool u = (o.u & m) != 0;
          int k = 0;
          if (dfirst) c[k++] = p.d;
          c[k++] = u ? -p.g : p.g;
          c[k] = u ? p.f : -p.f;
        }
        for (int lit : c) {
          if (lit && !bval[(size_t)std::abs(lit)]) return lit;
        }
      }
    }
    return 0;
  }
};

// ---------------------------------------------------------------------------
// BLAKE3 CNF metadata loader (c b3_*)
// ---------------------------------------------------------------------------
static bool parse_word_spec(const std::string &tok, int out[32]) {
  if (tok == "NONE") {
    for (int j = 0; j < 32; j++) out[j] = 0;
    return true;
  }
  if (tok[0] == 'W') {
    int base = std::atoi(tok.c_str() + 1);
    for (int j = 0; j < 32; j++) out[j] = base + j;
    return true;
  }
  if (tok[0] == 'R') {
    size_t colon = tok.find(':');
    if (colon == std::string::npos) return false;
    int base = std::atoi(tok.substr(1, colon - 1).c_str());
    int r = std::atoi(tok.substr(colon + 1).c_str());
    for (int j = 0; j < 32; j++) out[j] = base + ((j + r) % 32);
    return true;
  }
  if (tok[0] == 'L') {
    std::stringstream ss(tok.substr(1));
    std::string item;
    int j = 0;
    while (std::getline(ss, item, ',') && j < 32) {
      out[j++] = std::atoi(item.c_str());
    }
    return j == 32;
  }
  return false;
}

static bool build_blake3_model(const std::string &path, const Cnf &cnf, Model &m, std::string &err) {
  std::ifstream in(path);
  if (!in) {
    err = "cannot open " + path;
    return false;
  }
  m = Model();
  m.steps = 0;
  m.free_start = false;
  m.pb.push_back(PairBit()); // pb[0] = constant zero
  WordPB zero_w;
  zero_w.fill(0);
  m.A.assign(4, zero_w);
  m.E.assign(4, zero_w);

  std::string line;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    if (line[0] == 'p') break;
    if (line.rfind("c b3_", 0) != 0) continue;
    std::istringstream iss(line);
    std::string c_tok, tag;
    iss >> c_tok >> tag;
    if (tag == "b3_counts") {
      int npb = 0, nxor = 0, nadd = 0;
      iss >> npb >> nxor >> nadd;
      m.pb.resize((size_t)npb + 1);
      m.cols.reserve((size_t)nxor);
      m.adders.reserve((size_t)nadd);
    } else if (tag == "b3_pb32") {
      int id0 = 0, f0 = 0, g0 = 0, d0 = 0;
      iss >> id0 >> f0 >> g0 >> d0;
      if ((size_t)(id0 + 32) > m.pb.size()) m.pb.resize((size_t)(id0 + 32));
      for (int j = 0; j < 32; j++) {
        m.pb[(size_t)(id0 + j)] = {f0 + j, g0 + j, d0 + j};
      }
    } else if (tag == "b3_pb") {
      int id = 0, f = 0, g = 0, d = 0;
      iss >> id >> f >> g >> d;
      if ((size_t)(id + 1) > m.pb.size()) m.pb.resize((size_t)(id + 1));
      m.pb[(size_t)id] = {f, g, d};
    } else if (tag == "b3_xor") {
      int a = 0, b = 0, o = 0;
      iss >> a >> b >> o;
      Fn3Col col;
      col.fn = FN_XOR3;
      col.in[0] = a;
      col.in[1] = b;
      col.in[2] = 0;
      col.out = o;
      m.cols.push_back(col);
    } else if (tag == "b3_add") {
      std::string kind_s, hast_s;
      int step = 0, n = 0;
      iss >> kind_s >> step >> n >> hast_s;
      Adder ad;
      std::memset(&ad, 0, sizeof(ad));
      ad.kind = kind_s.empty() ? 'A' : kind_s[0];
      ad.step = step;
      ad.n = n;
      ad.hasT = (uint32_t)std::stoul(hast_s, nullptr, 16);
      ad.neg = 0;
      ad.virt = false;
      for (int k = 0; k < n; k++) {
        std::string tok;
        iss >> tok;
        if (!parse_word_spec(tok, ad.op[k])) {
          err = "bad op spec: " + tok;
          return false;
        }
      }
      std::string ztok, ttok, Ttok;
      iss >> ztok >> ttok >> Ttok;
      if (!parse_word_spec(ztok, ad.z) || !parse_word_spec(ttok, ad.t) || !parse_word_spec(Ttok, ad.T)) {
        err = "bad adder output spec";
        return false;
      }
      for (int j = 0; j < 32; j++) {
        if (!((ad.hasT >> j) & 1u)) ad.T[j] = 0;
      }
      m.adders.push_back(ad);
    }
  }

  m.base.assign(m.pb.size(), M_ALL);
  m.base[0] = M_ZERO;
  m.var_pb.assign((size_t)cnf.nvars + 1, -1);
  for (size_t i = 1; i < m.pb.size(); i++) {
    const PairBit &p = m.pb[i];
    if (p.f) m.var_pb[(size_t)p.f] = (int)(4 * i + 0);
    if (p.g) m.var_pb[(size_t)p.g] = (int)(4 * i + 1);
    if (p.d) m.var_pb[(size_t)p.d] = (int)(4 * i + 2);
  }

  std::vector<std::vector<uint32_t>> u(m.pb.size());
  for (size_t c = 0; c < m.cols.size(); c++) {
    const Fn3Col &col = m.cols[c];
    for (int k = 0; k < 3; k++)
      if (col.in[k]) u[(size_t)col.in[k]].push_back((uint32_t)c);
    u[(size_t)col.out].push_back((uint32_t)c);
  }
  for (size_t a = 0; a < m.adders.size(); a++) {
    const Adder &ad = m.adders[a];
    auto use = [&](int pb, int j) {
      if (pb > 0 && j <= 31) u[(size_t)pb].push_back(USE_ADDER | ((uint32_t)a << 6) | (uint32_t)j);
    };
    for (int j = 0; j < 32; j++) {
      for (int k = 0; k < ad.n; k++) use(ad.op[k][j], j);
      use(ad.z[j], j);
      use(ad.t[j], j);
      if ((ad.hasT >> j) & 1u) use(ad.T[j], j);
    }
  }
  m.use_begin.assign(m.pb.size() + 1, 0);
  std::vector<uint32_t> nu;
  for (size_t i = 0; i < m.pb.size(); i++) {
    m.use_begin[i] = (uint32_t)nu.size();
    if (i == 0) continue;
    std::sort(u[i].begin(), u[i].end());
    u[i].erase(std::unique(u[i].begin(), u[i].end()), u[i].end());
    nu.insert(nu.end(), u[i].begin(), u[i].end());
  }
  m.use_begin[m.pb.size()] = (uint32_t)nu.size();
  m.use.swap(nu);
  return true;
}

struct Stopper : CaDiCaL::Terminator {
  std::atomic<bool> *stop_flag;
  std::chrono::steady_clock::time_point deadline;
  bool has_deadline;
  FiberEngine *fiber;
  unsigned calls = 0;
  Stopper(std::atomic<bool> *sf, std::chrono::steady_clock::time_point dl, bool hd, FiberEngine *fe = nullptr)
      : stop_flag(sf), deadline(dl), has_deadline(hd), fiber(fe) {}
  bool terminate() override {
    if (fiber && fiber->has_win()) return true;
    if (stop_flag->load(std::memory_order_relaxed)) return true;
    if (has_deadline && ((++calls & 63u) == 0u) && std::chrono::steady_clock::now() >= deadline) return true;
    return false;
  }
};

static bool check_clauses(const Cnf &cnf, const std::vector<int8_t> &val) {
  for (size_t i = 0; i < cnf.nclauses(); i++) {
    bool sat = false;
    for (const int *l = &cnf.lits[cnf.begin[i]]; *l; l++) {
      int v = std::abs(*l);
      int8_t b = val[(size_t)v];
      if ((*l > 0 && b > 0) || (*l < 0 && b < 0)) {
        sat = true;
        break;
      }
    }
    if (!sat) return false;
  }
  return true;
}

int main(int argc, char **argv) {
  std::string cnf_path;
  int threads = 1;
  int seed = 0;
  double time_limit = 0.0;
  bool use_prop = true;
  bool print_model = true;
  bool verify_flag = true;
  int decide_mode = 0; // 0 = CaDiCaL VSIDS, 2 = all XOR diff vars
  B3WwOpts ww_cli;
  bool ww_explicit = false;
  int share_max = 0;
  int keep_max = 0;
  bool uniform = false;
  bool quiet = false;
  int forgettable_cli = -1;
  bool print_stats = false;
  bool disable_sparse_msg = false;
  std::vector<std::pair<std::string, int>> cad_opts;
  FiberConfig fiber_cfg;
  bool fiber_active = false;
  static std::atomic<int> g_sig_stop{0};

  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a.rfind("--threads=", 0) == 0) threads = std::atoi(a.c_str() + 10);
    else if (a.rfind("--seed=", 0) == 0) seed = std::atoi(a.c_str() + 7);
    else if (a.rfind("--time=", 0) == 0) time_limit = std::atof(a.c_str() + 7);
    else if (a.rfind("--decide=", 0) == 0) decide_mode = std::atoi(a.c_str() + 9);
    else if (a.rfind("--ww-decide=", 0) == 0) { ww_cli.mode = std::atoi(a.c_str() + 12); ww_explicit = true; }
    else if (a == "--ww-decide") { ww_cli.mode = 4; ww_explicit = true; }
    else if (a == "--ww-rearm") ww_cli.rearm = true;
    else if (a == "--ww-bt-clear") ww_cli.bt_clear = true;
    else if (a == "--ww-msb-first") ww_cli.msb_first = true;
    else if (a == "--ww-prune-hyp") ww_cli.prune_hyp = true;
    else if (a == "--ww-sparse-msg") ww_cli.sparse_msg = true;
    else if (a == "--no-ww-sparse-msg") { ww_cli.sparse_msg = false; disable_sparse_msg = true; }
    else if (a == "--sat") {
      cad_opts.emplace_back("elimeffort", 10);
      cad_opts.emplace_back("stabilizeonly", 1);
      cad_opts.emplace_back("subsumeeffort", 60);
    }
    else if (a.rfind("--forgettable=", 0) == 0) forgettable_cli = std::atoi(a.c_str() + 14);
    else if (a == "--stats") print_stats = true;
    else if (a.rfind("--share=", 0) == 0) share_max = std::atoi(a.c_str() + 8);
    else if (a.rfind("--keep=", 0) == 0) keep_max = std::atoi(a.c_str() + 7);
    else if (a == "--uniform") uniform = true;
    else if (a == "--no-prop") use_prop = false;
    else if (a == "--no-model") print_model = false;
    else if (a == "--no-verify") verify_flag = false;
    else if (a == "--quiet") quiet = true;
    else if (a == "--fiber-plugin" && i + 1 < argc) fiber_cfg.plugin_path = argv[++i];
    else if (a.rfind("--fiber-plugin=", 0) == 0) fiber_cfg.plugin_path = a.substr(15);
    else if (a == "--fiber-args" && i + 1 < argc) fiber_cfg.plugin_args = argv[++i];
    else if (a.rfind("--fiber-args=", 0) == 0) fiber_cfg.plugin_args = a.substr(13);
    else if (a == "--fiber-ledger" && i + 1 < argc) fiber_cfg.ledger_path = argv[++i];
    else if (a.rfind("--fiber-ledger=", 0) == 0) fiber_cfg.ledger_path = a.substr(15);
    else if (a.rfind("--fiber-threads=", 0) == 0) fiber_cfg.threads = std::max(1, std::atoi(a.c_str() + 16));
    else if (a.rfind("--fiber-max-cut-lits=", 0) == 0) fiber_cfg.max_cut_lits = (uint32_t)std::max(1, std::atoi(a.c_str() + 21));
    else if (a == "--fiber-kat") { fiber_cfg.run_kat = true; fiber_cfg.kat_verbose = true; }
    else if (a == "--fiber-no-kat") fiber_cfg.run_kat = false;
    else if (a == "--fiber-trust-plugin") fiber_cfg.trust_plugin = true;
    else if (a == "--set" && i + 1 < argc) {
      std::string kv = argv[++i];
      size_t eq = kv.find('=');
      if (eq == std::string::npos) {
        fprintf(stderr, "Bad --set %s (expected NAME=VAL)\n", kv.c_str());
        return 2;
      }
      cad_opts.emplace_back(kv.substr(0, eq), std::atoi(kv.c_str() + eq + 1));
    } else if (a[0] != '-') cnf_path = a;
    else {
      fprintf(stderr, "Unknown option: %s\n", a.c_str());
      return 2;
    }
  }
  if (!use_prop && !fiber_cfg.plugin_path.empty()) {
    fprintf(stderr, "c error: --fiber-plugin requires Blake3ShaProp (do not use --no-prop)\n");
    return 2;
  }
  if (cnf_path.empty()) {
    fprintf(stderr,
            "Usage: %s [--threads=N] [--time=S] [--seed=S] [--decide=0|2] "
            "[--ww-decide=0..4] [--ww-rearm] [--ww-sparse-msg|--no-ww-sparse-msg] "
            "[--sat] [--forgettable=0|1] [--stats] [--share=K] [--keep=K] [--set K=V] "
            "[--uniform] [--no-prop] [--no-model] [--no-verify] FILE.cnf\n",
            argv[0]);
    return 2;
  }

  auto t_start = std::chrono::steady_clock::now();
  Cnf cnf;
  std::string err;
  if (!cnf.load(cnf_path, err)) {
    fprintf(stderr, "c error loading CNF: %s\n", err.c_str());
    return 2;
  }

  Model model;
  if (use_prop) {
    if (!build_blake3_model(cnf_path, cnf, model, err)) {
      fprintf(stderr, "c error building BLAKE3 model: %s\n", err.c_str());
      return 2;
    }
    if (!quiet) {
      fprintf(stderr,
              "c blake3_shaman: %d vars, %zu clauses | model: %zu pbs, %zu xors, %zu adders | "
              "threads=%d ww=%d share=%d keep=%d\n",
              cnf.nvars, cnf.nclauses(), model.pb.size() - 1, model.cols.size(), model.adders.size(),
              threads, ww_cli.mode, share_max, keep_max);
    }
    if (verify_flag) {
      std::string rep;
      if (!verify_model(cnf, model, rep)) {
        fprintf(stderr, "c FATAL: verify_model FAILED: %s\n", rep.c_str());
        return 3;
      }
      if (!quiet) fprintf(stderr, "c %s\n", rep.c_str());
    }
  } else if (!quiet) {
    fprintf(stderr, "c blake3_shaman (plain CaDiCaL 3.1.0, --no-prop): %d vars, %zu clauses | threads=%d\n",
            cnf.nvars, cnf.nclauses(), threads);
  }

  FiberEngine fiber_eng;
  if (!fiber_cfg.plugin_path.empty()) {
    if (!fiber_eng.init(cnf, fiber_cfg, err)) {
      fprintf(stderr, "c fiber init failed: %s\n", err.c_str());
      return 2;
    }
    fiber_active = true;
    if (fiber_cfg.run_kat) {
      if (!fiber_eng.run_kat_selftest(err)) {
        fprintf(stderr, "c fiber KAT failed: %s\n", err.c_str());
        return 2;
      }
    }
    double dl_wall = (time_limit > 0.0) ? (fiber_detail::steady_wall_seconds() + time_limit) : 0.0;
    fiber_eng.set_external_stop(&g_sig_stop, dl_wall);
    if (!quiet) {
      fprintf(stderr, "c fiber: loaded '%s' v%s (words=%u, triggers=%u, t2_threads=%d, max_cut_lits=%u)\n",
              fiber_eng.plugin_name(), fiber_eng.plugin_version(),
              fiber_eng.n_words(), fiber_eng.n_triggers(),
              std::max(1, fiber_cfg.threads), fiber_cfg.max_cut_lits);
    }
    if (fiber_eng.has_tier2()) fiber_eng.start_workers();
  }
  std::atomic<bool> stop_flag(false);
  std::atomic<int> winner(-1);
  std::vector<int> results((size_t)threads, 0);
  std::vector<std::vector<int8_t>> models((size_t)threads);
  std::vector<PropStats> stats((size_t)threads);
  std::vector<B3WwStats> wstats((size_t)threads);
  std::vector<uint64_t> exported((size_t)threads, 0);
  SharedPool shared;

  auto deadline = t_start + std::chrono::milliseconds((long long)(time_limit * 1000.0));
  bool has_deadline = time_limit > 0.0;

  auto run_worker = [&](int id) {
    CaDiCaL::Solver *S = new CaDiCaL::Solver;
    auto set_cad = [&](const char *name, int val) -> bool {
      if (!S->set(name, val)) {
        fprintf(stderr, "c warning: CaDiCaL rejected option %s=%d (t%d)\n", name, val, id);
        return false;
      }
      return true;
    };
    set_cad("quiet", 1);
    set_cad("seed", seed + id * 1009);
    if (use_prop) set_cad("congruence", 0);

    B3WwOpts wo = ww_cli;
    int my_decide = decide_mode;
    if (!uniform && threads > 1) {
      // Diversified portfolio mixing shaman's best SHA-256 arms (ww+stabilizeonly, pure VSIDS, phase=0, shuffle)
      switch (id % 8) {
        case 0: set_cad("stabilizeonly", 1); if (!ww_explicit) { wo.mode = 3; wo.rearm = true; wo.sparse_msg = true; } break;
        case 1: set_cad("stabilizeonly", 1); if (!ww_explicit) { wo.mode = 4; wo.rearm = true; wo.sparse_msg = true; } break;
        case 2: set_cad("stabilizeonly", 1); if (!ww_explicit) { wo.mode = 0; } break;
        case 3: set_cad("phase", 0); if (!ww_explicit) { wo.mode = 3; wo.sparse_msg = true; } break;
        case 4: set_cad("stabilize", 0); if (!ww_explicit) { wo.mode = 0; } break;
        case 5: set_cad("phase", 0); set_cad("shuffle", 1); set_cad("shufflerandom", 1); if (!ww_explicit) { wo.mode = 4; wo.msb_first = true; wo.sparse_msg = true; } break;
        case 6: set_cad("rephase", 0); set_cad("stabilizeonly", 1); if (!ww_explicit) { wo.mode = 1; wo.sparse_msg = true; } break;
        case 7: if (!ww_explicit) { wo.mode = 0; } if (decide_mode == 0) my_decide = 2; break;
      }
      if (disable_sparse_msg) wo.sparse_msg = false;
    }
    for (const auto &kv : cad_opts) set_cad(kv.first.c_str(), kv.second);

    for (size_t i = 0; i < cnf.nclauses(); i++) {
      for (const int *l = &cnf.lits[cnf.begin[i]]; *l; l++) S->add(*l);
      S->add(0);
    }

    ShareLearner slearn;
    ShareSource ssource;
    bool use_share = use_prop && ((share_max > 0 && threads > 1) || (keep_max > 0 && threads == 1));
    if (use_share) {
      slearn.sh = ssource.sh = &shared;
      slearn.id = ssource.id = id;
      slearn.max_len = (keep_max > 0 && threads == 1) ? keep_max : share_max;
      ssource.own = (keep_max > 0 && threads == 1);
      S->connect_learner(&slearn);
    }

    Stopper st{&stop_flag, deadline, has_deadline, fiber_active ? &fiber_eng : nullptr};
    S->connect_terminator(&st);

    Blake3ShaProp *prop = nullptr;
    if (use_prop) {
      PropOptions po;
      po.propagate = true;
      po.bitslice = true;
      po.chain = true;
      po.minimize = true;
      po.forgettable = (forgettable_cli >= 0) ? (forgettable_cli != 0) : (id % 2 == 0);
      po.decide = my_decide;
      po.ww = 0; // Handled by Blake3ShaProp!
      prop = new Blake3ShaProp(S, model, po, wo);
      if (use_share) prop->import = &ssource;
      if (fiber_active) prop->attach_fiber(&fiber_eng, id);
    }

    int res = S->solve();
    if (print_stats && (id == 0 || res == 10 || res == 20)) {
      S->set("quiet", 0);
      S->statistics();
      S->set("quiet", 1);
    }
    S->disconnect_terminator();
    if (use_share) S->disconnect_learner();

    if (res == 10 || res == 20) {
      int expected = -1;
      if (winner.compare_exchange_strong(expected, id)) {
        stop_flag.store(true, std::memory_order_relaxed);
        results[(size_t)id] = res;
        if (res == 10) {
          models[(size_t)id].assign((size_t)cnf.nvars + 1, 0);
          for (int v = 1; v <= cnf.nvars; v++) {
            models[(size_t)id][(size_t)v] = S->val(v) > 0 ? 1 : -1;
          }
        }
        if (prop) {
          stats[(size_t)id] = prop->stats;
          wstats[(size_t)id] = prop->ww_stats;
        }
        exported[(size_t)id] = slearn.exported;
      }
    } else if (prop && id == 0) {
      stats[0] = prop->stats;
      wstats[0] = prop->ww_stats;
      exported[0] = slearn.exported;
    }

    if (prop) {
      S->disconnect_external_propagator();
      delete prop;
    }
    delete S;
  };

  if (threads == 1) {
    run_worker(0);
  } else {
    std::vector<std::thread> pool;
    for (int i = 0; i < threads; i++) pool.emplace_back(run_worker, i);
    for (auto &t : pool) t.join();
  }

  if (fiber_active) {
    if (winner.load() < 0) fiber_eng.drain_workers();
    fiber_eng.stop_workers();
  }
  double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  int win = winner.load();
  int final_res = (win >= 0) ? results[(size_t)win] : 0;
  if (fiber_active) {
    if (final_res == 20 && !fiber_eng.run_is_clean() && !(fiber_cfg.trust_plugin && !fiber_eng.has_hard_unsat_blocker())) {
      fprintf(stderr, "c fiber: downgraded UNSAT->UNKNOWN (soundness guard)\n");
      final_res = 0;
    }
    if (final_res == 10 && !fiber_eng.has_win()) {
      fprintf(stderr, "c fiber: downgraded SAT->UNKNOWN (no fiber win)\n");
      final_res = 0;
    }
    const auto &fs = fiber_eng.stats;
    fprintf(stderr, "c fiber stats: t0=%llu(cuts=%llu) t1=%llu(win=%llu,unsat=%llu,promote=%llu,drop=%llu) t2=%llu/%llu(win=%llu,cuts=%llu,qdrop=%llu) alg_cuts=%llu kicks=%llu rej_inv=%llu rej_big=%llu dedup_hits=%llu faults=%llu\n",
            (unsigned long long)fs.tier0_calls.load(), (unsigned long long)fs.tier0_cuts.load(),
            (unsigned long long)fs.tier1_calls.load(), (unsigned long long)fs.tier1_wins.load(),
            (unsigned long long)fs.tier1_unsat_cuts.load(), (unsigned long long)fs.tier1_promotes.load(),
            (unsigned long long)fs.tier1_drops.load(),
            (unsigned long long)fs.tier2_completed.load(), (unsigned long long)fs.tier2_enqueued.load(),
            (unsigned long long)fs.tier2_wins.load(), (unsigned long long)fs.tier2_cuts.load(),
            (unsigned long long)fs.tier2_dropped_queue_full.load(),
            (unsigned long long)fs.algebraic_cuts_accepted.load(),
            (unsigned long long)fs.diversity_kicks_accepted.load(),
            (unsigned long long)fs.cuts_rejected_invalid.load(),
            (unsigned long long)fs.cuts_rejected_oversize.load(),
            (unsigned long long)fs.dedup_hits.load(),
            (unsigned long long)fiber_eng.taint.plugin_faults.load());
    if (fiber_eng.has_win() && final_res != 10) {
      fprintf(stderr, "c fiber-win: source=%s witness=%s\n", fiber_eng.win_source().c_str(), fiber_eng.win_witness_json().c_str());
      printf("s SATISFIABLE\n");
      return 10;
    }
  }

  if (final_res == 10) {
    if (win >= 0 && !models[(size_t)win].empty() && !check_clauses(cnf, models[(size_t)win])) {
      fprintf(stderr, "c FATAL: SAT model failed clause check!\n");
      return 4;
    }
    if (!quiet) {
      const auto &st = stats[(size_t)win];
      const auto &ws = wstats[(size_t)win];
      fprintf(stderr,
              "c SAT winner=t%d wall=%.3fs props(xor=%llu,col=%llu,chain=%llu) "
              "confl(xor=%llu,col=%llu,chain=%llu) ww(dec=%llu,der=%llu,dead=%llu) "
              "share(exp=%llu,imp=%llu)\n",
              win, elapsed,
              (unsigned long long)st.props_fn3, (unsigned long long)st.props_col, (unsigned long long)st.props_chain,
              (unsigned long long)st.confl_fn3, (unsigned long long)st.confl_col, (unsigned long long)st.confl_chain,
              (unsigned long long)ws.decisions, (unsigned long long)ws.derived, (unsigned long long)ws.dead,
              (unsigned long long)exported[(size_t)win], (unsigned long long)st.imported);
    }
    printf("s SATISFIABLE\n");
    if (print_model) {
      for (int v = 1; v <= cnf.nvars; v++) {
        if ((v - 1) % 20 == 0) printf("v");
        printf(" %d", models[(size_t)win][(size_t)v] > 0 ? v : -v);
        if (v % 20 == 0 || v == cnf.nvars) printf("\n");
      }
      printf("v 0\n");
    }
    return 10;
  } else if (final_res == 20) {
    if (!quiet) {
      const auto &st = stats[(size_t)win];
      const auto &ws = wstats[(size_t)win];
      fprintf(stderr,
              "c UNSAT winner=t%d wall=%.3fs props(xor=%llu,col=%llu,chain=%llu) "
              "confl(xor=%llu,col=%llu,chain=%llu) ww(dec=%llu,der=%llu,dead=%llu) "
              "share(exp=%llu,imp=%llu)\n",
              win, elapsed,
              (unsigned long long)st.props_fn3, (unsigned long long)st.props_col, (unsigned long long)st.props_chain,
              (unsigned long long)st.confl_fn3, (unsigned long long)st.confl_col, (unsigned long long)st.confl_chain,
              (unsigned long long)ws.decisions, (unsigned long long)ws.derived, (unsigned long long)ws.dead,
              (unsigned long long)exported[(size_t)win], (unsigned long long)st.imported);
    }
    printf("s UNSATISFIABLE\n");
    return 20;
  } else {
    if (!quiet) {
      const auto &st = stats[0];
      const auto &ws = wstats[0];
      fprintf(stderr,
              "c UNKNOWN wall=%.3fs t0_props(xor=%llu,col=%llu,chain=%llu) "
              "t0_confl(xor=%llu,col=%llu,chain=%llu) t0_ww(dec=%llu,der=%llu,dead=%llu) "
              "t0_share(exp=%llu,imp=%llu,pool=%zu)\n",
              elapsed,
              (unsigned long long)st.props_fn3, (unsigned long long)st.props_col, (unsigned long long)st.props_chain,
              (unsigned long long)st.confl_fn3, (unsigned long long)st.confl_col, (unsigned long long)st.confl_chain,
              (unsigned long long)ws.decisions, (unsigned long long)ws.derived, (unsigned long long)ws.dead,
              (unsigned long long)exported[0], (unsigned long long)st.imported, shared.clauses.size());
    }
    printf("s UNKNOWN\n");
    return 0;
  }
}
