#include "model.hpp"
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace shaman {

bool Cnf::load(const std::string &path, std::string &err) {
  FILE *f = fopen(path.c_str(), "rb");
  if (!f) { err = "cannot open " + path; return false; }
  fseek(f, 0, SEEK_END);
  long size = ftell(f);
  fseek(f, 0, SEEK_SET);
  std::vector<char> buf((size_t) size + 2);
  if (size && fread(buf.data(), 1, (size_t) size, f) != (size_t) size) {
    fclose(f); err = "short read on " + path; return false;
  }
  fclose(f);
  buf[(size_t) size] = '\n'; buf[(size_t) size + 1] = 0;
  const char *p = buf.data(), *end = p + size;
  long declared_clauses = -1;
  bool open = false;
  while (p < end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    if (p >= end) break;
    if (*p == 'c' || *p == 'p') {
      const char *e = p;
      while (e < end && *e != '\n') e++;
      if (*p == 'p') {
        long v = 0, c = 0;
        if (sscanf(std::string(p, e).c_str(), "p cnf %ld %ld", &v, &c) != 2 || v < 0 || c < 0) {
          err = "bad DIMACS header"; return false;
        }
        if (v > INT_MAX - 1) { err = "too many variables for this solver"; return false; }
        nvars = (int) v; declared_clauses = c;
      } else {
        char name[128]; long num;
        if (sscanf(std::string(p, e).c_str(), "c %127s %ld", name, &num) == 2 && num >= 0 && num < INT_MAX - 64)
          names[name] = num;
      }
      p = e;
      continue;
    }
    // a literal
    bool neg = false;
    if (*p == '-') { neg = true; p++; }
    if (p >= end || *p < '0' || *p > '9') { err = "unexpected character in DIMACS body"; return false; }
    long v = 0;
    while (p < end && *p >= '0' && *p <= '9') {
      v = v * 10 + (*p++ - '0');
      if (v > INT_MAX - 1) { err = "variable index too large for this solver"; return false; }
    }
    if (v == 0) {
      if (!open) begin.push_back((uint32_t) lits.size());
      lits.push_back(0);
      open = false;
    } else {
      if (!open) { begin.push_back((uint32_t) lits.size()); open = true; }
      if (v > nvars) nvars = (int) v;
      lits.push_back((int) (neg ? -v : v));
    }
  }
  if (open) { err = "last clause is not terminated"; return false; }
  if (declared_clauses >= 0 && (size_t) declared_clauses != begin.size()) {
    char b[160];
    snprintf(b, sizeof b, "header declares %ld clauses, file has %zu", declared_clauses, begin.size());
    err = b; return false;
  }
  return true;
}

namespace {
struct Builder {
  const Cnf &cnf;
  Model &m;
  std::string err;
  Builder(const Cnf &c, Model &mm) : cnf(c), m(mm) {}
  long base(const std::string &name) {
    auto it = cnf.names.find(name);
    if (it == cnf.names.end()) {
      if (err.empty()) err = "missing variable name '" + name + "'";
      return 0;
    }
    return it->second;
  }
  WordPB word(const std::string &stem, int idx) {
    std::string s = stem + "_" + std::to_string(idx);
    long f = base(s + "_f"), g = base(s + "_g"), d = base("D" + s + "_g");
    for (long base_id : {f, g, d})
      if (base_id && base_id + 31 > cnf.nvars && err.empty())
        err = "word '" + s + "' extends beyond the declared variables";
    WordPB w;
    for (int j = 0; j < 32; j++) {
      PairBit pb;
      pb.f = f ? (int) f + j : 0; pb.g = g ? (int) g + j : 0; pb.d = d ? (int) d + j : 0;
      w[j] = (int) m.pb.size();
      m.pb.push_back(pb);
    }
    return w;
  }
  void xor3(const WordPB &out, int j, int a, int b, int c) {
    Fn3Col col; col.fn = FN_XOR3; col.in[0] = a; col.in[1] = b; col.in[2] = c; col.out = out[j];
    m.cols.push_back(col);
  }
  // A pair bit that is not part of the CNF (carry of a derived relation).
  int virtual_pb() { m.pb.push_back(PairBit()); return (int) m.pb.size() - 1; }
  int one_pb() {
    if (m.pb_one < 0) m.pb_one = virtual_pb();
    return m.pb_one;
  }
  void adder(char kind, int step, const WordPB &z, const std::vector<const WordPB *> &ops,
             const WordPB &t, const WordPB *T) {
    Adder a;
    std::memset(&a, 0, sizeof a);
    a.kind = kind; a.step = step; a.n = (int) ops.size();
    // Same rule as the encoder: a column gets a high carry output when it
    // has more than three addends (operands plus incoming carries).
    uint32_t h = 0;
    for (int j = 0; j < 32; j++) {
      int cnt = a.n + (j >= 1) + ((j >= 2 && (h >> (j - 2) & 1)) ? 1 : 0);
      if (cnt > 3) h |= 1u << j;
    }
    a.hasT = h;
    for (int j = 0; j < 32; j++) {
      for (int k = 0; k < a.n; k++) a.op[k][j] = (*ops[k])[j];
      a.z[j] = z[j]; a.t[j] = t[j];
      a.T[j] = ((h >> j & 1) && T) ? (*T)[j] : 0;
    }
    m.adders.push_back(a);
  }
};
} // namespace

static const uint32_t AE_CONST = 0xFFFFFFFDu; // -3: three complemented operands

bool build_nejati_model(const Cnf &cnf, Model &m, std::string &err, bool ae_relation) {
  Builder b(cnf, m);
  if (!cnf.names.count("order")) { err = "no 'c order <steps>' comment: not a Nejati collision encoding"; return false; }
  const int R_W = (int) cnf.names.at("order");
  const int R = cnf.names.count("state_steps") ? (int) cnf.names.at("state_steps") : R_W;
  const int S0 = cnf.names.count("first_step") ? (int) cnf.names.at("first_step") : 0;
  if (R_W < 1 || R_W > 64 || R < 1 || R > R_W || S0 < 0 || S0 >= R) { err = "bad step count"; return false; }
  m = Model();
  m.steps = R;
  m.first_step = S0;
  m.free_start = cnf.names.count("full_collision") && cnf.names.at("full_collision") == 0;
  m.pb.push_back(PairBit()); // constant zero
  m.A.resize(R + 4); m.E.resize(R + 4); m.W.resize(R_W);
  for (int k = S0; k < R + 4; k++) { m.A[k] = b.word("A", k); m.E[k] = b.word("E", k); }
  for (int i = 0; i < R_W; i++) m.W[i] = b.word("W", i);
  for (int i = 16; i < R_W; i++) {
    WordPB s0 = b.word("s0", i), s1 = b.word("s1", i);
    WordPB r0 = b.word("add.W.r0", i), r1 = b.word("add.W.r1", i);
    const WordPB &x = m.W[i - 15], &y = m.W[i - 2];
    XorSys xs0, xs1;
    for (int j = 0; j < 32; j++) {
      xs0.col[j] = (int) m.cols.size();
      b.xor3(s0, j, x[(j + 7) % 32], x[(j + 18) % 32], j < 29 ? x[j + 3] : 0);
      xs1.col[j] = (int) m.cols.size();
      b.xor3(s1, j, y[(j + 17) % 32], y[(j + 19) % 32], j < 22 ? y[j + 10] : 0);
    }
    m.xsys.push_back(xs0);
    m.xsys.push_back(xs1);
    b.adder('W', i, m.W[i], {&m.W[i - 16], &s0, &m.W[i - 7], &s1}, r0, &r1);
  }
  for (int i = S0; i < R; i++) {
    WordPB sg0 = b.word("sigma0", i), sg1 = b.word("sigma1", i);
    WordPB ifw = b.word("if", i), majw = b.word("maj", i);
    WordPB Tw = b.word("T", i), Kw = b.word("K", i);
    WordPB tr0 = b.word("add.T.r0", i), tr1 = b.word("add.T.r1", i);
    WordPB er0 = b.word("add.E.r0", i);
    WordPB ar0 = b.word("add.A.r0", i), ar1 = b.word("add.A.r1", i);
    const WordPB &a3 = m.A[i + 3], &a2 = m.A[i + 2], &a1 = m.A[i + 1];
    const WordPB &e3 = m.E[i + 3], &e2 = m.E[i + 2], &e1 = m.E[i + 1];
    XorSys xg0, xg1;
    for (int j = 0; j < 32; j++) {
      xg0.col[j] = (int) m.cols.size();
      b.xor3(sg0, j, a3[(j + 2) % 32], a3[(j + 13) % 32], a3[(j + 22) % 32]);
      xg1.col[j] = (int) m.cols.size();
      b.xor3(sg1, j, e3[(j + 6) % 32], e3[(j + 11) % 32], e3[(j + 25) % 32]);
      Fn3Col c; c.fn = FN_CH; c.in[0] = e3[j]; c.in[1] = e2[j]; c.in[2] = e1[j]; c.out = ifw[j];
      m.cols.push_back(c);
      c.fn = FN_MAJ; c.in[0] = a3[j]; c.in[1] = a2[j]; c.in[2] = a1[j]; c.out = majw[j];
      m.cols.push_back(c);
    }
    m.xsys.push_back(xg0);
    m.xsys.push_back(xg1);
    b.adder('T', i, Tw, {&m.E[i], &sg1, &ifw, &Kw, &m.W[i]}, tr0, &tr1);
    b.adder('E', i, m.E[i + 4], {&m.A[i], &Tw}, er0, nullptr);
    b.adder('A', i, m.A[i + 4], {&Tw, &sg0, &majw}, ar0, &ar1);
    if (ae_relation) {
      // A[i+4] + A[i] + ~E[i+4] + ~Sigma0 + ~Maj = -3  (mod 2^32)
      const int ia = (int) m.adders.size() - 1, ie = ia - 1;
      WordPB vt, vT, cz;
      for (int j = 0; j < 32; j++) {
        vt[j] = b.virtual_pb();
        vT[j] = b.virtual_pb();
        cz[j] = (AE_CONST >> j & 1) ? b.one_pb() : 0;
      }
      b.adder('V', i, cz, {&m.A[i + 4], &m.A[i], &m.E[i + 4], &sg0, &majw}, vt, &vT);
      Adder &v = m.adders.back();
      v.neg = 0x1C;
      v.virt = true;
      v.src[0] = ie;
      v.src[1] = ia;
    }
  }
  if (!b.err.empty()) { err = b.err; return false; }
  // variable -> pair bit
  m.var_pb.assign((size_t) cnf.nvars + 1, -1);
  m.base.assign(m.pb.size(), M_ALL);
  m.base[0] = M_ZERO;
  if (m.pb_one >= 0) m.base[m.pb_one] = 0x8;
  for (size_t i = 1; i < m.pb.size(); i++) {
    const PairBit &p = m.pb[i];
    if (!p.f && !p.g && !p.d) continue; // not part of the CNF
    const int v[3] = {p.f, p.g, p.d};
    for (int r = 0; r < 3; r++) {
      if (v[r] <= 0 || v[r] > cnf.nvars) { err = "variable id out of range in model"; return false; }
      if (m.var_pb[v[r]] != -1) { err = "variable " + std::to_string(v[r]) + " belongs to two pair bits"; return false; }
      m.var_pb[v[r]] = (int) (4 * i + r);
    }
  }
  // uses
  std::vector<std::vector<uint32_t>> u(m.pb.size());
  for (size_t c = 0; c < m.cols.size(); c++) {
    for (int k = 0; k < 3; k++) u[m.cols[c].in[k]].push_back((uint32_t) c);
    u[m.cols[c].out].push_back((uint32_t) c);
  }
  for (size_t a = 0; a < m.adders.size(); a++) {
    const Adder &ad = m.adders[a];
    auto use = [&](int pb, int j) {
      if (j <= 31) u[pb].push_back(USE_ADDER | (uint32_t) a << 6 | (uint32_t) j);
    };
    for (int j = 0; j < 32; j++) {
      for (int k = 0; k < ad.n; k++) use(ad.op[k][j], j);
      use(ad.z[j], j);
      // A carry is an output of its column only; the carry it hands to the
      // next columns lives in the carry state of the dynamic programme.
      use(ad.t[j], j);
      if (ad.hasT >> j & 1) use(ad.T[j], j);
    }
  }
  m.use_begin.assign(m.pb.size() + 1, 0);
  for (size_t i = 0; i < m.pb.size(); i++) {
    std::sort(u[i].begin(), u[i].end());
    u[i].erase(std::unique(u[i].begin(), u[i].end()), u[i].end());
    m.use_begin[i + 1] = m.use_begin[i] + (uint32_t) u[i].size();
  }
  m.use.resize(m.use_begin.back());
  for (size_t i = 0; i < m.pb.size(); i++)
    std::copy(u[i].begin(), u[i].end(), m.use.begin() + m.use_begin[i]);
  m.use_begin[1] = m.use_begin[0]; // the constant pair bit triggers nothing
  // (its uses were stored first; drop them by rebuilding the offsets)
  {
    std::vector<uint32_t> nb(m.pb.size() + 1, 0), nu;
    for (size_t i = 0; i < m.pb.size(); i++) {
      nb[i] = (uint32_t) nu.size();
      if (i != 0) nu.insert(nu.end(), u[i].begin(), u[i].end());
    }
    nb[m.pb.size()] = (uint32_t) nu.size();
    m.use_begin.swap(nb); m.use.swap(nu);
  }
  return true;
}

std::string Model::describe() const {
  char b[256];
  size_t nv = 0, npb = 0;
  for (const Adder &a : adders) nv += a.virt;
  for (size_t i = 1; i < pb.size(); i++) npb += pb[i].f || pb[i].g || pb[i].d;
  snprintf(b, sizeof b, "%d steps, %s, %zu pair bits, %zu bit-slice columns, %zu additions + %zu derived relations",
           steps, free_start ? "free start (semi-free-start collision)" : "fixed IV",
           npb, cols.size(), adders.size() - nv, nv);
  return b;
}

// ---------------------------------------------------------------------------
// Model verification
// ---------------------------------------------------------------------------
namespace {
struct Verifier {
  const Cnf &cnf;
  std::vector<uint32_t> occ_begin, occ; // clauses by variable
  std::vector<int> loc;                 // var -> local index + 1
  long checked = 0, failed = 0;
  std::string first_fail;
  explicit Verifier(const Cnf &c) : cnf(c) {
    std::vector<uint32_t> cnt((size_t) c.nvars + 2, 0);
    for (size_t i = 0; i < c.nclauses(); i++)
      for (const int *l = &c.lits[c.begin[i]]; *l; l++) cnt[std::abs(*l) + 1]++;
    occ_begin.assign((size_t) c.nvars + 2, 0);
    for (int v = 1; v <= c.nvars + 1; v++) occ_begin[v] = occ_begin[v - 1] + cnt[v];
    occ.resize(occ_begin[(size_t) c.nvars + 1]);
    std::vector<uint32_t> fill(occ_begin.begin(), occ_begin.end());
    for (size_t i = 0; i < c.nclauses(); i++)
      for (const int *l = &c.lits[c.begin[i]]; *l; l++) occ[fill[std::abs(*l)]++] = (uint32_t) i;
    loc.assign((size_t) c.nvars + 1, 0);
  }
  // Do the clauses over exactly these variables imply `rel` (a predicate on
  // the assignment bitmask)?
  template <class Rel> bool implied(const std::vector<int> &vars, Rel rel) {
    const int k = (int) vars.size();
    for (int i = 0; i < k; i++) loc[vars[i]] = i + 1;
    std::vector<std::pair<uint32_t, uint32_t>> cl; // (pos mask, neg mask)
    for (int i = 0; i < k; i++) {
      int v = vars[i];
      for (uint32_t o = occ_begin[v]; o < occ_begin[v + 1]; o++) {
        const int *l = &cnf.lits[cnf.begin[occ[o]]];
        if (std::abs(*l) != v) continue; // count each clause once: at its first literal
        uint32_t pos = 0, neg = 0;
        bool inside = true;
        for (; *l; l++) {
          int li = loc[std::abs(*l)];
          if (!li) { inside = false; break; }
          (*l > 0 ? pos : neg) |= 1u << (li - 1);
        }
        if (inside) cl.push_back({pos, neg});
      }
    }
    bool ok = true;
    for (uint32_t a = 0; a < (1u << k) && ok; a++) {
      bool sat = true;
      for (auto &c : cl)
        if (!((a & c.first) | (~a & c.second))) { sat = false; break; }
      if (sat && !rel(a)) ok = false;
    }
    for (int i = 0; i < k; i++) loc[vars[i]] = 0;
    checked++;
    if (!ok) failed++;
    return ok;
  }
};
} // namespace

bool verify_model(const Cnf &cnf, const Model &m, std::string &report) {
  if (m.base.size() != m.pb.size() || m.base.empty() || m.base[0] != M_ZERO) {
    report = "invalid pair domains";
    return false;
  }
  Verifier V(cnf);
  auto fail = [&](const std::string &what) { if (V.first_fail.empty()) V.first_fail = what; };
  // d = f xor g for every pair bit that has all three variables
  for (size_t i = 1; i < m.pb.size(); i++) {
    const PairBit &p = m.pb[i];
    if (m.base[i] != ((int) i == m.pb_one ? 0x8 : M_ALL)) {
      V.failed++;
      fail("invalid initial pair domain");
    }
    if (!p.f && !p.g && !p.d) continue; // carry or constant of a derived relation
    if ((int) i == m.pb_one) { V.failed++; fail("constant one has CNF variables"); }
    if (!p.f || !p.g || !p.d) { V.failed++; fail("pair bit without three variables"); continue; }
    if (!V.implied({p.f, p.g, p.d}, [](uint32_t a) { return ((a ^ (a >> 1) ^ (a >> 2)) & 1) == 0; }))
      fail("d = f xor g not implied for variables " + std::to_string(p.f) + "," + std::to_string(p.g) + "," + std::to_string(p.d));
  }
  // bit-slice functions, in each computation
  for (size_t c = 0; c < m.cols.size(); c++) {
    const Fn3Col &col = m.cols[c];
    for (int copy = 0; copy < 2; copy++) {
      std::vector<int> vars; int idx[3] = {-1, -1, -1};
      for (int k = 0; k < 3; k++)
        if (col.in[k]) { idx[k] = (int) vars.size(); vars.push_back(copy ? m.pb[col.in[k]].g : m.pb[col.in[k]].f); }
      int oi = (int) vars.size();
      vars.push_back(copy ? m.pb[col.out].g : m.pb[col.out].f);
      int fn = col.fn;
      bool ok = V.implied(vars, [&](uint32_t a) {
        int x[3];
        for (int k = 0; k < 3; k++) x[k] = idx[k] < 0 ? 0 : (int) (a >> idx[k] & 1);
        return fn3_eval(fn, x[0], x[1], x[2]) == (int) (a >> oi & 1);
      });
      if (!ok) fail("bit-slice column " + std::to_string(c) + " (fn " + std::to_string(fn) + ") not implied by the CNF");
    }
  }
  // adder columns, in each computation
  for (size_t ai = 0; ai < m.adders.size(); ai++) {
    const Adder &ad = m.adders[ai];
    if (ad.virt) {
      // A derived relation is sound when the two real additions it comes
      // from are implied by the CNF (checked below, as ordinary additions)
      // and it is their exact arithmetic consequence.  Check the wiring and
      // the identity.
      V.checked++;
      bool ok = ad.kind == 'V' && ad.n == 5 && ad.neg == 0x1C && ad.src[0] >= 0 && ad.src[1] >= 0 &&
                (size_t) ad.src[0] < m.adders.size() && (size_t) ad.src[1] < m.adders.size();
      ok = ok && ad.hasT == UINT32_MAX && m.pb_one > 0 && (size_t) m.pb_one < m.pb.size();
      auto free_carry = [&](int id) {
        if (id <= 0 || (size_t) id >= m.pb.size() || id == m.pb_one) return false;
        const PairBit &p = m.pb[id];
        return !p.f && !p.g && !p.d && m.base[id] == M_ALL;
      };
      if (ok) {
        const Adder &E = m.adders[(size_t) ad.src[0]], &A = m.adders[(size_t) ad.src[1]];
        ok = E.kind == 'E' && A.kind == 'A' && !E.virt && !A.virt && E.step == ad.step && A.step == ad.step &&
             E.n == 2 && A.n == 3;
        for (int j = 0; ok && j < 32; j++) {
          int want_z = (AE_CONST >> j & 1) ? m.pb_one : 0;
          ok = E.op[1][j] == A.op[0][j]            // the shared T word
               && ad.op[0][j] == A.z[j] && ad.op[1][j] == E.op[0][j] && ad.op[2][j] == E.z[j]
               && ad.op[3][j] == A.op[1][j] && ad.op[4][j] == A.op[2][j]
               && ad.z[j] == want_z && free_carry(ad.t[j]) && free_carry(ad.T[j]);
        }
        // the identity itself, on pseudo-random words
        uint64_t x = 0x9E3779B97F4A7C15ULL ^ (uint64_t) ai;
        for (int it = 0; ok && it < 256; it++) {
          auto rnd = [&]() { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return (uint32_t) x; };
          uint32_t a0 = rnd(), t = rnd(), sg = rnd(), mj = rnd();
          uint32_t e4 = a0 + t, a4 = t + sg + mj;
          ok = (uint32_t) (a4 + a0 + ~e4 + ~sg + ~mj) == AE_CONST;
        }
      }
      if (!ok) { V.failed++; fail("derived relation of step " + std::to_string(ad.step) + " is not wired to its sources"); }
      continue;
    }
    if (ad.neg) { V.failed++; fail("real addition has complemented operands"); }
    for (int j = 0; j < 32; j++)
      for (int copy = 0; copy < 2; copy++) {
        auto var = [&](int pb) { return copy ? m.pb[pb].g : m.pb[pb].f; };
        std::vector<int> vars;
        for (int k = 0; k < ad.n; k++) vars.push_back(var(ad.op[k][j]));
        if (j >= 1) vars.push_back(var(ad.t[j - 1]));
        if (j >= 2 && (ad.hasT >> (j - 2) & 1)) vars.push_back(var(ad.T[j - 2]));
        const int nin = (int) vars.size();
        vars.push_back(var(ad.z[j]));
        vars.push_back(var(ad.t[j]));
        const bool hT = ad.hasT >> j & 1;
        if (hT) vars.push_back(var(ad.T[j]));
        bool ok = V.implied(vars, [&](uint32_t a) {
          int S = __builtin_popcount(a & ((1u << nin) - 1));
          int rhs = (int) (a >> nin & 1) + 2 * (int) (a >> (nin + 1) & 1) + (hT ? 4 * (int) (a >> (nin + 2) & 1) : 0);
          return S == rhs;
        });
        if (!ok) fail(std::string("addition ") + ad.kind + " step " + std::to_string(ad.step) + " column " + std::to_string(j) + " not implied by the CNF");
      }
  }
  char b[256];
  snprintf(b, sizeof b, "model check: %ld local relations, %ld not implied by the CNF", V.checked, V.failed);
  report = b;
  if (V.failed) report += " (first: " + V.first_fail + ")";
  return V.failed == 0;
}

} // namespace shaman
