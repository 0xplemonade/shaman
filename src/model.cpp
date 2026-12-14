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

bool build_nejati_model(const Cnf &cnf, Model &m, std::string &err, bool ae_relation,
                        bool elim_e2, bool comp7, bool ew_adder, bool w_elim, bool dual_e2) {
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
  m.step_meta.resize(R_W);
  for (int i = 0; i < R_W; i++) {
    for (int j = 0; j < 32; j++) {
      m.step_meta[i].sg0_col[j] = m.step_meta[i].sg1_col[j] = -1;
      m.step_meta[i].ch_col[j] = m.step_meta[i].maj_col[j] = -1;
      m.step_meta[i].s0_col[j] = m.step_meta[i].s1_col[j] = -1;
    }
  }
  for (int k = S0; k < R + 4; k++) { m.A[k] = b.word("A", k); m.E[k] = b.word("E", k); }
  for (int i = 0; i < R_W; i++) m.W[i] = b.word("W", i);
  std::vector<WordPB> all_s0(R_W), all_s1(R_W);
  std::vector<int> add_W(R_W, -1);
  for (int i = 16; i < R_W; i++) {
    WordPB s0 = b.word("s0", i), s1 = b.word("s1", i);
    all_s0[i] = s0; all_s1[i] = s1;
    WordPB r0 = b.word("add.W.r0", i), r1 = b.word("add.W.r1", i);
    const WordPB &x = m.W[i - 15], &y = m.W[i - 2];
    XorSys xs0, xs1;
    for (int j = 0; j < 32; j++) {
      xs0.col[j] = (int) m.cols.size();
      m.step_meta[i].s0_col[j] = xs0.col[j];
      b.xor3(s0, j, x[(j + 7) % 32], x[(j + 18) % 32], j < 29 ? x[j + 3] : 0);
      xs1.col[j] = (int) m.cols.size();
      m.step_meta[i].s1_col[j] = xs1.col[j];
      b.xor3(s1, j, y[(j + 17) % 32], y[(j + 19) % 32], j < 22 ? y[j + 10] : 0);
    }
    m.xsys.push_back(xs0);
    m.xsys.push_back(xs1);
    add_W[i] = (int) m.adders.size();
    b.adder('W', i, m.W[i], {&m.W[i - 16], &s0, &m.W[i - 7], &s1}, r0, &r1);
  }
  if (w_elim) {
    // Lean-4 `sha256_w_step_delta_sound` & `sha256_w_elim_delta_sound` (Gc2BitSound.lean):
    // 1. Single-step 5-word W delta (strips common W[0..8], W[15..16], W[20..24] out of reasons!):
    //    Delta(W[i]) - Delta(W[i-16]) - Delta(s0[i]) - Delta(W[i-7]) - Delta(s1[i]) == 0
    for (int i = 16; i < R_W; i++) {
      DeltaRel dr{};
      dr.kind = 'w'; dr.step = i; dr.n = 5; dr.neg = 0x1E; dr.nsrc = 1;
      dr.src[0] = add_W[i];
      for (int j = 0; j < 32; j++) {
        dr.op[0][j] = m.W[i][j];
        dr.op[1][j] = m.W[i - 16][j];
        dr.op[2][j] = all_s0[i][j];
        dr.op[3][j] = m.W[i - 7][j];
        dr.op[4][j] = all_s1[i][j];
      }
      m.deltas.push_back(dr);
    }
    // 2. 2-step W[i-7]-eliminated 8-word delta (e.g. i=24 => Delta(s0(W[9])) + Delta(W[10]) == 0):
    for (int i = 23; i < R_W; i++) {
      DeltaRel dr{};
      dr.kind = 'x'; dr.step = i; dr.n = 8; dr.neg = 0xFE; dr.nsrc = 2;
      dr.src[0] = add_W[i]; dr.src[1] = add_W[i - 7];
      for (int j = 0; j < 32; j++) {
        dr.op[0][j] = m.W[i][j];
        dr.op[1][j] = m.W[i - 16][j];
        dr.op[2][j] = all_s0[i][j];
        dr.op[3][j] = all_s1[i][j];
        dr.op[4][j] = m.W[i - 23][j];
        dr.op[5][j] = all_s0[i - 7][j];
        dr.op[6][j] = m.W[i - 14][j];
        dr.op[7][j] = all_s1[i - 7][j];
      }
      m.deltas.push_back(dr);
    }
    // 3. 2-step W[i-16]-eliminated 8-word delta (e.g. i=33 => Delta(W[10])+Delta(s0(W[18]))==0, i=35 => Delta(W[12])+Delta(s1(W[17]))+Delta(W[28])==0):
    for (int i = 32; i < R_W; i++) {
      DeltaRel dr{};
      dr.kind = 'y'; dr.step = i; dr.n = 8; dr.neg = 0xFE; dr.nsrc = 2;
      dr.src[0] = add_W[i]; dr.src[1] = add_W[i - 16];
      for (int j = 0; j < 32; j++) {
        dr.op[0][j] = m.W[i][j];
        dr.op[1][j] = all_s0[i][j];
        dr.op[2][j] = m.W[i - 7][j];
        dr.op[3][j] = all_s1[i][j];
        dr.op[4][j] = m.W[i - 32][j];
        dr.op[5][j] = all_s0[i - 16][j];
        dr.op[6][j] = m.W[i - 23][j];
        dr.op[7][j] = all_s1[i - 16][j];
      }
      m.deltas.push_back(dr);
    }
  }
  std::vector<WordPB> all_sg0(R), all_sg1(R), all_ch(R), all_maj(R), all_K(R);
  for (int i = S0; i < R; i++) {
    WordPB sg0 = b.word("sigma0", i), sg1 = b.word("sigma1", i);
    WordPB ifw = b.word("if", i), majw = b.word("maj", i);
    WordPB Tw = b.word("T", i), Kw = b.word("K", i);
    all_sg0[i] = sg0; all_sg1[i] = sg1; all_ch[i] = ifw; all_maj[i] = majw; all_K[i] = Kw;
    WordPB tr0 = b.word("add.T.r0", i), tr1 = b.word("add.T.r1", i);
    WordPB er0 = b.word("add.E.r0", i);
    WordPB ar0 = b.word("add.A.r0", i), ar1 = b.word("add.A.r1", i);
    const WordPB &a3 = m.A[i + 3], &a2 = m.A[i + 2], &a1 = m.A[i + 1];
    const WordPB &e3 = m.E[i + 3], &e2 = m.E[i + 2], &e1 = m.E[i + 1];
    XorSys xg0, xg1;
    for (int j = 0; j < 32; j++) {
      xg0.col[j] = (int) m.cols.size();
      m.step_meta[i].sg0_col[j] = xg0.col[j];
      b.xor3(sg0, j, a3[(j + 2) % 32], a3[(j + 13) % 32], a3[(j + 22) % 32]);
      xg1.col[j] = (int) m.cols.size();
      m.step_meta[i].sg1_col[j] = xg1.col[j];
      b.xor3(sg1, j, e3[(j + 6) % 32], e3[(j + 11) % 32], e3[(j + 25) % 32]);
      Fn3Col c; c.fn = FN_CH; c.in[0] = e3[j]; c.in[1] = e2[j]; c.in[2] = e1[j]; c.out = ifw[j];
      m.step_meta[i].ch_col[j] = (int) m.cols.size();
      m.cols.push_back(c);
      c.fn = FN_MAJ; c.in[0] = a3[j]; c.in[1] = a2[j]; c.in[2] = a1[j]; c.out = majw[j];
      m.step_meta[i].maj_col[j] = (int) m.cols.size();
      m.cols.push_back(c);
    }
    m.xsys.push_back(xg0);
    m.xsys.push_back(xg1);
    m.step_meta[i].add_T = (int) m.adders.size();
    b.adder('T', i, Tw, {&m.E[i], &sg1, &ifw, &Kw, &m.W[i]}, tr0, &tr1);
    m.step_meta[i].add_E = (int) m.adders.size();
    b.adder('E', i, m.E[i + 4], {&m.A[i], &Tw}, er0, nullptr);
    m.step_meta[i].add_A = (int) m.adders.size();
    b.adder('A', i, m.A[i + 4], {&Tw, &sg0, &majw}, ar0, &ar1);
    if (ae_relation) {
      // A[i+4] + A[i] + ~E[i+4] + ~Sigma0 + ~Maj = -3  (mod 2^32)
      const int ia = m.step_meta[i].add_A, ie = m.step_meta[i].add_E;
      WordPB vt, vT, cz;
      for (int j = 0; j < 32; j++) {
        vt[j] = b.virtual_pb();
        vT[j] = b.virtual_pb();
        cz[j] = (AE_CONST >> j & 1) ? b.one_pb() : 0;
      }
      m.step_meta[i].add_V = (int) m.adders.size();
      b.adder('V', i, cz, {&m.A[i + 4], &m.A[i], &m.E[i + 4], &sg0, &majw}, vt, &vT);
      Adder &v = m.adders.back();
      v.neg = 0x1C;
      v.virt = true;
      v.src[0] = ie;
      v.src[1] = ia;
    }
  }
  if (elim_e2) {
    // Lean-4 `sha256_2step_elim_e_sound`:
    //   Delta(E[i+8]) - 2*Delta(A[i+4]) - Delta(A[i]) + Delta(sg0[i]) + Delta(maj[i])
    //     - Delta(W[i+4]) - Delta(sg1[i+4]) - Delta(ch[i+4]) == 0 (mod 2^32)
    for (int i = S0; i + 4 < R; i++) {
      DeltaRel dr{};
      dr.kind = '2';
      dr.step = i;
      dr.n = 8;
      dr.neg = 0xE6; // bits 1,2,5,6,7 negated
      dr.nsrc = 4;
      dr.src[0] = m.step_meta[i].add_E;
      dr.src[1] = m.step_meta[i].add_A;
      dr.src[2] = m.step_meta[i + 4].add_T;
      dr.src[3] = m.step_meta[i + 4].add_E;
      for (int j = 0; j < 32; j++) {
        dr.op[0][j] = m.E[i + 8][j];
        dr.op[1][j] = (j == 0) ? 0 : m.A[i + 4][j - 1];
        dr.op[2][j] = m.A[i][j];
        dr.op[3][j] = all_sg0[i][j];
        dr.op[4][j] = all_maj[i][j];
        dr.op[5][j] = m.W[i + 4][j];
        dr.op[6][j] = all_sg1[i + 4][j];
        dr.op[7][j] = all_ch[i + 4][j];
        dr.kword_pb[j] = all_K[i + 4][j];
      }
      m.deltas.push_back(dr);
    }
  }
  if (dual_e2) {
    // 2-step dual-E-eliminated 10-word signed-delta relation (all +-1 coefficients!):
    //   Delta(A[i+8]) - Delta(A[i+4]) - Delta(A[i]) - Delta(sg0[i+4]) - Delta(maj[i+4])
    //     + Delta(sg0[i]) + Delta(maj[i]) - Delta(sg1[i+4]) - Delta(ch[i+4]) - Delta(W[i+4]) == 0 (mod 2^32)
    // Eliminates BOTH E[i+4] and T[i], T[i+4] directly into A[i+8]; collapses to a 4-word (or 2-word!)
    // root invariant on zero-A-spine CNFs.
    for (int i = S0; i + 4 < R; i++) {
      DeltaRel dr{};
      dr.kind = 'D';
      dr.step = i;
      dr.n = 10;
      dr.neg = 0x39Eu; // bits 1,2,3,4,7,8,9 negated
      dr.nsrc = 4;
      dr.src[0] = m.step_meta[i].add_E;
      dr.src[1] = m.step_meta[i].add_A;
      dr.src[2] = m.step_meta[i + 4].add_T;
      dr.src[3] = m.step_meta[i + 4].add_A;
      for (int j = 0; j < 32; j++) {
        dr.op[0][j] = m.A[i + 8][j];
        dr.op[1][j] = m.A[i + 4][j];
        dr.op[2][j] = m.A[i][j];
        dr.op[3][j] = all_sg0[i + 4][j];
        dr.op[4][j] = all_maj[i + 4][j];
        dr.op[5][j] = all_sg0[i][j];
        dr.op[6][j] = all_maj[i][j];
        dr.op[7][j] = all_sg1[i + 4][j];
        dr.op[8][j] = all_ch[i + 4][j];
        dr.op[9][j] = m.W[i + 4][j];
        dr.kword_pb[j] = all_K[i + 4][j];
      }
      m.deltas.push_back(dr);
    }
  }
  if (comp7) {
    // Lean-4 `sha256_comp_delta_7word_sound`:
    //   Delta(E[i]) + Delta(sg1[i]) + Delta(ch[i]) + Delta(W[i])
    //     + Delta(sg0[i]) + Delta(maj[i]) - Delta(A[i+4]) == 0 (mod 2^32)
    for (int i = S0; i < R; i++) {
      DeltaRel dr{};
      dr.kind = '7';
      dr.step = i;
      dr.n = 7;
      dr.neg = 0x40; // bit 6 (-A[i+4]) negated
      dr.nsrc = 2;
      dr.src[0] = m.step_meta[i].add_T;
      dr.src[1] = m.step_meta[i].add_A;
      for (int j = 0; j < 32; j++) {
        dr.op[0][j] = m.E[i][j];
        dr.op[1][j] = all_sg1[i][j];
        dr.op[2][j] = all_ch[i][j];
        dr.op[3][j] = m.W[i][j];
        dr.op[4][j] = all_sg0[i][j];
        dr.op[5][j] = all_maj[i][j];
        dr.op[6][j] = m.A[i + 4][j];
        dr.kword_pb[j] = all_K[i][j];
      }
      m.deltas.push_back(dr);
    }
  }
  if (ew_adder) {
    // Exact 6-operand derived EW relation eliminating T[i] between Eq1 (add_T) and Eq2 (add_E):
    //   A[i] + E[i] + sg1[i] + ch[i] + K[i] + W[i] == E[i+4]  (mod 2^32)
    for (int i = S0; i < R; i++) {
      EwRel er{};
      er.step = i;
      er.src[0] = m.step_meta[i].add_T;
      er.src[1] = m.step_meta[i].add_E;
      for (int j = 0; j < 32; j++) {
        er.op[0][j] = m.A[i][j];
        er.op[1][j] = m.E[i][j];
        er.op[2][j] = all_sg1[i][j];
        er.op[3][j] = all_ch[i][j];
        er.op[4][j] = all_K[i][j];
        er.op[5][j] = m.W[i][j];
        er.z[j] = m.E[i + 4][j];
      }
      m.ews.push_back(er);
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
  std::string extra;
  if (!deltas.empty()) extra += " + " + std::to_string(deltas.size()) + " delta relations";
  if (!ews.empty()) extra += " + " + std::to_string(ews.size()) + " EW virtual adders";
  snprintf(b, sizeof b, "%d steps, %s, %zu pair bits, %zu bit-slice columns, %zu additions + %zu derived relations%s",
           steps, free_start ? "free start (semi-free-start collision)" : "fixed IV",
           npb, cols.size(), adders.size() - nv, nv, extra.c_str());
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
  // Lean-4 derived signed-delta relations
  for (size_t di = 0; di < m.deltas.size(); di++) {
    const DeltaRel &dr = m.deltas[di];
    V.checked++;
    bool ok = false;
    if (dr.kind == '2' && dr.n == 8 && dr.neg == 0xE6 && dr.nsrc == 4) {
      ok = true;
      for (int k = 0; k < 4; k++)
        if (dr.src[k] < 0 || (size_t) dr.src[k] >= m.adders.size()) ok = false;
      if (ok) {
        const Adder &Ei = m.adders[(size_t) dr.src[0]], &Ai = m.adders[(size_t) dr.src[1]];
        const Adder &Tp = m.adders[(size_t) dr.src[2]], &Ep = m.adders[(size_t) dr.src[3]];
        ok = !Ei.virt && !Ai.virt && !Tp.virt && !Ep.virt
             && Ei.kind == 'E' && Ai.kind == 'A' && Tp.kind == 'T' && Ep.kind == 'E'
             && Ei.step == dr.step && Ai.step == dr.step && Tp.step == dr.step + 4 && Ep.step == dr.step + 4
             && Ei.n == 2 && Ai.n == 3 && Tp.n == 5 && Ep.n == 2;
        for (int j = 0; ok && j < 32; j++) {
          ok = Ei.op[1][j] == Ai.op[0][j]         // shared T[i]
               && Ei.z[j] == Tp.op[0][j]          // eliminated E[i+4]
               && Tp.z[j] == Ep.op[1][j]          // shared T[i+4]
               && Ai.z[j] == Ep.op[0][j]          // shared A[i+4] (coeff 2)
               && dr.op[0][j] == Ep.z[j]
               && dr.op[1][j] == (j == 0 ? 0 : Ai.z[j - 1])
               && dr.op[2][j] == Ei.op[0][j]
               && dr.op[3][j] == Ai.op[1][j]
               && dr.op[4][j] == Ai.op[2][j]
               && dr.op[5][j] == Tp.op[4][j]
               && dr.op[6][j] == Tp.op[1][j]
               && dr.op[7][j] == Tp.op[2][j]
               && dr.kword_pb[j] == Tp.op[3][j];
        }
        // Check that K[i+4]_f == K[i+4]_g is implied by the CNF
        for (int j = 0; ok && j < 32; j++) {
          const PairBit &kp = m.pb[(size_t) dr.kword_pb[j]];
          if (!kp.f || !kp.g || !V.implied({kp.f, kp.g}, [](uint32_t a) { return ((a & 1) == ((a >> 1) & 1)); }))
            ok = false;
        }
        // Check algebraic identity on pseudo-random words
        uint64_t x = 0xD1B54A32D192ED03ULL ^ (uint64_t) di;
        for (int it = 0; ok && it < 256; it++) {
          auto rnd = [&]() { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return (uint32_t) x; };
          uint32_t a0L = rnd(), t1L = rnd(), s0L = rnd(), mjL = rnd(), s1pL = rnd(), chpL = rnd(), w4L = rnd();
          uint32_t a0R = rnd(), t1R = rnd(), s0R = rnd(), mjR = rnd(), s1pR = rnd(), chpR = rnd(), w4R = rnd();
          uint32_t k4 = rnd();
          uint32_t e4L = a0L + t1L, a4L = t1L + s0L + mjL, e8L = a4L + (e4L + s1pL + chpL + k4 + w4L);
          uint32_t e4R = a0R + t1R, a4R = t1R + s0R + mjR, e8R = a4R + (e4R + s1pR + chpR + k4 + w4R);
          uint32_t chk = (e8L - e8R) - 2u * (a4L - a4R) - (a0L - a0R) + (s0L - s0R) + (mjL - mjR)
                       - (w4L - w4R) - (s1pL - s1pR) - (chpL - chpR);
          ok = chk == 0u;
        }
      }
    } else if (dr.kind == 'D' && dr.n == 10 && dr.neg == 0x39Eu && dr.nsrc == 4) {
      ok = true;
      for (int k = 0; k < 4; k++)
        if (dr.src[k] < 0 || (size_t) dr.src[k] >= m.adders.size()) ok = false;
      if (ok) {
        const Adder &Ei = m.adders[(size_t) dr.src[0]], &Ai = m.adders[(size_t) dr.src[1]];
        const Adder &Tp = m.adders[(size_t) dr.src[2]], &Ap = m.adders[(size_t) dr.src[3]];
        ok = !Ei.virt && !Ai.virt && !Tp.virt && !Ap.virt
             && Ei.kind == 'E' && Ai.kind == 'A' && Tp.kind == 'T' && Ap.kind == 'A'
             && Ei.step == dr.step && Ai.step == dr.step && Tp.step == dr.step + 4 && Ap.step == dr.step + 4
             && Ei.n == 2 && Ai.n == 3 && Tp.n == 5 && Ap.n == 3;
        for (int j = 0; ok && j < 32; j++) {
          ok = Ei.op[1][j] == Ai.op[0][j]         // shared T[i]
               && Ei.z[j] == Tp.op[0][j]          // eliminated E[i+4]
               && Tp.z[j] == Ap.op[0][j]          // eliminated T[i+4]
               && dr.op[0][j] == Ap.z[j]          // +A[i+8]
               && dr.op[1][j] == Ai.z[j]          // -A[i+4]
               && dr.op[2][j] == Ei.op[0][j]      // -A[i]
               && dr.op[3][j] == Ap.op[1][j]      // -sg0[i+4]
               && dr.op[4][j] == Ap.op[2][j]      // -maj[i+4]
               && dr.op[5][j] == Ai.op[1][j]      // +sg0[i]
               && dr.op[6][j] == Ai.op[2][j]      // +maj[i]
               && dr.op[7][j] == Tp.op[1][j]      // -sg1[i+4]
               && dr.op[8][j] == Tp.op[2][j]      // -ch[i+4]
               && dr.op[9][j] == Tp.op[4][j]      // -W[i+4]
               && dr.kword_pb[j] == Tp.op[3][j];  // K[i+4]
        }
        for (int j = 0; ok && j < 32; j++) {
          const PairBit &kp = m.pb[(size_t) dr.kword_pb[j]];
          if (!kp.f || !kp.g || !V.implied({kp.f, kp.g}, [](uint32_t a) { return ((a & 1) == ((a >> 1) & 1)); }))
            ok = false;
        }
        uint64_t x = 0x517CC1B727220A95ULL ^ (uint64_t) di;
        for (int it = 0; ok && it < 256; it++) {
          auto rnd = [&]() { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return (uint32_t) x; };
          uint32_t a0L = rnd(), t1L = rnd(), s0L = rnd(), mjL = rnd(), s1pL = rnd(), chpL = rnd(), w4L = rnd(), s0pL = rnd(), mjpL = rnd();
          uint32_t a0R = rnd(), t1R = rnd(), s0R = rnd(), mjR = rnd(), s1pR = rnd(), chpR = rnd(), w4R = rnd(), s0pR = rnd(), mjpR = rnd();
          uint32_t k4 = rnd();
          uint32_t e4L = a0L + t1L, a4L = t1L + s0L + mjL, a8L = (e4L + s1pL + chpL + k4 + w4L) + s0pL + mjpL;
          uint32_t e4R = a0R + t1R, a4R = t1R + s0R + mjR, a8R = (e4R + s1pR + chpR + k4 + w4R) + s0pR + mjpR;
          uint32_t chk = (a8L - a8R) - (a4L - a4R) - (a0L - a0R) - (s0pL - s0pR) - (mjpL - mjpR)
                       + (s0L - s0R) + (mjL - mjR) - (s1pL - s1pR) - (chpL - chpR) - (w4L - w4R);
          ok = chk == 0u;
        }
      }
    } else if (dr.kind == '7' && dr.n == 7 && dr.neg == 0x40 && dr.nsrc == 2) {
      ok = true;
      for (int k = 0; k < 2; k++)
        if (dr.src[k] < 0 || (size_t) dr.src[k] >= m.adders.size()) ok = false;
      if (ok) {
        const Adder &Ti = m.adders[(size_t) dr.src[0]], &Ai = m.adders[(size_t) dr.src[1]];
        ok = !Ti.virt && !Ai.virt && Ti.kind == 'T' && Ai.kind == 'A'
             && Ti.step == dr.step && Ai.step == dr.step && Ti.n == 5 && Ai.n == 3;
        for (int j = 0; ok && j < 32; j++) {
          ok = Ti.z[j] == Ai.op[0][j]             // eliminated T[i]
               && dr.op[0][j] == Ti.op[0][j]
               && dr.op[1][j] == Ti.op[1][j]
               && dr.op[2][j] == Ti.op[2][j]
               && dr.op[3][j] == Ti.op[4][j]
               && dr.op[4][j] == Ai.op[1][j]
               && dr.op[5][j] == Ai.op[2][j]
               && dr.op[6][j] == Ai.z[j]
               && dr.kword_pb[j] == Ti.op[3][j];
        }
        for (int j = 0; ok && j < 32; j++) {
          const PairBit &kp = m.pb[(size_t) dr.kword_pb[j]];
          if (!kp.f || !kp.g || !V.implied({kp.f, kp.g}, [](uint32_t a) { return ((a & 1) == ((a >> 1) & 1)); }))
            ok = false;
        }
        uint64_t x = 0x94D049BB133111EBULL ^ (uint64_t) di;
        for (int it = 0; ok && it < 256; it++) {
          auto rnd = [&]() { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return (uint32_t) x; };
          uint32_t eL = rnd(), s1L = rnd(), chL = rnd(), wL = rnd(), s0L = rnd(), mjL = rnd();
          uint32_t eR = rnd(), s1R = rnd(), chR = rnd(), wR = rnd(), s0R = rnd(), mjR = rnd();
          uint32_t k0 = rnd();
          uint32_t a4L = (eL + s1L + chL + k0 + wL) + s0L + mjL;
          uint32_t a4R = (eR + s1R + chR + k0 + wR) + s0R + mjR;
          uint32_t chk = (eL - eR) + (s1L - s1R) + (chL - chR) + (wL - wR) + (s0L - s0R) + (mjL - mjR) - (a4L - a4R);
          ok = chk == 0u;
        }
      }
    } else if (dr.kind == 'w' && dr.n == 5 && dr.neg == 0x1E && dr.nsrc == 1 &&
               dr.src[0] >= 0 && (size_t) dr.src[0] < m.adders.size()) {
      const Adder &Wi = m.adders[(size_t) dr.src[0]];
      ok = !Wi.virt && Wi.kind == 'W' && Wi.step == dr.step && Wi.n == 4;
      for (int j = 0; ok && j < 32; j++) {
        ok = dr.op[0][j] == Wi.z[j] && dr.op[1][j] == Wi.op[0][j] &&
             dr.op[2][j] == Wi.op[1][j] && dr.op[3][j] == Wi.op[2][j] && dr.op[4][j] == Wi.op[3][j];
      }
    } else if ((dr.kind == 'x' || dr.kind == 'y') && dr.n == 8 && dr.neg == 0xFE && dr.nsrc == 2 &&
               dr.src[0] >= 0 && dr.src[1] >= 0 &&
               (size_t) dr.src[0] < m.adders.size() && (size_t) dr.src[1] < m.adders.size()) {
      const Adder &Wi = m.adders[(size_t) dr.src[0]], &Wm = m.adders[(size_t) dr.src[1]];
      const int shift = (dr.kind == 'x') ? 7 : 16;
      ok = !Wi.virt && !Wm.virt && Wi.kind == 'W' && Wm.kind == 'W' &&
           Wi.step == dr.step && Wm.step == dr.step - shift && Wi.n == 4 && Wm.n == 4;
      for (int j = 0; ok && j < 32; j++) {
        if (dr.kind == 'x') {
          ok = Wm.z[j] == Wi.op[2][j] &&
               dr.op[0][j] == Wi.z[j] && dr.op[1][j] == Wi.op[0][j] &&
               dr.op[2][j] == Wi.op[1][j] && dr.op[3][j] == Wi.op[3][j] &&
               dr.op[4][j] == Wm.op[0][j] && dr.op[5][j] == Wm.op[1][j] &&
               dr.op[6][j] == Wm.op[2][j] && dr.op[7][j] == Wm.op[3][j];
        } else {
          ok = Wm.z[j] == Wi.op[0][j] &&
               dr.op[0][j] == Wi.z[j] && dr.op[1][j] == Wi.op[1][j] &&
               dr.op[2][j] == Wi.op[2][j] && dr.op[3][j] == Wi.op[3][j] &&
               dr.op[4][j] == Wm.op[0][j] && dr.op[5][j] == Wm.op[1][j] &&
               dr.op[6][j] == Wm.op[2][j] && dr.op[7][j] == Wm.op[3][j];
        }
      }
    }
    if (!ok) { V.failed++; fail("delta relation " + std::string(1, dr.kind) + " of step " + std::to_string(dr.step) + " not verified"); }
  }
  // Exact 6-operand derived EW virtual adders
  for (size_t ei = 0; ei < m.ews.size(); ei++) {
    const EwRel &er = m.ews[ei];
    V.checked++;
    bool ok = er.src[0] >= 0 && er.src[1] >= 0 &&
              (size_t) er.src[0] < m.adders.size() && (size_t) er.src[1] < m.adders.size();
    if (ok) {
      const Adder &Ti = m.adders[(size_t) er.src[0]], &Ei = m.adders[(size_t) er.src[1]];
      ok = !Ti.virt && !Ei.virt && Ti.kind == 'T' && Ei.kind == 'E' &&
           Ti.step == er.step && Ei.step == er.step && Ti.n == 5 && Ei.n == 2;
      for (int j = 0; ok && j < 32; j++) {
        ok = Ti.z[j] == Ei.op[1][j] &&
             er.op[0][j] == Ei.op[0][j] &&
             er.op[1][j] == Ti.op[0][j] &&
             er.op[2][j] == Ti.op[1][j] &&
             er.op[3][j] == Ti.op[2][j] &&
             er.op[4][j] == Ti.op[3][j] &&
             er.op[5][j] == Ti.op[4][j] &&
             er.z[j] == Ei.z[j];
      }
      uint64_t x = 0xA5A55A5AF00DFACEULL ^ (uint64_t) ei;
      for (int it = 0; ok && it < 256; it++) {
        auto rnd = [&]() { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return (uint32_t) x; };
        uint32_t a0 = rnd(), e0 = rnd(), sg1 = rnd(), ch = rnd(), k0 = rnd(), w0 = rnd();
        uint32_t t1 = e0 + sg1 + ch + k0 + w0;
        uint32_t e4 = a0 + t1;
        ok = (uint32_t) (a0 + e0 + sg1 + ch + k0 + w0) == e4;
      }
    }
    if (!ok) { V.failed++; fail("EW virtual adder of step " + std::to_string(er.step) + " not verified"); }
  }
  char b[256];
  snprintf(b, sizeof b, "model check: %ld local relations, %ld not implied by the CNF", V.checked, V.failed);
  report = b;
  if (V.failed) report += " (first: " + V.first_fail + ")";
  return V.failed == 0;
}

} // namespace shaman
