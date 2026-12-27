#include "model.hpp"
#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>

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
        std::string line(p, e);
        if (line.size() >= 4 && line[0] == 'c' && line[1] == ' ' && line[2] == 'q' && line[3] == '_') {
          q_lines.push_back(line);
        } else if (line.size() >= 8 && line.compare(0, 8, "c fiber_") == 0) {
          std::istringstream iss(line);
          std::string ctok, tag;
          iss >> ctok >> tag;
          if (tag == "fiber_meta") {
            std::string k, v;
            if (iss >> k) {
              std::getline(iss, v);
              size_t st = v.find_first_not_of(" \t\r");
              v = (st == std::string::npos) ? "" : v.substr(st);
              while (!v.empty() && (v.back() == '\r' || v.back() == ' ' || v.back() == '\t')) v.pop_back();
              fiber.meta.emplace_back(std::move(k), std::move(v));
            }
          } else if (tag == "fiber_trunk") {
            FiberTrunkSpec tw;
            if (iss >> tw.name) {
              std::string tok;
              int bit = 0;
              bool ok_tok = true;
              bool has_w = false;
              while (iss >> tok) {
                if (tok[0] == '#') break;
                if (tok.rfind("role=", 0) == 0) {
                  std::string rv = tok.substr(5);
                  if (rv == "cut") tw.role = 0;
                  else if (rv == "free") tw.role = 1;
                  else { ok_tok = false; break; }
                  continue;
                }
                if (has_w) { ok_tok = false; break; }
                if (bit == 0 && (tok[0] == 'W' || tok[0] == 'w') && tok.size() > 1) {
                  char *endp = nullptr;
                  errno = 0;
                  long base_v = strtol(tok.c_str() + 1, &endp, 10);
                  if (errno || endp == tok.c_str() + 1 || *endp != '\0' || base_v <= 0 ||
                      base_v + 31 > INT_MAX - 1) {
                    ok_tok = false;
                    break;
                  }
                  for (int j = 0; j < 32; j++) tw.vars[(size_t) j] = (int32_t) (base_v + j);
                  bit = 32;
                  has_w = true;
                  continue;
                }
                if (bit >= 32) { ok_tok = false; break; }
                char *endp = nullptr;
                errno = 0;
                long vid = strtol(tok.c_str(), &endp, 10);
                if (errno || endp == tok.c_str() || *endp != '\0' || vid < 0 || vid > INT_MAX - 1) {
                  ok_tok = false;
                  break;
                }
                tw.vars[(size_t) bit++] = (int32_t) vid;
              }
              if (ok_tok && bit > 0) fiber.trunks.push_back(std::move(tw));
              else fiber.parse_errors.push_back("bad c fiber_trunk directive: " + line);
            } else {
              fiber.parse_errors.push_back("bad c fiber_trunk directive (missing name): " + line);
            }
          } else if (tag == "fiber_trigger") {
            long tid = -1;
            if (iss >> tid && tid >= 0 && tid < 64) {
              FiberTriggerSpec tr;
              tr.id = (uint32_t) tid;
              std::string wn;
              while (iss >> wn) {
                if (wn[0] == '#') break;
                tr.word_names.push_back(std::move(wn));
              }
              if (!tr.word_names.empty()) fiber.triggers.push_back(std::move(tr));
              else fiber.parse_errors.push_back("bad c fiber_trigger directive (no words): " + line);
            } else {
              fiber.parse_errors.push_back("bad c fiber_trigger directive: " + line);
            }
          }
        } else {
          char name[128]; long num;
          if (sscanf(line.c_str(), "c %127s %ld", name, &num) == 2 && num >= 0 && num < INT_MAX - 64)
            names[name] = num;
        }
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
    if (ops.size() > 5) {
      fprintf(stderr, "shaman: fatal: adder arity > 5 (%zu)\n", ops.size());
      std::abort();
    }
    Adder a{};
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

static bool parse_hex_u32(const std::string &s, uint32_t &out) {
  if (s.empty()) return false;
  char *ep = nullptr;
  errno = 0;
  unsigned long v = strtoul(s.c_str(), &ep, 16);
  if (errno || ep == s.c_str() || *ep != '\0' || v > 0xFFFFFFFFUL) return false;
  out = (uint32_t) v;
  return true;
}

static bool apply_q_directives(const Cnf &cnf, Model &m, std::string &err,
                               std::map<std::string, WordPB> &words,
                               std::map<int, int> &unified_pb,
                               std::map<std::pair<int, int>, int> &active_pb) {
  std::map<int, int> diff1_pb;                    // v -> pb_id (base=0x6, g=~f)
  std::map<std::pair<int, int>, int> vx_pb;       // (v, x) -> pb_id (base=M_ALL, g=v^x)
  std::map<std::pair<int, int>, int> constf_pb;   // (f_bit 0|1, x) -> pb_id (base=0x5|0xA)
  auto virtual_pb = [&](Mask bm = M_ALL) -> int {
    int id = (int) m.pb.size();
    m.pb.push_back(PairBit());
    m.base.push_back(bm);
    return id;
  };
  auto const_pb = [&](int mode) -> int {
    // pairtab.hpp encodes k = x + 2*x' (x=L, x'=R):
    //   mode 0 = (0,0) = '0' -> 0x1 (pb 0)
    //   mode 1 = (0,1) = 'n' -> k=2 -> 0x4
    //   mode 2 = (1,0) = 'u' -> k=1 -> 0x2
    //   mode 3 = (1,1) = '1' -> k=3 -> 0x8
    if (mode == 0) return 0;
    if (mode == 1) { if (m.pb_n < 0) m.pb_n = virtual_pb(0x4); return m.pb_n; }
    if (mode == 2) { if (m.pb_u < 0) m.pb_u = virtual_pb(0x2); return m.pb_u; }
    if (m.pb_one < 0) m.pb_one = virtual_pb(0x8);
    return m.pb_one;
  };
  auto get_unified_pb = [&](int v) -> int {
    auto it = unified_pb.find(v);
    if (it != unified_pb.end()) return it->second;
    int id = (int) m.pb.size();
    m.pb.push_back(PairBit{v, 0, 0});
    m.base.push_back(0x9); // M_EQ = {00, 11}
    unified_pb[v] = id;
    return id;
  };
  auto get_diff1_pb = [&](int v) -> int {
    auto it = diff1_pb.find(v);
    if (it != diff1_pb.end()) return it->second;
    int id = (int) m.pb.size();
    m.pb.push_back(PairBit{v, 0, 0});
    m.base.push_back(0x6); // M_DIFF = {10, 01}
    diff1_pb[v] = id;
    return id;
  };
  auto get_vx_pb = [&](int v, int x) -> int {
    auto key = std::make_pair(v, x);
    auto it = vx_pb.find(key);
    if (it != vx_pb.end()) return it->second;
    int id = (int) m.pb.size();
    m.pb.push_back(PairBit{v, 0, x});
    m.base.push_back(M_ALL);
    vx_pb[key] = id;
    return id;
  };
  auto get_constf_pb = [&](int fbit, int x) -> int {
    auto key = std::make_pair(fbit, x);
    auto it = constf_pb.find(key);
    if (it != constf_pb.end()) return it->second;
    int id = (int) m.pb.size();
    m.pb.push_back(PairBit{0, 0, x});
    m.base.push_back(fbit ? 0xA : 0x5); // f=1 -> {10,11}=0xA, f=0 -> {00,01}=0x5
    constf_pb[key] = id;
    return id;
  };
  auto make_const_word = [&](uint32_t valL, uint32_t valR) -> WordPB {
    WordPB w{};
    for (int j = 0; j < 32; j++) {
      int bl = (int) ((valL >> j) & 1u);
      int br = (int) ((valR >> j) & 1u);
      w[j] = const_pb((bl << 1) | br);
    }
    return w;
  };
  auto get_word = [&](const std::string &nm, WordPB &out) -> bool {
    auto it = words.find(nm);
    if (it == words.end()) { err = "quotient/q directive: unknown word '" + nm + "'"; return false; }
    out = it->second;
    return true;
  };

  for (const std::string &raw : cnf.q_lines) {
    std::istringstream iss(raw);
    std::string c_tok, cmd;
    iss >> c_tok >> cmd;
    if (cmd == "q_word") {
      std::string name;
      iss >> name;
      int fv[32], gv[32], dv[32];
      std::string sep1, sep2;
      for (int j = 0; j < 32; j++) iss >> fv[j];
      iss >> sep1;
      for (int j = 0; j < 32; j++) iss >> gv[j];
      iss >> sep2;
      for (int j = 0; j < 32; j++) iss >> dv[j];
      if (!iss || sep1 != "|" || sep2 != "|") {
        err = "bad q_word syntax for '" + name + "'";
        return false;
      }
      WordPB w{};
      for (int j = 0; j < 32; j++) {
        if (fv[j] == -5) {
          // -5 = virtual free carry (no CNF variable, base M_ALL)
          w[j] = virtual_pb(M_ALL);
        } else if (fv[j] < 0) {
          // -1=(0,0), -2=(0,1)=n, -3=(1,0)=u, -4=(1,1)
          int mode = -fv[j] - 1;
          if (mode < 0 || mode > 3) { err = "bad const code in q_word '" + name + "'"; return false; }
          w[j] = const_pb(mode);
        } else if (fv[j] > 0 && gv[j] == fv[j]) {
          w[j] = get_unified_pb(fv[j]);
        } else if (fv[j] > 0 && gv[j] == -1 && dv[j] == 0) {
          // (var v, const x=1) -> PairBit{v, 0, 0}, base=0x6 (g=~f)
          w[j] = get_diff1_pb(fv[j]);
        } else if (fv[j] > 0 && gv[j] == 0 && dv[j] > 0) {
          // native (v, x) -> PairBit{v, 0, x}, base=M_ALL (g=f^d)
          if (fv[j] == dv[j]) {
            err = "q_word '" + name + "' has identical v and x variable " + std::to_string(fv[j]);
            return false;
          }
          w[j] = get_vx_pb(fv[j], dv[j]);
        } else if (fv[j] == 0 && gv[j] == 0 && dv[j] > 0) {
          // (const f=0, var x) -> PairBit{0, 0, x}, base=0x5 (g=d)
          w[j] = get_constf_pb(0, dv[j]);
        } else if (fv[j] == 0 && gv[j] == -4 && dv[j] > 0) {
          // (const f=1, var x) -> PairBit{0, 0, x}, base=0xA (g=~d)
          w[j] = get_constf_pb(1, dv[j]);
        } else if (fv[j] > 0 && gv[j] > 0) {
          auto key = std::make_pair(fv[j], gv[j]);
          auto it = active_pb.find(key);
          if (it != active_pb.end()) {
            w[j] = it->second;
          } else {
            int id = (int) m.pb.size();
            m.pb.push_back(PairBit{fv[j], gv[j], dv[j] > 0 ? dv[j] : 0});
            m.base.push_back(M_ALL);
            active_pb[key] = id;
            w[j] = id;
          }
        } else {
          err = "invalid variable triple in q_word '" + name + "'";
          return false;
        }
      }
      words[name] = w;
    } else if (cmd == "q_word_vx") {
      // Sugar: c q_word_vx <name> v0..v31 | x0..x31
      //   0 or -1 = const 0, -2 = const 1, -5 = virtual free bit (v only), >0 = CNF var
      std::string name, sep1;
      iss >> name;
      int vv[32], xv[32];
      for (int j = 0; j < 32; j++) iss >> vv[j];
      iss >> sep1;
      for (int j = 0; j < 32; j++) iss >> xv[j];
      if (!iss || sep1 != "|") {
        err = "bad q_word_vx syntax for '" + name + "'";
        return false;
      }
      WordPB w{};
      for (int j = 0; j < 32; j++) {
        int v = vv[j], x = xv[j];
        if (v == -5) {
          if (x != -5) { err = "q_word_vx '" + name + "': -5 virtual requires x=-5"; return false; }
          w[j] = virtual_pb(M_ALL);
          continue;
        }
        bool vc = (v == 0 || v == -1 || v == -2);
        bool xc = (x == 0 || x == -1 || x == -2);
        if ((!vc && v < 0) || (!xc && x < 0)) {
          err = "bad code in q_word_vx '" + name + "'";
          return false;
        }
        int vbit = (v == -2) ? 1 : 0;
        int xbit = (x == -2) ? 1 : 0;
        if (vc && xc) {
          int rbit = vbit ^ xbit;
          w[j] = const_pb((vbit << 1) | rbit);
        } else if (!vc && xc) {
          w[j] = xbit ? get_diff1_pb(v) : get_unified_pb(v);
        } else if (vc && !xc) {
          w[j] = get_constf_pb(vbit, x);
        } else {
          if (v == x) {
            err = "q_word_vx '" + name + "' has identical v and x variable " + std::to_string(v);
            return false;
          }
          w[j] = get_vx_pb(v, x);
        }
      }
      words[name] = w;
    } else if (cmd == "q_const") {
      std::string name, hexL, hexR;
      iss >> name >> hexL >> hexR;
      uint32_t vl = 0, vr = 0;
      if (!iss || !parse_hex_u32(hexL, vl) || !parse_hex_u32(hexR, vr)) {
        err = "bad q_const syntax";
        return false;
      }
      words[name] = make_const_word(vl, vr);
    } else if (cmd == "q_s0" || cmd == "q_s1" || cmd == "q_S0" || cmd == "q_S1") {
      std::string out_nm, in_nm;
      iss >> out_nm >> in_nm;
      WordPB ow{}, iw{};
      if (!get_word(out_nm, ow) || !get_word(in_nm, iw)) return false;
      int meta_r = -1;
      {
        const std::string pfx = cmd.substr(2) + "_"; // s0_, s1_, S0_, S1_
        if (out_nm.size() > pfx.size() && out_nm.compare(0, pfx.size(), pfx) == 0) {
          char *ep = nullptr;
          long rv = strtol(out_nm.c_str() + pfx.size(), &ep, 10);
          if (ep != out_nm.c_str() + pfx.size() && *ep == '\0' && rv >= 0 && (size_t) rv < m.step_meta.size())
            meta_r = (int) rv;
        }
      }
      XorSys xs{};
      for (int j = 0; j < 32; j++) {
        Fn3Col col{};
        col.fn = FN_XOR3;
        if (cmd == "q_s0") {
          col.in[0] = iw[(j + 7) % 32]; col.in[1] = iw[(j + 18) % 32]; col.in[2] = j < 29 ? iw[j + 3] : 0;
        } else if (cmd == "q_s1") {
          col.in[0] = iw[(j + 17) % 32]; col.in[1] = iw[(j + 19) % 32]; col.in[2] = j < 22 ? iw[j + 10] : 0;
        } else if (cmd == "q_S0") {
          col.in[0] = iw[(j + 2) % 32]; col.in[1] = iw[(j + 13) % 32]; col.in[2] = iw[(j + 22) % 32];
        } else {
          col.in[0] = iw[(j + 6) % 32]; col.in[1] = iw[(j + 11) % 32]; col.in[2] = iw[(j + 25) % 32];
        }
        col.out = ow[j];
        int cidx = (int) m.cols.size();
        xs.col[j] = cidx;
        if (meta_r >= 0) {
          StepMeta &sm = m.step_meta[(size_t) meta_r];
          if (cmd == "q_S0") sm.sg0_col[j] = cidx;
          else if (cmd == "q_S1") sm.sg1_col[j] = cidx;
          else if (cmd == "q_s0") sm.s0_col[j] = cidx;
          else sm.s1_col[j] = cidx;
        }
        m.cols.push_back(col);
      }
      m.xsys.push_back(xs);
    } else if (cmd == "q_ch" || cmd == "q_maj") {
      std::string out_nm, x_nm, y_nm, z_nm;
      iss >> out_nm >> x_nm >> y_nm >> z_nm;
      WordPB ow{}, xw{}, yw{}, zw{};
      if (!get_word(out_nm, ow) || !get_word(x_nm, xw) || !get_word(y_nm, yw) || !get_word(z_nm, zw)) return false;
      int meta_r = -1;
      {
        const std::string pfx = (cmd == "q_ch") ? "Ch_" : "Maj_";
        if (out_nm.size() > pfx.size() && out_nm.compare(0, pfx.size(), pfx) == 0) {
          char *ep = nullptr;
          long rv = strtol(out_nm.c_str() + pfx.size(), &ep, 10);
          if (ep != out_nm.c_str() + pfx.size() && *ep == '\0' && rv >= 0 && (size_t) rv < m.step_meta.size())
            meta_r = (int) rv;
        }
      }
      for (int j = 0; j < 32; j++) {
        Fn3Col col{};
        col.fn = (cmd == "q_ch") ? FN_CH : FN_MAJ;
        col.in[0] = xw[j]; col.in[1] = yw[j]; col.in[2] = zw[j]; col.out = ow[j];
        int cidx = (int) m.cols.size();
        if (meta_r >= 0) {
          if (cmd == "q_ch") m.step_meta[(size_t) meta_r].ch_col[j] = cidx;
          else m.step_meta[(size_t) meta_r].maj_col[j] = cidx;
        }
        m.cols.push_back(col);
      }
    } else if (cmd == "q_add") {
      // c q_add KIND STEP z_word op0 op1 [op2 [op3 [op4]]] | t_word [| T_word]
      // t_word == "VIRT" creates a virtual-carry adder (op/z propagated via emit_adder_operands).
      std::string kstr, z_nm;
      int step = 0;
      if (!(iss >> kstr >> step >> z_nm)) { err = "bad q_add header syntax"; return false; }
      std::vector<std::string> op_nms;
      std::string tok;
      bool saw_sep = false;
      while (iss >> tok) {
        if (tok == "|") { saw_sep = true; break; }
        op_nms.push_back(tok);
      }
      if (!saw_sep || op_nms.size() < 2 || op_nms.size() > 5) {
        err = "bad q_add operands/separator for '" + z_nm + "' (need 2..5 ops and '| t_word')";
        return false;
      }
      std::string t_nm, T_nm;
      if (!(iss >> t_nm)) { err = "bad q_add: missing t_word for '" + z_nm + "'"; return false; }
      std::string sep2;
      bool has_T_tok = false;
      if (iss >> sep2) {
        if (sep2 != "|" || !(iss >> T_nm)) {
          err = "bad q_add: bad optional T_word clause for '" + z_nm + "'";
          return false;
        }
        has_T_tok = true;
      }
      WordPB zw{};
      if (!get_word(z_nm, zw)) return false;
      std::vector<WordPB> ops(op_nms.size());
      for (size_t k = 0; k < op_nms.size(); k++)
        if (!get_word(op_nms[k], ops[k])) return false;
      if (ops.size() > 5) { err = "adder arity > 5 in c q_add"; return false; }
      Adder ad{};
      ad.kind = kstr.empty() ? 'W' : kstr[0];
      ad.step = step;
      ad.n = (int) ops.size();
      ad.is_q = 1;
      if (t_nm == "VIRT") {
        ad.virt = true;
        ad.hasT = UINT32_MAX;
        for (int j = 0; j < 32; j++) {
          for (int k = 0; k < ad.n; k++) ad.op[k][j] = ops[k][j];
          ad.z[j] = zw[j];
          ad.t[j] = virtual_pb(M_ALL);
          ad.T[j] = virtual_pb(M_ALL);
        }
      } else {
        WordPB tw{}, Tw{};
        if (!get_word(t_nm, tw)) return false;
        uint32_t h = 0;
        for (int j = 0; j < 32; j++) {
          int cnt = ad.n + (j >= 1) + ((j >= 2 && (h >> (j - 2) & 1)) ? 1 : 0);
          if (cnt > 3) h |= 1u << j;
        }
        if (h != 0) {
          if (!has_T_tok) { err = "q_add '" + z_nm + "' has n>=3 and requires '| T_word'"; return false; }
          if (T_nm == "VIRT") {
            for (int j = 0; j < 32; j++) Tw[j] = (h >> j & 1) ? virtual_pb(M_ALL) : 0;
          } else if (!get_word(T_nm, Tw)) {
            return false;
          }
        }
        ad.virt = false;
        ad.hasT = h;
        for (int j = 0; j < 32; j++) {
          for (int k = 0; k < ad.n; k++) ad.op[k][j] = ops[k][j];
          ad.z[j] = zw[j];
          ad.t[j] = tw[j];
          ad.T[j] = (h >> j & 1) ? Tw[j] : 0;
        }
      }
      m.adders.push_back(ad);
    } else if (cmd == "q_ae") {
      // A_t + A_{t-4} + ~E_t + ~S0_t + ~Maj_t == AE_CONST (mod 2^32)
      int step = 0;
      std::string a_nm, am4_nm, e_nm, s0_nm, mj_nm;
      iss >> step >> a_nm >> am4_nm >> e_nm >> s0_nm >> mj_nm;
      WordPB aw{}, am4w{}, ew{}, s0w{}, mjw{};
      if (!get_word(a_nm, aw) || !get_word(am4_nm, am4w) || !get_word(e_nm, ew) ||
          !get_word(s0_nm, s0w) || !get_word(mj_nm, mjw)) return false;
      Adder ad{};
      ad.kind = 'V'; ad.step = step; ad.n = 5; ad.neg = 0x1C; ad.virt = true; ad.is_q = 1;
      ad.hasT = UINT32_MAX;
      for (int j = 0; j < 32; j++) {
        ad.op[0][j] = aw[j];
        ad.op[1][j] = am4w[j];
        ad.op[2][j] = ew[j];
        ad.op[3][j] = s0w[j];
        ad.op[4][j] = mjw[j];
        ad.z[j] = (AE_CONST >> j & 1u) ? const_pb(3) : 0;
        ad.t[j] = virtual_pb(M_ALL);
        ad.T[j] = virtual_pb(M_ALL);
      }
      m.adders.push_back(ad);
    } else if (cmd == "q_ew") {
      // A_{t-4} + E_{t-4} + S1_t + Ch_t + K_hex + W_t == E_t (mod 2^32)
      int step = 0;
      std::string e_nm, am4_nm, em4_nm, s1_nm, ch_nm, k_hex, w_nm;
      iss >> step >> e_nm >> am4_nm >> em4_nm >> s1_nm >> ch_nm >> k_hex >> w_nm;
      WordPB ew{}, am4w{}, em4w{}, s1w{}, chw{}, ww{};
      if (!get_word(e_nm, ew) || !get_word(am4_nm, am4w) || !get_word(em4_nm, em4w) ||
          !get_word(s1_nm, s1w) || !get_word(ch_nm, chw) || !get_word(w_nm, ww)) return false;
      uint32_t kval = 0;
      if (!parse_hex_u32(k_hex, kval)) { err = "bad K hex in q_ew"; return false; }
      WordPB kw = make_const_word(kval, kval);
      EwRel er{};
      er.step = step;
      for (int j = 0; j < 32; j++) {
        er.op[0][j] = am4w[j];
        er.op[1][j] = em4w[j];
        er.op[2][j] = s1w[j];
        er.op[3][j] = chw[j];
        er.op[4][j] = kw[j];
        er.op[5][j] = ww[j];
        er.z[j] = ew[j];
      }
      m.ews.push_back(er);
    } else if (cmd == "q_delta") {
      std::string kstr;
      int step = 0;
      iss >> kstr >> step;
      DeltaRel dr{};
      dr.kind = kstr.empty() ? 'Q' : kstr[0];
      dr.step = step;
      dr.is_q = 1;
      std::string tok;
      while (iss >> tok) {
        if (dr.n >= 10) { err = "q_delta exceeds 10 terms"; return false; }
        bool is_neg = false;
        if (tok[0] == '-') { is_neg = true; tok = tok.substr(1); }
        else if (tok[0] == '+') { tok = tok.substr(1); }
        bool shl1 = false;
        if (tok.size() > 3 && tok.substr(tok.size() - 3) == "<<1") {
          shl1 = true;
          tok = tok.substr(0, tok.size() - 3);
        }
        WordPB tw{};
        if (!get_word(tok, tw)) return false;
        if (is_neg) dr.neg |= (uint16_t) (1u << dr.n);
        for (int j = 0; j < 32; j++)
          dr.op[dr.n][j] = shl1 ? (j == 0 ? 0 : tw[j - 1]) : tw[j];
        dr.n++;
      }
      if (dr.n < 2) { err = "q_delta needs >= 2 terms"; return false; }
      m.deltas.push_back(dr);
    } else if (cmd == "q_map") {
      std::string arr, wnm;
      int idx = 0;
      iss >> arr >> idx >> wnm;
      WordPB tw{};
      if (!get_word(wnm, tw)) return false;
      if (arr == "A" && idx >= 0 && (size_t) idx < m.A.size()) m.A[(size_t) idx] = tw;
      else if (arr == "E" && idx >= 0 && (size_t) idx < m.E.size()) m.E[(size_t) idx] = tw;
      else if (arr == "W" && idx >= 0 && (size_t) idx < m.W.size()) m.W[(size_t) idx] = tw;
    } else if (cmd == "q_xor" || cmd == "q_xor_atom" || cmd == "q_meta" || cmd == "q_r40_meta" ||
               cmd == "q_mod_sigma") {
      // Parsed by r3max_prop / round_profile; accepted cleanly here.
    } else {
      err = "unknown quotient directive '" + cmd + "'";
      return false;
    }
  }
  return true;
}

bool build_nejati_model(const Cnf &cnf, Model &m, std::string &err, bool ae_relation,
                        bool elim_e2, bool comp7, bool ew_adder, bool w_elim, bool dual_e2) {
  if (cnf.names.count("quotient_model") && cnf.names.at("quotient_model") > 0)
    return build_quotient_model(cnf, m, err);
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
    // 4. Stride-9 W[i-16]-eliminated 8-word delta (Step i - Step(i-9), all +-1 coeffs):
    //    Delta(W[i]) - Delta(W[i-9]) - Delta(s0[i]) - Delta(W[i-7]) - Delta(s1[i])
    //      + Delta(W[i-25]) + Delta(s0[i-9]) + Delta(s1[i-9]) == 0 (mod 2^32)
    for (int i = 25; i < R_W; i++) {
      DeltaRel dr{};
      dr.kind = 'z'; dr.step = i; dr.n = 8; dr.neg = 0x1Eu; dr.nsrc = 2;
      dr.src[0] = add_W[i]; dr.src[1] = add_W[i - 9];
      for (int j = 0; j < 32; j++) {
        dr.op[0][j] = m.W[i][j];
        dr.op[1][j] = m.W[i - 9][j];
        dr.op[2][j] = all_s0[i][j];
        dr.op[3][j] = m.W[i - 7][j];
        dr.op[4][j] = all_s1[i][j];
        dr.op[5][j] = m.W[i - 25][j];
        dr.op[6][j] = all_s0[i - 9][j];
        dr.op[7][j] = all_s1[i - 9][j];
      }
      m.deltas.push_back(dr);
    }
    // 5. 3-step combined W[i-16]&W[i-23]-eliminated 10-word delta (Step i + Step(i-16) - Step(i-7)):
    //    Delta(W[i]) - 2*Delta(W[i-7]) - Delta(s0[i]) - Delta(s1[i]) - Delta(W[i-32])
    //      - Delta(s0[i-16]) - Delta(s1[i-16]) + Delta(s0[i-7]) + Delta(W[i-14]) + Delta(s1[i-7]) == 0
    for (int i = 32; i < R_W; i++) {
      DeltaRel dr{};
      dr.kind = 'q'; dr.step = i; dr.n = 10; dr.neg = 0x07Eu; dr.nsrc = 3;
      dr.src[0] = add_W[i]; dr.src[1] = add_W[i - 16]; dr.src[2] = add_W[i - 7];
      for (int j = 0; j < 32; j++) {
        dr.op[0][j] = m.W[i][j];
        dr.op[1][j] = (j == 0) ? 0 : m.W[i - 7][j - 1];
        dr.op[2][j] = all_s0[i][j];
        dr.op[3][j] = all_s1[i][j];
        dr.op[4][j] = m.W[i - 32][j];
        dr.op[5][j] = all_s0[i - 16][j];
        dr.op[6][j] = all_s1[i - 16][j];
        dr.op[7][j] = all_s0[i - 7][j];
        dr.op[8][j] = m.W[i - 14][j];
        dr.op[9][j] = all_s1[i - 7][j];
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
  m.base.assign(m.pb.size(), M_ALL);
  m.base[0] = M_ZERO;
  if (m.pb_one >= 0) m.base[m.pb_one] = 0x8;
  if (!cnf.q_lines.empty()) {
    m.q_pb_start = m.pb.size();
    m.q_col_start = m.cols.size();
    m.q_add_start = m.adders.size();
    m.q_delta_start = m.deltas.size();
    std::map<std::string, WordPB> words;
    std::map<int, int> unified_pb;
    std::map<std::pair<int, int>, int> active_pb;
    for (int k = S0; k < R + 4; k++) {
      words["A_" + std::to_string(k)] = m.A[k];
      words["E_" + std::to_string(k)] = m.E[k];
    }
    for (int i = 0; i < R_W; i++) {
      words["W_" + std::to_string(i)] = m.W[i];
    }
    if (!apply_q_directives(cnf, m, err, words, unified_pb, active_pb)) return false;
  }
  m.var_pb.assign((size_t) cnf.nvars + 1, -1);
  for (size_t i = 1; i < m.pb.size(); i++) {
    const PairBit &p = m.pb[i];
    if (!p.f && !p.g && !p.d) continue; // not part of the CNF
    const int v[3] = {p.f, p.g, p.d};
    for (int r = 0; r < 3; r++) {
      if (m.q_pb_start > 0 && i >= m.q_pb_start && v[r] == 0) continue;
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
      bool is_const = (i == 0) || ((int) i == m.pb_one) || ((int) i == m.pb_u) || ((int) i == m.pb_n);
      if (!is_const) nu.insert(nu.end(), u[i].begin(), u[i].end());
    }
    nb[m.pb.size()] = (uint32_t) nu.size();
    m.use_begin.swap(nb); m.use.swap(nu);
  }
  return true;
}

bool build_quotient_model(const Cnf &cnf, Model &m, std::string &err) {
  const int R_W = cnf.names.count("order") ? (int) cnf.names.at("order") : 40;
  const int R = cnf.names.count("state_steps") ? (int) cnf.names.at("state_steps") : 20;
  if (R_W < 1 || R_W > 64 || R < 1 || R > R_W) { err = "bad step count in quotient model"; return false; }

  m = Model();
  m.is_quotient = true;
  m.steps = R;
  m.free_start = true;
  m.pb.push_back(PairBit()); // pb[0] = constant (0,0)
  m.base.push_back(M_ZERO);
  m.A.assign((size_t) R + 4, WordPB{});
  m.E.assign((size_t) R + 4, WordPB{});
  m.W.assign((size_t) R_W, WordPB{});
  m.step_meta.resize((size_t) R_W);
  for (int i = 0; i < R_W; i++) {
    for (int j = 0; j < 32; j++) {
      m.step_meta[(size_t) i].sg0_col[j] = m.step_meta[(size_t) i].sg1_col[j] = -1;
      m.step_meta[(size_t) i].ch_col[j] = m.step_meta[(size_t) i].maj_col[j] = -1;
      m.step_meta[(size_t) i].s0_col[j] = m.step_meta[(size_t) i].s1_col[j] = -1;
    }
  }

  std::map<std::string, WordPB> words;
  std::map<int, int> unified_pb; // cnf_var -> pb_id (for base=0x9 unified bits)
  std::map<std::pair<int, int>, int> active_pb; // (f, g) -> pb_id
  if (!apply_q_directives(cnf, m, err, words, unified_pb, active_pb)) return false;
  m.q_words = words;

  // Register var_pb for every CNF variable present in m.pb
  m.var_pb.assign((size_t) cnf.nvars + 1, -1);
  for (size_t i = 1; i < m.pb.size(); i++) {
    const PairBit &p = m.pb[i];
    const int v[3] = {p.f, p.g, p.d};
    for (int r = 0; r < 3; r++) {
      if (v[r] == 0) continue;
      if (v[r] < 0 || v[r] > cnf.nvars) { err = "quotient variable id out of range"; return false; }
      if (m.var_pb[(size_t) v[r]] != -1) {
        err = "quotient variable " + std::to_string(v[r]) + " belongs to two pair bits";
        return false;
      }
      m.var_pb[(size_t) v[r]] = (int) (4 * i + r);
    }
  }

  // Build CSR uses (cols + adders)
  std::vector<std::vector<uint32_t>> u(m.pb.size());
  for (size_t c = 0; c < m.cols.size(); c++) {
    for (int k = 0; k < 3; k++) u[(size_t) m.cols[c].in[k]].push_back((uint32_t) c);
    u[(size_t) m.cols[c].out].push_back((uint32_t) c);
  }
  for (size_t a = 0; a < m.adders.size(); a++) {
    const Adder &ad = m.adders[a];
    auto use = [&](int pb, int j) {
      if (j <= 31) u[(size_t) pb].push_back(USE_ADDER | (uint32_t) a << 6 | (uint32_t) j);
    };
    for (int j = 0; j < 32; j++) {
      for (int k = 0; k < ad.n; k++) use(ad.op[k][j], j);
      use(ad.z[j], j);
      use(ad.t[j], j);
      if (ad.hasT >> j & 1) use(ad.T[j], j);
    }
  }
  std::vector<uint32_t> nb(m.pb.size() + 1, 0), nu;
  for (size_t i = 0; i < m.pb.size(); i++) {
    std::sort(u[i].begin(), u[i].end());
    u[i].erase(std::unique(u[i].begin(), u[i].end()), u[i].end());
    nb[i] = (uint32_t) nu.size();
    bool is_const = (i == 0) || ((int) i == m.pb_one) || ((int) i == m.pb_u) || ((int) i == m.pb_n);
    if (!is_const) nu.insert(nu.end(), u[i].begin(), u[i].end());
  }
  nb[m.pb.size()] = (uint32_t) nu.size();
  m.use_begin.swap(nb);
  m.use.swap(nu);
  return true;
}

static bool word_eq_pb(const WordPB &a, const WordPB &b) {
  for (int j = 0; j < 32; j++) if (a[j] != b[j]) return false;
  return true;
}

static bool model_has_delta_exact(const Model &m, const std::vector<std::pair<WordPB, bool>> &terms) {
  const int n = (int) terms.size();
  for (const DeltaRel &dr : m.deltas) {
    if (dr.n != n) continue;
    for (int flip = 0; flip < 2; flip++) {
      uint32_t used = 0;
      bool ok = true;
      for (int i = 0; i < n; i++) {
        bool found = false;
        const bool want_neg = terms[(size_t) i].second ^ (flip != 0);
        for (int k = 0; k < n; k++) {
          if ((used >> k) & 1u) continue;
          const bool got_neg = ((dr.neg >> k) & 1u) != 0;
          if (got_neg != want_neg) continue;
          bool eq = true;
          for (int j = 0; j < 32; j++) {
            if (dr.op[k][j] != terms[(size_t) i].first[j]) { eq = false; break; }
          }
          if (eq) { used |= (1u << k); found = true; break; }
        }
        if (!found) { ok = false; break; }
      }
      if (ok) return true;
    }
  }
  return false;
}

static bool model_has_qae_step(const Model &m, int step, const WordPB &A, const WordPB &Am4,
                               const WordPB &E, const WordPB &S0, const WordPB &Maj) {
  for (const Adder &ad : m.adders) {
    if (!ad.virt || ad.kind != 'V' || ad.step != step || ad.n != 5 || ad.neg != 0x1C) continue;
    bool ok = true;
    for (int j = 0; j < 32; j++) {
      if (ad.op[0][j] != A[j] || ad.op[1][j] != Am4[j] || ad.op[2][j] != E[j] ||
          ad.op[3][j] != S0[j] || ad.op[4][j] != Maj[j]) { ok = false; break; }
    }
    if (ok) return true;
  }
  return false;
}

int add_m9_r10_derived_deltas(Model &m) {
  if (!m.is_quotient || m.q_words.empty()) return 0;
  auto get_w = [&](const char *nm, WordPB &out) -> bool {
    auto it = m.q_words.find(nm);
    if (it == m.q_words.end()) return false;
    out = it->second;
    return true;
  };
  auto push_if_new = [&](char kind, int step, const std::vector<std::pair<WordPB, bool>> &terms) -> bool {
    if (terms.size() < 2 || terms.size() > 10) return false;
    if (model_has_delta_exact(m, terms)) return false;
    DeltaRel dr{};
    dr.kind = kind;
    dr.step = step;
    dr.n = (int) terms.size();
    dr.is_q = 1;
    dr.neg = 0;
    for (int k = 0; k < dr.n; k++) {
      if (terms[(size_t) k].second) dr.neg |= (uint16_t) (1u << k);
      for (int j = 0; j < 32; j++) dr.op[k][j] = terms[(size_t) k].first[j];
    }
    m.deltas.push_back(dr);
    return true;
  };

  int added = 0;
  WordPB E10, S1_10, Ch_10, C_H, A10, S0_10, Maj_10;
  if (get_w("E10", E10) && get_w("S1_10", S1_10) && get_w("Ch_10", Ch_10) && get_w("C_H", C_H) &&
      get_w("A10", A10) && get_w("S0_10", S0_10) && get_w("Maj_10", Maj_10)) {
    // R10a: +E10 -S1_10 -Ch_10 -C_H == 0
    // R10b: +E10 -A10 +S0_10 +Maj_10 == 0
    // Eliminate E10: +S1_10 +Ch_10 +C_H -A10 +S0_10 +Maj_10 == 0
    if (model_has_delta_exact(m, {{E10, false}, {S1_10, true}, {Ch_10, true}, {C_H, true}}) &&
        model_has_delta_exact(m, {{E10, false}, {A10, true}, {S0_10, false}, {Maj_10, false}})) {
      if (push_if_new('w', 10, {{S1_10, false}, {Ch_10, false}, {C_H, false},
                                {A10, true}, {S0_10, false}, {Maj_10, false}}))
        added++;
    }
  }
  WordPB E11, S0_11, Maj_11, S1_11, Ch_11, s1_W16;
  if (get_w("E11", E11) && get_w("S0_11", S0_11) && get_w("Maj_11", Maj_11) &&
      get_w("S1_11", S1_11) && get_w("Ch_11", Ch_11) && get_w("s1_W16", s1_W16)) {
    // R11a: +E11 +S0_11 +Maj_11 == 0
    // R11b: +E11 -S1_11 -Ch_11 +s1_W16 == 0
    // Eliminate E11: +S0_11 +Maj_11 +S1_11 +Ch_11 -s1_W16 == 0
    if (model_has_delta_exact(m, {{E11, false}, {S0_11, false}, {Maj_11, false}}) &&
        model_has_delta_exact(m, {{E11, false}, {S1_11, true}, {Ch_11, true}, {s1_W16, false}})) {
      if (push_if_new('w', 11, {{S0_11, false}, {Maj_11, false}, {S1_11, false},
                                {Ch_11, false}, {s1_W16, true}}))
        added++;
    }
  }
  WordPB A12, A8, E12, S0_12, Maj_12, S1_12, Ch_12, s1_W17;
  if (get_w("A12", A12) && get_w("A8", A8) && get_w("E12", E12) && get_w("S0_12", S0_12) &&
      get_w("Maj_12", Maj_12) && get_w("S1_12", S1_12) && get_w("Ch_12", Ch_12) && get_w("s1_W17", s1_W17)) {
    // q_ae 12: +A12 +A8 -E12 -S0_12 -Maj_12 == 0
    // R12b:    +E12 -S1_12 -Ch_12 +s1_W17 == 0
    // Eliminate E12: +A12 +A8 -S0_12 -Maj_12 -S1_12 -Ch_12 +s1_W17 == 0
    if (model_has_qae_step(m, 12, A12, A8, E12, S0_12, Maj_12) &&
        model_has_delta_exact(m, {{E12, false}, {S1_12, true}, {Ch_12, true}, {s1_W17, false}})) {
      if (push_if_new('w', 12, {{A12, false}, {A8, false}, {S0_12, true}, {Maj_12, true},
                                {S1_12, true}, {Ch_12, true}, {s1_W17, false}}))
        added++;
    }
  }
  (void) word_eq_pb;
  return added;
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
  // Optional sound unit + binary-equivalence canonicalization (for quotient/vx models).
  bool use_canon = false;
  bool canon_unsat = false;
  std::vector<int> canon_rep;           // 0 = constant, else positive canonical var
  std::vector<uint8_t> canon_flip;      // if rep==0: const value 0|1; else var = rep ^ flip
  std::vector<int> c_lits;
  std::vector<uint32_t> c_begin;
  long checked = 0, failed = 0;
  std::string first_fail;

  static int find_rep(std::vector<int> &par, std::vector<uint8_t> &fl, int x) {
    int p = 0;
    while (par[(size_t) x] != x) {
      p ^= fl[(size_t) x];
      x = par[(size_t) x];
    }
    return (x << 1) | p;
  }

  void build_canon() {
    const int n = cnf.nvars;
    std::vector<int8_t> fix((size_t) n + 1, -1);
    std::vector<int> par((size_t) n + 1, 0);
    std::vector<uint8_t> fl((size_t) n + 1, 0);
    for (int v = 1; v <= n; v++) par[(size_t) v] = v;
    std::vector<int> q;
    auto assign_lit = [&](int lit) {
      int v = std::abs(lit);
      int8_t want = lit > 0 ? 1 : 0;
      if (fix[(size_t) v] == want) return;
      if (fix[(size_t) v] != -1) { canon_unsat = true; return; }
      fix[(size_t) v] = want;
      q.push_back(v);
    };
    auto enc_lit = [](int l) -> uint32_t {
      uint32_t v = (uint32_t) std::abs(l);
      return (v << 1) | (l < 0 ? 1u : 0u);
    };
    auto enc_bin = [&](int a, int b) -> uint64_t {
      uint32_t ea = enc_lit(a), eb = enc_lit(b);
      if (ea > eb) std::swap(ea, eb);
      return ((uint64_t) ea << 32) | (uint64_t) eb;
    };
    std::vector<uint64_t> bins;
    std::vector<std::vector<std::pair<int, int>>> badj((size_t) n + 1);
    for (size_t i = 0; i < cnf.nclauses(); i++) {
      const int *l = &cnf.lits[cnf.begin[i]];
      int a = l[0];
      if (!a) { canon_unsat = true; return; }
      int b = l[1];
      if (!b) { assign_lit(a); continue; }
      if (!l[2]) {
        bins.push_back(enc_bin(a, b));
        badj[(size_t) std::abs(a)].push_back({a, b});
        if (std::abs(a) != std::abs(b)) badj[(size_t) std::abs(b)].push_back({b, a});
      }
    }
    std::sort(bins.begin(), bins.end());
    bins.erase(std::unique(bins.begin(), bins.end()), bins.end());
    // Propagate unit clauses through binary clauses.
    for (size_t qi = 0; qi < q.size() && !canon_unsat; qi++) {
      int v = q[qi];
      int8_t fv = fix[(size_t) v];
      for (auto &e : badj[(size_t) v]) {
        int self_lit = e.first, other = e.second;
        bool self_true = (self_lit > 0) ? (fv == 1) : (fv == 0);
        if (!self_true) assign_lit(other);
        if (canon_unsat) return;
      }
    }
    // Extract binary equivalences: (-a v b) & (a v -b) => a == b; (a v b) & (-a v -b) => a == -b.
    auto has_bin = [&](int a, int b) {
      uint64_t k = enc_bin(a, b);
      return std::binary_search(bins.begin(), bins.end(), k);
    };
    auto merge_eq = [&](int va, int vb, uint8_t dflip) {
      int ra_p = find_rep(par, fl, va), rb_p = find_rep(par, fl, vb);
      int ra = ra_p >> 1, rb = rb_p >> 1;
      uint8_t pa = (uint8_t) (ra_p & 1), pb = (uint8_t) (rb_p & 1);
      if (ra == rb) {
        if ((pa ^ pb) != dflip) canon_unsat = true;
        return;
      }
      if (ra > rb) { std::swap(ra, rb); std::swap(pa, pb); }
      par[(size_t) rb] = ra;
      fl[(size_t) rb] = (uint8_t) (pa ^ pb ^ dflip);
    };
    for (uint64_t k : bins) {
      uint32_t ea = (uint32_t) (k >> 32), eb = (uint32_t) k;
      int a = (ea & 1u) ? -(int) (ea >> 1) : (int) (ea >> 1);
      int b = (eb & 1u) ? -(int) (eb >> 1) : (int) (eb >> 1);
      int va = std::abs(a), vb = std::abs(b);
      if (va == vb) {
        if (a == b) assign_lit(a);
        continue;
      }
      if (has_bin(-a, -b)) {
        // (a v b) & (-a v -b) => a != b => va == vb ^ ((a<0)==(b<0))
        uint8_t diff = (uint8_t) (((a < 0) == (b < 0)) ? 1 : 0);
        merge_eq(va, vb, diff);
        if (canon_unsat) return;
      }
    }
    // Propagate unit fixings across equivalence classes and re-run binary BCP.
    canon_rep.assign((size_t) n + 1, 0);
    canon_flip.assign((size_t) n + 1, 0);
    std::vector<int8_t> rfix((size_t) n + 1, -1);
    for (int v = 1; v <= n; v++) {
      if (fix[(size_t) v] == -1) continue;
      int rp = find_rep(par, fl, v);
      int r = rp >> 1;
      uint8_t p = (uint8_t) (rp & 1);
      int8_t rv = (int8_t) (fix[(size_t) v] ^ p);
      if (rfix[(size_t) r] != -1 && rfix[(size_t) r] != rv) { canon_unsat = true; return; }
      rfix[(size_t) r] = rv;
    }
    for (int v = 1; v <= n; v++) {
      int rp = find_rep(par, fl, v);
      int r = rp >> 1;
      uint8_t p = (uint8_t) (rp & 1);
      if (rfix[(size_t) r] != -1) {
        canon_rep[(size_t) v] = 0;
        canon_flip[(size_t) v] = (uint8_t) (rfix[(size_t) r] ^ p);
      } else {
        canon_rep[(size_t) v] = r;
        canon_flip[(size_t) v] = p;
      }
    }
    // Build canonicalized clause list.
    c_lits.reserve(cnf.lits.size());
    c_begin.reserve(cnf.begin.size());
    std::vector<int> cl;
    for (size_t i = 0; i < cnf.nclauses(); i++) {
      cl.clear();
      bool taut = false;
      for (const int *l = &cnf.lits[cnf.begin[i]]; *l; l++) {
        int v = std::abs(*l);
        int neg = (*l < 0) ? 1 : 0;
        int r = canon_rep[(size_t) v];
        uint8_t p = canon_flip[(size_t) v];
        if (r == 0) {
          if ((p ^ neg) == 1) { taut = true; break; }
          continue;
        }
        int nl = (p ^ neg) ? -r : r;
        bool dup = false;
        for (int e : cl) {
          if (e == nl) { dup = true; break; }
          if (e == -nl) { taut = true; break; }
        }
        if (taut) break;
        if (!dup) cl.push_back(nl);
      }
      if (taut) continue;
      if (cl.empty()) { canon_unsat = true; return; }
      c_begin.push_back((uint32_t) c_lits.size());
      for (int e : cl) c_lits.push_back(e);
      c_lits.push_back(0);
    }
  }

  explicit Verifier(const Cnf &c, bool canon = false) : cnf(c), use_canon(canon) {
    const std::vector<int> *plits = &cnf.lits;
    const std::vector<uint32_t> *pbegin = &cnf.begin;
    if (use_canon) {
      build_canon();
      if (!canon_unsat) {
        plits = &c_lits;
        pbegin = &c_begin;
      }
    }
    std::vector<uint32_t> cnt((size_t) c.nvars + 2, 0);
    for (size_t i = 0; i < pbegin->size(); i++)
      for (const int *l = &(*plits)[(*pbegin)[i]]; *l; l++) cnt[std::abs(*l) + 1]++;
    occ_begin.assign((size_t) c.nvars + 2, 0);
    for (int v = 1; v <= c.nvars + 1; v++) occ_begin[v] = occ_begin[v - 1] + cnt[v];
    occ.resize(occ_begin[(size_t) c.nvars + 1]);
    std::vector<uint32_t> fill(occ_begin.begin(), occ_begin.end());
    for (size_t i = 0; i < pbegin->size(); i++)
      for (const int *l = &(*plits)[(*pbegin)[i]]; *l; l++) occ[fill[std::abs(*l)]++] = (uint32_t) i;
    loc.assign((size_t) c.nvars + 1, 0);
  }
  // Do the clauses over exactly these variables imply `rel` (a predicate on
  // the assignment bitmask over `vars`)?
  template <class Rel> bool implied(const std::vector<int> &vars, Rel rel) {
    if (use_canon && canon_unsat) { checked++; return true; }
    const std::vector<int> &lits = use_canon ? c_lits : cnf.lits;
    const std::vector<uint32_t> &begin = use_canon ? c_begin : cnf.begin;
    const int k = (int) vars.size();
    std::vector<int> rvars;
    std::vector<int> map_idx((size_t) k, -1);
    std::vector<uint8_t> map_flip((size_t) k, 0);
    if (use_canon) {
      for (int i = 0; i < k; i++) {
        int v = vars[(size_t) i];
        int r = canon_rep[(size_t) v];
        map_flip[(size_t) i] = canon_flip[(size_t) v];
        if (r == 0) { map_idx[(size_t) i] = -1; continue; }
        int found = -1;
        for (size_t q = 0; q < rvars.size(); q++) if (rvars[q] == r) { found = (int) q; break; }
        if (found < 0) { found = (int) rvars.size(); rvars.push_back(r); }
        map_idx[(size_t) i] = found;
      }
    } else {
      rvars = vars;
      for (int i = 0; i < k; i++) map_idx[(size_t) i] = i;
    }
    const int rk = (int) rvars.size();
    for (int i = 0; i < rk; i++) loc[rvars[(size_t) i]] = i + 1;
    std::vector<std::pair<uint32_t, uint32_t>> cl; // (pos mask, neg mask)
    for (int i = 0; i < rk; i++) {
      int v = rvars[(size_t) i];
      for (uint32_t o = occ_begin[v]; o < occ_begin[v + 1]; o++) {
        const int *l = &lits[begin[occ[o]]];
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
    for (uint32_t a = 0; a < (1u << rk) && ok; a++) {
      bool sat = true;
      for (auto &c : cl)
        if (!((a & c.first) | (~a & c.second))) { sat = false; break; }
      if (!sat) continue;
      uint32_t oa = a;
      if (use_canon) {
        oa = 0;
        for (int i = 0; i < k; i++) {
          uint32_t bit = (map_idx[(size_t) i] < 0)
                             ? (uint32_t) map_flip[(size_t) i]
                             : (((a >> map_idx[(size_t) i]) & 1u) ^ (uint32_t) map_flip[(size_t) i]);
          oa |= bit << i;
        }
      }
      if (!rel(oa)) ok = false;
    }
    for (int i = 0; i < rk; i++) loc[rvars[(size_t) i]] = 0;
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
  const bool use_q_canon = m.is_quotient || m.q_pb_start > 0;
  Verifier V(cnf, use_q_canon);
  if (use_q_canon && V.canon_unsat) {
    report = "model verification FAILED: quotient CNF is root-UNSAT under unit/equivalence closure";
    return false;
  }
  long q_virtual_unverified = 0;
  auto fail = [&](const std::string &what) { if (V.first_fail.empty()) V.first_fail = what; };
  // d = f xor g for every pair bit that has all three variables
  for (size_t i = 1; i < m.pb.size(); i++) {
    const PairBit &p = m.pb[i];
    if (m.is_quotient || (m.q_pb_start > 0 && i >= m.q_pb_start)) {
      if (!p.f && !p.g && !p.d) continue; // constant or virtual carry
      if (p.f && !p.g && !p.d) {
        if (m.base[i] != 0x9 && m.base[i] != 0x6) {
          V.failed++; fail("unified/anti-unified quotient/q pair bit must have base 0x9 or 0x6");
        }
        continue;
      }
      if (!p.f && !p.g && p.d) {
        if (m.base[i] != 0x5 && m.base[i] != 0xA) {
          V.failed++; fail("const-f quotient/q pair bit must have base 0x5 or 0xA");
        }
        continue;
      }
      if (p.f && !p.g && p.d) {
        if (m.base[i] != M_ALL) { V.failed++; fail("(v,x) quotient/q pair bit must have base M_ALL"); }
        continue; // g is implicitly f xor d
      }
      if (!p.f || !p.g) { V.failed++; fail("quotient/q pair bit missing f or g"); continue; }
      if (m.base[i] != M_ALL) { V.failed++; fail("active quotient/q pair bit must have base M_ALL"); }
      if (p.d && !V.implied({p.f, p.g, p.d}, [](uint32_t a) { return ((a ^ (a >> 1) ^ (a >> 2)) & 1) == 0; }))
        fail("d = f xor g not implied for variables " + std::to_string(p.f) + "," + std::to_string(p.g) + "," + std::to_string(p.d));
      continue;
    }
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
  struct SlotBind {
    int f_idx = -1, d_idx = -1;
    int cval = 0;
    int flip = 0;
    bool is_free = false;
    int eval(uint32_t a) const {
      if (f_idx >= 0 && d_idx >= 0) return (int) (((a >> f_idx) ^ (a >> d_idx) ^ flip) & 1u);
      if (f_idx >= 0) return (int) (((a >> f_idx) ^ flip) & 1u);
      if (d_idx >= 0) return (int) (((a >> d_idx) ^ flip) & 1u);
      return cval;
    }
  };
  auto add_var_idx = [](std::vector<int> &vars, int v) -> int {
    for (size_t q = 0; q < vars.size(); q++) if (vars[q] == v) return (int) q;
    vars.push_back(v);
    return (int) vars.size() - 1;
  };
  auto bind_pb_slot = [&](std::vector<int> &vars, SlotBind &sb, int pb_id, int copy, bool allow_free) -> bool {
    sb = SlotBind{};
    if (pb_id == 0) { sb.cval = 0; return true; }
    const PairBit &p = m.pb[(size_t) pb_id];
    const Mask bm = m.base[(size_t) pb_id];
    if (!p.f && !p.g && !p.d) {
      if (bm == 0x1) sb.cval = 0;
      else if (bm == 0x8) sb.cval = 1;
      else if (bm == 0x2) sb.cval = copy ? 0 : 1; // k=1: (x=1, x'=0) = 'u'
      else if (bm == 0x4) sb.cval = copy ? 1 : 0; // k=2: (x=0, x'=1) = 'n'
      else if (bm == M_ALL && allow_free) sb.is_free = true;
      else return false;
      return true;
    }
    if (p.f && !p.g && !p.d) {
      sb.f_idx = add_var_idx(vars, p.f);
      sb.flip = (copy && bm == 0x6) ? 1 : 0;
      return true;
    }
    if (!p.f && !p.g && p.d) {
      if (copy == 0) {
        sb.cval = (bm == 0xA) ? 1 : 0;
      } else {
        sb.d_idx = add_var_idx(vars, p.d);
        sb.flip = (bm == 0xA) ? 1 : 0;
      }
      return true;
    }
    if (p.f && !p.g && p.d) {
      sb.f_idx = add_var_idx(vars, p.f);
      if (copy == 1) sb.d_idx = add_var_idx(vars, p.d);
      return true;
    }
    if (p.f && p.g) {
      sb.f_idx = add_var_idx(vars, copy ? p.g : p.f);
      return true;
    }
    return false;
  };
  // bit-slice functions, in each computation
  for (size_t c = 0; c < m.cols.size(); c++) {
    const Fn3Col &col = m.cols[c];
    bool has_vx = false;
    {
      const int pbs[4] = {col.in[0], col.in[1], col.in[2], col.out};
      for (int id : pbs) {
        if (id > 0 && (size_t) id < m.pb.size() && !m.pb[(size_t) id].g && m.pb[(size_t) id].d) {
          has_vx = true;
          break;
        }
      }
    }
    const int fn = col.fn;
    if (has_vx) {
      std::vector<int> vars;
      SlotBind sbL[4], sbR[4];
      bool b_ok = true;
      for (int k = 0; k < 3; k++) {
        b_ok = b_ok && bind_pb_slot(vars, sbL[k], col.in[k], 0, false);
        b_ok = b_ok && bind_pb_slot(vars, sbR[k], col.in[k], 1, false);
      }
      b_ok = b_ok && bind_pb_slot(vars, sbL[3], col.out, 0, false);
      b_ok = b_ok && bind_pb_slot(vars, sbR[3], col.out, 1, false);
      if (!b_ok) { V.failed++; fail("bad pair bit in bit-slice column " + std::to_string(c)); continue; }
      bool ok = V.implied(vars, [&](uint32_t a) {
        int xL[4], xR[4];
        for (int k = 0; k < 4; k++) { xL[k] = sbL[k].eval(a); xR[k] = sbR[k].eval(a); }
        return fn3_eval(fn, xL[0], xL[1], xL[2]) == xL[3] &&
               fn3_eval(fn, xR[0], xR[1], xR[2]) == xR[3];
      });
      if (!ok) fail("bit-slice column " + std::to_string(c) + " (fn " + std::to_string(fn) + ") not implied by the CNF");
    } else {
      for (int copy = 0; copy < 2; copy++) {
        std::vector<int> vars;
        SlotBind sb[4];
        bool b_ok = true;
        for (int k = 0; k < 3; k++) b_ok = b_ok && bind_pb_slot(vars, sb[k], col.in[k], copy, false);
        b_ok = b_ok && bind_pb_slot(vars, sb[3], col.out, copy, false);
        if (!b_ok) { V.failed++; fail("bad pair bit in bit-slice column " + std::to_string(c)); continue; }
        bool ok = V.implied(vars, [&](uint32_t a) {
          int x[4];
          for (int k = 0; k < 4; k++) x[k] = sb[k].eval(a);
          return fn3_eval(fn, x[0], x[1], x[2]) == x[3];
        });
        if (!ok) fail("bit-slice column " + std::to_string(c) + " (fn " + std::to_string(fn) + ") not implied by the CNF");
      }
    }
  }
  // adder columns, in each computation
  for (size_t ai = 0; ai < m.adders.size(); ai++) {
    const Adder &ad = m.adders[ai];
    if (ad.virt) {
      if (m.is_quotient || ad.is_q) { q_virtual_unverified++; continue; }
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
        const bool hT = ad.hasT >> j & 1;
        if (m.is_quotient || ad.is_q) {
          std::vector<int> vars;
          SlotBind sb[10];
          int nin = 0;
          bool b_ok = true;
          for (int k = 0; k < ad.n; k++) b_ok = b_ok && bind_pb_slot(vars, sb[nin++], ad.op[k][j], copy, false);
          if (j >= 1) b_ok = b_ok && bind_pb_slot(vars, sb[nin++], ad.t[j - 1], copy, false);
          if (j >= 2 && (ad.hasT >> (j - 2) & 1)) b_ok = b_ok && bind_pb_slot(vars, sb[nin++], ad.T[j - 2], copy, false);
          const int z_s = nin++;
          b_ok = b_ok && bind_pb_slot(vars, sb[z_s], ad.z[j], copy, false);
          const int t_s = nin++;
          b_ok = b_ok && bind_pb_slot(vars, sb[t_s], ad.t[j], copy, true);
          const int T_s = hT ? nin++ : -1;
          if (hT) b_ok = b_ok && bind_pb_slot(vars, sb[T_s], ad.T[j], copy, true);
          if (!b_ok) { V.failed++; fail("bad constant/virtual pb in q_add"); continue; }
          if (vars.size() > 16) { q_virtual_unverified++; continue; }
          const int n_in = z_s;
          bool ok = V.implied(vars, [&](uint32_t a) {
            int S = 0;
            for (int k = 0; k < n_in; k++) S += sb[k].eval(a);
            int zbit = sb[z_s].eval(a);
            int t0 = sb[t_s].is_free ? 0 : sb[t_s].eval(a);
            int t1 = sb[t_s].is_free ? 1 : t0;
            int T0 = !hT ? 0 : (sb[T_s].is_free ? 0 : sb[T_s].eval(a));
            int T1 = !hT ? 0 : (sb[T_s].is_free ? 1 : T0);
            for (int tv = t0; tv <= t1; tv++)
              for (int Tv = T0; Tv <= T1; Tv++)
                if (S == zbit + 2 * tv + 4 * Tv) return true;
            return false;
          });
          if (!ok) fail(std::string("q_add addition ") + ad.kind + " step " + std::to_string(ad.step) + " column " + std::to_string(j) + " not implied by the CNF");
          continue;
        }
        auto var = [&](int pb) { return copy ? m.pb[pb].g : m.pb[pb].f; };
        std::vector<int> vars;
        for (int k = 0; k < ad.n; k++) vars.push_back(var(ad.op[k][j]));
        if (j >= 1) vars.push_back(var(ad.t[j - 1]));
        if (j >= 2 && (ad.hasT >> (j - 2) & 1)) vars.push_back(var(ad.T[j - 2]));
        const int nin = (int) vars.size();
        vars.push_back(var(ad.z[j]));
        vars.push_back(var(ad.t[j]));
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
    if (m.is_quotient || m.deltas[di].is_q) { q_virtual_unverified++; continue; }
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
    } else if (dr.kind == 'z' && dr.n == 8 && dr.neg == 0x1Eu && dr.nsrc == 2 &&
               dr.src[0] >= 0 && dr.src[1] >= 0 &&
               (size_t) dr.src[0] < m.adders.size() && (size_t) dr.src[1] < m.adders.size()) {
      const Adder &Wi = m.adders[(size_t) dr.src[0]], &Wm = m.adders[(size_t) dr.src[1]];
      ok = !Wi.virt && !Wm.virt && Wi.kind == 'W' && Wm.kind == 'W' &&
           Wi.step == dr.step && Wm.step == dr.step - 9 && Wi.n == 4 && Wm.n == 4;
      for (int j = 0; ok && j < 32; j++) {
        ok = Wm.op[2][j] == Wi.op[0][j] &&
             dr.op[0][j] == Wi.z[j] && dr.op[1][j] == Wm.z[j] &&
             dr.op[2][j] == Wi.op[1][j] && dr.op[3][j] == Wi.op[2][j] &&
             dr.op[4][j] == Wi.op[3][j] && dr.op[5][j] == Wm.op[0][j] &&
             dr.op[6][j] == Wm.op[1][j] && dr.op[7][j] == Wm.op[3][j];
      }
    } else if (dr.kind == 'q' && dr.n == 10 && dr.neg == 0x07Eu && dr.nsrc == 3 &&
               dr.src[0] >= 0 && dr.src[1] >= 0 && dr.src[2] >= 0 &&
               (size_t) dr.src[0] < m.adders.size() && (size_t) dr.src[1] < m.adders.size() &&
               (size_t) dr.src[2] < m.adders.size()) {
      const Adder &Wi = m.adders[(size_t) dr.src[0]], &W16 = m.adders[(size_t) dr.src[1]], &W7 = m.adders[(size_t) dr.src[2]];
      ok = !Wi.virt && !W16.virt && !W7.virt && Wi.kind == 'W' && W16.kind == 'W' && W7.kind == 'W' &&
           Wi.step == dr.step && W16.step == dr.step - 16 && W7.step == dr.step - 7 &&
           Wi.n == 4 && W16.n == 4 && W7.n == 4;
      for (int j = 0; ok && j < 32; j++) {
        ok = W16.z[j] == Wi.op[0][j] && W7.z[j] == Wi.op[2][j] && W16.op[2][j] == W7.op[0][j] &&
             dr.op[0][j] == Wi.z[j] &&
             dr.op[1][j] == (j == 0 ? 0 : Wi.op[2][j - 1]) &&
             dr.op[2][j] == Wi.op[1][j] && dr.op[3][j] == Wi.op[3][j] &&
             dr.op[4][j] == W16.op[0][j] && dr.op[5][j] == W16.op[1][j] &&
             dr.op[6][j] == W16.op[3][j] && dr.op[7][j] == W7.op[1][j] &&
             dr.op[8][j] == W7.op[2][j] && dr.op[9][j] == W7.op[3][j];
      }
    }
    if (!ok) { V.failed++; fail("delta relation " + std::string(1, dr.kind) + " of step " + std::to_string(dr.step) + " not verified"); }
  }
  // Exact 6-operand derived EW virtual adders
  for (size_t ei = 0; ei < m.ews.size(); ei++) {
    if (m.is_quotient) { q_virtual_unverified++; continue; }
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
  char b[320];
  if (m.is_quotient) {
    snprintf(b, sizeof b,
             "model check (quotient): %ld local bit-slice/pair relations verified, %ld not implied "
             "(%ld virtual q_ae/q_delta/q_ew relations trusted from header; audit reasons via --audit + build/audit)",
             V.checked, V.failed, q_virtual_unverified);
  } else if (q_virtual_unverified > 0) {
    snprintf(b, sizeof b,
             "model check: %ld local relations, %ld not implied by the CNF "
             "(%ld q_add-virt/q_delta header relations)",
             V.checked, V.failed, q_virtual_unverified);
  } else {
    snprintf(b, sizeof b, "model check: %ld local relations, %ld not implied by the CNF", V.checked, V.failed);
  }
  report = b;
  if (V.failed) report += " (first: " + V.first_fail + ")";
  return V.failed == 0;
}

} // namespace shaman
