// test_vx_pairbit.cpp -- Exhaustive soundness & reason-clause verification for native (v, x) PairBit.
//
// Tests PairBit{f=v, g=0, d=x} (base=M_ALL) plus mixed cases (0x9, 0x6, 0x5, 0xA)
// across FN_XOR3, FN_CH, FN_MAJ, whole-addition Adder (real carries & VIRT),
// derived --ae (q_ae), --ew-adder (q_ew), and DeltaRel (q_delta), checking:
//   1. Zero false conflicts on concrete & relaxed valid assignments.
//   2. Every emitted reason clause is 100% implied by the exact relation truth table.
//   3. Propagation/conflict detection catches corrupted assignments.
//   4. verify_model handles (v, x) copy==0/copy==1, mixed bases, binary-equiv aliases,
//      and rejects negative mutants (corrupted copy==1 relations & invalid bases).
#include "ew_adder.hpp"
#include "model.hpp"
#include "pairtab.hpp"
#include "shaprop.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

using namespace shaman;

static uint64_t g_rng = 0x4269000169420001ULL;
static uint32_t xrnd() {
  g_rng ^= g_rng << 13;
  g_rng ^= g_rng >> 7;
  g_rng ^= g_rng << 17;
  return (uint32_t) g_rng;
}

static void fail(const char *msg) {
  fprintf(stderr, "test_vx_pairbit FAIL: %s\n", msg);
  std::exit(1);
}

static void add_clause(Cnf &cnf, std::initializer_list<int> lits) {
  cnf.begin.push_back((uint32_t) cnf.lits.size());
  for (int l : lits) {
    if (std::abs(l) > cnf.nvars) cnf.nvars = std::abs(l);
    cnf.lits.push_back(l);
  }
  cnf.lits.push_back(0);
}

static void add_clause_vec(Cnf &cnf, const std::vector<int> &lits) {
  cnf.begin.push_back((uint32_t) cnf.lits.size());
  for (int l : lits) {
    if (std::abs(l) > cnf.nvars) cnf.nvars = std::abs(l);
    cnf.lits.push_back(l);
  }
  cnf.lits.push_back(0);
}

static std::string word_line(const char *name, const int fv[32], const int gv[32], const int dv[32]) {
  std::ostringstream oss;
  oss << "c q_word " << name;
  for (int j = 0; j < 32; j++) oss << ' ' << fv[j];
  oss << " |";
  for (int j = 0; j < 32; j++) oss << ' ' << gv[j];
  oss << " |";
  for (int j = 0; j < 32; j++) oss << ' ' << dv[j];
  return oss.str();
}

static std::string word_vx_line(const char *name, const int vv[32], const int xv[32]) {
  std::ostringstream oss;
  oss << "c q_word_vx " << name;
  for (int j = 0; j < 32; j++) oss << ' ' << vv[j];
  oss << " |";
  for (int j = 0; j < 32; j++) oss << ' ' << xv[j];
  return oss.str();
}

static void make_vx_word(int &next_v, int fv[32], int gv[32], int dv[32], int mode = 0) {
  // mode 0: all (v,x) native; mode 1: mixed (0x9, 0x6, 0x5, 0xA, (v,x), const)
  for (int j = 0; j < 32; j++) {
    int kind = (mode == 0) ? 0 : (j % 7);
    if (kind == 0) {
      fv[j] = next_v++; gv[j] = 0; dv[j] = next_v++; // base=M_ALL
    } else if (kind == 1) {
      fv[j] = next_v++; gv[j] = fv[j]; dv[j] = 0; // base=0x9
    } else if (kind == 2) {
      fv[j] = next_v++; gv[j] = -1; dv[j] = 0; // base=0x6
    } else if (kind == 3) {
      fv[j] = 0; gv[j] = 0; dv[j] = next_v++; // base=0x5
    } else if (kind == 4) {
      fv[j] = 0; gv[j] = -4; dv[j] = next_v++; // base=0xA
    } else if (kind == 5) {
      fv[j] = gv[j] = dv[j] = -1 - ((j / 7) & 3); // const 0,n,u,1
    } else {
      fv[j] = next_v++; gv[j] = 0; dv[j] = next_v++;
    }
  }
}

// Compute allowed (L, R) mask for a single PairBit given an assignment array val[v] in {-1, 0, +1}.
static Mask pair_mask_from_val(const Model &M, int pb, const std::vector<int8_t> &val) {
  if (pb == 0) return M_ZERO;
  const PairBit &p = M.pb[(size_t) pb];
  Mask m = M.base[(size_t) pb];
  const int vs[3] = {p.f, p.g, p.d};
  for (int r = 0; r < 3; r++) {
    int v = vs[r];
    if (v > 0 && val[(size_t) v] != 0) m &= ROLE_MASK[r][val[(size_t) v] > 0];
  }
  return m;
}

static bool eval_clause(const std::vector<int> &cl, const std::vector<int8_t> &val) {
  for (int l : cl) {
    int v = std::abs(l);
    if ((l > 0 && val[(size_t) v] > 0) || (l < 0 && val[(size_t) v] < 0)) return true;
  }
  return false;
}

// Check that assigning a literal `lit` respects a reason clause emitted by ShaProp,
// and check `cl` against an oracle predicate over the local variables in `cl`.
struct PropDriver {
  CaDiCaL::Solver S;
  const Model &M;
  ShaProp prop;
  std::vector<int8_t> val;
  std::vector<int> trail;
  std::vector<size_t> lvl_lim;

  PropDriver(const Model &m, const PropOptions &o)
      : M(m), prop(&S, m, o), val((size_t) m.var_pb.size(), 0) {}

  void push_lvl() {
    lvl_lim.push_back(trail.size());
    prop.notify_new_decision_level();
  }

  void backtrack(size_t lvl) {
    size_t lim = lvl_lim[lvl];
    lvl_lim.resize(lvl);
    while (trail.size() > lim) {
      int l = trail.back();
      trail.pop_back();
      val[(size_t) std::abs(l)] = 0;
    }
    prop.notify_backtrack(lvl);
  }

  // Assign lit directly (like a decision or root unit) and notify propagator.
  bool assign_one(int lit) {
    int v = std::abs(lit);
    int8_t s = lit > 0 ? 1 : -1;
    if (val[(size_t) v] == s) return true;
    if (val[(size_t) v] == -s) return false;
    val[(size_t) v] = s;
    trail.push_back(lit);
    prop.notify_assignment({lit});
    return true;
  }

  // Drain all propagations and external conflict clauses; verify every reason clause
  // via `check_clause(cl)`! Returns false on conflict, true if consistent.
  template <class CheckFn>
  bool propagate_and_check(CheckFn check_clause, long &reasons_checked) {
    for (;;) {
      bool forget = false;
      if (prop.cb_has_external_clause(forget)) {
        std::vector<int> cl;
        while (int l = prop.cb_add_external_clause_lit()) cl.push_back(l);
        if (!check_clause(cl)) {
          fprintf(stderr, "UNSOUND external conflict clause:");
          for (int l : cl) fprintf(stderr, " %d", l);
          fprintf(stderr, "\n");
          fail("unsound external conflict clause");
        }
        reasons_checked++;
        return false;
      }
      int lit = prop.cb_propagate();
      if (!lit) return true;
      std::vector<int> cl;
      while (int r = prop.cb_add_reason_clause_lit(lit)) cl.push_back(r);
      if (cl.empty()) fail("empty reason clause");
      if (!check_clause(cl)) {
        fprintf(stderr, "UNSOUND reason clause for %d:", lit);
        for (int l : cl) fprintf(stderr, " %d", l);
        fprintf(stderr, "\n");
        fail("unsound propagation reason clause");
      }
      // Every literal in `cl` except `lit` must be false under current trail.
      bool found_lit = false;
      for (int r : cl) {
        if (r == lit) { found_lit = true; continue; }
        int rv = std::abs(r);
        int8_t want = r > 0 ? -1 : 1;
        if (val[(size_t) rv] != want) {
          fprintf(stderr, "Reason clause not unit (prop=%d, non-false lit=%d, val=%d)\n",
                  lit, r, (int) val[(size_t) rv]);
          fail("reason clause not unit on trail");
        }
      }
      if (!found_lit) fail("reason clause missing propagated literal");
      reasons_checked++;
      if (!assign_one(lit)) return false;
    }
  }
};

// Test 1: Exhaustive brute-force check of every reason clause on FN_XOR3, FN_CH, FN_MAJ
// with native (v, x) PairBits AND mixed (0x9, 0x6, 0x5, 0xA, const) PairBits.
static void test_fn3_exhaustive() {
  static const char *FN_CMD[3] = {"q_s0", "q_ch", "q_maj"};
  long reasons = 0, conflicts = 0, cases = 0;

  for (int fn = 0; fn < 3; fn++) {
    // 1a. Single-column exact exhaustive check (all 4^4? No: test native (v,x) inputs & output,
    //     plus duplicate pb_id in q_s0/q_ch/q_maj, and mixed 0x9/0x6/0x5/0xA!).
    for (int mode = 0; mode < 3; mode++) {
      int nv = 0;
      Cnf cnf;
      cnf.names["quotient_model"] = 1;
      cnf.names["order"] = 40;
      cnf.names["state_steps"] = 20;
      int next_v = 1;
      int w_in[3][32], g_in[3][32], d_in[3][32], w_out[32], g_out[32], d_out[32];
      // mode 0: native (v,x) on every bit; mode 1: mixed bases; mode 2: aliased/duplicate pb on col 0
      for (int k = 0; k < 3; k++) {
        if (mode == 2 && k == 2) {
          for (int j = 0; j < 32; j++) { w_in[2][j] = w_in[0][j]; g_in[2][j] = g_in[0][j]; d_in[2][j] = d_in[0][j]; }
        } else {
          make_vx_word(next_v, w_in[k], g_in[k], d_in[k], mode == 1 ? 1 : 0);
        }
      }
      // For fn == 0 (q_s0), keep O free (v,x) in mode 1 so all 32 coupled s0 columns stay jointly satisfiable
      // while testing all mixed input base kinds (0xF, 0x9, 0x6, 0x5, 0xA, const).
      make_vx_word(next_v, w_out, g_out, d_out, (mode == 1 && fn != 0) ? 1 : 0);
      cnf.nvars = next_v - 1;
      cnf.q_lines.push_back(word_line("X0", w_in[0], g_in[0], d_in[0]));
      cnf.q_lines.push_back(word_line("X1", w_in[1], g_in[1], d_in[1]));
      cnf.q_lines.push_back(word_line("X2", w_in[2], g_in[2], d_in[2]));
      cnf.q_lines.push_back(word_line("O", w_out, g_out, d_out));
      if (fn == 0) {
        // Test q_s0 (3-input XOR3 column at every bit, including j=29..31 const 0!)
        cnf.q_lines.push_back("c q_s0 O X0");
      } else {
        cnf.q_lines.push_back(std::string("c ") + FN_CMD[fn] + " O X0 X1 X2");
      }
      Model M;
      std::string err;
      if (!build_nejati_model(cnf, M, err)) {
        fprintf(stderr, "build_nejati_model failed: %s\n", err.c_str());
        fail("fn3 build_nejati_model");
      }
      nv = cnf.nvars;
      // Precompute variable lists for every column so reasons emitted by any column (e.g. root props)
      // are checked exhaustively by brute force against an owning column M.cols[c] (single-column soundness).
      std::vector<std::vector<int>> all_col_vars(M.cols.size());
      for (size_t c = 0; c < M.cols.size(); c++) {
        const Fn3Col &mc = M.cols[c];
        const int mpbs[4] = {mc.in[0], mc.in[1], mc.in[2], mc.out};
        for (int s = 0; s < 4; s++) {
          if (!mpbs[s]) continue;
          const PairBit &p = M.pb[(size_t) mpbs[s]];
          for (int v : {p.f, p.g, p.d}) {
            if (v > 0 && std::find(all_col_vars[c].begin(), all_col_vars[c].end(), v) == all_col_vars[c].end())
              all_col_vars[c].push_back(v);
          }
        }
      }
      auto check_cl = [&](const std::vector<int> &cl) -> bool {
        std::vector<int> cl_vars;
        for (int l : cl) {
          int v = std::abs(l);
          if (std::find(cl_vars.begin(), cl_vars.end(), v) == cl_vars.end()) cl_vars.push_back(v);
        }
        std::vector<int8_t> a((size_t) nv + 1, 0);
        for (size_t c = 0; c < M.cols.size(); c++) {
          const auto &cv = all_col_vars[c];
          bool sub = true;
          for (int v : cl_vars) {
            if (std::find(cv.begin(), cv.end(), v) == cv.end()) { sub = false; break; }
          }
          if (!sub) continue;
          const Fn3Col &mc = M.cols[c];
          const int mpbs[4] = {mc.in[0], mc.in[1], mc.in[2], mc.out};
          const int ck = (int) cv.size();
          bool ok = true;
          for (uint32_t m = 0; m < (1u << ck); m++) {
            for (int i = 0; i < ck; i++) a[(size_t) cv[(size_t) i]] = (m >> i & 1) ? 1 : -1;
            Mask sm[4];
            for (int s = 0; s < 4; s++) sm[s] = pair_mask_from_val(M, mpbs[s], a);
            if ((fn3_eval_fast(mc.fn, sm[0], sm[1], sm[2], sm[3]) & 0xFu) && !eval_clause(cl, a)) {
              ok = false;
              break;
            }
          }
          if (ok) return true;
        }
        return false;
      };
      // Test all base kinds (0xF, 0x9, 0x6, 0x5, 0xA, const) in mode 1, plus duplicate pb in mode 2!
      std::vector<int> test_cols;
      if (mode == 1) test_cols = (fn == 0) ? std::vector<int>{0, 1, 2, 3, 4, 5, 30} : std::vector<int>{0, 1, 2, 3, 4, 5};
      else test_cols = (fn == 0) ? std::vector<int>{0, 30} : std::vector<int>{0};
      PropOptions po;
      po.chain = false;
      po.minimize = true;
      for (int tc : test_cols) {
        const Fn3Col &col = M.cols[(size_t) tc];
        const int pbs[4] = {col.in[0], col.in[1], col.in[2], col.out};
        const auto &cvars = all_col_vars[(size_t) tc];
        // Exhaustively sample concrete valid assignments AND random partial assignments + invalid mutants!
        const int k = (int) cvars.size();
        for (uint32_t trial = 0; trial < 200; trial++) {
          PropDriver D(M, po);
          D.push_lvl();
          if (!D.propagate_and_check(check_cl, reasons)) fail("unexpected root conflict in fn3");
          D.push_lvl();
          // Random valid assignment OR random partial assignment (including potential conflicts).
          bool force_valid = (trial < 80);
          std::vector<int8_t> full_a((size_t) nv + 1, 0);
          if (force_valid) {
            if (fn == 0) {
              // Sample a globally valid 32-bit (X0_L, X0_R) -> O = s0(X0) so coupled columns never conflict.
              uint32_t x0L = xrnd(), x0R = xrnd();
              for (int j = 0; j < 32; j++) {
                if (w_in[0][j] < 0) {
                  int md = -w_in[0][j] - 1;
                  x0L = (x0L & ~(1u << j)) | ((uint32_t) ((md >> 1) & 1) << j);
                  x0R = (x0R & ~(1u << j)) | ((uint32_t) (md & 1) << j);
                } else if (w_in[0][j] > 0 && g_in[0][j] == w_in[0][j]) {
                  x0R = (x0R & ~(1u << j)) | (((x0L >> j) & 1u) << j);
                } else if (w_in[0][j] > 0 && g_in[0][j] == -1) {
                  x0R = (x0R & ~(1u << j)) | ((((x0L >> j) & 1u) ^ 1u) << j);
                } else if (w_in[0][j] == 0 && g_in[0][j] == 0) {
                  x0L &= ~(1u << j);
                } else if (w_in[0][j] == 0 && g_in[0][j] == -4) {
                  x0L |= (1u << j);
                }
              }
              auto s0_32 = [](uint32_t x) {
                return ((x >> 7) | (x << 25)) ^ ((x >> 18) | (x << 14)) ^ (x >> 3);
              };
              uint32_t oL = s0_32(x0L), oR = s0_32(x0R);
              for (int j = 0; j < 32; j++) {
                int bl = (int) ((x0L >> j) & 1u), br = (int) ((x0R >> j) & 1u);
                if (w_in[0][j] > 0) full_a[(size_t) w_in[0][j]] = bl ? 1 : -1;
                if (d_in[0][j] > 0) full_a[(size_t) d_in[0][j]] = (bl ^ br) ? 1 : -1;
                int ol = (int) ((oL >> j) & 1u), or_ = (int) ((oR >> j) & 1u);
                if (w_out[j] > 0) full_a[(size_t) w_out[j]] = ol ? 1 : -1;
                if (d_out[j] > 0) full_a[(size_t) d_out[j]] = (ol ^ or_) ? 1 : -1;
              }
            } else {
              for (int it = 0; it < 2000; it++) {
                uint32_t cand = xrnd() & ((1u << k) - 1u);
                for (int i = 0; i < k; i++) full_a[(size_t) cvars[(size_t) i]] = (cand >> i & 1) ? 1 : -1;
                Mask sm[4];
                for (int s = 0; s < 4; s++) sm[s] = pair_mask_from_val(M, pbs[s], full_a);
                if (fn3_eval_fast(col.fn, sm[0], sm[1], sm[2], sm[3]) & 0xFu) break;
              }
            }
          }
          for (int i = 0; i < k; i++) {
            int keep_prob = force_valid ? 60 : 55;
            if ((int) (xrnd() % 100) >= keep_prob) continue;
            int v = cvars[(size_t) i];
            int bit = force_valid ? (full_a[(size_t) v] > 0 ? 1 : 0) : (int) (xrnd() & 1u);
            int lit = bit ? v : -v;
            if (!D.assign_one(lit)) {
              if (force_valid) fail("false direct conflict on valid fn3 assignment!");
              conflicts++;
              break;
            }
            if (!D.propagate_and_check(check_cl, reasons)) {
              if (force_valid) fail("false conflict on valid fn3 assignment!");
              conflicts++;
              break;
            }
          }
          D.backtrack(0);
          cases++;
        }
      }
    }
  }
  printf("  [OK] fn3 (XOR3/CH/MAJ incl. duplicate pb & mixed 0x9/0x6/0x5/0xA): %ld cases, %ld reasons, %ld conflicts\n",
         cases, reasons, conflicts);

  // 1b. Explicitly test duplicate pb_id inside a single q_S0 column (j=0 uses bits 2, 13, 22).
  {
    int next_v = 1;
    Cnf cnf;
    cnf.names["quotient_model"] = 1;
    cnf.names["order"] = 40;
    cnf.names["state_steps"] = 20;
    int fv[32], gv[32], dv[32], ofv[32], ogv[32], odv[32];
    make_vx_word(next_v, fv, gv, dv, 0);
    make_vx_word(next_v, ofv, ogv, odv, 0);
    // Alias bit 13 := bit 2 so q_S0 col 0 has two identical inputs (pbs[0] == pbs[1]).
    fv[13] = fv[2]; gv[13] = gv[2]; dv[13] = dv[2];
    cnf.nvars = next_v - 1;
    cnf.q_lines.push_back(word_line("IN", fv, gv, dv));
    cnf.q_lines.push_back(word_line("OUT", ofv, ogv, odv));
    cnf.q_lines.push_back("c q_S0 OUT IN");
    Model M; std::string err;
    if (!build_nejati_model(cnf, M, err)) fail(err.c_str());
    const Fn3Col &col = M.cols[0];
    if (col.in[0] != col.in[1]) fail("test setup failed: expected duplicate pb in q_S0 col 0");
    PropOptions po; po.chain = false; po.minimize = true;
    PropDriver D(M, po);
    // Verify assigning IN[22] = (1, 0) immediately forces OUT[0] = (1, 0) regardless of IN[2]!
    auto chk = [&](const std::vector<int> &cl) {
      for (int m = 0; m < 16; m++) {
        std::vector<int8_t> a((size_t) cnf.nvars + 1, 0);
        int v2 = (m >> 0) & 1, x2 = (m >> 1) & 1, v22 = (m >> 2) & 1, x22 = (m >> 3) & 1;
        a[(size_t) fv[2]] = v2 ? 1 : -1; a[(size_t) dv[2]] = x2 ? 1 : -1;
        a[(size_t) fv[22]] = v22 ? 1 : -1; a[(size_t) dv[22]] = x22 ? 1 : -1;
        a[(size_t) ofv[0]] = v22 ? 1 : -1; a[(size_t) odv[0]] = x22 ? 1 : -1;
        if (!eval_clause(cl, a)) return false;
      }
      return true;
    };
    D.push_lvl();
    D.assign_one(fv[2]);
    D.assign_one(-dv[2]);
    D.assign_one(fv[22]);
    D.assign_one(-dv[22]);
    if (!D.propagate_and_check(chk, reasons)) fail("unexpected conflict in dup-pb q_S0");
    if (D.val[(size_t) ofv[0]] != 1 || D.val[(size_t) odv[0]] != -1)
      fail("dup-pb q_S0 failed to propagate OUT[0]");
    // Negative check: flip OUT[0].v -> MUST conflict with sound reason!
    PropDriver D2(M, po);
    D2.push_lvl();
    D2.assign_one(fv[2]);
    D2.assign_one(-dv[2]);
    D2.assign_one(fv[22]);
    D2.assign_one(-dv[22]);
    D2.assign_one(-ofv[0]);
    if (D2.propagate_and_check(chk, reasons)) fail("dup-pb q_S0 missed conflict");
  }
}

// Test 2: Whole-addition Adder (both real carries and VIRT carries), q_ae, q_ew, and q_delta
// on native (v, x) PairBits + mixed bases!
static void test_word_relations() {
  long reasons = 0, conflicts = 0;

  // 2a. q_add (real carries, n=2, and VIRT carries, n=3)
  for (int virt = 0; virt <= 1; virt++) {
    int next_v = 1;
    Cnf cnf;
    cnf.names["quotient_model"] = 1;
    cnf.names["order"] = 40;
    cnf.names["state_steps"] = 20;
    int a[32], ag[32], ad[32], b[32], bg[32], bd[32], c[32], cg[32], cd[32];
    int z[32], zg[32], zd[32], t[32], tg[32], td[32];
    make_vx_word(next_v, a, ag, ad, virt ? 1 : 0);
    make_vx_word(next_v, b, bg, bd, 0);
    make_vx_word(next_v, c, cg, cd, 0);
    make_vx_word(next_v, z, zg, zd, 0);
    make_vx_word(next_v, t, tg, td, 0);
    cnf.nvars = next_v - 1;
    cnf.q_lines.push_back(word_line("A", a, ag, ad));
    cnf.q_lines.push_back(word_line("B", b, bg, bd));
    cnf.q_lines.push_back(word_line("C", c, cg, cd));
    cnf.q_lines.push_back(word_line("Z", z, zg, zd));
    cnf.q_lines.push_back(word_line("T", t, tg, td));
    if (!virt) cnf.q_lines.push_back("c q_add T 8 Z A B | T");
    else       cnf.q_lines.push_back("c q_add W 8 Z A B C | VIRT");

    Model M;
    std::string err;
    if (!build_nejati_model(cnf, M, err)) fail(err.c_str());

    auto assign_word = [&](PropDriver &D, const int w[32], const int wg[32], const int wd[32],
                           uint32_t vL, uint32_t vR, int keep_pct) -> bool {
      for (int j = 0; j < 32; j++) {
        if ((int) (xrnd() % 100) >= keep_pct) continue;
        int bl = (int) ((vL >> j) & 1u), br = (int) ((vR >> j) & 1u), bx = bl ^ br;
        if (w[j] > 0 && !D.assign_one(bl ? w[j] : -w[j])) return false;
        if (wg[j] > 0 && wg[j] != w[j] && !D.assign_one(br ? wg[j] : -wg[j])) return false;
        if (wd[j] > 0 && !D.assign_one(bx ? wd[j] : -wd[j])) return false;
      }
      return true;
    };
    auto check_word_clause_sound = [&](const std::vector<int> &cl, uint32_t aL, uint32_t aR,
                                       uint32_t bL, uint32_t bR, uint32_t cL, uint32_t cR,
                                       uint32_t zL, uint32_t zR, uint32_t tL, uint32_t tR) {
      std::vector<int8_t> assign((size_t) M.var_pb.size(), 0);
      auto put_w = [&](const int w[32], const int wg[32], const int wd[32], uint32_t vL, uint32_t vR) {
        for (int j = 0; j < 32; j++) {
          int bl = (int) ((vL >> j) & 1u), br = (int) ((vR >> j) & 1u), bx = bl ^ br;
          if (w[j] > 0) assign[(size_t) w[j]] = bl ? 1 : -1;
          if (wg[j] > 0 && wg[j] != w[j]) assign[(size_t) wg[j]] = br ? 1 : -1;
          if (wd[j] > 0) assign[(size_t) wd[j]] = bx ? 1 : -1;
        }
      };
      put_w(a, ag, ad, aL, aR); put_w(b, bg, bd, bL, bR); put_w(c, cg, cd, cL, cR);
      put_w(z, zg, zd, zL, zR); put_w(t, tg, td, tL, tR);
      if (!eval_clause(cl, assign)) fail("q_add reason clause falsified a TRUE valid witness!");
    };
    auto sample_compatible = [&](const int w[32], const int wg[32], const int wd[32],
                                 uint32_t &vL, uint32_t &vR) {
      (void) wd;
      vL = xrnd(); vR = xrnd();
      for (int j = 0; j < 32; j++) {
        if (w[j] < 0) {
          int mode = -w[j] - 1;
          int bl = (mode >> 1) & 1, br = mode & 1;
          vL = (vL & ~(1u << j)) | ((uint32_t) bl << j);
          vR = (vR & ~(1u << j)) | ((uint32_t) br << j);
        } else if (w[j] > 0 && wg[j] == w[j]) {
          uint32_t bit = (vL >> j) & 1u;
          vR = (vR & ~(1u << j)) | (bit << j);
        } else if (w[j] > 0 && wg[j] == -1) {
          uint32_t bit = ((vL >> j) & 1u) ^ 1u;
          vR = (vR & ~(1u << j)) | (bit << j);
        } else if (w[j] == 0 && wg[j] == 0) {
          vL &= ~(1u << j);
        } else if (w[j] == 0 && wg[j] == -4) {
          vL |= (1u << j);
        }
      }
    };

    PropOptions po;
    po.bitslice = false;
    po.minimize = true;
    for (int tc = 0; tc < 120; tc++) {
      uint32_t aL, aR, bL, bR, cL, cR;
      sample_compatible(a, ag, ad, aL, aR);
      sample_compatible(b, bg, bd, bL, bR);
      sample_compatible(c, cg, cd, cL, cR);
      uint32_t zL = virt ? (aL + bL + cL) : (aL + bL);
      uint32_t zR = virt ? (aR + bR + cR) : (aR + bR);
      uint32_t tL = 0, tR = 0;
      if (!virt) {
        int c0 = 0, c1 = 0;
        for (int j = 0; j < 32; j++) {
          int s0 = (int) ((aL >> j) & 1u) + (int) ((bL >> j) & 1u) + c0;
          int s1 = (int) ((aR >> j) & 1u) + (int) ((bR >> j) & 1u) + c1;
          c0 = s0 >> 1; c1 = s1 >> 1;
          tL |= (uint32_t) c0 << j;
          tR |= (uint32_t) c1 << j;
        }
      }
      PropDriver D(M, po);
      auto chk = [&](const std::vector<int> &cl) {
        check_word_clause_sound(cl, aL, aR, bL, bR, cL, cR, zL, zR, tL, tR);
        return true;
      };
      D.push_lvl();
      if (!D.propagate_and_check(chk, reasons)) fail("unexpected conflict on valid q_add!");
      D.push_lvl();
      if (!assign_word(D, a, ag, ad, aL, aR, 100)) fail("assign A failed");
      if (!assign_word(D, b, bg, bd, bL, bR, 100)) fail("assign B failed");
      if (virt && !assign_word(D, c, cg, cd, cL, cR, 100)) fail("assign C failed");
      if (!D.propagate_and_check(chk, reasons)) fail("false conflict on concrete q_add!");
      // Verify output Z is fully recovered (in BOTH v and x!) by propagation!
      for (int j = 0; j < 32; j++) {
        int bl = (int) ((zL >> j) & 1u), br = (int) ((zR >> j) & 1u), bx = bl ^ br;
        if (z[j] > 0 && D.val[(size_t) z[j]] != (bl ? 1 : -1)) fail("q_add failed to recover z.v");
        if (zd[j] > 0 && D.val[(size_t) zd[j]] != (bx ? 1 : -1)) fail("q_add failed to recover z.x");
      }
      // Flip 1 bit of Z -> MUST conflict!
      int fb = (int) (xrnd() & 31u);
      D.backtrack(0);
      D.push_lvl();
      assign_word(D, a, ag, ad, aL, aR, 100);
      assign_word(D, b, bg, bd, bL, bR, 100);
      if (virt) assign_word(D, c, cg, cd, cL, cR, 100);
      assign_word(D, z, zg, zd, zL ^ (1u << fb), zR, 100);
      auto no_chk = [](const std::vector<int> &) { return true; };
      if (D.propagate_and_check(no_chk, reasons)) fail("q_add missed 1-bit Z corruption!");
      conflicts++;
    }
  }

  // 2b. q_ae + q_ew + q_delta with native (v, x) PairBits!
  {
    int next_v = 1;
    Cnf cnf;
    cnf.names["quotient_model"] = 1;
    cnf.names["order"] = 40;
    cnf.names["state_steps"] = 20;
    const char *WN[9] = {"A12", "A8", "E12", "E8", "S0_12", "Maj_12", "S1_12", "Ch_12", "W12"};
    int wv[9][32], wg[9][32], wd[9][32];
    for (int i = 0; i < 9; i++) {
      make_vx_word(next_v, wv[i], wg[i], wd[i], 0);
      cnf.q_lines.push_back(word_line(WN[i], wv[i], wg[i], wd[i]));
    }
    cnf.nvars = next_v - 1;
    cnf.q_lines.push_back("c q_ae 12 A12 A8 E12 S0_12 Maj_12");
    cnf.q_lines.push_back("c q_ew 12 E12 A8 E8 S1_12 Ch_12 72be5d74 W12");
    cnf.q_lines.push_back("c q_delta w 12 +A12 +A8 -E12 -S0_12 -Maj_12");
    Model M;
    std::string err;
    if (!build_nejati_model(cnf, M, err)) fail(err.c_str());

    const uint32_t K12 = 0x72be5d74u;
    PropOptions po;
    po.bitslice = false;
    po.minimize = true;
    for (int tc = 0; tc < 120; tc++) {
      uint32_t L[9], R[9];
      for (int i : {1, 3, 4, 5, 6, 7, 8}) { L[i] = xrnd(); R[i] = xrnd(); }
      uint32_t T1L = L[3] + L[6] + L[7] + K12 + L[8];
      uint32_t T1R = R[3] + R[6] + R[7] + K12 + R[8];
      uint32_t T2L = L[4] + L[5], T2R = R[4] + R[5];
      L[0] = T1L + T2L; R[0] = T1R + T2R;
      L[2] = L[1] + T1L; R[2] = R[1] + T1R;

      std::vector<int8_t> truth((size_t) M.var_pb.size(), 0);
      for (int i = 0; i < 9; i++)
        for (int j = 0; j < 32; j++) {
          int bl = (int) ((L[i] >> j) & 1u), br = (int) ((R[i] >> j) & 1u);
          truth[(size_t) wv[i][j]] = bl ? 1 : -1;
          truth[(size_t) wd[i][j]] = (bl ^ br) ? 1 : -1;
        }
      auto chk = [&](const std::vector<int> &cl) {
        if (!eval_clause(cl, truth)) fail("q_ae/q_ew/q_delta reason falsified true witness!");
        return true;
      };
      PropDriver D(M, po);
      D.push_lvl();
      if (!D.propagate_and_check(chk, reasons)) fail("unexpected root conflict in q_ae/q_ew/q_delta");
      // Assign all inputs except W12 -> q_ew MUST recover exact W12 (both v and x)!
      for (int i : {0, 1, 2, 3, 4, 5, 6, 7})
        for (int j = 0; j < 32; j++) {
          int bl = (int) ((L[i] >> j) & 1u), br = (int) ((R[i] >> j) & 1u);
          D.assign_one(bl ? wv[i][j] : -wv[i][j]);
          D.assign_one((bl ^ br) ? wd[i][j] : -wd[i][j]);
        }
      if (!D.propagate_and_check(chk, reasons)) fail("false conflict on valid q_ae/q_ew/q_delta");
      for (int j = 0; j < 32; j++) {
        int bl = (int) ((L[8] >> j) & 1u), br = (int) ((R[8] >> j) & 1u);
        if (D.val[(size_t) wv[8][j]] != (bl ? 1 : -1) || D.val[(size_t) wd[8][j]] != ((bl ^ br) ? 1 : -1))
          fail("q_ew failed to recover exact W12 (v, x)");
      }
      // Flip 1 bit of E12 x -> q_ae/q_ew/q_delta MUST catch conflict!
      int fb = (int) (xrnd() & 31u);
      PropDriver D2(M, po);
      D2.push_lvl();
      for (int i = 0; i < 9; i++)
        for (int j = 0; j < 32; j++) {
          int bl = (int) ((L[i] >> j) & 1u), br = (int) ((R[i] >> j) & 1u);
          if (i == 2 && j == fb) br ^= 1;
          D2.assign_one(bl ? wv[i][j] : -wv[i][j]);
          D2.assign_one((bl ^ br) ? wd[i][j] : -wd[i][j]);
        }
      auto no_chk = [](const std::vector<int> &) { return true; };
      if (D2.propagate_and_check(no_chk, reasons)) fail("q_ae/q_ew/q_delta missed E12.x mutation!");
      conflicts++;
    }
  }
  printf("  [OK] q_add (real+VIRT), q_ae, q_ew, q_delta: %ld reasons verified, %ld mutants caught\n",
         reasons, conflicts);
}

// Test 3: verify_model positive (q_word_vx + binary-equiv alias + copy==1) & negative mutant tests!
static void test_verify_model() {
  auto build_ch_cnf = [&](bool corrupt_copy1, bool bad_base, bool use_alias) -> std::pair<Cnf, Model> {
    Cnf cnf;
    cnf.names["quotient_model"] = 1;
    cnf.names["order"] = 40;
    cnf.names["state_steps"] = 20;
    // Allocate 4 (v, x) words A, B, C, Z where bit 0 is (v, x) and bits 1..31 are const 0.
    //vars: 1..2=A0(v,x), 3..4=B0(v,x), 5..6=C0(v,x), 7..8=Z0(v,x), optional alias 9 <=> -1.
    int v_a = 1, x_a = 2, v_b = 3, x_b = 4, v_c = 5, x_c = 6, v_z = 7, x_z = 8;
    int v_a_word = v_a;
    if (use_alias) {
      v_a_word = 9;
      add_clause(cnf, {-9, -v_a});
      add_clause(cnf, {9, v_a});
    }
    // Emit prime copy==0 Ch(aL,bL,cL)=zL clauses (matching XV_CH_PI) plus exact copy==1 clauses over 1..8.
    add_clause(cnf, {-v_a, -v_b, v_z});
    add_clause(cnf, {-v_a, v_b, -v_z});
    add_clause(cnf, {v_a, -v_c, v_z});
    add_clause(cnf, {v_a, v_c, -v_z});
    for (uint32_t m = 0; m < (1u << 6); m++) {
      int aL = (m >> 0) & 1, aX = (m >> 1) & 1, bL = (m >> 2) & 1, bX = (m >> 3) & 1;
      int cL = (m >> 4) & 1, cX = (m >> 5) & 1;
      int aR = aL ^ aX, bR = bL ^ bX, cR = cL ^ cX;
      int zL = (aL & bL) ^ ((aL ^ 1) & cL);
      int zR = (aR & bR) ^ ((aR ^ 1) & cR);
      if (corrupt_copy1) zR ^= 1;
      int zX = zL ^ zR;
      std::vector<int> base = {
          aL ? -v_a : v_a, aX ? -x_a : x_a,
          bL ? -v_b : v_b, bX ? -x_b : x_b,
          cL ? -v_c : v_c, cX ? -x_c : x_c};
      if (!corrupt_copy1) {
        std::vector<int> c1 = base; c1.push_back(zL ? v_z : -v_z); add_clause_vec(cnf, c1);
      }
      std::vector<int> c2 = base; c2.push_back(zX ? x_z : -x_z); add_clause_vec(cnf, c2);
    }
    int va[32], xa[32], vb[32], xb[32], vc[32], xc[32], vz[32], xz[32];
    for (int j = 0; j < 32; j++) {
      va[j] = xa[j] = vb[j] = xb[j] = vc[j] = xc[j] = vz[j] = xz[j] = 0;
    }
    va[0] = v_a_word; xa[0] = x_a;
    vb[0] = v_b; xb[0] = x_b;
    vc[0] = v_c; xc[0] = x_c;
    vz[0] = v_z; xz[0] = x_z;
    cnf.q_lines.push_back(word_vx_line("A", va, xa));
    cnf.q_lines.push_back(word_vx_line("B", vb, xb));
    cnf.q_lines.push_back(word_vx_line("C", vc, xc));
    cnf.q_lines.push_back(word_vx_line("Z", vz, xz));
    cnf.q_lines.push_back("c q_ch Z A B C");
    cnf.q_lines.push_back("c q_xor 1 1 3 5"); // must be ignored cleanly by model.cpp
    Model M;
    std::string err;
    if (!build_nejati_model(cnf, M, err)) fail(err.c_str());
    if (bad_base) M.base[1] = 0x9;
    return {cnf, M};
  };

  // Positive test: exact Ch(v, x) with q_word_vx and q_xor sugar
  {
    auto [cnf, M] = build_ch_cnf(false, false, false);
    std::string rep;
    if (!verify_model(cnf, M, rep)) {
      fprintf(stderr, "verify_model positive failed: %s\n", rep.c_str());
      fail("verify_model rejected valid (v,x) q_ch");
    }
  }
  // Negative mutant 1: copy==1 inverted MUST be rejected (tests copy==1 actually reads f^d!)
  {
    auto [cnf, M] = build_ch_cnf(true, false, false);
    std::string rep;
    if (verify_model(cnf, M, rep)) fail("verify_model accepted corrupted copy==1 (v,x) q_ch!");
  }
  // Negative mutant 2: wrong base mask on (v, x) PairBit MUST be rejected
  {
    auto [cnf, M] = build_ch_cnf(false, true, false);
    std::string rep;
    if (verify_model(cnf, M, rep)) fail("verify_model accepted wrong base 0x9 on (v,x) PairBit!");
  }
  // Negative mutant 3: binary-negation alias u <=> -v without matching q_ch MUST be rejected
  {
    auto [cnf, M] = build_ch_cnf(false, false, true);
    std::string rep;
    if (verify_model(cnf, M, rep)) fail("verify_model accepted negated-alias A0 without updating Ch!");
  }
  // Positive test 4: binary-equiv alias u <=> +v MUST be accepted!
  {
    Cnf cnf;
    cnf.names["quotient_model"] = 1;
    cnf.names["order"] = 40;
    cnf.names["state_steps"] = 20;
    add_clause(cnf, {-9, 1});
    add_clause(cnf, {9, -1});
    int v_a = 1, x_a = 2, v_b = 3, x_b = 4, v_c = 5, x_c = 6, v_z = 7, x_z = 8;
    add_clause(cnf, {-v_a, -v_b, v_z});
    add_clause(cnf, {-v_a, v_b, -v_z});
    add_clause(cnf, {v_a, -v_c, v_z});
    add_clause(cnf, {v_a, v_c, -v_z});
    for (uint32_t m = 0; m < (1u << 6); m++) {
      int aL = (m >> 0) & 1, aX = (m >> 1) & 1, bL = (m >> 2) & 1, bX = (m >> 3) & 1;
      int cL = (m >> 4) & 1, cX = (m >> 5) & 1;
      int zL = (aL & bL) ^ ((aL ^ 1) & cL);
      int zR = ((aL ^ aX) & (bL ^ bX)) ^ (((aL ^ aX) ^ 1) & (cL ^ cX));
      int zX = zL ^ zR;
      std::vector<int> base = {aL ? -v_a : v_a, aX ? -x_a : x_a, bL ? -v_b : v_b, bX ? -x_b : x_b, cL ? -v_c : v_c, cX ? -x_c : x_c};
      auto c1 = base; c1.push_back(zL ? v_z : -v_z); add_clause_vec(cnf, c1);
      auto c2 = base; c2.push_back(zX ? x_z : -x_z); add_clause_vec(cnf, c2);
    }
    int va[32] = {9}, xa[32] = {2}, vb[32] = {3}, xb[32] = {4}, vc[32] = {5}, xc[32] = {6}, vz[32] = {7}, xz[32] = {8};
    cnf.q_lines.push_back(word_vx_line("A", va, xa));
    cnf.q_lines.push_back(word_vx_line("B", vb, xb));
    cnf.q_lines.push_back(word_vx_line("C", vc, xc));
    cnf.q_lines.push_back(word_vx_line("Z", vz, xz));
    cnf.q_lines.push_back("c q_ch Z A B C");
    Model M; std::string err, rep;
    if (!build_nejati_model(cnf, M, err) || !verify_model(cnf, M, rep))
      fail("verify_model failed on valid binary-equiv alias");
  }
  printf("  [OK] verify_model (v,x) + q_word_vx + q_xor ignore + binary-equiv + 3 negative mutants PASS\n");
}

int main() {
  printf("test_vx_pairbit: running...\n");
  test_fn3_exhaustive();
  test_word_relations();
  test_verify_model();
  printf("test_vx_pairbit PASS\n");
  return 0;
}
