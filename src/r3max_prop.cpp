// r3max_prop.cpp -- Implementation of Upgrades (U2) + (U3) + (U4).
#include "r3max_prop.hpp"
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#endif

namespace shaman {

namespace {

inline uint64_t r3_ticks() {
#if defined(__x86_64__) || defined(_M_X64)
  return __rdtsc();
#elif defined(__aarch64__)
  uint64_t v = 0;
  asm volatile("mrs %0, cntvct_el0" : "=r"(v));
  return v;
#else
  return 0;
#endif
}

[[noreturn]] void r3_die(const char *msg) {
  fprintf(stderr, "shaman: r3max_prop internal error: %s\n", msg);
  fflush(stderr);
  std::abort();
}

inline int8_t lit_sign(int lit) { return lit > 0 ? 1 : -1; }

inline int lit_var(int lit) { return lit < 0 ? -lit : lit; }

inline size_t word_popcount(const uint64_t *w, size_t n) {
  size_t c = 0;
  for (size_t i = 0; i < n; ++i) c += (size_t) __builtin_popcountll(w[i]);
  return c;
}

inline int word_first_bit(const uint64_t *w, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    if (w[i]) return (int) (i * 64u + (size_t) __builtin_ctzll(w[i]));
  }
  return -1;
}

inline int maj_bit(int a, int b, int c) { return (a & b) | (a & c) | (b & c); }

inline int ch_bit(int e, int f, int g) { return (e & f) | ((e ^ 1) & g); }

inline int mask_allows_bit(Mask m, int role, int bit_val) {
  // role 0 = f (L), role 1 = g (R), role 2 = d (L^R)
  return (m & ROLE_MASK[role][bit_val]) != 0;
}

inline bool mask_allows_vx(Mask m, int v_bit, int x_bit) {
  const int g_bit = v_bit ^ x_bit;
  const int k = v_bit + 2 * g_bit;
  return ((m >> k) & 1u) != 0;
}

inline Mask vx_singleton(int v_bit, int x_bit) {
  const int g_bit = v_bit ^ x_bit;
  return (Mask) (1u << (v_bit + 2 * g_bit));
}

inline bool parse_strict_long(const std::string &tok, long &out) {
  if (tok.empty()) return false;
  char *endp = nullptr;
  errno = 0;
  const long v = std::strtol(tok.c_str(), &endp, 10);
  if (errno || endp == tok.c_str() || *endp != '\0') return false;
  out = v;
  return true;
}

inline bool parse_strict_float(const std::string &tok, float &out) {
  if (tok.empty()) return false;
  char *endp = nullptr;
  errno = 0;
  const float v = std::strtof(tok.c_str(), &endp);
  if (errno || endp == tok.c_str() || *endp != '\0' || !std::isfinite(v)) return false;
  out = v;
  return true;
}

inline void sort_dedup_ints(std::vector<int> &v) {
  std::sort(v.begin(), v.end());
  v.erase(std::unique(v.begin(), v.end()), v.end());
}

} // namespace

// ============================================================================
// (U2) R3MaxXorProp Implementation
// ============================================================================
void R3MaxXorProp::clear() {
  stats_ = R3MaxXorStats{};
  finalized_ = false;
  root_unsat_ = false;
  root_units_emitted_ = false;
  nvars_ = 0;
  comb_words_ = 0;
  rows_.clear();
  unit_rows_.clear();
  obs_vars_.clear();
  var_to_xv_.clear();
  watches_.clear();
  xv_blocks_.clear();
  blocks_.clear();
  dirty_blocks_cnt_ = 0;
  val_.clear();
  stamp_.clear();
  trail_.clear();
  lim_.clear();
  watch_q_.clear();
  in_watch_q_.clear();
  var_comb_.clear();
  has_var_comb_.clear();
  clash_lit_ = 0;
  clash_comb_.clear();
  tmp_comb_.clear();
  pending_combs_.clear();
  pending_xv_mark_.clear();
  ge_row_off_.clear();
  ge_open_cols_.clear();
  ge_src_row_.clear();
  ge_src_rhs_.clear();
  ge_col_deg_.clear();
  ge_col_rxor_.clear();
  ge_touched_cols_.clear();
  ge_deg1_cnt_.clear();
  ge_peeled_.clear();
  ge_peel_q_.clear();
  ge_mat_.clear();
  ge_comb_.clear();
  ge_rhs_.clear();
  ge_row_wt_.clear();
  rec_parity_.clear();
  rec_touched_.clear();
  rec_xvars_.clear();
}

bool R3MaxXorProp::parse_q_xor_line(const std::string &line, int max_var, std::string &err) {
  std::istringstream iss(line);
  std::string ctok, tag, rhs_tok;
  if (!(iss >> ctok >> tag) || ctok != "c" || (tag != "q_xor" && tag != "q_xor_atom")) {
    err = "bad c q_xor header: " + line;
    return false;
  }
  if (!(iss >> rhs_tok)) {
    err = "c q_xor missing rhs: " + line;
    return false;
  }
  long rhs = 0;
  if (!parse_strict_long(rhs_tok, rhs) || (rhs != 0 && rhs != 1)) {
    err = "c q_xor rhs must be 0 or 1: " + line;
    return false;
  }
  std::vector<int> lits;
  std::string tok;
  while (iss >> tok) {
    if (!tok.empty() && tok[0] == '#') break;
    long lv = 0;
    if (!parse_strict_long(tok, lv) || lv == LONG_MIN) {
      err = "c q_xor invalid literal '" + tok + "': " + line;
      return false;
    }
    if (lv == 0) break;
    const long av = lv < 0 ? -lv : lv;
    if (av <= 0 || av > (long) (INT_MAX - 1) || (max_var > 0 && av > (long) max_var)) {
      err = "c q_xor literal out of range '" + tok + "': " + line;
      return false;
    }
    lits.push_back((int) lv);
  }
  return add_xor((int) rhs, lits, err);
}

bool R3MaxXorProp::add_xor(int rhs, const std::vector<int> &lits, std::string &err) {
  if (finalized_) {
    err = "R3MaxXorProp::add_xor called after finalize()";
    return false;
  }
  uint8_t r = (uint8_t) (rhs & 1);
  std::vector<int> vars;
  vars.reserve(lits.size());
  for (int l : lits) {
    if (l == 0 || l == INT_MIN) {
      err = "R3MaxXorProp::add_xor invalid literal 0/INT_MIN";
      return false;
    }
    if (l < 0) {
      r ^= 1u;
      vars.push_back(-l);
    } else {
      vars.push_back(l);
    }
  }
  // Sort and cancel duplicates mod 2: v ^ v == 0.
  std::sort(vars.begin(), vars.end());
  std::vector<int> norm;
  norm.reserve(vars.size());
  for (size_t i = 0; i < vars.size();) {
    size_t j = i + 1;
    while (j < vars.size() && vars[j] == vars[i]) ++j;
    if ((j - i) & 1u) norm.push_back(vars[i]);
    i = j;
  }
  stats_.rows_orig++;
  if (norm.empty()) {
    if (r) root_unsat_ = true;
    return true;
  }
  OrigRow row;
  row.rhs = r;
  row.vars = std::move(norm);
  rows_.push_back(std::move(row));
  return true;
}

bool R3MaxXorProp::load_from_cnf(const Cnf &cnf, std::string &err) {
  clear();
  auto is_prefix = [](const std::string &ln, const char *pfx, size_t plen) {
    return ln.compare(0, plen, pfx) == 0 && (ln.size() == plen || std::isspace((unsigned char) ln[plen]));
  };
  bool has_qxor = false;
  for (const std::string &ln : cnf.q_lines) {
    if (is_prefix(ln, "c q_xor", 7)) { has_qxor = true; break; }
  }
  bool any = false;
  for (const std::string &ln : cnf.q_lines) {
    // Prefer Tseitin-eliminated `c q_xor` rows; fall back to `c q_xor_atom` only if no `c q_xor` exists.
    const bool take = has_qxor ? is_prefix(ln, "c q_xor", 7) : is_prefix(ln, "c q_xor_atom", 12);
    if (take) {
      any = true;
      if (!parse_q_xor_line(ln, cnf.nvars, err)) return false;
    }
  }
  if (!any) return true;
  finalize(cnf.nvars);
  return true;
}

namespace {

struct XorCanon {
  int n = 0;
  bool unsat = false;
  std::vector<int> rep;
  std::vector<uint8_t> flip;
  std::vector<int> lits;
  std::vector<uint32_t> begin;

  static uint32_t enc_lit(int l) {
    return (uint32_t) ((std::abs(l) << 1) | (l < 0 ? 1 : 0));
  }
  static uint64_t enc_bin(int a, int b) {
    uint32_t ea = enc_lit(a), eb = enc_lit(b);
    if (ea > eb) std::swap(ea, eb);
    return ((uint64_t) ea << 32) | (uint64_t) eb;
  }
  static int find_rep(std::vector<int> &par, std::vector<uint8_t> &fl, int v) {
    if (par[(size_t) v] == v) return v << 1;
    const int rp = find_rep(par, fl, par[(size_t) v]);
    const int r = rp >> 1;
    const uint8_t p = (uint8_t) (fl[(size_t) v] ^ (rp & 1));
    par[(size_t) v] = r;
    fl[(size_t) v] = p;
    return (r << 1) | p;
  }

  explicit XorCanon(const Cnf &cnf) : n(cnf.nvars) {
    if (n < 0) n = 0;
    std::vector<int> par((size_t) n + 1u);
    std::iota(par.begin(), par.end(), 0);
    std::vector<uint8_t> fl((size_t) n + 1u, 0);
    std::vector<int8_t> fix((size_t) n + 1u, -1);
    std::vector<int> q;
    auto assign_lit = [&](int l) {
      const int v = std::abs(l);
      if (v <= 0 || v > n) return;
      const int8_t val = (l > 0) ? 1 : 0;
      if (fix[(size_t) v] != -1) {
        if (fix[(size_t) v] != val) unsat = true;
        return;
      }
      fix[(size_t) v] = val;
      q.push_back(v);
    };

    std::vector<uint64_t> bins;
    std::vector<std::vector<std::pair<int, int>>> badj((size_t) n + 1u);
    for (size_t i = 0; i < cnf.nclauses(); ++i) {
      const int *lp = &cnf.lits[cnf.begin[i]];
      const int a = lp[0];
      if (!a) { unsat = true; return; }
      const int b = lp[1];
      if (!b) { assign_lit(a); continue; }
      if (!lp[2]) {
        bins.push_back(enc_bin(a, b));
        const int va = std::abs(a), vb = std::abs(b);
        if (va <= n && vb <= n) {
          badj[(size_t) va].push_back({a, b});
          if (va != vb) badj[(size_t) vb].push_back({b, a});
        }
      }
    }
    std::sort(bins.begin(), bins.end());
    bins.erase(std::unique(bins.begin(), bins.end()), bins.end());

    auto has_bin = [&](int a, int b) {
      return std::binary_search(bins.begin(), bins.end(), enc_bin(a, b));
    };
    auto merge_eq = [&](int va, int vb, uint8_t dflip) {
      const int rap = find_rep(par, fl, va), rbp = find_rep(par, fl, vb);
      int ra = rap >> 1, rb = rbp >> 1;
      uint8_t pa = (uint8_t) (rap & 1), pb = (uint8_t) (rbp & 1);
      if (ra == rb) {
        if ((pa ^ pb) != dflip) unsat = true;
        return;
      }
      if (ra > rb) { std::swap(ra, rb); std::swap(pa, pb); }
      par[(size_t) rb] = ra;
      fl[(size_t) rb] = (uint8_t) (pa ^ pb ^ dflip);
    };

    for (uint64_t k : bins) {
      const uint32_t ea = (uint32_t) (k >> 32), eb = (uint32_t) k;
      const int a = (ea & 1u) ? -(int) (ea >> 1) : (int) (ea >> 1);
      const int b = (eb & 1u) ? -(int) (eb >> 1) : (int) (eb >> 1);
      const int va = std::abs(a), vb = std::abs(b);
      if (va == vb) {
        if (a == b) assign_lit(a);
        continue;
      }
      if (has_bin(-a, -b)) {
        const uint8_t diff = (uint8_t) (((a < 0) == (b < 0)) ? 1 : 0);
        merge_eq(va, vb, diff);
        if (unsat) return;
      }
    }

    // Fixed-point unit propagation across binary clauses and equivalence classes.
    size_t qi = 0;
    bool changed = true;
    while (changed && !unsat) {
      changed = false;
      for (; qi < q.size() && !unsat; ++qi) {
        const int v = q[qi];
        const int8_t fv = fix[(size_t) v];
        for (const auto &e : badj[(size_t) v]) {
          const bool self_true = (e.first > 0) ? (fv == 1) : (fv == 0);
          if (!self_true) assign_lit(e.second);
          if (unsat) return;
        }
      }
      std::vector<int8_t> rfix((size_t) n + 1u, -1);
      for (int v = 1; v <= n; ++v) {
        if (fix[(size_t) v] == -1) continue;
        const int rp = find_rep(par, fl, v);
        const int r = rp >> 1;
        const int8_t rv = (int8_t) (fix[(size_t) v] ^ (rp & 1));
        if (rfix[(size_t) r] != -1 && rfix[(size_t) r] != rv) { unsat = true; return; }
        rfix[(size_t) r] = rv;
      }
      for (int v = 1; v <= n; ++v) {
        const int rp = find_rep(par, fl, v);
        const int r = rp >> 1;
        if (rfix[(size_t) r] != -1 && fix[(size_t) v] == -1) {
          assign_lit((rfix[(size_t) r] ^ (rp & 1)) ? v : -v);
          changed = true;
          if (unsat) return;
        }
      }
    }

    rep.assign((size_t) n + 1u, 0);
    flip.assign((size_t) n + 1u, 0);
    for (int v = 1; v <= n; ++v) {
      const int rp = find_rep(par, fl, v);
      const int r = rp >> 1;
      const uint8_t p = (uint8_t) (rp & 1);
      if (fix[(size_t) v] != -1) {
        rep[(size_t) v] = 0;
        flip[(size_t) v] = (uint8_t) fix[(size_t) v];
      } else {
        rep[(size_t) v] = r;
        flip[(size_t) v] = p;
      }
    }

    lits.reserve(cnf.lits.size());
    begin.reserve(cnf.begin.size());
    std::vector<int> cl;
    for (size_t i = 0; i < cnf.nclauses(); ++i) {
      cl.clear();
      bool taut = false;
      for (const int *lp = &cnf.lits[cnf.begin[i]]; *lp; ++lp) {
        const int v = std::abs(*lp);
        const uint8_t neg = (*lp < 0) ? 1u : 0u;
        const int r = (v <= n) ? rep[(size_t) v] : v;
        const uint8_t p = (v <= n) ? flip[(size_t) v] : 0u;
        if (r == 0) {
          if ((p ^ neg) == 1u) { taut = true; break; }
          continue;
        }
        const int nl = (p ^ neg) ? -r : r;
        bool dup = false;
        for (int e : cl) {
          if (e == nl) { dup = true; break; }
          if (e == -nl) { taut = true; break; }
        }
        if (taut) break;
        if (!dup) cl.push_back(nl);
      }
      if (taut) continue;
      if (cl.empty()) { unsat = true; return; }
      begin.push_back((uint32_t) lits.size());
      for (int e : cl) lits.push_back(e);
      lits.push_back(0);
    }
  }
};

struct SmallClauseKey {
  uint8_t k = 0;
  int vars[5] = {0, 0, 0, 0, 0};
  uint32_t forbid = 0; // assignment mask falsifying this clause
  bool same_vars(const SmallClauseKey &o) const {
    if (k != o.k) return false;
    for (uint8_t i = 0; i < k; ++i)
      if (vars[i] != o.vars[i]) return false;
    return true;
  }
  bool operator<(const SmallClauseKey &o) const {
    if (k != o.k) return k < o.k;
    for (uint8_t i = 0; i < k; ++i)
      if (vars[i] != o.vars[i]) return vars[i] < o.vars[i];
    return false;
  }
};

static void symdiff_sorted(const std::vector<int> &a, const std::vector<int> &b,
                           std::vector<int> &out) {
  out.clear();
  out.reserve(a.size() + b.size());
  size_t i = 0, j = 0;
  while (i < a.size() && j < b.size()) {
    if (a[i] < b[j]) out.push_back(a[i++]);
    else if (b[j] < a[i]) out.push_back(b[j++]);
    else { ++i; ++j; }
  }
  while (i < a.size()) out.push_back(a[i++]);
  while (j < b.size()) out.push_back(b[j++]);
}

} // namespace

bool R3MaxXorProp::verify_against_cnf(const Cnf &cnf, std::string &err) const {
  if (rows_.empty()) return true;
  XorCanon canon(cnf);
  if (canon.unsat) return true;

  const int n = std::max(canon.n, nvars_);
  std::vector<uint32_t> occ_cnt((size_t) n + 2u, 0);
  for (size_t i = 0; i < canon.begin.size(); ++i) {
    for (const int *lp = &canon.lits[canon.begin[i]]; *lp; ++lp) {
      const int v = std::abs(*lp);
      if (v <= n) occ_cnt[(size_t) v + 1u]++;
    }
  }
  std::vector<uint32_t> occ_begin((size_t) n + 2u, 0);
  for (int v = 1; v <= n + 1; ++v) occ_begin[(size_t) v] = occ_begin[(size_t) v - 1] + occ_cnt[(size_t) v];
  std::vector<uint32_t> occ(occ_begin[(size_t) n + 1u]);
  std::vector<uint32_t> fill(occ_begin.begin(), occ_begin.end());
  for (size_t i = 0; i < canon.begin.size(); ++i) {
    for (const int *lp = &canon.lits[canon.begin[i]]; *lp; ++lp) {
      const int v = std::abs(*lp);
      if (v <= n) occ[fill[(size_t) v]++] = (uint32_t) i;
    }
  }
  std::vector<int> loc((size_t) n + 1u, 0);

  // Precomputed 64-bit assignment masks for up to 6 variables.
  uint64_t col_mask[6];
  for (int b = 0; b < 6; ++b) {
    uint64_t m = 0;
    for (int a = 0; a < 64; ++a)
      if ((a >> b) & 1) m |= 1ULL << a;
    col_mask[b] = m;
  }

  // Lazy sparse GF(2) basis over all 2..5-var XOR constraints implied by canonicalized CNF clauses.
  bool basis_built = false;
  bool basis_unsat = false;
  struct BasisRow { std::vector<int> vars; uint8_t rhs = 0; };
  std::vector<BasisRow> basis((size_t) n + 1u);
  std::vector<uint8_t> has_basis((size_t) n + 1u, 0);
  std::vector<int> tmp_sd;

  auto reduce_vec = [&](std::vector<int> &vs, uint8_t &rhs) {
    while (!vs.empty()) {
      const int piv = vs[0];
      if (piv < 0 || piv > n || !has_basis[(size_t) piv]) break;
      symdiff_sorted(vs, basis[(size_t) piv].vars, tmp_sd);
      vs.swap(tmp_sd);
      rhs ^= basis[(size_t) piv].rhs;
    }
  };
  auto insert_basis = [&](std::vector<int> vs, uint8_t rhs) {
    reduce_vec(vs, rhs);
    if (vs.empty()) {
      if (rhs) basis_unsat = true;
      return;
    }
    const int piv = vs[0];
    has_basis[(size_t) piv] = 1;
    basis[(size_t) piv].vars = std::move(vs);
    basis[(size_t) piv].rhs = rhs;
  };
  auto build_basis = [&]() {
    if (basis_built) return;
    basis_built = true;
    static const uint32_t EVEN_MASK[6] = {
        0u, 0x1u, 0x9u, 0x69u, 0x9669u, 0x69969669u
    };
    std::vector<SmallClauseKey> sks;
    sks.reserve(canon.begin.size());
    for (size_t i = 0; i < canon.begin.size(); ++i) {
      int ls[6];
      uint8_t k = 0;
      for (const int *lp = &canon.lits[canon.begin[i]]; *lp; ++lp) {
        if (k >= 5) { k = 6; break; }
        ls[k++] = *lp;
      }
      if (k < 2 || k > 5) continue;
      SmallClauseKey sk;
      sk.k = k;
      std::sort(ls, ls + k, [](int a, int b) { return std::abs(a) < std::abs(b); });
      uint32_t idx = 0;
      for (uint8_t j = 0; j < k; ++j) {
        sk.vars[j] = std::abs(ls[j]);
        if (ls[j] < 0) idx |= 1u << j; // falsified when var == 1
      }
      sk.forbid = 1u << idx;
      sks.push_back(sk);
    }
    std::sort(sks.begin(), sks.end());
    for (size_t i = 0; i < sks.size() && !basis_unsat;) {
      const uint8_t k = sks[i].k;
      const uint32_t full = (k == 5) ? 0xFFFFFFFFu : ((1u << (1u << k)) - 1u);
      uint32_t ok = full;
      size_t j = i;
      while (j < sks.size() && sks[i].same_vars(sks[j])) {
        ok &= ~sks[j].forbid;
        ++j;
      }
      if (ok == 0u) {
        basis_unsat = true;
        return;
      }
      const uint32_t em = EVEN_MASK[k];
      if ((ok & ~em) == 0u || (ok & em) == 0u) {
        const uint8_t rhs = ((ok & ~em) == 0u) ? 0u : 1u;
        std::vector<int> vs;
        vs.reserve(k);
        for (uint8_t u = 0; u < k; ++u) vs.push_back(sks[i].vars[u]);
        insert_basis(std::move(vs), rhs);
      }
      i = j;
    }
  };

  // Verify every normalized q_xor row against the canonicalized CNF.
  std::vector<int> cvars;
  std::vector<int> uniq;
  for (size_t ri = 0; ri < rows_.size(); ++ri) {
    const OrigRow &row = rows_[ri];
    uint8_t crhs = row.rhs;
    cvars.clear();
    cvars.reserve(row.vars.size());
    for (int v : row.vars) {
      const int r = (v <= canon.n) ? canon.rep[(size_t) v] : v;
      const uint8_t p = (v <= canon.n) ? canon.flip[(size_t) v] : 0u;
      crhs ^= p;
      if (r != 0) cvars.push_back(r);
    }
    std::sort(cvars.begin(), cvars.end());
    uniq.clear();
    for (size_t i = 0; i < cvars.size();) {
      size_t j = i + 1;
      while (j < cvars.size() && cvars[j] == cvars[i]) ++j;
      if ((j - i) & 1u) uniq.push_back(cvars[i]);
      i = j;
    }
    if (uniq.empty()) {
      if (crhs) {
        err = "q_xor row " + std::to_string(ri) + " canonicalizes to 0 == 1 against CNF";
        return false;
      }
      continue;
    }
    if (uniq.size() <= 6u) {
      const int rk = (int) uniq.size();
      const uint64_t full = (rk == 6) ? ~0ULL : ((1ULL << (1u << rk)) - 1ULL);
      uint64_t ok = full;
      for (int i = 0; i < rk; ++i) loc[(size_t) uniq[(size_t) i]] = i + 1;
      // Pick variable with fewest occurrences (clauses supported strictly inside `uniq` must contain all its vars).
      int min_v = uniq[0];
      uint32_t min_deg = occ_begin[(size_t) min_v + 1u] - occ_begin[(size_t) min_v];
      for (int i = 1; i < rk; ++i) {
        const int v = uniq[(size_t) i];
        const uint32_t deg = occ_begin[(size_t) v + 1u] - occ_begin[(size_t) v];
        if (deg < min_deg) { min_deg = deg; min_v = v; }
      }
      for (uint32_t oi = occ_begin[(size_t) min_v]; oi < occ_begin[(size_t) min_v + 1u]; ++oi) {
        const uint32_t ci = occ[oi];
        bool all_in = true;
        uint64_t sat_m = 0;
        for (const int *lp = &canon.lits[canon.begin[ci]]; *lp; ++lp) {
          const int v = std::abs(*lp);
          const int pos = (v <= n) ? loc[(size_t) v] : 0;
          if (!pos) { all_in = false; break; }
          const uint64_t cm = col_mask[pos - 1];
          sat_m |= (*lp > 0) ? cm : (full & ~cm);
        }
        if (all_in) ok &= sat_m;
      }
      for (int i = 0; i < rk; ++i) loc[(size_t) uniq[(size_t) i]] = 0;
      if (ok == 0ULL) return true; // CNF itself is UNSAT on these variables
      bool implied_ok = true;
      uint64_t rem = ok;
      while (rem) {
        const int a = __builtin_ctzll(rem);
        rem &= rem - 1ULL;
        if ((__builtin_popcount((unsigned) a) & 1) != (int) crhs) {
          implied_ok = false;
          break;
        }
      }
      if (implied_ok) continue;
    }

    // Fallback (and primary path for len > 6): GF(2) span over CNF-extracted 2..5-var XOR gates.
    build_basis();
    if (basis_unsat) return true;
    std::vector<int> rv = uniq;
    uint8_t rr = crhs;
    reduce_vec(rv, rr);
    if (!rv.empty() || rr != 0u) {
      err = "q_xor row " + std::to_string(ri) +
            " (len=" + std::to_string(row.vars.size()) +
            ", canon_len=" + std::to_string(uniq.size()) +
            ") NOT certified by CNF clauses or extracted 2..5-var XOR basis";
      return false;
    }
  }
  return true;
}

void R3MaxXorProp::finalize(int nvars) {
  if (nvars < 0) nvars = 0;
  // Deduplicate identical normalized variable sets (opposite rhs => root UNSAT).
  if (rows_.size() > 1u) {
    std::vector<size_t> order(rows_.size());
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      if (rows_[a].vars != rows_[b].vars) return rows_[a].vars < rows_[b].vars;
      return a < b;
    });
    std::vector<OrigRow> uniq;
    uniq.reserve(rows_.size());
    for (size_t i = 0; i < order.size();) {
      const size_t first = order[i];
      size_t j = i + 1u;
      while (j < order.size() && rows_[order[j]].vars == rows_[first].vars) {
        if (rows_[order[j]].rhs != rows_[first].rhs) root_unsat_ = true;
        ++j;
      }
      uniq.push_back(std::move(rows_[first]));
      i = j;
    }
    rows_.swap(uniq);
  }
  for (const OrigRow &r : rows_) {
    for (int v : r.vars) {
      if (v > nvars) nvars = v;
    }
  }
  nvars_ = nvars;
  stats_.rows_active = rows_.size();
  comb_words_ = (rows_.size() + 63u) / 64u;
  if (comb_words_ == 0 && root_unsat_) comb_words_ = 1u;

  obs_vars_.clear();
  for (const OrigRow &r : rows_) {
    for (int v : r.vars) obs_vars_.push_back(v);
  }
  sort_dedup_ints(obs_vars_);
  const size_t nxv = obs_vars_.size();

  var_to_xv_.assign((size_t) nvars_ + 1u, -1);
  for (size_t i = 0; i < nxv; ++i) var_to_xv_[(size_t) obs_vars_[i]] = (int) i;

  watches_.assign(nxv, {});
  unit_rows_.clear();
  for (size_t ri = 0; ri < rows_.size(); ++ri) {
    OrigRow &r = rows_[ri];
    r.xvars.clear();
    r.xvars.reserve(r.vars.size());
    for (int v : r.vars) r.xvars.push_back(var_to_xv_[(size_t) v]);
    if (r.xvars.size() == 1u) {
      unit_rows_.push_back((uint32_t) ri);
    } else if (r.xvars.size() >= 2u) {
      r.w[0] = 0;
      r.w[1] = 1;
      watches_[(size_t) r.xvars[0]].push_back(WatchEntry{(uint32_t) ri, 0u});
      watches_[(size_t) r.xvars[1]].push_back(WatchEntry{(uint32_t) ri, 1u});
    }
  }

  // Connected-component decomposition into small independent GF(2) blocks via Union-Find.
  blocks_.clear();
  xv_blocks_.assign(nxv, {});
  if (!rows_.empty() && nxv > 0) {
    std::vector<int> par(nxv);
    std::iota(par.begin(), par.end(), 0);
    auto uf_find = [&](int x) {
      while (par[(size_t) x] != x) {
        par[(size_t) x] = par[(size_t) par[(size_t) x]];
        x = par[(size_t) x];
      }
      return x;
    };
    auto uf_union = [&](int a, int b) {
      a = uf_find(a);
      b = uf_find(b);
      if (a != b) par[(size_t) b] = a;
    };
    for (const OrigRow &r : rows_) {
      for (size_t k = 1; k < r.xvars.size(); ++k) uf_union(r.xvars[0], r.xvars[k]);
    }
    std::vector<int> comp_to_bid(nxv, -1);
    for (size_t ri = 0; ri < rows_.size(); ++ri) {
      const int root = uf_find(rows_[ri].xvars[0]);
      if (comp_to_bid[(size_t) root] < 0) {
        comp_to_bid[(size_t) root] = (int) blocks_.size();
        blocks_.emplace_back();
      }
      blocks_[(size_t) comp_to_bid[(size_t) root]].row_ids.push_back((uint32_t) ri);
    }
    // Keep only components with >= 2 rows for GE (1-row components are already exact under 2WL).
    std::vector<Block> kept;
    for (Block &b : blocks_) {
      if (b.row_ids.size() < 2u) continue;
      for (uint32_t ri : b.row_ids) {
        for (int xv : rows_[ri].xvars) b.xvars.push_back(xv);
      }
      sort_dedup_ints(b.xvars);
      b.n_words = (b.xvars.size() + 63u) / 64u;
      b.ge_eligible = (b.row_ids.size() <= opt_.max_ge_rows && b.xvars.size() <= opt_.max_ge_vars);
      b.dirty = b.ge_eligible;
      if (b.ge_eligible) {
        b.row_local_cols.resize(b.row_ids.size());
        for (size_t li = 0; li < b.row_ids.size(); ++li) {
          const OrigRow &r = rows_[b.row_ids[li]];
          auto &cols = b.row_local_cols[li];
          cols.reserve(r.xvars.size());
          for (int xv : r.xvars) {
            const auto it = std::lower_bound(b.xvars.begin(), b.xvars.end(), xv);
            cols.push_back((uint16_t) (it - b.xvars.begin()));
          }
        }
        const uint32_t bid = (uint32_t) kept.size();
        for (int xv : b.xvars) xv_blocks_[(size_t) xv].push_back(bid);
        kept.push_back(std::move(b));
      }
    }
    blocks_.swap(kept);
  }
  stats_.blocks = blocks_.size();
  dirty_blocks_cnt_ = 0;
  size_t max_m = 0, max_cols = 0, max_nw = 0, max_nnz = 0;
  for (const Block &b : blocks_) {
    if (!b.ge_eligible) continue;
    if (b.dirty) ++dirty_blocks_cnt_;
    if (b.row_ids.size() > max_m) max_m = b.row_ids.size();
    if (b.xvars.size() > max_cols) max_cols = b.xvars.size();
    if (b.n_words > max_nw) max_nw = b.n_words;
    size_t b_nnz = 0;
    for (const auto &cs : b.row_local_cols) b_nnz += cs.size();
    if (b_nnz > max_nnz) max_nnz = b_nnz;
  }

  val_.assign((size_t) nvars_ + 1u, 0);
  stamp_.assign((size_t) nvars_ + 1u, 0);
  trail_.clear();
  trail_.reserve((size_t) nvars_);
  lim_.clear();
  watch_q_.clear();
  in_watch_q_.assign(nxv, 0);
  var_comb_.assign(nxv * comb_words_, 0ULL);
  has_var_comb_.assign(nxv, 0);
  clash_lit_ = 0;
  clash_comb_.assign(comb_words_, 0ULL);
  tmp_comb_.assign(comb_words_, 0ULL);
  pending_combs_.clear();
  pending_xv_mark_.assign(nxv, 0);
  if (max_m >= 2u && max_nw > 0u && comb_words_ > 0u) {
    ge_row_off_.resize(max_m + 1u);
    ge_open_cols_.resize(max_nnz);
    ge_src_row_.resize(max_m);
    ge_src_rhs_.resize(max_m);
    ge_col_deg_.assign(max_cols, 0u);
    ge_col_rxor_.assign(max_cols, 0u);
    ge_touched_cols_.clear();
    ge_touched_cols_.reserve(max_cols);
    ge_deg1_cnt_.resize(max_m);
    ge_peeled_.resize(max_m);
    ge_peel_q_.clear();
    ge_peel_q_.reserve(max_m);
    ge_mat_.resize(max_m * max_nw);
    ge_comb_.resize(max_m * comb_words_);
    ge_rhs_.resize(max_m);
    ge_row_wt_.resize(max_m);
  }
  rec_parity_.assign(nxv, 0);
  rec_touched_.clear();
  rec_xvars_.clear();
  root_units_emitted_ = false;
  finalized_ = true;
}

void R3MaxXorProp::mark_block_dirty(uint32_t bid, bool force) {
  Block &b = blocks_[bid];
  if (!b.ge_eligible) return;
  if (force) {
    b.dirty_assigns = opt_.ge_min_assigns;
    if (!b.dirty) {
      b.dirty = true;
      ++dirty_blocks_cnt_;
    }
    return;
  }
  if (opt_.ge_min_assigns <= 1u || ++b.dirty_assigns >= opt_.ge_min_assigns) {
    if (!b.dirty) {
      b.dirty = true;
      ++dirty_blocks_cnt_;
    }
  }
}

void R3MaxXorProp::clear_block_dirty(uint32_t bid) {
  Block &b = blocks_[bid];
  b.dirty_assigns = 0u;
  if (b.dirty) {
    b.dirty = false;
    --dirty_blocks_cnt_;
  }
}

void R3MaxXorProp::reset_assignments() {
  if (!finalized_) return;
  for (int v : trail_) {
    val_[(size_t) v] = 0;
    stamp_[(size_t) v] = 0;
  }
  trail_.clear();
  lim_.clear();
  for (uint32_t xv : watch_q_) in_watch_q_[xv] = 0;
  watch_q_.clear();
  clear_pending_marks();
  pending_combs_.clear();
  std::fill(has_var_comb_.begin(), has_var_comb_.end(), 0);
  clash_lit_ = 0;
  root_units_emitted_ = false;
  dirty_blocks_cnt_ = 0;
  for (Block &b : blocks_) {
    b.dirty_assigns = 0u;
    b.dirty = b.ge_eligible;
    if (b.dirty) ++dirty_blocks_cnt_;
  }
}

void R3MaxXorProp::notify_new_decision_level() {
  if (!finalized_) return;
  lim_.push_back(trail_.size());
}

void R3MaxXorProp::notify_assignment(int lit) {
  if (!finalized_ || lit == 0 || lit == INT_MIN) return;
  const int v = lit_var(lit);
  if (v <= 0 || v > nvars_) return;
  const int xv = var_to_xv_[(size_t) v];
  if (xv < 0) return;
  const int8_t s = lit_sign(lit);
  if (val_[(size_t) v] == s) return;
  if (val_[(size_t) v] != 0) r3_die("R3MaxXorProp: variable notified with both values");
  val_[(size_t) v] = s;
  trail_.push_back(v);
  stamp_[(size_t) v] = (uint32_t) trail_.size();
  if (!in_watch_q_[(size_t) xv]) {
    in_watch_q_[(size_t) xv] = 1;
    watch_q_.push_back((uint32_t) xv);
  }
  for (uint32_t bid : xv_blocks_[(size_t) xv]) mark_block_dirty(bid, /*force=*/false);
}

void R3MaxXorProp::notify_assignments(const std::vector<int> &lits) {
  if (!finalized_) return;
  for (int l : lits) notify_assignment(l);
}

void R3MaxXorProp::notify_backtrack(size_t new_level) {
  if (!finalized_) return;
  clash_lit_ = 0;
  if (new_level >= lim_.size()) return;
  const size_t target = lim_[new_level];
  while (trail_.size() > target) {
    const int v = trail_.back();
    trail_.pop_back();
    val_[(size_t) v] = 0;
    stamp_[(size_t) v] = 0;
    const int xv = var_to_xv_[(size_t) v];
    if (xv >= 0) has_var_comb_[(size_t) xv] = 0;
  }
  lim_.resize(new_level);
  for (uint32_t xv : watch_q_) in_watch_q_[xv] = 0;
  watch_q_.clear();
  // Note: 2WL watch moves do NOT need to be undone on backtrack.
  // Any pending emitted items that were never returned to the solver are dropped;
  // re-queue their source 2WL row watch endpoint or dirty GE blocks so nothing is lost.
  for (const PendingComb &pc : pending_combs_) {
    const int v = lit_var(pc.lit);
    const int xv = (v > 0 && v <= nvars_) ? var_to_xv_[(size_t) v] : -1;
    if (pc.src_row != UINT32_MAX && pc.src_row < rows_.size()) {
      const OrigRow &row = rows_[pc.src_row];
      if (row.xvars.size() >= 2u) {
        for (int s = 0; s < 2; ++s) {
          const int wxv = row.xvars[(size_t) row.w[s]];
          if (wxv >= 0 && val_[(size_t) obs_vars_[(size_t) wxv]] != 0 && !in_watch_q_[(size_t) wxv]) {
            in_watch_q_[(size_t) wxv] = 1;
            watch_q_.push_back((uint32_t) wxv);
          }
        }
      }
    } else if (xv >= 0) {
      for (uint32_t bid : xv_blocks_[(size_t) xv]) mark_block_dirty(bid, /*force=*/true);
    }
  }
  clear_pending_marks();
  pending_combs_.clear();
  if (new_level == 0 && !unit_rows_.empty()) root_units_emitted_ = false;
  // Any unit row whose variable got unassigned must be re-checked; any block that
  // became dirty stays dirty (or gets re-dirtied on the next assignment / dropped pending).
}

void R3MaxXorProp::clear_pending_marks() {
  for (const PendingComb &pc : pending_combs_) {
    const int v = lit_var(pc.lit);
    if (v > 0 && v <= nvars_) {
      const int xv = var_to_xv_[(size_t) v];
      if (xv >= 0) pending_xv_mark_[(size_t) xv] = 0;
    }
  }
}

uint32_t R3MaxXorProp::push_pending_comb(int lit, const uint64_t *comb, uint32_t src_row) {
  const uint32_t tag = (uint32_t) pending_combs_.size();
  PendingComb pc;
  pc.lit = lit;
  pc.src_row = src_row;
  pc.comb.assign(comb, comb + comb_words_);
  pending_combs_.push_back(std::move(pc));
  const int v = lit_var(lit);
  if (v > 0 && v <= nvars_) {
    const int xv = var_to_xv_[(size_t) v];
    if (xv >= 0) pending_xv_mark_[(size_t) xv] = 1;
  }
  return tag;
}

void R3MaxXorProp::reconstruct_comb(const uint64_t *comb, uint8_t &out_rhs,
                                    std::vector<int> &out_xvars) const {
  uint8_t r = 0;
  rec_touched_.clear();
  for (size_t wi = 0; wi < comb_words_; ++wi) {
    uint64_t m = comb[wi];
    while (m) {
      const int bit = __builtin_ctzll(m);
      m &= m - 1ULL;
      const size_t ri = wi * 64u + (size_t) bit;
      if (ri >= rows_.size()) r3_die("comb references out-of-range row");
      const OrigRow &row = rows_[ri];
      r ^= row.rhs;
      for (int xv : row.xvars) {
        if (!rec_parity_[(size_t) xv]) rec_touched_.push_back(xv);
        rec_parity_[(size_t) xv] ^= 1u;
      }
    }
  }
  out_xvars.clear();
  for (int xv : rec_touched_) {
    if (rec_parity_[(size_t) xv]) out_xvars.push_back(xv);
    rec_parity_[(size_t) xv] = 0;
  }
  std::sort(out_xvars.begin(), out_xvars.end());
  out_rhs = r;
}

bool R3MaxXorProp::build_reason_from_comb(const uint64_t *comb, int target_lit, uint32_t bound,
                                          bool antecedents_only, std::vector<int> &out_lits) const {
  uint8_t rhs = 0;
  reconstruct_comb(comb, rhs, rec_xvars_);
  const int tv = target_lit ? lit_var(target_lit) : 0;
  const int txv = (tv > 0 && tv <= nvars_) ? var_to_xv_[(size_t) tv] : -1;
  bool found_target = (target_lit == 0);
  uint8_t parity = 0;
  out_lits.clear();
  out_lits.reserve(rec_xvars_.size());
  for (int xv : rec_xvars_) {
    if (target_lit && xv == txv) {
      found_target = true;
      continue;
    }
    const int v = obs_vars_[(size_t) xv];
    const int8_t s = val_[(size_t) v];
    if (s == 0 || stamp_[(size_t) v] >= bound) {
      if (opt_.selfcheck) r3_die("build_reason_from_comb: missing/late antecedent literal");
      return false;
    }
    if (s > 0) parity ^= 1u;
    out_lits.push_back(antecedents_only ? (s > 0 ? v : -v) : (s > 0 ? -v : v));
  }
  if (!found_target) {
    if (opt_.selfcheck) r3_die("build_reason_from_comb: target not present in XOR combination");
    return false;
  }
  if (target_lit) {
    const uint8_t want_t = (uint8_t) (parity ^ rhs);
    const int8_t got_t = (target_lit > 0) ? 1 : 0;
    if (want_t != got_t) {
      if (opt_.selfcheck) r3_die("build_reason_from_comb: parity mismatch on unit reason");
      return false;
    }
    if (!antecedents_only) out_lits.push_back(target_lit);
  } else {
    if (parity == rhs) {
      if (opt_.selfcheck) r3_die("build_reason_from_comb: conflict clause is not violated");
      return false;
    }
  }
  return true;
}

void R3MaxXorProp::emit_conflict(const uint64_t *comb, std::vector<R3PropEvent> &out, bool is_ge) {
  R3PropEvent ev;
  ev.is_conflict = true;
  if (!build_reason_from_comb(comb, 0, UINT32_MAX, /*antecedents_only=*/false, ev.clause)) {
    r3_die("emit_conflict: failed to construct exact conflict clause");
  }
  if (ev.clause.empty()) {
    root_unsat_ = true;
    ev.lit = 0;
  } else {
    // Pick highest-stamp literal as CaDiCaL clash literal (same protocol as ShaProp::finish_conflict).
    size_t best = 0;
    for (size_t i = 1; i < ev.clause.size(); ++i) {
      if (stamp_[(size_t) lit_var(ev.clause[i])] > stamp_[(size_t) lit_var(ev.clause[best])])
        best = i;
    }
    ev.lit = ev.clause[best];
  }
  if (is_ge) stats_.ge_confl++;
  else stats_.w2_confl++;
  stats_.reasons_built++;
  stats_.reason_lits += ev.clause.size();
  out.push_back(std::move(ev));
}

bool R3MaxXorProp::run_root_units(std::vector<R3PropEvent> &out) {
  if (root_unsat_) {
    R3PropEvent ev;
    ev.is_conflict = true;
    ev.lit = 0;
    stats_.w2_confl++;
    out.push_back(std::move(ev));
    return true;
  }
  if (root_units_emitted_ || unit_rows_.empty()) return false;
  bool emitted = false;
  for (uint32_t ri : unit_rows_) {
    const OrigRow &row = rows_[ri];
    const int v = row.vars[0];
    const int xv = row.xvars[0];
    const int want_lit = row.rhs ? v : -v;
    const int8_t s = val_[(size_t) v];
    if (s == lit_sign(want_lit)) continue;
    tmp_comb_[ri >> 6] = 1ULL << (ri & 63u);
    if (s != 0) {
      emit_conflict(tmp_comb_.data(), out, /*is_ge=*/false);
      tmp_comb_[ri >> 6] = 0ULL;
      return true;
    }
    if (!pending_xv_mark_[(size_t) xv]) {
      R3PropEvent ev;
      ev.is_conflict = false;
      ev.lit = want_lit;
      ev.tag = push_pending_comb(want_lit, tmp_comb_.data(), ri);
      stats_.w2_props++;
      out.push_back(std::move(ev));
      emitted = true;
    }
    tmp_comb_[ri >> 6] = 0ULL;
  }
  root_units_emitted_ = true;
  return emitted;
}

bool R3MaxXorProp::run_2wl(std::vector<R3PropEvent> &out) {
  bool emitted = false;
  size_t q_pos = 0;
  while (q_pos < watch_q_.size()) {
    const uint32_t xv = watch_q_[q_pos++];
    in_watch_q_[xv] = 0;
    const int v_watched = obs_vars_[xv];
    if (val_[(size_t) v_watched] == 0) continue; // safety against stale queue entry

    auto &wl = watches_[xv];
    size_t write_pos = 0;
    bool hit_conflict = false;
    for (size_t wi = 0; wi < wl.size(); ++wi) {
      const WatchEntry we = wl[wi];
      if (hit_conflict) {
        wl[write_pos++] = we;
        continue;
      }
      OrigRow &row = rows_[we.row];
      const int k = (int) row.xvars.size();
      if (k < 2) continue;
      // Guard against stale watch if row doesn't currently watch xv at `we.slot`.
      if (row.xvars[(size_t) row.w[we.slot]] != (int) xv) continue;
      const int other_idx = row.w[we.slot ^ 1u];
      stats_.w2_visits++;

      // Search for any unassigned variable other than `other_idx`.
      int found_idx = -1;
      for (int j = 0; j < k; ++j) {
        if (j == other_idx || j == row.w[we.slot]) continue;
        if (val_[(size_t) row.vars[(size_t) j]] == 0) {
          found_idx = j;
          break;
        }
      }
      if (found_idx >= 0) {
        row.w[we.slot] = found_idx;
        watches_[(size_t) row.xvars[(size_t) found_idx]].push_back(we);
        // Do NOT keep in current wl[xv].
        continue;
      }
      // Keep watching xv on this row.
      wl[write_pos++] = we;

      // No third unassigned variable exists: check `other_idx` and total parity.
      const int other_v = row.vars[(size_t) other_idx];
      const int other_xv = row.xvars[(size_t) other_idx];
      uint8_t parity = 0;
      for (int j = 0; j < k; ++j) {
        if (j == other_idx) continue;
        const int8_t s = val_[(size_t) row.vars[(size_t) j]];
        if (s == 0) r3_die("2WL invariant violated: unassigned non-watched var");
        if (s > 0) parity ^= 1u;
      }
      const uint8_t want_other = (uint8_t) (parity ^ row.rhs);
      const int8_t s_other = val_[(size_t) other_v];
      if (s_other == 0) {
        const int want_lit = want_other ? other_v : -other_v;
        if (!pending_xv_mark_[(size_t) other_xv]) {
          tmp_comb_[we.row >> 6] = 1ULL << (we.row & 63u);
          R3PropEvent ev;
          ev.is_conflict = false;
          ev.lit = want_lit;
          ev.tag = push_pending_comb(want_lit, tmp_comb_.data(), we.row);
          tmp_comb_[we.row >> 6] = 0ULL;
          stats_.w2_props++;
          out.push_back(std::move(ev));
          emitted = true;
        }
      } else {
        const uint8_t got_other = (s_other > 0) ? 1u : 0u;
        if (got_other != want_other) {
          tmp_comb_[we.row >> 6] = 1ULL << (we.row & 63u);
          emit_conflict(tmp_comb_.data(), out, /*is_ge=*/false);
          tmp_comb_[we.row >> 6] = 0ULL;
          hit_conflict = true;
        }
      }
    }
    wl.resize(write_pos);
    if (hit_conflict) {
      // Leave remaining watch_q entries cleared on backtrack (or keep them if caller inspects).
      for (size_t i = q_pos; i < watch_q_.size(); ++i) in_watch_q_[watch_q_[i]] = 0;
      watch_q_.clear();
      return true;
    }
  }
  watch_q_.clear();
  return emitted;
}

bool R3MaxXorProp::run_block_ge(uint32_t bid, std::vector<R3PropEvent> &out) {
  Block &B = blocks_[bid];
  if (!B.ge_eligible) return false;
  const size_t m_all = B.row_ids.size();
  const size_t nw = B.n_words;
  const size_t cw = comb_words_;
  if (m_all < 2u || nw == 0u || cw == 0u) return false;

  stats_.ge_runs++;
  const bool do_peel = opt_.enable_ge_peeling;
  ge_touched_cols_.clear();
  auto cleanup_cols = [&]() {
    for (uint32_t c : ge_touched_cols_) {
      ge_col_deg_[c] = 0u;
      ge_col_rxor_[c] = 0u;
    }
    ge_touched_cols_.clear();
  };

  // Zero-alloc load of active rows into flat CSR + O(1) col_row_xor stats.
  uint32_t m = 0u;
  uint32_t open_pos = 0u;
  for (size_t li = 0; li < m_all; ++li) {
    const uint32_t ri = B.row_ids[li];
    const OrigRow &row = rows_[ri];
    const auto &cols = B.row_local_cols[li];
    uint8_t r = row.rhs;
    const uint32_t row_beg = open_pos;
    for (size_t j = 0; j < cols.size(); ++j) {
      const int v = row.vars[j];
      const int8_t s = val_[(size_t) v];
      if (s == 0) {
        const uint16_t col = cols[j];
        ge_open_cols_[open_pos++] = col;
        if (do_peel) {
          if (ge_col_deg_[col]++ == 0u) ge_touched_cols_.push_back(col);
          ge_col_rxor_[col] ^= m;
        }
      } else if (s > 0) {
        r ^= 1u;
      }
    }
    if (open_pos == row_beg) {
      if (r) {
        cleanup_cols();
        tmp_comb_[ri >> 6] = 1ULL << (ri & 63u);
        emit_conflict(tmp_comb_.data(), out, /*is_ge=*/true);
        tmp_comb_[ri >> 6] = 0ULL;
        return true;
      }
      continue; // satisfied row, skip
    }
    ge_row_off_[m] = row_beg;
    ge_src_row_[m] = ri;
    ge_src_rhs_[m] = r;
    ++m;
  }
  ge_row_off_[m] = open_pos;

  if (m == 0u || (m == 1u && (ge_row_off_[1] - ge_row_off_[0]) >= 2u)) {
    cleanup_cols();
    return false;
  }

  // Exact O(nnz) >=2-degree-1 2-core peeling before Gauss-Jordan:
  // Any nonempty XOR combination using a peeled row retains >=2 unshared open columns,
  // so no combination involving any peeled row can ever yield a unit or conflict.
  if (do_peel && m >= 2u) {
    for (uint32_t i = 0; i < m; ++i) {
      ge_deg1_cnt_[i] = 0u;
      ge_peeled_[i] = 0u;
    }
    ge_peel_q_.clear();
    for (uint32_t c : ge_touched_cols_) {
      if (ge_col_deg_[c] == 1u) {
        const uint32_t r = ge_col_rxor_[c];
        if (++ge_deg1_cnt_[r] == 2u) ge_peel_q_.push_back(r);
      }
    }
    size_t pq = 0u;
    while (pq < ge_peel_q_.size()) {
      const uint32_t r = ge_peel_q_[pq++];
      if (ge_peeled_[r]) continue;
      ge_peeled_[r] = 1u;
      const uint32_t beg = ge_row_off_[r], end = ge_row_off_[r + 1u];
      for (uint32_t p = beg; p < end; ++p) {
        const uint16_t c = ge_open_cols_[p];
        ge_col_rxor_[c] ^= r;
        if (--ge_col_deg_[c] == 1u) {
          const uint32_t r2 = ge_col_rxor_[c];
          if (!ge_peeled_[r2] && ++ge_deg1_cnt_[r2] == 2u) ge_peel_q_.push_back(r2);
        }
      }
    }
    cleanup_cols();
  } else {
    for (uint32_t i = 0; i < m; ++i) ge_peeled_[i] = 0u;
  }

  // Materialize only the unpeeled 2-core rows into reusable GE bit-matrix buffers.
  size_t m_core = 0u;
  for (uint32_t i = 0; i < m; ++i) {
    if (ge_peeled_[i]) continue;
    const uint32_t beg = ge_row_off_[i], end = ge_row_off_[i + 1u];
    const uint32_t open_cnt = end - beg;
    uint64_t *mr = &ge_mat_[m_core * nw];
    std::memset(mr, 0, nw * sizeof(uint64_t));
    for (uint32_t p = beg; p < end; ++p) {
      const uint16_t col = ge_open_cols_[p];
      mr[col >> 6] |= 1ULL << (col & 63u);
    }
    uint64_t *cr = &ge_comb_[m_core * cw];
    std::memset(cr, 0, cw * sizeof(uint64_t));
    const uint32_t ri = ge_src_row_[i];
    cr[ri >> 6] |= 1ULL << (ri & 63u);
    ge_rhs_[m_core] = ge_src_rhs_[i];
    ge_row_wt_[m_core] = open_cnt;
    ++m_core;
  }
  if (m_core == 0u || (m_core == 1u && ge_row_wt_[0] >= 2u)) return false;

  // Full Gauss-Jordan elimination: sparsest row first (cached ge_row_wt_, lazy comb popcount tie-break)
  // keeps emitted reason clauses minimal!
  auto swap_rows = [&](size_t a, size_t b) {
    if (a == b) return;
    uint64_t *ma = &ge_mat_[a * nw], *mb = &ge_mat_[b * nw];
    for (size_t w = 0; w < nw; ++w) std::swap(ma[w], mb[w]);
    uint64_t *ca = &ge_comb_[a * cw], *cb = &ge_comb_[b * cw];
    for (size_t w = 0; w < cw; ++w) std::swap(ca[w], cb[w]);
    std::swap(ge_rhs_[a], ge_rhs_[b]);
    std::swap(ge_row_wt_[a], ge_row_wt_[b]);
  };

  size_t rank = 0;
  while (rank < m_core) {
    size_t best_r = m_core;
    uint32_t best_pc = UINT32_MAX;
    size_t best_cpc = SIZE_MAX;
    for (size_t i = rank; i < m_core; ++i) {
      const uint32_t pc = ge_row_wt_[i];
      if (pc == 0u) continue;
      if (pc < best_pc) {
        best_pc = pc;
        best_r = i;
        best_cpc = SIZE_MAX;
        if (pc == 1u) {
          best_cpc = word_popcount(&ge_comb_[i * cw], cw);
          if (best_cpc == 1u) break;
        }
      } else if (pc == best_pc) {
        if (best_cpc == SIZE_MAX) best_cpc = word_popcount(&ge_comb_[best_r * cw], cw);
        const size_t cpc = word_popcount(&ge_comb_[i * cw], cw);
        if (cpc < best_cpc) {
          best_cpc = cpc;
          best_r = i;
          if (pc == 1u && best_cpc == 1u) break;
        }
      }
    }
    if (best_r == m_core) break;
    swap_rows(rank, best_r);
    const uint64_t *pr = &ge_mat_[rank * nw];
    const uint64_t *pc_comb = &ge_comb_[rank * cw];
    const uint8_t prhs = ge_rhs_[rank];
    const int piv_col = word_first_bit(pr, nw);
    if (piv_col < 0) r3_die("GE pivot row unexpectedly empty");
    const size_t pword = (size_t) piv_col >> 6;
    const uint64_t pmask = 1ULL << (piv_col & 63);

    for (size_t i = 0; i < m_core; ++i) {
      if (i == rank) continue;
      uint64_t *mi = &ge_mat_[i * nw];
      if (!(mi[pword] & pmask)) continue;
      uint32_t wcnt = 0u;
      for (size_t w = 0; w < nw; ++w) {
        const uint64_t nv = mi[w] ^ pr[w];
        mi[w] = nv;
        wcnt += (uint32_t) __builtin_popcountll(nv);
      }
      ge_row_wt_[i] = wcnt;
      uint64_t *ci = &ge_comb_[i * cw];
      for (size_t w = 0; w < cw; ++w) ci[w] ^= pc_comb[w];
      ge_rhs_[i] ^= prhs;
      if (ge_rhs_[i] && wcnt == 0u) {
        emit_conflict(ci, out, /*is_ge=*/true);
        return true;
      }
    }
    ++rank;
  }

  // Secondary check for any contradictory zero row.
  for (size_t i = 0; i < m_core; ++i) {
    if (ge_rhs_[i] && ge_row_wt_[i] == 0u) {
      emit_conflict(&ge_comb_[i * cw], out, /*is_ge=*/true);
      return true;
    }
  }

  // Collect all derived unit rows (cached row weight == 1).
  bool emitted = false;
  for (size_t i = 0; i < m_core; ++i) {
    if (ge_row_wt_[i] != 1u) continue;
    const int col = word_first_bit(&ge_mat_[i * nw], nw);
    const int xv = B.xvars[(size_t) col];
    const int v = obs_vars_[(size_t) xv];
    if (val_[(size_t) v] != 0) continue;
    const int want_lit = ge_rhs_[i] ? v : -v;
    if (pending_xv_mark_[(size_t) xv]) {
      // Check if an already-pending literal for the same variable has opposite sign -> instant conflict!
      for (const PendingComb &pc : pending_combs_) {
        if (lit_var(pc.lit) == v && pc.lit != want_lit) {
          const uint64_t *ci = &ge_comb_[i * cw];
          for (size_t w = 0; w < cw; ++w) tmp_comb_[w] = pc.comb[w] ^ ci[w];
          emit_conflict(tmp_comb_.data(), out, /*is_ge=*/true);
          for (size_t w = 0; w < cw; ++w) tmp_comb_[w] = 0ULL;
          return true;
        }
      }
      continue;
    }
    R3PropEvent ev;
    ev.is_conflict = false;
    ev.lit = want_lit;
    ev.tag = push_pending_comb(want_lit, &ge_comb_[i * cw], UINT32_MAX);
    stats_.ge_props++;
    out.push_back(std::move(ev));
    emitted = true;
  }
  return emitted;
}

bool R3MaxXorProp::run_ge_blocks(std::vector<R3PropEvent> &out) {
  if (!opt_.enable_ge || dirty_blocks_cnt_ == 0u || blocks_.empty()) return false;
  bool emitted = false;
  for (size_t bid = 0; bid < blocks_.size(); ++bid) {
    if (!blocks_[bid].dirty || !blocks_[bid].ge_eligible) continue;
    clear_block_dirty((uint32_t) bid);
    const size_t before = out.size();
    if (run_block_ge((uint32_t) bid, out)) {
      emitted = true;
      if (out.back().is_conflict) return true;
      if (out.size() > before) return true; // hand units to solver promptly for BCP cascade
    }
  }
  return emitted;
}

bool R3MaxXorProp::propagate_2wl(std::vector<R3PropEvent> &out) {
  if (!has_2wl_work()) return false;
  const uint64_t t0 = r3_ticks();
  clear_pending_marks();
  pending_combs_.clear();
  clash_lit_ = 0;
  const size_t before = out.size();

  if (run_root_units(out)) {
    stats_.ticks_prop += r3_ticks() - t0;
    return true;
  }
  if (!watch_q_.empty() && run_2wl(out)) {
    stats_.ticks_prop += r3_ticks() - t0;
    return true;
  }
  stats_.ticks_prop += r3_ticks() - t0;
  return out.size() > before;
}

bool R3MaxXorProp::propagate_ge(std::vector<R3PropEvent> &out) {
  if (!has_ge_work()) return false;
  const uint64_t t0 = r3_ticks();
  clear_pending_marks();
  pending_combs_.clear();
  clash_lit_ = 0;
  const bool emitted = run_ge_blocks(out);
  stats_.ticks_prop += r3_ticks() - t0;
  return emitted;
}

bool R3MaxXorProp::propagate(std::vector<R3PropEvent> &out) {
  if (propagate_2wl(out)) return true;
  return propagate_ge(out);
}

void R3MaxXorProp::commit_unit(int lit, uint32_t tag) {
  if (!finalized_ || tag >= pending_combs_.size()) return;
  const int v = lit_var(lit);
  if (v <= 0 || v > nvars_) return;
  const int xv = var_to_xv_[(size_t) v];
  if (xv < 0) return;
  const PendingComb &pc = pending_combs_[tag];
  if (pc.lit != lit) r3_die("commit_unit: tag/literal mismatch");
  if (clash_lit_ && lit_var(clash_lit_) == v) clash_lit_ = 0;
  std::memcpy(&var_comb_[(size_t) xv * comb_words_], pc.comb.data(), comb_words_ * sizeof(uint64_t));
  has_var_comb_[(size_t) xv] = 1;
}

void R3MaxXorProp::commit_clash(int lit, uint32_t tag) {
  if (!finalized_ || tag >= pending_combs_.size()) return;
  const PendingComb &pc = pending_combs_[tag];
  if (pc.lit != lit) r3_die("commit_clash: tag/literal mismatch");
  clash_lit_ = lit;
  std::memcpy(clash_comb_.data(), pc.comb.data(), comb_words_ * sizeof(uint64_t));
}

bool R3MaxXorProp::explain(int lit, std::vector<int> &out_lits, bool antecedents_only) const {
  if (!finalized_ || lit == 0 || lit == INT_MIN) return false;
  const uint64_t t0 = r3_ticks();
  const int v = lit_var(lit);
  if (v <= 0 || v > nvars_) return false;
  const int xv = var_to_xv_[(size_t) v];
  if (xv < 0) return false;
  // A literal is only a clash while its opposite polarity is on the trail; guards against stale clash_lit_.
  const bool is_clash = (lit == clash_lit_ && val_[(size_t) v] == -lit_sign(lit));
  const uint64_t *comb = nullptr;
  uint32_t bound = UINT32_MAX;
  if (is_clash) {
    comb = clash_comb_.data();
    bound = UINT32_MAX;
  } else {
    if (!has_var_comb_[(size_t) xv]) return false;
    comb = &var_comb_[(size_t) xv * comb_words_];
    const int8_t want = lit_sign(lit);
    bound = (val_[(size_t) v] == want) ? stamp_[(size_t) v] : UINT32_MAX;
  }
  const bool ok = build_reason_from_comb(comb, lit, bound, antecedents_only, out_lits);
  stats_.reasons_built++;
  stats_.reason_lits += out_lits.size() + (antecedents_only ? 1u : 0u);
  stats_.ticks_explain += r3_ticks() - t0;
  return ok;
}

// ============================================================================
// (U3) R40ConeProp Implementation
// ============================================================================
void R40ConeProp::clear() {
  cfg_ = R40ConeConfig{};
  stats_ = R40ConeStats{};
  active_ = false;
  mod_sigma_root_unsat_ = false;
  dirty_mask_ = 0u;
  initial_dirty_mask_ = 0u;
  nvars_ = 0;
  s0_shadow_mask_ = 0;
  s1_shadow_mask_ = 0;
  sigma0_shadow_mask_ = 0;
  sigma1_shadow_mask_ = 0;
  A_ = {};
  E_ = {};
  W_ = {};
  maj14_3_ = ConeBit{};
  mod_sigmas_.clear();
  var_mod_sigmas_.clear();
  obs_vars_.clear();
  watch_var_.clear();
  val_.clear();
  stamp_.clear();
  trail_.clear();
  lim_.clear();
  var_desc_.clear();
  clash_lit_ = 0;
  clash_desc_ = ReasonDesc{};
  pending_descs_.clear();
}

namespace {

inline uint32_t rotr32(uint32_t x, int r) { return (x >> r) | (x << (32 - r)); }
inline uint32_t sha_s0(uint32_t x) { return rotr32(x, 7) ^ rotr32(x, 18) ^ (x >> 3); }
inline uint32_t sha_s1(uint32_t x) { return rotr32(x, 17) ^ rotr32(x, 19) ^ (x >> 10); }
inline uint32_t sigma_tap_mask(bool is_s1, int k) {
  if (!is_s1) {
    uint32_t m = (1u << ((k + 7) & 31)) | (1u << ((k + 18) & 31));
    if (k + 3 < 32) m |= (1u << (k + 3));
    return m;
  }
  uint32_t m = (1u << ((k + 17) & 31)) | (1u << ((k + 19) & 31));
  if (k + 10 < 32) m |= (1u << (k + 10));
  return m;
}
inline uint32_t bit_shadow_S0(int b) {
  return (1u << ((b - 2) & 31)) | (1u << ((b - 13) & 31)) | (1u << ((b - 22) & 31));
}
inline uint32_t bit_shadow_S1(int b) {
  return (1u << ((b - 6) & 31)) | (1u << ((b - 11) & 31)) | (1u << ((b - 25) & 31));
}
inline uint32_t bit_shadow_s0(int b) {
  uint32_t m = (1u << ((b - 7) & 31)) | (1u << ((b - 18) & 31));
  if (b >= 3) m |= (1u << (b - 3));
  return m;
}
inline uint32_t bit_shadow_s1(int b) {
  uint32_t m = (1u << ((b - 17) & 31)) | (1u << ((b - 19) & 31));
  if (b >= 10) m |= (1u << (b - 10));
  return m;
}
inline bool eval_gen_a13_b_feas(Mask m16, Mask m15, Mask m14, Mask m13) {
  // Exact 6-bit check: x16=0 and x13 ^ (Maj(v16,v15^x15,v14^x14)^Maj(v16,v15,v14)) == 1.
  for (int v16 = 0; v16 <= 1; ++v16) {
    if (!mask_allows_bit(m16, 0, v16)) continue;
    for (int v15 = 0; v15 <= 1; ++v15)
      for (int x15 = 0; x15 <= 1; ++x15) {
        if (!mask_allows_vx(m15, v15, x15)) continue;
        for (int v14 = 0; v14 <= 1; ++v14)
          for (int x14 = 0; x14 <= 1; ++x14) {
            if (!mask_allows_vx(m14, v14, x14)) continue;
            const int xmaj = maj_bit(v16, v15 ^ x15, v14 ^ x14) ^ maj_bit(v16, v15, v14);
            const int need_x13 = xmaj ^ 1;
            if ((m13 & (need_x13 ? 0x6u : 0x9u)) != 0) return true;
          }
      }
  }
  return false;
}
inline bool eval_ch15_parity_feas(Mask m_e11, Mask m_ve14, int s_known) {
  // xE11[j] ^ vE14[j] == (s_known ^ 1)
  for (int x11 = 0; x11 <= 1; ++x11) {
    if (!(m_e11 & (x11 ? 0x6u : 0x9u))) continue;
    const int need_v = x11 ^ s_known ^ 1;
    if (m_ve14 & ROLE_MASK[0][need_v]) return true;
  }
  return false;
}

static bool parse_q_r40_meta(const Cnf *cnf, int &meta_r, int &meta_sh, int &meta_b,
                             bool &has_dk, uint32_t &meta_dk, bool &has_ndk, uint32_t &meta_ndk,
                             bool &has_r1, int &meta_r1) {
  if (!cnf) return false;
  bool found = false;
  for (const std::string &ln : cnf->q_lines) {
    size_t skip = 0;
    if (ln.compare(0, 8, "c q_meta") == 0 && (ln.size() == 8 || std::isspace((unsigned char) ln[8])))
      skip = 8;
    else if (ln.compare(0, 12, "c q_r40_meta") == 0 &&
             (ln.size() == 12 || std::isspace((unsigned char) ln[12])))
      skip = 12;
    else
      continue;
    found = true;
    std::istringstream iss(ln.substr(skip));
    std::string tok;
    while (iss >> tok) {
      const size_t eq = tok.find('=');
      if (eq == std::string::npos) continue;
      const std::string k = tok.substr(0, eq);
      const std::string v = tok.substr(eq + 1);
      if (k == "R") meta_r = std::atoi(v.c_str());
      else if (k == "sh") meta_sh = std::atoi(v.c_str());
      else if (k == "b") meta_b = std::atoi(v.c_str());
      else if (k == "r1_s17") { has_r1 = true; meta_r1 = std::atoi(v.c_str()); }
      else if (k == "dk") {
        char *ep = nullptr;
        unsigned long x = std::strtoul(v.c_str(), &ep, 16);
        if (ep != v.c_str() && *ep == '\0') { has_dk = true; meta_dk = (uint32_t) x; }
      } else if (k == "ndk") {
        char *ep = nullptr;
        unsigned long x = std::strtoul(v.c_str(), &ep, 16);
        if (ep != v.c_str() && *ep == '\0') { has_ndk = true; meta_ndk = (uint32_t) x; }
      }
    }
  }
  return found;
}

static int single_bit_index(uint32_t x) {
  return (x != 0u && (x & (x - 1u)) == 0u) ? __builtin_ctz(x) : -1;
}

static bool certify_s17_closure(const Model &M, int sh, uint32_t &out_ndk) {
  const std::string s13 = std::to_string(13 + sh);
  const std::string s14 = std::to_string(14 + sh);
  const std::string s15 = std::to_string(15 + sh);
  const std::string s16 = std::to_string(16 + sh);
  const std::string s17 = std::to_string(17 + sh);
  auto find_w = [&](const std::string &nm) -> const WordPB * {
    auto it = M.q_words.find(nm);
    return it == M.q_words.end() ? nullptr : &it->second;
  };
  const WordPB *wA13 = find_w("A" + s13);
  const WordPB *wE13 = find_w("E" + s13);
  const WordPB *wA14 = find_w("A" + s14);
  const WordPB *wA15 = find_w("A" + s15);
  const WordPB *wA16 = find_w("A" + s16);
  const WordPB *wE14 = find_w("E" + s14);
  const WordPB *wE15 = find_w("E" + s15);
  const WordPB *wE16 = find_w("E" + s16);
  const WordPB *wMaj = find_w("Maj_" + s17);
  const WordPB *wCh  = find_w("Ch_" + s17);
  const WordPB *wNdk = find_w("C_NDK");
  if (!wA13 || !wE13 || !wA14 || !wA15 || !wA16 ||
      !wE14 || !wE15 || !wE16 || !wMaj || !wCh || !wNdk)
    return false;

  // Soundness check (P0-2): `has_s17_closure` lets DUAL_R_{17+sh} and cone rules assume
  // xA[16+sh] == 0 and xE[16+sh] == 0 without re-checking them per trail. Require every
  // bit of A[16+sh] and E[16+sh] to be statically unified ((M.base[pbi] & 0x6u) == 0u).
  auto is_static_x0 = [&](int pbi) -> bool {
    if (pbi == 0) return true;
    if (pbi < 0 || (size_t) pbi >= M.base.size()) return false;
    return (M.base[(size_t) pbi] & 0x6u) == 0u;
  };
  for (int j = 0; j < 32; ++j) {
    if (!is_static_x0((*wA16)[(size_t) j]) || !is_static_x0((*wE16)[(size_t) j]))
      return false;
  }

  // Decode constant C_NDK: Delta(C_NDK) = valL - valR = -ndk => ndk = valR - valL.
  uint32_t valL = 0, valR = 0;
  for (int j = 0; j < 32; ++j) {
    const int pbi = (*wNdk)[(size_t) j];
    if (pbi == 0) continue; // pb[0] is the constant pair (0, 0)
    if (pbi < 0 || (size_t) pbi >= M.pb.size() || (size_t) pbi >= M.base.size()) return false;
    const PairBit &p = M.pb[(size_t) pbi];
    if (p.f != 0 || p.g != 0 || p.d != 0) return false;
    const Mask bm = M.base[(size_t) pbi];
    if (bm != 0x1u && bm != 0x2u && bm != 0x4u && bm != 0x8u) return false;
    if (bm == 0x2u || bm == 0x8u) valL |= 1u << j;
    if (bm == 0x4u || bm == 0x8u) valR |= 1u << j;
  }
  const uint32_t ndk_cert = valR - valL;

  // Verify M.cols contains Maj_{17+sh}[j] = Maj(A16[j], A15[j], A14[j]) and Ch_{17+sh}[j] = Ch(E16[j], E15[j], E14[j]).
  std::vector<uint8_t> maj_ok(32, 0), ch_ok(32, 0);
  int maj_cnt = 0, ch_cnt = 0;
  for (const Fn3Col &c : M.cols) {
    if (c.fn == FN_MAJ) {
      for (int j = 0; j < 32; ++j) {
        if (maj_ok[(size_t) j] || c.out != (*wMaj)[(size_t) j]) continue;
        int a[3] = {c.in[0], c.in[1], c.in[2]};
        int b[3] = {(*wA16)[(size_t) j], (*wA15)[(size_t) j], (*wA14)[(size_t) j]};
        std::sort(a, a + 3);
        std::sort(b, b + 3);
        if (a[0] == b[0] && a[1] == b[1] && a[2] == b[2]) { maj_ok[(size_t) j] = 1; maj_cnt++; }
      }
    } else if (c.fn == FN_CH) {
      for (int j = 0; j < 32; ++j) {
        if (ch_ok[(size_t) j] || c.out != (*wCh)[(size_t) j]) continue;
        if (c.in[0] == (*wE16)[(size_t) j] && c.in[1] == (*wE15)[(size_t) j] && c.in[2] == (*wE14)[(size_t) j]) {
          ch_ok[(size_t) j] = 1;
          ch_cnt++;
        }
      }
    }
  }
  if (maj_cnt != 32 || ch_cnt != 32) return false;

  // Verify M.deltas contains (+A13 -Maj17 -C_NDK) and (+A13 +E13 +Ch17) up to global sign flip.
  auto match_delta = [&](const DeltaRel &dr, const WordPB *w0, int s0,
                         const WordPB *w1, int s1, const WordPB *w2, int s2) -> bool {
    if (dr.n != 3) return false;
    for (int gflip = 0; gflip < 2; ++gflip) {
      const WordPB *ws[3] = {w0, w1, w2};
      const int ss[3] = {gflip ? -s0 : s0, gflip ? -s1 : s1, gflip ? -s2 : s2};
      bool used[3] = {false, false, false};
      bool ok = true;
      for (int k = 0; k < 3; ++k) {
        const int ds = ((dr.neg >> k) & 1u) ? -1 : 1;
        bool matched = false;
        for (int m = 0; m < 3; ++m) {
          if (used[m] || ds != ss[m]) continue;
          if (std::memcmp(dr.op[k], ws[m]->data(), 32 * sizeof(int)) == 0) {
            used[m] = true;
            matched = true;
            break;
          }
        }
        if (!matched) { ok = false; break; }
      }
      if (ok) return true;
    }
    return false;
  };
  bool saw_eq_a = false, saw_eq_b = false;
  for (const DeltaRel &dr : M.deltas) {
    if (!saw_eq_a && match_delta(dr, wA13, +1, wMaj, -1, wNdk, -1)) saw_eq_a = true;
    if (!saw_eq_b && match_delta(dr, wA13, +1, wE13, +1, wCh, +1)) saw_eq_b = true;
  }
  if (!saw_eq_a || !saw_eq_b) return false;
  out_ndk = ndk_cert;
  return true;
}

} // namespace

bool R40ConeProp::init_from_model(const Model &M, int nvars, int forced_sh,
                                  bool enable_dual_r17, const Cnf *cnf,
                                  int forced_b, bool enable_mod_sigma) {
  clear();
  int meta_r = -1, meta_sh = -1, meta_b = -1, meta_r1 = 0;
  bool has_dk = false, has_ndk = false, has_r1 = false;
  uint32_t meta_dk = 0, meta_ndk = 0;
  parse_q_r40_meta(cnf, meta_r, meta_sh, meta_b, has_dk, meta_dk, has_ndk, meta_ndk, has_r1, meta_r1);

  int sh = forced_sh;
  if (sh < 0) {
    if (meta_sh >= 0 && meta_sh <= 24) sh = meta_sh;
    else if (meta_r >= 40 && meta_r <= 64) sh = meta_r - 40;
    else if (M.steps >= 40 && M.steps <= 64) sh = M.steps - 40;
    else if (M.is_quotient) {
      for (int s = 24; s >= 0; --s) {
        if (M.q_words.count("Maj_" + std::to_string(17 + s))) { sh = s; break; }
      }
      if (sh < 0) return false;
    } else return false;
  }
  if (sh < 0 || sh > 24) return false;

  uint32_t ndk_cert = 0;
  const bool s17_certified = M.is_quotient && certify_s17_closure(M, sh, ndk_cert);
  const int t0 = 11 + sh;
  const int t1_a = s17_certified ? (16 + sh) : (17 + sh);
  if (M.first_step > t0) return false;
  // Everywhere in shaman, round t state lives at M.A[t + 4] and M.E[t + 4] (M.W[t] is unshifted).
  if ((size_t) (t1_a + 4) >= M.A.size() || (size_t) (t1_a + 4) >= M.E.size()) return false;
  if ((size_t) (s17_certified ? (16 + sh) : (17 + sh)) >= M.W.size()) return false;

  R40ConeConfig cfg;
  cfg.sh = sh;
  cfg.has_s17_closure = s17_certified;
  cfg.r1_s17_zero = has_r1 ? (meta_r1 == 0) : true;
  if (s17_certified) {
    cfg.ndk = ndk_cert;
    cfg.dk = (uint32_t) (0u - ndk_cert);
  } else if (has_ndk || has_dk) {
    cfg.dk = has_dk ? meta_dk : (uint32_t) (0u - meta_ndk);
    cfg.ndk = has_ndk ? meta_ndk : (uint32_t) (0u - meta_dk);
  } else if (forced_b >= 0 && forced_b < 32) {
    cfg.dk = 1u << (unsigned) forced_b;
    cfg.ndk = (uint32_t) (0u - cfg.dk);
  } else {
    cfg.dk = 0x80000000u;
    cfg.ndk = 0x80000000u;
  }
  if (meta_b >= 0 && meta_b < 32) {
    cfg.b = meta_b;
  } else if (forced_b >= 0 && forced_b < 32 &&
             (single_bit_index(cfg.dk) == forced_b || single_bit_index(cfg.ndk) == forced_b)) {
    cfg.b = forced_b;
  } else {
    const int sb_dk = single_bit_index(cfg.dk);
    const int sb_ndk = single_bit_index(cfg.ndk);
    cfg.b = (sb_dk >= 0) ? sb_dk : sb_ndk;
  }
  cfg.has_dw16_zero = false; // checked explicitly via W[16+sh][0..30]
  cfg.has_dw15_zero = false; // checked explicitly via W[15+sh][0..12]
  cfg.enable_dual_r17 = enable_dual_r17;

  std::array<std::array<ConeBit, 32>, 7> A{};
  std::array<std::array<ConeBit, 32>, 7> E{};
  std::array<std::array<ConeBit, 32>, 3> W{};
  auto bind_pb = [&](int pbi) -> ConeBit {
    if (pbi < 0 || (size_t) pbi >= M.pb.size()) return ConeBit{};
    if (pbi == 0) return ConeBit{-1, 0, -1, true};
    const PairBit &p = M.pb[(size_t) pbi];
    const Mask bm = (size_t) pbi < M.base.size() ? M.base[(size_t) pbi] : M_ZERO;
    if (!p.f && !p.g && !p.d) {
      if (bm == 0x1u) return ConeBit{-1, 0, -1, true}; // '0' (0,0)
      if (bm == 0x8u) return ConeBit{-2, 0, -1, true}; // '1' (1,1)
      if (bm == 0x2u) return ConeBit{-2, 0, -2, true}; // 'u' (1,0)
      if (bm == 0x4u) return ConeBit{-1, 0, -2, true}; // 'n' (0,1)
      return ConeBit{};
    }
    if (p.g == 0) {
      const int f = p.f ? p.f : (bm == 0xAu ? -2 : (bm == 0x5u ? -1 : 0));
      const int d = p.d ? p.d : (bm == 0x9u ? -1 : (bm == 0x6u ? -2 : 0));
      return ConeBit{f, 0, d, true};
    }
    return ConeBit{p.f, p.g, p.d, false};
  };
  for (int off = 0; off < 7; ++off) {
    const int t = t0 + off;
    if ((size_t) (t + 4) >= M.A.size() || (size_t) (t + 4) >= M.E.size()) continue;
    for (int j = 0; j < 32; ++j) {
      A[(size_t) off][(size_t) j] = bind_pb(M.A[(size_t) (t + 4)][(size_t) j]);
      E[(size_t) off][(size_t) j] = bind_pb(M.E[(size_t) (t + 4)][(size_t) j]);
    }
  }
  for (int off = 0; off < 3; ++off) {
    const int t = 15 + sh + off;
    if ((size_t) t >= M.W.size()) continue;
    for (int j = 0; j < 32; ++j) W[(size_t) off][(size_t) j] = bind_pb(M.W[(size_t) t][(size_t) j]);
  }
  ConeBit mj14{};
  if ((size_t) (14 + sh) < M.step_meta.size()) {
    const int mc = M.step_meta[(size_t) (14 + sh)].maj_col[3];
    if (mc >= 0 && (size_t) mc < M.cols.size()) mj14 = bind_pb(M.cols[(size_t) mc].out);
  }
  if (!mj14.valid() && M.is_quotient) {
    auto it = M.q_words.find("Maj_" + std::to_string(14 + sh));
    if (it != M.q_words.end()) mj14 = bind_pb(it->second[3]);
  }
  bool r40_ok = init_vx(cfg, nvars, A, E, W, mj14);

  // V5-L2: optionally load `c q_mod_sigma <s0|s1> <W_name> <dW_hex> <target_dS_hex>`.
  if (enable_mod_sigma && cnf && !cnf->q_lines.empty()) {
    for (const std::string &ln : cnf->q_lines) {
      if (ln.compare(0, 13, "c q_mod_sigma") != 0 ||
          (ln.size() > 13 && !std::isspace((unsigned char) ln[13])))
        continue;
      std::istringstream iss(ln.substr(13));
      std::string op_s, wnm, dw_s, ds_s;
      if (!(iss >> op_s >> wnm >> dw_s >> ds_s)) continue;
      bool is_s1 = false;
      if (op_s == "s0") is_s1 = false;
      else if (op_s == "s1") is_s1 = true;
      else continue;
      char *ep1 = nullptr, *ep2 = nullptr;
      const unsigned long dw_ul = std::strtoul(dw_s.c_str(), &ep1, 16);
      const unsigned long ds_ul = std::strtoul(ds_s.c_str(), &ep2, 16);
      if (ep1 == dw_s.c_str() || *ep1 != '\0' || ep2 == ds_s.c_str() || *ep2 != '\0') continue;
      std::array<ConeBit, 32> wb{};
      bool wfound = false;
      if (M.is_quotient) {
        auto it = M.q_words.find(wnm);
        if (it != M.q_words.end()) {
          for (int j = 0; j < 32; ++j) wb[(size_t) j] = bind_pb(it->second[(size_t) j]);
          wfound = true;
        }
      }
      if (!wfound && wnm.size() >= 2 && wnm[0] == 'W') {
        char *epw = nullptr;
        const long wt = std::strtol(wnm.c_str() + 1, &epw, 10);
        if (epw != wnm.c_str() + 1 && *epw == '\0' && wt >= 0 && (size_t) wt < M.W.size()) {
          for (int j = 0; j < 32; ++j) wb[(size_t) j] = bind_pb(M.W[(size_t) wt][(size_t) j]);
          wfound = true;
        }
      }
      if (!wfound) continue;
      if (!r40_ok) {
        nvars_ = nvars;
        cfg_.b = -1;
        cfg_.enable_dual_r17 = false;
      }
      std::string merr;
      if (add_mod_sigma(is_s1, wb, (uint32_t) dw_ul, (uint32_t) ds_ul, merr)) r40_ok = true;
    }
  }
  return r40_ok;
}

bool R40ConeProp::init_vx(const R40ConeConfig &cfg, int nvars,
                          const std::array<std::array<ConeBit, 32>, 7> &A_11_to_17,
                          const std::array<std::array<ConeBit, 32>, 7> &E_11_to_17,
                          const std::array<std::array<ConeBit, 32>, 3> &W_15_to_17,
                          ConeBit maj14_bit3) {
  clear();
  if (cfg.sh < 0 || cfg.sh > 24 || nvars < 0) return false;
  cfg_ = cfg;
  nvars_ = nvars;
  if (cfg_.b >= 0 && cfg_.b < 32) {
    s0_shadow_mask_ = bit_shadow_S0(cfg_.b);
    s1_shadow_mask_ = bit_shadow_S1(cfg_.b);
    sigma0_shadow_mask_ = bit_shadow_s0(cfg_.b);
    sigma1_shadow_mask_ = bit_shadow_s1(cfg_.b);
  }
  A_ = A_11_to_17;
  E_ = E_11_to_17;
  W_ = W_15_to_17;
  maj14_3_ = maj14_bit3;
  finalize_watches();
  active_ = !obs_vars_.empty() || mod_sigma_root_unsat_;
  dirty_mask_ = active_ ? initial_dirty_mask_ : 0u;
  return active_;
}

bool R40ConeProp::add_mod_sigma(bool is_s1, const std::array<ConeBit, 32> &W_bits,
                                uint32_t dW, uint32_t target_dS, std::string &err) {
  if (mod_sigmas_.size() >= 255u) {
    err = "too many q_mod_sigma constraints (max 255)";
    return false;
  }
  for (int j = 0; j < 32; ++j) {
    const ConeBit &cb = W_bits[(size_t) j];
    if (cb.f > nvars_) nvars_ = cb.f;
    if (!cb.is_vx && cb.g > nvars_) nvars_ = cb.g;
    if (cb.d > nvars_) nvars_ = cb.d;
  }
  ModSigmaRule r;
  r.is_s1 = is_s1;
  r.dW = dW;
  r.target_dS = target_dS;
  r.W = W_bits;

  if (dW == 0u) {
    if (target_dS == 0u) return true; // trivially satisfied no-op
    r.pre_alive = 0u;
    mod_sigmas_.push_back(std::move(r));
    mod_sigma_root_unsat_ = true;
    finalize_watches();
    active_ = true;
    dirty_mask_ |= DM_MOD_SIGMA;
    return true;
  }

  const int bp = single_bit_index(dW);
  const int bn = single_bit_index((uint32_t) (0u - dW));
  if (bp >= 0) {
    r.b = bp;
    r.sgn = 1;
  } else if (bn >= 0) {
    r.b = bn;
    r.sgn = -1;
  } else {
    err = "q_mod_sigma requires dW = +/- 2^b";
    return false;
  }

  const int maxL = 32 - r.b; // L == maxL represents wrap-around mod 2^32 (no terminating bit)
  for (int L = 0; L <= maxL; ++L) {
    const uint32_t xW = (L == maxL)
        ? ((r.b == 0) ? 0xFFFFFFFFu : (0xFFFFFFFFu << r.b))
        : (uint32_t) (((1ULL << (L + 1)) - 1ULL) << r.b);
    uint32_t vm = 0u, vv = 0u;
    for (int k = 0; k < L && r.b + k < 32; ++k) {
      const uint32_t bit = 1u << (r.b + k);
      vm |= bit;
      if (r.sgn > 0) vv |= bit;
    }
    if (L < maxL && r.b + L < 32) {
      const uint32_t bit = 1u << (r.b + L);
      vm |= bit;
      if (r.sgn < 0) vv |= bit;
    }
    const uint32_t xS = is_s1 ? sha_s1(xW) : sha_s0(xW);
    const uint32_t diff = (uint32_t) (xS - target_dS);
    if ((diff & 1u) != 0u) continue;
    const uint32_t u = diff >> 1;
    if ((u & ~xS) != 0u) continue; // bit 31 unconstrained since 2*2^31 == 0 mod 2^32

    bool feas = true;
    std::vector<ModSigmaParity> pars;
    for (int k = 0; k < 31 && feas; ++k) {
      if (!((xS >> k) & 1u)) continue;
      const uint32_t tm = sigma_tap_mask(is_s1, k);
      const uint8_t req = (uint8_t) ((u >> k) & 1u);
      pars.push_back(ModSigmaParity{tm, req});
    }
    // Fold 0/1-free-tap parity equations into (vm, vv) to fixpoint.
    bool changed = true;
    while (changed && feas) {
      changed = false;
      for (const ModSigmaParity &p : pars) {
        const uint32_t unk = p.tap_mask & ~vm;
        const int kp = __builtin_popcount(p.tap_mask & vm & vv) & 1;
        const int need = (int) p.rhs ^ kp;
        if (unk == 0u) {
          if (need != 0) { feas = false; break; }
        } else if ((unk & (unk - 1u)) == 0u) {
          vm |= unk;
          if (need) vv |= unk;
          changed = true;
        }
      }
    }
    if (!feas) continue;

    r.pre_alive |= (1ULL << L);
    r.x_val[(size_t) L] = xW;
    r.v_mask[(size_t) L] = vm;
    r.v_val[(size_t) L] = vv;
    r.xS_mask[(size_t) L] = xS & 0x7FFFFFFFu;
    r.sL_req[(size_t) L] = u & xS & 0x7FFFFFFFu;
    r.parities[(size_t) L] = std::move(pars);
  }
  r.dirty = true;
  if (r.pre_alive == 0u) mod_sigma_root_unsat_ = true;
  mod_sigmas_.push_back(std::move(r));
  finalize_watches();
  active_ = !obs_vars_.empty() || mod_sigma_root_unsat_;
  dirty_mask_ = active_ ? initial_dirty_mask_ : 0u;
  return true;
}

void R40ConeProp::finalize_watches() {
  obs_vars_.clear();
  const bool cone_on = (cfg_.b >= 0 && cfg_.b < 32 && cfg_.r1_s17_zero);
  const bool dual_on = cfg_.enable_dual_r17;
  const bool ms_on = !mod_sigmas_.empty();
  initial_dirty_mask_ = (uint8_t) ((cone_on ? DM_CONE : 0u) |
                                   (dual_on ? (DM_DUAL_MAJ | DM_DUAL_CH) : 0u) |
                                   (ms_on ? DM_MOD_SIGMA : 0u));
  watch_var_.assign((size_t) nvars_ + 1u, 0u);
  var_mod_sigmas_.assign((size_t) nvars_ + 1u, {});
  auto add_cb = [&](const ConeBit &cb, uint8_t dbit) {
    if (cb.f > 0 && cb.f <= nvars_) {
      watch_var_[(size_t) cb.f] |= dbit;
      obs_vars_.push_back(cb.f);
    }
    if (!cb.is_vx && cb.g > 0 && cb.g <= nvars_) {
      watch_var_[(size_t) cb.g] |= dbit;
      obs_vars_.push_back(cb.g);
    }
    if (cb.d > 0 && cb.d <= nvars_) {
      watch_var_[(size_t) cb.d] |= dbit;
      obs_vars_.push_back(cb.d);
    }
  };
  if (ms_on) {
    for (size_t ri = 0; ri < mod_sigmas_.size(); ++ri) {
      mod_sigmas_[ri].dirty = true;
      for (int j = 0; j < 32; ++j) {
        const ConeBit &cb = mod_sigmas_[ri].W[(size_t) j];
        add_cb(cb, DM_MOD_SIGMA);
        if (cb.f > 0 && cb.f <= nvars_) var_mod_sigmas_[(size_t) cb.f].push_back((uint8_t) ri);
        if (!cb.is_vx && cb.g > 0 && cb.g <= nvars_) var_mod_sigmas_[(size_t) cb.g].push_back((uint8_t) ri);
        if (cb.d > 0 && cb.d <= nvars_) var_mod_sigmas_[(size_t) cb.d].push_back((uint8_t) ri);
      }
    }
    for (auto &vlist : var_mod_sigmas_) {
      if (vlist.size() > 1u) {
        std::sort(vlist.begin(), vlist.end());
        vlist.erase(std::unique(vlist.begin(), vlist.end()), vlist.end());
      }
    }
  }
  auto add_x_cb = [&](const ConeBit &cb, uint8_t dbit) {
    if (!cb.is_vx) {
      if (cb.f > 0 && cb.f <= nvars_) {
        watch_var_[(size_t) cb.f] |= dbit;
        obs_vars_.push_back(cb.f);
      }
      if (cb.g > 0 && cb.g <= nvars_) {
        watch_var_[(size_t) cb.g] |= dbit;
        obs_vars_.push_back(cb.g);
      }
    }
    if (cb.d > 0 && cb.d <= nvars_) {
      watch_var_[(size_t) cb.d] |= dbit;
      obs_vars_.push_back(cb.d);
    }
  };
  if (cone_on) {
    if (cfg_.b == 31) {
      for (int off = 0; off < 7; ++off) {
        for (int j = 0; j < 32; ++j) {
          add_cb(A_[(size_t) off][(size_t) j], DM_CONE);
          add_cb(E_[(size_t) off][(size_t) j], DM_CONE);
        }
      }
      for (int off = 0; off < 3; ++off) {
        for (int j = 0; j < 32; ++j) add_cb(W_[(size_t) off][(size_t) j], DM_CONE);
      }
      add_cb(maj14_3_, DM_CONE);
    } else {
      // General b in [0..30]: only watch bits read by run_general_cone_rules().
      for (int off = 0; off < 5; ++off) {
        for (int j = 0; j < 32; ++j) {
          add_x_cb(A_[(size_t) off][(size_t) j], DM_CONE);
          add_x_cb(E_[(size_t) off][(size_t) j], DM_CONE);
        }
      }
      for (int off = 0; off < 2; ++off) {
        for (int j = 0; j < 32; ++j) add_x_cb(W_[(size_t) off][(size_t) j], DM_CONE);
      }
      // Value (v) bits read only by RK_GEN_A13_B (A16/A15/A14[b]) and RK_GEN_GATE1_CH15 (E14[0..31]).
      add_cb(A_[5][(size_t) cfg_.b], DM_CONE);
      add_cb(A_[4][(size_t) cfg_.b], DM_CONE);
      add_cb(A_[3][(size_t) cfg_.b], DM_CONE);
      for (int j = 0; j < 32; ++j) add_cb(E_[3][(size_t) j], DM_CONE);
      if (!cfg_.has_s17_closure) {
        for (int j = 0; j < 32; ++j) {
          add_x_cb(A_[5][(size_t) j], DM_CONE);
          add_x_cb(E_[5][(size_t) j], DM_CONE);
          add_x_cb(A_[6][(size_t) j], DM_CONE);
          add_x_cb(E_[6][(size_t) j], DM_CONE);
          add_x_cb(W_[2][(size_t) j], DM_CONE);
        }
      }
    }
  }
  if (dual_on) {
    // Split DUAL_MAJ (A[13+sh..16+sh]) vs DUAL_CH (E[13+sh..16+sh], A[13+sh]) bits.
    for (int off = 2; off <= 5; ++off) {
      for (int j = 0; j < 32; ++j) add_cb(A_[(size_t) off][(size_t) j], DM_DUAL_MAJ);
    }
    for (int j = 0; j < 32; ++j) add_cb(A_[2][(size_t) j], DM_DUAL_CH);
    for (int off = 2; off <= 5; ++off) {
      for (int j = 0; j < 32; ++j) add_cb(E_[(size_t) off][(size_t) j], DM_DUAL_CH);
    }
    if (!cfg_.has_s17_closure) {
      const uint8_t d_both = (uint8_t) (DM_DUAL_MAJ | DM_DUAL_CH);
      for (int j = 0; j < 32; ++j) {
        add_cb(A_[5][(size_t) j], d_both);
        add_cb(E_[5][(size_t) j], d_both);
        add_cb(A_[6][(size_t) j], d_both);
        add_cb(E_[6][(size_t) j], d_both);
        add_cb(W_[2][(size_t) j], d_both);
      }
    }
  }
  sort_dedup_ints(obs_vars_);

  val_.assign((size_t) nvars_ + 1u, 0);
  stamp_.assign((size_t) nvars_ + 1u, 0);
  trail_.clear();
  lim_.clear();
  var_desc_.assign((size_t) nvars_ + 1u, ReasonDesc{});
  pending_descs_.clear();
  clash_lit_ = 0;
}

void R40ConeProp::reset_assignments() {
  for (int v : trail_) {
    val_[(size_t) v] = 0;
    stamp_[(size_t) v] = 0;
  }
  trail_.clear();
  lim_.clear();
  pending_descs_.clear();
  std::fill(var_desc_.begin(), var_desc_.end(), ReasonDesc{});
  for (auto &mr : mod_sigmas_) mr.dirty = true;
  clash_lit_ = 0;
  dirty_mask_ = active_ ? initial_dirty_mask_ : 0u;
}

void R40ConeProp::notify_new_decision_level() {
  if (!active_) return;
  lim_.push_back(trail_.size());
}

void R40ConeProp::notify_assignment(int lit) {
  if (!active_ || lit == 0 || lit == INT_MIN) return;
  const int v = lit_var(lit);
  if (v <= 0 || v > nvars_) return;
  const uint8_t wbits = watch_var_[(size_t) v];
  if (!wbits) return;
  const int8_t s = lit_sign(lit);
  if (val_[(size_t) v] == s) return;
  if (val_[(size_t) v] != 0) r3_die("R40ConeProp: variable notified with both values");
  val_[(size_t) v] = s;
  trail_.push_back(v);
  stamp_[(size_t) v] = (uint32_t) trail_.size();
  uint8_t set_bits = wbits;
  if ((set_bits & DM_CONE) && !(dirty_mask_ & DM_CONE) &&
      cfg_.b >= 0 && cfg_.b < 31 && !gen_cone_ready()) {
    set_bits &= (uint8_t) ~DM_CONE;
  }
  dirty_mask_ |= set_bits;
  if (wbits & DM_MOD_SIGMA) {
    for (uint8_t ri : var_mod_sigmas_[(size_t) v]) mod_sigmas_[ri].dirty = true;
  }
}

void R40ConeProp::notify_assignments(const std::vector<int> &lits) {
  if (!active_) return;
  for (int l : lits) notify_assignment(l);
}

void R40ConeProp::notify_backtrack(size_t new_level) {
  if (!active_) return;
  clash_lit_ = 0;
  if (new_level >= lim_.size()) return;
  const size_t target = lim_[new_level];
  while (trail_.size() > target) {
    const int v = trail_.back();
    trail_.pop_back();
    val_[(size_t) v] = 0;
    stamp_[(size_t) v] = 0;
    var_desc_[(size_t) v] = ReasonDesc{};
  }
  lim_.resize(new_level);
  uint8_t re_dirty = 0u;
  for (const ReasonDesc &d : pending_descs_) {
    if (d.rule == RK_DUAL_MAJ) re_dirty |= DM_DUAL_MAJ;
    else if (d.rule == RK_DUAL_CH) re_dirty |= DM_DUAL_CH;
    else if (d.rule == RK_MOD_SIGMA) {
      re_dirty |= DM_MOD_SIGMA;
      if (d.bit < mod_sigmas_.size()) mod_sigmas_[d.bit].dirty = true;
    } else if (d.rule != RK_NONE) re_dirty |= DM_CONE;
  }
  dirty_mask_ |= re_dirty;
  pending_descs_.clear();
}

Mask R40ConeProp::pair_mask_of(const ConeBit &cb, uint32_t bound) const {
  Mask m = M_ALL;
  if (cb.is_vx) {
    if (cb.f == -1) m &= 0x5u;
    else if (cb.f == -2) m &= 0xAu;
    else if (cb.f > 0 && cb.f <= nvars_ && val_[(size_t) cb.f] && stamp_[(size_t) cb.f] < bound)
      m &= ROLE_MASK[0][val_[(size_t) cb.f] > 0];
    if (cb.d == -1) m &= 0x9u;
    else if (cb.d == -2) m &= 0x6u;
    else if (cb.d > 0 && cb.d <= nvars_ && val_[(size_t) cb.d] && stamp_[(size_t) cb.d] < bound)
      m &= ROLE_MASK[2][val_[(size_t) cb.d] > 0];
  } else {
    if (cb.f == -1) m &= 0x5u;
    else if (cb.f == -2) m &= 0xAu;
    else if (cb.f > 0 && cb.f <= nvars_ && val_[(size_t) cb.f] && stamp_[(size_t) cb.f] < bound)
      m &= ROLE_MASK[0][val_[(size_t) cb.f] > 0];
    if (cb.g == -1) m &= 0x3u;
    else if (cb.g == -2) m &= 0xCu;
    else if (cb.g > 0 && cb.g <= nvars_ && val_[(size_t) cb.g] && stamp_[(size_t) cb.g] < bound)
      m &= ROLE_MASK[1][val_[(size_t) cb.g] > 0];
    if (cb.d == -1) m &= 0x9u;
    else if (cb.d == -2) m &= 0x6u;
    else if (cb.d > 0 && cb.d <= nvars_ && val_[(size_t) cb.d] && stamp_[(size_t) cb.d] < bound)
      m &= ROLE_MASK[2][val_[(size_t) cb.d] > 0];
  }
  return m;
}

void R40ConeProp::append_mask_lits(const ConeBit &cb, uint32_t bound,
                                   std::vector<int> &true_lits) const {
  auto push_if = [&](int v) {
    if (v > 0 && v <= nvars_ && val_[(size_t) v] && stamp_[(size_t) v] < bound)
      true_lits.push_back(val_[(size_t) v] > 0 ? v : -v);
  };
  if (cb.is_vx) {
    push_if(cb.f);
    push_if(cb.d);
  } else {
    push_if(cb.f);
    push_if(cb.g);
    push_if(cb.d);
  }
}

int R40ConeProp::known_x(const ConeBit &cb, uint32_t bound) const {
  const Mask m = pair_mask_of(cb, bound);
  if (!m) return -2; // inconsistent
  if (!(m & 0x6u)) return 0;
  if (!(m & 0x9u)) return 1;
  return -1;
}

int R40ConeProp::known_v(const ConeBit &cb, uint32_t bound) const {
  const Mask m = pair_mask_of(cb, bound);
  if (!m) return -2;
  if (!(m & 0xAu)) return 0;
  if (!(m & 0x5u)) return 1;
  return -1;
}

// Helper: append only the literal(s) determining x or v when checking prerequisites.
static void append_x_lits_helper(const ConeBit &cb, const std::vector<int8_t> &val,
                                 const std::vector<uint32_t> &stamp, int nvars, uint32_t bound,
                                 std::vector<int> &lits) {
  auto ok = [&](int v) { return v > 0 && v <= nvars && val[(size_t) v] && stamp[(size_t) v] < bound; };
  if (cb.d == -1 || cb.d == -2) return;
  if (ok(cb.d)) { lits.push_back(val[(size_t) cb.d] > 0 ? cb.d : -cb.d); return; }
  if (!cb.is_vx) {
    if (cb.f == -1 || cb.f == -2) {
      if (ok(cb.g)) lits.push_back(val[(size_t) cb.g] > 0 ? cb.g : -cb.g);
      return;
    }
    if (cb.g == -1 || cb.g == -2) {
      if (ok(cb.f)) lits.push_back(val[(size_t) cb.f] > 0 ? cb.f : -cb.f);
      return;
    }
    if (ok(cb.f) && ok(cb.g)) {
      lits.push_back(val[(size_t) cb.f] > 0 ? cb.f : -cb.f);
      lits.push_back(val[(size_t) cb.g] > 0 ? cb.g : -cb.g);
    }
  }
}

static void append_v_lits_helper(const ConeBit &cb, const std::vector<int8_t> &val,
                                 const std::vector<uint32_t> &stamp, int nvars, uint32_t bound,
                                 std::vector<int> &lits) {
  auto ok = [&](int v) { return v > 0 && v <= nvars && val[(size_t) v] && stamp[(size_t) v] < bound; };
  if (cb.f == -1 || cb.f == -2) return;
  if (ok(cb.f)) { lits.push_back(val[(size_t) cb.f] > 0 ? cb.f : -cb.f); return; }
  if (!cb.is_vx) {
    if (cb.d == -1 || cb.d == -2) {
      if (ok(cb.g)) lits.push_back(val[(size_t) cb.g] > 0 ? cb.g : -cb.g);
      return;
    }
    if (cb.g == -1 || cb.g == -2) {
      if (ok(cb.d)) lits.push_back(val[(size_t) cb.d] > 0 ? cb.d : -cb.d);
      return;
    }
    if (ok(cb.g) && ok(cb.d)) {
      lits.push_back(val[(size_t) cb.g] > 0 ? cb.g : -cb.g);
      lits.push_back(val[(size_t) cb.d] > 0 ? cb.d : -cb.d);
    }
  }
}

// Explicit prerequisite checks — guarantees 0 false UNSAT even on active-tap branches!
bool R40ConeProp::prereq_r17(int max_bit, uint32_t bound, std::vector<int> *lits) const {
  if (cfg_.b != 31 || !cfg_.r1_s17_zero) return false;
  // Require S_{17+sh} closure on bits 0..max_bit (either certified via has_s17_closure or observed explicitly).
  if (!cfg_.has_s17_closure) {
    for (int j = 0; j <= max_bit; ++j) {
      if (known_x(A_[5][(size_t) j], bound) != 0 || known_x(E_[5][(size_t) j], bound) != 0 ||
          known_x(A_[6][(size_t) j], bound) != 0 || known_x(E_[6][(size_t) j], bound) != 0 ||
          known_x(W_[2][(size_t) j], bound) != 0)
        return false;
      const int s0_taps[3] = {(j + 2) & 31, (j + 13) & 31, (j + 22) & 31};
      const int s1_taps[3] = {(j + 6) & 31, (j + 11) & 31, (j + 25) & 31};
      for (int kb : s0_taps)
        if (known_x(A_[5][(size_t) kb], bound) != 0) return false;
      for (int kb : s1_taps)
        if (known_x(E_[5][(size_t) kb], bound) != 0) return false;
      if (lits) {
        append_x_lits_helper(A_[5][(size_t) j], val_, stamp_, nvars_, bound, *lits);
        append_x_lits_helper(E_[5][(size_t) j], val_, stamp_, nvars_, bound, *lits);
        append_x_lits_helper(A_[6][(size_t) j], val_, stamp_, nvars_, bound, *lits);
        append_x_lits_helper(E_[6][(size_t) j], val_, stamp_, nvars_, bound, *lits);
        append_x_lits_helper(W_[2][(size_t) j], val_, stamp_, nvars_, bound, *lits);
        for (int kb : s0_taps)
          append_x_lits_helper(A_[5][(size_t) kb], val_, stamp_, nvars_, bound, *lits);
        for (int kb : s1_taps)
          append_x_lits_helper(E_[5][(size_t) kb], val_, stamp_, nvars_, bound, *lits);
      }
    }
  }
  for (int j = 0; j <= max_bit; ++j) {
    if (known_x(A_[4][(size_t) j], bound) != 0 || known_x(A_[3][(size_t) j], bound) != 0)
      return false;
    if (lits) {
      append_x_lits_helper(A_[4][(size_t) j], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(A_[3][(size_t) j], val_, stamp_, nvars_, bound, *lits);
    }
  }
  return true;
}

bool R40ConeProp::prereq_r17_maj_bit6(uint32_t bound, std::vector<int> *lits) const {
  if (!prereq_r17(5, bound, lits)) return false;
  // Require xA[16+sh][6]=0, xA[15+sh][6]=0, xA[14+sh][6]=1, xE[16+sh][6]=0, xE[15+sh][6]=0, xE[14+sh][6]=0,
  // plus dA[17+sh][6]=0, dE[17+sh][6]=0, dW[17+sh][6]=0, and xE[14..16][0..5]=0 for Ch17=0.
  for (int j = 0; j <= 5; ++j) {
    if (known_x(E_[4][(size_t) j], bound) != 0 || known_x(E_[3][(size_t) j], bound) != 0)
      return false;
    if (lits) {
      append_x_lits_helper(E_[4][(size_t) j], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(E_[3][(size_t) j], val_, stamp_, nvars_, bound, *lits);
    }
  }
  if (!cfg_.has_s17_closure) {
    static const int S0_B6[3] = {8, 19, 28};
    static const int S1_B6[3] = {12, 17, 31};
    if (known_x(A_[5][6], bound) != 0 || known_x(E_[5][6], bound) != 0 ||
        known_x(A_[6][6], bound) != 0 || known_x(E_[6][6], bound) != 0 ||
        known_x(W_[2][6], bound) != 0)
      return false;
    for (int kb : S0_B6)
      if (known_x(A_[5][(size_t) kb], bound) != 0) return false;
    for (int kb : S1_B6)
      if (known_x(E_[5][(size_t) kb], bound) != 0) return false;
    if (lits) {
      append_x_lits_helper(A_[5][6], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(E_[5][6], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(A_[6][6], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(E_[6][6], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(W_[2][6], val_, stamp_, nvars_, bound, *lits);
      for (int kb : S0_B6)
        append_x_lits_helper(A_[5][(size_t) kb], val_, stamp_, nvars_, bound, *lits);
      for (int kb : S1_B6)
        append_x_lits_helper(E_[5][(size_t) kb], val_, stamp_, nvars_, bound, *lits);
    }
  }
  if (known_x(A_[4][6], bound) != 0 || known_x(A_[3][6], bound) != 1 ||
      known_x(E_[4][6], bound) != 0 || known_x(E_[3][6], bound) != 0)
    return false;
  if (lits) {
    append_x_lits_helper(A_[4][6], val_, stamp_, nvars_, bound, *lits);
    append_x_lits_helper(A_[3][6], val_, stamp_, nvars_, bound, *lits);
    append_x_lits_helper(E_[4][6], val_, stamp_, nvars_, bound, *lits);
    append_x_lits_helper(E_[3][6], val_, stamp_, nvars_, bound, *lits);
  }
  return true;
}

bool R40ConeProp::prereq_r16_a12(int max_bit, uint32_t bound, std::vector<int> *lits) const {
  if (cfg_.b != 31) return false;
  if (!cfg_.has_s17_closure) {
    for (int j = 0; j <= max_bit; ++j) {
      if (known_x(A_[5][(size_t) j], bound) != 0 || known_x(E_[5][(size_t) j], bound) != 0)
        return false;
      if (lits) {
        append_x_lits_helper(A_[5][(size_t) j], val_, stamp_, nvars_, bound, *lits);
        append_x_lits_helper(E_[5][(size_t) j], val_, stamp_, nvars_, bound, *lits);
      }
    }
  }
  // Exact S0(A[15+sh]) bit dependencies for j in [0..max_bit] (<= 5): (j+2), (j+13), (j+22) mod 32.
  for (int j = 0; j <= max_bit; ++j) {
    const int s0_idx[3] = {(j + 2) & 31, (j + 13) & 31, (j + 22) & 31};
    for (int kb : s0_idx) {
      if (known_x(A_[4][(size_t) kb], bound) != 0) return false;
      if (lits) append_x_lits_helper(A_[4][(size_t) kb], val_, stamp_, nvars_, bound, *lits);
    }
    if (known_x(A_[4][(size_t) j], bound) != 0 || known_x(A_[3][(size_t) j], bound) != 0 ||
        known_x(A_[2][(size_t) j], bound) != 0)
      return false;
    if (lits) {
      append_x_lits_helper(A_[4][(size_t) j], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(A_[3][(size_t) j], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(A_[2][(size_t) j], val_, stamp_, nvars_, bound, *lits);
    }
  }
  return true;
}

bool R40ConeProp::prereq_r16_e12(uint32_t bound, std::vector<int> *lits) const {
  if (cfg_.b != 31) return false;
  // Critical active-tap guard: explicitly check ALL S1(E[15+sh]) taps for bits 0, 1, 2!
  //   bit 0: {6, 11, 25}  (all must be 0 -> active-tap branch xE[15+sh][6]=1 safely disables!)
  //   bit 1: {7, 12, 26}  (all must be 0)
  //   bit 2: {8, 13, 27}  (8=0, 27=0, 13=1 -> unique sole bit 2 flip!)
  static const int ZERO_TAPS[8] = {6, 11, 25, 7, 12, 26, 8, 27};
  for (int kb : ZERO_TAPS) {
    if (known_x(E_[4][(size_t) kb], bound) != 0) return false;
    if (lits) append_x_lits_helper(E_[4][(size_t) kb], val_, stamp_, nvars_, bound, *lits);
  }
  if (known_x(E_[4][13], bound) != 1) return false;
  if (lits) append_x_lits_helper(E_[4][13], val_, stamp_, nvars_, bound, *lits);
  if (!cfg_.has_s17_closure) {
    for (int j = 0; j <= 2; ++j) {
      if (known_x(E_[5][(size_t) j], bound) != 0) return false;
      if (lits) append_x_lits_helper(E_[5][(size_t) j], val_, stamp_, nvars_, bound, *lits);
    }
  }
  if (!cfg_.has_dw16_zero) {
    for (int j = 0; j <= 2; ++j) {
      if (known_x(W_[1][(size_t) j], bound) != 0) return false;
      if (lits) append_x_lits_helper(W_[1][(size_t) j], val_, stamp_, nvars_, bound, *lits);
    }
  }
  for (int j = 0; j <= 2; ++j) {
    if (known_x(A_[1][(size_t) j], bound) != 0 || known_x(E_[4][(size_t) j], bound) != 0 ||
        known_x(E_[3][(size_t) j], bound) != 0 || known_x(E_[2][(size_t) j], bound) != 0)
      return false;
    if (lits) {
      append_x_lits_helper(A_[1][(size_t) j], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(E_[4][(size_t) j], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(E_[3][(size_t) j], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(E_[2][(size_t) j], val_, stamp_, nvars_, bound, *lits);
    }
  }
  return true;
}

bool R40ConeProp::prereq_r15_a11(uint32_t bound, std::vector<int> *lits) const {
  if (cfg_.b != 31) return false;
  // Exact S0(A[14+sh]) taps for bits 0..3:
  //   0: {2, 13, 22}, 1: {3, 14, 23}, 2: {4, 15, 24}, 3: {5, 16, 25} (25==1, rest==0!)
  static const int ZERO_TAPS[11] = {2, 13, 22, 3, 14, 23, 4, 15, 24, 5, 16};
  for (int kb : ZERO_TAPS) {
    if (known_x(A_[3][(size_t) kb], bound) != 0) return false;
    if (lits) append_x_lits_helper(A_[3][(size_t) kb], val_, stamp_, nvars_, bound, *lits);
  }
  if (known_x(A_[3][25], bound) != 1) return false;
  if (lits) append_x_lits_helper(A_[3][25], val_, stamp_, nvars_, bound, *lits);
  for (int j = 0; j <= 3; ++j) {
    if (known_x(A_[4][(size_t) j], bound) != 0 || known_x(E_[4][(size_t) j], bound) != 0 ||
        known_x(A_[3][(size_t) j], bound) != 0 || known_x(A_[2][(size_t) j], bound) != 0 ||
        known_x(A_[1][(size_t) j], bound) != 0)
      return false;
    if (lits) {
      append_x_lits_helper(A_[4][(size_t) j], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(E_[4][(size_t) j], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(A_[3][(size_t) j], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(A_[2][(size_t) j], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(A_[1][(size_t) j], val_, stamp_, nvars_, bound, *lits);
    }
  }
  return true;
}

bool R40ConeProp::prereq_r15_e11(uint32_t bound, std::vector<int> *lits) const {
  if (cfg_.b != 31) return false;
  // Exact S1(E[14+sh]) taps for bits 0..2: {6, 11, 25, 7, 12, 26, 8, 13, 27} (all 0 on b=31).
  static const int ZERO_TAPS[9] = {6, 11, 25, 7, 12, 26, 8, 13, 27};
  for (int kb : ZERO_TAPS) {
    if (known_x(E_[3][(size_t) kb], bound) != 0) return false;
    if (lits) append_x_lits_helper(E_[3][(size_t) kb], val_, stamp_, nvars_, bound, *lits);
  }
  if (!cfg_.has_dw15_zero) {
    for (int j = 0; j <= 2; ++j) {
      if (known_x(W_[0][(size_t) j], bound) != 0) return false;
      if (lits) append_x_lits_helper(W_[0][(size_t) j], val_, stamp_, nvars_, bound, *lits);
    }
  }
  for (int j = 0; j <= 2; ++j) {
    if (known_x(E_[4][(size_t) j], bound) != 0 || known_x(A_[0][(size_t) j], bound) != 0 ||
        known_x(E_[3][(size_t) j], bound) != 0 || known_x(E_[2][(size_t) j], bound) != 0)
      return false;
    if (lits) {
      append_x_lits_helper(E_[4][(size_t) j], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(A_[0][(size_t) j], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(E_[3][(size_t) j], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(E_[2][(size_t) j], val_, stamp_, nvars_, bound, *lits);
    }
  }
  if (known_x(E_[1][0], bound) != 0 || known_x(E_[1][1], bound) != 0 ||
      known_x(E_[1][2], bound) != 1)
    return false;
  if (lits) {
    append_x_lits_helper(E_[1][0], val_, stamp_, nvars_, bound, *lits);
    append_x_lits_helper(E_[1][1], val_, stamp_, nvars_, bound, *lits);
    append_x_lits_helper(E_[1][2], val_, stamp_, nvars_, bound, *lits);
  }
  return true;
}

bool R40ConeProp::prereq_dual_closure(uint32_t bound, std::vector<int> *lits) const {
  if (cfg_.has_s17_closure) return true;
  uint32_t a17L = 0, a17R = 0;
  const bool is_b31 = (cfg_.dk == 0x80000000u && cfg_.ndk == 0x80000000u);
  for (int j = 0; j < 32; ++j) {
    if (known_x(A_[5][(size_t) j], bound) != 0 || known_x(E_[5][(size_t) j], bound) != 0 ||
        known_x(E_[6][(size_t) j], bound) != 0 || known_x(W_[2][(size_t) j], bound) != 0)
      return false;
    if (is_b31) {
      if (known_x(A_[6][(size_t) j], bound) != (j == 31 ? 1 : 0)) return false;
    } else {
      const int v = known_v(A_[6][(size_t) j], bound);
      const int x = known_x(A_[6][(size_t) j], bound);
      if (v < 0 || x < 0) return false;
      a17L |= (uint32_t) v << j;
      a17R |= (uint32_t) (v ^ x) << j;
    }
    if (lits) {
      append_x_lits_helper(A_[5][(size_t) j], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(E_[5][(size_t) j], val_, stamp_, nvars_, bound, *lits);
      if (is_b31) append_x_lits_helper(A_[6][(size_t) j], val_, stamp_, nvars_, bound, *lits);
      else append_mask_lits(A_[6][(size_t) j], bound, *lits);
      append_x_lits_helper(E_[6][(size_t) j], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(W_[2][(size_t) j], val_, stamp_, nvars_, bound, *lits);
    }
  }
  if (!is_b31 && (a17R - a17L) != cfg_.dk) return false;
  return true;
}

bool R40ConeProp::prereq_gen_r17_prefix(int max_bit, uint32_t bound, std::vector<int> *lits) const {
  if (cfg_.b < 0 || cfg_.b >= 31 || !cfg_.r1_s17_zero || max_bit >= cfg_.b) return false;
  const uint32_t low_mask = (cfg_.b == 0) ? 0u : ((1u << cfg_.b) - 1u);
  if ((cfg_.ndk & low_mask) != 0u || ((cfg_.ndk >> cfg_.b) & 1u) != 1u) return false;
  for (int j = 0; j <= max_bit; ++j) {
    if (!cfg_.has_s17_closure) {
      if (known_x(A_[5][(size_t) j], bound) != 0 || known_x(E_[5][(size_t) j], bound) != 0 ||
          known_x(A_[6][(size_t) j], bound) != 0 || known_x(E_[6][(size_t) j], bound) != 0 ||
          known_x(W_[2][(size_t) j], bound) != 0)
        return false;
      const int s0_taps[3] = {(j + 2) & 31, (j + 13) & 31, (j + 22) & 31};
      const int s1_taps[3] = {(j + 6) & 31, (j + 11) & 31, (j + 25) & 31};
      for (int kb : s0_taps)
        if (known_x(A_[5][(size_t) kb], bound) != 0) return false;
      for (int kb : s1_taps)
        if (known_x(E_[5][(size_t) kb], bound) != 0) return false;
      if (lits) {
        append_x_lits_helper(A_[5][(size_t) j], val_, stamp_, nvars_, bound, *lits);
        append_x_lits_helper(E_[5][(size_t) j], val_, stamp_, nvars_, bound, *lits);
        append_x_lits_helper(A_[6][(size_t) j], val_, stamp_, nvars_, bound, *lits);
        append_x_lits_helper(E_[6][(size_t) j], val_, stamp_, nvars_, bound, *lits);
        append_x_lits_helper(W_[2][(size_t) j], val_, stamp_, nvars_, bound, *lits);
        for (int kb : s0_taps)
          append_x_lits_helper(A_[5][(size_t) kb], val_, stamp_, nvars_, bound, *lits);
        for (int kb : s1_taps)
          append_x_lits_helper(E_[5][(size_t) kb], val_, stamp_, nvars_, bound, *lits);
      }
    }
    if (known_x(A_[4][(size_t) j], bound) != 0 || known_x(A_[3][(size_t) j], bound) != 0)
      return false;
    if (lits) {
      append_x_lits_helper(A_[4][(size_t) j], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(A_[3][(size_t) j], val_, stamp_, nvars_, bound, *lits);
    }
  }
  return true;
}

bool R40ConeProp::prereq_gen_r17_b_closure(int b, uint32_t bound, std::vector<int> *lits) const {
  if (!prereq_gen_r17_prefix(b - 1, bound, lits)) return false;
  if (!cfg_.has_s17_closure) {
    if (known_x(A_[5][(size_t) b], bound) != 0 || known_x(E_[5][(size_t) b], bound) != 0 ||
        known_x(A_[6][(size_t) b], bound) != 1 || known_x(E_[6][(size_t) b], bound) != 0 ||
        known_x(W_[2][(size_t) b], bound) != 0)
      return false;
    const int s0_taps[3] = {(b + 2) & 31, (b + 13) & 31, (b + 22) & 31};
    const int s1_taps[3] = {(b + 6) & 31, (b + 11) & 31, (b + 25) & 31};
    for (int kb : s0_taps)
      if (known_x(A_[5][(size_t) kb], bound) != 0) return false;
    for (int kb : s1_taps)
      if (known_x(E_[5][(size_t) kb], bound) != 0) return false;
    if (lits) {
      append_x_lits_helper(A_[5][(size_t) b], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(E_[5][(size_t) b], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(A_[6][(size_t) b], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(E_[6][(size_t) b], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(W_[2][(size_t) b], val_, stamp_, nvars_, bound, *lits);
      for (int kb : s0_taps)
        append_x_lits_helper(A_[5][(size_t) kb], val_, stamp_, nvars_, bound, *lits);
      for (int kb : s1_taps)
        append_x_lits_helper(E_[5][(size_t) kb], val_, stamp_, nvars_, bound, *lits);
    }
  }
  return true;
}

bool R40ConeProp::prereq_gen_e13(int j, bool include_j_closure, uint32_t bound,
                                 std::vector<int> *lits) const {
  if (j < 0 || j >= 32) return false;
  const int lim_k = include_j_closure ? j : (j - 1);
  for (int k = 0; k <= lim_k; ++k) {
    if (known_x(A_[2][(size_t) k], bound) != 0 ||
        known_x(E_[4][(size_t) k], bound) != 0 ||
        known_x(E_[3][(size_t) k], bound) != 0)
      return false;
    if (lits) {
      append_x_lits_helper(A_[2][(size_t) k], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(E_[4][(size_t) k], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(E_[3][(size_t) k], val_, stamp_, nvars_, bound, *lits);
    }
  }
  if (!cfg_.has_s17_closure) {
    for (int k = 0; k <= j; ++k) {
      if (known_x(E_[5][(size_t) k], bound) != 0 ||
          known_x(E_[6][(size_t) k], bound) != 0 ||
          known_x(W_[2][(size_t) k], bound) != 0)
        return false;
      const int s1_taps[3] = {(k + 6) & 31, (k + 11) & 31, (k + 25) & 31};
      for (int kb : s1_taps)
        if (known_x(E_[5][(size_t) kb], bound) != 0) return false;
      if (lits) {
        append_x_lits_helper(E_[5][(size_t) k], val_, stamp_, nvars_, bound, *lits);
        append_x_lits_helper(E_[6][(size_t) k], val_, stamp_, nvars_, bound, *lits);
        append_x_lits_helper(W_[2][(size_t) k], val_, stamp_, nvars_, bound, *lits);
        for (int kb : s1_taps)
          append_x_lits_helper(E_[5][(size_t) kb], val_, stamp_, nvars_, bound, *lits);
      }
    }
  }
  return true;
}

bool R40ConeProp::prereq_gen_r16_a12_prefix(int max_bit, uint32_t bound,
                                           std::vector<int> *lits) const {
  if (max_bit < 0) return true;
  if (max_bit >= 32) return false;
  for (int k = 0; k <= max_bit; ++k) {
    if (!cfg_.has_s17_closure) {
      if (known_x(A_[5][(size_t) k], bound) != 0 || known_x(E_[5][(size_t) k], bound) != 0)
        return false;
      if (lits) {
        append_x_lits_helper(A_[5][(size_t) k], val_, stamp_, nvars_, bound, *lits);
        append_x_lits_helper(E_[5][(size_t) k], val_, stamp_, nvars_, bound, *lits);
      }
    }
    const int s0_taps[3] = {(k + 2) & 31, (k + 13) & 31, (k + 22) & 31};
    for (int kb : s0_taps) {
      if (known_x(A_[4][(size_t) kb], bound) != 0) return false;
      if (lits) append_x_lits_helper(A_[4][(size_t) kb], val_, stamp_, nvars_, bound, *lits);
    }
    if (known_x(A_[4][(size_t) k], bound) != 0 || known_x(A_[3][(size_t) k], bound) != 0 ||
        known_x(A_[2][(size_t) k], bound) != 0 || known_x(A_[1][(size_t) k], bound) != 0)
      return false;
    if (lits) {
      append_x_lits_helper(A_[4][(size_t) k], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(A_[3][(size_t) k], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(A_[2][(size_t) k], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(A_[1][(size_t) k], val_, stamp_, nvars_, bound, *lits);
    }
  }
  return true;
}

bool R40ConeProp::prereq_gen_r16_e12_prefix(int max_bit, uint32_t bound,
                                           std::vector<int> *lits) const {
  if (max_bit < 0) return true;
  if (max_bit >= 32) return false;
  for (int k = 0; k <= max_bit; ++k) {
    if (!cfg_.has_s17_closure) {
      if (known_x(E_[5][(size_t) k], bound) != 0) return false;
      if (lits) append_x_lits_helper(E_[5][(size_t) k], val_, stamp_, nvars_, bound, *lits);
    }
    if (!cfg_.has_dw16_zero || k == 31) {
      if (!W_[1][(size_t) k].valid() || known_x(W_[1][(size_t) k], bound) != 0) return false;
      if (lits) append_x_lits_helper(W_[1][(size_t) k], val_, stamp_, nvars_, bound, *lits);
    }
    const int s1_taps[3] = {(k + 6) & 31, (k + 11) & 31, (k + 25) & 31};
    for (int kb : s1_taps) {
      if (known_x(E_[4][(size_t) kb], bound) != 0) return false;
      if (lits) append_x_lits_helper(E_[4][(size_t) kb], val_, stamp_, nvars_, bound, *lits);
    }
    if (known_x(A_[1][(size_t) k], bound) != 0 || known_x(E_[4][(size_t) k], bound) != 0 ||
        known_x(E_[3][(size_t) k], bound) != 0 || known_x(E_[2][(size_t) k], bound) != 0 ||
        known_x(E_[1][(size_t) k], bound) != 0)
      return false;
    if (lits) {
      append_x_lits_helper(A_[1][(size_t) k], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(E_[4][(size_t) k], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(E_[3][(size_t) k], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(E_[2][(size_t) k], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(E_[1][(size_t) k], val_, stamp_, nvars_, bound, *lits);
    }
  }
  return true;
}

bool R40ConeProp::prereq_gen_r15_a11_prefix(int max_bit, uint32_t bound,
                                           std::vector<int> *lits) const {
  if (max_bit < 0) return true;
  if (max_bit >= 32) return false;
  for (int k = 0; k <= max_bit; ++k) {
    const int s0_taps[3] = {(k + 2) & 31, (k + 13) & 31, (k + 22) & 31};
    for (int kb : s0_taps) {
      if (known_x(A_[3][(size_t) kb], bound) != 0) return false;
      if (lits) append_x_lits_helper(A_[3][(size_t) kb], val_, stamp_, nvars_, bound, *lits);
    }
    if (known_x(A_[4][(size_t) k], bound) != 0 || known_x(E_[4][(size_t) k], bound) != 0 ||
        known_x(A_[3][(size_t) k], bound) != 0 || known_x(A_[2][(size_t) k], bound) != 0 ||
        known_x(A_[1][(size_t) k], bound) != 0 || known_x(A_[0][(size_t) k], bound) != 0)
      return false;
    if (lits) {
      append_x_lits_helper(A_[4][(size_t) k], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(E_[4][(size_t) k], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(A_[3][(size_t) k], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(A_[2][(size_t) k], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(A_[1][(size_t) k], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(A_[0][(size_t) k], val_, stamp_, nvars_, bound, *lits);
    }
  }
  return true;
}

bool R40ConeProp::prereq_gen_r15_e11_prefix(int max_bit, uint32_t bound,
                                           std::vector<int> *lits) const {
  if (max_bit < 0) return true;
  if (max_bit >= 32) return false;
  for (int k = 0; k <= max_bit; ++k) {
    if (!cfg_.has_dw15_zero || k > 12) {
      if (!W_[0][(size_t) k].valid() || known_x(W_[0][(size_t) k], bound) != 0) return false;
      if (lits) append_x_lits_helper(W_[0][(size_t) k], val_, stamp_, nvars_, bound, *lits);
    }
    const int s1_taps[3] = {(k + 6) & 31, (k + 11) & 31, (k + 25) & 31};
    for (int kb : s1_taps) {
      if (known_x(E_[3][(size_t) kb], bound) != 0) return false;
      if (lits) append_x_lits_helper(E_[3][(size_t) kb], val_, stamp_, nvars_, bound, *lits);
    }
    if (known_x(E_[4][(size_t) k], bound) != 0 || known_x(A_[0][(size_t) k], bound) != 0 ||
        known_x(E_[3][(size_t) k], bound) != 0 || known_x(E_[2][(size_t) k], bound) != 0 ||
        known_x(E_[1][(size_t) k], bound) != 0 || known_x(E_[0][(size_t) k], bound) != 0)
      return false;
    if (lits) {
      append_x_lits_helper(E_[4][(size_t) k], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(A_[0][(size_t) k], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(E_[3][(size_t) k], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(E_[2][(size_t) k], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(E_[1][(size_t) k], val_, stamp_, nvars_, bound, *lits);
      append_x_lits_helper(E_[0][(size_t) k], val_, stamp_, nvars_, bound, *lits);
    }
  }
  return true;
}

uint32_t R40ConeProp::push_desc(uint8_t rule, uint8_t bit) {
  const uint32_t tag = (uint32_t) pending_descs_.size();
  pending_descs_.push_back(ReasonDesc{rule, bit});
  return tag;
}

void R40ConeProp::emit_direct_conflict(uint8_t rule, uint8_t bit,
                                       const std::vector<int> &raw_true_lits,
                                       std::vector<R3PropEvent> &out) {
  std::vector<int> tl = raw_true_lits;
  sort_dedup_ints(tl);
  // Remove any contradictory duplicate? Impossible since all are on the trail.
  R3PropEvent ev;
  ev.is_conflict = true;
  ev.clause.reserve(tl.size());
  for (int l : tl) ev.clause.push_back(-l);
  if (!ev.clause.empty()) {
    size_t best = 0;
    for (size_t i = 1; i < ev.clause.size(); ++i) {
      if (stamp_[(size_t) lit_var(ev.clause[i])] > stamp_[(size_t) lit_var(ev.clause[best])])
        best = i;
    }
    ev.lit = ev.clause[best];
  }
  ev.tag = push_desc(rule, bit);
  if (rule == RK_DUAL_MAJ || rule == RK_DUAL_CH) stats_.dual_confl++;
  else if (rule == RK_MOD_SIGMA) stats_.mod_sigma_confl++;
  else stats_.cone_confl++;
  stats_.reasons_built++;
  stats_.reason_lits += ev.clause.size();
  out.push_back(std::move(ev));
}

void R40ConeProp::emit_cb_mask(const ConeBit &cb, Mask allowed, uint8_t rule, uint8_t bit,
                               std::vector<R3PropEvent> &out) {
  const Mask cur = pair_mask_of(cb, UINT32_MAX);
  const Mask nm = (Mask) (cur & allowed);
  if (nm == cur) return;
  if (!nm) {
    // Conflict: explain_rule(target=0) builds exact falsified clause.
    std::vector<int> tl;
    if (!explain_rule(ReasonDesc{rule, bit}, 0, UINT32_MAX, tl))
      r3_die("R40ConeProp: conflict failed to reproduce");
    emit_direct_conflict(rule, bit, tl, out);
    return;
  }
  auto bump_stat = [&]() {
    if (rule == RK_GATE1_CH15 || rule == RK_GEN_GATE1_CH15) stats_.gate1_props++;
    else if (rule == RK_GATE2_EQ || rule == RK_GATE2_MAJ17 || rule == RK_GEN_A13_B) stats_.gate2_props++;
    else if (rule == RK_GATE3_MAJ14) stats_.gate3_props++;
    else if (rule == RK_DUAL_MAJ || rule == RK_DUAL_CH) stats_.dual_props++;
    else if (rule == RK_MOD_SIGMA) stats_.mod_sigma_props++;
    else if (rule >= RK_GEN_A13_Z && rule <= RK_GEN_E11_PAR) { stats_.gen_cone_props++; stats_.cone_props++; }
    else stats_.cone_props++;
  };
  auto emit_var_role = [&](int v, int role) {
    if (v <= 0 || v > nvars_ || val_[(size_t) v] != 0) return;
    int lit = 0;
    if (!(nm & ROLE_MASK[role][0])) lit = v;
    else if (!(nm & ROLE_MASK[role][1])) lit = -v;
    if (!lit) return;
    R3PropEvent ev;
    ev.is_conflict = false;
    ev.lit = lit;
    ev.tag = push_desc(rule, bit);
    out.push_back(std::move(ev));
    bump_stat();
  };
  if (cb.is_vx) {
    emit_var_role(cb.f, 0);
    emit_var_role(cb.d, 2);
  } else {
    emit_var_role(cb.f, 0);
    emit_var_role(cb.g, 1);
    emit_var_role(cb.d, 2);
  }
}

void R40ConeProp::emit_cb_x(const ConeBit &cb, int want, uint8_t rule, uint8_t bit,
                            std::vector<R3PropEvent> &out) {
  emit_cb_mask(cb, want ? 0x6u : 0x9u, rule, bit, out);
}

void R40ConeProp::emit_cb_v(const ConeBit &cb, int want, uint8_t rule, uint8_t bit,
                            std::vector<R3PropEvent> &out) {
  emit_cb_mask(cb, want ? 0xAu : 0x5u, rule, bit, out);
}

// ============================================================================
// Exact 32-bit Modular Carry-DP for DUAL_R_{17+sh} (with ~6 KiB L1 LUTs)
// ============================================================================
namespace {

struct DualTables {
  uint8_t maj_dmask[4][16][16]{};
  uint8_t ch_dmask[4][16][16]{};
  uint8_t vx_dmask[16]{};
  uint8_t maj_next[2][8][8][8]{};
  uint8_t ch_next[8][8][8][8]{};

  DualTables() {
    for (int m = 0; m < 16; ++m) {
      uint8_t d = 0;
      for (int v = 0; v <= 1; ++v)
        for (int x = 0; x <= 1; ++x)
          if (mask_allows_vx((Mask) m, v, x)) d |= (uint8_t) (1u << (((v ^ x) - v) + 1));
      vx_dmask[m] = d;
    }
    for (int f16 = 0; f16 < 4; ++f16) {
      for (int m15 = 0; m15 < 16; ++m15) {
        for (int m14 = 0; m14 < 16; ++m14) {
          uint8_t mj = 0, ch = 0;
          for (int b16 = 0; b16 <= 1; ++b16) {
            if (!((f16 >> b16) & 1)) continue;
            for (int v15 = 0; v15 <= 1; ++v15)
              for (int x15 = 0; x15 <= 1; ++x15) {
                if (!mask_allows_vx((Mask) m15, v15, x15)) continue;
                for (int v14 = 0; v14 <= 1; ++v14)
                  for (int x14 = 0; x14 <= 1; ++x14) {
                    if (!mask_allows_vx((Mask) m14, v14, x14)) continue;
                    mj |= (uint8_t) (1u << (maj_bit(b16, v15 ^ x15, v14 ^ x14) - maj_bit(b16, v15, v14) + 1));
                    ch |= (uint8_t) (1u << (ch_bit(b16, v15 ^ x15, v14 ^ x14) - ch_bit(b16, v15, v14) + 1));
                  }
              }
          }
          maj_dmask[f16][m15][m14] = mj;
          ch_dmask[f16][m15][m14] = ch;
        }
      }
    }
    for (int nk = 0; nk <= 1; ++nk) {
      for (int ci = 0; ci < 8; ++ci) {
        const int c = ci - 4;
        for (int mj = 0; mj < 8; ++mj) {
          for (int da = 0; da < 8; ++da) {
            uint8_t nf = 0;
            for (int jm = 0; jm < 3; ++jm) {
              if (!((mj >> jm) & 1)) continue;
              for (int ja = 0; ja < 3; ++ja) {
                if (!((da >> ja) & 1)) continue;
                const int tot = c + (jm - 1) + nk - (ja - 1);
                if ((tot & 1) == 0) {
                  const int nc = tot >> 1;
                  if (nc >= -4 && nc <= 3) nf |= (uint8_t) (1u << (nc + 4));
                }
              }
            }
            maj_next[nk][ci][mj][da] = nf;
          }
        }
      }
    }
    for (int ci = 0; ci < 8; ++ci) {
      const int c = ci - 4;
      for (int chm = 0; chm < 8; ++chm) {
        for (int da = 0; da < 8; ++da) {
          for (int de = 0; de < 8; ++de) {
            uint8_t nf = 0;
            for (int jc = 0; jc < 3; ++jc) {
              if (!((chm >> jc) & 1)) continue;
              for (int ja = 0; ja < 3; ++ja) {
                if (!((da >> ja) & 1)) continue;
                for (int je = 0; je < 3; ++je) {
                  if (!((de >> je) & 1)) continue;
                  const int tot = c + (jc - 1) + (ja - 1) + (je - 1);
                  if ((tot & 1) == 0) {
                    const int nc = tot >> 1;
                    if (nc >= -4 && nc <= 3) nf |= (uint8_t) (1u << (nc + 4));
                  }
                }
              }
            }
            ch_next[ci][chm][da][de] = nf;
          }
        }
      }
    }
  }
};

inline const DualTables &dual_tables() {
  static const DualTables T;
  return T;
}

inline bool has_both_parities(uint8_t dm) {
  return (dm & 2u) != 0u && (dm & 5u) != 0u;
}

inline uint8_t f16_of_mask(Mask m) {
  return (uint8_t) (((m & 0x5u) ? 1 : 0) | ((m & 0xAu) ? 2 : 0));
}

inline uint8_t dual_maj_step_mask(const DualTables &T, int nk, uint8_t fm, uint8_t mj, uint8_t da) {
  if (!mj || !da) return 0u;
  uint8_t nf = 0u;
  while (fm) {
    const int ci = __builtin_ctz((unsigned) fm);
    fm &= (uint8_t) (fm - 1u);
    nf |= T.maj_next[nk][ci][mj][da];
  }
  return nf;
}

inline uint8_t dual_ch_step_mask(const DualTables &T, uint8_t fm, uint8_t chm, uint8_t da, uint8_t de) {
  if (!chm || !da || !de) return 0u;
  uint8_t nf = 0u;
  while (fm) {
    const int ci = __builtin_ctz((unsigned) fm);
    fm &= (uint8_t) (fm - 1u);
    nf |= T.ch_next[ci][chm][da][de];
  }
  return nf;
}

} // namespace

// Equation A: dMaj(A16, A15, A14) + ndk - dA13 == 0 (mod 2^32)
//   s_j in [-2..+3], reachable carries c_j in [-2..+2], stored in 8-bit mask
//   with offset +4 (bit c+4 represents carry c in [-4..+3]).
bool R40ConeProp::dual_maj_filter(const Mask mA16[32], const Mask mA15[32], const Mask mA14[32],
                                  const Mask mA13[32], uint32_t ndk,
                                  Mask outA16[32], Mask outA15[32], Mask outA14[32], Mask outA13[32]) {
  const DualTables &T = dual_tables();
  uint8_t dm_maj[32] = {};
  uint8_t dm_a13[32] = {};
  uint8_t F[33] = {};
  F[0] = (uint8_t) (1u << 4); // carry 0

  for (int j = 0; j < 32; ++j) {
    const uint8_t f16 = f16_of_mask(mA16[j]);
    const uint8_t mj = T.maj_dmask[f16][mA15[j] & 15u][mA14[j] & 15u];
    const uint8_t da = T.vx_dmask[mA13[j] & 15u];
    dm_maj[j] = mj;
    dm_a13[j] = da;
    const uint8_t nf = dual_maj_step_mask(T, (int) ((ndk >> j) & 1u), F[j], mj, da);
    if (!nf) return false;
    F[j + 1] = nf;
  }

  uint8_t B = F[32];
  for (int j = 31; j >= 0; --j) {
    // Exact O(1) parity-completion backward skip: if B == F[j+1] and both operand
    // delta masks contain an even and an odd digit, every c in F[j] and every digit
    // in dm_maj[j], dm_a13[j] has an even-sum completion into F[j+1] == B.
    if (B == F[j + 1] && has_both_parities(dm_maj[j]) && has_both_parities(dm_a13[j])) {
      B = F[j];
      outA16[j] = mA16[j];
      outA15[j] = mA15[j];
      outA14[j] = mA14[j];
      outA13[j] = mA13[j];
      continue;
    }
    const int nk = (int) ((ndk >> j) & 1u);
    uint8_t nb = 0, need_mj = 0, need_da = 0;
    uint8_t fm = F[j];
    while (fm) {
      const int ci = __builtin_ctz((unsigned) fm);
      fm &= (uint8_t) (fm - 1u);
      const int c = ci - 4;
      uint8_t mm = dm_maj[j];
      while (mm) {
        const int jm = __builtin_ctz((unsigned) mm);
        mm &= (uint8_t) (mm - 1u);
        uint8_t dm = dm_a13[j];
        while (dm) {
          const int ja = __builtin_ctz((unsigned) dm);
          dm &= (uint8_t) (dm - 1u);
          const int tot = c + (jm - 1) + nk - (ja - 1);
          if ((tot & 1) == 0) {
            const int nc = tot >> 1;
            if (nc >= -4 && nc <= 3 && ((B >> (nc + 4)) & 1u)) {
              nb |= (uint8_t) (1u << ci);
              need_mj |= (uint8_t) (1u << jm);
              need_da |= (uint8_t) (1u << ja);
            }
          }
        }
      }
    }
    if (!nb) return false;
    B = nb;
    if (need_mj == dm_maj[j]) {
      outA16[j] = mA16[j];
      outA15[j] = mA15[j];
      outA14[j] = mA14[j];
    } else {
      Mask n16 = 0, n15 = 0, n14 = 0;
      for (int a16 = 0; a16 <= 1; ++a16) {
        if (!mask_allows_bit(mA16[j], 0, a16)) continue;
        for (int a15 = 0; a15 <= 1; ++a15) {
          for (int x15 = 0; x15 <= 1; ++x15) {
            if (!mask_allows_vx(mA15[j], a15, x15)) continue;
            for (int a14 = 0; a14 <= 1; ++a14) {
              for (int x14 = 0; x14 <= 1; ++x14) {
                if (!mask_allows_vx(mA14[j], a14, x14)) continue;
                const int d = maj_bit(a16, a15 ^ x15, a14 ^ x14) - maj_bit(a16, a15, a14);
                if ((need_mj >> (d + 1)) & 1u) {
                  n16 |= (Mask) (mA16[j] & ROLE_MASK[0][a16]);
                  n15 |= vx_singleton(a15, x15);
                  n14 |= vx_singleton(a14, x14);
                }
              }
            }
          }
        }
      }
      outA16[j] = (Mask) (mA16[j] & n16);
      outA15[j] = (Mask) (mA15[j] & n15);
      outA14[j] = (Mask) (mA14[j] & n14);
    }
    if (need_da == dm_a13[j]) {
      outA13[j] = mA13[j];
    } else {
      Mask n13 = 0;
      for (int a13 = 0; a13 <= 1; ++a13) {
        for (int x13 = 0; x13 <= 1; ++x13) {
          if (!mask_allows_vx(mA13[j], a13, x13)) continue;
          const int d = (a13 ^ x13) - a13;
          if ((need_da >> (d + 1)) & 1u) n13 |= vx_singleton(a13, x13);
        }
      }
      outA13[j] = (Mask) (mA13[j] & n13);
    }
  }
  return true;
}

// Equation B: dA13 + dE13 + dCh(E16, E15, E14) == 0 (mod 2^32)
bool R40ConeProp::dual_ch_filter(const Mask mE16[32], const Mask mE15[32], const Mask mE14[32],
                                 const Mask mA13[32], const Mask mE13[32],
                                 Mask outE16[32], Mask outE15[32], Mask outE14[32],
                                 Mask outA13[32], Mask outE13[32]) {
  const DualTables &T = dual_tables();
  uint8_t dm_ch[32] = {}, dm_a[32] = {}, dm_e[32] = {};
  uint8_t F[33] = {};
  F[0] = (uint8_t) (1u << 4);

  for (int j = 0; j < 32; ++j) {
    const uint8_t f16 = f16_of_mask(mE16[j]);
    const uint8_t chm = T.ch_dmask[f16][mE15[j] & 15u][mE14[j] & 15u];
    const uint8_t da = T.vx_dmask[mA13[j] & 15u];
    const uint8_t de = T.vx_dmask[mE13[j] & 15u];
    dm_ch[j] = chm;
    dm_a[j] = da;
    dm_e[j] = de;
    const uint8_t nf = dual_ch_step_mask(T, F[j], chm, da, de);
    if (!nf) return false;
    F[j + 1] = nf;
  }

  uint8_t B = F[32];
  for (int j = 31; j >= 0; --j) {
    // Exact O(1) parity-completion backward skip: if B == F[j+1] and >=2 of the 3
    // operand delta masks cover both parities, fixing c and any one digit still leaves
    // an even-sum completion into F[j+1] == B.
    const int n_both = (int) has_both_parities(dm_ch[j]) +
                       (int) has_both_parities(dm_a[j]) +
                       (int) has_both_parities(dm_e[j]);
    if (B == F[j + 1] && n_both >= 2) {
      B = F[j];
      outE16[j] = mE16[j];
      outE15[j] = mE15[j];
      outE14[j] = mE14[j];
      outA13[j] = mA13[j];
      outE13[j] = mE13[j];
      continue;
    }
    uint8_t nb = 0, need_ch = 0, need_a = 0, need_e = 0;
    uint8_t fm = F[j];
    while (fm) {
      const int ci = __builtin_ctz((unsigned) fm);
      fm &= (uint8_t) (fm - 1u);
      const int c = ci - 4;
      uint8_t cm = dm_ch[j];
      while (cm) {
        const int jc = __builtin_ctz((unsigned) cm);
        cm &= (uint8_t) (cm - 1u);
        uint8_t am = dm_a[j];
        while (am) {
          const int ja = __builtin_ctz((unsigned) am);
          am &= (uint8_t) (am - 1u);
          uint8_t em = dm_e[j];
          while (em) {
            const int je = __builtin_ctz((unsigned) em);
            em &= (uint8_t) (em - 1u);
            const int tot = c + (jc - 1) + (ja - 1) + (je - 1);
            if ((tot & 1) == 0) {
              const int nc = tot >> 1;
              if (nc >= -4 && nc <= 3 && ((B >> (nc + 4)) & 1u)) {
                nb |= (uint8_t) (1u << ci);
                need_ch |= (uint8_t) (1u << jc);
                need_a |= (uint8_t) (1u << ja);
                need_e |= (uint8_t) (1u << je);
              }
            }
          }
        }
      }
    }
    if (!nb) return false;
    B = nb;
    if (need_ch == dm_ch[j]) {
      outE16[j] = mE16[j];
      outE15[j] = mE15[j];
      outE14[j] = mE14[j];
    } else {
      Mask n16 = 0, n15 = 0, n14 = 0;
      for (int e16 = 0; e16 <= 1; ++e16) {
        if (!mask_allows_bit(mE16[j], 0, e16)) continue;
        for (int e15 = 0; e15 <= 1; ++e15) {
          for (int x15 = 0; x15 <= 1; ++x15) {
            if (!mask_allows_vx(mE15[j], e15, x15)) continue;
            for (int e14 = 0; e14 <= 1; ++e14) {
              for (int x14 = 0; x14 <= 1; ++x14) {
                if (!mask_allows_vx(mE14[j], e14, x14)) continue;
                const int d = ch_bit(e16, e15 ^ x15, e14 ^ x14) - ch_bit(e16, e15, e14);
                if ((need_ch >> (d + 1)) & 1u) {
                  n16 |= (Mask) (mE16[j] & ROLE_MASK[0][e16]);
                  n15 |= vx_singleton(e15, x15);
                  n14 |= vx_singleton(e14, x14);
                }
              }
            }
          }
        }
      }
      outE16[j] = (Mask) (mE16[j] & n16);
      outE15[j] = (Mask) (mE15[j] & n15);
      outE14[j] = (Mask) (mE14[j] & n14);
    }
    auto filter_word = [](Mask cur, uint8_t need_d, uint8_t have_d) -> Mask {
      if (need_d == have_d) return cur;
      Mask out = 0;
      for (int v = 0; v <= 1; ++v) {
        for (int x = 0; x <= 1; ++x) {
          if (!mask_allows_vx(cur, v, x)) continue;
          const int d = (v ^ x) - v;
          if ((need_d >> (d + 1)) & 1u) out |= vx_singleton(v, x);
        }
      }
      return (Mask) (cur & out);
    };
    outA13[j] = filter_word(mA13[j], need_a, dm_a[j]);
    outE13[j] = filter_word(mE13[j], need_e, dm_e[j]);
  }
  return true;
}

bool R40ConeProp::run_cone_rules(std::vector<R3PropEvent> &out) {
  if (cfg_.b != 31 || !cfg_.r1_s17_zero) return false;
  const size_t before = out.size();

  // 1. xA[13+sh][0..5] = 0
  if (prereq_r17(5, UINT32_MAX, nullptr)) {
    for (int j = 0; j <= 5; ++j) {
      emit_cb_x(A_[2][(size_t) j], 0, RK_A13_Z, (uint8_t) j, out);
      if (!out.empty() && out.back().is_conflict) return true;
    }
  }
  // 2. xE[13+sh][0..5] = 0
  for (int j = 0; j <= 5; ++j) {
    bool ok = (known_x(A_[2][(size_t) j], UINT32_MAX) == 0);
    for (int k = 0; ok && k <= j; ++k) {
      if (known_x(A_[2][(size_t) k], UINT32_MAX) != 0 ||
          known_x(E_[4][(size_t) k], UINT32_MAX) != 0 ||
          known_x(E_[3][(size_t) k], UINT32_MAX) != 0)
        ok = false;
      if (ok && !cfg_.has_s17_closure) {
        if (known_x(E_[5][(size_t) k], UINT32_MAX) != 0 ||
            known_x(E_[6][(size_t) k], UINT32_MAX) != 0 ||
            known_x(W_[2][(size_t) k], UINT32_MAX) != 0) {
          ok = false;
        } else {
          const int s1_taps[3] = {(k + 6) & 31, (k + 11) & 31, (k + 25) & 31};
          for (int kb : s1_taps)
            if (known_x(E_[5][(size_t) kb], UINT32_MAX) != 0) { ok = false; break; }
        }
      }
    }
    if (ok) {
      emit_cb_x(E_[2][(size_t) j], 0, RK_E13_Z, (uint8_t) j, out);
      if (!out.empty() && out.back().is_conflict) return true;
    }
  }
  // 3. xA[12+sh][0..5] = 0
  if (prereq_r16_a12(5, UINT32_MAX, nullptr)) {
    for (int j = 0; j <= 5; ++j) {
      emit_cb_x(A_[1][(size_t) j], 0, RK_A12_Z, (uint8_t) j, out);
      if (!out.empty() && out.back().is_conflict) return true;
    }
  }
  // 4. xE[12+sh][0..1] = 0 and xE[12+sh][2] = 1 (NEVER xE[12+sh][3]=1! Guarded on xE[15+sh][6]=0!)
  if (prereq_r16_e12(UINT32_MAX, nullptr)) {
    emit_cb_x(E_[1][0], 0, RK_E12_Z, 0, out);
    if (!out.empty() && out.back().is_conflict) return true;
    emit_cb_x(E_[1][1], 0, RK_E12_Z, 1, out);
    if (!out.empty() && out.back().is_conflict) return true;
    emit_cb_x(E_[1][2], 1, RK_E12_O2, 2, out);
    if (!out.empty() && out.back().is_conflict) return true;
  }
  // 5. xA[11+sh][0..2] = 0 and xA[11+sh][3] = 1
  if (prereq_r15_a11(UINT32_MAX, nullptr)) {
    for (int j = 0; j <= 2; ++j) {
      emit_cb_x(A_[0][(size_t) j], 0, RK_A11_Z, (uint8_t) j, out);
      if (!out.empty() && out.back().is_conflict) return true;
    }
    emit_cb_x(A_[0][3], 1, RK_A11_O3, 3, out);
    if (!out.empty() && out.back().is_conflict) return true;
  }
  // 6. xE[11+sh][0..1] = 0 and Gate 1 (r=15+sh Ch absorption): xE[11+sh][2] == ~vE[14+sh][2]
  if (prereq_r15_e11(UINT32_MAX, nullptr)) {
    emit_cb_x(E_[0][0], 0, RK_E11_Z, 0, out);
    if (!out.empty() && out.back().is_conflict) return true;
    emit_cb_x(E_[0][1], 0, RK_E11_Z, 1, out);
    if (!out.empty() && out.back().is_conflict) return true;

    const int ve14_2 = known_v(E_[3][2], UINT32_MAX);
    const int xe11_2 = known_x(E_[0][2], UINT32_MAX);
    if (ve14_2 >= 0 && xe11_2 >= 0) {
      if (xe11_2 != (ve14_2 ^ 1)) {
        std::vector<int> tl;
        prereq_r15_e11(UINT32_MAX, &tl);
        append_v_lits_helper(E_[3][2], val_, stamp_, nvars_, UINT32_MAX, tl);
        append_x_lits_helper(E_[0][2], val_, stamp_, nvars_, UINT32_MAX, tl);
        emit_direct_conflict(RK_GATE1_CH15, 2, tl, out);
        return true;
      }
    } else if (ve14_2 >= 0) {
      emit_cb_x(E_[0][2], ve14_2 ^ 1, RK_GATE1_CH15, 2, out);
      if (!out.empty() && out.back().is_conflict) return true;
    } else if (xe11_2 >= 0) {
      emit_cb_v(E_[3][2], xe11_2 ^ 1, RK_GATE1_CH15, 2, out);
      if (!out.empty() && out.back().is_conflict) return true;
    }
  }
  // 7. Gate 2 (r=17+sh Maj17 at bit 6):
  //      xA[13+sh][6] == xE[13+sh][6] == vA[16+sh][6] ^ vA[15+sh][6]
  if (prereq_r17_maj_bit6(UINT32_MAX, nullptr)) {
    const int xa13 = known_x(A_[2][6], UINT32_MAX);
    const int xe13 = known_x(E_[2][6], UINT32_MAX);
    const int va16 = known_v(A_[5][6], UINT32_MAX);
    const int va15 = known_v(A_[4][6], UINT32_MAX);
    if (xa13 >= 0 && xe13 >= 0 && xa13 != xe13) {
      std::vector<int> tl;
      prereq_r17_maj_bit6(UINT32_MAX, &tl);
      append_x_lits_helper(A_[2][6], val_, stamp_, nvars_, UINT32_MAX, tl);
      append_x_lits_helper(E_[2][6], val_, stamp_, nvars_, UINT32_MAX, tl);
      emit_direct_conflict(RK_GATE2_EQ, 6, tl, out);
      return true;
    }
    if (xa13 >= 0 && xe13 < 0) emit_cb_x(E_[2][6], xa13, RK_GATE2_EQ, 6, out);
    else if (xe13 >= 0 && xa13 < 0) emit_cb_x(A_[2][6], xe13, RK_GATE2_EQ, 6, out);
    if (!out.empty() && out.back().is_conflict) return true;

    if (A_[5][6].valid() && A_[4][6].valid()) {
      const int xk = (xa13 >= 0) ? xa13 : xe13;
      const int nknown = (xk >= 0) + (va16 >= 0) + (va15 >= 0);
      if (nknown == 3) {
        if (xk != (va16 ^ va15)) {
          std::vector<int> tl;
          prereq_r17_maj_bit6(UINT32_MAX, &tl);
          append_x_lits_helper(A_[2][6], val_, stamp_, nvars_, UINT32_MAX, tl);
          append_v_lits_helper(A_[5][6], val_, stamp_, nvars_, UINT32_MAX, tl);
          append_v_lits_helper(A_[4][6], val_, stamp_, nvars_, UINT32_MAX, tl);
          emit_direct_conflict(RK_GATE2_MAJ17, 6, tl, out);
          return true;
        }
      } else if (nknown == 2) {
        if (xk < 0) {
          emit_cb_x(A_[2][6], va16 ^ va15, RK_GATE2_MAJ17, 6, out);
          if (!out.empty() && out.back().is_conflict) return true;
          emit_cb_x(E_[2][6], va16 ^ va15, RK_GATE2_MAJ17, 6, out);
        } else if (va16 < 0) {
          emit_cb_v(A_[5][6], xk ^ va15, RK_GATE2_MAJ17, 6, out);
        } else {
          emit_cb_v(A_[4][6], xk ^ va16, RK_GATE2_MAJ17, 6, out);
        }
        if (!out.empty() && out.back().is_conflict) return true;
      }
    }
  }
  // 8. Gate 3 (r=14+sh Maj14 gate at bit 3 — strictly xMaj[14+sh][3], NEVER xA[10+sh][3]!):
  //      xMaj[14+sh][3] == vA[13+sh][3] ^ vA[12+sh][3]
  if (maj14_3_.valid() &&
      known_x(A_[2][3], UINT32_MAX) == 0 &&
      known_x(A_[1][3], UINT32_MAX) == 0 &&
      known_x(A_[0][3], UINT32_MAX) == 1) {
    const int xm = known_x(maj14_3_, UINT32_MAX);
    const int va13 = known_v(A_[2][3], UINT32_MAX);
    const int va12 = known_v(A_[1][3], UINT32_MAX);
    const int nknown = (xm >= 0) + (va13 >= 0) + (va12 >= 0);
    if (nknown == 3) {
      if (xm != (va13 ^ va12)) {
        std::vector<int> tl;
        append_x_lits_helper(A_[2][3], val_, stamp_, nvars_, UINT32_MAX, tl);
        append_x_lits_helper(A_[1][3], val_, stamp_, nvars_, UINT32_MAX, tl);
        append_x_lits_helper(A_[0][3], val_, stamp_, nvars_, UINT32_MAX, tl);
        append_x_lits_helper(maj14_3_, val_, stamp_, nvars_, UINT32_MAX, tl);
        append_v_lits_helper(A_[2][3], val_, stamp_, nvars_, UINT32_MAX, tl);
        append_v_lits_helper(A_[1][3], val_, stamp_, nvars_, UINT32_MAX, tl);
        emit_direct_conflict(RK_GATE3_MAJ14, 3, tl, out);
        return true;
      }
    } else if (nknown == 2) {
      if (xm < 0) emit_cb_x(maj14_3_, va13 ^ va12, RK_GATE3_MAJ14, 3, out);
      else if (va13 < 0) emit_cb_v(A_[2][3], xm ^ va12, RK_GATE3_MAJ14, 3, out);
      else emit_cb_v(A_[1][3], xm ^ va13, RK_GATE3_MAJ14, 3, out);
      if (!out.empty() && out.back().is_conflict) return true;
    }
  }
  return out.size() > before;
}

bool R40ConeProp::run_dual_rules(std::vector<R3PropEvent> &out) {
  if (!cfg_.enable_dual_r17 || !prereq_dual_closure(UINT32_MAX, nullptr)) {
    dirty_mask_ &= (uint8_t) ~(DM_DUAL_MAJ | DM_DUAL_CH);
    return false;
  }
  const size_t before = out.size();

  if (dirty_mask_ & DM_DUAL_MAJ) {
    dirty_mask_ &= (uint8_t) ~DM_DUAL_MAJ;
    stats_.dual_evals++;
    Mask mA16[32], mA15[32], mA14[32], mA13[32];
    Mask oA16[32], oA15[32], oA14[32], oA13[32];
    for (int j = 0; j < 32; ++j) {
      mA16[j] = A_[5][(size_t) j].valid() ? pair_mask_of(A_[5][(size_t) j], UINT32_MAX) : M_ALL;
      mA15[j] = pair_mask_of(A_[4][(size_t) j], UINT32_MAX);
      mA14[j] = pair_mask_of(A_[3][(size_t) j], UINT32_MAX);
      mA13[j] = pair_mask_of(A_[2][(size_t) j], UINT32_MAX);
    }
    if (!dual_maj_filter(mA16, mA15, mA14, mA13, cfg_.ndk, oA16, oA15, oA14, oA13)) {
      std::vector<int> tl;
      if (!explain_dual(/*is_ch=*/false, 0, UINT32_MAX, tl))
        r3_die("R40ConeProp: DUAL_MAJ conflict failed to reproduce");
      emit_direct_conflict(RK_DUAL_MAJ, 0, tl, out);
      return true;
    }
    for (int j = 0; j < 32; ++j) {
      if (A_[5][(size_t) j].valid() && oA16[j] != mA16[j])
        emit_cb_mask(A_[5][(size_t) j], oA16[j], RK_DUAL_MAJ, (uint8_t) j, out);
      if (oA15[j] != mA15[j])
        emit_cb_mask(A_[4][(size_t) j], oA15[j], RK_DUAL_MAJ, (uint8_t) j, out);
      if (oA14[j] != mA14[j])
        emit_cb_mask(A_[3][(size_t) j], oA14[j], RK_DUAL_MAJ, (uint8_t) j, out);
      if (oA13[j] != mA13[j])
        emit_cb_mask(A_[2][(size_t) j], oA13[j], RK_DUAL_MAJ, (uint8_t) j, out);
      if (!out.empty() && out.back().is_conflict) return true;
    }
    if (out.size() > before) return true;
  }

  if (dirty_mask_ & DM_DUAL_CH) {
    dirty_mask_ &= (uint8_t) ~DM_DUAL_CH;
    stats_.dual_evals++;
    Mask mE16[32], mE15[32], mE14[32], mA13[32], mE13[32];
    Mask oE16[32], oE15[32], oE14[32], oA13b[32], oE13[32];
    for (int j = 0; j < 32; ++j) {
      mE16[j] = E_[5][(size_t) j].valid() ? pair_mask_of(E_[5][(size_t) j], UINT32_MAX) : M_ALL;
      mE15[j] = pair_mask_of(E_[4][(size_t) j], UINT32_MAX);
      mE14[j] = pair_mask_of(E_[3][(size_t) j], UINT32_MAX);
      mA13[j] = pair_mask_of(A_[2][(size_t) j], UINT32_MAX);
      mE13[j] = pair_mask_of(E_[2][(size_t) j], UINT32_MAX);
    }
    if (!dual_ch_filter(mE16, mE15, mE14, mA13, mE13, oE16, oE15, oE14, oA13b, oE13)) {
      std::vector<int> tl;
      if (!explain_dual(/*is_ch=*/true, 0, UINT32_MAX, tl))
        r3_die("R40ConeProp: DUAL_CH conflict failed to reproduce");
      emit_direct_conflict(RK_DUAL_CH, 0, tl, out);
      return true;
    }
    for (int j = 0; j < 32; ++j) {
      if (E_[5][(size_t) j].valid() && oE16[j] != mE16[j])
        emit_cb_mask(E_[5][(size_t) j], oE16[j], RK_DUAL_CH, (uint8_t) j, out);
      if (oE15[j] != mE15[j])
        emit_cb_mask(E_[4][(size_t) j], oE15[j], RK_DUAL_CH, (uint8_t) j, out);
      if (oE14[j] != mE14[j])
        emit_cb_mask(E_[3][(size_t) j], oE14[j], RK_DUAL_CH, (uint8_t) j, out);
      if (oA13b[j] != mA13[j])
        emit_cb_mask(A_[2][(size_t) j], oA13b[j], RK_DUAL_CH, (uint8_t) j, out);
      if (oE13[j] != mE13[j])
        emit_cb_mask(E_[2][(size_t) j], oE13[j], RK_DUAL_CH, (uint8_t) j, out);
      if (!out.empty() && out.back().is_conflict) return true;
    }
  }
  return out.size() > before;
}

bool R40ConeProp::gen_cone_ready() const {
  if (cfg_.b < 0 || cfg_.b >= 31 || !cfg_.r1_s17_zero) return false;
  const int b = cfg_.b;

  // 1. Sub-b zero-prefix (RK_GEN_A13_Z)
  if (b > 0) {
    const uint32_t low_mask = (1u << b) - 1u;
    if ((cfg_.ndk & low_mask) == 0u && ((cfg_.ndk >> b) & 1u) == 1u) {
      for (int j = 0; j < b; ++j) {
        if (!cfg_.has_s17_closure) {
          if (known_x(A_[5][(size_t) j], UINT32_MAX) != 0 ||
              known_x(E_[5][(size_t) j], UINT32_MAX) != 0 ||
              known_x(A_[6][(size_t) j], UINT32_MAX) != 0 ||
              known_x(E_[6][(size_t) j], UINT32_MAX) != 0 ||
              known_x(W_[2][(size_t) j], UINT32_MAX) != 0)
            break;
          const int s0_taps[3] = {(j + 2) & 31, (j + 13) & 31, (j + 22) & 31};
          const int s1_taps[3] = {(j + 6) & 31, (j + 11) & 31, (j + 25) & 31};
          bool taps_ok = true;
          for (int kb : s0_taps)
            if (known_x(A_[5][(size_t) kb], UINT32_MAX) != 0) { taps_ok = false; break; }
          if (taps_ok) {
            for (int kb : s1_taps)
              if (known_x(E_[5][(size_t) kb], UINT32_MAX) != 0) { taps_ok = false; break; }
          }
          if (!taps_ok) break;
        }
        if (known_x(A_[4][(size_t) j], UINT32_MAX) != 0 ||
            known_x(A_[3][(size_t) j], UINT32_MAX) != 0)
          break;
        if (A_[2][(size_t) j].valid() && known_x(A_[2][(size_t) j], UINT32_MAX) != 0)
          return true;
      }
    }
  }

  // 2. Kick-bit b parity lock (RK_GEN_A13_B) — skip cheaply unless A15[b] and A14[b] are fixed.
  const int x15_b = known_x(A_[4][(size_t) b], UINT32_MAX);
  const int x14_b = known_x(A_[3][(size_t) b], UINT32_MAX);
  if (x15_b >= 0 && x14_b >= 0 && prereq_gen_r17_b_closure(b, UINT32_MAX, nullptr)) {
    const int x13_b = known_x(A_[2][(size_t) b], UINT32_MAX);
    if (x15_b == 0 && x14_b == 0) {
      if (A_[2][(size_t) b].valid() && x13_b != 1) return true;
    } else if (x15_b == 0 && x14_b == 1) {
      if (A_[5][(size_t) b].valid()) {
        const int v16 = known_v(A_[5][(size_t) b], UINT32_MAX);
        const int v15 = known_v(A_[4][(size_t) b], UINT32_MAX);
        const int nk = (x13_b >= 0) + (v16 >= 0) + (v15 >= 0);
        if ((nk == 3 && (x13_b ^ v16 ^ v15) != 1) || nk == 2) return true;
      }
    } else if (x15_b == 1 && x14_b == 0) {
      if (A_[5][(size_t) b].valid()) {
        const int v16 = known_v(A_[5][(size_t) b], UINT32_MAX);
        const int v14 = known_v(A_[3][(size_t) b], UINT32_MAX);
        const int nk = (x13_b >= 0) + (v16 >= 0) + (v14 >= 0);
        if ((nk == 3 && (x13_b ^ v16 ^ v14) != 1) || nk == 2) return true;
      }
    } else {
      const int v15 = known_v(A_[4][(size_t) b], UINT32_MAX);
      const int v14 = known_v(A_[3][(size_t) b], UINT32_MAX);
      const int nk = (x13_b >= 0) + (v15 >= 0) + (v14 >= 0);
      if ((nk == 3 && (x13_b ^ v15 ^ v14) != 0) || nk == 2) return true;
    }
  }

  // 3. E13 zero-prefix & Ch17-zero parity (RK_GEN_E13_Z / RK_GEN_E13_PAR)
  for (int j = 0; j < 32; ++j) {
    if (j > 0) {
      const int k = j - 1;
      if (known_x(A_[2][(size_t) k], UINT32_MAX) != 0 ||
          known_x(E_[4][(size_t) k], UINT32_MAX) != 0 ||
          known_x(E_[3][(size_t) k], UINT32_MAX) != 0)
        break;
    }
    if (!cfg_.has_s17_closure) {
      if (known_x(E_[5][(size_t) j], UINT32_MAX) != 0 ||
          known_x(E_[6][(size_t) j], UINT32_MAX) != 0 ||
          known_x(W_[2][(size_t) j], UINT32_MAX) != 0)
        break;
      const int s1_taps[3] = {(j + 6) & 31, (j + 11) & 31, (j + 25) & 31};
      bool taps_ok = true;
      for (int kb : s1_taps)
        if (known_x(E_[5][(size_t) kb], UINT32_MAX) != 0) { taps_ok = false; break; }
      if (!taps_ok) break;
    }
    if (known_x(E_[3][(size_t) j], UINT32_MAX) != 0 ||
        known_x(E_[4][(size_t) j], UINT32_MAX) != 0)
      break;
    const int xa13 = known_x(A_[2][(size_t) j], UINT32_MAX);
    const int xe13 = known_x(E_[2][(size_t) j], UINT32_MAX);
    if (xa13 == 0) {
      if (E_[2][(size_t) j].valid() && xe13 != 0) return true;
    } else if (xa13 == 1 && xe13 < 0) {
      if (E_[2][(size_t) j].valid()) return true;
      break;
    } else if (xa13 < 0 && xe13 >= 0) {
      if (A_[2][(size_t) j].valid()) return true;
      break;
    } else if (xa13 == 1 && xe13 == 0) {
      return true;
    } else {
      break;
    }
  }

  // 4. r=16+sh A12 prefix-parity (RK_GEN_A12_PAR)
  for (int j = 0; j < 32; ++j) {
    if (!cfg_.has_s17_closure &&
        (known_x(A_[5][(size_t) j], UINT32_MAX) != 0 ||
         known_x(E_[5][(size_t) j], UINT32_MAX) != 0))
      break;
    if (known_x(A_[4][(size_t) j], UINT32_MAX) != 0 ||
        known_x(A_[3][(size_t) j], UINT32_MAX) != 0 ||
        known_x(A_[2][(size_t) j], UINT32_MAX) != 0)
      break;
    const int t0 = known_x(A_[4][(size_t) ((j + 2) & 31)], UINT32_MAX);
    const int t1 = known_x(A_[4][(size_t) ((j + 13) & 31)], UINT32_MAX);
    const int t2 = known_x(A_[4][(size_t) ((j + 22) & 31)], UINT32_MAX);
    if (t0 < 0 || t1 < 0 || t2 < 0) break;
    const int p = t0 ^ t1 ^ t2;
    if (A_[1][(size_t) j].valid() && known_x(A_[1][(size_t) j], UINT32_MAX) != p) return true;
    // Match prereq_gen_r16_a12_prefix: advance past bit j only when all 3 taps and xA12[j] are 0.
    if ((t0 | t1 | t2) != 0 || known_x(A_[1][(size_t) j], UINT32_MAX) != 0) break;
  }

  // 5. r=16+sh E12 prefix-parity (RK_GEN_E12_PAR)
  for (int j = 0; j < 32; ++j) {
    if (!cfg_.has_s17_closure && known_x(E_[5][(size_t) j], UINT32_MAX) != 0) break;
    if (known_x(A_[1][(size_t) j], UINT32_MAX) != 0 ||
        known_x(E_[4][(size_t) j], UINT32_MAX) != 0 ||
        known_x(E_[3][(size_t) j], UINT32_MAX) != 0 ||
        known_x(E_[2][(size_t) j], UINT32_MAX) != 0)
      break;
    const int w16 = (cfg_.has_dw16_zero && j < 31) ? 0
                  : (W_[1][(size_t) j].valid() ? known_x(W_[1][(size_t) j], UINT32_MAX) : -1);
    const int t0 = known_x(E_[4][(size_t) ((j + 6) & 31)], UINT32_MAX);
    const int t1 = known_x(E_[4][(size_t) ((j + 11) & 31)], UINT32_MAX);
    const int t2 = known_x(E_[4][(size_t) ((j + 25) & 31)], UINT32_MAX);
    if (w16 < 0 || t0 < 0 || t1 < 0 || t2 < 0) break;
    const int p = w16 ^ t0 ^ t1 ^ t2;
    if (E_[1][(size_t) j].valid() && known_x(E_[1][(size_t) j], UINT32_MAX) != p) return true;
    // Soundness (P0-1): nonzero w16 or S1 taps can generate carry into bit j+1 even if p==0!
    // Advance past bit j only when w16, all 3 taps, and xE12[j] are 0 (matching prereq_gen_r16_e12_prefix).
    if ((w16 | t0 | t1 | t2) != 0 || known_x(E_[1][(size_t) j], UINT32_MAX) != 0) break;
  }

  // 6. r=15+sh A11 prefix-parity (RK_GEN_A11_PAR)
  for (int j = 0; j < 32; ++j) {
    if (known_x(A_[4][(size_t) j], UINT32_MAX) != 0 ||
        known_x(E_[4][(size_t) j], UINT32_MAX) != 0 ||
        known_x(A_[3][(size_t) j], UINT32_MAX) != 0 ||
        known_x(A_[2][(size_t) j], UINT32_MAX) != 0 ||
        known_x(A_[1][(size_t) j], UINT32_MAX) != 0)
      break;
    const int t0 = known_x(A_[3][(size_t) ((j + 2) & 31)], UINT32_MAX);
    const int t1 = known_x(A_[3][(size_t) ((j + 13) & 31)], UINT32_MAX);
    const int t2 = known_x(A_[3][(size_t) ((j + 22) & 31)], UINT32_MAX);
    if (t0 < 0 || t1 < 0 || t2 < 0) break;
    const int p = t0 ^ t1 ^ t2;
    if (A_[0][(size_t) j].valid() && known_x(A_[0][(size_t) j], UINT32_MAX) != p) return true;
    // Match prereq_gen_r15_a11_prefix: advance past bit j only when all 3 taps and xA11[j] are 0.
    if ((t0 | t1 | t2) != 0 || known_x(A_[0][(size_t) j], UINT32_MAX) != 0) break;
  }

  // 7. r=15+sh E11 prefix-parity & Gate 1 Ch15 absorption (RK_GEN_E11_PAR / RK_GEN_GATE1_CH15)
  for (int j = 0; j < 32; ++j) {
    if (known_x(E_[4][(size_t) j], UINT32_MAX) != 0 ||
        known_x(A_[0][(size_t) j], UINT32_MAX) != 0 ||
        known_x(E_[3][(size_t) j], UINT32_MAX) != 0 ||
        known_x(E_[2][(size_t) j], UINT32_MAX) != 0)
      break;
    const int w15 = (cfg_.has_dw15_zero && j <= 12) ? 0
                  : (W_[0][(size_t) j].valid() ? known_x(W_[0][(size_t) j], UINT32_MAX) : -1);
    const int t0 = known_x(E_[3][(size_t) ((j + 6) & 31)], UINT32_MAX);
    const int t1 = known_x(E_[3][(size_t) ((j + 11) & 31)], UINT32_MAX);
    const int t2 = known_x(E_[3][(size_t) ((j + 25) & 31)], UINT32_MAX);
    if (w15 < 0 || t0 < 0 || t1 < 0 || t2 < 0) break;
    const int s = w15 ^ t0 ^ t1 ^ t2;
    const int xe12 = known_x(E_[1][(size_t) j], UINT32_MAX);
    if (xe12 == 0) {
      if (E_[0][(size_t) j].valid() && known_x(E_[0][(size_t) j], UINT32_MAX) != s) return true;
      // Soundness (P0-1): nonzero w15 or S1 taps can generate carry into bit j+1 even if s==0!
      if ((w15 | t0 | t1 | t2) != 0 || known_x(E_[0][(size_t) j], UINT32_MAX) != 0) break;
    } else if (xe12 == 1) {
      const int ve14 = known_v(E_[3][(size_t) j], UINT32_MAX);
      const int xe11 = known_x(E_[0][(size_t) j], UINT32_MAX);
      if (ve14 >= 0 && xe11 >= 0) {
        if ((xe11 ^ ve14) != (s ^ 1)) return true;
      } else if (ve14 >= 0 && E_[0][(size_t) j].valid()) {
        return true;
      } else if (xe11 >= 0 && E_[3][(size_t) j].valid()) {
        return true;
      }
      break;
    } else {
      break;
    }
  }
  return false;
}

bool R40ConeProp::run_general_cone_rules(std::vector<R3PropEvent> &out) {
  if (cfg_.b < 0 || cfg_.b >= 31 || !cfg_.r1_s17_zero) return false;
  const size_t before = out.size();
  const int b = cfg_.b;

  // 1. Sub-b zero-prefix: xA[13+sh][0..j] = 0 for all j < b where xA[14..15][0..j] == 0.
  for (int j = 0; j < b; ++j) {
    if (!prereq_gen_r17_prefix(j, UINT32_MAX, nullptr)) break;
    emit_cb_x(A_[2][(size_t) j], 0, RK_GEN_A13_Z, (uint8_t) j, out);
    if (!out.empty() && out.back().is_conflict) return true;
  }

  // 2. Kick-bit b parity lock: xMaj17[b] ^ xA[13+sh][b] == 1 (all 4 (x15[b],x14[b]) cases).
  if (prereq_gen_r17_b_closure(b, UINT32_MAX, nullptr)) {
    const int x15 = known_x(A_[4][(size_t) b], UINT32_MAX);
    const int x14 = known_x(A_[3][(size_t) b], UINT32_MAX);
    const int x13 = known_x(A_[2][(size_t) b], UINT32_MAX);
    if (x15 == 0 && x14 == 0) {
      emit_cb_x(A_[2][(size_t) b], 1, RK_GEN_A13_B, (uint8_t) b, out);
      if (!out.empty() && out.back().is_conflict) return true;
    } else if (x15 == 0 && x14 == 1 && A_[5][(size_t) b].valid()) {
      const int v16 = known_v(A_[5][(size_t) b], UINT32_MAX);
      const int v15 = known_v(A_[4][(size_t) b], UINT32_MAX);
      const int nk = (x13 >= 0) + (v16 >= 0) + (v15 >= 0);
      if (nk == 3 && (x13 ^ v16 ^ v15) != 1) {
        std::vector<int> tl;
        if (!explain_rule(ReasonDesc{RK_GEN_A13_B, (uint8_t) b}, 0, UINT32_MAX, tl))
          r3_die("R40ConeProp: RK_GEN_A13_B (0,1) conflict failed to reproduce");
        emit_direct_conflict(RK_GEN_A13_B, (uint8_t) b, tl, out);
        return true;
      } else if (nk == 2) {
        if (x13 < 0) emit_cb_x(A_[2][(size_t) b], 1 ^ v16 ^ v15, RK_GEN_A13_B, (uint8_t) b, out);
        else if (v16 < 0) emit_cb_v(A_[5][(size_t) b], 1 ^ x13 ^ v15, RK_GEN_A13_B, (uint8_t) b, out);
        else emit_cb_v(A_[4][(size_t) b], 1 ^ x13 ^ v16, RK_GEN_A13_B, (uint8_t) b, out);
        if (!out.empty() && out.back().is_conflict) return true;
      }
    } else if (x15 == 1 && x14 == 0 && A_[5][(size_t) b].valid()) {
      const int v16 = known_v(A_[5][(size_t) b], UINT32_MAX);
      const int v14 = known_v(A_[3][(size_t) b], UINT32_MAX);
      const int nk = (x13 >= 0) + (v16 >= 0) + (v14 >= 0);
      if (nk == 3 && (x13 ^ v16 ^ v14) != 1) {
        std::vector<int> tl;
        if (!explain_rule(ReasonDesc{RK_GEN_A13_B, (uint8_t) b}, 0, UINT32_MAX, tl))
          r3_die("R40ConeProp: RK_GEN_A13_B (1,0) conflict failed to reproduce");
        emit_direct_conflict(RK_GEN_A13_B, (uint8_t) b, tl, out);
        return true;
      } else if (nk == 2) {
        if (x13 < 0) emit_cb_x(A_[2][(size_t) b], 1 ^ v16 ^ v14, RK_GEN_A13_B, (uint8_t) b, out);
        else if (v16 < 0) emit_cb_v(A_[5][(size_t) b], 1 ^ x13 ^ v14, RK_GEN_A13_B, (uint8_t) b, out);
        else emit_cb_v(A_[3][(size_t) b], 1 ^ x13 ^ v16, RK_GEN_A13_B, (uint8_t) b, out);
        if (!out.empty() && out.back().is_conflict) return true;
      }
    } else if (x15 == 1 && x14 == 1) {
      const int v15 = known_v(A_[4][(size_t) b], UINT32_MAX);
      const int v14 = known_v(A_[3][(size_t) b], UINT32_MAX);
      const int nk = (x13 >= 0) + (v15 >= 0) + (v14 >= 0);
      if (nk == 3 && (x13 ^ v15 ^ v14) != 0) {
        std::vector<int> tl;
        if (!explain_rule(ReasonDesc{RK_GEN_A13_B, (uint8_t) b}, 0, UINT32_MAX, tl))
          r3_die("R40ConeProp: RK_GEN_A13_B (1,1) conflict failed to reproduce");
        emit_direct_conflict(RK_GEN_A13_B, (uint8_t) b, tl, out);
        return true;
      } else if (nk == 2) {
        if (x13 < 0) emit_cb_x(A_[2][(size_t) b], v15 ^ v14, RK_GEN_A13_B, (uint8_t) b, out);
        else if (v15 < 0) emit_cb_v(A_[4][(size_t) b], x13 ^ v14, RK_GEN_A13_B, (uint8_t) b, out);
        else emit_cb_v(A_[3][(size_t) b], x13 ^ v15, RK_GEN_A13_B, (uint8_t) b, out);
        if (!out.empty() && out.back().is_conflict) return true;
      }
    }
  }

  // 3. E13 zero-prefix & Ch17-zero parity: xE[13+sh][j] = 0 (or xE[13+sh][j] == xA[13+sh][j]).
  for (int j = 0; j < 32; ++j) {
    if (!prereq_gen_e13(j, false, UINT32_MAX, nullptr)) break;
    const int xe14 = known_x(E_[3][(size_t) j], UINT32_MAX);
    const int xe15 = known_x(E_[4][(size_t) j], UINT32_MAX);
    if (xe14 != 0 || xe15 != 0) break;
    const int xa13 = known_x(A_[2][(size_t) j], UINT32_MAX);
    const int xe13 = known_x(E_[2][(size_t) j], UINT32_MAX);
    if (xa13 == 0) {
      emit_cb_x(E_[2][(size_t) j], 0, RK_GEN_E13_Z, (uint8_t) j, out);
      if (!out.empty() && out.back().is_conflict) return true;
    } else if (xa13 == 1 && xe13 < 0) {
      emit_cb_x(E_[2][(size_t) j], 1, RK_GEN_E13_PAR, (uint8_t) j, out);
      if (!out.empty() && out.back().is_conflict) return true;
      break;
    } else if (xa13 < 0 && xe13 >= 0) {
      emit_cb_x(A_[2][(size_t) j], xe13, RK_GEN_E13_PAR, (uint8_t) j, out);
      if (!out.empty() && out.back().is_conflict) return true;
      break;
    } else if (xa13 == 1 && xe13 == 0) {
      std::vector<int> tl;
      if (!explain_rule(ReasonDesc{RK_GEN_E13_PAR, (uint8_t) j}, 0, UINT32_MAX, tl))
        r3_die("R40ConeProp: RK_GEN_E13_PAR conflict failed to reproduce");
      emit_direct_conflict(RK_GEN_E13_PAR, (uint8_t) j, tl, out);
      return true;
    } else {
      break;
    }
  }

  // 4. r=16+sh A12 prefix-parity: dA[12+sh] = dS0(A[15+sh]) + dMaj(A[15..13]) + dE[16] - dA[16].
  for (int j = 0; j < 32; ++j) {
    if (!cfg_.has_s17_closure &&
        (known_x(A_[5][(size_t) j], UINT32_MAX) != 0 || known_x(E_[5][(size_t) j], UINT32_MAX) != 0))
      break;
    if (known_x(A_[4][(size_t) j], UINT32_MAX) != 0 ||
        known_x(A_[3][(size_t) j], UINT32_MAX) != 0 ||
        known_x(A_[2][(size_t) j], UINT32_MAX) != 0)
      break;
    const int t0 = known_x(A_[4][(size_t) ((j + 2) & 31)], UINT32_MAX);
    const int t1 = known_x(A_[4][(size_t) ((j + 13) & 31)], UINT32_MAX);
    const int t2 = known_x(A_[4][(size_t) ((j + 22) & 31)], UINT32_MAX);
    if (t0 < 0 || t1 < 0 || t2 < 0) break;
    const int p = t0 ^ t1 ^ t2;
    emit_cb_x(A_[1][(size_t) j], p, RK_GEN_A12_PAR, (uint8_t) j, out);
    if (!out.empty() && out.back().is_conflict) return true;
    // Match prereq_gen_r16_a12_prefix: advance past bit j only when all 3 taps and xA12[j] are 0.
    if ((t0 | t1 | t2) != 0 || known_x(A_[1][(size_t) j], UINT32_MAX) != 0) break;
  }

  // 5. r=16+sh E12 prefix-parity: dE[12] + dA[12] + dS1(E[15]) + dCh16 + dW[16] == dE[16].
  for (int j = 0; j < 32; ++j) {
    if (!cfg_.has_s17_closure && known_x(E_[5][(size_t) j], UINT32_MAX) != 0) break;
    if (known_x(A_[1][(size_t) j], UINT32_MAX) != 0 ||
        known_x(E_[4][(size_t) j], UINT32_MAX) != 0 ||
        known_x(E_[3][(size_t) j], UINT32_MAX) != 0 ||
        known_x(E_[2][(size_t) j], UINT32_MAX) != 0)
      break;
    const int w16 = (cfg_.has_dw16_zero && j < 31) ? 0
                  : (W_[1][(size_t) j].valid() ? known_x(W_[1][(size_t) j], UINT32_MAX) : -1);
    const int t0 = known_x(E_[4][(size_t) ((j + 6) & 31)], UINT32_MAX);
    const int t1 = known_x(E_[4][(size_t) ((j + 11) & 31)], UINT32_MAX);
    const int t2 = known_x(E_[4][(size_t) ((j + 25) & 31)], UINT32_MAX);
    if (w16 < 0 || t0 < 0 || t1 < 0 || t2 < 0) break;
    const int p = w16 ^ t0 ^ t1 ^ t2;
    emit_cb_x(E_[1][(size_t) j], p, RK_GEN_E12_PAR, (uint8_t) j, out);
    if (!out.empty() && out.back().is_conflict) return true;
    // Soundness (P0-1): nonzero w16 or S1 taps can generate carry into bit j+1 even if p==0!
    if ((w16 | t0 | t1 | t2) != 0 || known_x(E_[1][(size_t) j], UINT32_MAX) != 0) break;
  }

  // 6. r=15+sh A11 prefix-parity: dA[11] = dS0(A[14]) + dMaj(A[14..12]) + dE[15] - dA[15].
  for (int j = 0; j < 32; ++j) {
    if (known_x(A_[4][(size_t) j], UINT32_MAX) != 0 ||
        known_x(E_[4][(size_t) j], UINT32_MAX) != 0 ||
        known_x(A_[3][(size_t) j], UINT32_MAX) != 0 ||
        known_x(A_[2][(size_t) j], UINT32_MAX) != 0 ||
        known_x(A_[1][(size_t) j], UINT32_MAX) != 0)
      break;
    const int t0 = known_x(A_[3][(size_t) ((j + 2) & 31)], UINT32_MAX);
    const int t1 = known_x(A_[3][(size_t) ((j + 13) & 31)], UINT32_MAX);
    const int t2 = known_x(A_[3][(size_t) ((j + 22) & 31)], UINT32_MAX);
    if (t0 < 0 || t1 < 0 || t2 < 0) break;
    const int p = t0 ^ t1 ^ t2;
    emit_cb_x(A_[0][(size_t) j], p, RK_GEN_A11_PAR, (uint8_t) j, out);
    if (!out.empty() && out.back().is_conflict) return true;
    // Match prereq_gen_r15_a11_prefix: advance past bit j only when all 3 taps and xA11[j] are 0.
    if ((t0 | t1 | t2) != 0 || known_x(A_[0][(size_t) j], UINT32_MAX) != 0) break;
  }

  // 7. r=15+sh E11 prefix-parity + generalized Gate 1 Ch15 absorption.
  for (int j = 0; j < 32; ++j) {
    if (known_x(E_[4][(size_t) j], UINT32_MAX) != 0 ||
        known_x(A_[0][(size_t) j], UINT32_MAX) != 0 ||
        known_x(E_[3][(size_t) j], UINT32_MAX) != 0 ||
        known_x(E_[2][(size_t) j], UINT32_MAX) != 0)
      break;
    const int w15 = (cfg_.has_dw15_zero && j <= 12) ? 0
                  : (W_[0][(size_t) j].valid() ? known_x(W_[0][(size_t) j], UINT32_MAX) : -1);
    const int t0 = known_x(E_[3][(size_t) ((j + 6) & 31)], UINT32_MAX);
    const int t1 = known_x(E_[3][(size_t) ((j + 11) & 31)], UINT32_MAX);
    const int t2 = known_x(E_[3][(size_t) ((j + 25) & 31)], UINT32_MAX);
    if (w15 < 0 || t0 < 0 || t1 < 0 || t2 < 0) break;
    const int s = w15 ^ t0 ^ t1 ^ t2;
    const int xe12 = known_x(E_[1][(size_t) j], UINT32_MAX);
    if (xe12 == 0) {
      emit_cb_x(E_[0][(size_t) j], s, RK_GEN_E11_PAR, (uint8_t) j, out);
      if (!out.empty() && out.back().is_conflict) return true;
      // Soundness (P0-1): nonzero w15 or S1 taps can generate carry into bit j+1 even if s==0!
      if ((w15 | t0 | t1 | t2) != 0 || known_x(E_[0][(size_t) j], UINT32_MAX) != 0) break;
    } else if (xe12 == 1) {
      // xE11[j] ^ vE14[j] == (s ^ 1)
      const int ve14 = known_v(E_[3][(size_t) j], UINT32_MAX);
      const int xe11 = known_x(E_[0][(size_t) j], UINT32_MAX);
      if (ve14 >= 0 && xe11 >= 0) {
        if ((xe11 ^ ve14) != (s ^ 1)) {
          std::vector<int> tl;
          if (!explain_rule(ReasonDesc{RK_GEN_GATE1_CH15, (uint8_t) j}, 0, UINT32_MAX, tl))
            r3_die("R40ConeProp: RK_GEN_GATE1_CH15 conflict failed to reproduce");
          emit_direct_conflict(RK_GEN_GATE1_CH15, (uint8_t) j, tl, out);
          return true;
        }
      } else if (ve14 >= 0) {
        emit_cb_x(E_[0][(size_t) j], ve14 ^ s ^ 1, RK_GEN_GATE1_CH15, (uint8_t) j, out);
        if (!out.empty() && out.back().is_conflict) return true;
      } else if (xe11 >= 0) {
        emit_cb_v(E_[3][(size_t) j], xe11 ^ s ^ 1, RK_GEN_GATE1_CH15, (uint8_t) j, out);
        if (!out.empty() && out.back().is_conflict) return true;
      }
      break;
    } else {
      break;
    }
  }
  return out.size() > before;
}

uint64_t R40ConeProp::eval_mod_sigma_alive(const ModSigmaRule &r,
                                           uint32_t v_obs_m, uint32_t v_obs_v,
                                           uint32_t x_obs_m, uint32_t x_obs_v) const {
  uint64_t alive = 0u;
  uint64_t cand = r.pre_alive;
  while (cand) {
    const int L = __builtin_ctzll(cand);
    cand &= cand - 1u;
    if (((r.x_val[(size_t) L] ^ x_obs_v) & x_obs_m) != 0u) continue;
    if (((r.v_val[(size_t) L] ^ v_obs_v) & (r.v_mask[(size_t) L] & v_obs_m)) != 0u) continue;
    bool ok = true;
    for (const ModSigmaParity &p : r.parities[(size_t) L]) {
      if ((p.tap_mask & v_obs_m) == p.tap_mask) {
        if ((__builtin_popcount(p.tap_mask & v_obs_v) & 1) != (int) p.rhs) { ok = false; break; }
      }
    }
    if (ok) alive |= (1ULL << L);
  }
  return alive;
}

bool R40ConeProp::run_mod_sigma_rules(std::vector<R3PropEvent> &out) {
  if (mod_sigmas_.empty()) return false;
  const size_t before = out.size();
  for (size_t ri = 0; ri < mod_sigmas_.size(); ++ri) {
    ModSigmaRule &r = mod_sigmas_[ri];
    if (r.pre_alive == 0u) {
      R3PropEvent ev;
      ev.is_conflict = true;
      ev.clause.clear();
      ev.tag = push_desc(RK_MOD_SIGMA, (uint8_t) ri);
      stats_.mod_sigma_confl++;
      out.push_back(std::move(ev));
      return true;
    }
    if (!r.dirty) continue;
    r.dirty = false;
    stats_.mod_sigma_evals++;

    uint32_t v_obs_m = 0u, v_obs_v = 0u, x_obs_m = 0u, x_obs_v = 0u;
    for (int j = 0; j < 32; ++j) {
      const Mask m = r.W[(size_t) j].valid() ? pair_mask_of(r.W[(size_t) j], UINT32_MAX) : M_ALL;
      const uint32_t bit = 1u << j;
      if (!(m & 0xAu)) v_obs_m |= bit;
      else if (!(m & 0x5u)) { v_obs_m |= bit; v_obs_v |= bit; }
      if (!(m & 0x6u)) x_obs_m |= bit;
      else if (!(m & 0x9u)) { x_obs_m |= bit; x_obs_v |= bit; }
    }
    const uint64_t alive = eval_mod_sigma_alive(r, v_obs_m, v_obs_v, x_obs_m, x_obs_v);
    if (alive == 0u) {
      std::vector<int> tl;
      if (!explain_mod_sigma(ri, 0, UINT32_MAX, tl))
        r3_die("R40ConeProp: mod_sigma conflict failed to reproduce");
      emit_direct_conflict(RK_MOD_SIGMA, (uint8_t) ri, tl, out);
      return true;
    }

    uint32_t x_all1 = 0xFFFFFFFFu, x_all0 = 0xFFFFFFFFu;
    uint32_t vm_common = 0xFFFFFFFFu, v_all1 = 0xFFFFFFFFu, v_all0 = 0xFFFFFFFFu;
    uint32_t xs_common = 0x7FFFFFFFu, sl_all1 = 0x7FFFFFFFu, sl_all0 = 0x7FFFFFFFu;
    uint64_t scan = alive;
    while (scan) {
      const int L = __builtin_ctzll(scan);
      scan &= scan - 1u;
      x_all1 &= r.x_val[(size_t) L];
      x_all0 &= ~r.x_val[(size_t) L];
      vm_common &= r.v_mask[(size_t) L];
      v_all1 &= r.v_val[(size_t) L];
      v_all0 &= ~r.v_val[(size_t) L];
      xs_common &= r.xS_mask[(size_t) L];
      sl_all1 &= r.sL_req[(size_t) L];
      sl_all0 &= ~r.sL_req[(size_t) L];
    }
    const uint32_t x_force = (x_all1 | x_all0) & ~x_obs_m;
    uint32_t fm = x_force;
    while (fm) {
      const int j = __builtin_ctz(fm);
      fm &= fm - 1u;
      if (r.W[(size_t) j].valid()) {
        emit_cb_x(r.W[(size_t) j], (int) ((x_all1 >> j) & 1u), RK_MOD_SIGMA, (uint8_t) ri, out);
        if (!out.empty() && out.back().is_conflict) return true;
      }
    }
    const uint32_t v_force = vm_common & (v_all1 | v_all0) & ~v_obs_m;
    fm = v_force;
    while (fm) {
      const int j = __builtin_ctz(fm);
      fm &= fm - 1u;
      if (r.W[(size_t) j].valid()) {
        emit_cb_v(r.W[(size_t) j], (int) ((v_all1 >> j) & 1u), RK_MOD_SIGMA, (uint8_t) ri, out);
        if (!out.empty() && out.back().is_conflict) return true;
      }
    }
    // Linear sigma-parity unit propagation when all surviving L agree on sL[k].
    uint32_t pm = xs_common & (sl_all1 | sl_all0);
    while (pm) {
      const int k = __builtin_ctz(pm);
      pm &= pm - 1u;
      const uint32_t tm = sigma_tap_mask(r.is_s1, k);
      const uint32_t unk = tm & ~v_obs_m;
      if (unk != 0u && (unk & (unk - 1u)) == 0u) {
        const int j = __builtin_ctz(unk);
        const int kp = __builtin_popcount(tm & v_obs_m & v_obs_v) & 1;
        const int want = ((int) ((sl_all1 >> k) & 1u)) ^ kp;
        if (r.W[(size_t) j].valid()) {
          emit_cb_v(r.W[(size_t) j], want, RK_MOD_SIGMA, (uint8_t) ri, out);
          if (!out.empty() && out.back().is_conflict) return true;
        }
      }
    }
    if (out.size() > before) return true;
  }
  return out.size() > before;
}

bool R40ConeProp::explain_mod_sigma(size_t idx, int target_lit, uint32_t bound,
                                    std::vector<int> &true_lits) const {
  true_lits.clear();
  if (idx >= mod_sigmas_.size()) return false;
  const ModSigmaRule &r = mod_sigmas_[idx];
  const int tv = target_lit ? lit_var(target_lit) : 0;

  struct AssignedVar { int v; int8_t s; uint32_t st; };
  std::vector<AssignedVar> avs;
  avs.reserve(64);
  for (int j = 0; j < 32; ++j) {
    const ConeBit &cb = r.W[(size_t) j];
    if (!cb.valid()) continue;
    auto push_v = [&](int v) {
      if (v <= 0 || v == tv || v > nvars_ || !val_[(size_t) v] || stamp_[(size_t) v] >= bound)
        return;
      avs.push_back(AssignedVar{v, val_[(size_t) v], stamp_[(size_t) v]});
    };
    push_v(cb.f);
    if (!cb.is_vx) push_v(cb.g);
    push_v(cb.d);
  }
  std::sort(avs.begin(), avs.end(), [](const AssignedVar &a, const AssignedVar &b) {
    return (a.v != b.v) ? (a.v < b.v) : (a.st < b.st);
  });
  avs.erase(std::unique(avs.begin(), avs.end(),
                        [](const AssignedVar &a, const AssignedVar &b) { return a.v == b.v; }),
            avs.end());
  // Sort newest-first for greedy minimal reason extraction.
  std::sort(avs.begin(), avs.end(), [](const AssignedVar &a, const AssignedVar &b) {
    return a.st > b.st;
  });

  std::vector<uint8_t> keep(avs.size(), 1u);
  std::vector<int8_t> tmp_assign;
  auto is_dead = [&]() -> bool {
    uint32_t vm = 0u, vv = 0u, xm = 0u, xv = 0u;
    auto var_sig = [&](int v) -> int8_t {
      if (tv && v == tv) return (int8_t) -lit_sign(target_lit);
      for (size_t i = 0; i < avs.size(); ++i)
        if (keep[i] && avs[i].v == v) return avs[i].s;
      return 0;
    };
    for (int j = 0; j < 32; ++j) {
      const ConeBit &cb = r.W[(size_t) j];
      if (!cb.valid()) continue;
      Mask m = M_ALL;
      if (cb.f == -1) m &= 0x5u;
      else if (cb.f == -2) m &= 0xAu;
      else if (cb.f > 0) { const int8_t s = var_sig(cb.f); if (s) m &= ROLE_MASK[0][s > 0]; }
      if (!cb.is_vx) {
        if (cb.g == -1) m &= 0x3u;
        else if (cb.g == -2) m &= 0xCu;
        else if (cb.g > 0) { const int8_t s = var_sig(cb.g); if (s) m &= ROLE_MASK[1][s > 0]; }
      }
      if (cb.d == -1) m &= 0x9u;
      else if (cb.d == -2) m &= 0x6u;
      else if (cb.d > 0) { const int8_t s = var_sig(cb.d); if (s) m &= ROLE_MASK[2][s > 0]; }
      if (!m) return true;
      const uint32_t bit = 1u << j;
      if (!(m & 0xAu)) vm |= bit;
      else if (!(m & 0x5u)) { vm |= bit; vv |= bit; }
      if (!(m & 0x6u)) xm |= bit;
      else if (!(m & 0x9u)) { xm |= bit; xv |= bit; }
    }
    return eval_mod_sigma_alive(r, vm, vv, xm, xv) == 0u;
  };

  if (!is_dead()) return false;
  if (cfg_.minimize_reasons) {
    for (size_t i = 0; i < avs.size(); ++i) {
      keep[i] = 0u;
      if (!is_dead()) keep[i] = 1u;
    }
  }
  for (size_t i = 0; i < avs.size(); ++i) {
    if (keep[i]) true_lits.push_back(avs[i].s > 0 ? avs[i].v : -avs[i].v);
  }
  sort_dedup_ints(true_lits);
  return true;
}

bool R40ConeProp::propagate(std::vector<R3PropEvent> &out) {
  if (!active_ || dirty_mask_ == 0u) return false;
  pending_descs_.clear();
  clash_lit_ = 0;
  if ((dirty_mask_ & DM_CONE) && cfg_.b >= 0 && cfg_.b < 31 && !gen_cone_ready()) {
    dirty_mask_ &= (uint8_t) ~DM_CONE;
    if (dirty_mask_ == 0u) return false;
  }
  stats_.evals++;
  if (dirty_mask_ & DM_CONE) {
    dirty_mask_ &= (uint8_t) ~DM_CONE;
    if (cfg_.b == 31) {
      if (run_cone_rules(out)) return true;
    } else if (cfg_.b >= 0 && cfg_.b < 31) {
      if (run_general_cone_rules(out)) return true;
    }
  }
  if (dirty_mask_ & DM_MOD_SIGMA) {
    if (run_mod_sigma_rules(out)) return true;
    dirty_mask_ &= (uint8_t) ~DM_MOD_SIGMA;
  }
  if (dirty_mask_ & (DM_DUAL_MAJ | DM_DUAL_CH)) {
    if (run_dual_rules(out)) return true;
  }
  return false;
}

void R40ConeProp::commit_unit(int lit, uint32_t tag) {
  if (!active_ || tag >= pending_descs_.size()) return;
  const int v = lit_var(lit);
  if (v > 0 && v <= nvars_) {
    if (clash_lit_ && lit_var(clash_lit_) == v) clash_lit_ = 0;
    var_desc_[(size_t) v] = pending_descs_[tag];
  }
}

void R40ConeProp::commit_clash(int lit, uint32_t tag) {
  if (!active_ || tag >= pending_descs_.size()) return;
  clash_lit_ = lit;
  clash_desc_ = pending_descs_[tag];
}

bool R40ConeProp::find_cb_for_var(int v, ConeBit &out_cb) const {
  auto check = [&](const ConeBit &cb) -> bool {
    if (cb.f == v || cb.d == v || (!cb.is_vx && cb.g == v)) {
      out_cb = cb;
      return true;
    }
    return false;
  };
  for (int off = 0; off < 7; ++off) {
    for (int j = 0; j < 32; ++j) {
      if (check(A_[(size_t) off][(size_t) j]) || check(E_[(size_t) off][(size_t) j]))
        return true;
    }
  }
  for (int off = 0; off < 3; ++off) {
    for (int j = 0; j < 32; ++j) {
      if (check(W_[(size_t) off][(size_t) j])) return true;
    }
  }
  return check(maj14_3_);
}

bool R40ConeProp::explain_dual(bool is_ch, int target_lit, uint32_t bound,
                               std::vector<int> &true_lits) const {
  std::vector<int> pre_lits;
  if (!prereq_dual_closure(bound, &pre_lits)) return false;

  const int tv = target_lit ? lit_var(target_lit) : 0;
  Mask forbidden = M_ALL;
  if (target_lit) {
    // Identify target's role in its ConeBit.
    auto role_for = [&](const ConeBit &cb) -> int {
      if (cb.f == tv) return 0;
      if (!cb.is_vx && cb.g == tv) return 1;
      if (cb.d == tv) return 2;
      return -1;
    };
    int r = -1;
    for (int j = 0; j < 32 && r < 0; ++j) {
      if (!is_ch) {
        for (int s = 2; s <= 5 && r < 0; ++s) r = role_for(A_[(size_t) s][(size_t) j]);
      } else {
        r = role_for(A_[2][(size_t) j]);
        if (r < 0) r = role_for(E_[2][(size_t) j]);
        for (int s = 3; s <= 5 && r < 0; ++s) r = role_for(E_[(size_t) s][(size_t) j]);
      }
    }
    if (r < 0) return false;
    forbidden = ROLE_MASK[r][target_lit > 0 ? 0 : 1];
  }

  // Collect all candidate cells read by columns 0..31 (zero heap allocs).
  struct CellRef {
    const ConeBit *cb;
    int col;
    int slot;
    int var[3];
    uint32_t st[3];
    Mask rmask[3];
    uint8_t cnt;
    uint8_t keep;
  };
  CellRef cells[160];
  size_t n_cells = 0u;
  Mask words[5][32];
  auto load_slot = [&](int slot, int col, const ConeBit &cb) {
    if (!cb.valid()) {
      words[slot][col] = M_ALL;
      return;
    }
    Mask bm = M_ALL;
    if (cb.f == -1) bm &= 0x5u;
    else if (cb.f == -2) bm &= 0xAu;
    if (!cb.is_vx && cb.g == -1) bm &= 0x3u;
    else if (!cb.is_vx && cb.g == -2) bm &= 0xCu;
    if (cb.d == -1) bm &= 0x9u;
    else if (cb.d == -2) bm &= 0x6u;
    if (tv && (cb.f == tv || cb.d == tv || (!cb.is_vx && cb.g == tv))) bm &= forbidden;

    CellRef cr{};
    cr.cb = &cb;
    cr.col = col;
    cr.slot = slot;
    Mask cur = bm;
    auto add_v = [&](int v, int role) {
      if (v <= 0 || v == tv || v > nvars_ || !val_[(size_t) v] || stamp_[(size_t) v] >= bound)
        return;
      cr.var[cr.cnt] = v;
      cr.st[cr.cnt] = stamp_[(size_t) v];
      cr.rmask[cr.cnt] = ROLE_MASK[role][val_[(size_t) v] > 0];
      cur &= cr.rmask[cr.cnt];
      cr.keep |= (uint8_t) (1u << cr.cnt);
      cr.cnt++;
    };
    add_v(cb.f, 0);
    if (!cb.is_vx) add_v(cb.g, 1);
    add_v(cb.d, 2);
    words[slot][col] = cur;
    if (cr.cnt > 0u) cells[n_cells++] = cr;
  };

  for (int j = 0; j < 32; ++j) {
    if (!is_ch) {
      load_slot(0, j, A_[5][(size_t) j]);
      load_slot(1, j, A_[4][(size_t) j]);
      load_slot(2, j, A_[3][(size_t) j]);
      load_slot(3, j, A_[2][(size_t) j]);
    } else {
      load_slot(0, j, E_[5][(size_t) j]);
      load_slot(1, j, E_[4][(size_t) j]);
      load_slot(2, j, E_[3][(size_t) j]);
      load_slot(3, j, A_[2][(size_t) j]);
      load_slot(4, j, E_[2][(size_t) j]);
    }
  }

  // Forward-only feasibility DP using DualTables (no backward pass!).
  const DualTables &T = dual_tables();
  struct ColDm { uint8_t d0, d1, d2; };
  auto compute_dm = [&](int j) -> ColDm {
    if (!is_ch) {
      const uint8_t f16 = f16_of_mask(words[0][j]);
      return ColDm{T.maj_dmask[f16][words[1][j] & 15u][words[2][j] & 15u],
                   T.vx_dmask[words[3][j] & 15u], 0u};
    }
    const uint8_t f16 = f16_of_mask(words[0][j]);
    return ColDm{T.ch_dmask[f16][words[1][j] & 15u][words[2][j] & 15u],
                 T.vx_dmask[words[3][j] & 15u],
                 T.vx_dmask[words[4][j] & 15u]};
  };
  auto step_dm = [&](int j, uint8_t fm, const ColDm &dm) -> uint8_t {
    if (!is_ch) return dual_maj_step_mask(T, (int) ((cfg_.ndk >> j) & 1u), fm, dm.d0, dm.d1);
    return dual_ch_step_mask(T, fm, dm.d0, dm.d1, dm.d2);
  };

  ColDm cached_dm[32] = {};
  uint8_t Fb[33] = {};
  Fb[0] = (uint8_t) (1u << 4);
  int H = -1;
  for (int j = 0; j < 32; ++j) {
    cached_dm[j] = compute_dm(j);
    const uint8_t nf = step_dm(j, Fb[j], cached_dm[j]);
    Fb[j + 1] = nf;
    if (nf == 0u) { H = j; break; }
  }
  if (H < 0) return false;

  // Shrink lower column bound L by binary search over unconstrained prefix carries F_all[0..H].
  uint8_t F_all[33] = {};
  F_all[0] = (uint8_t) (1u << 4);
  const ColDm all_dm{0x7u, 0x7u, 0x7u};
  for (int j = 0; j < H; ++j) F_all[j + 1] = step_dm(j, F_all[j], all_dm);
  auto range_infeas = [&](int lo_col) -> bool {
    uint8_t f = F_all[lo_col];
    for (int j = lo_col; j <= H; ++j) {
      f = step_dm(j, f, cached_dm[j]);
      if (f == 0u) return true;
    }
    return false;
  };
  int lo = 0, hi = H;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (range_infeas(mid)) lo = mid;
    else hi = mid - 1;
  }
  const int L = lo;

  // Immediately drop all cells outside the minimal infeasible window [L..H].
  for (size_t ci = 0; ci < n_cells; ++ci) {
    if (cells[ci].col < L || cells[ci].col > H) cells[ci].keep = 0u;
  }

  if (cfg_.minimize_reasons) {
    // Rebuild prefix carry cache Fb[L..H+1] starting from F_all[L].
    Fb[L] = F_all[L];
    for (int j = L; j <= H; ++j) {
      Fb[j + 1] = Fb[j] ? step_dm(j, Fb[j], cached_dm[j]) : 0u;
    }
    const uint32_t lvl0_lim = lim_.empty() ? 0u : (uint32_t) lim_[0];
    struct Ord { uint32_t st; uint16_t ci; uint8_t li; };
    Ord order[480];
    size_t n_order = 0u;
    for (size_t ci = 0; ci < n_cells; ++ci) {
      if (cells[ci].col < L || cells[ci].col > H) continue;
      for (uint8_t li = 0; li < cells[ci].cnt; ++li) {
        if (lvl0_lim > 0u && cells[ci].st[li] <= lvl0_lim) continue; // skip root level-0 lits
        order[n_order++] = Ord{cells[ci].st[li], (uint16_t) ci, li};
      }
    }
    std::sort(order, order + n_order, [](const Ord &a, const Ord &b) { return a.st > b.st; });

    uint8_t trial_F[33] = {};
    for (size_t oi = 0; oi < n_order; ++oi) {
      const Ord &o = order[oi];
      CellRef &cr = cells[o.ci];
      const uint8_t bit = (uint8_t) (1u << o.li);
      const Mask old = words[cr.slot][cr.col];
      cr.keep &= (uint8_t) ~bit;
      Mask nm = M_ALL;
      const ConeBit &cb = *cr.cb;
      if (cb.f == -1) nm &= 0x5u;
      else if (cb.f == -2) nm &= 0xAu;
      if (!cb.is_vx && cb.g == -1) nm &= 0x3u;
      else if (!cb.is_vx && cb.g == -2) nm &= 0xCu;
      if (cb.d == -1) nm &= 0x9u;
      else if (cb.d == -2) nm &= 0x6u;
      if (tv && (cb.f == tv || cb.d == tv || (!cb.is_vx && cb.g == tv))) nm &= forbidden;
      for (uint8_t i = 0; i < cr.cnt; ++i) {
        if ((cr.keep >> i) & 1u) nm &= cr.rmask[i];
      }
      if (nm == old) continue;

      words[cr.slot][cr.col] = nm;
      const ColDm old_dm = cached_dm[cr.col];
      const ColDm trial_dm = compute_dm(cr.col);
      if (trial_dm.d0 == old_dm.d0 && trial_dm.d1 == old_dm.d1 && trial_dm.d2 == old_dm.d2) {
        continue; // column delta mask unchanged -> Fb[] identical -> still infeasible!
      }

      uint8_t cur_f = Fb[cr.col];
      bool still_infeas = false;
      int stop_j = cr.col;
      for (int j = cr.col; j <= H; ++j) {
        const uint8_t nf = step_dm(j, cur_f, (j == cr.col) ? trial_dm : cached_dm[j]);
        if (nf == 0u) {
          cur_f = 0u;
          stop_j = j;
          still_infeas = true;
          break;
        }
        if (nf == Fb[j + 1]) {
          cur_f = nf;
          stop_j = j;
          still_infeas = true;
          break;
        }
        trial_F[j + 1] = nf;
        cur_f = nf;
        stop_j = j;
      }
      if (still_infeas) {
        cached_dm[cr.col] = trial_dm;
        for (int k = cr.col + 1; k <= stop_j; ++k) Fb[k] = trial_F[k];
        if (cur_f == 0u) {
          for (int k = stop_j + 1; k <= H + 1; ++k) Fb[k] = 0u;
        }
      } else {
        cr.keep |= bit;
        words[cr.slot][cr.col] = old;
      }
    }
  }

  true_lits = std::move(pre_lits);
  for (size_t ci = 0; ci < n_cells; ++ci) {
    const CellRef &cr = cells[ci];
    for (uint8_t i = 0; i < cr.cnt; ++i) {
      if ((cr.keep >> i) & 1u) {
        const int v = cr.var[i];
        true_lits.push_back(val_[(size_t) v] > 0 ? v : -v);
      }
    }
  }
  sort_dedup_ints(true_lits);
  return true;
}

bool R40ConeProp::explain_rule(const ReasonDesc &d, int target_lit, uint32_t bound,
                               std::vector<int> &true_lits) const {
  true_lits.clear();
  const int tv = target_lit ? lit_var(target_lit) : 0;
  auto drop_tv = [&](std::vector<int> &lits) {
    sort_dedup_ints(lits);
    if (!tv) return;
    lits.erase(std::remove_if(lits.begin(), lits.end(), [tv](int l) { return lit_var(l) == tv; }),
               lits.end());
  };
  auto check_target_conflict = [&](const ConeBit &cb, Mask allowed) -> bool {
    Mask m = pair_mask_of(cb, bound);
    if (tv && (cb.f == tv || cb.d == tv || (!cb.is_vx && cb.g == tv))) {
      const int r = (cb.f == tv) ? 0 : ((!cb.is_vx && cb.g == tv) ? 1 : 2);
      m &= ROLE_MASK[r][target_lit > 0 ? 0 : 1];
      append_mask_lits(cb, bound, true_lits);
      return (m & allowed) == 0;
    }
    if (!target_lit) {
      append_mask_lits(cb, bound, true_lits);
      return (m & allowed) == 0;
    }
    return false;
  };

  switch (d.rule) {
  case RK_A13_Z:
    if (!prereq_r17(5, bound, &true_lits)) return false;
    if (!check_target_conflict(A_[2][d.bit], 0x9u)) return false;
    drop_tv(true_lits);
    return true;
  case RK_E13_Z: {
    for (int k = 0; k <= d.bit; ++k) {
      if (known_x(A_[2][(size_t) k], bound) != 0 ||
          known_x(E_[4][(size_t) k], bound) != 0 ||
          known_x(E_[3][(size_t) k], bound) != 0)
        return false;
      append_x_lits_helper(A_[2][(size_t) k], val_, stamp_, nvars_, bound, true_lits);
      append_x_lits_helper(E_[4][(size_t) k], val_, stamp_, nvars_, bound, true_lits);
      append_x_lits_helper(E_[3][(size_t) k], val_, stamp_, nvars_, bound, true_lits);
      if (!cfg_.has_s17_closure) {
        if (known_x(E_[5][(size_t) k], bound) != 0 ||
            known_x(E_[6][(size_t) k], bound) != 0 ||
            known_x(W_[2][(size_t) k], bound) != 0)
          return false;
        const int s1_taps[3] = {(k + 6) & 31, (k + 11) & 31, (k + 25) & 31};
        for (int kb : s1_taps)
          if (known_x(E_[5][(size_t) kb], bound) != 0) return false;
        append_x_lits_helper(E_[5][(size_t) k], val_, stamp_, nvars_, bound, true_lits);
        append_x_lits_helper(E_[6][(size_t) k], val_, stamp_, nvars_, bound, true_lits);
        append_x_lits_helper(W_[2][(size_t) k], val_, stamp_, nvars_, bound, true_lits);
        for (int kb : s1_taps)
          append_x_lits_helper(E_[5][(size_t) kb], val_, stamp_, nvars_, bound, true_lits);
      }
    }
    if (!check_target_conflict(E_[2][d.bit], 0x9u)) return false;
    drop_tv(true_lits);
    return true;
  }
  case RK_A12_Z:
    if (!prereq_r16_a12(5, bound, &true_lits)) return false;
    if (!check_target_conflict(A_[1][d.bit], 0x9u)) return false;
    drop_tv(true_lits);
    return true;
  case RK_E12_Z:
    if (!prereq_r16_e12(bound, &true_lits)) return false;
    if (!check_target_conflict(E_[1][d.bit], 0x9u)) return false;
    drop_tv(true_lits);
    return true;
  case RK_E12_O2:
    if (!prereq_r16_e12(bound, &true_lits)) return false;
    if (!check_target_conflict(E_[1][2], 0x6u)) return false;
    drop_tv(true_lits);
    return true;
  case RK_A11_Z:
    if (!prereq_r15_a11(bound, &true_lits)) return false;
    if (!check_target_conflict(A_[0][d.bit], 0x9u)) return false;
    drop_tv(true_lits);
    return true;
  case RK_A11_O3:
    if (!prereq_r15_a11(bound, &true_lits)) return false;
    if (!check_target_conflict(A_[0][3], 0x6u)) return false;
    drop_tv(true_lits);
    return true;
  case RK_E11_Z:
    if (!prereq_r15_e11(bound, &true_lits)) return false;
    if (!check_target_conflict(E_[0][d.bit], 0x9u)) return false;
    drop_tv(true_lits);
    return true;
  case RK_GATE1_CH15: {
    if (!prereq_r15_e11(bound, &true_lits)) return false;
    append_mask_lits(E_[0][2], bound, true_lits);
    append_mask_lits(E_[3][2], bound, true_lits);
    Mask m_e11 = pair_mask_of(E_[0][2], bound);
    Mask m_e14 = pair_mask_of(E_[3][2], bound);
    if (tv) {
      if (E_[0][2].f == tv || E_[0][2].d == tv || (!E_[0][2].is_vx && E_[0][2].g == tv)) {
        const int r = (E_[0][2].f == tv) ? 0 : ((!E_[0][2].is_vx && E_[0][2].g == tv) ? 1 : 2);
        m_e11 &= ROLE_MASK[r][target_lit > 0 ? 0 : 1];
      } else if (E_[3][2].f == tv || E_[3][2].d == tv || (!E_[3][2].is_vx && E_[3][2].g == tv)) {
        const int r = (E_[3][2].f == tv) ? 0 : ((!E_[3][2].is_vx && E_[3][2].g == tv) ? 1 : 2);
        m_e14 &= ROLE_MASK[r][target_lit > 0 ? 0 : 1];
      }
    }
    // Forbidden pairs for xE[11+sh][2] == ~vE[14+sh][2]: (x=0, v=0) and (x=1, v=1).
    const bool ok = ((!(m_e11 & 0x6u) && !(m_e14 & 0xAu)) || (!(m_e11 & 0x9u) && !(m_e14 & 0x5u)));
    if (!ok) return false;
    drop_tv(true_lits);
    return true;
  }
  case RK_GATE2_EQ: {
    if (!prereq_r17_maj_bit6(bound, &true_lits)) return false;
    append_mask_lits(A_[2][6], bound, true_lits);
    append_mask_lits(E_[2][6], bound, true_lits);
    Mask ma = pair_mask_of(A_[2][6], bound), me = pair_mask_of(E_[2][6], bound);
    if (tv) {
      if (A_[2][6].f == tv || A_[2][6].d == tv || (!A_[2][6].is_vx && A_[2][6].g == tv)) {
        const int r = (A_[2][6].f == tv) ? 0 : ((!A_[2][6].is_vx && A_[2][6].g == tv) ? 1 : 2);
        ma &= ROLE_MASK[r][target_lit > 0 ? 0 : 1];
      } else if (E_[2][6].f == tv || E_[2][6].d == tv || (!E_[2][6].is_vx && E_[2][6].g == tv)) {
        const int r = (E_[2][6].f == tv) ? 0 : ((!E_[2][6].is_vx && E_[2][6].g == tv) ? 1 : 2);
        me &= ROLE_MASK[r][target_lit > 0 ? 0 : 1];
      }
    }
    const bool ok = ((!(ma & 0x6u) && !(me & 0x9u)) || (!(ma & 0x9u) && !(me & 0x6u)));
    if (!ok) return false;
    drop_tv(true_lits);
    return true;
  }
  case RK_GATE2_MAJ17: {
    if (!prereq_r17_maj_bit6(bound, &true_lits)) return false;
    const ConeBit *cbs[4] = {&A_[2][6], &E_[2][6], &A_[5][6], &A_[4][6]};
    Mask ms[4];
    for (int i = 0; i < 4; ++i) {
      ms[i] = pair_mask_of(*cbs[i], bound);
      append_mask_lits(*cbs[i], bound, true_lits);
      if (tv && (cbs[i]->f == tv || cbs[i]->d == tv || (!cbs[i]->is_vx && cbs[i]->g == tv))) {
        const int r = (cbs[i]->f == tv) ? 0 : ((!cbs[i]->is_vx && cbs[i]->g == tv) ? 1 : 2);
        ms[i] &= ROLE_MASK[r][target_lit > 0 ? 0 : 1];
      }
    }
    const Mask x_eff = (Mask) (((ms[0] & 0x9u) && (ms[1] & 0x9u) ? 0x1u : 0u) |
                               ((ms[0] & 0x6u) && (ms[1] & 0x6u) ? 0x2u : 0u));
    const Mask v16_eff = (Mask) (((ms[2] & 0x5u) ? 0x1u : 0u) | ((ms[2] & 0xAu) ? 0x2u : 0u));
    const Mask v15_eff = (Mask) (((ms[3] & 0x5u) ? 0x1u : 0u) | ((ms[3] & 0xAu) ? 0x2u : 0u));
    bool feas = false;
    for (int x = 0; x <= 1; ++x)
      for (int a = 0; a <= 1; ++a)
        for (int b = 0; b <= 1; ++b)
          if (((x_eff >> x) & 1u) && ((v16_eff >> a) & 1u) && ((v15_eff >> b) & 1u) && (x == (a ^ b)))
            feas = true;
    if (feas) return false;
    drop_tv(true_lits);
    return true;
  }
  case RK_GATE3_MAJ14: {
    if (!maj14_3_.valid() || known_x(A_[2][3], bound) != 0 ||
        known_x(A_[1][3], bound) != 0 || known_x(A_[0][3], bound) != 1)
      return false;
    append_x_lits_helper(A_[2][3], val_, stamp_, nvars_, bound, true_lits);
    append_x_lits_helper(A_[1][3], val_, stamp_, nvars_, bound, true_lits);
    append_x_lits_helper(A_[0][3], val_, stamp_, nvars_, bound, true_lits);
    const ConeBit *cbs[3] = {&maj14_3_, &A_[2][3], &A_[1][3]};
    Mask ms[3];
    for (int i = 0; i < 3; ++i) {
      ms[i] = pair_mask_of(*cbs[i], bound);
      append_mask_lits(*cbs[i], bound, true_lits);
      if (tv && (cbs[i]->f == tv || cbs[i]->d == tv || (!cbs[i]->is_vx && cbs[i]->g == tv))) {
        const int r = (cbs[i]->f == tv) ? 0 : ((!cbs[i]->is_vx && cbs[i]->g == tv) ? 1 : 2);
        ms[i] &= ROLE_MASK[r][target_lit > 0 ? 0 : 1];
      }
    }
    const Mask xm_eff = (Mask) (((ms[0] & 0x9u) ? 0x1u : 0u) | ((ms[0] & 0x6u) ? 0x2u : 0u));
    const Mask v13_eff = (Mask) (((ms[1] & 0x5u) ? 0x1u : 0u) | ((ms[1] & 0xAu) ? 0x2u : 0u));
    const Mask v12_eff = (Mask) (((ms[2] & 0x5u) ? 0x1u : 0u) | ((ms[2] & 0xAu) ? 0x2u : 0u));
    bool feas = false;
    for (int x = 0; x <= 1; ++x)
      for (int a = 0; a <= 1; ++a)
        for (int b = 0; b <= 1; ++b)
          if (((xm_eff >> x) & 1u) && ((v13_eff >> a) & 1u) && ((v12_eff >> b) & 1u) && (x == (a ^ b)))
            feas = true;
    if (feas) return false;
    drop_tv(true_lits);
    return true;
  }
  case RK_DUAL_MAJ:
    return explain_dual(/*is_ch=*/false, target_lit, bound, true_lits);
  case RK_DUAL_CH:
    return explain_dual(/*is_ch=*/true, target_lit, bound, true_lits);
  case RK_GEN_A13_Z:
    if (!prereq_gen_r17_prefix((int) d.bit, bound, &true_lits)) return false;
    if (!check_target_conflict(A_[2][d.bit], 0x9u)) return false;
    drop_tv(true_lits);
    return true;
  case RK_GEN_A13_B: {
    const int b = (int) d.bit;
    if (!prereq_gen_r17_b_closure(b, bound, &true_lits)) return false;
    auto mask_with_tv = [&](const ConeBit &cb) -> Mask {
      Mask m = pair_mask_of(cb, bound);
      if (tv && (cb.f == tv || cb.d == tv || (!cb.is_vx && cb.g == tv))) {
        const int r = (cb.f == tv) ? 0 : ((!cb.is_vx && cb.g == tv) ? 1 : 2);
        m &= ROLE_MASK[r][target_lit > 0 ? 0 : 1];
      }
      return m;
    };
    const Mask m16 = A_[5][(size_t) b].valid() ? mask_with_tv(A_[5][(size_t) b]) : M_ALL;
    const Mask m15 = mask_with_tv(A_[4][(size_t) b]);
    const Mask m14 = mask_with_tv(A_[3][(size_t) b]);
    const Mask m13 = mask_with_tv(A_[2][(size_t) b]);
    if (eval_gen_a13_b_feas(m16, m15, m14, m13)) return false;
    if (A_[5][(size_t) b].valid() && eval_gen_a13_b_feas(M_ALL, m15, m14, m13))
      append_v_lits_helper(A_[5][(size_t) b], val_, stamp_, nvars_, bound, true_lits);
    append_mask_lits(A_[4][(size_t) b], bound, true_lits);
    append_mask_lits(A_[3][(size_t) b], bound, true_lits);
    append_mask_lits(A_[2][(size_t) b], bound, true_lits);
    drop_tv(true_lits);
    return true;
  }
  case RK_GEN_E13_Z:
    if (!prereq_gen_e13((int) d.bit, true, bound, &true_lits)) return false;
    if (!check_target_conflict(E_[2][d.bit], 0x9u)) return false;
    drop_tv(true_lits);
    return true;
  case RK_GEN_E13_PAR: {
    const int j = (int) d.bit;
    if (!prereq_gen_e13(j, false, bound, &true_lits)) return false;
    if (known_x(E_[3][(size_t) j], bound) != 0 || known_x(E_[4][(size_t) j], bound) != 0)
      return false;
    append_x_lits_helper(E_[3][(size_t) j], val_, stamp_, nvars_, bound, true_lits);
    append_x_lits_helper(E_[4][(size_t) j], val_, stamp_, nvars_, bound, true_lits);
    auto mask_with_tv = [&](const ConeBit &cb) -> Mask {
      Mask m = pair_mask_of(cb, bound);
      if (tv && (cb.f == tv || cb.d == tv || (!cb.is_vx && cb.g == tv))) {
        const int r = (cb.f == tv) ? 0 : ((!cb.is_vx && cb.g == tv) ? 1 : 2);
        m &= ROLE_MASK[r][target_lit > 0 ? 0 : 1];
      }
      return m;
    };
    const Mask ma = mask_with_tv(A_[2][(size_t) j]);
    const Mask me = mask_with_tv(E_[2][(size_t) j]);
    if (((ma & 0x9u) && (me & 0x9u)) || ((ma & 0x6u) && (me & 0x6u))) return false;
    append_mask_lits(A_[2][(size_t) j], bound, true_lits);
    append_mask_lits(E_[2][(size_t) j], bound, true_lits);
    drop_tv(true_lits);
    return true;
  }
  case RK_GEN_A12_PAR: {
    const int j = (int) d.bit;
    if (!prereq_gen_r16_a12_prefix(j - 1, bound, &true_lits)) return false;
    if (!cfg_.has_s17_closure) {
      if (known_x(A_[5][(size_t) j], bound) != 0 || known_x(E_[5][(size_t) j], bound) != 0)
        return false;
      append_x_lits_helper(A_[5][(size_t) j], val_, stamp_, nvars_, bound, true_lits);
      append_x_lits_helper(E_[5][(size_t) j], val_, stamp_, nvars_, bound, true_lits);
    }
    if (known_x(A_[4][(size_t) j], bound) != 0 || known_x(A_[3][(size_t) j], bound) != 0 ||
        known_x(A_[2][(size_t) j], bound) != 0)
      return false;
    append_x_lits_helper(A_[4][(size_t) j], val_, stamp_, nvars_, bound, true_lits);
    append_x_lits_helper(A_[3][(size_t) j], val_, stamp_, nvars_, bound, true_lits);
    append_x_lits_helper(A_[2][(size_t) j], val_, stamp_, nvars_, bound, true_lits);
    const int t0 = known_x(A_[4][(size_t) ((j + 2) & 31)], bound);
    const int t1 = known_x(A_[4][(size_t) ((j + 13) & 31)], bound);
    const int t2 = known_x(A_[4][(size_t) ((j + 22) & 31)], bound);
    if (t0 < 0 || t1 < 0 || t2 < 0) return false;
    append_x_lits_helper(A_[4][(size_t) ((j + 2) & 31)], val_, stamp_, nvars_, bound, true_lits);
    append_x_lits_helper(A_[4][(size_t) ((j + 13) & 31)], val_, stamp_, nvars_, bound, true_lits);
    append_x_lits_helper(A_[4][(size_t) ((j + 22) & 31)], val_, stamp_, nvars_, bound, true_lits);
    if (!check_target_conflict(A_[1][(size_t) j], (t0 ^ t1 ^ t2) ? 0x6u : 0x9u)) return false;
    drop_tv(true_lits);
    return true;
  }
  case RK_GEN_E12_PAR: {
    const int j = (int) d.bit;
    if (!prereq_gen_r16_e12_prefix(j - 1, bound, &true_lits)) return false;
    if (!cfg_.has_s17_closure) {
      if (known_x(E_[5][(size_t) j], bound) != 0) return false;
      append_x_lits_helper(E_[5][(size_t) j], val_, stamp_, nvars_, bound, true_lits);
    }
    if (known_x(A_[1][(size_t) j], bound) != 0 || known_x(E_[4][(size_t) j], bound) != 0 ||
        known_x(E_[3][(size_t) j], bound) != 0 || known_x(E_[2][(size_t) j], bound) != 0)
      return false;
    append_x_lits_helper(A_[1][(size_t) j], val_, stamp_, nvars_, bound, true_lits);
    append_x_lits_helper(E_[4][(size_t) j], val_, stamp_, nvars_, bound, true_lits);
    append_x_lits_helper(E_[3][(size_t) j], val_, stamp_, nvars_, bound, true_lits);
    append_x_lits_helper(E_[2][(size_t) j], val_, stamp_, nvars_, bound, true_lits);
    int w16 = 0;
    if (!cfg_.has_dw16_zero || j == 31) {
      if (!W_[1][(size_t) j].valid()) return false;
      w16 = known_x(W_[1][(size_t) j], bound);
      if (w16 < 0) return false;
      append_x_lits_helper(W_[1][(size_t) j], val_, stamp_, nvars_, bound, true_lits);
    }
    const int t0 = known_x(E_[4][(size_t) ((j + 6) & 31)], bound);
    const int t1 = known_x(E_[4][(size_t) ((j + 11) & 31)], bound);
    const int t2 = known_x(E_[4][(size_t) ((j + 25) & 31)], bound);
    if (t0 < 0 || t1 < 0 || t2 < 0) return false;
    append_x_lits_helper(E_[4][(size_t) ((j + 6) & 31)], val_, stamp_, nvars_, bound, true_lits);
    append_x_lits_helper(E_[4][(size_t) ((j + 11) & 31)], val_, stamp_, nvars_, bound, true_lits);
    append_x_lits_helper(E_[4][(size_t) ((j + 25) & 31)], val_, stamp_, nvars_, bound, true_lits);
    if (!check_target_conflict(E_[1][(size_t) j], (w16 ^ t0 ^ t1 ^ t2) ? 0x6u : 0x9u)) return false;
    drop_tv(true_lits);
    return true;
  }
  case RK_GEN_A11_PAR: {
    const int j = (int) d.bit;
    if (!prereq_gen_r15_a11_prefix(j - 1, bound, &true_lits)) return false;
    if (known_x(A_[4][(size_t) j], bound) != 0 || known_x(E_[4][(size_t) j], bound) != 0 ||
        known_x(A_[3][(size_t) j], bound) != 0 || known_x(A_[2][(size_t) j], bound) != 0 ||
        known_x(A_[1][(size_t) j], bound) != 0)
      return false;
    append_x_lits_helper(A_[4][(size_t) j], val_, stamp_, nvars_, bound, true_lits);
    append_x_lits_helper(E_[4][(size_t) j], val_, stamp_, nvars_, bound, true_lits);
    append_x_lits_helper(A_[3][(size_t) j], val_, stamp_, nvars_, bound, true_lits);
    append_x_lits_helper(A_[2][(size_t) j], val_, stamp_, nvars_, bound, true_lits);
    append_x_lits_helper(A_[1][(size_t) j], val_, stamp_, nvars_, bound, true_lits);
    const int t0 = known_x(A_[3][(size_t) ((j + 2) & 31)], bound);
    const int t1 = known_x(A_[3][(size_t) ((j + 13) & 31)], bound);
    const int t2 = known_x(A_[3][(size_t) ((j + 22) & 31)], bound);
    if (t0 < 0 || t1 < 0 || t2 < 0) return false;
    append_x_lits_helper(A_[3][(size_t) ((j + 2) & 31)], val_, stamp_, nvars_, bound, true_lits);
    append_x_lits_helper(A_[3][(size_t) ((j + 13) & 31)], val_, stamp_, nvars_, bound, true_lits);
    append_x_lits_helper(A_[3][(size_t) ((j + 22) & 31)], val_, stamp_, nvars_, bound, true_lits);
    if (!check_target_conflict(A_[0][(size_t) j], (t0 ^ t1 ^ t2) ? 0x6u : 0x9u)) return false;
    drop_tv(true_lits);
    return true;
  }
  case RK_GEN_E11_PAR: {
    const int j = (int) d.bit;
    if (!prereq_gen_r15_e11_prefix(j - 1, bound, &true_lits)) return false;
    if (known_x(E_[4][(size_t) j], bound) != 0 || known_x(A_[0][(size_t) j], bound) != 0 ||
        known_x(E_[3][(size_t) j], bound) != 0 || known_x(E_[2][(size_t) j], bound) != 0 ||
        known_x(E_[1][(size_t) j], bound) != 0)
      return false;
    append_x_lits_helper(E_[4][(size_t) j], val_, stamp_, nvars_, bound, true_lits);
    append_x_lits_helper(A_[0][(size_t) j], val_, stamp_, nvars_, bound, true_lits);
    append_x_lits_helper(E_[3][(size_t) j], val_, stamp_, nvars_, bound, true_lits);
    append_x_lits_helper(E_[2][(size_t) j], val_, stamp_, nvars_, bound, true_lits);
    append_x_lits_helper(E_[1][(size_t) j], val_, stamp_, nvars_, bound, true_lits);
    int w15 = 0;
    if (!cfg_.has_dw15_zero || j > 12) {
      if (!W_[0][(size_t) j].valid()) return false;
      w15 = known_x(W_[0][(size_t) j], bound);
      if (w15 < 0) return false;
      append_x_lits_helper(W_[0][(size_t) j], val_, stamp_, nvars_, bound, true_lits);
    }
    const int t0 = known_x(E_[3][(size_t) ((j + 6) & 31)], bound);
    const int t1 = known_x(E_[3][(size_t) ((j + 11) & 31)], bound);
    const int t2 = known_x(E_[3][(size_t) ((j + 25) & 31)], bound);
    if (t0 < 0 || t1 < 0 || t2 < 0) return false;
    append_x_lits_helper(E_[3][(size_t) ((j + 6) & 31)], val_, stamp_, nvars_, bound, true_lits);
    append_x_lits_helper(E_[3][(size_t) ((j + 11) & 31)], val_, stamp_, nvars_, bound, true_lits);
    append_x_lits_helper(E_[3][(size_t) ((j + 25) & 31)], val_, stamp_, nvars_, bound, true_lits);
    if (!check_target_conflict(E_[0][(size_t) j], (w15 ^ t0 ^ t1 ^ t2) ? 0x6u : 0x9u)) return false;
    drop_tv(true_lits);
    return true;
  }
  case RK_GEN_GATE1_CH15: {
    const int j = (int) d.bit;
    if (!prereq_gen_r15_e11_prefix(j - 1, bound, &true_lits)) return false;
    if (known_x(E_[4][(size_t) j], bound) != 0 || known_x(A_[0][(size_t) j], bound) != 0 ||
        known_x(E_[3][(size_t) j], bound) != 0 || known_x(E_[2][(size_t) j], bound) != 0 ||
        known_x(E_[1][(size_t) j], bound) != 1)
      return false;
    append_x_lits_helper(E_[4][(size_t) j], val_, stamp_, nvars_, bound, true_lits);
    append_x_lits_helper(A_[0][(size_t) j], val_, stamp_, nvars_, bound, true_lits);
    append_x_lits_helper(E_[3][(size_t) j], val_, stamp_, nvars_, bound, true_lits);
    append_x_lits_helper(E_[2][(size_t) j], val_, stamp_, nvars_, bound, true_lits);
    append_x_lits_helper(E_[1][(size_t) j], val_, stamp_, nvars_, bound, true_lits);
    int w15 = 0;
    if (!cfg_.has_dw15_zero || j > 12) {
      if (!W_[0][(size_t) j].valid()) return false;
      w15 = known_x(W_[0][(size_t) j], bound);
      if (w15 < 0) return false;
      append_x_lits_helper(W_[0][(size_t) j], val_, stamp_, nvars_, bound, true_lits);
    }
    const int t0 = known_x(E_[3][(size_t) ((j + 6) & 31)], bound);
    const int t1 = known_x(E_[3][(size_t) ((j + 11) & 31)], bound);
    const int t2 = known_x(E_[3][(size_t) ((j + 25) & 31)], bound);
    if (t0 < 0 || t1 < 0 || t2 < 0) return false;
    append_x_lits_helper(E_[3][(size_t) ((j + 6) & 31)], val_, stamp_, nvars_, bound, true_lits);
    append_x_lits_helper(E_[3][(size_t) ((j + 11) & 31)], val_, stamp_, nvars_, bound, true_lits);
    append_x_lits_helper(E_[3][(size_t) ((j + 25) & 31)], val_, stamp_, nvars_, bound, true_lits);
    const int s_known = w15 ^ t0 ^ t1 ^ t2;
    auto mask_with_tv = [&](const ConeBit &cb) -> Mask {
      Mask m = pair_mask_of(cb, bound);
      if (tv && (cb.f == tv || cb.d == tv || (!cb.is_vx && cb.g == tv))) {
        const int r = (cb.f == tv) ? 0 : ((!cb.is_vx && cb.g == tv) ? 1 : 2);
        m &= ROLE_MASK[r][target_lit > 0 ? 0 : 1];
      }
      return m;
    };
    const Mask me11 = mask_with_tv(E_[0][(size_t) j]);
    const Mask mve14 = mask_with_tv(E_[3][(size_t) j]);
    if (eval_ch15_parity_feas(me11, mve14, s_known)) return false;
    append_mask_lits(E_[0][(size_t) j], bound, true_lits);
    append_mask_lits(E_[3][(size_t) j], bound, true_lits);
    drop_tv(true_lits);
    return true;
  }
  case RK_MOD_SIGMA:
    return explain_mod_sigma((size_t) d.bit, target_lit, bound, true_lits);
  default:
    return false;
  }
}

bool R40ConeProp::explain(int lit, std::vector<int> &out_lits, bool antecedents_only) const {
  if (!active_ || lit == 0 || lit == INT_MIN) return false;
  const int v = lit_var(lit);
  if (v <= 0 || v > nvars_) return false;
  // A literal is only a clash while its opposite polarity is on the trail; guards against stale clash_lit_.
  const bool is_clash = (lit == clash_lit_ && val_[(size_t) v] == -lit_sign(lit));
  const ReasonDesc d = is_clash ? clash_desc_ : var_desc_[(size_t) v];
  if (d.rule == RK_NONE) return false;
  const uint32_t bound = is_clash ? UINT32_MAX : ((val_[(size_t) v] == lit_sign(lit)) ? stamp_[(size_t) v] : UINT32_MAX);
  std::vector<int> tl;
  if (!explain_rule(d, lit, bound, tl)) {
    if (cfg_.selfcheck) r3_die("R40ConeProp::explain failed to reproduce reason");
    return false;
  }
  if (cfg_.selfcheck) {
    for (int a : tl) {
      const int av = lit_var(a);
      if (av <= 0 || av > nvars_ || val_[(size_t) av] != lit_sign(a) || stamp_[(size_t) av] >= bound)
        r3_die("R40ConeProp::explain trail-order violation");
    }
  }
  out_lits.clear();
  if (antecedents_only) {
    out_lits = std::move(tl);
  } else {
    out_lits.reserve(tl.size() + 1u);
    for (int a : tl) out_lits.push_back(-a);
    out_lits.push_back(lit);
  }
  stats_.reasons_built++;
  stats_.reason_lits += out_lits.size() + (antecedents_only ? 1u : 0u);
  return true;
}

// ============================================================================
// (U4) TopoPrior Implementation
// ============================================================================
void TopoPrior::clear() {
  stats_ = TopoPriorStats{};
  entries_.clear();
  phased_vars_.clear();
  cursor_ = 0;
  handed_off_ = false;
  confl_init_ = false;
  confl0_ = 0;
  phases_released_ = false;
  confl_release_init_ = false;
  confl_release0_ = 0;
}

bool TopoPrior::parse_var_label(const std::string &lbl, int &grp, int &round, int &bit) {
  grp = -1;
  round = -1;
  bit = -1;
  if (lbl.size() < 7) return false;
  if (lbl.compare(0, 3, "vA[") == 0) grp = 0;
  else if (lbl.compare(0, 3, "xA[") == 0) grp = 1;
  else if (lbl.compare(0, 3, "vE[") == 0) grp = 2;
  else if (lbl.compare(0, 3, "xE[") == 0) grp = 3;
  else return false;
  int t = -1, b = -1;
  if (sscanf(lbl.c_str() + 2, "[%d][%d]", &t, &b) != 2) return false;
  if (b < 0 || b >= 32 || t < 0 || t > 64) return false;
  round = t;
  bit = b;
  return true;
}

int TopoPrior::map_label_to_var(int grp, int round, int bit, const Model *model, int sh, int max_var) {
  if (grp < 0 || round < 0 || bit < 0 || bit >= 32) return 0;
  if (model) {
    // Everywhere in shaman, round t state lives at model->A[t + 4] and model->E[t + 4].
    const size_t idx = (size_t) (round + 4);
    if (idx < model->A.size() && idx < model->E.size()) {
      const bool is_e = (grp == 2 || grp == 3);
      const bool is_x = (grp == 1 || grp == 3);
      const int pbi = is_e ? model->E[idx][(size_t) bit]
                           : model->A[idx][(size_t) bit];
      if (pbi > 0 && (size_t) pbi < model->pb.size()) {
        const PairBit &p = model->pb[(size_t) pbi];
        const int v = is_x ? p.d : p.f;
        if (v > 0 && (max_var <= 0 || v <= max_var)) return v;
      }
    }
    return 0;
  }
  // Standard 1..1506 (v, x) interface layout shifted by sh (t in [4+sh .. 15+sh]).
  const int t_lo = 4 + sh;
  const int t_hi = 15 + sh;
  if (round < t_lo || round > t_hi) return 0;
  if (round < t_hi) {
    const int v = 2 + 128 * (round - t_lo) + 32 * grp + bit;
    return (max_var <= 0 || v <= max_var) ? v : 0;
  }
  int v = 0;
  if (grp == 0) v = 1410 + bit;
  else if (grp == 1) v = 1442;
  else if (grp == 2) v = 1443 + bit;
  else v = 1475 + bit;
  return (max_var <= 0 || v <= max_var) ? v : 0;
}

void TopoPrior::finalize_sort() {
  for (TopoPriorEntry &e : entries_) {
    if (e.priority == 0.0f) {
      e.priority = cfg_.mi_weight * e.max_mi + cfg_.bias_weight * e.bias;
    }
  }
  std::stable_sort(entries_.begin(), entries_.end(),
                   [](const TopoPriorEntry &a, const TopoPriorEntry &b) {
    if (a.priority != b.priority) return a.priority > b.priority;
    if (a.bias != b.bias) return a.bias > b.bias;
    return a.var < b.var;
  });
  stats_.entries_loaded = entries_.size();
  cursor_ = 0;
}

bool TopoPrior::load_kc_arrays(const uint8_t (*kc9)[3], size_t n_kc9,
                               const uint8_t (*cbe8)[3], size_t n_cbe8,
                               const Model *model, int sh, int nvars, std::string &err) {
  (void) err;
  auto push_arr = [&](const uint8_t (*arr)[3], size_t n, float bonus, uint64_t &cnt) {
    if (!arr) return;
    for (size_t i = 0; i < n; ++i) {
      const int is_e = (int) arr[i][0];
      const int t = (int) arr[i][1];
      const int b = (int) arr[i][2];
      // Add both x (difference) first and v (value) second with decaying rank score.
      const float rank_bonus = bonus + 0.01f * (float) (n - i);
      const int vx_grps[2] = {is_e ? 3 : 1, is_e ? 2 : 0};
      for (int gi = 0; gi < 2; ++gi) {
        const int v = map_label_to_var(vx_grps[gi], t, b, model, sh, nvars);
        if (v <= 0) continue;
        TopoPriorEntry e;
        e.var = v;
        e.grp = vx_grps[gi];
        e.round = t;
        e.bit = b;
        e.p0 = 0.5f;
        e.dom_pol = -1;
        e.bias = 0.0f;
        e.max_mi = 0.0f;
        e.priority = rank_bonus - (gi == 1 ? 0.5f : 0.0f);
        entries_.push_back(e);
        cnt++;
      }
    }
  };
  push_arr(kc9, n_kc9, cfg_.kc9_bonus, stats_.kc9_loaded);
  push_arr(cbe8, n_cbe8, cfg_.cbe8_bonus, stats_.cbe8_loaded);
  finalize_sort();
  return !entries_.empty();
}

static bool parse_kc_header_triples(const std::string &text, const char *prefix,
                                    std::vector<std::array<uint8_t, 3>> &out, int &out_sh) {
  const size_t pos = text.find(prefix);
  if (pos == std::string::npos) return false;
  const size_t vpos = pos + std::strlen(prefix);
  if (vpos + 2 <= text.size() &&
      std::isdigit((unsigned char) text[vpos]) &&
      std::isdigit((unsigned char) text[vpos + 1])) {
    const int rv = (text[vpos] - '0') * 10 + (text[vpos + 1] - '0');
    if (rv >= 40 && rv <= 64) out_sh = rv - 40;
  }
  const size_t eq = text.find('=', pos);
  if (eq == std::string::npos) return false;
  const size_t ob = text.find('{', eq);
  const size_t sc = text.find(';', eq);
  if (ob == std::string::npos || sc == std::string::npos || ob >= sc) return false;
  size_t cur = ob + 1;
  while (cur < sc) {
    const size_t b0 = text.find('{', cur);
    if (b0 == std::string::npos || b0 >= sc) break;
    const size_t b1 = text.find('}', b0 + 1);
    if (b1 == std::string::npos || b1 >= sc) break;
    int a = 0, b = 0, c = 0;
    if (sscanf(text.c_str() + b0 + 1, " %d , %d , %d", &a, &b, &c) == 3 &&
        (a == 0 || a == 1) && b >= 0 && b <= 64 && c >= 0 && c < 32) {
      out.push_back({(uint8_t) a, (uint8_t) b, (uint8_t) c});
    }
    cur = b1 + 1;
  }
  return !out.empty();
}

bool TopoPrior::load(const std::string &path, int nvars, std::string &err, const Model *model) {
  clear();
  std::ifstream in(path);
  if (!in) {
    err = "cannot open --topo-prior file: " + path;
    return false;
  }
  std::stringstream buf;
  buf << in.rdbuf();
  const std::string text = buf.str();

  // Detect C header prior table format (`KC9_R<R>` / `KC_CBE8_R<R>`)
  if (text.find("KC9_R") != std::string::npos || text.find("KC_CBE8_R") != std::string::npos) {
    std::vector<std::array<uint8_t, 3>> kc9, cbe8;
    int sh = (model && model->steps >= 40 && model->steps <= 64) ? (model->steps - 40) : 0;
    parse_kc_header_triples(text, "KC9_R", kc9, sh);
    parse_kc_header_triples(text, "KC_CBE8_R", cbe8, sh);
    if (kc9.empty() && cbe8.empty()) {
      err = "no KC9_R*/KC_CBE8_R* triples parsed from " + path;
      return false;
    }
    const uint8_t (*p9)[3] = kc9.empty() ? nullptr : reinterpret_cast<const uint8_t (*)[3]>(kc9.data());
    const uint8_t (*p8)[3] = cbe8.empty() ? nullptr : reinterpret_cast<const uint8_t (*)[3]>(cbe8.data());
    return load_kc_arrays(p9, kc9.size(), p8, cbe8.size(), model, sh, nvars, err);
  }

  // Parse text formats:
  //   (1) `<var> <label> <p0> <dom_pol> <bias> <max_mi>` (stage2_topography.py)
  //   (2) `<var> <p0> [bias] [max_mi]`
  std::istringstream lines(text);
  std::string line;
  size_t lno = 0;
  while (std::getline(lines, line)) {
    lno++;
    size_t st = line.find_first_not_of(" \t\r");
    if (st == std::string::npos || line[st] == '#') continue;
    std::istringstream iss(line.substr(st));
    std::vector<std::string> tok;
    std::string t;
    while (iss >> t) tok.push_back(t);
    if (tok.size() < 2) {
      err = path + ":" + std::to_string(lno) + ": expected at least 2 columns";
      return false;
    }
    long raw_var = 0;
    if (!parse_strict_long(tok[0], raw_var) || raw_var <= 0 || raw_var > INT_MAX - 1) {
      err = path + ":" + std::to_string(lno) + ": bad variable id '" + tok[0] + "'";
      return false;
    }
    TopoPriorEntry e;
    e.var = (int) raw_var;
    if (tok.size() >= 6 && !std::isdigit((unsigned char) tok[1][0]) && tok[1][0] != '.') {
      parse_var_label(tok[1], e.grp, e.round, e.bit);
      float p0 = 0.5f, bias = 0.0f, mi = 0.0f;
      long dom = 0;
      if (!parse_strict_float(tok[2], p0) || !parse_strict_long(tok[3], dom) ||
          !parse_strict_float(tok[4], bias) || !parse_strict_float(tok[5], mi)) {
        err = path + ":" + std::to_string(lno) + ": bad numeric fields in 6-col topo prior";
        return false;
      }
      e.p0 = std::max(0.0f, std::min(1.0f, p0));
      e.dom_pol = (dom == 1) ? 1 : -1;
      e.bias = std::max(0.0f, std::min(1.0f, bias));
      e.max_mi = std::max(0.0f, mi);
      if (model && e.grp >= 0) {
        const int sh = model->is_quotient ? 0 : std::max(0, model->steps - 40);
        const int mv = map_label_to_var(e.grp, e.round, e.bit, model, sh, nvars);
        if (mv > 0) e.var = mv;
        else continue; // label not present in this model
      }
    } else {
      float p0 = 0.5f;
      if (!parse_strict_float(tok[1], p0)) {
        err = path + ":" + std::to_string(lno) + ": bad p0 '" + tok[1] + "'";
        return false;
      }
      e.p0 = std::max(0.0f, std::min(1.0f, p0));
      e.dom_pol = (e.p0 >= 0.5f) ? -1 : 1;
      e.bias = std::fabs(2.0f * e.p0 - 1.0f);
      if (tok.size() >= 3) {
        float b = 0.0f;
        if (!parse_strict_float(tok[2], b)) {
          err = path + ":" + std::to_string(lno) + ": bad bias '" + tok[2] + "'";
          return false;
        }
        e.bias = std::max(0.0f, std::min(1.0f, b));
      }
      if (tok.size() >= 4) {
        float mi = 0.0f;
        if (!parse_strict_float(tok[3], mi)) {
          err = path + ":" + std::to_string(lno) + ": bad max_mi '" + tok[3] + "'";
          return false;
        }
        e.max_mi = std::max(0.0f, mi);
      }
    }
    if (nvars > 0 && e.var > nvars) continue;
    e.priority = cfg_.mi_weight * e.max_mi + cfg_.bias_weight * e.bias;
    entries_.push_back(e);
  }
  finalize_sort();
  return true;
}

int TopoPrior::decide(const std::vector<int8_t> &val, const std::vector<int8_t> &dphase,
                      int64_t current_conflicts) {
  if (!decide_active()) return 0;
  if (cfg_.max_confl > 0) {
    if (!confl_init_) {
      confl_init_ = true;
      confl0_ = current_conflicts;
    } else if (current_conflicts - confl0_ >= (int64_t) cfg_.max_confl) {
      handed_off_ = true;
      return 0;
    }
  }
  while (cursor_ < entries_.size()) {
    const TopoPriorEntry &e = entries_[cursor_];
    if (e.var > 0 && (size_t) e.var < val.size() && val[(size_t) e.var] == 0) {
      stats_.decisions++;
      int8_t pol = e.dom_pol;
      if (cfg_.use_saved_phase && (size_t) e.var < dphase.size() && dphase[(size_t) e.var] != 0)
        pol = dphase[(size_t) e.var];
      return (pol > 0) ? e.var : -e.var;
    }
    cursor_++;
  }
  return 0;
}

} // namespace shaman
