#include "shaprop.hpp"
#include "wordwise.hpp"
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <x86intrin.h>

namespace shaman {

static inline uint64_t ticks() { return __rdtsc(); }

[[noreturn]] static void die(const char *msg) {
  fprintf(stderr, "shaman: internal error: %s\n", msg);
  fflush(stderr);
  abort();
}

// Complement in both computations maps the pair value k = x + 2x' to 3 - k.
const Mask ShaProp::REV4[16] = {0x0, 0x8, 0x4, 0xC, 0x2, 0xA, 0x6, 0xE,
                                0x1, 0x9, 0x5, 0xD, 0x3, 0xB, 0x7, 0xF};

// Map 6-bit assigned-role state (2 bits per role: 0=open, 1=false, 2=true) to its 4-bit mask.
static const struct MaskOfStateTab {
  alignas(64) Mask m[64];
  MaskOfStateTab() {
    for (int st = 0; st < 64; st++) {
      Mask v = M_ALL;
      const int s0 = st & 3, s1 = (st >> 2) & 3, s2 = (st >> 4) & 3;
      if (s0) v &= ROLE_MASK[0][s0 == 2];
      if (s1) v &= ROLE_MASK[1][s1 == 2];
      if (s2) v &= ROLE_MASK[2][s2 == 2];
      m[st] = v;
    }
  }
} MASK_OF_STATE;

ShaProp::ShaProp(CaDiCaL::Solver *s, const Model &m, const PropOptions &o)
    : solver(s), M(m), opt(o) {
  const size_t nv = M.var_pb.size();
  val.assign(nv, 0);
  stamp.assign(nv, 0);
  dphase.assign(nv, -1);
  trail_buf.assign(nv, 0);
  trail_sz = 0;
  rdesc.assign(nv, Desc());
  mask = M.base;
  pb_bits.assign(M.pb.size(), 0);
  col_inq.assign(M.cols.size(), 0);
  add_inq.assign(M.adders.size(), 0);
  colq_buf.assign(M.cols.size(), 0);
  colq_sz = 0;
  addq_buf.assign(M.adders.size(), 0);
  addq_sz = 0;
  if (M.cols.size() > 65535 || M.adders.size() > 2048 || M.pb.size() > 65535)
    die("model exceeds 16-bit index range");
  fcols.resize(M.cols.size());
  fcol_fn.resize(M.cols.size());
  for (size_t c = 0; c < M.cols.size(); c++) {
    fcols[c] = {(uint16_t) M.cols[c].in[0], (uint16_t) M.cols[c].in[1],
                (uint16_t) M.cols[c].in[2], (uint16_t) M.cols[c].out};
    fcol_fn[c] = M.cols[c].fn;
  }
  pb_use.resize(M.pb.size() + 1);
  pb_use[0] = {0, 0};
  for (size_t pb = 0; pb < M.pb.size(); pb++) {
    for (uint32_t i = M.use_begin[pb]; i < M.use_begin[pb + 1]; i++) {
      const uint32_t u = M.use[i];
      if (u & USE_ADDER) {
        const uint32_t a = (u & ~USE_ADDER) >> 6;
        const uint32_t j = u & 63;
        pb_add.push_back((uint16_t) ((a << 5) | j));
      } else {
        pb_col.push_back((uint16_t) u);
      }
    }
    pb_use[pb + 1] = {(uint32_t) pb_col.size(), (uint32_t) pb_add.size()};
  }
  fadders.resize(M.adders.size());
  for (size_t a = 0; a < M.adders.size(); a++) {
    const Adder &ad = M.adders[a];
    FastAdder &fa = fadders[a];
    fa.hasT = ad.hasT;
    fa.n = (uint8_t) ad.n;
    fa.neg = ad.neg;
    fa.virt = ad.virt ? 1 : 0;
    for (int j = 0; j < 32; j++) {
      for (int k = 0; k < 5; k++) fa.col[j].op[k] = (uint32_t) (k < ad.n ? ad.op[k][j] : 0);
      fa.col[j].z = (uint32_t) ad.z[j];
      fa.col[j].t = (uint32_t) ad.t[j];
      fa.col[j].T = (uint32_t) ad.T[j];
    }
  }
  cdirty.resize(M.adders.size());
  for (ChainDirty &cd : cdirty) {
    cd.dirty = 0xFFFFFFFFu;
    cd.fdirty = 0xFFFFFFFFu;
    cd.bdirty = 0xFFFFFFFFu;
    cd.bneed = 0xFFFFFFFFu;
  }
  chain.resize(M.adders.size());
  for (ChainState &cs : chain) {
    for (int j = 0; j <= 32; j++) cs.F[j] = cs.A[j] = 0;
    for (int j = 0; j < 32; j++) cs.P[j] = cs.OK[j] = cs.lastF[j] = cs.lastA1[j] = 0;
    cs.F[0] = 1;
  }
  are_reasons_forgettable = opt.forgettable;
  if (opt.char_profile) {
    char_since.assign(nv, 0);
    char_popped.assign(nv, 0);
    char_held.assign(nv, 0); // no value: a variable's first assignment always starts a row
  }
  if (opt.decide) {
    int role = 2; // 2: difference variables, 0: values in the first computation
    auto add_word = [&](const WordPB &w) {
      for (int j = 31; j >= 0; j--) {
        int d = role == 2 ? M.pb[w[j]].d : M.pb[w[j]].f;
        if (d) dcand.push_back(d);
      }
    };
    const int R = M.steps;
    if (opt.decide_order == 0) {
      for (int i = R - 1; i >= 0; i--) add_word(M.W[i]);
      for (int k = 0; k < R + 4; k++) add_word(M.A[k]);
      for (int k = 0; k < R + 4; k++) add_word(M.E[k]);
    } else {
      for (int t = 0; t < R + 4; t++) {
        int k = opt.decide_order == 1 ? t : R + 3 - t;
        int i = k - 4;
        add_word(M.A[k]);
        add_word(M.E[k]);
        if (i >= 0) add_word(M.W[i]);
      }
    }
    if (opt.decide == 3) {
      // then the values of the state and message words, same order
      role = 0;
      if (opt.decide_order == 0) {
        for (int i = R - 1; i >= 0; i--) add_word(M.W[i]);
        for (int k = 0; k < R + 4; k++) add_word(M.A[k]);
        for (int k = 0; k < R + 4; k++) add_word(M.E[k]);
      } else {
        for (int t = 0; t < R + 4; t++) {
          int k = opt.decide_order == 1 ? t : R + 3 - t;
          int i = k - 4;
          add_word(M.A[k]);
          add_word(M.E[k]);
          if (i >= 0) add_word(M.W[i]);
        }
      }
    }
    if (opt.decide == 2) {
      std::vector<uint8_t> in(nv, 0);
      for (int v : dcand) in[v] = 1;
      for (size_t i = 1; i < M.pb.size(); i++) {
        int d = M.pb[i].d;
        if (d && !in[d]) { dcand.push_back(d); in[d] = 1; }
      }
    }
  }
  for (const XorSys &xs : M.xsys) {
    LSys L;
    L.npb = 0;
    auto idx = [&](int pb) {
      for (int i = 0; i < L.npb; i++) if (L.pb[i] == pb) return i;
      if (L.npb >= 64) die("xor system with more than 64 pair bits");
      L.pb[L.npb] = pb;
      return L.npb++;
    };
    for (int j = 0; j < 32; j++) {
      const Fn3Col &c = M.cols[xs.col[j]];
      uint64_t e = 0;
      for (int k = 0; k < 3; k++) if (c.in[k]) e ^= 1ULL << idx(c.in[k]);
      e ^= 1ULL << idx(c.out);
      L.eq[j] = e;
    }
    lsys.push_back(L);
  }
  {
    std::vector<std::vector<uint32_t>> u(M.pb.size());
    for (size_t k = 0; k < lsys.size(); k++)
      for (int i = 0; i < lsys[k].npb; i++) u[lsys[k].pb[i]].push_back((uint32_t) k);
    pbsys_begin.assign(M.pb.size() + 1, 0);
    for (size_t i = 0; i < M.pb.size(); i++) {
      pbsys_begin[i + 1] = pbsys_begin[i] + (uint32_t) u[i].size();
      pbsys.insert(pbsys.end(), u[i].begin(), u[i].end());
    }
    sys_dirty.assign(lsys.size(), 1);
    for (size_t k = 0; k < lsys.size(); k++) sysq.push_back((uint32_t) k);
  }
  // --ww-bt-clear, --ww-msb-first and --ww-rearm belong to modes 3 and 4:
  // modes 1 and 2 stay as published.  --ww-rearm keeps the marks that
  // --ww-bt-clear would drop, so it wins (main rejects the pair).
  if (opt.ww < 3) opt.ww_bt_clear = opt.ww_msb_first = opt.ww_rearm = opt.ww_prune_hyp = false;
  if (opt.ww_rearm) opt.ww_bt_clear = false;
  if (opt.ww) ww_init();
  solver->connect_external_propagator(this);
  for (size_t v = 1; v < nv; v++)
    if (M.var_pb[v] >= 0) solver->add_observed_var((int) v);
}

ShaProp::~ShaProp() {}

// ---------------------------------------------------------------------------
// Trail
// ---------------------------------------------------------------------------
inline void ShaProp::mark(uint32_t a, int j) {
  const uint32_t bit = 1u << j;
  ChainDirty &cd = cdirty[a];
  cd.dirty |= bit;
  cd.fdirty |= bit;
  cd.bdirty |= bit;
  cd.bneed |= bit;
}

inline void ShaProp::sys_touch(int pb) {
  for (uint32_t i = pbsys_begin[pb]; i < pbsys_begin[pb + 1]; i++) {
    uint32_t k = pbsys[i];
    if (!sys_dirty[k]) { sys_dirty[k] = 1; sysq.push_back(k); }
  }
}

inline void ShaProp::touch(int pb) {
  if (__builtin_expect(opt.gauss, 0)) sys_touch(pb);
  const PbUseSpan s0 = pb_use[pb], s1 = pb_use[pb + 1];
  uint8_t * __restrict__ cinq = col_inq.data();
  uint32_t * __restrict__ cq = colq_buf.data();
  uint32_t csz = colq_sz;
  for (uint32_t i = s0.cb; i < s1.cb; i++) {
    const uint32_t c = pb_col[i];
    if (!cinq[c]) { cinq[c] = 1; cq[csz++] = c; }
  }
  colq_sz = csz;
  uint8_t * __restrict__ ainq = add_inq.data();
  uint32_t * __restrict__ aq = addq_buf.data();
  uint32_t asz = addq_sz;
  for (uint32_t i = s0.ab; i < s1.ab; i++) {
    const uint32_t u = pb_add[i];
    const uint32_t a = u >> 5;
    mark(a, (int) (u & 31));
    if (!ainq[a]) { ainq[a] = 1; aq[asz++] = a; }
  }
  addq_sz = asz;
}

void ShaProp::clear_queues() {
  for (uint32_t i = 0; i < colq_sz; i++) col_inq[colq_buf[i]] = 0;
  colq_sz = 0;
  for (uint32_t i = 0; i < addq_sz; i++) add_inq[addq_buf[i]] = 0;
  addq_sz = 0;
  // Implied literals that were never handed to the solver would otherwise be
  // lost: their column may look unchanged at the next visit.  Make the next
  // update of that addition look at the column again.
  for (size_t i = pending_head; i < pending.size(); i++)
    if (pending[i].d.type == RD_ADD) {
      const uint32_t bit = 1u << pending[i].d.col;
      ChainDirty &cd = cdirty[pending[i].d.id];
      cd.bdirty |= bit;
      cd.bneed |= bit;
    } else if (pending[i].d.type == RD_GAUSS && !sys_dirty[pending[i].d.id]) {
      sys_dirty[pending[i].d.id] = 1;
      sysq.push_back(pending[i].d.id);
    }
  pending.clear();
  pending_head = 0;
}

void ShaProp::notify_assignment(const std::vector<int> &lits) {
  if (!opt.propagate && !opt.decide && !opt.ww && !opt.char_profile) return;
  uint64_t t0 = ticks();
  const size_t nv = val.size();
  const int * __restrict__ var_pb = M.var_pb.data();
  if (__builtin_expect(opt.propagate && !opt.ww && !opt.char_profile && !opt.gauss, 1)) {
    const bool save = opt.decide_saving;
    int8_t * __restrict__ vp = val.data();
    int8_t * __restrict__ dp = dphase.data();
    uint32_t * __restrict__ stp = stamp.data();
    int * __restrict__ tbuf = trail_buf.data();
    Mask * __restrict__ msk = mask.data();
    uint8_t * __restrict__ pbb = pb_bits.data();
    uint32_t tsz = trail_sz;
    uint64_t nnot = 0;
    for (int lit : lits) {
      const int v = lit < 0 ? -lit : lit;
      if (__builtin_expect((size_t) v >= nv, 0)) continue;
      const int code = var_pb[v];
      if (__builtin_expect(code < 0, 0)) continue;
      const int8_t s = lit > 0 ? 1 : -1;
      if (__builtin_expect(vp[v] == s, 0)) continue;
      if (__builtin_expect(vp[v] != 0, 0)) die("variable notified with both values");
      vp[v] = s;
      if (save) dp[v] = s;
      tbuf[tsz++] = v;
      stp[v] = tsz;
      nnot++;
      const int pb = code >> 2;
      const int role = code & 3;
      const bool pos = s > 0;
      pbb[pb] |= (uint8_t) ((pos ? 2 : 1) << (2 * role));
      const Mask oldm = msk[pb];
      const Mask nm = oldm & ROLE_MASK[role][pos];
      if (nm != oldm) { msk[pb] = nm; touch(pb); }
    }
    trail_sz = tsz;
    stats.notified += nnot;
    stats.ticks_notify += ticks() - t0;
    return;
  }
  for (int lit : lits) {
    int v = lit < 0 ? -lit : lit;
    if ((size_t) v >= nv) continue;
    int code = var_pb[v];
    if (code < 0) continue;
    int8_t s = lit > 0 ? 1 : -1;
    if (val[v] == s) continue;
    if (val[v]) die("variable notified with both values");
    if (opt.ww) ww_assign(code >> 2, code & 3, s);
    val[v] = s;
    if (opt.char_profile && (char_held[v] != s || char_popped[v] != char_now())) {
      char_held[v] = s; // not the value it had, or a sampled conflict went by without it
      char_since[v] = char_now();
    }
    if (opt.decide_saving) dphase[v] = s;
    trail_buf[trail_sz++] = v;
    stamp[v] = trail_sz;
    stats.notified++;
    if (!opt.propagate) continue;
    int pb = code >> 2;
    int role = code & 3;
    bool pos = s > 0;
    pb_bits[pb] |= (uint8_t) ((pos ? 2 : 1) << (2 * role));
    Mask nm = mask[pb] & ROLE_MASK[role][pos];
    if (nm != mask[pb]) { mask[pb] = nm; touch(pb); }
  }
  stats.ticks_notify += ticks() - t0;
}

void ShaProp::notify_new_decision_level() {
  if (!opt.propagate && !opt.decide && !opt.ww && !opt.char_profile) return;
  // the first decision: what is open now is the open characteristic
  if (opt.char_profile && !char_ready) char_snapshot();
  lim.push_back(trail_sz);
}

void ShaProp::notify_backtrack(size_t new_level) {
  if (!opt.propagate && !opt.decide && !opt.ww && !opt.char_profile) return;
  if (new_level >= lim.size()) return;
  uint64_t t0 = ticks();
  const uint32_t target = lim[new_level];
  const int * __restrict__ var_pb = M.var_pb.data();
  if (__builtin_expect(opt.propagate && !opt.ww && !opt.char_profile && !opt.gauss, 1)) {
    const int * __restrict__ tdata = trail_buf.data();
    int8_t * __restrict__ vp = val.data();
    uint8_t * __restrict__ pbb = pb_bits.data();
    Mask * __restrict__ msk = mask.data();
    const Mask * __restrict__ bmsk = M.base.data();
    uint32_t tsz = trail_sz;
    while (tsz > target) {
      const int v = tdata[--tsz];
      vp[v] = 0;
      const int code = var_pb[v];
      const int pb = code >> 2;
      const int role = code & 3;
      const uint8_t st = (uint8_t) (pbb[pb] & ~(3u << (2 * role)));
      pbb[pb] = st;
      const Mask nm = bmsk[pb] & MASK_OF_STATE.m[st];
      if (nm != msk[pb]) {
        msk[pb] = nm;
        const uint32_t ab = pb_use[pb].ab, ae = pb_use[pb + 1].ab;
        for (uint32_t i = ab; i < ae; i++) {
          const uint32_t u = pb_add[i];
          mark(u >> 5, (int) (u & 31));
        }
      }
    }
    trail_sz = target;
    lim.resize(new_level);
    dnext = 0;
    clear_queues();
    stats.backtracks++;
    stats.ticks_notify += ticks() - t0;
    return;
  }
  if (opt.char_profile) char_backtrack_begin(); // before anything is undone
  const uint64_t now = char_now();
  while (trail_sz > target) {
    int v = trail_buf[--trail_sz];
    const int code = var_pb[v];
    if (opt.char_profile) char_popped[v] = now;
    if (opt.ww_rearm) ww_mark_change(code >> 2, code & 3, 0); // before val[v] changes
    val[v] = 0;
    if (opt.ww) {
      const int e = ww_of_pb[code >> 2];
      if (e >= 0) {
        WwBits &w = wwbits[(size_t) e >> 5];
        const uint32_t keep = ~(1u << (e & 31));
        w.k[code & 3] &= keep;
        w.v[code & 3] &= keep;
      }
    }
    // ILB can replay this assignment and request its original reason.
    // A fresh external implication replaces the descriptor in cb_propagate.
    if (!opt.propagate) continue;
    const int pb = code >> 2;
    const int role = code & 3;
    const uint8_t st = (uint8_t) (pb_bits[pb] & ~(3u << (2 * role)));
    pb_bits[pb] = st;
    const Mask nm = M.base[pb] & MASK_OF_STATE.m[st];
    if (nm != mask[pb]) {
      mask[pb] = nm;
      if (opt.gauss) sys_touch(pb);
      const uint32_t ab = pb_use[pb].ab, ae = pb_use[pb + 1].ab;
      for (uint32_t i = ab; i < ae; i++) {
        const uint32_t u = pb_add[i];
        mark(u >> 5, (int) (u & 31));
      }
    }
  }
  if (opt.ww_bt_clear) std::fill(ww_marked.begin(), ww_marked.end(), 0); // no visit of stale marks
  lim.resize(new_level);
  if (char_pending) char_after = char_state(); // the last backtrack of a conflict leaves this
  dnext = 0;
  clear_queues();
  stats.backtracks++;
  stats.ticks_notify += ticks() - t0;
}

// ---------------------------------------------------------------------------
// Propagation
// ---------------------------------------------------------------------------
void ShaProp::emit(int pb, Mask nm, const Desc &d) {
  const PairBit &p = M.pb[pb];
  const int vars[3] = {p.f, p.g, p.d};
  for (int r = 0; r < 3; r++) {
    int v = vars[r];
    if (!v || val[v]) continue;
    int lit = 0;
    if (!(nm & ROLE_MASK[r][0])) lit = v;
    else if (!(nm & ROLE_MASK[r][1])) lit = -v;
    if (!lit) continue;
    pending.push_back({lit, d});
  }
}

void ShaProp::load_window(const Adder &ad, int lo, int hi, AdderMasks &am) const {
  am.n = ad.n;
  am.hasT = ad.hasT;
  for (int j = lo; j <= hi; j++) {
    for (int k = 0; k < ad.n; k++) am.op[k][j] = opm(ad, k, j);
    am.z[j] = mask[ad.z[j]];
    am.t[j] = mask[ad.t[j]];
    am.T[j] = mask[ad.T[j]]; // pair bit 0 (constant zero) when absent
  }
  for (int j = lo - 1; j >= 0 && j >= lo - 2; j--) {
    am.t[j] = mask[ad.t[j]];
    am.T[j] = mask[ad.T[j]];
  }
}

bool ShaProp::run_fn3() {
  if (__builtin_expect(!opt.bitslice, 0)) {
    for (uint32_t i = 0; i < colq_sz; i++) col_inq[colq_buf[i]] = 0;
    colq_sz = 0;
    return false;
  }
  const Mask * __restrict__ msk = mask.data();
  const FastFn3Col * __restrict__ fc = fcols.data();
  const uint8_t * __restrict__ ffn = fcol_fn.data();
  uint8_t * __restrict__ cinq = col_inq.data();
  const uint32_t * __restrict__ cq = colq_buf.data();
  uint32_t csz = colq_sz;
  uint64_t evals = 0;
  while (csz) {
    const uint32_t ci = cq[--csz];
    cinq[ci] = 0;
    const FastFn3Col &c = fc[ci];
    const Mask ma = msk[c.p[0]], mb = msk[c.p[1]], mc = msk[c.p[2]], mo = msk[c.p[3]];
    const unsigned idx = (unsigned) ma | ((unsigned) mb << 4) | ((unsigned) mc << 8) | ((unsigned) mo << 12);
    const unsigned r = fn3_eval_fast(ffn[ci], ma, mb, mc, mo);
    evals++;
    if (__builtin_expect(r == idx, 1)) continue;
    colq_sz = csz;
    stats.fn3_evals += evals;
    if (__builtin_expect(!(r & 0xFu), 0)) {
      stats.confl_fn3++;
      conflict_fn3(ci);
      return true;
    }
    Desc d;
    d.type = RD_FN3;
    d.id = ci;
    const size_t before = pending.size();
    const Mask na = (Mask) (r & 0xFu);
    const Mask nb = (Mask) ((r >> 4) & 0xFu);
    const Mask nc = (Mask) ((r >> 8) & 0xFu);
    const Mask no = (Mask) (r >> 12);
    if (na != ma) emit((int) c.p[0], na, d);
    if (nb != mb) emit((int) c.p[1], nb, d);
    if (nc != mc) emit((int) c.p[2], nc, d);
    if (no != mo) emit((int) c.p[3], no, d);
    stats.props_fn3 += pending.size() - before;
    if (!pending.empty()) return true;
    evals = 0;
    csz = colq_sz;
  }
  colq_sz = 0;
  stats.fn3_evals += evals;
  return false;
}

// PPM[p][p2]: pair states (s + 6 s', s = c + 3 p) with pending carries p, p2.
static const struct PPMTab {
  uint64_t m[2][2];
  PPMTab() {
    for (int p = 0; p < 2; p++)
      for (int p2 = 0; p2 < 2; p2++) {
        m[p][p2] = 0;
        for (int ps = 0; ps < 36; ps++)
          if ((ps % 6) / 3 == p && (ps / 6) / 3 == p2) m[p][p2] |= 1ULL << ps;
      }
  }
  const uint64_t *operator[](int p) const { return m[p]; }
} PPM;

// Out-of-line slow paths for update_adder so the hot loop stays register-only with zero stack canary.
template <bool NEED_REACH>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static uint64_t step_bwd_slow(uint64_t Fj, uint64_t P, uint64_t OK, uint64_t A1,
                              uint64_t &reach, uint64_t &Aop) {
  if (!(Fj & ~0x71C7ULL)) return step_bwd_full<NEED_REACH>(Fj, P, OK & make_G00(A1), reach, Aop);
  uint64_t G[2][2];
  make_G(A1, G);
  return step_bwd<NEED_REACH>(Fj, P, OK, G, reach, Aop);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void ShaProp::emit_adder_operands(uint32_t a, const FastAdder &fa, int j, uint64_t Aop) {
  const Mask * __restrict__ msk = mask.data();
  const FastAdder::Col &c = fa.col[j];
  const int n = fa.n;
  const uint8_t neg = fa.neg;
  Desc d;
  d.type = RD_ADD; d.id = a; d.lo = 0; d.hi = 31; d.col = (uint8_t) j;
  Mask om[5];
  for (int k = 0; k < n; k++) {
    Mask m = msk[c.op[k]];
    om[k] = ((neg >> k) & 1) ? REV4[m] : m;
  }
  uint64_t pre[6], need[6];
  pre[0] = 1;
  pre[1] = sum_add(1ULL, om[0]);
  if (n >= 2) pre[2] = TAB.sum2[om[0] | (om[1] << 4)];
  for (int k = 2; k < n; k++) pre[k + 1] = sum_add(pre[k], om[k]);
  need[n] = Aop;
  for (int k = n - 1; k >= 1; k--) need[k] = sum_sub(need[k + 1], om[k]);
  for (int k = 0; k < n; k++) {
    const Mask m = om[k];
    Mask nm = 0;
    const uint64_t pk = pre[k], nk1 = need[k + 1];
    if ((m & 1) && (pk & nk1)) nm |= 1;
    if ((m & 2) && ((pk << 1) & nk1)) nm |= 2;
    if ((m & 4) && ((pk << 8) & nk1)) nm |= 4;
    if ((m & 8) && ((pk << 9) & nk1)) nm |= 8;
    if (nm != m) emit((int) c.op[k], ((neg >> k) & 1) ? REV4[nm] : nm, d);
  }
}

// Bring the carry-state sets of one addition up to date with the current
// masks and emit what follows.  Returns 2 on conflict, 1 when literals were
// emitted, 0 otherwise.
int ShaProp::update_adder(uint32_t a) {
  ChainDirty &cd = cdirty[a];
  ChainState &cs = chain[a];
  const FastAdder &fa = fadders[a];
  const int n = fa.n;
  const Mask * __restrict__ msk = mask.data();
  if (uint32_t d = cd.dirty) {
    if (!fa.neg) {
      if (n == 2) {
        for (; d; d &= d - 1) {
          const int j = __builtin_ctz(d);
          const FastAdder::Col &c = fa.col[j];
          cs.P[j] = TAB.sum2[msk[c.op[0]] | (msk[c.op[1]] << 4)];
          cs.OK[j] = ok_totals(msk[c.z], msk[c.t], msk[c.T]);
        }
      } else if (n == 3) {
        for (; d; d &= d - 1) {
          const int j = __builtin_ctz(d);
          const FastAdder::Col &c = fa.col[j];
          cs.P[j] = sum_add(TAB.sum2[msk[c.op[0]] | (msk[c.op[1]] << 4)], msk[c.op[2]]);
          cs.OK[j] = ok_totals(msk[c.z], msk[c.t], msk[c.T]);
        }
      } else if (n == 4) {
        for (; d; d &= d - 1) {
          const int j = __builtin_ctz(d);
          const FastAdder::Col &c = fa.col[j];
          uint64_t S = TAB.sum2[msk[c.op[0]] | (msk[c.op[1]] << 4)];
          S = sum_add(S, msk[c.op[2]]);
          cs.P[j] = sum_add(S, msk[c.op[3]]);
          cs.OK[j] = ok_totals(msk[c.z], msk[c.t], msk[c.T]);
        }
      } else if (n == 5) {
        for (; d; d &= d - 1) {
          const int j = __builtin_ctz(d);
          const FastAdder::Col &c = fa.col[j];
          uint64_t S = TAB.sum2[msk[c.op[0]] | (msk[c.op[1]] << 4)];
          S = sum_add(S, msk[c.op[2]]);
          S = sum_add(S, msk[c.op[3]]);
          cs.P[j] = sum_add(S, msk[c.op[4]]);
          cs.OK[j] = ok_totals(msk[c.z], msk[c.t], msk[c.T]);
        }
      } else {
        for (; d; d &= d - 1) {
          const int j = __builtin_ctz(d);
          const FastAdder::Col &c = fa.col[j];
          uint64_t S = 1;
          for (int k = 0; k < n; k++) S = sum_add(S, msk[c.op[k]]);
          cs.P[j] = S;
          cs.OK[j] = ok_totals(msk[c.z], msk[c.t], msk[c.T]);
        }
      }
    } else if (fa.neg == 0x1C && n == 5) {
      for (; d; d &= d - 1) {
        const int j = __builtin_ctz(d);
        const FastAdder::Col &c = fa.col[j];
        uint64_t S = TAB.sum2[msk[c.op[0]] | (msk[c.op[1]] << 4)];
        S = sum_add(S, REV4[msk[c.op[2]]]);
        S = sum_add(S, REV4[msk[c.op[3]]]);
        cs.P[j] = sum_add(S, REV4[msk[c.op[4]]]);
        cs.OK[j] = ok_totals(msk[c.z], msk[c.t], msk[c.T]);
      }
    } else {
      for (; d; d &= d - 1) {
        const int j = __builtin_ctz(d);
        const FastAdder::Col &c = fa.col[j];
        uint64_t S = 1;
        for (int k = 0; k < n; k++) {
          Mask m = msk[c.op[k]];
          if ((fa.neg >> k) & 1) m = REV4[m];
          S = sum_add(S, m);
        }
        cs.P[j] = S;
        cs.OK[j] = ok_totals(msk[c.z], msk[c.t], msk[c.T]);
      }
    }
    cd.dirty = 0;
  }
  stats.chain_evals++;
  uint32_t fd = cd.fdirty;
  uint32_t bn = cd.bneed;
  if (fd) {
    // A column whose masks and incoming states are unchanged keeps its
    // outgoing states: jump to the next changed column.
    int j = __builtin_ctz(fd);
    const int f_hi = 31 - __builtin_clz(fd);
    bool inchg = true;
    uint64_t fsteps = 0;
    for (; j <= 31; j++) {
      if (!inchg && !((fd >> j) & 1u)) {
        uint32_t rest = fd & (~0u << j);
        if (!rest) break;
        j = __builtin_ctz(rest);
      }
      uint64_t nf = step_fwd(cs.F[j], cs.P[j], cs.OK[j]);
      fsteps++;
      if (__builtin_expect(!nf, 0)) {
        // No carry state survives column j.  Leave column j and higher dirty
        // columns pending so the sets are repaired after the backtrack.
        stats.chain_fwd_steps += fsteps;
        cd.fdirty = (fd & (~0u << j)) | (1u << j);
        cd.bneed = bn | (1u << j);
        if (fa.virt) stats.confl_virtual++; else stats.confl_chain++;
        conflict_adder(a, 0, j);
        return 2;
      }
      if (nf == cs.F[j + 1]) {
        inchg = false;
        if (j >= f_hi) break;
      } else {
        inchg = true;
        cs.F[j + 1] = nf;
        if (j < 31) bn |= 1u << (j + 1);
        else { cs.A[32] = nf; bn |= 1u << 31; }
      }
    }
    stats.chain_fwd_steps += fsteps;
    cd.fdirty = 0;
  }
  if (bn) {
    cs.A[32] = cs.F[32];
    size_t before = pending.size();
    const bool is_virt = fa.virt != 0;
    uint32_t bd = cd.bdirty;
    uint64_t bsteps = 0, bredund = 0;
    if (is_virt) {
      while (bn) {
        const int j = 31 - __builtin_clz(bn);
        const uint32_t jbit = 1u << j;
        bn &= ~jbit;
        const uint64_t Fj = cs.F[j], A1 = cs.A[j + 1];
        if (!(bd & jbit) && cs.lastF[j] == Fj && cs.lastA1[j] == A1) {
          bredund++;
          continue;
        }
        bsteps++;
        bd &= ~jbit; cs.lastF[j] = Fj; cs.lastA1[j] = A1;
        const uint64_t P = cs.P[j], OK = cs.OK[j];
        uint64_t alive_in;
        if (__builtin_expect(A1 == cs.F[j + 1], 1)) {
          // Exact virtual-adder fast path: when OK only constrains parity (z constant, t/T virtual)
          // and Fj covers {0,1}x{0,1} carries and P has a 2x2 square (all 4 parities),
          // every carry in Fj survives (alive_in == Fj) and every sum in P survives (Aop == P).
          const uint64_t any = (Fj | (Fj >> 3) | (Fj >> 18) | (Fj >> 21)) & 0x71C7ULL;
          const uint64_t q2 = P & ((P & ~COL0) >> 1);
          if ((any & 0x00C3ULL) == 0x00C3ULL && (q2 & (q2 >> 8)) != 0 &&
              (OK == 0x0055005500550055ULL || OK == 0xAA00AA00AA00AA00ULL)) {
            alive_in = Fj;
          } else {
            uint64_t reach = 0, Aop = 0;
            alive_in = step_bwd_full<false>(Fj, P, OK, reach, Aop);
            if (__builtin_expect(!alive_in, 0)) die("carry-state sets are inconsistent");
            if (__builtin_expect((P & ~Aop) != 0, 0)) emit_adder_operands(a, fa, j, Aop);
          }
        } else {
          uint64_t reach = 0, Aop = 0;
          alive_in = step_bwd_slow<false>(Fj, P, OK, A1, reach, Aop);
          if (__builtin_expect(!alive_in, 0)) die("carry-state sets are inconsistent");
          if (__builtin_expect((P & ~Aop) != 0, 0)) emit_adder_operands(a, fa, j, Aop);
        }
        if (alive_in != cs.A[j]) {
          cs.A[j] = alive_in;
          if (j > 0) bn |= 1u << (j - 1);
        }
      }
      cd.bdirty = bd;
      cd.bneed = 0;
      stats.chain_bwd_steps += bsteps;
      stats.bwd_redundant += bredund;
      stats.props_virtual += pending.size() - before;
    } else {
      Desc d;
      d.type = RD_ADD; d.id = a; d.lo = 0; d.hi = 31;
      const uint32_t hasT = fa.hasT;
      while (bn) {
        const int j = 31 - __builtin_clz(bn);
        const uint32_t jbit = 1u << j;
        bn &= ~jbit;
        const uint64_t Fj = cs.F[j], A1 = cs.A[j + 1];
        if (!(bd & jbit) && cs.lastF[j] == Fj && cs.lastA1[j] == A1) {
          bredund++;
          continue;
        }
        bsteps++;
        bd &= ~jbit; cs.lastF[j] = Fj; cs.lastA1[j] = A1;
        const uint64_t P = cs.P[j], OK = cs.OK[j];
        uint64_t reach = 0, Aop = 0;
        const uint64_t alive_in = __builtin_expect(A1 == cs.F[j + 1], 1)
                                      ? step_bwd_full<true>(Fj, P, OK, reach, Aop)
                                      : step_bwd_slow<true>(Fj, P, OK, A1, reach, Aop);
        if (__builtin_expect(!alive_in, 0)) die("carry-state sets are inconsistent");
        Mask nz, nt, nT;
        extract_reach_masks(reach, nz, nt, nT);
        const FastAdder::Col &c = fa.col[j];
        d.col = (uint8_t) j;
        if (nz != msk[c.z]) emit((int) c.z, nz, d);
        if (nt != msk[c.t]) emit((int) c.t, nt, d);
        if ((hasT & jbit) && nT != msk[c.T]) emit((int) c.T, nT, d);
        if (__builtin_expect((P & ~Aop) != 0, 0)) emit_adder_operands(a, fa, j, Aop);
        if (alive_in != cs.A[j]) {
          cs.A[j] = alive_in;
          if (j > 0) bn |= 1u << (j - 1);
        }
      }
      cd.bdirty = bd;
      cd.bneed = 0;
      stats.chain_bwd_steps += bsteps;
      stats.bwd_redundant += bredund;
      stats.props_chain += pending.size() - before;
    }
  }
  if (opt.selfcheck) check_adder(a);
  return pending.empty() ? 0 : 1;
}

// Debug aid (--selfcheck).  After an update of addition `a` without conflict:
//  * the persistent forward and backward carry-state sets equal a fresh
//    recomputation from the current masks;
//  * every literal the stateless whole-addition filter implies is either
//    assigned already or waiting in the pending queue;
//  * every pending literal attributed to this addition is implied by the
//    stateless filter (or already true).
void ShaProp::check_adder(uint32_t a) {
  const ChainState &cs = chain[a];
  const Adder &ad = M.adders[a];
  AdderMasks in, out;
  load_window(ad, 0, 31, in);
  uint64_t F[33], A[33], P[32], OK[32];
  F[0] = 1;
  for (int j = 0; j < 32; j++) {
    uint64_t S = 1;
    for (int k = 0; k < ad.n; k++) S = sum_add(S, in.op[k][j]);
    if (S != cs.P[j]) die("selfcheck: P differs");
    uint64_t ok = ok_totals(in.z[j], in.t[j], (ad.hasT >> j & 1) ? in.T[j] : M_ZERO);
    if (ok != cs.OK[j]) die("selfcheck: OK differs");
    P[j] = S; OK[j] = ok;
    F[j + 1] = step_fwd(F[j], S, ok);
    if (F[j + 1] != cs.F[j + 1]) die("selfcheck: F differs");
  }
  A[32] = F[32];
  for (int j = 31; j >= 0; j--) {
    uint64_t G[2][2];
    make_G(A[j + 1], G);
    uint64_t alive = 0;
    for (uint64_t Fj = F[j]; Fj; Fj &= Fj - 1) {
      int ps = __builtin_ctzll(Fj);
      int sf = ps % 6, sg = ps / 6;
      int sh = (sf % 3) + 8 * (sg % 3);
      if ((P[j] << sh) & OK[j] & G[sf / 3][sg / 3]) alive |= 1ULL << ps;
    }
    A[j] = alive;
    if (A[j] != cs.A[j]) die("selfcheck: backward set A differs");
  }
  if (!adder_filter(in, 0, 31, out)) die("selfcheck: stateless filter reports a conflict");
  // forward inclusion: implied -> assigned or pending
  std::vector<Pending> save;
  save.swap(pending);
  Desc d;
  for (int j = 0; j < 32; j++) {
    for (int k = 0; k < ad.n; k++)
      if (out.op[k][j] != in.op[k][j]) emit(ad.op[k][j], (ad.neg >> k & 1) ? REV4[out.op[k][j]] : out.op[k][j], d);
    if (out.z[j] != in.z[j]) emit(ad.z[j], out.z[j], d);
    if (out.t[j] != in.t[j]) emit(ad.t[j], out.t[j], d);
    if ((ad.hasT >> j & 1) && out.T[j] != in.T[j]) emit(ad.T[j], out.T[j], d);
  }
  std::vector<Pending> want;
  want.swap(pending);
  pending.swap(save);
  for (const Pending &w : want) {
    bool found = false;
    for (size_t i = pending_head; i < pending.size(); i++)
      if (pending[i].lit == w.lit) found = true;
    if (!found) die("selfcheck: incremental update missed an implied literal");
  }
  // reverse inclusion: pending from this addition -> implied
  auto pruned = [&](int pb, Mask keep) { // pair values the filter removed
    return (Mask) (mask[pb] & ~keep);
  };
  for (size_t i = pending_head; i < pending.size(); i++) {
    const Pending &pd = pending[i];
    if (pd.d.type != RD_ADD || pd.d.id != a) continue;
    int v = std::abs(pd.lit);
    if (val[v] == (pd.lit > 0 ? 1 : -1)) continue;
    int code = M.var_pb[v], pb = code >> 2;
    Mask excluded = ROLE_MASK[code & 3][pd.lit > 0 ? 0 : 1]; // values the literal rules out
    Mask keep = M_ALL;
    bool seen = false;
    for (int j = 0; j < 32; j++) {
      for (int k = 0; k < ad.n; k++)
        if (ad.op[k][j] == pb) { keep &= (ad.neg >> k & 1) ? REV4[out.op[k][j]] : out.op[k][j]; seen = true; }
      if (ad.z[j] == pb) { keep &= out.z[j]; seen = true; }
      if (ad.t[j] == pb) { keep &= out.t[j]; seen = true; }
      if (pb && ad.T[j] == pb && (ad.hasT >> j & 1)) { keep &= out.T[j]; seen = true; }
    }
    if (!seen) die("selfcheck: pending literal is not part of its addition");
    if ((excluded & ~pruned(pb, keep) & mask[pb]) != 0) die("selfcheck: pending literal is not implied");
  }
}

bool ShaProp::run_adders() {
  while (addq_sz) {
    uint32_t a = addq_buf[--addq_sz];
    add_inq[a] = 0;
    if (!opt.chain) continue;
    if (update_adder(a)) return true;
  }
  return false;
}

// ---------------------------------------------------------------------------
// XOR systems.  Every Sigma/sigma function is 32 equations over GF(2) in each
// computation (role f, role g) and, as their sum, in the differences (role
// d).  A pair bit's role value is known when its mask fixes it.  Reducing a
// system finds values and contradictions that no single column shows.
// ---------------------------------------------------------------------------
static const struct RoleKnownTab {
  uint8_t known[16]; // bit r set if mask fixes role r
  uint8_t one[16];   // bit r set if mask fixes role r to 1
  RoleKnownTab() {
    for (int m = 0; m < 16; m++) {
      uint8_t k = 0, o = 0;
      for (int r = 0; r < 3; r++) {
        if (!(m & ROLE_MASK[r][1])) k |= (uint8_t) (1u << r);
        else if (!(m & ROLE_MASK[r][0])) { k |= (uint8_t) (1u << r); o |= (uint8_t) (1u << r); }
      }
      known[m] = k;
      one[m] = o;
    }
  }
} ROLE_KNOWN_TAB;

bool ShaProp::run_gauss() {
  const Mask * __restrict__ msk = mask.data();
  while (!sysq.empty()) {
    uint32_t k = sysq.back();
    sysq.pop_back();
    sys_dirty[k] = 0;
    stats.gauss_runs++;
    const LSys &L = lsys[k];
    uint64_t known[3] = {0, 0, 0}, ones[3] = {0, 0, 0};
    for (int i = 0; i < L.npb; i++) {
      const Mask m = msk[L.pb[i]];
      const uint8_t rk = ROLE_KNOWN_TAB.known[m];
      if (!rk) continue;
      const uint8_t ro = ROLE_KNOWN_TAB.one[m];
      const uint64_t bit = 1ULL << i;
      if (rk & 1) { known[0] |= bit; if (ro & 1) ones[0] |= bit; }
      if (rk & 2) { known[1] |= bit; if (ro & 2) ones[1] |= bit; }
      if (rk & 4) { known[2] |= bit; if (ro & 4) ones[2] |= bit; }
    }
    const uint64_t all_known = (L.npb == 64) ? ~0ULL : ((1ULL << L.npb) - 1);
    for (int r = 0; r < 3; r++) {
      if (!known[r] || known[r] == all_known) continue;
      if (gauss_sys(k, r, known[r], ones[r])) return true;
    }
  }
  return false;
}

// Returns true when something was emitted (literals or a conflict).
bool ShaProp::gauss_sys(uint32_t k, int r, uint64_t known, uint64_t ones) {
  const LSys &L = lsys[k];
  alignas(64) uint64_t row[32] = {};
  alignas(64) uint32_t org[32] = {};
  alignas(32) uint8_t rhs[32] = {};
  int n = 0;
  for (int j = 0; j < 32; j++) {
    uint64_t u = L.eq[j] & ~known;
    if (!u) continue; // a column check: the bit-slice propagation handles it
    row[n] = u; org[n] = 1u << j; rhs[n] = (uint8_t) (__builtin_popcountll(L.eq[j] & ones) & 1); n++;
  }
  if (n < 2) return false;
  int rank = 0;
#if defined(__AVX512F__) && defined(__AVX512VL__) && defined(__AVX512VPOPCNTDQ__) && defined(__BMI2__)
  const uint32_t full_mask = (n >= 32) ? 0xFFFFFFFFu : ((1u << n) - 1u);
  const __m512i v_lane_off = _mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0);
  const __m512i v_inf = _mm512_set1_epi64(-1LL);
  for (; rank < n;) {
    const uint32_t active_all = full_mask & (~0u << rank);
    __m512i vmin = v_inf;
    for (int b = 0; b < n; b += 8) {
      const __mmask8 valid = (__mmask8) ((active_all >> b) & 0xFFu);
      if (!valid) continue;
      const __m512i vr = _mm512_load_si512(&row[b]);
      const __mmask8 nz = _mm512_mask_test_epi64_mask(valid, vr, vr);
      if (!nz) continue;
      const __m512i vpc = _mm512_popcnt_epi64(vr);
      const __m512i vidx = _mm512_add_epi64(_mm512_set1_epi64(b), v_lane_off);
      const __m512i vkey = _mm512_or_si512(_mm512_slli_epi64(vpc, 8), vidx);
      vmin = _mm512_min_epu64(vmin, _mm512_mask_mov_epi64(v_inf, nz, vkey));
    }
    const uint64_t best_packed = (uint64_t) _mm512_reduce_min_epu64(vmin);
    if (best_packed == UINT64_MAX) break;
    const int piv = (int) (best_packed & 0xFFu);
    const int c = __builtin_ctzll(row[piv]);
    std::swap(row[piv], row[rank]); std::swap(rhs[piv], rhs[rank]); std::swap(org[piv], org[rank]);
    const __m512i vbit = _mm512_set1_epi64((long long) (1ULL << c));
    const __m512i vpiv_row = _mm512_set1_epi64((long long) row[rank]);
    const __m256i vpiv_org = _mm256_set1_epi32((int) org[rank]);
    const uint8_t piv_rhs = rhs[rank];
    for (int b = 0; b < n; b += 8) {
      __mmask8 valid = (__mmask8) ((full_mask >> b) & 0xFFu);
      if ((rank >> 3) == (b >> 3)) valid &= (__mmask8) ~(1u << (rank & 7));
      __m512i vr = _mm512_load_si512(&row[b]);
      const __mmask8 m = _mm512_mask_test_epi64_mask(valid, vr, vbit);
      if (!m) continue;
      vr = _mm512_mask_xor_epi64(vr, m, vr, vpiv_row);
      _mm512_store_si512(&row[b], vr);
      __m256i vo = _mm256_load_si256((const __m256i *) &org[b]);
      vo = _mm256_mask_xor_epi32(vo, m, vo, vpiv_org);
      _mm256_store_si256((__m256i *) &org[b], vo);
      if (piv_rhs) {
        uint64_t r64;
        std::memcpy(&r64, &rhs[b], 8);
        r64 ^= _pdep_u64((uint64_t) m, 0x0101010101010101ULL);
        std::memcpy(&rhs[b], &r64, 8);
      }
    }
    rank++;
  }
#elif defined(__AVX2__)
  static const uint32_t RHS_MASK[16] = {
      0x00000000u, 0x00000001u, 0x00000100u, 0x00000101u,
      0x00010000u, 0x00010001u, 0x00010100u, 0x00010101u,
      0x01000000u, 0x01000001u, 0x01000100u, 0x01000101u,
      0x01010000u, 0x01010001u, 0x01010100u, 0x01010101u,
  };
  for (; rank < n;) {
    int piv = -1, best = 65;
    for (int i = rank; i < n; i++) {
      if (!row[i]) continue;
      int pc = __builtin_popcountll(row[i]);
      if (pc < best) { best = pc; piv = i; if (pc == 1) break; }
    }
    if (piv < 0) break;
    const int c = __builtin_ctzll(row[piv]);
    std::swap(row[piv], row[rank]); std::swap(rhs[piv], rhs[rank]); std::swap(org[piv], org[rank]);
    const uint64_t piv_row = row[rank];
    const uint32_t piv_org = org[rank];
    const uint8_t piv_rhs = rhs[rank];
    const __m256i vbit = _mm256_set1_epi64x((long long) (1ULL << c));
    const __m256i vpiv_row = _mm256_set1_epi64x((long long) piv_row);
    const __m128i vpiv_org = _mm_set1_epi32((int) piv_org);
    for (int b = 0; b < n; b += 4) {
      const __m256i vr = _mm256_load_si256((const __m256i *) &row[b]);
      const __m256i m64 = _mm256_cmpeq_epi64(_mm256_and_si256(vr, vbit), vbit);
      const int mask4 = _mm256_movemask_pd(_mm256_castsi256_pd(m64));
      if (!mask4) continue;
      _mm256_store_si256((__m256i *) &row[b], _mm256_xor_si256(vr, _mm256_and_si256(m64, vpiv_row)));
      const __m128i lo64 = _mm256_castsi256_si128(m64);
      const __m128i hi64 = _mm256_extracti128_si256(m64, 1);
      const __m128i m32 = _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(lo64), _mm_castsi128_ps(hi64), 0x88));
      const __m128i vo = _mm_load_si128((const __m128i *) &org[b]);
      _mm_store_si128((__m128i *) &org[b], _mm_xor_si128(vo, _mm_and_si128(m32, vpiv_org)));
      if (piv_rhs) {
        uint32_t r32;
        std::memcpy(&r32, &rhs[b], 4);
        r32 ^= RHS_MASK[mask4];
        std::memcpy(&rhs[b], &r32, 4);
      }
    }
    row[rank] = piv_row; org[rank] = piv_org; rhs[rank] = piv_rhs;
    rank++;
  }
#else
  for (uint64_t cols = 0; rank < n;) {
    // pivot on the lowest unknown of the first remaining row
    uint64_t any = 0;
    for (int i = rank; i < n; i++) any |= row[i];
    any &= ~cols;
    if (!any) break;
    int piv = -1, c = -1;
    // prefer the sparsest row as pivot, keeps the combinations small
    int best = 65;
    for (int i = rank; i < n; i++) {
      if (!row[i]) continue;
      int pc = __builtin_popcountll(row[i]);
      if (pc < best) { best = pc; piv = i; if (pc == 1) break; }
    }
    if (piv < 0) break;
    c = __builtin_ctzll(row[piv]);
    cols |= 1ULL << c;
    std::swap(row[piv], row[rank]); std::swap(rhs[piv], rhs[rank]); std::swap(org[piv], org[rank]);
    for (int i = 0; i < n; i++)
      if (i != rank && (row[i] >> c & 1)) { row[i] ^= row[rank]; rhs[i] ^= rhs[rank]; org[i] ^= org[rank]; }
    rank++;
  }
#endif
  // contradiction first
  for (int i = 0; i < n; i++)
    if (!row[i] && rhs[i]) {
      uint64_t t0 = ticks();
      stats.gauss_confl++;
      explain_tl.clear();
      gauss_lits(k, r, org[i], -1, UINT32_MAX, explain_tl);
      finish_conflict(explain_tl);
      stats.ticks_explain += ticks() - t0;
      return true;
    }
  size_t before = pending.size();
  for (int i = 0; i < n; i++) {
    if (!row[i] || (row[i] & (row[i] - 1))) continue;
    int pb = L.pb[__builtin_ctzll(row[i])];
    const PairBit &p = M.pb[pb];
    int v = r == 0 ? p.f : r == 1 ? p.g : p.d;
    if (!v || val[v]) continue;
    Desc d;
    d.type = RD_GAUSS; d.id = k; d.col = (uint8_t) r; d.aux = org[i];
    pending.push_back({rhs[i] ? v : -v, d});
  }
  stats.gauss_implied += pending.size() - before;
  return pending.size() > before;
}

// Literals that fix the role-r values of every pair bit in the sum of the
// equations `eqs` of system k, except skip_pb, using only literals before
// `bound` on the trail.
void ShaProp::gauss_lits(uint32_t k, int r, uint32_t eqs, int skip_pb, uint32_t bound, std::vector<int> &true_lits) {
  const LSys &L = lsys[k];
  uint64_t sum = 0;
  for (uint32_t e = eqs; e; e &= e - 1) sum ^= L.eq[__builtin_ctz(e)];
  for (uint64_t b = sum; b; b &= b - 1) {
    int pb = L.pb[__builtin_ctzll(b)];
    if (pb == skip_pb) continue;
    const PairBit &p = M.pb[pb];
    const int vars[3] = {p.f, p.g, p.d};
    int own = vars[r];
    if (own && val[own] && stamp[own] < bound) { true_lits.push_back(val[own] > 0 ? own : -own); continue; }
    Mask m = M.base[pb];
    for (int q = 0; q < 3; q++) {
      int v = vars[q];
      if (!v || q == r || !val[v] || stamp[v] >= bound) continue;
      m &= ROLE_MASK[q][val[v] > 0];
      true_lits.push_back(val[v] > 0 ? v : -v);
    }
    if ((m & ROLE_MASK[r][0]) && (m & ROLE_MASK[r][1])) die("gauss reason: a value is not fixed");
  }
}

void ShaProp::set_decide_phase(int lit) {
  if (!lit || lit == INT_MIN) return;
  int v = lit < 0 ? -lit : lit;
  if ((size_t) v < dphase.size()) dphase[v] = lit > 0 ? 1 : -1;
}

int ShaProp::cb_decide() {
  if (opt.ww) {
    const int lit = ww_decide();
    if (lit) return lit;
  }
  if (!opt.decide) return 0;
  while (dnext < dcand.size()) {
    int v = dcand[dnext];
    if (!val[v]) {
      stats.decisions++;
      return dphase[v] > 0 ? v : -v;
    }
    dnext++;
  }
  return 0;
}

// ---------------------------------------------------------------------------
// Word-wise decisions (opt.ww), after cadical-sha256's
// wordwise_propagate_branch_1bit.  It never propagates: it only picks the
// next decision, and only an unassigned observed variable.
// ---------------------------------------------------------------------------

// The 1-bit condition of a pair bit as the original derives it from the
// values of f, g and d (1_bit/state.hpp): 0 '?', 1 '-', 2 'x', 3 '0', 4 '1',
// 5 'u', 6 'n'.  '?' while d is unassigned, whatever f and g are.
static inline int ww_cond(int f, int g, int d) {
  if (!d) return 0;
  if (d < 0) return f && f == g ? (f > 0 ? 4 : 3) : 1;
  return f && g && f != g ? (f > 0 ? 5 : 6) : 2;
}

// The condition as the engine reads it: '0' and '1' are '-'.
static inline int ww_read(int c) { return c == 3 || c == 4 ? 1 : c; }

// The original visits W, A, E, T, each by step, takes the operands in its
// own order (only W differs from ours) and marks A, E and W words with '+'
// in add_masks; the other inputs are intermediate words.
void ShaProp::ww_init() {
  ww_of_pb.assign(M.pb.size(), -1);
  auto word = [&](const int *pbs) {
    const int e = ww_of_pb[pbs[0]];
    if (e >= 0) {
      for (int j = 0; j < 32; j++)
        if ((e & 31) || ww_of_pb[pbs[j]] != e + j) die("word-wise: words overlap");
      return e >> 5;
    }
    const int w = (int) wwbits.size();
    std::array<int, 32> a;
    for (int j = 0; j < 32; j++) {
      const PairBit &p = M.pb[pbs[j]];
      if (!p.f || !p.g || !p.d || ww_of_pb[pbs[j]] >= 0) die("word-wise: a word without CNF variables");
      ww_of_pb[pbs[j]] = w << 5 | j;
      a[j] = pbs[j];
    }
    wwbits.push_back(WwBits());
    wwpb.push_back(a);
    return w;
  };
  std::vector<std::vector<uint32_t>> marks(M.pb.size());
  std::vector<int> tword((size_t) M.steps, -1); // first pair bit of T, per step
  for (const Adder &ad : M.adders)
    if (!ad.virt && ad.kind == 'T') tword[(size_t) ad.step] = ad.z[0];
  for (char kind : {'W', 'A', 'E', 'T'})
    for (int i = 0; i < M.steps; i++)
      for (const Adder &ad : M.adders) {
        if (ad.virt || ad.kind != kind || ad.step != i) continue;
        WwAdd wa;
        bool ok;
        switch (kind) { // ".+.++", "...+", "+.+", "+...+."
        case 'W':
          wa.plus = 0x1A;
          ok = ad.n == 4 && ad.op[0][0] == M.W[i - 16][0] && ad.op[2][0] == M.W[i - 7][0] && ad.z[0] == M.W[i][0];
          break;
        case 'A': wa.plus = 0x08; ok = ad.n == 3 && ad.op[0][0] == tword[i] && ad.z[0] == M.A[i + 4][0]; break;
        case 'E':
          wa.plus = 0x05;
          ok = ad.n == 2 && ad.op[0][0] == M.A[i][0] && ad.op[1][0] == tword[i] && ad.z[0] == M.E[i + 4][0];
          break;
        default: wa.plus = 0x11; ok = ad.n == 5 && ad.op[0][0] == M.E[i][0] && ad.op[4][0] == M.W[i][0]; break;
        }
        if (!ok) die("word-wise: unexpected addition layout");
        wa.nin = ad.n;
        for (int k = 0; k < ad.n; k++) wa.word[k] = word(ad.op[kind == 'W' ? 3 - k : k]); // s1, W[i-7], s0, W[i-16]
        wa.word[ad.n] = word(ad.z);
        const uint32_t q = (uint32_t) wwadd.size();
        wwadd.push_back(wa);
        // what marks it in the original: operands, output, and the carries
        // as columns read them (t of columns 0..30, T of columns 0..29);
        // mode 4 leaves out the carries, which the engine never reads
        const bool carries = opt.ww != 4;
        for (int j = 0; j < 32; j++) {
          for (int k = 0; k < ad.n; k++) marks[ad.op[k][j]].push_back(q);
          marks[ad.z[j]].push_back(q);
          if (carries && j <= 30) marks[ad.t[j]].push_back(q);
          if (carries && j <= 29 && (ad.hasT >> j & 1)) marks[ad.T[j]].push_back(q);
        }
      }
  wwm_begin.assign(M.pb.size() + 1, 0);
  for (size_t p = 0; p < M.pb.size(); p++) {
    std::sort(marks[p].begin(), marks[p].end());
    marks[p].erase(std::unique(marks[p].begin(), marks[p].end()), marks[p].end());
    wwm_begin[p + 1] = wwm_begin[p] + (uint32_t) marks[p].size();
    wwm.insert(wwm.end(), marks[p].begin(), marks[p].end());
  }
  ww_marked.assign((wwadd.size() + 63) / 64, 0);
  if (opt.ww_rearm) // nothing visited yet: any addition may decide
    for (size_t q = 0; q < wwadd.size(); q++) ww_marked[q >> 6] |= 1ULL << (q & 63);
}

// Variable of `role` in pair bit `pb` becomes s (0: unassigned, only with
// --ww-rearm); val[] still holds the old value.  A changed condition marks
// the additions that read the pair bit (mode 4: only a change the engine
// reads, so not '-' <-> '0' or '1').
void ShaProp::ww_mark_change(int pb, int role, int8_t s) {
  const PairBit &p = M.pb[pb];
  int r[3] = {val[p.f], val[p.g], val[p.d]};
  int before = ww_cond(r[0], r[1], r[2]);
  r[role] = s;
  int after = ww_cond(r[0], r[1], r[2]);
  if (opt.ww == 4) {
    before = ww_read(before);
    after = ww_read(after);
  }
  if (after != before)
    for (uint32_t i = wwm_begin[pb]; i < wwm_begin[pb + 1]; i++) ww_marked[wwm[i] >> 6] |= 1ULL << (wwm[i] & 63);
}

void ShaProp::ww_assign(int pb, int role, int8_t s) {
  ww_mark_change(pb, role, s);
  const int e = ww_of_pb[pb];
  if (e < 0) return;
  WwBits &w = wwbits[(size_t) e >> 5];
  const uint32_t m = 1u << (e & 31);
  w.k[role] |= m;
  if (s > 0) w.v[role] |= m;
}

// Visit the marked additions in order, unmarking each, until one yields a
// decision (--ww-rearm: that one stays marked; if the solver tells us of the
// decision, it marks the addition anyway).
int ShaProp::ww_decide() {
  const uint64_t t0 = ticks();
  stats.ww_calls++;
  int lit = 0;
  for (size_t i = 0; i < ww_marked.size() && !lit; i++)
    while (ww_marked[i] && !lit) {
      const uint64_t bit = ww_marked[i] & (0 - ww_marked[i]);
      const uint32_t q = (uint32_t) (i * 64 + __builtin_ctzll(bit));
      ww_marked[i] &= ~bit;
      lit = ww_visit(q);
      if (lit && opt.ww_rearm) ww_marked[i] |= bit;
    }
  if (lit) stats.ww_decisions++;
  stats.ticks_ww += ticks() - t0;
  return lit;
}

int ShaProp::ww_visit(uint32_t q) {
  const WwAdd &wa = wwadd[q];
  stats.ww_visits++;
  WwWord w[6];
  for (int k = 0; k <= wa.nin; k++) {
    const WwBits &b = wwbits[(size_t) wa.word[k]];
    const uint32_t d1 = b.k[2] & b.v[2], fg = b.k[0] & b.k[1] & d1;
    w[k].q = ~b.k[2];
    w[k].u = fg & b.v[0] & ~b.v[1];
    w[k].n = fg & ~b.v[0] & b.v[1];
    w[k].x = d1 & ~(w[k].u | w[k].n);
    if (opt.selfcheck)
      for (int j = 0; j < 32; j++) {
        const PairBit &p = M.pb[wwpb[(size_t) wa.word[k]][j]];
        const int c = ww_cond(val[p.f], val[p.g], val[p.d]);
        const uint32_t m = 1u << j;
        const int got = (w[k].q & m) ? 0 : (w[k].x & m) ? 2 : (w[k].u & m) ? 5 : (w[k].n & m) ? 6 : 1;
        if (got != (c == 3 || c == 4 ? 1 : c)) die("selfcheck: word-wise conditions differ from the trail");
      }
  }
  int idx[2];
  WwDerived out[2];
  bool dead = false;
  const int nd = ww_addition(w, wa.nin, wa.plus, opt.ww, idx, out, opt.ww_prune_hyp, &dead);
  if (nd) stats.ww_derived++;
  if (dead) stats.ww_dead++;
  // Modes 1 and 2 decide g, then f, for a refined 'u' or 'n', as this port
  // always has; the original decides d first (1 for 'u' and 'n'), which
  // matters for a '?' that becomes 'u' or 'n' (in mode 1: every '?' whose
  // low variable is 0).  Modes 3 and 4 do as the original.
  const bool dfirst = opt.ww >= 3;
  for (int i = 0; i < nd; i++) {
    if (!(wa.plus >> idx[i] & 1)) continue; // intermediate words are never decided
    const std::array<int, 32> &pbs = wwpb[(size_t) wa.word[idx[i]]];
    const WwDerived &o = out[i];
    // lowest refined bit first (--ww-msb-first: highest); per bit d, else g,
    // else f, with the values of the refined condition (gc_values_1bit)
    for (uint32_t chg = o.u | o.n | o.dash | o.x; chg;) {
      const int j = opt.ww_msb_first ? 31 - __builtin_clz(chg) : __builtin_ctz(chg);
      const uint32_t m = 1u << j;
      chg &= ~m;
      const PairBit &p = M.pb[pbs[j]];
      int c[3] = {0, 0, 0};
      if (o.x & m) c[0] = p.d;
      else if (o.dash & m) c[0] = -p.d;
      else {
        const bool u = o.u & m;
        int k = 0;
        if (dfirst) c[k++] = p.d;
        c[k++] = u ? -p.g : p.g;
        c[k] = u ? p.f : -p.f;
      }
      for (int lit : c)
        if (lit && !val[std::abs(lit)]) return lit;
    }
  }
  return 0;
}

int ShaProp::cb_propagate() {
  if (opt.char_profile) char_forward();
  if (!opt.propagate) return 0;
  uint64_t t0 = ticks();
  stats.cb_propagate_calls++;
  int res = 0;
  for (;;) {
    while (pending_head < pending.size()) {
      const Pending &p = pending[pending_head++];
      int v = p.lit < 0 ? -p.lit : p.lit;
      int8_t s = p.lit > 0 ? 1 : -1;
      if (val[v] == s) continue; // the solver got there first
      if (val[v]) {
        // The implied literal is already false: a conflict.  The solver asks
        // for this clause at once; the variable's own descriptor (it may be
        // one of our earlier propagations) must stay untouched.
        clash_lit = p.lit;
        clash_desc = p.d;
        char_clash = true; // for --char-profile: the next backtrack is this conflict's
      } else
        rdesc[v] = p.d;
      res = p.lit;
      goto done;
    }
    pending.clear();
    pending_head = 0;
    if (run_fn3()) continue;
    if (run_adders()) continue;
    if (opt.gauss && run_gauss()) continue;
    break;
  }
done:
  stats.ticks_propagate += ticks() - t0;
  return res;
}

// ---------------------------------------------------------------------------
// Imported clauses (see `import` in shaprop.hpp)
// ---------------------------------------------------------------------------
bool ShaProp::cb_has_external_clause(bool &is_forgettable) {
  is_forgettable = import_forgettable;
  // levels are tracked only by a propagator that propagates, decides or profiles
  if (!import || !lim.empty() || (!opt.propagate && !opt.decide && !opt.ww && !opt.char_profile)) return false;
  while (import->next(ext_clause)) {
    bool ok = !ext_clause.empty();
    for (int lit : ext_clause) {
      const size_t v = (size_t) (lit < 0 ? -(long) lit : (long) lit);
      if (!v || v >= M.var_pb.size() || M.var_pb[v] < 0) ok = false;
    }
    if (ok) {
      stats.imported++;
      return true;
    }
    stats.import_skipped++;
  }
  ext_clause.clear();
  return false;
}

int ShaProp::cb_add_external_clause_lit() {
  if (ext_pos < ext_clause.size()) return ext_clause[ext_pos++];
  ext_clause.clear();
  ext_pos = 0;
  return 0;
}

// ---------------------------------------------------------------------------
// --char-profile (see CharProfile in shaprop.hpp)
// ---------------------------------------------------------------------------
const CharProfile &ShaProp::char_profile() {
  if (char_pending) char_commit();
  return prof;
}

// At the first decision: the bits of the A and E words that are not fixed
// yet, the words with an open difference, and the reference's value of each.
void ShaProp::char_snapshot() {
  char_ready = true;
  prof.window = opt.char_window ? opt.char_window : 1;
  prof.reference = !opt.char_reference.empty();
  std::vector<int8_t> ref(val.size(), 0);
  for (int lit : opt.char_reference) {
    if (lit == INT_MIN) continue;
    const size_t v = (size_t) (lit < 0 ? -lit : lit);
    if (v && v < ref.size()) ref[v] = lit > 0 ? 1 : -1;
  }
  for (int stem = 0; stem < 2; stem++) {
    const std::vector<WordPB> &ws = stem ? M.E : M.A;
    for (size_t k = 0; k < ws.size(); k++) {
      int word = -1; // its place among the open words, if a difference of it is open
      for (int j = 0; j < 32 && word < 0; j++)
        if (M.pb[ws[k][j]].d && !val[M.pb[ws[k][j]].d]) word = (int) prof.words.size();
      if (word >= 0) {
        prof.words.push_back((stem ? "E" : "A") + std::to_string(k));
        char_need.push_back(0);
        char_need_xor.push_back(0);
      }
      for (int j = 0; j < 32; j++) {
        const PairBit &p = M.pb[ws[k][j]];
        if (!p.d || !p.f || !p.g) continue;
        const int dv = val[p.d], fv = val[p.f], gv = val[p.g];
        if (dv && (dv < 0 || fv || gv)) { // fixed already: the reference must agree
          const bool f1 = fv ? fv > 0 : gv < 0;
          if (ref[p.d] && ((dv > 0) != (ref[p.d] > 0) || (dv > 0 && ref[p.f] && f1 != (ref[p.f] > 0))))
            prof.ref_root_conflicts++;
          continue;
        }
        const CharBit b = {p.d, p.f, p.g, word, !dv, ref[p.d], ref[p.f]};
        if (prof.reference && (!b.rd || (b.rd > 0 && !b.rf))) prof.ref_missing++;
        char_bits.push_back(b);
        prof.bits.push_back({(stem ? "E" : "A") + std::to_string(k), j, p.d, p.f, p.g, !dv});
        prof.open_bits++;
        if (!dv) prof.xor_open_bits++;
        if (word >= 0) {
          char_need[(size_t) word]++;
          if (!dv) char_need_xor[(size_t) word]++;
        }
      }
    }
  }
  const size_t W = prof.words.size();
  prof.words_at.assign(W + 1, 0);
  prof.words_after.assign(W + 1, 0);
  prof.words_xor_at.assign(W + 1, 0);
  char_cnt.assign(W, 0);
  char_cnt_xor.assign(W, 0);
  char_when.assign(char_bits.size(), 0);
  char_seen = solver->get_statistic_value("conflicts");
}

// The open characteristic as the trail has it now.
ShaProp::CharState ShaProp::char_state() {
  CharState s;
  // trail positions up to `top` are below the highest decision level
  const uint32_t top = lim.empty() ? UINT32_MAX : lim.back();
  std::fill(char_cnt.begin(), char_cnt.end(), 0);
  std::fill(char_cnt_xor.begin(), char_cnt_xor.end(), 0);
  uint32_t oldest = UINT32_MAX; // when the oldest wrong bit became wrong
  for (size_t i = 0; i < char_bits.size(); i++) {
    const CharBit &b = char_bits[i];
    char_when[i] = 0;
    const int dv = val[b.d];
    if (!dv) continue;
    if (b.xor_open) {
      s.xor_fixed++;
      if (b.word >= 0) char_cnt_xor[(size_t) b.word]++;
    }
    const bool diff = dv > 0;
    uint32_t when = stamp[b.d], wrong_since = when;
    bool fixed = true, wrong = b.rd && diff != (b.rd > 0);
    if (diff) {
      const int fv = val[b.f], gv = val[b.g];
      if (!fv && !gv) fixed = false; // a difference without a sign
      else {
        const uint32_t sign = fv && gv ? std::min(stamp[b.f], stamp[b.g]) : fv ? stamp[b.f] : stamp[b.g];
        if (sign > when) when = sign;
        const bool f1 = fv ? fv > 0 : gv < 0;
        if (!wrong && b.rd && b.rf && f1 != (b.rf > 0)) {
          wrong = true;
          wrong_since = when;
        }
      }
    }
    if (fixed) {
      s.fixed++;
      char_when[i] = when;
      if (when <= top) s.below++;
      if (b.word >= 0) char_cnt[(size_t) b.word]++;
    }
    if (wrong) {
      s.wrong++;
      if (wrong_since < oldest) oldest = wrong_since;
    }
  }
  for (size_t w = 0; w < char_cnt.size(); w++) {
    s.words += char_cnt[w] == char_need[w];
    s.words_xor += char_cnt_xor[w] == char_need_xor[w];
  }
  if (!s.wrong) s.good = prof.open_bits; // nothing wrong: the last bucket
  else
    for (uint32_t when : char_when) s.good += when && when < oldest;
  return s;
}

// A backtrack begins.  It is a conflict's first one if CaDiCaL has counted a
// conflict since the last callback, or cb_propagate returned a false literal.
void ShaProp::char_backtrack_begin() {
  if (!char_ready) return;
  const int64_t c = solver->get_statistic_value("conflicts");
  if (c != char_seen || char_clash) {
    if (char_pending) char_commit(); // the conflict before, with no callback between the two
    if (char_clash) prof.clashes++;
    char_at = char_state();
    while (char_dump_next < opt.char_dump_at.size() && opt.char_dump_at[char_dump_next] < prof.conflicts) char_dump_next++;
    if (char_dump_next < opt.char_dump_at.size() && opt.char_dump_at[char_dump_next] == prof.conflicts) char_dump(c);
    char_pending = true;
  } else if (char_pending)
    prof.continued++;
  else
    prof.other_backtracks++;
  char_seen = c;
  char_clash = false;
}

// The search moves on.  CaDiCaL asks for propagation after every round of
// unit propagation that found no conflict, so the backtracks of the sampled
// conflict are over; and a conflict it counts from here on is a new one
// (it also counts conflicts of its own inprocessing, which we never see).
void ShaProp::char_forward() {
  if (!char_ready) return;
  if (char_pending) char_commit();
  char_seen = solver->get_statistic_value("conflicts");
}

// The sampled conflict that is being counted now (its number is
// prof.conflicts): the trail before anything of it is undone.
void ShaProp::char_dump(int64_t solver_conflicts) {
  prof.dumps.emplace_back();
  CharProfile::Dump &d = prof.dumps.back();
  d.conflict = prof.conflicts;
  d.solver_conflicts = solver_conflicts;
  d.fixed = char_at.fixed;
  d.below = char_at.below;
  d.xor_fixed = char_at.xor_fixed;
  d.words = char_at.words;
  d.words_xor = char_at.words_xor;
  d.wrong = char_at.wrong;
  d.good = char_at.good;
  d.trail.reserve(trail_sz);
  d.since.reserve(trail_sz);
  for (uint32_t ti = 0; ti < trail_sz; ti++) {
    int v = trail_buf[ti];
    d.trail.push_back(val[v] > 0 ? v : -v);
    d.since.push_back(char_since[(size_t) v]);
  }
  d.lim = lim;
}

void ShaProp::char_commit() {
  char_pending = false;
  auto bucket = [](int k, int n) { return n ? (int) (16 * (int64_t) k / n) : 16; };
  const int N = prof.open_bits;
  const int at = bucket(char_at.fixed, N), after = bucket(char_after.fixed, N), good = bucket(char_at.good, N);
  prof.conflicts++;
  prof.fixed_at[at]++;
  prof.fixed_below[bucket(char_at.below, N)]++;
  prof.fixed_after[after]++;
  prof.xor_at[bucket(char_at.xor_fixed, prof.xor_open_bits)]++;
  prof.joint_after[at][after]++;
  prof.words_at[(size_t) char_at.words]++;
  prof.words_after[(size_t) char_after.words]++;
  prof.words_xor_at[(size_t) char_at.words_xor]++;
  if (prof.windows.empty() || prof.windows.back().n == prof.window) prof.windows.emplace_back();
  CharProfile::Window &w = prof.windows.back();
  w.n++;
  w.fixed_at[at]++;
  if (prof.reference) {
    int wb = 0; // 0, 1, 2-3, 4-7, ...
    for (int x = char_at.wrong; x; x >>= 1) wb++;
    prof.wrong[wb > 7 ? 7 : wb]++;
    if (!char_at.wrong) {
      prof.on_path++;
      w.on_path++;
    }
    prof.good_prefix[good]++;
    prof.joint_good[at][good]++;
    w.good_prefix[good]++;
  }
}

// ---------------------------------------------------------------------------
// Explanations
// ---------------------------------------------------------------------------
Mask ShaProp::mask_at(int pb, int skip_var, uint32_t bound, std::vector<Cand> *cands, int slot) const {
  if (pb == 0) return M_ZERO;
  const PairBit &p = M.pb[pb];
  const int vars[3] = {p.f, p.g, p.d};
  Mask m = M.base[pb];
  for (int r = 0; r < 3; r++) {
    int v = vars[r];
    if (!v || v == skip_var || !val[v] || stamp[v] >= bound) continue;
    m &= ROLE_MASK[r][val[v] > 0];
    if (cands) cands->push_back({v, stamp[v], (uint8_t) r, (uint8_t) slot, true});
  }
  return m;
}

// The reason may only use literals that were on the trail before the target.
static inline uint32_t reason_bound(int8_t cur, int8_t want, uint32_t st) {
  return cur == want ? st : UINT32_MAX;
}

void ShaProp::explain_fn3(uint32_t ci, int target, std::vector<int> &true_lits) {
  const Fn3Col &c = M.cols[ci];
  const int pbs[4] = {c.in[0], c.in[1], c.in[2], c.out};
  int tv = target < 0 ? -target : target;
  uint32_t bound = UINT32_MAX;
  int tslot = -1;
  Mask forbidden = 0;
  if (target) {
    bound = reason_bound(val[tv], target > 0 ? 1 : -1, stamp[tv]);
    int code = M.var_pb[tv];
    for (int k = 0; k < 4; k++)
      if (pbs[k] == (code >> 2)) tslot = k;
    if (tslot < 0) die("fn3 reason: target not in column");
    forbidden = ROLE_MASK[code & 3][target > 0 ? 0 : 1];
  }
  std::vector<Cand> cands;
  Mask m[4];
  for (int k = 0; k < 4; k++) m[k] = mask_at(pbs[k], tv, bound, &cands, k);
  auto holds = [&]() {
    unsigned r = fn3_eval_fast(c.fn, m[0], m[1], m[2], m[3]);
    if (!(r & 0xF)) return true;
    if (!target) return false;
    return (((r >> (4 * tslot)) & 15) & forbidden) == 0;
  };
  if (!holds()) die("fn3 reason does not reproduce");
  stats.reason_lits_before += cands.size();
  if (opt.minimize) {
    std::sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b) { return a.stamp > b.stamp; });
    for (size_t i = 0; i < cands.size(); i++) {
      cands[i].keep = false;
      int k = cands[i].slot;
      Mask old = m[k], nm = pbs[k] ? M_ALL : M_ZERO;
      for (const Cand &o : cands)
        if (o.keep && o.slot == k) nm &= ROLE_MASK[o.role][val[o.var] > 0];
      m[k] = nm;
      if (!holds()) { cands[i].keep = true; m[k] = old; }
    }
  }
  for (const Cand &o : cands)
    if (o.keep) true_lits.push_back(val[o.var] > 0 ? o.var : -o.var);
}

static inline Mask *slot_ptr(AdderMasks &am, int slot) {
  int j = slot >> 3, s = slot & 7;
  return s < 5 ? &am.op[s][j] : s == 5 ? &am.z[j] : s == 6 ? &am.t[j] : &am.T[j];
}

void ShaProp::explain_adder(uint32_t a, int lo, int hi, int target, int hint_col, std::vector<int> &true_lits) {
  const FastAdder &fa = fadders[a];
  const int n = fa.n;
  const uint32_t hasT = fa.hasT;
  const uint8_t neg = fa.neg;
  Scratch &X = ex;
  int tv = target < 0 ? -target : target;
  uint32_t bound = UINT32_MAX;
  int tslot = -1;
  Mask forbidden = M_ALL;
  if (target) {
    bound = reason_bound(val[tv], target > 0 ? 1 : -1, stamp[tv]);
    const int code = M.var_pb[tv];
    const uint32_t tpb = (uint32_t) (code >> 2);
    forbidden = ROLE_MASK[code & 3][target > 0 ? 0 : 1];
    auto find_in_col = [&](int j) -> int {
      const FastAdder::Col &c = fa.col[j];
      int res = -1;
      for (int k = 0; k < n; k++)
        if (c.op[k] == tpb) res = j * 8 + k;
      if (c.z == tpb) res = j * 8 + 5;
      else if (c.t == tpb) res = j * 8 + 6;
      else if (c.T == tpb) res = j * 8 + 7;
      return res;
    };
    if ((unsigned) hint_col < 32u) tslot = find_in_col(hint_col);
    for (int j = 0; j < 32 && tslot < 0; j++) tslot = find_in_col(j);
    if (tslot < 0) die("adder reason: target is not part of the addition");
  }
  X.am.n = n;
  X.am.hasT = hasT;
  // Masks as they were when the target was propagated, loaded column by
  // column on demand.  The target's own cell is restricted to the values the
  // literal excludes: "the window implies the target" then reads "the window
  // is infeasible", which needs only forward passes.
  int ld_lo = 32, ld_hi = -1;
  uint64_t P_init[32], OK_init[32];
  auto cell_mask = [&](int j, int s) -> Mask {
    Mask m = X.base_m[j][s];
    const uint8_t km = X.keep[j][s];
    if (km & 1) m &= X.rmask[j][s][0];
    if (km & 2) m &= X.rmask[j][s][1];
    if (km & 4) m &= X.rmask[j][s][2];
    return m;
  };
  auto colP = [&](int j) -> uint64_t {
    uint64_t S = n >= 2 ? TAB.sum2[X.am.op[0][j] | (X.am.op[1][j] << 4)] : sum_add(1ULL, X.am.op[0][j]);
    for (int k = 2; k < n; k++) S = sum_add(S, X.am.op[k][j]);
    return S;
  };
  auto colOK = [&](int j) -> uint64_t {
    return ok_totals(X.am.z[j], X.am.t[j], ((hasT >> j) & 1u) ? X.am.T[j] : M_ZERO);
  };
  auto load_col = [&](int j) {
    const FastAdder::Col &col = fa.col[j];
    const uint32_t pbs[8] = {col.op[0], col.op[1], col.op[2], col.op[3], col.op[4], col.z, col.t, col.T};
    for (int s = 0; s < 8; s++) {
      X.cnt[j][s] = 0;
      X.keep[j][s] = 0;
      if (s >= n && s < 5) continue;
      const int pb = (int) pbs[s];
      const bool rev = s < 5 && (((neg >> s) & 1u) != 0);
      Mask bm = (s == 7 && !((hasT >> j) & 1u)) ? M_ZERO : M.base[pb];
      if (j * 8 + s == tslot) bm &= forbidden;
      if (rev) bm = REV4[bm];
      X.base_m[j][s] = bm;
      Mask cur = bm;
      if (pb) {
        const PairBit &p = M.pb[pb];
        const int vars[3] = {p.f, p.g, p.d};
        int c = 0;
        for (int r = 0; r < 3; r++) {
          const int v = vars[r];
          if (!v || v == tv || !val[v] || stamp[v] >= bound) continue;
          X.var[j][s][c] = v;
          X.st[j][s][c] = stamp[v];
          Mask rm = ROLE_MASK[r][val[v] > 0];
          if (rev) rm = REV4[rm];
          X.rmask[j][s][c] = rm;
          cur &= rm;
          c++;
        }
        X.cnt[j][s] = (uint8_t) c;
        X.keep[j][s] = (uint8_t) ((1u << c) - 1u);
      }
      *slot_ptr(X.am, j * 8 + s) = cur;
    }
    P_init[j] = colP(j);
    OK_init[j] = colOK(j);
  };
  auto ensure = [&](int L, int H) {
    int l = L >= 2 ? L - 2 : 0;
    if (ld_hi < ld_lo) {
      for (int j = l; j <= H; j++) load_col(j);
      ld_lo = l; ld_hi = H;
      return;
    }
    while (ld_lo > l) load_col(--ld_lo);
    while (ld_hi < H) load_col(++ld_hi);
  };
  auto holds = [&](int L, int H) {
    ensure(L, H);
    stats.explain_filter_calls++;
    uint64_t F = 1;
    if (L > 0) {
      Mask bT2 = (L >= 2 && ((hasT >> (L - 2)) & 1u)) ? X.am.T[L - 2] : M_ZERO;
      Mask bp = ((hasT >> (L - 1)) & 1u) ? X.am.T[L - 1] : M_ZERO;
      F = boundary_states(X.am.t[L - 1], bT2, bp);
    }
    for (int j = L; j <= H && F; j++) F = step_fwd(F, P_init[j], OK_init[j]);
    return F == 0;
  };
  int L = lo, H = hi;
  if (!opt.minimize || hi == lo) {
    if (!holds(L, H)) die("adder reason does not reproduce");
  } else if (target) {
    // smallest window around the target's column that still implies it
    const int jt = tslot >> 3;
    int l = jt, h = jt, r = 1;
    while (!holds(l, h)) {
      if (l == lo && h == hi) die("adder reason does not reproduce");
      l = jt - r < lo ? lo : jt - r;
      h = jt + r > hi ? hi : jt + r;
      r *= 2;
    }
    int x = l, y = jt;
    while (x < y) {
      int mid = (x + y + 1) / 2;
      if (holds(mid, h)) x = mid; else y = mid - 1;
    }
    l = x;
    x = jt; y = h;
    while (x < y) {
      int mid = (x + y) / 2;
      if (holds(l, mid)) y = mid; else x = mid + 1;
    }
    L = l; H = x;
  } else {
    if (!holds(lo, hi)) die("adder conflict does not reproduce");
    int x = lo, y = hi; // smallest upper end that is still a conflict
    while (x < y) {
      int mid = (x + y) / 2;
      if (holds(lo, mid)) y = mid; else x = mid + 1;
    }
    H = x;
    x = lo; y = H; // largest lower end
    while (x < y) {
      int mid = (x + y + 1) / 2;
      if (holds(mid, H)) x = mid; else y = mid - 1;
    }
    L = x;
  }
  stats.reason_window_cols += (uint64_t) (H - L + 1);
  ensure(L, H);
  const int first = L >= 2 ? L - 2 : 0;
  auto readable = [&](int j, int s) {
    return (j >= L && j <= H) || (j == L - 1 && (s == 6 || s == 7)) || (j == L - 2 && s == 7);
  };
  // candidates the window can read, newest first (packed into uint64_t for fast sort)
  uint64_t order[3 * 8 * 34];
  int nord = 0;
  for (int j = first; j <= H; j++)
    for (int s = 0; s < 8; s++) {
      if (!readable(j, s)) { X.cnt[j][s] = 0; X.keep[j][s] = 0; continue; }
      const uint8_t c = X.cnt[j][s];
      for (int i = 0; i < c; i++)
        order[nord++] = ((uint64_t) X.st[j][s][i] << 16) | ((uint64_t) j << 8) | ((uint64_t) s << 3) | (uint64_t) i;
    }
  stats.reason_lits_before += (uint64_t) nord;
  if (opt.minimize && nord) {
    std::sort(order, order + nord, std::greater<uint64_t>());
    auto bstates = [&]() -> uint64_t {
      if (L == 0) return 1;
      Mask bT2 = (L >= 2 && ((hasT >> (L - 2)) & 1u)) ? X.am.T[L - 2] : M_ZERO;
      Mask bp = ((hasT >> (L - 1)) & 1u) ? X.am.T[L - 1] : M_ZERO;
      return boundary_states(X.am.t[L - 1], bT2, bp);
    };
    // Fb[j]: carry states before column j under the kept literals; c0 is the
    // first index where it is empty (exists: the window is infeasible).
    uint64_t Fb[34], P[32], OK[32], tmp[34];
    for (int j = L; j <= H; j++) { P[j] = P_init[j]; OK[j] = OK_init[j]; }
    Fb[L] = bstates();
    int c0 = L;
    while (Fb[c0]) {
      if (c0 > H) die("adder reason: window became feasible");
      Fb[c0 + 1] = step_fwd(Fb[c0], P[c0], OK[c0]);
      c0++;
    }
    for (int q = 0; q < nord; q++) {
      const uint64_t key = order[q];
      const int j = (int) ((key >> 8) & 0xFFu);
      const int s = (int) ((key >> 3) & 7u);
      const int i = (int) (key & 7u);
      const bool bnd = j < L;
      const int col = bnd ? L : j;
      Mask *mp = slot_ptr(X.am, j * 8 + s), old = *mp;
      const uint8_t bit = (uint8_t) (1u << i);
      X.keep[j][s] &= (uint8_t) ~bit;
      const Mask nm = cell_mask(j, s);
      if (nm == old) continue; // the other literals fix this cell already
      *mp = nm;
      if (!bnd && col >= c0) {
        // the contradiction is complete below this column: not needed
        if (s < 5) P[col] = colP(col); else OK[col] = colOK(col);
        continue;
      }
      stats.explain_filter_calls++;
      uint64_t Pn = P[col], OKn = OK[col], F;
      int nc0 = -1;
      if (bnd) {
        F = bstates();
        tmp[L] = F;
        if (!F) nc0 = L;
      } else {
        F = Fb[col];
        if (s < 5) Pn = colP(col); else OKn = colOK(col);
      }
      int upto = -1; // tmp[] is valid up to here; beyond, Fb[] is unchanged
      if (nc0 < 0) {
        F = step_fwd(F, Pn, OKn);
        tmp[col + 1] = F;
        if (!F) nc0 = col + 1;
        else if (col + 1 < c0 && F == Fb[col + 1]) { nc0 = c0; upto = col + 1; }
        else {
          for (int jj = col + 1; jj <= H; jj++) {
            F = step_fwd(F, P[jj], OK[jj]);
            tmp[jj + 1] = F;
            if (!F) { nc0 = jj + 1; break; }
            if (jj + 1 < c0 && F == Fb[jj + 1]) { nc0 = c0; upto = jj + 1; break; }
          }
        }
      }
      if (nc0 < 0) { // feasible without this literal: it is needed
        X.keep[j][s] |= bit;
        *mp = old;
        continue;
      }
      if (bnd) Fb[L] = tmp[L];
      const int last = upto >= 0 ? upto : nc0;
      for (int k = col + 1; k <= last; k++) Fb[k] = tmp[k];
      P[col] = Pn; OK[col] = OKn;
      c0 = nc0;
    }
  }
  for (int j = first; j <= H; j++)
    for (int s = 0; s < 8; s++) {
      uint8_t km = X.keep[j][s];
      while (km) {
        const int i = __builtin_ctz((unsigned) km);
        km &= (uint8_t) (km - 1);
        const int v = X.var[j][s][i];
        true_lits.push_back(val[v] > 0 ? v : -v);
      }
    }
}

void ShaProp::finish_conflict(std::vector<int> &true_lits) {
  if (true_lits.empty()) die("conflict without any assigned literal");
  size_t best = 0;
  for (size_t i = 1; i < true_lits.size(); i++)
    if (stamp[std::abs(true_lits[i])] > stamp[std::abs(true_lits[best])]) best = i;
  stored_clause.clear();
  for (int a : true_lits) stored_clause.push_back(-a);
  clear_queues();
  Desc d;
  d.type = RD_STORED;
  pending.push_back({-true_lits[best], d});
}

void ShaProp::conflict_fn3(uint32_t ci) {
  uint64_t t0 = ticks();
  explain_tl.clear();
  explain_fn3(ci, 0, explain_tl);
  finish_conflict(explain_tl);
  stats.ticks_explain += ticks() - t0;
}

void ShaProp::conflict_adder(uint32_t a, int lo, int hi) {
  uint64_t t0 = ticks();
  explain_tl.clear();
  explain_adder(a, lo, hi, 0, -1, explain_tl);
  finish_conflict(explain_tl);
  stats.ticks_explain += ticks() - t0;
}

void ShaProp::build_reason(int lit) {
  uint64_t t0 = ticks();
  int v = lit < 0 ? -lit : lit;
  const bool clash = lit == clash_lit;
  const Desc d = clash ? clash_desc : rdesc[v];
  if (clash) clash_lit = 0;
  rbuf.clear();
  if (d.type == RD_STORED) {
    rbuf = stored_clause;
  } else {
    explain_tl.clear();
    if (d.type == RD_FN3) explain_fn3(d.id, lit, explain_tl);
    else if (d.type == RD_ADD) {
      explain_adder(d.id, d.lo, d.hi, lit, (int) d.col, explain_tl);
      if (d.hi > d.lo) stats.reason_chain++;
    } else if (d.type == RD_GAUSS) {
      int code = M.var_pb[v];
      uint32_t bound = reason_bound(val[v], lit > 0 ? 1 : -1, stamp[v]);
      gauss_lits(d.id, d.col, d.aux, code >> 2, bound, explain_tl);
    } else die("asked for the reason of a literal this propagator did not set");
    for (int a : explain_tl) rbuf.push_back(-a);
    rbuf.push_back(lit);
  }
  stats.reasons++;
  stats.reason_lits += rbuf.size();
  if (audit) {
    audit->insert(audit->end(), rbuf.begin(), rbuf.end());
    audit->push_back(0);
  }
  stats.ticks_explain += ticks() - t0;
}

int ShaProp::cb_add_reason_clause_lit(int propagated_lit) {
  if (rlit != propagated_lit) {
    build_reason(propagated_lit);
    rlit = propagated_lit;
    rpos = 0;
  }
  if (rpos < rbuf.size()) return rbuf[rpos++];
  rlit = 0;
  return 0;
}

} // namespace shaman
