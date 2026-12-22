#include "shaprop.hpp"
#include "shaman_fiber_engine.hpp"
#include "spectral_prior.hpp"
#include "weightcraft_heuristic.hpp"
#define weightcraft weightcraft_v2
#include "weightcraft_v2_distilled.hpp"
#undef weightcraft
#include "sha_nnue_cf_weights.hpp"
#include "wordwise.hpp"
#include <algorithm>
#include <array>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#endif

namespace shaman {

static inline uint64_t ticks() {
#if defined(__x86_64__) || defined(_M_X64)
  return __rdtsc();
#elif defined(__aarch64__)
  uint64_t v; asm volatile("mrs %0, cntvct_el0" : "=r"(v)); return v;
#else
  return 0;
#endif
}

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
  static_dphase.assign(nv, -1);
  static_forced_phase.assign(nv, 0);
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
  if (M.is_quotient) {
    for (size_t c = 0; c < M.cols.size(); c++) { col_inq[c] = 1; colq_buf[colq_sz++] = (uint32_t) c; }
    for (size_t a = 0; a < M.adders.size(); a++) { add_inq[a] = 1; addq_buf[addq_sz++] = (uint32_t) a; }
  } else if (M.q_pb_start > 0) {
    for (size_t c = M.q_col_start; c < M.cols.size(); c++) { col_inq[c] = 1; colq_buf[colq_sz++] = (uint32_t) c; }
    for (size_t a = M.q_add_start; a < M.adders.size(); a++) { add_inq[a] = 1; addq_buf[addq_sz++] = (uint32_t) a; }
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
  if (opt.dir == PincerDir::WORDWISE_PINCER && opt.ww == 0) opt.ww = 4;
  if (opt.ww < 3) opt.ww_bt_clear = opt.ww_msb_first = opt.ww_rearm = opt.ww_prune_hyp = false;
  if (opt.ww_rearm) opt.ww_bt_clear = false;
  if (opt.ww) ww_init();

  if (opt.dir == PincerDir::ENTROPY_PINCER) {
    pb_ae_step.assign(M.pb.size(), -1);
    for (int s = 0; s < M.steps; ++s) {
      for (int j = 0; j < 32; ++j) {
        const int pa = M.A[(size_t) s + 4][j];
        const int pe = M.E[(size_t) s + 4][j];
        if (pa > 0 && (size_t) pa < pb_ae_step.size() && pb_ae_step[(size_t) pa] < 0) pb_ae_step[(size_t) pa] = (int8_t) s;
        if (pe > 0 && (size_t) pe < pb_ae_step.size() && pb_ae_step[(size_t) pe] < 0) pb_ae_step[(size_t) pe] = (int8_t) s;
      }
    }
    step_ent_mb.assign((size_t) M.steps, 0);
  }

  // Initialize Lean-4 signed-delta relations (--elim-e2 / --comp7)
  if (!M.deltas.empty()) {
    const size_t nd = M.deltas.size();
    fdeltas.resize(nd);
    ddirty.resize(nd);
    dstate.resize(nd);
    delta_inq.assign(nd, 0);
    deltaq_buf.assign(nd, 0);
    deltaq_sz = 0;
    std::vector<std::vector<uint32_t>> du(M.pb.size());
    for (size_t d = 0; d < nd; d++) {
      const DeltaRel &dr = M.deltas[d];
      FastDelta &fd = fdeltas[d];
      fd.n = (uint8_t) dr.n;
      fd.neg = dr.neg;
      fd.kind = dr.kind;
      for (int j = 0; j < 32; j++) {
        for (int k = 0; k < 10; k++) {
          const uint32_t pb = (k < dr.n) ? (uint32_t) dr.op[k][j] : 0u;
          fd.col[j].op[k] = pb;
          if (pb) du[pb].push_back(((uint32_t) d << 5) | (uint32_t) j);
        }
      }
      ddirty[d] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
      DeltaState &ds = dstate[d];
      for (int j = 0; j <= 32; j++) ds.F[j] = ds.A[j] = 0;
      for (int j = 0; j < 32; j++) ds.S[j] = ds.lastF[j] = ds.lastA1[j] = 0;
      ds.F[0] = 1ULL << 9; // carry 0 (offset +9, supports n <= 10)
      if (M.is_quotient || dr.is_q) {
        delta_inq[d] = 1;
        deltaq_buf[deltaq_sz++] = (uint32_t) d;
      }
    }
    pb_delta_begin.assign(M.pb.size() + 1, 0);
    for (size_t i = 0; i < M.pb.size(); i++) {
      std::sort(du[i].begin(), du[i].end());
      du[i].erase(std::unique(du[i].begin(), du[i].end()), du[i].end());
      pb_delta_begin[i + 1] = pb_delta_begin[i] + (uint32_t) du[i].size();
      pb_delta.insert(pb_delta.end(), du[i].begin(), du[i].end());
    }
  }
  if (opt.joint_mc) joint_init();
  if (opt.joint_delta) joint_delta_init();
  if (opt.gauss_stride2) stride2_init();

  // Exact O(1) 6-operand derived virtual EW adders (--ew-adder)
  if (!M.ews.empty()) {
    const size_t ne = M.ews.size();
    fews.resize(ne);
    ewdirty.resize(ne);
    ewstate.resize(ne);
    ew_inq.assign(ne, 0);
    ewq_buf.assign(ne, 0);
    ewq_sz = 0;
    std::vector<std::vector<uint32_t>> eu(M.pb.size());
    for (size_t e = 0; e < ne; e++) {
      const EwRel &er = M.ews[e];
      FastEw &fe = fews[e];
      for (int j = 0; j < 32; j++) {
        for (int k = 0; k < 6; k++) {
          const uint32_t pb = (uint32_t) er.op[k][j];
          fe.col[j].op[k] = pb;
          if (pb) eu[pb].push_back(((uint32_t) e << 5) | (uint32_t) j);
        }
        const uint32_t zp = (uint32_t) er.z[j];
        fe.col[j].z = zp;
        if (zp) eu[zp].push_back(((uint32_t) e << 5) | (uint32_t) j);
      }
      ewdirty[e] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
      EwState &es = ewstate[e];
      for (int j = 0; j <= 32; j++) es.F[j] = es.A[j] = 0;
      for (int j = 0; j < 32; j++) { es.P[j] = es.lastF[j] = es.lastA1[j] = 0; es.lastZ[j] = 0; }
      es.F[0] = 1ULL; // carry state (0, 0)
      ew_inq[e] = 1;
      ewq_buf[ewq_sz++] = (uint32_t) e;
    }
    pb_ew_begin.assign(M.pb.size() + 1, 0);
    for (size_t i = 0; i < M.pb.size(); i++) {
      std::sort(eu[i].begin(), eu[i].end());
      eu[i].erase(std::unique(eu[i].begin(), eu[i].end()), eu[i].end());
      pb_ew_begin[i + 1] = pb_ew_begin[i] + (uint32_t) eu[i].size();
      pb_ew.insert(pb_ew.end(), eu[i].begin(), eu[i].end());
    }
  }

  // Lab B: Seismic/ETAS engine
  if (opt.seismic.active()) seismic_eng.init(M, opt.seismic);

  // Lab C: Wavefront MCAO, CDACK Carry-Knife, Polarized Bang-Bang
  need_wf = (opt.wf.mode > 0) ||
            (opt.sw.mode == SW_UNIFORM_BLEND || opt.sw.mode == SW_BANGBANG_CYCLE ||
             opt.sw.mode == SW_BANGBANG_STAGNATION);
  need_ck = (opt.ck.mode > 0) || (opt.sw.mode != SW_NONE);
  if (need_wf) {
    WavefrontOptions wfo = opt.wf;
    if (wfo.mode <= 0) {
      wfo.mode = 2; // anti/constructive carry + quiet/active Ch shutter for Bang-Bang Regimes A & B
      wfo.bt_budget = 1;
    }
    wf_eng.init(M, wfo);
  }
  if (need_ck) {
    if (opt.ck.mode == 0 && opt.sw.mode != SW_NONE && opt.ck.reason_cap == 0)
      opt.ck.reason_cap = 2;
    ck_init();
  }
  if (opt.sw.mode != SW_NONE) sw_eng.init(M, opt.sw);
  if (opt.nnue) nnue_init();

  fast_notify_ok = opt.propagate && !opt.ww && !opt.char_profile && !opt.gauss
                   && !opt.gauss_stride2 && M.ews.empty()
                   && opt.dir != PincerDir::ENTROPY_PINCER && !opt.nnue;
  save_dphase_hot = opt.decide_saving && (
      opt.decide || opt.ww || opt.wc_prior || opt.spectral_sat
      || opt.pincer_any() || opt.dir != PincerDir::DEFAULT
      || opt.sw.mode != SW_NONE || opt.wf.mode > 0 || opt.ck.mode > 0
      || opt.seismic.active());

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

inline void ShaProp::mark_delta(uint32_t d, int j) {
  const uint32_t bit = 1u << j;
  ChainDirty &cd = ddirty[d];
  cd.dirty |= bit;
  cd.fdirty |= bit;
  cd.bdirty |= bit;
  cd.bneed |= bit;
}

inline void ShaProp::delta_touch(int pb, bool queue) {
  const uint32_t b = pb_delta_begin[(size_t) pb], e = pb_delta_begin[(size_t) pb + 1];
  for (uint32_t i = b; i < e; i++) {
    const uint32_t u = pb_delta[i];
    const uint32_t d = u >> 5;
    mark_delta(d, (int) (u & 31));
    if (queue && !delta_inq[d]) {
      delta_inq[d] = 1;
      deltaq_buf[deltaq_sz++] = d;
    }
  }
}

inline void ShaProp::mark_ew(uint32_t e, int j) {
  const uint32_t bit = 1u << j;
  ChainDirty &cd = ewdirty[e];
  cd.dirty |= bit;
  cd.fdirty |= bit;
  cd.bdirty |= bit;
  cd.bneed |= bit;
}

inline void ShaProp::ew_touch(int pb, bool queue) {
  const uint32_t eb = pb_ew_begin[(size_t) pb], ee = pb_ew_begin[(size_t) pb + 1];
  for (uint32_t i = eb; i < ee; i++) {
    const uint32_t u = pb_ew[i];
    const uint32_t e = u >> 5;
    mark_ew(e, (int) (u & 31));
    if (queue && !ew_inq[e]) {
      ew_inq[e] = 1;
      ewq_buf[ewq_sz++] = e;
    }
  }
}

inline void ShaProp::joint_touch(int pb) {
  const uint32_t b = pb_joint_begin[(size_t) pb], e = pb_joint_begin[(size_t) pb + 1];
  for (uint32_t i = b; i < e; i++) {
    const uint32_t g = pb_joint[i];
    if (!joint_inq[g]) {
      joint_inq[g] = 1;
      jointq_buf[jointq_sz++] = g;
    }
  }
}

inline void ShaProp::joint_delta_touch(int pb) {
  const uint32_t b = pb_jd_begin[(size_t) pb], e = pb_jd_begin[(size_t) pb + 1];
  for (uint32_t i = b; i < e; i++) {
    const uint32_t g = pb_jd[i];
    if (!jd_inq[g]) {
      jd_inq[g] = 1;
      jdq_buf[jdq_sz++] = g;
    }
  }
}

inline void ShaProp::stride2_touch(int pb) {
  const uint32_t b = pb_s2_begin[(size_t) pb], e = pb_s2_begin[(size_t) pb + 1];
  for (uint32_t i = b; i < e; i++) {
    const uint32_t c = pb_s2[i];
    if (!s2_inq[c]) {
      s2_inq[c] = 1;
      s2q_buf[s2q_sz++] = c;
    }
  }
}

inline void ShaProp::touch(int pb) {
  if (__builtin_expect(opt.gauss, 0)) sys_touch(pb);
  if (__builtin_expect(opt.gauss_stride2, 0)) stride2_touch(pb);
  if (__builtin_expect(opt.joint_mc, 0)) joint_touch(pb);
  if (__builtin_expect(opt.joint_delta, 0)) joint_delta_touch(pb);
  if (__builtin_expect(!M.deltas.empty(), 0)) delta_touch(pb, true);
  if (__builtin_expect(!M.ews.empty(), 0)) ew_touch(pb, true);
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
  if (__builtin_expect(!M.deltas.empty(), 0)) {
    for (uint32_t i = 0; i < deltaq_sz; i++) delta_inq[deltaq_buf[i]] = 0;
    deltaq_sz = 0;
  }
  if (__builtin_expect(!M.ews.empty(), 0)) {
    for (uint32_t i = 0; i < ewq_sz; i++) ew_inq[ewq_buf[i]] = 0;
    ewq_sz = 0;
  }
  if (__builtin_expect(opt.joint_mc, 0)) {
    for (uint32_t i = 0; i < jointq_sz; i++) joint_inq[jointq_buf[i]] = 0;
    jointq_sz = 0;
  }
  if (__builtin_expect(opt.joint_delta, 0)) {
    for (uint32_t i = 0; i < jdq_sz; i++) jd_inq[jdq_buf[i]] = 0;
    jdq_sz = 0;
  }
  if (__builtin_expect(opt.gauss_stride2, 0)) {
    for (uint32_t i = 0; i < s2q_sz; i++) s2_inq[s2q_buf[i]] = 0;
    s2q_sz = 0;
  }
  // Implied literals that were never handed to the solver would otherwise be
  // lost: their column may look unchanged at the next visit.  Make the next
  // update of that addition look at the column again.
  for (size_t i = pending_head; i < pending.size(); i++)
    if (pending[i].d.type == RD_ADD) {
      const uint32_t bit = 1u << pending[i].d.col;
      ChainDirty &cd = cdirty[pending[i].d.id];
      cd.bdirty |= bit;
      cd.bneed |= bit;
    } else if (pending[i].d.type == RD_DELTA) {
      const uint32_t bit = 1u << pending[i].d.col;
      ChainDirty &cd = ddirty[pending[i].d.id];
      cd.bdirty |= bit;
      cd.bneed |= bit;
    } else if (pending[i].d.type == RD_EW) {
      const uint32_t bit = 1u << pending[i].d.col;
      ChainDirty &cd = ewdirty[pending[i].d.id];
      cd.bdirty |= bit;
      cd.bneed |= bit;
    } else if (pending[i].d.type == RD_JOINT && !joint_inq[pending[i].d.id]) {
      joint_inq[pending[i].d.id] = 1;
      jointq_buf[jointq_sz++] = pending[i].d.id;
    } else if (pending[i].d.type == RD_JOINT_DELTA && !jd_inq[pending[i].d.id]) {
      jd_inq[pending[i].d.id] = 1;
      jdq_buf[jdq_sz++] = pending[i].d.id;
    } else if (pending[i].d.type == RD_STRIDE2 && !s2_inq[pending[i].d.id]) {
      s2_inq[pending[i].d.id] = 1;
      s2q_buf[s2q_sz++] = pending[i].d.id;
    } else if (pending[i].d.type == RD_GAUSS && !sys_dirty[pending[i].d.id]) {
      sys_dirty[pending[i].d.id] = 1;
      sysq.push_back(pending[i].d.id);
    }
  pending.clear();
  pending_head = 0;
}

void ShaProp::attach_fiber(FiberEngine *eng, int worker_id) {
  if (!eng || !eng->is_initialized()) return;
  fiber_tracker.reset(new FiberTracker(eng, worker_id));
  eng->register_observed_vars(solver);
}

bool ShaProp::cb_check_found_model(const std::vector<int> &model) {
  if (__builtin_expect(fiber_tracker != nullptr, 0))
    return fiber_tracker->check_model(model);
  return true;
}

template <bool HAS_DELTA, bool HAS_JOINT, bool HAS_JD, bool SAVE_DPHASE>
void ShaProp::notify_assignment_fast(const std::vector<int> &lits) {
  const uint64_t t0 = ticks();
  const size_t nv = val.size();
  const int * __restrict__ var_pb = M.var_pb.data();
  int8_t * __restrict__ vp = val.data();
  int8_t * __restrict__ dp = dphase.data();
  uint32_t * __restrict__ stp = stamp.data();
  int * __restrict__ tbuf = trail_buf.data();
  Mask * __restrict__ msk = mask.data();
  uint8_t * __restrict__ pbb = pb_bits.data();
  const PbUseSpan * __restrict__ pbu = pb_use.data();
  const uint16_t * __restrict__ pbc = pb_col.data();
  const uint16_t * __restrict__ pba = pb_add.data();
  uint8_t * __restrict__ cinq = col_inq.data();
  uint32_t * __restrict__ cq = colq_buf.data();
  uint8_t * __restrict__ ainq = add_inq.data();
  uint32_t * __restrict__ aq = addq_buf.data();
  uint32_t tsz = trail_sz;
  uint32_t csz = colq_sz;
  uint32_t asz = addq_sz;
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
    if constexpr (SAVE_DPHASE) dp[v] = s;
    tbuf[tsz++] = v;
    stp[v] = tsz;
    nnot++;
    const int pb = code >> 2;
    const int role = code & 3;
    const bool pos = s > 0;
    pbb[pb] |= (uint8_t) ((pos ? 2 : 1) << (2 * role));
    const Mask oldm = msk[pb];
    const Mask nm = oldm & ROLE_MASK[role][pos];
    if (nm != oldm) {
      msk[pb] = nm;
      if constexpr (HAS_JOINT) joint_touch(pb);
      if constexpr (HAS_JD) joint_delta_touch(pb);
      if constexpr (HAS_DELTA) delta_touch(pb, true);
      const PbUseSpan s0 = pbu[pb], s1 = pbu[pb + 1];
      for (uint32_t i = s0.cb; i < s1.cb; i++) {
        const uint32_t c = pbc[i];
        if (!cinq[c]) { cinq[c] = 1; cq[csz++] = c; }
      }
      for (uint32_t i = s0.ab; i < s1.ab; i++) {
        const uint32_t u = pba[i];
        const uint32_t a = u >> 5;
        mark(a, (int) (u & 31));
        if (!ainq[a]) { ainq[a] = 1; aq[asz++] = a; }
      }
    }
  }
  trail_sz = tsz;
  colq_sz = csz;
  addq_sz = asz;
  stats.notified += nnot;
  stats.ticks_notify += ticks() - t0;
}

void ShaProp::notify_assignment(const std::vector<int> &lits) {
  if (__builtin_expect(fiber_tracker != nullptr, 0))
    fiber_tracker->notify_assignment(lits);
  if (!opt.propagate && !opt.decide && !opt.ww && !opt.char_profile
      && !opt.wc_prior && !opt.spectral_sat && opt.dir == PincerDir::DEFAULT
      && !opt.pincer_any() && !opt.seismic.active() && !need_wf && !need_ck
      && opt.sw.mode == SW_NONE && !opt.automod_sha_carry_phase && !opt.nnue) return;
  if (__builtin_expect(fast_notify_ok, 1)) {
    const bool hd = !M.deltas.empty();
    const bool hj = opt.joint_mc;
    const bool hjd = opt.joint_delta;
    if (!hd && !hj && !hjd) {
      if (save_dphase_hot) notify_assignment_fast<false, false, false, true>(lits);
      else notify_assignment_fast<false, false, false, false>(lits);
      return;
    }
    if (hd && hj && hjd) {
      if (save_dphase_hot) notify_assignment_fast<true, true, true, true>(lits);
      else notify_assignment_fast<true, true, true, false>(lits);
      return;
    }
    if (hd && !hj && !hjd) {
      if (save_dphase_hot) notify_assignment_fast<true, false, false, true>(lits);
      else notify_assignment_fast<true, false, false, false>(lits);
      return;
    }
  }
  uint64_t t0 = ticks();
  const size_t nv = val.size();
  const int * __restrict__ var_pb = M.var_pb.data();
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
    if (nm != mask[pb]) {
      if (opt.dir == PincerDir::ENTROPY_PINCER && (size_t) pb < pb_ae_step.size()) {
        const int s_ent = pb_ae_step[(size_t) pb];
        if (s_ent >= 0 && (size_t) s_ent < step_ent_mb.size()) {
          static constexpr int32_t ENT_MB[5] = {0, 0, 1000, 1585, 2000};
          step_ent_mb[(size_t) s_ent] += ENT_MB[__builtin_popcount((unsigned) nm)]
                                       - ENT_MB[__builtin_popcount((unsigned) mask[pb])];
        }
      }
      mask[pb] = nm;
      if (__builtin_expect(opt.nnue, 0)) {
        const int16_t c = pb_nnue_cell[(size_t) pb];
        if (c >= 0) {
          const uint64_t tn0 = ticks();
          const int t = (int) c / 96;
          const int rem = (int) c - t * 96;
          nnue_board->set_cell_shaman_mask(t, rem >> 5, rem & 31, nm);
          stats.nnue_updates++;
          stats.ticks_nnue_update += ticks() - tn0;
        }
      }
      touch(pb);
    }
  }
  stats.ticks_notify += ticks() - t0;
}

void ShaProp::notify_new_decision_level() {
  if (__builtin_expect(fiber_tracker != nullptr, 0))
    fiber_tracker->notify_new_decision_level();
  if (!opt.propagate && !opt.decide && !opt.ww && !opt.char_profile
      && !opt.wc_prior && !opt.spectral_sat && opt.dir == PincerDir::DEFAULT
      && !opt.pincer_any() && !opt.seismic.active() && !need_wf && !need_ck
      && opt.sw.mode == SW_NONE && !opt.automod_sha_carry_phase && !opt.nnue) return;
  // the first decision: what is open now is the open characteristic
  if (opt.char_profile && !char_ready) char_snapshot();
  lim.push_back(trail_sz);
  if (__builtin_expect(opt.nnue, 0)) {
    const uint64_t tn0 = ticks();
    nnue_board->push_level();
    stats.ticks_nnue_update += ticks() - tn0;
  }
}

template <bool HAS_DELTA>
void ShaProp::notify_backtrack_fast(size_t new_level) {
  const uint64_t t0 = ticks();
  const size_t old_level = lim.size();
  int popped_dec_var = 0;
  if (__builtin_expect(need_ck, 0) && !lim.empty() && lim.back() < trail_sz)
    popped_dec_var = trail_buf[lim.back()];
  const uint32_t target = lim[new_level];
  const int * __restrict__ var_pb = M.var_pb.data();
  const int * __restrict__ tdata = trail_buf.data();
  int8_t * __restrict__ vp = val.data();
  uint8_t * __restrict__ pbb = pb_bits.data();
  Mask * __restrict__ msk = mask.data();
  const Mask * __restrict__ bmsk = M.base.data();
  const PbUseSpan * __restrict__ pbu = pb_use.data();
  const uint16_t * __restrict__ pba = pb_add.data();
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
      if constexpr (HAS_DELTA) delta_touch(pb, false);
      const uint32_t ab = pbu[pb].ab, ae = pbu[pb + 1].ab;
      for (uint32_t i = ab; i < ae; i++) {
        const uint32_t u = pba[i];
        mark(u >> 5, (int) (u & 31));
      }
    }
  }
  trail_sz = target;
  lim.resize(new_level);
  dnext = 0;
  dir_dnext = 0;
  pincer_dnext = 0;
  if (__builtin_expect(opt.seismic.active(), 0)) seismic_eng.on_backtrack(new_level);
  if (__builtin_expect(need_wf, 0)) wf_eng.on_backtrack(new_level);
  if (__builtin_expect(need_ck, 0)) ck_on_backtrack(old_level, new_level, popped_dec_var);
  if (__builtin_expect(opt.sw.mode != SW_NONE, 0)) sw_eng.on_backtrack(new_level, trail_sz, stats.sw);
  clear_queues();
  stats.backtracks++;
  stats.ticks_notify += ticks() - t0;
}

void ShaProp::notify_backtrack(size_t new_level) {
  if (__builtin_expect(fiber_tracker != nullptr, 0))
    fiber_tracker->notify_backtrack(new_level);
  if (!opt.propagate && !opt.decide && !opt.ww && !opt.char_profile
      && !opt.wc_prior && !opt.spectral_sat && opt.dir == PincerDir::DEFAULT
      && !opt.pincer_any() && !opt.seismic.active() && !need_wf && !need_ck
      && opt.sw.mode == SW_NONE && !opt.automod_sha_carry_phase && !opt.nnue) return;
  if (new_level >= lim.size()) return;
  if (__builtin_expect(fast_notify_ok && !opt.gauss, 1)) {
    if (M.deltas.empty()) notify_backtrack_fast<false>(new_level);
    else notify_backtrack_fast<true>(new_level);
    return;
  }
  uint64_t t0 = ticks();
  const size_t old_level = lim.size();
  int popped_dec_var = 0;
  if (__builtin_expect(need_ck, 0) && !lim.empty() && lim.back() < trail_sz)
    popped_dec_var = trail_buf[lim.back()];
  const uint32_t target = lim[new_level];
  const int * __restrict__ var_pb = M.var_pb.data();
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
      if (opt.dir == PincerDir::ENTROPY_PINCER && (size_t) pb < pb_ae_step.size()) {
        const int s_ent = pb_ae_step[(size_t) pb];
        if (s_ent >= 0 && (size_t) s_ent < step_ent_mb.size()) {
          static constexpr int32_t ENT_MB[5] = {0, 0, 1000, 1585, 2000};
          step_ent_mb[(size_t) s_ent] += ENT_MB[__builtin_popcount((unsigned) nm)]
                                       - ENT_MB[__builtin_popcount((unsigned) mask[pb])];
        }
      }
      mask[pb] = nm;
      if (opt.gauss) sys_touch(pb);
      if (!M.deltas.empty()) delta_touch(pb, false);
      if (!M.ews.empty()) ew_touch(pb, false);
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
  dir_dnext = 0;
  pincer_dnext = 0;
  if (__builtin_expect(opt.seismic.active(), 0)) seismic_eng.on_backtrack(new_level);
  if (__builtin_expect(need_wf, 0)) wf_eng.on_backtrack(new_level);
  if (__builtin_expect(need_ck, 0)) ck_on_backtrack(old_level, new_level, popped_dec_var);
  if (__builtin_expect(opt.sw.mode != SW_NONE, 0)) sw_eng.on_backtrack(new_level, trail_sz, stats.sw);
  if (__builtin_expect(opt.nnue, 0)) {
    const uint64_t tn0 = ticks();
    nnue_board->backtrack(new_level);
    nnue_bad_streak = 0;
    stats.ticks_nnue_update += ticks() - tn0;
  }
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
// Lean-4-certified derived signed-delta relations (--elim-e2 / --comp7)
// ---------------------------------------------------------------------------
static const uint8_t DMASK_POS[16] = {
    0, 2, 4, 6, 1, 3, 5, 7, 2, 2, 6, 6, 3, 3, 7, 7,
};
static const uint8_t DMASK_NEG[16] = {
    0, 2, 1, 3, 4, 6, 5, 7, 2, 2, 3, 3, 6, 6, 7, 7,
};
static const Mask MASK_OF_DM_POS[8] = {0x0, 0x4, 0x9, 0xD, 0x2, 0x6, 0xB, 0xF};
static const Mask MASK_OF_DM_NEG[8] = {0x0, 0x2, 0x9, 0xB, 0x4, 0x6, 0xD, 0xF};

static inline uint64_t expand_even32_u64(uint64_t x) {
  x &= 0xFFFFFFFFULL;
  x = (x | (x << 16)) & 0x0000FFFF0000FFFFULL;
  x = (x | (x << 8))  & 0x00FF00FF00FF00FFULL;
  x = (x | (x << 4))  & 0x0F0F0F0F0F0F0F0FULL;
  x = (x | (x << 2))  & 0x3333333333333333ULL;
  return (x | (x << 1)) & 0x5555555555555555ULL;
}

static inline uint64_t dm_add(uint64_t S, uint8_t dm) {
  return ((-(uint64_t) (dm & 1u) & (S >> 1))
        | (-(uint64_t) ((dm >> 1) & 1u) & S)
        | (-(uint64_t) ((dm >> 2) & 1u) & (S << 1)));
}

static inline uint64_t dm_sub(uint64_t N, uint8_t dm) {
  return (((-(uint64_t) (dm & 1u) & (N << 1))
         | (-(uint64_t) ((dm >> 1) & 1u) & N)
         | (-(uint64_t) ((dm >> 2) & 1u) & (N >> 1))) & 0x1FFFFFULL);
}

// Forward carry step for signed-delta equation (n <= 10): Fin has 19 bits
// (carries -9..+9, offset +9), S has 21 bits (operand sum -10..+10, offset +10).
static inline uint64_t delta_step_fwd(uint64_t Fin, uint64_t S) {
  if (__builtin_expect(!Fin || !S, 0)) return 0;
  uint64_t T = 0;
  if ((Fin & (Fin - 1)) == 0) {
    T = S << __builtin_ctzll(Fin);
  } else if ((S & (S - 1)) == 0) {
    T = Fin << __builtin_ctzll(S);
  } else {
    const int pf = __builtin_popcountll(Fin);
    const int ps = __builtin_popcountll(S);
    uint64_t a = (ps <= pf) ? S : Fin;
    uint64_t b = (ps <= pf) ? Fin : S;
    for (; a; a &= a - 1) T |= b << __builtin_ctzll(a);
  }
  uint64_t x = (T >> 1) & 0x5555555555555555ULL;
  x = (x | (x >> 1)) & 0x3333333333333333ULL;
  x = (x | (x >> 2)) & 0x0F0F0F0F0F0F0F0FULL;
  x = (x | (x >> 4)) & 0x00FF00FF00FF00FFULL;
  x = (x | (x >> 8)) & 0x0000FFFF0000FFFFULL;
  return (x | (x >> 16)) & 0x7FFFFULL;
}

void ShaProp::emit_delta_operands(uint32_t d, const FastDelta &fd, int j, uint64_t need_S) {
  const Mask * __restrict__ msk = mask.data();
  const FastDelta::Col &c = fd.col[j];
  const int n = fd.n;
  const uint16_t neg = fd.neg;
  Desc desc;
  desc.type = RD_DELTA; desc.id = d; desc.lo = 0; desc.hi = 31; desc.col = (uint8_t) j;
  uint8_t dm[10];
  uint64_t pre[11], need[11];
  pre[0] = 1ULL << 10;
  for (int k = 0; k < n; k++) {
    const Mask m = msk[c.op[k]];
    dm[k] = ((neg >> k) & 1u) ? DMASK_NEG[m] : DMASK_POS[m];
    pre[k + 1] = dm_add(pre[k], dm[k]);
  }
  need[n] = need_S;
  for (int k = n - 1; k >= 1; k--) need[k] = dm_sub(need[k + 1], dm[k]);
  for (int k = 0; k < n; k++) {
    if (!c.op[k]) continue;
    const uint8_t dmk = dm[k];
    uint8_t ndm = 0;
    const uint64_t pk = pre[k], nk1 = need[k + 1];
    if ((dmk & 1u) && ((pk >> 1) & nk1)) ndm |= 1u;
    if ((dmk & 2u) && (pk & nk1)) ndm |= 2u;
    if ((dmk & 4u) && ((pk << 1) & nk1)) ndm |= 4u;
    if (ndm != dmk) {
      const Mask cur = msk[c.op[k]];
      const Mask allowed = ((neg >> k) & 1u) ? MASK_OF_DM_NEG[ndm] : MASK_OF_DM_POS[ndm];
      const Mask nm = cur & allowed;
      if (nm != cur) emit((int) c.op[k], nm, desc);
    }
  }
}

int ShaProp::update_delta(uint32_t d) {
  ChainDirty &cd = ddirty[d];
  DeltaState &ds = dstate[d];
  const FastDelta &fd = fdeltas[d];
  const int n = fd.n;
  const uint16_t neg = fd.neg;
  const Mask * __restrict__ msk = mask.data();
  if (uint32_t dm_dirty = cd.dirty) {
    for (; dm_dirty; dm_dirty &= dm_dirty - 1) {
      const int j = __builtin_ctz(dm_dirty);
      const FastDelta::Col &c = fd.col[j];
      uint64_t S = 1ULL << 10;
      for (int k = 0; k < n; k++) {
        const Mask m = msk[c.op[k]];
        const uint8_t dm = ((neg >> k) & 1u) ? DMASK_NEG[m] : DMASK_POS[m];
        S = dm_add(S, dm);
      }
      ds.S[j] = S;
    }
    cd.dirty = 0;
  }
  stats.delta_evals++;
  uint32_t fd_mask = cd.fdirty;
  uint32_t bn = cd.bneed;
  if (fd_mask) {
    int j = __builtin_ctz(fd_mask);
    const int f_hi = 31 - __builtin_clz(fd_mask);
    bool inchg = true;
    for (; j <= 31; j++) {
      if (!inchg && !((fd_mask >> j) & 1u)) {
        uint32_t rest = fd_mask & (~0u << j);
        if (!rest) break;
        j = __builtin_ctz(rest);
      }
      const uint64_t nf = delta_step_fwd(ds.F[j], ds.S[j]);
      if (__builtin_expect(!nf, 0)) {
        cd.fdirty = (fd_mask & (~0u << j)) | (1u << j);
        cd.bneed = bn | (1u << j);
        stats.confl_delta++;
        if (fd.kind == '2') stats.confl_elim_e2++;
        else if (fd.kind == 'D') stats.confl_dual_e2++;
        else if (fd.kind == '7') stats.confl_comp7++;
        else stats.confl_w_elim++;
        conflict_delta(d, 0, j);
        return 2;
      }
      if (nf == ds.F[j + 1]) {
        inchg = false;
        if (j >= f_hi) break;
      } else {
        inchg = true;
        ds.F[j + 1] = nf;
        if (j < 31) bn |= 1u << (j + 1);
        else { ds.A[32] = nf; bn |= 1u << 31; }
      }
    }
    cd.fdirty = 0;
  }
  if (bn) {
    ds.A[32] = ds.F[32];
    const size_t before = pending.size();
    uint32_t bd = cd.bdirty;
    while (bn) {
      const int j = 31 - __builtin_clz(bn);
      const uint32_t jbit = 1u << j;
      bn &= ~jbit;
      const uint64_t Fj = ds.F[j], A1 = ds.A[j + 1];
      if (!(bd & jbit) && ds.lastF[j] == Fj && ds.lastA1[j] == A1) continue;
      bd &= ~jbit;
      ds.lastF[j] = Fj;
      ds.lastA1[j] = A1;
      const uint64_t Sj = ds.S[j];
      uint64_t alive_in = 0, need_S = 0;
      // Exact O(1) fast path: when all 19 carries [-9..+9] enter, all forward
      // successors survive, and Sj contains 0 plus at least one odd (-1 or +1),
      // every carry and every sum in Sj survives.
      if (A1 == ds.F[j + 1] && Fj == 0x7FFFFULL && (Sj & (1ULL << 10)) && (Sj & ((1ULL << 9) | (1ULL << 11)))) {
        alive_in = Fj;
        need_S = Sj;
      } else {
        const uint64_t valid_T = expand_even32_u64(A1) << 1;
        if ((Sj & (Sj - 1)) == 0) {
          if (Sj) {
            const int si = __builtin_ctzll(Sj);
            const uint64_t ok_f = (valid_T >> si) & Fj;
            if (ok_f) { alive_in = ok_f; need_S = Sj; }
          }
        } else if ((Fj & (Fj - 1)) == 0) {
          if (Fj) {
            const int fi = __builtin_ctzll(Fj);
            const uint64_t ok_s = (valid_T >> fi) & Sj;
            if (ok_s) { alive_in = Fj; need_S = ok_s; }
          }
        } else if (__builtin_popcountll(Sj) <= __builtin_popcountll(Fj)) {
          for (uint64_t s = Sj; s; s &= s - 1) {
            const int si = __builtin_ctzll(s);
            const uint64_t ok_f = (valid_T >> si) & Fj;
            if (ok_f) { alive_in |= ok_f; need_S |= 1ULL << si; }
          }
        } else {
          for (uint64_t f = Fj; f; f &= f - 1) {
            const int fi = __builtin_ctzll(f);
            const uint64_t ok_s = (valid_T >> fi) & Sj;
            if (ok_s) { alive_in |= 1ULL << fi; need_S |= ok_s; }
          }
        }
        if (__builtin_expect(!alive_in, 0)) die("delta carry-state sets are inconsistent");
        if (__builtin_expect((Sj & ~need_S) != 0, 0)) emit_delta_operands(d, fd, j, need_S);
      }
      if (alive_in != ds.A[j]) {
        ds.A[j] = alive_in;
        if (j > 0) bn |= 1u << (j - 1);
      }
    }
    cd.bdirty = bd;
    cd.bneed = 0;
    const uint64_t added = pending.size() - before;
    stats.props_delta += added;
    if (fd.kind == '2') stats.props_elim_e2 += added;
    else if (fd.kind == 'D') stats.props_dual_e2 += added;
    else if (fd.kind == '7') stats.props_comp7 += added;
    else stats.props_w_elim += added;
  }
  if (opt.selfcheck) check_delta(d);
  return pending.empty() ? 0 : 1;
}

void ShaProp::check_delta(uint32_t d) {
  const DeltaState &ds = dstate[d];
  const FastDelta &fd = fdeltas[d];
  uint64_t F[33], A[33], S[32];
  F[0] = 1ULL << 9;
  for (int j = 0; j < 32; j++) {
    uint64_t s = 1ULL << 10;
    for (int k = 0; k < fd.n; k++) {
      const Mask m = mask[fd.col[j].op[k]];
      s = dm_add(s, ((fd.neg >> k) & 1u) ? DMASK_NEG[m] : DMASK_POS[m]);
    }
    if (s != ds.S[j]) die("selfcheck: delta S differs");
    S[j] = s;
    F[j + 1] = delta_step_fwd(F[j], s);
    if (F[j + 1] != ds.F[j + 1]) die("selfcheck: delta F differs");
  }
  A[32] = F[32];
  for (int j = 31; j >= 0; j--) {
    const uint64_t valid_T = expand_even32_u64(A[j + 1]) << 1;
    uint64_t alive = 0;
    for (uint64_t f = F[j]; f; f &= f - 1) {
      const int fi = __builtin_ctzll(f);
      if ((valid_T >> fi) & S[j]) alive |= 1ULL << fi;
    }
    A[j] = alive;
    if (A[j] != ds.A[j]) die("selfcheck: delta A differs");
  }
}

bool ShaProp::run_deltas() {
  while (deltaq_sz) {
    const uint32_t d = deltaq_buf[--deltaq_sz];
    delta_inq[d] = 0;
    if (update_delta(d)) return true;
  }
  return false;
}

// ---------------------------------------------------------------------------
// Exact O(1) 6-operand derived virtual EW adder propagation (--ew-adder)
// ---------------------------------------------------------------------------
void ShaProp::emit_ew_operands(uint32_t e, const FastEw &fe, int j, uint64_t need_P, Mask nz) {
  const Mask * __restrict__ msk = mask.data();
  const FastEw::Col &c = fe.col[j];
  Desc desc;
  desc.type = RD_EW; desc.id = e; desc.lo = 0; desc.hi = 31; desc.col = (uint8_t) j;
  const Mask mz = msk[c.z];
  if (nz != mz) {
    const Mask nmz = (Mask) (mz & nz);
    if (nmz != mz) emit((int) c.z, nmz, desc);
  }
  uint64_t pre[7], need[7];
  Mask mop[6];
  pre[0] = 1ULL;
  for (int k = 0; k < 6; k++) {
    mop[k] = msk[c.op[k]];
    pre[k + 1] = sum_add(pre[k], mop[k]);
  }
  need[6] = need_P;
  for (int k = 5; k >= 1; k--) need[k] = sum_sub(need[k + 1], mop[k]);
  for (int k = 0; k < 6; k++) {
    if (!c.op[k]) continue;
    const Mask m = mop[k];
    Mask nm = 0;
    const uint64_t pk = pre[k], nk1 = need[k + 1];
    for (int v = 0; v < 4; v++)
      if (((m >> v) & 1) && ((pk << PAIR_SHIFT[v]) & nk1))
        nm |= (Mask) (1u << v);
    if (nm != m) emit((int) c.op[k], nm, desc);
  }
}

int ShaProp::update_ew(uint32_t e) {
  ChainDirty &cd = ewdirty[e];
  EwState &es = ewstate[e];
  const FastEw &fe = fews[e];
  const Mask * __restrict__ msk = mask.data();
  if (uint32_t dm_dirty = cd.dirty) {
    for (; dm_dirty; dm_dirty &= dm_dirty - 1) {
      const int j = __builtin_ctz(dm_dirty);
      const FastEw::Col &c = fe.col[j];
      es.P[j] = ew_col_sum(msk[c.op[0]], msk[c.op[1]], msk[c.op[2]],
                           msk[c.op[3]], msk[c.op[4]], msk[c.op[5]]);
    }
    cd.dirty = 0;
  }
  stats.ew_evals++;
  uint32_t fd_mask = cd.fdirty;
  uint32_t bn = cd.bneed;
  if (fd_mask) {
    int j = __builtin_ctz(fd_mask);
    const int f_hi = 31 - __builtin_clz(fd_mask);
    bool inchg = true;
    for (; j <= 31; j++) {
      if (!inchg && !((fd_mask >> j) & 1u)) {
        uint32_t rest = fd_mask & (~0u << j);
        if (!rest) break;
        j = __builtin_ctz(rest);
      }
      const uint64_t nf = ew_step_fwd(es.F[j], es.P[j], msk[fe.col[j].z]);
      if (__builtin_expect(!nf, 0)) {
        cd.fdirty = (fd_mask & (~0u << j)) | (1u << j);
        cd.bneed = bn | (1u << j);
        stats.confl_ew++;
        conflict_ew(e, 0, j);
        return 2;
      }
      if (nf == es.F[j + 1]) {
        inchg = false;
        if (j >= f_hi) break;
      } else {
        inchg = true;
        es.F[j + 1] = nf;
        if (j < 31) bn |= 1u << (j + 1);
        else { es.A[32] = nf; bn |= 1u << 31; }
      }
    }
    cd.fdirty = 0;
  }
  if (bn) {
    es.A[32] = es.F[32];
    const size_t before = pending.size();
    uint32_t bd = cd.bdirty;
    while (bn) {
      const int j = 31 - __builtin_clz(bn);
      const uint32_t jbit = 1u << j;
      bn &= ~jbit;
      const uint64_t Fj = es.F[j], A1 = es.A[j + 1];
      const Mask mz = msk[fe.col[j].z];
      if (!(bd & jbit) && es.lastF[j] == Fj && es.lastA1[j] == A1 && es.lastZ[j] == mz) continue;
      bd &= ~jbit;
      es.lastF[j] = Fj;
      es.lastA1[j] = A1;
      es.lastZ[j] = mz;
      const uint64_t Pj = es.P[j];
      uint64_t alive_in = 0, need_P = 0;
      Mask nz = 0;
      ew_step_bwd(Fj, Pj, mz, A1, alive_in, need_P, nz);
      if (need_P != Pj || nz != mz) emit_ew_operands(e, fe, j, need_P, nz);
      if (alive_in != es.A[j]) {
        es.A[j] = alive_in;
        if (j > 0) bn |= 1u << (j - 1);
      }
    }
    cd.bdirty = bd;
    cd.bneed = 0;
    if (pending.size() > before) {
      stats.props_ew += pending.size() - before;
      if (opt.selfcheck) check_ew(e);
      return 1;
    }
  }
  if (opt.selfcheck) check_ew(e);
  return 0;
}

void ShaProp::check_ew(uint32_t e) {
  const FastEw &fe = fews[e];
  const EwState &es = ewstate[e];
  uint64_t F[33], A[33], P[32];
  F[0] = 1ULL;
  for (int j = 0; j < 32; j++) {
    const FastEw::Col &c = fe.col[j];
    P[j] = ew_col_sum(mask[c.op[0]], mask[c.op[1]], mask[c.op[2]],
                      mask[c.op[3]], mask[c.op[4]], mask[c.op[5]]);
    if (P[j] != es.P[j]) die("selfcheck: EW P differs");
    F[j + 1] = ew_step_fwd(F[j], P[j], mask[c.z]);
    if (F[j + 1] != es.F[j + 1]) die("selfcheck: EW F differs");
  }
  A[32] = F[32];
  for (int j = 31; j >= 0; j--) {
    uint64_t alive_in = 0, need_P = 0;
    Mask nz = 0;
    ew_step_bwd(F[j], P[j], mask[fe.col[j].z], A[j + 1], alive_in, need_P, nz);
    A[j] = alive_in;
    if (A[j] != es.A[j]) die("selfcheck: EW A differs");
  }
}

bool ShaProp::run_ews() {
  while (ewq_sz) {
    const uint32_t e = ewq_buf[--ewq_sz];
    ew_inq[e] = 0;
    if (update_ew(e)) return true;
  }
  return false;
}

// ---------------------------------------------------------------------------
// Lean-4-certified Joint (Maj+Sigma0 -> A/V) & (Ch+Sigma1 -> T) Coupling
// ---------------------------------------------------------------------------
void ShaProp::joint_init() {
  jgroups.clear();
  jmask.assign(M.pb.size(), M_ALL);
  jpb_idx.assign(M.pb.size(), -1);
  std::vector<std::vector<uint32_t>> ju(M.pb.size());
  auto add_group = [&](int step, uint32_t aid, uint8_t op_sg, uint8_t op_nl, bool is_ch) {
    const StepMeta &sm = M.step_meta[(size_t) step];
    const WordPB &w = is_ch ? M.E[(size_t) step + 3] : M.A[(size_t) step + 3];
    const int r1 = is_ch ? 6 : 2, r2 = is_ch ? 11 : 13, r3 = is_ch ? 25 : 22;
    JointGroup jg;
    jg.adder_id = aid;
    jg.op_sg = op_sg;
    jg.op_nl = op_nl;
    jg.is_ch = is_ch ? 1 : 0;
    jg.step = step;
    const uint32_t gid = (uint32_t) jgroups.size();
    for (int j = 0; j < 32; j++) {
      jg.pb[j] = (uint32_t) w[j];
      jg.col_nl[j] = (uint32_t) (is_ch ? sm.ch_col[j] : sm.maj_col[j]);
      const int k1 = (j - r1) & 31, k2 = (j - r2) & 31, k3 = (j - r3) & 31;
      jg.col_sg[j][0] = (uint32_t) (is_ch ? sm.sg1_col[k1] : sm.sg0_col[k1]);
      jg.col_sg[j][1] = (uint32_t) (is_ch ? sm.sg1_col[k2] : sm.sg0_col[k2]);
      jg.col_sg[j][2] = (uint32_t) (is_ch ? sm.sg1_col[k3] : sm.sg0_col[k3]);
      jg.adder_col[j][0] = (uint8_t) j;
      jg.adder_col[j][1] = (uint8_t) k1;
      jg.adder_col[j][2] = (uint8_t) k2;
      jg.adder_col[j][3] = (uint8_t) k3;
      // Sanity check exact wiring against M.cols and M.adders
      if (M.cols[jg.col_nl[j]].in[0] != w[j]) die("joint_init: nl input mismatch");
      if (M.cols[jg.col_sg[j][0]].in[0] != w[j]
          || M.cols[jg.col_sg[j][1]].in[1] != w[j]
          || M.cols[jg.col_sg[j][2]].in[2] != w[j])
        die("joint_init: sg input mismatch");
      if (M.adders[aid].op[op_nl][j] != M.cols[jg.col_nl[j]].out
          || M.adders[aid].op[op_sg][k1] != M.cols[jg.col_sg[j][0]].out
          || M.adders[aid].op[op_sg][k2] != M.cols[jg.col_sg[j][1]].out
          || M.adders[aid].op[op_sg][k3] != M.cols[jg.col_sg[j][2]].out)
        die("joint_init: adder operand wiring mismatch");
      // Register uses of all Fn3Col inputs/outputs
      const uint32_t cs[4] = {jg.col_nl[j], jg.col_sg[j][0], jg.col_sg[j][1], jg.col_sg[j][2]};
      for (uint32_t ci : cs) {
        const Fn3Col &fc = M.cols[ci];
        for (int s = 0; s < 3; s++) if (fc.in[s]) ju[(size_t) fc.in[s]].push_back(gid);
        if (fc.out) ju[(size_t) fc.out].push_back(gid);
      }
    }
    const Adder &ad = M.adders[aid];
    for (int j = 0; j < 32; j++) {
      for (int k = 0; k < ad.n; k++) if (ad.op[k][j]) ju[(size_t) ad.op[k][j]].push_back(gid);
      if (ad.z[j]) ju[(size_t) ad.z[j]].push_back(gid);
      if (ad.t[j]) ju[(size_t) ad.t[j]].push_back(gid);
      if ((ad.hasT >> j & 1) && ad.T[j]) ju[(size_t) ad.T[j]].push_back(gid);
    }
    jgroups.push_back(jg);
  };
  for (int i = 0; i < M.steps; i++) {
    const StepMeta &sm = M.step_meta[(size_t) i];
    if (sm.add_T >= 0) add_group(i, (uint32_t) sm.add_T, 1, 2, true);
    if (sm.add_A >= 0) add_group(i, (uint32_t) sm.add_A, 1, 2, false);
    if (sm.add_V >= 0) add_group(i, (uint32_t) sm.add_V, 3, 4, false);
  }
  pb_joint_begin.assign(M.pb.size() + 1, 0);
  for (size_t i = 0; i < M.pb.size(); i++) {
    std::sort(ju[i].begin(), ju[i].end());
    ju[i].erase(std::unique(ju[i].begin(), ju[i].end()), ju[i].end());
    pb_joint_begin[i + 1] = pb_joint_begin[i] + (uint32_t) ju[i].size();
    pb_joint.insert(pb_joint.end(), ju[i].begin(), ju[i].end());
  }
  joint_inq.assign(jgroups.size(), 0);
  jointq_buf.assign(jgroups.size(), 0);
  jointq_sz = 0;
}

bool ShaProp::run_joint_mc() {
  if (!opt.chain) {
    for (uint32_t i = 0; i < jointq_sz; i++) joint_inq[jointq_buf[i]] = 0;
    jointq_sz = 0;
    return false;
  }
  const Mask * __restrict__ msk = mask.data();
  const FastFn3Col * __restrict__ fc = fcols.data();
  while (jointq_sz) {
    const uint32_t gid = jointq_buf[--jointq_sz];
    joint_inq[gid] = 0;
    const JointGroup &jg = jgroups[gid];
    const uint32_t aid = jg.adder_id;
    // Guarantee chain[aid] (F, A, P, OK) is 100% up-to-date before probing!
    if (cdirty[aid].dirty || cdirty[aid].fdirty || cdirty[aid].bneed) {
      const int ur = update_adder(aid);
      if (ur) {
        if (ur == 1 && !joint_inq[gid]) {
          joint_inq[gid] = 1;
          jointq_buf[jointq_sz++] = gid;
        }
        return true;
      }
    }
    stats.joint_evals++;
    const FastAdder &fa = fadders[aid];
    const ChainState &cs = chain[aid];
    const int n = fa.n;
    const uint8_t neg = fa.neg;
    const int fn_nl = jg.is_ch ? FN_CH : FN_MAJ;

    uint32_t j_open = 0;
    for (int j = 0; j < 32; j++) {
      const Mask mp = msk[jg.pb[j]];
      if (mp & (mp - 1)) j_open |= 1u << j;
    }
    for (; j_open; j_open &= j_open - 1) {
      const int j = __builtin_ctz(j_open);
      const uint32_t pb = jg.pb[j];
      const Mask mpb = msk[pb];

      // Fast O(1) coupling pre-filter on the 3 Sigma XOR3 columns BEFORE touching Maj/Ch.
      Mask sg_bc[3], sg_o[3];
      int sg_narrow_possible = 0;
      for (int s = 0; s < 3; s++) {
        const FastFn3Col &csg = fc[jg.col_sg[j][s]];
        const Mask o1 = msk[csg.p[(s + 1) % 3]], o2 = msk[csg.p[(s + 2) % 3]];
        sg_bc[s] = TAB.xor2[((unsigned) o1 << 4) | o2];
        sg_o[s] = msk[csg.p[3]];
        if (sg_bc[s] != 0xFu) sg_narrow_possible++;
      }
      if (!sg_narrow_possible) continue; // Sigma never narrows for any v -> no joint coupling

      const FastFn3Col &cnl = fc[jg.col_nl[j]];
      const Mask nl_b = msk[cnl.p[1]], nl_c = msk[cnl.p[2]], nl_o = msk[cnl.p[3]];

      // Quick check if fixing v in mpb narrows >= 2 of the 4 outputs (or kills any v locally)
      Mask mo_tbl[4][4]; // [v][m]: m=0 is nl, m=1..3 are sg
      uint8_t col_touched = 0;
      bool any_coupled = false;
      for (int v = 0; v < 4; v++) {
        if (!((mpb >> v) & 1u)) continue;
        const Mask sv = (Mask) (1u << v);
        const unsigned rnl = fn3_eval_fast(fn_nl, sv, nl_b, nl_c, nl_o);
        const Mask m0 = (rnl & 0xFu) ? (Mask) (rnl >> 12) : 0;
        mo_tbl[v][0] = m0;
        int narrowed = (m0 != nl_o);
        if (m0 && m0 != nl_o) col_touched |= 1u;
        for (int s = 0; s < 3; s++) {
          const Mask ms = (Mask) (sg_o[s] & TAB.xor2[((unsigned) sv << 4) | sg_bc[s]]);
          mo_tbl[v][s + 1] = ms;
          if (ms != sg_o[s]) {
            narrowed++;
            if (ms) col_touched |= (uint8_t) (1u << (s + 1));
          }
        }
        if (narrowed >= 2 || m0 == 0 || mo_tbl[v][1] == 0 || mo_tbl[v][2] == 0 || mo_tbl[v][3] == 0)
          any_coupled = true;
      }
      if (!any_coupled) continue;

      const uint8_t cols4[4] = {jg.adder_col[j][0], jg.adder_col[j][1], jg.adder_col[j][2], jg.adder_col[j][3]};
      const uint8_t slots4[4] = {jg.op_nl, jg.op_sg, jg.op_sg, jg.op_sg};
      const Mask orig4[4] = {nl_o, sg_o[0], sg_o[1], sg_o[2]};

      // Precompute sum of the other (n-1) operands once per touched column (not per candidate v!).
      uint64_t P_wo[4] = {0, 0, 0, 0};
      for (int m = 0; m < 4; m++) {
        if (!((col_touched >> m) & 1u)) continue;
        const int col = cols4[m];
        const int rep_k = slots4[m];
        const FastAdder::Col &ac = fa.col[col];
        uint64_t S = 1ULL;
        if (!neg) {
          for (int k = 0; k < n; k++) {
            if (k == rep_k) continue;
            S = sum_add(S, msk[ac.op[k]]);
          }
        } else {
          for (int k = 0; k < n; k++) {
            if (k == rep_k) continue;
            Mask mm = msk[ac.op[k]];
            if ((neg >> k) & 1u) mm = REV4[mm];
            S = sum_add(S, mm);
          }
        }
        P_wo[m] = S;
      }

      stats.joint_checks++;
      // Test each allowed pair value v in mpb against adder `aid` using exact cs.F + cs.A bounds.
      Mask surv = 0;
      for (int v = 0; v < 4; v++) {
        if (!((mpb >> v) & 1u)) continue;
        int mc[4], nm = 0;
        uint64_t mpcol[4];
        bool dead_v = false;
        for (int m = 0; m < 4; m++) {
          const Mask mv = mo_tbl[v][m];
          if (mv == 0) { dead_v = true; break; }
          if (mv != orig4[m]) {
            const Mask mm = ((neg >> slots4[m]) & 1u) ? REV4[mv] : mv;
            const uint64_t Pnew = sum_add(P_wo[m], mm);
            const int col = cols4[m];
            if (Pnew != cs.P[col]) {
              mc[nm] = col;
              mpcol[nm] = Pnew;
              nm++;
            }
          }
        }
        if (dead_v) continue;
        if (nm == 0) { surv |= (Mask) (1u << v); continue; }
        if (nm == 1) {
          const int c0 = mc[0];
          if (step_fwd(cs.F[c0], mpcol[0], cs.OK[c0]) & cs.A[c0 + 1]) surv |= (Mask) (1u << v);
          continue;
        }
        // Insertion sort small 2..4 array ascending by column index
        for (int a = 1; a < nm; a++) {
          int tc = mc[a], b = a - 1;
          uint64_t tp = mpcol[a];
          while (b >= 0 && mc[b] > tc) { mc[b + 1] = mc[b]; mpcol[b + 1] = mpcol[b]; b--; }
          mc[b + 1] = tc; mpcol[b + 1] = tp;
        }
        const int last_col = mc[nm - 1];
        uint64_t F = cs.F[mc[0]];
        int ptr = 0;
        for (int col = mc[0]; col <= last_col && F; col++) {
          uint64_t Pcol;
          if (col == mc[ptr]) Pcol = mpcol[ptr++];
          else Pcol = cs.P[col];
          F = step_fwd(F, Pcol, cs.OK[col]);
          if (col < last_col) {
            if (!(F & cs.A[col + 1])) { F = 0; break; }
            if (F == cs.F[col + 1]) {
              col = mc[ptr] - 1;
              F = cs.F[mc[ptr]];
            }
          }
        }
        if (F & cs.A[last_col + 1]) surv |= (Mask) (1u << v);
      }

      if (surv == mpb) continue;
      if (!surv) {
        stats.confl_joint++;
        conflict_joint(gid, j);
        return true;
      }
      const size_t before = pending.size();
      Desc d;
      d.type = RD_JOINT; d.id = gid; d.col = (uint8_t) j;
      emit((int) pb, surv, d);
      stats.props_joint += pending.size() - before;
      if (!pending.empty()) {
        // Re-queue gid in case other bits j+1..31 also tighten
        if (!joint_inq[gid]) { joint_inq[gid] = 1; jointq_buf[jointq_sz++] = gid; }
        return true;
      }
    }
  }
  return false;
}

// ---------------------------------------------------------------------------
// Coupled 4-Column (S1+Ch / S0+Maj) Probing on fdeltas (--joint-delta)
// ---------------------------------------------------------------------------
static inline uint32_t jd_rotl32(uint32_t x, unsigned r) {
  return (x << r) | (x >> ((32u - r) & 31u));
}

void ShaProp::joint_delta_init() {
  jdgroups.clear();
  if (jmask.size() != M.pb.size()) jmask.assign(M.pb.size(), M_ALL);
  if (jpb_idx.size() != M.pb.size()) jpb_idx.assign(M.pb.size(), -1);
  if (fdeltas.empty() || M.cols.empty()) {
    pb_jd_begin.assign(M.pb.size() + 1, 0);
    pb_jd.clear();
    jd_inq.clear();
    jdq_buf.clear();
    jdq_sz = 0;
    return;
  }
  std::vector<std::vector<uint32_t>> out_cols(M.pb.size());
  for (size_t ci = 0; ci < M.cols.size(); ci++) {
    const int opb = M.cols[ci].out;
    if (opb > 0 && (size_t) opb < M.pb.size()) out_cols[(size_t) opb].push_back((uint32_t) ci);
  }
  std::vector<std::vector<uint32_t>> ju(M.pb.size());

  for (uint32_t did = 0; did < (uint32_t) fdeltas.size(); did++) {
    const FastDelta &fd = fdeltas[did];
    const int n = fd.n;
    for (int op_nl = 0; op_nl < n; op_nl++) {
      for (int op_sg = 0; op_sg < n; op_sg++) {
        if (op_sg == op_nl) continue;
        for (int is_ch = 0; is_ch <= 1; is_ch++) {
          const uint8_t want_fn = is_ch ? FN_CH : FN_MAJ;
          const int r[3] = {is_ch ? 6 : 2, is_ch ? 11 : 13, is_ch ? 25 : 22};
          JointDeltaGroup jg;
          jg.delta_id = did;
          jg.op_sg = (uint8_t) op_sg;
          jg.op_nl = (uint8_t) op_nl;
          jg.is_ch = (uint8_t) is_ch;
          jg.r1 = (uint8_t) r[0];
          jg.r2 = (uint8_t) r[1];
          jg.r3 = (uint8_t) r[2];
          bool ok = true;
          int non_const_bits = 0;
          for (int j = 0; j < 32 && ok; j++) {
            const uint32_t nl_out = fd.col[j].op[op_nl];
            if (!nl_out || nl_out >= M.pb.size()) { ok = false; break; }
            bool found_j = false;
            for (uint32_t ci_nl : out_cols[nl_out]) {
              const Fn3Col &cnl = M.cols[ci_nl];
              if (cnl.fn != want_fn) continue;
              const uint32_t x = (uint32_t) cnl.in[0];
              if (!x || x >= M.pb.size()) continue;
              uint32_t ci_sg[3] = {0, 0, 0};
              uint8_t sl_sg[3] = {0, 0, 0};
              int kcol[3];
              bool all_sg = true;
              for (int s = 0; s < 3; s++) {
                const int kc = (j - r[s]) & 31;
                kcol[s] = kc;
                const uint32_t sg_out = fd.col[kc].op[op_sg];
                if (!sg_out || sg_out >= M.pb.size()) { all_sg = false; break; }
                bool hit = false;
                for (uint32_t cs : out_cols[sg_out]) {
                  const Fn3Col &csg = M.cols[cs];
                  if (csg.fn != FN_XOR3) continue;
                  for (int sl = 0; sl < 3; sl++) {
                    if ((uint32_t) csg.in[sl] == x) {
                      ci_sg[s] = cs;
                      sl_sg[s] = (uint8_t) sl;
                      hit = true;
                      break;
                    }
                  }
                  if (hit) break;
                }
                if (!hit) { all_sg = false; break; }
              }
              if (all_sg) {
                jg.pb[j] = x;
                jg.col_nl[j] = ci_nl;
                jg.col_sg[j][0] = ci_sg[0];
                jg.col_sg[j][1] = ci_sg[1];
                jg.col_sg[j][2] = ci_sg[2];
                jg.sg_slot[j][0] = sl_sg[0];
                jg.sg_slot[j][1] = sl_sg[1];
                jg.sg_slot[j][2] = sl_sg[2];
                jg.delta_col[j][0] = (uint8_t) j;
                jg.delta_col[j][1] = (uint8_t) kcol[0];
                jg.delta_col[j][2] = (uint8_t) kcol[1];
                jg.delta_col[j][3] = (uint8_t) kcol[2];
                if (M.base[x] & (M.base[x] - 1)) non_const_bits++;
                found_j = true;
                break;
              }
            }
            if (!found_j) ok = false;
          }
          if (!ok || non_const_bits == 0) continue;
          const uint32_t gid = (uint32_t) jdgroups.size();
          for (int j = 0; j < 32; j++) {
            const uint32_t cs[4] = {jg.col_nl[j], jg.col_sg[j][0], jg.col_sg[j][1], jg.col_sg[j][2]};
            for (uint32_t ci : cs) {
              const Fn3Col &fc = M.cols[ci];
              for (int s = 0; s < 3; s++) if (fc.in[s]) ju[(size_t) fc.in[s]].push_back(gid);
              if (fc.out) ju[(size_t) fc.out].push_back(gid);
            }
            for (int k = 0; k < n; k++)
              if (fd.col[j].op[k]) ju[(size_t) fd.col[j].op[k]].push_back(gid);
          }
          jdgroups.push_back(jg);
        }
      }
    }
  }
  pb_jd_begin.assign(M.pb.size() + 1, 0);
  for (size_t i = 0; i < M.pb.size(); i++) {
    std::sort(ju[i].begin(), ju[i].end());
    ju[i].erase(std::unique(ju[i].begin(), ju[i].end()), ju[i].end());
    pb_jd_begin[i + 1] = pb_jd_begin[i] + (uint32_t) ju[i].size();
    pb_jd.insert(pb_jd.end(), ju[i].begin(), ju[i].end());
  }
  jd_inq.assign(jdgroups.size(), 0);
  jdq_buf.assign(jdgroups.size(), 0);
  jdq_sz = 0;
  if (M.is_quotient) {
    for (uint32_t gid = 0; gid < (uint32_t) jdgroups.size(); gid++) {
      jd_inq[gid] = 1;
      jdq_buf[jdq_sz++] = gid;
    }
  }
}

bool ShaProp::run_joint_delta() {
  if (!opt.chain || jdgroups.empty()) {
    for (uint32_t i = 0; i < jdq_sz; i++) jd_inq[jdq_buf[i]] = 0;
    jdq_sz = 0;
    return false;
  }
  if (trail_sz == 0) return false;
  const uint64_t t0 = ticks();
  const Mask * __restrict__ msk = mask.data();
  const FastFn3Col * __restrict__ fc = fcols.data();
  bool emitted_or_confl = false;

  while (jdq_sz) {
    const uint32_t gid = jdq_buf[--jdq_sz];
    jd_inq[gid] = 0;
    const JointDeltaGroup &jg = jdgroups[gid];
    const uint32_t did = jg.delta_id;
    // Guarantee dstate[did] (F, A, S) is 100% up-to-date before probing.
    if (ddirty[did].dirty || ddirty[did].fdirty || ddirty[did].bneed) {
      const int ur = update_delta(did);
      if (ur) {
        if (ur == 1 && !jd_inq[gid]) {
          jd_inq[gid] = 1;
          jdq_buf[jdq_sz++] = gid;
        }
        emitted_or_confl = true;
        break;
      }
    }
    stats.joint_delta_evals++;
    const FastDelta &fd = fdeltas[did];
    const DeltaState &ds = dstate[did];
    // Ultra-fast O(1) carry-tightness checkpoint (4 POPCNT ops, 1 hot cache line, 0 mask[] loads):
    // Skip wide-open deltas before touching any operand masks.
    if (__builtin_popcountll(ds.A[4]) > 4 && __builtin_popcountll(ds.A[12]) > 4 &&
        __builtin_popcountll(ds.A[20]) > 4 && __builtin_popcountll(ds.A[28]) > 4)
      continue;

    uint32_t pb_open = 0;
    for (int c = 0; c < 32; c++) {
      const Mask mp = msk[jg.pb[c]];
      if (mp & (mp - 1)) pb_open |= 1u << c;
    }
    if (!pb_open || __builtin_popcount(pb_open) > 18) continue;

    const int n = fd.n;
    const uint16_t neg = fd.neg;
    const bool sg_neg = ((neg >> jg.op_sg) & 1u) != 0;
    const bool nl_neg = ((neg >> jg.op_nl) & 1u) != 0;
    const uint8_t * __restrict__ dm_sg_tab = sg_neg ? DMASK_NEG : DMASK_POS;
    const uint8_t * __restrict__ dm_nl_tab = nl_neg ? DMASK_NEG : DMASK_POS;

    uint32_t sg_open = 0, nl_open = 0;
    uint8_t sg_dm_arr[32], nl_dm_arr[32];
    for (int c = 0; c < 32; c++) {
      const uint8_t dms = dm_sg_tab[msk[fd.col[c].op[jg.op_sg]]];
      const uint8_t dmn = dm_nl_tab[msk[fd.col[c].op[jg.op_nl]]];
      sg_dm_arr[c] = dms;
      nl_dm_arr[c] = dmn;
      if (dms & (dms - 1)) sg_open |= 1u << c;
      if (dmn & (dmn - 1)) nl_open |= 1u << c;
    }
    const uint32_t s1 = jd_rotl32(sg_open, jg.r1);
    const uint32_t s2 = jd_rotl32(sg_open, jg.r2);
    const uint32_t s3 = jd_rotl32(sg_open, jg.r3);
    const uint32_t pair_mask = (nl_open & (s1 | s2 | s3)) | (s1 & (s2 | s3)) | (s2 & s3);
    uint32_t cand = pb_open & pair_mask;
    if (!cand) continue;

    const int fn_nl = jg.is_ch ? FN_CH : FN_MAJ;

    for (; cand; cand &= cand - 1) {
      const int j = __builtin_ctz(cand);
      const uint32_t pb = jg.pb[j];
      const Mask mpb = msk[pb];
      if ((mpb & (mpb - 1)) == 0) continue;

      const FastFn3Col &cnl = fc[jg.col_nl[j]];
      const Mask nl_b = msk[cnl.p[1]], nl_c = msk[cnl.p[2]], nl_o = msk[cnl.p[3]];
      Mask sg_bc[3], sg_o[3];
      int sg_narrow_possible = 0;
      for (int s = 0; s < 3; s++) {
        const FastFn3Col &csg = fc[jg.col_sg[j][s]];
        const int sl = jg.sg_slot[j][s];
        const Mask o1 = msk[csg.p[(sl + 1) % 3]], o2 = msk[csg.p[(sl + 2) % 3]];
        sg_bc[s] = TAB.xor2[((unsigned) o1 << 4) | o2];
        sg_o[s] = msk[csg.p[3]];
        const uint8_t dms = sg_dm_arr[jg.delta_col[j][s + 1]];
        if (sg_bc[s] != 0xFu && (dms & (dms - 1))) sg_narrow_possible++;
      }
      if (!sg_narrow_possible) continue;

      const uint8_t cols4[4] = {jg.delta_col[j][0], jg.delta_col[j][1], jg.delta_col[j][2], jg.delta_col[j][3]};
      const uint8_t slots4[4] = {jg.op_nl, jg.op_sg, jg.op_sg, jg.op_sg};
      const uint8_t orig_dm[4] = {nl_dm_arr[cols4[0]], sg_dm_arr[cols4[1]], sg_dm_arr[cols4[2]], sg_dm_arr[cols4[3]]};

      Mask mo_tbl[4][4];
      uint8_t dm_tbl[4][4];
      uint8_t col_touched = 0;
      bool any_coupled = false;
      for (int v = 0; v < 4; v++) {
        if (!((mpb >> v) & 1u)) continue;
        const Mask sv = (Mask) (1u << v);
        const unsigned rnl = fn3_eval_fast(fn_nl, sv, nl_b, nl_c, nl_o);
        const Mask m0 = (rnl & 0xFu) ? (Mask) (rnl >> 12) : 0;
        mo_tbl[v][0] = m0;
        dm_tbl[v][0] = dm_nl_tab[m0];
        int narrowed = (dm_tbl[v][0] != orig_dm[0]);
        if (dm_tbl[v][0] != orig_dm[0]) col_touched |= 1u;
        for (int s = 0; s < 3; s++) {
          const Mask ms = (Mask) (sg_o[s] & TAB.xor2[((unsigned) sv << 4) | sg_bc[s]]);
          mo_tbl[v][s + 1] = ms;
          dm_tbl[v][s + 1] = dm_sg_tab[ms];
          if (dm_tbl[v][s + 1] != orig_dm[s + 1]) {
            narrowed++;
            col_touched |= (uint8_t) (1u << (s + 1));
          }
        }
        if (narrowed >= 2 || m0 == 0 || mo_tbl[v][1] == 0 || mo_tbl[v][2] == 0 || mo_tbl[v][3] == 0)
          any_coupled = true;
      }
      if (!any_coupled) continue;

      // Exact carry-tightness gate on the touched column span [min_c..max_c]:
      int min_c = 32, max_c = -1;
      for (int m = 0; m < 4; m++) {
        if (!((col_touched >> m) & 1u)) continue;
        const int col = cols4[m];
        if (col < min_c) min_c = col;
        if (col > max_c) max_c = col;
      }
      if (min_c > max_c) continue;
      const int f_cnt = __builtin_popcountll(ds.F[min_c]);
      const int a_cnt = __builtin_popcountll(ds.A[max_c + 1]);
      if (f_cnt + a_cnt > 6) continue;

      uint64_t S_wo[4] = {0, 0, 0, 0};
      for (int m = 0; m < 4; m++) {
        if (!((col_touched >> m) & 1u)) continue;
        const int col = cols4[m];
        const int rep_k = slots4[m];
        const FastDelta::Col &dc = fd.col[col];
        uint64_t S = 1ULL << 10;
        for (int k = 0; k < n; k++) {
          if (k == rep_k) continue;
          const Mask mm = msk[dc.op[k]];
          S = dm_add(S, ((neg >> k) & 1u) ? DMASK_NEG[mm] : DMASK_POS[mm]);
        }
        S_wo[m] = S;
      }

      stats.joint_delta_checks++;
      Mask surv = 0;
      for (int v = 0; v < 4; v++) {
        if (!((mpb >> v) & 1u)) continue;
        int mc[4], nm = 0;
        uint64_t mscol[4];
        bool dead_v = false;
        for (int m = 0; m < 4; m++) {
          if (mo_tbl[v][m] == 0) { dead_v = true; break; }
          if (dm_tbl[v][m] != orig_dm[m]) {
            const uint64_t Snew = dm_add(S_wo[m], dm_tbl[v][m]);
            const int col = cols4[m];
            if (Snew != ds.S[col]) {
              mc[nm] = col;
              mscol[nm] = Snew;
              nm++;
            }
          }
        }
        if (dead_v) continue;
        if (nm == 0) { surv |= (Mask) (1u << v); continue; }
        if (nm == 1) {
          const int c0 = mc[0];
          if (delta_step_fwd(ds.F[c0], mscol[0]) & ds.A[c0 + 1]) surv |= (Mask) (1u << v);
          continue;
        }
        for (int a = 1; a < nm; a++) {
          int tc = mc[a], b = a - 1;
          uint64_t ts = mscol[a];
          while (b >= 0 && mc[b] > tc) { mc[b + 1] = mc[b]; mscol[b + 1] = mscol[b]; b--; }
          mc[b + 1] = tc; mscol[b + 1] = ts;
        }
        const int last_col = mc[nm - 1];
        uint64_t F = ds.F[mc[0]];
        int ptr = 0;
        for (int col = mc[0]; col <= last_col && F; col++) {
          uint64_t Scol;
          if (col == mc[ptr]) Scol = mscol[ptr++];
          else Scol = ds.S[col];
          F = delta_step_fwd(F, Scol);
          if (col < last_col) {
            if (!(F & ds.A[col + 1])) { F = 0; break; }
            if (F == ds.F[col + 1]) {
              col = mc[ptr] - 1;
              F = ds.F[mc[ptr]];
            }
          }
        }
        if (F & ds.A[last_col + 1]) surv |= (Mask) (1u << v);
      }

      if (surv == mpb) continue;
      if (!surv) {
        stats.confl_joint_delta++;
        conflict_joint_delta(gid, j);
        emitted_or_confl = true;
        break;
      }
      const size_t before = pending.size();
      Desc d;
      d.type = RD_JOINT_DELTA; d.id = gid; d.col = (uint8_t) j;
      emit((int) pb, surv, d);
      stats.props_joint_delta += pending.size() - before;
      if (!pending.empty()) {
        if (!jd_inq[gid]) { jd_inq[gid] = 1; jdq_buf[jdq_sz++] = gid; }
        emitted_or_confl = true;
        break;
      }
    }
    if (emitted_or_confl) break;
  }
  stats.ticks_joint_delta += ticks() - t0;
  return emitted_or_confl;
}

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

// ---------------------------------------------------------------------------
// Lean-4-certified O(1) GF(2) s1 Stride-2 & Cross-Sigma Cancellation Eqs
// ---------------------------------------------------------------------------
// Every Stride2Eq is built directly by taking the symmetric difference (GF(2)
// XOR sum) of 2..6 verified FN_XOR3 columns in M.cols, eliminating intermediate
// unknown input bits simultaneously (works on BOTH Nejati and Quotient CNFs
// by discovering s0/s1 systems directly from M.xsys):
//   - Within s1(W):      top-10 stride-2 subchains + 7 weight-5 triples
//   - Within s0(W):      12 weight-5 pairs canceling top-3 shared input bits
//   - Cross s1(W)+s0(W) (same input word W, e.g. s1[i]+s0[i+13] or Quotient W16/W17):
//       8 weight-4 + 8 weight-5 input-coupled identities, PLUS
//       19 exhaustive weight-5/6 ZERO-W cross-sigma parity identities (6 wt-5 + 13 wt-6)
//       eliminating ALL 32 input bits of W simultaneously!
void ShaProp::stride2_init() {
  s2eqs.clear();
  std::vector<std::vector<uint32_t>> su(M.pb.size());
  std::set<std::array<int, 8>> seen;
  auto add_from_cols = [&](std::initializer_list<int> col_ids) {
    int pbs[32];
    int np = 0;
    auto toggle = [&](int pb) {
      if (!pb) return;
      for (int i = 0; i < np; i++) {
        if (pbs[i] == pb) { pbs[i] = pbs[--np]; return; }
      }
      if (np >= 32) die("stride2_init: overflow");
      pbs[np++] = pb;
    };
    for (int ci : col_ids) {
      if (ci < 0 || (size_t) ci >= M.cols.size()) return;
      const Fn3Col &fc = M.cols[(size_t) ci];
      if (fc.fn != FN_XOR3) return;
      for (int k = 0; k < 3; k++) toggle(fc.in[k]);
      toggle(fc.out);
    }
    if (np < 2 || np > 7) return; // constant-folded or trivial cancellation
    std::sort(pbs, pbs + np);
    std::array<int, 8> key{};
    key[0] = np;
    for (int k = 0; k < np; k++) key[k + 1] = pbs[k];
    if (!seen.insert(key).second) return;
    Stride2Eq eq{};
    eq.n = (uint8_t) np;
    const uint32_t eid = (uint32_t) s2eqs.size();
    for (int k = 0; k < np; k++) {
      eq.pb[k] = pbs[k];
      su[(size_t) pbs[k]].push_back(eid);
    }
    s2eqs.push_back(eq);
  };

  struct SigmaSys {
    WordPB in_w{};
    int col[32]{};
  };
  std::vector<SigmaSys> s0_list, s1_list;
  for (const XorSys &xs : M.xsys) {
    bool valid_cols = true;
    for (int j = 0; j < 32; j++) {
      const int ci = xs.col[j];
      if (ci < 0 || (size_t) ci >= M.cols.size() || M.cols[(size_t) ci].fn != FN_XOR3) {
        valid_cols = false;
        break;
      }
    }
    if (!valid_cols) continue;

    // Check s0(W): out[j] = W[(j+7)%32] ^ W[(j+18)%32] ^ (j < 29 ? W[j+3] : 0)
    WordPB w0{};
    bool nz0 = false, is_s0 = true;
    for (int j = 0; j < 32; j++) {
      const int pb = M.cols[(size_t) xs.col[j]].in[0];
      w0[(j + 7) % 32] = pb;
      if (pb) nz0 = true;
    }
    if (nz0) {
      for (int j = 0; j < 32 && is_s0; j++) {
        const Fn3Col &fc = M.cols[(size_t) xs.col[j]];
        if (fc.in[0] != w0[(j + 7) % 32] || fc.in[1] != w0[(j + 18) % 32] ||
            fc.in[2] != (j < 29 ? w0[j + 3] : 0))
          is_s0 = false;
      }
      if (is_s0) {
        SigmaSys ss{};
        ss.in_w = w0;
        for (int j = 0; j < 32; j++) ss.col[j] = xs.col[j];
        s0_list.push_back(ss);
        continue;
      }
    }

    // Check s1(W): out[j] = W[(j+17)%32] ^ W[(j+19)%32] ^ (j < 22 ? W[j+10] : 0)
    WordPB w1{};
    bool nz1 = false, is_s1 = true;
    for (int j = 0; j < 32; j++) {
      const int pb = M.cols[(size_t) xs.col[j]].in[0];
      w1[(j + 17) % 32] = pb;
      if (pb) nz1 = true;
    }
    if (nz1) {
      for (int j = 0; j < 32 && is_s1; j++) {
        const Fn3Col &fc = M.cols[(size_t) xs.col[j]];
        if (fc.in[0] != w1[(j + 17) % 32] || fc.in[1] != w1[(j + 19) % 32] ||
            fc.in[2] != (j < 22 ? w1[j + 10] : 0))
          is_s1 = false;
      }
      if (is_s1) {
        SigmaSys ss{};
        ss.in_w = w1;
        for (int j = 0; j < 32; j++) ss.col[j] = xs.col[j];
        s1_list.push_back(ss);
      }
    }
  }

  for (const SigmaSys &s1 : s1_list) {
    // 0. Exact Lean-4 s1 top-10-bit stride-2 cancellation chains (even: 22,24,26,28,30; odd: 23,25,27,29,31):
    //    All contiguous subchains of length 2..5 (weights 4..7), eliminating 1..4 unknown interior bits!
    for (int par = 0; par < 2; par++) {
      for (int a = 0; a < 5; a++) {
        for (int len = 2; a + len <= 5; len++) {
          int cols[5];
          for (int k = 0; k < len; k++) cols[k] = s1.col[22 + par + 2 * (a + k)];
          if (len == 2) add_from_cols({cols[0], cols[1]});
          else if (len == 3) add_from_cols({cols[0], cols[1], cols[2]});
          else if (len == 4) add_from_cols({cols[0], cols[1], cols[2], cols[3]});
          else add_from_cols({cols[0], cols[1], cols[2], cols[3], cols[4]});
        }
      }
    }
    // 1. Within s1(W): 7 weight-5 triples canceling W[19+t], W[10+t], W[12+t]
    for (int t = 0; t < 7; t++)
      add_from_cols({s1.col[t], s1.col[t + 2], s1.col[25 + t]});
  }

  for (const SigmaSys &s0 : s0_list) {
    // 2. Within s0(W): 12 weight-5 pairs canceling top-3 shared input bits
    static const int S0_BASE[4] = {1, 8, 12, 18};
    for (int b : S0_BASE)
      for (int r = 0; r < 3; r++)
        add_from_cols({s0.col[b + r], s0.col[29 + r]});
  }

  // 3. Cross-sigma s1(W) + s0(W) on ANY pair sharing the exact same 32-bit input word W!
  for (const SigmaSys &s1 : s1_list) {
    for (const SigmaSys &s0 : s0_list) {
      if (s1.in_w != s0.in_w) continue;
      // 8 weight-4 identities: s1[22+t] ^ s1[24+t] ^ s0[4+t] == W[22+t]
      for (int t = 0; t < 8; t++)
        add_from_cols({s1.col[22 + t], s1.col[24 + t], s0.col[4 + t]});
      // 8 weight-5 identities: s1[22+t] ^ s0[6+t] ^ s0[21+t] == W[13+t] ^ W[(28+t)%32]
      for (int t = 0; t < 8; t++)
        add_from_cols({s1.col[22 + t], s0.col[6 + t], s0.col[21 + t]});
      // 19 exhaustive weight-5/6 ZERO-W cross-sigma parity identities (6 wt-5 + 13 wt-6):
      // Every W bit cancels identically across GF(2)^32, directly coupling s0(W) and s1(W)!
      for (int t = 0; t < 2; t++)
        add_from_cols({s0.col[1 + t], s0.col[29 + t], s1.col[t], s1.col[23 + t], s1.col[30 + t]});
      for (int t = 0; t < 4; t++)
        add_from_cols({s0.col[2 + t], s0.col[17 + t], s0.col[21 + t], s1.col[18 + t], s1.col[22 + t]});
      for (int t = 0; t < 6; t++)
        add_from_cols({s0.col[t], s0.col[6 + t], s0.col[17 + t], s1.col[1 + t], s1.col[22 + t], s1.col[26 + t]});
      for (int t = 0; t < 7; t++)
        add_from_cols({s0.col[7 + t], s0.col[14 + t], s0.col[16 + t], s1.col[t], s1.col[4 + t], s1.col[15 + t]});
    }
  }

  pb_s2_begin.assign(M.pb.size() + 1, 0);
  for (size_t i = 0; i < M.pb.size(); i++) {
    std::sort(su[i].begin(), su[i].end());
    su[i].erase(std::unique(su[i].begin(), su[i].end()), su[i].end());
    pb_s2_begin[i + 1] = pb_s2_begin[i] + (uint32_t) su[i].size();
    pb_s2.insert(pb_s2.end(), su[i].begin(), su[i].end());
  }
  s2_inq.assign(s2eqs.size(), 0);
  s2q_buf.assign(s2eqs.size(), 0);
  s2q_sz = 0;
  if (M.is_quotient) {
    for (uint32_t eid = 0; eid < (uint32_t) s2eqs.size(); eid++) {
      s2_inq[eid] = 1;
      s2q_buf[s2q_sz++] = eid;
    }
  }
}

static inline bool eval_xoreq_masks(int n, const Mask *in, Mask *out) {
  if (n == 4) {
    const unsigned r = fn3_eval_fast(FN_XOR3, in[0], in[1], in[2], in[3]);
    if (!(r & 0xFu)) return false;
    out[0] = (Mask) (r & 0xFu);
    out[1] = (Mask) ((r >> 4) & 0xFu);
    out[2] = (Mask) ((r >> 8) & 0xFu);
    out[3] = (Mask) (r >> 12);
    return true;
  }
  // Exact 4-bit pair-domain XOR propagation for n == 3..7
  Mask pre[9], suf[9];
  pre[0] = 0x1; // {(0,0)}
  for (int k = 0; k < n; k++) pre[k + 1] = TAB.xor2[((unsigned) pre[k] << 4) | in[k]];
  if (!(pre[n] & 0x1u)) return false; // 0 not reachable => conflict!
  suf[n] = 0x1;
  for (int k = n - 1; k >= 0; k--) suf[k] = TAB.xor2[((unsigned) suf[k + 1] << 4) | in[k]];
  for (int k = 0; k < n; k++) {
    const Mask other = TAB.xor2[((unsigned) pre[k] << 4) | suf[k + 1]];
    out[k] = in[k] & other;
    if (!out[k]) return false;
  }
  return true;
}

bool ShaProp::run_stride2() {
  const Mask * __restrict__ msk = mask.data();
  while (s2q_sz) {
    const uint32_t eid = s2q_buf[--s2q_sz];
    s2_inq[eid] = 0;
    stats.s2_runs++;
    const Stride2Eq &eq = s2eqs[eid];
    Mask in[8], out[8];
    for (int k = 0; k < eq.n; k++) in[k] = msk[eq.pb[k]];
    if (!eval_xoreq_masks(eq.n, in, out)) {
      stats.s2_confl++;
      conflict_stride2(eid);
      return true;
    }
    bool chg = false;
    for (int k = 0; k < eq.n; k++) if (out[k] != in[k]) { chg = true; break; }
    if (!chg) continue;
    Desc d;
    d.type = RD_STRIDE2; d.id = eid;
    const size_t before = pending.size();
    for (int k = 0; k < eq.n; k++)
      if (out[k] != in[k]) emit(eq.pb[k], out[k], d);
    stats.s2_implied += pending.size() - before;
    if (!pending.empty()) return true;
  }
  return false;
}

// ---------------------------------------------------------------------------
// XOR systems.  Every Sigma/sigma function is 32 equations over GF(2) in each
// computation (role f, role g) and, as their sum, in the differences (role
// d).  A pair bit's role value is known when its mask fixes it.  Reducing a
// system finds values and contradictions that no single column shows.
// ---------------------------------------------------------------------------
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
  if ((size_t) v < dphase.size()) {
    int8_t p = lit > 0 ? 1 : -1;
    dphase[v] = p;
    static_dphase[v] = p;
  }
}

void ShaProp::record_static_phase(int lit) {
  if (!lit || lit == INT_MIN) return;
  int v = lit < 0 ? -lit : lit;
  if ((size_t) v < static_forced_phase.size())
    static_forced_phase[(size_t) v] = (lit > 0) ? 1 : -1;
}

void ShaProp::restore_var_phase(int v) {
  if (v <= 0) return;
  if ((size_t) v < static_forced_phase.size() && static_forced_phase[(size_t) v] != 0) {
    solver->phase(static_forced_phase[(size_t) v] > 0 ? v : -v);
  } else {
    solver->unphase(v);
  }
  if ((size_t) v < dphase.size()) {
    dphase[(size_t) v] = ((size_t) v < static_dphase.size()) ? static_dphase[(size_t) v] : -1;
  }
}

void ShaProp::on_new_cube(int first_step, int last_step, int cut_lo, int cut_hi) {
  if (!spectral_phased_vars.empty()) {
    for (int v : spectral_phased_vars) restore_var_phase(v);
    spectral_phased_vars.clear();
  }
  if (!wc_phased_vars.empty()) {
    for (int v : wc_phased_vars) restore_var_phase(v);
    wc_phased_vars.clear();
  }
  if (!polar_phased_vars.empty()) {
    for (int v : polar_phased_vars) restore_var_phase(v);
    polar_phased_vars.clear();
  }
  // Permanent M1/M2 fix: restore full dynamic dphase snapshot across cube boundaries!
  dphase = static_dphase;

  cube_first_override = first_step;
  cube_last_override = last_step;
  cube_cut_lo_override = cut_lo;
  cube_cut_hi_override = cut_hi;
  bounds_ready = false;
  wc_ready = false;
  wc_active = false;
  wc_confl0 = 0;
  wc_last_eval_confl = -1;
  spectral_ready = false;
  pincer_ready = false;
  pincer_active = false;
  pincer_confl0 = 0;
  pincer_cands.clear();
  pincer_polar_count = 0;
  pincer_outer_count = 0;
  pincer_dnext = 0;
  polar_phase_ready = false;
  polar_phase_active = false;
  polar_confl0 = 0;
  wc_gvars.clear();
  dir_dnext = 0;
  dnext = 0;

  // Reset all shaman_v2.5 engines cleanly
  if (opt.seismic.active()) seismic_eng.reset_cube();
  if (!lbd_seen.empty()) { std::fill(lbd_seen.begin(), lbd_seen.end(), 0u); lbd_epoch = 0; }
  if (need_wf) wf_eng.reset_cube();
  if (need_ck) ck_reset();
  if (opt.sw.mode != SW_NONE) sw_eng.reset_cube();
  if (opt.nnue) {
    nnue_dec_ctr = 0;
    nnue_next_allowed_confl = solver->get_statistic_value("conflicts");
    nnue_root_captured = false;
    nnue_root_surv_val = 0.0f;
    nnue_ema_surv = 0.0f;
    nnue_bad_streak = 0;
    nnue_rebuild_from_masks();
  }
  v25_notify_cube(solver, first_step, last_step, cut_lo, cut_hi);
}

void ShaProp::nnue_init() {
  pb_nnue_cell.assign(M.pb.size(), -1);
  const int max_s = std::min(M.steps, sha_nnue::MAX_ROUNDS);
  for (int t = M.first_step; t < max_s; ++t) {
    for (int b = 0; b < 32; ++b) {
      const int pa = ((size_t) (t + 4) < M.A.size()) ? M.A[(size_t) t + 4][b] : 0;
      const int pe = ((size_t) (t + 4) < M.E.size()) ? M.E[(size_t) t + 4][b] : 0;
      const int pw = ((size_t) t < M.W.size()) ? M.W[(size_t) t][b] : 0;
      if (pa > 0 && (size_t) pa < pb_nnue_cell.size())
        pb_nnue_cell[(size_t) pa] = (int16_t) (((t * 3 + 0) * 32) + b);
      if (pe > 0 && (size_t) pe < pb_nnue_cell.size())
        pb_nnue_cell[(size_t) pe] = (int16_t) (((t * 3 + 1) * 32) + b);
      if (pw > 0 && (size_t) pw < pb_nnue_cell.size())
        pb_nnue_cell[(size_t) pw] = (int16_t) (((t * 3 + 2) * 32) + b);
    }
  }
  nnue_weights = std::make_unique<sha_nnue::Weights>();
  sha_nnue::trained_weights::load_trained_weights(*nnue_weights);
  nnue_board = std::make_unique<sha_nnue::ShaNnueBoard<>>(
      nnue_weights.get(), /*enable_pair_context=*/opt.nnue_ctx, /*use_stack_snapshots=*/true);
  nnue_rebuild_from_masks();
}

void ShaProp::nnue_rebuild_from_masks() {
  if (!nnue_board) return;
  nnue_board->reset();
  for (size_t pb = 1; pb < M.pb.size(); ++pb) {
    const int16_t c = pb_nnue_cell[pb];
    if (c >= 0 && mask[pb] != M_ALL) {
      const int t = (int) c / 96;
      const int rem = (int) c - t * 96;
      nnue_board->set_cell_shaman_mask(t, rem >> 5, rem & 31, mask[pb], /*record_undo=*/false);
    }
  }
}

void ShaProp::nnue_selfcheck() {
  if (!nnue_board || !nnue_weights) return;
  if (nnue_board->level() != lim.size())
    die("nnue_selfcheck: decision level desync with CaDiCaL lim");
  std::vector<uint32_t> feats;
  nnue_board->collect_active_features(feats);
  sha_nnue::ShaNnue<> ref(nnue_weights.get());
  ref.refresh_from_features(feats.data(), feats.size());
  if (std::memcmp(ref.accumulator(), nnue_board->engine().accumulator(),
                  static_cast<size_t>(sha_nnue::ACC_DIM) * sizeof(int16_t)) != 0) {
    die("nnue_selfcheck: 0-LSB incremental accumulator drift detected");
  }
  stats.nnue_selfchecks++;
}

bool ShaProp::nnue_maybe_restart() {
  if (!nnue_board) return false;
  const uint64_t ctr = nnue_dec_ctr++;
  const uint64_t stride = (uint64_t) std::max(1, opt.nnue_eval_every);
  if (nnue_root_captured && (ctr % stride) != 0) return false;

  if (__builtin_expect(opt.selfcheck, 0) && ((stats.nnue_evals & 15u) == 0u))
    nnue_selfcheck();

  const uint64_t te0 = ticks();
  const sha_nnue::EvalResult ev = nnue_board->evaluate();
  stats.ticks_nnue_eval += ticks() - te0;
  stats.nnue_evals++;
  stats.nnue_sum_surv += (double) ev.score_survival;
  stats.nnue_sum_dead += (double) ev.score_dead_prob;
  stats.nnue_sum_spine += (double) ev.score_spine_bias;
  if ((double) ev.score_survival < stats.nnue_min_surv) stats.nnue_min_surv = (double) ev.score_survival;
  if ((double) ev.score_survival > stats.nnue_max_surv) stats.nnue_max_surv = (double) ev.score_survival;

  if (!nnue_root_captured) {
    nnue_root_captured = true;
    nnue_root_surv_val = ev.score_survival;
    nnue_ema_surv = ev.score_survival;
    stats.nnue_root_surv = (double) ev.score_survival;
    return false;
  }

  if (opt.nnue_mode == NnueMode::OBSERVE) return false;

  if (opt.nnue_mode == NnueMode::RESTART) {
    if (lim.size() < (size_t) std::max(1, opt.nnue_min_lvl)) return false;
    const int64_t confl = solver->get_statistic_value("conflicts");
    if (confl < nnue_next_allowed_confl) return false;
    const bool surv_collapsed = (nnue_root_surv_val - ev.score_survival) >= opt.nnue_surv_drop;
    const bool dead_triggered = ev.score_dead_prob >= opt.nnue_dead_thresh;
    if (surv_collapsed || dead_triggered) {
      const int tgt = (opt.nnue_jump <= 0) ? 0 : std::max(0, (int) lim.size() - opt.nnue_jump);
      nnue_next_allowed_confl = confl + (int64_t) std::max(1, opt.nnue_cooldown);
      stats.nnue_restarts++;
      solver->force_backtrack(tgt);
      return true;
    }
    return false;
  }

  // NnueMode::ADAPTIVE: EMA-tracked survival collapse + streak hysteresis + surgical partial jump
  nnue_ema_surv = 0.96f * nnue_ema_surv + 0.04f * ev.score_survival;
  const bool is_bad = ((nnue_ema_surv - ev.score_survival) >= opt.nnue_surv_drop)
                      || (ev.score_dead_prob >= opt.nnue_dead_thresh);
  if (is_bad) {
    nnue_bad_streak++;
  } else {
    nnue_bad_streak = 0;
    if (ev.score_survival > nnue_ema_surv + 0.15f) stats.nnue_live_hits++;
  }
  if (nnue_bad_streak >= std::max(1, opt.nnue_streak)
      && lim.size() >= (size_t) std::max(1, opt.nnue_min_lvl)) {
    const int64_t confl = solver->get_statistic_value("conflicts");
    if (confl >= nnue_next_allowed_confl) {
      const int tgt = (opt.nnue_jump <= 0)
                          ? std::max(0, (int) lim.size() / 2)
                          : std::max(0, (int) lim.size() - opt.nnue_jump);
      nnue_bad_streak = 0;
      nnue_next_allowed_confl = confl + (int64_t) std::max(1, opt.nnue_cooldown);
      stats.nnue_restarts++;
      solver->force_backtrack(tgt);
      return true;
    }
  }
  return false;
}

void ShaProp::seismic_on_learn(const std::vector<int> &lits) {
  if (!opt.seismic.needs_learner()) return;
  const size_t nlev = lim.size() + 1;
  if (lbd_seen.size() < nlev + 4) lbd_seen.resize(nlev + 64, 0);
  if (++lbd_epoch == 0) {
    std::fill(lbd_seen.begin(), lbd_seen.end(), 0);
    lbd_epoch = 1;
  }
  int lbd = 0;
  const size_t nv = stamp.size();
  for (int lit : lits) {
    const int v = (lit < 0) ? -lit : lit;
    if (v <= 0 || (size_t) v >= nv) continue;
    const uint32_t st = stamp[(size_t) v];
    if (st == 0 || val[(size_t) v] == 0) continue;
    const size_t lvl = (size_t) (std::upper_bound(lim.begin(), lim.end(), st - 1u) - lim.begin());
    if (lvl > 0 && lvl < lbd_seen.size() && lbd_seen[lvl] != lbd_epoch) {
      lbd_seen[lvl] = lbd_epoch;
      lbd++;
    }
  }
  if (lbd <= 0) lbd = 1;
  seismic_eng.on_learn_clause(lbd, (int) lits.size(), lim.size(), stats.seismic);
}

void ShaProp::detect_bridge_bounds() {
  bounds_ready = true;
  const int R = M.steps;
  static constexpr int32_t ENT_MB[5] = {0, 0, 1000, 1585, 2000};
  std::vector<int> active_d((size_t) R, 0);
  std::vector<int32_t> ent((size_t) R, 0);
  for (int s = M.first_step; s < R; ++s) {
    for (int j = 0; j < 32; ++j) {
      const int pbs[2] = {M.A[(size_t) s + 4][j], M.E[(size_t) s + 4][j]};
      for (int pbi : pbs) {
        const PairBit &p = M.pb[(size_t) pbi];
        if (p.d) {
          if (!val[p.d] || val[p.d] > 0) active_d[(size_t) s]++;
        }
        ent[(size_t) s] += ENT_MB[__builtin_popcount((unsigned) mask[(size_t) pbi])];
      }
    }
    if (opt.dir == PincerDir::ENTROPY_PINCER && (size_t) s < step_ent_mb.size())
      step_ent_mb[(size_t) s] = ent[(size_t) s];
  }
  eff_first = (opt.first_step >= 0) ? opt.first_step : cube_first_override;
  eff_last = (opt.last_step >= 0) ? opt.last_step : cube_last_override;
  if (eff_first < 0) {
    eff_first = M.first_step;
    for (int s = M.first_step; s < R; ++s) if (active_d[(size_t) s] > 0) { eff_first = s; break; }
  }
  if (eff_last < 0) {
    eff_last = R - 1;
    for (int s = R - 1; s >= M.first_step; --s) if (active_d[(size_t) s] > 0) { eff_last = s; break; }
  }
  eff_first = std::max(M.first_step, std::min(R - 1, eff_first));
  eff_last = std::max(eff_first, std::min(R - 1, eff_last));

  eff_cut_lo = (opt.cut_lo >= 0) ? opt.cut_lo : cube_cut_lo_override;
  eff_cut_hi = (opt.cut_hi >= 0) ? opt.cut_hi : cube_cut_hi_override;
  if (eff_cut_lo < 0 || eff_cut_hi < 0) {
    int32_t max_e = 0;
    int max_s = (eff_first + eff_last) / 2;
    for (int s = eff_first; s <= eff_last; ++s) {
      if (ent[(size_t) s] > max_e) { max_e = ent[(size_t) s]; max_s = s; }
    }
    if (max_e >= 40000) {
      const int32_t thr = (max_e * 7) / 10;
      int clo = max_s, chi = max_s;
      while (clo > eff_first && ent[(size_t) (clo - 1)] >= thr) clo--;
      while (chi < eff_last && ent[(size_t) (chi + 1)] >= thr) chi++;
      if (eff_cut_lo < 0) eff_cut_lo = std::max(eff_first, clo - 1);
      if (eff_cut_hi < 0) eff_cut_hi = std::min(eff_last, chi + 1);
    } else {
      const int span = eff_last - eff_first;
      if (eff_cut_lo < 0) eff_cut_lo = eff_first + span / 3;
      if (eff_cut_hi < 0) eff_cut_hi = eff_last - span / 3;
    }
  }
  eff_cut_lo = std::max(eff_first, std::min(eff_last, eff_cut_lo));
  eff_cut_hi = std::max(eff_cut_lo, std::min(eff_last, eff_cut_hi));
  v25_notify_cube(solver, eff_first, eff_last, eff_cut_lo, eff_cut_hi);
}

void ShaProp::dir_init_once() {
  if (dir_built && eff_first == last_dir_first && eff_last == last_dir_last
      && eff_cut_lo == last_dir_cut_lo && eff_cut_hi == last_dir_cut_hi) {
    dir_dnext = 0;
    return;
  }
  dir_built = true;
  last_dir_first = eff_first;
  last_dir_last = eff_last;
  last_dir_cut_lo = eff_cut_lo;
  last_dir_cut_hi = eff_cut_hi;
  const int R = M.steps;
  const size_t nv = val.size();
  auto is_obs = [&](int v) -> bool { return v > 0 && (size_t) v < nv && M.var_pb[(size_t) v] >= 0; };

  step_order.clear();
  std::vector<uint8_t> used((size_t) R, 0);
  auto push_step = [&](int s) {
    if (s >= 0 && s < R && !used[(size_t) s]) {
      used[(size_t) s] = 1;
      step_order.push_back(s);
    }
  };
  const int t_mid = (eff_cut_lo + eff_cut_hi) / 2;
  switch (opt.dir) {
  case PincerDir::TOP:
    for (int s = eff_first; s <= eff_last; ++s) push_step(s);
    for (int s = 0; s < R; ++s) push_step(s);
    break;
  case PincerDir::BOTTOM:
    for (int s = eff_last; s >= eff_first; --s) push_step(s);
    for (int s = R - 1; s >= 0; --s) push_step(s);
    break;
  case PincerDir::MIDDLE_OUT:
    push_step(t_mid);
    for (int d = 1; d <= R; ++d) {
      if (t_mid - d >= eff_first) push_step(t_mid - d);
      if (t_mid + d <= eff_last) push_step(t_mid + d);
    }
    for (int d = 1; d <= R; ++d) {
      push_step(t_mid - d);
      push_step(t_mid + d);
    }
    break;
  case PincerDir::PINCER_IN:
  case PincerDir::ENTROPY_PINCER: {
    int lo = std::max(eff_first, eff_cut_lo - 4);
    int hi = std::min(eff_last, eff_cut_hi + 3);
    int a = lo, b = hi;
    while (a <= b) {
      push_step(a++);
      if (a <= b) push_step(b--);
    }
    int oa = lo - 1, ob = hi + 1;
    while (oa >= eff_first || ob <= eff_last) {
      if (oa >= eff_first) push_step(oa--);
      if (ob <= eff_last) push_step(ob++);
    }
    for (int s = 0; s < R; ++s) push_step(s);
    break;
  }
  case PincerDir::VERTICAL_LSB:
    for (int s = eff_cut_lo; s <= eff_cut_hi; ++s) push_step(s);
    for (int s = eff_first; s <= eff_last; ++s) push_step(s);
    for (int s = 0; s < R; ++s) push_step(s);
    break;
  case PincerDir::WORDWISE_PINCER: {
    int a = std::min(eff_last, eff_cut_lo + 1);
    int b = std::max(eff_first, eff_cut_hi - 1);
    while (a <= b) {
      push_step(a++);
      if (a <= b) push_step(b--);
    }
    int oa = eff_cut_lo, ob = eff_cut_hi;
    while (oa >= eff_first || ob <= eff_last) {
      if (oa >= eff_first) push_step(oa--);
      if (ob <= eff_last) push_step(ob++);
    }
    for (int s = 0; s < R; ++s) push_step(s);
    break;
  }
  case PincerDir::DEFAULT:
  default:
    for (int s = 0; s < R; ++s) push_step(s);
    break;
  }
  step_rank.assign((size_t) R, R);
  for (size_t i = 0; i < step_order.size(); ++i) step_rank[(size_t) step_order[i]] = (int) i;

  seam_cands.clear();
  auto push_word_vars = [&](std::vector<int> &dst, const WordPB &w, bool include_f) {
    for (int j = 0; j < 32; ++j) if (is_obs(M.pb[w[j]].d)) dst.push_back(M.pb[w[j]].d);
    if (include_f) for (int j = 0; j < 32; ++j) if (is_obs(M.pb[w[j]].f)) dst.push_back(M.pb[w[j]].f);
  };
  const int seam_lo = std::min(R - 1, eff_cut_lo + 1);
  const int seam_hi = std::max(0, eff_cut_hi - 1);
  push_word_vars(seam_cands, M.A[(size_t) seam_lo + 4], false);
  push_word_vars(seam_cands, M.E[(size_t) seam_lo + 4], false);
  if (seam_hi != seam_lo) {
    push_word_vars(seam_cands, M.A[(size_t) seam_hi + 4], false);
    push_word_vars(seam_cands, M.E[(size_t) seam_hi + 4], false);
  }
  push_word_vars(seam_cands, M.A[(size_t) seam_lo + 4], true);
  push_word_vars(seam_cands, M.E[(size_t) seam_lo + 4], true);

  step_dcands.assign((size_t) R, {});
  for (int s = 0; s < R; ++s) {
    auto &v = step_dcands[(size_t) s];
    for (int j = 0; j < 32; ++j) {
      if (is_obs(M.pb[M.A[(size_t) s + 4][j]].d)) v.push_back(M.pb[M.A[(size_t) s + 4][j]].d);
      if (is_obs(M.pb[M.E[(size_t) s + 4][j]].d)) v.push_back(M.pb[M.E[(size_t) s + 4][j]].d);
      if (is_obs(M.pb[M.W[(size_t) s][j]].d)) v.push_back(M.pb[M.W[(size_t) s][j]].d);
    }
    for (int j = 0; j < 32; ++j) {
      if (is_obs(M.pb[M.A[(size_t) s + 4][j]].f)) v.push_back(M.pb[M.A[(size_t) s + 4][j]].f);
      if (is_obs(M.pb[M.E[(size_t) s + 4][j]].f)) v.push_back(M.pb[M.E[(size_t) s + 4][j]].f);
      if (is_obs(M.pb[M.W[(size_t) s][j]].f)) v.push_back(M.pb[M.W[(size_t) s][j]].f);
    }
  }

  dir_dcand.clear();
  if (opt.dir == PincerDir::VERTICAL_LSB) {
    for (int b = 0; b < 32; ++b) {
      for (int s = eff_cut_lo; s <= eff_cut_hi; ++s) {
        if (is_obs(M.pb[M.A[(size_t) s + 4][b]].d)) dir_dcand.push_back(M.pb[M.A[(size_t) s + 4][b]].d);
        if (is_obs(M.pb[M.E[(size_t) s + 4][b]].d)) dir_dcand.push_back(M.pb[M.E[(size_t) s + 4][b]].d);
        if (is_obs(M.pb[M.W[(size_t) s][b]].d)) dir_dcand.push_back(M.pb[M.W[(size_t) s][b]].d);
      }
    }
    for (int b = 0; b < 32; ++b) {
      for (int s = eff_first; s <= eff_last; ++s) {
        if (s >= eff_cut_lo && s <= eff_cut_hi) continue;
        if (is_obs(M.pb[M.A[(size_t) s + 4][b]].d)) dir_dcand.push_back(M.pb[M.A[(size_t) s + 4][b]].d);
        if (is_obs(M.pb[M.E[(size_t) s + 4][b]].d)) dir_dcand.push_back(M.pb[M.E[(size_t) s + 4][b]].d);
        if (is_obs(M.pb[M.W[(size_t) s][b]].d)) dir_dcand.push_back(M.pb[M.W[(size_t) s][b]].d);
      }
    }
    if (opt.decide == 3 || opt.dir_guide > 0) {
      for (int b = 0; b < 32; ++b) {
        for (int s = eff_cut_lo; s <= eff_cut_hi; ++s) {
          if (is_obs(M.pb[M.A[(size_t) s + 4][b]].f)) dir_dcand.push_back(M.pb[M.A[(size_t) s + 4][b]].f);
          if (is_obs(M.pb[M.E[(size_t) s + 4][b]].f)) dir_dcand.push_back(M.pb[M.E[(size_t) s + 4][b]].f);
        }
      }
    }
  } else {
    for (int s : step_order) {
      for (int j = 0; j < 32; ++j) if (is_obs(M.pb[M.A[(size_t) s + 4][j]].d)) dir_dcand.push_back(M.pb[M.A[(size_t) s + 4][j]].d);
      for (int j = 0; j < 32; ++j) if (is_obs(M.pb[M.E[(size_t) s + 4][j]].d)) dir_dcand.push_back(M.pb[M.E[(size_t) s + 4][j]].d);
      for (int j = 0; j < 32; ++j) if (is_obs(M.pb[M.W[(size_t) s][j]].d)) dir_dcand.push_back(M.pb[M.W[(size_t) s][j]].d);
    }
    if (opt.decide == 3 || opt.dir_guide > 0) {
      for (int s : step_order) {
        for (int j = 0; j < 32; ++j) if (is_obs(M.pb[M.A[(size_t) s + 4][j]].f)) dir_dcand.push_back(M.pb[M.A[(size_t) s + 4][j]].f);
        for (int j = 0; j < 32; ++j) if (is_obs(M.pb[M.E[(size_t) s + 4][j]].f)) dir_dcand.push_back(M.pb[M.E[(size_t) s + 4][j]].f);
        for (int j = 0; j < 32; ++j) if (is_obs(M.pb[M.W[(size_t) s][j]].f)) dir_dcand.push_back(M.pb[M.W[(size_t) s][j]].f);
      }
    }
  }
  if (opt.decide > 0 && opt.dir != PincerDir::DEFAULT) {
    dcand = dir_dcand;
    if (opt.decide == 2) {
      std::vector<uint8_t> in(nv, 0);
      for (int v : dcand) in[(size_t) v] = 1;
      for (size_t i = 1; i < M.pb.size(); ++i) {
        int d = M.pb[i].d;
        if (is_obs(d) && !in[(size_t) d]) { dcand.push_back(d); in[(size_t) d] = 1; }
      }
    }
    dnext = 0;
  }
  dir_dnext = 0;

  if (opt.ww > 0 && opt.dir != PincerDir::DEFAULT) ww_rebuild_order();
}

void ShaProp::ww_rebuild_order() {
  const size_t N = wwadd.size();
  if (N == 0) return;
  auto kind_prio = [&](char k) -> int {
    switch (opt.dir) {
    case PincerDir::TOP:
      return k == 'W' ? 0 : k == 'E' ? 1 : k == 'A' ? 2 : 3;
    case PincerDir::BOTTOM:
    case PincerDir::MIDDLE_OUT:
    case PincerDir::WORDWISE_PINCER:
      return k == 'A' ? 0 : k == 'E' ? 1 : k == 'T' ? 2 : 3;
    case PincerDir::PINCER_IN:
    case PincerDir::ENTROPY_PINCER:
      return k == 'E' ? 0 : k == 'A' ? 1 : k == 'T' ? 2 : 3;
    default:
      return k == 'W' ? 0 : k == 'A' ? 1 : k == 'E' ? 2 : 3;
    }
  };
  auto tier_of = [&](const WwAdd &wa) -> int {
    if (opt.dir == PincerDir::WORDWISE_PINCER) {
      const int seam_lo = std::min(M.steps - 1, eff_cut_lo + 1);
      const int seam_hi = std::max(0, eff_cut_hi - 1);
      if (wa.step == seam_lo && (wa.kind == 'A' || wa.kind == 'E')) return 0;
      if (wa.step == seam_hi && (wa.kind == 'A' || wa.kind == 'E')) return 1;
      if (wa.step >= eff_cut_lo && wa.step <= eff_cut_hi) return 2;
      if (wa.step >= eff_first && wa.step <= eff_last) return 3;
      return 4;
    }
    if (opt.dir == PincerDir::VERTICAL_LSB) {
      if (wa.step >= eff_cut_lo && wa.step <= eff_cut_hi) return 0;
      if (wa.step >= eff_first && wa.step <= eff_last) return 1;
      return 2;
    }
    return 0;
  };

  std::vector<uint32_t> perm(N);
  for (size_t i = 0; i < N; ++i) perm[i] = (uint32_t) i;
  std::stable_sort(perm.begin(), perm.end(), [&](uint32_t a, uint32_t b) {
    const WwAdd &wa = wwadd[a], &wb = wwadd[b];
    const int ta = tier_of(wa), tb = tier_of(wb);
    if (ta != tb) return ta < tb;
    const int ra = (wa.step >= 0 && wa.step < (int) step_rank.size()) ? step_rank[(size_t) wa.step] : M.steps;
    const int rb = (wb.step >= 0 && wb.step < (int) step_rank.size()) ? step_rank[(size_t) wb.step] : M.steps;
    if (ra != rb) return ra < rb;
    return kind_prio(wa.kind) < kind_prio(wb.kind);
  });

  std::vector<uint32_t> inv(N);
  std::vector<WwAdd> new_wwadd(N);
  std::vector<uint64_t> new_marked(ww_marked.size(), 0);
  ww_bridge_mask.assign(ww_marked.size(), 0);
  for (size_t new_q = 0; new_q < N; ++new_q) {
    const uint32_t old_q = perm[new_q];
    inv[old_q] = (uint32_t) new_q;
    new_wwadd[new_q] = wwadd[old_q];
    if ((ww_marked[old_q >> 6] >> (old_q & 63)) & 1ULL)
      new_marked[new_q >> 6] |= 1ULL << (new_q & 63);
    if (new_wwadd[new_q].step >= eff_cut_lo && new_wwadd[new_q].step <= eff_cut_hi)
      ww_bridge_mask[new_q >> 6] |= 1ULL << (new_q & 63);
  }
  wwadd.swap(new_wwadd);
  ww_marked.swap(new_marked);
  for (uint32_t &q : wwm) q = inv[q];
  for (size_t p = 0; p + 1 < wwm_begin.size(); ++p)
    std::sort(wwm.begin() + wwm_begin[p], wwm.begin() + wwm_begin[p + 1]);
}

int ShaProp::dir_pick_entropy_var() {
  int best_s = -1;
  int32_t best_ent = INT32_MAX;
  int best_var = 0;
  for (int s = eff_first; s <= eff_last; ++s) {
    const int32_t e = ((size_t) s < step_ent_mb.size()) ? step_ent_mb[(size_t) s] : 0;
    if (e <= 0 && best_s >= 0) continue;
    int cand = 0;
    for (int v : step_dcands[(size_t) s]) {
      if (!val[v]) { cand = v; break; }
    }
    if (!cand) continue;
    const int32_t key = e > 0 ? e : 1000000;
    if (key < best_ent || (key == best_ent && (best_s < 0 || step_rank[(size_t) s] < step_rank[(size_t) best_s]))) {
      best_ent = key;
      best_s = s;
      best_var = cand;
    }
  }
  if (!best_var) {
    for (int s : step_order) {
      for (int v : step_dcands[(size_t) s]) {
        if (!val[v]) { best_var = v; break; }
      }
      if (best_var) break;
    }
  }
  if (!best_var) return 0;
  stats.decisions++;
  stats.dir_decisions++;
  return dphase[best_var] > 0 ? best_var : -best_var;
}

int ShaProp::dir_pick_guide_var() {
  if (opt.dir == PincerDir::ENTROPY_PINCER) return dir_pick_entropy_var();
  while (dir_dnext < dir_dcand.size()) {
    int v = dir_dcand[dir_dnext];
    if (!val[v]) {
      stats.dir_decisions++;
      return dphase[v] > 0 ? v : -v;
    }
    dir_dnext++;
  }
  return 0;
}

void ShaProp::wc_eval_board(bool is_initial) {
  wc_gvars.clear();
  if (opt.wc_topk <= 0 || M.steps <= 0) return;
  const uint64_t t0 = ticks();

  uint8_t A_win[weightcraft::R_WIN][weightcraft::BITS];
  uint8_t E_win[weightcraft::R_WIN][weightcraft::BITS];
  uint8_t W_win[weightcraft::R_WIN][weightcraft::BITS];
  std::memset(A_win, 0x0F, sizeof(A_win));
  std::memset(E_win, 0x0F, sizeof(E_win));
  std::memset(W_win, 0x0F, sizeof(W_win));

  const int max_r0 = std::max(0, M.steps - weightcraft::R_WIN);
  const int r0 = std::max(0, std::min(max_r0, ((eff_cut_lo + eff_cut_hi) / 2) - 7));
  for (int r = 0; r < weightcraft::R_WIN; ++r) {
    const int t = r0 + r;
    const int idx = t + 4;
    if (idx >= 0 && (size_t) idx < M.A.size() && (size_t) idx < M.E.size()) {
      for (int b = 0; b < 32; ++b) {
        const int pa = M.A[(size_t) idx][b];
        const int pe = M.E[(size_t) idx][b];
        if (pa > 0 && (size_t) pa < mask.size()) A_win[r][b] = shaman_mask_to_4bp(mask[(size_t) pa]);
        if (pe > 0 && (size_t) pe < mask.size()) E_win[r][b] = shaman_mask_to_4bp(mask[(size_t) pe]);
      }
    }
    if (t >= 0 && (size_t) t < M.W.size()) {
      for (int b = 0; b < 32; ++b) {
        const int pw = M.W[(size_t) t][b];
        if (pw > 0 && (size_t) pw < mask.size()) W_win[r][b] = shaman_mask_to_4bp(mask[(size_t) pw]);
      }
    }
  }

  std::vector<weightcraft::CellGuidance> cells;
  if (!opt.wc_v2) {
    cells = weightcraft::rank_bridge_cells(A_win, E_win, W_win, r0, eff_cut_lo, eff_cut_hi, nullptr, opt.wc_feas_mask);
  } else {
    auto v2_cells = weightcraft_v2::rank_bridge_cells(A_win, E_win, W_win, r0, eff_cut_lo, eff_cut_hi);
    cells.reserve(v2_cells.size());
    for (const auto &c : v2_cells) {
      weightcraft::CellGuidance cg;
      cg.reg = c.reg; cg.round = c.round; cg.bit = c.bit;
      cg.prio = c.prio; cg.best_move = c.best_move;
      cg.diff_prob = c.diff_prob; cg.u_prob = c.u_prob; cg.one_prob = c.one_prob;
      cells.push_back(cg);
    }
  }
  if (opt.pincer_bits > 0 || opt.pincer_round) {
    const RoundPincerZones rz = compute_round_pincer_zones(M.steps, eff_first, eff_last, eff_cut_lo, eff_cut_hi);
    float min_p = 0.0f;
    for (const auto &c : cells) if (c.prio < min_p) min_p = c.prio;
    const float shift = -min_p + 0.1f;
    std::stable_sort(cells.begin(), cells.end(),
                     [&](const weightcraft::CellGuidance &a, const weightcraft::CellGuidance &b) {
      if (opt.pincer_bits > 0 && opt.pincer_mode == PincerBitMode::HARD) {
        const bool pa = is_polar_bit(a.bit, opt.pincer_bits);
        const bool pb = is_polar_bit(b.bit, opt.pincer_bits);
        if (pa != pb) return pa;
      }
      if (opt.pincer_round && opt.pincer_mode == PincerBitMode::HARD) {
        const int ta = round_pincer_tier(a.round, eff_first, eff_last, rz);
        const int tb = round_pincer_tier(b.round, eff_first, eff_last, rz);
        if (ta != tb) return ta < tb;
      }
      float sa = a.prio + shift;
      float sb = b.prio + shift;
      if (opt.pincer_bits > 0 && opt.pincer_mode == PincerBitMode::SOFT) {
        if (is_polar_bit(a.bit, opt.pincer_bits)) sa *= opt.pincer_boost;
        if (is_polar_bit(b.bit, opt.pincer_bits)) sb *= opt.pincer_boost;
      }
      if (opt.pincer_round) {
        auto rmult = [&](const weightcraft::CellGuidance &c) -> float {
          const int t = round_pincer_tier(c.round, eff_first, eff_last, rz);
          if (t == 0) return 16.0f;
          if (t == 1) return 4.0f;
          if (c.reg == 0 && c.round == rz.knot_round && c.bit >= 14) return 0.25f;
          return 1.0f;
        };
        sa *= rmult(a);
        sb *= rmult(b);
      }
      return sa > sb;
    });
  }
  const size_t nv = val.size();
  const int lim_k = std::min((int) cells.size(), opt.wc_topk);
  wc_gvars.reserve((size_t) lim_k);
  for (int i = 0; i < lim_k; ++i) {
    const auto &c = cells[(size_t) i];
    const int idx = c.round + 4;
    if (idx < 0 || (size_t) idx >= M.A.size() || c.bit < 0 || c.bit >= 32) continue;
    const int pbid = (c.reg == 0) ? M.A[(size_t) idx][c.bit] : M.E[(size_t) idx][c.bit];
    if (pbid <= 0 || (size_t) pbid >= M.pb.size()) continue;
    const PairBit &pb = M.pb[(size_t) pbid];
    const int dv = (pb.d > 0 && (size_t) pb.d < nv && M.var_pb[(size_t) pb.d] >= 0) ? pb.d : 0;
    const int fv = (pb.f > 0 && (size_t) pb.f < nv && M.var_pb[(size_t) pb.f] >= 0) ? pb.f : 0;
    const int8_t dp = (opt.wc_neural_phase && c.diff_prob > 0.50f) ? 1 : -1;
    const int8_t fp = (opt.wc_neural_phase && ((dp > 0) ? (c.u_prob > 0.50f) : (c.one_prob > 0.50f))) ? 1 : -1;
    if (dv) dphase[(size_t) dv] = dp;
    if (fv) dphase[(size_t) fv] = fp;
    if (dv || fv) wc_gvars.push_back({dv, fv});
  }
  // Seed CaDiCaL decision phase on high-confidence neural bridge cells on initial root evaluation
  // so even after opening handoff to VSIDS, WeightCraft's learned quiet/active polarity persists cleanly.
  if (is_initial && opt.wc_neural_phase && !opt.spectral_sat) {
    wc_phased_vars.reserve(cells.size());
    for (const auto &c : cells) {
      const int idx = c.round + 4;
      if (idx < 0 || (size_t) idx >= M.A.size() || c.bit < 0 || c.bit >= 32) continue;
      const int pbid = (c.reg == 0) ? M.A[(size_t) idx][c.bit] : M.E[(size_t) idx][c.bit];
      if (pbid <= 0 || (size_t) pbid >= M.pb.size()) continue;
      const PairBit &pb = M.pb[(size_t) pbid];
      if (pb.d > 0 && (size_t) pb.d < nv && std::abs(c.diff_prob - 0.50f) >= 0.10f) {
        solver->phase(c.diff_prob > 0.50f ? pb.d : -pb.d);
        wc_phased_vars.push_back(pb.d);
      }
    }
  }
  stats.wc_evals++;
  stats.ticks_wc += ticks() - t0;
}

void ShaProp::wc_init_once() {
  wc_ready = true;
  wc_active = false;
  wc_gvars.clear();
  wc_last_eval_confl = -1;
  if (opt.wc_topk <= 0 || M.steps <= 0) return;
  wc_eval_board(/*is_initial=*/true);
  wc_confl0 = solver->get_statistic_value("conflicts");
  wc_active = !wc_gvars.empty();
  if (wc_active) wc_last_eval_confl = 0;
}

int ShaProp::wc_decide() {
  if (!wc_active) return 0;
  const int64_t dc = (opt.wc_max_confl > 0 || opt.wc_reeval_confl > 0)
                         ? (solver->get_statistic_value("conflicts") - wc_confl0)
                         : 0;
  if (opt.wc_max_confl > 0 && dc >= (int64_t) opt.wc_max_confl) {
    wc_active = false;
    return 0;
  }
  if (opt.wc_reeval_confl > 0 && dc > wc_last_eval_confl &&
      (dc - wc_last_eval_confl) >= (int64_t) opt.wc_reeval_confl) {
    wc_eval_board(/*is_initial=*/false);
    wc_last_eval_confl = dc;
  }
  for (const auto &gv : wc_gvars) {
    if (gv.d && val[(size_t) gv.d] == 0) {
      stats.wc_decisions++;
      return (dphase[(size_t) gv.d] > 0) ? gv.d : -gv.d;
    }
    if (gv.d && val[(size_t) gv.d] > 0 && gv.f && val[(size_t) gv.f] == 0) {
      stats.wc_decisions++;
      return (dphase[(size_t) gv.f] > 0) ? gv.f : -gv.f;
    }
  }
  return 0;
}

void ShaProp::spectral_init_once() {
  spectral_ready = true;
  if (M.steps <= 0) return;
  const uint64_t t0 = ticks();
  const int open_lo = std::min(eff_last, eff_cut_lo + 1);
  const int open_hi = std::max(open_lo, eff_cut_hi - 1);
  std::vector<int> lits;
  compute_spectral_prior_phases(M, mask.data(), open_lo, open_hi, opt.spectral_thresh, lits);
  const size_t nv = val.size();
  spectral_phased_vars.reserve(lits.size());
  for (int lit : lits) {
    const int v = lit < 0 ? -lit : lit;
    if (v > 0 && (size_t) v < nv) {
      solver->phase(lit);
      dphase[(size_t) v] = (lit > 0) ? 1 : -1;
      spectral_phased_vars.push_back(v);
    }
  }
  stats.spectral_evals++;
  stats.spectral_phases += lits.size();
  stats.ticks_spectral += ticks() - t0;
}

void ShaProp::polar_phase_init_once() {
  polar_phase_ready = true;
  polar_phase_active = false;
  if (opt.polar_phase == PolarPhaseMode::OFF || M.steps <= 0) return;
  const uint64_t t0 = ticks();
  // Keep open d quiet unless spectral_sat or wc_prior is already setting differential polarity
  const bool quiet_d = !opt.spectral_sat && !opt.wc_prior;
  PolarPhaseResult res = compute_polar_phase_hints(
      M, mask.data(), eff_first, eff_last, opt.polar_phase, opt.polar_scope, quiet_d);
  const size_t nv = val.size();
  polar_phased_vars.clear();
  polar_phased_vars.reserve(res.lits.size());
  for (int lit : res.lits) {
    const int v = lit < 0 ? -lit : lit;
    if (v > 0 && (size_t) v < nv) {
      solver->phase(lit);
      dphase[(size_t) v] = (lit > 0) ? 1 : -1;
      polar_phased_vars.push_back(v);
    }
  }
  polar_confl0 = solver->get_statistic_value("conflicts");
  polar_phase_active = !polar_phased_vars.empty();
  stats.polar_phase_vars += polar_phased_vars.size();
  stats.polar_phase_zeros += res.n_zeros;
  stats.polar_phase_ones += res.n_ones;
  stats.polar_phase_ch_severs += res.n_ch_severs;
  stats.ticks_pincer += ticks() - t0;
}

void ShaProp::polar_phase_maybe_release() {
  if (!polar_phase_active || opt.polar_release_confl <= 0) return;
  const int64_t dc = solver->get_statistic_value("conflicts") - polar_confl0;
  if (dc >= (int64_t) opt.polar_release_confl) {
    for (int v : polar_phased_vars) restore_var_phase(v);
    stats.polar_phase_released += polar_phased_vars.size();
    polar_phased_vars.clear();
    polar_phase_active = false;
  }
}

void ShaProp::pincer_init_once() {
  pincer_ready = true;
  pincer_active = false;
  pincer_cands.clear();
  pincer_polar_count = 0;
  pincer_outer_count = 0;
  pincer_dnext = 0;
  if ((opt.pincer_bits <= 0 && !opt.pincer_round) || M.steps <= 0) return;
  const uint64_t t0 = ticks();

  pincer_zones = compute_round_pincer_zones(M.steps, eff_first, eff_last, eff_cut_lo, eff_cut_hi);
  std::vector<int> rorder;
  build_outward_in_round_order(M.steps, pincer_zones, rorder, pincer_round_rank);

  if (opt.ww > 0 && opt.pincer_round && opt.dir == PincerDir::DEFAULT) {
    step_order = rorder;
    step_rank = pincer_round_rank;
    ww_rebuild_order();
  }

  const size_t nv = val.size();
  auto is_obs = [&](int v) -> bool { return v > 0 && (size_t) v < nv && M.var_pb[(size_t) v] >= 0; };

  std::vector<PincerCand> diff_cands;
  std::vector<PincerCand> val_cands;
  diff_cands.reserve(1024);
  val_cands.reserve(1024);

  const int K = opt.pincer_bits;
  for (int s = eff_first; s <= eff_last; ++s) {
    const int rtier = round_pincer_tier(s, eff_first, eff_last, pincer_zones);
    const int rrank = (s >= 0 && (size_t) s < pincer_round_rank.size()) ? pincer_round_rank[(size_t) s] : M.steps;
    const WordPB *words[3] = {
      ((size_t) (s + 4) < M.A.size()) ? &M.A[(size_t) (s + 4)] : nullptr,
      ((size_t) (s + 4) < M.E.size()) ? &M.E[(size_t) (s + 4)] : nullptr,
      ((size_t) s < M.W.size()) ? &M.W[(size_t) s] : nullptr
    };
    for (int reg = 0; reg < 3; ++reg) {
      if (!words[reg]) continue;
      for (int b = 0; b < 32; ++b) {
        const int pbid = (*words[reg])[b];
        if (pbid <= 0 || (size_t) pbid >= M.pb.size()) continue;
        const Mask m = mask[(size_t) pbid];
        const int pop = __builtin_popcount((unsigned) m);
        if (pop <= 1) continue;
        const PairBit &pb = M.pb[(size_t) pbid];
        const int dv = is_obs(pb.d) ? pb.d : 0;
        const int fv = is_obs(pb.f) ? pb.f : 0;
        if (!dv && !fv) continue;

        const bool d_open = (dv && val[(size_t) dv] == 0)
                         || (dv && val[(size_t) dv] > 0 && fv && val[(size_t) fv] == 0);
        const uint8_t is_pol = (K > 0) ? (is_polar_bit(b, K) ? 1u : 0u) : 1u;

        // Bit-level High & Low score: polar bits boosted by opt.pincer_boost, boundary proximity tiebreak
        float s_bit = 1.0f;
        if (K > 0) {
          s_bit = is_pol ? opt.pincer_boost : 1.0f;
          s_bit *= (1.0f + 0.25f * (float) (15 - polar_bit_dist(b)) / 15.0f);
        }
        // Outward-In Round score: outer head/tail >> shoulders >> congested middle (A[knot][14..31] last)
        float s_round = 1.0f;
        if (opt.pincer_round) {
          if (rtier == 0) s_round = 16.0f;
          else if (rtier == 1) s_round = 4.0f;
          else if (reg == 0 && s == pincer_zones.knot_round && b >= 14) s_round = 0.25f;
          else s_round = 1.0f;
          s_round *= (1.0f + 0.20f * (float) (M.steps - rrank) / (float) std::max(1, M.steps));
        }
        const float s_mrv = (pop == 2) ? 2.5f : (pop == 3) ? 1.4f : 1.0f;
        const float s_reg = (reg == 2) ? 1.15f : (reg == 1 ? 1.05f : 1.00f);

        PincerCand c;
        c.pbid = pbid;
        c.d = dv;
        c.f = fv;
        c.step = (int16_t) s;
        c.bit = (uint8_t) b;
        c.reg = (uint8_t) reg;
        c.round_tier = (uint8_t) rtier;
        c.is_polar = is_pol;
        c.is_val_only = d_open ? 0u : 1u;
        c.score = s_bit * s_round * s_mrv * s_reg;
        if (d_open) diff_cands.push_back(c);
        else if (fv && val[(size_t) fv] == 0) val_cands.push_back(c);
      }
    }
  }

  pincer_cands = std::move(diff_cands);
  if (opt.pincer_round && opt.pincer_round_vals) {
    // Include outer-anchor value bits so round pincer can anchor head/tail even when outer d are pinned
    for (const auto &vc : val_cands) {
      if (vc.round_tier == 0) pincer_cands.push_back(vc);
    }
  } else if (pincer_cands.size() < 16 && !val_cands.empty()) {
    // Pure value-lifting instance: fall back cleanly to value layer
    pincer_cands.insert(pincer_cands.end(), val_cands.begin(), val_cands.end());
  }

  if (K > 0 && opt.pincer_mode == PincerBitMode::HARD) {
    std::stable_sort(pincer_cands.begin(), pincer_cands.end(),
                     [&](const PincerCand &a, const PincerCand &b) {
      if (a.is_polar != b.is_polar) return a.is_polar > b.is_polar;
      if (a.is_val_only != b.is_val_only) return a.is_val_only < b.is_val_only;
      if (opt.pincer_round && a.round_tier != b.round_tier) return a.round_tier < b.round_tier;
      if (opt.pincer_round) {
        const int ra = pincer_round_rank[(size_t) a.step];
        const int rb = pincer_round_rank[(size_t) b.step];
        if (ra != rb) return ra < rb;
      }
      const int da = polar_bit_dist(a.bit), db = polar_bit_dist(b.bit);
      if (da != db) return da < db;
      return a.score > b.score;
    });
    for (const auto &c : pincer_cands) {
      if (c.is_polar) pincer_polar_count++;
      else break;
    }
  } else if (opt.pincer_round && K == 0) {
    std::stable_sort(pincer_cands.begin(), pincer_cands.end(),
                     [&](const PincerCand &a, const PincerCand &b) {
      if (a.round_tier != b.round_tier) return a.round_tier < b.round_tier;
      if (a.is_val_only != b.is_val_only) return a.is_val_only < b.is_val_only;
      const int ra = pincer_round_rank[(size_t) a.step];
      const int rb = pincer_round_rank[(size_t) b.step];
      if (ra != rb) return ra < rb;
      return a.score > b.score;
    });
    for (const auto &c : pincer_cands) {
      if (c.round_tier < 2) pincer_outer_count++;
      else break;
    }
    if (opt.pincer_mode == PincerBitMode::SOFT && opt.pincer_topk > 0
        && (int) pincer_cands.size() > opt.pincer_topk) {
      pincer_cands.resize((size_t) opt.pincer_topk);
    }
  } else {
    // Soft Bit-Level Polar Pincer (optionally combined with Outward-In Round Pincer)
    std::stable_sort(pincer_cands.begin(), pincer_cands.end(),
                     [](const PincerCand &a, const PincerCand &b) {
      if (a.is_val_only != b.is_val_only) return a.is_val_only < b.is_val_only;
      return a.score > b.score;
    });
    if (opt.pincer_topk > 0 && (int) pincer_cands.size() > opt.pincer_topk)
      pincer_cands.resize((size_t) opt.pincer_topk);
  }

  pincer_confl0 = solver->get_statistic_value("conflicts");
  pincer_active = !pincer_cands.empty();
  stats.ticks_pincer += ticks() - t0;
}

int ShaProp::pincer_decide() {
  if (!pincer_active) return 0;
  const int eff_mc = (opt.pincer_max_confl >= 0)
                         ? opt.pincer_max_confl
                         : ((opt.pincer_mode == PincerBitMode::HARD && opt.pincer_bits > 0) ? 0 : 64);
  if (eff_mc > 0) {
    const int64_t dc = solver->get_statistic_value("conflicts") - pincer_confl0;
    if (dc >= (int64_t) eff_mc) {
      pincer_active = false;
      return 0;
    }
  }
  size_t lim_n = pincer_cands.size();
  if (opt.pincer_bits > 0 && opt.pincer_mode == PincerBitMode::HARD) {
    // Hard polar bit mask: strictly defer middle bits [K..31-K] until all active polar bits are assigned
    lim_n = pincer_polar_count;
  } else if (opt.pincer_round && opt.pincer_bits == 0 && opt.pincer_mode == PincerBitMode::HARD && pincer_outer_count > 0) {
    // Hard round mask: strictly defer congested middle rounds until outer anchor rounds are assigned
    lim_n = pincer_outer_count;
  }

  auto pick_var = [&](const PincerCand &c) -> int {
    if (!c.is_val_only) {
      if (c.d && val[(size_t) c.d] == 0) return c.d;
      if (c.d && val[(size_t) c.d] > 0 && c.f && val[(size_t) c.f] == 0) return c.f;
      return 0;
    }
    return (c.f && val[(size_t) c.f] == 0) ? c.f : 0;
  };

  // Advance pincer_dnext past already-assigned prefix
  while (pincer_dnext < lim_n && pick_var(pincer_cands[pincer_dnext]) == 0) pincer_dnext++;
  if (pincer_dnext >= lim_n) return 0;

  size_t chosen = pincer_dnext;
  if (opt.pincer_mrv) {
    // Prefer an unassigned candidate in the same priority tier whose 4BP mask has narrowed to popcount==2
    const uint8_t base_rt = pincer_cands[chosen].round_tier;
    const uint8_t base_vo = pincer_cands[chosen].is_val_only;
    if (__builtin_popcount((unsigned) mask[(size_t) pincer_cands[chosen].pbid]) > 2) {
      const size_t scan_end = std::min(lim_n, pincer_dnext + 128u);
      for (size_t i = pincer_dnext + 1; i < scan_end; ++i) {
        const PincerCand &c = pincer_cands[i];
        if (opt.pincer_round && c.round_tier > base_rt) break;
        if (c.is_val_only > base_vo) break;
        if (__builtin_popcount((unsigned) mask[(size_t) c.pbid]) == 2 && pick_var(c) != 0) {
          chosen = i;
          break;
        }
      }
    }
  }

  const PincerCand &c = pincer_cands[chosen];
  const int v = pick_var(c);
  if (!v) return 0;

  const int k_diag = (opt.pincer_bits > 0) ? opt.pincer_bits : 8;
  stats.pincer_decisions++;
  if (is_polar_low(c.bit, k_diag)) stats.pincer_polar_low_dec++;
  else if (is_polar_high(c.bit, k_diag)) stats.pincer_polar_high_dec++;
  else stats.pincer_middle_dec++;
  if (c.round_tier == 0) stats.pincer_round_outer_dec++;
  else if (c.round_tier == 2) stats.pincer_round_mid_dec++;

  return (dphase[(size_t) v] > 0) ? v : -v;
}

int ShaProp::cb_decide() {
  if (__builtin_expect(!bounds_ready && (opt.dir != PincerDir::DEFAULT || opt.wc_prior || opt.spectral_sat || opt.pincer_any() || opt.automod_sha_carry_phase), 0)) {
    detect_bridge_bounds();
    if (opt.dir != PincerDir::DEFAULT) dir_init_once();
  }
  if (__builtin_expect(opt.polar_phase != PolarPhaseMode::OFF && !polar_phase_ready, 0))
    polar_phase_init_once();
  if (__builtin_expect(polar_phase_active && opt.polar_release_confl > 0, 0))
    polar_phase_maybe_release();
  if (__builtin_expect(opt.spectral_sat && !spectral_ready, 0))
    spectral_init_once();
  if (__builtin_expect(opt.wc_prior && !wc_ready, 0))
    wc_init_once();
  if (__builtin_expect((opt.pincer_bits > 0 || opt.pincer_round) && !pincer_ready, 0))
    pincer_init_once();
  if (__builtin_expect(opt.seismic.active(), 0)) {
    size_t rst_lvl = 0;
    if (seismic_eng.should_force_restart(lim.size(), rst_lvl, stats.seismic)) {
      solver->force_backtrack((int) rst_lvl);
      return 0;
    }
  }
  if (__builtin_expect(opt.nnue, 0)) {
    if (nnue_maybe_restart()) return 0;
  }
  if (opt.wc_prior) {
    const int lit = wc_decide();
    if (lit) return lit;
  }
  if ((opt.pincer_bits > 0 || opt.pincer_round) && !opt.wc_prior && opt.ww == 0) {
    const int lit = pincer_decide();
    if (lit) return lit;
  }
  if (__builtin_expect(opt.sw.mode != SW_NONE, 0)) {
    const int lit = sw_eng.decide(wf_eng, stats.wf, ck, val, mask, stamp, dphase, trail_sz, stats.sw);
    if (lit) return lit;
  } else {
    if (__builtin_expect(opt.wf.mode > 0, 0)) {
      const int lit = wf_eng.decide(val, mask, stamp, dphase, trail_sz, stats.wf);
      if (lit) return lit;
    }
    if (__builtin_expect(opt.ck.mode > 0, 0)) {
      const int lit = ck_decide();
      if (lit) return lit;
    }
  }
  if (__builtin_expect(opt.seismic.active(), 0)) {
    const int lit = seismic_eng.decide(val, mask, stamp, dphase, trail_sz, lim.size(), stats.seismic);
    if (lit) return lit;
  }
  if (opt.ww) {
    const int lit = ww_decide();
    if (lit) return lit;
  }
  if (opt.decide) {
    if (opt.dir == PincerDir::ENTROPY_PINCER) {
      const int lit = dir_pick_entropy_var();
      if (lit) return lit;
    } else {
      while (dnext < dcand.size()) {
        int v = dcand[dnext];
        if (!val[v]) {
          stats.decisions++;
          return dphase[v] > 0 ? v : -v;
        }
        dnext++;
      }
    }
    return 0;
  }
  if (opt.dir_guide > 0 && (int) lim.size() <= opt.dir_depth) {
    const int lit = dir_pick_guide_var();
    if (lit) return lit;
  } else if (opt.dir == PincerDir::WORDWISE_PINCER && opt.dir_seam_first && (int) lim.size() <= opt.dir_depth) {
    for (int v : seam_cands) {
      if (!val[v]) {
        stats.dir_decisions++;
        return dphase[v] > 0 ? v : -v;
      }
    }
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
    for (int i = 0; i < (kind == 'W' ? (int) M.W.size() : M.steps); i++)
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
        wa.step = i;
        wa.kind = kind;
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
  ww_bridge_mask.assign(ww_marked.size(), ~0ULL);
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

int ShaProp::ww_decide_entropy() {
  for (;;) {
    int best_q = -1;
    int32_t best_ent = INT32_MAX;
    int best_rank = INT_MAX;
    for (size_t i = 0; i < ww_marked.size(); ++i) {
      uint64_t m = ww_marked[i];
      while (m) {
        const uint64_t bit = m & (0 - m);
        m &= ~bit;
        const uint32_t q = (uint32_t) (i * 64 + __builtin_ctzll(bit));
        const WwAdd &wa = wwadd[q];
        const int s = wa.step;
        const int32_t e = (s >= 0 && (size_t) s < step_ent_mb.size() && step_ent_mb[(size_t) s] > 0)
                              ? step_ent_mb[(size_t) s]
                              : 1000000;
        const int r = (s >= 0 && (size_t) s < step_rank.size()) ? step_rank[(size_t) s] : M.steps;
        if (e < best_ent || (e == best_ent && r < best_rank)) {
          best_ent = e;
          best_rank = r;
          best_q = (int) q;
        }
      }
    }
    if (best_q < 0) return 0;
    const uint64_t b = 1ULL << (best_q & 63);
    ww_marked[(size_t) best_q >> 6] &= ~b;
    const int lit = ww_visit((uint32_t) best_q);
    if (lit) {
      if (opt.ww_rearm) ww_marked[(size_t) best_q >> 6] |= b;
      return lit;
    }
  }
}

int ShaProp::ww_visit_min_bit(uint32_t q, int &best_bit) {
  best_bit = 32;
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
  int idx[6];
  WwDerived out[6];
  bool dead = false;
  const int nd = opt.ww_v2
                     ? ww_addition_v2(w, wa.nin, wa.plus, idx, out, &dead)
                     : ww_addition(w, wa.nin, wa.plus, opt.ww, idx, out, opt.ww_prune_hyp, &dead);
  if (nd) stats.ww_derived++;
  if (dead) stats.ww_dead++;
  const bool dfirst = opt.ww >= 3 || opt.ww_v2;
  int best_lit = 0;
  for (int i = 0; i < nd; i++) {
    if (!(wa.plus >> idx[i] & 1)) continue;
    const std::array<int, 32> &pbs = wwpb[(size_t) wa.word[idx[i]]];
    const WwDerived &o = out[i];
    for (uint32_t chg = o.u | o.n | o.dash | o.x; chg;) {
      const int j = __builtin_ctz(chg);
      if (j >= best_bit) break;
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
        if (lit && !val[std::abs(lit)]) {
          best_bit = j;
          best_lit = lit;
          break;
        }
    }
  }
  return best_lit;
}

int ShaProp::ww_decide_vertical_lsb() {
  auto scan_mask = [&](bool bridge_only) -> int {
    int best_bit = 32, best_lit = 0, best_q = -1;
    for (size_t i = 0; i < ww_marked.size(); ++i) {
      uint64_t m = ww_marked[i] & (bridge_only ? ww_bridge_mask[i] : ~ww_bridge_mask[i]);
      while (m) {
        const uint64_t bit = m & (0 - m);
        m &= ~bit;
        const uint32_t q = (uint32_t) (i * 64 + __builtin_ctzll(bit));
        int b = 32;
        const int lit = ww_visit_min_bit(q, b);
        if (!lit) {
          ww_marked[i] &= ~bit;
        } else if (b < best_bit) {
          best_bit = b;
          best_lit = lit;
          best_q = (int) q;
          if (best_bit == 0) break;
        }
      }
      if (best_bit == 0) break;
    }
    if (best_lit && best_q >= 0 && !opt.ww_rearm)
      ww_marked[(size_t) best_q >> 6] &= ~(1ULL << (best_q & 63));
    return best_lit;
  };
  int lit = scan_mask(true);
  if (!lit) lit = scan_mask(false);
  return lit;
}

// Visit the marked additions in order, unmarking each, until one yields a
// decision (--ww-rearm: that one stays marked; if the solver tells us of the
// decision, it marks the addition anyway).
int ShaProp::ww_decide() {
  const uint64_t t0 = ticks();
  stats.ww_calls++;
  int lit = 0;
  if (opt.dir == PincerDir::ENTROPY_PINCER) {
    lit = ww_decide_entropy();
  } else if (opt.dir == PincerDir::VERTICAL_LSB) {
    lit = ww_decide_vertical_lsb();
  } else if (opt.pincer_bits > 0 && opt.pincer_mode == PincerBitMode::HARD) {
    // Pass 1: strictly polar bits [0..K-1] U [32-K..31] across marked additions
    for (size_t i = 0; i < ww_marked.size() && !lit; i++) {
      uint64_t m = ww_marked[i];
      while (m && !lit) {
        const uint64_t bit = m & (0 - m);
        m &= ~bit;
        const uint32_t q = (uint32_t) (i * 64 + __builtin_ctzll(bit));
        lit = ww_visit(q, true);
        if (lit && !opt.ww_rearm) ww_marked[i] &= ~bit;
      }
    }
    // Pass 2: middle bits only after no marked addition yields a polar bit
    for (size_t i = 0; i < ww_marked.size() && !lit; i++)
      while (ww_marked[i] && !lit) {
        const uint64_t bit = ww_marked[i] & (0 - ww_marked[i]);
        const uint32_t q = (uint32_t) (i * 64 + __builtin_ctzll(bit));
        ww_marked[i] &= ~bit;
        lit = ww_visit(q, false);
        if (lit && opt.ww_rearm) ww_marked[i] |= bit;
      }
  } else {
    for (size_t i = 0; i < ww_marked.size() && !lit; i++)
      while (ww_marked[i] && !lit) {
        const uint64_t bit = ww_marked[i] & (0 - ww_marked[i]);
        const uint32_t q = (uint32_t) (i * 64 + __builtin_ctzll(bit));
        ww_marked[i] &= ~bit;
        lit = ww_visit(q, false);
        if (lit && opt.ww_rearm) ww_marked[i] |= bit;
      }
  }
  if (lit) stats.ww_decisions++;
  stats.ticks_ww += ticks() - t0;
  return lit;
}

int ShaProp::ww_visit(uint32_t q, bool polar_only_pass) {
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
  int idx[6];
  WwDerived out[6];
  bool dead = false;
  const int nd = opt.ww_v2
                     ? ww_addition_v2(w, wa.nin, wa.plus, idx, out, &dead)
                     : ww_addition(w, wa.nin, wa.plus, opt.ww, idx, out, opt.ww_prune_hyp, &dead);
  if (nd) stats.ww_derived++;
  if (dead) stats.ww_dead++;
  // Modes 1 and 2 decide g, then f, for a refined 'u' or 'n', as this port
  // always has; the original decides d first (1 for 'u' and 'n'), which
  // matters for a '?' that becomes 'u' or 'n' (in mode 1: every '?' whose
  // low variable is 0).  Modes 3, 4 and --ww-v2 do as the original.
  const bool dfirst = opt.ww >= 3 || opt.ww_v2;
  const uint32_t pmask = (opt.pincer_bits > 0) ? make_polar_bitmask(opt.pincer_bits) : 0u;
  for (int i = 0; i < nd; i++) {
    if (!(wa.plus >> idx[i] & 1)) continue; // intermediate words are never decided
    const std::array<int, 32> &pbs = wwpb[(size_t) wa.word[idx[i]]];
    const WwDerived &o = out[i];
    // lowest refined bit first (--ww-msb-first: highest; --pincer-bits: polar low/high first)
    for (uint32_t chg = o.u | o.n | o.dash | o.x; chg;) {
      int j;
      if (opt.pincer_bits > 0) {
        const uint32_t pchg = chg & pmask;
        if (pchg) j = pick_most_polar_bit(pchg);
        else if (polar_only_pass) break;
        else j = pick_most_polar_bit(chg);
      } else {
        j = opt.ww_msb_first ? 31 - __builtin_clz(chg) : __builtin_ctz(chg);
      }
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
        if (lit && !val[std::abs(lit)]) {
          if (opt.pincer_bits > 0) {
            stats.pincer_decisions++;
            if (is_polar_low(j, opt.pincer_bits)) stats.pincer_polar_low_dec++;
            else if (is_polar_high(j, opt.pincer_bits)) stats.pincer_polar_high_dec++;
            else stats.pincer_middle_dec++;
          }
          return lit;
        }
    }
  }
  return 0;
}

int ShaProp::cb_propagate() {
  if (__builtin_expect(fiber_tracker != nullptr, 0))
    fiber_tracker->run_tier0();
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
    if (!M.deltas.empty() && run_deltas()) continue;
    if (!M.ews.empty() && run_ews()) continue;
    if (opt.joint_mc && run_joint_mc()) continue;
    if (opt.joint_delta && run_joint_delta()) continue;
    if (opt.gauss_stride2 && run_stride2()) continue;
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
  if (__builtin_expect(fiber_tracker != nullptr, 0)) {
    if (fiber_tracker->has_external_clause(is_forgettable)) {
      ext_from_fiber = true;
      return true;
    }
  }
  ext_from_fiber = false;
  // Promote bounded short minimized reason clauses (--keep-short-reasons=K) as
  // permanent external clauses at decision level 0 (after restarts).
  if (!short_reason_queue.empty() && lim.empty()) {
    ext_clause = std::move(short_reason_queue.front());
    short_reason_queue.pop_front();
    ext_pos = 0;
    is_forgettable = false;
    stats.short_reasons_kept++;
    return true;
  }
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
  if (__builtin_expect(ext_from_fiber && fiber_tracker != nullptr, 0)) {
    int l = fiber_tracker->next_external_clause_lit();
    if (!l) ext_from_fiber = false;
    return l;
  }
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
      Mask old = m[k], nm = M.base[pbs[k]];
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
  if (__builtin_expect(need_wf, 0)) wf_eng.on_conflict_lits(explain_tl, stats.wf);
  if (__builtin_expect(opt.sw.mode != SW_NONE, 0)) sw_eng.on_conflict_lits(explain_tl);
  if (__builtin_expect(opt.seismic.active(), 0)) seismic_eng.on_conflict_lits(explain_tl, false, stats.seismic);
  finish_conflict(explain_tl);
  stats.ticks_explain += ticks() - t0;
}

void ShaProp::conflict_adder(uint32_t a, int lo, int hi) {
  uint64_t t0 = ticks();
  explain_tl.clear();
  explain_adder(a, lo, hi, 0, -1, explain_tl);
  if (__builtin_expect(need_wf, 0)) wf_eng.on_conflict_lits(explain_tl, stats.wf);
  if (__builtin_expect(need_ck, 0)) ck_on_conflict_adder(a, lo, hi);
  if (__builtin_expect(opt.sw.mode != SW_NONE, 0)) sw_eng.on_conflict_lits(explain_tl);
  if (__builtin_expect(opt.seismic.active(), 0)) seismic_eng.on_conflict_lits(explain_tl, true, stats.seismic);
  finish_conflict(explain_tl);
  stats.ticks_explain += ticks() - t0;
}

void ShaProp::conflict_delta(uint32_t d, int lo, int hi) {
  uint64_t t0 = ticks();
  explain_tl.clear();
  explain_delta(d, lo, hi, 0, -1, explain_tl);
  if (__builtin_expect(need_wf, 0)) wf_eng.on_conflict_lits(explain_tl, stats.wf);
  if (__builtin_expect(need_ck, 0)) ck_on_conflict_delta(d, lo, hi);
  if (__builtin_expect(opt.sw.mode != SW_NONE, 0)) sw_eng.on_conflict_lits(explain_tl);
  if (__builtin_expect(opt.seismic.active(), 0)) seismic_eng.on_conflict_lits(explain_tl, true, stats.seismic);
  finish_conflict(explain_tl);
  stats.ticks_explain += ticks() - t0;
}

void ShaProp::conflict_ew(uint32_t e, int lo, int hi) {
  uint64_t t0 = ticks();
  explain_tl.clear();
  explain_ew(e, lo, hi, 0, -1, explain_tl);
  if (__builtin_expect(need_wf, 0)) wf_eng.on_conflict_lits(explain_tl, stats.wf);
  if (__builtin_expect(opt.sw.mode != SW_NONE, 0)) sw_eng.on_conflict_lits(explain_tl);
  if (__builtin_expect(opt.seismic.active(), 0)) seismic_eng.on_conflict_lits(explain_tl, true, stats.seismic);
  finish_conflict(explain_tl);
  stats.ticks_explain += ticks() - t0;
}

void ShaProp::explain_ew(uint32_t e, int lo, int hi, int target, int hint_col, std::vector<int> &true_lits) {
  const FastEw &fe = fews[e];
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
      for (int k = 0; k < 6; k++)
        if (fe.col[j].op[k] == tpb) return j * 8 + k;
      if (fe.col[j].z == tpb) return j * 8 + 6;
      return -1;
    };
    if ((unsigned) hint_col < 32u) tslot = find_in_col(hint_col);
    for (int j = 0; j < 32 && tslot < 0; j++) tslot = find_in_col(j);
    if (tslot < 0) die("EW reason: target is not part of the EW relation");
  }
  Scratch &X = ex;
  Mask cur_m[32][7];
  uint64_t P_init[32];
  int ld_lo = 32, ld_hi = -1;

  auto cell_mask = [&](int j, int k) -> Mask {
    Mask m = X.base_m[j][k];
    const uint8_t km = X.keep[j][k];
    if (km & 1) m &= X.rmask[j][k][0];
    if (km & 2) m &= X.rmask[j][k][1];
    if (km & 4) m &= X.rmask[j][k][2];
    return m;
  };
  auto colP = [&](int j) -> uint64_t {
    return ew_col_sum(cur_m[j][0], cur_m[j][1], cur_m[j][2],
                      cur_m[j][3], cur_m[j][4], cur_m[j][5]);
  };
  auto load_col = [&](int j) {
    const FastEw::Col &col = fe.col[j];
    for (int k = 0; k < 7; k++) {
      X.cnt[j][k] = 0;
      X.keep[j][k] = 0;
      const int pb = (k < 6) ? (int) col.op[k] : (int) col.z;
      Mask bm = M.base[(size_t) pb];
      if (j * 8 + k == tslot) bm &= forbidden;
      X.base_m[j][k] = bm;
      Mask cur = bm;
      if (pb) {
        const PairBit &p = M.pb[(size_t) pb];
        const int vars[3] = {p.f, p.g, p.d};
        int c = 0;
        for (int r = 0; r < 3; r++) {
          const int v = vars[r];
          if (!v || v == tv || !val[v] || stamp[v] >= bound) continue;
          X.var[j][k][c] = v;
          X.st[j][k][c] = stamp[v];
          const Mask rm = ROLE_MASK[r][val[v] > 0];
          X.rmask[j][k][c] = rm;
          cur &= rm;
          c++;
        }
        X.cnt[j][k] = (uint8_t) c;
        X.keep[j][k] = (uint8_t) ((1u << c) - 1u);
      }
      cur_m[j][k] = cur;
    }
    P_init[j] = colP(j);
  };
  auto ensure = [&](int L, int H) {
    if (ld_hi < ld_lo) {
      for (int j = L; j <= H; j++) load_col(j);
      ld_lo = L; ld_hi = H;
      return;
    }
    while (ld_lo > L) load_col(--ld_lo);
    while (ld_hi < H) load_col(++ld_hi);
  };
  auto holds = [&](int L, int H) {
    ensure(L, H);
    stats.explain_filter_calls++;
    uint64_t F = (L == 0) ? 1ULL : ALL_STATES;
    for (int j = L; j <= H && F; j++) F = ew_step_fwd(F, P_init[j], cur_m[j][6]);
    return F == 0;
  };

  int L = lo, H = hi;
  if (!opt.minimize || hi == lo) {
    if (!holds(L, H)) die("EW reason does not reproduce");
  } else if (target) {
    const int jt = tslot >> 3;
    int l = jt, h = jt, r = 1;
    while (!holds(l, h)) {
      if (l == lo && h == hi) die("EW reason does not reproduce");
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
    if (!holds(lo, hi)) die("EW conflict does not reproduce");
    int x = lo, y = hi;
    while (x < y) {
      int mid = (x + y) / 2;
      if (holds(lo, mid)) y = mid; else x = mid + 1;
    }
    H = x;
    x = lo; y = H;
    while (x < y) {
      int mid = (x + y + 1) / 2;
      if (holds(mid, H)) x = mid; else y = mid - 1;
    }
    L = x;
  }
  stats.reason_window_cols += (uint64_t) (H - L + 1);
  ensure(L, H);

  uint64_t order[3 * 7 * 32];
  int nord = 0;
  for (int j = L; j <= H; j++)
    for (int k = 0; k < 7; k++) {
      const uint8_t c = X.cnt[j][k];
      for (int i = 0; i < c; i++)
        order[nord++] = ((uint64_t) X.st[j][k][i] << 16) | ((uint64_t) j << 8) | ((uint64_t) k << 3) | (uint64_t) i;
    }
  stats.reason_lits_before += (uint64_t) nord;
  if (opt.minimize && nord) {
    std::sort(order, order + nord, std::greater<uint64_t>());
    uint64_t Fb[34], P[32], tmp[34];
    for (int j = L; j <= H; j++) P[j] = P_init[j];
    Fb[L] = (L == 0) ? 1ULL : ALL_STATES;
    int c0 = L;
    while (Fb[c0]) {
      if (c0 > H) die("EW reason: window became feasible");
      Fb[c0 + 1] = ew_step_fwd(Fb[c0], P[c0], cur_m[c0][6]);
      c0++;
    }
    for (int q = 0; q < nord; q++) {
      const uint64_t key = order[q];
      const int j = (int) ((key >> 8) & 0xFFu);
      const int k = (int) ((key >> 3) & 7u);
      const int i = (int) (key & 7u);
      const Mask old = cur_m[j][k];
      const uint8_t bit = (uint8_t) (1u << i);
      X.keep[j][k] &= (uint8_t) ~bit;
      const Mask nm = cell_mask(j, k);
      if (nm == old) continue;
      cur_m[j][k] = nm;
      if (j >= c0) {
        if (k < 6) P[j] = colP(j);
        continue;
      }
      stats.explain_filter_calls++;
      const uint64_t Pn = (k < 6) ? colP(j) : P[j];
      uint64_t F = ew_step_fwd(Fb[j], Pn, cur_m[j][6]);
      tmp[j + 1] = F;
      int nc0 = -1, upto = -1;
      if (!F) nc0 = j + 1;
      else if (j + 1 < c0 && F == Fb[j + 1]) { nc0 = c0; upto = j + 1; }
      else {
        for (int jj = j + 1; jj <= H; jj++) {
          F = ew_step_fwd(F, P[jj], cur_m[jj][6]);
          tmp[jj + 1] = F;
          if (!F) { nc0 = jj + 1; break; }
          if (jj + 1 < c0 && F == Fb[jj + 1]) { nc0 = c0; upto = jj + 1; break; }
        }
      }
      if (nc0 < 0) {
        X.keep[j][k] |= bit;
        cur_m[j][k] = old;
        continue;
      }
      const int last = upto >= 0 ? upto : nc0;
      for (int kk = j + 1; kk <= last; kk++) Fb[kk] = tmp[kk];
      P[j] = Pn;
      c0 = nc0;
    }
  }
  for (int j = L; j <= H; j++)
    for (int k = 0; k < 7; k++) {
      uint8_t km = X.keep[j][k];
      while (km) {
        const int i = __builtin_ctz((unsigned) km);
        km &= (uint8_t) (km - 1);
        const int v = X.var[j][k][i];
        true_lits.push_back(val[v] > 0 ? v : -v);
      }
    }
}

void ShaProp::explain_delta(uint32_t d, int lo, int hi, int target, int hint_col, std::vector<int> &true_lits) {
  const FastDelta &fd = fdeltas[d];
  const int n = fd.n;
  const uint16_t neg = fd.neg;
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
      for (int k = 0; k < n; k++)
        if (fd.col[j].op[k] == tpb) return j * 16 + k;
      return -1;
    };
    if ((unsigned) hint_col < 32u) tslot = find_in_col(hint_col);
    for (int j = 0; j < 32 && tslot < 0; j++) tslot = find_in_col(j);
    if (tslot < 0) die("delta reason: target is not part of the delta relation");
  }
  Scratch &X = ex;
  Mask cur_m[32][10];
  uint64_t S_init[32];
  int ld_lo = 32, ld_hi = -1;

  auto cell_mask = [&](int j, int k) -> Mask {
    Mask m = X.base_m[j][k];
    const uint8_t km = X.keep[j][k];
    if (km & 1) m &= X.rmask[j][k][0];
    if (km & 2) m &= X.rmask[j][k][1];
    if (km & 4) m &= X.rmask[j][k][2];
    return m;
  };
  auto colS = [&](int j) -> uint64_t {
    uint64_t S = 1ULL << 10;
    for (int k = 0; k < n; k++) {
      const Mask m = cur_m[j][k];
      S = dm_add(S, ((neg >> k) & 1u) ? DMASK_NEG[m] : DMASK_POS[m]);
    }
    return S;
  };
  auto load_col = [&](int j) {
    const FastDelta::Col &col = fd.col[j];
    for (int k = 0; k < 10; k++) {
      X.cnt[j][k] = 0;
      X.keep[j][k] = 0;
      if (k >= n) { cur_m[j][k] = M_ZERO; continue; }
      const int pb = (int) col.op[k];
      Mask bm = M.base[(size_t) pb];
      if (j * 16 + k == tslot) bm &= forbidden;
      X.base_m[j][k] = bm;
      Mask cur = bm;
      if (pb) {
        const PairBit &p = M.pb[(size_t) pb];
        const int vars[3] = {p.f, p.g, p.d};
        int c = 0;
        for (int r = 0; r < 3; r++) {
          const int v = vars[r];
          if (!v || v == tv || !val[v] || stamp[v] >= bound) continue;
          X.var[j][k][c] = v;
          X.st[j][k][c] = stamp[v];
          const Mask rm = ROLE_MASK[r][val[v] > 0];
          X.rmask[j][k][c] = rm;
          cur &= rm;
          c++;
        }
        X.cnt[j][k] = (uint8_t) c;
        X.keep[j][k] = (uint8_t) ((1u << c) - 1u);
      }
      cur_m[j][k] = cur;
    }
    S_init[j] = colS(j);
  };
  auto ensure = [&](int L, int H) {
    if (ld_hi < ld_lo) {
      for (int j = L; j <= H; j++) load_col(j);
      ld_lo = L; ld_hi = H;
      return;
    }
    while (ld_lo > L) load_col(--ld_lo);
    while (ld_hi < H) load_col(++ld_hi);
  };
  auto holds = [&](int L, int H) {
    ensure(L, H);
    stats.explain_filter_calls++;
    uint64_t F = (L == 0) ? (1ULL << 9) : 0x7FFFFULL;
    for (int j = L; j <= H && F; j++) F = delta_step_fwd(F, S_init[j]);
    return F == 0;
  };

  int L = lo, H = hi;
  if (!opt.minimize || hi == lo) {
    if (!holds(L, H)) die("delta reason does not reproduce");
  } else if (target) {
    const int jt = tslot >> 4;
    int l = jt, h = jt, r = 1;
    while (!holds(l, h)) {
      if (l == lo && h == hi) die("delta reason does not reproduce");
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
    if (!holds(lo, hi)) die("delta conflict does not reproduce");
    int x = lo, y = hi;
    while (x < y) {
      int mid = (x + y) / 2;
      if (holds(lo, mid)) y = mid; else x = mid + 1;
    }
    H = x;
    x = lo; y = H;
    while (x < y) {
      int mid = (x + y + 1) / 2;
      if (holds(mid, H)) x = mid; else y = mid - 1;
    }
    L = x;
  }
  stats.reason_window_cols += (uint64_t) (H - L + 1);
  ensure(L, H);

  uint64_t order[3 * 10 * 32];
  int nord = 0;
  for (int j = L; j <= H; j++)
    for (int k = 0; k < n; k++) {
      const uint8_t c = X.cnt[j][k];
      for (int i = 0; i < c; i++)
        order[nord++] = ((uint64_t) X.st[j][k][i] << 16) | ((uint64_t) j << 8) | ((uint64_t) k << 2) | (uint64_t) i;
    }
  stats.reason_lits_before += (uint64_t) nord;
  if (opt.minimize && nord) {
    std::sort(order, order + nord, std::greater<uint64_t>());
    uint64_t Fb[34], S[32], tmp[34];
    for (int j = L; j <= H; j++) S[j] = S_init[j];
    Fb[L] = (L == 0) ? (1ULL << 9) : 0x7FFFFULL;
    int c0 = L;
    while (Fb[c0]) {
      if (c0 > H) die("delta reason: window became feasible");
      Fb[c0 + 1] = delta_step_fwd(Fb[c0], S[c0]);
      c0++;
    }
    for (int q = 0; q < nord; q++) {
      const uint64_t key = order[q];
      const int j = (int) ((key >> 8) & 0xFFu);
      const int k = (int) ((key >> 2) & 15u);
      const int i = (int) (key & 3u);
      const Mask old = cur_m[j][k];
      const uint8_t bit = (uint8_t) (1u << i);
      X.keep[j][k] &= (uint8_t) ~bit;
      const Mask nm = cell_mask(j, k);
      if (nm == old) continue;
      cur_m[j][k] = nm;
      if (j >= c0) {
        S[j] = colS(j);
        continue;
      }
      stats.explain_filter_calls++;
      const uint64_t Sn = colS(j);
      uint64_t F = delta_step_fwd(Fb[j], Sn);
      tmp[j + 1] = F;
      int nc0 = -1, upto = -1;
      if (!F) nc0 = j + 1;
      else if (j + 1 < c0 && F == Fb[j + 1]) { nc0 = c0; upto = j + 1; }
      else {
        for (int jj = j + 1; jj <= H; jj++) {
          F = delta_step_fwd(F, S[jj]);
          tmp[jj + 1] = F;
          if (!F) { nc0 = jj + 1; break; }
          if (jj + 1 < c0 && F == Fb[jj + 1]) { nc0 = c0; upto = jj + 1; break; }
        }
      }
      if (nc0 < 0) {
        X.keep[j][k] |= bit;
        cur_m[j][k] = old;
        continue;
      }
      const int last = upto >= 0 ? upto : nc0;
      for (int kk = j + 1; kk <= last; kk++) Fb[kk] = tmp[kk];
      S[j] = Sn;
      c0 = nc0;
    }
  }
  for (int j = L; j <= H; j++)
    for (int k = 0; k < n; k++) {
      uint8_t km = X.keep[j][k];
      while (km) {
        const int i = __builtin_ctz((unsigned) km);
        km &= (uint8_t) (km - 1);
        const int v = X.var[j][k][i];
        true_lits.push_back(val[v] > 0 ? v : -v);
      }
    }
}

void ShaProp::conflict_joint(uint32_t gid, int j) {
  uint64_t t0 = ticks();
  explain_tl.clear();
  explain_joint(gid, j, 0, explain_tl);
  finish_conflict(explain_tl);
  stats.ticks_explain += ticks() - t0;
}

void ShaProp::explain_joint(uint32_t gid, int j, int target, std::vector<int> &true_lits) {
  const JointGroup &jg = jgroups[gid];
  const uint32_t aid = jg.adder_id;
  const FastAdder &fa = fadders[aid];
  const int n = fa.n;
  const uint32_t hasT = fa.hasT;
  const uint8_t neg = fa.neg;
  const uint32_t tpb = jg.pb[j];
  const int tv = target < 0 ? -target : target;
  uint32_t bound = UINT32_MAX;
  Mask forbidden = M_ALL;
  if (target) {
    bound = reason_bound(val[tv], target > 0 ? 1 : -1, stamp[tv]);
    const int code = M.var_pb[tv];
    if ((uint32_t) (code >> 2) != tpb) die("joint reason: target mismatch");
    forbidden = ROLE_MASK[code & 3][target > 0 ? 0 : 1];
  }

  // Gather all unique pair bits read by {tpb, 4 Fn3Cols, adder aid cols 0..31}
  struct JCell { int pb; int var[3]; uint32_t st[3]; Mask rmask[3]; uint8_t cnt; uint8_t keep; };
  std::vector<JCell> cells;
  cells.reserve(280);
  auto add_pb = [&](uint32_t pb) {
    if (!pb || jpb_idx[pb] >= 0) return;
    jpb_idx[pb] = (int) cells.size();
    JCell c{};
    c.pb = (int) pb;
    const PairBit &p = M.pb[pb];
    const int vars[3] = {p.f, p.g, p.d};
    Mask cur = M.base[pb];
    for (int r = 0; r < 3; r++) {
      const int v = vars[r];
      if (!v || v == tv || !val[v] || stamp[v] >= bound) continue;
      c.var[c.cnt] = v;
      c.st[c.cnt] = stamp[v];
      c.rmask[c.cnt] = ROLE_MASK[r][val[v] > 0];
      cur &= c.rmask[c.cnt];
      c.cnt++;
    }
    c.keep = (uint8_t) ((1u << c.cnt) - 1u);
    jmask[pb] = cur;
    cells.push_back(c);
  };

  jmask[0] = M_ZERO;
  add_pb(tpb);
  const uint32_t col_ids[4] = {jg.col_nl[j], jg.col_sg[j][0], jg.col_sg[j][1], jg.col_sg[j][2]};
  for (uint32_t ci : col_ids) {
    const FastFn3Col &fc = fcols[ci];
    for (int s = 0; s < 4; s++) add_pb(fc.p[s]);
  }
  for (int col = 0; col < 32; col++) {
    const FastAdder::Col &ac = fa.col[col];
    for (int k = 0; k < n; k++) add_pb(ac.op[k]);
    add_pb(ac.z);
    add_pb(ac.t);
    if ((hasT >> col) & 1u) add_pb(ac.T);
  }

  const int fn_nl = jg.is_ch ? FN_CH : FN_MAJ;
  const uint8_t cols4[4] = {jg.adder_col[j][0], jg.adder_col[j][1], jg.adder_col[j][2], jg.adder_col[j][3]};
  const uint8_t slots4[4] = {jg.op_nl, jg.op_sg, jg.op_sg, jg.op_sg};

  auto holds = [&](int L, int H) -> bool {
    stats.explain_filter_calls++;
    const Mask tmask = jmask[tpb] & forbidden;
    const FastFn3Col &cnl = fcols[col_ids[0]];
    const Mask nl_b = jmask[cnl.p[1]], nl_c = jmask[cnl.p[2]], nl_o = jmask[cnl.p[3]];
    Mask sg_bc[3], sg_o[3];
    for (int s = 0; s < 3; s++) {
      const FastFn3Col &csg = fcols[col_ids[s + 1]];
      sg_bc[s] = TAB.xor2[((unsigned) jmask[csg.p[(s + 1) % 3]] << 4) | jmask[csg.p[(s + 2) % 3]]];
      sg_o[s] = jmask[csg.p[3]];
    }
    uint64_t F0 = 1ULL;
    if (L > 0) {
      const Mask bT2 = (L >= 2 && ((hasT >> (L - 2)) & 1u)) ? jmask[fa.col[L - 2].T] : M_ZERO;
      const Mask bp = ((hasT >> (L - 1)) & 1u) ? jmask[fa.col[L - 1].T] : M_ZERO;
      F0 = boundary_states(jmask[fa.col[L - 1].t], bT2, bp);
    }
    for (int v = 0; v < 4; v++) {
      if (!((tmask >> v) & 1u)) continue;
      const Mask sv = (Mask) (1u << v);
      const unsigned rnl = fn3_eval_fast(fn_nl, sv, nl_b, nl_c, nl_o);
      if (!(rnl & 0xFu)) continue; // v dead at Maj/Ch
      Mask mo[4];
      mo[0] = (Mask) (rnl >> 12);
      bool dead_v = false;
      for (int s = 0; s < 3; s++) {
        mo[s + 1] = (Mask) (sg_o[s] & TAB.xor2[((unsigned) sv << 4) | sg_bc[s]]);
        if (!mo[s + 1]) { dead_v = true; break; }
      }
      if (dead_v) continue; // v dead at Sigma
      uint64_t F = F0;
      for (int col = L; col <= H && F; col++) {
        const FastAdder::Col &ac = fa.col[col];
        int rep_m = -1;
        for (int m = 0; m < 4; m++) if (cols4[m] == col) { rep_m = m; break; }
        uint64_t P = 1ULL;
        for (int k = 0; k < n; k++) {
          Mask mm = (rep_m >= 0 && k == slots4[rep_m]) ? mo[rep_m] : jmask[ac.op[k]];
          if ((neg >> k) & 1u) mm = REV4[mm];
          P = sum_add(P, mm);
        }
        const Mask mT = ((hasT >> col) & 1u) ? jmask[ac.T] : M_ZERO;
        F = step_fwd(F, P, ok_totals(jmask[ac.z], jmask[ac.t], mT));
      }
      if (F) return false; // v survived!
    }
    return true;
  };

  if (!holds(0, 31)) {
    for (const JCell &c : cells) jpb_idx[(size_t) c.pb] = -1;
    die("joint reason does not reproduce");
  }
  int L = 0, H = 31;
  if (opt.minimize) {
    int x = 0, y = 31;
    while (x < y) {
      int mid = (x + y) / 2;
      if (holds(0, mid)) y = mid; else x = mid + 1;
    }
    H = x;
    x = 0; y = H;
    while (x < y) {
      int mid = (x + y + 1) / 2;
      if (holds(mid, H)) x = mid; else y = mid - 1;
    }
    L = x;
  }
  stats.reason_window_cols += (uint64_t) (H - L + 1);

  // Mark cells actually readable by {tpb, 4 Fn3Cols, adder[L..H] + boundary carries of L}
  std::vector<uint8_t> readable(cells.size(), 0);
  auto mark_r = [&](uint32_t pb) {
    if (pb && jpb_idx[pb] >= 0) readable[(size_t) jpb_idx[pb]] = 1;
  };
  mark_r(tpb);
  for (uint32_t ci : col_ids) {
    const FastFn3Col &fc = fcols[ci];
    for (int s = 0; s < 4; s++) mark_r(fc.p[s]);
  }
  for (int col = L; col <= H; col++) {
    const FastAdder::Col &ac = fa.col[col];
    for (int k = 0; k < n; k++) mark_r(ac.op[k]);
    mark_r(ac.z); mark_r(ac.t);
    if ((hasT >> col) & 1u) mark_r(ac.T);
  }
  if (L > 0) {
    mark_r(fa.col[L - 1].t);
    if ((hasT >> (L - 1)) & 1u) mark_r(fa.col[L - 1].T);
    if (L >= 2 && ((hasT >> (L - 2)) & 1u)) mark_r(fa.col[L - 2].T);
  }

  std::vector<uint64_t> order;
  for (size_t u = 0; u < cells.size(); u++) {
    if (!readable[u]) { cells[u].keep = 0; jmask[(size_t) cells[u].pb] = M.base[(size_t) cells[u].pb]; continue; }
    for (int i = 0; i < cells[u].cnt; i++)
      order.push_back(((uint64_t) cells[u].st[i] << 16) | ((uint64_t) u << 2) | (uint64_t) i);
  }
  stats.reason_lits_before += order.size();
  if (opt.minimize && !order.empty()) {
    std::sort(order.begin(), order.end(), std::greater<uint64_t>());
    for (uint64_t key : order) {
      const size_t u = (size_t) ((key >> 2) & 0x3FFFu);
      const int i = (int) (key & 3u);
      JCell &c = cells[u];
      const uint8_t bit = (uint8_t) (1u << i);
      const Mask old = jmask[(size_t) c.pb];
      c.keep &= (uint8_t) ~bit;
      Mask nm = M.base[(size_t) c.pb];
      if (c.keep & 1) nm &= c.rmask[0];
      if (c.keep & 2) nm &= c.rmask[1];
      if (c.keep & 4) nm &= c.rmask[2];
      if (nm == old) continue;
      jmask[(size_t) c.pb] = nm;
      if (!holds(L, H)) {
        c.keep |= bit;
        jmask[(size_t) c.pb] = old;
      }
    }
  }
  for (const JCell &c : cells) {
    uint8_t km = c.keep;
    while (km) {
      const int i = __builtin_ctz((unsigned) km);
      km &= (uint8_t) (km - 1);
      const int v = c.var[i];
      true_lits.push_back(val[v] > 0 ? v : -v);
    }
    jpb_idx[(size_t) c.pb] = -1;
  }
  if (!target && true_lits.empty() && trail_sz > 0) {
    const int v0 = trail_buf[0];
    true_lits.push_back(val[v0] > 0 ? v0 : -v0);
  }
}

void ShaProp::conflict_joint_delta(uint32_t gid, int j) {
  uint64_t t0 = ticks();
  explain_tl.clear();
  explain_joint_delta(gid, j, 0, explain_tl);
  if (__builtin_expect(need_wf, 0)) wf_eng.on_conflict_lits(explain_tl, stats.wf);
  if (__builtin_expect(opt.sw.mode != SW_NONE, 0)) sw_eng.on_conflict_lits(explain_tl);
  if (__builtin_expect(opt.seismic.active(), 0)) seismic_eng.on_conflict_lits(explain_tl, true, stats.seismic);
  finish_conflict(explain_tl);
  stats.ticks_explain += ticks() - t0;
}

void ShaProp::explain_joint_delta(uint32_t gid, int j, int target, std::vector<int> &true_lits) {
  const JointDeltaGroup &jg = jdgroups[gid];
  const uint32_t did = jg.delta_id;
  const FastDelta &fd = fdeltas[did];
  const int n = fd.n;
  const uint16_t neg = fd.neg;
  const uint32_t tpb = jg.pb[j];
  const int tv = target < 0 ? -target : target;
  uint32_t bound = UINT32_MAX;
  Mask forbidden = M_ALL;
  if (target) {
    bound = reason_bound(val[tv], target > 0 ? 1 : -1, stamp[tv]);
    const int code = M.var_pb[tv];
    if ((uint32_t) (code >> 2) != tpb) die("joint-delta reason: target mismatch");
    forbidden = ROLE_MASK[code & 3][target > 0 ? 0 : 1];
  }

  struct JCell { int pb; int var[3]; uint32_t st[3]; Mask rmask[3]; uint8_t cnt; uint8_t keep; };
  std::vector<JCell> cells;
  cells.reserve(340);
  auto add_pb = [&](uint32_t pb) {
    if (!pb || jpb_idx[pb] >= 0) return;
    jpb_idx[pb] = (int) cells.size();
    JCell c{};
    c.pb = (int) pb;
    const PairBit &p = M.pb[pb];
    const int vars[3] = {p.f, p.g, p.d};
    Mask cur = M.base[pb];
    for (int r = 0; r < 3; r++) {
      const int v = vars[r];
      if (!v || v == tv || !val[v] || stamp[v] >= bound) continue;
      c.var[c.cnt] = v;
      c.st[c.cnt] = stamp[v];
      c.rmask[c.cnt] = ROLE_MASK[r][val[v] > 0];
      cur &= c.rmask[c.cnt];
      c.cnt++;
    }
    c.keep = (uint8_t) ((1u << c.cnt) - 1u);
    jmask[pb] = cur;
    cells.push_back(c);
  };

  jmask[0] = M_ZERO;
  add_pb(tpb);
  const uint32_t col_ids[4] = {jg.col_nl[j], jg.col_sg[j][0], jg.col_sg[j][1], jg.col_sg[j][2]};
  for (uint32_t ci : col_ids) {
    const FastFn3Col &fc = fcols[ci];
    for (int s = 0; s < 4; s++) add_pb(fc.p[s]);
  }
  for (int col = 0; col < 32; col++) {
    const FastDelta::Col &dc = fd.col[col];
    for (int k = 0; k < n; k++) add_pb(dc.op[k]);
  }

  const int fn_nl = jg.is_ch ? FN_CH : FN_MAJ;
  const uint8_t cols4[4] = {jg.delta_col[j][0], jg.delta_col[j][1], jg.delta_col[j][2], jg.delta_col[j][3]};
  const uint8_t slots4[4] = {jg.op_nl, jg.op_sg, jg.op_sg, jg.op_sg};

  auto holds = [&](int L, int H) -> bool {
    stats.explain_filter_calls++;
    const Mask tmask = jmask[tpb] & forbidden;
    if (!tmask) return true;
    const FastFn3Col &cnl = fcols[col_ids[0]];
    const Mask nl_b = jmask[cnl.p[1]], nl_c = jmask[cnl.p[2]], nl_o = jmask[cnl.p[3]];
    Mask sg_bc[3], sg_o[3];
    for (int s = 0; s < 3; s++) {
      const FastFn3Col &csg = fcols[col_ids[s + 1]];
      const int sl = jg.sg_slot[j][s];
      sg_bc[s] = TAB.xor2[((unsigned) jmask[csg.p[(sl + 1) % 3]] << 4) | jmask[csg.p[(sl + 2) % 3]]];
      sg_o[s] = jmask[csg.p[3]];
    }
    const uint64_t F0 = (L == 0) ? (1ULL << 9) : 0x7FFFFULL;
    for (int v = 0; v < 4; v++) {
      if (!((tmask >> v) & 1u)) continue;
      const Mask sv = (Mask) (1u << v);
      const unsigned rnl = fn3_eval_fast(fn_nl, sv, nl_b, nl_c, nl_o);
      if (!(rnl & 0xFu)) continue;
      Mask mo[4];
      mo[0] = (Mask) (rnl >> 12);
      bool dead_v = false;
      for (int s = 0; s < 3; s++) {
        mo[s + 1] = (Mask) (sg_o[s] & TAB.xor2[((unsigned) sv << 4) | sg_bc[s]]);
        if (!mo[s + 1]) { dead_v = true; break; }
      }
      if (dead_v) continue;
      uint64_t F = F0;
      for (int col = L; col <= H && F; col++) {
        const FastDelta::Col &dc = fd.col[col];
        int rep_m = -1;
        for (int m = 0; m < 4; m++) if (cols4[m] == col) { rep_m = m; break; }
        uint64_t S = 1ULL << 10;
        for (int k = 0; k < n; k++) {
          const Mask mm = (rep_m >= 0 && k == slots4[rep_m]) ? mo[rep_m] : jmask[dc.op[k]];
          S = dm_add(S, ((neg >> k) & 1u) ? DMASK_NEG[mm] : DMASK_POS[mm]);
        }
        F = delta_step_fwd(F, S);
      }
      if (F) return false;
    }
    return true;
  };

  if (!holds(0, 31)) {
    for (const JCell &c : cells) jpb_idx[(size_t) c.pb] = -1;
    die("joint-delta reason does not reproduce");
  }
  int L = 0, H = 31;
  if (opt.minimize) {
    int x = 0, y = 31;
    while (x < y) {
      int mid = (x + y) / 2;
      if (holds(0, mid)) y = mid; else x = mid + 1;
    }
    H = x;
    x = 0; y = H;
    while (x < y) {
      int mid = (x + y + 1) / 2;
      if (holds(mid, H)) x = mid; else y = mid - 1;
    }
    L = x;
  }
  stats.reason_window_cols += (uint64_t) (H - L + 1);

  std::vector<uint8_t> readable(cells.size(), 0);
  auto mark_r = [&](uint32_t pb) {
    if (pb && jpb_idx[pb] >= 0) readable[(size_t) jpb_idx[pb]] = 1;
  };
  mark_r(tpb);
  for (uint32_t ci : col_ids) {
    const FastFn3Col &fc = fcols[ci];
    for (int s = 0; s < 4; s++) mark_r(fc.p[s]);
  }
  for (int col = L; col <= H; col++) {
    const FastDelta::Col &dc = fd.col[col];
    for (int k = 0; k < n; k++) mark_r(dc.op[k]);
  }

  std::vector<uint64_t> order;
  int kept_total = 0;
  for (size_t u = 0; u < cells.size(); u++) {
    if (!readable[u]) { cells[u].keep = 0; jmask[(size_t) cells[u].pb] = M.base[(size_t) cells[u].pb]; continue; }
    kept_total += cells[u].cnt;
    for (int i = 0; i < cells[u].cnt; i++)
      order.push_back(((uint64_t) cells[u].st[i] << 16) | ((uint64_t) u << 2) | (uint64_t) i);
  }
  stats.reason_lits_before += order.size();
  if (opt.minimize && !order.empty()) {
    std::sort(order.begin(), order.end(), std::greater<uint64_t>());
    for (uint64_t key : order) {
      if (!target && kept_total <= 1) break;
      const size_t u = (size_t) ((key >> 2) & 0x3FFFu);
      const int i = (int) (key & 3u);
      JCell &c = cells[u];
      const uint8_t bit = (uint8_t) (1u << i);
      const Mask old = jmask[(size_t) c.pb];
      c.keep &= (uint8_t) ~bit;
      Mask nm = M.base[(size_t) c.pb];
      if (c.keep & 1) nm &= c.rmask[0];
      if (c.keep & 2) nm &= c.rmask[1];
      if (c.keep & 4) nm &= c.rmask[2];
      if (nm == old) { kept_total--; continue; }
      jmask[(size_t) c.pb] = nm;
      if (!holds(L, H)) {
        c.keep |= bit;
        jmask[(size_t) c.pb] = old;
      } else {
        kept_total--;
      }
    }
  }
  for (const JCell &c : cells) {
    uint8_t km = c.keep;
    while (km) {
      const int i = __builtin_ctz((unsigned) km);
      km &= (uint8_t) (km - 1);
      const int v = c.var[i];
      true_lits.push_back(val[v] > 0 ? v : -v);
    }
    jpb_idx[(size_t) c.pb] = -1;
  }
  if (!target && true_lits.empty() && trail_sz > 0) {
    const int v0 = trail_buf[0];
    true_lits.push_back(val[v0] > 0 ? v0 : -v0);
  }
}

void ShaProp::conflict_stride2(uint32_t eid) {
  const uint64_t t0 = ticks();
  explain_tl.clear();
  explain_stride2(eid, 0, explain_tl);
  finish_conflict(explain_tl);
  stats.ticks_explain += ticks() - t0;
}

void ShaProp::explain_stride2(uint32_t eid, int target, std::vector<int> &true_lits) {
  const Stride2Eq &eq = s2eqs[eid];
  const int n = eq.n;
  const int tv = target < 0 ? -target : target;
  uint32_t bound = UINT32_MAX;
  int tslot = -1;
  Mask forbidden = 0;
  if (target) {
    bound = reason_bound(val[tv], target > 0 ? 1 : -1, stamp[tv]);
    const int code = M.var_pb[tv];
    for (int k = 0; k < n; k++)
      if (eq.pb[k] == (code >> 2)) tslot = k;
    if (tslot < 0) die("stride2 reason: target not in equation");
    forbidden = ROLE_MASK[code & 3][target > 0 ? 0 : 1];
  }
  std::vector<Cand> cands;
  Mask m[8];
  for (int k = 0; k < n; k++) m[k] = mask_at(eq.pb[k], tv, bound, &cands, k);
  auto holds = [&]() {
    Mask out[8];
    if (!eval_xoreq_masks(n, m, out)) return true;
    if (!target) return false;
    return (out[tslot] & forbidden) == 0;
  };
  if (!holds()) die("stride2 reason does not reproduce");
  stats.reason_lits_before += cands.size();
  if (opt.minimize) {
    std::sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b) { return a.stamp > b.stamp; });
    for (size_t i = 0; i < cands.size(); i++) {
      cands[i].keep = false;
      const int k = cands[i].slot;
      const Mask old = m[k];
      Mask nm = M.base[(size_t) eq.pb[k]];
      for (const Cand &o : cands)
        if (o.keep && o.slot == k) nm &= ROLE_MASK[o.role][val[o.var] > 0];
      m[k] = nm;
      if (!holds()) { cands[i].keep = true; m[k] = old; }
    }
  }
  for (const Cand &o : cands)
    if (o.keep) true_lits.push_back(val[o.var] > 0 ? o.var : -o.var);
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
    } else if (d.type == RD_DELTA) {
      explain_delta(d.id, d.lo, d.hi, lit, (int) d.col, explain_tl);
      if (d.hi > d.lo) stats.reason_chain++;
    } else if (d.type == RD_EW) {
      explain_ew(d.id, d.lo, d.hi, lit, (int) d.col, explain_tl);
      if (d.hi > d.lo) stats.reason_chain++;
    } else if (d.type == RD_JOINT) {
      explain_joint(d.id, (int) d.col, lit, explain_tl);
    } else if (d.type == RD_JOINT_DELTA) {
      explain_joint_delta(d.id, (int) d.col, lit, explain_tl);
    } else if (d.type == RD_STRIDE2) {
      explain_stride2(d.id, lit, explain_tl);
    } else if (d.type == RD_GAUSS) {
      int code = M.var_pb[v];
      uint32_t bound = reason_bound(val[v], lit > 0 ? 1 : -1, stamp[v]);
      gauss_lits(d.id, d.col, d.aux, code >> 2, bound, explain_tl);
    } else die("asked for the reason of a literal this propagator did not set");
    if (__builtin_expect(need_wf, 0)) {
      if (opt.wf.mode > 0 || sw_eng.allow_wf_reason()) wf_eng.on_conflict_lits(explain_tl, stats.wf);
    }
    if (__builtin_expect(opt.sw.mode != SW_NONE, 0)) sw_eng.on_conflict_lits(explain_tl);
    if (__builtin_expect(opt.seismic.active(), 0)) {
      const bool sw = (d.type == RD_ADD || d.type == RD_DELTA || d.type == RD_EW || d.type == RD_JOINT_DELTA);
      if (clash || !opt.seismic.uses_cdack_dag()) {
        seismic_eng.on_conflict_lits(explain_tl, sw, stats.seismic);
      }
      if (opt.seismic.uses_cdack_dag()) {
        seismic_eng.on_reason_lits(
            explain_tl,
            (d.type == RD_ADD) ? (int) d.id : -1,
            (d.type == RD_DELTA) ? (int) d.id : -1,
            (d.type == RD_EW) ? (int) d.id : -1,
            (d.type == RD_FN3) ? (int) d.id : -1,
            (int) d.col, mask, stats.seismic);
      }
    }
    for (int a : explain_tl) rbuf.push_back(-a);
    rbuf.push_back(lit);
  }
  if (__builtin_expect(need_ck, 0)) ck_on_reason(d, rbuf);
  stats.reasons++;
  stats.reason_lits += rbuf.size();
  if (__builtin_expect(opt.forgettable && opt.keep_short_reasons > 0 &&
                       rbuf.size() >= 2 && (int) rbuf.size() <= opt.keep_short_reasons &&
                       short_reason_seen.size() < MAX_SHORT_REASONS, 0)) {
    bool all_obs = true;
    for (int rl : rbuf) {
      const size_t v = (size_t) (rl < 0 ? -(long) rl : (long) rl);
      if (!v || v >= M.var_pb.size() || M.var_pb[v] < 0) { all_obs = false; break; }
    }
    if (all_obs) {
      std::vector<int> key = rbuf;
      std::sort(key.begin(), key.end());
      uint64_t h = 14695981039346656037ULL;
      for (int rl : key) {
        h ^= (uint64_t) (uint32_t) rl;
        h *= 1099511628211ULL;
      }
      if (short_reason_seen.insert(h).second)
        short_reason_queue.push_back(rbuf);
    }
  }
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

std::vector<CaDiCaL::ShaVarMeta> build_sha_var_meta(const Model &M, int nvars) {
  std::vector<CaDiCaL::ShaVarMeta> meta((size_t) std::max(0, nvars) + 1u);
  auto tag_pb = [&](int pbi, int8_t step, uint8_t diff_role, uint8_t val_role,
                    uint8_t bit, uint8_t base_flags, bool overwrite) {
    if (pbi <= 0 || (size_t) pbi >= M.pb.size()) return;
    const PairBit &p = M.pb[(size_t) pbi];
    const uint8_t msb_flag = (bit >= 24) ? 8u : 0u;
    auto put = [&](int v, uint8_t role, uint8_t f) {
      if (v <= 0 || v > nvars) return;
      auto &e = meta[(size_t) v];
      if (!overwrite && e.valid()) return;
      e.step = step;
      e.role = role;
      e.bit = bit;
      e.flags = f | msb_flag;
    };
    if (p.d > 0) put(p.d, diff_role, base_flags | 1u);
    if (p.f > 0) put(p.f, val_role, base_flags);
    if (p.g > 0 && p.g != p.f) put(p.g, val_role, base_flags);
  };

  for (const Adder &ad : M.adders) {
    if (ad.virt) continue;
    int8_t st = (int8_t) std::max(-4, std::min(63, ad.step));
    for (int j = 0; j < 32; ++j) {
      if (ad.t[j] > 0) tag_pb(ad.t[j], st, 7, 8, (uint8_t) j, 2u, false);
      if (ad.T[j] > 0) tag_pb(ad.T[j], st, 7, 8, (uint8_t) j, 2u, false);
      if (ad.z[j] > 0) tag_pb(ad.z[j], st, 9, 10, (uint8_t) j, 0u, false);
    }
  }
  for (size_t s = 0; s < M.step_meta.size(); ++s) {
    int8_t st = (int8_t) std::min<size_t>(63u, s);
    const StepMeta &sm = M.step_meta[s];
    for (int j = 0; j < 32; ++j) {
      const int cids[6] = {sm.sg0_col[j], sm.sg1_col[j], sm.ch_col[j],
                           sm.maj_col[j], sm.s0_col[j], sm.s1_col[j]};
      for (int cid : cids) {
        if (cid >= 0 && (size_t) cid < M.cols.size())
          tag_pb(M.cols[(size_t) cid].out, st, 9, 10, (uint8_t) j, 0u, false);
      }
    }
  }
  for (int s = 0; s < (int) M.W.size(); ++s) {
    for (int j = 0; j < 32; ++j)
      tag_pb(M.W[(size_t) s][j], (int8_t) s, 3, 6, (uint8_t) j, 0u, true);
  }
  for (int k = 0; k < (int) M.E.size(); ++k) {
    int8_t st = (int8_t) (k - 4);
    for (int j = 0; j < 32; ++j)
      tag_pb(M.E[(size_t) k][j], st, 2, 5, (uint8_t) j, 4u, true);
  }
  for (int k = 0; k < (int) M.A.size(); ++k) {
    int8_t st = (int8_t) (k - 4);
    for (int j = 0; j < 32; ++j)
      tag_pb(M.A[(size_t) k][j], st, 1, 4, (uint8_t) j, 4u, true);
  }
  return meta;
}

} // namespace shaman
