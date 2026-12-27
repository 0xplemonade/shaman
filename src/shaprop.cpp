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
        if (opt.chain) {
          const uint32_t a = (u & ~USE_ADDER) >> 6;
          const uint32_t j = u & 63;
          pb_add.push_back((uint16_t) ((a << 5) | j));
        }
      } else if (opt.bitslice) {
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
    if (opt.bitslice)
      for (size_t c = 0; c < M.cols.size(); c++) { col_inq[c] = 1; colq_buf[colq_sz++] = (uint32_t) c; }
    if (opt.chain)
      for (size_t a = 0; a < M.adders.size(); a++) { add_inq[a] = 1; addq_buf[addq_sz++] = (uint32_t) a; }
  } else if (M.q_pb_start > 0) {
    if (opt.bitslice)
      for (size_t c = M.q_col_start; c < M.cols.size(); c++) { col_inq[c] = 1; colq_buf[colq_sz++] = (uint32_t) c; }
    if (opt.chain)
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

  // Exact O(1) 6-operand derived virtual EW adders (--ew-adder / --ew / --no-ew)
  if (opt.use_ew && !M.ews.empty()) {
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
  if (opt.m9_r10_prop) m9_r10_init();
  if (opt.m9_cb_decide) m9_decide_init();
  if (opt.f1_r12_dfa) f1_r12_init();
  if (opt.dw27_prop) dw27_init();
  if (opt.r18_dfa) r18_init();
  if (opt.m9_exact_2048) m9ex_init();

  fast_notify_ok = opt.propagate && !opt.ww && !opt.char_profile && !opt.gauss
                   && !opt.gauss_stride2
                   && opt.dir != PincerDir::ENTROPY_PINCER && !opt.nnue
                   && !m9r10.active && !f1r12.active && !dw27.active
                   && !r18.active && !m9ex.active;
  save_dphase_hot = opt.decide_saving && (
      opt.decide || opt.ww || opt.wc_prior || opt.spectral_sat
      || opt.pincer_any() || opt.dir != PincerDir::DEFAULT
      || opt.sw.mode != SW_NONE || opt.wf.mode > 0 || opt.ck.mode > 0
      || opt.seismic.active() || opt.m9_cb_decide);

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
  if (__builtin_expect(opt.use_ew && !M.ews.empty(), 0)) ew_touch(pb, true);
  if (__builtin_expect(m9r10.active, 0)) m9_r10_touch(pb);
  if (__builtin_expect(f1r12.active, 0)) f1_r12_touch(pb);
  if (__builtin_expect(dw27.active, 0)) dw27_touch(pb);
  if (__builtin_expect(r18.active, 0)) r18_touch(pb);
  if (__builtin_expect(m9ex.active, 0)) m9ex_touch(pb);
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
  if (__builtin_expect(opt.use_ew && !M.ews.empty(), 0)) {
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
  if (__builtin_expect(m9r10.active, 0)) m9r10.dirty = false;
  if (__builtin_expect(f1r12.active, 0)) f1r12.dirty = false;
  if (__builtin_expect(dw27.active, 0)) dw27.dirty = false;
  if (__builtin_expect(r18.active, 0)) r18.dirty = 0;
  if (__builtin_expect(m9ex.active, 0)) m9ex.dirty = false;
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
    } else if (pending[i].d.type == RD_M9_R10) {
      m9r10.dirty = true;
    } else if (pending[i].d.type == RD_F1_R12) {
      f1r12.dirty = true;
    } else if (pending[i].d.type == RD_DW27) {
      dw27.dirty = true;
    } else if (pending[i].d.type == RD_R18_DFA) {
      r18.dirty = 3u;
    } else if (pending[i].d.type == RD_M9_EX2048) {
      m9ex.dirty = true;
    }
  pending.clear();
  pending_head = 0;
}

static uint64_t r3max_splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

void ShaProp::r3max_apply_v_phases(int nvars) {
  r40_phased_vars.clear();
  r40_need_unphase.clear();
  r40_unphase_cursor = 0;
  r40_r3_unphase_cursor = 0;
  r40_unphase_remaining = 0;
  r40_phases_released = false;
  r40_phase_confl_init = false;
  r40_phase_confl0 = 0;
  if (!opt.r40_v_init_phase || opt.r40_phase_release == 0 || nvars <= 0) return;
  const bool per_var_first = (opt.r40_phase_release < 0);
  if (per_var_first) r40_need_unphase.assign((size_t) nvars + 1u, 0);
  const uint64_t sbase = ((uint64_t) (uint32_t) opt.r40_seed) << 32;
  for (int v = 1; v <= nvars; v++) {
    if ((size_t) v < static_forced_phase.size() && static_forced_phase[(size_t) v] != 0) continue;
    const bool in_pb = ((size_t) v < M.var_pb.size() && M.var_pb[(size_t) v] >= 0);
    const bool in_r3 = ((size_t) v < r3max_obs.size() && r3max_obs[(size_t) v] != 0);
    if (per_var_first && !in_pb && !in_r3) continue;
    if (!opt.r40_all_flip && in_pb && (M.var_pb[(size_t) v] & 3) == 2) continue;
    if (r3max_splitmix64(sbase ^ (uint64_t) (uint32_t) v) & 1ULL) {
      solver->phase(v);
      if (per_var_first) {
        r40_need_unphase[(size_t) v] = 1;
        r40_unphase_remaining++;
      } else {
        r40_phased_vars.push_back(v);
      }
    }
  }
}

void ShaProp::r3max_release_v_phases() {
  if ((opt.r40_phase_release < 0 || kc2_eng.active()) && r40_unphase_remaining > 0) {
    while (r40_unphase_cursor < trail_sz) {
      const int v = trail_buf[r40_unphase_cursor++];
      if (v > 0 && (size_t) v < r40_need_unphase.size() && r40_need_unphase[(size_t) v]) {
        r40_need_unphase[(size_t) v] = 0;
        r40_unphase_remaining--;
        restore_var_phase(v);
      }
    }
    while (r40_r3_unphase_cursor < r3max_trail.size()) {
      const int v = r3max_trail[r40_r3_unphase_cursor++];
      if (v > 0 && (size_t) v < r40_need_unphase.size() && r40_need_unphase[(size_t) v]) {
        r40_need_unphase[(size_t) v] = 0;
        r40_unphase_remaining--;
        restore_var_phase(v);
      }
    }
  }
  const int rel_confl = (kc2_eng.active() && opt.kc2.px_release_confl > 0)
                            ? opt.kc2.px_release_confl
                            : (kc2_eng.active() ? 0 : opt.r40_phase_release);
  if (r40_phases_released || r40_phased_vars.empty() || rel_confl <= 0) return;
  const int64_t confl = solver->get_statistic_value("conflicts");
  if (!r40_phase_confl_init) {
    r40_phase_confl_init = true;
    r40_phase_confl0 = confl;
  }
  if (confl - r40_phase_confl0 < (int64_t) rel_confl) return;
  for (int v : r40_phased_vars) {
    if ((size_t) v < r40_px_locked.size()) {
      if (!r40_px_locked[(size_t) v]) continue;
      r40_px_locked[(size_t) v] = 0;
    }
    restore_var_phase(v);
  }
  r40_phased_vars.clear();
  r40_phases_released = true;
  r40_px_released_at = confl;
}

bool ShaProp::attach_r3max(const Cnf &cnf, bool verify_xors, std::string &err) {
  r40_nvars = cnf.nvars;
  if (!opt.r3max_xor && !opt.r40_cone_prop && opt.topo_prior_path.empty() &&
      !opt.r40_v_init_phase && opt.kc2.mode == Kc2Mode::OFF)
    return true;
  const size_t nro = (size_t) std::max(cnf.nvars, (int) M.var_pb.size() - 1) + 1u;
  if (opt.r3max_xor) {
    R3MaxXorOptions xopt = r3max_xor.options();
    xopt.enable_ge = opt.r3max_xor_ge;
    r3max_xor.set_options(xopt);
    if (!r3max_xor.load_from_cnf(cnf, err)) return false;
    if (verify_xors && r3max_xor.active()) {
      if (!r3max_xor.verify_against_cnf(cnf, err)) return false;
    }
  }
  if (opt.r40_cone_prop) {
    r40_cone.init_from_model(M, cnf.nvars, opt.r40_cone_sh, opt.r40_dual_r17, &cnf,
                             opt.r40_cone_b, opt.r40_mod_sigma);
  }
  if (!opt.topo_prior_path.empty()) {
    TopoPriorConfig tcfg;
    tcfg.apply_phases = opt.topo_phase;
    tcfg.phase_release_confl = opt.topo_phase_release;
    tcfg.enable_decide = opt.topo_decide;
    tcfg.max_confl = opt.topo_max_confl;
    topo_prior.set_config(tcfg);
    if (!topo_prior.load(opt.topo_prior_path, cnf.nvars, err, &M)) return false;
    if (dphase.size() < nro) dphase.resize(nro, -1);
    if (static_dphase.size() < nro) static_dphase.resize(nro, -1);
    topo_prior.apply_phases(solver, dphase);
  }
  r3max_has_extra_obs = false;
  if (r3max_xor.active() || r40_cone.active() || topo_prior.decide_active()) {
    const bool need_all_r3 = topo_prior.decide_active();
    r3max_obs.assign(nro, 0);
    r3max_val.assign(nro, 0);
    r3max_rdesc.assign(nro, Desc());
    auto observe = [&](int v) {
      if (v <= 0 || (size_t) v >= nro) return;
      const bool in_pb = ((size_t) v < M.var_pb.size() && M.var_pb[(size_t) v] >= 0);
      if (!in_pb) solver->add_observed_var(v);
      if (!in_pb || need_all_r3) {
        r3max_obs[(size_t) v] = 1;
        if (!in_pb) r3max_has_extra_obs = true;
      }
    };
    if (r3max_xor.active())
      for (int v : r3max_xor.observed_vars()) observe(v);
    if (r40_cone.active())
      for (int v : r40_cone.observed_vars()) observe(v);
    if (need_all_r3) {
      r3max_has_extra_obs = true;
      for (size_t v = 1; v < M.var_pb.size() && v < nro; v++)
        if (M.var_pb[v] >= 0) r3max_obs[v] = 1;
      for (const TopoPriorEntry &e : topo_prior.entries()) observe(e.var);
    }
    if (r3max_xor.has_root_unsat() || r40_cone.has_root_unsat()) r3max_root_unsat_pending = true;
  }
  if (opt.kc2.mode != Kc2Mode::OFF) {
    r40_phased_vars.clear();
    r40_px_locked.assign((size_t) cnf.nvars + 1u, 0);
    r40_phases_released = false;
    r40_phase_confl_init = false;
    r40_phase_confl0 = 0;
    r40_px_locked_cnt = 0;
    r40_px_released_at = -1;
    Kc2Config kcfg = opt.kc2;
    kcfg.seed = (uint32_t) opt.r40_seed;
    std::vector<int8_t> init_sg;
    kc2_eng.init_root(cnf, M, mask.data(), r3max_xor.active() ? &r3max_xor : nullptr,
                      kcfg, init_sg, &static_forced_phase);
    if (r40_need_unphase.size() < (size_t) cnf.nvars + 1u)
      r40_need_unphase.resize((size_t) cnf.nvars + 1u, 0);
    for (int v = 1; v <= cnf.nvars && (size_t) v < init_sg.size(); v++) {
      if (init_sg[(size_t) v] == 0) continue;
      if ((size_t) v < static_forced_phase.size() && static_forced_phase[(size_t) v] != 0) continue;
      solver->phase(init_sg[(size_t) v] > 0 ? v : -v);
      if (opt.kc2.protect_x_v0_lock && init_sg[(size_t) v] < 0) {
        // Keep v=0 cavities & Zone A x=0 actively phase-locked past first assign (released on
        // --kc2-px-release=N, KC-2 override, or daemon on_new_cube()).
        r40_phased_vars.push_back(v);
        r40_px_locked[(size_t) v] = 1;
      } else if (opt.r40_phase_release != 0 && !r40_need_unphase[(size_t) v]) {
        r40_need_unphase[(size_t) v] = 1;
        r40_unphase_remaining++;
      }
    }
    r40_px_locked_cnt = r40_phased_vars.size();
  } else if (opt.r40_v_init_phase && opt.r40_phase_release != 0) {
    r3max_apply_v_phases(cnf.nvars);
  }
  r3max_attached = r3max_active();
  return true;
}

bool ShaProp::run_r3max_events(int kind) {
  r3_ev_buf.clear();
  bool any = false;
  if (kind == 0) any = r3max_xor.propagate_2wl(r3_ev_buf);
  else if (kind == 1) any = r40_cone.propagate(r3_ev_buf);
  else any = r3max_xor.propagate_ge(r3_ev_buf);
  if (!any || r3_ev_buf.empty()) return false;
  // Conflict precedence: ignore preceding unit events if any conflict exists in this batch.
  for (const R3PropEvent &ev : r3_ev_buf) {
    if (ev.is_conflict) {
      if (ev.clause.empty()) {
        r3max_root_unsat_pending = true;
        clear_queues();
        return false;
      }
      stored_clause = ev.clause;
      clear_queues();
      Desc d;
      d.type = RD_STORED;
      pending.push_back({ev.lit ? ev.lit : ev.clause[0], d});
      return true;
    }
  }
  const uint8_t dtype = (kind == 1) ? (uint8_t) RD_R40_CONE : (uint8_t) RD_R3MAX_XOR;
  for (const R3PropEvent &ev : r3_ev_buf) {
    Desc d;
    d.type = dtype;
    d.id = ev.tag;
    pending.push_back({ev.lit, d});
  }
  return !pending.empty();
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

template <bool HAS_DELTA, bool HAS_EW, bool HAS_JOINT, bool HAS_JD, bool SAVE_DPHASE>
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
      if constexpr (HAS_EW) ew_touch(pb, true);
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
  if (__builtin_expect(r3max_attached, 0)) {
    if (r3max_xor.active()) r3max_xor.notify_assignments(lits);
    if (r40_cone.active()) r40_cone.notify_assignments(lits);
    if (r3max_has_extra_obs && !r3max_obs.empty()) {
      const size_t nro = r3max_obs.size();
      for (int lit : lits) {
        const int v = lit < 0 ? -lit : lit;
        if (v > 0 && (size_t) v < nro && r3max_obs[(size_t) v]) {
          const int8_t s = lit > 0 ? 1 : -1;
          if (r3max_val[(size_t) v] == s) continue;
          if (r3max_val[(size_t) v]) die("r3max variable notified with both values");
          r3max_val[(size_t) v] = s;
          r3max_trail.push_back(v);
        }
      }
    }
  }
  if (!opt.propagate && !opt.decide && !opt.ww && !opt.char_profile
      && !opt.wc_prior && !opt.spectral_sat && opt.dir == PincerDir::DEFAULT
      && !opt.pincer_any() && !opt.seismic.active() && !need_wf && !need_ck
      && opt.sw.mode == SW_NONE && !opt.automod_sha_carry_phase && !opt.nnue
      && !r3max_attached) return;
  if (__builtin_expect(fast_notify_ok, 1)) {
    const bool hd = !M.deltas.empty();
    const bool he = opt.use_ew && !M.ews.empty();
    const bool hj = opt.joint_mc;
    const bool hjd = opt.joint_delta;
    if (!hj && !hjd) {
      if (!hd && !he) {
        if (save_dphase_hot) notify_assignment_fast<false, false, false, false, true>(lits);
        else notify_assignment_fast<false, false, false, false, false>(lits);
        return;
      }
      if (hd && !he) {
        if (save_dphase_hot) notify_assignment_fast<true, false, false, false, true>(lits);
        else notify_assignment_fast<true, false, false, false, false>(lits);
        return;
      }
      if (!hd && he) {
        if (save_dphase_hot) notify_assignment_fast<false, true, false, false, true>(lits);
        else notify_assignment_fast<false, true, false, false, false>(lits);
        return;
      }
      if (save_dphase_hot) notify_assignment_fast<true, true, false, false, true>(lits);
      else notify_assignment_fast<true, true, false, false, false>(lits);
      return;
    }
    if (hd && !he && hj && hjd) {
      if (save_dphase_hot) notify_assignment_fast<true, false, true, true, true>(lits);
      else notify_assignment_fast<true, false, true, true, false>(lits);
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
  if (__builtin_expect(r3max_attached, 0)) {
    if (r3max_xor.active()) r3max_xor.notify_new_decision_level();
    if (r40_cone.active()) r40_cone.notify_new_decision_level();
    if (!r3max_obs.empty()) r3max_lim.push_back(r3max_trail.size());
  }
  if (!opt.propagate && !opt.decide && !opt.ww && !opt.char_profile
      && !opt.wc_prior && !opt.spectral_sat && opt.dir == PincerDir::DEFAULT
      && !opt.pincer_any() && !opt.seismic.active() && !need_wf && !need_ck
      && opt.sw.mode == SW_NONE && !opt.automod_sha_carry_phase && !opt.nnue
      && !r3max_attached) return;
  // the first decision: what is open now is the open characteristic
  if (opt.char_profile && !char_ready) char_snapshot();
  lim.push_back(trail_sz);
  if (__builtin_expect(opt.nnue, 0)) {
    const uint64_t tn0 = ticks();
    nnue_board->push_level();
    stats.ticks_nnue_update += ticks() - tn0;
  }
}

template <bool HAS_DELTA, bool HAS_EW>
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
      if constexpr (HAS_EW) ew_touch(pb, false);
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
  if (r40_unphase_cursor > trail_sz) r40_unphase_cursor = trail_sz;
  clear_queues();
  stats.backtracks++;
  stats.ticks_notify += ticks() - t0;
}

void ShaProp::notify_backtrack(size_t new_level) {
  if (__builtin_expect(fiber_tracker != nullptr, 0))
    fiber_tracker->notify_backtrack(new_level);
  if (__builtin_expect(r3max_attached, 0)) {
    if (r3max_xor.active()) r3max_xor.notify_backtrack(new_level);
    if (r40_cone.active()) r40_cone.notify_backtrack(new_level);
    if (topo_prior.active()) topo_prior.on_backtrack();
    if (r3max_has_extra_obs && !r3max_obs.empty() && new_level < r3max_lim.size()) {
      const size_t tgt = r3max_lim[new_level];
      while (r3max_trail.size() > tgt) {
        r3max_val[(size_t) r3max_trail.back()] = 0;
        r3max_trail.pop_back();
      }
      r3max_lim.resize(new_level);
      if (r40_r3_unphase_cursor > r3max_trail.size()) r40_r3_unphase_cursor = r3max_trail.size();
    }
  }
  if (!opt.propagate && !opt.decide && !opt.ww && !opt.char_profile
      && !opt.wc_prior && !opt.spectral_sat && opt.dir == PincerDir::DEFAULT
      && !opt.pincer_any() && !opt.seismic.active() && !need_wf && !need_ck
      && opt.sw.mode == SW_NONE && !opt.automod_sha_carry_phase && !opt.nnue
      && !r3max_attached) return;
  if (new_level >= lim.size()) return;
  if (__builtin_expect(fast_notify_ok && !opt.gauss, 1)) {
    const bool hd = !M.deltas.empty();
    const bool he = opt.use_ew && !M.ews.empty();
    if (!hd && !he) notify_backtrack_fast<false, false>(new_level);
    else if (hd && !he) notify_backtrack_fast<true, false>(new_level);
    else if (!hd && he) notify_backtrack_fast<false, true>(new_level);
    else notify_backtrack_fast<true, true>(new_level);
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
      if (opt.use_ew && !M.ews.empty()) ew_touch(pb, false);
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
  if (r40_unphase_cursor > trail_sz) r40_unphase_cursor = trail_sz;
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
  if (opt.virt_conflict_only && fa.virt) {
    cd.bneed = 0;
    cd.bdirty = 0;
    if (opt.selfcheck) check_adder(a);
    return 0;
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
            alive_in = step_bwd_full<true>(Fj, P, OK, reach, Aop);
            if (__builtin_expect(!alive_in, 0)) die("carry-state sets are inconsistent");
            const uint32_t zpb = fa.col[j].z;
            if (zpb && (M.pb[zpb].f | M.pb[zpb].g | M.pb[zpb].d)) {
              Mask nz, nt, nT;
              extract_reach_masks(reach, nz, nt, nT);
              if (nz != msk[zpb]) {
                Desc d;
                d.type = RD_ADD; d.id = a; d.lo = 0; d.hi = 31; d.col = (uint8_t) j;
                emit((int) zpb, nz, d);
              }
            }
            if (__builtin_expect((P & ~Aop) != 0, 0)) emit_adder_operands(a, fa, j, Aop);
          }
        } else {
          uint64_t reach = 0, Aop = 0;
          alive_in = step_bwd_slow<true>(Fj, P, OK, A1, reach, Aop);
          if (__builtin_expect(!alive_in, 0)) die("carry-state sets are inconsistent");
          const uint32_t zpb = fa.col[j].z;
          if (zpb && (M.pb[zpb].f | M.pb[zpb].g | M.pb[zpb].d)) {
            Mask nz, nt, nT;
            extract_reach_masks(reach, nz, nt, nT);
            if (nz != msk[zpb]) {
              Desc d;
              d.type = RD_ADD; d.id = a; d.lo = 0; d.hi = 31; d.col = (uint8_t) j;
              emit((int) zpb, nz, d);
            }
          }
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
  if (opt.virt_conflict_only && ad.virt) return;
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
  if (opt.ew_conflict_only) {
    cd.bneed = 0;
    cd.bdirty = 0;
    if (opt.selfcheck) check_ew(e);
    return 0;
  }
  if (bn) {
    es.A[32] = es.F[32];
    const size_t before = pending.size();
    uint32_t bd = cd.bdirty;
    while (bn) {
      const int j = 31 - __builtin_clz(bn);
      const uint32_t jbit = 1u << j;
      bn &= ~jbit;
      const uint64_t Fj = es.F[j];
      const uint64_t A1 = opt.ew_bwd_local ? es.F[j + 1] : es.A[j + 1];
      const Mask mz = msk[fe.col[j].z];
      if (!(bd & jbit) && es.lastF[j] == Fj && es.lastA1[j] == A1 && es.lastZ[j] == mz) continue;
      bd &= ~jbit;
      es.lastF[j] = Fj;
      es.lastA1[j] = A1;
      es.lastZ[j] = mz;
      const uint64_t Pj = es.P[j];
      uint64_t alive_in = 0, need_P = 0;
      Mask nz = 0;
      const uint64_t q2p = Pj & ((Pj & ~COL0) >> 1);
      const bool p_has_2x2 = (q2p & (q2p >> 8)) != 0;
      bool bwd_trivial = false;
      if (__builtin_expect(A1 == es.F[j + 1] && p_has_2x2, 1)) {
        if (mz == 0xFu) {
          bwd_trivial = true;
        } else {
          static constexpr uint64_t EW_C0 = 0x0000000041041041ULL;
          const uint64_t q2f = Fj & ((Fj & ~EW_C0) >> 1);
          if ((q2f & (q2f >> 6)) != 0) bwd_trivial = true;
        }
      }
      if (bwd_trivial) {
        alive_in = Fj;
        need_P = Pj;
        nz = mz;
      } else {
        ew_step_bwd(Fj, Pj, mz, A1, alive_in, need_P, nz);
      }
      if (need_P != Pj || nz != mz) emit_ew_operands(e, fe, j, need_P, nz);
      if (!opt.ew_bwd_local && alive_in != es.A[j]) {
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
  if (opt.ew_conflict_only || opt.ew_bwd_local) return;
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
  if (!r40_phased_vars.empty()) {
    for (int v : r40_phased_vars) restore_var_phase(v);
    r40_phased_vars.clear();
  }
  std::fill(r40_px_locked.begin(), r40_px_locked.end(), 0);
  if (r40_unphase_remaining > 0) {
    for (size_t v = 1; v < r40_need_unphase.size(); ++v) {
      if (r40_need_unphase[v]) {
        r40_need_unphase[v] = 0;
        restore_var_phase((int) v);
      }
    }
    r40_unphase_remaining = 0;
  }
  r40_unphase_cursor = 0;
  r40_r3_unphase_cursor = 0;
  r40_phases_released = false;
  r40_phase_confl_init = false;
  r40_phase_confl0 = 0;
  r40_px_released_at = -1;
  if (r3max_attached) {
    if (kc2_eng.active()) kc2_eng.reset_cube();
    if (topo_prior.has_phased_vars() || topo_prior.decide_active())
      topo_prior.reset_cube(solver, dphase, static_dphase, static_forced_phase);
    if (opt.r40_v_init_phase && opt.r40_phase_release > 0)
      r3max_apply_v_phases(r40_nvars);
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

void ShaProp::on_learn_clause(const std::vector<int> &lits) {
  const bool need_s = opt.seismic.needs_learner();
  const bool need_k = kc2_eng.active();
  if (!need_s && !need_k) return;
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
  if (need_s) seismic_eng.on_learn_clause(lbd, (int) lits.size(), lim.size(), stats.seismic);
  if (need_k) kc2_eng.on_learn_clause(lits, lbd, M);
}

void ShaProp::seismic_on_learn(const std::vector<int> &lits) {
  on_learn_clause(lits);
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
  const bool has_phased_rel = !r40_phased_vars.empty() &&
      ((kc2_eng.active() && opt.kc2.px_release_confl > 0) ||
       (!kc2_eng.active() && opt.r40_phase_release > 0));
  if (__builtin_expect(has_phased_rel ||
                       (r40_unphase_remaining > 0 && (opt.r40_phase_release < 0 || kc2_eng.active())), 0))
    r3max_release_v_phases();
  if (__builtin_expect(kc2_eng.active(), 0)) {
    const int64_t confl = solver->get_statistic_value("conflicts");
    std::vector<std::pair<int, int8_t>> kc_upd;
    bool kc_rst = false;
    if (kc2_eng.maybe_adapt(confl, lim.size(), trail_sz, (uint32_t) M.var_pb.size(), kc_upd, kc_rst)) {
      if (r40_need_unphase.size() < (size_t) r40_nvars + 1u)
        r40_need_unphase.resize((size_t) r40_nvars + 1u, 0);
      for (const auto &kv : kc_upd) {
        const int v = kv.first;
        if (v <= 0 || v > r40_nvars) continue;
        if ((size_t) v < static_forced_phase.size() && static_forced_phase[(size_t) v] != 0) continue;
        if ((size_t) v < r40_px_locked.size()) r40_px_locked[(size_t) v] = 0;
        solver->phase(kv.second > 0 ? v : -v);
        if (opt.r40_phase_release != 0 && !r40_need_unphase[(size_t) v]) {
          r40_need_unphase[(size_t) v] = 1;
          r40_unphase_remaining++;
        }
      }
      if (kc_rst && !lim.empty()) {
        solver->force_backtrack(0);
        return 0;
      }
    }
    if (opt.kc2.mode == Kc2Mode::FULL) {
      if (int lit = kc2_eng.decide_burst(confl, lim.size(), val)) return lit;
    }
  }
  if (__builtin_expect(topo_prior.active(), 0)) {
    const int64_t confl = solver->get_statistic_value("conflicts");
    topo_prior.maybe_release_phases(solver, confl, static_forced_phase);
    if (topo_prior.decide_active()) {
      const std::vector<int8_t> &tv = !r3max_val.empty() ? r3max_val : val;
      if (int lit = topo_prior.decide(tv, dphase, confl)) return lit;
    }
  }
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
  if (__builtin_expect(m9dec.active, 0)) {
    const int lit = m9_decide();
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
      if (!p.f || !p.g || !p.d || ww_of_pb[pbs[j]] >= 0)
        die("word-wise: requires 3-variable (f,g,d) encoding (use --r40-preset / --topo-prior on (v,x) CNFs)");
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
      // V5-L2: conflict/clash preemption — scan ahead when multiple events are queued so an
      // already-falsified literal or RD_STORED conflict fires before redundant unit round-trips.
      // Swap into pending[pending_head] (never skip pending_head to end!) so clear_queues()
      // still re-dirties every unpopped entry on backtrack (preserving P1-1 invariant).
      if (pending.size() - pending_head > 1u) {
        size_t prio = SIZE_MAX;
        for (size_t k = pending_head; k < pending.size(); ++k) {
          const Pending &pk = pending[k];
          if (pk.d.type == RD_STORED) { prio = k; break; }
          if (prio != SIZE_MAX) continue;
          const int kv = pk.lit < 0 ? -pk.lit : pk.lit;
          const int8_t ks = pk.lit > 0 ? 1 : -1;
          const bool kr3 = (pk.d.type == RD_R3MAX_XOR || pk.d.type == RD_R40_CONE);
          const bool kin = ((size_t) kv < M.var_pb.size() && M.var_pb[(size_t) kv] >= 0);
          const int8_t kc = (kr3 && !kin)
              ? (((size_t) kv < r3max_val.size()) ? r3max_val[(size_t) kv] : 0)
              : val[kv];
          if (kc == -ks) prio = k;
        }
        if (prio != SIZE_MAX && prio != pending_head)
          std::swap(pending[pending_head], pending[prio]);
      }
      const Pending &p = pending[pending_head++];
      int v = p.lit < 0 ? -p.lit : p.lit;
      int8_t s = p.lit > 0 ? 1 : -1;
      if (p.d.type == RD_STORED) {
        clash_lit = p.lit;
        clash_desc = p.d;
        char_clash = true;
        res = p.lit;
        goto done;
      }
      const bool is_r3 = (p.d.type == RD_R3MAX_XOR || p.d.type == RD_R40_CONE);
      const bool in_pb = ((size_t) v < M.var_pb.size() && M.var_pb[(size_t) v] >= 0);
      const int8_t cur_s = (is_r3 && !in_pb)
          ? (((size_t) v < r3max_val.size()) ? r3max_val[(size_t) v] : 0)
          : val[v];
      if (cur_s == s) continue; // the solver got there first
      if (cur_s) {
        // The implied literal is already false: a conflict.  The solver asks
        // for this clause at once; the variable's own descriptor (it may be
        // one of our earlier propagations) must stay untouched.
        if (p.d.type == RD_R3MAX_XOR) r3max_xor.commit_clash(p.lit, p.d.id);
        else if (p.d.type == RD_R40_CONE) r40_cone.commit_clash(p.lit, p.d.id);
        clash_lit = p.lit;
        clash_desc = p.d;
        char_clash = true; // for --char-profile: the next backtrack is this conflict's
      } else {
        if (is_r3) {
          if (p.d.type == RD_R3MAX_XOR) r3max_xor.commit_unit(p.lit, p.d.id);
          else r40_cone.commit_unit(p.lit, p.d.id);
          r3max_rdesc[(size_t) v] = p.d;
        } else {
          if ((size_t) v < r3max_rdesc.size()) r3max_rdesc[(size_t) v].type = RD_NONE;
          rdesc[v] = p.d;
        }
      }
      res = p.lit;
      goto done;
    }
    pending.clear();
    pending_head = 0;
    if (__builtin_expect(r3max_xor.has_2wl_work(), 0) && run_r3max_events(0)) continue;
    if (opt.bitslice && run_fn3()) continue;
    if (__builtin_expect(r40_cone.has_work(), 0) && run_r3max_events(1)) continue;
    if (opt.chain && addq_sz && run_adders()) continue;
    if (!M.deltas.empty() && deltaq_sz && run_deltas()) continue;
    if (opt.use_ew && !M.ews.empty() && ewq_sz && run_ews()) continue;
    if (__builtin_expect(r3max_xor.has_ge_work(), 0) && run_r3max_events(2)) continue;
    if (r3max_root_unsat_pending) break;
    if (opt.joint_mc && run_joint_mc()) continue;
    if (opt.joint_delta && run_joint_delta()) continue;
    if (opt.gauss_stride2 && run_stride2()) continue;
    if (dw27.active && run_dw27()) continue;
    if (f1r12.active && run_f1_r12()) continue;
    if (m9ex.active && run_m9ex()) continue;
    if (r18.active && run_r18()) continue;
    if (m9r10.active && run_m9_r10()) continue;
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
  if ((r3max_root_unsat_pending || r3max_xor.has_root_unsat() || r40_cone.has_root_unsat()) &&
      !r3max_root_unsat_emitted) {
    r3max_root_unsat_emitted = true;
    r3max_root_unsat_pending = false;
    ext_clause.clear();
    ext_pos = 0;
    is_forgettable = false;
    return true;
  }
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
        if (!p.d || !p.f) continue;
        const int dv = val[p.d], fv = val[p.f], gv = p.g ? val[p.g] : 0;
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
      const int fv = val[b.f], gv = b.g ? val[b.g] : 0;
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
  int tpb = 0;
  int tslot = -1;
  Mask forbidden = 0;
  if (target) {
    bound = reason_bound(val[tv], target > 0 ? 1 : -1, stamp[tv]);
    int code = M.var_pb[tv];
    tpb = code >> 2;
    for (int k = 0; k < 4; k++)
      if (pbs[k] == tpb) tslot = k;
    if (tslot < 0) die("fn3 reason: target not in column");
    forbidden = ROLE_MASK[code & 3][target > 0 ? 0 : 1];
  }
  std::vector<Cand> cands;
  Mask m[4];
  for (int k = 0; k < 4; k++) {
    m[k] = mask_at(pbs[k], tv, bound, &cands, k);
    if (target && pbs[k] == tpb) m[k] &= forbidden;
  }
  auto holds = [&]() {
    unsigned r = fn3_eval_fast(c.fn, m[0], m[1], m[2], m[3]);
    return (r & 0xF) == 0;
  };
  if (!holds()) die("fn3 reason does not reproduce");
  stats.reason_lits_before += cands.size();
  if (opt.minimize) {
    std::sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b) { return a.stamp > b.stamp; });
    for (size_t i = 0; i < cands.size(); i++) {
      cands[i].keep = false;
      int k = cands[i].slot;
      Mask old = m[k], nm = M.base[pbs[k]];
      if (target && pbs[k] == tpb) nm &= forbidden;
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
  uint32_t tpb = 0;
  int tslot = -1;
  Mask forbidden = M_ALL;
  if (target) {
    bound = reason_bound(val[tv], target > 0 ? 1 : -1, stamp[tv]);
    const int code = M.var_pb[tv];
    tpb = (uint32_t) (code >> 2);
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
      if (target && pb == (int) tpb) bm &= forbidden;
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
  uint32_t tpb = 0;
  int tslot = -1;
  Mask forbidden = M_ALL;
  if (target) {
    bound = reason_bound(val[tv], target > 0 ? 1 : -1, stamp[tv]);
    const int code = M.var_pb[tv];
    tpb = (uint32_t) (code >> 2);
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
      if (target && pb == (int) tpb) bm &= forbidden;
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
  uint32_t tpb = 0;
  int tslot = -1;
  Mask forbidden = M_ALL;
  if (target) {
    bound = reason_bound(val[tv], target > 0 ? 1 : -1, stamp[tv]);
    const int code = M.var_pb[tv];
    tpb = (uint32_t) (code >> 2);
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
      if (target && pb == (int) tpb) bm &= forbidden;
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
  const Desc d = clash ? clash_desc
                       : (((size_t) v < r3max_rdesc.size() && r3max_rdesc[(size_t) v].type != RD_NONE)
                              ? r3max_rdesc[(size_t) v]
                              : (((size_t) v < rdesc.size()) ? rdesc[v] : Desc()));
  if (clash) clash_lit = 0;
  rbuf.clear();
  if (d.type == RD_STORED) {
    rbuf = stored_clause;
  } else {
    explain_tl.clear();
    if (d.type == RD_FN3) explain_fn3(d.id, lit, explain_tl);
    else if (d.type == RD_R3MAX_XOR) {
      if (!r3max_xor.explain(lit, explain_tl, /*antecedents_only=*/true))
        die("r3max_xor explain failed");
    } else if (d.type == RD_R40_CONE) {
      if (!r40_cone.explain(lit, explain_tl, /*antecedents_only=*/true))
        die("r40_cone explain failed");
    } else if (d.type == RD_ADD) {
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
    } else if (d.type == RD_M9_R10) {
      explain_m9_r10(lit, (uint8_t) d.aux, explain_tl);
    } else if (d.type == RD_F1_R12) {
      explain_f1_r12(lit, (uint8_t) d.aux, explain_tl);
    } else if (d.type == RD_DW27) {
      explain_dw27(lit, explain_tl);
    } else if (d.type == RD_R18_DFA) {
      explain_r18(lit, (uint8_t) d.aux, explain_tl);
    } else if (d.type == RD_M9_EX2048) {
      explain_m9ex(lit, (uint8_t) d.aux, explain_tl);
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
      const size_t rv = (size_t) (rl < 0 ? -(long) rl : (long) rl);
      const bool in_pb = (rv > 0 && rv < M.var_pb.size() && M.var_pb[rv] >= 0);
      const bool in_r3 = (rv > 0 && rv < r3max_obs.size() && r3max_obs[rv] != 0);
      if (!in_pb && !in_r3) { all_obs = false; break; }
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

// ---------------------------------------------------------------------------
// Exact 128-State Bit-Parallel M9 <-> R10 (dA6=0) <-> Ma9 <-> R13 Automaton
// ---------------------------------------------------------------------------
static constexpr int M9_ACTIVE_BITS[7] = {7, 14, 21, 25, 26, 29, 31};
static constexpr uint32_t M9_DE9_ADD = 0x13102040u;

static bool m9_model_has_delta(const Model &M, const std::vector<std::pair<WordPB, bool>> &terms) {
  const int n = (int) terms.size();
  for (const DeltaRel &dr : M.deltas) {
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

static bool m9_model_has_S1(const Model &M, const WordPB &outw, const WordPB &inw) {
  for (int j = 0; j < 32; j++) {
    int a = inw[(j + 6) & 31], b = inw[(j + 11) & 31], c = inw[(j + 25) & 31], o = outw[j];
    bool found = false;
    for (const Fn3Col &col : M.cols) {
      if (col.fn != FN_XOR3 || col.out != o) continue;
      int x = col.in[0], y = col.in[1], z = col.in[2];
      if ((x == a && ((y == b && z == c) || (y == c && z == b))) ||
          (x == b && ((y == a && z == c) || (y == c && z == a))) ||
          (x == c && ((y == a && z == b) || (y == b && z == a)))) {
        found = true; break;
      }
    }
    if (!found) return false;
  }
  return true;
}

static bool m9_model_has_Ch(const Model &M, const WordPB &outw, const WordPB &xw, const WordPB &yw, const WordPB &zw) {
  for (int j = 0; j < 32; j++) {
    bool found = false;
    for (const Fn3Col &col : M.cols) {
      if (col.fn == FN_CH && col.out == outw[j] && col.in[0] == xw[j] &&
          col.in[1] == yw[j] && col.in[2] == zw[j]) {
        found = true; break;
      }
    }
    if (!found) return false;
  }
  return true;
}

void ShaProp::m9_r10_init() {
  m9r10.active = false;
  if (!M.is_quotient || M.q_words.empty()) return;
  auto get_w = [&](const char *nm, WordPB &out) -> bool {
    auto it = M.q_words.find(nm);
    if (it == M.q_words.end()) return false;
    out = it->second;
    return true;
  };
  if (!get_w("E9", m9r10.E9) || !get_w("Me9_cf", m9r10.Me9_cf) || !get_w("C_DE9ADD", m9r10.C_DE9ADD) ||
      !get_w("E10", m9r10.E10) || !get_w("S1_10", m9r10.S1_10) || !get_w("Ch_10", m9r10.Ch_10) ||
      !get_w("E8", m9r10.E8) || !get_w("E7", m9r10.E7) || !get_w("C_H", m9r10.C_H))
    return;

  // Strictly verify core equations exist in M.deltas and M.cols!
  if (!m9_model_has_delta(M, {{m9r10.E9, false}, {m9r10.C_DE9ADD, false}, {m9r10.Me9_cf, true}}))
    return;
  if (!m9_model_has_delta(M, {{m9r10.E10, false}, {m9r10.S1_10, true}, {m9r10.Ch_10, true}, {m9r10.C_H, true}}))
    return;
  if (!m9_model_has_S1(M, m9r10.S1_10, m9r10.E9)) return;
  if (!m9_model_has_Ch(M, m9r10.Ch_10, m9r10.E9, m9r10.E8, m9r10.E7)) return;

  // Optional coupled stages (strictly verified against M.deltas!)
  if (get_w("A10", m9r10.A10) && get_w("S0_10", m9r10.S0_10) && get_w("Maj_10", m9r10.Maj_10) &&
      m9_model_has_delta(M, {{m9r10.S1_10, false}, {m9r10.Ch_10, false}, {m9r10.C_H, false},
                             {m9r10.A10, true}, {m9r10.S0_10, false}, {m9r10.Maj_10, false}}))
    m9r10.has_r10ab = true;

  if (get_w("A9", m9r10.A9) && get_w("S0_9", m9r10.S0_9) && get_w("Flg31_maj9", m9r10.Flg31_maj9) &&
      m9_model_has_delta(M, {{m9r10.A9, false}, {m9r10.E9, true}, {m9r10.S0_9, true}, {m9r10.Flg31_maj9, true}}))
    m9r10.has_ma9 = true;

  if (get_w("E13", m9r10.E13) && get_w("A9", m9r10.A9) && get_w("S1_13", m9r10.S1_13) && get_w("Ch_13", m9r10.Ch_13) &&
      m9_model_has_delta(M, {{m9r10.E13, false}, {m9r10.A9, true}, {m9r10.E9, true},
                             {m9r10.S1_13, true}, {m9r10.Ch_13, true}}))
    m9r10.has_r13 = true;

  // Precompute 128 exact dE9 values: dE9_i = (me9_val(i) - M9_DE9_ADD) mod 2^32
  for (int b = 0; b < 32; b++) { m9r10.d_bit[b] = {0, 0}; m9r10.nd_bit[b] = {0, 0}; }
  for (int idx = 0; idx < 7; idx++) { m9r10.idx_one[idx] = {0, 0}; m9r10.idx_zero[idx] = {0, 0}; }
  for (int i = 0; i < 128; i++) {
    uint32_t me9 = 0;
    for (int idx = 0; idx < 7; idx++) {
      const bool on = ((i >> idx) & 1) != 0;
      if (on) me9 |= (1u << M9_ACTIVE_BITS[idx]);
      if (i < 64) {
        if (on) m9r10.idx_one[idx].lo |= (1ULL << i);
        else m9r10.idx_zero[idx].lo |= (1ULL << i);
      } else {
        if (on) m9r10.idx_one[idx].hi |= (1ULL << (i - 64));
        else m9r10.idx_zero[idx].hi |= (1ULL << (i - 64));
      }
    }
    const uint32_t de9 = me9 - M9_DE9_ADD;
    for (int b = 0; b < 32; b++) {
      const bool on = ((de9 >> b) & 1u) != 0;
      if (i < 64) {
        if (on) m9r10.d_bit[b].lo |= (1ULL << i);
        else m9r10.nd_bit[b].lo |= (1ULL << i);
      } else {
        if (on) m9r10.d_bit[b].hi |= (1ULL << (i - 64));
        else m9r10.nd_bit[b].hi |= (1ULL << (i - 64));
      }
    }
  }

  m9r10.pb_watch.assign(M.pb.size(), 0);
  auto watch_word = [&](const WordPB &w) {
    for (int j = 0; j < 32; j++)
      if (w[j] > 0 && (size_t) w[j] < m9r10.pb_watch.size()) m9r10.pb_watch[(size_t) w[j]] = 1;
  };
  watch_word(m9r10.E9); watch_word(m9r10.Me9_cf); watch_word(m9r10.C_DE9ADD);
  watch_word(m9r10.E10); watch_word(m9r10.S1_10); watch_word(m9r10.Ch_10);
  watch_word(m9r10.E8); watch_word(m9r10.E7); watch_word(m9r10.C_H);
  if (m9r10.has_r10ab) { watch_word(m9r10.A10); watch_word(m9r10.S0_10); watch_word(m9r10.Maj_10); }
  if (m9r10.has_ma9) { watch_word(m9r10.A9); watch_word(m9r10.S0_9); watch_word(m9r10.Flg31_maj9); }
  if (m9r10.has_r13) { watch_word(m9r10.E13); watch_word(m9r10.A9); watch_word(m9r10.S1_13); watch_word(m9r10.Ch_13); }

  m9r10.jmask = M.base;
  m9r10.jpb_idx.assign(M.pb.size(), -1);
  m9r10.active = true;
  m9r10.dirty = true;
  printf("c m9-r10-prop: 128-state M9<->R10 automaton ACTIVE (r10ab=%d ma9=%d r13=%d)\n",
         m9r10.has_r10ab ? 1 : 0, m9r10.has_ma9 ? 1 : 0, m9r10.has_r13 ? 1 : 0);
}

struct M9R10Work {
  bool gate_ok = false;
  uint8_t used_stages = 0;
  ShaProp::U128 alive{};
  ShaProp::U128 e9_k[32][4]{};
  ShaProp::U128 s1_k[32][4]{};
  ShaProp::U128 ch_k[32][4]{};
  ShaProp::U128 sc[32][5]{};
  ShaProp::U128 F10[32][5]{};
  ShaProp::U128 B10[32][5]{};
  uint8_t dm_e10[32]{};
};

static inline void m9_xor2_128(const ShaProp::U128 a[4], const ShaProp::U128 b[4], ShaProp::U128 out[4]) {
  out[0] = (a[0] & b[0]) | (a[1] & b[1]) | (a[2] & b[2]) | (a[3] & b[3]);
  out[1] = (a[0] & b[1]) | (a[1] & b[0]) | (a[2] & b[3]) | (a[3] & b[2]);
  out[2] = (a[0] & b[2]) | (a[1] & b[3]) | (a[2] & b[0]) | (a[3] & b[1]);
  out[3] = (a[0] & b[3]) | (a[1] & b[2]) | (a[2] & b[1]) | (a[3] & b[0]);
}

static bool m9_eval_core(const ShaProp::M9R10State &S, const Mask * __restrict__ msk,
                         uint8_t stage_mask, bool need_bwd_proj, M9R10Work &W,
                         PropStats *st_kills) {
  using U128 = ShaProp::U128;
  W.gate_ok = false;
  W.used_stages = 0;
  W.alive = {0, 0};

  // 100% Soundness Gate: verify C_DE9ADD, C_H, and Me9_cf structural constants are fixed in msk!
  static constexpr uint32_t ACTIVE_BIT_MASK =
      (1u << 7) | (1u << 14) | (1u << 21) | (1u << 25) | (1u << 26) | (1u << 29) | (1u << 31);
  for (int b = 0; b < 32; b++) {
    const Mask exp_de9 = ((M9_DE9_ADD >> b) & 1u) ? 0x4 : 0x1;
    if (msk[S.C_DE9ADD[b]] != exp_de9) return false;
    const Mask exp_ch = (b == 31) ? 0x4 : 0x1;
    if (msk[S.C_H[b]] != exp_ch) return false;
    const Mask mm = msk[S.Me9_cf[b]];
    if ((ACTIVE_BIT_MASK >> b) & 1u) {
      if ((mm & ~0x5u) != 0) return false;
    } else {
      if (mm != 0x1) return false;
    }
  }
  W.gate_ok = true;

  // Stage 0: Filter 128 dE9 states by Me9_cf active bits + exact 32-bit E9L + dE9_i == E9R carry DP
  U128 alive = {~0ULL, ~0ULL};
  for (int idx = 0; idx < 7; idx++) {
    const Mask mm = msk[S.Me9_cf[M9_ACTIVE_BITS[idx]]];
    if (!(mm & 0x1)) alive &= S.idx_one[idx];
    if (!(mm & 0x4)) alive &= S.idx_zero[idx];
  }
  if (alive.empty()) { W.alive = alive; return true; }

  U128 f0[33], f1[33];
  f0[0] = alive;
  f1[0] = {0, 0};
  for (int b = 0; b < 32; b++) {
    const Mask me = msk[S.E9[b]];
    const U128 &D = S.d_bit[b];
    const U128 &ND = S.nd_bit[b];
    U128 nf0 = {0, 0}, nf1 = {0, 0};
    if (me & 0x9) { nf0 |= f0[b] & ND; nf1 |= f1[b] & D; }
    if (me & 0x4) { nf0 |= (f1[b] & ND) | (f0[b] & D); }
    if (me & 0x2) { nf1 |= (f1[b] & ND) | (f0[b] & D); }
    f0[b + 1] = nf0;
    f1[b + 1] = nf1;
  }
  alive = f0[32] | f1[32];
  if (alive.empty()) { W.alive = alive; return true; }

  // Backward pass of E9 carry DP -> exact per-bit 128-way E9 masks e9_k[b][0..3]
  U128 b0_next = alive, b1_next = alive;
  for (int b = 31; b >= 0; b--) {
    const Mask me = msk[S.E9[b]];
    const U128 &D = S.d_bit[b];
    const U128 &ND = S.nd_bit[b];
    U128 b0_cur = {0, 0}, b1_cur = {0, 0};
    if (me & 0x9) { b0_cur |= b0_next & ND; b1_cur |= b1_next & D; }
    if (me & 0x4) { b0_cur |= b0_next & D;  b1_cur |= b0_next & ND; }
    if (me & 0x2) { b0_cur |= b1_next & D;  b1_cur |= b1_next & ND; }
    const U128 ok0_in = f0[b] & b0_cur;
    const U128 ok1_in = f1[b] & b1_cur;
    const U128 ok0_out = f0[b + 1] & b0_next;
    const U128 ok1_out = f1[b + 1] & b1_next;
    const U128 eq = (ok0_in & ND & ok0_out) | (ok1_in & D & ok1_out);
    const U128 ne_in = (ok1_in & ND) | (ok0_in & D);
    W.e9_k[b][0] = (me & 1) ? eq : U128{0, 0};
    W.e9_k[b][3] = (me & 8) ? eq : U128{0, 0};
    W.e9_k[b][1] = (me & 2) ? (ne_in & ok1_out) : U128{0, 0};
    W.e9_k[b][2] = (me & 4) ? (ne_in & ok0_out) : U128{0, 0};
    b0_next = b0_cur;
    b1_next = b1_cur;
  }
  alive &= f0[0] & b0_next;
  if (alive.empty()) { W.alive = alive; return true; }

  // Stage 1 (bit 0): Ch_10 + S1_10 + R10a (+E10 -S1_10 -Ch_10 -C_H == 0)
  if (stage_mask & 1u) {
    const U128 prev_alive = alive;
    for (int b = 0; b < 32; b++) {
      // Ch_10[b] = Ch(E9[b], E8[b], E7[b])
      const Mask mE8 = msk[S.E8[b]], mE7 = msk[S.E7[b]], mCh = msk[S.Ch_10[b]];
      W.ch_k[b][0] = W.ch_k[b][1] = W.ch_k[b][2] = W.ch_k[b][3] = {0, 0};
      for (int v = 0; v < 4; v++) {
        if (W.e9_k[b][v].empty()) continue;
        const unsigned r = fn3_eval_fast(FN_CH, (Mask) (1u << v), mE8, mE7, mCh);
        if (!(r & 0xFu)) continue;
        const Mask om = (Mask) (r >> 12);
        if (om & 1) W.ch_k[b][0] |= W.e9_k[b][v];
        if (om & 2) W.ch_k[b][1] |= W.e9_k[b][v];
        if (om & 4) W.ch_k[b][2] |= W.e9_k[b][v];
        if (om & 8) W.ch_k[b][3] |= W.e9_k[b][v];
      }
      alive &= (W.ch_k[b][0] | W.ch_k[b][1] | W.ch_k[b][2] | W.ch_k[b][3]);
      if (alive.empty()) {
        W.used_stages |= 1u;
        if (st_kills) st_kills->m9r10_r10a_kills++;
        W.alive = alive; return true;
      }
    }
    for (int b = 0; b < 32; b++) {
      // S1_10[b] = E9[b+6] ^ E9[b+11] ^ E9[b+25]
      U128 tmp[4];
      m9_xor2_128(W.e9_k[(b + 6) & 31], W.e9_k[(b + 11) & 31], tmp);
      m9_xor2_128(tmp, W.e9_k[(b + 25) & 31], W.s1_k[b]);
      const Mask mS1 = msk[S.S1_10[b]];
      for (int k = 0; k < 4; k++) {
        if (!((mS1 >> k) & 1u)) W.s1_k[b][k] = {0, 0};
        else W.s1_k[b][k] &= alive;
      }
      alive &= (W.s1_k[b][0] | W.s1_k[b][1] | W.s1_k[b][2] | W.s1_k[b][3]);
      if (alive.empty()) {
        W.used_stages |= 1u;
        if (st_kills) st_kills->m9r10_r10a_kills++;
        W.alive = alive; return true;
      }
    }

    // Build sc[b][0..4] for (-Delta(S1_10) - Delta(Ch_10)) in {-2..+2} and run R10a Fwd Carry DP
    for (int ci = 0; ci < 5; ci++) W.F10[0][ci] = {0, 0};
    W.F10[0][2] = alive;
    for (int b = 0; b < 32; b++) {
      const U128 s1_m1 = W.s1_k[b][1] & alive;
      const U128 s1_z0 = (W.s1_k[b][0] | W.s1_k[b][3]) & alive;
      const U128 s1_p1 = W.s1_k[b][2] & alive;
      const U128 ch_m1 = W.ch_k[b][1] & alive;
      const U128 ch_z0 = (W.ch_k[b][0] | W.ch_k[b][3]) & alive;
      const U128 ch_p1 = W.ch_k[b][2] & alive;
      W.sc[b][0] = s1_m1 & ch_m1;
      W.sc[b][1] = (s1_m1 & ch_z0) | (s1_z0 & ch_m1);
      W.sc[b][2] = (s1_m1 & ch_p1) | (s1_z0 & ch_z0) | (s1_p1 & ch_m1);
      W.sc[b][3] = (s1_z0 & ch_p1) | (s1_p1 & ch_z0);
      W.sc[b][4] = s1_p1 & ch_p1;
      const uint8_t dme = DMASK_POS[msk[S.E10[b]]];
      W.dm_e10[b] = dme;
      if (b < 31) {
        U128 nF[5] = {};
        for (int ci = 0; ci < 5; ci++) {
          if (W.F10[b][ci].empty()) continue;
          for (int si = 0; si < 5; si++) {
            const U128 comb = W.F10[b][ci] & W.sc[b][si];
            if (comb.empty()) continue;
            const int base = ci + si; // (ci-2)+(si-2) = base - 4
            for (int e = 0; e < 3; e++) {
              if (!((dme >> e) & 1u)) continue;
              const int sum = base + e + 1; // ei = e+1 in {1,2,3}; need sum even in {2,4,6,8,10}
              if (sum & 1) continue;
              const int co = (sum - 2) >> 1;
              nF[co] |= comb;
            }
          }
        }
        for (int ci = 0; ci < 5; ci++) W.F10[b + 1][ci] = nF[ci];
      } else {
        // b == 31: -Delta(C_H[31]) == +1 (odd), so (ci-2)+(si-2)+(e-1)+1 even <=> (ci+si+e) even
        U128 ok31 = {0, 0};
        for (int ci = 0; ci < 5; ci++) {
          if (W.F10[31][ci].empty()) continue;
          for (int si = 0; si < 5; si++) {
            const U128 comb = W.F10[31][ci] & W.sc[31][si];
            if (comb.empty()) continue;
            const int par = (ci + si) & 1; // need e parity == par (since (ci+si+e) even)
            if (dme & (par ? 0x2u : 0x5u)) ok31 |= comb;
          }
        }
        alive &= ok31;
      }
    }
    if (alive.lo != prev_alive.lo || alive.hi != prev_alive.hi) {
      W.used_stages |= 1u;
      if (st_kills) st_kills->m9r10_r10a_kills++;
    }
    if (alive.empty()) { W.alive = alive; return true; }
  }

  // Stage 2 (bit 1): R10ab (+S1_10 +Ch_10 +C_H -A10 +S0_10 +Maj_10 == 0, E10-eliminated dA6==0!)
  if (S.has_r10ab && (stage_mask & 2u) && (stage_mask & 1u)) {
    const U128 prev_alive = alive;
    U128 C[11] = {};
    C[5] = alive;
    for (int b = 0; b < 32; b++) {
      uint64_t R = 1ULL << 10;
      R = dm_add(R, DMASK_POS[msk[S.C_H[b]]]);
      R = dm_add(R, DMASK_NEG[msk[S.A10[b]]]);
      R = dm_add(R, DMASK_POS[msk[S.S0_10[b]]]);
      R = dm_add(R, DMASK_POS[msk[S.Maj_10[b]]]);
      if (b < 31) {
        U128 nC[11] = {};
        for (int ci = 0; ci < 11; ci++) {
          if (C[ci].empty()) continue;
          for (int si = 0; si < 5; si++) {
            // +Delta(S1_10)+Delta(Ch_10) == -sc, so val = 2 - si (si=0 => +2, si=4 => -2)
            const U128 comb = C[ci] & W.sc[b][si];
            if (comb.empty()) continue;
            const int base = (ci - 5) + (2 - si);
            for (uint64_t m = R; m; m &= m - 1) {
              const int r = __builtin_ctzll(m) - 10;
              const int s = base + r;
              if (s & 1) continue;
              const int co = (s >> 1) + 5;
              if (co >= 0 && co <= 10) nC[co] |= comb;
            }
          }
        }
        for (int ci = 0; ci < 11; ci++) C[ci] = nC[ci];
      } else {
        U128 ok31 = {0, 0};
        for (int ci = 0; ci < 11; ci++) {
          if (C[ci].empty()) continue;
          for (int si = 0; si < 5; si++) {
            const U128 comb = C[ci] & W.sc[31][si];
            if (comb.empty()) continue;
            const int par = ((ci - 5) + (2 - si)) & 1;
            if (R & (par ? 0xAAAAAAAAAAAAAAAAULL : 0x5555555555555555ULL)) ok31 |= comb;
          }
        }
        alive &= ok31;
      }
    }
    if (alive.lo != prev_alive.lo || alive.hi != prev_alive.hi) {
      W.used_stages |= 3u;
      if (st_kills) st_kills->m9r10_r10ab_kills++;
    }
    if (alive.empty()) { W.alive = alive; return true; }
  }

  // Stage 3 (bit 2): Ma9 (+A9 +dE9_i -S0_9 -Flg31_maj9 == 0)
  if (S.has_ma9 && (stage_mask & 4u)) {
    const U128 prev_alive = alive;
    U128 C[7] = {};
    C[3] = alive;
    for (int b = 0; b < 32; b++) {
      uint64_t R = 1ULL << 10;
      R = dm_add(R, DMASK_POS[msk[S.A9[b]]]);
      R = dm_add(R, DMASK_NEG[msk[S.S0_9[b]]]);
      R = dm_add(R, DMASK_NEG[msk[S.Flg31_maj9[b]]]);
      if (b < 31) {
        U128 nC[7] = {};
        for (int ci = 0; ci < 7; ci++) {
          if (C[ci].empty()) continue;
          const U128 c0 = C[ci] & S.nd_bit[b];
          const U128 c1 = C[ci] & S.d_bit[b];
          for (uint64_t m = R; m; m &= m - 1) {
            const int r = __builtin_ctzll(m) - 10;
            const int s0 = (ci - 3) + r;
            if (!(s0 & 1) && c0.any()) {
              const int co = (s0 >> 1) + 3;
              if (co >= 0 && co <= 6) nC[co] |= c0;
            }
            const int s1 = s0 + 1;
            if (!(s1 & 1) && c1.any()) {
              const int co = (s1 >> 1) + 3;
              if (co >= 0 && co <= 6) nC[co] |= c1;
            }
          }
        }
        for (int ci = 0; ci < 7; ci++) C[ci] = nC[ci];
      } else {
        U128 ok31 = {0, 0};
        for (int ci = 0; ci < 7; ci++) {
          if (C[ci].empty()) continue;
          const U128 c0 = C[ci] & S.nd_bit[31];
          const U128 c1 = C[ci] & S.d_bit[31];
          const int p0 = (ci - 3) & 1;
          if (c0.any() && (R & (p0 ? 0xAAAAAAAAAAAAAAAAULL : 0x5555555555555555ULL))) ok31 |= c0;
          if (c1.any() && (R & (p0 ? 0x5555555555555555ULL : 0xAAAAAAAAAAAAAAAAULL))) ok31 |= c1;
        }
        alive &= ok31;
      }
    }
    if (alive.lo != prev_alive.lo || alive.hi != prev_alive.hi) {
      W.used_stages |= 4u;
      if (st_kills) st_kills->m9r10_ma9_kills++;
    }
    if (alive.empty()) { W.alive = alive; return true; }
  }

  // Stage 4 (bit 3): R13 (+E13 -A9 +dE9_i -S1_13 -Ch_13 == 0)
  if (S.has_r13 && (stage_mask & 8u)) {
    const U128 prev_alive = alive;
    U128 C[9] = {};
    C[4] = alive;
    for (int b = 0; b < 32; b++) {
      uint64_t R = 1ULL << 10;
      R = dm_add(R, DMASK_POS[msk[S.E13[b]]]);
      R = dm_add(R, DMASK_NEG[msk[S.A9[b]]]);
      R = dm_add(R, DMASK_NEG[msk[S.S1_13[b]]]);
      R = dm_add(R, DMASK_NEG[msk[S.Ch_13[b]]]);
      if (b < 31) {
        U128 nC[9] = {};
        for (int ci = 0; ci < 9; ci++) {
          if (C[ci].empty()) continue;
          const U128 c0 = C[ci] & S.nd_bit[b];
          const U128 c1 = C[ci] & S.d_bit[b];
          for (uint64_t m = R; m; m &= m - 1) {
            const int r = __builtin_ctzll(m) - 10;
            const int s0 = (ci - 4) + r;
            if (!(s0 & 1) && c0.any()) {
              const int co = (s0 >> 1) + 4;
              if (co >= 0 && co <= 8) nC[co] |= c0;
            }
            const int s1 = s0 + 1;
            if (!(s1 & 1) && c1.any()) {
              const int co = (s1 >> 1) + 4;
              if (co >= 0 && co <= 8) nC[co] |= c1;
            }
          }
        }
        for (int ci = 0; ci < 9; ci++) C[ci] = nC[ci];
      } else {
        U128 ok31 = {0, 0};
        for (int ci = 0; ci < 9; ci++) {
          if (C[ci].empty()) continue;
          const U128 c0 = C[ci] & S.nd_bit[31];
          const U128 c1 = C[ci] & S.d_bit[31];
          const int p0 = (ci - 4) & 1;
          if (c0.any() && (R & (p0 ? 0xAAAAAAAAAAAAAAAAULL : 0x5555555555555555ULL))) ok31 |= c0;
          if (c1.any() && (R & (p0 ? 0x5555555555555555ULL : 0xAAAAAAAAAAAAAAAAULL))) ok31 |= c1;
        }
        alive &= ok31;
      }
    }
    if (alive.lo != prev_alive.lo || alive.hi != prev_alive.hi) {
      W.used_stages |= 8u;
      if (st_kills) st_kills->m9r10_r13_kills++;
    }
    if (alive.empty()) { W.alive = alive; return true; }
  }

  // Backward pass of R10a (only needed when projecting onto E10/S1_10/Ch_10)
  if (need_bwd_proj && (stage_mask & 1u)) {
    for (int ci = 0; ci < 5; ci++) {
      U128 ok = {0, 0};
      const uint8_t dme = W.dm_e10[31];
      for (int si = 0; si < 5; si++) {
        const int par = (ci + si) & 1;
        if (dme & (par ? 0x2u : 0x5u)) ok |= W.sc[31][si] & alive;
      }
      W.B10[31][ci] = ok;
    }
    for (int b = 30; b >= 0; b--) {
      const uint8_t dme = W.dm_e10[b];
      for (int ci = 0; ci < 5; ci++) {
        U128 ok = {0, 0};
        for (int si = 0; si < 5; si++) {
          if (W.sc[b][si].empty()) continue;
          const int base = ci + si;
          for (int e = 0; e < 3; e++) {
            if (!((dme >> e) & 1u)) continue;
            const int sum = base + e + 1;
            if (sum & 1) continue;
            const int co = (sum - 2) >> 1;
            ok |= W.sc[b][si] & W.B10[b + 1][co];
          }
        }
        W.B10[b][ci] = ok & alive;
      }
    }
  }

  W.alive = alive;
  return true;
}

bool ShaProp::run_m9_r10() {
  if (!m9r10.dirty) return false;
  m9r10.dirty = false;
  const uint64_t t0 = ticks();
  stats.m9r10_evals++;

  const uint8_t full_mask = 1u | (m9r10.has_r10ab ? 2u : 0u) | (m9r10.has_ma9 ? 4u : 0u) | (m9r10.has_r13 ? 8u : 0u);
  M9R10Work W;
  if (!m9_eval_core(m9r10, mask.data(), full_mask, true, W, &stats)) {
    stats.m9r10_ticks += ticks() - t0;
    return false;
  }

  if (W.alive.empty()) {
    stats.m9r10_confl++;
    conflict_m9_r10(W.used_stages);
    stats.m9r10_ticks += ticks() - t0;
    return true;
  }

  const size_t before = pending.size();
  const Mask *msk = mask.data();
  const U128 alive = W.alive;

  // 1. Project alive onto Me9_cf 7 active bits
  Desc d_alive;
  d_alive.type = RD_M9_R10;
  d_alive.aux = W.used_stages;
  for (int idx = 0; idx < 7; idx++) {
    const int pb = m9r10.Me9_cf[M9_ACTIVE_BITS[idx]];
    const Mask cur = msk[pb];
    Mask nm = 0;
    if ((alive & m9r10.idx_zero[idx]).any()) nm |= (Mask) (cur & 0x1);
    if ((alive & m9r10.idx_one[idx]).any())  nm |= (Mask) (cur & 0x4);
    if (nm != cur) emit(pb, nm, d_alive);
  }

  // 2. Project alive onto E9[0..31]
  for (int b = 0; b < 32; b++) {
    const int pb = m9r10.E9[b];
    const Mask cur = msk[pb];
    Mask nm = 0;
    for (int k = 0; k < 4; k++)
      if ((W.e9_k[b][k] & alive).any()) nm |= (Mask) (1u << k);
    nm &= cur;
    if (nm != cur) emit(pb, nm, d_alive);
  }

  // 3. Project R10a Fwd/Bwd & alive onto E10[0..31], S1_10[0..31], Ch_10[0..31]
  Desc d_r10;
  d_r10.type = RD_M9_R10;
  d_r10.aux = (uint32_t) (W.used_stages | 1u);
  for (int b = 0; b < 32; b++) {
    const uint8_t dme = W.dm_e10[b];
    uint8_t ok_e = 0;
    U128 need_sc[5] = {};
    for (int ci = 0; ci < 5; ci++) {
      const U128 Fi = W.F10[b][ci] & alive;
      if (Fi.empty()) continue;
      for (int si = 0; si < 5; si++) {
        const U128 Fsc = Fi & W.sc[b][si];
        if (b < 31) {
          const int base = ci + si;
          for (int e = 0; e < 3; e++) {
            if (!((dme >> e) & 1u)) continue;
            const int sum = base + e + 1;
            if (sum & 1) continue;
            const int co = (sum - 2) >> 1;
            const U128 Bn = W.B10[b + 1][co] & alive;
            if ((Fsc & Bn).any()) ok_e |= (uint8_t) (1u << e);
            need_sc[si] |= Fi & Bn;
          }
        } else {
          const int par = (ci + si) & 1;
          for (int e = 0; e < 3; e++) {
            if (!((dme >> e) & 1u)) continue;
            if ((e & 1) != par) continue;
            if (Fsc.any()) ok_e |= (uint8_t) (1u << e);
            need_sc[si] |= Fi;
          }
        }
      }
    }
    if (ok_e != dme) {
      const int pb = m9r10.E10[b];
      const Mask nm = (Mask) (msk[pb] & MASK_OF_DM_POS[ok_e]);
      if (nm != msk[pb]) emit(pb, nm, d_r10);
    }
    // Tighten S1_10[b] and Ch_10[b]
    const U128 s1_m1 = W.s1_k[b][1] & alive;
    const U128 s1_z0 = (W.s1_k[b][0] | W.s1_k[b][3]) & alive;
    const U128 s1_p1 = W.s1_k[b][2] & alive;
    const U128 ch_m1 = W.ch_k[b][1] & alive;
    const U128 ch_z0 = (W.ch_k[b][0] | W.ch_k[b][3]) & alive;
    const U128 ch_p1 = W.ch_k[b][2] & alive;
    const U128 s1_ok_m1 = s1_m1 & ((ch_m1 & need_sc[0]) | (ch_z0 & need_sc[1]) | (ch_p1 & need_sc[2]));
    const U128 s1_ok_z0 = s1_z0 & ((ch_m1 & need_sc[1]) | (ch_z0 & need_sc[2]) | (ch_p1 & need_sc[3]));
    const U128 s1_ok_p1 = s1_p1 & ((ch_m1 & need_sc[2]) | (ch_z0 & need_sc[3]) | (ch_p1 & need_sc[4]));
    {
      const int pb = m9r10.S1_10[b];
      const Mask cur = msk[pb];
      Mask nm = 0;
      if ((W.s1_k[b][0] & s1_ok_z0).any()) nm |= 1;
      if ((W.s1_k[b][1] & s1_ok_m1).any()) nm |= 2;
      if ((W.s1_k[b][2] & s1_ok_p1).any()) nm |= 4;
      if ((W.s1_k[b][3] & s1_ok_z0).any()) nm |= 8;
      nm &= cur;
      if (nm != cur) emit(pb, nm, d_r10);
    }
    const U128 ch_ok_m1 = ch_m1 & ((s1_m1 & need_sc[0]) | (s1_z0 & need_sc[1]) | (s1_p1 & need_sc[2]));
    const U128 ch_ok_z0 = ch_z0 & ((s1_m1 & need_sc[1]) | (s1_z0 & need_sc[2]) | (s1_p1 & need_sc[3]));
    const U128 ch_ok_p1 = ch_p1 & ((s1_m1 & need_sc[2]) | (s1_z0 & need_sc[3]) | (s1_p1 & need_sc[4]));
    {
      const int pb = m9r10.Ch_10[b];
      const Mask cur = msk[pb];
      Mask nm = 0;
      if ((W.ch_k[b][0] & ch_ok_z0).any()) nm |= 1;
      if ((W.ch_k[b][1] & ch_ok_m1).any()) nm |= 2;
      if ((W.ch_k[b][2] & ch_ok_p1).any()) nm |= 4;
      if ((W.ch_k[b][3] & ch_ok_z0).any()) nm |= 8;
      nm &= cur;
      if (nm != cur) emit(pb, nm, d_r10);
    }
  }

  const size_t emitted = pending.size() - before;
  stats.m9r10_props += emitted;
  stats.m9r10_ticks += ticks() - t0;
  return emitted > 0;
}

void ShaProp::conflict_m9_r10(uint8_t stages) {
  const uint64_t t0 = ticks();
  explain_tl.clear();
  explain_m9_r10(0, stages, explain_tl);
  if (__builtin_expect(need_wf, 0)) wf_eng.on_conflict_lits(explain_tl, stats.wf);
  if (__builtin_expect(opt.sw.mode != SW_NONE, 0)) sw_eng.on_conflict_lits(explain_tl);
  if (__builtin_expect(opt.seismic.active(), 0)) seismic_eng.on_conflict_lits(explain_tl, true, stats.seismic);
  finish_conflict(explain_tl);
  stats.ticks_explain += ticks() - t0;
}

void ShaProp::explain_m9_r10(int target, uint8_t stages, std::vector<int> &true_lits) {
  const int tv = target < 0 ? -target : target;
  uint32_t bound = UINT32_MAX;
  int tpb = -1;
  Mask forbidden = M_ALL;
  if (target) {
    bound = reason_bound(val[tv], target > 0 ? 1 : -1, stamp[tv]);
    const int code = M.var_pb[tv];
    tpb = code >> 2;
    forbidden = ROLE_MASK[code & 3][target > 0 ? 0 : 1];
  }

  struct MCell { int pb; int var[3]; uint32_t st[3]; Mask rmask[3]; uint8_t cnt; uint8_t keep; uint8_t wgrp; };
  std::vector<MCell> cells;
  cells.reserve(512);
  auto add_pb = [&](int pb, uint8_t wgrp) {
    if (pb <= 0 || m9r10.jpb_idx[(size_t) pb] >= 0) return;
    m9r10.jpb_idx[(size_t) pb] = (int) cells.size();
    MCell c{};
    c.pb = pb;
    c.wgrp = wgrp;
    const PairBit &p = M.pb[(size_t) pb];
    const int vars[3] = {p.f, p.g, p.d};
    Mask cur = M.base[(size_t) pb];
    for (int r = 0; r < 3; r++) {
      const int v = vars[r];
      if (!v || v == tv || !val[v] || stamp[v] >= bound) continue;
      const Mask rm = ROLE_MASK[r][val[v] > 0];
      c.var[c.cnt] = v;
      c.st[c.cnt] = stamp[v];
      c.rmask[c.cnt] = rm;
      c.keep |= (uint8_t) (1u << c.cnt);
      c.cnt++;
      cur &= rm;
    }
    m9r10.jmask[(size_t) pb] = cur;
    cells.push_back(c);
  };
  auto add_word = [&](const WordPB &w, uint8_t wgrp) {
    for (int j = 0; j < 32; j++) add_pb(w[j], wgrp);
  };

  // Word groups: 0=constants/Me9(locked), 1=E9, 2=E10, 3=S1_10, 4=Ch_10, 5=E8, 6=E7,
  // 7=A10, 8=S0_10, 9=Maj_10, 10=A9, 11=S0_9, 12=Flg31_maj9, 13=E13, 14=S1_13, 15=Ch_13
  add_word(m9r10.C_DE9ADD, 0);
  add_word(m9r10.C_H, 0);
  add_word(m9r10.Me9_cf, 0);
  add_word(m9r10.E9, 1);
  if (stages & 1u) {
    add_word(m9r10.E10, 2); add_word(m9r10.S1_10, 3); add_word(m9r10.Ch_10, 4);
    add_word(m9r10.E8, 5); add_word(m9r10.E7, 6);
  }
  if ((stages & 2u) && m9r10.has_r10ab) {
    add_word(m9r10.A10, 7); add_word(m9r10.S0_10, 8); add_word(m9r10.Maj_10, 9);
  }
  if ((stages & 4u) && m9r10.has_ma9) {
    add_word(m9r10.A9, 10); add_word(m9r10.S0_9, 11); add_word(m9r10.Flg31_maj9, 12);
  }
  if ((stages & 8u) && m9r10.has_r13) {
    add_word(m9r10.E13, 13); add_word(m9r10.A9, 10); add_word(m9r10.S1_13, 14); add_word(m9r10.Ch_13, 15);
  }
  if (tpb > 0) add_pb(tpb, 0);

  M9R10Work W;
  auto holds = [&]() -> bool {
    stats.explain_filter_calls++;
    Mask saved = 0;
    if (tpb > 0) {
      saved = m9r10.jmask[(size_t) tpb];
      m9r10.jmask[(size_t) tpb] = (Mask) (saved & forbidden);
    }
    const bool ok = m9_eval_core(m9r10, m9r10.jmask.data(), stages, false, W, nullptr) && W.alive.empty();
    if (tpb > 0) m9r10.jmask[(size_t) tpb] = saved;
    return ok;
  };

  if (!holds()) {
    for (const MCell &c : cells) {
      m9r10.jpb_idx[(size_t) c.pb] = -1;
      m9r10.jmask[(size_t) c.pb] = M.base[(size_t) c.pb];
    }
    die("m9_r10 reason does not reproduce");
  }

  if (opt.minimize) {
    // Pass 1: Fast word-level block drop (strips irrelevant whole words in 1 eval each!)
    std::vector<uint8_t> saved_keep(cells.size());
    std::vector<Mask> saved_mask(cells.size());
    for (int wg = 15; wg >= 1; wg--) {
      bool any_in = false;
      for (size_t u = 0; u < cells.size(); u++) {
        if (cells[u].wgrp == wg && cells[u].keep) { any_in = true; break; }
      }
      if (!any_in) continue;
      for (size_t u = 0; u < cells.size(); u++) {
        if (cells[u].wgrp == wg) {
          saved_keep[u] = cells[u].keep;
          saved_mask[u] = m9r10.jmask[(size_t) cells[u].pb];
          cells[u].keep = 0;
          m9r10.jmask[(size_t) cells[u].pb] = M.base[(size_t) cells[u].pb];
        }
      }
      if (!holds()) {
        for (size_t u = 0; u < cells.size(); u++) {
          if (cells[u].wgrp == wg) {
            cells[u].keep = saved_keep[u];
            m9r10.jmask[(size_t) cells[u].pb] = saved_mask[u];
          }
        }
      }
    }

    // Pass 2: Fine-grained descending-stamp literal minimization (non-level-0 literals + active Me9 bits!)
    const uint32_t lvl0_lim = lim.empty() ? 0u : lim[0];
    std::vector<uint64_t> order;
    order.reserve(cells.size() * 2);
    for (size_t u = 0; u < cells.size(); u++) {
      if (!cells[u].keep) continue;
      for (int i = 0; i < cells[u].cnt; i++) {
        if (!((cells[u].keep >> i) & 1u)) continue;
        if (lvl0_lim > 0 && cells[u].st[i] <= lvl0_lim) continue; // skip level-0 literals for speed
        order.push_back(((uint64_t) cells[u].st[i] << 16) | ((uint64_t) u << 2) | (uint64_t) i);
      }
    }
    stats.reason_lits_before += order.size();
    std::sort(order.begin(), order.end(), std::greater<uint64_t>());
    for (uint64_t key : order) {
      const size_t u = (size_t) ((key >> 2) & 0x3FFFu);
      const int i = (int) (key & 3u);
      MCell &c = cells[u];
      const uint8_t bit = (uint8_t) (1u << i);
      const Mask old = m9r10.jmask[(size_t) c.pb];
      c.keep &= (uint8_t) ~bit;
      Mask nm = M.base[(size_t) c.pb];
      if (c.keep & 1) nm &= c.rmask[0];
      if (c.keep & 2) nm &= c.rmask[1];
      if (c.keep & 4) nm &= c.rmask[2];
      if (nm == old) continue;
      m9r10.jmask[(size_t) c.pb] = nm;
      if (!holds()) {
        c.keep |= bit;
        m9r10.jmask[(size_t) c.pb] = old;
      }
    }
  }

  for (const MCell &c : cells) {
    uint8_t km = c.keep;
    while (km) {
      const int i = __builtin_ctz((unsigned) km);
      km &= (uint8_t) (km - 1);
      const int v = c.var[i];
      true_lits.push_back(val[v] > 0 ? v : -v);
    }
    m9r10.jpb_idx[(size_t) c.pb] = -1;
    m9r10.jmask[(size_t) c.pb] = M.base[(size_t) c.pb];
  }
  if (!target && true_lits.empty() && trail_sz > 0) {
    const int v0 = trail_buf[0];
    true_lits.push_back(val[v0] > 0 ? v0 : -v0);
  }
}

// ---------------------------------------------------------------------------
// Smart E9L LSB-to-MSB + Me9_cf cb_decide (--m9-cb-decide)
// ---------------------------------------------------------------------------
void ShaProp::m9_decide_init() {
  m9dec.active = false;
  if (!M.is_quotient || M.q_words.empty()) return;
  auto it_e9 = M.q_words.find("E9");
  if (it_e9 == M.q_words.end()) return;
  const WordPB &E9 = it_e9->second;
  const size_t nv = val.size();
  auto add_var_if_valid = [&](std::vector<int> &dst, int v) {
    if (v > 0 && (size_t) v < nv && M.var_pb[(size_t) v] >= 0) dst.push_back(v);
  };
  m9dec.e9l_vars.clear();
  m9dec.me9_vars.clear();
  m9dec.watch_vars.clear();
  // Priority order: E9L[6..31] LSB-to-MSB (collapses carry uncertainty c_b in {0,1} at depth 6..12!),
  // followed by E9L[0..5] (feeds Ch_10[0..5] and S1_10[7..12,21..31]).
  for (int b = 6; b < 32; b++) {
    const PairBit &p = M.pb[(size_t) E9[b]];
    add_var_if_valid(m9dec.e9l_vars, p.f);
    add_var_if_valid(m9dec.watch_vars, p.f);
    add_var_if_valid(m9dec.watch_vars, p.g);
    add_var_if_valid(m9dec.watch_vars, p.d);
  }
  for (int b = 0; b < 6; b++) {
    const PairBit &p = M.pb[(size_t) E9[b]];
    add_var_if_valid(m9dec.e9l_vars, p.f);
    add_var_if_valid(m9dec.watch_vars, p.f);
  }
  auto it_me9 = M.q_words.find("Me9_cf");
  if (it_me9 != M.q_words.end()) {
    m9dec.has_me9 = true;
    const WordPB &Me9 = it_me9->second;
    for (int idx = 0; idx < 7; idx++) {
      const PairBit &p = M.pb[(size_t) Me9[M9_ACTIVE_BITS[idx]]];
      int mv = (p.g > 0 && (size_t) p.g < nv && M.var_pb[(size_t) p.g] >= 0) ? p.g : p.d;
      add_var_if_valid(m9dec.me9_vars, mv);
      add_var_if_valid(m9dec.watch_vars, mv);
    }
  }
  if (m9dec.e9l_vars.empty() && m9dec.me9_vars.empty()) return;
  m9dec.active = true;
  printf("c m9-cb-decide: ACTIVE (e9l_vars=%zu me9_vars=%zu watch_vars=%zu)\n",
         m9dec.e9l_vars.size(), m9dec.me9_vars.size(), m9dec.watch_vars.size());
}

int ShaProp::m9_decide() {
  if (!m9dec.active) return 0;
  const uint64_t t0 = ticks();
  if (__builtin_expect(!m9dec.root_captured, 0)) {
    m9dec.root_captured = true;
    m9dec.root_trail_sz = trail_sz;
  }
  if (stats.backtracks != m9dec.last_bt_seen) {
    m9dec.last_bt_seen = stats.backtracks;
    m9dec.burst_used = 0;
  }
  m9dec.call_counter++;

  // Bounded periodic release so CDCL is NEVER starved on other rounds:
  // Trigger A: E9 or Me9_cf is already partially active above level 0 -> immediately collapse
  //            E9L carry chain LSB-to-MSB (up to 28 decisions per backtrack epoch).
  // Trigger B: Periodic opening sweep at shallow depth (lim.size() <= 32 on 1 of every 4 epochs).
  bool e9_partial = false;
  const uint32_t rts = m9dec.root_trail_sz;
  for (int v : m9dec.watch_vars) {
    if (val[(size_t) v] != 0 && stamp[(size_t) v] > rts) { e9_partial = true; break; }
  }
  const bool periodic_open = (lim.size() <= 32u) && ((stats.backtracks & 3u) == 0u);
  if ((!e9_partial && !periodic_open) || m9dec.burst_used >= 28u) {
    stats.m9_cb_ticks += ticks() - t0;
    return 0;
  }

  // Decide E9L[6..31] LSB-to-MSB FIRST (keeping Me9_cf open so all 128 dE9 states run in
  // parallel inside m9_r10 with ZERO carry uncertainty!), then E9L[0..5], then unassigned Me9_cf.
  for (int v : m9dec.e9l_vars) {
    if (val[(size_t) v] == 0) {
      m9dec.burst_used++;
      stats.m9_cb_decisions++;
      stats.m9_cb_e9l_dec++;
      stats.m9_cb_ticks += ticks() - t0;
      return (dphase[(size_t) v] < 0) ? -v : v;
    }
  }
  for (int v : m9dec.me9_vars) {
    if (val[(size_t) v] == 0) {
      m9dec.burst_used++;
      stats.m9_cb_decisions++;
      stats.m9_cb_me9_dec++;
      stats.m9_cb_ticks += ticks() - t0;
      return (dphase[(size_t) v] < 0) ? -v : v;
    }
  }
  stats.m9_cb_ticks += ticks() - t0;
  return 0;
}

// ---------------------------------------------------------------------------
// Exact 1-Byte (8-State, max 5 live) dE10-Coupled Existential Step-12 Ch DFA
//   exists (E9L, E10L): Ch(E11R, E10L + dE10, E9L + dE9) - Ch(E11L, E10L, E9L) == t12 (mod 2^32)
//   State = (c10 << 2) | (c9 << 1) | b_eq, where b_eq = -c_eq in {0, 1}.
// ---------------------------------------------------------------------------
static uint8_t F1_LUT[32][256];
static uint8_t F1_SINGLE[32][8];
static uint8_t F1_BULK[16][4][4][4][8]; // [m11][d10s][d9s][t12s][st] -> next_mask (when m10=m9=mCh=0xF)
static bool f1_lut_ready = false;

static void f1_init_lut_once() {
  if (f1_lut_ready) return;
  for (int code = 0; code < 32; code++) {
    const int e11L = (code >> 0) & 1;
    const int e11R = (code >> 1) & 1;
    const int d10  = (code >> 2) & 1;
    const int d9   = (code >> 3) & 1;
    const int t12  = (code >> 4) & 1;
    for (int st = 0; st < 8; st++) {
      const int c10 = (st >> 2) & 1;
      const int c9  = (st >> 1) & 1;
      const int beq = (st >> 0) & 1;
      uint8_t out = 0;
      for (int e10L = 0; e10L < 2; e10L++) {
        const int s10 = e10L + d10 + c10;
        const int e10R = s10 & 1, nc10 = s10 >> 1;
        for (int e9L = 0; e9L < 2; e9L++) {
          const int s9 = e9L + d9 + c9;
          const int e9R = s9 & 1, nc9 = s9 >> 1;
          const int chL = e11L ? e10L : e9L;
          const int chR = e11R ? e10R : e9R;
          const int eq = chL + t12 + beq - chR;
          if ((eq & 1) == 0) {
            const int nbeq = eq >> 1;
            if (nbeq >= 0 && nbeq <= 1)
              out |= (uint8_t) (1u << ((nc10 << 2) | (nc9 << 1) | nbeq));
          }
        }
      }
      F1_SINGLE[code][st] = out;
    }
    for (int m = 0; m < 256; m++) {
      uint8_t res = 0;
      for (int st = 0; st < 8; st++)
        if ((m >> st) & 1) res |= F1_SINGLE[code][st];
      F1_LUT[code][m] = res;
    }
  }
  for (int m11 = 0; m11 < 16; m11++) {
    for (int d10s = 0; d10s < 4; d10s++) {
      for (int d9s = 0; d9s < 4; d9s++) {
        for (int t12s = 0; t12s < 4; t12s++) {
          for (int st = 0; st < 8; st++) {
            uint8_t acc = 0;
            for (int k11 = 0; k11 < 4; k11++) {
              if (!((m11 >> k11) & 1)) continue;
              for (int d10 = 0; d10 < 2; d10++) {
                if (!((d10s >> d10) & 1)) continue;
                for (int d9 = 0; d9 < 2; d9++) {
                  if (!((d9s >> d9) & 1)) continue;
                  for (int t12 = 0; t12 < 2; t12++) {
                    if (!((t12s >> t12) & 1)) continue;
                    acc |= F1_SINGLE[k11 | (d10 << 2) | (d9 << 3) | (t12 << 4)][st];
                  }
                }
              }
            }
            F1_BULK[m11][d10s][d9s][t12s][st] = acc;
          }
        }
      }
    }
  }
  f1_lut_ready = true;
}

static bool f1_model_has_qae12(const Model &M, const WordPB &A12, const WordPB &A8,
                               const WordPB &E12, const WordPB &S0_12, const WordPB &Maj_12) {
  for (const Adder &ad : M.adders) {
    if (!ad.virt || ad.kind != 'V' || ad.step != 12 || ad.n != 5 || ad.neg != 0x1C) continue;
    bool ok = true;
    for (int j = 0; j < 32; j++) {
      if (ad.op[0][j] != A12[j] || ad.op[1][j] != A8[j] || ad.op[2][j] != E12[j] ||
          ad.op[3][j] != S0_12[j] || ad.op[4][j] != Maj_12[j]) { ok = false; break; }
    }
    if (ok) return true;
  }
  return false;
}

void ShaProp::f1_r12_init() {
  f1r12.active = false;
  if (!M.is_quotient || M.q_words.empty()) return;
  auto get_w = [&](const char *nm, WordPB &out) -> bool {
    auto it = M.q_words.find(nm);
    if (it == M.q_words.end()) return false;
    out = it->second;
    return true;
  };
  if (!get_w("E11", f1r12.E11) || !get_w("E10", f1r12.E10) || !get_w("E9", f1r12.E9) ||
      !get_w("Ch_12", f1r12.Ch_12) || !get_w("E12", f1r12.E12) ||
      !get_w("S1_12", f1r12.S1_12) || !get_w("s1_W17", f1r12.s1_W17))
    return;

  // Strictly verify core Step-12 Ch and R12b (+E12 -S1_12 -Ch_12 +s1_W17 == 0) in Model!
  if (!m9_model_has_Ch(M, f1r12.Ch_12, f1r12.E11, f1r12.E10, f1r12.E9)) return;
  if (!m9_model_has_delta(M, {{f1r12.E12, false}, {f1r12.S1_12, true},
                              {f1r12.Ch_12, true}, {f1r12.s1_W17, false}}))
    return;

  // Optional strictly verified differential sources for dE10, dE9, and t12:
  if (get_w("A10", f1r12.A10) && get_w("S0_10", f1r12.S0_10) && get_w("Maj_10", f1r12.Maj_10) &&
      m9_model_has_delta(M, {{f1r12.E10, false}, {f1r12.A10, true},
                             {f1r12.S0_10, false}, {f1r12.Maj_10, false}}))
    f1r12.has_r10b = true;

  if (get_w("S1_10", f1r12.S1_10) && get_w("Ch_10", f1r12.Ch_10) && get_w("C_H", f1r12.C_H) &&
      m9_model_has_delta(M, {{f1r12.E10, false}, {f1r12.S1_10, true},
                             {f1r12.Ch_10, true}, {f1r12.C_H, true}}))
    f1r12.has_r10a = true;

  if (get_w("Me9_cf", f1r12.Me9_cf) && get_w("C_DE9ADD", f1r12.C_DE9ADD) &&
      m9_model_has_delta(M, {{f1r12.E9, false}, {f1r12.C_DE9ADD, false}, {f1r12.Me9_cf, true}}))
    f1r12.has_m9 = true;

  if (get_w("A9", f1r12.A9) && get_w("S0_9", f1r12.S0_9) && get_w("Flg31_maj9", f1r12.Flg31_maj9) &&
      m9_model_has_delta(M, {{f1r12.A9, false}, {f1r12.E9, true},
                             {f1r12.S0_9, true}, {f1r12.Flg31_maj9, true}}))
    f1r12.has_ma9 = true;

  if (get_w("A12", f1r12.A12) && get_w("A8", f1r12.A8) &&
      get_w("S0_12", f1r12.S0_12) && get_w("Maj_12", f1r12.Maj_12) &&
      (m9_model_has_delta(M, {{f1r12.A12, false}, {f1r12.A8, false}, {f1r12.S0_12, true},
                              {f1r12.Maj_12, true}, {f1r12.S1_12, true}, {f1r12.Ch_12, true},
                              {f1r12.s1_W17, false}}) ||
       f1_model_has_qae12(M, f1r12.A12, f1r12.A8, f1r12.E12, f1r12.S0_12, f1r12.Maj_12)))
    f1r12.has_r12ab = true;

  f1_init_lut_once();
  f1r12.pb_watch.assign(M.pb.size(), 0);
  auto watch_word = [&](const WordPB &w) {
    for (int j = 0; j < 32; j++)
      if (w[j] > 0 && (size_t) w[j] < f1r12.pb_watch.size()) f1r12.pb_watch[(size_t) w[j]] = 1;
  };
  watch_word(f1r12.E11); watch_word(f1r12.E10); watch_word(f1r12.E9); watch_word(f1r12.Ch_12);
  watch_word(f1r12.E12); watch_word(f1r12.S1_12); watch_word(f1r12.s1_W17);
  if (f1r12.has_r10b) { watch_word(f1r12.A10); watch_word(f1r12.S0_10); watch_word(f1r12.Maj_10); }
  if (f1r12.has_r10a) { watch_word(f1r12.S1_10); watch_word(f1r12.Ch_10); watch_word(f1r12.C_H); }
  if (f1r12.has_m9)   { watch_word(f1r12.Me9_cf); watch_word(f1r12.C_DE9ADD); }
  if (f1r12.has_ma9)  { watch_word(f1r12.A9); watch_word(f1r12.S0_9); watch_word(f1r12.Flg31_maj9); }
  if (f1r12.has_r12ab){ watch_word(f1r12.A12); watch_word(f1r12.A8); watch_word(f1r12.S0_12); watch_word(f1r12.Maj_12); }

  f1r12.jmask = M.base;
  f1r12.jpb_idx.assign(M.pb.size(), -1);
  f1r12.active = true;
  f1r12.dirty = true;
  printf("c f1-r12-dfa: 8-state Step-12 Ch DFA ACTIVE (r10b=%d r10a=%d m9=%d ma9=%d r12ab=%d conflict_only=%d)\n",
         f1r12.has_r10b ? 1 : 0, f1r12.has_r10a ? 1 : 0, f1r12.has_m9 ? 1 : 0,
         f1r12.has_ma9 ? 1 : 0, f1r12.has_r12ab ? 1 : 0, opt.f1_conflict_only ? 1 : 0);
}

static inline uint64_t f1_dm_add(uint64_t S, uint8_t dm) {
  return ((-(uint64_t) (dm & 1u) & (S >> 1))
        | (-(uint64_t) ((dm >> 1) & 1u) & S)
        | (-(uint64_t) ((dm >> 2) & 1u) & (S << 1)));
}

static inline uint32_t f1_compact_carry(uint64_t S) {
  uint64_t x = (S | (S >> 1)) & 0x5555555555555555ULL;
  x = (x | (x >> 1)) & 0x3333333333333333ULL;
  x = (x | (x >> 2)) & 0x0F0F0F0F0F0F0F0FULL;
  x = (x | (x >> 4)) & 0x00FF00FF00FF00FFULL;
  x = (x | (x >> 8)) & 0x0000FFFF0000FFFFULL;
  return (uint32_t) ((x | (x >> 16)) & 0xFFFFFFFFULL);
}

static void f1_diff_dp_intersect(const Mask * __restrict__ msk, int n,
                                 const WordPB * const *words, const uint8_t *pos_rl,
                                 uint8_t out_bits[32], bool &tightened) {
  uint32_t C = 1u << 8; // carry offset +8 (valid carries [-6, +5])
  for (int b = 0; b < 32; b++) {
    uint64_t S = (uint64_t) C << 8; // sum offset +16 (valid sums [-12, +11] -> bits 4..27)
    for (int k = 0; k < n; k++) {
      const Mask m = msk[(*words[k])[b]];
      const uint8_t dm = pos_rl[k] ? DMASK_NEG[m] : DMASK_POS[m];
      S = f1_dm_add(S, dm);
    }
    uint8_t allow = 0;
    if (S & 0x5555555555555555ULL) allow |= 1u;
    if (S & 0xAAAAAAAAAAAAAAAAULL) allow |= 2u;
    const uint8_t prev = out_bits[b];
    const uint8_t nw = (uint8_t) (prev & allow);
    if (nw != prev) { out_bits[b] = nw; tightened = true; }
    uint64_t S_keep = 0;
    if (nw & 1u) S_keep |= S & 0x5555555555555555ULL;
    if (nw & 2u) S_keep |= S & 0xAAAAAAAAAAAAAAAAULL;
    C = f1_compact_carry(S_keep);
    if (!C) {
      for (int b2 = b + 1; b2 < 32; b2++) {
        if (out_bits[b2] != 0) { out_bits[b2] = 0; tightened = true; }
      }
      return;
    }
  }
}

static inline uint8_t f1_step_general(uint8_t st, Mask m11, Mask m10, Mask m9, Mask mCh,
                                      uint8_t d10s, uint8_t d9s, uint8_t t12s) {
  if (!st || !m11 || !m10 || !m9 || !mCh || !d10s || !d9s || !t12s) return 0;
  // Ultra-fast 8 KB L1-LUT path (~2 ns/bit!) whenever m10/m9/mCh are open!
  if (m10 == 0xF && m9 == 0xF && mCh == 0xF) {
    if (((m11 & (m11 - 1)) == 0) && ((d10s & (d10s - 1)) == 0) &&
        ((d9s & (d9s - 1)) == 0) && ((t12s & (t12s - 1)) == 0)) {
      const int code = __builtin_ctz((unsigned) m11)
                     | ((d10s >> 1) << 2)
                     | ((d9s  >> 1) << 3)
                     | ((t12s >> 1) << 4);
      return F1_LUT[code][st];
    }
    const uint8_t *tbl = F1_BULK[m11][d10s][d9s][t12s];
    uint8_t out = 0;
    for (uint8_t sm = st; sm; sm &= (uint8_t) (sm - 1))
      out |= tbl[__builtin_ctz((unsigned) sm)];
    return out;
  }
  // Compact pre-filtered (e10L, e10R, nc10) & (e9L, e9R, nc9) lists per carry (<= 4 entries each!)
  uint8_t t10[2][4], t9[2][4];
  int n10[2] = {0, 0}, n9[2] = {0, 0};
  for (int c = 0; c < 2; c++) {
    uint8_t seen10 = 0, seen9 = 0;
    for (int d = 0; d < 2; d++) {
      if ((d10s >> d) & 1u) {
        for (int eL = 0; eL < 2; eL++) {
          const int s = eL + d + c, eR = s & 1, nc = s >> 1;
          if ((m10 >> (eL | (eR << 1))) & 1u) {
            const uint8_t code = (uint8_t) (eL | (eR << 1) | (nc << 2));
            if (!((seen10 >> code) & 1u)) { seen10 |= (uint8_t) (1u << code); t10[c][n10[c]++] = code; }
          }
        }
      }
      if ((d9s >> d) & 1u) {
        for (int eL = 0; eL < 2; eL++) {
          const int s = eL + d + c, eR = s & 1, nc = s >> 1;
          if ((m9 >> (eL | (eR << 1))) & 1u) {
            const uint8_t code = (uint8_t) (eL | (eR << 1) | (nc << 2));
            if (!((seen9 >> code) & 1u)) { seen9 |= (uint8_t) (1u << code); t9[c][n9[c]++] = code; }
          }
        }
      }
    }
  }
  uint8_t out = 0;
  for (uint8_t sm = st; sm; sm &= (uint8_t) (sm - 1)) {
    const int s = __builtin_ctz((unsigned) sm);
    const int c10 = (s >> 2) & 1, c9 = (s >> 1) & 1, beq = s & 1;
    const int k10n = n10[c10], k9n = n9[c9];
    if (!k10n || !k9n) continue;
    for (uint8_t m11c = m11; m11c; m11c &= (uint8_t) (m11c - 1)) {
      const int k11 = __builtin_ctz((unsigned) m11c);
      const int e11L = k11 & 1, e11R = (k11 >> 1) & 1;
      for (int i = 0; i < k10n; i++) {
        const uint8_t u10 = t10[c10][i];
        const int e10L = u10 & 1, e10R = (u10 >> 1) & 1, nc10 = u10 >> 2;
        for (int j = 0; j < k9n; j++) {
          const uint8_t u9 = t9[c9][j];
          const int e9L = u9 & 1, e9R = (u9 >> 1) & 1, nc9 = u9 >> 2;
          const int chL = e11L ? e10L : e9L;
          const int chR = e11R ? e10R : e9R;
          if (!((mCh >> (chL | (chR << 1))) & 1u)) continue;
          const int base_eq = chL + beq - chR;
          if ((t12s & 1u) && ((base_eq & 1) == 0))
            out |= (uint8_t) (1u << ((nc10 << 2) | (nc9 << 1) | (base_eq >> 1)));
          if ((t12s & 2u) && (((base_eq + 1) & 1) == 0))
            out |= (uint8_t) (1u << ((nc10 << 2) | (nc9 << 1) | ((base_eq + 1) >> 1)));
        }
      }
    }
  }
  return out;
}

struct F1Work {
  uint8_t F[33]{};
  uint8_t d10s[32]{};
  uint8_t d9s[32]{};
  uint8_t t12s[32]{};
  uint8_t used_src = 0;
};

static bool f1_eval_core(const ShaProp::F1R12State &S, const Mask * __restrict__ msk,
                         uint8_t src_mask, F1Work &W) {
  for (int b = 0; b < 32; b++) { W.d10s[b] = 3; W.d9s[b] = 3; W.t12s[b] = 3; }
  W.used_src = 0;

  // Core R12b: t12 = +dE12 - dS1_12 + d(s1_W17)
  {
    const WordPB *ws[3] = {&S.E12, &S.S1_12, &S.s1_W17};
    const uint8_t pr[3] = {1, 0, 1};
    bool t = false;
    f1_diff_dp_intersect(msk, 3, ws, pr, W.t12s, t);
  }
  // Optional R12ab: t12 = +dA12 + dA8 - dS0_12 - dMaj_12 - dS1_12 + d(s1_W17)
  if (S.has_r12ab && (src_mask & 16u)) {
    const WordPB *ws[6] = {&S.A12, &S.A8, &S.S0_12, &S.Maj_12, &S.S1_12, &S.s1_W17};
    const uint8_t pr[6] = {1, 1, 0, 0, 0, 1};
    bool t = false;
    f1_diff_dp_intersect(msk, 6, ws, pr, W.t12s, t);
    if (t) W.used_src |= 16u;
  }
  // Direct E10 / R10b / R10a -> dE10
  {
    const WordPB *ws[1] = {&S.E10};
    const uint8_t pr[1] = {1};
    bool t = false;
    f1_diff_dp_intersect(msk, 1, ws, pr, W.d10s, t);
  }
  if (S.has_r10b && (src_mask & 1u)) {
    const WordPB *ws[3] = {&S.A10, &S.S0_10, &S.Maj_10};
    const uint8_t pr[3] = {1, 0, 0};
    bool t = false;
    f1_diff_dp_intersect(msk, 3, ws, pr, W.d10s, t);
    if (t) W.used_src |= 1u;
  }
  if (S.has_r10a && (src_mask & 2u)) {
    const WordPB *ws[3] = {&S.S1_10, &S.Ch_10, &S.C_H};
    const uint8_t pr[3] = {1, 1, 1};
    bool t = false;
    f1_diff_dp_intersect(msk, 3, ws, pr, W.d10s, t);
    if (t) W.used_src |= 2u;
  }
  // Direct E9 / M9 / Ma9 -> dE9
  {
    const WordPB *ws[1] = {&S.E9};
    const uint8_t pr[1] = {1};
    bool t = false;
    f1_diff_dp_intersect(msk, 1, ws, pr, W.d9s, t);
  }
  if (S.has_m9 && (src_mask & 4u)) {
    const WordPB *ws[2] = {&S.Me9_cf, &S.C_DE9ADD};
    const uint8_t pr[2] = {1, 0};
    bool t = false;
    f1_diff_dp_intersect(msk, 2, ws, pr, W.d9s, t);
    if (t) W.used_src |= 4u;
  }
  if (S.has_ma9 && (src_mask & 8u)) {
    const WordPB *ws[3] = {&S.A9, &S.S0_9, &S.Flg31_maj9};
    const uint8_t pr[3] = {1, 0, 0};
    bool t = false;
    f1_diff_dp_intersect(msk, 3, ws, pr, W.d9s, t);
    if (t) W.used_src |= 8u;
  }

  // Forward 1-byte (8-state) Step-12 existential Ch DFA
  W.F[0] = 0x01;
  for (int b = 0; b < 32; b++) {
    const uint8_t nx = f1_step_general(W.F[b], msk[S.E11[b]], msk[S.E10[b]], msk[S.E9[b]],
                                       msk[S.Ch_12[b]], W.d10s[b], W.d9s[b], W.t12s[b]);
    W.F[b + 1] = nx;
    if (!nx) { W.F[32] = 0; return false; }
  }
  return W.F[32] != 0;
}

bool ShaProp::run_f1_r12() {
  if (!f1r12.dirty) return false;
  f1r12.dirty = false;
  const uint64_t t0 = ticks();
  stats.f1_evals++;

  const uint8_t full_src = (f1r12.has_r10b ? 1u : 0u) | (f1r12.has_r10a ? 2u : 0u)
                         | (f1r12.has_m9 ? 4u : 0u)   | (f1r12.has_ma9 ? 8u : 0u)
                         | (f1r12.has_r12ab ? 16u : 0u);
  F1Work W;
  if (!f1_eval_core(f1r12, mask.data(), full_src, W)) {
    stats.f1_confl++;
    conflict_f1_r12(W.used_src);
    stats.f1_ticks += ticks() - t0;
    return true;
  }

  if (opt.f1_conflict_only) {
    stats.f1_ticks += ticks() - t0;
    return false;
  }

  // Backward 8-state pass -> exact unit propagation onto E11, E10, E9, Ch_12
  const Mask *msk = mask.data();
  uint8_t B[33];
  B[32] = 0xFF;
  for (int b = 31; b >= 0; b--) {
    const Mask m11 = msk[f1r12.E11[b]], m10 = msk[f1r12.E10[b]],
               m9 = msk[f1r12.E9[b]], mCh = msk[f1r12.Ch_12[b]];
    if (B[b + 1] == 0xFF && W.t12s[b] == 3 && W.d10s[b] == 3 && W.d9s[b] == 3 &&
        m10 == 0xF && m9 == 0xF && mCh == 0xF) {
      B[b] = W.F[b];
      continue;
    }
    uint8_t curB = 0;
    for (uint8_t sm = W.F[b]; sm; sm &= (uint8_t) (sm - 1)) {
      const int s = __builtin_ctz((unsigned) sm);
      const uint8_t nx = f1_step_general((uint8_t) (1u << s), m11, m10, m9, mCh,
                                         W.d10s[b], W.d9s[b], W.t12s[b]);
      if (nx & B[b + 1]) curB |= (uint8_t) (1u << s);
    }
    B[b] = curB;
  }

  const size_t before = pending.size();
  Desc d_f1;
  d_f1.type = RD_F1_R12;
  d_f1.aux = W.used_src;
  for (int b = 0; b < 32; b++) {
    const uint8_t bn = B[b + 1];
    const Mask m11 = msk[f1r12.E11[b]], m10 = msk[f1r12.E10[b]],
               m9 = msk[f1r12.E9[b]], mCh = msk[f1r12.Ch_12[b]];
    if (bn == 0xFF && W.t12s[b] == 3 && W.d10s[b] == 3 && W.d9s[b] == 3 &&
        m10 == 0xF && m9 == 0xF && mCh == 0xF) continue;
    const uint8_t fb = (uint8_t) (W.F[b] & B[b]);
    if (m11 & (m11 - 1)) {
      Mask nm = 0;
      for (uint8_t mc = m11; mc; mc &= (uint8_t) (mc - 1)) {
        const Mask bit = (Mask) (mc & (Mask) -mc);
        if (f1_step_general(fb, bit, m10, m9, mCh, W.d10s[b], W.d9s[b], W.t12s[b]) & bn) nm |= bit;
      }
      if (nm != m11) emit(f1r12.E11[b], nm, d_f1);
    }
    if (m10 & (m10 - 1)) {
      Mask nm = 0;
      for (uint8_t mc = m10; mc; mc &= (uint8_t) (mc - 1)) {
        const Mask bit = (Mask) (mc & (Mask) -mc);
        if (f1_step_general(fb, m11, bit, m9, mCh, W.d10s[b], W.d9s[b], W.t12s[b]) & bn) nm |= bit;
      }
      if (nm != m10) emit(f1r12.E10[b], nm, d_f1);
    }
    if (m9 & (m9 - 1)) {
      Mask nm = 0;
      for (uint8_t mc = m9; mc; mc &= (uint8_t) (mc - 1)) {
        const Mask bit = (Mask) (mc & (Mask) -mc);
        if (f1_step_general(fb, m11, m10, bit, mCh, W.d10s[b], W.d9s[b], W.t12s[b]) & bn) nm |= bit;
      }
      if (nm != m9) emit(f1r12.E9[b], nm, d_f1);
    }
    if (mCh & (mCh - 1)) {
      Mask nm = 0;
      for (uint8_t mc = mCh; mc; mc &= (uint8_t) (mc - 1)) {
        const Mask bit = (Mask) (mc & (Mask) -mc);
        if (f1_step_general(fb, m11, m10, m9, bit, W.d10s[b], W.d9s[b], W.t12s[b]) & bn) nm |= bit;
      }
      if (nm != mCh) emit(f1r12.Ch_12[b], nm, d_f1);
    }
  }

  const size_t emitted = pending.size() - before;
  stats.f1_props += emitted;
  stats.f1_ticks += ticks() - t0;
  return emitted > 0;
}

void ShaProp::conflict_f1_r12(uint8_t used_src) {
  const uint64_t t0 = ticks();
  explain_tl.clear();
  explain_f1_r12(0, used_src, explain_tl);
  if (__builtin_expect(need_wf, 0)) wf_eng.on_conflict_lits(explain_tl, stats.wf);
  if (__builtin_expect(opt.sw.mode != SW_NONE, 0)) sw_eng.on_conflict_lits(explain_tl);
  if (__builtin_expect(opt.seismic.active(), 0)) seismic_eng.on_conflict_lits(explain_tl, true, stats.seismic);
  finish_conflict(explain_tl);
  stats.ticks_explain += ticks() - t0;
}

void ShaProp::explain_f1_r12(int target, uint8_t used_src, std::vector<int> &true_lits) {
  const int tv = target < 0 ? -target : target;
  uint32_t bound = UINT32_MAX;
  int tpb = -1;
  Mask forbidden = M_ALL;
  if (target) {
    bound = reason_bound(val[tv], target > 0 ? 1 : -1, stamp[tv]);
    const int code = M.var_pb[tv];
    tpb = code >> 2;
    forbidden = ROLE_MASK[code & 3][target > 0 ? 0 : 1];
  }

  struct FCell { int pb; int var[3]; uint32_t st[3]; Mask rmask[3]; uint8_t cnt; uint8_t keep; uint8_t wgrp; };
  std::vector<FCell> cells;
  cells.reserve(640);
  auto add_pb = [&](int pb, uint8_t wgrp) {
    if (pb <= 0 || f1r12.jpb_idx[(size_t) pb] >= 0) return;
    f1r12.jpb_idx[(size_t) pb] = (int) cells.size();
    FCell c{};
    c.pb = pb;
    c.wgrp = wgrp;
    const PairBit &p = M.pb[(size_t) pb];
    const int vars[3] = {p.f, p.g, p.d};
    Mask cur = M.base[(size_t) pb];
    for (int r = 0; r < 3; r++) {
      const int v = vars[r];
      if (!v || v == tv || !val[v] || stamp[v] >= bound) continue;
      const Mask rm = ROLE_MASK[r][val[v] > 0];
      c.var[c.cnt] = v;
      c.st[c.cnt] = stamp[v];
      c.rmask[c.cnt] = rm;
      c.keep |= (uint8_t) (1u << c.cnt);
      c.cnt++;
      cur &= rm;
    }
    f1r12.jmask[(size_t) pb] = cur;
    cells.push_back(c);
  };
  auto add_word = [&](const WordPB &w, uint8_t wgrp) {
    for (int j = 0; j < 32; j++) add_pb(w[j], wgrp);
  };

  add_word(f1r12.E11, 1); add_word(f1r12.E10, 2); add_word(f1r12.E9, 3); add_word(f1r12.Ch_12, 4);
  add_word(f1r12.E12, 5); add_word(f1r12.S1_12, 6); add_word(f1r12.s1_W17, 7);
  if ((used_src & 1u) && f1r12.has_r10b) {
    add_word(f1r12.A10, 8); add_word(f1r12.S0_10, 9); add_word(f1r12.Maj_10, 10);
  }
  if ((used_src & 2u) && f1r12.has_r10a) {
    add_word(f1r12.S1_10, 11); add_word(f1r12.Ch_10, 12); add_word(f1r12.C_H, 13);
  }
  if ((used_src & 4u) && f1r12.has_m9) {
    add_word(f1r12.Me9_cf, 14); add_word(f1r12.C_DE9ADD, 15);
  }
  if ((used_src & 8u) && f1r12.has_ma9) {
    add_word(f1r12.A9, 16); add_word(f1r12.S0_9, 17); add_word(f1r12.Flg31_maj9, 18);
  }
  if ((used_src & 16u) && f1r12.has_r12ab) {
    add_word(f1r12.A12, 19); add_word(f1r12.A8, 20); add_word(f1r12.S0_12, 21); add_word(f1r12.Maj_12, 22);
  }
  if (tpb > 0) add_pb(tpb, 0);

  F1Work W;
  auto holds = [&]() -> bool {
    stats.explain_filter_calls++;
    Mask saved = 0;
    if (tpb > 0) {
      saved = f1r12.jmask[(size_t) tpb];
      f1r12.jmask[(size_t) tpb] = (Mask) (saved & forbidden);
    }
    const bool ok = !f1_eval_core(f1r12, f1r12.jmask.data(), used_src, W);
    if (tpb > 0) f1r12.jmask[(size_t) tpb] = saved;
    return ok;
  };

  if (!holds()) {
    for (const FCell &c : cells) {
      f1r12.jpb_idx[(size_t) c.pb] = -1;
      f1r12.jmask[(size_t) c.pb] = M.base[(size_t) c.pb];
    }
    die("f1_r12 reason does not reproduce");
  }

  if (opt.minimize) {
    std::vector<uint8_t> saved_keep(cells.size());
    std::vector<Mask> saved_mask(cells.size());
    for (int wg = 22; wg >= 1; wg--) {
      bool any_in = false;
      for (size_t u = 0; u < cells.size(); u++) {
        if (cells[u].wgrp == wg && cells[u].keep) { any_in = true; break; }
      }
      if (!any_in) continue;
      for (size_t u = 0; u < cells.size(); u++) {
        if (cells[u].wgrp == wg) {
          saved_keep[u] = cells[u].keep;
          saved_mask[u] = f1r12.jmask[(size_t) cells[u].pb];
          cells[u].keep = 0;
          f1r12.jmask[(size_t) cells[u].pb] = M.base[(size_t) cells[u].pb];
        }
      }
      if (!holds()) {
        for (size_t u = 0; u < cells.size(); u++) {
          if (cells[u].wgrp == wg) {
            cells[u].keep = saved_keep[u];
            f1r12.jmask[(size_t) cells[u].pb] = saved_mask[u];
          }
        }
      }
    }

    const uint32_t lvl0_lim = lim.empty() ? 0u : lim[0];
    std::vector<uint64_t> order;
    order.reserve(cells.size() * 2);
    for (size_t u = 0; u < cells.size(); u++) {
      if (!cells[u].keep) continue;
      for (int i = 0; i < cells[u].cnt; i++) {
        if (!((cells[u].keep >> i) & 1u)) continue;
        if (lvl0_lim > 0 && cells[u].st[i] <= lvl0_lim) continue;
        order.push_back(((uint64_t) cells[u].st[i] << 16) | ((uint64_t) u << 2) | (uint64_t) i);
      }
    }
    stats.reason_lits_before += order.size();
    std::sort(order.begin(), order.end(), std::greater<uint64_t>());
    for (uint64_t key : order) {
      const size_t u = (size_t) ((key >> 2) & 0x3FFFu);
      const int i = (int) (key & 3u);
      FCell &c = cells[u];
      const uint8_t bit = (uint8_t) (1u << i);
      const Mask old = f1r12.jmask[(size_t) c.pb];
      c.keep &= (uint8_t) ~bit;
      Mask nm = M.base[(size_t) c.pb];
      if (c.keep & 1) nm &= c.rmask[0];
      if (c.keep & 2) nm &= c.rmask[1];
      if (c.keep & 4) nm &= c.rmask[2];
      if (nm == old) continue;
      f1r12.jmask[(size_t) c.pb] = nm;
      if (!holds()) {
        c.keep |= bit;
        f1r12.jmask[(size_t) c.pb] = old;
      }
    }
  }

  for (const FCell &c : cells) {
    uint8_t km = c.keep;
    while (km) {
      const int i = __builtin_ctz((unsigned) km);
      km &= (uint8_t) (km - 1);
      const int v = c.var[i];
      true_lits.push_back(val[v] > 0 ? v : -v);
    }
    f1r12.jpb_idx[(size_t) c.pb] = -1;
    f1r12.jmask[(size_t) c.pb] = M.base[(size_t) c.pb];
  }
  if (!target && true_lits.empty() && trail_sz > 0) {
    const int v0 = trail_buf[0];
    true_lits.push_back(val[v0] > 0 ? v0 : -v0);
  }
}

// ---------------------------------------------------------------------------
// Exact 336-State Coupled dW19 + s0(W12) + dW27 (ds0(W12) == ds1(W16)) Propagator
// ---------------------------------------------------------------------------
static constexpr uint32_t DW27_X16 = 0x14044AA8u;
static constexpr uint32_t DW27_X17 = 0x00205000u;
static constexpr int DW27_ACT17[3] = {12, 14, 21};

static inline uint32_t dw27_rotr(uint32_t x, unsigned r) {
  return (x >> r) | (x << (32u - r));
}
static inline uint32_t dw27_s0(uint32_t x) {
  return dw27_rotr(x, 7u) ^ dw27_rotr(x, 18u) ^ (x >> 3u);
}

static bool dw27_model_has_s0(const Model &M, const WordPB &outw, const WordPB &inw) {
  for (int j = 0; j < 32; j++) {
    const int a = inw[(j + 7) & 31];
    const int b = inw[(j + 18) & 31];
    const int c = (j < 29) ? inw[j + 3] : 0;
    const int o = outw[j];
    bool found = false;
    for (const Fn3Col &col : M.cols) {
      if (col.fn != FN_XOR3 || col.out != o) continue;
      const int x = col.in[0], y = col.in[1], z = col.in[2];
      if ((x == a && ((y == b && z == c) || (y == c && z == b))) ||
          (x == b && ((y == a && z == c) || (y == c && z == a))) ||
          (x == c && ((y == a && z == b) || (y == b && z == a)))) {
        found = true;
        break;
      }
    }
    if (!found) return false;
  }
  return true;
}

static void dw27_enum_x_dfs(uint32_t d, int b, int c, uint32_t cur_x, std::vector<uint32_t> &out) {
  if (b == 32) {
    out.push_back(cur_x);
    return;
  }
  const int db = (int) ((d >> b) & 1u);
  uint8_t seen = 0;
  for (int lb = 0; lb < 2; lb++) {
    const int s = lb + db + c;
    const int rb = s & 1;
    const int nc = s >> 1;
    const int xb = lb ^ rb;
    const uint8_t key = (uint8_t) (xb | (nc << 1));
    if ((seen >> key) & 1u) continue;
    seen |= (uint8_t) (1u << key);
    dw27_enum_x_dfs(d, b + 1, nc, cur_x | ((uint32_t) xb << b), out);
  }
}

static bool dw27_s0x_feasible(uint32_t s0x) {
  uint8_t C = 0x2u; // bit 0: c=-1, bit 1: c=0, bit 2: c=+1
  for (int b = 0; b < 32; b++) {
    const bool has_u = ((s0x >> b) & 1u) != 0;
    const bool has_v = ((DW27_X16 >> b) & 1u) != 0;
    uint8_t nC = 0;
    for (int ci = 0; ci < 3; ci++) {
      if (!((C >> ci) & 1u)) continue;
      const int c = ci - 1;
      for (int ui = 0; ui < (has_u ? 2 : 1); ui++) {
        const int lv = has_u ? (ui ? 1 : -1) : 0;
        for (int vi = 0; vi < (has_v ? 2 : 1); vi++) {
          const int rv = has_v ? (vi ? 1 : -1) : 0;
          const int s = c + lv - rv;
          if ((s & 1) == 0) {
            const int co = (s >> 1) + 1;
            if (co >= 0 && co <= 2) nC |= (uint8_t) (1u << co);
          }
        }
      }
    }
    C = nC;
    if (!C) return false;
  }
  return C != 0;
}

static bool dw27_w12_fix(uint32_t d, uint32_t x, uint32_t &fmask, uint32_t &fval) {
  const uint32_t c = x ^ d;
  if (c & 1u) return false;
  fmask = 0;
  fval = 0;
  for (int b = 0; b < 31; b++) {
    const uint32_t cb = (c >> b) & 1u;
    const uint32_t db = (d >> b) & 1u;
    const uint32_t cn = (c >> (b + 1)) & 1u;
    if (db == cb) {
      if (cn != db) return false;
    } else {
      fmask |= (1u << b);
      if (cn) fval |= (1u << b);
    }
  }
  return true;
}

void ShaProp::dw27_init() {
  dw27.active = false;
  if (!M.is_quotient || M.q_words.empty()) return;
  auto get_w = [&](const char *nm, WordPB &out) -> bool {
    auto it = M.q_words.find(nm);
    if (it == M.q_words.end()) return false;
    out = it->second;
    return true;
  };
  if (!get_w("W12", dw27.W12) || !get_w("s0_W12", dw27.s0_W12) ||
      !get_w("s1_W16", dw27.s1_W16) || !get_w("s1_W17", dw27.s1_W17))
    return;

  // Strictly verify dW19 (+W12 +s1_W17 == 0), dW27 (+s0_W12 -s1_W16 == 0), and s0_W12 == s0(W12) in Model!
  if (!m9_model_has_delta(M, {{dw27.W12, false}, {dw27.s1_W17, false}})) return;
  if (!m9_model_has_delta(M, {{dw27.s0_W12, false}, {dw27.s1_W16, true}})) return;
  if (!dw27_model_has_s0(M, dw27.s0_W12, dw27.W12)) return;

  // Build exact valid (m17, xW12) state table (336 states)
  dw27.all_mask = {};
  for (int i = 0; i < 3; i++) { dw27.s17_bit[i][0] = {}; dw27.s17_bit[i][1] = {}; }
  for (int b = 0; b < 32; b++) {
    for (int k = 0; k < 4; k++) dw27.w12_ok[b][k] = {};
    dw27.s0x_one[b] = {};
    dw27.s0x_zero[b] = {};
  }

  int ns = 0;
  std::vector<uint32_t> xs;
  xs.reserve(300);
  for (int m17 = 0; m17 < 8; m17++) {
    const int b12 = (m17 >> 0) & 1;
    const int b14 = (m17 >> 1) & 1;
    const int b21 = (m17 >> 2) & 1;
    const uint32_t ds17 = (b12 ? -(1u << 12) : (1u << 12))
                        + (b14 ? -(1u << 14) : (1u << 14))
                        + (b21 ? -(1u << 21) : (1u << 21));
    const uint32_t dw12 = 0u - ds17;
    xs.clear();
    dw27_enum_x_dfs(dw12, 0, 0, 0u, xs);
    std::sort(xs.begin(), xs.end());
    xs.erase(std::unique(xs.begin(), xs.end()), xs.end());
    for (uint32_t x : xs) {
      const uint32_t s0x = dw27_s0(x);
      if (!dw27_s0x_feasible(s0x)) continue;
      uint32_t fmask = 0, fval = 0;
      if (!dw27_w12_fix(dw12, x, fmask, fval)) continue;
      if (ns >= 384) die("dw27 state overflow (>384)");
      dw27.all_mask.set_bit(ns);
      dw27.s17_bit[0][b12].set_bit(ns);
      dw27.s17_bit[1][b14].set_bit(ns);
      dw27.s17_bit[2][b21].set_bit(ns);
      for (int b = 0; b < 32; b++) {
        const uint32_t xb = (x >> b) & 1u;
        if ((fmask >> b) & 1u) {
          const uint32_t lb = (fval >> b) & 1u;
          const uint32_t rb = lb ^ xb;
          dw27.w12_ok[b][lb | (rb << 1)].set_bit(ns);
        } else if (xb == 0u) {
          dw27.w12_ok[b][0].set_bit(ns);
          dw27.w12_ok[b][3].set_bit(ns);
        } else {
          dw27.w12_ok[b][1].set_bit(ns);
          dw27.w12_ok[b][2].set_bit(ns);
        }
        if ((s0x >> b) & 1u) dw27.s0x_one[b].set_bit(ns);
        else dw27.s0x_zero[b].set_bit(ns);
      }
      ns++;
    }
  }
  dw27.n_states = ns;
  dw27.pb_watch.assign(M.pb.size(), 0);
  auto watch_word = [&](const WordPB &w) {
    for (int j = 0; j < 32; j++)
      if (w[j] > 0 && (size_t) w[j] < dw27.pb_watch.size()) dw27.pb_watch[(size_t) w[j]] = 1;
  };
  watch_word(dw27.W12);
  watch_word(dw27.s0_W12);
  watch_word(dw27.s1_W16);
  watch_word(dw27.s1_W17);

  dw27.jmask = M.base;
  dw27.jpb_idx.assign(M.pb.size(), -1);
  dw27.active = true;
  dw27.dirty = true;
  printf("c dw27-prop: exact %d-state dW19+s0(W12)+dW27 coupled propagator ACTIVE (conflict_only=%d)\n",
         dw27.n_states, opt.dw27_conflict_only ? 1 : 0);
}

struct DW27Work {
  bool gate_ok = false;
  bool sat = true;
  Mask nmW12[32]{};
  Mask nmS0[32]{};
  Mask nm16[32]{};
  Mask nm17[32]{};
};

static inline void dw27_xor2(const ShaProp::U384 &u0, const ShaProp::U384 &u1,
                             const ShaProp::U384 &v0, const ShaProp::U384 &v1,
                             ShaProp::U384 &o0, ShaProp::U384 &o1) {
  o0 = (u0 & v0) | (u1 & v1);
  o1 = (u0 & v1) | (u1 & v0);
}

static bool dw27_eval_core(const ShaProp::DW27State &S, const Mask * __restrict__ msk,
                           bool need_bwd, DW27Work &W) {
  using U384 = ShaProp::U384;
  W.gate_ok = false;
  W.sat = true;

  // 100% Soundness Gate: verify x(s1_W17) == 0x00205000 and x(s1_W16) == 0x14044aa8 in msk!
  uint8_t r16_mask[32];
  for (int b = 0; b < 32; b++) {
    const Mask m17 = msk[S.s1_W17[b]];
    if ((DW27_X17 >> b) & 1u) {
      if ((m17 & 0x9u) != 0) return true;
    } else {
      if ((m17 & 0x6u) != 0) return true;
    }
    const Mask m16 = msk[S.s1_W16[b]];
    if ((DW27_X16 >> b) & 1u) {
      if ((m16 & 0x9u) != 0) return true;
      r16_mask[b] = (uint8_t) (((m16 & 2u) ? 1u : 0u) | ((m16 & 4u) ? 4u : 0u));
    } else {
      if ((m16 & 0x6u) != 0) return true;
      r16_mask[b] = (m16 & 9u) ? 2u : 0u;
    }
  }
  W.gate_ok = true;

  for (int b = 0; b < 32; b++) {
    if (!r16_mask[b]) { W.sat = false; return false; }
  }

  U384 alive = S.all_mask;
  for (int idx = 0; idx < 3; idx++) {
    const Mask mm = msk[S.s1_W17[DW27_ACT17[idx]]];
    U384 u{};
    if (mm & 4u) u |= S.s17_bit[idx][0];
    if (mm & 2u) u |= S.s17_bit[idx][1];
    alive &= u;
    if (alive.empty()) { W.sat = false; return false; }
  }

  for (int b = 0; b < 32; b++) {
    const Mask mm = msk[S.W12[b]];
    if (mm != 0xFu) {
      U384 u{};
      if (mm & 1u) u |= S.w12_ok[b][0];
      if (mm & 2u) u |= S.w12_ok[b][1];
      if (mm & 4u) u |= S.w12_ok[b][2];
      if (mm & 8u) u |= S.w12_ok[b][3];
      alive &= u;
      if (alive.empty()) { W.sat = false; return false; }
    }
  }

  U384 wL0[32], wL1[32];
  for (int b = 0; b < 32; b++) {
    const Mask mm = msk[S.W12[b]];
    U384 u0{}, u1{};
    if (mm & 1u) u0 |= S.w12_ok[b][0];
    if (mm & 4u) u0 |= S.w12_ok[b][2];
    if (mm & 2u) u1 |= S.w12_ok[b][1];
    if (mm & 8u) u1 |= S.w12_ok[b][3];
    wL0[b] = alive & u0;
    wL1[b] = alive & u1;
  }

  U384 s0L0[32], s0L1[32];
  U384 s0_dm[32][3];
  for (int b = 0; b < 32; b++) {
    const int i0 = (b + 7) & 31, i1 = (b + 18) & 31;
    U384 t0, t1, r0, r1;
    dw27_xor2(wL0[i0], wL1[i0], wL0[i1], wL1[i1], t0, t1);
    if (b < 29) {
      dw27_xor2(t0, t1, wL0[b + 3], wL1[b + 3], r0, r1);
    } else {
      r0 = t0;
      r1 = t1;
    }
    s0L0[b] = r0;
    s0L1[b] = r1;
    const Mask ms = msk[S.s0_W12[b]];
    const U384 d_m1 = (ms & 2u) ? (S.s0x_one[b] & r1) : U384{};
    const U384 d_p1 = (ms & 4u) ? (S.s0x_one[b] & r0) : U384{};
    U384 z_lr{};
    if (ms & 1u) z_lr |= r0;
    if (ms & 8u) z_lr |= r1;
    const U384 d_z0 = S.s0x_zero[b] & z_lr;
    s0_dm[b][0] = d_m1;
    s0_dm[b][1] = d_z0;
    s0_dm[b][2] = d_p1;
    alive &= (d_m1 | d_z0 | d_p1);
    if (alive.empty()) { W.sat = false; return false; }
  }

  // Forward 3-state carry DP (c in {-1, 0, +1}) for ds0(W12) - ds1(W16) == 0 (mod 2^32)
  U384 F[33][3];
  F[0][0] = {};
  F[0][1] = alive;
  F[0][2] = {};
  for (int b = 0; b < 32; b++) {
    const U384 d0 = s0_dm[b][0] & alive;
    const U384 d1 = s0_dm[b][1] & alive;
    const U384 d2 = s0_dm[b][2] & alive;
    s0_dm[b][0] = d0;
    s0_dm[b][1] = d1;
    s0_dm[b][2] = d2;
    const U384 &f0 = F[b][0], &f1 = F[b][1], &f2 = F[b][2];
    const uint8_t rm = r16_mask[b];
    U384 n0{}, n1{}, n2{};
    if (rm == 2u) {
      // Inactive bit: rv = 0 only
      n0 = f0 & d0;
      n1 = (f0 & d2) | (f1 & d1) | (f2 & d0);
      n2 = f2 & d2;
    } else {
      if (rm & 1u) {
        // rv = -1
        n1 |= (f0 & d1) | (f1 & d0);
        n2 |= (f1 & d2) | (f2 & d1);
      }
      if (rm & 4u) {
        // rv = +1
        n0 |= (f0 & d1) | (f1 & d0);
        n1 |= (f1 & d2) | (f2 & d1);
      }
    }
    F[b + 1][0] = n0;
    F[b + 1][1] = n1;
    F[b + 1][2] = n2;
    if ((n0 | n1 | n2).empty()) { W.sat = false; return false; }
  }
  alive &= (F[32][0] | F[32][1] | F[32][2]);
  if (alive.empty()) { W.sat = false; return false; }
  if (!need_bwd) { W.sat = true; return true; }

  // Backward pass + exact projection onto s1_W16, s0_W12, s1_W17, and W12
  U384 Bn[3] = {alive, alive, alive};
  U384 s0f0[32], s0f1[32];
  for (int b = 31; b >= 0; b--) {
    const U384 &f0 = F[b][0], &f1 = F[b][1], &f2 = F[b][2];
    const U384 &d0 = s0_dm[b][0], &d1 = s0_dm[b][1], &d2 = s0_dm[b][2];
    const uint8_t rm = r16_mask[b];
    U384 cB0{}, cB1{}, cB2{};
    U384 okl0{}, okl1{}, okl2{};
    U384 ok_rm1{}, ok_rp1{};
    if (rm == 2u) {
      const U384 t0 = f0 & d0 & Bn[0];
      const U384 t1 = f0 & d2 & Bn[1];
      const U384 t2 = f1 & d1 & Bn[1];
      const U384 t3 = f2 & d0 & Bn[1];
      const U384 t4 = f2 & d2 & Bn[2];
      cB0 = t0 | t1;
      cB1 = t2;
      cB2 = t3 | t4;
      okl0 = t0 | t3;
      okl1 = t2;
      okl2 = t1 | t4;
    } else {
      if (rm & 1u) {
        const U384 t0 = f0 & d1 & Bn[1];
        const U384 t1 = f1 & d0 & Bn[1];
        const U384 t2 = f1 & d2 & Bn[2];
        const U384 t3 = f2 & d1 & Bn[2];
        cB0 |= t0; cB1 |= t1 | t2; cB2 |= t3;
        okl0 |= t1; okl1 |= t0 | t3; okl2 |= t2;
        ok_rm1 = t0 | t1 | t2 | t3;
      }
      if (rm & 4u) {
        const U384 t0 = f0 & d1 & Bn[0];
        const U384 t1 = f1 & d0 & Bn[0];
        const U384 t2 = f1 & d2 & Bn[1];
        const U384 t3 = f2 & d1 & Bn[1];
        cB0 |= t0; cB1 |= t1 | t2; cB2 |= t3;
        okl0 |= t1; okl1 |= t0 | t3; okl2 |= t2;
        ok_rp1 = t0 | t1 | t2 | t3;
      }
    }
    Bn[0] = cB0; Bn[1] = cB1; Bn[2] = cB2;

    Mask m16 = msk[S.s1_W16[b]];
    if ((DW27_X16 >> b) & 1u) {
      if (ok_rm1.empty()) m16 &= (Mask) ~2u;
      if (ok_rp1.empty()) m16 &= (Mask) ~4u;
      if (!m16) { W.sat = false; return false; }
    }
    W.nm16[b] = m16;

    const Mask ms = msk[S.s0_W12[b]];
    const U384 z0 = (ms & 1u) ? (okl1 & s0L0[b]) : U384{};
    const U384 z1 = (ms & 8u) ? (okl1 & s0L1[b]) : U384{};
    Mask nms = 0;
    if (z0.any()) nms |= 1u;
    if (z1.any()) nms |= 8u;
    if ((ms & 2u) && okl0.any()) nms |= 2u;
    if ((ms & 4u) && okl2.any()) nms |= 4u;
    if (!nms) { W.sat = false; return false; }
    W.nmS0[b] = nms;

    s0f0[b] = okl2 | z0;
    s0f1[b] = okl0 | z1;
  }

  alive &= Bn[1];
  if (alive.empty()) { W.sat = false; return false; }

  // Back-project per-state s0(W12L) constraints onto W12L bits
  U384 wL0p[32], wL1p[32];
  for (int b = 0; b < 32; b++) {
    wL0p[b] = wL0[b] & alive;
    wL1p[b] = wL1[b] & alive;
  }
  for (int b = 0; b < 32; b++) {
    const U384 q0 = s0f0[b] & alive;
    const U384 q1 = s0f1[b] & alive;
    if (q0 == alive && q1 == alive) continue;
    const int i0 = (b + 7) & 31, i1 = (b + 18) & 31;
    if (b >= 29) {
      U384 r0, r1;
      dw27_xor2(q0, q1, wL0[i1], wL1[i1], r0, r1);
      wL0p[i0] &= r0; wL1p[i0] &= r1;
      dw27_xor2(q0, q1, wL0[i0], wL1[i0], r0, r1);
      wL0p[i1] &= r0; wL1p[i1] &= r1;
    } else {
      const int i2 = b + 3;
      U384 p0, p1, r0, r1;
      dw27_xor2(wL0[i1], wL1[i1], wL0[i2], wL1[i2], p0, p1);
      dw27_xor2(q0, q1, p0, p1, r0, r1);
      wL0p[i0] &= r0; wL1p[i0] &= r1;

      dw27_xor2(wL0[i0], wL1[i0], wL0[i2], wL1[i2], p0, p1);
      dw27_xor2(q0, q1, p0, p1, r0, r1);
      wL0p[i1] &= r0; wL1p[i1] &= r1;

      dw27_xor2(wL0[i0], wL1[i0], wL0[i1], wL1[i1], p0, p1);
      dw27_xor2(q0, q1, p0, p1, r0, r1);
      wL0p[i2] &= r0; wL1p[i2] &= r1;
    }
  }
  for (int b = 0; b < 32; b++) {
    alive &= (wL0p[b] | wL1p[b]);
    if (alive.empty()) { W.sat = false; return false; }
  }

  for (int b = 0; b < 32; b++) W.nm17[b] = msk[S.s1_W17[b]];
  for (int idx = 0; idx < 3; idx++) {
    const int b = DW27_ACT17[idx];
    Mask mm = W.nm17[b];
    if ((alive & S.s17_bit[idx][0]).empty()) mm &= (Mask) ~4u;
    if ((alive & S.s17_bit[idx][1]).empty()) mm &= (Mask) ~2u;
    if (!mm) { W.sat = false; return false; }
    W.nm17[b] = mm;
  }

  for (int b = 0; b < 32; b++) {
    const Mask mm = msk[S.W12[b]];
    Mask nmm = 0;
    if ((mm & 1u) && (wL0p[b] & S.w12_ok[b][0] & alive).any()) nmm |= 1u;
    if ((mm & 2u) && (wL1p[b] & S.w12_ok[b][1] & alive).any()) nmm |= 2u;
    if ((mm & 4u) && (wL0p[b] & S.w12_ok[b][2] & alive).any()) nmm |= 4u;
    if ((mm & 8u) && (wL1p[b] & S.w12_ok[b][3] & alive).any()) nmm |= 8u;
    if (!nmm) { W.sat = false; return false; }
    W.nmW12[b] = nmm;
  }

  W.sat = true;
  return true;
}

bool ShaProp::run_dw27() {
  if (!dw27.dirty) return false;
  dw27.dirty = false;
  const uint64_t t0 = ticks();
  stats.dw27_evals++;

  DW27Work W;
  const bool need_bwd = !opt.dw27_conflict_only;
  dw27_eval_core(dw27, mask.data(), need_bwd, W);
  if (!W.gate_ok) {
    stats.dw27_ticks += ticks() - t0;
    return false;
  }
  if (!W.sat) {
    stats.dw27_confl++;
    conflict_dw27();
    stats.dw27_ticks += ticks() - t0;
    return true;
  }
  if (!need_bwd) {
    stats.dw27_ticks += ticks() - t0;
    return false;
  }

  const size_t before = pending.size();
  Desc d_dw27;
  d_dw27.type = RD_DW27;
  const Mask *msk = mask.data();
  for (int idx = 0; idx < 3; idx++) {
    const int b = DW27_ACT17[idx];
    if (W.nm17[b] != msk[dw27.s1_W17[b]]) emit(dw27.s1_W17[b], W.nm17[b], d_dw27);
  }
  for (int b = 0; b < 32; b++) {
    if (((DW27_X16 >> b) & 1u) && W.nm16[b] != msk[dw27.s1_W16[b]])
      emit(dw27.s1_W16[b], W.nm16[b], d_dw27);
    if (W.nmW12[b] != msk[dw27.W12[b]])
      emit(dw27.W12[b], W.nmW12[b], d_dw27);
    if (W.nmS0[b] != msk[dw27.s0_W12[b]])
      emit(dw27.s0_W12[b], W.nmS0[b], d_dw27);
  }
  const size_t emitted = pending.size() - before;
  stats.dw27_props += emitted;
  stats.dw27_ticks += ticks() - t0;
  return emitted > 0;
}

void ShaProp::conflict_dw27() {
  const uint64_t t0 = ticks();
  explain_tl.clear();
  explain_dw27(0, explain_tl);
  if (__builtin_expect(need_wf, 0)) wf_eng.on_conflict_lits(explain_tl, stats.wf);
  if (__builtin_expect(opt.sw.mode != SW_NONE, 0)) sw_eng.on_conflict_lits(explain_tl);
  if (__builtin_expect(opt.seismic.active(), 0)) seismic_eng.on_conflict_lits(explain_tl, true, stats.seismic);
  finish_conflict(explain_tl);
  stats.ticks_explain += ticks() - t0;
}

void ShaProp::explain_dw27(int target, std::vector<int> &true_lits) {
  const int tv = target < 0 ? -target : target;
  uint32_t bound = UINT32_MAX;
  int tpb = -1;
  Mask forbidden = M_ALL;
  if (target) {
    bound = reason_bound(val[tv], target > 0 ? 1 : -1, stamp[tv]);
    const int code = M.var_pb[tv];
    tpb = code >> 2;
    forbidden = ROLE_MASK[code & 3][target > 0 ? 0 : 1];
  }

  struct DCell { int pb; int var[3]; uint32_t st[3]; Mask rmask[3]; uint8_t cnt; uint8_t keep; uint8_t wgrp; };
  std::vector<DCell> cells;
  cells.reserve(136);
  auto add_pb = [&](int pb, uint8_t wgrp) {
    if (pb <= 0 || dw27.jpb_idx[(size_t) pb] >= 0) return;
    dw27.jpb_idx[(size_t) pb] = (int) cells.size();
    DCell c{};
    c.pb = pb;
    c.wgrp = wgrp;
    const PairBit &p = M.pb[(size_t) pb];
    const int vars[3] = {p.f, p.g, p.d};
    Mask cur = M.base[(size_t) pb];
    for (int r = 0; r < 3; r++) {
      const int v = vars[r];
      if (!v || v == tv || !val[v] || stamp[v] >= bound) continue;
      const Mask rm = ROLE_MASK[r][val[v] > 0];
      c.var[c.cnt] = v;
      c.st[c.cnt] = stamp[v];
      c.rmask[c.cnt] = rm;
      c.keep |= (uint8_t) (1u << c.cnt);
      c.cnt++;
      cur &= rm;
    }
    dw27.jmask[(size_t) pb] = cur;
    cells.push_back(c);
  };
  auto add_word = [&](const WordPB &w, uint8_t wgrp) {
    for (int j = 0; j < 32; j++) add_pb(w[j], wgrp);
  };

  add_word(dw27.s1_W17, 1);
  add_word(dw27.s1_W16, 2);
  add_word(dw27.W12, 3);
  add_word(dw27.s0_W12, 4);
  if (tpb > 0) add_pb(tpb, 0);

  DW27Work W;
  auto holds = [&]() -> bool {
    stats.explain_filter_calls++;
    Mask saved = 0;
    if (tpb > 0) {
      saved = dw27.jmask[(size_t) tpb];
      dw27.jmask[(size_t) tpb] = (Mask) (saved & forbidden);
    }
    dw27_eval_core(dw27, dw27.jmask.data(), /*need_bwd=*/true, W);
    const bool ok = W.gate_ok && !W.sat;
    if (tpb > 0) dw27.jmask[(size_t) tpb] = saved;
    return ok;
  };

  if (!holds()) {
    for (const DCell &c : cells) {
      dw27.jpb_idx[(size_t) c.pb] = -1;
      dw27.jmask[(size_t) c.pb] = M.base[(size_t) c.pb];
    }
    die("dw27 reason does not reproduce");
  }

  if (opt.minimize) {
    const uint32_t lvl0_lim = lim.empty() ? 0u : lim[0];
    std::vector<uint64_t> order;
    order.reserve(cells.size() * 2);
    for (size_t u = 0; u < cells.size(); u++) {
      if (!cells[u].keep) continue;
      for (int i = 0; i < cells[u].cnt; i++) {
        if (!((cells[u].keep >> i) & 1u)) continue;
        if (lvl0_lim > 0 && cells[u].st[i] <= lvl0_lim) continue;
        order.push_back(((uint64_t) cells[u].st[i] << 16) | ((uint64_t) u << 2) | (uint64_t) i);
      }
    }
    stats.reason_lits_before += order.size();
    std::sort(order.begin(), order.end(), std::greater<uint64_t>());
    for (uint64_t key : order) {
      const size_t u = (size_t) ((key >> 2) & 0x3FFFu);
      const int i = (int) (key & 3u);
      DCell &c = cells[u];
      const uint8_t bit = (uint8_t) (1u << i);
      const Mask old = dw27.jmask[(size_t) c.pb];
      c.keep &= (uint8_t) ~bit;
      Mask nm = M.base[(size_t) c.pb];
      if (c.keep & 1) nm &= c.rmask[0];
      if (c.keep & 2) nm &= c.rmask[1];
      if (c.keep & 4) nm &= c.rmask[2];
      if (nm == old) continue;
      dw27.jmask[(size_t) c.pb] = nm;
      if (!holds()) {
        c.keep |= bit;
        dw27.jmask[(size_t) c.pb] = old;
      }
    }
  }

  for (const DCell &c : cells) {
    uint8_t km = c.keep;
    while (km) {
      const int i = __builtin_ctz((unsigned) km);
      km &= (uint8_t) (km - 1);
      const int v = c.var[i];
      true_lits.push_back(val[v] > 0 ? v : -v);
    }
    dw27.jpb_idx[(size_t) c.pb] = -1;
    dw27.jmask[(size_t) c.pb] = M.base[(size_t) c.pb];
  }
  if (!target && true_lits.empty() && trail_sz > 0) {
    const int v0 = trail_buf[0];
    true_lits.push_back(val[v0] > 0 ? v0 : -v0);
  }
}

// ---------------------------------------------------------------------------
// Exact Step-18 Coupled dA18==H + dE18==0 Bit-Level DFA Propagator (--r18-dfa)
// ---------------------------------------------------------------------------
static bool r18_model_has_Maj(const Model &M, const WordPB &outw,
                              const WordPB &aw, const WordPB &bw, const WordPB &cw) {
  for (int j = 0; j < 32; j++) {
    const int a = aw[j], b = bw[j], c = cw[j], o = outw[j];
    bool found = false;
    for (const Fn3Col &col : M.cols) {
      if (col.fn != FN_MAJ || col.out != o) continue;
      const int x = col.in[0], y = col.in[1], z = col.in[2];
      if ((x == a && ((y == b && z == c) || (y == c && z == b))) ||
          (x == b && ((y == a && z == c) || (y == c && z == a))) ||
          (x == c && ((y == a && z == b) || (y == b && z == a)))) {
        found = true;
        break;
      }
    }
    if (!found) return false;
  }
  return true;
}

static inline uint8_t r18_dm_add8(uint8_t S, uint8_t dm) {
  const uint8_t r = (uint8_t) (((dm & 1u) ? (S >> 1) : 0u)
                             | ((dm & 2u) ? S : 0u)
                             | ((dm & 4u) ? (S << 1) : 0u));
  return (uint8_t) (r & 0x7Fu);
}

static inline uint8_t r18_dm_sub8(uint8_t N, uint8_t dm) {
  const uint8_t r = (uint8_t) (((dm & 1u) ? (N << 1) : 0u)
                             | ((dm & 2u) ? N : 0u)
                             | ((dm & 4u) ? (N >> 1) : 0u));
  return (uint8_t) (r & 0x7Fu);
}

static inline uint16_t r18_dm_add16(uint16_t S, uint8_t dm) {
  const uint16_t r = (uint16_t) (((dm & 1u) ? (S >> 1) : 0u)
                               | ((dm & 2u) ? S : 0u)
                               | ((dm & 4u) ? (S << 1) : 0u));
  return (uint16_t) (r & 0x7FFFu);
}

static inline uint16_t r18_dm_sub16(uint16_t N, uint8_t dm) {
  const uint16_t r = (uint16_t) (((dm & 1u) ? (N << 1) : 0u)
                               | ((dm & 2u) ? N : 0u)
                               | ((dm & 4u) ? (N >> 1) : 0u));
  return (uint16_t) (r & 0x7FFFu);
}

static inline uint8_t r18_compact_odd7(uint16_t S) {
  uint32_t x = ((uint32_t) S >> 1) & 0x5555u;
  x = (x | (x >> 1)) & 0x3333u;
  x = (x | (x >> 2)) & 0x0F0Fu;
  x = (x | (x >> 4)) & 0x00FFu;
  return (uint8_t) (x & 0x7Fu);
}

static inline uint16_t r18_expand_odd7(uint8_t B) {
  uint32_t x = (uint32_t) B & 0x7Fu;
  x = (x | (x << 4)) & 0x0F0Fu;
  x = (x | (x << 2)) & 0x3333u;
  x = (x | (x << 1)) & 0x5555u;
  return (uint16_t) (x << 1);
}

// Exact 3-carry-state ({-1, 0, +1}) bit-parallel DP for t0 + t1 == target (0 or H).
static bool r18_carry_dp_2(const uint8_t dm0[32], const uint8_t dm1[32], bool want_odd_msb,
                           bool need_bwd, uint8_t out0[32], uint8_t out1[32]) {
  uint8_t F[33];
  F[0] = 0x02u; // c = 0 (bit 1 of {c=-1, c=0, c=+1})
  bool any_tight = false;
  for (int b = 0; b < 32; b++) {
    const uint8_t d0 = dm0[b], d1 = dm1[b];
    if ((d0 & d1) != 7u) any_tight = true;
    const uint8_t S0 = (uint8_t) (F[b] << 2); // c in {-1,0,+1} -> bits {2,3,4} (offset +3)
    const uint8_t S1 = r18_dm_add8(S0, d0);
    const uint8_t S2 = r18_dm_add8(S1, d1);
    if (b < 31) {
      const uint8_t nf = (uint8_t) (((S2 >> 1) & 1u)
                                  | (((S2 >> 3) & 1u) << 1)
                                  | (((S2 >> 5) & 1u) << 2));
      if (!nf) return false;
      F[b + 1] = nf;
    } else {
      const uint8_t target_mask = want_odd_msb ? 0x55u : 0x2Au;
      if (!(S2 & target_mask)) return false;
    }
  }
  if (!need_bwd) return true;
  if (!any_tight) {
    for (int b = 0; b < 32; b++) { out0[b] = dm0[b]; out1[b] = dm1[b]; }
    return true;
  }
  uint8_t Bnext = 0x07u;
  for (int b = 31; b >= 0; b--) {
    const uint8_t d0 = dm0[b], d1 = dm1[b];
    if (b < 31 && F[b] == 0x07u && Bnext == 0x07u && d0 == 7u && d1 == 7u) {
      out0[b] = 7u; out1[b] = 7u;
      continue;
    }
    const uint8_t need_S = (b == 31)
        ? (want_odd_msb ? 0x55u : 0x2Au)
        : (uint8_t) (((Bnext & 1u) << 1)
                   | (((Bnext >> 1) & 1u) << 3)
                   | (((Bnext >> 2) & 1u) << 5));
    const uint8_t S0 = (uint8_t) (F[b] << 2);
    const uint8_t S1 = r18_dm_add8(S0, d0);
    uint8_t ok1 = 0;
    if ((d1 & 1u) && ((S1 >> 1) & need_S)) ok1 |= 1u;
    if ((d1 & 2u) && (S1 & need_S))        ok1 |= 2u;
    if ((d1 & 4u) && (((S1 << 1) & 0x7Fu) & need_S)) ok1 |= 4u;
    if (!ok1) return false;
    const uint8_t N1 = r18_dm_sub8(need_S, ok1);
    uint8_t ok0 = 0;
    if ((d0 & 1u) && ((S0 >> 1) & N1)) ok0 |= 1u;
    if ((d0 & 2u) && (S0 & N1))        ok0 |= 2u;
    if ((d0 & 4u) && (((S0 << 1) & 0x7Fu) & N1)) ok0 |= 4u;
    if (!ok0) return false;
    const uint8_t N0 = r18_dm_sub8(N1, ok0);
    Bnext = (uint8_t) (((N0 >> 2) & 0x07u) & F[b]);
    if (!Bnext) return false;
    out0[b] = ok0;
    out1[b] = ok1;
  }
  return (Bnext & 0x02u) != 0;
}

// Exact 7-carry-state ({-3..+3}) bit-parallel DP for t0 + t1 + t2 + t3 == target (0 or H).
static bool r18_carry_dp_4(const uint8_t dm0[32], const uint8_t dm1[32],
                           const uint8_t dm2[32], const uint8_t dm3[32], bool want_odd_msb,
                           bool need_bwd, uint8_t out0[32], uint8_t out1[32], uint8_t out2[32], uint8_t out3[32]) {
  uint8_t F[33];
  F[0] = 0x08u; // c = 0 (bit 3 of {-3..+3})
  bool any_tight = false;
  for (int b = 0; b < 32; b++) {
    const uint8_t d0 = dm0[b], d1 = dm1[b], d2 = dm2[b], d3 = dm3[b];
    if ((d0 & d1 & d2 & d3) != 7u) any_tight = true;
    const uint16_t S0 = (uint16_t) ((uint16_t) F[b] << 4); // offset +7 -> bits 4..10
    const uint16_t S1 = r18_dm_add16(S0, d0);
    const uint16_t S2 = r18_dm_add16(S1, d1);
    const uint16_t S3 = r18_dm_add16(S2, d2);
    const uint16_t S4 = r18_dm_add16(S3, d3);
    if (b < 31) {
      const uint8_t nf = r18_compact_odd7(S4);
      if (!nf) return false;
      F[b + 1] = nf;
    } else {
      const uint16_t target_mask = want_odd_msb ? 0x5555u : 0x2AAAu;
      if (!(S4 & target_mask)) return false;
    }
  }
  if (!need_bwd) return true;
  if (!any_tight) {
    for (int b = 0; b < 32; b++) { out0[b] = dm0[b]; out1[b] = dm1[b]; out2[b] = dm2[b]; out3[b] = dm3[b]; }
    return true;
  }
  uint8_t Bnext = 0x7Fu;
  for (int b = 31; b >= 0; b--) {
    const uint8_t d0 = dm0[b], d1 = dm1[b], d2 = dm2[b], d3 = dm3[b];
    if (b < 31 && F[b] == 0x7Fu && Bnext == 0x7Fu && (d0 & d1 & d2 & d3) == 7u) {
      out0[b] = 7u; out1[b] = 7u; out2[b] = 7u; out3[b] = 7u;
      continue;
    }
    const uint16_t N4 = (b == 31) ? (want_odd_msb ? 0x5555u : 0x2AAAu) : r18_expand_odd7(Bnext);
    const uint16_t S0 = (uint16_t) ((uint16_t) F[b] << 4);
    const uint16_t S1 = r18_dm_add16(S0, d0);
    const uint16_t S2 = r18_dm_add16(S1, d1);
    const uint16_t S3 = r18_dm_add16(S2, d2);
    uint8_t ok3 = 0;
    if ((d3 & 1u) && ((S3 >> 1) & N4)) ok3 |= 1u;
    if ((d3 & 2u) && (S3 & N4))        ok3 |= 2u;
    if ((d3 & 4u) && (((S3 << 1) & 0x7FFFu) & N4)) ok3 |= 4u;
    if (!ok3) return false;
    const uint16_t N3 = r18_dm_sub16(N4, ok3);
    uint8_t ok2 = 0;
    if ((d2 & 1u) && ((S2 >> 1) & N3)) ok2 |= 1u;
    if ((d2 & 2u) && (S2 & N3))        ok2 |= 2u;
    if ((d2 & 4u) && (((S2 << 1) & 0x7FFFu) & N3)) ok2 |= 4u;
    if (!ok2) return false;
    const uint16_t N2 = r18_dm_sub16(N3, ok2);
    uint8_t ok1 = 0;
    if ((d1 & 1u) && ((S1 >> 1) & N2)) ok1 |= 1u;
    if ((d1 & 2u) && (S1 & N2))        ok1 |= 2u;
    if ((d1 & 4u) && (((S1 << 1) & 0x7FFFu) & N2)) ok1 |= 4u;
    if (!ok1) return false;
    const uint16_t N1 = r18_dm_sub16(N2, ok1);
    uint8_t ok0 = 0;
    if ((d0 & 1u) && ((S0 >> 1) & N1)) ok0 |= 1u;
    if ((d0 & 2u) && (S0 & N1))        ok0 |= 2u;
    if ((d0 & 4u) && (((S0 << 1) & 0x7FFFu) & N1)) ok0 |= 4u;
    if (!ok0) return false;
    const uint16_t N0 = r18_dm_sub16(N1, ok0);
    Bnext = (uint8_t) (((N0 >> 4) & 0x7Fu) & F[b]);
    if (!Bnext) return false;
    out0[b] = ok0;
    out1[b] = ok1;
    out2[b] = ok2;
    out3[b] = ok3;
  }
  return (Bnext & 0x08u) != 0;
}

void ShaProp::r18_init() {
  r18.active = false;
  r18.dirty = 0;
  r18.has_1a = false;
  r18.has_1b = false;
  r18.has_1c = false;
  if (!M.is_quotient || M.q_words.empty()) return;
  auto get_w = [&](const char *nm, WordPB &out) -> bool {
    auto it = M.q_words.find(nm);
    if (it == M.q_words.end()) return false;
    out = it->second;
    return true;
  };

  // Sub-DFA 1A: dMaj_18 - dA14 == H, Maj_18 = Maj(A17, A16, A15), A17 has L == R
  if (get_w("A17", r18.A17) && get_w("A16", r18.A16) && get_w("A15", r18.A15) &&
      get_w("A14", r18.A14) && get_w("Maj_18", r18.Maj_18) && get_w("C_H", r18.C_H)) {
    bool a17_eq = true;
    for (int b = 0; b < 32; b++) {
      if ((M.base[(size_t) r18.A17[b]] & 0x6u) != 0) { a17_eq = false; break; }
    }
    if (a17_eq &&
        m9_model_has_delta(M, {{r18.C_H, false}, {r18.A14, false}, {r18.Maj_18, true}}) &&
        r18_model_has_Maj(M, r18.Maj_18, r18.A17, r18.A16, r18.A15)) {
      r18.has_1a = true;
    }
  }

  // Sub-DFA 1B: dS1_18 + dCh_18 + dE14 + dA14 == 0, Ch_18 = Ch(E17, E16, E15), S1_18 = S1(E17)
  if (get_w("E17", r18.E17) && get_w("E16", r18.E16) && get_w("E15", r18.E15) &&
      get_w("E14", r18.E14) && get_w("A14", r18.A14) && get_w("S1_18", r18.S1_18) &&
      get_w("Ch_18", r18.Ch_18)) {
    if (m9_model_has_delta(M, {{r18.A14, true}, {r18.E14, true}, {r18.S1_18, true}, {r18.Ch_18, true}}) &&
        m9_model_has_Ch(M, r18.Ch_18, r18.E17, r18.E16, r18.E15) &&
        m9_model_has_S1(M, r18.S1_18, r18.E17)) {
      r18.has_1b = true;
    }
  }

  // Sub-DFA 1C (exact algebraic sum of 1A + 1B): dS1_18 + dCh_18 + dE14 + dMaj_18 == H
  r18.has_1c = r18.has_1a && r18.has_1b;

  if (!r18.has_1a && !r18.has_1b) return;

  r18.pb_watch.assign(M.pb.size(), 0);
  auto watch_word = [&](const WordPB &w, uint8_t bit) {
    for (int j = 0; j < 32; j++)
      if (w[j] > 0 && (size_t) w[j] < r18.pb_watch.size()) r18.pb_watch[(size_t) w[j]] |= bit;
  };
  if (r18.has_1a) {
    watch_word(r18.A17, 1u); watch_word(r18.A16, 1u); watch_word(r18.A15, 1u);
    watch_word(r18.A14, 1u); watch_word(r18.Maj_18, 1u); watch_word(r18.C_H, 1u);
  }
  if (r18.has_1b) {
    watch_word(r18.E17, 2u); watch_word(r18.E16, 2u); watch_word(r18.E15, 2u);
    watch_word(r18.E14, 2u); watch_word(r18.A14, 2u); watch_word(r18.S1_18, 2u); watch_word(r18.Ch_18, 2u);
  }

  r18.jmask = M.base;
  r18.jpb_idx.assign(M.pb.size(), -1);
  r18.active = true;
  r18.dirty = 3u;
  printf("c r18-dfa: Step-18 coupled DFA ACTIVE (1a_maj=%d 1b_e18=%d 1c_sum=%d conflict_only=%d)\n",
         r18.has_1a ? 1 : 0, r18.has_1b ? 1 : 0, r18.has_1c ? 1 : 0,
         opt.r18_conflict_only ? 1 : 0);
}

struct R18Work {
  bool gate_ok = false;
  bool sat = true;
  uint8_t used_mask = 0;
  Mask wA17[32]{}, wA16[32]{}, wA15[32]{}, wA14[32]{}, wMaj18[32]{};
  Mask wE17[32]{}, wE16[32]{}, wE15[32]{}, wE14[32]{}, wS1_18[32]{}, wCh18[32]{};
};

static bool r18_eval_core(const ShaProp::R18DfaState &S, const Mask * __restrict__ msk,
                          uint8_t use_mask, bool need_bwd, R18Work &W) {
  W.gate_ok = false;
  W.sat = true;
  W.used_mask = 0;
  const bool do1a = S.has_1a && ((use_mask & 1u) != 0);
  const bool do1b = S.has_1b && ((use_mask & 2u) != 0);
  const bool do1c = S.has_1c && do1a && do1b && ((use_mask & 4u) != 0);
  if (!do1a && !do1b) return true;

  // 100% Soundness Gate: verify C_H == 0x80000000 and A17 has L == R in msk whenever 1A is used!
  if (do1a) {
    for (int b = 0; b < 32; b++) {
      const Mask exp_ch = (b == 31) ? 0x4u : 0x1u;
      if (msk[S.C_H[b]] != exp_ch) return true;
      if ((msk[S.A17[b]] & 0x6u) != 0) return true;
    }
  }
  W.gate_ok = true;

  for (int b = 0; b < 32; b++) {
    W.wA14[b] = msk[S.A14[b]];
    if (!W.wA14[b]) { W.sat = false; W.used_mask = use_mask; return false; }
  }
  if (do1a) {
    for (int b = 0; b < 32; b++) {
      W.wA17[b] = msk[S.A17[b]];
      W.wA16[b] = msk[S.A16[b]];
      W.wA15[b] = msk[S.A15[b]];
      W.wMaj18[b] = msk[S.Maj_18[b]];
      if (!W.wA17[b] || !W.wA16[b] || !W.wA15[b] || !W.wMaj18[b]) {
        W.sat = false; W.used_mask |= 1u; return false;
      }
    }
  }
  if (do1b) {
    for (int b = 0; b < 32; b++) {
      W.wE17[b] = msk[S.E17[b]];
      W.wE16[b] = msk[S.E16[b]];
      W.wE15[b] = msk[S.E15[b]];
      W.wE14[b] = msk[S.E14[b]];
      W.wS1_18[b] = msk[S.S1_18[b]];
      W.wCh18[b] = msk[S.Ch_18[b]];
      if (!W.wE17[b] || !W.wE16[b] || !W.wE15[b] || !W.wE14[b] || !W.wS1_18[b] || !W.wCh18[b]) {
        W.sat = false; W.used_mask |= 2u; return false;
      }
    }
  }

  uint8_t dm0[32], dm1[32], dm2[32], dm3[32];
  uint8_t ok0[32], ok1[32], ok2[32], ok3[32];

  // Fast-path conflict-only mode: single forward pass preserving exact 3-element Maj/Ch/S1 masks (~0.3 us!)
  if (!need_bwd) {
    if (do1a) {
      for (int b = 0; b < 32; b++) {
        if (W.wA17[b] != 0x9u || W.wA16[b] != 0xFu || W.wA15[b] != 0xFu || W.wMaj18[b] != 0xFu) {
          const unsigned r = fn3_eval_fast(FN_MAJ, W.wA17[b], W.wA16[b], W.wA15[b], W.wMaj18[b]);
          if (!r) { W.sat = false; W.used_mask |= 1u; return false; }
          W.wMaj18[b] = (Mask) (r >> 12);
        }
        dm0[b] = DMASK_NEG[W.wMaj18[b]];
        dm1[b] = DMASK_POS[W.wA14[b]];
      }
      if (!r18_carry_dp_2(dm0, dm1, true, false, ok0, ok1)) {
        W.sat = false; W.used_mask |= 1u; return false;
      }
    }
    if (do1b) {
      for (int b = 0; b < 32; b++) {
        if ((W.wE17[b] & W.wE16[b] & W.wE15[b] & W.wCh18[b]) != 0xFu) {
          const unsigned rc = fn3_eval_fast(FN_CH, W.wE17[b], W.wE16[b], W.wE15[b], W.wCh18[b]);
          if (!rc) { W.sat = false; W.used_mask |= 2u; return false; }
          W.wCh18[b] = (Mask) (rc >> 12);
        }
        const int i0 = (b + 6) & 31, i1 = (b + 11) & 31, i2 = (b + 25) & 31;
        const int nopen = (W.wE17[i0] == 0xFu) + (W.wE17[i1] == 0xFu)
                        + (W.wE17[i2] == 0xFu) + (W.wS1_18[b] == 0xFu);
        if (nopen < 2) {
          const unsigned rs = fn3_eval_fast(FN_XOR3, W.wE17[i0], W.wE17[i1], W.wE17[i2], W.wS1_18[b]);
          if (!rs) { W.sat = false; W.used_mask |= 2u; return false; }
          W.wS1_18[b] = (Mask) (rs >> 12);
        }
        dm0[b] = DMASK_NEG[W.wS1_18[b]];
        dm1[b] = DMASK_NEG[W.wCh18[b]];
        dm2[b] = DMASK_NEG[W.wE14[b]];
        dm3[b] = DMASK_NEG[W.wA14[b]];
      }
      if (!r18_carry_dp_4(dm0, dm1, dm2, dm3, false, false, ok0, ok1, ok2, ok3)) {
        W.sat = false; W.used_mask |= 2u; return false;
      }
    }
    if (do1c) {
      for (int b = 0; b < 32; b++) {
        dm0[b] = DMASK_NEG[W.wS1_18[b]];
        dm1[b] = DMASK_NEG[W.wCh18[b]];
        dm2[b] = DMASK_NEG[W.wE14[b]];
        dm3[b] = DMASK_NEG[W.wMaj18[b]];
      }
      if (!r18_carry_dp_4(dm0, dm1, dm2, dm3, true, false, ok0, ok1, ok2, ok3)) {
        W.sat = false; W.used_mask |= 7u; return false;
      }
    }
    W.sat = true;
    return true;
  }

  // Full coupled fixed-point propagation (max 3 iters) preserving exact 3-element masks
  for (int iter = 0; iter < 3; iter++) {
    bool changed = false;

    if (do1a) {
      for (int b = 0; b < 32; b++) {
        if (W.wA17[b] != 0x9u || W.wA16[b] != 0xFu || W.wA15[b] != 0xFu || W.wMaj18[b] != 0xFu) {
          const unsigned r = fn3_eval_fast(FN_MAJ, W.wA17[b], W.wA16[b], W.wA15[b], W.wMaj18[b]);
          if (!r) { W.sat = false; W.used_mask |= 1u; return false; }
          const Mask na = (Mask) (r & 0xFu), nb = (Mask) ((r >> 4) & 0xFu),
                     nc = (Mask) ((r >> 8) & 0xFu), no = (Mask) (r >> 12);
          if (na != W.wA17[b] || nb != W.wA16[b] || nc != W.wA15[b] || no != W.wMaj18[b]) {
            W.wA17[b] = na; W.wA16[b] = nb; W.wA15[b] = nc; W.wMaj18[b] = no;
            W.used_mask |= 1u;
          }
        }
        dm0[b] = DMASK_NEG[W.wMaj18[b]]; // +dMaj_18 = Maj_R - Maj_L
        dm1[b] = DMASK_POS[W.wA14[b]];   // -dA14    = A14_L - A14_R
      }
      if (!r18_carry_dp_2(dm0, dm1, /*want_odd_msb=*/true, /*need_bwd=*/true, ok0, ok1)) {
        W.sat = false; W.used_mask |= 1u; return false;
      }
      bool maj_tight = false;
      for (int b = 0; b < 32; b++) {
        const Mask nmM = (Mask) (W.wMaj18[b] & MASK_OF_DM_NEG[ok0[b]]);
        const Mask nmA = (Mask) (W.wA14[b]   & MASK_OF_DM_POS[ok1[b]]);
        if (!nmM || !nmA) { W.sat = false; W.used_mask |= 1u; return false; }
        if (nmM != W.wMaj18[b]) { W.wMaj18[b] = nmM; maj_tight = true; changed = true; W.used_mask |= 1u; }
        if (nmA != W.wA14[b])   { W.wA14[b]   = nmA; changed = true; W.used_mask |= 1u; }
      }
      if (maj_tight) {
        for (int b = 0; b < 32; b++) {
          if (W.wMaj18[b] == 0xFu && W.wA17[b] == 0x9u && W.wA16[b] == 0xFu && W.wA15[b] == 0xFu) continue;
          const unsigned r = fn3_eval_fast(FN_MAJ, W.wA17[b], W.wA16[b], W.wA15[b], W.wMaj18[b]);
          if (!r) { W.sat = false; W.used_mask |= 1u; return false; }
          const Mask na = (Mask) (r & 0xFu), nb = (Mask) ((r >> 4) & 0xFu),
                     nc = (Mask) ((r >> 8) & 0xFu), no = (Mask) (r >> 12);
          if (na != W.wA17[b] || nb != W.wA16[b] || nc != W.wA15[b] || no != W.wMaj18[b]) {
            W.wA17[b] = na; W.wA16[b] = nb; W.wA15[b] = nc; W.wMaj18[b] = no;
            changed = true;
          }
        }
      }
    }

    if (do1b) {
      for (int b = 0; b < 32; b++) {
        if ((W.wE17[b] & W.wE16[b] & W.wE15[b] & W.wCh18[b]) != 0xFu) {
          const unsigned rc = fn3_eval_fast(FN_CH, W.wE17[b], W.wE16[b], W.wE15[b], W.wCh18[b]);
          if (!rc) { W.sat = false; W.used_mask |= 2u; return false; }
          const Mask na = (Mask) (rc & 0xFu), nb = (Mask) ((rc >> 4) & 0xFu),
                     nc = (Mask) ((rc >> 8) & 0xFu), no = (Mask) (rc >> 12);
          if (na != W.wE17[b] || nb != W.wE16[b] || nc != W.wE15[b] || no != W.wCh18[b]) {
            W.wE17[b] = na; W.wE16[b] = nb; W.wE15[b] = nc; W.wCh18[b] = no;
            W.used_mask |= 2u;
          }
        }
      }
      for (int b = 0; b < 32; b++) {
        const int i0 = (b + 6) & 31, i1 = (b + 11) & 31, i2 = (b + 25) & 31;
        const int nopen = (W.wE17[i0] == 0xFu) + (W.wE17[i1] == 0xFu)
                        + (W.wE17[i2] == 0xFu) + (W.wS1_18[b] == 0xFu);
        if (nopen < 2) {
          const unsigned rs = fn3_eval_fast(FN_XOR3, W.wE17[i0], W.wE17[i1], W.wE17[i2], W.wS1_18[b]);
          if (!rs) { W.sat = false; W.used_mask |= 2u; return false; }
          const Mask n0 = (Mask) (rs & 0xFu), n1 = (Mask) ((rs >> 4) & 0xFu),
                     n2 = (Mask) ((rs >> 8) & 0xFu), no = (Mask) (rs >> 12);
          if (n0 != W.wE17[i0] || n1 != W.wE17[i1] || n2 != W.wE17[i2] || no != W.wS1_18[b]) {
            W.wE17[i0] = n0; W.wE17[i1] = n1; W.wE17[i2] = n2; W.wS1_18[b] = no;
            W.used_mask |= 2u;
          }
        }
      }
      for (int b = 0; b < 32; b++) {
        dm0[b] = DMASK_NEG[W.wS1_18[b]];
        dm1[b] = DMASK_NEG[W.wCh18[b]];
        dm2[b] = DMASK_NEG[W.wE14[b]];
        dm3[b] = DMASK_NEG[W.wA14[b]];
      }
      if (!r18_carry_dp_4(dm0, dm1, dm2, dm3, /*want_odd_msb=*/false, /*need_bwd=*/true, ok0, ok1, ok2, ok3)) {
        W.sat = false; W.used_mask |= 2u; return false;
      }
      for (int b = 0; b < 32; b++) {
        const Mask nS1 = (Mask) (W.wS1_18[b] & MASK_OF_DM_NEG[ok0[b]]);
        const Mask nCh = (Mask) (W.wCh18[b]  & MASK_OF_DM_NEG[ok1[b]]);
        const Mask nE  = (Mask) (W.wE14[b]   & MASK_OF_DM_NEG[ok2[b]]);
        const Mask nA  = (Mask) (W.wA14[b]   & MASK_OF_DM_NEG[ok3[b]]);
        if (!nS1 || !nCh || !nE || !nA) { W.sat = false; W.used_mask |= 2u; return false; }
        if (nS1 != W.wS1_18[b]) { W.wS1_18[b] = nS1; changed = true; W.used_mask |= 2u; }
        if (nCh != W.wCh18[b])  { W.wCh18[b]  = nCh; changed = true; W.used_mask |= 2u; }
        if (nE  != W.wE14[b])   { W.wE14[b]   = nE;  changed = true; W.used_mask |= 2u; }
        if (nA  != W.wA14[b])   { W.wA14[b]   = nA;  changed = true; W.used_mask |= 2u; }
      }
    }

    if (do1c) {
      for (int b = 0; b < 32; b++) {
        dm0[b] = DMASK_NEG[W.wS1_18[b]];
        dm1[b] = DMASK_NEG[W.wCh18[b]];
        dm2[b] = DMASK_NEG[W.wE14[b]];
        dm3[b] = DMASK_NEG[W.wMaj18[b]];
      }
      if (!r18_carry_dp_4(dm0, dm1, dm2, dm3, /*want_odd_msb=*/true, /*need_bwd=*/true, ok0, ok1, ok2, ok3)) {
        W.sat = false; W.used_mask |= 7u; return false;
      }
      for (int b = 0; b < 32; b++) {
        const Mask nS1 = (Mask) (W.wS1_18[b] & MASK_OF_DM_NEG[ok0[b]]);
        const Mask nCh = (Mask) (W.wCh18[b]  & MASK_OF_DM_NEG[ok1[b]]);
        const Mask nE  = (Mask) (W.wE14[b]   & MASK_OF_DM_NEG[ok2[b]]);
        const Mask nM  = (Mask) (W.wMaj18[b] & MASK_OF_DM_NEG[ok3[b]]);
        if (!nS1 || !nCh || !nE || !nM) { W.sat = false; W.used_mask |= 7u; return false; }
        if (nS1 != W.wS1_18[b]) { W.wS1_18[b] = nS1; changed = true; W.used_mask |= 7u; }
        if (nCh != W.wCh18[b])  { W.wCh18[b]  = nCh; changed = true; W.used_mask |= 7u; }
        if (nE  != W.wE14[b])   { W.wE14[b]   = nE;  changed = true; W.used_mask |= 7u; }
        if (nM  != W.wMaj18[b]) { W.wMaj18[b] = nM;  changed = true; W.used_mask |= 7u; }
      }
    }

    if (!changed) break;
  }

  W.sat = true;
  return true;
}

bool ShaProp::run_r18() {
  const uint8_t dmask = r18.dirty;
  if (!dmask) return false;
  r18.dirty = 0;
  const uint64_t t0 = ticks();
  stats.r18_evals++;

  const uint8_t full_mask = (uint8_t) ((r18.has_1a ? 1u : 0u)
                                     | (r18.has_1b ? 2u : 0u)
                                     | (r18.has_1c ? 4u : 0u));
  // Run only the dirty sub-DFA(s); include 1C whenever both 1A and 1B are active
  uint8_t run_mask = (uint8_t) (dmask & full_mask);
  if (r18.has_1c && (run_mask != 0)) run_mask = full_mask;
  if (!run_mask) {
    stats.r18_ticks += ticks() - t0;
    return false;
  }
  const bool need_bwd = !opt.r18_conflict_only;
  R18Work W;
  r18_eval_core(r18, mask.data(), run_mask, need_bwd, W);
  if (!W.gate_ok) {
    stats.r18_ticks += ticks() - t0;
    return false;
  }
  if (!W.sat) {
    stats.r18_confl++;
    conflict_r18(W.used_mask ? W.used_mask : run_mask);
    stats.r18_ticks += ticks() - t0;
    return true;
  }
  if (!need_bwd) {
    stats.r18_ticks += ticks() - t0;
    return false;
  }

  const size_t before = pending.size();
  Desc d_r18;
  d_r18.type = RD_R18_DFA;
  d_r18.aux = W.used_mask ? W.used_mask : run_mask;
  const Mask *msk = mask.data();
  for (int b = 0; b < 32; b++) {
    if (W.wA14[b] != msk[r18.A14[b]]) emit(r18.A14[b], W.wA14[b], d_r18);
  }
  if (run_mask & 1u) {
    for (int b = 0; b < 32; b++) {
      if (W.wA17[b]   != msk[r18.A17[b]])    emit(r18.A17[b],    W.wA17[b],   d_r18);
      if (W.wA16[b]   != msk[r18.A16[b]])    emit(r18.A16[b],    W.wA16[b],   d_r18);
      if (W.wA15[b]   != msk[r18.A15[b]])    emit(r18.A15[b],    W.wA15[b],   d_r18);
      if (W.wMaj18[b] != msk[r18.Maj_18[b]]) emit(r18.Maj_18[b], W.wMaj18[b], d_r18);
    }
  }
  if (run_mask & 2u) {
    for (int b = 0; b < 32; b++) {
      if (W.wE17[b]   != msk[r18.E17[b]])   emit(r18.E17[b],   W.wE17[b],   d_r18);
      if (W.wE16[b]   != msk[r18.E16[b]])   emit(r18.E16[b],   W.wE16[b],   d_r18);
      if (W.wE15[b]   != msk[r18.E15[b]])   emit(r18.E15[b],   W.wE15[b],   d_r18);
      if (W.wE14[b]   != msk[r18.E14[b]])   emit(r18.E14[b],   W.wE14[b],   d_r18);
      if (W.wS1_18[b] != msk[r18.S1_18[b]]) emit(r18.S1_18[b], W.wS1_18[b], d_r18);
      if (W.wCh18[b]  != msk[r18.Ch_18[b]]) emit(r18.Ch_18[b], W.wCh18[b],  d_r18);
    }
  }
  const size_t emitted = pending.size() - before;
  stats.r18_props += emitted;
  stats.r18_ticks += ticks() - t0;
  return emitted > 0;
}

void ShaProp::conflict_r18(uint8_t used_mask) {
  const uint64_t t0 = ticks();
  explain_tl.clear();
  explain_r18(0, used_mask, explain_tl);
  if (__builtin_expect(need_wf, 0)) wf_eng.on_conflict_lits(explain_tl, stats.wf);
  if (__builtin_expect(opt.sw.mode != SW_NONE, 0)) sw_eng.on_conflict_lits(explain_tl);
  if (__builtin_expect(opt.seismic.active(), 0)) seismic_eng.on_conflict_lits(explain_tl, true, stats.seismic);
  finish_conflict(explain_tl);
  stats.ticks_explain += ticks() - t0;
}

void ShaProp::explain_r18(int target, uint8_t used_mask, std::vector<int> &true_lits) {
  const int tv = target < 0 ? -target : target;
  uint32_t bound = UINT32_MAX;
  int tpb = -1;
  Mask forbidden = M_ALL;
  if (target) {
    bound = reason_bound(val[tv], target > 0 ? 1 : -1, stamp[tv]);
    const int code = M.var_pb[tv];
    tpb = code >> 2;
    forbidden = ROLE_MASK[code & 3][target > 0 ? 0 : 1];
  }

  struct RCell { int pb; int var[3]; uint32_t st[3]; Mask rmask[3]; uint8_t cnt; uint8_t keep; uint8_t wgrp; };
  std::vector<RCell> cells;
  cells.reserve(392);
  auto add_pb = [&](int pb, uint8_t wgrp) {
    if (pb <= 0 || r18.jpb_idx[(size_t) pb] >= 0) return;
    r18.jpb_idx[(size_t) pb] = (int) cells.size();
    RCell c{};
    c.pb = pb;
    c.wgrp = wgrp;
    const PairBit &p = M.pb[(size_t) pb];
    const int vars[3] = {p.f, p.g, p.d};
    Mask cur = M.base[(size_t) pb];
    for (int r = 0; r < 3; r++) {
      const int v = vars[r];
      if (!v || v == tv || !val[v] || stamp[v] >= bound) continue;
      const Mask rm = ROLE_MASK[r][val[v] > 0];
      c.var[c.cnt] = v;
      c.st[c.cnt] = stamp[v];
      c.rmask[c.cnt] = rm;
      c.keep |= (uint8_t) (1u << c.cnt);
      c.cnt++;
      cur &= rm;
    }
    r18.jmask[(size_t) pb] = cur;
    cells.push_back(c);
  };
  auto add_word = [&](const WordPB &w, uint8_t wgrp) {
    for (int j = 0; j < 32; j++) add_pb(w[j], wgrp);
  };

  const uint8_t full_mask = (uint8_t) ((r18.has_1a ? 1u : 0u)
                                     | (r18.has_1b ? 2u : 0u)
                                     | (r18.has_1c ? 4u : 0u));
  if (r18.has_1a) {
    add_word(r18.C_H, 0);
    add_word(r18.A17, 1); add_word(r18.A16, 2); add_word(r18.A15, 3); add_word(r18.Maj_18, 4);
  }
  add_word(r18.A14, 5);
  if (r18.has_1b) {
    add_word(r18.E17, 6); add_word(r18.E16, 7); add_word(r18.E15, 8);
    add_word(r18.E14, 9); add_word(r18.S1_18, 10); add_word(r18.Ch_18, 11);
  }
  if (tpb > 0) add_pb(tpb, 0);

  R18Work W;
  uint8_t eff_mask = (uint8_t) (used_mask & full_mask);
  if (!eff_mask) eff_mask = full_mask;
  const bool ex_need_bwd = (target != 0) || !opt.r18_conflict_only;
  auto holds_m = [&](uint8_t um) -> bool {
    stats.explain_filter_calls++;
    Mask saved = 0;
    if (tpb > 0) {
      saved = r18.jmask[(size_t) tpb];
      r18.jmask[(size_t) tpb] = (Mask) (saved & forbidden);
    }
    r18_eval_core(r18, r18.jmask.data(), um, ex_need_bwd, W);
    const bool ok = W.gate_ok && !W.sat;
    if (tpb > 0) r18.jmask[(size_t) tpb] = saved;
    return ok;
  };

  // Narrow eff_mask to smallest reproducing sub-DFA (1A alone, 1B alone, or full)
  if (r18.has_1a && holds_m(1u)) eff_mask = 1u;
  else if (r18.has_1b && holds_m(2u)) eff_mask = 2u;
  else if (!holds_m(eff_mask)) {
    eff_mask = full_mask;
    if (!holds_m(eff_mask)) {
      for (const RCell &c : cells) {
        r18.jpb_idx[(size_t) c.pb] = -1;
        r18.jmask[(size_t) c.pb] = M.base[(size_t) c.pb];
      }
      die("r18 reason does not reproduce");
    }
  }

  auto holds = [&]() -> bool { return holds_m(eff_mask); };

  if (opt.minimize) {
    const uint32_t lvl0_lim = lim.empty() ? 0u : lim[0];
    std::vector<uint8_t> saved_keep(cells.size());
    std::vector<Mask> saved_mask(cells.size());
    for (int wg = 11; wg >= 1; wg--) {
      bool any_in = false;
      for (size_t u = 0; u < cells.size(); u++) {
        if (cells[u].wgrp == wg && cells[u].keep) { any_in = true; break; }
      }
      if (!any_in) continue;
      for (size_t u = 0; u < cells.size(); u++) {
        if (cells[u].wgrp == wg) {
          saved_keep[u] = cells[u].keep;
          saved_mask[u] = r18.jmask[(size_t) cells[u].pb];
          uint8_t keep0 = 0;
          Mask nm = M.base[(size_t) cells[u].pb];
          for (int i = 0; i < cells[u].cnt; i++) {
            if (((cells[u].keep >> i) & 1u) && lvl0_lim > 0 && cells[u].st[i] <= lvl0_lim) {
              keep0 |= (uint8_t) (1u << i);
              nm &= cells[u].rmask[i];
            }
          }
          cells[u].keep = keep0;
          r18.jmask[(size_t) cells[u].pb] = nm;
        }
      }
      if (!holds()) {
        for (size_t u = 0; u < cells.size(); u++) {
          if (cells[u].wgrp == wg) {
            cells[u].keep = saved_keep[u];
            r18.jmask[(size_t) cells[u].pb] = saved_mask[u];
          }
        }
      }
    }

    std::vector<uint64_t> order;
    order.reserve(cells.size() * 2);
    for (size_t u = 0; u < cells.size(); u++) {
      if (!cells[u].keep) continue;
      for (int i = 0; i < cells[u].cnt; i++) {
        if (!((cells[u].keep >> i) & 1u)) continue;
        if (lvl0_lim > 0 && cells[u].st[i] <= lvl0_lim) continue;
        order.push_back(((uint64_t) cells[u].st[i] << 16) | ((uint64_t) u << 2) | (uint64_t) i);
      }
    }
    stats.reason_lits_before += order.size();
    std::sort(order.begin(), order.end(), std::greater<uint64_t>());
    for (uint64_t key : order) {
      const size_t u = (size_t) ((key >> 2) & 0x3FFFu);
      const int i = (int) (key & 3u);
      RCell &c = cells[u];
      const uint8_t bit = (uint8_t) (1u << i);
      const Mask old = r18.jmask[(size_t) c.pb];
      c.keep &= (uint8_t) ~bit;
      Mask nm = M.base[(size_t) c.pb];
      if (c.keep & 1) nm &= c.rmask[0];
      if (c.keep & 2) nm &= c.rmask[1];
      if (c.keep & 4) nm &= c.rmask[2];
      if (nm == old) continue;
      r18.jmask[(size_t) c.pb] = nm;
      if (!holds()) {
        c.keep |= bit;
        r18.jmask[(size_t) c.pb] = old;
      }
    }
  }

  for (const RCell &c : cells) {
    uint8_t km = c.keep;
    while (km) {
      const int i = __builtin_ctz((unsigned) km);
      km &= (uint8_t) (km - 1);
      const int v = c.var[i];
      true_lits.push_back(val[v] > 0 ? v : -v);
    }
    r18.jpb_idx[(size_t) c.pb] = -1;
    r18.jmask[(size_t) c.pb] = M.base[(size_t) c.pb];
  }
  if (!target && true_lits.empty() && trail_sz > 0) {
    const int v0 = trail_buf[0];
    true_lits.push_back(val[v0] > 0 ? v0 : -v0);
  }
}

// ---------------------------------------------------------------------------
// Exact 256-Byte 2,048-State M9 Tuple Bitset Propagator (--m9-exact-2048)
// ---------------------------------------------------------------------------
static constexpr uint32_t M9EX_DE9_ADD = 0x13102040u;
static constexpr uint32_t M9EX_DA9_ADD = 0x33142240u;
static constexpr uint32_t M9EX_ME9_ACT_MASK =
    (1u << 7) | (1u << 14) | (1u << 21) | (1u << 25) | (1u << 26) | (1u << 29) | (1u << 31);
static constexpr uint32_t M9EX_MA9_ACT_MASK =
    M9EX_ME9_ACT_MASK | (1u << 10) | (1u << 19) | (1u << 30);
static constexpr uint32_t M9EX_S1_ACT_MASK = (1u << 6) | (1u << 20) | (1u << 25);
static constexpr uint32_t M9EX_S0_ACT_MASK = (1u << 9) | (1u << 18) | (1u << 29);
static constexpr uint32_t M9EX_W16_ACT_MASK = (1u << 13) | (1u << 24) | (1u << 28);
static constexpr int M9EX_E_ME9_BIT[7] = {7, 14, 21, 25, 26, 29, 31};
static constexpr int M9EX_A_MA9_BIT[3] = {10, 19, 30};
static constexpr int M9EX_S1_BIT[3]    = {6, 20, 25};
static constexpr int M9EX_S1_EIDX[3]   = {0, 2, 4};
static constexpr int M9EX_W16_BIT[3]   = {13, 24, 28};
static constexpr int M9EX_W16_EIDX[3]  = {1, 3, 5};
static constexpr int M9EX_S0_BIT[3]    = {9, 18, 29};

static bool m9_model_has_S0(const Model &M, const WordPB &outw, const WordPB &inw) {
  for (int j = 0; j < 32; j++) {
    const int a = inw[(j + 2) & 31], b = inw[(j + 13) & 31], c = inw[(j + 22) & 31], o = outw[j];
    bool found = false;
    for (const Fn3Col &col : M.cols) {
      if (col.fn != FN_XOR3 || col.out != o) continue;
      const int x = col.in[0], y = col.in[1], z = col.in[2];
      if ((x == a && ((y == b && z == c) || (y == c && z == b))) ||
          (x == b && ((y == a && z == c) || (y == c && z == a))) ||
          (x == c && ((y == a && z == b) || (y == b && z == a)))) {
        found = true; break;
      }
    }
    if (!found) return false;
  }
  return true;
}

void ShaProp::m9ex_init() {
  m9ex.active = false;
  m9ex.has_r13 = false;
  m9ex.has_s1_10 = false;
  m9ex.has_s0_10 = false;
  if (!M.is_quotient || M.q_words.empty()) return;
  auto get_w = [&](const char *nm, WordPB &out) -> bool {
    auto it = M.q_words.find(nm);
    if (it == M.q_words.end()) return false;
    out = it->second;
    return true;
  };
  if (!get_w("E9", m9ex.E9) || !get_w("A9", m9ex.A9) ||
      !get_w("Me9_cf", m9ex.Me9_cf) || !get_w("Ma9_cf", m9ex.Ma9_cf) ||
      !get_w("C_DE9ADD", m9ex.C_DE9ADD) || !get_w("C_DA9ADD", m9ex.C_DA9ADD) ||
      !get_w("S1_9", m9ex.S1_9) || !get_w("S0_9", m9ex.S0_9) || !get_w("W16", m9ex.W16) ||
      !get_w("Flg31_ch9", m9ex.Flg31_ch9) || !get_w("Flg31_maj9", m9ex.Flg31_maj9))
    return;

  // Strictly verify ALL 4 core M9 algebraic equations in M.deltas!
  if (!m9_model_has_delta(M, {{m9ex.E9, false}, {m9ex.C_DE9ADD, false}, {m9ex.Me9_cf, true}}))
    return;
  if (!m9_model_has_delta(M, {{m9ex.A9, false}, {m9ex.C_DA9ADD, false}, {m9ex.Ma9_cf, true}}))
    return;
  if (!m9_model_has_delta(M, {{m9ex.E9, false}, {m9ex.S1_9, true}, {m9ex.W16, true}, {m9ex.Flg31_ch9, true}}))
    return;
  if (!m9_model_has_delta(M, {{m9ex.A9, false}, {m9ex.E9, true}, {m9ex.S0_9, true}, {m9ex.Flg31_maj9, true}}))
    return;

  // Optional strictly verified R13, S1_10(E9), and S0_10(A9) couplings
  if (get_w("E13", m9ex.E13) && get_w("S1_13", m9ex.S1_13) && get_w("Ch_13", m9ex.Ch_13) &&
      m9_model_has_delta(M, {{m9ex.E13, false}, {m9ex.A9, true}, {m9ex.E9, true},
                             {m9ex.S1_13, true}, {m9ex.Ch_13, true}})) {
    m9ex.has_r13 = true;
  }
  if (get_w("S1_10", m9ex.S1_10) && m9_model_has_S1(M, m9ex.S1_10, m9ex.E9))
    m9ex.has_s1_10 = true;
  if (get_w("S0_10", m9ex.S0_10) && m9_model_has_S0(M, m9ex.S0_10, m9ex.A9))
    m9ex.has_s0_10 = true;

  // Precompute 128-state dE9 tables and 2048-state (dA9, dA9+dE9) bitsets
  for (int b = 0; b < 32; b++) {
    m9ex.de9_bit[b] = {0, 0}; m9ex.de9_nbit[b] = {0, 0};
    m9ex.da9_bit[b] = {};     m9ex.da9_nbit[b] = {};
    m9ex.sum_ae_one[b] = {};  m9ex.sum_ae_zero[b] = {};
  }
  for (int i = 0; i < 7; i++) { m9ex.e_basis_one[i] = {0, 0}; m9ex.e_basis_zero[i] = {0, 0}; }
  for (int i = 0; i < 4; i++) { m9ex.a_basis_one[i] = 0;      m9ex.a_basis_zero[i] = 0; }

  uint32_t de9_tbl[128];
  for (int e = 0; e < 128; e++) {
    uint32_t me9 = 0;
    for (int i = 0; i < 7; i++) {
      const bool on = ((e >> i) & 1) != 0;
      if (on) me9 |= (1u << M9EX_E_ME9_BIT[i]);
      if (e < 64) {
        if (on) m9ex.e_basis_one[i].lo |= (1ULL << e);
        else    m9ex.e_basis_zero[i].lo |= (1ULL << e);
      } else {
        if (on) m9ex.e_basis_one[i].hi |= (1ULL << (e - 64));
        else    m9ex.e_basis_zero[i].hi |= (1ULL << (e - 64));
      }
    }
    const uint32_t de9 = me9 - M9EX_DE9_ADD;
    de9_tbl[e] = de9;
    for (int b = 0; b < 32; b++) {
      const bool on = ((de9 >> b) & 1u) != 0;
      if (e < 64) {
        if (on) m9ex.de9_bit[b].lo |= (1ULL << e);
        else    m9ex.de9_nbit[b].lo |= (1ULL << e);
      } else {
        if (on) m9ex.de9_bit[b].hi |= (1ULL << (e - 64));
        else    m9ex.de9_nbit[b].hi |= (1ULL << (e - 64));
      }
    }
  }

  for (int a = 0; a < 16; a++) {
    for (int i = 0; i < 4; i++) {
      if ((a >> i) & 1) m9ex.a_basis_one[i]  |= (uint16_t) (1u << a);
      else              m9ex.a_basis_zero[i] |= (uint16_t) (1u << a);
    }
    const uint32_t a_add = (((uint32_t) ((a >> 0) & 1)) << 10)
                         | (((uint32_t) ((a >> 1) & 1)) << 19)
                         | (((uint32_t) ((a >> 2) & 1)) << 30);
    const uint32_t flg_maj = (uint32_t) ((a >> 3) & 1);
    for (int e = 0; e < 128; e++) {
      const int s = (a << 7) | e;
      uint32_t me9_lo6 = 0;
      for (int i = 0; i < 6; i++)
        if ((e >> i) & 1) me9_lo6 |= (1u << M9EX_E_ME9_BIT[i]);
      const uint32_t flg_ch = (uint32_t) ((e >> 6) & 1);
      const uint32_t ma9 = me9_lo6 | a_add | ((flg_ch ^ flg_maj) << 31);
      const uint32_t da9 = ma9 - M9EX_DA9_ADD;
      const uint32_t sum_ae = da9 + de9_tbl[e];
      for (int b = 0; b < 32; b++) {
        if ((da9 >> b) & 1u) m9ex.da9_bit[b].set_bit(s);
        else                 m9ex.da9_nbit[b].set_bit(s);
        if ((sum_ae >> b) & 1u) m9ex.sum_ae_one[b].set_bit(s);
        else                    m9ex.sum_ae_zero[b].set_bit(s);
      }
    }
  }

  m9ex.pb_watch.assign(M.pb.size(), 0);
  auto watch_word = [&](const WordPB &w) {
    for (int j = 0; j < 32; j++)
      if (w[j] > 0 && (size_t) w[j] < m9ex.pb_watch.size()) m9ex.pb_watch[(size_t) w[j]] = 1;
  };
  watch_word(m9ex.E9); watch_word(m9ex.A9);
  watch_word(m9ex.Me9_cf); watch_word(m9ex.Ma9_cf);
  watch_word(m9ex.C_DE9ADD); watch_word(m9ex.C_DA9ADD);
  watch_word(m9ex.S1_9); watch_word(m9ex.S0_9); watch_word(m9ex.W16);
  watch_word(m9ex.Flg31_ch9); watch_word(m9ex.Flg31_maj9);
  if (m9ex.has_r13) { watch_word(m9ex.E13); watch_word(m9ex.S1_13); watch_word(m9ex.Ch_13); }
  if (m9ex.has_s1_10) watch_word(m9ex.S1_10);
  if (m9ex.has_s0_10) watch_word(m9ex.S0_10);

  m9ex.jmask = M.base;
  m9ex.jpb_idx.assign(M.pb.size(), -1);
  m9ex.active = true;
  m9ex.dirty = true;
  printf("c m9-exact-2048: exact 2048-state M9 tuple bitset propagator ACTIVE (r13=%d s1_10=%d s0_10=%d conflict_only=%d)\n",
         m9ex.has_r13 ? 1 : 0, m9ex.has_s1_10 ? 1 : 0, m9ex.has_s0_10 ? 1 : 0,
         opt.m9_exact_conflict_only ? 1 : 0);
}

struct M9ExWork {
  bool gate_ok = false;
  bool sat = true;
  uint8_t used_flags = 0; // bit 0: R13, bit 1: S1_10, bit 2: S0_10
  ShaProp::U2048 alive{};
  ShaProp::U128 e_live{};
  uint16_t a_live = 0;
  Mask nmE9[32]{};
  Mask nmA9[32]{};
  Mask nmS1_10[32]{};
  Mask nmS0_10[32]{};
};

static bool m9ex_eval_core(const ShaProp::M9Exact2048State &S, const Mask * __restrict__ msk,
                           uint8_t opt_flags, bool need_bwd, M9ExWork &W) {
  using U128 = ShaProp::U128;
  using U2048 = ShaProp::U2048;
  W.gate_ok = false;
  W.sat = true;
  W.used_flags = 0;
  const bool use_r13   = ((opt_flags & 1u) != 0) && S.has_r13;
  const bool use_s1_10 = ((opt_flags & 2u) != 0) && S.has_s1_10;
  const bool use_s0_10 = ((opt_flags & 4u) != 0) && S.has_s0_10;

  // 100% Soundness Gate: verify constants and structural flip masks in msk!
  for (int b = 0; b < 32; b++) {
    const Mask exp_de = ((M9EX_DE9_ADD >> b) & 1u) ? 0x4u : 0x1u;
    const Mask exp_da = ((M9EX_DA9_ADD >> b) & 1u) ? 0x4u : 0x1u;
    if (msk[S.C_DE9ADD[b]] != exp_de) return true;
    if (msk[S.C_DA9ADD[b]] != exp_da) return true;
    const Mask mme = msk[S.Me9_cf[b]];
    if ((M9EX_ME9_ACT_MASK >> b) & 1u) { if (mme & ~0x5u) return true; }
    else { if (mme != 0x1u) return true; }
    const Mask mma = msk[S.Ma9_cf[b]];
    if ((M9EX_MA9_ACT_MASK >> b) & 1u) { if (mma & ~0x5u) return true; }
    else { if (mma != 0x1u) return true; }
    const Mask mfc = msk[S.Flg31_ch9[b]];
    const Mask mfm = msk[S.Flg31_maj9[b]];
    if (b == 31) {
      if ((mfc & ~0x5u) || (mfm & ~0x5u)) return true;
    } else {
      if (mfc != 0x1u || mfm != 0x1u) return true;
    }
    const Mask ms1 = msk[S.S1_9[b]];
    if ((M9EX_S1_ACT_MASK >> b) & 1u) { if (ms1 & ~0x6u) return true; }
    else { if (ms1 & ~0x9u) return true; }
    const Mask ms0 = msk[S.S0_9[b]];
    if ((M9EX_S0_ACT_MASK >> b) & 1u) { if (ms0 & ~0x6u) return true; }
    else { if (ms0 & ~0x9u) return true; }
    const Mask mw = msk[S.W16[b]];
    if ((M9EX_W16_ACT_MASK >> b) & 1u) { if (mw & ~0x6u) return true; }
    else { if (mw & ~0x9u) return true; }
  }
  W.gate_ok = true;

  // Stage A: Filter 128 e-states and 16 a-states from all 11 basis words
  U128 e_alive = {~0ULL, ~0ULL};
  for (int i = 0; i < 7; i++) {
    const Mask mm = msk[S.Me9_cf[M9EX_E_ME9_BIT[i]]];
    if (!(mm & 0x1u)) e_alive &= S.e_basis_one[i];
    if (!(mm & 0x4u)) e_alive &= S.e_basis_zero[i];
  }
  for (int i = 0; i < 6; i++) {
    const Mask mm = msk[S.Ma9_cf[M9EX_E_ME9_BIT[i]]];
    if (!(mm & 0x1u)) e_alive &= S.e_basis_one[i];
    if (!(mm & 0x4u)) e_alive &= S.e_basis_zero[i];
  }
  {
    const Mask mfc = msk[S.Flg31_ch9[31]];
    if (!(mfc & 0x1u)) e_alive &= S.e_basis_one[6];
    if (!(mfc & 0x4u)) e_alive &= S.e_basis_zero[6];
  }
  for (int k = 0; k < 3; k++) {
    const Mask ms1 = msk[S.S1_9[M9EX_S1_BIT[k]]];
    const int ei = M9EX_S1_EIDX[k];
    if (!(ms1 & 0x2u)) e_alive &= S.e_basis_one[ei];
    if (!(ms1 & 0x4u)) e_alive &= S.e_basis_zero[ei];
    const Mask mw = msk[S.W16[M9EX_W16_BIT[k]]];
    const int wi = M9EX_W16_EIDX[k];
    if (!(mw & 0x2u)) e_alive &= S.e_basis_one[wi];
    if (!(mw & 0x4u)) e_alive &= S.e_basis_zero[wi];
  }
  if (e_alive.empty()) { W.sat = false; return false; }

  uint16_t a_alive = 0xFFFFu;
  for (int k = 0; k < 3; k++) {
    const Mask mma = msk[S.Ma9_cf[M9EX_A_MA9_BIT[k]]];
    if (!(mma & 0x1u)) a_alive &= S.a_basis_one[k];
    if (!(mma & 0x4u)) a_alive &= S.a_basis_zero[k];
    const Mask ms0 = msk[S.S0_9[M9EX_S0_BIT[k]]];
    if (!(ms0 & 0x2u)) a_alive &= S.a_basis_one[k];
    if (!(ms0 & 0x4u)) a_alive &= S.a_basis_zero[k];
  }
  {
    const Mask mfm = msk[S.Flg31_maj9[31]];
    if (!(mfm & 0x1u)) a_alive &= S.a_basis_one[3];
    if (!(mfm & 0x4u)) a_alive &= S.a_basis_zero[3];
  }
  if (!a_alive) { W.sat = false; return false; }

  // Fast-skip checks for E9, A9, S1_10, S0_10
  bool any_e9_nonF = false, any_a9_nonF = false;
  uint32_t s1_nonF = 0, s0_nonF = 0;
  for (int b = 0; b < 32; b++) {
    if (msk[S.E9[b]] != 0xFu) any_e9_nonF = true;
    if (msk[S.A9[b]] != 0xFu) any_a9_nonF = true;
    if (use_s1_10 && msk[S.S1_10[b]] != 0xFu) s1_nonF |= (1u << b);
    if (use_s0_10 && msk[S.S0_10[b]] != 0xFu) s0_nonF |= (1u << b);
  }

  // Stage B: Exact 32-bit E9L + dE9[e] == E9R carry DP on 128 e-states + S1_10(E9) filter!
  U128 ef0[33], ef1[33];
  const bool run_e9 = any_e9_nonF || (s1_nonF != 0) || need_bwd;
  if (run_e9) {
    ef0[0] = e_alive;
    ef1[0] = {0, 0};
    for (int b = 0; b < 32; b++) {
      const Mask me = msk[S.E9[b]];
      const U128 &D = S.de9_bit[b];
      const U128 &ND = S.de9_nbit[b];
      U128 nf0 = {0, 0}, nf1 = {0, 0};
      if (me & 0x9u) { nf0 |= ef0[b] & ND; nf1 |= ef1[b] & D; }
      if (me & 0x4u) { nf0 |= (ef1[b] & ND) | (ef0[b] & D); }
      if (me & 0x2u) { nf1 |= (ef1[b] & ND) | (ef0[b] & D); }
      ef0[b + 1] = nf0;
      ef1[b + 1] = nf1;
    }
    e_alive = ef0[32] | ef1[32];
    if (e_alive.empty()) { W.sat = false; return false; }

    if (s1_nonF != 0) {
      U128 e9_k[32][4];
      U128 b0n = e_alive, b1n = e_alive;
      for (int b = 31; b >= 0; b--) {
        const Mask me = msk[S.E9[b]];
        const U128 &D = S.de9_bit[b], &ND = S.de9_nbit[b];
        U128 b0c = {0, 0}, b1c = {0, 0};
        if (me & 0x9u) { b0c |= b0n & ND; b1c |= b1n & D; }
        if (me & 0x4u) { b0c |= b0n & D;  b1c |= b0n & ND; }
        if (me & 0x2u) { b0c |= b1n & D;  b1c |= b1n & ND; }
        const U128 ok0_in = ef0[b] & b0c, ok1_in = ef1[b] & b1c;
        const U128 ok0_out = ef0[b + 1] & b0n, ok1_out = ef1[b + 1] & b1n;
        const U128 eq = (ok0_in & ND & ok0_out) | (ok1_in & D & ok1_out);
        const U128 ne = (ok1_in & ND) | (ok0_in & D);
        e9_k[b][0] = (me & 1u) ? eq : U128{0, 0};
        e9_k[b][3] = (me & 8u) ? eq : U128{0, 0};
        e9_k[b][1] = (me & 2u) ? (ne & ok1_out) : U128{0, 0};
        e9_k[b][2] = (me & 4u) ? (ne & ok0_out) : U128{0, 0};
        b0n = b0c; b1n = b1c;
      }
      for (uint32_t bm = s1_nonF; bm; bm &= bm - 1) {
        const int b = __builtin_ctz(bm);
        U128 tmp[4], s1[4];
        m9_xor2_128(e9_k[(b + 6) & 31], e9_k[(b + 11) & 31], tmp);
        m9_xor2_128(tmp, e9_k[(b + 25) & 31], s1);
        const Mask mS1 = msk[S.S1_10[b]];
        U128 ok = {0, 0};
        if (mS1 & 1u) ok |= s1[0];
        if (mS1 & 2u) ok |= s1[1];
        if (mS1 & 4u) ok |= s1[2];
        if (mS1 & 8u) ok |= s1[3];
        const U128 ne = e_alive & ok;
        if (ne.lo != e_alive.lo || ne.hi != e_alive.hi) {
          W.used_flags |= 2u;
          e_alive = ne;
          if (e_alive.empty()) { W.sat = false; return false; }
        }
      }
    }
  }

  // Stage C: Expand (e_alive, a_alive) into 256-byte U2048 alive + apply Ma9_cf[31] == m6 ^ a3
  U2048 alive{};
  const Mask mma31 = msk[S.Ma9_cf[31]];
  const bool allow_ma31_0 = (mma31 & 0x1u) != 0;
  const bool allow_ma31_1 = (mma31 & 0x4u) != 0;
  uint64_t any_c = 0;
  for (int a = 0; a < 16; a++) {
    if (!((a_alive >> a) & 1u)) continue;
    const int a3 = (a >> 3) & 1;
    const bool keep_lo = a3 ? allow_ma31_1 : allow_ma31_0;
    const bool keep_hi = a3 ? allow_ma31_0 : allow_ma31_1;
    alive.w[2 * a]     = keep_lo ? e_alive.lo : 0ULL;
    alive.w[2 * a + 1] = keep_hi ? e_alive.hi : 0ULL;
    any_c |= alive.w[2 * a] | alive.w[2 * a + 1];
  }
  if (!any_c) { W.sat = false; return false; }

  // Stage D: Optional R13 coupling (+dE13 - dS1_13 - dCh_13 == dA9 + dE9)
  if (use_r13) {
    bool any_r13_nonF = false;
    for (int b = 0; b < 32; b++) {
      if ((msk[S.E13[b]] & msk[S.S1_13[b]] & msk[S.Ch_13[b]]) != 0xFu) { any_r13_nonF = true; break; }
    }
    if (any_r13_nonF) {
      uint8_t t13[32];
      for (int b = 0; b < 32; b++) t13[b] = 3u;
      const WordPB *ws[3] = {&S.E13, &S.S1_13, &S.Ch_13};
      const uint8_t pr[3] = {1u, 0u, 0u};
      bool tight = false;
      f1_diff_dp_intersect(msk, 3, ws, pr, t13, tight);
      if (tight) {
        for (int b = 0; b < 32; b++) {
          if (t13[b] == 0u) { W.used_flags |= 1u; W.sat = false; return false; }
          if (t13[b] == 1u) {
            uint64_t diff = 0, any = 0;
            for (int i = 0; i < 32; i++) {
              const uint64_t nw = alive.w[i] & S.sum_ae_zero[b].w[i];
              diff |= alive.w[i] ^ nw;
              alive.w[i] = nw;
              any |= nw;
            }
            if (diff) W.used_flags |= 1u;
            if (!any) { W.sat = false; return false; }
          } else if (t13[b] == 2u) {
            uint64_t diff = 0, any = 0;
            for (int i = 0; i < 32; i++) {
              const uint64_t nw = alive.w[i] & S.sum_ae_one[b].w[i];
              diff |= alive.w[i] ^ nw;
              alive.w[i] = nw;
              any |= nw;
            }
            if (diff) W.used_flags |= 1u;
            if (!any) { W.sat = false; return false; }
          }
        }
      }
    }
  }

  // Stage E: Exact 32-bit A9L + dA9[s] == A9R carry DP + S0_10(A9) block-by-block!
  U128 e_live = {0, 0};
  uint16_t a_live = 0;
  const bool run_a9 = any_a9_nonF || (s0_nonF != 0) || need_bwd;
  if (!run_a9) {
    for (int a = 0; a < 16; a++) {
      U128 blk = {alive.w[2 * a], alive.w[2 * a + 1]};
      if (blk.empty()) continue;
      a_live |= (uint16_t) (1u << a);
      e_live |= blk;
    }
  } else {
    if (need_bwd) {
      for (int b = 0; b < 32; b++) {
        W.nmA9[b] = 0;
        W.nmS0_10[b] = 0;
      }
    }
    const bool need_a9k = (s0_nonF != 0) || need_bwd;
    U128 af0[33], af1[33];
    U128 a9_k[32][4];
    for (int a = 0; a < 16; a++) {
      U128 blk = {alive.w[2 * a], alive.w[2 * a + 1]};
      if (blk.empty()) continue;
      af0[0] = blk;
      af1[0] = {0, 0};
      for (int b = 0; b < 32; b++) {
        const Mask ma = msk[S.A9[b]];
        const U128 D  = {S.da9_bit[b].w[2 * a],  S.da9_bit[b].w[2 * a + 1]};
        const U128 ND = {S.da9_nbit[b].w[2 * a], S.da9_nbit[b].w[2 * a + 1]};
        U128 nf0 = {0, 0}, nf1 = {0, 0};
        if (ma & 0x9u) { nf0 |= af0[b] & ND; nf1 |= af1[b] & D; }
        if (ma & 0x4u) { nf0 |= (af1[b] & ND) | (af0[b] & D); }
        if (ma & 0x2u) { nf1 |= (af1[b] & ND) | (af0[b] & D); }
        af0[b + 1] = nf0;
        af1[b + 1] = nf1;
      }
      U128 ok_a = af0[32] | af1[32];
      if (ok_a.empty()) { alive.w[2 * a] = alive.w[2 * a + 1] = 0ULL; continue; }

      if (need_a9k) {
        U128 b0n = ok_a, b1n = ok_a;
        for (int b = 31; b >= 0; b--) {
          const Mask ma = msk[S.A9[b]];
          const U128 D  = {S.da9_bit[b].w[2 * a],  S.da9_bit[b].w[2 * a + 1]};
          const U128 ND = {S.da9_nbit[b].w[2 * a], S.da9_nbit[b].w[2 * a + 1]};
          U128 b0c = {0, 0}, b1c = {0, 0};
          if (ma & 0x9u) { b0c |= b0n & ND; b1c |= b1n & D; }
          if (ma & 0x4u) { b0c |= b0n & D;  b1c |= b0n & ND; }
          if (ma & 0x2u) { b0c |= b1n & D;  b1c |= b1n & ND; }
          const U128 ok0_in = af0[b] & b0c, ok1_in = af1[b] & b1c;
          const U128 ok0_out = af0[b + 1] & b0n, ok1_out = af1[b + 1] & b1n;
          const U128 eq = (ok0_in & ND & ok0_out) | (ok1_in & D & ok1_out);
          const U128 ne = (ok1_in & ND) | (ok0_in & D);
          a9_k[b][0] = (ma & 1u) ? eq : U128{0, 0};
          a9_k[b][3] = (ma & 8u) ? eq : U128{0, 0};
          a9_k[b][1] = (ma & 2u) ? (ne & ok1_out) : U128{0, 0};
          a9_k[b][2] = (ma & 4u) ? (ne & ok0_out) : U128{0, 0};
          b0n = b0c; b1n = b1c;
        }
        if (s0_nonF != 0) {
          for (uint32_t bm = s0_nonF; bm; bm &= bm - 1) {
            const int b = __builtin_ctz(bm);
            U128 tmp[4], s0[4];
            m9_xor2_128(a9_k[(b + 2) & 31], a9_k[(b + 13) & 31], tmp);
            m9_xor2_128(tmp, a9_k[(b + 22) & 31], s0);
            const Mask mS0 = msk[S.S0_10[b]];
            U128 ok = {0, 0};
            if (mS0 & 1u) ok |= s0[0];
            if (mS0 & 2u) ok |= s0[1];
            if (mS0 & 4u) ok |= s0[2];
            if (mS0 & 8u) ok |= s0[3];
            const U128 na = ok_a & ok;
            if (na.lo != ok_a.lo || na.hi != ok_a.hi) {
              W.used_flags |= 4u;
              ok_a = na;
              if (ok_a.empty()) break;
            }
          }
          if (ok_a.empty()) { alive.w[2 * a] = alive.w[2 * a + 1] = 0ULL; continue; }
        }
        if (need_bwd) {
          for (int b = 0; b < 32; b++) {
            Mask mb = 0;
            if ((a9_k[b][0] & ok_a).any()) mb |= 1u;
            if ((a9_k[b][1] & ok_a).any()) mb |= 2u;
            if ((a9_k[b][2] & ok_a).any()) mb |= 4u;
            if ((a9_k[b][3] & ok_a).any()) mb |= 8u;
            W.nmA9[b] |= mb;
          }
          if (use_s0_10 && (any_a9_nonF || s0_nonF != 0)) {
            for (int b = 0; b < 32; b++) {
              U128 tmp[4], s0[4];
              m9_xor2_128(a9_k[(b + 2) & 31], a9_k[(b + 13) & 31], tmp);
              m9_xor2_128(tmp, a9_k[(b + 22) & 31], s0);
              const Mask mS0 = msk[S.S0_10[b]];
              Mask ms = 0;
              if ((mS0 & 1u) && (s0[0] & ok_a).any()) ms |= 1u;
              if ((mS0 & 2u) && (s0[1] & ok_a).any()) ms |= 2u;
              if ((mS0 & 4u) && (s0[2] & ok_a).any()) ms |= 4u;
              if ((mS0 & 8u) && (s0[3] & ok_a).any()) ms |= 8u;
              W.nmS0_10[b] |= ms;
            }
          }
        }
      }

      alive.w[2 * a]     = ok_a.lo;
      alive.w[2 * a + 1] = ok_a.hi;
      a_live |= (uint16_t) (1u << a);
      e_live |= ok_a;
    }
  }
  if (!a_live) { W.sat = false; return false; }

  W.alive = alive;
  W.e_live = e_live;
  W.a_live = a_live;

  // Stage F: Exact backward pass on E9 (128-bit) + S1_10(E9) projection when need_bwd is true
  if (need_bwd) {
    U128 e9_k[32][4];
    U128 b0_next = e_live, b1_next = e_live;
    for (int b = 31; b >= 0; b--) {
      const Mask me = msk[S.E9[b]];
      const U128 &D = S.de9_bit[b];
      const U128 &ND = S.de9_nbit[b];
      U128 b0_cur = {0, 0}, b1_cur = {0, 0};
      if (me & 0x9u) { b0_cur |= b0_next & ND; b1_cur |= b1_next & D; }
      if (me & 0x4u) { b0_cur |= b0_next & D;  b1_cur |= b0_next & ND; }
      if (me & 0x2u) { b0_cur |= b1_next & D;  b1_cur |= b1_next & ND; }
      const U128 ok0_in = ef0[b] & b0_cur;
      const U128 ok1_in = ef1[b] & b1_cur;
      const U128 ok0_out = ef0[b + 1] & b0_next;
      const U128 ok1_out = ef1[b + 1] & b1_next;
      const U128 eq = (ok0_in & ND & ok0_out) | (ok1_in & D & ok1_out);
      const U128 ne_in = (ok1_in & ND) | (ok0_in & D);
      e9_k[b][0] = (me & 0x1u) ? eq : U128{0, 0};
      e9_k[b][3] = (me & 0x8u) ? eq : U128{0, 0};
      e9_k[b][1] = (me & 0x2u) ? (ne_in & ok1_out) : U128{0, 0};
      e9_k[b][2] = (me & 0x4u) ? (ne_in & ok0_out) : U128{0, 0};
      Mask mbit = 0;
      if (e9_k[b][0].any()) mbit |= 0x1u;
      if (e9_k[b][1].any()) mbit |= 0x2u;
      if (e9_k[b][2].any()) mbit |= 0x4u;
      if (e9_k[b][3].any()) mbit |= 0x8u;
      if (!mbit) { W.sat = false; return false; }
      W.nmE9[b] = mbit;
      b0_next = b0_cur;
      b1_next = b1_cur;
    }
    if (use_s1_10) {
      for (int b = 0; b < 32; b++) {
        U128 tmp[4], s1[4];
        m9_xor2_128(e9_k[(b + 6) & 31], e9_k[(b + 11) & 31], tmp);
        m9_xor2_128(tmp, e9_k[(b + 25) & 31], s1);
        const Mask mS1 = msk[S.S1_10[b]];
        Mask ms = 0;
        if ((mS1 & 1u) && (s1[0] & e_live).any()) ms |= 1u;
        if ((mS1 & 2u) && (s1[1] & e_live).any()) ms |= 2u;
        if ((mS1 & 4u) && (s1[2] & e_live).any()) ms |= 4u;
        if ((mS1 & 8u) && (s1[3] & e_live).any()) ms |= 8u;
        W.nmS1_10[b] = ms;
      }
    }
  }

  W.sat = true;
  return true;
}

bool ShaProp::run_m9ex() {
  if (!m9ex.dirty) return false;
  m9ex.dirty = false;
  const uint64_t t0 = ticks();
  stats.m9ex_evals++;

  const uint8_t opt_flags = (uint8_t) ((m9ex.has_r13 ? 1u : 0u)
                                     | (m9ex.has_s1_10 ? 2u : 0u)
                                     | (m9ex.has_s0_10 ? 4u : 0u));
  M9ExWork W;
  const bool need_bwd = !opt.m9_exact_conflict_only;
  m9ex_eval_core(m9ex, mask.data(), opt_flags, need_bwd, W);
  if (!W.gate_ok) {
    stats.m9ex_ticks += ticks() - t0;
    return false;
  }
  if (!W.sat) {
    stats.m9ex_confl++;
    conflict_m9ex(W.used_flags);
    stats.m9ex_ticks += ticks() - t0;
    return true;
  }
  if (!need_bwd) {
    stats.m9ex_ticks += ticks() - t0;
    return false;
  }

  const size_t before = pending.size();
  Desc d_m9;
  d_m9.type = RD_M9_EX2048;
  d_m9.aux = W.used_flags;
  const Mask *msk = mask.data();

  // Emit on all 7 e-basis bits (Me9_cf, Ma9_cf[0..5], S1_9, W16, Flg31_ch9)
  for (int i = 0; i < 7; i++) {
    const bool has0 = (W.e_live & m9ex.e_basis_zero[i]).any();
    const bool has1 = (W.e_live & m9ex.e_basis_one[i]).any();
    const Mask cf_m = (Mask) ((has0 ? 0x1u : 0u) | (has1 ? 0x4u : 0u));
    const int pb_me = m9ex.Me9_cf[M9EX_E_ME9_BIT[i]];
    if ((msk[pb_me] & cf_m) != msk[pb_me]) emit(pb_me, (Mask) (msk[pb_me] & cf_m), d_m9);
    if (i < 6) {
      const int pb_ma = m9ex.Ma9_cf[M9EX_E_ME9_BIT[i]];
      if ((msk[pb_ma] & cf_m) != msk[pb_ma]) emit(pb_ma, (Mask) (msk[pb_ma] & cf_m), d_m9);
    } else {
      const int pb_fc = m9ex.Flg31_ch9[31];
      if ((msk[pb_fc] & cf_m) != msk[pb_fc]) emit(pb_fc, (Mask) (msk[pb_fc] & cf_m), d_m9);
    }
  }
  for (int k = 0; k < 3; k++) {
    const int ei = M9EX_S1_EIDX[k];
    const Mask s1_m = (Mask) (((W.e_live & m9ex.e_basis_zero[ei]).any() ? 0x2u : 0u)
                            | ((W.e_live & m9ex.e_basis_one[ei]).any()  ? 0x4u : 0u));
    const int pb_s1 = m9ex.S1_9[M9EX_S1_BIT[k]];
    if ((msk[pb_s1] & s1_m) != msk[pb_s1]) emit(pb_s1, (Mask) (msk[pb_s1] & s1_m), d_m9);

    const int wi = M9EX_W16_EIDX[k];
    const Mask w_m = (Mask) (((W.e_live & m9ex.e_basis_zero[wi]).any() ? 0x2u : 0u)
                           | ((W.e_live & m9ex.e_basis_one[wi]).any()  ? 0x4u : 0u));
    const int pb_w = m9ex.W16[M9EX_W16_BIT[k]];
    if ((msk[pb_w] & w_m) != msk[pb_w]) emit(pb_w, (Mask) (msk[pb_w] & w_m), d_m9);
  }

  // Emit on all 4 a-basis bits (Ma9_cf[10,19,30], S0_9[9,18,29], Flg31_maj9[31]) + Ma9_cf[31]
  for (int k = 0; k < 3; k++) {
    const bool has0 = (W.a_live & m9ex.a_basis_zero[k]) != 0;
    const bool has1 = (W.a_live & m9ex.a_basis_one[k]) != 0;
    const Mask cf_m = (Mask) ((has0 ? 0x1u : 0u) | (has1 ? 0x4u : 0u));
    const int pb_ma = m9ex.Ma9_cf[M9EX_A_MA9_BIT[k]];
    if ((msk[pb_ma] & cf_m) != msk[pb_ma]) emit(pb_ma, (Mask) (msk[pb_ma] & cf_m), d_m9);
    const Mask s0_m = (Mask) ((has0 ? 0x2u : 0u) | (has1 ? 0x4u : 0u));
    const int pb_s0 = m9ex.S0_9[M9EX_S0_BIT[k]];
    if ((msk[pb_s0] & s0_m) != msk[pb_s0]) emit(pb_s0, (Mask) (msk[pb_s0] & s0_m), d_m9);
  }
  {
    const bool has0 = (W.a_live & m9ex.a_basis_zero[3]) != 0;
    const bool has1 = (W.a_live & m9ex.a_basis_one[3]) != 0;
    const Mask fm_m = (Mask) ((has0 ? 0x1u : 0u) | (has1 ? 0x4u : 0u));
    const int pb_fm = m9ex.Flg31_maj9[31];
    if ((msk[pb_fm] & fm_m) != msk[pb_fm]) emit(pb_fm, (Mask) (msk[pb_fm] & fm_m), d_m9);
  }
  {
    uint64_t m31_0 = 0, m31_1 = 0;
    for (int a = 0; a < 16; a++) {
      if (a < 8) { m31_0 |= W.alive.w[2 * a];     m31_1 |= W.alive.w[2 * a + 1]; }
      else       { m31_1 |= W.alive.w[2 * a];     m31_0 |= W.alive.w[2 * a + 1]; }
    }
    const Mask m31 = (Mask) ((m31_0 ? 0x1u : 0u) | (m31_1 ? 0x4u : 0u));
    const int pb_m31 = m9ex.Ma9_cf[31];
    if ((msk[pb_m31] & m31) != msk[pb_m31]) emit(pb_m31, (Mask) (msk[pb_m31] & m31), d_m9);
  }

  // Emit on E9[0..31], A9[0..31], S1_10[0..31], S0_10[0..31]
  for (int b = 0; b < 32; b++) {
    if (W.nmE9[b] != msk[m9ex.E9[b]]) emit(m9ex.E9[b], W.nmE9[b], d_m9);
    if (W.nmA9[b] != msk[m9ex.A9[b]]) emit(m9ex.A9[b], W.nmA9[b], d_m9);
  }
  if (m9ex.has_s1_10) {
    Desc d_s1 = d_m9; d_s1.aux |= 2u;
    for (int b = 0; b < 32; b++) {
      if (W.nmS1_10[b] != msk[m9ex.S1_10[b]]) emit(m9ex.S1_10[b], W.nmS1_10[b], d_s1);
    }
  }
  if (m9ex.has_s0_10) {
    Desc d_s0 = d_m9; d_s0.aux |= 4u;
    for (int b = 0; b < 32; b++) {
      if (W.nmS0_10[b] && W.nmS0_10[b] != msk[m9ex.S0_10[b]]) emit(m9ex.S0_10[b], W.nmS0_10[b], d_s0);
    }
  }

  const size_t emitted = pending.size() - before;
  stats.m9ex_props += emitted;
  stats.m9ex_ticks += ticks() - t0;
  return emitted > 0;
}

void ShaProp::conflict_m9ex(uint8_t used_flags) {
  const uint64_t t0 = ticks();
  explain_tl.clear();
  explain_m9ex(0, used_flags, explain_tl);
  if (__builtin_expect(need_wf, 0)) wf_eng.on_conflict_lits(explain_tl, stats.wf);
  if (__builtin_expect(opt.sw.mode != SW_NONE, 0)) sw_eng.on_conflict_lits(explain_tl);
  if (__builtin_expect(opt.seismic.active(), 0)) seismic_eng.on_conflict_lits(explain_tl, true, stats.seismic);
  finish_conflict(explain_tl);
  stats.ticks_explain += ticks() - t0;
}

void ShaProp::explain_m9ex(int target, uint8_t used_flags, std::vector<int> &true_lits) {
  const int tv = target < 0 ? -target : target;
  uint32_t bound = UINT32_MAX;
  int tpb = -1;
  Mask forbidden = M_ALL;
  if (target) {
    bound = reason_bound(val[tv], target > 0 ? 1 : -1, stamp[tv]);
    const int code = M.var_pb[tv];
    tpb = code >> 2;
    forbidden = ROLE_MASK[code & 3][target > 0 ? 0 : 1];
  }

  struct ECell { int pb; int var[3]; uint32_t st[3]; Mask rmask[3]; uint8_t cnt; uint8_t keep; uint8_t wgrp; };
  std::vector<ECell> cells;
  cells.reserve(520);
  auto add_pb = [&](int pb, uint8_t wgrp) {
    if (pb <= 0 || m9ex.jpb_idx[(size_t) pb] >= 0) return;
    m9ex.jpb_idx[(size_t) pb] = (int) cells.size();
    ECell c{};
    c.pb = pb;
    c.wgrp = wgrp;
    const PairBit &p = M.pb[(size_t) pb];
    const int vars[3] = {p.f, p.g, p.d};
    Mask cur = M.base[(size_t) pb];
    for (int r = 0; r < 3; r++) {
      const int v = vars[r];
      if (!v || v == tv || !val[v] || stamp[v] >= bound) continue;
      const Mask rm = ROLE_MASK[r][val[v] > 0];
      c.var[c.cnt] = v;
      c.st[c.cnt] = stamp[v];
      c.rmask[c.cnt] = rm;
      c.keep |= (uint8_t) (1u << c.cnt);
      c.cnt++;
      cur &= rm;
    }
    m9ex.jmask[(size_t) pb] = cur;
    cells.push_back(c);
  };
  auto add_word = [&](const WordPB &w, uint8_t wgrp) {
    for (int j = 0; j < 32; j++) add_pb(w[j], wgrp);
  };

  add_word(m9ex.C_DE9ADD, 0);
  add_word(m9ex.C_DA9ADD, 0);
  add_word(m9ex.Me9_cf, 1);
  add_word(m9ex.Ma9_cf, 2);
  add_word(m9ex.Flg31_ch9, 3);
  add_word(m9ex.Flg31_maj9, 4);
  add_word(m9ex.S1_9, 5);
  add_word(m9ex.S0_9, 6);
  add_word(m9ex.W16, 7);
  add_word(m9ex.E9, 8);
  add_word(m9ex.A9, 9);
  if ((used_flags & 1u) && m9ex.has_r13) {
    add_word(m9ex.E13, 10);
    add_word(m9ex.S1_13, 11);
    add_word(m9ex.Ch_13, 12);
  }
  if ((used_flags & 2u) && m9ex.has_s1_10) add_word(m9ex.S1_10, 13);
  if ((used_flags & 4u) && m9ex.has_s0_10) add_word(m9ex.S0_10, 14);
  if (tpb > 0) add_pb(tpb, 0);

  M9ExWork W;
  const uint8_t full_opt = (uint8_t) ((m9ex.has_r13 ? 1u : 0u)
                                    | (m9ex.has_s1_10 ? 2u : 0u)
                                    | (m9ex.has_s0_10 ? 4u : 0u));
  uint8_t eff_flags = (uint8_t) (used_flags & full_opt);
  auto holds_f = [&](uint8_t fl) -> bool {
    stats.explain_filter_calls++;
    Mask saved = 0;
    if (tpb > 0) {
      saved = m9ex.jmask[(size_t) tpb];
      m9ex.jmask[(size_t) tpb] = (Mask) (saved & forbidden);
    }
    m9ex_eval_core(m9ex, m9ex.jmask.data(), fl, /*need_bwd=*/false, W);
    const bool ok = W.gate_ok && !W.sat;
    if (tpb > 0) m9ex.jmask[(size_t) tpb] = saved;
    return ok;
  };

  if (holds_f(0u)) eff_flags = 0u;
  else if (!holds_f(eff_flags)) {
    eff_flags = full_opt;
    if (!holds_f(eff_flags)) {
      for (const ECell &c : cells) {
        m9ex.jpb_idx[(size_t) c.pb] = -1;
        m9ex.jmask[(size_t) c.pb] = M.base[(size_t) c.pb];
      }
      die("m9ex reason does not reproduce");
    }
  }

  auto holds = [&]() -> bool { return holds_f(eff_flags); };

  if (opt.minimize) {
    const uint32_t lvl0_lim = lim.empty() ? 0u : lim[0];
    // Word-group drop for non-gate words (E9=8..S0_10=14)
    std::vector<uint8_t> saved_keep(cells.size());
    std::vector<Mask> saved_mask(cells.size());
    for (int wg = 14; wg >= 8; wg--) {
      bool any_in = false;
      for (size_t u = 0; u < cells.size(); u++) {
        if (cells[u].wgrp == wg && cells[u].keep) { any_in = true; break; }
      }
      if (!any_in) continue;
      for (size_t u = 0; u < cells.size(); u++) {
        if (cells[u].wgrp == wg) {
          saved_keep[u] = cells[u].keep;
          saved_mask[u] = m9ex.jmask[(size_t) cells[u].pb];
          uint8_t keep0 = 0;
          Mask nm = M.base[(size_t) cells[u].pb];
          for (int i = 0; i < cells[u].cnt; i++) {
            if (((cells[u].keep >> i) & 1u) && lvl0_lim > 0 && cells[u].st[i] <= lvl0_lim) {
              keep0 |= (uint8_t) (1u << i);
              nm &= cells[u].rmask[i];
            }
          }
          cells[u].keep = keep0;
          m9ex.jmask[(size_t) cells[u].pb] = nm;
        }
      }
      if (!holds()) {
        for (size_t u = 0; u < cells.size(); u++) {
          if (cells[u].wgrp == wg) {
            cells[u].keep = saved_keep[u];
            m9ex.jmask[(size_t) cells[u].pb] = saved_mask[u];
          }
        }
      }
    }

    std::vector<uint64_t> order;
    order.reserve(cells.size() * 2);
    for (size_t u = 0; u < cells.size(); u++) {
      if (!cells[u].keep) continue;
      for (int i = 0; i < cells[u].cnt; i++) {
        if (!((cells[u].keep >> i) & 1u)) continue;
        if (lvl0_lim > 0 && cells[u].st[i] <= lvl0_lim) continue;
        order.push_back(((uint64_t) cells[u].st[i] << 16) | ((uint64_t) u << 2) | (uint64_t) i);
      }
    }
    stats.reason_lits_before += order.size();
    std::sort(order.begin(), order.end(), std::greater<uint64_t>());
    for (uint64_t key : order) {
      const size_t u = (size_t) ((key >> 2) & 0x3FFFu);
      const int i = (int) (key & 3u);
      ECell &c = cells[u];
      const uint8_t bit = (uint8_t) (1u << i);
      const Mask old = m9ex.jmask[(size_t) c.pb];
      c.keep &= (uint8_t) ~bit;
      Mask nm = M.base[(size_t) c.pb];
      if (c.keep & 1) nm &= c.rmask[0];
      if (c.keep & 2) nm &= c.rmask[1];
      if (c.keep & 4) nm &= c.rmask[2];
      if (nm == old) continue;
      m9ex.jmask[(size_t) c.pb] = nm;
      if (!holds()) {
        c.keep |= bit;
        m9ex.jmask[(size_t) c.pb] = old;
      }
    }
  }

  for (const ECell &c : cells) {
    uint8_t km = c.keep;
    while (km) {
      const int i = __builtin_ctz((unsigned) km);
      km &= (uint8_t) (km - 1);
      const int v = c.var[i];
      true_lits.push_back(val[v] > 0 ? v : -v);
    }
    m9ex.jpb_idx[(size_t) c.pb] = -1;
    m9ex.jmask[(size_t) c.pb] = M.base[(size_t) c.pb];
  }
  if (!target && true_lits.empty() && trail_sz > 0) {
    const int v0 = trail_buf[0];
    true_lits.push_back(val[v0] > 0 ? v0 : -v0);
  }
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
