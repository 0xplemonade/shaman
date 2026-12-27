// test_kc2_adaptive.cpp -- Standalone unit test for Kc2Adaptive (Stage 1 BP, Stage 2 regime switch, Stage 3 burst, reset).
#include "kc2_adaptive.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace shaman;

static Model make_fn3_model(uint8_t fn, Mask m0, Mask m1, Mask m2, Mask mo, int &nv) {
  Model m;
  m.pb.push_back(PairBit{0, 0, 0});
  m.base.push_back(M_ZERO);
  nv = 0;
  auto mk_pb = [&](Mask bm) -> int {
    int id = (int) m.pb.size();
    int v = ++nv;
    int x = ++nv;
    PairBit p{v, 0, x};
    m.pb.push_back(p);
    m.base.push_back(bm);
    return id;
  };
  int p0 = mk_pb(m0), p1 = mk_pb(m1), p2 = mk_pb(m2), po = mk_pb(mo);
  m.cols.push_back(Fn3Col{fn, {p0, p1, p2}, po});
  m.var_pb.assign((size_t) nv + 1u, -1);
  for (size_t i = 1; i < m.pb.size(); i++) {
    if (m.pb[i].f) m.var_pb[(size_t) m.pb[i].f] = (int) (4 * i + 0);
    if (m.pb[i].d) m.var_pb[(size_t) m.pb[i].d] = (int) (4 * i + 2);
  }
  return m;
}

static void test_fn3_bp() {
  // 1. Deterministic XOR3: (1,1)=0x8, (0,0)=0x1, (1,0)=0x2 => out=(0,1)=0x4 (v=0, x=1)
  {
    int nv = 0;
    Model m = make_fn3_model(FN_XOR3, 0x8, 0x1, 0x2, M_ALL, nv);
    Cnf cnf; cnf.nvars = nv;
    Kc2Adaptive kc;
    Kc2Config cfg; cfg.mode = Kc2Mode::PHASE; cfg.seed = 4269u; // default preserve_v_zero=true
    std::vector<int8_t> init;
    kc.init_root(cnf, m, nullptr, nullptr, cfg, init);
    const int vo = m.pb[4].f, xo = m.pb[4].d;
    assert(std::isfinite(kc.p0_root(vo)) && kc.p0_root(vo) > 0.80f);
    assert(std::isfinite(kc.p0_root(xo)) && kc.p0_root(xo) < 0.20f);
    assert(init[(size_t) vo] == 0);  // V5-L1: neutral/0-biased v inherits CaDiCaL phase=0
    assert(init[(size_t) xo] == +1); // Zone B (x=1)
    assert(kc.stats().zone_b_cnt == 1);

    // Ablation mode preserve_v_zero=false still emits explicit -1 on strongly 0-biased vo.
    cfg.preserve_v_zero = false;
    kc.init_root(cnf, m, nullptr, nullptr, cfg, init);
    assert(init[(size_t) vo] == -1);
    assert(init[(size_t) xo] == +1);

    // Hybrid mode preserve_v_zero=true + protect_x_v0_lock=true explicitly locks 0-biased v=0 cavities (-1).
    cfg.preserve_v_zero = true;
    cfg.protect_x_v0_lock = true;
    kc.init_root(cnf, m, nullptr, nullptr, cfg, init);
    assert(init[(size_t) vo] == -1);
    assert(init[(size_t) xo] == +1);
  }
  // 2. Deterministic Ch: sel=(1,1)=0x8, y=(0,1)=0x4, z=(1,0)=0x2 => out=y=(0,1)=0x4 (v=0, x=1)
  {
    int nv = 0;
    Model m = make_fn3_model(FN_CH, 0x8, 0x4, 0x2, M_ALL, nv);
    Cnf cnf; cnf.nvars = nv;
    Kc2Adaptive kc;
    Kc2Config cfg; cfg.mode = Kc2Mode::PHASE; cfg.seed = 4269u;
    std::vector<int8_t> init;
    kc.init_root(cnf, m, nullptr, nullptr, cfg, init);
    assert(kc.p0_root(m.pb[4].f) > 0.80f);
    assert(kc.p0_root(m.pb[4].d) < 0.20f);
  }
  // 3. Deterministic Maj: a=(1,0)=0x2, b=(1,1)=0x8, c=(0,1)=0x4 => L=maj(1,1,0)=1, R=maj(0,1,1)=1 => (1,1)=0x8 (v=1, x=0)
  {
    int nv = 0;
    Model m = make_fn3_model(FN_MAJ, 0x2, 0x8, 0x4, M_ALL, nv);
    Cnf cnf; cnf.nvars = nv;
    Kc2Adaptive kc;
    Kc2Config cfg; cfg.mode = Kc2Mode::PHASE; cfg.seed = 4269u;
    std::vector<int8_t> init;
    kc.init_root(cnf, m, nullptr, nullptr, cfg, init);
    assert(kc.p0_root(m.pb[4].f) < 0.20f);
    assert(kc.p0_root(m.pb[4].d) > 0.80f);
  }
  printf("  [PASS] test_fn3_bp (XOR3, Ch, Maj)\n");
}

static void test_delta_and_xor_bp() {
  // DeltaRel: x0 - const(1,0) == 0 mod 2^32 at bit 0 => x0[0] must be 'u' (v=1, x=1)!
  {
    Model m;
    m.pb.push_back(PairBit{0, 0, 0}); m.base.push_back(M_ZERO);
    m.pb.push_back(PairBit{0, 0, 0}); m.base.push_back(0x2); // pb 1 = const 'u' (delta=+1)
    int nv = 0;
    int w0[32];
    for (int j = 0; j < 32; j++) {
      w0[j] = (int) m.pb.size();
      m.pb.push_back(PairBit{++nv, 0, 0});
      m.base.push_back(M_ALL);
      m.pb.back().d = ++nv;
    }
    m.var_pb.assign((size_t) nv + 1u, -1);
    for (int j = 0; j < 32; j++) {
      m.var_pb[(size_t) m.pb[(size_t) w0[j]].f] = (w0[j] << 2) | 0;
      m.var_pb[(size_t) m.pb[(size_t) w0[j]].d] = (w0[j] << 2) | 2;
    }
    DeltaRel dr{};
    dr.kind = 'Q'; dr.step = 17; dr.n = 2; dr.neg = 0x2; // w0 - const(1<<0) == 0
    for (int j = 0; j < 32; j++) {
      dr.op[0][j] = w0[j];
      dr.op[1][j] = (j == 0) ? 1 : 0;
    }
    // Pin w0[1] == 0 so carry -1 out of bit 0 cannot be canceled -> uniquely forces w0[0] = 'u' (v=1, x=1).
    m.base[(size_t) w0[1]] = 0x1;
    m.deltas.push_back(dr);
    Cnf cnf; cnf.nvars = nv;
    Kc2Adaptive kc;
    Kc2Config cfg; cfg.mode = Kc2Mode::PHASE; cfg.seed = 4269u;
    std::vector<int8_t> init;
    kc.init_root(cnf, m, nullptr, nullptr, cfg, init);
    assert(kc.p0_root(m.pb[(size_t) w0[0]].d) < 0.25f); // bit 0 has x=1
    assert(kc.p0_root(m.pb[(size_t) w0[0]].f) < 0.25f); // bit 0 has v=1 ('u')
    assert(kc.p0_root(m.pb[(size_t) w0[5]].d) > 0.75f); // bit 5 has x=0
  }
  // R3MaxXorProp BP: v1 fixed to 0, v1 ^ v2 == 1 => v2 must bias strongly to 1 (p0 < 0.20)
  {
    Model m;
    m.pb.push_back(PairBit{0, 0, 0}); m.base.push_back(M_ZERO);
    m.pb.push_back(PairBit{1, 0, 2}); m.base.push_back(0x1); // v1 = 0, x1 = 0
    m.pb.push_back(PairBit{3, 0, 4}); m.base.push_back(M_ALL); // v2, x2 open
    m.var_pb = {-1, (1 << 2) | 0, (1 << 2) | 2, (2 << 2) | 0, (2 << 2) | 2};
    R3MaxXorProp xp;
    std::string err;
    assert(xp.add_xor(1, {1, 3}, err));
    xp.finalize(4);
    Cnf cnf; cnf.nvars = 4;
    Kc2Adaptive kc;
    Kc2Config cfg; cfg.mode = Kc2Mode::PHASE; cfg.seed = 4269u;
    std::vector<int8_t> init;
    kc.init_root(cnf, m, nullptr, &xp, cfg, init);
    assert(kc.p0_root(3) < 0.20f);
    assert(init[3] == +1);
  }
  printf("  [PASS] test_delta_and_xor_bp\n");
}

static void test_regime_switches_and_burst() {
  // Build 32 open (v, x) bits with unbiased p0=0.5 (plus 1-var horn scan check).
  Model m;
  m.pb.push_back(PairBit{0, 0, 0}); m.base.push_back(M_ZERO);
  int nv = 0;
  for (int j = 0; j < 32; j++) {
    int vf = ++nv, xd = ++nv;
    m.pb.push_back(PairBit{vf, 0, xd});
    m.base.push_back(M_ALL);
  }
  m.var_pb.assign((size_t) nv + 1u, -1);
  for (int j = 0; j < 32; j++) {
    m.var_pb[(size_t) m.pb[(size_t) j + 1].f] = ((j + 1) << 2) | 0;
    m.var_pb[(size_t) m.pb[(size_t) j + 1].d] = ((j + 1) << 2) | 2;
  }
  // Static force var 2 (x0) to verify KC-2 never overwrites static_forced.
  std::vector<int8_t> sforced((size_t) nv + 1u, 0);
  sforced[2] = -1;

  // Test SPARSE -> ISOTROPIC under +x low-LBD refutation pressure (and static lock safety).
  {
    Cnf cnf; cnf.nvars = nv;
    Kc2Adaptive kc;
    Kc2Config cfg;
    cfg.mode = Kc2Mode::FULL;
    cfg.seed = 4269u;
    cfg.probe1_confl = 256;
    cfg.probe2_confl = 512;
    cfg.min_restart_gap = 128;
    // Start in SPARSE by raising root_mu0 slightly via horn scan (3-lit negative bias on x vars).
    for (int j = 1; j < 32; j++) {
      int x = m.pb[(size_t) j + 1].d;
      cnf.lits.push_back(-x); cnf.lits.push_back(-1); cnf.lits.push_back(0);
      cnf.lits.push_back(-x); cnf.lits.push_back(-3); cnf.lits.push_back(0);
      cnf.lits.push_back(-x); cnf.lits.push_back(-5); cnf.lits.push_back(0);
      cnf.begin.push_back(0); cnf.begin.push_back(0); cnf.begin.push_back(0);
    }
    std::vector<int8_t> init;
    kc.init_root(cnf, m, nullptr, nullptr, cfg, init, &sforced);
    assert(init[2] == 0); // static_forced NEVER touched!
    assert(kc.regime() == Kc2Regime::SPARSE_CONE);
    std::vector<std::pair<int, int8_t>> upd;
    bool rst = false;
    assert(!kc.maybe_adapt(0, 0, 0, (uint32_t) nv, upd, rst)); // latch confl0_ = 0
    // Feed 200 short clauses refuting x=0 AND v=0 at equal rate => r_x ≈ r_v, excess ≈ 0 -> MUST NOT false-switch!
    for (int c = 0; c < 200; c++) {
      std::vector<int> cl = {m.pb[2].d, m.pb[3].d, m.pb[2].f, m.pb[3].f};
      kc.on_learn_clause(cl, 2, m);
    }
    assert(!kc.maybe_adapt(256, 5, 10, (uint32_t) nv, upd, rst));
    assert(kc.regime() == Kc2Regime::SPARSE_CONE);
    // Now add genuine x-excess refutation pressure (+x with -v) => r_x >= 0.70, r_x - r_v >= 0.12, x_obs >= 80!
    for (int c = 0; c < 400; c++) {
      std::vector<int> cl = {m.pb[2].d, m.pb[3].d, m.pb[4].d, m.pb[5].d};
      kc.on_learn_clause(cl, 2, m);
    }
    for (int c = 0; c < 200; c++) {
      std::vector<int> cl = {-m.pb[2].f, -m.pb[3].f, -m.pb[4].f, -m.pb[5].f};
      kc.on_learn_clause(cl, 2, m);
    }
    assert(kc.maybe_adapt(512, 5, 10, (uint32_t) nv, upd, rst));
    assert(kc.regime() == Kc2Regime::ISOTROPIC_CONE);
    assert(rst);
    assert(kc.stats().regime_switches == 1);
    for (const auto &kv : upd) assert(kv.first != 2);
    // V5-L1: regime switch flips ONLY x-vars, keeping v-vars untouched!
    for (const auto &kv : upd) assert((kv.first & 1) == 0);

    // Stage 3 burst fires at depth < 4, suppresses at depth >= 4.
    std::vector<int8_t> val((size_t) nv + 1u, 0);
    int b_lit = kc.decide_burst(260, 1, val);
    assert(b_lit != 0 && std::abs(b_lit) != 2);
    assert(kc.decide_burst(260, 4, val) == 0);

    // Clean daemon reset check.
    kc.reset_cube();
    assert(kc.is_clean());
  }

  // Test ISOTROPIC -> SPARSE under -x low-LBD refutation pressure.
  {
    Cnf cnf; cnf.nvars = nv;
    Kc2Adaptive kc;
    Kc2Config cfg;
    cfg.mode = Kc2Mode::PHASE;
    cfg.seed = 69420u;
    cfg.probe1_confl = 256;
    cfg.probe2_confl = 512;
    cfg.min_restart_gap = 128;
    std::vector<int8_t> init;
    kc.init_root(cnf, m, nullptr, nullptr, cfg, init, &sforced);
    assert(kc.regime() == Kc2Regime::ISOTROPIC_CONE); // mu0 == 0 < 0.04
    std::vector<std::pair<int, int8_t>> upd;
    bool rst = false;
    assert(!kc.maybe_adapt(0, 0, 0, (uint32_t) nv, upd, rst)); // latch confl0_ = 0
    for (int c = 0; c < 200; c++) {
      std::vector<int> cl = {-m.pb[2].d, -m.pb[3].d, -m.pb[4].d, -m.pb[5].d};
      kc.on_learn_clause(cl, 2, m);
    }
    assert(!kc.maybe_adapt(256, 5, 10, (uint32_t) nv, upd, rst)); // ISOTROPIC->SPARSE waits for probe2
    assert(kc.maybe_adapt(512, 5, 10, (uint32_t) nv, upd, rst));
    assert(kc.regime() == Kc2Regime::SPARSE_CONE);
    assert(rst);
  }
  printf("  [PASS] test_regime_switches_and_burst\n");
}

static void test_kc2_px_v0_lock_hybrid() {
  Model m;
  m.pb.push_back(PairBit{0, 0, 0}); m.base.push_back(M_ZERO);
  int nv = 0;
  for (int j = 0; j < 16; j++) {
    int vf = ++nv, xd = ++nv;
    m.pb.push_back(PairBit{vf, 0, xd});
    m.base.push_back(M_ALL);
  }
  m.var_pb.assign((size_t) nv + 1u, -1);
  for (int j = 0; j < 16; j++) {
    m.var_pb[(size_t) m.pb[(size_t) j + 1].f] = ((j + 1) << 2) | 0;
    m.var_pb[(size_t) m.pb[(size_t) j + 1].d] = ((j + 1) << 2) | 2;
  }
  // Pin x0=0 (Zone A) via root_mask = 0x9, x1=1 (Zone B) via root_mask = 0x6? No: leave open and bias via CNF horn scan.
  Cnf cnf; cnf.nvars = nv;
  for (int j = 0; j < 16; j++) {
    const int x = m.pb[(size_t) j + 1].d;
    // Strong negative polarity on all x so they land in Zone A (or SPARSE_CONE).
    for (int r = 0; r < 6; r++) {
      cnf.lits.push_back(-x); cnf.lits.push_back(-1); cnf.lits.push_back(0);
      cnf.begin.push_back(0);
    }
  }
  std::vector<int8_t> sforced((size_t) nv + 1u, 0);
  sforced[1] = +1; // static_forced v0 must never be overwritten!
  Kc2Adaptive kc;
  Kc2Config cfg;
  cfg.mode = Kc2Mode::PHASE;
  cfg.preserve_v_zero = true;
  cfg.protect_x_v0_lock = true;
  cfg.seed = 4269u;
  std::vector<int8_t> init;
  kc.init_root(cnf, m, nullptr, nullptr, cfg, init, &sforced);
  assert(init[1] == 0); // static_forced respected
  for (int j = 1; j < 16; j++) {
    assert(init[(size_t) m.pb[(size_t) j + 1].f] == -1); // neutral/0-biased v=0 cavity actively locked!
  }
  // Also ensure summary reports pxl=1.
  assert(kc.summary().find("pxl=1") != std::string::npos);
  // Ensure default kc2_v0 leaves neutral v at 0 (pxl=0).
  cfg.protect_x_v0_lock = false;
  kc.init_root(cnf, m, nullptr, nullptr, cfg, init, &sforced);
  for (int j = 1; j < 16; j++) {
    assert(init[(size_t) m.pb[(size_t) j + 1].f] == 0);
  }
  assert(kc.summary().find("pxl=0") != std::string::npos);
  // Ensure summary reports pxr=<N> only when px_release_confl > 0.
  assert(kc.summary().find("pxr=") == std::string::npos);
  cfg.protect_x_v0_lock = true;
  cfg.px_release_confl = 256;
  kc.init_root(cnf, m, nullptr, nullptr, cfg, init, &sforced);
  assert(kc.summary().find("pxl=1") != std::string::npos);
  assert(kc.summary().find("pxr=256") != std::string::npos);
  printf("  [PASS] test_kc2_px_v0_lock_hybrid\n");
}

int main() {
  printf("[test_kc2_adaptive] running...\n");
  test_fn3_bp();
  test_delta_and_xor_bp();
  test_regime_switches_and_burst();
  test_kc2_px_v0_lock_hybrid();
  printf("[test_kc2_adaptive] PASS (all checks)\n");
  return 0;
}
