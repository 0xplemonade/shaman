// bangbang_switch.cpp -- In-Solve Polarized Bang-Bang Heuristic Switching
// ("shaman_switch") + Exact Cross-Regime Clause-Transfer Telemetry.
#include "bangbang_switch.hpp"

#ifndef SHAMAN_STUB_CADICAL
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wall"
#pragma GCC diagnostic ignored "-Wextra"
#include "internal.hpp"
#pragma GCC diagnostic pop
#else
#include "cadical.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>

namespace shaman {

static inline uint64_t sw_rdtsc() {
#if defined(__x86_64__) || defined(_M_X64)
  uint32_t lo, hi;
  asm volatile("rdtsc" : "=a"(lo), "=d"(hi));
  return ((uint64_t) hi << 32) | lo;
#else
  return 0;
#endif
}

// ===========================================================================
// SwitchTracerHandle: Zero-LRAT CaDiCaL::InternalTracer Bridge
// ===========================================================================
#ifndef SHAMAN_STUB_CADICAL
struct SwitchTracerHandle : public CaDiCaL::InternalTracer {
  CaDiCaL::Internal *internal = nullptr;
  BangBangSwitchEngine *engine = nullptr;
  SwitchStats *stats = nullptr;

  void connect_internal(CaDiCaL::Internal *i) override {
    internal = i;
    if (engine) engine->attach_internal(i);
  }

  void add_derived_clause(int64_t id, bool redundant, int /*witness*/,
                          const std::vector<int> &clause,
                          const std::vector<int64_t> & /*antecedents*/) override {
    if (engine && stats && redundant) {
      engine->on_learned_clause(id, (int) clause.size(), *stats);
    }
  }
};

SwitchTracerHandle *create_switch_tracer(CaDiCaL::Solver *solver) {
  if (!solver) return nullptr;
  auto *h = new SwitchTracerHandle();
  // antecedents=false => lrat=false, frat=false (zero LRAT overhead / zero search change!)
  solver->connect_proof_tracer(static_cast<CaDiCaL::InternalTracer *>(h), false, false);
  return h;
}

void bind_switch_tracer(SwitchTracerHandle *h, BangBangSwitchEngine *eng, SwitchStats *stats) {
  if (!h) return;
  h->engine = eng;
  h->stats = stats;
  if (eng && h->internal) eng->attach_internal(h->internal);
}

void destroy_switch_tracer(CaDiCaL::Solver *solver, SwitchTracerHandle *h) {
  if (!h) return;
  h->engine = nullptr;
  h->stats = nullptr;
  if (solver) solver->disconnect_proof_tracer(static_cast<CaDiCaL::Tracer *>(h));
  delete h;
}
#else
struct SwitchTracerHandle {
  BangBangSwitchEngine *engine = nullptr;
  SwitchStats *stats = nullptr;
};
SwitchTracerHandle *create_switch_tracer(CaDiCaL::Solver *) { return nullptr; }
void bind_switch_tracer(SwitchTracerHandle *, BangBangSwitchEngine *, SwitchStats *) {}
void destroy_switch_tracer(CaDiCaL::Solver *, SwitchTracerHandle *h) { delete h; }
#endif

// ===========================================================================
// BangBangSwitchEngine implementation
// ===========================================================================
BangBangSwitchEngine::~BangBangSwitchEngine() {
  if (trace_fp) {
    std::fflush(trace_fp);
    std::fclose(trace_fp);
    trace_fp = nullptr;
  }
}

uint32_t BangBangSwitchEngine::next_rng() {
  // Deterministic Xorshift32 (100% reset on reset_cube())
  uint32_t x = rng_state;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  rng_state = x ? x : 1337u;
  return rng_state;
}

int BangBangSwitchEngine::epoch_length_for(uint32_t idx) const {
  if (opt.geom_epoch) {
    static constexpr int GEOM_EPOCHS[4] = {256, 512, 1024, 2048};
    return GEOM_EPOCHS[idx & 3u];
  }
  return std::max(32, opt.epoch);
}

void BangBangSwitchEngine::init(const Model &model, const SwitchOptions &options) {
  M = &model;
  opt = options;
  num_steps = model.steps;
  pb_round.assign(model.pb.size(), -1);
  round_prims.assign((size_t) std::max(1, num_steps), {});
  all_primary_pbs.clear();

  if (opt.mode == SW_NONE) return;

  auto reg_pb = [&](int pb, int step) {
    if (pb <= 0 || (size_t) pb >= model.pb.size()) return;
    if (pb_round[(size_t) pb] >= 0) return;
    int s = std::max(0, std::min(num_steps - 1, step));
    pb_round[(size_t) pb] = (int8_t) s;
    round_prims[(size_t) s].push_back((uint32_t) pb);
    all_primary_pbs.push_back((uint32_t) pb);
  };

  for (int s = 0; s < num_steps && (size_t) (s + 4) < model.A.size(); ++s) {
    for (int b = 0; b < 32; ++b) {
      reg_pb(model.A[(size_t) (s + 4)][b], s);
      if ((size_t) (s + 4) < model.E.size()) reg_pb(model.E[(size_t) (s + 4)][b], s);
      if ((size_t) s < model.W.size()) reg_pb(model.W[(size_t) s][b], s);
    }
  }
  round_hits.assign((size_t) std::max(1, num_steps), 0u);

  if (!opt.trace_csv.empty() && !trace_fp) {
    trace_fp = std::fopen(opt.trace_csv.c_str(), "w");
    if (trace_fp) {
      std::fprintf(trace_fp,
                   "conflict,regime,regime_name,alpha_phase,alpha_decay,alpha_hub,"
                   "lbd,ema_lbd_fast,ema_lbd_slow,trail_depth,stagnation,xregime_prop_cum,xregime_resolve_cum\n");
    }
  }
  reset_cube();
}

void BangBangSwitchEngine::attach_internal(CaDiCaL::Internal *i) {
  internal = i;
  capture_orig_opts();
}

void BangBangSwitchEngine::capture_orig_opts() {
#ifndef SHAMAN_STUB_CADICAL
  if (!internal || opts_captured) return;
  opts_captured = true;
  orig_scorefactor = internal->opts.scorefactor;
  orig_reluctant = internal->opts.reluctant;
  orig_restartint = internal->opts.restartint;
  orig_restartmarginstable = internal->opts.restartmarginstable;
  orig_restartmarginfocused = internal->opts.restartmarginfocused;
  orig_rephase = internal->opts.rephase;
  orig_phase = internal->opts.phase;
#endif
}

void BangBangSwitchEngine::restore_orig_opts() {
#ifndef SHAMAN_STUB_CADICAL
  if (!internal || !opts_captured) return;
  internal->opts.scorefactor = orig_scorefactor;
  internal->opts.reluctant = orig_reluctant;
  internal->opts.restartint = orig_restartint;
  internal->opts.restartmarginstable = orig_restartmarginstable;
  internal->opts.restartmarginfocused = orig_restartmarginfocused;
  internal->opts.rephase = orig_rephase;
  internal->opts.phase = orig_phase;
#endif
}

void BangBangSwitchEngine::reset_cube() {
  restore_orig_opts();
  current_regime = 0;
  prev_regime = -1;
  cube_conflicts = 0;
  regime_conflicts = 0;
  epoch_index = 0;
  next_epoch_conflict = (uint64_t) epoch_length_for(0);
  last_boost_confl = ~0ULL;
  shock_cycle = 0;
  rng_state = opt.seed ? opt.seed : 1337u;
  uniform_toggle = 0;
  bt_budget_rem = 0;
  root_trail_sz = 0;
  root_captured = false;
  cube_started = false;
  evsids_primed = false;

  ema_lbd_fast = 6.0;
  ema_lbd_slow = 6.0;
  best_lbd_in_regime = 1e9;
  max_trail_in_regime = 0;
  stagnation_confls = 0;
  short_lbd3_in_regime = 0;
  last_learned_lbd = 4;

  std::fill(round_hits.begin(), round_hits.end(), 0u);

  clause_meta.clear();
  last_trail_scanned = 0;
  wf_reasons_this_confl = 0;
#ifndef SHAMAN_STUB_CADICAL
  cube_start_cid = internal ? internal->clause_id : 0;
#else
  cube_start_cid = 0;
#endif
}

bool BangBangSwitchEngine::is_clean() const {
  if (current_regime != 0 || prev_regime != -1 || cube_conflicts != 0 || regime_conflicts != 0) return false;
  if (epoch_index != 0 || shock_cycle != 0 || uniform_toggle != 0) return false;
  if (bt_budget_rem != 0 || root_captured || root_trail_sz != 0 || cube_started || evsids_primed) return false;
  if (stagnation_confls != 0 || max_trail_in_regime != 0 || short_lbd3_in_regime != 0) return false;
  if (rng_state != (opt.seed ? opt.seed : 1337u)) return false;
  if (!clause_meta.empty() || last_trail_scanned != 0 || wf_reasons_this_confl != 0) return false;
  for (uint32_t h : round_hits) if (h != 0u) return false;
#ifndef SHAMAN_STUB_CADICAL
  if (internal && opts_captured) {
    if (internal->opts.scorefactor != orig_scorefactor) return false;
    if (internal->opts.reluctant != orig_reluctant) return false;
    if (internal->opts.restartint != orig_restartint) return false;
    if (internal->opts.restartmarginstable != orig_restartmarginstable) return false;
    if (internal->opts.rephase != orig_rephase) return false;
  }
#endif
  return true;
}

void BangBangSwitchEngine::current_alphas(double &a_phase, double &a_decay, double &a_hub) const {
  if (opt.mode == SW_UNIFORM_BLEND) {
    a_phase = 0.50;
    a_decay = 0.950;
    a_hub = 0.50;
    return;
  }
  if (opt.mode == SW_BIMODAL_ALPHA_JOLT) {
    if (current_regime == 0) {
      a_phase = ((shock_cycle & 1u) == 0u) ? 0.05 : 0.95;
      a_decay = 0.780;
      a_hub = 0.05;
    } else {
      a_phase = 0.05; // saved-best sticky
      a_decay = 0.992;
      a_hub = 0.95;   // 8.0x carry hub boost
    }
    return;
  }
  switch (current_regime) {
  case 0: a_phase = 0.05; a_decay = 0.985; a_hub = 0.70; break; // EXTREME_SHADOW_SAT
  case 1: a_phase = 0.95; a_decay = 0.820; a_hub = 0.90; break; // EXTREME_CLASH_UNSAT
  case 2: a_phase = 0.15; a_decay = 0.970; a_hub = 0.95; break; // EXTREME_CDACK_LASER
  case 3: a_phase = 0.95; a_decay = 0.850; a_hub = 0.05; break; // EXTREME_RELOCATE_SHOCK
  default: a_phase = 0.50; a_decay = 0.950; a_hub = 0.50; break;
  }
}

void BangBangSwitchEngine::apply_phase_shock(int shock_kind, SwitchStats &st) {
#ifndef SHAMAN_STUB_CADICAL
  if (!internal || internal->max_var <= 0) return;
  // Strictly NEVER touches internal->phases.forced! (100% daemon static-phase safe!)
  const int mv = internal->max_var;
  if (shock_kind == 0) {
    // Restore best-corridor phase (deepest SAT descent trail seen so far)
    for (int idx = 1; idx <= mv; ++idx) {
      signed char b = internal->phases.best[idx];
      if (b) internal->phases.saved[idx] = b;
    }
  } else if (shock_kind == 1) {
    // Invert saved phase + drop target phase (high-carry clash shock)
    for (int idx = 1; idx <= mv; ++idx) {
      signed char s = internal->phases.saved[idx];
      if (s) internal->phases.saved[idx] = (signed char) (-s);
      internal->phases.target[idx] = 0;
    }
    st.phase_shocks++;
  } else if (shock_kind == 2) {
    // Hard all-0 polarity shock
    for (int idx = 1; idx <= mv; ++idx) {
      internal->phases.saved[idx] = -1;
      internal->phases.target[idx] = 0;
    }
    st.phase_shocks++;
  } else if (shock_kind == 3) {
    // Hard all-1 polarity shock
    for (int idx = 1; idx <= mv; ++idx) {
      internal->phases.saved[idx] = 1;
      internal->phases.target[idx] = 0;
    }
    st.phase_shocks++;
  }
#else
  (void) shock_kind;
  (void) st;
#endif
}

void BangBangSwitchEngine::boost_external_var(int evar, double mult) {
#ifndef SHAMAN_STUB_CADICAL
  if (!internal || !internal->external || evar <= 0) return;
  const int ilit = internal->external->internal_lit(evar);
  const int idx = (ilit < 0) ? -ilit : ilit;
  if (idx <= 0 || idx > internal->max_var) return;
  if (internal->vals[idx] != 0 || internal->flags(idx).unused()) return;
  const double add = internal->score_inc * mult;
  if (add > 0.0 && internal->stab[idx] + add < 1e140) {
    internal->stab[idx] += add;
    if (internal->scores.contains(idx)) internal->scores.update(idx);
  }
  if (!internal->use_scores() && mult >= 2.0) {
    internal->bump_queue(idx);
  }
#else
  (void) evar;
  (void) mult;
#endif
}

void BangBangSwitchEngine::boost_carry_hubs(const CarryKnifeState &ck,
                                            const std::vector<int8_t> &val,
                                            double mult,
                                            SwitchStats &st) {
  if (!M || ck.hot_pool.empty()) return;
  struct HubItem {
    uint16_t pb;
    float h;
  };
  HubItem items[CarryKnifeState::HOT_CAP];
  int n = 0;
  for (uint16_t pb : ck.hot_pool) {
    if (pb == 0 || (size_t) pb >= M->pb.size()) continue;
    items[n++] = {pb, ck.heat_of_pb((int) pb)};
    if (n >= CarryKnifeState::HOT_CAP) break;
  }
  const int topk = std::min(n, 12);
  if (n > topk) {
    std::nth_element(items, items + topk, items + n,
                     [](const HubItem &a, const HubItem &b) { return a.h > b.h; });
  }
  const size_t nv = val.size();
  for (int i = 0; i < topk; ++i) {
    const PairBit &p = M->pb[items[i].pb];
    if (p.f > 0 && (size_t) p.f < nv && val[(size_t) p.f] == 0) {
      boost_external_var(p.f, mult);
      st.hub_boosts++;
    } else if (p.d > 0 && (size_t) p.d < nv && val[(size_t) p.d] == 0) {
      boost_external_var(p.d, mult * 0.75);
      st.hub_boosts++;
    }
  }
}

void BangBangSwitchEngine::boost_neglected_rounds(const std::vector<int8_t> &val,
                                                  const std::vector<Mask> &mask,
                                                  SwitchStats &st) {
  if (!M || num_steps <= 0) return;
  // Find up to 3 active rounds with lowest conflict hit count (inverse-frequency relocation!)
  struct RoundScore {
    int s;
    uint32_t hits;
    uint32_t tie;
  };
  RoundScore rs[64];
  int nr = 0;
  const int R = std::min(num_steps, 64);
  for (int s = 0; s < R; ++s) {
    bool has_open = false;
    for (uint32_t pb : round_prims[(size_t) s]) {
      if (__builtin_popcount((unsigned) mask[pb]) > 1) { has_open = true; break; }
    }
    if (has_open) {
      rs[nr++] = {s, round_hits[(size_t) s], next_rng()};
    }
  }
  if (nr == 0) return;
  std::sort(rs, rs + nr, [](const RoundScore &a, const RoundScore &b) {
    if (a.hits != b.hits) return a.hits < b.hits;
    return a.tie < b.tie;
  });

  const int pick_r = std::min(nr, 2);
  const size_t nv = val.size();
  int boosted = 0;
  for (int ri = 0; ri < pick_r && boosted < 16; ++ri) {
    const auto &pbs = round_prims[(size_t) rs[ri].s];
    for (uint32_t pb : pbs) {
      if (__builtin_popcount((unsigned) mask[pb]) <= 1) continue;
      const PairBit &p = M->pb[pb];
      int v = 0;
      if (p.f > 0 && (size_t) p.f < nv && val[(size_t) p.f] == 0) v = p.f;
      else if (p.d > 0 && (size_t) p.d < nv && val[(size_t) p.d] == 0) v = p.d;
      if (v) {
        boost_external_var(v, 3.5);
        st.hub_boosts++;
        if (++boosted >= 16) break;
      }
    }
  }
}

void BangBangSwitchEngine::apply_regime_knobs(int reg, bool is_switch_entry, SwitchStats &st) {
#ifndef SHAMAN_STUB_CADICAL
  if (!internal) return;
  capture_orig_opts();

  // Helper: safely steer CaDiCaL stable/focused via its own native stabilizing()
  auto steer_mode = [&](bool want_stable) {
    if (opt.evsids_mode == 0) return;
    if (opt.evsids_mode == 1) {
      // Always keep EVSIDS active (once past conflict 0) so polarized scorefactor bites every conflict!
      if (!internal->stable) {
        internal->lim.stabilize = 0;
      } else {
        internal->lim.stabilize = std::numeric_limits<int64_t>::max() / 4;
      }
      return;
    }
    // evsids_mode == 2: hybrid patient=stable(EVSIDS), fast=focused(VMTF)
    if (internal->stable != want_stable) {
      internal->lim.stabilize = 0;
    } else {
      internal->lim.stabilize = std::numeric_limits<int64_t>::max() / 4;
    }
  };

  auto request_clean_restart = [&]() {
    if (!opt.restart_on_switch || !is_switch_entry) return;
    internal->lim.restart = 0;
  };

  if (opt.mode == SW_UNIFORM_BLEND) {
    // Lukewarm uniform control: moderate decay 0.950, moderate defaults, NO polarized shocks!
    internal->opts.scorefactor = 950;
    internal->opts.reluctant = orig_reluctant;
    internal->opts.restartint = orig_restartint;
    internal->opts.restartmarginstable = orig_restartmarginstable;
    internal->opts.rephase = orig_rephase;
    steer_mode(true);
    return;
  }

  if (opt.mode == SW_BIMODAL_ALPHA_JOLT) {
    if (reg == 0) {
      // POLE 0 (LOW ALPHA): fast VSIDS decay 0.780, fast Glucose restarts, alternating all-0 / all-1 shock
      internal->opts.scorefactor = 780;
      internal->opts.reluctant = 0;
      internal->opts.restartint = 2;
      internal->opts.restartmarginstable = 5;
      internal->opts.rephase = 0;
      steer_mode(false);
      if (is_switch_entry) {
        apply_phase_shock(((shock_cycle++ & 1u) == 0u) ? 2 : 3, st);
        request_clean_restart();
      }
    } else {
      // POLE 1 (HIGH ALPHA): ultra-patient VSIDS decay 0.992, patient reluctant restarts, saved-best sticky
      internal->opts.scorefactor = 992;
      internal->opts.reluctant = 1;
      internal->opts.restartint = orig_restartint;
      internal->opts.restartmarginstable = 25;
      internal->opts.rephase = 0;
      steer_mode(true);
      if (is_switch_entry) {
        apply_phase_shock(0, st); // saved-best restore
        request_clean_restart();
      }
    }
    return;
  }

  // 4-Regime Polarized Bang-Bang (Arm S1: bangbang_cycle, Arm S2: bangbang_stagnation)
  switch (reg) {
  case 0: // REG_SHADOW_SAT: patient decay 0.985, Anti-Phase Δφ=π, best-corridor descent
    internal->opts.scorefactor = 985;
    internal->opts.reluctant = 1;
    internal->opts.restartint = orig_restartint;
    internal->opts.restartmarginstable = 25;
    internal->opts.rephase = 0;
    steer_mode(true);
    if (is_switch_entry) {
      apply_phase_shock(0, st); // restore deepest SAT corridor best phase
      request_clean_restart();
    }
    break;
  case 1: // REG_CLASH_UNSAT: aggressive fast decay 0.820, Constructive Δφ=0, rapid Glucose restarts
    internal->opts.scorefactor = 820;
    internal->opts.reluctant = 0;
    internal->opts.restartint = 2;
    internal->opts.restartmarginstable = 5;
    internal->opts.rephase = 0;
    steer_mode(false);
    if (is_switch_entry) {
      apply_phase_shock(1, st); // invert saved phase for high-carry clash mining!
      request_clean_restart();
    }
    break;
  case 2: // REG_CDACK_LASER: sticky polarity, decay 0.970, intense clause exploitation
    internal->opts.scorefactor = 970;
    internal->opts.reluctant = 1;
    internal->opts.restartint = orig_restartint;
    internal->opts.restartmarginstable = 20;
    internal->opts.rephase = 0;
    steer_mode(true);
    if (is_switch_entry) {
      // Sticky polarity: keep current saved phase intact, clean top-level restart into laser hubs
      request_clean_restart();
    }
    break;
  case 3: // REG_RELOCATE_SHOCK: decay 0.850, hard polarity shock (all-0 <-> all-1 <-> invert)
    internal->opts.scorefactor = 850;
    internal->opts.reluctant = 0;
    internal->opts.restartint = 4;
    internal->opts.restartmarginstable = 8;
    internal->opts.rephase = 0;
    steer_mode(false);
    if (is_switch_entry) {
      const uint32_t sc = shock_cycle++ % 3u;
      apply_phase_shock((sc == 0u) ? 2 : ((sc == 1u) ? 3 : 1), st);
      request_clean_restart();
    }
    break;
  default:
    break;
  }
#else
  (void) reg;
  (void) is_switch_entry;
  (void) st;
#endif
}

void BangBangSwitchEngine::record_clause_use(int64_t cid, bool is_resolve, SwitchStats &st) {
  if (cid <= cube_start_cid) return;
  const size_t off = (size_t) (cid - cube_start_cid);
  if (off >= clause_meta.size()) return;
  const uint8_t meta = clause_meta[off];
  const int born = (int) (meta & 0x0Fu);
  if (born >= SW_NUM_REGIMES) return;
  const int cur = current_regime;
  if (cur < 0 || cur >= SW_NUM_REGIMES) return;

  if (is_resolve) {
    st.resolve_antecedents[born][cur]++;
  } else {
    st.prop_reason_uses[born][cur]++;
  }
  const uint8_t bit = (uint8_t) (0x10u << (unsigned) cur);
  if (!(meta & bit)) {
    clause_meta[off] = (uint8_t) (meta | bit);
    st.unique_clause_transfers[born][cur]++;
  }
}

void BangBangSwitchEngine::scan_trail_transfers(SwitchStats &st) {
#ifndef SHAMAN_STUB_CADICAL
  if (!internal) return;
  const size_t tsz = internal->trail.size();
  if (tsz < last_trail_scanned) last_trail_scanned = tsz;
  if (tsz == last_trail_scanned) return;
  const int *tdata = internal->trail.data();
  CaDiCaL::Clause *const ext_r = internal->external_reason;
  for (size_t i = last_trail_scanned; i < tsz; ++i) {
    const int ilit = tdata[i];
    const CaDiCaL::Var &v = internal->var(ilit);
    CaDiCaL::Clause *r = v.reason;
    if (r && r != ext_r && !r->moved && r->redundant) {
      record_clause_use(r->id, false, st);
    }
  }
  last_trail_scanned = tsz;
#else
  (void) st;
#endif
}

void BangBangSwitchEngine::on_conflict_lits(const std::vector<int> &lits) {
  if (opt.mode == SW_NONE || !M) return;
  const size_t nv = M->var_pb.size();
  int n = 0;
  for (int lit : lits) {
    const int v = (lit < 0) ? -lit : lit;
    if (v > 0 && (size_t) v < nv) {
      const int code = M->var_pb[(size_t) v];
      if (code >= 0) {
        const int pb = code >> 2;
        if (pb > 0 && (size_t) pb < pb_round.size()) {
          const int8_t r = pb_round[(size_t) pb];
          if (r >= 0 && (size_t) r < round_hits.size()) round_hits[(size_t) r]++;
        }
      }
    }
    if (++n >= 8) break;
  }
}

int BangBangSwitchEngine::pick_stagnation_target() const {
  // Anti-Uniform Maximal-Contrast Transition Policy:
  // Never stays in current_regime, never visits alpha=0.5!
  // SAT/Exploit poles {0: Shadow, 2: CDACK Laser} <-> Clash/Explore poles {1: Clash, 3: Relocate Shock}
  if (current_regime == 0 || current_regime == 2) {
    // Currently in SAT/Exploit pole -> snap to Clash or Relocate Shock!
    const bool high_lbd_thrash = (ema_lbd_fast > ema_lbd_slow * 1.04) || (ema_lbd_fast > 7.5);
    int cand = high_lbd_thrash ? 1 : 3;
    if (cand == prev_regime) cand = (cand == 1) ? 3 : 1;
    return cand;
  }
  // Currently in Clash/Explore pole {1, 3} -> snap to CDACK Laser or Shadow SAT!
  int cand = (short_lbd3_in_regime >= 12) ? 2 : 0;
  if (cand == prev_regime) cand = (cand == 2) ? 0 : 2;
  return cand;
}

void BangBangSwitchEngine::log_trace_row(int lbd, uint32_t cur_trail_sz, const SwitchStats &st) {
  if (!trace_fp) return;
  double ap = 0.5, ad = 0.95, ah = 0.5;
  current_alphas(ap, ad, ah);
  uint64_t xprop = 0, xres = 0;
  for (int i = 0; i < SW_NUM_REGIMES; ++i) {
    for (int j = 0; j < SW_NUM_REGIMES; ++j) {
      if (i != j) {
        xprop += st.prop_reason_uses[i][j];
        xres += st.resolve_antecedents[i][j];
      }
    }
  }
  std::fprintf(trace_fp, "%llu,%d,%s,%.3f,%.3f,%.3f,%d,%.3f,%.3f,%u,%llu,%llu,%llu\n",
               (unsigned long long) cube_conflicts, current_regime,
               regime_name(opt.mode, current_regime),
               ap, ad, ah, lbd, ema_lbd_fast, ema_lbd_slow, cur_trail_sz,
               (unsigned long long) stagnation_confls,
               (unsigned long long) xprop, (unsigned long long) xres);
}

void BangBangSwitchEngine::on_learned_clause(int64_t clause_id, int clause_size, SwitchStats &st) {
  if (opt.mode == SW_NONE) return;
#ifndef SHAMAN_STUB_CADICAL
  if (!internal) return;
  // Filter out external propagator reason clauses: track ONLY true CDCL conflict-learned clauses!
  if (internal->from_propagator) return;

  const uint64_t t0 = sw_rdtsc();

  // 1 & 2. Research-only cross-regime 1-UIP clause-transfer telemetry (OFF by default in v2.5 production!)
  // Stripping this loop when !opt.telemetry eliminates the internal->analyzed scan & clause_meta writes (<0.9% overhead).
  if (__builtin_expect(opt.telemetry || trace_fp != nullptr, 0)) {
    if ((cube_conflicts & 15u) == 0u || trace_fp != nullptr) {
      scan_trail_transfers(st);
    } else {
      last_trail_scanned = internal->trail.size();
    }

    if (internal->conflict && !internal->conflict->moved && internal->conflict->redundant) {
      record_clause_use(internal->conflict->id, true, st);
    }
    CaDiCaL::Clause *const ext_r = internal->external_reason;
    for (int lit : internal->analyzed) {
      CaDiCaL::Clause *r = internal->var(lit).reason;
      if (r && r != ext_r && !r->moved && r->redundant) {
        record_clause_use(r->id, true, st);
      }
    }
  }

  // 3. Compute exact LBD (glue) of the newly learned clause in O(len) ~15 ns
  int lbd = 0;
  if (clause_size <= 1) {
    lbd = 1;
  } else {
    uint64_t lmask = 0;
    int hi_lv[16];
    int n_hi = 0;
    for (int ilit : internal->clause) {
      const int lv = internal->var(ilit).level;
      if (lv <= 0) continue;
      if (lv < 64) {
        const uint64_t b = 1ULL << (unsigned) lv;
        if (!(lmask & b)) { lmask |= b; lbd++; }
      } else {
        bool seen = false;
        for (int k = 0; k < n_hi; ++k) if (hi_lv[k] == lv) { seen = true; break; }
        if (!seen) {
          if (n_hi < 16) hi_lv[n_hi++] = lv;
          lbd++;
        }
      }
    }
    if (lbd < 1) lbd = 1;
  }
  last_learned_lbd = lbd;

  // 4. Tag newly born clause only when research telemetry is enabled (zero memory/CPU in production)
  if (__builtin_expect((opt.telemetry || trace_fp != nullptr) && clause_id > cube_start_cid, 0)) {
    const size_t off = (size_t) (clause_id - cube_start_cid);
    if (off >= clause_meta.size()) {
      const size_t new_sz = std::max(off + 1024u, clause_meta.size() * 2u + 4096u);
      clause_meta.resize(new_sz, 0x0Fu);
    }
    clause_meta[off] = (uint8_t) (current_regime & 0x0Fu);
  }

  // 5. Update conflict & LBD statistics + streaming stagnation monitor
  cube_conflicts++;
  regime_conflicts++;
  st.regime_conflicts[current_regime]++;
  st.clauses_learned[current_regime]++;
  st.lbd_sum[current_regime] += (double) lbd;
  if (lbd <= 3) {
    st.short_lbd3_learned[current_regime]++;
    short_lbd3_in_regime++;
  }

  const uint32_t cur_trail = (uint32_t) internal->trail.size();
  if (cube_conflicts == 1) {
    ema_lbd_fast = (double) lbd;
    ema_lbd_slow = (double) lbd;
    best_lbd_in_regime = (double) lbd;
    max_trail_in_regime = cur_trail;
  } else {
    ema_lbd_fast = 0.90 * ema_lbd_fast + 0.10 * (double) lbd;
    ema_lbd_slow = 0.985 * ema_lbd_slow + 0.015 * (double) lbd;
  }

  // Prime EVSIDS / initial regime knobs cleanly after conflict #1!
  if (!evsids_primed) {
    evsids_primed = true;
    apply_regime_knobs(current_regime, false, st);
  }

  // Update stagnation counter (progress = LBD falling OR deeper trail OR glue<=2 clause)
  bool progressed = false;
  if (ema_lbd_fast < best_lbd_in_regime * 0.985) {
    best_lbd_in_regime = ema_lbd_fast;
    progressed = true;
  }
  if (cur_trail > max_trail_in_regime + 8u) {
    max_trail_in_regime = cur_trail;
    progressed = true;
  }
  if (lbd <= 2) {
    progressed = true;
  }
  if (progressed) {
    stagnation_confls = (stagnation_confls > 4) ? (stagnation_confls / 2) : 0;
  } else {
    stagnation_confls++;
  }

  // Optional CSV trace logging (0 overhead when trace_fp == nullptr)
  if (trace_fp && (cube_conflicts <= 200 || (cube_conflicts & 3u) == 0u)) {
    log_trace_row(lbd, cur_trail, st);
  }

  // 6. Regime Switch Decision Logic (Arm S1 / Arm S2 / Arm S3)
  int next_reg = -1;
  bool is_stag_snap = false;
  if (opt.mode == SW_BANGBANG_CYCLE) {
    if (cube_conflicts >= next_epoch_conflict) {
      epoch_index++;
      next_epoch_conflict = cube_conflicts + (uint64_t) epoch_length_for(epoch_index);
      next_reg = (current_regime + 1) & 3;
    }
  } else if (opt.mode == SW_BIMODAL_ALPHA_JOLT) {
    if (cube_conflicts >= next_epoch_conflict) {
      epoch_index++;
      next_epoch_conflict = cube_conflicts + (uint64_t) epoch_length_for(epoch_index);
      next_reg = current_regime ^ 1;
    }
  } else if (opt.mode == SW_BANGBANG_STAGNATION) {
    if ((int) regime_conflicts >= opt.min_dwell &&
        ((int) stagnation_confls >= opt.stag_k || (int) regime_conflicts >= opt.max_dwell)) {
      next_reg = pick_stagnation_target();
      is_stag_snap = true;
    }
  }

  if (next_reg >= 0 && next_reg != current_regime) {
    prev_regime = current_regime;
    current_regime = next_reg;
    regime_conflicts = 0;
    stagnation_confls = 0;
    best_lbd_in_regime = ema_lbd_fast;
    max_trail_in_regime = cur_trail;
    short_lbd3_in_regime = 0;
    last_boost_confl = ~0ULL;
    st.switches++;
    if (is_stag_snap) st.stagnation_snaps++;
    apply_regime_knobs(current_regime, true, st);
    if (trace_fp) log_trace_row(lbd, cur_trail, st);
  }

  st.ticks_switch += sw_rdtsc() - t0;
#else
  (void) clause_id;
  (void) clause_size;
  (void) st;
#endif
}

void BangBangSwitchEngine::on_backtrack(size_t /*new_level*/, uint32_t /*cur_trail_sz*/, SwitchStats &st) {
  if (opt.mode == SW_NONE) return;
  const uint64_t t0 = sw_rdtsc();
  bt_budget_rem = 1;
  wf_reasons_this_confl = 0;
#ifndef SHAMAN_STUB_CADICAL
  if (internal && internal->trail.size() < last_trail_scanned) {
    last_trail_scanned = internal->trail.size();
  }
#endif
  st.ticks_switch += sw_rdtsc() - t0;
}

int BangBangSwitchEngine::decide_cdack_dynx(const CarryKnifeState &ck,
                                            const std::vector<int8_t> &val,
                                            const std::vector<Mask> &mask,
                                            const std::vector<uint32_t> &stamp,
                                            const std::vector<int8_t> &dphase,
                                            int phase_override) const {
  if (!M || ck.last_confl_pbs.empty()) return 0;
  int best_v = 0;
  float best_h = -1.0f;
  const size_t nv = val.size();
  for (uint16_t rpb : ck.last_confl_pbs) {
    if (mask[(size_t) rpb] != 0x6u) continue;
    const PairBit &p = M->pb[(size_t) rpb];
    if (p.d <= 0 || stamp[(size_t) p.d] <= root_trail_sz) continue;
    const int fv = (p.f > 0 && (size_t) p.f < nv && M->var_pb[(size_t) p.f] >= 0 && val[(size_t) p.f] == 0) ? p.f : 0;
    if (!fv) continue;
    const float h = ck.heat_of_pb((int) rpb);
    if (h > best_h) { best_h = h; best_v = fv; }
  }
  if (!best_v) return 0;
  if (phase_override != 0) return (phase_override > 0) ? best_v : -best_v;
  return (dphase[(size_t) best_v] > 0) ? best_v : -best_v;
}

int BangBangSwitchEngine::decide_neglected_round(const std::vector<int8_t> &val,
                                                 const std::vector<Mask> &mask,
                                                 const std::vector<int8_t> &dphase) const {
  if (!M || num_steps <= 0) return 0;
  int best_s = -1;
  uint32_t best_hits = std::numeric_limits<uint32_t>::max();
  const int R = std::min(num_steps, (int) round_hits.size());
  const size_t nv = val.size();
  for (int s = 0; s < R; ++s) {
    if (round_hits[(size_t) s] >= best_hits) continue;
    bool found_unassigned = false;
    for (uint32_t pb : round_prims[(size_t) s]) {
      if (__builtin_popcount((unsigned) mask[pb]) <= 1) continue;
      const PairBit &p = M->pb[pb];
      if ((p.f > 0 && (size_t) p.f < nv && M->var_pb[(size_t) p.f] >= 0 && val[(size_t) p.f] == 0) ||
          (p.d > 0 && (size_t) p.d < nv && M->var_pb[(size_t) p.d] >= 0 && val[(size_t) p.d] == 0)) {
        found_unassigned = true;
        break;
      }
    }
    if (found_unassigned) {
      best_hits = round_hits[(size_t) s];
      best_s = s;
    }
  }
  if (best_s < 0) return 0;

  // Prefer dynamic 'x' in neglected round, else open primary 'f' (strictly observed vars!)
  const uint32_t sc = shock_cycle % 3u;
  int cand_v = 0;
  for (uint32_t pb : round_prims[(size_t) best_s]) {
    const Mask m = mask[pb];
    if (__builtin_popcount((unsigned) m) <= 1) continue;
    const PairBit &p = M->pb[pb];
    if (m == 0x6u && p.f > 0 && (size_t) p.f < nv && M->var_pb[(size_t) p.f] >= 0 && val[(size_t) p.f] == 0) {
      cand_v = p.f;
      break;
    }
    if (!cand_v && p.f > 0 && (size_t) p.f < nv && M->var_pb[(size_t) p.f] >= 0 && val[(size_t) p.f] == 0) {
      cand_v = p.f;
    }
  }
  if (!cand_v) return 0;
  if (sc == 0u) return -cand_v; // all-0 shock
  if (sc == 1u) return +cand_v; // all-1 shock
  return (dphase[(size_t) cand_v] > 0) ? -cand_v : +cand_v; // invert-saved shock
}

int BangBangSwitchEngine::decide_uniform_blend(WavefrontEngine &wf_eng,
                                               const CarryKnifeState &ck,
                                               const std::vector<int8_t> &val,
                                               const std::vector<Mask> &mask,
                                               const std::vector<uint32_t> &stamp,
                                               const std::vector<int8_t> &dphase,
                                               uint32_t cur_trail_sz,
                                               SwitchStats &st) {
  // Scientific Control (alpha = 0.5): lukewarm 50/50 mix of MCAO + CDACK + uniform polarity!
  if (!M) return 0;
  const uint32_t t = uniform_toggle++;
  int lit = 0;
  if ((t & 1u) == 0u) {
    // 50% MCAO with lukewarm 0-polarity (alternating anti-phase / constructive)
    WavefrontStats dummy_wf{};
    lit = wf_eng.decide(val, mask, stamp, dphase, cur_trail_sz, dummy_wf, 0);
  } else {
    // 50% CDACK with lukewarm alternating polarity (saved vs inverted)
    const int ov = ((t & 2u) != 0u) ? 0 : (((t & 4u) != 0u) ? 1 : -1);
    lit = decide_cdack_dynx(ck, val, mask, stamp, dphase, ov);
  }
  if (lit) st.decide_uniform++;
  return lit;
}

int BangBangSwitchEngine::decide(WavefrontEngine &wf_eng,
                                 WavefrontStats &wf_st,
                                 const CarryKnifeState &ck,
                                 const std::vector<int8_t> &val,
                                 const std::vector<Mask> &mask,
                                 const std::vector<uint32_t> &stamp,
                                 const std::vector<int8_t> &dphase,
                                 uint32_t cur_trail_sz,
                                 SwitchStats &st) {
  if (opt.mode == SW_NONE || !M) return 0;
  if (__builtin_expect(!root_captured, 0)) {
    root_captured = true;
    root_trail_sz = cur_trail_sz;
    cube_started = true;
  }
  if (bt_budget_rem <= 0) return 0;

  const uint64_t t0 = sw_rdtsc();
  int lit = 0;

  if (opt.mode == SW_UNIFORM_BLEND) {
    lit = decide_uniform_blend(wf_eng, ck, val, mask, stamp, dphase, cur_trail_sz, st);
  } else if (opt.mode == SW_BIMODAL_ALPHA_JOLT) {
    if (current_regime == 0) {
      // Pole 0 (LOW ALPHA): hub weight 0.05x -> suppress hub override (yield cleanly to fast-decay EVSIDS!)
      lit = 0;
    } else {
      // Pole 1 (HIGH ALPHA): hub weight 8.0x -> laser boost carry hubs + CDACK dyn-x closure!
      if ((regime_conflicts & 31u) == 0u && last_boost_confl != cube_conflicts) {
        last_boost_confl = cube_conflicts;
        boost_carry_hubs(ck, val, 8.0, st);
      }
      lit = decide_cdack_dynx(ck, val, mask, stamp, dphase, 0);
      if (lit) st.decide_bimodal++;
    }
  } else {
    // 4-Regime Polarized Bang-Bang (Arm S1 & Arm S2)
    switch (current_regime) {
    case 0: // REG_SHADOW_SAT: Anti-Phase Δφ = π carry suppression + quiet-Ch shutter!
      lit = wf_eng.decide(val, mask, stamp, dphase, cur_trail_sz, wf_st, -1);
      if (lit) st.decide_shadow++;
      break;
    case 1: // REG_CLASH_UNSAT: Constructive Δφ = 0 carry reinforcement to mine short LBD<=3 clauses!
      lit = wf_eng.decide(val, mask, stamp, dphase, cur_trail_sz, wf_st, +1);
      if (lit) st.decide_clash++;
      break;
    case 2: // REG_CDACK_LASER: 8.0x laser boost on top causal carry hubs + CDACK sticky dyn-x!
      if ((regime_conflicts & 31u) == 0u && last_boost_confl != cube_conflicts) {
        last_boost_confl = cube_conflicts;
        boost_carry_hubs(ck, val, 8.0, st);
      }
      lit = decide_cdack_dynx(ck, val, mask, stamp, dphase, 0);
      if (lit) st.decide_cdack++;
      break;
    case 3: // REG_RELOCATE_SHOCK: inverse-frequency neglected-round exploration + shock polarity!
      if ((regime_conflicts & 31u) == 0u && last_boost_confl != cube_conflicts) {
        last_boost_confl = cube_conflicts;
        boost_neglected_rounds(val, mask, st);
      }
      lit = decide_neglected_round(val, mask, dphase);
      if (lit) st.decide_relocate++;
      break;
    default:
      break;
    }
  }

  if (lit != 0) {
    bt_budget_rem--;
    st.decisions_made++;
  }
  st.ticks_switch += sw_rdtsc() - t0;
  return lit;
}

} // namespace shaman
