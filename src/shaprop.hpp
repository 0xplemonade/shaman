// shaprop.hpp -- exact SHA-256 pair-domain propagator for CaDiCaL (IPASIR-UP).
#pragma once
#include "bangbang_switch.hpp"
#include "cadical.hpp"
#ifndef SHAMAN_CADICAL_V25
#include "automod_v25.hpp"
#endif
#include "carry_knife.hpp"
#include "ew_adder.hpp"
#include "kc2_adaptive.hpp"
#include "model.hpp"
#include "pincer_dir.hpp"
#include "pincer_heuristics.hpp"
#include "r3max_prop.hpp"
#include "seismic_optics.hpp"
#include "sha_nnue.hpp"
#include "wavefront_mcao.hpp"
#include <array>
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

namespace shaman {

class FiberEngine;
class FiberTracker;

#ifdef SHAMAN_CADICAL_V25
inline void v25_notify_cube(CaDiCaL::Solver *s, int first, int last, int cut_lo, int cut_hi) {
  s->v25_on_new_cube(first, last, cut_lo, cut_hi);
}
inline void v25_apply_config(CaDiCaL::Solver *s, const CaDiCaL::AutoModV25Config &cfg,
                             const std::vector<CaDiCaL::ShaVarMeta> &meta, int nvars) {
  if (!meta.empty()) s->set_v25_var_meta(meta.data(), nvars);
  s->set_v25_config(cfg);
}
inline CaDiCaL::AutoModV25Stats v25_read_stats(const CaDiCaL::Solver &s) {
  return s.get_v25_stats();
}
#else
inline void v25_notify_cube(CaDiCaL::Solver *, int, int, int, int) {}
inline void v25_apply_config(CaDiCaL::Solver *, const CaDiCaL::AutoModV25Config &,
                             const std::vector<CaDiCaL::ShaVarMeta> &, int) {}
inline CaDiCaL::AutoModV25Stats v25_read_stats(const CaDiCaL::Solver &) { return {}; }
#endif


enum class NnueMode : uint8_t {
  OBSERVE = 0,
  RESTART = 1,
  ADAPTIVE = 2,
};

inline const char *nnue_mode_name(NnueMode m) {
  switch (m) {
  case NnueMode::OBSERVE: return "observe";
  case NnueMode::RESTART: return "restart";
  case NnueMode::ADAPTIVE: return "adaptive";
  }
  return "observe";
}

inline bool parse_nnue_mode(const std::string &s, NnueMode &out) {
  if (s == "observe" || s == "0") { out = NnueMode::OBSERVE; return true; }
  if (s == "restart" || s == "1") { out = NnueMode::RESTART; return true; }
  if (s == "adaptive" || s == "2") { out = NnueMode::ADAPTIVE; return true; }
  return false;
}

struct PropOptions {
  bool propagate = true; // false: observe the variables but never propagate
  bool bitslice = true;  // XOR3 / Ch / Maj bit slices
  bool chain = true;     // whole additions (carry-state dynamic programme)
  bool gauss = false;    // Gaussian elimination on each Sigma/sigma XOR system
  bool selfcheck = false; // compare the incremental state with a recomputation
  bool minimize = true;  // minimise reason clauses
  bool forgettable = false; // may CaDiCaL delete reason clauses again?
  int keep_short_reasons = 0; // when forgettable && >0, retain minimized reasons with len <= K permanently (capped)
  int chain_window = 31; // widest window a chain reason may use (31 = all)
  // Decisions made by the propagator before CaDiCaL's own heuristic:
  //   0 none, 1 XOR differences of the state and message words (the
  //   characteristic), 2 every XOR-difference variable.
  int decide = 0;
  // Order of the candidates: 0 Mendel (W from the last step down, then A,
  // then E; MSB first), 1 by step ascending, 2 by step descending.
  int decide_order = 0;
  bool decide_saving = true; // reuse the last value of a candidate
  // Word-wise decisions of cadical-sha256 (wordwise.hpp), asked before the
  // decisions above: 0 off, 1 as published, 2 with its three quirks fixed.
  // Opt-in variants (1 and 2 stay exactly as they are):
  //   3: 1 with dead-state pruning, an open input with the open output, and
  //      the refined bit's d decided first for a 'u' or 'n' too, as the
  //      original does (its port in mode 1 decides g, then f);
  //   4: 2 with the same pruning and additions, marking an addition only when
  //      one of its words changes as the engine reads it ('-', '0' and '1'
  //      are alike) and never on its carries, which the engine does not read.
  int ww = 0;
  bool ww_bt_clear = false;  // modes 3 and 4 only: forget every mark on backtrack
  bool ww_msb_first = false; // modes 3 and 4 only: refined bits from the MSB down
  bool ww_rearm = false;     // modes 3 and 4 only, not with ww_bt_clear: decide as a scan of all additions would
  // modes 3 and 4 only: a dead sum also drops the islands that an
  // intermediate input's '?' read as '-' may have misled (wordwise.hpp, hyp)
  bool ww_prune_hyp = false;
  // shaman v2 experimental Lean-4-certified upgrades (all default off = byte-identical baseline):
  bool ww_v2 = false;         // upgraded wordwise engine (lift cnt>10, bit-31 'x', nopen=1..5)
  bool joint_mc = false;      // joint (Maj+Sigma0 -> A/V) and (Ch+Sigma1 -> T) bit-column coupling
  bool joint_delta = false;   // coupled 4-column (S1+Ch / S0+Maj) probing on fdeltas
  bool gauss_stride2 = false; // O(1) GF(2) s1 stride-2 & cross-step s0 chain propagation
  bool m9_r10_prop = false;   // exact 128-state M9 <-> R10 (dA6=0) bit-automaton propagator
  bool r10ab_only = false;    // derived R10ab/R11ab/R12ab DeltaRels only (0% 128-state overhead)
  bool m9_cb_decide = false;  // prioritize E9L LSB-to-MSB + Me9_cf in cb_decide (bounded release)
  bool f1_r12_dfa = false;    // exact 1-byte (8-state) dE10-coupled existential Step-12 Ch DFA
  bool f1_conflict_only = false; // with --f1-r12-dfa: forward 8-state conflict pass only (skip backward unit projection)
  bool dw27_prop = false;     // exact 336-state coupled dW19 + s0(W12) + dW27 (ds0(W12)==ds1(W16)) propagator
  bool dw27_conflict_only = false; // with --dw27-prop: forward conflict pass only (skip backward unit projection)
  bool r18_dfa = false;       // exact Step-18 coupled dA18==H + dE18==0 bit-level DFA propagator
  bool r18_conflict_only = false; // with --r18-dfa: conflict-only pass (skip unit emission)
  bool m9_exact_2048 = false; // exact 256-byte 2048-state M9 tuple bitset propagator
  bool m9_exact_conflict_only = false; // with --m9-exact-2048: conflict-only pass (skip unit emission)
  // shaman v2.1 unified breakthroughs (all default off = byte-identical shaman_v2):
  // 1. WeightCraft-SHANet int8 AVX2 neural opening heuristic (--wc-prior)
  bool wc_prior = false;
  bool wc_v2 = false;          // WeightCraft v2 (4x TPU v6e-distilled 85.36 KB INT8, ~1.4 us/eval)
  int wc_topk = 48;
  int wc_max_confl = 64; // hand off cleanly to VSIDS/ww after opening conflicts (0 = unlimited)
  int wc_reeval_confl = 0; // >0: re-evaluate live cavity board every N conflicts while dc < wc_max_confl (0=root-only)
  bool wc_neural_phase = true;
  bool wc_feas_mask = true; // E6 exact 'x'-cell feasibility mask (default ON; --no-wc-feas-mask disables for v2.3 parity)
  // 2. Pincer-MITM directional cb_decide / word-wise ordering (--dir=...)
  PincerDir dir = PincerDir::DEFAULT;
  int first_step = -1; // -1: auto-detect active differential window start
  int last_step = -1;  // -1: auto-detect active differential window end
  int cut_lo = -1;     // -1: auto-detect open cavity lower shoulder
  int cut_hi = -1;     // -1: auto-detect open cavity upper shoulder
  int dir_guide = 0;
  int dir_depth = 12;
  bool dir_seam_first = true;
  // 3. Analytical <1ms Fourier-Null (w=1,4) Spectral_Prior SAT-Hunter (--spectral-sat)
  bool spectral_sat = false;
  double spectral_thresh = 0.04;
  // 4. shaman_pincer: High & Low, NEVER in the Middle heuristics (all default off = bit-for-bit v2.1 parity)
  int pincer_bits = 0;                               // --pincer-bits=K (0=off, 1..15)
  PincerBitMode pincer_mode = PincerBitMode::SOFT;   // --pincer-mode=hard|soft
  float pincer_boost = 4.0f;                         // --pincer-boost=F (soft boost multiplier, e.g. 4x/16x)
  int pincer_topk = 64;                              // --pincer-topk=N (soft candidate cap; 0=all)
  int pincer_max_confl = -1;                         // --pincer-max-confl=C (-1=auto: 0 for hard, 64 for soft/round)
  bool pincer_mrv = true;                            // --pincer-mrv / --no-pincer-mrv
  PolarPhaseMode polar_phase = PolarPhaseMode::OFF;  // --polar-phase=off|bimodal|all1|all0|ch_sever
  PolarWordScope polar_scope = PolarWordScope::AE;   // --polar-words=ae|e|aew
  int polar_release_confl = 0;                       // --polar-release-confl=C (0=persistent, >0=unphase after C confl)
  bool pincer_round = false;                         // --pincer-round (Outward-In Round Pincer)
  bool pincer_round_vals = false;                    // --pincer-round-vals (include outer-anchor f vals in round pincer)
  bool pincer_combo = false;                         // --pincer-combo (Combined Multi-Directional Pincer)
  bool pincer_any() const {
    return pincer_bits > 0 || polar_phase != PolarPhaseMode::OFF || pincer_round || pincer_combo;
  }
  // 5. shaman_v2.5 Fusion Labs (ALL default OFF => exact shaman_v2.3 parity!)
  //   - Lab B: Exact O(1) EW virtual adder (--ew-adder via Model::ews) + STA/LTA+ETAS restart (--seismic-etas-restart=1)
  SeismicOptions seismic;
  //   - Lab C: Polarized Bang-Bang (--bangbang=cycle|stagnation|bimodal) + CDACK (--carry-knife=5) + MCAO (--wavefront-mcao)
  WavefrontOptions wf;
  CarryKnifeConfig ck;
  SwitchOptions sw;
  //   - AutoModSAT G3_M1 (--automod-g3m1) & G3_M3 (--sha-carry-phase) mirror flags for detect_bridge_bounds
  bool automod_g3m1 = false;
  bool automod_sha_carry_phase = false;
  // 6. Stockfish-style 138ns SHA-NNUE-CF incremental evaluator (default OFF => 100% bit-exact parity!)
  //    SAFETY: A-lite cooldown-gated soft restart ONLY (ZERO unsound pruning!).
  bool nnue = false;
  NnueMode nnue_mode = NnueMode::OBSERVE;
  bool nnue_ctx = true;           // enable 1,024 pair-context features (matches trained weights)
  float nnue_surv_drop = 0.45f;   // trigger when score_survival drops >= drop below root/EMA
  float nnue_dead_thresh = 0.85f; // trigger when score_dead_prob >= thresh
  int nnue_min_lvl = 8;           // minimum decision level for NNUE soft restart
  int nnue_jump = 0;              // 0: full level-0 (restart) or lim/2 (adaptive); >0: lvl - jump
  int nnue_cooldown = 32;         // minimum real conflicts between NNUE restarts (ZERO livelock!)
  int nnue_eval_every = 8;        // evaluate every N cb_decide calls
  int nnue_streak = 2;            // consecutive doomed evals required in adaptive mode
  // 7. Generic shifted-round & R3_MAX_0G controls (configured via RoundProfile / CLI; all default OFF)
  bool use_ew = true;                // --ew / --no-ew (disable 6-operand q_ew virtual adders in FAST preset)
  bool ew_conflict_only = false;     // --ew-conflict-only (forward q_ew conflicts only, zero bwd units/reasons)
  bool virt_conflict_only = false;   // --virt-conflict-only (forward q_ae conflicts only on virtual adders)
  bool ew_bwd_local = false;         // --ew-bwd-local (1-column A1==F[j+1] local q_ew backward units only)
  bool r3max_xor = false;            // --r3max-xor / --no-r3max-xor
  bool r3max_xor_ge = true;          // --r3max-xor-ge / --no-r3max-xor-ge (online GE vs 2WL-only)
  bool r40_cone_prop = false;        // --shift-cone / --r40-cone-prop
  int r40_cone_sh = -1;              // --shift=SH / --r40-cone-sh=SH (-1 = auto)
  int r40_cone_b = -1;               // --kick-bit=B (forwarded when explicitly set; -1 = CNF/meta auto)
  bool r40_mod_sigma = false;        // --mod-sigma / --no-mod-sigma (opt-in c q_mod_sigma constraints; default off)
  bool r40_dual_r17 = true;          // --no-dual-closure / --no-r40-dual-r17 disables DUAL_R_{17+sh}
  std::string topo_prior_path;       // --topo-prior=FILE
  bool topo_phase = true;            // --topo-phase / --no-topo-phase
  int topo_phase_release = 16;       // --topo-phase-release=C
  bool topo_decide = false;          // --topo-decide (OFF by default)
  int topo_max_confl = 64;           // --topo-max-confl=C
  bool r40_v_init_phase = false;     // set by --phase-init / --preset
  bool r40_all_flip = false;         // --phase-init=all_flip / --r40-all-flip
  int r40_phase_release = -1;        // --phase-release=first(-1)|0|C (default: per-var first-assign)
  int r40_seed = 0;                  // worker seed for protect_x / all_flip init phase
  Kc2Config kc2;                     // --phase-init=kc2 / --kc2=off|phase|full
  // --char-profile: at every conflict, count how much of the open state
  // characteristic is fixed (CharProfile).  It reads the trail and CaDiCaL's
  // conflict counter and returns nothing to the solver: the search is the
  // same with it and without it.
  bool char_profile = false;
  // With char_profile: a state characteristic to compare with, as literals
  // (per bit its difference variable and, where the difference is 1, the
  // first message's bit).  Meant for the characteristic the run ends in.
  std::vector<int> char_reference;
  uint64_t char_window = 1u << 20; // conflicts per window of the profile's history
  // With char_profile: the sampled conflicts, numbered from 0 in the order
  // they are sampled and ascending here, at which to keep what the propagator
  // had been told (CharProfile::dumps).
  std::vector<uint64_t> char_dump_at;
};

// --char-profile.  The state characteristic is, per bit of every A and E
// word, its XOR difference and, where that is 1, its sign.  A bit is fixed
// when its difference is assigned and, for a difference, f or g is too.  The
// open bits are those not fixed at the first decision; the open words those
// with a bit whose difference is open then.
//
// A conflict is sampled at the first backtrack after CaDiCaL counted one (unit
// propagation found it) or after this propagator returned a literal that was
// already false (it found it).  "At the conflict" is what the propagator had
// been told by then; assignments of the conflicting level that CaDiCaL had
// not notified yet are missing.  "After the backjump" is the state once the
// backtracks of that conflict are done.
//
// Against the reference: a bit is wrong if its difference, or the sign of its
// difference, is assigned and is not the reference's.  The good prefix of a
// conflict is the open bits that were fixed before the oldest wrong bit
// became wrong.  A conflict with no wrong bit counts in the last bucket, as
// if all open bits were good; with a wrong bit the prefix is never all.
struct CharProfile {
  enum { B = 17 }; // sixteenths of the open bits fixed; 16: all of them
  std::vector<std::string> words; // the open words, "A11"
  int open_bits = 0, xor_open_bits = 0;
  bool reference = false;       // a reference was given
  int ref_missing = 0;          // open bits whose difference the reference does not give
  int ref_root_conflicts = 0;   // bits fixed at the first decision against the reference
  uint64_t conflicts = 0;       // conflicts sampled
  uint64_t clashes = 0;         // of them, found by this propagator
  uint64_t continued = 0;       // further backtracks of a sampled conflict
  uint64_t other_backtracks = 0; // backtracks after no conflict (restarts and the like)
  uint64_t fixed_at[B] = {}, fixed_below[B] = {}, fixed_after[B] = {}, xor_at[B] = {};
  uint64_t joint_after[B][B] = {}; // [at the conflict][after the backjump]
  std::vector<uint64_t> words_at, words_after, words_xor_at; // by open words fully fixed
  uint64_t on_path = 0;         // conflicts with no wrong bit
  uint64_t wrong[8] = {};       // wrong bits: 0, 1, 2-3, 4-7, 8-15, 16-31, 32-63, 64 and more
  uint64_t good_prefix[B] = {};
  uint64_t joint_good[B][B] = {}; // [at the conflict][good prefix]
  struct Window { uint64_t n = 0, on_path = 0, fixed_at[B] = {}, good_prefix[B] = {}; };
  uint64_t window = 0;          // conflicts per window (opt.char_window)
  std::vector<Window> windows;  // the run in order
  // The open bits in the profile's order: the word ("A11"), the bit, the
  // variables of its difference and of the two messages' bits, and whether
  // its difference was open at the first decision (not only its sign).
  struct Bit { std::string word; int bit, d, f, g; bool xor_open; };
  std::vector<Bit> bits;
  // What the propagator had been told at one sampled conflict
  // (opt.char_dump_at): its trail in order, as literals; per literal the
  // first of the unbroken row of sampled conflicts at which that variable had
  // this value (it stood at every sampled conflict from `since` to this
  // one, whatever happened to it in between); and the trail's length when
  // each decision level began.  The counts are the profile's of this conflict.
  struct Dump {
    uint64_t conflict = 0;        // its number among the sampled conflicts
    int64_t solver_conflicts = 0; // CaDiCaL's count then
    int fixed = 0, below = 0, xor_fixed = 0, words = 0, words_xor = 0, wrong = 0, good = 0;
    std::vector<int> trail;
    std::vector<uint64_t> since;
    std::vector<uint32_t> lim;
  };
  std::vector<Dump> dumps;
};

// A source of clauses that follow from the formula, for example the clauses
// other searches learn.  next() fills `clause` and returns true, or returns
// false if it has none for now.
struct ClauseSource {
  virtual ~ClauseSource() {}
  virtual bool next(std::vector<int> &clause) = 0;
};

struct PropStats {
  uint64_t notified = 0, backtracks = 0, cb_propagate_calls = 0;
  uint64_t fn3_evals = 0, col_evals = 0, chain_evals = 0, chain_fwd_steps = 0, chain_bwd_steps = 0;
  uint64_t props_fn3 = 0, props_col = 0, props_chain = 0, props_virtual = 0;
  uint64_t confl_fn3 = 0, confl_col = 0, confl_chain = 0, confl_virtual = 0;
  uint64_t reasons = 0, reason_lits = 0, reason_lits_before = 0;
  uint64_t reason_window_cols = 0, reason_chain = 0;
  uint64_t explain_filter_calls = 0;
  uint64_t ticks_propagate = 0, ticks_explain = 0, ticks_notify = 0;
  uint64_t decisions = 0;
  uint64_t bwd_redundant = 0;
  uint64_t gauss_runs = 0, gauss_implied = 0, gauss_confl = 0, gauss_col_implied = 0;
  uint64_t ww_calls = 0, ww_visits = 0, ww_derived = 0, ww_decisions = 0, ticks_ww = 0;
  uint64_t ww_dead = 0; // modes 3 and 4: visits whose sum the scan proved dead
  uint64_t delta_evals = 0, props_delta = 0, confl_delta = 0;
  uint64_t props_elim_e2 = 0, confl_elim_e2 = 0, props_comp7 = 0, confl_comp7 = 0;
  uint64_t props_dual_e2 = 0, confl_dual_e2 = 0, props_w_elim = 0, confl_w_elim = 0;
  uint64_t joint_evals = 0, joint_checks = 0, props_joint = 0, confl_joint = 0;
  uint64_t joint_delta_evals = 0, joint_delta_checks = 0, props_joint_delta = 0, confl_joint_delta = 0;
  uint64_t ticks_joint_delta = 0;
  uint64_t s2_runs = 0, s2_implied = 0, s2_confl = 0;
  // Exact 128-state M9 <-> R10 bit-automaton telemetry (--m9-r10-prop)
  uint64_t m9r10_evals = 0, m9r10_props = 0, m9r10_confl = 0, m9r10_ticks = 0;
  uint64_t m9r10_r10a_kills = 0, m9r10_r10ab_kills = 0, m9r10_ma9_kills = 0, m9r10_r13_kills = 0;
  // M9 cb_decide telemetry (--m9-cb-decide)
  uint64_t m9_cb_decisions = 0, m9_cb_e9l_dec = 0, m9_cb_me9_dec = 0, m9_cb_ticks = 0;
  // Exact 1-byte (8-state) dE10-coupled Step-12 Ch DFA telemetry (--f1-r12-dfa)
  uint64_t f1_evals = 0, f1_props = 0, f1_confl = 0, f1_ticks = 0;
  // Exact 336-state coupled dW19 + s0(W12) + dW27 propagator telemetry (--dw27-prop)
  uint64_t dw27_evals = 0, dw27_props = 0, dw27_confl = 0, dw27_ticks = 0;
  // Exact Step-18 coupled dA18==H + dE18==0 DFA propagator telemetry (--r18-dfa)
  uint64_t r18_evals = 0, r18_props = 0, r18_confl = 0, r18_ticks = 0;
  // Exact 256-byte 2048-state M9 tuple bitset propagator telemetry (--m9-exact-2048)
  uint64_t m9ex_evals = 0, m9ex_props = 0, m9ex_confl = 0, m9ex_ticks = 0;
  uint64_t imported = 0, import_skipped = 0; // clauses taken from `import`, and those left out
  uint64_t short_reasons_kept = 0; // short reason clauses promoted to permanent external clauses
  // shaman v2.1 telemetry
  uint64_t wc_evals = 0, wc_decisions = 0, ticks_wc = 0;
  uint64_t dir_decisions = 0;
  uint64_t spectral_evals = 0, spectral_phases = 0, ticks_spectral = 0;
  // shaman_pincer telemetry
  uint64_t pincer_decisions = 0;
  uint64_t pincer_polar_low_dec = 0;
  uint64_t pincer_polar_high_dec = 0;
  uint64_t pincer_middle_dec = 0;
  uint64_t pincer_round_outer_dec = 0;
  uint64_t pincer_round_mid_dec = 0;
  uint64_t polar_phase_vars = 0;
  uint64_t polar_phase_zeros = 0;
  uint64_t polar_phase_ones = 0;
  uint64_t polar_phase_ch_severs = 0;
  uint64_t polar_phase_released = 0;
  uint64_t ticks_pincer = 0;
  // shaman_v2.5 fusion telemetry
  uint64_t ew_evals = 0, props_ew = 0, confl_ew = 0;
  SeismicStats seismic;
  WavefrontStats wf;
  CarryKnifeStats ck;
  SwitchStats sw;
  // SHA-NNUE-CF telemetry
  uint64_t nnue_updates = 0;
  uint64_t nnue_evals = 0;
  uint64_t nnue_restarts = 0;
  uint64_t nnue_live_hits = 0;
  uint64_t nnue_selfchecks = 0;
  uint64_t ticks_nnue_update = 0;
  uint64_t ticks_nnue_eval = 0;
  double nnue_sum_surv = 0.0;
  double nnue_sum_dead = 0.0;
  double nnue_sum_spine = 0.0;
  double nnue_min_surv = 1e9;
  double nnue_max_surv = -1e9;
  double nnue_root_surv = 0.0;
};

class ShaProp : public CaDiCaL::ExternalPropagator {
public:
  ShaProp(CaDiCaL::Solver *solver, const Model &model, const PropOptions &opt);
  ~ShaProp() override;

  void notify_assignment(const std::vector<int> &lits) override;
  void notify_new_decision_level() override;
  void notify_backtrack(size_t new_level) override;
  bool cb_check_found_model(const std::vector<int> &model) override;
  void attach_fiber(FiberEngine *eng, int worker_id = 0);
  bool attach_r3max(const Cnf &cnf, bool verify_xors, std::string &err);
  const R3MaxXorProp &r3max_xor_prop() const { return r3max_xor; }
  const R40ConeProp &r40_cone_prop() const { return r40_cone; }
  const TopoPrior &topo_prior_ref() const { return topo_prior; }
  const Kc2Adaptive &kc2_ref() const { return kc2_eng; }
  size_t r40_px_locked_count() const { return r40_px_locked_cnt; }
  int64_t r40_px_released_confl() const { return r40_px_released_at; }
  int cb_decide() override;
  // Initial decision phase of variable v (+v true, -v false); default false.
  void set_decide_phase(int lit);
  // Record a static daemon initial S->phase(lit) (e.g. S->phase(-pb.d)) so on_new_cube()
  // restores it instead of wiping it with solver->unphase() (permanent M1/M2 fix!).
  void record_static_phase(int lit);
  // Daemon mode hook: reset ALL per-cube v2.3 & v2.5 state before a new CubeJob.
  void on_new_cube(int first_step, int last_step, int cut_lo, int cut_hi);
  std::unique_ptr<FiberTracker> fiber_tracker;
  bool ext_from_fiber = false;
  void seismic_on_learn(const std::vector<int> &lits);
  void on_learn_clause(const std::vector<int> &lits);
  void seismic_dump_diagnostics() const { seismic_eng.dump_diagnostics(stats.seismic); }
  void attach_switch_tracer(SwitchTracerHandle *h) { bind_switch_tracer(h, &sw_eng, &stats.sw); }
  bool ck_state_is_clean() const {
    for (float h : ck.prim_heat) if (h != 0.0f) return false;
    for (uint8_t u : ck.prim_in_hot) if (u != 0) return false;
    return ck.hot_pool.empty() && ck.last_confl_pbs.empty() && ck.bt_count == 0
           && ck.decisions_since_bt == 0 && ck.heat_inc == 1.0f
           && !ck.root_trail_captured && ck.root_trail_sz == 0 && dphase == static_dphase;
  }
  bool v25_state_is_clean() const {
    if (dphase != static_dphase) return false;
    if (wc_ready || wc_active || wc_last_eval_confl != -1 || !wc_gvars.empty() || !wc_phased_vars.empty()) return false;
    if (opt.seismic.active() && !seismic_eng.is_clean()) return false;
    if (need_wf && !wf_eng.is_clean()) return false;
    if (need_ck && !ck_state_is_clean()) return false;
    if (opt.sw.mode != SW_NONE && !sw_eng.is_clean()) return false;
    if (opt.nnue && (nnue_root_captured || nnue_dec_ctr != 0 || nnue_bad_streak != 0)) return false;
    return true;
  }
  int resolved_first_step() const { return eff_first; }
  int resolved_last_step() const { return eff_last; }
  int resolved_cut_lo() const { return eff_cut_lo; }
  int resolved_cut_hi() const { return eff_cut_hi; }
  int cb_propagate() override;
  int cb_add_reason_clause_lit(int propagated_lit) override;
  // Clauses of `import` go to the solver one at a time, at decision level 0
  // only (after a restart, say), and only if the propagator observes every
  // variable of the clause, which CaDiCaL requires of an external clause.
  bool cb_has_external_clause(bool &is_forgettable) override;
  int cb_add_external_clause_lit() override;
  ClauseSource *import = nullptr;
  bool import_forgettable = false; // may CaDiCaL delete an imported clause again?

  PropStats stats;
  // When set, every reason clause handed to the solver is also appended here
  // (0-terminated), so it can be audited against the original formula.
  std::vector<int> *audit = nullptr;
  // The profile of opt.char_profile so far (a conflict whose backtracks are
  // not over yet is counted as it stands).
  struct U128 {
    uint64_t lo = 0, hi = 0;
    inline bool any() const { return (lo | hi) != 0; }
    inline bool empty() const { return (lo | hi) == 0; }
    inline U128 operator&(const U128 &o) const { return {lo & o.lo, hi & o.hi}; }
    inline U128 operator|(const U128 &o) const { return {lo | o.lo, hi | o.hi}; }
    inline U128 operator~() const { return {~lo, ~hi}; }
    inline U128 &operator&=(const U128 &o) { lo &= o.lo; hi &= o.hi; return *this; }
    inline U128 &operator|=(const U128 &o) { lo |= o.lo; hi |= o.hi; return *this; }
  };
  struct M9R10State {
    bool active = false;
    bool dirty = false;
    bool has_r10ab = false;
    bool has_ma9 = false;
    bool has_r13 = false;
    WordPB E9{}, Me9_cf{}, C_DE9ADD{}, E10{}, S1_10{}, Ch_10{}, E8{}, E7{}, C_H{};
    WordPB A10{}, S0_10{}, Maj_10{};
    WordPB A9{}, S0_9{}, Flg31_maj9{};
    WordPB E13{}, S1_13{}, Ch_13{};
    U128 d_bit[32]{};
    U128 nd_bit[32]{};
    U128 idx_one[7]{};
    U128 idx_zero[7]{};
    std::vector<uint8_t> pb_watch;
    std::vector<Mask> jmask;
    std::vector<int> jpb_idx;
  };
  struct M9DecideState {
    bool active = false;
    bool has_me9 = false;
    bool root_captured = false;
    uint32_t root_trail_sz = 0;
    uint32_t call_counter = 0;
    uint32_t burst_used = 0;
    uint64_t last_bt_seen = UINT64_MAX;
    std::vector<int> e9l_vars;   // E9L[6..31], then E9L[0..5]
    std::vector<int> me9_vars;   // Me9_cf[7,14,21,25,26,29,31]
    std::vector<int> watch_vars; // E9/Me9/S1_10/Ch_10 vars signaling E9-neighborhood activity
  };
  struct F1R12State {
    bool active = false;
    bool dirty = false;
    bool has_r10b = false;
    bool has_r10a = false;
    bool has_m9 = false;
    bool has_ma9 = false;
    bool has_r12ab = false;
    WordPB E11{}, E10{}, E9{}, Ch_12{};
    WordPB E12{}, S1_12{}, s1_W17{};
    WordPB A10{}, S0_10{}, Maj_10{};
    WordPB S1_10{}, Ch_10{}, C_H{};
    WordPB Me9_cf{}, C_DE9ADD{};
    WordPB A9{}, S0_9{}, Flg31_maj9{};
    WordPB A12{}, A8{}, S0_12{}, Maj_12{};
    std::vector<uint8_t> pb_watch;
    std::vector<Mask> jmask;
    std::vector<int> jpb_idx;
  };
  struct U384 {
    uint64_t w[6] = {0, 0, 0, 0, 0, 0};
    inline bool any() const { return (w[0] | w[1] | w[2] | w[3] | w[4] | w[5]) != 0; }
    inline bool empty() const { return !any(); }
    inline bool operator==(const U384 &o) const {
      return ((w[0] ^ o.w[0]) | (w[1] ^ o.w[1]) | (w[2] ^ o.w[2]) |
              (w[3] ^ o.w[3]) | (w[4] ^ o.w[4]) | (w[5] ^ o.w[5])) == 0;
    }
    inline U384 operator&(const U384 &o) const {
      return {{w[0] & o.w[0], w[1] & o.w[1], w[2] & o.w[2],
               w[3] & o.w[3], w[4] & o.w[4], w[5] & o.w[5]}};
    }
    inline U384 operator|(const U384 &o) const {
      return {{w[0] | o.w[0], w[1] | o.w[1], w[2] | o.w[2],
               w[3] | o.w[3], w[4] | o.w[4], w[5] | o.w[5]}};
    }
    inline U384 &operator&=(const U384 &o) {
      w[0] &= o.w[0]; w[1] &= o.w[1]; w[2] &= o.w[2];
      w[3] &= o.w[3]; w[4] &= o.w[4]; w[5] &= o.w[5];
      return *this;
    }
    inline U384 &operator|=(const U384 &o) {
      w[0] |= o.w[0]; w[1] |= o.w[1]; w[2] |= o.w[2];
      w[3] |= o.w[3]; w[4] |= o.w[4]; w[5] |= o.w[5];
      return *this;
    }
    inline void set_bit(int i) { w[i >> 6] |= (1ULL << (i & 63)); }
  };
  struct DW27State {
    bool active = false;
    bool dirty = false;
    int n_states = 0;
    WordPB W12{}, s0_W12{}, s1_W16{}, s1_W17{};
    U384 all_mask{};
    U384 s17_bit[3][2]{};
    U384 w12_ok[32][4]{};
    U384 s0x_one[32]{};
    U384 s0x_zero[32]{};
    std::vector<uint8_t> pb_watch;
    std::vector<Mask> jmask;
    std::vector<int> jpb_idx;
  };
  struct R18DfaState {
    bool active = false;
    uint8_t dirty = 0; // bit 0: 1A dirty, bit 1: 1B dirty
    bool has_1a = false;
    bool has_1b = false;
    bool has_1c = false;
    WordPB A17{}, A16{}, A15{}, A14{}, Maj_18{}, C_H{};
    WordPB E17{}, E16{}, E15{}, E14{}, S1_18{}, Ch_18{};
    std::vector<uint8_t> pb_watch; // bit 0: 1A, bit 1: 1B
    std::vector<Mask> jmask;
    std::vector<int> jpb_idx;
  };
  struct alignas(32) U2048 {
    uint64_t w[32] = {};
    inline bool any() const {
      uint64_t acc = 0;
      for (int i = 0; i < 32; i++) acc |= w[i];
      return acc != 0;
    }
    inline bool empty() const { return !any(); }
    inline U2048 &operator&=(const U2048 &o) {
      for (int i = 0; i < 32; i++) w[i] &= o.w[i];
      return *this;
    }
    inline void set_bit(int i) { w[i >> 6] |= (1ULL << (i & 63)); }
  };
  struct M9Exact2048State {
    bool active = false;
    bool dirty = false;
    bool has_r13 = false;
    bool has_s1_10 = false;
    bool has_s0_10 = false;
    WordPB E9{}, A9{}, Me9_cf{}, Ma9_cf{}, C_DE9ADD{}, C_DA9ADD{};
    WordPB S1_9{}, S0_9{}, W16{}, Flg31_ch9{}, Flg31_maj9{};
    WordPB E13{}, S1_13{}, Ch_13{};
    WordPB S1_10{}, S0_10{};
    U128 de9_bit[32]{};
    U128 de9_nbit[32]{};
    U128 e_basis_one[7]{};
    U128 e_basis_zero[7]{};
    uint16_t a_basis_one[4]{};
    uint16_t a_basis_zero[4]{};
    U2048 da9_bit[32]{};
    U2048 da9_nbit[32]{};
    U2048 sum_ae_one[32]{};
    U2048 sum_ae_zero[32]{};
    std::vector<uint8_t> pb_watch;
    std::vector<Mask> jmask;
    std::vector<int> jpb_idx;
  };
  const CharProfile &char_profile();

private:
  enum { RD_NONE = 0, RD_FN3 = 1, RD_ADD = 2, RD_STORED = 3, RD_GAUSS = 4,
         RD_DELTA = 5, RD_JOINT = 6, RD_STRIDE2 = 7, RD_EW = 8, RD_JOINT_DELTA = 9,
         RD_M9_R10 = 10, RD_F1_R12 = 11, RD_DW27 = 12, RD_R18_DFA = 13, RD_M9_EX2048 = 14,
         RD_R3MAX_XOR = 15, RD_R40_CONE = 16 };
  // RD_GAUSS: id = XOR system, col = role, aux = the equations summed
  // RD_DELTA: id = DeltaRel index, lo..hi = window, col = hint column
  // RD_JOINT: id = JointGroup index, col = bit j (0..31)
  // RD_JOINT_DELTA: id = JointDeltaGroup index, col = bit j (0..31)
  // RD_STRIDE2: id = Stride2Chain index, col = role, aux = edge bitmask summed
  struct Desc { uint8_t type = RD_NONE, lo = 0, hi = 0, col = 0; uint32_t id = 0, aux = 0; };
  struct Pending { int lit; Desc d; };
  struct Cand { int var; uint32_t stamp; uint8_t role; uint8_t slot; bool keep; };

  CaDiCaL::Solver *solver;
  const Model &M;
  PropOptions opt;

  std::vector<int8_t> val;
  std::vector<uint32_t> stamp;
  std::vector<int> trail_buf;
  uint32_t trail_sz = 0;
  std::vector<uint32_t> lim;
  // Pair-bit mask and 6-bit assigned-role state (2 bits per role: 0=unassigned, 1=false, 2=true).
  std::vector<Mask> mask;
  std::vector<uint8_t> pb_bits;
  std::vector<int> dcand;     // decision candidates in order
  size_t dnext = 0;           // all candidates before this index are assigned
  std::vector<int8_t> dphase; // decision phase per variable (+1 / -1)
  std::vector<int8_t> static_dphase;        // initial dphase snapshot (M1/M2 invariant)
  std::vector<int8_t> static_forced_phase;  // initial S->phase() snapshot (-1/0/+1, M1/M2 invariant)
  void restore_var_phase(int v);

  // shaman_v2.5 fusion engines
  bool need_wf = false;
  bool need_ck = false;
  SeismicOpticsEngine seismic_eng;
  std::vector<uint32_t> lbd_seen;
  uint32_t lbd_epoch = 0;
  WavefrontEngine wf_eng;
  CarryKnifeState ck;
  BangBangSwitchEngine sw_eng;

  // Stockfish-style 138ns SHA-NNUE-CF incremental board tracker (allocated ONLY when opt.nnue)
  std::vector<int16_t> pb_nnue_cell; // pb -> (t*3 + reg)*32 + bit in [0, 3840), or -1

  // shaman v0.4.0-r40 standalone modules (U2/U3/U4 + seeded v-init phase)
  R3MaxXorProp r3max_xor;
  R40ConeProp r40_cone;
  TopoPrior topo_prior;
  Kc2Adaptive kc2_eng;
  bool r3max_attached = false;
  bool r3max_has_extra_obs = false;
  bool r3max_root_unsat_pending = false;
  bool r3max_root_unsat_emitted = false;
  std::vector<uint8_t> r3max_obs;
  std::vector<int8_t> r3max_val;
  std::vector<int> r3max_trail;
  std::vector<size_t> r3max_lim;
  std::vector<Desc> r3max_rdesc;
  std::vector<R3PropEvent> r3_ev_buf;
  std::vector<int> r40_phased_vars;
  std::vector<uint8_t> r40_px_locked;
  std::vector<uint8_t> r40_need_unphase;
  uint32_t r40_unphase_cursor = 0;
  size_t r40_r3_unphase_cursor = 0;
  size_t r40_unphase_remaining = 0;
  bool r40_phases_released = false;
  bool r40_phase_confl_init = false;
  int64_t r40_phase_confl0 = 0;
  size_t r40_px_locked_cnt = 0;
  int64_t r40_px_released_at = -1;
  int r40_nvars = 0;
  bool r3max_active() const {
    return r3max_xor.active() || r40_cone.active() || topo_prior.active() ||
           kc2_eng.active() || !r40_phased_vars.empty() || r40_unphase_remaining > 0;
  }
  void r3max_apply_v_phases(int nvars);
  void r3max_release_v_phases();
  bool run_r3max_events(int kind); // 0=xor_2wl, 1=cone, 2=xor_ge
  std::unique_ptr<sha_nnue::Weights> nnue_weights;
  std::unique_ptr<sha_nnue::ShaNnueBoard<>> nnue_board;
  uint64_t nnue_dec_ctr = 0;
  int64_t nnue_next_allowed_confl = 0;
  bool nnue_root_captured = false;
  float nnue_root_surv_val = 0.0f;
  float nnue_ema_surv = 0.0f;
  int nnue_bad_streak = 0;
  void nnue_init();
  void nnue_rebuild_from_masks();
  void nnue_selfcheck();
  bool nnue_maybe_restart();

  // Split compact use lists (built from M.use in ctor): bit-slice uses and adder uses separate.
  // Packed 16-bit entries cut use-list memory footprint in half for L1/L2 residency.
  struct PbUseSpan { uint32_t cb, ab; };
  std::vector<PbUseSpan> pb_use;
  std::vector<uint16_t> pb_col; // Fn3Col indices
  std::vector<uint16_t> pb_add; // (adder_id << 5) | col

  // Compact 8-byte bit-slice column descriptor (63 KB vs 140 KB M.cols) + fn byte.
  struct alignas(8) FastFn3Col { uint16_t p[4]; };
  std::vector<FastFn3Col> fcols;
  std::vector<uint8_t> fcol_fn;

  std::vector<uint32_t> colq_buf;
  uint32_t colq_sz = 0;
  std::vector<uint8_t> col_inq;
  // Hot 16-byte dirty bitsets per adder (kept separate from the cold ChainState arrays so
  // notify/touch/backtrack stay completely inside L1d cache).
  struct alignas(16) ChainDirty {
    uint32_t dirty = 0;            // columns whose P/OK are stale
    uint32_t fdirty = 0xFFFFFFFFu; // columns needing forward recomputation
    uint32_t bdirty = 0xFFFFFFFFu; // columns whose masks changed or had pending dropped since last bwd visit
    uint32_t bneed = 0xFFFFFFFFu;  // columns that may need a backward visit
  };
  // Persistent carry-state sets of every addition.  F[j]: states before
  // column j reachable from column 0; A[j]: those of F[j] from which the
  // remaining columns can be completed.
  struct alignas(64) ChainState {
    uint64_t F[33], A[33], P[32], OK[32];
    uint64_t lastF[32], lastA1[32];
  };
  // Column-major adder descriptor so updating a dirty column touches 1 cache line instead of 8.
  struct alignas(64) FastAdder {
    struct Col { uint32_t op[5]; uint32_t z, t, T; };
    Col col[32];
    uint32_t hasT = 0;
    uint8_t n = 0, neg = 0, virt = 0;
  };
  std::vector<FastAdder> fadders;
  std::vector<ChainDirty> cdirty;
  std::vector<ChainState> chain;
  std::vector<uint32_t> addq_buf;
  uint32_t addq_sz = 0;
  std::vector<uint8_t> add_inq;

  // Certified derived signed-delta relations (--elim-e2 / --dual-e2 / --comp7 / --w-elim)
  struct alignas(64) FastDelta {
    struct Col { uint32_t op[10]; };
    Col col[32];
    uint16_t neg = 0;
    uint8_t n = 0;
    char kind = 0;
  };
  struct alignas(64) DeltaState {
    uint64_t F[33], A[33], S[32];
    uint64_t lastF[32], lastA1[32];
  };
  std::vector<FastDelta> fdeltas;
  std::vector<ChainDirty> ddirty;
  std::vector<DeltaState> dstate;
  std::vector<uint32_t> pb_delta_begin;
  std::vector<uint32_t> pb_delta; // (delta_id << 5) | col
  std::vector<uint32_t> deltaq_buf;
  uint32_t deltaq_sz = 0;
  std::vector<uint8_t> delta_inq;
  void mark_delta(uint32_t d, int j);
  void delta_touch(int pb, bool queue);
  bool run_deltas();
  int update_delta(uint32_t d);
  void emit_delta_operands(uint32_t d, const FastDelta &fd, int j, uint64_t need_S);
  void check_delta(uint32_t d);
  void conflict_delta(uint32_t d, int lo, int hi);
  void explain_delta(uint32_t d, int lo, int hi, int target, int hint_col, std::vector<int> &true_lits);

  // Exact O(1) 6-operand derived virtual EW adders (--ew-adder)
  struct alignas(64) FastEw {
    struct Col { uint32_t op[6]; uint32_t z; };
    Col col[32];
  };
  struct alignas(64) EwState {
    uint64_t F[33], A[33], P[32];
    uint64_t lastF[32], lastA1[32];
    Mask lastZ[32];
  };
  std::vector<FastEw> fews;
  std::vector<ChainDirty> ewdirty;
  std::vector<EwState> ewstate;
  std::vector<uint32_t> pb_ew_begin;
  std::vector<uint32_t> pb_ew; // (ew_id << 5) | col
  std::vector<uint32_t> ewq_buf;
  uint32_t ewq_sz = 0;
  std::vector<uint8_t> ew_inq;
  void mark_ew(uint32_t e, int j);
  void ew_touch(int pb, bool queue);
  bool run_ews();
  int update_ew(uint32_t e);
  void emit_ew_operands(uint32_t e, const FastEw &fe, int j, uint64_t need_P, Mask nz);
  void check_ew(uint32_t e);
  void conflict_ew(uint32_t e, int lo, int hi);
  void explain_ew(uint32_t e, int lo, int hi, int target, int hint_col, std::vector<int> &true_lits);

  // Lean-4 joint (Maj+Sigma0 -> A/V) and (Ch+Sigma1 -> T) coupling (--joint-mc)
  struct JointGroup {
    uint32_t adder_id = 0;
    uint8_t op_sg = 0, op_nl = 0; // operand slots in adder_id
    uint8_t is_ch = 0;            // 0 = Maj+Sigma0, 1 = Ch+Sigma1
    int step = 0;
    uint32_t pb[32];              // shared input bit a3[j] or e3[j]
    uint32_t col_nl[32];          // Fn3Col index of Maj[j] or Ch[j]
    uint32_t col_sg[32][3];       // Fn3Col indices of the 3 Sigma columns reading pb[j]
    uint8_t adder_col[32][4];     // [0]=j (nl), [1..3]=sg column indices in adder_id
  };
  std::vector<JointGroup> jgroups;
  std::vector<uint32_t> pb_joint_begin, pb_joint; // pb -> JointGroup indices
  std::vector<uint32_t> jointq_buf;
  uint32_t jointq_sz = 0;
  std::vector<uint8_t> joint_inq;
  std::vector<Mask> jmask;        // scratch for explain_joint
  std::vector<int> jpb_idx;       // scratch for explain_joint (-1 when unused)
  void joint_init();
  void joint_touch(int pb);
  bool run_joint_mc();
  void conflict_joint(uint32_t gid, int j);
  void explain_joint(uint32_t gid, int j, int target, std::vector<int> &true_lits);

  // Coupled 4-column (S1+Ch / S0+Maj) probing on fdeltas (--joint-delta)
  struct JointDeltaGroup {
    uint32_t delta_id = 0;
    uint8_t op_sg = 0, op_nl = 0; // operand slots in fdeltas[delta_id]
    uint8_t is_ch = 0;            // 0 = Maj+Sigma0, 1 = Ch+Sigma1
    uint8_t r1 = 0, r2 = 0, r3 = 0;
    uint32_t pb[32];              // shared input bit E[t-1][j] or A[t-1][j]
    uint32_t col_nl[32];          // Fn3Col index of Ch[j] or Maj[j]
    uint32_t col_sg[32][3];       // Fn3Col indices of the 3 Sigma columns reading pb[j]
    uint8_t sg_slot[32][3];       // input slot (0..2) in col_sg[j][s] matching pb[j]
    uint8_t delta_col[32][4];     // [0]=j (nl), [1..3]=sg column indices in fdeltas[delta_id]
  };
  std::vector<JointDeltaGroup> jdgroups;
  std::vector<uint32_t> pb_jd_begin, pb_jd; // pb -> JointDeltaGroup indices
  std::vector<uint32_t> jdq_buf;
  uint32_t jdq_sz = 0;
  std::vector<uint8_t> jd_inq;
  void joint_delta_init();
  void joint_delta_touch(int pb);
  bool run_joint_delta();
  void conflict_joint_delta(uint32_t gid, int j);
  void explain_joint_delta(uint32_t gid, int j, int target, std::vector<int> &true_lits);

  // Lean-4 O(1) GF(2) s1 stride-2 & cross-step s0 linear cancellation equations (--gauss-stride2):
  // Exact 4..7-var XOR parity equations derived by XOR-cancelling 2..5 Fn3Col equations
  // from s1[i] top-10 stride-2 chains and cross-step s0[i+13] (missed by local run_fn3 and single-system --gauss!).
  struct Stride2Eq {
    uint8_t n = 0; // 4..7 pair bits whose XOR is 0 in f, g, and d
    int pb[8];
  };
  std::vector<Stride2Eq> s2eqs;
  std::vector<uint32_t> pb_s2_begin, pb_s2; // pb -> Stride2Eq indices
  std::vector<uint32_t> s2q_buf;
  uint32_t s2q_sz = 0;
  std::vector<uint8_t> s2_inq;
  void stride2_init();
  void stride2_touch(int pb);
  bool run_stride2();
  void conflict_stride2(uint32_t eid);
  void explain_stride2(uint32_t eid, int target, std::vector<int> &true_lits);

  // Exact 128-state bit-parallel M9 <-> R10 (dA6=0) <-> Ma9 <-> R13 automaton (--m9-r10-prop)
  M9R10State m9r10;
  void m9_r10_init();
  inline void m9_r10_touch(int pb) {
    if (__builtin_expect(m9r10.active && (size_t) pb < m9r10.pb_watch.size() && m9r10.pb_watch[(size_t) pb], 0))
      m9r10.dirty = true;
  }
  bool run_m9_r10();
  void conflict_m9_r10(uint8_t stages);
  void explain_m9_r10(int target, uint8_t stages, std::vector<int> &true_lits);

  // Smart E9L LSB-to-MSB + Me9_cf cb_decide (--m9-cb-decide)
  M9DecideState m9dec;
  void m9_decide_init();
  int m9_decide();

  // Exact 1-byte (8-state, max 5 live) dE10-coupled existential Step-12 Ch DFA (--f1-r12-dfa)
  F1R12State f1r12;
  void f1_r12_init();
  inline void f1_r12_touch(int pb) {
    if (__builtin_expect(f1r12.active && (size_t) pb < f1r12.pb_watch.size() && f1r12.pb_watch[(size_t) pb], 0))
      f1r12.dirty = true;
  }
  bool run_f1_r12();
  void conflict_f1_r12(uint8_t used_src);
  void explain_f1_r12(int target, uint8_t used_src, std::vector<int> &true_lits);

  // Exact 336-state coupled dW19 + s0(W12) + dW27 propagator (--dw27-prop)
  DW27State dw27;
  void dw27_init();
  inline void dw27_touch(int pb) {
    if (__builtin_expect(dw27.active && (size_t) pb < dw27.pb_watch.size() && dw27.pb_watch[(size_t) pb], 0))
      dw27.dirty = true;
  }
  bool run_dw27();
  void conflict_dw27();
  void explain_dw27(int target, std::vector<int> &true_lits);

  // Exact Step-18 coupled dA18==H + dE18==0 bit-level DFA propagator (--r18-dfa)
  R18DfaState r18;
  void r18_init();
  inline void r18_touch(int pb) {
    if (__builtin_expect(r18.active && (size_t) pb < r18.pb_watch.size(), 0))
      r18.dirty |= r18.pb_watch[(size_t) pb];
  }
  bool run_r18();
  void conflict_r18(uint8_t used_mask);
  void explain_r18(int target, uint8_t used_mask, std::vector<int> &true_lits);

  // Exact 256-byte 2048-state M9 tuple bitset propagator (--m9-exact-2048)
  M9Exact2048State m9ex;
  void m9ex_init();
  inline void m9ex_touch(int pb) {
    if (__builtin_expect(m9ex.active && (size_t) pb < m9ex.pb_watch.size() && m9ex.pb_watch[(size_t) pb], 0))
      m9ex.dirty = true;
  }
  bool run_m9ex();
  void conflict_m9ex(uint8_t used_flags);
  void explain_m9ex(int target, uint8_t used_flags, std::vector<int> &true_lits);

  struct LSys { int npb; int pb[64]; uint64_t eq[32]; };
  std::vector<LSys> lsys;
  std::vector<uint32_t> pbsys_begin, pbsys; // pair bit -> XOR systems
  std::vector<uint8_t> sys_dirty;
  std::vector<uint32_t> sysq;
  void sys_touch(int pb);
  bool run_gauss();
  bool gauss_sys(uint32_t s, int r, uint64_t known, uint64_t ones);
  void gauss_lits(uint32_t s, int r, uint32_t eqs, int skip_pb, uint32_t bound, std::vector<int> &true_lits);

  std::vector<Pending> pending;
  size_t pending_head = 0;
  std::vector<Desc> rdesc;
  int clash_lit = 0; // implied literal that was already false, and how it
  Desc clash_desc;   // was derived

  // Scratch space of explain_adder: the masks an addition had when the
  // target was propagated, and the literals behind every mask.
  struct Scratch {
    AdderMasks am;
    int var[32][10][3];
    uint32_t st[32][10][3];
    Mask base_m[32][10];      // base mask, pre-intersected with forbidden (at tslot) and pre-reversed (if neg)
    Mask rmask[32][10][3];    // ROLE_MASK[r][val > 0], pre-reversed (if neg)
    uint8_t keep[32][10];     // 3-bit kept-literal mask per cell
    uint8_t cnt[32][10];
  };
  Scratch ex;
  std::vector<int> explain_tl; // reusable buffer for explain_* / conflict_* (avoids heap allocs)

  std::vector<int> stored_clause; // conflict clause, ready to hand out
  std::vector<int> rbuf;          // reason clause being handed out
  size_t rpos = 0;
  int rlit = 0;

  // operand mask as the addition sees it (complemented operands reversed)
  inline Mask opm(const Adder &ad, int k, int j) const {
    Mask m = mask[ad.op[k][j]];
    return (ad.neg >> k & 1) ? REV4[m] : m;
  }
  static const Mask REV4[16];
  void touch(int pb);
  template <bool HAS_DELTA, bool HAS_EW, bool HAS_JOINT, bool HAS_JD, bool SAVE_DPHASE>
  void notify_assignment_fast(const std::vector<int> &lits);
  template <bool HAS_DELTA, bool HAS_EW>
  void notify_backtrack_fast(size_t new_level);
  bool fast_notify_ok = false;
  bool save_dphase_hot = false;
  void clear_queues();
  void emit(int pb, Mask nm, const Desc &d);
  bool run_fn3();
  bool run_adders();
  int update_adder(uint32_t a);
  void emit_adder_operands(uint32_t a, const FastAdder &fa, int j, uint64_t Aop);
  void mark(uint32_t a, int j);
  void check_adder(uint32_t a);
  void conflict_fn3(uint32_t col);
  void conflict_adder(uint32_t a, int lo, int hi);
  void finish_conflict(std::vector<int> &true_lits);

  // Word-wise decisions (opt.ww).  Every operand and output word of a real
  // addition keeps which of its f, g and d variables are assigned (k) and
  // true (v).  An addition is marked when a condition of one of its words or
  // carries is refined, as in the original (mode 4: of its words, as the
  // engine reads them); cb_decide visits the marked additions in the
  // original's order (W, A, E, T, each by step).  Backtracking leaves the
  // marks (--ww-bt-clear: clears them), and an addition whose words only
  // coarsen is not marked, so it may stay unvisited while it could decide.
  // --ww-rearm keeps every addition that could decide marked: all start
  // marked, unassigning marks as assigning does, and the addition that
  // yields a decision stays marked (the solver may backtrack before telling
  // us).  An unmarked addition then yields nothing, and the decision is that
  // of a scan of all additions in order.
  struct WwBits { uint32_t k[3] = {0, 0, 0}, v[3] = {0, 0, 0}; };
  struct WwAdd { int nin; unsigned plus; int word[6]; int step = 0; char kind = 0; }; // operand order of the original, output last
  std::vector<WwBits> wwbits;            // per word
  std::vector<std::array<int, 32>> wwpb; // per word: its pair bits
  std::vector<int> ww_of_pb;             // pair bit -> word << 5 | bit, or -1
  std::vector<uint32_t> wwm_begin, wwm;  // pair bit -> additions it marks (CSR)
  std::vector<WwAdd> wwadd;
  std::vector<uint64_t> ww_marked;       // bit set over wwadd
  std::vector<uint64_t> ww_bridge_mask;  // bit set over wwadd in [eff_cut_lo..eff_cut_hi]
  void ww_init();
  void ww_rebuild_order();
  void ww_mark_change(int pb, int role, int8_t s);
  void ww_assign(int pb, int role, int8_t s);
  int ww_decide();
  int ww_decide_entropy();
  int ww_decide_vertical_lsb();
  int ww_visit(uint32_t q, bool polar_only_pass = false);
  int ww_visit_min_bit(uint32_t q, int &best_bit);

  // shaman v2.1 unified heuristics: bridge-window auto-detection + Pincer-MITM + WeightCraft + Spectral_Prior
  bool bounds_ready = false;
  bool dir_built = false;
  int cube_first_override = -1, cube_last_override = -1, cube_cut_lo_override = -1, cube_cut_hi_override = -1;
  int eff_first = 0, eff_last = 0, eff_cut_lo = 0, eff_cut_hi = 0;
  int last_dir_first = -1, last_dir_last = -1, last_dir_cut_lo = -1, last_dir_cut_hi = -1;
  std::vector<int> step_order;
  std::vector<int> step_rank;
  std::vector<int> dir_dcand;
  size_t dir_dnext = 0;
  std::vector<int> seam_cands;
  std::vector<std::vector<int>> step_dcands;
  std::vector<int8_t> pb_ae_step;    // pair bit -> SHA-256 step (0..R-1) for A/E words, or -1
  std::vector<int32_t> step_ent_mb;  // incremental per-step 4BP entropy in millibits (ENTROPY_PINCER)
  void detect_bridge_bounds();
  void dir_init_once();
  int dir_pick_entropy_var();
  int dir_pick_guide_var();

  struct WcGuidedVar {
    int d;
    int f;
  };
  bool wc_ready = false;
  bool wc_active = false;
  int64_t wc_confl0 = 0;
  int64_t wc_last_eval_confl = -1;
  std::vector<WcGuidedVar> wc_gvars;
  std::vector<int> wc_phased_vars;
  void wc_eval_board(bool is_initial);
  void wc_init_once();
  int wc_decide();

  bool spectral_ready = false;
  std::vector<int> spectral_phased_vars;
  void spectral_init_once();

  // shaman_pincer: High & Low, NEVER in the Middle state
  struct PincerCand {
    int pbid;
    int d;
    int f;
    int16_t step;
    uint8_t bit;
    uint8_t reg;         // 0=A, 1=E, 2=W
    uint8_t round_tier;  // 0=outer head/tail, 1=shoulder, 2=congested middle, 3=inactive
    uint8_t is_polar;    // 1 if bit < K || bit >= 32-K
    uint8_t is_val_only; // 1 if d was already fixed at root
    float score;
  };
  bool pincer_ready = false;
  bool pincer_active = false;
  int64_t pincer_confl0 = 0;
  RoundPincerZones pincer_zones;
  std::vector<int> pincer_round_rank;
  std::vector<PincerCand> pincer_cands;
  size_t pincer_polar_count = 0;
  size_t pincer_outer_count = 0;
  size_t pincer_dnext = 0;

  bool polar_phase_ready = false;
  bool polar_phase_active = false;
  int64_t polar_confl0 = 0;
  std::vector<int> polar_phased_vars;

  void polar_phase_init_once();
  void polar_phase_maybe_release();
  void pincer_init_once();
  int pincer_decide();

  // Lab C CDACK Carry-Knife hooks (defined in carry_knife.cpp)
  void ck_init();
  void ck_reset();
  void ck_backproject_pb(int pb, float weight, bool record_recent);
  void ck_on_reason(const Desc &d, const std::vector<int> &clause_lits);
  void ck_on_conflict_adder(uint32_t a, int lo, int hi);
  void ck_on_conflict_delta(uint32_t d, int lo, int hi);
  void ck_on_backtrack(size_t old_level, size_t new_level, int popped_dec_var);
  CarryKnifeProbeRes ck_probe_lit(int pb, int role, bool pos, bool fl_only) const;
  int ck_decide();

  // --char-profile (opt.char_profile; see CharProfile).  Read-only: nothing
  // here is seen by the solver or by the rest of the propagator.
  struct CharBit { int d, f, g, word; bool xor_open; int8_t rd, rf; }; // word: index in prof.words or -1
  struct CharState { int fixed = 0, below = 0, xor_fixed = 0, words = 0, words_xor = 0, wrong = 0, good = 0; };
  std::vector<int> ext_clause; // the imported clause being handed out
  size_t ext_pos = 0;
  std::deque<std::vector<int>> short_reason_queue;
  std::unordered_set<uint64_t> short_reason_seen;
  static constexpr size_t MAX_SHORT_REASONS = 65536;
  CharProfile prof;
  std::vector<CharBit> char_bits;      // the open bits
  std::vector<int> char_need;          // per open word: its open bits, and those with an open difference
  std::vector<int> char_need_xor;
  std::vector<int> char_cnt, char_cnt_xor; // scratch, per open word
  std::vector<uint32_t> char_when;     // scratch, per open bit: the trail position that fixed it (0: not fixed)
  bool char_ready = false;             // the open bits are known
  bool char_pending = false;           // a conflict is sampled and its backtracks may not be over
  bool char_clash = false;             // cb_propagate returned a false literal since the last backtrack
  int64_t char_seen = 0;               // CaDiCaL's conflicts at the last callback
  CharState char_at, char_after;
  // How long each variable has stood: char_since[v] is the first of the
  // unbroken row of sampled conflicts at which v had the value char_held[v].
  // A variable that is undone and gets the same value back before the next
  // sampled conflict has not left that row; char_popped[v] is how many
  // conflicts had been sampled when it was last undone.
  std::vector<uint64_t> char_since, char_popped;
  std::vector<int8_t> char_held;
  size_t char_dump_next = 0;           // the first of opt.char_dump_at not reached yet
  // the sampled conflicts so far; also the number of the next one
  uint64_t char_now() const { return prof.conflicts + (char_pending ? 1 : 0); }
  void char_dump(int64_t solver_conflicts);
  void char_snapshot();
  void char_forward();
  void char_backtrack_begin();
  CharState char_state();
  void char_commit();

  Mask mask_at(int pb, int skip_var, uint32_t bound, std::vector<Cand> *cands, int slot) const;
  void load_window(const Adder &ad, int lo, int hi, AdderMasks &am) const;
  void explain_fn3(uint32_t col, int target, std::vector<int> &true_lits);
  void explain_adder(uint32_t a, int lo, int hi, int target, int hint_col, std::vector<int> &true_lits);
  void build_reason(int lit);
};

// Build 4-byte SHA-256 structural variable metadata (indexed by external var eidx) for G3_M3 --sha-carry-phase
std::vector<CaDiCaL::ShaVarMeta> build_sha_var_meta(const Model &M, int nvars);

} // namespace shaman
