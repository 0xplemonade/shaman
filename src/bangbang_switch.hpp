// bangbang_switch.hpp -- In-Solve Polarized Bang-Bang Heuristic Switching
// ("shaman_switch") + Exact Cross-Regime Clause-Transfer Telemetry.
//
// Core Hypothesis Tested:
//   Switching sharply *during* a single CDCL solve between extreme, strongly
//   contrasting heuristic regimes (keeping control parameters alpha strictly
//   LOW or HIGH -- NEVER lukewarm alpha = 0.5) outperforms BOTH static single-
//   heuristic arms AND lukewarm uniform blends, via cross-regime clause-learning
//   synergy!
//
// Strictly 100% sound (zero propagation/reason modifications) & 100% daemon-clean:
//   - Never touches CaDiCaL phases.forced (static S.phase(-pb.d) 100% preserved).
//   - Snapshots and restores all mutated CaDiCaL Internal::opts on reset_cube().
//   - Full deterministic state reset on on_new_cube() (epoch, EMA, RNG, regime,
//     round visits, clause-birth tags).
#pragma once

#include "carry_knife.hpp"
#include "model.hpp"
#include "wavefront_mcao.hpp"
#include <array>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace CaDiCaL {
struct Internal;
class Solver;
} // namespace CaDiCaL

namespace shaman {

enum SwitchMode : int {
  SW_NONE = 0,                // Baseline shaman_v21 (0 switching, 0 tracer overhead)
  SW_UNIFORM_BLEND = 1,       // Scientific control: lukewarm alpha = 0.5 blend
  SW_BANGBANG_CYCLE = 2,      // Arm S1: deterministic polarized 4-regime cycling
  SW_BANGBANG_STAGNATION = 3, // Arm S2: stagnation-triggered anti-uniform extreme flip
  SW_BIMODAL_ALPHA_JOLT = 4,  // Arm S3: pure continuous-free bimodal alpha polarization
};

// 4 Strongly Contrasting Extreme Regimes (never alpha = 0.5):
//   0 = EXTREME_SHADOW_SAT    (alpha_phase=0.05, Anti-Phase Δφ=π, patient decay 0.985, best-corridor descent)
//   1 = EXTREME_CLASH_UNSAT   (alpha_phase=0.95, Constructive Δφ=0, fast decay 0.820, mine short LBD<=3)
//   2 = EXTREME_CDACK_LASER   (alpha_focus=0.95, 8.0x causal carry-hub laser + sticky polarity, decay 0.970)
//   3 = EXTREME_RELOCATE_SHOCK(alpha_focus=0.05, neglected-round exploration + hard polarity shock, decay 0.850)
// For SW_BIMODAL_ALPHA_JOLT:
//   0 = POLE_LOW_EXPLORE  (decay=0.780, hub=0.05x, all-0/anti <-> all-1/constructive, fast restarts)
//   1 = POLE_HIGH_EXPLOIT (decay=0.992, hub=8.0x, saved-best sticky, patient restarts)
static constexpr int SW_NUM_REGIMES = 4;

inline const char *switch_mode_name(SwitchMode m) {
  switch (m) {
  case SW_NONE: return "none";
  case SW_UNIFORM_BLEND: return "uniform_blend";
  case SW_BANGBANG_CYCLE: return "bangbang_cycle";
  case SW_BANGBANG_STAGNATION: return "bangbang_stagnation";
  case SW_BIMODAL_ALPHA_JOLT: return "bimodal_alpha_jolt";
  default: return "unknown";
  }
}

inline bool parse_switch_mode(const std::string &s, SwitchMode &out) {
  if (s == "none" || s == "base" || s == "0") { out = SW_NONE; return true; }
  if (s == "uniform_blend" || s == "uniform" || s == "1") { out = SW_UNIFORM_BLEND; return true; }
  if (s == "bangbang_cycle" || s == "cycle" || s == "2") { out = SW_BANGBANG_CYCLE; return true; }
  if (s == "bangbang_stagnation" || s == "stagnation" || s == "3") { out = SW_BANGBANG_STAGNATION; return true; }
  if (s == "bimodal_alpha_jolt" || s == "bimodal" || s == "4") { out = SW_BIMODAL_ALPHA_JOLT; return true; }
  return false;
}

inline const char *regime_name(SwitchMode m, int r) {
  if (m == SW_UNIFORM_BLEND) return "UNIFORM_0.5";
  if (m == SW_BIMODAL_ALPHA_JOLT) return (r == 0) ? "LOW_ALPHA_EXPLORE" : "HIGH_ALPHA_EXPLOIT";
  switch (r) {
  case 0: return "EXTREME_SHADOW_SAT";
  case 1: return "EXTREME_CLASH_UNSAT";
  case 2: return "EXTREME_CDACK_LASER";
  case 3: return "EXTREME_RELOCATE_SHOCK";
  default: return "UNKNOWN";
  }
}

struct SwitchOptions {
  SwitchMode mode = SW_NONE;
  int epoch = 512;          // Conflict epoch length E for cycle / bimodal (ablate: 256, 512, 1024, 2048)
  bool geom_epoch = false;  // If true: geometric repeating schedule {256, 512, 1024, 2048}
  int stag_k = 256;         // Stagnation trigger K conflicts without LBD/trail progress (Arm S2)
  int min_dwell = 192;      // Minimum dwell conflicts before stagnation snap (Arm S2)
  int max_dwell = 2048;     // Max dwell safety cap before forced anti-uniform snap (Arm S2)
  // CaDiCaL EVSIDS control mode:
  //   0 = preserve CaDiCaL's native focused/stable cadence (apply scorefactor whenever stable)
  //   1 = enter stable EVSIDS mode after conflict 1 so polarized scorefactor governs every conflict
  //   2 = hybrid: patient regimes -> stable EVSIDS; clash/shock regimes -> focused VMTF + fast restarts
  int evsids_mode = 1;
  bool restart_on_switch = true; // Trigger clean native restart at regime switch boundaries
  bool telemetry = false;        // Production default OFF: strips internal->analyzed & clause_meta overhead (<0.9%!)
  uint32_t seed = 1337u;
  std::string trace_csv;         // Optional per-conflict dynamics CSV path (empty = 0 I/O overhead)
};

struct SwitchStats {
  uint64_t switches = 0;
  uint64_t stagnation_snaps = 0;
  uint64_t decisions_made = 0;
  uint64_t decide_shadow = 0;
  uint64_t decide_clash = 0;
  uint64_t decide_cdack = 0;
  uint64_t decide_relocate = 0;
  uint64_t decide_uniform = 0;
  uint64_t decide_bimodal = 0;
  uint64_t hub_boosts = 0;
  uint64_t phase_shocks = 0;
  uint64_t regime_conflicts[SW_NUM_REGIMES] = {};
  uint64_t clauses_learned[SW_NUM_REGIMES] = {};
  uint64_t short_lbd3_learned[SW_NUM_REGIMES] = {};
  double lbd_sum[SW_NUM_REGIMES] = {};

  // Exact 4x4 Cross-Regime Clause-Transfer Matrices: [born_regime][consumer_regime]
  uint64_t prop_reason_uses[SW_NUM_REGIMES][SW_NUM_REGIMES] = {};
  uint64_t unique_clause_transfers[SW_NUM_REGIMES][SW_NUM_REGIMES] = {};
  uint64_t resolve_antecedents[SW_NUM_REGIMES][SW_NUM_REGIMES] = {};

  uint64_t ticks_switch = 0;
};

class BangBangSwitchEngine;

// Thin zero-LRAT InternalTracer bridge to obtain CaDiCaL::Internal* and exact
// per-learned-clause birth callbacks (connected in CONFIGURING state before add()).
struct SwitchTracerHandle;

SwitchTracerHandle *create_switch_tracer(CaDiCaL::Solver *solver);
void bind_switch_tracer(SwitchTracerHandle *h, BangBangSwitchEngine *eng, SwitchStats *stats);
void destroy_switch_tracer(CaDiCaL::Solver *solver, SwitchTracerHandle *h);

class BangBangSwitchEngine {
public:
  SwitchOptions opt;
  const Model *M = nullptr;
  CaDiCaL::Internal *internal = nullptr;

  // Static read-only model maps (built once in init())
  int num_steps = 0;
  std::vector<int8_t> pb_round;             // pb -> SHA-256 step (0..R-1) or -1
  std::vector<std::vector<uint32_t>> round_prims; // step -> primary PairBit ids (A, E, W)
  std::vector<uint32_t> all_primary_pbs;

  // Snapshot of original CaDiCaL Internal::opts for 100% exact daemon restore on reset_cube()
  bool opts_captured = false;
  int orig_scorefactor = 950;
  int orig_reluctant = 1;
  int orig_restartint = 2;
  int orig_restartmarginstable = 25;
  int orig_restartmarginfocused = 10;
  int orig_rephase = 1;
  int orig_phase = 1;

  // Live per-cube state (100% cleared in reset_cube()!)
  int current_regime = 0;
  int prev_regime = -1;
  uint64_t cube_conflicts = 0;
  uint64_t regime_conflicts = 0;
  uint64_t next_epoch_conflict = 0;
  uint64_t last_boost_confl = ~0ULL;
  uint32_t epoch_index = 0;
  uint32_t shock_cycle = 0;
  uint32_t rng_state = 1337u;
  uint32_t uniform_toggle = 0;
  int bt_budget_rem = 0;
  uint32_t root_trail_sz = 0;
  bool root_captured = false;
  bool cube_started = false;
  bool evsids_primed = false;

  // Live streaming stagnation monitor (Arm S2)
  double ema_lbd_fast = 6.0;
  double ema_lbd_slow = 6.0;
  double best_lbd_in_regime = 1e9;
  uint32_t max_trail_in_regime = 0;
  uint64_t stagnation_confls = 0;
  uint64_t short_lbd3_in_regime = 0;
  int last_learned_lbd = 4;

  // Inverse-frequency neglected-round counts (Regime D)
  std::vector<uint32_t> round_hits;

  // Cross-regime clause-transfer table (packed 1 byte/clause for L1/L2 locality:
  //   low nibble  (0x0F): born regime (0..3), 0x0F = untagged
  //   high nibble (0xF0): 4-bit bitmask of consumer regimes (bits 4..7)
  int64_t cube_start_cid = 0;
  size_t last_trail_scanned = 0;
  std::vector<uint8_t> clause_meta;
  uint32_t wf_reasons_this_confl = 0;

  // Optional trace output file (opened only when opt.trace_csv is non-empty)
  FILE *trace_fp = nullptr;

  ~BangBangSwitchEngine();

  void init(const Model &model, const SwitchOptions &options);
  void attach_internal(CaDiCaL::Internal *i);
  void reset_cube();
  bool is_clean() const;

  // Called on every CDCL learned clause (redundant && !from_propagator) BEFORE backtrack!
  void on_learned_clause(int64_t clause_id, int clause_size, SwitchStats &st);

  // Called on propagator conflict/reason literals (updates neglected-round counts)
  void on_conflict_lits(const std::vector<int> &lits);

  // Called on notify_backtrack (resets per-conflict caps and clamps trail cursor)
  void on_backtrack(size_t new_level, uint32_t cur_trail_sz, SwitchStats &st);
  bool allow_wf_reason() { return (++wf_reasons_this_confl) <= 2u; }

  // Unified regime-aware decision override called from ShaProp::cb_decide().
  // Delegates to WavefrontEngine, CarryKnife, neglected-round explorer, or uniform blend!
  int decide(WavefrontEngine &wf_eng,
             WavefrontStats &wf_st,
             const CarryKnifeState &ck,
             const std::vector<int8_t> &val,
             const std::vector<Mask> &mask,
             const std::vector<uint32_t> &stamp,
             const std::vector<int8_t> &dphase,
             uint32_t cur_trail_sz,
             SwitchStats &st);

  // Current polarized alpha values for telemetry / plotting
  void current_alphas(double &a_phase, double &a_decay, double &a_hub) const;

private:
  uint32_t next_rng();
  int epoch_length_for(uint32_t idx) const;
  void capture_orig_opts();
  void restore_orig_opts();
  void apply_regime_knobs(int reg, bool is_switch_entry, SwitchStats &st);
  void apply_phase_shock(int shock_kind, SwitchStats &st);
  void boost_external_var(int evar, double mult);
  void boost_carry_hubs(const CarryKnifeState &ck, const std::vector<int8_t> &val, double mult, SwitchStats &st);
  void boost_neglected_rounds(const std::vector<int8_t> &val, const std::vector<Mask> &mask, SwitchStats &st);
  void scan_trail_transfers(SwitchStats &st);
  void record_clause_use(int64_t cid, bool is_resolve, SwitchStats &st);
  int pick_stagnation_target() const;
  int decide_cdack_dynx(const CarryKnifeState &ck,
                        const std::vector<int8_t> &val,
                        const std::vector<Mask> &mask,
                        const std::vector<uint32_t> &stamp,
                        const std::vector<int8_t> &dphase,
                        int phase_override) const;
  int decide_neglected_round(const std::vector<int8_t> &val,
                             const std::vector<Mask> &mask,
                             const std::vector<int8_t> &dphase) const;
  int decide_uniform_blend(WavefrontEngine &wf_eng,
                           const CarryKnifeState &ck,
                           const std::vector<int8_t> &val,
                           const std::vector<Mask> &mask,
                           const std::vector<uint32_t> &stamp,
                           const std::vector<int8_t> &dphase,
                           uint32_t cur_trail_sz,
                           SwitchStats &st);
  void log_trace_row(int lbd, uint32_t cur_trail_sz, const SwitchStats &st);
};

} // namespace shaman
