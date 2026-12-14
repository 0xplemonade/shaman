// seismic_optics.hpp -- Lab B: Computational Seismology & Adaptive-Optics CDCL Engine
// inside shaman_seismic:
//   1. Coulomb Failure Stress Transfer (Delta-CFS, King-Stein-Lin 1994):
//      - Stress Shadow (anti, Delta-CFS < 0): Anti-phase carry cancellation + quiet Ch shutter
//      - Positive Stress Lobe (constructive, Delta-CFS > 0): Constructive in-phase carry stacking
//      - Optical/Seismic Bistability (adaptive): Live hysteresis switching via dec/cf + ETAS + STA/LTA
//   2. Reverse-Time Migration (RTM, Baysal-Kosloff-Sherwood 1983; Claerbout 1971)
//      + hypoDD Double-Difference Conflict Relocation (Waldhauser & Ellsworth 2000):
//      - Live O(1) Claerbout imaging I(t,b) = u_fwd(t,b) * u_bwd(t,b) / sqrt(u_fwd + 1)
//      - Symmetric-difference hypocenter relocation C_k \ C_{k-1} canceling shared prefix path
//   3. STA/LTA P-vs-S Wave Early-Warning Trigger (Allen 1978)
//      + 3-Mode Markovian ETAS / Omori-Utsu Criticality Restart Gate (Ogata 1988; Utsu 1995)
//   4. 1-2 Hop CDACK Causal DAG Backprojection (composable with Coulomb, RTM/hypoDD, EW adder)
//
// Zero calls to solver->phase() / solver->unphase() (100% daemon static-phase safe).
// Compact L1/L2-resident tables; 100% clean reset on on_new_cube().
#pragma once
#include "model.hpp"
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace shaman {

struct SeismicOptions {
  // Coulomb Delta-CFS mode:
  //   0 = off
  //   1 = anti (Stress Shadow, Delta-CFS < 0: anti-phase signed-delta cancellation)
  //   2 = constructive (Positive Stress Lobe, Delta-CFS > 0: in-phase carry stacking)
  //   3 = adaptive (Optical/Seismic Bistability switching between 1 and 2 via live wave envelope)
  int coulomb_mode = 0;

  // Ch(e,f,g) selector steering policy:
  //   0 = auto (quiet shutter in anti/shadow; active wave transmission in constructive lobe)
  //   1 = quiet_only (only quiet shutter when in shadow; disabled in constructive)
  //   2 = off (dynamic-'x' steering only)
  int ch_mode = 0;

  // Claerbout RTM + hypoDD Double-Difference Relocation:
  //   0 = off
  //   1 = RTM (I = u_fwd * u_bwd / sqrt(u_fwd+1)) + hypoDD (C_k \ C_{k-1})
  //   2 = RTM + hypoDD + 1-2 hop CDACK causal DAG backprojection
  int rtm_mode = 0;

  // Explicit 1-2 hop CDACK causal DAG backprojection & last_confl dynamic-'x' closure:
  //   0 = off, 1 = on (also implicitly on when rtm_mode == 2)
  int cdack_mode = 0;

  // STA/LTA P-vs-S Wave + ETAS Omori-Utsu Criticality Restart Gate:
  //   0 = off
  //   1 = surgical additive supercritical restart trigger
  //   2 = full ETAS gate (suppresses premature default restarts via restartint=64 + triggers supercritical swarms)
  int etas_restart = 0;

  float decay = 0.92f;
  int focal_cap = 48;
  int bt_budget = 1;
  int reason_cap = 3;

  // ETAS / STA-LTA thresholds
  int etas_warmup = 32;
  int etas_min_gap = 0; // 0 = auto (48 for mode 1, 24 for mode 2)
  float etas_theta_hi = 0.0f; // 0 = auto (0.72 for mode 1, 0.62 for mode 2)
  float sta_lta_trig = 0.0f;  // 0 = auto (1.22 for mode 1, 1.12 for mode 2)

  // Optional diagnostic dump path (never set during timed benchmarks!)
  std::string dump_map_path;

  bool active() const {
    return coulomb_mode > 0 || rtm_mode > 0 || cdack_mode > 0 || etas_restart > 0;
  }
  bool needs_learner() const {
    return etas_restart > 0 || coulomb_mode == 3 || !dump_map_path.empty();
  }
  bool uses_cdack_dag() const {
    return cdack_mode > 0 || rtm_mode >= 2;
  }
  bool uses_decide() const {
    return coulomb_mode > 0 || rtm_mode > 0 || cdack_mode > 0;
  }
};

struct SeismicStats {
  uint64_t calls = 0;
  uint64_t tr_backprops = 0;
  uint64_t cdack_reason_bumps = 0;
  uint64_t dec_x_shadow = 0;        // dynamic-'x' decisions in anti-phase shadow (Delta-CFS < 0)
  uint64_t dec_x_lobe = 0;          // dynamic-'x' decisions in positive lobe (Delta-CFS > 0)
  uint64_t dec_x_saved = 0;         // dynamic-'x' decisions using saved dphase (CDACK/RTM neutral)
  uint64_t antiphase_cancels = 0;   // active Delta-CFS < 0 cancellations
  uint64_t constructive_stacks = 0; // active Delta-CFS > 0 stacks
  uint64_t dec_ch_shutter = 0;      // quiet Ch shutters
  uint64_t dec_ch_transmit = 0;     // constructive active Ch transmissions
  uint64_t rtm_fresnel_decs = 0;    // decisions with strong u_fwd * u_bwd > 0 Fresnel overlap
  uint64_t hypodd_relocations = 0;  // conflicts with active C_k \ C_{k-1} relocation
  uint64_t hypodd_shared_canceled = 0;
  uint64_t bistable_switches = 0;   // adaptive Shadow <-> Positive-Lobe switches
  uint64_t etas_restarts = 0;       // surgical ETAS/STA-LTA forced restarts
  uint64_t etas_calm_confls = 0;    // conflicts in quiet subcritical Omori regime
  uint64_t etas_swarm_confls = 0;   // conflicts in supercritical aftershock swarm
  uint64_t s_wave_confls = 0;       // carry-chain / delta / EW shear clashes
  uint64_t p_wave_confls = 0;       // linear bit-slice / UP clashes
  double max_n_etas = 0.0;
  double max_sta_lta = 0.0;
  double last_ema_dpc = 0.0;
  int last_bistable_state = 0;
  uint64_t ticks_seismic = 0;
};

struct SeismicTracePoint {
  uint64_t cf;
  int lbd;
  int size;
  uint8_t is_s_wave;
  float sta_lta;
  float n_etas;
  float ema_dpc;
  int8_t bistable_mode;
  uint8_t restarted;
};

struct SeismicOpticsEngine {
  SeismicOptions opt;
  const Model *M = nullptr;

  struct PrimInfo {
    uint32_t pb = 0;
    uint8_t reg = 0;   // 0=A, 1=E, 2=W
    uint8_t step = 0;  // 0..R-1
    uint8_t bit = 0;   // 0..31
    uint8_t order = 2; // 1=LSB(0..7), 2=mid(8..21), 3=MSB(22..31)
  };

  struct AdjointTaps {
    uint16_t dst[12];
    uint8_t w_q8[12];
    uint8_t dstep[12];
    uint8_t n = 0;
  };

  struct FwdTaps {
    uint16_t src[10]; // upstream primary inputs feeding this primary bit
    uint8_t n = 0;
  };

  struct AddLink {
    uint16_t adder_id;
    uint8_t col;
    uint8_t op_slot;
    uint8_t neg;
  };

  struct ChLink {
    int32_t pb_f = -1;
    int32_t pb_g = -1;
    int32_t pb_out = -1;
  };

  // Static structural maps (built ONCE in init)
  std::vector<int16_t> pb_to_prim;
  std::vector<PrimInfo> prims;
  std::vector<AdjointTaps> adj;     // sparse T^T (backward adjoint conflict migration)
  std::vector<FwdTaps> fwd_taps;    // sparse T (forward wavefield illumination inputs)
  std::vector<uint32_t> prim_add_begin;
  std::vector<AddLink> prim_adds;
  std::vector<ChLink> prim_ch;

  // Static CDACK causal DAG reverse definitions (built ONCE when uses_cdack_dag())
  std::vector<int32_t> pb_def_col;  // Fn3Col index defining pb, else -1
  std::vector<int32_t> pb_def_add;  // (adder_id << 5) | col for T/carries, else -1

  // Live L1-resident per-cube state (100% cleared in reset_cube!)
  std::vector<float> u_bwd;         // [n_prim] time-reversed conflict adjoint field
  std::vector<float> hypodd_e;      // [n_prim] hypoDD relocated hypocenter energy
  std::vector<uint8_t> wf_rmask;    // [n_prim] distinct downstream altitude interference mask
  std::vector<uint8_t> in_focal;
  std::vector<uint8_t> is_dirty;
  std::vector<uint16_t> focal_pool;
  std::vector<uint16_t> dirty_prims;

  // Last-conflict primary sets for hypoDD (C_k \ C_{k-1}) and CDACK fast dyn-x closure
  uint16_t prev_confl_prims[16] = {};
  uint8_t prev_confl_n = 0;
  uint16_t cur_confl_prims[20] = {};
  uint8_t cur_confl_n = 0;

  // Scalar per-cube search state (100% reset in reset_cube!)
  float scale = 1.0f;
  uint32_t root_trail_sz = 0;
  size_t root_level = 0;
  bool root_captured = false;
  int bt_budget_rem = 0;
  uint64_t confl_seen = 0;
  uint32_t reasons_this_confl = 0;
  uint32_t decs_since_last_cf = 0;
  bool last_clash_is_swave = false;

  // STA/LTA + 3-mode Markovian ETAS / Omori-Utsu + Bistability state (100% reset!)
  float sta = 4.0f;
  float lta = 4.0f;
  float lbd_slow = 4.0f;
  float omori_z[3] = {0.0f, 0.0f, 0.0f};
  float last_n_etas = 0.0f;
  float last_sta_lta = 1.0f;
  float ema_dec_per_cf = 6.0f;
  int active_coulomb = 1; // 1 = shadow (anti), 2 = positive lobe (constructive)
  uint64_t last_rst_confl = 0;
  bool pending_restart = false;

  // Optional diagnostic accumulators (only populated when !opt.dump_map_path.empty())
  std::vector<float> diag_cum_ufwd;
  std::vector<float> diag_cum_ubwd;
  std::vector<float> diag_cum_rtm;
  std::vector<uint32_t> diag_hypodd_hits;
  std::vector<SeismicTracePoint> diag_trace;

  void init(const Model &model, const SeismicOptions &options);
  void reset_cube();
  bool is_clean() const;

  // Propagator conflict & reason callbacks
  void on_conflict_lits(const std::vector<int> &lits, bool is_s_wave, SeismicStats &st);
  void on_reason_lits(const std::vector<int> &lits, int hint_adder, int hint_delta,
                      int hint_ew, int hint_fn3, int hint_col,
                      const std::vector<Mask> &mask, SeismicStats &st);
  void on_backtrack(size_t new_level);

  // CaDiCaL Learner callback (exact LBD + clause size for STA/LTA + ETAS + Bistability)
  void on_learn_clause(int lbd, int size, size_t cur_level, SeismicStats &st);

  // Check if ETAS/STA-LTA requests a surgical restart to root_level
  bool should_force_restart(size_t cur_level, size_t &target_level, SeismicStats &st);

  // Choose next decision literal (or 0 to yield to CaDiCaL VSIDS)
  int decide(const std::vector<int8_t> &val,
             const std::vector<Mask> &mask,
             const std::vector<uint32_t> &stamp,
             const std::vector<int8_t> &dphase,
             uint32_t cur_trail_sz,
             size_t cur_level,
             SeismicStats &st);

  // Optional diagnostic JSON dump
  void dump_diagnostics(const SeismicStats &st) const;

private:
  void touch_bwd(uint16_t pi, float delta, float dd_delta, uint8_t alt_bit);
  void rescale_if_needed();
  void backproject_pb_to_prim(int pb, float weight, bool add_cur_list,
                              uint16_t *out_prims, uint8_t &out_n, uint8_t max_out);
  void compute_adder_stress(uint16_t pi, const std::vector<Mask> &mask,
                            int &net_delta, float &fwd_pressure) const;
  float compute_u_fwd(uint16_t pi, const std::vector<Mask> &mask,
                      const std::vector<uint32_t> &stamp, float adder_pressure) const;
  int compute_ch_sign(uint16_t pi, const std::vector<Mask> &mask, int mode_coulomb) const;
};

} // namespace shaman
