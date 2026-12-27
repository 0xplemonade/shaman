// kc2_adaptive.hpp -- Online Adaptive Keratoconus (KC-2) phase & activity sculpting.
//
// Opt-in, 100% sound (zero added clauses, zero pruning, zero offline witness files).
//   Stage 1 (conflict 0, < 0.6 ms): 3-pass damped 4-state PairBit BP over Fn3Col,
//            DeltaRel, Adder/EwRel, and R3MaxXorProp + 1-pass CNF 2/3-lit horn-bias scan.
//   Stage 2 (online): LBD-weighted short-clause refutation hostility R_hostile
//            auto-switching SPARSE_CONE <-> ISOTROPIC_CONE + surgical Bayesian flips
//            + cooldown-gated stagnation epoch re-sculpting.
//   Stage 3 (opt-in Kc2Mode::FULL): shallow (depth < burst_depth) top-16 pinch-burst.
#pragma once
#include "model.hpp"
#include "r3max_prop.hpp"
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace shaman {

enum class Kc2Mode : uint8_t {
  OFF = 0,
  PHASE,  // Stage 1 root BP + Stage 2 online 256/512/epoch phase sculpting (0 cb_decide override)
  FULL    // PHASE + Stage 3 shallow (depth < burst_depth) corneal pinch-burst
};

enum class Kc2Regime : uint8_t {
  SPARSE_CONE = 0,    // Zone A=0, Zone B=1, Zone C=0
  ISOTROPIC_CONE = 1  // Zone A=0, Zone B=1, Zone C=50/50
};

const char *kc2_mode_name(Kc2Mode m);
const char *kc2_regime_name(Kc2Regime r);
bool parse_kc2_mode(const std::string &s, Kc2Mode &out);

struct Kc2Config {
  Kc2Mode mode = Kc2Mode::OFF;
  int probe1_confl = 256;
  int probe2_confl = 512;
  int epoch_confl = 2048;
  int min_restart_gap = 1024;
  float cone_bias_thresh = 0.25f;   // |2*p0 - 1| >= 0.25 => Zone A or B
  float hostile_hi = 0.56f;         // legacy (!preserve_v_zero) R_hostile >= 0.56 at probe1 => SPARSE -> ISOTROPIC
  float hostile_hi_p2 = 0.53f;      // legacy (!preserve_v_zero) R_hostile >= 0.53 at probe2 => SPARSE -> ISOTROPIC
  float hostile_rx_hi = 0.70f;      // V5-L1 (preserve_v_zero): raw r_x >= 0.70 required for SPARSE -> ISOTROPIC
  float hostile_excess_hi = 0.12f;  // V5-L1 (preserve_v_zero): excess (r_x - r_v) >= 0.12 required
  float hostile_x_obs_min = 80.0f;  // V5-L1 (preserve_v_zero): minimum x-literal weight before switching
  float hostile_lo = 0.42f;         // R_hostile <= 0.42 at probe2 => switch ISOTROPIC -> SPARSE
  float flip_thresh = 0.35f;        // individual var posterior reversal threshold
  float prior_alpha = 4.0f;         // Bayesian prior weight for root BP marginal
  bool preserve_v_zero = true;      // V5-L1: leave neutral/0-biased v-vars (and Zone A/C x in SPARSE) at phase=0
  bool protect_x_v0_lock = false;   // V5-L2 hybrid: explicitly phase-lock v=0 cavities & Zone A x=0 until overridden/cube reset
  int px_release_confl = 0;         // V5-L2: release protect_x_v0_lock after N conflicts to standard kc2_v0 (0=never)
  int burst_depth = 4;              // Stage 3 shallow pinch-burst max decision level
  int burst_confl = 64;             // Stage 3 max conflicts per epoch
  uint32_t seed = 4269u;
};

struct Kc2Stats {
  uint64_t root_bp_us = 0;
  uint32_t zone_a_cnt = 0, zone_b_cnt = 0, zone_c_cnt = 0;
  float root_mu0 = 0.0f, root_f_inv = 0.0f;
  float last_r_hostile = 0.5f;
  float last_r_v = 0.5f;
  float last_excess_hostile = 0.0f;
  uint8_t init_regime = 0, final_regime = 0;
  uint64_t regime_switches = 0;
  uint64_t epoch_resculpts = 0;
  uint64_t var_flips = 0;
  uint64_t burst_decisions = 0;
  uint64_t clauses_observed = 0;
  uint64_t restarts_requested = 0;
};

class Kc2Adaptive {
public:
  bool active() const { return cfg_.mode != Kc2Mode::OFF && initialized_; }
  const Kc2Config &config() const { return cfg_; }
  const Kc2Stats &stats() const { return stats_; }
  Kc2Regime regime() const { return regime_; }
  float p0_root(int v) const {
    return (v > 0 && (size_t) v < p0_root_.size()) ? p0_root_[(size_t) v] : 0.5f;
  }
  float p0_eff(int v) const;
  std::string summary() const;

  // Stage 1: runs once at conflict 0 (< 0.6 ms); populates initial desired sign (+1/-1/0) per var.
  // Static user-locked variables marked non-zero in `static_forced` (if non-null) are emitted as 0.
  void init_root(const Cnf &cnf, const Model &M, const Mask *root_mask,
                 const R3MaxXorProp *xor_prop, const Kc2Config &cfg,
                 std::vector<int8_t> &out_init_sign,
                 const std::vector<int8_t> *static_forced = nullptr);

  // Stage 2: O(|C|) learner callback for short learned clauses (len <= 16, lbd <= 6).
  void on_learn_clause(const std::vector<int> &lits, int lbd, const Model &M);

  // Stage 2/3 checkpoint inside cb_decide(): returns true if phase updates and/or
  // a level-0 soft restart are requested, writing updated (var, sign) pairs into `out_updates`.
  bool maybe_adapt(int64_t confl, size_t cur_level, uint32_t trail_sz, uint32_t open_vars,
                   std::vector<std::pair<int, int8_t>> &out_updates, bool &out_force_restart);

  // Stage 3 (Kc2Mode::FULL only): pick shallow pinch-burst literal or return 0.
  int decide_burst(int64_t confl, size_t cur_level, const std::vector<int8_t> &val);

  // Full deterministic daemon reset (M1/M2 clean).
  void reset_cube();
  bool is_clean() const;

private:
  Kc2Config cfg_;
  Kc2Stats stats_;
  bool initialized_ = false;
  Kc2Regime regime_ = Kc2Regime::SPARSE_CONE;
  uint32_t epoch_ = 0;
  int nvars_ = 0;
  bool confl0_set_ = false;
  int64_t confl0_ = 0;
  int64_t last_restart_confl_ = -1000000;
  int64_t epoch_start_confl_ = 0;
  bool probe1_done_ = false;
  bool probe2_done_ = false;
  float x_pos_win_ = 0.0f, x_neg_win_ = 0.0f;
  float v_pos_win_ = 0.0f, v_neg_win_ = 0.0f;
  float ema_lbd_ = 4.0f, best_epoch_lbd_ = 999.0f;
  float best_epoch_trail_frac_ = 0.0f, prev_epoch_trail_frac_ = 0.0f;
  uint64_t decay_ctr_ = 0;

  std::vector<float> p0_root_;       // [nvars+1] conflict-0 BP+CNF marginal
  std::vector<float> n_pos_, n_neg_; // [nvars+1] LBD-weighted online refutation tallies
  std::vector<float> var_heat_;      // [nvars+1] decayed online conflict heat
  std::vector<float> coupling_deg_;  // [nvars+1] static normalized constraint degree
  std::vector<uint8_t> is_mod_var_;  // [nvars+1] 1 if modeled PairBit var (not static-forced)
  std::vector<uint8_t> is_x_var_;    // [nvars+1] 1 if modeled PairBit difference var (role==2)
  std::vector<uint8_t> open_root_;   // [nvars+1] 1 if unassigned at conflict 0
  std::vector<int8_t> cur_seed_;     // [nvars+1] last sculpted polarity (+1 / -1 / 0)
  std::vector<int> burst_top_;       // top-16 shallow pinch-burst vars

  void rebuild_burst_top();
  float compute_r_hostile() const;
  float compute_r_v() const;
};

} // namespace shaman
