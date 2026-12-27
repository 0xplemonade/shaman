// r3max_prop.hpp -- Upgrades (U2) + (U3) + (U4) for R=40/41/42 R3_MAX_0G SAT solving.
//
// Modular, standalone components (zero coupling to ShaProp internals):
//   (U2) R3MaxXorProp : Exact audited 2-watched-literal XOR propagator + small-block
//                       online GF(2) Gauss-Jordan eliminator for `c q_xor <rhs> <lits...>`.
//                       Every unit propagation and conflict yields an exact, minimal,
//                       100%-sound CNF reason clause derived from the symmetric difference
//                       of original XOR rows.
//   (U3) R40ConeProp  : Exact shifted-round (sh in {0..24}) single-bit-kick thinning-cone
//                       + 3 exact zero-carry Ch/Maj absorption gates + exact modular
//                       DUAL_R_{17+sh} (Maj17 & Ch17) closure propagator + opt-in
//                       `c q_mod_sigma` incremental carry-length propagator.
//                       Guarded strictly by explicit per-rule prerequisites (safe under
//                       active-tap branches such as xE[15+sh][6]=1, no unsound xE[12+sh][3]=1,
//                       Gate 3 strictly on xMaj[14+sh][3] == vA[13+sh][3] ^ vA[12+sh][3]).
//   (U4) TopoPrior    : Opt-in topography-guided phase & priority loader supporting
//                       plain text prior tables (`topo_prior_*.txt`) and C header
//                       prior tables (`KC9_R*` / `KC_CBE8_R*`).
//
// =============================================================================
// Exact minimal integration hooks (~10 lines each; opt-in, off by default):
// -----------------------------------------------------------------------------
// 1. src/shaprop.hpp (PropOptions + ShaProp members):
//      #include "r3max_prop.hpp"
//      // in PropOptions:
//      bool r3max_xor = false;        // --r3max-xor
//      bool r40_cone_prop = false;    // --r40-cone-prop
//      std::string topo_prior_path;   // --topo-prior=FILE
//      // in ShaProp (private):
//      R3MaxXorProp r3max_xor;
//      R40ConeProp  r40_cone;
//      TopoPrior    topo_prior;
//      enum { ..., RD_R3MAX_XOR = 15, RD_R40_CONE = 16 };
//
// 2. src/shaprop.cpp (ctor, notify_assignment, notify_new_decision_level,
//                     notify_backtrack, cb_propagate, build_reason, cb_decide,
//                     cb_has_external_clause, on_new_cube):
//      // ctor (given const Cnf &cnf):
//      if (opt.r3max_xor) { std::string e;
//        if (!r3max_xor.load_from_cnf(cnf, e)) die(e);
//        if (verify_xors && r3max_xor.active() && !r3max_xor.verify_against_cnf(cnf, e)) die(e);
//        for (int v : r3max_xor.observed_vars()) solver->add_observed_var(v); }
//      if (opt.r40_cone_prop && r40_cone.init_from_model(M, cnf.nvars, opt.r40_cone_sh, opt.r40_dual_r17, &cnf)) {
//        for (int v : r40_cone.observed_vars()) solver->add_observed_var(v); }
//      if (!opt.topo_prior_path.empty()) { std::string e;
//        if (!topo_prior.load(opt.topo_prior_path, cnf.nvars, e, &M)) die(e);
//        topo_prior.apply_phases(solver, dphase); }
//      // notify_new_decision_level: r3max_xor.notify_new_decision_level();
//      //                            r40_cone.notify_new_decision_level();
//      // notify_assignment        : r3max_xor.notify_assignment(lit);
//      //                            r40_cone.notify_assignment(lit);
//      // notify_backtrack         : r3max_xor.notify_backtrack(new_level);
//      //                            r40_cone.notify_backtrack(new_level);
//      //                            topo_prior.on_backtrack();
//      // cb_propagate             : (when emitting ev from propagate(events):
//      //                             unit  -> commit_unit(ev.lit, ev.tag), enqueue RD_*
//      //                             clash -> commit_clash(ev.lit, ev.tag), finish conflict
//      //                             conflict -> ev.clause (empty => root UNSAT))
//      // build_reason             : if (d.type == RD_R3MAX_XOR) r3max_xor.explain(lit, explain_tl, /*antecedents_only=*/true);
//      //                            if (d.type == RD_R40_CONE)  r40_cone.explain(lit, explain_tl, /*antecedents_only=*/true);
//      // cb_decide                : topo_prior.maybe_release_phases(solver, confl, static_forced_phase);
//      //                            if (topo_prior.decide_active()) if (int l = topo_prior.decide(val, dphase, confl)) return l;
//      // on_new_cube              : topo_prior.reset_cube(solver, dphase, static_dphase, static_forced_phase);
//      // cb_has_external_clause   : if (r3max_xor.has_root_unsat()) emit empty clause 0!
//
// 3. src/main.cpp (CLI flags + stats print):
//      else if (a == "--r3max-xor") po.r3max_xor = true;
//      else if (a == "--r40-cone-prop") po.r40_cone_prop = true;
//      else if (a.rfind("--topo-prior=", 0) == 0) po.topo_prior_path = a.substr(13);
//
// 4. Makefile:
//      Add src/r3max_prop.hpp to HDR, src/r3max_prop.cpp to PROP_SRC (or build/r3max_prop.o to OBJ).
// =============================================================================
#pragma once
#include "model.hpp"
#include "pairtab.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace shaman {

// ============================================================================
// Common propagation emission record (compatible with ShaProp pending queue).
//   is_conflict == false: unit propagation of `lit` (reason clause has `lit`
//                         plus negated antecedents strictly before `lit`).
//   is_conflict == true : `clause` is an exact, falsified conflict clause
//                         (empty `clause` means root UNSAT 0 == 1).
// ============================================================================
struct R3PropEvent {
  bool is_conflict = false;
  int lit = 0;               // unit literal (when !is_conflict), or highest-stamp negated lit (when conflict)
  uint32_t tag = 0;          // internal descriptor / reason id
  std::vector<int> clause;   // exact falsified clause when is_conflict == true
};

// ============================================================================
// (U2) Exact Audited R3_MAX_0G Affine-GF(2) XOR Propagator
// ============================================================================
struct R3MaxXorStats {
  uint64_t rows_orig = 0;
  uint64_t rows_active = 0;
  uint64_t blocks = 0;
  uint64_t w2_visits = 0;
  uint64_t w2_props = 0;
  uint64_t w2_confl = 0;
  uint64_t ge_runs = 0;
  uint64_t ge_props = 0;
  uint64_t ge_confl = 0;
  uint64_t reasons_built = 0;
  uint64_t reason_lits = 0;
  uint64_t ticks_prop = 0;
  uint64_t ticks_explain = 0;
};

struct R3MaxXorOptions {
  bool enable_ge = true;            // online small-block GF(2) Gauss-Jordan elimination
  bool enable_ge_peeling = true;    // exact >=2-degree-1 2-core peeling before Gauss-Jordan
  bool selfcheck = true;            // verify every built reason clause matches row XOR & trail
  size_t max_ge_rows = 256;         // safety cap per connected component (2WL still runs on all)
  size_t max_ge_vars = 512;
  uint32_t ge_min_assigns = 1;      // 1 = exact; >1 = lazy GE stride between runs
  bool ge_only_on_2wl_idle = true;  // run GE only after 2WL fixpoint
};

class R3MaxXorProp {
public:
  R3MaxXorProp() = default;

  void set_options(const R3MaxXorOptions &o) { opt_ = o; }
  const R3MaxXorOptions &options() const { return opt_; }
  const R3MaxXorStats &stats() const { return stats_; }
  bool active() const { return finalized_ && (!rows_.empty() || root_unsat_); }
  bool has_root_unsat() const { return root_unsat_; }
  size_t num_rows() const { return rows_.size(); }
  int num_vars() const { return nvars_; }
  const std::vector<int> &observed_vars() const { return obs_vars_; }

  // Reset all equations and state (for reuse across tests or CNFs).
  void clear();

  // Parse a single `c q_xor <rhs> <lit1> <lit2> ... [0]` or `c q_xor_atom ...` line.
  // Returns false with descriptive `err` on malformed syntax.
  bool parse_q_xor_line(const std::string &line, int max_var, std::string &err);

  // Add one XOR constraint: XOR(lits) == (rhs & 1).
  // Negative literals flip rhs; duplicates cancel mod 2.
  bool add_xor(int rhs, const std::vector<int> &lits, std::string &err);

  // Load all `c q_xor ...` / `c q_xor_atom ...` lines from a loaded Cnf and finalize.
  // Returns true even if there are 0 q_xor lines (inactive no-op).
  // Returns false on syntax/range errors.
  bool load_from_cnf(const Cnf &cnf, std::string &err);

  // Zero-trust CNF certification for every loaded XOR row:
  // unit + binary-equivalence canonicalization, then direct truth-table check
  // (len <= 6) with fallback to GF(2) span over CNF-extracted 2..5-var XOR gates.
  bool verify_against_cnf(const Cnf &cnf, std::string &err) const;

  // Build 2-watched-literal lists and connected-component GE blocks.
  // Must be called once after all add_xor()/parse_q_xor_line() calls.
  void finalize(int nvars);

  // Trail callbacks (mirrors CaDiCaL ExternalPropagator lifecycle).
  void notify_new_decision_level();
  void notify_assignment(int lit);
  void notify_assignments(const std::vector<int> &lits);
  void notify_backtrack(size_t new_level);

  // 1-cycle inline work guards for cheapest-first cb_propagate() scheduling.
  bool has_2wl_work() const {
    return finalized_ && (!watch_q_.empty() || root_unsat_ || (!root_units_emitted_ && !unit_rows_.empty()));
  }
  bool has_ge_work() const {
    return finalized_ && opt_.enable_ge && dirty_blocks_cnt_ != 0u;
  }

  // Split exact propagators (call propagate_2wl() cheapest-first, propagate_ge() last).
  bool propagate_2wl(std::vector<R3PropEvent> &out);
  bool propagate_ge(std::vector<R3PropEvent> &out);

  // Run 2WL (+ optional small-block GE) until either a conflict or >= 1 unit
  // propagation is queued into `out`, or fixpoint is reached.
  // Note: for each unit emitted in `out`, `commit_unit(lit, tag)` records its
  // exact row-combination reason (call `commit_unit` when handing the literal
  // to the solver, or `commit_clash` if the solver already holds `-lit`).
  // Returns true if `out` gained at least one event.
  bool propagate(std::vector<R3PropEvent> &out);

  // Record exact reason ownership when a unit event is handed to the solver.
  void commit_unit(int lit, uint32_t tag);
  // Record exact reason ownership when a queued unit literal clashes with `-lit`.
  void commit_clash(int lit, uint32_t tag);

  // Build the exact CNF reason clause for a propagated or clashed literal `lit`.
  // Appends the clause literals (including `lit`, WITHOUT trailing 0) into `out_clause`.
  // When `out_antecedents_only` is true, appends only the TRUE antecedent literals
  // (matching ShaProp::explain_* convention where caller negates and appends `lit`).
  bool explain(int lit, std::vector<int> &out_lits, bool antecedents_only = false) const;

  // Verify a single XOR combination against current trail values & return
  // its exact CNF clause (also useful for unit tests / independent audit).
  bool build_reason_from_comb(const uint64_t *comb, int target_lit, uint32_t bound,
                              bool antecedents_only, std::vector<int> &out_lits) const;

  // Read-only access to normalized original rows (for tests / auditing).
  struct OrigRow {
    uint8_t rhs = 0;
    std::vector<int> vars;    // unique, sorted external variable IDs (> 0)
    std::vector<int> xvars;   // mapped dense indices in [0..obs_vars_.size()-1]
    int w[2] = {0, 1};        // watched indices into `xvars` (valid when xvars.size() >= 2)
  };
  const std::vector<OrigRow> &rows() const { return rows_; }

  // Debug: reset assignment trail cleanly to level 0 with no assignments.
  void reset_assignments();

  // Retrieve current solver-side value (-1/0/+1) and trail stamp as seen by propagator.
  int8_t var_val(int v) const { return (v > 0 && (size_t) v < val_.size()) ? val_[(size_t) v] : 0; }
  uint32_t var_stamp(int v) const { return (v > 0 && (size_t) v < stamp_.size()) ? stamp_[(size_t) v] : 0; }

private:
  struct WatchEntry {
    uint32_t row = 0;
    uint8_t slot = 0; // 0 or 1
  };
  struct Block {
    std::vector<uint32_t> row_ids;
    std::vector<int> xvars;       // sorted unique dense xor-var indices
    std::vector<int> local_of_xv; // optional sparse map? Built via small vector map if needed
    size_t n_words = 0;           // ceil(xvars.size() / 64)
    uint32_t dirty_assigns = 0;
    bool ge_eligible = false;
    bool dirty = true;
    // Per-row dense local column indices (parallel to row_ids)
    std::vector<std::vector<uint16_t>> row_local_cols;
  };
  struct PendingComb {
    int lit = 0;
    uint32_t src_row = UINT32_MAX; // original 2WL row id, or UINT32_MAX if from GE
    std::vector<uint64_t> comb;
  };

  R3MaxXorOptions opt_;
  mutable R3MaxXorStats stats_;
  bool finalized_ = false;
  bool root_unsat_ = false;
  bool root_units_emitted_ = false;
  int nvars_ = 0;
  size_t comb_words_ = 0;

  std::vector<OrigRow> rows_;
  std::vector<uint32_t> unit_rows_;
  std::vector<int> obs_vars_;
  std::vector<int> var_to_xv_; // external var -> dense index in [0..n_xv-1], or -1
  std::vector<std::vector<WatchEntry>> watches_; // per xv
  std::vector<std::vector<uint32_t>> xv_blocks_; // per xv -> block ids
  std::vector<Block> blocks_;
  uint32_t dirty_blocks_cnt_ = 0;

  // Trail state
  std::vector<int8_t> val_;
  std::vector<uint32_t> stamp_;
  std::vector<int> trail_;
  std::vector<size_t> lim_;
  std::vector<uint32_t> watch_q_; // dense xv indices queued for 2WL scan
  std::vector<uint8_t> in_watch_q_;

  // Per-xv reason combination storage (ILB-safe, flat array n_xv * comb_words_).
  std::vector<uint64_t> var_comb_;
  std::vector<uint8_t> has_var_comb_;
  int clash_lit_ = 0;
  std::vector<uint64_t> clash_comb_;
  std::vector<uint64_t> tmp_comb_;

  // Pending emitted combinations referenced by R3PropEvent::tag
  std::vector<PendingComb> pending_combs_;
  // Mark array to avoid emitting duplicate pending units for same xv in one pass
  std::vector<uint8_t> pending_xv_mark_;

  // Reusable zero-alloc scratch for GE + exact >=2-degree-1 2-core peeling
  std::vector<uint32_t> ge_row_off_;
  std::vector<uint16_t> ge_open_cols_;
  std::vector<uint32_t> ge_src_row_;
  std::vector<uint8_t> ge_src_rhs_;
  std::vector<uint32_t> ge_col_deg_;
  std::vector<uint32_t> ge_col_rxor_;
  std::vector<uint32_t> ge_touched_cols_;
  std::vector<uint32_t> ge_deg1_cnt_;
  std::vector<uint8_t> ge_peeled_;
  std::vector<uint32_t> ge_peel_q_;
  std::vector<uint64_t> ge_mat_;
  std::vector<uint64_t> ge_comb_;
  std::vector<uint8_t> ge_rhs_;
  std::vector<uint32_t> ge_row_wt_;

  // Reusable scratch for reason reconstruction
  mutable std::vector<uint8_t> rec_parity_;
  mutable std::vector<int> rec_touched_;
  mutable std::vector<int> rec_xvars_;

  void mark_block_dirty(uint32_t bid, bool force);
  void clear_block_dirty(uint32_t bid);
  bool run_root_units(std::vector<R3PropEvent> &out);
  bool run_2wl(std::vector<R3PropEvent> &out);
  bool run_ge_blocks(std::vector<R3PropEvent> &out);
  bool run_block_ge(uint32_t bid, std::vector<R3PropEvent> &out);
  void emit_conflict(const uint64_t *comb, std::vector<R3PropEvent> &out, bool is_ge);
  uint32_t push_pending_comb(int lit, const uint64_t *comb, uint32_t src_row);
  void clear_pending_marks();
  void reconstruct_comb(const uint64_t *comb, uint8_t &out_rhs, std::vector<int> &out_xvars) const;
};

// ============================================================================
// (U3) Exact R=40/41/42 b=31 Thinning-Cone & Zero-Carry Absorption Propagator
// ============================================================================
struct ConeBit {
  // Either (f, g, d) Nejati/Quotient mode (is_vx == false) or (v=f, x=d) mode (is_vx == true).
  // Special sentinel values for f (and d in is_vx mode):
  //   0  = absent / unknown wire
  //  -1  = constant 0
  //  -2  = constant 1
  int f = 0;
  int g = 0;
  int d = 0;
  bool is_vx = false;
  bool valid() const { return f != 0 || g != 0 || d != 0; }
};

struct R40ConeConfig {
  int sh = 0;                   // 0 => R=40 (p=4,c=16), 1 => R=41 (p=5,c=17), 2 => R=42 (p=6,c=18)
  int b = 31;                   // perturbation bit (27 forced bits & 3 gates specialized for b=31)
  uint32_t dk = 0x80000000u;    // dW[16+sh] = dk
  uint32_t ndk = 0x80000000u;   // (-dk) mod 2^32
  bool has_s17_closure = false; // true ONLY when CNF/model certifies S_{17+sh} closure (Maj17, Ch17, C_NDK)
  bool r1_s17_zero = true;      // true ONLY when G_R1_S17 == 0 (gates b=31 cone rules + Gates 1..3)
  bool has_dw16_zero = false;   // true ONLY when CNF guarantees dW[16+sh][0..30]==0 (e.g., dk=0x80000000)
  bool has_dw15_zero = false;   // true ONLY when CNF guarantees dW[15+sh][0..12]==0 (always true for b=31)
  bool enable_dual_r17 = true;  // exact modular DUAL_R_{17+sh} (Maj17 & Ch17) carry-DP closure
  bool minimize_reasons = true; // newest-first minimization of DUAL_R_{17+sh} reasons
  bool selfcheck = true;
};

struct R40ConeStats {
  uint64_t evals = 0;
  uint64_t cone_props = 0;
  uint64_t gen_cone_props = 0;
  uint64_t cone_confl = 0;
  uint64_t gate1_props = 0;
  uint64_t gate2_props = 0;
  uint64_t gate3_props = 0;
  uint64_t dual_evals = 0;
  uint64_t dual_props = 0;
  uint64_t dual_confl = 0;
  uint64_t mod_sigma_evals = 0;
  uint64_t mod_sigma_props = 0;
  uint64_t mod_sigma_confl = 0;
  uint64_t reasons_built = 0;
  uint64_t reason_lits = 0;
};

class R40ConeProp {
public:
  R40ConeProp() = default;

  bool active() const { return active_; }
  bool has_work() const { return active_ && dirty_mask_ != 0u; }
  const R40ConeConfig &config() const { return cfg_; }
  const R40ConeStats &stats() const { return stats_; }
  const std::vector<int> &observed_vars() const { return obs_vars_; }

  void clear();

  // Initialize from a Nejati/Quotient Model (auto-selects sh = 0..24 from c q_meta / c q_r40_meta or R=40..64).
  // Optional `cnf` enables `c q_meta` / `c q_r40_meta` parsing for quotient models.
  // `enable_mod_sigma` defaults to false (opt-in --mod-sigma) because `c q_mod_sigma`
  // directives are header-declared constraints not locally verified against CNF clauses.
  // Returns false (leaves inactive) if the model lacks required steps.
  bool init_from_model(const Model &M, int nvars, int forced_sh = -1,
                       bool enable_dual_r17 = true, const Cnf *cnf = nullptr,
                       int forced_b = -1, bool enable_mod_sigma = false);

  // Initialize directly from (v=L, x=L^R) word arrays covering steps [11+sh .. 15+sh]
  // (plus optional step 16+sh / 17+sh words and optional Maj[14+sh][3] bit).
  bool init_vx(const R40ConeConfig &cfg, int nvars,
               const std::array<std::array<ConeBit, 32>, 7> &A_11_to_17,
               const std::array<std::array<ConeBit, 32>, 7> &E_11_to_17,
               const std::array<std::array<ConeBit, 32>, 3> &W_15_to_17,
               ConeBit maj14_bit3 = ConeBit{});

  // Add an exact incremental modular carry-chain constraint for
  //   dW = ±2^b,  (s0|s1)(W^R) - (s0|s1)(W^L) == target_dS (mod 2^32).
  // Matches `c q_mod_sigma <s0|s1> <W_name> <dW_hex> <target_dS_hex>`.
  bool add_mod_sigma(bool is_s1, const std::array<ConeBit, 32> &W_bits,
                     uint32_t dW, uint32_t target_dS, std::string &err);
  size_t num_mod_sigmas() const { return mod_sigmas_.size(); }
  uint32_t s0_shadow_mask() const { return s0_shadow_mask_; }
  uint32_t s1_shadow_mask() const { return s1_shadow_mask_; }
  uint32_t sigma0_shadow_mask() const { return sigma0_shadow_mask_; }
  uint32_t sigma1_shadow_mask() const { return sigma1_shadow_mask_; }
  bool has_root_unsat() const { return mod_sigma_root_unsat_; }

  void notify_new_decision_level();
  void notify_assignment(int lit);
  void notify_assignments(const std::vector<int> &lits);
  void notify_backtrack(size_t new_level);
  void reset_assignments();

  bool propagate(std::vector<R3PropEvent> &out);
  void commit_unit(int lit, uint32_t tag);
  void commit_clash(int lit, uint32_t tag);
  bool explain(int lit, std::vector<int> &out_lits, bool antecedents_only = false) const;

  // Exposed for zero-trust unit testing: exact 32-bit carry DP for DUAL_R_{17+sh}.
  static bool dual_maj_filter(const Mask mA16[32], const Mask mA15[32], const Mask mA14[32],
                              const Mask mA13[32], uint32_t ndk,
                              Mask outA16[32], Mask outA15[32], Mask outA14[32], Mask outA13[32]);
  static bool dual_ch_filter(const Mask mE16[32], const Mask mE15[32], const Mask mE14[32],
                             const Mask mA13[32], const Mask mE13[32],
                             Mask outE16[32], Mask outE15[32], Mask outE14[32],
                             Mask outA13[32], Mask outE13[32]);

private:
  enum RuleKind : uint8_t {
    RK_NONE = 0,
    RK_A13_Z = 1,    // xA[13+sh][0..5] = 0
    RK_E13_Z = 2,    // xE[13+sh][0..5] = 0
    RK_A12_Z = 3,    // xA[12+sh][0..5] = 0
    RK_E12_Z = 4,    // xE[12+sh][0..1] = 0
    RK_E12_O2 = 5,   // xE[12+sh][2] = 1
    RK_A11_Z = 6,    // xA[11+sh][0..2] = 0
    RK_A11_O3 = 7,   // xA[11+sh][3] = 1
    RK_E11_Z = 8,    // xE[11+sh][0..1] = 0
    RK_GATE1_CH15 = 9,   // xE[11+sh][2] == ~vE[14+sh][2]
    RK_GATE2_EQ = 10,    // xA[13+sh][6] == xE[13+sh][6]
    RK_GATE2_MAJ17 = 11, // xA[13+sh][6] == vA[16+sh][6] ^ vA[15+sh][6]
    RK_GATE3_MAJ14 = 12, // xMaj[14+sh][3] == vA[13+sh][3] ^ vA[12+sh][3]
    RK_DUAL_MAJ = 13,       // DUAL_R_{17+sh} Maj17 modular closure
    RK_DUAL_CH = 14,        // DUAL_R_{17+sh} Ch17 modular closure
    RK_GEN_A13_Z = 15,      // V5-L2 general b in {0..30}: xA[13+sh][j<b] = 0
    RK_GEN_A13_B = 16,      // V5-L2 general b in {0..30}: xMaj17[b] ^ xA[13+sh][b] == 1
    RK_GEN_E13_Z = 17,      // V5-L2 general b in {0..30}: xE[13+sh][j] = 0
    RK_GEN_E13_PAR = 18,    // V5-L2 general b in {0..30}: xE[13+sh][j] == xA[13+sh][j]
    RK_GEN_A12_PAR = 19,    // V5-L2 general b in {0..30}: r=16+sh A12 prefix parity
    RK_GEN_E12_PAR = 20,    // V5-L2 general b in {0..30}: r=16+sh E12 prefix parity
    RK_GEN_A11_PAR = 21,    // V5-L2 general b in {0..30}: r=15+sh A11 prefix parity
    RK_GEN_E11_PAR = 22,    // V5-L2 general b in {0..30}: r=15+sh E11 prefix parity
    RK_GEN_GATE1_CH15 = 23, // V5-L2 general b in {0..30}: r=15+sh Ch15 absorption at bit j
    RK_MOD_SIGMA = 24,      // V5-L2 c q_mod_sigma incremental carry-length propagator
  };

  struct ModSigmaParity {
    uint32_t tap_mask = 0;
    uint8_t rhs = 0;
  };
  struct ModSigmaRule {
    bool is_s1 = false;
    int b = 0;
    int sgn = 1; // +1 for +2^b, -1 for -2^b
    uint32_t dW = 0;
    uint32_t target_dS = 0;
    uint64_t pre_alive = 0; // bit L in [0..32-b] feasible statically
    std::array<ConeBit, 32> W{};
    std::array<uint32_t, 33> x_val{};
    std::array<uint32_t, 33> v_mask{};
    std::array<uint32_t, 33> v_val{};
    std::array<uint32_t, 33> xS_mask{};     // active bits of sigma(xW) (bits 0..30)
    std::array<uint32_t, 33> sL_req{};      // required sL[k] on bits 0..30 where xS_mask[L] is 1
    std::array<std::vector<ModSigmaParity>, 33> parities{};
    bool dirty = false;
  };

  struct ReasonDesc {
    uint8_t rule = RK_NONE;
    uint8_t bit = 0;
  };

  static constexpr uint8_t DM_CONE = 1u;
  static constexpr uint8_t DM_DUAL_MAJ = 2u;
  static constexpr uint8_t DM_DUAL_CH = 4u;
  static constexpr uint8_t DM_MOD_SIGMA = 8u;

  R40ConeConfig cfg_;
  mutable R40ConeStats stats_;
  bool active_ = false;
  bool mod_sigma_root_unsat_ = false;
  uint8_t dirty_mask_ = 0u;
  uint8_t initial_dirty_mask_ = 0u;
  int nvars_ = 0;
  uint32_t s0_shadow_mask_ = 0;
  uint32_t s1_shadow_mask_ = 0;
  uint32_t sigma0_shadow_mask_ = 0;
  uint32_t sigma1_shadow_mask_ = 0;

  // Steps indexed by off = t - (11 + sh), in [0..6] = {11+sh .. 17+sh}.
  std::array<std::array<ConeBit, 32>, 7> A_{};
  std::array<std::array<ConeBit, 32>, 7> E_{};
  // W indexed by off = t - (15 + sh), in [0..2] = {15+sh, 16+sh, 17+sh}.
  std::array<std::array<ConeBit, 32>, 3> W_{};
  ConeBit maj14_3_{};
  std::vector<ModSigmaRule> mod_sigmas_;
  std::vector<std::vector<uint8_t>> var_mod_sigmas_;

  std::vector<int> obs_vars_;
  std::vector<uint8_t> watch_var_;
  std::vector<int8_t> val_;
  std::vector<uint32_t> stamp_;
  std::vector<int> trail_;
  std::vector<size_t> lim_;
  std::vector<ReasonDesc> var_desc_;
  int clash_lit_ = 0;
  ReasonDesc clash_desc_{};
  std::vector<ReasonDesc> pending_descs_;

  void finalize_watches();
  Mask pair_mask_of(const ConeBit &cb, uint32_t bound) const;
  void append_mask_lits(const ConeBit &cb, uint32_t bound, std::vector<int> &true_lits) const;
  int known_x(const ConeBit &cb, uint32_t bound) const; // -1, 0, 1
  int known_v(const ConeBit &cb, uint32_t bound) const; // -1, 0, 1
  bool prereq_r17(int max_bit, uint32_t bound, std::vector<int> *lits) const;
  bool prereq_r17_maj_bit6(uint32_t bound, std::vector<int> *lits) const;
  bool prereq_r16_a12(int max_bit, uint32_t bound, std::vector<int> *lits) const;
  bool prereq_r16_e12(uint32_t bound, std::vector<int> *lits) const;
  bool prereq_r15_a11(uint32_t bound, std::vector<int> *lits) const;
  bool prereq_r15_e11(uint32_t bound, std::vector<int> *lits) const;
  bool prereq_dual_closure(uint32_t bound, std::vector<int> *lits) const;
  bool prereq_gen_r17_prefix(int max_bit, uint32_t bound, std::vector<int> *lits) const;
  bool prereq_gen_r17_b_closure(int b, uint32_t bound, std::vector<int> *lits) const;
  bool prereq_gen_e13(int j, bool include_j_closure, uint32_t bound, std::vector<int> *lits) const;
  bool prereq_gen_r16_a12_prefix(int max_bit, uint32_t bound, std::vector<int> *lits) const;
  bool prereq_gen_r16_e12_prefix(int max_bit, uint32_t bound, std::vector<int> *lits) const;
  bool prereq_gen_r15_a11_prefix(int max_bit, uint32_t bound, std::vector<int> *lits) const;
  bool prereq_gen_r15_e11_prefix(int max_bit, uint32_t bound, std::vector<int> *lits) const;

  void emit_cb_x(const ConeBit &cb, int want, uint8_t rule, uint8_t bit,
                 std::vector<R3PropEvent> &out);
  void emit_cb_v(const ConeBit &cb, int want, uint8_t rule, uint8_t bit,
                 std::vector<R3PropEvent> &out);
  void emit_cb_mask(const ConeBit &cb, Mask allowed, uint8_t rule, uint8_t bit,
                    std::vector<R3PropEvent> &out);
  void emit_direct_conflict(uint8_t rule, uint8_t bit, const std::vector<int> &true_lits,
                            std::vector<R3PropEvent> &out);
  uint32_t push_desc(uint8_t rule, uint8_t bit);
  bool gen_cone_ready() const;
  bool run_cone_rules(std::vector<R3PropEvent> &out);
  bool run_general_cone_rules(std::vector<R3PropEvent> &out);
  bool run_mod_sigma_rules(std::vector<R3PropEvent> &out);
  bool run_dual_rules(std::vector<R3PropEvent> &out);
  bool explain_rule(const ReasonDesc &d, int target_lit, uint32_t bound,
                    std::vector<int> &true_lits) const;
  bool explain_dual(bool is_ch, int target_lit, uint32_t bound,
                    std::vector<int> &true_lits) const;
  bool explain_mod_sigma(size_t idx, int target_lit, uint32_t bound,
                         std::vector<int> &true_lits) const;
  uint64_t eval_mod_sigma_alive(const ModSigmaRule &r, uint32_t v_obs_m, uint32_t v_obs_v,
                                uint32_t x_obs_m, uint32_t x_obs_v) const;
  bool find_cb_for_var(int v, ConeBit &out_cb) const;
};

// ============================================================================
// (U4) Topography-Guided Phase & Priority Loader
// ============================================================================
struct TopoPriorEntry {
  int var = 0;          // external CNF variable id (> 0)
  int grp = -1;         // optional decoded group: 0=vA, 1=xA, 2=vE, 3=xE, -1=unknown
  int round = -1;       // optional decoded round t
  int bit = -1;         // optional decoded bit 0..31
  float p0 = 0.5f;      // P(var == 0) in [0, 1]
  int8_t dom_pol = -1;  // -1 => prefer false (var=0), +1 => prefer true (var=1)
  float bias = 0.0f;    // |2*p0 - 1| in [0, 1]
  float max_mi = 0.0f;  // pinch curvature / max pairwise MI score
  float priority = 0.0f;
};

struct TopoPriorConfig {
  float min_phase_bias = 0.10f; // set solver phase only when bias >= threshold
  float mi_weight = 4.0f;       // priority = mi_weight * max_mi + bias_weight * bias + kc_bonus
  float bias_weight = 1.0f;
  float kc9_bonus = 2.0f;       // bonus for KC9_R{41,42} entries
  float cbe8_bonus = 1.0f;      // bonus for KC_CBE8_R{41,42} entries
  int max_confl = 0;            // 0 = unlimited; >0 = hand off to VSIDS/ww after C conflicts
  int phase_release_confl = 16; // >0 = unphase initial topo phases after C conflicts (0 = keep locked)
  bool apply_phases = true;
  bool enable_decide = false;   // opt-in cb_decide priority branching (OFF by default)
  bool use_saved_phase = true;  // consult dphase[] if already updated
};

struct TopoPriorStats {
  uint64_t entries_loaded = 0;
  uint64_t kc9_loaded = 0;
  uint64_t cbe8_loaded = 0;
  uint64_t phases_applied = 0;
  uint64_t decisions = 0;
};

class TopoPrior {
public:
  TopoPrior() = default;

  void set_config(const TopoPriorConfig &cfg) { cfg_ = cfg; }
  const TopoPriorConfig &config() const { return cfg_; }
  const TopoPriorStats &stats() const { return stats_; }
  bool active() const { return !entries_.empty() && ((cfg_.enable_decide && !handed_off_) || !phases_released_); }
  bool decide_active() const { return cfg_.enable_decide && !entries_.empty() && !handed_off_; }
  bool has_phased_vars() const { return !phased_vars_.empty(); }
  const std::vector<TopoPriorEntry> &entries() const { return entries_; }

  void clear();

  // Auto-detects format:
  //   1) topo_prior_*.txt: `<var> <label> <p0> <dom_pol> <bias> <max_mi>`
  //   2) compact numeric : `<var> <p0> [bias] [max_mi]`
  //   3) C header with `KC9_R<R>` / `KC_CBE8_R<R>` (`{is_e, t, b}`) prior tables
  // Optional `model` remaps `(grp, round, bit)` labels or header tables onto Model variable IDs.
  bool load(const std::string &path, int nvars, std::string &err, const Model *model = nullptr);

  // Direct C++ loader for compiled-in KC9 / KC_CBE8 arrays (`{is_e, t, b}`).
  bool load_kc_arrays(const uint8_t (*kc9)[3], size_t n_kc9,
                      const uint8_t (*cbe8)[3], size_t n_cbe8,
                      const Model *model, int sh, int nvars, std::string &err);

  // Apply static initial decision phases to any solver supporting `phase(int)`
  // and update `dphase[v]`. Records phased variables for clean `reset_cube()`.
  template <typename SolverT>
  void apply_phases(SolverT *solver, std::vector<int8_t> &dphase) {
    phased_vars_.clear();
    phases_released_ = false;
    confl_release_init_ = false;
    confl_release0_ = 0;
    if (!cfg_.apply_phases || entries_.empty()) return;
    for (const TopoPriorEntry &e : entries_) {
      if (e.var <= 0 || (size_t) e.var >= dphase.size()) continue;
      if (e.bias < cfg_.min_phase_bias) continue;
      const int lit = (e.dom_pol > 0) ? e.var : -e.var;
      if (solver) solver->phase(lit);
      dphase[(size_t) e.var] = e.dom_pol;
      phased_vars_.push_back(e.var);
    }
    stats_.phases_applied += phased_vars_.size();
  }

  // Release one-shot initial solver phases after `cfg_.phase_release_confl` conflicts
  // so CaDiCaL CDCL phase-saving isn't permanently locked.
  template <typename SolverT>
  void maybe_release_phases(SolverT *solver, int64_t current_conflicts,
                            const std::vector<int8_t> &static_forced_phase) {
    if (cfg_.phase_release_confl <= 0 || phases_released_ || phased_vars_.empty()) return;
    if (!confl_release_init_) {
      confl_release_init_ = true;
      confl_release0_ = current_conflicts;
    }
    if (current_conflicts - confl_release0_ < (int64_t) cfg_.phase_release_confl) return;
    if (solver) {
      for (int v : phased_vars_) {
        if (v <= 0) continue;
        if ((size_t) v < static_forced_phase.size() && static_forced_phase[(size_t) v] != 0)
          solver->phase(static_forced_phase[(size_t) v] > 0 ? v : -v);
        else
          solver->unphase(v);
      }
    }
    phased_vars_.clear();
    phases_released_ = true;
  }

  // Call on backtrack to rewind the O(1) priority scan cursor.
  void on_backtrack() { cursor_ = 0; }

  // Call on new cube (daemon mode) to restore phases cleanly (M1/M2 invariant).
  template <typename SolverT>
  void reset_cube(SolverT *solver, std::vector<int8_t> &dphase,
                  const std::vector<int8_t> &static_dphase,
                  const std::vector<int8_t> &static_forced_phase) {
    if (solver) {
      for (int v : phased_vars_) {
        if (v <= 0) continue;
        if ((size_t) v < static_forced_phase.size() && static_forced_phase[(size_t) v] != 0)
          solver->phase(static_forced_phase[(size_t) v] > 0 ? v : -v);
        else
          solver->unphase(v);
      }
    }
    phased_vars_.clear();
    dphase = static_dphase;
    cursor_ = 0;
    handed_off_ = false;
    confl_init_ = false;
    confl0_ = 0;
    phases_released_ = false;
    confl_release_init_ = false;
    confl_release0_ = 0;
    apply_phases(solver, dphase);
  }

  // Pick the highest-priority unassigned variable for cb_decide(), or 0 to defer.
  int decide(const std::vector<int8_t> &val, const std::vector<int8_t> &dphase,
             int64_t current_conflicts);

private:
  TopoPriorConfig cfg_;
  TopoPriorStats stats_;
  std::vector<TopoPriorEntry> entries_;
  std::vector<int> phased_vars_;
  size_t cursor_ = 0;
  bool handed_off_ = false;
  bool confl_init_ = false;
  int64_t confl0_ = 0;
  bool phases_released_ = false;
  bool confl_release_init_ = false;
  int64_t confl_release0_ = 0;

  void finalize_sort();
  static bool parse_var_label(const std::string &lbl, int &grp, int &round, int &bit);
  static int map_label_to_var(int grp, int round, int bit, const Model *model, int sh, int max_var);
};

} // namespace shaman
