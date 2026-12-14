// wavefront_mcao.hpp -- Multi-Conjugate Adaptive Optics (MCAO), Keratoconus HOA
// Modal Hierarchy (Frequency Continuation), Popoff Transmission Matrix T &
// Fink Time-Reversal Conflict Wavefront Backpropagation + Anti-Phase Cancellation
// inside shaman_wavefront.
//
// Zero calls to solver->phase() / solver->unphase() (100% daemon static-phase safe).
// Compact L1/L2-resident tables; full reset on on_new_cube().
#pragma once
#include "model.hpp"
#include <cstdint>
#include <vector>

namespace shaman {

struct WavefrontOptions {
  // 0 = off (byte-identical shaman_v21)
  // 1 = full MCAO + Fink Time-Reversal T^T + Zernike modal order + anti-phase (d-quell + x-cancel + Ch-shutter)
  // 2 = conservative MCAO anti-phase (Fink T^T dynamic-'x' anti-phase signed-delta cancel + Ch-shutter, no '?' hijack)
  // 3 = modal-order frequency continuation only (ablation without multi-round T^T adjoint focusing)
  int mode = 0;
  float decay = 0.92f;        // per-conflict exponential decay of wavefront intensity
  int focal_cap = 48;         // L1 focal mirror buffer size
  int bt_budget = 1;          // max wavefront steering interventions per backtrack
};

struct WavefrontStats {
  uint64_t calls = 0;
  uint64_t tr_backprops = 0;       // Fink time-reversal T^T backpropagation events
  uint64_t dec_x_antiphase = 0;    // Order-1 dynamic-'x' anti-phase signed-delta cancellations
  uint64_t dec_d_quell = 0;        // Multi-round constructive-focus d=0 wavefront quells
  uint64_t dec_ch_shutter = 0;     // Order-3 Ch quiet-branch shuttering decisions
  uint64_t dec_order[4] = {};      // Decisions broken down by modal order 1, 2, 3
  uint64_t antiphase_cancels = 0;  // Polarities chosen strictly opposite to net adder delta
  uint64_t ticks_wf = 0;
};

struct WavefrontEngine {
  WavefrontOptions opt;
  const Model *M = nullptr;

  struct PrimInfo {
    uint32_t pb = 0;
    uint8_t reg = 0;   // 0=A, 1=E, 2=W
    uint8_t step = 0;  // 0..R-1
    uint8_t bit = 0;   // 0..31
    uint8_t order = 2; // Static baseline Zernike modal order (1=LSB root, 2=mid rotation, 3=MSB HOA)
  };

  // Precomputed sparse adjoint Transmission Matrix T^T (upstream conjugate mirror taps)
  struct AdjointTaps {
    uint16_t dst[12];  // upstream primary index
    uint8_t w_q8[12];  // fixed-point weight / 256
    uint8_t dstep[12]; // altitude delta (0..4) for multi-round constructive interference mask
    uint8_t n = 0;
  };

  // Precomputed adder column links for zero-overhead anti-phase signed-delta balance
  struct AddLink {
    uint16_t adder_id;
    uint8_t col;
    uint8_t op_slot;
    uint8_t neg; // 1 if operand enters complemented in adder
  };

  // Precomputed Ch(e, f, g) selector lookup for E[s][b] -> downstream step s+1 Ch column
  struct ChLink {
    int32_t pb_f = -1; // E[s-1][b]
    int32_t pb_g = -1; // E[s-2][b]
    int32_t pb_out = -1;
  };

  std::vector<int16_t> pb_to_prim; // M.pb index -> primary index (or -1)
  std::vector<PrimInfo> prims;
  std::vector<AdjointTaps> adj;    // T^T sparse adjoint matrix (Fink Time-Reversal)
  std::vector<uint32_t> prim_add_begin;
  std::vector<AddLink> prim_adds;
  std::vector<ChLink> prim_ch;     // non-negative pb_out iff prim is E[s][b] selector for step s+1 Ch

  // Live L1-resident wavefront state (100% reset in reset_cube!)
  std::vector<float> wf_energy;       // [n_prim] time-reversed wavefront intensity (T^T I)
  std::vector<uint8_t> wf_rmask;      // [n_prim] bitmask of distinct downstream altitudes focusing on prim
  std::vector<uint8_t> in_focal;      // [n_prim] 0/1 membership in focal_pool
  std::vector<uint16_t> focal_pool;   // compact hot focal mirror buffer (<= focal_cap)
  std::vector<uint16_t> dirty_prims;  // list of prims with nonzero wf_energy for fast O(k) reset
  std::vector<uint8_t> is_dirty;

  float scale = 1.0f;                 // exponential rescale trick to avoid O(N) decay every conflict
  uint32_t root_trail_sz = 0;
  bool root_captured = false;
  int bt_budget_rem = 0;
  uint64_t confl_seen = 0;

  void init(const Model &model, const WavefrontOptions &options);
  void reset_cube();
  bool is_clean() const;

  // Record downstream conflict wavefront on literals involved in conflict/reason and
  // backpropagate through T^T (Fink Time-Reversal Mirror)!
  void on_conflict_lits(const std::vector<int> &lits, WavefrontStats &st);
  void on_backtrack(size_t new_level);

  // Choose next wavefront-canceling decision literal (or 0 to yield to CaDiCaL VSIDS)
  // phase_polarity: -1 = anti-phase (Δφ=π, cancel carries, default),
  //                 +1 = constructive (Δφ=0, reinforce carry clash),
  //                  0 = lukewarm uniform (α=0.5, 50/50 alternating polarity)
  int decide(const std::vector<int8_t> &val,
             const std::vector<Mask> &mask,
             const std::vector<uint32_t> &stamp,
             const std::vector<int8_t> &dphase,
             uint32_t cur_trail_sz,
             WavefrontStats &st,
             int phase_polarity = -1);

  uint32_t uniform_flip_counter = 0;

private:
  void touch_energy(uint16_t pi, float delta, uint8_t alt_bit);
  void rescale_if_needed();
  int compute_antiphase_sign(uint16_t pi, const std::vector<Mask> &mask, bool &used_cancel) const;
  int compute_ch_shutter_sign(uint16_t pi, const std::vector<Mask> &mask) const;
};

} // namespace shaman
