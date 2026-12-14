// wavefront_mcao.cpp -- Multi-Conjugate Adaptive Optics (MCAO), Keratoconus HOA
// Modal Hierarchy & Fink Time-Reversal Conflict Wavefront Steering for shaman_wavefront.
#include "wavefront_mcao.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace shaman {

static inline uint64_t wf_rdtsc() {
#if defined(__x86_64__) || defined(_M_X64)
  uint32_t lo, hi;
  asm volatile("rdtsc" : "=a"(lo), "=d"(hi));
  return ((uint64_t)hi << 32) | lo;
#else
  return 0;
#endif
}

void WavefrontEngine::init(const Model &model, const WavefrontOptions &options) {
  M = &model;
  opt = options;
  prims.clear();
  pb_to_prim.assign(model.pb.size(), -1);
  if (opt.mode <= 0) return;

  const int R = model.steps;
  // Index primary cavity PairBits: A[s+4][b], E[s+4][b], W[s][b] for s = 0..R-1
  std::vector<std::array<int16_t, 32>> idxA((size_t)R + 4), idxE((size_t)R + 4), idxW((size_t)R);
  for (auto &a : idxA) a.fill(-1);
  for (auto &e : idxE) e.fill(-1);
  for (auto &w : idxW) w.fill(-1);

  auto reg_prim = [&](int pb, uint8_t reg, int step_clamped, uint8_t bit) -> int16_t {
    if (pb <= 0 || (size_t)pb >= model.pb.size()) return -1;
    if (pb_to_prim[(size_t)pb] >= 0) return pb_to_prim[(size_t)pb];
    int16_t id = (int16_t)prims.size();
    PrimInfo pi;
    pi.pb = (uint32_t)pb;
    pi.reg = reg;
    pi.step = (uint8_t)std::max(0, std::min(255, step_clamped));
    pi.bit = bit;
    // Keratoconus Zernike / FWI baseline modal order by bit-significance:
    //   Order 1 (Tilt/Defocus): LSB carry-roots (b=0..7)
    //   Order 2 (Coma/Astigmatism): mid rotation-coupled band (b=8..21)
    //   Order 3 (Spherical/Trefoil HOA): high MSB nonlinear band (b=22..31)
    pi.order = (bit <= 7) ? 1 : ((bit <= 21) ? 2 : 3);
    prims.push_back(pi);
    pb_to_prim[(size_t)pb] = id;
    return id;
  };

  for (int s = 0; s < R + 4 && (size_t)s < model.A.size(); ++s) {
    for (int b = 0; b < 32; ++b) {
      idxA[(size_t)s][b] = reg_prim(model.A[(size_t)s][b], 0, std::max(0, s - 4), (uint8_t)b);
      if ((size_t)s < model.E.size())
        idxE[(size_t)s][b] = reg_prim(model.E[(size_t)s][b], 1, std::max(0, s - 4), (uint8_t)b);
    }
  }
  for (int s = 0; s < R && (size_t)s < model.W.size(); ++s) {
    for (int b = 0; b < 32; ++b) {
      idxW[(size_t)s][b] = reg_prim(model.W[(size_t)s][b], 2, s, (uint8_t)b);
    }
  }

  const size_t np = prims.size();
  adj.assign(np, AdjointTaps{});
  prim_ch.assign(np, ChLink{});

  auto add_tap = [&](int16_t src, int16_t dst, uint8_t wq8, uint8_t dstep) {
    if (src < 0 || dst < 0 || src == dst) return;
    AdjointTaps &at = adj[(size_t)src];
    for (uint8_t i = 0; i < at.n; ++i) {
      if (at.dst[i] == (uint16_t)dst) {
        if (wq8 > at.w_q8[i]) at.w_q8[i] = wq8;
        return;
      }
    }
    if (at.n < 12) {
      at.dst[at.n] = (uint16_t)dst;
      at.w_q8[at.n] = wq8;
      at.dstep[at.n] = dstep;
      at.n++;
    }
  };

  // Build exact sparse Popoff/Fink Adjoint Transmission Matrix T^T across conjugate round altitudes!
  for (int s = 0; s < R; ++s) {
    const size_t cur = (size_t)s + 4u;
    if (cur >= idxA.size() || cur >= idxE.size()) break;
    for (int b = 0; b < 32; ++b) {
      const int16_t e_cur = idxE[cur][b];
      const int16_t a_cur = idxA[cur][b];
      const int16_t w_cur = idxW[(size_t)s][b];

      // 1. Downstream conflict at E[s+4][b] -> Time-reverse onto upstream conjugate mirrors:
      //    - Sigma1^{-1}(6, 11, 25) on E[s+3] (altitude 1)
      //    - Ch taps E[s+3][b], E[s+2][b], E[s+1][b] (altitudes 1, 2, 3)
      //    - Direct A[s][b], E[s][b], W[s][b] (altitudes 4, 4, 0)
      //    - Carry-root E[s+4][b-1] (altitude 0)
      if (e_cur >= 0) {
        add_tap(e_cur, idxE[cur - 1][(b + 6) & 31],  140, 1);
        add_tap(e_cur, idxE[cur - 1][(b + 11) & 31], 140, 1);
        add_tap(e_cur, idxE[cur - 1][(b + 25) & 31], 140, 1);
        add_tap(e_cur, idxE[cur - 1][b],             155, 1);
        add_tap(e_cur, idxE[cur - 2][b],             105, 2);
        add_tap(e_cur, idxE[cur - 3][b],              90, 3);
        add_tap(e_cur, idxA[cur - 4][b],             125, 4);
        add_tap(e_cur, idxE[cur - 4][b],             115, 4);
        add_tap(e_cur, w_cur,                        145, 0);
        if (b > 0) add_tap(e_cur, idxE[cur][b - 1],  115, 0);
      }

      // 2. Downstream conflict at A[s+4][b] -> Time-reverse onto upstream conjugate mirrors:
      //    - Sigma0^{-1}(2, 13, 22) on A[s+3] (altitude 1)
      //    - Maj taps A[s+3][b], A[s+2][b], A[s+1][b] (altitudes 1, 2, 3)
      //    - Shared T1 coupling to E[s+4][b] (altitude 0) & carry-root A[s+4][b-1]
      if (a_cur >= 0) {
        add_tap(a_cur, idxA[cur - 1][(b + 2) & 31],  140, 1);
        add_tap(a_cur, idxA[cur - 1][(b + 13) & 31], 140, 1);
        add_tap(a_cur, idxA[cur - 1][(b + 22) & 31], 140, 1);
        add_tap(a_cur, idxA[cur - 1][b],             145, 1);
        add_tap(a_cur, idxA[cur - 2][b],             100, 2);
        add_tap(a_cur, idxA[cur - 3][b],              85, 3);
        add_tap(a_cur, e_cur,                        130, 0);
        if (b > 0) add_tap(a_cur, idxA[cur][b - 1],  115, 0);
      }

      // 3. Message-schedule W[s][b] (s >= 16) -> Time-reverse onto W[s-2], W[s-7], W[s-15], W[s-16]
      if (s >= 16 && w_cur >= 0) {
        add_tap(w_cur, idxW[(size_t)(s - 2)][(b + 17) & 31], 105, 1);
        add_tap(w_cur, idxW[(size_t)(s - 2)][(b + 19) & 31], 105, 1);
        if (b + 10 < 32) add_tap(w_cur, idxW[(size_t)(s - 2)][b + 10], 95, 1);
        add_tap(w_cur, idxW[(size_t)(s - 7)][b],             100, 2);
        add_tap(w_cur, idxW[(size_t)(s - 15)][(b + 7) & 31],  90, 3);
        add_tap(w_cur, idxW[(size_t)(s - 15)][(b + 18) & 31], 90, 3);
        add_tap(w_cur, idxW[(size_t)(s - 16)][b],             90, 4);
      }

      // 4. Register Ch(e, f, g) wavefront shutter links from StepMeta
      if ((size_t)s < model.step_meta.size()) {
        int col_id = model.step_meta[(size_t)s].ch_col[b];
        if (col_id >= 0 && (size_t)col_id < model.cols.size()) {
          const Fn3Col &c = model.cols[(size_t)col_id];
          int16_t sel_p = (c.in[0] > 0 && (size_t)c.in[0] < pb_to_prim.size()) ? pb_to_prim[(size_t)c.in[0]] : -1;
          if (sel_p >= 0 && prim_ch[(size_t)sel_p].pb_out < 0) {
            prim_ch[(size_t)sel_p] = {c.in[1], c.in[2], c.out};
          }
        }
      }
    }
  }

  // Build compact CSR prim -> real Adder operand links for exact anti-phase signed-delta cancellation!
  std::vector<uint32_t> cnt(np, 0);
  for (size_t ai = 0; ai < model.adders.size(); ++ai) {
    const Adder &ad = model.adders[ai];
    if (ad.virt) continue;
    for (int k = 0; k < ad.n; ++k) {
      for (int j = 0; j < 32; ++j) {
        int pbi = ad.op[k][j];
        int16_t pi = (pbi > 0 && (size_t)pbi < pb_to_prim.size()) ? pb_to_prim[(size_t)pbi] : -1;
        if (pi >= 0) cnt[(size_t)pi]++;
      }
    }
    for (int j = 0; j < 32; ++j) {
      int pbi = ad.z[j];
      int16_t pi = (pbi > 0 && (size_t)pbi < pb_to_prim.size()) ? pb_to_prim[(size_t)pbi] : -1;
      if (pi >= 0) cnt[(size_t)pi]++;
    }
  }
  prim_add_begin.assign(np + 1, 0);
  for (size_t i = 0; i < np; ++i) prim_add_begin[i + 1] = prim_add_begin[i] + cnt[i];
  prim_adds.resize(prim_add_begin[np]);
  std::vector<uint32_t> cur_pos = prim_add_begin;
  for (size_t ai = 0; ai < model.adders.size(); ++ai) {
    const Adder &ad = model.adders[ai];
    if (ad.virt) continue;
    for (int k = 0; k < ad.n; ++k) {
      uint8_t is_neg = (uint8_t)((ad.neg >> k) & 1u);
      for (int j = 0; j < 32; ++j) {
        int pbi = ad.op[k][j];
        int16_t pi = (pbi > 0 && (size_t)pbi < pb_to_prim.size()) ? pb_to_prim[(size_t)pbi] : -1;
        if (pi >= 0) prim_adds[cur_pos[(size_t)pi]++] = {(uint16_t)ai, (uint8_t)j, (uint8_t)k, is_neg};
      }
    }
    for (int j = 0; j < 32; ++j) {
      int pbi = ad.z[j];
      int16_t pi = (pbi > 0 && (size_t)pbi < pb_to_prim.size()) ? pb_to_prim[(size_t)pbi] : -1;
      // Output z enters with opposite sign in sum(op_k) - z = 0!
      if (pi >= 0) prim_adds[cur_pos[(size_t)pi]++] = {(uint16_t)ai, (uint8_t)j, (uint8_t)255, (uint8_t)1};
    }
  }

  wf_energy.assign(np, 0.0f);
  wf_rmask.assign(np, 0);
  in_focal.assign(np, 0);
  is_dirty.assign(np, 0);
  focal_pool.reserve((size_t)opt.focal_cap + 8);
  dirty_prims.reserve(256);
  reset_cube();
}

void WavefrontEngine::reset_cube() {
  for (uint16_t pi : dirty_prims) {
    wf_energy[pi] = 0.0f;
    wf_rmask[pi] = 0;
    in_focal[pi] = 0;
    is_dirty[pi] = 0;
  }
  dirty_prims.clear();
  focal_pool.clear();
  scale = 1.0f;
  root_trail_sz = 0;
  root_captured = false;
  bt_budget_rem = 0;
  confl_seen = 0;
  uniform_flip_counter = 0;
}

bool WavefrontEngine::is_clean() const {
  if (root_captured || root_trail_sz != 0 || bt_budget_rem != 0 || confl_seen != 0 || uniform_flip_counter != 0) return false;
  if (!focal_pool.empty() || !dirty_prims.empty()) return false;
  for (float e : wf_energy) if (e != 0.0f) return false;
  return true;
}

void WavefrontEngine::rescale_if_needed() {
  if (scale < 1e18f) return;
  const float inv = 1.0f / scale;
  for (uint16_t pi : dirty_prims) wf_energy[pi] *= inv;
  scale = 1.0f;
}

void WavefrontEngine::touch_energy(uint16_t pi, float delta, uint8_t alt_bit) {
  if (!is_dirty[pi]) {
    is_dirty[pi] = 1;
    dirty_prims.push_back(pi);
  }
  wf_energy[pi] += delta;
  wf_rmask[pi] |= (uint8_t)(1u << (alt_bit & 7u));
  if (!in_focal[pi]) {
    if ((int)focal_pool.size() < opt.focal_cap) {
      in_focal[pi] = 1;
      focal_pool.push_back(pi);
    } else {
      // Replace minimum-energy entry if this mirror actuator is hotter!
      size_t min_idx = 0;
      float min_e = wf_energy[focal_pool[0]];
      for (size_t i = 1; i < focal_pool.size(); ++i) {
        float e = wf_energy[focal_pool[i]];
        if (e < min_e) { min_e = e; min_idx = i; }
      }
      if (wf_energy[pi] > min_e) {
        in_focal[focal_pool[min_idx]] = 0;
        focal_pool[min_idx] = pi;
        in_focal[pi] = 1;
      }
    }
  }
}

void WavefrontEngine::on_conflict_lits(const std::vector<int> &lits, WavefrontStats &st) {
  if (opt.mode <= 0 || !M) return;
  uint64_t t0 = wf_rdtsc();
  confl_seen++;
  // Exponential decay via scale multiplier (O(1) instead of O(N)!)
  scale /= opt.decay;
  rescale_if_needed();

  int handled = 0;
  for (int lit : lits) {
    int v = (lit < 0) ? -lit : lit;
    if ((size_t)v >= M->var_pb.size()) continue;
    int code = M->var_pb[(size_t)v];
    if (code < 0) continue;
    int pb = code >> 2;
    int16_t pi = (pb > 0 && (size_t)pb < pb_to_prim.size()) ? pb_to_prim[(size_t)pb] : -1;
    if (pi < 0) continue;

    // Direct hit on conflicting primary bit (altitude 0)
    touch_energy((uint16_t)pi, scale, 0);

    // Fink Time-Reversal Mirror: backpropagate along sparse adjoint T^T across conjugate altitudes!
    // (Disabled in ablation mode=3 to isolate modal ordering vs multi-round T^T focusing.)
    if (opt.mode != 3) {
      const AdjointTaps &at = adj[(size_t)pi];
      for (uint8_t i = 0; i < at.n; ++i) {
        float w = (float)at.w_q8[i] * (1.0f / 256.0f);
        touch_energy(at.dst[i], scale * w, at.dstep[i]);
      }
      st.tr_backprops++;
    }
    if (++handled >= 6) break; // L1 budget cap: keep hot-path < 50 ns!
  }
  st.ticks_wf += wf_rdtsc() - t0;
}

void WavefrontEngine::on_backtrack(size_t /*new_level*/) {
  if (opt.mode <= 0) return;
  bt_budget_rem = opt.bt_budget;
}

// Anti-Phase Signed-Delta Cancellation:
// For a dynamic 'x' primary PairBit (d=1, f/g unassigned), compute the net signed
// modular delta of all already-resolved peer 'u' (+1) and 'n' (-1) operands in
// real Adders touching this bit column (plus weight 0.5 for carry-in column j-1).
// Choosing the OPPOSITE sign cancels +2^j - 2^j = 0, quenching carry wave growth!
int WavefrontEngine::compute_antiphase_sign(uint16_t pi, const std::vector<Mask> &mask, bool &used_cancel) const {
  used_cancel = false;
  int net_delta = 0;
  const uint32_t beg = prim_add_begin[pi], end = prim_add_begin[pi + 1];
  for (uint32_t idx = beg; idx < end; ++idx) {
    const AddLink &lk = prim_adds[idx];
    const Adder &ad = M->adders[lk.adder_id];
    const int j = lk.col;
    int col_sum = 0;
    for (int k = 0; k < ad.n; ++k) {
      if (k == lk.op_slot) continue;
      Mask m = mask[(size_t)ad.op[k][j]];
      int sgn = ((ad.neg >> k) & 1u) ? -1 : +1;
      if (m == 0x4) col_sum += 2 * sgn;       // 'u' (+1)
      else if (m == 0x2) col_sum -= 2 * sgn;  // 'n' (-1)
    }
    if (lk.op_slot != 255) {
      Mask zm = mask[(size_t)ad.z[j]];
      if (zm == 0x4) col_sum -= 2; // z enters as -z
      else if (zm == 0x2) col_sum += 2;
    }
    // Also inspect carry-in column j-1 (weight 1 = half of column j)
    if (j > 0) {
      for (int k = 0; k < ad.n; ++k) {
        Mask m = mask[(size_t)ad.op[k][j - 1]];
        int sgn = ((ad.neg >> k) & 1u) ? -1 : +1;
        if (m == 0x4) col_sum += sgn;
        else if (m == 0x2) col_sum -= sgn;
      }
      Mask zm = mask[(size_t)ad.z[j - 1]];
      if (zm == 0x4) col_sum -= 1;
      else if (zm == 0x2) col_sum += 1;
    }
    // Orient relative to this operand's own sign in the adder equation
    net_delta += lk.neg ? -col_sum : col_sum;
  }
  if (net_delta != 0) {
    used_cancel = true;
    // If peer sum is positive (+), choose 'n' (f = 0 => -f); if negative (-), choose 'u' (f = 1 => +f)!
    return (net_delta > 0) ? -1 : +1;
  }
  return 0;
}

// Nonlinear Ch(e, f, g) Wavefront Shutter:
// If pi is E[s][b] selecting Ch(E[s], E[s-1], E[s-2]) at step s+1, and one branch
// carries an active difference (mask == 0x2/0x4/0x6) while the sibling branch is quiet
// (mask in {0x1,0x8,0x9}) and output still admits a difference, steer selector e
// to the QUIET branch (shutting off the differential wave in one decision)!
int WavefrontEngine::compute_ch_shutter_sign(uint16_t pi, const std::vector<Mask> &mask) const {
  const ChLink &cl = prim_ch[pi];
  if (cl.pb_out < 0) return 0;
  Mask mo = mask[(size_t)cl.pb_out];
  if ((mo & 0x6u) == 0u) return 0; // output already forced quiet
  Mask mf = mask[(size_t)cl.pb_f];
  Mask mg = mask[(size_t)cl.pb_g];
  bool f_act = (mf == 0x2u || mf == 0x4u || mf == 0x6u);
  bool g_act = (mg == 0x2u || mg == 0x4u || mg == 0x6u);
  bool f_quiet = ((mf & 0x6u) == 0u) && (mf != 0u);
  bool g_quiet = ((mg & 0x6u) == 0u) && (mg != 0u);
  if (f_act && g_quiet) return -1; // e = 0 selects quiet g!
  if (g_act && f_quiet) return +1; // e = 1 selects quiet f!
  return 0;
}

int WavefrontEngine::decide(const std::vector<int8_t> &val,
                            const std::vector<Mask> &mask,
                            const std::vector<uint32_t> &stamp,
                            const std::vector<int8_t> &dphase,
                            uint32_t cur_trail_sz,
                            WavefrontStats &st,
                            int phase_polarity) {
  if (opt.mode <= 0 || !M) return 0;
  if (!root_captured) {
    root_trail_sz = cur_trail_sz;
    root_captured = true;
  }
  if (bt_budget_rem <= 0 || focal_pool.empty()) return 0;

  uint64_t t0 = wf_rdtsc();
  st.calls++;

  int best_lit = 0;
  int best_kind = 0;  // 1=x_antiphase, 2=d_quell, 3=ch_shutter
  int best_order = 2;
  bool best_used_cancel = false;
  float best_score = -1.0f;

  // Scan compact L1 focal buffer (<= 48 entries -> ~120 ns!)
  for (uint16_t pi : focal_pool) {
    const PrimInfo &info = prims[pi];
    const PairBit &p = M->pb[info.pb];
    const Mask m = mask[info.pb];
    if (__builtin_popcount((unsigned)m) <= 1) continue; // already singleton!

    const float base_e = wf_energy[pi];
    if (base_e <= 0.0f) continue;

    // Multi-round constructive interference bonus:
    // popcount(wf_rmask[pi]) counts distinct downstream altitudes focusing on this mirror!
    const int n_alts = __builtin_popcount((unsigned)wf_rmask[pi]);
    const float mcao_gain = (opt.mode == 3) ? 1.0f : (1.0f + 0.45f * (float)(std::max(0, n_alts - 1)));

    // Keratoconus Zernike / FWI Modal Order Hierarchy:
    // Priority 1 (Order-1 Tilt/Defocus): Dynamic 'x' (level > 0 signed-delta superposition)
    if (m == 0x6u && p.f > 0 && val[(size_t)p.f] == 0 && p.d > 0 && stamp[(size_t)p.d] > root_trail_sz) {
      // LSB carry-root weighting (frequency continuation: low bits tilt more higher bits!)
      float lsb_w = 1.0f + 0.55f * (1.0f - (float)info.bit * (1.0f / 31.0f));
      float score = 3.0f * lsb_w * mcao_gain * base_e;
      if (score > best_score) {
        bool uc = false;
        int sgn = compute_antiphase_sign(pi, mask, uc);
        if (sgn == 0) sgn = compute_ch_shutter_sign(pi, mask);
        if (sgn != 0) {
          if (phase_polarity > 0) {
            sgn = -sgn; // Constructive (Δφ = 0): reinforce carry waves to mine short clash clauses!
          } else if (phase_polarity == 0) {
            // Lukewarm uniform α = 0.5: 50/50 mix of anti-phase and constructive
            if ((uniform_flip_counter++ & 1u) != 0u) sgn = -sgn;
          }
        }
        if (sgn == 0) sgn = (dphase[(size_t)p.f] >= 0) ? +1 : -1;
        best_score = score;
        best_lit = (sgn > 0) ? p.f : -p.f;
        best_kind = 1;
        best_order = 1;
        best_used_cancel = uc && (phase_polarity < 0);
      }
      continue;
    }

    // Priority 2 (Order-3 Nonlinear Ch Wavefront Shutter):
    // When d is already fixed quiet (mask == 0x9) on selector E[s][b], close Ch shutter in 1 decision!
    if (m == 0x9u && info.reg == 1 && p.f > 0 && val[(size_t)p.f] == 0) {
      int sh_sgn = compute_ch_shutter_sign(pi, mask);
      if (sh_sgn != 0) {
        if (phase_polarity > 0) sh_sgn = -sh_sgn; // Constructive clash: open active Ch branch!
        else if (phase_polarity == 0 && (uniform_flip_counter++ & 1u) != 0u) sh_sgn = -sh_sgn;
        float score = 1.8f * mcao_gain * base_e;
        if (score > best_score) {
          best_score = score;
          best_lit = (sh_sgn > 0) ? p.f : -p.f;
          best_kind = 3;
          best_order = 3;
          best_used_cancel = false;
        }
      }
      continue;
    }

    // Priority 3 (Mode 1 only — Multi-Round Constructive-Focus Wavefront Quell):
    // Only when >= 2 distinct downstream rounds constructively interfere onto an open '?' bit
    // (or Order-1 carry root), quell its difference d=0 to stop differential injection across 3 rounds!
    if (opt.mode == 1 && p.d > 0 && val[(size_t)p.d] == 0 && (m & 0x9u) != 0u && n_alts >= 2) {
      float modal_w = (info.order == 1) ? 1.50f : ((info.order == 2) ? 1.15f : 0.70f);
      float score = modal_w * mcao_gain * base_e;
      if (score > best_score) {
        best_score = score;
        best_lit = -p.d; // quell differential wavefront!
        best_kind = 2;
        best_order = info.order;
        best_used_cancel = false;
      }
    }
  }

  st.ticks_wf += wf_rdtsc() - t0;
  if (best_lit != 0) {
    bt_budget_rem--;
    if (best_kind == 1) {
      st.dec_x_antiphase++;
      if (best_used_cancel) st.antiphase_cancels++;
    } else if (best_kind == 2) {
      st.dec_d_quell++;
    } else if (best_kind == 3) {
      st.dec_ch_shutter++;
    }
    if (best_order >= 1 && best_order <= 3) st.dec_order[best_order]++;
  }
  return best_lit;
}

} // namespace shaman
