// seismic_optics.cpp -- Lab B Computational Seismology + Adaptive-Optics + CDACK Engine.
#include "seismic_optics.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace shaman {

static inline uint64_t seis_rdtsc() {
#if defined(__x86_64__) || defined(_M_X64)
  uint32_t lo, hi;
  asm volatile("rdtsc" : "=a"(lo), "=d"(hi));
  return ((uint64_t)hi << 32) | lo;
#else
  return 0;
#endif
}

void SeismicOpticsEngine::init(const Model &model, const SeismicOptions &options) {
  M = &model;
  opt = options;
  prims.clear();
  pb_to_prim.assign(model.pb.size(), -1);
  if (!opt.active()) return;

  const int R = model.steps;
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
  fwd_taps.assign(np, FwdTaps{});
  prim_ch.assign(np, ChLink{});

  auto add_tap = [&](int16_t src, int16_t dst, uint8_t wq8, uint8_t dstep) {
    if (src < 0 || dst < 0 || src == dst) return;
    AdjointTaps &at = adj[(size_t)src];
    bool found = false;
    for (uint8_t i = 0; i < at.n; ++i) {
      if (at.dst[i] == (uint16_t)dst) {
        if (wq8 > at.w_q8[i]) at.w_q8[i] = wq8;
        found = true;
        break;
      }
    }
    if (!found && at.n < 12) {
      at.dst[at.n] = (uint16_t)dst;
      at.w_q8[at.n] = wq8;
      at.dstep[at.n] = dstep;
      at.n++;
    }
    // Register upstream input dst -> downstream target src in fwd_taps[src] for RTM u_fwd!
    FwdTaps &ft = fwd_taps[(size_t)src];
    bool ffound = false;
    for (uint8_t i = 0; i < ft.n; ++i) {
      if (ft.src[i] == (uint16_t)dst) { ffound = true; break; }
    }
    if (!ffound && ft.n < 10) {
      ft.src[ft.n++] = (uint16_t)dst;
    }
  };

  // Sparse Popoff/Fink/Tarantola Adjoint Transmission Matrix T^T & Forward Illumination T
  for (int s = 0; s < R; ++s) {
    const size_t cur = (size_t)s + 4u;
    if (cur >= idxA.size() || cur >= idxE.size()) break;
    for (int b = 0; b < 32; ++b) {
      const int16_t e_cur = idxE[cur][b];
      const int16_t a_cur = idxA[cur][b];
      const int16_t w_cur = idxW[(size_t)s][b];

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

      if (s >= 16 && w_cur >= 0) {
        add_tap(w_cur, idxW[(size_t)(s - 2)][(b + 17) & 31], 105, 1);
        add_tap(w_cur, idxW[(size_t)(s - 2)][(b + 19) & 31], 105, 1);
        if (b + 10 < 32) add_tap(w_cur, idxW[(size_t)(s - 2)][b + 10], 95, 1);
        add_tap(w_cur, idxW[(size_t)(s - 7)][b],             100, 2);
        add_tap(w_cur, idxW[(size_t)(s - 15)][(b + 7) & 31],  90, 3);
        add_tap(w_cur, idxW[(size_t)(s - 15)][(b + 18) & 31], 90, 3);
        add_tap(w_cur, idxW[(size_t)(s - 16)][b],             90, 4);
      }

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

  // Compact CSR prim -> real Adder links for Coulomb signed-delta stress & u_fwd pressure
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
      if (pi >= 0) prim_adds[cur_pos[(size_t)pi]++] = {(uint16_t)ai, (uint8_t)j, (uint8_t)255, (uint8_t)1};
    }
  }

  // Build CDACK 1-2 hop causal DAG reverse definitions for intermediate wires
  const size_t npb = model.pb.size();
  pb_def_col.assign(npb, -1);
  pb_def_add.assign(npb, -1);
  for (size_t c = 0; c < model.cols.size(); ++c) {
    const int out = model.cols[c].out;
    if (out > 0 && (size_t)out < npb && pb_to_prim[(size_t)out] < 0)
      pb_def_col[(size_t)out] = (int32_t)c;
  }
  for (size_t a = 0; a < model.adders.size(); ++a) {
    const Adder &ad = model.adders[a];
    if (ad.virt) continue;
    for (int j = 0; j < 32; ++j) {
      const int32_t tag = (int32_t)(((uint32_t)a << 5) | (uint32_t)j);
      const int pz = ad.z[j];
      if (pz > 0 && (size_t)pz < npb && pb_to_prim[(size_t)pz] < 0 && pb_def_add[(size_t)pz] < 0)
        pb_def_add[(size_t)pz] = tag;
      const int pt = ad.t[j];
      if (pt > 0 && (size_t)pt < npb && pb_to_prim[(size_t)pt] < 0 && pb_def_add[(size_t)pt] < 0)
        pb_def_add[(size_t)pt] = tag;
      if ((ad.hasT >> j) & 1u) {
        const int pT = ad.T[j];
        if (pT > 0 && (size_t)pT < npb && pb_to_prim[(size_t)pT] < 0 && pb_def_add[(size_t)pT] < 0)
          pb_def_add[(size_t)pT] = tag;
      }
    }
  }

  u_bwd.assign(np, 0.0f);
  hypodd_e.assign(np, 0.0f);
  wf_rmask.assign(np, 0);
  in_focal.assign(np, 0);
  is_dirty.assign(np, 0);
  focal_pool.reserve((size_t)opt.focal_cap + 8);
  dirty_prims.reserve(256);

  if (!opt.dump_map_path.empty()) {
    diag_cum_ufwd.assign(np, 0.0f);
    diag_cum_ubwd.assign(np, 0.0f);
    diag_cum_rtm.assign(np, 0.0f);
    diag_hypodd_hits.assign(np, 0);
    diag_trace.reserve(4096);
  }
  reset_cube();
}

void SeismicOpticsEngine::reset_cube() {
  for (uint16_t pi : dirty_prims) {
    u_bwd[pi] = 0.0f;
    hypodd_e[pi] = 0.0f;
    wf_rmask[pi] = 0;
    in_focal[pi] = 0;
    is_dirty[pi] = 0;
  }
  dirty_prims.clear();
  focal_pool.clear();
  prev_confl_n = 0;
  cur_confl_n = 0;
  scale = 1.0f;
  root_trail_sz = 0;
  root_level = 0;
  root_captured = false;
  bt_budget_rem = 0;
  confl_seen = 0;
  reasons_this_confl = 0;
  decs_since_last_cf = 0;
  last_clash_is_swave = false;

  sta = 4.0f;
  lta = 4.0f;
  lbd_slow = 4.0f;
  omori_z[0] = omori_z[1] = omori_z[2] = 0.0f;
  last_n_etas = 0.0f;
  last_sta_lta = 1.0f;
  ema_dec_per_cf = 6.0f;
  active_coulomb = (opt.coulomb_mode == 2) ? 2 : 1;
  last_rst_confl = 0;
  pending_restart = false;

  if (!opt.dump_map_path.empty()) {
    std::fill(diag_cum_ufwd.begin(), diag_cum_ufwd.end(), 0.0f);
    std::fill(diag_cum_ubwd.begin(), diag_cum_ubwd.end(), 0.0f);
    std::fill(diag_cum_rtm.begin(), diag_cum_rtm.end(), 0.0f);
    std::fill(diag_hypodd_hits.begin(), diag_hypodd_hits.end(), 0);
    diag_trace.clear();
  }
}

bool SeismicOpticsEngine::is_clean() const {
  if (root_captured || root_trail_sz != 0 || root_level != 0 || bt_budget_rem != 0) return false;
  if (confl_seen != 0 || reasons_this_confl != 0 || decs_since_last_cf != 0) return false;
  if (prev_confl_n != 0 || cur_confl_n != 0 || pending_restart) return false;
  if (!focal_pool.empty() || !dirty_prims.empty()) return false;
  if (omori_z[0] != 0.0f || omori_z[1] != 0.0f || omori_z[2] != 0.0f) return false;
  for (float e : u_bwd) if (e != 0.0f) return false;
  for (float e : hypodd_e) if (e != 0.0f) return false;
  return true;
}

void SeismicOpticsEngine::rescale_if_needed() {
  if (scale < 1e18f) return;
  const float inv = 1.0f / scale;
  for (uint16_t pi : dirty_prims) {
    u_bwd[pi] *= inv;
    hypodd_e[pi] *= inv;
  }
  scale = 1.0f;
}

void SeismicOpticsEngine::touch_bwd(uint16_t pi, float delta, float dd_delta, uint8_t alt_bit) {
  if (!is_dirty[pi]) {
    is_dirty[pi] = 1;
    dirty_prims.push_back(pi);
  }
  u_bwd[pi] += delta;
  if (dd_delta > 0.0f) hypodd_e[pi] += dd_delta;
  wf_rmask[pi] |= (uint8_t)(1u << (alt_bit & 7u));
  if (!opt.dump_map_path.empty() && pi < diag_cum_ubwd.size()) {
    diag_cum_ubwd[pi] += delta / std::max(1.0f, scale);
  }
  if (!in_focal[pi]) {
    if ((int)focal_pool.size() < opt.focal_cap) {
      in_focal[pi] = 1;
      focal_pool.push_back(pi);
    } else {
      size_t min_idx = 0;
      float min_e = u_bwd[focal_pool[0]];
      for (size_t i = 1; i < focal_pool.size(); ++i) {
        float e = u_bwd[focal_pool[i]];
        if (e < min_e) { min_e = e; min_idx = i; }
      }
      if (u_bwd[pi] > min_e) {
        in_focal[focal_pool[min_idx]] = 0;
        focal_pool[min_idx] = pi;
        in_focal[pi] = 1;
      }
    }
  }
}

void SeismicOpticsEngine::backproject_pb_to_prim(int pb, float weight, bool add_cur_list,
                                                 uint16_t *out_prims, uint8_t &out_n, uint8_t max_out) {
  if (pb <= 0 || (size_t)pb >= M->pb.size()) return;
  auto push_unique = [&](uint16_t pi, float w) {
    touch_bwd(pi, scale * w, 0.0f, 0);
    if (add_cur_list && cur_confl_n < 20) {
      bool ex = false;
      for (uint8_t i = 0; i < cur_confl_n; ++i) if (cur_confl_prims[i] == pi) { ex = true; break; }
      if (!ex) cur_confl_prims[cur_confl_n++] = pi;
    }
    if (out_prims && out_n < max_out) {
      bool ex = false;
      for (uint8_t i = 0; i < out_n; ++i) if (out_prims[i] == pi) { ex = true; break; }
      if (!ex) out_prims[out_n++] = pi;
    }
  };

  int16_t pi = pb_to_prim[(size_t)pb];
  if (pi >= 0) {
    push_unique((uint16_t)pi, weight);
    return;
  }
  if (!opt.uses_cdack_dag()) return;

  // 1-hop causal DAG backprojection: Fn3Col (Sigma0/1, Ch, Maj, s0/1) -> primary inputs
  const int32_t dc = pb_def_col[(size_t)pb];
  if (dc >= 0) {
    const Fn3Col &c = M->cols[(size_t)dc];
    for (int k = 0; k < 3; ++k) {
      const int ipb = c.in[k];
      if (ipb > 0 && (size_t)ipb < pb_to_prim.size() && pb_to_prim[(size_t)ipb] >= 0) {
        push_unique((uint16_t)pb_to_prim[(size_t)ipb], weight * 0.55f);
      }
    }
    return;
  }
  // 2-hop causal DAG backprojection: Adder T / carries t[j], T[j] -> primary operands
  const int32_t da = pb_def_add[(size_t)pb];
  if (da >= 0) {
    const uint32_t ai = (uint32_t)da >> 5;
    const int j = da & 31;
    const Adder &ad = M->adders[ai];
    for (int k = 0; k < ad.n; ++k) {
      const int opb = ad.op[k][j];
      if (opb <= 0 || (size_t)opb >= pb_to_prim.size()) continue;
      int16_t opi = pb_to_prim[(size_t)opb];
      if (opi >= 0) {
        push_unique((uint16_t)opi, weight * 0.45f);
      } else {
        const int32_t dc2 = pb_def_col[(size_t)opb];
        if (dc2 >= 0) {
          const Fn3Col &c2 = M->cols[(size_t)dc2];
          for (int q = 0; q < 3; ++q) {
            const int ipb = c2.in[q];
            if (ipb > 0 && (size_t)ipb < pb_to_prim.size() && pb_to_prim[(size_t)ipb] >= 0) {
              push_unique((uint16_t)pb_to_prim[(size_t)ipb], weight * 0.25f);
            }
          }
        }
      }
    }
  }
}

void SeismicOpticsEngine::on_conflict_lits(const std::vector<int> &lits, bool is_s_wave, SeismicStats &st) {
  if (!opt.active() || !M) return;
  const uint64_t t0 = seis_rdtsc();
  last_clash_is_swave = is_s_wave;
  if (is_s_wave) st.s_wave_confls++;
  else st.p_wave_confls++;

  if (!opt.uses_decide()) {
    st.ticks_seismic += seis_rdtsc() - t0;
    return;
  }

  scale /= opt.decay;
  rescale_if_needed();

  // Extract conflict primaries (direct or 1-2 hop CDACK backprojection)
  uint16_t c_prims[16];
  uint8_t c_n = 0;
  int handled = 0;
  for (int lit : lits) {
    int v = (lit < 0) ? -lit : lit;
    if ((size_t)v >= M->var_pb.size()) continue;
    int code = M->var_pb[(size_t)v];
    if (code < 0) continue;
    int pb = code >> 2;
    if (pb <= 0 || (size_t)pb >= pb_to_prim.size()) continue;

    if (pb_to_prim[(size_t)pb] >= 0) {
      uint16_t pi = (uint16_t)pb_to_prim[(size_t)pb];
      bool dup = false;
      for (uint8_t i = 0; i < c_n; ++i) if (c_prims[i] == pi) { dup = true; break; }
      if (!dup && c_n < 16) c_prims[c_n++] = pi;
      if (++handled >= 8) break;
    } else if (opt.uses_cdack_dag()) {
      backproject_pb_to_prim(pb, 0.85f, true, c_prims, c_n, 16);
      if (++handled >= 8) break;
    }
  }

  // hypoDD Double-Difference Conflict Relocation (Waldhauser & Ellsworth 2000):
  // Compare C_k (c_prims) vs C_{k-1} (prev_confl_prims). Shared prefix bits represent the
  // common crustal velocity path; novel bits C_k \ C_{k-1} pinpoint the migrating hypocenter!
  int n_shared = 0, n_novel = 0;
  bool is_novel[16];
  for (uint8_t i = 0; i < c_n; ++i) {
    bool in_prev = false;
    for (uint8_t j = 0; j < prev_confl_n; ++j) {
      if (prev_confl_prims[j] == c_prims[i]) { in_prev = true; break; }
    }
    is_novel[i] = !in_prev;
    if (in_prev) n_shared++;
    else n_novel++;
  }
  const bool use_hypodd = (opt.rtm_mode > 0) && (n_shared > 0) && (n_novel > 0);
  if (use_hypodd) {
    st.hypodd_relocations++;
    st.hypodd_shared_canceled += (uint64_t)n_shared;
  }

  for (uint8_t i = 0; i < c_n; ++i) {
    const uint16_t pi = c_prims[i];
    const float mult = use_hypodd ? (is_novel[i] ? 2.15f : 0.45f) : 1.0f;
    const float dd_add = (use_hypodd && is_novel[i]) ? (scale * 1.50f) : 0.0f;
    touch_bwd(pi, scale * mult, dd_add, 0);

    if (use_hypodd && is_novel[i] && !opt.dump_map_path.empty() && pi < diag_hypodd_hits.size()) {
      diag_hypodd_hits[pi]++;
    }
    // Also record in cur_confl_prims for immediate post-backtrack CDACK/Coulomb dyn-x closure
    if (cur_confl_n < 20) {
      bool ex = false;
      for (uint8_t k = 0; k < cur_confl_n; ++k) if (cur_confl_prims[k] == pi) { ex = true; break; }
      if (!ex) cur_confl_prims[cur_confl_n++] = pi;
    }

    // Adjoint Time-Reversal Mirror backpropagation through T^T
    // (Active for Coulomb/MCAO and RTM; skipped only in pure standalone CDACK mode)
    if (opt.coulomb_mode > 0 || opt.rtm_mode > 0) {
      const AdjointTaps &at = adj[(size_t)pi];
      for (uint8_t t = 0; t < at.n; ++t) {
        const float w = (float)at.w_q8[t] * (1.0f / 256.0f) * mult;
        const float dd_w = (use_hypodd && is_novel[i]) ? (scale * w * 0.65f) : 0.0f;
        touch_bwd(at.dst[t], scale * w, dd_w, at.dstep[t]);
      }
      st.tr_backprops++;
    }
  }

  // Shift C_k -> C_{k-1} for next double-difference relocation
  prev_confl_n = c_n;
  for (uint8_t i = 0; i < c_n; ++i) prev_confl_prims[i] = c_prims[i];

  st.ticks_seismic += seis_rdtsc() - t0;
}

void SeismicOpticsEngine::on_reason_lits(const std::vector<int> &lits, int hint_adder, int hint_delta,
                                         int hint_ew, int hint_fn3, int hint_col,
                                         const std::vector<Mask> &mask, SeismicStats &st) {
  if (!opt.uses_cdack_dag() || !M) return;
  if (opt.reason_cap > 0 && (int)reasons_this_confl >= opt.reason_cap) return;
  const uint64_t t0 = seis_rdtsc();
  reasons_this_confl++;
  st.cdack_reason_bumps++;

  const float base_w = (lits.size() <= 10) ? 1.35f : ((lits.size() <= 24) ? 0.95f : 0.65f);
  const size_t nv = M->var_pb.size();
  const size_t nl = lits.size();
  const size_t lim_l = std::min(nl, (size_t)5);
  uint8_t dummy_n = 0;
  for (size_t i = 0; i < lim_l; ++i) {
    const int lit = lits[i];
    const int v = (lit < 0) ? -lit : lit;
    if (v > 0 && (size_t)v < nv) {
      const int code = M->var_pb[(size_t)v];
      if (code >= 0) backproject_pb_to_prim(code >> 2, base_w, true, nullptr, dummy_n, 0);
    }
  }
  if (nl > lim_l) {
    const int lit = lits.back();
    const int v = (lit < 0) ? -lit : lit;
    if (v > 0 && (size_t)v < nv) {
      const int code = M->var_pb[(size_t)v];
      if (code >= 0) backproject_pb_to_prim(code >> 2, base_w * 1.15f, true, nullptr, dummy_n, 0);
    }
  }

  // Backproject unassigned bottleneck operands at hint column
  if (hint_adder >= 0 && (size_t)hint_adder < M->adders.size() && hint_col >= 0 && hint_col < 32) {
    const Adder &ad = M->adders[(size_t)hint_adder];
    for (int k = 0; k < ad.n; ++k) {
      const int opb = ad.op[k][hint_col];
      if (opb > 0 && __builtin_popcount((unsigned)mask[(size_t)opb]) > 1)
        backproject_pb_to_prim(opb, 0.70f * base_w, true, nullptr, dummy_n, 0);
    }
    const int zp = ad.z[hint_col];
    if (zp > 0 && __builtin_popcount((unsigned)mask[(size_t)zp]) > 1)
      backproject_pb_to_prim(zp, 0.70f * base_w, true, nullptr, dummy_n, 0);
  } else if (hint_delta >= 0 && (size_t)hint_delta < M->deltas.size() && hint_col >= 0 && hint_col < 32) {
    const DeltaRel &dr = M->deltas[(size_t)hint_delta];
    for (int k = 0; k < dr.n; ++k) {
      const int opb = dr.op[k][hint_col];
      if (opb > 0 && __builtin_popcount((unsigned)mask[(size_t)opb]) > 1)
        backproject_pb_to_prim(opb, 0.80f * base_w, true, nullptr, dummy_n, 0);
    }
  } else if (hint_ew >= 0 && (size_t)hint_ew < M->ews.size() && hint_col >= 0 && hint_col < 32) {
    const EwRel &er = M->ews[(size_t)hint_ew];
    for (int k = 0; k < 6; ++k) {
      const int opb = er.op[k][hint_col];
      if (opb > 0 && __builtin_popcount((unsigned)mask[(size_t)opb]) > 1)
        backproject_pb_to_prim(opb, 0.80f * base_w, true, nullptr, dummy_n, 0);
    }
    const int zp = er.z[hint_col];
    if (zp > 0 && __builtin_popcount((unsigned)mask[(size_t)zp]) > 1)
      backproject_pb_to_prim(zp, 0.80f * base_w, true, nullptr, dummy_n, 0);
  } else if (hint_fn3 >= 0 && (size_t)hint_fn3 < M->cols.size()) {
    const Fn3Col &c = M->cols[(size_t)hint_fn3];
    for (int k = 0; k < 3; ++k) {
      const int ipb = c.in[k];
      if (ipb > 0 && __builtin_popcount((unsigned)mask[(size_t)ipb]) > 1)
        backproject_pb_to_prim(ipb, 0.85f * base_w, true, nullptr, dummy_n, 0);
    }
  }
  st.ticks_seismic += seis_rdtsc() - t0;
}

void SeismicOpticsEngine::on_backtrack(size_t /*new_level*/) {
  if (!opt.active() || !root_captured) return;
  bt_budget_rem = opt.bt_budget;
  reasons_this_confl = 0;
  // Keep only the most recent 14 primaries in cur_confl_prims (rolling conflict frontier)
  if (cur_confl_n > 14) {
    const uint8_t drop = (uint8_t)(cur_confl_n - 14);
    for (uint8_t i = 0; i < 14; ++i) cur_confl_prims[i] = cur_confl_prims[i + drop];
    cur_confl_n = 14;
  }
}

void SeismicOpticsEngine::on_learn_clause(int lbd, int size, size_t cur_level, SeismicStats &st) {
  if (!opt.needs_learner()) return;
  const uint64_t t0 = seis_rdtsc();
  confl_seen++;

  // 1. Update rolling decisions-per-conflict wave envelope
  const float dpc = (float)std::min<uint32_t>(decs_since_last_cf, 64u);
  ema_dec_per_cf = 0.93f * ema_dec_per_cf + 0.07f * dpc;
  decs_since_last_cf = 0;
  st.last_ema_dpc = (double)ema_dec_per_cf;

  // 2. STA/LTA P-vs-S Wave Characteristic Function (Allen 1978)
  const float eff_lbd = (float)std::max(1, lbd);
  const float cf_sig = eff_lbd
                     + (last_clash_is_swave ? 2.0f : 0.0f)
                     + (dpc <= 2.0f ? 1.5f : 0.0f);
  if (confl_seen <= 8) {
    sta = 0.70f * sta + 0.30f * cf_sig;
    lta = 0.85f * lta + 0.15f * cf_sig;
    lbd_slow = 0.85f * lbd_slow + 0.15f * eff_lbd;
  } else {
    sta = 0.88f * sta + 0.12f * cf_sig;
    lta = 0.993f * lta + 0.007f * cf_sig;
    lbd_slow = 0.985f * lbd_slow + 0.015f * eff_lbd;
  }
  const float r_stalta = sta / (lta + 1e-5f);
  last_sta_lta = r_stalta;
  if ((double)r_stalta > st.max_sta_lta) st.max_sta_lta = (double)r_stalta;

  // 3. 3-Mode Markovian ETAS / Omori-Utsu Criticality Model (Ogata 1988; Utsu 1995)
  // Power-law kernel (dt + c)^{-1.1} approximated in O(1) via tau = {4, 24, 144} conflicts.
  static constexpr float DEC[3] = {0.77880078f, 0.95918946f, 0.99307957f}; // exp(-1/4, -1/24, -1/144)
  static constexpr float WGT[3] = {0.55f, 0.30f, 0.15f};
  static constexpr float MU_BG  = 0.35f;
  static constexpr float K0     = 0.22f;

  const float excess_lbd = std::max(0.0f, eff_lbd - lbd_slow);
  const float mag = 0.35f * excess_lbd
                  + (last_clash_is_swave ? 0.40f : 0.0f)
                  + (dpc <= 1.0f ? 0.35f : 0.0f);
  const float jump = K0 * std::min(4.0f, std::exp(0.55f * std::min(mag, 4.0f)) - 1.0f);
  float exc_sum = 0.0f;
  for (int m = 0; m < 3; ++m) {
    omori_z[m] = DEC[m] * omori_z[m] + jump;
    exc_sum += WGT[m] * omori_z[m];
  }
  const float n_etas = exc_sum / (MU_BG + exc_sum + 1e-6f);
  last_n_etas = n_etas;
  if ((double)n_etas > st.max_n_etas) st.max_n_etas = (double)n_etas;

  if (n_etas >= 0.65f) st.etas_swarm_confls++;
  else if (n_etas <= 0.35f) st.etas_calm_confls++;

  // 4. Optical/Seismic Bistability Hysteresis Controller (when coulomb_mode == 3)
  // Physically calibrated on live decisions-per-conflict wave envelope + ETAS criticality:
  //   Open SAT corridor: ema_dec_per_cf >= 2.5 -> Stress Shadow (Delta-CFS < 0, Anti-Phase)
  //   Dense UNSAT shear swarm: ema_dec_per_cf < 1.85 && n_etas > 0.55 -> Positive Stress Lobe (Delta-CFS > 0)
  if (opt.coulomb_mode == 3 && confl_seen >= 20) {
    const int prev_m = active_coulomb;
    if (active_coulomb == 1) {
      if (ema_dec_per_cf < 1.85f && n_etas > 0.55f) {
        active_coulomb = 2;
      }
    } else {
      if (ema_dec_per_cf > 2.50f) {
        active_coulomb = 1;
      }
    }
    if (active_coulomb != prev_m) st.bistable_switches++;
  }
  st.last_bistable_state = active_coulomb;

  // 5. STA/LTA + ETAS Criticality Restart Gate
  // Only trigger surgical restart when genuinely trapped in a low-progress supercritical swarm
  // (protects productive open SAT corridors from premature restarts!)
  uint8_t trig_rst = 0;
  if (opt.etas_restart > 0 && root_captured) {
    const uint64_t min_gap = (opt.etas_min_gap > 0) ? (uint64_t)opt.etas_min_gap
                                                    : ((opt.etas_restart == 2) ? 24ULL : 48ULL);
    const float th_etas = (opt.etas_theta_hi > 0.0f) ? opt.etas_theta_hi
                                                     : ((opt.etas_restart == 2) ? 0.62f : 0.72f);
    const float th_sta  = (opt.sta_lta_trig > 0.0f)  ? opt.sta_lta_trig
                                                     : ((opt.etas_restart == 2) ? 1.12f : 1.22f);
    const bool stalled_swarm = (opt.etas_restart == 2) ? (ema_dec_per_cf < 3.5f) : (ema_dec_per_cf < 2.2f);
    if (confl_seen >= (uint64_t)opt.etas_warmup
        && (confl_seen - last_rst_confl) >= min_gap
        && n_etas >= th_etas
        && r_stalta >= th_sta
        && stalled_swarm
        && cur_level > root_level + 2) {
      pending_restart = true;
      trig_rst = 1;
    }
  }

  // Optional diagnostic trace capture (zero cost when dump_map_path is empty)
  if (!opt.dump_map_path.empty() && diag_trace.size() < 4000) {
    diag_trace.push_back({confl_seen, lbd, size, (uint8_t)(last_clash_is_swave ? 1 : 0),
                          r_stalta, n_etas, ema_dec_per_cf, (int8_t)active_coulomb, trig_rst});
  }

  last_clash_is_swave = false;
  st.ticks_seismic += seis_rdtsc() - t0;
}

bool SeismicOpticsEngine::should_force_restart(size_t cur_level, size_t &target_level, SeismicStats &st) {
  if (!pending_restart) return false;
  pending_restart = false;
  if (!root_captured || cur_level <= root_level + 2) return false;
  last_rst_confl = confl_seen;
  // Reset fast Omori burst mode after escaping the swarm (keep slow background memory)
  omori_z[0] *= 0.25f;
  omori_z[1] *= 0.60f;
  st.etas_restarts++;
  target_level = root_level;
  return true;
}

// Compute exact local Coulomb signed-delta shear stress (net_delta) AND active forward
// carry pressure (fwd_pressure) across real Adders touching primary bit pi.
void SeismicOpticsEngine::compute_adder_stress(uint16_t pi, const std::vector<Mask> &mask,
                                               int &net_delta, float &fwd_pressure) const {
  net_delta = 0;
  fwd_pressure = 0.0f;
  const uint32_t beg = prim_add_begin[pi], end = prim_add_begin[pi + 1];
  for (uint32_t idx = beg; idx < end; ++idx) {
    const AddLink &lk = prim_adds[idx];
    const Adder &ad = M->adders[lk.adder_id];
    const int j = lk.col;
    int col_sum = 0;
    for (int k = 0; k < ad.n; ++k) {
      if (k == lk.op_slot) continue;
      const Mask m = mask[(size_t)ad.op[k][j]];
      const int sgn = ((ad.neg >> k) & 1u) ? -1 : +1;
      if (m == 0x4u) { col_sum += 2 * sgn; fwd_pressure += 1.0f; }
      else if (m == 0x2u) { col_sum -= 2 * sgn; fwd_pressure += 1.0f; }
      else if (m == 0x6u) { fwd_pressure += 0.75f; }
    }
    if (lk.op_slot != 255) {
      const Mask zm = mask[(size_t)ad.z[j]];
      if (zm == 0x4u) { col_sum -= 2; fwd_pressure += 1.0f; }
      else if (zm == 0x2u) { col_sum += 2; fwd_pressure += 1.0f; }
      else if (zm == 0x6u) { fwd_pressure += 0.75f; }
    }
    if (j > 0) {
      for (int k = 0; k < ad.n; ++k) {
        const Mask m = mask[(size_t)ad.op[k][j - 1]];
        const int sgn = ((ad.neg >> k) & 1u) ? -1 : +1;
        if (m == 0x4u) { col_sum += sgn; fwd_pressure += 0.5f; }
        else if (m == 0x2u) { col_sum -= sgn; fwd_pressure += 0.5f; }
        else if (m == 0x6u) { fwd_pressure += 0.35f; }
      }
      const Mask zm = mask[(size_t)ad.z[j - 1]];
      if (zm == 0x4u) { col_sum -= 1; fwd_pressure += 0.5f; }
      else if (zm == 0x2u) { col_sum += 1; fwd_pressure += 0.5f; }
      else if (zm == 0x6u) { fwd_pressure += 0.35f; }
    }
    net_delta += lk.neg ? -col_sum : col_sum;
  }
}

// Compute O(1) Forward Wavefield illumination u_fwd(t, b) for Claerbout RTM imaging:
// combines local adder carry pressure with active dynamic differential upstream inputs in T.
float SeismicOpticsEngine::compute_u_fwd(uint16_t pi, const std::vector<Mask> &mask,
                                         const std::vector<uint32_t> &stamp, float adder_pressure) const {
  float uf = 0.25f + adder_pressure;
  const FwdTaps &ft = fwd_taps[(size_t)pi];
  for (uint8_t i = 0; i < ft.n; ++i) {
    const PrimInfo &up = prims[ft.src[i]];
    const Mask um = mask[up.pb];
    if (um == 0x2u || um == 0x4u || um == 0x6u) {
      const PairBit &upb = M->pb[up.pb];
      const bool dyn = (upb.d > 0 && stamp[(size_t)upb.d] > root_trail_sz);
      uf += dyn ? 1.15f : 0.45f;
    }
  }
  return uf;
}

// Ch(e, f, g) Coulomb selector steering:
//   mode_coulomb == 1 (Stress Shadow): steer e to QUIET branch (suppresses diff wave)
//   mode_coulomb == 2 (Positive Lobe): steer e to ACTIVE branch (transmits diff wave into adder)
int SeismicOpticsEngine::compute_ch_sign(uint16_t pi, const std::vector<Mask> &mask, int mode_coulomb) const {
  if (opt.ch_mode == 2) return 0;
  if (opt.ch_mode == 1 && mode_coulomb == 2) return 0;
  const ChLink &cl = prim_ch[pi];
  if (cl.pb_out < 0) return 0;
  const Mask mo = mask[(size_t)cl.pb_out];
  if ((mo & 0x6u) == 0u) return 0;
  const Mask mf = mask[(size_t)cl.pb_f];
  const Mask mg = mask[(size_t)cl.pb_g];
  const bool f_act = (mf == 0x2u || mf == 0x4u || mf == 0x6u);
  const bool g_act = (mg == 0x2u || mg == 0x4u || mg == 0x6u);
  const bool f_quiet = ((mf & 0x6u) == 0u) && (mf != 0u);
  const bool g_quiet = ((mg & 0x6u) == 0u) && (mg != 0u);
  if (mode_coulomb == 1) {
    if (f_act && g_quiet) return -1; // e=0 selects quiet g
    if (g_act && f_quiet) return +1; // e=1 selects quiet f
  } else if (mode_coulomb == 2) {
    if (f_act && g_quiet) return +1; // e=1 transmits active f into positive stress lobe!
    if (g_act && f_quiet) return -1; // e=0 transmits active g into positive stress lobe!
  }
  return 0;
}

int SeismicOpticsEngine::decide(const std::vector<int8_t> &val,
                                const std::vector<Mask> &mask,
                                const std::vector<uint32_t> &stamp,
                                const std::vector<int8_t> &dphase,
                                uint32_t cur_trail_sz,
                                size_t cur_level,
                                SeismicStats &st) {
  if (!opt.active() || !M) return 0;
  if (!root_captured) {
    root_trail_sz = cur_trail_sz;
    root_level = cur_level;
    root_captured = true;
  }
  decs_since_last_cf++;
  if (!opt.uses_decide() || bt_budget_rem <= 0) return 0;
  if (focal_pool.empty() && cur_confl_n == 0) return 0;

  const uint64_t t0 = seis_rdtsc();
  st.calls++;

  const int eff_coulomb = (opt.coulomb_mode == 3) ? active_coulomb : opt.coulomb_mode;

  int best_lit = 0;
  int best_kind = 0;   // 1=x_shadow, 2=x_lobe, 3=x_saved, 4=ch_shutter, 5=ch_transmit
  bool best_active_coulomb = false;
  bool best_fresnel = false;
  float best_score = -1.0f;
  uint16_t best_pi = 0;
  float best_uf = 0.0f;

  // Build candidate scan list: compact L1 focal_pool + cur_confl_prims (deduplicated via tiny flag check)
  uint16_t scan_list[72];
  int n_scan = 0;
  for (uint16_t pi : focal_pool) {
    if (n_scan < 72) scan_list[n_scan++] = pi;
  }
  for (uint8_t i = 0; i < cur_confl_n; ++i) {
    const uint16_t pi = cur_confl_prims[i];
    if (!in_focal[pi] && n_scan < 72) scan_list[n_scan++] = pi;
  }

  for (int si = 0; si < n_scan; ++si) {
    const uint16_t pi = scan_list[si];
    const PrimInfo &info = prims[pi];
    const PairBit &p = M->pb[info.pb];
    const Mask m = mask[info.pb];
    if (__builtin_popcount((unsigned)m) <= 1) continue;

    const float base_bwd = u_bwd[pi];
    if (base_bwd <= 0.0f) continue;

    const int n_alts = __builtin_popcount((unsigned)wf_rmask[pi]);
    const float mcao_gain = (opt.coulomb_mode > 0 || opt.rtm_mode > 0)
                            ? (1.0f + 0.45f * (float)std::max(0, n_alts - 1))
                            : 1.0f;

    // Priority 1: Dynamic 'x' (level > 0 signed-delta superposition)
    if (m == 0x6u && p.f > 0 && val[(size_t)p.f] == 0 && p.d > 0 && stamp[(size_t)p.d] > root_trail_sz) {
      int net_delta = 0;
      float add_press = 0.0f;
      if (eff_coulomb > 0 || opt.rtm_mode > 0) {
        compute_adder_stress(pi, mask, net_delta, add_press);
      }

      // Claerbout RTM Zero-Lag Imaging Score + hypoDD hypocenter sharpness
      float field_score = base_bwd * mcao_gain;
      float uf = 0.0f;
      bool has_fresnel = false;
      if (opt.rtm_mode > 0) {
        uf = compute_u_fwd(pi, mask, stamp, add_press);
        const float rtm_img = (uf * base_bwd) / std::sqrt(uf + 1.0f);
        const float dd_ratio = hypodd_e[pi] / (base_bwd + 1e-12f);
        const float dd_boost = 1.0f + 0.35f * std::min(1.5f, dd_ratio);
        field_score = rtm_img * mcao_gain * dd_boost;
        has_fresnel = (uf > 1.25f);
        if (!opt.dump_map_path.empty() && pi < diag_cum_rtm.size()) {
          diag_cum_ufwd[pi] += uf;
          diag_cum_rtm[pi] += rtm_img / std::max(1.0f, scale);
        }
      }

      // LSB carry-root frequency weighting
      const float lsb_w = 1.0f + 0.55f * (1.0f - (float)info.bit * (1.0f / 31.0f));
      // Constructive positive-lobe mode prioritizes higher existing Coulomb stress |net_delta|!
      const float stress_w = (eff_coulomb == 2 && net_delta != 0)
                             ? (1.0f + 0.15f * (float)std::min(6, std::abs(net_delta)))
                             : 1.0f;
      // Extra recency boost if directly in cur_confl_prims (CDACK fast frontier)
      float rec_w = 1.0f;
      if (opt.uses_cdack_dag()) {
        for (uint8_t k = 0; k < cur_confl_n; ++k) {
          if (cur_confl_prims[k] == pi) { rec_w = 1.65f; break; }
        }
      }
      const float score = 3.0f * lsb_w * stress_w * rec_w * field_score;
      if (score > best_score) {
        int sgn = 0;
        bool act_c = false;
        int kind = 3;
        if (eff_coulomb == 1) {
          // Stress Shadow (Delta-CFS < 0): Anti-phase cancellation!
          kind = 1;
          if (net_delta != 0) {
            sgn = (net_delta > 0) ? -1 : +1;
            act_c = true;
          }
          if (sgn == 0) sgn = compute_ch_sign(pi, mask, 1);
        } else if (eff_coulomb == 2) {
          // Positive Coulomb Stress Lobe (Delta-CFS > 0): Constructive in-phase stacking!
          kind = 2;
          if (net_delta != 0) {
            sgn = (net_delta > 0) ? +1 : -1;
            act_c = true;
          }
          if (sgn == 0) sgn = compute_ch_sign(pi, mask, 2);
        }
        if (sgn == 0) sgn = (dphase[(size_t)p.f] >= 0) ? +1 : -1;

        best_score = score;
        best_lit = (sgn > 0) ? p.f : -p.f;
        best_kind = kind;
        best_active_coulomb = act_c;
        best_fresnel = has_fresnel;
        best_pi = pi;
        best_uf = uf;
      }
      continue;
    }

    // Priority 2: Nonlinear Ch(e, f, g) Coulomb Shutter / Wave Transmitter
    if (eff_coulomb > 0 && m == 0x9u && info.reg == 1 && p.f > 0 && val[(size_t)p.f] == 0) {
      const int ch_sgn = compute_ch_sign(pi, mask, eff_coulomb);
      if (ch_sgn != 0) {
        float field_score = base_bwd * mcao_gain;
        bool has_fresnel = false;
        float uf = 0.0f;
        if (opt.rtm_mode > 0) {
          int nd = 0; float ap = 0.0f;
          compute_adder_stress(pi, mask, nd, ap);
          uf = compute_u_fwd(pi, mask, stamp, ap);
          field_score = ((uf * base_bwd) / std::sqrt(uf + 1.0f)) * mcao_gain;
          has_fresnel = (uf > 1.25f);
        }
        const float score = 1.8f * field_score;
        if (score > best_score) {
          best_score = score;
          best_lit = (ch_sgn > 0) ? p.f : -p.f;
          best_kind = (eff_coulomb == 1) ? 4 : 5;
          best_active_coulomb = false;
          best_fresnel = has_fresnel;
          best_pi = pi;
          best_uf = uf;
        }
      }
      continue;
    }
  }

  (void)best_pi;
  (void)best_uf;
  st.ticks_seismic += seis_rdtsc() - t0;
  if (best_lit != 0) {
    bt_budget_rem--;
    if (best_fresnel) st.rtm_fresnel_decs++;
    if (best_kind == 1) {
      st.dec_x_shadow++;
      if (best_active_coulomb) st.antiphase_cancels++;
    } else if (best_kind == 2) {
      st.dec_x_lobe++;
      if (best_active_coulomb) st.constructive_stacks++;
    } else if (best_kind == 3) {
      st.dec_x_saved++;
    } else if (best_kind == 4) {
      st.dec_ch_shutter++;
    } else if (best_kind == 5) {
      st.dec_ch_transmit++;
    }
  }
  return best_lit;
}

void SeismicOpticsEngine::dump_diagnostics(const SeismicStats &st) const {
  if (opt.dump_map_path.empty() || !M) return;
  FILE *f = fopen(opt.dump_map_path.c_str(), "w");
  if (!f) return;
  fprintf(f, "{\n");
  fprintf(f, "  \"steps\": %d,\n", M->steps);
  fprintf(f, "  \"stats\": {\"calls\": %llu, \"x_shadow\": %llu, \"x_lobe\": %llu, \"x_saved\": %llu, "
             "\"cancels\": %llu, \"stacks\": %llu, \"rtm_fresnel\": %llu, \"hypodd_reloc\": %llu, "
             "\"hypodd_canceled\": %llu, \"bistable_sw\": %llu, \"etas_rst\": %llu, "
             "\"s_wave\": %llu, \"p_wave\": %llu},\n",
          (unsigned long long)st.calls, (unsigned long long)st.dec_x_shadow,
          (unsigned long long)st.dec_x_lobe, (unsigned long long)st.dec_x_saved,
          (unsigned long long)st.antiphase_cancels, (unsigned long long)st.constructive_stacks,
          (unsigned long long)st.rtm_fresnel_decs, (unsigned long long)st.hypodd_relocations,
          (unsigned long long)st.hypodd_shared_canceled, (unsigned long long)st.bistable_switches,
          (unsigned long long)st.etas_restarts, (unsigned long long)st.s_wave_confls,
          (unsigned long long)st.p_wave_confls);

  // Aggregate per-(step, bit) maps over primary registers (A, E, W)
  const int R = M->steps;
  std::vector<std::array<float, 32>> map_rtm((size_t)R), map_ubwd((size_t)R), map_ufwd((size_t)R);
  std::vector<std::array<uint32_t, 32>> map_dd((size_t)R);
  for (int s = 0; s < R; ++s) {
    map_rtm[(size_t)s].fill(0.0f);
    map_ubwd[(size_t)s].fill(0.0f);
    map_ufwd[(size_t)s].fill(0.0f);
    map_dd[(size_t)s].fill(0);
  }
  for (size_t pi = 0; pi < prims.size(); ++pi) {
    const int s = prims[pi].step;
    const int b = prims[pi].bit;
    if (s >= 0 && s < R && b >= 0 && b < 32) {
      map_rtm[(size_t)s][b] += diag_cum_rtm[pi];
      map_ubwd[(size_t)s][b] += diag_cum_ubwd[pi];
      map_ufwd[(size_t)s][b] += diag_cum_ufwd[pi];
      map_dd[(size_t)s][b] += diag_hypodd_hits[pi];
    }
  }
  auto write_mat_f = [&](const char *name, const std::vector<std::array<float, 32>> &mat) {
    fprintf(f, "  \"%s\": [", name);
    for (int s = 0; s < R; ++s) {
      if (s) fprintf(f, ",");
      fprintf(f, "[");
      for (int b = 0; b < 32; ++b) fprintf(f, "%s%.4f", b ? "," : "", (double)mat[(size_t)s][b]);
      fprintf(f, "]");
    }
    fprintf(f, "],\n");
  };
  write_mat_f("map_rtm", map_rtm);
  write_mat_f("map_ubwd", map_ubwd);
  write_mat_f("map_ufwd", map_ufwd);

  fprintf(f, "  \"map_hypodd\": [");
  for (int s = 0; s < R; ++s) {
    if (s) fprintf(f, ",");
    fprintf(f, "[");
    for (int b = 0; b < 32; ++b) fprintf(f, "%s%u", b ? "," : "", map_dd[(size_t)s][b]);
    fprintf(f, "]");
  }
  fprintf(f, "],\n");

  fprintf(f, "  \"trace\": [");
  for (size_t i = 0; i < diag_trace.size(); ++i) {
    const auto &tp = diag_trace[i];
    fprintf(f, "%s{\"cf\":%llu,\"lbd\":%d,\"sz\":%d,\"sw\":%u,\"stalta\":%.3f,\"etas\":%.3f,\"dpc\":%.2f,\"cm\":%d,\"rst\":%u}",
            i ? "," : "", (unsigned long long)tp.cf, tp.lbd, tp.size, (unsigned)tp.is_s_wave,
            (double)tp.sta_lta, (double)tp.n_etas, (double)tp.ema_dpc, (int)tp.bistable_mode, (unsigned)tp.restarted);
  }
  fprintf(f, "]\n}\n");
  fclose(f);
}

} // namespace shaman
