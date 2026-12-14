// carry_knife.cpp -- Live Algebraic Causal Conflict-Backprojection &
// Theorem-Pruned 2-Hop 4BP Carry-Automaton Lookahead ("Carry-Knife" v2).
#include "shaprop.hpp"
#include <algorithm>
#include <cstring>
#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#endif

namespace shaman {

static inline uint64_t ck_ticks() {
#if defined(__x86_64__) || defined(_M_X64)
  return __rdtsc();
#elif defined(__aarch64__)
  uint64_t v; asm volatile("mrs %0, cntvct_el0" : "=r"(v)); return v;
#else
  return 0;
#endif
}

void ShaProp::ck_init() {
  if (ck.initialized) return;
  ck.initialized = true;
  const size_t npb = M.pb.size();
  ck.pb_prim_id.assign(npb, -1);
  ck.prim_to_pb.clear();
  ck.pb_def_col.assign(npb, -1);
  ck.pb_def_add.assign(npb, -1);

  auto reg_prim = [&](int pb) {
    if (pb > 0 && (size_t) pb < npb && ck.pb_prim_id[(size_t) pb] < 0) {
      ck.pb_prim_id[(size_t) pb] = (int16_t) ck.prim_to_pb.size();
      ck.prim_to_pb.push_back((uint16_t) pb);
    }
  };

  const int R = M.steps;
  for (int k = 0; k < R + 4; ++k) {
    for (int j = 0; j < 32; ++j) {
      reg_prim(M.A[(size_t) k][j]);
      reg_prim(M.E[(size_t) k][j]);
    }
  }
  for (int i = 0; i < R; ++i) {
    for (int j = 0; j < 32; ++j) reg_prim(M.W[(size_t) i][j]);
  }
  ck.n_prim = (uint32_t) ck.prim_to_pb.size();

  // Map every derived Fn3Col output (sigma0/1, Ch, Maj, s0/1) back to its defining Fn3Col.
  for (size_t c = 0; c < M.cols.size(); ++c) {
    const int out = M.cols[c].out;
    if (out > 0 && (size_t) out < npb && ck.pb_prim_id[(size_t) out] < 0) {
      ck.pb_def_col[(size_t) out] = (int32_t) c;
    }
  }

  // Map T[i][j] and real adder carries t[j]/T[j] back to their defining (adder_id, col).
  for (size_t a = 0; a < M.adders.size(); ++a) {
    const Adder &ad = M.adders[a];
    if (ad.virt) continue;
    for (int j = 0; j < 32; ++j) {
      const int32_t tag = (int32_t) (((uint32_t) a << 5) | (uint32_t) j);
      const int pz = ad.z[j];
      if (pz > 0 && (size_t) pz < npb && ck.pb_prim_id[(size_t) pz] < 0 && ck.pb_def_add[(size_t) pz] < 0)
        ck.pb_def_add[(size_t) pz] = tag;
      const int pt = ad.t[j];
      if (pt > 0 && (size_t) pt < npb && ck.pb_prim_id[(size_t) pt] < 0 && ck.pb_def_add[(size_t) pt] < 0)
        ck.pb_def_add[(size_t) pt] = tag;
      if ((ad.hasT >> j) & 1u) {
        const int pT = ad.T[j];
        if (pT > 0 && (size_t) pT < npb && ck.pb_prim_id[(size_t) pT] < 0 && ck.pb_def_add[(size_t) pT] < 0)
          ck.pb_def_add[(size_t) pT] = tag;
      }
    }
  }

  // Compact L1-resident heat table (~16 KB for 4096 primary PairBits!)
  ck.prim_heat.assign(ck.n_prim, 0.0f);
  ck.prim_in_hot.assign(ck.n_prim, 0);
  ck.hot_pool.reserve(CarryKnifeState::HOT_CAP);
  ck.last_confl_pbs.reserve(20);
  ck.reset_cube();
}

void ShaProp::ck_reset() {
  if (!ck.initialized) ck_init();
  else ck.reset_cube();
}

void ShaProp::ck_backproject_pb(int pb, float weight, bool record_recent) {
  if (pb <= 0 || (size_t) pb >= M.pb.size()) return;
  if (ck.pb_prim_id[(size_t) pb] >= 0) {
    const Mask m = mask[(size_t) pb];
    const float mult = (m == 0x6u) ? 1.4f : ((m == 0xFu || m == 0x9u) ? 1.15f : 1.0f);
    ck.bump_primary(pb, weight * mult);
    if (record_recent) ck.record_last_confl_pb(pb);
    return;
  }
  const int32_t def_c = ck.pb_def_col[(size_t) pb];
  if (def_c >= 0) {
    const FastFn3Col &fc = fcols[(size_t) def_c];
    for (int k = 0; k < 3; ++k) {
      const int ipb = (int) fc.p[k];
      if (ipb > 0 && ck.pb_prim_id[(size_t) ipb] >= 0) {
        const float bonus = (__builtin_popcount((unsigned) mask[(size_t) ipb]) > 1) ? 1.3f : 0.6f;
        ck.bump_primary(ipb, weight * 0.55f * bonus);
        if (record_recent) ck.record_last_confl_pb(ipb);
      }
    }
    return;
  }
  const int32_t def_a = ck.pb_def_add[(size_t) pb];
  if (def_a >= 0) {
    const uint32_t a = (uint32_t) def_a >> 5;
    const int j = def_a & 31;
    const FastAdder &fa = fadders[a];
    const FastAdder::Col &col = fa.col[j];
    for (int k = 0; k < fa.n; ++k) {
      const int opb = (int) col.op[k];
      if (opb <= 0) continue;
      if (ck.pb_prim_id[(size_t) opb] >= 0) {
        ck.bump_primary(opb, weight * 0.45f);
        if (record_recent) ck.record_last_confl_pb(opb);
      } else {
        const int32_t dc2 = ck.pb_def_col[(size_t) opb];
        if (dc2 >= 0) {
          const FastFn3Col &fc = fcols[(size_t) dc2];
          for (int q = 0; q < 3; ++q) {
            const int ipb = (int) fc.p[q];
            if (ipb > 0 && ck.pb_prim_id[(size_t) ipb] >= 0) {
              ck.bump_primary(ipb, weight * 0.25f);
              if (record_recent) ck.record_last_confl_pb(ipb);
            }
          }
        }
      }
    }
  }
}

void ShaProp::ck_on_reason(const Desc &d, const std::vector<int> &clause_lits) {
  if (opt.ck.reason_cap > 0 && (int) ck.reasons_this_confl >= opt.ck.reason_cap) return;
  const uint64_t t0 = ck_ticks();
  if (!ck.had_reason_since_bt && opt.ck.min_jump > 0) ck.last_confl_pbs.clear();
  ck.had_reason_since_bt = true;
  ck.reasons_this_confl++;
  stats.ck.reason_bumps++;

  // Lightweight O(1)-capped causal backprojection (avoids scanning 36+ lits on every chain reason!)
  const float base_w = (clause_lits.size() <= 10) ? 1.5f : ((clause_lits.size() <= 24) ? 1.0f : 0.7f);
  const size_t nv = M.var_pb.size();
  const size_t nl = clause_lits.size();
  // Always backproject the propagated target literal (last) + up to 6 key reason literals
  const size_t lim_l = std::min(nl, (size_t) 6);
  for (size_t i = 0; i < lim_l; ++i) {
    const int lit = clause_lits[i];
    const int v = lit < 0 ? -lit : lit;
    if (v > 0 && (size_t) v < nv) {
      const int code = M.var_pb[(size_t) v];
      if (code >= 0) ck_backproject_pb(code >> 2, base_w, true);
    }
  }
  if (nl > lim_l) {
    const int lit = clause_lits.back();
    const int v = lit < 0 ? -lit : lit;
    if (v > 0 && (size_t) v < nv) {
      const int code = M.var_pb[(size_t) v];
      if (code >= 0) ck_backproject_pb(code >> 2, base_w * 1.2f, true);
    }
  }

  // Directly backproject unassigned bottleneck operands at the reason's hint column
  if (d.type == RD_ADD && d.id < fadders.size()) {
    const FastAdder &fa = fadders[d.id];
    const int j = (int) d.col;
    if (j >= 0 && j < 32) {
      const FastAdder::Col &col = fa.col[j];
      for (int k = 0; k < fa.n; ++k) {
        const int opb = (int) col.op[k];
        if (opb > 0 && __builtin_popcount((unsigned) mask[(size_t) opb]) > 1)
          ck_backproject_pb(opb, 0.75f * base_w, true);
      }
      if (col.z > 0 && __builtin_popcount((unsigned) mask[(size_t) col.z]) > 1)
        ck_backproject_pb((int) col.z, 0.75f * base_w, true);
    }
  } else if (d.type == RD_DELTA && d.id < fdeltas.size()) {
    const FastDelta &fd = fdeltas[d.id];
    const int j = (int) d.col;
    if (j >= 0 && j < 32) {
      const FastDelta::Col &col = fd.col[j];
      for (int k = 0; k < fd.n; ++k) {
        const int opb = (int) col.op[k];
        if (opb > 0 && __builtin_popcount((unsigned) mask[(size_t) opb]) > 1)
          ck_backproject_pb(opb, 0.85f * base_w, true);
      }
    }
  } else if (d.type == RD_FN3 && d.id < fcols.size()) {
    const FastFn3Col &fc = fcols[d.id];
    for (int k = 0; k < 3; ++k) {
      const int ipb = (int) fc.p[k];
      if (ipb > 0 && __builtin_popcount((unsigned) mask[(size_t) ipb]) > 1)
        ck_backproject_pb(ipb, 0.90f * base_w, true);
    }
  }
  stats.ck.ticks += ck_ticks() - t0;
}

void ShaProp::ck_on_conflict_adder(uint32_t a, int /*lo*/, int hi) {
  if (a >= fadders.size() || hi < 0 || hi >= 32) return;
  const uint64_t t0 = ck_ticks();
  ck.had_reason_since_bt = true;
  const FastAdder &fa = fadders[a];
  for (int j = std::max(0, hi - 1); j <= hi; ++j) {
    const FastAdder::Col &col = fa.col[j];
    for (int k = 0; k < fa.n; ++k) ck_backproject_pb((int) col.op[k], 1.3f, true);
    ck_backproject_pb((int) col.z, 1.3f, true);
  }
  stats.ck.ticks += ck_ticks() - t0;
}

void ShaProp::ck_on_conflict_delta(uint32_t d, int /*lo*/, int hi) {
  if (d >= fdeltas.size() || hi < 0 || hi >= 32) return;
  const uint64_t t0 = ck_ticks();
  ck.had_reason_since_bt = true;
  const FastDelta &fd = fdeltas[d];
  for (int j = std::max(0, hi - 1); j <= hi; ++j) {
    const FastDelta::Col &col = fd.col[j];
    for (int k = 0; k < fd.n; ++k) ck_backproject_pb((int) col.op[k], 1.4f, true);
  }
  stats.ck.ticks += ck_ticks() - t0;
}

void ShaProp::ck_on_backtrack(size_t old_level, size_t new_level, int popped_dec_var) {
  const uint64_t t0 = ck_ticks();
  ck.bt_count++;
  ck.decisions_since_bt = 0;
  ck.spine_used_since_bt = 0;
  ck.last_bt_level = new_level;
  ck.last_bt_jump = (old_level > new_level) ? (old_level - new_level) : 0;

  if (!ck.had_reason_since_bt && popped_dec_var > 0 && (size_t) popped_dec_var < M.var_pb.size()) {
    if (opt.ck.min_jump > 0) ck.last_confl_pbs.clear();
    const int code = M.var_pb[(size_t) popped_dec_var];
    if (code >= 0) ck_backproject_pb(code >> 2, 0.85f, true);
  }
  ck.had_reason_since_bt = false;
  ck.reasons_this_confl = 0;

  ck.heat_inc *= (float) opt.ck.decay_inv;
  ck.rescale_if_needed();

  if (ck.last_confl_pbs.size() > 14) {
    ck.last_confl_pbs.erase(ck.last_confl_pbs.begin(),
                            ck.last_confl_pbs.begin() + (ptrdiff_t) (ck.last_confl_pbs.size() - 14));
  }
  stats.ck.ticks += ck_ticks() - t0;
}

// ===========================================================================
// Theorem-Pruned, Read-Only, Zero-Allocation 2-Hop 4BP Cross-Constraint Probe
//
// Exact Theorem: At cb_propagate() fixed point, every single Adder & DeltaRel
// is arc-consistent in isolation. Because all operands of every SHA-256 Adder
// and DeltaRel are distinct PairBits, a single-literal tightening on `pb` can
// NEVER fail in Hop-2 unless Hop-1 (Fn3Col) prunes at least one peer PairBit
// (ndiff >= 1), AND ONLY in Adders/Deltas touched by d_pb[0..ndiff-1]!
// When `fl_only == true` and `ndiff == 0`, we exit in ~15 ns touching 0 Adders!
// ===========================================================================
CarryKnifeProbeRes ShaProp::ck_probe_lit(int pb, int role, bool pos, bool fl_only) const {
  CarryKnifeProbeRes out{};
  const Mask * __restrict__ msk = mask.data();
  const Mask m_old = msk[(size_t) pb];
  Mask m_new = m_old & ROLE_MASK[role][pos ? 1 : 0];
  if (__builtin_expect(!m_new, 0)) {
    out.conflict = true;
    return out;
  }
  if (m_new == m_old) return out;

  out.bit_prune = (uint32_t) (__builtin_popcount((unsigned) m_old) - __builtin_popcount((unsigned) m_new));

  uint16_t d_pb[24];
  Mask d_mask[24];
  int ndiff = 0;

  auto add_diff = [&](uint16_t p, Mask nm) -> bool {
    if (p == (uint16_t) pb) {
      m_new &= nm;
      return m_new != 0;
    }
    for (int i = 0; i < ndiff; ++i) {
      if (d_pb[i] == p) {
        d_mask[i] &= nm;
        return d_mask[i] != 0;
      }
    }
    if (ndiff < 24) {
      d_pb[ndiff] = p;
      d_mask[ndiff] = nm;
      ndiff++;
    }
    return true;
  };

  auto eff_mask = [&](uint32_t p) -> Mask {
    if (p == (uint32_t) pb) return m_new;
    for (int i = 0; i < ndiff; ++i)
      if (d_pb[i] == (uint16_t) p) return d_mask[i];
    return msk[p];
  };

  // --- HOP 1: L1-resident Fn3Col bit-slices (Ch, Maj, Sigma0/1, s0/1) (~15 ns total) ---
  {
    const PbUseSpan s0 = pb_use[(size_t) pb], s1 = pb_use[(size_t) pb + 1];
    for (uint32_t i = s0.cb; i < s1.cb; ++i) {
      const uint32_t c = pb_col[i];
      const FastFn3Col &fc = fcols[c];
      const Mask ma = eff_mask(fc.p[0]);
      const Mask mb = eff_mask(fc.p[1]);
      const Mask mc = eff_mask(fc.p[2]);
      const Mask mo = eff_mask(fc.p[3]);
      const unsigned r = fn3_eval_fast((int) fcol_fn[c], ma, mb, mc, mo);
      if (__builtin_expect(!r, 0)) {
        out.conflict = true;
        return out;
      }
      const Mask cm[4] = {ma, mb, mc, mo};
      for (int k = 0; k < 4; ++k) {
        const Mask nk = (Mask) ((r >> (4 * k)) & 0xFu);
        if (nk != cm[k]) {
          out.bit_prune += (uint32_t) (__builtin_popcount((unsigned) cm[k]) - __builtin_popcount((unsigned) nk));
          if (!add_diff(fc.p[k], nk)) {
            out.conflict = true;
            return out;
          }
        }
      }
    }
  }

  // EXACT THEOREM SHORT-CIRCUIT: if fl_only and Hop-1 pruned 0 peers, a single-var
  // change on pb CANNOT violate any arc-consistent Adder or DeltaRel! Exit in ~15 ns!
  if (fl_only && ndiff == 0) return out;
  out.hit_hop2 = (ndiff > 0);

  uint16_t t_add[16];
  uint32_t t_acols[16];
  int n_tadd = 0;
  auto mark_tadd = [&](uint16_t a, int j, bool existing_only) {
    const uint32_t jb = 1u << j;
    for (int i = 0; i < n_tadd; ++i) {
      if (t_add[i] == a) { t_acols[i] |= jb; return; }
    }
    if (!existing_only && n_tadd < 16) {
      t_add[n_tadd] = a;
      t_acols[n_tadd] = jb;
      n_tadd++;
    }
  };

  uint16_t t_del[16];
  uint32_t t_dcols[16];
  int n_tdel = 0;
  auto mark_tdel = [&](uint16_t d, int j, bool existing_only) {
    const uint32_t jb = 1u << j;
    for (int i = 0; i < n_tdel; ++i) {
      if (t_del[i] == d) { t_dcols[i] |= jb; return; }
    }
    if (!existing_only && n_tdel < 16) {
      t_del[n_tdel] = d;
      t_dcols[n_tdel] = jb;
      n_tdel++;
    }
  };

  auto mark_uses_of = [&](uint32_t p, bool existing_only) {
    const PbUseSpan s0 = pb_use[p], s1 = pb_use[p + 1];
    for (uint32_t i = s0.ab; i < s1.ab; ++i) {
      const uint32_t u = pb_add[i];
      mark_tadd((uint16_t) (u >> 5), (int) (u & 31), existing_only);
    }
    if (!fdeltas.empty()) {
      const uint32_t db = pb_delta_begin[p], de = pb_delta_begin[p + 1];
      for (uint32_t i = db; i < de; ++i) {
        const uint32_t u = pb_delta[i];
        mark_tdel((uint16_t) (u >> 5), (int) (u & 31), existing_only);
      }
    }
  };

  // --- HOP 1b: Cascade primary peers pruned in Hop 1 and collect d_pb-touched Adders/Deltas ---
  const int ndiff_h1 = ndiff;
  for (int di = 0; di < ndiff_h1; ++di) {
    const uint16_t q = d_pb[di];
    mark_uses_of((uint32_t) q, false);
    if (ck.pb_prim_id[(size_t) q] >= 0) {
      const PbUseSpan s0 = pb_use[(size_t) q], s1 = pb_use[(size_t) q + 1];
      for (uint32_t i = s0.cb; i < s1.cb; ++i) {
        const uint32_t c = pb_col[i];
        const FastFn3Col &fc = fcols[c];
        const Mask ma = eff_mask(fc.p[0]);
        const Mask mb = eff_mask(fc.p[1]);
        const Mask mc = eff_mask(fc.p[2]);
        const Mask mo = eff_mask(fc.p[3]);
        const unsigned r = fn3_eval_fast((int) fcol_fn[c], ma, mb, mc, mo);
        if (__builtin_expect(!r, 0)) {
          out.conflict = true;
          return out;
        }
        const Mask cm[4] = {ma, mb, mc, mo};
        for (int k = 0; k < 4; ++k) {
          const Mask nk = (Mask) ((r >> (4 * k)) & 0xFu);
          if (nk != cm[k]) {
            out.bit_prune += (uint32_t) (__builtin_popcount((unsigned) cm[k]) - __builtin_popcount((unsigned) nk));
            if (!add_diff(fc.p[k], nk)) {
              out.conflict = true;
              return out;
            }
          }
        }
      }
    }
  }
  for (int di = ndiff_h1; di < ndiff; ++di) mark_uses_of((uint32_t) d_pb[di], false);

  // For fl_only: merge pb ONLY into Adders/Deltas ALREADY touched by d_pb (zero wasted scans!).
  // For scoring modes (!fl_only): include pb's own Adders/Deltas too so carry_drop is exact.
  mark_uses_of((uint32_t) pb, fl_only);

  // --- HOP 2a: Joint Cross-Constraint Adder Carry-Automaton Evaluation ---
  for (int ti = 0; ti < n_tadd; ++ti) {
    const uint32_t a = t_add[ti];
    const uint32_t cm = t_acols[ti];
    const FastAdder &fa = fadders[a];
    const ChainDirty &cd = cdirty[a];
    const ChainState &cs = chain[a];
    const uint32_t dirt = cd.dirty | cd.fdirty | cd.bneed;
    const bool clean = (dirt == 0u);
    if (fl_only && !clean) continue;

    int j0 = __builtin_ctz(cm);
    const int j_hi = 31 - __builtin_clz(cm);
    const int j_end = std::min(31, j_hi + 4);

    if (!clean) {
      const uint32_t fbad = cd.dirty | cd.fdirty;
      if (fbad) {
        const int f0 = __builtin_ctz(fbad);
        if (f0 < j0) j0 = f0;
      }
    }

    uint64_t f = cs.F[j0];
    const uint32_t recomp_mask = clean ? cm : (cm | cd.dirty);
    const int n = fa.n;
    const uint8_t neg = fa.neg;

    for (int j = j0; j <= j_end; ++j) {
      uint64_t Pj, OKj;
      if ((recomp_mask >> j) & 1u) {
        const FastAdder::Col &c = fa.col[j];
        uint64_t S = 1;
        if (!neg) {
          if (n >= 2) {
            S = TAB.sum2[eff_mask(c.op[0]) | ((unsigned) eff_mask(c.op[1]) << 4)];
            for (int k = 2; k < n; ++k) S = sum_add(S, eff_mask(c.op[k]));
          } else {
            for (int k = 0; k < n; ++k) S = sum_add(S, eff_mask(c.op[k]));
          }
        } else {
          for (int k = 0; k < n; ++k) {
            Mask mk = eff_mask(c.op[k]);
            if ((neg >> k) & 1u) mk = REV4[mk];
            S = sum_add(S, mk);
          }
        }
        Pj = S;
        OKj = ok_totals(eff_mask(c.z), eff_mask(c.t), eff_mask(c.T));
      } else {
        Pj = cs.P[j];
        OKj = cs.OK[j];
      }
      f = step_fwd(f, Pj, OKj);
      if (__builtin_expect(!f, 0)) {
        out.conflict = true;
        return out;
      }
      if (clean) {
        const uint64_t alive = f & cs.A[j + 1];
        if (__builtin_expect(!alive, 0)) {
          out.conflict = true;
          return out;
        }
        if (!fl_only) {
          const uint64_t old_alive = cs.F[j + 1] & cs.A[j + 1];
          if (alive != old_alive) {
            const int oc = __builtin_popcountll(old_alive);
            const int nc = __builtin_popcountll(alive);
            if (nc < oc && oc > 0)
              out.carry_drop += (uint32_t) (((oc - nc) * 64) / oc);
          }
        }
        if (f == cs.F[j + 1] && j >= j_hi) break;
      }
    }
  }

  // --- HOP 2b: Joint Cross-Constraint Lean-4 Signed-Delta Evaluation ---
  for (int ti = 0; ti < n_tdel; ++ti) {
    const uint32_t d = t_del[ti];
    const uint32_t cm = t_dcols[ti];
    const FastDelta &fd = fdeltas[d];
    const ChainDirty &cd = ddirty[d];
    const DeltaState &ds = dstate[d];
    const uint32_t dirt = cd.dirty | cd.fdirty | cd.bneed;
    const bool clean = (dirt == 0u);
    if (fl_only && !clean) continue;

    int j0 = __builtin_ctz(cm);
    const int j_hi = 31 - __builtin_clz(cm);
    const int j_end = std::min(31, j_hi + 4);

    if (!clean) {
      const uint32_t fbad = cd.dirty | cd.fdirty;
      if (fbad) {
        const int f0 = __builtin_ctz(fbad);
        if (f0 < j0) j0 = f0;
      }
    }

    uint64_t f = ds.F[j0];
    const uint32_t recomp_mask = clean ? cm : (cm | cd.dirty);
    const int n = fd.n;
    const uint16_t neg = fd.neg;

    for (int j = j0; j <= j_end; ++j) {
      uint64_t Sj;
      if ((recomp_mask >> j) & 1u) {
        const FastDelta::Col &c = fd.col[j];
        Sj = 1ULL << 10;
        for (int k = 0; k < n; ++k) {
          const Mask mk = eff_mask(c.op[k]);
          const uint8_t dm = ((neg >> k) & 1u) ? CK_DMASK_NEG[mk] : CK_DMASK_POS[mk];
          Sj = ck_dm_add(Sj, dm);
        }
      } else {
        Sj = ds.S[j];
      }
      f = ck_delta_step_fwd(f, Sj);
      if (__builtin_expect(!f, 0)) {
        out.conflict = true;
        return out;
      }
      if (clean) {
        const uint64_t alive = f & ds.A[j + 1];
        if (__builtin_expect(!alive, 0)) {
          out.conflict = true;
          return out;
        }
        if (!fl_only) {
          const uint64_t old_alive = ds.F[j + 1] & ds.A[j + 1];
          if (alive != old_alive) {
            const int oc = __builtin_popcountll(old_alive);
            const int nc = __builtin_popcountll(alive);
            if (nc < oc && oc > 0)
              out.carry_drop += (uint32_t) (((oc - nc) * 64) / oc);
          }
        }
        if (f == ds.F[j + 1] && j >= j_hi) break;
      }
    }
  }

  return out;
}

static inline int ck_pick_pb_var(const Model &M, const std::vector<int8_t> &val, int pb, int &out_role) {
  const PairBit &p = M.pb[(size_t) pb];
  const size_t nv = val.size();
  auto ok = [&](int v) -> bool {
    return v > 0 && (size_t) v < nv && M.var_pb[(size_t) v] >= 0 && val[(size_t) v] == 0;
  };
  if (ok(p.d)) { out_role = 2; return p.d; }
  if (ok(p.f)) { out_role = 0; return p.f; }
  if (ok(p.g)) { out_role = 1; return p.g; }
  return 0;
}

int ShaProp::ck_decide() {
  if (opt.ck.mode <= 0) return 0;

  // Capture exact root + cube-assumption trail watermark on the FIRST cb_decide() of each cube!
  // Works identically in CLI mode and /dev/shm daemon S->assume() mode!
  if (__builtin_expect(!ck.root_trail_captured, 0)) {
    ck.root_trail_captured = true;
    ck.root_trail_sz = trail_sz;
  }

  if (ck.hot_pool.empty()) return 0;

  const uint64_t t0 = ck_ticks();
  stats.ck.calls++;
  ck.call_counter++;
  const uint32_t d_since_bt = ck.decisions_since_bt++;

  const bool in_post_bt = (opt.ck.post_bt_window <= 0) || ((int) d_since_bt < opt.ck.post_bt_window);
  const bool in_shallow = ((int) lim.size() <= opt.ck.shallow_depth)
                          && (opt.ck.stride <= 1 || (ck.call_counter % (uint32_t) opt.ck.stride) == 0u);
  if (!in_post_bt && !in_shallow) {
    stats.ck.ticks += ck_ticks() - t0;
    return 0;
  }

  // Helper: 20-ns zero-probing live dynamic (level > 0) causal 'x'-sign closure on last_confl_pbs.
  auto try_fast_dyn_xsign = [&]() -> int {
    if ((int) ck.spine_used_since_bt >= opt.ck.spine_budget) return 0;
    if (opt.ck.min_jump > 0 && (int) ck.last_bt_jump < opt.ck.min_jump && ck.last_bt_level > 0) return 0;
    int best_v = 0;
    float best_h = -1.0f;
    const size_t nv = val.size();
    for (uint16_t rpb : ck.last_confl_pbs) {
      if (mask[(size_t) rpb] != 0x6u) continue;
      const PairBit &p = M.pb[(size_t) rpb];
      if (p.d <= 0 || stamp[(size_t) p.d] <= ck.root_trail_sz) continue; // skip static root/cube 'x'!
      const int fv = (p.f > 0 && (size_t) p.f < nv && M.var_pb[(size_t) p.f] >= 0 && val[(size_t) p.f] == 0) ? p.f : 0;
      if (!fv) continue;
      const float h = ck.heat_of_pb((int) rpb);
      if (h > best_h) { best_h = h; best_v = fv; }
    }
    if (!best_v) return 0;
    ck.spine_used_since_bt++;
    stats.ck.xsign_decs++;
    return (dphase[(size_t) best_v] > 0) ? best_v : -best_v;
  };

  // Helper (Modes 6, 7, 8): 30-ns zero-probing dynamic Ch(e,f,g) selector absorption on last_confl_pbs.
  // Absorbs a dynamically created active difference on f or g (when the sibling branch is quiet
  // and Ch output still admits a difference) by setting selector e to select the quiet branch!
  auto try_fast_ch_absorb = [&]() -> int {
    if ((int) ck.spine_used_since_bt >= opt.ck.spine_budget) return 0;
    const size_t nv = val.size();
    for (uint16_t rpb : ck.last_confl_pbs) {
      const Mask m = mask[(size_t) rpb];
      if ((m & 0x9u) != 0u || m == 0u) continue; // only active diff ('x','u','n')
      const PairBit &p = M.pb[(size_t) rpb];
      if (p.d <= 0 || stamp[(size_t) p.d] <= ck.root_trail_sz) continue;
      const PbUseSpan s0 = pb_use[(size_t) rpb], s1 = pb_use[(size_t) rpb + 1];
      for (uint32_t i = s0.cb; i < s1.cb; ++i) {
        const uint32_t ci = pb_col[i];
        if (fcol_fn[ci] != FN_CH) continue;
        const FastFn3Col &fc = fcols[ci];
        if (fc.p[1] != rpb && fc.p[2] != rpb) continue;
        if ((mask[(size_t) fc.p[3]] & 0x6u) == 0u) continue; // Ch output already quiet
        const uint16_t other = (fc.p[1] == rpb) ? fc.p[2] : fc.p[1];
        if ((mask[(size_t) other] & 0x6u) != 0u) continue;   // sibling branch not quiet -> can't absorb
        const uint16_t epb = fc.p[0];
        if (epb == 0 || (mask[(size_t) epb] & 0x6u) != 0u) continue; // only clean '=' selector e
        const int ef = M.pb[(size_t) epb].f;
        if (ef > 0 && (size_t) ef < nv && M.var_pb[(size_t) ef] >= 0 && val[(size_t) ef] == 0) {
          ck.spine_used_since_bt++;
          stats.ck.xsign_decs++;
          if (opt.ck.phase_mode == 2) return (fc.p[1] == rpb) ? -ef : ef;
          return (dphase[(size_t) ef] > 0) ? ef : -ef;
        }
      }
    }
    return 0;
  };

  // Helper (Modes 7, 8): 30-ns zero-probing dynamic Maj(a,b,c) sibling absorption on last_confl_pbs.
  // If one input has a dynamic active diff, a second input is concrete ('0' or '1'), and the third
  // input is '-' (d=0, f unassigned) while Maj output still admits a diff: setting the third input
  // equal to the concrete sibling immediately absorbs the difference (Maj(x, v, v) = v => dMaj=0)!
  auto try_fast_maj_absorb = [&]() -> int {
    if ((int) ck.spine_used_since_bt >= opt.ck.spine_budget) return 0;
    const size_t nv = val.size();
    for (uint16_t rpb : ck.last_confl_pbs) {
      const Mask m = mask[(size_t) rpb];
      if ((m & 0x9u) != 0u || m == 0u) continue;
      const PairBit &p = M.pb[(size_t) rpb];
      if (p.d <= 0 || stamp[(size_t) p.d] <= ck.root_trail_sz) continue;
      const PbUseSpan s0 = pb_use[(size_t) rpb], s1 = pb_use[(size_t) rpb + 1];
      for (uint32_t i = s0.cb; i < s1.cb; ++i) {
        const uint32_t ci = pb_col[i];
        if (fcol_fn[ci] != FN_MAJ) continue;
        const FastFn3Col &fc = fcols[ci];
        if ((mask[(size_t) fc.p[3]] & 0x6u) == 0u) continue; // Maj output already quiet
        int slot = -1;
        if (fc.p[0] == rpb) slot = 0;
        else if (fc.p[1] == rpb) slot = 1;
        else if (fc.p[2] == rpb) slot = 2;
        if (slot < 0) continue;
        const uint16_t u = fc.p[(slot + 1) % 3];
        const uint16_t w = fc.p[(slot + 2) % 3];
        const Mask mu = mask[(size_t) u], mw = mask[(size_t) w];
        uint16_t target_pb = 0;
        int want_sign = 0;
        if ((mu == 0x1u || mu == 0x8u) && mw == 0x9u) {
          target_pb = w;
          want_sign = (mu == 0x8u) ? 1 : -1;
        } else if ((mw == 0x1u || mw == 0x8u) && mu == 0x9u) {
          target_pb = u;
          want_sign = (mw == 0x8u) ? 1 : -1;
        } else continue;
        const int tf = M.pb[(size_t) target_pb].f;
        if (tf > 0 && (size_t) tf < nv && M.var_pb[(size_t) tf] >= 0 && val[(size_t) tf] == 0) {
          ck.spine_used_since_bt++;
          stats.ck.xsign_decs++;
          if (opt.ck.phase_mode == 2) return (want_sign > 0) ? tf : -tf;
          return (dphase[(size_t) tf] > 0) ? tf : -tf;
        }
      }
    }
    return 0;
  };

  // Mode 5: Pure zero-probing live dynamic 'x'-sign closure (~20 ns/call!)
  if (opt.ck.mode == 5) {
    const int lit = try_fast_dyn_xsign();
    stats.ck.ticks += ck_ticks() - t0;
    return lit;
  }

  // Mode 8: Pure zero-probing live dynamic 'x'-sign + Ch & Maj differential absorption!
  if (opt.ck.mode == 8) {
    int lit = try_fast_dyn_xsign();
    if (!lit) lit = try_fast_ch_absorb();
    if (!lit) lit = try_fast_maj_absorb();
    stats.ck.ticks += ck_ticks() - t0;
    return lit;
  }

  // Decide whether this call should run the 2-hop FL probe round (strided + deep-jump / shallow triggers).
  const bool run_probe = (opt.ck.bt_stride <= 1)
                         || ((ck.bt_count % (uint64_t) opt.ck.bt_stride) == 0ULL && d_since_bt == 0u)
                         || (ck.last_bt_jump >= 4u && d_since_bt == 0u)
                         || ((int) lim.size() <= 3 && in_shallow);

  if (!run_probe) {
    int lit = 0;
    if (opt.ck.mode == 3 || opt.ck.mode == 4 || opt.ck.mode == 6 || opt.ck.mode == 7) lit = try_fast_dyn_xsign();
    if (!lit && (opt.ck.mode == 6 || opt.ck.mode == 7)) lit = try_fast_ch_absorb();
    if (!lit && opt.ck.mode == 7) lit = try_fast_maj_absorb();
    stats.ck.ticks += ck_ticks() - t0;
    return lit;
  }

  struct HotCand {
    uint16_t pb;
    int var;
    int role;
    bool is_dyn_x;
    float heat;
  };
  HotCand cands[CarryKnifeState::HOT_CAP];
  int nc = 0;
  for (uint16_t pb : ck.hot_pool) {
    int role = 0;
    const int v = ck_pick_pb_var(M, val, (int) pb, role);
    if (!v) continue;
    const PairBit &p = M.pb[(size_t) pb];
    const bool is_dyn_x = (mask[(size_t) pb] == 0x6u) && (p.d > 0) && (stamp[(size_t) p.d] > ck.root_trail_sz);
    const float h = ck.heat_of_pb((int) pb) * (is_dyn_x ? 1.5f : 1.0f);
    cands[nc++] = {pb, v, role, is_dyn_x, h};
  }
  if (nc == 0) {
    stats.ck.ticks += ck_ticks() - t0;
    return 0;
  }

  const int k_lim = std::min(nc, std::max(1, opt.ck.probe_k));
  if (nc > k_lim) {
    std::nth_element(cands, cands + k_lim, cands + nc,
                     [](const HotCand &a, const HotCand &b) { return a.heat > b.heat; });
  }
  std::sort(cands, cands + k_lim,
            [](const HotCand &a, const HotCand &b) { return a.heat > b.heat; });

  stats.ck.probe_rounds++;

  // Modes 1, 3, 6, 7 use clean-only theorem-pruned FL-only probing (ultra-fast!).
  const bool fl_only = (opt.ck.mode == 1 || opt.ck.mode == 3 || opt.ck.mode == 6 || opt.ck.mode == 7);

  int fl_lit = 0;
  int best_var = 0;
  int best_lit = 0;
  uint64_t best_score = 0;

  for (int i = 0; i < k_lim; ++i) {
    const HotCand &c = cands[i];
    stats.ck.lits_probed++;
    const CarryKnifeProbeRes rp = ck_probe_lit((int) c.pb, c.role, true, fl_only);
    const CarryKnifeProbeRes rn = ck_probe_lit((int) c.pb, c.role, false, fl_only);
    if (rp.hit_hop2) stats.ck.hop2_entered++;
    if (rn.hit_hop2) stats.ck.hop2_entered++;

    if (rp.conflict || rn.conflict) {
      stats.ck.fl_hits++;
      if (rp.conflict && rn.conflict) {
        stats.ck.fl_both++;
        fl_lit = (dphase[(size_t) c.var] > 0) ? c.var : -c.var;
        break;
      }
      if (!fl_lit) {
        bool pick_failing = (opt.ck.fl_policy == 0);
        if (opt.ck.fl_policy == 2) pick_failing = ((int) lim.size() <= opt.ck.shallow_depth);
        if (pick_failing) fl_lit = rp.conflict ? c.var : -c.var;
        else fl_lit = rp.conflict ? -c.var : c.var;
        if (fl_only) break;
      }
      continue;
    }

    if (fl_only) continue;

    const uint64_t wp = rp.weight();
    const uint64_t wn = rn.weight();
    uint64_t sc = (wp + 1ULL) * (wn + 1ULL) + 2ULL * (wp + wn);
    if (c.is_dyn_x) sc = (sc * 3ULL) / 2ULL;

    int chosen_lit;
    if (opt.ck.phase_mode == 1) {
      chosen_lit = (wp > wn) ? c.var : ((wn > wp) ? -c.var : (dphase[(size_t) c.var] > 0 ? c.var : -c.var));
    } else if (opt.ck.phase_mode == 2) {
      chosen_lit = (wp < wn) ? c.var : ((wn < wp) ? -c.var : (dphase[(size_t) c.var] > 0 ? c.var : -c.var));
    } else {
      chosen_lit = (dphase[(size_t) c.var] > 0) ? c.var : -c.var;
    }

    if (sc > best_score) {
      best_score = sc;
      best_var = c.var;
      best_lit = chosen_lit;
    }
  }

  // Priority 1 (ALL modes): Instant 2-hop algebraic failed literal!
  if (fl_lit) {
    stats.ck.fl_decs++;
    stats.ck.ticks += ck_ticks() - t0;
    return fl_lit;
  }

  if (opt.ck.mode == 1) {
    stats.ck.ticks += ck_ticks() - t0;
    return 0;
  }

  // Priority 2 (Modes 3, 4, 6, 7): Live dynamic (level > 0) causal 'x'-sign & Ch/Maj absorption!
  if (opt.ck.mode == 3 || opt.ck.mode == 4 || opt.ck.mode == 6 || opt.ck.mode == 7) {
    int lit = try_fast_dyn_xsign();
    if (!lit && (opt.ck.mode == 6 || opt.ck.mode == 7)) lit = try_fast_ch_absorb();
    if (!lit && opt.ck.mode == 7) lit = try_fast_maj_absorb();
    if (lit) {
      stats.ck.ticks += ck_ticks() - t0;
      return lit;
    }
  }

  // Priority 3 (Modes 2 & 4): 2-hop Carry-Knife lookahead spine
  if ((opt.ck.mode == 2 || opt.ck.mode == 4) && best_var
      && (int) ck.spine_used_since_bt < opt.ck.spine_budget
      && best_score >= (uint64_t) opt.ck.min_spine_score) {
    ck.spine_used_since_bt++;
    stats.ck.spine_decs++;
    stats.ck.ticks += ck_ticks() - t0;
    return best_lit;
  }

  stats.ck.ticks += ck_ticks() - t0;
  return 0;
}

} // namespace shaman
