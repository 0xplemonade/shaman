// kc2_adaptive.cpp -- Online Adaptive Keratoconus (KC-2) phase & activity sculpting.
#include "kc2_adaptive.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <sstream>

namespace shaman {

const char *kc2_mode_name(Kc2Mode m) {
  switch (m) {
  case Kc2Mode::OFF: return "off";
  case Kc2Mode::PHASE: return "phase";
  case Kc2Mode::FULL: return "full";
  }
  return "off";
}

const char *kc2_regime_name(Kc2Regime r) {
  return (r == Kc2Regime::ISOTROPIC_CONE) ? "isotropic" : "sparse";
}

bool parse_kc2_mode(const std::string &s, Kc2Mode &out) {
  if (s == "off" || s == "0") { out = Kc2Mode::OFF; return true; }
  if (s == "phase" || s == "1") { out = Kc2Mode::PHASE; return true; }
  if (s == "full" || s == "2") { out = Kc2Mode::FULL; return true; }
  return false;
}

static inline uint64_t kc2_splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

static inline float clampf(float x, float lo, float hi) {
  return (x < lo) ? lo : ((x > hi) ? hi : x);
}

// Compute pair output k in {0..3} for fn3 over pair values k0, k1, k2 (k = f + 2*g).
static inline int fn3_pair_out(int fn, int k0, int k1, int k2) {
  const int f = fn3_eval(fn, k0 & 1, k1 & 1, k2 & 1);
  const int g = fn3_eval(fn, (k0 >> 1) & 1, (k1 >> 1) & 1, (k2 >> 1) & 1);
  return f | (g << 1);
}

// Add bounded log-likelihood message into log_acc[pb][0..3] (skipping constant pb==0).
static inline void acc_msg4(std::vector<std::array<float, 4>> &log_acc, int pb,
                            const float m[4], float weight) {
  if (pb <= 0 || (size_t) pb >= log_acc.size()) return;
  float mx = std::max(std::max(m[0], m[1]), std::max(m[2], m[3]));
  if (mx <= 1e-18f || !std::isfinite(mx)) return;
  const float inv = 1.0f / mx;
  auto &la = log_acc[(size_t) pb];
  for (int k = 0; k < 4; k++) {
    const float r = clampf(m[k] * inv, 1e-3f, 1.0f);
    la[k] += weight * std::log(r);
  }
}

// Signed-difference forward-backward probability DP over sum_{k=0}^{n-1} s_k * d_k == 0 (mod 2^32).
// Handles n <= 10 (carries in [-9..+9], column sums in [-10..+10]).
static void bp_signed_delta_mod32(int n, uint16_t neg, const int op[10][32],
                                  const std::vector<std::array<float, 4>> &q,
                                  std::vector<std::array<float, 4>> &log_acc,
                                  float weight) {
  if (n < 2 || n > 10) return;
  static constexpr int C_OFF = 9;
  static constexpr int C_SZ = 19;   // carries -9..+9
  static constexpr int S_OFF = 10;
  static constexpr int S_SZ = 21;   // column sums -10..+10

  float alpha[33][C_SZ];
  float beta[33][C_SZ];
  float col_S[32][S_SZ];
  float col_t[32][10][3]; // t[k][0]=P(-1), t[k][1]=P(0), t[k][2]=P(+1)

  std::memset(alpha, 0, sizeof(alpha));
  std::memset(beta, 0, sizeof(beta));
  alpha[0][C_OFF] = 1.0f;

  // Forward pass
  for (int j = 0; j < 32; j++) {
    float cur[S_SZ];
    std::memset(cur, 0, sizeof(cur));
    cur[S_OFF] = 1.0f;
    int lo = S_OFF, hi = S_OFF;
    for (int k = 0; k < n; k++) {
      const int pb = op[k][j];
      const auto &qp = q[(size_t) (pb >= 0 && (size_t) pb < q.size() ? pb : 0)];
      const float p0 = qp[0] + qp[3];
      const bool is_neg = ((neg >> k) & 1u) != 0;
      const float pm = is_neg ? qp[1] : qp[2];
      const float pp = is_neg ? qp[2] : qp[1];
      col_t[j][k][0] = pm;
      col_t[j][k][1] = p0;
      col_t[j][k][2] = pp;
      float nxt[S_SZ];
      std::memset(nxt, 0, sizeof(nxt));
      const int nlo = std::max(0, lo - 1);
      const int nhi = std::min(S_SZ - 1, hi + 1);
      for (int s = lo; s <= hi; s++) {
        const float v = cur[s];
        if (v <= 0.0f) continue;
        if (pm > 0.0f) nxt[s - 1] += v * pm;
        if (p0 > 0.0f) nxt[s]     += v * p0;
        if (pp > 0.0f) nxt[s + 1] += v * pp;
      }
      lo = nlo;
      hi = nhi;
      std::memcpy(cur, nxt, sizeof(cur));
    }
    std::memcpy(col_S[j], cur, sizeof(cur));

    float sum_a = 0.0f;
    for (int ci = 0; ci < C_SZ; ci++) {
      const float av = alpha[j][ci];
      if (av <= 0.0f) continue;
      const int c_in = ci - C_OFF;
      for (int si = lo; si <= hi; si++) {
        const float sv = cur[si];
        if (sv <= 0.0f) continue;
        const int tot = c_in + (si - S_OFF);
        if ((tot & 1) != 0) continue;
        const int co = (tot / 2) + C_OFF;
        if (co >= 0 && co < C_SZ) {
          const float add = av * sv;
          alpha[j + 1][co] += add;
          sum_a += add;
        }
      }
    }
    if (sum_a <= 1e-30f || !std::isfinite(sum_a)) return;
    const float inv_a = 1.0f / sum_a;
    for (int ci = 0; ci < C_SZ; ci++) alpha[j + 1][ci] *= inv_a;
  }

  // Unconstrained carry wrap at bit 32
  for (int ci = 0; ci < C_SZ; ci++) beta[32][ci] = 1.0f;

  // Backward pass + exact cavity messages
  for (int j = 31; j >= 0; j--) {
    float L_S[S_SZ];
    std::memset(L_S, 0, sizeof(L_S));
    float sum_b = 0.0f;
    for (int ci = 0; ci < C_SZ; ci++) {
      const int c_in = ci - C_OFF;
      float bv = 0.0f;
      const float av = alpha[j][ci];
      for (int si = 0; si < S_SZ; si++) {
        const float sv = col_S[j][si];
        if (sv <= 0.0f) continue;
        const int tot = c_in + (si - S_OFF);
        if ((tot & 1) != 0) continue;
        const int co = (tot / 2) + C_OFF;
        if (co >= 0 && co < C_SZ) {
          const float b_nxt = beta[j + 1][co];
          if (b_nxt <= 0.0f) continue;
          bv += sv * b_nxt;
          if (av > 0.0f) L_S[si] += av * b_nxt;
        }
      }
      beta[j][ci] = bv;
      sum_b += bv;
    }
    if (sum_b <= 1e-30f || !std::isfinite(sum_b)) return;
    const float inv_b = 1.0f / sum_b;
    for (int ci = 0; ci < C_SZ; ci++) beta[j][ci] *= inv_b;

    // Prefix/suffix convolutions for cavity distribution of each operand k
    float pre[11][S_SZ], suf[11][S_SZ];
    int plo[11], phi[11], slo[11], shi[11];
    std::memset(pre[0], 0, sizeof(pre[0]));
    pre[0][S_OFF] = 1.0f;
    plo[0] = phi[0] = S_OFF;
    for (int k = 0; k < n; k++) {
      std::memset(pre[k + 1], 0, sizeof(pre[k + 1]));
      const float pm = col_t[j][k][0], p0 = col_t[j][k][1], pp = col_t[j][k][2];
      for (int s = plo[k]; s <= phi[k]; s++) {
        const float v = pre[k][s];
        if (v <= 0.0f) continue;
        if (pm > 0.0f) pre[k + 1][s - 1] += v * pm;
        if (p0 > 0.0f) pre[k + 1][s]     += v * p0;
        if (pp > 0.0f) pre[k + 1][s + 1] += v * pp;
      }
      plo[k + 1] = std::max(0, plo[k] - 1);
      phi[k + 1] = std::min(S_SZ - 1, phi[k] + 1);
    }
    std::memset(suf[n], 0, sizeof(suf[n]));
    suf[n][S_OFF] = 1.0f;
    slo[n] = shi[n] = S_OFF;
    for (int k = n - 1; k >= 0; k--) {
      std::memset(suf[k], 0, sizeof(suf[k]));
      const float pm = col_t[j][k][0], p0 = col_t[j][k][1], pp = col_t[j][k][2];
      for (int s = slo[k + 1]; s <= shi[k + 1]; s++) {
        const float v = suf[k + 1][s];
        if (v <= 0.0f) continue;
        if (pm > 0.0f) suf[k][s - 1] += v * pm;
        if (p0 > 0.0f) suf[k][s]     += v * p0;
        if (pp > 0.0f) suf[k][s + 1] += v * pp;
      }
      slo[k] = std::max(0, slo[k + 1] - 1);
      shi[k] = std::min(S_SZ - 1, shi[k + 1] + 1);
    }

    for (int k = 0; k < n; k++) {
      const int pb = op[k][j];
      if (pb <= 0) continue;
      float other[S_SZ];
      std::memset(other, 0, sizeof(other));
      int olo = S_SZ, ohi = -1;
      for (int a = plo[k]; a <= phi[k]; a++) {
        const float va = pre[k][a];
        if (va <= 0.0f) continue;
        for (int b = slo[k + 1]; b <= shi[k + 1]; b++) {
          const float vb = suf[k + 1][b];
          if (vb <= 0.0f) continue;
          const int oi = a + b - S_OFF;
          if (oi >= 0 && oi < S_SZ) {
            other[oi] += va * vb;
            if (oi < olo) olo = oi;
            if (oi > ohi) ohi = oi;
          }
        }
      }
      if (olo > ohi) continue;
      float L_d[3] = {0.0f, 0.0f, 0.0f}; // d in {-1, 0, +1}
      for (int oi = olo; oi <= ohi; oi++) {
        const float ov = other[oi];
        if (ov <= 0.0f) continue;
        if (oi - 1 >= 0)   L_d[0] += ov * L_S[oi - 1];
        L_d[1] += ov * L_S[oi];
        if (oi + 1 < S_SZ) L_d[2] += ov * L_S[oi + 1];
      }
      const bool is_neg = ((neg >> k) & 1u) != 0;
      float msg[4];
      msg[0] = L_d[1];
      msg[3] = L_d[1];
      msg[1] = is_neg ? L_d[0] : L_d[2];
      msg[2] = is_neg ? L_d[2] : L_d[0];
      acc_msg4(log_acc, pb, msg, weight);
    }
  }
}

// Single-copy modular addition forward-backward probability DP (extracts v/g value biases from q_ae/q_ew).
// Equation: sum_{k=0}^{n-1} (neg_k ? (1 - b_k) : b_k) == z_b  (mod 2^32) for copy in {0=f, 1=g}.
static void bp_single_copy_add_mod32(int n, uint16_t neg, const int op[6][32], const int z[32],
                                     int copy, const std::vector<std::array<float, 4>> &q,
                                     std::vector<std::array<float, 4>> &log_acc, float weight) {
  if (n < 2 || n > 6) return;
  static constexpr int C_SZ = 8; // carry 0..6 (plus room)
  static constexpr int S_SZ = 8; // sum -1..6 (offset 1)
  static constexpr int S_OFF = 1;

  float alpha[33][C_SZ];
  float beta[33][C_SZ];
  float col_S[32][S_SZ];
  float col_p1[32][7]; // P(term k contributes +1; k==n is -z contributing -1 or 0)
  std::memset(alpha, 0, sizeof(alpha));
  std::memset(beta, 0, sizeof(beta));
  alpha[0][0] = 1.0f;

  auto pb_p1 = [&](int pb) -> float {
    const auto &qp = q[(size_t) (pb >= 0 && (size_t) pb < q.size() ? pb : 0)];
    return (copy == 0) ? (qp[1] + qp[3]) : (qp[2] + qp[3]);
  };

  for (int j = 0; j < 32; j++) {
    float cur[S_SZ];
    std::memset(cur, 0, sizeof(cur));
    cur[S_OFF] = 1.0f;
    for (int k = 0; k < n; k++) {
      float p1 = pb_p1(op[k][j]);
      if ((neg >> k) & 1u) p1 = 1.0f - p1;
      col_p1[j][k] = p1;
      const float p0 = 1.0f - p1;
      float nxt[S_SZ];
      std::memset(nxt, 0, sizeof(nxt));
      for (int s = 0; s < S_SZ; s++) {
        const float v = cur[s];
        if (v <= 0.0f) continue;
        nxt[s] += v * p0;
        if (s + 1 < S_SZ) nxt[s + 1] += v * p1;
      }
      std::memcpy(cur, nxt, sizeof(cur));
    }
    const float zp1 = pb_p1(z[j]);
    col_p1[j][n] = zp1;
    const float zp0 = 1.0f - zp1;
    float final_s[S_SZ];
    std::memset(final_s, 0, sizeof(final_s));
    for (int s = 0; s < S_SZ; s++) {
      const float v = cur[s];
      if (v <= 0.0f) continue;
      final_s[s] += v * zp0;
      if (s - 1 >= 0) final_s[s - 1] += v * zp1;
    }
    std::memcpy(col_S[j], final_s, sizeof(final_s));

    float sum_a = 0.0f;
    for (int ci = 0; ci < C_SZ; ci++) {
      const float av = alpha[j][ci];
      if (av <= 0.0f) continue;
      for (int si = 0; si < S_SZ; si++) {
        const float sv = final_s[si];
        if (sv <= 0.0f) continue;
        const int tot = ci + (si - S_OFF);
        if (tot < 0 || (tot & 1) != 0) continue;
        const int co = tot >> 1;
        if (co < C_SZ) {
          const float add = av * sv;
          alpha[j + 1][co] += add;
          sum_a += add;
        }
      }
    }
    if (sum_a <= 1e-30f || !std::isfinite(sum_a)) return;
    const float inv_a = 1.0f / sum_a;
    for (int ci = 0; ci < C_SZ; ci++) alpha[j + 1][ci] *= inv_a;
  }

  for (int ci = 0; ci < C_SZ; ci++) beta[32][ci] = 1.0f;
  for (int j = 31; j >= 0; j--) {
    float L_S[S_SZ];
    std::memset(L_S, 0, sizeof(L_S));
    float sum_b = 0.0f;
    for (int ci = 0; ci < C_SZ; ci++) {
      float bv = 0.0f;
      const float av = alpha[j][ci];
      for (int si = 0; si < S_SZ; si++) {
        const float sv = col_S[j][si];
        if (sv <= 0.0f) continue;
        const int tot = ci + (si - S_OFF);
        if (tot < 0 || (tot & 1) != 0) continue;
        const int co = tot >> 1;
        if (co < C_SZ && beta[j + 1][co] > 0.0f) {
          bv += sv * beta[j + 1][co];
          if (av > 0.0f) L_S[si] += av * beta[j + 1][co];
        }
      }
      beta[j][ci] = bv;
      sum_b += bv;
    }
    if (sum_b <= 1e-30f || !std::isfinite(sum_b)) return;
    const float inv_b = 1.0f / sum_b;
    for (int ci = 0; ci < C_SZ; ci++) beta[j][ci] *= inv_b;

    const int m = n + 1;
    float pre[8][S_SZ], suf[8][S_SZ];
    std::memset(pre[0], 0, sizeof(pre[0]));
    pre[0][S_OFF] = 1.0f;
    for (int k = 0; k < m; k++) {
      std::memset(pre[k + 1], 0, sizeof(pre[k + 1]));
      const float p1 = col_p1[j][k], p0 = 1.0f - p1;
      const int ds = (k < n) ? 1 : -1;
      for (int s = 0; s < S_SZ; s++) {
        const float v = pre[k][s];
        if (v <= 0.0f) continue;
        pre[k + 1][s] += v * p0;
        const int ns = s + ds;
        if (ns >= 0 && ns < S_SZ) pre[k + 1][ns] += v * p1;
      }
    }
    std::memset(suf[m], 0, sizeof(suf[m]));
    suf[m][S_OFF] = 1.0f;
    for (int k = m - 1; k >= 0; k--) {
      std::memset(suf[k], 0, sizeof(suf[k]));
      const float p1 = col_p1[j][k], p0 = 1.0f - p1;
      const int ds = (k < n) ? 1 : -1;
      for (int s = 0; s < S_SZ; s++) {
        const float v = suf[k + 1][s];
        if (v <= 0.0f) continue;
        suf[k][s] += v * p0;
        const int ns = s + ds;
        if (ns >= 0 && ns < S_SZ) suf[k][ns] += v * p1;
      }
    }
    for (int k = 0; k < m; k++) {
      const int pb = (k < n) ? op[k][j] : z[j];
      if (pb <= 0) continue;
      const int ds = (k < n) ? 1 : -1;
      float L0 = 0.0f, L1 = 0.0f;
      for (int a = 0; a < S_SZ; a++) {
        const float va = pre[k][a];
        if (va <= 0.0f) continue;
        for (int b = 0; b < S_SZ; b++) {
          const float vb = suf[k + 1][b];
          if (vb <= 0.0f) continue;
          const int oi = a + b - S_OFF;
          if (oi >= 0 && oi < S_SZ) {
            L0 += va * vb * L_S[oi];
            const int oi1 = oi + ds;
            if (oi1 >= 0 && oi1 < S_SZ) L1 += va * vb * L_S[oi1];
          }
        }
      }
      const bool is_neg = (k < n) && (((neg >> k) & 1u) != 0);
      const float p_b0 = is_neg ? L1 : L0;
      const float p_b1 = is_neg ? L0 : L1;
      float msg[4];
      if (copy == 0) {
        msg[0] = p_b0; msg[2] = p_b0;
        msg[1] = p_b1; msg[3] = p_b1;
      } else {
        msg[0] = p_b0; msg[1] = p_b0;
        msg[2] = p_b1; msg[3] = p_b1;
      }
      acc_msg4(log_acc, pb, msg, weight);
    }
  }
}

float Kc2Adaptive::p0_eff(int v) const {
  if (v <= 0 || (size_t) v >= p0_root_.size()) return 0.5f;
  const float np = n_pos_[(size_t) v];
  const float nn = n_neg_[(size_t) v];
  const float a = cfg_.prior_alpha;
  return (nn + a * p0_root_[(size_t) v]) / (np + nn + a);
}

float Kc2Adaptive::compute_r_hostile() const {
  return (x_pos_win_ + 1.0f) / (x_pos_win_ + x_neg_win_ + 2.0f);
}

float Kc2Adaptive::compute_r_v() const {
  return (v_pos_win_ + 1.0f) / (v_pos_win_ + v_neg_win_ + 2.0f);
}

void Kc2Adaptive::reset_cube() {
  initialized_ = false;
  regime_ = Kc2Regime::SPARSE_CONE;
  epoch_ = 0;
  nvars_ = 0;
  confl0_set_ = false;
  confl0_ = 0;
  last_restart_confl_ = -1000000;
  epoch_start_confl_ = 0;
  probe1_done_ = false;
  probe2_done_ = false;
  x_pos_win_ = 0.0f;
  x_neg_win_ = 0.0f;
  v_pos_win_ = 0.0f;
  v_neg_win_ = 0.0f;
  ema_lbd_ = 4.0f;
  best_epoch_lbd_ = 999.0f;
  best_epoch_trail_frac_ = 0.0f;
  prev_epoch_trail_frac_ = 0.0f;
  decay_ctr_ = 0;
  stats_ = Kc2Stats{};
  p0_root_.clear();
  n_pos_.clear();
  n_neg_.clear();
  var_heat_.clear();
  coupling_deg_.clear();
  is_mod_var_.clear();
  is_x_var_.clear();
  open_root_.clear();
  cur_seed_.clear();
  burst_top_.clear();
}

bool Kc2Adaptive::is_clean() const {
  return !initialized_ && burst_top_.empty() && p0_root_.empty() &&
         x_pos_win_ == 0.0f && x_neg_win_ == 0.0f &&
         v_pos_win_ == 0.0f && v_neg_win_ == 0.0f &&
         stats_.clauses_observed == 0;
}

void Kc2Adaptive::init_root(const Cnf &cnf, const Model &M, const Mask *root_mask,
                            const R3MaxXorProp *xor_prop, const Kc2Config &cfg,
                            std::vector<int8_t> &out_init_sign,
                            const std::vector<int8_t> *static_forced) {
  reset_cube();
  cfg_ = cfg;
  nvars_ = std::max(cnf.nvars, (int) M.var_pb.size() - 1);
  out_init_sign.assign((size_t) std::max(0, nvars_) + 1u, 0);
  if (cfg_.mode == Kc2Mode::OFF || nvars_ <= 0) return;

  const auto t0 = std::chrono::steady_clock::now();
  const size_t nv = (size_t) nvars_ + 1u;
  const size_t npb = M.pb.size();

  p0_root_.assign(nv, 0.5f);
  n_pos_.assign(nv, 0.0f);
  n_neg_.assign(nv, 0.0f);
  var_heat_.assign(nv, 0.0f);
  coupling_deg_.assign(nv, 0.0f);
  is_mod_var_.assign(nv, 0);
  is_x_var_.assign(nv, 0);
  open_root_.assign(nv, 0);
  cur_seed_.assign(nv, 0);

  // Build active root mask per PairBit (falls back cleanly to M.base when root_mask == nullptr).
  std::vector<Mask> rmask(npb, M_ZERO);
  for (size_t pb = 0; pb < npb; pb++) {
    rmask[pb] = root_mask ? root_mask[pb] : M.base[pb];
    if (pb > 0 && rmask[pb] == 0) rmask[pb] = M.base[pb] ? M.base[pb] : M_ALL;
  }
  rmask[0] = M_ZERO;

  // Classify modeled variables and static constraint degree.
  for (size_t v = 1; v < M.var_pb.size() && v < nv; v++) {
    const int code = M.var_pb[v];
    if (code < 0) continue;
    const int pb = code >> 2;
    const int role = code & 3;
    if (pb <= 0 || (size_t) pb >= npb) continue;
    const bool forced = static_forced && v < static_forced->size() && (*static_forced)[v] != 0;
    if (!forced) is_mod_var_[v] = 1;
    if (role == 2) is_x_var_[v] = 1;
    const Mask m = rmask[(size_t) pb];
    const bool has0 = (m & ROLE_MASK[role][0]) != 0;
    const bool has1 = (m & ROLE_MASK[role][1]) != 0;
    if (has0 && has1) open_root_[v] = 1;
  }
  auto bump_pb = [&](int pb, float w) {
    if (pb <= 0 || (size_t) pb >= npb) return;
    const PairBit &p = M.pb[(size_t) pb];
    if (p.f > 0 && (size_t) p.f < nv) coupling_deg_[(size_t) p.f] += w;
    if (p.g > 0 && (size_t) p.g < nv) coupling_deg_[(size_t) p.g] += w;
    if (p.d > 0 && (size_t) p.d < nv) coupling_deg_[(size_t) p.d] += w;
  };
  for (const Fn3Col &c : M.cols) {
    for (int k = 0; k < 3; k++) bump_pb(c.in[k], 1.0f);
    bump_pb(c.out, 1.0f);
  }
  for (const DeltaRel &dr : M.deltas)
    for (int k = 0; k < dr.n; k++)
      for (int j = 0; j < 32; j++) bump_pb(dr.op[k][j], 0.5f);
  for (const Adder &ad : M.adders) {
    for (int k = 0; k < ad.n; k++)
      for (int j = 0; j < 32; j++) bump_pb(ad.op[k][j], 0.25f);
    for (int j = 0; j < 32; j++) bump_pb(ad.z[j], 0.25f);
  }
  for (const EwRel &er : M.ews) {
    for (int k = 0; k < 6; k++)
      for (int j = 0; j < 32; j++) bump_pb(er.op[k][j], 0.25f);
    for (int j = 0; j < 32; j++) bump_pb(er.z[j], 0.25f);
  }
  if (xor_prop && xor_prop->active()) {
    for (const auto &row : xor_prop->rows())
      for (int v : row.vars)
        if (v > 0 && (size_t) v < nv) coupling_deg_[(size_t) v] += 1.0f;
  }
  float max_deg = 1.0f;
  for (size_t v = 1; v < nv; v++) max_deg = std::max(max_deg, coupling_deg_[v]);
  for (size_t v = 1; v < nv; v++) coupling_deg_[v] /= max_deg;

  // Initialize uniform 4-state belief q[pb][0..3] over allowed bits of rmask[pb].
  std::vector<std::array<float, 4>> q(npb, {0.0f, 0.0f, 0.0f, 0.0f});
  auto init_from_mask = [&](size_t /*pb*/, Mask m, std::array<float, 4> &out) {
    int pop = __builtin_popcount((unsigned) m);
    if (pop <= 0) { m = M_ALL; pop = 4; }
    const float u = 1.0f / (float) pop;
    for (int k = 0; k < 4; k++) out[k] = ((m >> k) & 1u) ? u : 0.0f;
  };
  for (size_t pb = 0; pb < npb; pb++) init_from_mask(pb, rmask[pb], q[pb]);

  // Pre-build 64-entry Fn3 lookup tables is tiny (3 * 64 = 192 ints) inline.
  std::vector<std::array<float, 4>> log_acc(npb);
  std::vector<float> pre_z, suf_z, row_z;
  static constexpr float DAMP = 0.5f;
  static constexpr int NUM_PASSES = 3;

  for (int pass = 0; pass < NUM_PASSES; pass++) {
    for (size_t pb = 0; pb < npb; pb++) log_acc[pb] = {0.0f, 0.0f, 0.0f, 0.0f};

    // (a) Fn3Col (XOR3, Ch, Maj): exact cavity sum-product over 64 triples.
    for (const Fn3Col &c : M.cols) {
      const int p0 = c.in[0], p1 = c.in[1], p2 = c.in[2], po = c.out;
      if (p0 < 0 || p1 < 0 || p2 < 0 || po < 0) continue;
      if ((size_t) p0 >= npb || (size_t) p1 >= npb || (size_t) p2 >= npb || (size_t) po >= npb) continue;
      const auto &q0 = q[(size_t) p0];
      const auto &q1 = q[(size_t) p1];
      const auto &q2 = q[(size_t) p2];
      const auto &qo = q[(size_t) po];
      float m0[4] = {}, m1[4] = {}, m2[4] = {}, mo[4] = {};
      const int fn = (int) c.fn;
      for (int k0 = 0; k0 < 4; k0++) {
        const float v0 = q0[k0];
        for (int k1 = 0; k1 < 4; k1++) {
          const float v1 = q1[k1];
          const float v01 = v0 * v1;
          for (int k2 = 0; k2 < 4; k2++) {
            const float v2 = q2[k2];
            const int ko = fn3_pair_out(fn, k0, k1, k2);
            const float vo = qo[ko];
            m0[k0] += v1 * v2 * vo;
            m1[k1] += v0 * v2 * vo;
            m2[k2] += v01 * vo;
            mo[ko] += v01 * v2;
          }
        }
      }
      acc_msg4(log_acc, p0, m0, 0.50f);
      acc_msg4(log_acc, p1, m1, 0.50f);
      acc_msg4(log_acc, p2, m2, 0.50f);
      acc_msg4(log_acc, po, mo, 0.50f);
    }

    // (b) DeltaRel: exact signed-carry forward-backward DP.
    for (const DeltaRel &dr : M.deltas) {
      bp_signed_delta_mod32(dr.n, dr.neg, dr.op, q, log_acc, 0.50f);
    }

    // (c) Adder (q_ae / real) & EwRel (q_ew): signed-delta projection + single-copy value DP.
    for (const Adder &ad : M.adders) {
      if (ad.n < 2 || ad.n > 5) continue;
      int dop[10][32];
      std::memset(dop, 0, sizeof(dop));
      for (int k = 0; k < ad.n; k++)
        for (int j = 0; j < 32; j++) dop[k][j] = ad.op[k][j];
      for (int j = 0; j < 32; j++) dop[ad.n][j] = ad.z[j];
      const uint16_t dneg = (uint16_t) (ad.neg | (1u << ad.n));
      bp_signed_delta_mod32(ad.n + 1, dneg, dop, q, log_acc, 0.25f);
      if (ad.virt) {
        int aop[6][32];
        std::memset(aop, 0, sizeof(aop));
        for (int k = 0; k < ad.n; k++)
          for (int j = 0; j < 32; j++) aop[k][j] = ad.op[k][j];
        bp_single_copy_add_mod32(ad.n, ad.neg, aop, ad.z, 0, q, log_acc, 0.25f);
        bp_single_copy_add_mod32(ad.n, ad.neg, aop, ad.z, 1, q, log_acc, 0.25f);
      }
    }
    for (const EwRel &er : M.ews) {
      int dop[10][32];
      std::memset(dop, 0, sizeof(dop));
      for (int k = 0; k < 6; k++)
        for (int j = 0; j < 32; j++) dop[k][j] = er.op[k][j];
      for (int j = 0; j < 32; j++) dop[6][j] = er.z[j];
      bp_signed_delta_mod32(7, (uint16_t) (1u << 6), dop, q, log_acc, 0.25f);
      bp_single_copy_add_mod32(6, 0, er.op, er.z, 0, q, log_acc, 0.25f);
      bp_single_copy_add_mod32(6, 0, er.op, er.z, 1, q, log_acc, 0.25f);
    }

    // (d) R3MaxXorProp (c q_xor rows): exact LDPC sum-product parity-check update.
    if (xor_prop && xor_prop->active()) {
      for (const auto &row : xor_prop->rows()) {
        const size_t len = row.vars.size();
        if (len < 2) continue;
        row_z.resize(len);
        pre_z.resize(len + 1);
        suf_z.resize(len + 1);
        for (size_t i = 0; i < len; i++) {
          const int v = row.vars[i];
          if (v <= 0 || (size_t) v >= M.var_pb.size() || M.var_pb[(size_t) v] < 0) {
            row_z[i] = 0.0f;
            continue;
          }
          const int code = M.var_pb[(size_t) v];
          const int pb = code >> 2;
          const int role = code & 3;
          const auto &qp = q[(size_t) pb];
          const float p0 = (role == 0) ? (qp[0] + qp[2])
                         : (role == 1) ? (qp[0] + qp[1])
                                       : (qp[0] + qp[3]);
          row_z[i] = clampf(2.0f * p0 - 1.0f, -0.999f, 0.999f);
        }
        pre_z[0] = 1.0f;
        for (size_t i = 0; i < len; i++) pre_z[i + 1] = pre_z[i] * row_z[i];
        suf_z[len] = 1.0f;
        for (size_t i = len; i-- > 0;) suf_z[i] = suf_z[i + 1] * row_z[i];
        const float rsign = (row.rhs & 1u) ? -1.0f : 1.0f;
        for (size_t i = 0; i < len; i++) {
          const int v = row.vars[i];
          if (v <= 0 || (size_t) v >= M.var_pb.size() || M.var_pb[(size_t) v] < 0) continue;
          const float z_msg = clampf(rsign * pre_z[i] * suf_z[i + 1], -0.95f, 0.95f);
          if (std::fabs(z_msg) < 1e-4f) continue;
          const float p0 = 0.5f * (1.0f + z_msg);
          const float p1 = 0.5f * (1.0f - z_msg);
          const int code = M.var_pb[(size_t) v];
          const int pb = code >> 2;
          const int role = code & 3;
          float msg[4] = {p0, p0, p0, p0};
          if (role == 0) { msg[1] = p1; msg[3] = p1; }
          else if (role == 1) { msg[2] = p1; msg[3] = p1; }
          else { msg[1] = p1; msg[2] = p1; }
          acc_msg4(log_acc, pb, msg, 0.60f);
        }
      }
    }

    // Damped belief update respecting rmask[pb] strictly.
    for (size_t pb = 1; pb < npb; pb++) {
      const Mask m = rmask[pb];
      const auto &la = log_acc[pb];
      float mx = -1e30f;
      for (int k = 0; k < 4; k++)
        if ((m >> k) & 1u) mx = std::max(mx, clampf(la[k], -6.0f, 6.0f));
      float qn[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float sn = 0.0f;
      for (int k = 0; k < 4; k++) {
        if (!((m >> k) & 1u)) continue;
        qn[k] = std::exp(clampf(la[k], -6.0f, 6.0f) - mx);
        sn += qn[k];
      }
      if (sn <= 1e-30f || !std::isfinite(sn)) continue;
      const float inv_n = 1.0f / sn;
      float s_d = 0.0f;
      for (int k = 0; k < 4; k++) {
        const float nv_k = ((m >> k) & 1u) ? ((1.0f - DAMP) * q[pb][k] + DAMP * qn[k] * inv_n) : 0.0f;
        q[pb][k] = nv_k;
        s_d += nv_k;
      }
      if (s_d > 1e-30f && std::isfinite(s_d)) {
        const float inv_d = 1.0f / s_d;
        for (int k = 0; k < 4; k++) q[pb][k] *= inv_d;
      }
    }
  }

  // Extract algebraic marginals p0_root_[v].
  for (size_t v = 1; v < M.var_pb.size() && v < nv; v++) {
    const int code = M.var_pb[v];
    if (code < 0) continue;
    const int pb = code >> 2;
    const int role = code & 3;
    const auto &qp = q[(size_t) pb];
    const float p0 = (role == 0) ? (qp[0] + qp[2])
                   : (role == 1) ? (qp[0] + qp[1])
                                 : (qp[0] + qp[3]);
    p0_root_[v] = std::isfinite(p0) ? clampf(p0, 0.0f, 1.0f) : 0.5f;
  }

  // 1-pass CNF 2/3-lit horn-polarity asymmetry scan on open modeled x vars (< 0.15 ms).
  std::vector<float> c_pos(nv, 0.0f), c_neg(nv, 0.0f);
  for (size_t i = 0; i < cnf.lits.size();) {
    size_t j = i;
    while (j < cnf.lits.size() && cnf.lits[j] != 0) j++;
    const size_t len = j - i;
    if (len == 2 || len == 3) {
      const float wt = (len == 2) ? 4.0f : 1.0f;
      for (size_t k = i; k < j; k++) {
        const int lit = cnf.lits[k];
        const int v = lit < 0 ? -lit : lit;
        if (v > 0 && (size_t) v < nv && is_x_var_[(size_t) v] && open_root_[(size_t) v]) {
          if (lit > 0) c_pos[(size_t) v] += wt;
          else c_neg[(size_t) v] += wt;
        }
      }
    }
    i = j + 1;
  }
  for (size_t v = 1; v < nv; v++) {
    if (!is_x_var_[v] || !open_root_[v]) continue;
    const float p_alg = p0_root_[v];
    if (std::fabs(2.0f * p_alg - 1.0f) < 0.15f && (c_pos[v] + c_neg[v]) > 0.0f) {
      const float b_cnf = (c_pos[v] - c_neg[v]) / (c_pos[v] + c_neg[v] + 6.0f);
      p0_root_[v] = clampf(p_alg - 0.25f * b_cnf, 0.05f, 0.95f);
    }
  }

  // Root structural observables over open modeled x vars -> select initial regime.
  uint32_t x_open_cnt = 0, inv_cnt = 0, za_raw = 0, zb_raw = 0;
  float sum_align = 0.0f;
  const float inv_cut = 0.5f - 0.5f * cfg_.cone_bias_thresh; // default 0.375
  const float zA_cut = 0.5f + 0.5f * cfg_.cone_bias_thresh;  // default 0.625
  for (size_t v = 1; v < nv; v++) {
    if (!is_x_var_[v] || !open_root_[v]) continue;
    x_open_cnt++;
    const float p0 = p0_root_[v];
    if (p0 >= zA_cut) za_raw++;
    else if (p0 <= inv_cut) { zb_raw++; inv_cnt++; }
    sum_align += (2.0f * p0 - 1.0f);
  }
  stats_.root_f_inv = x_open_cnt ? ((float) inv_cnt / (float) x_open_cnt) : 0.0f;
  stats_.root_mu0 = x_open_cnt ? (sum_align / (float) x_open_cnt) : 0.0f;

  const bool strong_sparse_cone = (za_raw > 2u * zb_raw) && (stats_.root_f_inv < 0.08f) && (stats_.root_mu0 >= -0.06f);
  regime_ = (x_open_cnt > 0 && !strong_sparse_cone && (stats_.root_f_inv >= 0.08f || stats_.root_mu0 < 0.04f))
                ? Kc2Regime::ISOTROPIC_CONE
                : Kc2Regime::SPARSE_CONE;
  stats_.init_regime = (uint8_t) regime_;
  stats_.final_regime = (uint8_t) regime_;

  // Apply Zone A / Zone B / Zone C initial polarities.
  const uint64_t sbase = ((uint64_t) cfg_.seed) << 32;
  for (size_t v = 1; v < nv; v++) {
    if (!is_mod_var_[v]) continue;
    const float p0 = p0_root_[v];
    int8_t sg = 0;
    if (is_x_var_[v]) {
      if (open_root_[v]) {
        if (p0 >= zA_cut) {
          sg = (cfg_.preserve_v_zero && !cfg_.protect_x_v0_lock) ? 0 : -1;
          stats_.zone_a_cnt++;
        } else if (p0 <= inv_cut) {
          sg = +1;
          stats_.zone_b_cnt++;
        } else {
          stats_.zone_c_cnt++;
          if (regime_ == Kc2Regime::SPARSE_CONE) {
            sg = cfg_.preserve_v_zero ? 0 : -1;
          } else {
            sg = (kc2_splitmix64(sbase ^ (uint64_t) v) & 1ULL) ? +1 : -1;
          }
        }
      }
    } else if (open_root_[v]) {
      if (cfg_.preserve_v_zero) {
        // Preserve S0/S1/Maj/Ch/carry consistency at v=0; only override strongly 1-biased v-bits.
        if (p0 <= 0.15f) sg = +1;
        else if (cfg_.protect_x_v0_lock && p0 >= 0.50f) sg = -1;
      } else if (std::fabs(2.0f * p0 - 1.0f) >= 0.35f) {
        sg = (p0 >= 0.5f) ? -1 : +1;
      } else {
        sg = (kc2_splitmix64(sbase ^ (uint64_t) v) & 1ULL) ? +1 : -1;
      }
    }
    if (sg != 0) {
      out_init_sign[v] = sg;
      cur_seed_[v] = sg;
    }
  }

  rebuild_burst_top();
  const auto t1 = std::chrono::steady_clock::now();
  stats_.root_bp_us = (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
  initialized_ = true;
}

void Kc2Adaptive::on_learn_clause(const std::vector<int> &lits, int lbd, const Model &M) {
  if (!active()) return;
  const size_t sz = lits.size();
  if (sz == 0 || sz > 16) return;
  const int eff_lbd = (lbd > 0) ? lbd : 4;
  ema_lbd_ = 0.98f * ema_lbd_ + 0.02f * (float) eff_lbd;
  if ((float) eff_lbd < best_epoch_lbd_) best_epoch_lbd_ = (float) eff_lbd;
  if (eff_lbd > 6) return;

  stats_.clauses_observed++;
  const float w = 1.0f / ((float) eff_lbd * (float) sz);
  const size_t nv = is_mod_var_.size();
  for (int lit : lits) {
    const int v = lit < 0 ? -lit : lit;
    if (v <= 0 || (size_t) v >= nv || !is_mod_var_[(size_t) v]) continue;
    if ((size_t) v >= M.var_pb.size() || M.var_pb[(size_t) v] < 0) continue;
    if (lit > 0) {
      n_pos_[(size_t) v] += w;
      if (is_x_var_[(size_t) v]) x_pos_win_ += w;
      else v_pos_win_ += w;
    } else {
      n_neg_[(size_t) v] += w;
      if (is_x_var_[(size_t) v]) x_neg_win_ += w;
      else v_neg_win_ += w;
    }
    var_heat_[(size_t) v] += w;
  }
  if ((++decay_ctr_ & 63ULL) == 0ULL) {
    for (size_t v = 1; v < nv; v++) var_heat_[v] *= 0.92f;
  }
}

void Kc2Adaptive::rebuild_burst_top() {
  burst_top_.clear();
  if (cfg_.mode != Kc2Mode::FULL || nvars_ <= 0) return;
  float max_h = 1.0f;
  for (int v = 1; v <= nvars_; v++)
    if (is_mod_var_[(size_t) v]) max_h = std::max(max_h, var_heat_[(size_t) v]);
  struct Item { int v; float score; };
  std::vector<Item> items;
  items.reserve((size_t) nvars_);
  for (int v = 1; v <= nvars_; v++) {
    if (!is_mod_var_[(size_t) v] || !open_root_[(size_t) v]) continue;
    const float p0 = p0_eff(v);
    const float sc = 2.0f * coupling_deg_[(size_t) v]
                   + 1.5f * std::fabs(2.0f * p0 - 1.0f)
                   + 1.0f * (var_heat_[(size_t) v] / max_h);
    items.push_back({v, sc});
  }
  const size_t k = std::min<size_t>(16u, items.size());
  std::partial_sort(items.begin(), items.begin() + (ptrdiff_t) k, items.end(),
                    [](const Item &a, const Item &b) {
                      return (a.score != b.score) ? (a.score > b.score) : (a.v < b.v);
                    });
  burst_top_.reserve(k);
  for (size_t i = 0; i < k; i++) burst_top_.push_back(items[i].v);
}

bool Kc2Adaptive::maybe_adapt(int64_t confl, size_t cur_level, uint32_t trail_sz, uint32_t open_vars,
                              std::vector<std::pair<int, int8_t>> &out_updates,
                              bool &out_force_restart) {
  out_updates.clear();
  out_force_restart = false;
  if (!active()) return false;

  if (!confl0_set_) {
    confl0_set_ = true;
    confl0_ = confl;
    epoch_start_confl_ = confl;
  }
  if (open_vars > 0) {
    const float frac = (float) trail_sz / (float) open_vars;
    if (frac > best_epoch_trail_frac_) best_epoch_trail_frac_ = frac;
  }

  const int64_t dc = confl - confl0_;
  const float r_hostile = compute_r_hostile();
  const float r_v = compute_r_v();
  const float excess_hostile = r_hostile - r_v;
  stats_.last_r_hostile = r_hostile;
  stats_.last_r_v = r_v;
  stats_.last_excess_hostile = excess_hostile;
  const float x_obs = x_pos_win_ + x_neg_win_;
  const size_t nv = is_mod_var_.size();

  auto emit_update = [&](int v, int8_t sg) {
    if (sg != 0 && cur_seed_[(size_t) v] != sg) {
      cur_seed_[(size_t) v] = sg;
      out_updates.push_back({v, sg});
      stats_.var_flips++;
    }
  };
  auto should_switch_iso = [&](float legacy_thr) -> bool {
    if (cfg_.preserve_v_zero)
      return x_obs >= cfg_.hostile_x_obs_min &&
             r_hostile >= cfg_.hostile_rx_hi &&
             excess_hostile >= cfg_.hostile_excess_hi;
    return x_obs >= 40.0f && r_hostile >= legacy_thr;
  };

  // Probe 1 checkpoint (default C = 256)
  if (!probe1_done_ && dc >= (int64_t) cfg_.probe1_confl) {
    probe1_done_ = true;
    if (regime_ == Kc2Regime::SPARSE_CONE && should_switch_iso(cfg_.hostile_hi)) {
      regime_ = Kc2Regime::ISOTROPIC_CONE;
      stats_.regime_switches++;
      stats_.final_regime = (uint8_t) regime_;
      epoch_++;
      epoch_start_confl_ = confl;
      const uint64_t sbase = (((uint64_t) cfg_.seed) << 32) ^ ((uint64_t) epoch_ * 0x9e3779b9u);
      const float inv_cut = 0.5f - 0.5f * cfg_.cone_bias_thresh;
      const float zA_cut = 0.5f + 0.5f * cfg_.cone_bias_thresh;
      for (size_t v = 1; v < nv; v++) {
        if (!is_mod_var_[v] || !is_x_var_[v] || !open_root_[v]) continue;
        const float skc = (n_pos_[v] - n_neg_[v]) / (n_pos_[v] + n_neg_[v] + 2.0f);
        if (skc > 0.35f) emit_update((int) v, +1);
        else if (p0_root_[v] > inv_cut && p0_root_[v] < zA_cut)
          emit_update((int) v, (kc2_splitmix64(sbase ^ (uint64_t) v) & 1ULL) ? +1 : -1);
      }
      rebuild_burst_top();
      if (cur_level > 0 && confl - last_restart_confl_ >= (int64_t) cfg_.min_restart_gap) {
        out_force_restart = true;
        last_restart_confl_ = confl;
        stats_.restarts_requested++;
      }
      return !out_updates.empty() || out_force_restart;
    }
  }

  // Probe 2 checkpoint (default C = 512)
  if (!probe2_done_ && dc >= (int64_t) cfg_.probe2_confl) {
    probe2_done_ = true;
    const float inv_cut = 0.5f - 0.5f * cfg_.cone_bias_thresh;
    const float zA_cut = 0.5f + 0.5f * cfg_.cone_bias_thresh;
    if (regime_ == Kc2Regime::SPARSE_CONE && should_switch_iso(cfg_.hostile_hi_p2)) {
      regime_ = Kc2Regime::ISOTROPIC_CONE;
      stats_.regime_switches++;
      stats_.final_regime = (uint8_t) regime_;
      epoch_++;
      epoch_start_confl_ = confl;
      const uint64_t sbase = (((uint64_t) cfg_.seed) << 32) ^ ((uint64_t) epoch_ * 0x9e3779b9u);
      for (size_t v = 1; v < nv; v++) {
        if (!is_mod_var_[v] || !is_x_var_[v] || !open_root_[v]) continue;
        const float skc = (n_pos_[v] - n_neg_[v]) / (n_pos_[v] + n_neg_[v] + 2.0f);
        if (skc > 0.35f) emit_update((int) v, +1);
        else if (p0_root_[v] > inv_cut && p0_root_[v] < zA_cut)
          emit_update((int) v, (kc2_splitmix64(sbase ^ (uint64_t) v) & 1ULL) ? +1 : -1);
      }
      rebuild_burst_top();
      if (cur_level > 0 && confl - last_restart_confl_ >= (int64_t) cfg_.min_restart_gap) {
        out_force_restart = true;
        last_restart_confl_ = confl;
        stats_.restarts_requested++;
      }
      return !out_updates.empty() || out_force_restart;
    }
    if (regime_ == Kc2Regime::ISOTROPIC_CONE && x_obs >= 40.0f && r_hostile <= cfg_.hostile_lo) {
      regime_ = Kc2Regime::SPARSE_CONE;
      stats_.regime_switches++;
      stats_.final_regime = (uint8_t) regime_;
      epoch_++;
      epoch_start_confl_ = confl;
      for (size_t v = 1; v < nv; v++) {
        if (!is_mod_var_[v] || !is_x_var_[v] || !open_root_[v]) continue;
        const float skc = (n_pos_[v] - n_neg_[v]) / (n_pos_[v] + n_neg_[v] + 2.0f);
        if (skc < -0.35f || (p0_root_[v] > inv_cut && p0_root_[v] < zA_cut && skc <= 0.15f))
          emit_update((int) v, -1);
      }
      rebuild_burst_top();
      if (cur_level > 0 && confl - last_restart_confl_ >= (int64_t) cfg_.min_restart_gap) {
        out_force_restart = true;
        last_restart_confl_ = confl;
        stats_.restarts_requested++;
      }
      return !out_updates.empty() || out_force_restart;
    }
    // Case 3: aligned regime -> surgical individual flips only (no forced restart).
    for (size_t v = 1; v < nv; v++) {
      if (!is_mod_var_[v] || !open_root_[v]) continue;
      if (n_pos_[v] + n_neg_[v] < 4.0f) continue;
      const float pe = p0_eff((int) v);
      if (cfg_.preserve_v_zero && !is_x_var_[v] && cur_seed_[v] <= 0 && pe >= 0.5f) continue;
      const float p_seed = (cur_seed_[v] <= 0) ? 1.0f : 0.0f;
      if (std::fabs(pe - p_seed) >= cfg_.flip_thresh)
        emit_update((int) v, (pe >= 0.5f) ? -1 : +1);
    }
    rebuild_burst_top();
    return !out_updates.empty();
  }

  // Long-horizon stagnation re-sculpt every cfg_.epoch_confl conflicts (Zone C only).
  if (cfg_.epoch_confl > 0 && probe2_done_ &&
      (confl - epoch_start_confl_) >= (int64_t) cfg_.epoch_confl &&
      (confl - last_restart_confl_) >= (int64_t) cfg_.min_restart_gap) {
    const bool stalled = (best_epoch_trail_frac_ - prev_epoch_trail_frac_ < 0.02f) &&
                         (ema_lbd_ >= 1.15f * best_epoch_lbd_);
    prev_epoch_trail_frac_ = best_epoch_trail_frac_;
    best_epoch_trail_frac_ = 0.0f;
    best_epoch_lbd_ = ema_lbd_;
    epoch_start_confl_ = confl;
    if (stalled) {
      epoch_++;
      stats_.epoch_resculpts++;
      const uint64_t sbase = (((uint64_t) cfg_.seed) << 32) ^ ((uint64_t) epoch_ * 0x9e3779b9u);
      for (size_t v = 1; v < nv; v++) {
        if (!is_mod_var_[v] || !open_root_[v]) continue;
        if (cfg_.preserve_v_zero && !is_x_var_[v]) continue;
        if (regime_ == Kc2Regime::SPARSE_CONE && is_x_var_[v]) continue;
        const float pe = p0_eff((int) v);
        if (pe > 0.35f && pe < 0.65f)
          emit_update((int) v, (kc2_splitmix64(sbase ^ (uint64_t) v) & 1ULL) ? +1 : -1);
      }
      rebuild_burst_top();
      if (cur_level > 0) {
        out_force_restart = true;
        last_restart_confl_ = confl;
        stats_.restarts_requested++;
      }
      return true;
    }
  }
  return false;
}

int Kc2Adaptive::decide_burst(int64_t confl, size_t cur_level, const std::vector<int8_t> &val) {
  if (!active() || cfg_.mode != Kc2Mode::FULL) return 0;
  if (cur_level >= (size_t) std::max(0, cfg_.burst_depth)) return 0;
  if (confl0_set_ && (confl - epoch_start_confl_) >= (int64_t) std::max(0, cfg_.burst_confl)) return 0;
  for (int v : burst_top_) {
    if (v > 0 && (size_t) v < val.size() && val[(size_t) v] == 0) {
      stats_.burst_decisions++;
      return (p0_eff(v) >= 0.5f) ? -v : v;
    }
  }
  return 0;
}

std::string Kc2Adaptive::summary() const {
  char buf[256];
  snprintf(buf, sizeof(buf),
           "mode=%s v0=%d pxl=%d root_bp=%.2fms zones=(A:%u B:%u C:%u) mu0=%+.3f f_inv=%.3f "
           "regime=%s->%s(sw=%llu) rx=%.3f rv=%.3f ex=%+.3f flips=%llu resculpts=%llu burst=%llu",
           kc2_mode_name(cfg_.mode),
           cfg_.preserve_v_zero ? 1 : 0,
           cfg_.protect_x_v0_lock ? 1 : 0,
           (double) stats_.root_bp_us / 1000.0,
           stats_.zone_a_cnt, stats_.zone_b_cnt, stats_.zone_c_cnt,
           (double) stats_.root_mu0, (double) stats_.root_f_inv,
           kc2_regime_name((Kc2Regime) stats_.init_regime),
           kc2_regime_name((Kc2Regime) stats_.final_regime),
           (unsigned long long) stats_.regime_switches,
           (double) stats_.last_r_hostile,
           (double) stats_.last_r_v,
           (double) stats_.last_excess_hostile,
           (unsigned long long) stats_.var_flips,
           (unsigned long long) stats_.epoch_resculpts,
           (unsigned long long) stats_.burst_decisions);
  std::string out(buf);
  if (cfg_.px_release_confl > 0) out += " pxr=" + std::to_string(cfg_.px_release_confl);
  return out;
}

} // namespace shaman
