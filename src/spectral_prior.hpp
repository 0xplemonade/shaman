// spectral_prior.hpp -- Analytical <1ms Fourier-Null (w = 1, 4) Spectral Cavity Prior
// for Dedicated SAT-Hunter Portfolio Arm (--spectral-sat).
//
// Exploits the SHA-256 Z_32 comb-filter destructive-interference nulls of
// Sigma0(2,13,22) * Sigma1(6,11,25) at w=1 (0.225) and w=4 (0.414):
// projects head/tail boundary signed differences onto low-gain cyclic harmonics,
// interpolates across open cavity rounds with W[s] forcing, and emits 100%-sound
// CaDiCaL decision phase hints (S->phase) without adding any clauses.
#pragma once
#include "model.hpp"
#include "pairtab.hpp"
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <vector>

namespace shaman {

// Convert shaman::Mask (bit0='0'(0,0), bit1='u'(1,0), bit2='n'(0,1), bit3='1'(1,1))
// to standard 4BP mask (bit0='0'(0,0), bit1='n'(0,1), bit2='u'(1,0), bit3='1'(1,1))
// used by Spectral_Prior.
static inline uint8_t shaman_mask_to_4bp(Mask m) {
  return (uint8_t) ((m & 0x9u) | ((m & 0x2u) << 1) | ((m & 0x4u) >> 1));
}

struct SpectralTables {
  static constexpr double PI = 3.14159265358979323846;
  double cos_tb[17][32]{};
  double sin_tb[17][32]{};
  double H_S0[17]{}, H_S1[17]{}, G_joint[17]{};
  double gain_wt[17]{};

  SpectralTables() {
    for (int w = 0; w <= 16; ++w) {
      for (int b = 0; b < 32; ++b) {
        const double ang = 2.0 * PI * (double) (w * b) / 32.0;
        cos_tb[w][b] = std::cos(ang);
        sin_tb[w][b] = std::sin(ang);
      }
      auto gain = [](int freq, int r1, int r2, int r3) {
        std::complex<double> z(0.0, 0.0);
        for (int r : {r1, r2, r3}) {
          const double ang = -2.0 * PI * (double) (freq * r) / 32.0;
          z += std::complex<double>(std::cos(ang), std::sin(ang));
        }
        return std::abs(z);
      };
      H_S0[w] = gain(w, 2, 13, 22);
      H_S1[w] = gain(w, 6, 11, 25);
      G_joint[w] = H_S0[w] * H_S1[w];
      const double g = (w == 0) ? 0.5 : G_joint[w];
      double wt = 1.0 / (g * g + 0.10);
      if (w == 1 || w == 4) wt *= 2.0;
      gain_wt[w] = wt;
    }
  }
};

static inline const SpectralTables &get_spectral_tables() {
  static const SpectralTables tbl;
  return tbl;
}

// Compute analytical Fourier-Null (w=1,4) cavity phase literals directly from
// ShaProp's post-propagation pair-bit masks. Returns signed external literals
// (+v / -v) ready for CaDiCaL::Solver::phase() and ShaProp::set_decide_phase().
static inline void compute_spectral_prior_phases(
    const Model &M, const Mask *mask,
    int open_lo, int open_hi,
    double conf_thresh,
    std::vector<int> &out_lits)
{
  out_lits.clear();
  if (open_lo > open_hi || M.steps <= 0) return;
  open_lo = std::max(0, std::min(M.steps - 1, open_lo));
  open_hi = std::max(open_lo, std::min(M.steps - 1, open_hi));

  const SpectralTables &st = get_spectral_tables();

  auto word_sign_bias = [&](const WordPB &wp, double out[32]) -> bool {
    bool nonzero = false;
    for (int b = 0; b < 32; ++b) {
      const int pbid = wp[b];
      const uint8_t m = (pbid > 0 && (size_t) pbid < M.pb.size()) ? shaman_mask_to_4bp(mask[(size_t) pbid]) : 0xFu;
      const int cnt = __builtin_popcount((unsigned) m);
      const double u = (m & 4u) ? 1.0 : 0.0;
      const double n = (m & 2u) ? 1.0 : 0.0;
      const double v = cnt > 0 ? (u - n) / (double) cnt : 0.0;
      out[b] = v;
      if (v != 0.0) nonzero = true;
    }
    return nonzero;
  };

  auto filter_null = [&](const double in[32], double out[32]) {
    double re[17]{}, im[17]{};
    for (int w = 0; w <= 16; ++w) {
      double r = 0.0, imv = 0.0;
      for (int b = 0; b < 32; ++b) {
        r += in[b] * st.cos_tb[w][b];
        imv -= in[b] * st.sin_tb[w][b];
      }
      re[w] = r * st.gain_wt[w];
      im[w] = imv * st.gain_wt[w];
    }
    double maxabs = 1e-9;
    for (int b = 0; b < 32; ++b) {
      double v = re[0] / 32.0;
      for (int w = 1; w <= 15; ++w)
        v += (2.0 / 32.0) * (re[w] * st.cos_tb[w][b] - im[w] * st.sin_tb[w][b]);
      v += (1.0 / 32.0) * (re[16] * st.cos_tb[16][b]);
      out[b] = v;
      if (std::abs(v) > maxabs) maxabs = std::abs(v);
    }
    for (int b = 0; b < 32; ++b) out[b] /= maxabs;
  };

  auto fetch_boundary = [&](const std::vector<WordPB> &arr, int s0, int step_dir, double out[32]) {
    for (int k = 0; k < 3; ++k) {
      const int s = s0 + k * step_dir;
      const int idx = s + 4;
      if (idx < 0 || idx >= (int) arr.size()) break;
      if (word_sign_bias(arr[(size_t) idx], out)) return;
    }
    for (int b = 0; b < 32; ++b) out[b] = 0.0;
  };

  double headA[32]{}, tailA[32]{}, headE[32]{}, tailE[32]{};
  double fHeadA[32]{}, fTailA[32]{}, fHeadE[32]{}, fTailE[32]{};
  const int sH = std::max(-4, open_lo - 1);
  const int sT = std::min(M.steps - 1, open_hi + 1);
  fetch_boundary(M.A, sH, -1, headA);
  fetch_boundary(M.A, sT, +1, tailA);
  fetch_boundary(M.E, sH, -1, headE);
  fetch_boundary(M.E, sT, +1, tailE);
  filter_null(headA, fHeadA);
  filter_null(tailA, fTailA);
  filter_null(headE, fHeadE);
  filter_null(tailE, fTailE);

  const int span = std::max(1, open_hi - open_lo + 2);
  out_lits.reserve((size_t) (open_hi - open_lo + 1) * 192u);

  for (int s = open_lo; s <= open_hi; ++s) {
    const double alpha = (double) (s - open_lo + 1) / (double) span;
    double wbias[32]{}, fW[32]{};
    if (s >= 0 && (size_t) s < M.W.size()) {
      word_sign_bias(M.W[(size_t) s], wbias);
      filter_null(wbias, fW);
    }
    const size_t idx = (size_t) (s + 4);
    if (idx >= M.A.size() || idx >= M.E.size()) continue;

    for (int reg = 0; reg < 2; ++reg) {
      const WordPB &wp = (reg == 0) ? M.A[idx] : M.E[idx];
      for (int b = 0; b < 32; ++b) {
        const int pbid = wp[b];
        if (pbid <= 0 || (size_t) pbid >= M.pb.size()) continue;
        const uint8_t dom = shaman_mask_to_4bp(mask[(size_t) pbid]);
        if (__builtin_popcount((unsigned) dom) <= 1) continue;

        const double wave = (reg == 0)
                                ? ((1.0 - alpha) * fHeadA[b] + alpha * fTailA[b] + 0.4 * fW[b])
                                : ((1.0 - alpha) * fHeadE[b] + alpha * fTailE[b] + 0.6 * fW[b]);
        const double amp = std::clamp(std::abs(wave), 0.0, 1.0);
        const double p_diff = 0.08 + 0.32 * amp;
        const double p_u = (wave >= 0.0) ? (p_diff * 0.72) : (p_diff * 0.28);
        const double p_n = p_diff - p_u;
        const double p_eq = 1.0 - p_diff;
        double q[4] = {0.5 * p_eq, p_n, p_u, 0.5 * p_eq};
        double z = 0.0;
        for (int k = 0; k < 4; ++k) {
          if (!((dom >> k) & 1u)) q[k] = 0.0;
          z += q[k];
        }
        if (z <= 1e-12) continue;
        for (int k = 0; k < 4; ++k) q[k] /= z;

        const double pD = q[1] + q[2];
        const double pL = q[2] + q[3];
        const double pR = q[1] + q[3];
        const PairBit &pb = M.pb[(size_t) pbid];
        if (pb.d > 0 && std::abs(pD - 0.5) >= conf_thresh)
          out_lits.push_back(pD > 0.5 ? pb.d : -pb.d);
        if (pb.f > 0 && std::abs(pL - 0.5) >= conf_thresh)
          out_lits.push_back(pL > 0.5 ? pb.f : -pb.f);
        if (pb.g > 0 && pb.g != pb.f && std::abs(pR - 0.5) >= conf_thresh)
          out_lits.push_back(pR > 0.5 ? pb.g : -pb.g);
      }
    }
  }
}

} // namespace shaman
