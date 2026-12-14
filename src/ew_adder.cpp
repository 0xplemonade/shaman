// ew_adder.cpp -- Exact O(1) 6-operand virtual EW derived adder LUTs & reference filters.
#include "ew_adder.hpp"
#include <cstring>

namespace shaman {

EwTables::EwTables() {
  std::memset(fwd_fin, 0, sizeof fwd_fin);
  std::memset(inv_c, 0, sizeof inv_c);
  std::memset(inv_p, 0, sizeof inv_p);

  // Build single-c forward masks first, then OR over all 64 subsets frow.
  uint8_t single_fwd[6][2][128];
  std::memset(single_fwd, 0, sizeof single_fwd);
  for (int c = 0; c < 6; ++c) {
    for (int z0 = 0; z0 < 2; ++z0) {
      for (int prow = 0; prow < 128; ++prow) {
        uint8_t out = 0;
        for (int p = 0; p < 7; ++p) {
          if (!((prow >> p) & 1)) continue;
          const int s = p + c;
          if ((s & 1) == z0) out |= (uint8_t)(1u << (s >> 1));
        }
        single_fwd[c][z0][prow] = out;
      }
    }
  }
  for (int frow = 0; frow < 64; ++frow) {
    for (int z0 = 0; z0 < 2; ++z0) {
      for (int prow = 0; prow < 128; ++prow) {
        uint8_t out = 0;
        for (int c = 0; c < 6; ++c) {
          if ((frow >> c) & 1) out |= single_fwd[c][z0][prow];
        }
        fwd_fin[frow][z0][prow] = out;
      }
    }
  }

  // Backward inverse tables: inv_c[arow][z0][prow] and inv_p[arow][z0][frow]
  for (int arow = 0; arow < 64; ++arow) {
    for (int z0 = 0; z0 < 2; ++z0) {
      for (int prow = 0; prow < 128; ++prow) {
        uint8_t cmask = 0;
        for (int c = 0; c < 6; ++c) {
          if (single_fwd[c][z0][prow] & arow) cmask |= (uint8_t)(1u << c);
        }
        inv_c[arow][z0][prow] = cmask;
      }
      for (int frow = 0; frow < 64; ++frow) {
        uint8_t pmask = 0;
        for (int p = 0; p < 7; ++p) {
          for (int c = 0; c < 6; ++c) {
            if (!((frow >> c) & 1)) continue;
            const int s = p + c;
            if ((s & 1) == z0 && ((arow >> (s >> 1)) & 1)) {
              pmask |= (uint8_t)(1u << p);
              break;
            }
          }
        }
        inv_p[arow][z0][frow] = pmask;
      }
    }
  }
}

const EwTables EW_TAB;

bool ew_feasible(const EwMasks &in, int lo, int hi) {
  uint64_t F = (lo == 0) ? 1ULL : ALL_STATES;
  for (int j = lo; j <= hi && F; ++j) {
    const uint64_t P = ew_col_sum(in.op[0][j], in.op[1][j], in.op[2][j],
                                  in.op[3][j], in.op[4][j], in.op[5][j]);
    F = ew_step_fwd(F, P, in.z[j]);
  }
  return F != 0;
}

bool ew_filter(const EwMasks &in, int lo, int hi, EwMasks &out) {
  uint64_t F[33], P[32];
  F[lo] = (lo == 0) ? 1ULL : ALL_STATES;
  for (int j = lo; j <= hi; ++j) {
    P[j] = ew_col_sum(in.op[0][j], in.op[1][j], in.op[2][j],
                      in.op[3][j], in.op[4][j], in.op[5][j]);
    F[j + 1] = ew_step_fwd(F[j], P[j], in.z[j]);
    if (!F[j + 1]) return false;
  }
  if (&out != &in) out = in;
  uint64_t alive = F[hi + 1];
  for (int j = hi; j >= lo; --j) {
    uint64_t alive_in = 0, need_P = 0;
    Mask nz = 0;
    ew_step_bwd(F[j], P[j], in.z[j], alive, alive_in, need_P, nz);
    out.z[j] = (Mask)(in.z[j] & nz);
    uint64_t pre[7], need[7];
    pre[0] = 1ULL;
    for (int k = 0; k < 6; ++k) pre[k + 1] = sum_add(pre[k], in.op[k][j]);
    need[6] = need_P;
    for (int k = 5; k >= 1; --k) need[k] = sum_sub(need[k + 1], in.op[k][j]);
    for (int k = 0; k < 6; ++k) {
      const Mask m = in.op[k][j];
      Mask nm = 0;
      for (int v = 0; v < 4; ++v)
        if (((m >> v) & 1) && ((pre[k] << PAIR_SHIFT[v]) & need[k + 1]))
          nm |= (Mask)(1u << v);
      out.op[k][j] = nm;
    }
    alive = alive_in;
  }
  return true;
}

// Exhaustive brute-force reference for small widths (width <= 3), checking
// E[j] = (op0[j] + ... + op5[j] + c[j]) & 1, c[j+1] = (op0[j] + ... + op5[j] + c[j]) >> 1, c[0]=0.
bool ew_filter_bruteforce(const EwMasks &in, int width, EwMasks &out) {
  EwMasks acc;
  std::memset(&acc, 0, sizeof acc);
  const int cells = 6 * width;
  int cur[24];
  for (int i = 0; i < cells; ++i) {
    Mask m = in.op[i / width][i % width];
    if (!m) { out = acc; return false; }
    cur[i] = __builtin_ctz(m);
  }
  bool any = false;
  for (;;) {
    int zv[4] = {0, 0, 0, 0};
    bool ok = true;
    for (int copy = 0; copy < 2 && ok; ++copy) {
      int c = 0;
      for (int j = 0; j < width; ++j) {
        int S = c;
        for (int k = 0; k < 6; ++k) S += (cur[k * width + j] >> copy) & 1;
        const int z = S & 1;
        c = S >> 1;
        if (copy == 0) zv[j] = z;
        else zv[j] |= z << 1;
      }
    }
    for (int j = 0; j < width && ok; ++j) {
      if (!((in.z[j] >> zv[j]) & 1)) ok = false;
    }
    if (ok) {
      any = true;
      for (int j = 0; j < width; ++j) {
        for (int k = 0; k < 6; ++k) acc.op[k][j] |= (Mask)(1u << cur[k * width + j]);
        acc.z[j] |= (Mask)(1u << zv[j]);
      }
    }
    int i = 0;
    for (; i < cells; ++i) {
      Mask m = in.op[i / width][i % width];
      int v = cur[i] + 1;
      while (v < 4 && !((m >> v) & 1)) ++v;
      if (v < 4) { cur[i] = v; break; }
      cur[i] = __builtin_ctz(m);
    }
    if (i == cells) break;
  }
  out = acc;
  return any;
}

} // namespace shaman
