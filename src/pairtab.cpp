#include "pairtab.hpp"

namespace shaman {

Tables::Tables() {
  // --- bitwise functions -------------------------------------------------
  for (int fn = 0; fn < 3; fn++) {
    // out pair value for input pair values (ka, kb, kc)
    uint8_t outk[4][4][4];
    for (int ka = 0; ka < 4; ka++)
      for (int kb = 0; kb < 4; kb++)
        for (int kc = 0; kc < 4; kc++) {
          int o = fn3_eval(fn, ka & 1, kb & 1, kc & 1);
          int o2 = fn3_eval(fn, ka >> 1, kb >> 1, kc >> 1);
          outk[ka][kb][kc] = (uint8_t) (o + 2 * o2);
        }
    for (unsigned idx = 0; idx < 65536; idx++) {
      unsigned ma = idx & 15, mb = (idx >> 4) & 15, mc = (idx >> 8) & 15,
               mo = (idx >> 12) & 15;
      unsigned na = 0, nb = 0, nc = 0, no = 0;
      for (int ka = 0; ka < 4; ka++) {
        if (!(ma >> ka & 1)) continue;
        for (int kb = 0; kb < 4; kb++) {
          if (!(mb >> kb & 1)) continue;
          for (int kc = 0; kc < 4; kc++) {
            if (!(mc >> kc & 1)) continue;
            int ko = outk[ka][kb][kc];
            if (!(mo >> ko & 1)) continue;
            na |= 1u << ka; nb |= 1u << kb; nc |= 1u << kc; no |= 1u << ko;
          }
        }
      }
      fn3[fn][idx] = (uint16_t) (na | nb << 4 | nc << 8 | no << 12);
    }
  }
  // --- adder output bit tables ------------------------------------------
  for (int b = 0; b < 3; b++) {
    for (int v = 0; v < 4; v++) bitv[b][v] = 0;
    for (int S = 0; S < 8; S++)
      for (int S2 = 0; S2 < 8; S2++) {
        int v = ((S >> b) & 1) + 2 * ((S2 >> b) & 1);
        bitv[b][v] |= 1ULL << (S + 8 * S2);
      }
    for (int m = 0; m < 16; m++) {
      uint64_t r = 0;
      for (int v = 0; v < 4; v++)
        if (m >> v & 1) r |= bitv[b][v];
      bitm[b][m] = r;
    }
  }
  // --- carry state tables -------------------------------------------------
  for (int p = 0; p < 2; p++) {
    for (int S = 0; S < 8; S++) {
      int t = (S >> 1) & 1, T = (S >> 2) & 1;
      ns[p][S] = (uint8_t) ((t + p) + 3 * T);
    }
    for (int byte = 0; byte < 256; byte++) {
      unsigned r = 0;
      for (int S = 0; S < 8; S++)
        if (byte >> S & 1) r |= 1u << ns[p][S];
      nsf[p][byte] = (uint8_t) r;
    }
    for (int set = 0; set < 64; set++) {
      unsigned r = 0;
      for (int S = 0; S < 8; S++)
        if (set >> ns[p][S] & 1) r |= 1u << S;
      inv[p][set] = (uint8_t) r;
      inv2[p][set] = (uint16_t) (r * 0x0101u);
    }
  }
  // --- two-operand sum bitboard LUT ---------------------------------------
  for (int m0 = 0; m0 < 16; m0++) {
    const uint64_t s0 = sum_add(1ULL, (Mask) m0);
    for (int m1 = 0; m1 < 16; m1++) sum2[m0 | (m1 << 4)] = sum_add(s0, (Mask) m1);
  }
  // --- boundary carry-in LUT ----------------------------------------------
  for (int mt = 0; mt < 16; mt++)
    for (int mT2 = 0; mT2 < 16; mT2++) {
      uint16_t r = 0;
      for (int tv = 0; tv < 4; tv++) {
        if (!(mt >> tv & 1)) continue;
        for (int Tv = 0; Tv < 4; Tv++) {
          if (!(mT2 >> Tv & 1)) continue;
          int c = (tv & 1) + (Tv & 1), c2 = (tv >> 1) + (Tv >> 1);
          r |= (uint16_t) (1u << (c + 6 * c2));
        }
      }
      bound_c[(mt << 4) | mT2] = r;
    }
  // --- 4-lane 64-bit sign masks for AVX2 ----------------------------------
  for (int m = 0; m < 16; m++)
    for (int l = 0; l < 4; l++)
      lane_mask4[m][l] = (m >> l & 1) ? -1LL : 0LL;
  // --- L1-resident fn3 tables (1 KB total) --------------------------------
  for (int ma = 0; ma < 16; ma++)
    for (int mb = 0; mb < 16; mb++) {
      uint8_t r = 0;
      for (int ka = 0; ka < 4; ka++)
        if ((ma >> ka) & 1)
          for (int kb = 0; kb < 4; kb++)
            if ((mb >> kb) & 1) r |= (uint8_t) (1u << (ka ^ kb));
      xor2[(ma << 4) | mb] = r;
    }
  for (int m = 0; m < 16; m++) {
    uint64_t a = 0, b = 0, c = 0;
    for (int ka = 0; ka < 4; ka++)
      for (int kb = 0; kb < 4; kb++)
        for (int kc = 0; kc < 4; kc++) {
          const uint64_t bit = 1ULL << (ka + 4 * kb + 16 * kc);
          if ((m >> ka) & 1) a |= bit;
          if ((m >> kb) & 1) b |= bit;
          if ((m >> kc) & 1) c |= bit;
        }
    fn3_ma[m] = a;
    fn3_mb[m] = b;
    fn3_mc[m] = c;
  }
  for (int fn = 0; fn < 3; fn++) {
    uint64_t single[4] = {0, 0, 0, 0};
    for (int ka = 0; ka < 4; ka++)
      for (int kb = 0; kb < 4; kb++)
        for (int kc = 0; kc < 4; kc++) {
          int o = fn3_eval(fn, ka & 1, kb & 1, kc & 1) + 2 * fn3_eval(fn, ka >> 1, kb >> 1, kc >> 1);
          single[o] |= 1ULL << (ka + 4 * kb + 16 * kc);
        }
    for (int m = 0; m < 16; m++) {
      uint64_t r = 0;
      for (int ko = 0; ko < 4; ko++)
        if ((m >> ko) & 1) r |= single[ko];
      fn3_mo[fn][m] = r;
    }
    for (int k = 0; k < 4; k++) {
      fn3_co[fn][k] = 0xFFFFULL << (16 * k);
      fn3_co[fn][4 + k] = single[k];
    }
  }
}

const Tables TAB;

bool adder_feasible(const AdderMasks &in, int lo, int hi) {
  const int n = in.n;
  uint64_t F = 1;
  if (lo > 0) {
    Mask bT2 = (lo >= 2 && (in.hasT >> (lo - 2) & 1)) ? in.T[lo - 2] : M_ZERO;
    Mask bp = (in.hasT >> (lo - 1) & 1) ? in.T[lo - 1] : M_ZERO;
    F = boundary_states(in.t[lo - 1], bT2, bp);
  }
  for (int j = lo; j <= hi && F; j++) {
    uint64_t S = n >= 2 ? TAB.sum2[in.op[0][j] | (in.op[1][j] << 4)] : sum_add(1ULL, in.op[0][j]);
    for (int k = 2; k < n; k++) S = sum_add(S, in.op[k][j]);
    Mask mT = (in.hasT >> j & 1) ? in.T[j] : M_ZERO;
    F = step_fwd(F, S, ok_totals(in.z[j], in.t[j], mT));
  }
  return F != 0;
}

bool adder_filter(const AdderMasks &in, int lo, int hi, AdderMasks &out) {
  const int n = in.n;
  uint64_t F[33], P[32], OK[32];
  // carry masks as seen by the window's lower boundary
  Mask bt = M_ZERO, bT2 = M_ZERO, bp = M_ZERO;
  if (lo == 0) {
    F[0] = 1; // no carry enters column 0
  } else {
    bt = in.t[lo - 1];
    if (lo >= 2 && (in.hasT >> (lo - 2) & 1)) bT2 = in.T[lo - 2];
    if (in.hasT >> (lo - 1) & 1) bp = in.T[lo - 1];
    F[lo] = boundary_states(bt, bT2, bp);
  }
  if (!F[lo]) return false;
  for (int j = lo; j <= hi; j++) {
    uint64_t S = n >= 2 ? TAB.sum2[in.op[0][j] | (in.op[1][j] << 4)] : sum_add(1ULL, in.op[0][j]);
    for (int k = 2; k < n; k++) S = sum_add(S, in.op[k][j]);
    P[j] = S;
    Mask mT = (in.hasT >> j & 1) ? in.T[j] : M_ZERO;
    OK[j] = ok_totals(in.z[j], in.t[j], mT);
    F[j + 1] = step_fwd(F[j], P[j], OK[j]);
    if (!F[j + 1]) return false;
  }
  if (&out != &in) out = in;
  uint64_t alive = F[hi + 1];
  for (int j = hi; j >= lo; j--) {
    uint64_t reach = 0, A = 0;
    uint64_t alive_in;
    if (alive == F[j + 1]) {
      alive_in = step_bwd_full<true>(F[j], P[j], OK[j], reach, A);
    } else {
      uint64_t G[2][2];
      make_G(alive, G);
      alive_in = step_bwd<true>(F[j], P[j], OK[j], G, reach, A);
    }
    // outputs of column j
    Mask nz, nt, nT;
    extract_reach_masks(reach, nz, nt, nT);
    out.z[j] = in.z[j] & nz;
    out.t[j] = in.t[j] & nt;
    if (in.hasT >> j & 1) out.T[j] = in.T[j] & nT;
    // operands of column j
    uint64_t pre[6], need[6];
    pre[0] = 1;
    for (int k = 0; k < n; k++) pre[k + 1] = sum_add(pre[k], in.op[k][j]);
    need[n] = A;
    for (int k = n - 1; k >= 0; k--) need[k] = sum_sub(need[k + 1], in.op[k][j]);
    for (int k = 0; k < n; k++) {
      Mask m = in.op[k][j], nm = 0;
      for (int v = 0; v < 4; v++)
        if ((m >> v & 1) && ((pre[k] << PAIR_SHIFT[v]) & need[k + 1]))
          nm |= (Mask) (1 << v);
      out.op[k][j] = nm;
    }
    alive = alive_in;
  }
  if (lo > 0) {
    // which boundary carry values still lead to an alive state
    Mask nt = 0, nT2 = 0, np = 0;
    for (int tv = 0; tv < 4; tv++) {
      if (!(bt >> tv & 1)) continue;
      for (int Tv = 0; Tv < 4; Tv++) {
        if (!(bT2 >> Tv & 1)) continue;
        int c = (tv & 1) + (Tv & 1), c2 = (tv >> 1) + (Tv >> 1);
        for (int pv = 0; pv < 4; pv++) {
          if (!(bp >> pv & 1)) continue;
          int s = c + 3 * (pv & 1), s2 = c2 + 3 * (pv >> 1);
          if (alive >> (s + 6 * s2) & 1) {
            nt |= (Mask) (1 << tv); nT2 |= (Mask) (1 << Tv); np |= (Mask) (1 << pv);
          }
        }
      }
    }
    out.t[lo - 1] = nt;
    if (lo >= 2 && (in.hasT >> (lo - 2) & 1)) out.T[lo - 2] = nT2;
    if (in.hasT >> (lo - 1) & 1) out.T[lo - 1] = np;
  }
  return true;
}

// Brute force over all operand values (inside their masks) of the first
// `width` columns.  Reference semantics for the tests.
bool adder_filter_bruteforce(const AdderMasks &in, int width, AdderMasks &out) {
  const int n = in.n;
  AdderMasks acc;
  std::memset(&acc, 0, sizeof acc);
  acc.n = n; acc.hasT = in.hasT;
  const int cells = n * width;
  int cur[160];
  // odometer over allowed pair values
  for (int i = 0; i < cells; i++) {
    Mask m = in.op[i / width][i % width];
    if (!m) { out = acc; return false; }
    cur[i] = __builtin_ctz(m);
  }
  bool any = false;
  for (;;) {
    int zv[32], tv[32], Tv[32];
    bool ok = true;
    for (int copy = 0; copy < 2 && ok; copy++) {
      int t[34] = {0}, T[34] = {0};
      for (int j = 0; j < width; j++) {
        int S = 0;
        for (int k = 0; k < n; k++) S += (cur[k * width + j] >> copy) & 1;
        if (j >= 1) S += t[j - 1];
        if (j >= 2 && (in.hasT >> (j - 2) & 1)) S += T[j - 2];
        int z = S & 1;
        t[j] = (S >> 1) & 1;
        T[j] = (S >> 2) & 1;
        if (!(in.hasT >> j & 1) && T[j]) { ok = false; break; }
        if (copy == 0) { zv[j] = z; tv[j] = t[j]; Tv[j] = T[j]; }
        else { zv[j] |= z << 1; tv[j] |= t[j] << 1; Tv[j] |= T[j] << 1; }
      }
    }
    for (int j = 0; j < width && ok; j++) {
      if (!(in.z[j] >> zv[j] & 1)) ok = false;
      if (!(in.t[j] >> tv[j] & 1)) ok = false;
      if ((in.hasT >> j & 1) && !(in.T[j] >> Tv[j] & 1)) ok = false;
    }
    if (ok) {
      any = true;
      for (int j = 0; j < width; j++) {
        for (int k = 0; k < n; k++) acc.op[k][j] |= (Mask) (1 << cur[k * width + j]);
        acc.z[j] |= (Mask) (1 << zv[j]);
        acc.t[j] |= (Mask) (1 << tv[j]);
        acc.T[j] |= (Mask) (1 << Tv[j]);
      }
    }
    // next
    int i = 0;
    for (; i < cells; i++) {
      Mask m = in.op[i / width][i % width];
      int v = cur[i] + 1;
      while (v < 4 && !(m >> v & 1)) v++;
      if (v < 4) { cur[i] = v; break; }
      cur[i] = __builtin_ctz(m);
    }
    if (i == cells) break;
  }
  out = acc;
  return any;
}

} // namespace shaman
