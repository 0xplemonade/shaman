// Brute-force validation of the pair-domain primitives.
#include "../src/pairtab.hpp"
#include <cstdio>
#include <cstdlib>
#include <random>
using namespace shaman;

static std::mt19937_64 rng(12345);
static const Mask REPR[11] = {0xF, 0x9, 0x6, 0x5, 0xA, 0x3, 0xC, 0x1, 0x2, 0x4, 0x8};

static Mask rnd_mask(int style) {
  unsigned r = (unsigned) (rng() % 100);
  if (style == 0) { // realistic: only masks an assignment can produce
    if (r < 35) return 0xF;
    if (r < 60) return REPR[1 + rng() % 6];
    return REPR[7 + rng() % 4];
  }
  Mask m = (Mask) (1 + rng() % 15); // any non-empty mask
  return m;
}

static uint32_t hasT_for(int n) {
  uint32_t h = 0;
  for (int j = 0; j < 32; j++) {
    int cnt = n + (j >= 1) + ((j >= 2 && (h >> (j - 2) & 1)) ? 1 : 0);
    if (cnt > 3) h |= 1u << j;
  }
  return h;
}

static long long fails = 0, checks = 0;
#define CHECK(c, ...) do { checks++; if (!(c)) { fails++; if (fails < 20) { printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); } } } while (0)

static void test_fn3() {
  for (int fn = 0; fn < 3; fn++)
    for (int it = 0; it < 200000; it++) {
      Mask m[4];
      for (int i = 0; i < 4; i++) m[i] = (Mask) (rng() % 16);
      unsigned idx = m[0] | m[1] << 4 | m[2] << 8 | m[3] << 12;
      unsigned r = TAB.fn3[fn][idx];
      Mask n[4] = {0, 0, 0, 0};
      for (int a = 0; a < 4; a++) for (int b = 0; b < 4; b++) for (int c = 0; c < 4; c++) {
        if (!(m[0] >> a & 1) || !(m[1] >> b & 1) || !(m[2] >> c & 1)) continue;
        int o = fn3_eval(fn, a & 1, b & 1, c & 1) + 2 * fn3_eval(fn, a >> 1, b >> 1, c >> 1);
        if (!(m[3] >> o & 1)) continue;
        n[0] |= 1 << a; n[1] |= 1 << b; n[2] |= 1 << c; n[3] |= 1 << o;
      }
      unsigned e = n[0] | n[1] << 4 | n[2] << 8 | n[3] << 12;
      CHECK(r == e, "fn3 %d idx %x got %x want %x", fn, idx, r, e);
    }
}

static bool same(const AdderMasks &a, const AdderMasks &b, int n, int w, uint32_t hasT, const char *what) {
  bool ok = true;
  for (int j = 0; j < w; j++) {
    for (int k = 0; k < n; k++) if (a.op[k][j] != b.op[k][j]) ok = false;
    if (a.z[j] != b.z[j] || a.t[j] != b.t[j]) ok = false;
    if ((hasT >> j & 1) && a.T[j] != b.T[j]) ok = false;
  }
  (void) what;
  return ok;
}

static void random_adder(AdderMasks &in, int n, int w, int style) {
  std::memset(&in, 0, sizeof in);
  in.n = n; in.hasT = hasT_for(n);
  for (int j = 0; j < 32; j++) {
    for (int k = 0; k < 5; k++) in.op[k][j] = (j < w && k < n) ? rnd_mask(style) : M_ALL;
    in.z[j] = j < w ? rnd_mask(style) : M_ALL;
    in.t[j] = j < w ? ((rng() % 3) ? M_ALL : rnd_mask(style)) : M_ALL;
    in.T[j] = j < w ? ((rng() % 3) ? M_ALL : rnd_mask(style)) : M_ALL;
  }
}

static void test_adder(int n, int w, int iters, int style) {
  long long sat = 0, unsat = 0, pruned = 0;
  for (int it = 0; it < iters; it++) {
    AdderMasks in, bf, dp;
    random_adder(in, n, w, style);
    double prod = 1;
    for (int j = 0; j < w; j++) for (int k = 0; k < n; k++) prod *= __builtin_popcount(in.op[k][j]);
    if (prod > 2e5) { it--; continue; }
    bool rb = adder_filter_bruteforce(in, w, bf);
    bool rd = adder_filter(in, 0, w - 1, dp);
    CHECK(rb == rd, "adder n=%d w=%d sat mismatch bf=%d dp=%d", n, w, rb, rd);
    if (rb && rd) {
      sat++;
      // brute force returns supported sets; intersect with input masks
      AdderMasks e = bf;
      for (int j = 0; j < w; j++) { e.z[j] &= in.z[j]; e.t[j] &= in.t[j]; e.T[j] &= in.T[j]; }
      bool ok = same(dp, e, n, w, in.hasT, "full");
      CHECK(ok, "adder n=%d w=%d masks differ (it %d)", n, w, it);
      for (int j = 0; j < w; j++) for (int k = 0; k < n; k++) if (dp.op[k][j] != in.op[k][j]) pruned++;
      // windows must be sound relaxations of the full filter
      for (int rep = 0; rep < 4; rep++) {
        int lo = (int) (rng() % w), hi = lo + (int) (rng() % (w - lo));
        AdderMasks wn;
        bool rw = adder_filter(in, lo, hi, wn);
        CHECK(rw, "window [%d,%d] conflict but full sat", lo, hi);
        if (!rw) continue;
        bool sup = true;
        for (int j = 0; j < w; j++) {
          for (int k = 0; k < n; k++) if ((wn.op[k][j] & dp.op[k][j]) != dp.op[k][j]) sup = false;
          if ((wn.z[j] & dp.z[j]) != dp.z[j]) sup = false;
          if ((wn.t[j] & dp.t[j]) != dp.t[j]) sup = false;
          if ((in.hasT >> j & 1) && (wn.T[j] & dp.T[j]) != dp.T[j]) sup = false;
        }
        CHECK(sup, "window [%d,%d] removed a supported value (n=%d w=%d)", lo, hi, n, w);
      }
      // feasibility test agrees with the filter: a value is pruned exactly
      // when restricting the cell to that value is infeasible
      for (int rep = 0; rep < 6; rep++) {
        int j = (int) (rng() % w), k = (int) (rng() % (n + 3));
        AdderMasks t2 = in;
        Mask *cell = k < n ? &t2.op[k][j] : k == n ? &t2.z[j] : k == n + 1 ? &t2.t[j] : &t2.T[j];
        const Mask *res = k < n ? &dp.op[k][j] : k == n ? &dp.z[j] : k == n + 1 ? &dp.t[j] : &dp.T[j];
        if (k == n + 2 && !(in.hasT >> j & 1)) continue;
        Mask orig = *cell;
        for (int v = 0; v < 4; v++) {
          if (!(orig >> v & 1)) continue;
          *cell = (Mask) (1 << v);
          bool feas = adder_feasible(t2, 0, w - 1);
          CHECK(feas == (bool) (*res >> v & 1), "feasible/filter disagree n=%d w=%d col %d cell %d v %d", n, w, j, k, v);
        }
      }
      // idempotence
      AdderMasks again;
      bool r2 = adder_filter(dp, 0, w - 1, again);
      CHECK(r2 && same(again, dp, n, w, in.hasT, "idem"), "not idempotent n=%d w=%d", n, w);
    } else unsat++;
  }
  printf("adder n=%d w=%d style=%d: sat %lld unsat %lld operand-cells pruned %lld\n", n, w, style, sat, unsat, pruned);
}

// A window [lo,hi] must equal brute force of the same columns when the lower
// boundary carries are known exactly (singleton masks), which makes the window
// self-contained.
static void test_window_exact(int n, int w, int iters) {
  for (int it = 0; it < iters; it++) {
    AdderMasks in;
    random_adder(in, n, w, 0);
    // pick concrete operand values for column 0 so carries into column 1 are fixed
    for (int k = 0; k < n; k++) in.op[k][0] = (Mask) (1 << (rng() % 4));
    in.z[0] = in.t[0] = in.T[0] = M_ALL;
    AdderMasks full, bf;
    double prod = 1;
    for (int j = 0; j < w; j++) for (int k = 0; k < n; k++) prod *= __builtin_popcount(in.op[k][j]);
    if (prod > 2e5) { it--; continue; }
    bool rb = adder_filter_bruteforce(in, w, bf);
    bool rf = adder_filter(in, 0, w - 1, full);
    CHECK(rb == rf, "window-exact sat mismatch");
    if (!rf) continue;
    // now fix column 0 outputs to the forced values and filter window [1, w-1]
    AdderMasks in2 = in;
    in2.z[0] = full.z[0]; in2.t[0] = full.t[0]; if (in.hasT & 1) in2.T[0] = full.T[0];
    AdderMasks wn;
    bool rw = adder_filter(in2, 1, w - 1, wn);
    CHECK(rw, "window-exact conflict");
    if (!rw) continue;
    bool ok = true;
    for (int j = 1; j < w; j++) {
      for (int k = 0; k < n; k++) if (wn.op[k][j] != full.op[k][j]) ok = false;
      if (wn.z[j] != full.z[j] || wn.t[j] != full.t[j]) ok = false;
      if ((in.hasT >> j & 1) && wn.T[j] != full.T[j]) ok = false;
    }
    CHECK(ok, "window [1,%d] differs from full filter with fixed column 0 (n=%d)", w - 1, n);
  }
  printf("window-exact n=%d w=%d ok\n", n, w);
}

int main() {
  test_fn3();
  printf("fn3 tables ok (%lld checks, %lld fails)\n", checks, fails);
  for (int style = 0; style < 2; style++) {
    test_adder(2, 5, 4000, style);
    test_adder(3, 4, 3000, style);
    test_adder(4, 3, 3000, style);
    test_adder(5, 3, 2000, style);
    test_adder(5, 4, 600, style);
    test_adder(2, 8, 1500, style);
    test_adder(3, 6, 800, style);
  }
  test_window_exact(2, 5, 2000);
  test_window_exact(3, 4, 2000);
  test_window_exact(4, 3, 2000);
  test_window_exact(5, 3, 1500);
  printf("checks %lld fails %lld\n", checks, fails);
  return fails ? 1 : 0;
}
