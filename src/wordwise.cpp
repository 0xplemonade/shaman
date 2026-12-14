#include "wordwise.hpp"
#include <utility>

namespace shaman {

// The original enumerates up to 2^10 assignments per island.  Variables of
// one column are interchangeable (each adds 2^column), so it suffices to know
// how many of them are 1, and a dynamic programme over carry sets gives the
// same answers.  A carry set is a bit mask over carry values; a column holds
// nv <= 4 variables and nk <= 2 constant ones, so carries stay below 6.

// Expand a 6-bit carry mask (bits 0..5) to even bit positions (0, 2, 4, 6, 8, 10).
static const uint16_t EXPAND_EVEN[64] = {
    0x000, 0x001, 0x004, 0x005, 0x010, 0x011, 0x014, 0x015,
    0x040, 0x041, 0x044, 0x045, 0x050, 0x051, 0x054, 0x055,
    0x100, 0x101, 0x104, 0x105, 0x110, 0x111, 0x114, 0x115,
    0x140, 0x141, 0x144, 0x145, 0x150, 0x151, 0x154, 0x155,
    0x400, 0x401, 0x404, 0x405, 0x410, 0x411, 0x414, 0x415,
    0x440, 0x441, 0x444, 0x445, 0x450, 0x451, 0x454, 0x455,
    0x500, 0x501, 0x504, 0x505, 0x510, 0x511, 0x514, 0x515,
    0x540, 0x541, 0x544, 0x545, 0x550, 0x551, 0x554, 0x555,
};

// Carries out of a column, given the carries into it (`in`); the column's
// total must have the parity of the target bit.
static inline uint32_t carry_step(uint32_t in, int nv, int nk, int bit) {
  uint32_t tot = in;
  if (nv >= 1) tot |= in << 1;
  if (nv >= 2) tot |= in << 2;
  if (nv >= 3) tot |= in << 3;
  if (nv >= 4) tot |= in << 4;
  uint32_t x = ((tot << nk) >> bit) & 0x5555u;
  x = (x | (x >> 1)) & 0x3333u;
  x = (x | (x >> 2)) & 0x0F0Fu;
  return (x | (x >> 4)) & 0x00FFu;
}

// Carries of `in` from which a column with a ones among its variables
// reaches a carry of `out`.
static inline uint32_t carry_back(uint32_t in, uint32_t out, int a, int nk, int bit) {
  const uint32_t valid_t = (uint32_t) EXPAND_EVEN[out & 63u] << bit;
  return in & (valid_t >> (nk + a));
}

// Columns lo..hi form an island; carry 0 enters, and none may leave unless
// `ovf` (the last island, which may wrap around 2^32).  F[b] holds the carries
// into column b that the columns below can produce.  Sets known/one for the
// columns whose variables the island forces.  `quirks`: as published (modes
// 1 and 3).
static void island(const int *nv, const int *nk, uint32_t K, const uint32_t *F, int lo, int hi, bool ovf,
                   bool quirks, uint32_t &known, uint32_t &one) {
  uint32_t cols = 0;
  for (int b = lo; b <= hi; b++)
    if (nv[b]) cols |= 1u << b;
  if (!cols) return;
  const uint32_t acc = ovf ? F[hi + 1] : F[hi + 1] & 1u;
  if (!acc) {
    if (quirks) known |= cols; // no solution: the original's empty pattern reads as 0
    return;
  }
  uint32_t f0 = 0, f1 = 0, B = acc;
  for (int b = hi; b >= lo; b--) {
    uint32_t va = 0, nb = 0; // counts of ones some solution has, carries in
    for (int a = 0; a <= nv[b]; a++) {
      const uint32_t r = carry_back(F[b], B, a, nk[b], K >> b & 1);
      if (r) { va |= 1u << a; nb |= r; }
    }
    if (nv[b] && va == 1u) f0 |= 1u << b;
    else if (nv[b] && va == 1u << nv[b]) f1 |= 1u << b;
    B = nb;
  }
  if (quirks) {
    // The original seeds every variable's pattern with the island's first
    // variable in the first solution it enumerates, so a forced variable
    // survives only with that value.  Variables are the bits of a counter,
    // lower columns first: the first solution has the fewest ones in the top
    // column, then in the next, ..., and puts a column's ones first.
    const int first = __builtin_ctz(cols);
    uint32_t out = acc;
    int a0 = 0;
    for (int b = hi; b >= first; b--)
      for (int a = 0; a <= nv[b]; a++) {
        const uint32_t r = carry_back(F[b], out, a, nk[b], K >> b & 1);
        if (r) { out = r; a0 = a; break; }
      }
    if (a0) f0 = 0;
    else f1 = 0;
  }
  known |= f0 | f1;
  one |= f1;
}

int ww_propagate(const WwWord *w, int nw, uint32_t target, int mode, WwDerived *out, uint32_t hyp) {
  int nv[32] = {}, nk[32] = {};
  uint32_t K = target, u1 = 0, u2 = 0;
  for (int i = 0; i < nw; i++) {
    K += w[i].q | w[i].x | w[i].n; // their -2^b moves to the target
    for (uint32_t m = w[i].q; m; m &= m - 1) nv[__builtin_ctz(m)]++;
    for (uint32_t m = (w[i].q | w[i].x) << 1; m; m &= m - 1) nv[__builtin_ctz(m)]++;
    u2 |= u1 & w[i].u;
    u1 ^= w[i].u;
  }
  // a 'u' is a constant one; two in one column make one in the next
  for (uint32_t m = u1; m; m &= m - 1) nk[__builtin_ctz(m)]++;
  for (uint32_t m = u2 << 1; m; m &= m - 1) nk[__builtin_ctz(m)]++;

  const bool quirks = mode == 1 || mode == 3, prune = mode >= 3;
  // Islands that end below the lowest hypothesis column go to known/one,
  // the others to known_h/one_h, which a dead sum drops.
  const int lowh = prune && hyp ? __builtin_ctz(hyp) : 32;
  uint32_t known = 0, one = 0, known_h = 0, one_h = 0, F[33];
  int start = -1, cnt = 0, dead = -1;
  for (int b = 0; b < 32; b++) {
    if (start < 0) {
      if (!nv[b] && !nk[b]) {
        // carry 0 enters and the column adds nothing
        if (prune && (K >> b & 1)) { dead = b; break; } // dead: this bit cannot be made
        continue;
      }
      start = b;
      cnt = 0;
      F[b] = 1;
    }
    cnt += nv[b];
    if (cnt > 10) break; // this island and every column above stay open
    F[b + 1] = carry_step(F[b], nv[b], nk[b], K >> b & 1);
    if (prune && !F[b + 1]) { dead = b; break; } // dead: no carry survives, the island has no solution
    const bool ovf = (F[b + 1] & ~1u) != 0; // a solution can carry out
    if (ovf && b < 31) continue;
    if (b < lowh) island(nv, nk, K, F, start, b, ovf, quirks, known, one);
    else island(nv, nk, K, F, start, b, ovf, quirks, known_h, one_h);
    start = -1;
  }
  if (dead < 0) {
    known |= known_h;
    one |= one_h;
  }
  // An 'x' bit's variable sits one column up; a '?' bit reads its low one.
  const uint32_t kx = known >> 1, ox = one >> 1;
  for (int i = 0; i < nw; i++) {
    WwDerived &o = out[i];
    const uint32_t z = w[i].q & known & ~one;
    o.u = w[i].x & kx & ox;
    o.n = w[i].x & kx & ~ox;
    o.dash = w[i].q & known & one;
    o.x = 0;
    if (quirks) o.n |= z; // the original's 'n'
    else o.x = z;
  }
  return dead;
}

int ww_addition(const WwWord *words, int nin, unsigned plus, int mode, int idx[2], WwDerived out[2], bool prune_hyp,
                bool *dead) {
  if (dead) *dead = false;
  WwWord open[2];
  uint32_t sum = 0; // output difference minus input differences, known words
  uint32_t hyp = 0; // columns where an intermediate input's '?' is read as '-'
  int nopen = 0;
  bool in_open = false, out_open = false;
  for (int k = 0; k <= nin; k++) {
    WwWord w = words[k];
    if (k < nin && !(plus >> k & 1)) { // intermediate input: '?' is '-'
      hyp |= w.q;
      w.q = 0;
    }
    if (w.q | w.x) {
      if (nopen < 2) { idx[nopen] = k; open[nopen] = w; }
      nopen++;
      (k == nin ? out_open : in_open) = true;
    } else {
      const uint32_t d = w.u - w.n;
      sum += k == nin ? d : 0u - d;
    }
  }
  if (nopen == 0 || nopen > 2) return 0;
  if (!prune_hyp || mode < 3) hyp = 0;
  int d;
  if (in_open && out_open) {
    if (mode < 3) return 0;
    // input - output = sum: the output's difference enters negated (a '?'
    // read as '-' moves either side by -1, 0 or +1: its sign does not matter)
    std::swap(open[1].u, open[1].n);
    d = ww_propagate(open, 2, sum, mode, out, hyp);
    std::swap(out[1].u, out[1].n);
  } else
    d = ww_propagate(open, nopen, out_open ? 0u - sum : sum, mode, out, hyp);
  if (dead) *dead = d >= 0;
  return nopen;
}

} // namespace shaman
