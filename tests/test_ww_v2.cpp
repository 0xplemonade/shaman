// test_ww_v2.cpp -- Brute-force soundness and edge-case verifier for --ww-v2
// (ww_propagate_v2 & ww_addition_v2): verifies 0 unsound derivations across
// nw=1..5, bit-31 'x' exact delta, cnt>10 islands, and hyp!='0' dead sums.
#include "../src/wordwise.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace shaman;

static bool check_bit_allowed(const WwWord &w, const WwDerived &d, int b, int val_diff) {
  // val_diff in {-1, 0, +1}: if d derives a condition on bit b, val_diff must satisfy it!
  const uint32_t m = 1u << b;
  if (d.u & m) return val_diff == +1;
  if (d.n & m) return val_diff == -1;
  if (d.dash & m) return val_diff == 0;
  if (d.x & m) return val_diff == +1 || val_diff == -1;
  (void) w;
  return true;
}

static bool test_small_bruteforce(int width, int nw, int ncases, uint64_t seed) {
  std::mt19937_64 rng(seed);
  const uint32_t mask = (width == 32) ? 0xFFFFFFFFu : ((1u << width) - 1u);
  long checked = 0, derived_bits = 0, sol_cases = 0, dead_cases = 0, fails = 0;

  for (int tc = 0; tc < ncases; tc++) {
    WwWord w[6];
    int open_pos[64], open_word[64], open_kind[64], nopen_bits = 0;
    for (int i = 0; i < nw; i++) {
      w[i] = WwWord{};
      for (int b = 0; b < width; b++) {
        int r = (int) (rng() % 10);
        uint32_t bit = 1u << b;
        if (r == 0 && nopen_bits < 10) {
          w[i].q |= bit;
          open_pos[nopen_bits] = b; open_word[nopen_bits] = i; open_kind[nopen_bits] = 0;
          nopen_bits++;
        } else if (r == 1 && nopen_bits < 10) {
          w[i].x |= bit;
          open_pos[nopen_bits] = b; open_word[nopen_bits] = i; open_kind[nopen_bits] = 1;
          nopen_bits++;
        } else if (r == 2) {
          w[i].u |= bit;
        } else if (r == 3) {
          w[i].n |= bit;
        }
      }
    }
    uint32_t target = (uint32_t) (rng() & mask);
    // For width < 32, mask upper bits of target and pad words with '-' so carries above width-1
    // don't interfere; we actually test full 32-bit mod arithmetic by placing open bits near bit 31 too!
    WwDerived out[6];
    uint32_t hyp = (rng() % 3 == 0) ? ((uint32_t) rng() & mask) : 0u;
    int dead = ww_propagate_v2(w, nw, target, out, hyp);
    if (dead >= 0) dead_cases++;

    // Enumerate ALL concrete assignments to the open bits (plus optional hyp perturbation!)
    // For each open bit: kind 0 ('?') in {-1, 0, +1}, kind 1 ('x') in {-1, +1}.
    // Wait: if hyp != 0, a true solution only has to agree mod 2^lowh where lowh = ctz(hyp)!
    int lowh = hyp ? __builtin_ctz(hyp) : 32;
    uint32_t mod_mask = (lowh == 0) ? 0u : (lowh >= 32 ? 0xFFFFFFFFu : ((1u << lowh) - 1u));

    int choice[64] = {};
    int max_c[64];
    for (int k = 0; k < nopen_bits; k++) max_c[k] = open_kind[k] == 0 ? 3 : 2;
    uint32_t base_sum = 0;
    for (int i = 0; i < nw; i++) base_sum += w[i].u - w[i].n;

    bool any_exact_sol = false;
    bool any_mod_sol = false;
    for (;;) {
      uint32_t cur_sum = base_sum;
      for (int k = 0; k < nopen_bits; k++) {
        int b = open_pos[k];
        int dv = open_kind[k] == 0 ? (choice[k] - 1) : (choice[k] == 0 ? -1 : +1);
        cur_sum += (uint32_t) dv << b;
      }
      if (cur_sum == target) {
        any_exact_sol = true;
        // Every derived bit of out[] MUST hold for this exact solution!
        for (int k = 0; k < nopen_bits; k++) {
          int i = open_word[k], b = open_pos[k];
          int dv = open_kind[k] == 0 ? (choice[k] - 1) : (choice[k] == 0 ? -1 : +1);
          if (!check_bit_allowed(w[i], out[i], b, dv)) {
            fails++;
            if (fails <= 5)
              printf("FAIL exact sol violated: tc=%d nw=%d w=%d b=%d dv=%d dead=%d hyp=%08x\n",
                     tc, nw, i, b, dv, dead, hyp);
          }
        }
      }
      if (dead >= 0 && hyp != 0 && ((cur_sum & mod_mask) == (target & mod_mask))) {
        any_mod_sol = true;
        // When dead >= 0 and hyp != 0, every derived bit MUST hold for ALL mod-2^lowh solutions!
        for (int k = 0; k < nopen_bits; k++) {
          int i = open_word[k], b = open_pos[k];
          int dv = open_kind[k] == 0 ? (choice[k] - 1) : (choice[k] == 0 ? -1 : +1);
          if (!check_bit_allowed(w[i], out[i], b, dv)) {
            fails++;
            if (fails <= 5)
              printf("FAIL hyp-mod sol violated: tc=%d nw=%d w=%d b=%d dv=%d dead=%d lowh=%d\n",
                     tc, nw, i, b, dv, dead, lowh);
          }
        }
      }
      int p = 0;
      while (p < nopen_bits) {
        if (++choice[p] < max_c[p]) break;
        choice[p++] = 0;
      }
      if (p == nopen_bits) break;
    }
    if (any_exact_sol && dead >= 0) {
      fails++;
      if (fails <= 5) printf("FAIL false dead: tc=%d nw=%d dead=%d\n", tc, nw, dead);
    }
    if (any_exact_sol) sol_cases++;
    for (int i = 0; i < nw; i++)
      derived_bits += __builtin_popcount(out[i].u | out[i].n | out[i].dash | out[i].x);
    checked++;
    (void) any_mod_sol;
  }
  printf("ww_v2 bruteforce width=%2d nw=%d: %ld cases (%ld sol, %ld dead), %ld derived bits, %ld fails\n",
         width, nw, checked, sol_cases, dead_cases, derived_bits, fails);
  return fails == 0;
}

// Test bit-31 'x' exact delta, cnt > 10 islands, and real concrete SHA-256 additions (nopen=1..5)
static bool test_concrete_additions(int ncases, uint64_t seed) {
  std::mt19937_64 rng(seed);
  long checked = 0, derived_calls = 0, nopen35_calls = 0, b31x_known = 0, fails = 0;

  for (int tc = 0; tc < ncases; tc++) {
    int nin = 2 + (int) (rng() % 4); // 2..5 inputs
    uint32_t f[6], g[6];
    uint32_t sum_f = 0, sum_g = 0;
    for (int k = 0; k < nin; k++) {
      f[k] = (uint32_t) rng();
      // Give realistic sparse differences (~1..6 active bits per word)
      uint32_t diff = 0;
      int nb = (int) (rng() % 6);
      for (int t = 0; t < nb; t++) diff |= 1u << (rng() % 32);
      if (rng() % 3 == 0) diff |= 0x80000000u; // heavily test bit-31 diff!
      g[k] = f[k] ^ diff;
      sum_f += f[k];
      sum_g += g[k];
    }
    f[nin] = sum_f;
    g[nin] = sum_g;

    // Coarsen concrete pair into valid WwWords (some bits '?', some 'x', some known)
    WwWord w[6];
    unsigned plus = (unsigned) ((1u << nin) | (rng() & ((1u << nin) - 1u)));
    int exact_nopen = 0;
    for (int k = 0; k <= nin; k++) {
      w[k] = WwWord{};
      uint32_t u = f[k] & ~g[k], n = ~f[k] & g[k];
      for (int b = 0; b < 32; b++) {
        uint32_t m = 1u << b;
        int r = (int) (rng() % 100);
        if (b == 31 && ((u | n) & m) && r < 70) {
          w[k].x |= m; // bit-31 'x'!
        } else if (r < 12) {
          w[k].q |= m;
        } else if (((u | n) & m) && r < 55) {
          w[k].x |= m;
        } else if (u & m) {
          w[k].u |= m;
        } else if (n & m) {
          w[k].n |= m;
        }
      }
      bool is_interm = (k < nin) && !(plus >> k & 1);
      uint32_t q_eff = is_interm ? 0u : w[k].q;
      if (q_eff == 0 && (w[k].x & 0x7FFFFFFFu) == 0 && (w[k].x & 0x80000000u)) b31x_known++;
      if (q_eff | (w[k].x & 0x7FFFFFFFu)) exact_nopen++;
    }

    int idx[6];
    WwDerived out[6];
    bool dead = false;
    int nd = ww_addition_v2(w, nin, plus, idx, out, &dead);
    if (nd > 0) derived_calls++;
    if (nd >= 3) nopen35_calls++;

    // Check soundness: if NO intermediate input had an active bit hidden under '?' (i.e. true hyp = 0),
    // then `dead` MUST be false AND every derived bit MUST match the concrete pair (f, g)!
    bool hyp_violated = false;
    uint32_t hyp_first_viol = 32;
    for (int k = 0; k < nin; k++) {
      if (plus >> k & 1) continue;
      uint32_t bad = w[k].q & (f[k] ^ g[k]);
      if (bad) {
        hyp_violated = true;
        uint32_t pos = (uint32_t) __builtin_ctz(bad);
        if (pos < hyp_first_viol) hyp_first_viol = pos;
      }
    }
    if (!hyp_violated && dead) {
      fails++;
      if (fails <= 5) printf("FAIL concrete addition false dead: tc=%d nin=%d nd=%d\n", tc, nin, nd);
    }
    for (int i = 0; i < nd; i++) {
      int k = idx[i];
      for (int b = 0; b < 32; b++) {
        // If hyp was NOT violated (or if dead && b < hyp_first_viol, wait: if !dead and hyp was violated,
        // the intermediate '?' was treated as '-' so derivations >= lowh can disagree with concrete pair --
        // that's why wordwise is a decision heuristic; when !hyp_violated OR (dead && b < lowh), it MUST agree!)
        if (hyp_violated && !dead) continue;
        int dv = (int) ((f[k] >> b) & 1u) - (int) ((g[k] >> b) & 1u);
        if (!check_bit_allowed(w[k], out[i], b, dv)) {
          fails++;
          if (fails <= 5)
            printf("FAIL concrete addition derivation mismatch: tc=%d k=%d b=%d dv=%d dead=%d hyp_viol=%d\n",
                   tc, k, b, dv, (int) dead, (int) hyp_violated);
        }
      }
    }
    checked++;
  }
  printf("ww_v2 concrete additions: %ld cases, %ld derived (%ld with nopen=3..5), %ld bit31-x exact words, %ld fails\n",
         checked, derived_calls, nopen35_calls, b31x_known, fails);
  return fails == 0;
}

// Specifically test cnt > 10 islands (e.g., 16+ variables in one island!)
static bool test_large_island() {
  // Construct 1 word with 16 consecutive '?' bits in cols 0..15 (32 variables in one island!),
  // and target = 0x00000001 with all bits 16..31 '-' -> actually force a known bit pattern!
  // Better: 1 word with 'x' in bits 0..14 (15 variables in cols 1..15) and target = 0x00007FFF (all +1s = 'u'!).
  // Sum_{b=0}^{14} (+2^b) = 2^15 - 1 = 0x7FFF. The ONLY assignment in {-1,+1}^15 summing to 0x7FFF is ALL 'u'!
  WwWord w[1];
  w[0].x = 0x00007FFFu; // 15 'x' bits -> 15 vars in one island (> 10!)
  WwDerived out[1];
  int dead = ww_propagate_v2(w, 1, 0x00007FFFu, out, 0);
  if (dead >= 0 || out[0].u != 0x00007FFFu || out[0].n != 0) {
    printf("FAIL large island (15 vars all 'u'): dead=%d u=%08x n=%08x\n", dead, out[0].u, out[0].n);
    return false;
  }
  // Test bit-31 'x' exact delta: word 0 has ONLY bit 31 'x', word 1 has bit 30 'x', target = 0x40000000 (+2^30):
  // Delta(w0) = 2^31. So Delta(w1) = 2^30 - 2^31 = -2^30 (mod 2^32) -> w1 bit 30 MUST be 'n'!
  WwWord ws[3];
  ws[0].x = 0x80000000u; // exact delta 2^31
  ws[1].x = 0x40000000u; // bit 30 'x'
  ws[2].u = 0x40000000u; // output = +2^30
  int idx[6];
  WwDerived dout[6];
  bool is_dead = false;
  int nd = ww_addition_v2(ws, 2, 0x7u, idx, dout, &is_dead);
  if (is_dead || nd != 1 || idx[0] != 1 || dout[0].n != 0x40000000u) {
    printf("FAIL bit-31 'x' exact delta test: dead=%d nd=%d idx0=%d n=%08x\n",
           (int) is_dead, nd, nd ? idx[0] : -1, nd ? dout[0].n : 0);
    return false;
  }
  printf("ww_v2 targeted tests (cnt=15 > 10 island + bit-31 'x' exact delta): PASS\n");
  return true;
}

int main() {
  bool ok = true;
  ok &= test_large_island();
  ok &= test_small_bruteforce(8, 1, 10000, 101);
  ok &= test_small_bruteforce(8, 2, 10000, 102);
  ok &= test_small_bruteforce(8, 3, 10000, 103);
  ok &= test_small_bruteforce(8, 4, 8000, 104);
  ok &= test_small_bruteforce(8, 5, 6000, 105);
  ok &= test_small_bruteforce(32, 3, 10000, 203);
  ok &= test_small_bruteforce(32, 5, 8000, 205);
  ok &= test_concrete_additions(100000, 301);
  if (!ok) {
    printf("test_ww_v2: FAILED\n");
    return 1;
  }
  printf("test_ww_v2: ALL PASSED (0 failures)\n");
  return 0;
}
