// test_ew_adder.cpp -- Exhaustive brute-force verification of 6-operand virtual EW adder LUTs.
#include "ew_adder.hpp"
#include <cstdio>
#include <cstring>

using namespace shaman;

static uint64_t rng_s = 0x123456789ABCDEF0ULL;
static uint32_t xrnd() {
  rng_s ^= rng_s << 13;
  rng_s ^= rng_s >> 7;
  rng_s ^= rng_s << 17;
  return (uint32_t)rng_s;
}

static Mask rand_mask(int max_bits) {
  static const Mask M1[4] = {1, 2, 4, 8};
  static const Mask M2[6] = {3, 5, 6, 9, 10, 12};
  static const Mask M3[4] = {7, 11, 13, 14};
  uint32_t r = xrnd() % 100;
  if (max_bits == 1 || r < 45) return M1[xrnd() & 3];
  if (max_bits == 2 || r < 80) return M2[xrnd() % 6];
  if (r < 93) return M3[xrnd() & 3];
  return 0xF;
}

int main() {
  long checked = 0, sat_cnt = 0, unsat_cnt = 0;

  // Test 1: width=2 with rich masks (up to 4^12 worst case -> keep product <= ~60,000)
  for (int tc = 0; tc < 2000; ++tc) {
    EwMasks in, out_fast, out_bf;
    std::memset(&in, 0, sizeof in);
    const int width = (tc < 1400) ? 2 : 3;
    uint64_t prod = 1;
    for (int j = 0; j < width; ++j) {
      in.z[j] = rand_mask(4);
      for (int k = 0; k < 6; ++k) {
        int lim = (prod > 4096) ? 1 : ((prod > 512) ? 2 : 4);
        in.op[k][j] = rand_mask(lim);
        prod *= (uint64_t)__builtin_popcount((unsigned)in.op[k][j]);
      }
    }
    bool bf_ok = ew_filter_bruteforce(in, width, out_bf);
    bool fast_ok = ew_filter(in, 0, width - 1, out_fast);
    bool feas_ok = ew_feasible(in, 0, width - 1);
    if (bf_ok != fast_ok || bf_ok != feas_ok) {
      fprintf(stderr, "FAIL tc=%d width=%d: bf=%d fast=%d feas=%d\n", tc, width, bf_ok, fast_ok, feas_ok);
      return 1;
    }
    if (bf_ok) {
      sat_cnt++;
      for (int j = 0; j < width; ++j) {
        if (out_bf.z[j] != out_fast.z[j]) {
          fprintf(stderr, "FAIL z mismatch tc=%d j=%d: bf=%x fast=%x\n", tc, j, out_bf.z[j], out_fast.z[j]);
          return 1;
        }
        for (int k = 0; k < 6; ++k) {
          if (out_bf.op[k][j] != out_fast.op[k][j]) {
            fprintf(stderr, "FAIL op mismatch tc=%d k=%d j=%d: bf=%x fast=%x\n",
                    tc, k, j, out_bf.op[k][j], out_fast.op[k][j]);
            return 1;
          }
        }
      }
    } else {
      unsat_cnt++;
    }
    checked++;
  }

  // Test 2: Exact 32-bit random SHA-256 identity check:
  // A + E + sg1 + ch + K + W == E4 (mod 2^32) -> singleton masks MUST pass & fail on 1-bit flip!
  for (int tc = 0; tc < 1000; ++tc) {
    uint32_t wL[6], wR[6];
    uint32_t e4L = 0, e4R = 0;
    for (int k = 0; k < 6; ++k) {
      wL[k] = xrnd();
      wR[k] = (k == 4) ? wL[k] : xrnd(); // K same in both
      e4L += wL[k];
      e4R += wR[k];
    }
    EwMasks in, out;
    for (int j = 0; j < 32; ++j) {
      for (int k = 0; k < 6; ++k) {
        int v = ((wL[k] >> j) & 1) + 2 * ((wR[k] >> j) & 1);
        in.op[k][j] = (Mask)(1u << v);
      }
      int zv = ((e4L >> j) & 1) + 2 * ((e4R >> j) & 1);
      in.z[j] = (Mask)(1u << zv);
    }
    // Free W[j] completely (0xF) -> ew_filter MUST uniquely recover exact W[j] for ALL 32 bits!
    EwMasks openW = in;
    for (int j = 0; j < 32; ++j) openW.op[5][j] = 0xF;
    if (!ew_filter(openW, 0, 31, out)) {
      fprintf(stderr, "FAIL 32-bit open-W recovery unsat tc=%d\n", tc);
      return 1;
    }
    for (int j = 0; j < 32; ++j) {
      if (out.op[5][j] != in.op[5][j]) {
        fprintf(stderr, "FAIL 32-bit open-W bit %d mismatch: got %x want %x\n", j, out.op[5][j], in.op[5][j]);
        return 1;
      }
    }
    // Flip 1 bit of K -> MUST become UNSAT!
    int fb = (int)(xrnd() & 31);
    in.op[4][fb] = (in.op[4][fb] == 1) ? 8 : 1;
    if (ew_feasible(in, 0, 31)) {
      fprintf(stderr, "FAIL 32-bit K-mutation NOT detected tc=%d bit=%d\n", tc, fb);
      return 1;
    }
    checked += 2;
  }

  printf("test_ew_adder PASS: %ld checks (%ld sat, %ld unsat, 1000 32-bit exact W-recoveries + K-mutations)\n",
         checked, sat_cnt, unsat_cnt);
  return 0;
}
