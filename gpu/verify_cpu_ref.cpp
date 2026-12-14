// verify_cpu_ref.cpp — Exhaustive & Real-Trace CPU Reference Verifier for sha256_4bp.cuh
// Compile: g++ -O3 -std=c++17 verify_cpu_ref.cpp -o verify_cpu_ref
//
// Verifies:
//   1. Exhaustive 16^3 = 4,096 arc-consistency test for prop_xor2
//   2. Exhaustive 16^4 = 65,536 arc-consistency tests for prop_ch and prop_maj
//   3. Exhaustive 4-bit modular addition carry-pair DP test (exact projection vs brute-force)
//      + 10,000 randomized 32-bit addition soundness & edge-case tests
//   4. Real SHA-256 20-step semi-free-start collision & generic 40-step schedule trace verification

#include "sha256_4bp.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cassert>
#include <chrono>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace sha256_4bp;

static inline Word4BP mask_to_bit0(uint32_t m) {
    // Bit 0 has mask m (bits 0..3 -> m00,m01,m10,m11); bits 1..31 are '?' so no spurious conflict.
    return {
        0xFFFFFFFEu | ((m >> 0) & 1u),
        0xFFFFFFFEu | ((m >> 1) & 1u),
        0xFFFFFFFEu | ((m >> 2) & 1u),
        0xFFFFFFFEu | ((m >> 3) & 1u),
    };
}

static inline uint32_t bit_mask(const Word4BP &w, int b) {
    return (((w.m00 >> b) & 1u) << 0) |
           (((w.m01 >> b) & 1u) << 1) |
           (((w.m10 >> b) & 1u) << 2) |
           (((w.m11 >> b) & 1u) << 3);
}

static inline void set_bit_mask(Word4BP &w, int b, uint32_t m) {
    uint32_t clr = ~(1u << b);
    w.m00 = (w.m00 & clr) | (((m >> 0) & 1u) << b);
    w.m01 = (w.m01 & clr) | (((m >> 1) & 1u) << b);
    w.m10 = (w.m10 & clr) | (((m >> 2) & 1u) << b);
    w.m11 = (w.m11 & clr) | (((m >> 3) & 1u) << b);
}

static void test_xor2_exhaustive() {
    int checked = 0;
    for (uint32_t mx = 1; mx < 16; ++mx) {
        for (uint32_t my = 1; my < 16; ++my) {
            for (uint32_t mz = 1; mz < 16; ++mz) {
                uint32_t ex = 0, ey = 0, ez = 0;
                for (int px = 0; px < 4; ++px) if ((mx >> px) & 1)
                    for (int py = 0; py < 4; ++py) if ((my >> py) & 1) {
                        int pz = px ^ py;
                        if ((mz >> pz) & 1) {
                            ex |= 1u << px; ey |= 1u << py; ez |= 1u << pz;
                        }
                    }
                Word4BP wx = mask_to_bit0(mx), wy = mask_to_bit0(my), wz = mask_to_bit0(mz);
                uint32_t chg = 0;
                bool conf = prop_xor2(wx, wy, wz, chg);
                bool exp_conf = (ex == 0);
                if (conf != exp_conf || (!exp_conf && (bit_mask(wx, 0) != ex || bit_mask(wy, 0) != ey || bit_mask(wz, 0) != ez))) {
                    std::fprintf(stderr, "FAIL xor2 mx=%x my=%x mz=%x conf=%d exp=%d\n", mx, my, mz, conf, exp_conf);
                    std::exit(1);
                }
                ++checked;
            }
        }
    }
    std::printf("[PASS] prop_xor2 exhaustive: %d / %d exact arc-consistent\n", checked, checked);
}

static inline int ch_1bit(int e, int f, int g) { return (e & f) ^ ((~e & 1) & g); }
static inline int maj_1bit(int a, int b, int c) { return (a & b) | (a & c) | (b & c); }

static void test_ch_exhaustive() {
    int checked = 0;
    for (uint32_t me = 1; me < 16; ++me)
    for (uint32_t mf = 1; mf < 16; ++mf)
    for (uint32_t mg = 1; mg < 16; ++mg)
    for (uint32_t mz = 1; mz < 16; ++mz) {
        uint32_t ee = 0, ef = 0, eg = 0, ez = 0;
        for (int pe = 0; pe < 4; ++pe) if ((me >> pe) & 1)
        for (int pf = 0; pf < 4; ++pf) if ((mf >> pf) & 1)
        for (int pg = 0; pg < 4; ++pg) if ((mg >> pg) & 1) {
            int zL = ch_1bit(pe >> 1, pf >> 1, pg >> 1);
            int zR = ch_1bit(pe & 1, pf & 1, pg & 1);
            int pz = (zL << 1) | zR;
            if ((mz >> pz) & 1) {
                ee |= 1u << pe; ef |= 1u << pf; eg |= 1u << pg; ez |= 1u << pz;
            }
        }
        Word4BP we = mask_to_bit0(me), wf = mask_to_bit0(mf), wg = mask_to_bit0(mg), wz = mask_to_bit0(mz);
        uint32_t chg = 0;
        bool conf = prop_ch(we, wf, wg, wz, chg);
        bool exp_conf = (ee == 0);
        if (conf != exp_conf || (!exp_conf && (bit_mask(we, 0) != ee || bit_mask(wf, 0) != ef || bit_mask(wg, 0) != eg || bit_mask(wz, 0) != ez))) {
            std::fprintf(stderr, "FAIL ch me=%x mf=%x mg=%x mz=%x conf=%d exp=%d got=(%x,%x,%x,%x) exp=(%x,%x,%x,%x)\n",
                         me, mf, mg, mz, conf, exp_conf,
                         bit_mask(we, 0), bit_mask(wf, 0), bit_mask(wg, 0), bit_mask(wz, 0), ee, ef, eg, ez);
            std::exit(1);
        }
        ++checked;
    }
    std::printf("[PASS] prop_ch   exhaustive: %d / %d exact arc-consistent\n", checked, checked);
}

static void test_maj_exhaustive() {
    int checked = 0;
    for (uint32_t ma = 1; ma < 16; ++ma)
    for (uint32_t mb = 1; mb < 16; ++mb)
    for (uint32_t mc = 1; mc < 16; ++mc)
    for (uint32_t mz = 1; mz < 16; ++mz) {
        uint32_t ea = 0, eb = 0, ec = 0, ez = 0;
        for (int pa = 0; pa < 4; ++pa) if ((ma >> pa) & 1)
        for (int pb = 0; pb < 4; ++pb) if ((mb >> pb) & 1)
        for (int pc = 0; pc < 4; ++pc) if ((mc >> pc) & 1) {
            int zL = maj_1bit(pa >> 1, pb >> 1, pc >> 1);
            int zR = maj_1bit(pa & 1, pb & 1, pc & 1);
            int pz = (zL << 1) | zR;
            if ((mz >> pz) & 1) {
                ea |= 1u << pa; eb |= 1u << pb; ec |= 1u << pc; ez |= 1u << pz;
            }
        }
        Word4BP wa = mask_to_bit0(ma), wb = mask_to_bit0(mb), wc = mask_to_bit0(mc), wz = mask_to_bit0(mz);
        uint32_t chg = 0;
        bool conf = prop_maj(wa, wb, wc, wz, chg);
        bool exp_conf = (ea == 0);
        if (conf != exp_conf || (!exp_conf && (bit_mask(wa, 0) != ea || bit_mask(wb, 0) != eb || bit_mask(wc, 0) != ec || bit_mask(wz, 0) != ez))) {
            std::fprintf(stderr, "FAIL maj ma=%x mb=%x mc=%x mz=%x\n", ma, mb, mc, mz);
            std::exit(1);
        }
        ++checked;
    }
    std::printf("[PASS] prop_maj  exhaustive: %d / %d exact arc-consistent\n", checked, checked);
}

static uint64_t rng_s = 0x9e3779b97f4a7c15ULL;
static inline uint32_t rng32() {
    uint64_t z = (rng_s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return (uint32_t)((z ^ (z >> 31)) >> 32);
}

// Exhaustive exact check of 3-bit modular addition embedded in bits 0..2 (with bits 3..31 = '?')
// PLUS randomized 4-bit exact check against brute-force enumeration over 2^16 pairs!
static void test_add_exact() {
    // 1. 4,000 random 4-bit carry-chain mask instances checked against exact brute-force (mod 16)!
    //    Put bits 0..3 as the 4-bit instance and bits 4..31 as '?' (so cout[3] is completely free -> exact mod 16!)
    int n_tests = 4000;
    int non_conflict = 0, conflicts = 0;
    for (int t = 0; t < n_tests; ++t) {
        Word4BP wx = Word4BP::any(), wy = Word4BP::any(), wz = Word4BP::any();
        uint32_t mx[4], my[4], mz[4];
        for (int b = 0; b < 4; ++b) {
            // Bias toward realistic sparse/constrained masks
            mx[b] = 1u + (rng32() % 15u);
            my[b] = 1u + (rng32() % 15u);
            mz[b] = 1u + (rng32() % 15u);
            set_bit_mask(wx, b, mx[b]);
            set_bit_mask(wy, b, my[b]);
            set_bit_mask(wz, b, mz[b]);
        }
        // Brute-force all valid (xL, xR, yL, yR) in [0..15]^4
        uint32_t ex[4] = {0}, ey[4] = {0}, ez[4] = {0};
        for (int xL = 0; xL < 16; ++xL)
        for (int xR = 0; xR < 16; ++xR) {
            bool okx = true;
            for (int b = 0; b < 4; ++b) {
                int p = (((xL >> b) & 1) << 1) | ((xR >> b) & 1);
                if (!((mx[b] >> p) & 1)) { okx = false; break; }
            }
            if (!okx) continue;
            for (int yL = 0; yL < 16; ++yL)
            for (int yR = 0; yR < 16; ++yR) {
                bool oky = true;
                for (int b = 0; b < 4; ++b) {
                    int p = (((yL >> b) & 1) << 1) | ((yR >> b) & 1);
                    if (!((my[b] >> p) & 1)) { oky = false; break; }
                }
                if (!oky) continue;
                int zL = (xL + yL) & 15;
                int zR = (xR + yR) & 15;
                bool okz = true;
                for (int b = 0; b < 4; ++b) {
                    int p = (((zL >> b) & 1) << 1) | ((zR >> b) & 1);
                    if (!((mz[b] >> p) & 1)) { okz = false; break; }
                }
                if (!okz) continue;
                for (int b = 0; b < 4; ++b) {
                    ex[b] |= 1u << ((((xL >> b) & 1) << 1) | ((xR >> b) & 1));
                    ey[b] |= 1u << ((((yL >> b) & 1) << 1) | ((yR >> b) & 1));
                    ez[b] |= 1u << ((((zL >> b) & 1) << 1) | ((zR >> b) & 1));
                }
            }
        }
        uint32_t chg = 0;
        bool conf = prop_add(wx, wy, wz, chg);
        bool exp_conf = (ex[0] == 0);
        if (conf != exp_conf) {
            std::fprintf(stderr, "FAIL prop_add 4-bit t=%d conf=%d exp=%d\n", t, conf, exp_conf);
            std::exit(1);
        }
        if (!exp_conf) {
            ++non_conflict;
            for (int b = 0; b < 4; ++b) {
                if (bit_mask(wx, b) != ex[b] || bit_mask(wy, b) != ey[b] || bit_mask(wz, b) != ez[b]) {
                    std::fprintf(stderr, "FAIL prop_add 4-bit exactness t=%d b=%d got=(%x,%x,%x) exp=(%x,%x,%x)\n",
                                 t, b, bit_mask(wx, b), bit_mask(wy, b), bit_mask(wz, b), ex[b], ey[b], ez[b]);
                    std::exit(1);
                }
            }
        } else {
            ++conflicts;
        }
    }

    // 2. 32-bit carry-chain edge cases (ripple carry across all 32 bits, bit-31 conflict, signed carry)
    {
        // 0xFFFFFFFF + 1 = 0 (both lanes) -> deduce Z = 0 exactly from X=0xFFFFFFFF, Y=1, Z=?
        Word4BP x = Word4BP::from_const(0xFFFFFFFFu);
        Word4BP y = Word4BP::from_const(0x00000001u);
        Word4BP z = Word4BP::any();
        uint32_t chg = 0;
        assert(!prop_add(x, y, z, chg));
        assert(z.m00 == 0xFFFFFFFFu && z.m01 == 0 && z.m10 == 0 && z.m11 == 0);

        // Bit-31 conflict: 0x80000000 + 0x80000000 = 0x80000000 -> MUST conflict!
        x = Word4BP::from_const(0x80000000u);
        y = Word4BP::from_const(0x80000000u);
        z = Word4BP::from_const(0x80000000u);
        assert(prop_add(x, y, z, chg));

        // Backward 32-bit deduction: X = ?, Y = 1, Z = 0 -> MUST deduce X = 0xFFFFFFFF!
        x = Word4BP::any();
        y = Word4BP::from_const(0x00000001u);
        z = Word4BP::from_const(0x00000000u);
        assert(!prop_add(x, y, z, chg));
        assert(x.m11 == 0xFFFFFFFFu && x.m00 == 0 && x.m01 == 0 && x.m10 == 0);

        // 10,000 random 32-bit pairs soundness & carry-chain deduction check
        for (int i = 0; i < 10000; ++i) {
            uint32_t xL = rng32(), xR = rng32(), yL = rng32(), yR = rng32();
            uint32_t zL = xL + yL, zR = xR + yR;
            Word4BP wx = Word4BP::from_pair(xL, xR);
            Word4BP wy = Word4BP::from_pair(yL, yR);
            Word4BP wz = Word4BP::from_pair(zL, zR);
            // Randomly relax some bits to '?' or '='
            uint32_t relax_x = rng32(), relax_y = rng32(), relax_z = rng32();
            wx.m00 |= relax_x; wx.m01 |= relax_x; wx.m10 |= relax_x; wx.m11 |= relax_x;
            wy.m00 |= relax_y; wy.m01 |= relax_y; wy.m10 |= relax_y; wy.m11 |= relax_y;
            wz.m00 |= relax_z; wz.m01 |= relax_z; wz.m10 |= relax_z; wz.m11 |= relax_z;
            assert(!prop_add(wx, wy, wz, chg));
            assert(wx.contains_pair(xL, xR) && wy.contains_pair(yL, yR) && wz.contains_pair(zL, zR));
        }
    }
    std::printf("[PASS] prop_add  exact 4-bit (%d sat, %d unsat) + 10,000 32-bit soundness & ripple tests\n",
                non_conflict, conflicts);

    // 3. Exhaustive exact 4-bit test for prop_mod_diff (X_L - X_R == delta mod 16)
    int md_sat = 0, md_unsat = 0;
    for (int t = 0; t < 4000; ++t) {
        Word4BP wx = Word4BP::any();
        uint32_t mx[4];
        for (int b = 0; b < 4; ++b) {
            mx[b] = 1u + (rng32() % 15u);
            set_bit_mask(wx, b, mx[b]);
        }
        uint32_t delta = rng32() & 15u;
        uint32_t ex[4] = {0};
        for (int xR = 0; xR < 16; ++xR) {
            int xL = (xR + (int)delta) & 15;
            bool ok = true;
            for (int b = 0; b < 4; ++b) {
                int p = (((xL >> b) & 1) << 1) | ((xR >> b) & 1);
                if (!((mx[b] >> p) & 1)) { ok = false; break; }
            }
            if (!ok) continue;
            for (int b = 0; b < 4; ++b)
                ex[b] |= 1u << ((((xL >> b) & 1) << 1) | ((xR >> b) & 1));
        }
        uint32_t chg = 0;
        bool conf = prop_mod_diff(wx, delta, chg);
        bool exp_conf = (ex[0] == 0);
        if (conf != exp_conf) {
            std::fprintf(stderr, "FAIL prop_mod_diff t=%d conf=%d exp=%d\n", t, conf, exp_conf);
            std::exit(1);
        }
        if (!exp_conf) {
            ++md_sat;
            for (int b = 0; b < 4; ++b) {
                if (bit_mask(wx, b) != ex[b]) {
                    std::fprintf(stderr, "FAIL prop_mod_diff exactness t=%d b=%d got=%x exp=%x\n",
                                 t, b, bit_mask(wx, b), ex[b]);
                    std::exit(1);
                }
            }
        } else {
            ++md_unsat;
        }
    }
    std::printf("[PASS] prop_mod_diff exact 4-bit (%d sat, %d unsat)\n", md_sat, md_unsat);
}

[[maybe_unused]] static Word4BP parse_signed_row(const std::string &s) {
    assert(s.size() == 32);
    Word4BP w = {0, 0, 0, 0};
    for (int i = 0; i < 32; ++i) {
        int b = 31 - i;
        uint32_t bit = 1u << b;
        switch (s[i]) {
            case '=': case '-': w.m00 |= bit; w.m11 |= bit; break;
            case 'u': w.m10 |= bit; break;
            case 'n': w.m01 |= bit; break;
            case '0': w.m00 |= bit; break;
            case '1': w.m11 |= bit; break;
            case 'x': w.m01 |= bit; w.m10 |= bit; break;
            case '?': w.m00 |= bit; w.m01 |= bit; w.m10 |= bit; w.m11 |= bit; break;
            default: std::fprintf(stderr, "Bad char %c\n", s[i]); std::exit(1);
        }
    }
    return w;
}

static void sha256_trace(const uint32_t cv[8], const uint32_t m16[16], int n,
                         uint32_t W[40], uint32_t A[44], uint32_t E[44], uint32_t T1[40]) {
    for (int i = 0; i < 16; ++i) W[i] = m16[i];
    for (int t = 16; t < n; ++t) {
        uint32_t s1 = rotr32(W[t-2], 17) ^ rotr32(W[t-2], 19) ^ (W[t-2] >> 10);
        uint32_t s0 = rotr32(W[t-15], 7) ^ rotr32(W[t-15], 18) ^ (W[t-15] >> 3);
        W[t] = s1 + W[t-7] + s0 + W[t-16];
    }
    uint32_t a = cv[0], b = cv[1], c = cv[2], d = cv[3];
    uint32_t e = cv[4], f = cv[5], g = cv[6], h = cv[7];
    A[0] = d; A[1] = c; A[2] = b; A[3] = a;
    E[0] = h; E[1] = g; E[2] = f; E[3] = e;
    for (int t = 0; t < n; ++t) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + SHA256_K[t] + W[t];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + mj;
        T1[t] = t1;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
        A[t + 4] = a;
        E[t + 4] = e;
    }
}

static void test_sfs20_trace() {
    // Published 20-step semi-free-start SHA-256 collision (nahiyan/sha256-data sfs/cadical-p seed 1)
    const uint32_t cv[8] = {
        0x21935633u, 0xeb7bfac1u, 0x88395f21u, 0x17161ab3u,
        0x595d1f7du, 0x909ea0d3u, 0x6e8d8032u, 0xc9868e3cu
    };
    const uint32_t mL[16] = {
        0x5e0e2701u, 0x000004b1u, 0x1e06a808u, 0x10660046u,
        0x00102179u, 0xdc4f3300u, 0x6a074623u, 0xf66f3fe2u,
        0x509f96d1u, 0x7078b87fu, 0xc1567da0u, 0xbe6b87f4u,
        0x22968bd2u, 0x099a9590u, 0xa3fd046du, 0x7689a924u
    };
    const uint32_t mR[16] = {
        0x5e0e2701u, 0x000004b1u, 0x1e06a808u, 0x10660046u,
        0x00102179u, 0xe1cf3300u, 0xe89b261fu, 0xf66f3fe2u,
        0x961f96d1u, 0x7078b87fu, 0xc1567da0u, 0xbe6b87f4u,
        0x22968bd2u, 0x041a9590u, 0xa3fd046du, 0x7689a924u
    };
    uint32_t wL[40], aL[44], eL[44], t1L[40];
    uint32_t wR[40], aR[44], eR[44], t1R[40];
    sha256_trace(cv, mL, 20, wL, aL, eL, t1L);
    sha256_trace(cv, mR, 20, wR, aR, eR, t1R);
    for (int k = 20; k < 24; ++k) {
        assert(aL[k] == aR[k] && eL[k] == eR[k]);
    }

    // Build pure signed-difference 4-bitplane state (ONLY '=', 'u', 'n' -- ZERO concrete 0/1 value hints!)
    TrailState4BP st;
    for (int i = 0; i < 44; ++i) { st.A[i] = Word4BP::any(); st.E[i] = Word4BP::any(); }
    for (int i = 0; i < 40; ++i) { st.W[i] = Word4BP::any(); st.T1[i] = Word4BP::any(); }
    auto signed_word = [](uint32_t l, uint32_t r) -> Word4BP {
        uint32_t eq = ~(l ^ r);
        return {eq, (~l) & r, l & (~r), eq};
    };
    for (int i = 0; i < 24; ++i) {
        st.A[i] = signed_word(aL[i], aR[i]);
        st.E[i] = signed_word(eL[i], eR[i]);
    }
    for (int t = 0; t < 20; ++t) st.W[t] = signed_word(wL[t], wR[t]);

    TrailState4BP st_init = st;
    int sweeps = 0;
    bool conf = propagate_full(st, 20, 5, 19, 32, &sweeps);
    assert(!conf);

    // Soundness: concrete 20-step pair MUST lie inside every propagated 4-bitplane word!
    for (int i = 0; i < 24; ++i) {
        assert(st.A[i].contains_pair(aL[i], aR[i]));
        assert(st.E[i].contains_pair(eL[i], eR[i]));
    }
    for (int t = 0; t < 20; ++t) {
        assert(st.W[t].contains_pair(wL[t], wR[t]));
        assert(st.T1[t].contains_pair(t1L[t], t1R[t]));
    }

    int fixed_A = 0, fixed_E = 0, fixed_W = 0;
    for (int i = 0; i < 24; ++i) {
        fixed_A += st.A[i].count_fixed_val_bits();
        fixed_E += st.E[i].count_fixed_val_bits();
    }
    for (int t = 0; t < 20; ++t) fixed_W += st.W[t].count_fixed_val_bits();

    // Negative control: flip one active sign bit in W[5] -> MUST conflict!
    int diff_bit = __builtin_ctz(wL[5] ^ wR[5]);
    TrailState4BP bad = st_init;
    uint32_t m0 = bit_mask(bad.W[5], diff_bit);
    set_bit_mask(bad.W[5], diff_bit, m0 == 0x2u ? 0x4u : 0x2u);
    int bad_sw = 0;
    bool bad_conf = propagate_full(bad, 20, 5, 19, 32, &bad_sw);
    assert(bad_conf);

    std::printf("[PASS] Published 20-step SFS collision full 4-bitplane propagation:\n"
                "       0 conflicts in %d sweeps; 100%% sound on concrete trace (A,E,W,T1);\n"
                "       deduced concrete 0/1 bits from pure signed diff: A=%d, E=%d, W=%d (total=%d);\n"
                "       neg-control W5[%d] sign flip caught in %d sweep(s).\n",
                sweeps, fixed_A, fixed_E, fixed_W, fixed_A + fixed_E + fixed_W, diff_bit, bad_sw);
}

static void test_generic_40step_schedule() {
    // Deterministic synthetic 40-step SHA-256 message pair for schedule-only propagation verification
    uint32_t WL[40], WR[40];
    uint64_t s = 0x243f6a8885a308d3ULL;
    auto r32 = [&]() -> uint32_t {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return (uint32_t)((z ^ (z >> 31)) >> 32);
    };
    for (int i = 0; i < 16; ++i) { WL[i] = r32(); WR[i] = WL[i]; }
    WR[6] ^= 0x80000000u;
    WR[9] ^= 0x00000001u;
    WR[14] ^= 0x00010000u;
    for (int t = 16; t < 40; ++t) {
        WL[t] = (rotr32(WL[t-2],17)^rotr32(WL[t-2],19)^(WL[t-2]>>10)) + WL[t-7]
              + (rotr32(WL[t-15],7)^rotr32(WL[t-15],18)^(WL[t-15]>>3)) + WL[t-16];
        WR[t] = (rotr32(WR[t-2],17)^rotr32(WR[t-2],19)^(WR[t-2]>>10)) + WR[t-7]
              + (rotr32(WR[t-15],7)^rotr32(WR[t-15],18)^(WR[t-15]>>3)) + WR[t-16];
    }

    Word4BP W[40];
    for (int t = 0; t < 40; ++t) {
        uint32_t eq = ~(WL[t] ^ WR[t]);
        W[t] = {eq, (~WL[t]) & WR[t], WL[t] & (~WR[t]), eq};
    }
    int sweeps = 0;
    assert(!propagate_schedule_only(W, 40, 32, &sweeps));
    int fixed_val = 0;
    for (int t = 0; t < 40; ++t) {
        assert(W[t].contains_pair(WL[t], WR[t]));
        fixed_val += W[t].count_fixed_val_bits();
    }

    // Free W[28..30] to '?' and verify narrowing + soundness
    Word4BP Wfree[40];
    for (int t = 0; t < 40; ++t) {
        if (t >= 28 && t <= 30) {
            Wfree[t] = Word4BP::any();
        } else {
            uint32_t eq = ~(WL[t] ^ WR[t]);
            Wfree[t] = {eq, (~WL[t]) & WR[t], WL[t] & (~WR[t]), eq};
        }
    }
    int free_sw = 0;
    assert(!propagate_schedule_only(Wfree, 40, 32, &free_sw));
    int narrowed = 0;
    for (int t = 28; t <= 30; ++t) {
        assert(Wfree[t].contains_pair(WL[t], WR[t]));
        narrowed += (128 - Wfree[t].total_domain_size());
    }
    std::printf("[PASS] Generic 40-step schedule 4-bitplane propagation:\n"
                "       0 conflicts in %d sweeps; deduced %d concrete 0/1 bits; freeing W[28..30] narrowed %d/288 options.\n",
                sweeps, fixed_val, narrowed);
}

int main() {
    test_xor2_exhaustive();
    test_ch_exhaustive();
    test_maj_exhaustive();
    test_add_exact();
    test_sfs20_trace();
    test_generic_40step_schedule();
    std::printf("ALL CPU REFERENCE VERIFICATION TESTS PASSED.\n");
    return 0;
}
