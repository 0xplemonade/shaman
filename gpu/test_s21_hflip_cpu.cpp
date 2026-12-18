// test_s21_hflip_cpu.cpp — Exhaustive CPU-only unit verifier for S21_B31_HFLIP (--s21-hflip)
// Compile & run:
//   g++ -O3 -std=c++17 -Wall -Wextra -I. test_s21_hflip_cpu.cpp -o test_s21_hflip_cpu
//   ./test_s21_hflip_cpu

#ifndef S21_CPU_UNIT_TEST
#define S21_CPU_UNIT_TEST
#endif
#include "gpu_pure12k_vram_dpll_s21.cu"

#include <random>
#include <cassert>

static inline uint32_t sha_rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }
static inline uint32_t sha_S0(uint32_t x) { return sha_rotr(x, 2) ^ sha_rotr(x, 13) ^ sha_rotr(x, 22); }
static inline uint32_t sha_S1(uint32_t x) { return sha_rotr(x, 6) ^ sha_rotr(x, 11) ^ sha_rotr(x, 25); }
static inline uint32_t sha_ch(uint32_t x, uint32_t y, uint32_t z) { return (x & y) ^ ((~x) & z); }
static inline uint32_t sha_maj(uint32_t x, uint32_t y, uint32_t z) { return (x & y) ^ (x & z) ^ (y & z); }

static int g_failures = 0;
#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        ++g_failures; \
    } \
} while (0)

struct HFlipWitness {
    uint32_t A15L, A15R;
    uint32_t A16L, A16R;
    uint32_t A17;
    uint32_t E15L, E15R;
    uint32_t E16L, E16R;
    uint32_t E17L, E17R;
    uint32_t E18;
    uint32_t E19L, E19R;
    uint32_t E20L, E20R;
    uint32_t S0dL, S0dR;
};

// Forward-construct a 100%-exact concrete H-Flip Steps 15..21 witness!
// Tests BOTH A16 dual-ZC H-Flip branches (0x86020000, 0x8a020000), BOTH E20 dual-ZC branches,
// AND BOTH A17[31] == A16L[31] and A17[31] != A16L[31]!
static HFlipWitness make_hflip_witness(std::mt19937 &rng, int a16_br, int e20_br, int a17_msb) {
    HFlipWitness w{};
    w.E18 = rng();

    // A16: dual-ZC H-Flip (dA16(L-R) = 0x86020000, dA16(R-L) = 0x79fe0000)
    uint32_t a16_u = (a16_br == 0) ? ((1u<<17)|(1u<<25)|(1u<<26)) : ((1u<<17)|(1u<<27));
    uint32_t a16_n = (a16_br == 0) ? 0u : (1u<<25);
    uint32_t a16_x = (1u << 31);
    w.A16L = (rng() | a16_u) & (~a16_n);
    w.A16R = w.A16L ^ (a16_u | a16_n | a16_x);
    CHECK((uint32_t)(w.A16L - w.A16R) == 0x86020000u, "make_hflip_witness A16L-A16R mismatch");
    CHECK((uint32_t)(w.A16R - w.A16L) == 0x79fe0000u, "make_hflip_witness A16R-A16L mismatch");
    CHECK((w.A16L ^ w.A16R) == (a16_br == 0 ? 0x86020000u : 0x8a020000u), "make_hflip_witness A16 XOR mismatch");

    // A17: free bit 31 (explicitly set to a17_msb to test both == and != A16L[31]!), bit 26 = 0
    w.A17 = (rng() & ~(1u << 26) & ~(1u << 31)) | ((uint32_t)(a17_msb & 1) << 31);

    // E19: flips at {6, 20}
    w.E19L = rng();
    w.E19R = w.E19L ^ ((1u << 6) | (1u << 20));

    // E20: standard negZ dual-ZC (L - R = +0x06020000)
    uint32_t e20_u = (e20_br == 0) ? ((1u<<17)|(1u<<25)|(1u<<26)) : ((1u<<17)|(1u<<27));
    uint32_t e20_n = (e20_br == 0) ? 0u : (1u<<25);
    w.E20L = (rng() | e20_u) & (~e20_n);
    w.E20R = w.E20L ^ (e20_u | e20_n);
    CHECK((uint32_t)(w.E20L - w.E20R) == 0x06020000u, "make_hflip_witness E20L-E20R mismatch");

    // S0d18: flips at {9, 18, 29}
    uint32_t s0_mask = (1u<<9)|(1u<<18)|(1u<<29);
    w.S0dL = rng() & s0_mask;
    w.S0dR = w.S0dL ^ s0_mask;

    // Step 21: dE17 + dS1(E20) + dCh(E20, E19, E18) == 0
    uint32_t dS1_20 = sha_S1(w.E20L) - sha_S1(w.E20R);
    uint32_t dCh_21 = sha_ch(w.E20L, w.E19L, w.E18) - sha_ch(w.E20R, w.E19R, w.E18);
    uint32_t dE17   = 0u - (dS1_20 + dCh_21);
    w.E17R = rng(); w.E17L = w.E17R + dE17;

    // Step 20 (H-FLIP!): dE16 + dS1(E19) + dCh(E19, E18, E17) == 0x80000000!
    uint32_t dS1_19 = sha_S1(w.E19L) - sha_S1(w.E19R);
    uint32_t dCh_20 = sha_ch(w.E19L, w.E18, w.E17L) - sha_ch(w.E19R, w.E18, w.E17R);
    uint32_t dE16   = 0x80000000u - (dS1_19 + dCh_20);
    w.E16R = rng(); w.E16L = w.E16R + dE16;

    // Step 19: dA15 = dE19 + dS0, dE15 = -dCh19 - dS0
    uint32_t dCh_19 = sha_ch(w.E18, w.E17L, w.E16L) - sha_ch(w.E18, w.E17R, w.E16R);
    uint32_t dA15   = (w.E19L - w.E19R) + (w.S0dL - w.S0dR);
    uint32_t dE15   = 0u - (dCh_19 + (w.S0dL - w.S0dR));
    w.A15R = rng(); w.A15L = w.A15R + dA15;
    w.E15R = rng(); w.E15L = w.E15R + dE15;

    // Verify exact Row-20 H-Flip equation directly!
    assert((uint32_t)((w.E16L - w.E16R) + dS1_19 + dCh_20) == 0x80000000u);
    assert((uint32_t)((w.E17L - w.E17R) + dS1_20 + dCh_21) == 0u);
    return w;
}

static void verify_hflip_witness(const HFlipWitness &w, bool split_e19, bool set_mdifs, const char *lbl) {
    reset_host_constraints();
    Core11C st{};
    for (int i = 0; i < 15; ++i) { st.A[i] = Word4BP::any(); st.E[i] = Word4BP::any(); }
    for (int i = 0; i < 11; ++i) st.W[i] = Word4BP::any();

    st.A[11] = Word4BP::from_pair(w.A15L, w.A15R);
    st.A[12] = Word4BP::from_pair(w.A16L, w.A16R);
    st.A[13] = Word4BP::from_pair(w.A17,  w.A17);
    st.E[11] = Word4BP::from_pair(w.E15L, w.E15R);
    st.E[12] = Word4BP::from_pair(w.E16L, w.E16R);
    st.E[13] = Word4BP::from_pair(w.E17L, w.E17R);

    if (set_mdifs) {
        H_HAS_MDIF[0][11] = 1; H_VAL_MDIF[0][11] = w.A15L - w.A15R;
        H_HAS_MDIF[0][12] = 1; H_VAL_MDIF[0][12] = w.A16L - w.A16R;
        H_HAS_MDIF[1][11] = 1; H_VAL_MDIF[1][11] = w.E15L - w.E15R;
        H_HAS_MDIF[1][12] = 1; H_VAL_MDIF[1][12] = w.E16L - w.E16R;
        H_HAS_MDIF[1][13] = 1; H_VAL_MDIF[1][13] = w.E17L - w.E17R;
    }

    uint32_t chg = 0u;
    bool bad = prop_s21_full(st, S21_B31_HFLIP, chg, split_e19);
    CHECK(!bad, "False rejection (concrete) on %s (split19=%d mdif=%d)", lbl, (int)split_e19, (int)set_mdifs);
    if (!bad) {
        CHECK(st.A[11].contains_pair(w.A15L, w.A15R), "A15 pruned valid pair on %s", lbl);
        CHECK(st.A[12].contains_pair(w.A16L, w.A16R), "A16 pruned valid pair on %s", lbl);
        CHECK(st.A[13].contains_pair(w.A17,  w.A17),  "A17 pruned valid pair on %s", lbl);
        CHECK(st.E[11].contains_pair(w.E15L, w.E15R), "E15 pruned valid pair on %s", lbl);
        CHECK(st.E[12].contains_pair(w.E16L, w.E16R), "E16 pruned valid pair on %s", lbl);
        CHECK(st.E[13].contains_pair(w.E17L, w.E17R), "E17 pruned valid pair on %s", lbl);
    }

    // Generalized XOR-only mask on E17/E16 + '?' on A15/A16/E15!
    auto to_xor = [](uint32_t L, uint32_t R) -> Word4BP {
        uint32_t x = L ^ R, eq = ~x;
        return {eq, x, x, eq};
    };
    st.A[11] = Word4BP::any();
    st.A[12] = Word4BP::any();
    st.A[13] = Word4BP::equal();
    st.E[11] = Word4BP::any();
    st.E[12] = to_xor(w.E16L, w.E16R);
    st.E[13] = to_xor(w.E17L, w.E17R);
    chg = 0u;
    bad = prop_s21_full(st, S21_B31_HFLIP, chg, split_e19);
    CHECK(!bad, "False rejection (xor-only) on %s (split19=%d mdif=%d)", lbl, (int)split_e19, (int)set_mdifs);
    if (!bad) {
        CHECK(st.A[11].contains_pair(w.A15L, w.A15R), "A15 xor pruned valid pair");
        CHECK(st.A[12].contains_pair(w.A16L, w.A16R), "A16 xor pruned valid pair");
        CHECK(st.E[11].contains_pair(w.E15L, w.E15R), "E15 xor pruned valid pair");
        CHECK(st.E[12].contains_pair(w.E16L, w.E16R), "E16 xor pruned valid pair");
        CHECK(st.E[13].contains_pair(w.E17L, w.E17R), "E17 xor pruned valid pair");
    }
}

static bool run_spec_check(const std::string &path, int s21_mode, int gf2_weq, bool split_e19,
                           int &oa, int &oe, int &da, int &de, Core11C *out_st = nullptr) {
    oa = oe = da = de = 0;
    Core11C root{};
    if (out_st) *out_st = root;
    if (!load_spec_file(path, root, true)) {
        CHECK(false, "Failed to load valid spec: %s", path.c_str());
        return true;
    }
    if (gf2_weq && build_host_wgrp_tables()) {
        if (out_st) *out_st = root;
        return true;
    }
    std::vector<uint32_t> h16_lh, h16_hl, h12_lh, h12_hl;
    bool has16 = build_half_proj_tables(8, h16_lh, h16_hl);
    bool has12 = build_half_proj_tables(4, h12_lh, h12_hl);
    WProjTables wt{has16?h16_lh.data():nullptr, has16?h16_hl.data():nullptr,
                   has12?h12_lh.data():nullptr, has12?h12_hl.data():nullptr, has16?1:0, has12?1:0};
    bool bad = prop_c11_full(root, wt, 24, s21_mode, gf2_weq, split_e19);
    if (!bad) count_open_and_dom(root, oa, oe, da, de);
    if (out_st) *out_st = root;
    return bad;
}

int main(int argc, char **argv) {
    std::printf("===========================================================================\n");
    std::printf("  CPU UNIT VERIFIER: S21_B31_HFLIP (--s21-hflip) + 4 free_A1011 Specs\n");
    std::printf("===========================================================================\n\n");

    std::mt19937 rng(20261217);

    // 1. 400 concrete H-Flip witnesses across ALL 8 (a16_br, e20_br, a17_msb) combos!
    {
        int bf = g_failures;
        for (int i = 0; i < 400; ++i) {
            auto w = make_hflip_witness(rng, i & 1, (i >> 1) & 1, (i >> 2) & 1);
            verify_hflip_witness(w, false, (i & 8) != 0, "random_hflip");
            verify_hflip_witness(w, true,  (i & 8) != 0, "random_hflip");
        }
        std::printf("[TEST 1] 400 concrete H-Flip witnesses (both A16 br, both E20 br, both A17[31]) x 4 configs = 1600 checks -> %s\n",
                    (g_failures == bf) ? "PASS (0 false rejections)" : "FAIL!");
    }

    // 2. Adversarial checks:
    //    (a) A17[31] != A16L[31] MUST PASS under --s21-hflip!
    //    (b) Standard STD A16 (dA16 = 0x06020000, bit 31 = '-') MUST FAIL under --s21-hflip!
    //    (c) Standard STD Row-20 witness (RHS = 0 instead of 0x80000000) MUST FAIL under --s21-hflip!
    {
        int bf = g_failures;
        auto w = make_hflip_witness(rng, 0, 0, 0);
        // Force A17[31] = ~A16L[31] explicitly!
        w.A17 = (w.A17 & 0x7FFFFFFFu) | (((~w.A16L) & 0x80000000u));
        verify_hflip_witness(w, false, true, "A17_msb_opposite_A16L");
        verify_hflip_witness(w, true,  true, "A17_msb_opposite_A16L");

        // (b) STD A16 (bit 31 equal) must contradict under S21_B31_HFLIP!
        reset_host_constraints();
        Core11C st{};
        for (int i = 0; i < 15; ++i) { st.A[i] = Word4BP::any(); st.E[i] = Word4BP::any(); }
        for (int i = 0; i < 11; ++i) st.W[i] = Word4BP::any();
        st.A[12] = parse_gc_word("0----uu-------u-----------------"); // STD A16 (bit 31 = '0')!
        uint32_t chg = 0u;
        bool bad_std_a16 = prop_s21_full(st, S21_B31_HFLIP, chg, false);
        CHECK(bad_std_a16, "Expected STD A16 (no bit-31 flip) to be rejected by S21_B31_HFLIP!");

        // (c) Non-H-Flip Row-20 witness (E16L flipped by 0x80000000 -> RHS=0 instead of 0x80000000) must contradict!
        st.A[11] = Word4BP::from_pair(w.A15L, w.A15R);
        st.A[12] = Word4BP::from_pair(w.A16L, w.A16R);
        st.A[13] = Word4BP::from_pair(w.A17,  w.A17);
        st.E[11] = Word4BP::from_pair(w.E15L, w.E15R);
        st.E[12] = Word4BP::from_pair(w.E16L ^ 0x80000000u, w.E16R); // wrong Row-20 RHS (0 instead of 0x80000000)!
        st.E[13] = Word4BP::from_pair(w.E17L, w.E17R);
        chg = 0u;
        bool bad_row20 = prop_s21_full(st, S21_B31_HFLIP, chg, true);
        CHECK(bad_row20, "Expected wrong Row-20 RHS=0 witness to be rejected by S21_B31_HFLIP!");

        std::printf("[TEST 2] Adversarial H-Flip checks (A17[31]!=A16[31] PASS, STD A16 REJECT, Row20 RHS=0 REJECT) -> %s\n",
                    (g_failures == bf) ? "PASS" : "FAIL!");
    }

    // 3. Optional: test root propagation & Step 18..21 tightening on free_A1011 H-Flip .spec files (pass spec dir as argv[1])
    std::string base = (argc > 1) ? std::string(argv[1]) : "";
    if (!base.empty() && base.back() != '/') base.push_back('/');
    const std::vector<std::string> specs = {
        "b31_S21_HFLIP_freeA1011_01094801.spec",
        "b31_S21_HFLIP_freeA1011_01094841.spec",
        "b31_S21_HFLIP_freeA1011_010a4801.spec",
        "b31_S21_HFLIP_freeA1011_hwE15_1.spec",
    };
    if (!base.empty()) {
        std::printf("\n[TEST 3] Root propagation & Step 18..21 tightening on all 4 free_A1011 H-Flip .spec files:\n");
    }
    for (const auto &sp : specs) {
        if (base.empty()) break;
        int oa0=0, oe0=0, da0=0, de0=0, oa1=0, oe1=0, da1=0, de1=0, oa2=0, oe2=0, da2=0, de2=0;
        Core11C st0{}, st1{}, st2{};
        bool b0 = run_spec_check(base + sp, S21_OFF,       0, false, oa0, oe0, da0, de0, &st0);
        bool b1 = run_spec_check(base + sp, S21_B31_HFLIP, 1, false, oa1, oe1, da1, de1, &st1);
        bool b2 = run_spec_check(base + sp, S21_B31_HFLIP, 1, true,  oa2, oe2, da2, de2, &st2);
        std::printf("  %-40s\n", sp.c_str());
        CHECK(!b0, "Baseline failed on %s", sp.c_str());
        CHECK(!b1, "--s21-hflip false contradiction on %s!", sp.c_str());
        CHECK(!b2, "--s21-hflip +split19 false contradiction on %s!", sp.c_str());
        if (b0 || b1 || b2) continue;
        std::printf("    OFF       : OK     | rootOpen=%3d (A=%3d,E=%3d) dom=%4d\n", oa0+oe0, oa0, oe0, da0+de0);
        std::printf("    --s21-hf  : OK     | rootOpen=%3d (A=%3d,E=%3d) dom=%4d  [dOpen=%+d, dDom=%+d]\n",
                    oa1+oe1, oa1, oe1, da1+de1, (oa1+oe1)-(oa0+oe0), (da1+de1)-(da0+de0));
        std::printf("    +split19  : OK     | rootOpen=%3d (A=%3d,E=%3d) dom=%4d  [dOpen=%+d, dDom=%+d]\n",
                    oa2+oe2, oa2, oe2, da2+de2, (oa2+oe2)-(oa0+oe0), (da2+de2)-(da0+de0));
        std::printf("      A16: %s\n", word_to_str(st1.A[12]).c_str());
        std::printf("      E16: %s\n", word_to_str(st1.E[12]).c_str());
        std::printf("      E17: %s\n", word_to_str(st1.E[13]).c_str());
        CHECK((oa1+oe1) < (oa0+oe0) || (da1+de1) < (da0+de0), "--s21-hflip did not tighten %s!", sp.c_str());
        // Verify bit 31 of E16 is NOT wrongly forced to '-'!
        CHECK(word_to_str(st1.E[12])[0] != '-', "E16[31] wrongly locked to '-' on H-Flip %s!", sp.c_str());
        // Verify A16[31] is 'x'!
        CHECK(word_to_str(st1.A[12])[0] == 'x', "A16[31] must be 'x' on H-Flip %s!", sp.c_str());
        // Verify A17[31] is still '-' (not forced to 0 or 1)!
        CHECK(word_to_str(st1.A[13])[0] == '-', "A17[31] must stay '-' on H-Flip %s!", sp.c_str());
    }

    // 4. Test real SAT H-Flip witnesses dumped from shaman (read from hflip_sat_witnesses.txt if present)
    std::ifstream wf(base.empty() ? std::string("") : (base + "hflip_sat_witnesses.txt"));
    if (wf.is_open()) {
        int n_real = 0, bf = g_failures;
        std::string line;
        int lno = 0;
        while (std::getline(wf, line)) {
            ++lno;
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            std::string lbl, trailing;
            uint32_t a14L,a14R,a15L,a15R,a16L,a16R,a17,e14L,e14R,e15L,e15R,e16L,e16R,e17L,e17R;
            if (!(iss >> lbl >> std::hex >> a14L >> a14R >> a15L >> a15R >> a16L >> a16R >> a17
                      >> e14L >> e14R >> e15L >> e15R >> e16L >> e16R >> e17L >> e17R) || (iss >> trailing)) {
                CHECK(false, "Malformed witness row at line %d", lno);
                continue;
            }
            reset_host_constraints();
            Core11C st{};
            for (int i = 0; i < 15; ++i) { st.A[i] = Word4BP::any(); st.E[i] = Word4BP::any(); }
            for (int i = 0; i < 11; ++i) st.W[i] = Word4BP::any();
            st.A[10] = Word4BP::from_pair(a14L, a14R);
            st.A[11] = Word4BP::from_pair(a15L, a15R);
            st.A[12] = Word4BP::from_pair(a16L, a16R);
            st.A[13] = Word4BP::from_pair(a17,  a17);
            st.A[14] = parse_gc_word("x-------------------------------");
            st.E[10] = Word4BP::from_pair(e14L, e14R);
            st.E[11] = Word4BP::from_pair(e15L, e15R);
            st.E[12] = Word4BP::from_pair(e16L, e16R);
            st.E[13] = Word4BP::from_pair(e17L, e17R);
            st.E[14] = Word4BP::equal();
            st.W[10] = Word4BP::equal(); // dW18 == 0!
            H_HAS_MDIF[0][14] = 1; H_VAL_MDIF[0][14] = 0x80000000u;
            // Step 18 compression + S21 H-Flip!
            uint32_t chg = 0u;
            bool bad_s18 = prop_comp_step_c11(st, 18, chg);
            bool bad_2br = prop_s21_full(st, S21_B31_HFLIP, chg, false);
            bool bad_sp  = prop_s21_full(st, S21_B31_HFLIP, chg, true);
            CHECK(!bad_s18, "Step 18 rejected real SAT witness %s!", lbl.c_str());
            CHECK(!bad_2br, "S21_B31_HFLIP (2-br) rejected real SAT witness %s!", lbl.c_str());
            CHECK(!bad_sp,  "S21_B31_HFLIP (split19) rejected real SAT witness %s!", lbl.c_str());
            CHECK(st.A[12].contains_pair(a16L, a16R), "A16 pruned on real witness %s", lbl.c_str());
            CHECK(st.E[12].contains_pair(e16L, e16R), "E16 pruned on real witness %s", lbl.c_str());
            CHECK(st.E[13].contains_pair(e17L, e17R), "E17 pruned on real witness %s", lbl.c_str());
            ++n_real;
        }
        CHECK(n_real > 0, "Witness fixture file opened with 0 valid rows!");
        std::printf("\n[TEST 4] Real shaman SAT H-Flip witnesses (Step 18 + S21_B31_HFLIP): %d witnesses -> %s\n",
                    n_real, (g_failures == bf && n_real > 0) ? "PASS (0 false rejections!)" : "FAIL!");
    } else if (base.empty()) {
        std::printf("\n[TEST 3-4] Fixture-dir tests SKIPPED (pass spec directory as argv[1] to enable).\n");
    } else {
        std::printf("\n[TEST 4] Optional witness file %shflip_sat_witnesses.txt not present (SKIPPED).\n", base.c_str());
    }

    std::printf("\n===========================================================================\n");
    std::printf("  RESULT: %s (%d failures)\n", g_failures == 0 ? "ALL PASSED" : "FAILED", g_failures);
    std::printf("===========================================================================\n");
    return g_failures == 0 ? 0 : 1;
}
