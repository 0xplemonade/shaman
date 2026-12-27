// test_round_profile.cpp -- Standalone unit test for RoundProfile (--mode, --rounds,
// --shift, --kick-bit, --preset, --phase-init=kc2, legacy --r40-* aliases, c q_meta /
// c q_r40_meta auto-detection, explicit CLI precedence, and R=39 zero-regression isolation).
//
// Compile (no CaDiCaL build required):
//   g++ -O2 -std=c++17 -Wall -Wextra -Werror -DSHAMAN_STUB_CADICAL -Itests/stub -Isrc tests/test_round_profile.cpp src/round_profile.cpp -o build/test_round_profile
#include "round_profile.hpp"
#include <cstdio>
#include <cstdlib>
#include <string>

using namespace shaman;

static int g_fails = 0;

#define CHECK(cond, msg)                                                                  \
  do {                                                                                    \
    if (!(cond)) {                                                                        \
      fprintf(stderr, "FAIL [%s:%d]: %s (%s)\n", __FILE__, __LINE__, (msg), #cond);       \
      g_fails++;                                                                          \
    }                                                                                     \
  } while (0)

static bool has_opt(const RoundProfile &prof, const std::string &k, int v) {
  for (const auto &kv : prof.cadical_opts) {
    if (kv.first == k && kv.second == v) return true;
  }
  return false;
}

static bool has_opt_key(const RoundProfile &prof, const std::string &k) {
  for (const auto &kv : prof.cadical_opts) {
    if (kv.first == k) return true;
  }
  return false;
}

static bool has_optional_opt(const RoundProfile &prof, const std::string &k, int v) {
  for (const auto &kv : prof.optional_cadical_opts) {
    if (kv.first == k && kv.second == v) return true;
  }
  return false;
}

static void test_parsers() {
  RoundMode rm = RoundMode::GENERIC;
  CHECK(parse_round_mode("auto", rm) && rm == RoundMode::AUTO, "parse auto");
  CHECK(parse_round_mode("r39", rm) && rm == RoundMode::R39, "parse r39");
  CHECK(parse_round_mode("r40", rm) && rm == RoundMode::R40, "parse r40");
  CHECK(parse_round_mode("r41", rm) && rm == RoundMode::R41, "parse r41");
  CHECK(parse_round_mode("r42", rm) && rm == RoundMode::R42, "parse r42");
  CHECK(parse_round_mode("sfs", rm) && rm == RoundMode::SFS, "parse sfs");
  CHECK(parse_round_mode("generic", rm) && rm == RoundMode::GENERIC, "parse generic");
  CHECK(!parse_round_mode("", rm), "reject empty mode");
  CHECK(!parse_round_mode("r38", rm), "reject r38 mode");
  CHECK(!parse_round_mode("r43", rm), "reject r43 mode (use --mode=sfs --rounds=43)");
  CHECK(!parse_round_mode("R40", rm), "reject uppercase mode");

  SolverPreset sp = SolverPreset::NONE;
  CHECK(parse_solver_preset("default", sp) && sp == SolverPreset::NONE, "parse default");
  CHECK(parse_solver_preset("none", sp) && sp == SolverPreset::NONE, "parse none");
  CHECK(parse_solver_preset("plain", sp) && sp == SolverPreset::PLAIN, "parse plain");
  CHECK(parse_solver_preset("fast", sp) && sp == SolverPreset::FAST, "parse fast");
  CHECK(parse_solver_preset("prop", sp) && sp == SolverPreset::PROP, "parse prop");
  CHECK(parse_solver_preset("focused", sp) && sp == SolverPreset::FOCUSED, "parse focused");
  CHECK(parse_solver_preset("turbo", sp) && sp == SolverPreset::TURBO, "parse turbo");
  CHECK(parse_solver_preset("r39-m9", sp) && sp == SolverPreset::R39_M9, "parse r39-m9");
  CHECK(parse_solver_preset("r39_m9", sp) && sp == SolverPreset::R39_M9, "parse r39_m9");
  CHECK(!parse_solver_preset("", sp), "reject empty preset");
  CHECK(!parse_solver_preset("r40", sp), "reject invalid preset");

  PhaseInitMode pim = PhaseInitMode::OFF;
  CHECK(parse_phase_init_mode("off", pim) && pim == PhaseInitMode::OFF, "parse off");
  CHECK(parse_phase_init_mode("none", pim) && pim == PhaseInitMode::OFF, "parse none");
  CHECK(parse_phase_init_mode("protect_x", pim) && pim == PhaseInitMode::PROTECT_X, "parse protect_x");
  CHECK(parse_phase_init_mode("protect-x", pim) && pim == PhaseInitMode::PROTECT_X, "parse protect-x");
  CHECK(parse_phase_init_mode("px", pim) && pim == PhaseInitMode::PROTECT_X, "parse px");
  CHECK(parse_phase_init_mode("all_flip", pim) && pim == PhaseInitMode::ALL_FLIP, "parse all_flip");
  CHECK(parse_phase_init_mode("all-flip", pim) && pim == PhaseInitMode::ALL_FLIP, "parse all-flip");
  CHECK(parse_phase_init_mode("all", pim) && pim == PhaseInitMode::ALL_FLIP, "parse all");
  CHECK(parse_phase_init_mode("kc2", pim) && pim == PhaseInitMode::KC2, "parse kc2");
  CHECK(!parse_phase_init_mode("", pim), "reject empty phase_init");
  CHECK(!parse_phase_init_mode("KC2", pim), "reject uppercase kc2");

  // Name round-trips
  for (RoundMode m : {RoundMode::AUTO, RoundMode::R39, RoundMode::R40, RoundMode::R41,
                      RoundMode::R42, RoundMode::SFS, RoundMode::GENERIC}) {
    RoundMode back = RoundMode::GENERIC;
    CHECK(parse_round_mode(round_mode_name(m), back) && back == m, "round_mode_name round-trip");
  }
  for (SolverPreset p : {SolverPreset::NONE, SolverPreset::PLAIN, SolverPreset::FAST,
                         SolverPreset::PROP, SolverPreset::FOCUSED, SolverPreset::TURBO,
                         SolverPreset::R39_M9}) {
    SolverPreset back = SolverPreset::NONE;
    CHECK(parse_solver_preset(solver_preset_name(p), back) && back == p, "solver_preset_name round-trip");
  }
  for (PhaseInitMode p : {PhaseInitMode::OFF, PhaseInitMode::PROTECT_X,
                          PhaseInitMode::ALL_FLIP, PhaseInitMode::KC2}) {
    PhaseInitMode back = PhaseInitMode::OFF;
    CHECK(parse_phase_init_mode(phase_init_name(p), back) && back == p, "phase_init_name round-trip");
  }
  printf("  [PASS] test_parsers\n");
}

static void test_extract_round_meta() {
  // 1. Canonical c q_meta (R=41, sh=1, b=31)
  {
    Cnf cnf;
    cnf.q_lines.push_back("c q_word A13 1 2");
    cnf.q_lines.push_back("c q_meta R=41 sh=1 p=5 b=31 dk=80000000 ndk=80000000 r1_s17=0 k_front=14");
    const RoundMeta rm = extract_round_meta(cnf);
    CHECK(rm.has_meta_line, "q_meta detected");
    CHECK(rm.rounds == 41, "q_meta R=41");
    CHECK(rm.shift == 1, "q_meta sh=1");
    CHECK(rm.prefix_p == 5, "q_meta p=5");
    CHECK(rm.kick_bit == 31, "q_meta b=31");
    CHECK(rm.has_dk && rm.dk == 0x80000000u, "q_meta dk");
    CHECK(rm.has_ndk && rm.ndk == 0x80000000u, "q_meta ndk");
    CHECK(rm.has_r1_s17 && rm.r1_s17 == 0, "q_meta r1_s17");
    CHECK(rm.k_front == 14, "q_meta k_front");
  }

  // 2. Legacy c q_r40_meta (R=40, sh=0, b=28)
  {
    Cnf cnf;
    cnf.q_lines.push_back("c q_r40_meta R=40 sh=0 p=4 b=28 dk=10000000 ndk=f0000000 r1_s17=1 k_front=32");
    const RoundMeta rm = extract_round_meta(cnf);
    CHECK(rm.has_meta_line, "q_r40_meta detected");
    CHECK(rm.rounds == 40 && rm.shift == 0 && rm.prefix_p == 4 && rm.kick_bit == 28, "q_r40_meta fields");
    CHECK(rm.has_dk && rm.dk == 0x10000000u, "q_r40_meta dk");
    CHECK(rm.has_ndk && rm.ndk == 0xf0000000u, "q_r40_meta ndk");
    CHECK(rm.has_r1_s17 && rm.r1_s17 == 1, "q_r40_meta r1_s17");
    CHECK(rm.k_front == 32, "q_r40_meta k_front");
  }

  // 3. Fallback to c order + malformed token immunity
  {
    Cnf cnf;
    cnf.names["order"] = 42;
    cnf.q_lines.push_back("c q_meta R=bad dk=nothex b=5");
    const RoundMeta rm = extract_round_meta(cnf);
    CHECK(rm.has_meta_line, "meta line present");
    CHECK(rm.rounds == 42, "fallback to c order when R malformed");
    CHECK(!rm.has_dk, "malformed dk ignored");
    CHECK(rm.kick_bit == 5, "valid b=5 parsed after malformed tokens");
  }

  // 4. Out-of-range c order ignored
  {
    Cnf cnf;
    cnf.names["order"] = 128;
    const RoundMeta rm = extract_round_meta(cnf);
    CHECK(!rm.has_meta_line && rm.rounds == -1, "out-of-range order ignored");
  }
  printf("  [PASS] test_extract_round_meta\n");
}

static void test_auto_detection() {
  // 1. R=39 Quotient-11R detected via Me9_cf
  {
    Cnf cnf;
    Model m;
    m.is_quotient = true;
    m.q_words["Me9_cf"] = WordPB{};
    RoundCliSpec cli;
    const RoundProfile prof = resolve_round_profile(cli, cnf, &m);
    CHECK(prof.mode == RoundMode::R39, "auto R39 via Me9_cf");
    CHECK(prof.rounds == 39, "R39 default rounds");
    CHECK(prof.is_r39_quotient && !prof.is_shifted_fuse, "R39 flags");
    CHECK(prof.phase_init == PhaseInitMode::OFF, "R39 default phase_init=off");
    CHECK(prof.cadical_opts.empty(), "R39 default cadical_opts empty");
  }

  // 2. R=40 via legacy c q_r40_meta
  {
    Cnf cnf;
    cnf.q_lines.push_back("c q_r40_meta R=40 sh=0 p=4 b=28 dk=10000000 ndk=f0000000 r1_s17=0 k_front=14");
    RoundCliSpec cli;
    cli.preset = SolverPreset::PROP;
    const RoundProfile prof = resolve_round_profile(cli, cnf, nullptr);
    CHECK(prof.mode == RoundMode::R40 && prof.rounds == 40 && prof.shift == 0 && prof.kick_bit == 28,
          "auto R40 via q_r40_meta");
    CHECK(prof.is_shifted_fuse && !prof.is_r39_quotient, "R40 shifted fuse");
    CHECK(prof.phase_init == PhaseInitMode::PROTECT_X, "R40 PROP defaults protect_x");
  }

  // 3. R=41 and R=42 via c q_meta
  {
    Cnf c41;
    c41.q_lines.push_back("c q_meta R=41 sh=1 p=5 b=31 dk=80000000 ndk=80000000 r1_s17=0 k_front=14");
    RoundCliSpec cli;
    cli.preset = SolverPreset::FAST;
    const RoundProfile p41 = resolve_round_profile(cli, c41, nullptr);
    CHECK(p41.mode == RoundMode::R41 && p41.rounds == 41 && p41.shift == 1 && p41.kick_bit == 31, "auto R41");
    CHECK(p41.is_shifted_fuse, "R41 shifted");

    Cnf c42;
    c42.q_lines.push_back("c q_meta R=42 sh=2 p=6 b=1 dk=00000002 ndk=fffffffe r1_s17=0 k_front=14");
    const RoundProfile p42 = resolve_round_profile(cli, c42, nullptr);
    CHECK(p42.mode == RoundMode::R42 && p42.rounds == 42 && p42.shift == 2 && p42.kick_bit == 1, "auto R42");
    CHECK(p42.is_shifted_fuse, "R42 shifted");
  }

  // 4. Arbitrary shifted R=45 (sh omitted -> auto R-40 = 5, mode=SFS, zero C++ hardcoding!)
  {
    Cnf c45;
    c45.q_lines.push_back("c q_meta R=45 b=31");
    RoundCliSpec cli;
    cli.preset = SolverPreset::PROP;
    const RoundProfile p45 = resolve_round_profile(cli, c45, nullptr);
    CHECK(p45.mode == RoundMode::SFS && p45.rounds == 45 && p45.shift == 5 && p45.kick_bit == 31,
          "auto SFS R=45 sh=5");
    CHECK(p45.is_shifted_fuse && !p45.is_r39_quotient, "R45 shifted fuse");
  }

  // 5. Auto-detect via Model::q_words (multi-step Maj_17..19/Ch_17..19 -> highest shift sh=2 -> R=42)
  {
    Cnf cnf;
    Model m;
    m.is_quotient = true;
    m.q_words["Maj_17"] = WordPB{};
    m.q_words["Ch_17"] = WordPB{};
    m.q_words["Maj_19"] = WordPB{};
    m.q_words["Ch_19"] = WordPB{};
    RoundCliSpec cli;
    const RoundProfile prof = resolve_round_profile(cli, cnf, &m);
    CHECK(prof.mode == RoundMode::R42 && prof.rounds == 42 && prof.shift == 2 && prof.is_shifted_fuse,
          "auto multi-step Maj_17..19/Ch_17..19 -> R42 sh=2");
  }

  // 5b. Real R=39 H-Flip/CH18 (c order 39 + Maj_17/Ch_17, no Me9_cf) must NOT leak sh=0!
  {
    Cnf cnf;
    cnf.names["order"] = 39;
    Model m;
    m.is_quotient = true;
    m.q_words["Maj_17"] = WordPB{};
    m.q_words["Ch_17"] = WordPB{};
    RoundCliSpec cli;
    const RoundProfile prof = resolve_round_profile(cli, cnf, &m);
    CHECK(prof.mode == RoundMode::R39 && prof.rounds == 39 && prof.shift == -1 &&
              prof.is_r39_quotient && !prof.is_shifted_fuse,
          "auto R=39 H-Flip/CH18 without Me9_cf keeps sh=-1");
  }

  // 5c. Non-shifted <40 order with Maj_17/Ch_17 must stay GENERIC (no sh=0 leak)
  {
    Cnf cnf;
    cnf.names["order"] = 32;
    Model m;
    m.is_quotient = true;
    m.q_words["Maj_17"] = WordPB{};
    m.q_words["Ch_17"] = WordPB{};
    RoundCliSpec cli;
    const RoundProfile prof = resolve_round_profile(cli, cnf, &m);
    CHECK(prof.mode == RoundMode::GENERIC && prof.rounds == 32 && prof.shift == -1 &&
              !prof.is_shifted_fuse && !prof.is_r39_quotient,
          "auto R=32 with Maj_17/Ch_17 stays GENERIC sh=-1");
  }

  // 6. Standard Nejati / generic SHA-256 (order=22)
  {
    Cnf cnf;
    cnf.names["order"] = 22;
    RoundCliSpec cli;
    cli.preset = SolverPreset::PROP;
    const RoundProfile prof = resolve_round_profile(cli, cnf, nullptr);
    CHECK(prof.mode == RoundMode::GENERIC && prof.rounds == 22 && prof.shift == -1, "auto generic R=22");
    CHECK(!prof.is_shifted_fuse && !prof.is_r39_quotient, "generic flags");
    CHECK(prof.phase_init == PhaseInitMode::OFF, "generic PROP keeps phase_init=off");
  }
  printf("  [PASS] test_auto_detection\n");
}

static void test_explicit_modes_and_overrides() {
  Cnf empty;

  struct Case {
    RoundMode mode;
    int exp_r;
    int exp_sh;
    bool exp_sf;
    bool exp_r39;
  };
  const Case cases[] = {
      {RoundMode::R39, 39, -1, false, true},
      {RoundMode::R40, 40, 0, true, false},
      {RoundMode::R41, 41, 1, true, false},
      {RoundMode::R42, 42, 2, true, false},
      {RoundMode::SFS, 40, 0, true, false},
      {RoundMode::GENERIC, 0, -1, false, false},
  };
  for (const Case &tc : cases) {
    RoundCliSpec cli;
    cli.mode = tc.mode;
    const RoundProfile prof = resolve_round_profile(cli, empty, nullptr);
    CHECK(prof.mode == tc.mode && prof.rounds == tc.exp_r && prof.shift == tc.exp_sh &&
              prof.is_shifted_fuse == tc.exp_sf && prof.is_r39_quotient == tc.exp_r39,
          "explicit mode defaults");
  }

  // Explicit CLI --rounds / --shift / --kick-bit override CNF c q_meta
  {
    Cnf c40;
    c40.q_lines.push_back("c q_meta R=40 sh=0 b=28");
    RoundCliSpec cli;
    cli.mode = RoundMode::SFS;
    cli.rounds_override = 46;
    cli.shift_override = 6;
    cli.kick_bit_override = 5;
    const RoundProfile prof = resolve_round_profile(cli, c40, nullptr);
    CHECK(prof.mode == RoundMode::SFS && prof.rounds == 46 && prof.shift == 6 && prof.kick_bit == 5,
          "explicit overrides beat q_meta");
  }

  // --mode=sfs --rounds=44 infers sh=4 automatically
  {
    RoundCliSpec cli;
    cli.mode = RoundMode::SFS;
    cli.rounds_override = 44;
    const RoundProfile prof = resolve_round_profile(cli, empty, nullptr);
    CHECK(prof.mode == RoundMode::SFS && prof.rounds == 44 && prof.shift == 4 && prof.is_shifted_fuse,
          "sfs --rounds=44 -> sh=4");
  }
  printf("  [PASS] test_explicit_modes_and_overrides\n");
}

static void test_presets_and_r39_isolation() {
  Cnf c40;
  c40.q_lines.push_back("c q_meta R=40 sh=0 b=28");

  // 1. default (NONE): untouched PropOptions, empty cadical_opts
  {
    RoundCliSpec cli;
    const RoundProfile prof = resolve_round_profile(cli, c40, nullptr);
    PropOptions po;
    bool plain = false;
    apply_profile_to_prop_options(prof, cli, po, plain);
    CHECK(!plain && po.bitslice && po.chain && po.use_ew, "default keeps core props on");
    CHECK(!po.r3max_xor && !po.r40_cone_prop && !po.r40_v_init_phase, "default leaves r40 props off");
    CHECK(po.kc2.mode == Kc2Mode::OFF && prof.cadical_opts.empty() &&
              prof.optional_cadical_opts.empty(),
          "default leaves kc2/cadical untouched");
  }

  // 2. plain: Kissat-parity CaDiCaL bundle, sets plain=true, no stabilize=0
  {
    RoundCliSpec cli;
    cli.preset = SolverPreset::PLAIN;
    const RoundProfile prof = resolve_round_profile(cli, c40, nullptr);
    PropOptions po;
    bool plain = false;
    apply_profile_to_prop_options(prof, cli, po, plain);
    CHECK(plain, "PLAIN sets plain=true");
    CHECK(has_opt(prof, "phase", 0) && has_opt(prof, "inprocessing", 0) &&
              has_opt(prof, "elim", 0) && has_opt(prof, "vivify", 0) &&
              has_opt(prof, "congruence", 0) && has_opt(prof, "chrono", 1) &&
              has_opt(prof, "target", 0) && has_opt(prof, "rephase", 0) &&
              has_opt(prof, "walk", 0),
          "PLAIN P7 CaDiCaL opts (target=0, rephase=0, walk=0)");
    CHECK(!has_opt_key(prof, "stabilize"), "PLAIN does not force stabilize=0");
    CHECK(prof.optional_cadical_opts.empty(), "PLAIN has no optional_cadical_opts");
    CHECK(prof.summary().find("phase_init=protect_x(flip)") != std::string::npos, "PLAIN summary flip tag");
  }

  // 3. fast: low-overhead props (no bitslice/chain/ew, 2WL-only r3max_xor, shift-cone on)
  {
    RoundCliSpec cli;
    cli.preset = SolverPreset::FAST;
    const RoundProfile prof = resolve_round_profile(cli, c40, nullptr);
    PropOptions po;
    bool plain = false;
    apply_profile_to_prop_options(prof, cli, po, plain);
    CHECK(!plain && !po.bitslice && !po.chain && !po.use_ew, "FAST disables bitslice/chain/ew");
    CHECK(po.r3max_xor && !po.r3max_xor_ge && po.r40_cone_prop && po.r40_cone_sh == 0,
          "FAST enables 2WL-only xor + shift-cone");
    CHECK(po.forgettable && po.keep_short_reasons == 4, "FAST forgettable + ksr=4");
    CHECK(po.r40_v_init_phase && !po.r40_all_flip && po.r40_phase_release == -1, "FAST protect_x(first)");
    CHECK(has_opt(prof, "target", 1) && has_opt(prof, "rephase", 1) && has_opt(prof, "walk", 0),
          "FAST P7 CaDiCaL opts (target=1, rephase=1, walk=0)");
    CHECK(has_optional_opt(prof, "extreasontier3", 8), "FAST sets optional extreasontier3=8");
  }

  // 4. prop & focused
  {
    RoundCliSpec cli;
    cli.preset = SolverPreset::PROP;
    const RoundProfile p_prop = resolve_round_profile(cli, c40, nullptr);
    PropOptions po;
    bool plain = false;
    apply_profile_to_prop_options(p_prop, cli, po, plain);
    CHECK(!plain && !po.bitslice && po.chain && po.use_ew && po.ew_conflict_only,
          "PROP keeps chain+ew(conflict-only on shifted R>=40), disables bitslice");
    CHECK(po.r3max_xor && po.r3max_xor_ge && po.r40_cone_prop && po.r40_cone_sh == 0, "PROP full r3max+cone");
    CHECK(has_opt(p_prop, "target", 1) && has_opt(p_prop, "rephase", 1) && has_opt(p_prop, "walk", 0),
          "PROP P7 CaDiCaL opts (target=1, rephase=1, walk=0)");
    CHECK(has_optional_opt(p_prop, "extreasontier3", 8), "PROP sets optional extreasontier3=8");
    CHECK(!has_opt_key(p_prop, "stabilize"), "PROP keeps default stabilize");

    cli.preset = SolverPreset::FOCUSED;
    const RoundProfile p_foc = resolve_round_profile(cli, c40, nullptr);
    CHECK(has_opt(p_foc, "target", 1) && has_opt(p_foc, "rephase", 1) && has_opt(p_foc, "walk", 0),
          "FOCUSED P7 CaDiCaL opts (target=1, rephase=1, walk=0)");
    CHECK(has_optional_opt(p_foc, "extreasontier3", 8), "FOCUSED sets optional extreasontier3=8");
    CHECK(has_opt(p_foc, "stabilize", 0), "FOCUSED sets stabilize=0");

    // V5-L1: TURBO = PROP + virt_conflict_only + extreasontier3=8 + carry-free v=0 default on shifted R>=40
    cli.preset = SolverPreset::TURBO;
    const RoundProfile p_turbo = resolve_round_profile(cli, c40, nullptr);
    PropOptions pot;
    bool plain_t = false;
    apply_profile_to_prop_options(p_turbo, cli, pot, plain_t);
    CHECK(!plain_t && !pot.bitslice && pot.chain && pot.use_ew && pot.ew_conflict_only && pot.virt_conflict_only,
          "TURBO enables ew_conflict_only + virt_conflict_only on shifted R>=40");
    CHECK(p_turbo.phase_init == PhaseInitMode::OFF && !pot.r40_v_init_phase,
          "TURBO defaults to phase_init=off (carry-free v=0)");
    CHECK(has_opt(p_turbo, "target", 1) && has_opt(p_turbo, "rephase", 1) && has_opt(p_turbo, "walk", 0),
          "TURBO P7 CaDiCaL opts");
    CHECK(has_optional_opt(p_turbo, "extreasontier3", 8), "TURBO sets optional extreasontier3=8");

    // TURBO on non-shifted GENERIC R=22 must NOT leak ew_conflict_only or virt_conflict_only
    Cnf c22;
    c22.names["order"] = 22;
    const RoundProfile p_turbo22 = resolve_round_profile(cli, c22, nullptr);
    PropOptions pot22;
    bool plain_t22 = false;
    apply_profile_to_prop_options(p_turbo22, cli, pot22, plain_t22);
    CHECK(!pot22.ew_conflict_only && !pot22.virt_conflict_only && !pot22.r40_cone_prop,
          "TURBO on R=22 does not leak shifted flags");
  }

  // 5. R39_M9: ZERO R=39 regression (no R=40 CaDiCaL/phase leakage!)
  {
    Cnf c39;
    Model m39;
    m39.is_quotient = true;
    m39.q_words["Me9_cf"] = WordPB{};
    RoundCliSpec cli;
    cli.mode = RoundMode::AUTO;
    cli.preset = SolverPreset::R39_M9;
    const RoundProfile prof = resolve_round_profile(cli, c39, &m39);
    PropOptions po;
    bool plain = false;
    apply_profile_to_prop_options(prof, cli, po, plain);
    CHECK(prof.mode == RoundMode::R39 && prof.is_r39_quotient && !prof.is_shifted_fuse, "R39_M9 mode");
    CHECK(po.m9_exact_2048 && po.f1_r12_dfa && po.dw27_prop && po.r18_dfa && po.m9_cb_decide,
          "R39_M9 enables exact 5-flag bundle");
    CHECK(prof.cadical_opts.empty() && prof.optional_cadical_opts.empty(),
          "R39_M9 does NOT inject R=40 cadical_opts");
    CHECK(prof.phase_init == PhaseInitMode::OFF && !po.r40_v_init_phase && po.kc2.mode == Kc2Mode::OFF,
          "R39_M9 does NOT inject R=40 phase_init or kc2");
    CHECK(po.bitslice && po.chain && po.use_ew && !po.ew_conflict_only && !po.r3max_xor && !po.r40_cone_prop,
          "R39_M9 preserves core ShaProp defaults");
  }
  printf("  [PASS] test_presets_and_r39_isolation\n");
}

static void test_explicit_override_precedence() {
  Cnf c41;
  c41.q_lines.push_back("c q_meta R=41 sh=1 b=31");

  // Explicit CLI flags MUST beat --preset=fast
  {
    RoundCliSpec cli;
    cli.preset = SolverPreset::FAST;
    cli.bitslice_explicit = true;
    cli.chain_explicit = true;
    cli.ew_explicit = true;
    cli.r3max_xor_ge_explicit = true;
    cli.shift_cone_explicit = true;
    cli.forgettable_explicit = true;
    cli.keep_short_explicit = true;

    PropOptions po;
    po.bitslice = true;
    po.chain = true;
    po.use_ew = true;
    po.r3max_xor_ge = true;
    po.r40_cone_prop = false;
    po.forgettable = false;
    po.keep_short_reasons = 12;
    bool plain = false;

    const RoundProfile prof = resolve_round_profile(cli, c41, nullptr);
    apply_profile_to_prop_options(prof, cli, po, plain);
    CHECK(po.bitslice && po.chain && po.use_ew && po.r3max_xor_ge, "explicit flags beat FAST off-defaults");
    CHECK(!po.r40_cone_prop && !po.forgettable && po.keep_short_reasons == 12,
          "explicit flags beat FAST on-defaults");
    CHECK(po.r3max_xor, "non-overridden FAST flag still applied");
  }

  // Explicit CLI flags beat --preset=prop
  {
    RoundCliSpec cli;
    cli.preset = SolverPreset::PROP;
    cli.ew_conflict_only_explicit = true;
    cli.r3max_xor_explicit = true;
    cli.dual_closure_explicit = true;
    cli.phase_init_explicit = true;
    cli.phase_init = PhaseInitMode::OFF;
    cli.phase_release_explicit = true;
    cli.phase_release = 0;

    PropOptions po;
    po.ew_conflict_only = false;
    po.r3max_xor = false;
    po.r40_dual_r17 = false;
    bool plain = false;

    const RoundProfile prof = resolve_round_profile(cli, c41, nullptr);
    apply_profile_to_prop_options(prof, cli, po, plain);
    CHECK(!po.ew_conflict_only && !po.r3max_xor && !po.r40_dual_r17 && !po.r40_v_init_phase && po.r40_phase_release == 0,
          "explicit flags beat PROP defaults");
  }

  // Explicit --no-virt-conflict-only and --phase-init=protect_x beat --preset=turbo
  {
    RoundCliSpec cli;
    cli.preset = SolverPreset::TURBO;
    cli.virt_conflict_only_explicit = true;
    cli.phase_init_explicit = true;
    cli.phase_init = PhaseInitMode::PROTECT_X;
    PropOptions po;
    po.virt_conflict_only = false;
    bool plain = false;
    const RoundProfile prof = resolve_round_profile(cli, c41, nullptr);
    apply_profile_to_prop_options(prof, cli, po, plain);
    CHECK(!po.virt_conflict_only && po.ew_conflict_only && po.r40_v_init_phase && !po.r40_all_flip,
          "explicit flags beat TURBO defaults");
  }
  printf("  [PASS] test_explicit_override_precedence\n");
}

static void test_legacy_r40_aliases() {
  Cnf c40;
  c40.q_lines.push_back("c q_r40_meta R=40 sh=0 b=28");

  // Exact equivalence: `--r40-preset=prop --r40-all-flip --r40-phase-release=16 --r40-cone-sh=1 --no-r40-dual-r17`
  // vs canonical:      `--mode=auto --preset=prop --phase-init=all_flip --phase-release=16 --shift=1 --no-dual-closure`
  RoundCliSpec legacy, canon;
  // Legacy alias mapping (mirrors src/main.cpp CLI parser)
  parse_solver_preset("prop", legacy.preset);
  legacy.phase_init = PhaseInitMode::ALL_FLIP;
  legacy.phase_init_explicit = true;
  legacy.phase_release = 16;
  legacy.phase_release_explicit = true;
  legacy.shift_override = 1;
  legacy.dual_closure_explicit = true;

  // Canonical mapping
  canon.mode = RoundMode::AUTO;
  canon.preset = SolverPreset::PROP;
  canon.phase_init = PhaseInitMode::ALL_FLIP;
  canon.phase_init_explicit = true;
  canon.phase_release = 16;
  canon.phase_release_explicit = true;
  canon.shift_override = 1;
  canon.dual_closure_explicit = true;

  const RoundProfile pl = resolve_round_profile(legacy, c40, nullptr);
  const RoundProfile pc = resolve_round_profile(canon, c40, nullptr);
  PropOptions pol, poc;
  pol.r40_dual_r17 = false;
  poc.r40_dual_r17 = false;
  bool plain_l = false, plain_c = false;
  apply_profile_to_prop_options(pl, legacy, pol, plain_l);
  apply_profile_to_prop_options(pc, canon, poc, plain_c);

  CHECK(pl.summary() == pc.summary(), "legacy alias summary matches canonical");
  CHECK(pl.mode == pc.mode && pl.shift == pc.shift && pl.phase_init == pc.phase_init &&
            pl.phase_release == pc.phase_release,
        "legacy alias profile fields match canonical");
  CHECK(pol.r40_all_flip && pol.r40_v_init_phase && pol.r40_phase_release == 16 &&
            pol.r40_cone_sh == 1 && !pol.r40_dual_r17 && pol.r3max_xor && pol.r40_cone_prop,
        "legacy alias PropOptions exact");
  CHECK(plain_l == plain_c && !plain_l, "legacy alias plain parity");
  printf("  [PASS] test_legacy_r40_aliases\n");
}

static void test_phase_init_kc2() {
  Cnf c40;
  c40.q_lines.push_back("c q_meta R=40 sh=0 b=28");

  // 1. --preset=prop --phase-init=kc2 -> auto-enables Kc2Mode::PHASE, disables SplitMix64 double-seeding
  {
    RoundCliSpec cli;
    cli.preset = SolverPreset::PROP;
    cli.phase_init = PhaseInitMode::KC2;
    cli.phase_init_explicit = true;
    const RoundProfile prof = resolve_round_profile(cli, c40, nullptr);
    PropOptions po;
    bool plain = false;
    apply_profile_to_prop_options(prof, cli, po, plain);
    CHECK(prof.phase_init == PhaseInitMode::KC2, "phase_init=kc2 resolved");
    CHECK(!po.r40_v_init_phase && !po.r40_all_flip, "kc2 suppresses SplitMix64 double-seeding");
    CHECK(po.kc2.mode == Kc2Mode::PHASE, "kc2 auto-activates Kc2Mode::PHASE on PROP");
    CHECK(po.r40_phase_release == -1, "kc2 defaults to per-var first-assign release");
    CHECK(prof.summary().find("phase_init=kc2(first)") != std::string::npos, "kc2(first) summary");
  }

  // 2. --preset=prop --phase-init=kc2 --kc2=full (explicit kc2 beats default PHASE)
  {
    RoundCliSpec cli;
    cli.preset = SolverPreset::PROP;
    cli.phase_init = PhaseInitMode::KC2;
    cli.phase_init_explicit = true;
    cli.kc2_explicit = true;
    const RoundProfile prof = resolve_round_profile(cli, c40, nullptr);
    PropOptions po;
    po.kc2.mode = Kc2Mode::FULL;
    bool plain = false;
    apply_profile_to_prop_options(prof, cli, po, plain);
    CHECK(po.kc2.mode == Kc2Mode::FULL, "explicit --kc2=full preserved");
  }

  // 3. --preset=prop --phase-init=kc2 --kc2=off (explicit off preserved)
  {
    RoundCliSpec cli;
    cli.preset = SolverPreset::PROP;
    cli.phase_init = PhaseInitMode::KC2;
    cli.phase_init_explicit = true;
    cli.kc2_explicit = true;
    const RoundProfile prof = resolve_round_profile(cli, c40, nullptr);
    PropOptions po;
    po.kc2.mode = Kc2Mode::OFF;
    bool plain = false;
    apply_profile_to_prop_options(prof, cli, po, plain);
    CHECK(po.kc2.mode == Kc2Mode::OFF, "explicit --kc2=off preserved");
  }

  // 4. --preset=plain --phase-init=kc2 -> plain=true, po.kc2.mode stays OFF (uses w.flip_var fast path)
  {
    RoundCliSpec cli;
    cli.preset = SolverPreset::PLAIN;
    cli.phase_init = PhaseInitMode::KC2;
    cli.phase_init_explicit = true;
    const RoundProfile prof = resolve_round_profile(cli, c40, nullptr);
    PropOptions po;
    bool plain = false;
    apply_profile_to_prop_options(prof, cli, po, plain);
    CHECK(plain && po.kc2.mode == Kc2Mode::OFF && !po.r40_v_init_phase, "PLAIN+kc2 uses flip fast path");
    CHECK(prof.summary().find("phase_init=kc2(flip)") != std::string::npos, "kc2(flip) summary");
  }

  // 5. --preset=fast --phase-init=kc2 --phase-release=64
  {
    RoundCliSpec cli;
    cli.preset = SolverPreset::FAST;
    cli.phase_init = PhaseInitMode::KC2;
    cli.phase_init_explicit = true;
    cli.phase_release = 64;
    cli.phase_release_explicit = true;
    const RoundProfile prof = resolve_round_profile(cli, c40, nullptr);
    PropOptions po;
    bool plain = false;
    apply_profile_to_prop_options(prof, cli, po, plain);
    CHECK(po.kc2.mode == Kc2Mode::PHASE && po.r40_phase_release == 64, "FAST+kc2+release=64");
    CHECK(prof.summary().find("phase_init=kc2(64)") != std::string::npos, "kc2(64) summary");
  }
  printf("  [PASS] test_phase_init_kc2\n");
}

static void test_parse_sha_mode_and_forwarding() {
  Cnf c_empty;
  std::string err;

  {
    RoundCliSpec cli;
    CHECK(parse_sha_mode("r40-b31", cli, err), "parse_sha_mode r40-b31");
    const RoundProfile prof = resolve_round_profile(cli, c_empty, nullptr);
    PropOptions po; bool plain = false;
    apply_profile_to_prop_options(prof, cli, po, plain);
    CHECK(prof.mode == RoundMode::R40 && prof.rounds == 40 && prof.shift == 0, "r40-b31 geometry");
    CHECK(prof.preset == SolverPreset::TURBO && po.r40_cone_prop && po.r40_cone_b == 31, "r40-b31 forwards b=31");
  }
  {
    RoundCliSpec cli;
    CHECK(parse_sha_mode("r40-px", cli, err), "parse_sha_mode r40-px");
    const RoundProfile prof = resolve_round_profile(cli, c_empty, nullptr);
    PropOptions po; bool plain = false;
    apply_profile_to_prop_options(prof, cli, po, plain);
    CHECK(prof.preset == SolverPreset::PROP && prof.phase_init == PhaseInitMode::PROTECT_X && po.r40_v_init_phase, "r40-px preset+px");
  }
  {
    RoundCliSpec cli;
    cli.preset = SolverPreset::FAST;
    cli.preset_explicit = true;
    CHECK(parse_sha_mode("r41-fuse28", cli, err), "parse_sha_mode r41-fuse28 with explicit preset");
    const RoundProfile prof = resolve_round_profile(cli, c_empty, nullptr);
    CHECK(prof.mode == RoundMode::R41 && prof.rounds == 41 && prof.shift == 1 && prof.preset == SolverPreset::FAST, "explicit preset beats r41-fuse28");
  }
  {
    RoundCliSpec cli;
    CHECK(parse_sha_mode("r42-fuse29", cli, err), "parse_sha_mode r42-fuse29");
    CHECK(cli.rounds_override == 42 && cli.shift_override == 2 && cli.preset == SolverPreset::TURBO, "r42-fuse29 fields");
  }
  {
    RoundCliSpec cli;
    CHECK(parse_sha_mode("r45", cli, err), "parse_sha_mode r45");
    CHECK(cli.mode == RoundMode::SFS && cli.rounds_override == 45 && cli.shift_override == 5, "r45 -> sfs sh=5");
    CHECK(!parse_sha_mode("r40-nope", cli, err) && !err.empty(), "reject bad sha-mode");
  }
  printf("  [PASS] test_parse_sha_mode_and_forwarding\n");
}

int main() {
  printf("test_round_profile: running...\n");
  test_parsers();
  test_extract_round_meta();
  test_auto_detection();
  test_explicit_modes_and_overrides();
  test_presets_and_r39_isolation();
  test_explicit_override_precedence();
  test_legacy_r40_aliases();
  test_phase_init_kc2();
  test_parse_sha_mode_and_forwarding();
  if (g_fails) {
    fprintf(stderr, "test_round_profile: %d FAILURE(S)\n", g_fails);
    return 1;
  }
  printf("test_round_profile: ALL PASS (0 failures)\n");
  return 0;
}
