// round_profile.cpp -- Parameterized round-mode & solver-preset resolution.
#include "round_profile.hpp"
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <sstream>

namespace shaman {

static bool parse_hex_u32_rp(const std::string &s, uint32_t &out) {
  if (s.empty()) return false;
  char *ep = nullptr;
  errno = 0;
  unsigned long v = strtoul(s.c_str(), &ep, 16);
  if (errno || ep == s.c_str() || *ep != '\0' || v > 0xFFFFFFFFUL) return false;
  out = (uint32_t) v;
  return true;
}

static bool parse_int_rp(const std::string &s, int &out) {
  if (s.empty()) return false;
  char *ep = nullptr;
  errno = 0;
  long v = strtol(s.c_str(), &ep, 10);
  if (errno || ep == s.c_str() || *ep != '\0' || v < -1000000 || v > 1000000) return false;
  out = (int) v;
  return true;
}

bool parse_round_mode(const std::string &s, RoundMode &out) {
  if (s == "auto") { out = RoundMode::AUTO; return true; }
  if (s == "r39") { out = RoundMode::R39; return true; }
  if (s == "r40") { out = RoundMode::R40; return true; }
  if (s == "r41") { out = RoundMode::R41; return true; }
  if (s == "r42") { out = RoundMode::R42; return true; }
  if (s == "sfs") { out = RoundMode::SFS; return true; }
  if (s == "generic") { out = RoundMode::GENERIC; return true; }
  return false;
}

bool parse_sha_mode(const std::string &s, RoundCliSpec &cli, std::string &err) {
  if (s == "auto") { cli.mode = RoundMode::AUTO; return true; }
  if (s == "r39") {
    cli.mode = RoundMode::R39;
    if (!cli.preset_explicit) cli.preset = SolverPreset::R39_M9;
    return true;
  }
  if (s == "r40") { cli.mode = RoundMode::R40; return true; }
  if (s == "r40-px") {
    cli.mode = RoundMode::R40;
    if (cli.rounds_override < 0) cli.rounds_override = 40;
    if (cli.shift_override < 0) cli.shift_override = 0;
    if (!cli.preset_explicit) cli.preset = SolverPreset::PROP;
    if (!cli.phase_init_explicit) {
      cli.phase_init = PhaseInitMode::PROTECT_X;
      cli.phase_init_explicit = true;
    }
    return true;
  }
  if (s == "r40-b31") {
    cli.mode = RoundMode::R40;
    if (cli.rounds_override < 0) cli.rounds_override = 40;
    if (cli.shift_override < 0) cli.shift_override = 0;
    if (cli.kick_bit_override < 0) cli.kick_bit_override = 31;
    if (!cli.preset_explicit) cli.preset = SolverPreset::TURBO;
    return true;
  }
  if (s == "r41") { cli.mode = RoundMode::R41; return true; }
  if (s == "r41-fuse28") {
    cli.mode = RoundMode::R41;
    if (cli.rounds_override < 0) cli.rounds_override = 41;
    if (cli.shift_override < 0) cli.shift_override = 1;
    if (!cli.preset_explicit) cli.preset = SolverPreset::TURBO;
    return true;
  }
  if (s == "r42") { cli.mode = RoundMode::R42; return true; }
  if (s == "r42-fuse29") {
    cli.mode = RoundMode::R42;
    if (cli.rounds_override < 0) cli.rounds_override = 42;
    if (cli.shift_override < 0) cli.shift_override = 2;
    if (!cli.preset_explicit) cli.preset = SolverPreset::TURBO;
    return true;
  }
  if (s == "sfs") { cli.mode = RoundMode::SFS; return true; }
  if (s == "generic") { cli.mode = RoundMode::GENERIC; return true; }
  if (s.size() >= 3 && s[0] == 'r') {
    int r = 0;
    if (parse_int_rp(s.substr(1), r) && r >= 43 && r <= 64) {
      cli.mode = RoundMode::SFS;
      if (cli.rounds_override < 0) cli.rounds_override = r;
      if (cli.shift_override < 0) cli.shift_override = r - 40;
      return true;
    }
  }
  if (s.rfind("sfs-", 0) == 0) {
    int r = 0;
    if (parse_int_rp(s.substr(4), r) && r >= 40 && r <= 64) {
      cli.mode = RoundMode::SFS;
      if (cli.rounds_override < 0) cli.rounds_override = r;
      if (cli.shift_override < 0) cli.shift_override = r - 40;
      return true;
    }
  }
  err = "unknown --sha-mode=" + s +
        " (use auto, r39, r40, r40-px, r40-b31, r41, r41-fuse28, r42, r42-fuse29, r43..r64, sfs, sfs-40..sfs-64, or generic)";
  return false;
}

bool parse_solver_preset(const std::string &s, SolverPreset &out) {
  if (s == "default" || s == "none") { out = SolverPreset::NONE; return true; }
  if (s == "plain") { out = SolverPreset::PLAIN; return true; }
  if (s == "fast") { out = SolverPreset::FAST; return true; }
  if (s == "prop") { out = SolverPreset::PROP; return true; }
  if (s == "focused") { out = SolverPreset::FOCUSED; return true; }
  if (s == "turbo") { out = SolverPreset::TURBO; return true; }
  if (s == "r39-m9" || s == "r39_m9") { out = SolverPreset::R39_M9; return true; }
  return false;
}

bool parse_phase_init_mode(const std::string &s, PhaseInitMode &out) {
  if (s == "off" || s == "none") { out = PhaseInitMode::OFF; return true; }
  if (s == "protect_x" || s == "protect-x" || s == "px") { out = PhaseInitMode::PROTECT_X; return true; }
  if (s == "all_flip" || s == "all-flip" || s == "all") { out = PhaseInitMode::ALL_FLIP; return true; }
  if (s == "kc2") { out = PhaseInitMode::KC2; return true; }
  return false;
}

const char *round_mode_name(RoundMode m) {
  switch (m) {
  case RoundMode::AUTO: return "auto";
  case RoundMode::R39: return "r39";
  case RoundMode::R40: return "r40";
  case RoundMode::R41: return "r41";
  case RoundMode::R42: return "r42";
  case RoundMode::SFS: return "sfs";
  case RoundMode::GENERIC: return "generic";
  }
  return "generic";
}

const char *solver_preset_name(SolverPreset p) {
  switch (p) {
  case SolverPreset::NONE: return "default";
  case SolverPreset::PLAIN: return "plain";
  case SolverPreset::FAST: return "fast";
  case SolverPreset::PROP: return "prop";
  case SolverPreset::FOCUSED: return "focused";
  case SolverPreset::TURBO: return "turbo";
  case SolverPreset::R39_M9: return "r39-m9";
  }
  return "default";
}

const char *phase_init_name(PhaseInitMode m) {
  switch (m) {
  case PhaseInitMode::OFF: return "off";
  case PhaseInitMode::PROTECT_X: return "protect_x";
  case PhaseInitMode::ALL_FLIP: return "all_flip";
  case PhaseInitMode::KC2: return "kc2";
  }
  return "off";
}

RoundMeta extract_round_meta(const Cnf &cnf) {
  RoundMeta rm;
  for (const std::string &ln : cnf.q_lines) {
    std::istringstream iss(ln);
    std::string ctok, tag;
    if (!(iss >> ctok >> tag) || ctok != "c") continue;
    if (tag != "q_meta" && tag != "q_r40_meta") continue;
    rm.has_meta_line = true;
    std::string kv;
    while (iss >> kv) {
      const size_t eq = kv.find('=');
      if (eq == std::string::npos) continue;
      const std::string k = kv.substr(0, eq);
      const std::string v = kv.substr(eq + 1);
      int iv = 0;
      uint32_t hv = 0;
      if (k == "R" && parse_int_rp(v, iv)) rm.rounds = iv;
      else if (k == "sh" && parse_int_rp(v, iv)) rm.shift = iv;
      else if (k == "p" && parse_int_rp(v, iv)) rm.prefix_p = iv;
      else if (k == "b" && parse_int_rp(v, iv)) rm.kick_bit = iv;
      else if (k == "dk" && parse_hex_u32_rp(v, hv)) { rm.dk = hv; rm.has_dk = true; }
      else if (k == "ndk" && parse_hex_u32_rp(v, hv)) { rm.ndk = hv; rm.has_ndk = true; }
      else if (k == "r1_s17" && parse_int_rp(v, iv)) { rm.r1_s17 = iv; rm.has_r1_s17 = true; }
      else if (k == "k_front" && parse_int_rp(v, iv)) rm.k_front = iv;
    }
  }
  if (rm.rounds < 0) {
    auto it = cnf.names.find("order");
    if (it != cnf.names.end() && it->second >= 1 && it->second <= 64)
      rm.rounds = (int) it->second;
  }
  return rm;
}

static RoundMode mode_for_rounds(int r) {
  if (r == 39) return RoundMode::R39;
  if (r == 40) return RoundMode::R40;
  if (r == 41) return RoundMode::R41;
  if (r == 42) return RoundMode::R42;
  if (r > 42) return RoundMode::SFS;
  return RoundMode::GENERIC;
}

static int detect_maj_shift(const Model *model) {
  if (!model || !model->is_quotient) return -1;
  for (int s = 24; s >= 0; s--) {
    if (model->q_words.count("Maj_" + std::to_string(17 + s)) &&
        model->q_words.count("Ch_" + std::to_string(17 + s))) {
      return s;
    }
  }
  return -1;
}

RoundProfile resolve_round_profile(const RoundCliSpec &cli, const Cnf &cnf, const Model *model) {
  const RoundMeta meta = extract_round_meta(cnf);
  RoundProfile prof;
  prof.preset = cli.preset;
  prof.rounds = (cli.rounds_override >= 0) ? cli.rounds_override : (meta.rounds >= 0 ? meta.rounds : 0);
  prof.kick_bit = (cli.kick_bit_override >= 0) ? cli.kick_bit_override : meta.kick_bit;

  if (cli.mode == RoundMode::AUTO) {
    if (model && model->is_quotient && model->q_words.count("Me9_cf")) {
      prof.mode = RoundMode::R39;
      if (prof.rounds == 0) prof.rounds = 39;
    } else if (prof.rounds == 39) {
      prof.mode = RoundMode::R39;
      prof.shift = cli.shift_override;
    } else if (meta.has_meta_line || prof.rounds >= 40) {
      prof.mode = (prof.rounds >= 40) ? mode_for_rounds(prof.rounds) : RoundMode::SFS;
      if (cli.shift_override >= 0) prof.shift = cli.shift_override;
      else if (meta.shift >= 0) prof.shift = meta.shift;
      else if (prof.rounds >= 40) prof.shift = prof.rounds - 40;
      else prof.shift = 0;
      if (prof.rounds == 0 && prof.shift >= 0) prof.rounds = 40 + prof.shift;
    } else if (prof.rounds > 0 && prof.rounds < 40) {
      prof.mode = RoundMode::GENERIC;
      prof.shift = cli.shift_override;
    } else {
      const int msh = detect_maj_shift(model);
      if (msh >= 0) {
        prof.shift = (cli.shift_override >= 0) ? cli.shift_override : msh;
        if (prof.rounds == 0) prof.rounds = 40 + prof.shift;
        prof.mode = mode_for_rounds(prof.rounds);
      } else if (cli.shift_override >= 0) {
        prof.shift = cli.shift_override;
        if (prof.rounds == 0) prof.rounds = 40 + prof.shift;
        prof.mode = mode_for_rounds(prof.rounds);
      } else {
        prof.mode = RoundMode::GENERIC;
      }
    }
  } else {
    prof.mode = cli.mode;
    switch (cli.mode) {
    case RoundMode::R39:
      if (prof.rounds == 0) prof.rounds = 39;
      prof.shift = cli.shift_override;
      break;
    case RoundMode::R40:
      if (prof.rounds == 0) prof.rounds = 40;
      prof.shift = (cli.shift_override >= 0) ? cli.shift_override : 0;
      break;
    case RoundMode::R41:
      if (prof.rounds == 0) prof.rounds = 41;
      prof.shift = (cli.shift_override >= 0) ? cli.shift_override : 1;
      break;
    case RoundMode::R42:
      if (prof.rounds == 0) prof.rounds = 42;
      prof.shift = (cli.shift_override >= 0) ? cli.shift_override : 2;
      break;
    case RoundMode::SFS:
      if (cli.shift_override >= 0) prof.shift = cli.shift_override;
      else if (meta.shift >= 0) prof.shift = meta.shift;
      else if (prof.rounds >= 40) prof.shift = prof.rounds - 40;
      else prof.shift = 0;
      if (prof.rounds == 0 && prof.shift >= 0) prof.rounds = 40 + prof.shift;
      break;
    case RoundMode::GENERIC:
    case RoundMode::AUTO:
      prof.shift = cli.shift_override;
      break;
    }
  }

  prof.is_r39_quotient = (prof.mode == RoundMode::R39) ||
                         (model && model->is_quotient && model->q_words.count("Me9_cf"));
  prof.is_shifted_fuse = (prof.mode == RoundMode::R40 || prof.mode == RoundMode::R41 ||
                          prof.mode == RoundMode::R42 || prof.mode == RoundMode::SFS ||
                          (prof.shift >= 0 && !prof.is_r39_quotient));

  if (cli.phase_init_explicit) {
    prof.phase_init = cli.phase_init;
  } else if (prof.is_shifted_fuse &&
             (prof.preset == SolverPreset::PLAIN || prof.preset == SolverPreset::FAST ||
              prof.preset == SolverPreset::PROP || prof.preset == SolverPreset::FOCUSED)) {
    prof.phase_init = PhaseInitMode::PROTECT_X;
  } else {
    prof.phase_init = PhaseInitMode::OFF;
  }
  prof.phase_release = cli.phase_release_explicit ? cli.phase_release : -1;

  // Preset CaDiCaL bundle (P7 + V5-L1):
  // - PLAIN: walk=0, target=0, rephase=0 (without ShaProp, target=1 locks onto inconsistent trails).
  // - FAST/PROP/FOCUSED/TURBO: walk=0, target=1, rephase=1 (with ShaProp, deep trails are valid).
  // - NONE/R39_M9: untouched (empty cadical_opts -> zero R=39 regression).
  if (prof.preset == SolverPreset::PLAIN || prof.preset == SolverPreset::FAST ||
      prof.preset == SolverPreset::PROP || prof.preset == SolverPreset::FOCUSED ||
      prof.preset == SolverPreset::TURBO) {
    const int keep_phase_state = (prof.preset == SolverPreset::PLAIN) ? 0 : 1;
    prof.cadical_opts = {
        {"phase", 0},
        {"target", keep_phase_state},
        {"rephase", keep_phase_state},
        {"walk", 0},
        {"inprocessing", 0},
        {"elim", 0},
        {"vivify", 0},
        {"probe", 0},
        {"subsume", 0},
        {"ternary", 0},
        {"decompose", 0},
        {"congruence", 0},
        {"chrono", 1},
    };
    if (prof.preset == SolverPreset::FOCUSED)
      prof.cadical_opts.push_back({"stabilize", 0});
    if (prof.preset != SolverPreset::PLAIN)
      prof.optional_cadical_opts = {{"extreasontier3", 8}};
  }

  return prof;
}

void apply_profile_to_prop_options(const RoundProfile &prof, const RoundCliSpec &cli,
                                   PropOptions &po, bool &plain) {
  switch (prof.preset) {
  case SolverPreset::NONE:
    break;
  case SolverPreset::PLAIN:
    if (!cli.plain_explicit) plain = true;
    break;
  case SolverPreset::FAST:
    if (!cli.bitslice_explicit) po.bitslice = false;
    if (!cli.chain_explicit) po.chain = false;
    if (!cli.ew_explicit) po.use_ew = false;
    if (!cli.r3max_xor_explicit) po.r3max_xor = true;
    if (!cli.r3max_xor_ge_explicit) po.r3max_xor_ge = false;
    if (!cli.shift_cone_explicit) po.r40_cone_prop = prof.is_shifted_fuse;
    if (!cli.forgettable_explicit) po.forgettable = true;
    if (!cli.keep_short_explicit) po.keep_short_reasons = 4;
    break;
  case SolverPreset::PROP:
  case SolverPreset::FOCUSED:
    if (!cli.bitslice_explicit) po.bitslice = false;
    if (!cli.ew_conflict_only_explicit && prof.is_shifted_fuse) po.ew_conflict_only = true;
    if (!cli.r3max_xor_explicit) po.r3max_xor = true;
    if (!cli.shift_cone_explicit) po.r40_cone_prop = prof.is_shifted_fuse;
    if (!cli.forgettable_explicit) po.forgettable = true;
    if (!cli.keep_short_explicit) po.keep_short_reasons = 4;
    break;
  case SolverPreset::TURBO:
    if (!cli.bitslice_explicit) po.bitslice = false;
    if (!cli.ew_conflict_only_explicit && prof.is_shifted_fuse) po.ew_conflict_only = true;
    if (!cli.virt_conflict_only_explicit && prof.is_shifted_fuse) po.virt_conflict_only = true;
    if (!cli.r3max_xor_explicit) po.r3max_xor = true;
    if (!cli.shift_cone_explicit) po.r40_cone_prop = prof.is_shifted_fuse;
    if (!cli.forgettable_explicit) po.forgettable = true;
    if (!cli.keep_short_explicit) po.keep_short_reasons = 4;
    break;
  case SolverPreset::R39_M9:
    po.m9_exact_2048 = true;
    po.f1_r12_dfa = true;
    po.dw27_prop = true;
    po.r18_dfa = true;
    po.m9_cb_decide = true;
    break;
  }

  if (prof.shift >= 0 && (cli.shift_override >= 0 || po.r40_cone_sh < 0))
    po.r40_cone_sh = prof.shift;
  if (cli.kick_bit_override >= 0 && cli.kick_bit_override < 32)
    po.r40_cone_b = cli.kick_bit_override;
  if (prof.phase_init == PhaseInitMode::KC2) {
    po.r40_v_init_phase = false;
    po.r40_all_flip = false;
    if (!cli.kc2_explicit && prof.preset != SolverPreset::PLAIN)
      po.kc2.mode = Kc2Mode::PHASE;
  } else {
    po.r40_v_init_phase = (prof.phase_init != PhaseInitMode::OFF);
    po.r40_all_flip = (prof.phase_init == PhaseInitMode::ALL_FLIP);
  }
  po.r40_phase_release = prof.phase_release;
}

std::string RoundProfile::summary() const {
  std::ostringstream oss;
  oss << "mode=" << round_mode_name(mode);
  if (rounds > 0) oss << " R=" << rounds;
  if (shift >= 0) oss << " sh=" << shift;
  if (kick_bit >= 0) oss << " b=" << kick_bit;
  oss << " preset=" << solver_preset_name(preset);
  oss << " phase_init=" << phase_init_name(phase_init);
  if (phase_init != PhaseInitMode::OFF) {
    if (preset == SolverPreset::PLAIN) oss << "(flip)";
    else if (phase_release < 0) oss << "(first)";
    else oss << "(" << phase_release << ")";
  }
  if (!cadical_opts.empty()) {
    oss << " cadical=[";
    bool first = true;
    for (const auto &kv : cadical_opts) {
      if (kv.first == "inprocessing" || kv.first == "phase" || kv.first == "target" ||
          kv.first == "rephase" || kv.first == "walk" || kv.first == "stabilize") {
        if (!first) oss << " ";
        oss << kv.first << "=" << kv.second;
        first = false;
      }
    }
    oss << "]";
  }
  return oss.str();
}

} // namespace shaman
