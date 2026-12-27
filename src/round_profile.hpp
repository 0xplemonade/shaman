// round_profile.hpp -- Parameterized round-mode & solver-preset configuration.
#pragma once
#include "model.hpp"
#include "shaprop.hpp"
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace shaman {

enum class RoundMode : uint8_t {
  AUTO = 0,
  R39,      // 39-round Quotient-11R (M9 / F1 / DW27 / R18)
  R40,      // 40-round FUSE / R3_MAX_0G (sh = 0)
  R41,      // 41-round FUSE / R3_MAX_0G (sh = 1)
  R42,      // 42-round FUSE / R3_MAX_0G (sh = 2)
  SFS,      // Arbitrary shifted R >= 40 FUSE/SFS (sh = R - 40)
  GENERIC   // Standard Nejati / non-shifted SHA-256
};

enum class SolverPreset : uint8_t {
  NONE = 0, // Legacy shaman defaults
  PLAIN,    // Kissat --plain --phase=0 parity CaDiCaL (no ShaProp)
  FAST,     // Kissat-parity CaDiCaL + low-overhead props (deltas + 2WL q_xor + cone/dual; no bitslice/chain/ew)
  PROP,     // Kissat-parity CaDiCaL + algebraic props (no-bitslice + q_ae + q_ew + deltas + q_xor + cone/dual)
  FOCUSED,  // Same as PROP + stabilize=0
  TURBO,    // V5-L1: PROP + virt_conflict_only + extreasontier3=8 + carry-free v=0 default
  R39_M9    // R=39 Quotient-11R bundle
};

enum class PhaseInitMode : uint8_t {
  OFF = 0,
  PROTECT_X,
  ALL_FLIP,
  KC2
};

struct RoundMeta {
  bool has_meta_line = false;
  int rounds = -1;
  int shift = -1;
  int prefix_p = -1;
  int kick_bit = -1;
  bool has_dk = false, has_ndk = false, has_r1_s17 = false;
  uint32_t dk = 0, ndk = 0;
  int r1_s17 = 0;
  int k_front = -1;
};

struct RoundCliSpec {
  RoundMode mode = RoundMode::AUTO;
  SolverPreset preset = SolverPreset::NONE;
  bool preset_explicit = false;
  int rounds_override = -1;
  int shift_override = -1;
  int kick_bit_override = -1;
  // Explicit-override tracking so CLI flags ALWAYS beat presets:
  bool plain_explicit = false;
  bool bitslice_explicit = false;
  bool chain_explicit = false;
  bool ew_explicit = false;
  bool ew_conflict_only_explicit = false;
  bool virt_conflict_only_explicit = false;
  bool r3max_xor_explicit = false;
  bool r3max_xor_ge_explicit = false;
  bool shift_cone_explicit = false;
  bool dual_closure_explicit = false;
  bool keep_short_explicit = false;
  bool forgettable_explicit = false;
  bool phase_init_explicit = false;
  bool phase_release_explicit = false;
  bool kc2_explicit = false;
  PhaseInitMode phase_init = PhaseInitMode::OFF;
  int phase_release = -1; // -1 = per-var first-assign; 0 = off; >0 = confl limit
};

struct RoundProfile {
  RoundMode mode = RoundMode::GENERIC;
  SolverPreset preset = SolverPreset::NONE;
  int rounds = 0;
  int shift = -1;
  int kick_bit = -1;
  bool is_shifted_fuse = false;
  bool is_r39_quotient = false;
  PhaseInitMode phase_init = PhaseInitMode::OFF;
  int phase_release = -1;
  std::vector<std::pair<std::string, int>> cadical_opts;
  std::vector<std::pair<std::string, int>> optional_cadical_opts;
  std::string summary() const;
};

bool parse_round_mode(const std::string &s, RoundMode &out);
bool parse_sha_mode(const std::string &s, RoundCliSpec &cli, std::string &err);
bool parse_solver_preset(const std::string &s, SolverPreset &out);
bool parse_phase_init_mode(const std::string &s, PhaseInitMode &out);
const char *round_mode_name(RoundMode m);
const char *solver_preset_name(SolverPreset p);
const char *phase_init_name(PhaseInitMode m);

RoundMeta extract_round_meta(const Cnf &cnf);
RoundProfile resolve_round_profile(const RoundCliSpec &cli, const Cnf &cnf, const Model *model);
void apply_profile_to_prop_options(const RoundProfile &prof, const RoundCliSpec &cli,
                                   PropOptions &po, bool &plain);

} // namespace shaman
