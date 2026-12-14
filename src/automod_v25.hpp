// automod_v25.hpp -- Native zero-overhead AutoModSAT G3_M1 + G3_M3 types for shaman_v2.5.
// Strictly class-member state inside CaDiCaL::Internal (ZERO static locals) for 100% daemon safety.
#pragma once
#ifndef CADICAL_AUTOMOD_V25_HPP_INCLUDED
#define CADICAL_AUTOMOD_V25_HPP_INCLUDED

#include <cstdint>

namespace CaDiCaL {

// Compact 4-byte SHA-256 structural metadata per external CNF variable (indexed by eidx).
struct ShaVarMeta {
  int8_t step = -128;   // SHA-256 round index (-4..39), or -128 if unmapped
  uint8_t role = 0;     // 0=aux, 1=A_diff, 2=E_diff, 3=W_diff, 4=A_val, 5=E_val, 6=W_val,
                        // 7=carry_diff, 8=carry_val, 9=fn3_or_T_diff, 10=fn3_or_T_val
  uint8_t bit = 0;      // bit index 0..31 inside 32-bit SHA-256 word
  uint8_t flags = 0;    // bit0: is_diff, bit1: is_carry, bit2: is_state_ae, bit3: is_msb_zone(>=24)

  inline bool valid () const { return step != -128; }
  inline bool is_diff () const { return (flags & 1u) != 0u; }
  inline bool is_carry () const { return (flags & 2u) != 0u; }
  inline bool is_state_ae () const { return (flags & 4u) != 0u; }
  inline bool is_msb () const { return (flags & 8u) != 0u; }
};

struct AutoModV25Config {
  bool g3m1 = false;            // --automod-g3m1: Focused Global EVSIDS (no redundant VMTF!) + calm-hold + 45% partial restart
  bool sha_carry_phase = false; // --sha-carry-phase: G3_M3 shallow carry-diff-0 / deep target phase

  inline bool any_active () const { return g3m1 || sha_carry_phase; }
};

struct AutoModV25Stats {
  uint64_t restarts_total = 0;
  uint64_t restarts_forced = 0;
  uint64_t restarts_suppressed = 0;
  uint64_t partial_restarts = 0;
  uint64_t phase_overrides = 0;
};

} // namespace CaDiCaL
#endif // CADICAL_AUTOMOD_V25_HPP_INCLUDED
