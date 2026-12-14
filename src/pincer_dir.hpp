// pincer_dir.hpp -- Multi-Directional Pincer-MITM-SAT attack front enum and CLI parser.
#pragma once
#include <cstdint>
#include <string>

namespace shaman {

enum class PincerDir : uint8_t {
  DEFAULT = 0,         // Upstream baseline (decide_order=0, ww W->A->E->T ascending)
  TOP = 1,             // Head-Down: first_step -> last_step
  BOTTOM = 2,          // Tail-Up: last_step -> first_step
  MIDDLE_OUT = 3,      // Cavity-First / Seam-Anchor: t_mid, t_mid-1, t_mid+1, ...
  PINCER_IN = 4,       // Simultaneous Dual-End Pincer inside ONE solver: lo, hi, lo+1, hi-1, ...
  ENTROPY_PINCER = 5,  // Dynamic smallest-4BP-entropy-round MRV pincer
  VERTICAL_LSB = 6,    // Bit-Slice Bottom-Up across bridge rounds: b = 0 -> 31
  WORDWISE_PINCER = 7, // ww enhanced with seam articulation priority + bidirectional tie-breaking
};

inline const char *pincer_dir_name(PincerDir d) {
  switch (d) {
  case PincerDir::DEFAULT: return "default";
  case PincerDir::TOP: return "top";
  case PincerDir::BOTTOM: return "bottom";
  case PincerDir::MIDDLE_OUT: return "middle_out";
  case PincerDir::PINCER_IN: return "pincer_in";
  case PincerDir::ENTROPY_PINCER: return "entropy_pincer";
  case PincerDir::VERTICAL_LSB: return "vertical_lsb";
  case PincerDir::WORDWISE_PINCER: return "wordwise_pincer";
  }
  return "default";
}

inline bool parse_pincer_dir(const std::string &s, PincerDir &out) {
  if (s == "default" || s == "none" || s == "0") { out = PincerDir::DEFAULT; return true; }
  if (s == "top" || s == "head" || s == "1") { out = PincerDir::TOP; return true; }
  if (s == "bottom" || s == "tail" || s == "2") { out = PincerDir::BOTTOM; return true; }
  if (s == "middle_out" || s == "middle" || s == "cavity" || s == "3") { out = PincerDir::MIDDLE_OUT; return true; }
  if (s == "pincer_in" || s == "pincer" || s == "4") { out = PincerDir::PINCER_IN; return true; }
  if (s == "entropy_pincer" || s == "entropy" || s == "5") { out = PincerDir::ENTROPY_PINCER; return true; }
  if (s == "vertical_lsb" || s == "vertical" || s == "lsb" || s == "6") { out = PincerDir::VERTICAL_LSB; return true; }
  if (s == "wordwise_pincer" || s == "ww_pincer" || s == "7") { out = PincerDir::WORDWISE_PINCER; return true; }
  return false;
}

} // namespace shaman
