// wordwise.hpp -- the word-wise decision engine of cadical-sha256 (Alamgir,
// Nejati and Bright 2024, src/sha256/wordwise_propagate.cpp and
// src/sha256/1_bit/wordwise_propagate.hpp), on fixed-size bit masks.
//
// It is a decision heuristic only.  An addition whose words have one or two
// unknown modular differences, all on the same side, fixes the sum of those
// differences; the engine derives conditions that sum would force and the
// propagator decides on them.  Intermediate input words read '?' as '-',
// which is unsound, so nothing here may ever be propagated.
//
// Pure functions of masks: no CNF variables, no trail, no CaDiCaL, which is
// what makes it testable against the original (tests/test_wordwise.cpp).
#pragma once
#include <cstdint>

namespace shaman {

// The 1-bit generalized conditions of one 32-bit word, bit b = word bit b:
// '?' (q), 'x', 'u' and 'n'.  All other bits are '-', '0' or '1'; they carry
// no difference and behave alike here.
struct WwWord { uint32_t q = 0, x = 0, u = 0, n = 0; };

// Bits whose condition the engine refines, by the condition they get.
struct WwDerived { uint32_t u = 0, n = 0, dash = 0, x = 0; };

// The modular differences of the nw (1 or 2) words sum to `target` (mod
// 2^32).  As in the original, an 'x' bit b is -2^b + 2^(b+1) v and a '?' bit
// -2^b + 2^b v + 2^(b+1) v' with free 0/1 variables; the columns are split,
// from the LSB, into islands that cannot carry out (at most 10 variables;
// later columns stay open), and every island is solved exactly.
//   mode 1: as published, with three quirks: a '?' whose low variable is 0
//           becomes 'n' (not 'x'); a variable counts as forced only when its
//           value equals that of the island's first variable in the first
//           solution; an island without solutions reads as all variables 0.
//   mode 2: the quirks fixed ('x'; every forced variable; nothing).
//   mode 3: mode 1 with dead-state pruning: the scan stops at the first
//           column that no carry into it can satisfy -- the last column of an
//           island without solutions, or a column outside every island whose
//           target bit is 1 -- and that island and every column above derive
//           nothing.  Islands that ended below are solved as in mode 1, so
//           its third quirk never applies.  The sum has no solution then: the
//           hypotheses behind it (an intermediate '?' read as '-') are wrong
//           somewhere, and derivations above that point rest on them.
//   mode 4: mode 2 with the same pruning.
// Modes 3 and 4 derive a subset of what modes 1 and 2 derive, the same when
// the sum has a solution.
//
// `hyp` (modes 3 and 4; 0: none) marks the columns where an intermediate
// input's '?' was read as '-'.  Its true difference there may be -1, 0 or +1,
// which moves the target by a multiple of 2^column and leaves every lower
// column as it is.  So when the scan proves the sum dead at column D, one of
// those columns at or below D is wrong (or the words already contradict
// each other), and only islands that end below the lowest of them keep their
// derivations: those hold whatever the '?' are.  Without `hyp`, islands
// that end below D keep theirs (tail pruning).
// Returns D, or -1: the sum has a solution, the scan stopped at the
// 10-variable bound, or mode 1 or 2 (no pruning).
int ww_propagate(const WwWord *w, int nw, uint32_t target, int mode, WwDerived *out, uint32_t hyp = 0);

// One addition in cadical-sha256's operand order: words[0..nin-1] are the
// inputs, words[nin] the output.  Bit k of `plus` marks a state or message
// word (A, E or W); the other inputs are intermediate words (sigma, Sigma,
// Ch, Maj, K, and T as an input), whose '?' bits are read as '-'.  Returns
// how many words were derived (0: the addition is skipped) and puts their
// positions in idx, ascending; out[i] belongs to words[idx[i]].
// Modes 1 and 2 skip an addition with an open input and the open output, as
// the original does.  Modes 3 and 4 take it: input - output is then known, so
// the output enters with its 'u' and 'n' swapped (the word of the negated
// difference), and its derived 'u' and 'n' are swapped back.
// `prune_hyp` (modes 3 and 4): pass the intermediate inputs' '?' columns to
// ww_propagate as `hyp`.  `dead`, if given: whether the scan proved the sum
// dead (modes 3 and 4).
int ww_addition(const WwWord *words, int nin, unsigned plus, int mode, int idx[2], WwDerived out[2],
                bool prune_hyp = false, bool *dead = nullptr);

// Upgraded word-wise decision engine (--ww-v2):
//  - Lifts the legacy 10-variable island cap (exact 32-bit uint32_t carry-set DP)
//  - Lean-4-certified bit-31 'x' exact signed-delta (+2^31 == -2^31 mod 2^32)
//  - Extends beyond nopen > 2 (supports nopen = 1..6 open words)
//  - Sound hyp prefix derivation when a sum with intermediate '?' is proved dead
int ww_propagate_v2(const WwWord *w, int nw, uint32_t target, WwDerived *out, uint32_t hyp = 0);
int ww_addition_v2(const WwWord *words, int nin, unsigned plus, int idx[6], WwDerived out[6],
                   bool *dead = nullptr);

} // namespace shaman
