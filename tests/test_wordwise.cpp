// Differential test of src/wordwise.cpp against the original word-wise
// propagation of cadical-sha256 (tests/ww_ref, compiled with assertions on).
//
//   A  ww_propagate mode 1 == the original wordwise_propagate, exactly
//   B  ww_propagate mode 2 == the original with exactly its three quirks fixed
//      (a transcription below, each change marked FIX)
//   C  mode 2 is sound: every condition it derives holds in every way the
//      words can take differences that sum to the target
//   D  ww_addition == the original's per-addition step
//      (src/sha256/1_bit/wordwise_propagate.hpp:61-123), modes 1 and 2
//
// Modes 3 and 4 (opt-in; modes 1 and 2 stay as above):
//   E  ww_propagate mode 3 == the original with dead-state pruning (`pruned`
//      below: the scan stops at the first column no carry can satisfy)
//   F  ww_propagate mode 4 == the fixed transcription with the same pruning
//   G  pruning against brute force over the original's own variables: a
//      solvable sum leaves modes 3/4 equal to 1/2; otherwise nothing is derived
//      at or above the first column where no assignment can match the target;
//      modes 3/4 never derive what modes 1/2 do not
//   H  ww_addition modes 3 and 4 == the per-addition step with an open input
//      and the open output allowed (the output's u and n swapped, the target
//      not negated, the derived u and n swapped back) and pruning; random and
//      exhaustive over small windows
//   I  mode 4 is sound on additions, the opposite-side case included: every
//      condition it derives holds in every way the open bits can take
//      differences with output = sum of inputs (intermediate '?' as '-')
//
// usage: test_wordwise [scale] [seed]   (scale multiplies the case counts)
#include "../src/wordwise.hpp"
#include "ww_ref/util.hpp"
#include "ww_ref/wordwise_propagate.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace shaman;

static std::mt19937_64 rng;
static long long fails = 0, checks = 0;
#define CHECK(c, ...)                                                                                              \
  do {                                                                                                             \
    checks++;                                                                                                      \
    if (!(c)) {                                                                                                    \
      if (++fails <= 10) { printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); }                                  \
    }                                                                                                              \
  } while (0)

// Words are strings as in the original: index 0 is bit 31.
static WwWord to_ww(const std::string &s) {
  WwWord w;
  for (int b = 0; b < 32; b++) {
    const char c = s[31 - b];
    const uint32_t m = 1u << b;
    if (c == '?') w.q |= m;
    else if (c == 'x') w.x |= m;
    else if (c == 'u') w.u |= m;
    else if (c == 'n') w.n |= m;
  }
  return w;
}

static bool apply(const std::string &s, const WwDerived &d, std::string &r) {
  r = s;
  for (int b = 0; b < 32; b++) {
    const uint32_t m = 1u << b;
    const int k = !!(d.u & m) + !!(d.n & m) + !!(d.dash & m) + !!(d.x & m);
    if (k > 1) return false;
    char &c = r[31 - b];
    if (d.u & m) c = 'u';
    else if (d.n & m) c = 'n';
    else if (d.dash & m) c = '-';
    else if (d.x & m) c = 'x';
  }
  return true;
}

static std::string show(const std::vector<std::string> &v) {
  std::string r;
  for (auto &s : v) r += (r.empty() ? "" : " ") + s;
  return r;
}

// ---------------------------------------------------------------------------
// The original with its three quirks fixed: a transcription of
// wordwise_propagate, brute_force and apply_grounding (ww_ref/
// wordwise_propagate.cpp:148-433).  gen_vars, adjust_constant and
// _can_overflow are called unchanged.
// ---------------------------------------------------------------------------
namespace fixed {
using namespace std;
using namespace SHA256;
static long dead_branch = 0; // apply_grounding's second '?' branch, never taken

string brute_force(vector<string> var_cols, int64_t constant, int64_t min_gt = -1, bool can_overflow = false) {
  vector<int> order; // process_var_cols
  int64_t const_value = 0;
  for (int i = 0; i < int(var_cols.size()); i++)
    for (char var : var_cols[i])
      if (var == 'v') order.push_back(i);
      else const_value += (var == '1' ? 1 : 0) * (int64_t(1) << i);
  int vars_count = order.size();
  vector<vector<int>> solutions;
  for (int64_t i = 0; i < (int64_t(1) << vars_count); i++) {
    int64_t sum = const_value;
    vector<int> values(vars_count);
    for (int j = 0; j < vars_count; j++) {
      values[j] = i >> j & 1;
      sum += values[j] * (int64_t(1) << order[j]);
    }
    if (can_overflow) {
      sum = e_mod(sum, int64_t(1) << var_cols.size());
      if (sum != constant) continue;
    }
    if (min_gt == -1 && sum != constant) continue;
    if (min_gt != -1 && sum <= min_gt) continue;
    solutions.push_back(values);
  }
  if (solutions.empty()) return string(vars_count, 'v'); // FIX: no solution, nothing
  vector<char> pattern(vars_count);
  for (size_t i = 0; i < solutions.size(); i++) {
    auto &solution = solutions[i];
    for (int j = 0; j < vars_count; j++) {
      if (pattern[j] == 'v') continue;
      if (pattern[j] != '0' && pattern[j] != '1' && pattern[j] != 'v')
        pattern[j] = solution[j] == 1 ? '1' : '0'; // FIX: solution[j], not solution[i]
      bool matching = (pattern[j] == '1' && solution[j] == 1) || (pattern[j] == '0' && solution[j] == 0);
      if (!matching) pattern[j] = 'v';
    }
  }
  return string(pattern.begin(), pattern.end());
}

vector<string> apply_grounding(vector<string> words, vector<string> var_cols, vector<char> var_values) {
  int i = 0;
  for (auto &col : var_cols) {
    string new_col;
    for (auto &var : col)
      if (var == 'v') new_col += 'v';
    var_cols[i++] = new_col;
  }
  int cols_count = words[0].size(), var_index = 0;
  vector<string> derived_words(words);
  for (int i = cols_count - 1; i >= 0; i--) {
    auto &current_col = var_cols[i];
    auto next_col = i != 0 ? var_cols[i - 1] : "";
    int new_var_index = var_index + current_col.size();
    set<char> next_col_set, current_col_set;
    for (int j = 0; j < int(next_col.size()); j++) next_col_set.insert(var_values[j + new_var_index]);
    for (int j = 0; j < int(current_col.size()); j++) current_col_set.insert(var_values[j + var_index]);
    for (int j = 0; j < int(words.size()); j++) {
      char gc = words[j][i];
      if (gc == 'x' && next_col_set.size() == 1) {
        char value = *next_col_set.begin();
        if (value == 'v') continue;
        derived_words[j][i] = value == '1' ? 'u' : 'n';
      } else if (gc == '?') {
        if (current_col_set.size() == 1) {
          char value = *current_col_set.begin();
          if (value == 'v') continue;
          derived_words[j][i] = value == '1' ? '-' : 'x'; // FIX: 'x', not 'n'
        } else if (next_col_set.size() == 1) {
          dead_branch++;
          char value = *current_col_set.begin();
          if (value == 'v') continue;
          derived_words[j][i] = 'u';
        }
      }
    }
    var_index = new_var_index;
  }
  return derived_words;
}

vector<string> wordwise_propagate(vector<string> words, int64_t constant) {
  auto count_vars = [](const vector<string> &cols) {
    int n = 0;
    for (auto &col : cols)
      for (auto &c : col) n += c == 'v';
    return n;
  };
  int n = words[0].size(), m = words.size();
  bool all_grounded = true;
  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++)
      if (!is_in(words[i][j], {'n', 'u', '1', '0', '-'})) all_grounded = false;
  if (all_grounded) return words;
  auto var_cols = gen_vars(words);
  int vars_count = count_vars(var_cols);
  for (int i = 0; i < m; i++) constant = adjust_constant(words[i], constant);
  struct Island {
    vector<string> cols;
    vector<uint8_t> bits;
  } stash;
  vector<Island> islands;
  vector<int> overflow_indices;
  for (int i = n - 1; i >= 0; i--) {
    if (stash.cols.size() == 0 && var_cols[i].size() == 0) continue;
    uint8_t bit = constant >> (n - i - 1) & 1;
    stash.bits.push_back(bit);
    stash.cols.push_back(var_cols[i]);
    if (count_vars(stash.cols) > 10) break;
    bool can_overflow = _can_overflow(stash.cols, stash.bits);
    bool island_ends = !can_overflow;
    if (i == 0) {
      island_ends = true;
      if (can_overflow) overflow_indices.push_back(islands.size());
    }
    if (island_ends) {
      islands.push_back(stash);
      stash.bits = {};
      stash.cols = {};
    }
  }
  vector<char> var_values;
  int island_index = 0;
  for (Island &island : islands) {
    int64_t sum = 0;
    for (int i = 0; i < int(island.bits.size()); i++) sum += island.bits[i] * (int64_t(1) << i);
    string propagation = is_in(island_index, overflow_indices) ? brute_force(island.cols, sum, -1, true)
                                                              : brute_force(island.cols, sum);
    int local_index = 0;
    for (auto &col : island.cols)
      for (auto &var : col)
        if (var == 'v') var_values.push_back(propagation[local_index++]);
    island_index++;
  }
  for (int i = int(var_values.size()); i < vars_count; i++) var_values.push_back('v');
  return apply_grounding(words, var_cols, var_values);
}
} // namespace fixed

// ---------------------------------------------------------------------------
// Modes 3 (quirks = true: the original's brute_force and apply_grounding) and
// 4 (the fixed ones above), with dead-state pruning.  The original's linear
// scan, changed in two places marked PRUNE: a column outside every island
// whose target bit is 1 (no variable, constant or carry can make it) and an
// island without solutions stop the scan; that island and every column above
// derive nothing.  Islands that ended below are solved as before.
// ---------------------------------------------------------------------------
namespace pruned {
using namespace std;
using namespace SHA256;

// brute_force's acceptance test: does some assignment of the island's
// variables reach `constant`?
static bool solvable(const vector<string> &var_cols, int64_t constant, bool can_overflow) {
  vector<int> order;
  int64_t const_value = 0;
  for (int i = 0; i < int(var_cols.size()); i++)
    for (char var : var_cols[i])
      if (var == 'v') order.push_back(i);
      else const_value += (var == '1' ? 1 : 0) * (int64_t(1) << i);
  const int n = (int) order.size();
  for (int64_t a = 0; a < (int64_t(1) << n); a++) {
    int64_t sum = const_value;
    for (int j = 0; j < n; j++) sum += (a >> j & 1) * (int64_t(1) << order[j]);
    if (can_overflow) sum = e_mod(sum, int64_t(1) << var_cols.size());
    if (sum == constant) return true;
  }
  return false;
}

vector<string> wordwise_propagate(vector<string> words, int64_t constant, bool quirks) {
  auto count_vars = [](const vector<string> &cols) {
    int n = 0;
    for (auto &col : cols)
      for (auto &c : col) n += c == 'v';
    return n;
  };
  int n = words[0].size(), m = words.size();
  bool all_grounded = true;
  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++)
      if (!is_in(words[i][j], {'n', 'u', '1', '0', '-'})) all_grounded = false;
  if (all_grounded) return words;
  auto var_cols = gen_vars(words);
  int vars_count = count_vars(var_cols);
  for (int i = 0; i < m; i++) constant = adjust_constant(words[i], constant);
  struct Island {
    vector<string> cols;
    vector<uint8_t> bits;
  } stash;
  vector<Island> islands;
  vector<int> overflow_indices;
  for (int i = n - 1; i >= 0; i--) {
    const uint8_t bit = constant >> (n - i - 1) & 1;
    if (stash.cols.size() == 0 && var_cols[i].size() == 0) {
      if (bit) break; // PRUNE: nothing can make this bit
      continue;
    }
    stash.bits.push_back(bit);
    stash.cols.push_back(var_cols[i]);
    if (count_vars(stash.cols) > 10) break;
    bool can_overflow = _can_overflow(stash.cols, stash.bits);
    bool island_ends = !can_overflow;
    if (i == 0) {
      island_ends = true;
      if (can_overflow) overflow_indices.push_back(islands.size());
    }
    if (island_ends) {
      islands.push_back(stash);
      stash.bits = {};
      stash.cols = {};
    }
  }
  vector<char> var_values;
  int island_index = 0;
  for (Island &island : islands) {
    int64_t sum = 0;
    for (int i = 0; i < int(island.bits.size()); i++) sum += island.bits[i] * (int64_t(1) << i);
    const bool ovf = is_in(island_index, overflow_indices);
    if (!solvable(island.cols, sum, ovf)) break; // PRUNE: no solution, nothing from here up
    string propagation;
    if (quirks) propagation = ovf ? SHA256::brute_force(island.cols, sum, -1, true) : SHA256::brute_force(island.cols, sum);
    else propagation = ovf ? fixed::brute_force(island.cols, sum, -1, true) : fixed::brute_force(island.cols, sum);
    int local_index = 0;
    for (auto &col : island.cols)
      for (auto &var : col)
        if (var == 'v') var_values.push_back(propagation[local_index++]);
    island_index++;
  }
  for (int i = int(var_values.size()); i < vars_count; i++) var_values.push_back('v');
  return quirks ? SHA256::apply_grounding(words, var_cols, var_values) : fixed::apply_grounding(words, var_cols, var_values);
}
} // namespace pruned

// The word whose modular difference is the negation of w's: 'u' and 'n'
// trade places ('x' and '?' are symmetric).
static void swap_un(std::string &s) {
  for (char &c : s) c = c == 'u' ? 'n' : c == 'n' ? 'u' : c;
}

// ---------------------------------------------------------------------------
// Random words
// ---------------------------------------------------------------------------
static const char ALPHA[] = "?-x01un";

static std::string rnd_word() {
  std::string s(32, '-');
  const int style = (int) (rng() % 5);
  const unsigned p = 1 + (unsigned) (rng() % 60); // percent of open bits
  for (int b = 0; b < 32; b++) {
    char &c = s[31 - b];
    const unsigned r = (unsigned) (rng() % 100);
    switch (style) {
    case 0: c = ALPHA[rng() % 7]; break; // anything
    case 1: c = r < p ? (rng() & 1 ? '?' : 'x') : "-01un"[rng() % 5]; break;
    case 2: c = r < p ? '?' : "-01"[rng() % 3]; break; // sparse differences
    case 3: c = r < p ? 'x' : "-01un"[rng() % 5]; break;
    default: c = r < 50 ? '?' : ALPHA[rng() % 7]; break; // dense '?'
    }
  }
  if (style == 4 && rng() % 2) { // a run of '?'
    int lo = (int) (rng() % 32), len = 1 + (int) (rng() % 16);
    for (int b = lo; b < 32 && b < lo + len; b++) s[31 - b] = '?';
  }
  return s;
}

// A difference the word can take: every '?' becomes -, u or n, every 'x' u or n.
static uint32_t realise(const std::string &s) {
  uint32_t d = 0;
  for (int b = 0; b < 32; b++) {
    char c = s[31 - b];
    if (c == '?') c = "-un"[rng() % 3];
    if (c == 'x') c = rng() & 1 ? 'u' : 'n';
    if (c == 'u') d += 1u << b;
    if (c == 'n') d -= 1u << b;
  }
  return d;
}

// A target the words' differences sum to: usually one they can reach.
static uint32_t rnd_target(const std::vector<std::string> &w) {
  uint32_t t = 0;
  for (auto &s : w) t += realise(s);
  switch (rng() % 4) {
  case 0: return (uint32_t) rng();
  case 1: return t + (1u << (rng() % 32)) * (rng() & 1 ? 1u : ~0u);
  default: return t;
  }
}

// The original passes targets in (-2^32, 2^32); both signs of one residue.
static int64_t as_original(uint32_t t) { return rng() & 1 ? (int64_t) t : (int64_t) t - (int64_t(1) << 32); }

// ---------------------------------------------------------------------------
static void compare_propagate(const std::vector<std::string> &w, uint32_t t, int mode, double &ns) {
  const int64_t ct = as_original(t);
  const std::vector<std::string> want = mode == 1   ? SHA256::wordwise_propagate(w, ct)
                                        : mode == 2 ? fixed::wordwise_propagate(w, ct)
                                                    : pruned::wordwise_propagate(w, ct, mode == 3);
  WwWord ww[2];
  WwDerived d[2];
  for (size_t i = 0; i < w.size(); i++) ww[i] = to_ww(w[i]);
  auto t0 = std::chrono::steady_clock::now();
  ww_propagate(ww, (int) w.size(), t, mode, d);
  ns += std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
  std::vector<std::string> got(w.size());
  bool ok = true;
  for (size_t i = 0; i < w.size(); i++) ok = apply(w[i], d[i], got[i]) && ok;
  CHECK(ok && got == want, "mode %d words %s target %08x: got %s want %s", mode, show(w).c_str(), t,
        show(got).c_str(), show(want).c_str());
}

// C: enumerate every way the open bits can take their differences.
static long long sound_checks = 0, sound_derived = 0;
static void check_sound(const std::vector<std::string> &w, uint32_t t, int mode = 2) {
  WwWord ww[2];
  WwDerived d[2];
  for (size_t i = 0; i < w.size(); i++) ww[i] = to_ww(w[i]);
  ww_propagate(ww, (int) w.size(), t, mode, d);
  struct Open { int word, bit; bool q; };
  std::vector<Open> open;
  uint32_t base = 0;
  for (size_t i = 0; i < w.size(); i++)
    for (int b = 0; b < 32; b++) {
      const char c = w[i][31 - b];
      if (c == '?' || c == 'x') open.push_back({(int) i, b, c == '?'});
      if (c == 'u') base += 1u << b;
      if (c == 'n') base -= 1u << b;
    }
  std::vector<int> digit(open.size(), 0); // '?': 0 -, 1 u, 2 n; 'x': 0 u, 1 n
  // per open bit: which conditions occur among the solutions
  std::vector<int> seen(open.size(), 0); // bit 0 '-', 1 'u', 2 'n'
  long sols = 0;
  for (;;) {
    uint32_t s = base;
    for (size_t k = 0; k < open.size(); k++) {
      const int v = open[k].q ? digit[k] : digit[k] + 1;
      if (v == 1) s += 1u << open[k].bit;
      if (v == 2) s -= 1u << open[k].bit;
    }
    if (s == t) {
      sols++;
      for (size_t k = 0; k < open.size(); k++) seen[k] |= 1 << (open[k].q ? digit[k] : digit[k] + 1);
    }
    size_t k = 0;
    for (; k < open.size(); k++) {
      if (++digit[k] < (open[k].q ? 3 : 2)) break;
      digit[k] = 0;
    }
    if (k == open.size()) break;
  }
  if (!sols) return; // nothing to contradict
  for (size_t k = 0; k < open.size(); k++) {
    const uint32_t m = 1u << open[k].bit;
    const WwDerived &o = d[open[k].word];
    int allowed = 7;
    if (o.u & m) allowed = 2;
    else if (o.n & m) allowed = 4;
    else if (o.dash & m) allowed = 1;
    else if (o.x & m) allowed = 6;
    if (allowed != 7) sound_derived++;
    sound_checks++;
    CHECK(!(seen[k] & ~allowed), "unsound: mode %d words %s target %08x bit %d of word %d", mode, show(w).c_str(), t,
          open[k].bit, open[k].word);
  }
}

// ---------------------------------------------------------------------------
// D: the original's per-addition step on strings (1_bit/wordwise_propagate.hpp
// lines 61-123), with the original or the fixed propagation.
// H: modes 3 and 4 also take an open input with the open output.  Then
// output - input = -sum, i.e. input + (-output) = sum: the output's u and n
// are swapped, the target is sum itself, and the output's derived u and n are
// swapped back.  Their propagation is the pruned one.
// ---------------------------------------------------------------------------
static bool ref_addition(const std::vector<std::string> &words, const std::string &mask, int mode,
                         std::vector<int> &underived, std::vector<std::string> &chars,
                         std::vector<std::string> &propagated) {
  const int input_size = (int) mask.size() - 1;
  chars.clear();
  for (int i = 0; i < input_size; i++) {
    std::string s = words[i];
    if (mask[i] == '.')
      for (char &c : s) c = c == '?' ? '-' : c;
    chars.push_back(s);
  }
  chars.push_back(words[input_size]);
  bool input_unknown = false, output_unknown = false;
  std::vector<std::string> underived_words;
  std::vector<int64_t> diffs;
  for (int i = 0; i <= input_size; i++) {
    const int64_t d = SHA256::_word_diff(chars[i]);
    const bool is_output = i == input_size;
    if (d == -1) {
      underived.push_back(i);
      underived_words.push_back(chars[i]);
      (is_output ? output_unknown : input_unknown) = true;
    } else
      diffs.push_back(is_output ? d : -d);
  }
  const bool inout = input_unknown && output_unknown;
  if (inout && mode < 3) return false;
  if (underived.empty() || underived.size() > 2) return false;
  int64_t sum = 0;
  for (int64_t d : diffs) sum += d;
  sum = SHA256::e_mod(sum, int64_t(1) << 32);
  const int64_t c = output_unknown && !inout ? -sum : sum;
  if (inout) swap_un(underived_words[1]);
  propagated = mode == 1   ? SHA256::wordwise_propagate(underived_words, c)
               : mode == 2 ? fixed::wordwise_propagate(underived_words, c)
                           : pruned::wordwise_propagate(underived_words, c, mode == 3);
  if (inout) swap_un(propagated[1]);
  return true;
}

// Words of an addition: either from a real pair of computations, with some
// conditions forgotten, or at random.
static void rnd_addition(int nin, std::vector<std::string> &w) {
  w.assign(nin + 1, std::string(32, '-'));
  if (rng() % 4 == 0) {
    for (auto &s : w) s = rnd_word();
    return;
  }
  uint32_t f[6], g[6], sf = 0, sg = 0;
  for (int k = 0; k < nin; k++) {
    f[k] = (uint32_t) rng();
    uint32_t flip = 0; // sparse differences
    const int nflip = rng() % 3 ? (int) (rng() % 4) : (int) (rng() % 32);
    for (int i = 0; i < nflip; i++) flip |= 1u << (rng() % 32);
    g[k] = f[k] ^ flip;
    sf += f[k];
    sg += g[k];
  }
  f[nin] = sf;
  g[nin] = sg;
  for (int k = 0; k <= nin; k++) {
    const int level = rng() % 2 ? 0 : 1 + (int) (rng() % 3);
    const unsigned p = 1 + (unsigned) (rng() % 50);
    for (int b = 0; b < 32; b++) {
      const int x = f[k] >> b & 1, y = g[k] >> b & 1;
      char c = x == y ? (x ? '1' : '0') : (x ? 'u' : 'n');
      if (level && (unsigned) (rng() % 100) < p) {
        if (level == 1) c = x == y ? '-' : 'x';
        else if (level == 2) c = '?';
        else c = rng() % 2 ? '?' : (x == y ? '-' : 'x');
      }
      w[k][31 - b] = c;
    }
  }
}

static long long add_derived = 0, add_skipped = 0, add_inout = 0;
static void compare_addition_words(const std::vector<std::string> &w, const std::string &mask, int mode, double &ns) {
  const int nin = (int) mask.size() - 1;
  std::vector<std::string> chars, prop;
  std::vector<int> und;
  const bool ref = ref_addition(w, mask, mode, und, chars, prop);
  WwWord ww[6];
  unsigned plus = 0;
  for (int k = 0; k <= nin; k++) {
    ww[k] = to_ww(w[k]);
    if (mask[k] == '+') plus |= 1u << k;
  }
  int idx[2];
  WwDerived d[2];
  auto t0 = std::chrono::steady_clock::now();
  const int nd = ww_addition(ww, nin, plus, mode, idx, d);
  ns += std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
  if (!ref) {
    add_skipped++;
    CHECK(nd == 0, "addition %s mode %d: derived %d words, the original skips (%s)", mask.c_str(), mode, nd,
          show(w).c_str());
    return;
  }
  add_derived++;
  if (und.size() == 2 && und[1] == nin && und[0] < nin) add_inout++;
  bool ok = nd == (int) und.size();
  std::vector<std::string> got;
  for (int i = 0; ok && i < nd; i++) {
    std::string r;
    ok = idx[i] == und[i] && apply(chars[und[i]], d[i], r);
    got.push_back(r);
  }
  CHECK(ok && got == prop, "addition %s mode %d words %s: got %s want %s", mask.c_str(), mode, show(w).c_str(),
        show(got).c_str(), show(prop).c_str());
}

static void compare_addition(const std::string &mask, int mode, double &ns) {
  std::vector<std::string> w;
  rnd_addition((int) mask.size() - 1, w);
  compare_addition_words(w, mask, mode, ns);
}

// ---------------------------------------------------------------------------
// G: pruning against brute force over the original's own variables
// (gen_vars, adjust_constant).  Variables of a column are interchangeable, so
// it enumerates how many of each column are 1.  best = the largest k such
// that some assignment matches the target in its k lowest bits; 32 means the
// sum has a solution, otherwise column `best` is the first one no assignment
// can satisfy.
// ---------------------------------------------------------------------------
static long long g_cases = 0, g_solvable = 0, g_dead = 0, g_pruned = 0;
static bool subset(const WwDerived &a, const WwDerived &b) {
  return !(a.u & ~b.u) && !(a.n & ~b.n) && !(a.dash & ~b.dash) && !(a.x & ~b.x);
}
static bool same(const WwDerived &a, const WwDerived &b) {
  return a.u == b.u && a.n == b.n && a.dash == b.dash && a.x == b.x;
}
// Highest variable column a derived condition rests on: an 'x' bit reads its
// variable one column up, a '?' bit its low one.
static int top_column(const WwWord &w, const WwDerived &d) {
  const uint32_t der = d.u | d.n | d.dash | d.x;
  int top = -1;
  for (uint32_t m = der; m; m &= m - 1) {
    const int b = __builtin_ctz(m);
    const int c = (w.x >> b & 1) ? b + 1 : b;
    if (c > top) top = c;
  }
  return top;
}
static void check_pruning(const std::vector<std::string> &w, uint32_t t) {
  const std::vector<std::string> var_cols = SHA256::gen_vars(w);
  int64_t c = (int64_t) t;
  for (auto &s : w) c = SHA256::adjust_constant(s, c);
  const uint32_t K = (uint32_t) c;
  int nv[32] = {}, nk[32] = {};
  for (int i = 0; i < 32; i++)
    for (char ch : var_cols[i]) (ch == 'v' ? nv : nk)[31 - i]++;
  double combos = 1;
  for (int b = 0; b < 32; b++) combos *= nv[b] + 1;
  if (combos > 300000) return;
  int a[32] = {}, best = -1;
  for (;;) {
    uint32_t V = 0;
    for (int b = 0; b < 32; b++) V += (uint32_t) (a[b] + nk[b]) << b;
    const int m = V == K ? 32 : __builtin_ctz(V ^ K);
    if (m > best) best = m;
    int b = 0;
    for (; b < 32; b++) {
      if (++a[b] <= nv[b]) break;
      a[b] = 0;
    }
    if (b == 32 || best == 32) break;
  }
  WwWord ww[2];
  WwDerived d[5][2];
  for (size_t i = 0; i < w.size(); i++) ww[i] = to_ww(w[i]);
  for (int mode = 1; mode <= 4; mode++) ww_propagate(ww, (int) w.size(), t, mode, d[mode]);
  g_cases++;
  bool differ = false;
  for (size_t i = 0; i < w.size(); i++) {
    for (int mode = 3; mode <= 4; mode++) {
      CHECK(subset(d[mode][i], d[mode - 2][i]), "mode %d derives what mode %d does not: words %s target %08x", mode,
            mode - 2, show(w).c_str(), t);
      if (!same(d[mode][i], d[mode - 2][i])) differ = true;
      if (best == 32)
        CHECK(same(d[mode][i], d[mode - 2][i]), "mode %d differs from mode %d on a solvable sum: words %s target %08x",
              mode, mode - 2, show(w).c_str(), t);
      else
        CHECK(top_column(ww[i], d[mode][i]) < best,
              "mode %d derives at column %d, the first column without a solution is %d: words %s target %08x", mode,
              top_column(ww[i], d[mode][i]), best, show(w).c_str(), t);
    }
  }
  if (best == 32) g_solvable++;
  else g_dead++;
  if (differ) g_pruned++;
}

// ---------------------------------------------------------------------------
// I: soundness on additions.  The words as the addition step reads them
// (intermediate inputs: '?' is '-'); every open bit takes each difference it
// can; the assignments with output = sum of inputs (mod 2^32) are the
// solutions, and every derived condition must hold in all of them.
// ---------------------------------------------------------------------------
static long long sa_cases = 0, sa_solved = 0, sa_bits = 0, sa_derived = 0;
static void check_sound_addition(const std::vector<std::string> &w, const std::string &mask, int mode) {
  const int nin = (int) mask.size() - 1;
  WwWord ww[6];
  unsigned plus = 0;
  for (int k = 0; k <= nin; k++) {
    ww[k] = to_ww(w[k]);
    if (mask[k] == '+') plus |= 1u << k;
  }
  int idx[2];
  WwDerived d[2];
  const int nd = ww_addition(ww, nin, plus, mode, idx, d);
  if (!nd) return;
  struct Open { int word, bit; bool q; };
  std::vector<Open> open;
  uint32_t base = 0; // known part of output - inputs
  for (int k = 0; k <= nin; k++) {
    std::string s = w[k];
    if (k < nin && mask[k] == '.')
      for (char &ch : s) ch = ch == '?' ? '-' : ch;
    const uint32_t sign = k == nin ? 1u : ~0u;
    for (int b = 0; b < 32; b++) {
      const char ch = s[31 - b];
      if (ch == '?' || ch == 'x') open.push_back({k, b, ch == '?'});
      if (ch == 'u') base += sign << b;
      if (ch == 'n') base -= sign << b;
    }
  }
  if (open.size() > 12) return;
  sa_cases++;
  std::vector<int> digit(open.size(), 0), seen(open.size(), 0);
  long sols = 0;
  for (;;) {
    uint32_t s = base;
    for (size_t k = 0; k < open.size(); k++) {
      const int v = open[k].q ? digit[k] : digit[k] + 1; // 0 '-', 1 'u', 2 'n'
      const uint32_t sign = open[k].word == nin ? 1u : ~0u;
      if (v == 1) s += sign << open[k].bit;
      if (v == 2) s -= sign << open[k].bit;
    }
    if (s == 0) {
      sols++;
      for (size_t k = 0; k < open.size(); k++) seen[k] |= 1 << (open[k].q ? digit[k] : digit[k] + 1);
    }
    size_t k = 0;
    for (; k < open.size(); k++) {
      if (++digit[k] < (open[k].q ? 3 : 2)) break;
      digit[k] = 0;
    }
    if (k == open.size()) break;
  }
  if (!sols) return;
  sa_solved++;
  for (size_t k = 0; k < open.size(); k++) {
    int which = -1;
    for (int i = 0; i < nd; i++)
      if (idx[i] == open[k].word) which = i;
    CHECK(which >= 0, "mode %d: open word %d of %s %s is not among the derived words", mode, open[k].word, mask.c_str(),
          show(w).c_str());
    if (which < 0) continue;
    const uint32_t m = 1u << open[k].bit;
    const WwDerived &o = d[which];
    int allowed = 7;
    if (o.u & m) allowed = 2;
    else if (o.n & m) allowed = 4;
    else if (o.dash & m) allowed = 1;
    else if (o.x & m) allowed = 6;
    if (allowed != 7) sa_derived++;
    sa_bits++;
    CHECK(!(seen[k] & ~allowed), "unsound addition: mode %d %s words %s bit %d of word %d", mode, mask.c_str(),
          show(w).c_str(), open[k].bit, open[k].word);
  }
}

// An addition from a real pair of computations whose words are all known
// except one input and the output, which forget some of their conditions.
static void rnd_inout_addition(const std::string &mask, std::vector<std::string> &w, int max_open) {
  const int nin = (int) mask.size() - 1;
  w.assign(nin + 1, std::string(32, '-'));
  uint32_t f[6], g[6], sf = 0, sg = 0;
  for (int k = 0; k < nin; k++) {
    f[k] = (uint32_t) rng();
    uint32_t flip = 0;
    const int nflip = rng() % 3 ? (int) (rng() % 4) : (int) (rng() % 32);
    for (int i = 0; i < nflip; i++) flip |= 1u << (rng() % 32);
    g[k] = f[k] ^ flip;
    sf += f[k];
    sg += g[k];
  }
  f[nin] = sf;
  g[nin] = sg;
  for (int k = 0; k <= nin; k++)
    for (int b = 0; b < 32; b++) {
      const int x = f[k] >> b & 1, y = g[k] >> b & 1;
      w[k][31 - b] = x == y ? (x ? '1' : '0') : (x ? 'u' : 'n');
    }
  // the open input: mostly a state or message word
  std::vector<int> plus_in, any_in;
  for (int k = 0; k < nin; k++) {
    any_in.push_back(k);
    if (mask[k] == '+') plus_in.push_back(k);
  }
  const std::vector<int> &from = !plus_in.empty() && rng() % 4 ? plus_in : any_in;
  const int in = from[rng() % from.size()];
  int left = max_open;
  for (int k : {in, nin}) {
    const int nopen = 1 + (int) (rng() % (max_open / 2));
    for (int i = 0; i < nopen && left > 0; i++, left--) {
      const int b = (int) (rng() % 32);
      char &c = w[k][31 - b];
      const bool diff = c == 'u' || c == 'n';
      if (c == '?' || c == 'x') continue;
      // still true of the real pair: '?' anywhere, 'x' where it differs; an
      // intermediate input reads '?' as '-', so only an 'x' opens it
      if (k < nin && mask[k] == '.') {
        if (diff) c = 'x';
      } else
        c = diff && rng() % 2 ? 'x' : '?';
    }
  }
}

// Words with few open bits (test C's generator), so that every way the open
// bits can take differences can be enumerated.
static void rnd_sparse(std::vector<std::string> &w) {
  w.assign(1 + rng() % 2, std::string(32, '-'));
  int budget = 1 + (int) (rng() % 6); // open bits, at most 10 with the run below
  for (auto &s : w)
    for (int b = 0; b < 32; b++) s[31 - b] = "-01un"[rng() % 5];
  while (budget-- > 0) w[rng() % w.size()][rng() % 32] = rng() % 2 ? '?' : 'x';
  if (rng() % 3 == 0) { // a run, so islands carry
    int i = (int) (rng() % w.size()), lo = (int) (rng() % 29);
    for (int b = lo; b < lo + 4; b++) w[i][31 - b] = '?';
  }
}

// Every assignment of the conditions -, x, u, n, ? to `nw` words in bits
// p..p+width-1 (other bits '-'), for each position p, with the targets
// j * 2^p (|j| <= span) and two off the grid: one bit below the window and
// one two bits above it.  Calls fn(words, target).
template <class Fn> static long exhaustive_windows(int nw, int width, const std::vector<int> &pos, int span, Fn fn) {
  static const char C[] = "-xun?";
  long total = 1, cases = 0;
  for (int i = 0; i < nw * width; i++) total *= 5;
  for (int p : pos)
    for (long code = 0; code < total; code++) {
      std::vector<std::string> w(nw, std::string(32, '-'));
      long c = code;
      for (int k = 0; k < nw; k++)
        for (int i = 0; i < width; i++, c /= 5) w[k][31 - (p + i)] = C[c % 5];
      std::vector<uint32_t> targets;
      for (int j = -span; j <= span; j++) targets.push_back((uint32_t) ((int64_t) j * (int64_t(1) << p)));
      targets.push_back(1u << ((p + 31) % 32));
      targets.push_back(1u << ((p + width + 2) % 32));
      for (uint32_t t : targets) {
        fn(w, t);
        cases++;
      }
    }
  return cases;
}

// The E addition A + T = E ("+.+") with A and E as given and T known, its
// difference chosen so that A - E = t, i.e. dT = -t.
static std::vector<std::string> e_addition(const std::string &A, const std::string &E, uint32_t t) {
  std::string T(32, '-');
  const uint32_t dT = 0u - t;
  for (int b = 0; b < 32; b++)
    if (dT >> b & 1) T[31 - b] = 'u';
  return {A, T, E};
}

// ---------------------------------------------------------------------------
// J: hypothesis-aware pruning on words.  `hyp` marks columns where an
// intermediate input's '?' was read as '-'; its true difference e in
// {-1, 0, +1} there moves the target by e 2^column.  Whenever the scan proves
// the sum dead, every condition derived with `hyp` must hold in every solution
// of the true system (the words' open bits and every e free).  Tail pruning
// alone (no `hyp`) need not: J counts how often it keeps a derivation that
// some true solution contradicts.  Both: `hyp` only removes islands, and only
// when the sum dies.
// ---------------------------------------------------------------------------
static long long j_cases = 0, j_dead = 0, j_cut = 0, j_solved = 0, j_bits = 0, j_tail_bad = 0;
static void check_hyp(const std::vector<std::string> &w, uint32_t t, uint32_t hyp, int mode) {
  WwWord ww[2];
  WwDerived dh[2], dt[2];
  for (size_t i = 0; i < w.size(); i++) ww[i] = to_ww(w[i]);
  const int dead_h = ww_propagate(ww, (int) w.size(), t, mode, dh, hyp);
  const int dead_t = ww_propagate(ww, (int) w.size(), t, mode, dt);
  j_cases++;
  CHECK(dead_h == dead_t, "mode %d: hyp %08x moves the dead column from %d to %d: words %s target %08x", mode, hyp,
        dead_t, dead_h, show(w).c_str(), t);
  bool cut = false;
  for (size_t i = 0; i < w.size(); i++) {
    CHECK(subset(dh[i], dt[i]), "mode %d: hyp %08x derives what tail pruning does not: words %s target %08x", mode,
          hyp, show(w).c_str(), t);
    cut |= !same(dh[i], dt[i]);
  }
  if (dead_t < 0) {
    CHECK(!cut, "mode %d: hyp %08x changes a sum that does not die: words %s target %08x", mode, hyp,
          show(w).c_str(), t);
    return;
  }
  j_dead++;
  j_cut += cut;
  if (mode != 4) return; // mode 3's '?' -> 'n' is unsound by design (test E)
  struct Open { int word, bit; bool q; };
  std::vector<Open> open;
  uint32_t base = 0;
  double combos = 1;
  for (size_t i = 0; i < w.size(); i++)
    for (int b = 0; b < 32; b++) {
      const char c = w[i][31 - b];
      if (c == '?' || c == 'x') open.push_back({(int) i, b, c == '?'});
      if (c == '?') combos *= 3;
      if (c == 'x') combos *= 2;
      if (c == 'u') base += 1u << b;
      if (c == 'n') base -= 1u << b;
    }
  std::vector<int> hcol;
  for (uint32_t m = hyp; m; m &= m - 1) hcol.push_back(__builtin_ctz(m)), combos *= 3;
  if (combos > 200000) return;
  std::vector<int> digit(open.size() + hcol.size(), 0), seen(open.size(), 0);
  long sols = 0;
  for (;;) {
    uint32_t s = base;
    for (size_t k = 0; k < open.size(); k++) {
      const int v = open[k].q ? digit[k] : digit[k] + 1; // 0 '-', 1 'u', 2 'n'
      if (v == 1) s += 1u << open[k].bit;
      if (v == 2) s -= 1u << open[k].bit;
    }
    for (size_t h = 0; h < hcol.size(); h++) { // the true difference of the '?' read as '-'
      const int e = digit[open.size() + h];
      if (e == 1) s += 1u << hcol[h];
      if (e == 2) s -= 1u << hcol[h];
    }
    if (s == t) {
      sols++;
      for (size_t k = 0; k < open.size(); k++) seen[k] |= 1 << (open[k].q ? digit[k] : digit[k] + 1);
    }
    size_t k = 0;
    for (; k < digit.size(); k++) {
      if (++digit[k] < (k < open.size() && !open[k].q ? 2 : 3)) break;
      digit[k] = 0;
    }
    if (k == digit.size()) break;
  }
  if (!sols) return; // the words contradict each other: nothing to hold
  j_solved++;
  auto allowed = [](const WwDerived &o, uint32_t m) {
    return o.u & m ? 2 : o.n & m ? 4 : o.dash & m ? 1 : o.x & m ? 6 : 7;
  };
  bool tail_bad = false;
  for (size_t k = 0; k < open.size(); k++) {
    const uint32_t m = 1u << open[k].bit;
    j_bits++;
    CHECK(!(seen[k] & ~allowed(dh[open[k].word], m)),
          "mode 4: hyp %08x keeps a condition a true solution contradicts: words %s target %08x bit %d of word %d",
          hyp, show(w).c_str(), t, open[k].bit, open[k].word);
    tail_bad |= (seen[k] & ~allowed(dt[open[k].word], m)) != 0;
  }
  j_tail_bad += tail_bad;
}

// Hypothesis columns for J: 1 to 3 at random, half of them at or below the
// words' lowest open bit, where they cut the most.
static uint32_t rnd_hyp(const std::vector<std::string> &w) {
  uint32_t open = 0;
  for (auto &s : w) open |= to_ww(s).q | to_ww(s).x;
  const int low = open ? __builtin_ctz(open) : 0;
  uint32_t h = 0;
  for (int n = 1 + (int) (rng() % 3); n > 0; n--) h |= 1u << (rng() % 2 ? rng() % (low + 1) : rng() % 32);
  return h;
}

// K: hypothesis-aware pruning on additions from a real pair of computations
// (f, g per word; the output's are the inputs' sums).  One or two state or
// message words show '?' or 'x' at a few bits, and the intermediate inputs
// show '?' at a few bits: some where the pair differs (reading them as '-'
// is then wrong), some where it does not.  Whenever the scan proves the sum
// dead, no condition derived with prune_hyp may contradict the real pair (a
// solution of the true system); K counts the dead sums where tail pruning
// alone keeps one that does.
static void rnd_hyp_addition(const std::string &mask, std::vector<std::string> &w, uint32_t *f, uint32_t *g) {
  const int nin = (int) mask.size() - 1;
  w.assign(nin + 1, std::string(32, '-'));
  uint32_t sf = 0, sg = 0;
  for (int k = 0; k < nin; k++) {
    f[k] = (uint32_t) rng();
    uint32_t flip = 0;
    const int nflip = rng() % 3 ? (int) (rng() % 4) : (int) (rng() % 32);
    for (int i = 0; i < nflip; i++) flip |= 1u << (rng() % 32);
    g[k] = f[k] ^ flip;
    sf += f[k];
    sg += g[k];
  }
  f[nin] = sf;
  g[nin] = sg;
  for (int k = 0; k <= nin; k++)
    for (int b = 0; b < 32; b++) {
      const int x = f[k] >> b & 1, y = g[k] >> b & 1;
      w[k][31 - b] = x == y ? (x ? '1' : '0') : (x ? 'u' : 'n');
    }
  std::vector<int> pw;
  for (int k = 0; k <= nin; k++)
    if (mask[k] == '+') pw.push_back(k);
  std::shuffle(pw.begin(), pw.end(), rng);
  const size_t nopen = 1 + rng() % std::min<size_t>(2, pw.size());
  for (size_t i = 0; i < nopen; i++)
    for (int n = 1 + (int) (rng() % 5); n > 0; n--) {
      const int b = (int) (rng() % 32);
      char &c = w[pw[i]][31 - b];
      c = (c == 'u' || c == 'n') && rng() % 2 ? 'x' : '?';
    }
  for (int k = 0; k < nin; k++) {
    if (mask[k] != '.') continue;
    const uint32_t diff = f[k] ^ g[k];
    for (int n = (int) (rng() % 4); n > 0; n--) {
      int b = (int) (rng() % 32);
      if (diff && rng() % 2) { // a bit where the pair differs: the '-' read there is wrong
        uint32_t m = diff;
        for (int j = (int) (rng() % __builtin_popcount(diff)); j > 0; j--) m &= m - 1;
        b = __builtin_ctz(m);
      }
      w[k][31 - b] = '?';
    }
  }
}

static long long k_cases = 0, k_dead = 0, k_cut = 0, k_bits = 0, k_tail_bad = 0;
static void check_hyp_addition(const std::vector<std::string> &w, const uint32_t *f, const uint32_t *g,
                               const std::string &mask, int mode) {
  const int nin = (int) mask.size() - 1;
  WwWord ww[6];
  unsigned plus = 0;
  for (int k = 0; k <= nin; k++) {
    ww[k] = to_ww(w[k]);
    if (mask[k] == '+') plus |= 1u << k;
  }
  int it[2], ih[2];
  WwDerived dt[2], dh[2];
  bool dead_t = false, dead_h = false;
  const int nt = ww_addition(ww, nin, plus, mode, it, dt, false, &dead_t);
  const int nh = ww_addition(ww, nin, plus, mode, ih, dh, true, &dead_h);
  k_cases++;
  CHECK(nt == nh && dead_t == dead_h && (nt < 1 || it[0] == ih[0]) && (nt < 2 || it[1] == ih[1]),
        "mode %d: prune_hyp changes which words are derived: %s %s", mode, mask.c_str(), show(w).c_str());
  if (nt != nh || !nt) return;
  bool cut = false;
  for (int i = 0; i < nt; i++) {
    CHECK(subset(dh[i], dt[i]), "mode %d: prune_hyp derives what tail pruning does not: %s %s", mode, mask.c_str(),
          show(w).c_str());
    cut |= !same(dh[i], dt[i]);
  }
  if (!dead_t) {
    CHECK(!cut, "mode %d: prune_hyp changes a sum that does not die: %s %s", mode, mask.c_str(), show(w).c_str());
    return;
  }
  k_dead++;
  k_cut += cut;
  if (mode != 4) return;
  // bits whose derived condition the real pair contradicts
  auto wrong = [&](const WwDerived &o, int k) {
    const uint32_t du = f[k] & ~g[k], dn = ~f[k] & g[k], eq = ~(f[k] ^ g[k]);
    return (o.u & ~du) | (o.n & ~dn) | (o.dash & ~eq) | (o.x & eq);
  };
  bool tail_bad = false;
  for (int i = 0; i < nt; i++) {
    k_bits += __builtin_popcount(dh[i].u | dh[i].n | dh[i].dash | dh[i].x);
    CHECK(!wrong(dh[i], ih[i]), "mode 4: prune_hyp keeps a condition the real pair contradicts: %s %s", mask.c_str(),
          show(w).c_str());
    tail_bad |= wrong(dt[i], it[i]) != 0;
  }
  k_tail_bad += tail_bad;
}

int main(int argc, char **argv) {
  const double scale = argc > 1 ? atof(argv[1]) : 1.0;
  rng.seed(argc > 2 ? strtoull(argv[2], nullptr, 10) : 20241128);
  const long nA = (long) (300000 * scale), nB = (long) (100000 * scale), nC = (long) (20000 * scale),
             nD = (long) (100000 * scale);
  auto now = [] { return std::chrono::steady_clock::now(); };
  auto secs = [&](std::chrono::steady_clock::time_point t) { return std::chrono::duration<double>(now() - t).count(); };

  auto t0 = now();
  double ns = 0;
  long long f0 = fails;
  for (long it = 0; it < nA; it++) {
    std::vector<std::string> w(1 + rng() % 2);
    for (auto &s : w) s = rnd_word();
    compare_propagate(w, rnd_target(w), 1, ns);
  }
  printf("A  mode 1 vs original:          %ld cases, %lld failures, %.0f ns per call (%.1f s)\n", nA, fails - f0,
         ns / nA, secs(t0));

  t0 = now(); ns = 0; f0 = fails;
  for (long it = 0; it < nB; it++) {
    std::vector<std::string> w(1 + rng() % 2);
    for (auto &s : w) s = rnd_word();
    compare_propagate(w, rnd_target(w), 2, ns);
  }
  printf("B  mode 2 vs original, fixed:   %ld cases, %lld failures, %.0f ns per call (%.1f s); "
         "second '?' branch of apply_grounding taken %ld times\n",
         nB, fails - f0, ns / nB, secs(t0), fixed::dead_branch);

  t0 = now(); f0 = fails;
  for (long it = 0; it < nC; it++) {
    std::vector<std::string> w;
    rnd_sparse(w);
    check_sound(w, rnd_target(w));
  }
  printf("C  mode 2 soundness:            %ld cases, %lld bits checked, %lld derived, %lld failures (%.1f s)\n", nC,
         sound_checks, sound_derived, fails - f0, secs(t0));

  static const char *MASKS[4] = {".+.++", "...+", "+.+", "+...+."}; // W, A, E, T
  for (int mode = 1; mode <= 2; mode++) {
    t0 = now(); ns = 0; f0 = fails; add_derived = add_skipped = 0;
    for (long it = 0; it < nD; it++) compare_addition(MASKS[it % 4], mode, ns);
    printf("D  additions, mode %d:           %ld cases (%lld derived, %lld skipped), %lld failures, %.0f ns per "
           "call (%.1f s)\n",
           mode, nD, add_derived, add_skipped, fails - f0, ns / nD, secs(t0));
  }

  // ---- modes 3 and 4 ------------------------------------------------------
  const long nE = (long) (100000 * scale), nG = (long) (20000 * scale), nH = (long) (50000 * scale),
             nI = (long) (20000 * scale);
  for (int mode = 3; mode <= 4; mode++) {
    t0 = now(); ns = 0; f0 = fails;
    for (long it = 0; it < nE; it++) {
      std::vector<std::string> w(1 + rng() % 2);
      for (auto &s : w) s = rnd_word();
      compare_propagate(w, rnd_target(w), mode, ns);
    }
    printf("%s  mode %d vs original, %s %ld cases, %lld failures, %.0f ns per call (%.1f s)\n",
           mode == 3 ? "E" : "F", mode, mode == 3 ? "pruned:       " : "fixed, pruned:", nE, fails - f0, ns / nE,
           secs(t0));
  }

  t0 = now(); f0 = fails;
  for (long it = 0; it < nG; it++) {
    std::vector<std::string> w;
    rnd_sparse(w);
    check_pruning(w, rnd_target(w));
  }
  long ex = exhaustive_windows(1, 4, {0, 13, 28}, 12, check_pruning);
  ex += exhaustive_windows(2, 3, {0, 29}, 6, check_pruning);
  printf("G  pruning vs brute force:      %ld random + %ld exhaustive cases (%lld checked: %lld solvable, %lld "
         "without a solution, %lld changed by pruning), %lld failures (%.1f s)\n",
         nG, ex, g_cases, g_solvable, g_dead, g_pruned, fails - f0, secs(t0));

  static const char *EMASK = "+.+";
  for (int mode = 3; mode <= 4; mode++) {
    t0 = now(); ns = 0; f0 = fails; add_derived = add_skipped = add_inout = 0;
    for (long it = 0; it < nH; it++) compare_addition(MASKS[it % 4], mode, ns);
    for (long it = 0; it < nH; it++) {
      std::vector<std::string> w;
      rnd_inout_addition(MASKS[it % 4], w, 2 + (int) (rng() % 12));
      compare_addition_words(w, MASKS[it % 4], mode, ns);
    }
    const long exh = exhaustive_windows(2, 2, {0, 14, 30}, 8, [&](const std::vector<std::string> &w, uint32_t t) {
      compare_addition_words(e_addition(w[0], w[1], t), EMASK, mode, ns);
    });
    printf("H  additions, mode %d:           %ld random + %ld exhaustive cases (%lld derived, %lld of them an open "
           "input with the open output; %lld skipped), %lld failures (%.1f s)\n",
           mode, 2 * nH, exh, add_derived, add_inout, add_skipped, fails - f0, secs(t0));
  }

  t0 = now(); f0 = fails;
  const long long sc0 = sound_checks;
  for (long it = 0; it < nI; it++) {
    std::vector<std::string> w;
    rnd_sparse(w);
    check_sound(w, rnd_target(w), 4);
  }
  for (long it = 0; it < nI; it++) {
    std::vector<std::string> w;
    rnd_inout_addition(MASKS[it % 4], w, 2 + (int) (rng() % 9));
    check_sound_addition(w, MASKS[it % 4], 4);
  }
  for (long it = 0; it < nI; it++) {
    std::vector<std::string> w;
    rnd_addition((int) strlen(MASKS[it % 4]) - 1, w);
    check_sound_addition(w, MASKS[it % 4], 4);
  }
  const long exi = exhaustive_windows(2, 2, {0, 14, 30}, 8, [&](const std::vector<std::string> &w, uint32_t t) {
    check_sound_addition(e_addition(w[0], w[1], t), EMASK, 4);
  });
  printf("I  mode 4 soundness:            %ld words, %lld bits checked; %ld + %ld random and %ld exhaustive "
         "additions (%lld enumerated, %lld with solutions, %lld bits checked, %lld derived), %lld failures (%.1f s)\n",
         nI, sound_checks - sc0, nI, nI, exi, sa_cases, sa_solved, sa_bits, sa_derived, fails - f0, secs(t0));

  // ---- hypothesis-aware pruning (--ww-prune-hyp) ----------------------------
  const long nJ = (long) (40000 * scale), nK = (long) (100000 * scale);
  for (int mode = 3; mode <= 4; mode++) {
    t0 = now(); f0 = fails;
    j_cases = j_dead = j_cut = j_solved = j_bits = j_tail_bad = 0;
    for (long it = 0; it < nJ; it++) {
      std::vector<std::string> w;
      rnd_sparse(w);
      check_hyp(w, rnd_target(w), rnd_hyp(w), mode);
    }
    // every word of '-', 'x', 'u', 'n', '?' in bits p..p+2, the targets j 2^p
    // (|j| <= 6) and two off the grid, and every set of at most two
    // hypothesis columns in p-2..p+3
    long exj = 0;
    static const char C[] = "-xun?";
    for (int p : {0, 13, 29})
      for (int code = 0; code < 125; code++) {
        std::vector<std::string> w(1, std::string(32, '-'));
        for (int i = 0, c = code; i < 3; i++, c /= 5) w[0][31 - (p + i)] = C[c % 5];
        std::vector<uint32_t> targets;
        for (int j = -6; j <= 6; j++) targets.push_back((uint32_t) ((int64_t) j * (int64_t(1) << p)));
        targets.push_back(1u << ((p + 31) % 32));
        targets.push_back(1u << ((p + 5) % 32));
        std::vector<int> cols;
        for (int c = p - 2; c <= p + 3; c++)
          if (c >= 0 && c < 32) cols.push_back(c);
        for (uint32_t t : targets)
          for (size_t a = 0; a < cols.size(); a++)
            for (size_t b = a; b < cols.size(); b++) {
              check_hyp(w, t, (1u << cols[a]) | (1u << cols[b]), mode);
              exj++;
            }
      }
    printf("J  hyp pruning, words, mode %d: %ld random + %ld exhaustive cases (%lld dead, %lld cut; %lld with true "
           "solutions, %lld bits checked against all of them), %lld failures; tail pruning alone kept a derivation "
           "a true solution contradicts in %lld (%.1f s)\n",
           mode, nJ, exj, j_dead, j_cut, j_solved, j_bits, fails - f0, j_tail_bad, secs(t0));
    CHECK(j_dead > 0 && j_cut > 0, "J, mode %d: no dead sum or no cut (%lld, %lld)", mode, j_dead, j_cut);
  }
  for (int mode = 3; mode <= 4; mode++) {
    t0 = now(); f0 = fails;
    k_cases = k_dead = k_cut = k_bits = k_tail_bad = 0;
    for (long it = 0; it < nK; it++) {
      std::vector<std::string> w;
      uint32_t f[6], g[6];
      rnd_hyp_addition(MASKS[it % 4], w, f, g);
      check_hyp_addition(w, f, g, MASKS[it % 4], mode);
    }
    printf("K  hyp pruning, real pairs, mode %d: %ld additions (%lld dead, %lld cut, %lld conditions kept), %lld "
           "failures; tail pruning alone contradicted the real pair in %lld of the dead ones (%.1f s)\n",
           mode, nK, k_dead, k_cut, k_bits, fails - f0, k_tail_bad, secs(t0));
    CHECK(k_dead > 0 && k_cut > 0, "K, mode %d: no dead sum or no cut (%lld, %lld)", mode, k_dead, k_cut);
  }

  printf("%lld checks, %lld failures\n", checks, fails);
  return fails ? 1 : 0;
}
