// Shim: the two helpers wordwise_propagate.cpp takes from upstream util.hpp,
// copied verbatim (cadical-sha256 commit 7534d9e6, src/sha256/util.hpp).
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

using namespace std;

namespace SHA256 {
// Euclidean mod
inline int64_t e_mod (int64_t a, int64_t b) {
  int64_t r = a % b;
  return r >= 0 ? r : r + abs (b);
}

inline bool is_in (char x, vector<char> chars) {
  return find (chars.begin (), chars.end (), x) != chars.end ();
}
inline bool is_in (int x, vector<int> y) {
  return find (y.begin (), y.end (), x) != y.end ();
}
} // namespace SHA256
