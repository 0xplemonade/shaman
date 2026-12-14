// model.hpp -- DIMACS loading and the SHA-256 structure behind a CNF.
#pragma once
#include "pairtab.hpp"
#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace shaman {

struct Cnf {
  int nvars = 0;
  std::vector<int> lits;         // clauses back to back, each ending in 0
  std::vector<uint32_t> begin;   // start offset of every clause
  std::map<std::string, long> names; // "c <name> <number>" comment lines
  size_t nclauses() const { return begin.size(); }
  bool load(const std::string &path, std::string &err);
};

// One bit position in both computations: CNF variables of the value in the
// first message (f), in the second (g) and of their XOR (d).  0 = no variable.
struct PairBit { int f = 0, g = 0, d = 0; };

struct Fn3Col {
  uint8_t fn;  // Fn3
  int in[3];   // pair-bit ids (0 = constant zero)
  int out;
};

struct Adder {
  char kind;     // 'T', 'E', 'A', 'W'; 'V' for a derived (virtual) relation
  int step;
  int n;
  uint32_t hasT;
  int op[5][32]; // pair-bit ids
  int z[32], t[32], T[32];
  uint8_t neg;   // bit k set: operand k enters complemented (~x)
  bool virt;     // derived relation: its carries are not CNF variables
  int src[2];    // virtual: the real additions it is derived from
};

typedef std::array<int, 32> WordPB;

// The 32 XOR3 columns of one Sigma/sigma function (column j computes output
// bit j).  Over GF(2) they are a linear system in each computation.
struct XorSys { int col[32]; };

struct Model {
  int steps = 0;
  int first_step = 0;
  bool free_start = false;
  std::vector<PairBit> pb;   // pb[0] is the constant (0,0)
  std::vector<Fn3Col> cols;
  std::vector<Adder> adders;
  std::vector<XorSys> xsys;
  std::vector<WordPB> A, E, W; // A, E: index 0..steps+3 (A[i+4] is the state
                               // word produced by step i), W: 0..steps-1
  std::vector<int> var_pb;     // var -> 4*pb + role, -1 when not modelled
  std::vector<Mask> base;      // mask of every pair bit with nothing assigned
  int pb_one = -1;             // the constant pair (1,1), if used
  // Where every pair bit is used (CSR): entries are (id << 6 | column) for
  // adders with the top bit set, plain column index into `cols` otherwise.
  std::vector<uint32_t> use_begin, use;
  std::string describe() const;
};

static const uint32_t USE_ADDER = 0x80000000u;

// Build the model for CNFs produced by the Nejati/Nahiyan collision encoder
// (1-bit difference variant).  Uses only the comment names.
// With ae_relation, every step also gets the derived relation
//   A[i+4] + A[i] - E[i+4] - Sigma0 - Maj = 0  (mod 2^32)
// that eliminates T between E[i+4] = A[i] + T and A[i+4] = T + Sigma0 + Maj
// (the "alternative description" used by Mendel, Nad and Schlaeffer).
bool build_nejati_model(const Cnf &cnf, Model &m, std::string &err, bool ae_relation = false);

// Check that the clauses of the CNF imply every constraint of the model
// (each bit-slice relation in each computation, and d = f xor g).  This is
// what makes the propagator's reason clauses consequences of the formula.
bool verify_model(const Cnf &cnf, const Model &m, std::string &report);

} // namespace shaman
