// model.hpp -- DIMACS loading and the SHA-256 structure behind a CNF.
#pragma once
#include "pairtab.hpp"
#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace shaman {

struct FiberTrunkSpec {
  std::string name;
  std::array<int32_t, 32> vars{};
  uint8_t role = 0; // 0 = cut (SHAMAN_TRUNK_ROLE_CUT), 1 = free (SHAMAN_TRUNK_ROLE_FREE)
};

struct FiberTriggerSpec {
  uint32_t id = 0;
  std::vector<std::string> word_names;
};

struct FiberSpec {
  std::vector<std::pair<std::string, std::string>> meta;
  std::vector<FiberTrunkSpec> trunks;
  std::vector<FiberTriggerSpec> triggers;
  std::vector<std::string> parse_errors; // deferred until --fiber-plugin is enabled
  bool empty() const { return trunks.empty() && meta.empty() && triggers.empty(); }
};

struct Cnf {
  int nvars = 0;
  std::vector<int> lits;         // clauses back to back, each ending in 0
  std::vector<uint32_t> begin;   // start offset of every clause
  std::map<std::string, long> names; // "c <name> <number>" comment lines
  std::vector<std::string> q_lines;  // "c q_..." Quotient-model directives
  FiberSpec fiber;                   // "c fiber_*" trunk/oracle directives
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
  uint8_t is_q = 0; // added via c q_add directive
  int src[2];    // virtual: the real additions it is derived from
};

typedef std::array<int, 32> WordPB;

// The 32 XOR3 columns of one Sigma/sigma function (column j computes output
// bit j).  Over GF(2) they are a linear system in each computation.
struct XorSys { int col[32]; };

// Lean-4-certified derived signed-delta modular relation:
//   sum_{k=0}^{n-1} sign_k * Delta(op[k]) == 0  (mod 2^32)
// where sign_k = -1 if (neg >> k & 1) else +1, and Delta(w) = w_f - w_g.
//   kind '2' (--elim-e2): 2-step E-eliminated 8-word identity (steps i and i+4)
//   kind '7' (--comp7):   direct 7-word A identity (eliminating T and K)
//   kind 'D' (--dual-e2): 2-step dual-E-eliminated 10-word A identity (all +-1 coeffs, steps i and i+4)
struct DeltaRel {
  char kind = 0;
  int step = 0;
  int n = 0;
  uint16_t neg = 0;
  int op[10][32];
  int kword_pb[32]; // K word whose f == g must be implied by the CNF
  int src[4];       // source real adders (verified in verify_model)
  int nsrc = 0;
  uint8_t is_q = 0; // added via c q_delta directive
};

// Exact O(1) 6-operand derived virtual EW relation (eliminates T[i] between Eq1 & Eq2):
//   A[i] + E[i] + Sigma1(E[i+3]) + Ch(E[i+3..i+1]) + K[i] + W[i] == E[i+4]  (mod 2^32)
struct EwRel {
  int step = 0;
  int op[6][32]; // A[i], E[i], sg1[i], ch[i], K[i], W[i]
  int z[32];     // E[i+4]
  int src[2];    // src[0] = add_T, src[1] = add_E (verified in verify_model)
};

// Per-step structural indices for joint coupling (--joint-mc) and stride-2 chains (--gauss-stride2).
struct StepMeta {
  int sg0_col[32];
  int sg1_col[32];
  int ch_col[32];
  int maj_col[32];
  int s0_col[32]; // valid for step >= 16, else -1
  int s1_col[32]; // valid for step >= 16, else -1
  int add_T = -1, add_E = -1, add_A = -1, add_V = -1;
};

struct Model {
  int steps = 0;
  int first_step = 0;
  bool free_start = false;
  bool is_quotient = false;
  size_t q_pb_start = 0, q_col_start = 0, q_add_start = 0, q_delta_start = 0;
  std::vector<PairBit> pb;   // pb[0] is the constant (0,0)
  std::vector<Fn3Col> cols;
  std::vector<Adder> adders;
  std::vector<XorSys> xsys;
  std::vector<DeltaRel> deltas;
  std::vector<EwRel> ews;
  std::vector<StepMeta> step_meta;
  std::vector<WordPB> A, E, W; // A, E: index 0..steps+3 (A[i+4] is the state
                               // word produced by step i), W: 0..steps-1
  std::vector<int> var_pb;     // var -> 4*pb + role, -1 when not modelled
  std::vector<Mask> base;      // mask of every pair bit with nothing assigned
  int pb_one = -1;             // the constant pair (1,1), if used
  int pb_u = -1;               // the constant pair (1,0), if used
  int pb_n = -1;               // the constant pair (0,1), if used
  // Where every pair bit is used (CSR): entries are (id << 6 | column) for
  // adders with the top bit set, plain column index into `cols` otherwise.
  std::vector<uint32_t> use_begin, use;
  std::map<std::string, WordPB> q_words; // named quotient words (populated when is_quotient)
  std::string describe() const;
};

static const uint32_t USE_ADDER = 0x80000000u;

// Build the model for CNFs produced by the Nejati/Nahiyan collision encoder
// (1-bit difference variant).  Uses only the comment names.
// With ae_relation, every step also gets the derived relation
//   A[i+4] + A[i] - E[i+4] - Sigma0 - Maj = 0  (mod 2^32)
// that eliminates T between E[i+4] = A[i] + T and A[i+4] = T + Sigma0 + Maj
// (the "alternative description" used by Mendel, Nad and Schlaeffer).
// With elim_e2 / comp7 / dual_e2, adds the certified DeltaRel constraints.
bool build_nejati_model(const Cnf &cnf, Model &m, std::string &err, bool ae_relation = false,
                        bool elim_e2 = false, bool comp7 = false, bool ew_adder = false,
                        bool w_elim = false, bool dual_e2 = false);
bool build_quotient_model(const Cnf &cnf, Model &m, std::string &err);
int add_m9_r10_derived_deltas(Model &m);

// Check that the clauses of the CNF imply every constraint of the model
// (each bit-slice relation in each computation, and d = f xor g).  This is
// what makes the propagator's reason clauses consequences of the formula.
bool verify_model(const Cnf &cnf, const Model &m, std::string &report);

} // namespace shaman
