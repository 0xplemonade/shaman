// Stand-in for CaDiCaL's cadical.hpp in tests that drive the propagator
// without a solver (tests/test_ww_prop.cpp).  It declares only what
// src/shaprop.* and src/main.cpp use, with the signatures of CaDiCaL 3.1.0's
// IPASIR-UP interface; every Solver method is a no-op, except that the
// "conflicts" statistic reads `stub_conflicts`, which a test sets.  It lets
// the propagator be compiled and called directly; it is not a solver.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace CaDiCaL {

class ExternalPropagator {
public:
  bool is_lazy = false;
  bool are_reasons_forgettable = false;
  virtual ~ExternalPropagator() {}
  virtual void notify_assignment(const std::vector<int> &lits) = 0;
  virtual void notify_new_decision_level() = 0;
  virtual void notify_backtrack(size_t new_level) = 0;
  virtual bool cb_check_found_model(const std::vector<int> &model) = 0;
  virtual int cb_decide() { return 0; }
  virtual int cb_propagate() { return 0; }
  virtual int cb_add_reason_clause_lit(int propagated_lit) {
    (void) propagated_lit;
    return 0;
  }
  virtual bool cb_has_external_clause(bool &is_forgettable) = 0;
  virtual int cb_add_external_clause_lit() = 0;
};

class Terminator {
public:
  virtual ~Terminator() {}
  virtual bool terminate() = 0;
};

struct Tracer {
  virtual ~Tracer() {}
};

struct InternalTracer : public Tracer {
  virtual void add_derived_clause(uint64_t, bool, const std::vector<int> &, const std::vector<uint64_t> &) {}
  virtual void conclude_unsat(int, const std::vector<uint64_t> &) {}
};

class Solver {
public:
  void connect_external_propagator(ExternalPropagator *) {}
  void disconnect_external_propagator() {}
  void add_observed_var(int) {}
  void connect_terminator(Terminator *) {}
  void disconnect_terminator() {}
  void connect_proof_tracer(InternalTracer *, bool, bool = false) {}
  bool disconnect_proof_tracer(Tracer *) { return true; }
  void force_backtrack(int) {}
  bool set(const char *, int) { return true; }
  bool limit(const char *, int) { return true; }
  void resize(int) {}
  void add(int) {}
  void phase(int) {}
  void unphase(int) {}
  void assume(int) {}
  int solve() { return 0; }
  int propagate() { return 0; }
  void implied(std::vector<int> &lits) { lits.clear(); }
  int fixed(int) const { return 0; }
  int val(int lit) { return -lit; }
  bool failed(int) { return false; }
  void statistics() {}
  int64_t stub_conflicts = 0; // what CaDiCaL counts when unit propagation finds a conflict
  int64_t get_statistic_value(const char *name) const { return std::strcmp(name, "conflicts") ? 0 : stub_conflicts; }
  static const char *version() { return "stub"; }
};

} // namespace CaDiCaL
