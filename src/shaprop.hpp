// shaprop.hpp -- exact SHA-256 pair-domain propagator for CaDiCaL (IPASIR-UP).
#pragma once
#include "cadical.hpp"
#include "model.hpp"
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace shaman {

struct PropOptions {
  bool propagate = true; // false: observe the variables but never propagate
  bool bitslice = true;  // XOR3 / Ch / Maj bit slices
  bool chain = true;     // whole additions (carry-state dynamic programme)
  bool gauss = false;    // Gaussian elimination on each Sigma/sigma XOR system
  bool selfcheck = false; // compare the incremental state with a recomputation
  bool minimize = true;  // minimise reason clauses
  bool forgettable = false; // may CaDiCaL delete reason clauses again?
  int chain_window = 31; // widest window a chain reason may use (31 = all)
  // Decisions made by the propagator before CaDiCaL's own heuristic:
  //   0 none, 1 XOR differences of the state and message words (the
  //   characteristic), 2 every XOR-difference variable.
  int decide = 0;
  // Order of the candidates: 0 Mendel (W from the last step down, then A,
  // then E; MSB first), 1 by step ascending, 2 by step descending.
  int decide_order = 0;
  bool decide_saving = true; // reuse the last value of a candidate
  // Word-wise decisions of cadical-sha256 (wordwise.hpp), asked before the
  // decisions above: 0 off, 1 as published, 2 with its three quirks fixed.
  // Opt-in variants (1 and 2 stay exactly as they are):
  //   3: 1 with dead-state pruning, an open input with the open output, and
  //      the refined bit's d decided first for a 'u' or 'n' too, as the
  //      original does (its port in mode 1 decides g, then f);
  //   4: 2 with the same pruning and additions, marking an addition only when
  //      one of its words changes as the engine reads it ('-', '0' and '1'
  //      are alike) and never on its carries, which the engine does not read.
  int ww = 0;
  bool ww_bt_clear = false;  // modes 3 and 4 only: forget every mark on backtrack
  bool ww_msb_first = false; // modes 3 and 4 only: refined bits from the MSB down
  bool ww_rearm = false;     // modes 3 and 4 only, not with ww_bt_clear: decide as a scan of all additions would
  // modes 3 and 4 only: a dead sum also drops the islands that an
  // intermediate input's '?' read as '-' may have misled (wordwise.hpp, hyp)
  bool ww_prune_hyp = false;
  // --char-profile: at every conflict, count how much of the open state
  // characteristic is fixed (CharProfile).  It reads the trail and CaDiCaL's
  // conflict counter and returns nothing to the solver: the search is the
  // same with it and without it.
  bool char_profile = false;
  // With char_profile: a state characteristic to compare with, as literals
  // (per bit its difference variable and, where the difference is 1, the
  // first message's bit).  Meant for the characteristic the run ends in.
  std::vector<int> char_reference;
  uint64_t char_window = 1u << 20; // conflicts per window of the profile's history
  // With char_profile: the sampled conflicts, numbered from 0 in the order
  // they are sampled and ascending here, at which to keep what the propagator
  // had been told (CharProfile::dumps).
  std::vector<uint64_t> char_dump_at;
};

// --char-profile.  The state characteristic is, per bit of every A and E
// word, its XOR difference and, where that is 1, its sign.  A bit is fixed
// when its difference is assigned and, for a difference, f or g is too.  The
// open bits are those not fixed at the first decision; the open words those
// with a bit whose difference is open then.
//
// A conflict is sampled at the first backtrack after CaDiCaL counted one (unit
// propagation found it) or after this propagator returned a literal that was
// already false (it found it).  "At the conflict" is what the propagator had
// been told by then; assignments of the conflicting level that CaDiCaL had
// not notified yet are missing.  "After the backjump" is the state once the
// backtracks of that conflict are done.
//
// Against the reference: a bit is wrong if its difference, or the sign of its
// difference, is assigned and is not the reference's.  The good prefix of a
// conflict is the open bits that were fixed before the oldest wrong bit
// became wrong.  A conflict with no wrong bit counts in the last bucket, as
// if all open bits were good; with a wrong bit the prefix is never all.
struct CharProfile {
  enum { B = 17 }; // sixteenths of the open bits fixed; 16: all of them
  std::vector<std::string> words; // the open words, "A11"
  int open_bits = 0, xor_open_bits = 0;
  bool reference = false;       // a reference was given
  int ref_missing = 0;          // open bits whose difference the reference does not give
  int ref_root_conflicts = 0;   // bits fixed at the first decision against the reference
  uint64_t conflicts = 0;       // conflicts sampled
  uint64_t clashes = 0;         // of them, found by this propagator
  uint64_t continued = 0;       // further backtracks of a sampled conflict
  uint64_t other_backtracks = 0; // backtracks after no conflict (restarts and the like)
  uint64_t fixed_at[B] = {}, fixed_below[B] = {}, fixed_after[B] = {}, xor_at[B] = {};
  uint64_t joint_after[B][B] = {}; // [at the conflict][after the backjump]
  std::vector<uint64_t> words_at, words_after, words_xor_at; // by open words fully fixed
  uint64_t on_path = 0;         // conflicts with no wrong bit
  uint64_t wrong[8] = {};       // wrong bits: 0, 1, 2-3, 4-7, 8-15, 16-31, 32-63, 64 and more
  uint64_t good_prefix[B] = {};
  uint64_t joint_good[B][B] = {}; // [at the conflict][good prefix]
  struct Window { uint64_t n = 0, on_path = 0, fixed_at[B] = {}, good_prefix[B] = {}; };
  uint64_t window = 0;          // conflicts per window (opt.char_window)
  std::vector<Window> windows;  // the run in order
  // The open bits in the profile's order: the word ("A11"), the bit, the
  // variables of its difference and of the two messages' bits, and whether
  // its difference was open at the first decision (not only its sign).
  struct Bit { std::string word; int bit, d, f, g; bool xor_open; };
  std::vector<Bit> bits;
  // What the propagator had been told at one sampled conflict
  // (opt.char_dump_at): its trail in order, as literals; per literal the
  // first of the unbroken row of sampled conflicts at which that variable had
  // this value (it stood at every sampled conflict from `since` to this
  // one, whatever happened to it in between); and the trail's length when
  // each decision level began.  The counts are the profile's of this conflict.
  struct Dump {
    uint64_t conflict = 0;        // its number among the sampled conflicts
    int64_t solver_conflicts = 0; // CaDiCaL's count then
    int fixed = 0, below = 0, xor_fixed = 0, words = 0, words_xor = 0, wrong = 0, good = 0;
    std::vector<int> trail;
    std::vector<uint64_t> since;
    std::vector<uint32_t> lim;
  };
  std::vector<Dump> dumps;
};

// A source of clauses that follow from the formula, for example the clauses
// other searches learn.  next() fills `clause` and returns true, or returns
// false if it has none for now.
struct ClauseSource {
  virtual ~ClauseSource() {}
  virtual bool next(std::vector<int> &clause) = 0;
};

struct PropStats {
  uint64_t notified = 0, backtracks = 0, cb_propagate_calls = 0;
  uint64_t fn3_evals = 0, col_evals = 0, chain_evals = 0, chain_fwd_steps = 0, chain_bwd_steps = 0;
  uint64_t props_fn3 = 0, props_col = 0, props_chain = 0, props_virtual = 0;
  uint64_t confl_fn3 = 0, confl_col = 0, confl_chain = 0, confl_virtual = 0;
  uint64_t reasons = 0, reason_lits = 0, reason_lits_before = 0;
  uint64_t reason_window_cols = 0, reason_chain = 0;
  uint64_t explain_filter_calls = 0;
  uint64_t ticks_propagate = 0, ticks_explain = 0, ticks_notify = 0;
  uint64_t decisions = 0;
  uint64_t bwd_redundant = 0;
  uint64_t gauss_runs = 0, gauss_implied = 0, gauss_confl = 0, gauss_col_implied = 0;
  uint64_t ww_calls = 0, ww_visits = 0, ww_derived = 0, ww_decisions = 0, ticks_ww = 0;
  uint64_t ww_dead = 0; // modes 3 and 4: visits whose sum the scan proved dead
  uint64_t imported = 0, import_skipped = 0; // clauses taken from `import`, and those left out
};

class ShaProp : public CaDiCaL::ExternalPropagator {
public:
  ShaProp(CaDiCaL::Solver *solver, const Model &model, const PropOptions &opt);
  ~ShaProp() override;

  void notify_assignment(const std::vector<int> &lits) override;
  void notify_new_decision_level() override;
  void notify_backtrack(size_t new_level) override;
  bool cb_check_found_model(const std::vector<int> &) override { return true; }
  int cb_decide() override;
  // Initial decision phase of variable v (+v true, -v false); default false.
  void set_decide_phase(int lit);
  int cb_propagate() override;
  int cb_add_reason_clause_lit(int propagated_lit) override;
  // Clauses of `import` go to the solver one at a time, at decision level 0
  // only (after a restart, say), and only if the propagator observes every
  // variable of the clause, which CaDiCaL requires of an external clause.
  bool cb_has_external_clause(bool &is_forgettable) override;
  int cb_add_external_clause_lit() override;
  ClauseSource *import = nullptr;
  bool import_forgettable = false; // may CaDiCaL delete an imported clause again?

  PropStats stats;
  // When set, every reason clause handed to the solver is also appended here
  // (0-terminated), so it can be audited against the original formula.
  std::vector<int> *audit = nullptr;
  // The profile of opt.char_profile so far (a conflict whose backtracks are
  // not over yet is counted as it stands).
  const CharProfile &char_profile();

private:
  enum { RD_NONE = 0, RD_FN3 = 1, RD_ADD = 2, RD_STORED = 3, RD_GAUSS = 4 };
  // RD_GAUSS: id = XOR system, col = role, aux = the equations summed
  struct Desc { uint8_t type = RD_NONE, lo = 0, hi = 0, col = 0; uint32_t id = 0, aux = 0; };
  struct Pending { int lit; Desc d; };
  struct Cand { int var; uint32_t stamp; uint8_t role; uint8_t slot; bool keep; };

  CaDiCaL::Solver *solver;
  const Model &M;
  PropOptions opt;

  std::vector<int8_t> val;
  std::vector<uint32_t> stamp;
  std::vector<int> trail_buf;
  uint32_t trail_sz = 0;
  std::vector<uint32_t> lim;
  // Pair-bit mask and 6-bit assigned-role state (2 bits per role: 0=unassigned, 1=false, 2=true).
  std::vector<Mask> mask;
  std::vector<uint8_t> pb_bits;
  std::vector<int> dcand;     // decision candidates in order
  size_t dnext = 0;           // all candidates before this index are assigned
  std::vector<int8_t> dphase; // decision phase per variable (+1 / -1)

  // Split compact use lists (built from M.use in ctor): bit-slice uses and adder uses separate.
  // Packed 16-bit entries cut use-list memory footprint in half for L1/L2 residency.
  struct PbUseSpan { uint32_t cb, ab; };
  std::vector<PbUseSpan> pb_use;
  std::vector<uint16_t> pb_col; // Fn3Col indices
  std::vector<uint16_t> pb_add; // (adder_id << 5) | col

  // Compact 8-byte bit-slice column descriptor (63 KB vs 140 KB M.cols) + fn byte.
  struct alignas(8) FastFn3Col { uint16_t p[4]; };
  std::vector<FastFn3Col> fcols;
  std::vector<uint8_t> fcol_fn;

  std::vector<uint32_t> colq_buf;
  uint32_t colq_sz = 0;
  std::vector<uint8_t> col_inq;
  // Hot 16-byte dirty bitsets per adder (kept separate from the cold ChainState arrays so
  // notify/touch/backtrack stay completely inside L1d cache).
  struct alignas(16) ChainDirty {
    uint32_t dirty = 0;            // columns whose P/OK are stale
    uint32_t fdirty = 0xFFFFFFFFu; // columns needing forward recomputation
    uint32_t bdirty = 0xFFFFFFFFu; // columns whose masks changed or had pending dropped since last bwd visit
    uint32_t bneed = 0xFFFFFFFFu;  // columns that may need a backward visit
  };
  // Persistent carry-state sets of every addition.  F[j]: states before
  // column j reachable from column 0; A[j]: those of F[j] from which the
  // remaining columns can be completed.
  struct alignas(64) ChainState {
    uint64_t F[33], A[33], P[32], OK[32];
    uint64_t lastF[32], lastA1[32];
  };
  // Column-major adder descriptor so updating a dirty column touches 1 cache line instead of 8.
  struct alignas(64) FastAdder {
    struct Col { uint32_t op[5]; uint32_t z, t, T; };
    Col col[32];
    uint32_t hasT = 0;
    uint8_t n = 0, neg = 0, virt = 0;
  };
  std::vector<FastAdder> fadders;
  std::vector<ChainDirty> cdirty;
  std::vector<ChainState> chain;
  std::vector<uint32_t> addq_buf;
  uint32_t addq_sz = 0;
  std::vector<uint8_t> add_inq;

  struct LSys { int npb; int pb[64]; uint64_t eq[32]; };
  std::vector<LSys> lsys;
  std::vector<uint32_t> pbsys_begin, pbsys; // pair bit -> XOR systems
  std::vector<uint8_t> sys_dirty;
  std::vector<uint32_t> sysq;
  void sys_touch(int pb);
  bool run_gauss();
  bool gauss_sys(uint32_t s, int r, uint64_t known, uint64_t ones);
  void gauss_lits(uint32_t s, int r, uint32_t eqs, int skip_pb, uint32_t bound, std::vector<int> &true_lits);

  std::vector<Pending> pending;
  size_t pending_head = 0;
  std::vector<Desc> rdesc;
  int clash_lit = 0; // implied literal that was already false, and how it
  Desc clash_desc;   // was derived

  // Scratch space of explain_adder: the masks an addition had when the
  // target was propagated, and the literals behind every mask.
  struct Scratch {
    AdderMasks am;
    int var[32][8][3];
    uint32_t st[32][8][3];
    Mask base_m[32][8];      // base mask, pre-intersected with forbidden (at tslot) and pre-reversed (if neg)
    Mask rmask[32][8][3];    // ROLE_MASK[r][val > 0], pre-reversed (if neg)
    uint8_t keep[32][8];     // 3-bit kept-literal mask per cell
    uint8_t cnt[32][8];
  };
  Scratch ex;
  std::vector<int> explain_tl; // reusable buffer for explain_* / conflict_* (avoids heap allocs)

  std::vector<int> stored_clause; // conflict clause, ready to hand out
  std::vector<int> rbuf;          // reason clause being handed out
  size_t rpos = 0;
  int rlit = 0;

  // operand mask as the addition sees it (complemented operands reversed)
  inline Mask opm(const Adder &ad, int k, int j) const {
    Mask m = mask[ad.op[k][j]];
    return (ad.neg >> k & 1) ? REV4[m] : m;
  }
  static const Mask REV4[16];
  void touch(int pb);
  void clear_queues();
  void emit(int pb, Mask nm, const Desc &d);
  bool run_fn3();
  bool run_adders();
  int update_adder(uint32_t a);
  void emit_adder_operands(uint32_t a, const FastAdder &fa, int j, uint64_t Aop);
  void mark(uint32_t a, int j);
  void check_adder(uint32_t a);
  void conflict_fn3(uint32_t col);
  void conflict_adder(uint32_t a, int lo, int hi);
  void finish_conflict(std::vector<int> &true_lits);

  // Word-wise decisions (opt.ww).  Every operand and output word of a real
  // addition keeps which of its f, g and d variables are assigned (k) and
  // true (v).  An addition is marked when a condition of one of its words or
  // carries is refined, as in the original (mode 4: of its words, as the
  // engine reads them); cb_decide visits the marked additions in the
  // original's order (W, A, E, T, each by step).  Backtracking leaves the
  // marks (--ww-bt-clear: clears them), and an addition whose words only
  // coarsen is not marked, so it may stay unvisited while it could decide.
  // --ww-rearm keeps every addition that could decide marked: all start
  // marked, unassigning marks as assigning does, and the addition that
  // yields a decision stays marked (the solver may backtrack before telling
  // us).  An unmarked addition then yields nothing, and the decision is that
  // of a scan of all additions in order.
  struct WwBits { uint32_t k[3] = {0, 0, 0}, v[3] = {0, 0, 0}; };
  struct WwAdd { int nin; unsigned plus; int word[6]; }; // operand order of the original, output last
  std::vector<WwBits> wwbits;            // per word
  std::vector<std::array<int, 32>> wwpb; // per word: its pair bits
  std::vector<int> ww_of_pb;             // pair bit -> word << 5 | bit, or -1
  std::vector<uint32_t> wwm_begin, wwm;  // pair bit -> additions it marks (CSR)
  std::vector<WwAdd> wwadd;
  std::vector<uint64_t> ww_marked;       // bit set over wwadd
  void ww_init();
  void ww_mark_change(int pb, int role, int8_t s);
  void ww_assign(int pb, int role, int8_t s);
  int ww_decide();
  int ww_visit(uint32_t q);

  // --char-profile (opt.char_profile; see CharProfile).  Read-only: nothing
  // here is seen by the solver or by the rest of the propagator.
  struct CharBit { int d, f, g, word; bool xor_open; int8_t rd, rf; }; // word: index in prof.words or -1
  struct CharState { int fixed = 0, below = 0, xor_fixed = 0, words = 0, words_xor = 0, wrong = 0, good = 0; };
  std::vector<int> ext_clause; // the imported clause being handed out
  size_t ext_pos = 0;
  CharProfile prof;
  std::vector<CharBit> char_bits;      // the open bits
  std::vector<int> char_need;          // per open word: its open bits, and those with an open difference
  std::vector<int> char_need_xor;
  std::vector<int> char_cnt, char_cnt_xor; // scratch, per open word
  std::vector<uint32_t> char_when;     // scratch, per open bit: the trail position that fixed it (0: not fixed)
  bool char_ready = false;             // the open bits are known
  bool char_pending = false;           // a conflict is sampled and its backtracks may not be over
  bool char_clash = false;             // cb_propagate returned a false literal since the last backtrack
  int64_t char_seen = 0;               // CaDiCaL's conflicts at the last callback
  CharState char_at, char_after;
  // How long each variable has stood: char_since[v] is the first of the
  // unbroken row of sampled conflicts at which v had the value char_held[v].
  // A variable that is undone and gets the same value back before the next
  // sampled conflict has not left that row; char_popped[v] is how many
  // conflicts had been sampled when it was last undone.
  std::vector<uint64_t> char_since, char_popped;
  std::vector<int8_t> char_held;
  size_t char_dump_next = 0;           // the first of opt.char_dump_at not reached yet
  // the sampled conflicts so far; also the number of the next one
  uint64_t char_now() const { return prof.conflicts + (char_pending ? 1 : 0); }
  void char_dump(int64_t solver_conflicts);
  void char_snapshot();
  void char_forward();
  void char_backtrack_begin();
  CharState char_state();
  void char_commit();

  Mask mask_at(int pb, int skip_var, uint32_t bound, std::vector<Cand> *cands, int slot) const;
  void load_window(const Adder &ad, int lo, int hi, AdderMasks &am) const;
  void explain_fn3(uint32_t col, int target, std::vector<int> &true_lits);
  void explain_adder(uint32_t a, int lo, int hi, int target, int hint_col, std::vector<int> &true_lits);
  void build_reason(int lit);
};

} // namespace shaman
