# Design of our own solver core

Draft of 2026-12-03, revised the same day after reviews by Neon and Astra ("Reviews of 2026-12-03" at the
end). It merges four inputs:

- Neon's architecture memo of that day (a T3 thread, see "Sources").
- Astra's specification of the search we run today, filed as [SEARCH_SPEC.md](SEARCH_SPEC.md).
- The sources and descriptions of CaDiCaL 3.1.0, Kissat, Gimsatul and Sharcs.
- Internal single-core speed and 29-step throughput benchmark measurements.

The stages, gates and checks are in [PLAN.md](PLAN.md). Each decision below is marked:

- **decided**: settled for now;
- **proposed**: the default until a named measurement says otherwise;
- **open**: needs that measurement first.

## What the core is for

The core is meant to find more 29-step collisions per machine-hour than CaDiCaL with our patches. The measure is
collisions per hour on this machine with every core busy, not seconds on an idle machine.

It is not a general SAT solver. It needs no proofs and no incremental solving with assumptions, and it gets no
inprocessing that our search does not need (`feature_census` decides which).

That scope fits long standalone solves. The R39/R40 work also asks many queries of one formula under assumptions
and reads failed-assumption cores (`r40_condition_cegar`); that workload stays on CaDiCaL, where loading costs about
0.6 s and a rejection at most 0.02 s (`char_reject`). The R40 formulas also reach 96,979 variables
(`r40_s16_reset`), so the 32-bit fallback of decision 2 is needed there, not optional (Astra, R39/R40 memo).

## What the measurements say

These facts drive the design. "Heavy" is a one-minute workload: 29 steps, 895,038 given clauses of at most 32
literals plus `--keep=32`, 50,002 conflicts.

| Fact | Number | Where measured |
|---|---|---|
| Eight heavy searches at once, against one alone | 3.8 to 4.1 times the work, not 8 | placement part |
| Scattered cache lines the machine serves | at most 410 to 420 million per second, reached with 6 threads | memory test |
| One load from DRAM | about 120 ns | memory test, IBS samples |
| Watches scanned per conflict | 35,000, of which 92% are skipped on the blocking literal | counters in `propagate` |
| Clause visits per conflict | 2,770, of which 86% search for a new watch | same; an instrumented run whose counts were not filed |
| Visited clauses with 13 to 32 literals | 72%; nine in ten span 2 or 3 cache lines | same; Astra could not reproduce these shares from the filed counters |
| Loads filled from DRAM per conflict | 14,200 on demand and 16,700 by the hardware prefetcher | perf counters |
| Page table walks per conflict | 8,900, and 93 with huge pages | perf counters |
| Waiting on DRAM, by place | local search neighbour scan 33%, propagation 25%, garbage collector's watch walk 18% | IBS samples of the 50,000-conflict heavy run, which gives the collector about three times its share of a long run (6% of the time against 2% at 500,000 conflicts) |
| Time, by function, 500,000 conflicts | propagation 44%, local search 16%, our propagator 13%, conflict analysis 9% | gprof |
| Records the local search reads per conflict | about 7,000, 99.7% of them of satisfied clauses | counters in `ddfw.cpp` |
| Reason literals our propagator hands over in one long run | 105 million (3.39 million reasons of 31 literals) | `keep_long_29` copy 7 |

What the original formula looks like at 29 steps: 45,763 variables and 813,385 clauses. None is longer than 8
literals, only 2,340 are binary, and 206,547 have 3 or 4 literals. The variable count grows by 1,728 per step,
so it stays below 65,536 up to about 40 steps.

What the CaDiCaL patches gave, eight copies of one variant at once, search identical to the last tick:

- The exact local search shortcut: 14 to 16% less time.
- The shortcut, a scan that does not write watches back, and a clause prefetch together: 19.3% and 26.9% less in
  two rounds on heavy, 12.3% on light. Between two rounds the same build moved by up to 12.8%.
- Huge pages through mimalloc: only 2 to 7%, because each run got just 62 to 107 MB of huge pages: the host has
  few free 2 MB blocks. The 15.7% measured earlier came from eight different variants running side by side.

The 8-byte watches (`patches/watch8.diff`, c155b585 on its own branch) keep the search identical to the last tick
on 24, 28 and 29 steps, and CaDiCaL's tests and 14,111 Mobical traces pass. One run alone took the same time
(35.70 s before, 35.94 s after); eight at once is not timed yet.

Kissat and CaDiCaL, both without our propagator, took the same time per conflict on our formula. They did
different work per conflict, so the comparison settles nothing about layout.

## Decisions

### 1. One clause store for all searches (proposed)

Original clauses of 3 or more literals and kept clauses are stored once, for all search threads. The store is
append-only and never changed: no literal is moved and no clause is freed during a run. Each thread has its own
watches.

Why:

- **The limit is the whole machine's memory traffic,** not one core. Today eight searches each drag their own copy
  of the formula through the caches, 0.6 to 1.0 GB each. One shared copy is about 0.55 GB for all, by Neon's
  estimate.
- **Read-only cache lines are cheap to share.** Both L3 groups can hold the same line, and no line ever needs to
  be invalidated.
- **Gimsatul works this way.** Its `struct clause` carries an atomic reference count, and each thread has a
  32-byte `struct watcher` holding the sum of the two watched literals and up to 4 literals inline (verified in
  `watches.h` and `clause.h` of github.com/arminbiere/gimsatul).
- **Sharcs does the same and can also copy clauses** (section IV of the 2026 description).

What it costs: a thread cannot move its watched literals to the front of a shared clause. So each thread keeps 2
bytes per clause, holding its two watched positions and its search position. A visit reads those 2 bytes as well.

Open: whether shared clauses plus the 2 bytes beat a private store that each thread may change. Neon estimates
the shared store moves 2.3 to 2.7 times fewer cache lines per conflict. Stage 1 measures both on the same replay
(PLAN.md).

Learned clauses longer than the keep limit stay private to their thread, may be changed, and are deleted by
reduction as today.

### 2. Clause format: 16-bit variables in size classes (proposed)

Our variables fit in 16 bits. A clause is an 8-byte header followed by 16-bit variable numbers:

- the header holds a 32-bit mask of the literals' signs and a length byte;
- clauses of one size class sit in one array at a fixed stride, so a reference is a class and a slot.

| Literals | Stride | Cache lines |
|---|---|---|
| 3 to 4 | 16 bytes | 4 clauses per line |
| 5 to 12 | 32 bytes | 2 per line |
| 13 to 28 | 64 bytes, line aligned | exactly 1 |
| 29 to 32 | 72 bytes | at most 2 |

CaDiCaL stores a 24-byte header and 4 bytes per literal. A 32-literal clause there takes 152 bytes on 3 or 4
lines, and the visits that matter are to exactly those clauses.

Two fallbacks keep it general enough for us: 32-bit literals above 65,535 variables, and a plain variable-length
format for private learned clauses longer than 32 literals. No general solver could make this choice; it rests
on our formulas.

### 3. Watches of 8 bytes (decided)

A watch is a 32-bit blocking literal and a 32-bit clause reference. The reference holds the size class, a bit for
shared or private, a bit for binary, and the slot.

- **Binary clauses are never stored as clauses.** The watch holds the other literal.
- **Original binary clauses live in one array per literal, shared read-only by all threads,** as in Gimsatul and
  Sharcs.
- **Learned binaries live in each thread's watch lists** and are shared at once (decision 4).
- **A moved watch is swapped with the last watch of its list,** so one cache line is dirtied instead of the rest
  of the list. This changes the order of watches, which changes the search but not its correctness. The scan
  must then look at the swapped-in watch before going on, so it does not advance its position (Neon, review).
- **New watches are pushed after the scan of a list,** as Kissat delays them (`kissat_delay_watching_large`), so a
  list never grows while it is being scanned.

Blocking literal and reference stay side by side (proposed). Neon's arithmetic: with 92% of watches skipped,
three of four 64-byte lines of references would still be touched if they were kept apart. Stage 1 can measure
both.

The same 8-byte watch is now a CaDiCaL patch (`patches/watch8.diff`, c155b585). It keeps the search identical.
Clauses that live outside CaDiCaL's arena are reached through a table of pointers, which costs one more dependent
load for each of them, the cost Neon warned about. One run alone was no faster; the number for this decision is
eight runs at once, still to be timed.

### 4. Kept and shared clauses (proposed, revised after review)

- **Keeping and sharing get separate limits.** A thread keeps every clause it learns of at most `keep_max` literals
  (32 today) in the store, and watches it at once. It shares only those of at most `share_max` literals, 16 to
  start. At 28 steps, sharing clauses of up to 16 literals did as well as up to 32 with a third of the clauses
  (`shared_portfolio`). At 29 steps, holding more clauses cut the pace from 1,600 to 460 conflicts per second
  (`hold_more_29`). Today `--keep` hands a kept clause back through the propagator at the next restart, and
  CaDiCaL then holds it twice.
- **Clause deletion beyond the kept clauses ranks by size.** Kissat moved from glue to size in 2026 and keeps
  small clauses for good (section II of the description). Our clauses are a case where the two measures are
  close: an EDA_Kissat description of the same year reports that on cryptographic instances glue "has nearly
  degraded into a simple clause length measure".
- **Units and learned binaries are shared at once.** Binaries are de-duplicated through a small hash table of 1 to
  2 MB. Sharcs uses its hash table for binaries only.
- **Longer shared clauses go out in epochs counted in conflicts, under a budget per epoch.** Each thread publishes
  into its own buffer. At the epoch's end the batch is cut to the budget, shortest clauses first, and duplicates
  within it are dropped. Mallob and the Streamlining paper (SAT 2025) do this, and found glue unnecessary:
  "removing LBD scores from clause sharing alltogether ... preserves performance" (p. 27:8). This replaces the
  first draft's 64 MB global hash table, which is four times a CCX's L3 and would cost a DRAM miss and a
  cross-CCX invalidation for every learned clause.
- **Imports reach a thread at any decision level,** with re-propagation and a rate limit, as in Gimsatul
  (`import.c`), so that trail reuse does not hold them back.
- **Epochs make a portfolio repeatable** when the threads meet at fixed conflict counts. Today's `--share` hands
  clauses over in arrival order, so no portfolio run can be repeated.
- **How much to share at 29 steps is open.** `share_29`, prepared on 2026-12-02, has six workers, only K = 32 and a
  historical control, so it cannot compare limits. It needs a new registration that compares `share_max` of 16,
  24 and 32.

### 5. Each thread's hot data, with room to spare (proposed, revised after review)

A thread never has its caches to itself. The propagator, the other searches in the same L3 group, the kernel and
other people's jobs all use them. So the budget is half of what the hardware has:

- **16 KB of L1d per thread,** for what every scanned watch touches: the values;
- **256 KB of L2 per thread,** for what the propagation loop touches on every literal;
- **2 MB of L3 per thread,** for what every conflict touches, which is half of a 4 MB share (16 MB for four cores);
- **DRAM, on huge pages,** for the rest.

With two threads on one core every budget halves again: 8 KB of L1d, 128 KB of L2 and 1 MB of L3 per thread. Two
threads per core barely pay today (fourteen heavy searches did no more work than eight), because DRAM saturates
at six threads. Once the core cuts DRAM traffic they may pay, but only if two threads fit.

At 45,763 variables, sizes from Neon's memos. The first draft of this table left out about 1 MB of our
propagator's state and assumed a watch arena it never specified; as written, the reviews put the L3 demand at 3.4
to 4.2 MB per thread, not 2.1 MB:

| Data | Layout | Size | Budget |
|---|---|---|---|
| Values | 1 byte per variable | 45 KB | L1d: over its share; 11 KB at 2 bits |
| Our propagator's reason descriptors | 12 bytes per variable (`shaprop.hpp:180`) | 536 KB | L3; missing from the first draft |
| Our propagator's word-wise state | bit sets and masks | about 250 KB | L3; missing from the first draft |
| Shared read-only tables (`TAB.fn3`, the model) | one copy per L3 group | about 1.4 MB | L3, shared; missing from the first draft |
| Live part of the trail | 4 bytes per literal, a few thousand | 16 KB | L2 |
| Our propagator's own values and masks | 1 byte per variable and per pair bit, plus queues | about 65 KB | L2 |
| Reason, level, trail position | 8 bytes per variable | 358 KB | L3 |
| Flags and phases | 1 byte each per variable | 90 KB | L3 |
| Scores and heap | 8 bytes plus a 4-ary heap of 16-bit entries | 537 KB | L3 |
| Watch list headers | 8 bytes per literal in one flat arena; a plain Rust `Vec` takes 24 | 0.7 MB (2.2 MB as `Vec`) | L3 |
| Our propagator's trail positions | 4 bytes per variable | 183 KB | L3 |
| Our propagator's carry states | 1.6 KB per addition, 129 additions | 0.2 MB | L3 |
| Watch lists and clauses | see decisions 1 to 3 | hundreds of MB | DRAM |
| Watch positions in shared clauses | 2 bytes per clause | 4 MB at 2 million clauses | DRAM |

The L2 part fits. The L3 part is over by half or more. The way back under it, from Neon's review:

- **Watch lists in one flat arena** with 8-byte headers and delayed pushes, as Kissat's `vectors`; this has to be
  decided before stage 1 is frozen.
- **Compact the active variables once,** after root propagation: about 45,800 become about 32,000, and every
  per-variable and per-literal array shrinks by about 30%.
- **Reason descriptors of 4 bytes instead of 12.** Worth doing in today's C++ propagator as well: 366 KB less L3
  per thread. The fields must still fit; the type needs 3 bits while the Gaussian reasons exist.
- **Scores in 4 bytes,** rescaled when they grow large: 180 KB less.
- **Values in 2 bits,** tried as an A/B in stage 1: 11 KB, so two threads on one core fit in L1d together.
- **The propagator reads the core's values and trail** instead of keeping copies (stage 4).

Together, by Neon's estimate, about 1.1 to 1.3 MB of private L3 state per thread, which leaves margin at eight
threads and keeps two threads per core possible. Anything new per variable must come out of the margin or go to
DRAM.

All large arrays ask for huge pages. Until the host reserves them (PLAN.md, decisions), a thread may get few.

### 6. The propagator behind four batched calls (proposed)

Today CaDiCaL calls our propagator through IPASIR-UP. Assignments come in batches, but implied literals go back
one per call and reasons one literal per call. A long run makes about 105 million reason calls, and every reason
becomes a stored clause.

The core uses four calls through a C interface:

1. Notify and propagate. The core passes the new part of the trail; the propagator returns all literals it
   implies and any conflict.
2. Backtrack. The core passes the literals it took back.
3. Decide. This is today's word-wise decision.
4. Explain. The propagator writes the whole reason of a literal into a buffer the core owns.

Reasons are not stored as clauses. Conflict analysis caches them for the length of one analysis. The protocol
rules that our search depends on stay: lazy reasons, levels corrected for implications that arrive out of order,
and the exact order of callbacks. SEARCH_SPEC.md section 2 lists them.

The first draft left the event contract implicit. Astra's review spells it out as CaDiCaL serves our propagator
today (`extprop.cpp`, `backtrack.cpp`, `shaprop.cpp`):

- **Assignments** reach the propagator in physical trail order. They are flushed before a decision level opens
  or a decision is asked for, and a level without observed assignments still counts as a level.
- **Implications** are taken in order. An already-true literal is skipped. A fresh implication at the root, or a
  clash, is explained at once. A fresh literal above the root gets a lazy reason marker and is propagated before
  the next one is taken. A batch needs an accepted prefix, and a way to drop pending results after a conflict or
  backtrack. A clash gets its own descriptor, so that the opposite assignment keeps its reason.
- **A reason, when asked for,** is exact: the implied literal plus false literals assigned before it, except at
  the root and for a clash. Its level is corrected to the highest level among its other literals, and the
  conflict's frontier is reclassified after the correction.
- **Backtrack** passes the target level. CaDiCaL keeps the assignments that survive and notifies them again, in
  order, and their reason descriptors must survive that. A list of unassigned literals cannot express this.
- **Imports** (kept and shared clauses) are drained after external propagation returns nothing, then propagated
  to a fixpoint. An import is never empty and uses observed variables only.

The propagator stays C++ until it exceeds a quarter of the core's time. Then it moves into Rust and reads the
core's values and trail directly.

### 7. Local search: the same algorithm (decided)

The core runs CaDiCaL 3.1's DDFW with its defaults (`walkddfwstrat=4`, warm-up first). The exact shortcut of
`patches/ddfw_shortcut.diff` is part of it, and it reads the shared store without writing.

Three details, all verified in `ddfw.cpp`:

- **Tie order changes.** When CaDiCaL's walk starts, it moves each clause's satisfied literals to the front
  (`ddfw.cpp:1088`). The neighbour scan visits a broken clause's literals in stored order, and ties between equal
  weights go to the last neighbour seen. A walk on clauses it may not reorder therefore breaks some ties
  differently. The algorithm is the same; the order of ties is not.
- **Its random donor sampler can loop forever** when no satisfied clause of weight 100 or more is left
  (`ddfw.cpp:771`, found by Astra in review). The core bounds it.
- **Its budget is charged per occurrence list, not per record read.** That is why kept clauses made it so costly.
  The core keeps the budget rule (8% of search ticks since the last walk, SEARCH_SPEC.md section 5) and the
  shortcut removes most of the reads.

### 8. What the search copies from CaDiCaL (open)

SEARCH_SPEC.md describes the search as configured, with constants. Its "must copy" list is the starting point:

- the order of the propagator callbacks, with lazy level correction;
- the heap's tie-breaks;
- reason-side bumping, shrinking and trail reuse;
- separate clocks for conflicts, restarts and ticks;
- phase snapshots and what the walk hands back.

Not copied: focused mode and its queue, random decisions, lucky phases, congruence closure, proofs, compaction,
incremental reuse.

To be decided by `feature_census`: vivification, subsumption, probing, ternary resolution, sweeping,
decomposition, elimination, backbone, chronological backtracking, on-the-fly strengthening, eager subsumption.
Anything that rewrites clauses costs much more in a store that never changes, because the thread must add a new
clause and retire the old one. So the census decides a large share of the core's size.

Two more arms for the census, from Neon's review:

- **Simplify once, then search only.** One core simplifies the root (subsumption and decomposition) before the
  threads start, and the threads then search without inprocessing, as the Streamlining paper's search-only
  workers do. Neon reports a 29-step formula shrinking from 813,000 to 385,000 clauses this way; not checked
  here yet.
- **Everything dropped at once.** Every feature the census would drop, switched off together, so that several
  small costs cannot add up unseen.

## What we take from Sharcs, Gimsatul and Kissat

| Lesson | Source | Where it lands |
|---|---|---|
| Store each clause once, give each thread its own watches | Gimsatul source; Sharcs, 2026 description section IV | decision 1 |
| Original binary clauses in compact global watch arrays | Gimsatul README; Sharcs section IV | decision 3 |
| Share units and binaries at once; de-duplicate binaries by hash | Sharcs section IV | decision 4 |
| Share long clauses in epochs over global conflict intervals | Sharcs section IV, as Mallob | decision 4 |
| Allow copying as well as sharing | Sharcs section IV | open: copy clauses one thread uses often |
| A fuzzer written with the solver from the start | Sharcs (Fharcs), CaDiCaL (Mobical) | PLAN.md, stage 2 |
| Delete learned clauses by size, keep small ones for good | Kissat, 2026 description section II | decision 4 |
| Factor learned clauses, including XOR gates | CaDiCaL, 2026 description section I | tried: finds nothing in our kept clauses (below) |
| Number variables in file order and start the decision order from it | CaDiCaL, 2026 description section I | open: choose our order on purpose |
| Keep originals ahead of learned clauses, so reduction never visits originals | Kissat, 2020 description | decision 1: they are separate stores |
| 37,000 new lines and still "more a proof of concept" | Sharcs, sections IV and V | scope: our core stays narrow |
| Watch lists in one flat arena, 8-byte headers, new watches pushed after the scan | Kissat 4.0.4, `vector.h`, `proplit.h` | decision 5 |
| Binary watches of 4 bytes inside the watch stream | Kissat 4.0.4, `watch.h` | decision 3 |
| A watch that points to a watcher that points to the clause: two dependent loads | Gimsatul, `propagate.c` | avoided: decision 1 reads the clause directly |
| Share without glue, shortest clauses first, in bounded buffers | Streamlining, SAT 2025 | decision 4 |
| Import at any decision level, with a rate limit | Gimsatul, `import.c` | decision 4 |
| Simplify once, then run search-only workers | Streamlining, sections 5 and 6 | decision 8, census arm |
| A moving collector copies every kept clause at each reduction | CaDiCaL `collect.cpp:548`, against Kissat's `first_reducible` | decision 1 |

Sharcs has no public source as of this date. We take ideas, not code.

## Open questions and the measurement for each

| Question | Measurement |
|---|---|
| Shared clauses with 2-byte watch positions, or a private store per thread | stage 1 replay, both stores, 1 and 8 threads |
| Blocking literals beside references, or in their own array | stage 1 replay, both layouts |
| Which of CaDiCaL's mechanisms our search needs | `feature_census` at 28 steps, with the two new arms of decision 8 |
| How many clauses to share at 29 steps, and how long | a new registration comparing `share_max` of 16, 24 and 32 (`share_29` as prepared cannot) |
| Do two threads per core pay once DRAM traffic drops | stage 3, placement as in `same_search_speed` |
| Does dropping cached reasons after each analysis cost conflicts | stage 2, against keeping them |
| Copy hot shared clauses into a thread's own memory | after stage 3, if the 2-byte positions dominate |

## Settled on the way

- **Factoring does not shrink our kept clauses.** Plain CaDiCaL 3.1.0 with `--factor=1` on the heavy formula
  (the 29-step instance, copy 2, with its 895,038 given clauses written in), 150,000 conflicts, stable mode:
  one factoring round ran and factored 0 variables, with the size limit at its default of 20 and at 32. The run
  took 40 to 42 s against 30 s without factoring (2026-12-03; logs in the session's scratchpad, not kept).

## Reviews of 2026-12-03

Neon ("Neon: review the merged core design") and Astra ("Astra: independent review of the core design and plan")
reviewed the first draft (8bffae99) the same afternoon. Taken over above:

- the separate limits for keeping and sharing, the per-epoch budget and the end of the global hash table
  (decision 4);
- the missing propagator state in the cache table, the L1d and two-threads-per-core budgets, and the layout
  changes to fit (decision 5);
- the event contract of the propagator calls (decision 6);
- the two new census arms (decision 8);
- corrections to the measurements: the huge page figures, the collector's IBS share, the unfiled counter shares.

Neon also corrected its own first memo: DDFW's reordering of literals is not dead code; its L2 budget used 100% of
L2 and too small a reason descriptor; its 64 MB table was too large; and `recomputetier` does nothing under
`stabilizeonly=1` (`reduce.cpp:97`, `analyze.cpp:240`), so it need not be copied. Not yet checked here: the
813,000 to 385,000 clause figure for root simplification. The reviews' points on the plan (the soundness check,
the gates, the statistics) are in PLAN.md.

## Sources

- Neon's architecture memo, 2026-12-03: T3 thread "Neon: architecture of our own solver core".
- "Streamlining distributed SAT solver design", Schreiber, Rigi-Luperti and Biere, SAT 2025, LIPIcs volume 341,
  paper 27.
- [SEARCH_SPEC.md](SEARCH_SPEC.md): Astra's specification of the search, 2026-12-03.
- Sharcs and Kissat 2026: https://cca.informatik.uni-freiburg.de/papers/BiereFallerFazekasFleuryFroleyksPollittSchidlerSchreiber-SAT-Competition-2026-solvers.pdf
- Gimsatul: https://github.com/arminbiere/gimsatul, and "Scalable proof producing multi-threaded SAT solving
  with Gimsatul through sharing instead of copying clauses", POS 2022, arXiv 2207.13577.
- Kissat's data structures: "CaDiCaL, Kissat, Paracooba, Plingeling and Treengeling entering the SAT
  Competition 2020", section II.
- Proceedings of SAT Competition 2026 (EDA_Kissat on glue and clause size): https://repositum.tuwien.at/handle/20.500.12708/232006
- Internal solver throughput measurements on 20- to 29-step SHA-256 instances.
