# Plan for our own solver core

Draft of 2026-12-03, revised the same day after reviews by Neon and Astra. The design is in
[DESIGN.md](DESIGN.md), and the search to reproduce is in [SEARCH_SPEC.md](SEARCH_SPEC.md). This file says what
gets built in which order, how each stage is checked, and the number that says go or stop.

## Goal

The core is done when it finds 29-step collisions at least 1.5 times as often per machine-hour as CaDiCaL with
our patches. The measure is collisions per hour with every core of this machine busy (see "Measuring speed").

Only collisions from distinct state characteristics count. Once a characteristic is known, more pairs on it are
cheap: archived runs got four distinct verified collisions from one characteristic in 32 CPU seconds (Astra,
`characteristic` on branch t3/fable-shaman-emit-order). Counting them would inflate the measure.

Two tracks run side by side:

- **The CaDiCaL track** keeps patching our copy of CaDiCaL. It pays this week.
- **The core track** builds a core of our own in Rust, stage by stage. It pays in months, or we stop it at a gate.

## Where we are

| Stage | State |
|---|---|
| 1. Propagation engine and replay | being built (GPT-6.2 Sol) |
| CaDiCaL: exact local search shortcut, no-write scan, clause prefetch | long check passed: a full 29-step run (copy 1, `--keep=32`) reproduced to the last conflict, in 1,916 CPU s, and 1,397 with mimalloc's huge pages, against 2,583 before |
| CaDiCaL: 8-byte watches | done (c155b585): same search, tests pass; one run alone no faster; eight at once not timed |
| CaDiCaL: keep short learned clauses as learned clauses | done (cbba01e8, `--keep-mode=learned`): changes the search; one 24-step run took 50,736 conflicts against 47,781 |
| `feature_census` | runner being finished (GPT-6.2 Sol), not registered |
| `share_29` | prepared on 2026-12-02 (d49a7832), never run; as prepared it cannot compare share limits |

**Before stage 2's design is committed,** `feature_census` (with the two new arms of DESIGN.md decision 8) and a new
comparison of share limits at 29 steps run first. Decisions 1, 4 and 8 depend on them (Neon and Astra, review).

## Stages

### Stage 1: propagation engine and replay (running)

Built: clause store with 32-bit references, 8-byte watches in one flat arena, binary clauses inside watch lists,
trail, unit propagation, huge pages. A recorder takes a real CaDiCaL run, and a replay applies it to CaDiCaL's
propagation and to the engine.

The recorder logs the whole event stream, not only decisions: backtracks, clause additions and removals, the
propagator's implications and root units. Decisions alone cannot rebuild a live propagation problem (Astra,
review).

Accepted when:

- the engine reaches the same closure as CaDiCaL on every consistent prefix, and the same conflict status on every
  inconsistent one. The first conflict found may differ, because the watch order differs;
- `cargo test` passes, including a comparison with a simple reference propagator on random formulas;
- the replay checker is written by a different model than the engine, and the callback contract of DESIGN.md
  decision 6 is exercised before the speed gate.

Then two follow-ups, on the same replay:

- the A/B that Neon asked for: clauses shared read-only with 2-byte watch positions, against a private store
  each thread may change;
- blocking literals beside references against blocking literals in their own array.

Gate: time per propagated literal at eight replays at once, against CaDiCaL with all our propagation patches, the
8-byte watches included. Go at 1.7 times or better. Stop below. The first draft said 1.3, but propagation is
about half of the time, so 1.3 times on it is only about 1.13 times overall (Neon, review).

### Stage 2: one search with our propagator

Built:

- conflict analysis with first UIP, minimisation and shrinking;
- the score heap with CaDiCaL's tie-breaks, reason-side bumping, phases (saved, target, best);
- reluctant-doubling restarts with trail reuse, and the rephase schedule without its walk step;
- clauses of at most K literals kept in the store; longer ones reduced by size;
- our propagator behind the four batched calls of DESIGN.md decision 6;
- a fuzzer and a soundness checker (see "Checking a core that searches differently").

Left out: local search, several threads, sharing, and any inprocessing that `feature_census` finds unneeded.

Accepted when:

- every collision passes shaman's replay and the coral grader's checker;
- the fuzzer agrees with CaDiCaL on 10,000 random formulas;
- the soundness checker finds no learned clause that does not follow.

Gate: estimated collisions per machine-hour, against patched CaDiCaL. The estimate is the ratio of conflicts per
second at eight searches at once, divided by the ratio of conflicts to a collision over 104 clause orders at 28
steps. That count resolves a difference of 20%. Conflicts per second are measured on heavy, at 29 steps: at 28
steps our propagator takes 36% of the time and DRAM is not saturated, so 28 steps would flatter the core (Neon,
review). Compare against CaDiCaL as we run it, and also against CaDiCaL with its walk off, to see what the
missing walk costs.

- Go at 1.3 times or better.
- Stop below 1.0.
- In between, find what costs the conflicts before deciding.

**Revised after Astra's second memo: 28-step conflicts alone do not decide.** The records hold a counterexample.
Mode 4 with `--ww-rearm` needed 5.16 times fewer conflicts than mode 1 on the two 28-step pilot seeds, but at 29
steps it found collisions at 0.19 times mode 1's rate per CPU-hour (`ww_variants_29`). So for any change that
alters the search, the 28-step estimate above is a diagnostic. The go or stop at stage 2 rests on 29 steps, measured
as stage 3 measures it, with a pilot batch first.

### Stage 3: local search, threads, shared clauses

Built: CaDiCaL's DDFW with the exact shortcut, reading the shared store; several search threads on one store;
units and binaries shared at once; longer clauses shared in epochs.

Gate:

1. At 28 steps: eight threads of the core against eight processes of patched CaDiCaL, 104 clause orders. Go at
   1.5 times or better.
2. Then at 29 steps: verified collisions per machine-hour, under one stopping rule fixed in advance, with the time
   of capped runs and memory failures charged too. Whole-machine batches are paired by clause order and seed; a
   first-finisher portfolio counts as one observation. The size comes from pilot batches. Go if the lower end of
   an interval for the ratio of rates is 1.5 or more. This is also the test of "done". The first draft's test
   (ten paired orders, a point estimate against 1.5) answered a different question: it detects a difference
   from parity, and it would reject a core that is truly 1.5 times faster half of the time (Astra, review).

### Stage 4: tuning

The propagator moves into Rust if it takes more than a quarter of the time. Runs start at 30 steps.

## Checking a core that searches differently

A new core cannot make CaDiCaL's search, so "same conflicts" is no test. These checks replace it. The first
draft's check 1 was not sound, and both reviews said so: checking each learned clause against the formula and
the reasons alone can reject a valid clause, and one bad reason taken on trust can let a false clause through.

1. **Every learned clause is checked as a proof step.** The core writes a trace in which every clause has an ID:
   learned clauses, root units, strengthened clauses, imported clauses with their producer's derivation, and the
   empty clause of an unsatisfiable answer. A checker confirms each one before it is used, by unit propagation
   against the formula, the external reasons used so far and every clause checked before it.
2. **Every external reason in a checked trace is validated, not sampled.** Each is checked against the one gate or
   addition it comes from, using the local relations the model already proves from the CNF at start-up
   (`model.hpp:77`). The audit tool stays as a cross-check against the raw CNF, but it must fail on undecided or
   missing results, not only on a counterexample.
3. **Every reason the propagator gives is asserted at run time:** it contains the implied literal, its other
   literals are false and earlier on the trail, and the corrected level is exact. Unit propagation cannot see a
   circular reason that happens to be implied.
4. **Spot checks on long runs use `shaman --plain --implied`** on the original CNF, never the propagator under
   review, and every requested clause must get an answer. On 24 steps the whole trace is checked.
5. **Answers must agree with CaDiCaL on small formulas.** A fuzzer runs random formulas and reduced SHA-256
   instances of 16 to 20 steps through both, and compares satisfiable against unsatisfiable and every model.
   Sharcs has such a fuzzer (Fharcs), and so does CaDiCaL (Mobical); ours exists from stage 2 on. Two solvers may
   return different models; each must satisfy the original clauses and replay.
6. **The propagator keeps checking itself.** Its `--selfcheck` mode and the audit hooks in `sat/src/shaprop.cpp`
   run in the core's test builds.
7. **Every collision is verified** by replaying it through the 29 steps and by the grader's checker, as today.

## How many clause orders a comparison needs

Conflicts to a collision vary by a factor of 2 to 6 between clause orders. Two searches that differ in one
option, run on the same 16 orders at 28 steps, differ by a standard deviation of 0.53 to 0.59 in the logarithm
of their conflicts. The orders barely pair them: the correlation is -0.04 to 0.31. Between two different solvers
I assume no pairing at all.

With 80% power at the 5% level, a comparison needs:

| Difference to see | Census arm at 28 steps | Core against CaDiCaL at 28 steps | Core against CaDiCaL at 29 steps |
|---|---|---|---|
| 10% | 262 orders, 1.8 machine-hours | 379 orders, 3.3 machine-hours | 180 orders, about 95 machine-hours |
| 20% | 72 orders, 0.5 | 104 orders, 0.9 | 50 orders, about 26 |
| 30% | 35 orders, 0.2 | 50 orders, 0.4 | 24 orders, about 13 |
| 50% | 15 orders, 0.1 | 21 orders, 0.2 | 10 orders, about 5 |

Inputs, with the reviews' corrections:

- spread of the logarithm at 28 steps (16 orders): 0.468 for the `none` arm, 0.360 for `keep32`. The paired
  spreads of 0.535 to 0.587 and the correlations of -0.045 to 0.309 are comparisons against `none`; across all
  five arms the correlations range from -0.43 to 0.37 (Astra, recomputed);
- at 29 steps: 0.322 over the 11 runs that ended. Copy 5 was cut off at 8,929,904 conflicts, so this is low.
  Even so, ten pairs give 70.7% power and twelve give 80.1% for a factor of 1.5 (two-sided paired t test,
  Astra);
- cost of a run: 80 to 100 CPU seconds at 28 steps; at 29 steps the twelve launches averaged 5,400 CPU seconds
  and cost 5,890 per collision;
- machine-hours: the 1.27 slowdown of eight runs at once is the light workload's. Heavy ran 2.0 times slower
  each. The historical CPU times already include some contention. So ten orders per arm cost between 5.3
  machine-hours for both arms (the first draft's arithmetic, which wrongly said 5 per arm) and about 8.4 with
  heavy's slowdown. A pilot batch settles it, and the 29-step column above is low by up to 60%.

The census tests about eleven features at the 5% level each, so one false finding is to be expected. Its arm
with every dropped feature off together guards against several small costs adding up (Neon, review).

So 28 steps is where search quality gets measured, and 29 steps only confirms large effects.

## Measuring speed

- **Workloads.** "Light" is 28 steps in published order. "Heavy" is 29 steps, copy 2, with 895,038 given clauses
  and `--keep=32`, stopped at 50,000 conflicts. One long check matters more than either: CaDiCaL with
  `--keep=32` on copy 1 of 29 steps must reproduce its 4,267,341 conflicts, and its time is compared with the
  2,610 CPU s it took before.
- **Eight copies of one variant at once,** started together. Each round runs the variants in turn; rounds
  alternate the order. Between two rounds the same variant moved by up to 10% on 2026-12-03, so a claim of 5%
  needs three rounds or more.
- **A quiet machine.** No other session's jobs may run, pinned or not. The watcher in
  `same_search_speed` sees only pinned threads, so also check the load average before and during a part.
- **Huge pages** only count once the host reserves them. Until then they help one search and barely help eight.

## Who does what

- **Astra** specifies before code is written: what CaDiCaL does, with constants, and what the stage must
  reproduce. It also reviews code it did not write.
- **Neon** checks the architecture against the measurements, and reviews design changes.
- **Sol** implements, each task on its own branch, and delivers code, tests and a short write-up with exact
  commands and numbers.
- **Claude** integrates: merges branches, keeps DESIGN.md and PLAN.md current, registers experiments before they
  run, runs every timed measurement, and reports.

Rules for every task:

- A model never reviews its own code, and the replay and soundness checkers are written by a different model than
  the code they check.
- Checks that run without judgement come first: `cargo test`, the replay checker, the fuzzer, the soundness
  checker, the collision check, and for CaDiCaL patches an identical search to the last tick.
- Agents compile and test only inside a stated time window, with at most 6 compile jobs and 2 solver processes.
  Only the measurement owner runs anything at 28 or 29 steps.

## Cheap checks from Astra's second memo (2026-12-03)

Astra looked for ideas outside the design and checked them against our records first, at no machine cost:

- **What a 29-step search holds is mostly alive.** Of 64 sampled partial characteristics that differed from the
  collision their run found (`held_prefix`), at least 48 fit another verified 29-step collision. So the search
  is not losing its time in dead ends that stronger pruning could cut; it has trouble completing live paths.
- **A portfolio's first answer may waste the others' work.** At 28 steps `share16` was 3.27 times faster per race
  in wall time, but only 1.45 times in CPU per answer against single runs. Test: two equal ten-minute windows at
  28 steps, counting every distinct collision, with independent runs allowed to finish (about 0.33
  machine-hours).
- **The shared-store replay should replay eight different histories,** not one history eight times, which favours
  the shared layout (about 0.24 machine-hours).
- **Bandwidth saturation is not proven.** Eight heavy runs move about 11 GB/s by the counters, against 26 GB/s the
  random-read test reached, so the runs may wait on chains of dependent misses rather than on bandwidth. The
  memory controller's own counters would settle it (under 0.1 machine-hours).
- **Heavy tails:** the early and late collision rates of the long runs do not show whether old runs slow down
  (a ratio of 0.77, with an interval of 0.07 to 5.38).

## R39 and R40, semi-free-start first (Astra, 2026-12-03)

The owner's direction: a semi-free-start collision at 39 or 40 steps is a valid first target; the standard IV
comes later.

- **R39 is published.** Li, Liu and Wang found the first 39-step semi-free-start pair (EUROCRYPT 2024, ePrint
  2024/349, Tables 4 and 5); given the characteristic, their pair stage took 120 s on 26 threads. A later pair is in
  ePrint 2026/1120. The repository replays its Table 23 pair: S39 equal, S40 unequal (`r39_r40_claw_bridge`).
- **R40 is open.** No 40-step SHA-256 semi-free-start pair was found in print. The unknown that matters is how fast
  a search produces valid characteristics; checking them is cheap, and the ladder cannot be extrapolated. The
  published encodings end at 38 steps; at 38 the 2024 solver finished 3 of 10 runs, at 52 to 112 CPU-hours each.
- **Milestone: recover R39 on our own,** reported as three separate outcomes: replaying a supplied pair, finding a
  pair given the published characteristic, and finding a characteristic.
- **Next actions:**
  1. The published R39 pair becomes an acceptance test of the common-chaining-value encoding: equal at 39,
     unequal at 40. No solver time. Check provenance while at it:
     `research/r39_state_cube_screen/inputs/TABLE9.json` names a 37-step published collision as its source.
  2. Patched CaDiCaL with huge pages is the baseline for every R39/R40 timing.
  3. Sharing at 29 steps against local keeping, six workers, three half-hour repetitions per arm: at most 3
     machine-hours.
  4. The Rust core stays off the R39/R40 critical path (DESIGN.md, "What the core is for").
- **A bounded UNKNOWN is weak evidence.** In `r40_endpoint_sweep`, formulas left UNKNOWN after 1,200 s were later
  shown satisfiable by concrete witnesses.

### The route to R40 (Astra, "can SAT reach R40")

**Verdict: search for a new differential characteristic, with SAT or SMT helping to find it and our exact solver
checking whether a pair can follow it.** Speed alone will not do it. R39 is the precedent: Li, Liu and Wang
changed what the solver searched for. They borrowed a local-collision shape from SHA-512, and modelled signed
differences in SAT/SMT, minimising the differing bits in the schedule and the two state registers separately.
Ordinary guess-and-determine search had given dense, incompatible characteristics.

- **What the published attacks cost.**
  - Mendel, Nad and Schläffer's 38 steps: about 8 hours on one CPU for characteristic and pair together.
  - Li, Liu and Wang's 39 steps: 120 s on 26 threads for the pair, given the characteristic; no total time for
    finding the characteristic.
  - An archived run in this repository filled an R39 characteristic window, with the message support and weight
    bounds supplied, in 773 s on 12 threads (`experiments/p8_sequential_spool_v1/sources/submitted-proof.md:2165`).
- **The ladder's own bill.** From the 2024 authors' logs, with every attempt counted, CPU-hours per collision were
  166 at 29 steps, 128 at 31, 298 at 32, 1,328 at 35, 143 at 37 and 405 at 38. All of these began from a starting
  characteristic derived from Mendel's 38-step one. There is none for 40 steps, so these numbers do not price
  R40.
- **What 2 to 3 times faster buys.** One eight-core week is 1,344 core-hours; 2 to 3 times faster makes it worth
  6.6 to 10 times the observed cost per collision at 38 steps. That is real headroom, but only once a usable R40
  starting characteristic exists.
- **The standard IV is out of reach for now.** Goldzweig's 38-step standard-IV collision cost 52,300 vCPU-hours
  for the state values alone, plus 53 GPU-hours. The estimates for 39 steps (Gong and others; Porechna and
  others) are 2^98.7 to 2^108.8 operations.

The roadmap. Caps are elapsed hours on this machine; each step runs only if the one before passes:

| Step | Cap | Stop rule |
|---|---|---|
| Audit the R39 positive and R40 negative controls against their sources (the `TABLE9` provenance) | under 0.1 h | discard any benchmark whose step count, common chaining value or endpoint disagrees with its source |
| Find the R39 pair with the published characteristic supplied and the message values withheld | 1 h | no verified pair: stop using that configuration for checking candidates |
| Find an R39 characteristic blind, given only the published structural assumptions; failed runs are charged | 8 h | output stops at a schedule or a partial window: no larger R40 budget |
| Sharing against workers that keep their own short clauses, same seeds, patched solver | 3 h | no gain in distinct verified characteristics per machine-hour: drop sharing from the baseline |
| One bounded pilot of a new R40 semi-free-start characteristic family | 8 h | zero verified candidates ends it; an independent UNSAT closes its stated assumptions |

### Finding an R40 characteristic in stages

The published attacks find the characteristic in stages: a sparse message-difference pattern first (a local
collision), then a signed state characteristic that fits it, with the differing bits minimised, then the pair.
The repository already has parts of this:

- **Message differences for 40 steps.** `r40_autosha2collision_generalized` (in the session scratchpad
  `2026-10-21-try-to-think-of-a-372939ea`) generalised AutoSHA2Collision's local-collision model (github
  `Zhang-SDU/AutoSHA2Collision`, 21d1b077) to 40 steps and ranked 1,488 candidate word supports.
  `r40_autosha2collision_core_lifts` lifted its top support to exact families of 2^128 paired 40-word schedules
  with the right modular differences. That report says itself that it "does not supply a compression-state
  characteristic".
- **The pair.** `tools/pairspec.py` imports the signed differences of an AutoSHA2Collision trail as constraints or
  assumptions, and shaman finds a pair on it; tested on a 20-step trail.
- **What is missing is the middle stage: a signed state characteristic for those schedules.** Neither packet
  produced one. The signed-difference model in AutoSHA2Collision's `differential_search` never sees the chaining
  value, so its propagation rules are the same for semi-free-start and standard IV. What semi-free-start changes
  (Neon's correction) is which steps are controlled: a free chaining value makes the state at any step free, so the
  16 freely chosen message words can sit anywhere. That changes which supports are viable and which conditions the
  objective should count, and it gives the pair search 256 more free bits. Two ways to try it:
  - the signed-difference search, minimising the differing bits per register as Li, Liu and Wang did;
  - a pairspec encoding with the schedule family fixed, one free chaining value, S40 equal and caps on the state
    differences, so that shaman searches characteristic and pair together, with its exact propagator rejecting
    inconsistent characteristics early.

  Calibrate both on R39 first (roadmap steps 2 and 3), then give the top 40-step supports the 8-hour pilot.
- **The published signed-difference search is slow by construction** (`differential_search/search_differential_trail.py`
  at 21d1b07):
  - every bound on the objective writes a new STP model and solves it from scratch
    (`stp --cryptominisat --threads 56`); the bound drops to one below each solution found, and the last,
    unsatisfiable call proves the minimum;
  - the objective, the count of conditions, is a 10-bit `BVPLUS` sum of several hundred one-bit terms, which
    bit-blasts into an adder tree that propagates poorly;
  - the support, the step range and two message-weight equalities are hard-coded for its own 37-step attack.

  Cheap fixes: write the CNF once with a totaliser for the objective and lower the bound by assumptions in one
  incremental CaDiCaL or Kissat run; stop before proving the minimum and collect several near-minimal
  characteristics instead, since the pair search checks each one anyway. The host has 8 cores (Ryzen 7 3700X), so
  56 threads oversubscribe it.
- **Where the time goes, measured 2026-12-03 on Li, Liu and Wang's own 39-step model** (`Peace9911/sha_2_attack`
  at 6a9f35f, `find_dc/find_dc_model_39.py`, which restarts STP for every bound in the same way; baseline
  timings measured 2026-10-20):
  - Python writes the 21 MB model in 11 to 13 s, once per model;
  - STP alone takes 99.7 s on one core to turn the unrestricted control into CNF (564,763 variables, 2,302,128
    clauses), and the upstream loop pays that again for every bound;
  - with the published characteristic fixed, STP's simplifier solves the model by itself in 32 s, so most of the
    43.7 s recorded for that run was translation;
  - the unrestricted control timed out at 600 s on four threads.

  A Rust rewrite of the Python would save at most about 12 s per model. The time is in STP's translation and in
  the search, so the fixes above come first. Compiled code pays only if the search loop itself becomes ours: a
  guess-and-determine search, or the trail model and shaman's exact check in one process.
- **Judge every change by the total machine time to a verified pair:** translation, characteristic search and pair
  search, all charged. A slower translation, or a longer descent to a sparser characteristic, is worth it when the
  total falls. Proving the minimum adds nothing to the characteristic itself: the last satisfiable call already
  returned it.
- **A faster solver on STP's formula beats STP with CryptoMiniSat** (2026-12-03, on the unrestricted R39 control
  above). STP can hand its formula only to CryptoMiniSat or MiniSat, so we saved its CNF and solved that directly.
  Of its 564,763 variables, 91,939 are active after reading and 22,101 after CaDiCaL's own simplification. Each run
  on one pinned core; the last three ran at the same time on three separate cores.

  | On the same model | Threads | Result | Wall time | Memory |
  |---|---:|---|---:|---:|
  | STP + CryptoMiniSat (2026-10-20) | 4 | timeout | 600 s (over 2,006 CPU-s) | 2.8 GB |
  | STP's CNF, then CaDiCaL 3.1.0 | 1 | SAT, 3.19 M conflicts | 99.7 + 281 s | 414 MB |
  | STP's CNF, then CaDiCaL 1.7.3 | 1 | SAT, 3.30 M conflicts | 99.7 + 320 s | 373 MB |
  | STP's CNF, then CryptoMiniSat 5.11.15 | 1 | SAT, 4.06 M conflicts | 99.7 + 548 s | 331 MB |
  | STP's CNF, then CaDiCaL 3.1.0, shuffled, seed 1 | 1 | SAT, 2.95 M conflicts | 99.7 + 295 s | 429 MB |
  | STP's CNF, then CaDiCaL 3.1.0, shuffled, seed 2 | 1 | SAT, 2.76 M conflicts | 99.7 + 291 s | 429 MB |

  CaDiCaL 3.1.0 solved it in 281 to 295 s three times out of three; CryptoMiniSat on one thread took 548 s, so
  about 1.9 times slower. The old pipeline lost most by retranslating and by four threads that did not beat one.
  For scale, an earlier session derived a 39-step characteristic with the authors' unmodified scripts in 772.58 s on
  12 CryptoMiniSat threads, while Kissat on one thread found nothing in 1,800 s
  (`experiments/p8_sequential_spool_v1/sources/submitted-proof.md:2165`); its constraints may differ from this
  control. The answer is not decoded yet: STP's CNF carries no variable names, so we cannot read the
  characteristic back or check it for a pair.

  So neither CryptoMiniSat nor STP needs speeding up. Translate once and put the fastest measured solver behind
  it; that is where the CaDiCaL patch stack applies. **Owner decision (2026-12-03): the new writer and search
  driver are Rust, not PySAT** (`sat/trail-rs`): it reads the authors' model files, writes CNF with variable
  names and a totaliser for the objective, lowers the bound under assumptions in one CaDiCaL instance, and decodes
  and re-checks every characteristic against the original model.
- **First results of `sat/trail-rs`** (2026-12-03, one pinned core each). It reads the authors' 21 MB model in
  0.35 s and writes 48,226 variables and 452,767 clauses (STP: 564,763 and 2.3 million, after 99.7 s). On the
  unrestricted R39 control it found a characteristic in 73.6, 68.7 and 65.3 s, against 281 to 295 s for CaDiCaL on
  STP's CNF plus the translation: about 5 times less machine time in total. With the published characteristic
  fixed it decodes A=10, E=90, W=25, the published weights. Every solution is re-checked against the model, and
  STP itself confirmed two of them. Without an objective the characteristics are dense in E (145 to 155 differing
  bits against the published 90).

### Neon's review of the characteristic search (2026-12-03)

The memo is filed verbatim in `sat/reviews/neon_characteristic_search.md`. Neon ran no solvers. Its ranking, with
what Opus checked:

1. **Do not run the 8-hour R40 pilot on the current top supports or the schedule lifts.** The 40-step ranking
   prefers supports with all seven words before the last active word active, so its top supports are dense at the
   tail, while both published records are dense at the front and sparse at the tail (R39 uses words
   8, 9, 10, 11, 12, 16, 17, 24, 26). Confirmed: the ranking prefers those seven "terminal positions" (its report,
   lines 136 to 150), and the candidate list has supports of 7, 8, 9, 10 and 12 words but none of 11. The lift
   fixes dense differences such as `f10c5539` (15 differing bits) in W13. Neon's fix: re-enumerate supports of
   7 to 13 words ranked by short span and sparse tail, and screen each for a sparse bit-level schedule with
   shaman first (1 to 14 s per support in `experiments/r40_s16_reset`).
2. **Direct CNF, a totaliser, incremental bounds and early stopping** (its estimates: 2 to 50 times per step,
   unmeasured). Part measured above. Its notes on the per-step model switches (`op0` to `op9`) are worth keeping
   for the 40-step model: the cheaper XOR model with conditions, two expansion models that turn out to define the
   same relation, and value modelling (`op9`) only on the densest steps.
3. **shaman's exact check inside the search** is sound if blocking clauses come only from UNSAT answers on exact
   SHA-256 constraints. The raw explanation is too long (958 failed assumptions in
   `experiments/r39_r40_claw_bridge`), so shrink it first (QuickXplain-style deletion, about 20 to 50 root-level
   calls) before blocking.
4. **Bet on the signed-difference search plus shaman as checker and pair finder**, not on shaman searching alone
   (every monolithic 40-step run and every R39 run cut at 26 steps or less returned UNKNOWN) and not on a new
   guess-and-determine tool.
5. **Count the conditions that must hold by chance**: in semi-free-start, those in the tail, where the message words
   are determined and A must stay zero. Calibrate the stopping point on R39 by timing pair searches on about ten
   characteristics with 30 to 70 tail conditions.

It also confirmed that `research/r39_state_cube_screen/inputs/TABLE9.json` is the 37-step collision of ePrint
2026/232, not R39, so that screen used a 37-step input. One claim is wrong: a local STP binary was already built on the host, only not on `PATH`.

### The staged search, first results (2026-12-03, evening)

- **R39 calibration passed** (`experiments/trail_r39`): from the published support and the authors' fixed
  message and A weights, `trail` found a characteristic with E=90 in 107 s and proved E ≤ 89 impossible in 4 s;
  shaman found a pair on it in 147 s. A new 39-step semi-free-start collision, independently replayed, in about
  4.5 minutes on one core. The characteristic differs from the published one in 17 of 85 rows.
- **R28 and R29 with the weights left free failed** (`experiments/trail_ladder`). Every characteristic was
  impossible: 8 of 8 at R28 and the single one at R29, each refuted by shaman within 1.2 s. The models are right,
  since both accept the published pairs' own characteristics, but loose: they admit impossible characteristics as
  sparse as the real ones.
- **At R29 the message schedule is the hard part.** Finding any characteristic took 389 s, and it was very dense
  (683 differing bits). Capping the message and A weights at the published values, or guessing "no difference"
  first, found none in 300 s. With only the published pair's message differences fixed, a characteristic came in
  33 s. So a word-level step that settles the schedule differences first, before the bit-level state search, is
  the obvious next test.
- **A refutation names most of the characteristic:** 827 and 860 conditions in two R28 cases, so it prunes almost
  nothing until it is shortened. One check through pairspec costs 1.9 to 3.1 s, most of it rebuilding the CNF.
- **Reading: "Free State Words, Claws and Lists: A Collision Attack on 39-Step SHA-256 in One MiB"** (Porechna et
  al., arXiv 2611.38903, 28 Nov 2026). It is a two-block, standard-IV attack on 39 steps at about 2^98.7
  compression-equivalents with 1 MiB, not run at full scale. It is built on Li et al.'s published 39-step
  characteristic, and its cost is set mainly by that characteristic's tail, the conditions that must hold by
  chance after the free words, about 2^-74.5. Its appendix C.4 lists how to reproduce the filings: HashSmash pull
  request heads (two-free-words attack `87dfdbd2…`, the commit the R40 feasibility report used; four-free-words
  attack `e802a33d…`) and a Zenodo deposit, 10.5281/zenodo.24556799. Only parts of the paper came through
  verbatim. For us: `trail` can now generate new 39-step characteristics in minutes, so searching for one with a
  cheaper tail is a direct way to lower that estimate, one bit per condition saved.
- **With the published 29-step encoding's starting point, the staged search found 29-step collisions in 2 of 2
  runs** (`experiments/trail_ladder`): about 250 and 340 CPU-s each, against 3,427 to 3,498 s for shaman alone on its
  two fastest seeds of the same encoding. At R28 it found none in 300 s, where shaman alone needs about a minute.
- **Memos filed** in `sat/reviews/`: `astra_combine_shaman.md` (two solvers kept loaded, with shortened refutations
  fed back), `astra_fast_loop.md` and `neon_fast_loop.md` (enumerate at a fixed bound, check each characteristic in
  one loaded shaman through `--implied` with a prebuilt CNF, score the survivors), `astra_results_next_steps.md` (the
  R28 failure lies across steps 9 to 12; add value modelling on chosen steps; the GPU stays off the critical path),
  and `astra_z3.md` (keep CaDiCaL; Z3 as a persistent word-level checker). Neon's reviews of the results and of Z3
  failed twice for lack of provider capacity.
- **Owner decisions (2026-12-03, evening):** an Astra agent builds a word-level schedule stage with Z3 or cvc5
  for R29, in its own worktree. **The pipeline's Python goes to Rust first** (owner's correction; Astra, in its
  own worktree), each part matching the Python before it replaces it:
  1. Li, Liu and Wang's model generator and `author_model.py`, into `trail-rs`;
  2. the helper scripts;
  3. `pairspec.py`, with byte-identical CNFs and its 19 tests;
  4. then a Rust loop in place of the shell scripts.

  **Astra declined the search parts.** It ported only the two verification commands: `trail check-collision`,
  and `trail pairspec replay` with parity against the Python on every experiment spec (merged as 54db9e8e and
  c635e18b). It left the model generator, pairspec's CNF building and solving, and the loop alone, because they
  "implement or automate collision search against the reduced hash". The schedule-stage Astra gave the same reason
  for measuring nothing.

  **shaman's C++ follows later.** Phase 1 ports shaman's own code (propagator, word-wise heuristic, tables, CLI,
  replay) onto the same CaDiCaL 3.1.0 through `cxx`, so every step can be checked against the C++ shaman. The
  `cadical-sys` crate already bridges CaDiCaL's IPASIR-UP to a Rust trait with `cxx`, but bundles CaDiCaL 3.0.1.
  Phase 2 replaces CaDiCaL with the Rust core of `DESIGN.md`.

### Second opinions and follow-up runs, late evening (2026-12-03)

The owner asked Grok agents to look at the day's characteristic search, and asked Astra whether a different number
base would help. The memos are in `sat/reviews/`. Opus checked each memo's main claims before filing it.
- **`grok_lns_audit.md`.** The minimum proofs in `experiments/lns` are real; fresh processes proved them again.
  - They cover only the R39 support and window, and the authors' propagation tables.
  - The authors' model counts `wv_26_0` for `wd_26_0` in its one remaining sum. No result depends on it.
  - The value check refutes 36 of the 42 known-impossible R39 characteristics when it runs as the gate does, not 37
    as first written.
- **Weight caps** (`experiments/lns`). With Table 23's support, a characteristic with late18 ≤ 10 needs message
  weight at least 29, or at least 26 with A ≥ 41, or A ≥ 65. Each bound was proved in 22-34 s. Looser caps found
  nothing in 900 s.
- **`grok_r39_tail_search.md`.**
  - Shrunk value-check cores (median 498 literals) block only the characteristic they came from, so CEGAR on the bare
    model is not worth building now.
  - One-lane value modelling on steps 12-17 refutes the bare model's sparse tails in under 0.4 s.
  - Searching in that model for a tail sparser than Table 23's found nothing in three 1,200 s runs.
- **`grok_r40_route.md`, with `experiments/r40_quiet_support`.**
  - Neon's support re-enumeration has now been run: 68 supports of weight 10 to 13 with W32-W39 equal, 66 of them
    new.
  - Plain CaDiCaL cannot find the published pair's own 40-word schedule from scratch in 10 minutes. shaman, given a
    schedule-only `pairspec.py` spec, finds it in 11-26 s (Neon; Opus re-ran one case).
  - The first pick, weight 11 (words 9-14, 17-19, 25, 28), exists: shaman found a schedule for it in 41 s. That
    schedule is dense, with 115 differing bits against the calibration's 33. Ten minutes of characteristic search on
    the support found nothing.
- **`astra_number_base.md`.** Keep bits. What helps is how much an encoding lets the solver deduce.
  - On one 32-bit addition, joint per-bit sum and carry clauses find every forced bit.
  - The split ripple form finds 69% of them. It survives only in pairspec's optional `mod_zero`.
  - 4-bit tables add nothing, at 8 times the cost.
  - Its one proposed test: keep shaman's pair masks between two connected gates, and count the extra deductions per
    CPU second.
- **`neon_next_steps.md`**, the review of these next steps that the owner asked for.
  - Keep the schedule stage first, with shaman and a message-only `trail` model.
  - Screen all 159 compact quiet-tail R40 supports by tail weight, then by total weight, and give only sparse
    schedules to a fixed-W, value-modelled `trail`. Neon notes that at R28 only fixed W with value modelling gave
    pairs.
  - Do not chase new R39 supports. 18 of the 21 sparse-tail ones activate W13-15 or W18-20, which Neon says breaks
    Porechna et al.'s standard-IV construction.
  - Measure an R39 tail by its sampled probability, not by bit counts. Porechna et al.'s two tail measures differ by
    5.98 bits.
  - Its ranked plan totals 6.25 machine-hours at six workers, with a kill rule for each step.

### Heuristics: where to look (Astra, "loosen the heuristic or find a new one")

- **Keep mode 1 as the baseline; the word-wise share of decisions is the wrong target.** Compared at the same step
  count, the 73% was the 2024 solver's figure for 28 steps; its share fell to 41.7% at 29. Ours fell from 47.9%
  at 28 steps to 9.55% at 29, with more additions visited per call (6.4 to 9.9), because 29 steps open 430 state
  bits across 15 words against 320 across 10. Modes 3 and 4 raised the share and lost.
- **The strongest evidence is for ordering the search by the characteristic's conditions:** which conditions the
  solver fixes, and in which order. The oracle cut a 29-step solve from 8.93 M to 8,345 conflicts. First test: the
  same phases with a different order, 4 machine-hours per two-arm screen.
- **`--decide` was tested once, before word-wise decisions:** 9 of 18 solved and 0.508 times the baseline on the
  grader. Supplying the answer's characteristic as propagator decisions solved 21 steps in 1.7 to 5.6 s, against
  about 50 s normally; as preferred phases it hit the 600 s cap.
- **A warning from the archive:** two "mode 2 hybrid" trials scored 1.425 and 1.449 times, but every one of their
  runs made zero propagator decisions. The arm did nothing. Every arm must show in its counters that it acted.
- **Protocol for heuristics.** Use 28 steps for correctness and counters only. Screen at 29 with one two-hour
  whole-machine window per arm, eight distinct clause orders, matched seeds and a queue of fresh orders, charging
  everything (4 machine-hours for two arms). Confirm a frozen candidate with eight fresh paired windows, at least
  64 orders and 32 machine-hours, counting distinct verified characteristics against a 1.5 target.

## Astra's fresh look (2026-12-03)

- **The `--keep` queue keeps what it has delivered.** After CaDiCaL reads a kept clause, the vector is cleared but
  keeps its allocation, and the pool holds the slot to the end of the run (`main.cpp:328`, `shaprop.cpp:975`).
  Copy 4 delivered 1,349,636 clauses: by the size histogram about 112 MiB of literals plus 36 MiB of headers.
  The one-minute heavy benchmark delivers only 6,366, so it never sees this. Test with a standalone queue (under
  0.05 machine-hours); if confirmed, a queue that frees what it delivered, same delivery order, timed on long runs.
- **The keep32 against plain ranking depends on the clock.** On the six orders observed long in both arms, keep32
  is 1.68 times better per CPU-hour by the published totals, 0.79 times at a common stop of 6,631 CPU s, and 1.32
  times at a common conflict cap. A prospective pilot of two matched pairs of two-hour whole-machine windows (8
  machine-hours) would settle the production default.
- **The Rust replay repeats itself.** 95.6% of its 538,607 decision entries repeat the previous sample's leading
  sequence, because the driver returns to the root after every sample. That flatters a warm cache. Time the
  repeated prefix and the rest separately (0.2 to 0.4 machine-hours). Its checker also accepts equal trail
  lengths, which can hide different assignments; it must compare the signed assignments.
- **Sharing needs a control that keeps its own clauses.** At 28 steps the sharing workers both received others'
  clauses and kept imports for good, the `alone` workers did neither. Repeat with six workers that each keep their
  own clauses (0.2 to 0.4 machine-hours). Delivery was nearly complete: 97.6% of eligible deliveries for share16.
- **The final acceptance rule needs sizing.** A rule that asks the lower 95% bound to reach 1.5 passes a core that
  is truly 1.5 times faster only about 2.5% of the time. The final experiment must be sized for a stated gain above
  1.5, or the claim restated.
- **The 2,583 and 2,610 baselines are the same run:** 2,582.79 user seconds plus 27.60 system seconds.

## A GPU: not now (Astra, 2026-12-03)

The machine has an NVIDIA GeForce GTX 1070 Ti: Pascal, 8 GB, compute capability 6.1. Astra's verdict is no GPU
port and no purchase for this search. What each use could give at most:

| Use | Best case for whole runs | Why not now |
|---|---|---|
| Filtering shared clauses before import (as GPUShareSat) | about 1.09x | sharing at 29 steps must first be measured on the CPU (three paired 30-minute windows); importing 1.76 M clauses slowed a worker from about 2,200 to 650 to 740 conflicts per second |
| Local search walkers that hand back phases | 1.14x at most | the CPU shortcut already took most of the walk's cost |
| Generating or screening characteristics, lookahead | unknown | wrong complete characteristics already die at the root in 0.02 s; of 256 cubes, 254 died cheaply and 2 ran 4.38 M conflicts each |
| Propagation or conflict analysis | a slowdown | one kernel launch costs 4.3 µs on this card, and the CPU needs each implication at once |
| Inprocessing and garbage collection (as ParaFROST) | 1.07x, 1.13x with GC | the feature census may drop much of it anyway |
| Evaluating many message pairs | 0.2 to 0.4% | given the characteristic, the pair is already seconds |

It changes only if paired 29-step runs show about 20% more distinct verified collisions per machine-hour from a
GPU use, with an interval that excludes parity. For scale, SHAttered spent 110 GPU-years on its second phase, and
a 2026 preprint on 38-step SHA-256 (IACR ePrint 2026/2913) reports 53 GPU-hours after 52,300 vCPU-hours of
preparation; both had defined batches to search.

## Risks, most dangerous first

| Risk | Earliest test |
|---|---|
| The core needs more conflicts, because a detail of CaDiCaL's search was not copied | `feature_census` now; stage 2 statistics at 24 and 26 steps within days of its first search |
| The 2-byte watch positions of a shared store cost more than sharing saves | stage 1 A/B |
| A protocol detail of the propagator goes wrong (lazy reasons, levels of out-of-order implications) | the soundness checker and the reason audit, in stage 2's first week |
| Other jobs on the machine distort a measurement | load checks before and during every timed part |
| Shared clauses at 29 steps flood memory | `share_29` |
| The scope grows: Sharcs is 37,000 lines and still a proof of concept | the gates |
| Agents write plausible code with logic errors that Rust does not catch | the mechanical checks above, and review by another model |

## The CaDiCaL track meanwhile

- **Adopt now; the long check passed:** the exact local search shortcut, the no-write scan and the clause prefetch
  32 watches ahead. On a full 29-step run they reproduced the search to the last conflict in 1,916 CPU s against
  2,583 before, 1.35 times faster. The earlier run is from another day and load, and the no-huge-pages run shared
  a core pair with an audit for 25 minutes, so the split between patches and huge pages is approximate.
- **Adopt now, with the patches: mimalloc's huge pages** (`LD_PRELOAD` of mimalloc with large OS pages). On the same
  full run they took the time to 1,397 CPU s, 1.37 times faster again and 1.85 times faster than before, with
  the search unchanged. On the one-minute benchmark huge pages gave only 2 to 7% at eight at once, so the
  long-run gain needs confirming at eight at once, and reserving huge pages on the host (decision 1 below)
  matters more than it looked.
- **Adopt after the light half is rerun: a profile-guided build.** On heavy, BOLT and PGO builds took 7 to 9% less
  time with the search unchanged (`g16-bolt` 0.912, faster on 8 of 8 cores; `c20-pgo` 0.92). They were measured on
  the unpatched source, so the build is redone on the patched one.
- **A cheap candidate from 2026:** "Rethinking Clause Management for CDCL SAT Solvers" (Cai and others, arXiv
  2602.20829) keeps learned clauses by a usage score and deletes the longest unused ones first. On six
  cryptographic UNSAT instances (Grain, Bivium, an MD5 instance) Kissat's PAR-2 fell from 2,218 to 740. We keep
  clauses of up to 32 literals for good already, and keeping up to 64 did not help, so I expect little from
  ranking the longer ones differently. It is a small patch to CaDiCaL's reduction, but it changes the search, so
  testing it costs 29-step runs.
- **Done, timing next:** 8-byte watches (c155b585), which keep the search identical. One run alone was no faster,
  so the number that counts is eight at once.
- **Done, comparison next:** keeping short learned clauses as learned clauses (cbba01e8, `--keep-mode=learned`).
  It changes the search, so it gets 72 clause orders at 28 steps and 10 at 29 steps.
- **Next, cheap:** our propagator's reason descriptors in 4 bytes instead of 12, which frees 366 KB of L3 per
  thread (Neon, review).
- **The rule for new patches:** write one only if it pays within about two weeks of runs, or if it is the
  cheapest way to answer a design question of the core. The 8-byte watches are both. Patches to inprocessing
  the core will not have are not worth it.

## Decisions for the owner

1. **Reserve huge pages on the host,** for example `sysctl -w vm.nr_hugepages=6144`, which sets 12 GB aside.
   I recommend it. Without it, eight searches get few huge pages.
2. **Adopt the CaDiCaL patch stack for production runs** once the long check passes. I recommend it.
3. **Spend 29-step confirmation only at stage 3 and at the end,** 5 to 26 machine-hours each. I recommend it.
4. **Offer a repeatable portfolio,** with threads meeting at fixed conflict counts, as an option. I recommend it
   as an option, off by default, because waiting costs throughput.
5. **Keep the propagator in C++ until stage 4.** I recommend it.
