# How to Use `shaman` — Complete User Guide

This guide walks through every day-to-day workflow in **`shaman`**: running prebuilt release binaries, compiling JSON differential specs with `shamagic`, solving SHA-256 / BLAKE3 / Keccak instances, mining sparse SHA-256 message schedules on NVIDIA GPUs, and independently auditing every `SAT` and `UNSAT` result.

For installation, native `-march=native` / PGO / LLVM BOLT builds, and CPU/GPU architecture porting, see [`docs/BUILDING.md`](BUILDING.md). For heuristic presets and writing custom decision strategies, see [`docs/HEURISTICS.md`](HEURISTICS.md).

---

## 1. Quick Decision Matrix — Which Tool Do I Run?

| Goal | Tool | Where |
|---|---|---|
| Solve a SHA-256 semi-free-start / paired-lane CNF | `shaman` | `build/shaman` (or release `bin/shaman`) |
| Turn a JSON paired-lane spec into a pruned CNF & run presets | `shamagic.py` | `tools/shamagic.py` |
| Pure-Rust in-memory GC encoder / 2-bit Parity UF / hybrid CNF extender | `shamagic-rs` | `shamagic-rs/target/release/shamagic-rs` |
| Search signed-difference SHA-256 characteristics (`.cvc` models) & check collisions | `trail` | `trail-rs/target/release/trail` |
| Solve BLAKE3 (`R=1..7`) collisions or find optimal `xdp+2`/`xdp+3` trails | `blake3_shaman`, `blake3_diff_opt` | `blake3/build/` |
| Find SHA-3 / Keccak-$f[1600]$ differential or Period-32 internal-diff trails | `keccak_shaman`, `keccak_intdiff_shaman` | `keccak/build/` |
| GPU 4-bitplane trail filtering or `R=16..64` SHA-256 schedule mining | `gpu_trail_prop`, `sha256_schedule_blaster` | `gpu/` |
| Cross-check `SAT`/`UNSAT` against stock CaDiCaL, Kissat (+ DRAT), Z3 & `audit` | `crosscheck.py` | `tools/crosscheck.py` |
| Exact integer FIPS-180-4 4BP cavity energy scorer (JAX + pure-Python verifier) | `sha256_exact_energy.py` | `tools/sha256_exact_energy.py` |
| Build T1-eliminated zero-spine Quotient-4BP CNFs (`c quotient_model 1`) | `quotient_cnf.py` | `tools/quotient_cnf.py` |

### Exit Codes (`shaman`, `blake3_shaman`, `keccak_shaman`)
- **`10`** — `s SATISFIABLE` (note: in bash scripts with `set -e`, handle exit code `10` explicitly, e.g., `shaman ... || test $? -eq 10`).
- **`20`** — `s UNSATISFIABLE`.
- **`0`** — `s UNKNOWN` (hit `--time`, `--cpu-time`, or `--conflicts` limit).

---

## 2. Using a Prebuilt Release Bundle (Zero Compilation)

Download the matching CPU and/or CUDA tarball + `SHA256SUMS.txt` from [GitHub Releases](https://github.com/0xplemonade/shaman/releases):

```bash
# Verify checksums first:
sha256sum -c SHA256SUMS.txt --ignore-missing

# Extract a CPU bundle (e.g. x86_64-v3-avx2, or x86_64-generic for any x86-64 CPU):
tar -xzf shaman-v0.1.0-linux-x86_64-v3-avx2.tar.gz
export PATH="$PWD/shaman-v0.1.0-linux-x86_64-v3-avx2/bin:$PATH"

# Quick sanity checks:
shaman --help | head -n 10
verify_cpu_ref
shamagic-rs --mode selftest
```

*(For CUDA GPU bundles, `--cudart static` is baked in — you only need a working NVIDIA driver, no full CUDA Toolkit installation.)*

---

## 3. Workflow A — SHA-256 Paired-Lane Specs (`shamagic.py` + `shaman`)

### 3.1 One-Command Build, Prune, Solve & Replay

`tools/shamagic.py` requires Nejati's encoder + `espresso` (`WITH_ENCODER=1 scripts/fetch-deps.sh`):

```bash
# List the 14 built-in heuristic presets:
python3 tools/shamagic.py presets

# Build + solve the 20-step demo spec:
python3 tools/shamagic.py run examples/sfs20_demo.json /tmp/sfs20_out --cpu 60 --seed 1

# Build + bijectively prune dead prefix W[0..7] + solve with the ww-pruned preset:
python3 tools/shamagic.py run examples/sfs16_firststep_demo.json /tmp/fs16_out \
  --first-step 8 --preset ww-pruned --cpu 60 --seed 1
```

### 3.2 Two-Step Build & Direct `shaman` Execution

Build a reusable CNF once, then sweep solver flags or seeds directly:

```bash
# 1. Compile JSON spec -> pruned DIMACS CNF:
python3 tools/shamagic.py build examples/sfs16_firststep_demo.json /tmp/fs16.cnf --first-step 8

# 2. Solve with single-core word-wise decisions + stabilize-only + model replay:
build/shaman --expect=replay --ww-decide=2 --set stabilizeonly=1 --seed=1 --time=60 --model /tmp/fs16.cnf

# 3. Solve with an 8-core pinned portfolio sharing short clauses (<= 6 lits):
build/shaman --expect=replay --ww-decide=2 --set stabilizeonly=1 \
  --threads=8 --cores=0,1,2,3,4,5,6,7 --share=6 --seed=1 --time=300 --model /tmp/fs16.cnf
```

### 3.3 Multi-Seed Campaign (`factory`) & Replay Verification

By default `factory` enforces fixed chaining values and fixed `W[0..15]` (for reproducible replay sweeps of fixed inputs). Pass `--allow-open` when sweeping open semi-free-start specs across seeds:

```bash
# Run seeds 1..16 across 4 parallel jobs on an open SFS spec (30s CPU each):
python3 tools/shamagic.py factory examples/sfs16_firststep_demo.json /tmp/fs16_sweep \
  --allow-open --seeds 1-16 --jobs 4 --cpu 30 --preset ww-fixed

# Independently replay a saved model log back to FIPS-180-4 message words & chaining value
# (works on both unpruned and --first-step pruned CNFs):
python3 tools/shamagic.py replay examples/sfs16_firststep_demo.json /tmp/fs16_out/instance.cnf /tmp/fs16_out/shaman.log
```

### 3.4 Most Useful `shaman` Flags

| Flag | What It Does | When to Use |
|---|---|---|
| `--ww-decide=2` | Fixed word-wise modular-difference decision heuristic | Best default for open 20–26 step & SFS collision searches |
| `--ww-decide=4 --ww-msb-first` | Dead-state pruning + MSB-first refinement | Strong on sparse/high-step characteristics |
| `--ww-v2` | Upgraded word-wise engine (exact 32-bit carry-set DP, no 10-var cap, bit-31 `x`, up to 6 open words) | Deep/wide open differential cavities where legacy 10-var islands stall |
| `--w-elim --elim-e2 --dual-e2 --comp7 --ew-adder` | Lean-4-certified W-schedule eliminators, 2-step E/dual-E eliminators, 7-word direct A delta & 6-term virtual EW adder | Tighter propagation & shorter reason clauses on multi-step bridges |
| `--joint-mc --gauss-stride2` | Joint `(Maj+Σ0)/(Ch+Σ1)` bit-column coupling & O(1) GF(2) `s1` stride-2 / `s0` chain propagation | Coupled schedule + state windows (`R >= 24`) |
| `--r10ab-only --f1-r12-dfa [--f1-conflict-only] --dw27-prop --r18-dfa --m9-exact-2048` | Exact opt-in R=39 coupled propagators: eliminated `R10ab/R11ab/R12ab` deltas, 8-state Step-12 `Ch` DFA, 336-state coupled `dW19 + s0(W12) + dW27` propagator, Step-18 `dA18==H/dE18==0` coupled DFA, and 2,048-state factored `M9` tuple bitset propagator (`0%` overhead when omitted; each structurally auto-gates on verified `c q_*` equations) | Full 39-round `b=31` `M9`-valid core hunting (`--r10ab-only --f1-r12-dfa --f1-conflict-only --dw27-prop --m9-exact-2048`) |
| `--dir=middle_out --first-step=N` | Directional branching (`top`, `bottom`, `middle_out`, `pincer_in`, `entropy_pincer`, `vertical_lsb`, `wordwise_pincer`) + window/cavity bounds (`--last-step`, `--cut-lo`, `--cut-hi`) | Steering open cavities from the seam outward or from both shoulders inward |
| `--bangbang=cycle --bangbang-epoch=512` | Polarized Bang-Bang epoch switching (`cycle`, `stagnation`, `bimodal`, `uniform`) | Escaping deep local stalls on long runs (`--time=7200`) |
| `--carry-knife=5` / `--wavefront-mcao=1` / `--seismic-*` | CDACK carry-knife dynamic-`x` closure, MCAO time-reversed wavefront energy steering, and STA/LTA+ETAS/RTM/hypoDD seismic restarts | Advanced portfolio diversity alongside `--ww-decide` / `--dir` |
| `--pincer-combo --spectral-sat` | Polar high/low bit + outward-in round pincer + Fourier-null (`w=1,4`) phase hints | Opening-phase guidance on long differential cavities |
| `--wc-prior` / `--wc-v2 [--wc-topk=K --wc-reeval=N]` | Embedded distilled `INT8` WeightCraft v1 (`~55 KB`) / v2 (`~85 KB`, E6 feasibility-masked) bit-cell prior (`~1.4 µs/eval`) | Warm-starting initial open-cavity branching & polarity before CDCL conflicts build up |
| `--nnue --nnue-mode=observe\|restart\|adaptive` | `138 ns` incremental `SHA-NNUE-CF` survival-drop evaluator with cooldown-gated soft restarts (`--nnue-surv-drop`, `--nnue-cooldown`, `--nnue-eval-every`) | Detecting doomed deep subtrees early without unsound pruning |
| `--daemon-shm=PATH --worker-id=N` | Zero-copy POSIX shared-memory fleet clause blackboard + `--bench-cubes=FILE` / `--bench-cnfs=FILE` in-process harness | Multi-process cube/CNF fleets sharing learned unit/short clauses |
| `--automod-g3m1` / `--sha-carry-phase` *(opt-in patch)* | In-CDCL AutoModSAT v2.5 modular propagation & carry-aware phase saving (requires `patches/cadical_automod_v25.patch` + `SHAMAN_CADICAL_V25=1`) | Experimental deeper CaDiCaL integration (default build stays 100% stock CaDiCaL 3.1.0) |
| `--set stabilizeonly=1` | Disables CaDiCaL focused/stabilize alternation | Huge speedup paired with `--ww-decide=2` on hard SFS instances |
| `--threads=N --cores=0,1,...` | Portfolio pinned to physical cores (diversified policies when `--share` is unset) | Multi-core workstations / servers (avoid SMT siblings) |
| `--share=8` | Runs N workers with the same config on distinct seeds (`SEED..SEED+N-1`) sharing clauses `<= 8` lits | Multi-core hard SAT/UNSAT solves |
| `--expect=collision` / `replay` | Verifies every SAT hit is a real SHA-256 collision (default) or valid pairspec replay | Use `replay` for `shamagic`/`pairspec` specs; `collision` for standard encodings |
| `--assume=FILE` | Solves under literal assumptions & prints UNSAT core (`f ... 0`) | Diagnosing which pinned bits/rounds make a trail impossible |
| `--audit=FILE` | Dumps every propagator reason clause for `build/audit` | Verifying propagator soundness on any new instance |
| `--plain` | Runs unmodified CaDiCaL inside `shaman` (propagator off) | Fast A/B baseline and soundness cross-check |

Example full hybrid middle-out portfolio command:

```bash
build/shaman --w-elim --elim-e2 --comp7 --ew-adder --gauss-stride2 \
  --first-step=9 --dir=middle_out --bangbang=cycle --bangbang-epoch=512 \
  --threads=4 --share=8 --cores=0,1,2,3 --expect=replay --model --seed=1 --time=3600 -q instance.cnf
```

---

## 4. Workflow B — Pure-Rust In-Memory GC Encoder (`shamagic-rs`)

`shamagic-rs` builds compact dual-lane SHA-256 CNFs directly in RAM (~6 ms, zero Nejati/`espresso` dependency) and includes a rollbackable 2-bit Parity Union-Find propagator (`gc2bit`):

```bash
# Verify built-in FIPS-180-4, 2-bit Parity UF, and compact model self-tests:
shamagic-rs --mode selftest

# Append auxiliary-free prime-implicant message-expansion clauses up to step N onto a compact CNF:
shamagic-rs --mode append-exp40 --in-cnf in.cnf --out-cnf out.cnf --order 32

# Run multi-threaded GC + 2-bit Parity UF + in-memory CaDiCaL search on a GC spec file:
shamagic-rs --mode gc --spec my_spec.txt --threads 4 --time 300 --out-hit hit.json

# Run warm-incremental LNS mode (optionally relaxing active W words inside the core window):
shamagic-rs --mode lns --spec my_spec.txt --threads 4 --time 300 --free-active-w --out-hit hit.json
```

---

## 5. Workflow C — Signed-Difference Characteristics (`trail-rs`)

`trail` consumes Li–Liu–Wang / AutoSHA2Collision `.cvc` models directly without STP:

```bash
# Search incrementally for tightening signed-difference characteristics:
trail solve path/to/model.cvc --out /tmp/trail_out --time 120 --seed 1

# Translate a .cvc model to DIMACS CNF + variable map:
trail cnf path/to/model.cvc --out /tmp/model.cnf --map /tmp/model.map

# Verify a characteristic solution against the .cvc model:
trail check path/to/model.cvc /tmp/trail_out/solution.txt

# Independently verify a collision JSON at specific round counts (SIMD SHA-256):
trail check-collision result.json 29 30
```

---

## 6. Workflow D — BLAKE3 Collisions & Differential Trails (`blake3/`)

```bash
# 1. Generate a twin-instance full 256-bit BLAKE3-R1 collision CNF:
python3 blake3/gen_blake3_cnf.py --mode collide --rounds 1 --len1 64 --len2 64 \
  --trunc-bits 256 --out /tmp/b3_r1.cnf

# 2. Solve with blake3_shaman (~0.07 s on 1 core, with automatic verify_model() check):
blake3/build/blake3_shaman --seed=1 --threads=1 /tmp/b3_r1.cnf > /tmp/b3_r1.out || test $? -eq 10

# 3. Independently verify the concrete BLAKE3-R1 collision against blake3_ref.py:
python3 blake3/gen_blake3_cnf.py --mode collide --rounds 1 --len1 64 --len2 64 \
  --trunc-bits 256 --out /tmp/b3_r1.cnf --verify-output /tmp/b3_r1.out

# 4. Search minimum-weight BLAKE3 differential trails (exact xdp+3 DFA + Lipmaa-Moriai xdp+2):
blake3/build/blake3_diff_opt --rounds 2 --max-weight 40 --threads 4 --time 60 --json-out /tmp/b3_r2_trail.json
```

---

## 7. Workflow E — SHA-3 / Keccak-$f[1600]$ Differential Trails (`keccak/`)

```bash
# Verify 24-round NIST FIPS-202 reference, L^-1, and chi_5 DDT:
python3 keccak/keccak_ref.py

# Search for a low-weight 3-round Keccak-f[1600] differential trail (zero CNF cardinality counters):
keccak/build/keccak_shaman --r-trail 3 --w1-max 16 --w-tot-max 40 --timeout 30 --seed 1 --out /tmp/k3.json

# Search for Period-32 internal-differential trails for 6-round SHA3-256:
keccak/build/keccak_intdiff_shaman --timeout 60 --seed 1 --out /tmp/k6_intdiff.json
```

*(For standalone 5-round & 6-round SHA3-256 and 255-bit Pallas Poseidon-Orchard concrete collision solvers, see [`0xplemonade/hash-collision-solvers`](https://github.com/0xplemonade/hash-collision-solvers).)*

---

## 8. Workflow F — CUDA GPU Propagation & Schedule Mining (`gpu/`)

```bash
# 1. Exhaustive CPU reference verification (no GPU required):
make -C gpu test-cpu

# 2. Run GPU 4-bitplane Mapping A + Mapping B benchmark & parity check (set ARCH for your GPU):
make -C gpu ARCH=sm_89 test-gpu   # sm_61 (GTX 1070), sm_80 (A100/30xx), sm_89 (4090), sm_90 (H100), sm_120 (Blackwell)

# 3. Mine sparse SHA-256 differential message schedules across ALL rounds R = 16..64:
make -C gpu ARCH=sm_89 sha256_schedule_blaster
# Runs pure de-novo even if seeds.bin does not exist (60s budget):
gpu/sha256_schedule_blaster ./seeds.bin ./atlas_raw.json ./telemetry.jsonl 60.0
```

---

## 9. Workflow G — Soundness Auditing & Multi-Solver Cross-Checking (Always Do This!)

Because custom IPASIR-UP propagators and SAT encoders occasionally have subtle edge-case bugs, **never rely on a single solver's verdict for an important result**:

```bash
# 1. One-command multi-solver cross-check (shaman vs shaman --plain vs stock cadical + DRAT vs kissat vs z3 + build/audit):
python3 tools/crosscheck.py instance.cnf --audit --drat --timeout 60

# 2. Manual reason-clause audit on a single run:
build/shaman --expect=replay --audit=/tmp/reasons.dimacs instance.cnf
build/audit instance.cnf /tmp/reasons.dimacs
```

- Both `tools/crosscheck.py` and `build/audit` distinguish **pass (`0`)**, **failure (`1`)**, and **inconclusive (`3`)** (e.g., all solvers timed out, `--audit` had undecided clauses, or `drat-trim` was missing): incomplete checks never exit `0` or print `[PASS]`.
- Every `SAT` hit must pass independent reference replay (`--expect=collision`, `shamagic.py replay`, `trail check-collision`, `blake3_ref.py`, or `keccak_ref.py`).
- Every important `UNSAT` / impossibility claim must be confirmed with unmodified stock **CaDiCaL**, **Kissat** (with DRAT/`drat-trim` proof checking), and/or **Z3**.

---

## 10. Practical Playbook — Speeding Up Hard Searches, Mining `UNSAT`s & Divide-and-Conquer / MITM

### 10.1 Exploring Flags & Matching the Searcher to Your Problem
Every binary prints its full flag reference cleanly:
```bash
shaman --help
python3 tools/shamagic.py --help
python3 tools/crosscheck.py --help
trail --help
blake3/build/blake3_shaman --help
```
Pick the right searcher & heuristic combination rather than using default settings blindly:
- **Open / medium-step SHA-256 SFS (`20–26` steps):** start with `--ww-decide=2 --set stabilizeonly=1` (preset `ww-fixed` — often **10×–38× faster** than plain CaDiCaL or stock word-wise mode).
- **Sparse or dead-prefix-pruned cores:** try `--ww-decide=4 --ww-rearm --ww-prune-hyp --set stabilizeonly=1` (preset `ww-pruned`) and `--ww-msb-first` (preset `ww-msb`), or Mendel characteristic-first branching (`--decide=1 --decide-order=0`, preset `mendel-msb`).
- **Stalled single-thread runs:** switch to a multi-core portfolio pinned to physical cores (`--threads=8 --cores=0,1,2,3,4,5,6,7 --share=6` for clause-sharing seed diversity, or omit `--share` for diversified worker configs), or run a short multi-seed sweep (`shamagic.py factory ... --allow-open --seeds 1-32`) — heavy-tailed SAT runtimes mean the fastest seed is frequently **10×–100× faster** than the median!
- **Need fast in-memory sweeps / LNS without Nejati CNF overhead?** Use **`shamagic-rs`** (`--mode gc` or `--mode lns --free-active-w`) to build compact CNFs in ~6 ms in RAM and probe thousands of neighborhoods quickly.
- **Need signed-difference characteristics first?** Run **`trail-rs`** on `.cvc` models (`65–74 s` on 39-step SHA-256) before handing the resulting characteristic to `shamagic.py` / `shaman`.

### 10.2 Why Hunting `UNSAT`s (and UNSAT Cores) Dramatically Speeds Up Campaigns
Do **not** treat `UNSAT` as wasted compute — deliberate `UNSAT` probing is one of the highest-leverage ways to accelerate collision search:
1. **Prune dead subspaces in milliseconds:** Before burning hours searching for a concrete collision on a candidate message schedule or trail skeleton, run short time-capped `UNSAT` probes on tightened sub-windows (or fixed message words). Killing dead schedules early saves orders of magnitude of CPU time.
2. **Extract minimal `UNSAT` cores with `--assume=FILE`:** Pass candidate bit/word conditions via `--assume=FILE`. When `shaman` returns `UNSAT`, it prints the exact failing subset of assumptions on an `f ... 0` line — telling you *which* 2–5 bits actually caused the contradiction so you know exactly which constraint to relax!
3. **Mine forced invariants & lemmas with `--implied=FILE`:** Test hundreds of candidate 1-bit or 2-bit relations in a single warm solver call (`shaman --implied=cands.txt --implied-out=res.txt --conflicts=2000 instance.cnf`). Every clause marked `r` (root) or `i` (implied) is a **proven invariant** you can feed straight back into downstream solves via `--lemmas=FILE` or hard-pin in your JSON spec!
4. **Always cross-check surprising `UNSAT`s:** Whenever an `UNSAT` rules out a major family, confirm it with `python3 tools/crosscheck.py instance.cnf --audit --drat` so an encoder or propagator bug never silently discards a real solution.

### 10.3 Divide-and-Conquer, Meet-in-the-Middle (MITM) & Cube-and-Conquer
Monolithic end-to-end SAT encodings blow up exponentially as rounds increase. Break hard problems into smaller, independently checkable pieces:
- **Bijective dead-prefix pruning (`--first-step S0`):** If `W[0..S0-1]` are common across both lanes, prune steps `0..S0-1` out of the CNF (`shamagic.py build ... --first-step S0` removes ~30–50% of variables & clauses) and connect the chaining value / standard IV afterward (e.g., via single/double-claw neutral absorption or prefix MITM — see [`0xplemonade/sha2-double-claw`](https://github.com/0xplemonade/sha2-double-claw)).
- **3-stage split (Schedule → Active Core → Entry/Exit MITM):**
  1. Mine sparse message schedules first (`gpu/sha256_schedule_blaster` or a schedule-only `shamagic` spec),
  2. Solve the compact active compression core (`lo..hi`) with `shaman` / `shamagic-rs`,
  3. Match the entry prefix and quiet tail independently (free-start, semi-free-start, or MITM / claw lift on the free prefix words).
- **GPU Cube-and-Conquer pre-filtering (`gpu/gpu_trail_prop`):** Split a hard core into $3^k$ or $2^k$ assumption cubes on high-fanout backbone bits, filter them at **2–3.8 M cubes/s** on GPU (`Mapping B` 4-bitplane propagator), discard every dead cube immediately, and dispatch only surviving cubes to parallel `shaman` workers!

---

## 11. Workflow H — Fiber Oracle v1 Production Plugins & `--auto-plain`

`shaman` ships **6 production Fiber Oracle v1 plugins** (`make plugins-prod`, see [`../plugins/README.md`](../plugins/README.md)) plus `--auto-plain` for compact core CNFs that omit Nejati SHA-256 model headers:

```bash
# Build all 6 production plugins + blake3_shaman_fiber + run tests:
make plugins-prod
make -C blake3 build/blake3_shaman_fiber
make test-fiber-plugins

# Compact core CNF (no Nejati header) — fall back cleanly instead of exiting rc=2:
build/shaman --auto-plain --model core.cnf

# FUSE-R SFS closed-loop harvest preset (41r, 42r, 42r_b12 [xe=0xc10c0020], 43r_tmpl, 44r_tmpl):
python3 tools/gen_fuse_core_cnf.py --preset 42r_b12 --with-s1b -o /tmp/fuse_42r_b12.cnf
build/shaman --fiber-plugin build/libfiber_fuse_sfs_mitm.so \
  --fiber-args="tier1_mc=2048,tier2_mc=65536,min_fertility=-98.0,tier2_min_score=-94.0,max_cut_lits=512,export_jsonl=/tmp/fuse_cores.jsonl" \
  --fiber-ledger /tmp/fuse_ledger.jsonl --fiber-max-cut-lits 512 --time=60 /tmp/fuse_42r_b12.cnf
```

---

## 12. Workflow I — Round Modes, `(v, x)` Quotient-4BP, `KC-2`, & Optional `C3` Patch (`v0.5.0`)

`shaman v0.5.0` generalizes `(v, x)` `PairBit{f=v, g=0, d=x}` (`c q_word` / `c q_word_vx`) and shifted `R >= 40` solving (`c q_meta` / `c q_r40_meta` / `c q_xor` / opt-in `c q_mod_sigma`) behind a 3-axis CLI that keeps `R=39` solving bit-exact when omitted:

```bash
# Shifted R=40/41/42 Q-CNF with Kissat-parity CaDiCaL options, q_xor (2-core GE), DualTables cone, and EW conflict-only:
build/shaman --mode=auto --preset=prop --phase-init=protect_x --phase-release=first instance.cnf

# Turbo shifted mode (prop + --virt-conflict-only + carry-free v=0 default):
build/shaman --mode=auto --preset=turbo --phase-init=off instance.cnf

# Online adaptive Keratoconus (KC-2) phase sculpting with carry-free v=0 cavity preservation (opt-in; 0% overhead when off):
build/shaman --preset=prop --kc2=phase --kc2-probe=512 --kc2-epoch=2048 instance.cnf

# Low-overhead fast mode (2WL q_xor + deltas + cone/dual; disables bitslice/chain/ew):
build/shaman --preset=fast instance.cnf

# Explicit R=39 Quotient-11R bundle (zero R=40 CaDiCaL option leakage):
build/shaman --mode=r39 --preset=r39-m9 r39_instance.cnf

# Kissat --plain --phase=0 parity baseline with physical in-memory literal flip:
build/shaman --preset=plain --phase-init=protect_x instance.cnf
```

| Flag Group | Options | Notes |
|---|---|---|
| Round mode | `--mode=auto\|r39\|r40\|r41\|r42\|sfs\|generic`, `--sha-mode=...`, `--rounds=1..64` / `-r R`, `--shift=-1..24`, `--kick-bit=-1..31` | `--mode=auto` inspects `Me9_cf`, `order`, `c q_meta`/`c q_r40_meta`, and descending `Maj_{17+s}/Ch_{17+s}` |
| Presets | `--preset=default\|plain\|fast\|prop\|focused\|turbo\|r39-m9` (plus legacy `--r40-preset[=...]`) | `prop`/`focused`/`turbo` set `phase=0, target=1, rephase=1, walk=0, inprocessing=0, chrono=1` (+ `stabilize=0` on `focused`, `--virt-conflict-only` on `turbo`), default `--ew-conflict-only` on shifted `R>=40`, and pass `extreasontier3=8` best-effort |
| Phase init / `KC-2` | `--phase-init=off\|protect_x\|all_flip\|kc2`, `--phase-release=first\|0\|N`, `--kc2=off\|phase\|full`, `--kc2-probe=C`, `--kc2-epoch=E`, `--kc2-preserve-v0`/`--kc2-v-flip`, `--kc2-px-lock`, `--kc2-px-release=N` | `KC-2` uses damped root BP + carry-free `v=0` preservation + excess `r_x - r_v` hostility switching |
| Propagator toggles | `--[no-]r3max-xor`, `--[no-]r3max-xor-ge`, `--[no-]shift-cone`, `--[no-]dual-closure`, `--[no-]mod-sigma`, `--[no-]ew-conflict-only`, `--[no-]ew-bwd-local`, `--[no-]virt-conflict-only` | CLI flags always override presets; `c q_xor` is verified against raw CNF via `R3MaxXorProp::verify_against_cnf`; `--mod-sigma` is opt-in (default off) |
| Optional `C3` patch | `WITH_EXTFAST=1 scripts/fetch-deps.sh` (see [`../patches/README.md`](../patches/README.md)) | Zero-alloc `gtab` glue + `extreasontier3` + `extminreasons` (keep `extminreasons=1`); stock CaDiCaL 3.1.0 stays default |

### Optional `R=40..42` Tools & `libfiber_r40_r3max.so`
```bash
# Self-test generic R=40..42 comment-only tools (zero external fixtures required):
python3 -O -B tests/test_r40_tools.py -v

# Optionally attach derived c q_delta lines or c fiber_* trunk/trigger annotations:
python3 tools/attach_r40_deltas.py --in instance.cnf --out instance_deltas.cnf
python3 tools/attach_fiber_r40_trunks.py --in instance.cnf --out instance_fiber.cnf
build/shaman --preset=prop --fiber-plugin build/libfiber_r40_r3max.so --fiber-max-cut-lits 256 instance_fiber.cnf
```
