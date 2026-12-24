# Changelog

All notable changes to `shaman` are documented in this file.

## [0.3.2] - 2026-12-24

### Added
- **Exact R=39 Coupled Modular & Bit-Automaton Propagators (`src/shaprop.hpp`, `src/shaprop.cpp`, `src/model.hpp`, `src/model.cpp`, `src/main.cpp`):** All strictly opt-in (`0.00%` overhead when omitted) and structurally auto-gated on verified CNF model equations before activating:
  - **`--r10ab-only` / `--m9-r10-prop` / `--m9-cb-decide`:** Synthesizes verified eliminated modular-delta relations (`R10ab` eliminating `E10`, `R11ab` eliminating `E11`, `R12ab` eliminating `E12`), an exact 128-state bit-parallel `M9 <-> R10 (dA6=0) <-> Ma9 <-> R13` automaton, and an optional bounded LSB-to-MSB `E9L` + `Me9_cf` `cb_decide` priority heuristic.
  - **`--f1-r12-dfa` / `--f1-conflict-only`:** Exact 1-byte (8-state, max 5 live) `dE10`-coupled existential Step-12 `Ch` DFA propagator with an optional forward-only conflict fast path.
  - **`--dw27-prop` / `--dw27-conflict-only`:** Exact 336-state coupled `dW19 + s0(W12) + dW27` (`ds0(W12) == ds1(W16)`) bit-automaton propagator enforcing exact Step-27 schedule closure.
  - **`--r18-dfa` / `--r18-conflict-only`:** Exact Step-18 coupled `dA18 == H` + `dE18 == 0` bit-level DFA propagator (Sub-DFAs 1A/1B/1C preserving 3-element pair masks across `Maj_18`, `Ch_18`, `S1_18`, `A14`, and `E14` in a coupled fixed-point loop).
  - **`--m9-exact-2048` / `--m9-exact-conflict-only`:** Exact 256-byte (`32 x uint64_t`) 2,048-state factored `M9` tuple bitset propagator coupling all 4 core `M9` equations (`E9`, `A9`, `Me9_cf`, `Ma9_cf`, `S1_9`, `S0_9`, `W16`, `Flg31_ch9`, `Flg31_maj9`) with `R13`, `S1_10(E9)`, and `S0_10(A9)`.
- **Standalone C++ Propagator Soundness Suite (`tests/test_r39_propagators.cpp`, `Makefile`):** Exhaustive + 90,000+ fuzz verification covering all 2,048 `M9` states, `R18-DFA` Sub-DFAs 1A/1B/1C, and random partial-mask projections (`0` false kills, `0` false prunes, `0` missed invalid states), wired into `make test`.

## [0.3.1] - 2026-12-23

### Changed
- **Auto-detect `SHAMAN_CADICAL_V25` (`Makefile`):** Automatically enables `-DSHAMAN_CADICAL_V25` (`--sha-carry-phase`, `--automod-g3m1`) whenever `$(CADICAL)/src/automod_v25.hpp` is present, while preserving stock CaDiCaL 3.1.0 builds when unpatched.
- **`WITH_V25=1` dependency & release bundles (`scripts/fetch-deps.sh`, `.github/workflows/release.yml`):** Added `WITH_V25=1` to `scripts/fetch-deps.sh` and enabled it in `release.yml` so prebuilt Linux CPU release tarballs ship with `--sha-carry-phase` and `--automod-g3m1` compiled in out of the box.

### Fixed
- **All-8 `D12S` acceptance (`tools/verify_r40_universal.py`):** Stopped pinning a single `d12` when a multi-fiber sidecar enables `all8_d12s_free` / `free_d12` / `exact_dw=false`, keeping strict `F4_VALID_D12_SET` and exact `t=28` enforcement across all 8 valid `D12S` outputs.

## [0.3.0] - 2026-12-23

### Added
- **Lean `4.35.0` formal proofs (`proofs/`, verified offline with `leap --offline --wfail lean`, zero `sorry` / `native_decide` / `bv_decide`, standard axioms only):**
  - `proofs/Sha256R40F4Cardinality.lean`: exact characterization and constructive bijection `(Bool × Bool × Bool) × BitVec 29 ≃ BitVec 32` proving `|F_4| = 2^29` for all 8 legal `dW[12]` outputs under `dW[4] = 0x80000000`.
  - `proofs/Sha256R40S8Bijection.lean`: end-to-end 8-round `S_8`-steering two-sided inverse bijection (`run8` / `steer8`) over `BitVec 32` plus message-schedule cancellation identities (`t=18`, `t=21`, `t=27`) and FIPS-180-4 round-0 checks.
  - `proofs/Sha256R40CollapseAnatomy.lean`: 13 `BitVec 32` collapse theorems covering the `S_14` 3-D GF(2) affine plane and 1-bit `mm_top_k14` collapse, `ALL_3072` `TU_14` carry-bit invariants on both rails, `WP[16]` bit-13 flip, 128-hub 7-D affine binary primes with exact `11 / 1,024` survival count, and bit-0 signed-diff DFA collapse.
- **Standalone R=40 FIPS-180-4 verification & test suite (`tools/`, `tests/`):**
  - `tools/fips_verify_r40.py`: zero-`assert` (`python3 -O` safe) standalone unmodified FIPS-180-4 verifier with multi-fiber `t=27` selector validation, exact `W[0..3]` rewind, and true `CV_1` 40-round compression replay.
  - `tools/verify_r40_universal.py`: zero-`assert` universal R=40 verifier supporting Modes A/B/C and legacy `R=12`, SHA-256-pinned sibling `fips_verify_r40.py` loading, `ALL_3072`/`BEST21_128` checks, multi-`d6` twin pairs, arbitrary `K=128/256/512+` selector widths, and exact GF(2) carry-path DP counting for realized `F_6`, `S_15`, `S_25`, and `g_honest`.
  - `tests/test_verify_r40_universal.py`: 24 self-contained unit tests covering both verifiers with zero external fixtures, running cleanly under both `python3 -m pytest` and `python3 -O -m pytest`.
- **Parity Union-Find cube-clause distiller (`tools/uf_distill_miner.cpp`):**
  - Standalone C++17 backtrackable Parity Union-Find + Quine-McCluskey exact `2^k` cube-to-clause prime distiller (`make uf_distill_miner`), compiled cleanly with `-std=c++17 -O3 -Wall -Wextra -Werror`.
- **Mixed Nejati + `c q_*` directives (`src/model.hpp`, `src/model.cpp`):**
  - Refactored `c q_*` parsing into `apply_q_directives`, adding `c q_add` (2..5 operands, real or `VIRT` carries, optional `T_word`), `-5` virtual free carry code, `is_q` verification/queue tracking, and `adder arity > 5` bounds checking.

### Changed
- **Propagator hot-path & joint-coupling improvements (`src/shaprop.hpp`, `src/shaprop.cpp`):**
  - Specialized `notify_assignment_fast` and `notify_backtrack_fast` templates and added singleton/popcount-ordered fast paths in `delta_step_fwd` and delta backward filtering.
  - Improved `joint_mc` / `joint_delta` correctness and speed: ensure `cdirty[aid].bneed` is up to date before reading `cs.A`, scan open bits via `j_open` bitmask, precompute `P_wo[m]` once per touched column, add `nm == 1` fast paths, tighten early exits using `cs.A` / `ds.A`, and guard `conflict_joint_mc` against empty `true_lits` on unconditional conflicts when `trail_sz > 0`.
  - Added diagnostic `c note:` hints in `src/main.cpp` when `--gauss` has 0 XOR systems or `--w-elim` has 0 delta relations, and moved `fiber_eng.start_workers()` before wall-time start.
  - Filtered virtual constant pair bits (`pb_one`, `pb_u`, `pb_n`) out of propagator `use` lists in `src/model.cpp`.
- **BLAKE3 differential optimizer (`blake3/blake3_diff_opt.cpp`):**
  - Default worker `phase` to `0` to avoid inflated free `xdp+2` weight-variable counts.
- **Metadata & build (`Makefile`, `CITATION.cff`, `README.md`):**
  - Wired `uf_distill_miner` target and `test_verify_r40_universal.py` into `Makefile`, and bumped release version to `0.3.0`.

## [0.2.0]

- Added Fiber Oracle v1 `dlopen` plugin ABI, async Tier-2 engine, 3 production plugins (`fiber_sha256_w45_v65`, `fiber_blake3_r3_h78`, `fiber_fuse_sfs_mitm`), `--auto-plain`, `blake3` signed-3/decoupled builders, parser hardening, and GPU/tool upgrades.

## [0.1.0]

- Initial public release of `shaman`, `shamagic`, `shamagic-rs`, `trail-rs`, `blake3/`, `keccak/`, `gpu/`, and Lean 4 soundness proofs.
