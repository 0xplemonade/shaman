# Changelog

All notable changes to `shaman` are documented in this file.

## [0.7.1] - 2026-12-28

### Changed
- **CaDiCaL `rel-3.1.0` -> `rel-3.1.1` (`scripts/fetch-deps.sh`, `patches/`):**
  - Bumped pinned CaDiCaL checkout from `6b3d70b9ce00ecbce3f829bab76d185f0e92618c` (`rel-3.1.0`) to `601d873c26b9061c6f35a5a39d59a18ed175010e` (`rel-3.1.1`), updating both optional patches (`patches/cadical_automod_v25.patch` 449 lines, `patches/cadical_ext_reason_fast.patch` 150 lines) cleanly with zero fuzz and byte-identical application in either order.
  - Preserves CaDiCaL `3.1.1`'s `before < stats.enlarge` pointer-refresh fix across `learn_external_reason_clause` in `src/minimize.cpp` and `src/shrink.cpp` (resolves `3.1.0` dangling `Var`/`Flags` reference use-after-free).
  - Inherits upstream `3.1.1` fixes: incomplete SAT model output under default `modelalllits=0` (`7/7` invalid models in `3.1.0` A/B controls -> `0` failures in `3.1.1`), removal of quadratic `activating_all_new_imported_literals()` in `External::add`, `extprop.cpp` guards (`observe_change_allowed`, `cb_check_found_model`, `enlarge_zero(relevanttab, vsize)`), `melt()` guard, and static `citten.c` symbol clash fix.
  - Measured throughput gains vs `3.1.0` (single-core A/B, `0` false UNSATs, `0` disagreements): standalone DIMACS `UNK` conflict rate `+11.6%` (`11,364 -> 12,685 c/s` stock; `+7.0%` patched) and `blake3_shaman` IPASIR-UP conflict rate `+10.8%` stock (`5,255 -> 5,820 c/s`) / `+19.6%` patched (`5,006 -> 5,989 c/s`).

### Added
- **Opt-in `--strict-set` CLI validation (`src/main.cpp`, `ac017fe`):**
  - Strictly validates `--set NAME=VALUE` when `--strict-set` is passed (order-independent relative to `--set`): strict `strtol` parsing (rejects `atoi` garbage and leading whitespace), `true`/`false` literals for verified `0..1` boolean options (including `forcephase`, excluding `0..2` options `chrono`, `rephase`, `backbone`, `glueassumptions`, `factorxor`), scratch CaDiCaL read-back for unknown/clamped options, dead-combo rejection, and silent-surprise warnings. Legacy `--set` stays 100% unchanged by default.

### Fixed
- **`--daemon-shm` worker hardening (`src/main.cpp`, `ac017fe`):**
  - Added acquire fence plus post-read `fwd_cl_ready` and `fwd_cl_write_idx` verification on `fwd_clauses` reads to prevent torn `CompactClause` injection into `S->add()` on ring wrap.
  - Forced NUL termination when copying `bb->hdr.sat_out_dir` and checked `snprintf` return for `cr.model_path`.
  - Added `worker_id < 0` and `st_buf.st_size < 0` guards, `uint64_t` span/step bounds in `BridgeMap::init`, `max_learn` clamp before `* 2`, `int64_t` step/conflict-limit handling, checked `S->set("glueassumptions", 1)`, and `(m4 & model.base[pid]) == 0u` constant-contradiction checks in cube translation.

## [0.7.0] - 2026-12-28

### Changed
- **`shamagic-rs v0.2` (`shamagic-rs/`, `0bb0493`):**
  - **Soundness & FFI fixes (`src/cadical.rs`, `src/encoder.rs`, `src/gc2bit.rs`, `src/hybrid_cnf.rs`, `src/main.rs`, `src/sha256.rs`):** Fixed buffered assumption leakage on early exit, sticky conflict-limit clearing (`-1`), seed handling (`sanitize_seed` / `mix_seed` without negative-seed clamping), `Duration::MAX` / `stop`-flag termination, complete 16-mask `assume_bit_mask`, entry-state freezing, `StateMark` `dirty_q`/`cur_depth` preservation, `prop_add` backward narrowing (`allow_o_bwd` + `DIV6`/`MOD6` LUTs), Parity UF dirty-propagation fixpoint, `hybrid_cnf` clause-body scanning / unterminated-clause / variable-collision checks, safe `MASK_ALL` default when `--spec` is omitted, strict 8/8-word exit verification, tri-state `SearchResult { Sat, Unsat, Unknown }`, and atomic output writes.
  - **Build hardening (`build.rs`):** Added ELF architecture-parity checks and GCC slim-LTO (`__gnu_lto_slim`) detection (`-fuse-ld=bfd` compatibility) when linking `libcadical.a`.

### Added
- **`shamagic-rs v0.2` (`shamagic-rs/`, `0bb0493`):**
  - **Expanded `R=40..64` support (`MAX_ROUNDS = 64`):** Non-aliasing `NUM_WORDS = 776` `gc2bit` layout, explicit `ExitMode` (`FullState8`, `OpenTail`, `ExitAEOnly`) and `EntryMode` (`SharedCv`, `PairCv`), dynamic per-`W[16]` `dW[11]` schedule coupling, and GF(2) parity equations including verified `R42_05FE` `F_14` pop-2 XOR parities (`r42_05fe_f14_parity_eqs`).
  - **Parameterized `--uf-k 1|2|3|4` Parity Union-Find & tightening `check_hw_caps()`:** Undoable `GF(2)^k` / `AGL(k, 2)` parity/affine UF (`k = 1..4`) without LUT blowup.
  - **Generalized hybrid CNF expander (`--mode append-exp` / `--mode append-exp40`):** `R=40..64` (`nin=4..=7`, `OnceLock`-cached templates) with chaining (`16 -> 17 -> 18 -> ...`).
  - **Independent FIPS-180-4 verifier (`--mode verify-json`), built-in `R=42` presets (`r42-05fe-dyn11`, `r42-fuse30`, `r42-p7-free8`), and regression suite (`tests/v02_regressions.rs`):** 29/29 release regression tests covering FFI, encoder, `gc2bit`, `hybrid_cnf`, `sha256`, CLI, presets, and `verify-json`.

## [0.6.0] - 2026-12-28

### Added
- **SHA-256 R=42..45 Zero-Ordinal 2-Bit-Partner & Fiber-Pruning Toolkit (`tools/sha256_zero_ordinal_2bit.py`, `tests/test_sha256_zero_ordinal.py`):**
  - Exact pure-stdlib `O(w)` carry-automaton + bidirectional `(z, u)` unit propagation + GF(2) coset counter/enumerator for `sigma_0` / `sigma_1` modular differentials (`ds_k(x, d) == t`).
  - Zero-ordinal `T = -(img_s1[a] + img_s1[b])` generator (26 unique nonzero targets), exhaustive signed-weight-<=2 `dW_7` partner discovery (including carry-ripple partners), cousin sweep (`--discover-cousins`), and verified built-in presets `R4106_v6` (`|F_6| = 18,112`) and `R42_05FE_0137` (`|F_6| = 38,912`, 4 core 2-bit `dW_7` partners summing to `272,696,576`, `F_14` 2x256 witness; credits Jeremy Benisek `@Jbenisek`, HashSmash `3fc7350c`).
  - Clean-room GF(2) affine-hull extractor/pruner, progressive bit-pinning scheduler, and contiguous low-bit `pin_mask`-validated bucketed `(W_16, W_17)` pair-pinning helpers (conceptually aligned with `arXiv:2612.35824` and `ePrint 2026/3595`).
- **BLAKE3 Exact 9-State `xdp3+` & T-Family / `cv[5]*` Tooling (`blake3/xdp3_exact9.py`, `blake3/t_family_cv5.py`, `tests/test_blake3_v06.py`):**
  - Exact 9-state `(c0, c1) in {0,1,2}^2` `xdp3+` transition table and witness-backed pure-Python DIMACS CNF builder (`0` FN / `0` FP vs exhaustive brute force, eliminating ~3.75% naive carry-difference `dc in {-2..+2}` false positives at 4-bit width).
  - R=3 / R=4 final-round triangle-motif (`48` matches each) and looser `<= 3` G-call support scanners (`242` R=4 matches, including `[3, 7, 10, 14]`).
  - Algebraic T-family `(ka, kb, rx)` generator, exact `R0_C1` (`counter_hi`) identity helper `cv[5]* = rol32(b1*, 12) ^ c1*`, and preset bank (`REF_c2`, `N_1d30_22b0`, `S2_0efd_1101`, `hip05_19a9`, `hip05_010`) with `embedded_witness_verified=True` on the embedded 512/512-bit `hip05_010` witness verified by `verify_preset_witness()`.
- **BLAKE3 CLI Preset (`blake3/blake3_shaman.cpp`):**
  - Added `--preset=b3-best` (expands to `--sat --keep=4 --no-ww-sparse-msg`), `--help`/`-h` usage output, preset echo banners, and proper `--ww-sparse-msg` override reset for `--threads > 1`.
- **Keccak-f[1600] / SHA-3 Period-32 Linear-Structure & R-2 Min-Weight-4 `chi5` Helper (`keccak/keccak_p32_lin_struct.py`, `tests/test_keccak_p32_lin.py`):**
  - Period-32 internal-differential symmetry checkers, `DRC32` iota-defect tracking, and exact 32-bit half-state propagation cross-checked against `keccak/keccak_ref.py`.
  - Rate-constrained affine linear-structure subspace builder for SHA3-224/256/384 (raw, zero-defect padded, and Round-1 theta-suppressed; conceptually inspired by Lin, Cui, Qin, Dong, `ePrint 2026/3635`).
  - Exact 5-bit `chi` DDT weight profiler, Quine-McCluskey minimized `chi5` CNF clause templates, and penultimate-round (`R-2`) min-weight-4 DIMACS CNF exporter (injecting `iota_{R-3}` via `DRC32[target_round - 1]` when `include_transition_round=True`) with `R=5/6/7` diagnostic CLI.

## [0.5.0] - 2026-12-27

### Added
- **Native `(v, x)` `PairBit` Support (`src/model.hpp`, `src/model.cpp`, `src/shaprop.cpp`, `tests/test_vx_pairbit.cpp`):**
  - Accepts `c q_word` entries with `fv[j] > 0 && gv[j] == 0 && dv[j] > 0` (`base = M_ALL`, masks `0x6`/`0x5`/`0xA`), plus `c q_word_vx` sugar, `c q_meta`/`c q_r40_meta`, `c q_xor`/`c q_xor_atom`, and opt-in `c q_mod_sigma`.
  - Added joint `(copy=0, copy=1)` canonicalization in `verify_model()` and exhaustive `(v, x)` soundness suite `tests/test_vx_pairbit.cpp`.
- **Exact Audited `R3MaxXorProp`, Universal Kick-Bit `R40ConeProp`, and `TopoPrior` (`src/r3max_prop.hpp`, `src/r3max_prop.cpp`, `tests/test_r3max_xor.cpp`):**
  - `R3MaxXorProp`: 2-core peeling + zero-alloc online small-block GF(2) Gauss-Jordan elimination, split `2WL`/`GE` propagation, and `verify_against_cnf()` certification.
  - `R40ConeProp`: L1-compact `DualTables` for `DUAL_R_{17+sh}`, forward-only `explain_dual`, 3-bit `dirty_mask_` with `O(1)` parity completion, static `xA[16+sh]==0 && xE[16+sh]==0` certification inside `certify_s17_closure()`, generalized single-bit kick `b in {0..31}` thinning-cone + 3 zero-carry gates (`sh in {0..24}`, `R <= 64`, explicitly guarded on active rotation taps), and opt-in `--mod-sigma` incremental 32-bit carry-length propagator for `c q_mod_sigma`.
  - `TopoPrior`: opt-in topography-guided phase & priority loader (`--topo-prior`, `--topo-phase`, `--topo-decide`, lifted to `R <= 64`).
- **Online Adaptive Keratoconus (`src/kc2_adaptive.hpp`, `src/kc2_adaptive.cpp`, `tests/test_kc2_adaptive.cpp`):**
  - Opt-in `--kc2=off|phase|full` (`--kc2-probe`, `--kc2-epoch`, `--kc2-preserve-v0`/`--kc2-v-flip`, `--kc2-px-lock`, `--kc2-px-release=N`) with Stage 1 root damped BP, carry-free `v=0` cavity preservation, Stage 2 LBD-weighted excess hostility (`r_x - r_v`) regime switching (`SPARSE_CONE` <-> `ISOTROPIC_CONE`) with Zone-C `x`-var protection and `cur_level > 0` / `!lim.empty()` restart guards, and Stage 3 shallow pinch-burst.
- **Generic 3-Axis Round Modes, Runtime Profile Aliases & Solver Presets (`src/round_profile.hpp`, `src/round_profile.cpp`, `src/main.cpp`, `tests/test_round_profile.cpp`):**
  - Added `--mode=auto|r39|r40|r41|r42|sfs|generic`, `--sha-mode=auto|r39|r40|r40-px|r40-b31|r41|r41-fuse28|r42|r42-fuse29|r43..r64|sfs|sfs-40..sfs-64|generic`, `--rounds` / `--sha-rounds` / `-r`, `--shift`, `--kick-bit` (properly forwarded through `PropOptions` into `R40ConeProp`), `--mod-sigma` / `--no-mod-sigma` (default off), `--preset=default|plain|fast|prop|focused|turbo|r39-m9`, `--phase-init=off|protect_x|all_flip|kc2`, `--phase-release=first|0|N`, shifted-mode 4-way portfolio diversification (`--threads > 1`), and legacy `--r40-*` aliases.
  - Presets `fast`/`prop`/`focused`/`turbo` configure Kissat-parity CaDiCaL options (`phase=0, target=1, rephase=1, walk=0, inprocessing=0, chrono=1`; `stabilize=0` on `focused`; `--virt-conflict-only` on `turbo`) and pass optional `extreasontier3=8` best-effort (`extminreasons=1` kept default); `plain` uses `target=0, rephase=0, walk=0` and physical in-memory literal flips (guarded by `!have_model && !fiber_active && learned_path.empty()`).
  - Auto-detection explicitly handles `order=39` / `< 40` CNFs without `Me9_cf` (zero `sh=` or `R=40` preset leakage) and scans `Maj_{17+s}/Ch_{17+s}` descending for multi-shift `R >= 41` CNFs.
- **Optional CaDiCaL 3.1.0 Fast-External-Reason Patch (`patches/cadical_ext_reason_fast.patch`, `patches/README.md`, `scripts/fetch-deps.sh`, `scripts/build-release.sh`):**
  - Opt-in `WITH_EXTFAST=1` (`gtab[lvl]` zero-alloc glue, `extreasontier3`, `extminreasons`), 100% disjoint from `cadical_automod_v25.patch` with zero `cadical.hpp` changes; stock unpatched CaDiCaL 3.1.0 remains the default build.
- **Fiber Oracle Plugin & Generic `R=40..42` Tools (`plugins/fiber_r40_r3max.cpp`, `tests/test_fiber_r40_r3max.cpp`, `tools/attach_r40_deltas.py`, `tools/attach_fiber_r40_trunks.py`, `tests/test_r40_tools.py`):**
  - Added thread-safe `build/libfiber_r40_r3max.so` (`plugins-prod`) supporting `R=40/41/42`, `DUAL_R_{17+sh}`, `T1_A==T1_E`, `r=16+sh`, `b=31` cone/Gates 1–3 (full 32-bit `xA/E[16+sh]==0` tap guard), `F_{16+sh}`/`F_{25+sh}`, and cooperative-cancel Tier-2 scanning (`i = 16 + sh` expansion).
  - Added self-testing `attach_r40_deltas.py`, `attach_fiber_r40_trunks.py` (self-contained synthetic `R=40/41/42` `--self-test`), and `tests/test_r40_tools.py`.

### Fixed
- **64-Bit Seed Handling & CaDiCaL `[0, 2e9]` Clamping (`src/main.cpp`):** Replaced `atoi()` seed parsing with strict `uint64_t` validation (decimal or `0x`-hex) and SplitMix64 folding above `2,000,000,000` across single-thread, `--threads`, `--daemon-shm`, `--bench-cubes`, and `--bench-cnfs` (100% bit-exact for `0 <= seed <= 2,000,000,000`).
- **BLAKE3 Sub-Makefile Link Dependencies (`blake3/Makefile`):** Added `r3max_prop.o` and `kc2_adaptive.o` to `SHAMAN_OBJS` so `blake3_shaman` and `blake3_shaman_fiber` link cleanly.
- **Cube-Reset & Learner Forwarding (`src/shaprop.cpp`, `src/main.cpp`):** Reset `kc2_eng`, `r40_px_locked`, and `r40_need_unphase` cursors cleanly in `on_new_cube()`, prevented `px_release_confl` from overriding `KC-2` phase updates, and forwarded `LearnedDump` clauses to `ShaProp::on_learn_clause()` when `--learned=FILE` is combined with `--kc2` or `--seismic-*`.

### Changed
- **Propagator Hot-Path Speed-Ups & Granular Controls (`src/ew_adder.hpp`, `src/shaprop.hpp`, `src/shaprop.cpp`, `src/main.cpp`):**
  - Added `LO_5X5`/`HI_5X5`/`P_1_6` + `2x2` `ew_step_bwd` fast paths, `opt.chain`-gated `pb_add`/`addq_buf` allocation, `fast_notify_ok` with `use_ew`/`r3max`/`kc2`, `r3max_has_extra_obs` deduplication, and `std::swap` clash preemption in `cb_propagate()` (preserving `clear_queues()` re-dirty invariants).
  - Added `--ew-conflict-only` / `--no-ew-conflict-only` (defaulted on for shifted `R >= 40` `prop`/`focused`/`turbo` presets only), `--ew-bwd-local` / `--no-ew-bwd-local`, and `--virt-conflict-only` / `--no-virt-conflict-only`.
  - Kept `run_adders()` before `run_deltas()` in `cb_propagate()` to preserve bit-exact `R=39` solving parity.
- **Build, CI & Metadata (`Makefile`, `blake3/Makefile`, `.github/workflows/ci.yml`, `.github/workflows/release.yml`, `CITATION.cff`, `README.md`, `docs/USAGE.md`, `plugins/README.md`):**
  - Wired `build/test_vx_pairbit`, `build/test_r3max_xor`, `build/test_kc2_adaptive`, `build/test_round_profile`, `build/libfiber_r40_r3max.so`, `build/test_fiber_r40_r3max`, `tests/test_r40_tools.py`, and `WITH_V25=1 WITH_EXTFAST=1` patch testing into `Makefile` and CI; bumped version to `0.5.0`.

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
