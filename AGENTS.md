# `AGENTS.md` — Guide for AI Coding Agents Working in `shaman`

This file explains how an AI agent should navigate, build, test, and contribute safely to **`0xplemonade/shaman`**.

---

## 1. Repository Map (Read This First)

Start with [`README.md`](README.md), [`docs/USAGE.md`](docs/USAGE.md), and [`docs/BUILDING.md`](docs/BUILDING.md), then jump straight to the component relevant to your task:

| Path | What It Contains | Primary Language / Build |
|---|---|---|
| `src/` | Core SHA-256 IPASIR-UP 4-bit pair-domain propagator (`pairtab`, `ew_adder`, `model`, `shaprop`, `wordwise`, `wavefront_mcao`, `seismic_optics`, `carry_knife`, `bangbang_switch`, `pincer_*`, `spectral_prior`, `sha_nnue*`, `weightcraft_*`, `g4_shm_blackboard`, `automod_v25`, `main`) linking stock CaDiCaL 3.1.0 | C++17 (`make`) |
| `ml/` | Reproducible PyTorch/JAX training, distillation, C++17 INT8 header export, and zero-label Energy-GRPO / ReST-EM self-play pipelines for `SHA-NNUE-CF`, `WeightCraft v1/v2`, and `DualPrior v2` | Python 3 (PyTorch / JAX) |
| `patches/` | Optional 438-line `cadical_automod_v25.patch` adding `--automod-g3m1` & `--sha-carry-phase` to stock CaDiCaL 3.1.0 (`make SHAMAN_CADICAL_V25=1`) | Unified diff |
| `blake3/` | BLAKE3 (`R=1..7`) ARX port reusing `src/{pairtab,shaprop,wordwise}` (`blake3_shaman.cpp`) + incremental `xdp+3`/`xdp+2` trail optimizer (`blake3_diff_opt.cpp`) + CNF generators (`gen_blake3_cnf.py`, `gen_blake3_diff_cnf.py`, `blake3_ref.py`) | C++17 + Python (`make -C blake3`) |
| `keccak/` | SHA-3 / Keccak-$f[1600]$ IPASIR-UP differential & Period-32 internal-differential trail solvers (`keccak_shaman.cpp`, `keccak_intdiff_shaman.cpp`, `keccak_ref.{c,py}`) | C++17 + C11 + Python (`make -C keccak`) |
| `tools/` | `shamagic.py` (auto-CNF CLI wrapping `pairspec.py` + `prune_firststep.py`), `quotient_cnf.py` (T1-eliminated zero-spine Quotient-4BP CNF builder & selftest), `crosscheck.py` (multi-solver SAT/UNSAT cross-checker), `bench_solvers.py` (head-to-head PAR-2 solver benchmarker), `sha256_exact_energy.py` (exact integer FIPS-180-4 4BP cavity energy in JAX + pure Python), `audit.cpp` (independent reason auditor), `fix_characteristic.py` | Python 3 + C++17 |
| `shamagic-rs/` | Pure-Rust (zero external Cargo deps) in-memory dual-lane SHA-256 GC SAT encoder, rollbackable 2-bit Parity UF (`gc2bit`), and hybrid CNF extender | Rust (`cargo build --release`) |
| `proofs/` | Pure-kernel Lean 4 (`0 sorry`, `0 bv_decide`, `0 native_decide`) proofs for `shamagic-rs` 2-bit Parity UF, SHA-2 Quotient/`T1`-elim/dead-prefix/zero-spine bijections, R=40 `r40-003` Quotient & `--w-elim`/`--dual-e2`/`--elim-e2` + 10R 3-bit obstruction, and BLAKE3 R2 MSB eraser | Lean 4 (`lean proofs/*.lean`) |
| `trail-rs/` | Rust signed-difference characteristic searcher reading `.cvc` models directly + SIMD SHA-256 `check-collision` & `replay` verifiers | Rust (`cargo build --release`) |
| `gpu/` | Header-only CUDA/C++17 4-bitplane propagator (`sha256_4bp.cuh`), Mapping A + B benchmark (`gpu_trail_prop.cu`), exhaustive CPU verifier (`verify_cpu_ref.cpp`), `R=16..64` CUDA schedule blaster (`sha256_schedule_blaster.cu`), and `gpu/research/` (7 standalone CUDA research kernels) | CUDA + C++17 (`make -C gpu`) |
| `heuristics/` | 17 premade heuristic presets (`presets.json`, incl. `wc-v2`, `nnue-adaptive`, `wc-v2-nnue`) and zero-C++ phase-hint template (`example_phase_gen.py`) | JSON + Python |
| `docs/` | `USAGE.md` (user guide), `BUILDING.md` (prerequisites, PGO, LLVM BOLT, CPU/GPU arch porting), `HEURISTICS.md` (custom decision heuristics), `core-rs/` (pure-Rust 4BP CDCL solver design specs) | Markdown |
| `tests/` | Brute-force `test_pairtab`, differential `test_wordwise` (against MIT `tests/ww_ref/`), `test_ww_prop`, `test_neural_heuristics` (SHA-NNUE-CF + WeightCraft v1/v2), `test_pairspec.py`, `test_wrappers.py`, and fixture `tests/data/sfs20_seed1.json` | C++17 + Python |
| `examples/` | Small self-contained SHA-256 & BLAKE3 demos (`sfs16_firststep_demo.json`, `sfs20_demo.json`, `r39_sfs_collision.txt`, `blake3_r1_full256_witness.json`) | JSON / Text |
| `scripts/` | `fetch-deps.sh` (fetches CaDiCaL 3.1.0 + optional Nejati/espresso/data into ignored `third_party/`), `build-release.sh` (multi-CPU & multi-GPU release packager) | Bash |

### Companion Repositories (Do Not Bloat `shaman` With These)
- **Bulk trail maps, schedule champions & witnesses** → [`0xplemonade/hash-trail-atlas`](https://github.com/0xplemonade/hash-trail-atlas)
- **Standalone algebraic/non-SAT collision solvers (SHA3-256 R=5/R=6, Poseidon-Orchard)** → [`0xplemonade/hash-collision-solvers`](https://github.com/0xplemonade/hash-collision-solvers)
- **Machine-checked Lean 4 proofs (`0 sorry`)** → [`0xplemonade/hash-collision-frontier`](https://github.com/0xplemonade/hash-collision-frontier) & [`0xplemonade/sha2-double-claw`](https://github.com/0xplemonade/sha2-double-claw)

---

## 2. Git, Branch & Repo Hygiene Rules

- **No `t3/*` or harness-prefixed branches:** Never create, push, or merge `t3/*` (or other tool/session-prefixed) branches in this repository. Work cleanly on `main` or descriptive feature branches (e.g., `feat/avx512-pairtab`, `fix/wordwise-carry`).
- **Never commit generated artifacts:** Keep `third_party/`, `build/`, `blake3/build/`, `keccak/build/`, `dist/`, `target/`, `*.cnf`, `*.out`, and `__pycache__/` untracked.
- **No unlicensed vendoring:** Do not vendor external solvers or unlicensed code into the repo. Fetch pinned dependencies via `scripts/fetch-deps.sh`, and record any permissively licensed (MIT/Apache-2.0/BSD) vendored test snippet in `THIRD_PARTY_LICENSES.md`.
- **No local paths or secrets:** Never commit absolute local paths, machine hostnames, IPs, credentials, or private campaign data.

---

## 3. Mandatory Build & Soundness Rules for Agents

1. **Bootstrap dependencies first:** Run `scripts/fetch-deps.sh` before building C++ or Rust targets (`third_party/cadical` is required).
2. **Run every relevant test suite after editing:**
   - Core C++: `make -j"$(nproc)" all build/audit test` (must compile cleanly under `-Wall -Wextra`)
   - BLAKE3: `make -C blake3 -j"$(nproc)" test`
   - Keccak: `make -C keccak -j"$(nproc)" test`
   - Rust: `(cd trail-rs && cargo test --release)` and `(cd shamagic-rs && cargo test --release && cargo build --release && target/release/shamagic-rs --mode selftest)`
   - GPU/CPU 4BP: `make -C gpu test-cpu` (plus `make -C gpu ARCH=sm_XX test-gpu` when CUDA hardware is present)
3. **Never trust a single solver verdict:**
   - Every propagator or encoder edit **must** keep `verify_model()` at `0 not implied`, pass `shaman --audit=FILE` + `build/audit`, and agree across `python3 tools/crosscheck.py instance.cnf --audit --drat`.
   - Every `SAT` collision must be independently replayed against a standalone reference implementation (FIPS-180-4 / BLAKE3 / FIPS-202).
   - Note that `shaman`, `blake3_shaman`, and `keccak_shaman` exit with code **`10`** on `SAT` and **`20`** on `UNSAT` — handle exit codes properly in shell scripts under `set -e`.
4. **Preserve ISA portability for release builds:**
   - Keep `x86_64-generic` builds (`-march=x86-64`, `target-cpu=x86-64`) strictly free of AVX/AVX2/AVX-512 instructions (including `libcadical.a`!).
   - Keep CUDA kernels free of Pascal (`sm_61`) intra-warp spin-lock deadlocks (use bounded try-locks or warp-safe primitives) and linked with `--cudart static` in release bundles.
