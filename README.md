# shaman

A clean, standalone differential-cryptanalysis SAT toolkit built around an exact, SIMD-accelerated **4-bit pair-domain ARX / bit-slice IPASIR-UP propagator** for stock **CaDiCaL 3.1.0**, paired with an auto-CNF compiler (**`shamagic`**), a Rust signed-difference characteristic searcher (**`trail-rs`**), and reusable CUDA 4-bitplane GPU propagation kernels (**`gpu/`**).

> **Companion Research — SHA-2 Double-Claw Standard-IV Lift:**
> See **[`0xplemonade/sha2-double-claw`](https://github.com/0xplemonade/sha2-double-claw)** for the machine-checked Lean 4 formalization (`9` all-width theorems, `0 sorry`) and independent FIPS-180-4 verifier of the **Double-Claw + Neutral `E[5..7]` Absorption** standard-IV lifting mechanism discovered and validated alongside `shaman`.

> **Soundness & Cross-Checking Warning:**
> SAT encoders, custom IPASIR-UP propagators, and GPU filters are complex and **we do find bugs in SAT solving from time to time**. Never rely on a single tool's `SAT` or `UNSAT` verdict for a serious result:
> - **For every `SAT` hit:** independently replay the message pair through a standalone SHA-256 implementation (`shaman --expect=replay`, `trail check-collision`, or your own FIPS-180-4 script).
> - **For every `UNSAT` / impossibility claim:** `shaman`'s external propagator does not emit DRAT/LRAT proofs — **always cross-check important `UNSAT` findings with unmodified stock CaDiCaL, Kissat (ideally with DRAT/LRAT proof checking), and/or Z3 (`QF_BV`)**, and audit propagator reasons with `shaman --audit=FILE` + `build/audit`.

---

## Components

1. **`shaman` (`src/`):** Stock **CaDiCaL 3.1.0** coupled via IPASIR-UP with an exact, SIMD & L1/L2-cache-optimized **4-bit pair-domain propagator** (`pairtab`, `shaprop`, `wordwise` — generic across 32-bit ARX/bit-slice primitives with modular additions and 3-input bit-slices), shipping with the SHA-256 Nejati model builder, `c first_step <S0>` dead-prefix rewind verification, multi-threaded clause sharing, and independent clause auditor (`tools/audit.cpp`).
2. **`shamagic` (`tools/shamagic.py` + `tools/pairspec.py` + `tools/prune_firststep.py`):** Auto-CNF workflow turning high-level JSON paired-lane specs into Nejati encoder CNFs with Sinz cardinality counters, `mod_zero` modular word relations, AutoSHA2 trail import, optional bijective dead-prefix pruning (`--first-step S0`), solver execution, and independent FIPS-180-4 replay verification.
3. **`trail` (`trail-rs/`):** Fast **Rust signed-difference characteristic searcher** reading Li–Liu–Wang / AutoSHA2Collision `.cvc` (STP) models directly, encoding `BVPLUS` sums via Bailleux–Boufkhad totalisers, searching incrementally in one CaDiCaL instance across tightening bounds, verifying every model against the `.cvc`, and checking collisions with SIMD SHA-256.
4. **`gpu/` (`gpu/sha256_4bp.cuh`, `gpu/gpu_trail_prop.cu`, `gpu/verify_cpu_ref.cpp`):** Reusable header-only CUDA / C++17 **4-bitplane generalized-condition propagator** implementing both **Mapping A** (1 warp = 1 state, 32-lane `__shfl_sync` Kogge–Stone carry-pair DP) and **Mapping B** (1 thread = 1 state, `LOP3.LUT` + `SHF.R` parallel LNS / cube-and-conquer & SMEM-resident schedule filtering), verified bit-exact against CPU.

---

## 1. Prerequisites, Prebuilt Releases & Building (`docs/BUILDING.md`)

- **What you need to compile from source:** C++17 compiler (`g++ >= 10` or `clang++ >= 13`), `make`, `git`, Python `>= 3.10` (`shamagic` / `pairspec`), Rust `>= 1.75` (`trail-rs`), and NVIDIA CUDA Toolkit (`nvcc >= 11.8`, or **`>= 12.8`** for `sm_120` Blackwell) for `gpu/`.
- **Prebuilt Releases:** Download ready-to-run Linux binaries on the **[GitHub Releases](https://github.com/0xplemonade/shaman/releases)** page — including **`x86_64-generic`**, **`x86_64-v3` (AVX2/BMI2)**, **`x86_64-v4` (AVX-512)** CPU bundles and **`sm_61` (GTX 1070/1080 Pascal)**, **`sm_80` (Ampere)**, **`sm_89` (RTX 4090/L4 Ada)**, **`sm_90` (H100 Hopper)**, **`sm_120` (RTX 5090 / PRO 6000 Blackwell)**, and universal **`cuda-fatbin`** GPU bundles.
- **For maximum speed:** prebuilt binaries are great for quick runs, but for heavy campaigns **build locally with `-O3 -march=native -flto` + PGO + LLVM BOLT (`-Wl,--emit-relocs` + `perf` + `llvm-bolt`)** — see **[`docs/BUILDING.md`](docs/BUILDING.md)** for exact copy-paste build, PGO, and BOLT recipes!

```bash
# Fetch and build pinned CaDiCaL 3.1.0 (MIT, fetched not vendored):
scripts/fetch-deps.sh

# Optional: also fetch Nejati's collision encoder + espresso (needed by shamagic / pairspec)
# and/or the published SHA-256 encodings (~0.5 GB):
WITH_ENCODER=1 scripts/fetch-deps.sh
WITH_DATA=1 scripts/fetch-deps.sh

# Build shaman, auditor, and run all C++ unit tests (~7.8M differential & brute-force checks):
make -j"$(nproc)"
make build/audit test
```

### Quick Start (`shamagic` + `shaman`)

```bash
# Compile & solve a JSON paired-lane spec in one command (requires WITH_ENCODER=1):
python3 tools/shamagic.py run examples/sfs20_demo.json /tmp/sfs20_out --cpu 60

# List premade heuristic presets and run with one (e.g. ww-pruned):
python3 tools/shamagic.py presets
python3 tools/shamagic.py run examples/sfs16_firststep_demo.json /tmp/fs16_out \
  --first-step 8 --preset ww-pruned --cpu 60 --seed 1

# Or build a pruned CNF separately:
python3 tools/shamagic.py build examples/sfs16_firststep_demo.json /tmp/fs16.cnf --first-step 8
build/shaman --expect=replay --ww-decide=2 --model --seed=1 /tmp/fs16.cnf

# Run on a published 21-step semi-free-start encoding (requires WITH_DATA=1):
build/shaman --seed=0 third_party/sha256-data/sfs/encodings/21-sfs.cnf

# Run the pairspec + prune_firststep integration test suite (35 checks):
python3 tests/test_pairspec.py
```

Key `shaman` CLI options (`build/shaman --help` for the full list):
- `--seed=N`, `--time=S`, `--cpu-time=S`, `--conflicts=N`
- `--threads=N`, `--cores=0,1,...`, `--share=MAX_LEN` (diversified multi-threaded portfolio with clause sharing)
- `--ww-decide=1..4` (word-wise modular-difference decision heuristic ported from `cadical-sha256`, plus dead-state pruning modes)
- `--model`, `--expect=replay`, `--audit=FILE`, `--assume=FILE`, `--implied=FILE`
- `--set NAME=VALUE` (pass any CaDiCaL option, e.g. `--set stabilizeonly=1`)

---

## 2. `trail`: Rust Signed-Difference Characteristic Searcher (`trail-rs/`)

```bash
cd trail-rs
cargo build --release          # links ../third_party/cadical by default, or set CADICAL_DIR=...
cargo test --release
python3 -B tests/replay_parity.py target/release/trail

# Verify a pairspec collision witness independently:
target/release/trail check-collision tests/fixtures/sfs20_pair_result.json 20 19 21
```

See [trail-rs/README.md](trail-rs/README.md) for `.cvc` solving, incremental minimization, and neighborhood search (`--keep`/`--free`/`--differ`).

---

## 3. `gpu/`: CUDA 4-Bitplane Propagator (`gpu/`)

```bash
cd gpu
make test-cpu                  # exhaustive CPU verification of sha256_4bp.cuh (no CUDA needed)
make ARCH=sm_80 test-gpu       # build & run CUDA kernels (set ARCH=sm_61 / sm_80 / sm_89 / sm_90 / sm_120)
```

See [gpu/README.md](gpu/README.md) for details on Mapping A (warp Kogge–Stone carry DP) and Mapping B (`LOP3.LUT` + `SHF.R` LNS / SMEM schedule cube filters).

---

## 4. Premade Heuristics & Writing New Ones (`heuristics/`, `docs/HEURISTICS.md`)

`shaman` ships with **8 ready-to-use heuristic presets** in [`heuristics/presets.json`](heuristics/presets.json) (`default`, `ww-classic`, `ww-fixed`, `ww-pruned`, `ww-msb`, `mendel-msb`, `step-desc`, `portfolio-4t`) usable via `tools/shamagic.py run ... --preset <NAME>`, plus a template zero-C++ phase-bias generator ([`heuristics/example_phase_gen.py`](heuristics/example_phase_gen.py)).

See **[`docs/HEURISTICS.md`](docs/HEURISTICS.md)** for a complete guide to:
- selecting and tuning the premade presets,
- prototyping new heuristics in Python without recompiling (`--phases`, `--decide-phases`, `--char-profile`, `--implied`), and
- implementing and auditing new native C++ decision heuristics inside `ShaProp::cb_decide()`.

---

## Repository Layout

- `src/` — `shaman` C++17 solver (`pairtab`, `model`, `shaprop`, `wordwise`, `main`)
- `tools/` — `shamagic.py` (auto-CNF CLI), `pairspec.py`, `prune_firststep.py`, `audit.cpp`, `fix_characteristic.py`
- `heuristics/` — premade heuristic presets (`presets.json`) and zero-C++ phase-hint generator (`example_phase_gen.py`)
- `docs/` — [`BUILDING.md`](docs/BUILDING.md) (prerequisites, release matrix, PGO & LLVM BOLT guide) and [`HEURISTICS.md`](docs/HEURISTICS.md) (premade & custom heuristics)
- `trail-rs/` — Rust signed-difference characteristic searcher, SIMD SHA-256 verifier, and replay parity checker
- `gpu/` — Header-only CUDA/C++17 4-bitplane SHA-256 propagator (`sha256_4bp.cuh`), dual-mapping GPU benchmark (`gpu_trail_prop.cu`), and exhaustive CPU verifier (`verify_cpu_ref.cpp`)
- `scripts/` — `fetch-deps.sh` (fetches pinned third-party dependencies into ignored `third_party/`) and `build-release.sh` (multi-CPU & multi-GPU release packager)
- `tests/` — brute-force pair-table tests, differential word-wise tests against `tests/ww_ref/`, stub propagator tests, and `test_pairspec.py`
- `examples/` — self-contained reduced-round SHA-256 JSON specs ready to run

---

## Related Repositories

- **[`0xplemonade/sha2-double-claw`](https://github.com/0xplemonade/sha2-double-claw)** — Machine-checked Lean 4 formalization and FIPS-180-4 verifier of the SHA-2 Double-Claw + Neutral `E[5..7]` Absorption standard-IV lift discovered alongside `shaman`.
- **[`0xplemonade/poseidon-orchard-claw-barriers`](https://github.com/0xplemonade/poseidon-orchard-claw-barriers)** — Lean 4 formal claw impossibility proofs and empirical X-ray on Zcash Orchard Poseidon.

---

## Credits, Acknowledgments & Third-Party Licenses

`shaman` is released under the [MIT License](LICENSE). Full copyright notices and third-party license texts are collected in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) (and [tests/ww_ref/LICENSE](tests/ww_ref/LICENSE)).

Many thanks to the open-source tools and researchers whose work this toolkit builds on or takes inspiration from:

- **CaDiCaL 3.1.0** (`arminbiere/cadical`, MIT License — Armin Biere, Mathias Fleury, Nils Froleyks, Katalin Fazekas, Florian Pollitt, Tobias Faller; fetched via `scripts/fetch-deps.sh`, not vendored).
- **`cadical-sha256`** (`nahiyan/cadical-sha256`, MIT License — Nahiyan Alamgir, Saeed Nejati, Curtis Bright): inspiration for `--ww-decide`, with two unmodified MIT-licensed reference files in `tests/ww_ref/` for differential unit testing.
- **Saeed Nejati's SHA-256 Collision Encoder** (`nahiyan/cryptanalysis`, fetched not vendored), **`espresso-logic`** (`classabbyamp/espresso-logic`, MIT License, fetched not vendored), and **`nahiyan/sha256-data`** (published 20-step semi-free-start witness fixture in `tests/data/sfs20_seed1.json`).
- **Li, Liu & Wang** (EUROCRYPT 2024, `Peace9911/sha_2_attack`) and **Zhang et al.** (`Zhang-SDU/AutoSHA2Collision`) for the signed-difference `.cvc` models consumed by `trail-rs`.
- **De Cannière & Rechberger** (ASIACRYPT 2006), **Mendel, Nad & Schlaeffer** (ASIACRYPT 2011 / EUROCRYPT 2013), **Bailleux & Boufkhad** (CP 2003), and **Sinz** (CP 2005) for the foundational differential-cryptanalysis and cardinality-encoding methods.
- **NVIDIA Flare / Hyperflare** (`NVIDIA/hyperflare-inference`, `local-inference-lab/hyperflare-recipes`) for architectural inspiration around zero-Python Rust/CUDA orchestration, L2-aware buffer sizing, and GPU/CPU co-design in our GPU exploration work (no Flare code is included in this repository).
- **`serde` & `serde_json`** (MIT / Apache-2.0, fetched via Cargo by `trail-rs`).
