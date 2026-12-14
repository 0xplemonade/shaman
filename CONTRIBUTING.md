# Contributing to `shaman`

Contributions are very welcome — whether you are adding a new decision heuristic, porting `shaman`'s 4-bit pair-domain propagator to another ARX cipher, tuning CPU/GPU kernels for a new micro-architecture, fixing a solver bug, or formalizing a soundness proof!

---

## Where to Contribute

- **Solver, propagators, encoders, GPU kernels, heuristics, docs** → open a PR here in **[`0xplemonade/shaman`](https://github.com/0xplemonade/shaman)**.
- **Bulk differential trail maps, schedule champions & verified witnesses** → open a PR in **[`0xplemonade/hash-trail-atlas`](https://github.com/0xplemonade/hash-trail-atlas)** (keeps this toolkit repo lean).
- **Machine-checked Lean 4 proofs (`0 sorry`)** → open a PR in our merged Lean 4 fork **[`0xplemonade/hash-collision-frontier`](https://github.com/0xplemonade/hash-collision-frontier)**.

---

## Mandatory Verification & Soundness Checklist

Because SAT encoders and custom IPASIR-UP propagators can introduce subtle soundness bugs, every PR changing solver, encoder, or propagator code **must pass all relevant checks**:

1. **Core C++ (`src/`, `tools/audit.cpp`):**
   ```bash
   scripts/fetch-deps.sh
   make -j"$(nproc)" all build/audit test
   ```
   Must compile cleanly under `-Wall -Wextra` and pass `test_pairtab` (~1.0M checks), `test_wordwise` (~6.8M checks), `test_ww_prop`, and `tests/test_pairspec.py`.
2. **BLAKE3 ARX Suite (`blake3/`):**
   ```bash
   make -C blake3 -j"$(nproc)" test
   ```
   Must pass `blake3_ref.py` official vectors, `verify_model()` (`0 not implied`), and full 256-bit BLAKE3-R1 collision verification.
3. **Rust Tools (`trail-rs/`, `shamagic-rs/`):**
   ```bash
   (cd trail-rs && cargo test --release && python3 tests/replay_parity.py)
   (cd shamagic-rs && cargo test --release && cargo build --release && target/release/shamagic-rs --mode selftest)
   ```
4. **GPU / 4-Bitplane Reference (`gpu/`):**
   ```bash
   make -C gpu test-cpu
   # If you have an NVIDIA GPU:
   make -C gpu ARCH=sm_80 test-gpu   # match your GPU SM (sm_61..sm_120)
   ```
5. **Independent Soundness Cross-Check (Required for Propagator / Encoder Changes):**
   - Verify `shaman` passes `verify_model()` (`0 not implied`) and `shaman --audit=...` + `build/audit`.
   - Run [`tools/crosscheck.py`](tools/crosscheck.py) on representative `SAT` and `UNSAT` instances against unmodified stock CaDiCaL, Kissat (ideally with `--drat` + `drat-trim`), and/or Z3:
     ```bash
     python3 tools/crosscheck.py instance.cnf --audit --drat --timeout 60
     ```
   - Every `SAT` collision must be verified by an independent reference implementation (never trust solver exit codes alone).

---

## Great Areas to Contribute

- **New Heuristic Presets (`heuristics/presets.json`) & Phase Generators:** see [`docs/HEURISTICS.md`](docs/HEURISTICS.md). Include a reproducible benchmark table (median & mean across `>= 5` seeds on fixed hardware).
- **Architecture-Specific Speedups:** AVX-512 `VPTERNLOGD`, ARM64 `EOR3`/`BCAX`/NEON/SHA2 crypto extensions, AMD Zen 3–5 tuning, or CUDA Hopper (`sm_90`) / Blackwell (`sm_120`) SMEM/DPX/TMA optimizations — see [`docs/BUILDING.md`](docs/BUILDING.md). Always keep the baseline `x86-64` generic build free of AVX/AVX2/AVX-512 instructions!
- **Porting to New ARX Primitives:** follow the [`blake3/`](blake3/) blueprint (BLAKE2s/2b, ChaCha/Salsa, Speck, SM3, SHA-512, RIPEMD) with standalone reference tests and `verify_model()` enabled.

---

## Licensing & Third-Party Code

- All new original code is contributed under the repository's [MIT License](LICENSE).
- **Do not vendor unlicensed third-party code.** Fetch external tools via `scripts/fetch-deps.sh` or document any permissively licensed (MIT / Apache-2.0 / BSD) vendored snippet with its full license notice in [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).

---

## Reporting Soundness Bugs & Giving Credit

- **Found a SAT/UNSAT disagreement or false pruning bug?** Please open a GitHub issue with the minimal `.cnf`, exact CLI flags, seed, and `tools/crosscheck.py` output — soundness bugs are always top priority.
- **Found a collision, trail, or complexity speedup using `shaman`?** Please mention **`0xplemonade/shaman`** (see [`CITATION.cff`](CITATION.cff)) in your report, write-up, or paper!
