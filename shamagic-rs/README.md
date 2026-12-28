# shamagic-rs v0.2

Native Rust in-memory dual-lane SHA-256 generalized-condition (GC) SAT encoder, rollbackable parameterized k-bit Parity Union-Find propagator (`gc2bit`), auxiliary-free Quine–McCluskey hybrid CNF extender (`append-exp` / `append-exp40`), and independent FIPS-180-4 JSON verifier (`verify-json`) — **zero external Cargo dependencies** (pure Rust stdlib + statically linked CaDiCaL 3.x).

## Features

- **In-memory compact dual-lane SHA-256 encoder (`src/encoder.rs`):** Full `MAX_ROUNDS = 64` support (`R=40..64`), explicit `ExitMode` (`FullState8`, `OpenTail`, `ExitAEOnly`) and `EntryMode` (`SharedCv`, `PairCv`), complete 16-mask `assume_bit_mask`, frozen entry-state variables, dynamic per-`W[16]` `dW[11]` schedule coupling, and optional GF(2) parity clauses (including verified `R42_05FE` `F_14` pop-2 XOR parities).
- **16-state GC + Parameterized `--uf-k 1|2|3|4` Parity Union-Find (`src/gc2bit.rs`):** Non-aliasing 64-round word layout, precomputed L1-cache bit-slice tables (`Ch`, `Maj`, `XOR3`), exact forward/backward `prop_add` carry propagation with `DIV6`/`MOD6` LUTs, tightening `check_hw_caps()`, and undoable `GF(2)^k` (`k = 1..4`) + `AGL(k, 2)` affine/parity UF without LUT blowup.
- **Hybrid CNF Expander (`src/hybrid_cnf.rs`, `--mode append-exp` / `--mode append-exp40`):** Generalized `R=40..64` (`nin=4..=7`, `OnceLock`-cached templates), safe `MASK_ALL` default when `--spec` is omitted, full clause-body scanning, unterminated-clause & variable-collision detection, chaining (`16 -> 17 -> 18 -> ...`), and atomic output writes.
- **Independent FIPS-180-4 Verifier (`src/sha256.rs`, `--mode verify-json`):** Strict 8/8-word exit collision check (plus open-tail and unequal-CV support) and atomic hit-JSON export with stdout fallback.
- **Built-in R=42 Presets (`--preset`):** `r42-05fe-dyn11`, `r42-fuse30`, `r42-p7-free8`.

## Build & Test

```bash
# Requires CaDiCaL 3.x built in ../third_party/cadical (via ../scripts/fetch-deps.sh)
# or set CADICAL_DIR=/path/to/cadical
cd shamagic-rs
cargo build --release
cargo test --release
```

## Usage

```bash
# Run built-in self-tests:
target/release/shamagic-rs --mode selftest

# Append auxiliary-free expanded message schedule clauses up to step 42 (dW defaults to free):
target/release/shamagic-rs --mode append-exp --in-cnf in.cnf --out-cnf out.cnf --order 42

# Run multi-threaded GC + parameterized Parity UF + in-memory CaDiCaL search:
target/release/shamagic-rs --mode gc --spec my_spec.txt --uf-k 2 --threads 4 --time 300 --out-hit hit.json

# Verify an exported hit JSON independently against FIPS-180-4 (8/8 exit state words):
target/release/shamagic-rs --mode verify-json --in-json hit.json [--spec my_spec.txt]
```

> **Cross-Checking Note:** Always verify any `SAT` collision independently and cross-check critical `UNSAT` claims with unmodified stock CaDiCaL, Kissat, or Z3 (see `../tools/crosscheck.py`).
