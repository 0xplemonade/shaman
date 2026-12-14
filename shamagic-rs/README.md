# shamagic-rs

Native Rust in-memory dual-lane SHA-256 generalized-condition (GC) SAT encoder, rollbackable 2-bit Parity Union-Find propagator (`gc2bit`), and auxiliary-free Quine–McCluskey hybrid CNF extender (`append-exp40`) — **zero external Cargo dependencies** (pure Rust stdlib + statically linked CaDiCaL 3.1.0).

## Features

- **In-memory compact dual-lane SHA-256 encoder (`src/encoder.rs`):** Encodes only active compression steps `lo..=hi` and message expansion `W[16..=exp_hi]`, sharing single-lane variables for entry states and common `W` words (~7–8× fewer clauses than full-round encodings, built directly in RAM in milliseconds with zero external Nejati/`espresso` dependency).
- **16-state GC + Undoable 2-Bit Parity Union-Find (`src/gc2bit.rs`):** Precomputed L1-cache bit-slice tables (`Ch`, `Maj`, `XOR3`), exact 6×6 bitboard carry-chain `prop_add`, and backtrackable 2-bit equivalence/XOR parity deductions.
- **Hybrid CNF Expander (`src/hybrid_cnf.rs`, `--mode append-exp40`):** Appends auxiliary-free prime-implicant 2-carry `W[R_S..order-1]` clauses onto compact `pairspec`/`shamagic` CNFs while keeping `shaman`'s `verify_model()` at `0 not implied`.
- **Independent FIPS-180-4 Verifier (`src/sha256.rs`):** Rewinds entry states back to the chaining value and verifies every SAT hit independently.

## Build & Test

```bash
# Requires CaDiCaL 3.1.0 built in ../third_party/cadical (via ../scripts/fetch-deps.sh)
# or set CADICAL_DIR=/path/to/cadical
cd shamagic-rs
cargo build --release
cargo test --release
```

## Usage

```bash
# Run built-in self-tests:
target/release/shamagic-rs --mode selftest

# Append auxiliary-free expanded message schedule clauses up to step 40 onto a compact CNF:
target/release/shamagic-rs --mode append-exp40 --in-cnf in.cnf --out-cnf out.cnf --order 40

# Run multi-threaded GC + 2-bit Parity UF + in-memory CaDiCaL search on a GC spec file:
target/release/shamagic-rs --mode gc --spec my_spec.txt --threads 4 --time 300 --out-hit hit.json
```

> **Cross-Checking Note:** Always verify any `SAT` collision independently and cross-check critical `UNSAT` claims with unmodified stock CaDiCaL, Kissat, or Z3 (see `../tools/crosscheck.py`).
