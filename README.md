# shaman

A clean, standalone differential-cryptanalysis SAT toolkit built around an exact, SIMD-accelerated **4-bit pair-domain ARX / bit-slice IPASIR-UP propagator** for stock **CaDiCaL 3.1.0**, shipping with full SHA-256 frontends and verifiers:

1. **`shaman`** (`src/` + `tools/`): Stock **CaDiCaL 3.1.0** coupled via IPASIR-UP with an exact, SIMD-accelerated **4-bit pair-domain propagator** (`pairtab`, `shaprop`, `wordwise` — generic across 32-bit ARX/bit-slice primitives with modular additions and 3-input bit-slices), plus the SHA-256 Nejati model loader & replayer, paired-lane JSON spec compiler (`tools/pairspec.py`), bijective dead-prefix pruner (`tools/prune_firststep.py`), and independent clause auditor (`tools/audit.cpp`).
2. **`trail`** (`trail-rs/`): A fast **Rust signed-difference characteristic searcher** that reads Li–Liu–Wang / AutoSHA2Collision `.cvc` (STP) models directly, encodes `BVPLUS` cardinality sums as Bailleux–Boufkhad totalisers, searches incrementally in a single CaDiCaL instance across tightening objective bounds, checks every model against the original `.cvc`, and replays/verifies `pairspec` collision witnesses.

---

## 1. `shaman`: Exact Pair-Domain SHA-256 SAT Solver

`shaman` parses the variable-name comments of the Alamgir–Nejati–Bright collision encoder and reconstructs the full SHA-256 compression & message-expansion structure. Every modelled bit position across both message lanes `(x, x')` is represented as a 4-bit pair-domain mask over `{(0,0), (1,0), (0,1), (1,1)}` (the 16 generalized conditions of De Cannière and Rechberger):

- **Bit-slice filtering:** `XOR3`, `Ch`, and `Maj` columns are filtered via precomputed tables (`src/pairtab.*`).
- **Whole-addition carry DP:** Modular additions (`T`, `E`, `A`, `W`) are propagated as complete 32-bit chains with a persistent forward–backward carry-pair dynamic programme (`src/shaprop.*`).
- **T-eliminated A/E relation:** By default (`--ae`), every active step adds the derived relation `A[i+4] + A[i] - E[i+4] - Sigma0 - Maj = 0 (mod 2^32)` eliminating `T`.
- **Word-wise modular decisions (`--ww-decide=1..4`):** Optional decision heuristic ported from `cadical-sha256` (`src/wordwise.*`) plus dead-state pruning variants (`=3`, `=4`).
- **Dead-prefix pruning (`c first_step <S0>`):** Semi-free-start instances with common prefix `W[0..S0-1]` and equal entry state `S_{S0}` can strip compression steps `0..S0-1` via `tools/prune_firststep.py`; `shaman` automatically rewinds steps `S0-1..0` during replay to recover and verify the shared chaining value.
- **Built-in soundness checks:** Before solving, `shaman` verifies that the input CNF implies every relation in its internal model (`0 not implied`). Every `SAT` answer is checked against all input clauses and replayed through an independent SHA-256 implementation (`--expect=replay` exits `10` only when both pass).

### Build & Test (`shaman`)

```bash
# Fetch and build pinned CaDiCaL 3.1.0 (MIT, fetched not vendored):
scripts/fetch-deps.sh

# Optional: also fetch Nejati's collision encoder + espresso (for tools/pairspec.py)
# and/or the published SHA-256 encodings (~0.5 GB):
WITH_ENCODER=1 scripts/fetch-deps.sh
WITH_DATA=1 scripts/fetch-deps.sh

# Build shaman, auditor, and C++ unit tests:
make -j"$(nproc)"
make build/audit test
```

### Quick Start (`shaman` + `pairspec` + `prune_firststep`)

```bash
# Run on a published 21-step semi-free-start encoding (requires WITH_DATA=1):
build/shaman --seed=0 third_party/sha256-data/sfs/encodings/21-sfs.cnf

# Compile and solve a JSON paired-lane spec (requires WITH_ENCODER=1):
python3 tools/pairspec.py run examples/sfs20_demo.json /tmp/sfs20_out --cpu 60

# Demonstrate bijective dead-prefix pruning (steps 0..7 stripped & rewound on replay):
python3 tools/pairspec.py build examples/sfs16_firststep_demo.json /tmp/fs16.cnf
python3 tools/prune_firststep.py /tmp/fs16.cnf /tmp/fs16_pruned.cnf --first-step 8
build/shaman --expect=replay --ww-decide=2 --model --seed=1 /tmp/fs16_pruned.cnf

# Run the pairspec + prune_firststep integration test suite:
python3 tests/test_pairspec.py
```

Key CLI options (`build/shaman --help` for the full list):
- `--seed=N`, `--time=S`, `--cpu-time=S`, `--conflicts=N`
- `--threads=N`, `--cores=0,1,...`, `--share=MAX_LEN` (diversified multi-threaded portfolio with clause sharing)
- `--ww-decide=1..4` (word-wise modular-difference decision heuristic)
- `--model`, `--expect=replay`, `--audit=FILE`, `--assume=FILE`, `--implied=FILE`
- `--set NAME=VALUE` (pass any CaDiCaL option, e.g. `--set stabilizeonly=1`)

---

## 2. `trail`: Rust Signed-Difference Characteristic Searcher (`trail-rs/`)

`trail` directly reads STP `.cvc` signed-difference models (such as Li–Liu–Wang, EUROCRYPT 2024 / `Peace9911/sha_2_attack` and `Zhang-SDU/AutoSHA2Collision`), encodes them into CNF with Bailleux–Boufkhad totalisers, and incrementally tightens objectives inside a single CaDiCaL 3.1.0 instance.

### Build & Test (`trail`)

```bash
cd trail-rs
cargo build --release          # uses ../third_party/cadical by default, or set CADICAL_DIR=...
cargo test --release
python3 -B tests/replay_parity.py target/release/trail
```

### Usage (`trail`)

```bash
# Solve a .cvc signed-difference model:
trail-rs/target/release/trail solve model.cvc --out run --time 900

# Incrementally minimize differing E bits across steps 8..26:
trail-rs/target/release/trail solve model.cvc --out run --minimize-vars yd:8-26 --time 1800

# Local neighborhood search around an existing characteristic:
trail-rs/target/release/trail solve model.cvc --out run --keep trail-1.txt \
  --free xv:16-26,xd:16-26,yv:16-26,yd:16-26 --differ --minimize-vars xd:16-26,yd:16-26 --time 600

# Verify a pairspec collision result with an independent SHA-256 implementation:
trail-rs/target/release/trail check-collision trail-rs/tests/fixtures/sfs20_pair_result.json 20 19 21
```

See [trail-rs/README.md](trail-rs/README.md) for detailed `trail` commands and scripts.

---

## Repository Layout

- `src/` — `shaman` C++17 solver (`pairtab`, `model`, `shaprop`, `wordwise`, `main`)
- `tools/` — `pairspec.py` (JSON spec compiler & verifier), `prune_firststep.py` (dead-prefix pruner), `audit.cpp` (clause auditor), `fix_characteristic.py`
- `trail-rs/` — Rust signed-difference characteristic searcher, SIMD SHA-256 verifier, and `pairspec` replay parity checker
- `scripts/` — `fetch-deps.sh` (fetches pinned third-party dependencies into ignored `third_party/`)
- `tests/` — brute-force pair-table tests, differential word-wise tests against `tests/ww_ref`, stub propagator tests, and `test_pairspec.py`
- `examples/` — self-contained reduced-round SHA-256 specs ready to run

## License & Attributions

Released under the [MIT License](LICENSE). Third-party dependencies (`CaDiCaL 3.1.0`, `espresso-logic`, Nejati's collision encoder, and `sha256-data`) are fetched via `scripts/fetch-deps.sh` rather than vendored; `tests/ww_ref/` contains two unmodified MIT-licensed reference files from `cadical-sha256` (`7534d9e`) for differential unit testing.
