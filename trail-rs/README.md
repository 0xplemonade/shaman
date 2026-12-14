# trail: signed-difference characteristic search in Rust

`trail` searches for SHA-256 differential characteristics using the signed-difference models of Li, Liu and Wang
(EUROCRYPT 2024, ePrint 2024/349; `Peace9911/sha_2_attack`) and AutoSHA2Collision (`Zhang-SDU/AutoSHA2Collision`).
Their Python scripts write the model as an STP `.cvc` file and restart STP with CryptoMiniSat for every bound on the
objective. `trail` reads the same `.cvc` file and handles the rest natively:

- encodes the formula as CNF preserving the model's variable names, translating `BVPLUS` sums into Bailleux–Boufkhad
  totalisers (CP 2003);
- links CaDiCaL 3.1.0 directly and lowers the objective bound via assumptions in one persistent solver instance so
  learned clauses carry over across bounds;
- decodes every solution into a characteristic (`=`, `u`, `n` per bit) and verifies it against every statement of the
  original `.cvc` file before writing it;
- includes independent SIMD-accelerated SHA-256 collision verification (`check-collision`) and read-only `pairspec`
  model replay (`pairspec replay`).

## Build & Test

```sh
# From repository root first: scripts/fetch-deps.sh
cd trail-rs
cargo build --release          # or CADICAL_DIR=/path/to/cadical cargo build --release
cargo test --release
python3 -B tests/replay_parity.py target/release/trail
```

## Use

```sh
# Find one characteristic with the support and weights fixed by the model:
trail solve model.cvc --out run --time 900

# Incrementally minimize differing bits of E over steps 8..26:
trail solve model.cvc --out run --minimize-vars yd:8-26 --time 1800

# Search around a known characteristic, freeing rows 16..26 of A and E:
trail solve model.cvc --out run --keep trail-1.txt \
  --free xv:16-26,xd:16-26,yv:16-26,yd:16-26 --differ \
  --minimize-vars xd:16-26,yd:16-26 --time 600

trail check model.cvc run/solution-1.txt    # verify every assertion of the .cvc model
trail decode run/solution-1.txt             # print the signed characteristic
trail cnf model.cvc --out model.cnf --map model.map
```

Each solution `k` is written as `solution-k.txt`, `trail-k.txt`, and `stp-k.out` (directly importable by
`../tools/pairspec.py`).

### Collision & Replay Verification

```sh
# Verify a pairspec collision result across one or more step counts:
trail check-collision tests/fixtures/sfs20_pair_result.json 20 19 21

# Replay a saved pairspec model log against its spec and sidecar JSON:
trail pairspec replay SPEC.json INSTANCE.cnf MODEL.log
```

## Helper Scripts (`scripts/`)

- `author_model.py`: drives `Peace9911/sha_2_attack/find_dc` (pass `--author-dir` or set `SHA2_ATTACK_DIR`) to emit
  `.cvc` models with arbitrary step counts, local-collision windows, supports, and weight bounds.
- `encoding_fixes.py`: extracts fixed difference/sign bits from a Nejati CNF and appends matching assertions to a `.cvc`.
- `fix_witness.py`: fixes a known characteristic witness into a `.cvc` model.
- `check_collision.py`: standalone Python SHA-256 collision verifier.
- `pair_all.sh` / `pair_follow.sh`: batch/streaming runners feeding `trail` characteristics into `tools/pairspec.py` + `shaman`.
