# `blake3/` — BLAKE3-R ARX Pair-Domain SAT Solver & Differential Trail Optimizer

Reuses `shaman`'s exact **4-bit pair-domain carry-pair DP propagator** (`../src/pairtab.cpp`, `../src/shaprop.cpp`) and **word-wise modular-difference decision engine** (`../src/wordwise.cpp`) on **BLAKE3 (`R = 1..7` rounds)**, demonstrating how cleanly `shaman`'s core engine ports to other 32-bit ARX primitives.

## Components

- **`blake3_shaman.cpp`**: Custom IPASIR-UP CaDiCaL 3.1.0 solver for twin-instance BLAKE3 CNFs (`c b3_*` metadata), with whole-addition carry-pair DP propagation, word-wise modular-difference branching (`--ww-sparse-msg` / `--no-ww-sparse-msg`), CaDiCaL 3.1.0 `--sat` preset shortcut (`elimeffort=10, stabilizeonly=1, subsumeeffort=60` with checked `S->set()` return values), `--forgettable=0|1`, `--stats`, multi-threaded learned clause sharing (`--share=K`), permanent level-0 retention (`--keep=K`), and built-in `verify_model()` soundness verification before solving.
  - Solves a full **256-bit BLAKE3-R1 collision in ~0.11 s** on 1 CPU thread (**~14.7× faster** than stock CaDiCaL and **~8.0× faster** than CryptoMiniSat5 on the identical CNF).
- **`shaman_r3_builder.py`**: Lean 3-round `{2, 3, 11, 13}` BLAKE3 Block-1 CNF builder & runner for `blake3_shaman` featuring `smart_add3` zero-diff collapse, trailing-zero `add_mod_const_eq`, 6 zero-cost algebraic `ShaProp` bridges (`>2.8×` fewer conflicts on `3mask_b`), and `0mask_R` relational R2 encoding unlocking all 4 verified `w10` sign patterns (`0x22100000`, `0x22300000`, `0x1dd00000`, `0x1df00000`). Crediting **`@omergoldz`** & **Devon Jonte** for the `{2, 3, 11, 13}` 3-round differential skeleton (zero hardcoded witnesses).
- **`signed3_sat_builder.py`**: Standalone 3-state signed-modular `{ZERO, PURE_MSB, HAS_LO}` (`adp^xor`) SAT CNF builder (`r=1..5`, `--iv standard|free-cv`, `--two-block` `dCV1 != 0`, `--merkle-parent`), exact 8-state Lipmaa–Wallén–Dumas `adp^xor` + 4-case `adp^rotr` trail scorer (alongside `xdp^+`), and `--guardrails` pre-checker enforcing `Blake3R4Weaknesses` impossibility theorems (`arx_round_msg_injective`, inactive-partner `R3_Diag` folds) and globally UNSAT shifted `{2, 3, 11, 13}` dead-ends (`000f_0011` shifts `s = 2, 4..11`, `0003_0005_s13`, `1df0_2210_s1`). Credits **Devon Jonte (`devonjonte/hash-collision-frontier`)** (zero reused `@omergoldz` witnesses).
- **`decoupled_solver.py`**: Reverse 3-stage algebraic SAT decoupling driver (`Stage 1: R2_G2+G6 + R3_G2,G3,G5,G7 -> Stage 2: R3_G4+G6 -> Stage 3: m[7,9,10,12]` boundary polisher) emitting full `c b3_*` `ShaProp` metadata for `blake3_shaman --sat` (or standard DIMACS for `kissat --sat`). Hard-blocks raw `cadical --sat` witness extraction (auto-requiring `--elim=0` only when explicitly overridden) and independently verifies every extracted witness forward through unmodified `blake3_ref`. Credits **Devon Jonte (`devonjonte/hash-collision-frontier`)** and **`@omergoldz`**.
- **`test_signed3_and_decoupled.py`**: Exhaustive self-tests (`4,096/4,096` 4-bit `adp^xor`, `1,048,576` 5-bit 3-state transitions, `20,480/20,480` 6-bit `adp^rotr`), guardrail assertions, `blake3_shaman` `verify_model()` & BVE `v`-line completeness checks, and live decoupled `R2+R3` solve + independent BLAKE3 verification.
- **`blake3_diff_opt.cpp`**: Incremental CaDiCaL 3.1.0 differential-trail optimizer for BLAKE3-R (`R=1..7`) using an exact 6-state reachability DFA for 3-input modular addition (`xdp+3`), exact Lipmaa–Moriai `xdp+2`, persistent Bailleux–Boufkhad totalizers, exact 9-state `xdp+3` probability verification, and multi-threaded incremental bound tightening.
- **`gen_blake3_cnf.py`**: Bit-exact BLAKE3-R (`R=1..7`) single-instance (`--mode verify`) and twin-instance collision (`--mode collide`) DIMACS CNF generator using Espresso-minimized 2-input and 3-input column adders (`adder_tables.json`) and `c b3_*` propagator metadata.
- **`gen_blake3_diff_cnf.py`**: Python Lipmaa–Moriai `xdp+2` & 6-state `xdp+3` (`xdp3_dfa.json`) differential trail CNF builder and exact 9-state `xdp+3` verifier.
- **`blake3_ref.py`**: Standalone bit-exact BLAKE3 reference implementation (`R=1..7`), closed-form Round-0 inverter, and different-length Lemma-L partner calculator.

## Build & Quick Start

```bash
# Requires CaDiCaL 3.1.0 built in ../third_party/cadical (via ../scripts/fetch-deps.sh)
make -C blake3 -j"$(nproc)"
make -C blake3 test
```

### Generate & Solve a Full 256-Bit BLAKE3-R1 Collision

```bash
python3 blake3/gen_blake3_cnf.py --mode collide --rounds 1 --len1 64 --len2 64 \
  --trunc-bits 256 --out /tmp/b3_r1.cnf
blake3/build/blake3_shaman --seed=1 --threads=1 /tmp/b3_r1.cnf
```

### Cross-Checking Note

As with SHA-256 `shaman`, always independently verify any `SAT` collision via `blake3/blake3_ref.py` and cross-check any critical `UNSAT` claim using unmodified stock CaDiCaL, Kissat (with DRAT proof checking), or Z3 via [`../tools/crosscheck.py`](../tools/crosscheck.py).
