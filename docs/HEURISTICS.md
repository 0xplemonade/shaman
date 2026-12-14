# Premade Heuristics & Writing Your Own

`shaman` separates **exact propagation** (which must be 100% sound and verified against the CNF) from **decision & search heuristics** (which only steer branching order and polarity, never adding unsound clauses). That makes it safe and fast to test new heuristics.

---

## 1. Premade Heuristic Presets (`heuristics/presets.json`)

List or run any premade preset directly via `tools/shamagic.py`:

```bash
python3 tools/shamagic.py presets
python3 tools/shamagic.py run examples/sfs16_firststep_demo.json /tmp/out \
  --first-step 8 --preset ww-pruned --cpu 60 --seed 1
```

| Preset | Flags | Best For |
|---|---|---|
| `default` | *(none)* | Tightly constrained characteristics where exact 4-bit pair-domain propagation + VSIDS already closes fast |
| `ww-classic` | `--ww-decide=1 --set stabilizeonly=1` | Open 23–28 step semi-free-start encodings (published `cadical-sha256` word-wise heuristic + stable mode) |
| `ww-fixed` | `--ww-decide=2 --set stabilizeonly=1` | Same as `ww-classic`, with three upstream edge-case quirks fixed (`src/wordwise.hpp`) |
| `ww-pruned` | `--ww-decide=4 --ww-rearm --ww-prune-hyp --set stabilizeonly=1` | Hard open differential windows: prunes inconsistent speculative branching suggestions (never logical consequences) while maintaining full-scan decision parity |
| `ww-msb` | `--ww-decide=4 --ww-msb-first --ww-rearm --set stabilizeonly=1` | Instances where MSB carries / sign flips constrain modular additions faster than LSB-first refinement |
| `mendel-msb` | `--decide=1 --decide-order=0` | Fixing XOR-difference characteristic (`W` descending, then `A`, then `E`) before value bits |
| `step-desc` | `--decide=1 --decide-order=2 --probe=2 --probe-set=diff` | Backward-constrained collision tails with root & periodic lookahead probing |
| `portfolio-4t` | `--threads=4 --share=8 --ww-decide=2 --set stabilizeonly=1` | Multi-core search running 4 workers with the same `--ww-decide=2` policy on distinct seeds (`SEED..SEED+3`) and level-0 sharing of short learned clauses (`<= 8` literals); omit `--share` to enable mixed per-worker policies |
| `ww-v2` | `--ww-v2 --w-elim --elim-e2 --comp7 --ew-adder --gauss-stride2 --set stabilizeonly=1` | Upgraded word-wise engine (exact 32-bit carry-set DP, no 10-var cap, bit-31 `x`, up to 6 open words) + full algebraic delta propagation |
| `hybrid-middleout` | `--w-elim --elim-e2 --dual-e2 --comp7 --ew-adder --joint-mc --gauss-stride2 --dir=middle_out --bangbang=cycle --bangbang-epoch=512` | Full algebraic/coupled-adder propagation + middle-out cavity steering + Polarized Bang-Bang epoch switching |
| `carry-knife` | `--w-elim --elim-e2 --comp7 --ew-adder --gauss-stride2 --carry-knife=5` | CDACK Carry-Knife dynamic-`x` surgical propagator for rapid carry-chain closure |
| `wavefront-energy` | `--w-elim --elim-e2 --comp7 --ew-adder --wavefront-mcao=1` | MCAO + Fink time-reversed wavefront energy steering |
| `seismic-etas` | `--w-elim --elim-e2 --comp7 --ew-adder --seismic-etas-restart=1 --seismic-rtm=1 --seismic-coulomb=adaptive` | STA/LTA + ETAS surgical restarts with Claerbout RTM / hypoDD energy relocation |
| `pincer-combo` | `--w-elim --elim-e2 --comp7 --ew-adder --pincer-combo --spectral-sat` | Multi-directional Pincer (polar bits + polar phase + outward-in rounds) + analytical Fourier-null (`w=1,4`) phase hints |
| `wc-v2` | `--wc-v2 --wc-topk=48 --wc-max-confl=64 --w-elim --elim-e2 --comp7 --ew-adder --ww-decide=2` | `<100 KB` `INT8` `WeightCraft v2` (`~1.4 µs/eval`) neural opening prior with exact E6 feasibility mask + word-wise handoff |
| `nnue-adaptive` | `--nnue --nnue-mode=adaptive --nnue-surv-drop=0.45 --nnue-cooldown=32 --w-elim --elim-e2 --comp7 --ew-adder --ww-decide=2` | Stockfish-style `138 ns` `SHA-NNUE-CF` incremental survival evaluator triggering cooldown-gated soft restarts only |
| `wc-v2-nnue` | `--wc-v2 --nnue --nnue-mode=adaptive --w-elim --elim-e2 --dual-e2 --comp7 --ew-adder --gauss-stride2 --ww-decide=2` | Combined `WeightCraft v2` opening prior + `SHA-NNUE-CF` adaptive soft restarts + full algebraic delta propagation |

---

## 2. Making New Heuristics Without Touching C++

Before writing C++, you can prototype most search heuristics directly from Python or JSON:

1. **Add a custom preset to `heuristics/presets.json`:**
   Combine any `shaman` decision/propagator flag (`--ww-decide=1..4`, `--ww-v2`, `--w-elim`, `--elim-e2`, `--dual-e2`, `--comp7`, `--ew-adder`, `--joint-mc`, `--gauss-stride2`, `--dir=*`, `--first-step=N`, `--bangbang=*`, `--carry-knife=N`, `--wavefront-mcao=N`, `--seismic-*`, `--pincer-*`, `--spectral-sat`, `--decide=1..2`, `--probe=R`, `--keep=K`, `--share=K`) with any CaDiCaL option (`--set stabilizeonly=1`, `--set phase=0`, `--set rephase=0`, `--set restartint=N`, `--set congruence=1`).
2. **Generate custom phase-bias files (`--phases=FILE` / `--decide-phases=FILE`):**
   See [`heuristics/example_phase_gen.py`](../heuristics/example_phase_gen.py) for a working template that reads the CNF's `c <name> <var>` comments and biases specific registers/steps toward sparse (`0`) or active (`1`) XOR differences:
   - `--phases=FILE` sets CaDiCaL's fallback VSIDS polarity hints (it does **not** override signed literals chosen by `--ww-decide`).
   - `--decide-phases=FILE` controls the polarity chosen by the separate characteristic-first `--decide=1..2` branching path.
   ```bash
   python3 heuristics/example_phase_gen.py instance.cnf sparse_phases.txt --regs W,A,E --step-lo 5 --step-hi 20
   build/shaman --decide=1 --decide-phases=sparse_phases.txt instance.cnf
   # Or as fallback phase hints alongside word-wise decisions:
   build/shaman --phases=sparse_phases.txt --ww-decide=2 instance.cnf
   ```
3. **Inspect where search gets stuck (`--char-profile`, `--char-dump`, `--learned`):**
   - `--char-profile` logs how much of the open `(A, E)` characteristic is fixed at conflicts (zero effect on search order).
   - `--learned=FILE --learned-max=6` dumps short learned clauses; you can mine recurring structural lemmas across runs and test them with `--implied=FILE` before injecting proven ones via `--lemmas=FILE`.
   - **Important:** never pass unverified clauses to `--lemmas=FILE` — `shaman` trusts them blindly. Always prove candidate lemmas first (e.g. via `--implied=FILE`, `build/audit`, stock CaDiCaL, Kissat, or Z3).

---

## 3. Writing a Native C++ Decision Heuristic Inside `shaman`

Because IPASIR-UP calls `ShaProp::cb_decide()` whenever CaDiCaL is about to pick a branching literal, adding a native C++ decision heuristic takes 4 clean touchpoints:

1. **Add configuration fields** to `struct PropOptions` in [`src/shaprop.hpp`](../src/shaprop.hpp) (e.g., `int my_heur = 0;`).
2. **Parse the CLI flag** in [`src/main.cpp`](../src/main.cpp) (inside the `argv` loop, and document it in `usage()`).
3. **Implement your decision logic in [`src/shaprop.cpp`](../src/shaprop.cpp):**
   - Read the live 4-bit pair-domain masks directly from `mask[pb]` (and `M.A`, `M.E`, `M.W`, `M.adders`), kept incrementally up-to-date via `notify_assignment()` and `notify_backtrack()`.
   - Return a signed DIMACS literal from `ShaProp::cb_decide()` (or `0` to fall back to CaDiCaL's VSIDS).
   - Check [`src/wordwise.hpp`](../src/wordwise.hpp) / [`src/wordwise.cpp`](../src/wordwise.cpp) for a clean pattern of maintaining backtrack-safe per-adder dirty queues without scanning all adders on every decision.
4. **Keep heuristics sound by design:**
   - **Rule #1:** A decision heuristic should **only return a literal from `cb_decide()`** (or set phase hints) — never inject clauses or claim contradictions unless backed by a verified derivation from the CNF.
   - **Rule #2:** If you also add a new **propagation rule** (returning literals from `cb_propagate()` + reasons from `cb_add_reason_clause_lit()`), **always audit it**:
     ```bash
     make test-ww-prop build/audit
     build/shaman --audit=/tmp/reasons.txt --expect=replay instance.cnf
     build/audit instance.cnf /tmp/reasons.txt
     ```
   - **Rule #3 (Cross-check everything important):** We do find subtle bugs in SAT encoders and custom propagators from time to time. Always verify `SAT` witnesses via independent SHA-256 replay, and cross-check any surprising `UNSAT` result with unmodified stock **CaDiCaL**, **Kissat** (ideally with DRAT proof checking), and/or **Z3**.
