# Neural Heuristics & Energy-Guided Self-Play (`ml/`)

This directory contains the reproducible Python (PyTorch / JAX) training, distillation, and C++17 header export pipelines behind `shaman`'s built-in neural heuristics.

> **Soundness guarantee:** Every neural module in `shaman` (`--nnue`, `--wc-prior`, `--wc-v2`) acts **only** on decision ordering, initial phases, or cooldown-gated soft restarts (`force_backtrack`). Neural predictions never emit asserted clauses or unsound pruning.

---

## 1. `SHA-NNUE-CF` (`138 ns` Incremental Evaluator — `--nnue`)
- **Runtime headers:** `src/sha_nnue.hpp` (AVX-512 VNNI / AVX2 / portable Scalar, 0-LSB bit-exact incremental accumulator across CDCL assign/backtrack) + `src/sha_nnue_cf_weights.hpp` (CarryFormer-distilled INT8/INT16 weights).
- **Training & Distillation scripts:**
  - `train_sha_nnue.py` — Local PyTorch trainer for Stockfish-style incrementally-updatable SHA-256 board evaluators (`(round, reg, bit, 4BP_mask)` + pair-context features) exporting C++17 quantized headers.
  - `distill_nnue_from_carryformer.py` — Teacher-student distillation from a CarryFormer teacher into `src/sha_nnue_cf_weights.hpp`.
- **Usage in `shaman`:**
  ```bash
  build/shaman model.cnf --nnue --nnue-mode=adaptive --nnue-surv-drop=0.45 --nnue-cooldown=32 --model
  ```
  Run with `--selfcheck` to verify 0-LSB incremental vs. fresh accumulator equality live inside CDCL search.

---

## 2. `WeightCraft v1` & `WeightCraft v2` (`< 100 KB` `INT8` Opening Prior — `--wc-prior`, `--wc-v2`)
- **Runtime headers:**
  - `src/weightcraft_heuristic.hpp` (`WeightCraft v1`, AVX2 + portable Scalar)
  - `src/weightcraft_v2_distilled.hpp` (`WeightCraft v2`, `85.4 KB` L1D-resident `INT8`, `~1.4 µs/eval` single-thread, exact E6 `'x'`-cell feasibility mask)
- **Training, Distillation & Export scripts:**
  - `weightcraft_net.py` — PyTorch `WeightCraft v1` neural architecture and trainer.
  - `dualprior_v2_jax.py` — `23.5M`-parameter JAX `DualPrior v2` masked discrete-diffusion cavity teacher.
  - `weightcraft_v2_student.py` — Compact hyper-modulated `INT8` QAT student architecture (`42,688` active weights).
  - `distill_weightcraft_v2.py` — Teacher → Student distillation with strict zero-leakage round guard (`--no-leakage`).
  - `export_weightcraft_v2_hpp.py` — Quantizes and exports trained student weights into a zero-dependency C++17 header matching `weightcraft::evaluate_board()` / `rank_bridge_cells()`.
- **Usage in `shaman`:**
  ```bash
  build/shaman model.cnf --wc-v2 --wc-topk=48 --wc-max-confl=64 --ww-decide=2 --model
  ```

---

## 3. Zero-Label Energy-Guided GRPO / ReST-EM Self-Play (`train_energy_grpo.py`)
- Uses exact pure-integer FIPS-180-4 4BP cavity energy (`../tools/sha256_exact_energy.py`, where `E_exact == 0` iff exact valid SHA-256 cavity solution) as a zero-label verifier reward for `DualPrior v2`.
- Supports `--algo grpo | rest_em | hybrid`, `--pure-sparse` (`R = -E_exact`), analytical KL anchor against the frozen reference teacher, and a persistent Hall-of-Fame elite replay buffer.
- Requires `jax` + `numpy` (and optionally `torch` for `train_sha_nnue.py` / `weightcraft_net.py`); none of these are required to build or run the C++ `shaman` solver.
