# `data/lean4_mined_0fn_clauses/` — Lean-4-Proved Auto-Mined `0`-FN Clause Bank (`247` Clauses)

**247 zero-overlap (across waves), pure-kernel Lean-4-proved `0`-FN CNF clauses & portable C99/GPU guards** synthesized by our automated UNSAT-miner → deletion-based MUS → pure-kernel Lean 4 theorem factory (`leap`, `0` imports, `0` `sorry`, `0` `native_decide`, `0` `bv_decide`).

## Inventory

| File | Clauses | Breakdown | Cross-Wave Overlap |
|---|---:|---|---|
| [`h218_mined_clauses_cnf.json`](h218_mined_clauses_cnf.json) | **`47`** | `23` SHA-256 `R=39`, `12` BLAKE3 `r=3`, `12` SHA-3-256 `r=6`/`r=7` | — |
| [`h224_mined_clauses_v2_cnf.json`](h224_mined_clauses_v2_cnf.json) | **`60`** | `30` SHA-256 (`CH18V20` `r14_elim`, `ctz14`, `w16[13]`, Stage-5 `dfs_el9`, `43R` SFS), `14` BLAKE3 `r=3`, `16` SHA-3-256 `r=6` | `0` vs H218 |
| [`h233b_mined_clauses_v3_cnf.json`](h233b_mined_clauses_v3_cnf.json) | **`70`** | `36` SHA-256 (`14` `dW18`/`R11`, `12` `z_new`/`S18`, `10` `R38` `dW25`), `16` BLAKE3 `r=3` feedforward/parity, `18` SHA-3-256 `v5` passive/`χ_5` | `0` vs H218/H224 |
| [`h242_mined_clauses_v4_cnf.json`](h242_mined_clauses_v4_cnf.json) | **`70`** | `36` SHA-256 (`18` `CH18V21` `dp8`/`b0`/`ctz`, `18` `43R` SFS `add_xor`/wrap), `16` BLAKE3 `r=3` (`R0_C0.c2`/`D6`), `18` SHA-3-256 `χ_5` bilinear/`v5` | `0` vs H218/H224/H233b |
| [`mined_clauses_master_v1_v4.json`](mined_clauses_master_v1_v4.json) | **`247`** | **`125` SHA-256** (`90` `sha256_r39`, `10` `sha256_r38`, `25` `sha256_sfs43`), **`58` BLAKE3 `r=3`**, **`64` SHA-3-256 `r=6`/`r=7`** | **`0` duplicate theorems, models, or `(model_id, clause)` pairs; `0` intra-group strict subsumptions** |

> **Honest audit note on raw literal-name strings:** `231 / 247` raw placeholder strings are globally unique. The `16` collisions are strictly **intra-`H224`** generic local placeholder reuses across distinct rounds/models (e.g., `cn0 | r0 | r1 | xL1 | ~xR1`). Cross-wave overlap is strictly **`0`**, and `all_fn_count_zero`, `all_mus_minimal`, and `all_sat_check_unsat` are all `true`.

## Measured Controlled A/B SAT Injection Benchmarks

All runs were pinned (`<= 2T`, fixed per-run timeouts, matched seeds, `0` UNSAT, `0` FN on all verified SAT models):

| Benchmark | Arm | SAT Yield | Median Wall | Mean Wall | Conflicts / Props | Speedup / Notes |
|---|---|---:|---:|---:|---:|---|
| **SHA-256 `R=39` `CH18V20`** (`10` seeds, `20s`) | Baseline | `3/10` (`7` TO) | `20.09s` | `18.08s` | `64,725` / `26.58M` | `1.00×` |
| **`+186` Lean-4 `0`-FN cl** (`w16[13]`/`ctz14`/`b0`) | Injected | **`8/10`** (`2` TO) | **`14.08s`** | **`14.41s`** | **`46,260`** / `17.51M` | **`1.43×` med** (`7/10` faster; on `2` both-SAT seeds paired ratio `1.052×`; `s5` regressed) |
| **BLAKE3 `r=3` `b0_236` `6/8` Real-IV** (`10` seeds, `20s`) | Baseline | `10/10` | `8.64s` | `9.27s` | — | `1.00×` |
| `+546` Universal `H218/H224/H242` cl | Universal | `10/10` | `6.85s` | `7.57s` | — | `1.26×` med (`8/10` faster; `2/10` regressed) |
| **`+556` Universal + `10` Real-IV units** | Real-IV | **`10/10`** | **`2.67s`** | **`2.77s`** | — | **`3.24×` med / `3.35×` mean** (`10/10` faster; real-IV only — `5/16` miss on `freecv`) |
| **SHA-3-256 `r=6` `R0` 271B** (`cadical 1.7.3`, `4×4`, `15s`) | Baseline | `16/16` | `0.0184s` | — | `646.5` / `73,263` | `1.00×` |
| `+636..738` MUS + Affine | MUS+Affine | `16/16` | `0.0138s` | — | `227.0` / `24,528` | **`1.34×` wall**, **`2.85×` conflict drop** (`15/16`) |
| **`+723..830` Full `polar0` GF(2)** | Full | **`16/16`** | **`0.0109s`** | — | **`48.5`** / `5,789` | **`1.69×` wall**, **`13.33×` conflict drop** (`15/16`) |

## Honest Deployment Split: C99/GPU vs SAT CNF

- **Deploy in C99 / CUDA fast filters ([`../../include/lean4_0fn_guard_pack.h`](../../include/lean4_0fn_guard_pack.h)), NOT bloated into SAT:**
  - SHA-256 `R=39` `stacked_s4` (`b0` → `zeff_screen` → `r11_dp_exact`): **`1.376 ns/call`**, **`100.00%` kill** on dead `<75g` `sub75_dp4_seeds` (`0/585` FN; `r11_dp_exact` kills `23.24%` of `kat_s4`, `2.70×` `zeff_screen`).
  - BLAKE3 `R0_C0.c2 hi9` (**real-IV only**, `0/104` FN): **`0.355 ns/call`**, **`99.80%` kill**.
  - SHA-256 `43R` SFS `addxor_exact` (Lipmaa–Moriai IFF): **`1.476 ns/call`**, **`99.9932%` kill** (`0/13` core FN).
  - SHA-3 `χ_5` exact DDT (`128 B` L1 bitmap): **`1.527 ns/call`**, **`69.04%` kill** (`707/1,024`, `0` FN).
- **Deploy directly in SAT CNFs:** High-leverage unit/binary domain & parity clauses — BLAKE3 real-IV units (**`3.24×`**), SHA-3 `χ_5` MUS + affine + `polar0` GF(2) (**`13.33×`** conflict drop), and targeted `CH18V20` `w16[13]` / `ctz14` / bit-0 parity links (`3/10 → 8/10` SAT hits, **`1.43×`** med).

## Quick Copy-Paste Inspection & Guard-Pack Test

```bash
# Audit the master 247-clause bank:
python3 -c '
import json
d = json.load(open("data/lean4_mined_0fn_clauses/mined_clauses_master_v1_v4.json"))
print("total:", d["counts"]["total"], "by_wave:", d["counts"]["by_wave"])
print("by_primitive:", d["counts"]["by_primitive"])
print("audit:", {k: d["audit"][k] for k in ("duplicate_theorem_names", "cross_wave_duplicate_model_ids", "all_fn_count_zero", "path_or_ip_leaks")})
'

# Compile & run the portable ISO C99 guard-pack test suite:
make build/test_lean4_guard_pack && ./build/test_lean4_guard_pack
```

## Credits & Attribution

- **Dariia Porechna (`@dariolina`, valid Yukon submission `ef0e26f8-c821-488c-9326-8eaf0b223028`)**
- **Lamb (`@lamb356`)**
- **CyberAxe (`@Jbenisek`)**
- **Devon Jonte (`devonjonte/hash-collision-frontier`)**
- **`@omergoldz` (Omer Goldzweig)**
- **`Zz-Crypt` (SHA-3-256 `r=6`, `PR #1963`)**
