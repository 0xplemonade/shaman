# `data/lean4_mined_0fn_clauses/` — Lean-4-Proved Auto-Mined `0`-FN Clause Bank (`405` Clauses)

**405 zero-overlap (across waves), pure-kernel Lean-4-proved `0`-FN CNF clauses & portable C99/GPU guards** synthesized by our automated UNSAT-miner → deletion-based MUS → pure-kernel Lean 4 theorem factory (`leap`, `0` imports, `0` `sorry`, `0` `native_decide`, `0` `bv_decide`).

## What You Can Use This Clause Bank For
- **Fast C99 / CUDA candidate pre-screening (`include/lean4_0fn_guard_pack_v2.h`):** Drop zero-dependency ISO C99 bitwise guards straight into host CPU closers or GPU kernels (`0.42–1.91 ns/call`, `0` FN across verified witness suites) instead of inflating CDCL CNF clause databases.
- **Targeted SAT CNF injection (only where proven helpful):** Inject **only** high-leverage unit/binary domain & parity clauses — BLAKE3 real-IV units (`3.28×` median speedup, `10/10` wins) and SHA-3 `χ_5`/`χ_5^{-1}` compact clauses (`13.33×–56.22×` conflict drop). **Do NOT blindly dump all `v5+v6` seam/auxiliary clauses into SAT CNFs** — our honest matched-seed A/B below proves that regresses wall time!

## Inventory

| File | Clauses | Breakdown | Cross-Wave Overlap |
|---|---:|---|---|
| [`h218_mined_clauses_cnf.json`](h218_mined_clauses_cnf.json) | **`47`** | `23` SHA-256 `R=39`, `12` BLAKE3 `r=3`, `12` SHA-3-256 `r=6`/`r=7` | — |
| [`h224_mined_clauses_v2_cnf.json`](h224_mined_clauses_v2_cnf.json) | **`60`** | `30` SHA-256 (`CH18V20` `r14_elim`, `ctz14`, `w16[13]`, Stage-5 `dfs_el9`, `43R` SFS), `14` BLAKE3 `r=3`, `16` SHA-3-256 `r=6` | `0` vs H218 |
| [`h233b_mined_clauses_v3_cnf.json`](h233b_mined_clauses_v3_cnf.json) | **`70`** | `36` SHA-256 (`14` `dW18`/`R11`, `12` `z_new`/`S18`, `10` `R38` `dW25`), `16` BLAKE3 `r=3` feedforward/parity, `18` SHA-3-256 `v5` passive/`χ_5` | `0` vs H218/H224 |
| [`h242_mined_clauses_v4_cnf.json`](h242_mined_clauses_v4_cnf.json) | **`70`** | `36` SHA-256 (`18` `CH18V21` `dp8`/`b0`/`ctz`, `18` `43R` SFS `add_xor`/wrap), `16` BLAKE3 `r=3` (`R0_C0.c2`/`D6`), `18` SHA-3-256 `χ_5` bilinear/`v5` | `0` vs H218/H224/H233b |
| [`h249_mined_clauses_v5_cnf.json`](h249_mined_clauses_v5_cnf.json) | **`78`** | `24` SHA-256 `R=39` (`R10`/`R9`/`R15`/`dW16`), `16` `43R` SFS (`ROTL(4)/(24)`/`hw7` soliton/`base_c`), `20` BLAKE3 `r=3` (`R0`/`R1` loop, `R1_D4`), `18` SHA-3-256 (`χ_5^{-1}`, `ker(θ)`) | `0` vs v1–v4 |
| [`h253_mined_clauses_v6_cnf.json`](h253_mined_clauses_v6_cnf.json) | **`80`** | `22` SHA-256 `R=39` (`Stage-1/2`, `xA14[31]`, `JointE8`), `18` `R=38` Table 5 (`q_19`, `dW25`, `CSA32`), `20` BLAKE3 `r=3` (`R0_C2/C3`, `G0-comp`), `20` SHA-3-256 (`χ_5` ANF, 2-col `ker(θ)`, `RC[4]`) | `0` vs v1–v5 |
| [`mined_clauses_master_v1_v4.json`](mined_clauses_master_v1_v4.json) | **`247`** | Legacy v1–v4 bundle (`125` SHA-256, `58` BLAKE3 `r=3`, `64` SHA-3-256) retained for backward compatibility | `0` cross-wave |
| [`mined_clauses_master_v1_v6.json`](mined_clauses_master_v1_v6.json) | **`405`** | **`136` `sha256_r39`**, **`28` `sha256_r38`**, **`41` `sha256_sfs43`**, **`98` `blake3_r3`**, **`102` `sha3_r6_r7`** (`405/405` unique theorems & `(model_id, clause)` pairs; `196` unique models) | **`0` cross-wave, `0` v5/v6 dup or subsumption** |

> **Honest audit note on raw literal-name strings:** `389 / 405` canonical/raw placeholder strings are globally unique. The `16` collisions are strictly **intra-`H224`** generic local placeholder reuses across distinct rounds/models, and `23` unconstrained cross-group strict subsumptions arise solely from those pre-existing `H218`/`H224` generic names — **zero** involve `v5` (`H249`) or `v6` (`H253`). Cross-wave overlap is strictly **`0`**, and `all_fn_count_zero`, `all_mus_minimal`, and `all_sat_check_unsat` are all `true`.

## Measured Controlled A/B SAT Injection Benchmarks (`Baseline` vs `+v1–v4` vs `+v1–v6`)

All runs pinned `<= 2T` on cores `8–15` (`SCHED_IDLE`), explicit `<= 20s` timeouts, matched seeds, `0` UNSAT, `0` FN on all verified SAT models:

### Wave-83 Matched-Seed v1–v4 vs v1–v6 A/B (`418.9s` total)

| Benchmark | Arm | `+Clauses` | SAT Yield | Median Wall | Conflicts / Props | Verdict / Speedup |
|---|---|---:|---:|---:|---:|---|
| **SHA-256 `R=39` `CH18V21`** (`e202_v21_lite`, `10` seeds, `20s`) | Baseline | `+0` | `5/10` | `19.66s` (`16.55s` SAT) | `61,852.5` | `1.00×` |
| **`+v1–v4` lean** | Injected | **`+158`** | **`5/10`** | **`17.48s` (`12.17s` SAT)** | **`55,114.0`** | **`1.13×` all / `1.59×` both-SAT** |
| `+v1–v6` (`+240` extra `Maj14/15` aux) | Injected | `+398` | `2/10` | `20.10s` (`16.12s` SAT) | `68,553.5` | `0.98×` vs base (`0.87×` vs `v1–v4`) — **use C99!** |
| **BLAKE3 `r=3` `b0_236` `6/8` Real-IV** (`10` seeds, `20s`) | Baseline | `+128` | `10/10` | `10.91s` (`11.38s` mean) | — | `1.00×` |
| **`+v1–v4` lean real-IV units** | Injected | **`+684`** | **`10/10`** | **`3.33s` (`3.32s` mean)** | — | **`3.28×` med / `3.43×` mean** (`10/10` wins) |
| `+v1–v6` (`+327` `rotr` seams) | Injected | `+1,011` | `9/10` | `12.01s` (`12.59s` mean) | — | `0.91×` vs base (`0.28×` vs `v1–v4`) — **use C99!** |
| **SHA-3-256 `r=6` `R0` 271B** (`cadical 1.7.3`, `4×10`, `15s`) | Baseline | `+0` | `40/40` | `0.0178s` | `646.5` / `73,262.5` | `1.00×` |
| `+v1–v4` | Injected | `+723..830` | `40/40` | **`0.0109s`** | `48.5` / `5,788.5` | **`1.64×` wall**, `13.33×` conflict drop (`38/40`) |
| **`+v1–v6`** (`χ_5^{-1}` + `ker(θ)`) | Injected | `+3,941..4,123` | `40/40` | `0.0119s` | **`11.5`** / **`2,521.0`** | **`56.22×` conflict drop** (`133.6×` on `h203_w3eq7`!), `4.22×` vs `v1–v4` |

*(Earlier Wave-82 `v1–v4` A/B also measured **`4.63×`** ceiling / **`3.24×` med** on BLAKE3 `B_riv10` `8.64s → 2.67s` with `+10` real-IV units vs `+546` universal `6.85s`, and **`3/10 → 8/10`** SAT yield `20.09s → 14.08s` (`1.43×` med) on `CH18V20` `+186` cl.)*

> **Caveat (SHA-3 `40`-pair run):** `cadical 1.7.3` gave identical conflict counts across the `10` seeds within each trail (`4` unique topologies × `10` timing reps). On `~11 ms` subproblems, `+3.2k` `6`-literal `ker(θ)` clauses add `~1 ms` parsing overhead, slightly trailing `v1–v4` in raw wall time (`0.0119s` vs `0.0109s`) despite **`4.22×` fewer conflicts than `v1–v4`** — use compact `χ_5^{-1}` clauses on multi-second SHA-3 CNFs!

## Honest Deployment Split: C99/GPU vs SAT CNF

| Clause Family | Best Deployment | Measured Reason |
|---|---|---|
| BLAKE3 `v1–v4` real-IV units (`R0_C0.c2 hi9`, `R0_C2.c2[0]=0`) | **CNF** | **`3.28×` med / `3.45×` paired** (`10/10` wins; real-IV only — misses `5/16` `freecv`) |
| SHA-3 `v1–v4` MUS + affine + `polar0` GF(2) | **CNF** | **`13.33×` conflict drop**, **`1.64×` wall** (`38/40` wins) |
| SHA-3 `v5+v6` `χ_5^{-1}` 2-lit/3-lit (compact) | **CNF (multi-s) & C99** | **`56.22×` conflict drop (`133.6×` peak)**; `0.42 ns` C99 DDT (`69.04%` kill) |
| SHA-256 `CH18V21` `v1–v4` lean binary/parity (`+158`) | **CNF** | **`1.13×` all / `1.59×` both-SAT**, `55k vs 62k` conflicts |
| SHA-256 `v5+v6` (`R9`, `xA14[31]`, `JointE8`, `R38 T5`, `SFS43`) | **C99 / GPU only** | `0.63–1.91 ns/call`, `0` FN; CNF bloat regressed `5/10 → 2/10` |
| BLAKE3 `v5+v6` (`rotr` seams, `R1_D4`, `G0-comp`) | **C99 / GPU only** | `0.49–1.21 ns/call`, `0` FN; `+327` CNF bloat regressed `3.33s → 12.01s` |
| SHA-256 `R10` `c9=6` bit-0 DP (`l4gp_sha256_r39_r10_c9_b0_ok`) | **Late C99 (after `dp8`)** | `~260 ns/call`, `+16` extra kills on `sub75_dp4_only`, `0` on `kat_s4` |

## Quick Copy-Paste Inspection & Guard-Pack Tests

```bash
# Audit the master 405-clause bank:
python3 -c '
import json
d = json.load(open("data/lean4_mined_0fn_clauses/mined_clauses_master_v1_v6.json"))
print("total:", d["counts"]["total"], "by_wave:", d["counts"]["by_wave"])
print("by_primitive:", d["counts"]["by_primitive"])
print("audit:", {k: d["audit"][k] for k in ("duplicate_theorem_names", "cross_wave_duplicate_model_ids", "v6_vs_prior_canonical_signature_overlaps", "all_fn_count_zero", "path_or_ip_leaks")})
'

# Compile & run both portable ISO C99 guard-pack test suites (v1 247-clause & v2 405-clause):
make build/test_lean4_guard_pack build/test_lean4_guard_pack_v2
./build/test_lean4_guard_pack
./build/test_lean4_guard_pack_v2
```

## Credits & Attribution

- **Dariia Porechna (`@dariolina`, valid Yukon submission `ef0e26f8-c821-488c-9326-8eaf0b223028`)**
- **Lamb (`@lamb356`)**
- **CyberAxe (`@Jbenisek`)**
- **Devon Jonte (`devonjonte/hash-collision-frontier`)**
- **`@omergoldz` (Omer Goldzweig)**
- **`Zz-Crypt` (SHA-3-256 `r=6`, `PR #1963`)**
