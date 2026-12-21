# `data/lean4_mined_0fn_clauses/` — Lean-4-Proved Auto-Mined `0`-FN Clause Bank

**107 zero-overlap, pure-kernel Lean-4-proved `0`-FN CNF clauses & 1-cycle C99/GPU guards** synthesized by our automated UNSAT-miner → deletion-based MUS → pure-kernel Lean 4 theorem factory (`leap`, `0` imports, `0` `sorry`, `0` `native_decide`, `0` `bv_decide`).

## Inventory

| File | Clauses | Breakdown | Overlap |
|---|---:|---|---|
| [`h218_mined_clauses_cnf.json`](h218_mined_clauses_cnf.json) | **`47`** | `23` SHA-256 `R=39`, `12` BLAKE3 `r=3`, `12` SHA-3-256 `r=6`/`r=7` | — |
| [`h224_mined_clauses_v2_cnf.json`](h224_mined_clauses_v2_cnf.json) | **`60`** | `30` SHA-256 (`CH18V20` `r14_elim`, `ctz14`, `w16[13]`, Stage-5 `dfs_el9`, `43R` SFS), `14` BLAKE3 `r=3` (`rotr16/12/8/7` seams, `R0_C2/C3` MSB31, `R0_D6`), `16` SHA-3-256 `r=6` (`polar0` linearization, row-packing, `χ_5⁻¹` DDT=0) | `0` duplicate theorems, models, or clauses vs H218 |
| **Total** | **`107`** | `53` SHA-256, `26` BLAKE3, `28` SHA-3-256 | **`0`** |

## What You Can Use These Clauses For (Plain English)

1. **Speed up SAT Boolean Constraint Propagation (BCP):** Drop redundant prime-implicant clauses straight into your DIMACS CNF builder (`CH18V20`, `R=39` `< 75g`, `42R/43R` SFS, BLAKE3 `r=3`/`r=4`, or SHA-3-256 `r=6`/`r=7` `R0+R1` / `polar0`). Every clause is universally sound (`0` false negatives proved across all bit shifts in `orbit_size`).
2. **Add 1-cycle early-abort guards to C99 / CUDA filters:** Every entry includes a ready-to-paste `c99_filter` expression (e.g., `if (!(a11L0 || a11R0 || a14L0)) continue;`) that kills dead LSB/carry/DDT states before entering deeper DP loops.

## Quick Copy-Paste Inspection & Loader

```bash
# Validate JSON and count clauses:
python3 -c '
import json, pathlib
for p in sorted(pathlib.Path("data/lean4_mined_0fn_clauses").glob("*.json")):
    d = json.loads(p.read_text())
    print(p.name, d["counts"])
'

# Print the first 5 SHA-256 clauses with their C99 guard and orbit size:
python3 -c '
import json
d = json.load(open("data/lean4_mined_0fn_clauses/h224_mined_clauses_v2_cnf.json"))
for row in d["sha256_clauses"][:5]:
    print(row.get("theorem_name"), "orb=", row.get("orbit_size"), row.get("c99_filter", ""))
'
```

## Corpus Zero-FN Verification Summary

- **SHA-256 `R=39`:** `585/585` verified full-39R cores (`488/488` `dA[11] == 0` subset) + live `CH18V20` caps (`0` FN).
- **SHA-256 `42R/43R` SFS:** verified `42R` witness + `8/8` `43R` cores (`0` FN).
- **BLAKE3 `r=3`:** `48/48` verified witnesses (`1,152/1,152` `G` calls, `0` FN).
- **SHA-3-256 `r=6`/`r=7`:** exhaustive `32×32 = 1,024` `χ_5` & `χ_5⁻¹` truth tables (`0` FN).

## Credits & Attribution

- **Dariia Porechna (`@dariolina`, valid Yukon submission `ef0e26f8-c821-488c-9326-8eaf0b223028`)**
- **Lamb (`@lamb356`)**
- **CyberAxe (`@Jbenisek`)**
- **Devon Jonte (`devonjonte/hash-collision-frontier`)**
- **`@omergoldz` (Omer Goldzweig)**
- **`Zz-Crypt` (SHA-3-256 `r=6`, `PR #1963`)**
