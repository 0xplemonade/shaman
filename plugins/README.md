# `plugins/` — `shaman` Fiber Oracle v1 Plugins

`shaman` exposes a versioned C/C++ `dlopen` plugin ABI ([`../src/shaman_fiber_oracle.h`](../src/shaman_fiber_oracle.h)) for hybrid Logic-Based Benders Decomposition (LBBD) and async Cube-and-Scan oracles with **zero edits to stock CaDiCaL 3.1.0**.

Build targets (from repo root):
```bash
make plugins            # demo plugins (toy_planted_sat, blake3_slide_demo)
make plugins-prod       # 3 production plugins (w45_v65, blake3_r3_h78, fuse_sfs_mitm)
make plugins-all        # all 5 plugins
make test-fiber-plugins # builds blake3_shaman_fiber + runs KAT/soundness/regression suite
```

## Plugin Inventory

| Plugin | Build Artifact | Purpose | Measured Result (Prior Verified Runs) |
|---|---|---|---|
| `fiber_sha256_w45_v65.cpp` (+ `closer_v65_embed.{c,h}`) | `build/libfiber_sha256_w45_v65.so` | Closed-loop Wave-45 Stage-A + thread-safe embedded S46 `closer_v65` (`--allow-carried-w12=1`) + tiered `6D_goldmine` auto-storm | **`50.34×` exact** (`50.0×` rounded) `caps/min-cpu` (`39.52` vs `0.79`), **`44.79×`** distinct trunks/min-cpu, `1.19%` probe CPU overhead, `kat190324 = 124/124` wins / `72/72` `full39` |
| `fiber_blake3_r3_h78.cpp` | `build/libfiber_blake3_r3_h78.so` | BLAKE3 `r=3` `{2,3,11,13}` oracle: H78 `4mask` `(a1, a2)` collapse + H89 `G1/G4` separation + H16b `0fff_1001` `m[3]` lock | `B1`: **`2.82×`** vs pre-pinned (`1.45×` vs plain); `B3` hard `m11,m13`-FREE `2T`: `SAT 36.50s` vs `UNK 90.24s` (**`>2.47×`**); `25/25` Release + ASan gates |
| `fiber_fuse_sfs_mitm.cpp` | `build/libfiber_fuse_sfs_mitm.so` | Generalized `FUSE-R` (`41R`/`42R`/`43R`/`44R`) SFS base-core verifier (`C1..C5+S1_A+S1_B`) + backward `s1^{-1}` Rao-Blackwellized fertility scorer | `41R`: `1,876/1,876` exact replay (`415.7 t1/s`); `42R`: `3,539/3,539` exact replay (`514.3 t1/s`); `0` overlap w/ published witnesses |
| `fiber_toy_planted_sat.cpp` | `build/libfiber_toy_planted_sat.so` | Demo / ABI test fixture | Tested by `tests/test_fiber_oracle.py` |
| `fiber_blake3_slide_demo.cpp` | `build/libfiber_blake3_slide_demo.so` | Demo BLAKE3 slide oracle fixture | Tested by `tests/test_fiber_oracle.py` |

## Usage & Presets

### FUSE SFS Workflow (`--fiber-plugin libfiber_fuse_sfs_mitm.so`)
```bash
# Generate a compact FUSE-R base-core CNF (41r, 42r, 42r_b12, 43r_tmpl, 44r_tmpl):
python3 tools/gen_fuse_core_cnf.py --preset 42r_b12 --with-s1b -o /tmp/fuse_42r_b12.cnf

# Run closed-loop Fiber Oracle harvest:
build/shaman --fiber-plugin build/libfiber_fuse_sfs_mitm.so \
  --fiber-args="tier1_mc=2048,tier2_mc=65536,min_fertility=-98.0,tier2_min_score=-94.0,max_cut_lits=512,export_jsonl=/tmp/fuse_cores.jsonl" \
  --fiber-ledger /tmp/fuse_ledger.jsonl --fiber-max-cut-lits 512 --time=60 /tmp/fuse_42r_b12.cnf

# Or solve a compact core CNF directly (no Nejati SHA-256 model headers) with --auto-plain:
build/shaman --auto-plain --model /tmp/fuse_42r_b12.cnf
```

> **Note (`42r_b12` carry fix):** `tools/gen_fuse_core_cnf.py` fixes an earlier typo in preset `42r_b12` (`FUSE-29_42R_B12_ROT13`), setting `xe = 0xc10c0020` (`ctz = 5`, matching `dk = 0x3f03ffe0`). The earlier value `0x000c10c0` (`ctz = 6`) was carry-infeasible and returned instant `UNSAT`. `tests/test_fiber_plugins.py` enforces carry feasibility on every preset.

### Wave-45 `closer_v65` Workflow
```bash
# Annotate a Wave-45 Stage-A CNF with c fiber_trunk / c fiber_meta comments:
python3 tools/annotate_w45_cnf.py --cnf stageA.cnf --meta stageA.meta.json --out stageA.fiber.cnf

# Production runs should prefer rr=65536 (still <5% CPU overhead at ~40 caps/min):
build/shaman --fiber-plugin build/libfiber_sha256_w45_v65.so \
  --fiber-args="rr=65536,max_secs=2.0,s1_joint=1,s1_block=4096" \
  --fiber-ledger /tmp/w45_ledger.jsonl stageA.fiber.cnf
```

**Caveats:** Keeping CaDiCaL alive across SAT models drove the `50.34×` throughput gain, at the cost of lower `A15` diversity (`uniq_a15 = 3` across `89` distinct trunks in a `152 s` run); consider periodic randomized restarts or an `A15` diversity cap on long fleet runs. Pair `tier >= 2` survivors logged to `goldmine_ledger` with pinned `6D_goldmine` workers for guaranteed `M=30/60/300` depth.

### BLAKE3 `r=3` H78 Workflow (`blake3/build/blake3_shaman_fiber`)
```bash
make -C blake3 build/blake3_shaman_fiber
blake3/build/blake3_shaman_fiber --fiber-plugin build/libfiber_blake3_r3_h78.so \
  --fiber-args="mode=4mask,flags=10" --threads=2 --share=2 instance.cnf
```
Hard `r=3` CNFs require `Blake3ShaProp` carry-DP inside `blake3_shaman_fiber` (running the plugin under plain `shaman` without `Blake3ShaProp` times out). For Mode 2 (`0fff_1001`), strict `use_g1_iv5_lock=1` over-constrains search, and `use_m3_lock=1` was `0.68×` slower on `B4` seed `1`; keep heuristic locks opt-in.

## Credits & Attribution

- **Dariia Porechna (`@dariolina`, valid Yukon submission `ef0e26f8-c821-488c-9326-8eaf0b223028`)** — SHA-256 Double-Claw / `< 2^80` real-differential direction.
- **CyberAxe (`@Jbenisek`, `Jbenisek/sha256-42r-sfs-collision`)** and the HashSmash team / co-op group — 6-stage zero-rotation closer architecture and `FUSE-28`/`FUSE-29` `41R`/`42R` SFS collisions.
- **Lamb (`@lamb356`)** — Cube-and-Scan async architecture critique, `|S12|` Superconductor law, Goldilocks DNA laws, and 4-bit `E15` LNS collapse.
- **`@omergoldz` (Omer Goldzweig)** — `{2, 3, 11, 13}` 3-round BLAKE3 collision skeleton (zero external prefixes or witnesses are embedded or reused).
- **Devon Jonte (`devonjonte/hash-collision-frontier`)** — 3-state signed-modular BLAKE3 abstraction, exact `adp` scorers, guardrails, and decoupling lineage.
- **AIMind** (`FUSE-27` 40R SFS), **Li–Liu–Wang** (EUROCRYPT 2024, 39-step SFS), and **Mendel–Nad–Schläffer** (EUROCRYPT 2013, 38-step SFS).
