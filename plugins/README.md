# `plugins/` — `shaman` Fiber Oracle v1 Plugins

`shaman` exposes a versioned C/C++ `dlopen` plugin ABI ([`../src/shaman_fiber_oracle.h`](../src/shaman_fiber_oracle.h)) for hybrid Logic-Based Benders Decomposition (LBBD) and async Cube-and-Scan oracles with **zero edits to stock CaDiCaL 3.1.0**.

Build targets (from repo root):
```bash
make plugins            # demo plugins (toy_planted_sat, blake3_slide_demo)
make plugins-prod       # 6 production plugins (w45_v65, w79_voltron, blake3_r3_h78, blake3_g0g4, fuse_sfs_mitm, r40_r3max)
make plugins-all        # all 8 plugins
make test-fiber-plugins # builds blake3_shaman_fiber + runs KAT/soundness/regression suite
```

## Plugin Inventory

| Plugin | Build Artifact | Purpose | Measured Result (Prior Verified Runs) |
|---|---|---|---|
| `fiber_sha256_w79_voltron.cpp` (+ `closer_v7p5_embed.{c,h}`, `r10_c9_dp64.h`; Wave-84 `closer_v7p8_wave84.{c,h}` alongside) | `build/libfiber_sha256_w79_voltron.so` | Closed-loop Wave-79/81/82/83 `< 75g` R=39 Voltron closer (`M1` `ok26`, `M2` `F3_r13`, `M3` `F2_ac+M9_u2`, `M4` `d12==0`-guarded `b18` gap-jump, `M5` exact 4-state `(bw, c10)` `T=0` Inverse-MITM, Wave-81 `zeffScreen` + `F3_ac+R11+b31`, Wave-82 `closer_v7p6` `v76_b0_parity_ok` + `v76_ctz_prefix_ok` + 8 KB L1D exact 8-state `v76_r12_r11_dp8`, **Wave-83 `closer_v7p7_r10dp64` `O(1)` 4/8-state `r10_c9_dp64`/`r10_r11_c9_dp64` + exact bit-31 `r10_dch10_ok_exact_b31`**) + `alg_block_dead=1` `cap6` dedup + **Wave-84 `req_odd=0` (`b0b0`) fix**; standalone `closer_v7p8_wave84.{c,h}` adds `include/s3_exact_128_u64x2.h`, `pmask11` restarts & `b<=11` coset dedup (`build/test_closer_v7p8`) | **`2.78×–4.70×`** unique `cap6/min` vs external `shaman P1_R1`; **`88.72%`** Stage-5 `dw18_0` kill (**`8.86×`** `f2acm9_calls` drop on `kat190324`, `100%` `6/6` on `sub75_dp4_only` w/ `enum=512`); **`3.50×`** faster `dp8` vs `LUT_S5_FWD` on dead `<75g` seeds; **`0/585`** FN; `kat190324 = 124/124` wins & `124/124` `full39`; `0` ASan/UBSan/LSan errors; `aarch64` clean |
| `fiber_blake3_g0g4.c` | `build/libfiber_blake3_g0g4.so` | Portable C99 BLAKE3 `r=3` `hw2_k15_j3` (`z2 = 0x80080000`) `G0<->G4` coupled Tier-0/1 oracle (`t0` Theorem-14 `s10`, `t1` `r0_c0_c2`, `t2` `R0_D6`, `t3` `R1_D4`, `t4` exact algebraic `R0_Col G1 c2A == c2B`, `t5` early `R0_Col G0`) | Lifted matched `2T` real-IV `6/8` runs from **`1/4` baseline → `4/4` SAT** (`12.45–19.02s`); `0` invalid cuts, `0` faults; `-std=c99 -O3 -Wall -Wextra -Werror` |
| `fiber_sha256_w45_v65.cpp` (+ `closer_v65_embed.{c,h}`) | `build/libfiber_sha256_w45_v65.so` | Closed-loop Wave-45 Stage-A + thread-safe embedded S46 `closer_v65` (`--allow-carried-w12=1`) + tiered `6D_goldmine` auto-storm | **`50.34×` exact** (`50.0×` rounded) `caps/min-cpu` (`39.52` vs `0.79`), **`44.79×`** distinct trunks/min-cpu, `1.19%` probe CPU overhead, `kat190324 = 124/124` wins / `72/72` `full39` |
| `fiber_blake3_r3_h78.cpp` | `build/libfiber_blake3_r3_h78.so` | BLAKE3 `r=3` `{2,3,11,13}` oracle: H78 `4mask` `(a1, a2)` collapse + H89 `G1/G4` separation + H16b `0fff_1001` `m[3]` lock | `B1`: **`2.82×`** vs pre-pinned (`1.45×` vs plain); `B3` hard `m11,m13`-FREE `2T`: `SAT 36.50s` vs `UNK 90.24s` (**`>2.47×`**); `25/25` Release + ASan gates |
| `fiber_fuse_sfs_mitm.cpp` | `build/libfiber_fuse_sfs_mitm.so` | Generalized `FUSE-R` (`41R`/`42R`/`43R`/`44R`) SFS base-core verifier (`C1..C5+S1_A+S1_B`) + backward `s1^{-1}` Rao-Blackwellized fertility scorer | `41R`: `1,876/1,876` exact replay (`415.7 t1/s`); `42R`: `3,539/3,539` exact replay (`514.3 t1/s`); `0` overlap w/ published witnesses |
| `fiber_r40_r3max.cpp` | `build/libfiber_r40_r3max.so` | Thread-safe `R=40/41/42` `R3_MAX_0G` oracle (`DUAL_R_{17+sh}`, `T1_A==T1_E`, `r=16+sh`, `b=31` cone/Gates 1–3, `F_{16+sh}`/`F_{25+sh}`, cooperative-cancel Tier-2 scanner) | Tested across synthetic `R=40/41/42` (`b=28,31`, `role=free`, Tier-2 cancel) by `build/test_fiber_r40_r3max` and `tests/test_r40_tools.py` |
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

### Wave-79 Voltron `< 75g` Workflow (`--fiber-plugin libfiber_sha256_w79_voltron.so`)
```bash
# Annotate a Wave-79 CH18V18 Stage-A CNF with c fiber_trunk / c fiber_meta comments:
python3 tools/annotate_w79_cnf.py --cnf stageA.cnf --meta stageA.meta.json --out stageA.w79.cnf

# Run closed-loop Voltron search with irredundant taint-tracked cap6 dedup (alg_block_dead=1):
build/shaman --fiber-plugin build/libfiber_sha256_w79_voltron.so \
  --fiber-args="voltron=1,alg_block_dead=1,block_mode=cap6,block_on=da6,m_s2=1,m_da6=16,m_ge20=40,m_dp4=200,rr=65536" \
  --fiber-ledger w79_ledger.jsonl --fiber-max-cut-lits 256 --time=120 stageA.w79.cnf
```
*(Wave-82 `closer_v7p6` toggles `v76_b0`, `v76_ctz`, `v76_dp8` and Wave-83 `closer_v7p7_r10dp64` toggles `v77_r10_dp64`, `v77_r10_pre4`, `v77_dch10_b31` all default to `1` via `voltron=1`; pass `v77_enum_lim=512` to enable the optional fail-open `|E9|<=512` exact `dCh10` pre-screen.)*

> **Wave-80 safety guard (`v75_gapjump_b18_ok`):** Stage-5's `b=18 -> 25..31` gap-jump assumes `dW[9] == 0` (`d12 == 0` residual in Stage-5). Passing a nonzero `d12_residual` fails open (returns `1` without pruning), preventing the Wave-80 GPU issue reported by Lamb (`@lamb356`) where enabling `gj_s5=1` on `d12 != 0` dropped `11/11` valid candidates.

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

### BLAKE3 `r=3` `G0<->G4` Coupled Plugin (`libfiber_blake3_g0g4.so`)
```bash
make plugins-prod
make -C blake3 build/blake3_shaman_fiber
blake3/build/blake3_shaman_fiber --fiber-plugin build/libfiber_blake3_g0g4.so \
  --fiber-args="flags=10,main_c2=1,max_cut_lits=128" --threads=2 --share=2 instance.cnf
```
Only exact `R0_Col G1 c2A != c2B` (with all four words `role=cut`) emits `SHAMAN_CUT_ALGEBRAIC`; all empirical masks (`t0..t3, t5`) emit forgettable `SHAMAN_CUT_DIVERSITY_KICK` clauses. Level-0 constants (`vars[b] <= 0`) are skipped automatically.

### BLAKE3 `r=3` H78 Workflow (`blake3/build/blake3_shaman_fiber`)
```bash
make -C blake3 build/blake3_shaman_fiber
blake3/build/blake3_shaman_fiber --fiber-plugin build/libfiber_blake3_r3_h78.so \
  --fiber-args="mode=4mask,flags=10" --threads=2 --share=2 instance.cnf
```
Hard `r=3` CNFs require `Blake3ShaProp` carry-DP inside `blake3_shaman_fiber` (running the plugin under plain `shaman` without `Blake3ShaProp` times out). For Mode 2 (`0fff_1001`), strict `use_g1_iv5_lock=1` over-constrains search, and `use_m3_lock=1` was `0.68×` slower on `B4` seed `1`; keep heuristic locks opt-in.

### `R=40/41/42` `R3_MAX_0G` Workflow (`libfiber_r40_r3max.so`)
```bash
make plugins-prod build/test_fiber_r40_r3max
./build/test_fiber_r40_r3max build/libfiber_r40_r3max.so

# Annotate any R=40/41/42 (v, x) Q-CNF with c fiber_meta / c fiber_trunk / c fiber_trigger:
python3 tools/attach_fiber_r40_trunks.py --in instance.cnf --out instance_fiber.cnf
build/shaman --preset=prop --fiber-plugin build/libfiber_r40_r3max.so \
  --fiber-max-cut-lits 256 --model instance_fiber.cnf
```

## Credits & Attribution

- **Dariia Porechna (`@dariolina`, valid Yukon submission `ef0e26f8-c821-488c-9326-8eaf0b223028`)** — SHA-256 Double-Claw / `< 2^80` real-differential direction.
- **CyberAxe (`@Jbenisek`, `Jbenisek/sha256-42r-sfs-collision`)** and the HashSmash team / co-op group — 6-stage zero-rotation closer architecture and `FUSE-28`/`FUSE-29` `41R`/`42R` SFS collisions.
- **Lamb (`@lamb356`)** — Cube-and-Scan async architecture critique, `|S12|` Superconductor law, Goldilocks DNA laws, and 4-bit `E15` LNS collapse.
- **`@omergoldz` (Omer Goldzweig)** — `{2, 3, 11, 13}` 3-round BLAKE3 collision skeleton (zero external prefixes or witnesses are embedded or reused).
- **Devon Jonte (`devonjonte/hash-collision-frontier`)** — 3-state signed-modular BLAKE3 abstraction, exact `adp` scorers, guardrails, and decoupling lineage.
- **`Zz-Crypt`** — SHA-3-256 `r=6` (`PR #1963`).
- **AIMind** (`FUSE-27` 40R SFS), **Li–Liu–Wang** (EUROCRYPT 2024, 39-step SFS), and **Mendel–Nad–Schläffer** (EUROCRYPT 2013, 38-step SFS).
