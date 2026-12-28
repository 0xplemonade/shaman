# shaman

A clean, standalone differential-cryptanalysis SAT toolkit built around an exact, SIMD-accelerated **4-bit pair-domain ARX / bit-slice IPASIR-UP propagator** for stock **CaDiCaL 3.1.0**, paired with an auto-CNF compiler (**`shamagic`**), a Rust signed-difference characteristic searcher (**`trail-rs`**), and reusable CUDA 4-bitplane GPU propagation kernels (**`gpu/`**).

> **Documentation:** **[How to Use `shaman` (`docs/USAGE.md`)](docs/USAGE.md)** · **[Building, PGO, LLVM BOLT & Arch Porting (`docs/BUILDING.md`)](docs/BUILDING.md)** · **[Premade & Custom Heuristics (`docs/HEURISTICS.md`)](docs/HEURISTICS.md)** · **[Contributing (`CONTRIBUTING.md`)](CONTRIBUTING.md)**

> **Companion Research — SHA-2 Double-Claw Standard-IV Lift:**
> **`shaman` was the main catalyst behind discovering the Double-Claw.** Rapid SFS-core probing and exact 4-bit pair-domain carry auditing in `shaman` led directly to the **Double-Claw + Neutral `E[5..7]` Absorption** standard-IV lifting construction — formalized in Lean 4 (`9` all-width theorems, `0 sorry`) and independently verified in **[`0xplemonade/sha2-double-claw`](https://github.com/0xplemonade/sha2-double-claw)**.

> **Soundness & Cross-Checking Warning:**
> SAT encoders, custom IPASIR-UP propagators, and GPU filters are complex and **we do find bugs in SAT solving from time to time**. Never rely on a single tool's `SAT` or `UNSAT` verdict for a serious result:
> - **For every `SAT` hit:** independently replay the message pair through a standalone SHA-256 implementation (`shaman --expect=replay`, `trail check-collision`, or your own FIPS-180-4 script).
> - **For every `UNSAT` / impossibility claim:** `shaman`'s external propagator does not emit DRAT/LRAT proofs — **always cross-check important `UNSAT` findings with unmodified stock CaDiCaL, Kissat (ideally with DRAT/LRAT proof checking), and/or Z3 (`QF_BV`)**, and audit propagator reasons with `shaman --audit=FILE` + `build/audit`. We include a one-command cross-checker ([`tools/crosscheck.py`](tools/crosscheck.py)):
  ```bash
  python3 tools/crosscheck.py instance.cnf --audit --drat --timeout 60
  ```

---

## Research Highlights & Measured Impact

What `shaman`, `shamagic`, `blake3_shaman`, and `trail-rs` have enabled so far:

- **Catalyst for the SHA-2 Double-Claw ([`0xplemonade/sha2-double-claw`](https://github.com/0xplemonade/sha2-double-claw)):** Using `shaman` to rapidly audit semi-free-start cores, carry propagation, and UNSAT assumption cores led directly to the all-width **Double-Claw + Neutral `E[5..7]` Absorption** standard-IV lift (up to `4w` simultaneous free bits — `<= 128` bits on SHA-256 — even at `s = 9` with `W[0..8]` common).
- **Major speedups across reduced-round SHA-256 (`R=20..39`, including `R=37`, `R=38`, and `R=39`):**
  - **4×–28× faster** than the 2024 `cadical-sha256` programmatic solver on published 20–25 step semi-free-start encodings, and **10×–50× faster** than plain CaDiCaL / Kissat / AE-Kissat-MAB / CryptoMiniSat on 20–22 step benchmarks.
  - With `--ww-decide` + `--set stabilizeonly=1`, **38× faster** on open 23–25 step encodings and **35–78 s** on open 26-step encodings (vs 6,100–10,000 s reported previously).
  - **`R=37`, `R=38`, and `R=39` SHA-256 collision & characteristic speedups:** `trail-rs` translates Li–Liu–Wang / AutoSHA2Collision `.cvc` models in **0.4 s** (`431k` clauses vs STP's `32–100 s` / `2.3M` clauses) and finds **39-step signed-difference characteristics in 65–74 s** on one core (vs `281–295 s` + `100 s` STP translation). Together with `shaman`, `shamagic-rs`, bijective dead-prefix pruning (`~30–47%` fewer vars / `~32–50%` fewer clauses), and Double-Claw standard-IV lifting, these tools drove major complexity and wall-clock breakthroughs across **37-step, 38-step, and 39-step SHA-256** collision research.
- **Record-setting reduced-round BLAKE3 & SHA3-256 (Keccak) collision results:**
  - **BLAKE3 ([`blake3/`](blake3/)):** Reusing `shaman`'s exact 4-bit pair-domain propagator (`blake3_shaman`) solves full 256-bit BLAKE3-R1 collisions in **`0.066–0.11 s`** on 1 core (**`14.7×` faster** than stock CaDiCaL and **`8.0×` faster** than CryptoMiniSat5); paired with `blake3_diff_opt` (exact `xdp+3` DFA + Lipmaa–Moriai `xdp+2` optimizer), this workflow directly supported **world-record reduced-round BLAKE3** collision complexities on the HashSmash frontier alongside machine-checked Lean 4 obstructions.
  - **SHA3-256 (Keccak) R=6:** The companion SAT/algebraic differential workflow — paired with linearized $\chi_5$ derivative analysis formalized in `Chi5DerivativeLinearization.lean` — directly supported **world-record 6-round SHA3-256** collision complexities on the HashSmash frontier.
- **Machine-checked Lean 4 proof corpus (`proofs/` + our merged fork [`0xplemonade/hash-collision-frontier`](https://github.com/0xplemonade/hash-collision-frontier)):** `22` zero-`sorry` pure-kernel Lean 4 modules merged on `main` (synced through upstream Wave 124 + all of our modules across PRs #1–#9), including local [`proofs/`](proofs/) modules (`Gc2BitSound.lean` for `shamagic-rs` 2-bit parity UF / CNF gates / `--w-elim`, `Sha256QuotientAndGaugeBijection.lean` for `T1`-elimination / dead-prefix / zero-spine unification, and `Blake3R2MsbEraserAndFactP.lean` for the all-width probability-1 BLAKE3 Round-2 MSB eraser and concrete `61 vs 63 B` `Fact P` witness).

---

## Components

1. **`shaman` (`src/`):** Stock **CaDiCaL 3.1.0** coupled via IPASIR-UP with an exact, SIMD & L1/L2-cache-optimized **4-bit pair-domain propagator** (`pairtab`, `shaprop`, `wordwise` — generic across 32-bit ARX/bit-slice primitives with modular additions and 3-input bit-slices), shipping with the SHA-256 Nejati model builder, `c first_step <S0>` dead-prefix rewind verification, multi-threaded clause sharing, and independent clause auditor (`tools/audit.cpp`).
2. **`shamagic` (`tools/shamagic.py` + `shamagic-rs/`):**
   - **`tools/shamagic.py`** (`pairspec.py` + `prune_firststep.py`): Auto-CNF workflow turning high-level JSON paired-lane specs into Nejati encoder CNFs with Sinz cardinality counters, `mod_zero` modular word relations, AutoSHA2 trail import, bijective dead-prefix pruning (`--first-step S0`), preset execution (`--preset NAME`), and FIPS-180-4 replay verification.
   - **`shamagic-rs/`** (`v0.2`): Pure-Rust (zero Cargo deps) in-memory dual-lane SHA-256 GC SAT encoder (`R=40..64`, dynamic `dW[11]`, `F_14` XOR parities), rollbackable parameterized `--uf-k 1..4` Parity Union-Find propagator (`gc2bit`), generalized hybrid CNF extender (`append-exp` / `append-exp40`), `R=42` presets, and independent FIPS-180-4 verifier (`verify-json`).
   - **`tools/crosscheck.py`**: One-command multi-solver cross-checker comparing `shaman`, `shaman --plain`, stock `cadical` (+ optional DRAT/`drat-trim`), `kissat`, and `z3`, plus `build/audit`.
3. **`trail` (`trail-rs/`):** Fast **Rust signed-difference characteristic searcher** reading Li–Liu–Wang / AutoSHA2Collision `.cvc` (STP) models directly, encoding `BVPLUS` sums via Bailleux–Boufkhad totalisers, searching incrementally in one CaDiCaL instance across tightening bounds, verifying every model against the `.cvc`, and checking collisions with SIMD SHA-256.
4. **`blake3/` (`blake3/blake3_shaman.cpp`, `blake3/blake3_diff_opt.cpp`, `blake3/gen_blake3_cnf.py`, `blake3/gen_blake3_diff_cnf.py`, `blake3/xdp3_exact9.py`, `blake3/t_family_cv5.py`, `blake3/blake3_ref.py`):** Full **BLAKE3 (`R=1..7`) ARX port** reusing `shaman`'s exact 4-bit pair-domain propagator and word-wise engine (`--preset=b3-best` expanding to `--sat --keep=4 --no-ww-sparse-msg`; `14.7×` faster than stock CaDiCaL on BLAKE3-R1 full 256-bit collisions), an incremental CaDiCaL 3.1.0 `xdp+3` DFA + Lipmaa–Moriai `xdp+2` differential trail optimizer, an exact 9-state `(c0, c1)` `xdp3+` CNF builder and R=3/R=4 triangle-motif scanner, and a T-family / `cv[5]*` identity helper.
5. **`keccak/` (`keccak/keccak_shaman.cpp`, `keccak/keccak_intdiff_shaman.cpp`, `keccak/keccak_p32_lin_struct.py`, `keccak/keccak_ref.c`, `keccak/keccak_ref.py`):** Dedicated **CaDiCaL 3.1.0 + IPASIR-UP SHA-3 / Keccak-$f[1600]$** differential and Period-32 internal-differential trail solvers eliminating cardinality-counter CNF variables via $O(1)$ trail-undo monotone $\chi_5$ weight bounds (`W_IN`/`W1_OUT`) and slack-boundary unit propagation, plus a period-32 affine linear-structure subspace builder and penultimate-round min-weight-4 $\chi_5$ CNF exporter.
6. **`gpu/` (`gpu/sha256_4bp.cuh`, `gpu/gpu_trail_prop.cu`, `gpu/sha256_schedule_blaster.cu`, `gpu/verify_cpu_ref.cpp`):** Reusable header-only CUDA / C++17 **4-bitplane generalized-condition propagator** (**Mapping A** warp Kogge–Stone carry-pair DP + **Mapping B** `LOP3.LUT` + `SHF.R` LNS/SMEM cube filter, verified bit-exact against CPU) plus our bare-metal CUDA **`R = 16..64` SHA-256 differential schedule blaster** (`sha256_schedule_blaster.cu`).

---

## What You Can Use These Plugins & Tools For

In plain English, `shaman` lets you pair a standard CDCL SAT solver (stock CaDiCaL 3.1.0) with fast, domain-specific cryptanalysis engines — without rewriting your SAT solver each time a primitive or attack strategy changes:

### 1. SHA-256 `< 75g` R=39 Cap Discovery (`libfiber_sha256_w79_voltron.so` + Wave-81/82/83 `closer_v7p7_r10dp64`)
- **What it does:** Runs a closed-loop search for valid `< 75g` 39-round SHA-256 `CH18V18` / `CH18V20` / `CH18V21` / `CH18V22` candidate caps (`cap6 = (AL14..AR16)`). Every time CaDiCaL finds a candidate cap, the embedded thread-safe Wave-79/81/82/83 Voltron + `closer_v7p6` + `closer_v7p7_r10dp64` closer (`plugins/closer_v7p5_embed.{h,c}`, `plugins/r10_c9_dp64.h`) screens it inside the same solver process (~0.2–0.35 ms/cap) using:
  - **M1:** Audited 0-FN `ok26` / `dW11` & `W11L` `ALL_W24` screen,
  - **M2:** `F3_r13` Stage-4 pre-`EL10` 16→6 DP,
  - **M3:** **`F2_ac+M9_u2`** Stage-5 filter (**`199.4×`** `m4pass` reduction on `kat190324`),
  - **M4:** CyberAxe `b=18 -> 25..31` gap-jump (explicitly guarded to **fail open unless Stage-5 `dW[9] == 0` / `d12 == 0`**, per Lamb's Wave-80 GPU catch where `gj_s5=1` on `d12 != 0` dropped `11/11` candidates),
  - **M5:** Exact zero-dup `d12` + **4-state `(bw, c10)` `T=0` Inverse-MITM**,
  - **Wave-81 Lean-4-proved `0`-FN Screens (`zeff=0|1`, `f3ac=0|1`):** `v75_zeff_screen`, `v75_zero_run_screen`, `v75_true_active_mask(el10, er10) = el10 ^ er10`, and `v75_f3_ac_r11_b31_check`,
  - **Wave-82 `closer_v7p6` Portable C99 `r12R11Dp8` Upgrade (`v76_b0=0|1`, `v76_ctz=0|1`, `v76_dp8=0|1`, all default `1` via `voltron=1`):** Zero-intrinsic C99 `v76_b0_parity_ok` (`84.04%` dead `sub75_dp4_seeds` kill), `v76_ctz_prefix_ok` (`87.32%` cumul.), `v76_zeff_screen` (`100.00%` kill), and 8 KB L1D nibble-LUT exact 8-state `v76_r12_r11_dp8` (**`3.50×` faster** than `LUT_S5_FWD` on dead `sub75_dp4_seeds`), and
  - **Wave-83 `closer_v7p7_r10dp64` Upgrade (`v77_r10_dp64=0|1`, `v77_r10_pre4=0|1`, `v77_dch10_b31=0|1`, optional `v77_enum_lim=N`):** Portable ISO C99 `O(1)` 4-state `r10_c9_dp64()` + 8-state `r10_r11_c9_dp64()` (`R12 + R11 + R10_mod64`, strictly gated on `ctz(dE9) >= 6 && d12_residual == 0`, fail-open otherwise) + exact bit-31 `r10_dch10_ok_exact_b31()` (preserving `88/124` `E9L[31]=E9R[31]=1` wins). Cuts `dw18_0` survivors **`88.72%`** (`15,570 / 17,550`, **`8.86×`** fewer `f2acm9_calls`: `17,550 → 1,980`) on `kat190324` (`0.209s` min vs `0.212s` same-bin `v7p6`, `1.02×–1.47×` vs prior `v7p6` build) and kills **`6/6` (`100%`)** of `< 75g` `sub75_dp4_only` `dw18_0` false alarms with `v77_enum_lim=512` (`60.17s` vs `60.55s` total, `x2k_w047` `0.91–0.99s` vs `1.09s`). Verified **`0/585` FN**, **`KAT190324 = 124/124` wins / `124/124` `full39`**, `0` ASan/UBSan/LSan errors, and `aarch64` clean.
- **Why `alg_block_dead=1` matters:** High-LBD `164`-lit forgettable blocking clauses can be evicted by CaDiCaL's `reduce`, causing duplicate caps. Setting `alg_block_dead=1` emits irredundant blocking clauses on the disjoint `role=cut` `cap6` variables (still taint-tracked via `unverified_cuts` so `UNSAT` safely downgrades to `s UNKNOWN`), yielding **`2.78×–4.70×` more unique `cap6/min`** than an external `shaman P1_R1` loop on controlled 120 s `CH18V18` harvests.
- **Try it:**
  ```bash
  make plugins-prod
  python3 tools/annotate_w79_cnf.py --cnf stageA.cnf --meta stageA.meta.json --out stageA.w79.cnf
  build/shaman --fiber-plugin build/libfiber_sha256_w79_voltron.so \
    --fiber-args="voltron=1,v77_enum_lim=512,alg_block_dead=1,block_mode=cap6,block_on=da6,m_s2=1,m_da6=16,m_ge20=40,m_dp4=200,rr=65536" \
    --fiber-ledger w79_ledger.jsonl --fiber-max-cut-lits 256 --time=120 stageA.w79.cnf
  ```
  (Also includes [`plugins/libfiber_sha256_w45_v65.so`](plugins/README.md) for Wave-45 `50.34×` `caps/min-cpu` and `libfiber_fuse_sfs_mitm.so` for `41R`/`42R` FUSE SFS base cores.)

### 2. Standalone `CH18V20`, `CH18V21` & Wave-83 `CH18V22` Goldilocks CNF Builders (`tools/sha256/`)
- **What they do:** Generate `q_`-annotated Stage-A DIMACS CNFs for `< 75g` 39-round SHA-256 K31-NAF5 cap hunting with **zero external repo dependencies**:
  - **`build_ch18v20_r14elim.py`** adds just **1 fresh 32-bit word (`e11L`, mode `r14_elim`)** enforcing the eliminated Round-14 (`dW[14] == 0`) coupled-A7 identity (`100%` `R14` survival, **`4.76×` faster** than 2-var `full_qb`).
  - **`build_ch18v21.py`** adds Wave-82 `--b0-parity`, `--ctz10-zero`, and `--min-hw-e10 K` (`e202_v21_lite` `+3v/+18c` doubled `R14=OK` SAT yield **`2/10 → 4/10`, `1.98×`**, and lifted `s2L` **`4.75×`**).
  - **`build_ch18v22_goldilocks.py` (Wave-83 Goldilocks breakthrough):** Adds `--hw-a10-open` (removing `hw_a10_set=(1..4)`, which silently blocked `x2k_w047`'s exact 13-word trunk: **`0.233s UNSAT → 1.761s SAT`**) and `--hw-e11-max 18` (`+389v / +1,511c` exact complement sequential counter targeting the verified **`585/585` (`100%`) `hw(xE11) <= 18` Goldilocks band** — whereas `0/4,016` prior `sub75_dp4_only` Stage-4 rows fell in `<= 18`!). On pinned `2T` A/B (`50` jobs, `25s`): **`d2202_v22_gold18`** hit **`3/10` (`0.810` caps/CPU-min, `1.58×` vs `d2202_v21`'s `0.514`/min)** with **`3/3` in `hw(xE11) ∈ [10,15,18]`** (vs `0/2` for `d2202_v21`), and **`e202_v22_gold18`** put **`2/2` in `[15,16]`** (**`5/5 = 100%`** `<= 18` combined vs `1/4 = 25%` on `CH18V21`; no `< 75g` `R0..R38` witness minted yet).
- **Try it:**
  ```bash
  python3 tools/sha256/build_ch18v22_goldilocks.py --help
  python3 tools/sha256/build_ch18v22_goldilocks.py --selftest --shaman build/shaman
  python3 tools/sha256/build_ch18v22_goldilocks.py --arm d2202_v22_gold18 --out-dir ./ch18v22_out
  python3 tools/sha256/build_ch18v22_goldilocks.py --arm e202_v22_gold18 --out-dir ./ch18v22_out
  python3 tools/sha256/build_ch18v21.py --arm e202_v21_lite --out-dir ./ch18v21_out
  python3 tools/sha256/build_ch18v20_r14elim.py --arm e202_ctz14 --mode full_qb --out-dir ./ch18v20_out
  ```

### 3. Reduced-Round BLAKE3 Collision, `G0<->G4` Fiber Plugin & Trail Search (`blake3_shaman`, `libfiber_blake3_g0g4.so`, `decoupled_solver.py`)
- **What it does:** Solves bit-exact reduced-round BLAKE3 collision instances (`R=1..7`) using `shaman`'s exact 4-bit pair-domain carry-pair DP propagator, searches 3-state signed-modular `{ZERO, PURE_MSB, HAS_LO}` differential skeletons (`signed3_sat_builder.py`), splits hard `R2+R3` instances with **`decoupled_solver.py`** (**`5.83×` faster** than monolithic on `R2({0,10})+R3(Folded)`: `0.8806s` vs `5.1376s`), and loads the new portable C99 **`libfiber_blake3_g0g4.so`** plugin (`plugins/fiber_blake3_g0g4.c`) to prune dead `r=3` `hw2_k15_j3` (`z2 = 0x80080000`) partial assignments early — lifting matched `2T` real-IV `6/8` runs from **`1/4` baseline → `4/4` SAT** (`12.45–19.02s`, `0` invalid cuts, zero `@omergoldz` witness/prefix reuse).
- **Key Wave-80 fixes:** `--sat` now passes CaDiCaL 3.1.0's valid `elimeffort=10, stabilizeonly=1, subsumeeffort=60` options (fixing silent option drops of removed 1.x names `elimreleff`/`subsumereleff`) and checks/logs every `S->set()` return value in both `blake3_shaman` and `blake3_shaman_fiber`; the multi-threaded portfolio in `blake3_shaman` is now anchored on `ww=0` default focus/stabilize alternation (the fastest `6/8` solver arm at `9.99s` on `hw2_k15_j3`).
- **Try it:**
  ```bash
  make plugins-prod
  make -C blake3 -j"$(nproc)" test
  python3 blake3/decoupled_solver.py --mode selftest
  blake3/build/blake3_shaman --sat --threads=2 --share=2 b3_instance.cnf
  blake3/build/blake3_shaman_fiber --fiber-plugin build/libfiber_blake3_g0g4.so \
    --fiber-args="flags=10,main_c2=1,max_cut_lits=128" --threads=2 --share=2 b3_r3_instance.cnf
  ```

### 4. Portable C99 Guard Packs (`include/lean4_0fn_guard_pack{,_v2}.h`) & `405`-Clause Lean-4-Proved `0`-FN Bank (`data/lean4_mined_0fn_clauses/`)
- **What they do:**
  - **`include/lean4_0fn_guard_pack_v2.h`** (strict ISO C99, `-std=c99 -O3 -Wall -Wextra -Werror -pedantic`, zero x86 intrinsics, zero heap, CUDA `__host__ __device__` & ARM64 ready, **100% backward-compatible with v1 `lean4_0fn_guard_pack.h`**) adds `14` new Wave-83 guards backed by the consolidated `405`-clause Lean-4-proved bank (`0.42–1.91 ns/call`, `0` FN across verified witness suites):
    - SHA-256 `R=39`: `r9_mod4`/`mod64` (`0.78–1.00 ns`, `75–98.4%`), `xa14_msb31_maj` (`0.98 ns`), `joint_e8_low9` (`1.01 ns`, `99.8%`), late-Stage-4 `r10_c9_b0_ok` (`~260 ns`, `+16` extra kills on `sub75_dp4_only`), plus v1 `stacked_s4` (`1.36 ns`, **`100%`** dead `sub75_dp4_seeds` kill).
    - SHA-256 `R=38` Table 5: `q19_6bit` (`0.82 ns`, `100%` random kill), `dw25_bit0_odd` (`1.91 ns`, `96.88%`).
    - SHA-256 `43R` SFS: `soliton_00182087_b0` (`0.63 ns`, `50%`), `rotl4_24_wrap` (`6.56 ns`, `62.58%`), plus v1 `addxor_exact` (`1.48 ns`, `99.993%`).
    - BLAKE3 `r=3`: `r1d4_dd1_mask` (`0.49 ns`, `100%`, `0/121` FN incl. `freecv`), `g0_comp_b2_cv4_parity` (`0.94 ns`, `100%`), `r1d4_a1_band` (`1.21 ns`, real-IV only `0/105`), plus v1 `hi9` (`0.36 ns`, real-IV only).
    - SHA-3-256: `chi5inv_diff_possible_u5` (`0.42 ns`, `69.04%` = `707/1,024`, `0` FN), `ker_theta_col_parity_ok` (`0.45 ns`, `50%`), `rc4_ox34_b0_ok` (`0.78 ns`, `20%`).
  - **`data/lean4_mined_0fn_clauses/`** ships ALL **`405` zero-overlap cross-wave pure-kernel Lean-4-proved `0`-FN clauses** (`47` H218 + `60` H224 + `70` H233b + `70` H242 + `78` H249 + `80` H253 = `136` `sha256_r39` + `28` `sha256_r38` + `41` `sha256_sfs43` + `98` `blake3_r3` + `102` `sha3_r6_r7`; `mined_clauses_master_v1_v6.json`, retaining `mined_clauses_master_v1_v4.json`).
  - **Honest measured A/B SAT injection results** (full tables & C99-vs-CNF deployment guide in [`data/lean4_mined_0fn_clauses/README.md`](data/lean4_mined_0fn_clauses/README.md)):
    - **BLAKE3 `r=3` `6/8` real-IV (`10` seeds, `20s`):** Lean `+v1–v4` real-IV units give **`3.28×` med / `3.43×` mean** (`10.91s → 3.33s`, `10/10` wins; Wave-82 `B_riv10` peaked at **`4.63×`** / `3.24×` med `8.64s → 2.67s`); bloated `+v1–v6` `rotr` seams regressed (`12.01s`, `0.28×` vs `v1–v4`) → keep `v5+v6` in C99!
    - **SHA-3-256 `r=6` `R0` (`cadical 1.7.3`, `4×10`, `15s`):** `+v1–v6` slashed conflicts **`646.5 → 11.5` (`56.22×` drop; `133.6×` on `h203_w3eq7`)** (`0.0178s → 0.0119s`; `+v1–v4` `0.0109s`, `13.33×` drop).
    - **SHA-256 `R=39` `CH18V21` (`10` seeds, `20s`):** Lean `+v1–v4` (`+158` cl) hit **`1.13×` all / `1.59×` both-SAT** (`5/10` SAT); bloated `+v1–v6` (`+398` cl) regressed (`2/10` SAT) → keep `v5+v6` in C99! *(Wave-82 `CH18V20` `+186` cl lifted `3/10 → 8/10` SAT, `1.43×` med.)*
- **Try it:**
  ```bash
  # Build & run both self-contained C99 guard-pack test suites (v1 247-cl & v2 405-cl):
  make build/test_lean4_guard_pack build/test_lean4_guard_pack_v2
  ./build/test_lean4_guard_pack && ./build/test_lean4_guard_pack_v2

  # Inspect the consolidated 405-clause master bank:
  python3 -c 'import json; d=json.load(open("data/lean4_mined_0fn_clauses/mined_clauses_master_v1_v6.json")); print(d["counts"])'
  ```

### 5. SHA-3 / Keccak-$f[1600]$ Differential & Internal-Differential Trails (`keccak_shaman`, `keccak_intdiff_shaman`)
- **What it does:** Finds minimum-weight SHA-3 / Keccak-$f[1600]$ differential trails (`keccak_shaman`) and Period-32 internal-differential trails for 6-round SHA3-256 (`keccak_intdiff_shaman`) using exact $O(1)$ trail-undo monotone $\chi_5$ weight bounds instead of bloated cardinality-counter CNF encodings. Both `-h` and `--help` now print usage and exit `0` immediately.
- **Try it:**
  ```bash
  make -C keccak -j"$(nproc)" test
  keccak/build/keccak_intdiff_shaman --help
  keccak/build/keccak_intdiff_shaman --mode free2 --obj-max 140 --timeout 30 --out trail.json
  ```

### 6. Wave-84: Register-Only 128-State S3 GPU Filter, `closer_v7p8` (`16× pmask11` + `b<=11` Coset Dedup), & `b0b0` Highway (`Z_0` + `Z_NEW` `9-XOR-ZC`)
- **What each tool/header can be used for (plain English):**
  - **`include/s3_exact_128_u64x2.h` (Register-Only Exact 128-State Stage-3 Filter):** Strict ISO C99 + CUDA (`__host__ __device__`) drop-in replacement for loose 32-state GPU Stage-3 filters (`0` FP, `0` FN vs the 18 KB `s3_r8_lut` Moore bisimulation of `COUPLED_192`). Stores the entire 128-state frontier in **two 64-bit registers (`lo`, `hi`)** with `0` bytes of shared memory / LUT / bank conflicts in ALU & SWAR64 modes (plus optional `72 B` `SEED18` and `136 B` `SEED136` const-mem modes; toggle `-DS3E128_ENABLE_SEED72=0` for strict 0-byte builds). Tested by `tests/test_s3_exact_128.c` under `-std=c99 -O2 -Wall -Wextra -Wpedantic -Werror` and `-march=x86-64` (`0` AVX/AVX2/AVX-512 instructions).
  - **`plugins/closer_v7p8_wave84.{h,c}` (Wave-84 Zero-FN Closer):** Backward-compatible Wave-84 closer (`KAT190324 = 124/124`, `0/585` FN, `ASan+UBSan` & `aarch64` clean) adding:
    1. `v84_s3_mode` (`0`=`s3_r8_lut` ref, `1`=`0-B` ALU, `2`=`72-B` `seed72` default),
    2. `v84_pmask_restarts` (e.g., `16×` randomized deterministic 32-bit `pmask11` restarts preventing `EL11[0..19]` prefix freeze when fibers exceed `lim_el11_per_w16`), and
    3. `v84_coset_dedup` (`b<=11` `m5_a17` coset invariance dedup keyed by `(lns_idx, el14, w17l & 0xfff)` exploiting `ds1(W17) mod 4096 == 0`, `0`-FN),
    while supporting **`req_odd = 0` (`b0b0` even-`dE11` highway)** cleanly out of the box.
  - **`plugins/fiber_sha256_w79_voltron.cpp` (`req_odd=0` `b0b0` fix):** `verify_w79_dna()` now checks `ctx->probe_req_odd` before rejecting even `dE11` (`b0b0`) trunks when `AL8..AR10` are present. The default `req_odd=1` behavior is unchanged.
  - **`tools/sha256/build_ch18v31_b0b0_wave84.py` (Unified `b0b0` Highway + `Z_NEW` `9-XOR-ZC` CNF Builder):** Standalone Stage-A DIMACS CNF builder (zero external repo deps; imports `tools/compact_q4bp_cnf.py`) combining:
    - **`B0B0_PRESETS` (`dE11_b0 = 0 & dE12_b0 = 0`):** Arm 1 `Z_0_B0B0_2200` (`xE17 in {0x01084801, 0x01184841}`, `dE16 = 0xffffe200`, `xE14 in {0x28, 0x04000028}`), Arm 2 `Z_NEW_B0B0_4801_E200` (`0x01084801 + 0xffffe200`), and Arm 3 `Z_NEW_B0B0_7801_FE00` (`0x01087801 + 0xfffffe00`) with `9-XOR-ZC` (`compact48`, `0` aux vars), `w16[13] = 0, w16[14] = 1`, `c q_delta D 14`, NO `R13` in CNF, `0` `E12`/`E11` Sinz counters, optional `--with-v1v4` 0-FN guards, and optional `--with-fiber-headers`.
    - **`WAVE84_PRESETS` (`CH18V30_Z0` + `CH18V30_ZN`):** `Z_0` (`xE14 = 0x14`, optional `--odd-de10` / `--gold18`) and `Z_NEW` (`dA16 = 0xfdfe0000`, `xW16 = 0x33006000`, `compact48`/`direct60` `9-XOR-ZC`), plus the proven-UNSAT `Z_0` trap guard.
- **Try it:**
  ```bash
  # Register-only exact 128-state S3 filter & Wave-84 closer tests:
  make build/test_s3_exact_128 build/test_closer_v7p8
  ./build/test_s3_exact_128 && ./build/test_closer_v7p8

  # Wave-84 unified b0b0 + CH18V30 Z_NEW 9-XOR-ZC CNF builder:
  python3 tools/sha256/build_ch18v31_b0b0_wave84.py --selftest
  python3 tools/sha256/build_ch18v31_b0b0_wave84.py --list-presets
  python3 tools/sha256/build_ch18v31_b0b0_wave84.py --preset arm1_z0_4801_x28 --with-fiber-headers --out-dir ./b0b0_cnfs
  python3 tools/sha256/build_ch18v31_b0b0_wave84.py --preset arm2_zn_4801_e200 --with-v1v4 --out-dir ./b0b0_cnfs
  python3 tools/sha256/build_ch18v31_b0b0_wave84.py --preset arm3_zn_7801_fe00 --with-fiber-headers --out-dir ./b0b0_cnfs
  python3 tools/sha256/build_ch18v31_b0b0_wave84.py --preset zn_7801_x10_9xor --out-dir ./wave84_cnfs

  # Run w79 Fiber Oracle on a b0b0 (even-dE11) CNF with req_odd=0:
  build/shaman --fiber-plugin build/libfiber_sha256_w79_voltron.so \
    --fiber-args="voltron=1,req_odd=0,max_he12=32,alg_block_dead=1,block_mode=cap6" \
    --time=120 ./b0b0_cnfs/arm1_z0_4801_x28.cnf
  ```
- **Wave-84 Credits:** **Lamb (`@lamb356`)** (`b0b0` highway, `Z_NEW` `9-XOR-ZC`, `CH18V30_Z0`, `m5_a17` Coset Invariance, `he12 >= 15` catch), **CyberAxe (`@Jbenisek`)** (`carry-knife=5` `q_delta` discovery, `pmask11` restarts, T1-only `ok26` catch, `R5` `W24` closure, `xA14[31]==1` MSB law, `start_step=13` closer), **Dariia Porechna (`@dariolina`, valid Yukon `ef0e26f8-c821-488c-9326-8eaf0b223028`)** (foundational SHA-256 Double-Claw / `< 2^80` collision track), and **Devon Jonte** (`devonjonte/hash-collision-frontier`).

#### Exact `O(1)` / `O(32)` `dW[18]` Preimage Inverter (`include/dw18_modnaf1_inv.h`)
- **What it does:** Strict ISO C99 + CUDA (`__host__ __device__`) zero-LUT, zero-heap drop-in header solving SHA-256 `R=39` Round-11 `dW[18]` (`dE8 = 0x80000000`, `E8R = E8L ^ 0x80000000`) directly via the exact 32-bit algebraic identity (zero bit-31 exception):
  ```text
  ((E8L ^ flip) & xE10) == S0 + target   (mod 2^32)
  ```
  where `xE10 = E10L ^ E10R`, `M = (~E10L) & E10R`, `P = E10L & (~E10R)`, `Z31 = ((~E10L) & (~E10R)) & 0x80000000`, `flip = M | (P & 0x80000000)`, and `S0 = (0 - r_base) + M - Z31`.
- **Measured speed & kill power (`-O3`, pinned single thread):**
  - **`T = 0` exact affine-fiber inverter (`dw18_exact_t0_inv`):** **`1.87 ns/row`** (`1.24–3.44 ns/row`, **`796,874×`** on `sub75_dp4_only` / **`514,126×`** on `kat190324` vs forward `E8L` enumeration), returning `(mask = xE10, val)` covering all `2^(32 - popcnt(xE10))` solutions.
  - **`mod_naf(dW[18]) <= 1` (all `65` targets `{0} U {±2^j}`):** `O(1)` **`dw18_modnaf1_fast` / `dw18_modnaf1_mask`** runs in **`7.99–8.84 ns/row`** (**`168,629×–221,171×`** speedup vs forward `E8L` enumeration; `O(32)` 5-state carry automaton `dw18_modnaf1_dp`: `39.22–74.51 ns/row`, witness reconstruction `dw18_modnaf1_witness`: `52.38–73.31 ns/row`).
  - **Joint `R10` `dCh10` carry intersection (`dw18_t0_with_r10_carry_dp`):** Pinning `E8L` on `xE10` inside `R10`'s exact-bit-31 `dCh10` carry DP cuts `R10 mod64` + `T = 0` survivors from `1.950%` to **`0.3115%`** (**`84.03%` extra kill / `6.26×`**) at `+22.36 ns` hot-path cost (`1.14–1.64 ns/row` amortized after `T = 0`).
  - **Verification:** **`0/585`** core FN, **`0/124`** `KAT190324` FN, **`0`** mismatches across exhaustive `E8L` brute force, `ASan+UBSan`, and CUDA `__CUDACC__` macro checks, and **`11/11` pure-kernel Lean 4 theorems** (`0` `sorryAx`, zero imports, zero `native_decide`/`bv_decide`). Tested by `tests/test_dw18_modnaf1_inv.c` (`-std=c99 -O2 -Wall -Wextra -Wpedantic -Werror`, `-march=x86-64` `0` AVX/AVX2/AVX-512 instructions).
- **C99 / CUDA drop-in example:**
  ```c
  #include "dw18_modnaf1_inv.h"

  uint32_t mask, val;
  if (!dw18_exact_t0_inv(E10L, E10R, r_base, &mask, &val)) {
      return 0; /* ~1.9 ns: no E8L satisfies dW[18] == 0 */
  }
  /* Optional joint R10 dCh10 carry check (exact bit-31, 84.03% extra kill): */
  if (!dw18i_r10_dch10_masked_ok(E9L, E9R, rem10, mask, val)) {
      return 0;
  }
  /* Or check all 65 mod_naf(dW[18]) <= 1 targets in ~8.0-8.8 ns: */
  if (dw18_modnaf1_fast(E10L, E10R, r_base)) {
      uint32_t e8l, j; int sign;
      dw18_modnaf1_witness(E10L, E10R, r_base, &e8l, &sign, &j);
  }
  ```
  ```bash
  make build/test_dw18_modnaf1_inv && ./build/test_dw18_modnaf1_inv
  ```
- **Attribution:** **Lamb (`@lamb356`)**, **CyberAxe (`@Jbenisek`)**, **Dariia Porechna (`@dariolina`, valid Yukon `ef0e26f8-c821-488c-9326-8eaf0b223028`)**, and **Devon Jonte** (`devonjonte/hash-collision-frontier`).

---

## 1. Prerequisites, Prebuilt Releases & Building (`docs/BUILDING.md`)

- **What you need to compile from source:** C++17 compiler (`g++ >= 10` or `clang++ >= 13`), `make`, `git`, Python `>= 3.10` (`shamagic` / `pairspec` / `crosscheck`), Rust `>= 1.75` (`trail-rs` / `shamagic-rs`), and NVIDIA CUDA Toolkit (`nvcc >= 11.8`, or **`>= 12.8`** for `sm_120` Blackwell) for `gpu/`.
- **Prebuilt Releases:** Download ready-to-run Linux binaries on the **[GitHub Releases](https://github.com/0xplemonade/shaman/releases)** page — including **`x86_64-generic`**, **`x86_64-v3` (AVX2/BMI2)**, **`x86_64-v4` (AVX-512)** CPU bundles and **`sm_61` (GTX 1070/1080 Pascal)**, **`sm_80` (Ampere)**, **`sm_89` (RTX 4090/L4 Ada)**, **`sm_90` (H100 Hopper)**, **`sm_120` (RTX 5090 / PRO 6000 Blackwell)**, and universal **`cuda-fatbin`** GPU bundles.
- **For maximum speed & architecture porting:** prebuilt binaries are great for quick runs, but for heavy campaigns **build locally with `-O3 -march=native -flto` + PGO + LLVM BOLT (`-Wl,--emit-relocs` + `perf` + `llvm-bolt`)** and tune for your exact CPU/GPU micro-architecture (Intel AVX-512/BMI2/SHA-NI, AMD Zen 2/3/4/5 CCX/BMI2, ARM64/Apple Silicon `mcpu=native` + `EOR3`/`BCAX`, NVIDIA `LOP3.LUT`/`SHF.R`/SMEM across `sm_61..sm_120`, or porting `shaman` to new ARX ciphers) — see **[`docs/BUILDING.md`](docs/BUILDING.md)**!

```bash
# Fetch and build pinned CaDiCaL 3.1.0 (MIT, fetched not vendored):
scripts/fetch-deps.sh

# Optional: also fetch Nejati's collision encoder + espresso (needed by shamagic / pairspec)
# and/or the published SHA-256 encodings (~0.5 GB):
WITH_ENCODER=1 scripts/fetch-deps.sh
WITH_DATA=1 scripts/fetch-deps.sh

# Build shaman, auditor, and run all C++ unit tests (~7.8M differential & brute-force checks):
make -j"$(nproc)"
make build/audit test
```

### Quick Start (`shamagic` + `shaman`)

```bash
# Compile & solve a JSON paired-lane spec in one command (requires WITH_ENCODER=1):
python3 tools/shamagic.py run examples/sfs20_demo.json /tmp/sfs20_out --cpu 60

# List premade heuristic presets and run with one (e.g. ww-pruned):
python3 tools/shamagic.py presets
python3 tools/shamagic.py run examples/sfs16_firststep_demo.json /tmp/fs16_out \
  --first-step 8 --preset ww-pruned --cpu 60 --seed 1

# Or build a pruned CNF separately:
python3 tools/shamagic.py build examples/sfs16_firststep_demo.json /tmp/fs16.cnf --first-step 8
build/shaman --expect=replay --ww-decide=2 --model --seed=1 /tmp/fs16.cnf

# Run on a published 21-step semi-free-start encoding (requires WITH_DATA=1):
build/shaman --seed=0 third_party/sha256-data/sfs/encodings/21-sfs.cnf

# Run the pairspec + prune_firststep integration test suite (35 checks):
python3 tests/test_pairspec.py
```

### Bring Your Own SHA-256 CNF (`c q_*` Tags + Recommended Presets)

If you already have your own SHA-256 differential CNF encoder (e.g. T1-eliminated or custom-pruned CNFs), you can attach `shaman`'s exact 4-bit pair-domain propagator directly via `c quotient_model 1` header comments (`tools/quotient_cnf.py` shows the full schema):
- `c q_word <NAME> <L0..L31> <R0..R31> <D0..D31>` — registers a 32-bit paired word (`0` for omitted/zero `D` vars; `shaman` also auto-derives root `D = 0` / `D = 1` units from binary `L == R` / `L != R` + XOR-gate clauses via `--prop-d`, on by default).
- `c q_map A|E|W <STEP> <NAME>` — maps registered words to SHA-256 steps (`A[t]`/`E[t]`/`W[t]`).
- `c q_S0`/`q_S1`/`q_s0`/`q_s1`/`q_ch`/`q_maj`, `c q_ae <STEP> ...`, `c q_ew <STEP> ...`, `c q_delta ...` — wires exact bit-slice, 6-operand virtual EW adder, and modular delta propagation.

**Recommended flag presets on custom SHA-256 CNFs:**
```bash
# Multi-hour SAT hunt (forgettable reasons + bounded short-lemma retention, zero RSS bloat):
build/shaman --model --no-verify-model --threads=4 --share=8 \
  --w-elim --elim-e2 --dual-e2 --comp7 --ew-adder --carry-knife=5 \
  --keep-short-reasons=12 --diff-phase --set stabilizeonly=1 --set rephase=0 instance.cnf

# Fast backward-cavity / differential-first screening (--dx-first or --ww-decide=4):
build/shaman --model --no-verify-model --dx-first --diff-phase \
  --w-elim --elim-e2 --dual-e2 --comp7 --ew-adder --carry-knife=5 instance.cnf

# Audit propagator reason clauses independently against the raw CNF:
build/shaman --no-verify-model --ew-adder --carry-knife=5 --audit=/tmp/reasons.txt --time=5 instance.cnf
build/audit instance.cnf /tmp/reasons.txt 200 2000
```

Key `shaman` CLI options (`build/shaman --help` for the full list):
- `--seed=N`, `--time=S`, `--cpu-time=S`, `--conflicts=N`
- `--threads=N`, `--cores=0,1,...`, `--share=MAX_LEN` (multi-threaded portfolio with clause sharing)
- `--ww-decide=1..4`, `--ww-v2` (word-wise modular-difference decision heuristic ported from `cadical-sha256`, dead-state pruning, and upgraded exact 32-bit carry-set DP `ww-v2`)
- `--w-elim`, `--elim-e2`, `--dual-e2`, `--comp7`, `--ew-adder`, `--joint-mc`, `--gauss-stride2` (Lean-4-verified W-schedule 5-word, 2-step, stride-9 `'z'`, and 3-step `'q'` eliminators; 2-step E/dual-E, 7-word compression, 6-term EW adder, joint Maj/Ch, and stride-2 GF(2) propagators)
- `--r10ab-only`, `--m9-r10-prop`, `--m9-cb-decide`, `--f1-r12-dfa` (`--f1-conflict-only`), `--dw27-prop` (`--dw27-conflict-only`), `--r18-dfa` (`--r18-conflict-only`), `--m9-exact-2048` (`--m9-exact-conflict-only`) (exact opt-in R=39 coupled modular & bit-automaton propagators — eliminated `R10/11/12` deltas, 8-state Step-12 `Ch` DFA, 336-state `dW27` schedule-closure propagator, coupled Step-18 `dA18==H`/`dE18==0` DFA, and 256-byte 2,048-state factored `M9` tuple bitset propagator, each structurally auto-gated with `0%` overhead when omitted)
- **Native Quotient-4BP & `(v, x)` Mode (`c quotient_model 1`, `tools/quotient_cnf.py`):** automatically activates when a CNF carries `c quotient_model 1` + `c q_*` directives (`q_word`, `q_word_vx`, `q_meta`/`q_r40_meta`, `q_s0/s1/S0/S1`, `q_ch/maj`, `q_add`, `q_ae`, `q_ew`, `q_delta`, `q_xor`, `q_map`) for T1-eliminated, zero-spine-unified (`base=0x9`) and native `(v, x)` (`base=0xF`) compact encodings, and `c q_*` directives (including `c q_add` with real or `VIRT` carries) can also augment Nejati models
- **Round Modes, `R3MaxXorProp`/`R40ConeProp`, `KC-2`, & Granular Controls (`v0.5.0`):** `--mode=auto|r39|r40|r41|r42|sfs|generic`, `--sha-mode=auto|r39|r40|r40-px|r40-b31|r41|r41-fuse28|r42|r42-fuse29|r43..r64|sfs|generic`, `--rounds`/`-r`, `--shift`, `--kick-bit`, `--mod-sigma`, `--preset=default|plain|fast|prop|focused|turbo|r39-m9`, `--phase-init=off|protect_x|all_flip|kc2`, `--phase-release=first|0|N`, `--kc2=off|phase|full`, `--r3max-xor`, `--shift-cone`, `--dual-closure`, `--topo-prior`, `--ew-conflict-only`, `--ew-bwd-local`, and `--virt-conflict-only` (keeping `R=39` solving bit-exact when omitted; see [`docs/USAGE.md`](docs/USAGE.md))
- `--dir=middle_out|top|bottom|pincer_in|entropy_pincer|vertical_lsb|wordwise_pincer`, `--first-step=N`, `--last-step=N`, `--cut-lo=N`, `--cut-hi=N` (directional & cavity-window steering)
- `--bangbang=cycle|stagnation|bimodal|uniform`, `--bangbang-epoch=E`, `--carry-knife=N`, `--wavefront-mcao=N`, `--seismic-*`, `--pincer-*`, `--spectral-sat` (adaptive epoch switching, carry-knife, time-reversed wavefront energy, seismic ETAS/RTM/hypoDD restarts, polar pincer, and Fourier-null phase priors)
- **Neural heuristics (`--nnue*`, `--wc-prior`, `--wc-v2`, `ml/`):** Stockfish-style `138 ns` `SHA-NNUE-CF` incremental accumulator (AVX-512 VNNI / AVX2 / portable Scalar; cooldown-gated soft restarts only, zero unsound pruning) and `< 100 KB` `INT8` `WeightCraft v2` (`~1.4 µs/eval` neural opening prior with exact E6 feasibility mask), plus full PyTorch/JAX training, distillation, and zero-label Energy-GRPO self-play pipelines in [`ml/`](ml/)
- **Shared-memory fleet blackboard & in-process benchmarkers (`--daemon-shm=PATH`, `--worker-id=N`, `--bench-cubes=FILE`, `--bench-cnfs=FILE`):** POSIX shared-memory cross-process cube/clause blackboard (`src/g4_shm_blackboard.hpp`) and zero-subprocess-overhead `BENCH_JSON` benchmark runners
- **Optional CaDiCaL 3.1.0 patches ([`patches/README.md`](patches/README.md)):** Keep stock unmodified CaDiCaL 3.1.0 by default, or opt in to `cadical_automod_v25.patch` (`WITH_V25=1`, `--automod-g3m1`/`--sha-carry-phase`) and/or `cadical_ext_reason_fast.patch` (`WITH_EXTFAST=1`, zero-alloc `gtab` glue + `extreasontier3` + `extminreasons`; disjoint, compose in either order)
- **Fiber Oracle v1 Plugins ([`plugins/README.md`](plugins/README.md)):** Versioned `dlopen` ABI (`src/shaman_fiber_oracle.h`) shipping **6 production plugins** (`make plugins-prod`): **`fiber_sha256_w79_voltron`** (Wave-79 `< 75g` R=39 Voltron closer `closer_v7p5_embed.{c,h}` with `F3_r13`, `199.4×` `F2_ac+M9_u2`, `d12==0`-guarded `b18` gap-jump, exact 4-state `(bw, c10)` `T=0` Inverse-MITM, and `alg_block_dead=1` closed-loop dedup delivering `2.78×–4.70×` unique `cap6/min`), **`fiber_sha256_w45_v65`** (Wave-45 + embedded S46 `closer_v65`, `50.34×` exact / `50.0×` rounded `caps/min-cpu`, `kat190324 = 124/72`), **`fiber_blake3_r3_h78`** (`blake3/build/blake3_shaman_fiber`, `2.82×` vs pre-pinned / `>2.47×` hard `2T` `m11,m13`-free), **`fiber_blake3_g0g4`** (portable C99 BLAKE3 `r=3` `G0<->G4` coupled oracle), **`fiber_fuse_sfs_mitm`** (`FUSE-28`/`29`/`R` SFS core harvester, `1,876/1,876` `41R` & `3,539/3,539` `42R` verified cores; `tools/gen_fuse_core_cnf.py` with `42r_b12` `xe=0xc10c0020` fix), and **`fiber_r40_r3max`** (`R=40/41/42` `R3_MAX_0G` `DUAL_R_{17+sh}` / `b=31` cone / `F_{16+sh}`/`F_{25+sh}` thread-safe oracle)
- `--auto-plain` (gracefully falls back to `--plain` with a `c note:` warning when a compact core CNF omits Nejati SHA-256 model headers, while refusing fallback if `--share>0`/`--keep`/`--char-profile`/`--joint-delta`/`--daemon-shm` are active)
- `--model`, `--expect=replay`, `--audit=FILE`, `--assume=FILE`, `--implied=FILE`, `-q`
- `--set NAME=VALUE` (pass any CaDiCaL option, e.g. `--set stabilizeonly=1`)

---

## 2. `trail`: Rust Signed-Difference Characteristic Searcher (`trail-rs/`)

```bash
cd trail-rs
cargo build --release          # links ../third_party/cadical by default, or set CADICAL_DIR=...
cargo test --release
python3 -B tests/replay_parity.py target/release/trail

# Verify a pairspec collision witness independently:
target/release/trail check-collision tests/fixtures/sfs20_pair_result.json 20 19 21
```

See [trail-rs/README.md](trail-rs/README.md) for `.cvc` solving, incremental minimization, and neighborhood search (`--keep`/`--free`/`--differ`).

---

## 3. `gpu/`: CUDA 4-Bitplane Propagator (`gpu/`)

```bash
cd gpu
make test-cpu                  # exhaustive CPU verification of sha256_4bp.cuh (no CUDA needed)
make ARCH=sm_80 test-gpu       # build & run CUDA kernels (set ARCH=sm_61 / sm_80 / sm_89 / sm_90 / sm_120)
```

See [gpu/README.md](gpu/README.md) for details on Mapping A (warp Kogge–Stone carry DP) and Mapping B (`LOP3.LUT` + `SHF.R` LNS / SMEM schedule cube filters).

---

## 4. Premade Heuristics & Writing New Ones (`heuristics/`, `docs/HEURISTICS.md`)

`shaman` ships with **20 heuristic presets** in [`heuristics/presets.json`](heuristics/presets.json) (**19** ready-to-use in the default build: `default`, `ww-classic`, `ww-fixed`, `ww-pruned`, `ww-msb`, `mendel-msb`, `step-desc`, `portfolio-4t`, `ww-v2`, `hybrid-middleout`, `carry-knife`, `wavefront-energy`, `seismic-etas`, `pincer-combo`, `wc-v2`, `nnue-adaptive`, `wc-v2-nnue`, **`wave12-ram-keep8`**, **`wave12-shared-ram10`**; plus **`wave12-scp-keep8`**, which requires building with `make SHAMAN_CADICAL_V25=1`) usable via `tools/shamagic.py run ... --preset <NAME>`, plus a template zero-C++ phase-bias generator ([`heuristics/example_phase_gen.py`](heuristics/example_phase_gen.py)).

See **[`docs/HEURISTICS.md`](docs/HEURISTICS.md)** for a complete guide to:
- selecting and tuning the premade presets,
- prototyping new heuristics in Python without recompiling (`--phases`, `--decide-phases`, `--char-profile`, `--implied`), and
- implementing and auditing new native C++ decision heuristics inside `ShaProp::cb_decide()`.

---

## Repository Layout

- `src/` — `shaman` C++17 solver (`pairtab`, `ew_adder`, `model`, `round_profile`, `kc2_adaptive`, `r3max_prop`, `shaprop`, `wordwise`, `wavefront_mcao`, `seismic_optics`, `carry_knife`, `bangbang_switch`, `pincer_*`, `spectral_prior`, `sha_nnue`, `sha_nnue_cf_weights`, `weightcraft_heuristic`, `weightcraft_v2_distilled`, `g4_shm_blackboard`, `automod_v25`, `main`)
- `ml/` — PyTorch/JAX training, CarryFormer/DualPrior v2 teacher-student distillation, C++17 INT8 header export, and zero-label Energy-GRPO / ReST-EM self-play pipelines (`train_sha_nnue.py`, `distill_nnue_from_carryformer.py`, `weightcraft_net.py`, `dualprior_v2_jax.py`, `weightcraft_v2_student.py`, `distill_weightcraft_v2.py`, `export_weightcraft_v2_hpp.py`, `train_energy_grpo.py`)
- `patches/` — Optional CaDiCaL 3.1.0 patches: `cadical_automod_v25.patch` (`WITH_V25=1`) and `cadical_ext_reason_fast.patch` (`WITH_EXTFAST=1`); see [`patches/README.md`](patches/README.md)
- `include/` — `lean4_0fn_guard_pack.h` (v1, `247` clauses), `lean4_0fn_guard_pack_v2.h` (v2, `405` clauses, backward-compatible portable ISO C99 / CUDA / ARM64 zero-dependency `0`-FN bitwise guard packs), and `s3_exact_128_u64x2.h` (Wave-84 register-only exact 128-state Stage-3 Moore filter, 0-B ALU/SWAR64 + optional 72-B `seed72`/136-B `seed136`, ISO C99 + CUDA)
- `plugins/` — Fiber Oracle v1 `dlopen` plugins ([`plugins/README.md`](plugins/README.md)): 6 production plugins (`fiber_sha256_w79_voltron.cpp` with `req_odd=0` `b0b0` fix + `closer_v7p5_embed.{c,h}` + `r10_c9_dp64.h`, plus Wave-84 `closer_v7p8_wave84.{c,h}` integrating `s3_exact_128_u64x2.h`, `pmask11` restarts & `b<=11` coset dedup; `fiber_sha256_w45_v65.cpp` + `closer_v65_embed.{c,h}`, `fiber_blake3_r3_h78.cpp`, `fiber_blake3_g0g4.c`, `fiber_fuse_sfs_mitm.cpp`, `fiber_r40_r3max.cpp`) + 2 ABI demo fixtures (`fiber_toy_planted_sat.cpp`, `fiber_blake3_slide_demo.cpp`)
- `data/lean4_mined_0fn_clauses/` — **`405`** zero-overlap cross-wave, pure-kernel Lean-4-proved `0`-FN auto-mined CNF clauses & C99/GPU guards (`47` H218 + `60` H224 + `70` H233b + `70` H242 + `78` H249 + `80` H253; `mined_clauses_master_v1_v6.json` + retained `mined_clauses_master_v1_v4.json`) across SHA-256 `R=39`/`R=38`/`43R`, BLAKE3 `r=3`, and SHA-3-256 `r=6`/`r=7`
- `blake3/` — BLAKE3 (`R=1..7`) ARX port (`blake3_shaman`, `blake3_shaman_fiber`, `blake3_diff_opt`, `gen_blake3_cnf.py`, `gen_blake3_diff_cnf.py`, `blake3_ref.py`)
- `keccak/` — SHA-3 / Keccak-$f[1600]$ IPASIR-UP differential & internal-differential trail solvers (`keccak_shaman`, `keccak_intdiff_shaman`, `keccak_ref.{c,py}`)
- `tools/` — `shamagic.py` (auto-CNF CLI), `sha256_zero_ordinal_2bit.py` (exact `sigma_0`/`sigma_1` carry-automaton + GF(2) coset counter/enumerator, zero-ordinal `T` & exhaustive signed-weight-<=2 `dW_7` partner finder with `R4106_v6`/`R42_05FE_0137` presets, and GF(2) affine-hull / bucketed pinning helpers), `attach_r40_deltas.py` (optional idempotent `c q_delta` generator + `--self-test`), `attach_fiber_r40_trunks.py` (idempotent `R=40/41/42` `c fiber_*` annotator + synthetic `--self-test`), `sha256/build_ch18v31_b0b0_wave84.py` (unified Wave-84 `b0b0` highway + `CH18V30_Z0`/`ZN` `9-XOR-ZC` CNF builder + `--selftest`), `sha256/build_ch18v22_goldilocks.py` (standalone Wave-83 `CH18V22` Goldilocks `--hw-a10-open` / `--hw-e11-max 18` CNF builder + `--selftest`), `sha256/build_ch18v21.py` (standalone Wave-82 `CH18V21` `e202_v21_lite` / `d2202_v21` / `b104_v21_lite` CNF builder + `--selftest`), `sha256/build_ch18v20_r14elim.py` (standalone Wave-81 `CH18V20` 1-var `r14_elim` CNF builder + `--selftest`), `gen_fuse_core_cnf.py` (FUSE-28/29/R base-core DIMACS CNF generator with `42r_b12` `xe=0xc10c0020` carry fix), `annotate_w79_cnf.py` (Wave-79 `CH18V18` `< 75g` `c fiber_trunk`/`c fiber_meta` annotator), `annotate_w45_cnf.py` (Wave-45 `c fiber_trunk`/`c fiber_meta` annotator), `quotient_cnf.py` (T1-eliminated zero-spine Quotient-4BP CNF builder & selftest), `compact_q4bp_cnf.py` (constant-folded, bit-sharing, column-canceling Quotient-4BP CNF optimizer & H-Flip/`b=29` emitter), `add_wave12_qs_annotations.py` (Wave-12 native `c q_s0`/`c q_s1` GF(2) + `w-elim` `q_deltas` + propositional `D=0` root-closure optimizer), `lift_dc_pruned.py` (standalone unmodified FIPS-180-4 39-round SAT-model lifter for `S89ELIM`/`E6W`/`free32k`/H-Flip CNFs), `fips_verify_r40.py` & `verify_r40_universal.py` (zero-`assert` standalone unmodified FIPS-180-4 R=40 verifiers with multi-`d6`, `ALL_3072`/`BEST21_128`, `K=128/256/512+`, and exact GF(2) carry-path DP `g_honest` evaluation), `uf_distill_miner.cpp` (standalone C++17 backtrackable Parity Union-Find + Quine-McCluskey exact `2^k` cube-to-clause prime distiller; `make uf_distill_miner`), `sha2_tail_auditor.py` (exact Row-20 spectrum optimizer & causal FIPS-180-4 verifier), `state_only_4bp.py` (schedule-free state-only 4BP CNF builder + full `0..end_step` CV-rewind FIPS-180-4 verifier, contributed by CyberAxe & Kestrel), `crosscheck.py`, `bench_solvers.py`, `sha256_exact_energy.py`, `pairspec.py`, `prune_firststep.py`, `audit.cpp`, `fix_characteristic.py`
- `shamagic-rs/` — Pure-Rust (`v0.2`) in-memory dual-lane SHA-256 GC SAT encoder (`R=40..64`), parameterized `--uf-k 1..4` Parity UF propagator, generalized hybrid CNF extender (`append-exp`/`append-exp40`), and `verify-json` verifier
- `proofs/` — Pure-kernel Lean 4 (`0 sorry`, `0 bv_decide`, `0 native_decide`, standard axioms only) soundness proofs for `shamagic-rs` 2-bit Parity UF / CNF gates, SHA-2 Quotient/`T1`-elim/dead-prefix/zero-spine bijections, the 40-round `r40-003` Quotient & 96-bit gauge bijection + `--w-elim`/`--dual-e2`/`--elim-e2` + 10-round 3-bit obstruction (`Sha256R40QuotientAndObstructions.lean`), the R=40 `|F_4| = 2^29` constructive bijection (`Sha256R40F4Cardinality.lean`), the 8-round `S_8`-steering bijection & schedule identities (`Sha256R40S8Bijection.lean`), the 13-theorem `BitVec 32` R=40 collapse anatomy (`Sha256R40CollapseAnatomy.lean`), and the all-width probability-1 BLAKE3 Round-2 MSB eraser + concrete `61 vs 63 B` `Fact P` witness
- `heuristics/` — premade heuristic presets (`presets.json`) and zero-C++ phase-hint generator (`example_phase_gen.py`)
- `docs/` — [`USAGE.md`](docs/USAGE.md) (complete how-to-use guide), [`BUILDING.md`](docs/BUILDING.md) (prerequisites, release matrix, PGO, LLVM BOLT & architecture porting guide), [`HEURISTICS.md`](docs/HEURISTICS.md) (premade & custom heuristics), and `core-rs/` (pure-Rust 4BP CDCL solver design & search specifications)
- `trail-rs/` — Rust signed-difference characteristic searcher, SIMD SHA-256 verifier, and replay parity checker
- `gpu/` — Header-only CUDA/C++17 4-bitplane SHA-256 propagator (`sha256_4bp.cuh`), massive-parallel VRAM-stack GPU DPLL solver with exact Steps `19..21` & H-Flip propagation (`gpu_pure12k_vram_dpll_s21.cu` + CPU verifier `test_s21_hflip_cpu.cpp`), dual-mapping GPU benchmark (`gpu_trail_prop.cu`), `R=16..64` CUDA schedule blaster (`sha256_schedule_blaster.cu`), exhaustive CPU verifier (`verify_cpu_ref.cpp`), and `gpu/research/` (7 standalone CUDA research engines: `gpu_schedule_sls`, `mps_fwi_blackwell`, `gpu_elser_rrr_q2b`, `cegis_gpu`, `a100_r40_lc_gpu`, `cuda_r39_hull_sfs`, `r41_r42_tail_probe`)
- `scripts/` — `fetch-deps.sh` (fetches pinned third-party dependencies into ignored `third_party/`) and `build-release.sh` (multi-CPU & multi-GPU release packager)
- `tests/` — brute-force pair-table tests, `(v, x)` / `R3MaxXorProp` / `Kc2Adaptive` / `RoundProfile` / `fiber_r40_r3max` unit & ABI tests, differential word-wise tests against `tests/ww_ref/`, stub propagator tests, `test_pairspec.py`, self-contained R=40 verifier tests (`test_verify_r40_universal.py`), and `R=40..42` tool self-tests (`test_r40_tools.py`)
- `examples/` — self-contained reduced-round SHA-256 JSON specs ready to run

---

## Related Repositories

- **[`0xplemonade/hash-collision-solvers`](https://github.com/0xplemonade/hash-collision-solvers)** — Standalone algebraic & collision solvers outside the SAT core: 5-round & 6-round FIPS-202 **SHA3-256** C99 solvers (Dickson canonicalization + freestanding `< 1 MiB` VOW engine) and 14-core OpenMP C++20 **Poseidon-Orchard** (255-bit Pallas NTT + Barrett + Half-GCD) collision finder + SAT/algebraic encoders.
- **[`0xplemonade/hash-trail-atlas`](https://github.com/0xplemonade/hash-trail-atlas)** — Verified companion dataset of **167** GPU-mined SHA-256 differential schedule champions spanning **`R=16..64`**, **40-round SHA-256** (`r40-003`, `W503`, `W506`, exact Quotient-11R builder, and verified `6R..10R` `S037a` partial-window concrete witnesses), R=28/29/38/39 signed-difference characteristics & specs, and BLAKE3 R=1..3 collision witnesses and differential trails (kept separate so `shaman` stays lean).
- **[`0xplemonade/sha2-double-claw`](https://github.com/0xplemonade/sha2-double-claw)** — Machine-checked Lean 4 formalization and FIPS-180-4 verifier of the SHA-2 Double-Claw + Neutral `E[5..7]` Absorption standard-IV lift discovered via `shaman`.
- **[`0xplemonade/hash-collision-frontier`](https://github.com/0xplemonade/hash-collision-frontier)** — **Our merged Lean 4 proof fork** (`23` zero-`sorry` pure-kernel modules already merged on `main`: synced through upstream Wave 124 + our modules across PRs #1–#10 on SHA-256 R=39/R=40, BLAKE3, SHA3/Keccak $\chi_5$, Poseidon-Orchard, and CDCL/4BP/2-bit-GC solver soundness; PRs #2–#10 are open upstream against `devonjonte/hash-collision-frontier`).
- **[`0xplemonade/poseidon-orchard-claw-barriers`](https://github.com/0xplemonade/poseidon-orchard-claw-barriers)** — Lean 4 formal claw impossibility proofs and empirical X-ray on Zcash Orchard Poseidon.

---

## Contributing

Contributions (new heuristics, ARX cipher ports, CPU/GPU micro-architecture optimizations, bug reports, and soundness audits) are very welcome — see **[`CONTRIBUTING.md`](CONTRIBUTING.md)** for the full build, verification, and cross-checking checklist!

---

## Authorship & AI Collaboration

I am a software engineer, not a mathematician — most of the mathematical derivations, Lean 4 formalizations, encodings, heuristics, and solver code across this project were developed in collaboration with AI models (**Gemini Neon**, **ChatGPT Sol / Astra**, and **Claude Opus / Fable**). Because of that, every Lean 4 theorem is machine-checked with `0 sorry`, every concrete collision is independently replayed against official reference implementations, and we strongly encourage cross-checking all critical SAT/UNSAT claims across independent solvers (`tools/crosscheck.py`).

---

---

## R=39 `< 80 g` Open Problem Toolkit & Constructive C99 DFAs

For researchers attacking the unsolved `< 80.00 g` 39-round standard-IV SHA-256 collision problem (`mod_naf == 0`, `<= 1 MiB` under `collision-gates-v3`), see **[`docs/R39_SUB80_OPEN_PROBLEM_AND_SOLVER_GUIDE.md`](docs/R39_SUB80_OPEN_PROBLEM_AND_SOLVER_GUIDE.md)** and our portable ISO C99 headers (`0` AVX/AVX2, `-Wall -Wextra -Wpedantic -Werror`, ASan+UBSan clean):

- **`include/w17_coupled_32st_dfa_r19.h`:** `32`-state / `256`-state (`8/8` `dW12` cosets) coupled `(T2_18 ∩ Ch18 ∩ xE17 ∩ R19_MSB)` `W17` DFA enforcing `nw17L[31] == (K_a[31] ^ AL16[31] ^ ca_31)` (eliminates the 50% unguarded R19 MSB leak: `65,536 → 32,768`, `8/8` cosets alive).
- **`include/dp20_r12_r11_w16_m9_dfa.h`:** `2048`-state M9-safe `w16` DFA (`100%` `M9`, `30.7×` live `w16` lift) + `20`-state `dp20` (`R12 ∩ R11_exact`) constructive `E9L` sampler + `0.455 ns` `bad_c10_3bit` prefilter + evolved Track-A2 spec (`g16_dp20_posthook_every_scar`, `215×` `KAT32` cold-start lift).
- **`tests/test_r39_sub80_dfas.c` & `tools/sha256_r39_sub80_barriers_auditor.py`:** Standalone C99 & zero-dependency Python verification against `KAT190324` (`0x01053803`) and `0xc68c4653` (`mod_naf = 1`).
- **Recommended `shaman` flags:** `shaman --sha-carry-phase --set phase=1 --set rephase=0` (`1.53×–1.74×` `R=39` SAT, `2.01×` live minting, `5.03×` on `R=40` `comp_only_r8_17`; reserve `rephase=1` for fast `UNSAT` refutation gates) and exterior-only pure-soft `--phases` (`2.68×` speedup, `0` false `UNSAT`).

---

## Citing & Giving Credit

If you find `shaman` useful or enjoy this work, **please consider starring the repository** ⭐ — it helps other cryptanalysis researchers discover the toolkit!

If you find a collision, differential trail, impossibility proof, speedup, or anything else of value using **`shaman`** (`shaman`, `shamagic`, `shamagic-rs`, `blake3_shaman`, `blake3_diff_opt`, `trail-rs`, or `gpu/`), **please mention `shaman` (`https://github.com/0xplemonade/shaman`) in your report, write-up, benchmark, or paper** to give credit!

You can also use GitHub's **"Cite this repository"** button ([`CITATION.cff`](CITATION.cff)) or the BibTeX entry below:

```bibtex
@software{shaman_arx_sat,
  author  = {0xplemonade},
  title   = {shaman: 4-Bit Pair-Domain ARX SAT Toolkit for SHA-256 and BLAKE3 Cryptanalysis},
  url     = {https://github.com/0xplemonade/shaman},
  version = {0.7.0},
  year    = {2026}
}
```

---

## Credits, Acknowledgments & Third-Party Licenses

`shaman` is released under the [MIT License](LICENSE). Full copyright notices and third-party license texts are collected in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) (and [tests/ww_ref/LICENSE](tests/ww_ref/LICENSE)).

Many thanks to the open-source tools and researchers whose work this toolkit builds on or takes inspiration from:

- **CaDiCaL 3.1.0** (`arminbiere/cadical`, MIT License — Armin Biere, Mathias Fleury, Nils Froleyks, Katalin Fazekas, Florian Pollitt, Tobias Faller; fetched via `scripts/fetch-deps.sh`, not vendored).
- **`cadical-sha256`** (`nahiyan/cadical-sha256`, MIT License — Nahiyan Alamgir, Saeed Nejati, Curtis Bright): inspiration for `--ww-decide`, with two unmodified MIT-licensed reference files in `tests/ww_ref/` for differential unit testing.
- **Saeed Nejati's SHA-256 Collision Encoder** (`nahiyan/cryptanalysis`, fetched not vendored), **`espresso-logic`** (`classabbyamp/espresso-logic`, MIT License, fetched not vendored), and **`nahiyan/sha256-data`** (published 20-step semi-free-start witness fixture in `tests/data/sfs20_seed1.json`).
- **Li, Liu & Wang** (EUROCRYPT 2024, `Peace9911/sha_2_attack`) and **Zhang et al.** (`Zhang-SDU/AutoSHA2Collision`) for the signed-difference `.cvc` models consumed by `trail-rs`.
- **De Cannière & Rechberger** (ASIACRYPT 2006), **Mendel, Nad & Schlaeffer** (ASIACRYPT 2011 / EUROCRYPT 2013), **Lipmaa & Moriai** (FSE 2001, `xdp+`), **O'Connor, Aumasson, Neves & Wilcox-O'Hearn** (BLAKE3 specification), **Bailleux & Boufkhad** (CP 2003), and **Sinz** (CP 2005) for the foundational differential-cryptanalysis, ARX, and cardinality-encoding methods.
- **NVIDIA Flare / Hyperflare** (`NVIDIA/hyperflare-inference`, `local-inference-lab/hyperflare-recipes`) for architectural inspiration around zero-Python Rust/CUDA orchestration, L2-aware buffer sizing, and GPU/CPU co-design in our GPU exploration work (no Flare code is included in this repository).
- **Dariia Porechna (`@dariolina`, valid Yukon `ef0e26f8-c821-488c-9326-8eaf0b223028`)**, **Lamb (`@lamb356`)**, and **CyberAxe (`@Jbenisek`, `Jbenisek/sha256-42r-sfs-collision`)** for foundational SHA-256 39-round Double-Claw, `|S17*| >= 2^k` multi-`W[17]` generator basis, 14-clause GAC `K_yz` CH18-V5 Supershell, 6-stage zero-rotation closer, `FUSE-28`/`FUSE-29` `41R`/`42R` SFS, and early-filter/finisher cryptanalytic architectures implemented in `tools/` and `plugins/`.
- **`@omergoldz` (Omer Goldzweig) & Devon Jonte (`devonjonte/hash-collision-frontier`)** for the 3-round BLAKE3 `{2, 3, 11, 13}` differential skeleton, signed3 abstraction, exact `adp` scorers, and ARX cryptanalysis insights leveraged in `blake3/shaman_r3_builder.py`, `plugins/fiber_blake3_r3_h78.cpp`, and `plugins/fiber_blake3_g0g4.c` (no external witnesses or prefixes are embedded or reused).
- **`Zz-Crypt`** for SHA-3-256 `r=6` (`PR #1963`) differential cryptanalysis lineage reflected in `data/lean4_mined_0fn_clauses/`.
- **`serde` & `serde_json`** (MIT / Apache-2.0, fetched via Cargo by `trail-rs`).
