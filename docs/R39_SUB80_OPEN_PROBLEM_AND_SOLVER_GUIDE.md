# Open Cryptanalysis Problem: Standard-IV 39-Round SHA-256 Below `80 g` (`mod_naf == 0`)

This document publishes the exact **unsolved `< 80.00 g` 39-round standard-IV SHA-256 collision problem** (under `collision-gates-v3`, `<= 1 MiB` circuit budget, exact `mod_naf == 0` schedule closure), the **4 exact algebraic & packaging walls** we proved blocking naive shortcuts, the **2 remaining open escape doors**, our **pure-kernel Lean 4 proofs**, **reusable constructive DFAs** (`2048`-state `w16_M9`, `32`-state R19-guarded `W17`, `20`-state `dp20` + `bad_c10_3bit`), and our complete **empirical dead-end ledger** so the community can avoid re-testing falsified paths and focus directly on breaking `< 80 g`.

> **Attribution:** Builds directly on **Dariia Porechna (`@dariolina`, valid Yukon submission `ef0e26f8-c821-488c-9326-8eaf0b223028`)**, **Lamb (`@lamb356`)**, **Jeremy Benisek (CyberAxe, `@Jbenisek`)**, **Devon Jonte (`@devonjonte`)**, and **`@omergoldz`**.

---

## 1. The Exact Unsolved Problem

On our verified `b = 31` (`s = 8`, `Z_0 = 0x06020000`) baseline **`KAT190324` (`xE17 = 0x01053803`)**, exact zero-MC tail pricing (`price_witness_tail_exact_v2p1`, `-73.163452 b`) gives **`81.901397 g`** — and even setting both `Side-A` and `S3B` to `0` gates cannot beat **`81.324320 g`**!

Crossing **`< 80.00 g`** (and targeting **`76.46–78.47 g`**) requires finding a **real, unmodified FIPS-180-4 core (`dW[26] = 0x80000000`, `dW[27..38] = 0`, `mod_naf == 0`, `M9` valid)** under one of the sparser `b = 31` `Z_0` crowns:

| Crown (`xE17`) | `(xE16, xE15, xE14)` Spine | Exact Tail (`v2.1`, `gap=0`) | Projected Score (`g`) | Status |
|---|---|---:|---:|---|
| **`KAT190324` (`0x01053803`)** | `(0x200, 0x20000000, 0x1)` — **`(1,1,1)`** | `-73.163452 b` | `81.901397 g` | **SAT** (`124` solutions; `1.40 s` `pin_w17_only`) |
| **`D1_01087801_fe00`** | `(0x200, 0x20040000, 0x28)` — `(2,2,1)` | `-70.696072 b` | `79.433933 g` | **OPEN** (no 1-bit `xE14` spine; `8/8` fresh caps `UNSAT`) |
| **`new2b_01084843_x0040`** | `(0x2200, 0x20040000, 0x400028)` — `(3,2,2)` | `-69.736712 b` (implied) | `78.474576 g` | **OPEN** (`hw(xE14)<=2` `UNSAT`; `7/7` fresh caps `UNSAT`) |
| **`SP3_01084841_x0428`** | `(0x2200, 0x20040000, 0x04000028)` | `-67.720149 b` | `76.458010 g` | **OPEN** (primary `< 77 g` target) |
| **`0x01084801`** (`z0_4801_007866`) | `(0x2200, 0x20040000, 0x04000028)` | `-67.720076 b` | `76.457937 g` | **OPEN** (primary `< 77 g` target) |

---

## 2. The Four Exact Walls Blocking `< 80 g`

### Wall 1 — The Global `-46 b` to `-69 b` Degree-of-Freedom Deficit
Pinning all 15 outer-cap words `(AL14..ER17)` leaves **only `7` inner 32-bit words (`224` free bits: `W17L, W16L, EL11, EL10, EL9, E8L, E7`)** facing **`270–293` active equation bits** (and `223` bits in a single 9-equation MUS alone):

| Regime | Free Bits | Active Eq Bits | Net DoF | Verified Outcome (`0 not implied`) |
|---|---:|---:|---:|---|
| **`PIN_14_17` (Dense)** | `224 b` | `270–293 b` | **`-46` to `-69 b`** | **`UNSAT` `0.58–14.2 s`** (`37/37` + `132/132` + `15/15`) |
| **`L2_pinE14` (Mode-C `dw`)** | `~236 b` | `270–293 b` | **`-34` to `-57 b`** | **`37/37` `UNSAT`** (med `3.01 s`) |
| **`PIN_14_17` (`KAT190324`)** | `224 b` | `~217 b` eff. | **`~+7 b`** | **`SAT` `1.40 s`** (`hw(xA12)=3, hw(xA13)=12, hw(xA10)=1`) |
| **`UNPIN_17` (`FREE_17 + EL14`)** | `256–288 b` | `270–293 b` | `-14..+18 b` | **OPEN (`10/10` TO at `20 s`, `109k–153k` cf)** |
| **`UNPIN_1415` (Joint)** | `288–320 b` | `270–293 b` | **`+18..+50 b`** | **OPEN (`18/18` open at `120 s`)** |

**Why `KAT190324` escapes while dense `0x01084801` stars collapse:** `KAT190324`'s sparse `(1,1,1)` spine plus `hw(xA12)=3, hw(xA10)=1, ctz(dE11)=7, dE12_b0=1` collapses `~55+` differential bit equations into `0 == 0` degeneracies (`+7 b` net surplus). Across **`58,634`** unique `< 78.5 g` mined caps (**`56,707`** `< 77.5 g` with `A17[31]==AL16[31]`), `6,765` satisfy `hw(xA12)<=6` and only **`44`** satisfy `(hw(xA12)<=6 ∧ hw(xA13)<=16)` (`30` with 8/8 cosets) — and **all `426/426` Mode-C points across `56/56` tested caps refuted `UNSAT` in `0.165–1.920 s` (med `0.706 s`, `745` cf, `0 not implied`)** even with `W16 + EL14` completely free!

### Wall 2 — The Dual Symmetry Law (One-Sided Pinning Fails From Both Ends!)
- **Outside-In (pin outer cap `AL14..ER17`, close inward):** `37/37` (`med 2.52 s L1 / 3.03 s L2`) + `132/132` (`med 0.58 s`) + `15/15` `D1`/`new2b` (`med 0.45–0.56 s L1 / 0.91–1.32 s L2`) = **`100% UNSAT`**.
- **Inside-Out (pin inner `0x14044aa8` `M9+QE+T2` trunk `R8..R11`, close outward):** Our rank-12 `GF(2)` linear solver (`1000/1000`, `40.06 µs/tuple`) lets `KAT190324` `L5_full_R8_R11_AE` close outward in **`0.538 s` (`105` cf)** with all `AL14..ER17` free — **but `9/9` (`100%`) `< 79.5 g` inner trunks crash straight into an instant outward `UNSAT` cliff (`0.17–0.52 s`, `14–510` cf)**, while partial pinning (`P1..P3`, `L1..L4`) stalls `TO` even on `KAT190324`!

### Wall 3 — Opposite-Sign Step-17 Conservation vs. Same-Sign `T2_12` Alignment
Formalized in pure-kernel Lean 4 (`Sha256R39ModeCAndStep17Barriers.lean`):
- **Step 17:** `dA13 + dE13 ≡ dE17 - dS1(E16) - dCh17 + 0x80000000 (mod 2^32)` (opposite coupling sign `-1`! Over-tightening `hw(xA12)<=3` alone balloons `hw(xA13) -> 23..24`; real sparse cores sit around `hw(xA13) + hw(xE13) = 21..28`).
- **`T2_12`:** `dE12 ≡ dA12 - dMaj12 + 0x80000000 (mod 2^32)` (same coupling sign `+1` when `dS0(A12)=0`!).
- **Mode-C Quotient Collapse:** Shifting `(A17, EL17, ER17, W17L)` jointly by `+dw` leaves `AL13, AR13, EL13, ER13` identically invariant — collapsing all Mode-C moves onto `<= 8` `dW12` cosets!

### Wall 4 — `collision-gates-v3` Packaging Ceiling (`<= 1 MiB`) & Five Killed Leaky Escapes
- **`KAT190324` oracle ceiling:** `Side-A = 0` → `81.685470 g`; `S3B = 0` → `81.596193 g`; **both `0` → `81.324320 g`**.
- **Two critical `collision-gates-v3` rules:**
  1. **Always inline `s2_fin_drain_slice`!** De-inlining (`2,061` arg bits, `K_f = 8`) adds **`+422.73 B g/SW` (`+2.147 b` → `84.0487 g`)** in `call_frame_mux`!
  2. **No online `DISC_MEM` / `ab=13..15` tables!** Official `addressed_memory_costs.py` charges **`622.2×–2,483.9×` `B_win`** (`89.18–91.18 g` even granting a free `+2.0 b` boost!). Static `V10_S3B/DR` WE-mux adds `+21.89 B g/SW` (`+0.225 b`), leaving even the best `3b` build that fits `1 MiB` (`c3_3b_s2in_s2u2`: `1,040,875 B`) at `82.1116 g` (`+0.210 b` regression), and an impossible `0`-WE infinite-code oracle reaches only `81.8409 g` (`-0.060 b`).
- **Five leaky escapes permanently killed (`NO_GO`):** floating `Z_0/ER17` (`UNSAT 11.7–15.4 s`), relaxed `M9_E9` (`min_naf=128`), `hw(xA7)<=1` (`min_naf=125`), non-`H32` `dA8/dE8` (`min_naf=111`), and `dW[2]/dW[18]/dW[27]` leaks (`168 / 125 / 28` NAF across 8 words incl. `W[38]!=0`). Keep `mod_naf == 0` exact!

---

## 3. The Two Open Escape Doors

1. **`UNPIN_17 + pin_w17_only` (`P1_R0`) / Joint Two-Sided Moving-Cap Search (`UNPIN_1415`):**
   - Pinning only `W17L` (`W16 + EL14` free) solves `KAT190324` in **`1.4017 s` (`6,998` cf, `>21.5×` faster than `free_w16_w17` TO)** and refutes dead fixed caps in **`0.706 s` median** (`0.332 s` / `1` cf when `ds1_exact=0`).
   - Under `UNPIN_17` (`EL17` free), `10/10` target caps survive `20 s` (`-10.7%` mean conflicts with `pin_w17_only`, lower on `8/10`). True `< 80 g` discovery needs **joint co-adaptation of `(A14..A17, E14..E17)`** (`+18..+50 b` DoF surplus) rather than single-sided pinning!
2. **Genuinely `KAT`-Sparse `(1, 1, 1)` `< 80 g` Crowns & Calibrated Joint-Sparse Caps:**
   - Use **`hw(xA12) <= 6 ∧ hw(xA13) <= 16 ∧ hw(xE12) <= 12`** (keeping `hw(xE13) <= 24` open), **`A17[31] == AL16[31]`** (`c19 = 0` drops `6.9% → 0.0%`), **`(((A17 - W17L) ^ A17) & 0xC0) != 0`** (unlocks `8/8` Mode-C cosets), **`EL15[2] == 1`** (masks `xE13[2]` in Round-16 `Ch(E15, E14, E13)`), **`dE12_b0` open**, and **`(dE15 & 0x7FFFF) != 0`** on `0x01084801`.

---

## 4. Reusable Cryptanalysis Toolkit Published Here

- **Pure-kernel Lean 4 Proofs (`Sha256R39ModeCAndStep17Barriers.lean`):** Zero imports, zero `sorry`/`native_decide`/`bv_decide`, `v4.34.1` & `v4.35.0` compatible (`16` public theorems, strict `#print axioms` order).
- **Zero-dependency Python Auditor (`sha256_r39_sub80_barriers_auditor.py --self-test`):** Re-verifies Step-17 conservation, `T2_12` alignment, Mode-C quotient collapse, `nw17L[31]` R19 guard, `0xC0` lock, `EL15[2]` masking, the 32-state `W17` DFA on `0xc68c4653` (`65,536 -> 32,768`, `8/8` cosets, `0` MSB leaks), and the `0x14044aa8` rank-12 Inside-Out linear solver (`100/100`).
- **Portable ISO C99 Constructive DFAs (`0` AVX/AVX2, `-Wall -Wextra -Wpedantic -Werror`, ASan+UBSan clean):**
  - `w17_coupled_32st_dfa_r19.{h,c}`: `32`-state / `256`-state (`8/8` cosets) coupled `(T2_18 ∩ Ch18 ∩ xE17 ∩ R19_MSB)` `W17` DFA enforcing `nw17L[31] == (K_a[31] ^ AL16[31] ^ ca_31)` (`512×–1,024×` more exact `W17` moves).
  - `dp20_r12_r11_w16_m9_dfa.h`: `2048`-state M9-safe `w16` DFA (`100%` `M9`, `30.7×` live `w16` lift) + `20`-state `dp20` (`R12 ∩ R11_exact`) constructive `E9L` sampler + `0.455 ns` `bad_c10_3bit` prefilter + evolved `g16_dp20_posthook_every_scar` parameter spec (`215×` `KAT32` cold-start lift, `12.87×` train lift, `1.59×` held-out lift over imperative-DFA baseline).
- **Recommended `shaman` Flags & Workflow:**
  - `shaman --sha-carry-phase --set phase=1 --set rephase=0` (`1.53×–1.74×` `R=39` SAT, `2.01×` live minting, `5.03×` on `R=40` `comp_only_r8_17`; reserve `rephase=1` for fast `UNSAT` refutation gates!).
  - **`e09` exterior-only pure-soft phases:** Exclude active cone words (`W16L, EL12..EL9, W17L`) from `--phases` with `0` hard clamps (`2.68×` speedup, `0` false `UNSAT`).
  - **1-bit phase-seeded ripple (`--phases --set rephase=0`):** `>= 63.4×` speedup (`0.317 s / 0` cf on 2-bit-perturbed `KAT190324`, `5/5` balls `K=2..32` `SAT`) for probing sparse basins.
  - **Trace-driven Mini-AlphaEvolve:** Outperformed imperative baselines by `12.87×` train / `1.59×` held-out when strictly holding `KAT190324` out of training.
- **Dual-Wavefront Disagreement Diagnostic (`wfA ⊕ wfB`):**

![Dual-Wavefront Disagreement Map](figures/keratoconus_aberration_topography.png)

*(Top row: 2D `wfA ⊕ wfB` disagreement map between two fast `~1 s` relaxed half-solves — one dropping `M9`, one dropping `QE` — showing calm exterior registers in blue vs. the active pinch point on `EL11, EL10, EL9, W16L` in red/orange, which directly motivated `e09` exterior-only soft phases. Bottom row: polar `(round, bit mod 32)` "keratoconus" view used strictly as an intuitive visual metaphor for inspecting where the two half-solutions collide.)*
