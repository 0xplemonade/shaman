# `gpu/` — CUDA 4-Bitplane Generalized-Condition Propagator

Reusable header-only CUDA + C++17 4-bitplane generalized-condition propagation kernels extracted from our GPU SHA-256 trail-filtering experiments.

## Architecture

Each 32-bit word is stored across 4 bitplanes `(m00, m01, m10, m11)` encoding all 16 De Cannière–Rechberger generalized conditions across 32 bit positions simultaneously:

- **`sha256_4bp.cuh`** — Header-only C++17 / CUDA implementation of exact 4-bitplane bit-slices (`XOR2`, `Ch`, `Maj` using PTX `LOP3.LUT` and `__funnelshift_r`) and exact 32-bit modular addition carry-pair propagation, usable on both CPU and GPU.
- **`verify_cpu_ref.cpp`** — Exhaustive CPU reference verifier (`16^3 = 4,096` `XOR2`, `16^4 = 65,536` `Ch`/`Maj`, exhaustive 4-bit + 10,000 randomized 32-bit modular addition checks, plus full 20-step semi-free-start collision and generic 40-step schedule verification).
- **`gpu_trail_prop.cu`** — Implements and benchmarks two complementary GPU mappings head-to-head, verifying GPU == CPU bit-exact parity:
  1. **Mapping A (1 warp = 1 state, register-resident Kogge–Stone carry DP):** Exact 32-bit modular addition propagation via 5-step `__shfl_sync` Kogge–Stone prefix scan over an 8 KB constant-memory 4×4 Boolean transition LUT (`bmul4`).
  2. **Mapping B (1 thread = 1 state, word-parallel `LOP3.LUT` + `SHF.R`):** Parallel LNS / cube-and-conquer trail filter with warp-aggregated `__ballot_sync` / `__popc` compaction (`Kernel 1A-LNS`) and shared-memory-resident 40-step message-schedule cube filter (`Kernel 1B`, `640 B/thread` in SMEM, zero global traffic inside the loop).
- **`gpu_pure12k_vram_dpll_s21.cu`** — Massive-parallel VRAM-stack randomized backtracking 4-bitplane GPU DPLL solver with exact Steps `19..21` back-boundary propagation (`--s21`, `--s21-hflip`, `--s21-posz`, `--s21-k30`, `--s21-k30-noc`, `--s21-b29`) and per-word GF(2) RREF WEQ propagation (`--gf2-weq`), paired with CPU unit verifier **`test_s21_hflip_cpu.cpp`** (`1,600` concrete H-Flip & adversarial checks, `0` false rejections).
- **`sha256_schedule_blaster.cu`** — Bare-metal CUDA SHA-256 differential message-schedule miner across **all rounds `R = 16..64`** (`LOP3.LUT` 3-way XOR for $\sigma_0/\sigma_1$, `__funnelshift_r`, branchless cyclic mod-$2^{32}$ NAF weight, Phase 1 bidirectional cancellation blast + Phase 2 6-island VRAM evolutionary/SA search + Phase 3 carry-collapse polish, plus `--front-weight-mode`, `--front-lo=N`, `--front-hi=M`, `--r40-focus`, and `--all-rounds` for minimizing front-window XOR/NAF density such as `hw_xor(W[9..14])`; works cleanly from Pascal `sm_61` through Blackwell `sm_120`, and produced the 167 champions in [`0xplemonade/hash-trail-atlas`](https://github.com/0xplemonade/hash-trail-atlas)).

### Standalone CUDA Research Kernels (`gpu/research/`)

All 7 kernels below are self-contained (standard C++17 + CUDA runtime only) and compile cleanly from Pascal (`sm_61`) through Blackwell (`sm_120`) via `make ARCH=sm_XX research`:

- **`research/gpu_schedule_sls.cu`** — Register-resident Parallel Tempering + Coordinate LNS modular message-schedule search on 40-round SHA-256 reduced manifolds (with exact CPU 40-step verification).
- **`research/mps_fwi_blackwell.cu`** — Zero-spill Exact-Carry MPS-Viterbi ($\chi=2,3,4,5,30$) + Bunks multi-scale seismic FWI continuation + branchless Elser RRR / Luke RAAR + exact FIPS-180-4 differential energy.
- **`research/gpu_elser_rrr_q2b.cu`** — Massively parallel CUDA Elser RRR two-manifold optical projection solver for 11-round SHA-256 differential cavities (`Q2b` + Table-23 calibration).
- **`research/cegis_gpu.cu`** — Zero-spill GPU CEGIS superoptimizer (packed-lane SWAR, non-contiguous zero-borrow miners, carry-bootstrap hitting-set miners, bit-sliced Boolean DAGs).
- **`research/a100_r40_lc_gpu.cu`** — Self-contained 40-round SHA-224 free-start collision factory (~6.25% verified hit rate/trial) & R=40 Standard-IV S16/S18 local-collision explorer (`--selftest` included).
- **`research/cuda_r39_hull_sfs.cu`** — Self-contained R=39 18-carrier signed-disjoint hull SMC (Tree-C early-abort) + SFS `W8`/`W9` neutral-bit collision search (`--selftest` included).
- **`research/r41_r42_tail_probe.cu`** — Verified CUDA tail-survival & SFS neutral-bit probe for lifted post-R=40 (`R=41..42`) SHA-256 message-schedule differentials (`--selftest` included).

## Build & Run

> **Cross-Checking Note:** Custom GPU propagators are fast filters, not proof checkers — we occasionally uncover subtle edge-case bugs in SAT/propagation code. Always cross-check any important `SAT` survivor via independent SHA-256 replay and any critical `UNSAT` pruning claim against unmodified stock **CaDiCaL**, **Kissat**, and/or **Z3**.

```bash
cd gpu

# 1. Exhaustive CPU reference check (no CUDA toolkit required):
make test-cpu

# 2. Build & run CUDA propagator (set ARCH=sm_61 / sm_80 / sm_89 / sm_90 / sm_120):
make ARCH=sm_80 test-gpu

# 3. Build & run the R=16..64 GPU SHA-256 differential schedule blaster (runs pure de-novo even without seeds.bin):
make ARCH=sm_120 sha256_schedule_blaster
./sha256_schedule_blaster ./seeds.bin ./atlas_raw.json ./telemetry.jsonl 60.0
# Front-window weight minimization mode (e.g., R=40 qf=9 minimizing hw_xor(W[9..14])):
./sha256_schedule_blaster --front-weight-mode --front-lo=9 --front-hi=14 ./seeds.bin ./front_atlas.json ./front_telem.jsonl 60.0

# Optionally pass a custom signed-difference characteristic file to gpu_trail_prop:
./gpu_trail_prop path/to/characteristic.txt
```

## Architectural Credits

The GPU/CPU co-design patterns explored alongside these kernels (zero-Python runtime orchestration, L2-aware staging, and persistent GPU/CPU pipelines) were inspired in part by **NVIDIA Flare / Hyperflare** (`NVIDIA/hyperflare-inference`, `local-inference-lab/hyperflare-recipes`); no external Flare code is included in this repository.
