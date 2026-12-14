# Building, Prerequisites & Maximum-Speed Optimization Guide

This guide covers what you need to compile every component of `shaman`, which prebuilt release matches your hardware, and how to squeeze maximum single-core and GPU throughput out of local builds using `-march=native`, **LTO**, **PGO**, and **LLVM BOLT**.

---

## 1. Prerequisites

| Component | Required Tools | Minimum Versions |
|---|---|---|
| **`shaman` + `audit` (`src/`), `blake3/`, `keccak/`** | C++17 compiler (`g++` or `clang++`), `make`, `git`, `bash` | `g++ >= 10` or `clang++ >= 13` |
| **`trail` & `shamagic-rs` (`trail-rs/`, `shamagic-rs/`)** | Rust toolchain (`rustc`, `cargo`) + built CaDiCaL static library | `rustc >= 1.75` |
| **`shamagic` / `pairspec` (`tools/`)** | Python 3 (stdlib only); `WITH_ENCODER=1` builds Nejati encoder + `espresso` | `python3 >= 3.10` |
| **`gpu/` (CUDA 4-bitplane propagator)** | NVIDIA CUDA Toolkit (`nvcc`) | `CUDA >= 11.8` (`sm_61..sm_90`); **`CUDA >= 12.8`** for `sm_120` (Blackwell) |
| **Optional tests (`tests/test_pairspec.py`)** | `python-sat` (`pysat`, optional — cardinality tests auto-skip if absent) | any |
| **Optional max-speed tuning** | `llvm-bolt` + `perf` (Linux) for BOLT post-link optimization | LLVM `>= 16` |

### Quick Dependency Install

- **Ubuntu / Debian:**
  ```bash
  sudo apt-get update
  sudo apt-get install -y build-essential git python3 curl
  # Rust (for trail-rs):
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
  # Optional (for BOLT post-link optimization):
  sudo apt-get install -y bolt linux-tools-common linux-tools-generic
  ```
- **Fedora / RHEL:**
  ```bash
  sudo dnf install -y gcc-c++ make git python3 cargo rust
  ```
- **macOS (Apple Silicon / Intel):**
  ```bash
  xcode-select --install
  # Rust (for trail-rs):
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
  ```

---

## 2. Standard Source Build

```bash
# 1. Fetch & compile pinned CaDiCaL 3.1.0 (fetched into ignored third_party/):
scripts/fetch-deps.sh

# Optional: also fetch Nejati's collision encoder + espresso (for shamagic / pairspec):
WITH_ENCODER=1 scripts/fetch-deps.sh

# 2. Build shaman, clause auditor, and run C++ unit tests:
make -j"$(nproc)" all build/audit test

# 3. Build & test blake3/ and keccak/ (BLAKE3 ARX & SHA-3/Keccak IPASIR-UP solvers):
make -C blake3 -j"$(nproc)" test
make -C keccak -j"$(nproc)" test

# 4. Build & test trail-rs and shamagic-rs (Rust tools):
(cd trail-rs && cargo build --release && cargo test --release)
(cd shamagic-rs && cargo build --release && cargo test --release)

# 5. Build & test gpu/ (CPU verifier needs no CUDA; set ARCH for your GPU):
make -C gpu test-cpu
make -C gpu ARCH=sm_80 test-gpu   # sm_61 (GTX 1070/1080), sm_80 (A100/30xx), sm_89 (4090/L4), sm_90 (H100), sm_120 (Blackwell)
```

---

## 3. Prebuilt Releases (GitHub Releases)

Prebuilt Linux x86_64 CPU and CUDA binaries are published on the [GitHub Releases](https://github.com/0xplemonade/shaman/releases) page (verified with `SHA256SUMS.txt` and shipping with `LICENSE` and `THIRD_PARTY_LICENSES.md`):

### CPU Bundles (`shaman`, `audit`, `blake3_shaman`, `blake3_diff_opt`, `verify_cpu_ref`, `trail`, `shamagic-rs`)

| Release Asset | Target ISA | Recommended Hardware |
|---|---|---|
| `linux-x86_64-generic` | `x86-64` (SSE2 baseline) | Any 64-bit x86 CPU / VMs / older Intel & AMD |
| `linux-x86_64-v3-avx2` | `x86-64-v3` (AVX2 + BMI2 + FMA) | Intel Haswell–Alder Lake, AMD Zen 2 / Zen 3 (Ryzen 3000/5000, EPYC Rome/Milan) |
| `linux-x86_64-v4-avx512` | `x86-64-v4` (AVX-512F/BW/DQ/VL) | Intel Ice Lake / Sapphire Rapids / Granite Rapids, AMD Zen 4 / Zen 5 (Ryzen 7000/9000, EPYC Genoa/Turin) |

*(ARM64 / Apple Silicon users should compile natively from source with `scripts/fetch-deps.sh && make -j` and `cargo build --release`.)*

### CUDA GPU Bundles (`gpu_trail_prop`, statically linked against `cudart`)

| Release Asset | SM Target | Recommended NVIDIA GPUs |
|---|---|---|
| `linux-cuda-sm61-pascal` | `sm_61` | GTX 1070 / 1070 Ti / 1080 / 1080 Ti (Pascal) |
| `linux-cuda-sm80-ampere` | `sm_80` | A100 / A30 / RTX 30xx (Ampere) |
| `linux-cuda-sm89-ada` | `sm_89` | RTX 4090 / RTX 4080 / L4 / L40S (Ada Lovelace) |
| `linux-cuda-sm90-hopper` | `sm_90` | H100 / H200 (Hopper) |
| `linux-cuda-sm120-blackwell` | `sm_120` | RTX 5090 / RTX PRO 6000 Blackwell / B200 |
| `linux-cuda-fatbin` | `sm_61,75,80,86,89,90,120` + PTX | Portable single binary across Pascal → Blackwell |

*(Static `cudart` means you only need a compatible NVIDIA driver on the host — no full CUDA Toolkit install required to run the binary.)*

---

## 4. Maximum Speed: Native ISA + LTO + PGO + LLVM BOLT

Prebuilt releases are convenient for quick testing, but **for serious multi-hour searches you should compile locally for your exact CPU** (so `shaman`, `CaDiCaL`, and `trail` use your exact cache sizes, BMI2/AVX2/AVX-512/SHA-NI instructions, and branch layout).

### Step A: Native ISA + Link-Time Optimization (LTO)

Rebuild **both CaDiCaL and `shaman`** with `-O3 -march=native -flto`:

```bash
# Rebuild CaDiCaL with native flags + LTO:
(cd third_party/cadical && make clean && ./configure CXXFLAGS="-O3 -march=native -flto -DNDEBUG" && make -j"$(nproc)")

# Build shaman with native flags + LTO:
make clean
make -j"$(nproc)" OPT_FLAGS="-O3 -march=native -flto" LDFLAGS="-flto" build/shaman

# Build trail-rs and shamagic-rs with native CPU instructions (Cargo.toml already enables fat LTO + codegen-units=1):
(cd trail-rs && RUSTFLAGS="-C target-cpu=native" cargo build --release)
(cd shamagic-rs && RUSTFLAGS="-C target-cpu=native" cargo build --release)
```

### Step B: Profile-Guided Optimization (PGO, GCC)

PGO typically recovers an extra **5–15%** in `ShaProp` + CaDiCaL branch prediction and hot-path inlining:

```bash
# 1. Build instrumented binary:
make clean
make -j"$(nproc)" OPT_FLAGS="-O3 -march=native -fprofile-generate=build/pgo" \
  LDFLAGS="-fprofile-generate=build/pgo" build/shaman

# 2. Train on a representative workload (e.g., 21-sfs.cnf or a medium shamagic instance for 10-30s):
build/shaman --ww-decide=2 --set stabilizeonly=1 --seed=0 --time=20 path/to/training.cnf || true

# 3. Rebuild with collected profile + LTO:
rm -f build/*.o build/shaman
make -j"$(nproc)" OPT_FLAGS="-O3 -march=native -flto -fprofile-use=build/pgo -fprofile-correction" \
  LDFLAGS="-flto -fprofile-use=build/pgo" build/shaman
```

### Step C: Post-Link Binary Layout Optimization with LLVM BOLT (Linux)

On Linux with hardware branch sampling (Intel LBR or AMD BRS/IBS), **LLVM BOLT** reorders hot basic blocks and functions across both `shaman` and statically linked `libcadical.a` to cut instruction-cache misses:

```bash
# 1. Link with relocations preserved (--emit-relocs) — works on top of LTO and PGO:
make clean
make -j"$(nproc)" OPT_FLAGS="-O3 -march=native -flto" \
  LDFLAGS="-flto -Wl,--emit-relocs" build/shaman

# 2. Record a branch profile on a representative solve (Intel LBR: -j any,u; fallback: -e cycles:u):
perf record -e cycles:u -j any,u -o build/perf.data -- \
  build/shaman --ww-decide=2 --set stabilizeonly=1 --seed=0 --time=30 path/to/training.cnf || true

# 3. Convert perf data to BOLT format:
perf2bolt -p build/perf.data -o build/perf.fdata build/shaman

# 4. Optimize binary layout with llvm-bolt:
llvm-bolt build/shaman -o build/shaman.bolt \
  -data=build/perf.fdata \
  -reorder-blocks=ext-tsp \
  -reorder-functions=hfsort+ \
  -split-functions \
  -split-all-cold \
  -icf=1 \
  -dyno-stats
```

*(If your CPU does not support LBR branch stacks — e.g. older AMD Zen 2/3 VMs — drop `-j any,u` and pass `-nl` to `perf2bolt` for basic-sample profiling.)*

### Step D: Runtime & GPU Tips

- **Pin portfolio threads to physical cores** (`--threads=N --cores=0,1,...`) to avoid SMT contention and cross-NUMA cache bouncing.
- **Set CPU frequency governor to `performance`** on Linux workstations before long runs.
- **For `gpu/gpu_trail_prop`**: compile directly for your exact GPU architecture (`make -C gpu ARCH=sm_120` on Blackwell, `ARCH=sm_61` on GTX 1070/1070 Ti, etc.) rather than relying on JIT compilation from PTX.
- **Reproduce our release tarballs locally:** run `scripts/build-release.sh v0.1.0` (builds all CPU and CUDA targets + `SHA256SUMS.txt` into `dist/`).

---

## 5. Rebasing & Porting Architectural Gains to Your Hardware

Compiling with generic flags leaves **20–60%+** performance on the table across modern CPUs and GPUs. Below are the concrete micro-architectural levers we used when porting and tuning `shaman`, `blake3_shaman`, `trail-rs`, `shamagic-rs`, and `gpu/` across x86-64, ARM64, and NVIDIA GPU generations — and how to rebase them onto your own target hardware or new ARX ciphers.

### 5.1 Intel x86-64 (Ice Lake / Sapphire Rapids / Granite Rapids — `x86-64-v4`)

- **Flags:** `-O3 -march=native -flto` on **both** `third_party/cadical` and `shaman`/`blake3_shaman`, followed by GCC PGO + **LLVM BOLT** (`perf record -e cycles:u -j any,u` using Intel LBR branch stacks).
- **Instruction-set gains to exploit:**
  - **AVX-512 `VPTERNLOGD`:** fuses any 3-input bitwise function (`Ch`, `Maj`, `XOR3`) into **1 instruction** on 512-bit bit-sliced words (useful if porting `gpu/sha256_4bp.cuh` or batched 4-bitplane filters to AVX-512).
  - **Fast native BMI2 (`pdep` / `pext` / `bzhi` / `tzcnt`):** accelerates bit-mask extraction, pair-table indexing, and sparse active-bit iteration inside `shaprop` and `wordwise`.
  - **SHA-NI (`sha256rnds2` / `sha256msg1` / `sha256msg2`):** `trail-rs` and standalone collision checkers benefit directly from `RUSTFLAGS="-C target-cpu=native"` / `-msha`.
- **Cache & topology tuning:**
  - Sapphire Rapids / Granite Rapids have **`48 KB` L1d** (up from `32 KB` on Haswell–Skylake). Keep hot `pairtab` lookup tables and active trail bitplanes `alignas(64)`-aligned so they stay resident in L1d/L2.
  - Pin `--threads=N --cores=...` to **one hardware thread per physical core** within a single NUMA socket to avoid cross-socket cache-line ping-pong during `--share` clause exchange.

### 5.2 AMD Zen 2 / Zen 3 / Zen 4 / Zen 5

- **Critical Zen 1 / Zen 2 BMI2 caveat:** On Zen 1 and Zen 2 (e.g., Ryzen 3000 / EPYC Rome), `pdep` and `pext` are microcoded (~18 cycles latency) whereas Zen 3/4/5 execute them in 3 cycles. Always pass `-march=znver2` (not generic `-march=x86-64-v3` with hand-written `pext` intrinsics) on Zen 2, and `-march=znver3`/`znver4`/`znver5` on Zen 3+.
- **Zen 4 vs Zen 5 AVX-512:** Zen 4 double-pumps 512-bit ops across 256-bit pipes, so branch-heavy CDCL builds often benchmark faster with `-march=znver4 -mprefer-vector-width=256`; Zen 5 has full-width 512-bit execution units and benefits from native `-march=znver5`.
- **CCX / CCD L3 locality:** Pin portfolio threads (`--cores`) onto physical cores sharing the **same CCD / 32 MB L3 slice** first (e.g., cores `0..7` on an 8-core CCD) before spanning CCDs so learned-clause sharing (`--share`) stays L3-local.
- **BOLT on AMD / VMs without LBR:** Drop `-j any,u` and run `perf record -e cycles:u` + `perf2bolt -nl` (basic-sample mode) — still yields clean hot/cold function splitting and block layout wins.

### 5.3 ARM64 / Apple Silicon / Neoverse / Ampere Altra (`aarch64`)

- **Flags:**
  ```bash
  # Rebuild CaDiCaL + shaman + blake3_shaman natively on ARM64:
  (cd third_party/cadical && make clean && ./configure CXXFLAGS="-O3 -mcpu=native -flto -DNDEBUG" && make -j"$(nproc)")
  make -j"$(nproc)" OPT_FLAGS="-O3 -mcpu=native -flto" LDFLAGS="-flto" build/shaman build/audit
  make -C blake3 -j"$(nproc)" OPT_FLAGS="-O3 -mcpu=native -flto" LDFLAGS="-flto" all
  (cd trail-rs && RUSTFLAGS="-C target-cpu=native" cargo build --release)
  (cd shamagic-rs && RUSTFLAGS="-C target-cpu=native" cargo build --release)
  ```
- **Architectural gains to port onto ARM64:**
  - **ARMv8.2 SHA3 extension (`-march=armv8.2-a+sha3`, Apple M1–M4, Neoverse V1/V2/N2):** exposes `EOR3` (1-instruction 3-input XOR) and `BCAX` (1-instruction bit-clear-and-XOR), directly replacing x86 `VPTERNLOGD` / CUDA `LOP3` in 4-bitplane bit-slice loops!
  - **NEON `BSL` / `BIT`:** 1-instruction `Ch(x, y, z)` (`(x & y) ^ (~x & z)`) on 128-bit vectors.
  - **ARMv8 Crypto (`+crypto`):** hardware `SHA256H` / `SHA256H2` / `SHA256SU0` / `SHA256SU1` instructions accelerate full-compression witness verification and collision filters.
  - **Cache-line padding:** Apple Silicon uses **`128 B`** cache lines (vs `64 B` on Neoverse / x86-64); align per-thread atomic counters to `alignas(128)` when scaling high-thread-count portfolios on Apple M-series.

### 5.4 NVIDIA GPUs (Pascal `sm_61` → Turing `sm_75` → Ampere `sm_80/86` → Ada `sm_89` → Hopper `sm_90` → Blackwell `sm_120`)

The CUDA 4-bitplane propagator in [`gpu/sha256_4bp.cuh`](../gpu/sha256_4bp.cuh) is written directly around hardware PTX primitives — here is how to retune it for your GPU generation:

| GPU Generation | Key Hardware Characteristics | Tuning & Porting Actions |
|---|---|---|
| **Pascal (`sm_61`, GTX 1070/1080)** | `48 KB` SMEM/SM, `2 MB` L2, `64 KB` RF/SM | Keep schedule arrays (`640 B`) in SMEM (verified **`3.85 M cubes/s`** on GTX 1070 Ti); prefer `128–256` threads/block to avoid register spilling in Mapping B. |
| **Ampere / Ada (`sm_80`, `sm_86`, `sm_89`)** | `100–164 KB` SMEM/SM, massive `40–72 MB` L2 (`sm_89`) | Raise dynamic SMEM limit via `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, ...)` to keep full `TrailState4BP` (`2,688 B`) slices L1/SMEM-resident; enlarge batch grids (`1M+` cubes) to fill 60–128 SMs. |
| **Hopper (`sm_90`) & Blackwell (`sm_120`, RTX 5090 / PRO 6000 / B200)** | `228 KB` SMEM/SM, high register bandwidth, `DPX` instructions (`__viaddmax_s32`), `TMA` async copies | Compile natively with `make -C gpu ARCH=sm_120` (CUDA `>= 12.8`); inspect register pressure with `nvcc --ptxas-options=-v` and sweep `--maxrregcount=64,80,96,128` + block sizes (`128, 256, 512`) to hit 50%+ occupancy without local-memory spills. |

**Core PTX primitives already built into `gpu/sha256_4bp.cuh` (portable across all `sm_50+`):**
- **`LOP3.LUT` (`0xCA` for `Ch`, `0xE8` for `Maj`, `0x96` for `XOR3`):** computes any 3-input bitwise truth table in a single cycle.
- **`SHF.R` (`__funnelshift_r`):** single-instruction 32-bit rotation for `Sigma0/1` and `sigma0/1`.
- **Two complementary mappings:** **Mapping A** (`1 warp = 1 state`, `__shfl_up_sync` Kogge–Stone carry-pair DP — zero inter-thread divergence, ideal for low-latency single-state propagation, **`258 M exact 32-bit adds/s`** on GTX 1070 Ti) vs **Mapping B** (`1 thread = 1 state`, ideal for massive cube-and-conquer / LNS sweeps, **`2.04–3.85 M cubes/s`** on GTX 1070 Ti).

### 5.5 Porting `shaman`'s Core Engine to Another ARX Primitive (Worked Blueprint: `blake3/`)

`src/pairtab.cpp`, `src/shaprop.cpp`, and `src/wordwise.cpp` are **cipher-agnostic**: they only know about pair bits `(f, g, d)`, 3-input bit-slices (`fn3`), and multi-input modular additions (`Adder` carry-pair forward-backward DP + `ww_addition`).

To rebase `shaman` onto another 32-bit or 64-bit ARX cipher (BLAKE2s, ChaCha/Salsa, Speck, SM3, SHA-512, RIPEMD):
1. **Emit pair-bit metadata in your CNF generator** (see `c b3_*` in [`blake3/gen_blake3_cnf.py`](../blake3/gen_blake3_cnf.py)): map each bit of every lane pair `(f, g, d = f ^ g)` and list every `XOR`/`Ch`/`Maj` bit-slice and modular addition (`add2`, `add3`, `add5`, ...).
2. **Write a thin ~200-line model loader + IPASIR-UP glue file** (copy [`blake3/blake3_shaman.cpp`](../blake3/blake3_shaman.cpp) as a template) that registers those `fn3` gates and `Adder` chains into `shaman::ShaProp` and `shaman::WordWise`.
3. **Run `shaman::verify_model()` BEFORE trusting any solve:** this proves every local propagator relation is logically implied by your CNF (`0 not implied`), catching bit-order or endianness bugs immediately.
4. **Cross-check with [`tools/crosscheck.py`](../tools/crosscheck.py):** verify `SAT` witnesses against a standalone reference implementation and cross-check critical `UNSAT` instances against stock CaDiCaL, Kissat (+ DRAT), or Z3.
