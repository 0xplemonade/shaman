# Building, Prerequisites & Maximum-Speed Optimization Guide

This guide covers what you need to compile every component of `shaman`, which prebuilt release matches your hardware, and how to squeeze maximum single-core and GPU throughput out of local builds using `-march=native`, **LTO**, **PGO**, and **LLVM BOLT**.

---

## 1. Prerequisites

| Component | Required Tools | Minimum Versions |
|---|---|---|
| **`shaman` + `audit` (`src/`)** | C++17 compiler (`g++` or `clang++`), `make`, `git`, `bash` | `g++ >= 10` or `clang++ >= 13` |
| **`trail` (`trail-rs/`)** | Rust toolchain (`rustc`, `cargo`) + built CaDiCaL static library | `rustc >= 1.75` |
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

# 3. Build & test trail-rs (Rust characteristic searcher):
(cd trail-rs && cargo build --release && cargo test --release)

# 4. Build & test gpu/ (CPU verifier needs no CUDA; set ARCH for your GPU):
make -C gpu test-cpu
make -C gpu ARCH=sm_80 test-gpu   # sm_61 (GTX 1070/1080), sm_80 (A100/30xx), sm_89 (4090/L4), sm_90 (H100), sm_120 (Blackwell)
```

---

## 3. Prebuilt Releases (GitHub Releases)

Prebuilt Linux x86_64 CPU and CUDA binaries are published on the [GitHub Releases](https://github.com/0xplemonade/shaman/releases) page (verified with `SHA256SUMS.txt` and shipping with `LICENSE` and `THIRD_PARTY_LICENSES.md`):

### CPU Bundles (`shaman`, `audit`, `verify_cpu_ref`, `trail`)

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

# Build trail-rs with native CPU instructions (Cargo.toml already enables fat LTO + codegen-units=1):
(cd trail-rs && RUSTFLAGS="-C target-cpu=native" cargo build --release)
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
