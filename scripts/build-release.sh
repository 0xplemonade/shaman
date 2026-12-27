#!/usr/bin/env bash
# Build reproducible CPU (generic / x86-64-v3 / x86-64-v4) and CUDA GPU release tarballs + SHA256SUMS.
# Usage: scripts/build-release.sh [VERSION]
set -euo pipefail

VER="${1:-v0.5.0}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIST="${DIST_DIR:-$ROOT/dist/$VER}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

NVCC="${NVCC:-$(command -v nvcc || true)}"
NPROC="$(nproc)"

if [ ! -d "$ROOT/third_party/cadical/src" ]; then
  echo "error: third_party/cadical not found — run scripts/fetch-deps.sh first" >&2
  exit 1
fi

mkdir -p "$DIST"

build_cpu_bundle() {
  local label="$1"
  local gcc_march="$2"
  local rust_cpu="$3"
  local bundle="shaman-${VER}-linux-${label}"
  local bdir="$WORK/$bundle"
  local cdir="$WORK/cadical_${label}"
  mkdir -p "$bdir/bin"

  echo "=== Building CPU bundle: $bundle (-march=${gcc_march}, target-cpu=${rust_cpu}) ==="
  cp -a "$ROOT/third_party/cadical" "$cdir"
  if [ "${WITH_EXTFAST:-0}" = 1 ] && ! grep -q 'extminreasons' "$cdir/src/options.hpp"; then
    patch -p1 -d "$cdir" < "$ROOT/patches/cadical_ext_reason_fast.patch" >/dev/null
  fi
  (
    cd "$cdir"
    rm -rf build makefile src/makefile
    ./configure CXXFLAGS="-O3 -march=${gcc_march} -DNDEBUG" >/dev/null
    make -j"$NPROC" >/dev/null
  )

  # Build shaman, audit, blake3, and keccak tools against this exact-ISA CaDiCaL static library
  make -C "$ROOT" clean >/dev/null
  make -C "$ROOT" -j"$NPROC" \
    CADICAL="$cdir" \
    OPT_FLAGS="-O3 -march=${gcc_march} -flto" \
    LDFLAGS="-flto" \
    build/shaman build/audit >/dev/null
  make -C "$ROOT/blake3" clean >/dev/null
  make -C "$ROOT/blake3" -j"$NPROC" \
    CADICAL="$cdir" \
    OPT_FLAGS="-O3 -march=${gcc_march} -flto" \
    LDFLAGS="-flto" \
    all >/dev/null
  make -C "$ROOT/keccak" clean >/dev/null
  make -C "$ROOT/keccak" -j"$NPROC" \
    CADICAL="$cdir" \
    OPT_FLAGS="-O3 -march=${gcc_march} -flto" \
    LDFLAGS="-flto" \
    all >/dev/null

  # Build CPU 4-bitplane verifier
  g++ -O3 -march="${gcc_march}" -flto -std=c++17 -Wall -Wextra \
    "$ROOT/gpu/verify_cpu_ref.cpp" -o "$bdir/bin/verify_cpu_ref"

  # Build trail-rs and shamagic-rs against this exact-ISA CaDiCaL static library
  (
    cd "$ROOT/trail-rs"
    CADICAL_DIR="$cdir" RUSTFLAGS="-C target-cpu=${rust_cpu}" \
      cargo build --release --target-dir "$WORK/cargo_${label}" >/dev/null
  )
  (
    cd "$ROOT/shamagic-rs"
    CADICAL_DIR="$cdir" RUSTFLAGS="-C target-cpu=${rust_cpu}" \
      cargo build --release --target-dir "$WORK/cargo_shamagic_${label}" >/dev/null
  )

  cp "$ROOT/build/shaman" "$bdir/bin/shaman"
  cp "$ROOT/build/audit" "$bdir/bin/audit"
  cp "$ROOT/blake3/build/blake3_shaman" "$bdir/bin/blake3_shaman"
  cp "$ROOT/blake3/build/blake3_diff_opt" "$bdir/bin/blake3_diff_opt"
  cp "$ROOT/keccak/build/keccak_shaman" "$bdir/bin/keccak_shaman"
  cp "$ROOT/keccak/build/keccak_intdiff_shaman" "$bdir/bin/keccak_intdiff_shaman"
  cp "$WORK/cargo_${label}/release/trail" "$bdir/bin/trail"
  cp "$WORK/cargo_shamagic_${label}/release/shamagic-rs" "$bdir/bin/shamagic-rs"
  strip "$bdir/bin/shaman" "$bdir/bin/audit" "$bdir/bin/blake3_shaman" "$bdir/bin/blake3_diff_opt" "$bdir/bin/keccak_shaman" "$bdir/bin/keccak_intdiff_shaman" "$bdir/bin/verify_cpu_ref" "$bdir/bin/trail" "$bdir/bin/shamagic-rs"

  cp "$ROOT/LICENSE" "$ROOT/THIRD_PARTY_LICENSES.md" "$ROOT/README.md" "$bdir/"
  cat > "$bdir/BUILD_INFO.txt" <<EOF
bundle=${bundle}
version=${VER}
gcc_march=${gcc_march}
rust_target_cpu=${rust_cpu}
compiler=$(g++ --version | head -n 1)
rustc=$(rustc --version)
EOF

  tar -C "$WORK" -czf "$DIST/${bundle}.tar.gz" "$bundle"
  echo "  -> $DIST/${bundle}.tar.gz ($(du -h "$DIST/${bundle}.tar.gz" | awk '{print $1}'))"
}

build_gpu_bundle() {
  local label="$1"
  shift
  local bundle="shaman-${VER}-linux-${label}"
  local bdir="$WORK/$bundle"
  mkdir -p "$bdir/bin"

  echo "=== Building CUDA bundle: $bundle ($*) ==="
  "$NVCC" -O3 -std=c++17 --cudart static -Wno-deprecated-gpu-targets \
    "$@" "$ROOT/gpu/gpu_trail_prop.cu" -o "$bdir/bin/gpu_trail_prop"
  "$NVCC" -O3 -std=c++17 --cudart static -Wno-deprecated-gpu-targets \
    "$@" "$ROOT/gpu/sha256_schedule_blaster.cu" -o "$bdir/bin/sha256_schedule_blaster"
  for k in a100_r40_lc_gpu cegis_gpu cuda_r39_hull_sfs gpu_elser_rrr_q2b gpu_schedule_sls mps_fwi_blackwell r41_r42_tail_probe; do
    "$NVCC" -O3 -std=c++17 --cudart static -Wno-deprecated-gpu-targets \
      "$@" "$ROOT/gpu/research/${k}.cu" -o "$bdir/bin/${k}"
  done
  cp "$ROOT/LICENSE" "$ROOT/THIRD_PARTY_LICENSES.md" "$ROOT/gpu/README.md" "$bdir/"
  cat > "$bdir/BUILD_INFO.txt" <<EOF
bundle=${bundle}
version=${VER}
nvcc_flags=--cudart static $*
nvcc=$("$NVCC" --version | tail -n 1)
EOF

  tar -C "$WORK" -czf "$DIST/${bundle}.tar.gz" "$bundle"
  echo "  -> $DIST/${bundle}.tar.gz ($(du -h "$DIST/${bundle}.tar.gz" | awk '{print $1}'))"
}

# 1. CPU bundles (generic baseline, x86-64-v3 AVX2/BMI2, x86-64-v4 AVX-512)
build_cpu_bundle "x86_64-generic"   "x86-64"    "x86-64"
build_cpu_bundle "x86_64-v3-avx2"   "x86-64-v3" "x86-64-v3"
build_cpu_bundle "x86_64-v4-avx512" "x86-64-v4" "x86-64-v4"

# Clean repo build dirs after CPU loop
make -C "$ROOT" clean >/dev/null
make -C "$ROOT/blake3" clean >/dev/null
make -C "$ROOT/keccak" clean >/dev/null

# 2. CUDA GPU bundles (Pascal GTX 1070 -> Blackwell RTX 5090/PRO 6000 + universal fatbin)
if [ -n "$NVCC" ] && [ -f "$NVCC" ] && [ -x "$NVCC" ]; then
  build_gpu_bundle "cuda-sm61-pascal"     -arch=sm_61
  build_gpu_bundle "cuda-sm80-ampere"     -arch=sm_80
  build_gpu_bundle "cuda-sm89-ada"        -arch=sm_89
  build_gpu_bundle "cuda-sm90-hopper"     -arch=sm_90
  build_gpu_bundle "cuda-sm120-blackwell" -arch=sm_120
  build_gpu_bundle "cuda-fatbin" \
    -gencode arch=compute_61,code=sm_61 \
    -gencode arch=compute_75,code=sm_75 \
    -gencode arch=compute_80,code=sm_80 \
    -gencode arch=compute_86,code=sm_86 \
    -gencode arch=compute_89,code=sm_89 \
    -gencode arch=compute_90,code=sm_90 \
    -gencode arch=compute_120,code=sm_120 \
    -gencode arch=compute_120,code=compute_120
else
  echo "warning: nvcc not found; skipping CUDA bundles" >&2
fi

(cd "$DIST" && sha256sum *.tar.gz > SHA256SUMS.txt)
echo "=== Release artifacts ready in $DIST ==="
ls -lh "$DIST"
