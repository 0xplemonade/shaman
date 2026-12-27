#!/usr/bin/env bash
# Fetch and build the pinned dependencies into third_party/ (ignored by git).
#   scripts/fetch-deps.sh              CaDiCaL 3.1.0 (needed to build)
#   WITH_V25=1 scripts/fetch-deps.sh     apply optional AutoModSAT v25 patch (--sha-carry-phase / --automod-g3m1)
#   WITH_EXTFAST=1 scripts/fetch-deps.sh apply optional fast external-reason patch (gtab glue / extreasontier3 / extminreasons)
#   WITH_DATA=1 scripts/fetch-deps.sh  also the published SHA-256 SAT encodings (~0.5 GB)
#   WITH_ENCODER=1 scripts/fetch-deps.sh  also Saeed Nejati's collision encoder (tools/pairspec.py)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p third_party
if [ ! -d third_party/cadical ]; then
  git clone --quiet https://github.com/arminbiere/cadical.git third_party/cadical
  git -C third_party/cadical checkout --quiet 6b3d70b9ce00ecbce3f829bab76d185f0e92618c  # rel-3.1.0
fi
if [ "${WITH_V25:-0}" = 1 ] && [ ! -f third_party/cadical/src/automod_v25.hpp ]; then
  patch -p1 -d third_party/cadical < patches/cadical_automod_v25.patch
  rm -f third_party/cadical/build/libcadical.a
fi
if [ "${WITH_EXTFAST:-0}" = 1 ] && ! grep -q 'extminreasons' third_party/cadical/src/options.hpp; then
  patch -p1 -d third_party/cadical < patches/cadical_ext_reason_fast.patch
  rm -f third_party/cadical/build/libcadical.a
fi
if [ ! -f third_party/cadical/build/libcadical.a ]; then
  (cd third_party/cadical && ./configure && make -j"$(nproc)")
fi
if [ "${WITH_DATA:-0}" = 1 ] && [ ! -d third_party/sha256-data ]; then
  git clone --quiet https://github.com/nahiyan/sha256-data.git third_party/sha256-data
  git -C third_party/sha256-data checkout --quiet c216a4216e47fcb3370f4d11a5765a1c3f2fd072
fi
if [ "${WITH_ENCODER:-0}" = 1 ] && [ ! -x third_party/nejati-collision/encoder ]; then
  # nahiyan/cryptanalysis has no license file, so it is fetched, not vendored
  rm -rf third_party/cryptanalysis
  git clone --quiet --filter=blob:none --sparse https://github.com/nahiyan/cryptanalysis.git third_party/cryptanalysis
  git -C third_party/cryptanalysis checkout --quiet e4a7c998cd93e187294bb7a341a5b58565c55a98
  git -C third_party/cryptanalysis sparse-checkout set encoders/nejati-collision
  rm -rf third_party/nejati-collision
  cp -r third_party/cryptanalysis/encoders/nejati-collision third_party/nejati-collision
  (cd third_party/nejati-collision && g++ -O2 ./*.cpp -o encoder)
fi
if [ "${WITH_ENCODER:-0}" = 1 ] && [ ! -x third_party/bin/espresso ]; then
  # the encoder runs the espresso logic minimiser (MIT-licensed re-host of UC Berkeley 2.3)
  rm -rf third_party/espresso-logic
  git clone --quiet https://github.com/classabbyamp/espresso-logic.git third_party/espresso-logic
  git -C third_party/espresso-logic checkout --quiet 85265139e9598852f9388d293658a1977a829a01
  make -C third_party/espresso-logic/espresso-src -j"$(nproc)" >/dev/null
  mkdir -p third_party/bin
  cp third_party/espresso-logic/bin/espresso third_party/bin/espresso
fi
echo "dependencies ready in $(pwd)/third_party"
