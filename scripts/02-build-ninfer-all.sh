#!/bin/bash
# NInfer-all release 2026-11-21.2 (395ce8b85627) for sm_120a, with this repo's Inkling 2 patch, into
# /opt/inkling/engine/ninfer-all. About 25 minutes on 8 cores.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
REV=395ce8b85627bcb2d53a1a81623088eab755443c
SRC=/opt/src/ninfer-all; OUT=/opt/inkling/engine/ninfer-all
[ -d $SRC/.git ] || git clone --filter=blob:none https://github.com/iamwavecut/ninfer-all $SRC
cd $SRC
git fetch -q origin && git checkout -q -B inkling-2-mini $REV
git -c user.name=build -c user.email=build@localhost am -q "$HERE"/patches/ninfer-all/*.patch
scripts/fetch-media-sources.sh
export CC=/usr/bin/gcc-13 CXX=/usr/bin/g++-13 CUDACXX=/usr/local/cuda-13.2/bin/nvcc CUDAHOSTCXX=/usr/bin/g++-13
cmake -S . -B build-120a -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=$CC -DCMAKE_CXX_COMPILER=$CXX -DCMAKE_CUDA_COMPILER=$CUDACXX -DCMAKE_CUDA_HOST_COMPILER=$CUDAHOSTCXX \
  -DCMAKE_CUDA_ARCHITECTURES=120a -DNINFER_BUILD_APPS=ON -DBUILD_TESTING=OFF -DNINFER_BUILD_BENCHMARKS=ON
cmake --build build-120a --parallel ${JOBS:-6}
mkdir -p $OUT
cp -a build-120a/apps/ninfer build-120a/apps/ninfer-serve build-120a/apps/ninfer-perplexity \
      build-120a/apps/ninfer-calibrate build-120a/bench/ninfer_bench $OUT/
$OUT/ninfer-serve --version
