#!/bin/bash
# Optional: the llama.cpp profiles (512K / 256K / 1M). Unsloth's Inkling mix rebuilt from git: upstream b12572,
# the 28 PRs of Unsloth's b12572 manifest in order plus their #385 and #386 (patches/llama.cpp/mix2-prs.txt),
# then this repo's five patches. Unsloth's additive_merge.py resolves add/add conflicts only; anything else stops.
set -uo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
SRC=/opt/src/llama.cpp-inkling; OUT=/opt/inkling/engine/llama.cpp-mix
export GIT_AUTHOR_NAME=build GIT_AUTHOR_EMAIL=build@localhost GIT_COMMITTER_NAME=build GIT_COMMITTER_EMAIL=build@localhost
[ -d $SRC/.git ] || git clone -q https://github.com/ggml-org/llama.cpp $SRC || exit 1
cd $SRC && git checkout -q -f -B inkling-mix b12572 || exit 1
git config merge.conflictStyle diff3
git remote get-url unsloth >/dev/null 2>&1 || git remote add unsloth https://github.com/unslothai/llama.cpp
git fetch -q unsloth master || exit 1
git show unsloth/master:scripts/unsloth/additive_merge.py > /tmp/additive_merge.py
while read repo num sha; do
  [ -z "$repo" ] && continue
  remote=origin; [ "$repo" = unslothai/llama.cpp ] && remote=unsloth
  git fetch -q $remote pull/$num/head 2>/dev/null || git fetch -q $remote $sha 2>/dev/null
  git cat-file -e $sha^{commit} 2>/dev/null || { echo "MISSING $repo#$num $sha"; exit 1; }
  git merge -q --no-edit -m "pin $repo#$num" $sha >/dev/null 2>&1 && continue
  python3 -I /tmp/additive_merge.py >/dev/null 2>&1 && git -c core.editor=true commit -q --no-edit -m "pin $repo#$num (additive)" && continue
  echo "CONFLICT $repo#$num"; git diff --name-only --diff-filter=U; exit 1
done < "$HERE"/patches/llama.cpp/mix2-prs.txt
git am -q "$HERE"/patches/llama.cpp/000*.patch || exit 1
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120a \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.2/bin/nvcc -DLLAMA_CURL=OFF || exit 1
ninja -C build -j${JOBS:-8} llama-server llama-bench llama-perplexity || exit 1
mkdir -p $OUT && cp -a build/bin/. $OUT/
# the binaries carry RUNPATH = the build tree: the units set LD_LIBRARY_PATH=$OUT
LD_LIBRARY_PATH=$OUT $OUT/llama-server --version 2>&1 | tail -1
