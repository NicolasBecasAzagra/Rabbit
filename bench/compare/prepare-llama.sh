#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-only
#
# Build llama.cpp at the commit of bench/gguf/provenance.json: the static
# llama-bench that runs as init in the mainline guest, and llama-quantize.
#
# Usage: bench/compare/prepare-llama.sh OUTPUT_DIRECTORY
#   The tree is left in OUTPUT_DIRECTORY/llama.cpp, where prepare-model.sh
#   finds the converter.
#
# Needs an x86_64 Linux host with git, cmake, g++ and python3. The instruction
# sets are named so the build does not depend on the host: they are the ones of
# the guest CPU model, and AVX-512 is left out.

set -eu

repo=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
[ "$#" -eq 1 ] || { echo "usage: $0 OUTPUT_DIRECTORY" >&2; exit 2; }
mkdir -p "$1"
output=$(CDPATH= cd -- "$1" && pwd)
commit=$(python3 -I -c 'import json,sys;print(json.load(open(sys.argv[1]))["llama_cpp"]["commit"])' \
    "$repo/bench/gguf/provenance.json")
src="$output/llama.cpp"

if [ ! -d "$src" ]; then
    git init -q "$src"
    git -C "$src" fetch -q --depth 1 https://github.com/ggml-org/llama.cpp "$commit"
    git -C "$src" checkout -q FETCH_HEAD
fi
if [ "$(git -C "$src" rev-parse HEAD)" != "$commit" ]; then
    echo "prepare-llama: $src is not at $commit" >&2
    exit 1
fi

cmake -S "$src" -B "$src/build" -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_SSE42=ON -DGGML_AVX=ON \
    -DGGML_AVX2=ON -DGGML_BMI2=ON -DGGML_FMA=ON -DGGML_F16C=ON \
    -DGGML_OPENMP=OFF -DGGML_CUDA=OFF -DGGML_BLAS=OFF -DLLAMA_CURL=OFF
cmake --build "$src/build" -j "$(nproc)" --target llama llama-quantize

libraries=$(find "$src/build" -name 'libllama.a' -o -name 'libggml*.a')
# shellcheck disable=SC2086
g++ -O2 -std=c++17 -static -Wno-deprecated-declarations \
    -I"$src/include" -I"$src/ggml/include" \
    "$repo/bench/compare/llama_bench.cpp" -o "$output/llama-bench.elf" \
    -Wl,--start-group $libraries -Wl,--end-group -lpthread -ldl -lm
cp "$(find "$src/build" -name llama-quantize -type f)" "$output/llama-quantize"
echo "prepare-llama: $output/llama-bench.elf"
