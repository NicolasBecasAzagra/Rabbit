#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-only
#
# The Q8_0 product of rabbit-infer against the one of ggml on the shapes of
# SmolLM2-135M, one thread, with the shapes of the kernel that are tried and the
# cold sweep: bench/profile/ggml_q8_bench.cpp built here against the llama.cpp of
# LLAMA_DIRECTORY, and the static rabbit-infer-q8bench that is given.
#
# Usage: bench/profile/kernels.sh LLAMA_DIRECTORY Q8BENCH OUTPUT_DIRECTORY
#   LLAMA_DIRECTORY  the output of bench/compare/prepare-llama.sh
#   Q8BENCH          the program of `make infer-q8bench`, or a host build of it
# CPU names the processor to pin to, as for taskset (for example 2); RUNS is the
# number of rounds, 3 by default.

set -eu

[ "$#" -eq 3 ] || { echo "usage: $0 LLAMA_DIRECTORY Q8BENCH OUTPUT_DIRECTORY" >&2; exit 2; }
repo=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
llama=$(CDPATH= cd -- "$1" && pwd)
q8bench=$2
mkdir -p "$3"
out=$(CDPATH= cd -- "$3" && pwd)
runs=${RUNS:-3}
pin=""
if [ -n "${CPU:-}" ]; then
    pin="taskset -c $CPU"
fi

src="$llama/llama.cpp"
libraries=$(find "$src/build" -name 'libggml*.a')
# shellcheck disable=SC2086
g++ -O2 -std=c++17 -static -Wno-deprecated-declarations \
    -I"$src/ggml/include" "$repo/bench/profile/ggml_q8_bench.cpp" \
    -o "$out/ggml-q8-bench" \
    -Wl,--start-group $libraries -Wl,--end-group -lpthread -ldl -lm

for round in $(seq 1 "$runs"); do
    $pin "$q8bench"
    $pin "$out/ggml-q8-bench"
done > "$out/q8bench.txt"
python3 -I "$repo/bench/profile/tables.py" q8bench "$out/q8bench.txt" | tee "$out/q8bench.md"
