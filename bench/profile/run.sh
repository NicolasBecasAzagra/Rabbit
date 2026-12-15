#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-only
#
# Issue 72: where does the time of rabbit-infer go, next to llama.cpp? Runs, on
# the processor of this machine and not in a guest:
#
#   1. the Q8_0 product of rabbit-infer and of ggml on the shapes of
#      SmolLM2-135M, one thread (rabbit-infer-q8bench, ggml_q8_bench.cpp);
#   2. rabbit-infer on the real file with `f32` activations, with integer
#      activations, and with integer activations and batches, with the time of
#      each part of the pass (`"profile": true`);
#   3. the llama.cpp harness of bench/compare on the same file and prompt.
#
# Usage: bench/profile/run.sh LLAMA_DIRECTORY MODEL_DIRECTORY OUTPUT_DIRECTORY
#   LLAMA_DIRECTORY  the output of bench/compare/prepare-llama.sh
#   MODEL_DIRECTORY  the output of bench/compare/prepare-model.sh
# rabbit-infer is built here for the host. It asks the machine to power off when
# it leaves, which only a privileged process can do, so this refuses to run as
# root.

set -eu

[ "$#" -eq 3 ] || { echo "usage: $0 LLAMA_DIRECTORY MODEL_DIRECTORY OUTPUT_DIRECTORY" >&2; exit 2; }
[ "$(id -u)" -ne 0 ] || { echo "profile: refusing to run as root" >&2; exit 2; }
repo=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
llama=$(CDPATH= cd -- "$1" && pwd)
model=$(CDPATH= cd -- "$2" && pwd)
mkdir -p "$3"
out=$(CDPATH= cd -- "$3" && pwd)
runs=${RUNS:-3}
host=$(rustc -vV | sed -n 's/^host: //p')

echo "== host"
lscpu | grep -E 'Model name|^CPU\(s\)|Thread|MHz' || true

cargo build -q --release --manifest-path "$repo/rabbit-infer/Cargo.toml" \
    --target "$host" --target-dir "$out/target" --bin rabbit-infer --bin rabbit-infer-q8bench
infer="$out/target/$host/release/rabbit-infer"
q8bench="$out/target/$host/release/rabbit-infer-q8bench"

src="$llama/llama.cpp"
libraries=$(find "$src/build" -name 'libggml*.a')
# shellcheck disable=SC2086
g++ -O2 -std=c++17 -static -Wno-deprecated-declarations \
    -I"$src/ggml/include" "$repo/bench/profile/ggml_q8_bench.cpp" \
    -o "$out/ggml-q8-bench" \
    -Wl,--start-group $libraries -Wl,--end-group -lpthread -ldl -lm

echo "== the Q8_0 product, one thread, microseconds per call (quantize and multiply)"
for round in $(seq 1 "$runs"); do
    "$q8bench"
    "$out/ggml-q8-bench"
done > "$out/q8bench.txt"
python3 -I "$repo/bench/profile/tables.py" q8bench "$out/q8bench.txt" | tee "$out/q8bench.md"

# The root of a native run: the model, its vocabulary and a config with the
# prompt of the comparison.
prompt=$(python3 -I -c 'import sys
ids = []
for line in open(sys.argv[1]):
    if line.strip() and not line.startswith("#"):
        ids += [int(word) for word in line.split()]
print(" ".join(map(str, ids)))' "$repo/bench/gguf/smollm2/prompts.txt")
make_root() { # directory, extra fields as JSON
    rm -rf "$1" && mkdir -p "$1"
    ln -s "$model/model.gguf" "$1/model.gguf"
    cp "$model/vocab.json" "$1/vocab.json"
    python3 -I -c 'import json,sys
config = {"prompt_ids": [int(w) for w in sys.argv[2].split()], "new_tokens": 64}
config.update(json.loads(sys.argv[3]))
json.dump(config, open(sys.argv[1] + "/config.json", "w"))' "$1" "$prompt" "$2"
}

run_infer() { # name, extra fields
    make_root "$out/root-$1" "$2"
    for round in $(seq 1 "$runs"); do
        RABBIT_INFER_ROOT="$out/root-$1" "$infer" > "$out/infer-$1-$round.txt" 2>&1 || true
        grep -q '^INFER OK' "$out/infer-$1-$round.txt" ||
            { echo "profile: $1 round $round did not finish" >&2; cat "$out/infer-$1-$round.txt" >&2; exit 1; }
    done
}
run_infer f32 '{}'
run_infer i8 '{"int8": true}'
run_infer i8-b16 '{"int8": true, "batch": 16, "profile": true}'

# llama.cpp, same file, same prompt, one thread, not locked.
{ echo "$model/model.gguf"; echo 64; echo "$prompt" | tr ' ' '\n'; } > "$out/bench.conf"
for round in $(seq 1 "$runs"); do
    "$llama/llama-bench.elf" 1 mmap "$out/bench.conf" > "$out/llama-$round.txt"
done

# The tokens of every rabbit-infer run are those of llama.cpp on this file, on
# this processor: the integer paths are checked against it, not against
# reference.json.
expected=$(grep '^LLAMA tokens ' "$out/llama-1.txt" | sed 's/^LLAMA tokens //')
[ -n "$expected" ] || { echo "profile: llama.cpp wrote no tokens" >&2; exit 1; }
for name in f32 i8 i8-b16; do
    for round in $(seq 1 "$runs"); do
        got=$(grep '^INFER tokens ' "$out/infer-$name-$round.txt" | sed 's/^INFER tokens //')
        [ "$got" = "$expected" ] ||
            { echo "profile: $name round $round writes other tokens than llama.cpp" >&2; exit 1; }
    done
done
echo "profile: every rabbit-infer run writes the tokens of llama.cpp"

python3 -I "$repo/bench/profile/tables.py" runs "$out" "$runs" | tee "$out/runs.md"
