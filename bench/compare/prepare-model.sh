#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-only
#
# Make the model of the comparison: SmolLM2-135M at the revision of
# bench/gguf/provenance.json, converted to F16 and quantized to Q8_0 with the
# pinned llama.cpp.
#
# Usage: bench/compare/prepare-model.sh LLAMA_DIRECTORY OUTPUT_DIRECTORY
#   LLAMA_DIRECTORY  the output of prepare-llama.sh
#
# The downloads are verified against provenance.json. The converter needs the
# Python packages that llama.cpp pins, which go into a venv of the output.
# The GGUF is compared with the hash of provenance.json and a difference is
# reported, not fatal: the digest of the file used is written next to it.

set -eu

repo=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
[ "$#" -eq 2 ] || { echo "usage: $0 LLAMA_DIRECTORY OUTPUT_DIRECTORY" >&2; exit 2; }
llama=$(CDPATH= cd -- "$1" && pwd)
mkdir -p "$2/source"
output=$(CDPATH= cd -- "$2" && pwd)
provenance="$repo/bench/gguf/provenance.json"

field() {
    python3 -I -c 'import json,sys
value = json.load(open(sys.argv[1]))
for key in sys.argv[2:]:
    value = value[key]
print(value)' "$provenance" "$@"
}
model=$(field source_model repository)
revision=$(field source_model revision)
for name in model.safetensors config.json vocab.json tokenizer.json tokenizer_config.json merges.txt; do
    expected=$(field source_model sha256 "$name")
    target="$output/source/$name"
    [ -f "$target" ] || curl -fsSL --retry 3 -o "$target" \
        "https://huggingface.co/$model/resolve/$revision/$name"
    echo "$expected  $target" | sha256sum -c --quiet -
done

if [ ! -x "$output/venv/bin/python" ]; then
    python3 -m venv "$output/venv"
    "$output/venv/bin/pip" install -q \
        -r "$llama/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt"
fi
"$output/venv/bin/python" "$llama/llama.cpp/convert_hf_to_gguf.py" "$output/source" \
    --outtype f16 --outfile "$output/f16.gguf"
"$llama/llama-quantize" "$output/f16.gguf" "$output/model.gguf" Q8_0
cp "$output/source/vocab.json" "$output/vocab.json"

sha256sum "$output/model.gguf" | cut -d' ' -f1 > "$output/model.sha256"
if [ "$(cat "$output/model.sha256")" = "$(field sha256_of_gguf_files smollm2-135m-Q8_0.gguf)" ]; then
    echo "prepare-model: model.gguf is the file of provenance.json"
else
    echo "prepare-model: model.gguf differs from provenance.json: $(cat "$output/model.sha256")"
fi
