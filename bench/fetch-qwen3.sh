#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-only
#
# Download the Qwen3-1.7B checkpoint, and verify every file.
#
# The revision is the one scripts/gen-tokenizer-fixtures.py pins. The weights
# are two safetensors shards of about 4 GB together, which
# rabbit-infer-quantize reads through their index. Run this on the host that
# will quantize them.
#
# Usage: bench/fetch-qwen3.sh [--check] [OUTPUT_DIRECTORY]
#   --check           verify the files already there, download nothing
#   OUTPUT_DIRECTORY  where the files are written,
#                     default artifacts/model-qwen3
#
# The script needs curl and a SHA-256 tool (sha256sum, or shasum on macOS).

set -eu

check=no
if [ "${1:-}" = --check ]; then
    check=yes
    shift
fi
case ${1:-} in
-*)
    echo "fetch-qwen3: unknown option $1" >&2
    exit 1
    ;;
esac

repo=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
output=${1:-"$repo/artifacts/model-qwen3"}
model=Qwen/Qwen3-1.7B
revision=70d244cc86ccca08cf5af4e1e306ecf908b1ad5e

# Every file, with the SHA-256 of its bytes. The small files come first, so a
# wrong one stops the run before the weights are downloaded.
files="
config.json 1ddb5b89ebc90dcb417a45c213d818577e65976454d29385c8f6140771d95197
generation_config.json 2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2
tokenizer.json aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4
tokenizer_config.json d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101
vocab.json ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910
merges.txt 8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5
model.safetensors.index.json 0d660e94b165eb912669a5249dff44b83188c4777a07ddb9611fb78d91b0578d
model-00001-of-00002.safetensors 169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5
model-00002-of-00002.safetensors 912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9
"

# The tool that computes the digest, whatever the host calls it.
if command -v sha256sum >/dev/null 2>&1; then
    digest() {
        sha256sum "$1" | cut -d' ' -f1
    }
elif command -v shasum >/dev/null 2>&1; then
    digest() {
        shasum -a 256 "$1" | cut -d' ' -f1
    }
else
    echo "fetch-qwen3: no sha256sum and no shasum on this host" >&2
    exit 1
fi

[ "$check" = yes ] || mkdir -p "$output"

# The files are read one line at a time: name, then digest.
echo "$files" | {
    failed=0
    while read -r name expected; do
        [ -n "$name" ] || continue
        target="$output/$name"
        url="https://huggingface.co/$model/resolve/$revision/$name"

        if [ -f "$target" ]; then
            current=$(digest "$target")
            if [ "$current" = "$expected" ]; then
                echo "fetch-qwen3: $name is already there and its digest matches"
                continue
            fi
            echo "fetch-qwen3: $name has digest $current, expected $expected" >&2
        elif [ "$check" = yes ]; then
            echo "fetch-qwen3: $name is missing" >&2
        fi
        if [ "$check" = yes ]; then
            failed=1
            continue
        fi
        rm -f "$target"

        echo "fetch-qwen3: downloading $name"
        partial="$target.partial"
        rm -f "$partial"
        if ! curl --fail --location --silent --show-error --output "$partial" "$url"; then
            echo "fetch-qwen3: the download of $name failed" >&2
            rm -f "$partial"
            exit 1
        fi

        current=$(digest "$partial")
        if [ "$current" != "$expected" ]; then
            echo "fetch-qwen3: $name arrived with digest $current" >&2
            echo "fetch-qwen3: the expected digest is $expected" >&2
            rm -f "$partial"
            exit 1
        fi
        mv "$partial" "$target"
        echo "fetch-qwen3: $name is here and its digest matches"
    done
    exit "$failed"
}

echo "fetch-qwen3: $output holds model $model at revision $revision"
