#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-only
#
# Issues 58 and 59: rabbit-infer writes the same tokens with more threads, and
# with integer activations and batches the same ones whatever the batch and the
# threads, inside Rabbit. Boots the runtime on four processors with synthetic
# models large enough for their products to be shared between the threads: a
# bfloat16 one (threads) and a Q8_0 GGUF one (integer activations, batches).
#
# Usage: bench/threads-boot.sh KERNEL OUTPUT_DIRECTORY
#   rabbit-infer/rabbit-infer.elf has to be built (make infer).

set -eu

repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
[ "$#" -eq 2 ] || { echo "usage: $0 KERNEL OUTPUT_DIRECTORY" >&2; exit 2; }
kernel=$1
mkdir -p "$2"
out=$(CDPATH= cd -- "$2" && pwd)

generate() { # directory, extra arguments of the generator
    dir=$1
    shift
    cargo run -q --release --manifest-path "$repo/rabbit-infer/Cargo.toml" \
        --target "$(rustc -vV | sed -n 's/^host: //p')" \
        --target-dir "$out/target" --bin rabbit-infer-gen -- \
        --hidden 256 --ffn 384 --heads 4 --kv-heads 2 --vocab 515 --layers 4 \
        --out "$dir" "$@"
}

# Boot a staged model with the fields of EXTRA added to its config.json, and
# leave the serial log in $out/NAME.txt.
boot() { # name, stage directory, extra fields as JSON
    name=$1
    stage=$2
    python3 -I -c 'import json,sys
config = json.load(open(sys.argv[1]))
config.update(json.loads(sys.argv[2]))
json.dump(config, open(sys.argv[1], "w"))' "$stage/config.json" "$3"
    EXTRA_DIR="$stage" sh "$repo/bench/mkinitramfs.sh" "$out/initramfs.cpio" \
        "$repo/rabbit-infer/rabbit-infer.elf" >/dev/null
    status=0
    timeout_command=""
    command -v timeout >/dev/null 2>&1 && timeout_command="timeout 600"
    $timeout_command qemu-system-x86_64 -M q35 -cpu Skylake-Client -smp 4 -m 1024M \
        -kernel "$kernel" -initrd "$out/initramfs.cpio" \
        -display none -monitor none -no-reboot \
        -serial "file:$out/$name.log" \
        -device isa-debug-exit,iobase=0xf4,iosize=0x04 || status=$?
    tr -d '\r' < "$out/$name.log" > "$out/$name.txt"
    cat "$out/$name.txt"
    [ "$status" -eq 33 ] || { echo "threads-boot: $name: QEMU exit status $status" >&2; exit 1; }
    grep -q "^INFER OK" "$out/$name.txt" ||
        { echo "threads-boot: $name did not finish" >&2; exit 1; }
}

same_tokens() { # first name, second name
    first=$(grep '^INFER tokens ' "$out/$1.txt")
    [ -n "$first" ] || { echo "threads-boot: $1 has no tokens" >&2; exit 1; }
    grep -qxF "$first" "$out/$2.txt" ||
        { echo "threads-boot: $1 and $2 write other tokens" >&2; exit 1; }
}

generate "$out/model"
for threads in 1 4; do
    rm -rf "$out/stage" && cp -R "$out/model" "$out/stage"
    boot "threads-$threads" "$out/stage" "{\"threads\": $threads}"
    grep -qxF "INFER threads=$threads" "$out/threads-$threads.txt"
done
same_tokens threads-1 threads-4

# A Q8_0 GGUF file: the integer activations and the batch only apply to it.
generate "$out/gguf" --gguf --gguf-q8
for variant in "alone:1:1" "batch:4:4"; do
    label=${variant%%:*}
    rest=${variant#*:}
    batch=${rest%%:*}
    threads=${rest#*:}
    rm -rf "$out/stage" && mkdir "$out/stage"
    cp "$out/gguf/model-q8.gguf" "$out/stage/model.gguf"
    cp "$out/gguf/config.json" "$out/gguf/vocab.json" "$out/stage/"
    boot "int8-$label" "$out/stage" \
        "{\"int8\": true, \"batch\": $batch, \"threads\": $threads}"
    grep -qxF "INFER int8=true batch=$batch" "$out/int8-$label.txt"
done
same_tokens int8-alone int8-batch

rm -rf "$out/stage" "$out/initramfs.cpio"
echo "threads-boot: same tokens with 1 and 4 threads, and with integer activations alone and in batches"
