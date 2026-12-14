#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-only
#
# Issue 58: rabbit-infer writes the same tokens with four threads as with one,
# inside Rabbit. Boots the runtime twice, on four processors, with a synthetic
# model large enough for its products to be shared between the threads.
#
# Usage: bench/threads-boot.sh KERNEL OUTPUT_DIRECTORY
#   rabbit-infer/rabbit-infer.elf has to be built (make infer).

set -eu

repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
[ "$#" -eq 2 ] || { echo "usage: $0 KERNEL OUTPUT_DIRECTORY" >&2; exit 2; }
kernel=$1
mkdir -p "$2"
out=$(CDPATH= cd -- "$2" && pwd)

cargo run -q --release --manifest-path "$repo/rabbit-infer/Cargo.toml" \
    --target "$(rustc -vV | sed -n 's/^host: //p')" \
    --target-dir "$out/target" --bin rabbit-infer-gen -- \
    --hidden 256 --ffn 384 --heads 4 --kv-heads 2 --vocab 515 --layers 4 \
    --out "$out/model"

for threads in 1 4; do
    rm -rf "$out/stage"
    cp -R "$out/model" "$out/stage"
    python3 -I -c 'import json,sys
config = json.load(open(sys.argv[1]))
config["threads"] = int(sys.argv[2])
json.dump(config, open(sys.argv[1], "w"))' "$out/stage/config.json" "$threads"
    EXTRA_DIR="$out/stage" sh "$repo/bench/mkinitramfs.sh" "$out/initramfs.cpio" \
        "$repo/rabbit-infer/rabbit-infer.elf" >/dev/null
    status=0
    timeout_command=""
    command -v timeout >/dev/null 2>&1 && timeout_command="timeout 600"
    $timeout_command qemu-system-x86_64 -M q35 -cpu Skylake-Client -smp 4 -m 1024M \
        -kernel "$kernel" -initrd "$out/initramfs.cpio" \
        -display none -monitor none -no-reboot \
        -serial "file:$out/threads-$threads.log" \
        -device isa-debug-exit,iobase=0xf4,iosize=0x04 || status=$?
    tr -d '\r' < "$out/threads-$threads.log" > "$out/threads-$threads.txt"
    cat "$out/threads-$threads.txt"
    [ "$status" -eq 33 ] || { echo "threads-boot: QEMU exit status $status" >&2; exit 1; }
    grep -qxF "INFER threads=$threads" "$out/threads-$threads.txt"
    grep -q "^INFER OK" "$out/threads-$threads.txt"
done

tokens=$(grep '^INFER tokens ' "$out/threads-1.txt")
grep -qxF "$tokens" "$out/threads-4.txt" ||
    { echo "threads-boot: the tokens differ" >&2; exit 1; }
rm -rf "$out/stage" "$out/initramfs.cpio"
echo "threads-boot: same tokens with 1 and 4 threads"
