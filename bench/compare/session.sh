#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-2.0-only
#
# The session of issue 32 on the rented host, from the unpacked bundle: build
# the reference kernel and llama.cpp, make the model, run the comparison and
# pack the results. It never powers the machine off.
#
# Usage: bench/compare/session.sh
# Environment:
#   CORES  host cores of the guest and QEMU as a comma list (default 2,3); the
#          guest gets as many processors as cores are named
#   RUNS   boots per configuration (default 5)
#   WORK   where the trees and the model go (default ~/compare-work)

set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
cd "$root"
CORES=${CORES:-2,3}
RUNS=${RUNS:-5}
WORK=${WORK:-$HOME/compare-work}
case $CORES in
    *[!0-9,]*) echo "session: CORES is a comma list, such as 2,3" >&2; exit 2 ;;
esac
SMP=$(echo "$CORES" | tr ',' '\n' | grep -c .)
stamp=$(date -u +%Y%m%dT%H%M%SZ)
out="$root/bench/results/compare-kvm/$stamp"
mkdir -p "$out" "$WORK"

if [ ! -w /dev/kvm ]; then
    echo "session: /dev/kvm is not writable" >&2
    exit 1
fi

{
    date -u
    uname -srm
    lscpu
    free -m
    qemu-system-x86_64 --version | head -1
    cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor 2>/dev/null | sort | uniq -c || true
    cat COMMIT SHA256SUMS
} > "$out/host-info.txt" 2>&1
if [ -w /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor ]; then
    for governor in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
        echo performance > "$governor" 2>/dev/null || true
    done
    echo "governor set to performance" >> "$out/host-info.txt"
fi

[ -f artifacts/vmlinux ] || LINUX_TREE="$WORK/linux" sh bench/prepare-mainline.sh "$root/artifacts"
sh bench/compare/prepare-llama.sh "$WORK/llama"
sh bench/compare/prepare-model.sh "$WORK/llama" "$WORK/model"
cp "$WORK/model/model.sha256" "$out/"
cp artifacts/kernel-version.txt "$out/" 2>/dev/null || true
sha256sum artifacts/* "$WORK/llama/llama-bench.elf" > "$out/binaries.sha256"

# The Q8_0 product of rabbit-infer against ggml's on this processor, pinned to the
# first core of the guest: the shapes of the kernel that are tried and a cold sweep.
if [ -f artifacts/rabbit-infer-q8bench ]; then
    chmod +x artifacts/rabbit-infer-q8bench
    mkdir -p "$out/kernels"
    CPU="${CORES%%,*}" sh bench/profile/kernels.sh "$WORK/llama" "$root/artifacts/rabbit-infer-q8bench" \
        "$out/kernels" > "$out/kernels.log" 2>&1 || echo "session: the kernel benchmarks failed, see kernels.log"
    rm -f "$out/kernels/ggml-q8-bench"
fi

status=0
taskset -c "$CORES" python3 bench/compare/compare.py \
    --rabbit artifacts/rabbit-kernel --rabbit-elf artifacts/rabbit-infer.elf \
    --mainline artifacts/vmlinux --llama "$WORK/llama/llama-bench.elf" \
    --model-dir "$WORK/model" --out "$out" --smp "$SMP" --runs "$RUNS" || status=$?

# The logs can name the home directory of the host.
grep -rlF "$HOME" "$out" 2>/dev/null | xargs -r sed -i "s|$HOME|~|g"
tar --owner=0 --group=0 --numeric-owner -C "$(dirname "$out")" -czf "$out.tar.gz" "$stamp"
echo "session: exit $status, results in $out.tar.gz"
echo "REMINDER: copy the results, then destroy the server and check that it is gone."
exit "$status"
