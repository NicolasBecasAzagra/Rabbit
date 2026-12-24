#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-only
# Temporary probe, not meant to be merged: llama.cpp on Linux and on three
# Rabbit kernels on one runner, interleaved, with the KVM exits of every boot
# counted by reason. Usage: exits.sh KERNELS_DIR ARTIFACTS_DIR WORK_DIR OUT_DIR
set -eu
kernels=$1 artifacts=$2 work=$3 out=$4
T=/sys/kernel/tracing
mkdir -p "$out"
hist() { echo "${2}hist:keys=$3:size=512" | sudo tee "$T/events/kvm/$1/trigger" >/dev/null; }
for round in 1 2 3 4 5; do
    for row in linux linux-nothp idle x2apic slow-idle slow-x2apic; do
        # `-apart`: the two processors of the guest on two cores of the host.
        cpus=2,3 base=${row%-apart} extra=
        [ "$base" = "$row" ] || cpus=0,2
        case $base in
        linux*) name=llama-t1-mlock kernel=$kernels/kernel-idle
                [ "$base" = linux-nothp ] && extra=transparent_hugepage=never ;;
        *) name=rabbit-llama-t1-mlock kernel=$kernels/kernel-$base ;;
        esac
        hist kvm_exit '' exit_reason
        hist kvm_apic '' rw,reg
        RABBIT_PROBE_APPEND=$extra taskset -c "$cpus" python3 bench/compare/compare.py \
            --rabbit "$kernel" --rabbit-elf rabbit-infer/rabbit-infer.elf \
            --mainline "$artifacts/vmlinux" --llama "$work/llama/llama-bench.elf" \
            --model-dir "$work/model" --out "$out/$row-$round" --smp 2 --runs 1 \
            --tokens 1024 --cpu host --only "$name" >/dev/null || echo "$row $round failed"
        sudo cat "$T/events/kvm/kvm_exit/hist" > "$out/$row-$round/exits.hist"
        sudo cat "$T/events/kvm/kvm_apic/hist" > "$out/$row-$round/apic.hist"
        hist kvm_exit '!' exit_reason
        hist kvm_apic '!' rw,reg
        echo "== $row $round"
        grep -h -E 'decode_tps|^[^#]*,' "$out/$row-$round/summary.csv" | cut -d, -f1-20 || true
        grep -h -E 'exit_reason|Hits|Entries' "$out/$row-$round/exits.hist" | sort -t: -k3 -rn | head -12
    done
done
