#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-only
# QEMU under KVM with the processor of the host, for the targets of the Makefile:
# `make run QEMU=bench/qemu-kvm.sh`. The accelerator a target asks for is left out,
# and the last `-cpu` of the command line wins over the one of the target.
skip=
for word; do
    shift
    if [ -n "$skip" ]; then
        skip=
    elif [ "$word" = -accel ]; then
        skip=yes
    else
        set -- "$@" "$word"
    fi
done
exec qemu-system-x86_64 "$@" -accel kvm -cpu host
