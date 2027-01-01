#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-only
#
# Build the guest program of the backlog gate, pack it as init and run the gate.
#
# Usage: bench/listen/backlog.sh KERNEL WORKDIR
#
# The compiler is that of rabbit-posix/build.sh: `musl-gcc`, or `clang` and `LLD`
# with MUSL_SYSROOT.

set -eu

kernel=$1
work=$2
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
mkdir -p "$work"

if [ -n "${MUSL_SYSROOT:-}" ]; then
    lib=$MUSL_SYSROOT/usr/lib
    clang --target=x86_64-linux-musl -O2 -Wall -Wextra -Werror -fno-stack-protector \
        -nostdlibinc -isystem "$MUSL_SYSROOT/usr/include" -c "$here/backlog.c" -o "$work/backlog.o"
    "${LLD:?set LLD to an ld.lld}" -static -o "$work/backlog" \
        "$lib/crt1.o" "$lib/crti.o" "$work/backlog.o" "$lib/libc.a" "$lib/crtn.o"
else
    ${MUSL_CC:-musl-gcc} -O2 -Wall -Wextra -Werror -static -o "$work/backlog" "$here/backlog.c"
fi
sh "$here/../mkinitramfs.sh" "$work/initramfs.cpio" "$work/backlog"
python3 -I "$here/backlog.py" "$kernel" "$work/initramfs.cpio" "$work/serial.log"
