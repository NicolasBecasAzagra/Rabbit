#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-only
#
# Build the programs of the POSIX suite against musl.
#
# Usage: rabbit-posix/build.sh OUTPUT_DIR
#
# On Linux the compiler is `musl-gcc` (package musl-tools). Elsewhere set
# MUSL_SYSROOT to an unpacked musl and musl-dev of x86_64 (the Alpine packages
# work) and LLD to an `ld.lld`; the compiler is then `clang`.
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
out=$1
mkdir -p "$out"
flags="-O2 -Wall -Wextra -Werror -fno-stack-protector"

if [ -n "${MUSL_SYSROOT:-}" ]; then
	lib=$MUSL_SYSROOT/usr/lib
	for source in "$here"/*.c; do
		object=$out/$(basename "${source%.c}").o
		clang --target=x86_64-linux-musl $flags -nostdlibinc \
			-isystem "$MUSL_SYSROOT/usr/include" -c "$source" -o "$object"
	done
	"${LLD:?set LLD to an ld.lld}" -static -o "$out/posix" \
		"$lib/crt1.o" "$lib/crti.o" "$out"/*.o "$lib/libc.a" "$lib/crtn.o"
else
	${MUSL_CC:-musl-gcc} $flags -static -o "$out/posix" "$here"/*.c
fi
