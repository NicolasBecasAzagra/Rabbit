#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-only
#
# Build the programs of the POSIX suite against musl, or against glibc with
# LIBC=glibc (Linux only: the compiler and the libraries are those of the host).
#
# Usage: rabbit-posix/build.sh OUTPUT_DIR
#
# OUTPUT_DIR gets `posix`, the suite, and `root/`, the files it works on: the
# dynamically linked program and its libraries, the shell script and a static
# busybox (BUSYBOX, default /bin/busybox) with a link for each applet used.
#
# On Linux the compiler is `musl-gcc` (package musl-tools). Elsewhere set
# MUSL_SYSROOT to an unpacked musl and musl-dev of x86_64 (the Alpine packages
# work) and LLD to an `ld.lld`; the compiler is then `clang`.
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
out=$1
mkdir -p "$out"
flags="-O2 -Wall -Wextra -Werror -fno-stack-protector"

glibc=
if [ "${LIBC:-musl}" = glibc ]; then
	glibc=yes
	MUSL_CC=${GLIBC_CC:-gcc}
	MUSL_SYSROOT=
fi

if [ -n "${MUSL_SYSROOT:-}" ]; then
	lib=$MUSL_SYSROOT/usr/lib
	for source in "$here"/*.c; do
		object=$out/$(basename "${source%.c}").o
		clang --target=x86_64-linux-musl $flags -nostdlibinc \
			-isystem "$MUSL_SYSROOT/usr/include" -c "$source" -o "$object"
	done
	"${LLD:?set LLD to an ld.lld}" -static -o "$out/posix" \
		"$lib/crt1.o" "$lib/crti.o" "$out"/*.o "$lib/libc.a" "$lib/crtn.o"
	loader=$MUSL_SYSROOT/lib/ld-musl-x86_64.so.1
else
	${MUSL_CC:-musl-gcc} $flags -static -o "$out/posix" "$here"/*.c
	loader=/lib/ld-musl-x86_64.so.1
fi
[ -n "$glibc" ] && loader=/lib64/ld-linux-x86-64.so.2

root=$out/root
rm -rf "$root"
mkdir -p "$root/lib" "$root/bin"
if [ -n "${MUSL_SYSROOT:-}" ]; then
	objects=$out/dynamic
	mkdir -p "$objects"
	for name in greet plugin main; do
		clang --target=x86_64-linux-musl $flags -fPIC -nostdlibinc \
			-isystem "$MUSL_SYSROOT/usr/include" -c "$here/dynamic/$name.c" -o "$objects/$name.o"
	done
	for name in greet plugin; do
		"$LLD" -shared -soname "lib$name.so" -o "$root/lib/lib$name.so" "$objects/$name.o"
	done
	"$LLD" -pie -dynamic-linker /lib/ld-musl-x86_64.so.1 -o "$root/dynamic" \
		"$lib/Scrt1.o" "$lib/crti.o" "$objects/main.o" "$root/lib/libgreet.so" \
		"$lib/libc.so" "$lib/crtn.o"
else
	for name in greet plugin; do
		${MUSL_CC:-musl-gcc} $flags -fPIC -shared -Wl,-soname,lib$name.so \
			-o "$root/lib/lib$name.so" "$here/dynamic/$name.c"
	done
	${MUSL_CC:-musl-gcc} $flags -fPIE -pie -o "$root/dynamic" \
		"$here/dynamic/main.c" "$root/lib/libgreet.so"
fi
if [ -n "$glibc" ]; then
	# The program names the loader by this path, and the loader looks for the C
	# library in the directory of the architecture.
	mkdir -p "$root/lib64" "$root/lib/x86_64-linux-gnu"
	cp "$loader" "$root/lib64/ld-linux-x86-64.so.2"
	cp "$($MUSL_CC -print-file-name=libc.so.6)" "$root/lib/x86_64-linux-gnu/libc.so.6"
else
	cp "$loader" "$root/lib/ld-musl-x86_64.so.1"
fi
cp "${BUSYBOX:-/bin/busybox}" "$root/busybox"
chmod 755 "$root/busybox" "$root/dynamic"
for applet in cat cut expr grep head ls mkdir mv printf rm rmdir sed seq sh sleep \
	sort tail test tr uname uniq wc xargs echo kill true false; do
	ln -s ../busybox "$root/bin/$applet"
done
cp "$here/suite.sh" "$root/suite.sh"
