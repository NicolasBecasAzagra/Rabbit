#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-only
#
# Build the image of the disk that the kernel mounts at /disk: one
# uncompressed cpio `newc` archive of a directory, padded with zeros to a
# multiple of 1 MiB so a controller with any block size up to 4096 bytes
# accepts it as a whole number of blocks.
#
# Usage: bench/mkdisk.sh OUTPUT DIRECTORY
#
# The format is the one of the initramfs on purpose: `/disk/known.bin` is the
# file `known.bin` of DIRECTORY, and the same parser reads both.

set -eu

if [ $# -ne 2 ] || [ ! -d "$2" ]; then
    echo "usage: $0 OUTPUT DIRECTORY" >&2
    exit 1
fi
case $1 in
    /*) output=$1 ;;
    *) output="$PWD/$1" ;;
esac

(cd "$2" && find . -print | LC_ALL=C cpio -o -H newc > "$output")

size=$(wc -c < "$output")
unit=1048576
padded=$(( (size + unit - 1) / unit * unit ))
dd if=/dev/zero of="$output" bs=1 count=0 seek="$padded" 2>/dev/null
echo "mkdisk: wrote $output ($padded bytes)"
