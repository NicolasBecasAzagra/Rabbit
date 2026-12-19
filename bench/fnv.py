#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Print the FNV-1a 64-bit hash of a file as 16 hexadecimal digits.

The user program of the kernel hashes what it reads from the disk with the same
function, so the boot gate can compare the two without a hash library in the
guest.
"""
import sys

hash_value = 0xCBF29CE484222325
with open(sys.argv[1], "rb") as handle:
    for byte in handle.read():
        hash_value = ((hash_value ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
print(f"{hash_value:016x}")
