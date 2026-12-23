#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Write an ACPI IVRS table that holds one IVMD block, for QEMU's -acpitable.

Usage: bench/mkivmd.py OUTPUT BUS:SLOT.FUNCTION START LENGTH
"""

import struct
import sys

output, where, start, length = sys.argv[1:]
bus, rest = where.split(":")
slot, function = rest.split(".")
device = int(bus, 16) << 8 | int(slot, 16) << 3 | int(function, 16)

# Type 0x21 (one device), flags: identity map, read and write.
block = struct.pack("<BBHHH8xQQ", 0x21, 0x07, 32, device, 0, int(start, 0), int(length, 0))
# IVinfo and eight reserved bytes come before the blocks.
body = struct.pack("<I8x", 0) + block
header = struct.pack("<4sIBB6s8sI4sI", b"IVRS", 36 + len(body), 2, 0, b"RABBIT",
                     b"IVMDTEST", 1, b"RABT", 1)
table = bytearray(header + body)
table[9] = -sum(table) & 0xff
with open(output, "wb") as out:
    out.write(table)
