#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Write an ACPI IVRS table that holds one IVMD block, for QEMU's -acpitable.

Usage: bench/mkivmd.py OUTPUT BUS:SLOT.FUNCTION START LENGTH
       bench/mkivmd.py OUTPUT BUS:SLOT.FUNCTION --alias BUS:SLOT.FUNCTION

With `--alias` the table holds one IVHD block instead, with the one entry that says the
accesses of the first device carry the identifier of the second.
"""

import struct
import sys



def identifier(where):
    bus, rest = where.split(":")
    slot, function = rest.split(".")
    return int(bus, 16) << 8 | int(slot, 16) << 3 | int(function, 16)


output, where, start, length = sys.argv[1:]
device = identifier(where)
if start == "--alias":
    # An alias select entry: type, device, data setting, reserved, source, reserved.
    entry = struct.pack("<BHBBHB", 0x42, device, 0, 0, identifier(length), 0)
    # Type 0x10 and its 24 byte header, with the registers where QEMU has them.
    block = struct.pack("<BBHHHQHHI", 0x10, 0, 24 + len(entry), 0x18, 0x40, 0xfed80000, 0, 0, 0) + entry
else:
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
