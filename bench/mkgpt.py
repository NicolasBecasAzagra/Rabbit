#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Write a disk image with a GUID partition table.

Usage: mkgpt.py OUTPUT NAME:TYPE:FILE [NAME:TYPE:FILE ...]

Each argument is one partition: its name, its kind and the file whose bytes it
holds. The kind is `esp` (the EFI system partition, which firmware reads to boot)
or `models` (the partition the kernel mounts at /disk, named `rabbit-models`).
Partitions start on a megabyte, the table is written twice (the header at the
start and a copy at the end, as the specification asks) and both copies carry the
CRC32 of the header and of the array. The disk is padded to a whole number of
megabytes.

No tool outside the Python standard library is used, so the CI builds the same
image as a laptop. The disk GUID is derived from the content, so the same inputs
give the same image byte for byte.
"""
import hashlib
import struct
import sys
import uuid
import zlib

SECTOR = 512
ALIGN = 2048  # sectors: one megabyte
ENTRIES = 128
ENTRY_SIZE = 128
ESP = uuid.UUID("C12A7328-F81F-11D2-BA4B-00A0C93EC93B")
# The kind of the partition of the models: a GUID of the project, fixed.
MODELS = uuid.UUID("5A8C1E52-7D0B-4F5E-9B7A-52AB17E00001")
KINDS = {"esp": ESP, "models": MODELS}


def crc32(data):
    return zlib.crc32(data) & 0xFFFFFFFF


def entry(kind, unique, first, last, name):
    raw = kind.bytes_le + unique.bytes_le + struct.pack("<QQQ", first, last, 0)
    raw += name.encode("utf-16-le").ljust(72, b"\0")
    assert len(raw) == ENTRY_SIZE and len(name) <= 36
    return raw


def header(current, backup, first_usable, last_usable, disk_guid, entries_lba, entries):
    body = struct.pack(
        "<8sIIIIQQQQ16sQIII",
        b"EFI PART", 0x00010000, 92, 0, 0,
        current, backup, first_usable, last_usable, disk_guid.bytes_le,
        entries_lba, ENTRIES, ENTRY_SIZE, crc32(entries),
    )
    checksum = crc32(body)
    body = body[:16] + struct.pack("<I", checksum) + body[20:]
    return body.ljust(SECTOR, b"\0")


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    output = sys.argv[1]
    parts = []
    for argument in sys.argv[2:]:
        name, kind, path = argument.split(":", 2)
        if kind not in KINDS:
            sys.exit(f"unknown kind {kind}: use esp or models")
        with open(path, "rb") as handle:
            parts.append((name, KINDS[kind], handle.read()))

    first_usable = 34
    cursor = ALIGN
    placed = []
    for name, kind, data in parts:
        sectors = -(-len(data) // SECTOR)
        placed.append((name, kind, data, cursor, cursor + sectors - 1))
        cursor += -(-sectors // ALIGN) * ALIGN
    # The room after the last partition for the copy of the table, then a whole
    # number of megabytes.
    total = -(-(cursor + 34) // ALIGN) * ALIGN
    last_usable = total - 34

    digest = hashlib.sha256(b"".join(data for _, _, data in parts)).digest()
    disk_guid = uuid.UUID(bytes=digest[:16], version=4)
    array = b""
    for name, kind, data, first, last in placed:
        unique = uuid.UUID(bytes=hashlib.sha256(digest + name.encode()).digest()[:16], version=4)
        array += entry(kind, unique, first, last, name)
    array = array.ljust(ENTRIES * ENTRY_SIZE, b"\0")

    image = bytearray(total * SECTOR)
    # The protective MBR: one partition of type 0xEE that covers the disk.
    mbr = bytearray(SECTOR)
    mbr[446:462] = struct.pack("<B3sB3sII", 0, b"\x00\x02\x00", 0xEE, b"\xff\xff\xff", 1, min(total - 1, 0xFFFFFFFF))
    mbr[510:512] = b"\x55\xaa"
    image[:SECTOR] = mbr
    image[SECTOR:2 * SECTOR] = header(1, total - 1, first_usable, last_usable, disk_guid, 2, array)
    image[2 * SECTOR:2 * SECTOR + len(array)] = array
    backup_entries = total - 33
    image[backup_entries * SECTOR:backup_entries * SECTOR + len(array)] = array
    image[(total - 1) * SECTOR:total * SECTOR] = header(total - 1, 1, first_usable, last_usable, disk_guid, backup_entries, array)
    for name, kind, data, first, last in placed:
        image[first * SECTOR:first * SECTOR + len(data)] = data
    with open(output, "wb") as handle:
        handle.write(image)
    print(f"mkgpt: wrote {output} ({total * SECTOR} bytes, {len(placed)} partitions)")
    for name, kind, data, first, last in placed:
        print(f"mkgpt:   {name}: sectors {first}..{last} ({len(data)} bytes)")


main()
