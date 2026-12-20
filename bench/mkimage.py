#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Build the image of a stick that boots Rabbit (issue 37).

Usage: mkimage.py OUTPUT --efi BOOTX64.EFI --initramfs FILE [--cmdline TEXT]

The image has a GUID partition table and one partition, the EFI system partition,
a FAT file system with the files firmware and the loader look for:

    EFI/BOOT/BOOTX64.EFI   the loader, which embeds the kernel
    initramfs.cpio         the program and what it reads at the root
    cmdline.txt            the command line of the kernel, when there is one

The models are not in it. They live on a disk of their own (`mkstore.py`), so an
update of the system is a new image and leaves them where they are.

The FAT file system is made with mtools (`mformat`, `mmd`, `mcopy`), which writes a
file and not a device and needs no privilege.
"""
import argparse
import os
import subprocess
import sys
import tempfile

here = os.path.dirname(os.path.abspath(__file__))
parser = argparse.ArgumentParser()
parser.add_argument("output")
parser.add_argument("--efi", required=True)
parser.add_argument("--initramfs", required=True)
parser.add_argument("--cmdline")
parser.add_argument("--size-mib", type=int, default=64)
arguments = parser.parse_args()

with tempfile.TemporaryDirectory() as work:
    fat = os.path.join(work, "esp.fat")
    sectors = arguments.size_mib * 2048
    env = dict(os.environ, MTOOLS_SKIP_CHECK="1")

    def tool(*command):
        subprocess.run(command, check=True, env=env, stdout=subprocess.DEVNULL)

    tool("mformat", "-i", fat, "-F", "-C", "-T", str(sectors), "-v", "RABBIT", "::")
    tool("mmd", "-i", fat, "::/EFI", "::/EFI/BOOT")
    tool("mcopy", "-i", fat, arguments.efi, "::/EFI/BOOT/BOOTX64.EFI")
    tool("mcopy", "-i", fat, arguments.initramfs, "::/initramfs.cpio")
    if arguments.cmdline:
        text = os.path.join(work, "cmdline.txt")
        with open(text, "w") as handle:
            handle.write(arguments.cmdline + "\n")
        tool("mcopy", "-i", fat, text, "::/cmdline.txt")
    subprocess.run(
        [sys.executable, os.path.join(here, "mkgpt.py"), arguments.output, f"ESP:esp:{fat}"],
        check=True,
    )
