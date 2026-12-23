#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""The console on the screen (issue 26): boot through UEFI and read the picture.

Usage: gate.py WORKDIR FONT_SOURCE QEMU [QEMU arguments]

QEMU is started without the exit device, so the guest halts with its last lines
on the screen instead of leaving. When the serial log says the boot is over, the
monitor takes a picture, which is read back by matching each cell with the glyphs
of FONT_SOURCE (rabbit-drivers/src/text.rs). The text on the screen has to hold
the lines the serial line ended with.
"""
import os
import re
import subprocess
import sys
import time

work, font_source, command = sys.argv[1], sys.argv[2], sys.argv[3:]
log = os.path.join(work, "serial.log")
picture = os.path.join(work, "screen.ppm")

with open(font_source) as source:
    table = source.read().split("pub const FONT", 1)[1].split("];\n", 1)[0]
glyphs = {
    tuple(int(value, 16) for value in row.split(",")): chr(0x20 + index)
    for index, row in enumerate(re.findall(r"\[((?:0x[0-9a-f]{2}, ){6}0x[0-9a-f]{2})\]", table))
}
assert len(glyphs) == 95, len(glyphs)

for old in (log, picture):
    if os.path.exists(old):
        os.remove(old)
qemu = subprocess.Popen(
    command + ["-display", "none", "-no-reboot", "-serial", f"file:{log}", "-monitor", "stdio"],
    stdin=subprocess.PIPE,
    stdout=subprocess.DEVNULL,
)


def serial():
    try:
        with open(log, "rb") as file:
            return file.read().decode("ascii", "replace")
    except FileNotFoundError:
        return ""


try:
    deadline = time.time() + 180
    while "Rabbit: boot OK" not in serial():
        if time.time() > deadline or qemu.poll() is not None:
            print(serial())
            sys.exit("screen gate: the boot did not finish")
        time.sleep(1)
    time.sleep(3)
    qemu.stdin.write(f"screendump {picture}\nquit\n".encode())
    qemu.stdin.flush()
    qemu.wait(timeout=60)
finally:
    if qemu.poll() is None:
        qemu.kill()

with open(picture, "rb") as file:
    magic, size, depth, pixels = file.read().split(b"\n", 3)
assert magic == b"P6" and depth == b"255"
width, height = map(int, size.split())
lines = []
for row in range(height // 18):
    line = ""
    for column in range(width // 12):
        rows = []
        for y in range(7):
            bits = 0
            for dot in range(5):
                at = 3 * ((row * 18 + 2 * y) * width + column * 12 + 2 * dot)
                if pixels[at] > 127:
                    bits |= 0x10 >> dot
            rows.append(bits)
        line += glyphs.get(tuple(rows), "\x01")
    lines.append(line.rstrip())
print("\n".join(f"SCREEN| {line}" for line in lines if line))

shown = "".join(lines)
assert "\x01" not in shown, "a cell that is no glyph"
# The last lines of the serial log, as the screen shows them: cut at its width.
tail = [line.rstrip() for line in serial().replace("\r", "").split("\n") if line.strip()][-5:]
columns = width // 12
for line in tail:
    for start in range(0, len(line), columns):
        piece = line[start : start + columns].rstrip()
        assert piece in lines, f"not on the screen: {piece!r}"
assert any("Rabbit: boot OK" in line for line in lines)
print(f"screen gate: passed ({width}x{height})")
