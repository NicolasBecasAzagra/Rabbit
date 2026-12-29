#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Type at a shell inside Rabbit and check what it answers.

Usage: shell-test.py QEMU_COMMAND...

The command has to put the serial line of the guest on its standard streams.
"""

import os
import select
import subprocess
import sys
import time

DEADLINE = 120


def main() -> int:
    guest = subprocess.Popen(
        sys.argv[1:], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    output = bytearray()
    seen = 0
    end = time.monotonic() + DEADLINE

    def expect(text: bytes) -> None:
        nonlocal seen
        while True:
            found = output.find(text, seen)
            if found >= 0:
                seen = found + len(text)
                return
            left = end - time.monotonic()
            if left <= 0 or not select.select([guest.stdout], [], [], left)[0]:
                raise SystemExit(f"no {text!r} in time:\n{output[-2000:].decode(errors='replace')}")
            chunk = os.read(guest.stdout.fileno(), 4096)
            if not chunk:
                raise SystemExit(f"the guest ended before {text!r}:\n{output[-2000:].decode(errors='replace')}")
            output.extend(chunk)

    def type_(keys: bytes) -> None:
        guest.stdin.write(keys)
        guest.stdin.flush()

    try:
        expect(b"# ")
        type_(b"echo answer $((6*7))\r")
        expect(b"answer 42")
        expect(b"# ")
        # A wrong letter taken back before the line is sent.
        type_(b"echo sumz\x7fmed\r")
        expect(b"\nsummed")
        expect(b"# ")
        # A program that would not end by itself.
        type_(b"sleep 100; echo not-$((1+1))-reached\r")
        time.sleep(1)
        type_(b"\x03")
        expect(b"# ")
        type_(b"echo status $?\r")
        expect(b"status 130")
        expect(b"# ")
        # `cat` reads lines until the end of file that is typed.
        type_(b"cat\r")
        time.sleep(1)
        type_(b"through cat\r")
        # Once as it is typed, once from `cat`.
        expect(b"through cat\n")
        expect(b"through cat\n")
        type_(b"\x04")
        expect(b"# ")
        type_(b"echo one two three | wc -w\r")
        expect(b"\n3")
        expect(b"# ")
        # Commands by their names, and what they read of the kernel.
        type_(b"ps | grep -c sh\r")
        expect(b"\n")
        expect(b"# ")
        type_(b"free | grep -c Mem && echo free-ran\r")
        expect(b"\nfree-ran")
        expect(b"# ")
        type_(b"exit\r")
        expect(b"Rabbit: boot OK")
        status = guest.wait(timeout=30)
    finally:
        if guest.poll() is None:
            guest.kill()
    if b"not-2-reached" in output:
        print("Ctrl+C did not stop the line")
        return 1
    # What `isa-debug-exit` makes of a boot that went well.
    if status != 33:
        print(f"unexpected QEMU exit status {status}")
        return 1
    print("shell test OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
