#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Ask the model in the shell of Rabbit two questions and check the answers.

Usage: ask-test.py QEMU_COMMAND...

The command has to put the serial line of the guest on its standard streams. The
second question only makes sense after the first, so a right answer shows that
the conversation is kept.
"""

import os
import select
import subprocess
import sys
import time

DEADLINE = 600

# What ends the prompt of the shell, and that of a chat.
SHELL = "➤ ".encode()
CHAT = b"\n> "


def main() -> int:
    guest = subprocess.Popen(sys.argv[1:], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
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
        expect(SHELL)
        type_(b"models\r")
        expect(b"* smollm2")
        expect(SHELL)
        type_(b"models use nothing || echo refused-$?\r")
        expect(b"refused-1")
        expect(SHELL)
        type_(b"ask\r")
        expect(CHAT)
        type_(b"What is the capital of France?\r")
        expect(b"Paris")
        expect(CHAT)
        type_(b"And of Italy?\r")
        expect(b"Rome")
        expect(CHAT)
        type_(b"/models\r")
        expect(b"* smollm2")
        expect(CHAT)
        type_(b"\r")
        expect(SHELL)
        type_(b"exit\r")
        expect(b"Rabbit: boot OK")
        status = guest.wait(timeout=30)
    finally:
        if guest.poll() is None:
            guest.kill()
    if status != 33:
        print(f"unexpected QEMU exit status {status}")
        return 1
    print("ask test OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
