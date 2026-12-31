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
        expect(b"talk to the model")
        expect(SHELL)
        type_(b"models\r")
        expect(b"NAME")
        expect(b"* smollm2")
        expect(SHELL)
        type_(b"models use nothing || echo refused-$?\r")
        expect(b"refused-1")
        expect(SHELL)
        type_(b"models use smollm2\r")
        expect(b"ask now uses smollm2")
        expect(SHELL)
        type_(b"ask --help\r")
        expect(b"usage: ask QUESTION")
        expect(SHELL)
        type_(b"ask ''\r")
        expect(b"usage: ask QUESTION")
        expect(SHELL)
        type_(b"ask\r")
        expect(CHAT)
        type_(b"What is the capital of France?\r")
        expect(b"Paris")
        expect(CHAT)
        type_(b"And of Italy?\r")
        expect(b"Rome")
        expect(CHAT)
        # An arrow pressed by mistake is no part of the line.
        type_(b"/models\x1b[D\r")
        expect(b"* smollm2")
        expect(CHAT)
        # Nothing of this ends the chat: an empty line, bytes that are no text,
        # and a model that does not load.
        type_(b"\r")
        expect(CHAT)
        type_(b"\xff\r")
        expect(b"not UTF-8")
        expect(CHAT)
        type_(b"/model nothing\r")
        expect(b"No model nothing")
        expect(CHAT)
        # Ctrl+C stops the answer and not the chat, and at the prompt gives
        # another one.
        type_(b"Tell me a long story about a rabbit.\r")
        # The answer has begun once its second word is there.
        expect(b"rabbit.")
        expect(b"\n")
        expect(b" ")
        type_(b"\x03")
        expect(b"[Stopped.]")
        expect(CHAT)
        # Pressed right after Enter, before any of the answer, it counts too.
        type_(b"Tell me another story about a rabbit.\r")
        expect(b"rabbit.")
        expect(b"\n")
        # No hand is faster than this, and the test without it is faster than
        # `ask` takes the line.
        time.sleep(0.2)
        type_(b"\x03")
        expect(b"[Stopped.]")
        expect(CHAT)
        type_(b"\x03")
        expect(b"^C")
        expect(b"> ")
        type_(b"/models\r")
        expect(b"* smollm2")
        expect(CHAT)
        type_(b"/exit\r")
        expect(SHELL)
        type_(b"mkdir /models/broken; echo x > /models/broken/config.json\r")
        expect(SHELL)
        type_(b"ask\r")
        expect(CHAT)
        type_(b"/model broken\r")
        expect(b"Could not load broken")
        expect(CHAT)
        type_(b"What is the capital of France?\r")
        expect(b"Paris")
        expect(CHAT)
        type_(b"/exit\r")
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
