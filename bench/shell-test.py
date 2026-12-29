#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Type at a shell inside Rabbit and check what it answers.

Usage: shell-test.py MONITOR_SOCKET QEMU_COMMAND...

The command has to put the serial line of the guest on its standard streams, and
the monitor on the socket, through which keys of the keyboard are pressed.
"""

import os
import select
import socket
import subprocess
import sys
import time

DEADLINE = 120

# What ends the prompt: the arrow of its second line.
PROMPT = "\u27a4 ".encode()

# What the monitor of QEMU calls the keys that are not a letter or a digit.
KEY_NAMES = {
    " ": "spc",
    "\n": "ret",
    "-": "minus",
    "_": "shift-minus",
    "!": "shift-1",
    "|": "shift-backslash",
    "/": "slash",
    "\b": "backspace",
}


def press(monitor_path: str, text: str) -> None:
    """Press the keys that type `text` on the keyboard of the guest."""
    with socket.socket(socket.AF_UNIX) as monitor:
        monitor.connect(monitor_path)
        for character in text:
            if character in KEY_NAMES:
                key = KEY_NAMES[character]
            elif character.isupper():
                key = f"shift-{character.lower()}"
            else:
                key = character
            monitor.sendall(f"sendkey {key} 20\n".encode())
            time.sleep(0.08)


def main() -> int:
    monitor_path = sys.argv[1]
    if os.path.exists(monitor_path):
        os.remove(monitor_path)
    guest = subprocess.Popen(
        sys.argv[2:], stdin=subprocess.PIPE, stdout=subprocess.PIPE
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
        expect(b"R A B B I T")
        expect(PROMPT)
        type_(b"help\r")
        expect(b"Ctrl+Z suspends")
        expect(PROMPT)
        type_(b"echo answer $((6*7))\r")
        expect(b"answer 42")
        expect(PROMPT)
        # A wrong letter taken back before the line is sent.
        type_(b"echo sumz\x7fmed\r")
        expect(b"\nsummed")
        expect(PROMPT)
        # A program that would not end by itself.
        type_(b"sleep 100; echo not-$((1+1))-reached\r")
        time.sleep(1)
        type_(b"\x03")
        expect(PROMPT)
        type_(b"echo status $?\r")
        expect(b"status 130")
        expect(PROMPT)
        # `cat` reads lines until the end of file that is typed.
        type_(b"cat\r")
        time.sleep(1)
        type_(b"through cat\r")
        # Once as it is typed, once from `cat`.
        expect(b"through cat\n")
        expect(b"through cat\n")
        type_(b"\x04")
        expect(PROMPT)
        type_(b"echo one two three | wc -w\r")
        expect(b"\n3")
        expect(PROMPT)
        # Commands by their names, and what they read of the kernel.
        type_(b"ps | grep -c sh\r")
        expect(b"\n")
        expect(PROMPT)
        type_(b"free | grep -c Mem && echo free-ran\r")
        expect(b"\nfree-ran")
        expect(PROMPT)
        # The same from the keyboard: shift, a key taken back and a pipe.
        press(monitor_path, "echo Key_q\b1! | tr K k\n")
        expect(b"\nkey_1!")
        expect(PROMPT)
        # A job suspended, sent on behind, listed, brought back and ended.
        type_(b"sleep 60\r")
        time.sleep(1)
        type_(b"\x1a")
        expect(b"Stopped")
        expect(PROMPT)
        type_(b"bg; jobs\r")
        expect(b"Running")
        expect(PROMPT)
        type_(b"fg\r")
        time.sleep(1)
        type_(b"\x03")
        expect(PROMPT)
        type_(b"jobs | wc -l; echo jobs-$((3+4))\r")
        expect(b"jobs-7")
        expect(PROMPT)
        # A program that sleeps costs no processor, on whichever it runs.
        type_(b"sleep 30 &\r")
        expect(PROMPT)
        type_(b"sleep 4; awk '{ print \"spent-\" ($14 + $15 < 100 ? \"little\" : \"much\") }' /proc/$!/stat\r")
        expect(b"\nspent-")
        expect(b"\n")
        if not output[:seen].rstrip().endswith(b"spent-little"):
            raise SystemExit("a sleeping program used the processor")
        type_(b"kill $!\r")
        expect(PROMPT)
        type_(b"exit\r")
        expect(b"Rabbit: boot OK")
        status = guest.wait(timeout=30)
    finally:
        if guest.poll() is None:
            guest.kill()
    if "usb-kbd" in sys.argv and b"[usb] keyboard" not in output:
        print("the keyboard on USB was not found")
        return 1
    if b"job control turned off" in output:
        print("the shell found no terminal to control its jobs")
        return 1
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
