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

DEADLINE = 240

# What the six keys from `q` on and the one right of `l` type in each layout.
ROW = ["q", "w", "e", "r", "t", "y", "semicolon", "ret"]
LAYOUTS = {
    "us": "qwerty;",
    "es": "qwerty\u00f1",
    "latam": "qwerty\u00f1",
    "uk": "qwerty;",
    "de": "qwertz\u00f6",
    "fr": "azertym",
    "it": "qwerty\u00f2",
    "pt": "qwerty\u00e7",
    "br": "qwerty\u00e7",
    "dvorak": "',.pyfs",
    "colemak": "qwfpgjo",
}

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
    """Press the keys that type `text` on a US keyboard of the guest."""
    keys = []
    for character in text:
        if character in KEY_NAMES:
            keys.append(KEY_NAMES[character])
        elif character.isupper():
            keys.append(f"shift-{character.lower()}")
        else:
            keys.append(character)
    press_keys(monitor_path, keys)


def press_keys(monitor_path: str, keys: list[str]) -> None:
    """Press keys by the names the monitor of QEMU gives them."""
    with socket.socket(socket.AF_UNIX) as monitor:
        monitor.connect(monitor_path)
        for key in keys:
            monitor.sendall(f"sendkey {key} 20\n".encode())
            time.sleep(0.08)


def main() -> int:
    monitor_path = sys.argv[1]
    if os.path.exists(monitor_path):
        os.remove(monitor_path)
    guest = subprocess.Popen(
        sys.argv[2:], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    usb_keyboard = any(word.split(",")[0] == "usb-kbd" for word in sys.argv)
    turns_off = usb_keyboard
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
        # An image without a model says how to get one; one with it has `ask`.
        type_(b"[ -x /ask ] || models; echo hinted-$((2+3))\r")
        expect(b"hinted-5")
        if b"talk to the model" not in output and b"make image builds one" not in output:
            raise SystemExit("no word on how to get a model")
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
        # A key that writes nothing shows as what it sends, and is not obeyed:
        # an arrow does not move over what is above. Taken back, it is two
        # columns wide.
        type_(b"cat\r")
        time.sleep(1)
        type_(b"a\x1b[Db\x01\x7f\r")
        expect(b"a^[[Db^A\x08 \x08\x08 \x08")
        # What `cat` answers comes before the next keys are typed, or its bytes
        # land in the middle of their echo.
        expect(b"a\x1b[Db")
        # The same where it is the only thing on the line.
        type_(b"\r\x01\x7fz\r")
        expect(b"^A\x08 \x08\x08 \x08z")
        type_(b"\x04")
        expect(PROMPT)
        # A long line is not rubbed out column by column: the serial line takes
        # seconds over it, inside the tick. A new line is begun instead.
        type_(b"cat\r")
        time.sleep(1)
        type_(b"a" * 300 + b"\x15b\r")
        expect(b"a\nb")
        type_(b"\x04")
        expect(PROMPT)
        # A line longer than the terminal edits is cut, and can still be sent.
        type_(b"wc -c\r")
        time.sleep(1)
        type_(b"a" * 5000 + b"\r")
        time.sleep(1)
        type_(b"\x04")
        expect(b"\n4096")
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
        # A loop that never stops shows in the load average.
        type_(b"while :; do :; done &\r")
        expect(PROMPT)
        type_(b"sleep 12; awk '{ print \"load-\" ($1 >= 0.1 ? \"up\" : \"none\") }' /proc/loadavg; kill $!\r")
        expect(b"load-up\n")
        expect(PROMPT)
        # Another layout, typed on the keyboard: the n with tilde, AltGr and
        # 2, and a dead accent before its letter.
        type_(b"keymap es\r")
        expect(PROMPT)
        press(monitor_path, "echo ")
        press_keys(monitor_path, ["semicolon", "alt_r-2", "apostrophe", "a", "ret"])
        expect("\n\u00f1@\u00e1".encode())
        expect(PROMPT)
        type_(b"keymap zz; keymap | grep -c 'layout: es'\r")
        expect(b'no layout "zz"')
        expect(b"\n1")
        expect(PROMPT)
        # Every layout there is, on the keys they do not all agree on. The
        # shell is told on the serial line, whatever the layout.
        for name, typed in LAYOUTS.items():
            type_(f"keymap {name}; read x; echo \"got-$x-end\"\r".encode())
            time.sleep(0.5)
            press_keys(monitor_path, ROW)
            expect(f"got-{typed}-end".encode())
            expect(PROMPT)
        # A machine that boots from its stick is restarted, and comes back.
        if "usb-storage" in " ".join(sys.argv):
            type_(b"reboot\r")
            expect(b"Rabbit: restart")
            expect(b"R A B B I T")
            expect(PROMPT)
        # One run leaves the shell, the others turn the machine off.
        if turns_off:
            type_(b"poweroff\r")
            expect(b"Rabbit: power off")
        else:
            type_(b"exit\r")
            expect(b"Rabbit: boot OK")
        status = guest.wait(timeout=30)
    finally:
        if guest.poll() is None:
            guest.kill()
    if usb_keyboard and b"[usb] keyboard on " not in output:
        print("the keyboard on USB was not found")
        return 1
    if b"job control turned off" in output:
        print("the shell found no terminal to control its jobs")
        return 1
    if b"not-2-reached" in output:
        print("Ctrl+C did not stop the line")
        return 1
    # What `isa-debug-exit` makes of a boot that went well, or what QEMU
    # leaves with when the guest turns itself off.
    if status != (0 if turns_off else 33):
        print(f"unexpected QEMU exit status {status}")
        return 1
    print("shell test OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
