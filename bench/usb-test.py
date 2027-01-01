#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Type at a shell inside Rabbit on keyboards behind USB hubs, plugged and
unplugged while it runs.

Usage: usb-test.py MONITOR_SOCKET QEMU_COMMAND...

The command has to start a machine with no PS/2 keyboard and a controller named
`xhci` with nothing on it: the devices are added here. The serial line of the
guest is on its standard streams and the monitor on the socket.
"""

import os
import re
import select
import socket
import subprocess
import sys
import time

DEADLINE = 180
PROMPT = "\u27a4 ".encode()


def main() -> int:
    monitor_path = sys.argv[1]
    if os.path.exists(monitor_path):
        os.remove(monitor_path)
    # A keyboard behind two hubs from the start.
    at_boot = [
        "-device", "usb-hub,id=outer,bus=xhci.0,port=1",
        "-device", "usb-hub,id=inner,bus=xhci.0,port=1.3",
        "-device", "usb-kbd,id=first,bus=xhci.0,port=1.3.2",
        # Something that is not kept, whose port has to be disabled again.
        "-device", "usb-mouse,bus=xhci.0,port=1.4",
    ]
    trace_path = monitor_path + ".trace"
    at_boot += ["-trace", "usb_hub_clear_port_feature", "-D", trace_path]
    guest = subprocess.Popen(
        sys.argv[2:] + at_boot, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    output = bytearray()
    seen = 0
    end = time.monotonic() + DEADLINE

    def expect(pattern: str) -> str:
        """Wait for the guest to say it, and give what matched."""
        nonlocal seen
        while True:
            found = re.compile(pattern.encode()).search(output, seen)
            if found:
                seen = found.end()
                return found.group(0).decode()
            left = end - time.monotonic()
            if left <= 0 or not select.select([guest.stdout], [], [], left)[0]:
                raise SystemExit(f"no {pattern!r} in time:\n{output[-3000:].decode(errors='replace')}")
            chunk = os.read(guest.stdout.fileno(), 4096)
            if not chunk:
                raise SystemExit(f"the guest ended before {pattern!r}:\n{output[-3000:].decode(errors='replace')}")
            output.extend(chunk)

    def monitor(*commands: str) -> None:
        with socket.socket(socket.AF_UNIX) as line:
            line.connect(monitor_path)
            for command in commands:
                line.sendall(f"{command}\n".encode())
                time.sleep(0.1)

    def types(word: str) -> None:
        """A line typed on the keyboard, which the shell has to answer."""
        keys = ["spc" if key == " " else "minus" if key == "-" else key for key in f"echo {word}"]
        monitor(*(f"sendkey {key} 20" for key in keys), "sendkey ret 20")
        expect(f"\n{word}\r?\n")

    def plugged(port: str) -> None:
        expect(rf"\[usb\] keyboard on \S+ port {port}\r?\n")

    def unplugged(what: str, port: str) -> None:
        expect(rf"\[usb\] {what} on port {port} unplugged")

    try:
        expect(r"\[usb\] hub on port (\d+) with 8 ports")
        root = re.search(rb"hub on port (\d+) ", output).group(1).decode()
        expect(rf"\[usb\] hub on port {root}\.3 with 8 ports")
        plugged(rf"{root}\.3\.2")
        expect(PROMPT.decode())
        types("boot-behind-two-hubs")
        # Unplugged, then back on another port of the outer hub. More often
        # than the controller has slots, so each one has to be given back.
        monitor("device_del first")
        unplugged("keyboard", rf"{root}\.3\.2")
        for turn in range(6):
            monitor(f"device_add usb-kbd,id=again{turn},bus=xhci.0,port=1.5")
            plugged(rf"{root}\.5")
            types(f"hot-{turn}")
            monitor(f"device_del again{turn}")
            unplugged("keyboard", rf"{root}\.5")
        # A hub pulled out with all that is on it, and another put in.
        monitor("device_add usb-kbd,id=deep,bus=xhci.0,port=1.3.4")
        plugged(rf"{root}\.3\.4")
        monitor("device_del outer")
        unplugged("keyboard", rf"{root}\.3\.4")
        unplugged("hub", root)
        monitor("device_add usb-hub,id=later,bus=xhci.0,port=2")
        expect(r"\[usb\] hub on port \d+ with 8 ports")
        monitor("device_add usb-kbd,id=behind,bus=xhci.0,port=2.8")
        plugged(r"\d+\.8")
        types("hub-plugged-later")
        monitor("device_del behind")
        unplugged("keyboard", r"\d+\.8")
        # A hub plugged into that hub, and a keyboard behind both.
        monitor("device_add usb-hub,id=nested,bus=xhci.0,port=2.1")
        expect(r"\[usb\] hub on port \d+\.1 with 8 ports")
        monitor("device_add usb-kbd,id=under,bus=xhci.0,port=2.1.6")
        plugged(r"\d+\.1\.6")
        types("behind-both")
        monitor("device_del under")
        unplugged("keyboard", r"\d+\.1\.6")
        monitor("device_add usb-kbd,id=direct,bus=xhci.0,port=3")
        plugged(r"\d+")
        types("on-a-port-of-its-own")
        guest.stdin.write(b"poweroff\r")
        guest.stdin.flush()
        expect("Rabbit: power off")
        status = guest.wait(timeout=30)
    finally:
        if guest.poll() is None:
            guest.kill()
    with open(trace_path, encoding="utf-8", errors="replace") as trace:
        if not re.search(r"port 4, feature enable", trace.read()):
            print("the port of the mouse was left enabled")
            return 1
    if status != 0:
        print(f"unexpected QEMU exit status {status}")
        return 1
    if b"PANIC" in output or b"transfer error" in output and b"given up" in output:
        print(output.decode(errors="replace"))
        return 1
    print("usb test OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
