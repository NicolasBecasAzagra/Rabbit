#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Run QEMU and, if the guest is still there after a limit, say where it is.

Usage: make run-posix QEMU="python3 bench/qemu-watch.py 300"

The first argument is the limit in seconds; the rest is the command line of
QEMU. A guest that ends in time gives its own exit status. One that does not has
the registers of its processors read through the monitor, a few times, with the
function of the kernel each instruction pointer is in, and the status is 124.
`timeout` alone kills a hung boot and leaves nothing to look at.
"""

import bisect
import re
import socket
import subprocess
import sys
import tempfile
import time

SAMPLES = 5


def symbols(kernel: str) -> list[tuple[int, str]]:
    """Addresses of the functions of `kernel`, or nothing without `nm`."""
    try:
        listing = subprocess.run(["nm", "-n", "-C", kernel], capture_output=True, text=True).stdout
    except OSError:
        return []
    found = (line.split(maxsplit=2) for line in listing.splitlines())
    return [(int(f[0], 16), f[2]) for f in found if len(f) == 3 and f[1] in "tT"]


def ask(path: str, command: str) -> str:
    with socket.socket(socket.AF_UNIX) as link:
        link.settimeout(5)
        link.connect(path)
        time.sleep(0.3)
        link.sendall((command + "\n").encode())
        time.sleep(1.0)
        return link.recv(1 << 20).decode(errors="replace")


def report(path: str, kernel: str) -> None:
    table = symbols(kernel)
    addresses = [address for address, _ in table]
    for sample in range(SAMPLES):
        text = ask(path, "info registers -a")
        print(f"qemu-watch: sample {sample}", file=sys.stderr)
        for line in text.splitlines():
            if not line.startswith(("CPU#", "RIP", "RAX", "RSI")):
                continue
            at = re.match(r"RIP=([0-9a-f]+)", line)
            index = bisect.bisect(addresses, int(at[1], 16)) - 1 if at else -1
            name = f"  in {table[index][1]}" if index >= 0 else ""
            print(f"  {line}{name}", file=sys.stderr)
        time.sleep(1.0)


def main(argv: list[str]) -> int:
    limit, arguments = float(argv[0]), argv[1:]
    kernel = arguments[arguments.index("-kernel") + 1]
    if "-monitor" in arguments:
        index = arguments.index("-monitor")
        del arguments[index : index + 2]
    with tempfile.TemporaryDirectory() as directory:
        path = f"{directory}/monitor"
        guest = subprocess.Popen(
            ["qemu-system-x86_64", *arguments, "-monitor", f"unix:{path},server,nowait"])
        try:
            return guest.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            print(f"qemu-watch: the guest is still running after {limit:.0f} s", file=sys.stderr)
            try:
                report(path, kernel)
            except OSError as error:
                print(f"qemu-watch: the monitor did not answer: {error}", file=sys.stderr)
            return 124
        finally:
            guest.kill()
            guest.wait()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
