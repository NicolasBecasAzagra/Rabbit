#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Boot `fork_bench` on Rabbit and on mainline Linux, interleaved, and print a table.

Usage: bench/fork/run.py --rabbit KERNEL --mainline IMAGE --initramfs CPIO --out DIR
"""

from __future__ import annotations

import argparse
import re
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run import qemu_command  # noqa: E402

LINE = re.compile(r"FORK mib=(\d+) writes=(\d) min_us=([0-9.]+) p50_us=([0-9.]+) p99_us=([0-9.]+)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("rabbit", "mainline", "initramfs", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--accel", choices=("kvm", "tcg"), default="kvm")
    parser.add_argument("--cpu", default="host")
    parser.add_argument("--runs", type=int, default=7)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    kernels = {"linux": args.mainline, "rabbit": args.rabbit}
    results: dict[tuple[str, int, int], list[float]] = {}
    for run in range(1, args.runs + 1):
        for name, image in kernels.items():
            log = args.out / f"{name}-{run}.serial.log"
            command = qemu_command(
                "qemu-system-x86_64", image, args.initramfs, log, args.accel,
                "panic=-1" if name == "linux" else "", "1024M", "2", cpu=args.cpu,
            )
            subprocess.run(command, check=False, timeout=600)
            text = log.read_text(errors="replace")
            if "FORK OK" not in text:
                print(f"fork: {name} run {run} did not finish, see {log}", file=sys.stderr)
                return 1
            for size, writes, _, median, _ in LINE.findall(text):
                results.setdefault((name, int(size), int(writes)), []).append(float(median))

    print(f"Median of {args.runs} boots of the median of each boot, microseconds (range).\n")
    print("| parent memory | child writes | Linux | Rabbit | Rabbit / Linux |")
    print("|---|---|---|---|---|")
    for _, size, writes in sorted(key for key in results if key[0] == "linux"):
        linux, rabbit = results["linux", size, writes], results["rabbit", size, writes]
        cells = [
            f"{statistics.median(v):.1f} ({min(v):.1f} to {max(v):.1f})" for v in (linux, rabbit)
        ]
        ratio = statistics.median(rabbit) / statistics.median(linux)
        print(f"| {size} MiB | {'every page' if writes else 'nothing'} | {cells[0]} | {cells[1]} | {ratio:.2f}x |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
