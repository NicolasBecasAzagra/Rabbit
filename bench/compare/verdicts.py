#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Issue 33: a verdict for each experiment from the summary of one session.

Usage: verdicts.py SUMMARY.csv

A side wins only when the ranges of its boots and of the other's do not overlap;
anything else is a tie. That is the stop rule of the issue: no gain beyond the
spread means the operating system is not where the speed is, for that metric.
"""
import csv
import sys

# (experiment, row, row it is compared with, metric, lower is better)
EXPERIMENTS = [
    ("same binary, writing", "rabbit-llama-t1-mlock", "llama-t1-mlock", "decode_tps", False),
    ("same binary, reading", "rabbit-llama-t1-mlock", "llama-t1-mlock", "prefill_tps", False),
    ("jitter of a token, p50", "rabbit-llama-t1-mlock", "llama-t1-mlock", "decode_p50_ms", True),
    ("jitter of a token, p99", "rabbit-llama-t1-mlock", "llama-t1-mlock", "decode_p99_ms", True),
    ("jitter of a token, worst", "rabbit-llama-t1-mlock", "llama-t1-mlock", "decode_max_ms", True),
    ("start of the program to the first token", "rabbit-llama-t1-mlock", "llama-t1-mlock",
     "first_ms", True),
    ("boot of the machine to the program", "rabbit-llama-t1-mlock", "llama-t1-mlock",
     "boot_ms", True),
    ("cold start to the first token", "rabbit-llama-t1-mlock", "llama-t1-mlock",
     "power_ms", True),
    ("Rabbit: weights pinned before, first token", "rabbit-i8-b64", "rabbit-i8-b64-nopin",
     "first_ms", True),
    ("Rabbit: large pages, first token", "rabbit-i8-b64", "rabbit-i8-b64-4k", "first_ms", True),
    ("Rabbit: large pages, writing", "rabbit-i8-b64", "rabbit-i8-b64-4k", "decode_tps", False),
    ("Rabbit: large pages, reading", "rabbit-i8-b64", "rabbit-i8-b64-4k", "prefill_tps", False),
]


def main(path):
    with open(path, newline="") as file:
        rows = {row["config"]: row for row in csv.DictReader(file)}
    print("| experiment | row | against | metric | median [min, max] | median [min, max] | verdict |")
    print("|---|---|---|---|---|---|---|")
    for name, ours, theirs, metric, lower in EXPERIMENTS:
        cells = []
        ranges = []
        for config in (ours, theirs):
            row = rows.get(config, {})
            values = [row.get(metric + suffix, "") for suffix in ("", "_min", "_max")]
            if not all(values) or row.get("counted") in ("", "0", None):
                break
            median, low, high = map(float, values)
            ranges.append((median, low, high))
            cells.append(f"{median:g} [{low:g}, {high:g}]")
        if len(ranges) != 2:
            print(f"| {name} | {ours} | {theirs} | {metric} | | | not measured |")
            continue
        (a, a_low, a_high), (b, b_low, b_high) = ranges
        if a_high < b_low:
            verdict = "win" if lower else "loss"
        elif b_high < a_low:
            verdict = "loss" if lower else "win"
        else:
            verdict = "tie"
        ratio = f" ({a / b:.2f}x)" if b else ""
        print(f"| {name} | {ours} | {theirs} | {metric} | {cells[0]} | {cells[1]} | {verdict}{ratio} |")


if __name__ == "__main__":
    main(sys.argv[1])
