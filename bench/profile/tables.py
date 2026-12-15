#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Tables of bench/profile/run.sh, in markdown.

  tables.py q8bench FILE       the Q8_0 product of rabbit-infer against ggml
  tables.py runs DIRECTORY N   the runs of rabbit-infer and llama.cpp
"""

import re
import statistics
import sys
from pathlib import Path


def median(values):
    return statistics.median(values) if values else float("nan")


def q8bench(path):
    cells = {}
    quantize = {}
    for line in Path(path).read_text().splitlines():
        match = re.match(
            r"Q8BENCH impl=([\w-]+) rows=(\d+) cols=(\d+) n=(\d+)(?: cold=(\d+))? us=([0-9.]+)(?: quantize_us=([0-9.]+))?",
            line)
        if not match:
            continue
        impl, rows, cols, n, cold, us, quant = match.groups()
        key = (int(rows), int(cols), int(n), int(cold or 0))
        cells.setdefault(key, {}).setdefault(impl, []).append(float(us))
        if quant:
            quantize.setdefault(key, []).append(float(quant))
    variants = {}
    for line in Path(path).read_text().splitlines():
        match = re.match(r"Q8BENCH impl=(rabbit-tile[\w-]+) rows=\d+ cols=\d+ n=1 cold=\d+ us=([0-9.]+)", line)
        if match:
            variants.setdefault(match.group(1), []).append(float(match.group(2)))
    print("| rows x cols | tokens | rabbit-infer, us | ggml, us | rabbit-infer / ggml | of which quantizing, us |")
    print("|---|---|---|---|---|---|")
    for key in sorted(cells):
        rows, cols, n, cold = key
        mine = median(cells[key].get("rabbit", []))
        theirs = median(cells[key].get("ggml", []))
        label = f"{rows} x {cols}" + (f", {cold} distinct copies, about 1 GB" if cold else "")
        gbps = rows * cols / 32 * 34 / (mine * 1e3) if cold else None
        extra = f"{median(quantize.get(key, [])):.1f}" if not cold else (
            f"weights read at {gbps:.1f} GB/s by rabbit-infer, "
            f"{rows * cols / 32 * 34 / (theirs * 1e3):.1f} GB/s by ggml")
        print(f"| {label} | {n} | {mine:.1f} | {theirs:.1f} | {mine / theirs:.2f}x | {extra} |")
    if variants:
        cold = [key for key in cells if key[3]]
        ggml = median(cells[cold[0]].get("ggml", [])) if cold else float("nan")
        mine = median(cells[cold[0]].get("rabbit", [])) if cold else float("nan")
        size = cold[0][0] * cold[0][1] / 32 * 34 if cold else 0
        print()
        print("The cold sweep with other shapes of the kernel of `rabbit-infer` (rows together, blocks prefetched):")
        print()
        print("| shape | us per matrix | GB/s | against ggml |")
        print("|---|---|---|---|")
        print(f"| 4 rows, no prefetch (today) | {mine:.1f} | {size / (mine * 1e3):.1f} | {mine / ggml:.2f}x |")
        for name, values in sorted(variants.items(), key=lambda item: median(item[1])):
            us = median(values)
            label = name.replace("rabbit-tile", "").replace("-prefetch", " rows, prefetch ")
            print(f"| {label} | {us:.1f} | {size / (us * 1e3):.1f} | {us / ggml:.2f}x |")


def infer_value(text, pattern):
    match = re.search(pattern, text, re.M)
    return float(match.group(1)) if match else float("nan")


def runs(directory, count):
    directory = Path(directory)
    print("| program | tokens written / s | prompt tokens read / s | first token, ms |")
    print("|---|---|---|---|")
    prompt_tokens = None
    for name, label in (("f32", "`rabbit-infer`, `f32` activations"),
                        ("i8", "`rabbit-infer`, integer activations"),
                        ("i8-b16", "`rabbit-infer`, integer, batches of 16")):
        decode, first, prompt = [], [], []
        for n in range(1, int(count) + 1):
            text = (directory / f"infer-{name}-{n}.txt").read_text()
            decode.append(infer_value(text, r"^INFER tok_per_s ([0-9.]+)"))
            first.append(infer_value(text, r"^INFER ttft_ms ([0-9.]+)"))
            match = re.search(r"^INFER prompt=(\d+)", text, re.M)
            prompt_tokens = int(match.group(1)) if match else prompt_tokens
        prompt.append(None)
        print(f"| {label} | {median(decode):.2f} | - | {median(first):.1f} |")
    decode, first, prefill = [], [], []
    for n in range(1, int(count) + 1):
        text = (directory / f"llama-{n}.txt").read_text()
        decode.append(infer_value(text, r"^LLAMA tok_per_s ([0-9.]+)"))
        first.append(infer_value(text, r"^LLAMA ttft_ms ([0-9.]+)"))
    print(f"| llama.cpp, one thread | {median(decode):.2f} | - | {median(first):.1f} |")
    print()
    print("Where the time of `rabbit-infer` goes (integer activations, batches of 16), median of the runs:")
    for stage in ("prefill", "decode"):
        phases = {}
        for n in range(1, int(count) + 1):
            text = (directory / f"infer-i8-b16-{n}.txt").read_text()
            for match in re.finditer(
                    rf"^INFER profile stage={stage} phase=(\w+) ms=([0-9.]+) share=([0-9.]+)", text, re.M):
                phases.setdefault(match.group(1), []).append(float(match.group(2)))
        total = sum(median(values) for values in phases.values()) or 1.0
        print()
        print(f"{stage}:")
        print()
        print("| phase | ms | share |")
        print("|---|---|---|")
        for phase, values in sorted(phases.items(), key=lambda item: -median(item[1])):
            ms = median(values)
            print(f"| {phase} | {ms:.2f} | {100 * ms / total:.1f}% |")


if __name__ == "__main__":
    if sys.argv[1] == "q8bench":
        q8bench(sys.argv[2])
    else:
        runs(sys.argv[2], sys.argv[3])
