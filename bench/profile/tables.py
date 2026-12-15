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
    print("| rows x cols | tokens | rabbit-infer, us | ggml, us | rabbit-infer / ggml | of which quantizing, us |")
    print("|---|---|---|---|---|---|")
    for key in sorted(cells):
        rows, cols, n, cold = key
        if "rabbit" not in cells[key] or "ggml" not in cells[key]:
            continue
        mine = median(cells[key]["rabbit"])
        theirs = median(cells[key]["ggml"])
        label = f"{rows} x {cols}" + (f", {cold} distinct copies, about 1 GB" if cold else "")
        if cold:
            size = rows * cols / 32 * 34
            extra = (f"weights read at {size / (mine * 1e3):.1f} GB/s by rabbit-infer, "
                     f"{size / (theirs * 1e3):.1f} GB/s by ggml")
        else:
            extra = f"{median(quantize.get(key, [])):.1f}"
        print(f"| {label} | {n} | {mine:.1f} | {theirs:.1f} | {mine / theirs:.2f}x | {extra} |")
    for key in sorted(cells):
        rows, cols, n, cold = key
        shapes = {name: median(values) for name, values in cells[key].items()
                  if name.startswith("rabbit-r")}
        if not shapes or "ggml" not in cells[key]:
            continue
        ggml = median(cells[key]["ggml"])
        print()
        what = f"{cold} distinct copies of {rows} x {cols}, one token" if cold else f"{rows} x {cols}, {n} tokens, hot"
        print(f"Shapes of the kernel of `rabbit-infer` (rows, tokens, blocks prefetched), {what}:")
        print()
        print("| shape | us | against ggml |")
        print("|---|---|---|")
        for name, us in sorted(shapes.items(), key=lambda item: item[1]):
            label = name.replace("rabbit-", "").replace("r", "rows ", 1).replace("-t", ", tokens ").replace("-p", ", prefetch ")
            print(f"| {label} | {us:.1f} | {us / ggml:.2f}x |")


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
