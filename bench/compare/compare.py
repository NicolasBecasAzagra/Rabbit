#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Issue 32: the same GGUF weights and prompt on Rabbit and on llama.cpp.

Rabbit boots its kernel with rabbit-infer as init; mainline Linux boots with
llama_bench.cpp as init. Both guests get the same QEMU command line, memory,
processors and model file. The boots are interleaved, so a drift of the host
touches every configuration alike.

Usage: bench/compare/compare.py --rabbit KERNEL --rabbit-elf ELF \
    --mainline IMAGE --llama ELF --model-dir DIR --out DIR [--accel kvm|tcg]

DIR of --model-dir holds model.gguf and vocab.json (and tokenizer_config.json for a Qwen3).

What the columns mean:
  load_ms      program start to the start of the timed decode, the pin of the
               weights included on both sides.
  first_ms     load_ms + ttft_ms: program start to the first token. This is
               the column that is comparable across the two.
  boot_ms      QEMU started to the first line of the program, timed by the host:
               the firmware of QEMU and the boot of the kernel.
  power_ms     boot_ms + first_ms: from a cold start of the machine to the first
               token (the machine is a virtual one).
  prefill_tps  prompt tokens over the time to the first token after the load.
  decode_tps   tokens after the first over their time.
  load_open_ms, load_model_ms, load_vocab_ms, load_total_ms
               the split of the load of rabbit-infer (INFER load_split), before
               the pin; empty for llama.cpp.
  peak_rss_mb  the peak resident memory of QEMU on the host, the one memory
               figure that is measured the same way for both guests.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))

from run import peak_rss_kb, qemu_command  # noqa: E402

COLUMNS = [
    "run", "config", "qemu_status", "ok", "prompt_tokens", "tokens", "agree_prefix",
    "load_ms", "first_ms", "boot_ms", "power_ms", "prefill_tps", "decode_tps", "peak_rss_mb", "tsc_mhz",
    "token_ids", "load_open_ms", "load_model_ms", "load_vocab_ms", "load_total_ms",
    "decode_p50_ms", "decode_p99_ms", "decode_max_ms", "copy_bytes", "file_faults",
    "file_large_pages", "file_in_place",
]
METRICS = ["load_ms", "first_ms", "boot_ms", "power_ms", "prefill_tps", "decode_tps", "peak_rss_mb",
           "load_open_ms", "load_model_ms", "load_vocab_ms", "load_total_ms",
           "decode_p50_ms", "decode_p99_ms", "decode_max_ms", "copy_bytes", "file_faults",
           "file_large_pages", "file_in_place"]


# Tokens of the prompt that go through a layer together in the batch rows.
BATCH = 16

# A batch at least as long as the prompt of the comparison (59 tokens).
WHOLE_PROMPT = 64


def configurations(threads: int) -> list[tuple[str, str, str]]:
    """(name, kernel, arguments of init) for every row of the comparison."""
    # The arguments of a Rabbit row are the fields it adds to its config.json.
    rows = [("rabbit", "rabbit", "")]
    if threads > 1:
        rows.append((f"rabbit-t{threads}", "rabbit", f'{{"threads": {threads}}}'))
    # The rows name their fields in full: the batch 64 and the kernel
    # shape 6 are what `rabbit-i8-b64` measures, and `rabbit-i8-default` the defaults.
    rows.append(("rabbit-i8", "rabbit", '{"int8": true, "batch": 1}'))
    rows.append(("rabbit-i8-b16", "rabbit",
                 f'{{"int8": true, "batch": {BATCH}, "q8_shape": 0}}'))
    # Issue 33: the same row without the pin of the weights (the first token of
    # a cold start pays for the faults) and on 4 KiB pages (no large pages).
    # They run on the defaults of the runtime (the whole prompt in one batch).
    rows.append(("rabbit-i8-b64-nopin", "rabbit",
                 f'{{"int8": true, "batch": {WHOLE_PROMPT}, "pin": false}}'))
    rows.append(("rabbit-i8-b64-4k", "rabbit",
                 f'{{"int8": true, "batch": {WHOLE_PROMPT}, "huge": false}}'))
    # The shapes of the Q8_0 kernel for a batch (issue 72), with the same bits:
    # four rows by two, three and one token, and three rows by two and four
    # tokens, and the two panel shapes (6 and 7). The default is the panel of four
    # rows by two tokens.
    for code, label in ((1, "k42"), (2, "k43"), (3, "k41"), (4, "k32"), (5, "k34"), (6, "p42"), (7, "p43")):
        rows.append((f"rabbit-i8-b16-{label}", "rabbit",
                     f'{{"int8": true, "batch": {BATCH}, "q8_shape": {code}}}'))
    # The same row with the clock of every phase on: its serial log keeps the
    # `INFER profile` lines. Against `rabbit-i8-b64` it shows what the clocks cost.
    rows.append(("rabbit-i8-b64-profile", "rabbit",
                 f'{{"int8": true, "batch": {WHOLE_PROMPT}, "profile": true}}'))
    if threads > 1:
        rows.append((f"rabbit-i8-b16-t{threads}", "rabbit",
                     f'{{"int8": true, "batch": {BATCH}, "threads": {threads}}}'))
    # The whole prompt in one batch, as llama.cpp reads it.
    rows.append(("rabbit-i8-b64", "rabbit", f'{{"int8": true, "batch": {WHOLE_PROMPT}}}'))
    # What `rabbit-infer` does with the integer activations and nothing else said:
    # the batch of the runtime (128), which reads a prompt of 512 tokens with the
    # weights streamed four times, not eight.
    rows.append(("rabbit-i8-default", "rabbit", '{"int8": true}'))
    if threads > 1:
        rows.append((f"rabbit-i8-b64-t{threads}", "rabbit",
                     f'{{"int8": true, "batch": {WHOLE_PROMPT}, "threads": {threads}}}'))
    # The same llama-bench.elf on both kernels: what differs is the kernel.
    for prefix, kernel in (("llama", "mainline"), ("rabbit-llama", "rabbit-llama")):
        rows.append((f"{prefix}-t1-mlock", kernel, "1 mmap+mlock"))
        if threads > 1:
            rows.append((f"{prefix}-t{threads}-mlock", kernel, f"{threads} mmap+mlock"))
        rows.append((f"{prefix}-t{threads}-default", kernel, f"{threads} auto"))
    return rows


def select_rows(configs: list[tuple[str, str, str]], only: str,
                extra: list[str]) -> list[tuple[str, str, str]]:
    """The rows to run: the list, with the `NAME=JSON` rows of `extra` added
    (Rabbit rows whose JSON is what they add to their config.json), and then only
    the names of the comma list `only` when there is one. A name that no row has
    is an error, so a typo does not turn into a shorter run."""
    rows = list(configs)
    for item in extra:
        name, separator, fields = item.partition("=")
        if not name or not separator:
            raise SystemExit(f"compare: --extra wants NAME=JSON, not {item!r}")
        try:
            json.loads(fields)
        except ValueError as error:
            raise SystemExit(f"compare: --extra {name}: {error}")
        rows.append((name, "rabbit", fields))
    wanted = [name for name in only.split(",") if name]
    if wanted:
        known = {name for name, _, _ in rows}
        unknown = [name for name in wanted if name not in known]
        if unknown:
            raise SystemExit(f"compare: no such row: {', '.join(unknown)}")
        rows = [row for row in rows if row[0] in wanted]
    return rows


def rabbit_config(prompt: list[int], tokens: int, extra: str) -> str:
    """The config.json of a Rabbit row, with the fields its arguments add."""
    config = {"prompt_ids": prompt, "new_tokens": tokens}
    if extra:
        config.update(json.loads(extra))
    return json.dumps(config)


def read_prompt(path: Path) -> list[int]:
    """Every id of a prompts file, in order, as one prompt."""
    ids: list[int] = []
    for line in path.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            ids.extend(int(word) for word in line.split())
    return ids


def value(pattern: str, text: str) -> str:
    match = re.search(pattern, text, re.M)
    return match.group(1) if match else ""


def parse_log(text: str, kernel: str) -> dict[str, str]:
    """The columns one serial log states, empty when it does not."""
    # Mainline prefixes its own lines with a time stamp.
    text = re.sub(r"^\[ *\d+\.\d+\] ", "", text.replace("\r", ""), flags=re.M)
    tag = "INFER" if kernel == "rabbit" else "LLAMA"
    on_rabbit = kernel in ("rabbit", "rabbit-llama")
    row = {
        "ok": str(bool(re.search(rf"^{tag} OK$", text, re.M))),
        "prompt_tokens": value(rf"^{tag} prompt=(\d+)", text),
        "load_ms": value(rf"^{tag} load_ms ([0-9.]+)$", text),
        "token_ids": value(rf"^{tag} tokens ([0-9 ]+)$", text).strip(),
        "decode_tps": value(rf"^{tag} tok_per_s ([0-9.]+)$", text),
    }
    row["tokens"] = str(len(row["token_ids"].split()))
    # Only rabbit-infer splits its load; the pin is not part of these.
    for field in ("open", "model", "vocab", "total"):
        row[f"load_{field}_ms"] = value(rf"^{tag} load_split .*\b{field}_ms=([0-9.]+)", text)
    # The time of each decoded token and the bytes that were copied out of the
    # mapping, which only rabbit-infer reports; the faults on file pages are a
    # line of the Rabbit kernel.
    steps = rf"^{tag} decode_steps n=\d+ min_ms=[0-9.]+ p50_ms=([0-9.]+) p99_ms=([0-9.]+) max_ms=([0-9.]+)"
    found = re.search(steps, text, re.M)
    row["decode_p50_ms"], row["decode_p99_ms"], row["decode_max_ms"] = found.groups() if found else ("", "", "")
    row["copy_bytes"] = value(r"^INFER copies bytes=(\d+)", text)
    faults = re.search(r"^\[user\] file page faults: (\d+) \((\d+) large pages\)", text, re.M)
    row["file_faults"], row["file_large_pages"] = faults.groups() if faults else ("", "")
    row["file_in_place"] = value(r"^\[user\] file large pages mapped in place: (\d+)", text)
    ttft = value(rf"^{tag} ttft_ms ([0-9.]+)$", text)
    pin = value(r"^INFER pinned bytes=\d+ (?:error=\S+ )?ms=([0-9.]+)", text)
    if re.search(r"^INFER pin skipped by the config$", text, re.M):
        # The row that skips the pin: the first token carries the faults.
        pin = "0"
    if on_rabbit:
        row["tsc_mhz"] = value(r"\[time\] TSC (\d+) MHz", text)
    if kernel == "rabbit":
        # A run without its weights pinned does not compare with the rows that
        # lock them.
        if not pin or re.search(r"^INFER pinned .* error=", text, re.M):
            row["ok"] = "False"
    elif on_rabbit:
        # llama.cpp pins its own weights while it loads.
        pin = "0"
    else:
        row["tsc_mhz"] = value(r"tsc: Detected ([0-9.]+) MHz", text)
        pin = "0"
    prefill = 0.0
    if ttft and pin and row["load_ms"]:
        # Rabbit pins inside its first token and llama.cpp while it loads, so
        # the pin moves to the load.
        load = float(row["load_ms"]) + float(pin)
        prefill = float(ttft) - float(pin)
        row["load_ms"] = f"{load:.3f}"
        row["first_ms"] = f"{load + prefill:.3f}"
    if prefill > 0 and row["prompt_tokens"]:
        row["prefill_tps"] = f"{1000 * int(row['prompt_tokens']) / prefill:.3f}"
    return row


def agreement(first: str, second: str) -> int:
    """How many leading tokens two runs share."""
    count = 0
    for a, b in zip(first.split(), second.split()):
        if a != b:
            break
        count += 1
    return count


def summarize(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Median, lowest and highest of every metric over the runs that count."""
    summary = []
    for config in dict.fromkeys(row["config"] for row in rows):
        mine = [row for row in rows if row["config"] == config]
        good = [row for row in mine if row["ok"] == "True"]
        entry = {"config": config, "runs": str(len(mine)), "counted": str(len(good))}
        for metric in METRICS:
            values = [float(row[metric]) for row in good if row.get(metric)]
            if values:
                entry[metric] = f"{statistics.median(values):.2f}"
                entry[f"{metric}_min"] = f"{min(values):.2f}"
                entry[f"{metric}_max"] = f"{max(values):.2f}"
        summary.append(entry)
    return summary


def table(summary: list[dict[str, str]], accel: str) -> str:
    """The markdown table: median and range, with every configuration in it."""
    lines = [
        f"Acceleration: {accel}." + (" Emulation: not a speed." if accel == "tcg" else ""),
        "",
        "| config | counted | " + " | ".join(METRICS) + " |",
        "|---" * (len(METRICS) + 2) + "|",
    ]
    for entry in summary:
        cells = [
            f"{entry[m]} ({entry[m + '_min']} to {entry[m + '_max']})" if m in entry else "-"
            for m in METRICS
        ]
        lines.append(
            f"| {entry['config']} | {entry['counted']}/{entry['runs']} | "
            + " | ".join(cells) + " |"
        )
    lines += [
        "",
        "peak_rss_mb is the memory of QEMU. Mainline unpacks the initramfs into "
        "a file system, so the model is in its guest twice; Rabbit maps it where "
        "it is. That difference is not one of the runtimes.",
    ]
    return "\n".join(lines) + "\n"


def write_csv(path: Path, columns: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, restval="", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build_initramfs(out: Path, elf: Path, files: dict[str, Path | str]) -> None:
    stage = out.with_suffix(".stage")
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    for name, source in files.items():
        if isinstance(source, Path):
            try:
                os.link(source, stage / name)
            except OSError:
                shutil.copy(source, stage / name)
        else:
            (stage / name).write_text(source)
    subprocess.run(
        ["sh", str(ROOT / "bench" / "mkinitramfs.sh"), str(out), str(elf)],
        check=True,
        env={**os.environ, "EXTRA_DIR": str(stage)},
    )
    shutil.rmtree(stage)


# The first line each program prints, with the time stamp mainline may put before it.
PROGRAM_LINE = re.compile(rb"^(?:\[ *\d+\.\d+\] )?(?:INFER |LLAMA start)", re.M)


def boot(command: list[str], timeout: float, log: Path | None = None) -> tuple[int | str, int, float | None]:
    """Run one guest to its end. The second value is the peak RSS in KiB, the third
    the milliseconds until the program of the guest printed to `log`."""
    started = time.monotonic()
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL)
    deadline = started + timeout
    peak = 0
    appeared = None
    while process.poll() is None:
        if log is not None and appeared is None:
            try:
                if PROGRAM_LINE.search(log.read_bytes()):
                    appeared = 1000 * (time.monotonic() - started)
            except FileNotFoundError:
                pass
        if time.monotonic() > deadline:
            process.kill()
            process.wait()
            return "timeout", peak, appeared
        peak = max(peak, peak_rss_kb(process.pid))
        # Short while the boot is timed, then long enough not to disturb the guest.
        time.sleep(0.005 if log is not None and appeared is None else 0.05)
    return process.returncode, peak, appeared


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("rabbit", "rabbit-elf", "mainline", "llama", "model-dir", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--prompts", type=Path,
                        default=ROOT / "bench" / "gguf" / "smollm2" / "prompts.txt")
    parser.add_argument("--accel", choices=("kvm", "tcg"), default="kvm")
    parser.add_argument("--cpu", default="Skylake-Client")
    parser.add_argument("--memory", default="2048M")
    parser.add_argument("--smp", type=int, default=2)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--qemu", default="qemu-system-x86_64")
    parser.add_argument("--only", default="",
                        help="comma list of the rows to run (the agreement needs llama-t1-mlock)")
    parser.add_argument("--extra", action="append", default=[], metavar="NAME=JSON",
                        help="one more Rabbit row, whose JSON is added to its config.json")
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    prompt = read_prompt(args.prompts)
    model = args.model_dir / "model.gguf"
    configs = select_rows(configurations(args.smp), args.only, args.extra)
    rabbit_cpios = {
        name: args.out / f"{name}.cpio" for name, kernel, _ in configs if kernel == "rabbit"
    }
    llama_cpio = args.out / "llama.cpio"
    for name, kernel, threads in configs:
        if kernel == "rabbit":
            files = {
                "model.gguf": model,
                "vocab.json": args.model_dir / "vocab.json",
                "config.json": rabbit_config(prompt, args.tokens, threads),
            }
            # A Qwen3 adds the tokens of its tokenizer_config.json to the vocabulary.
            if (args.model_dir / "tokenizer_config.json").exists():
                files["tokenizer_config.json"] = args.model_dir / "tokenizer_config.json"
            build_initramfs(rabbit_cpios[name], args.rabbit_elf, files)
    build_initramfs(llama_cpio, args.llama, {
        "model.gguf": model,
        "bench.conf": "\n".join(["/model.gguf", str(args.tokens), *map(str, prompt)]) + "\n",
    })

    rows: list[dict[str, str]] = []
    for run in range(1, args.runs + 1):
        for name, kernel, arguments in configs:
            log = args.out / f"{name}-{run}.serial.log"
            log.write_bytes(b"")
            # Mainline hands what follows `--` to init; `panic=-1` ends a
            # guest whose init died, together with -no-reboot.
            append = f"panic=-1 -- {arguments}" if kernel == "mainline" else ""
            if kernel == "rabbit-llama":
                append = f"-- {arguments}"
            command = qemu_command(
                args.qemu,
                args.mainline if kernel == "mainline" else args.rabbit,
                rabbit_cpios[name] if kernel == "rabbit" else llama_cpio,
                log, args.accel, append, args.memory, str(args.smp), False, args.cpu,
            )
            status, peak, appeared = boot(command, args.timeout, log)
            row = parse_log(log.read_text(errors="replace"), kernel)
            if appeared is not None:
                row["boot_ms"] = f"{appeared:.1f}"
                if row.get("first_ms"):
                    row["power_ms"] = f"{appeared + float(row['first_ms']):.1f}"
            row.update(run=str(run), config=name, qemu_status=str(status),
                       peak_rss_mb=f"{peak / 1024:.1f}" if peak else "")
            rows.append(row)
            print(f"[compare] run {run} {name}: status={status} ok={row['ok']}", flush=True)

    reference = next(
        (r["token_ids"] for r in rows if r["config"] == "llama-t1-mlock" and r["ok"] == "True"), "")
    for row in rows:
        row["agree_prefix"] = str(agreement(row["token_ids"], reference))
    # Threads must not change what Rabbit writes (issue 58); with integer
    # activations and batches (issue 59) the tokens are those of llama.cpp, the
    # reference; and the same llama.cpp binary must write the same tokens on
    # Rabbit as on Linux (issue 57).
    alone = next(
        (r["token_ids"] for r in rows if r["config"] == "rabbit" and r["ok"] == "True"), "")
    for row in rows:
        if row["config"].startswith("rabbit-t") and row["token_ids"] != alone:
            row["ok"] = "False"
        integer = row["config"].startswith("rabbit-i8")
        if (integer or row["config"].startswith("rabbit-llama")) and row["token_ids"] != reference:
            row["ok"] = "False"
    summary = summarize(rows)
    write_csv(args.out / "runs.csv", COLUMNS, rows)
    write_csv(args.out / "summary.csv",
              ["config", "runs", "counted"]
              + [f"{m}{s}" for m in METRICS for s in ("", "_min", "_max")], summary)
    (args.out / "table.md").write_text(table(summary, args.accel))
    print(table(summary, args.accel))
    # The archives hold the model; the logs and tables are the result.
    for cpio in [*rabbit_cpios.values(), llama_cpio]:
        cpio.unlink()
    return 0 if all(row["ok"] == "True" for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
