#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Issue 57: the llama.cpp binary writes the same tokens on Rabbit as on Linux.

Boots the binary of prepare-llama.sh as the program of Rabbit, once per thread
count and load mode, and compares its tokens with the log of the same binary run
as a process on Linux. The times it prints are not looked at.

Usage: bench/compare/same_tokens.py --rabbit KERNEL --llama ELF --out DIR \\
    --case NAME MODEL LINUX_LOG PROMPTS [--case ...] [--accel tcg|kvm]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from compare import boot, build_initramfs, read_prompt
from run import qemu_command

# (threads and processors, load mode of llama.cpp)
RUNS = [(1, "mmap"), (2, "mmap+mlock"), (4, "auto")]
# The exit status of QEMU for a boot of Rabbit that reached its end.
BOOT_OK = 33
TOKENS = 64


def tokens(path: Path) -> str:
    """The tokens line of a log, empty when the run did not finish."""
    text = path.read_text(errors="replace").replace("\r", "")
    if not re.search(r"^LLAMA OK$", text, re.M):
        return ""
    match = re.search(r"^LLAMA tokens ([0-9 ]+)$", text, re.M)
    return match.group(1).strip() if match else ""


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("rabbit", "llama", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--case", nargs=4, action="append", required=True,
                        metavar=("NAME", "MODEL", "LINUX_LOG", "PROMPTS"))
    parser.add_argument("--accel", choices=("kvm", "tcg"), default="tcg")
    parser.add_argument("--cpu", default="Skylake-Client")
    parser.add_argument("--memory", default="2048M")
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--qemu", default="qemu-system-x86_64")
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    failed = 0
    for name, model, linux_log, prompts in args.case:
        expected = tokens(Path(linux_log))
        if not expected:
            print(f"[same-tokens] {name}: {linux_log} has no finished run")
            return 1
        initramfs = args.out / f"{name}.cpio"
        prompt = read_prompt(Path(prompts))
        build_initramfs(initramfs, args.llama, {
            "model.gguf": Path(model),
            "bench.conf": "\n".join(["/model.gguf", str(TOKENS), *map(str, prompt)]) + "\n",
        })
        for threads, mode in RUNS:
            log = args.out / f"{name}-t{threads}-{mode}.serial.log"
            log.write_bytes(b"")
            command = qemu_command(
                args.qemu, args.rabbit, initramfs, log, args.accel,
                f"-- {threads} {mode}", args.memory, str(threads), False, args.cpu)
            status, _, _ = boot(command, args.timeout)
            same = status == BOOT_OK and tokens(log) == expected
            failed += not same
            verdict = "same tokens" if same else "FAILED"
            print(f"[same-tokens] {name} threads={threads} mode={mode}: "
                  f"status={status} {verdict}", flush=True)
        initramfs.unlink()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
