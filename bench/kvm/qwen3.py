#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""The Qwen3-1.7B session on the KVM host, one time boxed step after another.

The steps are the preflight, the host information, the checkpoint, two Q8
conversions that have to give the same bytes, the native decode, the archive of
the guest, the boots, the PyTorch environment, the reference logits and the
agent probe. Every step writes its own log as it runs and its line in
`steps.csv` when it ends, so a step that fails or runs out of time keeps what
the earlier ones wrote; the steps that need it are skipped. One deadline,
`--max-minutes`, covers the whole session and cuts every time box. The results
are packed even when the session is interrupted.

`--accel tcg` rehearses the session with a synthetic model of the Qwen3 layout:
nothing is downloaded, the guest has 3 GiB, and its numbers are no speed.
`--dry-run` prints the steps and their commands and runs nothing.

Usage: bench/kvm/run-session.sh qwen3 [--accel kvm|tcg] [--dry-run] [...]
"""

from __future__ import annotations

import argparse
import array
import csv
import json
import math
import os
import re
import shlex
import signal
import statistics
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# The official command of pytorch.org/get-started/previous-versions for the CPU
# wheels, and the last transformers 4 release, which has Qwen3ForCausalLM.
TORCH = "torch==2.9.1"
TORCH_INDEX = "https://download.pytorch.org/whl/cpu"
TRANSFORMERS = "transformers==4.57.6"

# The prompts, with the ids of rabbit-infer/tests/fixtures/qwen3_tokenizer.json.
# The first one is the prompt of the guest.
PROMPTS = [
    ("The capital of France is", [785, 6722, 315, 9625, 374]),
    (
        "def f(a_b, *args):\n    return [i**2 for i in range(10)]  # done\n\n\nf(__name__)",
        [750, 282, 2877, 880, 11, 353, 2116, 982, 262, 470, 508, 72, 334, 17, 369,
         600, 304, 2088, 7, 16, 15, 7252, 220, 671, 2814, 1406, 69, 5513, 606, 19141],
    ),
    (
        '{"name": "list_files", "arguments": {"path": "/tmp", "depth": 3, "all": true, "x": null}}',
        [4913, 606, 788, 330, 1607, 10931, 497, 330, 16370, 788, 5212, 2343, 788,
         3521, 5173, 497, 330, 17561, 788, 220, 18, 11, 330, 541, 788, 830, 11, 330,
         87, 788, 845, 3417],
    ),
]
# The tokens the guest generates when it gets no argument.
TOKENS = 8
# The Q8 file of the session of 2026-12-13, from the checkpoint of
# bench/fetch-qwen3.sh. Another host or compiler may write other bytes, so a
# difference is reported and does not stop the session.
Q8_SHA256 = "61542e9c1884bae43f552b7d2585ac4dd66714f54942b6ec2563aa51841a92b5"

# Below this share of equal first choices the decoder is suspected to be wrong,
# not only rounded. It is a floor for that check and no claim of accuracy.
AGREEMENT_FLOOR = 0.5

MODEL_FILES = [
    "config.json", "generation_config.json", "vocab.json", "tokenizer_config.json",
    "model.safetensors",
]
# The archive of the agent is built here and the server of the rig binds the
# ports it names. The selftest gives the rig a datagram and a request on every
# run, whatever the model decides to call.
AGENT_PORTS = (43512, 43513)
AGENT_NET_CONF = (
    "address=10.0.2.2\n"
    f"port={AGENT_PORTS[0]}\n"
    f"http_port={AGENT_PORTS[1]}\n"
    "scheme=http\npath=/agent\nselftest=1\n"
)
AGENT_RUNS = 3
BIG_SHAPE = ["--hidden", "2048", "--layers", "16", "--heads", "16",
             "--kv-heads", "8", "--ffn", "6144", "--vocab", "151936"]

# Seconds each step may take on the host, and under emulation.
BOXES = {
    "preflight": (600, 600),
    "hostinfo": (120, 120),
    "model": (3600, 900),
    "quantize": (2400, 1200),
    "native": (1800, 1800),
    "initramfs": (900, 900),
    "boot": (900, 1800),
    "agent-archive": (900, 900),
    "agent": (2700, 10800),
    "venv": (1200, 1200),
    "torch": (2400, 2400),
    "probe": (3600, 3600),
}

BOOT_COLUMNS = [
    "boot", "qemu_status", "wall_s", "load_s", "ok", "golden_match", "tokens", "ttft_ms",
    "tok_per_s", "pin_bytes", "pin_ms", "large_blocks", "large_pages",
    "file_large_pages", "resident_bytes", "resident_anonymous",
    "resident_file_blocks", "resident_archive_pages", "free_bytes",
]

BOOT_PATTERNS = {
    ("tokens",): r"^INFER tokens (.*)$",
    ("ttft_ms",): r"^INFER ttft_ms ([0-9.]+)$",
    ("tok_per_s",): r"^INFER tok_per_s ([0-9.]+)$",
    ("golden_match",): r"^INFER golden .* match=(true|false)$",
    ("pin_bytes", "pin_ms", "large_blocks"):
        r"^INFER pinned bytes=(\d+) (?:error=\S+ )?ms=([0-9.]+) large_blocks=(\d+)$",
    ("large_pages",): r"^\[user\] large pages mapped: (\d+)$",
    ("file_large_pages",): r"^\[user\] file page faults: \d+ \((\d+) large pages\)$",
    ("resident_bytes", "resident_anonymous", "resident_file_blocks", "resident_archive_pages"):
        r"^\[user\] resident bytes: (\d+) \(anonymous (\d+), copied file blocks (\d+), archive pages (\d+)\)$",
    ("free_bytes",): r"^\[user\] free memory: (\d+) bytes$",
}


class StepError(Exception):
    """A step that did not do its work: the message says why."""


def parse_boot_log(text: str) -> dict[str, str]:
    """The columns of one boot that its serial log states, empty when it does not."""
    text = text.replace("\r", "")
    row = {name: "" for names in BOOT_PATTERNS for name in names}
    for names, pattern in BOOT_PATTERNS.items():
        match = re.search(pattern, text, re.M)
        if match:
            row.update(zip(names, match.groups()))
    row["ok"] = "true" if re.search(r"^INFER OK$", text, re.M) else "false"
    return row


def boot_failure(row: dict[str, str], expected: list[int]) -> str:
    """Why a boot does not count, or the empty string."""
    if str(row["qemu_status"]) != "33":
        return f"QEMU status {row['qemu_status']}"
    if row["ok"] != "true":
        return "no INFER OK line"
    if row["tokens"].split() != [str(token) for token in expected]:
        return "tokens differ from the native decode"
    if not int(row["large_blocks"] or 0):
        return "no large block"
    return ""


def summarize(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Median, minimum and maximum of the measured columns of the counted boots."""
    out = []
    for name in ("load_s", "ttft_ms", "tok_per_s", "pin_ms", "resident_bytes", "large_pages",
                 "file_large_pages", "free_bytes"):
        values = [float(row[name]) for row in rows if row.get(name)]
        if values:
            out.append({
                "measure": name,
                "boots": str(len(values)),
                "median": f"{statistics.median(values):.3f}",
                "min": f"{min(values):.3f}",
                "max": f"{max(values):.3f}",
            })
    return out


def parse_decode(text: str) -> list[tuple[list[int], list[int]]]:
    """The (prompt, tokens) pairs of `rabbit-infer-golden --root`."""
    out = []
    for match in re.finditer(r"^ROOT prompt=\d+ prompt_ids=([\d,]+) tokens=([\d,]+)$", text, re.M):
        out.append(tuple([int(v) for v in group.split(",")] for group in match.groups()))
    return out


def log_softmax(row: list[float]) -> list[float]:
    top = max(row)
    total = math.log(math.fsum(math.exp(value - top) for value in row))
    return [value - top - total for value in row]


def compare_row(native: list[float], reference: list[float], token: int) -> dict[str, object]:
    """One step of the native decode against the reference logits."""
    differences = [abs(a - b) for a, b in zip(native, reference)]
    best = max(range(len(reference)), key=reference.__getitem__)
    norm = math.sqrt(math.fsum(a * a for a in native) * math.fsum(b * b for b in reference))
    p, q = log_softmax(reference), log_softmax(native)
    return {
        "native_token": token,
        "reference_top1": best,
        "agree": best == token,
        "reference_rank": sum(value > reference[token] for value in reference),
        "max_abs_diff": max(differences),
        "mean_abs_diff": math.fsum(differences) / len(differences),
        "cosine": math.fsum(a * b for a, b in zip(native, reference)) / norm if norm else 0.0,
        "kl": math.fsum(math.exp(a) * (a - b) for a, b in zip(p, q)),
    }


def guest_config(config: str, prompt: list[int], expected: list[int]) -> str:
    """`config.json` of the guest: the prompt and the tokens it has to give."""
    data = json.loads(config)
    data["prompt_ids"] = prompt
    data["expected_tokens"] = expected
    return json.dumps(data)


def torch_compare(args: argparse.Namespace) -> int:
    """Run by the Python of the environment: reference logits on the same tokens."""
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    available = 0
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        match = re.search(r"MemAvailable:\s+(\d+)", meminfo.read_text())
        available = int(match.group(1)) // (1024 * 1024) if match else 0
    dtype = torch.float32 if available >= 10 else torch.bfloat16
    print(f"TORCH torch={torch.__version__} transformers={transformers.__version__} "
          f"dtype={dtype} available_gib={available}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=dtype).eval()

    decoded = parse_decode(Path(args.decode).read_text())
    logits = Path(args.logits).read_bytes()
    offset = 0
    prompts = []
    agreed = steps = 0
    for index, (prompt, tokens) in enumerate(decoded):
        text = PROMPTS[index][0]
        ids = tokenizer(text).input_ids
        if ids != prompt:
            raise SystemExit(f"TORCH prompt {index}: the tokenizer gives other ids: {ids}")
        with torch.no_grad():
            out = model(torch.tensor([prompt + tokens[:-1]])).logits[0, len(prompt) - 1:].float()
            greedy = model.generate(
                torch.tensor([prompt]), max_new_tokens=len(tokens), do_sample=False,
                temperature=None, top_p=None, top_k=None,
            )[0, len(prompt):].tolist()
        rows = []
        for step, token in enumerate(tokens):
            size = out.shape[1] * 4
            native = array.array("f", logits[offset : offset + size])
            offset += size
            if len(native) != out.shape[1]:
                raise SystemExit("TORCH the native logits are shorter than the tokens")
            rows.append(compare_row(native.tolist(), out[step].tolist(), token))
        steps += len(rows)
        agreed += sum(row["agree"] for row in rows)
        prompts.append({"prompt": text, "native_tokens": tokens, "reference_greedy": greedy,
                        "steps": rows})
        print(f"TORCH prompt={index} agree={sum(r['agree'] for r in rows)}/{len(rows)} "
              f"max_abs_diff={max(r['max_abs_diff'] for r in rows):.4f} "
              f"min_cosine={min(r['cosine'] for r in rows):.6f} "
              f"greedy_equal={greedy == tokens}")
    if offset != len(logits):
        raise SystemExit("TORCH the native logits are longer than the tokens")
    share = agreed / steps if steps else 0.0
    Path(args.out).write_text(json.dumps({
        "torch": torch.__version__, "transformers": transformers.__version__,
        "dtype": str(dtype), "compared": "rabbit-infer Q8 against the checkpoint in " + str(dtype),
        "agree": agreed, "steps": steps, "prompts": prompts,
    }, indent=2) + "\n")
    print(f"TORCH agree={agreed}/{steps}")
    return 0 if share >= AGREEMENT_FLOOR else 1


class Session:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.tcg = args.accel == "tcg"
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        cache = Path.home() / ".cache" / "rabbit"
        if self.tcg:
            parent = cache / "qwen3-rehearsal"
            work = parent / "work"
        else:
            parent = ROOT / "bench" / "results" / "qwen3-kvm"
            work = ROOT / "work"
        self.out = Path(args.out or parent / stamp).resolve()
        self.work = Path(args.work or work).resolve()
        self.memory = args.memory or ("3G" if self.tcg else "6G")
        self.cores = args.cores if args.cores is not None else ("" if self.tcg else "2,3")
        self.reps = args.reps or (1 if self.tcg else 5)
        bundled = ROOT / "artifacts"
        built = cache / "target"
        # `cargo --target` puts the host tools under the name of the target.
        tools = sorted((built / "infer-host").glob("*/release/rabbit-infer-golden"))
        host = tools[0].parent if tools else built / "infer-host" / "release"

        def pick(given: str, name: str, fallback: Path) -> Path:
            if given:
                return Path(given).resolve()
            return bundled / name if (bundled / name).exists() else fallback

        self.kernel = pick(args.kernel, "rabbit-kernel",
                           built / "x86_64-rabbit" / "release" / "rabbit-kernel")
        self.infer = pick(args.infer, "rabbit-infer.elf", ROOT / "rabbit-infer" / "rabbit-infer.elf")
        self.quantizer = pick(args.quantize, "rabbit-infer-quantize", host / "rabbit-infer-quantize")
        self.golden = pick(args.golden, "rabbit-infer-golden", host / "rabbit-infer-golden")
        self.agent = pick(args.agent, "rabbit-agent.elf", ROOT / "rabbit-agent" / "rabbit-agent.elf")
        self.mainline = pick(args.mainline, "vmlinux", ROOT / "artifacts" / "vmlinux")
        self.agent_initramfs = self.work / "agent.cpio"
        self.gen = Path(args.gen).resolve() if args.gen else host / "rabbit-infer-gen"
        self.tokenizer = Path(args.tokenizer_dir or cache / "qwen3-tokenizer")
        self.model = self.work / ("model-dummy-bf16" if self.tcg else "model-qwen3")
        if args.dummy:
            self.model = Path(args.dummy).resolve()
        self.q8 = self.work / "q8"
        self.initramfs = self.work / "initramfs.cpio"
        self.python = Path(args.torch_python) if args.torch_python else self.work / "venv" / "bin" / "python"
        self.log: Path | None = None
        self.deadline = 0.0
        self.session_deadline = math.inf

    def box(self, name: str) -> int:
        return BOXES[name][1 if self.tcg else 0]

    def arm(self, name: str) -> None:
        """Start the time box `name`, cut by what is left of the session."""
        self.deadline = min(time.monotonic() + self.box(name), self.session_deadline)

    def expired(self) -> bool:
        return time.monotonic() >= self.session_deadline

    def spent(self) -> str:
        return "session deadline spent" if self.expired() else "time box spent"

    def run(self, command: list, env: dict | None = None, stdout: Path | None = None,
            watch=lambda: None) -> None:
        """Run one command of the current step inside what is left of its time.

        `watch` is called while the command runs.
        """
        command = [str(part) for part in command]
        words = " ".join(
            [f"{key}={shlex.quote(value)}" for key, value in (env or {}).items()]
            + [shlex.quote(part) for part in command]
        )
        if stdout:
            words += f" > {stdout}"
        if self.args.dry_run:
            print(f"    $ {words}")
            return
        if time.monotonic() >= self.deadline:
            raise StepError(self.spent())
        with self.log.open("a") as log:
            log.write(f"$ {words}\n")
            log.flush()
            sink = stdout.open("w") if stdout else log
            process = subprocess.Popen(
                command, stdout=sink, stderr=log, cwd=ROOT,
                env={**os.environ, **(env or {})}, start_new_session=True,
            )
            try:
                while True:
                    watch()
                    try:
                        status = process.wait(timeout=0.2)
                        break
                    except subprocess.TimeoutExpired:
                        if time.monotonic() >= self.deadline:
                            raise StepError(self.spent()) from None
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                if stdout:
                    sink.close()
        if status != 0:
            raise StepError(f"{Path(command[0]).name} exited with status {status}")

    # The steps.

    def preflight(self) -> None:
        self.run(["sh", ROOT / "bench" / "kvm" / "preflight.sh", self.out / "preflight"], env={
            "STAGE": "qwen3", "ACCEL": self.args.accel, "QEMU_MEM": self.memory,
            "WORK": str(self.work), "KERNEL": str(self.kernel), "QEMU": self.args.qemu,
            "CORES": self.cores,
        })

    def hostinfo(self) -> None:
        script = (
            "date -u; uname -srvm; lscpu 2>/dev/null || sysctl -n machdep.cpu.brand_string; "
            "free -b 2>/dev/null || sysctl -n hw.memsize; df -Pk . ; \"$0\" --version; "
            "cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor 2>/dev/null | sort | uniq -c; "
            "for f in /sys/kernel/mm/transparent_hugepage/enabled /sys/module/kvm*/parameters/*; "
            "do [ -r \"$f\" ] && echo \"$f=$(cat \"$f\")\"; done; cat COMMIT 2>/dev/null || git rev-parse HEAD"
        )
        self.run(["sh", "-c", script + "; true", self.args.qemu], stdout=self.out / "host-info.txt")
        self.run(["sh", "-c", "for f in \"$@\"; do sha256sum \"$f\" 2>/dev/null || shasum -a 256 \"$f\"; done",
                  "sh", self.kernel, self.infer, self.quantizer, self.golden],
                 stdout=self.out / "binaries.sha256")

    def fetch(self) -> None:
        if not self.tcg:
            self.run(["sh", ROOT / "bench" / "fetch-qwen3.sh", self.model])
            return
        if (self.model / "model.safetensors").is_file():
            return
        self.run([self.gen, "--out", self.model, "--qwen3", *BIG_SHAPE])
        self.run(["cp", self.tokenizer / "vocab.json", self.tokenizer / "merges.txt",
                  self.tokenizer / "tokenizer_config.json", self.model])

    def quantize(self) -> None:
        digests = []
        # The second run writes over the first, so it costs no more disk.
        for attempt in (1, 2):
            report = self.out / f"quantize-{attempt}.txt"
            self.run([self.quantizer, "--bits", "8", "--in", self.model, "--out", self.q8], stdout=report)
            self.run(["sh", "-c", "sha256sum \"$1\" 2>/dev/null || shasum -a 256 \"$1\"", "sh",
                      self.q8 / "model.safetensors"], stdout=self.out / f"q8-{attempt}.sha256")
            if not self.args.dry_run:
                digests.append((self.out / f"q8-{attempt}.sha256").read_text().split()[0])
        if len(set(digests)) > 1:
            raise StepError(f"the two Q8 files differ: {digests}")
        if digests:
            self.note(f"q8 sha256 {digests[0]}, equal in two runs")
            if self.args.accel == "kvm" and digests[0] != Q8_SHA256:
                self.note(f"WARNING: q8 sha256 differs from the published run, {Q8_SHA256}")

    def native(self) -> None:
        prompts = self.out / "prompts.txt"
        if not self.args.dry_run:
            prompts.write_text("".join(" ".join(map(str, ids)) + "\n" for _, ids in PROMPTS))
        self.run([self.golden, "--root", self.q8, str(TOKENS), "--prompts", prompts,
                  "--logits", self.work / "native-logits.bin"], stdout=self.out / "native-decode.txt")

    def expected(self) -> list[int]:
        decoded = parse_decode((self.out / "native-decode.txt").read_text())
        if len(decoded) != len(PROMPTS):
            raise StepError("native-decode.txt does not hold every prompt")
        return decoded[0][1]

    def archive(self) -> None:
        stage = self.work / "stage"
        if not self.args.dry_run:
            stage.mkdir(parents=True, exist_ok=True)
            (self.work / "tmp").mkdir(exist_ok=True)
            for name in MODEL_FILES:
                target = stage / name
                if target.is_symlink() or target.exists():
                    target.unlink()
                if name == "config.json":
                    target.write_text(guest_config((self.q8 / name).read_text(), PROMPTS[0][1], self.expected()))
                else:
                    target.symlink_to(self.q8 / name)
            (self.out / "guest-config.json").write_text((stage / "config.json").read_text())
        self.run(["sh", ROOT / "bench" / "mkinitramfs.sh", self.initramfs, self.infer],
                 env={"EXTRA_DIR": str(stage), "TMPDIR": str(self.work / "tmp")})
        if self.args.dry_run:
            return
        size = self.initramfs.stat().st_size
        limit = re.search(r"initrd limit (\d+)", (self.out / "preflight" / "preflight.log").read_text())
        self.note(f"initramfs {size} bytes, limit {limit.group(1) if limit else 'unknown'}")
        if limit and size >= int(limit.group(1)):
            raise StepError("the initramfs does not fit below the limit of QEMU")

    def qemu_command(self, serial: Path) -> list:
        command = ["taskset", "-c", self.cores] if self.cores else []
        command += [self.args.qemu]
        if not self.tcg:
            command += ["-enable-kvm"]
        return command + [
            "-M", "q35", "-cpu", self.args.cpu, "-m", self.memory,
            "-kernel", self.kernel, "-initrd", self.initramfs, "-append", "console=ttyS0",
            "-display", "none", "-monitor", "none", "-no-reboot", "-serial", f"file:{serial}",
            "-device", "isa-debug-exit,iobase=0xf4,iosize=0x04",
        ]

    def boots(self) -> None:
        rows, counted, failures = [], [], []
        expected = [] if self.args.dry_run else self.expected()
        for boot in range(1, self.reps + 1):
            serial = self.out / f"boot-{boot}.serial.log"
            command = [str(part) for part in self.qemu_command(serial)]
            if self.args.dry_run:
                self.run(command)
                continue
            if self.expired():
                failures.append(f"boot {boot} and later: session deadline spent")
                break
            self.arm("boot")
            started = time.monotonic()
            status: object = 0
            # When the program started and when the weights were pinned, on the
            # clock of the host. The runtime reads every block while it loads,
            # so the large pages are filled before `ttft_ms` starts.
            seen: dict[str, float] = {}

            def watch() -> None:
                if len(seen) < 2 and serial.exists():
                    text = serial.read_text(errors="replace")
                    for marker in ("INFER root source=", "INFER pinned "):
                        if marker in text:
                            seen.setdefault(marker, time.monotonic())

            try:
                self.run(command, watch=watch)
            except StepError as error:
                found = re.search(r"status (-?\d+)$", str(error))
                status = int(found.group(1)) if found else "timeout"
            except OSError as error:
                status = "error"
                self.note(f"boot {boot}: {error}")
            row = parse_boot_log(serial.read_text(errors="replace") if serial.exists() else "")
            row.update(boot=str(boot), qemu_status=str(status),
                       wall_s=f"{time.monotonic() - started:.1f}",
                       load_s=f"{seen['INFER pinned '] - seen['INFER root source=']:.1f}"
                       if len(seen) == 2 else "")
            rows.append(row)
            write_csv(self.out / "boots.csv", BOOT_COLUMNS, rows)
            reason = boot_failure(row, expected)
            if reason:
                failures.append(f"boot {boot}: {reason}")
            else:
                counted.append(row)
            self.note(f"boot {boot}: {reason or 'counted'} load_s={row['load_s']} "
                      f"ttft_ms={row['ttft_ms']} tok_per_s={row['tok_per_s']}")
        if self.args.dry_run:
            return
        suffix = "-emulator-not-a-speed" if self.tcg else ""
        write_csv(self.out / f"summary{suffix}.csv", ["measure", "boots", "median", "min", "max"],
                  summarize(counted))
        if failures:
            raise StepError("; ".join(failures))

    def agent_archive(self) -> None:
        """The agent, the Q8 files with their merges and the endpoints."""
        stage = self.work / "agent-stage"
        if not self.args.dry_run:
            stage.mkdir(parents=True, exist_ok=True)
            (self.work / "tmp").mkdir(exist_ok=True)
            for name in [*MODEL_FILES, "merges.txt"]:
                target = stage / name
                if target.is_symlink() or target.exists():
                    target.unlink()
                target.symlink_to(self.q8 / name)
            (stage / "net.conf").write_text(AGENT_NET_CONF)
        self.run(["sh", ROOT / "bench" / "mkinitramfs.sh", self.agent_initramfs, self.agent],
                 env={"EXTRA_DIR": str(stage), "TMPDIR": str(self.work / "tmp")})

    def agent_runs(self) -> None:
        """The agent on Rabbit and on mainline, with the same archive."""
        ports = ",".join(map(str, AGENT_PORTS))
        for number in range(1, (1 if self.tcg else AGENT_RUNS) + 1):
            command = ["taskset", "-c", self.cores] if self.cores else []
            out = self.out / f"agent-{number}"
            command = [*command, "python3", ROOT / "bench" / "run.py", "--no-build",
                       "--rabbit", self.kernel, "--mainline", self.mainline,
                       "--mainline-variant", "nomitig=mitigations=off",
                       "--only", "agent-net", "--agent-net-initrd", self.agent_initramfs,
                       "--net-ports", ports, "--memory", self.memory,
                       "--accel", self.args.accel, "--cpu", self.args.cpu,
                       "--qemu", self.args.qemu,
                       "--timeout", "3600" if self.tcg else "900", "--out", out]
            try:
                self.run(command)
            finally:
                drop_hostname(out / "summary.json")

    def venv(self) -> None:
        self.run(["python3", "-m", "venv", self.work / "venv"])
        self.run([self.python, "-m", "pip", "install", TORCH, "--index-url", TORCH_INDEX])
        self.run([self.python, "-m", "pip", "install", TRANSFORMERS])
        self.run([self.python, "-m", "pip", "freeze"], stdout=self.out / "pip-freeze.txt")

    def reference(self) -> None:
        self.run([self.python, ROOT / "bench" / "kvm" / "qwen3.py", "torch-compare",
                  "--model-dir", self.model, "--decode", self.out / "native-decode.txt",
                  "--logits", self.work / "native-logits.bin", "--out", self.out / "torch.json"],
                 env={"HF_HUB_OFFLINE": "1"})

    def probe(self) -> None:
        outcomes = []
        for quant in ("0", "8"):
            report = self.out / f"probe-q{quant}.json"
            try:
                self.run([self.python, ROOT / "bench" / "reference" / "agent_probe.py",
                          "--model-dir", self.model, "--quant", quant, "--out", report],
                         env={"HF_HUB_OFFLINE": "1"}, stdout=self.out / f"probe-q{quant}.txt")
            except StepError:
                # The probe exits with 1 when the model does not reach `done`,
                # which is a result as long as it wrote its report.
                if not report.exists():
                    raise
            if not self.args.dry_run:
                runs = json.loads(report.read_text())["runs"]
                outcomes.append(f"quant {quant}: {', '.join(run['outcome'] for run in runs)}")
        if outcomes:
            self.note("; ".join(outcomes))

    def note(self, text: str) -> None:
        print(f"qwen3: {text}", flush=True)
        with self.log.open("a") as log:
            log.write(text + "\n")

    def steps(self) -> list[tuple[str, str, object, list[str]]]:
        """(name, time box, work, the steps it needs)."""
        steps = [
            ("preflight", "preflight", self.preflight, []),
            ("hostinfo", "hostinfo", self.hostinfo, []),
            ("model", "model", self.fetch, ["preflight"]),
            ("quantize", "quantize", self.quantize, ["model"]),
            ("native", "native", self.native, ["quantize"]),
            ("initramfs", "initramfs", self.archive, ["native"]),
            ("boots", "boot", self.boots, ["initramfs"]),
        ]
        # Both images have to be there: a bundle without them has no agent run.
        if self.agent.is_file() and not self.mainline.is_file():
            print(f"qwen3: the agent runs are left out, there is no reference image at {self.mainline}")
        if self.agent.is_file() and self.mainline.is_file():
            steps.append(("agent-archive", "agent-archive", self.agent_archive, ["quantize"]))
            steps.append(("agent", "agent", self.agent_runs, ["agent-archive"]))
        if not self.tcg:
            steps.append(("venv", "venv", self.venv, ["preflight"]))
        # The rehearsal installs and downloads nothing, so it runs the two
        # PyTorch steps only with an environment that is given to it.
        if not self.tcg or self.args.torch_python:
            needs = [] if self.tcg else ["venv"]
            steps.append(("torch", "torch", self.reference, ["native", *needs]))
        if not self.tcg:
            steps.append(("probe", "probe", self.probe, ["model", "venv"]))
        return steps

    def main(self) -> int:
        dry = self.args.dry_run
        print(f"qwen3: accel={self.args.accel} memory={self.memory} boots={self.reps} "
              f"budget={self.args.max_minutes}min "
              f"out={self.out} work={self.work}{' (dry run)' if dry else ''}")
        if not dry:
            (self.out / "logs").mkdir(parents=True)
            self.work.mkdir(parents=True, exist_ok=True)
        self.session_deadline = time.monotonic() + 60 * self.args.max_minutes
        status: dict[str, str] = {}
        rows: list[dict[str, str]] = []
        try:
            for name, box, work, needs in self.steps():
                missing = [need for need in needs if status.get(need) != "ok"]
                at_most = min(self.box(box), max(0.0, self.session_deadline - time.monotonic()))
                print(f"qwen3: step {name}, at most {math.ceil(at_most / 60)} min"
                      f"{' per boot' if name == 'boots' else ''}", flush=True)
                started = time.monotonic()
                detail = ""
                if dry:
                    work()
                    status[name] = "ok"
                    continue
                self.log = self.out / "logs" / f"{name}.log"
                status[name] = "interrupted"
                try:
                    if self.expired():
                        status[name], detail = "skipped", "session deadline spent"
                    elif missing:
                        status[name], detail = "skipped", f"needs {', '.join(missing)}"
                    else:
                        self.arm(box)
                        work()
                        status[name] = "ok"
                except (StepError, OSError, ValueError) as error:
                    status[name], detail = "failed", str(error)
                finally:
                    rows.append({"step": name, "status": status[name],
                                 "seconds": f"{time.monotonic() - started:.0f}", "detail": detail})
                    write_csv(self.out / "steps.csv", ["step", "status", "seconds", "detail"], rows)
                    print(f"qwen3: step {name} {status[name]} {detail}".rstrip(), flush=True)
        finally:
            if not dry:
                scrub(self.out)
                archive = Path(f"{self.out}.tar.gz")
                with tarfile.open(archive, "w:gz") as tar:
                    tar.add(self.out, arcname=self.out.name, filter=anonymous)
                print(f"qwen3: results packed in {archive}, copy it to your machine with scp")
                if not self.tcg:
                    print("REMINDER: nothing is powered off. Copy the results, then delete the server"
                          " in the provider panel and check that it is gone.")
        if self.tcg:
            print("qwen3: TCG is the emulator: this run proves the machinery and is no speed")
        return 0 if all(value == "ok" for value in status.values()) else 1


def scrub(directory: Path) -> None:
    """Replace the home directory, which names the login, in the files of `directory`."""
    homes = {str(Path.home()), str(Path.home().resolve())} - {"/"}
    for path in directory.rglob("*"):
        # The sparse file of the preflight stays at 3 GiB when it is interrupted.
        if not path.is_file() or path.name == "initrd-probe":
            continue
        data = clean = path.read_bytes()
        for home in sorted(homes, key=len, reverse=True):
            clean = re.sub(re.escape(os.fsencode(home)) + rb"(?![\w.-])", b"~", clean)
        if clean != data:
            path.write_bytes(clean)


def drop_hostname(path: Path) -> None:
    """Take the name of the host out of a summary of the rig."""
    if not path.is_file():
        return
    summary = json.loads(path.read_text(), object_hook=lambda entry: {
        key: value for key, value in entry.items() if key != "hostname"})
    path.write_text(json.dumps(summary, indent=2) + "\n")


def anonymous(member: tarfile.TarInfo) -> tarfile.TarInfo:
    """A tar header without the login and the group that own the file."""
    member.uid = member.gid = 0
    member.uname = member.gname = ""
    return member


def write_csv(path: Path, columns: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--accel", choices=("kvm", "tcg"), default="kvm")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-minutes", type=int, default=150, help="deadline of the whole session")
    parser.add_argument("--out", default="", help="directory of the results")
    parser.add_argument("--work", default="", help="directory of the model and the archives")
    parser.add_argument("--reps", type=int, default=0, help="boots, 5 under kvm and 1 under tcg")
    parser.add_argument("--memory", default="", help="guest memory, 6G under kvm and 3G under tcg")
    parser.add_argument("--cores", default=None, help="taskset list, 2,3 under kvm")
    parser.add_argument("--cpu", default="Skylake-Client")
    parser.add_argument("--qemu", default=os.environ.get("QEMU", "qemu-system-x86_64"))
    for name in ("kernel", "infer", "quantize", "golden", "gen", "agent", "mainline"):
        parser.add_argument(f"--{name}", default="", help="path of the program or the image")
    parser.add_argument("--dummy", default="", help="rehearsal: a synthetic checkpoint already written")
    parser.add_argument("--tokenizer-dir", default="")
    parser.add_argument("--torch-python", default="", help="rehearsal: Python with torch")
    args = parser.parse_args(argv)
    if args.cpu.split(",")[0] == "host":
        parser.error("--cpu host is refused: it changes between machines")
    if args.accel == "kvm" and (args.dummy or args.torch_python):
        parser.error("--dummy and --torch-python belong to the rehearsal")
    if args.accel == "tcg" and args.memory not in ("", "1G", "2G", "3G"):
        parser.error("the rehearsal takes at most --memory 3G")
    return args


def main(argv: list[str]) -> int:
    if argv[:1] == ["torch-compare"]:
        parser = argparse.ArgumentParser()
        for name in ("model-dir", "decode", "logits", "out"):
            parser.add_argument(f"--{name}", required=True)
        return torch_compare(parser.parse_args(argv[1:]))

    def interrupted(number, _frame):
        raise KeyboardInterrupt(number)

    signal.signal(signal.SIGTERM, interrupted)
    # nohup ignores SIGHUP so a dropped connection does not end the session.
    if signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:
        signal.signal(signal.SIGHUP, interrupted)
    try:
        return Session(parse_args(argv)).main()
    except KeyboardInterrupt:
        print("qwen3: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
