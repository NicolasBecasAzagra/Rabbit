#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Tests of bench/kvm/qwen3.py, without a model, a guest or PyTorch.

Run with `python3 -m unittest discover -s bench/kvm`.
"""

from __future__ import annotations

import array
import contextlib
import csv
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import qwen3

sys.path.insert(0, str(qwen3.ROOT / "bench" / "reference"))

import agent_probe  # noqa: E402

LOG = """\
INFER pinned bytes=1186410496 ms=10.642 large_blocks=564
INFER tokens 7 8 9
INFER ttft_ms 1234.500
INFER tok_per_s 2.500
INFER golden expected=7 8 9 actual=7 8 9 match=true
INFER OK
[user] large pages mapped: 566
[user] file page faults: 600 (564 large pages)
[user] resident bytes: 2400 (anonymous 100, copied file blocks 1100, archive pages 1200)
[user] free memory: 5000 bytes
""".replace("\n", "\r\n")


def boot(**changes: str) -> dict[str, str]:
    row = qwen3.parse_boot_log(LOG)
    row.update(qemu_status="33", **changes)
    return row


class BootLog(unittest.TestCase):
    def test_every_column_of_the_log_is_read(self) -> None:
        row = boot(boot="1", wall_s="3", load_s="2")
        self.assertEqual(set(row), set(qwen3.BOOT_COLUMNS))
        self.assertTrue(all(row.values()), row)
        self.assertEqual(row["large_blocks"], "564")
        self.assertEqual(row["file_large_pages"], "564")
        self.assertEqual(row["resident_archive_pages"], "1200")

    def test_a_log_that_stops_early_leaves_the_columns_empty(self) -> None:
        row = qwen3.parse_boot_log("INFER model=/model.safetensors\n")
        self.assertEqual((row["ok"], row["tok_per_s"], row["resident_bytes"]), ("false", "", ""))

    def test_a_boot_counts_only_with_the_native_tokens_and_large_blocks(self) -> None:
        self.assertEqual(qwen3.boot_failure(boot(), [7, 8, 9]), "")
        self.assertIn("tokens differ", qwen3.boot_failure(boot(), [7, 8, 1]))
        self.assertIn("large block", qwen3.boot_failure(boot(large_blocks="0"), [7, 8, 9]))
        row = boot()
        row["qemu_status"] = "timeout"
        self.assertIn("timeout", qwen3.boot_failure(row, [7, 8, 9]))

    def test_the_summary_is_the_median_and_the_range(self) -> None:
        rows = [boot(tok_per_s=value) for value in ("1.0", "9.0", "2.0")]
        speed = [r for r in qwen3.summarize(rows) if r["measure"] == "tok_per_s"][0]
        self.assertEqual((speed["boots"], speed["median"], speed["min"], speed["max"]),
                         ("3", "2.000", "1.000", "9.000"))


class Comparison(unittest.TestCase):
    def test_equal_logits_agree_with_no_difference(self) -> None:
        row = qwen3.compare_row([1.0, 3.0, 2.0], [1.0, 3.0, 2.0], 1)
        self.assertTrue(row["agree"])
        self.assertEqual((row["reference_rank"], row["max_abs_diff"]), (0, 0.0))
        self.assertAlmostEqual(row["cosine"], 1.0)
        self.assertAlmostEqual(row["kl"], 0.0)

    def test_another_first_choice_is_reported_with_its_rank(self) -> None:
        row = qwen3.compare_row([5.0, 3.0, 2.0], [1.0, 3.0, 2.0], 0)
        self.assertFalse(row["agree"])
        self.assertEqual((row["reference_top1"], row["reference_rank"], row["max_abs_diff"]), (1, 2, 4.0))
        self.assertGreater(row["kl"], 0.0)

    def test_the_native_decode_is_read(self) -> None:
        text = "ROOT prompt=0 prompt_ids=1,2 tokens=3,4\nROOT prompt=1 prompt_ids=5 tokens=6\n"
        self.assertEqual(qwen3.parse_decode(text), [([1, 2], [3, 4]), ([5], [6])])

    def test_the_prompts_are_those_of_the_tokenizer_fixtures(self) -> None:
        path = qwen3.ROOT / "rabbit-infer" / "tests" / "fixtures" / "qwen3_tokenizer.json"
        if not path.exists():
            self.skipTest("the bundle has no fixtures")
        cases = {case["text"]: case["ids"] for case in json.loads(path.read_text())["cases"]}
        for text, ids in qwen3.PROMPTS:
            self.assertEqual(cases[text], ids, text)

    def test_the_guest_config_keeps_the_model_and_adds_the_check(self) -> None:
        out = json.loads(qwen3.guest_config('{"hidden_size": 2048, "rope_scaling": null}', [1], [2, 3]))
        self.assertEqual(out, {"hidden_size": 2048, "rope_scaling": None,
                               "prompt_ids": [1], "expected_tokens": [2, 3]})


def fake_reference(logits: list[list[float]]) -> dict:
    """Stand-ins for torch and transformers that answer with `logits`."""
    class Row(list):
        def tolist(self):
            return list(self)

    class Rows(list):
        shape = (len(logits), len(logits[0]))

        def float(self):
            return self

    class Model:
        def eval(self):
            return self

        def __call__(self, ids):
            return types.SimpleNamespace(logits=Slicer())

        def generate(self, ids, **_):
            return Slicer()

    class Slicer:
        def __getitem__(self, key):
            if key[1].start == len(qwen3.PROMPTS[0][1]) - 1:
                return Rows(Row(row) for row in logits)
            return Row([0, 1])

    torch = types.SimpleNamespace(
        __version__="fake", float32="float32", bfloat16="bfloat16",
        no_grad=contextlib.nullcontext, tensor=lambda value: value)
    transformers = types.SimpleNamespace(
        __version__="fake",
        AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=lambda *a, **k: Model()),
        AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a: (
            lambda text: types.SimpleNamespace(input_ids=qwen3.PROMPTS[0][1]))))
    return {"torch": torch, "transformers": transformers}


class Reference(unittest.TestCase):
    def compare(self, native: list[list[float]], tokens: str) -> tuple[int, dict]:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ids = ",".join(map(str, qwen3.PROMPTS[0][1]))
            (root / "decode.txt").write_text(f"ROOT prompt=0 prompt_ids={ids} tokens={tokens}\n")
            (root / "logits.bin").write_bytes(b"".join(array.array("f", row).tobytes() for row in native))
            modules = fake_reference([[1.0, 3.0, 2.0], [3.0, 1.0, 2.0]])
            with mock.patch.dict(sys.modules, modules), contextlib.redirect_stdout(io.StringIO()):
                status = qwen3.main(["torch-compare", "--model-dir", str(root),
                                     "--decode", str(root / "decode.txt"),
                                     "--logits", str(root / "logits.bin"),
                                     "--out", str(root / "torch.json")])
            return status, json.loads((root / "torch.json").read_text())

    def test_the_native_rows_are_read_step_by_step(self) -> None:
        status, report = self.compare([[1.0, 3.0, 2.0], [3.0, 1.0, 2.0]], "1,0")
        self.assertEqual((status, report["agree"], report["steps"]), (0, 2, 2))
        self.assertEqual(report["prompts"][0]["reference_greedy"], [0, 1])

    def test_below_the_floor_the_step_fails_and_the_report_is_kept(self) -> None:
        status, report = self.compare([[3.0, 1.0, 2.0], [1.0, 3.0, 2.0]], "0,1")
        self.assertEqual((status, report["agree"]), (1, 0))


class Probe(unittest.TestCase):
    def test_a_qwen3_prompt_is_the_one_the_agent_writes(self) -> None:
        # The shape of `chat::tool_prompt` for a Qwen3 model.
        self.assertEqual(
            agent_probe.tool_prompt("s", "t", ["done"], [("assistant", "a")], True),
            "<|im_start|>system\ns\nAvailable tools: done<|im_end|>\n"
            "<|im_start|>assistant\na<|im_end|>\n<|im_start|>user\nt<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")

    def test_a_smollm2_prompt_follows_its_template(self) -> None:
        self.assertEqual(
            agent_probe.tool_prompt("s", "t", ["done"], [], False),
            "<|im_start|>system\ns\nAvailable tools: done<|im_end|>\n"
            "<|im_start|>user\nt<|im_end|>\n<|im_start|>assistant\n")


class Steps(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def session(self, *extra: str) -> qwen3.Session:
        return qwen3.Session(qwen3.parse_args(
            ["--out", str(self.root / "out"), "--work", str(self.root / "work"), *extra]))

    def quietly(self, session: qwen3.Session) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            status = session.main()
        return status, out.getvalue()

    def test_a_dry_run_writes_nothing_and_shows_the_guest_of_6g(self) -> None:
        status, text = self.quietly(self.session("--dry-run"))
        self.assertEqual(status, 0)
        self.assertEqual(list(self.root.iterdir()), [])
        self.assertIn("-enable-kvm -M q35 -cpu Skylake-Client -m 6G", text)
        for step in ("fetch-qwen3.sh", "torch==2.9.1", "agent_probe.py", "mkinitramfs.sh"):
            self.assertIn(step, text)

    def test_the_agent_runs_need_both_images(self) -> None:
        _, text = self.quietly(self.session("--dry-run"))
        self.assertNotIn("--agent-net-initrd", text)
        image = self.root / "image"
        image.write_bytes(b"x")
        _, text = self.quietly(self.session(
            "--dry-run", "--agent", str(image), "--mainline", str(image)))
        self.assertEqual(text.count("--only agent-net --agent-net-initrd"), qwen3.AGENT_RUNS)
        self.assertIn("--net-ports 43512,43513", text)
        self.assertGreater(text.index("--agent-net-initrd"), text.index("agent_probe.py"))

    def test_the_agent_archive_takes_the_merges_and_the_endpoints(self) -> None:
        session = self.session("--accel", "tcg")
        session.run = lambda *_, **__: None
        session.q8.mkdir(parents=True)
        session.agent_archive()
        stage = session.work / "agent-stage"
        self.assertTrue((stage / "merges.txt").is_symlink())
        self.assertIn("http_port=43513\n", (stage / "net.conf").read_text())

    def test_a_summary_of_the_rig_loses_the_name_of_the_host(self) -> None:
        path = self.root / "summary.json"
        path.write_text(json.dumps({"host": {"hostname": "secret", "machine": "x86_64"}}))
        qwen3.drop_hostname(path)
        self.assertEqual(json.loads(path.read_text()), {"host": {"machine": "x86_64"}})

    def test_a_rehearsal_downloads_and_installs_nothing(self) -> None:
        status, text = self.quietly(self.session("--dry-run", "--accel", "tcg"))
        self.assertEqual(status, 0)
        self.assertIn("-m 3G", text)
        self.assertIn("--qwen3", text)
        for forbidden in ("fetch-qwen3.sh", "pip", "-enable-kvm", "agent_probe.py"):
            self.assertNotIn(forbidden, text)

    def test_a_rehearsal_above_3g_and_a_host_cpu_are_refused(self) -> None:
        for arguments in (["--accel", "tcg", "--memory", "6G"], ["--cpu", "host"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                qwen3.parse_args(arguments)

    def quantized(self, digest: str, *extra: str) -> str:
        session = self.session(*extra)
        session.log = self.root / "quantize.log"
        session.out.mkdir(parents=True, exist_ok=True)

        def run(command, stdout=None, **_) -> None:
            if stdout is not None:
                stdout.write_text(f"{digest}  model.safetensors\n")

        session.run = run
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            session.quantize()
        return out.getvalue()

    def test_another_q8_file_is_reported_and_does_not_fail(self) -> None:
        self.assertNotIn("WARNING", self.quantized(qwen3.Q8_SHA256))
        self.assertIn("WARNING: q8 sha256 differs", self.quantized("0" * 64))
        self.assertNotIn("WARNING", self.quantized("0" * 64, "--accel", "tcg"))

    def test_a_failed_step_keeps_the_earlier_logs_and_skips_what_needs_it(self) -> None:
        session = self.session("--accel", "tcg")

        def first() -> None:
            session.run(["sh", "-c", "echo kept"])

        def second() -> None:
            session.run(["sh", "-c", "exit 4"])

        session.steps = lambda: [
            ("preflight", "preflight", first, []),
            ("model", "model", second, ["preflight"]),
            ("quantize", "quantize", first, ["model"]),
            ("hostinfo", "hostinfo", first, []),
        ]
        status, _ = self.quietly(session)
        self.assertEqual(status, 1)
        with (session.out / "steps.csv").open() as handle:
            got = [(row["step"], row["status"]) for row in csv.DictReader(handle)]
        self.assertEqual(got, [("preflight", "ok"), ("model", "failed"),
                               ("quantize", "skipped"), ("hostinfo", "ok")])
        self.assertIn("kept", (session.out / "logs" / "preflight.log").read_text())
        self.assertTrue(Path(f"{session.out}.tar.gz").exists())

    def test_a_step_over_its_time_box_is_stopped(self) -> None:
        session = self.session("--accel", "tcg")
        session.box = lambda name: 1
        session.steps = lambda: [
            ("preflight", "preflight", lambda: session.run(["sh", "-c", "sleep 30"]), [])]
        status, text = self.quietly(session)
        self.assertEqual(status, 1)
        self.assertIn("time box spent", text)

    def test_the_session_deadline_stops_the_step_and_skips_the_rest(self) -> None:
        session = self.session("--accel", "tcg", "--max-minutes", "1")

        def first() -> None:
            session.session_deadline = qwen3.time.monotonic() + 0.5
            session.arm("preflight")
            session.run(["sh", "-c", "echo kept; sleep 30"])

        session.steps = lambda: [
            ("preflight", "preflight", first, []),
            ("hostinfo", "hostinfo", lambda: session.run(["true"]), []),
        ]
        status, _ = self.quietly(session)
        self.assertEqual(status, 1)
        with (session.out / "steps.csv").open() as handle:
            got = [(row["step"], row["status"], row["detail"]) for row in csv.DictReader(handle)]
        self.assertEqual(got, [("preflight", "failed", "session deadline spent"),
                               ("hostinfo", "skipped", "session deadline spent")])
        self.assertIn("kept", (session.out / "logs" / "preflight.log").read_text())
        self.assertTrue(Path(f"{session.out}.tar.gz").exists())

    def test_no_boot_starts_after_the_session_deadline(self) -> None:
        session = self.session("--accel", "tcg")
        session.out.mkdir(parents=True)
        (session.out / "native-decode.txt").write_text("".join(
            f"ROOT prompt={n} prompt_ids=1 tokens=2\n" for n in range(len(qwen3.PROMPTS))))
        session.session_deadline = 0.0
        with mock.patch.object(qwen3.subprocess, "Popen") as popen:
            with self.assertRaisesRegex(qwen3.StepError, "session deadline spent"):
                session.boots()
        popen.assert_not_called()

    def test_an_interrupted_step_still_has_its_row(self) -> None:
        session = self.session("--accel", "tcg")

        def interrupt() -> None:
            raise KeyboardInterrupt

        session.steps = lambda: [("preflight", "preflight", interrupt, [])]
        with self.assertRaises(KeyboardInterrupt):
            self.quietly(session)
        with (session.out / "steps.csv").open() as handle:
            got = [(row["step"], row["status"]) for row in csv.DictReader(handle)]
        self.assertEqual(got, [("preflight", "interrupted")])
        self.assertTrue(Path(f"{session.out}.tar.gz").exists())

    def test_a_qemu_that_cannot_start_is_a_failed_boot_row(self) -> None:
        session = self.session("--accel", "tcg", "--qemu", str(self.root / "no-qemu"))
        session.out.mkdir(parents=True)
        session.log = session.out / "boots.log"
        (session.out / "native-decode.txt").write_text("".join(
            f"ROOT prompt={n} prompt_ids=1 tokens=2\n" for n in range(len(qwen3.PROMPTS))))
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(qwen3.StepError, "boot 1: QEMU status error"):
                session.boots()
        with (session.out / "boots.csv").open() as handle:
            self.assertEqual([row["qemu_status"] for row in csv.DictReader(handle)], ["error"])

    def test_the_packed_results_name_neither_the_login_nor_the_host(self) -> None:
        session = self.session("--accel", "tcg")
        home = self.root / "home" / "someone"
        session.steps = lambda: [
            ("preflight", "preflight",
             lambda: session.run(["echo", f"{home}/qwen3/x", f"{home}-else"]), [])]
        with mock.patch.object(qwen3.Path, "home", return_value=home):
            self.quietly(session)
        log = (session.out / "logs" / "preflight.log").read_text()
        self.assertIn("~/qwen3/x", log)
        self.assertNotIn(f"{home}/", log)
        self.assertIn(f"{home}-else", log)
        with tarfile.open(f"{session.out}.tar.gz") as tar:
            self.assertEqual({(m.uname, m.gname, m.uid, m.gid) for m in tar}, {("", "", 0, 0)})
        dry = self.quietly(self.session("--dry-run"))[1]
        self.assertNotIn("uname -a", dry)

    def test_one_probe_box_covers_both_quants(self) -> None:
        session = self.session()
        session.deadline = 123.0
        seen = []
        session.run = lambda *a, **k: seen.append(session.deadline)
        session.args.dry_run = True
        session.probe()
        self.assertEqual(seen, [123.0, 123.0])

    def test_the_script_passes_max_minutes_to_the_session(self) -> None:
        script = qwen3.ROOT / "bench" / "kvm" / "run-session.sh"
        for environment, budget in (({}, "150"), ({"MAX_MINUTES": "7"}, "7")):
            inherited = {k: v for k, v in os.environ.items() if k != "MAX_MINUTES"}
            done = subprocess.run(
                [str(script), "qwen3", "--dry-run", "--out", str(self.root / "out"),
                 "--work", str(self.root / "work")],
                env={**inherited, **environment}, capture_output=True, text=True, check=True)
            self.assertIn(f"budget={budget}min", done.stdout)


class Preflight(unittest.TestCase):
    def test_a_missing_cpu_and_a_missing_tool_fail_before_any_download(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            programs = {
                # A host with CPUs 0 to 2.
                "taskset": '[ "$2" != 3 ]',
                "qemu": 'echo "initrd is too large (max: 1)"',
            }
            for name, body in programs.items():
                (root / name).write_text(f"#!/bin/sh\n{body}\n")
                (root / name).chmod(0o755)
            done = subprocess.run(
                ["sh", str(qwen3.ROOT / "bench" / "kvm" / "preflight.sh"), str(root / "out")],
                env={**os.environ, "PATH": f"{root}{os.pathsep}{os.environ['PATH']}",
                     "STAGE": "qwen3", "ACCEL": "tcg", "CORES": "2,3",
                     "QEMU": str(root / "qemu"), "WORK": str(root / "work")},
                capture_output=True, text=True)
            self.assertEqual(done.returncode, 1, done.stdout)
            self.assertIn("ok: CPU 2", done.stdout)
            self.assertIn("FAIL: CPU 3 cannot be pinned", done.stdout)
            for tool in ("cpio", "mktemp", "uniq"):
                self.assertRegex(done.stdout, rf"(ok|FAIL: missing): {tool}\b")


if __name__ == "__main__":
    unittest.main()
