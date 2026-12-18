#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Host tests of bench/compare/compare.py: python3 bench/compare/test_compare.py"""

import unittest

from compare import (
    agreement, configurations, parse_log, rabbit_config, select_rows, summarize, table,
)

RABBIT = """[    0.000000] [time] TSC 3593 MHz\r
INFER prompt=10 tokens source=config
INFER load_ms 40.000
INFER pinned bytes=100 ms=20.000 large_blocks=1
INFER tokens 5 6 7
INFER ttft_ms 70.000
INFER tok_per_s 12.500
INFER OK
"""

LLAMA = """[    0.100000] tsc: Detected 3593.248 MHz processor
LLAMA prompt=10 threads=1 mode=mmap+mlock
LLAMA load_ms 100.000
LLAMA ttft_ms 25.000
LLAMA tok_per_s 30.000
LLAMA tokens 5 6 8
LLAMA OK
"""


class ParseTest(unittest.TestCase):
    def test_rabbit_prefill_leaves_the_pin_out(self):
        row = parse_log(RABBIT, "rabbit")
        self.assertEqual(row["ok"], "True")
        self.assertEqual(row["load_ms"], "60.000")
        self.assertEqual(row["first_ms"], "110.000")
        self.assertEqual(row["prefill_tps"], "200.000")
        self.assertEqual(row["tsc_mhz"], "3593")
        self.assertEqual(row["tokens"], "3")

    def test_the_issue_33_lines_are_columns(self):
        log = RABBIT.replace(
            "INFER OK\n",
            "INFER decode_steps n=63 min_ms=7.100 p50_ms=7.700 p99_ms=9.900 max_ms=12.500\n"
            "INFER copies bytes=4096 calls=3\n"
            "[user] file page faults: 70 (69 large pages)\n"
            "[user] file large pages mapped in place: 69\n"
            "INFER OK\n")
        row = parse_log(log, "rabbit")
        self.assertEqual((row["decode_p50_ms"], row["decode_p99_ms"], row["decode_max_ms"]),
                         ("7.700", "9.900", "12.500"))
        self.assertEqual(row["copy_bytes"], "4096")
        self.assertEqual((row["file_faults"], row["file_large_pages"], row["file_in_place"]),
                         ("70", "69", "69"))
        # The log of llama.cpp has none of them.
        self.assertEqual(parse_log(LLAMA, "mainline")["copy_bytes"], "")

    def test_a_row_that_skips_the_pin_still_counts_and_pays_the_faults(self):
        cold = RABBIT.replace(
            "INFER pinned bytes=100 ms=20.000 large_blocks=1\n",
            "INFER pin skipped by the config\n")
        row = parse_log(cold, "rabbit")
        self.assertEqual(row["ok"], "True")
        # No pin to move to the load: the first token is the whole 70 ms.
        self.assertEqual(row["load_ms"], "40.000")
        self.assertEqual(row["first_ms"], "110.000")
        self.assertEqual(row["prefill_tps"], "142.857")

    def test_a_run_without_the_pin_does_not_count(self):
        failed = RABBIT.replace("bytes=100 ms", "bytes=0 error=-12 ms")
        self.assertEqual(parse_log(failed, "rabbit")["ok"], "False")

    def test_llama_prefill_is_the_whole_first_token(self):
        row = parse_log(LLAMA, "mainline")
        self.assertEqual(row["first_ms"], "125.000")
        self.assertEqual(row["prefill_tps"], "400.000")
        self.assertEqual(row["tsc_mhz"], "3593.248")

    def test_llama_on_rabbit_reads_the_clock_of_rabbit_and_has_no_pin(self):
        row = parse_log("[    0.000000] [time] TSC 3593 MHz\r\n" + LLAMA, "rabbit-llama")
        self.assertEqual(row["ok"], "True")
        self.assertEqual(row["tsc_mhz"], "3593")
        self.assertEqual(row["first_ms"], "125.000")

    def test_a_log_without_ok_does_not_count(self):
        row = parse_log("INFER ERR no model\n", "rabbit")
        self.assertEqual(row["ok"], "False")
        self.assertNotIn("first_ms", row)


class SelectTest(unittest.TestCase):
    def test_extra_rows_are_added_and_only_keeps_the_names_asked_for(self):
        rows = configurations(1)
        extra = ['sweep-b32={"int8": true, "batch": 32}']
        picked = select_rows(rows, "llama-t1-mlock,sweep-b32,rabbit-i8", extra)
        # The rows keep the order of the list and the extra ones come last.
        self.assertEqual([name for name, _, _ in picked],
                         ["rabbit-i8", "llama-t1-mlock", "sweep-b32"])
        self.assertEqual(picked[-1], ("sweep-b32", "rabbit", '{"int8": true, "batch": 32}'))
        self.assertEqual(select_rows(rows, "", []), rows)

    def test_a_typo_or_a_bad_json_is_an_error(self):
        with self.assertRaises(SystemExit):
            select_rows(configurations(1), "rabbit-i8-b61", [])
        with self.assertRaises(SystemExit):
            select_rows(configurations(1), "", ["x={not json"])
        with self.assertRaises(SystemExit):
            select_rows(configurations(1), "", ["no-equals-sign"])


class TableTest(unittest.TestCase):
    def test_a_failed_run_is_counted_and_not_averaged(self):
        rows = [
            {"config": "rabbit", "ok": "True", "decode_tps": "10"},
            {"config": "rabbit", "ok": "True", "decode_tps": "14"},
            {"config": "rabbit", "ok": "False", "decode_tps": "99"},
        ]
        (entry,) = summarize(rows)
        self.assertEqual((entry["runs"], entry["counted"]), ("3", "2"))
        self.assertEqual(entry["decode_tps"], "12.00")
        self.assertIn("12.00 (10.00 to 14.00)", table([entry], "kvm"))

    def test_emulation_is_named(self):
        self.assertIn("not a speed", table([], "tcg"))

    def test_rows_and_agreement(self):
        self.assertEqual([name for name, _, _ in configurations(1)],
                         ["rabbit", "rabbit-i8", "rabbit-i8-b16", "rabbit-i8-b64-nopin",
                          "rabbit-i8-b64-4k", "rabbit-i8-b16-k42", "rabbit-i8-b16-k43",
                          "rabbit-i8-b16-k41", "rabbit-i8-b16-k32", "rabbit-i8-b16-k34",
                          "rabbit-i8-b16-p42", "rabbit-i8-b16-p43",
                          "rabbit-i8-b64-profile", "rabbit-i8-b64", "rabbit-i8-default",
                          "llama-t1-mlock", "llama-t1-default", "rabbit-llama-t1-mlock",
                          "rabbit-llama-t1-default"])
        self.assertEqual([name for name, _, _ in configurations(4)],
                         ["rabbit", "rabbit-t4", "rabbit-i8", "rabbit-i8-b16",
                          "rabbit-i8-b64-nopin", "rabbit-i8-b64-4k", "rabbit-i8-b16-k42",
                          "rabbit-i8-b16-k43", "rabbit-i8-b16-k41", "rabbit-i8-b16-k32",
                          "rabbit-i8-b16-k34", "rabbit-i8-b16-p42", "rabbit-i8-b16-p43",
                          "rabbit-i8-b64-profile", "rabbit-i8-b16-t4", "rabbit-i8-b64", "rabbit-i8-default", "rabbit-i8-b64-t4",
                          "llama-t1-mlock", "llama-t4-mlock",
                          "llama-t4-default", "rabbit-llama-t1-mlock",
                          "rabbit-llama-t4-mlock", "rabbit-llama-t4-default"])
        self.assertEqual(rabbit_config([1], 2, ""), '{"prompt_ids": [1], "new_tokens": 2}')
        self.assertIn('"threads": 4', rabbit_config([1], 2, '{"threads": 4}'))
        self.assertIn('"int8": true', rabbit_config([1], 2, '{"int8": true}'))
        for name, kernel, extra in configurations(1):
            if name in ("rabbit-i8-b64-nopin", "rabbit-i8-b64-4k"):
                self.assertEqual(kernel, "rabbit")
                self.assertIn('"pin": false' if name.endswith("nopin") else '"huge": false',
                              rabbit_config([1], 2, extra))
        self.assertEqual(agreement("1 2 3", "1 2 4"), 2)


if __name__ == "__main__":
    unittest.main()
