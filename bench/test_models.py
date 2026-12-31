#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Host tests of bench/models.py, with small model folders it makes itself.

Run with `python3 -I bench/test_models.py`. Nothing is downloaded from the net.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import pathlib
import struct
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import models  # noqa: E402

SIZES = {"F32": 4, "BF16": 2, "F16": 2, "I64": 8}


def config(**changes):
    value = {
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "hidden_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2,
        "num_key_value_heads": 1, "intermediate_size": 64, "vocab_size": 4,
        "rms_norm_eps": 1e-05, "rope_theta": 10000, "rope_scaling": None,
        "attention_bias": False, "tie_word_embeddings": True, "eos_token_id": 3,
    }
    value.update(changes)
    return {key: item for key, item in value.items() if item != "absent"}


def qwen3_config(**changes):
    return config(**{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "head_dim": 32,
                     "vocab_size": 8, **changes})


def shapes(qwen3=False, vocab=4):
    found = {"model.embed_tokens.weight": [vocab, 64], "model.norm.weight": [64]}
    layer = {"self_attn.q_proj": [64, 64], "self_attn.k_proj": [32, 64], "self_attn.v_proj": [32, 64],
             "self_attn.o_proj": [64, 64], "mlp.gate_proj": [64, 64], "mlp.up_proj": [64, 64],
             "mlp.down_proj": [64, 64], "input_layernorm": [64], "post_attention_layernorm": [64]}
    if qwen3:
        layer.update({"self_attn.q_norm": [32], "self_attn.k_norm": [32]})
    found.update({f"model.layers.0.{name}.weight": shape for name, shape in layer.items()})
    return found


def safetensors(tensors, dtype="BF16"):
    header, size = {}, 0
    for name, shape in tensors.items():
        kind = dtype.get(name, "BF16") if isinstance(dtype, dict) else dtype
        end = size + SIZES[kind] * (shape[0] * (shape[1] if len(shape) == 2 else 1))
        header[name] = {"dtype": kind, "shape": shape, "data_offsets": [size, end]}
        size = end
    text = json.dumps(header).encode()
    return struct.pack("<Q", len(text)) + text + bytes(size)


def folder(root, name, qwen3=False, settings=None, files=None):
    """A model folder. `files` replaces a file, or removes it with `None`."""
    path = pathlib.Path(root) / name
    path.mkdir(parents=True)
    content = {
        "config.json": json.dumps(settings or (qwen3_config() if qwen3 else config())),
        "vocab.json": json.dumps({"a": 0, "b": 1, "c": 2, "d": 3}),
        "merges.txt": "#version: 0.2\na b\n",
        "model.safetensors": safetensors(shapes(qwen3, 8 if qwen3 else 4)),
    }
    if qwen3:
        markers = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]
        content["tokenizer_config.json"] = json.dumps(
            {"added_tokens_decoder": {str(4 + at): {"content": text} for at, text in enumerate(markers)}})
    content.update(files or {})
    for file, data in content.items():
        if data is not None:
            (path / file).write_bytes(data if isinstance(data, bytes) else data.encode())
    return path


class Case(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = pathlib.Path(temporary.name).resolve()

    def patch(self, name, value):
        patcher = mock.patch.object(models, name, value)
        patcher.start()
        self.addCleanup(patcher.stop)


class Staging(Case):
    def setUp(self):
        super().setUp()
        self.patch("CACHE", self.root / "cache")
        self.sources = []

        def quantize(source, output):
            self.sources.append(source)
            output.mkdir(parents=True, exist_ok=True)
            (output / "model.safetensors").write_bytes((source / "model.safetensors").read_bytes())

        self.patch("quantize", quantize)

    def stage(self, *items):
        output = self.root / f"out{len(list(self.root.glob('out*')))}"
        models.stage(output, [str(item) for item in items])
        return output / "models"

    def test_two_folders_of_one_name_do_not_share_weights(self):
        first = folder(self.root / "a", "mine")
        second = folder(self.root / "b", "mine", files={"model.safetensors": safetensors(shapes(), "F32")})
        # The second is older than what the first left in the cache.
        for file in second.iterdir():
            os.utime(file, (1, 1))
        self.stage(first)
        staged = self.stage(second) / "mine" / "model.safetensors"
        self.assertEqual(staged.read_bytes(), (second / "model.safetensors").read_bytes())

    def test_the_weights_are_made_again_only_when_a_file_changes(self):
        source = folder(self.root, "mine")
        self.stage(source)
        self.stage(source)
        self.assertEqual(len(self.sources), 1)
        os.utime(source / "model.safetensors", (1, 1))
        self.stage(source)
        self.assertEqual(len(self.sources), 2)

    def test_generation_config_is_staged(self):
        source = folder(self.root, "mine", files={"generation_config.json": '{"eos_token_id": [3, 2]}'})
        staged = self.stage(source) / "mine"
        self.assertEqual((staged / "generation_config.json").read_text(), '{"eos_token_id": [3, 2]}')
        self.assertIs(json.loads((staged / "config.json").read_text())["int8"], True)


class Download(Case):
    DATA = bytes(range(256)) * 64

    def setUp(self):
        super().setUp()
        (self.root / "served").write_bytes(self.DATA)
        self.url = (self.root / "served").as_uri()
        self.partial = self.root / "file.partial"
        self.expected = {"size": len(self.DATA), "sha256": hashlib.sha256(self.DATA).hexdigest()}

    def download(self):
        with contextlib.redirect_stdout(io.StringIO()):
            models.download(self.url, self.partial, self.expected, "m/file")
        self.assertEqual(self.partial.read_bytes(), self.DATA)

    def test_from_nothing(self):
        self.download()

    def test_resumes_a_partial_file(self):
        self.partial.write_bytes(self.DATA[:1000])
        real = models.subprocess.run
        with mock.patch.object(models.subprocess, "run", side_effect=real) as run:
            self.download()
        self.assertEqual(run.call_count, 1)
        self.assertIn("--continue-at", run.call_args.args[0])
        self.assertNotIn("--silent", run.call_args.args[0])

    def test_keeps_a_complete_partial_file_without_asking_again(self):
        self.partial.write_bytes(self.DATA)
        with mock.patch.object(models.subprocess, "run", side_effect=AssertionError):
            self.download()

    def test_starts_over_on_a_corrupt_partial_file(self):
        for corrupt in (bytes(1000), bytes(len(self.DATA)), bytes(len(self.DATA) + 7)):
            self.partial.write_bytes(corrupt)
            self.download()

    def test_refuses_a_file_that_is_not_the_pinned_one(self):
        self.expected["sha256"] = "0" * 64
        with self.assertRaises(SystemExit) as caught:
            self.download()
        self.assertIn("not the file that was pinned", str(caught.exception))
        self.assertFalse(self.partial.exists())

    def test_keeps_what_arrived_when_the_transfer_stops(self):
        self.partial.write_bytes(self.DATA[:1000])
        self.url = (self.root / "gone").as_uri()
        with self.assertRaises(SystemExit) as caught:
            self.download()
        self.assertIn("run it again", str(caught.exception))
        self.assertEqual(self.partial.read_bytes(), self.DATA[:1000])


if __name__ == "__main__":
    unittest.main()
