#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Host tests of bench/models.py, with small model folders it makes itself.

Run with `python3 -I bench/test_models.py`. Nothing is downloaded from the net.
"""

from __future__ import annotations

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


if __name__ == "__main__":
    unittest.main()
