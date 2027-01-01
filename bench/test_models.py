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


def byte_tokens():
    """The 256 characters of the byte level alphabet, as GPT-2 writes them."""
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    other = [byte for byte in range(256) if byte not in printable]
    return [chr(byte) if byte in printable else chr(256 + other.index(byte)) for byte in range(256)]


def vocabulary(tokens=None, markers=("<|im_start|>", "<|im_end|>")):
    every = [*(tokens or byte_tokens()), *markers]
    return json.dumps({token: at for at, token in enumerate(every)})


def config(**changes):
    value = {
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "hidden_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2,
        "num_key_value_heads": 1, "intermediate_size": 64, "vocab_size": 258,
        "rms_norm_eps": 1e-05, "rope_theta": 10000, "rope_scaling": None,
        "attention_bias": False, "tie_word_embeddings": True, "eos_token_id": 3,
    }
    value.update(changes)
    return {key: item for key, item in value.items() if item != "absent"}


def qwen3_config(**changes):
    return config(**{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "head_dim": 32,
                     "vocab_size": 260, **changes})


def shapes(qwen3=False, vocab=258):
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
        "vocab.json": vocabulary(markers=()) if qwen3 else vocabulary(),
        "merges.txt": "#version: 0.2\na b\n",
        "model.safetensors": safetensors(shapes(qwen3, 260 if qwen3 else 258)),
    }
    if qwen3:
        markers = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]
        content["tokenizer_config.json"] = json.dumps(
            {"added_tokens_decoder": {str(256 + at): {"content": text} for at, text in enumerate(markers)}})
    content.update(files or {})
    for file, data in content.items():
        if data is not None:
            (path / file).write_bytes(data if isinstance(data, bytes) else data.encode())
    return path


def gguf(tensors=(("token_embd.weight", 8),), **changes):
    """A GGUF file of metadata and a tensor directory. A key changed to None is left out."""
    def string(value):
        return struct.pack("<Q", len(value.encode())) + value.encode()

    def value(item):
        if isinstance(item, bool):
            return struct.pack("<I?", 7, item)
        if isinstance(item, int):
            return struct.pack("<II", 4, item)
        if isinstance(item, str):
            return struct.pack("<I", 8) + string(item)
        if isinstance(item, bytes):
            return struct.pack("<IIQ", 9, 5, len(item) // 4) + item
        return struct.pack("<IIQ", 9, 8, len(item)) + b"".join(map(string, item))

    found = {"general.architecture": "llama", "tokenizer.ggml.model": "gpt2",
             "tokenizer.ggml.pre": "smollm",
             "tokenizer.ggml.tokens": ["a", "<|im_start|>", "<|im_end|>"],
             "tokenizer.ggml.token_type": bytes(12), "tokenizer.ggml.merges": ["a a"],
             "tokenizer.chat_template": "<|im_start|><|im_end|>"}
    found.update({key.replace("__", "."): item for key, item in changes.items()})
    found = {key: item for key, item in found.items() if item is not None}
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(found))
    out += b"".join(string(key) + value(item) for key, item in found.items())
    for name, kind in tensors:
        out += string(name) + struct.pack("<IQIQ", 1, 32, kind, 0)
    return out


class Case(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = pathlib.Path(temporary.name).resolve()

    def patch(self, name, value):
        patcher = mock.patch.object(models, name, value)
        patcher.start()
        self.addCleanup(patcher.stop)


class Preflight(Case):
    def refused(self, why, **arguments):
        self.count = getattr(self, "count", 0) + 1
        path = folder(self.root, f"m{self.count}", **arguments)
        with self.assertRaises(SystemExit) as caught:
            models.preflight(path)
        message = str(caught.exception)
        self.assertTrue(message.startswith("models: "), message)
        self.assertNotIn("\n", message)
        self.assertIn(why, message)

    def test_good_folders_pass(self):
        models.preflight(folder(self.root, "llama"))
        models.preflight(folder(self.root, "qwen3", qwen3=True))
        for dtype in ("F32", "F16"):
            models.preflight(folder(self.root, dtype, files={"model.safetensors": safetensors(shapes(), dtype)}))

    def test_missing_files(self):
        for file in ("config.json", "vocab.json", "merges.txt", "model.safetensors"):
            self.refused(file, files={file: None})
        self.refused("tokenizer_config.json", qwen3=True, files={"tokenizer_config.json": None})

    def test_files_that_do_not_parse(self):
        self.refused("config.json", files={"config.json": "{"})
        self.refused("config.json", files={"config.json": "[]"})
        self.refused("vocab.json", files={"vocab.json": b"\xff"})
        self.refused("merges.txt", files={"merges.txt": "abc\n"})
        self.refused("model.safetensors", files={"model.safetensors": b"abc"})

    def test_a_truncated_checkpoint(self):
        self.refused("truncated", files={"model.safetensors": safetensors(shapes())[:-1]})

    def test_architectures(self):
        self.refused("mistral", settings=config(model_type="mistral"))
        self.refused("MistralForCausalLM", settings=config(architectures=["MistralForCausalLM"]))
        self.refused("model_type", settings=config(model_type="absent", architectures="absent"))
        self.refused("disagree", settings=config(model_type="qwen3"))

    def test_a_qwen2_needs_the_biases_of_its_projections(self):
        settings = config(architectures=["Qwen2ForCausalLM"], model_type="qwen2", vocab_size=260,
                          attention_bias="absent")
        tensors = shapes(vocab=260)
        biases = {f"model.layers.0.self_attn.{part}_proj.bias": [width]
                  for part, width in (("q", 64), ("k", 32), ("v", 32))}
        markers = {str(256 + at): {"content": text} for at, text in enumerate(["<|im_start|>", "<|im_end|>"])}
        files = {"vocab.json": vocabulary(markers=()),
                 "tokenizer_config.json": json.dumps({"added_tokens_decoder": markers})}
        models.preflight(folder(self.root, "qwen2", settings=settings,
                                files={**files, "model.safetensors": safetensors({**tensors, **biases})}))
        self.refused("self_attn.q_proj.bias", settings=settings,
                     files={**files, "model.safetensors": safetensors(tensors)})
        self.refused("bias weights are not supported",
                     files={"model.safetensors": safetensors({**shapes(), **biases})})

    def test_settings_the_runtime_does_not_implement(self):
        for why, changes in (
            ("rope_scaling", {"rope_scaling": {"rope_type": "llama3", "factor": 8}}),
            ("rope", {"rope_parameters": {"rope_type": "yarn", "rope_theta": 10000}}),
            ("attention_bias", {"attention_bias": True}),
            ("mlp_bias", {"mlp_bias": True}),
            ("hidden_act", {"hidden_act": "gelu"}),
            ("head_dim", {"head_dim": 16}),
            ("rope_theta", {"rope_theta": "absent"}),
            ("num_key_value_heads", {"num_key_value_heads": "absent"}),
            ("eos_token_id", {"eos_token_id": "absent"}),
            ("eos_token_id", {"eos_token_id": [1, 258]}),
        ):
            self.refused(why, settings=config(**changes))
        self.refused("use_sliding_window", qwen3=True, settings=qwen3_config(use_sliding_window=True))

    def test_a_rope_scaling_that_changes_nothing(self):
        for at, scaling in enumerate(({"rope_type": "default"}, {"type": "default", "factor": 1.0})):
            models.preflight(folder(self.root, f"plain{at}", settings=config(rope_scaling=scaling)))
        for scaling in ({}, {"factor": 1}, {"rope_type": "default", "factor": 2},
                        {"rope_type": "default", "type": "yarn"}, "default"):
            self.refused("rope_scaling", settings=config(rope_scaling=scaling))

    def test_null_where_the_runtime_wants_a_value(self):
        self.refused("tie_word_embeddings", settings=config(tie_word_embeddings=None))
        self.refused("rope_interleaved", settings=config(rope_interleaved=None))
        self.refused("rope_theta", settings=config(
            rope_theta=None, rope_parameters={"rope_type": "default", "rope_theta": 10000}))
        models.preflight(folder(self.root, "absent", settings=config(tie_word_embeddings="absent")))

    def test_a_vocabulary_that_is_not_byte_level(self):
        tokens = byte_tokens()
        # A SentencePiece vocabulary writes the space its own way.
        tokens[tokens.index("\u0120")] = "\u2581"
        self.refused("byte-level", files={"vocab.json": vocabulary(tokens)})

    def test_a_llama_without_the_chat_markers_is_refused(self):
        self.refused("<|im_start|>", files={"vocab.json": vocabulary(markers=("a0", "a1"))})

    def test_bytes_that_no_text_holds_may_be_missing(self):
        # SmolLM2 has no token for some control bytes, nor for 0xc0 or 0xff.
        tokens = byte_tokens()
        for byte in (0x04, 0xc0, 0xc1, 0xf1, 0xff):
            tokens[byte] = f"<unused{byte}>"
        models.preflight(folder(self.root, "gaps", files={"vocab.json": vocabulary(tokens)}))

    def test_a_repeated_merge(self):
        self.refused("repeats", files={"merges.txt": "#version: 0.2\na b\nc d\na b\r\n"})

    def test_eos_as_a_list_and_nested_rope(self):
        settings = config(eos_token_id=[2, 3], rope_theta="absent",
                          rope_parameters={"rope_type": "default", "rope_theta": 10000.0})
        models.preflight(folder(self.root, "list", settings=settings))

    def test_weights(self):
        self.refused("I64", files={"model.safetensors": safetensors(shapes(), "I64")})
        missing = shapes()
        del missing["model.layers.0.mlp.up_proj.weight"]
        self.refused("up_proj", files={"model.safetensors": safetensors(missing)})
        self.refused("num_hidden_layers", settings=config(num_hidden_layers=2))
        self.refused("shape", settings=config(intermediate_size=96))
        biased = {**shapes(), "model.layers.0.self_attn.q_proj.bias": [64]}
        self.refused("bias", files={"model.safetensors": safetensors(biased)})
        self.refused("lm_head", settings=config(tie_word_embeddings=False))

    def test_a_vocabulary_that_does_not_cover_the_model(self):
        self.refused("vocab", files={"vocab.json": json.dumps({"a": 0, "b": 1})})
        self.refused("out of range", qwen3=True, settings=qwen3_config(vocab_size=259))
        self.refused("<think>", qwen3=True, files={"tokenizer_config.json": json.dumps(
            {"added_tokens_decoder": {"256": {"content": "<|im_start|>"}, "257": {"content": "<|im_end|>"}}})})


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

    def test_two_models_of_one_name_are_refused_before_any_work(self):
        first, second = folder(self.root / "a", "mine"), folder(self.root / "b", "Mine")
        with self.assertRaises(SystemExit) as caught:
            self.stage(first, second)
        self.assertIn("two models are named 'mine'", str(caught.exception))
        self.assertEqual(self.sources, [])

    def test_a_bad_second_folder_is_refused_before_any_work(self):
        with self.assertRaises(SystemExit):
            self.stage(folder(self.root, "good"), folder(self.root, "bad", files={"merges.txt": None}))
        self.assertEqual(self.sources, [])

    def test_a_path_that_make_or_a_shell_would_read_is_refused(self):
        for at, odd in enumerate(("a$(x)", "a`x`", 'a"x', "a\\x")):
            source = folder(self.root / f"p{at}" / odd, "mine")
            with self.assertRaises(SystemExit) as caught:
                self.stage(source)
            self.assertIn("path", str(caught.exception))
        self.assertEqual(self.sources, [])

    def test_a_new_converter_format_makes_the_weights_again(self):
        source = folder(self.root, "mine")
        self.stage(source)
        self.patch("FORMAT", "other")
        self.stage(source)
        self.assertEqual(len(self.sources), 2)

    def test_a_path_cut_at_a_space_says_so(self):
        with self.assertRaises(SystemExit) as caught:
            self.stage(self.root / "My")
        self.assertIn("space", str(caught.exception))

    def test_generation_config_is_staged(self):
        source = folder(self.root, "mine", files={"generation_config.json": '{"eos_token_id": [3, 2]}'})
        staged = self.stage(source) / "mine"
        self.assertEqual((staged / "generation_config.json").read_text(), '{"eos_token_id": [3, 2]}')
        self.assertIs(json.loads((staged / "config.json").read_text())["int8"], True)


class Gguf(Case):
    def file(self, data, name="Tiny-Q8_0.gguf"):
        path = pathlib.Path(self.root) / name
        path.write_bytes(data)
        return path

    def test_a_file_is_a_model_named_after_it(self):
        path = self.file(gguf(general__architecture="llama"))
        output = pathlib.Path(self.root) / "out"
        models.stage(output, [str(path)])
        staged = output / "models" / "tiny-q8_0"
        self.assertEqual((staged / "model.gguf").read_bytes(), path.read_bytes())
        self.assertEqual(json.loads((staged / "config.json").read_text()), {"int8": True})
        self.assertEqual((output / "models" / "default").read_text(), "tiny-q8_0\n")

    def test_a_link_keeps_its_own_name(self):
        blob = self.file(gguf(), "0" * 64)
        link = pathlib.Path(self.root) / "Linked.gguf"
        link.symlink_to(blob)
        output = pathlib.Path(self.root) / "out"
        models.stage(output, [str(link)])
        self.assertTrue((output / "models" / "linked" / "model.gguf").is_file())

    def test_a_llama_3_file_passes(self):
        data = gguf(tokenizer__ggml__pre="llama-bpe", tokenizer__ggml__add_bos_token=True,
                    tokenizer__ggml__tokens=list(models.LLAMA3_MARKERS),
                    tokenizer__chat_template="<|start_header_id|><|end_header_id|>")
        models.preflight_gguf(self.file(data))

    def test_a_mistral_file_passes_and_a_llama_2_one_does_not(self):
        spm = {"tokenizer__ggml__model": "llama", "tokenizer__ggml__tokens": ["<s>", "</s>", "a"],
               "tokenizer__ggml__token_type": struct.pack("<3i", 3, 3, 1),
               "tokenizer__ggml__scores": bytes(12), "tokenizer__ggml__add_bos_token": True}
        models.preflight_gguf(self.file(gguf(**spm, tokenizer__chat_template="[AVAILABLE_TOOLS][INST]")))
        with self.assertRaises(SystemExit) as stopped:
            models.preflight_gguf(self.file(gguf(**spm, tokenizer__chat_template="<<SYS>>[INST]")))
        self.assertIn("Mistral 1 or 3", str(stopped.exception))

    def test_what_cannot_run_is_refused_in_one_line(self):
        for data, why in (
            (b"not a model", "not a GGUF file"),
            (gguf()[:60], "truncated"),
            (gguf(general__architecture="mamba"), "architecture 'mamba'"),
            (gguf(split__count=2), "2 shards"),
            (gguf(tensors=(("blk.0.attn_q.weight", 2),)), "ggml type 2"),
            (gguf(tokenizer__ggml__model="bert"), "tokenizer 'bert'"),
            (gguf(tokenizer__ggml__model="llama"), "no tokens, token types or scores"),
            (gguf(tokenizer__ggml__pre="falcon3"), "pre-tokenizer 'falcon3'"),
            (gguf(tokenizer__ggml__pre="llama-bpe"), "different families"),
            (gguf(tokenizer__chat_template="<|start_header_id|><|end_header_id|>"), "different families"),
            (gguf(tokenizer__ggml__add_bos_token=True), "add_bos_token"),
            (gguf(tokenizer__ggml__merges=None), "merges"),
            (gguf(tokenizer__ggml__tokens=["a"]), "not a ChatML chat model"),
            (gguf(tokenizer__chat_template="[INST]"), "neither ChatML nor"),
            (gguf(tokenizer__chat_template=None), "no chat template"),
            (gguf(general__architecture="qwen3"), "<think>"),
        ):
            with self.assertRaises(SystemExit) as stopped:
                models.preflight_gguf(self.file(data))
            self.assertIn(why, str(stopped.exception))
            self.assertNotIn("\n", str(stopped.exception))


class Converter(Case):
    def test_the_width_is_given_to_make(self):
        with mock.patch.object(models.subprocess, "run") as run:
            run.return_value.returncode = 0
            models.quantize(self.root / "in", self.root / "out")
        self.assertIn("QUANT_BITS=8", run.call_args.args[0])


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
