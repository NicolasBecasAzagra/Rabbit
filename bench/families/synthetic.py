#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""A small Llama 3 model with random weights, for the comparison with llama.cpp.

Usage: synthetic.py VOCAB.gguf OUTPUT.gguf F32|Q8_0

VOCAB.gguf is `models/ggml-vocab-llama-bpe.gguf` of the pinned llama.cpp: the
tokenizer is its own, the metadata of a `llama` model and a Llama 3 chat
template are added, and the weights are random, with a `rope_freqs` tensor as
`conversion/llama.py` computes it for `rope_type` `llama3`. No weight of a
published model is used. Needs numpy.
"""
import math
import struct
import sys

import numpy as np

HIDDEN, HEADS, KV_HEADS, FFN, LAYERS = 128, 4, 2, 192, 3
THETA, EPS = 10000.0, 1e-5
# Small numbers, so that a few tokens reach every band of the scaling.
FACTOR, LOW, HIGH, CONTEXT = 8.0, 1.0, 4.0, 64
TEMPLATE = ("{% for message in messages %}<|start_header_id|>{{ message['role'] }}<|end_header_id|>\n\n"
            "{{ message['content'] | trim }}<|eot_id|>{% endfor %}")
SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def text(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def tokenizer_of(path):
    """The `tokenizer.*` pairs of a file, as their bytes, and its token count."""
    data = open(path, "rb").read()
    at = 4

    def take(layout):
        nonlocal at
        values = struct.unpack_from("<" + layout, data, at)
        at += struct.calcsize("<" + layout)
        return values

    def skip(kind):
        nonlocal at
        if kind == 8:
            length = take("Q")[0]
            at += length
        elif kind == 9:
            element, count = take("IQ")
            if element in SIZES:
                at += count * SIZES[element]
            else:
                for _ in range(count):
                    skip(element)
        else:
            at += SIZES[kind]

    _, _, keys = take("IQQ")
    pairs, tokens = [], 0
    for _ in range(keys):
        start = at
        length = take("Q")[0]
        key = data[at:at + length].decode()
        at += length
        kind = take("I")[0]
        if key == "tokenizer.ggml.tokens":
            tokens = struct.unpack_from("<Q", data, at + 4)[0]
        skip(kind)
        if key.startswith("tokenizer.") and key != "tokenizer.chat_template":
            pairs.append(data[start:at])
    return pairs, tokens


def rope_factors(dim):
    """`generate_extra_tensors` of `conversion/llama.py`."""
    factors = []
    for i in range(0, dim, 2):
        wavelength = 2 * math.pi * THETA ** (i / dim)
        if wavelength < CONTEXT / HIGH:
            factors.append(1.0)
        elif wavelength > CONTEXT / LOW:
            factors.append(FACTOR)
        else:
            smooth = (CONTEXT / wavelength - LOW) / (HIGH - LOW)
            factors.append(1 / ((1 - smooth) / FACTOR + smooth))
    return np.array(factors, dtype=np.float32)


def q8(values):
    """Q8_0 blocks: a binary16 scale and 32 signed bytes."""
    blocks = values.reshape(-1, 32)
    scale = (np.abs(blocks).max(axis=1) / 127).astype(np.float16)
    quants = np.clip(np.rint(blocks / np.maximum(scale.astype(np.float32), 1e-30)[:, None]), -127, 127)
    out = np.zeros(len(blocks), dtype=[("d", "<f2"), ("q", "i1", 32)])
    out["d"], out["q"] = scale, quants.astype(np.int8)
    return out.tobytes()


def main():
    if len(sys.argv) != 4 or sys.argv[3] not in ("F32", "Q8_0"):
        raise SystemExit(__doc__)
    pairs, vocab = tokenizer_of(sys.argv[1])
    quantized = sys.argv[3] == "Q8_0"

    def u32(key, value):
        return text(key) + struct.pack("<II", 4, value)

    def f32(key, value):
        return text(key) + struct.pack("<If", 6, value)

    def string(key, value):
        return text(key) + struct.pack("<I", 8) + text(value)

    head = HIDDEN // HEADS
    pairs += [
        string("general.architecture", "llama"), string("tokenizer.chat_template", TEMPLATE),
        u32("llama.block_count", LAYERS), u32("llama.context_length", 2048),
        u32("llama.embedding_length", HIDDEN), u32("llama.feed_forward_length", FFN),
        u32("llama.attention.head_count", HEADS), u32("llama.attention.head_count_kv", KV_HEADS),
        f32("llama.attention.layer_norm_rms_epsilon", EPS), f32("llama.rope.freq_base", THETA),
        u32("llama.rope.dimension_count", head), u32("llama.vocab_size", vocab),
    ]
    random = np.random.default_rng(3)
    tensors = []

    def matrix(name, columns, rows, scale):
        values = (random.standard_normal((rows, columns)) * scale).astype(np.float32)
        tensors.append((name, [columns, rows], 8 if quantized else 0,
                        q8(values) if quantized else values.tobytes()))

    def vector(name, values):
        tensors.append((name, [len(values)], 0, values.astype(np.float32).tobytes()))

    matrix("token_embd.weight", HIDDEN, vocab, 1.0)
    for layer in range(LAYERS):
        start = f"blk.{layer}."
        vector(start + "attn_norm.weight", np.ones(HIDDEN))
        matrix(start + "attn_q.weight", HIDDEN, HIDDEN, 0.4)
        matrix(start + "attn_k.weight", HIDDEN, KV_HEADS * head, 0.4)
        matrix(start + "attn_v.weight", HIDDEN, KV_HEADS * head, 0.3)
        matrix(start + "attn_output.weight", HIDDEN, HIDDEN, 0.3)
        vector(start + "ffn_norm.weight", np.ones(HIDDEN))
        matrix(start + "ffn_gate.weight", HIDDEN, FFN, 0.15)
        matrix(start + "ffn_up.weight", HIDDEN, FFN, 0.15)
        matrix(start + "ffn_down.weight", FFN, HIDDEN, 0.1)
    vector("output_norm.weight", np.ones(HIDDEN))
    vector("rope_freqs.weight", rope_factors(head))

    offset, directory, blobs = 0, [], []
    for name, dims, kind, data in tensors:
        directory.append(text(name) + struct.pack("<I", len(dims))
                         + b"".join(struct.pack("<Q", n) for n in dims) + struct.pack("<IQ", kind, offset))
        data += bytes(-len(data) % 32)
        blobs.append(data)
        offset += len(data)
    with open(sys.argv[2], "wb") as out:
        out.write(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(pairs)) + b"".join(pairs + directory))
        out.write(bytes(-out.tell() % 32))
        out.write(b"".join(blobs))


if __name__ == "__main__":
    main()
