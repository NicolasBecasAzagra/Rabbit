#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""A small model with random weights, for the comparison with llama.cpp.

Usage: synthetic.py llama3|mistral-v1|mistral-v3 VOCAB.gguf OUTPUT.gguf

VOCAB.gguf is `models/ggml-vocab-llama-bpe.gguf` (llama3) or
`models/ggml-vocab-llama-spm.gguf` (mistral) of the pinned llama.cpp: the
tokenizer is its own, the metadata of a `llama` model and a chat template of the
family are added, and the weights are random F32. A llama3 model has a `rope_freqs`
tensor as `conversion/llama.py` computes it for `rope_type` `llama3`; a
mistral-v3 one has `[INST]` and `[/INST]` as control tokens. No weight of a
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
# Enough of each template for llama.cpp and Rabbit to name its format.
TEMPLATES = {
    "llama3": ("{% for message in messages %}<|start_header_id|>{{ message['role'] }}<|end_header_id|>\n\n"
               "{{ message['content'] | trim }}<|eot_id|>{% endfor %}"),
    "mistral-v1": "{{ bos_token + ' [INST] ' + system_message }}",
    "mistral-v3": "{{- \"[AVAILABLE_TOOLS]\" }}{{- \"[INST] \" + message['content'] + \"[/INST]\" }}",
}
SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def text(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def tokenizer_of(path, more):
    """The `tokenizer.*` pairs of a file, as their bytes, and its token count,
    with the control tokens of `more` appended."""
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
        value = at
        skip(kind)
        added = {"tokenizer.ggml.tokens": b"".join(map(text, more)),
                 "tokenizer.ggml.scores": struct.pack("<f", 0.0) * len(more),
                 "tokenizer.ggml.token_type": struct.pack("<i", 3) * len(more)}.get(key)
        if more and added is not None:
            element, count = struct.unpack_from("<IQ", data, value)
            pairs.append(data[start:value] + struct.pack("<IQ", element, count + len(more))
                         + data[value + 12:at] + added)
        elif key.startswith("tokenizer.") and key != "tokenizer.chat_template":
            pairs.append(data[start:at])
    return pairs, tokens + len(more)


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


def main():
    if len(sys.argv) != 4 or sys.argv[1] not in TEMPLATES:
        raise SystemExit(__doc__)
    family, source, output = sys.argv[1:4]
    pairs, vocab = tokenizer_of(source, ["[INST]", "[/INST]"] if family == "mistral-v3" else [])

    def u32(key, value):
        return text(key) + struct.pack("<II", 4, value)

    def f32(key, value):
        return text(key) + struct.pack("<If", 6, value)

    def string(key, value):
        return text(key) + struct.pack("<I", 8) + text(value)

    head = HIDDEN // HEADS
    pairs += [
        string("general.architecture", "llama"), string("tokenizer.chat_template", TEMPLATES[family]),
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
        tensors.append((name, [columns, rows], 0, values.tobytes()))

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
    if family == "llama3":
        vector("rope_freqs.weight", rope_factors(head))

    offset, directory, blobs = 0, [], []
    for name, dims, kind, data in tensors:
        directory.append(text(name) + struct.pack("<I", len(dims))
                         + b"".join(struct.pack("<Q", n) for n in dims) + struct.pack("<IQ", kind, offset))
        data += bytes(-len(data) % 32)
        blobs.append(data)
        offset += len(data)
    with open(output, "wb") as out:
        out.write(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(pairs)) + b"".join(pairs + directory))
        out.write(bytes(-out.tell() % 32))
        out.write(b"".join(blobs))


if __name__ == "__main__":
    main()
