#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""The models that go into an image of Rabbit.

Usage:
  models.py list
  models.py menu                      ask which, and print their names
  models.py stage OUTPUT NAME|DIR|FILE.gguf...  fetch, quantize and lay them out

A NAME is one of `models.json`, which pins the repository, the revision and the
digest of every file. A DIR is a model of your own: config.json, vocab.json,
merges.txt and safetensors weights in F32, BF16 or F16, of the Llama family
(SmolLM2), Qwen2, Qwen2.5 or Qwen3; a Qwen also needs tokenizer_config.json. The folder is checked
before anything is quantized; the converter checks the values of the weights.
A FILE.gguf is a whole model, weights and tokenizer, named as the file. It goes
in as it is. It takes the llama, qwen2 and qwen3 architectures, F32, F16, Q8_0, Q5_0,
Q4_K and Q6_K tensors, a byte level BPE tokenizer and a ChatML or Llama 3 chat template, or a Mistral
SentencePiece tokenizer with the template of Mistral 1 or 3.
`stage` writes OUTPUT/models/<name>/ with the weights in eight bits, and
OUTPUT/models/default with the first name. The weights are kept under CACHE.
"""
import hashlib
import json
import os
import pathlib
import shutil
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
CACHE = pathlib.Path(os.environ.get("RABBIT_MODELS", "~/.cache/rabbit/models")).expanduser()
CATALOGUE = json.loads((HERE / "models.json").read_text())
HUB = "https://huggingface.co"

# What rabbit-infer/src/config.rs takes.
MODEL_TYPES = ("llama", "qwen2", "qwen3")
CLASSES = {"LlamaForCausalLM": "llama", "Qwen2ForCausalLM": "qwen2", "Qwen3ForCausalLM": "qwen3"}
# What the converter reads.
DTYPES = {"F32": 4, "BF16": 2, "F16": 2}
# The markers the agent asks a Qwen3 vocabulary for.
QWEN3_MARKERS = ("<|im_start|>", "<|im_end|>", "<think>", "</think>")
# The markers of a Llama 3 prompt.
LLAMA3_MARKERS = ("<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>")
# What make or the shell of its recipe would read as more than a character.
UNSAFE = "$`\"\\\n"
# The bytes a text can hold: new line, printable ASCII and what UTF-8 is made of
# up to U+FFFF. SmolLM2 has no token for some of the rest.
TEXT_BYTES = (10, *range(32, 127), *range(128, 192), *range(194, 240))
# The width the runtime multiplies with `int8`, and the version of what the
# converter writes: raise it when the weights of one source would come out other.
BITS = 8
FORMAT = f"q{BITS}b32-1"
# Weights in one block of the quantized format.
BLOCK = 32
# The bytes of each fixed type of a GGUF value, and the codes of a string and an array.
GGUF_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
GGUF_STRING, GGUF_ARRAY = 8, 9
# The ggml types gguf_model.rs binds: F32, F16, Q5_0, Q8_0, Q4_K and Q6_K.
GGUF_TENSORS = (0, 1, 6, 8, 12, 14)
# The pre-tokenizers gguf_vocab.rs splits with.
GGUF_PRE = ("gpt-2", "qwen2", "smollm", "llama-bpe")


class Refused(Exception):
    """Why a model folder cannot go into an image."""


def need(holds, why):
    if not holds:
        raise Refused(why)


def size_of(entry):
    # Eight bits of the sixteen the weights come in, and a little over.
    return entry["files"]["model.safetensors"]["size"] * 0.53


def listing():
    for number, (name, entry) in enumerate(CATALOGUE.items(), 1):
        print(f"  {number}. {name:14} {entry['repo']:36} about {size_of(entry) / 1e6:4.0f} MB, {entry['licence']}")


def menu():
    out = sys.stderr
    old, sys.stdout = sys.stdout, out
    listing()
    sys.stdout = old
    print("Numbers, the first is the one in use (for instance 3 1): ", end="", file=out, flush=True)
    names = list(CATALOGUE)
    chosen = []
    for word in sys.stdin.readline().split():
        if not word.isdigit() or not 1 <= int(word) <= len(names):
            raise SystemExit(f"models: no model {word!r}")
        chosen.append(names[int(word) - 1])
    if not chosen:
        raise SystemExit("models: nothing chosen")
    print(" ".join(dict.fromkeys(chosen)))


def matches(path, expected):
    if not path.is_file() or path.stat().st_size != expected["size"]:
        return False
    if "sha256" in expected:
        digest = hashlib.sha256()
    else:
        # What git calls the file: the hub gives that for the small ones.
        digest = hashlib.sha1(b"blob %d\0" % expected["size"])
    with open(path, "rb") as source:
        while block := source.read(1 << 20):
            digest.update(block)
    return digest.hexdigest() == expected.get("sha256", expected.get("blob"))


def download(url, partial, expected, label):
    """Leave the pinned file at `partial`, going on from what is already there."""
    wrong = f"models: {label} is not the file that was pinned"
    while True:
        have = partial.stat().st_size if partial.is_file() else 0
        if have >= expected["size"]:
            if matches(partial, expected):
                return
            partial.unlink()
            have = 0
        print(f"models: downloading {label} ({expected['size'] / 1e6:.0f} MB)"
              + (f", from {have / 1e6:.0f} MB" if have else ""), flush=True)
        status = subprocess.run(["curl", "--fail", "--location", "--progress-bar", "--show-error",
                                 "--continue-at", "-", "--output", str(partial), url]).returncode
        if matches(partial, expected):
            return
        size = partial.stat().st_size if partial.is_file() else 0
        # A start that does not fit the file, or a server that cannot resume (33).
        if have and (status == 33 or size >= expected["size"]):
            partial.unlink()
            continue
        if status:
            raise SystemExit(f"models: the download of {label} stopped (curl {status}), run it again to resume")
        partial.unlink(missing_ok=True)
        raise SystemExit(wrong)


def fetch(name):
    entry = CATALOGUE[name]
    folder = CACHE / name
    folder.mkdir(parents=True, exist_ok=True)
    for file, expected in entry["files"].items():
        target = folder / file
        if matches(target, expected):
            continue
        partial = target.with_name(file + ".partial")
        url = f"{HUB}/{entry['repo']}/resolve/{entry['revision']}/{file}"
        download(url, partial, expected, f"{name}/{file}")
        partial.replace(target)
    return folder


def read_object(folder, file):
    need((folder / file).is_file(), f"it has no {file}")
    try:
        value = json.loads((folder / file).read_bytes())
    except ValueError:
        raise Refused(f"{file} is not valid JSON") from None
    need(isinstance(value, dict), f"{file} is not a JSON object")
    return value


def is_id(value):
    return type(value) is int and value >= 0


def positive(value):
    return type(value) in (int, float) and value > 0


def is_plain_rope(rope):
    """Whether a rope object asks for nothing but the default RoPE."""
    return all(rope.get(key) in (None, "default") for key in ("rope_type", "type")) and rope.get("factor") in (None, 1)


def check_config(folder):
    """The dimensions of the model, if the runtime would run what config.json says."""
    config = read_object(folder, "config.json")
    kind = config.get("model_type")
    classes = config.get("architectures") or [None]
    need(kind is None or kind in MODEL_TYPES, f"model_type {kind!r} is not supported (llama, qwen2 or qwen3)")
    need(classes[0] is None or classes[0] in CLASSES,
         f"architecture {classes[0]!r} is not supported (llama, qwen2 or qwen3)")
    need(kind or classes[0], "config.json names no model_type")
    need(not (kind and classes[0]) or CLASSES[classes[0]] == kind, "model_type and architectures disagree")
    kind = kind or CLASSES[classes[0]]

    dims = {}
    for key in ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
                "intermediate_size", "vocab_size"):
        # The runtime would fill a missing one in with the value of SmolLM2-135M.
        need(is_id(config.get(key)) and config[key] > 0, f"config.json needs a positive {key}")
        dims[key] = config[key]
    need(positive(config.get("rms_norm_eps")), "config.json needs a positive rms_norm_eps")
    rope = config.get("rope_parameters") or {}
    # The runtime takes these absent, and refuses them as null.
    for part in (config, rope):
        need("rope_theta" not in part or positive(part["rope_theta"]), "rope_theta is not a positive number")
        need(type(part.get("rope_interleaved", False)) is bool, "rope_interleaved is not true or false")
    need(type(config.get("tie_word_embeddings", False)) is bool, "tie_word_embeddings is not true or false")
    need(positive(rope.get("rope_theta", config.get("rope_theta"))), "config.json needs a positive rope_theta")
    scaling = config.get("rope_scaling")
    plain = scaling is None or (isinstance(scaling, dict) and is_plain_rope(scaling)
                                and "default" in (scaling.get("rope_type"), scaling.get("type")))
    need(plain and is_plain_rope(rope), "rope_scaling is not supported")
    # A Qwen2 always has the bias of its query, key and value projections.
    for bias in ("attention_bias", "mlp_bias"):
        need(config.get(bias) is not True or (bias, kind) == ("attention_bias", "qwen2"),
             f"{bias} is not supported")
    need(config.get("hidden_act") in (None, "silu", "swish"),
         f"hidden_act {config.get('hidden_act')!r} is not supported (silu)")

    heads, shared = dims["num_attention_heads"], dims["num_key_value_heads"]
    need(dims["hidden_size"] % heads == 0, "hidden_size is not divisible by num_attention_heads")
    need(heads % shared == 0, "num_key_value_heads does not divide num_attention_heads")
    derived = dims["hidden_size"] // heads
    width = derived if config.get("head_dim") is None else config["head_dim"]
    need(kind == "qwen3" or width == derived, f"head_dim {width} is not hidden_size / num_attention_heads")
    need(is_id(width) and width > 0 and width % 2 == 0, "head_dim is not a positive even number")
    if kind != "llama":
        need(config.get("use_sliding_window") is not True, "use_sliding_window is not supported")
        need(all(layer == "full_attention" for layer in config.get("layer_types") or []),
             "layer_types other than full_attention are not supported")
        need(rope.get("rope_interleaved", config.get("rope_interleaved")) is not True,
             "rope_interleaved is not supported")

    eos = config.get("eos_token_id")
    eos = eos if isinstance(eos, list) else [eos]
    if (folder / "generation_config.json").is_file():
        more = read_object(folder, "generation_config.json").get("eos_token_id")
        more = [] if more is None else more if isinstance(more, list) else [more]
        need(all(map(is_id, more)), "generation_config.json has an eos_token_id that is not an id")
    need(eos and all(is_id(token) and token < dims["vocab_size"] for token in eos),
         "config.json needs an eos_token_id inside the vocabulary")

    tied = config.get("tie_word_embeddings")
    return {**dims, "kind": kind, "head_dim": width, "tied": tied}


def byte_characters():
    """The character a byte level BPE writes for each byte, as vocab.rs does."""
    printable = {*range(33, 127), *range(161, 173), *range(174, 256)}
    other = iter(range(256, 512))
    return [chr(byte if byte in printable else next(other)) for byte in range(256)]


def check_tokenizer(folder, model):
    """The vocabulary has to name the ids of the model, as runtime.rs asks."""
    for file in ("vocab.json", "merges.txt"):
        need((folder / file).is_file(),
             f"it has no {file} (only byte-level BPE tokenizers, vocab.json and merges.txt, are supported)")
    vocab = read_object(folder, "vocab.json")
    need(all(map(is_id, vocab.values())), "vocab.json has an id that is not a number")
    tokens = {number: text for text, number in vocab.items()}
    need(len(tokens) == len(vocab), "vocab.json gives one id to two tokens")
    characters = byte_characters()
    need(all(characters[byte] in vocab for byte in TEXT_BYTES),
         "vocab.json is not a byte-level BPE vocabulary (SentencePiece and WordPiece are not supported)")
    merges = set()
    for number, line in enumerate((folder / "merges.txt").read_bytes().split(b"\n"), 1):
        line = line.removesuffix(b"\r")
        if line and not (number == 1 and line.startswith(b"#")):
            pair = line.split(b" ")
            need(len(pair) == 2 and all(pair), f"merges.txt line {number} is not two tokens")
            need(line not in merges, f"merges.txt line {number} repeats a merge")
            merges.add(line)

    size = model["vocab_size"]
    markers = QWEN3_MARKERS if model["kind"] == "qwen3" else QWEN3_MARKERS[:2]
    if model["kind"] == "llama":
        need(len(tokens) == size and all(number < size for number in tokens),
             f"vocab.json does not cover the {size} ids of the model")
        for marker in QWEN3_MARKERS[:2]:
            need(marker in vocab, f"not a ChatML chat model: it has no {marker} token")
        return
    added = read_object(folder, "tokenizer_config.json").get("added_tokens_decoder")
    need(added, "tokenizer_config.json has no added_tokens_decoder")
    ids = dict(vocab)
    for number, token in added.items():
        number, text = int(number), token.get("content")
        need(text and 0 <= number < size, f"tokenizer_config.json: added token {number} is empty or out of range")
        need(tokens.get(number, text) == text and ids.get(text, number) == number,
             f"tokenizer_config.json: added token {number} clashes with vocab.json")
        tokens[number], ids[text] = text, number
    need(sorted(tokens) == list(range(len(tokens))) and len(tokens) <= size,
         f"vocab.json and its added tokens leave gaps or exceed the {size} ids of the model")
    for marker in markers:
        need(marker in ids, f"the vocabulary has no {marker} token")


def read_header(path):
    """The tensors of one safetensors file, each with its data inside the file."""
    name = path.name
    need(path.is_file(), f"it has no {name}")
    size = path.stat().st_size
    with open(path, "rb") as source:
        prefix = source.read(8)
        need(len(prefix) == 8, f"{name} is not a safetensors file")
        length = struct.unpack("<Q", prefix)[0]
        need(length <= size - 8, f"{name} is truncated or not a safetensors file")
        try:
            header = json.loads(source.read(length))
        except ValueError:
            raise Refused(f"{name} is not a safetensors file") from None
    header.pop("__metadata__", None)
    for tensor, info in header.items():
        dtype, shape, (start, end) = info["dtype"], info["shape"], info["data_offsets"]
        need(dtype in DTYPES, f"{tensor} is {dtype}, only F32, BF16 and F16 are supported")
        need(1 <= len(shape) <= 2 and all(is_id(n) and n > 0 for n in shape), f"{tensor} has shape {shape}")
        need(0 <= start <= end <= size - 8 - length, f"{name} is truncated: {tensor} is not all there")
        count = shape[0] * (shape[1] if len(shape) == 2 else 1)
        need(end - start == count * DTYPES[dtype], f"{tensor}: the data does not match the shape")
    return header


def check_weights(folder, model):
    index = "model.safetensors.index.json"
    if (folder / "model.safetensors").exists():
        shards = ["model.safetensors"]
    else:
        need((folder / index).is_file(), "it has no model.safetensors (GGUF and PyTorch files are not taken)")
        shards = sorted(set(read_object(folder, index).get("weight_map", {}).values()))
        need(shards and all(pathlib.Path(shard).name == shard for shard in shards), f"{index} is not valid")
    tensors = {}
    for shard in shards:
        tensors.update(read_header(folder / shard))

    biases = {f"model.layers.{layer}.self_attn.{part}_proj.bias"
              for layer in range(model["num_hidden_layers"]) for part in "qkv"} if model["kind"] == "qwen2" else set()
    for name, info in tensors.items():
        need(not name.endswith(".bias") or name in biases, f"{name}: bias weights are not supported")
        need(len(info["shape"]) == 1 or info["shape"][1] % BLOCK == 0,
             f"{name}: a row of {info['shape'][-1]} weights is not a multiple of {BLOCK}")

    def expect(name, *shape):
        need(name in tensors, f"the checkpoint has no {name}")
        need(tensors[name]["shape"] == list(shape),
             f"{name} has shape {tensors[name]['shape']}, config.json says {list(shape)}")

    hidden, inner, vocab = model["hidden_size"], model["intermediate_size"], model["vocab_size"]
    query = model["num_attention_heads"] * model["head_dim"]
    key = model["num_key_value_heads"] * model["head_dim"]
    expect("model.embed_tokens.weight", vocab, hidden)
    expect("model.norm.weight", hidden)
    for layer in range(model["num_hidden_layers"]):
        start = f"model.layers.{layer}."
        need(start + "self_attn.q_proj.weight" in tensors,
             f"num_hidden_layers is {model['num_hidden_layers']} and the checkpoint has no layer {layer}")
        for name, shape in (("self_attn.q_proj", (query, hidden)), ("self_attn.k_proj", (key, hidden)),
                            ("self_attn.v_proj", (key, hidden)), ("self_attn.o_proj", (hidden, query)),
                            ("mlp.gate_proj", (inner, hidden)), ("mlp.up_proj", (inner, hidden)),
                            ("mlp.down_proj", (hidden, inner)), ("input_layernorm", (hidden,)),
                            ("post_attention_layernorm", (hidden,))):
            expect(f"{start}{name}.weight", *shape)
        if model["kind"] == "qwen2":
            for name, width in (("q", query), ("k", key), ("v", key)):
                expect(f"{start}self_attn.{name}_proj.bias", width)
        for name in ("self_attn.q_norm", "self_attn.k_norm"):
            if model["kind"] == "qwen3":
                expect(f"{start}{name}.weight", model["head_dim"])
            else:
                need(f"{start}{name}.weight" not in tensors, f"a llama has no {name} and the checkpoint does")
    need(f"model.layers.{model['num_hidden_layers']}.self_attn.q_proj.weight" not in tensors,
         "the checkpoint has more layers than num_hidden_layers")
    head = "lm_head.weight" in tensors
    need(head or model["tied"] is not False, "tie_word_embeddings is false and there is no lm_head.weight")
    need(not head or model["tied"] is not None, "config.json does not say tie_word_embeddings")
    if head:
        expect("lm_head.weight", vocab, hidden)


def preflight(folder):
    """Refuse, in one line, a folder the converter or the runtime would not take."""
    try:
        model = check_config(folder)
        check_tokenizer(folder, model)
        check_weights(folder, model)
    except Refused as why:
        raise SystemExit(f"models: {folder}: {why}") from None
    except OSError as error:
        raise SystemExit(f"models: {folder}: cannot read {error.filename}: {error.strerror}") from None
    except (AttributeError, KeyError, TypeError, ValueError):
        raise SystemExit(f"models: {folder}: a JSON file of the model is not laid out as expected") from None


def read_gguf(path):
    """The metadata a check asks for and the type of every tensor of a GGUF file."""
    size = path.stat().st_size
    with open(path, "rb") as source:
        def take(count):
            need(0 <= count <= size - source.tell(), "it is truncated or not a GGUF file")
            return source.read(count)

        def number(layout):
            return struct.unpack(layout, take(struct.calcsize(layout)))[0]

        def text():
            return take(number("<Q")).decode("utf-8", "replace")

        def value(kind, depth=0):
            if kind == GGUF_STRING:
                return text()
            if kind == GGUF_ARRAY:
                element, count = number("<I"), number("<Q")
                need(depth < 4 and count <= size, "it is truncated or not a GGUF file")
                if element in GGUF_SIZES:
                    return take(count * GGUF_SIZES[element])
                return [value(element, depth + 1) for _ in range(count)]
            need(kind in GGUF_SIZES, "it is not a GGUF file of little endian version 2 or 3")
            raw = take(GGUF_SIZES[kind])
            return int.from_bytes(raw, "little")

        need(take(4) == b"GGUF" and number("<I") in (2, 3),
             "it is not a GGUF file of little endian version 2 or 3")
        tensors, keys = number("<Q"), number("<Q")
        need(tensors <= size and keys <= size, "it is truncated or not a GGUF file")
        metadata = {}
        for _ in range(keys):
            key = text()
            metadata[key] = value(number("<I"))
        types = []
        for _ in range(tensors):
            name = text()
            take(8 * number("<I"))
            types.append((name, number("<I")))
            take(8)
    return metadata, types


def check_gguf(path):
    """Refuse what gguf_model.rs and gguf_vocab.rs would."""
    metadata, types = read_gguf(path)
    shards = metadata.get("split.count", 0)
    need(shards <= 1, f"it is one of {shards} shards of a split model, merge them into one file first")
    architecture = metadata.get("general.architecture")
    need(architecture in MODEL_TYPES, f"architecture {architecture!r} is not supported (llama, qwen2 or qwen3)")
    for name, kind in types:
        need(kind in GGUF_TENSORS,
             f"tensor {name} has ggml type {kind}, only F32, F16, Q8_0, Q5_0, Q4_K and Q6_K are read")
    model = metadata.get("tokenizer.ggml.model")
    need(model in ("gpt2", "llama"),
         f"tokenizer {model!r} is not supported, only byte-level BPE ('gpt2') and SentencePiece ('llama')")
    if model == "llama":
        check_spm(metadata, architecture)
        return
    pre = metadata.get("tokenizer.ggml.pre")
    need(pre in GGUF_PRE, f"pre-tokenizer {pre!r} is not supported ({', '.join(GGUF_PRE)})")
    # Only a Llama 3 prompt starts with the beginning of text token.
    for key in ("tokenizer.ggml.add_bos_token", "tokenizer.ggml.add_eos_token"):
        need(not metadata.get(key) or (key, pre) == ("tokenizer.ggml.add_bos_token", "llama-bpe"),
             f"{key} is not supported")
    tokens, merges = metadata.get("tokenizer.ggml.tokens"), metadata.get("tokenizer.ggml.merges")
    need(isinstance(tokens, list) and isinstance(merges, list)
         and "tokenizer.ggml.token_type" in metadata, "it has no tokens, token types or merges")
    template = metadata.get("tokenizer.chat_template")
    need(template is not None, "it has no chat template (a base model cannot be asked questions)")
    # The formats of chat.rs, found as llama.cpp finds them.
    if "<|im_start|>" in template:
        need("<|im_end|>" in template and "<|im_sep|>" not in template and "<end_of_utterance>" not in template,
             "its chat template is not ChatML")
        family, markers = "ChatML", QWEN3_MARKERS if architecture == "qwen3" else QWEN3_MARKERS[:2]
    else:
        need("<|start_header_id|>" in template and "<|end_header_id|>" in template,
             "its chat template is neither ChatML nor that of Llama 3")
        family, markers = "Llama 3", LLAMA3_MARKERS
    need((family == "Llama 3") == (pre == "llama-bpe"),
         "its chat template and its pre-tokenizer are of different families")
    known = set(tokens)
    for marker in markers:
        need(marker in known, f"not a {family} chat model: it has no {marker} token")


def mistral_template(template):
    """Whether chat.rs names the template Mistral 1 or 3, as llama.cpp does."""
    official = "' [INST] ' + system_message" in template or "[AVAILABLE_TOOLS]" in template
    return ("<|im_start|>" not in template and "[SYSTEM_PROMPT]" not in template and official
            and (" [INST]" in template or '"[INST]"' not in template))


def check_spm(metadata, architecture):
    """A SentencePiece tokenizer, which only a Mistral prompt is written for."""
    need(architecture == "llama", "SentencePiece is only read for the llama architecture")
    for key in ("tokenizer.ggml.add_eos_token", "tokenizer.ggml.remove_extra_whitespaces"):
        need(not metadata.get(key), f"{key} is not supported")
    tokens, types = metadata.get("tokenizer.ggml.tokens"), metadata.get("tokenizer.ggml.token_type")
    need(isinstance(tokens, list) and isinstance(types, bytes) and "tokenizer.ggml.scores" in metadata,
         "it has no tokens, token types or scores")
    # Normal, unknown, control and byte: a user defined token is not read.
    need({int.from_bytes(types[at:at + 4], "little") for at in range(0, len(types), 4)} <= {1, 2, 3, 6},
         "it has a token type that is not read")
    template = metadata.get("tokenizer.chat_template")
    need(template is not None, "it has no chat template (a base model cannot be asked questions)")
    need(mistral_template(template), "its chat template is not that of Mistral 1 or 3")
    for marker in ("<s>", "</s>"):
        need(marker in tokens, f"not a Mistral chat model: it has no {marker} token")


def preflight_gguf(path):
    """Refuse, in one line, a GGUF file the runtime would not take."""
    try:
        check_gguf(path)
    except Refused as why:
        raise SystemExit(f"models: {path}: {why}") from None
    except OSError as error:
        raise SystemExit(f"models: {path}: cannot read: {error.strerror}") from None
    except (struct.error, TypeError, MemoryError, OverflowError):
        raise SystemExit(f"models: {path}: it is not laid out as a GGUF file") from None


def safe_path(path):
    """The path goes through a make variable into a shell command."""
    if any(character in str(path) for character in UNSAFE):
        raise SystemExit(f"models: the path {str(path)!r} holds one of $ ` \" \\ or a new line, rename it")


def quantize(source, output):
    safe_path(source)
    safe_path(output)
    status = subprocess.run(["make", "--no-print-directory", "quantize", f"QUANT_BITS={BITS}",
                             f"QUANT_IN={source}", f"QUANT_OUT={output}"],
                            cwd=HERE.parent).returncode
    if status:
        raise SystemExit(f"models: {source}: quantization failed")


def quantized(name, source):
    """The eight bit weights of `source`, made again when its files changed."""
    # One place for each source, so that two folders of one name never meet.
    place = hashlib.sha256(os.fsencode(source)).hexdigest()[:12]
    output = CACHE / f"{name}-q8-{place}"
    stats = ((path.name, path.stat()) for path in sorted(source.iterdir()) if path.is_file())
    state = json.dumps([FORMAT] + [[file, stat.st_size, stat.st_mtime_ns] for file, stat in stats])
    weights, stamp = output / "model.safetensors", output / "source.json"
    if not (weights.is_file() and stamp.is_file() and stamp.read_text() == state):
        stamp.unlink(missing_ok=True)
        quantize(source, output)
        stamp.write_text(state)
    return weights


def stage(output, wanted):
    root = pathlib.Path(output) / "models"
    # Every name and every folder of the user's is looked at before any work.
    chosen = {}
    for item in wanted:
        if item in CATALOGUE:
            name, source = item, None
        elif item.lower().endswith(".gguf") and pathlib.Path(item).expanduser().is_file():
            # The name is taken before the link is followed: the cache of the
            # hub links a file to a blob named by its digest.
            source = pathlib.Path(item).expanduser().resolve()
            name = pathlib.Path(item).stem.lower()
        elif (pathlib.Path(item).expanduser() / "config.json").is_file():
            source = pathlib.Path(item).expanduser().resolve()
            name = source.name.lower()
        else:
            raise SystemExit(f"models: {item!r} is neither a model of the list, a .gguf file nor a folder"
                             " with a config.json (a path with a space cannot go through MODELS)")
        if len(name) > 40 or not all(c.isascii() and (c.isalnum() or c in "-_.") for c in name) or name == "default":
            raise SystemExit(f"models: {name!r} is not a name a model can have here, rename the folder")
        if name in chosen:
            raise SystemExit(f"models: two models are named {name!r}, rename one of the folders")
        if source:
            safe_path(source)
            (preflight_gguf if source.is_file() else preflight)(source)
        chosen[name] = source

    root.mkdir(parents=True, exist_ok=True)
    for name, source in chosen.items():
        if source and source.is_file():
            target = root / name
            target.mkdir()
            shutil.copy(source, target / "model.gguf")
            # Only the run fields are read beside a GGUF file.
            (target / "config.json").write_text(json.dumps({"int8": True}))
            continue
        if source is None:
            source = fetch(name)
            preflight(source)
        weights = quantized(name, source)
        target = root / name
        target.mkdir()
        for file in ("config.json", "generation_config.json", "vocab.json", "merges.txt", "tokenizer_config.json"):
            if (source / file).is_file():
                shutil.copy(source / file, target / file)
        shutil.copy(weights, target / "model.safetensors")
        # The integer activations, which give the same tokens sooner.
        config = json.loads((target / "config.json").read_text())
        config["int8"] = True
        (target / "config.json").write_text(json.dumps(config, indent=1))
    (root / "default").write_text(next(iter(chosen)) + "\n")


def main():
    command, rest = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("", [])
    if command == "list" and not rest:
        listing()
    elif command == "menu" and not rest:
        menu()
    elif command == "stage" and len(rest) >= 2:
        stage(rest[0], rest[1:])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
