#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Rabbit against llama.cpp for one model family.

Usage:
  compare.py vocab ORACLE RABBIT VOCAB.gguf
  compare.py tokens ORACLE RABBIT MODEL.gguf
  compare.py greedy LLAMA_GOLDEN RABBIT MODEL.gguf STEPS
  compare.py synthetic LLAMA_GOLDEN RABBIT MODEL.gguf STEPS
  compare.py folder LLAMA_GOLDEN RABBIT MODEL.gguf MODEL_DIR STEPS

ORACLE is `oracle.cpp` and LLAMA_GOLDEN `../gguf/llama_golden.cpp`, both built
against the pinned llama.cpp; RABBIT is `rabbit-infer-golden`.

`vocab` wants the ids of `texts.txt` and of the texts of `VOCAB.gguf.inp`, the
tokenizer tests of llama.cpp, to be the same; it needs no weights. `tokens` wants the ids of `texts.txt` and of the chat prompts of `chats.txt` to be
the same. `greedy` decodes those prompts with both on one GGUF file and lets
`rabbit-infer-golden` judge (equal, or a near tie), plain and with integer
activations. `synthetic` decodes a model of `synthetic.py` with integer
activations, and `folder` the safetensors folder of the same weights as the GGUF
file: in both a token may differ only where llama.cpp's two best logits are
closer than TIE.
"""
import json
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
TIE = 0.05
# The texts whose ids are also used as prompts.
PROMPT_TEXTS = 6


def run(*command):
    return subprocess.run([str(part) for part in command], check=True, capture_output=True,
                          text=True).stdout


def prompts(oracle_or_rabbit, model, rabbit=False):
    flags = (["--chat"], ["--encode"]) if rabbit else (["chat"], ["encode"])
    chats = run(oracle_or_rabbit, *flags[0], model, HERE / "chats.txt")
    texts = run(oracle_or_rabbit, *flags[1], model, HERE / "texts.txt")
    return chats.splitlines(), texts.splitlines()


def tokens(oracle, rabbit, model):
    wanted = prompts(oracle, model)
    got = prompts(rabbit, model, rabbit=True)
    wrong = 0
    for kind, want, have in zip(("chat", "text"), wanted, got):
        if len(want) != len(have):
            raise SystemExit(f"TOKENS {kind}: {len(have)} lines, llama.cpp has {len(want)}")
        for number, (a, b) in enumerate(zip(want, have), 1):
            if a != b:
                wrong += 1
                print(f"TOKENS {kind} {number} differs\n  llama.cpp {a}\n  rabbit    {b}")
        print(f"TOKENS {kind}: {len(want)} compared")
    if wrong:
        raise SystemExit(f"TOKENS failed: {wrong}")


def escape(text):
    return text.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r")


def vocab(oracle, rabbit, model):
    records = pathlib.Path(str(model) + ".inp").read_text(encoding="utf-8").split("\n__ggml_vocab_test__\n")
    with tempfile.TemporaryDirectory() as directory:
        path = pathlib.Path(directory) / "texts.txt"
        own = (HERE / "texts.txt").read_text(encoding="utf-8")
        path.write_text(own + "".join(escape(record) + "\n" for record in records), encoding="utf-8")
        wanted = run(oracle, "encode", model, path).splitlines()
        got = run(rabbit, "--encode", model, path).splitlines()
        wrong = [number for number, (a, b) in enumerate(zip(wanted, got), 1) if a != b]
        lines = path.read_text(encoding="utf-8").split("\n")
        for number in wrong[:10]:
            print(f"VOCAB text {number} {lines[number - 1]!r}\n  llama.cpp {wanted[number - 1]}\n"
                  f"  rabbit    {got[number - 1]}")
        print(f"VOCAB {pathlib.Path(model).name}: {len(wanted)} compared, {len(wrong)} differ")
        if wrong or len(wanted) != len(got):
            raise SystemExit("VOCAB failed")


def golden(llama_golden, model, steps, directory):
    """The prompts of llama.cpp's own ids and its greedy run on them."""
    oracle = pathlib.Path(llama_golden).with_name("oracle")
    chats, texts = prompts(oracle, model)
    path = pathlib.Path(directory) / "prompts.txt"
    path.write_text("\n".join(chats + [line for line in texts[:PROMPT_TEXTS] if line]) + "\n")
    document = pathlib.Path(directory) / "golden.json"
    document.write_text(run(llama_golden, model, steps, path))
    return path, document


def greedy(llama_golden, rabbit, model, steps):
    with tempfile.TemporaryDirectory() as directory:
        path, document = golden(llama_golden, model, steps, directory)
        failed = 0
        for extra in ([], ["--int8-batch", "64"]):
            status = subprocess.run([rabbit, *extra, model, steps, str(path), str(document)],
                                    stdout=subprocess.DEVNULL).returncode
            failed += status != 0
        if failed:
            raise SystemExit("GREEDY failed")


def same_tokens(label, got_runs, wanted_runs):
    """A token may differ only where llama.cpp's two best logits are closer than TIE."""
    if len(got_runs) != len(wanted_runs):
        raise SystemExit(f"{label}: {len(got_runs)} runs for {len(wanted_runs)} prompts")
    failed = 0
    for index, (got, want) in enumerate(zip(got_runs, wanted_runs)):
        first = next((at for at, pair in enumerate(zip(got, want["tokens"])) if pair[0] != pair[1]), None)
        if first is None:
            print(f"{label} prompt={index} equal={len(got)}")
            continue
        margin = want["top"][first] - want["second"][first]
        failed += margin >= TIE
        print(f"{label} prompt={index} equal={first} then differs, llama.cpp margin {margin:.4f}")
    if failed:
        raise SystemExit(f"{label} failed: {failed}")


def synthetic(llama_golden, rabbit, model, steps):
    with tempfile.TemporaryDirectory() as directory:
        path, document = golden(llama_golden, model, steps, directory)
        # No third argument: the noise rule of rabbit-infer-golden was measured
        # on other files.
        ran = json.loads(run(rabbit, "--int8-batch", "64", model, steps, path))["prompts"]
        same_tokens("SYNTHETIC", [prompt["tokens"] for prompt in ran],
                    json.loads(document.read_text())["prompts"])


def folder(llama_golden, rabbit, model, model_dir, steps):
    with tempfile.TemporaryDirectory() as directory:
        path, document = golden(llama_golden, model, steps, directory)
        runs = [[int(word) for word in line.split("tokens=")[1].split(",")]
                for line in run(rabbit, "--root", model_dir, steps, "--prompts", path).splitlines()
                if line.startswith("ROOT ")]
        same_tokens("FOLDER", runs, json.loads(document.read_text())["prompts"])


def main():
    commands = {"vocab": (vocab, 3), "tokens": (tokens, 3), "greedy": (greedy, 4), "synthetic": (synthetic, 4), "folder": (folder, 5)}
    command, count = commands.get(sys.argv[1] if len(sys.argv) > 1 else "", (None, 0))
    if command is None or len(sys.argv) - 2 != count:
        raise SystemExit(__doc__)
    command(*sys.argv[2:])


if __name__ == "__main__":
    main()
