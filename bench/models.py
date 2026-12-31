#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""The models that go into an image of Rabbit.

Usage:
  models.py list
  models.py menu                      ask which, and print their names
  models.py stage OUTPUT NAME|DIR...  fetch, quantize and lay them out

A NAME is one of `models.json`, which pins the repository, the revision and the
digest of every file. A DIR is a model of your own: config.json, vocab.json,
merges.txt and safetensors weights, of the Llama family (SmolLM2) or Qwen3.
`stage` writes OUTPUT/models/<name>/ with the weights in eight bits, and
OUTPUT/models/default with the first name. The weights are kept under CACHE.
"""
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
CACHE = pathlib.Path(os.environ.get("RABBIT_MODELS", "~/.cache/rabbit/models")).expanduser()
CATALOGUE = json.loads((HERE / "models.json").read_text())
HUB = "https://huggingface.co"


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


def quantize(source, output):
    status = subprocess.run(["make", "--no-print-directory", "quantize", f"QUANT_IN={source}", f"QUANT_OUT={output}"],
                            cwd=HERE.parent).returncode
    if status:
        raise SystemExit(f"models: {source}: quantization failed")


def quantized(name, source):
    """The eight bit weights of `source`, made again when its files changed."""
    # One place for each source, so that two folders of one name never meet.
    place = hashlib.sha256(os.fsencode(source)).hexdigest()[:12]
    output = CACHE / f"{name}-q8-{place}"
    stats = ((path.name, path.stat()) for path in sorted(source.iterdir()) if path.is_file())
    state = json.dumps([[file, stat.st_size, stat.st_mtime_ns] for file, stat in stats])
    weights, stamp = output / "model.safetensors", output / "source.json"
    if not (weights.is_file() and stamp.is_file() and stamp.read_text() == state):
        stamp.unlink(missing_ok=True)
        quantize(source, output)
        stamp.write_text(state)
    return weights


def stage(output, wanted):
    root = pathlib.Path(output) / "models"
    root.mkdir(parents=True, exist_ok=True)
    names = []
    for item in wanted:
        if item in CATALOGUE:
            name, source = item, fetch(item)
        elif (pathlib.Path(item).expanduser() / "config.json").is_file():
            source = pathlib.Path(item).expanduser().resolve()
            name = source.name.lower()
        else:
            raise SystemExit(f"models: {item!r} is neither a model of the list nor a folder with one")
        if len(name) > 40 or not all(c.isalnum() or c in "-_." for c in name) or name in names or name == "default":
            raise SystemExit(f"models: {name!r} is not a name a model can have here")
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
        names.append(name)
    (root / "default").write_text(names[0] + "\n")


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
