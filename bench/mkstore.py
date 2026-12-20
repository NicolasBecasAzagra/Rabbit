#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Build the disk of the model store: a GUID partition table with one partition,
`rabbit-models`, that holds a cpio archive whose directory `models` has one
directory for each model and a `SHA256` file in each (issue 37).

Usage: mkstore.py OUTPUT NAME=FILE[,FILE...] ... [--tamper NAME] [--no-sums NAME]

`--tamper` writes a digest that is not the one of the file, and `--no-sums` leaves
the `SHA256` out: they make the models that a check of the store has to report as
what they are. The models are copied, never moved.
"""
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile

here = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[1:]
tamper, no_sums, models = set(), set(), []
output = args.pop(0)
while args:
    argument = args.pop(0)
    if argument == "--tamper":
        tamper.add(args.pop(0))
    elif argument == "--no-sums":
        no_sums.add(args.pop(0))
    else:
        name, files = argument.split("=", 1)
        models.append((name, files.split(",")))

with tempfile.TemporaryDirectory() as work:
    tree = os.path.join(work, "tree")
    for name, files in models:
        directory = os.path.join(tree, "models", name)
        os.makedirs(directory)
        lines = []
        for path in files:
            target = os.path.join(directory, os.path.basename(path))
            shutil.copy(path, target)
            digest = hashlib.sha256(open(target, "rb").read()).hexdigest()
            if name in tamper:
                digest = "0" * 64
            lines.append(f"{digest}  {os.path.basename(path)}\n")
        if name not in no_sums:
            open(os.path.join(directory, "SHA256"), "w").writelines(lines)
    archive = os.path.join(work, "store.cpio")
    subprocess.run(["sh", os.path.join(here, "mkdisk.sh"), archive, tree], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable, os.path.join(here, "mkgpt.py"), output, f"rabbit-models:models:{archive}"], check=True)
