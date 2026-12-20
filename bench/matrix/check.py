#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""The check of the hardware matrix (issue 38).

Usage: bench/matrix/check.py [docs/HARDWARE.md]

A machine is listed in the matrix only with a log that shows it boot. For each row
this checks that

* the log file exists under `bench/results/` and holds the line `Rabbit: boot OK`
  (a log of a boot), or, for a row that says what does not work, is not empty;
* the commit is a hexadecimal hash, and exists in the repository when the clone has
  history (a shallow clone cannot say);
* the date is a date;
* the kind of the machine is `virtual` or `physical`, so a virtual machine is never
  read as hardware.

The check fails the build when a row breaks a rule, so a claim cannot be added
without its evidence. A row of a physical machine is the only one that may say
"physical"; the README says how many there are.
"""
import datetime
import os
import re
import subprocess
import sys

root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(root, "docs", "HARDWARE.md")
text = open(path, encoding="utf-8").read()

start = text.index("<!-- matrix:start -->")
end = text.index("<!-- matrix:end -->")
rows = [line for line in text[start:end].splitlines() if line.startswith("|")]
header, rule, body = rows[0], rows[1], rows[2:]
columns = [cell.strip().lower() for cell in header.strip("|").split("|")]
expected = ["machine", "kind", "processor", "accelerator", "works", "does not work", "date", "commit", "log"]
if columns != expected:
    sys.exit(f"hardware matrix: the columns are {columns}, expected {expected}")

shallow = subprocess.run(["git", "-C", root, "rev-parse", "--is-shallow-repository"],
                         capture_output=True, text=True).stdout.strip() == "true"
errors = []
physical = 0
for line in body:
    cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
    if len(cells) != len(expected):
        errors.append(f"a row has {len(cells)} cells: {line[:60]}")
        continue
    row = dict(zip(expected, cells))
    name = row["machine"]
    if row["kind"] not in ("virtual", "physical"):
        errors.append(f"{name}: kind must be virtual or physical")
    physical += row["kind"] == "physical"
    try:
        datetime.date.fromisoformat(row["date"])
    except ValueError:
        errors.append(f"{name}: the date {row['date']!r} is not YYYY-MM-DD")
    if not re.fullmatch(r"[0-9a-f]{7,40}", row["commit"]):
        errors.append(f"{name}: the commit {row['commit']!r} is not a hash")
    elif not shallow:
        found = subprocess.run(["git", "-C", root, "cat-file", "-e", row["commit"] + "^{commit}"],
                               capture_output=True)
        if found.returncode != 0:
            errors.append(f"{name}: the commit {row['commit']} is not in the repository")
    log = re.sub(r"[`\[\]]", "", row["log"]).split("(")[0].strip()
    log_path = os.path.join(root, log)
    if not log.startswith("bench/results/") or not os.path.isfile(log_path):
        errors.append(f"{name}: the log {log!r} is not a file under bench/results/")
        continue
    content = open(log_path, encoding="utf-8", errors="replace").read()
    if "Rabbit: boot OK" not in content:
        errors.append(f"{name}: the log {log} has no line `Rabbit: boot OK`")

if errors:
    sys.exit("hardware matrix: " + "; ".join(errors))
print(f"hardware matrix: {len(body)} rows, {physical} physical, every one has its log")
