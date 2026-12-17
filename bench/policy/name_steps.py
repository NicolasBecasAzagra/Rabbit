#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Fill in the step name of every line of a `gh run view --log` download.

Some versions of `gh` print `UNKNOWN STEP` in the second column of every line.
`extract_ci_log.py` needs the name of the step, so this script takes it from
the start and end times of the steps of the job, which the API gives, and
writes the log again with the names filled in. The payload of a line is not
touched.

A line belongs to the first step, not before the step the previous line was in,
whose interval holds its second. Steps that share a second are told apart by
the line `##[group]Run ...` that opens a step.

Usage:
    gh api repos/OWNER/REPO/actions/jobs/JOB_ID --jq '[.steps[]|{n:.name,s:.started_at,c:.completed_at}]' > steps.json
    python3 bench/policy/name_steps.py LOG STEPS.json OUTPUT_LOG
"""

import json
import re
import sys
from datetime import datetime, timezone

LINE = re.compile(r"\ufeff?(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)\.\d+Z (.*)", re.S)


def parse(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def main() -> int:
    if len(sys.argv) != 4:
        print(__doc__)
        return 2
    log, steps_path, output = sys.argv[1:]
    with open(steps_path, encoding="utf-8") as handle:
        steps = [
            (parse(step["s"]).replace(microsecond=0), parse(step["c"]), step["n"])
            for step in json.load(handle)
            if step["s"] and step["c"]
        ]
    current = 0
    out = []
    with open(log, encoding="utf-8", errors="surrogateescape") as handle:
        for line in handle:
            line = line.rstrip("\n")
            fields = line.split("\t", 2)
            if len(fields) < 3:
                out.append(line)
                continue
            found = LINE.match(fields[2])
            if found:
                second = datetime.strptime(found.group(1), "%Y-%m-%dT%H:%M:%S").replace(
                    tzinfo=timezone.utc
                )
                candidates = [
                    index
                    for index, (start, end, _) in enumerate(steps)
                    if start <= second <= end and index >= current
                ]
                if candidates:
                    chosen = candidates[0]
                    if (
                        found.group(2).startswith("##[group]Run")
                        and len(candidates) > 1
                        and chosen == current
                    ):
                        chosen = candidates[1]
                    current = chosen
                fields[1] = steps[current][2]
            out.append("\t".join(fields))
    with open(output, "w", encoding="utf-8", errors="surrogateescape") as handle:
        handle.write("\n".join(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
