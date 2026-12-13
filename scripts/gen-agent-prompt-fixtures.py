#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Write the ids of the two prompts of an agent run with Qwen/Qwen3-1.7B.

The ids come from the `tokenizers` package reading the `tokenizer.json` that
`scripts/gen-tokenizer-fixtures.py` downloads, and the prompt from the probe,
which reads the system text and the task of the agent.

    ~/.cache/rabbit/venv-tokenizers/bin/python -I scripts/gen-agent-prompt-fixtures.py
"""

import pathlib
import sys

from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench" / "reference"))
import agent_probe  # noqa: E402

TOKENIZER = pathlib.Path.home() / ".cache" / "rabbit" / "qwen3-tokenizer" / "tokenizer.json"
FIXTURE = ROOT / "rabbit-agent" / "tests" / "fixtures" / "qwen3_agent_prompts.txt"
ENDPOINT = "http://10.0.2.2:8080/agent"
NAMES = ["read_file", "list_dir", "write_file", "compute", "net_send", "http_get", "done"]


def main():
    source = agent_probe.AGENT_MAIN.read_text()
    system = agent_probe.rust_string(source, "SYSTEM")
    task = agent_probe.rust_string(source, "DEFAULT_TASK").replace("{endpoint}", ENDPOINT)
    call = f'{{"tool":"http_get","args":{{"query":"{ENDPOINT}"}}}}'
    history = [("assistant", call), ("user", agent_probe.FIXTURES["http_get"])]
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    lines = []
    for turns in ([], history):
        prompt = agent_probe.tool_prompt(system, task, NAMES, turns, True)
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        lines.append(" ".join(map(str, ids)))
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text("\n".join(lines) + "\n", encoding="ascii")
    print(f"{FIXTURE.name}: {[len(line.split()) for line in lines]} ids")


if __name__ == "__main__":
    main()
