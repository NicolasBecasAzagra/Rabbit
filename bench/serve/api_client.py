#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""The client of the gate of the chat endpoint (issue 36).

Usage: api_client.py HOST PORT [--library]

Six requests with the standard library, one connection each, and with --library
three more made by the published `openai` package with only its base URL changed.
Each check that holds prints `CLIENT ok name`; the exit status is 0 only when all
hold. The messages are always the same, so the tokens of the three answers can be
compared in the log of the server with those of the runtime called directly.
"""
import http.client
import json
import sys

host, port = sys.argv[1], int(sys.argv[2])
library = "--library" in sys.argv[3:]
MESSAGES = [{"role": "user", "content": "Say hi"}]
failed = []


def send(method, path, body=None, headers=None):
    connection = http.client.HTTPConnection(host, port, timeout=300)
    data = None if body is None else json.dumps(body)
    base = {"Content-Type": "application/json", "Authorization": "Bearer unused"}
    base.update(headers or {})
    connection.request(method, path, body=data, headers=base)
    response = connection.getresponse()
    raw = response.read().decode()
    result = (response.status, dict(response.getheaders()), raw)
    connection.close()
    return result


def check(name, condition, detail=""):
    if condition:
        print(f"CLIENT ok {name}")
    else:
        failed.append(name)
        print(f"CLIENT FAIL {name} {detail}")


def events(raw):
    out = []
    for block in raw.split("\n\n"):
        block = block.strip()
        if block.startswith("data: "):
            out.append(block[len("data: "):])
    return out


# 1. The model list.
status, _, raw = send("GET", "/v1/models")
models = json.loads(raw) if status == 200 else {}
check("models", status == 200 and models.get("object") == "list" and models["data"][0]["id"], (status, raw[:100]))

# 2. An answer without a stream.
body = {"model": "anything", "messages": MESSAGES, "max_tokens": 16, "temperature": 0.9}
status, _, raw = send("POST", "/v1/chat/completions", body)
answer = json.loads(raw) if status == 200 else {}
message = (answer.get("choices") or [{}])[0].get("message", {})
text = message.get("content")
usage = answer.get("usage", {})
check(
    "chat-completion",
    status == 200 and answer.get("object") == "chat.completion" and isinstance(text, str)
    and message.get("role") == "assistant" and usage.get("completion_tokens", 0) >= 1
    and usage.get("total_tokens") == usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0),
    (status, raw[:200]),
)

# 3. The same answer as a stream.
status, headers, raw = send("POST", "/v1/chat/completions", {**body, "stream": True})
parts = events(raw)
chunks = [json.loads(part) for part in parts[:-1]] if parts and parts[-1] == "[DONE]" else []
streamed = "".join(chunk["choices"][0]["delta"].get("content", "") for chunk in chunks)
check(
    "stream-shape",
    status == 200 and headers.get("Content-Type", "").startswith("text/event-stream")
    and chunks and chunks[0]["choices"][0]["delta"].get("role") == "assistant"
    and chunks[-1]["choices"][0]["finish_reason"] in ("stop", "length")
    and all(c["object"] == "chat.completion.chunk" for c in chunks)
    and len({c["id"] for c in chunks}) == 1,
    (status, raw[:200]),
)
check("stream-equals-answer", streamed == text, (streamed, text))

# 4. What the server does not do is refused by name.
status, _, raw = send("POST", "/v1/chat/completions", {**body, "tools": [{"type": "function", "function": {"name": "f"}}]})
error = json.loads(raw).get("error", {}) if status == 400 else {}
check("tools-refused", status == 400 and error.get("param") == "tools", (status, raw[:160]))

# 5. A page of another site may not use it.
status, _, _ = send("POST", "/v1/chat/completions", body, {"Origin": "https://evil.example"})
check("origin-refused", status == 403, status)

# 6. The endpoint takes POST.
status, headers, _ = send("GET", "/v1/chat/completions")
check("get-405", status == 405 and headers.get("Allow") == "POST", (status, headers))

if library:
    from openai import OpenAI

    client = OpenAI(base_url=f"http://{host}:{port}/v1", api_key="unused", max_retries=0, timeout=300)
    listed = client.models.list()
    check("library-models", len(listed.data) >= 1)
    reply = client.chat.completions.create(model="x", messages=MESSAGES, max_tokens=16)
    check("library-completion", reply.choices[0].message.content == text, (reply.choices[0].message.content, text))
    pieces = []
    for chunk in client.chat.completions.create(model="x", messages=MESSAGES, max_tokens=16, stream=True):
        if chunk.choices and chunk.choices[0].delta.content:
            pieces.append(chunk.choices[0].delta.content)
    check("library-stream", "".join(pieces) == text, ("".join(pieces), text))

sys.exit(1 if failed else 0)
