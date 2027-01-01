---
title: "The API of the model"
description: "`rabbit-agent --serve` opens the model of the initramfs (or of `/disk`) and serves it over HTTP on one port, under a policy that lists that port (`NetListen`). It speaks two things, on the same port:"
source: "docs/API.md"
order: 8
layout: ../../layouts/DocLayout.astro
---
`rabbit-agent --serve` opens the model of the initramfs (or of `/disk`) and serves it
over HTTP on one port, under a policy that lists that port (`NetListen`). It speaks two
things, on the same port:

| path | what it is |
|---|---|
| `POST /mcp` | the [Model Context Protocol](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http), the tools of the agent |
| `GET /v1/models`, `POST /v1/chat/completions` | the Chat Completions API of OpenAI, so the clients that exist work against the model with only their base URL changed |

`--serve-mcp` serves the first alone, with no model. `--http_port=N` chooses the port
(8080 by default in the guest), and `--serve-requests=N` makes the server leave after N
requests, which is what the gates use.

No tool runs where nothing enforces the policy: neither the kernel of Rabbit nor Landlock
on Linux. `--allow-unenforced` lets the agent loop, `--task`, `--tools` and `--models` go on
there with no limit on what the tools reach, and they say so on an `AGENT WARNING` line; it
is for measurements on a reference Linux, and `--serve` and `--serve-mcp` do not take it. A
kernel that refuses the policy stops the run with or without it.

## The chat endpoint

```sh
curl http://HOST:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "anything",
  "messages": [{"role": "user", "content": "Say hi"}],
  "max_tokens": 32,
  "stream": true
}'
```

* The answer without `stream` is a `chat.completion` object, with `usage`.
* A client that goes away stops the generation at the next token, with or without
  `stream`, and one that left while it waited for its turn is not generated for. A
  client that shuts its sending side after the request counts as gone. A prompt that
  is being read is finished first.
* With `"stream": true` it is server sent events: a chunk with the role, a chunk
  for each piece of text, a chunk with the `finish_reason` (`stop` or `length`) and
  `data: [DONE]`. The tokens are joined into characters before they are written, so
  a character that takes two tokens is never cut.
* The prompt is written with the chat template of the model: `<|im_start|>role` blocks for
  SmolLM2, and the same with the empty reasoning block for Qwen3. No system message is added
  by itself.
* The model always takes its most likely token (greedy), so the same request gives the same
  answer. The tokens of an answer are the ones the runtime gives when it is called directly
  (the gate compares them).

### What is not supported

The server says so at run time, with a `400` and the name of the field, and does not
pretend:

| not supported | what happens |
|---|---|
| sampling: `temperature`, `top_p`, `seed`, `presence_penalty`, `frequency_penalty`, `stop` | read and ignored; the answer is greedy |
| `tools`, `tool_choice`, `functions`, `function_call`, `response_format`, `logprobs`, `top_logprobs`, `n` other than 1 | `400`, `unsupported_parameter`, `param` names the field; `null`, `false`, an empty `tools`, `functions` or `tool_calls` and `response_format` of type `text` ask for nothing and are accepted |
| a message part that is not text (images, audio), the `tool` role | `400`, `unsupported_parameter` |
| a prompt of more than 4096 tokens, or one that fills the context the model was trained for | `400`, `context_length_exceeded` |
| content of more than 512 KiB in all | `400`, `context_length_exceeded`, before the prompt is encoded |
| more than 512 new tokens | `max_tokens` is cut to 512, and to what is left of the context (`finish_reason` `length`) |
| a request the free memory cannot hold | `500`, `server_error`, naming both sizes |
| `usage` inside a stream | the chunks carry none |
| other endpoints (completions, embeddings, files, audio, images, the Responses API) | `404` (`/mcp` is the only other path) |
| authentication | the `Authorization` header is not read |

The `Origin` header, when a browser sends it, has to be a loopback name, or the same as
`Host` when `Host` is an IP address, else `403` (the rule of the transport of the protocol
against DNS rebinding: a name can be pointed at this machine, an address cannot). So a
page served by this host under a name is refused; open it by its address. A tool sends no
`Origin` and may use any name.

### Limits of this server

A request is at most 16 KiB of head and 1 MiB of body (a chunked body counts with its
encoding on the way in), else `413`.

The server keeps 48 MiB free for the requests of its clients beside what a generation
needs, and does not start on a machine that has not that much.

One request on each connection. Up to 16 connections are read at the same time, so a
slow client holds nobody; one generation runs at a time, and the others wait for
their turn in the order their requests were whole (the MCP requests too). The
seventeenth connection is told `503` with `Retry-After`. A client has 5 s to send its
first byte and 30 s for its whole request. It is for a trusted client on a private
address. The speed is the one of the runtime.

## The proof

`make run-serve-api` boots the guest with the synthetic model, and a client of the host
(`bench/serve/api_client.py`) makes six requests: the list of models, an answer, the
same answer as a stream (the text is equal), a refused `tools`, a refused foreign
origin and a refused `GET`. The tokens of both answers are those of the runtime called
directly in the same guest. With `LIBRARY=--library` the published `openai` package makes
three more requests with only its base URL changed. Both run in the CI. `make run-serve-mcp`
does the same for the protocol, on Rabbit and on Linux (`bench/serve/client.py`), and
`make run-serve-mcp SDK=--sdk` does it with the official `mcp` package of Python, which
this repository did not write: it lists the tools and calls one (`bench/serve/sdk_client.py`).

What the proof does not cover: a real model (the synthetic one repeats a token), a long
answer, and more than one client.
