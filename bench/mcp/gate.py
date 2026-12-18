#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""A client of the model context protocol that talks to rabbit-agent over pipes.

Usage: gate.py PATH-TO-rabbit-agent

It starts `rabbit-agent --mcp`, lists the tools the way a client of each
generation does (the handshake of the earlier revisions, then `server/discover`
and the metadata of the revision without one), calls a tool, checks the answers,
and closes standard input. It exits 0 when every check holds (issue 18).
"""
import json
import subprocess
import sys

META = {
    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
    "io.modelcontextprotocol/clientCapabilities": {},
}


def main() -> int:
    process = subprocess.Popen(
        [sys.argv[1], "--mcp"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    next_id = 0

    def request(method, params=None):
        nonlocal next_id
        next_id += 1
        message = {"jsonrpc": "2.0", "id": next_id, "method": method}
        if params is not None:
            message["params"] = params
        process.stdin.write(json.dumps(message) + "\n")
        process.stdin.flush()
        line = process.stdout.readline()
        assert line, "the agent closed standard output: " + process.stderr.read()
        reply = json.loads(line)
        assert reply["id"] == next_id, reply
        return reply

    def notify(method):
        process.stdin.write(json.dumps({"jsonrpc": "2.0", "method": method}) + "\n")
        process.stdin.flush()

    # The earlier revisions: the handshake, then the list and a call.
    reply = request(
        "initialize",
        {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "gate", "version": "0"},
        },
    )
    assert reply["result"]["protocolVersion"] == "2025-06-18", reply
    assert reply["result"]["capabilities"] == {"tools": {}}, reply
    notify("notifications/initialized")
    assert request("ping")["result"] == {}

    listed = request("tools/list")["result"]["tools"]
    names = sorted(tool["name"] for tool in listed)
    assert names == [
        "compute",
        "http_get",
        "list_dir",
        "net_send",
        "read_file",
        "write_file",
    ], names
    write = next(tool for tool in listed if tool["name"] == "write_file")
    assert write["inputSchema"]["required"] == ["path", "text"], write
    assert all(tool["description"] for tool in listed)

    reply = request("tools/call", {"name": "compute", "arguments": {"value": "6*7"}})
    assert reply["result"]["content"] == [{"type": "text", "text": "value=42"}], reply
    assert reply["result"]["isError"] is False, reply

    # A tool that is refused is a result with isError, not a protocol error.
    reply = request(
        "tools/call", {"name": "read_file", "arguments": {"path": "/etc/shadow"}}
    )
    assert reply["result"]["isError"] is True, reply

    # A call that cannot be made is a protocol error.
    reply = request("tools/call", {"name": "no_such_tool", "arguments": {}})
    assert reply["error"]["code"] == -32602, reply

    # The revision without a handshake.
    reply = request("server/discover", {"_meta": META})
    assert reply["result"]["supportedVersions"][0] == "2026-07-28", reply
    reply = request("tools/list", {"_meta": META})
    assert len(reply["result"]["tools"]) == 6, reply
    reply = request(
        "tools/call",
        {"name": "compute", "arguments": {"value": "2+3"}, "_meta": META},
    )
    assert reply["result"]["content"][0]["text"] == "value=5", reply
    assert "io.modelcontextprotocol/serverInfo" in reply["result"]["_meta"], reply
    reply = request(
        "tools/list",
        {"_meta": dict(META, **{"io.modelcontextprotocol/protocolVersion": "1900-01-01"})},
    )
    assert reply["error"]["code"] == -32022, reply
    assert reply["error"]["data"]["requested"] == "1900-01-01", reply

    # The client closes standard input and the agent leaves.
    process.stdin.close()
    assert process.wait(timeout=10) == 0, process.stderr.read()
    print("MCP gate OK: the tools are listed and called over pipes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
