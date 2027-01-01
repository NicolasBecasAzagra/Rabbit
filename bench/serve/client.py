#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""The client of the gate of the HTTP transport of the Model Context Protocol.

Usage: client.py HOST PORT

It sends nine requests, one connection each, and checks the status and the body of
every answer against the rules of the transport (revision 2026-07-28): the same
program runs against the agent on Rabbit (through a port that QEMU forwards) and on
Linux. A line `CLIENT ok name` is printed for each check that holds; the exit
status is 0 only when all nine do.
"""
import http.client
import json
import socket
import sys
import time

host, port = sys.argv[1], int(sys.argv[2])
META = {
    "_meta": {
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {},
    }
}
BOTH = "application/json, text/event-stream"
failed = []
last_ms = 0.0


def send(method, body=None, headers=None, path="/mcp"):
    global last_ms
    connection = http.client.HTTPConnection(host, port, timeout=60)
    data = None if body is None else json.dumps(body)
    base = {"Accept": BOTH, "Content-Type": "application/json"}
    base.update(headers or {})
    started = time.perf_counter()
    connection.request(method, path, body=data, headers=base)
    response = connection.getresponse()
    text = response.read().decode()
    last_ms = (time.perf_counter() - started) * 1000
    result = (response.status, dict(response.getheaders()), text)
    connection.close()
    return result


def check(name, condition, detail=""):
    if condition:
        print(f"CLIENT ok {name} ms={last_ms:.1f}")
    else:
        failed.append(name)
        print(f"CLIENT FAIL {name} {detail}")


def rpc(id_, method, params=None):
    message = {"jsonrpc": "2.0", "id": id_, "method": method}
    if params is not None:
        message["params"] = params
    return message


# Clients that stop in the middle of their request, for the whole run, and connect
# in the same instant as the next one. The server reads the others meanwhile, and
# the kernel keeps a connection that arrives before the one before it is accepted:
# without that, it waits some seconds for its retransmission.
slow = []
for _ in range(4):
    slow.append(socket.create_connection((sys.argv[1], int(sys.argv[2]))))
    slow[-1].sendall(b"POST /mcp HTTP/1.1\r\nContent-Le")

# 1. The handshake of the earlier revisions, with no headers of the new one.
started = time.monotonic()
status, _, text = send("POST", rpc(1, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}}))
waited = time.monotonic() - started
check("initialize", status == 200 and '"protocolVersion":"2025-06-18"' in text and waited < 3,
      (status, waited, text[:120]))

# 2. A notification has no answer.
status, _, text = send("POST", {"jsonrpc": "2.0", "method": "notifications/initialized"})
check("notification-202", status == 202 and text == "", (status, text[:80]))

# 3. The tools.
status, _, text = send("POST", rpc(2, "tools/list"))
check("tools-list", status == 200 and "read_file" in text and "http_get" in text, (status, text[:120]))

# 4. A call, in the revision without sessions, with the three headers.
call = rpc(3, "tools/call", {"name": "compute", "arguments": {"value": "6*7"}, **META})
status, _, text = send("POST", call, {
    "MCP-Protocol-Version": "2026-07-28", "Mcp-Method": "tools/call", "Mcp-Name": "compute"})
check("tools-call", status == 200 and "42" in text, (status, text[:160]))

# 5. Discovery.
status, _, text = send("POST", rpc(4, "server/discover", META), {
    "MCP-Protocol-Version": "2026-07-28", "Mcp-Method": "server/discover"})
check("discover", status == 200 and "supportedVersions" in text, (status, text[:160]))

# 6. A header that does not repeat the body is a 400 with the code of the revision.
status, _, text = send("POST", rpc(5, "server/discover", META), {
    "MCP-Protocol-Version": "2026-07-28", "Mcp-Method": "tools/list"})
check("header-mismatch", status == 400 and "-32020" in text, (status, text[:160]))

# 7. A page of another site may not use it.
status, _, text = send("POST", rpc(6, "tools/list"), {"Origin": "https://evil.example"})
check("origin-refused", status == 403, (status, text[:120]))

# 8. There is no GET stream.
status, headers, _ = send("GET")
check("get-405", status == 405 and headers.get("Allow") == "POST", (status, headers))

# 9. A client that does not accept both answers is not served.
status, _, _ = send("POST", rpc(7, "tools/list"), {"Accept": "application/json"})
check("accept-406", status == 406, status)

sys.exit(1 if failed else 0)
