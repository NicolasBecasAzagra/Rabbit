#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""The official MCP Python SDK against the agent (issue 18).

Usage: sdk_client.py HOST PORT

`client.py` is written by this repository, so it cannot show that a client that
other people use understands the answers. This one is the published `mcp` package:
it lists the tools and calls one, first adopting revision 2026-07-28 directly and
then finding it out by itself. A line `SDK ok name` is printed for each check
that holds; a failure raises.
"""
import asyncio
import sys

from mcp import Client

URL = f"http://{sys.argv[1]}:{int(sys.argv[2])}/mcp"


async def use(mode):
    async with Client(URL, mode=mode) as client:
        assert client.protocol_version == "2026-07-28", client.protocol_version
        names = [tool.name for tool in (await client.list_tools()).tools]
        assert {"compute", "read_file", "http_get"} <= set(names), names
        print(f"SDK ok list-{mode} tools={len(names)}")
        result = await client.call_tool("compute", {"value": "6*7"})
        assert not result.is_error, result
        text = "".join(getattr(block, "text", "") for block in result.content)
        assert "42" in text, text
        print(f"SDK ok call-{mode}")


async def main():
    for mode in ("2026-07-28", "auto"):
        await asyncio.wait_for(use(mode), timeout=60)


asyncio.run(main())
