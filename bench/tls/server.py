#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""An HTTPS server for the gate of issue 19.

Usage: server.py CERT KEY PORT-FILE [LOG-FILE]

It listens on all interfaces on a port of the system's choosing (or `TLS_PORT`), writes the port
to PORT-FILE, and answers every request with 200 and the text `hello over tls`,
logging the request line it read INSIDE the TLS session and the version and the
cipher that were negotiated, so the gate can check that the server saw the
request of the agent in the session.
"""
import http.server
import os
import ssl
import sys

cert, key, port_file = sys.argv[1:4]
log_file = sys.argv[4] if len(sys.argv) > 4 else None


def log(line):
    print(line, flush=True)
    if log_file:
        with open(log_file, "a") as handle:
            handle.write(line + "\n")


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = b"hello over tls"
        log(f"TLS-SERVER request {self.command} {self.path} version={self.connection.version()} cipher={self.connection.cipher()[0]}")
        self.send_response(200)
        self.send_header("content-type", "text/plain")
        self.send_header("content-length", str(len(body)))
        self.send_header("connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


server = http.server.HTTPServer(("0.0.0.0", int(os.environ.get("TLS_PORT", "0"))), Handler)
context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
context.load_cert_chain(cert, key)
server.socket = context.wrap_socket(server.socket, server_side=True)
with open(port_file, "w") as handle:
    handle.write(str(server.server_address[1]))
server.serve_forever()
