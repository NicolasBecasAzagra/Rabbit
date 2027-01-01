#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""The gate of the backlog of a listener: the other end of the wire of the guest.

Usage: backlog.py KERNEL INITRAMFS SERIAL_LOG

The card of the guest is joined to this program (`-netdev socket`), which plays the
gateway and writes whole frames, so it can do what a system that forwards a port
cannot: a first segment with no end of the handshake, one from another subnet, one
while the listener closes.
"""

import socket
import struct
import subprocess
import sys
import time

GUEST = bytes([10, 0, 2, 15])
GATEWAY = bytes([10, 0, 2, 2])
MY_MAC = bytes.fromhex("525500000002")
NEIGHBOUR = bytes([10, 0, 2, 99])
NEIGHBOUR_MAC = bytes.fromhex("525500000063")
OUTSIDE = bytes([192, 0, 2, 1])
SYN, ACK = 0x02, 0x10


def checksum(data):
    if len(data) % 2:
        data += b"\0"
    total = sum(struct.unpack(f"!{len(data) // 2}H", data))
    while total >> 16:
        total = (total & 0xFFFF) + (total >> 16)
    return (~total & 0xFFFF).to_bytes(2, "big")


def ipv4(source, protocol, payload):
    head = struct.pack("!BBHHHBBH", 0x45, 0, 20 + len(payload), 1, 0x4000, 64, protocol, 0)
    head += source + GUEST
    return head[:10] + checksum(head) + head[12:] + payload


def with_checksum(source, protocol, segment, at):
    pseudo = source + GUEST + struct.pack("!BBH", 0, protocol, len(segment))
    return segment[:at] + checksum(pseudo + segment) + segment[at + 2:]


class Wire:
    def __init__(self, connection, guest):
        self.connection = connection
        self.guest = guest
        self.buffer = b""
        self.asked = []  # addresses the guest asked the hardware address of
        self.answers = []  # (destination mac, address, port, flags, sequence)

    def send(self, mac, kind, payload):
        frame = b"\xff" * 6 if mac is None else mac
        frame = (frame + MY_MAC + struct.pack("!H", kind) + payload).ljust(60, b"\0")
        self.connection.sendall(struct.pack("!I", len(frame)) + frame)

    def segment(self, source, mac, port, flags, sequence, acknowledge=0):
        head = struct.pack("!HHIIBBHHH", port, 8080, sequence, acknowledge, 5 << 4, flags, 4096, 0, 0)
        body = ipv4(source, 6, with_checksum(source, 6, head, 16))
        frame = (self.guest_mac + mac + b"\x08\x00" + body).ljust(60, b"\0")
        self.connection.sendall(struct.pack("!I", len(frame)) + frame)

    def read(self, seconds):
        """Take the frames of the guest for `seconds`, and answer as the gateway."""
        until = time.monotonic() + seconds
        while (left := until - time.monotonic()) > 0:
            self.connection.settimeout(left)
            try:
                chunk = self.connection.recv(65536)
            except TimeoutError:
                return
            if not chunk:  # the machine is off
                time.sleep(left)
                return
            self.buffer += chunk
            while len(self.buffer) >= 4:
                length = struct.unpack("!I", self.buffer[:4])[0]
                if len(self.buffer) < 4 + length:
                    break
                frame, self.buffer = self.buffer[4:4 + length], self.buffer[4 + length:]
                self.take(frame)

    def take(self, frame):
        destination, self.guest_mac = frame[:6], frame[6:12]
        kind, body = frame[12:14], frame[14:]
        if kind == b"\x08\x06" and body[7] == 1:
            wanted = body[24:28]
            self.asked.append(wanted)
            if wanted == GATEWAY:
                reply = body[:6] + b"\x00\x02" + MY_MAC + GATEWAY + body[8:18]
                self.send(self.guest_mac, 0x0806, reply)
        elif kind == b"\x08\x00":
            head = (body[0] & 15) * 4
            payload = body[head:struct.unpack("!H", body[2:4])[0]]
            address = body[16:20]
            if body[9] == 17:  # the datagram of the start of the network
                source, target = struct.unpack("!HH", payload[:4])
                answer = struct.pack("!HHHH", target, source, 12, 0) + b"pong"
                self.send(self.guest_mac, 0x0800, ipv4(GATEWAY, 17, with_checksum(GATEWAY, 17, answer, 6)))
            elif body[9] == 6:
                port, sequence, flags = struct.unpack("!2xHI5xB", payload[:14])
                self.answers.append((destination, address, port, flags, sequence))

    def syn_ack(self, port):
        return next((a for a in self.answers if a[2] == port and a[3] == SYN | ACK), None)


def check(name, holds, detail=""):
    if not holds:
        raise SystemExit(f"backlog gate: FAIL {name} {detail}")
    print(f"backlog gate: ok {name}")


def run(kernel, initramfs, log):
    open(log, "w").close()
    server = socket.create_server(("127.0.0.1", 0))
    server.settimeout(60)
    qemu = subprocess.Popen([
        "qemu-system-x86_64", "-M", "q35", "-cpu", "Skylake-Client", "-m", "512M",
        "-kernel", kernel, "-initrd", initramfs,
        "-device", "virtio-net-pci,netdev=n0",
        "-netdev", f"socket,id=n0,connect=127.0.0.1:{server.getsockname()[1]}",
        "-display", "none", "-monitor", "none", "-no-reboot", "-serial", f"file:{log}",
        "-device", "isa-debug-exit,iobase=0xf4,iosize=0x04"])
    try:
        wire = Wire(server.accept()[0], None)

        def serial():
            with open(log, errors="replace") as text:
                return text.read()

        def until(line, seconds=240):
            end = time.monotonic() + seconds
            while line not in serial():
                over = time.monotonic() > end or qemu.poll() is not None or "BACKLOG FAIL" in serial()
                if over and line not in serial():
                    check(f"the guest says {line}", False, serial()[-1500:])
                wire.read(0.2)

        until("BACKLOG ready")
        # Another subnet: no answer, and no question for its hardware address.
        wire.segment(OUTSIDE, MY_MAC, 900, SYN, 100)
        # A neighbour that never speaks again, and seven more: the backlog is full.
        wire.segment(NEIGHBOUR, NEIGHBOUR_MAC, 901, SYN, 100)
        for port in range(1000, 1007):
            wire.segment(GATEWAY, MY_MAC, port, SYN, 100)
        wire.read(3)
        check("another subnet is not answered", wire.syn_ack(900) is None
              and OUTSIDE not in wire.asked, (wire.answers, wire.asked))
        neighbour = wire.syn_ack(901)
        check("a first segment is answered where it came from",
              neighbour is not None and neighbour[0] == NEIGHBOUR_MAC
              and NEIGHBOUR not in wire.asked, (neighbour, wire.asked))

        # The handshakes that never end give up after half a minute, and only then
        # is there room. The guest is in poll all this time, not in accept.
        end = time.monotonic() + 60
        while wire.syn_ack(2000) is None:
            if time.monotonic() > end:
                check("room comes back to a listener that polls", False)
            wire.segment(GATEWAY, MY_MAC, 2000, SYN, 500)
            wire.read(2)
        wire.segment(GATEWAY, MY_MAC, 2000, ACK, 501, (wire.syn_ack(2000)[4] + 1) & 0xFFFFFFFF)
        until("BACKLOG accepted")

        until("BACKLOG closing")
        port = 3000
        end = time.monotonic() + 1.5
        while time.monotonic() < end:
            wire.segment(GATEWAY, MY_MAC, port, SYN, 100)
            wire.read(0.15)
            port += 1
        late = [a[2] for a in wire.answers if 3000 <= a[2] < port]
        check("a closing listener takes no connection", not late, late)
        until("BACKLOG OK", 30)
        status = qemu.wait(timeout=60)
        check("the guest leaves with status 33", status == 33, status)
    finally:
        qemu.kill()
        qemu.wait()
    print("backlog gate: passed")


if __name__ == "__main__":
    run(*sys.argv[1:4])
