#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-only
#
# The gate of the capability to listen (issue 18): a program under a policy with
# `NetListen` and one listed bind accepts a connection that comes from outside
# the guest, and a port that is not listed is refused.
#
# Usage: bench/listen/gate.sh KERNEL INITRAMFS WORKDIR
#
# QEMU forwards a port of the host to port 8080 of the guest. The client of this
# script connects to the host port, sends a line and expects it back with `ECHO `
# in front.

set -eu

kernel=$1
initramfs=$2
work=$3
mkdir -p "$work"
log="$work/serial.log"
: > "$log"

hostport=$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')

qemu-system-x86_64 -M q35 -cpu Skylake-Client -m 512M \
    -kernel "$kernel" -initrd "$initramfs" -append "-- --listen-test --http_port=8080" \
    -device "virtio-net-pci,netdev=n0${NET_OPTIONS:-}" \
    -netdev "user,id=n0,hostfwd=tcp:127.0.0.1:$hostport-:8080" \
    -display none -monitor none -no-reboot \
    -serial "file:$log" \
    ${QEMU_EXTRA:-} \
    -device isa-debug-exit,iobase=0xf4,iosize=0x04 &
qemu=$!
trap 'kill $qemu 2>/dev/null || true' EXIT

# The listener has to be up before the client connects.
waited=0
until grep -q "LISTEN ready" "$log" 2>/dev/null; do
    waited=$((waited + 1))
    if [ "$waited" -gt 120 ] || ! kill -0 "$qemu" 2>/dev/null; then
        cat "$log"
        echo "listen gate: the guest never listened" >&2
        exit 1
    fi
    sleep 1
done

python3 - "$hostport" <<'PY'
import socket
import sys
import time

port = int(sys.argv[1])
deadline = time.time() + 30
last = None
while time.time() < deadline:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=10) as connection:
            connection.sendall(b"hello rabbit\n")
            data = b""
            while not data.endswith(b"\n"):
                chunk = connection.recv(100)
                if not chunk:
                    break
                data += chunk
            if data == b"ECHO hello rabbit\n":
                print("listen gate: the guest answered", data)
                sys.exit(0)
            last = data
    except OSError as error:
        last = error
    time.sleep(1)
print("listen gate: no answer, last:", last)
sys.exit(1)
PY

# The guest leaves with status 33 once it has answered.
status=0
wait "$qemu" || status=$?
trap - EXIT
cat "$log"
tr -d '\r' < "$log" > "$work/clean.log"
[ "$status" -eq 33 ] || { echo "listen gate: QEMU exit status $status" >&2; exit 1; }
grep -q "^LISTEN kernel=rabbit" "$work/clean.log"
grep -q "^LISTEN other-port refused" "$work/clean.log"
grep -q "^LISTEN accepted peer=" "$work/clean.log"
grep -q "^LISTEN OK bytes=12" "$work/clean.log"
echo "listen gate: passed"
