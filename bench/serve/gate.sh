#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-only
#
# The gate of the HTTP transport of the Model Context Protocol (issue 18): the agent
# listens under a policy that lists one port, and a client of the host makes the
# requests of bench/serve/client.py.
#
# Usage: bench/serve/gate.sh KERNEL INITRAMFS WORKDIR [REQUESTS | --sdk]
#
# QEMU forwards a port of the host to port 8080 of the guest. The guest leaves with
# status 33 after REQUESTS requests (nine by default), which is the count the client
# makes.
#
# With `--sdk` the client is the official `mcp` package (bench/serve/sdk_client.py),
# which must be installed. How many requests it makes is its own choice, so the
# guest is stopped when the client is done and not by a count.

set -eu

kernel=$1
initramfs=$2
work=$3
requests=${4:-9}
sdk=
if [ "$requests" = --sdk ]; then
    sdk=yes
    requests=1000
fi
repo=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
mkdir -p "$work"
log="$work/serial.log"
: > "$log"

hostport=$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')

qemu-system-x86_64 -M q35 -cpu Skylake-Client -m 512M \
    -kernel "$kernel" -initrd "$initramfs" \
    -append "-- --serve-mcp --http_port=8080 --serve-requests=$requests" \
    -device virtio-net-pci,netdev=n0 \
    -netdev "user,id=n0,hostfwd=tcp:127.0.0.1:$hostport-:8080" \
    -display none -monitor none -no-reboot \
    -serial "file:$log" \
    -device isa-debug-exit,iobase=0xf4,iosize=0x04 &
qemu=$!
trap 'kill $qemu 2>/dev/null || true' EXIT

waited=0
until grep -q "SERVE kernel=rabbit mcp port=8080 ready" "$log" 2>/dev/null; do
    waited=$((waited + 1))
    if [ "$waited" -gt 150 ] || ! kill -0 "$qemu" 2>/dev/null; then
        cat "$log"
        echo "serve gate: the guest never listened" >&2
        exit 1
    fi
    sleep 1
done

if [ -n "$sdk" ]; then
    python3 "$repo/bench/serve/sdk_client.py" 127.0.0.1 "$hostport" > "$work/sdk.log" 2>&1 \
        || { cat "$work/sdk.log" "$log"; echo "serve gate: the SDK client failed" >&2; exit 1; }
    cat "$work/sdk.log"
    [ "$(grep -c '^SDK ok' "$work/sdk.log")" -eq 4 ]
    echo "serve gate: passed with the SDK"
    exit 0
fi

python3 "$repo/bench/serve/client.py" 127.0.0.1 "$hostport" | tee "$work/client.log"

status=0
wait "$qemu" || status=$?
trap - EXIT
cat "$log"
tr -d '\r' < "$log" > "$work/clean.log"
[ "$status" -eq 33 ] || { echo "serve gate: QEMU exit status $status" >&2; exit 1; }
grep -q "^SERVE done requests=$requests" "$work/clean.log"
[ "$(grep -c '^CLIENT ok' "$work/client.log")" -eq "$requests" ]
echo "serve gate: passed"
