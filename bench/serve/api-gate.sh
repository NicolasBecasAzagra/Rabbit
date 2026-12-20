#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-only
#
# The gate of the chat endpoint (issue 36): the agent serves the model of the
# initramfs over HTTP, a client of the host asks it, and the tokens of what it says
# are compared with those of the runtime called directly in the same guest.
#
# Usage: bench/serve/api-gate.sh KERNEL INITRAMFS WORKDIR [--library]
#
# With --library the client also uses the `openai` package, three more requests.

set -eu

kernel=$1
initramfs=$2
work=$3
library=${4:-}
requests=6
[ -n "$library" ] && requests=9
repo=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
mkdir -p "$work"
log="$work/serial.log"
: > "$log"

hostport=$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')

qemu-system-x86_64 -M q35 -cpu Skylake-Client -m 1024M \
    -kernel "$kernel" -initrd "$initramfs" \
    -append "-- --serve --http_port=8080 --serve-requests=$requests" \
    -device virtio-net-pci,netdev=n0 \
    -netdev "user,id=n0,hostfwd=tcp:127.0.0.1:$hostport-:8080" \
    -display none -monitor none -no-reboot \
    -serial "file:$log" \
    -device isa-debug-exit,iobase=0xf4,iosize=0x04 &
qemu=$!
trap 'kill $qemu 2>/dev/null || true' EXIT

waited=0
until grep -q "SERVE kernel=rabbit api port=8080 ready" "$log" 2>/dev/null; do
    waited=$((waited + 1))
    if [ "$waited" -gt 600 ] || ! kill -0 "$qemu" 2>/dev/null; then
        cat "$log"
        echo "api gate: the guest never listened" >&2
        exit 1
    fi
    sleep 1
done

python3 "$repo/bench/serve/api_client.py" 127.0.0.1 "$hostport" $library | tee "$work/client.log"

status=0
wait "$qemu" || status=$?
trap - EXIT
cat "$log"
tr -d '\r' < "$log" > "$work/clean.log"
[ "$status" -eq 33 ] || { echo "api gate: QEMU exit status $status" >&2; exit 1; }
grep -q "^SERVE done requests=$requests" "$work/clean.log"
want=$((requests - 3))
[ "$(grep -c '^CLIENT ok' "$work/client.log")" -ge "$want" ]
# The runtime called directly and the answers of the endpoint, with and without a
# stream (and through the library), say the same tokens: one line each, all equal.
grep '^CHAT prompt_tokens=' "$work/clean.log" > "$work/chat-lines.txt"
lines=$(wc -l < "$work/chat-lines.txt")
unique=$(sort -u "$work/chat-lines.txt" | wc -l)

# one direct call, two answers of the client (and two of the library): every line the same
[ "$unique" -eq 1 ] || { echo "api gate: the tokens differ between the runtime and the endpoint" >&2; cat "$work/chat-lines.txt"; exit 1; }
[ "$lines" -ge 3 ] || { echo "api gate: too few CHAT lines ($lines)" >&2; exit 1; }
echo "api gate: passed ($lines answers, one token sequence)"
