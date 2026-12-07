#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-only
#
# The check that runs first on the rented host, before any measurement. It
# stops, with every reason it found, when the host cannot give a trustworthy
# accelerated number, so that the paid time is not spent on a run that would
# have to be thrown away. It writes nothing outside OUT.
#
# Usage: bench/kvm/preflight.sh [OUT_DIR]      (run from the unpacked bundle)
# Environment: CPU, the guest model, default Skylake-Client as in every dataset.
#
# STAGE=qwen3 adds what the Qwen3 session needs: its tools, the CPUs it pins the
# guest to, memory, free disk, the version of QEMU and room for its initramfs
# below the limit of QEMU. It reads WORK (the directory of the model), KERNEL,
# QEMU_MEM (6G), CORES (2,3, none under tcg) and ACCEL; ACCEL=tcg is the
# rehearsal and skips the checks of KVM.

set -u

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT=${1:-"$ROOT/preflight"}
CPU=${CPU:-Skylake-Client}
QEMU=${QEMU:-qemu-system-x86_64}
STAGE=${STAGE:-}
ACCEL=${ACCEL:-kvm}
KERNEL=${KERNEL:-"$ROOT/artifacts/rabbit-kernel"}
WORK=${WORK:-$ROOT}
QEMU_MEM=${QEMU_MEM:-6G}
if [ "$ACCEL" = tcg ]; then CORES=${CORES-}; else CORES=${CORES-2,3}; fi
# The initramfs of the Q8 checkpoint stays under this: 1828227072 bytes of
# weights, computed from the shapes of the pinned config, and the files around.
INITRD_BYTES=1850000000
MIN_RAM_KIB=7500000
if [ "$ACCEL" = tcg ]; then MIN_DISK_KIB=6000000; else MIN_DISK_KIB=25000000; fi
mkdir -p "$OUT"
LOG="$OUT/preflight.log"
: > "$LOG"
failed=0

say() { printf '%s\n' "$*" | tee -a "$LOG"; }
fail() { say "FAIL: $*"; failed=1; }

say "== host =="
{ uname -srvm; lscpu 2>/dev/null | grep -E 'Model name|Vendor ID|^CPU\(s\)|Thread|Core|MHz|Virtualization|Hypervisor' || true; } | tee -a "$LOG"

# macOS, where the rehearsal runs, has no timeout.
limit() {
    if command -v timeout >/dev/null 2>&1; then
        timeout "$@"
    else
        perl -e 'alarm shift; exec @ARGV' "$@"
    fi
}

if [ "$ACCEL" = kvm ]; then
say "== virtualisation in the CPU =="
if grep -qE '(^| )(vmx|svm)( |$)' /proc/cpuinfo; then
    say "ok: the CPU advertises vmx or svm"
else
    fail "the CPU advertises neither vmx (VT-x) nor svm (AMD-V): stop and do not keep paying"
fi
if command -v systemd-detect-virt >/dev/null 2>&1; then
    kind=$(systemd-detect-virt 2>/dev/null || true)
    say "systemd-detect-virt: ${kind:-none}"
    if [ -n "$kind" ] && [ "$kind" != none ]; then
        fail "this host is itself a virtual machine ($kind): the numbers would be nested virtualisation, not bare metal"
    fi
fi

say "== /dev/kvm =="
if [ ! -e /dev/kvm ]; then
    fail "/dev/kvm does not exist (is the module loaded: sudo modprobe kvm_amd or kvm_intel)"
elif [ ! -r /dev/kvm ] || [ ! -w /dev/kvm ]; then
    fail "/dev/kvm exists but this user cannot open it: sudo usermod -aG kvm \$USER and log in again"
else
    ls -l /dev/kvm | tee -a "$LOG"
fi
fi

say "== tools =="
tools="python3"
[ "$ACCEL" = kvm ] && tools="$tools taskset sha256sum timeout"
[ -n "$STAGE" ] && tools="$tools cpio find"
[ "$STAGE" = qwen3 ] && [ "$ACCEL" = kvm ] && tools="$tools curl"
if [ "$STAGE" = qwen3 ]; then
    tools="$tools sh awk sed grep head cut tee df uname date cat sort uniq"
    tools="$tools mktemp cp mv rm chmod mkdir wc tr dirname ls"
    if [ "$ACCEL" = tcg ]; then
        [ -n "$CORES" ] && tools="$tools taskset"
        command -v sha256sum >/dev/null 2>&1 || tools="$tools shasum"
        command -v timeout >/dev/null 2>&1 || tools="$tools perl"
    fi
fi
# shellcheck disable=SC2086
for tool in "$QEMU" $tools; do
    if command -v "$tool" >/dev/null 2>&1; then
        say "ok: $tool"
    else
        fail "missing: $tool"
    fi
done
command -v "$QEMU" >/dev/null 2>&1 && "$QEMU" --version | head -1 | tee -a "$LOG"

if [ "$STAGE" = qwen3 ]; then
    say "== CPUs, memory, disk and QEMU for the Qwen3 session =="
    # One at a time: taskset accepts a list when any CPU of it exists.
    for cpu in $(printf '%s' "$CORES" | tr ',-' '  '); do
        if taskset -c "$cpu" true >/dev/null 2>&1; then
            say "ok: CPU $cpu"
        else
            fail "CPU $cpu cannot be pinned with taskset (CORES=$CORES)"
        fi
    done
    ram=$(awk '/^MemTotal:/ { print $2 }' /proc/meminfo 2>/dev/null)
    [ -n "$ram" ] || ram=$(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1024 ))
    if [ "$ram" -ge "$MIN_RAM_KIB" ]; then
        say "ok: $((ram / 1024)) MiB of memory"
        [ "$ram" -ge 12000000 ] || say "WARN: below 12 GB the reference runs in bfloat16 and the agent probe, in float32, may not fit"
    else
        fail "$((ram / 1024)) MiB of memory, the session needs 8 GB"
    fi
    mkdir -p "$WORK"
    disk=$(df -Pk "$WORK" | awk 'NR == 2 { print $4 }')
    if [ "${disk:-0}" -ge "$MIN_DISK_KIB" ]; then
        say "ok: $((disk / 1024)) MiB free in $WORK"
    else
        fail "$((${disk:-0} / 1024)) MiB free in $WORK, the session needs $((MIN_DISK_KIB / 1024)) MiB"
    fi
    if [ "$ACCEL" = kvm ]; then
        python3 -c 'import ensurepip, venv' 2>/dev/null || fail "python3 cannot make a virtual environment: install python3-venv"
        version=$("$QEMU" --version | sed -n '1s/.*version \([0-9]*\)\.\([0-9]*\).*/\1 \2/p')
        major=${version% *} minor=${version#* }
        if [ "${major:-0}" -gt 8 ] || { [ "${major:-0}" -eq 8 ] && [ "${minor:-0}" -ge 2 ]; }; then
            say "ok: QEMU $major.$minor"
        else
            fail "QEMU ${major:-?}.${minor:-?}: 8.2 or newer, the version of the published datasets"
        fi
    fi
    # An initrd of 3 GiB is above the limit of any q35 guest, so QEMU states the
    # limit and exits before it loads anything. The file is sparse.
    probe="$OUT/initrd-probe"
    python3 -c 'import sys; open(sys.argv[1], "wb").truncate(3 << 30)' "$probe"
    answer=$(limit 60 "$QEMU" -M q35 -m "$QEMU_MEM" -kernel "$KERNEL" -initrd "$probe" \
        -display none -monitor none -serial none -no-reboot 2>&1)
    python3 -c 'import sys; open(sys.argv[1], "wb").truncate(0)' "$probe"
    max=$(printf '%s\n' "$answer" | sed -n 's/.*initrd is too large.*max: \([0-9]*\).*/\1/p')
    if [ -z "$max" ]; then
        fail "QEMU did not state its initrd limit: $answer"
    elif [ "$INITRD_BYTES" -lt "$max" ]; then
        say "ok: initrd limit $max bytes with -m $QEMU_MEM, the initramfs needs about $INITRD_BYTES"
    else
        fail "initrd limit $max bytes with -m $QEMU_MEM, the initramfs needs about $INITRD_BYTES"
    fi
fi

say "== artifacts =="
if [ "$ACCEL" = tcg ] && [ ! -f "$ROOT/SHA256SUMS" ]; then
    say "skipped: a rehearsal from the checkout has no SHA256SUMS"
elif (cd "$ROOT" && sha256sum -c SHA256SUMS) >> "$LOG" 2>&1; then
    say "ok: SHA256SUMS matches the files that arrived"
else
    fail "SHA256SUMS does not match: the bundle arrived damaged, see $LOG"
fi
[ -f "$ROOT/COMMIT" ] && say "rig commit: $(cat "$ROOT/COMMIT")"

if [ "$failed" -ne 0 ]; then
    say "PREFLIGHT FAILED before the boot test: fix the lines above or stop the server"
    exit 1
fi

say "== a boot of the Rabbit kernel, accel $ACCEL, cpu $CPU =="
# The kernel exits through isa-debug-exit: status 33 is a boot that finished.
limit 120 "$QEMU" -M q35 -cpu "$CPU" -accel "$ACCEL" -m 512M \
    -kernel "$KERNEL" \
    -display none -monitor none -no-reboot -serial "file:$OUT/boot-rabbit.serial.log" \
    -device isa-debug-exit,iobase=0xf4,iosize=0x04 \
    > "$OUT/boot-rabbit.qemu.log" 2>&1
status=$?
say "qemu exit status: $status (33 means the kernel booted to the end)"
if [ -s "$OUT/boot-rabbit.qemu.log" ]; then
    say "QEMU printed this, read it: a warning about features means the guest CPU is not the model asked for"
    tee -a "$LOG" < "$OUT/boot-rabbit.qemu.log"
fi
if [ "$status" -ne 33 ]; then
    fail "the Rabbit kernel did not boot to the end under $ACCEL (status $status), see $OUT/boot-rabbit.serial.log"
fi

if [ "$failed" -ne 0 ]; then
    say "PREFLIGHT FAILED: do not start the session, send the log and decide whether to keep the server"
    exit 1
fi
say "PREFLIGHT OK"
