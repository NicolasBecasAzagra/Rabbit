#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-only
#
# Pack, on the machine that has the toolchain, everything the rented host needs
# to run the rig under KVM without building anything: the rig itself at a
# committed revision, the kernel images, the three initramfs archives and a
# SHA256SUMS file. The server then needs no Rust, no model download and no
# compiler, which is most of the paid time that a first run would otherwise take.
#
# Usage: bench/kvm/bundle.sh RABBIT_KERNEL VMLINUX OPS_CPIO INFER_CPIO AGENT_CPIO OUT.tar
#        bench/kvm/bundle.sh qwen3 RABBIT_KERNEL INFER_ELF QUANTIZE GOLDEN [AGENT_ELF [VMLINUX]] OUT.tar
#        bench/kvm/bundle.sh compare RABBIT_KERNEL INFER_ELF [Q8BENCH_ELF] OUT.tar
# The third form packs the comparison of issue 32, bench/compare/session.sh; the
# host builds the reference kernel, llama.cpp and the model. With the program of
# `make infer-q8bench` the session also runs the kernel benchmarks of
# bench/profile/kernels.sh on the host.
# The second form packs the Qwen3 session: the runtime of the guest and the two
# host tools, static x86_64 programs of `make infer`. The host downloads the
# model itself. With the agent, the session runs it on both kernels too, with
# the reference image of the bundle or with one built on the host into
# artifacts/vmlinux.
#
# Run it from a clean checkout: the commit it records is the one the rig was
# taken from, and a dirty tree would make that commit a lie.

set -eu

usage() {
    echo "usage: $0 RABBIT_KERNEL VMLINUX OPS_CPIO INFER_CPIO AGENT_CPIO OUT.tar" >&2
    echo "       $0 qwen3 RABBIT_KERNEL INFER_ELF QUANTIZE GOLDEN [AGENT_ELF [VMLINUX]] OUT.tar" >&2
    echo "       $0 compare RABBIT_KERNEL INFER_ELF [Q8BENCH_ELF] OUT.tar" >&2
    exit 2
}
if [ "${1:-}" = compare ]; then
    [ "$#" -eq 4 ] || [ "$#" -eq 5 ] || usage
elif [ "${1:-}" = qwen3 ]; then
    [ "$#" -ge 6 ] && [ "$#" -le 8 ] || usage
else
    [ "$#" -eq 6 ] || usage
fi
if [ "$1" = compare ]; then
    if [ "$#" -eq 5 ]; then
        # The microbenchmark of the Q8_0 product runs on the host too.
        set -- "rabbit-kernel=$2" "rabbit-infer.elf=$3" "rabbit-infer-q8bench=$4" "$5"
    else
        set -- "rabbit-kernel=$2" "rabbit-infer.elf=$3" "$4"
    fi
    SOURCES=bench
elif [ "$1" = qwen3 ]; then
    # What goes into artifacts/, as name=source.
    if [ "$#" -eq 8 ]; then
        set -- "rabbit-kernel=$2" "rabbit-infer.elf=$3" "rabbit-infer-quantize=$4" \
            "rabbit-infer-golden=$5" "rabbit-agent.elf=$6" "vmlinux=$7" "$8"
    elif [ "$#" -eq 7 ]; then
        set -- "rabbit-kernel=$2" "rabbit-infer.elf=$3" "rabbit-infer-quantize=$4" \
            "rabbit-infer-golden=$5" "rabbit-agent.elf=$6" "$7"
    else
        set -- "rabbit-kernel=$2" "rabbit-infer.elf=$3" "rabbit-infer-quantize=$4" \
            "rabbit-infer-golden=$5" "$6"
    fi
    # The agent probe reads the prompt and the tools of the agent.
    SOURCES="bench rabbit-agent/src/main.rs rabbit-agent/src/tools.rs"
else
    set -- "rabbit-kernel=$1" "vmlinux=$2" "ops.cpio=$3" "infer.cpio=$4" "agent.cpio=$5" "$6"
    SOURCES=bench
fi

REPO=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
cd "$REPO"
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "bundle: the working tree has uncommitted changes, commit or stash them" >&2
    exit 1
fi
COMMIT=$(git rev-parse HEAD)

count=0
for pair in "$@"; do
    count=$((count + 1))
    if [ "$count" -eq "$#" ]; then
        OUT=$pair
    elif [ ! -f "${pair#*=}" ]; then
        echo "bundle: not a file: ${pair#*=}" >&2
        exit 1
    fi
done

# macOS has shasum, Linux has sha256sum.
if command -v sha256sum >/dev/null 2>&1; then
    sum() { sha256sum "$@"; }
else
    sum() { shasum -a 256 "$@"; }
fi

STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
ROOT="$STAGE/rabbit-kvm"
mkdir -p "$ROOT/artifacts"
# The rig and its helpers, without the published datasets: they are large and
# the server does not need them.
# shellcheck disable=SC2086
git archive --format=tar HEAD $SOURCES | tar -x -C "$ROOT"
rm -rf "$ROOT/bench/results"
while [ "$#" -gt 1 ]; do
    cp "${1#*=}" "$ROOT/artifacts/${1%%=*}"
    shift
done
printf '%s\n' "$COMMIT" > "$ROOT/COMMIT"
(cd "$ROOT" && sum artifacts/* > SHA256SUMS)

tar -C "$STAGE" -cf "$OUT" rabbit-kvm
echo "bundle: $OUT"
echo "bundle: commit $COMMIT"
cat "$ROOT/SHA256SUMS"
