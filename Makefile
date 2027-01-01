# SPDX-License-Identifier: GPL-2.0-only
#
# Rabbit build entry points. Works on macOS and Linux.

CARGO ?= cargo
TOOLCHAIN := $(shell sed -n 's/^channel = "\(.*\)"/\1/p' rust-toolchain.toml)
CARGO := $(CARGO) +$(TOOLCHAIN)

TARGET := x86_64-rabbit
KERNEL_TARGET := $(TARGET).json
# The build output lives outside the repository by default: the checkout can sit
# on an exFAT volume, where the linker writes through mmap and the file system
# can leave large artifacts zeroed. Override TARGET_DIR to put it elsewhere.
TARGET_DIR ?= $(HOME)/.cache/rabbit/target
KERNEL := $(TARGET_DIR)/$(TARGET)/release/rabbit-kernel
HOST_TARGET := $(shell rustc -vV | sed -n 's/^host: //p')

# The bare-metal target has no precompiled core, so it is built from source.
# These flags stay on the command line instead of .cargo/config.toml to keep
# the host toolchain usable for `cargo test` and `cargo clippy`.
KERNEL_FLAGS := --target $(KERNEL_TARGET) \
	--target-dir $(TARGET_DIR) \
	-Z build-std=core,alloc,compiler_builtins \
	-Z build-std-features=compiler-builtins-mem

# The kernel binary is `no_std` + `no_main`: it cannot be built as a host test
# target and is excluded from the host runs. The same goes for the loader
# binary, which embeds the kernel; its library part is tested on its own below.
HOST_ONLY := --exclude rabbit-kernel --exclude rabbit-uefi

# The UEFI loader is a PE32+ application for the firmware target, built from
# source like the kernel. The artifact is x86_64-unknown-uefi/release/rabbit-uefi.efi.
UEFI_TARGET := x86_64-unknown-uefi
UEFI_FLAGS := --target $(UEFI_TARGET) \
	--target-dir $(TARGET_DIR)/uefi \
	-Z build-std=core,compiler_builtins \
	-Z build-std-features=compiler-builtins-mem
UEFI_EFI := $(TARGET_DIR)/uefi/$(UEFI_TARGET)/release/rabbit-uefi.efi

# The user program is a separate workspace and a normal Rust program built
# against the standard library of the Linux musl target. That target is
# precompiled, so no `-Z build-std` is needed and no C toolchain is involved:
# rust-lld links the static position independent executable. The kernel embeds
# the copy in rabbit-userland/rabbit-userland.elf, so it must be built first.
USER_TARGET := x86_64-unknown-linux-musl
USERLAND_ELF := rabbit-userland/rabbit-userland.elf
USERLAND_RUSTFLAGS := -Z unstable-options -C linker=rust-lld -C linker-flavor=gnu-lld
USERLAND_FLAGS := --manifest-path rabbit-userland/Cargo.toml \
	--target $(USER_TARGET) \
	--target-dir $(TARGET_DIR)/userland

# The benchmark workload is a second standard library program, built exactly
# like the userland one. The rig puts the copy into an uncompressed cpio
# archive instead of linking it into the kernel.
BENCH_ELF := rabbit-bench/rabbit-bench.elf
BENCH_FLAGS := --manifest-path rabbit-bench/Cargo.toml \
	--target $(USER_TARGET) \
	--target-dir $(TARGET_DIR)/bench

# The POSIX suite: a static C program that prints what it observes. The CI runs it
# on Linux too and compares the two outputs (issue 16).
POSIX_DIR := $(TARGET_DIR)/posix

posix:
	sh rabbit-posix/build.sh $(POSIX_DIR)

# A shell in the guest, typed at through the serial line or a keyboard. `exit` ends it. The
# line is given `signal=off` so that Ctrl+C goes to the guest and not to QEMU.
SHELL_COMMAND = $(QEMU) -M q35 -cpu Skylake-Client -smp $(SMP) -m $(or $(QEMU_MEM),512M) \
	-kernel $(KERNEL) -initrd $(POSIX_DIR)/initramfs.cpio \
	-append "rabbit.tty$(if $(KBD), rabbit.kbd=$(KBD)) -- shell" -display none -no-reboot \
	-chardev stdio,id=line,signal=off -serial chardev:line \
	-device isa-debug-exit,iobase=0xf4,iosize=0x04

SHELL_ROOT ?= $(POSIX_DIR)/root

shell-image: build posix
	@mkdir -p $(POSIX_DIR)/tmp
	@TMPDIR=$(POSIX_DIR)/tmp EXTRA_DIR=$(SHELL_ROOT) \
		sh bench/mkinitramfs.sh $(POSIX_DIR)/initramfs.cpio $(POSIX_DIR)/posix

shell: shell-image
	@$(SHELL_COMMAND) -monitor none; status=$$?; [ $$status -eq 33 ] || { echo "unexpected QEMU exit status $$status"; exit 1; }

# The same twice: with the keyboard of the machine, PS/2, and with one on USB,
# which the monitor then types at. The one on USB is on the second controller,
# after three mice and a hub, and that controller has a single pair of slots, one
# of them the hub's: it is found only if the slots of the mice are given back.
USB_CROWD := -device qemu-xhci,id=first -device usb-mouse,bus=first.0 \
	-device nec-usb-xhci,id=second,slots=2,p2=8 -device usb-mouse,bus=second.0 \
	-device usb-mouse,bus=second.0 -device usb-mouse,bus=second.0 \
	-device usb-hub,bus=second.0 -device usb-kbd,bus=second.0
run-shell: shell-image
	@python3 bench/shell-test.py $(POSIX_DIR)/monitor.sock \
		$(SHELL_COMMAND) -monitor unix:$(POSIX_DIR)/monitor.sock,server=on,wait=off
	@python3 bench/shell-test.py $(POSIX_DIR)/monitor.sock \
		$(SHELL_COMMAND) $(USB_CROWD) \
		-monitor unix:$(POSIX_DIR)/monitor.sock,server=on,wait=off

# Keyboards behind hubs, plugged and unplugged while the shell runs. No PS/2
# keyboard, so what is typed can only come through USB; the controller has few
# slots, so that one kept by mistake is missed.
run-usb-hub: shell-image
	@python3 bench/usb-test.py $(POSIX_DIR)/usb-monitor.sock \
		$(SHELL_COMMAND) -machine i8042=off \
		-device nec-usb-xhci,id=xhci,slots=4,p2=8,p3=8 \
		-monitor unix:$(POSIX_DIR)/usb-monitor.sock,server=on,wait=off

# The image of a stick that boots into the shell, for a machine with UEFI. Write
# it to a stick with `dd`: it destroys what the stick holds.
USB_DIR := $(TARGET_DIR)/usb
USB_IMAGE := $(USB_DIR)/rabbit.img

usb: uefi shell-image
	@mkdir -p $(USB_DIR)
	@python3 bench/mkimage.py $(USB_IMAGE) --efi $(UEFI_EFI) \
		--initramfs $(POSIX_DIR)/initramfs.cpio --cmdline "rabbit.tty$(if $(KBD), rabbit.kbd=$(KBD)) -- shell" \
		$(if $(USB_SIZE),--size-mib $(USB_SIZE))
	@echo "image: $(USB_IMAGE)"

# The same image booted as a machine would: by UEFI, from a stick on USB, typed
# at on a keyboard on USB.
run-usb: usb
	@test -n "$(OVMF_CODE)" -a -n "$(OVMF_VARS)" || { echo "no OVMF firmware found"; exit 1; }
	@cp $(OVMF_VARS) $(USB_DIR)/vars.fd
	@python3 bench/shell-test.py $(USB_DIR)/monitor.sock $(QEMU) -M q35 -cpu Skylake-Client -m 1G \
		-drive if=pflash,format=raw,readonly=on,file=$(OVMF_CODE) \
		-drive if=pflash,format=raw,file=$(USB_DIR)/vars.fd \
		-device qemu-xhci -drive if=none,id=stick,format=raw,file=$(USB_IMAGE) \
		-device usb-storage,drive=stick -device usb-kbd \
		-display none -serial stdio \
		-monitor unix:$(USB_DIR)/monitor.sock,server=on,wait=off \
		-device isa-debug-exit,iobase=0xf4,iosize=0x04

# The shell with models in it, for `ask`. MODELS names those of
# bench/models.json, or folders with your own; the first is the one in use.
MODELS ?= qwen3 smollm2
ASK_DIR := $(TARGET_DIR)/ask

ask-root: posix agent
	rm -rf $(ASK_DIR)/root
	mkdir -p $(ASK_DIR)/root
	cp -R $(POSIX_DIR)/root/. $(ASK_DIR)/root/
	python3 bench/models.py stage $(ASK_DIR)/root $(MODELS)
	cp $(AGENT_ELF) $(ASK_DIR)/root/ask

# The image to write to a stick: the shell, `ask` and the models, in as much
# room as they take and a little more.
image: ask-root
	@$(MAKE) --no-print-directory usb SHELL_ROOT=$(ASK_DIR)/root \
		USB_SIZE=$$(($$(du -sm $(ASK_DIR)/root | cut -f1) + 64))

# Ask which models, then build the image with them.
menu:
	@chosen=$$(python3 bench/models.py menu) && $(MAKE) --no-print-directory image MODELS="$$chosen"

# The same shell with the models, in QEMU on this terminal.
chat: ask-root
	@$(MAKE) --no-print-directory shell SHELL_ROOT=$(ASK_DIR)/root QEMU_MEM=$(or $(QEMU_MEM),2G)

# Ask the model two questions in the shell, the second about the first.
run-ask:
	@$(MAKE) --no-print-directory ask-root MODELS=smollm2
	@$(MAKE) --no-print-directory shell-image SHELL_ROOT=$(ASK_DIR)/root
	@python3 bench/ask-test.py $(SHELL_COMMAND) -m 1G -monitor none

run-posix: build posix
	@mkdir -p $(POSIX_DIR)/tmp
	@TMPDIR=$(POSIX_DIR)/tmp EXTRA_DIR=$(POSIX_DIR)/root \
		sh bench/mkinitramfs.sh $(POSIX_DIR)/initramfs.cpio $(POSIX_DIR)/posix
	@$(QEMU) -M q35 -cpu Skylake-Client -m $(or $(QEMU_MEM),512M) \
		-kernel $(KERNEL) -initrd $(POSIX_DIR)/initramfs.cpio \
		-device virtio-net-pci,netdev=n0 -netdev user,id=n0,restrict=on \
		-display none -monitor none -no-reboot \
		-serial file:$(POSIX_DIR)/serial.log \
		-device isa-debug-exit,iobase=0xf4,iosize=0x04; status=$$?; \
	cat $(POSIX_DIR)/serial.log; \
	[ $$status -eq 33 ] || { echo "unexpected QEMU exit status $$status"; exit 1; }; \
	tr -d '\r' < $(POSIX_DIR)/serial.log | grep -o 'POSIX .*' > $(POSIX_DIR)/rabbit.txt; \
	grep -qx 'POSIX done' $(POSIX_DIR)/rabbit.txt || { echo "the suite did not finish"; exit 1; }; \
	echo "POSIX suite OK"

# Random system calls from forked children, inside Rabbit (rabbit-posix/fuzz.c). The
# kernel must still be there at the end. SEED and ROUNDS choose the run.
SEED ?= 1
ROUNDS ?= 300
FUZZ_CPUS ?= 4

run-fuzz: build posix
	@mkdir -p $(POSIX_DIR)/tmp
	@TMPDIR=$(POSIX_DIR)/tmp EXTRA_DIR=$(POSIX_DIR)/root \
		sh bench/mkinitramfs.sh $(POSIX_DIR)/initramfs.cpio $(POSIX_DIR)/posix
	@$(QEMU) -M q35 -cpu Skylake-Client -m 512M -smp $(FUZZ_CPUS) \
		-kernel $(KERNEL) -initrd $(POSIX_DIR)/initramfs.cpio -append "-- fuzz $(SEED) $(ROUNDS)" \
		-display none -monitor none -no-reboot \
		-serial file:$(POSIX_DIR)/fuzz.log \
		-device isa-debug-exit,iobase=0xf4,iosize=0x04; status=$$?; \
	grep -a "POSIX fuzz" $(POSIX_DIR)/fuzz.log | tail -3; \
	[ $$status -eq 33 ] || { tail -40 $(POSIX_DIR)/fuzz.log; echo "unexpected QEMU exit status $$status"; exit 1; }; \
	grep -q "POSIX fuzz done" $(POSIX_DIR)/fuzz.log || { echo "the fuzzer did not finish"; exit 1; }; \
	echo "fuzz OK seed=$(SEED) rounds=$(ROUNDS)"

# A program that takes all the memory and then asks the kernel for things that need
# memory of its own: the answers may be errors, the kernel must stay.
run-hog: build posix
	@mkdir -p $(POSIX_DIR)/tmp
	@TMPDIR=$(POSIX_DIR)/tmp EXTRA_DIR=$(POSIX_DIR)/root \
		sh bench/mkinitramfs.sh $(POSIX_DIR)/initramfs.cpio $(POSIX_DIR)/posix
	@$(QEMU) -M q35 -cpu Skylake-Client -m 256M \
		-kernel $(KERNEL) -initrd $(POSIX_DIR)/initramfs.cpio -append "-- hog" \
		-display none -monitor none -no-reboot \
		-serial file:$(POSIX_DIR)/hog.log \
		-device isa-debug-exit,iobase=0xf4,iosize=0x04; status=$$?; \
	grep -a "POSIX fuzz hog\|allocation FAILED" $(POSIX_DIR)/hog.log; \
	[ $$status -eq 33 ] || { tail -30 $(POSIX_DIR)/hog.log; echo "unexpected QEMU exit status $$status"; exit 1; }; \
	grep -q "POSIX fuzz hog done" $(POSIX_DIR)/hog.log || { echo "the program did not finish"; exit 1; }; \
	echo "hog OK: the kernel answered errors with no memory left"

# The network client is a third standard library program, built exactly like the
# workload. The rig packs it into its own initramfs next to the configuration
# that names the server, so the same bytes run on both kernels.
NETCLIENT_ELF := rabbit-netclient/rabbit-netclient.elf
NETCLIENT_FLAGS := --manifest-path rabbit-netclient/Cargo.toml \
	--target $(USER_TARGET) \
	--target-dir $(TARGET_DIR)/netclient

# The stream client is the fourth program of the network measurement: the same
# shape as the datagram client, over a stream socket instead. It has its own
# archive per run, because the server of the run answers on its own port.
NETSTREAM_ELF := rabbit-netstream/rabbit-netstream.elf
NETSTREAM_FLAGS := --manifest-path rabbit-netstream/Cargo.toml \
	--target $(USER_TARGET) \
	--target-dir $(TARGET_DIR)/netstream

# The inference runtime is a fourth standard library program, built exactly like
# the workload. Its synthetic model, vocabulary and config are packed into the
# same kind of initramfs, so the kernel runs it unmodified.
INFER_DIR := rabbit-infer
INFER_ELF := $(INFER_DIR)/rabbit-infer.elf
INFER_TARGET_DIR := $(TARGET_DIR)/infer
INFER_FLAGS := --manifest-path $(INFER_DIR)/Cargo.toml \
	--target $(USER_TARGET) \
	--target-dir $(INFER_TARGET_DIR)
INFER_MODEL_DIR := $(TARGET_DIR)/infer-model
INFER_INITRAMFS := $(INFER_DIR)/initramfs.cpio

# The agent is a fourth standard library program, built like the runtime and
# packed with the same model so the rig runs the same bytes on both kernels.
AGENT_DIR := rabbit-agent
AGENT_ELF := $(AGENT_DIR)/rabbit-agent.elf
AGENT_TARGET_DIR := $(TARGET_DIR)/agent
AGENT_FLAGS := --manifest-path $(AGENT_DIR)/Cargo.toml \
	--target $(USER_TARGET) \
	--target-dir $(AGENT_TARGET_DIR)
AGENT_INITRAMFS := $(AGENT_DIR)/initramfs.cpio
# The archive of the network gate carries the same model and the endpoint of the
# server of the run, which neither kernel passes to its init as an argument. The
# variables are `?=` so the rig overrides them from the environment.
AGENT_NET_INITRAMFS ?= $(AGENT_DIR)/initramfs-net.cpio

# The quantized checkpoint: the width, the directory it is read from and the
# directory it is written to.
QUANT_BITS ?= 8
QUANT_IN ?= $(INFER_MODEL_DIR)
QUANT_OUT ?= $(TARGET_DIR)/model-quant
AGENT_NET_STAGE ?= $(TARGET_DIR)/agent-net
AGENT_NET_ADDRESS ?= 10.0.2.2
AGENT_NET_PORT ?= 9999
AGENT_NET_HTTP_PORT ?= 9998
AGENT_NET_PATH ?= /agent
AGENT_NET_SELFTEST ?= 1

# The reader of the cpio archive of the initramfs is a crate of its own, like
# the other programs that are not the kernel.
INITRAMFS_DIR := rabbit-initramfs

# The protocols of the network path are a crate of their own too, but they are
# not a program: the kernel depends on them, so they are built for the kernel
# target, and their tests run on the host.
NET_DIR := rabbit-net

# The protocol of the agent's HTTP client is a crate of the same kind: pure, no
# dependency, built for the kernel target and tested on the host. The agent
# depends on it, so it is built by the agent target too.
HTTP_DIR := rabbit-http

QEMU ?= qemu-system-x86_64
# Number of processors for the multiprocessor boot.
SMP ?= 4
# Memory of the guest. Empty means the default of the boot target.
QEMU_MEM ?=
QEMU_FLAGS = -M q35 -m $(or $(QEMU_MEM),512M) \
	-kernel $(KERNEL) \
	-display none -monitor none -no-reboot \
	-serial stdio \
	-device isa-debug-exit,iobase=0xf4,iosize=0x04

.PHONY: all build uefi run run-big-memory posix run-posix run-hog shell shell-image run-shell usb run-usb ask-root image menu chat run-ask run-device-msix run-uefi-device-memory run-device-memory run-device run-iommu run-nvme-iommu run-listen-iommu print-iommu-device run-uefi run-uefi-user run-nvme run-listen run-listen-backlog run-serve-mcp run-serve-api run-uefi-nvme infer-disk run-smp run-smp-user test fmt fmt-check clippy clippy-host check clean userland bench netclient netstream print-kernel-path infer infer-model infer-initramfs infer-gguf-initramfs matvec-check-initramfs matvec-check matvec-check-run matvec-check-gguf-gate infer-qwen3-initramfs infer-qwen3-archive infer-qwen3 infer-qwen3-run infer-big-dummy agent agent-initramfs agent-net-initramfs run-infer quantize run-store run-image run-device-bridge run-nvme-bridge run-device-unity run-device-alias run-uefi-screen run-uefi-occupied run-fuzz run-uefi-no-pit run-x2apic run-usb-hub

# The path of the built kernel, so the CI does not have to repeat it.
print-kernel-path:
	@echo $(KERNEL)

all: build

# The kernel embeds the user program, so it is always built first. The copy
# into the repository is what the kernel embeds: the linker writes through
# mmap, which is not reliable on every file system, while a plain copy is.
# The user programs are standard library programs for Linux musl, so the
# precompiled standard library of that target has to exist for the pinned
# toolchain. Installing it here means a fresh machine builds without a manual
# step. Without rustup the toolchain has to bring that library itself, and cargo
# says so if it does not.
musl-std:
	@! command -v rustup >/dev/null 2>&1 || \
		rustup target list --installed --toolchain $(TOOLCHAIN) | grep -qx $(USER_TARGET) || \
		rustup target add --toolchain $(TOOLCHAIN) $(USER_TARGET)

userland: musl-std
	RUSTFLAGS="$(USERLAND_RUSTFLAGS)" $(CARGO) build --release $(USERLAND_FLAGS)
	cp $(TARGET_DIR)/userland/$(USER_TARGET)/release/rabbit-userland $(USERLAND_ELF)

# Static workload binary for the benchmark rig.
# The features of the workload. The CI builds it with "small" so that the boot
# with the initramfs finishes in time under emulation.
BENCH_FEATURES ?=

bench:
	RUSTFLAGS="$(USERLAND_RUSTFLAGS)" $(CARGO) build --release $(BENCH_FLAGS) $(if $(BENCH_FEATURES),--features $(BENCH_FEATURES),)
	cp $(TARGET_DIR)/bench/$(USER_TARGET)/release/rabbit-bench $(BENCH_ELF)

# Static network client for the rig and for the gate of the pipeline. The rig
# packs it with the configuration that names the server, so the archive is built
# per run and not here.
netclient: musl-std
	RUSTFLAGS="$(USERLAND_RUSTFLAGS)" $(CARGO) build --release $(NETCLIENT_FLAGS)
	cp $(TARGET_DIR)/netclient/$(USER_TARGET)/release/rabbit-netclient $(NETCLIENT_ELF)

# Static stream client for the rig and for the gate of the pipeline. The archive
# is built per run, like the one of the datagram client, because the port of the
# server belongs to the run.
netstream: musl-std
	RUSTFLAGS="$(USERLAND_RUSTFLAGS)" $(CARGO) build --release $(NETSTREAM_FLAGS)
	cp $(TARGET_DIR)/netstream/$(USER_TARGET)/release/rabbit-netstream $(NETSTREAM_ELF)

# The inference runtime, built with the same rust-lld recipe as the workload so
# the same bytes can run on Rabbit and on mainline Linux.
infer: musl-std
	RUSTFLAGS="$(USERLAND_RUSTFLAGS)" $(CARGO) build --release $(INFER_FLAGS)
	cp $(INFER_TARGET_DIR)/$(USER_TARGET)/release/rabbit-infer $(INFER_ELF)

# The microbenchmark of the Q8_0 product as a static program, for the rented
# host of the comparison, where it runs next to the one of ggml
# (bench/profile/kernels.sh).
INFER_Q8BENCH_ELF := $(INFER_DIR)/rabbit-infer-q8bench.elf
infer-q8bench: musl-std
	RUSTFLAGS="$(USERLAND_RUSTFLAGS)" $(CARGO) build --release $(INFER_FLAGS) --bin rabbit-infer-q8bench
	cp $(INFER_TARGET_DIR)/$(USER_TARGET)/release/rabbit-infer-q8bench $(INFER_Q8BENCH_ELF)

# The synthetic model is a development tool, built and run on the host. Its
# output lives outside the repository with the rest of the build products.
# The tool that writes a quantized checkpoint. It reads the directory of a
# checkpoint and writes another one, and it prints the digest of what it
# wrote. The width is a variable, so the same command makes the four bit and
# the eight bit form.
quantize:
	$(CARGO) run --release --manifest-path $(INFER_DIR)/Cargo.toml \
		--target $(HOST_TARGET) --target-dir $(TARGET_DIR)/infer-host \
		--bin rabbit-infer-quantize -- --bits $(QUANT_BITS) \
		--in "$(QUANT_IN)" --out "$(QUANT_OUT)"

# The development model. It is written into the directory of the model, and it
# must never be written over a checkpoint that somebody downloaded: the
# directory is the only copy of that checkpoint. The target refuses to write
# into a directory that already holds a checkpoint with more than a megabyte,
# which is what a real one weighs and what the development one does not.
infer-model:
	@if [ -d "$(INFER_MODEL_DIR)" ] && \
		[ "$$(wc -c < "$(INFER_MODEL_DIR)/model.safetensors" 2>/dev/null || echo 0)" -gt 1048576 ]; then \
		echo "infer-model: $(INFER_MODEL_DIR) holds a real checkpoint, not writing over it"; \
	else \
		$(CARGO) run --release --manifest-path $(INFER_DIR)/Cargo.toml \
			--target $(HOST_TARGET) --target-dir $(TARGET_DIR)/infer-host \
			--bin rabbit-infer-gen -- --out $(INFER_MODEL_DIR); \
	fi

# One uncompressed cpio archive carrying the runtime at /bench and /init, plus
# the model, vocabulary and config the runtime opens by path.
infer-initramfs: infer infer-model
	EXTRA_DIR=$(INFER_MODEL_DIR) bench/mkinitramfs.sh $(INFER_INITRAMFS) $(INFER_ELF)

# The same runtime with the same synthetic weights as a GGUF file and no
# safetensors file. The model is written and staged under TARGET_DIR, never in
# INFER_MODEL_DIR, which can hold a real checkpoint.
INFER_GGUF_MODEL := $(TARGET_DIR)/infer-gguf/model
INFER_GGUF_STAGE := $(TARGET_DIR)/infer-gguf/stage
INFER_GGUF_INITRAMFS := $(INFER_DIR)/initramfs-gguf.cpio

infer-gguf-initramfs: infer
	$(CARGO) run --release --manifest-path $(INFER_DIR)/Cargo.toml \
		--target $(HOST_TARGET) --target-dir $(TARGET_DIR)/infer-host \
		--bin rabbit-infer-gen -- --out $(INFER_GGUF_MODEL) --gguf
	rm -rf $(INFER_GGUF_STAGE)
	mkdir -p $(INFER_GGUF_STAGE)
	cp $(INFER_GGUF_MODEL)/model.gguf $(INFER_GGUF_MODEL)/vocab.json \
		$(INFER_GGUF_MODEL)/config.json $(INFER_GGUF_STAGE)/
	EXTRA_DIR=$(INFER_GGUF_STAGE) bench/mkinitramfs.sh $(INFER_GGUF_INITRAMFS) $(INFER_ELF)

# The same runtime with the same GGUF model, but the model sits on an NVMe disk
# and the initramfs carries only the program (issue 27): the runtime finds no
# model at the root, takes /disk, and reads the file from the drive.
INFER_DISK_DIR := $(TARGET_DIR)/infer-disk

infer-disk: infer-gguf-initramfs build
	@rm -rf $(INFER_DISK_DIR) && mkdir -p $(INFER_DISK_DIR)
	@sh bench/mkdisk.sh $(INFER_DISK_DIR)/disk.img $(INFER_GGUF_STAGE)
	@TMPDIR=$(INFER_DISK_DIR) sh bench/mkinitramfs.sh $(INFER_DISK_DIR)/initramfs.cpio $(INFER_ELF)
	@$(QEMU) -M q35 -cpu Skylake-Client -m 1024M \
		-kernel $(KERNEL) -initrd $(INFER_DISK_DIR)/initramfs.cpio \
		-drive file=$(INFER_DISK_DIR)/disk.img,if=none,id=nvm,format=raw,readonly=on \
		-device nvme,serial=rabbit,drive=nvm \
		-display none -monitor none -no-reboot \
		-serial file:$(INFER_DISK_DIR)/serial.log \
		-device isa-debug-exit,iobase=0xf4,iosize=0x04; status=$$?; \
	cat $(INFER_DISK_DIR)/serial.log; \
	[ $$status -eq 33 ] || { echo "unexpected QEMU exit status $$status"; exit 1; }; \
	grep -q "^INFER root source=disk path=/disk" $(INFER_DISK_DIR)/serial.log || { echo "the model did not come from the disk"; exit 1; }; \
	grep -q "^INFER model=/disk/model.gguf weights=F32 " $(INFER_DISK_DIR)/serial.log || { echo "no INFER model line"; exit 1; }; \
	grep -q "^INFER OK" $(INFER_DISK_DIR)/serial.log || { echo "no INFER OK"; exit 1; }; \
	echo "model read from the NVMe disk"

# The capability to listen: the agent accepts one connection from outside the
# guest under a policy that lists one port (issue 18).
LISTEN_DIR := $(TARGET_DIR)/listen

run-listen: agent build
	@mkdir -p $(LISTEN_DIR)
	@rm -f $(LISTEN_DIR)/iommu.trace
	@sh bench/mkinitramfs.sh $(LISTEN_DIR)/initramfs.cpio $(AGENT_ELF)
	@sh bench/listen/gate.sh $(KERNEL) $(LISTEN_DIR)/initramfs.cpio $(LISTEN_DIR)

# The backlog of a listener, against frames written by hand: half done
# handshakes, another subnet and a close.
run-listen-backlog: build
	@sh bench/listen/backlog.sh $(KERNEL) $(LISTEN_DIR)/backlog

# The HTTP transport of the Model Context Protocol: the agent serves /mcp on a port
# that QEMU forwards, and a client of the host checks the rules of the transport.
# SDK=--sdk uses the official `mcp` Python package as the client instead.
SERVE_DIR := $(TARGET_DIR)/serve

run-serve-mcp: agent build
	@mkdir -p $(SERVE_DIR)
	@sh bench/mkinitramfs.sh $(SERVE_DIR)/initramfs.cpio $(AGENT_ELF)
	@sh bench/serve/gate.sh $(KERNEL) $(SERVE_DIR)/initramfs.cpio $(SERVE_DIR) $(SDK)

# The chat endpoint of the API of OpenAI: the agent serves the model of the
# initramfs, a client of the host asks it, and the tokens are compared with those of
# the runtime called directly (issue 36). Pass LIBRARY=--library for the `openai`
# package too.
API_DIR := $(TARGET_DIR)/api

run-serve-api: agent-initramfs build
	@mkdir -p $(API_DIR)
	@sh bench/serve/api-gate.sh $(KERNEL) $(AGENT_INITRAMFS) $(API_DIR) $(LIBRARY)

# The tool calling agent over the runtime, built with the same rust-lld recipe
# and packed with the same model. The default task reads /vocab.json from the
# initramfs, so the archive carries the runtime files unchanged.
agent: musl-std
	RUSTFLAGS="$(USERLAND_RUSTFLAGS)" $(CARGO) build --release $(AGENT_FLAGS)
	cp $(AGENT_TARGET_DIR)/$(USER_TARGET)/release/rabbit-agent $(AGENT_ELF)

agent-initramfs: agent infer-model
	EXTRA_DIR=$(INFER_MODEL_DIR) bench/mkinitramfs.sh $(AGENT_INITRAMFS) $(AGENT_ELF)

# The archive of the agent with the endpoint of the server of this run. The
# address and the port reach the program through a file because neither kernel
# passes arguments to the program it starts as init. `selftest=1` makes the
# agent prove the network tool before it asks the model, which is what the gate
# needs when the model is the synthetic one.
agent-net-initramfs: agent
	rm -rf $(AGENT_NET_STAGE)
	mkdir -p $(AGENT_NET_STAGE)
	cp -R $(INFER_MODEL_DIR)/. $(AGENT_NET_STAGE)/
	printf 'address=%s\nport=%s\nhttp_port=%s\nscheme=http\npath=%s\nselftest=%s\n' \
		'$(AGENT_NET_ADDRESS)' '$(AGENT_NET_PORT)' '$(AGENT_NET_HTTP_PORT)' \
		'$(AGENT_NET_PATH)' '$(AGENT_NET_SELFTEST)' \
		> $(AGENT_NET_STAGE)/net.conf
	EXTRA_DIR=$(AGENT_NET_STAGE) bench/mkinitramfs.sh $(AGENT_NET_INITRAMFS) $(AGENT_ELF)

run-infer: infer-initramfs build
	@$(QEMU) -M q35 -m $(or $(QEMU_MEM),512M) \
		-kernel $(KERNEL) -initrd $(INFER_INITRAMFS) \
		-append console=ttyS0 \
		-display none -monitor none -no-reboot \
		-serial stdio \
		-device isa-debug-exit,iobase=0xf4,iosize=0x04; status=$$?; \
	if [ $$status -eq 33 ]; then \
		echo "boot OK (QEMU exit status 33)"; \
	else \
		echo "unexpected QEMU exit status $$status"; exit 1; \
	fi

# The runtime with a Qwen3 model root in the Q8 format, which `make quantize`
# writes from the checkpoint of bench/fetch-qwen3.sh. The archive holds a copy
# of the weights, so it and its temporary files stay under TARGET_DIR.
QWEN3_MODEL_DIR ?= $(TARGET_DIR)/model-qwen3-q8
QWEN3_TOKENIZER_DIR ?= $(HOME)/.cache/rabbit/qwen3-tokenizer
QWEN3_DIR ?= $(TARGET_DIR)/infer-qwen3
QWEN3_CPU ?= Skylake-Client
QWEN3_INITRAMFS = $(QWEN3_DIR)/initramfs.cpio
QWEN3_LOG = $(QWEN3_DIR)/serial.log
QWEN3_FILES := config.json generation_config.json vocab.json tokenizer_config.json model.safetensors

infer-qwen3-initramfs: infer
	@$(MAKE) --no-print-directory infer-qwen3-archive

# The archive alone, with the runtime that is already built.
infer-qwen3-archive:
	@for file in $(QWEN3_FILES); do \
		test -f "$(QWEN3_MODEL_DIR)/$$file" || { echo "infer-qwen3: $(QWEN3_MODEL_DIR)/$$file is missing"; exit 1; }; \
	done
	mkdir -p "$(QWEN3_DIR)/stage" "$(QWEN3_DIR)/tmp"
	for file in $(QWEN3_FILES); do ln -sf "$(abspath $(QWEN3_MODEL_DIR))/$$file" "$(QWEN3_DIR)/stage/$$file"; done
	TMPDIR="$(QWEN3_DIR)/tmp" EXTRA_DIR="$(QWEN3_DIR)/stage" bench/mkinitramfs.sh $(QWEN3_INITRAMFS) $(INFER_ELF)

infer-qwen3: build infer-qwen3-initramfs
	@$(MAKE) --no-print-directory infer-qwen3-run

# The boot and its gates alone, on the archive that was built. The weights have
# to be pinned, with large pages.
infer-qwen3-run:
	@$(QEMU) -M q35 -cpu $(QWEN3_CPU) -m $(or $(QEMU_MEM),6G) \
		-kernel $(KERNEL) -initrd $(QWEN3_INITRAMFS) \
		-append console=ttyS0 \
		-display none -monitor none -no-reboot \
		-serial file:$(QWEN3_LOG) \
		-device isa-debug-exit,iobase=0xf4,iosize=0x04; status=$$?; \
	tr -d '\r' < $(QWEN3_LOG); \
	if [ $$status -ne 33 ]; then \
		echo "unexpected QEMU exit status $$status"; exit 1; \
	fi; \
	if ! tr -d '\r' < $(QWEN3_LOG) | grep -qx 'INFER OK'; then \
		echo "infer-qwen3: no INFER OK line"; exit 1; \
	fi; \
	if ! tr -d '\r' < $(QWEN3_LOG) | grep -Eq '^INFER pinned bytes=[1-9][0-9]* .*large_blocks=[1-9]'; then \
		echo "infer-qwen3: the weights were not pinned with large blocks"; exit 1; \
	fi; \
	echo "infer-qwen3 OK (QEMU exit status 33)"

# The same boot with a synthetic model of the Qwen3 layout, 16 of the 28 layers,
# about 1.2 GB in Q8, and the real tokenizer files. The golden tokens are decoded
# on the host from the same files and written into config.json, so the guest
# fails on any other token. The BF16 source of about 2.3 GB stays in BIG_DIR.
BIG_DIR ?= $(TARGET_DIR)/infer-big-dummy
BIG_SHAPE := --hidden 2048 --layers 16 --heads 16 --kv-heads 8 --ffn 6144 --vocab 151936

infer-big-dummy: build
	$(CARGO) run --release --manifest-path $(INFER_DIR)/Cargo.toml \
		--target $(HOST_TARGET) --target-dir $(TARGET_DIR)/infer-host \
		--bin rabbit-infer-gen -- --out $(BIG_DIR)/bf16 --qwen3 $(BIG_SHAPE)
	cp $(QWEN3_TOKENIZER_DIR)/vocab.json $(QWEN3_TOKENIZER_DIR)/merges.txt \
		$(QWEN3_TOKENIZER_DIR)/tokenizer_config.json $(BIG_DIR)/bf16/
	$(MAKE) --no-print-directory quantize QUANT_BITS=8 QUANT_IN=$(BIG_DIR)/bf16 QUANT_OUT=$(BIG_DIR)/q8
	$(CARGO) run --release --manifest-path $(INFER_DIR)/Cargo.toml \
		--target $(HOST_TARGET) --target-dir $(TARGET_DIR)/infer-host \
		--bin rabbit-infer-golden -- --root $(BIG_DIR)/q8 8 > $(BIG_DIR)/golden.txt
	tokens=$$(sed -n 's/^ROOT .* tokens=//p' $(BIG_DIR)/golden.txt); test -n "$$tokens" && \
		sed "s/}$$/,\"expected_tokens\":[$$tokens]}/" $(BIG_DIR)/q8/config.json > $(BIG_DIR)/config.json && \
		mv $(BIG_DIR)/config.json $(BIG_DIR)/q8/config.json
	$(MAKE) --no-print-directory infer-qwen3-archive QWEN3_MODEL_DIR=$(BIG_DIR)/q8 QWEN3_DIR=$(BIG_DIR)
	$(MAKE) --no-print-directory infer-qwen3-run QWEN3_DIR=$(BIG_DIR) QEMU_MEM=$(or $(QEMU_MEM),3G)
	@native=$$(sed -n 's/^ROOT .* tokens=//p' $(BIG_DIR)/golden.txt); \
	guest=$$(tr -d '\r' < $(BIG_DIR)/serial.log | sed -n 's/^INFER tokens //p' | tr ' ' ','); \
	if [ "$$guest" != "$$native" ]; then \
		echo "infer-big-dummy: guest tokens $$guest differ from native tokens $$native"; exit 1; \
	fi; \
	echo "infer-big-dummy OK: guest tokens equal native tokens $$native"

# The self-check of the vector kernels and of the decoder on every path. It is
# a second program of the inference crate, packed alone into an initramfs of
# the same kind, so Rabbit runs it as init on the processor of the guest. It
# checks the eight and four bit products bit for bit, and then decodes whole
# prompts with the synthetic model, in bfloat16 and in the Q8 and Q4 copies
# the repository's own quantizer writes from it, and compares the greedy tokens
# and the logits of every path with the scalar one. It also proves the GGUF
# reader: the synthetic weights are written as a GGUF `llama` file with the rows
# of the query and key projections permuted as the llama.cpp converter does (and
# once more without the permutation), the checkpoint runs with the split half
# RoPE and the GGUF file with adjacent pairs, and the two must decode the same
# tokens while the two wrong readings of the GGUF file must not. The model is the synthetic
# development model, written under MATVEC_DIR and not taken from INFER_MODEL_DIR,
# which can hold a real checkpoint far too large for the emulated guest. The
# outputs live outside the repository. MATVEC_CPU picks the processor model, for
# example `Skylake-Client,-avx2,-fma` to leave the AVX2 path out; then pass
# MATVEC_REQUIRE="scalar sse2" too, or the gate fails on the missing avx2 lines.
# The OK line of the log must be exactly the one MATVEC_REQUIRE implies: the
# required paths as checked and every other path of MATVEC_ALL_PATHS as skipped,
# so a CPU flag that stops taking effect fails the gate in either direction.
# The `MATVEC tokens` lines hold the tokens each prompt decodes to on the best
# path of the boot: one per format and prompt, 64 ids each. A run passes only
# after it replaced MATVEC_TOKENS with the complete lines of its own log, so the
# files of two passing boots with different CPU flags can be compared.
MATVEC_CPU ?= Skylake-Client
# The paths that must appear as exact, so a path the guest does not offer is a
# failure and not a silent skip. Use `scalar sse2` with a CPU model without AVX2.
MATVEC_REQUIRE ?= scalar sse2 avx2
# Every path of the check, in the order the OK line lists them.
MATVEC_ALL_PATHS := scalar sse2 avx2
MATVEC_EMPTY :=
MATVEC_SPACE := $(MATVEC_EMPTY) $(MATVEC_EMPTY)
MATVEC_COMMA := ,
MATVEC_CHECKED := $(subst $(MATVEC_SPACE),$(MATVEC_COMMA),$(strip $(filter $(MATVEC_REQUIRE),$(MATVEC_ALL_PATHS))))
MATVEC_SKIPPED := $(subst $(MATVEC_SPACE),$(MATVEC_COMMA),$(strip $(filter-out $(MATVEC_REQUIRE),$(MATVEC_ALL_PATHS))))
MATVEC_OK_LINE := MATVEC OK checked=$(MATVEC_CHECKED) skipped=$(or $(MATVEC_SKIPPED),none)
MATVEC_DIR := $(TARGET_DIR)/matvec-check
MATVEC_ELF := $(MATVEC_DIR)/rabbit-infer-matvec-check.elf
MATVEC_INITRAMFS := $(MATVEC_DIR)/initramfs.cpio
MATVEC_MODEL := $(MATVEC_DIR)/model
MATVEC_STAGE := $(MATVEC_DIR)/stage
MATVEC_LOG := $(MATVEC_DIR)/serial.log
MATVEC_TOKENS := $(MATVEC_DIR)/tokens.txt
# Three formats by seven prompts.
MATVEC_TOKEN_LINES := 21
MATVEC_TOKEN_LINE := ^MATVEC tokens format=(bf16|q8|q4) prompt=[0-6] ids=[0-9]+(,[0-9]+){63}$$

matvec-check-initramfs: musl-std
	RUSTFLAGS="$(USERLAND_RUSTFLAGS)" $(CARGO) build --release $(INFER_FLAGS) \
		--features matvec-check --bin rabbit-infer-matvec-check
	mkdir -p $(MATVEC_DIR)
	cp $(INFER_TARGET_DIR)/$(USER_TARGET)/release/rabbit-infer-matvec-check $(MATVEC_ELF)
	rm -rf "$(MATVEC_MODEL)" "$(MATVEC_DIR)/q8" "$(MATVEC_DIR)/q4" "$(MATVEC_STAGE)"
	$(CARGO) run --release --manifest-path $(INFER_DIR)/Cargo.toml \
		--target $(HOST_TARGET) --target-dir $(TARGET_DIR)/infer-host \
		--bin rabbit-infer-gen -- --out $(MATVEC_MODEL) --gguf --gguf-unpermuted --gguf-q8
	$(MAKE) quantize QUANT_BITS=8 QUANT_IN=$(MATVEC_MODEL) QUANT_OUT=$(MATVEC_DIR)/q8
	$(MAKE) quantize QUANT_BITS=4 QUANT_IN=$(MATVEC_MODEL) QUANT_OUT=$(MATVEC_DIR)/q4
	mkdir -p $(MATVEC_STAGE)
	cp $(MATVEC_MODEL)/config.json $(MATVEC_MODEL)/model.safetensors $(MATVEC_STAGE)/
	cp $(MATVEC_MODEL)/model.gguf $(MATVEC_MODEL)/model-nopermute.gguf $(MATVEC_STAGE)/
	cp $(MATVEC_MODEL)/model-q8.gguf $(MATVEC_MODEL)/model-q8-nopermute.gguf $(MATVEC_STAGE)/
	cp $(MATVEC_MODEL)/model-q8-twin.safetensors $(MATVEC_STAGE)/
	cp $(MATVEC_DIR)/q8/model.safetensors $(MATVEC_STAGE)/model-q8.safetensors
	cp $(MATVEC_DIR)/q4/model.safetensors $(MATVEC_STAGE)/model-q4.safetensors
	EXTRA_DIR=$(MATVEC_STAGE) bench/mkinitramfs.sh $(MATVEC_INITRAMFS) $(MATVEC_ELF)

matvec-check: matvec-check-initramfs build
	@$(MAKE) --no-print-directory matvec-check-run

# The run and the gates alone, on what `matvec-check` built, so a second
# processor model does not build the model and the archive again.
matvec-check-run:
	@$(QEMU) -M q35 -cpu $(MATVEC_CPU) -m 512M \
		-kernel $(KERNEL) -initrd $(MATVEC_INITRAMFS) \
		-append console=ttyS0 \
		-display none -monitor none -no-reboot \
		-serial file:$(MATVEC_LOG) \
		-device isa-debug-exit,iobase=0xf4,iosize=0x04; status=$$?; \
	tr -d '\r' < $(MATVEC_LOG); \
	if [ $$status -ne 33 ]; then \
		echo "unexpected QEMU exit status $$status"; exit 1; \
	fi; \
	if ! tr -d '\r' < $(MATVEC_LOG) | grep -qxF '$(MATVEC_OK_LINE)'; then \
		echo "matvec-check: no line equal to '$(MATVEC_OK_LINE)'"; exit 1; \
	fi; \
	for path in $(MATVEC_REQUIRE); do \
		for format in q8 q8int q4; do \
			if ! tr -d '\r' < $(MATVEC_LOG) | grep -q "^MATVEC $$format path=$$path shapes=[0-9]* bit_exact=true$$"; then \
				echo "matvec-check: path $$path was not checked as exact for $$format"; exit 1; \
			fi; \
		done; \
	done; \
	if ! tr -d '\r' < $(MATVEC_LOG) | grep -q '^MATVEC attn shapes=[0-9]* bit_exact=true$$'; then \
		echo "matvec-check: the attention was not checked as exact"; exit 1; \
	fi; \
	if ! tr -d '\r' < $(MATVEC_LOG) | grep -q '^MATVEC silu shapes=[0-9]* bit_exact=true$$'; then \
		echo "matvec-check: the silu was not checked as exact"; exit 1; \
	fi; \
	if ! tr -d '\r' < $(MATVEC_LOG) | grep -q '^MATVEC softmax shapes=[0-9]* bit_exact=true$$'; then \
		echo "matvec-check: the softmax was not checked as exact"; exit 1; \
	fi; \
	if ! tr -d '\r' < $(MATVEC_LOG) | grep -q '^MATVEC model OK$$'; then \
		echo "matvec-check: no MATVEC model OK line"; exit 1; \
	fi; \
	if tr -d '\r' < $(MATVEC_LOG) | grep -q 'tokens_equal=false\|^MATVEC model MISMATCH'; then \
		echo "matvec-check: a path generated other tokens than the scalar one"; exit 1; \
	fi; \
	for path in $(MATVEC_REQUIRE); do \
		for format in bf16 q8 q4; do \
			case $$format in \
				bf16) difference='[0-9.e+-]*' ;; \
				*) difference='0' ;; \
			esac; \
			for steps in 8 64; do \
				if ! tr -d '\r' < $(MATVEC_LOG) | grep -q "^MATVEC model format=$$format path=$$path prompts=[0-9]* steps=$$steps tokens_equal=true max_abs_logit_diff=$$difference undecided=0$$"; then \
					echo "matvec-check: path $$path did not decode the same $$steps tokens as the scalar one for $$format, or a step was undecided, or the logits of a quantized format differ"; exit 1; \
				fi; \
			done; \
		done; \
	done; \
	if ! tr -d '\r' < $(MATVEC_LOG) | grep '^MATVEC tokens ' > $(MATVEC_TOKENS).tmp; then \
		echo "matvec-check: no MATVEC tokens line"; exit 1; \
	fi; \
	total=$$(grep -c '' $(MATVEC_TOKENS).tmp); \
	formed=$$(grep -Ec '$(MATVEC_TOKEN_LINE)' $(MATVEC_TOKENS).tmp); \
	unique=$$(sed 's/ ids=.*//' $(MATVEC_TOKENS).tmp | sort -u | grep -c ''); \
	if [ "$$total" -ne $(MATVEC_TOKEN_LINES) ] || [ "$$formed" -ne $(MATVEC_TOKEN_LINES) ] || [ "$$unique" -ne $(MATVEC_TOKEN_LINES) ]; then \
		echo "matvec-check: expected $(MATVEC_TOKEN_LINES) token lines of 64 ids, one per format and prompt, got lines=$$total well_formed=$$formed unique=$$unique"; exit 1; \
	fi; \
	mv $(MATVEC_TOKENS).tmp $(MATVEC_TOKENS) || exit 1; \
	$(MAKE) --no-print-directory matvec-check-gguf-gate || exit 1; \
	echo "matvec-check OK (cpu $(MATVEC_CPU), QEMU exit status 33)"

# The gates on the GGUF lines of the serial log, on the host and apart from the
# Rust check that prints them, so the log is judged twice. `grep -E` and awk are
# the portable subset (no GNU `\|`), and the numbers are compared as numbers.
# Run it alone on a log with `make matvec-check-gguf-gate MATVEC_LOG=<file>`.
# Every twin line must hold its tokens, have no undecided step and stay below
# 1e-5 in the logits, and the smallest margin between the two best logits must
# be positive. The proof runs for the matrices in `F32` and in `Q8_0`, and each
# format must have its own twin lines for 8 and 64 steps, its margin line and
# both controls detected, and its own `GGUF files` line, which names the files
# that proof read (the `model-q8` ones for q8), so the lines of one format cannot
# be relabelled as the other. A control only counts when it also moved the logits
# by more than 0.01, and not by a hair.
GGUF_NUMBER := ^[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?$$
GGUF_TWIN_AWK := '/^GGUF twin /{ n++; te=""; un=""; df=""; \
	for (i = 1; i <= NF; i++) { split($$i, kv, "="); \
		if (kv[1] == "tokens_equal") te = kv[2]; \
		if (kv[1] == "undecided") un = kv[2]; \
		if (kv[1] == "max_abs_logit_diff") df = kv[2] } \
	if (te != "true" || un != "0" || df !~ /$(GGUF_NUMBER)/ || df + 0 >= 1e-5) { bad = 1; print "bad twin line: " $$0 } } \
	END { exit (n > 0 && !bad) ? 0 : 1 }'
GGUF_MARGIN_AWK := '/^GGUF margin /{ n++; mg=""; \
	for (i = 1; i <= NF; i++) { split($$i, kv, "="); if (kv[1] == "min_top2") mg = kv[2] } \
	if (mg !~ /$(GGUF_NUMBER)/ || mg + 0 <= 0) { bad = 1; print "bad margin line: " $$0 } } \
	END { exit (n > 0 && !bad) ? 0 : 1 }'
GGUF_CONTROL_AWK := '/^GGUF negative_control /{ n++; dt=""; df=""; \
	for (i = 1; i <= NF; i++) { split($$i, kv, "="); \
		if (kv[1] == "detected") dt = kv[2]; \
		if (kv[1] == "max_abs_logit_diff") df = kv[2] } \
	if (dt != "true" || df !~ /$(GGUF_NUMBER)/ || df + 0 <= 0.01) { bad = 1; print "bad control line: " $$0 } } \
	END { exit (n > 0 && !bad) ? 0 : 1 }'

GGUF_ORDER_AWK := '/^GGUF files /{ split($$3, kv, "="); current = kv[2]; next } \
	/^GGUF (twin|margin|negative_control) /{ split($$3, kv, "="); \
		if (kv[2] != current) { bad = 1; print "line of " kv[2] " under the files of " current ": " $$0 } } \
	END { exit bad ? 1 : 0 }'

matvec-check-gguf-gate:
	@for format in f32 q8; do \
		case $$format in \
			f32) files='twin=/model.safetensors gguf=/model.gguf unpermuted=/model-nopermute.gguf' ;; \
			*) files='twin=/model-q8-twin.safetensors gguf=/model-q8.gguf unpermuted=/model-q8-nopermute.gguf' ;; \
		esac; \
		if [ "$$(tr -d '\r' < $(MATVEC_LOG) | grep -c "^GGUF files format=$$format ")" -ne 1 ] || \
			! tr -d '\r' < $(MATVEC_LOG) | grep -Fxq "GGUF files format=$$format $$files"; then \
			echo "matvec-check: the GGUF lines of $$format are not tied to one line naming $$files"; exit 1; \
		fi; \
		for steps in 8 64; do \
			if ! tr -d '\r' < $(MATVEC_LOG) | grep -Eq "^GGUF twin format=$$format prompts=[0-9]+ steps=$$steps tokens_equal=true max_abs_logit_diff=[0-9.e+-]+ undecided=0 bit_exact=(true|false)$$"; then \
				echo "matvec-check: the GGUF file in $$format did not decode the same $$steps tokens as its safetensors twin"; exit 1; \
			fi; \
		done; \
		if [ "$$(tr -d '\r' < $(MATVEC_LOG) | grep -c "^GGUF twin format=$$format ")" -ne 2 ]; then \
			echo "matvec-check: the GGUF check in $$format has other twin lines than the ones of 8 and 64 steps"; exit 1; \
		fi; \
		if ! tr -d '\r' < $(MATVEC_LOG) | grep -Eq "^GGUF margin format=$$format min_top2=[0-9.e+-]+ prompts=[0-9]+ steps=[0-9]+$$"; then \
			echo "matvec-check: the margin line of the GGUF check in $$format is missing"; exit 1; \
		fi; \
		for control in split_half_rope no_permutation; do \
			if ! tr -d '\r' < $(MATVEC_LOG) | grep -Eq "^GGUF negative_control format=$$format $$control detected=true "; then \
				echo "matvec-check: the wrong reading $$control of the GGUF file in $$format was not detected"; exit 1; \
			fi; \
		done; \
		if [ "$$(tr -d '\r' < $(MATVEC_LOG) | grep -c "^GGUF negative_control format=$$format ")" -ne 2 ]; then \
			echo "matvec-check: the GGUF check in $$format has other control lines than the two wrong readings"; exit 1; \
		fi; \
	done; \
	if ! tr -d '\r' < $(MATVEC_LOG) | awk $(GGUF_ORDER_AWK); then \
		echo "matvec-check: a GGUF line is not under the files line of its own format"; exit 1; \
	fi; \
	if ! tr -d '\r' < $(MATVEC_LOG) | awk $(GGUF_CONTROL_AWK); then \
		echo "matvec-check: a negative control of the GGUF check moved the logits by 0.01 or less, or is not a number"; exit 1; \
	fi; \
	if ! tr -d '\r' < $(MATVEC_LOG) | awk $(GGUF_TWIN_AWK); then \
		echo "matvec-check: a GGUF twin line has other tokens, an undecided step or a logit difference of 1e-5 or more"; exit 1; \
	fi; \
	if ! tr -d '\r' < $(MATVEC_LOG) | awk $(GGUF_MARGIN_AWK); then \
		echo "matvec-check: the smallest margin of the GGUF check is missing or not positive"; exit 1; \
	fi; \
	if tr -d '\r' < $(MATVEC_LOG) | grep -Eq '^GGUF (FAIL|ERR)|detected=false'; then \
		echo "matvec-check: the GGUF proof failed"; exit 1; \
	fi; \
	if ! tr -d '\r' < $(MATVEC_LOG) | grep -Eq '^GGUF OK$$'; then \
		echo "matvec-check: no GGUF OK line"; exit 1; \
	fi

build: userland infer
	$(CARGO) build --release $(KERNEL_FLAGS)

# The loader embeds the PVH kernel, so the kernel is built first and its
# absolute path reaches the compiler through RABBIT_KERNEL_ELF.
uefi: build
	RABBIT_KERNEL_ELF=$(abspath $(KERNEL)) $(CARGO) build -p rabbit-uefi --release $(UEFI_FLAGS)

# The firmware images of the UEFI boot. They are looked for where Ubuntu (the
# `ovmf` package) and Homebrew (`qemu`) put them; pass OVMF_CODE and OVMF_VARS
# to use others. The variable store is copied, so a run never changes the
# original.
OVMF_CODE ?= $(firstword $(wildcard \
	/usr/share/OVMF/OVMF_CODE_4M.fd \
	/usr/share/OVMF/OVMF_CODE.fd \
	/opt/homebrew/share/qemu/edk2-x86_64-code.fd \
	/usr/local/share/qemu/edk2-x86_64-code.fd))
OVMF_VARS ?= $(firstword $(wildcard \
	/usr/share/OVMF/OVMF_VARS_4M.fd \
	/usr/share/OVMF/OVMF_VARS.fd \
	/opt/homebrew/share/qemu/edk2-i386-vars.fd \
	/usr/local/share/qemu/edk2-i386-vars.fd))
UEFI_ESP := $(TARGET_DIR)/uefi-esp
UEFI_VARS := $(TARGET_DIR)/uefi-vars.fd
UEFI_MEM ?= 512M
UEFI_LOG := $(TARGET_DIR)/uefi-serial.log
# Optional files the loader reads from the root of the ESP: an initramfs and a
# kernel command line (issue 26).
UEFI_INITRAMFS ?=
UEFI_CMDLINE ?=
# Extra QEMU arguments, for a device the firmware has to enumerate.
UEFI_QEMU_EXTRA ?=
UEFI_USER_DIR := $(TARGET_DIR)/uefi-user

# The same kernel booted through the UEFI loader: QEMU starts the firmware,
# the firmware starts BOOTX64.EFI from a directory used as a FAT disk, and the
# loader hands over to the PVH entry. It ends like `run`, with status 33.
run-uefi: uefi
	@test -n "$(OVMF_CODE)" -a -n "$(OVMF_VARS)" || { \
		echo "no OVMF firmware found: install the ovmf package or pass OVMF_CODE and OVMF_VARS"; exit 1; }
	@rm -rf $(UEFI_ESP) && mkdir -p $(UEFI_ESP)/EFI/BOOT
	@cp $(UEFI_EFI) $(UEFI_ESP)/EFI/BOOT/BOOTX64.EFI
	@if [ -n "$(UEFI_INITRAMFS)" ]; then cp $(UEFI_INITRAMFS) $(UEFI_ESP)/initramfs.cpio; fi
	@if [ -n "$(UEFI_CMDLINE)" ]; then printf '%s\n' '$(UEFI_CMDLINE)' > $(UEFI_ESP)/cmdline.txt; fi
	@cp $(OVMF_VARS) $(UEFI_VARS)
	@$(QEMU) -M q35 -m $(UEFI_MEM) \
		-drive if=pflash,format=raw,readonly=on,file=$(OVMF_CODE) \
		-drive if=pflash,format=raw,file=$(UEFI_VARS) \
		-drive format=raw,file=fat:rw:$(UEFI_ESP) \
		$(UEFI_QEMU_EXTRA) \
		-display none -monitor none -no-reboot \
		-serial file:$(UEFI_LOG) \
		-device isa-debug-exit,iobase=0xf4,iosize=0x04; status=$$?; \
	cat $(UEFI_LOG); \
	if [ $$status -eq 33 ]; then \
		echo "boot OK through UEFI (QEMU exit status 33)"; \
	else \
		echo "unexpected QEMU exit status $$status"; exit 1; \
	fi

# A firmware that is in the way: a loader built for the test holds part of the
# range of the kernel, which then has to be moved after boot services, and the
# page at 0x8000, so the processors start in another. It also fails the first
# piece of the initramfs, which is then read in one call. A second boot, with
# memory above 4 GiB, puts the initramfs there.
UEFI_OCCUPIED_DIR := $(TARGET_DIR)/uefi-occupied

define boot-occupied
	@$(MAKE) --no-print-directory -o musl-std -o uefi run-uefi \
		UEFI_EFI=$(UEFI_OCCUPIED_DIR)/build/$(UEFI_TARGET)/release/rabbit-uefi.efi \
		UEFI_INITRAMFS=$(UEFI_OCCUPIED_DIR)/initramfs.cpio UEFI_CMDLINE='-- one two' UEFI_MEM=$(1) \
		UEFI_QEMU_EXTRA='-smp 4' > $(UEFI_OCCUPIED_DIR)/out.log; status=$$?; \
	cat $(UEFI_OCCUPIED_DIR)/out.log; \
	[ $$status -eq 0 ] || exit $$status; \
	for line in $(2); do \
		grep -q "$$line" $(UEFI_OCCUPIED_DIR)/out.log || { echo "no line: $$line"; exit 1; }; \
	done
endef

run-uefi-occupied: build
	RABBIT_KERNEL_ELF=$(abspath $(KERNEL)) $(CARGO) build -p rabbit-uefi --release \
		--features test-firmware --target $(UEFI_TARGET) \
		--target-dir $(UEFI_OCCUPIED_DIR)/build -Z build-std=core,compiler_builtins \
		-Z build-std-features=compiler-builtins-mem
	@mkdir -p $(UEFI_OCCUPIED_DIR)
	@TMPDIR=$(UEFI_OCCUPIED_DIR) sh bench/mkinitramfs.sh $(UEFI_OCCUPIED_DIR)/initramfs.cpio $(USERLAND_ELF)
	$(call boot-occupied,1G,'the kernel is moved there later' 'reading in one call' \
		'AP trampoline page at 0x1000' 'SMP processors=4 boot=0 online=4' 'ARGS OK one two')
	$(call boot-occupied,6G,'initramfs [0-9]* bytes at 0x100000000' 'ARGS OK one two')

# The console on the screen (issue 26): a UEFI boot whose picture is read back,
# once for each size in SCREEN_SIZES, which the firmware takes from the display.
SCREEN_DIR := $(TARGET_DIR)/screen
SCREEN_SIZES ?= 800x600 1920x1080 2560x1440

run-uefi-screen: uefi
	@test -n "$(OVMF_CODE)" -a -n "$(OVMF_VARS)" || { \
		echo "no OVMF firmware found: install the ovmf package or pass OVMF_CODE and OVMF_VARS"; exit 1; }
	@set -e; for size in $(SCREEN_SIZES); do \
		dir=$(SCREEN_DIR)/$$size; \
		rm -rf $$dir && mkdir -p $$dir/esp/EFI/BOOT; \
		cp $(UEFI_EFI) $$dir/esp/EFI/BOOT/BOOTX64.EFI; \
		cp $(OVMF_VARS) $$dir/vars.fd; \
		SCREEN_EXPECT=$$size python3 bench/screen/gate.py $$dir rabbit-drivers/src/text.rs $(QEMU) -M q35 -m 512M \
			-vga none -device VGA,xres=$${size%x*},yres=$${size#*x},vgamem_mb=64 \
			-drive if=pflash,format=raw,readonly=on,file=$(OVMF_CODE) \
			-drive if=pflash,format=raw,file=$$dir/vars.fd \
			-drive format=raw,file=fat:rw:$$dir/esp; \
	done

# The user program from an initramfs and a command line, both read by the UEFI
# loader from the ESP. The program prints the arguments it was given.
run-uefi-user: build
	@rm -rf $(UEFI_USER_DIR) && mkdir -p $(UEFI_USER_DIR)
	@TMPDIR=$(UEFI_USER_DIR) sh bench/mkinitramfs.sh $(UEFI_USER_DIR)/initramfs.cpio $(USERLAND_ELF)
	@$(MAKE) --no-print-directory -o musl-std run-uefi UEFI_INITRAMFS=$(UEFI_USER_DIR)/initramfs.cpio \
		UEFI_CMDLINE='-- one two' UEFI_MEM=1G > $(UEFI_USER_DIR)/out.log; status=$$?; \
	cat $(UEFI_USER_DIR)/out.log; \
	[ $$status -eq 0 ] || exit $$status; \
	grep -q 'ARGS OK one two' $(UEFI_USER_DIR)/out.log || { echo "no ARGS OK one two line"; exit 1; }; \
	grep -q 'USER OK' $(UEFI_USER_DIR)/out.log || { echo "no USER OK line"; exit 1; }

# The user program with a disk behind it: the same initramfs, plus an NVMe
# controller whose namespace holds a cpio archive that the kernel mounts at
# /disk (issue 27). The file is random, so a read that returns anything but its
# bytes cannot match the hash that is computed here with another tool.
NVME_BYTES ?= 3000000
NVME_DIR := $(TARGET_DIR)/nvme

run-nvme: build
	@rm -rf $(NVME_DIR) && mkdir -p $(NVME_DIR)/tree
	@head -c $(NVME_BYTES) /dev/urandom > $(NVME_DIR)/tree/known.bin
	@sh bench/mkdisk.sh $(NVME_DIR)/disk.img $(NVME_DIR)/tree
	@if [ -n "$(NVME_GPT)" ]; then \
		python3 bench/mkgpt.py $(NVME_DIR)/store.img rabbit-models:models:$(NVME_DIR)/disk.img && \
		mv $(NVME_DIR)/store.img $(NVME_DIR)/disk.img; \
	fi
	@TMPDIR=$(NVME_DIR) sh bench/mkinitramfs.sh $(NVME_DIR)/initramfs.cpio $(USERLAND_ELF)
	@$(QEMU) -M q35 -cpu Skylake-Client -m $(or $(QEMU_MEM),512M) \
		-kernel $(KERNEL) -initrd $(NVME_DIR)/initramfs.cpio \
		-append "-- one two" \
		-drive file=$(NVME_DIR)/disk.img,if=none,id=nvm,format=raw,readonly=on \
		$(NVME_BRIDGE) -device nvme,serial=rabbit,drive=nvm$(NVME_FLAGS) \
		$(NVME_EXTRA) -display none -monitor none -no-reboot \
		-serial file:$(NVME_DIR)/serial.log \
		-device isa-debug-exit,iobase=0xf4,iosize=0x04; status=$$?; \
	cat $(NVME_DIR)/serial.log; \
	[ $$status -eq 33 ] || { echo "unexpected QEMU exit status $$status"; exit 1; }; \
	want=$$(python3 bench/fnv.py $(NVME_DIR)/tree/known.bin); \
	grep -q "DISK OK bytes=$(NVME_BYTES) fnv=$$want" $(NVME_DIR)/serial.log || \
		{ echo "no DISK OK line with fnv=$$want"; exit 1; }; \
	echo "disk OK: $(NVME_BYTES) bytes read through NVMe with hash $$want"

# The same disk behind a root port and a PCI Express switch, three bridges deep.
NVME_SWITCH := -device pcie-root-port,id=rp1,bus=pcie.0,chassis=1,addr=4 \
	-device x3130-upstream,id=up,bus=rp1 \
	-device xio3130-downstream,id=down,bus=up,chassis=2

run-nvme-bridge: NVME_BRIDGE = $(NVME_SWITCH)
run-nvme-bridge: NVME_FLAGS = ,bus=down
run-nvme-bridge: run-nvme
	@grep -q "^\[pci\] 03:00.0 1b36:0010" $(NVME_DIR)/serial.log || \
		{ echo "the controller was not found on bus 3"; exit 1; }

# The same disk through the UEFI loader: the firmware enumerates the NVMe
# controller and assigns its registers an address of its own (above 4 GiB with
# OVMF), and the kernel has to move them into the window it can map.
UEFI_NVME_DIR := $(TARGET_DIR)/nvme-uefi

run-uefi-nvme: build
	@rm -rf $(UEFI_NVME_DIR) && mkdir -p $(UEFI_NVME_DIR)/tree
	@head -c $(NVME_BYTES) /dev/urandom > $(UEFI_NVME_DIR)/tree/known.bin
	@sh bench/mkdisk.sh $(UEFI_NVME_DIR)/disk.img $(UEFI_NVME_DIR)/tree
	@TMPDIR=$(UEFI_NVME_DIR) sh bench/mkinitramfs.sh $(UEFI_NVME_DIR)/initramfs.cpio $(USERLAND_ELF)
	@$(MAKE) --no-print-directory -o musl-std run-uefi UEFI_INITRAMFS=$(UEFI_NVME_DIR)/initramfs.cpio \
		UEFI_CMDLINE='-- one two' UEFI_MEM=1G \
		UEFI_QEMU_EXTRA='-drive file=$(UEFI_NVME_DIR)/disk.img,if=none,id=nvm,format=raw,readonly=on -device nvme,serial=rabbit,drive=nvm' \
		> $(UEFI_NVME_DIR)/out.log; status=$$?; \
	cat $(UEFI_NVME_DIR)/out.log; \
	[ $$status -eq 0 ] || exit $$status; \
	want=$$(python3 bench/fnv.py $(UEFI_NVME_DIR)/tree/known.bin); \
	grep -q "DISK OK bytes=$(NVME_BYTES) fnv=$$want" $(UEFI_NVME_DIR)/out.log || \
		{ echo "no DISK OK line with fnv=$$want"; exit 1; }; \
	echo "disk OK through UEFI: hash $$want"

# The model store (issue 37): a disk with a partition table whose partition
# rabbit-models holds models/NAME/ directories with a SHA256 file each. The agent
# lists them and checks the hashes, under a policy that reads /disk and nothing else.
STORE_DIR := $(TARGET_DIR)/store

run-store: agent build
	@rm -rf $(STORE_DIR) && mkdir -p $(STORE_DIR)
	@head -c 700000 /dev/urandom > $(STORE_DIR)/small.bin
	@head -c 2500000 /dev/urandom > $(STORE_DIR)/large.bin
	@head -c 5000 /dev/urandom > $(STORE_DIR)/other.bin
	@python3 bench/mkstore.py $(STORE_DIR)/store.img good=$(STORE_DIR)/small.bin,$(STORE_DIR)/large.bin \
		altered=$(STORE_DIR)/other.bin bare=$(STORE_DIR)/other.bin --tamper altered --no-sums bare
	@sh bench/mkinitramfs.sh $(STORE_DIR)/initramfs.cpio $(AGENT_ELF)
	@$(QEMU) -M q35 -cpu Skylake-Client -m 512M \
		-kernel $(KERNEL) -initrd $(STORE_DIR)/initramfs.cpio \
		-append "-- --models --root=/disk" \
		-drive file=$(STORE_DIR)/store.img,if=none,id=nvm,format=raw,readonly=on \
		-device nvme,serial=rabbit,drive=nvm \
		-display none -monitor none -no-reboot \
		-serial file:$(STORE_DIR)/serial.log \
		-device isa-debug-exit,iobase=0xf4,iosize=0x04; status=$$?; \
	tr -d '\r' < $(STORE_DIR)/serial.log > $(STORE_DIR)/clean.log; \
	grep -E "^(STORE|MODEL|\[disk\])" $(STORE_DIR)/clean.log; \
	[ $$status -eq 33 ] || { echo "unexpected QEMU exit status $$status"; exit 1; }; \
	grep -q "^STORE root=/disk/models kernel=rabbit" $(STORE_DIR)/clean.log && \
	grep -q "^MODEL name=altered files=1 bytes=5000 sha256=MISMATCH file=other.bin" $(STORE_DIR)/clean.log && \
	grep -q "^MODEL name=bare files=1 bytes=5000 sha256=none" $(STORE_DIR)/clean.log && \
	grep -q "^MODEL name=good files=2 bytes=3200000 sha256=ok" $(STORE_DIR)/clean.log && \
	grep -q "^STORE done models=3 verified=1" $(STORE_DIR)/clean.log && \
	echo "model store OK: three models listed, one verified"

# The image of a stick (issue 37): a GUID partition table with the EFI system
# partition that holds the loader, the initramfs and the command line, started by the
# firmware from a USB disk, with the model store on a separate NVMe disk. A second
# image with another command line is the update: the store is not touched and the
# same models are listed.
IMAGE_DIR := $(TARGET_DIR)/image

define boot-image
	@$(QEMU) -M q35 -cpu Skylake-Client -m 1G \
		-drive if=pflash,format=raw,readonly=on,file=$(OVMF_CODE) \
		-drive if=pflash,format=raw,file=$(IMAGE_DIR)/vars.fd \
		-device qemu-xhci -drive if=none,id=stick,format=raw,file=$(1),readonly=on \
		-device usb-storage,drive=stick,bootindex=1 \
		-drive file=$(IMAGE_DIR)/store.img,if=none,id=nvm,format=raw,readonly=on \
		-device nvme,serial=rabbit,drive=nvm \
		-display none -monitor none -no-reboot \
		-serial file:$(2) \
		-device isa-debug-exit,iobase=0xf4,iosize=0x04; status=$$?; \
	tr -d '\r' < $(2) > $(2).clean; \
	[ $$status -eq 33 ] || { cat $(2).clean; echo "unexpected QEMU exit status $$status"; exit 1; }
endef

run-image: uefi agent build
	@test -n "$(OVMF_CODE)" -a -n "$(OVMF_VARS)" || { echo "no OVMF firmware found"; exit 1; }
	@rm -rf $(IMAGE_DIR) && mkdir -p $(IMAGE_DIR)
	@cp $(OVMF_VARS) $(IMAGE_DIR)/vars.fd
	@head -c 800000 /dev/urandom > $(IMAGE_DIR)/model.bin
	@python3 bench/mkstore.py $(IMAGE_DIR)/store.img tiny=$(IMAGE_DIR)/model.bin
	@sh bench/mkinitramfs.sh $(IMAGE_DIR)/initramfs.cpio $(AGENT_ELF)
	@python3 bench/mkimage.py $(IMAGE_DIR)/boot.img --efi $(UEFI_EFI) --initramfs $(IMAGE_DIR)/initramfs.cpio --cmdline "-- --models --root=/disk"
	@store=$$(shasum -a 256 $(IMAGE_DIR)/store.img | cut -d' ' -f1); echo "$$store" > $(IMAGE_DIR)/store.sha
	$(call boot-image,$(IMAGE_DIR)/boot.img,$(IMAGE_DIR)/first.log)
	@grep -q "^MODEL name=tiny files=1 bytes=800000 sha256=ok" $(IMAGE_DIR)/first.log.clean || { cat $(IMAGE_DIR)/first.log.clean; echo "the model was not listed"; exit 1; }
	@echo "image 1 booted from the stick: tiny model verified"
	@python3 bench/mkimage.py $(IMAGE_DIR)/boot2.img --efi $(UEFI_EFI) --initramfs $(IMAGE_DIR)/initramfs.cpio --cmdline "-- --models --root=/disk update"
	$(call boot-image,$(IMAGE_DIR)/boot2.img,$(IMAGE_DIR)/second.log)
	@store=$$(shasum -a 256 $(IMAGE_DIR)/store.img | cut -d' ' -f1); [ "$$store" = "$$(cat $(IMAGE_DIR)/store.sha)" ] || { echo "the store changed"; exit 1; }
	@grep -q "^MODEL name=tiny files=1 bytes=800000 sha256=ok" $(IMAGE_DIR)/second.log.clean || { echo "the model was lost after the update"; exit 1; }
	@echo "update OK: a new image, the same store, the same model verified"

# The multiprocessor boot. The kernel finds the processors in the ACPI table
# and starts them, so this is the only way to exercise that path.
run-smp: build
	@$(QEMU) -M q35 -cpu Skylake-Client -smp $(SMP) -m $(or $(QEMU_MEM),512M) \
		-kernel $(KERNEL) \
		-display none -monitor none -no-reboot \
		-serial stdio \
		-device isa-debug-exit,iobase=0xf4,iosize=0x04; status=$$?; \
	if [ $$status -eq 33 ]; then \
		echo "boot OK with $(SMP) processors (QEMU exit status 33)"; \
	else \
		echo "unexpected QEMU exit status $$status"; exit 1; \
	fi

# The user program from an initramfs on several processors, each one emulated on
# a host thread of its own, so the processors run at the same time.
SMP_USER_DIR := $(TARGET_DIR)/smp-user

# It boots once for each way the program ends while threads of it are running,
# named by the file /exit of the archive. In the last one a thread unmaps memory
# that a call of another one is using, and the call has to answer EFAULT while
# the kernel goes on (issue 22).
SMP_USER_FAULT := SMP USER unmap under a call EFAULT

run-smp-user: build
	@rm -rf $(SMP_USER_DIR) && mkdir -p $(SMP_USER_DIR)/extra
	@head -c 8388608 /dev/urandom > $(SMP_USER_DIR)/extra/large
	@mkdir -p $(SMP_USER_DIR)/extra/data && cp $(USERLAND_ELF) $(SMP_USER_DIR)/extra/data/child
	@for mode in join main spin unmapped; do \
		echo "$$mode" > $(SMP_USER_DIR)/extra/exit; \
		TMPDIR=$(SMP_USER_DIR) EXTRA_DIR=$(SMP_USER_DIR)/extra \
			sh bench/mkinitramfs.sh $(SMP_USER_DIR)/initramfs.cpio $(USERLAND_ELF) || exit 1; \
		$(QEMU) -M q35 -cpu Skylake-Client -smp $(SMP) -accel tcg,thread=multi \
			-m $(or $(QEMU_MEM),512M) \
			-kernel $(KERNEL) -initrd $(SMP_USER_DIR)/initramfs.cpio \
			-append "-- one two" \
			-display none -monitor none -no-reboot \
			-serial file:$(SMP_USER_DIR)/serial.log \
			-device isa-debug-exit,iobase=0xf4,iosize=0x04; status=$$?; \
		cat $(SMP_USER_DIR)/serial.log; \
		expected=33; \
		if [ $$mode = unmapped ]; then \
			grep -q '$(SMP_USER_FAULT)' $(SMP_USER_DIR)/serial.log || \
				{ echo "no line with: $(SMP_USER_FAULT)"; exit 1; }; \
		fi; \
		if [ $$status -ne $$expected ]; then \
			echo "unexpected QEMU exit status $$status with exit mode $$mode"; exit 1; \
		fi; \
		grep -q '^ARGS OK one two' $(SMP_USER_DIR)/serial.log || \
			{ echo "the program did not get its arguments"; exit 1; }; \
		echo "boot OK with $(SMP) processors and the userland, exit mode $$mode (QEMU exit status $$status)"; \
	done

comma := ,

# A guest with more memory than the direct map covers boots and uses what is
# below. The memory is not reserved on a Linux host, which may have less than
# the guest is told it has: the guest touches very little of it.
BIG_MEMORY := 40G
BIG_RESERVE := $(if $(filter Linux,$(shell uname)),$(comma)reserve=off)

run-big-memory: build
	@mkdir -p $(TARGET_DIR)
	@$(QEMU) -M q35,memory-backend=ram -cpu Skylake-Client -m $(BIG_MEMORY) \
		-object memory-backend-ram,id=ram,size=$(BIG_MEMORY)$(BIG_RESERVE) \
		-kernel $(KERNEL) -display none -monitor none -no-reboot \
		-serial file:$(TARGET_DIR)/big-memory.log \
		-device isa-debug-exit,iobase=0xf4,iosize=0x04; status=$$?; \
	cat $(TARGET_DIR)/big-memory.log; \
	[ $$status -eq 33 ] || { echo "unexpected QEMU exit status $$status"; exit 1; }; \
	grep -aF "[mm] memory reaches 43008 MiB, only the first 32768 MiB are used" $(TARGET_DIR)/big-memory.log >/dev/null \
		|| { echo "no line of the memory left alone"; exit 1; }

run: build
	@$(QEMU) $(QEMU_FLAGS); status=$$?; \
	if [ $$status -eq 33 ]; then \
		echo "boot OK (QEMU exit status 33)"; \
	else \
		echo "unexpected QEMU exit status $$status"; exit 1; \
	fi

# A PC whose 8254 does not count: no PIT and no HPET, booted through OVMF, so the
# rate of the time stamp counter comes from the loader and the ticks from the
# local APIC timer.
run-uefi-no-pit: uefi
	@$(MAKE) --no-print-directory -o uefi run-uefi QEMU="$(QEMU) -machine pit=off,hpet=off" \
		> $(TARGET_DIR)/no-pit.log; status=$$?; \
	cat $(TARGET_DIR)/no-pit.log; \
	[ $$status -eq 0 ] || exit $$status; \
	grep -q "the PIT does not answer: TSC rate from UEFI Stall" $(TARGET_DIR)/no-pit.log || \
		{ echo "the clock did not come from the loader"; exit 1; }

# Firmware that hands over in x2APIC mode: the kernel is told to enter it
# before it looks at the APIC, and then has to start and drive four processors
# through its MSRs.
run-x2apic: build
	@$(QEMU) -M q35 -cpu max,+x2apic -smp 4 -m $(or $(QEMU_MEM),512M) -kernel $(KERNEL) \
		-append "console=ttyS0 rabbit.x2apic=on" -display none -monitor none -no-reboot \
		-serial stdio -device isa-debug-exit,iobase=0xf4,iosize=0x04 > $(TARGET_DIR)/x2apic.log; \
	status=$$?; cat $(TARGET_DIR)/x2apic.log; \
	[ $$status -eq 33 ] || { echo "unexpected QEMU exit status $$status"; exit 1; }; \
	grep -q "^\[apic\] x2APIC mode" $(TARGET_DIR)/x2apic.log || \
		{ echo "the kernel did not run in x2APIC mode"; exit 1; }; \
	grep -q "^SMP OK cpus=4" $(TARGET_DIR)/x2apic.log || \
		{ echo "not every processor came up"; exit 1; }

# Boot with the IOMMU of AMD that QEMU emulates (issue 34, step M1/M2 groundwork): the kernel has to find
# it in the IVRS table and read its registers. A machine without one is covered by `make run`.
# QEMU 10 and later translate the DMA of an emulated device only with dma-remap=on; older ones always
# translate and have no such property.
IOMMU_DEVICE = -device amd-iommu$(shell $(QEMU) -device amd-iommu,help 2>&1 | grep -q dma-remap && echo ,dma-remap=on)

# The NVMe boot with the IOMMU limiting the controller (issue 34, G3): the disk is read through the
# memory it was given, and a read into a page it was not given must be refused and logged.
print-iommu-device:
	@echo "$(IOMMU_DEVICE)"

# The gate of the capability to listen again, with the IOMMU on (issue 34, G4): the network card
# maps its memory in a domain of its own and a client of the host still gets its line back. QEMU does
# not translate the DMA of a legacy virtio device, so this does not show the limit is enforced.
run-listen-iommu: export QEMU_EXTRA = $(IOMMU_DEVICE) -trace amdvi_translation_result -D $(LISTEN_DIR)/iommu.trace
run-listen-iommu: export NET_OPTIONS = ,disable-legacy=on,iommu_platform=on
run-listen-iommu: run-listen
	@grep -q "^IOMMU default deny devices=" $(LISTEN_DIR)/serial.log || \
		{ echo "the default did not turn to deny"; exit 1; }
	@grep -q "^\[virtio\] net modern .* platform=1 " $(LISTEN_DIR)/serial.log || \
		{ echo "the card did not come up to use translated addresses"; exit 1; }
	@grep -q "amdvi_translation_result devid: 00:02.0 " $(LISTEN_DIR)/iommu.trace || \
		{ echo "the unit translated no access of the card"; exit 1; }
	@echo "IOMMU network OK: a modern virtio card works and the unit translates its DMA"

# A program that drives a PCI device through the kernel (issue 34, G5b), on the `edu` device of QEMU
# at 00:05.0 (the identifier 0x28), with the IOMMU limiting it.
DEVICE_ID ?= 0x28

DEVICE_DIR := $(TARGET_DIR)/device

# The same call on a device whose region sits above the 32 GiB of the direct map. QEMU is given room
# for memory that is not there (maxmem), so the firmware places the 64-bit regions above it.
# The same through UEFI: OVMF places the 64-bit regions of a device in a window of its own, which
# can be above the 32 GiB of the direct map.
UEFI_DEVICE_DIR := $(TARGET_DIR)/device-uefi

run-uefi-device-memory: build
	@rm -rf $(UEFI_DEVICE_DIR) && mkdir -p $(UEFI_DEVICE_DIR)
	@TMPDIR=$(UEFI_DEVICE_DIR) sh bench/mkinitramfs.sh $(UEFI_DEVICE_DIR)/initramfs.cpio $(USERLAND_ELF)
	@$(MAKE) --no-print-directory -o musl-std run-uefi UEFI_INITRAMFS=$(UEFI_DEVICE_DIR)/initramfs.cpio \
		UEFI_CMDLINE='-- --device-memory-test 0x30' UEFI_MEM=1G \
		UEFI_QEMU_EXTRA='-device virtio-rng-pci,disable-legacy=on,addr=6 $(IOMMU_DEVICE)' \
		> $(UEFI_DEVICE_DIR)/out.log; status=$$?; \
	cat $(UEFI_DEVICE_DIR)/out.log; \
	grep -q "^DEVICE MEMORY OK" $(UEFI_DEVICE_DIR)/out.log || { echo "the memory test did not finish"; exit 1; }; \
	echo "device memory OK through UEFI"

run-device-memory: build
	@mkdir -p $(DEVICE_DIR)
	@TMPDIR=$(DEVICE_DIR) sh bench/mkinitramfs.sh $(DEVICE_DIR)/initramfs.cpio $(USERLAND_ELF)
	@$(QEMU) -M q35 -cpu Skylake-Client -m 512M,slots=2,maxmem=40G -kernel $(KERNEL) -initrd $(DEVICE_DIR)/initramfs.cpio \
		-append "-- --device-memory-test 0x30" \
		-device virtio-rng-pci,disable-legacy=on,addr=6 $(IOMMU_DEVICE) \
		-display none -monitor none -no-reboot \
		-serial file:$(DEVICE_DIR)/memory.log \
		-device isa-debug-exit,iobase=0xf4,iosize=0x04; status=$$?; \
	cat $(DEVICE_DIR)/memory.log; \
	grep -q "^DEVICE MEMORY OK" $(DEVICE_DIR)/memory.log || { echo "the memory test did not finish"; exit 1; }; \
	[ $$status -eq 33 ] || { echo "unexpected QEMU exit status $$status"; exit 1; }; \
	echo "device memory OK: a region of a device was read at both ends (QEMU exit status $$status)"

# A driver in the program for the random number device of QEMU, behind the IOMMU (iommu_platform):
# a queue in DMA memory, mapped registers, a doorbell and an MSI-X interrupt (issue 34).
run-device-msix: build
	@mkdir -p $(DEVICE_DIR)
	@TMPDIR=$(DEVICE_DIR) sh bench/mkinitramfs.sh $(DEVICE_DIR)/initramfs.cpio $(USERLAND_ELF)
	@$(QEMU) -M q35 -cpu Skylake-Client -m 512M -kernel $(KERNEL) -initrd $(DEVICE_DIR)/initramfs.cpio \
		-append "-- --device-virtio-test 0x30" \
		-device virtio-rng-pci,disable-legacy=on,iommu_platform=on,addr=6 $(IOMMU_DEVICE) \
		-display none -monitor none -no-reboot \
		-serial file:$(DEVICE_DIR)/msix.log \
		-device isa-debug-exit,iobase=0xf4,iosize=0x04; status=$$?; \
	cat $(DEVICE_DIR)/msix.log; \
	grep -q "^VIRTIO OK" $(DEVICE_DIR)/msix.log || { echo "the virtio driver did not finish"; exit 1; }; \
	[ $$status -eq 33 ] || { echo "unexpected QEMU exit status $$status"; exit 1; }; \
	echo "device msix OK: a driver in a program used a device with DMA and MSI-X (QEMU exit status $$status)"

# The device behind a PCI Express root port, on bus 1: the kernel walks the bridge,
# leaves the registers where the firmware put them, and the IOMMU limits the device
# by its identifier on that bus (0x0100).
run-device-bridge: build
	@mkdir -p $(DEVICE_DIR)
	@TMPDIR=$(DEVICE_DIR) sh bench/mkinitramfs.sh $(DEVICE_DIR)/initramfs.cpio $(USERLAND_ELF)
	@$(QEMU) -M q35 -cpu Skylake-Client -m 512M -kernel $(KERNEL) -initrd $(DEVICE_DIR)/initramfs.cpio \
		-append "-- --device-test 0x100" \
		-device pcie-root-port,id=rp1,bus=pcie.0,chassis=1,addr=4 \
		-device edu,bus=rp1,dma_mask=0xffffffff $(IOMMU_DEVICE) \
		-display none -monitor none -no-reboot \
		-serial file:$(DEVICE_DIR)/bridge.log \
		-device isa-debug-exit,iobase=0xf4,iosize=0x04; status=$$?; \
	cat $(DEVICE_DIR)/bridge.log; \
	grep -q "^DEVICE OK" $(DEVICE_DIR)/bridge.log || { echo "the device test did not finish"; exit 1; }; \
	echo "device OK behind a bridge (QEMU exit status $$status)"

# The same device with a unity map range (IVMD) over an address the test never
# maps: the firmware's way of saying the device keeps reaching it. QEMU writes no
# such block, so a second IVRS table with only that block is handed over, and the
# copy the other test sees refused goes through.
run-device-unity: build
	@mkdir -p $(DEVICE_DIR)
	@TMPDIR=$(DEVICE_DIR) sh bench/mkinitramfs.sh $(DEVICE_DIR)/initramfs.cpio $(USERLAND_ELF)
	@python3 bench/mkivmd.py $(DEVICE_DIR)/ivmd.bin 00:05.0 0x1000 0x1000
	@$(QEMU) -M q35 -cpu Skylake-Client -m 512M -kernel $(KERNEL) -initrd $(DEVICE_DIR)/initramfs.cpio \
		-append "-- --device-test 0x28" \
		-device edu,addr=5,dma_mask=0xffffffff $(IOMMU_DEVICE) \
		-acpitable file=$(DEVICE_DIR)/ivmd.bin \
		-display none -monitor none -no-reboot \
		-serial file:$(DEVICE_DIR)/unity.log \
		-device isa-debug-exit,iobase=0xf4,iosize=0x04; status=$$?; \
	cat $(DEVICE_DIR)/unity.log; \
	grep -q "unity map devices=0028-0028 start=0x1000" $(DEVICE_DIR)/unity.log || \
		{ echo "the range was not read"; exit 1; }; \
	grep -q "^DEVICE dma unmapped refused faults=0" $(DEVICE_DIR)/unity.log || \
		{ echo "the copy from the range was still refused"; exit 1; }; \
	echo "unity map honoured: the device reached the range (QEMU exit status $$status)"

# A device whose accesses carry the identifier of another (an alias entry of IVHD): the unit
# cannot limit it on its own, so no program gets it. QEMU writes no such entry, so a second
# IVRS table with only that is handed over.
run-device-alias: build
	@mkdir -p $(DEVICE_DIR)
	@TMPDIR=$(DEVICE_DIR) sh bench/mkinitramfs.sh $(DEVICE_DIR)/initramfs.cpio $(USERLAND_ELF)
	@python3 bench/mkivmd.py $(DEVICE_DIR)/alias.bin 00:05.0 --alias 00:06.0
	@$(QEMU) -M q35 -cpu Skylake-Client -m 512M -kernel $(KERNEL) -initrd $(DEVICE_DIR)/initramfs.cpio \
		-append "-- --device-test 0x28" \
		-device edu,addr=5,dma_mask=0xffffffff $(IOMMU_DEVICE) \
		-acpitable file=$(DEVICE_DIR)/alias.bin \
		-display none -monitor none -no-reboot \
		-serial file:$(DEVICE_DIR)/alias.log \
		-device isa-debug-exit,iobase=0xf4,iosize=0x04; \
	grep -q "\[iommu\] alias devices=0028-0028 source=0030" $(DEVICE_DIR)/alias.log || \
		{ cat $(DEVICE_DIR)/alias.log; echo "the alias was not read"; exit 1; }; \
	grep -q "^DEVICE open id=0028 refused: it shares its requester identifier" $(DEVICE_DIR)/alias.log || \
		{ cat $(DEVICE_DIR)/alias.log; echo "a device that shares its identifier was handed out"; exit 1; }; \
	echo "alias OK: the device that cannot be limited alone was refused"

run-device: build
	@mkdir -p $(DEVICE_DIR)
	@rm -f $(DEVICE_DIR)/interrupts.trace
	@TMPDIR=$(DEVICE_DIR) sh bench/mkinitramfs.sh $(DEVICE_DIR)/initramfs.cpio $(USERLAND_ELF)
	@$(QEMU) -M q35 -cpu Skylake-Client -m 512M -kernel $(KERNEL) -initrd $(DEVICE_DIR)/initramfs.cpio \
		-append "-- --device-test $(DEVICE_ID) 0x38 0x40" \
		-device edu,addr=5,dma_mask=0xffffffff $(IOMMU_DEVICE) \
		-drive if=none,id=nv,driver=null-co,size=1M,read-zeroes=on -device nvme,drive=nv,serial=owned,addr=7 \
		-device pci-bridge,chassis_nr=1,addr=8 \
		-display none -monitor none -no-reboot \
		-serial file:$(DEVICE_DIR)/serial.log -trace amdvi_ir_irte_val -D $(DEVICE_DIR)/interrupts.trace \
		-device isa-debug-exit,iobase=0xf4,iosize=0x04; status=$$?; \
	cat $(DEVICE_DIR)/serial.log; \
	grep -q "amdvi_ir_irte_val" $(DEVICE_DIR)/interrupts.trace || \
		{ echo "the interrupt of the device did not go through its remapping table"; exit 1; }; \
	grep -q "^DEVICE close woke the waiter" $(DEVICE_DIR)/serial.log || { echo "the waiter was not woken"; exit 1; }; \
	grep -q "^DEVICE OK" $(DEVICE_DIR)/serial.log || { echo "the device test did not finish"; exit 1; }; \
	[ $$status -eq 33 ] || { echo "unexpected QEMU exit status $$status"; exit 1; }; \
	echo "device OK: a program drove a PCI device through the kernel (QEMU exit status $$status)"
	@$(QEMU) -M q35 -cpu Skylake-Client -m 512M -kernel $(KERNEL) -initrd $(DEVICE_DIR)/initramfs.cpio \
		-append "-- --device-noiommu-test $(DEVICE_ID)" -device edu,addr=5 \
		-display none -monitor none -no-reboot -serial file:$(DEVICE_DIR)/noiommu.log \
		-device isa-debug-exit,iobase=0xf4,iosize=0x04; \
	grep -q "^DEVICE no IOMMU: registers only" $(DEVICE_DIR)/noiommu.log || \
		{ cat $(DEVICE_DIR)/noiommu.log; echo "a device got DMA with no IOMMU"; exit 1; }; \
	echo "device without IOMMU OK"
	@$(QEMU) -M q35 -cpu Skylake-Client -m 512M -kernel $(KERNEL) -initrd $(DEVICE_DIR)/initramfs.cpio \
		-append "-- --device-exec-test $(DEVICE_ID)" -device edu,addr=5 $(IOMMU_DEVICE) \
		-display none -monitor none -no-reboot -serial file:$(DEVICE_DIR)/exec.log \
		-device isa-debug-exit,iobase=0xf4,iosize=0x04; status=$$?; \
	{ [ $$status -eq 33 ] && grep -q "^DEVICE execve closed the device" $(DEVICE_DIR)/exec.log; } || \
		{ cat $(DEVICE_DIR)/exec.log; echo "a new program kept the device of the old one"; exit 1; }; \
	echo "device execve OK"

run-nvme-iommu: NVME_EXTRA = $(IOMMU_DEVICE)
run-nvme-iommu: run-nvme
	@grep -q "^IOMMU fault OK device=00:03.0" $(NVME_DIR)/serial.log || \
		{ echo "the IOMMU did not refuse the read of a page it was not given"; exit 1; }
	@echo "IOMMU limit OK: the controller reaches only what it was given"

run-iommu: build
	@$(QEMU) $(QEMU_FLAGS) $(IOMMU_DEVICE) > $(TARGET_DIR)/iommu.log; status=$$?; \
	cat $(TARGET_DIR)/iommu.log; \
	[ $$status -eq 33 ] || { echo "unexpected QEMU exit status $$status"; exit 1; }; \
	grep -q "^IOMMU found registers=0xfed80000 enabled=0" $(TARGET_DIR)/iommu.log || \
		{ echo "no IOMMU line in the boot log"; exit 1; }; \
	grep -q "^IOMMU translation on devices=65536 pass-through" $(TARGET_DIR)/iommu.log || \
		{ echo "translation was not turned on"; exit 1; }; \
	grep -q "^\[iommu\] display 00:01.0 stays pass-through" $(TARGET_DIR)/iommu.log || \
		{ echo "the display was not left pass-through"; exit 1; }; \
	echo "IOMMU OK: found through the IVRS table and turned on"

test:
	$(CARGO) test --workspace --target $(HOST_TARGET) --target-dir $(TARGET_DIR) $(HOST_ONLY)
	$(CARGO) test -p rabbit-uefi --lib \
		--target $(HOST_TARGET) --target-dir $(TARGET_DIR)
	$(CARGO) test --manifest-path $(INFER_DIR)/Cargo.toml --lib \
		--target $(HOST_TARGET) --target-dir $(TARGET_DIR)/infer-host
	$(CARGO) test --manifest-path $(AGENT_DIR)/Cargo.toml \
		--target $(HOST_TARGET) --target-dir $(TARGET_DIR)/agent-host
	$(CARGO) test --manifest-path $(INITRAMFS_DIR)/Cargo.toml \
		--target $(HOST_TARGET) --target-dir $(TARGET_DIR)/initramfs-host
	$(CARGO) test --manifest-path $(NET_DIR)/Cargo.toml \
		--target $(HOST_TARGET) --target-dir $(TARGET_DIR)/net-host
	$(CARGO) test --manifest-path $(HTTP_DIR)/Cargo.toml \
		--target $(HOST_TARGET) --target-dir $(TARGET_DIR)/http-host
	$(CARGO) test --manifest-path rabbit-netclient/Cargo.toml \
		--target $(HOST_TARGET) --target-dir $(TARGET_DIR)/netclient-host
	$(CARGO) test --manifest-path rabbit-netstream/Cargo.toml \
		--target $(HOST_TARGET) --target-dir $(TARGET_DIR)/netstream-host


fmt:
	$(CARGO) fmt --all
	$(CARGO) fmt --manifest-path rabbit-userland/Cargo.toml
	$(CARGO) fmt --manifest-path rabbit-bench/Cargo.toml
	$(CARGO) fmt --manifest-path $(INFER_DIR)/Cargo.toml
	$(CARGO) fmt --manifest-path $(AGENT_DIR)/Cargo.toml
	$(CARGO) fmt --manifest-path $(INITRAMFS_DIR)/Cargo.toml
	$(CARGO) fmt --manifest-path $(NET_DIR)/Cargo.toml
	$(CARGO) fmt --manifest-path $(HTTP_DIR)/Cargo.toml
	$(CARGO) fmt --manifest-path rabbit-netclient/Cargo.toml
	$(CARGO) fmt --manifest-path rabbit-netstream/Cargo.toml

fmt-check:
	$(CARGO) fmt --all -- --check
	$(CARGO) fmt --manifest-path rabbit-userland/Cargo.toml -- --check
	$(CARGO) fmt --manifest-path rabbit-bench/Cargo.toml -- --check
	$(CARGO) fmt --manifest-path $(INFER_DIR)/Cargo.toml -- --check
	$(CARGO) fmt --manifest-path $(AGENT_DIR)/Cargo.toml -- --check
	$(CARGO) fmt --manifest-path $(INITRAMFS_DIR)/Cargo.toml -- --check
	$(CARGO) fmt --manifest-path $(NET_DIR)/Cargo.toml -- --check
	$(CARGO) fmt --manifest-path $(HTTP_DIR)/Cargo.toml -- --check
	$(CARGO) fmt --manifest-path rabbit-netclient/Cargo.toml -- --check
	$(CARGO) fmt --manifest-path rabbit-netstream/Cargo.toml -- --check

# The kernel build reads the embedded user program, so both lint targets need
# the userland binary to exist.
clippy: userland
	$(CARGO) clippy --workspace --exclude rabbit-uefi --bins --lib $(KERNEL_FLAGS) -- -D warnings
	$(CARGO) clippy --manifest-path $(NET_DIR)/Cargo.toml --lib $(KERNEL_FLAGS) -- -D warnings
	$(CARGO) clippy --manifest-path $(HTTP_DIR)/Cargo.toml --lib $(KERNEL_FLAGS) -- -D warnings
	RUSTFLAGS="$(USERLAND_RUSTFLAGS)" $(CARGO) clippy $(USERLAND_FLAGS) -- -D warnings
	RUSTFLAGS="$(USERLAND_RUSTFLAGS)" $(CARGO) clippy $(BENCH_FLAGS) -- -D warnings
	RUSTFLAGS="$(USERLAND_RUSTFLAGS)" $(CARGO) clippy $(INFER_FLAGS) --bins --lib -- -D warnings
	RUSTFLAGS="$(USERLAND_RUSTFLAGS)" $(CARGO) clippy $(INFER_FLAGS) --features matvec-check --bins -- -D warnings
	RUSTFLAGS="$(USERLAND_RUSTFLAGS)" $(CARGO) clippy $(AGENT_FLAGS) --bins -- -D warnings
	RUSTFLAGS="$(USERLAND_RUSTFLAGS)" $(CARGO) clippy $(NETCLIENT_FLAGS) --bins -- -D warnings
	RUSTFLAGS="$(USERLAND_RUSTFLAGS)" $(CARGO) clippy $(NETSTREAM_FLAGS) --bins -- -D warnings

clippy-host:
	$(CARGO) clippy --workspace --all-targets --target $(HOST_TARGET) \
		--target-dir $(TARGET_DIR) $(HOST_ONLY) -- -D warnings
	$(CARGO) clippy -p rabbit-uefi --lib --tests --target $(HOST_TARGET) \
		--target-dir $(TARGET_DIR) -- -D warnings
	$(CARGO) clippy --manifest-path $(INFER_DIR)/Cargo.toml --all-targets \
		--target $(HOST_TARGET) --target-dir $(TARGET_DIR)/infer-host -- -D warnings
	$(CARGO) clippy --manifest-path $(AGENT_DIR)/Cargo.toml --all-targets \
		--target $(HOST_TARGET) --target-dir $(TARGET_DIR)/agent-host -- -D warnings
	$(CARGO) clippy --manifest-path $(INITRAMFS_DIR)/Cargo.toml --all-targets \
		--target $(HOST_TARGET) --target-dir $(TARGET_DIR)/initramfs-host -- -D warnings
	$(CARGO) clippy --manifest-path $(NET_DIR)/Cargo.toml --all-targets \
		--target $(HOST_TARGET) --target-dir $(TARGET_DIR)/net-host -- -D warnings
	$(CARGO) clippy --manifest-path $(HTTP_DIR)/Cargo.toml --all-targets \
		--target $(HOST_TARGET) --target-dir $(TARGET_DIR)/http-host -- -D warnings
	$(CARGO) clippy --manifest-path rabbit-netclient/Cargo.toml --all-targets \
		--target $(HOST_TARGET) --target-dir $(TARGET_DIR)/netclient-host -- -D warnings
	$(CARGO) clippy --manifest-path rabbit-netstream/Cargo.toml --all-targets \
		--target $(HOST_TARGET) --target-dir $(TARGET_DIR)/netstream-host -- -D warnings


check: userland
	$(CARGO) check --workspace --exclude rabbit-uefi --bins --lib $(KERNEL_FLAGS)

clean:
	$(CARGO) clean --target-dir $(TARGET_DIR)
	rm -rf $(TARGET_DIR) $(USERLAND_ELF) $(BENCH_ELF) $(NETCLIENT_ELF) $(NETSTREAM_ELF) $(INFER_ELF) $(INFER_INITRAMFS) \
		$(AGENT_ELF) $(AGENT_INITRAMFS) $(AGENT_NET_INITRAMFS) $(AGENT_NET_STAGE)
