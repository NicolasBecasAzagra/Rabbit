/**
 * Every fact of the site lives here, so the numbers in the pages are the
 * numbers of the repository. Nothing is written twice: the benchmark table is
 * the table of README.md, the milestones are the ladder of docs/ARCHITECTURE.md.
 */

export const meta = {
  name: 'Rabbit',
  tagline: 'A Linux-ABI-compatible operating system kernel written in Rust.',
  description:
    'Rabbit is a Linux-ABI-compatible operating system kernel written in Rust.',
  repo: 'https://github.com/NicolasBecasAzagra/Rabbit',
  repoPath: 'NicolasBecasAzagra/Rabbit',
  license: 'GPL-2.0-only',
  licenseUrl: 'https://github.com/NicolasBecasAzagra/Rabbit/blob/main/LICENSE',
  author: 'Nicolas Becas Azagra',
  toolchain: 'nightly-2026-10-24',
  emu: 'QEMU 8.2.2',
  reference: 'Linux 7.3.0',
  status: 'In development. Not production ready.',
} as const;

/** Where every figure of the hero was measured; it travels with the number. */
export const benchmarkContext = 'QEMU TCG, an emulator';

export type Layer = {
  id: string;
  name: string;
  role: string;
  body: string;
  crates: string[];
  differentiator: string;
};

export const layers: Layer[] = [
  {
    id: 'kernel',
    name: 'The kernel',
    role: 'A kernel that does less',
    body: 'No page table isolation, no LSM, no audit, no cgroups, and no hook framework: the one check on the system call path is the tool policy. Demand paging, large pages, a scheduler with a short tail and real multiprocessing. Every number is published, including the losses.',
    crates: [
      'rabbit-kernel',
      'rabbit-arch',
      'rabbit-mm',
      'rabbit-sched',
      'rabbit-elf',
      'rabbit-initramfs',
      'rabbit-bootinfo',
      'rabbit-drivers',
    ],
    differentiator:
      'Under KVM on one physical server, system calls, thread and futex operations are cheaper than on Linux 7.3.0, and a memory fault still costs more.',
  },
  {
    id: 'runtime',
    name: 'The runtime',
    role: 'A runtime that serves a model',
    body: 'The weights come from the initramfs, mapped and kept resident, or from an NVMe disk, read once into memory. A decoder written from scratch reads them: RMSNorm, rotary embeddings, grouped query attention, the gated feed forward block and a key value cache, in integer arithmetic with a tiled attention. On one thread, it writes 1.29x to 1.52x as fast as llama.cpp and reads a long prompt 1.05x to 1.09x as fast, with the same logits bit for bit. A short prompt is a smaller gain, 1.02x to 1.06x, and the 5% is not firm there.',
    crates: ['rabbit-infer', 'rabbit-initramfs'],
    differentiator: 'No dependency outside the Rust standard library.',
  },
  {
    id: 'agent',
    name: 'The agent',
    role: 'An agent that acts',
    body: 'The model answers with a tool call, the program runs the tool, and the model answers again. The shape of the call is not a request in the prompt but an automaton over bytes: the answer cannot be anything but a well formed call of a declared tool, with the keys that tool needs, each of them once, with the type the tool expects. The tools read, write and list files, fetch over HTTPS and send datagrams, and the kernel limits each one to what its manifest declares. The agent also speaks the Model Context Protocol over standard input and output and over HTTP.',
    crates: ['rabbit-agent', 'rabbit-http'],
    differentiator: 'A grammar that forces the answer to be a well formed call of a declared tool.',
  },
  {
    id: 'network',
    name: 'The network',
    role: 'The hands that reach the world',
    body: 'The guest enumerates the bus, claims a network device, resolves the address of the gateway, and speaks IPv4, UDP and TCP with the socket calls of the Linux ABI. TLS 1.3 runs in the program, with the certificate, its dates and its name checked. A program can also listen and accept, but only under a policy that lists the port.',
    crates: ['rabbit-net', 'rabbit-netclient', 'rabbit-netstream', 'rabbit-http'],
    differentiator: 'A stack sized for the agent loop, not for the general case.',
  },
];

export const agentTools = [
  { name: 'read_file', what: 'Read a file of the machine.' },
  { name: 'list_dir', what: 'List a directory, of the archive and of the writable store.' },
  { name: 'write_file', what: 'Write a file, to a store in memory (64 files, 1 MiB each).' },
  { name: 'compute', what: 'Run a computation.' },
  { name: 'net_send', what: 'Send a datagram over UDP.' },
  { name: 'http_get', what: 'Call an API over HTTP or HTTPS.' },
  { name: 'done', what: 'End the loop with an answer.' },
];

export type MilestoneState = 'done' | 'next' | 'deferred';

export type Milestone = {
  id: string;
  name: string;
  delivers: string;
  state: MilestoneState;
  exit?: string;
  verification?: string;
};

export const milestones: Milestone[] = [
  {
    id: 'M0',
    name: 'Boot',
    delivers: 'Xen PVH handover, serial output, physical memory map.',
    state: 'done',
    exit: 'Serial log contains "Rabbit: boot OK" and QEMU exits 33.',
    verification: 'Headless QEMU with a serial assertion.',
  },
  {
    id: 'M1',
    name: 'Exceptions and timers',
    delivers: 'GDT, TSS with an IST stack, IDT, recoverable exceptions, 8259 PIC, PIT.',
    state: 'done',
    exit: 'Divide by zero prints "DIV0 RIP=..." and continues; 100 PIT ticks print "TICKS 100".',
    verification: 'Golden serial log.',
  },
  {
    id: 'M2',
    name: 'Memory',
    delivers: 'Buddy allocator, size class heap, higher half kernel, direct map.',
    state: 'done',
    exit: '10,000 allocate/free cycles without leaks or double frees; usable RAM matches -m.',
    verification: 'Host unit tests plus an on target self test.',
  },
  {
    id: 'M2b',
    name: 'Direct map only',
    delivers: 'The kernel reaches physical memory only through the direct map.',
    state: 'done',
    exit: 'The same byte read before and after the switch.',
    verification: 'On target self test.',
  },
  {
    id: 'M2c',
    name: 'Metadata in its own memory',
    delivers: 'Frame metadata carved out of the memory it describes, up to 512 GiB of RAM.',
    state: 'done',
    exit: 'A guest of 4 GiB boots, manages its memory and runs the workload.',
    verification: 'QEMU with -m 4G.',
  },
  {
    id: 'M3',
    name: 'Threads',
    delivers: 'Kernel threads, preemptive round robin scheduler, interrupt safe locks.',
    state: 'done',
    exit: '10 threads make progress under preemption with fair scheduling.',
    verification: 'On target self test.',
  },
  {
    id: 'M4',
    name: 'Userspace',
    delivers: 'Ring 3, SYSCALL/SYSRET, ELF64 loader, 60 Linux system calls.',
    state: 'done',
    exit: 'A statically linked hello prints and exits 0; the system calls return the same values as Linux.',
    verification: 'Golden log plus a diff against mainline.',
  },
  {
    id: 'M4b',
    name: 'A real userland',
    delivers: 'A standard library program running unmodified.',
    state: 'done',
    exit: 'A standard library program runs unmodified, prints and exits 0.',
    verification: 'Golden log.',
  },
  {
    id: 'M4c',
    name: 'Demand paging',
    delivers: 'Demand paging for anonymous mappings.',
    state: 'done',
    exit: 'An anonymous mapping faults its pages in on demand, and the per page tail measures a real fault.',
    verification: 'The weights workload against mainline.',
  },
  {
    id: 'E1',
    name: 'Initramfs',
    delivers: 'The initramfs as a read only file system.',
    state: 'done',
    exit: 'A user program reads a file from it.',
    verification: 'openat, read, lseek, fstat.',
  },
  {
    id: 'E2',
    name: 'File mapping and large pages',
    delivers: 'A file backed mapping and large pages.',
    state: 'done',
    exit: 'The weights are mapped with 2 MiB pages.',
    verification: 'The weights workload, before and after.',
  },
  {
    id: 'E2b',
    name: 'Resident weights',
    delivers: 'Large pages for file mappings and mlock residency of the weights.',
    state: 'done',
    exit: 'The weights are resident: mlock keeps them in memory and the pages are large.',
    verification: 'The "locked pages" line of the boot log.',
  },
  {
    id: 'E3a',
    name: 'Priorities',
    delivers: 'A scheduler with priorities and wakeup preemption.',
    state: 'done',
    exit: 'A scheduler with priorities and wakeup preemption.',
    verification: 'The threads workload and the wakeup test.',
  },
  {
    id: 'E3b',
    name: 'A short tail',
    delivers: 'The tail of the scheduler measured, and the policy that shortens it.',
    state: 'done',
    exit: 'The tail of a runnable thread stays inside a budget.',
    verification: 'The threads workload, published with its p99.',
  },
  {
    id: 'E4',
    name: 'The inference runtime',
    delivers: 'A real model, token for token against the reference.',
    state: 'done',
    exit: 'A Rust inference runtime generates the same tokens as the reference implementation.',
    verification: 'Token for token diff against the reference.',
  },
  {
    id: 'E5',
    name: 'The runtime measured',
    delivers: 'Tokens per second and time to first token, both kernels, same machine.',
    state: 'done',
    exit: 'Tokens per second and time to first token, both kernels, same machine.',
    verification: 'The rig, with the raw data published.',
  },
  {
    id: 'E6',
    name: 'The agent',
    delivers: 'Model, tool call, tool result and model, with a grammar that forces the call.',
    state: 'done',
    exit: 'The agent asks the model for a tool call, runs the tool and goes on, and the call is always well formed.',
    verification: 'The agent gate in CI, and the grammar tests.',
  },
  {
    id: 'E7',
    name: 'The agent measured',
    delivers: 'The latency of a step and the tokens of a step, on both kernels.',
    state: 'done',
    exit: 'The agent is measured on both kernels: the latency of a step and the tokens of a step.',
    verification: 'The rig, with the raw data published.',
  },
  {
    id: 'M8',
    name: 'The benchmark rig',
    delivers: 'Seventeen measurements, the comparison published with its raw data.',
    state: 'done',
    exit: 'Published benchmark report: raw CSV, median, p99, sigma, N >= 30.',
    verification: 'The bench scripts.',
  },
  {
    id: 'M9',
    name: 'SMP',
    delivers: 'ACPI MADT, INIT-SIPI-SIPI, LAPIC and IOAPIC, IPIs, four processors.',
    state: 'done',
    exit: 'Boots with 4 vCPUs; every processor runs its own threads and reports a heartbeat.',
    verification: 'Boot gate with four processors in CI.',
  },
  {
    id: 'M10',
    name: 'The network',
    delivers: 'The PCI bus, a virtio device, IPv4 and UDP, the sockets of the ABI.',
    state: 'done',
    exit: 'The kernel reaches the network: an agent calls an API and reads the answer.',
    verification: 'The networking gate in CI.',
  },
  {
    id: 'M12',
    name: 'TCP',
    delivers: 'TCP in the kernel, so the agent can speak HTTP.',
    state: 'done',
    exit: 'A request and a reply over TCP.',
    verification: 'The networking gate in CI, with a request and a reply over TCP.',
  },
  {
    id: 'E8',
    name: 'The tools of an agent',
    delivers: 'The agent writes a file and lists a directory: the tools need a file system the kernel serves.',
    state: 'done',
    exit: 'The tools need a file system the kernel serves.',
    verification: 'The tools against the same program on both kernels.',
  },
  {
    id: 'M11',
    name: 'A quantized checkpoint',
    delivers: 'A quantized model fits in the memory of the machine and keeps its answer.',
    state: 'done',
    exit: 'A quantized model fits in the memory of the machine and keeps its answer.',
    verification: 'The runtime against the reference, with the digest of the checkpoint.',
  },
  {
    id: 'M27',
    name: 'Groundwork for real hardware',
    delivers:
      'PCI behind bridges, the unity maps of the IVRS table, interrupt remapping, a modern virtio-net driver that the IOMMU limits, and the console on the screen of a UEFI boot. QEMU only: no physical machine has booted Rabbit.',
    state: 'done',
    exit: 'Each part has a boot test in QEMU: a device behind a bridge is driven and limited, the network card’s memory accesses appear in the trace of the IOMMU, and the last lines of the boot are read back from a picture of the screen.',
    verification: 'make run-device-bridge, run-nvme-bridge, run-device-unity, run-listen-iommu and run-uefi-screen in CI; docs/ACCELERATOR.md and docs/BOOT.md.',
  },
  {
    id: 'M26',
    name: 'Ordinary software',
    delivers:
      'fork with copy on write, a descriptor table for each process and pipes that block, faults turned into signals, sigaltstack, and dynamic linking with the loaders of musl and glibc. QEMU only; a distribution userland has not been tried.',
    state: 'done',
    exit: 'A static C program and a busybox shell script print the same in the guest and on Linux.',
    verification: 'make run-posix in CI, then diff with the output of the same files on the runner; docs/PROCESSES.md.',
  },
  {
    id: 'M28',
    name: 'Memory protections',
    delivers:
      'Data cannot be executed, code cannot be written, PROT_NONE holds, no page of the kernel is both writable and executable, SMEP, SMAP and UMIP where the processor has them, and the addresses of each program move. QEMU only; not audited.',
    state: 'done',
    exit: 'A program that tries each of those is stopped, as on Linux, and the kernel counts no writable and executable page.',
    verification: 'make run-posix in CI, then diff with Linux; the boot log line of the kernel pages, checked in CI.',
  },
  {
    id: 'M29',
    name: 'Running real programs',
    delivers:
      'About a hundred commands of busybox were run in the guest. The kernel no longer stops after a few dozen programs, execve keeps nothing, and a program can shorten a file, date it and set its permissions. QEMU only; many commands still need /proc, links or sockets that are not there.',
    state: 'done',
    exit: 'A thousand programs run one after another without losing memory, and what the new calls say is the same as on Linux.',
    verification: 'make run-posix in CI, then diff with Linux; the tests of the heap on the host.',
  },
  {
    id: 'M30',
    name: 'Room and behaviour of Linux',
    delivers:
      'Symbolic links, which a policy keeps from being followed; /proc for free and ps; SA_RESTART; and 64 processes, 128 threads, 256 descriptors, 64 pipes, 32 sockets and 1024 files. QEMU only; hard links, job control and top are not there.',
    state: 'done',
    exit: 'What each says is the same as on Linux, and under a policy no link is made or followed.',
    verification: 'make run-posix in CI, then diff with Linux; a child that installs a policy inside the suite.',
  },
  {
    id: 'M31',
    name: 'Programs of a distribution',
    delivers:
      'git, sqlite3 (WAL mode too) and python3 of Alpine run in the guest, with epoll, select, timers, process groups, shared memory, shared file mappings, hard links, record locks and local sockets. QEMU only.',
    state: 'done',
    exit: 'What each new call says is the same as on Linux, and a mapping of a file opened for reading is never made writable.',
    verification: 'make run-posix in CI, then diff with Linux. The runs of git, sqlite3 and python3 were by hand and are in docs/PROCESSES.md.',
  },
  {
    id: 'M25',
    name: 'Processes and signals',
    delivers:
      'A table of processes with wait4, clone that makes a process (with CLONE_VFORK, the posix_spawn of musl), an address space and a page table root for each program that is given back when it ends, execve of a static program under a policy that lists the programs that may be started, kill, and signal handlers with the Linux frame. QEMU only.',
    state: 'done',
    exit: 'A child that loops is ended by kill and wait4 reports the signal; a child that catches a signal runs its handler through the timer and exits with its own status; a program that is not listed is refused with EACCES; a released space keeps no frame.',
    verification: 'make run-smp-user in CI (lines SMP SPACE RELEASE OK, PROC spawn OK, EXEC unlisted refused, PROC kill OK, SIGNAL handlers OK); docs/PROCESSES.md.',
  },
  {
    id: 'M24',
    name: 'A model store and an image to boot',
    delivers:
      'A GUID partition table for the model disk, a store of models with their hashes checked, and the image of a stick that the firmware boots with the store on an NVMe disk. A hardware matrix lists every machine tried; today only virtual ones. QEMU only: no physical stick, no USB driver.',
    state: 'done',
    exit: 'A store with one good, one altered and one unsummed model is reported as such, and an updated image keeps the store byte for byte.',
    verification: 'make run-store, make run-image and python3 bench/matrix/check.py in CI.',
  },
  {
    id: 'M23',
    name: 'The chat endpoint of OpenAI',
    delivers:
      'POST /v1/chat/completions with and without a stream, over the model of the guest. Sampling, tools, logprobs and other endpoints are refused by name. It reads up to 16 connections and generates one answer at a time.',
    state: 'done',
    exit: 'The tokens of every answer equal those of the runtime called directly, and the published openai package works with only its base URL changed.',
    verification: 'make run-serve-api in CI, with the library; docs/API.md.',
  },
  {
    id: 'M22',
    name: 'The Model Context Protocol over HTTP',
    delivers:
      'The streamable HTTP transport of the protocol, with its Origin check and its error codes, served by the agent under a policy that lists one port, on Rabbit and on Linux.',
    state: 'done',
    exit: 'The same client gets the same answers from both kernels, request after request.',
    verification: 'make run-serve-mcp in CI, and the same client against the Linux build.',
  },
  {
    id: 'M21',
    name: 'Listening under a capability',
    delivers:
      'A program may bind, listen and accept (accept4) only with NetListen and a listed port; a listener forgets its peer after accept.',
    state: 'done',
    exit: 'A host client gets its line back on the listed port, and another port is refused.',
    verification: 'make run-listen in CI.',
  },
  {
    id: 'M20',
    name: 'A disk through NVMe',
    delivers:
      'A polled NVMe driver (admin queue and one I/O queue pair, first namespace, read only) and the disk mounted at /disk as a cpio archive read in place. The inference runtime loads its model from it: a 1.8 GB model in 2.1 s under KVM. Only an emulated controller was tried.',
    state: 'done',
    exit: 'A file of known hash is read through the ABI on 512 and 4096 byte blocks, also after a boot through UEFI, and the runtime generates the same tokens from the disk as from the archive.',
    verification: 'make run-nvme, make run-uefi-nvme and make infer-disk in CI; bench/results/nvme/ holds the timings.',
  },
  {
    id: 'M19',
    name: 'UEFI with an initramfs',
    delivers:
      'The UEFI loader reads \\initramfs.cpio and \\cmdline.txt from the boot volume and hands them over as the module and the command line. Tried in QEMU with OVMF only.',
    state: 'done',
    exit: 'The user program started through UEFI sees its arguments and the boot ends with status 33.',
    verification: 'make run-uefi-user in CI.',
  },
  {
    id: 'M18',
    name: 'The policy closed',
    delivers:
      'The gaps of the tool policy closed: bind, a faulting copy of user memory answers EFAULT, a socket opened before the install is refused, and Landlock measured on ABI 4 and on ABI 11 (a Linux 7.3.9 booted in QEMU).',
    state: 'done',
    exit: 'Every attack case is refused on Rabbit and the same raw calls give the same answer on Linux.',
    verification: 'The adversary and compromised tables in CI, and bench/results/policy/.',
  },
  {
    id: 'M17',
    name: 'Files, HTTPS and MCP',
    delivers:
      'A writable store in memory with getdents64, HTTPS in the program (rustls, a real getrandom, a wall clock, readv and writev), and the Model Context Protocol over standard input and output. One task fetches a page, keeps it, reads it back and lists it, on both kernels.',
    state: 'done',
    exit: 'The task finishes on Rabbit and on Linux with a certificate and a name checked; a wrong name and an expired certificate are refused.',
    verification: 'The HTTPS and MCP gates in CI; bench/results/https/ and bench/results/task/.',
  },
  {
    id: 'M16',
    name: 'Faster than llama.cpp on one CPU',
    delivers:
      'Tiled flash attention, integer kernels and a batched prompt in the runtime. On one thread it writes 1.29x to 1.52x as fast as llama.cpp and reads a prompt 1.02x to 1.09x as fast, with the same logits bit for bit.',
    state: 'done',
    exit: 'Five percent or more over llama.cpp on the same file and host, with the logits equal; the floor holds for writing and for a long prompt, not for a short one.',
    verification: 'bench/results/compare-kvm/models-20261218/ holds the raw runs, and a comparison row runs in CI under emulation.',
  },
  {
    id: 'M15',
    name: 'The rig under KVM',
    delivers:
      'The benchmark rig run with hardware acceleration on a physical server, and what it found: the vector state of a thread, a copy in mlock and the cost of a fault.',
    state: 'done',
    exit: 'The rig runs with --accel kvm on a host with /dev/kvm, every dataset names its acceleration mode, and the published table carries the emulation and the KVM columns.',
    verification: 'bench/results/kvm/ holds the raw runs, the five versions of the kernel and the scripts that derive every table.',
  },
  {
    id: 'M14',
    name: 'The tool policy',
    delivers:
      'The manifest of the tools of the agent, enforced by the kernel, and measured against Landlock and seccomp on Linux with the same binary.',
    state: 'done',
    exit: 'The kernel refuses a call outside the manifest and lets a call inside it through, checked in a boot with a network card in the CI.',
    verification: 'The CI steps print the tables, and bench/results/policy/ holds the raw lines of the run.',
  },
  {
    id: 'M13',
    name: 'TLS',
    delivers: 'TLS so the agent can read the certificate of an API. Done in the program, not in the kernel (M17).',
    state: 'done',
    exit: 'Against a server with a certificate.',
    verification: 'The HTTPS gate in CI.',
  },
  {
    id: 'v0.9',
    name: 'Real hardware',
    delivers: 'Rabbit boots on a named physical x86_64 machine, with a disk and a console, and runs the agent there. UEFI, an initramfs and an NVMe disk work in QEMU (M19, M20); the machine itself waits: the owner has none yet.',
    state: 'next',
    exit: 'A named machine boots Rabbit from a USB stick and the agent answers one task of the probe.',
    verification: 'The boot log of the machine, committed under bench/results/, and a second boot that reproduces it.',
  },
  {
    id: 'v0.10',
    name: 'Fast on the CPU',
    delivers: 'Vector kernels, the GGUF format and a model of one billion parameters or more, on the processor alone. Those three are done (issues 29, 30 and 31); AVX-512 is still open (issue 39).',
    state: 'done',
    exit: 'The SSE2 and AVX2 paths of Q8 and Q4 give the same tokens as the scalar path (AVX-512 is tracked apart until a machine can run it), and a model of one billion parameters or more runs with its weights mapped.',
    verification: 'Token for token against the reference in CI, and a dataset with the raw logs.',
  },
  {
    id: 'v0.11',
    name: 'The fair comparison',
    delivers: 'The same weights, machine and prompts on Rabbit and on llama.cpp over Linux, with the losses published. Measured on KVM hosts: the same llama.cpp binary runs within 1% of the same speed on both kernels; our own runtime writes 1.29x to 1.52x as fast as llama.cpp and reads a prompt 1.02x to 1.09x as fast (1.05x to 1.09x at 512 tokens) on four models (SmolLM2 135M, 360M and 1.7B, Qwen3-0.6B), giving the same logits bit for bit.',
    state: 'done',
    exit: 'Prefill and decode tokens per second, time to the first token and memory, with the spread of the runs and the acceleration mode of each row.',
    verification: 'Raw logs, a CSV and the script that derives each table. If no experiment beats the spread, the report says the operating system is not where the speed is.',
  },
  {
    id: 'v0.12',
    name: 'One accelerator',
    delivers: 'One integrated or discrete accelerator driven from the kernel, chosen after a written go or no-go. The decision is written (docs/ACCELERATOR.md): no driver until a machine with a device of the RDNA3 or RDNA4 family exists. The licence of the firmware is read. The groundwork that needs no device is built and tested in QEMU: the IOMMU with a domain per device, a Device capability in the policy, and the calls a program uses to drive a device with protected DMA, mapped registers, MSI and MSI-X interrupts and regions mapped wherever the firmware puts them.',
    state: 'next',
    exit: 'A matrix product computed by the device equals the CPU path within a stated tolerance, and the report says which is faster.',
    verification: 'A boot test on the named machine and a dataset with the raw logs.',
  },
  {
    id: 'v1.0',
    name: 'The standard',
    delivers: 'A bootable image, the API the clients already speak and a hardware matrix that lists only tested machines.',
    state: 'next',
    exit: 'An image boots on every machine of the matrix, an OpenAI compatible client works with only the base URL changed, and no row of the matrix lacks a log.',
    verification: 'A script builds and boot tests the image in CI, and a check fails if a row has no log.',
  },
  {
    id: 'M5',
    name: 'A shell',
    delivers: 'A busybox shell runs a script with pipes with the same output as Linux. Delivered with M26.',
    state: 'done',
    exit: 'The same output as Linux.',
    verification: 'make run-posix in CI, then diff with Linux.',
  },
  {
    id: 'M6',
    name: 'Dynamic linking',
    delivers: 'A musl dynamic binary runs from a read-only ext2 rootfs. Dynamic linking came with M26, from the initramfs; ext2 was not built.',
    state: 'deferred',
    exit: 'A musl dynamic binary runs from a read-only ext2 rootfs.',
    verification: 'Golden log.',
  },
  {
    id: 'M7',
    name: 'Signals and pipelines',
    delivers: 'A signal and pipeline test suite produces identical output to Linux. Delivered with M26.',
    state: 'done',
    exit: 'Identical output to Linux.',
    verification: 'make run-posix in CI, then diff with Linux.',
  },
];

export type Benchmark = {
  metric: string;
  rabbit: string;
  mainline: string;
  mainlineNoMitigations: string;
  group: 'operation' | 'inference' | 'agent';
  /**
   * 'recorded' rows are published but never compared: docs/BENCHMARKING.md rule 5
   * says the boot is recorded and is not a comparison of the kernels (the two reach
   * the first result by different paths), never read as a kernel property.
   */
  comparison?: 'compared' | 'recorded';
};

export const benchmarks: Benchmark[] = [
  {
    group: 'operation',
    metric: 'System call',
    rabbit: '376 ns',
    mainline: '29.3 us',
    mainlineNoMitigations: '1.04 us',
  },
  {
    group: 'operation',
    metric: 'Map and touch memory',
    rabbit: '6.83 ms/MiB',
    mainline: '25.8 ms/MiB',
    mainlineNoMitigations: '8.69 ms/MiB',
  },
  {
    group: 'operation',
    metric: 'Fault in memory, 4 KiB pages',
    rabbit: '2.01 ms/MiB',
    mainline: '44.6 ms/MiB',
    mainlineNoMitigations: '13.7 ms/MiB',
  },
  {
    group: 'operation',
    metric: 'Fault in memory, 2 MiB pages',
    rabbit: '825 us/MiB',
    mainline: '44.9 ms/MiB',
    mainlineNoMitigations: '13.0 ms/MiB',
  },
  {
    group: 'operation',
    metric: 'Futex round trip',
    rabbit: '6.53 us',
    mainline: '407 us',
    mainlineNoMitigations: '97.7 us',
  },
  {
    group: 'operation',
    metric: 'Four threads, spawn to join',
    rabbit: '620 us',
    mainline: '7.73 ms',
    mainlineNoMitigations: '4.59 ms',
  },
  {
    group: 'operation',
    metric: 'Boot to the first result',
    comparison: 'recorded',
    rabbit: '12.9 s',
    mainline: '206 s',
    mainlineNoMitigations: '63.8 s',
  },
  {
    group: 'operation',
    metric: 'Resident memory of the guest',
    rabbit: '319 MB',
    mainline: '476 MB',
    mainlineNoMitigations: '483 MB',
  },
  {
    group: 'inference',
    metric: 'Time to the first token',
    rabbit: '11.25 s',
    mainline: '24.67 s',
    mainlineNoMitigations: '22.82 s',
  },
  {
    group: 'inference',
    metric: 'Tokens per second',
    rabbit: '0.45 tok/s',
    mainline: '0.20 tok/s',
    mainlineNoMitigations: '0.21 tok/s',
  },
  {
    group: 'agent',
    metric: 'Seconds of an agent loop',
    rabbit: '821 s',
    mainline: '2793 s',
    mainlineNoMitigations: '2570 s',
  },
  {
    group: 'agent',
    metric: 'Resident memory with the model',
    rabbit: '857 MB',
    mainline: '1021 MB',
    mainlineNoMitigations: '1023 MB',
  },
];

export const benchmarkMethod = {
  headline: 'One processor. 512 MiB for the operations, 1024 MiB for the model and the agent.',
  detail:
    'QEMU 8.2.2, Linux 7.3.0 built from the mainline tree, the same initramfs and the same binary on both sides.',
  datasets: [
    { label: 'Physical server, KVM: the table, the five versions of the kernel and the diagnostics', path: 'bench/results/kvm/' },
    { label: 'Physical server, KVM: tokens per second per code path', path: 'bench/results/paths-kvm/' },
    { label: 'Physical server, KVM: Qwen3-1.7B and its agent', path: 'bench/results/qwen3-kvm/' },
    { label: 'Emulator: the operations', path: 'bench/results/vps-1cpu/' },
    { label: 'Emulator: the model', path: 'bench/results/inference-native/' },
    { label: 'Emulator: the agent', path: 'bench/results/agent/' },
  ],
};

export const benchmarkCaveats = [
  {
    title: 'The ratios of the emulator do not all hold',
    body: 'Under KVM on one physical server the advantages of 1.3 to 123 times seen in the emulator were 1.2 to 2.3 times, with 7.4 for the slowest 2 MiB fault, and three rows reversed: the fault in memory with 4 KiB and with 2 MiB pages, and the slowest fault of 4 KiB. The model and the agent loop are level with the reference kernel.',
  },
  {
    title: 'The KVM figures are one host',
    body: 'One processor model, an AMD Ryzen 5 PRO 3600 under a guest model of Intel, and one virtual processor, inside a virtual machine. It says nothing about other processors or more virtual processors. Rabbit has never booted directly on hardware.',
  },
  {
    title: 'The first KVM runs found two defects of Rabbit',
    body: 'The kernel did not save the vector registers when it switched threads, and it did not enable AVX, so the same binary ran different code on the two kernels. Both are fixed and the five versions measured on the way are published, with the loss that one of the fixes caused.',
  },
  {
    title: 'Every loss is published',
    body: 'The reference kernel without mitigations is measured too, and the batches where a boot did not finish are in the repository with the samples that are missing.',
  },
];

export const claims = [
  'Same userspace, same QEMU version, same machine model, same rootfs, same benchmark scripts, raw results committed to the repository.',
  'Every loss is published too. No cherry-picking, no "mitigations off" as the only comparison point.',
];

export const faq: { question: string; answer: string }[] = [
  {
    question: 'Is this Linux?',
    answer:
      'No. Rabbit is an x86_64 kernel written from scratch that is compatible with the Linux userspace ABI: the same system calls, the same struct layouts, the same ELF loading rules. It is not a distribution and it does not replace Linux.',
  },
  {
    question: 'Does it run on my machine?',
    answer:
      'So far it has run only in virtual machines: QEMU on x86_64, emulated or with KVM, also through UEFI. No physical computer has booted it, because the owner has no machine for it yet. The v0.3.3 pre-release is an image for a USB stick, for an x86_64 PC with UEFI: before writing it, read "The first boot on a PC" in docs/HARDWARE.md (the hardware matrix, under Docs), and report what happens with the boot report form of the repository.',
  },
  {
    question: 'What does it need?',
    answer:
      'In QEMU (8.2 or newer): 512 MiB of memory for the operations or 1024 MiB for the model and the agent, and a virtio network device for the network. On a PC, untried: x86_64 with UEFI, 2 GB of memory or more, a screen, a keyboard, a USB stick of 1 GB or more, and Secure Boot off. The full comparison against mainline Linux needs a Linux host.',
  },
  {
    question: 'Which models has it run?',
    answer:
      'On Rabbit: SmolLM2 135M, 360M and 1.7B and Qwen3-0.6B and 1.7B in GGUF Q8_0, with the same logits as llama.cpp bit for bit; the 135M also in bfloat16 and 4-bit (the 4-bit format changes the answer). Only Qwen3-1.7B finishes the agent task. The home page lists each one and where it ran.',
  },
  {
    question: 'Does the agent call cloud APIs?',
    answer:
      'The model is local, inside the initramfs or on an NVMe disk. The agent can also reach the network: a tool speaks HTTP or HTTPS to an API, checking the certificate, and another sends a datagram. Both are limited by the kernel to the addresses the manifest lists.',
  },
  {
    question: 'Is it safe to run?',
    answer:
      'It is not production ready, and it is not hardened on purpose: no KPTI and no retpoline. It has the memory protections of milestone M28, SMEP and SMAP among them where the processor has them, not audited. The threat model is a private single tenant VM, and the limitation is documented rather than quietly dropped.',
  },
  {
    question: 'What licence is it under?',
    answer:
      'GPL-2.0-only. Kernel crates may only use MIT, BSD or ISC licensed code, because GPL-2.0-only is incompatible with Apache-2.0-only.',
  },
  {
    question: 'Why should the benchmarks be believed?',
    answer:
      'Same host, same QEMU version, same machine model, same rootfs, same binary and same scripts. The raw CSV is committed, the losses are included, and the kernel with mitigations off is measured too, so the comparison cannot be cherry-picked.',
  },
  {
    question: 'How much of it was written by an AI agent?',
    answer:
      'All of it, and that is stated on purpose. The design decisions, the milestone criteria and the verification belong to a human; every milestone has an objective exit criterion that a machine checks in CI. The repository is the evidence.',
  },
];

export const build = {
  requirements: [
    { name: 'Rust nightly', detail: 'nightly-2026-10-24, pinned in rust-toolchain.toml.' },
    { name: 'Components', detail: 'rust-src, llvm-tools, rustfmt, clippy.' },
    { name: 'Target', detail: 'x86_64-unknown-linux-musl for the userland, installed by make musl-std.' },
    { name: 'QEMU', detail: 'qemu-system-x86_64, 8.2 or newer.' },
    { name: 'Shell and models', detail: 'cpio, python3, a musl C compiler and a static busybox (Ubuntu: musl-tools and busybox-static); curl for the models. Elsewhere set MUSL_SYSROOT, LLD and BUSYBOX for rabbit-posix/build.sh, with clang.' },
    { name: 'Disk images', detail: 'mtools, only if you build disk images.' },
  ],
  commands: [
    { cmd: 'make build', what: 'Build the kernel.' },
    { cmd: 'make run', what: 'Boot it in QEMU, serial on stdout.' },
    { cmd: 'make test', what: 'Host unit tests of every crate.' },
    { cmd: 'make fmt-check', what: 'The format of every crate.' },
    { cmd: 'make clippy', what: 'The clippy of every crate, for its target.' },
    { cmd: 'make clippy-host', what: 'The clippy of every crate, for the host.' },
    { cmd: 'make agent agent-initramfs', what: 'Build the agent and its initramfs.' },
    { cmd: 'make run-uefi-user', what: 'Boot the user program through UEFI with an initramfs and a command line (needs OVMF).' },
    { cmd: 'make run-nvme', what: 'Boot with an NVMe disk and read a file of known hash from it.' },
    { cmd: 'make infer-disk', what: 'Run the inference runtime with its model on the NVMe disk.' },
    { cmd: 'make shell', what: 'A shell in the guest, on the serial line (needs the musl tools of the POSIX suite).' },
    { cmd: 'make chat', what: 'The shell with two models to ask, in a guest of 2 GB.' },
    { cmd: 'make usb', what: 'The image of a stick that boots into that shell by UEFI (needs mtools).' },
    { cmd: 'make image', what: 'The same image with the models (needs mtools).' },
    { cmd: 'make print-kernel-path', what: 'Print the path of the built kernel.' },
  ],
  qemu: `qemu-system-x86_64 -M q35 -m 512M \\
  -kernel "$(make -s print-kernel-path)" \\
  -display none -monitor none -no-reboot -serial stdio \\
  -device isa-debug-exit,iobase=0xf4,iosize=0x04`,
  qemuNote: 'The boot ends with exit status 33, which means boot OK.',
  debug: `qemu-system-x86_64 -M q35 -m 512M \\
  -kernel "$(make -s print-kernel-path)" -s -S \\
  -display none -monitor none -no-reboot -serial stdio`,
  debugNote:
    'gdbstub on port 1234, CPU halted. Attach with lldb "$(make -s print-kernel-path)" and gdb-remote 1234 on macOS, or gdb and target remote :1234 on Linux.',
  install: `rustup toolchain install nightly-2026-10-24 \\
  --component rust-src --component llvm-tools --component rustfmt --component clippy`,
};

export const repository = [
  { crate: 'rabbit-arch', what: 'x86_64 hardware access, port I/O, boot trampoline' },
  { crate: 'rabbit-bootinfo', what: 'pure parsing of the PVH boot handover structures, and the helpers that build them from a UEFI memory map' },
  { crate: 'rabbit-drivers', what: '16550A UART, isa-debug-exit' },
  { crate: 'rabbit-mm', what: 'paging, the buddy allocator, the heap, the mappings' },
  { crate: 'rabbit-sched', what: 'the scheduler and its policy' },
  { crate: 'rabbit-elf', what: 'the ELF64 reader' },
  { crate: 'rabbit-initramfs', what: 'the reader of the cpio archive of the initramfs' },
  { crate: 'rabbit-uefi', what: 'the UEFI loader, a PE32+ application that starts the kernel from firmware' },
  { crate: 'rabbit-kernel', what: 'the no_std kernel binary' },
  { crate: 'rabbit-userland', what: 'the test program that runs unmodified in ring 3' },
  { crate: 'rabbit-bench', what: 'the workload that measures the kernel' },
  { crate: 'rabbit-infer', what: 'the inference runtime, the grammar, the merge encoder' },
  { crate: 'rabbit-agent', what: 'the agent loop, its tools, HTTPS, the Model Context Protocol and the attack tables' },
  { crate: 'rabbit-policy', what: 'the capability policy of a program, shared by the agent and the kernel' },
  { crate: 'rabbit-net', what: 'the protocols of the network path' },
  { crate: 'rabbit-netclient', what: 'the client of the network' },
  { crate: 'rabbit-netstream', what: 'the stream of the network' },
  { crate: 'rabbit-http', what: 'the HTTP of the agent' },
  { crate: 'bench', what: 'the rig, the workloads, the reference build, the datasets' },
  { crate: 'docs', what: 'roadmap, architecture, boot protocol, benchmarking, accelerator decision, VM setup' },
  { crate: 'scripts', what: 'the generator of the interrupt stubs' },
];

export const docs = [
  {
    slug: 'api',
    title: 'The API of the model',
    summary: 'The chat endpoint of OpenAI and the Model Context Protocol over HTTP: what is served, what is not, and how it is proved.',
    file: 'docs/API.md',
  },
  {
    slug: 'hardware',
    title: 'The hardware matrix',
    summary: 'Every machine that was tested, when and at which commit, with its boot log. Only virtual machines so far.',
    file: 'docs/HARDWARE.md',
  },
  {
    slug: 'accelerator',
    title: 'The accelerator decision',
    summary: 'A written go or no-go for the first accelerator: the route, what is not verified, the milestones and where the work stops.',
    file: 'docs/ACCELERATOR.md',
  },
  {
    slug: 'architecture',
    title: 'Architecture',
    summary: 'The crates, the design decisions, the milestone ladder, the risks and the stop rules.',
    file: 'docs/ARCHITECTURE.md',
  },
  {
    slug: 'boot',
    title: 'Boot protocol',
    summary: 'What the Xen PVH handover guarantees, the trampoline, the memory map and how to debug it.',
    file: 'docs/BOOT.md',
  },
  {
    slug: 'benchmarking',
    title: 'Benchmarking',
    summary: 'The method, the rig, the protocol and the raw numbers with their caveats.',
    file: 'docs/BENCHMARKING.md',
  },
  {
    slug: 'quantization',
    title: 'The quantized checkpoint',
    summary: 'The format of the quantized checkpoint, how to produce it and how to check it.',
    file: 'docs/QUANTIZATION.md',
  },
  {
    slug: 'learning',
    title: 'Learning path',
    summary: 'How to read the kernel and the userland, the experiments to run and the sources worth reading next.',
    file: 'docs/LEARNING.md',
  },
  {
    slug: 'vm-setup',
    title: 'The Linux build host',
    summary: 'How to build mainline Linux and a rootfs, and the artifact handoff for the comparison.',
    file: 'docs/VM-SETUP.md',
  },
  {
    slug: 'report',
    title: 'The report',
    summary: 'The measurements, the findings, the losses and the threats to validity.',
    file: 'REPORT.md',
  },
];


export const estimates = {
  effort: 'About 34 weeks in total for a solo developer with steady spare time, roughly 12 hours per week.',
};
