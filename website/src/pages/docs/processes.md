---
title: "Processes, signals and dynamic linking: a plan"
description: "Issue [#16](https://github.com/NicolasBecasAzagra/Rabbit/issues/16). Written 2026-12-20. **Nothing of this is built.** The issue says it waits for \"what the software of an agent asks for\", and this do"
source: "docs/PROCESSES.md"
order: 10
layout: ../../layouts/DocLayout.astro
---
Issue [#16](https://github.com/NicolasBecasAzagra/Rabbit/issues/16). Written 2026-12-20.
**Nothing of this is built.** The issue says it waits for "what the software of an agent
asks for", and this document says what that is and in which order to build it, so the
work does not start from the hardest part.

## Where the kernel was when this was written

What is built since is in [What is built](#what-is-built-2026-12-23) and the sections after it.

| | today |
|---|---|
| processes | one, with the number 1; the threads of a program share one address space (`CLONE_VM`) under one lock ([`user/vm.rs`](https://github.com/NicolasBecasAzagra/Rabbit/blob/main/rabbit-kernel/src/user/vm.rs)) |
| `clone` | threads only: it needs `CLONE_VM` and `CLONE_THREAD`, anything else is `EINVAL` |
| `fork`, `vfork`, `execve`, `wait4` | not there |
| signals | `rt_sigaction` reports a default action and keeps none; `rt_sigprocmask` keeps no mask; `kill` and `tgkill` answer for process 1 only |
| dynamic linking | the loader reads static executables (and position independent ones that need no interpreter) |
| policy | one policy for the one program, installed once, enforced at `openat`, `newfstatat`, `socket`, `connect`, `sendto`, `bind`, `listen` and `accept` |

## What an agent asks for

An agent that does real work runs programs: a compiler, `git`, a formatter, `python`, a
shell one-liner. It does not ask for a distribution. It asks for four things, in this
order of how often they come up:

1. **Run a program and read what it printed** (`posix_spawn`, or `fork` and `execve`, and
   `wait4`, with a pipe for the output).
2. **Kill a program that runs too long** (a signal, and `wait4` to reap it).
3. **Programs that are not static** (a shared C library, `python` and its modules).
4. **A shell** (pipelines, redirections, job control), which is mostly 1 and 2 again.

## The order, and why

The cheap way in is not `fork`. A `fork` copies an address space, which needs one address
space for each process, copy on write to be affordable, and a rewrite of the one lock that
the whole of `vm.rs` stands on. But the way the standard library of `musl` starts a
program is `posix_spawn`, which is `clone(CLONE_VM | CLONE_VFORK)` followed by `execve` in
the child: the child shares the parent's memory until the `execve` replaces it, and the
parent waits. That asks for far less:

| step | what | exit criterion | the point where it stops |
|---|---|---|---|
| P0 | a table of processes: a number, a parent, an exit status, the state; `getpid`, `getppid`, `wait4` that reaps an exited child | a program makes a child thread of a new process and reads its status | the table needs the lock to be split and it cannot be split without a rewrite of `vm.rs`: then P0 is that rewrite, and is planned alone |
| P1 | `clone(CLONE_VM \| CLONE_VFORK)`: the parent sleeps until the child `execve`s or exits | the `posix_spawn` of `musl` returns in the parent with a child number | none expected |
| P2 | `execve`: a new address space for the new program, loaded as the first program is, with the arguments and the environment; the old one is released | a program starts another static program and `wait4` gives its status; the output goes through a pipe | the address space of a process must be separate from the one of the kernel's idle loop in a way the memory manager cannot yet do |
| P3 | the policy across `execve`: the child has the policy of the parent and **can only lose capabilities**; a new capability of the manifest, `exec`, lists the programs it may start by path and by digest | an attack of the table of the tool policy tries to `execve` a program that is not listed, and is refused | if a rule that cannot be bypassed by a path (a hard link, a `..`, a file written and then run) is not found, no `exec` is offered at all and the agent runs only what is in its initramfs |
| P4 | signals: delivery to a process, `rt_sigaction` with a handler, `rt_sigreturn`, the mask, `SIGKILL` that cannot be caught, `SIGCHLD` | a handler runs and the program goes on; `kill` stops a child that loops | none expected, but the frame of a signal is part of the ABI and needs care |
| P5 | `fork` proper: address space copy with copy on write | `fork` and `execve` of `busybox sh` run `ls \| wc -l` | the cost of the copy, measured, is worse than a `vfork` for every program the agent runs: then `fork` is not worth its complexity |
| P6 | dynamic linking: the loader of `musl` (`ld-musl`) as the interpreter, `mmap` of the shared objects, `PT_INTERP` read by the kernel | a dynamically linked program of a small library runs and resolves its symbols | the interpreter needs a call the kernel cannot give (`mprotect` of a file mapping, `MAP_FIXED` over a mapping) |
| P7 | the shell test suite: commands run on Rabbit and on mainline, the output compared byte for byte | the suite runs in the CI | what differs is the kernel's and not a deliberate choice |

P0 to P4 are what an agent needs. P5 to P7 are what "ordinary software" needs, and they
come after, in that order, only if the agent's software asks for them.

## What can go wrong

* **The policy is the product.** Everything the kernel enforces today is enforced for one
  program. A program that starts programs multiplies what the policy has to cover: the
  descriptors it hands on, the files it leaves, the sockets it opens before the install.
  Each of the attacks the tables already run has to be run again from a child, and the
  rule is that a child never has more than its parent (P3). A step that cannot keep that is
  not merged, whatever it unlocks.
* **The lock.** The one lock of the memory module is the cheapest thing that works for
  threads and the first thing a second address space breaks. P0 may be a rewrite, and the
  plan says so instead of pretending it is a table.
* **Zombies and signals are the ABI.** The values and the order of delivery are Linux's, and
  a test that runs the same program on mainline is the only way to be sure. Every step has
  one.
* **`fork` is not a goal.** It is the most expensive item and the least needed one.

## What is needed from outside

Nothing: no hardware, no server beyond the one the rest of the work uses. The sources are
the `musl` source of `posix_spawn`, `execve(2)`, `wait4(2)`, `signal(7)` and the `x86-64`
ABI of the signal frame, which are public.

## What reading `vm.rs` showed

The question above is answered: **P0 is a rewrite, not a table.** Everything the memory
module keeps is one global: the mapping table, the pin table, the program break and the
next free mapping address are statics, and the page tables are the kernel's own, with the
user half under PML4 entry 0 of one static root (`mm_pml4`). There is no `CR3` switch on
entry and no teardown on exit ([`user/paging.rs`](https://github.com/NicolasBecasAzagra/Rabbit/blob/main/rabbit-kernel/src/user/paging.rs),
[`user/mod.rs`](https://github.com/NicolasBecasAzagra/Rabbit/blob/main/rabbit-kernel/src/user/mod.rs)). So the first step is to turn those
statics into one value, an address space, that a process owns:

1. a struct that holds the mappings, the pins, the break, the next mapping address and its
   own PML4 (with the kernel half copied in);
2. one lock for each address space, and the global lock kept only for the frame allocator,
   so the order is fixed: address space, then memory manager;
3. `CR3` loaded when a thread of that process is scheduled, and the shoot-down of a
   removed translation sent only to the processors that run that address space;
4. the teardown on exit: the frames, then the page table pages (which the design today never
   gives back, and must start to).

Each of the four is its own pull request, and the whole set of tests that exists
(`run-smp-user`, the policy tables, the compared programs) must pass between them with one
process, so a step that changes nothing a program can see is the proof that it is right.

## What reading the context switch showed (P0.3)

`CR3` is written once, in the boot trampoline, and once more by each processor that starts
([`trampoline.s`](https://github.com/NicolasBecasAzagra/Rabbit/blob/main/rabbit-kernel/src/trampoline.s), [`ap_trampoline.s`](https://github.com/NicolasBecasAzagra/Rabbit/blob/main/rabbit-kernel/src/ap_trampoline.s)).
The context switch ([`context.s`](https://github.com/NicolasBecasAzagra/Rabbit/blob/main/rabbit-kernel/src/context.s)) saves the callee saved
registers and the two GS bases and nothing else. So the third step is small in code and
large in risk:

* a `cr3` field in the thread, written to `CR3` in the switch **only when it differs** from
  the running one, so a switch between threads of one process costs what it costs now;
* a new PML4 for a process made by copying entries 256 to 511 of the boot one. That is only
  correct while no PML4 entry of the kernel half is added after the copy; the plan is to
  fill every kernel half entry (the direct map, the kernel image, the MMIO window) at boot,
  so a copy is always complete, and to test that by comparing the two halves after each
  boot step;
* the shoot-down of a translation (`tlb.rs`) goes today to every processor; with several
  spaces it has to go to those that run the space, or to all of them with the space as a
  tag, which is the safe first version.

It is tried first with a second PML4 that is a copy of the first and a program that runs
under it, so that every test that exists still has to pass before a real second program
exists.

## What is built (2026-12-23)

| step | state | where |
|---|---|---|
| P0 | done: an `AddressSpace` value with its own lock and its own root (`user/space.rs`), the root loaded by the context switch, the space of the running thread read from the processor block, a second space made and given back whole, and a table of processes (`user/process.rs`) | PRs 136 to 139 |
| P1 | done: `clone` without `CLONE_THREAD` makes a process with its own pid; `wait4` collects it; `CLONE_VFORK` makes the parent sleep until the child ends or starts a program | PR 140 |
| P2 | done: `execve` of a static program of the archive into a new space; a process gives its memory back when it ends or execs again (the test loads the program into a space, releases it and finds no frame lost) | PRs 141 and 142 |
| P3 | done for what exists: the policy has a capability `exec` and a list of paths that may be started (wire format version 3); a path that is not listed is refused with `EACCES` whether the file exists or not, and the compromised table says `denied` for it | this branch |
| P4a | done: `kill` ends a child that loops in ring 3 (its threads stop at the next interrupt or system call), `wait4` reports the signal (`WIFSIGNALED`); a process signals itself and its children only, never the first process; the signals that stop a process answer `EINVAL` | this branch |
| P4b | done: `rt_sigaction` keeps the action, a signal with a handler is delivered where a thread goes back to ring 3 (the end of a system call, or the timer interrupt that finds it in ring 3) with the `rt_sigframe` of x86-64 Linux on the user stack, `rt_sigreturn` brings every register back through an `iretq` (RCX and R11 too) with the vector registers the handler may have used; the mask belongs to the thread, the pending set to the process; a sleep ends with `EINTR` when a signal comes; `SIGKILL` and `SIGSTOP` cannot be caught | this branch |
| P5 | done on 2026-12-23: `fork` with copy on write, below | |
| P6 | done: the kernel reads `PT_INTERP` and loads `ld-musl`, which maps the shared objects | [`rabbit-posix/dynamic`](https://github.com/NicolasBecasAzagra/Rabbit/blob/main/rabbit-posix/dynamic) |
| P7 | done: a shell script run by a static busybox, the same output in the guest and on Linux, in CI | [`rabbit-posix/suite.sh`](https://github.com/NicolasBecasAzagra/Rabbit/blob/main/rabbit-posix/suite.sh) |

Decisions the code shows, so they are not made twice:

* **The digest of the plan is not needed yet.** The list holds paths and not digests
  because `execve` reads only the archive, which is read only: a file the program wrote
  (in the store of `ramfs.rs`) can never be started, so a path names one set of bytes. The
  day `execve` reads writable files, the list needs the digest too.
* **A child cannot have more than its parent** because the policy is the kernel's and is
  installed once: a second install answers `EPERM`, and a child shares the table of
  descriptors and the policy with its parent. Narrowing for a child alone would need a
  policy for each process, which no test asks for yet.
* **`execve` needs a process with one thread** (`EAGAIN` otherwise), and passes no
  environment.
* The first process gives nothing back when it ends: the kernel stops there.

## Not done in the signals

No queue of real time
signals (a signal is pending or it is not), no `siginfo` beyond the number, the code (`SI_USER`) and the pid of the sender, a system call
that a handler interrupts fails with `EINTR` and is not restarted, and a fault (a bad
address, a division by zero) still ends the program and is not turned into `SIGSEGV` or
`SIGFPE` for a handler. The frame was compared with mainline Linux on 2026-12-21: the same
program, run on the runner and in the guest, prints what its handler sees (the distance from
the `ucontext` to the `siginfo`, the alignment, the red zone, the saved `RIP`, the masks, the
callee saved registers, `SA_NODEFER`, `SA_RESETHAND`, and what no program may do with
`SIGKILL` and `SIGSTOP`), and CI diffs the two outputs: they are identical. What the
comparison does not cover is the layout of the saved vector registers, which is this
kernel's own (the `fpstate` pointer points at it, but it is not the `XSAVE` format of Linux),
and any field of the frame the program does not read.

## The POSIX suite and the faults (2026-12-23)

[`rabbit-posix`](https://github.com/NicolasBecasAzagra/Rabbit/blob/main/rabbit-posix) is a static C program that prints what it observes. It runs
in the guest (`make run-posix`) and natively on the runner, and CI compares the two outputs
line by line.

A fault of a program is now a signal: `SIGSEGV` (with `SEGV_MAPERR`, `SEGV_ACCERR` or
`SI_KERNEL`), `SIGFPE`, `SIGILL`, `SIGTRAP` and `SIGBUS`, with `si_addr` and the `trapno`, `err`
and `cr2` of the `sigcontext`. A handler may repair the cause and return, or leave with
`siglongjmp`. Without a handler, or with the signal blocked or ignored, the process ends with
the signal and its parent sees it in `wait4`; the first process still ends the boot with the
report, as before. A handler at an address outside the user half ends the program instead of
reaching `iretq`, which on a real processor faults in ring 0 (QEMU with its own emulation
delivers it in ring 3, so this was not reproduced). `tkill`, which `raise` of musl uses, was
missing and is there.

`sigaltstack` and `SA_ONSTACK` work, for a thread each: a program recovers from the overflow
of its stack. `SS_AUTODISARM` is refused, and `rt_sigreturn` does not restore the alternate
stack from a `ucontext` the handler changed.

The older notes below say that a fault ends the program and is not turned into a signal: that
was true until this change.

## Descriptors and pipes (2026-12-23)

Each process has its own table of descriptors, as in Linux: a new process gets a copy, `dup`
and the copy share the offset, `close-on-exec` works, and a pipe holds 64 KiB, blocks, ends
with zero when nobody writes and with `EPIPE` and `SIGPIPE` when nobody reads. A `write` of up
to 4096 bytes to a pipe is never split. The console and a socket still answer at once: the
console reads as at its end and a socket with nothing gives `EAGAIN` whatever its flags. `poll`
reports data and room but not `POLLHUP`.

Where the text above says that a child shares the table of descriptors with its parent: it did,
until this change.

## `fork` (2026-12-23)

`fork`, `vfork` and `clone` without `CLONE_VM` work. The frames are shared and copied on the
first write; 2 MiB pages are split first; pages held by `mlock` are copied at once; the pages
of a device are not passed on. `SIGCHLD`, `rt_sigsuspend`, the vector registers of the child,
orphans (their parent reads as 1 and nobody has to wait for them) and futexes kept apart by
address space go with it. The suite forks 600 times with a megabyte written in each.

Building it showed four faults that were there before (see the commit that fixes them): the
worst made a process return into the code of its child.

The cost of a `fork` was measured on 2026-12-24
([data](https://github.com/NicolasBecasAzagra/Rabbit/blob/main/bench/results/fork-kvm-runners/README.md)): 9 to 47 times that of Linux,
not profiled then. Two costs of it were removed on 2026-12-27: 0.9 to 8.5 times now. `SA_RESTART` came on 2026-12-28: a `read`, a `write` or a
wait that a handler interrupts goes on when the handler asked for it, and `poll` and the
sleeps fail with `EINTR`, as on Linux. Not built: process groups and job control; `CLD_*`
codes in the `siginfo` of `SIGCHLD`. A child may signal its parent when no policy is installed; with
one it may not, so that a restrained program cannot end the one that watches it.

## Running out of memory

A program that took all the memory and then wrote to a file halted the machine: the kernel
allocates for a program from a heap that panics when there is nothing left (reproduced with
`make run-hog` before the fix). Now no program is given the last eighth of the memory (at most
32 MiB), and the large allocations made for a program (the data of a file, the buffer of a
pipe, the lists of a `fork`, a new address space) answer an error when they fail. What is not
shown: the small allocations of the kernel are still infallible and rely on the reserve, whose
size is chosen and not derived from a bound on what the kernel can be made to hold.

## Running the commands of `busybox` (2026-12-28)

About a hundred commands of a static `busybox` were run in the guest, and what failed was
followed to its cause.

* The kernel halted with `allocation FAILED` after some dozens of programs, with nearly all
  memory free: the heap gave each size class four frames and no more.
* `execve` kept what it copied of `argv` and `envp`, 672 bytes a program in that shell: it
  entered the new program from a function that never returned.
* A second release of a block of the heap was accepted while other blocks of its size were
  in use. A test showed it; it was not seen to happen in the kernel.
* `truncate`, `ftruncate`, `pwrite`, `fsync`, `fdatasync`, `utimensat`, `chmod`, `chown` and
  a `umask` that is kept were missing. The files a program makes now have times, an owner and
  permissions; the archive is read only and has none of its own.

Two things came after that run. `mmap` never gave an address out again, so a program that
maps and unmaps for long enough could map no more; it now takes the lowest free range. And
`/proc/meminfo` is there, made when it is read, which is what `free` needs, and each
process has `stat`, `cmdline` and `comm` there, which is what `ps` reads. The times and sizes
in `stat` are zero, since Rabbit does not count them, and a process that is not the caller
reads as sleeping. `top` wants `/proc/stat` as well, the time of each processor, and does not
run.

Symbolic links can be made among the files a program makes, and lead anywhere. They keep the
rule the archive already had: with a policy installed no link is followed and none can be
made, so the path the policy checked is the path that is used. `open` also refuses now a name
that exists when `O_EXCL` asks for a new one, which it did not.

Several fixed limits were low for ordinary programs and were raised: processes from 32 to
64, threads from 32 to 128, descriptors of a process from 64 to 256, pipes from 16 to 64,
sockets from 8 to 32 and files a program makes from 64 to 1024, their contents still 8 MiB in
all. `getrlimit` had said 1024 descriptors when there were 64; it now says the real number.

Still missing then: hard links, the rest of `/proc`, priorities, `setsid` and job control,
and the log of the kernel. Every program runs as root, so permissions are reported and deny
nothing.

## Running `git`, `sqlite3` and `python3` (2026-12-29)

The packages of Alpine 3.25 and what they depend on were put in the archive and run in the
guest, one command of each at a time, and what failed was followed to its cause. They are
not in the repository and CI does not run them: what CI holds is a test in the suite for
each thing that was added or fixed, with the same output on Linux.

Added: `select`, `pselect6` and `epoll` (by level: `EPOLLET` is refused), `alarm` and the
interval timer, `socketpair`, record locks of `fcntl`, `MAP_SHARED` of the files a program
makes, `msync`, hard links, `/dev/shm`, `pwritev2`, `sendfile`, the `ioctl` requests that
set the flags of a descriptor, process groups and sessions, and local sockets.

Four of the causes were not missing calls but wrong answers, with no error:

* `MAP_SHARED` was not read. After a `fork`, shared memory was two private copies.
* `kill(0, signal)` answered success and sent nothing.
* The ends of a `socketpair` did not say they were sockets.
* A file that was removed while mapped gave its inode number to the next one. `musl` tells
  semaphores apart by that number, so the second semaphore of Python was the first one.

What runs: `git init`, `add`, `commit`, `log`, `status` and `diff`; `sqlite3` with a rollback
journal and in WAL mode; `python3` with threads, `subprocess`, `tempfile`, `sqlite3`, `mmap`,
`select`, `epoll`, `alarm`, and `multiprocessing`.

The default start method of `multiprocessing` in Python 3.14 (`forkserver`) needed more:
`AF_UNIX` stream sockets with a name, descriptors passed with `SCM_RIGHTS`, `statfs`, and a
signal from a process to one that is not its child, which is now allowed when no policy is
installed. With those, `Process`, `Queue`, `Pool` and `Value` work with `forkserver`,
`spawn` and `fork`. Under a policy the local family stays unknown to `socket`, and a
process signals only itself and its children.

The files a program makes may now be 64 MiB each and 256 MiB in all, where they were 1 MiB
and 8 MiB; their frames come from the memory of programs, so the reserve of the kernel is
not touched.

`top` of `busybox` runs: `/proc/stat`, `/proc/uptime` and the time of each process are
counted at each tick of the timer, by the clock. Load averages are not counted.

`top` then showed that a busy loop, alone on one processor but for three threads that were
waiting, got 26% of it (TCG, one run). A wait that looks again (`wait4`, a pipe,
`nanosleep`, `poll`) yielded and then halted the processor, with work queued or not. It
now halts only when every queued thread is waiting too, and the loop got 99%. The first
form of that fix failed in CI under KVM, with a TLB shootdown nobody answered: a wait that
does not halt must still open interrupts in each turn.

The same fix left a fault on the other processors than the first, found from `top` in a
capture: their idle loop waits in the queue and was counted as work, so a program that only
slept kept a processor spinning. With four processors and a `sleep`, QEMU took 102% of a
host core, and 15% once corrected (one run each, TCG). `make run-shell` checks it now.

What does not: a shared mapping does not grow with `mremap`; and a
policy, which follows no link, keeps a distribution from loading the libraries it names
through one.

## A shell at the serial line (2026-12-29)

With `rabbit.tty` on the command line of the kernel, the serial line is read and the standard
input is a terminal: lines can be edited, `Ctrl+C` and `Ctrl+\` signal the group in the
foreground, `Ctrl+D` ends the file, and the `ioctl` requests of a terminal answer. `make
shell` builds the archive of the suite and starts `busybox sh` in it under QEMU; `exit` ends
the boot. `make run-shell`, which CI runs, types at it and checks what comes back.

Without the word nothing changes: the standard input is empty, which is what the boots that
run by themselves expect. Job control is there, and the window is taken to be 80 by 24 where
there is no screen.

A keyboard behind an 8042 controller is read the same way,
for the day the console is on a screen: many laptops emulate one. A keyboard on USB is read
on every xHCI controller (up to eight), when it uses the boot protocol: on a port of the
controller itself or behind hubs, there at the boot or plugged in later, which a thread of the
kernel sees (`make run-usb-hub`, in QEMU only, whose hub is a full speed one). The console of the screen takes a backspace and erases, and does not show the other
control sequences.

Its layout is US unless the command line says `rabbit.kbd=es`, or another of `latam`, `uk`,
`de`, `fr`, `it`, `pt`, `br`, `dvorak` and `colemak`; `keymap NAME` changes it in the shell,
through two `ioctl` requests of Rabbit alone on the terminal (`0x5260`, `0x5261`), and a program
under a policy is refused the change. The tables follow those of xkeyboard-config. AltGr and
the dead accents work, characters are typed in UTF-8, the console has the letters they need,
and a backspace in canonical mode takes a whole character. Not there: the function keys, Alt at
the left, the lights of the keyboard, and writing systems other than Latin. `make run-shell` types in each layout, on the PS/2 and on the USB keyboard of QEMU, the keys
they differ most on; AltGr and the dead accents are typed there in the Spanish one only.

`/proc/loadavg` and `sysinfo` give the load averages over one, five and fifteen minutes, from
a count every five seconds of the threads that run or wait for a processor, with the
arithmetic of Linux. Waits for a disk are not counted apart, the total counted is that of
processes rather than threads, and the last process identifier is the caller's. In QEMU with
four processors, an idle shell read 0.03 and two loops after a minute 1.33 (one run).

With a terminal, `reboot(2)` with the numbers of Linux turns the machine off (the S5 state of
ACPI) or restarts it (the reset register, else the keyboard controller); `poweroff` and
`reboot` are the commands. A boot without a terminal refuses it as before, so that its status
is the program's, and so does a program under a policy. Both have been run in QEMU only (`make run-usb` restarts and boots the stick again),
and it flushes nothing: a program must have synced what it wrote to a disk.

The console of the screen now has sixteen colours, a cursor, and scrolls a quarter of the
screen at a time, since video memory is never read back; the letters that hang under a line
do. It follows the sequences that move the cursor, erase and choose colours. The shell
opens with the logo of the project in braille beside what the machine says of itself, a prompt
of two lines, and `help` lists what there is. All
of this was tried in QEMU, not on a machine.

## Job control (2026-12-29)

`SIGSTOP`, `SIGTSTP`, `SIGTTIN` and `SIGTTOU` stop a process and `SIGCONT` lets it go on;
`wait4` reports both to the parent, which gets `SIGCHLD`. A stopped process stays where it
was: its threads are held in the kernel on their way back to the program and inside their
waits. `Ctrl+Z` suspends the group in the foreground and a group that reads the terminal
from behind is stopped. `SIGTTOU` is not sent to one that writes. The first process is not
stopped.

## Priorities

`nice`, `getpriority` and `setpriority` are kept, inherited and shown in `/proc`. They change
the turn of a thread on its processor: one that gives way has a tick where a plain one has
two, and a favoured one up to six times a plain one. That is coarser than Linux, where 19
against 0 is a few per cent and here about a third. Under a policy a program may only give
way.

## Local datagrams

`AF_UNIX` datagram sockets and `socketpair` of datagrams keep the ends of each message: by
name or between the two of a pair, up to 4096 bytes a message and eight waiting on a socket,
with `MSG_PEEK`, `MSG_TRUNC` and `MSG_DONTWAIT`. No descriptors are passed over them.

## What this does not show

The dynamic program runs with the loader of `musl` and, since 2026-12-24, with that of `glibc`;
CI runs the suite built against both and compares it with Linux. What `glibc` loads from files
of a system (NSS, locales) was not tried, and neither was a userland of a distribution. The sections of this document are written in the order the work
was done, so an earlier one may describe as missing what a later one builds.

**One hang, not explained.** On 2026-12-24 a boot of the glibc suite in CI (run
[51611454555](https://github.com/NicolasBecasAzagra/Rabbit/actions/runs/51611454555))
stopped printing where the script kills a `sleep 30`, until the job killed it ten
minutes later. The same commit passed when it was run again, 612 runs of the
suite in CI and 160 on another machine did not repeat it, and no cause is known.
CI now runs the suite under `bench/qemu-watch.py`, which says where the
processors are when a boot does not end.

Dynamic linking (P6) and the shell suite (P7).
