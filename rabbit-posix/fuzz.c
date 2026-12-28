// SPDX-License-Identifier: GPL-2.0-only
// Random system calls, to find the ones that bring the kernel down.
//
// Each round forks a child that makes calls with arguments drawn from values
// that are on the edges: pointers into its own memory, into the kernel and past
// the end of the address space, huge lengths, small descriptors. What a call
// answers is not checked: a child may die in any way. The kernel may not. It
// runs inside Rabbit only, never on the Linux the suite is compared with.

#define _GNU_SOURCE
#include <fcntl.h>
#include <signal.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/sysinfo.h>
#include <sys/wait.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>

#include "posix.h"

#define CALLS 120
#define SCRATCH (4 * 4096)

// Left out of the table: the calls that end or create processes (56, 57, 58, 60,
// 231, 435), signal others (62, 200, 234), stop the machine (169) or replace the
// policy the parent needs to go on (500).
static const int calls[] = {
	0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 24,
	25, 28, 32, 33, 35, 39, 41, 42, 43, 44, 45, 48, 49, 50, 51, 54, 59, 61, 63, 72, 74,
	75, 76, 77, 79, 80, 82, 83, 84, 87, 89, 90, 91, 92, 93, 94, 95, 96, 98, 99, 102, 104,
	107, 108, 110, 111, 130, 131, 149, 150, 157, 158, 162, 186, 202, 204, 217, 218, 221,
	228, 230, 257, 258, 260, 262, 263, 264, 267, 268, 269, 271, 273, 280, 288, 292, 293,
	302, 309, 316, 318, 324, 332, 334, 439, 501,
};

static uint64_t state;

static uint64_t next(void)
{
	state ^= state << 13;
	state ^= state >> 7;
	state ^= state << 17;
	return state;
}

static uint64_t value(const unsigned char *scratch)
{
	static const uint64_t edges[] = {
		0, 1, 2, 3, 4, 5, 8, 16, 64, 4095, 4096, 4097, 1u << 20, 0x7fffffff, 0x80000000u,
		0xffffffffu, 0x00007ffffffff000ull, 0x00007fffffffffffull, 0x0000800000000000ull,
		0xffff800000000000ull, 0xffff888000000000ull, 0xffffffff80000000ull,
		0x8000000000000000ull, ~0ull, ~0ull - 4095, -100ull /* AT_FDCWD */,
	};

	switch (next() % 6) {
	case 0:
		return (uint64_t)(uintptr_t)scratch + next() % SCRATCH;
	case 1:
		return (uint64_t)(uintptr_t)scratch + SCRATCH - next() % 16;
	case 2:
		return next() % 64;
	case 3:
		return next();
	default:
		return edges[next() % (sizeof edges / sizeof edges[0])];
	}
}

// `flags` are set in RFLAGS for the call alone: the kernel must not run with them.
static long raw(long number, uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t e, uint64_t f,
		uint64_t flags)
{
	register uint64_t r10 __asm__("r10") = d;
	register uint64_t r8 __asm__("r8") = e;
	register uint64_t r9 __asm__("r9") = f;
	long result;

	__asm__ volatile("subq $128, %%rsp\n\t"
			 "pushfq\n\t"
			 "orq %[flags], (%%rsp)\n\t"
			 "popfq\n\t"
			 "syscall\n\t"
			 "pushfq\n\t"
			 "andq $~0x44500, (%%rsp)\n\t"
			 "popfq\n\t"
			 "addq $128, %%rsp"
			 : "=a"(result)
			 : "a"(number), "D"(a), "S"(b), "d"(c), "r"(r10), "r"(r8), "r"(r9),
			   [flags] "r"(flags)
			 : "rcx", "r11", "memory");
	return result;
}

// The trap flag stops the program after the call: put it down and go on.
static void stop_stepping(int signal, siginfo_t *info, void *context)
{
	(void)signal;
	(void)info;
	((ucontext_t *)context)->uc_mcontext.gregs[REG_EFL] &= ~0x100L;
}

static void child(unsigned char *scratch)
{
	struct sigaction trap;

	memset(&trap, 0, sizeof trap);
	trap.sa_sigaction = stop_stepping;
	trap.sa_flags = SA_SIGINFO;
	sigaction(SIGTRAP, &trap, 0);
	// The console stays out of reach: what a child writes is noise.
	close(0);
	close(1);
	close(2);
	for (int call = 0; call < CALLS; call++) {
		// The scratch memory holds the structures the pointers lead to.
		for (int word = 0; word < 32; word++) {
			uint64_t *at = (uint64_t *)scratch + next() % (SCRATCH / 8);

			*at = value(scratch);
		}
		long number = calls[next() % (sizeof calls / sizeof calls[0])];

		// One call in eight with the flags a program may set: trap,
		// direction, nested task and alignment check.
		uint64_t flags = next() % 8 ? 0 : next() & 0x44500;

		raw(number, value(scratch), value(scratch), value(scratch), value(scratch),
		    value(scratch), value(scratch), flags);
	}
	raw(231, 0, 0, 0, 0, 0, 0, 0);
}

static long long milliseconds(void)
{
	struct timespec now = { 0, 0 };

	clock_gettime(CLOCK_MONOTONIC, &now);
	return now.tv_sec * 1000LL + now.tv_nsec / 1000000;
}

static void one_round(unsigned char *scratch)
{
	const struct timespec step = { 0, 1000000 };
	int status = 0;
	int pid = fork();

	if (pid == 0)
		child(scratch);
	if (pid < 0) {
		say("fuzz no child\n");
		exit(1);
	}
	// A call may wait for ever; the child is then killed, which is a test too.
	// By the clock: a short sleep may last a whole tick of the kernel.
	const long long deadline = milliseconds() + 200;

	while (milliseconds() < deadline) {
		if (waitpid(pid, &status, WNOHANG) == pid)
			return;
		nanosleep(&step, 0);
	}
	kill(pid, SIGKILL);
	waitpid(pid, &status, 0);
}

void fuzz(unsigned long long seed, int rounds)
{
	unsigned char *scratch = mmap(0, SCRATCH, PROT_READ | PROT_WRITE,
				      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);

	if (scratch == MAP_FAILED)
		exit(1);
	for (int round = 0; round < rounds; round++) {
		// Printed before the round, so a crash names the one to run again.
		say("fuzz seed=%llu round=%d\n", (unsigned long long)seed, round);
		state = (seed * 1000003u + round) * 0x9e3779b97f4a7c15ull + 1;
		one_round(scratch);
	}
	say("fuzz done rounds=%d calls=%d\n", rounds, rounds * CALLS);
}

// Touch new memory until about `left` bytes are free.
static void eat(unsigned long left)
{
	struct sysinfo info;

	for (;;) {
		if (sysinfo(&info))
			return;
		unsigned long free = info.freeram;

		if (free <= left + 4096)
			return;
		unsigned long piece = free - left;

		if (piece > (1u << 20))
			piece = 1u << 20;
		piece &= ~4095ul;
		volatile char *block = mmap(0, piece, PROT_READ | PROT_WRITE,
					    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
		if (block == MAP_FAILED)
			return;
		for (unsigned long at = 0; at < piece; at += 4096)
			block[at] = 1;
	}
}

// What the kernel needs memory of its own for. Any of these may fail.
static void ask(void)
{
	static char bytes[4096];
	char name[32];
	int ends[2];

	for (int i = 0; i < 40; i++) {
		if (!pipe(ends)) {
			fcntl(ends[1], F_SETFL, O_NONBLOCK);
			for (int k = 0; k < 16; k++)
				if (write(ends[1], bytes, sizeof bytes) < 0)
					break;
		}
		memcpy(name, "/hog-d0000", 11);
		name[7] = '0' + i / 10;
		name[8] = '0' + i % 10;
		mkdir(name, 0700);
		name[5] = 'f';
		int file = open(name, O_CREAT | O_WRONLY, 0600);

		if (file >= 0) {
			for (int k = 0; k < 64; k++)
				if (write(file, bytes, sizeof bytes) < 0)
					break;
		}
		socket(AF_INET, SOCK_STREAM, 0);
		int pid = fork();

		if (pid == 0)
			_exit(0);
		if (pid > 0)
			waitpid(pid, 0, 0);
	}
}

// With almost no memory left, the kernel has to answer errors and stay up.
void hog(void)
{
	static const unsigned long margins[] = {
		4u << 20, 1u << 20, 256u << 10, 64u << 10, 16u << 10, 0,
	};

	for (unsigned i = 0; i < sizeof margins / sizeof margins[0]; i++) {
		int status = 0;

		struct sysinfo info;

		sysinfo(&info);
		// The kernel keeps an eighth of the memory, at most 32 MiB, for itself:
		// the margins are above that, so the child gets to ask.
		unsigned long reserve = info.totalram / 8;

		if (reserve > (32u << 20))
			reserve = 32u << 20;
		say("fuzz hog margin=%lu\n", margins[i]);
		int pid = fork();

		if (pid == 0) {
			eat(reserve + margins[i]);
			ask();
			_exit(0);
		}
		if (pid < 0 || waitpid(pid, &status, 0) != pid) {
			say("fuzz hog no child\n");
			exit(1);
		}
		say("fuzz hog child signaled=%d\n", !!WIFSIGNALED(status));
	}
	say("fuzz hog done\n");
}
