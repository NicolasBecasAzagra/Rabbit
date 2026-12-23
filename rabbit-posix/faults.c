// SPDX-License-Identifier: GPL-2.0-only
// Faults of a program turned into signals. The same static program runs on
// Linux and on Rabbit and the two outputs have to be identical.

#define _GNU_SOURCE
#include <errno.h>
#include <sched.h>
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#include "posix.h"

static sigjmp_buf back;
static volatile sig_atomic_t seen_signal, seen_code;
static void *volatile seen_address;
static char *volatile guarded;
// Addresses no program has, in variables so the compiler does not reason on them.
static volatile uintptr_t low = 16, beyond = 0x1234000000000000ull;

static void jump_out(int signal, siginfo_t *info, void *context)
{
	(void)context;
	seen_signal = signal;
	seen_code = info->si_code;
	seen_address = info->si_addr;
	siglongjmp(back, 1);
}

// Make the page writable and return: the store that faulted runs again.
static void open_page(int signal, siginfo_t *info, void *context)
{
	(void)context;
	seen_signal = signal;
	seen_code = info->si_code;
	seen_address = info->si_addr;
	mprotect(guarded, 4096, PROT_READ | PROT_WRITE);
}

static void catch_fault(int signal, void (*handler)(int, siginfo_t *, void *))
{
	struct sigaction action;

	memset(&action, 0, sizeof action);
	action.sa_sigaction = handler;
	action.sa_flags = SA_SIGINFO;
	sigaction(signal, &action, 0);
}

static void forget(void)
{
	seen_signal = 0;
	seen_code = 0;
	seen_address = 0;
}

static void report(const char *name, const void *expected)
{
	say("fault %s signal=%d code=%d address=%s\n", name, (int)seen_signal,
	    (int)seen_code, seen_address == expected ? "expected" : "other");
}

static int die_of_null(void *unused)
{
	(void)unused;
	signal(SIGSEGV, SIG_DFL);
	*(volatile int *)low = 1;
	return 0;
}

static int die_blocked(void *unused)
{
	sigset_t set;

	(void)unused;
	// A fault whose signal is blocked ends the program, handler or not.
	sigemptyset(&set);
	sigaddset(&set, SIGSEGV);
	sigprocmask(SIG_BLOCK, &set, 0);
	*(volatile int *)low = 1;
	return 0;
}

static int die_bad_handler(void *unused)
{
	(void)unused;
	// A handler at an address no program can execute. The kernel must end
	// the program and not fault itself. The fault that follows on Linux is
	// not to reach the handler inherited from the parent, which would jump
	// into the parent's stack.
	signal(SIGSEGV, SIG_DFL);
	signal(SIGUSR1, (void (*)(int))0x800000000000ull);
	// Not raise(): in a child that shares the memory, musl names the parent.
	kill(getpid(), SIGUSR1);
	return 0;
}

static void child_ends(const char *name, int (*entry)(void *))
{
	static char stack[65536] __attribute__((aligned(16)));
	int status = 0;
	int pid = clone(entry, stack + sizeof stack,
			CLONE_VM | CLONE_VFORK | SIGCHLD, 0);

	if (pid < 0 || waitpid(pid, &status, 0) != pid) {
		say("fault child %s: no child, errno=%d\n", name, errno);
		return;
	}
	say("fault child %s signaled=%d signal=%d\n", name,
	    !!WIFSIGNALED(status), WIFSIGNALED(status) ? WTERMSIG(status) : 0);
}

void faults(void)
{
	volatile int zero = 0, one = 1;
	char *page;

	catch_fault(SIGSEGV, jump_out);
	if (!sigsetjmp(back, 1))
		*(volatile int *)low = 1;
	report("unmapped", (void *)16);

	// The mask came back with the jump, so a second fault is caught too.
	page = mmap(0, 4096, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	guarded = page;
	forget();
	catch_fault(SIGSEGV, open_page);
	page[100] = 7;
	report("read-only", page + 100);
	say("fault read-only retried value=%d\n", page[100]);
	munmap(page, 4096);

	forget();
	catch_fault(SIGSEGV, jump_out);
	if (!sigsetjmp(back, 1))
		*(volatile int *)beyond = 1;
	report("non-canonical", 0);

	forget();
	catch_fault(SIGFPE, jump_out);
	if (!sigsetjmp(back, 1))
		zero = one / zero;
	say("fault divide signal=%d code=%d\n", (int)seen_signal, (int)seen_code);

	forget();
	catch_fault(SIGILL, jump_out);
	if (!sigsetjmp(back, 1))
		__asm__ volatile("ud2");
	say("fault opcode signal=%d code=%d\n", (int)seen_signal, (int)seen_code);

	signal(SIGUSR1, (void (*)(int))SIG_IGN);
	say("fault raise ignored=%d\n", raise(SIGUSR1));

	child_ends("null", die_of_null);
	child_ends("blocked", die_blocked);
	child_ends("bad-handler", die_bad_handler);
}
