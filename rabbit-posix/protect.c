// SPDX-License-Identifier: GPL-2.0-only
// What the protection of a page forbids: executing data, writing to code and
// touching a `PROT_NONE` page.

#define _GNU_SOURCE
#include <errno.h>
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/wait.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/utsname.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>

#include "posix.h"

#define PAGE 4096L

static sigjmp_buf back;
static volatile sig_atomic_t code;

static void jump(int signal, siginfo_t *info, void *context)
{
	(void)signal;
	(void)context;
	code = info->si_code;
	siglongjmp(back, 1);
}

// Zero when `action` ran to the end, else the code of its `SIGSEGV`.
static int faults_with(void (*action)(void *), void *argument)
{
	code = 0;
	if (!sigsetjmp(back, 1))
		action(argument);
	return code;
}

static void run(void *address)
{
	((void (*)(void))(uintptr_t)address)();
}

static void store(void *address)
{
	*(volatile char *)address = 1;
}

static void load(void *address)
{
	(void)*(volatile char *)address;
}

static __attribute__((noinline)) int answer(void)
{
	return 42;
}

// Three runs of one program: what each of the five places was in one of them is
// not what it was in all of them.
static void placed_at_random(void)
{
	static const char *const places[] = { "code", "stack", "mapping", "heap", "library" };
	unsigned long seen[3][5] = { 0 };
	int differs[5] = { 0 }, ran = 0;

	for (int run = 0; run < 3; run++) {
		char line[200] = { 0 };
		char *arguments[] = { "dynamic", "addresses", 0 };
		char *environment[] = { "LD_LIBRARY_PATH=lib", 0 };
		int ends[2], status = -1;
		long got, total = 0;
		pid_t child;

		if (pipe(ends))
			return;
		child = fork();
		if (child == 0) {
			dup2(ends[1], 1);
			close(ends[0]);
			execve("dynamic", arguments, environment);
			_exit(127);
		}
		close(ends[1]);
		while ((got = read(ends[0], line + total, sizeof line - 1 - total)) > 0)
			total += got;
		close(ends[0]);
		waitpid(child, &status, 0);
		ran += status == 0 && sscanf(line, "%lx %lx %lx %lx %lx", &seen[run][0], &seen[run][1],
					     &seen[run][2], &seen[run][3], &seen[run][4]) == 5;
	}
	for (int place = 0; place < 5; place++)
		differs[place] = seen[0][place] != seen[1][place] || seen[0][place] != seen[2][place];
	say("protect runs=%d\n", ran);
	for (int place = 0; place < 5; place++)
		say("protect %s moves=%d\n", places[place], differs[place]);
}

// A system call made with flags of the program's own in RFLAGS, which are put
// back to zero after it. The kernel must not run with them: a set direction
// flag turns its copies backwards, a trap flag stops it after one instruction
// and a nested task flag makes its return from an interrupt a fault.
static long flagged(unsigned long flags, long number, long first, long second)
{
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
			 : "a"(number), "D"(first), "S"(second), [flags] "r"(flags)
			 : "rcx", "r11", "memory");
	return result;
}

// Stop stepping: the trap is taken in the program, after the call.
static void stop_stepping(int signal, siginfo_t *info, void *context)
{
	(void)signal;
	(void)info;
	((ucontext_t *)context)->uc_mcontext.gregs[REG_EFL] &= ~0x100L;
}

static void kernel_flags(void)
{
	static const struct {
		const char *name;
		unsigned long bits;
	} flags[] = { { "direction", 0x400 }, { "trap", 0x100 }, { "nested task", 0x4000 },
		      { "alignment", 0x40000 } };

	for (unsigned which = 0; which < sizeof flags / sizeof flags[0]; which++) {
		int status = 0;
		pid_t child = fork();

		if (child == 0) {
			struct sigaction action;
			struct stat plain, with;
			struct timespec pause = { 0, 30000000 };
			const char *path = "./././suite.sh";
			int good;

			memset(&action, 0, sizeof action);
			action.sa_sigaction = stop_stepping;
			action.sa_flags = SA_SIGINFO;
			sigaction(SIGTRAP, &action, 0);
			memset(&with, 0, sizeof with);
			good = !stat(path, &plain);
			good &= !flagged(flags[which].bits, SYS_stat, (long)path, (long)&with);
			good &= plain.st_size == with.st_size && plain.st_ino == with.st_ino;
			// One that waits, so the kernel is interrupted and switches.
			good &= !flagged(flags[which].bits, SYS_nanosleep, (long)&pause, 0);
			_exit(good ? 0 : 1);
		}
		(void)!waitpid(child, &status, 0);
		say("protect %s flag in a call=%d\n", flags[which].name,
		    WIFEXITED(status) && !WEXITSTATUS(status));
	}
}

static volatile sig_atomic_t caught;

static void note(int signal)
{
	(void)signal;
	caught++;
}

// A program may load a selector into GS, which zeroes the base: the kernel must
// not run on it, whether a tick, a call or a signal return comes next.
static void user_gs(void)
{
	int status = 0;
	pid_t child = fork();

	if (child == 0) {
		struct timespec start, now;
		unsigned short data;

		signal(SIGUSR1, note);
		__asm__ volatile("mov %%ss, %0" : "=r"(data));
		__asm__ volatile("mov %0, %%gs" : : "r"(data));
		clock_gettime(CLOCK_MONOTONIC, &start);
		do // long enough for several timer ticks
			clock_gettime(CLOCK_MONOTONIC, &now);
		while ((now.tv_sec - start.tv_sec) * 1000000000L + now.tv_nsec - start.tv_nsec <
		       100000000L);
		__asm__ volatile("mov %0, %%gs" : : "r"(data));
		raise(SIGUSR1); // returns through rt_sigreturn
		__asm__ volatile("mov %0, %%gs" : : "r"(data));
		_exit(getpid() > 0 && caught == 1 ? 0 : 1);
	}
	(void)!waitpid(child, &status, 0);
	say("protect user gs=%d\n", WIFEXITED(status) && !WEXITSTATUS(status));
}

// The last page below the canonical hole stays unmapped: a `syscall` at its end
// would have to return to an address the processor cannot hold. Only Rabbit is
// asked: a Linux with five level paging maps it.
static void last_user_page(void)
{
	void *page = mmap((void *)0x7ffffffff000UL, PAGE, PROT_READ | PROT_WRITE,
			  MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);

	int refused = page == MAP_FAILED && errno == ENOMEM;
	struct utsname system;

	say("protect last page kept=%d\n",
	    uname(&system) || !strstr(system.release, "rabbit") || refused);
}

void page_protections(void)
{
	struct sigaction action;
	unsigned char on_the_stack[16];
	unsigned char *page = mmap(0, PAGE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	int ends[2];

	memset(&action, 0, sizeof action);
	action.sa_sigaction = jump;
	action.sa_flags = SA_SIGINFO;
	sigaction(SIGSEGV, &action, 0);

	page[0] = 0xc3; // ret
	on_the_stack[0] = 0xc3;
	say("protect run data=%d stack=%d\n", faults_with(run, page), faults_with(run, on_the_stack));
	mprotect(page, PAGE, PROT_READ | PROT_EXEC);
	say("protect run after mprotect=%d write=%d\n", faults_with(run, page), faults_with(store, page));
	say("protect write code=%d still=%d\n", faults_with(store, (void *)(uintptr_t)answer), answer());

	mprotect(page, PAGE, PROT_NONE);
	say("protect none read=%d write=%d\n", faults_with(load, page), faults_with(store, page));
	if (pipe(ends) == 0) {
		long sent = write(ends[1], page, 1);

		say("protect none as buffer=%ld errno=%d\n", sent, sent < 0 ? errno : 0);
		close(ends[0]);
		close(ends[1]);
	}
	mprotect(page, PAGE, PROT_READ);
	say("protect none kept=%d\n", page[0] == 0xc3);
	munmap(page, PAGE);

	page = mmap(0, PAGE, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	say("protect reserved read=%d\n", faults_with(load, page));
	mprotect(page, PAGE, PROT_READ | PROT_WRITE);
	say("protect reserved opened=%d\n", faults_with(store, page));
	munmap(page, PAGE);
	signal(SIGSEGV, SIG_DFL);
	placed_at_random();
	kernel_flags();
	user_gs();
	last_user_page();
}
