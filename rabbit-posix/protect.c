// SPDX-License-Identifier: GPL-2.0-only
// What the protection of a page forbids: executing data, writing to code and
// touching a `PROT_NONE` page.

#define _GNU_SOURCE
#include <errno.h>
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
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
}
