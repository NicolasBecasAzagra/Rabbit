// SPDX-License-Identifier: GPL-2.0-only
// The program break, `madvise` and `mprotect` as a C library uses them.

#define _GNU_SOURCE
#include <errno.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "posix.h"

#define PAGE 4096L

static void brk_shrinks(void)
{
	// The raw call: the wrappers of musl refuse to move the break.
	long start = syscall(SYS_brk, 0);
	long top = (start + PAGE - 1) & ~(PAGE - 1);
	long grown = syscall(SYS_brk, top + 4 * PAGE);
	char *volatile page = (char *)(top + 2 * PAGE);

	*page = 7;
	long shrunk = syscall(SYS_brk, top + PAGE);
	long again = syscall(SYS_brk, top + 4 * PAGE);

	say("brk grown=%ld shrunk=%ld again=%ld fresh=%d\n", grown - top, shrunk - top,
	    again - top, *page);
	say("brk back to start=%d\n", syscall(SYS_brk, start) == start);
	// Below the first break the call changes nothing.
	say("brk below refused=%d\n", syscall(SYS_brk, PAGE) == start);
}

static void dontneed(void)
{
	long size = 4 * 1024 * 1024;
	volatile char *area = mmap(0, size, PROT_READ | PROT_WRITE,
				   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	long result, sum = 0, offset;

	for (offset = 0; offset < size; offset += PAGE)
		area[offset] = 1;
	result = madvise((void *)(area + PAGE), size - 2 * PAGE, MADV_DONTNEED);
	for (offset = 0; offset < size; offset += PAGE)
		sum += area[offset];
	say("dontneed result=%ld pages left=%ld\n", result, sum);
	area[PAGE] = 3;
	say("dontneed write after=%d\n", area[PAGE]);
	say("dontneed unaligned=%d\n",
	    madvise((void *)(area + 1), PAGE, MADV_DONTNEED) ? errno : 0);
	munmap((void *)(area + PAGE), PAGE);
	say("dontneed hole=%d\n", madvise((void *)area, 3 * PAGE, MADV_DONTNEED) ? errno : 0);
	say("dontneed around a hole=%d\n", area[0]);
	munmap((void *)area, size);
}

static void empty_mprotect(void)
{
	void *area = mmap(0, PAGE, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);

	say("mprotect empty=%d\n", mprotect(area, 0, PROT_READ) ? errno : 0);
	say("mprotect hole=%d\n", mprotect((char *)area + (1L << 30), PAGE, PROT_READ) ? errno : 0);
	munmap(area, PAGE);
}

void memory(void)
{
	brk_shrinks();
	dontneed();
	empty_mprotect();
}
