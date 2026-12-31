// SPDX-License-Identifier: GPL-2.0-only
// The program break, `madvise` and `mprotect` as a C library uses them.

#define _GNU_SOURCE
#include <time.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/sysinfo.h>
#include <sys/utsname.h>
#include <sys/wait.h>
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

// A range that gets large pages behaves as one of small ones: it reads zeros,
// and part of it can be protected, given back and unmapped on its own.
static void large(void)
{
	long size = 8 * 1024 * 1024, huge = 2 * 1024 * 1024, offset, sum = 0;
	char *map = mmap(0, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	volatile char *area = (char *)(((uintptr_t)map + huge - 1) & ~(uintptr_t)(huge - 1));

	area[huge / 2 + 5] = 9;
	for (offset = 0; offset < huge; offset += PAGE)
		sum += area[offset];
	say("large first touch=%ld zeros elsewhere=%ld\n", sum, (long)area[huge - 1]);
	mprotect((void *)(area + PAGE), PAGE, PROT_READ);
	area[0] = 1;
	area[2 * PAGE] = 2;
	say("large protected part kept=%d %d %d\n", area[0], area[2 * PAGE], area[PAGE]);
	munmap((void *)(area + 3 * PAGE), PAGE);
	say("large hole around=%d %d\n", area[2 * PAGE], area[huge / 2 + 5]);
	madvise((void *)(area + 4 * PAGE), huge / 2, MADV_DONTNEED);
	say("large given back=%d %d\n", area[2 * PAGE], area[huge / 2 + 5]);
	munmap(map, size);
}

// `mremap`, which `realloc` of glibc uses for large blocks.
static void moved(void)
{
	long size = 3 * 1024 * 1024, offset, wrong = 0, dirty = 0;
	char *area = mmap(0, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	char *bigger, *smaller;
	int status = -1;
	pid_t child;

	for (offset = 0; offset < size; offset += PAGE)
		area[offset] = (char)(offset / PAGE);
	// Growing where the rest of the mapping is in the way needs a move.
	say("mremap in the way=%d\n",
	    mremap(area, PAGE, 2 * PAGE, 0) == MAP_FAILED ? errno : 0);
	bigger = mremap(area, size, 3 * size, MREMAP_MAYMOVE);
	if (bigger == MAP_FAILED) {
		say("mremap grow errno=%d\n", errno);
		return;
	}
	for (offset = 0; offset < size; offset += PAGE)
		wrong += bigger[offset] != (char)(offset / PAGE);
	for (; offset < 3 * size; offset += PAGE)
		dirty += bigger[offset] != 0;
	say("mremap grow wrong=%ld dirty=%ld\n", wrong, dirty);
	// A child moves its copy and writes to it: the parent keeps its own.
	child = fork();
	if (child == 0) {
		char *mine = mremap(bigger, 3 * size, 4 * size, MREMAP_MAYMOVE);

		if (mine == MAP_FAILED || mine[PAGE] != 1)
			_exit(1);
		mine[PAGE] = 9;
		_exit(mine[PAGE] == 9 ? 0 : 2);
	}
	waitpid(child, &status, 0);
	say("mremap in a child=%d parent keeps=%d\n", status, bigger[PAGE]);
	smaller = mremap(bigger, 3 * size, PAGE, 0);
	say("mremap shrink in place=%d kept=%d\n", smaller == bigger, bigger[0]);
	say("mremap shrunk tail=%d\n", madvise(bigger + PAGE, PAGE, MADV_DONTNEED) ? errno : 0);
	munmap(bigger, PAGE);
	say("mremap of nothing=%d\n",
	    mremap(bigger, PAGE, 2 * PAGE, MREMAP_MAYMOVE) == MAP_FAILED ? errno : 0);
}

static void empty_mprotect(void)
{
	void *area = mmap(0, PAGE, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);

	say("mprotect empty=%d\n", mprotect(area, 0, PROT_READ) ? errno : 0);
	say("mprotect hole=%d\n", mprotect((char *)area + (1L << 30), PAGE, PROT_READ) ? errno : 0);
	munmap(area, PAGE);
}

// A program that maps and unmaps for as long as it runs does not run out of
// addresses: what it gives back is given out again. A thousand rounds of 1 GiB
// is more than all the space mappings have in Rabbit. Nothing is touched but one
// byte, so the memory of the machine does not matter.
static void addresses_come_back(void)
{
	const size_t size = 1ul << 30;
	int mapped = 0, usable = 0;

	for (int round = 0; round < 1000; round++) {
		char *block = mmap(0, size, PROT_READ | PROT_WRITE,
				   MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);

		if (block == MAP_FAILED)
			break;
		mapped++;
		if (!(round % 100)) {
			block[0] = 1;
			block[size - 1] = 2;
			usable += block[0] + block[size - 1] == 3 && !block[4096];
		}
		munmap(block, size);
	}
	say("memory mapped and given back=%d usable=%d\n", mapped, usable);
}

// Finding room stays cheap with many mappings held. The bound is wide, for an
// emulator on a shared machine: a search that walks every mapping once for every
// mapping takes several times as long.
static void room_is_found_quickly(void)
{
	static void *held[800];
	struct timespec start, end;
	long elapsed;
	int kept = 0;

	// Two protections by turns, so that Linux keeps them apart too.
	for (int n = 0; n < 800; n++) {
		held[n] = mmap(0, 4096, PROT_READ | (n % 2 ? PROT_WRITE : 0),
			       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
		kept += held[n] != MAP_FAILED;
	}
	clock_gettime(CLOCK_MONOTONIC, &start);
	for (int round = 0; round < 2000; round++)
		munmap(mmap(0, 4096, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0), 4096);
	clock_gettime(CLOCK_MONOTONIC, &end);
	elapsed = (end.tv_sec - start.tv_sec) * 1000 + (end.tv_nsec - start.tv_nsec) / 1000000;
	for (int n = 0; n < 800; n++)
		munmap(held[n], 4096);
	say("memory mappings held=%d found quickly=%d\n", kept, elapsed < 1000);
}

// An allocator reserves a span with no access and opens it one page at a time,
// as glibc does for the arenas of its threads. The pages it has opened are one
// mapping, not one each.
static void reserved_span_grows(void)
{
	long pages = 4096, opened = 0, closed = 0, sum = 0;
	char *span = mmap(0, pages * PAGE, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);

	for (long n = 0; n < pages; n++) {
		if (mprotect(span + n * PAGE, PAGE, PROT_READ | PROT_WRITE))
			break;
		span[n * PAGE] = 1;
		opened++;
	}
	for (long n = 0; n < opened; n++)
		sum += span[n * PAGE];
	for (long n = pages - 1; n >= 0; n--)
		closed += !mprotect(span + n * PAGE, PAGE, PROT_NONE);
	say("memory span opened=%ld kept=%ld closed=%ld\n", opened, sum, closed);
	munmap(span, pages * PAGE);
}

// A hole that cannot be made leaves the mapping as it was. Linux has room for
// far more mappings than these, Rabbit may not: the call then fails whole.
static void hole_with_many_mappings(void)
{
	static void *held[1200];
	volatile char *area = mmap(0, 3 * PAGE, PROT_READ | PROT_WRITE,
				   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	int result, whole = 1;

	area[0] = 1;
	area[PAGE] = 2;
	area[2 * PAGE] = 3;
	for (int n = 0; n < 1200; n++)
		held[n] = mmap(0, PAGE, n % 2 ? PROT_READ : PROT_NONE,
			       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	result = munmap((void *)(area + PAGE), PAGE);
	if (result)
		whole = errno == ENOMEM && area[PAGE] == 2;
	say("memory hole among many mappings sound=%d\n",
	    whole && area[0] == 1 && area[2 * PAGE] == 3);
	for (int n = 0; n < 1200; n++)
		if (held[n] != MAP_FAILED)
			munmap(held[n], PAGE);
	munmap((void *)area, 3 * PAGE);
}

// Room for `size` bytes that nothing else takes, to place mappings in with
// `MAP_FIXED`.
static char *vacant(long size)
{
	char *map = mmap(0, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);

	munmap(map, size);
	return map;
}

static char *anonymous_at(char *address, long size)
{
	return mmap(address, size, PROT_READ | PROT_WRITE,
		    MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
}

// Two neighbours can share one large page. Moving one of them while a page of
// the other is locked must not lose the memory under both.
static void moved_beside_locked(void)
{
	long huge = 2 * 1024 * 1024, half = huge / 2, lost, wrong = 0;
	char *room = vacant(4 * huge);
	char *low = (char *)(((uintptr_t)room + huge - 1) & ~(uintptr_t)(huge - 1));
	char *high = low + half;
	struct sysinfo before, after;
	struct utsname system;

	sysinfo(&before);
	for (int round = 0; round < 20; round++) {
		char *moved_to;

		anonymous_at(low, half);
		anonymous_at(high, half);
		low[0] = 1;
		high[0] = 2;
		wrong += mlock(high, PAGE) != 0;
		moved_to = mremap(low, half, huge, MREMAP_MAYMOVE);
		if (moved_to == MAP_FAILED) {
			wrong++;
			break;
		}
		wrong += moved_to[0] != 1 || high[0] != 2;
		munmap(moved_to, huge);
		wrong += munlock(high, PAGE) != 0;
		munmap(high, half);
	}
	sysinfo(&after);
	lost = ((long)before.freeram - (long)after.freeram) * (long)before.mem_unit;
	// The free memory of a shared Linux machine says nothing.
	say("memory moved beside a locked page wrong=%ld kept=%d\n", wrong,
	    uname(&system) || !strstr(system.release, "rabbit") || lost < 8 * huge / 2);
}

// A private copy of a file whose protection cannot be set leaves nothing behind.
// Linux has room for these mappings and Rabbit may not.
static int copy_is_whole(int descriptor, char *at)
{
	char *copy = mmap(at, 2 * PAGE, PROT_READ, MAP_PRIVATE | MAP_FIXED, descriptor, 0);

	if (copy != MAP_FAILED) {
		munmap(copy, 2 * PAGE);
		return 1;
	}
	// Nothing is mapped there, so this has nothing to change.
	return errno == ENOMEM && mprotect(at, PAGE, PROT_READ | PROT_WRITE) && errno == ENOMEM;
}

static void copies_among_many_mappings(void)
{
	static void *held[1200];
	int script = open("suite.sh", O_RDONLY);
	int own = open("copied", O_RDWR | O_CREAT | O_TRUNC, 0600);
	// The pair of copies first, and the other mappings a little further on.
	char *room = vacant(2408 * PAGE), *far = room + 8 * PAGE;
	int count = 0, sound;

	// A writable copy that the next one joins.
	sound = mmap(room, PAGE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_FIXED, script, 0) == room;
	sound &= write(own, "x", 1) == 1;
	while (count < 1200) {
		held[count] = mmap(far + 2L * count * PAGE, PAGE, PROT_READ,
				   MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
		if (held[count] == MAP_FAILED)
			break;
		count++;
	}
	say("memory copy of an archive file among many mappings sound=%d\n",
	    sound && copy_is_whole(script, room + PAGE));
	say("memory copy of an own file among many mappings sound=%d\n",
	    sound && copy_is_whole(own, room + PAGE));
	while (count)
		munmap(held[--count], PAGE);
	munmap(room, 3 * PAGE);
	close(script);
	close(own);
	unlink("copied");
}

// A break that moves down through a large page keeps what is below it.
static void break_cuts_a_large_page(void)
{
	long huge = 2 * 1024 * 1024;
	long start = syscall(SYS_brk, 0);
	char *chunk = (char *)((start + huge - 1) & ~(huge - 1));
	long grown = syscall(SYS_brk, chunk + huge);
	volatile char *area = anonymous_at(chunk, huge);
	long shrunk;

	area[0] = 1;
	area[PAGE] = 2;
	shrunk = syscall(SYS_brk, chunk + huge / 2);
	say("brk through a large page=%d kept=%d %d\n",
	    grown == (long)(chunk + huge) && shrunk == (long)(chunk + huge / 2), area[0], area[PAGE]);
	syscall(SYS_brk, start);
}

void memory(void)
{
	brk_shrinks();
	dontneed();
	large();
	moved();
	empty_mprotect();
	addresses_come_back();
	room_is_found_quickly();
	reserved_span_grows();
	hole_with_many_mappings();
	moved_beside_locked();
	copies_among_many_mappings();
	break_cuts_a_large_page();
}
