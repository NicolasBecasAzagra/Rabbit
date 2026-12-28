// SPDX-License-Identifier: GPL-2.0-only
// Descriptors and pipes, as a program sees them on Linux.

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdint.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include "posix.h"

#define TOTAL (1 << 20)

static unsigned char block[8192];

static void *send_late(void *argument)
{
	struct timespec pause = { 0, 20 * 1000 * 1000 };

	nanosleep(&pause, 0);
	(void)!write((int)(intptr_t)argument, "late", 4);
	return 0;
}

// Far more than the pipe holds, so both sides have to wait for each other.
static void *send_all(void *argument)
{
	static unsigned char out[5000];
	int descriptor = (int)(intptr_t)argument;
	int sent = 0;

	while (sent < TOTAL) {
		int size = TOTAL - sent < (int)sizeof out ? TOTAL - sent : (int)sizeof out;
		ssize_t done;

		for (int i = 0; i < size; i++)
			out[i] = (unsigned char)((sent + i) * 7);
		done = write(descriptor, out, size);
		if (done <= 0)
			break;
		sent += done;
	}
	close(descriptor);
	return 0;
}

static void offsets(void)
{
	char one = 0, two = 0, three = 0;
	int file = open("posix.tmp", O_WRONLY | O_CREAT | O_TRUNC, 0600);
	int second, third;

	(void)!write(file, "abc", 3);
	close(file);
	file = open("posix.tmp", O_RDONLY);
	second = dup(file);
	third = fcntl(file, F_DUPFD, 40);
	(void)!read(file, &one, 1);
	(void)!read(second, &two, 1);
	close(file);
	(void)!read(third, &three, 1);
	say("files dup shares offset=%c%c%c from=%d\n", one, two, three, third);
	// `pread` reads where it is told and leaves the shared offset alone.
	one = two = 0;
	long at = pread(third, &one, 1, 1);
	long past = pread(third, &two, 1, 100);
	say("files pread=%ld %c past=%ld offset=%ld\n", at, one, past, (long)lseek(third, 0, SEEK_CUR));
	int ends[2];
	if (pipe(ends) == 0) {
		say("files pread pipe=%d\n", pread(ends[0], &one, 1, 0) == -1 ? errno : 0);
		close(ends[0]);
		close(ends[1]);
	}
	close(second);
	close(third);
	say("files closed twice refused=%d\n", close(third) == -1 && errno == EBADF);
}

// A process made by clone has its own copy of the table.
static int in_child(void *argument)
{
	int *ends = argument;

	close(ends[0]);
	(void)!write(ends[1], "child", 5);
	close(ends[1]);
	return 0;
}

static void inherited(void)
{
	static char stack[65536] __attribute__((aligned(16)));
	char text[16] = "";
	int ends[2], status, child;
	ssize_t first, second;

	if (pipe(ends))
		return;
	child = clone(in_child, stack + sizeof stack, CLONE_VM | CLONE_VFORK | SIGCHLD, ends);
	waitpid(child, &status, 0);
	close(ends[1]);
	first = read(ends[0], text, sizeof text - 1);
	// The child closed its ends and so did this side: the end of the data.
	second = read(ends[0], text + 8, 1);
	say("files pipe from child read=%d text=%s then=%d\n", (int)first, text, (int)second);
	close(ends[0]);
}

static void flags(void)
{
	int ends[2];
	char one;

	if (pipe2(ends, O_NONBLOCK | O_CLOEXEC))
		return;
	say("files nonblocking empty again=%d\n", read(ends[0], &one, 1) == -1 && errno == EAGAIN);
	say("files flags cloexec=%d nonblock=%d access=%d\n", fcntl(ends[0], F_GETFD),
	    !!(fcntl(ends[1], F_GETFL) & O_NONBLOCK), fcntl(ends[1], F_GETFL) & O_ACCMODE);
	fcntl(ends[0], F_SETFD, 0);
	say("files flags cleared=%d\n", fcntl(ends[0], F_GETFD));
	{
		int filled = 0;

		while (write(ends[1], block, 4096) == 4096)
			filled += 4096;
		say("files pipe capacity=%d full again=%d\n", filled, errno == EAGAIN);
	}
	// dup2 closes what was at the target: the read end goes.
	signal(SIGPIPE, SIG_IGN);
	dup2(ends[1], ends[0]);
	say("files no reader epipe=%d\n", write(ends[1], "x", 1) == -1 && errno == EPIPE);
	signal(SIGPIPE, SIG_DFL);
	close(ends[0]);
	close(ends[1]);
}

static void waiting(void)
{
	pthread_t thread;
	char text[8] = "";
	int ends[2], received = 0, wrong = 0;
	ssize_t got;

	if (pipe(ends))
		return;
	pthread_create(&thread, 0, send_late, (void *)(intptr_t)ends[1]);
	got = read(ends[0], text, sizeof text - 1);
	pthread_join(thread, 0);
	say("files blocking read=%d text=%s\n", (int)got, text);

	pthread_create(&thread, 0, send_all, (void *)(intptr_t)ends[1]);
	while ((got = read(ends[0], block, sizeof block)) > 0) {
		for (int i = 0; i < got; i++)
			wrong += block[i] != (unsigned char)((received + i) * 7);
		received += got;
	}
	pthread_join(thread, 0);
	say("files megabyte received=%d wrong=%d end=%d\n", received, wrong, (int)got);
	close(ends[0]);
}

// The raw call, which the `time` of glibc makes where there is no vDSO.
static void seconds(void)
{
	long stored = 0, now = syscall(SYS_time, &stored);
	struct timespec clock = { 0, 0 };

	clock_gettime(CLOCK_REALTIME, &clock);
	say("files time stored=%d agrees=%d\n", now > 0 && stored == now,
	    clock.tv_sec - now >= 0 && clock.tv_sec - now <= 2);
}

static long length_of(int file)
{
	return lseek(file, 0, SEEK_END);
}

static int failed(long result)
{
	return result < 0 ? errno : 0;
}

// Changing what a file holds without rewriting it, and asking for it to be kept.
static void changes(void)
{
	char seen[16] = { 0 };
	int file = open("posix.tmp", O_RDWR | O_CREAT | O_TRUNC, 0600);
	int reading, ends[2];

	(void)!write(file, "0123456789", 10);
	say("files ftruncate shorter=%d length=%ld\n", failed(ftruncate(file, 4)), length_of(file));
	say("files ftruncate longer=%d length=%ld\n", failed(ftruncate(file, 8)), length_of(file));
	(void)!pread(file, seen, 8, 0);
	say("files grown with zeros=%d\n", !memcmp(seen, "0123\0\0\0\0", 8));
	// The offset of the descriptor is not the length, and does not move.
	lseek(file, 2, SEEK_SET);
	(void)!ftruncate(file, 1);
	say("files offset after ftruncate=%ld\n", (long)lseek(file, 0, SEEK_CUR));
	say("files ftruncate negative=%d\n", failed(ftruncate(file, -1)));

	say("files truncate=%d length=%ld\n", failed(truncate("posix.tmp", 6)), length_of(file));
	say("files truncate missing=%d\n", failed(truncate("posix.none", 1)));
	say("files truncate directory=%d\n", failed(truncate(".", 1)));

	lseek(file, 3, SEEK_SET);
	say("files pwrite=%ld offset=%ld length=%ld\n", (long)pwrite(file, "abc", 3, 10),
	    (long)lseek(file, 0, SEEK_CUR), length_of(file));
	memset(seen, 0, sizeof seen);
	(void)!pread(file, seen, 3, 10);
	say("files pwrite landed=%s\n", seen);

	say("files fsync=%d fdatasync=%d\n", failed(fsync(file)), failed(fdatasync(file)));

	reading = open("posix.tmp", O_RDONLY);
	say("files ftruncate read only=%d\n", failed(ftruncate(reading, 0)));
	say("files pwrite read only=%d\n", failed(pwrite(reading, "x", 1, 0)));
	say("files fsync read only=%d\n", failed(fsync(reading)));
	close(reading);

	(void)!pipe(ends);
	say("files ftruncate pipe=%d pwrite pipe=%d fsync pipe=%d\n", failed(ftruncate(ends[1], 0)),
	    failed(pwrite(ends[1], "x", 1, 0)), failed(fsync(ends[1])));
	close(ends[0]);
	close(ends[1]);
	say("files ftruncate closed=%d fsync closed=%d\n", failed(ftruncate(ends[1], 0)),
	    failed(fsync(ends[1])));
	close(file);
	unlink("posix.tmp");
}

void files(void)
{
	seconds();
	offsets();
	inherited();
	flags();
	waiting();
	changes();
}
