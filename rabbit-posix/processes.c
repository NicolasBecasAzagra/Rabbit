// SPDX-License-Identifier: GPL-2.0-only
// `fork`, `vfork`, copy on write, and what a process tells its parent.

#define _GNU_SOURCE
#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <sys/sysinfo.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "posix.h"

static int global = 1;
static char shared_buffer[8192];

static int status_of(pid_t child)
{
	int status = 0;

	if (child < 0 || waitpid(child, &status, 0) != child)
		return -1;
	return WIFEXITED(status) ? WEXITSTATUS(status) : -WTERMSIG(status);
}

// Each side writes what it was given by the other and sees only its own.
static void copies(void)
{
	char *heap = malloc(64);
	char *mapped = mmap(0, 1 << 16, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	volatile int stack = 1;
	int go[2], done[2];
	char byte = 0;
	pid_t child;

	strcpy(heap, "before");
	mapped[40000] = 5;
	if (pipe(go) || pipe(done))
		return;
	child = fork();
	if (child == 0) {
		// The parent has written by now: this side still has the old bytes.
		(void)!read(go[0], &byte, 1);
		int old = global == 1 && stack == 1 && !strcmp(heap, "before") && mapped[40000] == 5;

		global = 3;
		stack = 3;
		strcpy(heap, "child");
		mapped[40000] = 7;
		(void)!write(done[1], "x", 1);
		_exit(old && global == 3 && stack == 3 ? 21 : 1);
	}
	global = 2;
	stack = 2;
	strcpy(heap, "parent");
	mapped[40000] = 6;
	(void)!write(go[1], "x", 1);
	(void)!read(done[0], &byte, 1);
	say("processes fork child=%d parent keeps global=%d stack=%d heap=%s mapped=%d\n",
	    status_of(child), global, stack, heap, mapped[40000]);
	close(go[0]);
	close(go[1]);
	close(done[0]);
	close(done[1]);
	munmap(mapped, 1 << 16);
	free(heap);
}

// The kernel writes into a page the two still share.
static void kernel_writes(void)
{
	int ends[2];
	pid_t child;

	memset(shared_buffer, 'a', sizeof shared_buffer);
	if (pipe(ends))
		return;
	child = fork();
	if (child == 0) {
		ssize_t got = read(ends[0], shared_buffer + 4090, 10);

		_exit(got == 10 && shared_buffer[4096] == 'z' ? 22 : 1);
	}
	(void)!write(ends[1], "zzzzzzzzzz", 10);
	say("processes kernel write child=%d parent=%c\n", status_of(child), shared_buffer[4096]);
	close(ends[0]);
	close(ends[1]);
}

static void protections(void)
{
	char *page = mmap(0, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	pid_t child;

	page[0] = 1;
	child = fork();
	if (child == 0) {
		mprotect(page, 4096, PROT_READ);
		mprotect(page, 4096, PROT_READ | PROT_WRITE);
		page[0] = 9;
		_exit(page[0]);
	}
	say("processes mprotect child=%d parent=%d\n", status_of(child), page[0]);
	munmap(page, 4096);
}

// Large pages and locked pages, which are not shared the plain way.
static void large_and_locked(void)
{
	size_t size = 6 << 20;
	char *region = mmap(0, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	char *locked = mmap(0, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	pid_t child;

	madvise(region, size, MADV_HUGEPAGE);
	memset(region, 4, size);
	locked[0] = 8;
	mlock(locked, 4096);
	child = fork();
	if (child == 0) {
		int sum = region[0] + region[3 << 20] + region[size - 1] + locked[0];

		region[3 << 20] = 100;
		locked[0] = 100;
		_exit(sum);
	}
	locked[1] = 2;
	say("processes large child=%d parent=%d locked=%d\n", status_of(child), region[3 << 20],
	    locked[0]);
	munlock(locked, 4096);
	munmap(region, size);
	munmap(locked, 4096);
}

// The registers a system call keeps, in the child too.
static void vectors(void)
{
	uint64_t in = 0x1122334455667788ull, out = 0;
	long child;

	__asm__ volatile("movq %[in], %%xmm7\n\t"
			 "syscall\n\t"
			 "movq %%xmm7, %[out]"
			 : "=a"(child), [out] "=r"(out)
			 : "a"(SYS_fork), [in] "r"(in)
			 : "rcx", "r11", "xmm7", "memory");
	if (child == 0)
		_exit(out == in ? 23 : 1);
	say("processes vectors child=%d parent=%d\n", status_of(child), out == in);
}

static void *idle(void *argument)
{
	while (!*(volatile int *)argument)
		usleep(1000);
	return 0;
}

// Only the thread that forks goes on in the child.
static void with_threads(void)
{
	volatile int stop = 0;
	pthread_t thread;
	pid_t child;

	pthread_create(&thread, 0, idle, (void *)&stop);
	child = fork();
	if (child == 0)
		_exit(24);
	say("processes fork with a thread child=%d\n", status_of(child));
	stop = 1;
	pthread_join(thread, 0);
}

static volatile sig_atomic_t children;

static void on_child(int signal)
{
	(void)signal;
	children++;
}

static void child_signal(void)
{
	struct sigaction action = { .sa_handler = on_child };
	sigset_t block, before;
	pid_t child;
	int suspended, restored;
	sigset_t now;

	sigaction(SIGCHLD, &action, 0);
	sigemptyset(&block);
	sigaddset(&block, SIGCHLD);
	sigprocmask(SIG_BLOCK, &block, &before);
	child = fork();
	if (child == 0)
		_exit(25);
	suspended = sigsuspend(&before) == -1 && errno == EINTR;
	sigprocmask(SIG_BLOCK, 0, &now);
	restored = sigismember(&now, SIGCHLD);
	sigprocmask(SIG_SETMASK, &before, 0);
	say("processes sigchld handled=%d suspend=%d mask-back=%d status=%d\n", (int)children,
	    suspended, restored, status_of(child));

	// A child nobody waits for leaves no zombie.
	signal(SIGCHLD, SIG_IGN);
	child = fork();
	if (child == 0)
		_exit(0);
	say("processes ignored no child=%d\n",
	    waitpid(child, 0, 0) == -1 && errno == ECHILD);
	signal(SIGCHLD, SIG_DFL);
}

// A megabyte written by each child: what is not given back runs out.
static void many(void)
{
	size_t size = 1 << 20;
	char *region = mmap(0, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	int good = 0;

	memset(region, 1, size);
	for (int i = 0; i < 600; i++) {
		pid_t child = fork();

		if (child == 0) {
			memset(region, 2, size);
			_exit(region[size - 1]);
		}
		good += status_of(child) == 2 && region[0] == 1;
	}
	say("processes forks=%d\n", good);
	munmap(region, size);
}

static void shared_memory_child(void)
{
	volatile int seen = 0;
	pid_t child = vfork();

	if (child == 0) {
		seen = 26;
		_exit(0);
	}
	say("processes vfork status=%d parent saw=%d\n", status_of(child), seen);
}

// Of `linux/futex.h`, which a `musl` built by hand does not carry.
#define FUTEX_WAIT_BITSET 9
#define FUTEX_CLOCK_REALTIME 256
#define FUTEX_BITSET_MATCH_ANY 0xffffffffu

// A short sleep is short: it is not rounded up to some longer period of the
// kernel. The bound is wide, for an emulator on a shared machine.
static void quick(void)
{
	struct timespec start, end, pause = { 0, 1000000 };
	long elapsed;

	clock_gettime(CLOCK_MONOTONIC, &start);
	for (int round = 0; round < 50; round++)
		nanosleep(&pause, 0);
	clock_gettime(CLOCK_MONOTONIC, &end);
	elapsed = (end.tv_sec - start.tv_sec) * 1000 + (end.tv_nsec - start.tv_nsec) / 1000000;
	say("processes fifty sleeps of 1 ms: whole=%d quick=%d\n", elapsed >= 50, elapsed < 350);

	// The same with a timeout of `poll` and of a condition, which a futex waits for.
	pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
	pthread_cond_t never = PTHREAD_COND_INITIALIZER;

	clock_gettime(CLOCK_MONOTONIC, &start);
	for (int round = 0; round < 50; round++)
		poll(0, 0, 1);
	clock_gettime(CLOCK_MONOTONIC, &end);
	elapsed = (end.tv_sec - start.tv_sec) * 1000 + (end.tv_nsec - start.tv_nsec) / 1000000;
	say("processes fifty polls of 1 ms: whole=%d quick=%d\n", elapsed >= 50, elapsed < 350);

	int timed_out = 0;

	clock_gettime(CLOCK_MONOTONIC, &start);
	pthread_mutex_lock(&lock);
	for (int round = 0; round < 50; round++) {
		struct timespec until;

		clock_gettime(CLOCK_REALTIME, &until);
		until.tv_nsec += 1000000;
		if (until.tv_nsec >= 1000000000) {
			until.tv_sec++;
			until.tv_nsec -= 1000000000;
		}
		timed_out += pthread_cond_timedwait(&never, &lock, &until) == ETIMEDOUT;
	}
	pthread_mutex_unlock(&lock);
	clock_gettime(CLOCK_MONOTONIC, &end);
	elapsed = (end.tv_sec - start.tv_sec) * 1000 + (end.tv_nsec - start.tv_nsec) / 1000000;
	say("processes fifty timed waits of 1 ms: timed out=%d quick=%d\n", timed_out, elapsed < 350);

	// The raw call, the same with every C library: the deadline is a time and
	// not a duration, on either clock, and one already past ends at once.
	uint32_t word = 0;
	static const struct { clockid_t clock; int flag; } clocks[] = {
		{ CLOCK_MONOTONIC, 0 }, { CLOCK_REALTIME, FUTEX_CLOCK_REALTIME },
	};

	for (int which = 0; which < 2; which++) {
		struct timespec until, past = { 0, 0 };
		long result;

		clock_gettime(clocks[which].clock, &start);
		until = start;
		until.tv_nsec += 20000000;
		if (until.tv_nsec >= 1000000000) {
			until.tv_sec++;
			until.tv_nsec -= 1000000000;
		}
		result = syscall(SYS_futex, &word, FUTEX_WAIT_BITSET | clocks[which].flag, 0,
				 &until, 0, FUTEX_BITSET_MATCH_ANY);
		int error = result < 0 ? errno : 0;

		clock_gettime(clocks[which].clock, &end);
		elapsed = (end.tv_sec - start.tv_sec) * 1000 + (end.tv_nsec - start.tv_nsec) / 1000000;
		say("processes deadline clock=%d errno=%d waited=%d\n", which, error,
		    elapsed >= 20 && elapsed < 500);
		result = syscall(SYS_futex, &word, FUTEX_WAIT_BITSET | clocks[which].flag, 0,
				 &past, 0, FUTEX_BITSET_MATCH_ANY);
		say("processes deadline past errno=%d\n", result < 0 ? errno : 0);

		clock_gettime(clocks[which].clock, &start);
		until = start;
		until.tv_nsec += 20000000;
		if (until.tv_nsec >= 1000000000) {
			until.tv_sec++;
			until.tv_nsec -= 1000000000;
		}
		error = clock_nanosleep(clocks[which].clock, TIMER_ABSTIME, &until, 0);
		clock_gettime(clocks[which].clock, &end);
		elapsed = (end.tv_sec - start.tv_sec) * 1000 + (end.tv_nsec - start.tv_nsec) / 1000000;
		say("processes sleep until clock=%d error=%d slept=%d\n", which, error,
		    elapsed >= 20 && elapsed < 500);
	}
}

// Running one program after another costs nothing that stays: the kernel gives
// back what it copied of the arguments. A kernel that keeps them loses memory in
// every round. Only Rabbit is asked about its memory: on a shared Linux machine
// the free memory moves too much to say, and it has once fallen in all four
// rounds. Linux says what it is expected to say.
static void run_again(void)
{
	static char argument[4000];
	char *arguments[] = { "true", argument, argument, argument, argument, 0 };
	char *environment[] = { 0 };
	int ran = 0, lost_in = 0;
	struct utsname system;
	int rabbit = !uname(&system) && strstr(system.release, "rabbit");

	memset(argument, 'a', sizeof argument - 1);
	for (int round = 0; round < 4; round++) {
		struct sysinfo before, after;

		sysinfo(&before);
		for (int program = 0; program < 250; program++) {
			pid_t child = fork();

			if (child == 0) {
				execve("busybox", arguments, environment);
				_exit(127);
			}
			ran += status_of(child) == 0;
		}
		sysinfo(&after);
		// Half of the 4 MB the arguments of a round add up to.
		lost_in += ((long)before.freeram - (long)after.freeram) * (long)before.mem_unit >
			   2 << 20;
	}
	say("processes run again=%d memory kept=%d\n", ran, rabbit && lost_in == 4);
}

static volatile sig_atomic_t children_ended;

static void count_child(int signal)
{
	(void)signal;
	children_ended++;
}

// A call that a signal interrupts goes on when the handler asked for it, and
// fails when it did not. The signal is that of one child ending, while another
// one has yet to send what the call waits for.
static void restarted(int flags, const char *name)
{
	struct sigaction action, before;
	struct timespec pause = { 0, 100000000 }, longer = { 0, 400000000 };
	int ends[2], status = 0;
	char byte = 0;

	memset(&action, 0, sizeof action);
	action.sa_handler = count_child;
	action.sa_flags = flags;
	sigaction(SIGCHLD, &action, &before);

	for (int what = 0; what < 3; what++) {
		(void)!pipe(ends);
		pid_t late = fork();

		if (late == 0) {
			nanosleep(&longer, 0);
			(void)!write(ends[1], "x", 1);
			_exit(5);
		}
		pid_t early = fork();

		if (early == 0) {
			nanosleep(&pause, 0);
			_exit(0);
		}
		children_ended = 0;
		long result;

		if (what == 0) {
			result = read(ends[0], &byte, 1);
		} else if (what == 1) {
			result = waitpid(late, &status, 0) == late ? WEXITSTATUS(status) : -1;
		} else {
			struct pollfd one = { ends[0], POLLIN, 0 };

			result = poll(&one, 1, -1);
		}
		int error = result < 0 ? errno : 0;

		say("processes %s interrupted %s=%ld errno=%d handled=%d\n", name,
		    what == 0 ? "read" : what == 1 ? "wait" : "poll", result, error,
		    children_ended > 0);
		while (waitpid(-1, 0, 0) > 0 || errno == EINTR)
			;
		close(ends[0]);
		close(ends[1]);
	}
	sigaction(SIGCHLD, &before, 0);
}

// A child tells its parent something with a signal, as servers and shells do.
static void to_the_parent(void)
{
	struct sigaction action, before;
	int status = 0;
	pid_t middle;

	memset(&action, 0, sizeof action);
	action.sa_handler = count_child;
	action.sa_flags = SA_RESTART;
	sigaction(SIGUSR1, &action, &before);
	children_ended = 0;
	// From a child of the first process, and from one of another.
	middle = fork();
	if (middle == 0) {
		pid_t child;

		children_ended = 0;
		child = fork();
		if (child == 0)
			_exit(kill(getppid(), SIGUSR1) ? 1 : 0);
		while (waitpid(child, &status, 0) < 0 && errno == EINTR)
			;
		_exit(WEXITSTATUS(status) == 0 && children_ended == 1 ? 0 : 1);
	}
	while (waitpid(middle, &status, 0) < 0 && errno == EINTR)
		;
	say("processes signal to a parent=%d\n", WIFEXITED(status) && !WEXITSTATUS(status));

	middle = fork();
	if (middle == 0)
		_exit(kill(getppid(), SIGUSR1) ? 1 : 0);
	while (waitpid(middle, &status, 0) < 0 && errno == EINTR)
		;
	say("processes signal to the first=%d handled=%d\n",
	    WIFEXITED(status) && !WEXITSTATUS(status), children_ended == 1);
	sigaction(SIGUSR1, &before, 0);
}

static int held_open[2];

static void *wait_for_the_end(void *argument)
{
	char byte;

	(void)argument;
	while (read(held_open[0], &byte, 1) < 0 && errno == EINTR)
		;
	return 0;
}

// What a server holds at once: many processes, or many threads, all alive.
static void many_at_once(void)
{
	static pthread_t threads[100];
	pid_t children[50];
	int alive = 0, made = 0, ended = 0, status = 0;

	(void)!pipe(held_open);
	for (int i = 0; i < 50; i++) {
		children[i] = fork();
		if (children[i] == 0) {
			close(held_open[1]);
			wait_for_the_end(0);
			_exit(0);
		}
		alive += children[i] > 0;
	}
	close(held_open[1]);
	for (int i = 0; i < 50; i++)
		ended += children[i] > 0 && waitpid(children[i], &status, 0) == children[i] &&
			 WIFEXITED(status);
	close(held_open[0]);
	say("processes alive at once=%d ended=%d\n", alive, ended);

	(void)!pipe(held_open);
	for (int i = 0; i < 100; i++)
		made += !pthread_create(&threads[i], 0, wait_for_the_end, 0);
	close(held_open[1]);
	for (int i = 0; i < made; i++)
		pthread_join(threads[i], 0);
	close(held_open[0]);
	say("processes threads at once=%d\n", made);
}

static volatile sig_atomic_t alarms;

static void count_alarm(int signal)
{
	(void)signal;
	alarms++;
}

// The timer that interrupts a call that would wait for too long.
static void timers(void)
{
	struct sigaction action, before;
	struct itimerval every = { { 0, 20000 }, { 0, 20000 } }, off = { { 0, 0 }, { 0, 0 } }, old;
	struct timespec long_one = { 3, 0 }, a_while = { 0, 200000000 };
	int status = 0, ends[2];
	char byte;
	pid_t child;

	memset(&action, 0, sizeof action);
	action.sa_handler = count_alarm;
	sigaction(SIGALRM, &action, &before);

	unsigned none = alarm(5);
	unsigned left = alarm(1);

	say("processes alarm none before=%u left=%u\n", none, left);
	alarms = 0;
	(void)!pipe(ends);
	long result = read(ends[0], &byte, 1);
	int error = result < 0 ? errno : 0;

	say("processes alarm interrupts=%d handled=%d gone=%u\n", error == EINTR, alarms == 1,
	    alarm(0));

	alarms = 0;
	say("processes setitimer=%d\n", setitimer(ITIMER_REAL, &every, 0));
	for (int tries = 0; tries < 100 && alarms < 3; tries++)
		nanosleep(&a_while, 0);
	getitimer(ITIMER_REAL, &old);
	say("processes timer repeats=%d interval=%ld running=%d\n", alarms >= 3,
	    (long)old.it_interval.tv_usec, old.it_value.tv_usec > 0 || old.it_value.tv_sec > 0);
	setitimer(ITIMER_REAL, &off, &old);
	say("processes timer old interval=%ld\n", (long)old.it_interval.tv_usec);
	alarms = 0;
	nanosleep(&a_while, 0);
	say("processes timer off=%d\n", alarms == 0);

	// Not handed on to a child, and it ends one that does not handle it.
	alarm(100);
	child = fork();
	if (child == 0) {
		unsigned left = alarm(0);

		signal(SIGALRM, SIG_DFL);
		alarm(1);
		nanosleep(&long_one, 0);
		_exit(left ? 2 : 1);
	}
	while (waitpid(child, &status, 0) < 0 && errno == EINTR)
		;
	say("processes child ended by its alarm=%d parent keeps=%d\n",
	    WIFSIGNALED(status) && WTERMSIG(status) == SIGALRM, alarm(0) > 90);
	close(ends[0]);
	close(ends[1]);
	sigaction(SIGALRM, &before, 0);
}

// Waits at most three seconds for a child, so one that never ends is reported
// and not waited for.
static int ends_in_time(pid_t child, int *status)
{
	struct timespec pause = { 0, 10000000 };

	for (int tries = 0; tries < 300; tries++) {
		if (waitpid(child, status, WNOHANG) == child)
			return 1;
		nanosleep(&pause, 0);
	}
	return 0;
}

static void *wait_for_nothing(void *argument)
{
	pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
	pthread_cond_t never = PTHREAD_COND_INITIALIZER;

	pthread_mutex_lock(&lock);
	for (;;)
		pthread_cond_wait(&never, &lock);
	return argument;
}

static void *fault_soon(void *argument)
{
	struct timespec pause = { 0, 30000000 };

	nanosleep(&pause, 0);
	*(volatile int *)argument = 1;
	return 0;
}

static void leave_seven(int signal)
{
	(void)signal;
	_exit(7);
}

// A thread that waits for a lock or for another thread hears of what ends its
// process: a `kill`, a fault of another thread, or a signal with a handler.
static void signals_while_waiting(void)
{
	static const struct { const char *name; int signal; } cases[] = {
		{ "kill", SIGKILL }, { "interrupt", SIGINT }, { "handler", SIGUSR1 },
		{ "fault", 0 },
	};

	for (int which = 0; which < 4; which++) {
		struct timespec pause = { 0, 50000000 };
		int status = 0, ready[2];
		char byte;
		pid_t child;

		(void)!pipe(ready);
		child = fork();
		if (child == 0) {
			pthread_t thread;

			signal(SIGINT, SIG_DFL);
			signal(SIGUSR1, leave_seven);
			if (!cases[which].signal) {
				pthread_create(&thread, 0, fault_soon, (void *)16);
				(void)!write(ready[1], "x", 1);
				pthread_join(thread, 0);
				_exit(1);
			}
			(void)!write(ready[1], "x", 1);
			wait_for_nothing(0);
		}
		(void)!read(ready[0], &byte, 1);
		nanosleep(&pause, 0);
		if (cases[which].signal)
			kill(child, cases[which].signal);
		int ended = ends_in_time(child, &status);

		say("processes waiting %s ended=%d status=%d\n", cases[which].name, ended,
		    !ended ? -1 : WIFEXITED(status) ? WEXITSTATUS(status) : -WTERMSIG(status));
		if (!ended) {
			kill(child, SIGKILL);
			ends_in_time(child, &status);
		}
		close(ready[0]);
		close(ready[1]);
	}
}

struct sharer {
	int report;
	char page[3 * 4096];
};

// Runs in the memory of a process that is gone, while others make new ones.
static int outlive(void *argument)
{
	struct sharer *mine = argument;
	struct timespec pause = { 0, 100000000 };
	char good = 'y';

	memset(mine->page, 'm', sizeof mine->page);
	nanosleep(&pause, 0);
	for (size_t i = 0; i < sizeof mine->page; i++)
		if (mine->page[i] != 'm')
			good = 'n';
	(void)!write(mine->report, &good, 1);
	return 0;
}

// A process that shares the memory of its parent keeps it when the parent ends
// or starts another program.
static void memory_outlives_its_maker(void)
{
	for (int how = 0; how < 2; how++) {
		int report[2], status = 0;
		char good = '?';
		pid_t middle;

		(void)!pipe(report);
		middle = fork();
		if (middle == 0) {
			char *stack = mmap(0, 1 << 16, PROT_READ | PROT_WRITE,
					   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
			struct sharer *shared = mmap(0, sizeof *shared, PROT_READ | PROT_WRITE,
						     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
			char *arguments[] = { "true", 0 }, *environment[] = { 0 };

			close(report[0]);
			shared->report = report[1];
			if (clone(outlive, stack + (1 << 16), CLONE_VM | SIGCHLD, shared) < 0)
				_exit(1);
			if (how)
				execve("busybox", arguments, environment);
			_exit(0);
		}
		close(report[1]);
		waitpid(middle, &status, 0);
		for (int i = 0; i < 20; i++) {
			pid_t other = fork();

			if (other == 0) {
				char *fresh = mmap(0, 1 << 20, PROT_READ | PROT_WRITE,
						   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);

				memset(fresh, 'z', 1 << 20);
				_exit(0);
			}
			status_of(other);
		}
		(void)!read(report[0], &good, 1);
		close(report[0]);
		say("processes shared memory after the maker %s=%c\n",
		    how ? "starts a program" : "ends", good);
	}
}

// A signal with a handler does not end the wait of `vfork`: the handler runs
// once the child is done with the memory.
static void vfork_and_a_signal(void)
{
	struct sigaction action, before;
	struct itimerval soon = { { 0, 0 }, { 0, 20000 } };
	struct timespec pause = { 0, 100000000 };
	volatile int seen = 0;
	pid_t child;

	memset(&action, 0, sizeof action);
	action.sa_handler = count_alarm;
	sigaction(SIGALRM, &action, &before);
	alarms = 0;
	setitimer(ITIMER_REAL, &soon, 0);
	child = vfork();
	if (child == 0) {
		nanosleep(&pause, 0);
		seen = 1;
		_exit(0);
	}
	say("processes vfork under a signal saw=%d handled=%d\n", seen, alarms == 1);
	status_of(child);
	sigaction(SIGALRM, &before, 0);
}

static pid_t awaited;

static void *await(void *argument)
{
	int status = 0;

	*(int *)argument = waitpid(awaited, &status, 0) == awaited;
	return 0;
}

// One child is collected once however many wait for it, and children that end
// with their parent leave nothing behind.
static void collected_once(void)
{
	int once = 0;

	for (int round = 0; round < 100; round++) {
		pthread_t other;
		int first = 0, second = 0;

		awaited = fork();
		if (awaited == 0)
			_exit(0);
		pthread_create(&other, 0, await, &first);
		await(&second);
		pthread_join(other, 0);
		once += first + second == 1;
	}
	say("processes collected once=%d\n", once);

	int made = 0;

	for (int round = 0; round < 300; round++) {
		pid_t middle = fork();

		if (middle == 0) {
			if (fork() == 0)
				_exit(0);
			_exit(0);
		}
		made += status_of(middle) == 0;
	}
	say("processes orphans at the edge=%d\n", made);
}

// The value `FUTEX_WAIT` compares is 32 bits, whatever the register holds above.
static void futex_value(void)
{
	uint32_t word = 0xffffffffu;
	struct timespec brief = { 0, 1000000 };
	long result = syscall(SYS_futex, &word, 0 /* FUTEX_WAIT */, -1L, &brief, 0, 0);

	say("processes futex of all ones errno=%d\n", result < 0 ? errno : 0);

	// Another process ends while this one waits: nothing woke it.
	struct timespec while_it_ends = { 0, 300000000 }, soon = { 0, 50000000 };
	pid_t child = fork();

	if (child == 0) {
		nanosleep(&soon, 0);
		_exit(0);
	}
	result = syscall(SYS_futex, &word, 0 /* FUTEX_WAIT */, -1L, &while_it_ends, 0, 0);
	say("processes futex while another ends errno=%d\n", result < 0 ? errno : 0);
	status_of(child);
}

static int on_rabbit(void)
{
	struct utsname system;

	return !uname(&system) && strstr(system.release, "rabbit");
}

static long free_bytes(void)
{
	struct sysinfo memory;

	sysinfo(&memory);
	return (long)memory.freeram * memory.mem_unit;
}

// Locked pages far up, and many pages apart from each other, all come back when
// the process ends. Only Rabbit is asked about its memory.
static void given_back(void)
{
	long before = free_bytes();
	int good = 0;

	for (int round = 0; round < 64; round++) {
		pid_t child = fork();

		if (child == 0) {
			char *far = mmap((void *)0x500000000000ull, 1 << 20,
					 PROT_READ | PROT_WRITE,
					 MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);

			_exit(far == MAP_FAILED || mlock(far, 1 << 20) ? 1 : 0);
		}
		good += status_of(child) == 0;
	}
	say("processes locked far up=%d given back=%d\n", good,
	    !on_rabbit() || before - free_bytes() < 16 << 20);

	before = free_bytes();
	good = 0;
	for (int round = 0; round < 8; round++) {
		pid_t child = fork();

		if (child == 0) {
			char *wide = mmap(0, 300 * 8192, PROT_NONE,
					  MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);

			for (int i = 0; i < 300; i++) {
				if (mprotect(wide + i * 8192, 4096, PROT_READ | PROT_WRITE))
					_exit(1);
				wide[i * 8192] = 1;
			}
			_exit(0);
		}
		good += status_of(child) == 0;
	}
	say("processes pages apart=%d given back=%d\n", good,
	    !on_rabbit() || before - free_bytes() < 8 << 20);
}

// More arguments than the stack a program starts with holds, with enough memory
// and, on Rabbit, with next to none: the call fails or the program runs.
static void long_arguments(void)
{
	static char argument[4000];
	static char *arguments[102];
	char *environment[] = { 0 };
	pid_t child;

	memset(argument, 'a', sizeof argument - 1);
	arguments[0] = "true";
	for (int i = 1; i <= 100; i++)
		arguments[i] = argument;
	child = fork();
	if (child == 0) {
		execve("busybox", arguments, environment);
		_exit(errno);
	}
	say("processes long arguments child=%d\n", status_of(child));

	// Linux would have to run out of memory to say anything here.
	int survived = 1;

	if (on_rabbit()) {
		child = fork();
		if (child == 0) {
			// The ones that try are made while there is memory, and
			// wait to be told.
			enum { ATTEMPTS = 40 };
			int gates[ATTEMPTS][2];
			pid_t attempts[ATTEMPTS];
			char byte = 0;

			for (int i = 0; i < ATTEMPTS; i++) {
				if (pipe(gates[i]))
					_exit(1);
				attempts[i] = fork();
				if (attempts[i] == 0) {
					// So that the end of the maker ends the wait.
					for (int gate = 0; gate <= i; gate++)
						close(gates[gate][1]);
					(void)!read(gates[i][0], &byte, 1);
					execve("busybox", arguments, environment);
					_exit(0);
				}
			}

			// Rabbit keeps an eighth, at most 32 MiB, for itself: stop
			// just above that.
			struct sysinfo memory;
			sysinfo(&memory);
			long total = (long)memory.totalram * memory.mem_unit;
			long floor = (total / 8 < 32 << 20 ? total / 8 : 32 << 20) + (64 << 10);
			// Each other processor keeps some frames to itself.
			floor += (sysconf(_SC_NPROCESSORS_ONLN) - 1) * (256 << 10);
			size_t size = 1ul << 30, used = 0;
			char *all = mmap(0, size, PROT_READ | PROT_WRITE,
					 MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);

			if (all == MAP_FAILED)
				_exit(1);
			// Page by page at the end, so that what is left is known.
			madvise(all, size, MADV_NOHUGEPAGE);
			while (used < size && free_bytes() > floor) {
				size_t step = free_bytes() > floor + (8 << 20) ? 4 << 20 : 4096;

				memset(all + used, 1, step);
				used += step;
			}
			// Each attempt finds a little more than the one before.
			for (int i = 0; i < ATTEMPTS; i++) {
				(void)!write(gates[i][1], "x", 1);
				waitpid(attempts[i], 0, 0);
				used -= 32768;
				madvise(all + used, 32768, MADV_DONTNEED);
			}
			_exit(0);
		}
		survived = status_of(child) == 0;
	}
	say("processes arguments without memory survived=%d\n", survived);
}

static uint32_t never_set;
static volatile int came_back, came_interrupted, came_late;
static long limit_ms;

static long milliseconds(void)
{
	struct timespec now;

	clock_gettime(CLOCK_MONOTONIC, &now);
	return now.tv_sec * 1000 + now.tv_nsec / 1000000;
}

static void *raw_wait(void *argument)
{
	struct timespec limit = { 0, limit_ms * 1000000 };
	long start = milliseconds();
	long result = syscall(SYS_futex, &never_set, 0 /* FUTEX_WAIT */, 0, limit_ms ? &limit : 0,
			      0, 0);

	if (result && errno == EINTR)
		__atomic_add_fetch(&came_interrupted, 1, __ATOMIC_SEQ_CST);
	if (limit_ms && milliseconds() - start > limit_ms + 200)
		__atomic_add_fetch(&came_late, 1, __ATOMIC_SEQ_CST);
	__atomic_add_fetch(&came_back, 1, __ATOMIC_SEQ_CST);
	return argument;
}

// One signal is for one thread. The others that wait on a futex do not hear of
// it, and one that waits for a time still ends when it said.
static void one_signal_many_waiters(void)
{
	static const struct { int flags, limit; } cases[] = {
		{ SA_RESTART, 0 }, { 0, 0 }, { SA_RESTART, 600 },
	};

	for (int which = 0; which < 3; which++) {
		struct sigaction action, before;
		struct timespec pause = { 0, 300000000 };
		sigset_t block, old;
		pthread_t threads[4];

		memset(&action, 0, sizeof action);
		action.sa_handler = count_alarm;
		action.sa_flags = cases[which].flags;
		sigaction(SIGUSR1, &action, &before);
		alarms = 0;
		came_back = came_interrupted = came_late = 0;
		never_set = 0;
		limit_ms = cases[which].limit;
		for (int i = 0; i < 4; i++)
			pthread_create(&threads[i], 0, raw_wait, 0);
		sigemptyset(&block);
		sigaddset(&block, SIGUSR1);
		sigprocmask(SIG_BLOCK, &block, &old);
		nanosleep(&pause, 0);
		kill(getpid(), SIGUSR1);
		nanosleep(&pause, 0);
		int early = limit_ms ? -1 : came_back;

		never_set = 1;
		syscall(SYS_futex, &never_set, 1 /* FUTEX_WAKE */, 4, 0, 0, 0);
		for (int i = 0; i < 4; i++)
			pthread_join(threads[i], 0);
		sigprocmask(SIG_SETMASK, &old, 0);
		sigaction(SIGUSR1, &before, 0);
		say("processes one signal restart=%d timed=%d handled=%d back-early=%d interrupted=%d late=%d\n",
		    cases[which].flags != 0, cases[which].limit != 0, alarms == 1, early,
		    came_interrupted, came_late);
	}
}

void processes(void)
{
	restarted(SA_RESTART, "restarting");
	restarted(0, "plain");
	to_the_parent();
	timers();
	many_at_once();
	quick();
	copies();
	kernel_writes();
	protections();
	large_and_locked();
	vectors();
	with_threads();
	child_signal();
	shared_memory_child();
	many();
	run_again();
	signals_while_waiting();
	memory_outlives_its_maker();
	vfork_and_a_signal();
	collected_once();
	futex_value();
	given_back();
	long_arguments();
	one_signal_many_waiters();
}
