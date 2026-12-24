// SPDX-License-Identifier: GPL-2.0-only
// What a `fork` costs, with the same static program on Rabbit and on Linux. Two
// figures per size of the memory of the parent: `fork`, `_exit` and `wait`, and
// the same when the child writes one byte in every page, which pays for the
// copies. The pages are 4 KiB on both kernels (`MADV_NOHUGEPAGE`).

#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/reboot.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define PAGE 4096
// Fewer rounds where one of them is long.
#define ROUNDS 201
#define LARGE_ROUNDS 31
#define WARMUP 5

static double now_us(void)
{
	struct timespec time;

	clock_gettime(CLOCK_MONOTONIC, &time);
	return time.tv_sec * 1e6 + time.tv_nsec / 1e3;
}

static int by_value(const void *a, const void *b)
{
	double x = *(const double *)a, y = *(const double *)b;

	return (x > y) - (x < y);
}

static int measure(char *area, long size, int writes)
{
	static double times[ROUNDS];
	int rounds = size >= 64L << 20 ? LARGE_ROUNDS : ROUNDS;

	for (int round = -WARMUP; round < rounds; round++) {
		double start = now_us();
		int status = 0;
		pid_t child = fork();

		if (child == 0) {
			if (writes)
				for (long offset = 0; offset < size; offset += PAGE)
					area[offset] = 2;
			_exit(0);
		}
		if (child < 0 || waitpid(child, &status, 0) != child || status != 0)
			return -1;
		if (round >= 0)
			times[round] = now_us() - start;
	}
	qsort(times, rounds, sizeof times[0], by_value);
	printf("FORK mib=%ld writes=%d min_us=%.1f p50_us=%.1f p99_us=%.1f\n", size >> 20,
	       writes, times[0], times[rounds / 2], times[rounds * 99 / 100]);
	return 0;
}

int main(void)
{
	static const long sizes[] = { 0, 1L << 20, 16L << 20, 128L << 20 };
	int failed = 0;

	setvbuf(stdout, 0, _IONBF, 0);
	for (unsigned index = 0; index < sizeof sizes / sizeof sizes[0]; index++) {
		long size = sizes[index];
		char *area = 0;

		if (size) {
			area = mmap(0, size, PROT_READ | PROT_WRITE,
				    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
			if (area == MAP_FAILED)
				return 1;
			madvise(area, size, MADV_NOHUGEPAGE);
			for (long offset = 0; offset < size; offset += PAGE)
				area[offset] = 1;
		}
		failed |= measure(area, size, 0) != 0;
		if (size)
			failed |= measure(area, size, 1) != 0;
		if (size)
			munmap(area, size);
	}
	puts(failed ? "FORK FAILED" : "FORK OK");
	if (getpid() == 1)
		reboot(RB_POWER_OFF);
	return failed;
}
