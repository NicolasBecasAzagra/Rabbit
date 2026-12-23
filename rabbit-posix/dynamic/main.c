// SPDX-License-Identifier: GPL-2.0-only
// A dynamically linked program: its interpreter is the loader of musl, it is
// linked against a library and it loads another with `dlopen`.

#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

const char *greet(int index);
int greet_calls(void);

static __thread int local = 5;

static void *in_thread(void *argument)
{
	local += 1;
	*(int *)argument = local;
	return 0;
}

int main(int argc, char **argv)
{
	int (*plugin)(int);
	pthread_t thread;
	int seen = 0;
	void *handle;

	printf("POSIX dynamic argc=%d argv0=%s variable=%s\n", argc, argv[0],
	       getenv("SUITE") ? getenv("SUITE") : "none");
	printf("POSIX dynamic library=%s %s calls=%d\n", greet(0), greet(1), greet_calls());
	handle = dlopen("lib/libplugin.so", RTLD_NOW);
	plugin = handle ? (int (*)(int))dlsym(handle, "plugin") : 0;
	printf("POSIX dynamic dlopen=%d %s\n", plugin ? plugin(2) : -1, plugin ? "" : dlerror());
	pthread_create(&thread, 0, in_thread, &seen);
	pthread_join(thread, 0);
	printf("POSIX dynamic thread local=%d here=%d\n", seen, local);
	fflush(stdout);
	return 7;
}
