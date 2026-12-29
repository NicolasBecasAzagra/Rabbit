// SPDX-License-Identifier: GPL-2.0-only
// The POSIX suite of Rabbit: one static program that prints what it observes.
// Every line starts with "POSIX", so the output of a boot can be cut out of the
// console and compared with the output of the same program on Linux.

#include <stdarg.h>
#include <stdio.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <stdlib.h>
#include <string.h>

#include "posix.h"

void say(const char *format, ...)
{
	char line[512] = "POSIX ";
	va_list arguments;
	int length;

	va_start(arguments, format);
	length = vsnprintf(line + 6, sizeof line - 6, format, arguments);
	va_end(arguments);
	if (length > 0)
		(void)!write(1, line, 6 + (length < (int)sizeof line - 7 ? length : (int)sizeof line - 7));
}

// The shell suite, in a process of its own.
// A name in `tools/` for each command someone is likely to type: the archive
// only links the ones the suite runs.
static void link_commands(void)
{
	static const char *const names[] = {
		"awk",	 "cat",	  "chmod",  "clear", "cp",    "cut",   "date",
		"dd",	 "df",	  "diff",   "du",    "echo",  "env",   "find",
		"free",	 "grep",  "head",   "hexdump", "kill", "less", "ln",
		"ls",	 "md5sum", "mkdir", "mv",    "nproc", "od",    "ps",
		"pwd",	 "rm",	  "rmdir",  "sed",   "seq",   "sha256sum", "sleep",
		"sort",	 "stat",  "tail",   "tee",   "top",   "touch", "tr",
		"uname", "uniq",  "uptime", "vi",    "wc",    "xargs",
	};
	char path[64];

	mkdir("tools", 0755);
	for (unsigned at = 0; at < sizeof names / sizeof *names; at++) {
		snprintf(path, sizeof path, "tools/%s", names[at]);
		(void)!symlink("../busybox", path);
	}
}

static void shell(void)
{
	char *arguments[] = { "sh", "suite.sh", 0 };
	char *environment[] = { "PATH=bin", "LD_LIBRARY_PATH=lib", "SUITE=shell", 0 };
	int status = 0;
	pid_t child = fork();

	if (child == 0) {
		execve("busybox", arguments, environment);
		_exit(127);
	}
	waitpid(child, &status, 0);
	say("shell status=%d\n", WIFEXITED(status) ? WEXITSTATUS(status) : -WTERMSIG(status));
}

int main(int argc, char **argv)
{
	// `shell`: a shell for whoever is at the serial line, with `rabbit.tty`.
	if (argc == 2 && !strcmp(argv[1], "shell")) {
		char *arguments[] = { "sh", "-i", 0 };
		link_commands();
		char *environment[] = { "PATH=/tools:/bin", "HOME=/", "PS1=rabbit:$PWD# ",
					"TERM=vt100", 0 };
		execve("busybox", arguments, environment);
		return 127;
	}
	// `hog`: use up the memory, then make the kernel allocate. In Rabbit only.
	if (argc == 2 && !strcmp(argv[1], "hog")) {
		hog();
		return 0;
	}
	// `fuzz SEED ROUNDS`: random system calls, in Rabbit only.
	if (argc == 4 && !strcmp(argv[1], "fuzz")) {
		fuzz(strtoull(argv[2], 0, 10), atoi(argv[3]));
		return 0;
	}
	faults();
	memory();
	page_protections();
	files();
	processes();
	shell();
	links_under_policy();
	say("done\n");
	return 0;
}
