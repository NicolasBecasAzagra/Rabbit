// SPDX-License-Identifier: GPL-2.0-only
// The POSIX suite of Rabbit: one static program that prints what it observes.
// Every line starts with "POSIX", so the output of a boot can be cut out of the
// console and compared with the output of the same program on Linux.

#include <sys/utsname.h>
#include <sys/sysinfo.h>
#include <fcntl.h>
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

// What someone at the shell sees first, and the commands it adds. The console of
// the screen has ASCII only.
#define CYAN "\033[1;36m"
#define GREY "\033[90m"
#define WHITE "\033[1;37m"
#define OFF "\033[0m"

static void welcome(void)
{
	struct sysinfo memory;
	struct utsname name;
	long processors = sysconf(_SC_NPROCESSORS_ONLN);

	if (sysinfo(&memory) || uname(&name))
		return;
	unsigned long long unit = memory.mem_unit;
	// Clear the notes of the boot away; the serial line keeps them.
	printf("\033[2J\033[H\n"
	       CYAN "   (\\(\\     " WHITE "R A B B I T" OFF "\n"
	       CYAN "   ( -.-)    " GREY "%s %s, %s" OFF "\n"
	       CYAN "   o_(\")(\")  " GREY "%ld processor%s, %llu MiB free of %llu" OFF "\n\n"
	       "   Type " CYAN "help" OFF " to see what there is, " CYAN "exit" OFF
	       " to switch off.\n\n",
	       name.sysname, name.release, name.machine, processors,
	       processors == 1 ? "" : "s", (memory.freeram * unit) >> 20,
	       (memory.totalram * unit) >> 20);
	fflush(stdout);
}

static void write_profile(void)
{
	static const char profile[] =
		"help() {\n"
		"  printf '\\n\\033[1;37m  Files\\033[0m      ls  cd  cat  cp  mv  rm  mkdir  find  grep  vi\\n'\n"
		"  printf '\\033[1;37m  System\\033[0m     ps  top  free  df  uptime  uname  kill  nproc\\n'\n"
		"  printf '\\033[1;37m  Text\\033[0m       head  tail  sort  uniq  wc  cut  sed  awk  tr\\n'\n"
		"  printf '\\033[1;37m  Keys\\033[0m       Ctrl+C stops   Ctrl+Z suspends (then fg or bg)\\n'\n"
		"  printf '             Ctrl+D ends input        arrows recall\\n\\n'\n"
		"}\n"
		"alias ll='ls -l'\n"
		"alias la='ls -A'\n";
	int file = open(".rabbitrc", O_WRONLY | O_CREAT | O_TRUNC, 0644);

	if (file >= 0) {
		(void)!write(file, profile, sizeof profile - 1);
		close(file);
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
		write_profile();
		welcome();
		char *environment[] = {
			"PATH=/tools:/bin", "HOME=/", "ENV=/.rabbitrc", "TERM=vt100",
			"PS1=" CYAN "rabbit" OFF " \033[1;34m$PWD" OFF "# ", 0
		};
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
