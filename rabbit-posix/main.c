// SPDX-License-Identifier: GPL-2.0-only
// The POSIX suite of Rabbit: one static program that prints what it observes.
// Every line starts with "POSIX", so the output of a boot can be cut out of the
// console and compared with the output of the same program on Linux.

#include <sys/statfs.h>
#include <sys/ioctl.h>
#include <cpuid.h>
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
		"ls",	 "md5sum", "mkdir", "mv",    "nproc", "od",    "poweroff", "ps",
		"pwd",	 "reboot", "rm",	  "rmdir",  "sed",   "seq",   "sha256sum", "sleep",
		"sort",	 "stat",  "tail",   "tee",   "top",   "touch", "tr",
		"uname", "uniq",  "uptime", "vi",    "wc",    "xargs",
	};
	char path[64];

	mkdir("tools", 0755);
	for (unsigned at = 0; at < sizeof names / sizeof *names; at++) {
		snprintf(path, sizeof path, "tools/%s", names[at]);
		(void)!symlink("../busybox", path);
	}
	// This program under another name: it tells them apart by it.
	(void)!symlink("../bench", "tools/keymap");
	if (!access("ask", X_OK))
		(void)!symlink("../ask", "tools/models");
}

// What someone at the shell sees first: the logo of the project, a rabbit, with
// what the machine says of itself beside it.
#define BLUE "\033[34m"
#define TITLE "\033[1;32m"
#define KEY "\033[1;34m"
#define OFF "\033[0m"

static const char *const logo[] = {
	"⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀",
	"⠀⠀⢀⣤⣤⣀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀",
	"⠀⣰⣿⣿⣿⣿⣧⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀",
	"⠀⣿⣿⣿⣿⣿⣿⡇⠀⠀⠀⠀⠀⢀⣤⣤⣤⣄⡀⠀⠀⠀",
	"⢸⣿⣿⣿⣿⣿⣿⣿⠀⠀⠀⠀⣰⣿⣿⣿⣿⣿⣿⣦⠀⠀",
	"⢸⣿⣿⣿⣿⣿⣿⣿⠀⠀⠀⠀⢿⣿⣿⣿⣿⣿⣿⣿⣇⠀",
	"⠈⣿⣿⣿⣿⣿⣿⡏⠀⠀⠀⣴⣦⣤⣈⠙⣿⣿⣿⣿⣿⠀",
	"⠀⢿⣿⣿⣿⣿⣿⡇⠀⠀⣸⣿⣿⣿⣿⠇⠈⢿⣿⣿⣿⠃",
	"⠀⠸⣿⣿⣿⣿⣿⠃⠀⠀⣿⣿⣿⣿⡟⠀⠀⠀⠻⣿⡿⠀",
	"⠀⠀⢿⣿⣿⣿⣿⠀⠀⢰⣿⣿⣿⣿⠃⠀⠀⠀⠀⠀⠀⠀",
	"⠀⠀⠘⣿⣿⣿⡏⠀⠀⢸⣿⣿⣿⣿⠀⠀⠀⠀⠀⠀⠀⠀",
	"⠀⠀⠀⠘⣿⣿⡇⠀⠀⢸⣿⣿⣿⡏⠀⠀⠀⠀⠀⠀⠀⠀",
	"⠀⠀⠀⠀⠘⠛⠀⠀⠀⠈⠛⠛⠛⠁⠀⠀⠀⠀⠀⠀⠀⠀",
	"⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀",
};

// The name of the processor, as it says it itself.
static void processor_name(char *into)
{
	unsigned int *words = (unsigned int *)into;

	memset(into, 0, 49);
	if (__get_cpuid_max(0x80000000, 0) < 0x80000004) {
		strcpy(into, "x86_64");
		return;
	}
	for (unsigned int leaf = 0; leaf < 3; leaf++, words += 4)
		__get_cpuid(0x80000002 + leaf, words, words + 1, words + 2, words + 3);
}

#define FACTS 11

static void facts(char lines[FACTS][96])
{
	struct sysinfo memory = { 0 };
	struct utsname name = { 0 };
	struct winsize window = { 24, 80, 0, 0 };
	struct statfs disk = { 0 };
	char processor[49], *brand = processor;
	double up = 0;

	sysinfo(&memory);
	uname(&name);
	ioctl(1, TIOCGWINSZ, &window);
	statfs("/", &disk);
	processor_name(processor);
	while (*brand == ' ')
		brand++;
	FILE *uptime = fopen("/proc/uptime", "r");
	if (uptime) {
		if (fscanf(uptime, "%lf", &up) != 1)
			up = 0;
		fclose(uptime);
	}
	unsigned long long unit = memory.mem_unit ? memory.mem_unit : 1;
	unsigned long long total = (memory.totalram * unit) >> 20;
	unsigned long long used = total - ((memory.freeram * unit) >> 20);
	unsigned long long room = ((unsigned long long)disk.f_blocks * disk.f_bsize) >> 20;
	unsigned long long left = ((unsigned long long)disk.f_bavail * disk.f_bsize) >> 20;

	snprintf(lines[0], 96, TITLE "root" OFF "@" TITLE "rabbit" OFF);
	snprintf(lines[1], 96, "-----------");
	snprintf(lines[2], 96, KEY "OS" OFF ": Rabbit %s", name.machine);
	snprintf(lines[3], 96, KEY "Kernel" OFF ": %s (Linux ABI)", name.release);
	snprintf(lines[4], 96, KEY "Uptime" OFF ": %d min %d s", (int)up / 60, (int)up % 60);
	snprintf(lines[5], 96, KEY "Shell" OFF ": busybox ash");
	snprintf(lines[6], 96, KEY "Terminal" OFF ": %u x %u", window.ws_col, window.ws_row);
	snprintf(lines[7], 96, KEY "CPU" OFF ": %.40s", brand);
	snprintf(lines[8], 96, KEY "Cores" OFF ": %ld", sysconf(_SC_NPROCESSORS_ONLN));
	snprintf(lines[9], 96, KEY "Memory" OFF ": %llu MiB / %llu MiB (%llu%%)", used,
		 total, total ? used * 100 / total : 0);
	snprintf(lines[10], 96, KEY "Files" OFF ": %llu MiB / %llu MiB, in memory",
		 room - left, room);
}

// What to type first, under the logo: the model, the layout of the keyboard,
// which is wrong for many, and how to turn the machine off.
static void hints(void)
{
	char list[128] = { 0 };
	const char *layout = ioctl(0, 0x5260, list) == 0 ? list : "us";
	int model = !access("ask", X_OK);

	printf("\n  " KEY "R A B B I T" OFF "    Type " KEY "help" OFF
	       " to see what there is.\n");
	printf("                 " KEY "ask" OFF "        %s\n",
	       model ? "talk to the model (" KEY "models" OFF " lists them)"
		     : "no model in this image (run it to see how)");
	printf("                 " KEY "keymap" OFF
	       "     keyboard layout: %s (" KEY "keymap NAME" OFF
	       " changes it)\n",
	       layout);
	printf("                 " KEY "poweroff" OFF "   turn the machine off\n\n");
}

static void welcome(void)
{
	char lines[FACTS][96];

	facts(lines);
	// Clear the notes of the boot away; the serial line keeps them.
	printf("\033[2J\033[H\n");
	for (unsigned row = 0; row < sizeof logo / sizeof *logo; row++) {
		printf("  " BLUE "%s" OFF "   ", logo[row]);
		if (row < FACTS) {
			printf("%s", lines[row]);
		} else if (row == FACTS + 1 || row == FACTS + 2) {
			// The colours of the terminal, the plain ones and the bright.
			for (int colour = 0; colour < 8; colour++)
				printf("\033[%dm   ", (row == FACTS + 1 ? 40 : 100) + colour);
			printf(OFF);
		}
		printf("\n");
	}
	hints();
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
		"  printf '             Ctrl+D ends input        arrows recall\\n'\n"
		"  printf '             Shift+PgUp and PgDn scroll back on the screen\\n'\n"
		"  printf '\\033[1;37m  Machine\\033[0m    keymap es (keymap lists)   poweroff   reboot\\n'\n"
		"  printf '\\033[1;37m  Model\\033[0m      ask what is a kernel   (ask alone to chat)   models\\n'\n"
		"  echo\n"
		"}\n"
		"alias ll='ls -l'\n"
		// In an image with a model: the notes of its runtime go nowhere,
		// and the answer by the third descriptor.
		// In one without, `ask` says how to get one.
		"if [ -x /ask ]; then\n"
		"  ask() { /ask \"$@\" 3>&1 >/dev/null; }\n"
		"else\n"
		"  ask() { echo 'No model in this image. On your computer, make image builds one with models.'; return 1; }\n"
		"  models() { ask; }\n"
		"fi\n"
		// Without `-f` busybox asks an init that is not there.
		"alias poweroff='poweroff -f'\n"
		"alias reboot='reboot -f'\n"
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

// `keymap`: the layout of the keyboard, or the one to change to. The two
// requests are Rabbit's own.
static int keymap(const char *wanted)
{
	char list[128] = { 0 }, name[16] = { 0 };

	if (!wanted) {
		if (ioctl(0, 0x5260, list) != 0) {
			perror("keymap");
			return 1;
		}
		printf("layout: %s\nlayouts: %s\n", list, list + strlen(list) + 1);
		return 0;
	}
	strncpy(name, wanted, sizeof name - 1);
	if (ioctl(0, 0x5261, name) != 0) {
		fprintf(stderr, "keymap: no layout \"%s\" (run keymap to see them)\n", wanted);
		return 1;
	}
	return 0;
}

int main(int argc, char **argv)
{
	const char *called = strrchr(argv[0], '/');
	if (!strcmp(called ? called + 1 : argv[0], "keymap"))
		return keymap(argc > 1 ? argv[1] : 0);
	// `shell`: a shell for whoever is at the serial line, with `rabbit.tty`.
	if (argc == 2 && !strcmp(argv[1], "shell")) {
		char *arguments[] = { "sh", "-i", 0 };
		link_commands();
		write_profile();
		welcome();
		char *environment[] = {
			"PATH=/tools:/bin", "HOME=/", "ENV=/.rabbitrc", "TERM=vt100",
			// Two lines: who and where, then the arrow one types after. The
			// marks tell the shell what takes no room.
			"PS1=\\[" BLUE "\\]\u250c\\[" TITLE "\\]root@rabbit \\[" KEY "\\]$PWD\\["
			OFF "\\]\n\\[" BLUE "\\]\u2514\u27a4 \\[" OFF "\\]",
			"LANG=C.UTF-8", "LC_ALL=C.UTF-8", 0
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
