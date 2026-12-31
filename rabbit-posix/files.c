// SPDX-License-Identifier: GPL-2.0-only
// Descriptors and pipes, as a program sees them on Linux.

#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
// The musl sysroot has no kernel headers.
#define FUTEX_WAIT 0
#define FUTEX_WAKE 1
#include <sys/epoll.h>
#include <sys/ioctl.h>
#include <sys/select.h>
#include <sys/resource.h>
#include <sys/statfs.h>
#include <stddef.h>
#include <poll.h>
#include <sys/un.h>
#include <sys/sendfile.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/sysinfo.h>
#include <sys/sysmacros.h>
#include <sys/utsname.h>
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

	// An offset is where the bytes go, on a file opened to append too.
	int appending = open("posix.tmp", O_WRONLY | O_APPEND);
	long before = length_of(file);
	say("files pwrite appending=%ld grew=%ld\n", (long)pwrite(appending, "xy", 2, 0),
	    length_of(file) - before);
	close(appending);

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

static struct stat about(const char *path)
{
	struct stat found;

	memset(&found, 0, sizeof found);
	(void)!stat(path, &found);
	return found;
}

static int recent(time_t when)
{
	time_t now = time(0);

	return when > now - 5 && when < now + 5;
}

// When a file was written, which is what a build compares.
static void times_of_files(void)
{
	static const struct timespec old[2] = { { 1000000000, 111 }, { 1200000000, 222 } };
	struct timespec some[2] = { { 0, UTIME_OMIT }, { 1300000000, 333 } };
	int file = open("posix.tmp", O_RDWR | O_CREAT | O_TRUNC, 0600);
	struct stat found = about("posix.tmp");

	say("files new file written recently=%d accessed recently=%d\n", recent(found.st_mtime),
	    recent(found.st_atime));
	say("files utimensat=%d\n", failed(utimensat(AT_FDCWD, "posix.tmp", old, 0)));
	found = about("posix.tmp");
	say("files times read back %ld.%ld %ld.%ld changed recently=%d\n", (long)found.st_atim.tv_sec,
	    found.st_atim.tv_nsec, (long)found.st_mtim.tv_sec, found.st_mtim.tv_nsec,
	    recent(found.st_ctime));
	say("files utimensat omit=%d\n", failed(utimensat(AT_FDCWD, "posix.tmp", some, 0)));
	found = about("posix.tmp");
	say("files omitted kept=%ld set=%ld\n", (long)found.st_atime, (long)found.st_mtime);

	(void)!write(file, "x", 1);
	say("files write moves the time=%d\n", recent(about("posix.tmp").st_mtime));
	say("files futimens=%d\n", failed(futimens(file, old)));
	(void)!fstat(file, &found);
	say("files fstat time=%ld\n", (long)found.st_mtime);
	(void)!ftruncate(file, 0);
	say("files ftruncate moves the time=%d\n", recent(about("posix.tmp").st_mtime));
	(void)!futimens(file, old);
	say("files utimensat now=%d\n", failed(utimensat(AT_FDCWD, "posix.tmp", 0, 0)));
	say("files now is recent=%d\n", recent(about("posix.tmp").st_mtime));

	some[1].tv_nsec = 1000000000;
	say("files utimensat bad nanoseconds=%d\n", failed(utimensat(AT_FDCWD, "posix.tmp", some, 0)));
	say("files utimensat missing=%d\n", failed(utimensat(AT_FDCWD, "posix.none", old, 0)));
	close(file);
	unlink("posix.tmp");

	(void)!mkdir("posix.dir", 0700);
	say("files directory utimensat=%d\n", failed(utimensat(AT_FDCWD, "posix.dir", old, 0)));
	say("files directory time=%ld\n", (long)about("posix.dir").st_mtime);
	rmdir("posix.dir");
}

static unsigned mode_of(const char *path)
{
	return about(path).st_mode & 07777;
}

// Who a file belongs to and its permissions. The suite runs as root in Rabbit
// and as a user on Linux, so it only gives a file to itself.
static void owners(void)
{
	mode_t before = umask(027);
	int file = open("posix.tmp", O_RDWR | O_CREAT | O_TRUNC, 0666);
	struct stat found;
	pid_t child;
	int status = 0;

	say("files created mode=%o\n", mode_of("posix.tmp"));
	close(open("posix.tmp", O_RDWR | O_CREAT, 0600));
	say("files open again keeps mode=%o\n", mode_of("posix.tmp"));
	found = about("posix.tmp");
	say("files mine user=%d group=%d\n", found.st_uid == getuid(), found.st_gid == getgid());

	say("files chmod=%d mode=%o\n", failed(chmod("posix.tmp", 04755)), mode_of("posix.tmp"));
	say("files chown to nobody new=%d\n", failed(chown("posix.tmp", -1, -1)));
	say("files chown to myself=%d\n", failed(chown("posix.tmp", getuid(), getgid())));
	say("files chown takes set user id mode=%o\n", mode_of("posix.tmp"));
	say("files fchmod=%d\n", failed(fchmod(file, 0600)));
	(void)!fstat(file, &found);
	say("files fstat mode=%o\n", found.st_mode & 07777);
	say("files fchown=%d\n", failed(fchown(file, getuid(), getgid())));
	say("files chmod missing=%d chown missing=%d\n", failed(chmod("posix.none", 0600)),
	    failed(chown("posix.none", getuid(), getgid())));

	(void)!mkdir("posix.dir", 0777);
	say("files directory mode=%o\n", mode_of("posix.dir"));
	say("files directory chmod=%d mode=%o\n", failed(chmod("posix.dir", 0700)),
	    mode_of("posix.dir"));
	rmdir("posix.dir");

	child = fork();
	if (child == 0)
		_exit(umask(0) == 027 ? 0 : 1);
	(void)!waitpid(child, &status, 0);
	say("files child has the umask=%d parent keeps it=%o\n", WIFEXITED(status) && !WEXITSTATUS(status),
	    (unsigned)umask(before));
	close(file);
	unlink("posix.tmp");
}

// The number of the line `name` of a `meminfo`, in bytes.
static unsigned long long line_of(const char *text, const char *name)
{
	const char *at = strstr(text, name);
	unsigned long long value = 0;

	if (!at)
		return 0;
	for (at += strlen(name); *at == ' '; at++)
		;
	for (; *at >= '0' && *at <= '9'; at++)
		value = value * 10 + (unsigned)(*at - '0');
	return value * 1024;
}

// What `free` reads.
static void memory_report(void)
{
	static char whole[8192], pieces[8192];
	struct sysinfo info;
	struct stat found = about("/proc/meminfo");
	int file = open("/proc/meminfo", O_RDONLY);
	long length = 0, again = 0, got;
	unsigned long long total, left, available;

	while (file >= 0 && (got = read(file, whole + length, sizeof whole - 1 - length)) > 0)
		length += got;
	total = line_of(whole, "MemTotal:");
	left = line_of(whole, "MemFree:");
	available = line_of(whole, "MemAvailable:");
	sysinfo(&info);
	say("files meminfo regular=%d size=%ld\n", S_ISREG(found.st_mode), (long)found.st_size);
	say("files meminfo total as sysinfo=%d\n", total == (unsigned long long)info.totalram * info.mem_unit);
	say("files meminfo free within=%d available within=%d\n", left > 0 && left <= total,
	    available > 0 && available <= total);

	// In pieces, from the start again.
	say("files meminfo seek=%ld\n", (long)lseek(file, 0, SEEK_SET));
	while ((got = read(file, pieces + again, 7)) > 0 && again < (long)sizeof pieces - 8)
		again += got;
	say("files meminfo in pieces same length=%d same start=%d\n", again == length,
	    !memcmp(pieces, "MemTotal:", 9));
	memset(pieces, 0, sizeof pieces);
	say("files meminfo pread=%ld is=%s\n", (long)pread(file, pieces, 3, 3), pieces);
	close(file);

	say("files meminfo to write=%d as directory=%d\n", failed(open("/proc/meminfo", O_WRONLY)),
	    failed(open("/proc/meminfo", O_RDONLY | O_DIRECTORY)));
	say("files proc missing=%d\n", failed(open("/proc/none.here", O_RDONLY)));

	DIR *directory = opendir("/proc");
	struct dirent *entry;
	int listed = 0;

	while (directory && (entry = readdir(directory)))
		listed += !strcmp(entry->d_name, "meminfo");
	if (directory)
		closedir(directory);
	say("files proc lists meminfo=%d\n", listed);
}

// What `/proc/<who>/<what>` holds, and its length, or minus the error.
static long proc_file(const char *who, const char *what, char *into, long room)
{
	char path[64];
	long length = 0, got;
	int file;

	snprintf(path, sizeof path, "/proc/%s/%s", who, what);
	file = open(path, O_RDONLY);
	if (file < 0)
		return -errno;
	while ((got = read(file, into + length, room - 1 - length)) > 0)
		length += got;
	into[length] = 0;
	close(file);
	return length;
}

// The state and the parent in a `stat` line, after the name in brackets.
static void state_of(const char *who, char *state, int *parent)
{
	char line[1024];
	const char *after;

	*state = '?';
	*parent = -1;
	if (proc_file(who, "stat", line, sizeof line) > 0 && (after = strrchr(line, ')')))
		sscanf(after + 1, " %c %d", state, parent);
}

// What `ps` reads.
static void processes_report(void)
{
	char line[1024], who[16], state;
	int parent, ends[2];
	long length;
	pid_t child;

	state_of("self", &state, &parent);
	say("files proc self state=%c parent right=%d\n", state, parent == getppid());
	proc_file("self", "stat", line, sizeof line);
	say("files proc self pid right=%d\n", atoi(line) == getpid());

	// One that waits for a byte: asleep, with the arguments it was started with.
	(void)!pipe(ends);
	child = fork();
	if (child == 0) {
		char *arguments[] = { "sleep", "5", 0 };
		char *environment[] = { 0 };

		execve("busybox", arguments, environment);
		_exit(127);
	}
	snprintf(who, sizeof who, "%d", child);
	usleep(100000);
	state_of(who, &state, &parent);
	say("files proc child state=%c parent right=%d\n", state, parent == getpid());
	length = proc_file(who, "cmdline", line, sizeof line);
	say("files proc child cmdline=%ld %d\n", length,
	    length == 8 && !memcmp(line, "sleep\0" "5", 8));
	proc_file(who, "comm", line, sizeof line);
	say("files proc child comm=%s", line);

	DIR *directory = opendir("/proc");
	struct dirent *entry;
	int listed = 0;

	while (directory && (entry = readdir(directory)))
		listed += !strcmp(entry->d_name, who);
	if (directory)
		closedir(directory);
	say("files proc lists the child=%d\n", listed);

	// `top` goes into `/proc` and names what is there from inside.
	if (fork() == 0) {
		int entered = !chdir("/proc");
		int inside = open("meminfo", O_RDONLY);
		int process = !chdir(who);

		_exit(entered && inside >= 0 && process && !access("stat", R_OK) ? 0 : 1);
	}
	int status = 0;

	wait(&status);
	say("files proc entered=%d\n", WIFEXITED(status) && !WEXITSTATUS(status));

	kill(child, SIGKILL);
	usleep(100000);
	state_of(who, &state, &parent);
	say("files proc ended child state=%c cmdline=%ld\n", state,
	    proc_file(who, "cmdline", line, sizeof line));
	waitpid(child, 0, 0);
	say("files proc collected child=%ld\n", proc_file(who, "stat", line, sizeof line));
	close(ends[0]);
	close(ends[1]);
}

// What a link leads to, or the error.
static const char *target_of(const char *path)
{
	static char target[128];
	long length = readlink(path, target, sizeof target - 1);

	if (length < 0)
		snprintf(target, sizeof target, "errno %d", errno);
	else
		target[length] = 0;
	return target;
}

static void write_file(const char *path, const char *text)
{
	int file = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);

	(void)!write(file, text, strlen(text));
	close(file);
}

static const char *read_file(const char *path)
{
	static char text[64];
	int file = open(path, O_RDONLY);
	long length;

	if (file < 0) {
		snprintf(text, sizeof text, "errno %d", errno);
		return text;
	}
	length = read(file, text, sizeof text - 1);
	text[length < 0 ? 0 : length] = 0;
	close(file);
	return text;
}

// Symbolic links, to files and to directories, and a name that must be new.
static void links(void)
{
	struct stat found;
	int file;

	write_file("posix.tmp", "kept");
	say("files symlink=%d taken=%d\n", failed(symlink("posix.tmp", "posix.link")),
	    failed(symlink("posix.tmp", "posix.link")));
	say("files readlink=%s\n", target_of("posix.link"));
	say("files through the link=%s\n", read_file("posix.link"));
	memset(&found, 0, sizeof found);
	(void)!lstat("posix.link", &found);
	say("files lstat link=%d length=%ld\n", S_ISLNK(found.st_mode), (long)found.st_size);
	say("files stat through=%d length=%ld\n", S_ISREG(about("posix.link").st_mode),
	    (long)about("posix.link").st_size);
	say("files nofollow=%d\n", failed(open("posix.link", O_RDONLY | O_NOFOLLOW)));
	write_file("posix.link", "over");
	say("files written through=%s\n", read_file("posix.tmp"));

	say("files must be new=%d link too=%d\n",
	    failed(open("posix.tmp", O_WRONLY | O_CREAT | O_EXCL, 0600)),
	    failed(open("posix.link", O_WRONLY | O_CREAT | O_EXCL, 0600)));

	// Reading with O_CREAT makes the file too.
	file = open("posix.read", O_RDONLY | O_CREAT, 0600);
	say("files made by reading=%d there=%d write=%d\n", file >= 0, access("posix.read", F_OK) == 0,
	    (int)write(file, "x", 1));
	close(file);
	say("files a directory with create=%d\n", failed(open(".", O_RDONLY | O_CREAT, 0600)));
	unlink("posix.read");

	// A link to nothing names what is made through it.
	(void)!symlink("posix.later", "posix.dangling");
	say("files dangling=%s\n", read_file("posix.dangling"));
	write_file("posix.dangling", "made");
	say("files made through=%s\n", read_file("posix.later"));

	(void)!symlink("posix.one", "posix.two");
	(void)!symlink("posix.two", "posix.one");
	say("files loop=%s\n", read_file("posix.one"));

	// In the middle of a path, and `..` after it leads from where it points.
	(void)!mkdir("posix.dir", 0755);
	(void)!mkdir("posix.dir/inner", 0755);
	write_file("posix.dir/beside", "beside");
	write_file("posix.dir/inner/deep", "deep");
	(void)!symlink("posix.dir/inner", "posix.way");
	say("files through a directory=%s\n", read_file("posix.way/deep"));
	say("files up from a link=%s\n", read_file("posix.way/../beside"));

	say("files rename link=%d leads=%s\n", failed(rename("posix.link", "posix.moved")),
	    target_of("posix.moved"));
	say("files unlink link=%d target=%s\n", failed(unlink("posix.moved")), read_file("posix.tmp"));
	say("files readlink of a file=%s\n", target_of("posix.tmp"));

	// To a file of the archive, which the program did not make.
	(void)!symlink("suite.sh", "posix.script");
	file = open("posix.script", O_RDONLY);
	say("files link to the archive=%d\n", file >= 0);
	close(file);

	const char *made[] = { "posix.tmp", "posix.script", "posix.dangling", "posix.later",
			       "posix.one", "posix.two", "posix.way", "posix.dir/inner/deep",
			       "posix.dir/beside" };

	for (unsigned i = 0; i < sizeof made / sizeof made[0]; i++)
		unlink(made[i]);
	rmdir("posix.dir/inner");
	rmdir("posix.dir");
}

// With a policy no link is made nor followed, even one inside what it allows,
// and a child cannot signal its parent.
// Only Rabbit has this call, so Linux says what is expected. A policy of Rabbit
// is of the whole boot and stays: this runs last.
void links_under_policy(void)
{
	// Read and write all of `/`, and nothing else.
	static const unsigned char policy[] = { 'R', 'B', 'P', 'L', 4, 3, 1, 1, '/',
						1,   1,	  '/', 0, 0, 0, 0 };
	struct utsname system;
	int status = 0, held = 1;

	if (!uname(&system) && strstr(system.release, "rabbit")) {
		write_file("/posix.tmp", "kept");
		(void)!symlink("/posix.tmp", "/posix.link");
		pid_t child = fork();

		if (child == 0) {
			int good = !syscall(500, policy, sizeof policy);

			good &= !strcmp(read_file("/posix.tmp"), "kept");
			good &= open("/posix.link", O_RDONLY) < 0;
			good &= symlink("/posix.tmp", "/posix.second") < 0 && errno == EACCES;
			// Nor may it signal the one that watches it.
			good &= kill(getppid(), 0) < 0 && errno == EPERM;
			_exit(good ? 0 : 1);
		}
		(void)!waitpid(child, &status, 0);
		held = WIFEXITED(status) && !WEXITSTATUS(status);
		unlink("/posix.link");
		unlink("/posix.tmp");
	}
	say("files under a policy no link=%d\n", held);
}

// What a shell or a server holds open at once: many descriptors and many pipes.
static void many_open(void)
{
	int file = open("posix.tmp", O_RDWR | O_CREAT | O_TRUNC, 0600);
	int pipes[40][2], made = 0, held = 0, status = 0;
	char byte = 0;

	for (int i = 0; i < 40; i++)
		made += !pipe(pipes[i]);
	for (int i = 0; i < made; i++)
		held += write(pipes[i][1], "x", 1) == 1 && read(pipes[i][0], &byte, 1) == 1;
	say("files pipes at once=%d working=%d\n", made, held);
	for (int i = 0; i < made; i++) {
		close(pipes[i][0]);
		close(pipes[i][1]);
	}

	say("files descriptor 200=%d\n", dup2(file, 200) == 200);
	say("files closed on exec 201=%d\n", dup3(file, 201, O_CLOEXEC) == 201);
	pid_t child = fork();

	if (child == 0) {
		// The first is kept across the program, the second is not.
		execve("busybox", (char *[]){ "sh", "-c",
				  "read a <&200 && exit 1; (: <&201) 2>/dev/null && exit 2; exit 0", 0 },
		       (char *[]){ 0 });
		_exit(127);
	}
	(void)!waitpid(child, &status, 0);
	say("files high descriptors across exec=%d\n",
	    WIFEXITED(status) ? WEXITSTATUS(status) : -1);
	close(200);
	close(201);
	close(file);
	unlink("posix.tmp");
}

// A build or an unpacked archive makes files by the hundred.
static void many_files(void)
{
	char name[32];
	int made = 0, right = 0;

	for (int i = 0; i < 500; i++) {
		snprintf(name, sizeof name, "posix.many.%d", i);
		int file = open(name, O_WRONLY | O_CREAT | O_EXCL, 0600);

		if (file < 0)
			continue;
		made += write(file, &i, sizeof i) == sizeof i;
		close(file);
	}
	for (int i = 0; i < 500; i++) {
		int value = -1;

		snprintf(name, sizeof name, "posix.many.%d", i);
		int file = open(name, O_RDONLY);

		right += file >= 0 && read(file, &value, sizeof value) == sizeof value && value == i;
		close(file);
		unlink(name);
	}
	say("files made at once=%d read back=%d\n", made, right);
}

// A server holds a socket for each client.
static void many_sockets(void)
{
	int held[30][2], made = 0;

	for (int i = 0; i < 30; i++) {
		held[i][0] = socket(AF_INET, SOCK_STREAM, 0);
		made += held[i][0] >= 0;
	}
	for (int i = 0; i < 30; i++)
		close(held[i][0]);
	say("files sockets at once=%d\n", made);
}

// A file the program made, mapped private: its bytes, and writes that stay in
// the mapping. `git` reads its configuration this way.
static void mapped_file(void)
{
	static char page[8192];
	int file = open("posix.tmp", O_RDWR | O_CREAT | O_TRUNC, 0600);
	char *whole, *second;

	memset(page, 'a', 4096);
	memset(page + 4096, 'b', 100);
	(void)!write(file, page, 4196);
	whole = mmap(0, 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE, file, 0);
	second = mmap(0, 4096, PROT_READ, MAP_PRIVATE, file, 4096);
	close(file);
	say("files own file mapped=%d from an offset=%d\n", whole != MAP_FAILED,
	    second != MAP_FAILED);
	if (whole != MAP_FAILED && second != MAP_FAILED) {
		say("files mapped bytes=%c%c past the end=%d offset=%c%d\n", whole[0], whole[4096],
		    whole[4196], second[0], second[100]);
		whole[0] = 'z';
		char first = 0;

		file = open("posix.tmp", O_RDONLY);
		(void)!read(file, &first, 1);
		close(file);
		say("files write to a private mapping stays=%c in the file=%c\n", whole[0], first);
		munmap(whole, 8192);
		munmap(second, 4096);
	}
	file = open("posix.tmp", O_WRONLY);
	say("files map write only=%d\n",
	    mmap(0, 4096, PROT_READ, MAP_PRIVATE, file, 0) == MAP_FAILED ? errno : 0);
	close(file);
	unlink("posix.tmp");
}

// The devices every program expects, whatever the archive holds.
static void devices(void)
{
	static const char *const names[] = { "/dev/null", "/dev/zero", "/dev/urandom" };
	char bytes[64];

	for (int which = 0; which < 3; which++) {
		struct stat found = about(names[which]);
		int file = open(names[which], O_RDWR);
		long got, sent;
		int zeros = 1, filled;

		memset(bytes, 7, sizeof bytes);
		sent = write(file, "gone", 4);
		got = read(file, bytes, sizeof bytes);
		filled = got > 0;
		for (int i = 0; i < got; i++)
			zeros &= !bytes[i];
		say("files %s character=%d major=%u minor=%u open=%d write=%ld read=%ld zeros=%d\n",
		    names[which], S_ISCHR(found.st_mode), major(found.st_rdev),
		    minor(found.st_rdev), file >= 0, sent, got, filled && zeros);
		close(file);
		// What a shell does for `> /dev/null`.
		file = open(names[which], O_WRONLY | O_CREAT | O_TRUNC, 0666);
		say("files %s truncating open=%d\n", names[which], file >= 0);
		close(file);
	}
}

static int lock_range(int file, int how, int type, long start, long length)
{
	struct flock wanted = { .l_type = type, .l_whence = SEEK_SET, .l_start = start,
				.l_len = length };

	return fcntl(file, how, &wanted) ? errno : 0;
}

// What another process would be told about a range: 'r', 'w' or '-' for free.
// Asked from a child, since a process never conflicts with itself.
static char held_by_parent(long start, long length)
{
	int status = 0;
	pid_t child = fork();

	if (child == 0) {
		int file = open("posix.tmp", O_RDWR);
		struct flock found = { .l_type = F_WRLCK, .l_whence = SEEK_SET,
				       .l_start = start, .l_len = length };

		if (fcntl(file, F_GETLK, &found))
			_exit(1);
		if (found.l_type == F_UNLCK)
			_exit('-');
		_exit(found.l_pid != getppid() ? 2 : found.l_type == F_WRLCK ? 'w' : 'r');
	}
	(void)!waitpid(child, &status, 0);
	return WIFEXITED(status) ? WEXITSTATUS(status) : '?';
}

// The record locks a database takes.
static void record_locks(void)
{
	int file = open("posix.tmp", O_RDWR | O_CREAT | O_TRUNC, 0600);
	int again, status = 0, ends[2];
	struct timespec pause = { 0, 100000000 };
	char byte = 0;
	pid_t child;

	say("files lock write=%d seen=%c beside=%c\n",
	    lock_range(file, F_SETLK, F_WRLCK, 0, 100), held_by_parent(10, 5),
	    held_by_parent(100, 5));
	say("files unlock the middle=%d left=%c%c%c\n",
	    lock_range(file, F_SETLK, F_UNLCK, 40, 20), held_by_parent(0, 10),
	    held_by_parent(45, 5), held_by_parent(70, 10));
	say("files turned into read=%d seen=%c\n",
	    lock_range(file, F_SETLK, F_RDLCK, 0, 0), held_by_parent(500, 1));

	child = fork();
	if (child == 0) {
		int mine = open("posix.tmp", O_RDWR);
		int shared = lock_range(mine, F_SETLK, F_RDLCK, 0, 10);
		int refused = lock_range(mine, F_SETLK, F_WRLCK, 20, 10);

		_exit(shared == 0 && refused == EAGAIN ? 0 : 1);
	}
	(void)!waitpid(child, &status, 0);
	say("files read shared, write refused=%d\n", WIFEXITED(status) && !WEXITSTATUS(status));

	// Closing any descriptor of the file drops them all.
	again = open("posix.tmp", O_RDONLY);
	close(again);
	say("files after closing another descriptor=%c\n", held_by_parent(0, 0));

	// A child waits until the parent lets go; what it held goes when it ends.
	lock_range(file, F_SETLK, F_WRLCK, 0, 10);
	(void)!pipe(ends);
	child = fork();
	if (child == 0) {
		int mine = open("posix.tmp", O_RDWR);

		(void)!write(ends[1], "x", 1);
		int waited = lock_range(mine, F_SETLKW, F_WRLCK, 0, 10);

		_exit(waited);
	}
	(void)!read(ends[0], &byte, 1);
	nanosleep(&pause, 0);
	say("files child still waiting=%d\n", waitpid(child, &status, WNOHANG) == 0);
	lock_range(file, F_SETLK, F_UNLCK, 0, 10);
	(void)!waitpid(child, &status, 0);
	say("files waited lock=%d and free after its end=%c\n",
	    WIFEXITED(status) ? WEXITSTATUS(status) : -1, held_by_parent(0, 10) );

	again = open("posix.tmp", O_RDONLY);
	say("files write lock on a reader=%d\n", lock_range(again, F_SETLK, F_WRLCK, 0, 1));
	close(again);
	close(ends[0]);
	close(ends[1]);
	close(file);
	unlink("posix.tmp");
}

// `select`, which older programs and `python` use where others use `poll`.
static void selecting(void)
{
	int ends[2], count;
	struct timeval wait = { 0, 30000 };
	struct timespec start, end;
	fd_set reading, writing;
	long elapsed;

	(void)!pipe(ends);
	FD_ZERO(&reading);
	FD_SET(ends[0], &reading);
	clock_gettime(CLOCK_MONOTONIC, &start);
	count = select(ends[0] + 1, &reading, 0, 0, &wait);
	clock_gettime(CLOCK_MONOTONIC, &end);
	elapsed = (end.tv_sec - start.tv_sec) * 1000 + (end.tv_nsec - start.tv_nsec) / 1000000;
	say("files select nothing=%d set=%d waited=%d\n", count, FD_ISSET(ends[0], &reading) != 0,
	    elapsed >= 30 && elapsed < 500);

	FD_ZERO(&writing);
	FD_SET(ends[1], &writing);
	say("files select to write=%d set=%d\n", select(ends[1] + 1, 0, &writing, 0, 0),
	    FD_ISSET(ends[1], &writing) != 0);

	(void)!write(ends[1], "x", 1);
	FD_ZERO(&reading);
	FD_ZERO(&writing);
	FD_SET(ends[0], &reading);
	FD_SET(ends[1], &writing);
	say("files select both=%d\n", select(ends[1] + 1, &reading, &writing, 0, 0));
	say("files select ready read=%d write=%d\n", FD_ISSET(ends[0], &reading) != 0,
	    FD_ISSET(ends[1], &writing) != 0);

	close(ends[1]);
	char byte;
	(void)!read(ends[0], &byte, 1);
	FD_ZERO(&reading);
	FD_SET(ends[0], &reading);
	say("files select at the end=%d\n", select(ends[0] + 1, &reading, 0, 0, 0));
	close(ends[0]);
	FD_ZERO(&reading);
	FD_SET(ends[0], &reading);
	count = select(ends[0] + 1, &reading, 0, 0, 0);
	say("files select closed=%d errno=%d\n", count, count < 0 ? errno : 0);
}

// Two connected local sockets: each reads what the other writes.
static void socket_pairs(void)
{
	int ends[2], status = 0;
	char got[16] = { 0 };
	struct stat found;
	pid_t child;

	signal(SIGPIPE, SIG_IGN);
	say("files socketpair=%d\n", failed(socketpair(AF_UNIX, SOCK_STREAM, 0, ends)));
	child = fork();
	if (child == 0) {
		char byte[4] = { 0 };

		close(ends[0]);
		if (read(ends[1], byte, 4) != 4)
			_exit(1);
		_exit(send(ends[1], "pong", 4, 0) == 4 && !memcmp(byte, "ping", 4) ? 0 : 2);
	}
	close(ends[1]);
	(void)!write(ends[0], "ping", 4);
	say("files pair answer=%ld %.4s\n", (long)recv(ends[0], got, 4, 0), got);
	(void)!waitpid(child, &status, 0);
	say("files pair child=%d\n", WIFEXITED(status) ? WEXITSTATUS(status) : -1);
	memset(&found, 0, sizeof found);
	(void)!fstat(ends[0], &found);
	say("files pair is a socket=%d seek=%d\n", S_ISSOCK(found.st_mode),
	    lseek(ends[0], 0, SEEK_CUR) < 0 ? errno : 0);
	// What a runtime asks of a descriptor before it takes it for a socket.
	struct sockaddr_storage name;
	socklen_t length = sizeof name;
	int named = getsockname(ends[0], (struct sockaddr *)&name, &length);
	say("files pair name=%d family=%d length=%u\n", named, name.ss_family, length);
	length = sizeof name;
	named = getpeername(ends[0], (struct sockaddr *)&name, &length);
	say("files pair peer=%d family=%d length=%u\n", named, name.ss_family, length);
	int type = 0, domain = 0, pending = 1;
	length = sizeof type;
	(void)!getsockopt(ends[0], SOL_SOCKET, SO_TYPE, &type, &length);
	(void)!getsockopt(ends[0], SOL_SOCKET, SO_DOMAIN, &domain, &length);
	(void)!getsockopt(ends[0], SOL_SOCKET, SO_ERROR, &pending, &length);
	say("files pair type=%d domain=%d error=%d\n", type, domain, pending);
	say("files pair at the end=%ld\n", (long)read(ends[0], got, 4));
	say("files pair write to nobody=%d\n", failed(write(ends[0], "x", 1)));
	close(ends[0]);
	say("files pair of the internet=%d\n", failed(socketpair(AF_INET, SOCK_STREAM, 0, ends)));
	signal(SIGPIPE, SIG_DFL);
}

static int watch(int set, int operation, int file, uint32_t events, uint64_t data)
{
	struct epoll_event event = { .events = events, .data.u64 = data };

	return epoll_ctl(set, operation, file, &event) ? errno : 0;
}

// How a server waits for many at once.
static void waiting_on_many(void)
{
	int set = epoll_create1(EPOLL_CLOEXEC);
	int ends[2], other[2], file;
	struct epoll_event got[4];
	int count;
	char byte;

	(void)!pipe(ends);
	(void)!pipe(other);
	say("files epoll add=%d twice=%d\n", watch(set, EPOLL_CTL_ADD, ends[0], EPOLLIN, 7),
	    watch(set, EPOLL_CTL_ADD, ends[0], EPOLLIN, 7));
	watch(set, EPOLL_CTL_ADD, other[0], EPOLLIN, 9);
	say("files epoll nothing=%d\n", epoll_wait(set, got, 4, 20));
	(void)!write(ends[1], "x", 1);
	count = epoll_wait(set, got, 4, -1);
	say("files epoll one=%d events=%x data=%llu again=%d\n", count, got[0].events,
	    (unsigned long long)got[0].data.u64, epoll_wait(set, got, 4, 0));

	say("files epoll once=%d\n", watch(set, EPOLL_CTL_MOD, ends[0], EPOLLIN | EPOLLONESHOT, 8));
	count = epoll_wait(set, got, 4, 0);
	say("files epoll oneshot first=%d second=%d\n", count, epoll_wait(set, got, 4, 0));
	(void)!read(ends[0], &byte, 1);

	close(other[1]);
	count = epoll_wait(set, got, 4, -1);
	say("files epoll hang up=%d events=%x data=%llu\n", count, got[0].events,
	    (unsigned long long)got[0].data.u64);
	// A file closed by everyone leaves the set.
	close(other[0]);
	say("files epoll after the close=%d\n", epoll_wait(set, got, 4, 0));
	say("files epoll remove=%d again=%d\n", watch(set, EPOLL_CTL_DEL, ends[0], 0, 0),
	    watch(set, EPOLL_CTL_DEL, ends[0], 0, 0));
	file = open("posix.tmp", O_RDWR | O_CREAT, 0600);
	say("files epoll of a file=%d of itself=%d maxevents=%d\n",
	    watch(set, EPOLL_CTL_ADD, file, EPOLLIN, 1), watch(set, EPOLL_CTL_ADD, set, EPOLLIN, 1),
	    failed(epoll_wait(set, got, 0, 0)));
	close(file);
	unlink("posix.tmp");
	close(ends[0]);
	close(ends[1]);
	close(set);
}

// Memory mapped with MAP_SHARED is one memory for a parent and its child,
// touched before the fork or not, and a futex in it wakes across the two.
static void shared_memory(void)
{
	size_t size = 4 * 4096;
	int *shared = mmap(NULL, size, PROT_READ | PROT_WRITE,
			   MAP_SHARED | MAP_ANONYMOUS, -1, 0);
	int *own = mmap(NULL, 4096, PROT_READ | PROT_WRITE,
			MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (shared == MAP_FAILED || own == MAP_FAILED)
		return;
	shared[0] = 1;
	own[0] = 1;
	fflush(stdout);
	pid_t child = fork();
	if (child == 0) {
		int seen = shared[0];
		shared[1024] = 2; // a page nobody touched before the fork
		own[0] = 2;
		mprotect(shared, size, PROT_READ);
		mprotect(shared, size, PROT_READ | PROT_WRITE);
		madvise(shared, size, MADV_DONTNEED);
		shared[1] = seen + 2;
		__atomic_store_n(&shared[2], 1, __ATOMIC_SEQ_CST);
		syscall(SYS_futex, &shared[2], FUTEX_WAKE, 1, NULL, NULL, 0);
		while (!__atomic_load_n(&shared[3], __ATOMIC_SEQ_CST))
			syscall(SYS_futex, &shared[3], FUTEX_WAIT, 0, NULL, NULL, 0);
		_exit(shared[2048]);
	}
	while (!__atomic_load_n(&shared[2], __ATOMIC_SEQ_CST))
		syscall(SYS_futex, &shared[2], FUTEX_WAIT, 0, NULL, NULL, 0);
	say("files shared child wrote=%d untouched=%d private=%d\n", shared[1],
	    shared[1024], own[0]);
	shared[2048] = 7;
	__atomic_store_n(&shared[3], 1, __ATOMIC_SEQ_CST);
	syscall(SYS_futex, &shared[3], FUTEX_WAKE, 1, NULL, NULL, 0);
	int status = 0;
	waitpid(child, &status, 0);
	say("files shared parent wrote=%d kept after exit=%d\n",
	    WEXITSTATUS(status), shared[1024]);
	munmap(shared, size);
	munmap(own, 4096);
}

// A shared mapping of a file is the file: what one writes the other reads, and
// a mapping of a file opened for reading is never made writable.
static void shared_file(void)
{
	char seen[8] = { 0 };
	int file = open("posix.map", O_RDWR | O_CREAT | O_TRUNC, 0644);
	if (file < 0 || ftruncate(file, 8192))
		return;
	char *map = mmap(NULL, 8192, PROT_READ | PROT_WRITE, MAP_SHARED, file, 0);
	if (map == MAP_FAILED) {
		say("files mapped file failed=%d\n", errno);
		return;
	}
	strcpy(map + 4096, "through");
	(void)!pread(file, seen, 7, 4096);
	say("files mapped file read=%s\n", seen);
	(void)!pwrite(file, "written", 7, 0);
	say("files mapped file seen=%.7s msync=%d\n", map,
	    failed(msync(map, 8192, MS_SYNC)));
	fflush(stdout);
	pid_t child = fork();
	if (child == 0) {
		strcpy(map, "child");
		_exit(0);
	}
	waitpid(child, NULL, 0);
	memset(seen, 0, sizeof seen);
	(void)!pread(file, seen, 5, 0);
	say("files mapped file child=%s parent=%.5s\n", seen, map);
	int reading = open("posix.map", O_RDONLY);
	char *writable = mmap(NULL, 4096, PROT_WRITE, MAP_SHARED, reading, 0);
	int refused = writable == MAP_FAILED ? errno : 0;
	char *view = mmap(NULL, 4096, PROT_READ, MAP_SHARED, reading, 0);
	int raised = view == MAP_FAILED ?
			     -1 :
			     failed(mprotect(view, 4096, PROT_READ | PROT_WRITE));
	say("files mapped file read only map=%d raise=%d sees=%.5s\n", refused, raised,
	    view == MAP_FAILED ? "" : view);
	// The mapping outlives the descriptors and the name.
	close(reading);
	close(file);
	unlink("posix.map");
	strcpy(map, "after");
	say("files mapped file after=%s\n", map);
	// A file that is still mapped keeps its inode: the next one gets another.
	struct stat gone, next;
	int one = open("posix.ino", O_RDWR | O_CREAT | O_EXCL, 0600);
	if (one >= 0 && !ftruncate(one, 4096) && !fstat(one, &gone)) {
		char *held = mmap(NULL, 4096, PROT_READ, MAP_SHARED, one, 0);
		close(one);
		unlink("posix.ino");
		int two = open("posix.ino", O_RDWR | O_CREAT | O_EXCL, 0600);
		(void)!fstat(two, &next);
		say("files mapped inode reused=%d\n", gone.st_ino == next.st_ino);
		close(two);
		unlink("posix.ino");
		if (held != MAP_FAILED)
			munmap(held, 4096);
	}
	munmap(map, 8192);
	if (view != MAP_FAILED)
		munmap(view, 4096);
}

// A hard link is another name of the same file, and /dev/shm is a directory.
static void hard_links(void)
{
	struct stat first, second;
	char seen[8] = { 0 };
	int file = open("posix.one", O_RDWR | O_CREAT | O_TRUNC, 0644);
	if (file < 0 || write(file, "body", 4) != 4)
		return;
	int made = failed(link("posix.one", "posix.two"));
	(void)!stat("posix.one", &first);
	(void)!stat("posix.two", &second);
	say("files link=%d same=%d names=%d\n", made, first.st_ino == second.st_ino,
	    (int)second.st_nlink);
	say("files link over=%d missing=%d of a directory=%d\n",
	    failed(link("posix.one", "posix.two")), failed(link("posix.none", "posix.three")),
	    failed(link(".", "posix.three")));
	int same = failed(rename("posix.one", "posix.two"));
	say("files link rename onto itself=%d still=%d\n", same, !access("posix.one", F_OK));
	unlink("posix.one");
	int other = open("posix.two", O_RDONLY);
	(void)!read(other, seen, 4);
	(void)!fstat(file, &first);
	say("files link left=%s names=%d\n", seen, (int)first.st_nlink);
	close(other);
	unlink("posix.two");
	(void)!fstat(file, &first);
	say("files link gone names=%d\n", (int)first.st_nlink);
	close(file);
	(void)!stat("/dev/shm", &first);
	int shared = open("/dev/shm/posix.shm", O_RDWR | O_CREAT | O_EXCL, 0600);
	say("files shm directory=%d create=%d\n", S_ISDIR(first.st_mode), shared >= 0);
	close(shared);
	unlink("/dev/shm/posix.shm");
}

// The flags of `fcntl` set the other way, as Python does for every socket.
static void ioctl_flags(void)
{
	int ends[2], on = 1, off = 0;
	char byte;
	if (pipe(ends))
		return;
	say("files ioctl nonblock=%d flag=%d\n", failed(ioctl(ends[0], FIONBIO, &on)),
	    !!(fcntl(ends[0], F_GETFL) & O_NONBLOCK));
	say("files ioctl empty read=%d\n", failed(read(ends[0], &byte, 1)));
	int cleared = failed(ioctl(ends[0], FIONBIO, &off));
	say("files ioctl block=%d flag=%d\n", cleared,
	    !!(fcntl(ends[0], F_GETFL) & O_NONBLOCK));
	int set = failed(ioctl(ends[0], FIOCLEX));
	say("files ioctl cloexec=%d flag=%d\n", set, fcntl(ends[0], F_GETFD));
	int unset = failed(ioctl(ends[0], FIONCLEX));
	say("files ioctl nocloexec=%d flag=%d\n", unset, fcntl(ends[0], F_GETFD));
	close(ends[0]);
	close(ends[1]);
}

// A copy from a file to a file and to a pipe, without the bytes passing through.
static void copied_by_the_kernel(void)
{
	char seen[16] = { 0 };
	int ends[2];
	off_t offset = 2;
	int from = open("posix.from", O_RDWR | O_CREAT | O_TRUNC, 0644);
	int to = open("posix.to", O_RDWR | O_CREAT | O_TRUNC, 0644);
	if (from < 0 || to < 0 || pipe(ends) || write(from, "0123456789", 10) != 10)
		return;
	long sent = sendfile(to, from, &offset, 5);
	say("files sendfile=%ld offset=%ld position=%ld\n", sent, (long)offset,
	    (long)lseek(from, 0, SEEK_CUR));
	lseek(from, 6, SEEK_SET);
	sent = sendfile(ends[1], from, NULL, 100);
	say("files sendfile to a pipe=%ld position=%ld\n", sent,
	    (long)lseek(from, 0, SEEK_CUR));
	(void)!read(ends[0], seen, 4);
	(void)!pread(to, seen + 4, 5, 0);
	say("files sendfile bytes=%s\n", seen);
	say("files sendfile at the end=%ld from a pipe=%d\n",
	    (long)sendfile(to, from, NULL, 4), failed(sendfile(to, ends[0], NULL, 1)));
	close(ends[0]);
	close(ends[1]);
	close(from);
	close(to);
	unlink("posix.from");
	unlink("posix.to");
}

static socklen_t local_name(struct sockaddr_un *name, const char *text, int abstract)
{
	memset(name, 0, sizeof *name);
	name->sun_family = AF_UNIX;
	memcpy(name->sun_path + abstract, text, strlen(text));
	return offsetof(struct sockaddr_un, sun_path) + abstract + strlen(text) +
	       !abstract;
}

// A server and its client that meet by name, in a directory or in no directory.
static void meet_by_name(const char *what, const char *text, int abstract)
{
	struct sockaddr_un name;
	socklen_t length = local_name(&name, text, abstract);
	struct sockaddr *at = (struct sockaddr *)&name;
	struct pollfd watched;
	char seen[8] = { 0 };
	int server = socket(AF_UNIX, SOCK_STREAM, 0);
	int early = socket(AF_UNIX, SOCK_STREAM, 0);
	int none = failed(connect(early, at, length));
	int bound = failed(bind(server, at, length));
	int listening = failed(listen(server, 1));
	int twice = failed(bind(early, at, length));
	say("files local %s nobody=%d bind=%d listen=%d taken=%d\n", what, none, bound,
	    listening, twice);
	struct sockaddr_un given;
	socklen_t size = sizeof given;
	memset(&given, 0, sizeof given);
	int named = failed(getsockname(server, (struct sockaddr *)&given, &size));
	// A path is given back as it was bound, which was from here.
	if (abstract)
		say("files local %s name=%d same=%d\n", what, named,
		    size == length && !memcmp(&given, &name, length));
	watched = (struct pollfd){ .fd = server, .events = POLLIN };
	int idle = poll(&watched, 1, 0);
	fflush(stdout);
	pid_t child = fork();
	if (child == 0) {
		int client = socket(AF_UNIX, SOCK_STREAM, 0);
		if (connect(client, at, length) || write(client, "ping", 4) != 4 ||
		    read(client, seen, 4) != 4)
			_exit(1);
		_exit(strcmp(seen, "pong") ? 2 : 0);
	}
	int ready = poll(&watched, 1, 5000);
	int accepted = accept(server, NULL, NULL);
	(void)!read(accepted, seen, 4);
	(void)!write(accepted, "pong", 4);
	int status = 0;
	waitpid(child, &status, 0);
	say("files local %s idle=%d ready=%d got=%s child=%d end=%ld\n", what, idle, ready,
	    seen, WEXITSTATUS(status), (long)read(accepted, seen, 4));
	close(accepted);
	close(server);
	close(early);
}

static void local_sockets(void)
{
	struct stat found;
	unlink("posix.sock");
	meet_by_name("path", "posix.sock", 0);
	struct statfs room;
	int asked = failed(statfs("/dev/shm", &room));
	say("files statfs=%d block=%d room=%d missing=%d\n", asked,
	    (int)room.f_bsize, room.f_bavail > 16, failed(statfs("posix.none", &room)));
	say("files local node is a socket=%d\n",
	    !stat("posix.sock", &found) && S_ISSOCK(found.st_mode));
	struct sockaddr_un name;
	socklen_t length = local_name(&name, "posix.sock", 0);
	int client = socket(AF_UNIX, SOCK_STREAM, 0);
	int closed = failed(connect(client, (struct sockaddr *)&name, length));
	unlink("posix.sock");
	say("files local after close=%d unlinked=%d\n", closed,
	    failed(connect(client, (struct sockaddr *)&name, length)));
	close(client);
	// The abstract names of Linux are shared with the whole machine.
	char text[32];
	snprintf(text, sizeof text, "rabbit-%d", (int)getpid());
	meet_by_name("abstract", text, 1);
}

static long send_with(int to, const char *text, const int *files, int count)
{
	char control[CMSG_SPACE(4 * sizeof(int))] = { 0 };
	struct iovec part = { .iov_base = (char *)text, .iov_len = strlen(text) };
	struct msghdr message = { .msg_iov = &part, .msg_iovlen = 1 };
	if (count) {
		message.msg_control = control;
		message.msg_controllen = CMSG_SPACE(count * sizeof(int));
		struct cmsghdr *header = CMSG_FIRSTHDR(&message);
		header->cmsg_level = SOL_SOCKET;
		header->cmsg_type = SCM_RIGHTS;
		header->cmsg_len = CMSG_LEN(count * sizeof(int));
		memcpy(CMSG_DATA(header), files, count * sizeof(int));
	}
	return sendmsg(to, &message, 0);
}

// Returns the bytes, and leaves the files that came in `files`.
static long receive_with(int from, char *seen, int size, int *files, int room,
			 int *count, int *cut)
{
	char control[CMSG_SPACE(4 * sizeof(int))] = { 0 };
	struct iovec part = { .iov_base = seen, .iov_len = size };
	struct msghdr message = { .msg_iov = &part, .msg_iovlen = 1 };
	message.msg_control = control;
	message.msg_controllen = CMSG_LEN(room * sizeof(int));
	long got = recvmsg(from, &message, 0);
	struct cmsghdr *header = CMSG_FIRSTHDR(&message);
	*count = header ? (header->cmsg_len - CMSG_LEN(0)) / sizeof(int) : 0;
	if (header)
		memcpy(files, CMSG_DATA(header), *count * sizeof(int));
	*cut = !!(message.msg_flags & MSG_CTRUNC);
	return got;
}

// Descriptors sent from a process to another over a socket.
static void passed_files(void)
{
	int ends[2], inner[2], count, cut, status = 0;
	int files[4];
	char seen[32] = { 0 };
	if (socketpair(AF_UNIX, SOCK_STREAM, 0, ends))
		return;
	fflush(stdout);
	pid_t child = fork();
	if (child == 0) {
		// A pipe the parent never had: it can only come by the socket.
		if (pipe(inner))
			_exit(1);
		(void)!write(ends[1], "ab", 2);
		if (send_with(ends[1], "cd", inner, 2) != 2)
			_exit(2);
		(void)!write(ends[1], "ef", 2);
		close(inner[0]);
		close(inner[1]);
		if (send_with(ends[1], "gh", &ends[1], 1) != 2)
			_exit(3);
		_exit(0);
	}
	waitpid(child, &status, 0);
	// Plain bytes, then the ones with files, and no further.
	long got = receive_with(ends[0], seen, 16, files, 4, &count, &cut);
	say("files passed child=%d got=%ld %s files=%d cut=%d\n", WEXITSTATUS(status),
	    got, seen, count, cut);
	if (count == 2) {
		char back[4] = { 0 };
		(void)!write(files[1], "own", 3);
		(void)!read(files[0], back, 3);
		close(files[1]);
		say("files passed through=%s end=%ld\n", back,
		    (long)read(files[0], back, 3));
		close(files[0]);
	}
	// No room for the file of the last message: it is closed and said.
	memset(seen, 0, sizeof seen);
	got = receive_with(ends[0], seen, 16, files, 0, &count, &cut);
	say("files passed no room got=%ld %s files=%d cut=%d\n", got, seen, count, cut);
	// Nothing left, and the reference it held is gone: the end is seen.
	close(ends[1]);
	say("files passed after=%ld\n", (long)read(ends[0], seen, 4));
	close(ends[0]);
}

// A grandchild can be ended by who started its parent, as a pool of Python does
// with the processes its fork server made for it.
static void grandchild(void)
{
	int ends[2], status = 0;
	pid_t inner = 0;
	if (pipe(ends))
		return;
	fflush(stdout);
	pid_t child = fork();
	if (child == 0) {
		pid_t made = fork();
		if (made == 0) {
			pause();
			_exit(1);
		}
		(void)!write(ends[1], &made, sizeof made);
		int how = 0;
		waitpid(made, &how, 0);
		_exit(WIFSIGNALED(how) ? WTERMSIG(how) : 0);
	}
	(void)!read(ends[0], &inner, sizeof inner);
	// Time for it to be inside `pause`, which is what the signal ends.
	usleep(100000);
	int sent = failed(kill(inner, SIGTERM));
	waitpid(child, &status, 0);
	say("files grandchild kill=%d ended by=%d\n", sent, WEXITSTATUS(status));
	close(ends[0]);
	close(ends[1]);
}

static void woken(int signal)
{
	(void)signal;
}

// `pause` returns once a handler has run.
static void paused(void)
{
	struct sigaction action = { .sa_handler = woken }, before;
	sigaction(SIGALRM, &action, &before);
	ualarm(100000, 0);
	say("files pause interrupted=%d\n", failed(pause()));
	sigaction(SIGALRM, &before, NULL);
}

// A file of some megabytes, written in pieces and lengthened.
static void large_file(void)
{
	static char piece[65536];
	const long pieces = 128; // 8 MiB
	int file = open("posix.large", O_RDWR | O_CREAT | O_TRUNC, 0644);
	if (file < 0)
		return;
	long written = 0;
	for (long at = 0; at < pieces; at++) {
		memset(piece, 'a' + at % 26, sizeof piece);
		written += write(file, piece, sizeof piece);
	}
	char first = 0, last = 0;
	(void)!pread(file, &first, 1, 0);
	(void)!pread(file, &last, 1, written - 1);
	say("files large written=%ld first=%c last=%c\n", written, first, last);
	int longer = failed(ftruncate(file, 16 << 20));
	char added = 1;
	(void)!pread(file, &added, 1, (16 << 20) - 1);
	say("files large lengthened=%d length=%ld added=%d\n", longer, length_of(file),
	    added);
	close(file);
	unlink("posix.large");
}

static int read_all(const char *path, char *into, int size)
{
	int file = open(path, O_RDONLY);
	int got = file < 0 ? 0 : read(file, into, size - 1);
	close(file);
	into[got < 0 ? 0 : got] = 0;
	return got;
}

// What `top` reads: the time of the machine and of the process, which grows
// with work and not with sleep.
static void times_of_processors(void)
{
	char text[1024];
	unsigned long long before[4] = { 0 }, after[4] = { 0 };
	unsigned long own[2] = { 0 }, later[2] = { 0 };
	double up = 0, then = 0;
	const char *stat_line =
		"%*d %*s %*c %*d %*d %*d %*d %*d %*u %*u %*u %*u %*u %lu %lu";

	read_all("/proc/stat", text, sizeof text);
	int fields = sscanf(text, "cpu %llu %llu %llu %llu", &before[0], &before[1],
			    &before[2], &before[3]);
	read_all("/proc/self/stat", text, sizeof text);
	sscanf(text, stat_line, &own[0], &own[1]);
	read_all("/proc/uptime", text, sizeof text);
	sscanf(text, "%lf", &up);
	struct timespec start, now;
	clock_gettime(CLOCK_MONOTONIC, &start);
	do
		clock_gettime(CLOCK_MONOTONIC, &now);
	while ((now.tv_sec - start.tv_sec) * 1000 +
		       (now.tv_nsec - start.tv_nsec) / 1000000 <
	       400);
	read_all("/proc/stat", text, sizeof text);
	sscanf(text, "cpu %llu %llu %llu %llu", &after[0], &after[1], &after[2],
	       &after[3]);
	read_all("/proc/self/stat", text, sizeof text);
	sscanf(text, stat_line, &later[0], &later[1]);
	read_all("/proc/uptime", text, sizeof text);
	sscanf(text, "%lf", &then);
	say("files cpu fields=%d worked=%d own=%d uptime=%d\n", fields,
	    after[0] + after[2] - before[0] - before[2] >= 5,
	    later[0] + later[1] - own[0] - own[1] >= 5, then - up >= 0.3);
	usleep(300000);
	read_all("/proc/self/stat", text, sizeof text);
	unsigned long slept[2] = { 0 };
	sscanf(text, stat_line, &slept[0], &slept[1]);
	read_all("/proc/stat", text, sizeof text);
	sscanf(text, "cpu %llu %llu %llu %llu", &before[0], &before[1], &before[2],
	       &before[3]);
	say("files cpu asleep=%d idle grew=%d\n",
	    slept[0] + slept[1] - later[0] - later[1] <= 5, before[3] > after[3]);
}

// A process that works gets the processor while its parent only waits.
static void works_while_others_wait(void)
{
	int status = 0;
	fflush(stdout);
	pid_t child = fork();
	if (child == 0) {
		char text[1024];
		unsigned long user = 0, kernel = 0;
		struct timespec start, now;
		clock_gettime(CLOCK_MONOTONIC, &start);
		do
			clock_gettime(CLOCK_MONOTONIC, &now);
		while ((now.tv_sec - start.tv_sec) * 1000 +
			       (now.tv_nsec - start.tv_nsec) / 1000000 <
		       500);
		read_all("/proc/self/stat", text, sizeof text);
		sscanf(text,
		       "%*d %*s %*c %*d %*d %*d %*d %*d %*u %*u %*u %*u %*u %lu %lu",
		       &user, &kernel);
		// Hundredths of a second out of the 50 it ran for.
		_exit(user + kernel >= 35);
	}
	waitpid(child, &status, 0);
	say("files cpu given to the one that works=%d\n", WEXITSTATUS(status));
}

// A child is stopped, stays where it was, and goes on: what a shell does with
// `Ctrl+Z`, `fg` and `bg`.
static void job_control(void)
{
	volatile long *turns = mmap(NULL, 4096, PROT_READ | PROT_WRITE,
				    MAP_SHARED | MAP_ANONYMOUS, -1, 0);
	int status = 0;
	if (turns == MAP_FAILED)
		return;
	fflush(stdout);
	pid_t child = fork();
	if (child == 0) {
		for (;;) {
			(*turns)++;
			usleep(1000);
		}
	}
	while (!*turns)
		usleep(1000);
	int sent = failed(kill(child, SIGSTOP));
	pid_t told = waitpid(child, &status, WUNTRACED);
	say("files job stop=%d told=%d stopped=%d by=%d\n", sent, told == child,
	    WIFSTOPPED(status), WIFSTOPPED(status) ? WSTOPSIG(status) : 0);
	usleep(20000);
	long before = *turns;
	usleep(100000);
	say("files job stands still=%d once told=%d\n", *turns == before,
	    (int)waitpid(child, &status, WUNTRACED | WNOHANG));
	sent = failed(kill(child, SIGCONT));
	told = waitpid(child, &status, WCONTINUED);
	usleep(100000);
	say("files job continue=%d told=%d continued=%d moves=%d\n", sent,
	    told == child, WIFCONTINUED(status), *turns > before);
	// The same through the signal a terminal sends, and ended while stopped.
	kill(child, SIGTSTP);
	waitpid(child, &status, WUNTRACED);
	int by = WIFSTOPPED(status) ? WSTOPSIG(status) : 0;
	kill(child, SIGKILL);
	waitpid(child, &status, 0);
	say("files job tstp=%d killed while stopped=%d\n", by,
	    WIFSIGNALED(status) ? WTERMSIG(status) : 0);
	munmap((void *)turns, 4096);
}

// `nice` is kept, inherited and shown, and one who gives way does not get far
// more of the processor than one who does not. The bound is wide because on
// Linux each of the two has a processor of its own, on a machine others share.
// Their counters are far enough apart not to share a line of the cache.
#define APART 64
static void priorities(void)
{
	volatile long *turns = mmap(NULL, 4096, PROT_READ | PROT_WRITE,
				    MAP_SHARED | MAP_ANONYMOUS, -1, 0);
	if (turns == MAP_FAILED)
		return;
	errno = 0;
	int before = getpriority(PRIO_PROCESS, 0);
	say("files nice before=%d errno=%d\n", before, errno);
	fflush(stdout);
	pid_t niced = fork();
	if (niced == 0) {
		int set = failed(setpriority(PRIO_PROCESS, 0, 25));
		int now = getpriority(PRIO_PROCESS, 0);
		pid_t child = fork();
		if (child == 0)
			_exit(getpriority(PRIO_PROCESS, 0));
		int status = 0;
		waitpid(child, &status, 0);
		say("files nice set=%d now=%d inherited=%d\n", set, now,
		    WEXITSTATUS(status));
		fflush(stdout);
		for (;;)
			turns[0]++;
	}
	pid_t plain = fork();
	if (plain == 0) {
		for (;;)
			turns[APART]++;
	}
	usleep(500000);
	long low = turns[0], high = turns[APART];
	int seen = getpriority(PRIO_PROCESS, niced);
	kill(niced, SIGKILL);
	kill(plain, SIGKILL);
	waitpid(niced, NULL, 0);
	waitpid(plain, NULL, 0);
	errno = 0;
	int gone = getpriority(PRIO_PROCESS, niced) == -1 ? errno : 0;
	say("files nice seen=%d gives way=%d gone=%d\n", seen, high * 3 >= low,
	    gone);
	munmap((void *)turns, 4096);
}

// Messages that keep their ends, by name and between the two of a pair.
static void datagrams(void)
{
	struct sockaddr_un server, client, from;
	socklen_t size;
	char seen[16] = { 0 };
	int ends[2];
	unlink("posix.dgram");
	socklen_t at = local_name(&server, "posix.dgram", 0);
	int one = socket(AF_UNIX, SOCK_DGRAM, 0);
	int other = socket(AF_UNIX, SOCK_DGRAM, 0);
	int unsent = failed(sendto(other, "x", 1, 0, (struct sockaddr *)&server, at));
	int bound = failed(bind(one, (struct sockaddr *)&server, at));
	say("files datagram nobody=%d bind=%d unconnected=%d\n", unsent, bound,
	    failed(send(other, "x", 1, 0)));
	char text[32];
	snprintf(text, sizeof text, "rabbit-d-%d", (int)getpid());
	socklen_t mine = local_name(&client, text, 1);
	(void)!bind(other, (struct sockaddr *)&client, mine);
	long first = sendto(other, "first", 5, 0, (struct sockaddr *)&server, at);
	(void)!connect(other, (struct sockaddr *)&server, at);
	long second = send(other, "second", 6, 0);
	size = sizeof from;
	long got = recvfrom(one, seen, 3, MSG_TRUNC, (struct sockaddr *)&from, &size);
	say("files datagram sent=%ld %ld cut=%ld %.3s from=%d\n", first, second, got, seen,
	    size == mine && !memcmp(&from, &client, mine));
	memset(seen, 0, sizeof seen);
	got = recv(one, seen, sizeof seen, 0);
	int empty = failed(recv(one, seen, sizeof seen, MSG_DONTWAIT));
	say("files datagram next=%ld %s empty=%d\n", got, seen, empty);
	close(one);
	close(other);
	unlink("posix.dgram");
	if (socketpair(AF_UNIX, SOCK_DGRAM, 0, ends))
		return;
	(void)!write(ends[0], "ab", 2);
	(void)!write(ends[0], "cde", 3);
	memset(seen, 0, sizeof seen);
	long a = read(ends[1], seen, sizeof seen);
	long b = read(ends[1], seen, sizeof seen);
	close(ends[1]);
	say("files datagram pair=%ld %ld closed=%d\n", a, b,
	    failed(send(ends[0], "x", 1, 0)));
	close(ends[0]);
}

// Nothing printed holds a pid: they differ between the two systems.
static void process_groups(void)
{
	int ready[2], go[2], status = 0;
	char byte = 0;
	if (pipe(ready) || pipe(go))
		return;
	pid_t mine = getpgrp();
	fflush(stdout);
	pid_t child = fork();
	if (child == 0) {
		int inherited_group = getpgrp() == mine;
		int moved = !setpgid(0, 0) && getpgrp() == getpid();
		int again = setsid() == -1 ? errno : 0;
		// A grandchild leads no group, so it can start a session.
		pid_t inner = fork();
		if (inner == 0)
			_exit(setsid() == getpid() && getsid(0) == getpid() &&
			      getpgrp() == getpid());
		int session = 0;
		waitpid(inner, &session, 0);
		say("files groups inherited=%d own=%d setsid of a leader=%d session=%d\n",
		    inherited_group, moved, again, WEXITSTATUS(session));
		fflush(stdout);
		(void)!write(ready[1], &byte, 1);
		(void)!read(go[0], &byte, 1);
		_exit(3);
	}
	(void)!read(ready[0], &byte, 1);
	int seen = getpgid(child) == child;
	int none = waitpid(0, &status, WNOHANG) == -1 ? errno : 0;
	pid_t still = waitpid(-child, &status, WNOHANG);
	int sent = kill(-child, SIGKILL);
	pid_t got = waitpid(-child, &status, 0);
	say("files groups seen=%d of its own group=%d running=%d kill=%d reaped=%d signal=%d\n",
	    seen, none, (int)still, sent, got == child,
	    WIFSIGNALED(status) ? WTERMSIG(status) : 0);
	int gone = kill(-child, 0) == -1 ? errno : 0;
	int unknown = getpgid(999999) == -1 ? errno : 0;
	int negative = setpgid(0, -1) == -1 ? errno : 0;
	say("files groups gone=%d unknown=%d negative=%d\n", gone, unknown, negative);
	close(ready[0]);
	close(ready[1]);
	close(go[0]);
	close(go[1]);
}

#define RACERS 4
#define ROUNDS 300

// Several processes ask for the same new name at once: one of them gets it.
static void one_winner(void)
{
	static const char *const what[] = { "open", "mkdir", "symlink", "link" };
	volatile int *shared = mmap(NULL, 4096, PROT_READ | PROT_WRITE,
				    MAP_SHARED | MAP_ANONYMOUS, -1, 0);
	if (shared == MAP_FAILED)
		return;
	close(open("race.from", O_WRONLY | O_CREAT, 0600));
	for (int kind = 0; kind < 4; kind++) {
		volatile int *round = &shared[0], *arrived = &shared[1];
		volatile int *won = &shared[2], *odd = &shared[3];
		pid_t racers[RACERS];
		int lost = 0;
		*round = *arrived = *won = *odd = 0;
		fflush(stdout);
		for (int i = 0; i < RACERS; i++) {
			racers[i] = fork();
			if (racers[i])
				continue;
			for (int turn = 1; turn <= ROUNDS; turn++) {
				while (__atomic_load_n(round, __ATOMIC_SEQ_CST) < turn)
					sched_yield();
				int made;
				if (kind == 0)
					made = open("race.new", O_WRONLY | O_CREAT | O_EXCL, 0600);
				else if (kind == 1)
					made = mkdir("race.new", 0700);
				else if (kind == 2)
					made = symlink("race.from", "race.new");
				else
					made = link("race.from", "race.new");
				if (made >= 0)
					__atomic_add_fetch(won, 1, __ATOMIC_SEQ_CST);
				else if (errno != EEXIST)
					__atomic_add_fetch(odd, 1, __ATOMIC_SEQ_CST);
				if (kind == 0 && made >= 0)
					close(made);
				__atomic_add_fetch(arrived, 1, __ATOMIC_SEQ_CST);
			}
			_exit(0);
		}
		for (int turn = 1; turn <= ROUNDS; turn++) {
			*arrived = *won = 0;
			__atomic_store_n(round, turn, __ATOMIC_SEQ_CST);
			while (__atomic_load_n(arrived, __ATOMIC_SEQ_CST) < RACERS)
				sched_yield();
			lost += *won != 1;
			if (kind == 1)
				rmdir("race.new");
			else
				unlink("race.new");
		}
		for (int i = 0; i < RACERS; i++)
			waitpid(racers[i], NULL, 0);
		say("files race %s rounds without one winner=%d other errors=%d\n",
		    what[kind], lost, *odd);
	}
	unlink("race.from");
	munmap((void *)shared, 4096);
}

// A name is opened while its file goes and another is made: the descriptor is
// of the file that had the name, or of none.
static void right_file(void)
{
	int wrong = 0;
	fflush(stdout);
	pid_t child = fork();
	if (child == 0) {
		for (;;) {
			write_file("race.a", "a");
			unlink("race.a");
			write_file("race.b", "b");
			unlink("race.b");
		}
	}
	for (int i = 0; i < 20000; i++) {
		char seen = 0;
		int file = open("race.a", O_RDONLY);
		if (file < 0)
			continue;
		sched_yield();
		if (read(file, &seen, 1) == 1)
			wrong += seen != 'a';
		close(file);
	}
	kill(child, SIGKILL);
	waitpid(child, NULL, 0);
	unlink("race.a");
	unlink("race.b");
	say("files race reads of another file=%d\n", wrong);
}

// What waits on a listening socket, and files that are only on their way to
// each other, go when nothing can reach them.
static void nothing_left_behind(void)
{
	struct sockaddr_un first, second;
	char text[32];
	snprintf(text, sizeof text, "rabbit-l-%d", (int)getpid());
	socklen_t first_length = local_name(&first, text, 1);
	snprintf(text, sizeof text, "rabbit-m-%d", (int)getpid());
	socklen_t second_length = local_name(&second, text, 1);
	int other = socket(AF_UNIX, SOCK_STREAM, 0);
	(void)!bind(other, (struct sockaddr *)&second, second_length);
	(void)!listen(other, 1);
	int refused = 0, made = 0;
	for (int i = 0; i < 40; i++) {
		int listener = socket(AF_UNIX, SOCK_STREAM, 0);
		int client = socket(AF_UNIX, SOCK_STREAM, 0);
		(void)!bind(listener, (struct sockaddr *)&first, first_length);
		(void)!listen(listener, 1);
		made += !connect(client, (struct sockaddr *)&first, first_length);
		refused += connect(listener, (struct sockaddr *)&second, second_length) &&
			   errno == EINVAL;
		close(listener);
		close(client);
	}
	close(other);
	say("files local connects=%d of a listener refused=%d\n", made, refused);
	// Each end of a pair sent into its own queue, then the pair crossed.
	int alone = 0, crossed = 0;
	for (int i = 0; i < 40; i++) {
		char control[CMSG_SPACE(sizeof(int))] = { 0 };
		struct iovec part = { .iov_base = "x", .iov_len = 1 };
		struct msghdr message = { .msg_iov = &part, .msg_iovlen = 1,
					  .msg_control = control,
					  .msg_controllen = sizeof control };
		struct cmsghdr *header = CMSG_FIRSTHDR(&message);
		int ends[2];
		header->cmsg_level = SOL_SOCKET;
		header->cmsg_type = SCM_RIGHTS;
		header->cmsg_len = CMSG_LEN(sizeof(int));
		if (socketpair(AF_UNIX, SOCK_STREAM, 0, ends))
			break;
		memcpy(CMSG_DATA(header), &ends[0], sizeof(int));
		alone += sendmsg(ends[1], &message, MSG_DONTWAIT) == 1;
		if (i % 2) {
			memcpy(CMSG_DATA(header), &ends[1], sizeof(int));
			crossed += sendmsg(ends[0], &message, MSG_DONTWAIT) == 1;
		}
		close(ends[0]);
		close(ends[1]);
	}
	int ends[2], after = socketpair(AF_UNIX, SOCK_STREAM, 0, ends);
	if (!after) {
		close(ends[0]);
		close(ends[1]);
	}
	say("files passed in circles=%d crossed=%d after=%d\n", alone, crossed, after);
}

void files(void)
{
	seconds();
	offsets();
	inherited();
	flags();
	waiting();
	changes();
	times_of_files();
	owners();
	memory_report();
	processes_report();
	links();
	many_open();
	many_files();
	many_sockets();
	mapped_file();
	devices();
	record_locks();
	selecting();
	socket_pairs();
	waiting_on_many();
	process_groups();
	shared_memory();
	shared_file();
	hard_links();
	ioctl_flags();
	copied_by_the_kernel();
	local_sockets();
	passed_files();
	grandchild();
	paused();
	large_file();
	times_of_processors();
	job_control();
	priorities();
	datagrams();
	one_winner();
	right_file();
	nothing_left_behind();
	works_while_others_wait();
}
