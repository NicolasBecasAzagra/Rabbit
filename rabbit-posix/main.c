// SPDX-License-Identifier: GPL-2.0-only
// The POSIX suite of Rabbit: one static program that prints what it observes.
// Every line starts with "POSIX", so the output of a boot can be cut out of the
// console and compared with the output of the same program on Linux.

#include <stdarg.h>
#include <stdio.h>
#include <unistd.h>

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

int main(void)
{
	faults();
	files();
	processes();
	say("done\n");
	return 0;
}
