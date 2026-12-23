// SPDX-License-Identifier: GPL-2.0-only
// A shared library the program is linked against. It has data to relocate and
// to write, and a zeroed part larger than a page.

static const char *const words[] = { "shared", "library" };
static int calls;
static char scratch[3 * 4096];

const char *greet(int index)
{
	calls++;
	scratch[sizeof scratch - 1]++;
	return words[index & 1];
}

int greet_calls(void)
{
	return calls + scratch[sizeof scratch - 1];
}
