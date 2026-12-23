// SPDX-License-Identifier: GPL-2.0-only
// A library the program loads while it runs.

int plugin_answer = 40;

int plugin(int more)
{
	return plugin_answer + more;
}
