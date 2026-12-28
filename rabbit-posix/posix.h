// SPDX-License-Identifier: GPL-2.0-only
#ifndef RABBIT_POSIX_H
#define RABBIT_POSIX_H

// One line of the suite, written with one call so it is whole or absent.
void say(const char *format, ...) __attribute__((format(printf, 1, 2)));

void faults(void);
void memory(void);
void page_protections(void);
void files(void);
void links_under_policy(void);
void processes(void);
void fuzz(unsigned long long seed, int rounds);
void hog(void);

#endif
