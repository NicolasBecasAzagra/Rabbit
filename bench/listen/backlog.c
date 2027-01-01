// SPDX-License-Identifier: GPL-2.0-only
//
// The guest side of the gate of the backlog of a listener (bench/listen/backlog.py
// is the other end of the wire). It runs as init.
//
// 1. It waits with poll for a connection, while the host fills the backlog with
//    handshakes that never end.
// 2. It closes the listener while the host still sends first segments, and binds
//    the same port again, which works only if the close left no connection behind.

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/socket.h>
#include <unistd.h>

static void need(int holds, const char *what)
{
    if (!holds) {
        perror(what);
        printf("BACKLOG FAIL %s\n", what);
        exit(1);
    }
}

static void say(const char *line)
{
    puts(line);
    fflush(stdout);
}

static int listener(void)
{
    struct sockaddr_in name = {.sin_family = AF_INET, .sin_port = htons(8080)};
    int socket_fd = socket(AF_INET, SOCK_STREAM, 0);

    need(socket_fd >= 0, "socket");
    need(bind(socket_fd, (struct sockaddr *)&name, sizeof name) == 0, "bind");
    need(listen(socket_fd, 16) == 0, "listen");
    return socket_fd;
}

int main(void)
{
    struct pollfd waiting = {.fd = listener(), .events = POLLIN};

    say("BACKLOG ready");
    need(poll(&waiting, 1, 90000) == 1, "poll");
    int connection = accept(waiting.fd, NULL, NULL);
    need(connection >= 0, "accept");
    say("BACKLOG accepted");
    close(connection);

    say("BACKLOG closing");
    close(waiting.fd);
    // The host stops sending before there is a listener again.
    sleep(5);
    listener();
    say("BACKLOG OK");
    return 0;
}
