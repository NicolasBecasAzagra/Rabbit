# HTTPS and HTTP with the agent, on both kernels (issue 19)

`rabbit-agent --get` asks a server five times with the `http_get` tool, under the policy of the
agent, and prints each answer. The same program ran on 2026-12-19 on the Ryzen 5 PRO 3600 server,
against a Python server on the same host with a certificate made by `bench/tls/make-certs.sh`
(an ECDSA P-256 authority and a leaf for `10.0.2.2`, `127.0.0.1` and `localhost`):

* **Linux**: Ubuntu 6.8, the agent on the host, `127.0.0.1` (`linux-*_N.log`);
* **Rabbit**: under KVM on the same host, one processor, the guest reaching the server at `10.0.2.2`
  through the user network of QEMU (`rabbit-kvm-*_N.log`).

Three runs of five requests each. The median of `rt_us` (the round trip of the request) and of
`tls_us` (the handshake: the key exchange, the chain, the name and the dates):

| | request over HTTP | request over HTTPS | handshake |
|---|---|---|---|
| Linux 6.8 | 0.29 ms | 0.20 ms | 2.4 ms |
| Rabbit (KVM) | 18 to 22 ms | 13.7 ms | 11.5 ms |

TLS 1.3 with `TLS_AES_256_GCM_SHA384`, the server saw `GET /agent` inside the session
(`TLS-SERVER request ...` in the log of the server). The certificate is checked by `rustls`: the chain
to the root of `ca.pem`, the dates against the clock of the kernel, and the name.

**What the numbers say.** The cryptography of the handshake is the same code on both kernels, and its
cost on Rabbit is 4.7 times Linux's, which is mostly waiting for the network: a request over plain
HTTP takes 18 to 22 ms on Rabbit and 0.3 ms on Linux, a gap that is the network path of the kernel
(the card is polled on the tick of the timer, 10 ms) and not TLS. On the Linux side the server and
the client are on the loopback; on the Rabbit side the packets go through the emulated card and the
user network of QEMU, so the comparison is of a whole path and not of the stacks alone.

## Refused

The same run against the other two certificates, on both kernels (the lines of the CI step "Speak
HTTPS with the agent"):

* for another name: `error tls invalid peer certificate: certificate not valid for name "10.0.2.2";
  certificate is only valid for DnsName("other.example") or IpAddress(192.0.2.1)`;
* expired: `error tls invalid peer certificate: certificate expired: verification time 1797642452
  (UNIX), but certificate is not valid after 1797555582 (86870 seconds ago)`.

## A bug that the measurement found

`before-port-rotation/` is the plain HTTP run on Rabbit before the kernel rotated its ephemeral
ports: **2 of every 5 connections were refused** (`errno=111`), because the kernel gave the lowest
free port each time, so a connection that began just after the last one ended had the same four
numbers, and a server still in TIME_WAIT for them answered with a reset. The ports now start at a
random place and go on from the last one (RFC 6056), and the initial sequence numbers carry a secret
of the boot (RFC 6528): the same run gave 5 of 5.

## What TLS needed from the kernel

* `getrandom` was a generator of a fixed seed (a placeholder); it is ChaCha20 seeded by `RDSEED` now.
* `CLOCK_REALTIME` had no date; it is the time of the RTC now.
* `writev` (the library of TLS writes a record in two pieces).
* The processor: Graviola needs `aes`, `ssse3`, `avx`, `avx2`, `adx`, `bmi2` and `pclmulqdq`; the
  tool answers with an error that names the missing one instead of stopping the program.
