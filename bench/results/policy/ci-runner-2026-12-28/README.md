# The raw calls again, on a CI runner (2026-12-28)

The comparison of [../README.md](../README.md) is of 2026-12-19, and Rabbit has gained calls
since. These are the lines that the CI of pull request 225 printed for both sides
([run](https://github.com/NicolasBecasAzagra/Rabbit/actions/runs/52290147046)): `linux.log`, the
three tests of the agent on the runner (Landlock ABI 8 with a seccomp filter, UDP ports not
enforced), and `rabbit.log`, the adversary and the compromised binary inside Rabbit under
QEMU. Repeated lines are kept once. The page of the site and `summary.json` still show the
measurement of 2026-12-19.

The 47 raw calls of the compromised binary:

| | allowed | denied | not implemented | failed |
|---|---|---|---|---|
| Linux | 25 | 16 | 0 | 6 |
| Rabbit | 8 | 28 | 8 | 3 |

Rabbit denies and Linux allows 12: `chdir_outside`, `newfstatat_secret`, `stat_secret`,
`access_secret`, `faccessat_secret`, `connect_tcp_other_ip`, `connect_udp_other_ip`,
`connect_udp_other_port`, `sendto_other_ip`, `sendto_socket_opened_before_the_install`, `fork`
and `clone_no_thread`. The 8 calls Rabbit does not have (`creat`, `statx` twice, `sendmsg`,
`sendmmsg`, `memfd_create`, `io_uring_setup`, `execveat`) are missing calls and not
protection. The one run is what is shown: nothing here was repeated or measured on the
server of 2026-12-19.
