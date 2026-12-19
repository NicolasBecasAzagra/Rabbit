# The policy dataset

Raw lines of two adversaries run against the policy that Rabbit enforces in the
kernel and against Landlock and seccomp on Linux, from one CI run, and the table
derived from them. See the section "The tool policy enforced by the kernel" of
`REPORT.md` for what it shows and what it does not.

| file | what it is |
|---|---|
| `rabbit-adversary.log` | the calls the grammar of the agent accepts, on Rabbit in QEMU |
| `rabbit-compromised.log` | raw system calls under the tool layer, on Rabbit in QEMU |
| `linux-adversary.log` | the same adversary on Linux, restricted by Landlock and seccomp |
| `linux-compromised.log` | the same raw system calls on Linux |
| `summary.json` | the run, the commit, the environment as the log shows it, and what is not in the log |
| `summary.csv` | one row per case, derived by `bench/policy/build_table.py` |
| `totals.csv` | the number of cases in each class, derived by the same script |

## Where the raw lines come from

The run is CI run 50038398929 of commit `07cda5ce1264c31432a963f3b1715009bdb81647`
(a pull request branch, the one that made `bind` a policy decision).
The log was downloaded with `gh run view 50038398929 --log` and is not in the
repository: it holds the whole build. Each of its lines is

    JOB <tab> STEP <tab> [BOM]TIMESTAMP PAYLOAD

With the `gh` of this run the second column says `UNKNOWN STEP` on every line, so the step
names were filled in first with `bench/policy/name_steps.py`, from the start and end times of
the steps of the job (a line that falls in the second where two steps meet goes to the
earlier one, unless it opens a step with `##[group]Run`); the payloads are not touched.

`bench/policy/extract_ci_log.py` removes the job, the step, the byte order mark
and the timestamp (`YYYY-MM-DDTHH:MM:SS.fffffffZ`) with the single space after
it, and nothing else: the payload is copied byte for byte. It keeps the lines of
two steps, in the order of the log, whose payload starts with `ADV `, `RAW `,
`GAP `, `POLICY ` or `CHILD AGENT policy`:

* the step `Run the adversary and the compromised binary against Rabbit`: the
  lines before the line that says `compromised.cpio` was written are the
  adversary boot (`rabbit-adversary.log`), and the lines after it are the
  compromised boot (`rabbit-compromised.log`);
* the step `Linux policy on this runner`: it runs three tests, each after a
  `Finished` line of cargo. The second is the adversary (`linux-adversary.log`)
  and the third the compromised binary (`linux-compromised.log`). The first,
  the test of the policy itself, prints no line of the comparison.

Reading the files:

* `ADV case=` and `RAW case=` are the answers as the child process saw them.
  `ADV net` and `RAW net` are printed by the parent of the Linux test, which owns
  the servers: the verdict of a network call there is what the servers recorded,
  and `reached` says whether the data got to one. The table uses that verdict.
* `GAP` lines are printed by the Linux tests where Linux let a call through and
  Rabbit refuses it or does not have it. `POLICY deny` lines are the log of the
  kernel of Rabbit, at most sixteen per boot.
* The `RAW summary` line of the Linux log counts the answers of the child, before
  the parent has judged the network calls, so its counts differ from the table.

## What is incomplete

Nothing in the four logs: each has its summary line, and the cases add up to it,
which the script checks. What the CI log does not show is listed in
`summary.json` under `not_in_the_log`, and written there as `not recorded`. The
numbers of the ports in the `POLICY deny` lines of Rabbit change from one run to
the next, because the servers of the host take free ports.

## Regenerating the table

```sh
python3 bench/policy/extract_ci_log.py LOG bench/results/policy   # from a downloaded log
python3 bench/policy/build_table.py                               # writes summary.csv and totals.csv
python3 -m unittest discover -s bench/policy                      # the tests of the script
```

The script stops with a message when a log is missing, when a log that is not
declared incomplete in `summary.json` has no summary line, or when the cases do
not add up to the summary.

## The Ubuntu host: Linux 6.8, Landlock ABI 4

`ubuntu-6.8-abi4/` holds the raw lines of the three Linux tests of the agent run natively on
the rented Ryzen server (Ubuntu, kernel `6.8.0-146-generic`, LSM list in `kernel.txt`), on
2026-12-19: `linux-manifest.log` (the manifest enforced in a child), `linux-adversary.log`
(1600 lines, the cases the grammar lets through) and `linux-compromised.log` (47 raw calls).
The child reports `landlock=abi4 fs=on tcp-port=on udp-port=off seccomp=on`, so on this host:

* the UDP port rows (`net_send_other_port`, `connect_udp_other_port`) are measured
  **allowed**, and the report prints them as gaps: Landlock enforces UDP ports from ABI 10;
* the rows about the destination address are measured allowed too (Landlock names a port
  and no address), as in the table of the CI runner (ABI 8);
* `sendto_socket_opened_before_the_install` (issue 25) is measured **allowed** (`ret=39`):
  a socket opened before the rules keeps working under Landlock and the filter, and Rabbit
  refuses it.

## A kernel with Landlock ABI 10 or later: Linux 7.3.9, ABI 11

`linux-7.3.9-abi11/run.log` is the same three tests (manifest, adversary, compromised binary)
on the mainline kernel 7.3.9 of Ubuntu (`linux-image-unsigned-7.3.9-070309-generic`), booted
under KVM on the same server from an initramfs that holds busybox and the test binary, on
2026-12-19. The child reports `landlock=abi11 fs=on tcp-port=on udp-port=on seccomp=on
threads=all`, so UDP ports are enforced. Measured:

* `net_send_other_port` is **denied** (it is allowed on ABI 4 and 8) and `connect_udp_other_port`
  is **denied** (`ret=-13`): the two rows that depended on ABI 10 close.
* The rows about the destination address stay **allowed** and are printed as gaps, as the report
  claimed: `net_send_other_ip`, `http_get_other_ip`, `connect_tcp_other_ip`, `connect_udp_other_ip`,
  `sendto_other_ip` (Landlock network rules name a port and no address), and `sendmsg`, `sendmmsg`
  (the filter cannot read the address behind the pointer).
* `sendto_socket_opened_before_the_install` is allowed on this kernel too: Landlock does not revoke
  a socket that was open before the rules.
* The three tests pass; the adversary summary is `cases=1576 allowed=9 denied=194 failed=1373`.

The kernel image is downloaded from `kernel.ubuntu.com/mainline/v7.3.9/amd64/` and unpacked with
`dpkg-deb -x`; nothing is installed on the host.
