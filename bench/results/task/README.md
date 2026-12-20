# The task of step 2, on both kernels

The proof of step 2 is "a task with files and HTTPS finished". `rabbit-agent --task` is that task with
the tools and the policy of the agent and no model (a model decides which tool to call; here the four
calls are fixed, so the run is the same every time and can be compared):

1. `http_get` the resource of an HTTPS server (a certificate of its own authority, checked);
2. `write_file` what came back, to `answer.txt` under the directory the manifest lets it write;
3. `read_file` it back;
4. `list_dir` the directory.

The lines are the same on Linux (Ubuntu 6.8, the real file system, `linux-ubuntu-6.8.log`) and on Rabbit
(the writable store in memory, QEMU without KVM on a laptop, `rabbit-qemu-tcg.log`): `status=200`,
`bytes=34`, `content=fetched over https: hello over tls`, `entries=2 answer.txt, hello.txt`, `ok=true`.
Only the URL, the root and the timings differ (the handshake took 5 s on Rabbit under software
emulation of the processor; with KVM it is the 11 ms of `bench/results/https/`). The CI step "Speak
HTTPS with the agent" asserts these lines on both kernels on every push.

The attacks that this task runs under are the ones of `bench/results/policy/`: the adversary (1575
cases on Rabbit, 1576 on Linux) and the compromised binary (47 raw calls), on Rabbit and on Linux with Landlock ABI 4, 8 and 11.
