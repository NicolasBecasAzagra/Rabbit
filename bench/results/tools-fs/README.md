# The file tools on both kernels (issue 15)

`rabbit-agent --tools` runs `write_file`, `read_file` and `list_dir` against a directory, under a
manifest that lets them read and write there and nowhere else, and times each call (200 rounds).
The same program, `rabbit-agent.elf`, ran on 2026-12-19 on the Ryzen 5 PRO 3600 server:

* **Linux**: Ubuntu, kernel 6.8, the directory in the home of the user (`linux-ubuntu-6.8.log`, three runs);
* **Rabbit**: under KVM on the same host, one processor, the directory in the archive and the files in
  the store in memory (`rabbit-kvm-{1,2,3}.log`).

| call | Linux 6.8 | Rabbit |
|---|---|---|
| `write_file` (open, truncate, write, close) | 114 to 122 us | 2.2 us |
| `read_file` | 6.4 to 6.8 us | 2.2 us |
| `list_dir` (raw `openat`, `getdents64`) | 6.5 to 6.8 us | 5.4 us |

The transcripts are the same lines on both: the file is written (`bytes=20`), read back
(`content=written by the agent`), the listing is `entries=2 hello.txt, note.txt`, and a write
outside the directory is refused (`errno=13`).

**What the numbers do not say.** The write on Linux reaches a file system on a disk (the cache of
pages and a journal); on Rabbit it is a copy into memory that is lost at power off, so the two
writes are not the same work. The listing on Rabbit has few entries and no disk. The first run of
the listing on Rabbit took 780 us because the lookup of a path in the archive logs a line on the
serial console each time; the listing of a directory now skips that lookup.
