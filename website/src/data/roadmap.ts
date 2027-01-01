// The five steps of docs/ROADMAP.md, in plain words. The issue numbers are the
// ones of the README table.
export type RoadmapStep = {
  title: string;
  /** Where the step stands, in words: the mark follows `done`. */
  state: string;
  done: boolean;
  question: string;
  proof: string;
  work: { text: string; issues: number[] }[];
};

export const goal = 'A computer you own that runs AI agents fast, and whose kernel keeps them to their rules.';

export const roadmapSteps: RoadmapStep[] = [
  {
    title: 'Fast on the CPU',
    state: 'Done, 2026-12-19',
    done: true,
    question: 'Can it be faster than what people use?',
    proof: 'The same file on the same server, 5% to 10% faster than llama.cpp reading and writing.',
    work: [
      { text: 'Done: a boot check that reported a thread as lost', issues: [55] },
      { text: 'Done: one program can use every processor', issues: [56] },
      { text: 'Done: llama.cpp itself runs on Rabbit', issues: [57] },
      { text: 'Done: our own program uses every processor', issues: [58] },
      { text: 'Done: integer kernels and a batched prompt', issues: [59] },
      { text: 'Done: get ahead of llama.cpp: writing is 1.29x to 1.52x and reading a prompt 1.02x to 1.09x on four models, with the same logits bit for bit; the 5% floor in reading is passed on all four with a prompt of 512 tokens and on two with one of 59', issues: [72] },
      { text: 'Left open: measure where the kernel helps and where it does not', issues: [33] },
    ],
  },
  {
    title: 'An agent you can trust',
    state: 'Now: nearly done',
    done: false,
    question: 'Can it do real work without breaking its rules?',
    proof: 'A task with files and HTTPS finished, and a published set of attacks, all refused.',
    work: [
      { text: 'Done: close the gaps of the tool policy (Landlock measured on two ABIs)', issues: [21, 22, 23, 24, 25] },
      { text: 'Done: write and list files', issues: [15] },
      { text: 'Done: HTTPS, with the certificate checked', issues: [19] },
      { text: 'Done: the Model Context Protocol, so existing apps can use its tools (over standard input and output and over HTTP, with a client of the host checking the rules of the transport on Rabbit and on Linux)', issues: [18] },
    ],
  },
  {
    title: 'A real computer',
    state: 'Done in QEMU, waits for a machine',
    done: false,
    question: 'Does it run on hardware?',
    proof: 'A named machine starts from a USB stick and the agent finishes a task on it.',
    work: [
      { text: 'Done in QEMU: start through UEFI with an initramfs and a command line (the console is also written on the screen)', issues: [26] },
      { text: 'Done in QEMU: load models from an NVMe disk (a 1.8 GB model in 2.1 s)', issues: [27] },
      { text: 'Waits for a machine: drive its network card', issues: [60] },
      { text: 'Waits for a machine: first start on it', issues: [28] },
    ],
  },
  {
    title: 'An accelerator',
    state: 'Groundwork built in QEMU; waits for a machine',
    done: false,
    question: 'Can it use the hardware that does most of the work?',
    proof: 'One computation on the device matches the processor, then a model runs on it.',
    work: [
      { text: 'Done: decide which one, in writing (not yet: no driver until a machine with a device exists)', issues: [34] },
      { text: 'The first computation on it', issues: [35] },
    ],
  },
  {
    title: 'A system people install',
    state: 'Partly done in QEMU; a v0.3.2 image is published',
    done: false,
    question: 'Can someone else use it?',
    proof: 'A downloadable image, the API their apps speak and a list of tested machines.',
    work: [
      { text: 'Done for chat: an API compatible with OpenAI’s, with streaming; the published client works with only the base URL changed (no sampling, no tools, one generation at a time)', issues: [36] },
      { text: 'Done in QEMU: ordinary software runs, with fork, pipes, signals from faults, dynamic linking against musl and glibc and a busybox shell; the output is the same as on Linux', issues: [16] },
      { text: 'Done in QEMU: an image that firmware boots from a USB disk, a store of models with hashes checked, and an update that keeps the models. Left: a physical stick, and physical machines on the list of tested ones', issues: [37, 38] },
    ],
  },
];

export const rules = [
  'One step at a time. Work of a later step waits, unless it blocks the current one.',
  'Every speed claim comes from the same file on the same host, against llama.cpp, with the losses.',
  'If llama.cpp runs on Rabbit and is not faster there than on Linux, the claim of speed is dropped.',
  'A machine is listed only when it has been tested.',
];
