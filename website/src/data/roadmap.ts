// The five steps of docs/ROADMAP.md, in plain words. The issue numbers are the
// ones of the README table.
export type RoadmapStep = {
  title: string;
  question: string;
  proof: string;
  work: { text: string; issues: number[] }[];
};

export const goal = 'A computer you own that runs AI agents fast, and whose kernel keeps them to their rules.';

export const roadmapSteps: RoadmapStep[] = [
  {
    title: 'Fast on the CPU',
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
    question: 'Can it do real work without breaking its rules?',
    proof: 'A task with files and HTTPS finished, and a published set of attacks, all refused.',
    work: [
      { text: 'Close the gaps of the tool policy', issues: [21, 22, 23, 24, 25] },
      { text: 'Write and list files', issues: [15] },
      { text: 'HTTPS', issues: [19] },
      { text: 'The Model Context Protocol, so existing apps can use its tools (over standard input and output: done; over HTTP: left)', issues: [18] },
    ],
  },
  {
    title: 'A real computer',
    question: 'Does it run on hardware?',
    proof: 'A named machine starts from a USB stick and the agent finishes a task on it.',
    work: [
      { text: 'Start through UEFI, with a screen', issues: [26] },
      { text: 'Load models from an NVMe disk', issues: [27] },
      { text: 'Drive that machine’s network card', issues: [60] },
      { text: 'First start on the machine', issues: [28] },
    ],
  },
  {
    title: 'An accelerator',
    question: 'Can it use the hardware that does most of the work?',
    proof: 'One computation on the device matches the processor, then a model runs on it.',
    work: [
      { text: 'Decide which one, in writing', issues: [34] },
      { text: 'The first computation on it', issues: [35] },
    ],
  },
  {
    title: 'A system people install',
    question: 'Can someone else use it?',
    proof: 'A downloadable image, the API their apps speak and a list of tested machines.',
    work: [
      { text: 'An API compatible with OpenAI’s', issues: [36] },
      { text: 'Run ordinary software', issues: [16] },
      { text: 'An image to install, and the list of tested machines', issues: [37, 38] },
    ],
  },
];

export const rules = [
  'One step at a time. Work of a later step waits, unless it blocks the current one.',
  'Every speed claim comes from the same file on the same host, against llama.cpp, with the losses.',
  'If llama.cpp runs on Rabbit and is not faster there than on Linux, the claim of speed is dropped.',
  'A machine is listed only when it has been tested.',
];
