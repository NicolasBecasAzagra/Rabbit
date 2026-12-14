// The results of the runs inside KVM virtual machines on a physical server, read
// at build time from the committed datasets, so the pages hold no typed timing.

import { existsSync, readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseCsv } from './kvm';

function fail(message: string): never {
  throw new Error(`[results] ${message}`);
}

function read(path: string): string {
  const here = dirname(fileURLToPath(import.meta.url));
  const candidates = [
    resolve(here, '../../../bench/results', path),
    resolve(process.cwd(), '../bench/results', path),
  ];
  const found = candidates.find((p) => existsSync(p));
  if (!found) fail(`${path} not found. Looked in:\n  ${candidates.join('\n  ')}`);
  return readFileSync(found, 'utf8');
}

const PATH_COLUMNS = ['format', 'path', 'kernel', 'runs', 'median_tok_s', 'reference_match'];
const RATIO_COLUMNS = ['kind', 'format', 'path', 'ratio_tok_s', 'reading'];

export type CodePath = {
  format: 'bf16' | 'q8' | 'q4';
  scalar: string;
  sse2: string;
  avx2: string;
  linuxAvx2: string;
  rabbitOverLinux: string;
  matchesReference: boolean;
};

/** Tokens per second of SmolLM2-135M per format and code path, issue 29. */
export function loadPaths(): CodePath[] {
  const rows = parseCsv(read('paths-kvm/table.csv'), PATH_COLUMNS, 'table.csv');
  const ratios = parseCsv(read('paths-kvm/ratios.csv'), RATIO_COLUMNS, 'ratios.csv');
  return (['bf16', 'q8', 'q4'] as const).map((format) => {
    const row = (path: string, kernel: string) =>
      rows.find((r) => r.format === format && r.path === path && r.kernel === kernel) ??
      fail(`table.csv has no row ${format} ${path} ${kernel}`);
    const speed = (path: string, kernel: string) => Number(row(path, kernel).median_tok_s).toFixed(2);
    const ratio =
      ratios.find((r) => r.kind === 'rabbit-vs-mainline' && r.format === format) ??
      fail(`ratios.csv has no comparison for ${format}`);
    return {
      format,
      scalar: speed('scalar', 'rabbit'),
      sse2: speed('sse2', 'rabbit'),
      avx2: speed('avx2', 'rabbit'),
      linuxAvx2: speed('avx2', 'mainline'),
      rabbitOverLinux: Number(ratio.ratio_tok_s).toFixed(3),
      matchesReference: row('avx2', 'rabbit').reference_match === 'true',
    };
  });
}

const median = (values: number[]): number => {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)];
};

/** The same GGUF file on Rabbit and on llama.cpp over Linux (issue 32). */
export function loadLlama() {
  const rows = parseCsv(
    read('compare-kvm/20261214T152653Z/summary.csv'),
    ['config', 'load_ms', 'first_ms', 'prefill_tps', 'decode_tps'],
    'summary.csv',
  );
  const value = (config: string, column: string) => {
    const row = rows.find((r) => r.config === config);
    return row ? Number(row[column]) : fail(`no row ${config}`);
  };
  const line = (name: string, column: string, digits: number, unit: string) => ({
    name,
    rabbit: `${value('rabbit', column).toFixed(digits)}${unit}`,
    one: `${value('llama-t1-mlock', column).toFixed(digits)}${unit}`,
    two: `${value('llama-t2-mlock', column).toFixed(digits)}${unit}`,
  });
  return [
    line('Tokens written per second', 'decode_tps', 2, ''),
    line('Prompt tokens read per second', 'prefill_tps', 2, ''),
    line('Program start to first token', 'first_ms', 0, ' ms'),
    line('Loading the model', 'load_ms', 0, ' ms'),
  ];
}

/** Qwen3-1.7B in Q8: the speed session of issue 31 and the agent of issue 14. */
export function loadQwen() {
  const speed = parseCsv(read('qwen3-kvm/20261213T143700Z/summary.csv'), ['measure', 'boots', 'median'], 'summary.csv');
  const measure = (name: string) =>
    Number((speed.find((r) => r.measure === name) ?? fail(`no measure ${name}`)).median);

  const agents = [1, 2, 3].map((n) =>
    parseCsv(read(`qwen3-kvm/20261213T190602Z/agent-${n}/summary.csv`), ['kernel', 'workload', 'median'], 'summary.csv'),
  );
  const agent = (kernel: string, workload: string) =>
    median(
      agents.map((rows) => {
        const row = rows.find((r) => r.kernel === kernel && r.workload === workload);
        return row && row.median ? Number(row.median) : fail(`no ${workload} of ${kernel}`);
      }),
    );

  const torch = JSON.parse(read('qwen3-kvm/20261213T143700Z/torch.json')) as { agree: number; steps: number };

  return {
    tokensPerSecond: measure('tok_per_s').toFixed(2),
    firstTokenMs: Math.round(measure('ttft_ms')),
    steps: agent('rabbit', 'agent-steps'),
    tokens: agent('rabbit', 'agent-tokens'),
    loop: {
      rabbit: agent('rabbit', 'agent-seconds').toFixed(2),
      mainline: agent('mainline', 'agent-seconds').toFixed(2),
      nomitig: agent('mainline-nomitig', 'agent-seconds').toFixed(2),
    },
    agree: torch.agree,
    compared: torch.steps,
  };
}
