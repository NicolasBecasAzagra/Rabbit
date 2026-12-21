#!/usr/bin/env node
// Copies the documentation of the repository into the website as pages.
//
// The source of truth is the markdown of the repository: docs/*.md and
// REPORT.md. This script only adds the frontmatter that Astro needs, so a
// document is never written twice. Relative links are written for the site: to
// the page of a copied document, and to GitHub for every other file. The
// generated files are ignored by git and rebuilt by `npm run build` (the
// prebuild hook) and `npm run dev`.

import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, posix, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const websiteRoot = resolve(here, '..');
const repoRoot = resolve(websiteRoot, '..');

/** slug, source file relative to the repository root, order in the index */
const sources = [
  { slug: 'architecture', file: 'docs/ARCHITECTURE.md', order: 1 },
  { slug: 'boot', file: 'docs/BOOT.md', order: 2 },
  { slug: 'benchmarking', file: 'docs/BENCHMARKING.md', order: 3 },
  { slug: 'quantization', file: 'docs/QUANTIZATION.md', order: 4 },
  { slug: 'learning', file: 'docs/LEARNING.md', order: 5 },
  { slug: 'vm-setup', file: 'docs/VM-SETUP.md', order: 6 },
  { slug: 'accelerator', file: 'docs/ACCELERATOR.md', order: 7 },
  { slug: 'api', file: 'docs/API.md', order: 8 },
  { slug: 'hardware', file: 'docs/HARDWARE.md', order: 9 },
  { slug: 'processes', file: 'docs/PROCESSES.md', order: 10 },
  { slug: 'report', file: 'REPORT.md', order: 11 },
];

const LAYOUT = '../../layouts/DocLayout.astro';

const PAGES_ROOT = '/Rabbit/docs/';
const REPOSITORY = 'https://github.com/NicolasBecasAzagra/Rabbit/blob/main/';

/**
 * A relative link is relative to the file in the repository, which is not where
 * its page is served. Fenced code is left as it is written.
 */
function rewriteLinks(markdown, file) {
  const rewrite = (match, target, anchor = '') => {
    if (/^([a-z][a-z0-9+.-]*:|\/)/i.test(target)) return match;
    const path = posix.join(posix.dirname(file), target);
    const page = sources.find((source) => source.file === path);
    const url = page ? `${PAGES_ROOT}${page.slug}` : `${REPOSITORY}${path}`;
    return `](${url}${anchor})`;
  };
  return markdown
    .split(/(^```[\s\S]*?^```)/m)
    .map((part) =>
      part.startsWith('```') ? part : part.replace(/\]\(([^)#\s]+)(#[^)\s]*)?\)/g, rewrite),
    )
    .join('');
}

function firstHeading(markdown) {
  const match = markdown.match(/^#\s+(.+)$/m);
  return match ? match[1].trim() : 'Untitled';
}

function firstParagraph(markdown) {
  const withoutCode = markdown.replace(/```[\s\S]*?```/g, '');
  const blocks = withoutCode
    .split(/\n{2,}/)
    .map((block) => block.trim())
    .filter((block) => block.length > 0);
  for (const block of blocks) {
    if (block.startsWith('#')) continue;
    if (block.startsWith('|') || block.startsWith('-') || block.startsWith('*')) continue;
    return block.replace(/\s+/g, ' ').slice(0, 200);
  }
  return '';
}

function escape(value) {
  return value.replace(/"/g, '\\"');
}

/**
 * The layout prints the title of the document, so the markdown keeps its own
 * first heading out of the body: otherwise the page would carry two h1 and
 * the title would be printed twice.
 */
function stripLeadingHeading(markdown) {
  const match = markdown.match(/^(#\s+.+?)(\r?\n)+/);
  if (!match) return markdown;
  return markdown.slice(match[0].length);
}

const outputDir = join(websiteRoot, 'src', 'pages', 'docs');
mkdirSync(outputDir, { recursive: true });

for (const source of sources) {
  const raw = readFileSync(join(repoRoot, source.file), 'utf8');
  const title = firstHeading(raw);
  const description = firstParagraph(raw);
  const markdown = rewriteLinks(stripLeadingHeading(raw), source.file);
  const frontmatter = [
    '---',
    `title: "${escape(title)}"`,
    `description: "${escape(description)}"`,
    `source: "${source.file}"`,
    `order: ${source.order}`,
    `layout: ${LAYOUT}`,
    '---',
    '',
  ].join('\n');
  writeFileSync(join(outputDir, `${source.slug}.md`), `${frontmatter}${markdown}`, 'utf8');
  console.log(`docs: ${source.file} -> src/pages/docs/${source.slug}.md`);
}
