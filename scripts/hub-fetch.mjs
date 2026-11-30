// Shared by the fetch-*.mjs scripts: download files of a Hugging Face hub
// model into the gitignored .model-cache/hub/ (HUB_MODEL_DIR overrides it),
// laid out like the hub itself — `<model>/<file>` — which is what
// transformers.js reads through `env.localModelPath`. The revision is pinned
// by the caller, and files that carry a sha256 (the weights: their Git LFS
// oids) are verified before they are written and re-fetched if a cached copy
// stops matching.
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';

const host =
  (process.env.VITE_MODEL_HOST ?? '').trim().replace(/\/+$/, '') || 'https://huggingface.co';
const root = process.env.HUB_MODEL_DIR ?? '.model-cache/hub';
const hex = (bytes) => createHash('sha256').update(bytes).digest('hex');

/** @param {{ model: string, revision: string, files: Array<{ name: string, sha256?: string }> }} spec */
export async function fetchHubModel({ model, revision, files }) {
  for (const file of files) {
    const dest = join(root, model, file.name);
    if (existsSync(dest) && (!file.sha256 || hex(readFileSync(dest)) === file.sha256)) continue;

    const url = `${host}/${model}/resolve/${revision}/${file.name}`;
    console.log(`fetching ${url} -> ${dest}`);
    const response = await fetch(url);
    if (!response.ok) {
      console.error(`Failed to fetch ${url}: HTTP ${response.status}`);
      process.exit(1);
    }
    const bytes = new Uint8Array(await response.arrayBuffer());
    if (file.sha256 && hex(bytes) !== file.sha256) {
      console.error(
        `Integrity check failed for ${url}:\n  expected sha256 ${file.sha256}\n  got      sha256 ${hex(bytes)}`
      );
      process.exit(1);
    }
    mkdirSync(dirname(dest), { recursive: true });
    writeFileSync(dest, bytes);
  }
  console.log(`${model} ready in ${join(root, model)}`);
}
