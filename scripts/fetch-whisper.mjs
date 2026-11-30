// Download Whisper (onnx-community/whisper-base, the q8 weights the app runs
// on its WASM fallback) into the gitignored .model-cache/hub/ so the
// recording-replay tests can run real recognition in Node, and the e2e suite
// can load Whisper in a browser without WebGPU. At ~77MB it is kept apart
// from `fetch:models`; the tests that need it skip themselves when it is
// absent. Dockerfile.test runs it, so CI has the weights.
//
// The layout mirrors the hub (`<model>/<file>`), which is what transformers.js
// reads through `env.localModelPath`. The revision is pinned, and the weight
// files are additionally sha256-pinned (their Git LFS oids).
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';

const MODEL = 'onnx-community/whisper-base';
const REVISION = '27a07b4b52b3a4c5886134bb4320e93e1a4bbc7c';
const FILES = [
  { name: 'config.json' },
  { name: 'generation_config.json' },
  { name: 'preprocessor_config.json' },
  { name: 'tokenizer.json' },
  { name: 'tokenizer_config.json' },
  {
    name: 'onnx/encoder_model_quantized.onnx',
    sha256: '5862993336bf33acd23736071aae2b32261d3b1b2f37780194460d4ef974dd46'
  },
  {
    name: 'onnx/decoder_model_merged_quantized.onnx',
    sha256: 'fa3ef9902734ce5ae6f9ef2bdb2ba9a6c4b5785b09f4f420ce036573dc9d090b'
  }
];

const host =
  (process.env.VITE_MODEL_HOST ?? '').trim().replace(/\/+$/, '') || 'https://huggingface.co';
const root = process.env.WHISPER_MODEL_DIR ?? '.model-cache/hub';
const hex = (bytes) => createHash('sha256').update(bytes).digest('hex');

for (const file of FILES) {
  const dest = join(root, MODEL, file.name);
  if (existsSync(dest) && (!file.sha256 || hex(readFileSync(dest)) === file.sha256)) continue;

  const url = `${host}/${MODEL}/resolve/${REVISION}/${file.name}`;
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
console.log(`whisper weights ready in ${join(root, MODEL)}`);
