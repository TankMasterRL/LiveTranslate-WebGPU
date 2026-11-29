// Download the Korean speech clips for the recording-replay tests
// (src/lib/replay/korean-replay.integration.test.ts) into the gitignored
// .model-cache/speech/ko/ — like the model weights, no audio is stored in the
// repo. The clips, their sha256 pins and reference transcripts live in
// tests/fixtures/korean-speech.json, the one manifest this script and the
// test both read.
//
// The clips are the first entries of FLEURS' ko_kr dev tarball (126MB). Only
// the first few MB are needed: a gzip stream decodes from the start, so a
// ranged request for the prefix yields the leading files intact. Every clip
// is verified against its pin before it is written.
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { constants, gunzipSync } from 'node:zlib';

const manifest = JSON.parse(
  readFileSync(new URL('../tests/fixtures/korean-speech.json', import.meta.url), 'utf8')
);
const host =
  (process.env.VITE_MODEL_HOST ?? '').trim().replace(/\/+$/, '') || 'https://huggingface.co';
const url = `${host}${manifest.archivePath}`;
const dest = process.env.SPEECH_FIXTURE_DIR ?? '.model-cache/speech/ko';

const hex = (bytes) => createHash('sha256').update(bytes).digest('hex');
const cached = (clip) => {
  const path = join(dest, clip.file);
  return existsSync(path) && hex(readFileSync(path)) === clip.sha256;
};

if (manifest.clips.every(cached)) {
  console.log(`speech clips already cached in ${dest} (sha256 verified)`);
  process.exit(0);
}

/** The first `limit` bytes of the response, whether or not the range was honored. */
async function readPrefix(response, limit) {
  const reader = response.body.getReader();
  const parts = [];
  let total = 0;
  while (total < limit) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    total += value.length;
  }
  await reader.cancel();
  return Buffer.concat(parts).subarray(0, limit);
}

/** Files in a (possibly truncated) tar image, keyed by base name. */
function untar(tar) {
  const files = new Map();
  for (let offset = 0; offset + 512 <= tar.length;) {
    const name = tar.toString('utf8', offset, offset + 100).replace(/\0.*$/, '');
    if (!name) break;
    const size = Number.parseInt(tar.toString('ascii', offset + 124, offset + 136), 8);
    const start = offset + 512;
    if (start + size > tar.length) break; // cut off by the ranged download
    if (tar[offset + 156] === 0x30 || tar[offset + 156] === 0)
      files.set(name.split('/').pop(), tar.subarray(start, start + size));
    offset = start + Math.ceil(size / 512) * 512;
  }
  return files;
}

console.log(`fetching the first ${manifest.archivePrefixBytes} bytes of ${url} -> ${dest}`);
const response = await fetch(url, {
  headers: { Range: `bytes=0-${manifest.archivePrefixBytes - 1}` }
});
if (!response.ok) {
  console.error(`Failed to fetch ${url}: HTTP ${response.status}`);
  process.exit(1);
}
const prefix = await readPrefix(response, manifest.archivePrefixBytes);
// Z_SYNC_FLUSH: decode what is there instead of failing on the cut-off stream.
const files = untar(gunzipSync(prefix, { finishFlush: constants.Z_SYNC_FLUSH }));

mkdirSync(dest, { recursive: true });
for (const clip of manifest.clips) {
  const bytes = files.get(clip.file);
  if (!bytes) {
    console.error(`${clip.file} is not within the first ${prefix.length} bytes of ${url}`);
    process.exit(1);
  }
  const actual = hex(bytes);
  if (actual !== clip.sha256) {
    console.error(
      `Integrity check failed for ${clip.file}:\n  expected sha256 ${clip.sha256}\n  got      sha256 ${actual}`
    );
    process.exit(1);
  }
  writeFileSync(join(dest, clip.file), bytes);
}
console.log(`fetched ${manifest.clips.length} clips into ${dest} (sha256 verified)`);
