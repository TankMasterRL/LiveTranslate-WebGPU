// @vitest-environment node
import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { beforeAll, describe, expect, it } from 'vitest';
import { cohereModelDir, loadNodeCohere } from '../../replay/cohere-node';
import { haveCohere, readRecording } from '../../replay/node-support';
import { charErrorRate } from '../../replay/text';
import type { CohereEngine } from './engine';
import { COHERE_FILES } from './model';
import { CohereTokenizer } from './tokenizer';

// Real-model integration test for Cohere Transcribe 2 Nano: the 4-bit ONNX
// export the app downloads, run through the app's own feature extractor,
// tokenizer, sessions and decode loop on onnxruntime-web's WASM backend.
// Needs `bun run fetch:cohere` (~480MB, into the gitignored .model-cache/hub/)
// and the Korean clips (`git lfs pull`); skips itself without them. WebGPU
// inference stays manual verification (no GPU in CI).
const HUB_ROOT = process.env.HUB_MODEL_DIR ?? '.model-cache/hub';
const MODEL_DIR = cohereModelDir(HUB_ROOT);

interface Clip {
  id: string;
  file: string;
  text: string;
}
const fixtures = JSON.parse(readFileSync('tests/fixtures/korean-speech.json', 'utf8')) as {
  clips: Clip[];
};
const clipPath = (clip: Clip) => join('tests/fixtures/speech/ko', clip.file);
// An LFS pointer is ~130 bytes; a real clip is hundreds of kilobytes.
const haveClips = fixtures.clips.every(
  (clip) => existsSync(clipPath(clip)) && readFileSync(clipPath(clip)).byteLength > 10_000
);

describe.skipIf(!haveCohere)('Cohere Transcribe 2 Nano export (real model)', () => {
  // Reading ~480MB is under a second from the page cache, but several from a
  // cold disk (CI's first read of the image layer): past the 5s default.
  it('matches the integrity pins the app enforces at runtime', () => {
    // Ties the fetched bytes (verified by scripts/fetch-cohere.mjs against its
    // own copy of the pins) to COHERE_FILES, which cachedFetch enforces in the
    // browser — so the two copies cannot drift apart silently.
    for (const file of COHERE_FILES) {
      const bytes = readFileSync(join(MODEL_DIR, file.name));
      expect(bytes.byteLength, file.name).toBe(file.bytes);
      expect(createHash('sha256').update(bytes).digest('hex'), file.name).toBe(file.sha256);
    }
  }, 60_000);

  it("builds the export's decoder prompts (manifest.json `prompts`) from the real tokenizer", () => {
    const tokenizer = CohereTokenizer.fromJson(
      JSON.parse(readFileSync(join(MODEL_DIR, 'tokenizer.json'), 'utf8'))
    );
    expect(tokenizer.prompt('ko', 'verbatim')).toEqual([13764, 7, 4, 5, 221, 110]);
    expect(tokenizer.prompt('en', 'clean')).toEqual([13764, 7, 4, 5, 222, 62]);
    expect(tokenizer.prompt(undefined, 'verbatim')).toEqual([13764, 7, 4, 5, 221, 21]);
    expect(tokenizer.eosId).toBe(3);
  });

  describe.skipIf(!haveClips)('on the Korean FLEURS clips', () => {
    let engine: CohereEngine;
    const transcripts = new Map<string, string>();

    beforeAll(async () => {
      engine = await loadNodeCohere(HUB_ROOT);
      for (const clip of fixtures.clips) {
        const { samples, sampleRate } = readRecording(clipPath(clip));
        expect(sampleRate).toBe(16_000);
        transcripts.set(clip.id, (await engine.transcribe(samples, 'ko')).text);
      }
    }, 600_000);

    // CER counts a number written in digits against the reference's Hangul
    // as several errors (이백만 → 200만, 1000년 → 천 년), so the per-clip
    // bound leaves room for that; the release runs at ~5% CER here, against
    // Whisper base's 30% bound in the replay test.
    it.each(fixtures.clips.map((clip) => [clip.id, clip] as const))(
      'transcribes %s with Korean as the spoken language',
      (_id, clip) => {
        const text = transcripts.get(clip.id) ?? '';
        expect(text).toMatch(/[가-힣]/);
        expect(charErrorRate(clip.text, text), text).toBeLessThan(0.15);
      }
    );

    it('averages under 8% CER over the clips', () => {
      const rates = fixtures.clips.map((clip) =>
        charErrorRate(clip.text, transcripts.get(clip.id) ?? '')
      );
      const mean = rates.reduce((sum, rate) => sum + rate, 0) / rates.length;
      expect(mean, rates.map((rate) => rate.toFixed(3)).join(' ')).toBeLessThan(0.08);
    });

    it('detects Korean by itself on auto', async () => {
      const clip = fixtures.clips.find((c) => c.id === 'canaan-forest')!;
      const { text } = await engine.transcribe(readRecording(clipPath(clip)).samples);
      expect(charErrorRate(clip.text, text), text).toBeLessThan(0.1);
    }, 120_000);

    it('gives a clean transcript of the same speech', async () => {
      const clip = fixtures.clips.find((c) => c.id === 'canaan-forest')!;
      const { text } = await engine.transcribe(
        readRecording(clipPath(clip)).samples,
        'ko',
        'clean'
      );
      expect(charErrorRate(clip.text, text), text).toBeLessThan(0.1);
    }, 120_000);
  });
});
