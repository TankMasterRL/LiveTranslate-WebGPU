// @vitest-environment node
import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { beforeAll, describe, expect, it } from 'vitest';
import { cohereWebGpuModelDir, loadNodeCohereWebGpu } from '../../replay/cohere-node';
import { haveCohere, haveCohereWebGpu, readRecording } from '../../replay/node-support';
import { charErrorRate } from '../../replay/text';
import type { CohereEngine } from './engine';
import { COHERE_WEBGPU_DECODER, COHERE_WEBGPU_ENCODERS } from './webgpu-model';

// Real-model integration test for Cohere Transcribe's WebGPU export: its two
// graphs run through the app's sessions (webgpu-session.ts, prompt prefilled
// in one decoder call), feature extractor, tokenizer and decode loop — on
// onnxruntime-web's WASM backend, since CI has no GPU. The app offers this
// export on WebGPU only; here the CPU stands in to check the wiring against
// the real model (the valid-frame slicing, the GroupQueryAttention lengths,
// the shared tokenizer). Needs `bun run fetch:cohere-webgpu` (~293MB) plus
// `bun run fetch:cohere` (the tokenizer and mel tables) and the Korean clips
// (`git lfs pull`); skips itself without them.
const HUB_ROOT = process.env.HUB_MODEL_DIR ?? '.model-cache/hub';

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
// Two of the four clips: at ~335ms a token on WASM, all four take minutes.
const CLIPS = ['canaan-forest', 'carbon-economy'];

describe.skipIf(!haveCohereWebGpu || !haveCohere)(
  'Cohere Transcribe 2 Nano, WebGPU export (real model, on WASM)',
  () => {
    it('matches the integrity pins the app enforces at runtime', () => {
      const dir = cohereWebGpuModelDir(HUB_ROOT);
      for (const { graph, data } of [COHERE_WEBGPU_ENCODERS.fp32, COHERE_WEBGPU_DECODER]) {
        for (const file of [graph, data]) {
          const bytes = readFileSync(join(dir, file.name));
          expect(bytes.byteLength, file.name).toBe(file.bytes);
          expect(createHash('sha256').update(bytes).digest('hex'), file.name).toBe(file.sha256);
        }
      }
    }, 60_000);

    describe.skipIf(!haveClips)('on the Korean FLEURS clips', () => {
      let engine: CohereEngine;
      const transcripts = new Map<string, string>();

      beforeAll(async () => {
        engine = await loadNodeCohereWebGpu(HUB_ROOT);
        for (const id of CLIPS) {
          const clip = fixtures.clips.find((c) => c.id === id)!;
          const { samples, sampleRate } = readRecording(clipPath(clip));
          expect(sampleRate).toBe(16_000);
          transcripts.set(id, (await engine.transcribe(samples, 'ko')).text);
        }
      }, 600_000);

      // The same bound as the default export's test: digits against the
      // reference's Hangul numbers count as several errors.
      it.each(CLIPS)('transcribes %s with Korean as the spoken language', (id) => {
        const clip = fixtures.clips.find((c) => c.id === id)!;
        const text = transcripts.get(id) ?? '';
        expect(text).toMatch(/[가-힣]/);
        expect(charErrorRate(clip.text, text), text).toBeLessThan(0.15);
      });
    });
  }
);
