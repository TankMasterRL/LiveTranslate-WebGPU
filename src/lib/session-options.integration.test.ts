// @vitest-environment node
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { WHISPER_MODEL } from './asr/factory';
import { transformersSessionOptions } from './session-options';

// Real-model check of the WASM fallback's session options, on the same
// onnxruntime-web build the browser runs: Whisper's quantized decoder has to
// load. Needs the weights from `bun run fetch:whisper`; skips without them.
const DECODER = join(
  process.env.WHISPER_MODEL_DIR ?? '.model-cache/hub',
  WHISPER_MODEL,
  'onnx/decoder_model_merged_quantized.onnx'
);

async function createSession(options: Record<string, unknown>) {
  const ort = await import('onnxruntime-web');
  ort.env.wasm.numThreads = 1;
  return ort.InferenceSession.create(new Uint8Array(readFileSync(DECODER)), {
    executionProviders: ['wasm'],
    ...options
  });
}

describe.skipIf(!existsSync(DECODER))('WASM session options (real Whisper q8 decoder)', () => {
  it("loads Whisper's quantized decoder with the app's WASM options", async () => {
    const session = await createSession(transformersSessionOptions('wasm'));

    expect(session.inputNames).toContain('use_cache_branch');
    await session.release();
  }, 60_000);

  // Canary for the workaround. When a runtime upgrade makes the default
  // options load this model, this fails: drop `disable_quant_qdq` from
  // transformersSessionOptions and delete this test.
  it('still cannot load it with the runtime defaults', async () => {
    await expect(createSession({})).rejects.toThrow(/TransposeDQWeightsForMatMulNBits/);
  }, 60_000);
});
