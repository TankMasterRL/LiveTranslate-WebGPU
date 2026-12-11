import { describe, expect, it, vi } from 'vitest';
import type { AsrEngine } from '../pipeline.svelte';
import { createAsrEngine, DEFAULT_ASR_SETTINGS, isCohereEngine, type AsrSettings } from './factory';

const fakeEngine = (): AsrEngine => ({
  load: async () => {},
  transcribe: async () => ({ text: '' })
});

const settings = (overrides: Partial<AsrSettings> = {}): AsrSettings => ({
  ...DEFAULT_ASR_SETTINGS,
  ...overrides
});

describe('createAsrEngine', () => {
  it('defaults to the Whisper engine, auto language and an adaptive chunk size', () => {
    expect(DEFAULT_ASR_SETTINGS.engine).toBe('whisper');
    expect(DEFAULT_ASR_SETTINGS.language).toBe('auto');
    expect(DEFAULT_ASR_SETTINGS.nemotronChunkMs).toBe('auto');
  });

  it('defaults Cohere to verbatim transcripts, the mode its benchmarks ran in', () => {
    expect(DEFAULT_ASR_SETTINGS.cohereMode).toBe('verbatim');
  });

  it('builds Whisper via the injected seam', () => {
    const engine = fakeEngine();
    const createWhisper = vi.fn(() => engine);
    const built = createAsrEngine(settings({ engine: 'whisper' }), { createWhisper });
    expect(built).toBe(engine);
    expect(createWhisper).toHaveBeenCalledOnce();
  });

  it("gives Whisper the spoken language as Whisper's own code", () => {
    const createWhisper = vi.fn(() => fakeEngine());
    createAsrEngine(settings({ engine: 'whisper', language: 'ko-KR' }), { createWhisper });
    expect(createWhisper).toHaveBeenCalledWith({
      model: 'onnx-community/whisper-base',
      language: 'ko'
    });
  });

  it('leaves the language to Whisper-side detection on auto', () => {
    const createWhisper = vi.fn(() => fakeEngine());
    createAsrEngine(settings({ engine: 'whisper', language: 'auto' }), { createWhisper });
    expect(createWhisper).toHaveBeenCalledWith({
      model: 'onnx-community/whisper-base',
      language: undefined
    });
  });

  it('builds Nemotron with the language hint and chunk size', () => {
    const engine = fakeEngine();
    const createNemotron = vi.fn(() => engine);
    const built = createAsrEngine(
      settings({ engine: 'nemotron', language: 'de-DE', nemotronChunkMs: '1120' }),
      { createNemotron }
    );
    expect(built).toBe(engine);
    expect(createNemotron).toHaveBeenCalledWith({ language: 'de-DE', chunkMs: '1120' });
  });

  it('translates auto to an undefined hint (model-side detection)', () => {
    const createNemotron = vi.fn(() => fakeEngine());
    createAsrEngine(settings({ engine: 'nemotron', language: 'auto' }), { createNemotron });
    expect(createNemotron).toHaveBeenCalledWith({ language: undefined, chunkMs: 'auto' });
  });

  it("builds Cohere with the spoken language as the model's code and the transcript mode", () => {
    const engine = fakeEngine();
    const createCohere = vi.fn(() => engine);
    const built = createAsrEngine(
      settings({ engine: 'cohere', language: 'ko-KR', cohereMode: 'clean' }),
      { createCohere }
    );
    expect(built).toBe(engine);
    expect(createCohere).toHaveBeenCalledWith({ language: 'ko', mode: 'clean' });
  });

  it('leaves auto and languages Cohere lacks to its detection', () => {
    const createCohere = vi.fn(() => fakeEngine());
    createAsrEngine(settings({ engine: 'cohere', language: 'auto' }), { createCohere });
    createAsrEngine(settings({ engine: 'cohere', language: 'tr-TR' }), { createCohere });
    expect(createCohere).toHaveBeenNthCalledWith(1, { language: undefined, mode: 'verbatim' });
    expect(createCohere).toHaveBeenNthCalledWith(2, { language: undefined, mode: 'verbatim' });
  });
});

describe('createAsrEngine for the WebGPU export of Cohere Transcribe', () => {
  it('builds it via its own seam, with the same language and transcript mode', () => {
    const engine = fakeEngine();
    const createCohere = vi.fn(() => fakeEngine());
    const createCohereWebGpu = vi.fn(() => engine);
    const built = createAsrEngine(
      settings({ engine: 'cohere-webgpu', language: 'ko-KR', cohereMode: 'clean' }),
      { createCohere, createCohereWebGpu }
    );
    expect(built).toBe(engine);
    expect(createCohereWebGpu).toHaveBeenCalledWith({ language: 'ko', mode: 'clean' });
    expect(createCohere).not.toHaveBeenCalled();
  });

  it('leaves auto to its detection', () => {
    const createCohereWebGpu = vi.fn(() => fakeEngine());
    createAsrEngine(settings({ engine: 'cohere-webgpu' }), { createCohereWebGpu });
    expect(createCohereWebGpu).toHaveBeenCalledWith({ language: undefined, mode: 'verbatim' });
  });
});

describe('isCohereEngine', () => {
  it('is true for both exports of Cohere Transcribe, and only for them', () => {
    expect(isCohereEngine('cohere')).toBe(true);
    expect(isCohereEngine('cohere-webgpu')).toBe(true);
    expect(isCohereEngine('whisper')).toBe(false);
    expect(isCohereEngine('nemotron')).toBe(false);
  });
});
