import { describe, expect, it } from 'vitest';
import { SPOKEN_LOCALES } from '../spoken-language';
import {
  COHERE,
  COHERE_FILES,
  COHERE_LANGUAGES,
  COHERE_MODEL_ID,
  COHERE_REVISION,
  cohereFileUrl,
  cohereLanguage
} from './model';

describe('cohereFileUrl', () => {
  it('builds hub URLs at the pinned revision, not main', () => {
    // A days-old community export can be re-pushed at any time; on `main` a
    // re-push would trip the SHA-256 pins and break the engine, while the
    // pinned commit keeps serving the bytes that were verified.
    expect(COHERE_REVISION).toMatch(/^[0-9a-f]{40}$/);
    expect(cohereFileUrl('frontend.f32')).toBe(
      `https://huggingface.co/${COHERE_MODEL_ID}/resolve/${COHERE_REVISION}/frontend.f32`
    );
  });

  it('honors a configured model host, normalizing trailing slashes', () => {
    expect(cohereFileUrl('encoder/model.onnx', 'https://mirror.example.com/')).toBe(
      `https://mirror.example.com/${COHERE_MODEL_ID}/resolve/${COHERE_REVISION}/encoder/model.onnx`
    );
  });
});

describe('COHERE_FILES', () => {
  it('pins every file the worker loads with a SHA-256 and its exact size', () => {
    expect(COHERE_FILES.map((file) => file.name).sort()).toEqual(
      [
        'cache_init/model.onnx',
        'cache_init/model.onnx.data',
        'decoder/model.onnx',
        'decoder/model.onnx.data',
        'encoder/model.onnx',
        'encoder/model.onnx.data',
        'frontend.f32',
        'tokenizer.json'
      ].sort()
    );
    for (const file of COHERE_FILES) {
      expect(file.sha256).toMatch(/^[0-9a-f]{64}$/);
      expect(file.bytes).toBeGreaterThan(0);
    }
  });

  it('downloads smallest-first, so a broken mirror fails before the encoder weights', () => {
    const sizes = COHERE_FILES.map((file) => file.bytes);
    expect(sizes).toEqual([...sizes].sort((a, b) => a - b));
    expect(COHERE_FILES.at(-1)?.name).toBe('encoder/model.onnx.data');
  });
});

describe('cohereLanguage', () => {
  it('reduces a locale from the panel to the language code of its prompt token', () => {
    expect(cohereLanguage('ko-KR')).toBe('ko');
    expect(cohereLanguage('en-GB')).toBe('en');
    expect(cohereLanguage('pt-BR')).toBe('pt');
    expect(cohereLanguage('zh-CN')).toBe('zh');
    expect(cohereLanguage('ar-AR')).toBe('ar');
  });

  it('accepts bare codes', () => {
    expect(cohereLanguage('ja')).toBe('ja');
  });

  it('leaves auto, unknown and unsupported languages to detection', () => {
    // A hint the model has no token for must never break transcription.
    expect(cohereLanguage(undefined)).toBeUndefined();
    expect(cohereLanguage('auto')).toBeUndefined();
    expect(cohereLanguage('tr-TR')).toBeUndefined();
    expect(cohereLanguage('nonsense')).toBeUndefined();
  });

  it('supports the 14 languages of the model card, all offered by the panel', () => {
    expect([...COHERE_LANGUAGES].sort()).toEqual(
      ['ar', 'de', 'el', 'en', 'es', 'fr', 'it', 'ja', 'ko', 'nl', 'pl', 'pt', 'vi', 'zh'].sort()
    );
    for (const code of COHERE_LANGUAGES) {
      expect(SPOKEN_LOCALES.some((locale) => cohereLanguage(locale.code) === code)).toBe(true);
    }
  });
});

describe('COHERE', () => {
  it('matches the reference feature extractor (processor_config.json)', () => {
    expect(COHERE).toMatchObject({
      sampleRate: 16_000,
      nFft: 512,
      hopLength: 160,
      winLength: 400,
      nMels: 128,
      preemphasis: 0.97,
      logGuard: 2 ** -24,
      normEpsilon: 1e-5
    });
  });
});
