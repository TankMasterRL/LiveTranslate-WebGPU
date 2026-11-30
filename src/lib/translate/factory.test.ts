import { describe, expect, it, vi } from 'vitest';
import { OpenAITranslator } from './api-translator';
import { createTranslator, type TranslationSettings } from './factory';
import { AutoEnglishTranslator } from './auto-translator';
import type { LocalTranslator } from './translator';

const base: TranslationSettings = {
  mode: 'off',
  sourceLang: 'auto',
  targetLang: 'en',
  api: { endpoint: 'https://api.example.com/v1/chat/completions', apiKey: 'sk', model: 'm' }
};

describe('createTranslator', () => {
  it('returns null when translation is off', () => {
    expect(createTranslator(base)).toBeNull();
  });

  it('returns an OpenAITranslator for api mode', () => {
    const translator = createTranslator({ ...base, mode: 'api' });
    expect(translator).toBeInstanceOf(OpenAITranslator);
  });

  const fakeLocal = (): LocalTranslator => ({
    translate: async (text) => text,
    load: async () => {},
    dispose: () => {}
  });

  it('builds the local translator from the chosen model when the source is set', () => {
    const local = fakeLocal();
    const createLocal = vi.fn().mockReturnValue(local);
    const translator = createTranslator(
      { ...base, mode: 'local', sourceLang: 'ko' },
      { createLocal }
    );
    expect(translator).toBe(local);
    expect(createLocal).toHaveBeenCalledWith({ ok: true, model: 'Xenova/opus-mt-ko-en' });
  });

  it('builds a translator that picks the model per line for auto → English', async () => {
    const createLocal = vi.fn(fakeLocal);
    const translator = createTranslator({ ...base, mode: 'local' }, { createLocal });
    expect(translator).toBeInstanceOf(AutoEnglishTranslator);

    await (translator as AutoEnglishTranslator).load();
    expect(createLocal).toHaveBeenCalledExactlyOnceWith({
      ok: true,
      model: 'Xenova/opus-mt-mul-en'
    });
  });

  it('tells that translator the spoken language, so it loads the right model first', async () => {
    const createLocal = vi.fn(fakeLocal);
    const translator = createTranslator(
      { ...base, mode: 'local' },
      { createLocal, spokenLanguage: 'ko-KR' }
    );

    await (translator as AutoEnglishTranslator).load();
    expect(createLocal).toHaveBeenCalledExactlyOnceWith({
      ok: true,
      model: 'Xenova/opus-mt-ko-en'
    });
  });

  it('throws with the reason when the local language combo is invalid', () => {
    expect(() =>
      createTranslator({ ...base, mode: 'local', targetLang: 'ja' }, { createLocal: vi.fn() })
    ).toThrow(/source/i);
  });
});
