import { describe, expect, it, vi } from 'vitest';
import { AutoEnglishTranslator } from './auto-translator';
import type { LocalModelChoice } from './lang';
import type { LocalTranslator } from './translator';

const MUL = 'Xenova/opus-mt-mul-en';
const KO = 'Xenova/opus-mt-ko-en';
const KOREAN_LINE = '교회들이 있습니다.';
const GERMAN_LINE = 'Es gibt Kirchen.';

/** Fake local translators whose model load the test finishes (or fails) by hand. */
function setup(spokenLanguage?: string) {
  const models = new Map<
    string,
    LocalTranslator & { ready: () => Promise<void>; fail: (error: Error) => Promise<void> }
  >();
  const createLocal = vi.fn((choice: Extract<LocalModelChoice, { ok: true }>) => {
    let resolve!: () => void;
    let reject!: (error: Error) => void;
    const loaded = new Promise<void>((res, rej) => {
      resolve = res;
      reject = rej;
    });
    loaded.catch(() => {});
    const settle = () => new Promise<void>((done) => setTimeout(done, 0));
    const model = {
      load: vi.fn(() => loaded),
      translate: vi.fn(async (text: string) => `${choice.model} <- ${text}`),
      dispose: vi.fn(),
      ready: () => (resolve(), settle()),
      fail: (error: Error) => (reject(error), settle())
    };
    models.set(choice.model, model);
    return model;
  });
  return { router: new AutoEnglishTranslator(createLocal, spokenLanguage), createLocal, models };
}

describe('AutoEnglishTranslator', () => {
  it('loads the multilingual model up front when the spoken language is unknown', async () => {
    const { router, createLocal, models } = setup('auto');

    const loading = router.load();
    await models.get(MUL)!.ready();

    await expect(loading).resolves.toBeUndefined();
    expect(createLocal).toHaveBeenCalledExactlyOnceWith({ ok: true, model: MUL });
  });

  it('loads the Korean model up front when the speech is known to be Korean', async () => {
    const { router, createLocal, models } = setup('ko-KR');

    void router.load();
    await models.get(KO)!.ready();

    expect(createLocal).toHaveBeenCalledExactlyOnceWith({ ok: true, model: KO });
  });

  it('sends Korean lines to the Korean model and the rest to the multilingual one', async () => {
    const { router, models } = setup();
    void router.load();
    await models.get(MUL)!.ready();
    await router.translate(KOREAN_LINE); // first sight of Korean starts its model loading
    await models.get(KO)!.ready();

    expect(await router.translate(KOREAN_LINE)).toBe(`${KO} <- ${KOREAN_LINE}`);
    expect(await router.translate(GERMAN_LINE)).toBe(`${MUL} <- ${GERMAN_LINE}`);
  });

  it('leaves a line untranslated while its model is still loading, instead of holding it back', async () => {
    const { router, models } = setup();
    void router.load();
    await models.get(MUL)!.ready();

    expect(await router.translate(KOREAN_LINE)).toBe('');
    expect(await router.translate(KOREAN_LINE)).toBe('');
    expect(models.get(KO)!.load).toHaveBeenCalledOnce();
    expect(models.get(KO)!.translate).not.toHaveBeenCalled();

    await models.get(KO)!.ready();
    expect(await router.translate(KOREAN_LINE)).toBe(`${KO} <- ${KOREAN_LINE}`);
  });

  it('believes a source language it is told over the look of the text', async () => {
    const { router, models } = setup('ko');
    void router.load();
    await models.get(KO)!.ready();

    // Romanized Korean, declared Korean by the caller.
    expect(await router.translate('annyeonghaseyo', { sourceLang: 'ko' })).toBe(
      `${KO} <- annyeonghaseyo`
    );
  });

  it('creates each model only once', async () => {
    const { router, createLocal, models } = setup();
    void router.load();
    void router.load();
    await models.get(MUL)!.ready();
    await router.translate(GERMAN_LINE);
    await router.translate(GERMAN_LINE);

    expect(createLocal).toHaveBeenCalledOnce();
  });

  it('fails the lines of a model that could not be loaded', async () => {
    const { router, models } = setup();
    const loading = router.load();
    await models.get(MUL)!.fail(new Error('download failed'));

    await expect(loading).rejects.toThrow('download failed');
    await expect(router.translate(GERMAN_LINE)).rejects.toThrow('download failed');
  });

  it('disposes every model it created', async () => {
    const { router, models } = setup();
    void router.load();
    await models.get(MUL)!.ready();
    await router.translate(KOREAN_LINE);

    router.dispose();

    expect(models.get(MUL)!.dispose).toHaveBeenCalledOnce();
    expect(models.get(KO)!.dispose).toHaveBeenCalledOnce();
  });
});
