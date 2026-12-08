import { describe, expect, it } from 'vitest';
import { NEMOTRON_AUTO_LANG_ID, NEMOTRON_LOCALES, nemotronLangId } from './nemotron/model';
import { SPOKEN_LOCALES } from './spoken-language';

describe('SPOKEN_LOCALES', () => {
  it("offers Nemotron's locales plus Greek, which Cohere Transcribe 2 adds", () => {
    expect(SPOKEN_LOCALES.slice(0, NEMOTRON_LOCALES.length)).toEqual(NEMOTRON_LOCALES);
    expect(SPOKEN_LOCALES.map((locale) => locale.code)).toContain('el-GR');
  });

  it('lists each locale once', () => {
    const codes = SPOKEN_LOCALES.map((locale) => locale.code);
    expect(new Set(codes).size).toBe(codes.length);
  });

  it("stays expressible by Nemotron's prompt dictionary", () => {
    for (const locale of SPOKEN_LOCALES) {
      expect(nemotronLangId(locale.code), locale.code).not.toBe(NEMOTRON_AUTO_LANG_ID);
    }
  });
});
