import { describe, expect, it } from 'vitest';
import { NEMOTRON_LOCALES } from './nemotron/model';
import { WhisperLanguageTracker, whisperLanguage } from './whisper-language';

describe('whisperLanguage', () => {
  it('leaves auto (or no setting) for detection', () => {
    expect(whisperLanguage('auto')).toBeUndefined();
    expect(whisperLanguage(undefined)).toBeUndefined();
    expect(whisperLanguage('')).toBeUndefined();
  });

  it("reduces a locale to Whisper's language code", () => {
    expect(whisperLanguage('ko-KR')).toBe('ko');
    expect(whisperLanguage('pt-BR')).toBe('pt');
    expect(whisperLanguage('zh-CN')).toBe('zh');
    expect(whisperLanguage('ko')).toBe('ko');
  });

  it('maps Norwegian Bokmål onto the Norwegian Whisper knows', () => {
    expect(whisperLanguage('nb-NO')).toBe('no');
  });

  it('falls back to detection for a language Whisper does not have', () => {
    expect(whisperLanguage('qu-PE')).toBeUndefined();
    expect(whisperLanguage('not a locale')).toBeUndefined();
  });

  it('covers every language the spoken-language select offers', () => {
    for (const locale of NEMOTRON_LOCALES) {
      expect(whisperLanguage(locale.code), locale.code).toBeDefined();
    }
  });
});

describe('WhisperLanguageTracker', () => {
  const korean = { language: 'ko', probability: 0.99 };
  const english = { language: 'en', probability: 0.9 };
  const LONG = 5000;
  const SHORT = 800;

  it('asks for detection on every utterance until a language is known', () => {
    const tracker = new WhisperLanguageTracker();

    expect(tracker.language).toBeNull();
    expect(tracker.needsDetection(SHORT)).toBe(true);
    expect(tracker.needsDetection(LONG)).toBe(true);
  });

  it('adopts the language of the first utterance long enough to judge', () => {
    const tracker = new WhisperLanguageTracker();

    tracker.observe(korean, LONG);

    expect(tracker.language).toBe('ko');
  });

  it('does not adopt a guess from a short utterance or a weak one', () => {
    const tracker = new WhisperLanguageTracker();

    // A one-second fragment of Korean is readily "Turkish" with confidence.
    tracker.observe({ language: 'tr', probability: 0.62 }, SHORT);
    tracker.observe({ language: 'en', probability: 0.33 }, LONG);

    expect(tracker.language).toBeNull();
  });

  it('gives short utterances the adopted language without detecting again', () => {
    const tracker = new WhisperLanguageTracker();
    tracker.observe(korean, LONG);

    expect(tracker.needsDetection(SHORT)).toBe(false);
    expect(tracker.language).toBe('ko');
  });

  it('keeps detecting until a second utterance confirms, then only re-checks now and then', () => {
    const tracker = new WhisperLanguageTracker();
    tracker.observe(korean, LONG);
    expect(tracker.needsDetection(LONG)).toBe(true);
    tracker.observe(korean, LONG);

    // Settled: the next seven judgeable utterances skip detection, the
    // eighth re-checks.
    const checks = Array.from({ length: 8 }, () => tracker.needsDetection(LONG));
    expect(checks).toEqual([false, false, false, false, false, false, false, true]);

    // A re-check that agrees buys another quiet stretch.
    tracker.observe(korean, LONG);
    expect(tracker.needsDetection(LONG)).toBe(false);
  });

  it('shrugs off one disagreeing detection but switches after two in a row', () => {
    const tracker = new WhisperLanguageTracker();
    tracker.observe(korean, LONG);
    tracker.observe(korean, LONG);

    tracker.observe(english, LONG);
    expect(tracker.language).toBe('ko');
    // The doubt keeps detection on until it is resolved either way.
    expect(tracker.needsDetection(LONG)).toBe(true);

    tracker.observe(english, LONG);
    expect(tracker.language).toBe('en');
  });

  it('settles back when the doubt was a one-off', () => {
    const tracker = new WhisperLanguageTracker();
    tracker.observe(korean, LONG);
    tracker.observe(korean, LONG);

    tracker.observe(english, LONG);
    tracker.observe(korean, LONG);
    expect(tracker.language).toBe('ko');
    expect(tracker.needsDetection(LONG)).toBe(true);
    tracker.observe(korean, LONG);
    expect(tracker.needsDetection(LONG)).toBe(false);
  });

  it('forgets everything on reset', () => {
    const tracker = new WhisperLanguageTracker();
    tracker.observe(korean, LONG);
    tracker.observe(korean, LONG);

    tracker.reset();

    expect(tracker.language).toBeNull();
    expect(tracker.needsDetection(SHORT)).toBe(true);
  });
});
