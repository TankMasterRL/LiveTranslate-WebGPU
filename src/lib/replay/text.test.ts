import { describe, expect, it } from 'vitest';
import { charErrorRate, normalizeForScoring } from './text';

describe('normalizeForScoring', () => {
  it('drops spacing and punctuation, which ASR output varies freely', () => {
    expect(normalizeForScoring(' 넓은 대로, 정면이 유리로… "장식된" 건물. ')).toBe(
      '넓은대로정면이유리로장식된건물'
    );
  });

  it('composes decomposed Hangul so jamo sequences compare equal to syllables', () => {
    expect(normalizeForScoring('한국어'.normalize('NFD'))).toBe('한국어');
  });

  it('lowercases Latin text', () => {
    expect(normalizeForScoring('MBC News')).toBe('mbcnews');
  });
});

describe('charErrorRate', () => {
  it('is 0 for a transcript that only differs in spacing and punctuation', () => {
    expect(charErrorRate('나무가 무척 비쌌다.', '나무가무척 비쌌다')).toBe(0);
  });

  it('counts substitutions, deletions and insertions against the reference length', () => {
    // 가나다라마 → 가나라마바: delete 다, insert 바.
    expect(charErrorRate('가나다라마', '가나라마바')).toBeCloseTo(2 / 5);
    expect(charErrorRate('가나다라', '가나다')).toBeCloseTo(1 / 4);
    expect(charErrorRate('가나다라', '가나바라')).toBeCloseTo(1 / 4);
  });

  it('is 1 when nothing was recognized', () => {
    expect(charErrorRate('가나다라', '')).toBe(1);
  });

  it('exceeds 1 when the output is mostly invented (e.g. a repetition loop)', () => {
    expect(charErrorRate('가나', '다라마바사아')).toBe(3);
  });

  it('treats an empty reference as fully wrong only if something was output', () => {
    expect(charErrorRate('', '')).toBe(0);
    expect(charErrorRate(' . ', '가')).toBe(1);
  });
});
