/**
 * Reduce a transcript to the characters that carry the words: letters and
 * digits only, composed (NFC) and lowercased. Korean ASR output varies freely
 * in spacing and punctuation, so those must not count as recognition errors.
 */
export function normalizeForScoring(text: string): string {
  return text
    .normalize('NFC')
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]/gu, '');
}

/**
 * Character error rate of `hypothesis` against `reference`: edit distance
 * over the normalized characters, divided by the reference length. 0 is a
 * perfect transcript and 1 means nothing usable; it exceeds 1 when the
 * recognizer invents more text than was spoken (a hallucination loop).
 */
export function charErrorRate(reference: string, hypothesis: string): number {
  const ref = [...normalizeForScoring(reference)];
  const hyp = [...normalizeForScoring(hypothesis)];
  if (ref.length === 0) return hyp.length === 0 ? 0 : 1;
  return editDistance(ref, hyp) / ref.length;
}

/** Levenshtein distance (two-row dynamic programme). */
function editDistance(a: string[], b: string[]): number {
  let previous = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    const current = [i];
    for (let j = 1; j <= b.length; j++) {
      const substitution = previous[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1);
      current[j] = Math.min(substitution, previous[j] + 1, current[j - 1] + 1);
    }
    previous = current;
  }
  return previous[b.length];
}
