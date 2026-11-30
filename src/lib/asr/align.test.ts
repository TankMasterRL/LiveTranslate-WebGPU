import { describe, expect, it } from 'vitest';
import { utteranceToCue } from './align';
import type { AsrResult } from './transcript';

const opts = { utteranceStartMs: 1000, utteranceDurationMs: 500 };

describe('utteranceToCue', () => {
  it('makes one cue of an utterance, spanning the audio it was recognized from', () => {
    expect(utteranceToCue({ text: ' hola ' }, opts)).toMatchObject({
      text: 'hola',
      startMs: 1000,
      endMs: 1500
    });
  });

  it('keeps a multi-segment utterance as one cue with the whole text', () => {
    const result: AsrResult = {
      text: ' I went to the store, and bought milk.',
      segments: [
        { text: ' I went to the store,', startMs: 0, endMs: 200 },
        { text: ' and bought milk.', startMs: 200, endMs: 450 }
      ]
    };
    // The whole sentence, as recognized — not the fragments re-glued, and
    // not one cue per fragment.
    expect(utteranceToCue(result, opts)).toMatchObject({
      text: 'I went to the store, and bought milk.',
      startMs: 1000,
      endMs: 1500
    });
  });

  it('spans the audio, whatever timestamps the recognizer attached to its segments', () => {
    // Whisper's timestamps for a short chunk can run to the end of its 30s
    // window, or not close at all.
    const result: AsrResult = {
      text: ' one two',
      segments: [
        { text: ' one', startMs: 0, endMs: 29_400 },
        { text: ' two', startMs: 29_400, endMs: null }
      ]
    };
    expect(utteranceToCue(result, opts)).toMatchObject({ startMs: 1000, endMs: 1500 });
  });

  it('keeps the recognized spacing of languages written without spaces', () => {
    const result: AsrResult = {
      text: '我去了商店买牛奶',
      segments: [
        { text: '我去了商店', startMs: 0, endMs: 200 },
        { text: '买牛奶', startMs: 200, endMs: null }
      ]
    };
    expect(utteranceToCue(result, opts)?.text).toBe('我去了商店买牛奶');
  });

  it('joins the segment texts when the full text is missing', () => {
    const result: AsrResult = {
      text: '',
      segments: [
        { text: ' one', startMs: 0, endMs: 100 },
        { text: '<|0.00|> ', startMs: 100, endMs: 150 },
        { text: ' two', startMs: 150, endMs: 200 }
      ]
    };
    expect(utteranceToCue(result, opts)?.text).toBe('one two');
  });

  it('strips special tokens from the text', () => {
    expect(utteranceToCue({ text: '<|0.00|> hi there <|1.00|>' }, opts)?.text).toBe('hi there');
  });

  it('returns null for a blank utterance', () => {
    expect(utteranceToCue({ text: '<|0.00|>  ' }, opts)).toBeNull();
    expect(
      utteranceToCue({ text: '', segments: [{ text: ' ', startMs: 0, endMs: 1 }] }, opts)
    ).toBeNull();
  });
});
