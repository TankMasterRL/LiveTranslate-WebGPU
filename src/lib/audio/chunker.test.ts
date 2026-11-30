import { describe, expect, it } from 'vitest';
import { SpeechChunker } from './chunker';

const frame = (n: number, value = 0.5) => new Float32Array(n).fill(value);

// Use a 1kHz sample rate so 1 sample == 1ms for easy reasoning.
const opts = { sampleRate: 1000, minSpeechMs: 100, maxDurationMs: 500 };

describe('SpeechChunker', () => {
  it('ignores silence when not collecting', () => {
    const chunker = new SpeechChunker(opts);
    expect(chunker.push(frame(50), false)).toBeNull();
  });

  it('emits a chunk on the speech -> silence transition', () => {
    const chunker = new SpeechChunker(opts);
    expect(chunker.push(frame(50), true)).toBeNull();
    expect(chunker.push(frame(50), true)).toBeNull();
    expect(chunker.push(frame(50), true)).toBeNull(); // 150 samples collected
    const chunk = chunker.push(frame(50), false);
    expect(chunk).not.toBeNull();
    expect(chunk!.length).toBe(150);
  });

  it('drops chunks shorter than minSpeechMs', () => {
    const chunker = new SpeechChunker(opts);
    chunker.push(frame(50), true); // 50 samples < 100ms minimum
    expect(chunker.push(frame(50), false)).toBeNull();
  });

  it('force-emits when maxDurationMs is exceeded during speech', () => {
    const chunker = new SpeechChunker(opts);
    for (let i = 0; i < 9; i++) expect(chunker.push(frame(50), true)).toBeNull(); // 450
    const chunk = chunker.push(frame(50), true); // 500 -> hits cap
    expect(chunk).not.toBeNull();
    expect(chunk!.length).toBe(500);
  });

  it('flush emits the collected chunk if it meets the minimum', () => {
    const chunker = new SpeechChunker(opts);
    chunker.push(frame(50), true);
    chunker.push(frame(50), true);
    chunker.push(frame(50), true);
    const chunk = chunker.flush();
    expect(chunk!.length).toBe(150);
    expect(chunker.flush()).toBeNull(); // nothing left
  });
});

describe('SpeechChunker with a target duration', () => {
  // 1 sample == 1ms, 50ms frames. Speech frames are loud; a pause is a run of
  // quiet frames that the VAD's hangover still reports as speech. A pause
  // takes 160ms of quiet (four frames) and is acted on once 500ms of speech
  // (ten loud frames) have followed it.
  const paced = { sampleRate: 1000, minSpeechMs: 100, targetDurationMs: 300, maxDurationMs: 2000 };
  const loud = (count: number, scale = 1) =>
    Array.from({ length: count }, () => frame(50, 0.5 * scale));
  const quiet = (count: number, scale = 1) =>
    Array.from({ length: count }, () => frame(50, 0.01 * scale));
  /** Push frames as speech; the length of each chunk emitted, or null. */
  const pushAll = (chunker: SpeechChunker, frames: Float32Array[]) =>
    frames.map((f) => chunker.push(f, true)?.length ?? null);
  const nothing = (count: number) => Array(count).fill(null);

  it('cuts at a pause once the speech has gone on after it', () => {
    const chunker = new SpeechChunker(paced);
    // 400ms of speech (past the 300ms target), a 200ms pause, more speech.
    expect(pushAll(chunker, [...loud(8), ...quiet(4), ...loud(9)])).toEqual(nothing(21));

    // The tenth frame after the pause confirms the speaker went on: the
    // chunk ends in the pause, and what followed is kept for the next one.
    expect(chunker.push(frame(50), true)?.length).toBe(600);
    expect(chunker.heldSamples).toBe(500);
  });

  it('leaves the utterance whole when it ends soon after the pause', () => {
    // "…했 | 고." — cutting there would leave a one-syllable chunk, which a
    // recognizer turns into anything.
    const chunker = new SpeechChunker(paced);
    expect(pushAll(chunker, [...loud(8), ...quiet(4), ...loud(3)])).toEqual(nothing(15));

    expect(chunker.push(frame(50, 0), false)?.length).toBe(750);
    expect(chunker.heldSamples).toBe(0);
  });

  it('does not cut at a pause before the target duration', () => {
    const chunker = new SpeechChunker(paced);

    // The pause is over at 250ms, short of the 300ms target.
    const emitted = pushAll(chunker, [...loud(1), ...quiet(4), ...loud(12)]);

    expect(emitted).toEqual(nothing(17));
  });

  it('does not take a brief dip for a pause', () => {
    // A stop consonant, not a gap between words.
    const chunker = new SpeechChunker(paced);

    const emitted = pushAll(chunker, [...loud(8), ...quiet(2), ...loud(12)]);

    expect(emitted).toEqual(nothing(22));
  });

  it('judges quiet against the chunk itself, so it works at any volume', () => {
    const chunker = new SpeechChunker(paced);

    const emitted = pushAll(chunker, [...loud(8, 0.01), ...quiet(4, 0.01), ...loud(10, 0.01)]);

    expect(emitted).toEqual([...nothing(21), 600]);
  });

  it('carries the speech after the cut into the next chunk', () => {
    const chunker = new SpeechChunker(paced);
    pushAll(chunker, [...loud(8), ...quiet(4), ...loud(10)]);

    // Two more frames, then the VAD calls silence: 500ms held + 100ms.
    pushAll(chunker, loud(2));
    expect(chunker.push(frame(50, 0), false)?.length).toBe(600);
  });

  it('can cut the next chunk at its own pause', () => {
    const chunker = new SpeechChunker(paced);
    pushAll(chunker, [...loud(8), ...quiet(4), ...loud(10)]);

    // The held 500ms is already past the target, so the next pause counts.
    const emitted = pushAll(chunker, [...quiet(4), ...loud(10)]);

    expect(emitted).toEqual([...nothing(13), 700]);
  });

  it('at the maximum, cuts at a pause it was still waiting to confirm', () => {
    const chunker = new SpeechChunker({ ...paced, maxDurationMs: 1000 });

    // Pause at 400–600ms, then only 400ms of speech before the 1s limit.
    const emitted = pushAll(chunker, [...loud(8), ...quiet(4), ...loud(8)]);

    expect(emitted).toEqual([...nothing(19), 600]);
    expect(chunker.heldSamples).toBe(400);
  });

  it('at the maximum with no pause, cuts at the quietest moment since the target', () => {
    const chunker = new SpeechChunker({ ...paced, maxDurationMs: 1000 });
    // No real pause, but the 13th frame dips: the least bad place to cut.
    const frames = [...loud(12), frame(50, 0.3), ...loud(7)];

    expect(pushAll(chunker, frames)).toEqual([...nothing(19), 650]);
    expect(chunker.heldSamples).toBe(350);
  });

  it('cuts at the maximum itself when the speech never lets up', () => {
    const chunker = new SpeechChunker({ ...paced, maxDurationMs: 1000 });

    expect(pushAll(chunker, loud(20))).toEqual([...nothing(19), 1000]);
    expect(chunker.heldSamples).toBe(0);
  });

  it('never cuts at pauses without a target duration', () => {
    const chunker = new SpeechChunker({ sampleRate: 1000, maxDurationMs: 2000 });

    expect(pushAll(chunker, [...loud(8), ...quiet(4), ...loud(12)])).toEqual(nothing(24));
  });
});

describe('SpeechChunker with a pre-roll', () => {
  // 1 sample == 1ms, 50ms frames. Every frame carries its own value, so a
  // chunk shows exactly which frames it was built from.
  const rolled = { sampleRate: 1000, minSpeechMs: 100, maxDurationMs: 2000, preRollMs: 100 };
  const marked = (value: number) => frame(50, value);
  /** The distinct frame values in a chunk, in order. */
  const marks = (chunk: Float32Array | null) =>
    chunk && [...new Set(Array.from(chunk, (sample) => Math.round(sample * 100) / 100))];

  it('opens a chunk with the audio from just before the VAD fired', () => {
    const chunker = new SpeechChunker(rolled);
    for (const value of [0.01, 0.02, 0.03]) chunker.push(marked(value), false);
    for (const value of [0.5, 0.6, 0.7]) chunker.push(marked(value), true);

    const chunk = chunker.push(marked(0.04), false);
    // The last 100ms of the silence, then the speech.
    expect(marks(chunk)).toEqual([0.02, 0.03, 0.5, 0.6, 0.7]);
  });

  it('takes what there is when less than the pre-roll came before', () => {
    const chunker = new SpeechChunker(rolled);
    chunker.push(marked(0.01), false);
    for (const value of [0.5, 0.6]) chunker.push(marked(value), true);

    expect(marks(chunker.flush())).toEqual([0.01, 0.5, 0.6]);
  });

  it('never gives the same audio to two chunks', () => {
    const chunker = new SpeechChunker(rolled);
    for (const value of [0.5, 0.6]) chunker.push(marked(value), true);
    // One frame of silence closes the first chunk and is all that lies
    // between it and the second.
    expect(marks(chunker.push(marked(0.01), false))).toEqual([0.5, 0.6]);
    for (const value of [0.7, 0.8]) chunker.push(marked(value), true);

    expect(marks(chunker.flush())).toEqual([0.01, 0.7, 0.8]);
  });

  it('does not reach back across a blip it dropped', () => {
    const chunker = new SpeechChunker(rolled);
    chunker.push(marked(0.01), false);
    chunker.push(marked(0.9), true); // 50ms: under the minimum, dropped
    expect(chunker.push(marked(0.02), false)).toBeNull();
    for (const value of [0.5, 0.6]) chunker.push(marked(value), true);

    // 0.01 is not the audio just before this speech — the blip was.
    expect(marks(chunker.flush())).toEqual([0.02, 0.5, 0.6]);
  });

  it('does not count the pre-roll as speech when dropping blips', () => {
    const chunker = new SpeechChunker(rolled);
    for (const value of [0.01, 0.02]) chunker.push(marked(value), false);
    chunker.push(marked(0.9), true); // 50ms of speech + 100ms of pre-roll

    expect(chunker.push(marked(0.03), false)).toBeNull();
  });

  it('counts the pre-roll towards the maximum length', () => {
    const chunker = new SpeechChunker({ ...rolled, maxDurationMs: 500 });
    for (const value of [0.01, 0.02]) chunker.push(marked(value), false);
    const emitted = Array.from({ length: 8 }, () => chunker.push(frame(50), true));

    // 100ms of pre-roll + 400ms of speech is all the recognizer may be given.
    expect(emitted.map((chunk) => chunk?.length ?? null)).toEqual([
      ...Array.from({ length: 7 }, () => null),
      500
    ]);
  });

  it('measures the target duration and the pauses from where the speech began', () => {
    const paced = { ...rolled, targetDurationMs: 300 };
    const speech = [
      ...Array.from({ length: 6 }, () => frame(50, 0.5)),
      ...Array.from({ length: 4 }, () => frame(50, 0.01)),
      ...Array.from({ length: 10 }, () => frame(50, 0.5))
    ];
    const lengths = (chunker: SpeechChunker) =>
      speech.map((each) => chunker.push(each, true)?.length ?? null);

    const plain = new SpeechChunker(paced);
    const withPreRoll = new SpeechChunker(paced);
    for (let i = 0; i < 2; i++) withPreRoll.push(frame(50, 0.001), false);

    // The same cut at the same moment; the chunk is just 100ms longer.
    const expected = lengths(plain);
    expect(expected.filter((length) => length !== null)).toEqual([500]);
    expect(lengths(withPreRoll)).toEqual(expected.map((length) => length && length + 100));
    expect(withPreRoll.heldSamples).toBe(plain.heldSamples);
  });

  it('reports how much of an emitted chunk is pre-roll', () => {
    const chunker = new SpeechChunker({ ...rolled, targetDurationMs: 300 });
    expect(chunker.leadSamples).toBe(0);
    for (const value of [0.01, 0.02, 0.03]) chunker.push(marked(value), false);
    const speech = [
      ...Array.from({ length: 6 }, () => frame(50, 0.5)),
      ...Array.from({ length: 4 }, () => frame(50, 0.01)),
      ...Array.from({ length: 10 }, () => frame(50, 0.5))
    ];
    const cut = speech.map((each) => chunker.push(each, true)).find((chunk) => chunk !== null);

    expect(cut).toHaveLength(600);
    expect(chunker.leadSamples).toBe(100);
    // What was held back at the cut follows on directly: no pre-roll.
    expect(chunker.flush()).toHaveLength(500);
    expect(chunker.leadSamples).toBe(0);
  });

  it('keeps nothing from before the speech by default', () => {
    const chunker = new SpeechChunker({ sampleRate: 1000, minSpeechMs: 100 });
    chunker.push(marked(0.01), false);
    for (const value of [0.5, 0.6]) chunker.push(marked(value), true);

    expect(marks(chunker.flush())).toEqual([0.5, 0.6]);
  });
});
