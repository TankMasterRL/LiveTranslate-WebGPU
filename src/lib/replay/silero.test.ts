import { describe, expect, it } from 'vitest';
import type { SileroSession } from '../audio/silero-vad';
import { createSettlingSileroVad } from './silero';

const tick = () => new Promise((resolve) => setImmediate(resolve));

/** A session that takes a few milliseconds and calls any non-silent frame speech. */
const slowSession: SileroSession = {
  async run(frame, state) {
    await new Promise((resolve) => setTimeout(resolve, 3));
    // The window is [64 samples of context | 512 fresh samples].
    return { probability: frame.subarray(64).some((sample) => sample !== 0) ? 0.9 : 0.1, state };
  }
};

describe('createSettlingSileroVad', () => {
  it('settles only once the queued inference has been applied to the VAD', async () => {
    const { vad, settle } = createSettlingSileroVad(slowSession, { hangoverFrames: 0 });

    // The verdict for a frame is only visible to the next one — but with a
    // settle in between it is always there, however slow the inference.
    expect(vad.process(new Float32Array(512).fill(0.5))).toBe(false);
    await tick();
    await settle();
    expect(vad.process(new Float32Array(512))).toBe(true);
    await tick();
    await settle();
    expect(vad.process(new Float32Array(512))).toBe(false);
  });

  it('settles immediately when nothing is running', async () => {
    const { settle } = createSettlingSileroVad(slowSession);

    await expect(settle()).resolves.toBeUndefined();
  });
});
