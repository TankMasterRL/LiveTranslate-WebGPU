import { describe, expect, it } from 'vitest';
import { CaptureFramer } from './capture-framer';

/** A render quantum (128 samples) filled with one value. */
const quantum = (value: number) => new Float32Array(128).fill(value);

describe('CaptureFramer', () => {
  it('re-cuts quanta already at the target rate into fixed-size frames', () => {
    const framer = new CaptureFramer({ inputRate: 16_000, targetRate: 16_000, frameSize: 512 });

    expect(framer.push(quantum(1))).toEqual([]);
    expect(framer.push(quantum(2))).toEqual([]);
    expect(framer.push(quantum(3))).toEqual([]);
    const [frame, ...rest] = framer.push(quantum(4));

    expect(rest).toEqual([]);
    expect(frame).toHaveLength(512);
    expect([frame[0], frame[128], frame[256], frame[511]]).toEqual([1, 2, 3, 4]);
  });

  it('resamples each quantum down to the target rate before framing', () => {
    const framer = new CaptureFramer({ inputRate: 48_000, targetRate: 16_000, frameSize: 512 });

    // 128 samples at 48kHz are ~43 at 16kHz, so the 12th quantum completes
    // the first 512-sample frame.
    const frames: Float32Array[] = [];
    for (let i = 0; i < 11; i++) frames.push(...framer.push(quantum(0.5)));
    expect(frames).toEqual([]);
    frames.push(...framer.push(quantum(0.5)));

    expect(frames).toHaveLength(1);
    expect(frames[0]).toHaveLength(512);
    expect(frames[0].every((sample) => sample === 0.5)).toBe(true);
  });

  it('drops the buffered remainder on reset', () => {
    const framer = new CaptureFramer({ inputRate: 16_000, targetRate: 16_000, frameSize: 256 });
    framer.push(quantum(9));
    framer.reset();

    expect(framer.push(quantum(1))).toEqual([]);
    const [frame] = framer.push(quantum(1));
    expect(frame.every((sample) => sample === 1)).toBe(true);
  });
});
