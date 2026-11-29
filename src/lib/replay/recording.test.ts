import { describe, expect, it } from 'vitest';
import { rms } from '../audio/vad';
import { composeRecording, speechBounds } from './recording';

const RATE = 16_000;

/** `ms` of a 200Hz tone at `amplitude` (0 = silence). */
function tone(ms: number, amplitude: number): Float32Array {
  const out = new Float32Array((ms / 1000) * RATE);
  for (let i = 0; i < out.length; i++)
    out[i] = amplitude * Math.sin((2 * Math.PI * 200 * i) / RATE);
  return out;
}

function concat(...parts: Float32Array[]): Float32Array {
  const out = new Float32Array(parts.reduce((sum, part) => sum + part.length, 0));
  let offset = 0;
  for (const part of parts) {
    out.set(part, offset);
    offset += part.length;
  }
  return out;
}

describe('speechBounds', () => {
  it('finds where the speech sits inside a clip padded with near-silence', () => {
    const clip = concat(tone(500, 0.001), tone(1000, 0.3), tone(300, 0.001));
    const bounds = speechBounds(clip, RATE);

    expect(bounds.startMs).toBeCloseTo(500, -2);
    expect(bounds.endMs).toBeCloseTo(1500, -2);
  });

  it('spans the whole clip when it is speech throughout', () => {
    expect(speechBounds(tone(400, 0.2), RATE)).toEqual({ startMs: 0, endMs: 400 });
  });

  it('reports an empty span for digital silence', () => {
    expect(speechBounds(new Float32Array(RATE), RATE)).toEqual({ startMs: 0, endMs: 0 });
  });
});

describe('composeRecording', () => {
  const clips = [
    { id: 'a', text: '첫 번째', samples: concat(tone(200, 0), tone(1000, 0.4), tone(100, 0)) },
    { id: 'b', text: '두 번째', samples: tone(500, 0.004) }
  ];

  it('lays the clips on one timeline, separated by the requested silences', () => {
    const recording = composeRecording(clips, {
      sampleRate: RATE,
      leadInMs: 1000,
      gapsMs: [750],
      tailMs: 500
    });

    // 1000 lead-in + 1300 clip + 750 gap + 500 clip + 500 tail.
    expect(recording.samples).toHaveLength((4050 / 1000) * RATE);
    expect(recording.sampleRate).toBe(RATE);
    expect(recording.utterances.map((u) => [u.id, u.text])).toEqual([
      ['a', '첫 번째'],
      ['b', '두 번째']
    ]);
  });

  it('references each utterance by its speech span, not by the padded clip', () => {
    const { utterances } = composeRecording(clips, {
      sampleRate: RATE,
      leadInMs: 1000,
      gapsMs: [750],
      tailMs: 0
    });

    expect(utterances[0].startMs).toBeCloseTo(1200, -2);
    expect(utterances[0].endMs).toBeCloseTo(2200, -2);
    expect(utterances[1].startMs).toBeCloseTo(3050, -2);
    expect(utterances[1].endMs).toBeCloseTo(3550, -2);
  });

  it('levels the clips to one loudness, as a mastered video would be', () => {
    const recording = composeRecording(clips, {
      sampleRate: RATE,
      leadInMs: 0,
      gapsMs: [0],
      tailMs: 0,
      targetRms: 0.1
    });
    const speech = (index: number) => {
      const { startMs, endMs } = recording.utterances[index];
      return recording.samples.subarray((startMs / 1000) * RATE, (endMs / 1000) * RATE);
    };

    expect(rms(speech(0))).toBeCloseTo(0.1, 2);
    expect(rms(speech(1))).toBeCloseTo(0.1, 2);
  });

  it('takes the speech span from the clip when it is known, over the loudness guess', () => {
    // A clip that opens with a loud click the heuristic would call speech.
    const samples = concat(tone(100, 0.5), tone(400, 0), tone(1000, 0.3));
    const { utterances } = composeRecording(
      [{ id: 'a', text: '딸깍', samples, speechMs: [500, 1500] as const }],
      { sampleRate: RATE, leadInMs: 1000, gapsMs: [], tailMs: 0 }
    );

    expect(utterances[0]).toMatchObject({ startMs: 1500, endMs: 2500 });
  });

  it('reuses the last gap when there are more clips than gaps', () => {
    const three = [...clips, { id: 'c', text: '세 번째', samples: tone(500, 0.2) }];
    const recording = composeRecording(three, {
      sampleRate: RATE,
      leadInMs: 0,
      gapsMs: [100],
      tailMs: 0
    });

    expect(recording.samples).toHaveLength(((1300 + 100 + 500 + 100 + 500) / 1000) * RATE);
  });
});
