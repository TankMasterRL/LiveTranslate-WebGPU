import { describe, expect, it } from 'vitest';
import type { AsrResult } from '../asr/transcript';
import { EnergyVad, rms, type Vad } from '../audio/vad';
import type { AsrEngine } from '../pipeline.svelte';
import { replayRecording, type ReplayOptions } from './replay';

const RATE = 16_000;
const FRAME_MS = 32; // 512 samples at 16kHz

/** `frames` × 32ms of a 200Hz tone at `amplitude` (0 = silence). */
function tone(frames: number, amplitude: number, sampleRate = RATE): Float32Array {
  const out = new Float32Array(Math.round((frames * FRAME_MS * sampleRate) / 1000));
  for (let i = 0; i < out.length; i++)
    out[i] = amplitude * Math.sin((2 * Math.PI * 200 * i) / sampleRate);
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

const asrOf = (transcribe: (audio: Float32Array) => Promise<AsrResult> | AsrResult): AsrEngine => ({
  load: async () => {},
  transcribe: async (audio) => transcribe(audio)
});

/** Two frames of hangover: speech ending at frame N closes its chunk on frame N+2. */
function options(samples: Float32Array, overrides: Partial<ReplayOptions> = {}): ReplayOptions {
  return {
    audio: { samples, sampleRate: RATE },
    asr: asrOf(() => ({ text: 'hello' })),
    vad: new EnergyVad({ threshold: 0.01, hangoverFrames: 2 }),
    chunkerOptions: { sampleRate: RATE, minSpeechMs: 100 },
    ...overrides
  };
}

describe('replayRecording', () => {
  it('runs a recording through the pipeline and traces the utterance and its cue', async () => {
    // Speech in frames 32–95; the hangover keeps frames 96–97 and frame 98
    // closes the chunk, so it is emitted once 99 frames have played.
    const samples = concat(tone(32, 0), tone(64, 0.3), tone(32, 0));

    const trace = await replayRecording(options(samples));

    expect(trace.durationMs).toBe(128 * FRAME_MS);
    expect(trace.utterances).toHaveLength(1);
    expect(trace.utterances[0]).toMatchObject({
      startMs: 32 * FRAME_MS,
      endMs: 98 * FRAME_MS,
      emittedMs: 99 * FRAME_MS,
      startedMs: 99 * FRAME_MS,
      completedMs: 99 * FRAME_MS,
      text: 'hello'
    });
    expect(trace.utterances[0].audio).toHaveLength(66 * 512);
    expect(trace.cues).toHaveLength(1);
    // The pipeline backdates the cue from the emission, one frame late.
    expect(trace.cues[0]).toMatchObject({
      text: 'hello',
      startMs: 33 * FRAME_MS,
      committedMs: 99 * FRAME_MS
    });
    expect(trace.error).toBeNull();
  });

  it('hands the recognizer the audio the pipeline chunked, not a detached buffer', async () => {
    const heard: number[] = [];
    const asr = asrOf((audio) => {
      heard.push(audio.length, rms(audio));
      return { text: 'ok' };
    });

    await replayRecording(options(concat(tone(8, 0), tone(32, 0.3), tone(8, 0)), { asr }));

    expect(heard[0]).toBe(34 * 512);
    expect(heard[1]).toBeGreaterThan(0.1);
  });

  it('models recognizer latency on the media clock, one utterance at a time', async () => {
    // Utterances are emitted after frames 51 and 115; each takes 3s to
    // recognize, so the second waits for the first to finish.
    const samples = concat(tone(16, 0), tone(32, 0.3), tone(32, 0), tone(32, 0.3), tone(128, 0));

    const trace = await replayRecording(options(samples, { asrLatencyMs: () => 3000 }));

    const [first, second] = trace.utterances;
    expect(first).toMatchObject({
      emittedMs: 51 * FRAME_MS,
      startedMs: 51 * FRAME_MS,
      completedMs: 51 * FRAME_MS + 3000
    });
    expect(second).toMatchObject({
      emittedMs: 115 * FRAME_MS,
      startedMs: 51 * FRAME_MS + 3000,
      completedMs: 51 * FRAME_MS + 6000
    });
    expect(trace.cues.map((cue) => cue.committedMs)).toEqual([
      51 * FRAME_MS + 3000,
      51 * FRAME_MS + 6000
    ]);
  });

  it('scales the modelled latency with the length of the audio', async () => {
    const samples = concat(tone(8, 0), tone(100, 0.3), tone(8, 0));

    const trace = await replayRecording(
      options(samples, { asrLatencyMs: (audioMs) => audioMs / 2 })
    );

    const [utterance] = trace.utterances;
    expect(utterance.completedMs - utterance.startedMs).toBe((102 * FRAME_MS) / 2);
  });

  it('flushes speech still open when the recording ends, and waits out its recognition', async () => {
    const samples = concat(tone(8, 0), tone(32, 0.3));

    const trace = await replayRecording(options(samples, { asrLatencyMs: () => 1000 }));

    expect(trace.utterances).toHaveLength(1);
    expect(trace.utterances[0]).toMatchObject({
      startMs: 8 * FRAME_MS,
      endMs: 40 * FRAME_MS,
      emittedMs: 40 * FRAME_MS
    });
    expect(trace.cues[0].committedMs).toBe(40 * FRAME_MS + 1000);
    expect(trace.endedMs).toBe(40 * FRAME_MS + 1000);
  });

  it('places a chunk cut at the length cap exactly, with no gap to the next', async () => {
    const samples = concat(tone(4, 0), tone(60, 0.3), tone(8, 0));

    const trace = await replayRecording(
      options(samples, {
        chunkerOptions: { sampleRate: RATE, minSpeechMs: 100, maxDurationMs: 25 * FRAME_MS }
      })
    );

    expect(trace.utterances.map((u) => [u.startMs, u.endMs])).toEqual([
      [4 * FRAME_MS, 29 * FRAME_MS],
      [29 * FRAME_MS, 54 * FRAME_MS],
      [54 * FRAME_MS, 66 * FRAME_MS]
    ]);
  });

  it('places a chunk cut at a pause where its audio was, though it is emitted later', async () => {
    // 3s of speech, a 192ms pause, 1s more: the chunker cuts in the pause
    // once 500ms of speech (16 frames) have followed it.
    const samples = concat(tone(4, 0), tone(94, 0.3), tone(6, 0.0005), tone(32, 0.3), tone(8, 0));

    const trace = await replayRecording(
      options(samples, {
        vad: new EnergyVad({ threshold: 0.01, hangoverFrames: 8 }),
        chunkerOptions: { sampleRate: RATE, minSpeechMs: 100, targetDurationMs: 2000 }
      })
    );

    // The pause is confirmed on its fifth frame (160ms), so the first chunk
    // is frames 4–102; the rest opens the second, which the VAD's hangover
    // keeps open to the end of the recording.
    expect(trace.utterances.map((u) => [u.startMs, u.endMs, u.emittedMs])).toEqual([
      [4 * FRAME_MS, 103 * FRAME_MS, 120 * FRAME_MS],
      [103 * FRAME_MS, 144 * FRAME_MS, 144 * FRAME_MS]
    ]);
    expect(trace.cues[0]).toMatchObject({ startMs: 4 * FRAME_MS, committedMs: 120 * FRAME_MS });
  });

  it('never overlaps real recognizer runs, however slow they are', async () => {
    let running = 0;
    let peak = 0;
    const asr = asrOf(async () => {
      peak = Math.max(peak, ++running);
      await new Promise((resolve) => setTimeout(resolve, 5));
      running--;
      return { text: 'slow' };
    });
    const samples = concat(tone(4, 0), tone(8, 0.3), tone(4, 0), tone(8, 0.3), tone(4, 0));

    const trace = await replayRecording(options(samples, { asr }));

    expect(trace.utterances).toHaveLength(2);
    expect(peak).toBe(1);
    expect(trace.utterances[0].wallMs).toBeGreaterThanOrEqual(4);
  });

  it('records a recognizer failure on its utterance and keeps going', async () => {
    let calls = 0;
    const asr = asrOf(() => {
      if (++calls === 1) throw new Error('decoder exploded');
      return { text: 'second' };
    });
    const samples = concat(tone(4, 0), tone(8, 0.3), tone(4, 0), tone(8, 0.3), tone(4, 0));

    const trace = await replayRecording(options(samples, { asr }));

    expect(trace.utterances.map((u) => u.error)).toEqual(['decoder exploded', null]);
    expect(trace.cues.map((cue) => cue.text)).toEqual(['second']);
    expect(trace.error).toBe('decoder exploded');
  });

  it('lets an asynchronous VAD catch up between frames, as real-time capture would', async () => {
    // Like SileroVad: the verdict for a frame only lands after async work.
    let pending = 0;
    let active = false;
    const vad: Vad = {
      process(frame) {
        const speech = rms(frame) > 0.01;
        pending++;
        setTimeout(() => {
          active = speech;
          pending--;
        }, 1);
        return active;
      },
      reset() {
        active = false;
      }
    };
    const settle = async () => {
      while (pending > 0) await new Promise((resolve) => setTimeout(resolve, 1));
    };

    const trace = await replayRecording(
      options(concat(tone(4, 0), tone(16, 0.3), tone(4, 0)), { vad, settle })
    );

    // One frame of lag at each edge: the chunk is frames 5–20.
    expect(trace.utterances).toHaveLength(1);
    expect(trace.utterances[0].audio).toHaveLength(16 * 512);
    expect(trace.utterances[0]).toMatchObject({ startMs: 5 * FRAME_MS, endMs: 21 * FRAME_MS });
  });

  it('replays recordings at other sample rates through the capture framer', async () => {
    const samples = concat(tone(32, 0, 48_000), tone(64, 0.3, 48_000), tone(32, 0, 48_000));

    const trace = await replayRecording(
      options(samples, { audio: { samples, sampleRate: 48_000 } })
    );

    expect(trace.durationMs).toBe(128 * FRAME_MS);
    expect(trace.utterances).toHaveLength(1);
    expect(trace.utterances[0].startMs / 1000).toBeCloseTo(1.02, 1);
    expect(trace.utterances[0].audio.length / RATE).toBeCloseTo(2.1, 1);
  });

  it('commits translated cues once the modelled translation latency has passed', async () => {
    const samples = concat(tone(8, 0), tone(32, 0.3), tone(32, 0));

    const trace = await replayRecording(
      options(samples, {
        translator: { translate: async (text) => `${text}, translated` },
        translationLatencyMs: () => 500
      })
    );

    expect(trace.cues).toHaveLength(1);
    expect(trace.cues[0]).toMatchObject({
      text: 'hello',
      translation: 'hello, translated',
      committedMs: 43 * FRAME_MS + 500
    });
  });

  it('fails loudly when the pipeline cannot start', async () => {
    const asr: AsrEngine = {
      load: async () => {
        throw new Error('weights missing');
      },
      transcribe: async () => ({ text: '' })
    };

    await expect(replayRecording(options(tone(4, 0), { asr }))).rejects.toThrow(/weights missing/);
  });
});
