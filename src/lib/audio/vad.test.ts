import { describe, expect, it } from 'vitest';
import { EnergyVad, rms } from './vad';

const loud = () => new Float32Array([0.5, -0.5, 0.5, -0.5]);
const quiet = () => new Float32Array([0, 0, 0, 0]);

describe('rms', () => {
  it('computes root-mean-square energy', () => {
    expect(rms(loud())).toBeCloseTo(0.5, 5);
    expect(rms(quiet())).toBe(0);
  });

  it('returns 0 for an empty frame', () => {
    expect(rms(new Float32Array(0))).toBe(0);
  });
});

describe('EnergyVad', () => {
  it('activates when energy crosses the threshold', () => {
    const vad = new EnergyVad({ threshold: 0.1, hangoverFrames: 2 });
    expect(vad.process(quiet())).toBe(false);
    expect(vad.process(loud())).toBe(true);
  });

  it('holds active through the hangover window then releases', () => {
    const vad = new EnergyVad({ threshold: 0.1, hangoverFrames: 2 });
    vad.process(loud());
    expect(vad.process(quiet())).toBe(true); // 1st trailing silence
    expect(vad.process(quiet())).toBe(true); // 2nd trailing silence
    expect(vad.process(quiet())).toBe(false); // hangover exhausted
  });

  it('re-arms the hangover on new speech', () => {
    const vad = new EnergyVad({ threshold: 0.1, hangoverFrames: 1 });
    vad.process(loud());
    vad.process(quiet());
    expect(vad.process(loud())).toBe(true);
    expect(vad.process(quiet())).toBe(true);
  });
});

describe('EnergyVad at other volumes', () => {
  /** A 512-sample (32ms) frame with the given RMS amplitude. */
  const frame = (level: number) => new Float32Array(512).fill(level);
  /** Feed the same level for a number of frames; returns the last verdict. */
  const feed = (vad: EnergyVad, level: number, frames: number) => {
    let active = false;
    for (let i = 0; i < frames; i++) active = vad.process(frame(level));
    return active;
  };
  /** A microphone's steady hiss: around 0.002, never quite the same twice. */
  const hiss = (vad: EnergyVad, frames: number) =>
    Array.from({ length: frames }, (_, i) => vad.process(frame(0.002 + 0.0003 * Math.sin(i))));
  // The app's tuning: 0.02 suits audio whose loud frames are around 0.2.
  const appVad = () => new EnergyVad({ threshold: 0.02, hangoverFrames: 2 });
  /** A VAD that has heard a second of speech peaking at `level`, then a pause. */
  const vadUsedTo = (level: number) => {
    const vad = appVad();
    feed(vad, 0, 10);
    feed(vad, level, 30);
    feed(vad, 0, 10);
    return vad;
  };

  it('hears speech played back far quieter than the threshold was tuned for', () => {
    // The video's volume turned down 20dB: speech peaks at 0.02 and mostly
    // sits well under the fixed 0.02 the VAD used to compare against.
    const vad = vadUsedTo(0.02);

    expect(vad.process(frame(0.006))).toBe(true);
    expect(feed(vad, 0.006, 60)).toBe(true);
  });

  it('scales what it takes for silence along with the speech', () => {
    const vad = vadUsedTo(0.02);
    feed(vad, 0.006, 10);

    // Room tone 30dB under the speech peaks: silence at any volume.
    expect(feed(vad, 0.0006, 3)).toBe(false);
  });

  it('never asks for more than the configured threshold, however loud the audio', () => {
    const vad = vadUsedTo(0.9);

    // 3% of the loudest frames, but above 0.02: speech before, speech now.
    expect(vad.process(frame(0.025))).toBe(true);
  });

  it('does not take steady background noise for speech', () => {
    // A microphone in a quiet room, nobody talking.
    expect(hiss(appVad(), 300)).not.toContain(true);
  });

  it('hears quiet speech over that noise within a third of a second', () => {
    const vad = appVad();
    hiss(vad, 300);

    expect(feed(vad, 0.012, 10)).toBe(true);
  });

  it('ignores a signal too faint to be anything but digital noise', () => {
    const vad = appVad();
    feed(vad, 0, 30);

    expect(feed(vad, 0.0002, 100)).toBe(false);
  });

  it('adapts when the audio gets quieter, over a few seconds of it', () => {
    /** Speech-like: syllables at `level` with a gap every quarter second. */
    const talk = (vad: EnergyVad, level: number, frames: number) => {
      let active = false;
      for (let i = 0; i < frames; i++) active = vad.process(frame(i % 8 === 7 ? 0 : level));
      return active;
    };
    const vad = vadUsedTo(0.5);
    // Right after a loud passage the full threshold still applies…
    expect(talk(vad, 0.006, 30)).toBe(false);

    // …but six seconds of the quieter audio reset the scale.
    expect(talk(vad, 0.006, 190)).toBe(true);
  });

  it('treats a level that never dips as the noise floor, not as speech', () => {
    // Five seconds without a single quieter frame is a hum, not a voice.
    const vad = vadUsedTo(0.02);

    expect(feed(vad, 0.006, 200)).toBe(false);
  });

  it('does not grow more sensitive during silence', () => {
    const vad = vadUsedTo(0.2);
    feed(vad, 0, 3000); // a minute and a half of nothing

    // Faint noise, 3% of the speech it heard: still not speech.
    expect(feed(vad, 0.006, 5)).toBe(false);
  });

  it('does not take faint noise before the first words for speech', () => {
    const vad = appVad();
    feed(vad, 0, 30);

    // Room tone at the start of a quiet video, before anyone speaks.
    expect(feed(vad, 0.0006, 15)).toBe(false);
  });

  it('finds the level of quiet audio within half a second of a cold start', () => {
    const vad = appVad();
    feed(vad, 0, 30);

    expect(feed(vad, 0.006, 16)).toBe(true);
  });

  it('starts from scratch after a reset', () => {
    const vad = vadUsedTo(0.5);
    vad.reset();
    feed(vad, 0, 10);

    // Cold-start speed again, not the slow fade of a known scale.
    expect(feed(vad, 0.006, 16)).toBe(true);
  });
});
