import { describe, expect, it } from 'vitest';
import { CohereFeatureExtractor, parseFrontend, type CohereFrontend } from './features';
import { COHERE } from './model';

const { nFft, nMels, winLength, hopLength } = COHERE;
const BINS = nFft / 2 + 1;

/** Deterministic pseudo-random numbers in [-1, 1). */
function noise(length: number, seed = 1): Float32Array {
  let state = seed;
  const out = new Float32Array(length);
  for (let i = 0; i < length; i++) {
    state = (Math.imul(state, 1_664_525) + 1_013_904_223) >>> 0;
    out[i] = state / 2 ** 31 - 1;
  }
  return out;
}

/** A synthetic frontend: a symmetric Hann window and triangular mel-ish filters. */
function syntheticFrontend(): CohereFrontend {
  const window = new Float32Array(winLength);
  for (let n = 0; n < winLength; n++) {
    window[n] = 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / (winLength - 1));
  }
  const melFilters = new Float32Array(nMels * BINS);
  for (let m = 0; m < nMels; m++) {
    const center = 1 + Math.round((m * (BINS - 3)) / (nMels - 1));
    for (let k = center - 2; k <= center + 2; k++) {
      melFilters[m * BINS + k] = 1 - Math.abs(k - center) / 3;
    }
  }
  return { window, melFilters };
}

/**
 * The reference algorithm (transformers' CohereAsrFeatureExtractor, without
 * its dither), written the slow and obvious way: a direct DFT per frame of
 * the zero-padded, centered signal, with the window centered in the FFT.
 */
function referenceFeatures(samples: Float32Array, frontend: CohereFrontend) {
  const n = samples.length;
  const emphasized = new Float64Array(n);
  emphasized[0] = samples[0];
  for (let i = 1; i < n; i++) emphasized[i] = samples[i] - COHERE.preemphasis * samples[i - 1];
  const frames = 1 + Math.floor(n / hopLength);
  const valid = Math.floor(n / hopLength);
  const windowOffset = (nFft - winLength) / 2;
  const logMel: number[][] = [];
  for (let f = 0; f < frames; f++) {
    const power = new Float64Array(BINS);
    for (let k = 0; k < BINS; k++) {
      let re = 0;
      let im = 0;
      for (let j = 0; j < nFft; j++) {
        const t = f * hopLength - nFft / 2 + j;
        const w =
          j >= windowOffset && j < windowOffset + winLength ? frontend.window[j - windowOffset] : 0;
        const x = t >= 0 && t < n ? emphasized[t] * w : 0;
        re += x * Math.cos((2 * Math.PI * k * j) / nFft);
        im -= x * Math.sin((2 * Math.PI * k * j) / nFft);
      }
      power[k] = re * re + im * im;
    }
    const row: number[] = [];
    for (let m = 0; m < nMels; m++) {
      let acc = 0;
      for (let k = 0; k < BINS; k++) acc += frontend.melFilters[m * BINS + k] * power[k];
      row.push(Math.log(acc + COHERE.logGuard));
    }
    logMel.push(row);
  }
  const out = new Float64Array(frames * nMels);
  for (let m = 0; m < nMels; m++) {
    let mean = 0;
    for (let f = 0; f < valid; f++) mean += logMel[f][m];
    mean /= valid;
    let variance = 0;
    for (let f = 0; f < valid; f++) variance += (logMel[f][m] - mean) ** 2;
    const std = Math.sqrt(variance / (valid - 1));
    for (let f = 0; f < valid; f++) {
      out[f * nMels + m] = (logMel[f][m] - mean) / (std + COHERE.normEpsilon);
    }
  }
  return { features: out, frames, valid };
}

describe('parseFrontend', () => {
  it('splits frontend.f32 into the 400-point window and the 128×257 mel matrix', () => {
    const floats = new Float32Array(winLength + nMels * BINS);
    floats[0] = 0.25;
    floats[winLength - 1] = 0.5;
    floats[winLength] = 0.75;
    floats[floats.length - 1] = 1;
    const frontend = parseFrontend(new Uint8Array(floats.buffer));
    expect(frontend.window).toHaveLength(winLength);
    expect(frontend.melFilters).toHaveLength(nMels * BINS);
    expect([frontend.window[0], frontend.window[winLength - 1]]).toEqual([0.25, 0.5]);
    expect([frontend.melFilters[0], frontend.melFilters.at(-1)]).toEqual([0.75, 1]);
  });

  it('rejects a file of the wrong size rather than misreading it', () => {
    expect(() => parseFrontend(new Uint8Array(400 * 4))).toThrow(/frontend/i);
  });

  it('reads a buffer that does not start at offset 0', () => {
    const floats = new Float32Array(1 + winLength + nMels * BINS);
    floats[1] = 0.125;
    const view = new Uint8Array(floats.buffer, 4);
    expect(parseFrontend(view).window[0]).toBe(0.125);
  });
});

describe('CohereFeatureExtractor', () => {
  const frontend = syntheticFrontend();
  const extractor = new CohereFeatureExtractor(frontend);

  it('makes one frame per hop plus the padded frame, and masks the padded one', () => {
    const result = extractor.extract(noise(16_000));
    expect(result.frames).toBe(101);
    expect(result.validFrames).toBe(100);
    expect(result.features).toHaveLength(101 * nMels);
    expect(Array.from(result.features.subarray(100 * nMels)).every((v) => v === 0)).toBe(true);
  });

  it('normalizes each mel bin to zero mean and unit sample deviation over the valid frames', () => {
    const { features, validFrames } = extractor.extract(noise(8_000, 7));
    for (const m of [0, 40, 127]) {
      let mean = 0;
      for (let f = 0; f < validFrames; f++) mean += features[f * nMels + m];
      mean /= validFrames;
      let variance = 0;
      for (let f = 0; f < validFrames; f++) variance += (features[f * nMels + m] - mean) ** 2;
      expect(mean).toBeCloseTo(0, 4);
      expect(Math.sqrt(variance / (validFrames - 1))).toBeCloseTo(1, 3);
    }
  });

  it('matches the reference algorithm: zero-padded centered frames, window centered in the FFT', () => {
    // Short enough for a direct DFT, long enough that the edge frames (where
    // zero padding vs reflection would differ) are a big share of the stats.
    const samples = noise(1_000, 3);
    const expected = referenceFeatures(samples, frontend);
    const actual = extractor.extract(samples);
    expect(actual.frames).toBe(expected.frames);
    expect(actual.validFrames).toBe(expected.valid);
    let worst = 0;
    for (let i = 0; i < expected.features.length; i++) {
      worst = Math.max(worst, Math.abs(actual.features[i] - expected.features[i]));
    }
    expect(worst).toBeLessThan(1e-3);
  });

  it('is deterministic (no dither)', () => {
    const samples = noise(4_000, 11);
    expect(extractor.extract(samples).features).toEqual(extractor.extract(samples).features);
  });

  it('gives no frames for audio too short to normalize (under two hops)', () => {
    expect(extractor.extract(new Float32Array(0)).frames).toBe(0);
    expect(extractor.extract(noise(319)).frames).toBe(0);
    expect(extractor.extract(noise(320)).validFrames).toBe(2);
  });

  it('keeps digital silence finite', () => {
    const { features } = extractor.extract(new Float32Array(3_200));
    expect(Array.from(features).every(Number.isFinite)).toBe(true);
  });
});
