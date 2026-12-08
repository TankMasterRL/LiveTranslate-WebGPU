import { fftInPlace } from '../nemotron/features';
import { COHERE } from './model';

/**
 * Log-mel features for Cohere Transcribe 2, matching transformers'
 * CohereAsrFeatureExtractor (the reference the ONNX export was validated
 * against): 16kHz mono in, pre-emphasis 0.97 keeping the first sample, then
 * torch.stft-style frames — centered, zero-padded by nFft/2 on both sides
 * (pad_mode "constant", unlike NeMo's reflect padding that Nemotron uses),
 * the 400-point symmetric Hann window centered in a 512-point FFT — power
 * spectrum through the mel matrix, natural log with a 2^-24 guard, and each
 * mel bin normalized by its mean and sample standard deviation over the
 * utterance's valid frames.
 *
 * The window and mel matrix are not rebuilt here: the export ships them as
 * frontend.f32, the exact tables its reference ran with.
 *
 * The reference also adds 1e-5 dither, seeded per utterance through torch's
 * generator. It is skipped: at -100dBFS it is far below any captured audio,
 * and inference stays deterministic for tests (the Nemotron convention).
 */

export interface CohereFrontend {
  /** The 400-point window (nonperiodic Hann). */
  window: Float32Array;
  /** The mel filterbank, row-major [nMels, nFft/2 + 1]. */
  melFilters: Float32Array;
}

/** frontend.f32: little-endian float32 window, then the mel matrix. */
export function parseFrontend(bytes: Uint8Array): CohereFrontend {
  const { winLength, nMels, nFft } = COHERE;
  const expected = winLength + nMels * (nFft / 2 + 1);
  if (bytes.byteLength !== expected * 4) {
    throw new Error(
      `Unexpected Cohere frontend file: ${bytes.byteLength} bytes, expected ${expected * 4}.`
    );
  }
  // Copy: the bytes may sit at an offset that is not 4-byte aligned.
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const floats = new Float32Array(expected);
  for (let i = 0; i < expected; i++) floats[i] = view.getFloat32(i * 4, true);
  return { window: floats.subarray(0, winLength), melFilters: floats.subarray(winLength) };
}

export interface CohereFeatures {
  /** Row-major [frames, nMels]; the padded frame is zero. */
  features: Float32Array;
  /** Rows in `features`: one per hop, plus the padded frame. */
  frames: number;
  /** Rows the encoder attends to (its attention mask). */
  validFrames: number;
}

/** A mel filter's non-zero span, so each frame skips the zeros. */
interface FilterSpan {
  start: number;
  weights: Float32Array;
}

export class CohereFeatureExtractor {
  readonly #window: Float32Array;
  readonly #filters: FilterSpan[];

  constructor(frontend: CohereFrontend) {
    const { nFft, winLength, nMels } = COHERE;
    const bins = nFft / 2 + 1;
    // torch.stft pads a window shorter than nFft equally on both sides.
    this.#window = new Float32Array(nFft);
    this.#window.set(frontend.window, (nFft - winLength) >> 1);
    this.#filters = [];
    for (let m = 0; m < nMels; m++) {
      const row = frontend.melFilters.subarray(m * bins, (m + 1) * bins);
      let start = 0;
      while (start < bins && row[start] === 0) start++;
      let end = bins;
      while (end > start && row[end - 1] === 0) end--;
      this.#filters.push({ start, weights: row.slice(start, end) });
    }
  }

  extract(samples: Float32Array): CohereFeatures {
    const { nFft, hopLength, nMels, preemphasis, logGuard, normEpsilon } = COHERE;
    // The reference's attention mask: floor((N + 2·nFft/2 − nFft) / hop).
    const validFrames = Math.floor(samples.length / hopLength);
    // Normalizing divides by validFrames − 1; anything shorter is not speech.
    if (validFrames < 2) return { features: new Float32Array(0), frames: 0, validFrames: 0 };
    const frames = validFrames + 1;

    const n = samples.length;
    const emphasized = new Float32Array(n);
    emphasized[0] = samples[0];
    for (let i = 1; i < n; i++) emphasized[i] = samples[i] - preemphasis * samples[i - 1];

    const features = new Float32Array(frames * nMels);
    const re = new Float32Array(nFft);
    const im = new Float32Array(nFft);
    const power = new Float32Array(nFft / 2 + 1);
    const half = nFft >> 1;
    // The padded frame stays zero: the reference zeroes every masked row.
    for (let f = 0; f < validFrames; f++) {
      const start = f * hopLength - half;
      for (let k = 0; k < nFft; k++) {
        const t = start + k;
        re[k] = t >= 0 && t < n ? emphasized[t] * this.#window[k] : 0;
        im[k] = 0;
      }
      fftInPlace(re, im);
      for (let k = 0; k < power.length; k++) power[k] = re[k] * re[k] + im[k] * im[k];
      const row = f * nMels;
      for (let m = 0; m < nMels; m++) {
        const { start: bin, weights } = this.#filters[m];
        let acc = 0;
        for (let k = 0; k < weights.length; k++) acc += weights[k] * power[bin + k];
        features[row + m] = Math.log(acc + logGuard);
      }
    }

    for (let m = 0; m < nMels; m++) {
      let mean = 0;
      for (let f = 0; f < validFrames; f++) mean += features[f * nMels + m];
      mean /= validFrames;
      let variance = 0;
      for (let f = 0; f < validFrames; f++) {
        const d = features[f * nMels + m] - mean;
        variance += d * d;
      }
      const scale = 1 / (Math.sqrt(variance / (validFrames - 1)) + normEpsilon);
      for (let f = 0; f < validFrames; f++) {
        features[f * nMels + m] = (features[f * nMels + m] - mean) * scale;
      }
    }
    return { features, frames, validFrames };
  }
}
