import { FrameAccumulator } from './frames';
import { resampleLinear } from './resample';

export interface CaptureFramerOptions {
  /** Sample rate of the incoming render quanta (the AudioContext's rate). */
  inputRate: number;
  /** Sample rate the VAD and ASR expect. */
  targetRate: number;
  /** Frame size in samples at the target rate. */
  frameSize: number;
}

/**
 * Turns the worklet's mono render quanta into fixed-size frames at the target
 * rate: each quantum is resampled on its own, then re-cut. This is all of
 * AudioCapture's signal path that does not need an AudioContext — kept apart
 * so a recording can be replayed through exactly what live capture does (see
 * replay/replay.ts).
 */
export class CaptureFramer {
  readonly #accumulator: FrameAccumulator;
  readonly #inputRate: number;
  readonly #targetRate: number;

  constructor(options: CaptureFramerOptions) {
    this.#inputRate = options.inputRate;
    this.#targetRate = options.targetRate;
    this.#accumulator = new FrameAccumulator(options.frameSize);
  }

  /** Feed one render quantum; returns every frame it completed. */
  push(quantum: Float32Array): Float32Array[] {
    return this.#accumulator.push(resampleLinear(quantum, this.#inputRate, this.#targetRate));
  }

  /** Discard any buffered remainder. */
  reset(): void {
    this.#accumulator.reset();
  }
}
