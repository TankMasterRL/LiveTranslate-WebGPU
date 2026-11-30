/** A voice-activity detector: feed frames, get a speech/silence verdict. */
export interface Vad {
  process(frame: Float32Array): boolean;
  reset(): void;
}

/** Selectable VAD engines in the UI. */
export type VadEngineKind = 'energy' | 'silero';

/** Root-mean-square amplitude of a frame (0 for an empty frame). */
export function rms(frame: Float32Array): number {
  if (frame.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < frame.length; i++) sum += frame[i] * frame[i];
  return Math.sqrt(sum / frame.length);
}

export interface EnergyVadOptions {
  /**
   * RMS amplitude at or above which a frame always counts as speech. Tuned
   * for audio at `referenceLevel`; quieter audio is held to a proportionally
   * lower threshold, louder audio never to a higher one.
   */
  threshold?: number;
  /** Frames of silence tolerated before speech is considered ended. */
  hangoverFrames?: number;
  /**
   * RMS of the loud frames in the audio `threshold` was tuned for — about
   * 0.2 for the speech of a normally mastered video at full player volume.
   */
  referenceLevel?: number;
}

/** A frame under this is digital noise, never sound, whatever the volume. */
const MIN_THRESHOLD = 0.0005;
/** Sound has to stand this far above the noise floor (about 10dB)… */
const NOISE_RATIO = 3;
/** …which is the quietest frame of the last 5s. */
const FLOOR_WINDOW_FRAMES = 156;
/** The loudest recent frame sets the scale; it halves over 2s of quieter sound. */
const SCALE_DECAY = 0.5 ** (1 / 62);
/** Before any audio has set the scale, the assumed one halves every 250ms of sound. */
const UNKNOWN_SCALE_DECAY = 0.5 ** (1 / 8);

/** The smallest of the last `size` values pushed (a monotonic queue: O(1) amortized). */
class WindowMinimum {
  readonly #size: number;
  #queue: Array<{ index: number; value: number }> = [];
  #count = 0;

  constructor(size: number) {
    this.#size = size;
  }

  push(value: number): number {
    while (this.#queue.length > 0 && this.#queue[this.#queue.length - 1].value >= value) {
      this.#queue.pop();
    }
    this.#queue.push({ index: this.#count++, value });
    if (this.#queue[0].index <= this.#count - 1 - this.#size) this.#queue.shift();
    return this.#queue[0].value;
  }

  clear(): void {
    this.#queue = [];
    this.#count = 0;
  }
}

/**
 * Energy-based voice activity detector with a hangover tail, mirroring the
 * adaptive-silence idea in LiveTranslate's VAD.
 *
 * The threshold follows the audio's volume. Tab capture records at the
 * player's volume and a microphone at whatever distance the speaker sits, so
 * a fixed RMS threshold only suits one loudness: turn a video down 20dB and
 * four fifths of its speech fall under it for good. So the configured
 * threshold is a ceiling, and under it a frame is speech when it is loud
 * *for this audio* — the same fraction of the scale (the loudest recent
 * frame) that `threshold` is of `referenceLevel`. Scale everything down and
 * the verdicts stay the same; and since the threshold only ever comes down
 * from the configured value, nothing that counted as speech before stops
 * counting.
 *
 * Three rules keep the lowered threshold honest:
 * - A frame must also stand well above the noise floor (the quietest frame
 *   of the last few seconds), or a microphone's steady hiss would become
 *   speech as soon as nobody is talking.
 * - The scale shrinks only while there is sound quieter than it. Silence
 *   says nothing about the volume, so a pause does not make the VAD jumpy.
 * - Until some audio has set the scale it is assumed to be `referenceLevel`,
 *   and that assumption gives way within a fraction of a second of quieter
 *   sound — faint noise before the first words is not taken for speech, at
 *   the cost of the first few hundred ms when a session opens on quiet audio.
 */
export class EnergyVad implements Vad {
  readonly #threshold: number;
  readonly #referenceLevel: number;
  readonly #relative: number;
  readonly #hangoverFrames: number;
  readonly #floor = new WindowMinimum(FLOOR_WINDOW_FRAMES);
  #scale: number;
  /** Whether real audio, not the opening assumption, set the scale. */
  #scaleKnown = false;
  #countdown = 0;
  #active = false;

  constructor(options: EnergyVadOptions = {}) {
    this.#threshold = options.threshold ?? 0.01;
    this.#referenceLevel = options.referenceLevel ?? 0.2;
    this.#relative = this.#threshold / this.#referenceLevel;
    this.#hangoverFrames = options.hangoverFrames ?? 8;
    this.#scale = this.#referenceLevel;
  }

  /** Feed one frame; returns whether speech is currently active. */
  process(frame: Float32Array): boolean {
    const level = rms(frame);
    const audible = Math.max(this.#floor.push(level) * NOISE_RATIO, MIN_THRESHOLD);
    if (level >= this.#scale) {
      this.#scale = level;
      this.#scaleKnown = true;
    } else if (level >= audible) {
      this.#scale *= this.#scaleKnown ? SCALE_DECAY : UNKNOWN_SCALE_DECAY;
      if (level >= this.#scale) this.#scaleKnown = true;
      this.#scale = Math.max(this.#scale, level);
    }
    const threshold = Math.min(this.#threshold, Math.max(this.#scale * this.#relative, audible));

    if (level >= threshold) {
      this.#active = true;
      this.#countdown = this.#hangoverFrames;
    } else {
      this.#active = this.#countdown > 0;
      if (this.#countdown > 0) this.#countdown--;
    }
    return this.#active;
  }

  get active(): boolean {
    return this.#active;
  }

  reset(): void {
    this.#countdown = 0;
    this.#active = false;
    this.#scale = this.#referenceLevel;
    this.#scaleKnown = false;
    this.#floor.clear();
  }
}
