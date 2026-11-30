import { rms } from './vad';

export interface SpeechChunkerOptions {
  sampleRate: number;
  /** Force-emit a chunk once it reaches this length (default 30s). */
  maxDurationMs?: number;
  /** Discard chunks shorter than this on close (default 300ms). */
  minSpeechMs?: number;
  /**
   * Once a chunk is this long, end it at the next pause in the speech instead
   * of waiting for the VAD to call the utterance over. Off by default,
   * leaving only the VAD and `maxDurationMs` to end a chunk.
   */
  targetDurationMs?: number;
}

/** A frame this far under the chunk's average level is a gap in the speech… */
const PAUSE_RATIO = 0.2;
/** …and this much of it in a row is a pause between phrases, not a consonant. */
const PAUSE_MS = 160;
/** A pause is cut at once this much speech has followed it. */
const CONFIRM_MS = 500;

/**
 * Accumulates voiced frames into chunks for the ASR model, and decides where
 * one ends: when the VAD reports silence, when the max length is hit — or,
 * given a target duration, at the first pause after it.
 *
 * That last rule is what keeps subtitles close to the speech. A chunk is only
 * recognized once it has ended, so its first words are as old as the chunk is
 * long by the time they appear, and the VAD's idea of an ending (several
 * hundred ms of silence) can be a full sentence away: twenty seconds, for a
 * speaker who does not stop to breathe. Speakers do pause briefly between
 * phrases all the time, though, and a recognizer loses little when cut there.
 *
 * A pause is only cut at once the speaker has gone on for a while after it:
 * if the utterance ends first, it is emitted whole. Cutting "…했 | 고." would
 * leave a one-syllable chunk, and recognizers make things up from those. So
 * the audio after a cut is held back and opens the next chunk (`heldSamples`).
 * At the max length the same care applies: cut at a pause still waiting for
 * its confirmation, else at the quietest moment since the target.
 */
export class SpeechChunker {
  #frames: Float32Array[] = [];
  /** RMS level of each collected frame. */
  #levels: number[] = [];
  #length = 0;
  #levelSum = 0;
  /** Samples of unbroken quiet at the end of the collected audio. */
  #quietRun = 0;
  /** Where to cut (a frame count), once a pause past the target has been seen. */
  #cut: number | null = null;
  /** Samples of non-quiet audio since that pause. */
  #speechAfterCut = 0;
  readonly #maxSamples: number;
  readonly #minSamples: number;
  readonly #targetSamples: number;
  readonly #pauseSamples: number;
  readonly #confirmSamples: number;

  constructor(options: SpeechChunkerOptions) {
    const { sampleRate } = options;
    const samples = (ms: number) => Math.round((ms / 1000) * sampleRate);
    this.#maxSamples = samples(options.maxDurationMs ?? 30_000);
    this.#minSamples = samples(options.minSpeechMs ?? 300);
    this.#targetSamples =
      options.targetDurationMs === undefined
        ? Number.POSITIVE_INFINITY
        : samples(options.targetDurationMs);
    this.#pauseSamples = samples(PAUSE_MS);
    this.#confirmSamples = samples(CONFIRM_MS);
  }

  /**
   * Samples collected but not part of the chunk just emitted: the audio after
   * a cut, held for the next chunk. The emitted chunk ended this long ago.
   */
  get heldSamples(): number {
    return this.#length;
  }

  /** Push a frame with its VAD verdict; returns a chunk when one is ready. */
  push(frame: Float32Array, speech: boolean): Float32Array | null {
    // Silence: close an open segment, ignore otherwise.
    if (!speech) return this.flush();

    const level = rms(frame);
    const quiet =
      this.#frames.length > 0 && level < (this.#levelSum / this.#frames.length) * PAUSE_RATIO;
    this.#frames.push(frame);
    this.#levels.push(level);
    this.#length += frame.length;
    this.#levelSum += level;

    if (quiet) {
      this.#quietRun += frame.length;
      const pause = this.#quietRun >= this.#pauseSamples;
      if (this.#cut === null && pause && this.#length >= this.#targetSamples) {
        this.#cut = this.#frames.length;
        this.#speechAfterCut = 0;
      }
    } else {
      this.#quietRun = 0;
      this.#speechAfterCut += frame.length;
    }

    if (this.#cut !== null && this.#speechAfterCut >= this.#confirmSamples) {
      return this.#emit(this.#cut);
    }
    if (this.#length >= this.#maxSamples) return this.#emit(this.#cut ?? this.#quietestCut());
    return null;
  }

  /** Emit any in-progress chunk (e.g. when capture stops). */
  flush(): Float32Array | null {
    return this.#frames.length > 0 ? this.#emit(this.#frames.length) : null;
  }

  /**
   * With no pause to cut at: the frame count up to the quietest frame since
   * the target duration (the latest, among equals — so steady speech is cut
   * at the very end, like a plain length limit).
   */
  #quietestCut(): number {
    let best = this.#frames.length;
    let offset = this.#length;
    for (let i = this.#frames.length - 1; i >= 0 && offset >= this.#targetSamples; i--) {
      if (this.#levels[i] < this.#levels[best - 1]) best = i + 1;
      offset -= this.#frames[i].length;
    }
    return best;
  }

  /** Emit the first `count` frames as a chunk; the rest opens the next one. */
  #emit(count: number): Float32Array | null {
    const frames = this.#frames.slice(0, count);
    this.#frames = this.#frames.slice(count);
    this.#levels = this.#levels.slice(count);
    this.#length = this.#frames.reduce((sum, frame) => sum + frame.length, 0);
    this.#levelSum = this.#levels.reduce((sum, level) => sum + level, 0);
    this.#quietRun = 0;
    this.#cut = null;
    this.#speechAfterCut = 0;

    const total = frames.reduce((sum, frame) => sum + frame.length, 0);
    if (total < this.#minSamples) return null;

    const out = new Float32Array(total);
    let offset = 0;
    for (const frame of frames) {
      out.set(frame, offset);
      offset += frame.length;
    }
    return out;
  }
}
