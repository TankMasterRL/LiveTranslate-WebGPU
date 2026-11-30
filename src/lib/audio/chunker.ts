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
  /**
   * Open each chunk with this much of the audio from just before the VAD
   * fired (default 0: start at the frame the VAD fired on).
   */
  preRollMs?: number;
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
 *
 * Where a chunk begins needs care too. A VAD only fires once a sound is well
 * under way — a frame late by construction for Silero, a quarter of a second
 * late on quiet audio — and a chunk that starts there has lost the opening
 * consonant of its first word, which the recognizer then gets wrong. With a
 * pre-roll the chunker remembers the last moments of what the VAD called
 * silence and opens the chunk with them. That lead is not speech: the target
 * duration, the pause level and the minimum length are measured without it.
 * Only the maximum counts it, being a limit on what the recognizer is given.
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
  /** The latest frames the VAD called silence, since the last chunk closed. */
  #recent: Float32Array[] = [];
  #recentLength = 0;
  /** The pre-roll the open chunk will start with. */
  #lead: Float32Array[] = [];
  #leadLength = 0;
  #emittedLead = 0;
  readonly #maxSamples: number;
  readonly #minSamples: number;
  readonly #targetSamples: number;
  readonly #pauseSamples: number;
  readonly #confirmSamples: number;
  readonly #preRollSamples: number;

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
    this.#preRollSamples = samples(options.preRollMs ?? 0);
  }

  /**
   * Samples collected but not part of the chunk just emitted: the audio after
   * a cut, held for the next chunk. The emitted chunk ended this long ago.
   */
  get heldSamples(): number {
    return this.#length;
  }

  /**
   * Samples at the head of the chunk just emitted that are pre-roll: the
   * speech the VAD heard begins this far into it.
   */
  get leadSamples(): number {
    return this.#emittedLead;
  }

  /** Push a frame with its VAD verdict; returns a chunk when one is ready. */
  push(frame: Float32Array, speech: boolean): Float32Array | null {
    // Silence: close an open chunk, and keep the frame in case speech follows.
    if (!speech) {
      const chunk = this.flush();
      this.#remember(frame);
      return chunk;
    }

    // Speech after silence: the chunk opens with what led up to it. (After a
    // cut there is no silence to draw on — the held audio runs straight on.)
    if (this.#frames.length === 0) {
      this.#lead = this.#recent;
      this.#leadLength = this.#recentLength;
      this.#recent = [];
      this.#recentLength = 0;
    }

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
    if (this.#length + this.#leadLength >= this.#maxSamples) {
      return this.#emit(this.#cut ?? this.#quietestCut());
    }
    return null;
  }

  /** Emit any in-progress chunk (e.g. when capture stops). */
  flush(): Float32Array | null {
    return this.#frames.length > 0 ? this.#emit(this.#frames.length) : null;
  }

  /** Keep a silent frame as pre-roll, and no more of them than that takes. */
  #remember(frame: Float32Array): void {
    this.#recent.push(frame);
    this.#recentLength += frame.length;
    while (
      this.#recent.length > 0 &&
      this.#recentLength - this.#recent[0].length >= this.#preRollSamples
    ) {
      this.#recentLength -= this.#recent.shift()!.length;
    }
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

  /**
   * Emit the first `count` frames as a chunk, behind its pre-roll; the rest
   * opens the next one.
   */
  #emit(count: number): Float32Array | null {
    const frames = this.#frames.slice(0, count);
    const lead = this.#lead;
    const leadLength = this.#leadLength;
    this.#lead = [];
    this.#leadLength = 0;
    this.#frames = this.#frames.slice(count);
    this.#levels = this.#levels.slice(count);
    this.#length = this.#frames.reduce((sum, frame) => sum + frame.length, 0);
    this.#levelSum = this.#levels.reduce((sum, level) => sum + level, 0);
    this.#quietRun = 0;
    this.#cut = null;
    this.#speechAfterCut = 0;

    const speech = frames.reduce((sum, frame) => sum + frame.length, 0);
    if (speech < this.#minSamples) return null;
    this.#emittedLead = leadLength;

    const out = new Float32Array(leadLength + speech);
    let offset = 0;
    for (const frame of [...lead, ...frames]) {
      out.set(frame, offset);
      offset += frame.length;
    }
    return out;
  }
}
