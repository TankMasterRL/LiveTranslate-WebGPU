import { rms } from '../audio/vad';

/** A stretch of speech with a known transcript, placed on a recording's timeline. */
export interface ReferenceUtterance {
  id: string;
  /** What was actually said. */
  text: string;
  /** Where the speech starts and ends in the recording. */
  startMs: number;
  endMs: number;
}

/** A mono recording plus the ground truth to score a replay of it against. */
export interface Recording {
  samples: Float32Array;
  sampleRate: number;
  utterances: ReferenceUtterance[];
}

export interface SpeechClip {
  id: string;
  text: string;
  samples: Float32Array;
  /**
   * Where the words start and end inside the clip, when known. Otherwise
   * speechBounds guesses from loudness — good for clean clips, but it takes
   * a loud click or a noisy room for speech.
   */
  speechMs?: readonly [startMs: number, endMs: number];
}

const WINDOW_MS = 20;
// A window counts as speech above this fraction of the clip's loudest window
// (-30dB): well over a recording's noise floor, well under its quietest words.
const SPEECH_FLOOR = 0.03;

/**
 * Where the speech sits inside a clip. Corpus clips are padded with up to a
 * few seconds of room tone; measuring capture loss and subtitle delay needs
 * the span of the words themselves, not of the file.
 */
export function speechBounds(
  samples: Float32Array,
  sampleRate: number
): { startMs: number; endMs: number } {
  const window = Math.round((WINDOW_MS / 1000) * sampleRate);
  const levels: number[] = [];
  for (let offset = 0; offset < samples.length; offset += window) {
    levels.push(rms(samples.subarray(offset, Math.min(offset + window, samples.length))));
  }
  const floor = Math.max(...levels, 0) * SPEECH_FLOOR;
  const first = levels.findIndex((level) => level > floor);
  if (first === -1) return { startMs: 0, endMs: 0 };
  const last = levels.findLastIndex((level) => level > floor);

  const toMs = (sample: number) => (Math.min(sample, samples.length) / sampleRate) * 1000;
  return { startMs: toMs(first * window), endMs: toMs((last + 1) * window) };
}

export interface ComposeOptions {
  sampleRate: number;
  /** Silence before the first clip. */
  leadInMs: number;
  /** Silence after each clip; the last entry repeats for any further clips. */
  gapsMs: number[];
  /** Silence after the last clip. */
  tailMs: number;
  /**
   * Level every clip's speech to this RMS amplitude. Corpus clips differ by
   * tens of dB from one speaker to the next, which no real video does;
   * leveling keeps a replay about the pipeline rather than about the corpus.
   */
  targetRms?: number;
}

/**
 * Join speech clips into one recording with known silences between them — a
 * stand-in for a video's audio track whose utterance timings and transcripts
 * are known by construction.
 */
export function composeRecording(clips: SpeechClip[], options: ComposeOptions): Recording {
  const { sampleRate } = options;
  const toSamples = (ms: number) => Math.round((ms / 1000) * sampleRate);
  const toMs = (samples: number) => (samples / sampleRate) * 1000;

  const parts: Float32Array[] = [new Float32Array(toSamples(options.leadInMs))];
  const utterances: ReferenceUtterance[] = [];
  let length = parts[0].length;

  clips.forEach((clip, index) => {
    const bounds = clip.speechMs
      ? { startMs: clip.speechMs[0], endMs: clip.speechMs[1] }
      : speechBounds(clip.samples, sampleRate);
    const samples =
      options.targetRms === undefined
        ? clip.samples
        : level(clip.samples, bounds, sampleRate, options.targetRms);
    utterances.push({
      id: clip.id,
      text: clip.text,
      startMs: toMs(length) + bounds.startMs,
      endMs: toMs(length) + bounds.endMs
    });
    parts.push(samples);
    length += samples.length;

    const isLast = index === clips.length - 1;
    const gapMs = isLast
      ? options.tailMs
      : (options.gapsMs[Math.min(index, options.gapsMs.length - 1)] ?? 0);
    const gap = new Float32Array(toSamples(gapMs));
    parts.push(gap);
    length += gap.length;
  });

  const samples = new Float32Array(length);
  let offset = 0;
  for (const part of parts) {
    samples.set(part, offset);
    offset += part.length;
  }
  return { samples, sampleRate, utterances };
}

/** Scale a clip so its speech span has the target RMS, without clipping its peaks. */
function level(
  samples: Float32Array,
  bounds: { startMs: number; endMs: number },
  sampleRate: number,
  targetRms: number
): Float32Array {
  const speech = samples.subarray(
    Math.round((bounds.startMs / 1000) * sampleRate),
    Math.round((bounds.endMs / 1000) * sampleRate)
  );
  const current = rms(speech);
  if (current === 0) return samples;
  let peak = 0;
  for (const sample of samples) peak = Math.max(peak, Math.abs(sample));
  const gain = Math.min(targetRms / current, 0.99 / peak);
  return samples.map((sample) => sample * gain);
}
