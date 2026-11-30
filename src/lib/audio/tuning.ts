import type { SpeechChunkerOptions } from './chunker';
import type { SileroVadOptions } from './silero-vad';
import type { EnergyVadOptions } from './vad';

// The capture tuning the app runs with. Kept in one module so the recording
// replay tests (src/lib/replay) drive the pipeline with exactly what ships
// instead of a copy that drifts.

/**
 * Energy VAD: the RMS threshold for audio at full volume (it follows quieter
 * audio down — see EnergyVad) and ~384ms of hangover (12 × 32ms frames).
 */
export const ENERGY_VAD_OPTIONS: EnergyVadOptions = { threshold: 0.02, hangoverFrames: 12 };

/** Silero VAD: speech-probability threshold and the same hangover. */
export const SILERO_VAD_OPTIONS: SileroVadOptions = { threshold: 0.5, hangoverFrames: 12 };

/**
 * Chunking: drop blips under 400ms; once a chunk is 2.5s long, end it at the
 * next pause in the speech; cut at 7s regardless. A line cannot appear before
 * its chunk has ended, so these bound how far subtitles trail the speech —
 * measured on the Korean replay recording: 2.5s/7s keeps every line within
 * 5.5s of its first word at the recognition accuracy of uncut utterances,
 * where a 2s target starts to cost accuracy and 3s lets lines slip past 6s.
 *
 * Each chunk opens with the 320ms (ten frames) before the VAD fired. A VAD
 * hears a sound only once it is under way, and without that lead the first
 * word lost its opening: up to 100ms under Silero on the same recording,
 * 260ms with the volume down — enough for Whisper to get the word wrong or
 * replace the whole phrase.
 */
export const CHUNKER_OPTIONS: SpeechChunkerOptions = {
  sampleRate: 16_000,
  minSpeechMs: 400,
  targetDurationMs: 2500,
  maxDurationMs: 7000,
  preRollMs: 320
};

/** How long the overlay keeps a cue up either side of its span. */
export const OVERLAY_LINGER_MS = 250;
