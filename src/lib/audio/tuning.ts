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

/** Utterance chunking: drop blips under 400ms, force a cut at 20s. */
export const CHUNKER_OPTIONS: SpeechChunkerOptions = {
  sampleRate: 16_000,
  minSpeechMs: 400,
  maxDurationMs: 20_000
};

/** How long the overlay keeps a cue up either side of its span. */
export const OVERLAY_LINGER_MS = 250;
