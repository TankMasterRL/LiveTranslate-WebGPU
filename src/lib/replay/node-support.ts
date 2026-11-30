import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { WHISPER_MODEL } from '../asr/factory';
import { downmixToMono } from '../audio/resample';
import { ENERGY_VAD_OPTIONS, SILERO_VAD_OPTIONS } from '../audio/tuning';
import { EnergyVad, type Vad, type VadEngineKind } from '../audio/vad';
import type { AsrEngine } from '../pipeline.svelte';
import type { ReplayTrace } from './replay';
import { createSettlingSileroVad } from './silero';
import { decodeWav, encodeWav } from './wav';

// Node-side plumbing shared by the recording replay integration tests: where
// the fetched models live, the app's VADs and Whisper built from them, and
// the artifacts a replay leaves behind for a human to read and listen to.

const SILERO_PATH = process.env.SILERO_MODEL_PATH ?? '.model-cache/silero_vad_v5.onnx';
const WHISPER_ROOT = process.env.WHISPER_MODEL_DIR ?? '.model-cache/hub';

/**
 * Where replays leave their reports and audio. Its own (gitignored) folder,
 * not test-results/ — Playwright empties that at the start of every e2e run.
 */
export const REPLAY_RESULTS_DIR = 'replay-results';

/** `bun run fetch:models` has run. */
export const haveSilero = existsSync(SILERO_PATH);
/** `bun run fetch:whisper` has run. */
export const haveWhisper = existsSync(
  join(WHISPER_ROOT, WHISPER_MODEL, 'onnx/decoder_model_merged_quantized.onnx')
);

/** Read a WAV file as mono audio at its own sample rate. */
export function readRecording(path: string): { samples: Float32Array; sampleRate: number } {
  const wav = decodeWav(new Uint8Array(readFileSync(path)));
  return { samples: downmixToMono(wav.channels), sampleRate: wav.sampleRate };
}

/** One of the app's VADs, tuned as the app tunes it, ready for replayRecording. */
export async function createVad(
  kind: VadEngineKind
): Promise<{ vad: Vad; settle?: () => Promise<void> }> {
  if (kind === 'energy') return { vad: new EnergyVad(ENERGY_VAD_OPTIONS) };
  const { createSileroSession } = await import('../audio/silero-session');
  const session = await createSileroSession(new Uint8Array(readFileSync(SILERO_PATH)));
  return createSettlingSileroVad(session, SILERO_VAD_OPTIONS);
}

/**
 * The app's Whisper, on the fetched weights. `language` is a Whisper code
 * (see whisperLanguage); undefined is the app's default, auto-detect.
 */
export async function createWhisper(language?: string): Promise<AsrEngine> {
  const { createNodeWhisper } = await import('./whisper-node');
  return createNodeWhisper({ modelRoot: WHISPER_ROOT, language });
}

/**
 * Leave a replay's evidence under replay-results/<name>/: the report,
 * and every chunk the recognizer was given as a WAV — listening to those is
 * the quickest way to tell a capture problem from a recognition problem.
 */
export function writeReplayArtifacts(name: string, report: string, trace: ReplayTrace): string {
  const dir = join(REPLAY_RESULTS_DIR, name);
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, 'report.txt'), report);
  trace.utterances.forEach((utterance, index) => {
    const label = `${String(index + 1).padStart(2, '0')}-${(utterance.startMs / 1000).toFixed(2)}s`;
    writeFileSync(join(dir, `chunk-${label}.wav`), encodeWav(utterance.audio, 16_000));
  });
  return dir;
}
