import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { COHERE_FILES, COHERE_MODEL_ID } from '../asr/cohere/model';
import {
  COHERE_WEBGPU_DECODER,
  COHERE_WEBGPU_ENCODERS,
  COHERE_WEBGPU_MODEL_ID
} from '../asr/cohere/webgpu-model';
import { WHISPER_MODEL } from '../asr/factory';
import { downmixToMono } from '../audio/resample';
import { ENERGY_VAD_OPTIONS, SILERO_VAD_OPTIONS } from '../audio/tuning';
import { EnergyVad, type Vad, type VadEngineKind } from '../audio/vad';
import type { AsrEngine } from '../pipeline.svelte';
import { createTranslator, DEFAULT_TRANSLATION_SETTINGS } from '../translate/factory';
import { englishModelFor } from '../translate/lang';
import { isLocalTranslator, type Translator } from '../translate/translator';
import type { ReplayTrace } from './replay';
import { createSettlingSileroVad } from './silero';
import { decodeWav, encodeWav } from './wav';

// Node-side plumbing shared by the recording replay integration tests: where
// the fetched models live, the app's VADs, Whisper and translation built from them, and
// the artifacts a replay leaves behind for a human to read and listen to.

const SILERO_PATH = process.env.SILERO_MODEL_PATH ?? '.model-cache/silero_vad_v5.onnx';
const HUB_ROOT = process.env.HUB_MODEL_DIR ?? '.model-cache/hub';

/**
 * Where replays leave their reports and audio. Its own (gitignored) folder,
 * not test-results/ — Playwright empties that at the start of every e2e run.
 */
export const REPLAY_RESULTS_DIR = 'replay-results';

/** `bun run fetch:models` has run. */
export const haveSilero = existsSync(SILERO_PATH);
/** `bun run fetch:whisper` has run. */
export const haveWhisper = existsSync(
  join(HUB_ROOT, WHISPER_MODEL, 'onnx/decoder_model_merged_quantized.onnx')
);

/** `bun run fetch:cohere` has run. */
export const haveCohere = COHERE_FILES.every((file) =>
  existsSync(join(HUB_ROOT, COHERE_MODEL_ID, file.name))
);

/** `bun run fetch:cohere-webgpu` has run (its test also needs haveCohere). */
export const haveCohereWebGpu = [COHERE_WEBGPU_ENCODERS.fp32, COHERE_WEBGPU_DECODER].every(
  ({ graph, data }) =>
    [graph, data].every((file) => existsSync(join(HUB_ROOT, COHERE_WEBGPU_MODEL_ID, file.name)))
);

/** `bun run fetch:translation` has run. */
export const haveTranslation = existsSync(
  join(HUB_ROOT, englishModelFor('ko'), 'onnx/decoder_model_merged_quantized.onnx')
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
  return createNodeWhisper({ modelRoot: HUB_ROOT, language });
}

/**
 * The app's Cohere Transcribe on the fetched export (WASM, so slower than real
 * time). `language` is the model's code (see cohereLanguage); undefined is
 * detection, as for the app's auto-detect.
 */
export async function createCohere(language?: string): Promise<AsrEngine> {
  const { createNodeCohere } = await import('./cohere-node');
  return createNodeCohere({ modelRoot: HUB_ROOT, language });
}

/**
 * The app's local translation into English from the given source ('auto' as
 * in the panel's default), on the fetched weights, loaded and ready.
 * `spokenLanguage` is the transcription panel's setting, as the page passes it.
 */
export async function createLocalTranslation(
  sourceLang: string,
  spokenLanguage?: string
): Promise<Translator> {
  const { createNodeTranslator } = await import('./translator-node');
  const translator = createTranslator(
    { ...DEFAULT_TRANSLATION_SETTINGS, mode: 'local', sourceLang, targetLang: 'en' },
    { createLocal: createNodeTranslator(HUB_ROOT), spokenLanguage }
  );
  if (!isLocalTranslator(translator)) throw new Error('Expected a local translator.');
  await translator.load();
  return translator;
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
