/// <reference lib="webworker" />
import { cachedFetch } from '../model-cache';
import type { AsrBackend } from '../pipeline.svelte';
import { CohereEngine } from './cohere/engine';
import { CohereFeatureExtractor, parseFrontend } from './cohere/features';
import { COHERE_FILES, cohereFileUrl, type CohereTranscriptMode } from './cohere/model';
import { createCohereSessions } from './cohere/session';
import { CohereTokenizer } from './cohere/tokenizer';

// Runs Cohere Transcribe 2 Nano (4-bit ONNX) entirely in the browser on
// onnxruntime-web — transformers.js has no support for the cohere_asr_v2
// architecture, so this worker drives the export's three graphs directly, as
// nemotron-worker.ts does. Same postMessage protocol as whisper-worker.ts —
// keep them mirrored.
type LoadMessage = { type: 'load'; backend?: AsrBackend };
type TranscribeMessage = {
  type: 'transcribe';
  id: number;
  audio: Float32Array;
  /** The model's language code (cohereLanguage); absent = detection. */
  language?: string;
  mode?: CohereTranscriptMode;
};
type InboundMessage = LoadMessage | TranscribeMessage;

const ctx = self as unknown as Worker;

let engine: CohereEngine | null = null;
let loading: Promise<void> | null = null;

async function load(backend: AsrBackend): Promise<void> {
  const host = import.meta.env.VITE_MODEL_HOST;
  const totalBytes = COHERE_FILES.reduce((sum, file) => sum + file.bytes, 0);

  // Sequential, smallest-first: bounds peak memory during the ~480MB
  // download, and a bad mirror or pin fails before the encoder weights.
  let completedBytes = 0;
  const fetched = new Map<string, Uint8Array>();
  for (const file of COHERE_FILES) {
    const bytes = await cachedFetch(cohereFileUrl(file.name, host), {
      sha256: file.sha256,
      onProgress: (loaded) => {
        const progress = ((completedBytes + Math.min(loaded, file.bytes)) / totalBytes) * 100;
        ctx.postMessage({
          type: 'progress',
          info: { progress, status: `Downloading ${file.name}` }
        });
      }
    });
    fetched.set(file.name, bytes);
    completedBytes += file.bytes;
  }
  const part = (name: string): Uint8Array => {
    const bytes = fetched.get(name);
    if (!bytes) throw new Error(`Missing model file: ${name}`);
    return bytes;
  };
  const graph = (dir: string) => ({
    model: part(`${dir}/model.onnx`),
    data: part(`${dir}/model.onnx.data`)
  });

  const tokenizer = CohereTokenizer.fromJson(
    JSON.parse(new TextDecoder().decode(part('tokenizer.json')))
  );
  const extractor = new CohereFeatureExtractor(parseFrontend(part('frontend.f32')));
  const sessions = await createCohereSessions(
    { encoder: graph('encoder'), cacheInit: graph('cache_init'), decoder: graph('decoder') },
    backend
  );
  engine = new CohereEngine(sessions, tokenizer, extractor);
}

ctx.onmessage = async (event: MessageEvent<InboundMessage>) => {
  const message = event.data;
  try {
    if (message.type === 'load') {
      loading ??= load(message.backend ?? 'webgpu');
      await loading;
      ctx.postMessage({ type: 'ready' });
      return;
    }

    if (message.type === 'transcribe') {
      if (!engine) throw new Error('Cohere Transcribe is not loaded yet.');
      const { text, notice } = await engine.transcribe(
        message.audio,
        message.language,
        message.mode
      );
      ctx.postMessage({ type: 'result', id: message.id, text, notice });
    }
  } catch (err) {
    ctx.postMessage({
      type: 'error',
      id: (message as TranscribeMessage).id,
      message: err instanceof Error ? err.message : String(err)
    });
  }
};
