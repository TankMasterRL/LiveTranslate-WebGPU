/// <reference lib="webworker" />
import { cachedFetch } from '../model-cache';
import type { AsrBackend } from '../pipeline.svelte';
import { CohereEngine } from './cohere/engine';
import { CohereFeatureExtractor, parseFrontend } from './cohere/features';
import type { CohereTranscriptMode } from './cohere/model';
import { CohereTokenizer } from './cohere/tokenizer';
import {
  COHERE_WEBGPU_DECODER,
  COHERE_WEBGPU_ENCODERS,
  cohereWebGpuDownloads,
  cohereWebGpuGraphDownloads,
  type CohereDownload,
  type CohereWebGpuGraph
} from './cohere/webgpu-model';
import { createCohereWebGpuSessions, type CohereGraphBytes } from './cohere/webgpu-session';
import { detectWebGPU } from './webgpu';

// Runs Cohere Transcribe 2 Nano from its WebGPU-only export (two graphs, see
// cohere/webgpu-model.ts) on onnxruntime-web's native WebGPU build. The
// decode loop, features and tokenizer are cohere-worker.ts's; only the
// download list and the sessions differ. Same postMessage protocol as
// whisper-worker.ts — keep them mirrored.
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

/**
 * Sequential, in the order given (smallest-first): bounds peak memory during
 * the download, and a bad mirror or pin fails before the encoder weights.
 */
async function download(files: readonly CohereDownload[]): Promise<Map<string, Uint8Array>> {
  const totalBytes = files.reduce((sum, file) => sum + file.bytes, 0);
  let completedBytes = 0;
  const fetched = new Map<string, Uint8Array>();
  for (const file of files) {
    const bytes = await cachedFetch(file.url, {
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
  return fetched;
}

function part(fetched: Map<string, Uint8Array>, name: string): Uint8Array {
  const bytes = fetched.get(name);
  if (!bytes) throw new Error(`Missing model file: ${name}`);
  return bytes;
}

function graphBytes(fetched: Map<string, Uint8Array>, graph: CohereWebGpuGraph): CohereGraphBytes {
  return {
    model: part(fetched, graph.graph.name),
    data: part(fetched, graph.data.name),
    dataPath: graph.data.name
  };
}

async function load(backend: AsrBackend): Promise<void> {
  if (backend !== 'webgpu') {
    throw new Error(
      "Cohere Transcribe's WebGPU export needs WebGPU, which is unavailable here. " +
        'Choose Cohere Transcribe 2 Nano, its other export, to run it on the WASM fallback.'
    );
  }
  const host = import.meta.env.VITE_MODEL_HOST;
  // The fp16 encoder is smaller and faster where the adapter has shader-f16;
  // if its session still fails to load, the fp32 one is fetched instead.
  const { fp16 } = await detectWebGPU(self.navigator as unknown as Navigator);
  const precision = fp16 ? 'fp16' : 'fp32';
  const fetched = await download(cohereWebGpuDownloads(precision, host));

  const tokenizer = CohereTokenizer.fromJson(
    JSON.parse(new TextDecoder().decode(part(fetched, 'tokenizer.json')))
  );
  const extractor = new CohereFeatureExtractor(parseFrontend(part(fetched, 'frontend.f32')));
  const sessions = await createCohereWebGpuSessions(
    {
      encoder: graphBytes(fetched, COHERE_WEBGPU_ENCODERS[precision]),
      decoder: graphBytes(fetched, COHERE_WEBGPU_DECODER)
    },
    {
      backend,
      fallbackEncoder:
        precision === 'fp16'
          ? async () =>
              graphBytes(
                await download(cohereWebGpuGraphDownloads(COHERE_WEBGPU_ENCODERS.fp32, host)),
                COHERE_WEBGPU_ENCODERS.fp32
              )
          : undefined
    }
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
