import type { CohereTranscriptMode } from './cohere/model';
import { AsrWorkerClient } from './worker-asr-client';

export interface CohereClientOptions {
  /**
   * The model's language code ("ko"; see cohereLanguage). Undefined lets the
   * model detect the language among its 14.
   */
  language?: string;
  /** 'verbatim' (the model's default) keeps fillers and repetitions; 'clean' drops them. */
  mode?: CohereTranscriptMode;
}

/**
 * Main-thread handle to the Cohere Transcribe 2 Web Worker (shared ASR
 * protocol). The worker runs the 4-bit ONNX export on onnxruntime-web
 * directly — transformers.js has no support for this architecture.
 */
export class CohereClient extends AsrWorkerClient {
  constructor(options: CohereClientOptions = {}) {
    super({
      createWorker: () =>
        new Worker(new URL('./cohere-worker.ts', import.meta.url), { type: 'module' }),
      transcribeExtras: { language: options.language, mode: options.mode }
    });
  }
}

/**
 * The same, for the model's WebGPU-only export (cohere/webgpu-model.ts),
 * whose worker refuses the WASM backend: the panel offers it only where
 * WebGPU works.
 */
export class CohereWebGpuClient extends AsrWorkerClient {
  constructor(options: CohereClientOptions = {}) {
    super({
      createWorker: () =>
        new Worker(new URL('./cohere-webgpu-worker.ts', import.meta.url), { type: 'module' }),
      transcribeExtras: { language: options.language, mode: options.mode }
    });
  }
}
