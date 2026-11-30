/// <reference lib="webworker" />
import { env, pipeline, Tensor } from '@huggingface/transformers';
import { applyModelHost } from '../model-host';
import type { AsrBackend } from '../pipeline.svelte';
import { transformersSessionOptions } from '../session-options';
import {
  WhisperRecognizer,
  createLanguageDetector,
  type WhisperModelParts,
  type WhisperPipeline
} from './whisper-transcribe';

// Optional HF-compatible mirror / self-hosted weights (build-time env).
applyModelHost(env, import.meta.env.VITE_MODEL_HOST);

// Runs OpenAI Whisper entirely in the browser via transformers.js — the same
// ONNX-Runtime-Web-on-WebGPU approach used to port the Moebius model.
type LoadMessage = { type: 'load'; model?: string; backend?: AsrBackend };
type TranscribeMessage = { type: 'transcribe'; id: number; audio: Float32Array; language?: string };
type InboundMessage = LoadMessage | TranscribeMessage;

const ctx = self as unknown as Worker;

let recognizer: WhisperRecognizer | null = null;
let loading: Promise<void> | null = null;

async function load(model: string, backend: AsrBackend): Promise<void> {
  // transformers.js pipelines are dynamically typed; pin down what we use.
  const transcriber = (await pipeline('automatic-speech-recognition', model, {
    device: backend,
    dtype: backend === 'webgpu' ? 'fp32' : 'q8',
    session_options: transformersSessionOptions(backend),
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    progress_callback: (info: any) => ctx.postMessage({ type: 'progress', info })
  })) as unknown as WhisperPipeline & WhisperModelParts;
  recognizer = new WhisperRecognizer(transcriber, createLanguageDetector(transcriber, Tensor));
}

ctx.onmessage = async (event: MessageEvent<InboundMessage>) => {
  const message = event.data;
  try {
    if (message.type === 'load') {
      loading ??= load(message.model ?? 'onnx-community/whisper-base', message.backend ?? 'webgpu');
      await loading;
      // Every capture session loads first: start its language detection afresh.
      recognizer?.reset();
      ctx.postMessage({ type: 'ready' });
      return;
    }

    if (message.type === 'transcribe') {
      if (!recognizer) throw new Error('Whisper model is not loaded yet.');
      const { text, segments } = await recognizer.transcribe(message.audio, message.language);
      ctx.postMessage({ type: 'result', id: message.id, text, segments });
    }
  } catch (err) {
    ctx.postMessage({
      type: 'error',
      id: (message as TranscribeMessage).id,
      message: err instanceof Error ? err.message : String(err)
    });
  }
};
