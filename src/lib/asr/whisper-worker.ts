/// <reference lib="webworker" />
import { env, pipeline } from '@huggingface/transformers';
import { applyModelHost } from '../model-host';
import type { AsrBackend } from '../pipeline.svelte';
import { whisperTranscribe } from './whisper-transcribe';

// Optional HF-compatible mirror / self-hosted weights (build-time env).
applyModelHost(env, import.meta.env.VITE_MODEL_HOST);

// Runs OpenAI Whisper entirely in the browser via transformers.js — the same
// ONNX-Runtime-Web-on-WebGPU approach used to port the Moebius model.
type LoadMessage = { type: 'load'; model?: string; backend?: AsrBackend };
type TranscribeMessage = { type: 'transcribe'; id: number; audio: Float32Array; language?: string };
type InboundMessage = LoadMessage | TranscribeMessage;

const ctx = self as unknown as Worker;

// transformers.js pipeline is dynamically typed; keep it loose here.
// eslint-disable-next-line @typescript-eslint/no-explicit-any
let transcriber: any = null;
let loading: Promise<void> | null = null;

async function load(model: string, backend: AsrBackend): Promise<void> {
  transcriber = await pipeline('automatic-speech-recognition', model, {
    device: backend,
    dtype: backend === 'webgpu' ? 'fp32' : 'q8',
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    progress_callback: (info: any) => ctx.postMessage({ type: 'progress', info })
  });
}

ctx.onmessage = async (event: MessageEvent<InboundMessage>) => {
  const message = event.data;
  try {
    if (message.type === 'load') {
      loading ??= load(message.model ?? 'onnx-community/whisper-base', message.backend ?? 'webgpu');
      await loading;
      ctx.postMessage({ type: 'ready' });
      return;
    }

    if (message.type === 'transcribe') {
      if (!transcriber) throw new Error('Whisper model is not loaded yet.');
      const { text, segments } = await whisperTranscribe(
        transcriber,
        message.audio,
        message.language
      );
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
