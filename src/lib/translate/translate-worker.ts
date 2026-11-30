/// <reference lib="webworker" />
import { env, pipeline } from '@huggingface/transformers';
import { applyModelHost } from '../model-host';
import type { AsrBackend } from '../pipeline.svelte';
import { transformersSessionOptions } from '../session-options';
import { runTranslation, type TranslationPipeline, type TranslationRuntime } from './inference';

// Optional HF-compatible mirror / self-hosted weights (build-time env).
applyModelHost(env, import.meta.env.VITE_MODEL_HOST);

// Runs the translation model in the browser via transformers.js, mirroring the
// whisper-worker message protocol: load / translate / progress / result / error.
type LoadMessage = {
  type: 'load';
  model: string;
  backend: AsrBackend;
  dtype: TranslationRuntime['dtype'];
};
type TranslateMessage = {
  type: 'translate';
  id: number;
  text: string;
  srcCode?: string;
  tgtCode?: string;
};
type InboundMessage = LoadMessage | TranslateMessage;

const ctx = self as unknown as Worker;

let translator: TranslationPipeline | null = null;
let loading: Promise<void> | null = null;

async function load({ model, backend, dtype }: LoadMessage): Promise<void> {
  // transformers.js pipelines are dynamically typed; pin down what we use.
  translator = (await pipeline('translation', model, {
    device: backend,
    // fp16 on WebGPU, q8 on WASM — never q8 on WebGPU, whose quantized
    // matmuls have no GPU kernels (see chooseTranslationRuntime).
    dtype,
    session_options: transformersSessionOptions(backend),
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    progress_callback: (info: any) => ctx.postMessage({ type: 'progress', info })
  })) as unknown as TranslationPipeline;
}

ctx.onmessage = async (event: MessageEvent<InboundMessage>) => {
  const message = event.data;
  try {
    if (message.type === 'load') {
      loading ??= load(message);
      await loading;
      ctx.postMessage({ type: 'ready' });
      return;
    }

    if (message.type === 'translate') {
      if (!translator) throw new Error('Translation model is not loaded yet.');
      const text = await runTranslation(translator, message.text, message);
      ctx.postMessage({ type: 'result', id: message.id, text });
    }
  } catch (err) {
    ctx.postMessage({
      type: 'error',
      id: (message as TranslateMessage).id,
      message: err instanceof Error ? err.message : String(err)
    });
  }
};
