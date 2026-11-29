import { WHISPER_MODEL } from '../asr/factory';
import { whisperTranscribe, type WhisperPipeline } from '../asr/whisper-transcribe';
import type { AsrEngine } from '../pipeline.svelte';

export interface NodeWhisperOptions {
  /**
   * Directory holding the weights in hub layout (`<modelRoot>/<model>/…`),
   * as `bun run fetch:whisper` writes it. Nothing is downloaded from here.
   */
  modelRoot: string;
  /** Language passed to Whisper; undefined is what the app sends today. */
  language?: string;
  model?: string;
}

/**
 * Whisper for the recording replay tests: the model, weights (q8, the app's
 * WASM-fallback dtype) and decode call of the browser worker, run by
 * transformers.js on Node's native ONNX runtime instead of in a Web Worker.
 * Same recognition, no browser — and no GPU, so it runs anywhere.
 */
export function createNodeWhisper(options: NodeWhisperOptions): AsrEngine {
  let transcriber: WhisperPipeline | null = null;
  return {
    async load() {
      const { env, pipeline } = await import('@huggingface/transformers');
      env.localModelPath = options.modelRoot;
      env.allowRemoteModels = false;
      transcriber = (await pipeline(
        'automatic-speech-recognition',
        options.model ?? WHISPER_MODEL,
        { device: 'cpu', dtype: 'q8' }
      )) as unknown as WhisperPipeline;
    },
    async transcribe(audio) {
      if (!transcriber) throw new Error('Whisper model is not loaded yet.');
      return whisperTranscribe(transcriber, audio, options.language);
    }
  };
}
