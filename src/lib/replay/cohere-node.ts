import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { CohereEngine } from '../asr/cohere/engine';
import { CohereFeatureExtractor, parseFrontend } from '../asr/cohere/features';
import { COHERE_MODEL_ID, type CohereTranscriptMode } from '../asr/cohere/model';
import { createCohereSessions } from '../asr/cohere/session';
import { CohereTokenizer } from '../asr/cohere/tokenizer';
import type { AsrEngine } from '../pipeline.svelte';

/** Where `bun run fetch:cohere` puts the export, under a hub-layout root. */
export const cohereModelDir = (modelRoot: string) => join(modelRoot, COHERE_MODEL_ID);

/**
 * The browser worker's Cohere engine — same features, tokenizer, sessions and
 * decode loop — on the fetched files, with onnxruntime-web's WASM backend
 * running in Node. No GPU, so it runs anywhere (slowly: ~210ms a token).
 */
export async function loadNodeCohere(modelRoot: string): Promise<CohereEngine> {
  const dir = cohereModelDir(modelRoot);
  const read = (file: string) => new Uint8Array(readFileSync(join(dir, file)));
  const part = (graph: string) => ({
    model: read(`${graph}/model.onnx`),
    data: read(`${graph}/model.onnx.data`)
  });
  const sessions = await createCohereSessions(
    { encoder: part('encoder'), cacheInit: part('cache_init'), decoder: part('decoder') },
    'wasm'
  );
  const tokenizer = CohereTokenizer.fromJson(
    JSON.parse(readFileSync(join(dir, 'tokenizer.json'), 'utf8'))
  );
  const extractor = new CohereFeatureExtractor(parseFrontend(read('frontend.f32')));
  return new CohereEngine(sessions, tokenizer, extractor);
}

export interface NodeCohereOptions {
  /** Hub-layout directory holding the export, as `bun run fetch:cohere` writes it. */
  modelRoot: string;
  /** The model's language code (cohereLanguage); undefined = detection. */
  language?: string;
  mode?: CohereTranscriptMode;
}

/** loadNodeCohere behind the pipeline's AsrEngine seam, for replays. */
export function createNodeCohere(options: NodeCohereOptions): AsrEngine {
  let engine: CohereEngine | null = null;
  return {
    async load() {
      engine ??= await loadNodeCohere(options.modelRoot);
    },
    async transcribe(audio) {
      if (!engine) throw new Error('Cohere Transcribe is not loaded yet.');
      return engine.transcribe(audio, options.language, options.mode);
    }
  };
}
