import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { CohereEngine } from '../asr/cohere/engine';
import { CohereFeatureExtractor, parseFrontend } from '../asr/cohere/features';
import { COHERE_MODEL_ID, type CohereTranscriptMode } from '../asr/cohere/model';
import { createCohereSessions } from '../asr/cohere/session';
import { CohereTokenizer } from '../asr/cohere/tokenizer';
import {
  COHERE_WEBGPU_DECODER,
  COHERE_WEBGPU_ENCODERS,
  COHERE_WEBGPU_MODEL_ID,
  type CohereWebGpuGraph
} from '../asr/cohere/webgpu-model';
import { createCohereWebGpuSessions } from '../asr/cohere/webgpu-session';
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

/** Where `bun run fetch:cohere-webgpu` puts the WebGPU export's graphs. */
export const cohereWebGpuModelDir = (modelRoot: string) => join(modelRoot, COHERE_WEBGPU_MODEL_ID);

/**
 * The WebGPU export's engine as its worker builds it — its sessions, the
 * default export's tokenizer and mel tables, the same decode loop — with the
 * fp32 encoder on onnxruntime-web's WASM backend in Node. The app never runs
 * it on WASM (~335ms a token); this only checks the wiring on the real model.
 */
export async function loadNodeCohereWebGpu(modelRoot: string): Promise<CohereEngine> {
  const dir = cohereWebGpuModelDir(modelRoot);
  const graph = ({ graph, data }: CohereWebGpuGraph) => ({
    model: new Uint8Array(readFileSync(join(dir, graph.name))),
    data: new Uint8Array(readFileSync(join(dir, data.name))),
    dataPath: data.name
  });
  const sessions = await createCohereWebGpuSessions(
    { encoder: graph(COHERE_WEBGPU_ENCODERS.fp32), decoder: graph(COHERE_WEBGPU_DECODER) },
    { backend: 'wasm', loadOrt: () => import('onnxruntime-web') }
  );
  const shared = cohereModelDir(modelRoot);
  const tokenizer = CohereTokenizer.fromJson(
    JSON.parse(readFileSync(join(shared, 'tokenizer.json'), 'utf8'))
  );
  const extractor = new CohereFeatureExtractor(
    parseFrontend(new Uint8Array(readFileSync(join(shared, 'frontend.f32'))))
  );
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
