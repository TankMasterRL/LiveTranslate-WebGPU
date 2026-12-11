import type { AsrEngine } from '../pipeline.svelte';
import { WhisperClient, type WhisperClientOptions } from './asr-client';
import { CohereClient, CohereWebGpuClient, type CohereClientOptions } from './cohere-client';
import { cohereLanguage, type CohereTranscriptMode } from './cohere/model';
import { NemotronClient, type NemotronClientOptions } from './nemotron-client';
import { DEFAULT_NEMOTRON_CHUNK, type NemotronChunkSetting } from './nemotron/chunk-size';
import { whisperLanguage } from './whisper-language';

/**
 * 'cohere' and 'cohere-webgpu' are the same model from two ONNX exports: the
 * default runs on WebGPU or WASM, the second (cohere/webgpu-model.ts) is
 * smaller and offered on WebGPU only.
 */
export type AsrEngineKind = 'whisper' | 'nemotron' | 'cohere' | 'cohere-webgpu';

/** Cohere Transcribe, from either export: the engines its settings apply to. */
export function isCohereEngine(engine: AsrEngineKind): boolean {
  return engine === 'cohere' || engine === 'cohere-webgpu';
}

export interface AsrSettings {
  engine: AsrEngineKind;
  /**
   * Spoken language as a locale from the panel's select, or 'auto' to have
   * the engine detect it. Nemotron takes it as its prompt conditioning,
   * Whisper and Cohere as their language token (reduced to their own code).
   */
  language: string;
  /**
   * Nemotron's streaming chunk size in ms, or 'auto' to let the worker follow
   * the utterance backlog. Ignored by Whisper.
   */
  nemotronChunkMs: NemotronChunkSetting;
  /**
   * Cohere Transcribe's transcript mode (either export): 'verbatim' keeps
   * fillers and repeated words, 'clean' drops them. Ignored by the other engines.
   */
  cohereMode: CohereTranscriptMode;
}

export const DEFAULT_ASR_SETTINGS: AsrSettings = {
  engine: 'whisper',
  language: 'auto',
  nemotronChunkMs: DEFAULT_NEMOTRON_CHUNK,
  // The model's default, and the mode its published error rates were measured in.
  cohereMode: 'verbatim'
};

/** The Whisper checkpoint the app runs (also what the replay tests fetch). */
export const WHISPER_MODEL = 'onnx-community/whisper-base';

export interface AsrFactoryDeps {
  /** Seams so tests can avoid constructing real Web Workers. */
  createWhisper?: (options: WhisperClientOptions) => AsrEngine;
  createNemotron?: (options: NemotronClientOptions) => AsrEngine;
  createCohere?: (options: CohereClientOptions) => AsrEngine;
  createCohereWebGpu?: (options: CohereClientOptions) => AsrEngine;
}

/** Build the ASR engine for the current settings (the translate/factory pattern). */
export function createAsrEngine(settings: AsrSettings, deps: AsrFactoryDeps = {}): AsrEngine {
  switch (settings.engine) {
    case 'whisper': {
      const create = deps.createWhisper ?? ((options) => new WhisperClient(options));
      return create({ model: WHISPER_MODEL, language: whisperLanguage(settings.language) });
    }
    case 'nemotron': {
      const language = settings.language === 'auto' ? undefined : settings.language;
      const create = deps.createNemotron ?? ((options) => new NemotronClient(options));
      return create({ language, chunkMs: settings.nemotronChunkMs });
    }
    case 'cohere': {
      const create = deps.createCohere ?? ((options) => new CohereClient(options));
      return create({ language: cohereLanguage(settings.language), mode: settings.cohereMode });
    }
    case 'cohere-webgpu': {
      const create = deps.createCohereWebGpu ?? ((options) => new CohereWebGpuClient(options));
      return create({ language: cohereLanguage(settings.language), mode: settings.cohereMode });
    }
  }
}
