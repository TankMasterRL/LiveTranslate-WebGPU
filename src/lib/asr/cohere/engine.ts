import type { AsrResult } from '../transcript';
import type { CohereFeatureExtractor, CohereFeatures } from './features';
import { COHERE, type CohereTranscriptMode } from './model';
import type { CohereTokenizer } from './tokenizer';

/**
 * Greedy decoding for Cohere Transcribe 2: features → encoder → one decoder
 * step per token, prompt first, until <|endoftext|>. The three ONNX graphs are
 * injected as two calls (session.ts), so this file is unit-testable without
 * onnxruntime — and knows nothing of where tensors live: on WebGPU the
 * per-utterance caches never leave the GPU, which is the session's business.
 */

/** The decoder side of one encoded utterance. */
export interface CohereDecoding {
  /** Feed the next token; returns the logits over the vocabulary for the one after. */
  step(token: number): Promise<Float32Array>;
  /**
   * Feed several tokens in one decoder call, where the export's decoder takes
   * them (webgpu-session.ts); returns the logits after the last. Without it
   * the prompt is fed a token per step.
   */
  prefill?(tokens: readonly number[]): Promise<Float32Array>;
  /** Release the utterance's caches (GPU buffers on WebGPU). */
  dispose(): void;
}

/** The ONNX sessions, reduced to what the engine drives. */
export interface CohereSessions {
  /** Run the encoder and cross-attention cache initializer over one utterance. */
  encode(input: CohereFeatures): Promise<CohereDecoding>;
}

function argmax(logits: Float32Array): number {
  let best = 0;
  for (let i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
  return best;
}

/**
 * Generated tokens allowed per second of audio, plus a floor. A repetition
 * loop would otherwise decode to the 512-token limit — seconds that hold up
 * every utterance queued behind it. Speech runs far below this rate (the
 * Korean FLEURS clips decode at ~4 tokens a second). Whisper's bound.
 */
const TOKENS_PER_SECOND = 20;
const TOKEN_FLOOR = 16;

/** Silent utterances tolerated before the engine reports itself as stuck. */
const SILENT_UTTERANCES_BEFORE_NOTICE = 3;

export class CohereEngine {
  readonly #sessions: CohereSessions;
  readonly #tokenizer: Pick<CohereTokenizer, 'prompt' | 'decode' | 'eosId'>;
  readonly #extractor: Pick<CohereFeatureExtractor, 'extract'>;
  #silentUtterances = 0;

  constructor(
    sessions: CohereSessions,
    tokenizer: Pick<CohereTokenizer, 'prompt' | 'decode' | 'eosId'>,
    extractor: Pick<CohereFeatureExtractor, 'extract'>
  ) {
    this.#sessions = sessions;
    this.#tokenizer = tokenizer;
    this.#extractor = extractor;
  }

  /**
   * Transcribe one utterance. `language` is the model's code (cohereLanguage)
   * or undefined to have it detected; `mode` 'clean' drops fillers and
   * repetitions that 'verbatim', the model's default, keeps.
   */
  async transcribe(
    audio: Float32Array,
    language?: string,
    mode: CohereTranscriptMode = 'verbatim'
  ): Promise<AsrResult> {
    const features = this.#extractor.extract(audio);
    if (features.frames === 0) return { text: '' };

    const prompt = this.#tokenizer.prompt(language, mode);
    const seconds = audio.length / COHERE.sampleRate;
    const budget = Math.min(
      Math.ceil(seconds * TOKENS_PER_SECOND) + TOKEN_FLOOR,
      COHERE.maxLength - prompt.length
    );

    const decoding = await this.#sessions.encode(features);
    const generated: number[] = [];
    try {
      // The logits after the prompt's last token predict the first word.
      let logits: Float32Array = new Float32Array(0);
      if (decoding.prefill) logits = await decoding.prefill(prompt);
      else for (const token of prompt) logits = await decoding.step(token);
      while (generated.length < budget) {
        const next = argmax(logits);
        if (next === this.#tokenizer.eosId) break;
        generated.push(next);
        if (generated.length < budget) logits = await decoding.step(next);
      }
    } finally {
      decoding.dispose();
    }

    const text = this.#tokenizer.decode(generated);
    const notice = this.#diagnoseEmptyDecode(text);
    return notice ? { text, notice } : { text };
  }

  /**
   * An empty decode commits no cue and raises no error, so a persistently
   * failing engine would look exactly like silence in the UI.
   */
  #diagnoseEmptyDecode(text: string): string | undefined {
    if (text) {
      this.#silentUtterances = 0;
      return undefined;
    }
    this.#silentUtterances++;
    if (this.#silentUtterances < SILENT_UTTERANCES_BEFORE_NOTICE) return undefined;
    return (
      `Cohere Transcribe recognized no text in the last ${this.#silentUtterances} ` +
      'utterances — check the audio source and the spoken-language setting, or try ' +
      'the Whisper engine.'
    );
  }
}
