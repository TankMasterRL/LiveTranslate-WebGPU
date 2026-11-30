import type { AsrResult, AsrSegment } from './transcript';
import { WhisperLanguageTracker, type LanguageGuess } from './whisper-language';

/**
 * The call shape of a transformers.js automatic-speech-recognition pipeline
 * (dynamically typed upstream, so kept loose here).
 */
export type WhisperPipeline = (
  audio: Float32Array,
  options: Record<string, unknown>
) => Promise<unknown>;

interface WhisperOutput {
  text?: string;
  chunks?: Array<{ text?: string; timestamp?: [number | null, number | null] }>;
}

/** Whisper's sample rate. */
const SAMPLE_RATE = 16_000;

/**
 * The most tokens an utterance of this many samples may decode to: 20 per
 * second of audio (speech runs at 3–8) plus 16 to spare. Without a bound a
 * repetition loop — Whisper's failure mode on audio it cannot make sense of —
 * runs to the model's 448-token limit and holds up every line behind it for
 * seconds. Giving one also makes transformers.js decode in a single pass:
 * left to itself it re-decodes whatever follows the last timestamp it got,
 * and for a chunk that ends mid-sentence that is the 30s window's padding.
 */
function maxNewTokens(samples: number): number {
  return Math.ceil((samples / SAMPLE_RATE) * 20) + 16;
}

/**
 * Run one utterance through a Whisper pipeline and shape its output into an
 * AsrResult. `language` should always be given: without one transformers.js
 * does not detect the language, it decodes as English whatever is spoken —
 * see WhisperRecognizer, which fills it in.
 */
export async function whisperTranscribe(
  transcriber: WhisperPipeline,
  audio: Float32Array,
  language?: string
): Promise<AsrResult & { segments: AsrSegment[] }> {
  const output = await transcriber(audio, {
    language,
    task: 'transcribe',
    return_timestamps: true,
    max_new_tokens: maxNewTokens(audio.length)
  });
  // Single audio input -> single result object (arrays only appear for batches).
  const item = (Array.isArray(output) ? output[0] : output) as WhisperOutput | null | undefined;
  const toMs = (seconds: number | null | undefined) =>
    seconds == null ? null : Math.round(seconds * 1000);
  const segments = (item?.chunks ?? []).map((chunk) => ({
    text: chunk.text ?? '',
    startMs: toMs(chunk.timestamp?.[0]),
    endMs: toMs(chunk.timestamp?.[1])
  }));
  return { text: item?.text ?? '', segments };
}

/** The parts of a transformers.js Whisper pipeline that language detection drives. */
export interface WhisperModelParts {
  /** Audio → log-mel features. */
  processor: (audio: Float32Array) => Promise<{ input_features: unknown }>;
  /** One forward pass of the encoder-decoder: `logits` plus the decoder's key/value state. */
  model: ((inputs: Record<string, unknown>) => Promise<Record<string, ModelOutputTensor>>) & {
    generation_config: {
      decoder_start_token_id: number;
      /** `<|ko|>` → token id, for every language the model knows. */
      lang_to_id: Record<string, number>;
    };
  };
}

interface ModelOutputTensor {
  data: ArrayLike<number>;
  /** Where the runtime left the data: 'cpu', or 'gpu-buffer' on WebGPU. */
  location?: string;
  dispose?: () => void;
}

/** transformers.js' Tensor class — passed in, so this module stays free of the library. */
export type TensorConstructor = new (type: 'int64', data: BigInt64Array, dims: number[]) => unknown;

/**
 * Build Whisper's own language detection, which transformers.js leaves
 * unimplemented: decode a single step after <|startoftranscript|> — the
 * position the language token occupies — and read the model's preference
 * among the language tokens (as openai/whisper's detect_language does).
 */
export function createLanguageDetector(
  { processor, model }: WhisperModelParts,
  Tensor: TensorConstructor
): (audio: Float32Array) => Promise<LanguageGuess> {
  const { decoder_start_token_id: start, lang_to_id: languages } = model.generation_config;
  return async (audio) => {
    const { input_features } = await processor(audio);
    const outputs = await model({
      input_features,
      decoder_input_ids: new Tensor('int64', BigInt64Array.from([BigInt(start)]), [1, 1])
    });
    // On WebGPU the decoder's key/value outputs stay in GPU buffers, ready
    // for a next decoding step. There is none, so free them here — generate()
    // would have; a bare forward pass leaks them, megabytes per utterance.
    for (const tensor of Object.values(outputs)) {
      if (tensor.location === 'gpu-buffer') tensor.dispose?.();
    }

    // Softmax over the language tokens only.
    const logits = outputs.logits.data;
    let best = { token: '', logit: Number.NEGATIVE_INFINITY };
    for (const [token, id] of Object.entries(languages)) {
      if (logits[id] > best.logit) best = { token, logit: logits[id] };
    }
    let mass = 0;
    for (const id of Object.values(languages)) mass += Math.exp(logits[id] - best.logit);
    return { language: best.token.slice(2, -2), probability: 1 / mass };
  };
}

/**
 * Whisper as the app runs it: transcribes in the language it is given, and
 * otherwise works the language out itself (WhisperLanguageTracker decides
 * how often to ask). Shared by the browser worker and the Node engine of the
 * recording replay tests, so both recognize in exactly the same way.
 */
export class WhisperRecognizer {
  readonly #transcriber: WhisperPipeline;
  readonly #detect: (audio: Float32Array) => Promise<LanguageGuess>;
  readonly #tracker = new WhisperLanguageTracker();

  constructor(
    transcriber: WhisperPipeline,
    detect: (audio: Float32Array) => Promise<LanguageGuess>
  ) {
    this.#transcriber = transcriber;
    this.#detect = detect;
  }

  /** Transcribe one utterance; an undefined `language` means auto-detect. */
  async transcribe(audio: Float32Array, language?: string): Promise<AsrResult> {
    return whisperTranscribe(this.#transcriber, audio, language ?? (await this.#language(audio)));
  }

  /** Forget the detected language — a new capture session may be another video. */
  reset(): void {
    this.#tracker.reset();
  }

  async #language(audio: Float32Array): Promise<string | undefined> {
    const audioMs = (audio.length / 16_000) * 1000;
    let guess: LanguageGuess | null = null;
    if (this.#tracker.needsDetection(audioMs)) {
      guess = await this.#detect(audio);
      this.#tracker.observe(guess, audioMs);
    }
    // Until something convincing is heard, the best guess beats assuming English.
    return this.#tracker.language ?? guess?.language;
  }
}
