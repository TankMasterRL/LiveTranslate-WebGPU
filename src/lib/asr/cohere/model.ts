import { applyModelHost } from '../../model-host';

/**
 * Cohere Transcribe 2 Nano (CohereLabs/cohere-transcribe-2.0-nano, 450M
 * parameters, Apache 2.0): a FastConformer encoder with a small Transformer
 * decoder, prompt-conditioned on a language and a transcript mode, for 14
 * languages. The upstream repo is PyTorch-only and transformers.js has no
 * support for the `cohere_asr_v2` architecture, so the app runs a community
 * ONNX export on onnxruntime-web directly, like Nemotron.
 *
 * The export (whisperian's conversion, republished unpacked by melser with
 * per-file checksums) splits the model into three graphs — encoder,
 * cross-attention cache initializer, and a decoder that takes one token per
 * call with a self-attention cache — and quantizes every MatMul to 4 bits
 * (com.microsoft::MatMulNBits, symmetric, block 32), ~482MB in all. Its
 * FORMAT.md and model_io.json document the I/O; the timestamp heads are
 * omitted, which costs nothing here (the pipeline makes one cue per chunk).
 */
export const COHERE_MODEL_ID = 'melser/cohere-transcribe-2.0-nano-onnx';

/**
 * The export's commit. Unlike Nemotron (fetched from `main`), the URLs carry
 * the revision: this is a days-old community repo, and a re-push to `main`
 * would trip the SHA-256 pins and take the engine down, while a pinned commit
 * keeps serving the bytes that were verified.
 */
export const COHERE_REVISION = '8b08c53298bcb9277bd25bdc16f86126a27a9449';

/** Hub URL for one model file; honors a VITE_MODEL_HOST-style mirror. */
export function cohereFileUrl(file: string, modelHost?: string | null): string {
  const target = { remoteHost: 'https://huggingface.co' };
  applyModelHost(target, modelHost);
  return `${target.remoteHost}/${COHERE_MODEL_ID}/resolve/${COHERE_REVISION}/${file}`;
}

export interface CohereFile {
  /** Path inside the repo; the worker keys the downloaded bytes by it. */
  name: string;
  /**
   * SHA-256 pin enforced by cachedFetch on every load. The binary files'
   * pins are their Git LFS oids (an LFS oid is the content's SHA-256), and
   * all of them match the export's own SHA256SUMS. scripts/fetch-cohere.mjs
   * carries the same pins. To upgrade, verify the new files out-of-band and
   * re-pin everything — here, in the fetch script and the revision — together.
   */
  sha256: string;
  /** Exact size, used to weight download progress across files. */
  bytes: number;
}

/**
 * Everything the worker downloads, smallest-first so early progress is cheap
 * and a broken mirror or pin fails before the 369MB encoder weights.
 */
export const COHERE_FILES: readonly CohereFile[] = [
  {
    name: 'cache_init/model.onnx',
    sha256: '32736cb129c7929aa5b2e37ae864981eff86832c7e66c1f39ed1c873d48e0f15',
    bytes: 13_286
  },
  {
    name: 'decoder/model.onnx',
    sha256: '217598cecc5bd27cfea934d73c6985d8e603d95500629db2e4116bbcd30f8ca4',
    bytes: 81_613
  },
  {
    name: 'frontend.f32',
    sha256: '9146ac7cbdcc9daa9d28e4ef7ee9959b44a6990a30e8af2698ead4ab49176f9f',
    bytes: 133_184
  },
  {
    name: 'encoder/model.onnx',
    sha256: '843be8dcae072d316b6f6bbe3fe2f11ecf5c61db4d467d23479d3a155478d364',
    bytes: 525_638
  },
  {
    name: 'tokenizer.json',
    sha256: 'e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5',
    bytes: 1_816_684
  },
  {
    name: 'cache_init/model.onnx.data',
    sha256: 'd9b3bc0ec71c2166733d0c6bf0bd11cdbf305ea2d50c0f1c997e2ae6b8d1a438',
    bytes: 5_734_400
  },
  {
    name: 'decoder/model.onnx.data',
    sha256: 'd920308c540eda9bbd5b704ceb0abfc4bc89c8621c86903418baf24c3a786369',
    bytes: 103_862_272
  },
  {
    name: 'encoder/model.onnx.data',
    sha256: '8447360f0ff3d0996b83f4864ff0e4a01649c5e06225a7fa4a8b222d72f22870',
    bytes: 369_399_808
  }
];

/**
 * Constants of the model and its reference preprocessing
 * (processor_config.json, transformers' CohereAsrFeatureExtractor) and
 * decoding (config.json, generation_config.json).
 */
export const COHERE = {
  sampleRate: 16_000,
  nFft: 512,
  hopLength: 160,
  winLength: 400,
  nMels: 128,
  preemphasis: 0.97,
  /** Additive guard inside the log: log(melPower + 2^-24). */
  logGuard: 2 ** -24,
  /** Added to each mel bin's standard deviation before normalizing. */
  normEpsilon: 1e-5,
  /** Decoder self-attention: key/value heads (grouped-query) and head size. */
  decoderLayers: 4,
  decoderKvHeads: 4,
  decoderHeadDim: 128,
  /** Prompt plus generated tokens, per generation_config.json. */
  maxLength: 512
} as const;

/** The transcript modes the decoder prompt can ask for. */
export type CohereTranscriptMode = 'verbatim' | 'clean';

/**
 * The model's languages (processor_config.json `prompt_slots.language`): each
 * has a `<|xx|>` prompt token, and `<|unklang|>` has the model detect it.
 */
export const COHERE_LANGUAGES: ReadonlySet<string> = new Set([
  'ar',
  'de',
  'el',
  'en',
  'es',
  'fr',
  'it',
  'ja',
  'ko',
  'nl',
  'pl',
  'pt',
  'vi',
  'zh'
]);

/**
 * Reduce the panel's spoken-language setting (a locale such as "ko-KR", a
 * bare code, or "auto") to the model's language code. Auto, and any language
 * the model has no token for, give undefined — detection — rather than an
 * error: a wrong hint must never break transcription.
 */
export function cohereLanguage(setting: string | undefined): string | undefined {
  if (!setting || setting === 'auto') return undefined;
  const code = setting.split('-')[0].toLowerCase();
  return COHERE_LANGUAGES.has(code) ? code : undefined;
}
