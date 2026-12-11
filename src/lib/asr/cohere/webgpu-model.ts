import { applyModelHost } from '../../model-host';
import { COHERE_FILES, cohereFileUrl, type CohereFile } from './model';

/**
 * A second ONNX export of Cohere Transcribe 2 Nano — rjwittams' (Apache 2.0),
 * made for a WebGPU web app — which the panel offers beside the default one
 * (model.ts) on WebGPU only. Same weights, same tokens, same accuracy (it
 * transcribed the Korean and English FLEURS clips as well as the default
 * export), but packed differently:
 *  - two graphs, not three: the encoder emits the decoder's cross-attention
 *    K/V itself, and takes only the valid feature frames (no attention mask);
 *  - a decoder fused into GroupQueryAttention / MultiHeadAttention kernels
 *    that takes any number of tokens per call, so the prompt runs in one call;
 *  - asymmetric 4-bit weights, ~300MB in all (vs ~480MB), and an fp16 encoder
 *    for adapters with `shader-f16`.
 * On WebGPU it needs onnxruntime-web's native WebGPU build (webgpu-session.ts).
 * It is not offered on the WASM fallback: its 4-bit kernels (the 16384-wide
 * lm_head above all) cost ~335ms a token there, nearly twice the default
 * export's.
 *
 * The repo ships no tokenizer or feature-extractor tables; the default
 * export's pinned tokenizer.json and frontend.f32 serve it unchanged.
 */
export const COHERE_WEBGPU_MODEL_ID = 'rjwittams/cohere-transcribe-2-nano-onnx-q4';

/** The export's commit; pinned for the same reason as COHERE_REVISION. */
export const COHERE_WEBGPU_REVISION = '9cc0018099d977756fb517f2f03c118a7661b661';

/** Hub URL for one of this export's files; honors a VITE_MODEL_HOST-style mirror. */
export function cohereWebGpuFileUrl(file: string, modelHost?: string | null): string {
  const target = { remoteHost: 'https://huggingface.co' };
  applyModelHost(target, modelHost);
  return `${target.remoteHost}/${COHERE_WEBGPU_MODEL_ID}/resolve/${COHERE_WEBGPU_REVISION}/${file}`;
}

/**
 * One graph: the .onnx and the weights file it references by name. The pins
 * are the export's manifest.json SHA-256s, which are also its Git LFS oids;
 * scripts/fetch-cohere-webgpu.mjs carries the same ones.
 */
export interface CohereWebGpuGraph {
  graph: CohereFile;
  data: CohereFile;
}

export type CohereEncoderPrecision = 'fp16' | 'fp32';

export const COHERE_WEBGPU_ENCODERS: Readonly<Record<CohereEncoderPrecision, CohereWebGpuGraph>> = {
  /** fp16 activations inside, fp32 in and out: needs `shader-f16`. */
  fp16: {
    graph: {
      name: 'encoder-fp16.onnx',
      sha256: '6cedf12c12bf5105f14f8ce2c8147cb3b3ea50bd3279c280c15daea279fe8a70',
      bytes: 728_663
    },
    data: {
      name: 'encoder-fp16.onnx.data',
      sha256: 'cf98a431871280f6ebd481d92f6f43577186950a5318e548567c0dea9f36152b',
      bytes: 213_176_832
    }
  },
  fp32: {
    graph: {
      name: 'encoder.onnx',
      sha256: '54c4b2730e5ab9d4aa07fe8fe5f2c12d6119be672cfe2fab8a3dab5e4caff162',
      bytes: 863_923
    },
    data: {
      name: 'encoder.onnx.data',
      sha256: 'e16816f27c11cfb0eb1f18ea5b74cf679a46cbea73710607368637e0b7ef63ff',
      bytes: 237_529_088
    }
  }
};

export const COHERE_WEBGPU_DECODER: CohereWebGpuGraph = {
  graph: {
    name: 'decoder.onnx',
    sha256: 'f08f34ae80458cd74e5a5eae16947b8eeb0f3a569c5df50ce80955e72d35748e',
    bytes: 36_711
  },
  data: {
    name: 'decoder.onnx.data',
    sha256: '2de24f541f534126dbda64d8d4eb2aa6dac2bcd8f210143736a7383e36d5405e',
    bytes: 54_906_880
  }
};

/** The default export's files this one uses: its tokenizer and mel tables. */
const SHARED_FILES = COHERE_FILES.filter(
  (file) => file.name === 'tokenizer.json' || file.name === 'frontend.f32'
);

/** A file to download: where from, and its pin. */
export interface CohereDownload extends CohereFile {
  url: string;
}

/** One graph's two files, from this export. */
export function cohereWebGpuGraphDownloads(
  graph: CohereWebGpuGraph,
  modelHost?: string | null
): CohereDownload[] {
  return [graph.graph, graph.data].map((file) => ({
    ...file,
    url: cohereWebGpuFileUrl(file.name, modelHost)
  }));
}

/**
 * Everything the worker downloads for one encoder precision, smallest-first
 * so a broken mirror or pin fails before the encoder weights. A mirror must
 * carry both repos.
 */
export function cohereWebGpuDownloads(
  precision: CohereEncoderPrecision,
  modelHost?: string | null
): CohereDownload[] {
  const shared = SHARED_FILES.map((file) => ({
    ...file,
    url: cohereFileUrl(file.name, modelHost)
  }));
  return [
    ...shared,
    ...cohereWebGpuGraphDownloads(COHERE_WEBGPU_ENCODERS[precision], modelHost),
    ...cohereWebGpuGraphDownloads(COHERE_WEBGPU_DECODER, modelHost)
  ].sort((a, b) => a.bytes - b.bytes);
}
