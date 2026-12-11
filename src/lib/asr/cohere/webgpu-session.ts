import type { InferenceSession, Tensor } from 'onnxruntime-web';
import type { AsrBackend } from '../../pipeline.svelte';
import type { CohereDecoding, CohereSessions } from './engine';
import type { CohereFeatures } from './features';
import { COHERE } from './model';

/**
 * onnxruntime-web plumbing for the WebGPU export's two graphs
 * (webgpu-model.ts), reduced to the calls the engine drives:
 *   encoder: features [1,T,128] f32 (the valid frames only — no mask)
 *         →  cross_k, cross_v [4,8,T',128] (every decoder layer's
 *            cross-attention K/V), h_ts, h_wb (word alignment; not fetched)
 *   decoder: input_ids [1,n] i64, past_{k,v}_{0-3} [1,4,S,128] f32,
 *            cross_k, cross_v, seqlens_k [1] i32 = S+n−1,
 *            total_seq_len [] i32 = S+n
 *         →  logits [1,16384] (after the last token), present_{k,v}_{0-3}
 *            [1,4,S+n,128]
 *
 * The decoder takes any number of tokens per call (GroupQueryAttention), so
 * the prompt is prefilled in one call. As in session.ts, everything on WebGPU
 * that only feeds another graph stays a GPU buffer and only the logits are
 * read back.
 *
 * The webgpu backend needs onnxruntime-web's native WebGPU EP build
 * (`onnxruntime-web/webgpu`). The default build's JSEP kernels fail this
 * export's depthwise convolution ("FILTER_IN_CHANNEL should be equal to
 * DATA_CHANNEL") at the first encode. Unlike the `/jspi` build that Nemotron
 * loads, this one suspends WASM on GPU readback with Asyncify, so it needs
 * nothing beyond WebGPU itself.
 */

/** One graph's bytes, and the weights path its .onnx references. */
export interface CohereGraphBytes {
  model: Uint8Array;
  data: Uint8Array;
  dataPath: string;
}

export interface CohereWebGpuGraphBytes {
  encoder: CohereGraphBytes;
  decoder: CohereGraphBytes;
}

type OrtModule = typeof import('onnxruntime-web');

export interface CohereWebGpuSessionOptions {
  /** 'webgpu' in the app; the real-model test runs the export on Node's 'wasm'. */
  backend?: AsrBackend;
  loadOrt?: () => Promise<OrtModule>;
  /**
   * The fp32 encoder, fetched only if `encoder` (the fp16 one) fails to load —
   * as it does where the browser lacks fp16 kernels.
   */
  fallbackEncoder?: () => Promise<CohereGraphBytes>;
}

const LAYERS = Array.from({ length: COHERE.decoderLayers }, (_, layer) => layer);
const PAST = LAYERS.flatMap((layer) => [`past_k_${layer}`, `past_v_${layer}`]);
const present = (past: string) => past.replace('past', 'present');
const CROSS = ['cross_k', 'cross_v'];

/** Fail the load, not the first utterance, when an export's I/O differs. */
function expectNames(graph: string, kind: string, actual: readonly string[], wanted: string[]) {
  const missing = wanted.filter((name) => !actual.includes(name));
  if (missing.length > 0) {
    throw new Error(`Cohere ${graph} graph has no ${kind} ${missing.join(', ')}.`);
  }
}

export async function createCohereWebGpuSessions(
  bytes: CohereWebGpuGraphBytes,
  {
    backend = 'webgpu',
    loadOrt = () => import('onnxruntime-web/webgpu'),
    fallbackEncoder
  }: CohereWebGpuSessionOptions = {}
): Promise<CohereSessions> {
  const ort = await loadOrt();
  // Single-threaded WASM: cross-origin isolation would break the YouTube
  // embed, so there is no SharedArrayBuffer (same constraint as Silero).
  ort.env.wasm.numThreads = 1;
  const onGpu = backend === 'webgpu';

  const create = (
    source: CohereGraphBytes,
    gpuOutputs: Record<string, 'gpu-buffer' | 'cpu'>
  ): Promise<InferenceSession> =>
    ort.InferenceSession.create(source.model, {
      executionProviders: [backend],
      externalData: [{ path: source.dataPath, data: source.data }],
      ...(onGpu ? { preferredOutputLocation: gpuOutputs } : {})
    });

  // One at a time: two WebGPU sessions created at once can fail, and in
  // sequence the peak memory of uploading the weights stays bounded.
  const encoderOutputs = Object.fromEntries(CROSS.map((name) => [name, 'gpu-buffer' as const]));
  let encoder: InferenceSession;
  try {
    encoder = await create(bytes.encoder, encoderOutputs);
  } catch (err) {
    if (!fallbackEncoder) throw err;
    console.warn('Cohere fp16 encoder failed to load; using the fp32 one.', err);
    encoder = await create(await fallbackEncoder(), encoderOutputs);
  }
  const decoder = await create(bytes.decoder, {
    logits: 'cpu',
    ...Object.fromEntries(PAST.map((name) => [present(name), 'gpu-buffer' as const]))
  });

  expectNames('encoder', 'input', encoder.inputNames, ['features']);
  expectNames('encoder', 'output', encoder.outputNames, CROSS);
  expectNames('decoder', 'input', decoder.inputNames, [
    'input_ids',
    ...PAST,
    ...CROSS,
    'seqlens_k',
    'total_seq_len'
  ]);
  expectNames('decoder', 'output', decoder.outputNames, ['logits', ...PAST.map(present)]);

  const emptyCache = () =>
    new ort.Tensor('float32', new Float32Array(0), [
      1,
      COHERE.decoderKvHeads,
      0,
      COHERE.decoderHeadDim
    ]);

  return {
    async encode(input: CohereFeatures): Promise<CohereDecoding> {
      // The export has no attention mask, so it gets only the valid frames;
      // the extractor's padding row would otherwise be attended to.
      const frames = input.features.subarray(0, input.validFrames * COHERE.nMels);
      const encoded = await encoder.run(
        { features: new ort.Tensor('float32', frames, [1, input.validFrames, COHERE.nMels]) },
        CROSS
      );
      const cross: Record<string, Tensor> = {};
      for (const name of CROSS) cross[name] = encoded[name];

      let cache: Record<string, Tensor> = {};
      for (const name of PAST) cache[name] = emptyCache();
      let past = 0;
      let disposed = false;

      const run = async (tokens: readonly number[]): Promise<Float32Array> => {
        if (disposed) throw new Error('Cohere decoding was already released.');
        const total = past + tokens.length;
        const out = await decoder.run({
          input_ids: new ort.Tensor('int64', BigInt64Array.from(tokens, BigInt), [
            1,
            tokens.length
          ]),
          ...cache,
          ...cross,
          seqlens_k: new ort.Tensor('int32', Int32Array.of(total - 1), [1]),
          total_seq_len: new ort.Tensor('int32', Int32Array.of(total), [])
        });
        // The grown caches replace the ones just fed; free those now, or a
        // GPU buffer per layer and token would pile up until the utterance ends.
        const grown: Record<string, Tensor> = {};
        for (const name of PAST) grown[name] = out[present(name)];
        for (const tensor of Object.values(cache)) tensor.dispose();
        cache = grown;
        past = total;
        return out.logits.data as Float32Array;
      };

      return {
        step: (token) => run([token]),
        prefill: (tokens) => run(tokens),
        dispose() {
          if (disposed) return;
          disposed = true;
          for (const tensor of [...Object.values(cache), ...Object.values(cross)]) {
            tensor.dispose();
          }
        }
      };
    }
  };
}
