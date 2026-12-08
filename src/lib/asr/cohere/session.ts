import type { Tensor } from 'onnxruntime-web';
import type { AsrBackend } from '../../pipeline.svelte';
import type { CohereDecoding, CohereSessions } from './engine';
import type { CohereFeatures } from './features';
import { COHERE } from './model';

/**
 * onnxruntime-web plumbing for the export's three graphs (FORMAT.md,
 * model_io.json), reduced to the two calls the engine drives:
 *   encoder:    input_features [1,T,128] f32, input.attention_mask [1,T] bool
 *            →  last_hidden_state [1,T',768], output.attention_mask [1,T'] i32
 *               (T' = (T−1)/8 + 1)
 *   cache_init: encoder_outputs.last_hidden_state, encoder_outputs.attention_mask
 *            →  cache.cross_attention_cache.layers.{0-3}.{keys,values} [1,8,T',128]
 *   decoder:    decoder_input_ids [1,1] i64, encoder_outputs.attention_mask,
 *               input.cache.self_attention_cache.layers.{0-3}.{keys,values} [1,4,S,128],
 *               input.cache.cross_attention_cache.layers.{0-3}.{keys,values}
 *            →  logits [1,1,16384], output.cache.self_attention_cache.… [1,4,S+1,128]
 *
 * All three graphs run on the pipeline's backend. On WebGPU, everything that
 * is only ever fed to another graph stays a GPU buffer (preferredOutputLocation
 * 'gpu-buffer') — the encoder output, the cross-attention caches, and the
 * self-attention caches that grow by one row per token — and only the logits
 * are read back. Otherwise every token would download its caches and upload
 * them again with the cross-attention caches, megabytes per step. Unlike
 * Nemotron's RNN-T joint, the decoder is far too big for the WASM backend to
 * keep up: its 4-bit MatMuls cost ~210ms a token there.
 */

export interface CohereModelBytes {
  encoder: { model: Uint8Array; data: Uint8Array };
  cacheInit: { model: Uint8Array; data: Uint8Array };
  decoder: { model: Uint8Array; data: Uint8Array };
}

type OrtModule = typeof import('onnxruntime-web');

const LAYERS = Array.from({ length: COHERE.decoderLayers }, (_, layer) => layer);
const KINDS = ['keys', 'values'] as const;
const cacheNames = (cache: 'self' | 'cross') =>
  LAYERS.flatMap((layer) =>
    KINDS.map((kind) => `cache.${cache}_attention_cache.layers.${layer}.${kind}`)
  );
/** Cache tensors by their bare name; the graphs prefix it with input./output. */
const SELF_CACHE = cacheNames('self');
const CROSS_CACHE = cacheNames('cross');

const ENCODER_HIDDEN = 'last_hidden_state';
const ENCODER_MASK = 'output.attention_mask';

/** Fail the load, not the first utterance, when an export's I/O differs. */
function expectNames(graph: string, kind: string, actual: readonly string[], wanted: string[]) {
  const missing = wanted.filter((name) => !actual.includes(name));
  if (missing.length > 0) {
    throw new Error(`Cohere ${graph} graph has no ${kind} ${missing.join(', ')}.`);
  }
}

export async function createCohereSessions(
  bytes: CohereModelBytes,
  backend: AsrBackend,
  loadOrt: () => Promise<OrtModule> = () => import('onnxruntime-web')
): Promise<CohereSessions> {
  const ort = await loadOrt();
  // Single-threaded WASM: cross-origin isolation would break the YouTube
  // embed, so there is no SharedArrayBuffer (same constraint as Silero).
  ort.env.wasm.numThreads = 1;
  const onGpu = backend === 'webgpu';

  const create = (
    source: { model: Uint8Array; data: Uint8Array },
    gpuOutputs: Record<string, 'gpu-buffer' | 'cpu'>
  ) =>
    ort.InferenceSession.create(source.model, {
      executionProviders: [backend],
      // Each graph names its weights file model.onnx.data, beside itself.
      externalData: [{ path: 'model.onnx.data', data: source.data }],
      ...(onGpu ? { preferredOutputLocation: gpuOutputs } : {})
    });

  // One at a time: sessions on one backend initialize it once, and creating
  // them in sequence bounds the peak memory of uploading the weights.
  const encoder = await create(bytes.encoder, {
    [ENCODER_HIDDEN]: 'gpu-buffer',
    [ENCODER_MASK]: 'cpu'
  });
  const cacheInit = await create(
    bytes.cacheInit,
    Object.fromEntries(CROSS_CACHE.map((name) => [name, 'gpu-buffer' as const]))
  );
  const decoder = await create(bytes.decoder, {
    logits: 'cpu',
    ...Object.fromEntries(SELF_CACHE.map((name) => [`output.${name}`, 'gpu-buffer' as const]))
  });

  expectNames('encoder', 'output', encoder.outputNames, [ENCODER_HIDDEN, ENCODER_MASK]);
  expectNames('cache_init', 'output', cacheInit.outputNames, CROSS_CACHE);
  expectNames('decoder', 'input', decoder.inputNames, [
    ...SELF_CACHE.map((name) => `input.${name}`),
    ...CROSS_CACHE.map((name) => `input.${name}`)
  ]);
  expectNames('decoder', 'output', decoder.outputNames, [
    'logits',
    ...SELF_CACHE.map((name) => `output.${name}`)
  ]);

  const emptySelfCache = () =>
    new ort.Tensor('float32', new Float32Array(0), [
      1,
      COHERE.decoderKvHeads,
      0,
      COHERE.decoderHeadDim
    ]);

  return {
    async encode(input: CohereFeatures): Promise<CohereDecoding> {
      const mask = new Uint8Array(input.frames).fill(1, 0, input.validFrames);
      const encoded = await encoder.run({
        input_features: new ort.Tensor('float32', input.features, [1, input.frames, COHERE.nMels]),
        'input.attention_mask': new ort.Tensor('bool', mask, [1, input.frames])
      });
      const encoderMask = encoded[ENCODER_MASK];
      const hidden = encoded[ENCODER_HIDDEN];
      let crossOut: Record<string, Tensor>;
      try {
        crossOut = await cacheInit.run({
          'encoder_outputs.last_hidden_state': hidden,
          'encoder_outputs.attention_mask': encoderMask
        });
      } finally {
        hidden.dispose();
      }

      const cross: Record<string, Tensor> = {};
      for (const name of CROSS_CACHE) cross[`input.${name}`] = crossOut[name];
      let selfCache: Record<string, Tensor> = {};
      for (const name of SELF_CACHE) selfCache[`input.${name}`] = emptySelfCache();
      let disposed = false;

      return {
        async step(token: number): Promise<Float32Array> {
          if (disposed) throw new Error('Cohere decoding was already released.');
          const out = await decoder.run({
            decoder_input_ids: new ort.Tensor('int64', BigInt64Array.from([BigInt(token)]), [1, 1]),
            'encoder_outputs.attention_mask': encoderMask,
            ...selfCache,
            ...cross
          });
          // The grown caches replace the ones just fed; free those now, or a
          // GPU buffer per layer and token would pile up until the utterance ends.
          const grown: Record<string, Tensor> = {};
          for (const name of SELF_CACHE) grown[`input.${name}`] = out[`output.${name}`];
          for (const tensor of Object.values(selfCache)) tensor.dispose();
          selfCache = grown;
          return out.logits.data as Float32Array;
        },
        dispose() {
          if (disposed) return;
          disposed = true;
          for (const tensor of [...Object.values(selfCache), ...Object.values(cross)]) {
            tensor.dispose();
          }
        }
      };
    }
  };
}
