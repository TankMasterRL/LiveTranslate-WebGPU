import { describe, expect, it, vi } from 'vitest';
import { createCohereSessions, type CohereModelBytes } from './session';

// A fake onnxruntime-web: sessions with the export's I/O names that record
// their creation options and feeds, and tensors that record disposal. The
// real graphs run in cohere.integration.test.ts; this pins the wiring that
// test cannot see — which outputs stay on the GPU, and that every GPU
// buffer is released.

class FakeTensor {
  disposed = false;
  constructor(
    readonly type: string,
    readonly data: unknown,
    readonly dims: readonly number[],
    readonly label = 'cpu'
  ) {}
  dispose() {
    this.disposed = true;
  }
}

const LAYERS = [0, 1, 2, 3];
const cache = (kind: 'self' | 'cross') =>
  LAYERS.flatMap((layer) =>
    ['keys', 'values'].map((part) => `cache.${kind}_attention_cache.layers.${layer}.${part}`)
  );

interface CreateCall {
  name: string;
  options: Record<string, unknown>;
}

function fakeOrt(overrides: { decoderInputs?: string[] } = {}) {
  const creates: CreateCall[] = [];
  const runs: Record<string, Array<Record<string, FakeTensor>>> = {
    encoder: [],
    cache_init: [],
    decoder: []
  };
  const produced: FakeTensor[] = [];
  const make = (label: string, dims: number[] = [1]) => {
    const tensor = new FakeTensor('float32', new Float32Array(1), dims, label);
    produced.push(tensor);
    return tensor;
  };
  let decoderStep = 0;

  const graphs: Record<
    string,
    { inputNames: string[]; outputNames: string[]; run: () => Record<string, FakeTensor> }
  > = {
    encoder: {
      inputNames: ['input_features', 'input.attention_mask'],
      outputNames: ['last_hidden_state', 'output.attention_mask'],
      run: () => ({
        last_hidden_state: make('hidden'),
        'output.attention_mask': make('encoder-mask')
      })
    },
    cache_init: {
      inputNames: ['encoder_outputs.last_hidden_state', 'encoder_outputs.attention_mask'],
      outputNames: cache('cross'),
      run: () => Object.fromEntries(cache('cross').map((name) => [name, make(`cross:${name}`)]))
    },
    decoder: {
      inputNames: overrides.decoderInputs ?? [
        'decoder_input_ids',
        'encoder_outputs.attention_mask',
        ...cache('self').map((name) => `input.${name}`),
        ...cache('cross').map((name) => `input.${name}`)
      ],
      outputNames: ['logits', ...cache('self').map((name) => `output.${name}`)],
      run: () => {
        decoderStep++;
        return {
          logits: new FakeTensor('float32', Float32Array.from([decoderStep]), [1, 1, 1]),
          ...Object.fromEntries(
            cache('self').map((name) => [`output.${name}`, make(`self${decoderStep}:${name}`)])
          )
        };
      }
    }
  };
  // Graphs are told apart by their model bytes' first byte.
  const byMarker = ['encoder', 'cache_init', 'decoder'];

  const ort = {
    env: { wasm: {} as { numThreads?: number } },
    Tensor: FakeTensor,
    InferenceSession: {
      create: vi.fn(async (model: Uint8Array, options: Record<string, unknown>) => {
        const name = byMarker[model[0]];
        creates.push({ name, options });
        const graph = graphs[name];
        return {
          inputNames: graph.inputNames,
          outputNames: graph.outputNames,
          run: async (feeds: Record<string, FakeTensor>) => {
            runs[name].push(feeds);
            return graph.run();
          }
        };
      })
    }
  };
  return { ort, creates, runs, produced };
}

const bytes = (): CohereModelBytes => ({
  encoder: { model: Uint8Array.of(0), data: new Uint8Array(1) },
  cacheInit: { model: Uint8Array.of(1), data: new Uint8Array(1) },
  decoder: { model: Uint8Array.of(2), data: new Uint8Array(1) }
});

const features = { features: new Float32Array(5 * 128), frames: 5, validFrames: 4 };

async function setup(backend: 'webgpu' | 'wasm', overrides = {}) {
  const fake = fakeOrt(overrides);
  const sessions = await createCohereSessions(bytes(), backend, async () => fake.ort as never);
  return { ...fake, sessions };
}

describe('createCohereSessions', () => {
  it('creates the three graphs one at a time on the pipeline backend', async () => {
    const { creates, ort } = await setup('webgpu');
    expect(creates.map((call) => call.name)).toEqual(['encoder', 'cache_init', 'decoder']);
    for (const call of creates) {
      expect(call.options.executionProviders).toEqual(['webgpu']);
      expect(call.options.externalData).toEqual([
        { path: 'model.onnx.data', data: expect.any(Uint8Array) }
      ]);
    }
    expect(ort.env.wasm.numThreads).toBe(1);
  });

  it('keeps everything but the logits and the encoder mask on the GPU', async () => {
    const { creates } = await setup('webgpu');
    const [encoder, cacheInit, decoder] = creates.map(
      (call) => call.options.preferredOutputLocation as Record<string, string>
    );
    expect(encoder).toEqual({
      last_hidden_state: 'gpu-buffer',
      'output.attention_mask': 'cpu'
    });
    expect(Object.keys(cacheInit).sort()).toEqual(cache('cross').sort());
    expect(new Set(Object.values(cacheInit))).toEqual(new Set(['gpu-buffer']));
    expect(decoder.logits).toBe('cpu');
    for (const name of cache('self')) expect(decoder[`output.${name}`]).toBe('gpu-buffer');
  });

  it('leaves output locations alone on the wasm backend', async () => {
    const { creates } = await setup('wasm');
    for (const call of creates) {
      expect(call.options.executionProviders).toEqual(['wasm']);
      expect(call.options.preferredOutputLocation).toBeUndefined();
    }
  });

  it('refuses an export whose graphs lack the expected caches, at load', async () => {
    await expect(setup('wasm', { decoderInputs: ['decoder_input_ids'] })).rejects.toThrow(
      /decoder graph has no input input\.cache\.self_attention_cache\.layers\.0\.keys/
    );
  });

  it('feeds the encoder the features and a mask over the valid frames', async () => {
    const { sessions, runs } = await setup('wasm');
    await sessions.encode(features);
    const feeds = runs.encoder[0];
    expect(feeds.input_features.dims).toEqual([1, 5, 128]);
    expect(feeds['input.attention_mask'].type).toBe('bool');
    expect(Array.from(feeds['input.attention_mask'].data as Uint8Array)).toEqual([1, 1, 1, 1, 0]);
  });

  it('hands the encoder output to cache_init, then releases it', async () => {
    const { sessions, runs, produced } = await setup('webgpu');
    await sessions.encode(features);
    const hidden = produced.find((t) => t.label === 'hidden')!;
    expect(runs.cache_init[0]['encoder_outputs.last_hidden_state']).toBe(hidden);
    expect(hidden.disposed).toBe(true);
  });

  it('starts the self-attention cache empty and threads it from step to step', async () => {
    const { sessions, runs } = await setup('webgpu');
    const decoding = await sessions.encode(features);
    await decoding.step(13764);
    await decoding.step(7);

    const [first, second] = runs.decoder;
    const selfKey = `input.${cache('self')[0]}`;
    expect(first[selfKey].dims).toEqual([1, 4, 0, 128]);
    expect((second[selfKey] as FakeTensor).label).toBe(`self1:${cache('self')[0]}`);
    expect(Array.from(first.decoder_input_ids.data as BigInt64Array)).toEqual([13764n]);
    expect(first.decoder_input_ids.dims).toEqual([1, 1]);
    // The cross-attention caches and encoder mask are the same every step.
    const crossKey = `input.${cache('cross')[0]}`;
    expect(second[crossKey]).toBe(first[crossKey]);
    expect(second['encoder_outputs.attention_mask']).toBe(first['encoder_outputs.attention_mask']);
  });

  it('returns the logits and frees each replaced cache as it goes', async () => {
    const { sessions, produced } = await setup('webgpu');
    const decoding = await sessions.encode(features);
    expect(Array.from(await decoding.step(1))).toEqual([1]);
    expect(Array.from(await decoding.step(2))).toEqual([2]);

    const step1 = produced.filter((t) => t.label.startsWith('self1:'));
    const step2 = produced.filter((t) => t.label.startsWith('self2:'));
    expect(step1.every((t) => t.disposed)).toBe(true);
    expect(step2.some((t) => t.disposed)).toBe(false);
  });

  it('releases every cache on dispose, once, and refuses later steps', async () => {
    const { sessions, produced } = await setup('webgpu');
    const decoding = await sessions.encode(features);
    await decoding.step(1);
    decoding.dispose();
    decoding.dispose();

    const held = produced.filter(
      (t) => t.label.startsWith('self1:') || t.label.startsWith('cross:')
    );
    expect(held).toHaveLength(16);
    expect(held.every((t) => t.disposed)).toBe(true);
    await expect(decoding.step(2)).rejects.toThrow(/released/);
  });
});
