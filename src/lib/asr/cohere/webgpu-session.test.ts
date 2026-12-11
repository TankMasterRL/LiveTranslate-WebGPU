import { describe, expect, it, vi } from 'vitest';
import {
  createCohereWebGpuSessions,
  type CohereGraphBytes,
  type CohereWebGpuGraphBytes
} from './webgpu-session';

// A fake onnxruntime-web with the WebGPU export's two graphs: sessions that
// record their creation options and feeds, and tensors that record disposal.
// The real graphs run in webgpu-export.integration.test.ts (on Node's WASM
// backend); this pins what that test cannot see — which outputs stay on the
// GPU, and that every GPU buffer is released.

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
const PAST = LAYERS.flatMap((layer) => [`past_k_${layer}`, `past_v_${layer}`]);
const PRESENT = PAST.map((name) => name.replace('past', 'present'));

interface CreateCall {
  name: string;
  options: Record<string, unknown>;
}

function fakeOrt(overrides: { decoderInputs?: string[]; failEncoder?: string[] } = {}) {
  const creates: CreateCall[] = [];
  const runs: Record<string, Array<{ feeds: Record<string, FakeTensor>; fetches?: string[] }>> = {
    encoder: [],
    decoder: []
  };
  const produced: FakeTensor[] = [];
  const make = (label: string) => {
    const tensor = new FakeTensor('float32', new Float32Array(1), [1], label);
    produced.push(tensor);
    return tensor;
  };
  let decoderCall = 0;

  const graphs: Record<
    string,
    { inputNames: string[]; outputNames: string[]; run: () => Record<string, FakeTensor> }
  > = {
    encoder: {
      inputNames: ['features'],
      outputNames: ['cross_k', 'cross_v', 'h_ts', 'h_wb'],
      run: () => ({ cross_k: make('cross_k'), cross_v: make('cross_v') })
    },
    decoder: {
      inputNames: overrides.decoderInputs ?? [
        'input_ids',
        ...PAST,
        'cross_k',
        'cross_v',
        'seqlens_k',
        'total_seq_len'
      ],
      outputNames: ['logits', ...PRESENT],
      run: () => {
        decoderCall++;
        return {
          logits: new FakeTensor('float32', Float32Array.from([decoderCall]), [1, 1]),
          ...Object.fromEntries(
            PRESENT.map((name) => [name, make(`present${decoderCall}:${name}`)])
          )
        };
      }
    }
  };
  // Graphs are told apart by their model bytes' first byte.
  const byMarker = ['encoder-fp16', 'encoder-fp32', 'decoder'];

  const ort = {
    env: { wasm: {} as { numThreads?: number } },
    Tensor: FakeTensor,
    InferenceSession: {
      create: vi.fn(async (model: Uint8Array, options: Record<string, unknown>) => {
        const name = byMarker[model[0]];
        creates.push({ name, options });
        if (overrides.failEncoder?.includes(name)) throw new Error(`no ${name} kernels`);
        const graph = graphs[name.startsWith('encoder') ? 'encoder' : 'decoder'];
        const key = name.startsWith('encoder') ? 'encoder' : 'decoder';
        return {
          inputNames: graph.inputNames,
          outputNames: graph.outputNames,
          run: async (feeds: Record<string, FakeTensor>, fetches?: string[]) => {
            runs[key].push({ feeds, fetches });
            return graph.run();
          }
        };
      })
    }
  };
  return { ort, creates, runs, produced };
}

const graph = (marker: number, dataPath: string): CohereGraphBytes => ({
  model: Uint8Array.of(marker),
  data: new Uint8Array(1),
  dataPath
});
const fp16Encoder = () => graph(0, 'encoder-fp16.onnx.data');
const fp32Encoder = () => graph(1, 'encoder.onnx.data');
const bytes = (encoder = fp16Encoder()): CohereWebGpuGraphBytes => ({
  encoder,
  decoder: graph(2, 'decoder.onnx.data')
});

// Five frames of features, four of them valid: the extractor pads one row.
const features = {
  features: Float32Array.from({ length: 5 * 128 }, (_, i) => i),
  frames: 5,
  validFrames: 4
};

type FakeOrt = ReturnType<typeof fakeOrt>;
async function setup(
  backend: 'webgpu' | 'wasm' = 'webgpu',
  overrides: Parameters<typeof fakeOrt>[0] = {},
  options: { fallbackEncoder?: () => Promise<CohereGraphBytes> } = {}
) {
  const fake: FakeOrt = fakeOrt(overrides);
  const sessions = await createCohereWebGpuSessions(bytes(), {
    backend,
    loadOrt: async () => fake.ort as never,
    ...options
  });
  return { ...fake, sessions };
}

describe('createCohereWebGpuSessions', () => {
  it('creates the encoder, then the decoder, with each graph naming its own weights file', async () => {
    const { creates, ort } = await setup();
    expect(creates.map((call) => call.name)).toEqual(['encoder-fp16', 'decoder']);
    expect(creates[0].options.externalData).toEqual([
      { path: 'encoder-fp16.onnx.data', data: expect.any(Uint8Array) }
    ]);
    expect(creates[1].options.externalData).toEqual([
      { path: 'decoder.onnx.data', data: expect.any(Uint8Array) }
    ]);
    for (const call of creates) expect(call.options.executionProviders).toEqual(['webgpu']);
    expect(ort.env.wasm.numThreads).toBe(1);
  });

  it('loads the native WebGPU build of onnxruntime-web by default', async () => {
    // The default (JSEP) build fails this export's depthwise convolution
    // ("FILTER_IN_CHANNEL should be equal to DATA_CHANNEL"); the loader is
    // only overridden by tests.
    const fake = fakeOrt();
    vi.doMock('onnxruntime-web/webgpu', () => fake.ort);
    try {
      await createCohereWebGpuSessions(bytes());
      expect(fake.creates.map((call) => call.name)).toEqual(['encoder-fp16', 'decoder']);
    } finally {
      vi.doUnmock('onnxruntime-web/webgpu');
    }
  });

  it('keeps the cross-attention and self-attention caches on the GPU, logits on the CPU', async () => {
    const { creates } = await setup();
    const [encoder, decoder] = creates.map(
      (call) => call.options.preferredOutputLocation as Record<string, string>
    );
    expect(encoder).toEqual({ cross_k: 'gpu-buffer', cross_v: 'gpu-buffer' });
    expect(decoder.logits).toBe('cpu');
    for (const name of PRESENT) expect(decoder[name]).toBe('gpu-buffer');
  });

  it('leaves output locations alone on the wasm backend (the real-model test)', async () => {
    const { creates } = await setup('wasm');
    for (const call of creates) {
      expect(call.options.executionProviders).toEqual(['wasm']);
      expect(call.options.preferredOutputLocation).toBeUndefined();
    }
  });

  it('refuses an export whose decoder lacks the expected inputs, at load', async () => {
    await expect(setup('webgpu', { decoderInputs: ['input_ids'] })).rejects.toThrow(
      /decoder graph has no input past_k_0/
    );
  });

  it('falls back to the fp32 encoder when the fp16 one cannot be created', async () => {
    const fallbackEncoder = vi.fn(async () => fp32Encoder());
    const { creates } = await setup(
      'webgpu',
      { failEncoder: ['encoder-fp16'] },
      { fallbackEncoder }
    );
    expect(fallbackEncoder).toHaveBeenCalledOnce();
    expect(creates.map((call) => call.name)).toEqual(['encoder-fp16', 'encoder-fp32', 'decoder']);
    expect(creates[1].options.externalData).toEqual([
      { path: 'encoder.onnx.data', data: expect.any(Uint8Array) }
    ]);
  });

  it('fetches no fallback while the first encoder loads', async () => {
    const fallbackEncoder = vi.fn(async () => fp32Encoder());
    await setup('webgpu', {}, { fallbackEncoder });
    expect(fallbackEncoder).not.toHaveBeenCalled();
  });

  it('fails the load when the encoder cannot be created and there is no fallback', async () => {
    await expect(setup('webgpu', { failEncoder: ['encoder-fp16'] })).rejects.toThrow(
      /no encoder-fp16 kernels/
    );
  });

  it('feeds the encoder only the valid frames, and fetches only the cross caches', async () => {
    // The export has no attention mask: the padded row would be attended to.
    const { sessions, runs } = await setup();
    await sessions.encode(features);
    const { feeds, fetches } = runs.encoder[0];
    expect(Object.keys(feeds)).toEqual(['features']);
    expect(feeds.features.dims).toEqual([1, 4, 128]);
    expect((feeds.features.data as Float32Array).length).toBe(4 * 128);
    expect((feeds.features.data as Float32Array)[4 * 128 - 1]).toBe(4 * 128 - 1);
    // h_ts / h_wb feed the word-alignment graph, which the app does not run.
    expect(fetches).toEqual(['cross_k', 'cross_v']);
  });

  it('prefills the prompt in one decoder call over an empty cache', async () => {
    const { sessions, runs } = await setup();
    const decoding = await sessions.encode(features);
    expect(decoding.prefill).toBeDefined();
    const logits = await decoding.prefill!([13764, 7, 4, 5, 221, 110]);
    expect(Array.from(logits)).toEqual([1]);

    expect(runs.decoder).toHaveLength(1);
    const { feeds } = runs.decoder[0];
    expect(Array.from(feeds.input_ids.data as BigInt64Array)).toEqual([
      13764n,
      7n,
      4n,
      5n,
      221n,
      110n
    ]);
    expect(feeds.input_ids.dims).toEqual([1, 6]);
    expect(feeds.past_k_0.dims).toEqual([1, 4, 0, 128]);
    // GroupQueryAttention's lengths: the last position's index, and the total.
    expect(feeds.seqlens_k.type).toBe('int32');
    expect(Array.from(feeds.seqlens_k.data as Int32Array)).toEqual([5]);
    expect(feeds.seqlens_k.dims).toEqual([1]);
    expect(feeds.total_seq_len.type).toBe('int32');
    expect(Array.from(feeds.total_seq_len.data as Int32Array)).toEqual([6]);
    expect(feeds.total_seq_len.dims).toEqual([]);
  });

  it('threads the grown caches and the lengths from call to call', async () => {
    const { sessions, runs } = await setup();
    const decoding = await sessions.encode(features);
    await decoding.prefill!([1, 2, 3]);
    await decoding.step(9);
    await decoding.step(10);

    const [prefill, first, second] = runs.decoder.map((run) => run.feeds);
    expect(Array.from(first.input_ids.data as BigInt64Array)).toEqual([9n]);
    expect(first.input_ids.dims).toEqual([1, 1]);
    expect(first.past_k_0.label).toBe('present1:present_k_0');
    expect(second.past_v_3.label).toBe('present2:present_v_3');
    expect(Array.from(first.seqlens_k.data as Int32Array)).toEqual([3]);
    expect(Array.from(first.total_seq_len.data as Int32Array)).toEqual([4]);
    expect(Array.from(second.seqlens_k.data as Int32Array)).toEqual([4]);
    expect(Array.from(second.total_seq_len.data as Int32Array)).toEqual([5]);
    // The cross-attention caches are the same every call.
    expect(first.cross_k).toBe(prefill.cross_k);
    expect(second.cross_v).toBe(prefill.cross_v);
  });

  it('steps a token at a time from an empty cache, too', async () => {
    const { sessions, runs } = await setup();
    const decoding = await sessions.encode(features);
    await decoding.step(13764);
    const { feeds } = runs.decoder[0];
    expect(feeds.input_ids.dims).toEqual([1, 1]);
    expect(Array.from(feeds.seqlens_k.data as Int32Array)).toEqual([0]);
    expect(Array.from(feeds.total_seq_len.data as Int32Array)).toEqual([1]);
  });

  it('frees each replaced cache as it goes', async () => {
    const { sessions, produced } = await setup();
    const decoding = await sessions.encode(features);
    await decoding.prefill!([1, 2]);
    await decoding.step(3);

    const first = produced.filter((t) => t.label.startsWith('present1:'));
    const second = produced.filter((t) => t.label.startsWith('present2:'));
    expect(first).toHaveLength(8);
    expect(first.every((t) => t.disposed)).toBe(true);
    expect(second.some((t) => t.disposed)).toBe(false);
  });

  it('releases every cache on dispose, once, and refuses later calls', async () => {
    const { sessions, produced } = await setup();
    const decoding = await sessions.encode(features);
    await decoding.step(1);
    decoding.dispose();
    decoding.dispose();

    const held = produced.filter(
      (t) => t.label.startsWith('present1:') || t.label.startsWith('cross')
    );
    expect(held).toHaveLength(10);
    expect(held.every((t) => t.disposed)).toBe(true);
    await expect(decoding.step(2)).rejects.toThrow(/released/);
    await expect(decoding.prefill!([2])).rejects.toThrow(/released/);
  });
});
