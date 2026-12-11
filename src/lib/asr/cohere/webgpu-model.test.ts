import { describe, expect, it } from 'vitest';
import { COHERE_FILES, COHERE_MODEL_ID, COHERE_REVISION } from './model';
import {
  COHERE_WEBGPU_DECODER,
  COHERE_WEBGPU_ENCODERS,
  COHERE_WEBGPU_MODEL_ID,
  COHERE_WEBGPU_REVISION,
  cohereWebGpuDownloads,
  cohereWebGpuFileUrl
} from './webgpu-model';

describe('cohereWebGpuFileUrl', () => {
  it('builds hub URLs at the pinned revision, not main', () => {
    expect(COHERE_WEBGPU_REVISION).toMatch(/^[0-9a-f]{40}$/);
    expect(cohereWebGpuFileUrl('decoder.onnx')).toBe(
      `https://huggingface.co/${COHERE_WEBGPU_MODEL_ID}/resolve/${COHERE_WEBGPU_REVISION}/decoder.onnx`
    );
  });

  it('honors a configured model host', () => {
    expect(cohereWebGpuFileUrl('encoder.onnx', 'https://mirror.example.com/')).toBe(
      `https://mirror.example.com/${COHERE_WEBGPU_MODEL_ID}/resolve/${COHERE_WEBGPU_REVISION}/encoder.onnx`
    );
  });
});

describe('the WebGPU export graphs', () => {
  const graphs = [COHERE_WEBGPU_ENCODERS.fp16, COHERE_WEBGPU_ENCODERS.fp32, COHERE_WEBGPU_DECODER];

  it('pins every file with a SHA-256 and its exact size', () => {
    for (const { graph, data } of graphs) {
      for (const file of [graph, data]) {
        expect(file.sha256, file.name).toMatch(/^[0-9a-f]{64}$/);
        expect(file.bytes, file.name).toBeGreaterThan(0);
      }
    }
  });

  it("names each graph's weights file as the graph references it", () => {
    // onnxruntime-web matches externalData by the path inside the .onnx.
    expect(COHERE_WEBGPU_ENCODERS.fp16.graph.name).toBe('encoder-fp16.onnx');
    expect(COHERE_WEBGPU_ENCODERS.fp32.graph.name).toBe('encoder.onnx');
    expect(COHERE_WEBGPU_DECODER.graph.name).toBe('decoder.onnx');
    for (const { graph, data } of graphs) expect(data.name).toBe(`${graph.name}.data`);
  });
});

describe('cohereWebGpuDownloads', () => {
  it('fetches one encoder, the decoder, and the tokenizer and mel tables of the other export', () => {
    // The WebGPU export ships neither a tokenizer nor the feature extractor's
    // tables; its token ids are the same, so the pinned files are shared.
    const names = cohereWebGpuDownloads('fp16').map((file) => file.name);
    expect(names.sort()).toEqual(
      [
        'decoder.onnx',
        'decoder.onnx.data',
        'encoder-fp16.onnx',
        'encoder-fp16.onnx.data',
        'frontend.f32',
        'tokenizer.json'
      ].sort()
    );
    expect(cohereWebGpuDownloads('fp32').map((file) => file.name)).toContain('encoder.onnx.data');
    expect(cohereWebGpuDownloads('fp32').map((file) => file.name)).not.toContain(
      'encoder-fp16.onnx'
    );
  });

  it('takes the shared files from the other export, at its revision and with its pins', () => {
    const shared = cohereWebGpuDownloads('fp32', 'https://mirror.example.com').filter((file) =>
      ['tokenizer.json', 'frontend.f32'].includes(file.name)
    );
    expect(shared).toHaveLength(2);
    for (const file of shared) {
      const pinned = COHERE_FILES.find((other) => other.name === file.name)!;
      expect(file.sha256).toBe(pinned.sha256);
      expect(file.bytes).toBe(pinned.bytes);
      expect(file.url).toBe(
        `https://mirror.example.com/${COHERE_MODEL_ID}/resolve/${COHERE_REVISION}/${file.name}`
      );
    }
    const own = cohereWebGpuDownloads('fp32').find((file) => file.name === 'decoder.onnx')!;
    expect(own.url).toBe(cohereWebGpuFileUrl('decoder.onnx'));
  });

  it('downloads smallest-first, so a broken mirror fails before the encoder weights', () => {
    for (const precision of ['fp16', 'fp32'] as const) {
      const sizes = cohereWebGpuDownloads(precision).map((file) => file.bytes);
      expect(sizes).toEqual([...sizes].sort((a, b) => a - b));
      expect(cohereWebGpuDownloads(precision).at(-1)?.name).toMatch(/^encoder.*\.onnx\.data$/);
    }
  });

  it('stays under the ~300 MB the panel advertises', () => {
    for (const precision of ['fp16', 'fp32'] as const) {
      const total = cohereWebGpuDownloads(precision).reduce((sum, file) => sum + file.bytes, 0);
      expect(total).toBeLessThan(300e6);
    }
  });
});
