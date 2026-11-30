import { describe, expect, it, vi } from 'vitest';
import { chooseTranslationRuntime, maxNewTokens, runTranslation } from './inference';

describe('chooseTranslationRuntime', () => {
  it('runs fp16 weights on WebGPU when the adapter supports shader-f16', () => {
    expect(chooseTranslationRuntime({ supported: true, fp16: true })).toEqual({
      backend: 'webgpu',
      dtype: 'fp16'
    });
  });

  it('never runs q8 on WebGPU: without fp16 it falls back to q8 on WASM', () => {
    // q8 exports use MatMulInteger/DynamicQuantizeLinear, which have no
    // WebGPU kernels — every matmul would round-trip through the CPU.
    expect(chooseTranslationRuntime({ supported: true, fp16: false })).toEqual({
      backend: 'wasm',
      dtype: 'q8'
    });
    expect(chooseTranslationRuntime({ supported: true })).toEqual({
      backend: 'wasm',
      dtype: 'q8'
    });
  });

  it('uses q8 on WASM without WebGPU', () => {
    expect(chooseTranslationRuntime({ supported: false, reason: 'no gpu' })).toEqual({
      backend: 'wasm',
      dtype: 'q8'
    });
  });
});

describe('maxNewTokens', () => {
  it('allows about twice the source length plus headroom', () => {
    expect(maxNewTokens(10)).toBe(36);
    expect(maxNewTokens(0)).toBe(16);
  });

  it('never exceeds 256 tokens', () => {
    expect(maxNewTokens(500)).toBe(256);
  });
});

describe('runTranslation', () => {
  const pipelineReturning = (output: unknown) =>
    Object.assign(
      vi.fn(async () => output),
      { tokenizer: { encode: (text: string) => text.split(' ') } }
    );

  it('bounds the decode by the length of the source line', async () => {
    const pipeline = pipelineReturning([{ translation_text: 'There are churches.' }]);

    expect(await runTranslation(pipeline, '교회들이 있습니다.')).toBe('There are churches.');
    // Two source tokens.
    expect(pipeline).toHaveBeenCalledWith('교회들이 있습니다.', {
      max_new_tokens: maxNewTokens(2),
      no_repeat_ngram_size: 4
    });
  });

  it('names the languages only for a model that needs them (NLLB)', async () => {
    const pipeline = pipelineReturning({ translation_text: 'こんにちは' });

    const text = await runTranslation(pipeline, 'hello', {
      srcCode: 'eng_Latn',
      tgtCode: 'jpn_Jpan'
    });

    expect(text).toBe('こんにちは');
    expect(pipeline).toHaveBeenCalledWith('hello', {
      src_lang: 'eng_Latn',
      tgt_lang: 'jpn_Jpan',
      max_new_tokens: maxNewTokens(1),
      no_repeat_ngram_size: 4
    });
  });

  it('gives an empty string when the model returns nothing usable', async () => {
    expect(await runTranslation(pipelineReturning([]), 'hello')).toBe('');
  });
});
