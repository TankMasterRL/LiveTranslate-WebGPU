import { describe, expect, it } from 'vitest';
import { transformersSessionOptions } from './session-options';

describe('transformersSessionOptions', () => {
  it('turns off QDQ fusion on the WASM backend, where the quantized models run', () => {
    expect(transformersSessionOptions('wasm')).toEqual({
      extra: { session: { disable_quant_qdq: '1' } }
    });
  });

  it('leaves WebGPU sessions at the runtime defaults', () => {
    expect(transformersSessionOptions('webgpu')).toEqual({});
  });
});
