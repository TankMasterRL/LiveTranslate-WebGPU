import type { AsrBackend } from './pipeline.svelte';

/**
 * onnxruntime-web session options for a transformers.js pipeline on the given
 * backend (pass as the pipeline's `session_options`).
 *
 * On WASM the models run quantized (q8), and the runtime transformers.js
 * ships (onnxruntime-web 1.26.0-dev) cannot load their merged decoders with
 * its default graph optimizations: the QDQ pass that rewrites a
 * DequantizeLinear→MatMul pair into MatMulNBits looks for the weight's scale
 * inside the decoder's If-branch subgraph, where the shared embedding weight
 * does not live, and session creation dies with "TransposeDQWeightsForMatMulNBits
 * Missing required scale". Whisper and the translation models both fail this
 * way, so without this the whole WASM fallback is dead on arrival.
 *
 * `disable_quant_qdq` switches off just the QDQ fusions. These exports are
 * QOperator-style (MatMulInteger, DynamicQuantizeLinear) with DequantizeLinear
 * only on the shared weights, so nothing else is lost — measured on Whisper's
 * decoder it is ~25% faster per step than the other way out, dropping
 * `graphOptimizationLevel` to 'basic'. session-options.integration.test.ts
 * holds the canary that says when the workaround can go.
 *
 * WebGPU sessions run float weights and are left at the runtime defaults.
 */
export function transformersSessionOptions(backend: AsrBackend): Record<string, unknown> {
  return backend === 'wasm' ? { extra: { session: { disable_quant_qdq: '1' } } } : {};
}
