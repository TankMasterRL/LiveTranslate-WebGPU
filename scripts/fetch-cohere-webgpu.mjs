// Download the graphs of Cohere Transcribe 2 Nano's WebGPU export (see
// src/lib/asr/cohere/webgpu-model.ts) that its real-model test runs on
// onnxruntime-web's WASM backend: the fp32 encoder and the decoder, ~293MB.
// The tokenizer and mel tables come from the default export, so the test also
// needs `bun run fetch:cohere`; it skips itself when either is absent.
// Dockerfile.test runs both, so CI has the weights.
//
// The pins here must match COHERE_WEBGPU_ENCODERS.fp32 and COHERE_WEBGPU_DECODER
// (the integration test asserts the downloaded bytes against those).
import { fetchHubModel } from './hub-fetch.mjs';

await fetchHubModel({
  model: 'rjwittams/cohere-transcribe-2-nano-onnx-q4',
  revision: '9cc0018099d977756fb517f2f03c118a7661b661',
  files: [
    {
      name: 'decoder.onnx',
      sha256: 'f08f34ae80458cd74e5a5eae16947b8eeb0f3a569c5df50ce80955e72d35748e'
    },
    {
      name: 'decoder.onnx.data',
      sha256: '2de24f541f534126dbda64d8d4eb2aa6dac2bcd8f210143736a7383e36d5405e'
    },
    {
      name: 'encoder.onnx',
      sha256: '54c4b2730e5ab9d4aa07fe8fe5f2c12d6119be672cfe2fab8a3dab5e4caff162'
    },
    {
      name: 'encoder.onnx.data',
      sha256: 'e16816f27c11cfb0eb1f18ea5b74cf679a46cbea73710607368637e0b7ef63ff'
    }
  ]
});
