// Download Whisper (onnx-community/whisper-base, the q8 weights the app runs
// on its WASM fallback) so the recording-replay tests can run real recognition
// in Node, and the e2e suite can load Whisper in a browser without WebGPU. At
// ~77MB it is kept apart from `fetch:models`; the tests that need it skip
// themselves when it is absent. Dockerfile.test runs it, so CI has the weights.
import { fetchHubModel } from './hub-fetch.mjs';

await fetchHubModel({
  model: 'onnx-community/whisper-base',
  revision: '27a07b4b52b3a4c5886134bb4320e93e1a4bbc7c',
  files: [
    { name: 'config.json' },
    { name: 'generation_config.json' },
    { name: 'preprocessor_config.json' },
    { name: 'tokenizer.json' },
    { name: 'tokenizer_config.json' },
    {
      name: 'onnx/encoder_model_quantized.onnx',
      sha256: '5862993336bf33acd23736071aae2b32261d3b1b2f37780194460d4ef974dd46'
    },
    {
      name: 'onnx/decoder_model_merged_quantized.onnx',
      sha256: 'fa3ef9902734ce5ae6f9ef2bdb2ba9a6c4b5785b09f4f420ce036573dc9d090b'
    }
  ]
});
