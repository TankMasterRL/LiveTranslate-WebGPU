// Download the Korean→English translation model (Xenova/opus-mt-ko-en, the q8
// weights the app runs on its WASM fallback; ~120MB) so the recording replay
// test can translate its Korean recording for real, in Node. The test skips
// itself when the model is absent. Dockerfile.test runs this, so CI has it.
import { fetchHubModel } from './hub-fetch.mjs';

await fetchHubModel({
  model: 'Xenova/opus-mt-ko-en',
  revision: 'd9fa1ac6008242100fecb4fff9b0a5917a1be81f',
  files: [
    { name: 'config.json' },
    { name: 'generation_config.json' },
    { name: 'tokenizer.json' },
    { name: 'tokenizer_config.json' },
    {
      name: 'onnx/encoder_model_quantized.onnx',
      sha256: '210e1d2cb5b457cdeeffe288099cc9d1df9f13c35dc3d39fde4ba252af877380'
    },
    {
      name: 'onnx/decoder_model_merged_quantized.onnx',
      sha256: 'e131732653a6d3cec42a8b65f8844980042b036bdaca931446bc4b3530bc3506'
    }
  ]
});
