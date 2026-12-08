// Download Cohere Transcribe 2 Nano (the 4-bit ONNX bundle the app runs, see
// src/lib/asr/cohere/model.ts) so the Cohere integration tests can run real
// recognition in Node on onnxruntime-web's WASM backend. At ~480MB it is kept
// apart from the other fetches; the tests that need it skip themselves when it
// is absent. Dockerfile.test runs it, so CI has the weights.
//
// The pins here must match COHERE_FILES in src/lib/asr/cohere/model.ts (the
// integration test asserts the downloaded bytes against those).
import { fetchHubModel } from './hub-fetch.mjs';

await fetchHubModel({
  model: 'melser/cohere-transcribe-2.0-nano-onnx',
  revision: '8b08c53298bcb9277bd25bdc16f86126a27a9449',
  files: [
    {
      name: 'tokenizer.json',
      sha256: 'e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5'
    },
    {
      name: 'frontend.f32',
      sha256: '9146ac7cbdcc9daa9d28e4ef7ee9959b44a6990a30e8af2698ead4ab49176f9f'
    },
    {
      name: 'cache_init/model.onnx',
      sha256: '32736cb129c7929aa5b2e37ae864981eff86832c7e66c1f39ed1c873d48e0f15'
    },
    {
      name: 'cache_init/model.onnx.data',
      sha256: 'd9b3bc0ec71c2166733d0c6bf0bd11cdbf305ea2d50c0f1c997e2ae6b8d1a438'
    },
    {
      name: 'decoder/model.onnx',
      sha256: '217598cecc5bd27cfea934d73c6985d8e603d95500629db2e4116bbcd30f8ca4'
    },
    {
      name: 'decoder/model.onnx.data',
      sha256: 'd920308c540eda9bbd5b704ceb0abfc4bc89c8621c86903418baf24c3a786369'
    },
    {
      name: 'encoder/model.onnx',
      sha256: '843be8dcae072d316b6f6bbe3fe2f11ecf5c61db4d467d23479d3a155478d364'
    },
    {
      name: 'encoder/model.onnx.data',
      sha256: '8447360f0ff3d0996b83f4864ff0e4a01649c5e06225a7fa4a8b222d72f22870'
    }
  ]
});
