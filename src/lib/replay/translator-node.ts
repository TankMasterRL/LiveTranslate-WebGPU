import { runTranslation, type TranslationPipeline } from '../translate/inference';
import type { LocalModelChoice } from '../translate/lang';
import type { LocalTranslator } from '../translate/translator';

/**
 * Local translation for the recording replay tests: the model the app chose,
 * its q8 weights (the app's WASM-fallback dtype) and the worker's translate
 * call, run by transformers.js on Node's native ONNX runtime instead of in a
 * Web Worker. Returns a `createLocal` for createTranslator, reading weights
 * from `modelRoot` (hub layout, as the fetch scripts write it) and nowhere else.
 */
export function createNodeTranslator(
  modelRoot: string
): (choice: Extract<LocalModelChoice, { ok: true }>) => LocalTranslator {
  return (choice) => {
    let translator: TranslationPipeline | null = null;
    let loading: Promise<void> | null = null;
    const load = () =>
      (loading ??= (async () => {
        const { env, pipeline } = await import('@huggingface/transformers');
        env.localModelPath = modelRoot;
        env.allowRemoteModels = false;
        translator = (await pipeline('translation', choice.model, {
          device: 'cpu',
          dtype: 'q8'
        })) as unknown as TranslationPipeline;
      })());
    return {
      load,
      async translate(text) {
        await load();
        return runTranslation(translator!, text, choice);
      },
      dispose() {}
    };
  };
}
