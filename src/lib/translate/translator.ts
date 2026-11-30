export interface TranslateOptions {
  sourceLang?: string;
  targetLang?: string;
  signal?: AbortSignal;
}

/** Turns source-language text into the target language. */
export interface Translator {
  translate(text: string, options?: TranslateOptions): Promise<string>;
}

/**
 * A translator that runs a model on this machine: its weights can be loaded
 * ahead of the first line, and it holds resources (a worker, GPU memory) that
 * have to be released.
 */
export interface LocalTranslator extends Translator {
  /** Download and initialize the model. Idempotent. */
  load(): Promise<void>;
  dispose(): void;
}

/** Whether a translator is a local one, to load or dispose it. */
export function isLocalTranslator(translator: Translator | null): translator is LocalTranslator {
  return (
    translator !== null &&
    typeof (translator as Partial<LocalTranslator>).load === 'function' &&
    typeof (translator as Partial<LocalTranslator>).dispose === 'function'
  );
}

/**
 * No-op translator used before a real backend is configured — lets the pipeline
 * run transcription-only while keeping the same Translator seam.
 */
export class IdentityTranslator implements Translator {
  async translate(text: string): Promise<string> {
    return text;
  }
}
