import { AUTO, englishModelFor, scriptLanguage, type LocalModelChoice } from './lang';
import type { LocalTranslator, TranslateOptions } from './translator';

type LocalChoice = Extract<LocalModelChoice, { ok: true }>;

interface LoadedModel {
  translator: LocalTranslator;
  loading: Promise<void>;
  ready: boolean;
  error: Error | null;
}

/** "ko-KR" → "ko"; nothing for auto or no setting. */
function languageOf(setting: string | undefined): string | undefined {
  return !setting || setting === AUTO ? undefined : setting.split('-')[0].toLowerCase();
}

/**
 * The local translator for "auto → English": it picks the model line by line.
 *
 * One model cannot serve every source language. The multilingual opus-mt
 * model is fine for most, but it cannot read Korean at all, which has a
 * dedicated model instead (see englishModelFor). So each line goes to the
 * model for its language — the one the caller names, or else the one its
 * script gives away — and anything unrecognized goes to the multilingual one.
 *
 * A model is loaded when its language first turns up (or ahead of time, by
 * load()). Lines that arrive while it is still downloading come back
 * untranslated ('') rather than waiting: the pipeline holds a line until its
 * translation returns, and a subtitle that shows up a minute late is worse
 * than one shown in the original.
 */
export class AutoEnglishTranslator implements LocalTranslator {
  readonly #createLocal: (choice: LocalChoice) => LocalTranslator;
  readonly #spokenLanguage: string | undefined;
  readonly #models = new Map<string, LoadedModel>();

  /**
   * @param spokenLanguage What the speech is expected to be in, if known (the
   *   transcription panel's spoken-language setting): decides which model
   *   load() fetches up front.
   */
  constructor(createLocal: (choice: LocalChoice) => LocalTranslator, spokenLanguage?: string) {
    this.#createLocal = createLocal;
    this.#spokenLanguage = languageOf(spokenLanguage);
  }

  /** Load the model for the expected language — the multilingual one if unknown. */
  load(): Promise<void> {
    return this.#model(englishModelFor(this.#spokenLanguage)).loading;
  }

  async translate(text: string, options: TranslateOptions = {}): Promise<string> {
    const language = languageOf(options.sourceLang) ?? scriptLanguage(text) ?? undefined;
    const model = this.#model(englishModelFor(language));
    if (model.error) throw model.error;
    if (!model.ready) return '';
    return model.translator.translate(text, options);
  }

  dispose(): void {
    for (const { translator } of this.#models.values()) translator.dispose();
    this.#models.clear();
  }

  /** The model's entry, created (and its load started) on first use. */
  #model(name: string): LoadedModel {
    let model = this.#models.get(name);
    if (!model) {
      const translator = this.#createLocal({ ok: true, model: name });
      const entry: LoadedModel = {
        translator,
        ready: false,
        error: null,
        loading: translator.load().then(
          () => void (entry.ready = true),
          (err: unknown) => {
            entry.error = err instanceof Error ? err : new Error(String(err));
            throw entry.error;
          }
        )
      };
      // translate() reports a failed load on the lines it affects; a caller
      // that does not await load() must not get an unhandled rejection.
      entry.loading.catch(() => {});
      this.#models.set(name, (model = entry));
    }
    return model;
  }
}
