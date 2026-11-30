/** Source-language value meaning "let the model handle any language". */
export const AUTO = 'auto';

export interface LanguageOption {
  /** ISO 639-1 code used in the UI and settings. */
  code: string;
  /** Display name. */
  name: string;
  /** NLLB FLORES-200 code (language + script). */
  flores: string;
}

/** Curated set of subtitle languages (a subset of NLLB-200's coverage). */
export const LANGUAGES: LanguageOption[] = [
  { code: 'en', name: 'English', flores: 'eng_Latn' },
  { code: 'zh', name: 'Chinese (Simplified)', flores: 'zho_Hans' },
  { code: 'ja', name: 'Japanese', flores: 'jpn_Jpan' },
  { code: 'ko', name: 'Korean', flores: 'kor_Hang' },
  { code: 'es', name: 'Spanish', flores: 'spa_Latn' },
  { code: 'fr', name: 'French', flores: 'fra_Latn' },
  { code: 'de', name: 'German', flores: 'deu_Latn' },
  { code: 'pt', name: 'Portuguese', flores: 'por_Latn' },
  { code: 'ru', name: 'Russian', flores: 'rus_Cyrl' },
  { code: 'ar', name: 'Arabic', flores: 'arb_Arab' },
  { code: 'hi', name: 'Hindi', flores: 'hin_Deva' },
  { code: 'it', name: 'Italian', flores: 'ita_Latn' }
];

const BY_CODE = new Map(LANGUAGES.map((l) => [l.code, l]));

/** FLORES-200 code for an ISO code, or null when unknown (incl. 'auto'). */
export function floresCode(code: string): string | null {
  return BY_CODE.get(code)?.flores ?? null;
}

/** Display name for an ISO code, falling back to the code itself. */
export function languageName(code: string): string {
  return BY_CODE.get(code)?.name ?? code;
}

export type LocalModelChoice =
  { ok: true; model: string; srcCode?: string; tgtCode?: string } | { ok: false; reason: string };

/** Fast multilingual→English model: small download, no language args needed. */
export const FAST_EN_MODEL = 'Xenova/opus-mt-mul-en';

/**
 * Languages with a dedicated →English model of the same small size, used in
 * place of the multilingual one whenever the source is known to be that
 * language. Korean has to be here: opus-mt-mul-en's vocabulary cannot
 * represent Hangul (a sentence shatters into twice the tokens), and its
 * output for Korean is noise at any precision — "I'm sorry. I'm so sorry."
 * for a line about the carbon economy. opus-mt-ko-en translates the same
 * lines properly. Add a language only after checking its model the same way
 * (src/lib/replay/korean-replay.integration.test.ts does, for Korean).
 */
const ENGLISH_PAIR_MODELS: Readonly<Record<string, string>> = {
  ko: 'Xenova/opus-mt-ko-en'
};

/** The small →English model for a source language (ISO code), if it is known. */
export function englishModelFor(sourceLang: string | undefined): string {
  return (sourceLang && ENGLISH_PAIR_MODELS[sourceLang]) || FAST_EN_MODEL;
}

/**
 * The language a line is written in, when its script settles the question:
 * Hangul is Korean. Scripts shared by several languages (Latin, Han,
 * Cyrillic, …) say too little, and get null. This is how "auto" tells
 * Korean lines apart without the recognizer having to report a language.
 */
export function scriptLanguage(text: string): string | null {
  const letters = text.match(/\p{L}/gu)?.length ?? 0;
  if (letters === 0) return null;
  const hangul = text.match(/\p{Script=Hangul}/gu)?.length ?? 0;
  return hangul / letters >= 0.5 ? 'ko' : null;
}
/** Full 200-language model: needs explicit FLORES source + target codes. */
export const NLLB_MODEL = 'Xenova/nllb-200-distilled-600M';

/**
 * Pick the local translation model for a source/target pair.
 *
 * auto → en uses the small multilingual opus-mt model (see
 * AutoEnglishTranslator, which swaps in a dedicated model per line where one
 * exists); a source with a dedicated →English model uses that. Every other
 * combination needs NLLB, which requires an explicit source language.
 */
export function chooseLocalModel(sourceLang: string, targetLang: string): LocalModelChoice {
  const tgtCode = floresCode(targetLang);
  if (!tgtCode) {
    return { ok: false, reason: `Unknown target language "${targetLang}".` };
  }

  if (sourceLang === AUTO) {
    if (targetLang === 'en') return { ok: true, model: FAST_EN_MODEL };
    return {
      ok: false,
      reason: 'Pick a source language — the multilingual model needs one for non-English targets.'
    };
  }

  const srcCode = floresCode(sourceLang);
  if (!srcCode) {
    return { ok: false, reason: `Unknown source language "${sourceLang}".` };
  }
  if (targetLang === 'en' && englishModelFor(sourceLang) !== FAST_EN_MODEL) {
    return { ok: true, model: englishModelFor(sourceLang) };
  }
  return { ok: true, model: NLLB_MODEL, srcCode, tgtCode };
}
