import { NEMOTRON_LOCALES } from './nemotron/model';

export interface SpokenLocale {
  code: string;
  label: string;
}

/**
 * The transcription panel's "Spoken language" choices, shared by every
 * engine: Nemotron's production-quality locales, plus Greek, one of Cohere
 * Transcribe 2's 14 languages (Nemotron and Whisper take it too). Each engine
 * reduces a locale to its own form — whisperLanguage, nemotronLangId,
 * cohereLanguage — and the panel disables the ones the selected engine has no
 * token for.
 */
export const SPOKEN_LOCALES: readonly SpokenLocale[] = [
  ...NEMOTRON_LOCALES,
  { code: 'el-GR', label: 'Greek' }
];
