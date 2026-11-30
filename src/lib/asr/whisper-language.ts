// Whisper's 99 language codes (the <|xx|> tokens of the multilingual models).
const WHISPER_LANGUAGE_CODES: ReadonlySet<string> = new Set(
  (
    'af am ar as az ba be bg bn bo br bs ca cs cy da de el en es et eu fa fi fo fr gl gu ' +
    'haw ha he hi hr ht hu hy id is it ja jw ka kk km kn ko la lb ln lo lt lv mg mi mk ' +
    'ml mn mr ms mt my ne nl nn no oc pa pl ps pt ro ru sa sd si sk sl sn so sq sr su sv ' +
    'sw ta te tg th tk tl tr tt uk ur uz vi yi yo zh'
  ).split(' ')
);

// The spoken-language select speaks in locales shared with Nemotron; these
// are the ones whose language Whisper files under a different code.
const WHISPER_ALIASES: Record<string, string> = { nb: 'no' };

/**
 * The language to give Whisper for a spoken-language setting: a locale
 * ("ko-KR") or bare code reduced to Whisper's own code. Undefined means
 * "detect it" — for 'auto', and for anything Whisper has no token for, since
 * a wrong hint should never break transcription.
 */
export function whisperLanguage(setting: string | undefined): string | undefined {
  if (!setting || setting === 'auto') return undefined;
  const primary = setting.split('-')[0].toLowerCase();
  const code = WHISPER_ALIASES[primary] ?? primary;
  return WHISPER_LANGUAGE_CODES.has(code) ? code : undefined;
}

/** What the model takes an utterance's language to be, and how sure it is. */
export interface LanguageGuess {
  language: string;
  /** Share of the probability mass among the language tokens (0–1). */
  probability: number;
}

/** Utterances shorter than this say too little to judge a language by. */
const JUDGEABLE_MS = 2000;
/** A guess below this probability is not evidence either way. */
const CONFIDENT = 0.5;
/** Agreeing detections in a row that settle (or switch) the language. */
const SETTLED_AFTER = 2;
/** Once settled, re-check on every Nth judgeable utterance. */
const RECHECK_EVERY = 8;

/**
 * Decides which language a session's speech is in from per-utterance
 * guesses, and when it is worth asking for another one.
 *
 * Whisper cannot decode without a language, and a guess costs an extra
 * encoder pass, so guessing on every utterance would tax exactly the devices
 * that are already slow. It is also unreliable on fragments: one second of
 * Korean is confidently "Turkish". So only confident guesses on utterances
 * of a couple of seconds count; the first one is adopted on the spot and
 * short utterances inherit it; detection continues until a second utterance
 * agrees, then drops to an occasional re-check; and an adopted language is
 * only replaced when two detections in a row say otherwise — a stray noise
 * chunk does not flip the transcript, a change of video does.
 */
export class WhisperLanguageTracker {
  #language: string | null = null;
  #candidate: string | null = null;
  #agreeing = 0;
  #sinceCheck = 0;

  /** The adopted language, or null while nothing convincing has been heard. */
  get language(): string | null {
    return this.#language;
  }

  /**
   * Whether to run detection on the utterance about to be transcribed. Call
   * once per utterance: it also counts down to the next re-check.
   */
  needsDetection(audioMs: number): boolean {
    if (this.#language === null) return true;
    if (audioMs < JUDGEABLE_MS) return false;
    const settled = this.#candidate === this.#language && this.#agreeing >= SETTLED_AFTER;
    if (!settled) return true;
    return ++this.#sinceCheck >= RECHECK_EVERY;
  }

  /** Take in the guess for an utterance of the given length. */
  observe(guess: LanguageGuess, audioMs: number): void {
    this.#sinceCheck = 0;
    if (audioMs < JUDGEABLE_MS || guess.probability < CONFIDENT) return;

    if (guess.language === this.#candidate) this.#agreeing++;
    else {
      this.#candidate = guess.language;
      this.#agreeing = 1;
    }
    if (this.#language === null || this.#agreeing >= SETTLED_AFTER) {
      this.#language = this.#candidate;
    }
  }

  /** Forget the session (a new capture may be a different video). */
  reset(): void {
    this.#language = null;
    this.#candidate = null;
    this.#agreeing = 0;
    this.#sinceCheck = 0;
  }
}
