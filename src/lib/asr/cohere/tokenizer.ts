import type { CohereTranscriptMode } from './model';

/**
 * The slice of the export's tokenizer.json (a Hugging Face `tokenizers` BPE
 * model with SentencePiece-style pieces) the engine needs: the ids of the
 * decoder prompt's tokens and detokenization. Encoding text is never needed —
 * the prompt is made of whole special tokens — so this reads the vocab and
 * implements the file's decoder pipeline (Replace ▁→" ", ByteFallback, Fuse,
 * Strip one leading space) rather than pulling in a tokenizer library.
 */

interface TokenizerJson {
  added_tokens?: Array<{ id: number; content: string; special?: boolean }>;
  model?: { vocab?: Record<string, number> };
}

/**
 * processor_config.json `prompt_template`: the decoder start token ▁, then
 * <|startofcontext|><|startoftranscript|><|pnc|>, the transcript mode and the
 * language. <|pnc|> asks for punctuation and casing.
 */
const PROMPT_PREFIX = ['▁', '<|startofcontext|>', '<|startoftranscript|>', '<|pnc|>'];
const AUTO_LANGUAGE = '<|unklang|>';
const END_OF_TEXT = '<|endoftext|>';
const MODES: readonly CohereTranscriptMode[] = ['verbatim', 'clean'];

const BYTE_PIECE = /^<0x([0-9A-Fa-f]{2})>$/;

export class CohereTokenizer {
  readonly #pieces: string[];
  readonly #ids: Map<string, number>;
  readonly #special: Set<number>;
  readonly eosId: number;

  private constructor(pieces: string[], ids: Map<string, number>, special: Set<number>) {
    this.#pieces = pieces;
    this.#ids = ids;
    this.#special = special;
    // Resolve everything a prompt can need now, so a mismatched tokenizer
    // fails the model load instead of the first utterance.
    for (const piece of [
      ...PROMPT_PREFIX,
      AUTO_LANGUAGE,
      END_OF_TEXT,
      ...MODES.map((mode) => `<|${mode}|>`)
    ]) {
      this.#require(piece);
    }
    this.eosId = this.#require(END_OF_TEXT);
  }

  static fromJson(json: unknown): CohereTokenizer {
    const parsed = json as TokenizerJson;
    const vocab = parsed?.model?.vocab;
    if (!vocab || typeof vocab !== 'object') {
      throw new Error('Not a Cohere tokenizer.json: it has no model vocabulary.');
    }
    const pieces: string[] = [];
    const ids = new Map<string, number>();
    for (const [piece, id] of Object.entries(vocab)) {
      pieces[id] = piece;
      ids.set(piece, id);
    }
    const special = new Set<number>();
    for (const token of parsed.added_tokens ?? []) {
      if (token.special) special.add(token.id);
    }
    return new CohereTokenizer(pieces, ids, special);
  }

  /**
   * The decoder prompt for one utterance. A language without a prompt token
   * (or none) asks the model to detect it.
   */
  prompt(language: string | undefined, mode: CohereTranscriptMode): number[] {
    const languageToken = language ? `<|${language}|>` : AUTO_LANGUAGE;
    return [
      ...PROMPT_PREFIX.map((piece) => this.#require(piece)),
      this.#require(`<|${mode}|>`),
      this.#ids.get(languageToken) ?? this.#require(AUTO_LANGUAGE)
    ];
  }

  /** Generated ids → text, skipping special tokens (`skip_special_tokens`). */
  decode(ids: readonly number[]): string {
    const bytes: number[] = [];
    const encoder = new TextEncoder();
    for (const id of ids) {
      if (this.#special.has(id)) continue;
      const piece = this.#pieces[id];
      if (piece === undefined) continue;
      const byte = BYTE_PIECE.exec(piece);
      if (byte) bytes.push(parseInt(byte[1], 16));
      else for (const b of encoder.encode(piece.replace(/▁/g, ' '))) bytes.push(b);
    }
    // Decoding all bytes at once fuses byte-fallback runs into characters
    // (an incomplete run becomes U+FFFD); the processor then strips the text.
    return new TextDecoder().decode(new Uint8Array(bytes)).trim();
  }

  #require(piece: string): number {
    const id = this.#ids.get(piece);
    if (id === undefined) {
      throw new Error(`Cohere tokenizer.json has no ${piece} token.`);
    }
    return id;
  }
}
