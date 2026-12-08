import { describe, expect, it } from 'vitest';
import { CohereTokenizer } from './tokenizer';

// A miniature tokenizer.json in the shape of the export's: a BPE model whose
// vocab maps pieces to ids, special tokens listed in added_tokens, and
// <0xNN> pieces for byte fallback.
const SPECIALS = [
  '<unk>',
  '<|nospeech|>',
  '<pad>',
  '<|endoftext|>',
  '<|startoftranscript|>',
  '<|pnc|>',
  '<|nopnc|>',
  '<|startofcontext|>',
  '<|unklang|>',
  '<|en|>',
  '<|ko|>',
  '<|verbatim|>',
  '<|clean|>'
];
const PIECES = ['▁', '▁Hello', ',', '▁world', '.', '<0xEA>', '<0xB0>', '<0x80>', '가', '▁나'];

function tokenizerJson(omit: string[] = []) {
  const vocab: Record<string, number> = {};
  [...SPECIALS, ...PIECES].forEach((piece, id) => {
    if (!omit.includes(piece)) vocab[piece] = id;
  });
  return {
    added_tokens: SPECIALS.map((content, id) => ({ id, content, special: true })),
    model: { type: 'BPE', vocab }
  };
}

const id = (piece: string) => [...SPECIALS, ...PIECES].indexOf(piece);

describe('CohereTokenizer', () => {
  const tokenizer = CohereTokenizer.fromJson(tokenizerJson());

  it('builds the decoder prompt of processor_config.json from its token names', () => {
    expect(tokenizer.prompt('ko', 'verbatim')).toEqual(
      ['▁', '<|startofcontext|>', '<|startoftranscript|>', '<|pnc|>', '<|verbatim|>', '<|ko|>'].map(
        id
      )
    );
  });

  it('asks for language detection with <|unklang|>', () => {
    expect(tokenizer.prompt(undefined, 'verbatim').at(-1)).toBe(id('<|unklang|>'));
  });

  it('asks for a clean transcript with <|clean|>', () => {
    expect(tokenizer.prompt('en', 'clean').slice(-2)).toEqual([id('<|clean|>'), id('<|en|>')]);
  });

  it('degrades a language without a prompt token to detection', () => {
    expect(tokenizer.prompt('tr', 'verbatim').at(-1)).toBe(id('<|unklang|>'));
  });

  it('knows its end-of-text token', () => {
    expect(tokenizer.eosId).toBe(id('<|endoftext|>'));
  });

  it('decodes pieces to text: ▁ is a space, and the leading one is dropped', () => {
    expect(tokenizer.decode(['▁Hello', ',', '▁world', '.'].map(id))).toBe('Hello, world.');
  });

  it('skips special tokens, the prompt included', () => {
    const ids = tokenizer.prompt('en', 'verbatim').concat(['▁Hello', '<|endoftext|>'].map(id));
    expect(tokenizer.decode(ids)).toBe('Hello');
  });

  it('reassembles byte-fallback pieces into UTF-8 characters', () => {
    // 가 is EA B0 80 in UTF-8.
    expect(tokenizer.decode(['▁나', '<0xEA>', '<0xB0>', '<0x80>', '가'].map(id))).toBe('나가가');
  });

  it('replaces an incomplete byte sequence rather than throwing', () => {
    expect(tokenizer.decode(['▁나', '<0xEA>', '<0xB0>'].map(id))).toBe('나�');
  });

  it('ignores ids outside the vocabulary', () => {
    expect(tokenizer.decode([id('▁Hello'), 99_999])).toBe('Hello');
  });

  it('refuses a tokenizer that lacks a prompt token, at load rather than mid-decode', () => {
    expect(() => CohereTokenizer.fromJson(tokenizerJson(['<|startofcontext|>']))).toThrow(
      /startofcontext/
    );
  });

  it('refuses a file that is not a tokenizer.json', () => {
    expect(() => CohereTokenizer.fromJson({})).toThrow(/tokenizer/i);
  });
});
