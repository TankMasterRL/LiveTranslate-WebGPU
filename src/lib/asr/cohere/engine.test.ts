import { describe, expect, it, vi } from 'vitest';
import { CohereEngine, type CohereDecoding, type CohereSessions } from './engine';
import type { CohereFeatures } from './features';

const EOS = 3;
const VOCAB = 16;
const PROMPT = [100, 101, 102];

/** One-hot logits picking `token`. */
const pick = (token: number) => {
  const logits = new Float32Array(VOCAB);
  logits[token] = 1;
  return logits;
};

/**
 * Fake sessions: `encode` records its input and returns a decoding whose
 * step() records every token fed and answers from `script` (the token to
 * predict after each generated step; EOS once the script runs out).
 */
function fakeSessions(script: number[] | ((step: number) => number)) {
  const fed: number[] = [];
  const encoded: CohereFeatures[] = [];
  const dispose = vi.fn();
  const predict = typeof script === 'function' ? script : (i: number) => script[i] ?? EOS;
  const sessions: CohereSessions = {
    async encode(input) {
      encoded.push(input);
      const decoding: CohereDecoding = {
        async step(token) {
          fed.push(token);
          // Logits after the last prompt token predict the first output.
          const generatedSoFar = fed.length - PROMPT.length;
          return pick(generatedSoFar < 0 ? 0 : predict(generatedSoFar));
        },
        dispose
      };
      return decoding;
    }
  };
  return { sessions, fed, encoded, dispose };
}

const tokenizer = {
  eosId: EOS,
  prompt: vi.fn((_language: string | undefined, _mode: string) => [...PROMPT]),
  decode: (ids: readonly number[]) => ids.map((id) => `t${id}`).join(' ')
};

/** An extractor whose output length follows the audio's (one frame per 10ms). */
const extractor = {
  extract: (audio: Float32Array): CohereFeatures => {
    const validFrames = Math.floor(audio.length / 160);
    if (validFrames < 2) return { features: new Float32Array(0), frames: 0, validFrames: 0 };
    return {
      features: new Float32Array((validFrames + 1) * 2),
      frames: validFrames + 1,
      validFrames
    };
  }
};

const seconds = (s: number) => new Float32Array(Math.round(s * 16_000));

describe('CohereEngine', () => {
  it('feeds the prompt, then decodes greedily until end of text', async () => {
    const { sessions, fed } = fakeSessions([7, 8, 9]);
    const engine = new CohereEngine(sessions, tokenizer, extractor);
    const result = await engine.transcribe(seconds(2), 'ko');
    expect(fed).toEqual([...PROMPT, 7, 8, 9]);
    expect(result.text).toBe('t7 t8 t9');
  });

  it('feeds the prompt in one call when the decoding can prefill', async () => {
    const { sessions, fed } = fakeSessions([7, 8]);
    const prefilled: number[][] = [];
    const encode = sessions.encode.bind(sessions);
    sessions.encode = async (input) => {
      const decoding = await encode(input);
      return {
        ...decoding,
        async prefill(tokens) {
          prefilled.push([...tokens]);
          let logits: Float32Array = new Float32Array(0);
          for (const token of tokens) logits = await decoding.step(token);
          return logits;
        }
      };
    };
    const result = await new CohereEngine(sessions, tokenizer, extractor).transcribe(seconds(2));
    expect(prefilled).toEqual([PROMPT]);
    expect(fed).toEqual([...PROMPT, 7, 8]);
    expect(result.text).toBe('t7 t8');
  });

  it('asks the tokenizer for the language and transcript mode', async () => {
    const { sessions } = fakeSessions([7]);
    await new CohereEngine(sessions, tokenizer, extractor).transcribe(seconds(1), 'ko');
    expect(tokenizer.prompt).toHaveBeenLastCalledWith('ko', 'verbatim');
    await new CohereEngine(sessions, tokenizer, extractor).transcribe(
      seconds(1),
      undefined,
      'clean'
    );
    expect(tokenizer.prompt).toHaveBeenLastCalledWith(undefined, 'clean');
  });

  it("hands the encoder the extractor's features and valid-frame count", async () => {
    const { sessions, encoded } = fakeSessions([7]);
    await new CohereEngine(sessions, tokenizer, extractor).transcribe(seconds(1));
    expect(encoded).toHaveLength(1);
    expect(encoded[0]).toMatchObject({ frames: 101, validFrames: 100 });
  });

  it('bounds the decode at 20 tokens per second of audio plus 16', async () => {
    // A repetition loop otherwise runs to the 512-token limit, holding up
    // every later utterance (Whisper's bound, for the same reason).
    const { sessions, fed, dispose } = fakeSessions(() => 7);
    const result = await new CohereEngine(sessions, tokenizer, extractor).transcribe(seconds(2));
    expect(fed.length - PROMPT.length).toBe(2 * 20 + 16 - 1);
    expect(result.text.split(' ')).toHaveLength(2 * 20 + 16);
    expect(dispose).toHaveBeenCalledOnce();
  });

  it("never exceeds the model's 512-token generation limit", async () => {
    const { sessions } = fakeSessions(() => 7);
    const result = await new CohereEngine(sessions, tokenizer, extractor).transcribe(seconds(60));
    expect(result.text.split(' ')).toHaveLength(512 - PROMPT.length);
  });

  it("releases the utterance's decoding state after a result", async () => {
    const { sessions, dispose } = fakeSessions([7]);
    await new CohereEngine(sessions, tokenizer, extractor).transcribe(seconds(1));
    expect(dispose).toHaveBeenCalledOnce();
  });

  it('releases it when a decoder step fails, and reports the failure', async () => {
    const dispose = vi.fn();
    const sessions: CohereSessions = {
      encode: async () => ({
        step: async () => {
          throw new Error('device lost');
        },
        dispose
      })
    };
    await expect(
      new CohereEngine(sessions, tokenizer, extractor).transcribe(seconds(1))
    ).rejects.toThrow('device lost');
    expect(dispose).toHaveBeenCalledOnce();
  });

  it('skips audio too short to make features without running the model', async () => {
    const { sessions, encoded } = fakeSessions([7]);
    const result = await new CohereEngine(sessions, tokenizer, extractor).transcribe(
      new Float32Array(100)
    );
    expect(result).toEqual({ text: '' });
    expect(encoded).toHaveLength(0);
  });

  it('says so when utterance after utterance recognizes nothing', async () => {
    // An empty result commits no cue and raises no error, so a broken engine
    // would otherwise look exactly like silence.
    const { sessions } = fakeSessions([]);
    const engine = new CohereEngine(sessions, tokenizer, extractor);
    expect((await engine.transcribe(seconds(1))).notice).toBeUndefined();
    expect((await engine.transcribe(seconds(1))).notice).toBeUndefined();
    expect((await engine.transcribe(seconds(1))).notice).toMatch(/no text in the last 3/i);
  });

  it('starts counting again once an utterance has text', async () => {
    let calls = 0;
    const sessions: CohereSessions = {
      encode: async () => {
        const withText = calls++ === 2;
        let steps = 0;
        return {
          step: async () => pick(withText && steps++ === PROMPT.length - 1 ? 7 : EOS),
          dispose: () => {}
        };
      }
    };
    const engine = new CohereEngine(sessions, tokenizer, extractor);
    await engine.transcribe(seconds(1));
    await engine.transcribe(seconds(1));
    expect((await engine.transcribe(seconds(1))).text).toBe('t7');
    expect((await engine.transcribe(seconds(1))).notice).toBeUndefined();
  });
});
