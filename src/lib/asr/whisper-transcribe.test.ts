import { describe, expect, it, vi } from 'vitest';
import {
  WhisperRecognizer,
  createLanguageDetector,
  whisperTranscribe,
  type WhisperPipeline
} from './whisper-transcribe';

describe('whisperTranscribe', () => {
  it('asks for a timestamped transcription in the given language', async () => {
    const transcriber = vi.fn(async () => ({ text: '', chunks: [] }));
    const audio = new Float32Array(16_000);

    await whisperTranscribe(transcriber, audio, 'korean');

    expect(transcriber).toHaveBeenCalledWith(audio, {
      language: 'korean',
      task: 'transcribe',
      return_timestamps: true,
      max_new_tokens: 36
    });
  });

  it('bounds the output by the length of the audio, in one decoding pass', async () => {
    // 20 tokens per second of audio and 16 to spare: several times what
    // speech needs, a fraction of what a repetition loop would run to.
    const transcriber = vi.fn(async () => ({ text: '', chunks: [] }));

    await whisperTranscribe(transcriber, new Float32Array(5.5 * 16_000), 'ko');

    expect(transcriber.mock.calls[0]).toMatchObject([{}, { max_new_tokens: 126 }]);
  });

  it('maps the timestamped chunks to segments in milliseconds', async () => {
    const transcriber = async () => ({
      text: ' 안녕하세요. 반갑습니다.',
      chunks: [
        { text: ' 안녕하세요.', timestamp: [0, 1.52] },
        { text: ' 반갑습니다.', timestamp: [1.52, 3] }
      ]
    });

    expect(await whisperTranscribe(transcriber, new Float32Array(1))).toEqual({
      text: ' 안녕하세요. 반갑습니다.',
      segments: [
        { text: ' 안녕하세요.', startMs: 0, endMs: 1520 },
        { text: ' 반갑습니다.', startMs: 1520, endMs: 3000 }
      ]
    });
  });

  it('keeps an open-ended final timestamp as null', async () => {
    const transcriber = async () => ({
      text: ' 끝',
      chunks: [{ text: ' 끝', timestamp: [0.5, null] }]
    });

    const { segments } = await whisperTranscribe(transcriber, new Float32Array(1));

    expect(segments).toEqual([{ text: ' 끝', startMs: 500, endMs: null }]);
  });

  it('unwraps the batch form and tolerates missing fields', async () => {
    expect(await whisperTranscribe(async () => [{ text: 'hi' }], new Float32Array(1))).toEqual({
      text: 'hi',
      segments: []
    });
    expect(await whisperTranscribe(async () => null, new Float32Array(1))).toEqual({
      text: '',
      segments: []
    });
  });
});

/** Stands in for transformers.js' Tensor: just remembers how it was built. */
class FakeTensor {
  constructor(
    readonly type: string,
    readonly data: unknown,
    readonly dims: number[]
  ) {}
}

describe('createLanguageDetector', () => {
  // A 10-token vocabulary: <|startoftranscript|> is 1, the languages 4–6.
  const pipelineWith = (logits: number[]) => {
    const model = Object.assign(
      vi.fn(async () => ({ logits: { data: Float32Array.from(logits) } })),
      {
        generation_config: {
          decoder_start_token_id: 1,
          lang_to_id: { '<|en|>': 4, '<|ko|>': 5, '<|ja|>': 6 }
        }
      }
    );
    const processor = vi.fn(async () => ({ input_features: 'mel' }));
    return { model, processor };
  };

  it('asks the decoder for the token after <|startoftranscript|>', async () => {
    const pipeline = pipelineWith(new Array(10).fill(0));
    const audio = new Float32Array(16_000);

    await createLanguageDetector(pipeline, FakeTensor)(audio);

    expect(pipeline.processor).toHaveBeenCalledWith(audio);
    expect(pipeline.model).toHaveBeenCalledWith({
      input_features: 'mel',
      decoder_input_ids: new FakeTensor('int64', BigInt64Array.from([1n]), [1, 1])
    });
  });

  it('frees the outputs the runtime left on the GPU', async () => {
    // On WebGPU the decoder's key/value outputs stay in GPU buffers for the
    // next decoding step. There is none here, so nobody else will free them.
    const logits = { data: new Float32Array(10), location: 'cpu', dispose: vi.fn() };
    const present = { data: null, location: 'gpu-buffer', dispose: vi.fn() };
    const pipeline = pipelineWith([]);
    pipeline.model.mockResolvedValue({ logits, 'present.0.decoder.key': present } as never);

    await createLanguageDetector(pipeline, FakeTensor)(new Float32Array(1));

    expect(present.dispose).toHaveBeenCalledOnce();
    expect(logits.dispose).not.toHaveBeenCalled();
  });

  it('picks the likeliest language token and reports its share among the languages', async () => {
    // Token 9 (not a language) scores highest and must not win or dilute.
    const logits = [0, 0, 0, 0, 1, 3, 1, 0, 0, 50];
    const guess = await createLanguageDetector(
      pipelineWith(logits),
      FakeTensor
    )(new Float32Array(1));

    expect(guess.language).toBe('ko');
    expect(guess.probability).toBeCloseTo(Math.exp(3) / (Math.exp(3) + 2 * Math.exp(1)));
  });
});

describe('WhisperRecognizer', () => {
  const seconds = (n: number) => new Float32Array(n * 16_000);
  const setup = (guesses: Array<{ language: string; probability: number }>) => {
    const transcriber = vi.fn(async () => ({ text: 'ok', chunks: [] }));
    const detect = vi.fn(async () => guesses.shift()!);
    const recognizer = new WhisperRecognizer(transcriber as unknown as WhisperPipeline, detect);
    const languages = () =>
      transcriber.mock.calls
        .map((call) => (call as unknown[])[1])
        .map((options) => (options as { language: string }).language);
    return { recognizer, detect, languages };
  };

  it('uses a language it is given and never detects', async () => {
    const { recognizer, detect, languages } = setup([]);

    await recognizer.transcribe(seconds(5), 'ko');

    expect(detect).not.toHaveBeenCalled();
    expect(languages()).toEqual(['ko']);
  });

  it('detects the language when given none, instead of assuming English', async () => {
    const { recognizer, detect, languages } = setup([{ language: 'ko', probability: 0.99 }]);
    const audio = seconds(5);

    const result = await recognizer.transcribe(audio);

    expect(detect).toHaveBeenCalledWith(audio);
    expect(languages()).toEqual(['ko']);
    expect(result.text).toBe('ok');
  });

  it('transcribes a short utterance in the language already established', async () => {
    const { recognizer, detect, languages } = setup([{ language: 'ko', probability: 0.99 }]);

    await recognizer.transcribe(seconds(5));
    await recognizer.transcribe(seconds(1));

    expect(detect).toHaveBeenCalledOnce();
    expect(languages()).toEqual(['ko', 'ko']);
  });

  it('goes with the best guess while nothing is established yet', async () => {
    const { recognizer, languages } = setup([
      { language: 'tr', probability: 0.62 },
      { language: 'ko', probability: 0.99 }
    ]);

    await recognizer.transcribe(seconds(1));
    await recognizer.transcribe(seconds(5));

    expect(languages()).toEqual(['tr', 'ko']);
  });

  it('starts over after a reset', async () => {
    const { recognizer, detect, languages } = setup([
      { language: 'ko', probability: 0.99 },
      { language: 'ko', probability: 0.99 },
      { language: 'ja', probability: 0.95 }
    ]);
    await recognizer.transcribe(seconds(5));
    await recognizer.transcribe(seconds(5));

    recognizer.reset();
    await recognizer.transcribe(seconds(5));

    expect(detect).toHaveBeenCalledTimes(3);
    expect(languages()).toEqual(['ko', 'ko', 'ja']);
  });
});
