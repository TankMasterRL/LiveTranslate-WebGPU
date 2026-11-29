import { describe, expect, it, vi } from 'vitest';
import { whisperTranscribe } from './whisper-transcribe';

describe('whisperTranscribe', () => {
  it('asks for a timestamped transcription in the given language', async () => {
    const transcriber = vi.fn(async () => ({ text: '', chunks: [] }));
    const audio = new Float32Array(16_000);

    await whisperTranscribe(transcriber, audio, 'korean');

    expect(transcriber).toHaveBeenCalledWith(audio, {
      language: 'korean',
      task: 'transcribe',
      return_timestamps: true
    });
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
