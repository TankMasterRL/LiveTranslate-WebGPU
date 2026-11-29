import type { AsrResult, AsrSegment } from './transcript';

/**
 * The call shape of a transformers.js automatic-speech-recognition pipeline
 * (dynamically typed upstream, so kept loose here).
 */
export type WhisperPipeline = (
  audio: Float32Array,
  options: Record<string, unknown>
) => Promise<unknown>;

interface WhisperOutput {
  text?: string;
  chunks?: Array<{ text?: string; timestamp?: [number | null, number | null] }>;
}

/**
 * Run one utterance through a Whisper pipeline and shape its output into an
 * AsrResult. Shared by the browser worker and the Node engine the recording
 * replay tests use, so both decode with exactly the same options.
 */
export async function whisperTranscribe(
  transcriber: WhisperPipeline,
  audio: Float32Array,
  language?: string
): Promise<AsrResult & { segments: AsrSegment[] }> {
  const output = await transcriber(audio, {
    language,
    task: 'transcribe',
    return_timestamps: true
  });
  // Single audio input -> single result object (arrays only appear for batches).
  const item = (Array.isArray(output) ? output[0] : output) as WhisperOutput | null | undefined;
  const toMs = (seconds: number | null | undefined) =>
    seconds == null ? null : Math.round(seconds * 1000);
  const segments = (item?.chunks ?? []).map((chunk) => ({
    text: chunk.text ?? '',
    startMs: toMs(chunk.timestamp?.[0]),
    endMs: toMs(chunk.timestamp?.[1])
  }));
  return { text: item?.text ?? '', segments };
}
