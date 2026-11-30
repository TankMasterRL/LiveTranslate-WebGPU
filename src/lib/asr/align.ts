import { makeCue, type SubtitleCue } from '../subtitles/cue';
import { cleanTranscript, type AsrResult } from './transcript';

export interface AlignOptions {
  /** When the utterance actually began on the media timeline. */
  utteranceStartMs: number;
  /** Length of the transcribed audio chunk. */
  utteranceDurationMs: number;
}

/**
 * Turn an ASR result into the cue for its utterance: the whole text, over the
 * span of the audio it was recognized from. Blank results give null. (Keeping
 * the cue on screen long enough to read is the pipeline's concern.)
 *
 * One cue, even when the recognizer returns the utterance as several timed
 * segments. A cue per segment, each at its true time, puts every segment but
 * the last in the past by the time the result arrives — someone watching live
 * never sees them — and the chunker already keeps utterances to a few
 * seconds, which is one subtitle line. It is also the unit that translates:
 * segments are clause fragments, and a translation cannot be split back
 * across them.
 *
 * The text is the utterance as recognized, keeping its own spacing (none
 * between Chinese segments, say), falling back to the joined segment texts.
 * The segments' timestamps are not used: for a short chunk Whisper's can run
 * to the end of its 30s window, which left cues up for half a minute.
 */
export function utteranceToCue(result: AsrResult, options: AlignOptions): SubtitleCue | null {
  const text =
    cleanTranscript(result.text) ||
    (result.segments ?? [])
      .map((segment) => cleanTranscript(segment.text))
      .filter((segment) => segment.length > 0)
      .join(' ');
  if (!text) return null;
  return makeCue({
    text,
    startMs: options.utteranceStartMs,
    endMs: options.utteranceStartMs + options.utteranceDurationMs
  });
}
