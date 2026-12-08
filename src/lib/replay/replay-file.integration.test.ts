// @vitest-environment node
import { readFileSync } from 'node:fs';
import { basename } from 'node:path';
import { describe, expect, it } from 'vitest';
import { cohereLanguage } from '../asr/cohere/model';
import { whisperLanguage } from '../asr/whisper-language';
import { CHUNKER_OPTIONS } from '../audio/tuning';
import {
  createCohere,
  createVad,
  createWhisper,
  haveCohere,
  haveSilero,
  haveWhisper,
  readRecording,
  writeReplayArtifacts
} from './node-support';
import { replayRecording } from './replay';
import { formatReport, scoreReplay } from './score';

// Replay any recording through the pipeline — the tool for a clip that
// misbehaves in the app:
//
//   REPLAY_AUDIO=clip.wav REPLAY_LANGUAGE=ko-KR bun run replay
//
//   REPLAY_AUDIO      the recording, as a WAV file (any sample rate; stereo is
//                     downmixed). `ffmpeg -i video.mp4 -ac 1 clip.wav` makes one.
//   REPLAY_VAD        energy (default, as in the app) or silero
//   REPLAY_ENGINE     whisper (default, as in the app) or cohere
//   REPLAY_LANGUAGE   the panel's "Spoken language": a locale or language
//                     code, e.g. ko-KR. Unset is the default, auto-detect.
//   REPLAY_REFERENCE  a text file with what is actually said, to get an
//                     error rate for the transcript
//   REPLAY_ASR_RTF    model a slower device: seconds of recognition per
//                     second of audio (default 0 — results land instantly, so
//                     the report shows the pipeline's own delay)
//
// Needs `bun run fetch:whisper` (`fetch:cohere` for cohere, `fetch:models` for
// silero). The report is printed and saved with the recognizer's input chunks
// under replay-results/<file name>/. Skipped unless REPLAY_AUDIO is set.

const AUDIO = process.env.REPLAY_AUDIO;

describe.skipIf(!AUDIO)('replay of a recording (REPLAY_AUDIO)', () => {
  it(
    'runs the recording through the pipeline and reports what became of it',
    async () => {
      const path = AUDIO!;
      const vadKind = process.env.REPLAY_VAD ?? 'energy';
      if (vadKind !== 'energy' && vadKind !== 'silero') {
        throw new Error(`REPLAY_VAD must be "energy" or "silero", not "${vadKind}".`);
      }
      const engine = process.env.REPLAY_ENGINE ?? 'whisper';
      if (engine !== 'whisper' && engine !== 'cohere') {
        throw new Error(`REPLAY_ENGINE must be "whisper" or "cohere", not "${engine}".`);
      }
      const recognizer = engine === 'cohere' ? 'Cohere Transcribe' : 'Whisper';
      if (engine === 'whisper' && !haveWhisper) {
        throw new Error('Whisper weights not found — run `bun run fetch:whisper`.');
      }
      if (engine === 'cohere' && !haveCohere) {
        throw new Error('Cohere Transcribe weights not found — run `bun run fetch:cohere`.');
      }
      if (vadKind === 'silero' && !haveSilero) {
        throw new Error('Silero model not found — run `bun run fetch:models`.');
      }
      const spoken = process.env.REPLAY_LANGUAGE || 'auto';
      const language = engine === 'cohere' ? cohereLanguage(spoken) : whisperLanguage(spoken);
      if (spoken !== 'auto' && !language) {
        throw new Error(`REPLAY_LANGUAGE "${spoken}" is not a language ${recognizer} knows.`);
      }
      const realTimeFactor = Number(process.env.REPLAY_ASR_RTF ?? 0);
      if (!Number.isFinite(realTimeFactor) || realTimeFactor < 0) {
        throw new Error('REPLAY_ASR_RTF must be a non-negative number.');
      }

      const trace = await replayRecording({
        audio: readRecording(path),
        asr: engine === 'cohere' ? await createCohere(language) : await createWhisper(language),
        ...(await createVad(vadKind)),
        chunkerOptions: CHUNKER_OPTIONS,
        asrLatencyMs: (audioMs) => audioMs * realTimeFactor
      });

      // With a transcript, the whole recording is one utterance to score.
      const transcript = process.env.REPLAY_REFERENCE;
      const references = transcript
        ? [
            {
              id: 'transcript',
              text: readFileSync(transcript, 'utf8'),
              startMs: 0,
              endMs: trace.durationMs
            }
          ]
        : [];
      const title = `${basename(path)} — ${vadKind} VAD, ${recognizer} language=${language ?? 'auto'}`;
      const report = formatReport(title, trace, scoreReplay(trace, references));
      const dir = writeReplayArtifacts(basename(path).replace(/\.[^.]+$/, ''), report, trace);
      console.log(`${report}\nreport and recognizer input chunks: ${dir}/`);

      expect(trace.error).toBeNull();
    },
    30 * 60_000
  );
});
