// @vitest-environment node
import { readFileSync } from 'node:fs';
import { basename } from 'node:path';
import { describe, expect, it } from 'vitest';
import { CHUNKER_OPTIONS } from '../audio/tuning';
import {
  createVad,
  createWhisper,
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
//   REPLAY_AUDIO=clip.wav REPLAY_LANGUAGE=korean bun run replay
//
//   REPLAY_AUDIO      the recording, as a WAV file (any sample rate; stereo is
//                     downmixed). `ffmpeg -i video.mp4 -ac 1 clip.wav` makes one.
//   REPLAY_VAD        energy (default, as in the app) or silero
//   REPLAY_LANGUAGE   language to give Whisper, e.g. korean. Unset is what
//                     the app sends today.
//   REPLAY_REFERENCE  a text file with what is actually said, to get an
//                     error rate for the transcript
//   REPLAY_ASR_RTF    model a slower device: seconds of recognition per
//                     second of audio (default 0 — results land instantly, so
//                     the report shows the pipeline's own delay)
//
// Needs `bun run fetch:whisper` (and `fetch:models` for silero). The report
// is printed and saved with the recognizer's input chunks under
// replay-results/<file name>/. Skipped unless REPLAY_AUDIO is set.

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
      if (!haveWhisper) throw new Error('Whisper weights not found — run `bun run fetch:whisper`.');
      if (vadKind === 'silero' && !haveSilero) {
        throw new Error('Silero model not found — run `bun run fetch:models`.');
      }
      const language = process.env.REPLAY_LANGUAGE || undefined;
      const realTimeFactor = Number(process.env.REPLAY_ASR_RTF ?? 0);
      if (!Number.isFinite(realTimeFactor) || realTimeFactor < 0) {
        throw new Error('REPLAY_ASR_RTF must be a non-negative number.');
      }

      const trace = await replayRecording({
        audio: readRecording(path),
        asr: await createWhisper(language),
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
      const title = `${basename(path)} — ${vadKind} VAD, Whisper language=${language ?? '(none)'}`;
      const report = formatReport(title, trace, scoreReplay(trace, references));
      const dir = writeReplayArtifacts(basename(path).replace(/\.[^.]+$/, ''), report, trace);
      console.log(`${report}\nreport and recognizer input chunks: ${dir}/`);

      expect(trace.error).toBeNull();
    },
    30 * 60_000
  );
});
