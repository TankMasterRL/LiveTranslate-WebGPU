// @vitest-environment node
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { beforeAll, describe, expect, it } from 'vitest';
import { whisperLanguage } from '../asr/whisper-language';
import { CHUNKER_OPTIONS } from '../audio/tuning';
import type { VadEngineKind } from '../audio/vad';
import type { AsrEngine } from '../pipeline.svelte';
import type { Translator } from '../translate/translator';
import {
  REPLAY_RESULTS_DIR,
  createLocalTranslation,
  createVad,
  createWhisper,
  haveSilero,
  haveTranslation,
  haveWhisper,
  readRecording,
  writeReplayArtifacts
} from './node-support';
import { composeRecording, type Recording } from './recording';
import { replayRecording, type ReplayTrace } from './replay';
import { formatReport, scoreReplay, type ReplayScore } from './score';
import { encodeWav } from './wav';

// Replays a real Korean recording through the real pipeline and measures what
// a viewer would get: how much of the speech reaches the recognizer, how well
// it is recognized, how late each line lands and whether the overlay ever
// shows it. Built to debug "delayed and missing transcription" — every run
// leaves a report and the recognizer's input audio in replay-results/
// (REPLAY_VERBOSE=1 also prints the reports).
//
// The speech is four FLEURS clips kept in Git LFS (tests/fixtures/speech/ko/,
// pinned in tests/fixtures/korean-speech.json) — `git lfs pull` after cloning.
// The Silero tests need its model (`bun run fetch:models`) and the recognition
// tests Whisper's q8 weights (`bun run fetch:whisper`, 77MB); the translation
// tests add the Korean→English model (`bun run fetch:translation`, 120MB).
// Each group skips itself when its files are absent.
//
// `it.fails` marks a KNOWN DEFECT: the expectation is the behaviour we want,
// it does not hold today, and the comment says why. When a fix lands the test
// starts passing, Vitest reports that, and the `.fails` comes off.

const SPEECH_DIR = process.env.SPEECH_FIXTURE_DIR ?? 'tests/fixtures/speech/ko';
const manifest = JSON.parse(readFileSync('tests/fixtures/korean-speech.json', 'utf8')) as {
  clips: Array<{
    id: string;
    file: string;
    sha256: string;
    text: string;
    speechMs: [number, number];
  }>;
};
// A checkout without `git lfs pull` has ~130-byte pointer files in place of the audio.
const haveSpeech = manifest.clips.every((clip) => {
  const path = join(SPEECH_DIR, clip.file);
  return existsSync(path) && statSync(path).size > 1024;
});

/** Speech level of a normally mastered video (-20dBFS RMS). */
const NORMAL_LEVEL = 0.1;
/** The same video with the player volume turned down by 20dB. */
const LOW_VOLUME = 0.1;

/** The four clips as one 62s "video": sentences of 3–21s with pauses between. */
function koreanRecording(gain = 1): Recording {
  const clips = manifest.clips.map((clip) => ({
    id: clip.id,
    text: clip.text,
    speechMs: clip.speechMs,
    samples: readRecording(join(SPEECH_DIR, clip.file)).samples
  }));
  const recording = composeRecording(clips, {
    sampleRate: 16_000,
    leadInMs: 1000,
    gapsMs: [1500, 400, 2500],
    tailMs: 1500,
    targetRms: NORMAL_LEVEL
  });
  return { ...recording, samples: recording.samples.map((sample) => sample * gain) };
}

/** Stands in for the recognizer where only capture and timing are under test. */
const stubAsr: AsrEngine = { load: async () => {}, transcribe: async () => ({ text: '(speech)' }) };

/** A stub that answers as Whisper does for a chunk it hears two phrases in. */
const twoSegmentAsr: AsrEngine = {
  load: async () => {},
  transcribe: async (audio) => {
    const halfMs = Math.round(audio.length / 16 / 2);
    return {
      text: '(first half) (second half)',
      segments: [
        { text: '(first half)', startMs: 0, endMs: halfMs },
        { text: '(second half)', startMs: halfMs, endMs: null }
      ]
    };
  }
};

interface Run {
  trace: ReplayTrace;
  score: ReplayScore;
}

async function replay(
  name: string,
  vadKind: VadEngineKind,
  asr: AsrEngine,
  recording = koreanRecording(),
  translator?: Translator
): Promise<Run> {
  const trace = await replayRecording({
    audio: recording,
    asr,
    translator,
    ...(await createVad(vadKind)),
    chunkerOptions: CHUNKER_OPTIONS
  });
  const score = scoreReplay(trace, recording.utterances);
  const report = formatReport(`Korean recording — ${name}`, trace, score);
  writeReplayArtifacts(`korean-${name.replace(/[^a-z0-9]+/gi, '-')}`, report, trace);
  if (process.env.REPLAY_VERBOSE) console.log(report);
  return { trace, score };
}

/** `id=value` per utterance, for assertion messages that say which line went wrong. */
const perUtterance = (
  score: ReplayScore,
  value: (u: ReplayScore['utterances'][number]) => unknown
) => score.utterances.map((u) => `${u.id}=${value(u)}`).join(', ');

describe.skipIf(!haveSpeech)('Korean recording replay', () => {
  beforeAll(() => {
    // The recording itself, to listen to or to play into the running app.
    const recording = koreanRecording();
    mkdirSync(REPLAY_RESULTS_DIR, { recursive: true });
    writeFileSync(
      join(REPLAY_RESULTS_DIR, 'korean-recording.wav'),
      encodeWav(recording.samples, recording.sampleRate)
    );
  });

  it('replays the pinned clips', () => {
    for (const clip of manifest.clips) {
      const bytes = readFileSync(join(SPEECH_DIR, clip.file));
      expect(createHash('sha256').update(bytes).digest('hex'), clip.file).toBe(clip.sha256);
    }
  });

  describe('capture with the energy VAD (the default)', () => {
    let normal: Run;
    let quiet: Run;
    let segmented: Run;
    beforeAll(async () => {
      normal = await replay('energy VAD', 'energy', stubAsr);
      segmented = await replay('energy VAD, two segments per chunk', 'energy', twoSegmentAsr);
      quiet = await replay(
        'energy VAD, low volume',
        'energy',
        stubAsr,
        koreanRecording(LOW_VOLUME)
      );
    }, 60_000);

    it('hands every utterance of a normally loud video to the recognizer', () => {
      const captured = perUtterance(normal.score, (u) => u.capturedFraction.toFixed(2));
      for (const utterance of normal.score.utterances) {
        expect(utterance.capturedFraction, captured).toBeGreaterThan(0.85);
      }
    });

    // Regression: EnergyVad compared each frame's RMS to a fixed 0.02, and
    // tab capture records at the player's volume — turned down 20dB, 82% of
    // this speech sat under the threshold and never reached the recognizer.
    // The threshold now follows the volume.
    it('still hears the video when the player volume is turned down', () => {
      const captured = perUtterance(quiet.score, (u) => u.capturedFraction.toFixed(2));
      for (const utterance of quiet.score.utterances) {
        expect(utterance.capturedFraction, captured).toBeGreaterThan(0.85);
      }
      // …and cuts it into the same chunks as at full volume.
      expect(quiet.trace.utterances).toHaveLength(normal.trace.utterances.length);
    });

    // Regression: the energy VAD lost a first sound too — 140ms of the opening
    // utterance at low volume, while its threshold was still finding the level.
    it('keeps the first sound of every utterance, at any volume', () => {
      for (const { score } of [normal, quiet]) {
        const cut = perUtterance(score, (u) => `${u.onsetLossMs}ms`);
        for (const utterance of score.utterances) {
          expect(utterance.onsetLossMs, cut).toBeLessThanOrEqual(20);
        }
      }
    });

    // Regression: a chunk used to reach the recognizer only once the VAD had
    // heard its closing silence, so the first words of a sentence were as old
    // as the sentence was long before any recognition time was added — 9–10s
    // here. The chunker now ends a chunk at a pause in the speech once it is
    // 2.5s long. (The recognizer is a stub: this is the pipeline's own lag.)
    it('subtitles a sentence within 6s of its first word', () => {
      const lag = perUtterance(normal.score, (u) => `${u.maxLagMs}ms`);
      for (const utterance of normal.score.utterances) {
        expect(utterance.maxLagMs, lag).toBeLessThanOrEqual(6000);
      }
    });

    // Regression: when the recognizer returned a chunk as several timed
    // segments, each was committed as a cue at its true (past) time and only
    // the last was kept on screen for reading — someone watching live never
    // saw the earlier ones, though the transcript panel listed them. A chunk
    // is now one cue. (The stub answers every chunk in two segments.)
    it('shows all of a chunk the recognizer splits in two', () => {
      const shown = perUtterance(segmented.score, (u) => u.shownFraction.toFixed(2));
      for (const utterance of segmented.score.utterances) {
        expect(utterance.shownFraction, shown).toBe(1);
      }
      for (const cue of segmented.trace.cues) {
        expect(cue.text).toBe('(first half) (second half)');
      }
    });
  });

  describe.skipIf(!haveSilero)('capture with the Silero VAD', () => {
    let normal: Run;
    let quiet: Run;
    beforeAll(async () => {
      normal = await replay('Silero VAD', 'silero', stubAsr);
      quiet = await replay(
        'Silero VAD, low volume',
        'silero',
        stubAsr,
        koreanRecording(LOW_VOLUME)
      );
    }, 120_000);

    it('hands every utterance to the recognizer, at any volume', () => {
      for (const { score } of [normal, quiet]) {
        const captured = perUtterance(score, (u) => u.capturedFraction.toFixed(2));
        for (const utterance of score.utterances) {
          expect(utterance.capturedFraction, captured).toBeGreaterThan(0.85);
        }
      }
    });

    // Regression: garbled first words. A chunk began at the frame the VAD
    // fired on, and Silero fires late — a frame by construction, more while
    // its probability climbs — so 40–100ms of every utterance never reached
    // the recognizer, 260ms of one with the volume down. The chunker now
    // opens a chunk with the audio from just before. (20ms is the resolution
    // of the reference spans.)
    it('keeps the first sound of every utterance, at any volume', () => {
      for (const { score } of [normal, quiet]) {
        const cut = perUtterance(score, (u) => `${u.onsetLossMs}ms`);
        for (const utterance of score.utterances) {
          expect(utterance.onsetLossMs, cut).toBeLessThanOrEqual(20);
        }
      }
    });

    // Regression: worst here, since Silero bridges the short pauses the
    // energy VAD splits on — a long sentence ran to the old 20s cap (19.4s).
    it('subtitles a sentence within 6s of its first word', () => {
      const lag = perUtterance(normal.score, (u) => `${u.maxLagMs}ms`);
      for (const utterance of normal.score.utterances) {
        expect(utterance.maxLagMs, lag).toBeLessThanOrEqual(6000);
      }
    });
  });

  describe.skipIf(!haveWhisper || !haveSilero)('recognition with Whisper', () => {
    let auto: Run;
    let autoQuiet: Run;
    let korean: Run;
    let koreanSilero: Run;
    beforeAll(async () => {
      // The app's default: no language given, so Whisper has to detect it.
      auto = await replay('Whisper on auto-detect, energy VAD', 'energy', await createWhisper());
      autoQuiet = await replay(
        'Whisper on auto-detect, energy VAD, low volume',
        'energy',
        await createWhisper(),
        koreanRecording(LOW_VOLUME)
      );
      const language = whisperLanguage('ko-KR');
      korean = await replay(
        'Whisper set to Korean, energy VAD',
        'energy',
        await createWhisper(language)
      );
      koreanSilero = await replay(
        'Whisper set to Korean, Silero VAD',
        'silero',
        await createWhisper(language)
      );
    }, 600_000);

    // whisper-base is no Korean specialist: ~0.2 is its level on these clips
    // (up to 0.36 on the shortest). The bounds leave room for the quantized
    // model decoding a little differently from one CPU to the next; decoded
    // in the wrong language, every utterance scores above 1.
    const expectKoreanTranscript = ({ trace, score }: Run) => {
      expect(score.cer).toBeLessThan(0.3);
      const cer = perUtterance(score, (u) => u.cer.toFixed(2));
      for (const utterance of score.utterances) expect(utterance.cer, cer).toBeLessThan(0.6);
      expect(trace.error).toBeNull();
    };

    // Regression: transformers.js does not detect the language. Given none
    // it decodes as English, and Korean speech came out as invented English
    // sentences (CER 2.0) until WhisperRecognizer did the detecting.
    it('transcribes Korean with the spoken language left on auto-detect', () => {
      expectKoreanTranscript(auto);
    });

    // The defaults end to end, 20dB down: the energy VAD has to hear it and
    // Whisper, which normalizes its input, has to make the same of it.
    it('transcribes Korean just as well with the player volume turned down', () => {
      expectKoreanTranscript(autoQuiet);
    });

    it('transcribes Korean with the spoken language set to Korean', () => {
      expectKoreanTranscript(korean);
    });

    it('transcribes Korean with the Silero VAD doing the listening', () => {
      expectKoreanTranscript(koreanSilero);
    });

    // Real segmentation this time: whatever Whisper splits, nothing it
    // recognized may go unseen (it was 64% with Silero, before).
    it('puts every line it recognizes on the overlay', () => {
      for (const { score } of [auto, autoQuiet, korean, koreanSilero]) {
        expect(score.shownFraction).toBe(1);
      }
    });
  });

  describe.skipIf(!haveWhisper || !haveTranslation)('local translation into English', () => {
    const runs: Record<string, Run> = {};
    beforeAll(async () => {
      // "Auto → English" (the panel's default) with the spoken language set
      // to Korean, and Korean chosen as the source outright.
      const korean = whisperLanguage('ko-KR');
      runs.auto = await replay(
        'translated, source on auto',
        'energy',
        await createWhisper(korean),
        koreanRecording(),
        await createLocalTranslation('auto', 'ko-KR')
      );
      runs.korean = await replay(
        'translated, source set to Korean',
        'energy',
        await createWhisper(korean),
        koreanRecording(),
        await createLocalTranslation('ko')
      );
    }, 600_000);

    // Regression: both used to come out as noise. "Auto → English" ran the
    // multilingual opus-mt model on every language, and it cannot read
    // Hangul — a line about the carbon economy became "I'm sorry. I'm so
    // sorry." Korean lines now go to opus-mt-ko-en. The words looked for are
    // what the speech is about; most must survive recognition and translation
    // (not all: whisper-base mishears a few, differently from CPU to CPU).
    it.each(['auto', 'korean'])('translates the Korean recording (source: %s)', (source) => {
      const { trace } = runs[source];

      expect(trace.error).toBeNull();
      for (const cue of trace.cues) {
        expect(cue.translation, cue.text).toMatch(/[a-z]{3}/i);
        expect(cue.translation, cue.text).not.toMatch(/\p{Script=Hangul}/u);
      }
      const english = trace.cues.map((cue) => cue.translation).join(' ');
      const topics = [/carbon/i, /forest/i, /Turk/i, /shopping/i, /market/i, /church/i];
      const found = topics.filter((topic) => topic.test(english));
      expect(found.length, english).toBeGreaterThanOrEqual(4);
    });
  });
});
