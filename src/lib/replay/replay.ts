import type { AsrResult, AsrSegment } from '../asr/transcript';
import { CaptureFramer } from '../audio/capture-framer';
import type { SpeechChunkerOptions } from '../audio/chunker';
import type { Vad } from '../audio/vad';
import { TranscriptionPipeline, type AsrEngine } from '../pipeline.svelte';
import type { SubtitleCue } from '../subtitles/cue';
import { SubtitleTrack } from '../subtitles/track.svelte';
import type { Translator } from '../translate/translator';

const TARGET_RATE = 16_000;
const FRAME_SIZE = 512;
const FRAME_MS = (FRAME_SIZE / TARGET_RATE) * 1000;
/** Web Audio's render quantum: the block size the capture worklet posts. */
const QUANTUM = 128;

export interface ReplayOptions {
  /** The mono recording to play, at any sample rate. */
  audio: { samples: Float32Array; sampleRate: number };
  /** The recognizer: a real engine, or a fake when only capture is under test. */
  asr: AsrEngine;
  vad: Vad;
  /**
   * Resolves once the VAD has digested every frame fed so far. Live capture
   * gives an asynchronous VAD (Silero) 32ms per frame to finish; a replay
   * runs as fast as it can, so it has to wait explicitly.
   */
  settle?: () => Promise<void>;
  translator?: Translator;
  chunkerOptions?: SpeechChunkerOptions;
  /**
   * Media-clock time the recognizer takes for an utterance of the given
   * length (default 0: instant). The real inference still runs, but its
   * result is released on this modelled schedule — one utterance at a time,
   * as AsrWorkerClient serializes them — so a run is reproducible on any
   * machine and can stand in for a slower or faster device.
   */
  asrLatencyMs?: (audioMs: number) => number;
  /** Likewise for one translation (default 0). */
  translationLatencyMs?: (text: string) => number;
}

/** One chunk of speech the pipeline handed to the recognizer. */
export interface ReplayUtterance {
  /** The stretch of the recording the chunk's audio was cut from. */
  startMs: number;
  endMs: number;
  /** When the chunker emitted it — the earliest recognition could begin. */
  emittedMs: number;
  /** When recognition began, after waiting for earlier utterances. */
  startedMs: number;
  /** When the result came back on the modelled schedule. */
  completedMs: number;
  /** Wall-clock time the real inference took on this machine. */
  wallMs: number;
  text: string;
  segments: AsrSegment[];
  notice: string | null;
  error: string | null;
  /** The audio itself, to listen to what the recognizer was given. */
  audio: Float32Array;
}

/** A committed cue plus the media-clock time it reached the subtitle track. */
export interface ReplayCue extends SubtitleCue {
  committedMs: number;
}

export interface ReplayTrace {
  /** Length of the recording. */
  durationMs: number;
  /** Media-clock time the last result landed (≥ durationMs). */
  endedMs: number;
  utterances: ReplayUtterance[];
  cues: ReplayCue[];
  /** The pipeline's error/notice state when the replay finished. */
  error: string | null;
  notice: string | null;
}

/**
 * Play a recording through the real TranscriptionPipeline — capture framing,
 * VAD, chunker, recognizer, translator, subtitle track — on a simulated media
 * clock, and trace what happened to the speech: which audio reached the
 * recognizer, when, what came back, and when each cue was committed.
 *
 * The clock is the recording's own position, so every timing in the trace is
 * exact and repeatable. Real inference pauses the clock instead of racing it.
 */
export async function replayRecording(options: ReplayOptions): Promise<ReplayTrace> {
  const { samples, sampleRate } = options.audio;
  const asrLatencyMs = options.asrLatencyMs ?? (() => 0);
  const translationLatencyMs = options.translationLatencyMs ?? (() => 0);

  let clockMs = 0;
  /** Real async work (inference, translation) that has not settled yet. */
  let inflight = 0;
  /** Results waiting for the media clock to reach their due time, soonest first. */
  const deferred: Array<{ dueMs: number; release: () => void }> = [];

  /** Hold a real result back until the media clock reaches `dueMs`. */
  const defer = <T>(real: Promise<T>, dueMs: number): Promise<T> => {
    inflight++;
    const settled = real.finally(() => inflight--);
    settled.catch(() => {}); // surfaces on release, not as an unhandled rejection
    return new Promise<T>((resolve, reject) => {
      const index = deferred.findIndex((entry) => entry.dueMs > dueMs);
      const entry = { dueMs, release: () => void settled.then(resolve, reject) };
      deferred.splice(index === -1 ? deferred.length : index, 0, entry);
    });
  };

  /** Run until nothing is in flight and every continuation has had its turn. */
  const quiesce = async () => {
    do {
      await new Promise((resolve) => setImmediate(resolve));
      await options.settle?.();
    } while (inflight > 0);
  };

  /** Release every result due by `untilMs`, each at its own time. */
  const releaseDue = async (untilMs: number) => {
    while (deferred.length > 0 && deferred[0].dueMs <= untilMs) {
      const next = deferred.shift()!;
      clockMs = Math.max(clockMs, next.dueMs);
      next.release();
      await quiesce();
    }
  };

  // Whether the frame being fed went into the open chunk: a chunk closed by
  // a silent frame ends before that frame, which the pipeline's own timing
  // (accurate to a frame) does not allow for.
  let frameWasSpeech = false;
  /** The span of the chunk about to be transcribed, as the pipeline dates it. */
  let chunkEndMs = 0;
  const vad: Vad = {
    process: (frame) => (frameWasSpeech = options.vad.process(frame)),
    reset: () => options.vad.reset()
  };

  const utterances: ReplayUtterance[] = [];
  let busyUntilMs = 0;
  const asr: AsrEngine = {
    load: (backend) => options.asr.load(backend),
    transcribe: (audio) => {
      const audioMs = Math.round((audio.length / TARGET_RATE) * 1000);
      const startedMs = Math.max(clockMs, busyUntilMs);
      const endMs = frameWasSpeech ? chunkEndMs : chunkEndMs - FRAME_MS;
      const utterance: ReplayUtterance = {
        startMs: endMs - audioMs,
        endMs,
        emittedMs: clockMs,
        startedMs,
        completedMs: startedMs + asrLatencyMs(audioMs),
        wallMs: 0,
        text: '',
        segments: [],
        notice: null,
        error: null,
        audio: audio.slice() // engines may transfer the buffer away
      };
      busyUntilMs = utterance.completedMs;
      utterances.push(utterance);

      const began = performance.now();
      const real = options.asr.transcribe(audio).then(
        (result: AsrResult) => {
          utterance.wallMs = performance.now() - began;
          utterance.text = result.text;
          utterance.segments = result.segments ?? [];
          utterance.notice = result.notice ?? null;
          return result;
        },
        (err: unknown) => {
          utterance.wallMs = performance.now() - began;
          utterance.error = err instanceof Error ? err.message : String(err);
          throw err;
        }
      );
      return defer(real, utterance.completedMs);
    }
  };

  const source = options.translator;
  const translator: Translator | undefined = source && {
    translate: (text, translateOptions) =>
      defer(source.translate(text, translateOptions), clockMs + translationLatencyMs(text))
  };

  const cues: ReplayCue[] = [];
  const track = new SubtitleTrack({ maxCues: Number.POSITIVE_INFINITY });
  const commit = track.commit.bind(track);
  track.commit = (cue) => {
    cues.push({ ...cue, committedMs: clockMs });
    commit(cue);
  };

  let feed: (frame: Float32Array) => void = () => {};
  const pipeline = new TranscriptionPipeline({
    track,
    asr,
    translator,
    vad,
    chunkerOptions: options.chunkerOptions,
    nowMs: () => clockMs,
    onChunk: (chunk) => (chunkEndMs = chunk.endMs),
    detect: async () => ({ supported: true }),
    requestStream: async () => ({}) as MediaStream,
    createCapture: (onFrame) => {
      feed = onFrame;
      return { start: async () => {}, stop: async () => {} };
    }
  });
  await pipeline.start('microphone');
  if (pipeline.status !== 'listening') {
    throw new Error(`The pipeline failed to start: ${pipeline.error ?? pipeline.status}`);
  }

  // The recording arrives exactly as live capture delivers it: in render
  // quanta at its own sample rate, through the capture path's framer.
  const framer = new CaptureFramer({
    inputRate: sampleRate,
    targetRate: TARGET_RATE,
    frameSize: FRAME_SIZE
  });
  for (let offset = 0; offset < samples.length; offset += QUANTUM) {
    const end = Math.min(offset + QUANTUM, samples.length);
    const nowMs = (end * 1000) / sampleRate;
    for (const frame of framer.push(samples.slice(offset, end))) {
      await releaseDue(nowMs);
      clockMs = nowMs;
      feed(frame);
      await quiesce();
      await releaseDue(nowMs);
    }
  }

  const durationMs = (samples.length * 1000) / sampleRate;
  await releaseDue(durationMs);
  clockMs = Math.max(clockMs, durationMs);
  await pipeline.stop(); // flushes speech still open at the end
  await quiesce();
  while (deferred.length > 0) await releaseDue(deferred[0].dueMs);

  return {
    durationMs,
    endedMs: clockMs,
    utterances,
    cues,
    error: pipeline.error,
    notice: pipeline.notice
  };
}
