import { selectActiveCue } from '../subtitles/select';
import type { ReferenceUtterance } from './recording';
import type { ReplayCue, ReplayTrace } from './replay';
import { charErrorRate, normalizeForScoring } from './text';

export interface ScoreOptions {
  /** The overlay's linger either side of a cue's span (the app uses 250ms). */
  lingerMs?: number;
  /** Shortest time on screen that counts as having been shown (default 500ms). */
  minShownMs?: number;
}

/** What became of one committed cue. */
export interface CueScore {
  text: string;
  /** The translation the overlay displayed instead, if there was one. */
  translation?: string;
  startMs: number;
  endMs: number;
  committedMs: number;
  /** How old the cue's first words were when it was committed. */
  lagMs: number;
  /** How long a viewer following the video live had it on the overlay. */
  shownMs: number;
  /** The reference utterance it was attributed to. */
  utteranceId: string | null;
}

/** What became of one stretch of speech with a known transcript. */
export interface UtteranceScore {
  id: string;
  reference: string;
  startMs: number;
  endMs: number;
  /** Share of the speech that reached the recognizer at all (VAD/chunker loss). */
  capturedFraction: number;
  /** Number of chunks the speech was cut into. */
  chunkCount: number;
  /**
   * How far into the speech its first chunk began — the start of the first
   * word, lost before the VAD fired. Null when no chunk covers it at all.
   */
  onsetLossMs: number | null;
  /** Text of the cues attributed to this utterance, in order. */
  recognized: string;
  /** Character error rate of `recognized` against the reference. */
  cer: number;
  /** The worst cue lag — how stale its oldest words were on arrival. */
  maxLagMs: number | null;
  /** Share of the recognized characters that made it onto the overlay. */
  shownFraction: number;
}

export interface ReplayScore {
  utterances: UtteranceScore[];
  cues: CueScore[];
  capturedFraction: number;
  cer: number;
  maxLagMs: number | null;
  shownFraction: number;
}

/**
 * Score a replay against the recording's ground truth, stage by stage, so a
 * missing or late subtitle can be pinned on the stage that lost it: speech
 * that never reached the recognizer (capture), text that came back wrong
 * (recognition), cues committed long after the words were spoken (lag), and
 * cues the overlay never got to display (shown).
 */
export function scoreReplay(
  trace: ReplayTrace,
  references: ReferenceUtterance[],
  options: ScoreOptions = {}
): ReplayScore {
  const lingerMs = options.lingerMs ?? 250;
  const minShownMs = options.minShownMs ?? 500;

  const shown = shownDurations(trace.cues, lingerMs);
  const cues: CueScore[] = trace.cues.map((cue) => ({
    text: cue.text,
    translation: cue.translation?.trim() || undefined,
    startMs: cue.startMs,
    endMs: cue.endMs,
    committedMs: cue.committedMs,
    lagMs: cue.committedMs - cue.startMs,
    shownMs: shown.get(cue.id) ?? 0,
    utteranceId: nearest(references, cue.startMs)?.id ?? null
  }));
  const chars = (cue: CueScore) => normalizeForScoring(cue.text).length;
  const shownShare = (subset: CueScore[]) => {
    const total = subset.reduce((sum, cue) => sum + chars(cue), 0);
    const visible = subset
      .filter((cue) => cue.shownMs >= minShownMs)
      .reduce((sum, cue) => sum + chars(cue), 0);
    return total === 0 ? 0 : visible / total;
  };
  const worstLag = (subset: CueScore[]) =>
    subset.length === 0 ? null : Math.max(...subset.map((cue) => cue.lagMs));

  const spans = trace.utterances.map((u) => [u.startMs, u.endMs] as const);
  let capturedMs = 0;
  const utterances = references.map((reference): UtteranceScore => {
    const own = cues.filter((cue) => cue.utteranceId === reference.id);
    const overlapping = spans.filter(
      ([start, end]) => end > reference.startMs && start < reference.endMs
    );
    const covered = coveredMs(overlapping, reference.startMs, reference.endMs);
    capturedMs += covered;
    const recognized = own.map((cue) => cue.text).join(' ');
    return {
      id: reference.id,
      reference: reference.text,
      startMs: reference.startMs,
      endMs: reference.endMs,
      capturedFraction: covered / (reference.endMs - reference.startMs),
      chunkCount: overlapping.length,
      onsetLossMs:
        overlapping.length === 0
          ? null
          : Math.max(0, Math.min(...overlapping.map(([start]) => start)) - reference.startMs),
      recognized,
      cer: charErrorRate(reference.text, recognized),
      maxLagMs: worstLag(own),
      shownFraction: shownShare(own)
    };
  });

  const spokenMs = references.reduce((sum, ref) => sum + (ref.endMs - ref.startMs), 0);
  return {
    utterances,
    cues,
    capturedFraction: spokenMs === 0 ? 0 : capturedMs / spokenMs,
    cer: charErrorRate(
      references.map((ref) => ref.text).join(' '),
      cues.map((cue) => cue.text).join(' ')
    ),
    maxLagMs: worstLag(cues),
    shownFraction: shownShare(cues)
  };
}

/** The reference a time falls in, or else the one closest to it. */
function nearest(references: ReferenceUtterance[], timeMs: number): ReferenceUtterance | null {
  let best: ReferenceUtterance | null = null;
  let bestDistance = Number.POSITIVE_INFINITY;
  for (const reference of references) {
    const distance = Math.max(reference.startMs - timeMs, timeMs - reference.endMs, 0);
    if (distance < bestDistance) {
      best = reference;
      bestDistance = distance;
    }
  }
  return best;
}

/** Length of `[fromMs, toMs]` covered by the union of the spans. */
function coveredMs(
  spans: ReadonlyArray<readonly [number, number]>,
  fromMs: number,
  toMs: number
): number {
  let covered = 0;
  let cursor = fromMs;
  for (const [start, end] of [...spans].sort((a, b) => a[0] - b[0])) {
    const from = Math.max(start, cursor);
    const to = Math.min(end, toMs);
    if (to > from) {
      covered += to - from;
      cursor = to;
    }
  }
  return covered;
}

/**
 * How long each cue is on the overlay for a viewer watching live: from the
 * moment it is committed (never earlier — it does not exist yet) for as long
 * as the app's own selection picks it. Exact: the winner can only change
 * where some cue becomes or stops being a candidate, so each interval between
 * those instants is decided by one lookup at its midpoint.
 */
function shownDurations(cues: ReplayCue[], lingerMs: number): Map<string, number> {
  const windows = cues.map((cue) => ({
    cue,
    fromMs: Math.max(cue.startMs - lingerMs, cue.committedMs),
    toMs: cue.endMs + lingerMs
  }));
  const instants = [...new Set(windows.flatMap((w) => [w.fromMs, w.toMs]))].sort((a, b) => a - b);

  const shown = new Map<string, number>();
  for (let i = 0; i + 1 < instants.length; i++) {
    const midMs = (instants[i] + instants[i + 1]) / 2;
    const committed = cues.filter((cue) => cue.committedMs <= midMs);
    const active = selectActiveCue(committed, midMs, lingerMs);
    if (active) shown.set(active.id, (shown.get(active.id) ?? 0) + instants[i + 1] - instants[i]);
  }
  return shown;
}

const seconds = (ms: number, digits = 2) => `${(ms / 1000).toFixed(digits)}s`;
const span = (startMs: number, endMs: number) => `${(startMs / 1000).toFixed(2)}–${seconds(endMs)}`;
const percent = (fraction: number) => `${Math.round(fraction * 100)}%`;
const oneLine = (text: string) => text.replace(/\s+/g, ' ').trim();
/** Keep runaway output (a repetition loop) from flooding the report. */
const clip = (text: string, max = 160) =>
  text.length > max ? `${text.slice(0, max)}… (${text.length} chars)` : text;

function table(header: string[], rows: string[][]): string {
  // Every column but the last is ASCII, so padding by length lines them up;
  // the last holds the transcript (double-width Hangul) and is left ragged.
  const widths = header.map((title, column) =>
    Math.max(title.length, ...rows.map((row) => row[column].length))
  );
  const line = (cells: string[]) =>
    cells
      .map((cell, column) => (column === cells.length - 1 ? cell : cell.padEnd(widths[column])))
      .join('  ')
      .trimEnd();
  return [line(header), ...rows.map(line)].join('\n');
}

/** A plain-text report of a replay: the summary, then every utterance, chunk and cue. */
export function formatReport(title: string, trace: ReplayTrace, score: ReplayScore): string {
  // Without reference utterances there is nothing to score capture or text against.
  const scored = score.utterances.length > 0;
  const inferenceMs = trace.utterances.reduce((sum, u) => sum + u.wallMs, 0);
  const summary = [
    `recording ${seconds(trace.durationMs, 1)}`,
    `${trace.utterances.length} chunks to the recognizer`,
    `${trace.cues.length} cues`,
    ...(scored
      ? [`captured ${percent(score.capturedFraction)}`, `CER ${score.cer.toFixed(2)}`]
      : []),
    `shown ${percent(score.shownFraction)}`,
    `max lag ${score.maxLagMs === null ? '–' : seconds(score.maxLagMs, 1)}`,
    `inference ${seconds(inferenceMs, 1)} wall-clock`
  ].join(' · ');

  const utterances = table(
    [
      'utterance',
      'speech',
      'captured',
      'onset cut',
      'chunks',
      'CER',
      'max lag',
      'shown',
      'recognized'
    ],
    score.utterances.flatMap((u) => [
      [
        u.id,
        span(u.startMs, u.endMs),
        percent(u.capturedFraction),
        u.onsetLossMs === null ? '–' : seconds(u.onsetLossMs),
        String(u.chunkCount),
        u.cer.toFixed(2),
        u.maxLagMs === null ? '–' : seconds(u.maxLagMs, 1),
        percent(u.shownFraction),
        clip(oneLine(u.recognized)) || '(nothing)'
      ],
      ['', '', '', '', '', '', '', '', `  said: ${oneLine(u.reference)}`]
    ])
  );

  const chunks = table(
    ['chunk', 'emitted', 'done', 'recognizer output'],
    trace.utterances.map((u) => [
      span(u.startMs, u.endMs),
      seconds(u.emittedMs),
      seconds(u.completedMs),
      u.error ? `!! ${u.error}` : clip(oneLine(u.text)) || '(empty)'
    ])
  );

  const cues = table(
    ['cue', 'committed', 'lag', 'shown', 'text'],
    score.cues.map((cue) => [
      span(cue.startMs, cue.endMs),
      seconds(cue.committedMs),
      seconds(cue.lagMs, 1),
      seconds(cue.shownMs, 1),
      clip(oneLine(cue.translation ? `${cue.translation} ⟵ ${cue.text}` : cue.text), 320)
    ])
  );

  return [
    `== ${title} ==`,
    summary,
    ...(trace.error ? [`pipeline error: ${trace.error}`] : []),
    ...(trace.notice ? [`pipeline notice: ${trace.notice}`] : []),
    '',
    ...(scored ? [utterances, ''] : []),
    chunks,
    '',
    cues,
    ''
  ].join('\n');
}
