import { describe, expect, it } from 'vitest';
import type { ReferenceUtterance } from './recording';
import type { ReplayCue, ReplayTrace, ReplayUtterance } from './replay';
import { formatReport, scoreReplay } from './score';

const reference = (
  id: string,
  startMs: number,
  endMs: number,
  text: string
): ReferenceUtterance => ({
  id,
  text,
  startMs,
  endMs
});

function utterance(startMs: number, endMs: number, text = ''): ReplayUtterance {
  return {
    startMs,
    endMs,
    emittedMs: endMs,
    startedMs: endMs,
    completedMs: endMs,
    wallMs: 0,
    text,
    segments: [],
    notice: null,
    error: null,
    audio: new Float32Array(0)
  };
}

let cueId = 0;
function cue(text: string, startMs: number, endMs: number, committedMs: number): ReplayCue {
  return { id: `cue-${cueId++}`, text, startMs, endMs, committedMs, partial: false };
}

function trace(utterances: ReplayUtterance[], cues: ReplayCue[]): ReplayTrace {
  const endedMs = Math.max(0, ...cues.map((c) => c.endMs), ...utterances.map((u) => u.endMs));
  return { durationMs: endedMs, endedMs, utterances, cues, error: null, notice: null };
}

describe('scoreReplay', () => {
  it('measures how much of each utterance reached the recognizer, and in how many pieces', () => {
    const refs = [reference('a', 1000, 3000, '가나다라')];
    // 1500–2000 and 2500–3500 cover half of the speech; 0–500 is elsewhere.
    const replay = trace([utterance(0, 500), utterance(1500, 2000), utterance(2500, 3500)], []);

    const [score] = scoreReplay(replay, refs).utterances;

    expect(score.capturedFraction).toBeCloseTo(0.5);
    expect(score.chunkCount).toBe(2);
  });

  it('does not count overlapping chunks twice', () => {
    const refs = [reference('a', 1000, 3000, '가나다라')];
    const replay = trace([utterance(1000, 2500), utterance(2000, 3000)], []);

    expect(scoreReplay(replay, refs).utterances[0].capturedFraction).toBeCloseTo(1);
  });

  it('measures how much of an utterance was cut off before the first chunk began', () => {
    const refs = [
      reference('late', 1000, 3000, '가나다라'),
      reference('early', 5000, 7000, '마바사아'),
      reference('lost', 9000, 9500, '자차')
    ];
    // The first chunk opens 120ms into `late`, but 300ms ahead of `early`.
    const replay = trace([utterance(1120, 2000), utterance(2400, 3100), utterance(4700, 7100)], []);

    const [late, early, lost] = scoreReplay(replay, refs).utterances;

    expect(late.onsetLossMs).toBe(120);
    expect(early.onsetLossMs).toBe(0);
    expect(lost.onsetLossMs).toBeNull();
  });

  it('attributes each cue to the utterance it starts in and scores the joined text', () => {
    const refs = [reference('a', 1000, 3000, '가나다라'), reference('b', 5000, 7000, '마바사아')];
    const replay = trace(
      [],
      [
        cue('가나', 1000, 2000, 3100),
        cue('다라', 2000, 4900, 3100),
        cue('마바사자', 5100, 9000, 7200)
      ]
    );

    const [a, b] = scoreReplay(replay, refs).utterances;

    expect(a.recognized).toBe('가나 다라');
    expect(a.cer).toBe(0);
    expect(b.recognized).toBe('마바사자');
    expect(b.cer).toBeCloseTo(1 / 4);
  });

  it('charges text recognized in a silence to the nearest utterance', () => {
    const refs = [reference('a', 1000, 3000, '가나다라'), reference('b', 9000, 9500, '마바')];
    // A hallucinated line 400ms after `a` ended, far from `b`.
    const replay = trace([], [cue('가나다라', 1000, 3000, 3100), cue('뉴스', 3400, 5000, 3900)]);

    const [a, b] = scoreReplay(replay, refs).utterances;

    expect(a.recognized).toBe('가나다라 뉴스');
    expect(a.cer).toBeCloseTo(2 / 4);
    expect(b.recognized).toBe('');
  });

  it('scores an utterance nothing was recognized for as fully lost', () => {
    const refs = [reference('a', 1000, 3000, '가나다라')];

    const [score] = scoreReplay(trace([], []), refs).utterances;

    expect(score).toMatchObject({
      capturedFraction: 0,
      chunkCount: 0,
      onsetLossMs: null,
      recognized: '',
      cer: 1,
      maxLagMs: null,
      shownFraction: 0
    });
  });

  it('reports lag as the age of the oldest words when their cue is committed', () => {
    const refs = [reference('a', 1000, 21_000, '가나다라마바')];
    // One 20s chunk, recognized 2s after it closed: its first words are 22s old.
    const replay = trace(
      [],
      [
        cue('가나', 1000, 8000, 23_000),
        cue('다라', 8000, 15_000, 23_000),
        cue('마바', 15_000, 26_000, 23_000)
      ]
    );

    const score = scoreReplay(replay, refs);

    expect(score.utterances[0].maxLagMs).toBe(22_000);
    expect(score.cues.map((c) => c.lagMs)).toEqual([22_000, 15_000, 8000]);
    expect(score.maxLagMs).toBe(22_000);
  });

  it('counts a cue as shown only if the overlay displays it after it is committed', () => {
    const refs = [reference('a', 1000, 21_000, '가나다라마바')];
    // The first two cues are committed after their span already ended, so a
    // viewer following along never sees them; the last stays up to be read.
    const replay = trace(
      [],
      [
        cue('가나', 1000, 8000, 23_000),
        cue('다라', 8000, 15_000, 23_000),
        cue('마바', 15_000, 26_000, 23_000)
      ]
    );

    const score = scoreReplay(replay, refs);

    expect(score.cues.map((c) => c.shownMs)).toEqual([0, 0, 3250]); // 23s → 26s + 250ms linger
    expect(score.utterances[0].shownFraction).toBeCloseTo(2 / 6);
    expect(score.shownFraction).toBeCloseTo(2 / 6);
  });

  it('gives overlapping cues to the most recently started one, like the overlay', () => {
    const refs = [reference('a', 0, 4000, '가나다라')];
    // `나중` starts later and takes over while both are active.
    const replay = trace([], [cue('먼저', 0, 6000, 2000), cue('나중', 2500, 6000, 3000)]);

    const score = scoreReplay(replay, refs, { lingerMs: 0 });

    expect(score.cues[0].shownMs).toBeCloseTo(1000, -2); // 2000 → 3000
    expect(score.cues[1].shownMs).toBeCloseTo(3000, -2); // 3000 → 6000
  });

  it('does not count a cue that only flashes by as shown', () => {
    const refs = [reference('a', 0, 4000, '가나다라')];
    const replay = trace([], [cue('가나', 0, 2200, 2000), cue('다라', 2000, 6000, 2200)]);

    const score = scoreReplay(replay, refs, { lingerMs: 0, minShownMs: 500 });

    expect(score.cues[0].shownMs).toBeCloseTo(200, -2);
    expect(score.utterances[0].shownFraction).toBeCloseTo(0.5);
  });

  it('summarizes the whole recording', () => {
    const refs = [reference('a', 1000, 3000, '가나다라'), reference('b', 5000, 7000, '마바사아')];
    const replay = trace(
      [utterance(1000, 3000), utterance(6000, 7000)],
      [cue('가나다라', 1000, 5000, 3100), cue('사아', 6000, 9000, 7100)]
    );

    const score = scoreReplay(replay, refs);

    expect(score.capturedFraction).toBeCloseTo(3000 / 4000);
    expect(score.cer).toBeCloseTo(2 / 8);
    expect(score.maxLagMs).toBe(2100);
  });
});

describe('formatReport', () => {
  it('shows what a translated cue displayed, next to what was heard', () => {
    const translated = {
      ...cue('교회들이 있습니다.', 1100, 5050, 3200),
      translation: 'There are churches.'
    };
    const replay = trace([utterance(1100, 3200)], [translated]);

    const report = formatReport('translated', replay, scoreReplay(replay, []));

    expect(report).toContain('There are churches. ⟵ 교회들이 있습니다.');
  });

  it('leaves out the reference-based figures when there is no transcript to score against', () => {
    const replay = trace([utterance(1100, 3200, ' 뭔가')], [cue('뭔가', 1100, 5050, 3200)]);

    const report = formatReport('my recording', replay, scoreReplay(replay, []));

    expect(report).not.toMatch(/CER|captured|said:/);
    expect(report).toMatch(/1 cues · shown 100% · max lag 2\.1s/);
    expect(report).toMatch(/1\.10–5\.05s\s+3\.20s\s+2\.1s\s+2\.1s\s+뭔가/);
  });

  it('lays out utterances, chunks and cues for reading in a terminal', () => {
    const refs = [reference('greeting', 1000, 3000, '안녕하세요')];
    const replay = trace(
      [utterance(1100, 3200, ' 안녕하세요')],
      [cue('안녕하세요', 1100, 5050, 3200)]
    );

    const report = formatReport('Korean / energy VAD', replay, scoreReplay(replay, refs));

    expect(report).toContain('Korean / energy VAD');
    expect(report).toMatch(
      /greeting\s+1\.00–3\.00s\s+95%\s+0\.10s\s+1\s+0\.00\s+2\.1s\s+100%\s+안녕하세요/
    );
    expect(report).toMatch(/1\.10–3\.20s\s+3\.20s\s+3\.20s\s+안녕하세요/);
    expect(report).toMatch(/1\.10–5\.05s\s+3\.20s\s+2\.1s\s+2\.1s\s+안녕하세요/);
  });
});
