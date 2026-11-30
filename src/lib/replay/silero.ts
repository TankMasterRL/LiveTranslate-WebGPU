import { SileroVad, type SileroSession, type SileroVadOptions } from '../audio/silero-vad';
import type { Vad } from '../audio/vad';

/**
 * A SileroVad for replays, plus the `settle` hook replayRecording needs.
 * SileroVad answers each frame with the previous frame's verdict while the
 * model runs in the background — fine at 32ms per frame, but a replay feeds
 * frames back to back, so it must wait for each inference to land or every
 * verdict would arrive many frames late.
 */
export function createSettlingSileroVad(
  session: SileroSession,
  options?: SileroVadOptions
): { vad: Vad; settle: () => Promise<void> } {
  let running = 0;
  const tracked: SileroSession = {
    async run(frame, state) {
      running++;
      try {
        return await session.run(frame, state);
      } finally {
        running--;
      }
    }
  };
  return {
    vad: new SileroVad(tracked, options),
    // Checked a macrotask later, so SileroVad's own continuation (which
    // applies the verdict) has run by the time this resolves.
    settle: async () => {
      while (running > 0) await new Promise((resolve) => setImmediate(resolve));
    }
  };
}
