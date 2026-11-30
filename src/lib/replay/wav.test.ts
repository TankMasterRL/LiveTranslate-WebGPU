import { describe, expect, it } from 'vitest';
import { decodeWav, encodeWav } from './wav';

/** Build a RIFF/WAVE file from raw chunks (id + payload). */
function riff(...chunks: Array<[string, Uint8Array]>): Uint8Array {
  const body = chunks.reduce((sum, [, data]) => sum + 8 + data.length + (data.length % 2), 0);
  const out = new Uint8Array(12 + body);
  const view = new DataView(out.buffer);
  const ascii = (offset: number, text: string) =>
    [...text].forEach((char, i) => (out[offset + i] = char.charCodeAt(0)));
  ascii(0, 'RIFF');
  view.setUint32(4, 4 + body, true);
  ascii(8, 'WAVE');
  let offset = 12;
  for (const [id, data] of chunks) {
    ascii(offset, id);
    view.setUint32(offset + 4, data.length, true);
    out.set(data, offset + 8);
    offset += 8 + data.length + (data.length % 2);
  }
  return out;
}

function fmt(format: number, channels: number, sampleRate: number, bits: number): Uint8Array {
  const out = new Uint8Array(16);
  const view = new DataView(out.buffer);
  view.setUint16(0, format, true);
  view.setUint16(2, channels, true);
  view.setUint32(4, sampleRate, true);
  view.setUint32(8, (sampleRate * channels * bits) / 8, true);
  view.setUint16(12, (channels * bits) / 8, true);
  view.setUint16(14, bits, true);
  return out;
}

describe('decodeWav', () => {
  it('decodes 16-bit PCM and de-interleaves the channels', () => {
    const data = new Uint8Array(new Int16Array([16384, -16384, 32767, -32768]).buffer);
    const wav = decodeWav(riff(['fmt ', fmt(1, 2, 44_100, 16)], ['data', data]));

    expect(wav.sampleRate).toBe(44_100);
    expect(wav.channels).toHaveLength(2);
    expect([...wav.channels[0]]).toEqual([0.5, 32767 / 32768]);
    expect([...wav.channels[1]]).toEqual([-0.5, -1]);
  });

  it('decodes 32-bit float, the format of the FLEURS clips', () => {
    const data = new Uint8Array(new Float32Array([0.25, -0.75, 1]).buffer);
    const wav = decodeWav(riff(['fmt ', fmt(3, 1, 16_000, 32)], ['data', data]));

    expect(wav.sampleRate).toBe(16_000);
    expect([...wav.channels[0]]).toEqual([0.25, -0.75, 1]);
  });

  it('decodes 24-bit PCM', () => {
    // 0x400000 = half scale, 0xC00000 = minus half scale (little-endian).
    const data = Uint8Array.from([0x00, 0x00, 0x40, 0x00, 0x00, 0xc0]);
    const wav = decodeWav(riff(['fmt ', fmt(1, 1, 48_000, 24)], ['data', data]));

    expect([...wav.channels[0]]).toEqual([0.5, -0.5]);
  });

  it('skips unrelated chunks, including odd-sized ones (padded to even)', () => {
    const data = new Uint8Array(new Int16Array([8192]).buffer);
    const wav = decodeWav(
      riff(['LIST', Uint8Array.from([1, 2, 3])], ['fmt ', fmt(1, 1, 16_000, 16)], ['data', data])
    );

    expect([...wav.channels[0]]).toEqual([0.25]);
  });

  it('reads the real sample format out of a WAVE_FORMAT_EXTENSIBLE header', () => {
    const extensible = new Uint8Array(40);
    extensible.set(fmt(0xfffe, 1, 48_000, 32));
    new DataView(extensible.buffer).setUint16(24, 3, true); // SubFormat: IEEE float
    const data = new Uint8Array(new Float32Array([0.5]).buffer);

    expect([...decodeWav(riff(['fmt ', extensible], ['data', data])).channels[0]]).toEqual([0.5]);
  });

  it('rejects files that are not WAV, or use a codec it cannot read', () => {
    expect(() => decodeWav(new TextEncoder().encode('ID3 not a wav file at all'))).toThrow(
      /not a wav/i
    );
    expect(() =>
      decodeWav(riff(['fmt ', fmt(85, 2, 44_100, 16)], ['data', new Uint8Array(4)]))
    ).toThrow(/unsupported wav encoding/i);
  });
});

describe('encodeWav', () => {
  it('round-trips mono audio through 16-bit PCM', () => {
    const samples = Float32Array.from([0, 0.5, -0.5, 0.25]);
    const wav = decodeWav(encodeWav(samples, 16_000));

    expect(wav.sampleRate).toBe(16_000);
    expect(wav.channels).toHaveLength(1);
    wav.channels[0].forEach((value, i) => expect(value).toBeCloseTo(samples[i], 4));
  });

  it('clamps out-of-range samples instead of wrapping them', () => {
    const [channel] = decodeWav(encodeWav(Float32Array.from([2, -2]), 16_000)).channels;

    expect(channel[0]).toBeCloseTo(1, 4);
    expect(channel[1]).toBeCloseTo(-1, 4);
  });
});
