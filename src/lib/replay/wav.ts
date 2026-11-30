/** Decoded WAV audio: one Float32Array of samples in [-1, 1] per channel. */
export interface WavAudio {
  sampleRate: number;
  channels: Float32Array[];
}

const FORMAT_PCM = 1;
const FORMAT_FLOAT = 3;
const FORMAT_EXTENSIBLE = 0xfffe;

/**
 * Decode a RIFF/WAVE file — integer PCM (8/16/24/32-bit) or IEEE float
 * (32/64-bit), any channel count and sample rate. Recordings are replayed
 * through the pipeline from disk, so this is a plain parser instead of the
 * browser's `decodeAudioData` (which also resamples behind our back).
 */
export function decodeWav(bytes: Uint8Array): WavAudio {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const tag = (offset: number) => String.fromCharCode(...bytes.subarray(offset, offset + 4));
  if (bytes.length < 12 || tag(0) !== 'RIFF' || tag(8) !== 'WAVE') {
    throw new Error('Not a WAV file (missing RIFF/WAVE header).');
  }

  let format: { encoding: number; channels: number; sampleRate: number; bits: number } | null =
    null;
  for (let offset = 12; offset + 8 <= bytes.length;) {
    const id = tag(offset);
    const size = view.getUint32(offset + 4, true);
    const body = offset + 8;

    if (id === 'fmt ') {
      let encoding = view.getUint16(body, true);
      // WAVE_FORMAT_EXTENSIBLE wraps the real encoding in a SubFormat GUID.
      if (encoding === FORMAT_EXTENSIBLE && size >= 26) encoding = view.getUint16(body + 24, true);
      format = {
        encoding,
        channels: view.getUint16(body + 2, true),
        sampleRate: view.getUint32(body + 4, true),
        bits: view.getUint16(body + 14, true)
      };
    } else if (id === 'data') {
      if (!format) throw new Error('Malformed WAV file: data chunk before fmt chunk.');
      // Streamed files may leave the size open-ended; read what is there.
      const available = Math.min(size, bytes.length - body);
      return {
        sampleRate: format.sampleRate,
        channels: readSamples(view, body, available, format)
      };
    }
    offset = body + size + (size % 2); // chunks are padded to even sizes
  }
  throw new Error('Malformed WAV file: no data chunk.');
}

function readSamples(
  view: DataView,
  start: number,
  byteLength: number,
  format: { encoding: number; channels: number; bits: number }
): Float32Array[] {
  const read = sampleReader(view, format.encoding, format.bits);
  const bytesPerSample = format.bits / 8;
  const frames = Math.floor(byteLength / (bytesPerSample * format.channels));
  const channels = Array.from({ length: format.channels }, () => new Float32Array(frames));
  let offset = start;
  for (let frame = 0; frame < frames; frame++) {
    for (let channel = 0; channel < format.channels; channel++) {
      channels[channel][frame] = read(offset);
      offset += bytesPerSample;
    }
  }
  return channels;
}

function sampleReader(view: DataView, encoding: number, bits: number): (offset: number) => number {
  if (encoding === FORMAT_FLOAT && bits === 32) return (offset) => view.getFloat32(offset, true);
  if (encoding === FORMAT_FLOAT && bits === 64) return (offset) => view.getFloat64(offset, true);
  if (encoding === FORMAT_PCM) {
    switch (bits) {
      case 8: // the one unsigned PCM width
        return (offset) => (view.getUint8(offset) - 128) / 128;
      case 16:
        return (offset) => view.getInt16(offset, true) / 32_768;
      case 24:
        return (offset) =>
          ((view.getInt8(offset + 2) << 16) | view.getUint16(offset, true)) / 8_388_608;
      case 32:
        return (offset) => view.getInt32(offset, true) / 2_147_483_648;
    }
  }
  throw new Error(
    `Unsupported WAV encoding (format ${encoding}, ${bits}-bit) — convert the recording with ` +
      '`ffmpeg -i <input> -ac 1 -ar 16000 -c:a pcm_s16le <output>.wav`.'
  );
}

/** Encode mono audio as a 16-bit PCM WAV file (for listening to what a stage heard). */
export function encodeWav(samples: Float32Array, sampleRate: number): Uint8Array {
  const out = new Uint8Array(44 + samples.length * 2);
  const view = new DataView(out.buffer);
  const ascii = (offset: number, text: string) =>
    [...text].forEach((char, i) => (out[offset + i] = char.charCodeAt(0)));

  ascii(0, 'RIFF');
  view.setUint32(4, 36 + samples.length * 2, true);
  ascii(8, 'WAVE');
  ascii(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, FORMAT_PCM, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  ascii(36, 'data');
  view.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, Math.round(clamped * 32_767), true);
  }
  return out;
}
