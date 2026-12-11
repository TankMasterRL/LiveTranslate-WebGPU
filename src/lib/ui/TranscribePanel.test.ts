import { fireEvent, render, screen } from '@testing-library/svelte';
import { describe, expect, it, vi } from 'vitest';
import { NEMOTRON_CHUNK_SETTINGS } from '../asr/nemotron/chunk-size';
import { WEBGPU_COMPAT_NOTICE, type BrowserCompat } from '../compat';
import type { TranscriptionPipeline } from '../pipeline.svelte';
import TranscribePanel from './TranscribePanel.svelte';

const SUPPORTED_COMPAT: BrowserCompat = {
  tabCapture: { supported: true, notice: null },
  jspi: { supported: true, notice: null },
  youtubeEmbed: { supported: true, notice: null }
};

const baseProps = {
  pipeline: null,
  webgpu: { supported: true },
  compat: SUPPORTED_COMPAT,
  captureKind: 'tab' as const,
  vadEngine: 'energy' as const,
  asrEngine: 'whisper' as const,
  asrLanguage: 'auto',
  asrChunkMs: 'auto' as const,
  asrCohereMode: 'verbatim' as const,
  onStart: () => {},
  onStop: () => {}
};

describe('TranscribePanel', () => {
  it('offers energy and Silero voice-detection engines', () => {
    render(TranscribePanel, { props: { ...baseProps } });
    const select = screen.getByLabelText(/voice detection/i);
    const options = Array.from(select.querySelectorAll('option')).map((o) => o.value);
    expect(options).toEqual(['energy', 'silero']);
  });

  it('offers Whisper, Nemotron and both exports of Cohere Transcribe', () => {
    render(TranscribePanel, { props: { ...baseProps } });
    const select = screen.getByLabelText(/recognition model/i);
    const options = Array.from(select.querySelectorAll('option')).map((o) => o.value);
    expect(options).toEqual(['whisper', 'nemotron', 'cohere', 'cohere-webgpu']);
  });

  it("offers Cohere's WebGPU export only where WebGPU works", () => {
    const option = () =>
      screen.getByRole('option', { name: /cohere.*webgpu/i }) as HTMLOptionElement;
    const { unmount } = render(TranscribePanel, { props: { ...baseProps } });
    expect(option().disabled).toBe(false);
    unmount();

    render(TranscribePanel, {
      props: { ...baseProps, webgpu: { supported: false, reason: 'no adapter' } }
    });
    expect(option().disabled).toBe(true);
    // The other export still runs on the WASM fallback.
    const other = screen.getByRole('option', { name: /^cohere transcribe 2 nano \(/i });
    expect((other as HTMLOptionElement).disabled).toBe(false);
  });

  it('leaves the WebGPU export enabled until WebGPU detection has run', () => {
    render(TranscribePanel, { props: { ...baseProps, webgpu: null } });
    const option = screen.getByRole('option', { name: /cohere.*webgpu/i }) as HTMLOptionElement;
    expect(option.disabled).toBe(false);
  });

  it('says what sets the WebGPU export apart while it is chosen', () => {
    render(TranscribePanel, { props: { ...baseProps, asrEngine: 'cohere-webgpu' as const } });
    expect(screen.getByText(/runs only on webgpu/i)).toBeInTheDocument();
  });

  it.each(['whisper', 'nemotron', 'cohere', 'cohere-webgpu'] as const)(
    'offers the spoken-language select for %s, auto-detect first',
    (asrEngine) => {
      render(TranscribePanel, { props: { ...baseProps, asrEngine } });
      const select = screen.getByLabelText(/spoken language/i);
      const options = Array.from(select.querySelectorAll('option')).map((o) => o.value);
      expect(options[0]).toBe('auto');
      expect(options).toContain('ko-KR');
      expect(options.length).toBeGreaterThan(30);
    }
  );

  it("offers Greek, one of Cohere Transcribe's languages", () => {
    render(TranscribePanel, { props: { ...baseProps } });
    expect(screen.getByRole('option', { name: /greek/i })).toBeInTheDocument();
  });

  it.each(['cohere', 'cohere-webgpu'] as const)(
    'disables the spoken languages Cohere Transcribe has no token for while %s is active',
    (asrEngine) => {
      render(TranscribePanel, { props: { ...baseProps, asrEngine } });
      const option = (name: RegExp) => screen.getByRole('option', { name }) as HTMLOptionElement;
      expect(option(/^korean/i).disabled).toBe(false);
      expect(option(/^greek/i).disabled).toBe(false);
      expect(option(/auto-detect/i).disabled).toBe(false);
      expect(option(/^turkish/i).disabled).toBe(true);
      expect(option(/^hindi/i).disabled).toBe(true);
    }
  );

  it('leaves every spoken language enabled for the other engines', () => {
    render(TranscribePanel, { props: { ...baseProps } });
    const select = screen.getByLabelText(/spoken language/i);
    const disabled = Array.from(select.querySelectorAll('option')).filter((o) => o.disabled);
    expect(disabled).toEqual([]);
  });

  it('says Cohere will detect the language when the chosen one is not among its 14', () => {
    render(TranscribePanel, {
      props: { ...baseProps, asrEngine: 'cohere' as const, asrLanguage: 'tr-TR' }
    });
    expect(screen.getByText(/cohere transcribe does not know turkish/i)).toBeInTheDocument();
  });

  it('offers the transcript style only for Cohere, verbatim first', () => {
    const { unmount } = render(TranscribePanel, { props: { ...baseProps } });
    expect(screen.queryByLabelText(/transcript style/i)).toBeNull();
    unmount();

    for (const asrEngine of ['cohere', 'cohere-webgpu'] as const) {
      const { unmount } = render(TranscribePanel, { props: { ...baseProps, asrEngine } });
      const select = screen.getByLabelText(/transcript style/i);
      const options = Array.from(select.querySelectorAll('option')).map((o) => o.value);
      expect(options).toEqual(['verbatim', 'clean']);
      unmount();
    }
  });

  it('locks the transcript style while a session is running', () => {
    const pipeline = { status: 'listening', level: 0, progress: 0 };
    render(TranscribePanel, {
      props: {
        ...baseProps,
        asrEngine: 'cohere' as const,
        pipeline: pipeline as unknown as TranscriptionPipeline
      }
    });
    expect(screen.getByLabelText(/transcript style/i)).toBeDisabled();
  });

  it('warns that Cohere falls behind live speech on the WASM fallback', () => {
    render(TranscribePanel, {
      props: {
        ...baseProps,
        asrEngine: 'cohere' as const,
        webgpu: { supported: false, reason: 'no adapter' }
      }
    });
    expect(screen.getByText(/slower than real time/i)).toBeInTheDocument();
  });

  it('hides the streaming-chunk select while Whisper is active', () => {
    render(TranscribePanel, { props: { ...baseProps } });
    expect(screen.queryByLabelText(/streaming chunk/i)).toBeNull();
  });

  it('offers auto plus every Nemotron chunk size, auto first', () => {
    render(TranscribePanel, { props: { ...baseProps, asrEngine: 'nemotron' as const } });
    const select = screen.getByLabelText(/streaming chunk/i);
    const options = Array.from(select.querySelectorAll('option')).map((o) => o.value);
    expect(options).toEqual([...NEMOTRON_CHUNK_SETTINGS]);
    expect(screen.getByRole('option', { name: /560 ms \(default\)/i })).toBeInTheDocument();
  });

  it('locks the streaming-chunk select while a session is running', () => {
    // The size is baked into the worker at load, so it can only change
    // between sessions (the same rule as the engine and language selects).
    const pipeline = { status: 'listening', level: 0, progress: 0 };
    render(TranscribePanel, {
      props: {
        ...baseProps,
        asrEngine: 'nemotron' as const,
        pipeline: pipeline as unknown as TranscriptionPipeline
      }
    });
    expect(screen.getByLabelText(/streaming chunk/i)).toBeDisabled();
  });

  it('starts transcription from the start button', async () => {
    const onStart = vi.fn();
    render(TranscribePanel, { props: { ...baseProps, onStart } });
    await fireEvent.click(screen.getByRole('button', { name: /start transcription/i }));
    expect(onStart).toHaveBeenCalledOnce();
  });

  it('offers current-tab, other-tab, and microphone audio sources', () => {
    render(TranscribePanel, { props: { ...baseProps } });
    const select = screen.getByLabelText(/audio source/i);
    const options = Array.from(select.querySelectorAll('option')).map((o) => o.value);
    expect(options).toEqual(['current-tab', 'tab', 'microphone']);
  });

  it('leaves every option enabled and shows no compat notice when all is supported', () => {
    render(TranscribePanel, { props: { ...baseProps } });
    const currentTab = screen.getByRole('option', { name: /this tab/i }) as HTMLOptionElement;
    const tab = screen.getByRole('option', { name: /another tab/i }) as HTMLOptionElement;
    const nemotron = screen.getByRole('option', { name: /nemotron/i }) as HTMLOptionElement;
    expect(currentTab.disabled).toBe(false);
    expect(tab.disabled).toBe(false);
    expect(nemotron.disabled).toBe(false);
    expect(screen.queryByText(WEBGPU_COMPAT_NOTICE)).toBeNull();
  });

  it('disables both tab-capture options and shows the notice when getDisplayMedia is missing', () => {
    const compat: BrowserCompat = {
      ...SUPPORTED_COMPAT,
      tabCapture: { supported: false, notice: 'no tab capture in this browser' }
    };
    render(TranscribePanel, {
      props: { ...baseProps, compat, captureKind: 'microphone' as const }
    });
    const currentTab = screen.getByRole('option', { name: /this tab/i }) as HTMLOptionElement;
    const tab = screen.getByRole('option', { name: /another tab/i }) as HTMLOptionElement;
    expect(currentTab.disabled).toBe(true);
    expect(tab.disabled).toBe(true);
    expect(screen.getByText('no tab capture in this browser')).toBeInTheDocument();
  });

  it('disables the Nemotron option with a notice when WebGPU is active without JSPI', () => {
    const compat: BrowserCompat = {
      ...SUPPORTED_COMPAT,
      jspi: { supported: false, notice: 'no JSPI' }
    };
    render(TranscribePanel, { props: { ...baseProps, compat, webgpu: { supported: true } } });
    const nemotron = screen.getByRole('option', { name: /nemotron/i }) as HTMLOptionElement;
    expect(nemotron.disabled).toBe(true);
    expect(screen.getByText(/promise integration/i)).toBeInTheDocument();
  });

  it('keeps Nemotron available on the WASM fallback without JSPI', () => {
    const compat: BrowserCompat = {
      ...SUPPORTED_COMPAT,
      jspi: { supported: false, notice: 'no JSPI' }
    };
    render(TranscribePanel, {
      props: { ...baseProps, compat, webgpu: { supported: false, reason: 'no adapter' } }
    });
    const nemotron = screen.getByRole('option', { name: /nemotron/i }) as HTMLOptionElement;
    expect(nemotron.disabled).toBe(false);
    expect(screen.queryByText(/promise integration/i)).toBeNull();
  });

  it('shows WebGPU version guidance when WebGPU is unavailable', () => {
    render(TranscribePanel, {
      props: { ...baseProps, webgpu: { supported: false, reason: 'no adapter' } }
    });
    expect(screen.getByText(WEBGPU_COMPAT_NOTICE)).toBeInTheDocument();
  });

  it('shows the cross-origin-isolation notice when the embed would be blocked', () => {
    const compat: BrowserCompat = {
      ...SUPPORTED_COMPAT,
      youtubeEmbed: { supported: false, notice: 'cross-origin isolated — embed blocked' }
    };
    render(TranscribePanel, { props: { ...baseProps, compat } });
    expect(screen.getByText('cross-origin isolated — embed blocked')).toBeInTheDocument();
  });
});
