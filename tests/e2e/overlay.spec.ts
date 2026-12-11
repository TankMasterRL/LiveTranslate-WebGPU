import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { expect, test, type Route } from '@playwright/test';
import { WHISPER_MODEL } from '../../src/lib/asr/factory';
import { sileroModelUrl } from '../../src/lib/audio/silero-model';
import { YT_STUB } from './yt-stub.js';

test.beforeEach(async ({ page }) => {
  await page.route('**/iframe_api', (route) =>
    route.fulfill({ contentType: 'text/javascript', body: YT_STUB })
  );
});

test('overlays demo subtitles on top of the loaded player', async ({ page }) => {
  await page.goto('/');

  await page.getByRole('button', { name: /load video/i }).click();

  // The overlay layer mounts over the player once a video is loaded.
  await expect(page.getByTestId('subtitle-overlay')).toBeVisible();

  await page.getByRole('button', { name: /preview subtitle overlay/i }).click();

  const line = page.getByTestId('subtitle-line');
  await expect(line).toBeVisible();
  await expect(line).toContainText('rendered by SvelteKit');

  // The demo cues also populate the transcript history panel.
  await expect(page.getByTestId('transcript-list')).toBeVisible();

  await page.screenshot({ path: 'test-results/overlay.png', fullPage: true });
});

test('persists appearance settings across reloads', async ({ page }) => {
  await page.goto('/');
  await page.getByLabel(/theme/i).selectOption('terminal');
  await page.reload();
  await expect(page.getByLabel(/theme/i)).toHaveValue('terminal');
});

test('translation panel exposes local and api modes', async ({ page }) => {
  await page.goto('/');
  await page.getByRole('button', { name: /load video/i }).click();

  // By role+name: "Recognition model" in the transcribe panel also matches
  // a bare /mode/i label lookup.
  const mode = page.getByRole('combobox', { name: 'Mode', exact: true });
  await expect(mode).toBeVisible();

  await mode.selectOption('local');
  await expect(page.getByLabel(/target language/i)).toBeVisible();
  await expect(page.getByLabel(/source language/i)).toBeVisible();

  await mode.selectOption('api');
  await expect(page.getByLabel(/endpoint/i)).toBeVisible();
  await expect(page.getByLabel(/api key/i)).toBeVisible();

  await page.screenshot({ path: 'test-results/translate-panel.png', fullPage: true });
});

test('transcription panel offers whisper, nemotron and cohere recognition models', async ({
  page
}) => {
  await page.goto('/');
  await page.getByRole('button', { name: /load video/i }).click();

  const model = page.getByLabel(/recognition model/i);
  await expect(model).toBeVisible();
  await expect(model).toHaveValue('whisper');
  // Every engine takes the spoken language; auto-detect is the default.
  const language = page.getByLabel(/spoken language/i);
  await expect(language).toHaveValue('auto');
  await language.selectOption('ko-KR');

  await model.selectOption('nemotron');
  await expect(language).toHaveValue('ko-KR');

  // Cohere Transcribe adds its transcript style, verbatim by default.
  const style = page.getByLabel(/transcript style/i);
  await expect(style).toHaveCount(0);
  await model.selectOption('cohere');
  await expect(language).toHaveValue('ko-KR');
  await expect(style).toHaveValue('verbatim');
  // Its WebGPU-only export is a separate option (disabled without WebGPU).
  await expect(model.locator('option[value="cohere-webgpu"]')).toHaveCount(1);
  await style.selectOption('clean');

  // The choices persist like the other capture settings. (The panel only
  // renders once a video is loaded, so load one again after the reload.)
  await page.reload();
  await page.getByRole('button', { name: /load video/i }).click();
  await expect(page.getByLabel(/recognition model/i)).toHaveValue('cohere');
  await expect(page.getByLabel(/spoken language/i)).toHaveValue('ko-KR');
  await expect(page.getByLabel(/transcript style/i)).toHaveValue('clean');
});

test('silero vad loads in the browser without falling back', async ({ page }) => {
  // All model weights download from the Hugging Face hub, which this test
  // environment can't reach. Serve the real Silero bytes from the local fetch
  // cache (`bun run fetch:models` — CI's Dockerfile.test does this at build
  // time) at the exact URL the app requests, and block everything else so the
  // pipeline fails fast *after* the VAD stage. This proves ort-web + the real
  // model load in the built app; skip when the model hasn't been fetched.
  const modelPath = process.env.SILERO_MODEL_PATH ?? '.model-cache/silero_vad_v5.onnx';
  test.skip(
    !existsSync(modelPath),
    `no silero model at ${modelPath} — run \`bun run fetch:models\``
  );
  const model = readFileSync(modelPath);
  await page.route(/huggingface\.co/, (route) =>
    route.request().url() === sileroModelUrl()
      ? route.fulfill({ contentType: 'application/octet-stream', body: model })
      : route.abort()
  );

  await page.goto('/');
  await page.getByRole('button', { name: /load video/i }).click();
  await page.getByLabel(/audio source/i).selectOption('microphone');
  await page.getByLabel(/voice detection/i).selectOption('silero');
  await page.getByRole('button', { name: /start transcription/i }).click();

  // Wait for a terminal state: listening, or the expected Whisper load error.
  await expect(
    page.getByText(/listening — speak/i).or(page.getByRole('alert').filter({ hasText: /./ }))
  ).toBeVisible({ timeout: 60_000 });

  // The one failure that must NOT happen: the Silero ONNX session.
  await expect(page.getByText(/silero vad failed/i)).not.toBeVisible();
});

test('whisper loads on the WASM fallback and starts listening', async ({ page }) => {
  // Headless Chromium has no WebGPU adapter, so this is the fallback path a
  // browser without WebGPU takes: Whisper's q8 weights on onnxruntime-web's
  // WASM backend. Like the Silero test, the hub is unreachable here, so serve
  // the weights from the local fetch cache (`bun run fetch:whisper`; skipped
  // when absent) at the URLs the worker requests, and the onnxruntime-web
  // runtime — which transformers.js loads from a CDN — from node_modules.
  const hub = process.env.HUB_MODEL_DIR ?? '.model-cache/hub';
  test.skip(
    !existsSync(join(hub, WHISPER_MODEL, 'onnx/decoder_model_merged_quantized.onnx')),
    `no whisper weights in ${hub} — run \`bun run fetch:whisper\``
  );
  test.setTimeout(180_000);
  const serve = (route: Route, file: string, contentType: string) =>
    existsSync(file)
      ? route.fulfill({
          body: readFileSync(file),
          contentType,
          headers: { 'access-control-allow-origin': '*' }
        })
      : route.abort();
  await page.route(/huggingface\.co/, (route) => {
    const match = /huggingface\.co\/(.+?)\/resolve\/[^/]+\/(.+)$/.exec(route.request().url());
    return match
      ? serve(route, join(hub, match[1], match[2]), 'application/octet-stream')
      : route.abort();
  });
  await page.route(/cdn\.jsdelivr\.net\/npm\/onnxruntime-web@/, (route) => {
    const file = route.request().url().split('/dist/')[1];
    return serve(
      route,
      join('node_modules/onnxruntime-web/dist', file),
      file.endsWith('.wasm') ? 'application/wasm' : 'text/javascript'
    );
  });

  await page.goto('/');
  await page.getByRole('button', { name: /load video/i }).click();
  await page.getByLabel(/audio source/i).selectOption('microphone');
  await page.getByRole('button', { name: /start transcription/i }).click();

  // A terminal state: listening, or an error — the session-creation failure
  // this guards against surfaced as the latter.
  const listening = page.getByText(/listening — speak/i);
  await expect(listening.or(page.getByRole('alert').filter({ hasText: /./ }))).toBeVisible({
    timeout: 150_000
  });
  await expect(listening).toBeVisible();
});

test('rejects input with no video id', async ({ page }) => {
  await page.goto('/');
  await page.getByRole('textbox').fill('https://example.com/not-a-video');
  await page.getByRole('button', { name: /load video/i }).click();
  await expect(page.getByRole('alert')).toContainText(/video id/i);
});
