# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Toolchain

- **Bun is the package manager and script runner only** — Vitest and Playwright remain the test runners. Always `bun run test`, never `bun test` (that invokes Bun's built-in test runner, which cannot run this suite).

- The Silero integration test (`src/lib/audio/silero-session.integration.test.ts`) runs the **real ONNX model** downloaded to the gitignored `.model-cache/silero_vad_v5.onnx` by `bun run fetch:models` (`SILERO_MODEL_PATH` overrides the path); it runs under `@vitest-environment node` and skips itself if the model file is missing. `Dockerfile.test` runs the fetch at image build, so CI always exercises it.
- The recording replay tests (`src/lib/replay/*.integration.test.ts`, also `@vitest-environment node`) skip what they lack files for: the Korean speech clips are Git LFS objects in `tests/fixtures/speech/ko/` (`git lfs pull`; CI checks out with `lfs: true`, so it covers the capture stages — a checkout with only LFS pointers makes the test skip), and `bun run fetch:whisper` downloads Whisper's q8 weights (~77MB) to `.model-cache/hub/` for the recognition tests and for the WASM-fallback tests (`src/lib/session-options.integration.test.ts`, and the e2e test that loads Whisper in headless Chromium) ; `bun run fetch:translation` adds the Korean→English model (~120MB) for the replay's translation tests; `bun run fetch:cohere` downloads Cohere Transcribe 2 Nano's 4-bit export (~480MB) for its real-model test (`src/lib/asr/cohere/cohere.integration.test.ts`, the Korean clips on Node's WASM backend, ~2 minutes) and for `REPLAY_ENGINE=cohere` — `Dockerfile.test` runs all three, so CI covers them. The fetch scripts share `scripts/hub-fetch.mjs` (pinned revision, SHA-256-pinned weights, hub layout under `HUB_MODEL_DIR`, default `.model-cache/hub/`). `REPLAY_AUDIO=<wav> bun run replay` replays any recording and prints its report.
- Playwright uses a preinstalled Chromium at `/opt/pw-browsers/chromium` (`PLAYWRIGHT_CHROMIUM_PATH` overrides). Do not run `playwright install`.
- CI runs the suite inside `Dockerfile.test` (official Playwright base image, with the Bun binary copied in from `oven/bun`). **Its tag must match the `@playwright/test` version in `bun.lock`** — bump them together.

## Architecture: the pipeline

Everything hangs off one dataflow, orchestrated by `TranscriptionPipeline` in `src/lib/pipeline.svelte.ts`:

```
MediaStream (getDisplayMedia tab audio | mic)        src/lib/audio/source.ts
  → AudioWorklet → mono 16kHz, 512-sample frames     src/lib/audio/{capture.ts,pcm-worklet.js,resample.ts,frames.ts}
  → Vad (EnergyVad | SileroVad)                      src/lib/audio/{vad.ts,silero-vad.ts,silero-session.ts}
  → SpeechChunker (utterance chunks)                 src/lib/audio/chunker.ts
  → ASR Web Worker (WebGPU, WASM fallback)           src/lib/asr/{factory.ts,worker-asr-client.ts,webgpu.ts}
      Whisper via transformers.js                    src/lib/asr/{whisper-worker.ts,asr-client.ts}
      Nemotron 3.5 streaming via onnxruntime-web     src/lib/asr/{nemotron-worker.ts,nemotron-client.ts,nemotron/*}
      Cohere Transcribe 2 Nano via onnxruntime-web   src/lib/asr/{cohere-worker.ts,cohere-client.ts,cohere/*}
  → utteranceToCue (one cue per chunk)               src/lib/asr/align.ts
  → Translator (optional, swappable at runtime)      src/lib/translate/*
  → SubtitleTrack (runes store)                      src/lib/subtitles/track.svelte.ts
  → SubtitleOverlay, synced to player.currentMs      src/lib/ui/SubtitleOverlay.svelte, src/lib/youtube/player.svelte.ts
```

**Every pipeline dependency is an injected seam** (`PipelineDeps`: `detect`, `requestStream`, `createCapture`, `asr`, `translator`, `vad`) with browser defaults. Tests construct the pipeline with fakes and drive PCM frames directly — see `src/lib/pipeline.test.ts` for the pattern. Preserve this: new integrations get a seam + a fake, not a mock of the browser API.

### The worker pattern (keep the protocols mirrored)

The ASR workers (`asr/whisper-worker.ts`, `asr/nemotron-worker.ts` and `asr/cohere-worker.ts`, all driven by the shared client in `asr/worker-asr-client.ts` behind `WhisperClient`/`NemotronClient`/`CohereClient`) and `translate/translate-worker.ts`↔`translate/webgpu-translator.ts` share a postMessage protocol: `load` / work message with `id` / `progress` / `ready` / `result` / `error`. Clients match results to promises by id. **Load failures must reject the pending `load()` promise** (an `error` message with no `id`) — a silent hang here was a real bug once already. A worker that dies outright sends no message at all, so both clients (`AsrWorkerClient`, `WebGpuTranslator`) handle `onerror` — and `dispose()` — by rejecting the pending load and every pending or queued request, then failing later calls fast: work is serialized, so one never-settling promise would silently stall everything behind it.

**Whisper needs a language, and transformers.js will not find it** (its `_retrieve_init_tokens` has a TODO and falls back to English, which turns any other speech into invented English). `WhisperRecognizer` (`asr/whisper-transcribe.ts`, shared by the worker and the replay tests' Node engine) fills it in: an explicit _Spoken language_ is reduced to Whisper's code by `whisperLanguage` (`asr/whisper-language.ts`) and passed straight through; on auto, `createLanguageDetector` runs one decoder step after `<|startoftranscript|>` and softmaxes the language tokens, and `WhisperLanguageTracker` decides when that extra encoder pass is worth it — only confident guesses on ≥2s utterances count, short utterances inherit the adopted language, detection stops once two utterances agree (re-checking every 8th), and two disagreeing detections in a row switch. The worker resets the tracker on every `load`, i.e. every capture session. The bare forward pass leaves the decoder's `present.*` outputs in GPU buffers on WebGPU; the detector disposes them (generate() normally would).

**The WASM fallback needs `transformersSessionOptions` (`src/lib/session-options.ts`).** Both transformers.js workers pass it as `session_options`. On WASM the models run q8, and onnxruntime-web 1.26.0-dev (the build transformers.js 4.2 ships) cannot create a session for their merged decoders with default optimizations — a QDQ pass fails with "TransposeDQWeightsForMatMulNBits Missing required scale" — so Whisper and local translation both died at load on any browser without WebGPU (or without `shader-f16`, for translation). `disable_quant_qdq` turns off just that fusion family; it costs nothing on these QOperator-style exports and is faster than lowering `graphOptimizationLevel`. The integration test holds a canary that fails once the runtime loads the model unaided — remove the workaround then. A new transformers.js pipeline on the wasm device must pass the same options.

The Nemotron path (`asr/nemotron/`) is not served by transformers.js (unsupported architecture); its worker drives three onnxruntime-web sessions directly — encoder on the pipeline's backend, decoder+joint pinned to WASM because the greedy RNN-T loop runs them once per emitted token and per-call GPU dispatch/readback would dominate. On the webgpu backend `nemotron/session.ts` loads ort from `onnxruntime-web/jspi` (the native WebGPU EP): the default build's JSEP Concat kernel binds one storage buffer per input, and the encoder's 24-input cache concat exceeds every grantable `maxStorageBuffersPerShaderStage`, failing WebGPU validation and corrupting the streaming cache. The jspi build needs WebAssembly JSPI (Chrome/Edge 137+); without it the load rejects with an actionable error rather than falling back to the broken JSEP path. The wasm backend keeps the default build. The decode logic (`nemotron/engine.ts`) takes the sessions as injected step functions and is unit-tested with fakes; only `nemotron/session.ts` touches ort.

The encoder's **streaming chunk size** is a runtime knob (`NEMOTRON_CHUNK_SIZES` in `nemotron/model.ts`: the model card's 80/160/320/560/1120ms operating points, all served by the one export because the cache shapes don't depend on it — only the `audio_signal` time axis does). It is not a latency control in this port, since the pipeline decodes a whole VAD utterance per `transcribe` call; it sets the cost per second of audio, because every step re-uploads and reads back the whole streaming cache. `ChunkSizeController` (`nemotron/chunk-size.ts`) owns the policy: a fixed setting, or `'auto'`, which widens the chunk as soon as a `transcribe` message arrives with a non-zero `backlog` (utterances queued behind it in `AsrWorkerClient` — the engine running slower than real time) and steps back after four clean utterances, never below the export's native 560ms. Only the native size is known-good against the real weights, so a step that throws at any other size retries the utterance at 560ms and pins the controller there for the session.

The Cohere path (`asr/cohere/`) is not served by transformers.js either (`cohere_asr_v2`). Its worker runs a third party's 4-bit export (`melser/cohere-transcribe-2.0-nano-onnx`, pinned revision) of the model's three graphs — encoder, `cache_init` (the cross-attention K/V, once per utterance) and decoder (one token per call, carrying a self-attention KV cache) — all on the pipeline's backend, with the default onnxruntime-web build: unlike Nemotron's encoder, its largest Concat has 5 inputs, and on a SwiftShader WebGPU adapter (`maxStorageBuffersPerShaderStage` 10) every graph matches WASM and the worker transcribes a Korean clip exactly. On WebGPU, every tensor that only feeds another graph stays a `gpu-buffer` output — the encoder state, the cross caches, the growing self caches — and only the logits are read back; `cohere/session.ts` disposes each one it replaces, since a GPU tensor is never garbage-collected. The log-mel features (`cohere/features.ts`) are a port of transformers' `CohereAsrFeatureExtractor` (preemphasis, centred 512-point STFT with the 400-point window in its middle, normalization over the valid frames) using the export's own window and mel matrix (`frontend.f32`); a mistake there degrades recognition without failing anything, which is what the real-model test is for. The prompt (`cohere/tokenizer.ts`) carries the language token, or `<|unklang|>` for detection, and the transcript mode (verbatim or clean). The decode loop (`cohere/engine.ts`) takes the sessions as an injected interface and is unit-tested with fakes; greedy, capped like Whisper's at 20 tokens per second of audio + 16. On WASM the 4-bit decoder costs ~210ms a token whatever the context, so the engine runs slower than real time there and the panel says so.

### Recording replay (test tooling, `src/lib/replay/`)

`replayRecording` (`replay/replay.ts`) plays a recording through the real `TranscriptionPipeline` via its seams and returns a trace: every chunk handed to the recognizer (with its audio) and every committed cue with its commit time. The clock is the recording's own position — `nowMs` is simulated, real inference pauses it, and recognizer/translator latency is _modelled_ (`asrLatencyMs`, serialized like `AsrWorkerClient`), so every timing is exact and machine-independent. `scoreReplay` (`replay/score.ts`) scores a trace against reference utterances per stage — captured (VAD/chunker), CER (recognizer), lag and time shown on the overlay (timing semantics, using the app's own `selectActiveCue`). The audio goes through `CaptureFramer` (`audio/capture-framer.ts`), the AudioContext-free part of `AudioCapture`, in 128-sample quanta at the recording's sample rate; Whisper runs through `whisperTranscribe` (`asr/whisper-transcribe.ts`), the decode call shared with the browser worker, on transformers.js' Node runtime (`replay/whisper-node.ts`). The VAD and chunker tuning comes from `audio/tuning.ts`, the constants `+page.svelte` uses — keep anything the page tunes there, so replays run what ships.

In the Korean replay test (`replay/korean-replay.integration.test.ts`), **`it.fails` marks a known defect**: the assertion is the behaviour we want and does not hold yet. A fix makes the test pass, Vitest then fails it for passing, and the `.fails` (and its KNOWN DEFECT comment) is removed in the same change — the fixed ones stay as regression tests, and none is pinned at the moment. Everything a scenario computes happens in `beforeAll`, so only the assertion itself can be the reason a pinned test fails.

### The energy VAD's threshold follows the volume

`EnergyVad` (`audio/vad.ts`) does not compare against a fixed RMS: tab capture records at the player's volume, and at −20dB a fixed 0.02 lost 82% of the speech. The configured `threshold` is a ceiling tuned for audio at `referenceLevel`; under it a frame is speech when it is the same fraction of the _scale_ (the loudest recent frame) and at least 3× the noise floor (the quietest frame of the last 5s — this is what keeps a microphone's hiss from becoming speech). The scale shrinks only during sound quieter than it (2s half-life), never during silence, and before any audio has set it the assumed `referenceLevel` gives way within ~250ms of quieter sound. Since the threshold only comes down from the configured value, nothing that was speech before stops being speech; at full volume the Korean recording chunks as it did with the fixed threshold. When testing it with synthetic frames, remember that a level held constant for 5s _is_ the noise floor.

### Reactivity model

Svelte 5 runes classes live in `.svelte.ts` files (`SubtitleTrack`, `YouTubePlayer`, `TranscriptionPipeline`) exposing `$state` fields behind getters; they are unit-testable in Vitest directly. Components use `$props()`/`$bindable()`/`$derived`. The page persists settings via one `$effect` calling `savePersisted` with `$state.snapshot`.

### Timing semantics (subtle, tested)

**Chunks are cut to bound the lag.** A chunk is only recognized once it has ended, so its first words are as old as it is long when they appear. `SpeechChunker` (`audio/chunker.ts`) therefore does not wait for the VAD's end of utterance: past `targetDurationMs` (2.5s) it ends the chunk at the next pause — ≥160ms of frames under a fifth of the chunk's own average level — but only once 500ms of speech have followed it, so an utterance that ends just after a pause is emitted whole (a one-syllable tail chunk makes Whisper invent a line). At `maxDurationMs` (7s) it cuts at a pause still awaiting confirmation, else at the quietest frame since the target. The audio after a cut is held for the next chunk (`heldSamples`), and the pipeline dates the chunk from where it ended, not from when it was emitted. `PipelineDeps.onChunk` reports each chunk's span (the replay harness traces capture with it). The values in `audio/tuning.ts` were chosen on the Korean replay recording: every line within 5.5s of its first word at unchanged accuracy; a 2s target costs accuracy, 3s lets lines pass 6s.

**Chunks open with a pre-roll.** A VAD fires only once a sound is under way (Silero a frame late by construction, either VAD up to ~260ms late on quiet audio), and a chunk that begins there has lost the start of its first word — Whisper then garbles the word or invents the phrase. With `preRollMs` (320ms in `audio/tuning.ts`) the chunker keeps the last frames the VAD called silence and opens the next chunk with them. Only frames since the previous chunk closed qualify, so no audio is given to two chunks, and the audio held after a cut needs none. The pre-roll is not speech: the target duration, the pause level and `minSpeechMs` are measured without it (cuts fall where they did before), only `maxDurationMs` counts it, and the pipeline starts the cue after it (`leadSamples`) — `onChunk` still reports the whole span of the audio.

**Whisper decodes a chunk in one bounded pass.** `whisperTranscribe` sets `max_new_tokens` to 20 per second of audio + 16. That caps a repetition loop (otherwise 448 tokens, seconds of decoding that hold up every later line), and it switches off transformers.js' seek loop, which re-decodes whatever follows the last timestamp — for a chunk cut mid-sentence, the 30s window's padding, where it hallucinates.

Cue timestamps are on the _media timeline_ (`player.currentMs`). A chunk is **backdated** by its audio duration and becomes **one cue** (`utteranceToCue`), spanning the chunk's speech (not its pre-roll), whatever segments the recognizer returned it in: a cue per segment at its true time is already in the past when the result arrives, so only the last was ever on a live viewer's overlay (a third of the text went unseen in the Korean replay). Segment timestamps are not used for timing at all — Whisper's can run to the end of its 30s window. The cue's `endMs` is extended to reading time (`cueDisplayMs`, ~70ms/char clamped 1.8–7s, computed from the _displayed_ text — the translation if present), measured from when the cue is **committed**, not from emission — otherwise ASR + translation latency eats the reading time and a slow line is committed already expired, never reaching the overlay. `SileroVad.process()` is synchronous by returning the previous frame's decision while queueing async inference (one 32ms frame of lag, absorbed by the hangover).

With a translator active, that one cue is translated whole — fragments translate incoherently and a translation can't be re-split. Translations run strictly one at a time through `SerialQueue` (`translate/serial-queue.ts`), the translation-side analog of the ASR client's serialization: a line that waits longer than `maxTranslationWaitMs` (media time, default 3s) is committed untranslated with a "falling behind" notice instead, so a translator slower than real time costs some lines their translation rather than growing an unbounded backlog. The notice is retracted when a line next reaches an idle queue.

## Hard constraints (these explain non-obvious code)

- **A cross-origin YouTube iframe's audio cannot be read.** Transcription requires sharing tab/system audio (`getDisplayMedia`, WASAPI-loopback analog) or the mic. Don't try to tap the embed.
- **No COOP/COEP headers, ever** — cross-origin isolation would break the YouTube embed. Consequence: no SharedArrayBuffer, so WASM paths are single-threaded (`ort.env.wasm.numThreads = 1` in `silero-session.ts`).
- **The overlay never touches the iframe's DOM.** It is a sibling absolutely positioned over the player; time comes from the IFrame Player API polled via rAF (`youtube/player.svelte.ts`).
- **No GPU in CI/headless.** Whisper/translation inference on WebGPU is manual-verification only (steps in README). What runs for real without a GPU is Whisper's WASM fallback: its q8 weights (fetched by `bun run fetch:whisper`, also in the CI image) load in headless Chromium in an e2e test, and the replay tests transcribe with them on the CPU in Node. Tests cover pure logic with fakes; the fetched Silero model is the one real-model automated test; a Playwright test verifies ort-web + the real model load in the built app by serving the `.model-cache/` bytes at the exact hub URL the app requests while blocking the rest of huggingface.co, and asserting the fallback notice does not appear.
- **No model files are stored in the repo.** All model weights — Whisper, Nemotron, Cohere Transcribe, translation, and Silero VAD (~2.3MB, MIT) — download from the Hugging Face hub at runtime into the browser's Cache Storage model cache. Tests that need the real Silero model fetch it to the gitignored `.model-cache/` via `bun run fetch:models`; its URL in `scripts/fetch-silero.mjs` must stay in sync with `sileroModelUrl` (`src/lib/audio/silero-model.ts`).
- **Test audio is stored with Git LFS, never as plain blobs.** The replay tests' speech clips (Google FLEURS ko_kr, CC BY 4.0, unmodified; attribution in `tests/fixtures/speech/ko/README.md`) are tracked by `.gitattributes` under `tests/fixtures/speech/`. `tests/fixtures/korean-speech.json` pins each clip's SHA-256 (the test asserts it) and holds the reference transcripts and speech spans. `scripts/fetch-whisper.mjs` pins the model revision and the weight files' SHA-256s.
- **The Silero download is integrity-pinned.** `sileroModelSha256` (`silero-model.ts`) is the SHA-256 of the file served by the pinned hub URL (onnx-community's v5 export — not byte-identical to the upstream snakers4 release; see the comment on the constant); `cachedFetch` rejects (and never caches) bytes that don't match, and drops+refetches a cached copy that stops matching. `scripts/fetch-silero.mjs` enforces the same pin, and the integration test asserts the fetched file matches `sileroModelSha256` — so the two pinned copies can't drift apart silently. To upgrade the model: verify the new file out-of-band, then update both pins together.
- **The Nemotron downloads are pinned the same way** (`NEMOTRON_FILES` in `src/lib/asr/nemotron/model.ts`, one SHA-256 per file; the `.onnx`/`.data` pins are the upstream Git LFS oids, which are content SHA-256s). At ~790MB total the files are far too large for a fetched-model automated test, so real Nemotron inference — like Whisper's — is manual WebGPU verification only; the decode logic is covered by unit tests with fake sessions. **So are Cohere's** (`COHERE_FILES` in `src/lib/asr/cohere/model.ts`, the same pins in `scripts/fetch-cohere.mjs`; the integration test asserts the fetched bytes against `COHERE_FILES`), which CI does fetch (~480MB) to run the real model on the CPU.

## Conventions

- **Red/green TDD**: write the failing test first. Pure logic gets Vitest units; components get @testing-library/svelte tests; AudioContext/Worker wiring is covered by e2e + manual verification rather than mocked unit tests.
- E2e determinism: the YouTube IFrame API is stubbed via `page.route('**/iframe_api', …)` with the shared stub in `tests/e2e/yt-stub.js`; Chromium runs with fake media-device flags (see `playwright.config.ts`).
- **README screenshot stays current**: `docs/screenshot.png` (embedded in README.md) is generated by `scripts/readme-screenshot.mjs`, which drives the built app with the shared YouTube stub and a software WebGPU adapter. After **any change that alters the web UI's appearance** — components, styles, layout, themes, visible copy — run `bun run screenshot` and commit the regenerated PNG together with the change.
- Persisted settings use `loadPersisted` (`src/lib/persist.ts`), which type-checks and deep-merges stored values over defaults — to persist a new setting, add it to the defaults object in `src/routes/+page.svelte`; stale/corrupt stored shapes degrade to defaults automatically.
- Adding a translation language: extend `LANGUAGES` in `src/lib/translate/lang.ts` (needs the NLLB FLORES code); `chooseLocalModel` decides between the multilingual opus-mt (auto→en), a dedicated →English pair model (`ENGLISH_PAIR_MODELS`), and NLLB (explicit source required).
- **The multilingual →English model is not for every language.** `Xenova/opus-mt-mul-en` cannot read Hangul and turns Korean into noise, at any precision; Korean uses `Xenova/opus-mt-ko-en`. With an auto source, `AutoEnglishTranslator` (`translate/auto-translator.ts`) picks the model per line — the caller's `sourceLang`, else `scriptLanguage(text)` — loads a model on first need, and returns `''` (line shown untranslated) while it downloads rather than holding the line back. Before adding a language to `ENGLISH_PAIR_MODELS`, check its model on real sentences as the Korean replay test does.
- **Never hardcode root-relative asset URLs** — subpath deploys (`BASE_PATH` env → `kit.paths.base`) break them. Build asset URLs from `base` (`$app/paths`), but resolve `base` at the call site in browser-only code (e.g. `+page.svelte`): importing `$app/paths` from a module reached by the node-environment integration test pulls in SvelteKit's client runtime and crashes on `window`.
- Build-time env: `BASE_PATH` (subpath hosting) and `VITE_MODEL_HOST` (HF-compatible weights mirror, applied via `applyModelHost` in both workers and in `sileroModelUrl`). Model bytes fetched by URL go through `cachedFetch` (`src/lib/model-cache.ts`, Cache Storage API).

## Branching & commit conventions

- Develop on a `claude/<topic>-<suffix>` branch (e.g.
  `claude/livetranslate-sveltekit-port-nyjf7i`).
- Branches are **fast-forward merged** into `main`
  (`git checkout main && git merge <branch>`). This keeps the history
  linear and bisectable. If the branch is behind `main`, rebase it
  first (`git rebase main`) rather than creating a merge commit.
  _(Transitional: until PR #1 lands, the base branch is `baseline`;
  rename it to `main` after merging, then delete this note.)_
- **Pull requests are squash-merged.** When a PR lands via GitHub, all
  commits on the branch are squashed into a single commit on `main`.
  Write the PR title as if it were the final commit message (imperative,
  concise) and use the PR body for detail.
- Commit messages: imperative, single-line subject, optional body
  explaining _why_ (e.g. why a pipeline seam, worker-protocol shape, or
  timing semantic was chosen). The human submitter is responsible for
  reviewing all AI-generated code, compliance, and taking responsibility
  for the contribution. Only humans can use "Signed-off", and the AI
  tools must be reported with the "Assisted-by" tag, e.g.
  `Assisted-by: Claude:<model>` or `Assisted-by: Claude Code`. Don't
  include any references to session links from agentic coding tools,
  e.g. `https://claude.ai/code/…`. (Commits predating this convention
  carry older trailers — do not rewrite history to fix them.)
- **Never** push directly to `main` from a working branch — always
  merge via the local `git checkout main && git merge <branch>` flow
  or open a pull request.

## Pull requests

- PRs target `tankmasterrl/livetranslate-webgpu` and are
  **squash-merged**. Write the PR title as the final commit message.
- **Merge only on explicit request** — never merge a PR on your own
  initiative.
- Full workflow (branch → validation gates → PR body template and its
  live test-plan checklist → squash merge → branch cleanup): the
  **`pr-workflow` skill** (`.claude/skills/pr-workflow/SKILL.md`).
