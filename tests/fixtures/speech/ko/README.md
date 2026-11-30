# Korean speech clips

The four `.wav` files here are the first four clips of the Korean (`ko_kr`)
dev split of [FLEURS](https://huggingface.co/datasets/google/fleurs), by
Google, used under the
[Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/)
licence. They are unmodified (16 kHz mono, 32-bit float), from
`data/ko_kr/audio/dev.tar.gz` at dataset revision
`70bb2e84b976b7e960aa89f1c648e09c59f894dd`.

They are stored with Git LFS — after cloning, `git lfs pull` fetches them — and
feed the recording replay test
(`src/lib/replay/korean-replay.integration.test.ts`). Their SHA-256 pins,
transcripts and speech spans are in `../../korean-speech.json`.
