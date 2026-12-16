### Fixes

- **Model downloads never join two file versions**: when a server starts answering a resumed download with a different
  total size (the remote file was replaced), `ModelDownloader` discards the partial file and starts over instead of
  appending the new file's bytes to the old one's; a server whose total keeps changing fails the download with
  `DownloadSizeMismatchException` once the changes after the first exceed `maxRetries`, and a partial file that cannot
  be deleted for such a restart fails it with `ModelFileSystemException`. Huge chunk sizes no longer overflow the
  `Range` header.
- `ResidentModelCache` adds up model size estimates without overflowing, so very large estimates still evict idle
  models instead of none.
- JVM: engine libraries are found through the `KGGML_NATIVE_PATH` environment variable as well as the
  `kggml.native.path` system property, as the runtime's own libraries already were.
- Linux / Android: the automatic thread count counts every performance core on CPUs whose cores report slightly
  different maximum frequencies (per-core boost), instead of only the fastest one or two.
- `LlamaEngine`: a generation that ends inside a multi-byte UTF-8 character delivers those bytes as U+FFFD in the last
  `TokenEvent.Token` and in `GenerationResult.text` instead of dropping them.
- `LlamaEngine.saveSession` reports a session too large to serialize as `OutOfMemoryException` instead of an untyped
  `IllegalStateException`.
- A chat history rebuilt with equal `LlamaImage` objects keeps the dropped prefix of context shifting, as histories
  with audio already did.
- Multimodal (`kggml-llama-multimodal`): a projector can run on `ComputeBackend.GPU_OPENCL`; a negative sequence id is
  rejected with an error instead of aborting the process; and an image prompt containing U+0000 is rejected instead of
  being silently cut short.
- Speculative decoding: creating a draft link now rejects contexts it does not support (more than one sequence, or a
  draft batch smaller than the number of drafted tokens plus one), as the native API documented.
- `DiffusionEngine`: a nil GPU buffer logged by another engine's GPU backend no longer retires a diffusion engine that
  does not run on Metal.
- `ImageUpscaler`: a cancelled upscale frees its compute buffer (GPU memory) right away instead of keeping it until the
  next upscale, and a model path containing U+0000 is rejected instead of loading the file its prefix names.
- `WhisperEngine.transcribe`: segment times never exceed `TranscriptionResult.audioDurationMs` (they could be 1 ms past
  it for short zero-padded input).
- Whisper streaming with VAD: flushing right after a turn was split at its maximum length keeps the last partial frame
  of the continuing speech instead of dropping it.
- `MicrophoneCapture` (JVM): a microphone line that fails to start is closed instead of staying held.

### Upgrading

- `LlamaGrammar.jsonSchema` rejects schemas it could not enforce instead of silently ignoring keywords: an object with
  `required` but no `properties`, and `allOf` components that use `not`, `pattern`, `if`, `anyOf`, `oneOf`, `enum`,
  `const` or a schema-valued `additionalProperties`. Such schemas now throw `InvalidInputException`.
- `GenerationOptions` throws `IllegalArgumentException` for an infinite `temperature`, `topP`, `minP` or
  `repeatPenalty` when it is built (generation already rejected them later).
- `LlamaImage.Encoded` and `LlamaImage.Rgb` compare by content (`equals` / `hashCode`), like `LlamaAudio`.
- With `cpuThreads = BackendConfig.AUTO_THREADS` (the default), the automatic thread count can be higher than before on
  Linux / Android CPUs whose cores report no differing `cpu_capacity` and whose maximum frequencies are within 10 % of
  each other (per-core boost): for example two 5.0 GHz and six 4.7 GHz cores now give 8 threads instead of 2. Set
  `cpuThreads` explicitly to keep a lower count.
