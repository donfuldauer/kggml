# Changelog

Every release of Kggml (`com.donfuldauer`), newest first. Changes that are merged but not released yet are the
fragments in [`changelog.d/`](changelog.d/README.md); the release pull request folds them into a new section here,
and its GitHub release notes are rendered from that section ([`docs/RELEASING.md`](docs/RELEASING.md#release-notes)).
Issue and pull request numbers (#123) refer to this repository.

## 0.4.0 — 2026-12-12

### New APIs

- **Context shifting** (#290, experimental): `LlamaEngine.generate(prompt, options, ContextShift())` and
  `generateText(prompt, options, ContextShift())` keep generating when the context fills: old tokens are discarded from
  the KV cache and the rest move down, as `llama-server --context-shift` does, instead of ending with
  `StopReason.CONTEXT_FULL`. `ContextShift(keepTokens, discardFraction)` sets what is kept (`ContextShift.KEEP_PROMPT`
  keeps the whole prompt) and how much goes per shift.
- **Long chats** (#290, experimental): `ChatOptions.contextShift` makes `chat` prefer discarding the oldest whole
  exchanges (never the system messages or the current request; when no older exchange can go, or the shortened
  rendering does not match the cache, the start of the reply being generated) when the context fills, and trim a conversation longer than the context by whole exchanges instead of
  rejecting it. `LlamaEngine.chatDroppedMessages` counts the discarded messages; the
  next turn with the full history skips them and reuses the KV cache. `LlamaEngine.supportsContextShift` tells whether
  the model can shift (not M-RoPE vision models such as Qwen2-VL, nor recurrent or hybrid models such as Mamba).
- **Hugging Face Hub downloads** (#294, experimental): `HuggingFaceResolver` resolves a `HuggingFaceFile`
  (`hf://owner/name[@rev]/path` or a `huggingface.co/.../resolve/...` URL) to the commit its revision points to, with
  the file's size and LFS SHA-256 from the Hub API, and returns a commit-pinned, verified `DownloadRequest`. Tokens
  for gated or private repositories are sent only to the Hub endpoint, Hub errors are typed
  (`HuggingFaceNotFoundException`, `HuggingFaceAccessException`, `HuggingFaceResponseException`), and
  `resolve(file, cache)` keeps the resolution in a `<file>.kggml.json` sidecar (`ModelCache.METADATA_SUFFIX`) so
  pinned references resolve offline. The showcase's model catalog now downloads every model this way, all verified.
- **Quantized KV cache** (#295, experimental): `LlamaEngine(modelPath, KvCacheConfig(KvCacheType.Q8_0))` stores the
  KV cache in 8-bit (`Q8_0`, about half of F16's memory) or 4-bit (`Q4_0`, about a quarter) blocks, so a longer
  context fits next to the weights. Keys and values can use different types. A quantized value cache needs flash
  attention: `BackendConfig.useFlashAttention = false` makes the factory throw `IllegalArgumentException` before
  anything is loaded. The model's head sizes must be multiples of 32 (and an MLA model needs equal types): that is
  checked once the model is loaded, when its context is created, and fails with `InvalidInputException`.
  `LlamaEngine.kvCacheConfig` reports the types. The factory without `kvCache` keeps F16.
- `estimateLlmPeakRam(header, options, keyCacheType, valueCacheType)` in `kggml-model-manager` (#295, experimental)
  sizes the KV cache for F16, Q8_0 or Q4_0 keys and values with exact block arithmetic.
- **The rest of llama.cpp's sampler chain** (#298, experimental): `GenerationOptions(sampler = SamplerOptions(...))`
  adds presence and frequency penalties, a logit bias (`Float.NEGATIVE_INFINITY` bans a token), DRY (`DryOptions`),
  XTC (`XtcOptions`), locally typical sampling, top-n-sigma, dynamic temperature and mirostat v1 / v2 (`Mirostat`).
  Every option defaults to off, so existing `GenerationOptions` sample exactly the same tokens; the chain order per
  mode is in the `kggml-llama` README ("Sampling").
- **Token log-probabilities** (#298, experimental): with `SamplerOptions(topLogprobs = n)`, every
  `TokenEvent.Token` carries `logprobs: TokenLogprobs` (the token's log-probability and its `n` most likely
  `TokenAlternative`s, under the model's raw distribution) and `GenerationResult.logprobs` collects them, aligned with
  `tokens`.
- **Whisper beam search and decoding thresholds** (#300, experimental): `TranscriptionOptions.decoding` chooses
  `WhisperDecoding.Greedy(bestOf)` (the default, best of 5 on temperature fallback) or
  `WhisperDecoding.BeamSearch(beamSize, bestOf)`, which often lowers the error rate on hard audio (accents, noise,
  rare words) at about `beamSize` times the decoding time. `noSpeechThreshold`, `entropyThreshold`,
  `logProbThreshold`, `suppressBlank` and `suppressNonSpeechTokens` expose whisper.cpp's temperature-fallback,
  no-speech and token-suppression settings. The defaults are exactly what Kggml passed before, so existing
  transcripts do not change. Streaming partial hypotheses stay greedy with one decoder; committed segments use the
  configured strategy. Values out of range (`bestOf` / `beamSize` outside `1..8`, thresholds outside their ranges or
  NaN) throw `IllegalArgumentException`.
- **Language detection** (#301, experimental): `WhisperEngine.detectLanguage(samples)` (float or 16-bit PCM, any
  sample rate) returns a `LanguageDetection`: the most likely language and the probability of every language the model
  supports (`LanguageProbability`, most likely first). It runs one encoder pass and one decoder step over the first
  30 s, is serialized with transcriptions and is cancelled like them.
- **The language of a transcription** (#301, experimental): `TranscriptionResult.language` is the language the
  transcription decoded with, and `languageProbability` its detection probability when `language` was `"auto"` (or
  `null` on a multilingual model). `WhisperEngine.isMultilingual` and `supportedLanguages` describe the loaded model.
- `TranscriptionOptions.language` also accepts whisper's English language names and any letter case (`"German"`,
  `"DE"`); the result reports the code (`"de"`) (#301).
- **Whisper word timestamps** (#303, experimental): `TranscriptionOptions(timestamps = TimestampOptions())` fills
  `WhisperSegment.words` with each word's start and end time and its confidence (the new core type
  `TranscriptionWord`), for caption highlighting, karaoke-style playback or search in audio. `TimestampOptions(tokens =
  true)` also fills `WhisperSegment.tokens` (`WhisperToken`: id, text, times, probability and log probability), and
  `maxSegmentChars` / `splitOnWord` re-split long segments. Live streams carry the words on every
  `TranscriptionEvent.CommittedSegment` (new property `words`), in milliseconds from the start of the stream; partial
  hypotheses stay without timestamps. Words follow the spaces of the text; in Chinese, Japanese, Thai and other
  scripts written without spaces every token is a word (tokens that only together form a character count as one), and
  punctuation joins the word it belongs to. Without `timestamps` (the default) Whisper decodes exactly as before.
- **DTW token alignment** (#303, experimental): `WhisperEngineOptions(alignmentHeads = WhisperAlignmentHeads.AUTO)`
  (or a named model family) times tokens with whisper.cpp's dynamic time warping over the cross-attention alignment
  heads, which is more accurate than the default heuristic but turns flash attention off (about 2x slower on mobile
  CPUs). `AUTO` picks the heads from the model's header. A preset that does not fit the model throws
  `InvalidInputException` when the model loads, and `BackendConfig(useFlashAttention = true)` together with DTW throws
  `IllegalArgumentException`.
- **Smaller compute buffer for large vocabularies** (#395): the experimental `LlamaContextConfig.maxOutputs` caps how
  many logit rows llama.cpp reserves per batch (its `n_outputs_max`). By default it reserves a full batch,
  `n_vocab x batchSize x 4` bytes, about 485 MiB for Qwen3.5 at the default batch of 512. Generation, chat and image
  prompts read only the last row, so `maxOutputs = 1` removes nearly all of it (Qwen3.5 0.8B on the CPU: compute
  buffer 501 MiB → 39 MiB, peak RSS 1.4 GB → 0.86 GB) and prompt evaluation runs just as fast. `LlamaEngine.score`
  splits its evaluation into calls of at most `maxOutputs` scored tokens each: slower for long spans, with the rows
  that scoring with `batchSize = maxOutputs` gives (quantized models' logits vary slightly with the batch width). `LlmRamEstimateOptions.maxOutputs` sizes `estimateLlmPeakRam`'s logits term from the same value.

### Fixes

- `DownloadRequest.toString()` no longer prints credentials (#294): the values of `Authorization`,
  `Proxy-Authorization` and `Cookie` headers show as `<redacted>`.
- `ModelCache` ignores `*.kggml.json` sidecars in `entries()` / `totalBytes()`, deletes a model's sidecar with the
  model (`remove`, `trimToSize`), and `clearPartialDownloads()` removes sidecars whose model is gone (#294).
  `pathFor()` rejects names ending in `.kggml.json`.
- A very large `GenerationOptions.repeatLastN` no longer makes llama.cpp allocate the whole window up front: the
  repetition (and DRY) window is capped at 1,048,576 tokens (#298).
- Whisper: a decoder KV cache that cannot be allocated (more decoders need more memory) now throws
  `OutOfMemoryException` instead of `NativeFailureException`, and the engine stays usable, e.g. with fewer decoders
  (#300). Before, a failed allocation could leave whisper.cpp's state without a KV cache, and the next transcription
  aborted the process; now the state is rebuilt (or, if even that fails, every call throws `OutOfMemoryException`
  until the model is reloaded).
- A language the model has no token for (`"yue"` on a model before large-v3) is rejected with
  `InvalidInputException` instead of being decoded with an unrelated special token (#301).
- An unsupported language now fails `transcribeStream` when it is called, before any audio is collected, instead of at
  the first decode (#301).
- With `language = "auto"` in a stream, partial hypotheses reuse the language of the last finished turn instead of
  detecting it again at every step (#301).
- Whisper C API: the new-segment callback of `kggml_whisper_transcribe_with_state()` reports each segment's range
  itself rather than trusting whisper.cpp's count, which is not a count when DTW is on (#303).
- **`WhisperEngine.reinitialize` applies the device profile** (#375): like the `WhisperEngine(modelPath, backendConfig)` factory, it now fills the settings you left on automatic (backend, CPU threads, flash attention) from Kggml's measured profile for this device when `BackendConfig.useDeviceProfile` is `true`, and `engine.backendConfig` reports what was actually loaded. Before, a reload (for example `WhisperBackgroundFallback` returning an iOS app to the foreground with `AUTO`) silently dropped the profile the engine was opened with. `LlamaEngine` and `DiffusionEngine` have no reload path and are unaffected.
- **Memory pressure** (#387): a `MemoryPressureObserver` listener that throws no longer stops the delivery to the listeners after it, and on Android and iOS no longer escapes into the system callback (it is logged).
- **Model manager** (#387): `ResidentModelCache.put` and `getOrPut` close the new model when making room or storing it fails instead of leaking it; `trimToSize` and `remove` no longer race a concurrent `pin`; a GGUF file type outside the `Int` range reads as unknown instead of a truncated value; RAM estimates whose KV cache does not fit a `Long` are a `ModelFormatException` instead of a wrong number.
- **Downloads** (#387): two `ModelDownloader.download` calls to the same destination run one after the other instead of interleaving writes to one `.part` file; a server answering a resumed range with `416` (whole file already there, no length known) or with a short `206` completes correctly; a `200` response shorter than its `Content-Length` is a retried transport error instead of a truncated file passed to the checksum.
- **Runtime** (#387): a desktop GPU add-on that cannot be extracted or loaded is reported as unavailable instead of failing `KggmlRuntime` initialization; add-on paths reach native code as exact UTF-8; a failure while loading the CPU backend is `BackendUnavailableException` instead of a crash.
- **Whisper** (#387): `close()` that lands while a call is starting now cancels it instead of being lost; cancelling a `transcribeStream` collector while the stream opens frees its native state; a stream's turn finished before a malformed chunk is delivered before the error; the background CPU fallback restores the right backend after a cancelled or failed switch, and `activeBackend` / `usesGpu` are correct after `freeModel()`; segment and token times never exceed the audio's length; a temperature above 1 decodes once instead of not at all; language, initial prompt and model path reach native code as exact UTF-8; resampling lengths that would overflow are rejected.
- **Llama** (#387): `close()` that lands while a call is starting now cancels it; a failed decode, image evaluation or decode after a context shift reports its own native diagnostic instead of an empty one; a failed (not cancelled) `kggml_llama_decode` leaves no partial batch in the KV cache; scoring, image evaluation and whole-context state loads after a context shift no longer make the next state save fail; a prompt ending in an image no longer claims logits it does not have; a rejected whole-context state leaves an empty KV cache instead of a partly restored one; NaN logits rank last and give no NaN log-probabilities.
- **Llama embeddings** (#387): a reranker (RANK pooling) context returns its `n_cls_out` rank scores, unnormalized, instead of reading `n_embd` floats; a pooled embedding of more tokens than `n_batch` is rejected instead of pooling only the last slice.
- **Diffusion** (#387): `close()` that lands while a generation is starting now cancels it instead of being lost.
- **Prompt-cache reuse on recurrent and hybrid models** (#388): with the default `GenerationOptions.reusePromptCache = true`, a `generate` or `chat` on a recurrent or hybrid model (Mamba, RWKV, Jamba, Qwen3.5, ...) whose prompt diverged from the session before its end failed with `InvalidInputException` ("partial sequence removal is not supported by this model's memory"). The engine now clears the session and evaluates the whole prompt instead; a prompt that extends the session still reuses it.
- **Engines load on JVM desktop from the published artifacts alone** (#389): the `kggml-whisper`, `kggml-llama` and `kggml-diffusion` JVM jars now carry their `kggml_<engine>` and `kggml_<engine>_jni` libraries for `linux-x86_64`, `linux-aarch64`, `windows-x86_64`, `windows-aarch64` and `macos-aarch64` (under `/kggml/native/<os>-<arch>/`, like `kggml-runtime`), and the engines extract them next to the runtime's on first use. `WhisperEngine`, `LlamaEngine` and `DiffusionEngine` no longer fail with `UnsatisfiedLinkError: no kggml_<engine>_jni in java.library.path`, and you no longer need to build the native libraries or set `java.library.path` on these platforms. The `kggml.<engine>.native.path` / `KGGML_<ENGINE>_NATIVE_PATH` and `kggml.native.path` overrides still come first.
- `estimateLlmPeakRam` (and `ModelInspector`'s `estimatedPeakRam`) no longer sizes a KV cache for the recurrent
  layers of hybrid models (#390): like llama.cpp, it counts only attention layers (from
  `attention.recurrent_layers`, `full_attention_interval`, or zero entries of a per-layer `head_count_kv`) and sizes
  per-layer KV head counts layer by layer. It now adds the recurrent state of recurrent and hybrid models (Mamba-style
  `ssm.*`, RWKV and LFM2 short-convolution layers) to `kvCacheBytes`, which now covers the model's whole context
  memory. For Qwen3.5-2B at a 6144-token context the context memory drops from about 288 MiB to about 91 MiB (72 MiB
  KV cache plus 19 MiB recurrent state). The logits term still covers a full batch, which is what llama.cpp reserves
  in its compute buffer; a smaller `LlamaContextConfig.batchSize` (and `LlmRamEstimateOptions.batchSize`) shrinks it.

### Security

- **HTTPS-only model downloads** (#256): `DownloadRequest` refuses plain `http://` (and any non-HTTPS) URLs unless you set the new `allowInsecureHttp = true` (also on `ModelCache.downloadRequest`), so model bytes and request headers such as `Authorization` no longer travel in clear text by accident. On every platform transport, a redirect from HTTPS to plain HTTP now fails with `DownloadProtocolException`, and headers other than `Range` are no longer sent to a redirect target on another origin (scheme, host or port).
- **`ModelCache` stays inside its directory** (#387): `pathFor`, `remove`, `touch` and `pin` reject names that are blank, contain `/` or `\`, are `.` or `..`, or end in the cache's metadata or `.part` suffixes; `contains` answers `false` for them. Affected: 0.1.0 through 0.3.0, where `remove`, `touch` and `pin` accepted any name and `remove("../x")` deleted a file outside the cache (`pathFor` already validated names).
- **Image decompression bombs are refused** (#387): an encoded image (`LlamaImage`, `KGGML_LLAMA_IMAGE_ENCODED`) whose header declares more than 16384 pixels per side or 8192 × 8192 pixels in all is rejected with `InvalidInputException` before it is decoded. Affected: 0.1.0 through 0.3.0, where a 54-byte BMP header could make the decoder allocate gigabytes.

### Platforms & distribution

- **A Kotlin/Native macOS sample** (#372): `whisper-only-minimal` now also builds for `macosArm64`, as a command-line executable (`whisper-only-minimal <model> <audio> [--backend CPU_ONLY|GPU|AUTO]`) that prints the backend it ran on, the fallback reason and every segment. It links only `kggml-bom` + `kggml-whisper` from the klibs, and CI transcribes a WAV with it and audits the executable for exactly one ggml and no llama / stable-diffusion symbols.

### Upgrading

- `DownloadRequest` (and `ModelCache.downloadRequest`) throws `IllegalArgumentException` for an `http://` URL by default (#256): pass `allowInsecureHttp = true` for a local test server or a trusted network, and keep `expectedSha256` set so the file is still verified. Relative URLs and other schemes (`file:`, `ftp:`) are rejected in all cases.
- Custom request headers (for example `Authorization`) are dropped when a download is redirected to another origin (#256). If a CDN behind a redirect needs credentials, sign the redirect URL instead, or plug in your own `HttpTransport`.
- `ChatOptions` (experimental) has a fourth constructor parameter and `copy` parameter, `contextShift` (#290): code
  compiled against the previous `ChatOptions` constructor or `copy` must be recompiled.
- Saved sessions (`saveSession()`) now record the KV cache types (#295): a session saved with other types is rejected
  by `restoreSession()` with `InvalidInputException`, leaving the current session untouched. Sessions saved by
  earlier versions still restore into F16 engines.
- C ABI: `kggml_llama_context_params` gained `type_k` / `type_v` (#295), which changes the struct's size. Native code
  that calls the C API directly must fill it with `kggml_llama_context_default_params()` and rebuild.
- `GenerationOptions.repeatLastN` values above 1,048,576 now act as 1,048,576 (#298): the repetition history never
  grows past that many tokens.
- `GenerationOptions.repeatPenalty` values below 0.01 now act as 0.01 (#298): smaller ones made repeated tokens'
  logits too large for llama.cpp's sorting, which could drop the token they meant to favour.
- `TranscriptionOptions.copy(...)` gained the new parameters (#300): code compiled against 0.3.0 that calls `copy`
  must be recompiled (source compatible; the 0.3.0 constructor stays binary compatible).
- C ABI: `kggml_whisper_transcribe_params` gained `decoding`, `best_of`, `beam_size`, `no_speech_thold`,
  `entropy_thold`, `logprob_thold`, `suppress_blank` and `suppress_nst` (#300), which changes the struct's size.
  Native code that calls the C API directly must fill it with `kggml_whisper_transcribe_default_params()` and
  rebuild.
- On an English-only (`.en`) model, `TranscriptionOptions(language = ...)` with any language other than English (or
  `"auto"`) now throws `InvalidInputException` (#301). Until now such calls were silently transcribed as English; pass
  `"en"`, `"auto"` or `null`, or load a multilingual model.
- `TranscriptionOptions.language` is checked against the loaded model when `transcribe` / `transcribeStream` is called
  (#301): an unknown language throws `InvalidInputException` there, before any native work.
- `TranscriptionEvent.CommittedSegment`, `WhisperSegment` and `WhisperEngineOptions` gained a defaulted last
  constructor parameter (#303); their earlier constructors and `copy` overloads stay binary compatible.
  `TranscriptionOptions`' constructor and `copy(...)` gained `timestamps` (source compatible; the 0.3.0 constructor
  stays binary compatible, but code compiled against a 0.4.0 snapshot that calls the decoding-options constructor or
  `copy` must be recompiled).
- C ABI: `kggml_whisper_transcribe_params` gained `token_timestamps`, `thold_pt`, `thold_ptsum`, `max_len` and
  `split_on_word`, and `kggml_whisper_context_params` gained `alignment_heads` (#303), which changes both structs'
  sizes: native code that calls the C API directly must fill them with the `*_default_params()` functions and rebuild.
  New: `kggml_whisper_get_segment_token_data()`, `kggml_whisper_state_get_segment_token_data()` and
  `kggml_whisper_get_alignment_heads()`.
- `WhisperEngine.reinitialize(backendConfig)` now applies the device profile by default (#375). To reload with the configuration exactly as given, as before, pass `backendConfig.copy(useDeviceProfile = false)`.
- `ModelCache.pathFor`, `remove`, `touch` and `pin` throw `IllegalArgumentException` for the names listed under Security, and file names ending in `.part` are reserved for downloads in progress (#387).
- `TranscriptionOptions.temperature` and `temperatureIncrement` must be finite, and a temperature above 1 decodes once without the fallback loop (#387). `TranscriptionOptions.language` and `initialPrompt` must not contain NUL (U+0000).
- `DiffusionGenerationParams.prompt` and `negativePrompt` must not contain NUL (U+0000), which was silently cutting the prompt (#387). The C ABI `kggml_diffusion_generate` rejects a NaN, infinite or negative `cfg_scale` / `distilled_guidance`.
- C ABI (`kggml_llama.h`, #387): `repeat_last_n` must be `>= 0` (`-1` was accepted and disabled the repetition penalties); `kggml_llama_decode` in a pooled embeddings context needs `n_tokens <= n_batch`, and a failed decode other than `KGGML_STATUS_CANCELLED` removes the positions it added; `kggml_llama_get_embeddings` returns `n_cls_out` values with RANK pooling; encoded images over `KGGML_LLAMA_MAX_IMAGE_SIDE` / `KGGML_LLAMA_MAX_IMAGE_PIXELS` are `KGGML_STATUS_INVALID_ARGUMENT`.
- C API: `kggml_llama_context_params` gains `n_outputs_max` at its end (#395), which changes the struct's size again
  in 0.4.0. Fill the struct with `kggml_llama_context_default_params()`, which sets it to `0` (a full batch).

### Internal

- **The showcase sample demonstrates the 0.3 APIs** (#371): the LLM screen chooses the chat template (the model's, a builtin format from `LlamaEngine.builtinChatTemplates()` or custom Jinja), switches `enableThinking`, passes template variables, shows the rendered prompt (`formatChat`) and scores text with `LlamaEngine.score` (per-token probabilities, top alternatives, perplexity). Every engine screen has a **Use device profile** switch and shows the configuration the engine runs with (`backendConfig`) and its fallback reason; the diffusion screen checks width and height against `DiffusionModelInfo.dimensionMultiple` and snaps them; a replaced engine is released with `closeAndAwait()` before the next one loads.

### Known limitations

- **PowerVR Vulkan exclusion:** Imagination PowerVR GPUs (e.g., Pixel 10/11 Tensor) are excluded from Vulkan by default and fall back to CPU (`KGGML_VULKAN_ALLOW_POWERVR=1` overrides); `backendFallbackReason` says so.
- **Desktop Vulkan:** `kggml-runtime-vulkan` ships desktop modules for `linux-x86_64` and `windows-x86_64` only (no `linux-aarch64` / `windows-aarch64`; Apple platforms use Metal).
- **One ggml per app:** an app cannot ship another copy of ggml, whisper.cpp, llama.cpp or stable-diffusion.cpp next to Kggml. A second static copy fails the Apple link and a second dynamic copy is warned about at runtime, but a static library that only calls ggml links against Kggml's copy undetected, and copies built with hidden symbols are not seen (#285; README, "One ggml per app").
- **No Swift-only distribution:** the Apple native code ships only inside the Kotlin klibs; there is no Swift package or xcframework for apps without a Kotlin shared module (#285).
- **Android GPU `AUTO` policies** (#245) are based on Galaxy S22+ measurements; per-quantization device benchmarks are still pending.
- **llama on Android OpenCL is not yet verified on a Kggml build:** on a Galaxy S22+ (Adreno 730), Qwen2.5-0.5B's greedy text on `GPU_OPENCL` differs from the CPU's at a near-tie (its third token, 0.04 logits apart), as any two backends may; its distribution matches the CPU's as closely as another CPU kernel's (KL divergence 0.0036, top-1 agreement 96.7 %). That was measured on upstream builds at Kggml's pins, without Kggml's OpenCL patches and against a different CPU variant; the teacher-forced benchmark on a Kggml build is pending (#339). `AUTO` uses the CPU for llama on Android, so only explicit requests are affected.
- **OpenCL errors outside a tensor transfer still abort:** ggml's OpenCL backend reports a failed OpenCL call while uploading or reading tensors as an error Kggml can handle (a diffusion load falls back to the CPU, #317), but a failed call during graph compute, or another `GGML_ASSERT` in the backend, still ends the process; on Android its message is logged at FATAL priority (tag `ggml`) first. A failed transfer may also leave that one tensor's temporary OpenCL buffer allocated until the process exits.
- **Whisper RAM estimates ignore extra decoders:** `ModelInspector` / `estimatedPeakRam` sizes a Whisper model's decoder KV cache for one decoder. Temperature fallback (best of 5 by default) and `WhisperDecoding.BeamSearch` grow it to `decoders + 2` units of that cache, e.g. from about 84 MB to 587 MB on `large` with 5 decoders (README, "Memory and quantization"; #300).
- **Chat with images re-encodes them every turn:** a `LlamaEngine.chat` conversation that carries images starts a new session on each call, like `generate` with images, so every turn re-encodes its images and re-evaluates the whole prompt (#289).
- **Context shifting is not available everywhere:** M-RoPE vision models (Qwen2-VL and later) and recurrent or hybrid models (Mamba, RWKV, Jamba, Granite-H, LFM2) cannot shift (`LlamaEngine.supportsContextShift` is `false`), and a session holding images does not shift either: with a `ContextShift` their generations still end with `StopReason.CONTEXT_FULL` (#290).
- **Prompt reuse on recurrent and hybrid models only extends the session:** the memory of a recurrent or hybrid model (Mamba, RWKV, Jamba, Granite-H, LFM2, Qwen3.5) keeps no state per position, so `GenerationOptions.reusePromptCache` reuses its session only when the new prompt extends all of it; a prompt that diverges earlier (another suffix after a shared prefix, or the same prompt again) clears the session and evaluates the whole prompt. To reuse a shared prefix, save it once (`score` the prefix, `saveSession`) and `restoreSession` it before each prompt (#388).
- **Encoded images have a size cap:** an encoded image (`LlamaImage`) whose header declares more than 16384 pixels per side or 8192 × 8192 pixels in all is rejected with `InvalidInputException` before decoding, so a few bytes cannot allocate gigabytes; downscale larger images first (#387).
- **Chat scope:** `LlamaEngine.chat` always opens a new assistant turn: continuing a partial assistant message ("prefill") and tool calls are not supported (#289).
- **Sampler history of image prompts:** the repetition penalties and DRY (`SamplerOptions`) see only the generated tokens of a prompt with images, not its text, since a multimodal prompt is evaluated in chunks without token ids (#298).
- **Mirostat v1 with few admissible tokens:** when a grammar or `-infinity` logit biases leave fewer candidates than llama.cpp's Mirostat v1 estimate reads (its 100 most likely tokens), the estimate degenerates (upstream computes `log(0/0)` and converts the resulting NaN cutoff to an integer, which C++ leaves undefined), so that step's truncation is unspecified, in practice usually the single most likely token; use `Mirostat.V2`, which has no such window, with grammars or bans (#298).
- **Diffusion on GPUs that cannot build some Vulkan pipelines** (e.g. Adreno 730, #231): only SD 2.x models (SD 2.1, SD-Turbo) compute on the GPU while loading, so only they fall back to the CPU at load; for other model families (SD 1.x, SDXL, SD3, Flux) `AUTO` / `GPU_VULKAN` load on Vulkan and the first generation throws `NativeFailureException`; reload with `CPU_ONLY` (#318).
- **Whisper language detection reads one window:** `WhisperEngine.detectLanguage` (and the detection of an `"auto"` transcription) only uses the first 30 s of the audio, and a stream with `"auto"` reports no language per turn: `TranscriptionEvent.CommittedSegment` carries none, so call `detectLanguage` on the turn's audio if you need it (#301).

## 0.3.0 — 2026-12-09

### New APIs

- **Chat with a list of messages** (#289): `LlamaEngine.chat(messages, options, chatOptions)` renders a conversation of
  `ChatMessage`s (`ChatRole.SYSTEM` / `USER` / `ASSISTANT`, in-memory images on `USER` messages) with the chat template
  stored in the model's GGUF and streams the reply as `Flow<TokenEvent>`, like `generate`. Replies stop on the model's
  end-of-turn token, which is not emitted, so no stop sequences or clean-up are needed, and each turn reuses the KV
  cache of the earlier ones: pass the whole conversation every time and the engine reuses the matching token prefix,
  so normally only the new turn is evaluated (templates that re-render earlier turns differently, e.g. Qwen3 dropping
  older `<think>` blocks, re-evaluate from the first mismatch). `chatText()`
  collects the reply, `formatChat()` returns the rendered prompt. Experimental (`@ExperimentalKggmlApi`).
- **Chat template choice and variables** (#289): `ChatOptions.template` selects the model's own template
  (`ChatTemplate.Model`, the default), a Jinja override (`ChatTemplate.Jinja(source)`) or one of llama.cpp's builtin
  formats (`ChatTemplate.Builtin("chatml")`, names from `LlamaEngine.builtinChatTemplates()`);
  `ChatOptions.enableThinking` switches reasoning models' thinking (`enable_thinking`) and
  `ChatOptions.templateVariablesJson` passes extra template variables. `LlamaEngine.chatTemplate` returns the GGUF's
  template. Templates run on llama.cpp's own Jinja engine, the one `llama-server` uses; a model without a template, a
  template error or invalid messages end the flow with `InvalidInputException` carrying the template's message.
  Experimental (`@ExperimentalKggmlApi`).
- **`@ExperimentalKggmlApi`** (#293): an opt-in marker for API that may still change. Using marked API is a compiler
  warning until you opt in with `@OptIn(ExperimentalKggmlApi::class)`; it may change or be removed in any minor
  release, with a CHANGELOG entry but no deprecation cycle. The README's new "Versioning and API stability" section
  describes the policy for stable, experimental and internal API, upstream updates and diagnostic strings.
- `DiffusionModelInfo.dimensionMultiple` (#304): the multiple the loaded model needs for `width` / `height` (64 for SD
  1.x / 2.x / XL, 8 or 16 for Flux, SD3 and other DiT models). The C ABI reports it as
  `kggml_diffusion_context_info.spatial_multiple`.
- **Per-device backend profiles** (#315): `BackendConfig.useDeviceProfile` (default `true`) lets engines fill the
  settings you leave on automatic (`backend = AUTO`, `cpuThreads = AUTO_THREADS`, `useFlashAttention = null`) from
  Kggml's measured profile for the device it runs on. Profiles come from benchmarking real devices and only ever pick a
  configuration that produced correct output. Settings you pass explicitly are never changed, and `engine.backendConfig`
  shows what was applied.
- **Teacher-forced token scoring** (#347): `LlamaEngine.score(tokens, firstScored, topK, queries)` (experimental) evaluates a token sequence in one pass and returns, for every position from `firstScored` on, the log-probability of the token that follows, the `topK` most likely tokens with their log-probabilities, and the log-probabilities of any token ids you ask about (`TokenScores`). Use it to compute perplexity, compare two models' or backends' distributions (KL divergence), or rank candidate continuations without sampling. The scored tokens become the session, so a following `generate` whose prompt starts with them reuses their KV cache. Native: `kggml_llama_score()` in `kggml_llama.h`.

### Fixes

- **Diffusion sizes the model cannot produce fail at once** (#304): `DiffusionEngine.generate()` / `generateImage()`
  throw `IllegalArgumentException` for a `width` / `height` that is not a multiple of `modelInfo.dimensionMultiple`,
  before any native work. Before, a size such as 520×520 on an SD 1.x model ran the whole generation and then failed
  with `NativeFailureException` ("returned 576x576x3, expected 520x520x3"). `kggml_diffusion_generate()` returns
  `KGGML_STATUS_INVALID_ARGUMENT` for such sizes too.
- **llama on Android OpenCL** (#312, #339): `BackendConfig.DEFAULT` runs llama on the CPU on a Galaxy S22+ (the device
  profile picks `CPU_ONLY`), and so does Android's `AUTO` policy. When `AUTO` reaches that policy (no device profile,
  or `useDeviceProfile = false`) with a GPU available, its logged `backendFallbackReason` now says why: OpenCL is slower
  there (#245), and its Adreno kernel fix (#343) is not yet verified on a device. Qwen2.5-0.5B's greedy text on
  `GPU_OPENCL` leaving the CPU's early on an Adreno 730, first reported as wrong output, turned out to be a near-tie
  (two candidates within 0.04 logits) that backends round differently; its token distribution matches the CPU's as
  closely as another CPU kernel's. That was measured on upstream builds at Kggml's pins (without Kggml's OpenCL
  patches, against another CPU variant); the comparison on a Kggml build is still pending, so `GPU_OPENCL` is not yet
  verified in Kggml (see the known limitations). An explicit `GPU_OPENCL` request is still honoured.
- **Diffusion on Android OpenCL no longer aborts during model load** (#317): `DiffusionEngine` with an explicit `GPU_OPENCL` killed the process with `SIGABRT` inside the constructor on an Adreno 730 (SD-Turbo Q8_0), because stable-diffusion.cpp uploads weights from several threads and ggml's OpenCL weight repack is not thread-safe. Uploads into the OpenCL backend are now serialized, and an OpenCL error while uploading or reading tensors fails the operation instead of aborting: a diffusion load then falls back to the CPU with `backendFallbackReason` naming the failed call.
- **ggml errors reach logcat during a diffusion load** (#317): stable-diffusion.cpp no longer resets ggml's logger while a model loads, so ggml's error lines (e.g. a failed OpenCL call) are written to logcat at ERROR priority (tag `ggml`) as they happen, and on Android a ggml abort message is written to logcat at FATAL priority before the process ends.
- **`DiffusionEngine` falls back to the CPU when the GPU fails while an SD 2.x model loads** (#318): SD 2.x models (SD 2.1, SD-Turbo) run a small UNet pass on the backend during the load, and on GPUs whose Vulkan driver cannot build some compute pipelines (Adreno 730: `createComputePipeline: ErrorUnknown`) the load threw `ModelLoadException` ("could not parse the model") with `AUTO` and `GPU_VULKAN`. Such a failure is now an unavailable backend: the engine loads on the CPU with the driver error in `backendFallbackReason`, or throws `BackendUnavailableException` with `allowBackendFallback = false`. "could not parse the model" now appears only for real parse errors; other load failures on the CPU read "failed while loading the model". Other model families still load on Vulkan there and fail their first generation (`docs/KNOWN_LIMITATIONS.md`).
- **The Linux desktop natives load on Ubuntu 22.04 and newer again** (#329): the `linux-x86_64` and `linux-aarch64` libraries in the `kggml-runtime` and `kggml-runtime-vulkan` jars are built against glibc 2.35 and GCC 12's libstdc++ instead of the build runner's own glibc. In 0.2.0 they needed glibc 2.43, so `KggmlRuntime` failed to load on Ubuntu 24.04, Debian 12 and other current distributions.
- **llama on Android OpenCL** (#343): on an Adreno 730, two Adreno image kernels of ggml's OpenCL backend
  (`kernel_mul_mat_f16_f32_l4_x8_gqa_r4_img`, `kernel_mul_mat_f16_f32_l4_x8_gqa4_img`) give wrong results for the
  single-token decode attention products (KQ) of head dim 128 with a GQA ratio of 4 or 8, as ggml's `test-backend-ops`
  shows. Models with that shape (Llama 3.1 8B, Mistral 7B and similar), decoding on `GPU_OPENCL` with flash attention
  off, are potentially affected. `kggml-runtime-opencl` now turns both kernels off, so those products use the generic
  matrix-multiply path.
- **The API reference shows its version** (#313): <https://donfuldauer.github.io/kggml/> names the release it
  documents next to the title, and a version dropdown (defaulting to the newest release) opens the same page in any
  earlier release that has an API reference (0.2.0 onward).

### Security

- **Chat templates run under an execution budget** (#335): the Jinja engine that renders a model's chat template now
  meters its work (execution steps, string bytes, list / dict entries and a deadline of 10 seconds, longer for long
  conversations) while `LlamaEngine.chat` / `chatText` / `formatChat` load and render it. A template from an untrusted
  GGUF that loops for too long or builds huge values fails with `InvalidInputException` ("the chat template exceeded
  its execution budget ...") instead of holding the engine thread, which cancelling could not interrupt. The limits
  are far above what real templates use and grow with the conversation, so ordinary chats are unaffected. Chat
  templates are new in this release: no published version is affected.

### Performance

- **llama.cpp on an iPhone 13 and a Galaxy S22+ (Snapdragon 8 Gen 1)** (#315): the default configuration now runs
  llama models on the CPU with flash attention off (iPhone 13: 2 threads, 1.4× faster over five models than Metal,
  which drifted for Qwen2.5 Q4_K_M; S22+: 4 threads, as fast as before; its benchmark counted Qwen2.5 with flash attention
  on as wrong, which #311 traced to a near-tie token rounded differently by the two attention paths).

### Platforms & distribution

- **Kggml-branded API reference**: <https://donfuldauer.github.io/kggml/> and every module's `-javadoc.jar` show the
  Kggml logo (switching with the light / dark theme toggle), its orange accent colour, Kggml favicons (SVG, PNG and an
  Apple touch icon), a footer with the license and a link to the repository, and link previews with the Kggml image.
  The older releases in the version dropdown get the new logo, colours and favicon too.
- **iOS and macOS native code now comes with the Kotlin dependency** (#285): the Apple klibs of `kggml-runtime` and
  each engine carry their native code as static libraries, so adding `com.donfuldauer:kggml-whisper` (through
  `kggml-bom`) to a shared module is enough to build an iOS app and run `iosSimulatorArm64Test`, like on Android and
  the desktop. There is no xcframework download, Swift package, "Embed & Sign" step or `-F` search path any more.
- The dynamic xcframeworks (`GgmlRuntime`, `KggmlWhisper`, `KggmlLlama`, `KggmlDiffusion`), their zips and
  `SHA256SUMS` on GitHub releases, the root `Package.swift` with its `swiftpm/v<version>` branches and the nightly
  `snapshot-<x.y.z>` pre-releases are gone (#285): nightly snapshots on the Central Portal are complete on their own.
- **One ggml per app** (#285): an app must not ship another copy of ggml, whisper.cpp, llama.cpp or
  stable-diffusion.cpp next to Kggml. A second static copy now fails the link with duplicate-symbol errors, and
  `kggml-runtime` logs a warning once per library when another ggml is loaded dynamically in the process (README,
  "One ggml per app").
- Apple apps and Kotlin frameworks get larger: each binary that uses Kggml (an app and each of its extensions) carries
  its own copy of ggml (#285).
- `libkggml_llama` now also contains llama.cpp's Jinja template engine and the nlohmann/json library it uses (#289),
  all hidden inside the library. `kggml-whisper`-only apps are unaffected.
- **Documented Linux baseline for the JVM jars** (#329): glibc 2.35+ with GCC 12's libstdc++ or newer (Ubuntu 22.04, Debian 12, Fedora 36 or later). Every release checks that no shipped Linux library needs more.
- **Kotlin/Native macOS for every module** (#93): `kggml-whisper`, `kggml-llama`, `kggml-diffusion`, `kggml-model-manager` and the GPU add-ons (no-ops there) now publish a `macosArm64` klib next to `kggml-core-api` and `kggml-runtime`, so a Kotlin/Native macOS app or command-line tool on Apple silicon (macOS 13.3+) uses the engines with the same dependencies as on iOS. The klibs carry the native code as static libraries with one ggml: CPU (Accelerate / NEON), Metal, and Core ML for the Whisper encoder with the same Metal → CPU fallback as on iOS. `WhisperEngine.observeAppLifecycle` and `IosMemoryPressureObserver` stay iOS-only; on macOS feed a `ManualMemoryPressureObserver` yourself.

### Upgrading

- iOS / macOS apps (#285), when moving from 0.2.0:
  1. Remove the `downloadKggmlXcframeworks` / `fetchKggmlXcframeworks` Gradle helper, its zip URLs and SHA-256s, and
     the `-F` / `-rpath` linker options for Kotlin test executables.
  2. Remove the Kggml Swift package (the `Package.swift` dependency or the `swiftpm/v<version>` pin) from the Xcode
     project.
  3. In the app target, remove `GgmlRuntime`, `KggmlWhisper`, `KggmlLlama` and `KggmlDiffusion` from "Link Binary
     With Libraries" and "Embed Frameworks".
  4. Keep only the Kotlin framework your shared module builds (`embedAndSignAppleFrameworkForXcode`). The native code
     now comes with the Kotlin dependency. A static Kotlin framework (`isStatic = true`) also needs the system
     frameworks it uses in the app target's "Other Linker Flags": `-lc++ -framework Metal -framework MetalKit
     -framework Accelerate -framework Foundation`, plus `-framework CoreML` with `kggml-whisper`. Clean the build
     folder once.
  5. Make sure the app contains no other copy of ggml, whisper.cpp, llama.cpp or stable-diffusion.cpp (README, "One
     ggml per app").
  6. Nightly `snapshot-<x.y.z>` pre-releases with xcframeworks no longer exist; snapshots on the Central Portal are
     complete.
- These APIs are now marked `@ExperimentalKggmlApi` (#293), and using them without `@OptIn(ExperimentalKggmlApi::class)`
  is a compiler warning (an error if you build with warnings as errors):
  - `ComputeBackend.GPU_VULKAN`, `ComputeBackend.GPU_OPENCL`, `KggmlRuntimeVulkan` and `KggmlRuntimeOpenCL`;
  - vision input: `LlamaImage`, the `LlamaEngine.generate` / `generateText` overloads that take images,
    `LlamaEngine.supportsVision`, `LlamaEngine.MEDIA_MARKER`, and reading `LlamaEngineOptions.projectorPath`,
    `imageMinTokens` and `imageMaxTokens`;
  - `LlamaEngine.saveSession()` and `restoreSession()`;
  - `DiffusionModelFiles`, the `DiffusionEngine(model: DiffusionModelFiles, ...)` factory and `DiffusionEngine.model`
    (the `DiffusionEngine(modelPath)` factory stays stable);
  - `InferenceEngine.backendFallbackReason` (and the engines' overrides) and `KggmlRuntime.unavailableReason`.

  Nothing else changes: binaries compiled against 0.2.0 keep working. Add `@OptIn(ExperimentalKggmlApi::class)` where
  you use them, or opt in module-wide (`languageSettings.optIn("com.donfuldauer.kggml.core.ExperimentalKggmlApi")`).
  A `when` over `ComputeBackend` that names `GPU_VULKAN` or `GPU_OPENCL` needs the opt-in, with or without an `else`
  branch; an exhaustive `when` that names neither (it covers them with `else`) does not.
- C callers of `kggml_diffusion_context_get_info()` (#304): `kggml_diffusion_context_info` gained a trailing
  `int32_t spatial_multiple` field, so code built against the old header must be recompiled. Kotlin users are not
  affected (`DiffusionModelInfo`'s previous constructor and `copy` signatures are kept).
- Diffusion sizes that are multiples of 8 but not of the model's `dimensionMultiple` now throw at the call instead of
  failing after the generation (#304): round sizes to `modelInfo.dimensionMultiple`.
- `BackendConfig` has a new constructor and `copy` parameter, `useDeviceProfile` (#315). Source code compiles
  unchanged; code compiled against 0.2.0 that calls the `BackendConfig` constructor or `copy` must be recompiled.
- On devices with a profile (so far a Galaxy S22+ and an iPhone 13, for `LlamaEngine`), `BackendConfig.DEFAULT` no
  longer resolves to the automatic choice (#315): the iPhone 13 runs llama on the CPU instead of Metal, and both phones
  with flash attention off. To keep the previous automatic choice, pass `BackendConfig(useDeviceProfile =
  false)`; to choose a backend yourself, set `backend`.
- **`kggml-runtime-opencl`** (#343): the two Adreno KQ GQA image kernels are now off by default (upstream ggml turns
  them on). To turn them back on, set `GGML_OPENCL_MM_KQ_GQA_R4_IMG=1` (GQA ratio 4) and / or
  `GGML_OPENCL_MM_KQ_GQA_IMG=1` (ratio 8) in the process environment before the first OpenCL graph runs.
- `WhisperEngine.observeAppLifecycle` is unchanged but stays iOS-only (#93): its ABI dump entry is now marked for the iOS targets, since `kggml-whisper` also compiles for `macosArm64`. Call it from your `iosMain` source set, not from a shared `appleMain` that you also build for macOS.

### Internal

- **Reproducible benchmark suite** (#288): `scripts/ci/benchmark.py` measures model load time, whisper real-time factor,
  llama time to first token and prefill / decode tokens per second, diffusion generation time and peak RSS through the
  public engine APIs on pinned models whose checksums are verified, and a nightly `benchmarks.yml` run keeps a
  per-runner history that flags regressions. Performance claims in these release notes can now be re-measured
  (`benchmarks/README.md`).
- The showcase's LLM screen chats through `chat` (#289): it no longer guesses a prompt format from the model's file
  name, and shows whether the model brings its own chat template (a model without one chats with ChatML). Chat
  templates are covered by a new libFuzzer target seeded with llama.cpp's reference templates.
- **The samples build against the checkout on `main` and against Maven Central at release tags** (#305): on `main`
  and development branches the standalone samples include the Kggml checkout as a Gradle composite build (no Maven
  local publish), and a library change that breaks a sample fails its own pull request (`compileAllTargets`). At a
  release tag, `git checkout v<version>` then `./gradlew run` in a sample builds against that release from Maven
  Central; `samples-at-tag.yml` checks it after every release. `-Pkggml.sdk=checkout|central` (or `KGGML_SDK`)
  overrides the choice (`samples/README.md`).
- **Flash attention on the CPU is correct for Qwen2 models** (#311): the Galaxy S22+ benchmark report of Qwen2.5-0.5B generating different tokens with flash attention on was a near-tie greedy token that the two attention paths round differently, not a kernel fault (reproduced bit-exactly in emulation on the Android armv8.6 and armv8.0 CPU builds, where an F32 KV cache agrees with flash attention on). A native test now checks that flash attention on and off give logits that agree within a tight tolerance (0.2 % of the logit range) on the CPU for a Qwen2-architecture model across every ggml CPU attention kernel, and the device benchmark uses flash attention on (the CPU default and the more precise path) as its correctness reference. The `LlamaEngine` documentation explains why greedy output can differ between the two settings.
- **Device benchmark harness** (#315): `:kggml-benchmark` measures every `BackendConfig` candidate per engine on pinned
  models, checks it against the CPU reference, and runs on Android and iOS phones exactly as Sauce Labs real devices do
  (`kggml-benchmark/RUNBOOK.md`); `scripts/bench/aggregate_profiles.py` turns the committed reports into the profiles,
  and `device-benchmarks.yml` checks the harness on an emulator and a simulator. Reports record the Kggml version, the
  ggml / llama.cpp / whisper.cpp pins and the device's GPU (and on Android its CPU clusters); each profile entry records the runs, versions
  and device it was measured with (`measuredWith`).
- The on-device benchmark judges llama backends by the KL divergence of their next-token distribution from the CPU reference and the change in perplexity of the reference's tokens, with top-1 agreement kept as a floor for broken kernels (#347). A near-tie that flips the greedy token no longer reads like a wrong answer. `collect_results.py` and the device-profile aggregator apply the same rules, and reports from before this change keep the top-1 agreement rule.

### Known limitations

- **PowerVR Vulkan exclusion:** Imagination PowerVR GPUs (e.g., Pixel 10/11 Tensor) are excluded from Vulkan by default and fall back to CPU (`KGGML_VULKAN_ALLOW_POWERVR=1` overrides); `backendFallbackReason` says so.
- **Desktop Vulkan:** `kggml-runtime-vulkan` ships desktop modules for `linux-x86_64` and `windows-x86_64` only (no `linux-aarch64` / `windows-aarch64`; Apple platforms use Metal).
- **One ggml per app:** an app cannot ship another copy of ggml, whisper.cpp, llama.cpp or stable-diffusion.cpp next to Kggml. A second static copy fails the Apple link and a second dynamic copy is warned about at runtime, but a static library that only calls ggml links against Kggml's copy undetected, and copies built with hidden symbols are not seen (#285; README, "One ggml per app").
- **No Swift-only distribution:** the Apple native code ships only inside the Kotlin klibs; there is no Swift package or xcframework for apps without a Kotlin shared module (#285).
- **Android GPU `AUTO` policies** (#245) are based on Galaxy S22+ measurements; per-quantization device benchmarks are still pending.
- **llama on Android OpenCL is not yet verified on a Kggml build:** on a Galaxy S22+ (Adreno 730), Qwen2.5-0.5B's greedy text on `GPU_OPENCL` differs from the CPU's at a near-tie (its third token, 0.04 logits apart), as any two backends may; its distribution matches the CPU's as closely as another CPU kernel's (KL divergence 0.0036, top-1 agreement 96.7 %). That was measured on upstream builds at Kggml's pins, without Kggml's OpenCL patches and against a different CPU variant; the teacher-forced benchmark on a Kggml build is pending (#339). `AUTO` uses the CPU for llama on Android, so only explicit requests are affected.
- **OpenCL errors outside a tensor transfer still abort:** ggml's OpenCL backend reports a failed OpenCL call while uploading or reading tensors as an error Kggml can handle (a diffusion load falls back to the CPU, #317), but a failed call during graph compute, or another `GGML_ASSERT` in the backend, still ends the process; on Android its message is logged at FATAL priority (tag `ggml`) first. A failed transfer may also leave that one tensor's temporary OpenCL buffer allocated until the process exits.
- **Chat with images re-encodes them every turn:** a `LlamaEngine.chat` conversation that carries images starts a new session on each call, like `generate` with images, so every turn re-encodes its images and re-evaluates the whole prompt (#289).
- **Chat scope:** `LlamaEngine.chat` always opens a new assistant turn: continuing a partial assistant message ("prefill") and tool calls are not supported (#289).
- **Diffusion on GPUs that cannot build some Vulkan pipelines** (e.g. Adreno 730, #231): only SD 2.x models (SD 2.1, SD-Turbo) compute on the GPU while loading, so only they fall back to the CPU at load; for other model families (SD 1.x, SDXL, SD3, Flux) `AUTO` / `GPU_VULKAN` load on Vulkan and the first generation throws `NativeFailureException`; reload with `CPU_ONLY` (#318).

## 0.2.0 — 2026-12-05

`0.2.0` is about **running on real devices reliably**: GPU problems now fall back to the CPU at load time instead of
aborting, every engine tells you *why* it is not on the GPU, Android and iOS pick the fastest CPU code for the device
at run time, first loads on iPhone no longer compile Metal shaders, and Windows x64 desktop gets Vulkan. It also adds a
Swift package for the xcframeworks, a published API reference, and API/ABI compatibility checks ahead of `1.0.0`.

### New APIs

- **Why an engine is not on the GPU** (#244): every `InferenceEngine` now reports `backendFallbackReason` (`null` when it runs on the backend you asked for, otherwise e.g. `PowerVR excluded (set KGGML_VULKAN_ALLOW_POWERVR=1 to allow): ...`) and `activeDeviceName` (e.g. `Adreno (TM) 730`). `KggmlRuntime.unavailableReason(backend)` and `KggmlRuntime.deviceNames(backend)` expose the same per backend, and each fallback is logged once as a `kggml` line.
- **`closeAndAwait()`** (#240): a suspending close that returns only once the engine's native memory has been released. `close()` still schedules the release on the engine thread and returns immediately.
- **Per-engine flash-attention default** (#158): `BackendConfig.useFlashAttention` is now `Boolean?`; `null` (the default) uses each engine's default: **on for Whisper** (about 2× faster on mobile CPUs, identical text), auto for Llama, off for Diffusion.
- **Native logs on logcat** (#220): on Android, ggml / engine logs and native `stderr` are forwarded to logcat.

### Fixes

- **Load-time GPU warm-up** (#219, #223): Llama, Diffusion and Whisper GPU contexts prove at load that the backend can build its compute pipelines; a driver that cannot (e.g. Vulkan `createComputePipeline: ErrorUnknown` on Adreno 730) makes the engine fall back to the CPU at load instead of failing mid-inference.
- **Allocation failures are errors, not crashes** (#274, #276): a weight / GPU buffer that cannot be allocated now fails the model load with a typed `InferenceException` in Whisper, Llama (incl. the `libmtmd` projector) and Diffusion instead of a `GGML_ASSERT` abort.
- **Diffusion on Metal** (#239): nil Metal buffers fail cleanly, and the Metal memory budget is checked at load.
- **Diffusion on OpenCL** (#238): OpenCL is kept out of `AUTO` on Android, and an op the OpenCL backend cannot run fails the call instead of aborting.
- **iOS simulator** (#242): Metal is reported unavailable in the simulator (its device reports a zero working set, which crashed Whisper and corrupted Llama output), so `AUTO` uses the CPU there.
- **Vulkan / OpenCL**: Vulkan-Hpp dispatcher initialised with the logical device (#157); lazy OpenCL backend context in ggml's buffer-type callbacks (#156); Adreno quantized-matmul tile fix (#219, #231).
- **JNI**: no JNI critical region is held across Whisper / Llama inference any more, so inference no longer blocks the process's garbage collector on Android (#218).

### Performance

- **Android arm64 CPU variants** (#159): every ggml CPU variant ships as a `GGML_BACKEND_DL` module and the best one is loaded at run time: i8mm / SVE2 / SME kernels on newer phones (5–8 % faster on a Galaxy S22+), and no more `SIGILL` on ARMv8.0/8.1 cores (Cortex-A53/A57/A72/A73).
- **iOS CPU variants** (#161): FP16, dot-product and int8-matmul kernels on A11/A13/A15+ chosen at run time over an ARMv8.0 baseline, so A9/A10 iPads stay supported.
- **Precompiled, lazily loaded Metal libraries** (#243): the first engine load on a fresh iPhone install no longer spends ~13 s compiling shader source on the device (even with `CPU_ONLY`); Metal kernels are precompiled at build time and loaded only when Metal is used.
- **Android `AUTO` policies** (#160, #245): Whisper and Llama `AUTO` resolve to the CPU on Android (measured faster than OpenCL on Adreno, without the first-load kernel compile). Explicit `GPU_OPENCL` / `GPU_VULKAN` requests still use the GPU. OpenCL kernels are cached in the app's cache directory.
- **`AUTO_THREADS`** (#241): counts only physical cores within 75 % of the top capacity tier, capped at 4 (e.g. Tensor G6 now uses 4 cores instead of 7).
- **`PlatformLock`** (#149): replaces the spin lock and hints the abort-gate spin.

### Platforms & distribution

- **Windows x64 desktop Vulkan** (#92): `kggml-runtime-vulkan` now ships `ggml-vulkan.dll`; `GPU_VULKAN` works and `AUTO` picks it when a Vulkan driver is present.
- **Swift Package Manager** (#162): the root `Package.swift` exposes `GgmlRuntime`, `KggmlWhisper`, `KggmlLlama` and `KggmlDiffusion` binary targets for the latest release; each release is pinned by the branch `swiftpm/v<version>`. The README also has a Gradle helper that downloads, verifies and links the xcframeworks for Kotlin/Native test executables.
- **API reference** (#153): Dokka KDoc for every module, published to GitHub Pages at <https://donfuldauer.github.io/kggml/>, plus HTML javadoc jars on Maven Central.
- **Nightly snapshots** (#199, #235): `-SNAPSHOT` builds of `main` are published to the Central Portal snapshot repository, with their iOS xcframeworks on the rolling `snapshot-<version>` pre-release.
- **SBOMs**: a CycloneDX SBOM per module is attached to each release (`*.cdx.json`).
- **Minimum consumer Kotlin version** (#246): stated per platform in the README (2.4.0 for Android / JVM, 2.5.0 for iOS / macOS).
- **Sample apps** (#134, #280): the showcase and `whisper-only-minimal` are standalone projects built against the published BOM; the showcase displays fallback reasons and active GPU names.
- **whisper.cpp** bumped to `v1.9.6-184-g19788774` (#163).

### Upgrading

All other changes are additive. From this release on, `kggml-*/api/` holds the Kotlin ABI dumps and `kggml-*/native/abi/` the exported C symbols, checked on every pull request (#150).

- `BackendConfig.useFlashAttention` is `Boolean?` instead of `Boolean` (#158). Code that reads it as `Boolean` must handle `null`; leaving it unset now enables flash attention for Whisper.
- Accidental public API removed (#187): the Whisper streaming building blocks (`OverflowPolicy`, `PcmRingBuffer`, `VadState`, `TurnEndReason`, `SpeechTurn`, `VadTurnDetector`, `WindowFloor`) are now `internal` (`VadConfig` stays public); `SerialDispatcherFactory` and `SerialExecutor` in `kggml-core-api` are now `@InternalKggmlApi` (#144, opt-in required).
- `kggml-model-manager`'s JVM/Android file facade class is renamed from `Platform_jvmCommonKt` to `ModelPlatform` (only matters to Java callers; Kotlin call sites are unchanged).
- `WhisperEngine` and `LlamaEngine` with `ComputeBackend.AUTO` now run on the CPU on Android; request `GPU_OPENCL` / `GPU_VULKAN` explicitly to keep the previous behaviour.

### Internal

- Kotlin warnings as errors and the unused-return-value checker in full mode for library code (#140, #195).
- ktlint, Detekt, Android Lint, Konsist architecture rules and dependency analysis (#141, #204).
- First-party native warnings as errors, clang-tidy, clang-format and gersemi (#139, #142, #204).
- Hardened binaries (stack protector, FORTIFY, RELRO, CET / PAC+BTI, `/guard:cf`) with audits (#204).
- ASan/UBSan and TSan builds of the native suites, and libFuzzer targets for Whisper PCM and Llama grammars, KV-cache state restore and images (#138, #151, #204).
- CheckJNI on every native `jvmTest` (#204); Kover coverage with ratcheting floors (#148).
- CodeQL, OSV, OpenSSF Scorecard and a Best Practices badge; automated, tag-driven releases (#200).

### Known limitations

- **PowerVR Vulkan exclusion:** Imagination PowerVR GPUs (e.g., Pixel 10/11 Tensor) are excluded from Vulkan by default and fall back to CPU (`KGGML_VULKAN_ALLOW_POWERVR=1` overrides); `backendFallbackReason` says so.
- **Desktop Vulkan:** `kggml-runtime-vulkan` ships desktop modules for `linux-x86_64` and `windows-x86_64` only (no `linux-aarch64` / `windows-aarch64`; Apple platforms use Metal).
- **Kotlin/Native macOS:** `macosArm64` is published for `kggml-core-api` and `kggml-runtime`; the engines and the model manager follow in #93.
- **Android GPU `AUTO` policies** (#245) are based on Galaxy S22+ measurements; per-quantization device benchmarks are still pending.

## 0.1.0 — 2026-11-28

Initial **pre-1.0** release: a modular on-device AI SDK for Kotlin Multiplatform wrapping `ggml` (`whisper.cpp`,
`llama.cpp` + `libmtmd`, and `stable-diffusion.cpp`) across Android, iOS, macOS and JVM Desktop.

### New APIs

- `kggml-core-api`: `InferenceEngine` (`AutoCloseable`), `ComputeBackend`, `BackendConfig`, `TranscriptionEvent`, `TokenEvent`, the `InferenceException` hierarchy and `MemoryPressureObserver`.
- `WhisperEngine`: one-shot and live streaming transcription with a native resampler and VAD, the iOS Core ML encoder and CPU-only background safety.
- `LlamaEngine`: streaming generation, GBNF / JSON Schema grammars, KV-cache sessions, embeddings and in-memory VLM prompts through `libmtmd`.
- `DiffusionEngine`: SD 1.x / 2.x / XL / Flux / SD 3.5 image generation with step progress and cancellation.
- `kggml-model-manager`: resumable HTTP Range downloads, SHA-256 verification, a GGUF/Whisper header RAM estimator and memory-pressure cache eviction.

### Platforms & distribution

- Every coordinate on Maven Central, aligned by `com.donfuldauer:kggml-bom`.
- Shared `ggml` runtime: CPU everywhere, Metal on Apple; Android AAR (`arm64-v8a`, `x86_64`), JVM jar (`linux-x86_64`, `linux-aarch64`, `windows-x86_64`, `windows-aarch64`, `macos-aarch64`), iOS and `macosArm64`.
- Optional GPU add-ons: Vulkan (Android API 28+, desktop Linux x86_64) and OpenCL (Android, Adreno, API 28+).
- Prebuilt dynamic XCFrameworks (`GgmlRuntime`, `KggmlWhisper`, `KggmlLlama`, `KggmlDiffusion`) attached to the GitHub release with `SHA256SUMS`.

### Known limitations

- **PowerVR Vulkan exclusion:** Imagination PowerVR GPUs (e.g., Pixel 10/11 Tensor) are excluded from Vulkan by default and fall back to CPU (`KGGML_VULKAN_ALLOW_POWERVR=1` overrides).
- **Desktop Vulkan:** `kggml-runtime-vulkan` ships a desktop module for `linux-x86_64` only; Windows desktop Vulkan is tracked in #92.
- **Kotlin/Native macOS:** `macosArm64` is published for `kggml-core-api` and `kggml-runtime`; engine targets follow in #93.
