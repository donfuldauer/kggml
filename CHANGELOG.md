# Changelog

Every release of Kggml (`com.donfuldauer`), newest first. Changes that are merged but not released yet are the
fragments in [`changelog.d/`](changelog.d/README.md); the release pull request folds them into a new section here,
and its GitHub release notes are rendered from that section ([`docs/RELEASING.md`](docs/RELEASING.md#release-notes)).
Issue and pull request numbers (#123) refer to this repository.

## 0.7.0 — 2026-12-31

### New APIs

- **`GgmlType.Q1_0`, `Q2_0` and `F8_E4M3` (`:kggml-model-manager`):** GGUF and Whisper files with these tensor types of the bundled ggml are now parsed, named and counted in RAM estimates.
- **`FileSink.sync()`** (#539, experimental, `:kggml-model-manager`): waits until a file's bytes are on the storage device. The built-in file systems implement it; a custom `ModelFileSystem` on real storage should override it, since the default only flushes.
- **Text-to-speech** (#414, experimental): `SpeechSynthesizer` in `kggml-llama-multimodal` speaks text with Kokoro
  (54 voices) or Pocket TTS models and streams mono PCM as a `Flow<FloatArray>`, sentence by sentence, on Android, iOS,
  macOS and the desktop. Pocket TTS models that support it can speak with the voice of a recording
  (`SpeakerReference`). It needs no `LlamaEngine`, and cancelling the collector stops the model.
- **Several engines on one loaded model** (#415, experimental): `LlamaModel(path, backendConfig, options)` loads the weights, projector and LoRA adapters once, and `LlamaModel.newEngine(contextConfig, kvCache, draftModel, cpuThreads)` creates `LlamaEngine`s on them, each with its own session, LoRA scales and thread, for the memory of a context instead of another copy of the model. The weights are freed once the model and all its engines are closed.
- **RAM estimate for a shared model** (#415, experimental, `:kggml-model-manager`): `sharedModelPeakRam(engines)` combines the estimates of several engines on one model, counting its weights once.
- **Reranking** (#416, experimental): `LlamaEngine.rerank(query, documents, topN)` scores documents against a query with a cross-encoder reranker GGUF (BGE, Jina, Qwen3 rerankers) and returns `RerankResult(index, score)`, most relevant first, with the scores of llama.cpp's server. `LlamaModelInfo.isReranker` tells whether a model supports it and `classifierLabels` names its outputs. In the C ABI: `KGGML_LLAMA_POOLING_RANK`, `kggml_llama_model_is_reranker()`, `kggml_llama_rerank_tokenize()`, `kggml_llama_model_n_classifier_labels()` and `kggml_llama_model_classifier_label()`.
- **Batched embeddings** (#417, experimental): `LlamaEngine.embed(texts)` embeds a list of texts several per batch instead of one per call, for indexing document collections. `LlamaContextConfig.embeddingContextLength` (tokens) and the new `embeddingMaxSequences` (texts, default 64) limit a batch. In the C ABI: `kggml_llama_embed_batch()`.
- **Models from a file descriptor or memory** (#418, experimental): `WhisperEngine`, `LlamaEngine` and `LlamaModel` load from a `ModelSource`: a path, a byte range of an open file descriptor, or a `ByteArray`. On Android, `AssetFileDescriptor.toModelSource()` and `ParcelFileDescriptor.toModelSource()` load an uncompressed asset or a picked document without copying it to a file first.
- **Header inspection of the same sources** (#418, experimental, `:kggml-model-manager`): `ModelInspector.inspect(ModelSource)`.
- **ControlNet for diffusion** (#419, experimental): `DiffusionModelFiles(controlNetPath = …)` loads a ControlNet for an SD 1.x, 2.x or XL model, and `DiffusionGenerationParams(control = DiffusionControl(image, strength))` makes the picture follow the structure of a control image (edges, a sketch, a depth map, a pose). It combines with image-to-image, LoRAs, previews and batches. `DiffusionEngineOptions(keepControlNetOnCpu = true)` keeps the ControlNet out of GPU memory. A `control` without a loaded ControlNet throws `InvalidInputException`; a ControlNet that does not fit the model fails the load with `ModelLoadException`.
- **Canny edges** (#419, experimental): `DiffusionImages.cannyEdges(image)` makes the control image of a Canny ControlNet from any RGB picture, without an engine or model.
- C ABI (#419): `kggml_diffusion_context_params` gained `control_net_path` and `keep_control_net_on_cpu`, `kggml_diffusion_generate_params` gained `control_image` and `control_strength` (all appended; initialise the structs with their `*_default_params()`), and `kggml_diffusion_canny_edges()` is new.
- **Video input for vision-language models** (#420, experimental): `LlamaVideo.Frames(frames, fps)` passes the RGB
  frames of a video to `LlamaEngine.generate(prompt, media)` or `ChatMessage.media`, with the `kggml-llama-multimodal`
  add-on. The frames are sampled and timestamped as the model expects, and Qwen-VL and LFM3-VL models encode them in
  pairs at the token cost of one image. `LlamaEngine.supportsVideo` tells whether the loaded projector takes video. The
  app decodes the video itself: no codec is bundled.
- C ABI of the add-on: `kggml_llama_mtmd_tokenize_media()` takes `KGGML_LLAMA_MEDIA_VIDEO_RGB` items, whose data is a
  `kggml_llama_video` (#420).
- **Several generations at once** (#421, experimental): with `LlamaContextConfig.maxSequences`, `LlamaEngine.generateBatch(prompts)` answers several prompts in one context, decoding one token of each per step, and `generateContinuations(prompt, count)` gives several continuations of one prompt that is evaluated only once. Events arrive as `BatchTokenEvent(sequence, event)`; `generateTextBatch` and `generateTextContinuations` return the finished texts. In the C ABI: `kggml_llama_decode_batch()` and `kggml_llama_memory_seq_cp()`.
- **Several images per diffusion call** (#422, experimental): `DiffusionGenerationParams(count = n)` makes up to 16 variations in one generation, encoding the prompt and applying the LoRAs once; image `i` uses `seed + i`. `DiffusionEngine.generate` emits each as `DiffusionEvent.ImageReady(index, seed, image)` when it is decoded, `Completed.images` has them all, and the new `DiffusionEngine.generateImages` returns them as a list. `DiffusionEvent.Progress` and `Preview` name the image being worked on (`imageIndex`).
- C ABI (#422): `kggml_diffusion_generate_params` gained `batch_count` and `image_cb` (appended; initialise it with `kggml_diffusion_generate_default_params()`), and `kggml_diffusion_progress_image_index()` is new.
- **Step caches for diffusion** (#423, experimental): `DiffusionGenerationParams(cache = DiffusionCache(mode))` skips part of the model runs of a generation for a slightly different picture: `UCACHE` for SD 1.x / 2.x / XL, `EASYCACHE` and `DBCACHE` for DiT models (SD 3.5, Flux, ...), `SPECTRUM` for both. `DiffusionModelInfo.supportedCacheModes` lists the modes of the loaded model, `DiffusionEvent.Completed.cachedSteps` says how many steps were skipped, and a mode the model or the sampler does not support throws `InvalidInputException`. Without a cache every image is the same as before.
- C ABI (#423): `kggml_diffusion_generate_params` gained `cache` and `kggml_diffusion_context_info` gained `cache_modes` (both appended; initialise the params with `kggml_diffusion_generate_default_params()`), and `kggml_diffusion_cached_steps()` is new.
- **Wait until Whisper has left the GPU in the background (`kggml-whisper`, experimental):** when the reload on the CPU fails, the engine stays on the GPU, which iOS revokes from background apps. `WhisperBackgroundFallback.awaitReady()` waits for a switch that is under way and throws its failure, so an app can show the error instead of transcribing. On iOS, `WhisperBackgroundFallback.observeAppLifecycle()` lets a controller you created follow the app lifecycle. (#554)

### Fixes

- **FastConformer models take long audio (`kggml-transcribe`):** the 81.92 s limit of a Moonshine decode no longer applies to other model families: `transcribe` accepts longer recordings with Parakeet and Nemotron models, and their streams and voice-activity turns are no longer cut there. The memory of one decode grows with its audio, so split very long recordings or stream them with `SpeechStreamOptions.vad`.
- **Cancellation inside the audio flow (`kggml-transcribe`):** a `CancellationException` raised by the flow passed to `transcribeStream` (a `withTimeout`, a cancelled channel) now reaches the collector instead of a `TranscriptionEvent.Error` claiming the engine was closed.
- **Tiny last speech turn (`kggml-transcribe`):** a stream of a model that does not stream natively (Parakeet TDT) no longer ends with an error when only a few samples are left after a turn was split at `SpeechVadConfig.maxTurnMs`.
- **Default stream chunk size (`kggml-transcribe`):** `TranscribeModelInfo.streamChunkSizesMs` lists the default first for buffered-streaming Parakeet models too (parakeet-unified: 1040 ms).
- **`typicalP` with a grammar or banned tokens (`kggml-llama`):** typical sampling no longer keeps an arbitrary set of tokens when a grammar or a `-infinity` logit bias rules some out; it now filters the admissible tokens as documented.
- **Speculative decoding keeps accepted tokens (`kggml-llama`):** when sampling fails partway through a speculative step (e.g. the grammar admits no further token), the tokens accepted before it are delivered, as without a draft model.
- **Full context during image and audio prompts (`kggml-llama-multimodal`):** running out of KV cache cells while evaluating a multimodal prompt reports the context-full status instead of a generic native failure. In the C ABI, a failed or cancelled evaluation no longer leaves part of a chunk in the cache.
- **Non-causal models with a small `microBatchSize` (`kggml-llama`):** a model with non-causal attention no longer aborts the process when a batch is larger than `microBatchSize`; the micro-batch is raised to `batchSize` for such models.
- **Encoder-decoder models no longer crash (`kggml-llama`):** loading a T5-style model into `LlamaEngine` fails with `InvalidInputException` instead of aborting the process on the first prompt.
- **Chat template limits (`kggml-llama`):** long `reasoning` content, continuing a long conversation, and (with `kggml-llama-agent`) a model's own large chat template are no longer refused with "exceeded its execution budget".
- **Desktop native library lookup:** the add-ons (`kggml-diffusion-tokenizer-*`, `kggml-transcribe-fastconformer`, `kggml-llama-multimodal`, `kggml-llama-agent`) also look in the directory named by their engine's environment variable (`KGGML_DIFFUSION_NATIVE_PATH`, `KGGML_TRANSCRIBE_NATIVE_PATH`, `KGGML_LLAMA_NATIVE_PATH`), as they did for the matching system property. A self-built runtime with Vulkan linked in and loaded from `java.library.path` no longer gets the `kggml-runtime-vulkan` add-on registered a second time, which listed every Vulkan device twice.
- **`LlamaGrammar.jsonSchema` no longer drops constraints silently (`kggml-llama`):** restricting keywords next to `$ref`, `anyOf`, `oneOf`, `enum` or `const` (e.g. `properties` or `required` next to `anyOf`), and malformed or non-object `allOf` components, throw `InvalidInputException` naming the keyword. A `type` next to `enum`, `anyOf` or `oneOf` narrows them, and `prefixItems` honours `items`, `minItems` and `maxItems`.
- **LoRA `MERGE` mode keeps the model's weights correct (`kggml-diffusion`):** a LoRA that failed to load or merge part-way could leave later images generated with wrong weights; the generation now fails, and the engine must be reloaded if the weights may be partly merged. An unchanged LoRA set is no longer merged again on every generation. Merging into quantized weights no longer aborts the process on the CPU; a weight type the backend cannot quantize to is an `InvalidInputException`.
- **Cancelling an image generation frees its compute memory (`kggml-diffusion`):** a cancelled or failed `DiffusionEngine` generation kept the diffusion model's and VAE's compute buffers allocated until the next completed generation or until the engine was closed.
- **`ImageUpscaler` errors no longer carry an earlier failure's message (`kggml-upscaler`):** a failure while handing the input image to native code could report the previous call's error text.
- **Context shifting in chats keeps the whole current request (`kggml-llama`):** with `ChatOptions.contextShift`, a conversation ending with a tool result could lose the user's question and the tool call it answers, and a conversation of a single assistant message failed with `IllegalArgumentException`. Everything from the last user message on is now kept; if that and the system messages alone do not fit the context, the chat fails with `InvalidInputException`. A generation whose last requested token meets a full context ends with `MAX_TOKENS`, without a needless shift or `CONTEXT_FULL`.
- **More reliable model downloads and cache (`:kggml-model-manager`):** a download over a flaky connection no longer gives up while each attempt still makes progress and keeps its expected size after a failed first connection. `ModelCache.clearPartialDownloads` leaves the files of running downloads alone, concurrent `trimToSize` / `touch` calls no longer evict more models than needed, concurrent `HuggingFaceResolver.resolve` calls for one file both succeed, and a truncated Hub response is retried. `ResidentModelCache.getOrPut` no longer leaks a lease when closing a duplicate model fails.
- **Whisper: tiny temperature increments no longer exhaust memory.** A very small `TranscriptionOptions.temperatureIncrement` (such as `1e-9`) made whisper.cpp build an endless list of fallback temperatures that cancelling could not stop. Non-zero increments below `0.01` are now raised to `0.01`; `0` still disables the fallback.
- **Whisper: unexpected errors during `transcribe(onEvent)` and `transcribeEvents` keep their cause.** An error other than an `InferenceException` while reading a segment was replaced by a generic `NativeFailureException`; the original error is now thrown.
- **Whisper: `backendFallbackReason` names the right Core ML encoder for quantized models.** For `ggml-base-q5_1.bin` it now names `ggml-base-encoder.mlmodelc`, the bundle whisper.cpp loads, instead of `ggml-base-q5_1-encoder.mlmodelc`.
- **Whisper streams report a failing audio source correctly:** a timeout or other cancellation raised inside the audio flow passed to `WhisperEngine.transcribeStream` now reaches the collector instead of ending the stream with `Completed`, and a turn received while an earlier one was being decoded is committed before the `Error` event of a malformed chunk.
- **Cancelling a call no longer aborts the next one:** on every engine, a call cancelled just as it finished could, rarely, make the call queued behind it fail with `InferenceCancelledException`.
- **Diffusion seeds and LoRAs:** a random seed (`RANDOM_SEED`) no longer repeats for generations started within the same second, and picking one no longer reseeds the app's C `rand()`; with `DiffusionLoraApplyMode.MERGE`, the file of a LoRA used at weight 0 can be changed or deleted without failing later generations; a generation that is already cancelled, or whose engine can no longer generate, reports that instead of loading its LoRAs first; and on Android and the JVM a failure while passing a request to the native code no longer shows an earlier call's error message.
- **`TranscribeEngine.transcribeStream` accepts flows that reuse their buffer:** a source that refilled and re-emitted one `FloatArray` was transcribed as corrupted audio when decoding was slower than the source; each chunk is now copied before `emit` returns.
- **`TranscribeEngine.transcribe` accepts very short clips with FastConformer models:** audio under about 10 ms failed with `InvalidInputException`; it is now zero-padded to 100 ms, and `audioDurationMs` still reports the clip's own length.
- **Images with a small `microBatchSize` no longer crash the app (`:kggml-llama-multimodal`).** With Gemma 3 and other vision models that decode images with non-causal attention, a `LlamaContextConfig.microBatchSize` below the image's token count ended the process. The prompt now fails with an `InvalidInputException` that names the setting, before anything is evaluated; leave `microBatchSize` at `0` for these models.
- **C ABI: pooled embeddings are refused when they do not fit one micro-batch.** With mean, CLS or rank pooling and more tokens than `n_ubatch`, `kggml_llama_decode()` returned OK but the embedding covered only the last micro-batch; it now returns `KGGML_STATUS_INVALID_ARGUMENT`. `LlamaEngine.embed` was not affected.
- **Session state can be saved after a cancelled image or audio prompt.** After a context shift, a multimodal evaluation that was cancelled or failed part-way left the state save refusing with "a context shift is pending" although the shift had been applied.
- **Long chats no longer exceed the template budget with `:kggml-llama-agent`.** Starting a reasoning or tool-calling chat renders the conversation several times, but all renderings shared the limits of one, so a long conversation could fail with "execution budget exceeded" although it rendered fine without the add-on.
- **Model downloads no longer restart forever.** A server that answers HTTP 416 to a range inside the file now fails the download with `DownloadHttpException` once the restarts use up `maxRetries`.
- **Downloads of unknown size are no longer cut short.** When a server caps ranges and announces no total size, `ModelDownloader` now confirms the end of the file with one more request instead of reporting a truncated file as complete.
- **Resumed downloads no longer give up while making progress.** After a cut-off whole-file response, ranges that continue it reset the retry counter.
- **`ResidentModelCache.getOrPut` keeps a shared model open.** When concurrent loaders return the same instance, it is no longer closed while leased.
- **RAM estimates for Falcon-H1 and MiniMax-01 match llama.cpp.** `estimateLlmPeakRam` counts Falcon-H1's per-layer Mamba state, and sizes a KV cache for only every 8th MiniMax-01 layer by default, plus its linear-attention state.
- **JSON schema grammars no longer force a type for keywords that restrict nothing**: an untyped schema with `additionalProperties: true`, `items: {}` or `properties: {}` now accepts any JSON value in `LlamaGrammar.jsonSchema`, instead of only an object or an array.
- **Tool calls with a blank name no longer break `chatEvents`**: a call whose name is only whitespace is reported with the name `unknown`, instead of failing the flow with `IllegalArgumentException`.
- **`abortActiveGeneration()` works while the prompt is prepared**: an abort during chat rendering, tokenization or image/audio preprocessing now ends the generation with `InferenceCancelledException`, instead of returning `false` and being ignored. `isGenerating` is `true` during that time too.
- **Backgrounding no longer cancels speech detection:** `WhisperBackgroundFallback` aborts only calls of the Whisper model when the app enters the background; `detectSpeech` and the Silero VAD of a stream, which always run on the CPU, carry on.
- **Background fallback after a queued GPU reload:** `WhisperBackgroundFallback` now also moves the engine to the CPU when a `reinitialize` to the GPU was still queued as the app entered the background.
- **No more lost characters with `maxSegmentChars`:** with `splitOnWord = false`, an emoji or CJK character cut at a segment boundary became U+FFFD in both segments; it now stays whole in the later one, in text, words, tokens and events.
- **No `Completed` before a failure:** `transcribeStream` could emit `Completed` for truncated audio just before an exception of the audio flow (e.g. an `IOException`) reached the collector.
- **Word timestamps after full-width punctuation:** a Latin word or number after `，`, `。` and similar is now a word of its own, and the punctuation belongs to the word before it.
- **Streaming transcription no longer loses or repeats a word when the model revises committed text (`kggml-transcribe`):** when a model added, removed, joined or split words in text a `TranscribeEngine` stream had already committed ("And uh my fellow" revised to "And my fellow Americans", "every one" to "everyone"), rewrote number words as digits, or changed standalone punctuation, the next word could be missing from the `CommittedSegment`s for good, or a word or dash be committed twice.
- **A LoRA at weight 0 is accepted in `DiffusionLoraApplyMode.MERGE` whatever the weight type:** it failed with `InvalidInputException` ("cannot be merged into this model") when the backend cannot re-quantize the model's weights, although weight 0 changes nothing.
- **Parsed chats with a builtin template name.** `LlamaEngine.chatEvents` / `chatReply` with `ChatReasoning.PARSE` or `HIDE` sent only the template's name to the model, losing the conversation, when `ChatTemplate.Jinja` or the GGUF's own template was the name of a builtin format (e.g. `"llama3"`, `"mistral-v7-tekken"`). Such a template now behaves exactly like `ChatTemplate.Builtin`: the reply is not parsed and tools are rejected with `InvalidInputException`.
- **`items: false` in JSON schemas.** `LlamaGrammar.jsonSchema` accepts an array schema with `"items": false` and no `prefixItems` (the empty array), and no longer converts `items` when `maxItems` is 0.
- **`allOf` next to `"type": ["object"]`.** `LlamaGrammar.jsonSchema` accepts the one-element array form of `"type": "object"` with `allOf` instead of rejecting the schema.
- **Whisper aborts, background fallback and word timestamps:** `abortActiveTranscription()` and `WhisperBackgroundFallback` now also stop a call that is still resampling its input, returning to the foreground no longer undoes a `reinitialize()` that was pending when the app was backgrounded, and word timestamps no longer join numbers across `。！？、`.
- **RAM estimates of looped and cache-sharing models:** `estimateLlmPeakRam` now counts a KV cache for every pass of looped models (`nanbeige`, `inkling2_loop`), which it underestimated, and none for the layers of `gemma4` and `gemma3n` models that share an earlier layer's cache, which it overestimated. It also counts the recurrent state that `inkling2`, `inkling2_loop` and `zaya1` models keep in every layer.
- **Downloads of files whose size changes:** without an expected size or checksum, `ModelDownloader` could complete with the first bytes of a file that had been replaced on the server, or with a truncated body sent without a `Content-Length`. It now restarts the download, within the `maxRetries` limit.
- **One model under two `ResidentModelCache` keys:** eviction, `remove()` and a failed `getOrPut` could close a model that was leased or still resident under another key. Such a model now counts once towards the budget and is closed once, when none of its keys is leased.
- **Continuing an assistant message works with templates that open a reasoning block.** `chat`, `chatText` and `formatChat` put the start of the answer inside the opened `<think>` block of models such as QwQ, the DeepSeek-R1 distills and Qwen3.5, so the model went on reasoning; the block is now closed first, as `llama-server` does.
- **C API: speculative decoding and multimodal evaluation.** `kggml_llama_speculative` objects sharing one draft context no longer draft from each other's history, and `kggml_llama_mtmd_eval_chunks()` returns `KGGML_STATUS_INVALID_ARGUMENT` instead of `KGGML_STATUS_NATIVE_FAILURE` when `n_past` does not continue the sequence.
- **Model paths with non-ASCII characters on Windows** (#524): Whisper, Silero VAD, multimodal projector, image generation, LoRA and upscaler files now load from paths such as `D:\modèles` whatever the system's code page is.
- **The first error of a failed engine load stays visible on the desktop** (#525): creating an engine again after its native libraries were loaded only partly continues with the missing ones and reports why they fail. On Windows it failed with an `AccessDeniedException` about a library already in use.
- **Extracted native libraries no longer pile up in the temporary directory** (#526): the desktop runtime deletes the directories left behind by processes that have ended, which on Windows was every run. Directories left by Kggml 0.6 and older (`kggml-*native-*`, `kggml-addon-*` in `%TEMP%`) are not touched and can be deleted by hand.
- **Stereo microphones on iOS and macOS** (#527, `:kggml-audio`): stereo input captured as mono is the mix of both channels instead of the first one only.
- **Several microphone captures on iOS** (#528, `:kggml-audio`): ending one `MicrophoneCapture` no longer deactivates the audio session the others still use.
- **Microphone capture recovers from audio system changes** (#529, #530, `:kggml-audio`): on iOS a capture continues after the system's media services were reset and when a new route needs a moment to become ready, and on iOS and macOS a route change during start or stop can no longer deadlock.
- **Downloads on Apple platforms are streamed** (#532, `:kggml-model-manager`): `NSURLSessionHttpTransport` holds a few megabytes of a response at most, also when a server ignores `Range` and sends the whole file, on every supported OS version.
- **Read errors are not the end of a file** (#533, `:kggml-model-manager`): on Apple platforms a failed read of a model file throws `ModelFileSystemException`, and `Sha256` never returns the hash of only a part of a file.
- **No incomplete model after a power loss** (#539, `:kggml-model-manager`): a download's bytes are written to the storage device before the file gets its final name, so a file with that name is complete.
- **NUL characters in multimodal prompts** (#535, `kggml-llama`): a prompt with media that contains a NUL character fails with `InvalidInputException` on every platform. On Apple platforms the text after it was dropped silently.
- **Silero VAD follow-ups** (#467, `kggml-whisper`): a stream keeps its voice detector when the engine reloads its model, so the VAD file may be gone by then, and in the C ABI a detection retried after `BUFFER_TOO_SMALL` honours an abort and never returns the regions of earlier audio.
- A chat template that builds a list with `append()` uses far less of the template execution budget: every entry is
  counted once instead of the whole list again for each one (#414).
- **Several `LlamaEngine`s on OpenCL at the same time** (#415, `kggml-llama`): engines on `GPU_OPENCL` now take turns decode by decode, in order, and cancelling one that waits ends its wait at once.
- **Rejected Whisper models no longer leak memory** (#418): a truncated or damaged model file that failed to load, by path too, kept the memory already allocated for its weights until the process ended.
- **Gated model downloads that redirect within one host work on iOS and macOS** (#531): `NSURLSession` drops the `Authorization` header from every redirect, so such a download went on without its token, unlike on Android and the JVM. The Apple transport of `ModelDownloader` now sends the request's headers again on a redirect to the same origin (iOS 15 / macOS 12 and later). As before, only `Range` follows a redirect to another origin, and headers dropped there now explicitly stay dropped on every later redirect.
- **Closing an engine no longer blocks or deadlocks on iOS and macOS** (#534): `close()` on any engine waited there until the native call running on the engine's thread had ended, which could freeze the UI when called on the main thread, and never returned when called on the engine's own thread, for example from a `Dispatchers.Unconfined` coroutine right after an engine call. It now returns at once from any thread, as on Android and the JVM. Native memory is still freed on the engine's thread, and `closeAndAwait()` still waits for that.
- **`DiffusionEngineOptions.keepTextEncoderOnCpu` and `keepVaeOnCpu` now take effect on GPU backends:** they were ignored, and the text encoders and the VAE ran on the GPU anyway. The C parameters `keep_clip_on_cpu` and `keep_vae_on_cpu` are fixed the same way. (#549)
- **`WhisperEngine.observeAppLifecycle` notices an app that is already in the background (iOS, `kggml-whisper`):** when the app went to the background while the model was still loading, the engine stayed on the GPU, where iOS can abort the app. Called on the main thread, `observeAppLifecycle` now checks the app's state and queues the switch to the CPU before it returns, ahead of the first transcription. On another thread the check is posted to the main thread, so a transcription started right away may still begin on the GPU: call it on the main thread. (#551)
- **Texts beyond a BERT model's positions no longer abort the process** (#559): `LlamaEngine.embed()` throws `InvalidInputException` naming the limit when a text has more tokens than a model with absolute position embeddings has positions (512 for many BERT embedders), also with a larger `embeddingContextLength`. Generation with such a model (GPT-2, StarCoder) stops with `StopReason.CONTEXT_FULL` there, or shifts the context: `LlamaEngine.contextLength` is at most the model's training context. Models with RoPE are not affected. In the C ABI, every decoding call returns `KGGML_STATUS_INVALID_ARGUMENT` beyond the new `kggml_llama_model_info.n_pos_max`.
- **Engines of different modules on OpenCL at the same time** (`kggml-runtime-opencl`): two engines on `GPU_OPENCL` that loaded, or were created and closed, at the same moment could create the device's OpenCL context twice and use kernels that were still being compiled. They now wait for each other there too, as they already did for computing and tensor transfers, and closing an engine no longer leaks a small object (#564).
- **Out-of-bounds read with some step counts** (#567, `kggml-diffusion`): with the discrete schedule, step counts whose last timestep rounds to just below 0 (22 everywhere; also 20, the default, and others where the compiler fuses multiply and subtract, typically on ARM64) read one value before the sigma table when computing the last step.
- Diffusion with a single step (`sampleSteps = 1`): the `GITS` scheduler no longer crashes, and `KARRAS` and `EXPONENTIAL` no longer compute an invalid (NaN) noise level. `AYS` and `GITS` no longer read past a table at extremely high step counts (from about 8,300) (#569).
- **Data races between concurrent model loads** (#578): loading several Whisper models at the same time no longer writes ggml's process-wide logger from every load, which also replaced a logger another engine had installed (`kggml-whisper`). The threads that load a diffusion model no longer share one buffer for their log messages, which could garble them (`kggml-diffusion`).

### Security

- **Grammar with an undefined root symbol (`kggml-llama`):** a GBNF grammar that mentions its root symbol without defining it could make llama.cpp read out of bounds and crash the process; it is now rejected with `InvalidInputException`.
- **Credentials no longer appear in download error messages (`:kggml-model-manager`):** the URL in the messages of `DownloadHttpException`, `DownloadTransportException` and `DownloadProtocolException` omits user info, query and fragment, and an invalid request header is reported without its value.

### Performance

- **Resampling long recordings no longer stalls the app (Android, JVM):** `:kggml-whisper` and `:kggml-transcribe` blocked garbage collection while a whole recording was resampled; it is now converted in short slices with identical output.

### Upgrading

- `LlamaGrammar.jsonSchema` rejects schemas it used to convert while ignoring a keyword (see Fixes): rewrite them, e.g. move `properties` into each `anyOf` alternative. Length and item count bounds are limited to 2000 (`maxItems`: 1999 unless `minItems` is at least 1) instead of 4096, because llama.cpp ignored a larger maximum and failed on a larger minimum.
- **`GgmlType` has three new entries:** `Q1_0`, `Q2_0` and `F8_E4M3`. An exhaustive `when` over `GgmlType` without an `else` needs branches for them.
- **`LlamaGrammar.jsonSchema` rejects `$dynamicRef` and `$recursiveRef`** with `InvalidInputException`; they were ignored, which left the output unconstrained. Use a plain `$ref`.
- **C ABI, embeddings contexts with several sequences** (#417): `kggml_llama_context_create()` with `embeddings = 1` and `n_seq_max > 1` now lets the sequences share `n_ctx` instead of splitting it evenly, rounds `n_batch` and `n_ubatch` up to a multiple of `n_seq_max`, and raises `n_ctx` and a nonzero `n_outputs_max` to at least that `n_batch`. Size `n_ctx` for all sequences together. The Kotlin API is not affected.
- Only for users of a `0.7.0-SNAPSHOT` build: code compiled against `DiffusionGenerationParams(…, count)` of an earlier snapshot has to be recompiled, because the constructor and `copy` with `count` now also take `control` (#419). Code compiled against a released version keeps working.
- `LlamaMedia` has a third kind, `LlamaVideo`: a `when` over a `LlamaMedia` without an `else` branch needs one for it
  (#420).
- **C ABI, generation contexts with several sequences** (#421): `kggml_llama_context_create()` with `n_seq_max > 1` now lets the sequences share `n_ctx` instead of splitting it evenly, as embeddings contexts already do. Size `n_ctx` for all sequences together. The Kotlin API is not affected.
- `DiffusionEvent` has a new subtype, `ImageReady` (#422): an exhaustive `when` over the events needs a branch for it, or an `else`. It is only emitted for a `count` above 1, so code that is not recompiled keeps working.
- Only for users of a `0.7.0-SNAPSHOT` build: code compiled against `DiffusionGenerationParams(…, control)` or `DiffusionEvent.Completed(image, images)` of an earlier snapshot has to be recompiled, because their constructors and `copy` now also take `cache` and `cachedSteps` (#423). Code compiled against a released version keeps working.
- **Apps that set `keepTextEncoderOnCpu` or `keepVaeOnCpu` with a GPU backend** now use less GPU memory, but encode prompts (text encoder) or decode images (VAE) more slowly, on the CPU. Remove the option to keep the speed of earlier versions. (#549)
- **C ABI, `kggml_llama_model_info`** (#559): the struct has a new last field, `n_pos_max`. Recompile code that passes it to `kggml_llama_model_get_info()`.

### Internal

- A nightly job that hits its time limit is reported like a failed one (#536), a release can be finished by re-running its failed jobs after the upload to Maven Central (#537), and `wait-pr-checks.sh` counts the old path of a renamed file (#538).
- The showcase's chat has a **Speak** button under every answer and a voice conversation (microphone, Whisper, chat
  model, speech), and the benchmark suite measures Kokoro (#414).

### Known limitations

- **`ModelSource` scope (#418):** only the model file of `WhisperEngine`, `LlamaEngine` and `LlamaModel` (and `ModelInspector`) loads from a file descriptor or memory. Multimodal projectors, LoRA adapters, draft and VAD models, Whisper's Core ML encoder, split GGUF files, and the diffusion, upscaler, text-to-speech and `kggml-transcribe` engines need paths. Descriptors are not supported on Windows, and a pipe or a document its provider streams must be copied to a file first. On Windows, llama models given as bytes go through a temporary file that is deleted after the load. A llama model whose data is not at a multiple of 32 bytes in the file, which is usual for an asset of an APK, is read into memory instead of memory-mapped.
- **PowerVR Vulkan exclusion:** Imagination PowerVR GPUs (e.g., Pixel 10/11 Tensor) are excluded from Vulkan by default and fall back to CPU (`KGGML_VULKAN_ALLOW_POWERVR=1` overrides); `backendFallbackReason` says so.
- **Desktop Vulkan:** `kggml-runtime-vulkan` ships desktop modules for `linux-x86_64` and `windows-x86_64` only (no `linux-aarch64` / `windows-aarch64`; Apple platforms use Metal).
- **Cooperative matrices on Mesa's software Vulkan driver:** lavapipe in Mesa 26.2.4 returns wrong results for some matrix sizes through `KHR_cooperative_matrix`, a driver bug ([mesa#16880](https://gitlab.freedesktop.org/mesa/mesa/-/issues/16880), #568). `GGML_VK_DISABLE_COOPMAT=1` turns that path off, as CI does for its lavapipe tests. No real GPU has been compared with the CPU this way.
- **One ggml per app:** an app cannot ship another copy of ggml, whisper.cpp, llama.cpp or stable-diffusion.cpp next to Kggml. A second static copy fails the Apple link and a second dynamic copy is warned about at runtime, but a static library that only calls ggml links against Kggml's copy undetected, and copies built with hidden symbols are not seen (#285; README, "One ggml per app").
- **No KleidiAI kernels on Windows arm64:** Arm's KleidiAI matrix-multiplication kernels run in the CPU backend on arm64 Android, iOS, macOS and Linux (`RuntimeInfo.cpuKleidiAi`), but not in the `windows-aarch64` desktop library: its LLVM clang build cannot assemble KleidiAI's Windows assembly, which is written for MSVC's `armasm64` (#412).
- **No Swift-only distribution:** the Apple native code ships only inside the Kotlin klibs; there is no Swift package or xcframework for apps without a Kotlin shared module (#285).
- **Android GPU `AUTO` policies** (#245) are based on Galaxy S22+ measurements; per-quantization device benchmarks are still pending.
- **llama on Android OpenCL is not yet verified on a Kggml build:** on a Galaxy S22+ (Adreno 730), Qwen2.5-0.5B's greedy text on `GPU_OPENCL` differs from the CPU's at a near-tie (its third token, 0.04 logits apart), as any two backends may; its distribution matches the CPU's as closely as another CPU kernel's (KL divergence 0.0036, top-1 agreement 96.7 %). That was measured on upstream builds at Kggml's pins, without Kggml's OpenCL patches and against a different CPU variant; the teacher-forced benchmark on a Kggml build is pending (#339). `AUTO` uses the CPU for llama on Android, so only explicit requests are affected.
- **OpenCL errors outside a tensor transfer still abort:** ggml's OpenCL backend reports a failed OpenCL call while uploading or reading tensors as an error Kggml can handle (a diffusion load falls back to the CPU, #317), but a failed call during graph compute, or another `GGML_ASSERT` in the backend, still ends the process; on Android its message is logged at FATAL priority (tag `ggml`) first. A failed transfer may also leave that one tensor's temporary OpenCL buffer allocated until the process exits.
- **OpenCL computes for one engine at a time:** all engines on `GPU_OPENCL` share one OpenCL context per device, so a graph, a tensor transfer or a kernel compilation of one makes the others wait; engines of different modules may run at the same time, but are no faster than one after the other (#564). `LlamaEngine`s take turns decode by decode, in order, and a cancelled one stops waiting at once (#415). Between other engines (`WhisperEngine`, `DiffusionEngine`, `ImageUpscaler`, `SpeechSynthesizer`), or one of them and a `LlamaEngine`, the order is not fair, and a cancelled call still waits for the graph or transfer that is running (for diffusion, a whole denoising step).
- **Engines generating at the same time on the CPU need fewer threads each:** ggml's CPU threads busy-wait for each other, so several engines with the automatic `cpuThreads` have more threads than cores and become many times slower than one after the other. Set `cpuThreads` so that they add up to no more than the performance cores (`LlamaModel.newEngine` has a parameter for it, #415).
- **A `LlamaModel` does not fall back per engine:** the backend is chosen when the model loads; an engine whose context the GPU cannot create later fails with `BackendUnavailableException` (#415). A draft model is loaded per engine, not shared.
- **Whisper RAM estimates ignore extra decoders:** `ModelInspector` / `estimatedPeakRam` sizes a Whisper model's decoder KV cache for one decoder. Temperature fallback (best of 5 by default) and `WhisperDecoding.BeamSearch` grow it to `decoders + 2` units of that cache, e.g. from about 84 MB to 587 MB on `large` with 5 decoders (README, "Memory and quantization"; #300).
- **Chat with images re-encodes them every turn:** a `LlamaEngine.chat` conversation that carries images starts a new session on each call, like `generate` with images, so every turn re-encodes its images and re-evaluates the whole prompt (#289).
- **Context shifting is not available everywhere:** M-RoPE vision models (Qwen2-VL and later) and recurrent or hybrid models (Mamba, RWKV, Jamba, Granite-H, LFM2) cannot shift (`LlamaEngine.supportsContextShift` is `false`), and a session holding images, audio or video does not shift either: with a `ContextShift` their generations still end with `StopReason.CONTEXT_FULL` (#290).
- **Audio prompts cost whole 30 s chunks and are not streamed:** `LlamaAudio` clips are encoded in 30 s chunks, so even a short clip costs one full encoder pass and the projector's tokens per chunk, and cancellation waits for the chunk being encoded. Realtime (streaming) audio input, stream-only projectors such as Voxtral Realtime and AAC / M4A / Opus files (decode them to PCM with the platform first) are not supported (#297).
- **Video input takes decoded frames only (`LlamaVideo`, #420):** Kggml bundles no video codec, so the app decodes the video, and a video has no soundtrack (pass it as a `LlamaAudio` item). At most 768 frames per video, fewer for models that sample fewer (LFM3-Omni: 384). `LlamaEngine.supportsVideo` is `true` for every vision projector, whether or not the model was trained on video. All frames are held in memory and preprocessed together, and cancellation is not checked during that step.
- **Text-to-speech scope (`SpeechSynthesizer`, #414):** only Kokoro and Pocket TTS models load. Kokoro returns a whole sentence at once, so the first audio takes as long as its first sentence, it reads only English text (voices of other languages need phonemes as input), a sentence of very many words missing from its dictionary is refused, and it cannot say characters it has no sounds for (`InvalidInputException` when a sentence has none it knows). `ComputeBackend.AUTO` runs speech on the CPU; GPUs and phones have not been measured, and a slow phone may speak slower than real time. Voice cloning needs the gated `kyutai/pocket-tts` weights. The speaking rate cannot be set, and markup in the text is not interpreted.
- **Prompt reuse on recurrent and hybrid models only extends the session:** the memory of a recurrent or hybrid model (Mamba, RWKV, Jamba, Granite-H, LFM2, Qwen3.5) keeps no state per position, so `GenerationOptions.reusePromptCache` reuses its session only when the new prompt extends all of it; a prompt that diverges earlier (another suffix after a shared prefix, or the same prompt again) clears the session and evaluates the whole prompt. To reuse a shared prefix, save it once (`score` the prefix, `saveSession`) and `restoreSession` it before each prompt (#388).
- **Batched embeddings do not speed up recurrent and hybrid models:** `LlamaEngine.embed(texts)` evaluates the texts of a batch one after the other on Mamba, RWKV, Jamba, Granite-H or LFM2 models and allocates their state once per text of a batch: set `LlamaContextConfig.embeddingMaxSequences = 1` for them. On a CPU the gain is modest for every model (#417).
- **Reranking truncates nothing and depends on the conversion:** `LlamaEngine.rerank` refuses a query and document that together exceed `LlamaContextConfig.embeddingContextLength` or the model's training context (512 tokens for many BERT rerankers): split long documents. A Qwen3-Reranker GGUF without its classification head (converted with an old llama.cpp) is not recognised as a reranker. Text only: no images. For a model with a rerank template, control tokens written in the texts act as control tokens, as in llama.cpp's server (#416).
- **Parallel sequences stand apart from the session:** `LlamaEngine.generateBatch` and `generateContinuations` start from an empty context and leave the session empty (save it first; only an empty list or a batch rejected before anything is evaluated keeps it), never shift the context, take text prompts only (no chat messages, images or audio) and cannot be combined with a draft model. All sequences of a batch start together: a prompt cannot join a running batch. On a CPU the gain is modest (#421).
- **Encoded images have a size cap:** an encoded image (`LlamaImage`) whose header declares more than 16384 pixels per side or 8192 × 8192 pixels in all is rejected with `InvalidInputException` before decoding, so a few bytes cannot allocate gigabytes; downscale larger images first (#387).
- **Chat scope:** tool calls (#408) are parsed only by `LlamaEngine.chatEvents` / `chatReply` with the `kggml-llama-agent` add-on and a Jinja template, for the formats llama.cpp's chat parser knows or finds from the template; tools cannot be combined with `GenerationOptions.grammar`, and the engine never runs a tool itself. Reasoning is separated from the answer only by `LlamaEngine.chatEvents` with the `kggml-llama-agent` add-on, for the formats llama.cpp's chat parser finds from the template; a template it cannot analyse is parsed as content only, and builtin templates are never parsed. Prefill continues a final assistant message's content with `chat`; continuing inside its reasoning needs `chatEvents` with the add-on (#407).
- **Sampler history of image prompts:** the repetition penalties and DRY (`SamplerOptions`) see only the generated tokens of a prompt with images, not its text, since a multimodal prompt is evaluated in chunks without token ids (#298).
- **Mirostat v1 with few admissible tokens:** when a grammar or `-infinity` logit biases leave fewer candidates than llama.cpp's Mirostat v1 estimate reads (its 100 most likely tokens), the estimate degenerates (upstream computes `log(0/0)` and converts the resulting NaN cutoff to an integer, which C++ leaves undefined), so that step's truncation is unspecified, in practice usually the single most likely token; use `Mirostat.V2`, which has no such window, with grammars or bans (#298).
- **LoRA adapter scope:** `LlamaEngine` loads its LoRA adapters with the model and only changes their scales afterwards (create another engine for other adapter files); activated LoRA (aLoRA) adapters and control vectors are not supported, and an adapter llama.cpp rejects after Kggml's header checks (wrong tensor shapes, a truncated file, a buffer that could not be allocated) fails with one message that cannot tell these apart (the native log says which) (#296).
- **No encoder-decoder models:** T5-style models (`LlamaModelInfo.hasEncoder`) need an encoder pass Kggml does not run, so loading one into `LlamaEngine` fails with `InvalidInputException`.
- **Speculative decoding scope:** `LlamaDraftModel` supports a separate draft model with greedy drafting only: recurrent and hybrid models (as model or draft), drafters with model-specific heads (EAGLE-3, MTP, DFlash), n-gram drafting and rejection-sampling verification are not supported; image prompts decode without the draft, and the draft drafts without the generation's grammar and LoRA adapters, which lowers acceptance but never changes the output (#299).
- **Diffusion on GPUs that cannot build some Vulkan pipelines** (e.g. Adreno 730, #231): only SD 2.x models (SD 2.1, SD-Turbo) compute on the GPU while loading, so only they fall back to the CPU at load; for other model families (SD 1.x, SDXL, SD3, Flux) `AUTO` / `GPU_VULKAN` load on Vulkan and the first generation throws `NativeFailureException`; reload with `CPU_ONLY` (#318).
- **Diffusion image-to-image inputs:** `DiffusionImageToImageParams` takes one RGB init image of exactly the requested size and an optional mask; reference images of edit models (Flux Kontext, Qwen-Image-Edit, FLUX.2), PhotoMaker, hires fix and encoded (PNG / JPEG) input are not supported, and a non-tiled VAE encode, like a non-tiled decode, cannot be cancelled midway (#291).
- **Diffusion LoRAs** (#411): Wan high-noise LoRAs and the `<lora:name:w>` prompt syntax are not supported; loading (and with `MERGE`, merging) LoRAs before the first denoising step cannot be cancelled midway; with `DiffusionLoraApplyMode.MERGE` a LoRA file must not change while it is merged (a changed file fails the next generation until the engine is reloaded). The CI tests check LoRA parsing, the model check and the merge arithmetic on generated tensors, not whole images: no SD model is small enough to be a test fixture (`docs/MANUAL_VERIFICATION.md`).
- **Diffusion ControlNet:** `DiffusionModelFiles.controlNetPath` takes one ControlNet for SD 1.x, 2.x or XL in the original (ldm / ControlNet 1.x) layout; files in the diffusers layout (most published SDXL ControlNets), ControlNets of DiT models (Flux, SD3), control LoRAs, several ControlNets at once and a start / end step are not supported. A control image of another size than the request is stretched with nearest-neighbour sampling, not cropped. `DiffusionImages.cannyEdges` is the only built-in preprocessor, its thresholds are relative to the image's strongest gradient (its border included) and the outer 3 pixels never hold an edge (#419).
- **Diffusion step caches:** `DiffusionCache` offers EasyCache and DBCache for DiT models, UCache for UNets and Spectrum for both. TaylorSeer and Cache-DiT are left out: the pinned stable-diffusion.cpp never runs their predictor, so they would do the same as DBCache. Spectrum does not work with the CFG++ samplers. With samplers that run the model twice per step (Heun, DPM2, DPM++ 2S a, RES 2S), EasyCache, UCache and DBCache only skip one of the two runs. With a ControlNet, a step EasyCache, UCache or DBCache skips still runs the ControlNet once; Spectrum skips it too (#423).
- **Diffusion live previews:** `DiffusionPreviewMode.PROJECTION` sends no previews for models stable-diffusion.cpp has no latent-to-RGB projection for (a warning in the native log), a `TAESD` or `VAE` preview decode in flight is not interrupted by a cancellation (like a non-tiled final decode), and a collector slower than the previews receives only the newest one (#410).
- **Diffusion batches:** `DiffusionGenerationParams.count` images are computed one after the other, not in parallel, and stable-diffusion.cpp denoises all of them before it decodes the first, so the first `DiffusionEvent.ImageReady` comes after the denoising steps of the whole batch. For image-to-image with SD 1.x / 2.x / XL the init image is encoded once, with the first image's seed, so image `i > 0` can differ slightly from a single generation with `seed + i` (#422).
- **Diffusion native libraries are a matched set:** `kggml_diffusion`, `kggml_diffusion_jni` and the `kggml-diffusion` jar / klib must come from the same Kggml version. The C parameter structs and JNI arrays grow under the same entry points and are not versioned, so a native override (`kggml.diffusion.native.path`, `KGGML_DIFFUSION_NATIVE_PATH`) holding libraries of another version silently ignores newer options such as live previews (#410), or passes too small a struct to a newer library; the libraries Kggml ships are always matched (`kggml-diffusion/README.md`, "Platform bindings").
- **llama native libraries are a matched set:** `kggml_llama`, `kggml_llama_jni` and the `kggml-llama` jar / klib must come from the same Kggml version. JNI functions and parameter arrays change without being versioned, so a native override (`kggml.llama.native.path`, `KGGML_LLAMA_NATIVE_PATH`) holding libraries of another version can fail when a model is loaded (e.g. libraries from before reranking, #416) or misbehave later; update the override together with the jar. The libraries Kggml ships are always matched.
- **Whisper language detection reads one window:** `WhisperEngine.detectLanguage` (and the detection of an `"auto"` transcription) only uses the first 30 s of the audio, and a stream with `"auto"` reports no language per turn: `TranscriptionEvent.CommittedSegment` carries none, so call `detectLanguage` on the turn's audio if you need it (#301).
- **Whisper cannot tell what a model was trained for:** language and translation checks go by the model's vocabulary. The distil-whisper models (`distil-large-v3`, `distil-large-v3.5`) report 100 languages (`isMultilingual` `true`) although they were trained on English only, and `large-v3-turbo` accepts `translate = true` although it was trained without translation data; such calls run and give poor results instead of failing. Only English-only (`.en`) models reject other languages and translation (README, "Choosing a Whisper model"; #400).
- **A fitted Whisper encoder window can cost accuracy:** `WhisperEncoderWindow.FitAudio` encodes less than the 30 s window Whisper was trained on; tiny.en repeats or invents words with it (word error rate 8 instead of 0.09 on the benchmark clip), and upstream reports the same for large-v3 and its turbo variant, while base.en showed no loss. `Full` stays the default; measure your model before turning it on (README, "Shorter encoder window for live dictation"; #399).
- **Silero VAD scope:** the VAD runs on the CPU only (whisper.cpp disables its GPU path), a detection can only be cancelled between its 30.72 s blocks of audio, `TranscriptionOptions.vad` is not available inside `transcribeStream` (streams use `VadConfig.detector`), and Kggml ships no VAD model: apps download `ggml-silero-v6.2.0.bin` themselves (#302).
- **Whisper progress is coarse:** `WhisperEngine.transcribeEvents` and `transcribe(…, onEvent)` report progress once per 30 s decoder window (whisper.cpp's `progress_callback`), so a clip under 30 s goes from 0 straight to 100 %, and with `TranscriptionOptions.vad` the percentage counts the detected speech, so `Progress.processedMs` is an estimate. `TranscriptionEvent.Completed` carries no language: use `transcribe(…, onEvent)`, whose result has it (#409).
- **Microphone consent on macOS cannot be detected:** without the user's microphone consent, macOS (Kotlin/Native and the JVM) hands `kggml-audio` silence instead of an error, so `MicrophoneCapture` cannot report `PERMISSION_DENIED` there. iOS reports it; Android reports it when `AudioRecord` throws, but some devices hand out an uninitialized recorder instead, reported as `UNAVAILABLE` (its message names the missing permission as one cause) (#287).
- **FastConformer scope (`kggml-transcribe-fastconformer`):** NVIDIA's Nemotron 3.5 ASR streaming and Parakeet TDT v3 are 0.6B-parameter models (about 0.5 GB at Q4_K_M, Whisper small to medium in cost), meant for high-end phones and desktops. A cache-aware streaming model streams only at the chunk sizes it was trained with (`TranscribeModelInfo.streamChunkSizesMs`); Parakeet TDT v3 is offline, so `transcribeStream` transcribes it voice-activity turn by turn instead of as a native stream. A recording or turn has no length limit, but the memory of one decode grows with it (gigabytes at 20 minutes for a 0.6B model): split long recordings, or stream them with `SpeechStreamOptions.vad`. The family's multi-talker and diarization paths are not exposed, and the same backend limits as Moonshine apply (`GPU_OPENCL` and `NPU_COREML` fall back). CI runs synthetic models only; real-model accuracy and speed are checked by hand before a release. As for diffusion, `kggml_transcribe`, `kggml_transcribe_jni`, the add-on's libraries and the jars must come from the same Kggml version: a native override (`kggml.transcribe.native.path`) holding libraries of another version is not supported (#403).
- **Upscaler on Metal: no nil-buffer detection:** `kggml-upscaler` refuses a Metal device whose working set cannot hold the model plus a 256 MiB compute reserve, but unlike `DiffusionEngine` (#239) it does not watch ggml's log for graphs computed on unallocated Metal buffers, so a Metal device that runs out of memory mid-upscale could return a garbage image instead of failing; use `CPU_ONLY` if a result looks wrong (#292).
- **Moonshine streaming scope (`kggml-transcribe`):** only transcribe.cpp's `moonshine_streaming` family is built, and its published models are English only; Moonshine reports no timestamps (a `CommittedSegment` spans the audio fed since the previous one, words carry none) and no language detection. A Moonshine decode covers at most 81.92 s of audio (its position table): `transcribe` rejects a longer recording with `InvalidInputException` (split it, or stream it with a VAD), and a stream continues in a new native stream after 81.92 s, which can cut a word at that boundary; the decode cost of a stream also grows with its length, so long dictation needs `SpeechStreamOptions.vad`. When the model revises text it already committed (a comma, a capital), the committed text keeps its first form (committed text is never rewritten) and only the words after it follow the revised hypothesis (#501). `GPU_OPENCL` and `NPU_COREML` fall back (transcribe.cpp has no such backend), `gpuLayers` and device profiles are ignored, and unlike `WhisperEngine` there is no iOS app-lifecycle hook that moves a Metal engine to the CPU when the app goes to the background: use `CPU_ONLY` for background transcription on iOS (#402).

## 0.6.0 — 2026-12-22

### New APIs

- **Engine-neutral speech-to-text API** (#402, experimental): `SpeechToTextEngine` in `kggml-core-api`, with `SpeechOptions`, `SpeechStreamOptions`, `SpeechResult`, `TranscriptionSegment` and an energy `SpeechVadConfig`, so the same `transcribe` / `transcribeStream` code runs on Whisper today and on the natively streaming engines that follow (Moonshine streaming). `WhisperEngine.asSpeechToTextEngine()` returns Whisper as one; `WhisperEngine`'s own API is unchanged.
- **Moonshine streaming speech-to-text** (#402, experimental): the new optional module `com.donfuldauer:kggml-transcribe`
  (in `kggml-bom`) runs [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp)'s Moonshine streaming models
  (MIT) on the shared `kggml-runtime` ggml. `TranscribeEngine(modelPath, backendConfig, options)` implements
  `SpeechToTextEngine`: `transcribe` for whole recordings and `transcribeStream` for live audio, which commits text as
  it becomes stable (`CommittedSegment`, append-only) with the rest as `PartialHypothesis`, and with
  `SpeechStreamOptions.vad` starts a fresh stream per speech turn. CPU, Metal and Vulkan backends; Android, iOS, macOS
  and JVM desktop (Linux, macOS, Windows x86_64 and arm64).
- **`kggml-transcribe-fastconformer`** (#403): a new optional, experimental add-on of `kggml-transcribe` that runs NVIDIA's FastConformer models (Nemotron 3.5 ASR streaming, Parakeet TDT v3) in `TranscribeEngine`. Add `com.donfuldauer:kggml-transcribe-fastconformer` and call `FastConformer.install()` once before loading such a model; without it the model fails to load with a `ModelLoadException` naming the module.
- **Stream chunk size** (#403): `TranscribeEngineOptions.streamChunkMs` picks the chunk size a cache-aware streaming model encodes per step (Nemotron 3.5 ASR: 1120, 560, 320 or 80 ms; smaller is faster to commit, larger more accurate), and `TranscribeModelInfo.streamChunkSizesMs` lists the sizes a model offers. A size the model does not offer fails the engine's construction with `InvalidInputException`.
- **Stream chunk size of FastConformer models** (#403): the `kggml_transcribe` C ABI lists the chunk sizes a cache-aware streaming model was trained for (`kggml_transcribe_stream_chunk_count` / `_stream_chunk_ms`; Nemotron 3.5 ASR: 1120, 560, 320 and 80 ms) and `kggml_transcribe_stream_begin` takes one (`chunk_ms`, -1 for the model's default).
- **Reasoning apart from the answer** (#407): `LlamaEngine.chatEvents` streams a reasoning model's chain of thought
  (`ChatEvent.ReasoningDelta`) apart from its answer (`ChatEvent.ContentDelta`), and ends with `ChatEvent.Completed`
  carrying the parsed `ChatReply` (the assistant `ChatMessage`, its stop reason and token count); `chatReply` returns
  that reply in one call. The reply is parsed by llama.cpp's own chat parser (the one `llama-server` uses: DeepSeek-R1,
  Qwen3, gpt-oss and the other formats it knows, plus a template analysis for the rest), which lives in the new
  optional add-on `com.donfuldauer:kggml-llama-agent`: add it and call `LlamaAgent.install()` once.
  `ChatOptions.reasoning` picks `ChatReasoning.PARSE` (the default), `HIDE` (drop the reasoning) or `RAW` (no parsing,
  the whole reply as content, no add-on needed). Without the add-on, `PARSE` and `HIDE` fail with an
  `InvalidInputException` naming the coordinate to add. Experimental.
- **Reasoning in the history** (#407): `ChatMessage.reasoning` (and `ChatMessage.assistant(content, reasoning)`)
  passes an earlier turn's reasoning back to the chat template as the message's `reasoning_content`, which reasoning
  models' templates render or drop as they were trained to.
- **Prefill** (#407): a conversation that ends with an ASSISTANT message is continued: `chat`, `chatEvents` and
  `formatChat` render the template without opening a new turn and the model goes on writing that message, so an app
  can put words in the model's mouth (start of a JSON object, a forced first sentence). A template that cannot
  continue a message (its generation prompt opens no assistant turn) is rejected with an
  `InvalidInputException`; continuing a message that has `reasoning` needs the `kggml-llama-agent` add-on.
- **Tool calling** (#408): `ChatOptions.tools` gives a model `ChatTool`s (name, description, JSON Schema of the
  parameters), rendered by its chat template as `llama-server` does. With the `kggml-llama-agent` add-on,
  `chatEvents` / `chatReply` constrain each call with llama.cpp's grammar for the model's format (lazy with the default
  `ToolChoice.Auto`, so the model still writes free text until it starts a call), emit
  `ChatEvent.ToolCallParsed` for each completed call and return the calls as `ChatMessage.toolCalls` (`ToolCall`: id,
  name, JSON arguments). `ChatOptions.toolChoice` (`Auto`, `None`, `Required`, `Named`) and `parallelToolCalls` steer
  them; `ChatRole.TOOL` / `ChatMessage.tool(callId, content)` passes a tool's result back, and
  `ChatMessage.assistant(content, reasoning, toolCalls)` an earlier call. Works for the formats llama.cpp's chat parser
  knows (Qwen 2.5 / 3, Llama 3.x, Mistral Nemo, Hermes, gpt-oss, ...) or finds from the template. Experimental.
- C ABI (#408): `kggml_llama_sampler_params` gained lazy grammars (`grammar_lazy`, trigger patterns and tokens) and a
  grammar prefill; the agent add-on's `kggml_llama_agent_session_init` takes a tools document, and
  `kggml_llama_agent_session_tool_call_count` / `kggml_llama_agent_session_json` return the parsed calls and the
  sampling constraints.
- **Progress and live segments for long Whisper transcriptions** (#409): `WhisperEngine.transcribeEvents(samples)` (`FloatArray` and `ShortArray`) returns a `Flow<TranscriptionEvent>` that emits the new `TranscriptionEvent.Progress(percent, processedMs)` and each `CommittedSegment` as soon as whisper.cpp finalizes it, then `Completed`; its segments equal `transcribe()`'s. Cancelling the collection stops the native decode promptly and keeps the segments already emitted. `transcribe(samples, …, onEvent)` reports the same events and still returns the full `TranscriptionResult`. Both are experimental (`@ExperimentalKggmlApi`) extension functions on `WhisperEngine` in `com.donfuldauer.kggml.whisper` (import `transcribeEvents` / `transcribe`). New C ABI function `kggml_whisper_transcribe_with_callbacks`.
- **Live image previews while denoising** (#410, experimental): `DiffusionGenerationParams(preview = DiffusionPreview(mode, everySteps, denoised))` adds `DiffusionEvent.Preview(step, totalSteps, image)` events to `DiffusionEngine.generate`, so an app can show the picture forming and cancel a bad seed early. `DiffusionPreviewMode.PROJECTION` is nearly free (a latent-to-RGB projection), `TAESD` decodes with the tiny autoencoder of `DiffusionModelFiles.taesdPath`, `VAE` with the full VAE. Previews never stall the sampler: a slow collector gets only the newest one. Concurrent engines each receive only their own previews. The showcase's Image Studio shows them.
- `DiffusionEngineOptions(previewTaesdOnly = true)` (#410, experimental): with a `taesdPath`, use TAESD only for previews and keep the full VAE for the final image.
- C ABI (#410): `kggml_diffusion_generate_params` gained `preview_mode`, `preview_interval`, `preview_noisy` and `preview_cb`, and `kggml_diffusion_context_params` gained `tae_preview_only` (appended; initialise both with their `*_default_params()` functions).
- **LoRA adapters for image generation** (#411): `DiffusionGenerationParams.loras` takes up to 16 `DiffusionLora(path, weight)` files (`.safetensors`, `.ckpt`, GGUF; kohya / diffusers / ComfyUI layouts) per generation, and `DiffusionEngineOptions.loraApplyMode` (`AUTO`, `MERGE`, `RUNTIME`) chooses whether they are merged into the weights or applied during sampling. A missing, empty or oversized file, a LoRA for another model architecture or one whose shapes do not fit the model throws `InvalidInputException` naming the file instead of being silently ignored or aborting the process. Experimental API.
- The showcase's Diffusion Studio has a LoRA file field and strength slider (#411).
- `RuntimeInfo.cpuKleidiAi` (experimental) and the C function `kggml_runtime_cpu_kleidiai_active()` report whether the
  KleidiAI kernels run on this device (#412); the engines' system info strings list `KLEIDIAI = 1` too.
- **Inference timing statistics** (#413): `TokenEvent.Completed.timings` and `GenerationResult.timings` report the prompt and generation speed (tokens per second) and the time to first token of every llama generation and chat (and `ChatReply.timings` of `chatEvents` / `chatReply`), `TranscriptionResult.timings` and the `TranscriptionEvent.Completed.timings` of a stream or of `transcribeEvents` (#409) the Whisper encoder and decoder time and the real-time factor, and `LlamaEngine.loadMs` / `WhisperEngine.loadMs` the model load time. Times are measured on the engine's thread, so waiting for the engine or for a slow collector is left out (`InferenceTimings`, experimental). The native whisper library exports `kggml_whisper_get_timings()` / `kggml_whisper_state_get_timings()`.
- The showcase's chat and Whisper Studio status lines show the engine-reported tok/s, time to first token and real-time factor (#413).

### Fixes

- **Concurrent transcription** (#495). Independent TranscribeEngine instances can start decoding in parallel
  without racing on the native tensor dumper's initialization. This also covers the FastConformer add-on.
- **Moonshine streams keep committing after a revision** (#501): when Moonshine revised text it had already committed
  (a comma, a capital), `TranscribeEngine.transcribeStream` stopped emitting `CommittedSegment` events until the stream
  or VAD turn ended and reported the rest only as `PartialHypothesis`. The committed text now keeps growing with the
  words the model has settled on after it; text already committed is still never rewritten.

### Performance

- **Arm KleidiAI kernels in the CPU backend** (#412): on arm64 Android, iOS, macOS and Linux, ggml's CPU backend now
  runs matrix multiplications of Q4_0, Q4_K, Q8_0, Q6_K and F32 weights (on SME2 cores also multi-row F16 ones,
  such as attention over an F16 KV cache) with Arm's KleidiAI micro-kernels when the CPU has the dot product
  instructions, for faster llama prompt processing and decoding on the CPU. It needs no code change. Each Android
  dot-product CPU module grows by about 131 KiB (stripped); the ARMv8.0 module, Windows arm64 and x86_64 are
  unchanged.

### Platforms & distribution

- `kggml-transcribe` adds about 0.34 MB of native code per Android ABI (`libkggml_transcribe` with the Moonshine
  streaming family only, plus its JNI bridge); it is never pulled in by `kggml-whisper` (#402).
- **FastConformer native add-on** (#403): `libkggml_transcribe_fastconformer` holds transcribe.cpp's `parakeet` family (NVIDIA FastConformer: Parakeet TDT v3, the cache-aware streaming Nemotron 3.5 ASR) as an add-on to `libkggml_transcribe`, so apps that use only Moonshine do not ship its ~460 KB (Android arm64-v8a). It registers with the engine at run time; a FastConformer model loaded without it fails with an error naming `com.donfuldauer:kggml-transcribe-fastconformer` and `FastConformer.install()`.
- New optional artifact `com.donfuldauer:kggml-llama-agent` (#407), in `kggml-bom`, on Android, iOS, macOS and the JVM
  desktop: about 2.3 MB stripped per Android ABI (2.5 MB on `x86_64`), only for apps that parse reasoning.
- KleidiAI v1.32.0 (Apache-2.0) is a new pinned native dependency of `kggml-runtime`, compiled from the
  `kggml-runtime/native/third_party/kleidiai` submodule (`git submodule update --init` when building from source;
  `-DKGGML_CPU_KLEIDIAI=OFF` builds without it). Its symbols stay internal to the Kggml libraries, so an app that also
  ships another KleidiAI copy links and runs both (#412).

### Upgrading

- **`TranscribeEngineOptions` and `TranscribeModelInfo` gained a property** (#403; experimental, new in this release): code compiled against a 0.6.0 snapshot that calls their constructors or `copy` must be recompiled; source that names its arguments, or leaves the new ones at their defaults, needs no change.
- A conversation passed to `chat`, `chatText` or `formatChat` whose last message is an ASSISTANT message is now
  continued (prefill) instead of being followed by a new assistant turn (#407). To keep the old behaviour, end the
  conversation with a USER message.
- C ABI: `kggml_llama_chat_message` gained `reasoning` / `reasoning_len` (#407); C code that fills the struct
  positionally must set them (`NULL` / `0` for none).
- `ChatEvent` has a new subtype, `ChatEvent.ToolCallParsed` (#408): an exhaustive `when` over `ChatEvent` needs a
  branch for it (`is ChatEvent.ToolCallParsed -> Unit` when tools are not used). `ChatMessage` gained `toolCalls` and
  `toolCallId`, `ChatMessage.assistant` a `toolCalls` parameter and `ChatOptions` the `tools`, `toolChoice` and
  `parallelToolCalls` options, all with defaults; code compiled against an earlier 0.6.0 snapshot recompiles.
- C ABI: `kggml_llama_sampler_params` gained the lazy-grammar and prefill fields at its end (#408); C code that fills
  the struct field by field rather than through `kggml_llama_sampler_default_params` must zero them.
- `TranscriptionEvent` has a new subclass, `TranscriptionEvent.Progress` (#409), emitted only by the new offline APIs: `transcribeStream` never emits it, but an exhaustive `when` over `TranscriptionEvent` needs a branch for it (`else -> Unit`, or `is TranscriptionEvent.Progress` with `@OptIn(ExperimentalKggmlApi::class)`).
- `DiffusionEvent` has a new subclass, `DiffusionEvent.Preview` (#410): a `when` over `DiffusionEvent` without an `else` branch needs a `Preview` branch (with `@OptIn(ExperimentalKggmlApi::class)`) to compile. It is only emitted when `DiffusionGenerationParams.preview` is set.
- The full constructors and `copy` of `DiffusionEngineOptions` and `DiffusionGenerationParams` gained `previewTaesdOnly` / `preview` after `loraApplyMode` / `loras` (#410): source with named arguments is unaffected; code compiled against a 0.6.0 snapshot that passed `loraApplyMode` or `loras` must be recompiled.
- `TokenEvent.Completed` and `TranscriptionEvent.Completed` emitted by the engines now carry `timings` (#413), which take part in their data-class equality: a test that compares them with one built by hand compares `copy(timings = null)` or the individual properties instead. `GenerationResult` and `TranscriptionResult` equality ignores `timings`, so two runs of the same deterministic call still give equal results.
- The experimental `ChatReply` (#407) gained a fourth constructor parameter, `timings` (#413, default `null`); its `copy` and `componentN` functions changed with it, and two replies with different `timings` are no longer equal (compare `copy(timings = null)`).

### Internal

- The cinterop definitions of `kggml-diffusion` and `kggml-llama` now list `macosArm64` among the Kotlin/Native targets they bind, as the add-on definitions already did; the bindings themselves are unchanged (documentation drift fix).
- **Shared voice-activity gate** (#402): the energy VAD turn detector and the lock-free PCM ring buffer behind
  `WhisperEngine.transcribeStream` moved from `:kggml-whisper` into `:kggml-core-api` (`@InternalKggmlApi`), so the
  upcoming Moonshine streaming engine cuts its stream into turns with the same code. Whisper's streaming behaviour and
  its `VadConfig` / `VadDetector` API are unchanged.
- **One PCM converter for every speech engine** (#402): the native resampler and downmixer moved from `libkggml_whisper`
  into `libkggml_runtime` as the `kggml_pcm_*` C functions (`kggml_pcm.h`), so Whisper and the upcoming
  Moonshine engine share one copy. `WhisperEngine`, its Kotlin API and the `kggml_whisper_pcm_*` /
  `kggml_whisper_resampler_*` C functions behave as before (they forward to the runtime), and `libkggml_whisper`
  shrinks by the converter's size.
- **Moonshine in the showcase and benchmarks** (#402): the showcase's Model Manager offers Moonshine streaming tiny
  (`kggml-transcribe`) next to the Whisper models, and its Whisper screen dictates and transcribes files with either
  engine through `SpeechToTextEngine`. The benchmark suite gains `transcribe` scenarios (whole clip and 20 ms
  streaming, with real-time factor and word error rate), and the root README documents `kggml-transcribe`.
- **transcribe.cpp native layer** (#402): `libkggml_transcribe`, the pinned transcribe.cpp runtime with its Moonshine
  streaming model family behind a `kggml_transcribe_*` C ABI, linked against `:kggml-runtime`'s ggml, is built and
  tested on Linux, macOS and Windows. It is not published yet: the Kotlin `TranscribeEngine` follows.
- **FastConformer benchmarks** (#403): the extended benchmark set runs Nemotron 3.5 ASR streaming and Parakeet TDT v3 (Q4_K_M) through `TranscribeEngine`, next to the Whisper and Moonshine scenarios on the same clip.
- **FastConformer models in the showcase** (#506): the showcase's Model Manager offers NVIDIA's Nemotron 3.5 ASR
  streaming and Parakeet TDT v3 (with its CC BY 4.0 attribution), and its Whisper screen installs
  `kggml-transcribe-fastconformer` (`FastConformer.install()`) to dictate and transcribe with them, with a stream chunk
  size picker for Nemotron 3.5 (`TranscribeEngineOptions.streamChunkMs`).

### Known limitations

- **PowerVR Vulkan exclusion:** Imagination PowerVR GPUs (e.g., Pixel 10/11 Tensor) are excluded from Vulkan by default and fall back to CPU (`KGGML_VULKAN_ALLOW_POWERVR=1` overrides); `backendFallbackReason` says so.
- **Desktop Vulkan:** `kggml-runtime-vulkan` ships desktop modules for `linux-x86_64` and `windows-x86_64` only (no `linux-aarch64` / `windows-aarch64`; Apple platforms use Metal).
- **One ggml per app:** an app cannot ship another copy of ggml, whisper.cpp, llama.cpp or stable-diffusion.cpp next to Kggml. A second static copy fails the Apple link and a second dynamic copy is warned about at runtime, but a static library that only calls ggml links against Kggml's copy undetected, and copies built with hidden symbols are not seen (#285; README, "One ggml per app").
- **No KleidiAI kernels on Windows arm64:** Arm's KleidiAI matrix-multiplication kernels run in the CPU backend on arm64 Android, iOS, macOS and Linux (`RuntimeInfo.cpuKleidiAi`), but not in the `windows-aarch64` desktop library: its LLVM clang build cannot assemble KleidiAI's Windows assembly, which is written for MSVC's `armasm64` (#412).
- **No Swift-only distribution:** the Apple native code ships only inside the Kotlin klibs; there is no Swift package or xcframework for apps without a Kotlin shared module (#285).
- **Android GPU `AUTO` policies** (#245) are based on Galaxy S22+ measurements; per-quantization device benchmarks are still pending.
- **llama on Android OpenCL is not yet verified on a Kggml build:** on a Galaxy S22+ (Adreno 730), Qwen2.5-0.5B's greedy text on `GPU_OPENCL` differs from the CPU's at a near-tie (its third token, 0.04 logits apart), as any two backends may; its distribution matches the CPU's as closely as another CPU kernel's (KL divergence 0.0036, top-1 agreement 96.7 %). That was measured on upstream builds at Kggml's pins, without Kggml's OpenCL patches and against a different CPU variant; the teacher-forced benchmark on a Kggml build is pending (#339). `AUTO` uses the CPU for llama on Android, so only explicit requests are affected.
- **OpenCL errors outside a tensor transfer still abort:** ggml's OpenCL backend reports a failed OpenCL call while uploading or reading tensors as an error Kggml can handle (a diffusion load falls back to the CPU, #317), but a failed call during graph compute, or another `GGML_ASSERT` in the backend, still ends the process; on Android its message is logged at FATAL priority (tag `ggml`) first. A failed transfer may also leave that one tensor's temporary OpenCL buffer allocated until the process exits.
- **Whisper RAM estimates ignore extra decoders:** `ModelInspector` / `estimatedPeakRam` sizes a Whisper model's decoder KV cache for one decoder. Temperature fallback (best of 5 by default) and `WhisperDecoding.BeamSearch` grow it to `decoders + 2` units of that cache, e.g. from about 84 MB to 587 MB on `large` with 5 decoders (README, "Memory and quantization"; #300).
- **Chat with images re-encodes them every turn:** a `LlamaEngine.chat` conversation that carries images starts a new session on each call, like `generate` with images, so every turn re-encodes its images and re-evaluates the whole prompt (#289).
- **Context shifting is not available everywhere:** M-RoPE vision models (Qwen2-VL and later) and recurrent or hybrid models (Mamba, RWKV, Jamba, Granite-H, LFM2) cannot shift (`LlamaEngine.supportsContextShift` is `false`), and a session holding images or audio does not shift either: with a `ContextShift` their generations still end with `StopReason.CONTEXT_FULL` (#290).
- **Audio prompts cost whole 30 s chunks and are not streamed:** `LlamaAudio` clips are encoded in 30 s chunks, so even a short clip costs one full encoder pass and the projector's tokens per chunk, and cancellation waits for the chunk being encoded. Realtime (streaming) audio input, stream-only projectors such as Voxtral Realtime, speech output (TTS) and AAC / M4A / Opus files (decode them to PCM with the platform first) are not supported (#297).
- **Prompt reuse on recurrent and hybrid models only extends the session:** the memory of a recurrent or hybrid model (Mamba, RWKV, Jamba, Granite-H, LFM2, Qwen3.5) keeps no state per position, so `GenerationOptions.reusePromptCache` reuses its session only when the new prompt extends all of it; a prompt that diverges earlier (another suffix after a shared prefix, or the same prompt again) clears the session and evaluates the whole prompt. To reuse a shared prefix, save it once (`score` the prefix, `saveSession`) and `restoreSession` it before each prompt (#388).
- **Encoded images have a size cap:** an encoded image (`LlamaImage`) whose header declares more than 16384 pixels per side or 8192 × 8192 pixels in all is rejected with `InvalidInputException` before decoding, so a few bytes cannot allocate gigabytes; downscale larger images first (#387).
- **Chat scope:** tool calls (#408) are parsed only by `LlamaEngine.chatEvents` / `chatReply` with the `kggml-llama-agent` add-on and a Jinja template, for the formats llama.cpp's chat parser knows or finds from the template; tools cannot be combined with `GenerationOptions.grammar`, and the engine never runs a tool itself. Reasoning is separated from the answer only by `LlamaEngine.chatEvents` with the `kggml-llama-agent` add-on, for the formats llama.cpp's chat parser finds from the template; a template it cannot analyse is parsed as content only, and builtin templates are never parsed. Prefill continues a final assistant message's content with `chat`; continuing inside its reasoning needs `chatEvents` with the add-on (#407).
- **Sampler history of image prompts:** the repetition penalties and DRY (`SamplerOptions`) see only the generated tokens of a prompt with images, not its text, since a multimodal prompt is evaluated in chunks without token ids (#298).
- **Mirostat v1 with few admissible tokens:** when a grammar or `-infinity` logit biases leave fewer candidates than llama.cpp's Mirostat v1 estimate reads (its 100 most likely tokens), the estimate degenerates (upstream computes `log(0/0)` and converts the resulting NaN cutoff to an integer, which C++ leaves undefined), so that step's truncation is unspecified, in practice usually the single most likely token; use `Mirostat.V2`, which has no such window, with grammars or bans (#298).
- **LoRA adapter scope:** `LlamaEngine` loads its LoRA adapters with the model and only changes their scales afterwards (create another engine for other adapter files); activated LoRA (aLoRA) adapters and control vectors are not supported, and an adapter llama.cpp rejects after Kggml's header checks (wrong tensor shapes, a truncated file, a buffer that could not be allocated) fails with one message that cannot tell these apart (the native log says which) (#296).
- **Speculative decoding scope:** `LlamaDraftModel` supports a separate draft model with greedy drafting only: recurrent and hybrid models (as model or draft), drafters with model-specific heads (EAGLE-3, MTP, DFlash), n-gram drafting and rejection-sampling verification are not supported; image prompts decode without the draft, and the draft drafts without the generation's grammar and LoRA adapters, which lowers acceptance but never changes the output (#299).
- **Diffusion on GPUs that cannot build some Vulkan pipelines** (e.g. Adreno 730, #231): only SD 2.x models (SD 2.1, SD-Turbo) compute on the GPU while loading, so only they fall back to the CPU at load; for other model families (SD 1.x, SDXL, SD3, Flux) `AUTO` / `GPU_VULKAN` load on Vulkan and the first generation throws `NativeFailureException`; reload with `CPU_ONLY` (#318).
- **Diffusion image-to-image inputs:** `DiffusionImageToImageParams` takes one RGB init image of exactly the requested size and an optional mask; reference images of edit models (Flux Kontext, Qwen-Image-Edit, FLUX.2), ControlNet control images, PhotoMaker, hires fix and encoded (PNG / JPEG) input are not supported, and a non-tiled VAE encode, like a non-tiled decode, cannot be cancelled midway (#291).
- **Diffusion LoRAs** (#411): Wan high-noise LoRAs and the `<lora:name:w>` prompt syntax are not supported; loading (and with `MERGE`, merging) LoRAs before the first denoising step cannot be cancelled midway; with `DiffusionLoraApplyMode.MERGE` a LoRA file must not change while it is merged (a changed file fails the next generation until the engine is reloaded). The CI tests check LoRA parsing, the model check and the merge arithmetic on generated tensors, not whole images: no SD model is small enough to be a test fixture (`docs/MANUAL_VERIFICATION.md`).
- **Diffusion live previews:** `DiffusionPreviewMode.PROJECTION` sends no previews for models stable-diffusion.cpp has no latent-to-RGB projection for (a warning in the native log), a `TAESD` or `VAE` preview decode in flight is not interrupted by a cancellation (like a non-tiled final decode), and a collector slower than the previews receives only the newest one (#410).
- **Diffusion native libraries are a matched set:** `kggml_diffusion`, `kggml_diffusion_jni` and the `kggml-diffusion` jar / klib must come from the same Kggml version. The C parameter structs and JNI arrays grow under the same entry points and are not versioned, so a native override (`kggml.diffusion.native.path`, `KGGML_DIFFUSION_NATIVE_PATH`) holding libraries of another version silently ignores newer options such as live previews (#410), or passes too small a struct to a newer library; the libraries Kggml ships are always matched (`kggml-diffusion/README.md`, "Platform bindings").
- **Whisper language detection reads one window:** `WhisperEngine.detectLanguage` (and the detection of an `"auto"` transcription) only uses the first 30 s of the audio, and a stream with `"auto"` reports no language per turn: `TranscriptionEvent.CommittedSegment` carries none, so call `detectLanguage` on the turn's audio if you need it (#301).
- **Whisper cannot tell what a model was trained for:** language and translation checks go by the model's vocabulary. The distil-whisper models (`distil-large-v3`, `distil-large-v3.5`) report 100 languages (`isMultilingual` `true`) although they were trained on English only, and `large-v3-turbo` accepts `translate = true` although it was trained without translation data; such calls run and give poor results instead of failing. Only English-only (`.en`) models reject other languages and translation (README, "Choosing a Whisper model"; #400).
- **A fitted Whisper encoder window can cost accuracy:** `WhisperEncoderWindow.FitAudio` encodes less than the 30 s window Whisper was trained on; tiny.en repeats or invents words with it (word error rate 8 instead of 0.09 on the benchmark clip), and upstream reports the same for large-v3 and its turbo variant, while base.en showed no loss. `Full` stays the default; measure your model before turning it on (README, "Shorter encoder window for live dictation"; #399).
- **Silero VAD scope:** the VAD runs on the CPU only (whisper.cpp disables its GPU path), a detection can only be cancelled between its 30.72 s blocks of audio, `TranscriptionOptions.vad` is not available inside `transcribeStream` (streams use `VadConfig.detector`), and Kggml ships no VAD model: apps download `ggml-silero-v6.2.0.bin` themselves (#302).
- **Whisper progress is coarse:** `WhisperEngine.transcribeEvents` and `transcribe(…, onEvent)` report progress once per 30 s decoder window (whisper.cpp's `progress_callback`), so a clip under 30 s goes from 0 straight to 100 %, and with `TranscriptionOptions.vad` the percentage counts the detected speech, so `Progress.processedMs` is an estimate. `TranscriptionEvent.Completed` carries no language: use `transcribe(…, onEvent)`, whose result has it (#409).
- **Microphone consent on macOS cannot be detected:** without the user's microphone consent, macOS (Kotlin/Native and the JVM) hands `kggml-audio` silence instead of an error, so `MicrophoneCapture` cannot report `PERMISSION_DENIED` there. iOS reports it; Android reports it when `AudioRecord` throws, but some devices hand out an uninitialized recorder instead, reported as `UNAVAILABLE` (its message names the missing permission as one cause) (#287).
- **FastConformer scope (`kggml-transcribe-fastconformer`):** NVIDIA's Nemotron 3.5 ASR streaming and Parakeet TDT v3 are 0.6B-parameter models (about 0.5 GB at Q4_K_M, Whisper small to medium in cost), meant for high-end phones and desktops. A cache-aware streaming model streams only at the chunk sizes it was trained with (`TranscribeModelInfo.streamChunkSizesMs`); Parakeet TDT v3 is offline, so `transcribeStream` transcribes it voice-activity turn by turn instead of as a native stream. The family's multi-talker and diarization paths are not exposed, and the same backend limits as Moonshine apply (`GPU_OPENCL` and `NPU_COREML` fall back). CI runs synthetic models only; real-model accuracy and speed are checked by hand before a release. As for diffusion, `kggml_transcribe`, `kggml_transcribe_jni`, the add-on's libraries and the jars must come from the same Kggml version: a native override (`kggml.transcribe.native.path`) holding libraries of another version is not supported (#403).
- **Upscaler on Metal: no nil-buffer detection:** `kggml-upscaler` refuses a Metal device whose working set cannot hold the model plus a 256 MiB compute reserve, but unlike `DiffusionEngine` (#239) it does not watch ggml's log for graphs computed on unallocated Metal buffers, so a Metal device that runs out of memory mid-upscale could return a garbage image instead of failing; use `CPU_ONLY` if a result looks wrong (#292).
- **Moonshine streaming scope (`kggml-transcribe`):** only transcribe.cpp's `moonshine_streaming` family is built, and its published models are English only; Moonshine reports no timestamps (a `CommittedSegment` spans the audio fed since the previous one, words carry none) and no language detection. A Moonshine decode covers at most 81.92 s of audio (its position table): `transcribe` rejects a longer recording with `InvalidInputException` (split it, or stream it with a VAD), and a stream continues in a new native stream after 81.92 s, which can cut a word at that boundary; the decode cost of a stream also grows with its length, so long dictation needs `SpeechStreamOptions.vad`. When the model revises text it already committed (a comma, a capital), the committed text keeps its first form (committed text is never rewritten) and only the words after it follow the revised hypothesis (#501). `GPU_OPENCL` and `NPU_COREML` fall back (transcribe.cpp has no such backend), `gpuLayers` and device profiles are ignored, and unlike `WhisperEngine` there is no iOS app-lifecycle hook that moves a Metal engine to the CPU when the app goes to the background: use `CPU_ONLY` for background transcription on iOS (#402).

## 0.5.0 — 2026-12-17

### New APIs

- **Microphone capture module `kggml-audio`** (#287, experimental): `MicrophoneCapture(MicrophoneConfig())` turns the
  device microphone into the `Flow<FloatArray>` that `WhisperEngine.transcribeStream` takes, on Android
  (`AudioRecord`), iOS and macOS (`AVAudioEngine`) and JVM desktops (`javax.sound.sampled`). Collecting `frames()`
  opens the microphone and cancelling releases it; `format()` reports the rate the device delivers. Audio is buffered
  on its own thread: with the default `CaptureOverflow.FAIL` a full buffer ends the flow with `OVERFLOW` instead of
  dropping audio silently, and `DROP_OLDEST` drops the oldest chunk instead (for level meters). iOS audio session
  handling, interruptions and route changes are built in (`AppleAudioSession`), and failures are an
  `AudioCaptureException` with a `reason`. Add `implementation("com.donfuldauer:kggml-audio")`; no engine depends on
  it. Setup per platform: `kggml-audio/README.md`.
- **Image-to-image and inpainting** (#291, experimental): `DiffusionEngine.generate(params, DiffusionImageToImageParams(initImage, mask, strength))` and the matching `generateImage` overload start from an existing RGB picture instead of noise; an optional 1-channel mask repaints only its white (`>= 128`) region. Load the engine with `DiffusionEngineOptions(imageToImage = true)`, which also loads the VAE encoder (about 34M parameters for SD 1.x); `DiffusionModelInfo.supportsImageToImage` reports it. The init image must be exactly the requested size, and its pixels are passed to native code without a Kotlin-side copy.
- **`DiffusionPhase.VAE_ENCODE_TILES`** (#291, experimental): with `vaeTiling = true`, the tiles of an image-to-image request's VAE encode are reported before the denoising steps. Every phase now comes from native code (`kggml_diffusion_progress_phase()` in the C ABI) instead of being guessed from the step sequence.
- **`kggml-upscaler`: ESRGAN image upscaling** (#292, experimental): a new optional module, `com.donfuldauer:kggml-upscaler`, upscales any RGB image 2x or 4x on device with an ESRGAN / Real-ESRGAN model (`.pth`, `.safetensors` or a converted `.gguf`, e.g. `RealESRGAN_x4plus_anime_6B.pth`) using stable-diffusion.cpp's upscaler. `ImageUpscaler(modelPath, backendConfig, options)` loads the model; `upscale(image)` streams `UpscaleEvent.Progress` per tile and ends with `Completed` or a typed `Error`, and `upscaleImage(image)` returns the result. The model decides the factor (`ImageUpscaler.scale`); `ImageUpscalerOptions.tileSize` bounds the compute buffer, and cancellation takes effect between tiles. It needs no diffusion model and does not depend on `kggml-diffusion`: its native library is about 0.8 MB per Android ABI. `UpscalerImage` is packed RGB8; an RGB `DiffusionImage` converts without a copy.
- **LoRA adapters for `LlamaEngine`** (#296, experimental): list fine-tuned adapters (GGUFs converted with llama.cpp's
  `convert_lora_to_gguf.py`) in `LlamaEngineOptions(loraAdapters = listOf(LlamaLoraAdapter(path, scale)))`. They load
  with the model and apply to generation, chat, scoring and `embed()`; `LlamaEngine.setLoraScales(...)` changes their
  scales at run time (`0` disables one without unloading it) and `loraScales` reads them. A change of the active
  adapters clears the session, since its KV cache was computed with the old weights, and saved sessions only restore
  on an engine with the same active adapters and scales. An adapter that does not fit the model (not an adapter,
  another architecture, wrong tensor shapes, a truncated file) fails the engine's creation with a typed
  `InvalidInputException` or `ModelLoadException`; activated LoRA (aLoRA) adapters are rejected. `kggml-model-manager`
  adds `estimateLoraAdapterRam(header)`. See `kggml-llama/README.md`, "LoRA adapters".
- **Audio input for audio-language models** (#297, experimental): with the `kggml-llama-multimodal` add-on and a
  projector that has an audio encoder (Qwen2-Audio, Qwen2.5-Omni, Ultravox, Voxtral, Gemma 4, Granite Speech, ...),
  `LlamaEngine.generate(prompt, media, options)` / `generateText(prompt, media, options)` and `ChatMessage.user(content,
  media)` take `LlamaAudio` clips, alone or mixed with images (`LlamaMedia`, in marker order). `LlamaAudio.Pcm` /
  `Pcm16` take interleaved float / 16-bit PCM at any rate and channel count, `LlamaAudio.Encoded` WAV / MP3 / FLAC
  bytes; each clip is converted to the projector's mono rate in memory (no temporary files). `supportsAudio` and
  `audioSampleRate` report what the loaded projector accepts. Every started 30 s of audio costs one encoder pass and
  its tokens; cancellation is checked between 30 s chunks.
- C ABI of the add-on: `kggml_llama_media` and `kggml_llama_mtmd_tokenize_media()` take images and audio clips
  (float / 16-bit PCM or encoded) in one call (#297).
- **Speculative decoding for `LlamaEngine`** (#299, experimental): `LlamaEngineOptions(draftModel = LlamaDraftModel(path))`
  loads a small draft model that shares the model's tokenizer (e.g. Qwen2.5-0.5B-Instruct for Qwen2.5-7B-Instruct).
  For text prompts of `generate` and `chat` it proposes up to `maxDraftTokens` tokens per step, which the model checks
  in one batched decode with the generation's own sampler: the output is the same as without a draft (sampler
  settings, grammar, stop rules and seed), only faster when drafts are accepted. `LlamaEngine.speculativeStats` reports
  the steps, drafted and accepted tokens and the acceptance rate (`resetSpeculativeStats()` zeroes them). A draft whose
  vocabulary does not match the model, or a recurrent / hybrid model or draft, fails the engine's creation with
  `InvalidInputException`; a missing draft file with `ModelLoadException`. Image prompts decode without the draft. See
  `kggml-llama/README.md`, "Speculative decoding".
- **Silero voice activity detection** (#302, experimental): with `WhisperEngineOptions(vadModelPath = ...)` (a Silero
  VAD model in whisper.cpp's format, e.g. `ggml-silero-v6.2.0.bin`), `TranscriptionOptions(vad = SileroVadOptions())`
  decodes only the detected speech: long recordings with much silence transcribe faster and Whisper's hallucinations on
  silence and noise ("Thank you.", repeated phrases) mostly go away. Segment, word and token times still refer to the
  whole input, and `TranscriptionResult.speechRegions` lists what was decoded. `WhisperEngine.detectSpeech` returns the
  speech regions without transcribing, and `WhisperEngine.hasVadModel` tells whether an engine has a VAD model. The VAD
  always runs on the CPU, so it is safe in the iOS background.
- **Silero turn detection for streams** (#302, experimental): `VadConfig(detector = VadDetector.Silero())` segments
  `transcribeStream` turns with a neural VAD instead of the energy gate (`VadDetector.Energy`, still the default and
  unchanged), which keeps working in background noise where an energy threshold never ends a turn or clips quiet
  speech. Each stream runs its own Silero state on the engine's thread.
- The native C ABI gains `kggml_whisper_vad_*` (load, window size, reset, abort, streaming probabilities, offline
  speech regions), the `vad` / `vad_params` fields of `kggml_whisper_transcribe_params` and
  `kggml_whisper_[state_]speech_region_count` / `_get_speech_region` (#302).
- **Shorter Whisper encoder window for live dictation** (#399): `TranscriptionOptions.encoderWindow = WhisperEncoderWindow.FitAudio()` encodes a window fitted to each call's audio (its length plus a 2 s margin) instead of a fixed 30 s, for every speech turn and partial hypothesis of `transcribeStream` and every short `transcribe`. Longer input, Core ML encoders and language detection keep the full window. Experimental; `WhisperEncoderWindow.Full` stays the default.
- **Tokenizer add-ons for the DiT diffusion models** (#450): `kggml-diffusion` now embeds only the CLIP vocabulary of
  SD 1.x / 2.x / XL. The other text-encoder vocabularies are four optional, experimental modules, each installed once
  with its `install()`:
  - `com.donfuldauer:kggml-diffusion-tokenizer-t5` (`T5Tokenizer`): SD3 / 3.5, FLUX.1, Chroma, Anima;
  - `com.donfuldauer:kggml-diffusion-tokenizer-umt5` (`Umt5Tokenizer`): Wan 2.1 / 2.2;
  - `com.donfuldauer:kggml-diffusion-tokenizer-qwen` (`QwenTokenizer`): Qwen-Image (+ Edit), Z-Image, Ovis-Image,
    FLUX.2 klein, HiDream-O1, Anima;
  - `com.donfuldauer:kggml-diffusion-tokenizer-mistral` (`MistralTokenizer`): FLUX.2, ERNIE-Image.
- **`kggml-llama-multimodal`, an optional add-on for image input** (#450): libmtmd, the projector runtime vision
  models need, moved out of `kggml-llama` into this module. Add `com.donfuldauer:kggml-llama-multimodal` and call
  `LlamaMultimodal.install()` once before creating a `LlamaEngine` with `LlamaEngineOptions.projectorPath`
  (experimental, like the rest of vision input). `LlamaMultimodal.isInstalled` tells whether it is registered.

### Fixes

- **No more silently truncated paths**: a model path, LoRA adapter, draft model or projector path, or GBNF grammar that
  contains a NUL character (U+0000) is rejected instead of being cut short at the NUL, which loaded the file the prefix
  names or ignored the rest of the grammar. `LlamaEngine`, `LlamaLoraAdapter`, `LlamaDraftModel`, `LlamaEngineOptions`,
  `LlamaGrammar.gbnf` and `DiffusionModelFiles` (every path; also the `DiffusionEngine(modelPath)` factory) throw
  `IllegalArgumentException`; `WhisperEngine` throws `InvalidInputException` on every platform, as the JVM and Android
  already did (on iOS and macOS the prefix was loaded).
- Model downloads: transport error messages (JVM, Android, iOS and macOS) no longer contain a URL's query or user info,
  including those of a malformed URL or of a scheme-relative redirect `Location`, so a presigned redirect's signature
  (for example `X-Amz-Signature`) or a password does not end up in logs.
- `HuggingFaceResolver`: a cached sidecar of a pinned reference that names another commit than the pinned one is
  ignored and resolved again, as other mismatched sidecars already were.
- `HuggingFaceResolver` follows the Hub tree listing's next page wherever `rel="next"` appears in the `Link` header
  (after other parameters, or in a list such as `rel="prev next"`), and no longer takes `rel="nextfoo"`, or a link
  with an `anchor` (about another resource), for it.
- `ModelCache`: a model downloaded again after its last `touch` ranks by its new modification time, so the fresh copy
  is no longer the first to be evicted. `ModelCacheEntry.lastAccessMillis` is the later of the two; a modification
  time unchanged since the touch (even one in the future) never overrides it.
- `GgufModelHeader.parse` rejects a header that names a tensor twice with `ModelFormatException` instead of counting it
  twice in the parameter count and the RAM estimate.
- `DiffusionEngine`: a model or component path that is a directory fails with `ModelLoadException` "… is a directory"
  instead of "… is empty".
- Android: when the best ggml CPU backend variant for the device cannot be registered, the runtime falls back to the
  next best supported one instead of failing to initialise.
- iOS / macOS / Android: the CPU backend variant name returned by the runtime stays valid for the life of the process,
  as documented, even when it was read before the variant was chosen.
- JVM: retrying after a failed load of the bundled native runtime never loads a second copy of ggml into the process.
- `MicrophoneCapture` (JVM, Android): a platform `Error` while opening or reading the microphone (for example
  `NoClassDefFoundError` or `UnsatisfiedLinkError`) ends `frames()` with `AudioCaptureException` as documented, instead
  of the raw `Error`.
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
- `LlamaEngine`: a generation now reads a copy of the collections in its `GenerationOptions` (`stopSequences`,
  `SamplerOptions.logitBias`, `DryOptions.sequenceBreakers`), taken when it is requested and checked again as the
  constructors check them. A mutable list or map changed after the options were built can no longer slip past
  validation: an empty stop sequence used to stop every generation after its first token, and a negative token id or
  `NaN` bias reached llama.cpp. Such options now make `generate`, `generateText` and `chat` throw
  `IllegalArgumentException`, and changing the collections after the call no longer affects the running generation.
- Audio bytes (WAV / MP3 / FLAC) passed as a `LlamaImage.Encoded` are rejected with `InvalidInputException` naming
  `LlamaAudio.Encoded`, instead of reaching libmtmd as an undocumented audio chunk (#297). Audio sent to a projector
  whose audio input is stream-only or a speech-output voice reference can no longer reach a libmtmd assertion that
  aborted the process: such projectors report `supportsAudio == false` and the clip is rejected first.
- whisper.cpp's `INFO` / `DEBUG` lines of its VAD (several per detection) no longer reach the log, on every platform;
  warnings and errors still do (#302). On platforms other than Android, whisper.cpp's messages now go through ggml's
  logger (the output is the same unless an app installs its own ggml logger, which then receives them too, provided
  it is installed before the first Whisper model or VAD model is loaded: the filter forwards to the logger it finds
  then).
- A truncated or otherwise invalid Silero VAD model no longer leaks its partly loaded native context, and a model file
  cut short anywhere after its header (no weights, or inside its last tensor) is rejected (`ModelLoadException`)
  instead of loading with incomplete weights (#302).
- **`translate = true` on an English-only Whisper model is rejected** (#400): whisper.cpp only translates with multilingual models, so on a `.en` model the option was silently ignored and the call returned an English transcript. `transcribe` and `transcribeStream` now throw `InvalidInputException` when they are called, before any audio is processed, like a non-English `language` on such a model (#301).
- **Choosing a Whisper model** (#400): the README compares OpenAI's multilingual, `.en` and `large-v3-turbo` models with the distil-whisper models (`distil-large-v3`, `distil-large-v3.5`, MIT), which load unchanged: languages, translation, file sizes, peak RAM and where to download them. The `TranscriptionOptions.translate` KDoc says which models translate.

### Performance

- **Faster streaming turns with `FitAudio`** (#399): on the benchmark clip, streaming with base.en q8_0 took 607 ms instead of 2,708 ms (4.5×) on a 4-thread x86_64 CPU, with the same transcript. tiny.en loses accuracy with it (`docs/KNOWN_LIMITATIONS.md`).

### Platforms & distribution

- `kggml-upscaler` ships like the engines (#292): `libkggml_upscaler(_jni).so` in the AAR (`arm64-v8a`, `x86_64`), the desktop libraries for every JVM platform in the `-jvm` jar, and a prelinked `libkggml_upscaler.a` in the Apple klibs. It exports only its own C ABI, so it shares a process (and an iOS / macOS final link) with `kggml-diffusion`, which is built from the same stable-diffusion.cpp sources. It is in `kggml-bom`.
- **SD 1.x / 2.x / XL apps ship 19 MB less native code per Android ABI** (#450): `kggml-diffusion` is now 3.70 MB on
  `arm64-v8a` (4.08 MB on `x86_64`), down from 22.79 MB (23.17 MB). The vocabularies cost 2.43 MB (T5), 9.16 MB
  (UMT5), 1.68 MB (Qwen2) and 5.87 MB (Mistral) in the apps that add them. The JVM desktop jars and the Apple klibs
  of the add-ons carry their data libraries (`kggml_diffusion_vocab_<name>`) the same way as the engine's.
- **Text-only LLM apps ship 2.3 MB less native code per Android ABI** (#450): `kggml-llama` is now 4.86 MB on
  `arm64-v8a` (5.26 MB on `x86_64`), down from 7.18 MB (7.87 MB); image input costs 2.46 MB (2.75 MB) more with
  `kggml-llama-multimodal`. The JVM desktop jar and the Apple klibs of the add-on carry its library
  (`kggml_llama_mtmd`) the same way as the engines'.
- **Smaller Android apps without the CPU variants you do not need** (#450): the runtime loads the best ggml CPU variant
  that is present, so an app may leave some of the seven `arm64-v8a` variants (about 0.9 MB each) out of its APK with
  `packaging { jniLibs { excludes += ... } }`, keeping `libggml-cpu-android_armv8.0_1.so`. How, and what it costs in
  speed: the runtime's README, "Dropping CPU variants from an app". `docs/MODULES.md` lists which
  modules an app needs and what each one costs in native size.

### Upgrading

- `LlamaGrammar.jsonSchema` rejects more schemas it could not enforce, with `InvalidInputException`, instead of
  silently accepting documents they forbid: `allOf` next to `anyOf`, `oneOf`, `enum` or `const` (an `allOf` next to
  `$ref` is now merged instead of dropped); the keywords `minProperties`, `maxProperties`, `propertyNames`,
  `dependentRequired`, `dependencies`, `unevaluatedProperties`, `uniqueItems`, `contains`, `minContains`, `maxContains`
  and `unevaluatedItems` (`uniqueItems: false` and `minProperties: 0` are still accepted); a property that two `allOf`
  components define differently; and `additionalProperties: false` in an `allOf` component (or in the schema holding
  the `allOf`) that does not itself declare every property of the merged object. A `$ref` inside `allOf` must be
  local (`#/...`), as everywhere else in the schema.
- `VadConfig` rejects configurations in which `preRollMs`, `minSpeechMs` rounded up to whole detector frames and one
  more frame do not fit in `maxTurnMs`. They were accepted before, but every turn was force-split (`MAX_LENGTH`) at its
  onset.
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
- `LlamaEngine`: the `Flow` returned by `generate` (and `chat`) uses the `stopSequences`, `SamplerOptions.logitBias`
  and `DryOptions.sequenceBreakers` of its `GenerationOptions` as they were when `generate` was called, also when the
  flow is collected later or more than once. After changing such a collection, call `generate` again for the change to
  apply. A collection changed after construction so that the options' constructor would reject it now makes that call
  throw `IllegalArgumentException` instead of being used.
- `DiffusionPhase` has a new entry, `VAE_ENCODE_TILES` (#291): an exhaustive `when` over `DiffusionPhase` needs a branch for it.
- C ABI (#291): `kggml_diffusion_generate_params` gains `init_image`, `mask_image` and `strength`, and `kggml_diffusion_context_info` gains `vae_encoder`, appended at the end. C callers must initialise the params with `kggml_diffusion_generate_default_params()` (as the header always required) and rebuild against the new header. `vae_decode_only = 0` in `kggml_diffusion_context_params` now loads the VAE encoder.
- `LlamaEngine.saveSession()` now writes session format version 3, which records the active LoRA adapters (#296).
  Sessions saved by earlier versions still restore (as sessions without adapters); sessions saved by this version
  cannot be restored by earlier versions.
- `ChatMessage.images` is now `ChatMessage.media: List<LlamaMedia>` and `ChatMessage.user(content, images)` is
  `ChatMessage.user(content, media)` (#297, experimental API): a `List<LlamaImage>` still fits, but code that reads
  `message.images` or passes `images = ...` by name must use `media`. `LlamaImage` now implements `LlamaMedia`.
- The multimodal add-on's internal SPI (`@InternalKggmlApi`) changed: `LlamaMultimodalImage` is replaced by
  `LlamaMultimodalMedia`, `LlamaMultimodalBridge.tokenize` takes `media`, and `LlamaMultimodalChunksInfo.images` is
  `media` (#297). It is not public API; apps are not affected.
- The third output of the add-on's `kggml_llama_mtmd_chunks_info()` now counts media chunks (images and audio), and
  `kggml_llama_mtmd_get_caps()` reports `audio = 1` only for projectors whose audio input works in regular prompts
  (#297).
- The `LlamaEngineOptions` constructor and `copy` that take `loraAdapters` (added for 0.5.0, #296) take `draftModel`
  as a further last parameter (#299). Kotlin calls with named or default arguments are unaffected; Java and other
  positional callers of that overload pass `null` for `draftModel`.
- `TranscriptionOptions`' constructor and `copy` gained the `vad` parameter (#302). Code compiled against a
  `0.5.0-SNAPSHOT` with `encoderWindow` (the constructor signature between 0.4.0 and this change) must be recompiled
  if it calls the constructor or `copy`, also without passing `encoderWindow` (e.g. `options.copy()`, which binds to
  that snapshot's default-arguments signature); code compiled against 0.4.0 keeps working unchanged.
- C callers of the native library (#302): `kggml_whisper_transcribe_params` grew by the `vad` / `vad_params` fields
  (appended, so existing offsets are unchanged). Recompile C code against the new `kggml_whisper.h` before linking the
  new library: `kggml_whisper_transcribe_default_params` fills the whole, larger struct. The Kotlin API is unaffected.
- `TranscriptionOptions`' constructor and `copy(...)` gained a defaulted last parameter, `encoderWindow` (#399): source compatible, and the 0.4.0 constructor and `copy` stay binary compatible.
- C ABI: `kggml_whisper_transcribe_params` gained `audio_ctx` (#399), which changes the struct's size: native code that calls the C API directly must fill it with `kggml_whisper_transcribe_default_params()` and rebuild. New: `kggml_whisper_n_audio_ctx()`.
- `TranscriptionOptions(translate = true)` on an English-only (`.en`) Whisper model now throws `InvalidInputException` from `WhisperEngine.transcribe` / `transcribeStream` (#400), where it used to be ignored. Check `WhisperEngine.isMultilingual` before asking for a translation, or drop the option for English-only models.
- **SD3 / 3.5, FLUX, Chroma, Wan, Qwen-Image, Z-Image and the other DiT models need their tokenizer add-on** (#450):
  add the module for your model family (table above, or `kggml-diffusion/README.md`) through `kggml-bom` and call its
  `install()` once before creating the `DiffusionEngine`. Without it, loading such a model now throws a
  `ModelLoadException` naming the module to add (it is not a backend failure, so the engine does not fall back).
  SD 1.x / 2.x / XL models need nothing.
- **C ABI:** `kggml_diffusion_register_vocab()` and `kggml_diffusion_vocab_registered()` are new
  (`kggml_diffusion_vocab.h`); `kggml_diffusion_context_create()` returns `KGGML_STATUS_MODEL_LOAD_FAILED` for a model
  whose vocabulary is not registered.
- **Image prompts need `kggml-llama-multimodal`** (#450): an app that uses `LlamaEngineOptions.projectorPath`, images
  in `ChatMessage.user(...)` or `generate(prompt, images, options)` adds `com.donfuldauer:kggml-llama-multimodal`
  (through `kggml-bom`) and calls `LlamaMultimodal.install()` once at startup. Without it, creating an engine with a
  projector now throws `InvalidInputException` naming the dependency; text generation, chat and embeddings are
  unchanged.
- **C ABI:** the `kggml_llama_mtmd_*` functions and the `KGGML_LLAMA_IMAGE_*` constants moved from
  `libkggml_llama` / `kggml_llama.h` to the new `libkggml_llama_mtmd` / `kggml_llama_mtmd.h`, which also has its own
  `kggml_llama_mtmd_last_error()`. libmtmd's `mtmd_*` symbols are exported by `libkggml_llama_mtmd` instead of
  `libkggml_llama`. Native code calling them links the new library.

### Internal

- The showcase's Diffusion Studio gets a "Refine this image" action that runs image-to-image on the current result with a strength slider (#291).
- The showcase installs `RealESRGAN_x4plus_anime_6B` from its model catalog ("Upscaler (ESRGAN)") and its Diffusion Studio gets an "Upscale ×N" action on the current result, with tile progress and cancellation (#292).
- **Native size budgets** (#450): CI strips and measures every shipped native library after the Android build and
  fails when one grows more than 5 % past its budget (`scripts/ci/native-size-report.sh`,
  `scripts/ci/native-size-budget.txt`), so the opt-in modularity stays measurable.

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
- **Context shifting is not available everywhere:** M-RoPE vision models (Qwen2-VL and later) and recurrent or hybrid models (Mamba, RWKV, Jamba, Granite-H, LFM2) cannot shift (`LlamaEngine.supportsContextShift` is `false`), and a session holding images or audio does not shift either: with a `ContextShift` their generations still end with `StopReason.CONTEXT_FULL` (#290).
- **Audio prompts cost whole 30 s chunks and are not streamed:** `LlamaAudio` clips are encoded in 30 s chunks, so even a short clip costs one full encoder pass and the projector's tokens per chunk, and cancellation waits for the chunk being encoded. Realtime (streaming) audio input, stream-only projectors such as Voxtral Realtime, speech output (TTS) and AAC / M4A / Opus files (decode them to PCM with the platform first) are not supported (#297).
- **Prompt reuse on recurrent and hybrid models only extends the session:** the memory of a recurrent or hybrid model (Mamba, RWKV, Jamba, Granite-H, LFM2, Qwen3.5) keeps no state per position, so `GenerationOptions.reusePromptCache` reuses its session only when the new prompt extends all of it; a prompt that diverges earlier (another suffix after a shared prefix, or the same prompt again) clears the session and evaluates the whole prompt. To reuse a shared prefix, save it once (`score` the prefix, `saveSession`) and `restoreSession` it before each prompt (#388).
- **Encoded images have a size cap:** an encoded image (`LlamaImage`) whose header declares more than 16384 pixels per side or 8192 × 8192 pixels in all is rejected with `InvalidInputException` before decoding, so a few bytes cannot allocate gigabytes; downscale larger images first (#387).
- **Chat scope:** `LlamaEngine.chat` always opens a new assistant turn: continuing a partial assistant message ("prefill") and tool calls are not supported (#289).
- **Sampler history of image prompts:** the repetition penalties and DRY (`SamplerOptions`) see only the generated tokens of a prompt with images, not its text, since a multimodal prompt is evaluated in chunks without token ids (#298).
- **Mirostat v1 with few admissible tokens:** when a grammar or `-infinity` logit biases leave fewer candidates than llama.cpp's Mirostat v1 estimate reads (its 100 most likely tokens), the estimate degenerates (upstream computes `log(0/0)` and converts the resulting NaN cutoff to an integer, which C++ leaves undefined), so that step's truncation is unspecified, in practice usually the single most likely token; use `Mirostat.V2`, which has no such window, with grammars or bans (#298).
- **LoRA adapter scope:** `LlamaEngine` loads its LoRA adapters with the model and only changes their scales afterwards (create another engine for other adapter files); activated LoRA (aLoRA) adapters and control vectors are not supported, and an adapter llama.cpp rejects after Kggml's header checks (wrong tensor shapes, a truncated file, a buffer that could not be allocated) fails with one message that cannot tell these apart (the native log says which) (#296).
- **Speculative decoding scope:** `LlamaDraftModel` supports a separate draft model with greedy drafting only: recurrent and hybrid models (as model or draft), drafters with model-specific heads (EAGLE-3, MTP, DFlash), n-gram drafting and rejection-sampling verification are not supported; image prompts decode without the draft, and the draft drafts without the generation's grammar and LoRA adapters, which lowers acceptance but never changes the output (#299).
- **Diffusion on GPUs that cannot build some Vulkan pipelines** (e.g. Adreno 730, #231): only SD 2.x models (SD 2.1, SD-Turbo) compute on the GPU while loading, so only they fall back to the CPU at load; for other model families (SD 1.x, SDXL, SD3, Flux) `AUTO` / `GPU_VULKAN` load on Vulkan and the first generation throws `NativeFailureException`; reload with `CPU_ONLY` (#318).
- **Diffusion image-to-image inputs:** `DiffusionImageToImageParams` takes one RGB init image of exactly the requested size and an optional mask; reference images of edit models (Flux Kontext, Qwen-Image-Edit, FLUX.2), ControlNet control images, PhotoMaker, hires fix and encoded (PNG / JPEG) input are not supported, and a non-tiled VAE encode, like a non-tiled decode, cannot be cancelled midway (#291).
- **Whisper language detection reads one window:** `WhisperEngine.detectLanguage` (and the detection of an `"auto"` transcription) only uses the first 30 s of the audio, and a stream with `"auto"` reports no language per turn: `TranscriptionEvent.CommittedSegment` carries none, so call `detectLanguage` on the turn's audio if you need it (#301).
- **Whisper cannot tell what a model was trained for:** language and translation checks go by the model's vocabulary. The distil-whisper models (`distil-large-v3`, `distil-large-v3.5`) report 100 languages (`isMultilingual` `true`) although they were trained on English only, and `large-v3-turbo` accepts `translate = true` although it was trained without translation data; such calls run and give poor results instead of failing. Only English-only (`.en`) models reject other languages and translation (README, "Choosing a Whisper model"; #400).
- **A fitted Whisper encoder window can cost accuracy:** `WhisperEncoderWindow.FitAudio` encodes less than the 30 s window Whisper was trained on; tiny.en repeats or invents words with it (word error rate 8 instead of 0.09 on the benchmark clip), and upstream reports the same for large-v3 and its turbo variant, while base.en showed no loss. `Full` stays the default; measure your model before turning it on (README, "Shorter encoder window for live dictation"; #399).
- **Silero VAD scope:** the VAD runs on the CPU only (whisper.cpp disables its GPU path), a detection can only be cancelled between its 30.72 s blocks of audio, `TranscriptionOptions.vad` is not available inside `transcribeStream` (streams use `VadConfig.detector`), and Kggml ships no VAD model: apps download `ggml-silero-v6.2.0.bin` themselves (#302).
- **Microphone consent on macOS cannot be detected:** without the user's microphone consent, macOS (Kotlin/Native and the JVM) hands `kggml-audio` silence instead of an error, so `MicrophoneCapture` cannot report `PERMISSION_DENIED` there. iOS reports it; Android reports it when `AudioRecord` throws, but some devices hand out an uninitialized recorder instead, reported as `UNAVAILABLE` (its message names the missing permission as one cause) (#287).
- **Upscaler on Metal: no nil-buffer detection:** `kggml-upscaler` refuses a Metal device whose working set cannot hold the model plus a 256 MiB compute reserve, but unlike `DiffusionEngine` (#239) it does not watch ggml's log for graphs computed on unallocated Metal buffers, so a Metal device that runs out of memory mid-upscale could return a garbage image instead of failing; use `CPU_ONLY` if a result looks wrong (#292).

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
