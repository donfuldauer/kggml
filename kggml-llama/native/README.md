# `:kggml-llama` native layer

This native project builds two libraries: `libkggml_llama` (the engine, `:kggml-llama`) and `libkggml_llama_mtmd`
(libmtmd, the optional `:kggml-llama-multimodal` add-on, #450; [below](#the-multimodal-add-on-libkggml_llama_mtmd)).
Static `.a` archives on Apple targets. `libkggml_llama` contains:

- `llama.cpp` release **b12816** (`7b74cb92d67384373e87512f4ffd2dbef756b944`, git submodule `third_party/llama.cpp`,
  recorded in `NOTICE`). Its vendored `ggml/include/*` matches ggml **v1.1.1**, the exact ggml `:kggml-runtime` pins,
  so llama.cpp is compiled against the same public ggml API it was released with. Every `src/*.cpp` and
  `src/models/*.cpp` translation unit of upstream `src/CMakeLists.txt` is compiled (= `libllama`).
- The Kggml C ABI in [`include/kggml_llama.h`](include/kggml_llama.h): model / context lifecycle, backend selection,
  abort plumbing, batched decoding, KV-cache state serialization, GBNF grammar samplers, embeddings and FFI error
  mapping, plus the internal add-on interface ([`src/kggml_llama_addon.h`](src/kggml_llama_addon.h)): accessors an
  add-on library uses to reach the engine's model and context, never a shared struct layout.

llama.cpp's vendored `ggml/` directory, its `common/` helpers and its own `CMakeLists.txt` are never used. ggml is
**not** built here: the library uses the single ggml of `:kggml-runtime` through the runtime's CMake package
(`find_package(kggml-runtime CONFIG)` → `kggml::runtime`, `kggml::ggml`): linked dynamically everywhere except on
Apple, where both are static and ggml is resolved in the app's final link:

| Platform | Links | Output |
| --- | --- | --- |
| Linux / Android | `NEEDED libggml.so, libggml-base.so, libkggml_runtime.so` | `libkggml_llama.so` (unversioned on Android) |
| macOS | `LC_LOAD_DYLIB libggml*.dylib, libkggml_runtime.dylib` | `libkggml_llama.dylib` |
| Windows | `ggml.dll, ggml-base.dll, kggml_runtime.dll` imports | `kggml_llama.dll` (x86_64 with MSVC; arm64 with LLVM clang) |
| iOS | nothing: ggml left unresolved, resolved against the runtime's `libkggml_runtime.a` by the Kotlin/Native final link | `libkggml_llama.a` per slice in `build/native-apple/{ios-arm64,ios-arm64-simulator}/`: llama.cpp + the C ABI, prelinked into one object, embedded in the `:kggml-llama` iOS klibs (`libkggml_llama_mtmd.a` likewise in `:kggml-llama-multimodal`'s) |

`scripts/ci/audit-llama-linkage.sh` checks that none of the `ggml_*` / `gguf_*` symbols exported by the runtime is
*defined* in `libkggml_llama`, at any binding (so a hidden static copy is caught too), that no `whisper_*` symbol is
defined, and that the llama.cpp, libmtmd and Kggml entry points are exported. The Apple build script runs the same
checks against `libkggml_runtime.a` (ggml referenced, none of its symbols defined, no `whisper_*` / `sd_*` symbol).
`:kggml-llama` and `:kggml-whisper` are independent libraries: an app that only
depends on `:kggml-whisper` ships no llama.cpp code at all (audited on `:samples:whisper-only-minimal`).

## Build

```bash
# Host (Linux / macOS): builds :kggml-runtime into build/native first if needed, then build/native-llama + CTest.
kggml-llama/native/scripts/build-host.sh
ctest --test-dir build/native-llama --output-on-failure
./scripts/ci/verify-llama-pin.sh
./scripts/ci/audit-llama-linkage.sh host

# Android arm64-v8a + x86_64 (needs ANDROID_NDK_HOME). Stages libkggml_llama.so + libkggml_llama_jni.so in
# build/native-android-llama-jniLibs/<abi>.
kggml-llama/native/scripts/build-android.sh
./scripts/ci/audit-llama-linkage.sh android

# iOS (macOS + Xcode): build/native-apple/<slice>/libkggml_llama.a (device + simulator), ggml unresolved. Builds the
# runtime's Apple slices first when they are missing.
kggml-llama/native/scripts/build-apple-static.sh

# Windows (MSVC developer prompt, after building the runtime with its windows-x64 preset):
cmake -S kggml-llama/native --preset windows-x64 -B build/native-llama
cmake --build build/native-llama --config Release
ctest --test-dir build/native-llama --build-config Release --output-on-failure

# Windows on ARM (cmd, from the repository root; cross-compiles with LLVM clang for the MSVC ABI on an x64 or
# arm64 host, no tests). Builds build\native-llama-windows-arm64 against the runtime's windows-arm64 build:
kggml-runtime\native\scripts\build-windows-arm64.cmd build\native-install\windows-arm64
kggml-llama\native\scripts\build-windows-arm64.cmd build\native-install\windows-arm64
python scripts/ci/audit_pe_linkage.py llama build/native-llama-windows-arm64/bin build/native-windows-arm64/bin
python scripts/ci/audit_pe_linkage.py llama_mtmd build/native-llama-windows-arm64/bin build/native-windows-arm64/bin
```

## The multimodal add-on (`libkggml_llama_mtmd`)

`libkggml_llama_mtmd` holds `libmtmd` from the same llama.cpp commit (the library sources of `tools/mtmd/`:
`mtmd*.cpp`, `models/*.cpp`, plus the vendored `stb_image` / `miniaudio` headers it decodes media with; the CLI /
debug tools and ffmpeg video helper are not built) and its Kggml C ABI,
[`include/kggml_llama_mtmd.h`](include/kggml_llama_mtmd.h): in-memory projector loading, tokenization and
evaluation of text + image + audio chunks ([audio input](#audio-input-297)), with its own
`kggml_llama_mtmd_last_error()`. Sources: `src/mtmd/`; JNI:
`jni/kggml_llama_mtmd_jni.cpp` (`libkggml_llama_mtmd_jni`, class
`com.donfuldauer.kggml.llama.multimodal.KggmlLlamaMtmdJni`).

It links `libkggml_llama` for llama.cpp (and ggml from the runtime) and defines none of their symbols; on Apple its
prelinked `libkggml_llama_mtmd.a` leaves them unresolved for the Kotlin/Native final link.
`kggml_llama_mtmd_check_engine()` refuses an engine library of another version or add-on interface. CTest:
`kggml_llama_mtmd_tests` (`tests/test_mtmd.cpp`, `tests/test_mtmd_audio.cpp`); `audit-llama-linkage.sh` audits both libraries, and
`audit_pe_linkage.py llama_mtmd` the Windows DLLs.

With an installed runtime, point CMake at its package: `-Dkggml-runtime_DIR=<prefix>/lib/cmake/kggml-runtime`.
The installed `kggml-llama` package exports `kggml::llama` (headers `kggml_llama.h`, `llama.h`) and
`kggml::llama_mtmd` (`kggml_llama_mtmd.h`, `mtmd.h`, `mtmd-helper.h`).

The Kotlin `LlamaEngine` (see [`../README.md`](../README.md)) is built on this C ABI: through `libkggml_llama_jni`
(`jni/kggml_llama_jni.cpp`, built when JNI headers are found or on Android; `-DKGGML_LLAMA_BUILD_JNI=OFF` skips it)
on Android / JVM Desktop, and through Kotlin/Native cinterop (`src/nativeInterop/cinterop/kggmlLlama.def`) on iOS.
The JNI bridge links `libkggml_llama` dynamically, copies token arrays into native memory before decoding,
passes text as UTF-8 `byte[]`, runs every entry point behind a `try/catch` firewall and exports only `Java_*`
symbols (version script on ELF; audited by `scripts/ci/audit-llama-linkage.sh`). The media of `nativeMtmdTokenize`
(an `Object[]` of `byte[]` images / encoded audio, `float[]` and `short[]` PCM, with five ints of metadata per item:
kind, width, height, sample rate, channels) are copied the same way (`Get{Byte,Float,Short}ArrayRegion`, an element
whose array type does not match its kind is `INVALID_ARGUMENT`), only for `kggml_llama_mtmd_tokenize_media()`. No JNI
critical region is ever held during a decode, image preprocessing, audio resampling or encode: on Android it would
block garbage collection for the whole process (#218).

## Backend selection

`kggml_llama_model_params.backend` (a `kggml_backend_kind`) decides, **before** `llama_model_load_from_file()` runs,
which ggml devices llama.cpp may use:

| Backend | `llama_model_params` | Context | Notes |
| --- | --- | --- | --- |
| `KGGML_BACKEND_CPU` | `devices = {NULL}`, `main_gpu = -1`, `n_gpu_layers = 0` | `offload_kqv = false`, `op_offload = false` | No GPU backend is ever created: weights, KV cache and every op stay on Accelerate / NEON / AVX. Safe for iOS background work (no Metal command buffers). |
| `KGGML_BACKEND_METAL`, `KGGML_BACKEND_VULKAN`, `KGGML_BACKEND_OPENCL` | `devices = {<gpu_device>-th device of that backend, NULL}`, `n_gpu_layers = gpu_layers` (-1 = all) | llama.cpp defaults | `BACKEND_UNAVAILABLE` if the runtime has no such device. |
| `KGGML_BACKEND_COREML` | — | — | `BACKEND_UNAVAILABLE` (llama.cpp has no CoreML backend). |

`kggml_llama_mtmd_params.backend` does the same for the vision / audio encoder (`mtmd_context_params.use_gpu`); by
default it follows the model.

Every context of a GPU model runs a load-time warm-up before `kggml_llama_context_create()` returns (#223): BOS
tokens are decoded at batch widths 1-8 (one ggml matrix-vector kernel variant per width: generation, prompt tails) and
`min(64, n_ubatch, n_ctx)` (the matrix-matrix kernels of prompt prefill), with logits, and the memory is cleared
afterwards. ggml's GPU backends build compute pipelines lazily, so a pipeline the driver cannot build (Vulkan
`createComputePipeline: ErrorUnknown` on the Adreno 730) now fails the create with `BACKEND_UNAVAILABLE` and a logged
reason (`kggml_llama: Vulkan backend failed the load-time warm-up: ...`), and `LlamaEngine` frees the model and falls
back along `ComputeBackend.fallback` to the CPU instead of failing the first generation. CPU models and
encoder-only models skip it (encoder-decoder models, e.g. T5, get no context at all: `INVALID_ARGUMENT`, since nothing
here runs the encoder pass their decoder needs). The libmtmd projector keeps
`mtmd_context_params.warmup = 0`: libmtmd's warm-up only reserves the encoder graph's buffers and computes nothing, so
it would not build a pipeline either.

## Error handling, threading and cancellation

- Every `kggml_status`-returning entry point runs behind `kggml::llama::guarded()` (`src/guard.hpp`):
  `std::bad_alloc` → `KGGML_STATUS_OUT_OF_MEMORY`, other `std::exception` → `KGGML_STATUS_NATIVE_FAILURE`, anything
  else → `KGGML_STATUS_UNKNOWN`, with a thread-local message in `kggml_llama_last_error()`. No C++ exception crosses
  the FFI boundary. User callbacks (load progress) are wrapped too.
- llama.cpp aborts the process (`GGML_ABORT` / `GGML_ASSERT`) on a few invalid inputs instead of throwing, so the
  wrapper validates first: token ids are range-checked before `llama_decode()` / `llama_token_to_piece()`, sequence
  ids against `n_seq_max`, grammar sampling is applied on its own so "no admissible token" becomes an error instead
  of an assertion, and `kggml_llama_sampler_accept(..., apply_grammar = 1)` probes the grammar before accepting
  (accepting an end-of-generation token the grammar does not admit would otherwise abort).
- Objects are not thread-safe: the Kotlin engines serialize every call on one dedicated single-threaded dispatcher.
  `kggml_llama_request_abort()` is the exception: it sets an atomic flag from any thread. The flag is polled by the
  callback registered with `llama_set_abort_callback()` (inside every ggml graph compute, so a running decode stops
  mid-graph), by `kggml_llama_decode()` between batches and by `kggml_llama_mtmd_eval[_chunks]()` between chunks (an image
  encode or the encode of one 30 s audio window is not interruptible). The interrupted call returns `KGGML_STATUS_CANCELLED`; the flag stays latched
  until `kggml_llama_clear_abort()`.
- A full KV cache returns `KGGML_STATUS_BUFFER_TOO_SMALL` (make room with `kggml_llama_memory_seq_rm()`).
- A weight, KV-cache or compute buffer the backend refuses fails `kggml_llama_model_load()` /
  `kggml_llama_context_create()` cleanly at the pinned commit: llama.cpp throws on a NULL weight or KV-cache buffer and
  falls back or fails on a compute buffer. libmtmd's projector loader does not check its weight buffer and would abort
  on `GGML_ASSERT(buffer)` (#276), so `tools/mtmd/mtmd-model.cpp` is compiled with the force-included
  [`src/mtmd/mtmd_alloc_shim.h`](src/mtmd/mtmd_alloc_shim.h), which routes that one allocation through
  `src/mtmd/projector_alloc.cpp`: a refused buffer throws (libmtmd's own load-failure path), and `kggml_llama_mtmd_init()`
  returns `KGGML_STATUS_BACKEND_UNAVAILABLE` for a GPU buffer type, so `LlamaEngine` loads the model and projector again
  on the next backend when `allowBackendFallback` is on, or `KGGML_STATUS_OUT_OF_MEMORY` for the CPU. Configuring fails
  if a llama.cpp bump changes the number of those calls in `mtmd-model.cpp`. The test hook
  `kggml_llama_test_fail_projector_allocs(n)` forces the failure. llama.cpp's other unchecked allocation, the device
  copies of `llama_state_seq_get_data_ext(..., LLAMA_STATE_SEQ_FLAGS_ON_DEVICE)` (`src/llama-context.cpp`), is never
  reached: Kggml's KV-cache snapshots are host copies.

## State serialization, grammars, embeddings, multimodal

- `kggml_llama_state_size/save/load` wrap `llama_state_*` (whole context, `seq_id < 0`) and `llama_state_seq_*`
  (one sequence, restorable into another sequence id). Corrupt or truncated data is rejected with
  `KGGML_STATUS_INVALID_ARGUMENT`. Logits are not part of the restored state: decode the next token before sampling.
- `kggml_llama_sampler_create` builds `[grammar] → [penalties] → top-k → top-p → min-p → temperature → dist`
  (or greedy for `temperature <= 0`) with the default params. The GBNF grammar (`llama_sampler_init_grammar`)
  constrains every sampled token; JSON output is a GBNF grammar (JSON-schema → GBNF conversion lives in the Kotlin
  layer, `LlamaGrammar.jsonSchema()`).
- #298 appended the rest of llama.cpp's samplers to `kggml_llama_sampler_params` (append-only: fill it with
  `kggml_llama_sampler_default_params()` first): frequency / presence penalties, logit biases
  (`kggml_llama_logit_bias`, sorted by token id), DRY, XTC, typical-p, top-n-sigma, dynamic temperature
  (`llama_sampler_init_temp_ext`) and mirostat v1 / v2. The chain order per mode (sampling, mirostat, greedy) is in
  the header's `kggml_llama_sampler_create` comment; every stage is added only when enabled, so the default chain is
  unchanged. Every field is validated (`INVALID_ARGUMENT` with a message), the bias array and breaker strings are
  copied, and `repeat_last_n` / `dry_penalty_last_n` are clamped to `KGGML_LLAMA_MAX_PENALTY_LAST_N` (llama.cpp
  allocates the whole window). Finite logit biases are clamped to `KGGML_LLAMA_MAX_LOGIT_BIAS`, `repeat_penalty` to at
  least `KGGML_LLAMA_MIN_REPEAT_PENALTY`, and the presence / frequency penalties must be within
  `KGGML_LLAMA_MAX_PENALTY`, so no logit grows past what llama.cpp's bucket sort can place.
- `n_top_logprobs > 0` makes `kggml_llama_sampler_sample` record the log-softmax of the raw logits (before grammar
  and chain) for the sampled token and the top `n` tokens; `kggml_llama_sampler_get_logprobs(sampler, record, ...)`
  reads record 0 of the last sample (`BUFFER_TOO_SMALL` protocol). `kggml_llama_sampler_accept_tokens` accepts a
  whole slice into the history in one call (the prompt's penalty / DRY history). The test hook
  `kggml_llama_test_sampler_chain` lists the chain's `llama_sampler_name`s, and `tests/fuzz/fuzz_sampler.cpp` fuzzes
  every field.
- LoRA adapters (#296): `kggml_llama_lora_load(model, path, &lora)` reads the adapter GGUF's header first (ggml's
  `gguf_*`, no tensor data) because `llama_adapter_lora_init` only logs why it rejects a file: a missing or non-GGUF
  file is `MODEL_LOAD_FAILED`; a file that is not an adapter (`general.type`), not a LoRA (`adapter.type`), for another
  architecture, an activated LoRA (`adapter.alora.invocation_tokens`) or with header keys of the wrong type (which
  llama.cpp's reader would `GGML_ASSERT` on) is `INVALID_ARGUMENT` with the reason; a later rejection by llama.cpp
  (tensor names / shapes, truncated data, allocation) is `INVALID_ARGUMENT` with one generic message.
  `kggml_llama_lora_get_info` reports the path-independent `identity` (FNV-1a 64 of the file's bytes), the resident
  tensor bytes and `alpha` (a non-finite `alpha` is rejected at load). `kggml_llama_context_set_loras(context, loras, scales, n)` replaces
  the context's adapter set (`n = 0` clears it, without llama.cpp's assert on NULL arrays) and rejects an adapter of
  another model or a non-finite scale; it never touches the KV cache. Free contexts before the adapters set on them
  and adapters before their model. `tests/fuzz/fuzz_lora.cpp` fuzzes adapter files.
- Speculative decoding (#299, `src/speculative.cpp`): `kggml_llama_speculative_create(target, draft, params, &spec)`
  links a draft context to a target context after a port of llama.cpp's `common_speculative_are_compatible()` (vocabulary
  type, BOS / EOS, sizes at most 128 apart, token texts from id 5; `INVALID_ARGUMENT` naming the failed check) and
  rejects recurrent / hybrid models. The draft context then also stops on the target's abort flag (`linked_abort`).
  `kggml_llama_speculative_sync(spec, tokens, n)` hands over the target's history after a prompt evaluation; each
  `kggml_llama_speculative_step(spec, sampler, pending, n_past, n_max_out, out, cap, &count, &drafted)` drafts up to
  `n_draft_max` tokens greedily on the draft, decodes `[pending, drafts...]` on the target with logits for every
  position and samples the caller's sampler at each output until a sample differs from the draft (llama.cpp's
  `common_sampler_sample_and_accept_n` semantics, so the output equals plain decoding), then drops the rejected tail
  with `llama_memory_seq_rm`. A failure or `CANCELLED` leaves the target at `n_past`; a draft failure only turns
  drafting off until the next sync. Every sample appends a log-probability record. `kggml_llama_sampler_sample` takes
  `idx >= 0` for the outputs of the last decode. kggml builds no part of llama.cpp's `common/` for it.
- `kggml_llama_get_embeddings` returns the pooled sequence embedding (or the last token's for `POOLING_NONE`),
  optionally L2-normalized.
- Positions (#559): models with absolute position embeddings (a loaded `position_embd` tensor: BERT, GPT-2, StarCoder,
  some MPT) read a table row per position, and ggml aborts the process past its end. `kggml_llama_model_info.n_pos_max`
  is its size (0 = no limit), and every call that evaluates tokens returns `KGGML_STATUS_INVALID_ARGUMENT` beyond it. A
  llama.cpp bump must recheck the uses of `pos_embd` and look for other tables indexed by position.
- Reranking (#416, `src/rerank.cpp`): `kggml_llama_model_is_reranker()` looks at the loaded tensors, since converted BERT
  rerankers do not set `pooling_type`: the last layer of llama.cpp's head (`cls_out`, or `cls` in Jina BERT v2 models,
  which have no `cls_out`) is as wide as the number of classifier outputs (an embedding projection or a pooler stored
  there is not) and the model is no decision model. Only such a model gets a context with
  `KGGML_LLAMA_POOLING_RANK`. `kggml_llama_rerank_tokenize()` ports `format_prompt_rerank()` of llama.cpp's server;
  `kggml_llama_embed_batch()` then scores several pairs, and value 0 of `kggml_llama_get_embeddings()` is the score.
  `kggml_llama_model_classifier_label()` names the outputs. A llama.cpp bump must recheck `format_prompt_rerank()` and the uses of `cls` and `cls_out`.
- `kggml_llama_mtmd_eval` takes images as raw RGB888 buffers (wrapped with `mtmd_bitmap_init`) or encoded bytes
  (PNG / JPEG / ..., decoded in memory by `mtmd_helper_bitmap_init_from_buf`). No temporary image file is ever
  written. The prompt contains one `kggml_llama_mtmd_default_marker()` per image. It is
  `kggml_llama_mtmd_tokenize()` (wrap / decode + preprocess; the caller's bytes are not referenced afterwards) followed
  by `kggml_llama_mtmd_eval_chunks()` (encode + evaluate, `KGGML_STATUS_BUFFER_TOO_SMALL` before evaluating anything
  when the prompt does not fit the context); the bindings use the two halves so image buffers stay pinned only
  briefly. `kggml_llama_mtmd_chunks_info()` reports token / position / media counts.
  `kggml_llama_mtmd_tokenize()` is a wrapper of `kggml_llama_mtmd_tokenize_media()` (next section) that passes each
  image as a media item; it rejects audio bytes passed as an encoded image.

### Audio input (#297)

`kggml_llama_mtmd_tokenize_media(mtmd, prompt, media, n_media, add_special, parse_special, &chunks)` takes images and
audio clips in marker order as `kggml_llama_media` items (`data`, `size` in bytes, `kind`, `width` / `height` for RGB,
`sample_rate` / `channels` for PCM):

| `kind` | Input | Conversion |
| --- | --- | --- |
| `KGGML_LLAMA_MEDIA_IMAGE_RGB` (0) | packed RGB888 | wrapped |
| `KGGML_LLAMA_MEDIA_IMAGE_ENCODED` (1) | PNG / JPEG / BMP / GIF / ... | decoded in memory (stb_image); WAV / MP3 / FLAC bytes are rejected |
| `KGGML_LLAMA_MEDIA_AUDIO_PCM_F32` (2) | interleaved `float` in [-1, 1] | mono at the projector's rate: copied once as is, else channels averaged and resampled |
| `KGGML_LLAMA_MEDIA_AUDIO_PCM_S16` (3) | interleaved `int16_t` | `/ 32768`, channels averaged, resampled |
| `KGGML_LLAMA_MEDIA_AUDIO_ENCODED` (4) | a whole WAV / MP3 / FLAC file | decoded in memory by miniaudio to mono at the projector's rate |

- **Conversion.** An audio bitmap is mono F32 PCM at `mtmd_get_audio_sample_rate()` (16 kHz for every Whisper-style
  encoder). A mono F32 clip already at that rate goes straight to `mtmd_bitmap_init_from_audio()`, which copies it:
  one copy, the minimum. Any other PCM is converted into one buffer (S16 → F32, channel average) and, when the rates
  differ, resampled in one pass by libmtmd's `mtmd_helper_resampler_*` (miniaudio's linear resampler, low-pass filter
  at maximum order; its few samples of delay are negligible). No temporary file is written and `:kggml-whisper` is not
  involved (an engine never depends on another).
- **Validation, before libmtmd sees anything.** libmtmd aborts the process (`GGML_ASSERT`) on an audio bitmap for a
  projector without an audio preprocessor and on a 1-sample clip, so every check runs first and returns
  `INVALID_ARGUMENT` with a last error naming `media <i>`: unknown kind, NULL / empty data, an image without a vision
  encoder or a clip without usable audio input, PCM rates outside `KGGML_LLAMA_MIN_AUDIO_RATE..KGGML_LLAMA_MAX_AUDIO_RATE`
  (1 000..384 000 Hz), channel counts outside 1..`KGGML_LLAMA_MAX_AUDIO_CHANNELS` (8), a size that is not a multiple of
  sample size × channels, fewer than 2 samples after conversion, bytes that are not WAV / MP3 / FLAC as
  `AUDIO_ENCODED`. An encoded clip whose header declares more than `KGGML_LLAMA_MAX_AUDIO_SECONDS` (3 600 s) or more
  than `KGGML_LLAMA_MAX_AUDIO_SAMPLES_PER_BYTE` (256) output samples per input byte is rejected before it is decoded
  (a FLAC `STREAMINFO` block can declare hours in a few bytes; miniaudio clamps a WAV's length to its data). AAC / M4A /
  Opus are not supported (miniaudio has no decoder for them): decode them with the platform and pass PCM.
- **`audio_ok`.** `kggml_llama_mtmd_init()` computes once, from `mtmd_helper_get_capabilities(model, ctx)`, whether
  audio is usable in regular prompts: `audio && chat && !audio_gen`. That excludes realtime-only projectors (Voxtral
  Realtime: a token delay makes `chat` false, and libmtmd gives them no preprocessor, audio only through
  `mtmd_audio_stream`) and speech-generation / speaker-reference projectors (Moshi, TTS). `kggml_llama_mtmd_get_caps()`
  reports `audio = audio_ok` and the encoder's raw sample rate (`-1` without an audio encoder); the bindings report no
  rate when `audio` is 0. The realtime `mtmd_audio_stream_*` API and audio generation are out of scope.
- **Cost.** libmtmd adds the model's audio begin / end text (e.g. `<|audio_bos|>`) and splits a clip into windows of
  the encoder (30 s / 3000 mel frames for Whisper-style encoders); every started window is one full encoder pass and
  one audio chunk of the projector's per-window tokens (750 for Qwen2-Audio), so even a 1 s clip costs a whole
  window. A prompt that does not fit the context fails `kggml_llama_mtmd_eval_chunks()` with `BUFFER_TOO_SMALL` before
  anything is evaluated.
- **Cancellation.** One window is encoded without interruption (libmtmd's encoder has no abort hook);
  `kggml_llama_mtmd_eval_chunks()` checks the abort flag between chunks, so a long recording stops at the next 30 s
  boundary with `CANCELLED`, `out_n_past` at that boundary.
- **Tests.** `tests/test_mtmd_audio.cpp` runs every kind and error on the tiny Qwen2-Audio projector
  (`tiny_audio_mmproj_path()`: a 1-block Whisper encoder over 8 mel bins, ~54 KB, 750 tokens per window) and a tiny
  vision + audio projector (`tiny_omni_mmproj_path()`) for mixed prompts; clips are synthesized sine sweeps, WAV and
  FLAC files are built in memory (`tests/audio_clips.hpp`). Test hooks (`src/mtmd/kggml_llama_mtmd_testing.h`) force
  `audio_ok` off, count `mtmd_tokenize()` calls and direct / converted clips, return the converted samples, list chunk
  types and abort after a given chunk. `tests/fuzz/fuzz_audio.cpp` fuzzes PCM rates, channel counts, sizes and encoded
  bytes (WAV and FLAC seeds; no MP3 seed, there is no encoder to write one).

## Tests

`tests/` is a GoogleTest suite registered with CTest (67 cases, labelled `kggml-llama`). It needs no model download:
`tests/tiny_model.cpp` writes a 1-block, 32-wide llama-architecture GGUF with a synthetic 288-token SentencePiece
vocabulary through the ggml `gguf_*` API at test time (see `NOTICE`). The suite covers model-load error handling
(missing, garbage, truncated, directory, cancelled by progress callback, unavailable backends), `extern "C"`
exception trapping (fault injection through test-only hooks compiled in with `KGGML_LLAMA_TEST_HOOKS`, never in
release builds), abort-callback triggering (before decode, mid-graph through a poll countdown, between batches,
from another thread), batched decoding, KV-cache state round trips, embeddings, GBNF-constrained sampling, libmtmd
projector load errors, in-memory image evaluation with a synthetic LLaVA-style projector (`tiny_mmproj_path()`: RGB
and BMP inputs give identical logits, invalid images / marker mismatches / a too-small context return typed errors,
abort, no temporary files), audio input with a synthetic Qwen2-Audio projector (`tiny_audio_mmproj_path()`: every
media kind and error, conversion and resampling, mixed image / audio order, cancellation between 30 s windows) and
deterministic resource release (live-object counters and the runtime reference count
return to their baseline).
