# `:kggml-whisper` native layer

`libkggml_whisper` (a static `libkggml_whisper.a` on iOS) is one library that contains:

- `whisper.cpp` **v1.9.6** (`197887742188b0ca0368e350b6815e57a80e1375`, `v1.9.6-184-g19788774`, git submodule
  `third_party/whisper.cpp`, recorded in `NOTICE`). Only `src/whisper.cpp` and `src/aneforge/whisper-aneforge.cpp`
  (plus `src/coreml/*` on iOS) are compiled. The vendored `ggml/` directory and whisper.cpp's own `CMakeLists.txt` are
  never used.
- The Kggml C ABI in [`include/kggml_whisper.h`](include/kggml_whisper.h): backend toggle, CoreML gate, abort
  plumbing, PCM conversion (forwarding to the runtime's `kggml_pcm_*`), streaming states, and FFI error mapping.

ggml is **not** built here. The library uses the single ggml of `:kggml-runtime` through the runtime's CMake package
(`find_package(kggml-runtime CONFIG)` → `kggml::runtime`, `kggml::ggml`): linked dynamically everywhere except on
Apple, where both are static and ggml is resolved in the app's final link:

| Platform | Links | Output |
| --- | --- | --- |
| Linux / Android | `NEEDED libggml.so, libggml-base.so, libkggml_runtime.so` | `libkggml_whisper.so` (unversioned on Android) |
| macOS | `LC_LOAD_DYLIB libggml*.dylib, libkggml_runtime.dylib` | `libkggml_whisper.dylib` |
| Windows | `ggml.dll, ggml-base.dll, kggml_runtime.dll` imports | `kggml_whisper.dll` (x86_64 with MSVC; arm64 with LLVM clang) |
| iOS | nothing: ggml left unresolved, resolved against the runtime's `libkggml_runtime.a` by the Kotlin/Native final link; `kggmlWhisper.def` adds CoreML + Foundation | `libkggml_whisper.a` per slice in `build/native-apple/{ios-arm64,ios-arm64-simulator}/`: whisper.cpp + the C ABI + the CoreML encoder, prelinked into one object, embedded in the `:kggml-whisper` iOS klibs |

`scripts/ci/audit-whisper-linkage.sh` checks that none of the `ggml_*` / `gguf_*` symbols exported by the runtime is
*defined* in `libkggml_whisper`, at any binding, so a hidden static copy is caught too. The Apple build script runs
the same check against `libkggml_runtime.a` (ggml referenced, none of its symbols defined, no other engine's).

## Build

```bash
# Host (Linux / macOS): builds :kggml-runtime into build/native first if needed, then build/native-whisper + CTest.
kggml-whisper/native/scripts/build-host.sh
ctest --test-dir build/native-whisper --output-on-failure
./scripts/ci/audit-whisper-linkage.sh host

# Android arm64-v8a + x86_64 (needs ANDROID_NDK_HOME). Stages libkggml_whisper.so + libkggml_whisper_jni.so in build/native-android-whisper-jniLibs/<abi>.
kggml-whisper/native/scripts/build-android.sh
./scripts/ci/audit-whisper-linkage.sh android

# iOS (macOS + Xcode): build/native-apple/<slice>/libkggml_whisper.a (device + simulator, CoreML; --no-coreml), ggml
# unresolved. Builds the runtime's Apple slices first when they are missing.
kggml-whisper/native/scripts/build-apple-static.sh

# Windows (MSVC developer prompt, after building the runtime with its windows-x64 preset):
cmake -S kggml-whisper/native --preset windows-x64 -B build/native-whisper
cmake --build build/native-whisper --config Release
ctest --test-dir build/native-whisper --build-config Release --output-on-failure

# Windows on ARM (cmd, from the repository root; cross-compiles with LLVM clang for the MSVC ABI on an x64 or
# arm64 host, no tests). Builds build\native-whisper-windows-arm64 against the runtime's windows-arm64 build:
kggml-runtime\native\scripts\build-windows-arm64.cmd build\native-install\windows-arm64
kggml-whisper\native\scripts\build-windows-arm64.cmd build\native-install\windows-arm64
python scripts/ci/audit_pe_linkage.py whisper build/native-whisper-windows-arm64/bin build/native-windows-arm64/bin
```

With an installed runtime, point CMake at its package: `-Dkggml-runtime_DIR=<prefix>/lib/cmake/kggml-runtime`.

## Backend toggle

`kggml_whisper_context_params.backend` (a `kggml_backend_kind`) is mapped to `whisper_context_params.use_gpu`
**before** `whisper_init_from_file_with_params_no_state()` runs:

| Backend | `use_gpu` | CoreML encoder | Notes |
| --- | --- | --- | --- |
| `KGGML_BACKEND_CPU` | `false` | never loaded | Accelerate / NEON / AVX only. Safe for iOS background work (no Metal command buffers). |
| `KGGML_BACKEND_METAL`, `KGGML_BACKEND_VULKAN`, `KGGML_BACKEND_OPENCL` | `true` | never loaded | `BACKEND_UNAVAILABLE` if the runtime has no such device. |
| `KGGML_BACKEND_COREML` | `true` | loaded if `<model>-encoder.mlmodelc` exists | `BACKEND_UNAVAILABLE` if the build has no CoreML. A missing bundle falls back to Metal, then CPU. |

On iOS, whisper.cpp is built with `WHISPER_USE_COREML` (the define behind upstream's `WHISPER_COREML` option) and
`WHISPER_COREML_ALLOW_FALLBACK`. Upstream always tries to
load the `.mlmodelc`, so the upstream loader is compiled under a different name and `src/coreml_gate.cpp` supplies
`whisper_coreml_init()`. That gate loads CoreML only for contexts created with `KGGML_BACKEND_COREML`.
`kggml_whisper_get_backend()` reports the backend actually in use.

Every context with `use_gpu` runs a load-time warm-up before `kggml_whisper_init_from_file()` returns (#219): 1 s of
silence is converted and encoded, and the decoder runs once at each batch width transcription uses (1-8 tokens for
prompt prefill and best-of / beam decoders, 32 for initial prompts) on the context's own state. ggml's GPU
backends build compute pipelines lazily, so a pipeline the driver cannot build (Vulkan `createComputePipeline:
ErrorUnknown` on Adreno 730) now fails the load with `BACKEND_UNAVAILABLE` and a logged reason, and `WhisperEngine`
falls back along `ComputeBackend.fallback` to the CPU, instead of failing the first transcription. The warm-up adds
one encoder pass to a GPU load; CPU contexts skip it.

### Manual check: Vulkan on an Adreno phone

Deferred device check for #219 (`docs/MANUAL_VERIFICATION.md`), on an Adreno 730 phone (Galaxy S22+) or another
Snapdragon device:

1. Build the showcase with `kggml-runtime-vulkan` (and without `kggml-runtime-opencl`, or select Vulkan explicitly), as
   in [kggml-runtime-vulkan/README.md](../../kggml-runtime-vulkan/README.md#how-it-is-built), and install it.
2. Use a quantized Whisper model (`ggml-base.en-q8_0.bin` or `ggml-small-q8_0.bin`) and open the Transcribe screen with
   the Vulkan backend (`BackendConfig(GPU_VULKAN)`).
3. Run `adb logcat -s ggml kggml` while the model loads and the sample transcribes.
4. Pass: either the transcript appears and the screen reports `GPU_VULKAN` with no `createComputePipeline: ErrorUnknown`
   in logcat, or the load falls back (the screen reports `CPU_ONLY`, logcat shows `kggml_whisper: Vulkan backend
   failed the load-time warm-up: ...`) and the transcript still appears. Load the model a second time (switch backends
   and back): it must not hang.
5. If logcat shows `disabling buffer device addresses`, copy that line (device Vulkan version, driver version,
   `VK_KHR_buffer_device_address` state) into #219.

### Failed weight or state allocation

whisper.cpp's model loader used to skip a weight buffer that the backend refused and then abort the process
(`GGML_ASSERT(buffer)`) while loading the weights (#274). The build compiles a copy of `src/whisper.cpp` patched at
configure time by `cmake/kggml-whisper-patch.cmake` (the submodule stays pristine): a refused weight buffer now fails
the load. `kggml_whisper_init_from_file()` reports it as `BACKEND_UNAVAILABLE` on a GPU context, so `WhisperEngine`
falls back along `ComputeBackend.fallback` to the CPU when `allowBackendFallback` is on (with it off, the load throws
`BackendUnavailableException`), and as `OUT_OF_MEMORY` on the CPU. A GPU context whose
`whisper_init_state()` fails (backend, KV cache or compute buffers) is `BACKEND_UNAVAILABLE` as well. The test hook
`kggml_whisper_test_fail_weight_allocs(n)` (JNI `nativeTestFailWeightAllocs`) forces the failure.

### Manual check: refused GPU weight buffer on a GPU host

Deferred check for #274 (`docs/MANUAL_VERIFICATION.md`); the GPU cases skip on hosts without a GPU backend (the Linux
CI runners). On a host with a GPU backend (an Apple silicon Mac for Metal, or Linux / Windows with a Vulkan driver and
the Vulkan SDK):

1. Build the runtime and the whisper host libraries with tests. On macOS, Metal is part of the default runtime build;
   rebuild it clean so an earlier runtime build is not reused:
   `./kggml-runtime/native/scripts/build-host.sh --clean --skip-ctest`, then
   `./kggml-whisper/native/scripts/build-host.sh --clean`. On Linux or Windows, build the runtime with ggml's Vulkan backend
   compiled in first (it needs the Vulkan SDK and `glslc`, and is forced off without them), so the native test's
   backend probe sees it, then build whisper against that runtime:
   `./kggml-runtime/native/scripts/build-host.sh --clean --vulkan --skip-ctest`, then
   `./kggml-whisper/native/scripts/build-host.sh --clean`. If step 2 skips, no GPU backend was available to the test
   (the runtime was built without one, or the device or driver is unusable).
2. Pass: `ctest --test-dir build/native-whisper -R WeightAlloc --output-on-failure` runs
   `WeightAlloc.FailedGpuWeightBufferIsBackendUnavailable` (not skipped) and it passes.
3. Pass: `./gradlew :kggml-whisper:jvmTest -Pkggml.requireNative=true --tests '*JvmNativeWhisperTest*'` runs
   `refusedGpuWeightBufferFallsBackToTheCpuOrIsTyped` (not skipped; see the test report) and it passes: with fallback on
   the engine loads on `CPU_ONLY`, with fallback off it throws `BackendUnavailableException`.

## Abort, threading, and errors

- `kggml_whisper_request_abort()` stores an atomic flag and is safe from any thread. The flag is polled by
  `whisper_full_params.abort_callback`, which runs inside every ggml graph compute, and by
  `encoder_begin_callback`. The interrupted `kggml_whisper_transcribe()` returns `KGGML_STATUS_CANCELLED` and
  discards partial segments. The flag stays set until `kggml_whisper_clear_abort()`.
- A context is not thread-safe. The Kotlin `WhisperEngine` runs init, transcribe, and free on its own
  single-threaded dispatcher and calls `kggml_whisper_request_abort()` from a coroutine cancellation handler.
- Every `extern "C"` function catches all C++ exceptions, including ones thrown inside whisper.cpp, and maps them:
  `std::bad_alloc` → `OUT_OF_MEMORY`, `std::exception` → `NATIVE_FAILURE`, anything else → `UNKNOWN`. The
  message is stored thread-locally and is read with `kggml_whisper_last_error()`. Status codes `0..6` equal
  `NativeErrorCode`.
- Input shorter than 1000 ms is zero-padded to 16000 samples before `whisper_full_with_state()`. Longer input is
  passed through without a copy.

## Streaming states

Live transcription (`WhisperEngine.transcribeStream`) does not use the context's built-in `whisper_state`. Each
stream owns its own:

| Function | Wraps | Notes |
| --- | --- | --- |
| `kggml_whisper_state_create(ctx, &state)` | `whisper_init_state` | Same backend / CoreML choice as the context. Free before the context. |
| `kggml_whisper_state_free(state)` | `whisper_free_state` | `NULL` is a no-op. |
| `kggml_whisper_transcribe_with_state(ctx, state, pcm, n, params, prompt_tokens, n_prompt, callback, user_data)` | `whisper_full_with_state` | Same 1000 ms padding and abort flag as `kggml_whisper_transcribe()`. Sets `prompt_tokens` / `prompt_n_tokens` and `new_segment_callback`. |
| `kggml_whisper_state_segment_count` / `_get_segment` | `whisper_full_*_from_state` | Results of the state's last successful run. |
| `kggml_whisper_state_get_segment_tokens` | `whisper_full_get_token_id_from_state` | Text tokens only (`id < whisper_token_eot`). Uses the `BUFFER_TOO_SMALL` size query. |
| `kggml_whisper_max_prompt_tokens(ctx)` | `n_text_ctx / 2 - 1` | How many prompt tokens whisper.cpp actually uses (223 for released models). |

- `prompt_tokens` must be vocabulary ids (`0 <= id < n_vocab`); anything else returns `INVALID_ARGUMENT` before
  whisper.cpp can index with it. With `no_context = 1` (what the Kotlin stream passes) they are the decoder's
  only history, so carry-over is explicit and deterministic. Upstream ignores `initial_prompt` when
  `prompt_tokens` is set.
- The `new_segment_callback` (`int32_t (*)(state, first_index, n_new, user_data)`) runs synchronously on the thread
  inside `kggml_whisper_transcribe_with_state()`. The new segments can be read from inside the callback. A
  non-`OK` return value stops decoding at the next abort poll and becomes the call's status (an abort request
  wins and gives `CANCELLED`). Segments of a stopped, cancelled, or failed run are discarded.
- The JNI bridge calls `WhisperSegmentListener.onNewSegments(int, int)` from that callback (the PCM is a native copy,
  so no critical region is open). A Java exception thrown by the listener is cleared and returned as
  `NATIVE_FAILURE`. On iOS the callback is a
  `staticCFunction`, and the listener travels as a `StableRef` that is disposed on every path.
  `consumer-rules.pro` keeps the callback method and the JNI natives from being renamed by R8.

## Progress and incremental segments (#409)

`kggml_whisper_transcribe_with_callbacks(ctx, pcm, n, params, on_segments, on_progress, user_data)` is
`kggml_whisper_transcribe()` on the context's own state (same padding, VAD, language detection, abort flag and
results) with two optional callbacks, both run synchronously on the calling thread inside `whisper_full_with_state`:

- `on_segments` (`int32_t (*)(ctx, first_index, n_new, user_data)`): whisper.cpp's `new_segment_callback`. The new
  segments are readable from inside the callback through `kggml_whisper_get_segment()` /
  `kggml_whisper_get_segment_token_data()` (times already mapped back to the input with a VAD).
- `on_progress` (`int32_t (*)(percent, user_data)`): whisper.cpp's `progress_callback`, called at the start of each
  30 s decoder window, clamped to `0..100` and forwarded only when it increases. Its last value may stay below 100
  (whisper.cpp stops 100 ms before the end); the Kotlin layer reports 100 once the call returned `OK`.

A non-`OK` return value stops decoding at the next abort poll and becomes the call's status, like a streaming
state's callback; segments of a stopped, cancelled or failed run are discarded once the call returns.
`kggml_whisper_transcribe()` is the same function without callbacks. `WhisperEngine.transcribeEvents` and
`transcribe(…, onEvent)` read each announced segment inside the callback and queue it, with the progress, in an
unbounded channel to the collector (one entry per segment and at most one per percent), so the decoder never waits on
the app; segments whisper.cpp did not announce (it can skip a window's callback with DTW alignment heads) are read
after the call. The JNI bridge calls `WhisperTranscriptionListener.onNewSegments(int, int)` / `onProgress(int)` (kept
by `consumer-rules.pro`) on a native copy of the PCM; on iOS both callbacks are `staticCFunction`s with the listener as
a `StableRef`.

## Kotlin bindings (`WhisperEngine`)

- **Android / JVM Desktop:** `jni/kggml_whisper_jni.cpp` builds `libkggml_whisper_jni` (`KGGML_WHISPER_BUILD_JNI`,
  on by default when JNI headers are found; never on iOS). It links `libkggml_whisper` dynamically, exports only
  `Java_*` symbols (checked by `audit-whisper-linkage.sh`), and runs every entry point behind a `try/catch` that
  returns a `kggml_status`. PCM to transcribe is copied once into native memory with
  `GetFloatArrayRegion` (~1 ms per 10 s of audio), so no JNI critical region is held during inference: on Android
  that would block garbage collection for the whole process (#218). Only the short, bounded resampler / downmixer
  calls pin their `float[]` / `short[]` buffers with `GetPrimitiveArrayCritical`, through an RAII guard that
  releases them on every path; no other JNI call happens while they are held. Segment text is
  returned as raw UTF-8 bytes and decoded leniently in Kotlin.
- **iOS:** Kotlin/Native calls this C ABI directly through cinterop (`src/nativeInterop/cinterop/kggmlWhisper.def`),
  pinning arrays with `usePinned { it.addressOf(0) }`; the klib embeds `libkggml_whisper.a`, linked statically with
  the runtime's `libkggml_runtime.a` into the consumer's binary.
- On the JVM, the shared `JvmEngineLibraryLoader` (`:kggml-runtime`) loads the runtime first (via `KggmlRuntime`),
  then `kggml_whisper` and `kggml_whisper_jni` from `-Dkggml.whisper.native.path` (Gradle points it at
  `build/native-whisper/lib` for `:kggml-whisper:jvmTest`), the `kggml.native.path` directory, the jar's
  `/kggml/native/<os>-<arch>/` (listed in `index-whisper.txt`; the published jar carries every desktop platform, #389),
  or `java.library.path`. Bundled libraries are extracted next to the runtime's when the runtime itself was extracted
  from its jar, and into a temporary directory of their own when the runtime came from an explicit path.

## Timing statistics

`kggml_whisper_get_timings()` / `kggml_whisper_state_get_timings()` (#413) report where the last transcription on a
context or streaming state spent its time: `kggml_whisper_timings` holds the milliseconds in the log-mel spectrogram,
the encoder (language detection included), the decoder (prompt, single-token and batched passes) and sampling, the
encoder passes and the tokens run through the decoder. whisper.cpp's own `whisper_get_timings()` reads only the
context's default state, which Kggml never uses, so the patch step (`cmake/kggml-whisper-patch.cmake`) appends two
hidden accessors that read and reset a state's counters; every transcription resets them when it starts and keeps a
copy when it ends, which the getters return (zero before the first transcription and after one that was rejected
or cancelled before it started; a call cancelled mid-run keeps the partial counters of the work it did, so check its
status first), so a later language detection or the load-time warm-up never shows up in them. `WhisperEngine` leaves `timings`
`null` when they cannot be read rather than failing a transcription that succeeded.

`WhisperEngine` turns them into `TranscriptionResult.timings` (experimental `InferenceTimings`: `encodeMs`, `decodeMs`,
`totalMs` measured on the engine thread, `audioDurationMs` and the derived `realTimeFactor`); a stream's
`TranscriptionEvent.Completed.timings` sums every decode of the stream, partial hypotheses included.
`WhisperEngine.loadMs` is how long the last model load took.

## PCM conversion

whisper.cpp accepts only 16 kHz mono Float32. `kggml_whisper_pcm_to_whisper()` (one-shot) and
`kggml_whisper_resampler_*` (streaming) convert interleaved Float32 or Int16 input with 1–8 channels at 1–384 kHz.
They forward to the runtime's PCM converter, `kggml_pcm_*` in `libkggml_runtime`
([`kggml_pcm.h`](../../kggml-runtime/native/include/kggml_pcm.h), #402), which every speech engine shares; its
filters and accuracy are described in [the runtime's README](../../kggml-runtime/native/README.md#pcm-conversion).
A failure's message is copied into `kggml_whisper_last_error()`, so callers of the whisper C ABI see no change.

## Tests

`tests/` is a GoogleTest suite run by CTest (86 tests, including the fuzz-corpus replay below). It needs no model download: `tests/tiny_model.cpp` writes a
structurally valid 1-layer whisper model with deterministic random weights at test time, so the real whisper.cpp
encoder and decoder run. The suite covers:

- resampling accuracy (44.1 / 48 kHz × mono / stereo × Float32 / Int16), aliasing, DC gain, chunked streaming, Int16
  normalization and downmixing through the forwarding `kggml_whisper_pcm_*` / `kggml_whisper_resampler_*` functions
  (the converter's own suite is the runtime's `test_pcm.cpp` / `test_pcm_resampler.cpp`);
- the `use_gpu` mapping and backend availability;
- abort before and during inference, including abort from another thread;
- streaming states: create / free balance, short-buffer padding through `whisper_full_with_state`, the
  `new_segment_callback` (ordering, readability from inside the callback, stop-by-status), `prompt_tokens`
  validation and carry-over (checked against what reached `whisper_full_params`), multi-window input, and
  isolation from the context's own results;
- exception-to-status mapping through test-only fault injection (`KGGML_WHISPER_TEST_HOOKS`, never in release
  builds).

### Fuzzing

`tests/fuzz/` holds two libFuzzer targets for the PCM input path, whose lengths, channel counts and sample rates come
straight from apps (issue #151):

- `fuzz_resampler.cpp`: the runtime's streaming resampler and `kggml_pcm_convert()` (to 16 kHz, as
  `kggml_whisper_pcm_to_whisper()` calls it) with fuzzer-chosen rates,
  channels, format, quality and chunking (raw invalid parameters must return `KGGML_STATUS_INVALID_ARGUMENT`);
  checks the exact output length, the per-call `max_output()` bound, `BUFFER_TOO_SMALL` reporting, bit-exact
  chunked vs one-shot output and `reset()`;
- `fuzz_pcm.cpp`: Int16 normalization, downmixing (in place and out of place, channel validation) and the
  1,000 ms zero-padding guard.

`scripts/ci/native-sanitizers.sh fuzz` builds them with `-fsanitize=fuzzer,address,undefined` (`KGGML_FUZZ=ON`, Clang
with libFuzzer: `scripts/ci/setup/linux.sh --fuzz`) into `build/native-whisper-fuzz` and runs each for 60 s
(`KGGML_FUZZ_SECONDS`) in the nightly `sanitizers` CI job and in `./scripts/ci-local.sh --only sanitizers`. The seed
corpus is generated by `tests/fuzz/make_corpus.cpp` (no binary fixtures are committed); the regular CTest suite
replays it through both targets on every build (`kggml_whisper_fuzz_*_replay`). A crashing input libFuzzer finds
(`build/native-whisper-fuzz/artifacts/`) becomes a GoogleTest case in the runtime's `test_pcm_resampler.cpp` / `test_pcm.cpp` (or, for the padding guard,
`test_resampler.cpp` here) with the bytes inline.
