# Spike: streaming speech-to-text engines beyond Whisper

Issue #401. Question: how does Kggml add speech-to-text models other than Whisper, starting with models built for live
transcription (Moonshine streaming; NVIDIA's cache-aware FastConformer models), and what engine-agnostic API do they
share with `WhisperEngine`?

The prototype lives on the throwaway branch `feat/issue-401-stt-engines-prototype` (`spikes/transcribe-moonshine/`,
never merged). It compiles [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) v0.6.0 (`fcdf11ce`, MIT)
for the `moonshine_streaming` family only, against the ggml that `:kggml-runtime` ships (v1.1.1 `bb877c0c`), and runs
moonshine-streaming-tiny on `jfk.wav` (11.0 s). Its `README.md` has the build and run commands.

## Verdict

**Go: a new `:kggml-transcribe` engine module wrapping transcribe.cpp, pinned as a submodule and compiled per family
against `:kggml-runtime`'s ggml, with a Kggml-owned C ABI in front of it.** Moonshine streaming (#402) first, the
FastConformer family (`parakeet` in transcribe.cpp, #403) second.

- **Single ggml works today.** transcribe.cpp's `src/` compiles and links against the runtime's ggml with no change to
  ggml and three configure-time edits (below). The prototype's library exports no `ggml_*` symbol and resolves them all
  from `libggml.so` / `libggml-base.so` of `:kggml-runtime` (Linux x86_64 run; Android NDK arm64-v8a and x86_64 build).
- **Moonshine is fast where Whisper is slow.** On the same 4-core host, moonshine-streaming-tiny transcribes the clip
  offline in 166 ms against Whisper tiny.en's 325 ms and base.en's 673 ms, and finishes a live stream 90–96 ms after
  the last audio arrives, independent of turn length (Whisper's final decode is a whole encoder window).
- **Streaming has a per-feed cost a wrapper must manage.** Each `transcribe_stream_feed` costs ~20–30 ms of CPU here
  regardless of how much audio it carries, so feeding Whisper-style 20 ms chunks runs slower than real time. The
  engine must batch microphone audio (≥ 100 ms per feed, default 320 ms) and throttle partial decodes.
- **Not a port.** Porting the model graphs into Kggml would duplicate ~5,000 lines per family plus ~20,000 lines of
  shared scaffolding (loader, mel frontend, tokenizer, streaming commit policy) that upstream keeps fixing. Wrapping
  costs three small configure-time patches; the 0.x ABI churn is absorbed by Kggml's own C ABI, which is all JNI and
  cinterop see.

Estimate: #402 about 3–4 weeks of agent work in 5–6 pull requests (below); #403 about 1–2 weeks on top, once #402's
module exists.

## Measurements

Host: Linux x86_64, Intel Xeon @ 2.30 GHz, 4 cores, CPU backend, 4 threads; `jfk.wav` (11.0 s, 16 kHz mono). Whisper
through `:benchmarks` (`python3 -I scripts/ci/benchmark.py run --scenarios whisper-tiny-en-q8,whisper-tiny-en-q8-stream,whisper-tiny-en-q8-stream-fit-audio,whisper-base-en-q8,whisper-base-en-q8-stream,whisper-base-en-q8-stream-fit-audio --repetitions 3`,
medians); Moonshine through the prototype's driver (`kggml-transcribe-spike <model> jfk.wav 4 3 <chunkMs> <minDecodeIntervalMs>`,
medians of 3 after a warm-up). The driver calls the C API directly, without the Kotlin and JNI layers `:benchmarks`
adds (a few ms per call), so the comparison is indicative, not a benchmark result.

| Model (quant, file size) | Offline transcribe | Live stream: whole clip | Live stream: after last audio | Load |
| --- | --- | --- | --- | --- |
| Whisper tiny.en (q8_0, 44 MB) | 325 ms (RTF 0.030) | 878 ms (`Full`), 828 ms (`FitAudio`) | one 30 s encoder pass + decode | 61 ms |
| Whisper base.en (q8_0, 82 MB) | 673 ms (RTF 0.061) | 1,963 ms (`Full`), 434 ms (`FitAudio`) | one encoder pass + decode | 72 ms |
| moonshine-streaming-tiny (Q8_0, 50 MB) | **166 ms** (RTF 0.015) | 2,528 ms (320 ms feeds), 3,497 ms (100 ms feeds, 500 ms decode throttle), 4,342 ms (100 ms feeds), 13,766 ms (20 ms feeds) | **90–96 ms** | 28 ms |

- Whisper's stream numbers are `:benchmarks`' `*-stream` workloads: 20 ms chunks, VAD turns, **no partial hypotheses**
  (`partialStepMs = 0`). Moonshine's stream numbers include a partial hypothesis after every feed (the family's default
  cadence), so they buy live text that the Whisper rows do not produce. With partials on, Whisper re-runs its encoder
  every `partialStepMs` (300 ms by default).
- Moonshine's stream is far from saturating the CPU at 320 ms feeds (RTF 0.23) but not at 20 ms feeds (RTF 1.25): the
  per-feed overhead (graph build and scheduler reallocation for each encoder advance) dominates. A 500 ms decode
  throttle (`transcribe_moonshine_streaming_stream_ext::min_decode_interval_ms`) saves ~20 %; chunk size matters more.
- Every run produced the reference transcript ("And so, my fellow Americans, ask not what your country can do for
  you, ask what you can do for your country.").
- Peak RSS of the prototype process with moonshine-streaming-tiny Q8_0 loaded: 166 MB.
- Code size (x86_64, stripped): the prototype library is 650 KB, of which the shared scaffolding is ~460 KB of code and
  the `moonshine_streaming` family ~115 KB; `libkggml_whisper.so` is 624 KB for comparison. Each further family adds its
  own `src/arch/<family>/` only. Android arm64-v8a (stripped): 554 KB.

## 1. Single ggml (rule 1)

transcribe.cpp vendors ggml at `2ca32666` (ggml 1.1.0) with six downstream patches. None is in Kggml's ggml v1.1.1
(each applies cleanly to the pinned submodule). The Moonshine and FastConformer graph code needs none of them:

| Patch | What it does | Needed by Kggml's build? |
| --- | --- | --- |
| `0001-fix-threadpool-oversubscription` | `YieldProcessor()` on MSVC and a yielding spin in ggml-cpu's barrier, against deadlocks under CPU oversubscription | No (runtime fix inside ggml-cpu; worth an upstream ggml PR or a later `:kggml-runtime` evaluation, independent of this engine) |
| `0002-backend-reg-filter` | `ggml_backend_set_reg_filter`: a callback consulted before each backend registers | **API**: used once in `src/transcribe.cpp`. Removed by the configure-time patch; `:kggml-runtime` owns backend registration (`kggml_runtime_load_backend`), and transcribe.cpp's allowed-backend mask still filters the devices it uses |
| `0003-metal-mapped-buffer-null` | ggml-metal returns NULL instead of a buffer wrapping a NULL mapping | No (transcribe.cpp falls back to copying weights when wrapping fails, which upstream ggml also reports); candidate for upstream |
| `0004-cpu-x86-score-os-xsave-check` | x86 CPU variant scoring checks XCR0 so an OS-disabled AVX-512 state is not chosen | No (`GGML_BACKEND_DL` x86 variants; Kggml's desktop CPU variant choice is its own) |
| `0005-vulkan-keep-physical-devices` | enumerate Vulkan physical devices once (order can change on Windows) | No |
| `0006-dev-props-device-uuid` | `ggml_backend_dev_props::device_uuid` | **API**: read once in `src/transcribe.cpp` for `transcribe_device_info`. The patched copy reports NULL ("unknown", which the header allows) |

Kggml therefore carries no ggml patch. The engine build compiles patched copies of two upstream files, the same way
`:kggml-whisper` and `:kggml-diffusion` do today (`kggml-*-patch.cmake`, recorded in `NOTICE`):

1. `src/transcribe.cpp`: drop the `ggml_backend_set_reg_filter` call; report `device_uuid = NULL`.
2. `src/transcribe-arch.cpp`: the architecture registry, regenerated for the families compiled
   (`KGGML_TRANSCRIBE_FAMILIES`), so one family can ship without the other 24.
3. `src/transcribe.cpp`'s legacy `.bin` loader calls the `whisper` and `silero_vad` families directly; the prototype
   links stubs returning `TRANSCRIBE_ERR_NOT_IMPLEMENTED`. The engine should patch the dispatch instead (or upstream a
   per-family guard), so a `.bin` file is rejected with a typed error.

**Only the needed families compile.** The prototype compiles 25 shared translation units plus `src/arch/moonshine_streaming/`,
never `ggml/`, `src/third_party/` (miniz, Silero), `whisper`, `silero_vad` or the 22 other families. Its library depends
on the runtime's `libggml.so` and `libggml-base.so` only. `whisper-only-minimal` is unaffected: it never depends on the
new module, and its audit should forbid `transcribe_` / `moonshine` symbols like it forbids `llama` today.

Upstream asks worth filing (both make the patches unnecessary): a `TRANSCRIBE_FAMILIES` CMake option, and a build mode
that uses an external ggml (`find_package(ggml)`) with the two patched APIs behind `__has_include`/feature macros.

## 2. Platforms

| Platform | Status in the spike | Notes for #402 |
| --- | --- | --- |
| Linux x86_64 (JVM desktop) | built and run | |
| Android arm64-v8a, x86_64 | built with NDK 27.2 (API 28, `c++_shared`) against `:kggml-runtime`'s Android build; not run (no device or emulator in the session) | Kggml's CPU variants are `GGML_BACKEND_DL` modules; transcribe.cpp built without `TRANSCRIBE_GGML_BACKEND_DL` never loads backends itself (`transcribe_init_backends_default` is a no-op), so `kggml_runtime_load_cpu_backend` stays in charge. Device run: the Android instrumented contract and `:kggml-benchmark-app` |
| iOS, `macosArm64` | not built (no macOS host) | Same pattern as the other engines (#285): the engine's prelinked static archive leaves ggml unresolved. transcribe.cpp links Accelerate on Apple (`cblas` in the host decoder), which the engine's link must add |
| macOS / Windows desktop | not built | transcribe.cpp builds on both upstream (MSVC with `/EHs`, which Kggml's MSVC flags must match) |
| Metal / Vulkan / OpenCL | not run | transcribe.cpp picks devices from ggml's registry, so the GPU add-ons `:kggml-runtime` registers are found as they are for the other engines. Upstream publishes Metal and Vulkan timings for Moonshine; on tiny models the CPU is often as fast (upstream's catalog: CPU 62 ms vs Metal 79 ms on M4 for `jfk.wav`), so `DeviceProfiles` should decide per device. OpenCL is untested upstream |

## 3. Safety rules

- **Rule 3, abort:** `transcribe_set_abort_callback(session, cb, user_data)` is polled between chunks and after every
  decode step (the Moonshine family polls in 11 places), and also cancels an active stream (`TRANSCRIBE_ERR_ABORTED`,
  stream state FAILED). Mid-encoder abort is not supported, but Moonshine's encoder steps are short (tens of ms on
  CPU). The engine maps it to its `AbortGate` exactly like whisper's `abort_callback`.
- **Rule 3, threading:** a session is single-threaded; a model may be shared, but at most one run or active stream may
  be in flight per **model** (0.x limitation). One model plus one session per engine instance on the engine's serial
  dispatcher satisfies both; two engines load two models.
- **Rule 4, exceptions:** every public entry point is wrapped in `api_guard_*` (`bad_alloc` → `TRANSCRIBE_ERR_OOM`,
  others → `TRANSCRIBE_ERR_BACKEND`, frees never throw). Kggml's own `extern "C"` layer still catches everything and maps
  `transcribe_status` to `InferenceException` subclasses.
- **Rule 4, allocation failure:** weight allocation checks `ggml_backend_alloc_ctx_tensors` and returns
  `TRANSCRIBE_ERR_OOM` (`src/transcribe-load-common.cpp`), the behaviour #274 / #276 had to patch into whisper.cpp and
  stable-diffusion.cpp. ggml-internal `GGML_ASSERT`s remain, as for every engine.
- **Rule 4, zero copy:** `transcribe_run` and `transcribe_stream_feed` take `const float *` 16 kHz mono PCM, so the
  existing pinned-array / native-copy paths apply; no temporary files.
- **Logging:** `transcribe_log_set` once at process start, routed to Kggml's logger. The prototype shows transcribe.cpp
  logs a scheduler-buffer line per stream feed at INFO; the engine should install the sink with WARN as the floor.

## 4. Integration route

| | Wrap transcribe.cpp (submodule + Kggml C ABI) | Port the graphs into Kggml |
| --- | --- | --- |
| Code Kggml owns | C ABI (~1,000 lines), JNI, cinterop, Kotlin engine, 3 configure-time patches | the above plus ~5,000 lines per family and ~20,000 lines of loader, mel, tokenizer, stream policy |
| Upstream fixes | a submodule bump | re-port by hand |
| 0.x ABI churn | absorbed in Kggml's C ABI; pin bumps checked by CTest and the native contract | none |
| Review cost per bump | the diff of `src/` for compiled families, plus the patch sites (configure fails loudly if a site moves) | none, but no upstream fixes either |
| New families (#403) | add to `KGGML_TRANSCRIBE_FAMILIES` | another port |

Wrap. Pin by release tag commit (v0.6.0 `fcdf11ce`), record it in `NOTICE`, and bump through
`update-dependencies` like whisper.cpp. Kggml's C ABI (`kggml_transcribe.h`) exposes only what the Kotlin engine needs
(load with backend selection, model info, run, stream begin/feed/finalize/text, abort, free), so transcribe.h's
struct-size-versioned params never reach JNI or cinterop.

## 5. Engine-agnostic API (`:kggml-core-api`)

Today only `TranscriptionEvent` is shared. The proposal moves the engine-neutral surface into `:kggml-core-api`, all
`@ExperimentalKggmlApi`, without changing `WhisperEngine`'s released signatures:

```kotlin
// :kggml-core-api
@ExperimentalKggmlApi
public interface SpeechToTextEngine : InferenceEngine {
    /** Languages the loaded model transcribes (ISO 639-1), from the model: Moonshine "en", Nemotron 3.5 its locales. */
    public val supportedLanguages: List<String>
    public val isMultilingual: Boolean
    public val isTranscribing: Boolean

    public suspend fun transcribe(
        samples: FloatArray, sampleRate: Int = 16_000, channels: Int = 1,
        options: SpeechOptions = SpeechOptions.DEFAULT,
    ): SpeechResult

    public fun transcribeStream(
        audioFlow: Flow<FloatArray>, sampleRate: Int = 16_000, channels: Int = 1,
        options: SpeechStreamOptions = SpeechStreamOptions.DEFAULT,
    ): Flow<TranscriptionEvent>

    @IgnorableReturnValue
    public fun abortActiveTranscription(): Boolean
}

/** Engine-neutral options; engine-specific ones live in each engine's own options class. */
@ExperimentalKggmlApi
public class SpeechOptions(public val language: String? = null /* … */)

@ExperimentalKggmlApi
public class SpeechStreamOptions(
    public val transcription: SpeechOptions = SpeechOptions.DEFAULT,
    /** null: the engine's default. Whisper always segments into turns; natively streaming engines only when set. */
    public val vad: VadConfig? = null,
    /** Minimum interval between partial hypotheses (Whisper: partialStepMs; Moonshine: decode throttle). */
    public val partialIntervalMs: Int = 300,
)

@ExperimentalKggmlApi
public class SpeechResult(public val text: String, public val segments: List<TranscriptionSegment>, public val language: String?)
```

- **`WhisperEngine` is adapted, not extended:** `WhisperEngine.asSpeechToTextEngine(): SpeechToTextEngine`
  (experimental) returns a view that delegates to the engine and maps `SpeechOptions` / `SpeechStreamOptions` to
  `TranscriptionOptions` / `StreamingOptions`. Closing the view closes the engine. Overloads on `WhisperEngine` itself
  would not work: both the released members and the new ones default every parameter after the audio, so
  `engine.transcribe(samples)` and `engine.transcribeStream(flow)` would become ambiguous. With the adapter, every
  released `WhisperEngine` member and call site stays as it is, and `WhisperEngine`'s richer `TranscriptionResult` /
  `TranscriptionOptions` stay where they are. `TranscribeEngine` (#402) implements `SpeechToTextEngine` directly.
  Rule 7: every new declaration is experimental, and `ExperimentalApiTest` checks the overrides stay marked.
- **Shared types are new core types; the released Whisper types stay.** `:kggml-core-api` gets its own
  `TranscriptionSegment` (text, start/end ms) and `VadConfig`. `com.donfuldauer.kggml.whisper.streaming.VadConfig`,
  Whisper's `TranscriptionSegment` and the `StreamingOptions` / `TranscriptionResult` signatures that name them keep
  their classes and JVM descriptors (a `typealias` would not: existing binaries reference the old class names). The
  Whisper adapter converts between the two. The VAD gate's implementation (`VadTurnDetector`, `PcmRingBuffer`) moves
  into common code of `:kggml-core-api` (pure Kotlin, so the module still holds no native code), and Whisper's public
  declarations delegate to it.
- **Where the VAD lives in a stream:** Whisper needs turns (it decodes windows). Moonshine and Nemotron stream natively
  and commit text themselves (transcribe.cpp's commit policy: `committed_text` is append-only), so the VAD is optional
  for them: when set, a turn end calls `transcribe_stream_finalize` and starts a new stream (bounding Moonshine's
  latency growth with transcript length); when unset, one stream runs until the audio flow completes.
- **Events:** `TranscriptionEvent.PartialHypothesis` carries the tentative suffix; `CommittedSegment` carries newly
  committed text. Moonshine's committed prefix can transiently disagree with its raw hypothesis (documented upstream);
  the engine reports committed bytes only, never rewrites them.
- **Resampling / downmixing:** Whisper's PCM converter is native code in `:kggml-whisper`. The new engine needs the
  same; move the converter (`pcm.cpp`, `resampler.cpp`) into `:kggml-runtime`'s C ABI as `kggml_pcm_*`, so both engines
  call one copy.
- **Module and engine names:** `:kggml-transcribe` (package `com.donfuldauer.kggml.transcribe`), class
  `TranscribeEngine` with an options type naming the family (`TranscribeEngineOptions(family-specific settings)`),
  model family read from the GGUF (`general.architecture`) and reported as `TranscribeEngine.modelFamily`. One module
  for all transcribe.cpp families keeps one copy of the shared scaffolding; the families compiled are a build
  constant, so an app does not pay for families it cannot load only at the cost of the module's fixed size.

## 6. Models and fixtures

- **Format:** GGUF (`general.architecture = moonshine_streaming` / `parakeet`, `stt.*` metadata, tokenizer embedded).
  Published conversions: `handy-computer/moonshine-streaming-{tiny,small,medium}-gguf` (F32 / F16 / Q8_0, converted
  from `UsefulSensors/moonshine-streaming-*` with upstream's `scripts/convert-moonshine_streaming.py`) and the
  `parakeet` family repos listed in transcribe.cpp's `catalog/`. Kggml links to them pinned by revision and SHA-256
  (`benchmarks/models.json`, showcase `ModelCatalog`), and writes no converter of its own; the conversion scripts are
  Apache-2.0 tooling Kggml never ships.
- **Fixtures:** upstream has a stdlib-only synthetic GGUF writer (`tests/fixtures/make_gguf_fixtures.py`) with a toy
  `parakeet` model but none for Moonshine. Kggml generates a random-weight `moonshine_streaming` GGUF at test time
  (tiny dims, the tensor names of `src/arch/moonshine_streaming/weights.cpp`), SHA-256 asserted, as `TinyWhisperModel`
  does for Whisper; nothing derived from upstream weights is committed.
- **Licenses:** as in the issue's table. Docs, the showcase catalog, CI and benchmarks use the MIT Moonshine streaming
  models (English) and, for #403, Nemotron 3.5 (OpenMDW-1.1) and Parakeet TDT v3 (CC-BY-4.0, attribution documented).

## 7. Overlap

transcribe.cpp's `whisper`, `silero_vad`, `smart_turn` and diarization families are not compiled (`src/third_party/`
neither). Whisper stays in `:kggml-whisper` (whisper.cpp), and Silero VAD stays with #302. A later spike could compare
transcribe.cpp's Whisper against whisper.cpp, but nothing here depends on it.

## Plan for #402 (estimate)

1. `:kggml-core-api` shared surface (`SpeechToTextEngine`, options, new core `TranscriptionSegment` / `VadConfig`,
   VAD gate implementation) and the `WhisperEngine.asSpeechToTextEngine()` adapter (no new `WhisperEngine` overloads,
   released Whisper classes kept); `kggml_pcm_*` moved to `:kggml-runtime` (3–4 days).
2. `:kggml-transcribe` native: submodule, CMake with the three patches and `KGGML_TRANSCRIBE_FAMILIES=moonshine_streaming`,
   Kggml C ABI with CTest (errors, abort, short input, random-weight fixture), C ABI dump, hardening and linkage audits,
   Android / desktop / Apple static builds, `NOTICE` (5–7 days).
3. Kotlin engine: bridges (JNI, cinterop), serial dispatcher, abort, `transcribe`, `transcribeStream` with feed batching
   and the decode throttle, `commonTest` with a fake bridge and `EngineLifecycleContract`, native contract (4–6 days).
4. `:integration-tests`, `:benchmarks` scenarios (moonshine-streaming-tiny / small, pinned), `whisper-only-minimal`
   audit update, BOM and module lists (2–3 days).
5. Showcase engine choice, README / `docs-snippets`, `KNOWN_LIMITATIONS`, changelog, manual verification line (2–3 days).

#403 then adds `parakeet` to `KGGML_TRANSCRIBE_FAMILIES`, a chunk-size option for Nemotron's cache-aware streaming, a
toy fixture (upstream's generator already covers `parakeet`), benchmarks and the license table (1–2 weeks).
