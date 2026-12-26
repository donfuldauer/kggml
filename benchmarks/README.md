# benchmarks

Performance regression suite (unpublished, issue #288). It drives the **public engine APIs**, `WhisperEngine`,
`LlamaEngine`, `DiffusionEngine` and `TranscribeEngine`, so what it measures is what an SDK user gets: the Kotlin generation loop, the
`Flow` plumbing and the JNI boundary included. It runs on pinned, SHA-256-verified models, writes a machine-readable
report, and a nightly workflow keeps a history and flags regressions.

| Part | Where |
| --- | --- |
| Harness (KMP: JVM + Android, no Apple targets) | `benchmarks/src/` (`BenchmarkRunner`, `BenchmarkScenario`, `BenchmarkMain.kt`, `AndroidBenchmarkTest`) |
| Models | [`models.json`](models.json): Hugging Face URLs pinned to a commit, SHA-256, size, license, set, optional speculative `draft` |
| Driver (the only entry point) | [`scripts/ci/benchmark.py`](../scripts/ci/benchmark.py): `fetch-models`, `run`, `android`, `compare`, `summary` |
| Nightly CI and history | [`.github/workflows/benchmarks.yml`](../.github/workflows/benchmarks.yml), branch `benchmark-data` ([CI_WORKFLOWS.md](../docs/CI_WORKFLOWS.md#benchmarks-benchmarksyml)) |

**Relation to `:kggml-benchmark`.** The device benchmark harness [`kggml-benchmark`](../kggml-benchmark/README.md) sweeps
every `BackendConfig` candidate on a device and checks each against a CPU reference, to choose the per-device backend
profiles (`DeviceProfiles`). This suite answers a different question: did a change make the default configuration of
each engine slower or bigger? It runs a fixed workload per engine, keeps a nightly history per host and compares
against it. The two share the model sources and the `jfk.wav` sample, nothing else.

## Scenarios

Every scenario runs in **its own process** (a fresh JVM, or one instrumentation run on Android), so peak RSS belongs to
one scenario. Each runs 1 warm-up iteration and then 5 measured repetitions; load time is measured on 3 separate engine
opens, and the measured repetitions reuse one engine. The CI set runs `ComputeBackend.CPU_ONLY` with
`BackendConfig.AUTO_THREADS` and the default flash-attention resolution.

| Scenario id | Model (set) | Workload | Metrics |
| --- | --- | --- | --- |
| `noop` | none | Start the process, load `kggml-runtime`, read `RuntimeInfo` | `peakRssMb` (the baseline subtracted from every other scenario) |
| `whisper-tiny-en-q8` | `ggml-tiny.en-q8_0.bin` (ci) | `WhisperEngine.transcribe` of `jfk.wav` (11.0 s, 16 kHz mono), language `en`, greedy | `loadMs`, `transcribeMs`, `realTimeFactor`, `peakRssMb` |
| `whisper-base-en-q8` | `ggml-base.en-q8_0.bin` (extended) | as above | as above |
| `whisper-distil-large-v35-f16` | distil-large-v3.5 `ggml-model.bin`, F16 (extended; English-only training, multilingual vocabulary, #400) | as above | as above |
| `whisper-<model>-stream` | each Whisper model above, same set | `WhisperEngine.transcribeStream` of `jfk.wav` fed in 20 ms chunks, language `en`, greedy, no partial hypotheses (`partialStepMs = 0`), `WhisperEncoderWindow.Full` | `loadMs`, `streamMs`, `realTimeFactor`, `peakRssMb` |
| `whisper-<model>-stream-fit-audio` | as above | as above with `WhisperEncoderWindow.FitAudio()` (#399) | as above |
| `moonshine-streaming-tiny-q8` | `moonshine-streaming-tiny-Q8_0.gguf` (ci, #402) | `TranscribeEngine.transcribe` of `jfk.wav`, language `en` | `loadMs`, `transcribeMs`, `realTimeFactor`, `peakRssMb` |
| `moonshine-streaming-small-q8` | `moonshine-streaming-small-Q8_0.gguf` (extended, #402) | as above | as above |
| `moonshine-streaming-<model>-stream` | each Moonshine model above, same set | `TranscribeEngine.transcribeStream` of `jfk.wav` fed in 20 ms chunks as one native stream: no voice-activity gate, no partial hypotheses (`partialIntervalMs = 0`) | `loadMs`, `streamMs`, `realTimeFactor`, `peakRssMb` |
| `nemotron35-asr-streaming-q4km`, `parakeet-tdt-v3-q4km` (+ `-stream`) | `nemotron-3.5-asr-streaming-0.6b-Q4_K_M.gguf` (OpenMDW-1.1), `parakeet-tdt-0.6b-v3-Q4_K_M.gguf` (CC-BY-4.0) (extended, #403) | as the Moonshine scenarios, through `kggml-transcribe-fastconformer` (`FastConformer.install()`); language `en`, or the model's English locale (`en-US`) when it declares no `en`; Nemotron streams at its default 1120 ms chunk and Parakeet TDT v3 (offline) turn by turn | as above |
| `llama-qwen05-q4km` | `qwen2.5-0.5b-instruct-q4_k_m.gguf` (ci) | 512-token prompt, 128 greedy tokens (below) | `loadMs`, `timeToFirstTokenMs`, `prefillTokensPerSecond`, `decodeTokensPerSecond`, `peakRssMb` |
| `llama-qwen05-q40` | `qwen2.5-0.5b-instruct-q4_0.gguf` (extended) | as above | as above |
| `llama-qwen15-q40` | `qwen2.5-1.5b-instruct-q4_0.gguf` (extended) | as above | as above |
| `llama-qwen15-q40-speculative` | `qwen2.5-1.5b-instruct-q4_0.gguf` + draft `qwen2.5-0.5b-instruct-q4_k_m.gguf` (extended; **report-only**) | the llama workload without and with the draft model, greedy and at temperature 0.8 (below) | `loadMs`, `speculativeLoadMs`, `{greedy,sampled}DecodeTokensPerSecond`, `{greedy,sampled}SpeculativeDecodeTokensPerSecond`, `{greedy,sampled}Speedup`, `{greedy,sampled}AcceptanceRate`, `peakRssMb` |
| `speech-kokoro-82m-f32` | `Kokoro-82M-F32.gguf` + `mmproj-Kokoro-82M-F16.gguf` (ci, #414) | `SpeechSynthesizer.speak` of a fixed text, default voice (below) | `loadMs`, `firstAudioMs`, `synthesizeMs`, `realTimeFactor`, `peakRssMb` |
| `llama-qwen05-q4km-embeddings` | `qwen2.5-0.5b-instruct-q4_k_m.gguf` (ci) | 32 passages embedded one by one and in batches (below) | `loadMs`, `singleTextsPerSecond`, `batchedTextsPerSecond`, `batchedSpeedup`, `peakRssMb` |
| `llama-qwen05-q4km-parallel` | `qwen2.5-0.5b-instruct-q4_k_m.gguf` (ci) | 4 prompts generated one after the other and in one batch (below) | `loadMs`, `sequentialTokensPerSecond`, `batchedTokensPerSecond`, `batchedSpeedup`, `peakRssMb` |
| `llama-qwen05-q4km-shared` | `qwen2.5-0.5b-instruct-q4_k_m.gguf` (ci) | 4 engines of one `LlamaModel` generating at the same time (below) | `loadMs`, `concurrentTokensPerSecond`, `aloneTokensPerSecond`, `engineRssMb`, `peakRssMb` |
| `diffusion-sdxs-512` | `sdxs.safetensors` (ci) | `generateImage`, prompt "a lighthouse on a cliff at sunset", 512×512, `sampleSteps = 1`, `cfgScale = 1.0`, seed 42 | `loadMs`, `generateMs`, `peakRssMb` |
| `diffusion-sd15-q8` | `stable-diffusion-v1-5-pruned-emaonly-Q8_0.gguf` (extended) | as above (a single step: speed only, not a usable picture) | as above |
| `diffusion-sd15-q8-step-cache` | as above (**report-only**) | one image without and with each step cache (below) | `loadMs`, `uncachedMs`, `{ucache,spectrum}Ms`, `{ucache,spectrum}Speedup`, `peakRssMb` |

**Whisper streaming workloads.** Each Whisper model runs three scenarios: `transcribe` (the plain id), `stream` and
`stream-fit-audio` (the driver passes `--workload`; Android: `-e kggml.bench.workload`). The streaming ones record the
committed transcript's `details.wordErrorRate` against the clip's known text (word-level edit distance after lower-casing
and dropping punctuation; above 1 when the model repeats or invents words), `details.segments` and
`details.encoderWindow`, so a faster window that costs accuracy shows up next to its speed-up.

**Moonshine streaming workloads (#402).** Each `transcribe` model runs `transcribe` (the plain id) and `stream`. Both
record `details.wordErrorRate` of the transcript against the same known text, `details.segments` and `details.family`,
so Moonshine's speed and accuracy sit next to the Whisper scenarios on the same clip. NVIDIA's FastConformer models
(#403) run the same two workloads in the extended set (`python3 -I scripts/ci/benchmark.py run --set extended
--scenarios nemotron35-asr-streaming-q4km,nemotron35-asr-streaming-q4km-stream,parakeet-tdt-v3-q4km,parakeet-tdt-v3-q4km-stream,whisper-base-en-q8-stream,moonshine-streaming-small-q8-stream`
compares them with Whisper and Moonshine on the host).

**Text-to-speech workload (#414).** A `speech` entry of `models.json` names its projector (`"projector": "<id>"`, an
entry of engine `speech-projector`), which the driver downloads with it and passes as `--projector` (Android:
`-e kggml.bench.projector <file name>`). `firstAudioMs` is the time from `speak` to the first PCM chunk (Kokoro's whole
first sentence), `synthesizeMs` the time to the end of the audio, and `realTimeFactor` that time divided by the length
of the audio.

**Speculative decoding workload (#299, report-only).** A llama entry of `models.json` with `"draft": "<llama id>"`
adds the scenario `<id>-speculative` (the driver passes `--workload speculative --draft <draft file>`; Android:
`-e kggml.bench.workload speculative -e kggml.bench.draft <file name>`, the draft copied like every model). The draft
must share the target's tokenizer and be an entry of the `ci` set or of the target's own set, so a run that selects
the scenario also fetches it; `--scenarios <id>-speculative` fetches and copies it too, without running it. The
manifest pairs Qwen2.5-1.5B-Instruct Q4_0 with Qwen2.5-0.5B-Instruct Q4_K_M, both already downloaded for other
scenarios, in the `extended` set only (never `ci`). The scenario runs the llama workload above (same prompt, context,
128 tokens, seed 42) on an engine **without** the draft, closes it, then on one **with**
`LlamaEngineOptions(draftModel = LlamaDraftModel(path))` (defaults: 3 drafted tokens per step), so only one engine is in
memory at a time. Each engine runs the warm-up and then the repetitions twice: greedy (`temperature = 0f`, the `greedy*`
metrics) and at `temperature = 0.8f` (`sampled*`). `*DecodeTokensPerSecond` is without the draft,
`*SpeculativeDecodeTokensPerSecond` with it, `*Speedup` the ratio of the two per repetition, and `*AcceptanceRate`
`LlamaEngine.speculativeStats.acceptanceRate`, reset before every measured repetition (no sample when nothing was
drafted). `details` add the draft counters (`{greedy,sampled}{Steps,DraftedTokens,AcceptedTokens}`),
`draftModel`, `maxDraftTokens`, `reportOnly: true`, and `greedyOutputMatches` / `sampledOutputMatches`: whether every
output with the draft equals the one without it (speculative decoding keeps the target's output apart from
floating-point differences between batched and single-token decodes, so a `false` is worth a look, not a failure).
The scenario is **report-only**: `compare` and `summary` list its metrics with the verdict `report only` and never
judge them, so it cannot fail the nightly gate or an A/B comparison. Its numbers depend on the device class far more
than the regression metrics: [`kggml-llama`'s README](../kggml-llama/README.md) may call speculative decoding "faster"
only for a configuration measured at a `greedySpeedup` of at least 1.3x on that device class. A 1.5B target gains
little over a 0.5B draft; the realistic case is a bigger pair such as Qwen2.5-7B-Instruct Q4_K_M with
Qwen2.5-0.5B-Instruct Q8_0, which is too large for CI. Run it by hand with the JVM harness directly (after the host
builds and `./gradlew :benchmarks:benchmarkDist`), with the two GGUF files you downloaded:

```bash
java -Xms512m -Xmx2g -Dkggml.native.path=build/native/lib -Dkggml.llama.native.path=build/native-llama/lib \
  -cp 'benchmarks/build/benchmark-dist/lib/*' com.donfuldauer.kggml.benchmarks.BenchmarkMainKt \
  --scenario qwen7b-speculative --engine llama --workload speculative \
  --model "$TARGET_GGUF" --draft "$DRAFT_GGUF" --backend CPU_ONLY --out build/bench-speculative.json
```

(`--backend GPU_METAL` on an Apple-silicon Mac; the report is the harness's own JSON, without the driver's peak RSS.)

SDXS needs 1 step and CFG 1 (stable-diffusion.cpp `docs/distilled_sd.md`). It replaces SD-Turbo, whose license
(Stability AI Non-Commercial Community) is not acceptable for a CI download. The `ci` set is about 1.7 GB; `extended`
adds about 6 GB.

**llama workload.** `LlamaContextConfig(contextLength = 2048, batchSize = 512)`. Before each repetition `clearSession()`
runs and `GenerationOptions(reusePromptCache = false)` is used, so every repetition does a full prefill. The prompt is a
fixed public-domain paragraph repeated and trimmed with `LlamaEngine.tokenize` to exactly 512 tokens, followed by the
instruction "Count from 1 to 200, separated by spaces:", which does not reach EOS early. The 512 tokens are the body
only: the prefill (and `details.promptTokens`) is the whole final prompt with the model's special tokens, 527 tokens
for Qwen2.5-0.5B. Generation is greedy
(`temperature = 0f`), `maxTokens = 128`, seed 42. A repetition with fewer than 64 generated tokens marks the scenario
`invalid`: reported, never compared, because it means the model or upstream behaviour changed, not the speed.

**Embeddings workload (#417).** A llama entry of `models.json` with `"embeddings": true` adds the scenario
`<id>-embeddings` (the driver passes `--workload embeddings`; Android: `-e kggml.bench.workload embeddings`). It embeds 32
fixed 16-word passages of the prompt paragraph with one `LlamaEngine.embed(text)` call each, then all of them with one
`embed(texts)` call, with mean pooling and the default `embeddingContextLength` (512 tokens per batch) and
`embeddingMaxSequences`. `batchedSpeedup` is the ratio of the two rates per repetition (listed, not judged).
`details.minCosineSimilarity` is the lowest similarity of a batched vector to its single one; below 0.99 the scenario is
`invalid`.

**Parallel workload (#421).** A llama entry with `"parallel": true` adds `<id>-parallel` (`--workload parallel`): four
short prompts, greedy, 64 tokens each, as four `LlamaEngine.generate` calls one after the other and then as one
`generateBatch` call on the same engine (`maxSequences = 4`). Both rates count every generated token over the wall time,
prompts included; `batchedSpeedup` is their ratio per repetition (listed, not judged). `details.equalTexts` counts the
prompts answered with the same text both ways: a near-tie may flip in a batch. Fewer than 32 generated tokens for a
prompt make the scenario `invalid`.

**Shared-model workload (#415).** A llama entry with `"shared": true` adds `<id>-shared` (`--workload shared`): four
`LlamaEngine`s of one `LlamaModel` answer the parallel workload's prompts at the same time, each with a quarter of the
CPU threads (`details.threadsPerEngine`; with all of them each, ggml's busy-waiting threads stall one another).
`concurrentTokensPerSecond` counts the tokens of all four over the wall time; `aloneTokensPerSecond` is one engine with
all the threads. `engineRssMb` is the resident memory the second, third and fourth engine each added once it had
generated (listed, not judged; Linux and Android), and `peakRssMb` covers the weights once plus every context. An engine
that adds half of `details.weightsMb` or more makes the scenario `invalid`: the weights were not shared. Where resident
memory cannot be read (macOS, Windows) that is not checked, and `details.weightsShared` is missing. `loadMs` is
`LlamaModel.loadMs`: the weights, without any engine's context.

**Step-cache workload (#423, report-only).** A diffusion entry with `"stepCache": true` adds `<id>-step-cache`
(`--workload step-cache`): a 256×256 image, 20 Euler steps, `cfgScale = 5`, seed 42, first without a step cache and then
with every `DiffusionCache` mode the model supports at its default settings, all on one engine. `<mode>Speedup` is the
uncached time divided by the mode's within a repetition; both include the text encoder and the VAE. `details` holds
`<mode>CachedSteps` and `<mode>PsnrDb`, the similarity of the picture to the uncached one (higher = more alike). The
manifest has SD 1.5 (extended). For a DiT model, whose licence keeps it out of the manifest, run the harness by hand; a
Stable Diffusion 3.5 GGUF without text encoders needs their files:

```bash
java -Dkggml.native.path=build/native/lib -Dkggml.diffusion.native.path=build/native-diffusion/lib \
  -cp 'benchmarks/build/benchmark-dist/lib/*' com.donfuldauer.kggml.benchmarks.BenchmarkMainKt \
  --scenario sd35-medium-step-cache --engine diffusion --workload step-cache --model "$SD35_GGUF" \
  --clip-l "$CLIP_L_GGUF" --clip-g "$CLIP_G_GGUF" --repetitions 1 --warmup 0 --out build/bench-step-cache.json
```

### Metric definitions

| Metric | Definition |
| --- | --- |
| `loadMs` | Wall time of one engine open (model load included), from the factory call to a usable engine; 3 samples. |
| `transcribeMs` | Wall time of one `transcribe` call over the whole clip. |
| `streamMs` | Wall time of one `transcribeStream` collection, from the first chunk to the end of the flow (every turn committed). |
| `realTimeFactor` | `transcribeMs` (streaming: `streamMs`) / the clip's length in ms (11 000 for `jfk.wav`). Below 1 is faster than real time. |
| `timeToFirstTokenMs` | From the `generate` call to the first `TokenEvent` that carries a token. |
| `prefillTokensPerSecond` | `details.promptTokens / timeToFirstToken`. `promptTokens` counts the whole final prompt as `generate` tokenizes it (`LlamaEngine.tokenize(prompt, addSpecial = true, parseSpecial = true)`): the 512-token body, the separator and the instruction, plus any special tokens the model adds, e.g. 527 for Qwen2.5-0.5B. |
| `decodeTokensPerSecond` | `(n − 1) / (t_last − t_first)` over the n generated tokens' arrival times. |
| `singleTextsPerSecond`, `batchedTextsPerSecond` | Texts embedded per second of wall time, one `embed(text)` call per text or one `embed(texts)` call for all. |
| `sequentialTokensPerSecond`, `batchedTokensPerSecond` | Tokens generated per second of wall time for four prompts, one `generate` call each or one `generateBatch` call for all. |
| `generateMs` | Wall time of one `generateImage` call (diffusion). |
| `uncachedMs`, `<mode>Ms` | Wall time of one image without a step cache and with the mode (step-cache workload). |
| `peakRssMb` | Peak resident set size of the scenario's process minus that of `noop`, in MiB (2^20 bytes). JVM: measured by the driver with `/usr/bin/time -v` (Linux, "Maximum resident set size", KiB) or `/usr/bin/time -l` (macOS, bytes) around the whole JVM; Android: `VmHWM` of `/proc/self/status`, read by the test. The raw values are kept in `details.peakRssRawMb` / `details.noopPeakRssRawMb`. |

Times use `kotlin.time.TimeSource.Monotonic`. Every metric reports `median`, `min`, `max`, `cv` (coefficient of
variation: population standard deviation / mean) and the raw `samples`; the driver recomputes them from the samples.
The JVM runs with fixed `-Xms512m -Xmx2g`, so heap sizing does not change between runs.

## Running it

Models are downloaded once into `~/.cache/kggml/bench-models/<sha256>/<file>` (`--cache DIR` or `KGGML_BENCH_CACHE`
elsewhere): a temporary file, verified by SHA-256 and size, then renamed, so a partial download is never used.
`--set ci` (default) runs the CI models, `--set extended` every entry, `--scenarios a,b` only those ids; `noop` always
runs. Results go to `<out>/<scenario>-<backend>.json` and the combined `<out>/report.json` (default `build/benchmarks`).

### Linux and macOS (JVM)

The JVM benchmark measures this checkout's native code: it loads the Release host builds of `build-host.sh` (presets
`linux-x64`, `linux-arm64`, `macos-arm64`) from `build/native*/lib` through `-Dkggml.native.path` /
`-Dkggml.<engine>.native.path`, never the natives inside the published jars.

```bash
./kggml-runtime/native/scripts/build-host.sh --no-tests
./kggml-whisper/native/scripts/build-host.sh --no-tests
./kggml-llama/native/scripts/build-host.sh --no-tests
./kggml-diffusion/native/scripts/build-host.sh --no-tests
./kggml-transcribe/native/scripts/build-host.sh --no-tests
./scripts/ci/setup/linux.sh --bench          # Linux only: GNU time (/usr/bin/time); macOS has it
python3 -I scripts/ci/benchmark.py fetch-models --set ci
python3 -I scripts/ci/benchmark.py run --set ci
```

`run` builds `:benchmarks:benchmarkDist` (through `scripts/ci/gradle-strict.sh`; `--skip-build` reuses it), then
starts one JVM per scenario × backend: `java -Xms512m -Xmx2g -D… -cp 'benchmarks/build/benchmark-dist/lib/*'
com.donfuldauer.kggml.benchmarks.BenchmarkMainKt`. `./scripts/ci-local.sh --only bench` runs the same two commands.

- **GPU backends:** `--backends cpu,metal` on an Apple-silicon Mac, `--backends cpu,vulkan` on Linux or Windows with
  a real GPU (host build with `--vulkan`, see [`kggml-runtime/native/README.md`](../kggml-runtime/native/README.md)).
  The report records the requested and the active backend of each scenario.
- **CPU variants:** `--cpu-variant <name>` sets `KGGML_CPU_VARIANT` for the harness, which prefers that ggml CPU
  backend variant when the CPU supports it (a host build with `--cpu-static-variants`, or the variant modules of a
  `KGGML_CPU_BACKEND_DL` build). `runtime.cpuBackendVariant` records the one that ran.

### Windows

Build the five host natives (runtime, whisper, llama, diffusion, transcribe) with the `windows-x64` preset (`build-host.sh` from Git Bash in an MSVC developer
environment; the libraries land in `build/native*/bin`), then run `python -I scripts/ci/benchmark.py run --set ci`.
Windows has no `/usr/bin/time`, so `peakRssMb` is not measured there; every timing metric is.

### Android (device or emulator)

```bash
export ANDROID_SERIAL=emulator-5554   # your device's serial, as `adb devices` lists it
python3 -I scripts/ci/benchmark.py android --serial "$ANDROID_SERIAL" --set ci
```

It builds the device-test APK (`:benchmarks:assembleAndroidDeviceTest -Pkggml.bundleNative=true`, the switch the
instrumented tests use), installs it with `adb install -r -t`, pushes the models and `jfk.wav` (each SHA-256 verified on
the host first) to `/data/local/tmp/kggml-bench/` and copies them with `run-as com.donfuldauer.kggml.benchmarks.test cp`
into the app's `files/kggml-bench/` as `<first 12 hex digits of the SHA-256>-<file>`, the name the instrumentation is
given. Then it runs one `am instrument -w -e class com.donfuldauer.kggml.benchmarks.AndroidBenchmarkTest
-e kggml.bench.scenario <id> …` per scenario (after deleting that scenario's previous report) and reads each report
with `adb exec-out run-as … cat`. A scenario still running after `--timeout-minutes` (60) is stopped with
`am force-stop` and reported as failed. The APK and the inputs stay installed for the next run: a copy is reused only
when its size and SHA-256 (`sha256sum` on the device) match, and copied again otherwise or when the device has no
`sha256sum`; `/data/local/tmp/kggml-bench/` is deleted. `--backends cpu,vulkan,opencl` adds the GPU add-ons.

### iOS (showcase, manual)

The suite has no Apple targets. On an iPhone, use the showcase app, whose status lines report the same metric
definitions: Whisper Studio shows "Transcribed 11.0 s in 0.62 s (RTF 0.06)", LLM Chat shows
"prefill 512 tok in 0.9 s (570 tok/s) · decode 38.2 tok/s · TTFT 0.9 s".

1. Install the showcase from Xcode (Release configuration), download **Whisper tiny.en** and **Qwen2.5 0.5B Instruct
   Q4_K_M** in the Models tab, and choose `CPU_ONLY` (or Metal). The catalog's Whisper model is the full-precision
   `ggml-tiny.en.bin`, not the `ggml-tiny.en-q8_0.bin` of the JVM / Android scenarios, so its numbers are not
   comparable with `whisper-tiny-en-q8`; Qwen2.5 0.5B Q4_K_M is the same file as `llama-qwen05-q4km`.
2. Whisper Studio: the app bundles no audio and has no file picker, so copy the clip into the app first. The clip is
   `kggml-whisper/native/third_party/whisper.cpp/samples/jfk.wav` in this checkout (the initialized whisper.cpp
   submodule). In Xcode open *Window → Devices and Simulators*, select the iPhone, then the Kggml Showcase app under
   *Installed Apps*, choose *Download Container…*, put `jfk.wav` into the package's
   `AppData/Library/Application Support/kggml/models/` (next to the downloaded models) and *Replace Container…*. In
   Whisper Studio pick Whisper tiny.en as the model: the **Whisper model (.bin)** field shows its absolute path, ending
   in `Application Support/kggml/models/ggml-tiny.en.bin`. Type the same path with `jfk.wav` in place of
   `ggml-tiny.en.bin` into the **WAV (16-bit / float) or raw 16 kHz PCM** field and transcribe it 5 times; note the
   median transcription time and RTF.
3. LLM Chat: send a long prompt and a counting request 5 times; note the median prefill tok/s, decode tok/s and TTFT.
4. Record the device, iOS version, Kggml commit and the medians in the pull request or issue.

## A/B comparison of a change

```bash
git switch main && python3 -I scripts/ci/benchmark.py run --set ci --out build/bench-main
git switch my-branch && python3 -I scripts/ci/benchmark.py run --set ci --out build/bench-branch
python3 -I scripts/ci/benchmark.py compare --baseline build/bench-main/report.json \
  --current build/bench-branch/report.json
```

The recipe needs the benchmark suite (`scripts/ci/benchmark.py`, `benchmarks/`) on **both** revisions: for a baseline
older than the suite, first port the same harness to that checkout (the same `benchmarks/` and driver), or the
baseline run cannot produce `report.json`. Rebuild the host natives after each switch when the change touches native
code. With a file as `--baseline`, `compare`
judges the current medians against that one report with the thresholds below and exits 1 when a metric regressed. Both
reports must come from the same host fingerprint: otherwise `compare` prints "not compared" and exits 2. A scenario is
matched on its requested **and** its active backend, so an `auto` scenario that resolved to different backends shows
"not compared (active …)", and a `peakRssMb` baseline of zero or below is "not comparable" rather than divided by.
Run both on an idle machine, on AC power, one after the other.

## Regression rules

`compare --baseline <history dir> --current report.json` (the nightly `record` job):

- **Baseline:** the median of the medians of the last 7 nightly (`schedule`) records with the same host fingerprint and
  the same `kggmlVersion` major.minor line. With fewer than 3 such records the metric shows "no baseline" and passes.
- **Thresholds** (relative change of the median in the bad direction): throughput and latency metrics (`*PerSecond`,
  `*Ms` except `loadMs`, `realTimeFactor`) 15 %; `loadMs` 30 % (dominated by the file cache); `peakRssMb` 10 %.
- **Noise guard:** a metric whose current coefficient of variation exceeds 0.10 is reported as `noisy` and not judged.
- **Report-only scenarios:** the speculative workload (`*-speculative`, or `details.reportOnly`) is listed with the
  verdict `report only` and never judged, against the history or an A/B baseline.
- **Failure:** only when the **same metric of the same scenario** regressed in the **two most recent** records of the
  fingerprint (`REGRESSION`). A single slow record shows `regressed` and passes. `invalid` and `failed` scenarios are
  never compared.
- **Since last release:** `summary` adds a column against the newest record whose commit is an ancestor of
  `v<LATEST_RELEASE>` (`git merge-base --is-ancestor`, read from `gradle.properties`): the number a release note quotes.

Results are compared only within one **fingerprint** (SHA-256 of `os`, `arch`, `cpuModel`, `logicalCores` and
`memoryMb`, rounded to whole GiB, truncated to 12 hex digits), because hosted runner hardware varies between runs.

## Result format (JSON, `schemaVersion: 1`)

```json
{
  "schemaVersion": 1,
  "kggmlVersion": "0.3.0-SNAPSHOT",
  "commit": "<40-hex>",
  "timestamp": "2026-12-05T08:43:00Z",
  "trigger": "schedule | workflow_dispatch | pull_request | local",
  "host": { "os": "linux", "arch": "x86_64", "cpuModel": "...", "logicalCores": 4, "memoryMb": 16384,
            "runner": "ubuntu-latest | macos-latest | local | android:<model>", "fingerprint": "<sha256-12>" },
  "runtime": { "ggmlCommit": "...", "whisperCommit": "...", "llamaCommit": "...", "diffusionCommit": "...",
               "transcribeCommit": "...", "cpuBackendVariant": "..." },
  "scenarios": [
    { "id": "llama-qwen05-q4km", "model": "llama-qwen05-q4km", "status": "ok | invalid | failed",
      "backend": { "requested": "CPU_ONLY", "active": "CPU_ONLY", "threads": 4, "flashAttention": true },
      "metrics": { "decodeTokensPerSecond": { "median": 0.0, "min": 0.0, "max": 0.0, "cv": 0.0, "samples": [] } },
      "details": { "promptTokens": 527, "generatedTokens": 128, "peakRssRawMb": 0 } }
  ]
}
```

A report contains **no absolute paths, user names or host names**: models are named by id, natives by submodule
commit, the runner name (`--runner` / `KGGML_BENCH_RUNNER`) must be a label of at most 64 letters, digits and
`._:+-` (a device model's other characters become `-`), and the driver replaces any path in an error message with a
placeholder (best effort for paths with spaces) (`scripts/ci/audit-history.sh` flags
developer-machine paths in the `benchmark-data` history too).

## Why CI is CPU only

Hosted runners have no usable GPU. The macOS runner's "Apple Paravirtual device" is not representative of Apple
silicon and can hang during the Metal warm-up (#236), and the Ubuntu runner only has software Vulkan (lavapipe), which
measures Mesa, not Kggml. Windows runs the same CPU code path as Linux on the slowest runners. Metal, Vulkan, Android
GPUs and iPhones are measured by hand with the procedures above (`docs/MANUAL_VERIFICATION.md`).
