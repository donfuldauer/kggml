### New APIs

- **Per-device backend profiles** (#315): `BackendConfig.useDeviceProfile` (default `true`) lets engines fill the
  settings you leave on automatic (`backend = AUTO`, `cpuThreads = AUTO_THREADS`, `useFlashAttention = null`) from
  Kggml's measured profile for the device it runs on. Profiles come from benchmarking real devices and only ever pick a
  configuration that produced correct output. Settings you pass explicitly are never changed, and `engine.backendConfig`
  shows what was applied.

### Performance

- **llama.cpp on a Galaxy S22+ (Snapdragon 8 Gen 1) and an iPhone 13** (#315): the default configuration now runs llama
  models on the CPU (S22+: 4 threads, iPhone 13: 2 threads, flash attention off), 9.6× and 1.4× faster than the
  automatic choice measured over five models, which on the S22+ (OpenCL) was also wrong for Qwen2.5 (#312) and on the
  iPhone 13 (Metal) drifted for Qwen2.5 Q4_K_M.

### Upgrading

- `BackendConfig` has a new constructor and `copy` parameter, `useDeviceProfile` (#315). Source code compiles
  unchanged; code compiled against 0.2.0 that calls the `BackendConfig` constructor or `copy` must be recompiled.
- On devices with a profile (so far a Galaxy S22+ and an iPhone 13, for `LlamaEngine`), `BackendConfig.DEFAULT` no
  longer resolves to the GPU (#315). To keep the previous automatic choice, pass `BackendConfig(useDeviceProfile =
  false)`; to choose a backend yourself, set `backend`.

### Internal

- **Device benchmark harness** (#315): `:kggml-benchmark` measures every `BackendConfig` candidate per engine on pinned
  models, checks it against the CPU reference, and runs on Android and iOS phones exactly as Sauce Labs real devices do
  (`kggml-benchmark/RUNBOOK.md`); `scripts/bench/aggregate_profiles.py` turns the committed reports into the profiles,
  and `device-benchmarks.yml` checks the harness on an emulator and a simulator.
