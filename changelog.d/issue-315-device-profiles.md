### New APIs

- **Per-device backend profiles** (#315): `BackendConfig.useDeviceProfile` (default `true`) lets engines fill the
  settings you leave on automatic (`backend = AUTO`, `cpuThreads = AUTO_THREADS`, `useFlashAttention = null`) from
  Kggml's measured profile for the device it runs on. Profiles come from benchmarking real devices and only ever pick a
  configuration that produced correct output. Settings you pass explicitly are never changed, and `engine.backendConfig`
  shows what was applied.

### Performance

- **llama.cpp on an iPhone 13 and a Galaxy S22+ (Snapdragon 8 Gen 1)** (#315): the default configuration now runs
  llama models on the CPU with flash attention off (iPhone 13: 2 threads, 1.4× faster over five models than Metal,
  which drifted for Qwen2.5 Q4_K_M; S22+: 4 threads, as fast as before; its benchmark counted Qwen2.5 with flash attention
  on as wrong, which #311 traced to a near-tie token rounded differently by the two attention paths).

### Upgrading

- `BackendConfig` has a new constructor and `copy` parameter, `useDeviceProfile` (#315). Source code compiles
  unchanged; code compiled against 0.2.0 that calls the `BackendConfig` constructor or `copy` must be recompiled.
- On devices with a profile (so far a Galaxy S22+ and an iPhone 13, for `LlamaEngine`), `BackendConfig.DEFAULT` no
  longer resolves to the automatic choice (#315): the iPhone 13 runs llama on the CPU instead of Metal, and both phones
  with flash attention off. To keep the previous automatic choice, pass `BackendConfig(useDeviceProfile =
  false)`; to choose a backend yourself, set `backend`.

### Internal

- **Device benchmark harness** (#315): `:kggml-benchmark` measures every `BackendConfig` candidate per engine on pinned
  models, checks it against the CPU reference, and runs on Android and iOS phones exactly as Sauce Labs real devices do
  (`kggml-benchmark/RUNBOOK.md`); `scripts/bench/aggregate_profiles.py` turns the committed reports into the profiles,
  and `device-benchmarks.yml` checks the harness on an emulator and a simulator. Reports record the Kggml version, the
  ggml / llama.cpp / whisper.cpp pins and the device's GPU (and on Android its CPU clusters); each profile entry records the runs, versions
  and device it was measured with (`measuredWith`).
