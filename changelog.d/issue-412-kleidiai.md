### Performance

- **Arm KleidiAI kernels in the CPU backend** (#412): on arm64 Android, iOS, macOS and Linux, ggml's CPU backend now
  runs matrix multiplications of Q4_0, Q4_K, Q8_0, Q6_K and F32 weights (on SME2 cores also multi-row F16 ones,
  such as attention over an F16 KV cache) with Arm's KleidiAI micro-kernels when the CPU has the dot product
  instructions, for faster llama prompt processing and decoding on the CPU. It needs no code change. Each Android
  dot-product CPU module grows by about 131 KiB (stripped); the ARMv8.0 module, Windows arm64 and x86_64 are
  unchanged.

### New APIs

- `RuntimeInfo.cpuKleidiAi` (experimental) and the C function `kggml_runtime_cpu_kleidiai_active()` report whether the
  KleidiAI kernels run on this device (#412); the engines' system info strings list `KLEIDIAI = 1` too.

### Platforms & distribution

- KleidiAI v1.32.0 (Apache-2.0) is a new pinned native dependency of `kggml-runtime`, compiled from the
  `kggml-runtime/native/third_party/kleidiai` submodule (`git submodule update --init` when building from source;
  `-DKGGML_CPU_KLEIDIAI=OFF` builds without it). Its symbols stay internal to the Kggml libraries, so an app that also
  ships another KleidiAI copy links and runs both (#412).
