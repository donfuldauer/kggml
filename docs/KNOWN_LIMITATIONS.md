# Known limitations

The limitations of Kggml as it is on `main`. Each release copies this list into its [`CHANGELOG.md`](../CHANGELOG.md)
section and its GitHub release notes ([`docs/RELEASING.md`](RELEASING.md#release-notes)). A pull request that removes a
limitation deletes its line here (and adds a changelog fragment saying so); one that knowingly ships a new limitation
adds a line. Keep one bullet per limitation, with the issue that tracks it; nothing may follow the list.

- **PowerVR Vulkan exclusion:** Imagination PowerVR GPUs (e.g., Pixel 10/11 Tensor) are excluded from Vulkan by default and fall back to CPU (`KGGML_VULKAN_ALLOW_POWERVR=1` overrides); `backendFallbackReason` says so.
- **Desktop Vulkan:** `kggml-runtime-vulkan` ships desktop modules for `linux-x86_64` and `windows-x86_64` only (no `linux-aarch64` / `windows-aarch64`; Apple platforms use Metal).
- **One ggml per app:** an app cannot ship another copy of ggml, whisper.cpp, llama.cpp or stable-diffusion.cpp next to Kggml. A second static copy fails the Apple link and a second dynamic copy is warned about at runtime, but a static library that only calls ggml links against Kggml's copy undetected, and copies built with hidden symbols are not seen (#285; README, "One ggml per app").
- **No Swift-only distribution:** the Apple native code ships only inside the Kotlin klibs; there is no Swift package or xcframework for apps without a Kotlin shared module (#285).
- **Android GPU `AUTO` policies** (#245) are based on Galaxy S22+ measurements; per-quantization device benchmarks are still pending.
- **llama on Android OpenCL gives wrong output for Qwen2.5 on Adreno 730:** an explicit `GPU_OPENCL` request generates tokens that diverge from the CPU's at the first or second token for Qwen2.5-0.5B Q4_0 and Q4_K_M on a Galaxy S22+ (SmolLM2 is correct); `AUTO` uses the CPU for llama on Android, so only explicit requests are affected (#312).
- **OpenCL errors outside a tensor transfer still abort:** ggml's OpenCL backend reports a failed OpenCL call while uploading or reading tensors as an error Kggml can handle (a diffusion load falls back to the CPU, #317), but a failed call during graph compute, or another `GGML_ASSERT` in the backend, still ends the process; on Android its message is logged at FATAL priority (tag `ggml`) first. A failed transfer may also leave that one tensor's temporary OpenCL buffer allocated until the process exits.
- **Chat with images re-encodes them every turn:** a `LlamaEngine.chat` conversation that carries images starts a new session on each call, like `generate` with images, so every turn re-encodes its images and re-evaluates the whole prompt (#289).
- **Chat scope:** `LlamaEngine.chat` always opens a new assistant turn: continuing a partial assistant message ("prefill") and tool calls are not supported (#289).
- **Chat templates are not abortable:** chat templates run on llama.cpp's Jinja engine, which bounds recursion but not loop work, and rendering cannot be cancelled, so a GGUF from an untrusted source can carry a template that keeps the engine thread busy for a long time during the first `chat` / `formatChat`; load models only from sources you trust (#335).
- **Diffusion on GPUs that cannot build some Vulkan pipelines** (e.g. Adreno 730, #231): only SD 2.x models (SD 2.1, SD-Turbo) compute on the GPU while loading, so only they fall back to the CPU at load; for other model families (SD 1.x, SDXL, SD3, Flux) `AUTO` / `GPU_VULKAN` load on Vulkan and the first generation throws `NativeFailureException`; reload with `CPU_ONLY` (#318).
