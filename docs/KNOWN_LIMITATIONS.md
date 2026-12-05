# Known limitations

The limitations of Kggml as it is on `main`. Each release copies this list into its [`CHANGELOG.md`](../CHANGELOG.md)
section and its GitHub release notes ([`docs/RELEASING.md`](RELEASING.md#release-notes)). A pull request that removes a
limitation deletes its line here (and adds a changelog fragment saying so); one that knowingly ships a new limitation
adds a line. Keep one bullet per limitation, with the issue that tracks it; nothing may follow the list.

- **PowerVR Vulkan exclusion:** Imagination PowerVR GPUs (e.g., Pixel 10/11 Tensor) are excluded from Vulkan by default and fall back to CPU (`KGGML_VULKAN_ALLOW_POWERVR=1` overrides); `backendFallbackReason` says so.
- **Desktop Vulkan:** `kggml-runtime-vulkan` ships desktop modules for `linux-x86_64` and `windows-x86_64` only (no `linux-aarch64` / `windows-aarch64`; Apple platforms use Metal).
- **Kotlin/Native macOS:** `macosArm64` is published for `kggml-core-api` and `kggml-runtime`; the engines and the model manager follow in #93.
- **Android GPU `AUTO` policies** (#245) are based on Galaxy S22+ measurements; per-quantization device benchmarks are still pending.
