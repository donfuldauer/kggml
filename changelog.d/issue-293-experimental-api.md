### New APIs

- **`@ExperimentalKggmlApi`** (#293): an opt-in marker for API that may still change. Using marked API is a compiler
  warning until you opt in with `@OptIn(ExperimentalKggmlApi::class)`; it may change or be removed in any minor
  release, with a CHANGELOG entry but no deprecation cycle. The README's new "Versioning and API stability" section
  describes the policy for stable, experimental and internal API, upstream updates and diagnostic strings.

### Upgrading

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
