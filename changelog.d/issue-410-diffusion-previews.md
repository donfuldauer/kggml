### New APIs

- **Live image previews while denoising** (#410, experimental): `DiffusionGenerationParams(preview = DiffusionPreview(mode, everySteps, denoised))` adds `DiffusionEvent.Preview(step, totalSteps, image)` events to `DiffusionEngine.generate`, so an app can show the picture forming and cancel a bad seed early. `DiffusionPreviewMode.PROJECTION` is nearly free (a latent-to-RGB projection), `TAESD` decodes with the tiny autoencoder of `DiffusionModelFiles.taesdPath`, `VAE` with the full VAE. Previews never stall the sampler: a slow collector gets only the newest one. Concurrent engines each receive only their own previews. The showcase's Image Studio shows them.
- `DiffusionEngineOptions(previewTaesdOnly = true)` (#410, experimental): with a `taesdPath`, use TAESD only for previews and keep the full VAE for the final image.
- C ABI (#410): `kggml_diffusion_generate_params` gained `preview_mode`, `preview_interval`, `preview_noisy` and `preview_cb`, and `kggml_diffusion_context_params` gained `tae_preview_only` (appended; initialise both with their `*_default_params()` functions).

### Upgrading

- `DiffusionEvent` has a new subclass, `DiffusionEvent.Preview` (#410): a `when` over `DiffusionEvent` without an `else` branch needs a `Preview` branch (with `@OptIn(ExperimentalKggmlApi::class)`) to compile. It is only emitted when `DiffusionGenerationParams.preview` is set.
- The full constructors and `copy` of `DiffusionEngineOptions` and `DiffusionGenerationParams` gained `previewTaesdOnly` / `preview` after `loraApplyMode` / `loras` (#410): source with named arguments is unaffected; code compiled against a 0.6.0 snapshot that passed `loraApplyMode` or `loras` must be recompiled.
