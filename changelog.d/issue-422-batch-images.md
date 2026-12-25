### New APIs

- **Several images per diffusion call** (#422, experimental): `DiffusionGenerationParams(count = n)` makes up to 16 variations in one generation, encoding the prompt and applying the LoRAs once; image `i` uses `seed + i`. `DiffusionEngine.generate` emits each as `DiffusionEvent.ImageReady(index, seed, image)` when it is decoded, `Completed.images` has them all, and the new `DiffusionEngine.generateImages` returns them as a list. `DiffusionEvent.Progress` and `Preview` name the image being worked on (`imageIndex`).
- C ABI (#422): `kggml_diffusion_generate_params` gained `batch_count` and `image_cb` (appended; initialise it with `kggml_diffusion_generate_default_params()`), and `kggml_diffusion_progress_image_index()` is new.

### Upgrading

- `DiffusionEvent` has a new subtype, `ImageReady` (#422): an exhaustive `when` over the events needs a branch for it, or an `else`. It is only emitted for a `count` above 1, so code that is not recompiled keeps working.
