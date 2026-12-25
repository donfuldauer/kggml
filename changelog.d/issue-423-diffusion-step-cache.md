### New APIs

- **Step caches for diffusion** (#423, experimental): `DiffusionGenerationParams(cache = DiffusionCache(mode))` skips part of the model runs of a generation for a slightly different picture: `UCACHE` for SD 1.x / 2.x / XL, `EASYCACHE` and `DBCACHE` for DiT models (SD 3.5, Flux, ...), `SPECTRUM` for both. `DiffusionModelInfo.supportedCacheModes` lists the modes of the loaded model, `DiffusionEvent.Completed.cachedSteps` says how many steps were skipped, and a mode the model or the sampler does not support throws `InvalidInputException`. Without a cache every image is the same as before.
- C ABI (#423): `kggml_diffusion_generate_params` gained `cache` and `kggml_diffusion_context_info` gained `cache_modes` (both appended; initialise the params with `kggml_diffusion_generate_default_params()`), and `kggml_diffusion_cached_steps()` is new.

### Upgrading

- Only for users of a `0.7.0-SNAPSHOT` build: code compiled against `DiffusionGenerationParams(…, control)` or `DiffusionEvent.Completed(image, images)` of an earlier snapshot has to be recompiled, because their constructors and `copy` now also take `cache` and `cachedSteps` (#423). Code compiled against a released version keeps working.
