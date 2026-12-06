### New APIs

- `DiffusionModelInfo.dimensionMultiple` (#304): the multiple the loaded model needs for `width` / `height` (64 for SD
  1.x / 2.x / XL, 8 or 16 for Flux, SD3 and other DiT models). The C ABI reports it as
  `kggml_diffusion_context_info.spatial_multiple`.

### Fixes

- **Diffusion sizes the model cannot produce fail at once** (#304): `DiffusionEngine.generate()` / `generateImage()`
  throw `IllegalArgumentException` for a `width` / `height` that is not a multiple of `modelInfo.dimensionMultiple`,
  before any native work. Before, a size such as 520×520 on an SD 1.x model ran the whole generation and then failed
  with `NativeFailureException` ("returned 576x576x3, expected 520x520x3"). `kggml_diffusion_generate()` returns
  `KGGML_STATUS_INVALID_ARGUMENT` for such sizes too.

### Upgrading

- C callers of `kggml_diffusion_context_get_info()` (#304): `kggml_diffusion_context_info` gained a trailing
  `int32_t spatial_multiple` field, so code built against the old header must be recompiled. Kotlin users are not
  affected (`DiffusionModelInfo`'s previous constructor and `copy` signatures are kept).
- Diffusion sizes that are multiples of 8 but not of the model's `dimensionMultiple` now throw at the call instead of
  failing after the generation (#304): round sizes to `modelInfo.dimensionMultiple`.
