### New APIs

- **Image-to-image and inpainting** (#291, experimental): `DiffusionEngine.generate(params, DiffusionImageToImageParams(initImage, mask, strength))` and the matching `generateImage` overload start from an existing RGB picture instead of noise; an optional 1-channel mask repaints only its white (`>= 128`) region. Load the engine with `DiffusionEngineOptions(imageToImage = true)`, which also loads the VAE encoder (about 34M parameters for SD 1.x); `DiffusionModelInfo.supportsImageToImage` reports it. The init image must be exactly the requested size, and its pixels are passed to native code without a Kotlin-side copy.
- **`DiffusionPhase.VAE_ENCODE_TILES`** (#291, experimental): with `vaeTiling = true`, the tiles of an image-to-image request's VAE encode are reported before the denoising steps. Every phase now comes from native code (`kggml_diffusion_progress_phase()` in the C ABI) instead of being guessed from the step sequence.

### Upgrading

- `DiffusionPhase` has a new entry, `VAE_ENCODE_TILES` (#291): an exhaustive `when` over `DiffusionPhase` needs a branch for it.
- C ABI (#291): `kggml_diffusion_generate_params` gains `init_image`, `mask_image` and `strength`, and `kggml_diffusion_context_info` gains `vae_encoder`, appended at the end. C callers must initialise the params with `kggml_diffusion_generate_default_params()` (as the header always required) and rebuild against the new header. `vae_decode_only = 0` in `kggml_diffusion_context_params` now loads the VAE encoder.

### Internal

- The showcase's Diffusion Studio gets a "Refine this image" action that runs image-to-image on the current result with a strength slider (#291).
