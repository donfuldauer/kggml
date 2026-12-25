### Fixes

- **`DiffusionEngineOptions.keepTextEncoderOnCpu` and `keepVaeOnCpu` now take effect on GPU backends:** they were ignored, and the text encoders and the VAE ran on the GPU anyway. The C parameters `keep_clip_on_cpu` and `keep_vae_on_cpu` are fixed the same way. (#549)

### Upgrading

- **Apps that set `keepTextEncoderOnCpu` or `keepVaeOnCpu` with a GPU backend** now use less GPU memory, but encode prompts (text encoder) or decode images (VAE) more slowly, on the CPU. Remove the option to keep the speed of earlier versions. (#549)
