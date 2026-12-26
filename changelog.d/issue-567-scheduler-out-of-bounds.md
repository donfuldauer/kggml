### Fixes

- **Out-of-bounds read with some step counts** (#567, `kggml-diffusion`): with the discrete schedule, step counts whose last timestep rounds to just below 0 (22 everywhere; also 20, the default, and others where the compiler fuses multiply and subtract, typically on ARM64) read one value before the sigma table when computing the last step.
