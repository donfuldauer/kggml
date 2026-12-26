### Fixes

- Diffusion with a single step (`sampleSteps = 1`): the `GITS` scheduler no longer crashes, and `KARRAS` and `EXPONENTIAL` no longer compute an invalid (NaN) noise level. `AYS` and `GITS` no longer read past a table at extremely high step counts (from about 8,300) (#569).
