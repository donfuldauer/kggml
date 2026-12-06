### Internal

- **Reproducible benchmark suite** (#288): `scripts/ci/benchmark.py` measures model load time, whisper real-time factor,
  llama time to first token and prefill / decode tokens per second, diffusion generation time and peak RSS through the
  public engine APIs on pinned models whose checksums are verified, and a nightly `benchmarks.yml` run keeps a
  per-runner history that flags regressions. Performance claims in these release notes can now be re-measured
  (`benchmarks/README.md`).
