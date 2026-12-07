# Kggml benchmark history

Written by the nightly `record` job of `.github/workflows/benchmarks.yml` on `main`: one
`scripts/ci/benchmark.py` report (schema version 1) per runner and night, filed as
`results/<host fingerprint>/<yyyy-mm-dd>-<commit sha12>.json`. `benchmark.py compare` and
`benchmark.py summary` read it; see `benchmarks/README.md` on `main`.
