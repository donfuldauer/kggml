### New APIs

- **Hugging Face Hub downloads** (#294, experimental): `HuggingFaceResolver` resolves a `HuggingFaceFile`
  (`hf://owner/name[@rev]/path` or a `huggingface.co/.../resolve/...` URL) to the commit its revision points to, with
  the file's size and LFS SHA-256 from the Hub API, and returns a commit-pinned, verified `DownloadRequest`. Tokens
  for gated or private repositories are sent only to the Hub endpoint, Hub errors are typed
  (`HuggingFaceNotFoundException`, `HuggingFaceAccessException`, `HuggingFaceResponseException`), and
  `resolve(file, cache)` keeps the resolution in a `<file>.kggml.json` sidecar (`ModelCache.METADATA_SUFFIX`) so
  pinned references resolve offline. The showcase's model catalog now downloads every model this way, all verified.

### Fixes

- `DownloadRequest.toString()` no longer prints credentials (#294): the values of `Authorization`,
  `Proxy-Authorization` and `Cookie` headers show as `<redacted>`.
- `ModelCache` ignores `*.kggml.json` sidecars in `entries()` / `totalBytes()`, deletes a model's sidecar with the
  model (`remove`, `trimToSize`), and `clearPartialDownloads()` removes sidecars whose model is gone (#294).
  `pathFor()` rejects names ending in `.kggml.json`.
