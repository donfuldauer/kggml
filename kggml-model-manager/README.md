# `:kggml-model-manager`

Optional, pure-Kotlin helpers for getting models onto a device and deciding whether they fit, for Android, iOS and
JVM Desktop. The module has no native C/C++ code and does not depend on any engine module. It depends only on
`:kggml-core-api` (for `MemoryPressureObserver`) and `kotlinx-coroutines`.

| Feature | API | Notes |
| --- | --- | --- |
| Header inspection | `ModelInspector.inspect(source)` / `inspectFile(path)` | Reads the magic number and parses GGUF (v1–v3) or legacy whisper.cpp `ggml` headers. Tensor data is skipped by position, so weights are never loaded. The experimental `inspect(ModelSource)` reads the same source an engine loads from, e.g. an Android asset or an open file descriptor (not on Windows). It reports the parameter count, quantization (`Q4_K_M`, `F16`, …), context length and a `PeakRamEstimate`. |
| RAM estimation | `estimateLlmPeakRam(header, LlmRamEstimateOptions)`, `estimateWhisperPeakRam(header)` | Weights, KV cache (llama.cpp / whisper.cpp formulas), compute buffers and overhead. The compute and overhead parts are heuristics, meant for planning a load. For a quantized llama.cpp KV cache, the experimental overload `estimateLlmPeakRam(header, options, keyCacheType = GgmlType.Q8_0, valueCacheType = …)` sizes the cache by the type's blocks (`F16`, `Q8_0` or `Q4_0`; a quantized value cache implies flash attention, so no score buffer is counted). The experimental `estimateLoraAdapterRam(header)` sizes a LoRA adapter (`general.type = "adapter"`) for `LlamaEngineOptions.loraAdapters`: its tensor bytes, which stay resident (not memory-mapped) next to the base model's estimate. The experimental `sharedModelPeakRam(engines)` combines the estimates of several engines on one `LlamaModel`, counting its weights once. |
| Resumable downloads | `ModelDownloader.download(DownloadRequest): Flow<DownloadEvent>` | Downloads in HTTP `Range` chunks (8 MiB by default) into `<dest>.part`. Network errors and 408/429/5xx are retried with backoff. It resumes after interruption or cancellation, and restarts if the server ignores `Range`. Size and SHA-256 are checked before an atomic rename to `<dest>`; on a mismatch the partial file is deleted. HTTPS only by default ([below](#https-and-redirects)). |
| SHA-256 | `Sha256` | Incremental and pure Kotlin. `Sha256.hashFileHex(fs, path)`. |
| Disk cache | `ModelCache(directory, maxBytes)` | Evicts least-recently-used files once the disk budget is exceeded. `pin(fileName)` protects files an engine has loaded. `clearPartialDownloads()`. |
| Low-memory eviction | `ResidentModelCache(budgetBytes).attachTo(observer)` | Holds loaded engines (any `AutoCloseable`). `MODERATE` trims idle models to half the budget; `CRITICAL` closes every idle model. Leased (in-use) models are never closed. |
| Platform I/O | `defaultModelFileSystem()`, `defaultHttpTransport()` | Android and JVM use `java.io`/`java.nio` and `HttpURLConnection`. iOS uses POSIX `stdio` and `NSURLSession`. Both interfaces are small, so you can plug in your own HTTP stack. |

## Download, verify and inspect

```kotlin
val cache = ModelCache(directory = "$appFilesDir/models", maxBytes = 8L shl 30)
val downloader = ModelDownloader()

downloader.download(
    cache.downloadRequest(
        url = "https://huggingface.co/.../resolve/main/model-Q4_K_M.gguf",
        fileName = "model-Q4_K_M.gguf",
        expectedSha256 = "…64 hex digits…",
    ),
).collect { event ->
    when (event) {
        is DownloadEvent.Started -> println("resuming at ${event.resumedFromBytes}")
        is DownloadEvent.Progress -> updateProgressBar(event.fraction)
        is DownloadEvent.Verifying -> println("verifying SHA-256…")
        is DownloadEvent.Completed -> println("ready: ${event.path}")
    }
}

val info = ModelInspector.inspectFile(cache.pathFor("model-Q4_K_M.gguf"))
println("${info.parameterCount} params, ${info.quantization}, ~${info.estimatedPeakRam.totalBytes shr 20} MiB")
```

If collection is cancelled or the network fails for good, the `.part` file is kept and the next `download()` of the
same request resumes from it. Failures are thrown from the flow:
- `ChecksumMismatchException` and `DownloadSizeMismatchException`: the partial file is deleted.
- `DownloadHttpException`: for example 404.
- `DownloadProtocolException`: the server broke the Range protocol, or redirected from HTTPS to plain HTTP.
- `DownloadTransportException`: the retries were used up.

## HTTPS and redirects

- `DownloadRequest` accepts only absolute `https://` URLs. A plain `http://` URL throws `IllegalArgumentException`
  unless the request sets `allowInsecureHttp = true` (also a parameter of `ModelCache.downloadRequest`). Use it only
  for a local test server or a trusted network, and keep `expectedSha256` set: over HTTP the bytes and the request
  headers travel in clear text. Other schemes (`file:`, `ftp:`) are always refused.
- Redirects (301, 302, 303, 307, 308) are followed, HTTP to HTTPS included, but a redirect from HTTPS to plain HTTP
  fails with `DownloadProtocolException` before the HTTP URL is contacted. `UrlConnectionHttpTransport` follows
  redirects itself (at most 20); `NSURLSessionHttpTransport` checks each redirect in a task delegate on iOS 15 /
  macOS 12 and later, and on older systems refuses a response that ended on plain HTTP.
- `headers` (for example `Authorization`) are sent only to the request's origin (scheme, host, port). When a
  redirect leaves it, for example to a CDN, only the downloader's `Range` header goes along. On iOS 14 and macOS 11
  and older, the system drops `Authorization` from every redirect, also within the origin.
- A custom `HttpTransport` gets the request URL already checked, but enforces the redirect rules itself.

## Hugging Face Hub

`HuggingFaceResolver` (experimental: `@OptIn(ExperimentalKggmlApi::class)`) turns a file of a Hugging Face Hub
**model** repository into a commit-pinned, verified `DownloadRequest`:

```kotlin
val resolver = HuggingFaceResolver(token = hfToken) // token: only for gated or private repositories
val file = HuggingFaceFile.parse("hf://ggml-org/SmolVLM-256M-Instruct-GGUF/SmolVLM-256M-Instruct-Q8_0.gguf")
val resolved = resolver.resolve(file, cache) // commitSha, sizeBytes, sha256, downloadUrl
ModelDownloader().downloadTo(resolver.downloadRequest(resolved, cache))
```

- **References.** `HuggingFaceFile(repo = "owner/name", path = "dir/file.gguf", revision = "main")`, or
  `HuggingFaceFile.parse(...)` of `hf://owner/name/path` (revision `main`), `hf://owner/name@rev/path` (a `/` in the
  revision percent-encoded: `hf://owner/name@refs%2Fpr%2F1/path`), or a `https://huggingface.co/owner/name/resolve/rev/path`
  or `.../blob/rev/path` URL. `toString()` prints the `hf://owner/name@rev/path` form, which `parse` reads back.
  Invalid names (`..` segments, control characters, a path starting with `/`) throw `IllegalArgumentException`.
- **Pinning.** `resolve` asks the Hub API which commit the revision points to now (`/api/models/<repo>/revision/<rev>`)
  and lists that commit's directory (`/api/models/<repo>/tree/<commit>`, at most 100 pages). The download URL names the
  commit, never the branch, so the bytes cannot change between resolution and download. A reference whose revision
  is a full 40-hex commit SHA (`isPinned`) never changes at all.
- **Verification.** Files stored in Git LFS (every model weight file) carry the SHA-256 the Hub reports; the download
  checks it and the size. Files stored in git itself (configs, small text files) have no SHA-256 in the API:
  `sha256` is `null`, and their download is size-checked and commit-pinned, but not hash-verified.
- **Tokens.** Gated and private repositories need a user access token (Hugging Face website, Settings → Access
  Tokens; a read token is enough). For a gated model, first accept its conditions on the model page with the same
  account. The token is sent as `Authorization: Bearer` only to the resolver's `endpoint`: the API calls, and the
  download request while it stays on that origin. The Hub redirects LFS downloads to its CDN on another origin, where
  the downloader drops the header (#256). It never appears in `toString()` (`DownloadRequest.toString()` redacts
  `Authorization`, `Proxy-Authorization` and `Cookie` values) or in exception messages.
- **Offline use.** `resolve(file, cache, fileName)` keeps the resolution in a sidecar file next to the model,
  `<fileName>.kggml.json` (`ModelCache.METADATA_SUFFIX`, written through a `.part` file and an atomic move). A pinned
  reference with a matching sidecar is answered from it without any request. Any other reference asks the Hub first
  and falls back to the sidecar only when the Hub is unreachable (`DownloadTransportException`: no network, or HTTP
  5xx / 429 after the retries); for a branch, that result may be stale. Not-found, access and malformed-response
  errors never fall back. `ModelCache` never lists, counts or evicts sidecars, deletes a model's sidecar with the
  model, and `clearPartialDownloads()` deletes sidecars whose model is gone.
- **Errors.** `HuggingFaceNotFoundException` (`kind`: `REPOSITORY`, `REVISION` or `FILE`; a private repository
  without a token looks like a missing one, the Hub answers both with 401), `HuggingFaceAccessException` (`gated`:
  accept the model's conditions; otherwise the token was rejected or lacks access), `HuggingFaceResponseException`
  (a malformed answer, or one over 8 MiB), `DownloadTransportException` (unreachable after `maxRetries` retries with
  exponential backoff) and `DownloadHttpException` (any other HTTP error).
- **Mirrors.** `HuggingFaceResolver(endpoint = "https://hub.example:8443")` talks to a Hub-compatible mirror
  (HTTPS only, no path). Requests, `Link` pages and the token never leave that origin.
- **Not supported.** Datasets and Spaces (other API prefixes; they hold no model files), and the Hub's POST
  `paths-info` and HEAD metadata (`HttpTransport` is GET-only): the two GET calls above give everything needed.

## Evicting loaded models on low memory

```kotlin
val observer = AndroidMemoryPressureObserver(context)   // iOS: IosMemoryPressureObserver(); desktop: ManualMemoryPressureObserver()
val resident = ResidentModelCache(budgetBytes = 3L shl 30)
resident.attachTo(observer)

val info = ModelInspector.inspectFile(path)
resident.getOrPut(path, info.estimatedPeakRam.totalBytes) { LlamaEngine(modelPath = path) }.use { lease ->
    lease.resource.generateText("Hello")
}
// While nothing holds a lease, an onTrimMemory / memory warning closes the engine.
```

`IosMemoryPressureObserver` lives in `:kggml-core-api` (`iosMain`) next to `AndroidMemoryPressureObserver`. It
reports every `UIApplicationDidReceiveMemoryWarningNotification` as `CRITICAL`.

## Tests

- `commonTest` runs on JVM, Android unit tests and the iOS simulator. It covers:
  - synthetic GGUF v1/v2/v3 and Whisper header byte arrays: valid files, every truncation point, corrupt magic and
    version, unknown types, implausible counts;
  - SHA-256 test vectors;
  - downloader scenarios against an in-memory scripted HTTP server and file system: resume, dropped connections,
    retry and backoff limits, Range ignored, unknown size, 416, SHA-256 and size mismatches, cancellation;
  - disk-cache LRU and pinning;
  - the Hugging Face resolver against hand-written Hub API responses (`HubFixtures.kt`, a scripted
    `FakeHubTransport`): references and their parsing, pagination, percent-encoding, the token, every error mapping,
    retries with virtual time, the 8 MiB body cap, the sidecar cache and offline fallback, and seeded mutations of the
    JSON fixtures (only `HuggingFaceResponseException` may come out of the parser);
  - simulated `MemoryPressureLevel` eviction.
- `jvmTest` runs the real `HttpURLConnection` transport and `java.nio` file system against a local Range-capable
  `com.sun.net.httpserver` server, including dropped connections, cancellation followed by resume, and servers
  without Range support, plus redirects: same-origin and cross-origin header handling, redirect loops, and an HTTPS
  server (self-signed certificate made with `keytool`) redirecting to plain HTTP, which is refused.
- `appleTest` checks the headers `NSURLSessionHttpTransport` sends on each redirect, and the refusal of plain HTTP.

## Manual verification

These checks are deferred to the owner's final acceptance pass (`docs/MANUAL_VERIFICATION.md`).

1. **Real download on devices.** On a physical Android phone and iPhone, start a download of a real
   ~500 MB GGUF with `expectedSha256` set.
   - Toggle airplane mode mid-download, then turn it off and collect again: the download resumes from the `.part`
     size rather than from 0.
   - Kill the app mid-download and relaunch: the download resumes again.
   - Then try a wrong SHA: it must fail and leave no `.part` file.
2. **Low-memory eviction.**
   - Android: run `adb shell am send-trim-memory <package> RUNNING_CRITICAL` with an idle engine in
     `ResidentModelCache`; the engine must be closed and its RSS released.
   - iOS: use Simulator → Debug → Simulate Memory Warning, and check the same on a device under memory pressure.
3. **RAM estimate sanity.** For `ggml-tiny.bin`, `ggml-base.en-q5_1.bin` and one 1–3B Q4_K_M GGUF, compare
   `estimatedPeakRam.totalBytes` with the peak RSS after the first transcription or generation. The estimate should
   be within about ±30%.
4. **Live Hugging Face resolution.** With network access, from a JVM `main` or the showcase's model manager:
   - resolve `hf://ggml-org/SmolVLM-256M-Instruct-GGUF/SmolVLM-256M-Instruct-Q8_0.gguf`: `sizeBytes` 175054528 and
     `sha256` `2a31195d3769c0b0fd0a4906201666108834848db768af11de1d2cef7cd35e65`, and its download verifies;
   - resolve a file of a gated model (for example `meta-llama/Llama-3.2-1B`) without a token, and with the token of
     an account that has not accepted its conditions: `HuggingFaceAccessException` with `gated = true`; then accept
     them on the model page and resolve again with the token: it resolves, and the download (redirected to the CDN)
     succeeds;
   - resolve into a `ModelCache` once, turn the network off and restart the app: a pinned reference resolves from
     its sidecar without network, a branch reference resolves from it after the retries (`fromCache = true`).
