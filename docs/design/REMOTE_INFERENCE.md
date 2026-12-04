# Remote & Hybrid Inference — Design and Plan

Status: **proposal**, for owner review. Nothing here is implemented yet.

## 1. Goals

1. **One API, three placements.** Anything an app can do with `WhisperEngine`, `LlamaEngine` or `DiffusionEngine`
   locally, it can do against a Kggml server, with the same types (`TokenEvent`, `TranscriptionEvent`,
   `DiffusionEvent`, `GenerationOptions`, `InferenceException`, ...) and the same semantics.
2. **Seamless hybrid.** After a one-time setup, app code holds a `LlamaInference` (etc.) and never knows whether a call
   ran on the device or in the cloud. Placement is picked per call from connectivity, server health, local model
   availability, memory pressure and an app policy, and a call that fails on one side moves to the other where that
   is safe, including mid-stream.
3. **Same models, same code, one repository.** The server is built from the same commit and the same engine
   modules as the client SDK, so the wire protocol, option semantics and pinned `ggml` / `whisper.cpp` /
   `llama.cpp` / `stable-diffusion.cpp` commits can never drift. The same GGUF files (checked by SHA-256) run on
   both sides.
4. **Deploy anywhere with a GPU container.** One OCI image and a thin deployment file per target: Cloud Run, Azure
   Container Apps, GKE / EKS / AKS (Helm), Modal, Baseten, RunPod.

Non-goals (for now): multi-tenant model fine-tuning, training, a hosted Kggml service run by the project, and
bit-identical outputs across CPU and CUDA (seeded sampling is honoured on both sides, but floating-point results
differ between backends).

## 2. Architecture overview

```text
 App code ──► LlamaInference / WhisperInference / DiffusionInference   (interfaces, engine modules)
                 ▲               ▲                    ▲
                 │               │                    │
        LlamaEngine (local)  RemoteLlamaEngine   HybridLlamaEngine ──► picks local or remote per call
        native, unchanged    HTTP/SSE/WebSocket  (owns one of each, lazily)
                                 │
                                 │  Kggml Remote Protocol v1  (:kggml-remote-protocol, shared DTOs)
                                 ▼
                         :kggml-server (Ktor, JVM 21)
                           routes ─► EnginePool ─► LlamaEngine / WhisperEngine / DiffusionEngine
                                                     └─ :kggml-runtime + :kggml-runtime-cuda (GPU_CUDA)
                                 │
              one OCI image: kggml-server:<version>-cuda12 / -cpu
                                 │
   deploy/cloudrun  deploy/aca  deploy/helm (GKE/EKS/AKS)  deploy/modal  deploy/baseten  deploy/runpod  terraform/
```

The server is a Kotlin/JVM application that hosts the **same engine classes** the SDK ships. It does not use
upstream `llama-server` / `whisper-server`: reusing our engines is what guarantees identical option handling,
grammar support, error mapping, VAD and resampling on both sides.

## 3. Module plan

| Module | Package | Kind | Published | Responsibility |
| --- | --- | --- | --- | --- |
| `:kggml-remote-protocol` | `com.donfuldauer.kggml.remote.protocol` | Pure KMP (kotlinx.serialization) | yes | Wire DTOs, route constants, protocol version, error-code ↔ HTTP mapping. No Ktor, no engines. Used by client and server. |
| `:kggml-remote` | `com.donfuldauer.kggml.remote` | Pure KMP (Ktor client) | yes | `KggmlClient`, transport (SSE, WebSocket, multipart), auth, retry and circuit breaker, `ConnectivityMonitor` (Android / Apple / JVM), `ModelCatalog`, `RoutingPolicy` and the router. Depends on `:kggml-core-api`, `:kggml-remote-protocol`, `:kggml-model-manager`. |
| `:kggml-whisper-remote` | `com.donfuldauer.kggml.whisper.remote` | KMP | yes | `RemoteWhisperEngine`, `HybridWhisperEngine`, `KggmlClient.whisper(...)`. |
| `:kggml-llama-remote` | `com.donfuldauer.kggml.llama.remote` | KMP | yes | `RemoteLlamaEngine`, `HybridLlamaEngine`, `KggmlClient.llama(...)`. |
| `:kggml-diffusion-remote` | `com.donfuldauer.kggml.diffusion.remote` | KMP | yes | `RemoteDiffusionEngine`, `HybridDiffusionEngine`, `KggmlClient.diffusion(...)`. |
| `:kggml-runtime-cuda` | `com.donfuldauer.kggml.runtime.cuda` | KMP (JVM desktop native) | yes | ggml's CUDA backend as a `GGML_BACKEND_DL` add-on linking `:kggml-runtime`'s `libggml-base` (Linux x86_64 first, Windows x86_64 later), like `:kggml-runtime-vulkan`. Adds `ComputeBackend.GPU_CUDA`. Also usable by desktop apps on NVIDIA GPUs. |
| `:kggml-server` | `com.donfuldauer.kggml.server` | JVM application (Ktor server) | image only | HTTP server, engine pools, model store, auth, metrics, lifecycle. Shipped as an OCI image, not as a Maven artifact. |
| `deploy/` | — | config | — | One directory per target plus `terraform/` modules (section 9). |

Why per-modality `-remote` modules: binary modularity (rule 1) still holds. A whisper-only app adds
`kggml-whisper-remote` and never pulls llama or diffusion code. `:samples:whisper-only-minimal` does not depend on
any remote module, and its audit is unchanged.

Every new module goes into the `CLAUDE.md` / `AGENTS.md` module table, the `:architecture-tests` root-package
table, `kggml-bom` (published ones), release staging and the API dump checks (`api/` + `*.symbols` for the CUDA
add-on).

## 4. Shared API surface: engine interfaces

Today app code depends on the concrete `final` classes. To let a remote or hybrid implementation stand in, each
engine module gets an interface holding its **whole inference surface**, and the existing class implements it.
Existing callers keep compiling (source-compatible). It is not fully binary-compatible on the JVM: default arguments
move from the class to the interface (Kotlin does not let an override declare them), so the synthetic
`LlamaEngine.generate$default`-style bridges disappear from the ABI dump, and code compiled against 0.1.0 that relied
on a default must be recompiled. That is acceptable before 1.0 and is noted in the PR, as `docs/RELEASING.md`
requires for every API change.

```kotlin
// :kggml-llama, commonMain
public interface LlamaInference : InferenceEngine {
    public val contextLength: Int
    public val modelInfo: LlamaModelInfo
    public val supportsVision: Boolean
    public val isGenerating: Boolean
    public val sessionTokenCount: Int

    public fun generate(prompt: String, options: GenerationOptions = GenerationOptions.DEFAULT): Flow<TokenEvent>
    public fun generate(prompt: String, images: List<LlamaImage>, options: GenerationOptions = GenerationOptions.DEFAULT): Flow<TokenEvent>
    public suspend fun generateText(prompt: String, options: GenerationOptions = GenerationOptions.DEFAULT): GenerationResult
    public suspend fun generateText(prompt: String, images: List<LlamaImage>, options: GenerationOptions = GenerationOptions.DEFAULT): GenerationResult
    public suspend fun embed(text: String, normalize: Boolean = true): FloatArray
    public suspend fun tokenize(text: String, addSpecial: Boolean = false, parseSpecial: Boolean = false): IntArray
    public suspend fun detokenize(tokens: IntArray, renderSpecial: Boolean = false): String
    public suspend fun saveSession(): ByteArray
    public suspend fun restoreSession(session: ByteArray)
    public suspend fun clearSession()
    @IgnorableReturnValue public fun abortActiveGeneration(): Boolean
}

public class LlamaEngine /* unchanged */ : LlamaInference { /* modelPath, options, usesGpu stay class-only */ }
```

```kotlin
// :kggml-whisper, commonMain
public interface WhisperInference : InferenceEngine {
    public val isTranscribing: Boolean
    public suspend fun transcribe(samples: FloatArray, sampleRate: Int = SAMPLE_RATE, channels: Int = 1, options: TranscriptionOptions = TranscriptionOptions.DEFAULT): TranscriptionResult
    public suspend fun transcribe(samples: ShortArray, sampleRate: Int = SAMPLE_RATE, channels: Int = 1, options: TranscriptionOptions = TranscriptionOptions.DEFAULT): TranscriptionResult
    public fun transcribeStream(audioFlow: Flow<FloatArray>, sampleRate: Int = SAMPLE_RATE, channels: Int = 1, options: StreamingOptions = StreamingOptions.DEFAULT): Flow<TranscriptionEvent>
    public fun transcribeStreamPcm16(audioFlow: Flow<ShortArray>, sampleRate: Int = SAMPLE_RATE, channels: Int = 1, options: StreamingOptions = StreamingOptions.DEFAULT): Flow<TranscriptionEvent>
    @IgnorableReturnValue public fun abortActiveTranscription(): Boolean
}

// :kggml-diffusion, commonMain
public interface DiffusionInference : InferenceEngine {
    public val modelInfo: DiffusionModelInfo
    public val isGenerating: Boolean
    public fun generate(params: DiffusionGenerationParams): Flow<DiffusionEvent>
    public suspend fun generateImage(params: DiffusionGenerationParams, onProgress: (DiffusionEvent.Progress) -> Unit = {}): DiffusionImage
    @IgnorableReturnValue public fun abortActiveGeneration(): Boolean
}
```

`WhisperBackgroundFallback` changes to accept a `WhisperInference`. In hybrid mode it becomes largely redundant:
"backgrounded on iOS with Metal" is one of the router's inputs (section 7.3).

### 4.1 Additions to `:kggml-core-api`

- `ComputeBackend.GPU_CUDA` (accelerated, fallback `CPU_ONLY`, after `GPU_VULKAN` in `AUTO_PREFERENCE_ORDER` on
  desktop).
- Two `InferenceException` subclasses (they must live in `core`; the architecture tests enforce it) and matching
  `NativeErrorCode` entries:
  - `RemoteUnavailableException(reason: RemoteFailure, retryAfterMs: Long?)`: network down, timeout, TLS failure,
    `429`, `5xx`, server draining. Retryable. The hybrid engine catches it and fails over; an app only sees it when
    no placement can serve the call.
  - `RemoteRejectedException(reason: RemoteRejection)`: `401` / `403`, unknown model, model SHA-256 mismatch,
    protocol major mismatch, request too large for the server. Not retryable against the same server; the router
    marks remote ineligible for that model.
- `ExecutionLocation { LOCAL, REMOTE }`. It is exposed only by the hybrid engines (`HybridEngine.location:
  StateFlow<ExecutionLocation?>`) for apps that want a "running in the cloud" badge. Nothing else in the API
  depends on it.

### 4.2 Internal engine additions (needed for failover)

Both are `@InternalKggmlApi` on the local engines and exposed as protocol fields on the server. Neither needs new
native code: the generation loop already runs in Kotlin over `NativeLlamaBridge` primitives (`decode`,
`samplerAccept(token, applyGrammar)`, `samplerSample`), so both are Kotlin changes in `LlamaEngine`:

- **`LlamaEngine.prefill(tokens: IntArray)`**: evaluate a token history into the KV cache without sampling. It
  restores a session whose native KV blob is unusable on this side, by re-evaluating the token list the session
  file already holds.
- **Generation continuation**: `generate(..., continuation = IntArray)`. It treats `continuation` as already
  generated for this prompt: evaluate those tokens, feed them through the sampler chain (grammar, repetition
  penalty) with `llama_sampler_accept`, carry the stop-sequence text window and token index, then keep sampling.
  This lets a stream that broke after *k* tokens resume on the other side without restarting or breaking a JSON
  grammar.

## 5. Kggml Remote Protocol v1

### 5.1 Conventions

- Base path `/v1`. Every request sends `Kggml-Protocol: 1.<minor>`. Every response sends
  `Kggml-Protocol: 1.<minor>` and `Kggml-Server: <VERSION_NAME>+<git sha>`.
- Auth: `Authorization: Bearer <token>` on everything except `/healthz` and `/readyz`.
- JSON (UTF-8) for control data. Field names are exactly the Kotlin property names (`camelCase`). Enums use their
  Kotlin names (`"STOP_SEQUENCE"`, `"DPMPP_2M"`). An omitted field means the Kotlin default, applied by the shared
  mapping code. Both sides read with `ignoreUnknownKeys = true`, so additive fields never need a major bump.
- Binary payloads (PCM, images, embeddings) travel raw: as `multipart/form-data` parts, WebSocket binary frames, or
  `application/octet-stream`. Base64 in JSON is accepted as a fallback for simple clients.
- Streaming server → client uses **Server-Sent Events** over a normal `POST` response, which works through every
  target's ingress. Bidirectional audio streaming uses a **WebSocket**, with an HTTP-only fallback (section 5.5).
- Tracing: the client sends a W3C `traceparent` header; the server continues the trace.
- A session id (`Kggml-Session: <uuid>`, generated per hybrid engine instance) is a **routing hint** for session
  affinity. Correctness never depends on reaching the same instance (section 6.4).

### 5.2 Service endpoints

| Method & path | Purpose | Response |
| --- | --- | --- |
| `GET /healthz` | Liveness: the process is up. | `200 {"status":"ok"}` |
| `GET /readyz` | Readiness: every configured model is loaded and warmed up; `503` while loading or draining. | `200` / `503 {"status":"loading","models":{...}}` |
| `GET /metrics` | Prometheus text format (section 8.6). | text |
| `GET /v1/info` | Server and protocol capabilities. | `ServerInfo` |
| `GET /v1/models` | Models this server serves. | `ModelList` |
| `GET /v1/models/{id}` | One model, with engine-specific info. | `ModelDescriptor` |

```json
// GET /v1/info
{
  "protocol": { "major": 1, "minor": 0 },
  "server": { "version": "0.9.0", "gitSha": "c9da3e6" },
  "pins": { "ggml": "bb877c0c51f3", "whisperCpp": "197887742188", "llamaCpp": "7b74cb92d673", "stableDiffusionCpp": "3b4d26f3d92c" },
  "backend": "GPU_CUDA",
  "devices": [ { "name": "NVIDIA L4", "memoryBytes": 23034658816 } ],
  "features": ["llama.continuation", "llama.prefill", "whisper.websocket", "diffusion.sse"],
  "limits": { "maxRequestBytes": 67108864, "maxAudioMs": 3600000, "maxStreamSeconds": 3300, "maxQueue": 64 }
}

// GET /v1/models
{
  "models": [
    {
      "id": "qwen2.5-3b-instruct-q4km",
      "kind": "LLAMA",
      "files": [ { "role": "model", "sha256": "9f1c…", "sizeBytes": 1929903264 } ],
      "status": "READY",
      "llama": { "contextLength": 8192, "supportsVision": false, "supportsEmbeddings": true,
                 "modelInfo": { "description": "qwen2 3B Q4_K - Medium", "vocabularySize": 151936, "...": "..." } }
    },
    { "id": "whisper-large-v3-turbo-q5", "kind": "WHISPER", "files": [ { "role": "model", "sha256": "…" } ], "status": "READY" },
    { "id": "sdxl-turbo-q8", "kind": "DIFFUSION", "files": [ { "role": "model", "sha256": "…" }, { "role": "vae", "sha256": "…" } ],
      "status": "LOADING", "diffusion": { "supportsImageGeneration": true, "defaultSampler": "EULER_A" } }
  ]
}
```

The client compares `files[].sha256` with its `ModelCatalog` entry (section 7.2). On a mismatch, remote is
ineligible for that model and the client raises `RemoteRejectedException(MODEL_MISMATCH)` in `REMOTE_ONLY` mode.

### 5.3 Llama

| Method & path | Kotlin equivalent | Request | Response |
| --- | --- | --- | --- |
| `POST /v1/llama/{model}/generate`, `Accept: text/event-stream` | `generate(...)` | `GenerateRequest` (JSON, or multipart with `request` + `image` parts) | SSE `token` / `completed` / `error` |
| `POST /v1/llama/{model}/generate`, `Accept: application/json` | `generateText(...)` | same | `GenerationResult` |
| `POST /v1/llama/{model}/embed` | `embed` | `{"text": "...", "normalize": true}` | `{"embedding": [..]}`, or raw little-endian `f32` with `Accept: application/x-kggml-f32` |
| `POST /v1/llama/{model}/tokenize` | `tokenize` | `{"text","addSpecial","parseSpecial"}` | `{"tokens": [..]}` |
| `POST /v1/llama/{model}/detokenize` | `detokenize` | `{"tokens","renderSpecial"}` | `{"text": "..."}` |
| `POST /v1/llama/{model}/sessions/{id}/prefill` | `restoreSession` (token path) | `{"tokens": [..]}` | `204` |
| `DELETE /v1/llama/{model}/sessions/{id}` | `clearSession` | — | `204` |

```json
// POST /v1/llama/qwen2.5-3b-instruct-q4km/generate      Accept: text/event-stream
{
  "prompt": "<|im_start|>user\nList three primes as JSON.<|im_end|>\n<|im_start|>assistant\n",
  "images": [ { "type": "ENCODED", "part": "image0" } ],
  "options": {
    "maxTokens": 256, "temperature": 0.7, "topK": 40, "topP": 0.95, "minP": 0.05,
    "repeatPenalty": 1.1, "repeatLastN": 64, "seed": 42,
    "grammar": { "gbnf": "root ::= ...", "root": "root" },
    "stopSequences": ["<|im_end|>"],
    "addSpecialTokens": true, "parseSpecialTokens": true, "renderSpecialTokens": false,
    "reusePromptCache": true
  },
  "session": "6f1d0e7a-…",
  "continuation": { "tokens": [ 58, 17, 11 ], "text": "[2," }
}
```

```text
event: token
data: {"index":0,"tokenId":58,"text":"["}

event: token
data: {"index":1,"tokenId":17,"text":"2"}

: keepalive

event: completed
data: {"tokenCount":9,"stopReason":"END_OF_GENERATION","usage":{"promptTokens":31,"promptTokensCached":24,"queueMs":12,"timeToFirstTokenMs":88}}
```

- Event payloads are exactly `TokenEvent.Token`, `TokenEvent.Completed` and `TokenEvent.Error` (the latter as the
  error object of section 5.7). `usage` is extra, informational data: the remote engine exposes it as an optional
  callback but does not add it to `TokenEvent`.
- `continuation` (feature `llama.continuation`) resumes a broken stream: the server emits tokens from index
  `continuation.tokens.size` onward. `continuation.text` lets the server seed the stop-sequence window without
  detokenizing.
- `saveSession()` on a remote engine is served on the client side: the hybrid or remote engine already knows the
  token history of the session (prompt tokens via `tokenize` plus generated `tokenId`s), so it writes a `KGLS`
  session with an **empty native state** (section 6.4). No endpoint is needed.

### 5.4 Whisper (unary)

`POST /v1/whisper/{model}/transcribe` — `multipart/form-data`:

- part `request` (JSON): `{"format":"F32LE" | "S16LE", "sampleRate":48000, "channels":2, "options":{ ...TranscriptionOptions fields }}`
- part `audio` (binary): interleaved PCM in the stated format.

Response `200` (`TranscriptionResult`):

```json
{ "segments": [ { "index": 0, "text": " Hello world.", "startMs": 0, "endMs": 1480, "noSpeechProbability": 0.01 } ],
  "audioDurationMs": 1520, "backend": "GPU_CUDA" }
```

With `Accept: text/event-stream` the same request streams `segment` events (`TranscriptionEvent.CommittedSegment`)
and a final `completed`. Resampling, downmixing and the 1,000 ms floor (rule 4) run **on the server**, with the
same native code as on the device, so the client sends the audio as it has it.

### 5.5 Whisper (live streaming)

`GET /v1/whisper/{model}/stream` — WebSocket upgrade (feature `whisper.websocket`).

| Direction | Frame | Content |
| --- | --- | --- |
| client → server | text | `{"type":"start","format":"S16LE","sampleRate":16000,"channels":1,"options":{...StreamingOptions},"resume":{"nextSegmentIndex":0,"audioOffsetMs":0}}` |
| client → server | binary | PCM chunk (any size; 20–100 ms recommended) |
| client → server | text | `{"type":"end"}`: flush and complete |
| server → client | text | `{"type":"partial", ...PartialHypothesis}` / `{"type":"segment", ...CommittedSegment}` / `{"type":"completed", ...Completed}` / `{"type":"error", "error":{...}}` |
| server → client | text | `{"type":"ack","receivedMs":12340}`: flow control; the client keeps unacknowledged audio for replay |

The VAD gate, ring buffer and prompt carry-over run on the server with the client's `StreamingOptions`, so event
semantics are identical. `resume` lets a reconnecting or failing-over stream continue segment indices and
timestamps (section 6.3).

**HTTP-only fallback** (targets or proxies without WebSockets): the client runs the existing VAD gate locally and
sends each detected turn to the unary SSE endpoint. Partial hypotheses are then not available remotely; committed
segments are.

### 5.6 Diffusion

`POST /v1/diffusion/{model}/generate`, `Accept: text/event-stream`, body = `DiffusionGenerationParams` as JSON.

```text
event: progress
data: {"phase":"DENOISING","step":3,"totalSteps":20,"secondsPerStep":0.21}

event: completed
data: {"width":1024,"height":1024,"channels":3,"encoding":"RAW","part":"image"}
```

The image follows `completed`, as one `event: image` whose data is the base64 of the raw pixels (exactly
`DiffusionImage.pixels`). Responses are gzip-compressed. With `Accept: multipart/mixed`, the image is sent as a
binary part instead, avoiding base64. `Accept: application/json` returns the image without progress (the
`generateImage` path). `RANDOM_SEED` is resolved on the server; the seed used is reported in `completed.seed`.

### 5.7 Errors

```json
{ "error": { "code": "INVALID_INPUT", "message": "grammar does not parse at line 3", "nativeCode": -2,
             "retryable": false, "retryAfterMs": null } }
```

`code` is a `NativeErrorCode` name, and the client rebuilds the matching `InferenceException` subclass, so a remote
`InvalidInputException` is the same type an app already handles. Before the stream starts, errors use the HTTP
status below; after a `200`, they arrive as an SSE `error` event or a WebSocket `error` frame.

| HTTP | `code` | Client exception | Router action |
| --- | --- | --- | --- |
| 400 / 413 / 422 | `INVALID_INPUT` | `InvalidInputException` | none: the same input fails locally too |
| 401 / 403 | `REMOTE_REJECTED` (`AUTH`) | `RemoteRejectedException` | refresh token once, then mark remote ineligible |
| 404 | `REMOTE_REJECTED` (`UNKNOWN_MODEL`) | `RemoteRejectedException` | remote ineligible for this model |
| 409 | `REMOTE_REJECTED` (`PROTOCOL`) | `RemoteRejectedException` | remote ineligible until the app updates |
| 429 | `REMOTE_UNAVAILABLE` (`BUSY`) | `RemoteUnavailableException` | fail over now, back off by `Retry-After` |
| 500 | `NATIVE_FAILURE` | `NativeFailureException` | fail over once if local is ready |
| 503 | `REMOTE_UNAVAILABLE` (`NOT_READY` / `DRAINING`), `OUT_OF_MEMORY`, `BACKEND_UNAVAILABLE` | as named | fail over; count towards the circuit breaker |
| — | `CANCELLED` | `InferenceCancelledException` | none |
| network / TLS / timeout | `REMOTE_UNAVAILABLE` (`NETWORK`) | `RemoteUnavailableException` | fail over; circuit breaker |

### 5.8 Versioning

- The major version is in the path. A client talks only to servers with the same major, otherwise it raises
  `RemoteRejectedException(PROTOCOL)`. A server serves the previous major for at least one release after a bump.
- Minor versions are additive and advertised through `features`. The client never uses a feature the server does
  not list (e.g. no mid-stream failover to a server without `llama.continuation`; it restarts the generation
  instead).
- Golden JSON fixtures of every DTO, in `:kggml-remote-protocol`'s tests, freeze the wire format. Changing one is an
  API change and is noted in the PR, like the Kotlin ABI dumps.

## 6. Server design (`:kggml-server`)

### 6.1 Internal layout

```text
com.donfuldauer.kggml.server
  config/         ServerConfig: environment variables + optional JSON file (section 6.2)
  models/         ModelStore: resolve → download (model-manager ModelDownloader) → SHA-256 verify → cache dir
  engines/        EnginePool<E : InferenceEngine>, admission control, per-request timeouts, warm-up
  routes/         one file per modality; SSE writer with keepalive; WebSocket handler; multipart parsing
  mapping/        protocol DTO ↔ domain types (shared with the -remote modules through :kggml-remote-protocol)
  auth/           static API keys (hashed) or JWT (JWKS URL); per-key rate limits
  observability/  Micrometer Prometheus registry, OpenTelemetry tracing, structured JSON logs (no prompt logging by default)
  lifecycle/      readiness gate, SIGTERM drain, graceful shutdown
  Main.kt         Ktor (Netty) entry point
```

### 6.2 Configuration (environment first, so every target can set it)

| Variable | Default | Meaning |
| --- | --- | --- |
| `PORT` | `8080` | Listen port (Cloud Run, ACA and Modal set it). |
| `KGGML_CONFIG` | — | Path to a JSON config file (Kubernetes ConfigMap, mounted secret) for multi-model setups. |
| `KGGML_MODELS` | — | Short form: `id=kind:uri#sha256[;...]`, e.g. `qwen3b=llama:file:///models/qwen.gguf#9f1c…`. |
| `KGGML_MODEL_CACHE` | `/models-cache` | Where downloaded models are stored and verified. |
| `KGGML_BACKEND` | `AUTO` | `ComputeBackend` for every engine (`GPU_CUDA`, `CPU_ONLY`, ...). |
| `KGGML_GPU_LAYERS`, `KGGML_CPU_THREADS`, `KGGML_FLASH_ATTENTION` | engine defaults | `BackendConfig` fields. |
| `KGGML_LLAMA_CONTEXT`, `KGGML_LLAMA_SLOTS` | `8192`, `2` | `LlamaContextConfig.contextLength`, engines (later: batch slots) per model. |
| `KGGML_WHISPER_INSTANCES`, `KGGML_DIFFUSION_INSTANCES` | `2`, `1` | Engines per model. |
| `KGGML_MAX_QUEUE`, `KGGML_QUEUE_TIMEOUT_MS` | `64`, `30000` | Admission control: queue beyond this answers `429`. |
| `KGGML_AUTH` | `apikey` | `none` (local development only, refused unless `KGGML_ALLOW_INSECURE=1`), `apikey`, `jwt`. |
| `KGGML_API_KEYS_FILE` / `KGGML_JWKS_URL`, `KGGML_JWT_AUDIENCE` | — | Credentials source (a mounted secret, never an image layer). |
| `KGGML_DRAIN_SECONDS` | `8` | Grace for in-flight streams after `SIGTERM` (Cloud Run allows 10 s). |
| `KGGML_LOG_PROMPTS` | `0` | Never log prompts, audio or images unless set. |

Model URIs: `file://` (a bucket mounted by the platform: Cloud Storage FUSE, Azure Files, a Kubernetes PVC, a Modal
Volume) and `https://` (including Hugging Face `resolve` URLs and pre-signed bucket URLs). This keeps cloud SDKs out
of the image; provider schemes (`gs://`, `s3://`, `az://`) can come later behind the same `ModelStore` interface.
Every file is SHA-256 verified before it is loaded; a mismatch keeps `/readyz` at `503` and logs the reason.

### 6.3 Engines, concurrency and admission

- **Rule 3 holds unchanged:** each engine instance owns its single-threaded dispatcher. The server never shares an
  engine between concurrent requests. An `EnginePool` leases an idle instance per request.
- **v1 (simple pools):** `N` independent engine instances per model. This is right for whisper (models up to
  ~1.6 GB for large-v3-turbo) and diffusion (one image per GPU at a time). For llama, it duplicates weights per
  instance, so `N` is 1–3 depending on model and GPU memory. The server checks
  `model-manager`'s `PeakRamEstimate` against device memory at startup and refuses a configuration that cannot
  fit.
- **v2 (shared weights + continuous batching):** a `LlamaBatchEngine` (native, in `:kggml-llama`): one
  `llama_model`, one context with `n_seq_max = slots`, and a scheduler on one dedicated dispatcher that batches the
  next token of every active sequence into a single `llama_decode` (continuous batching, as in upstream
  `llama-server`), with per-slot prefix caching. Whisper gets the equivalent through one shared `whisper_context`
  and a `whisper_state` per request. Both are internal server-side types; the public engines are unchanged.
- **Admission:** a bounded queue per model. Requests beyond `KGGML_MAX_QUEUE`, or waiting longer than
  `KGGML_QUEUE_TIMEOUT_MS`, get `429` with `Retry-After`. The platform's concurrency limit is set to
  `instances + queue` so the platform scales out before the queue fills.
- **Cancellation:** a client disconnect cancels the Ktor call coroutine, which cancels the engine flow, which fires
  the native abort callback, exactly as on device. SSE sends a keepalive comment every 2 s during long prefills, so
  a disconnect is seen within seconds.

### 6.4 Sessions without sticky state

The server is stateless as far as correctness goes:

- Clients send the **full prompt** on every call (they already do, because local `reusePromptCache` works by
  prefix). The server matches the longest cached prefix among its idle engines or slots for that model, preferring
  the one last used by the same `Kggml-Session`. A miss costs a prefill, never a wrong answer.
- Session affinity (Cloud Run session affinity, an ingress consistent-hash on `Kggml-Session`) is purely a
  performance optimisation.
- `saveSession()` / `restoreSession()` work across placements because a `KGLS` session already stores the token
  history next to the native KV state. Restoring a session whose native state is empty, or comes from another
  build or backend, re-evaluates the token history (`prefill`). `SessionCodec` v2 adds a producer tag
  (`build sha + backend`) so a native blob is used only where it is known to be valid.

### 6.5 Lifecycle

1. Start: `/healthz` returns `200` immediately. Models are fetched and verified, engines created and warmed up
   (the existing load-time GPU warm-up, then one short inference), then `/readyz` returns `200`.
2. `SIGTERM`: `/readyz` returns `503 DRAINING`, new requests get `503 DRAINING` (so clients fail over), in-flight
   requests get `KGGML_DRAIN_SECONDS` to finish, and the rest are aborted with an `error` event (`CANCELLED`).
3. Engines are closed in order and the process exits.

### 6.6 Container images

Multi-stage `docker/Dockerfile.cuda`:

1. **Build stage** — `nvidia/cuda:12.4.1-devel-ubuntu22.04` + JDK 21: build `:kggml-runtime` and the engines'
   Linux natives with the existing scripts (`KGGML_WERROR=1`, hardening on), the CUDA add-on with
   `CMAKE_CUDA_ARCHITECTURES=75;80;86;89;90` (T4, A100, A10, L4, H100), then `:kggml-server:installDist`.
2. **Runtime stage** — `nvidia/cuda:12.4.1-runtime-ubuntu22.04` + a JRE 21, non-root user, no build tools.
   Entrypoint `kggml-server`. CUDA 12.4 keeps the image compatible with the drivers on every target listed.

`docker/Dockerfile.cpu` — the same without CUDA, on a JRE base image, for CPU-only deployments (whisper, small
models), local development and CI smoke tests.

Tags: `ghcr.io/donfuldauer/kggml-server:<VERSION_NAME>-cuda12` and `...-cpu`, built and published by
`release.yml` next to the Maven artifacts (same version, same commit). Images are scanned and carry an SBOM;
`NOTICE` gains the CUDA runtime redistribution note.

## 7. Client: seamless local ↔ remote

### 7.1 One-time setup

```kotlin
// Created once by the app (e.g. in its DI graph) — an instance, not a global (rule 3).
val kggml = KggmlClient(
    remote = RemoteConfig(
        endpoint = "https://inference.example.com",
        auth = BearerAuth { tokenStore.freshToken() },          // suspend; called again after a 401
    ),
    connectivity = ConnectivityMonitor(androidContext),       // ConnectivityMonitor() on iOS / macOS / JVM
    catalog = ModelCatalog(
        ModelSpec.llama(
            id = "qwen2.5-3b-instruct-q4km",
            model = ModelFile(url = "https://huggingface.co/.../qwen2.5-3b-instruct-q4_k_m.gguf", sha256 = "9f1c…"),
        ),
        ModelSpec.whisper(id = "whisper-base-q5", model = ModelFile(url = "...", sha256 = "…")),
    ),
    policy = RoutingPolicy(
        placement = Placement.PREFER_LOCAL,
        remoteOnMetered = true,
        provisionLocalModels = LocalProvisioning.ON_UNMETERED,  // download in the background, use remote meanwhile
    ),
    modelDirectory = appModelDir,
)

// Everywhere else, the app only sees the interfaces:
val llama: LlamaInference = kggml.llama("qwen2.5-3b-instruct-q4km", BackendConfig.DEFAULT)
val whisper: WhisperInference = kggml.whisper("whisper-base-q5")

llama.generate(prompt).collect { event -> /* identical to the local engine */ }
```

`kggml.llama(...)` returns a `HybridLlamaEngine` (or a plain `LlamaEngine` / `RemoteLlamaEngine` when the policy is
`LOCAL_ONLY` / `REMOTE_ONLY`). Its lifecycle is the normal `InferenceEngine` one: `close()` closes whatever local
engine it created and cancels remote streams. Factories that take a model path stay as they are for apps that never
go remote.

### 7.2 Model catalog

A `ModelSpec` names a model **once** for both sides: id, kind, files (role, URL, SHA-256, size), and per-kind
settings (`LlamaContextConfig`, projector file, diffusion component files). The router uses it to decide:

- **Local ready:** every file is in `modelDirectory` and verified (`model-manager` `ModelCache` / `Sha256`), and the
  `PeakRamEstimate` fits the device's memory budget.
- **Remote eligible:** the server's `/v1/models` lists the id with matching SHA-256 values and `status: READY`.
- **Provisioning:** with `LocalProvisioning.ON_UNMETERED` (or `ALWAYS`), a missing local model is downloaded in the
  background (resumable, verified) while calls go remote. Once verified, the next call runs locally. Downloads
  pause on metered networks and under `MemoryPressureLevel.CRITICAL`.

### 7.3 The routing decision

A pure function in `:kggml-remote` commonMain, tested exhaustively with fakes:

```kotlin
fun decide(policy: RoutingPolicy, s: RoutingSignals): Decision   // LOCAL, REMOTE, or Unavailable(reason)

data class RoutingSignals(
    val network: NetworkState,           // OFFLINE, ONLINE_UNMETERED, ONLINE_METERED, ONLINE_CONSTRAINED
    val remote: RemoteHealth,            // HEALTHY, DEGRADED(latencyMs), OPEN_CIRCUIT(untilMs), INELIGIBLE(reason)
    val local: LocalReadiness,           // READY, MISSING_MODEL, DOWNLOADING(fraction), TOO_LARGE, UNSUPPORTED
    val memoryPressure: MemoryPressureLevel,
    val appInBackground: Boolean,        // iOS: GPU work in background is revoked (rule 2)
    val callHint: CallHint,              // modality, expected size (prompt tokens, audio ms, image px)
)
```

| Placement | Order |
| --- | --- |
| `LOCAL_ONLY` | local, else the local error (no network use at all) |
| `REMOTE_ONLY` | remote, else `RemoteUnavailableException` / `RemoteRejectedException` |
| `PREFER_LOCAL` (default) | local if `READY` and not `CRITICAL` memory pressure and not (backgrounded on Metal), else remote if online and healthy and allowed on this network, else wait for the local download if one is running and `waitForLocal` is set, else fail |
| `PREFER_REMOTE` | remote if online and healthy and allowed on this network, else local if `READY` |

Signals come from:

- **`ConnectivityMonitor`** — Android: `ConnectivityManager.NetworkCallback` (validated, metered, constrained;
  `ACCESS_NETWORK_STATE` in the module manifest). Apple: `NWPathMonitor` (`isExpensive`, `isConstrained`). JVM:
  periodic probes only, since there is no OS API.
- **`RemoteHealthTracker`** — a circuit breaker per endpoint. It is closed on success, opens after N consecutive
  `RemoteUnavailable` failures or on `/readyz` `503`, and moves to half-open after exponential backoff with jitter
  (probe: `GET /readyz`). It tracks an EWMA of time-to-first-token for `DEGRADED`. Probes run only while some engine
  might want remote, never as a background poll loop.
- **`MemoryPressureObserver`** (existing) and app lifecycle (Android `ProcessLifecycleOwner`, iOS
  `UIApplication` notifications), fed into the client like `WhisperBackgroundFallback` does today.

The decision is made **per call**, at the start of the call. A healthy running call is never moved to "optimise";
it moves only when the side it runs on fails.

### 7.4 Failover, per modality

| Modality | Before the first event | Mid-stream |
| --- | --- | --- |
| Llama `generate` | retry on the other side transparently | resume on the other side with `continuation` = tokens emitted so far: indices continue, the grammar state is replayed, the remaining `maxTokens` budget is kept. Without `llama.continuation` on the server, emit `TokenEvent.Error(RemoteUnavailableException)` (no silent restart: the app already showed tokens). |
| Llama `embed` / `tokenize` / `detokenize` / `generateText` | retry on the other side | not applicable (unary) |
| Whisper `transcribe` | retry on the other side | not applicable (unary) |
| Whisper stream | reconnect or switch | the hybrid engine keeps audio since the last committed segment (bounded by `StreamingOptions.bufferMs`, at most `MAX_BUFFER_MS`) and replays it to the other side with `resume.nextSegmentIndex` / `audioOffsetMs`. Committed segments are never re-emitted; a partial hypothesis may repeat. |
| Diffusion | retry on the other side | restart on the other side with the same resolved seed; `Progress.step` starts over (documented). |

What fails over: `RemoteUnavailableException`, and locally `OutOfMemoryException` and `BackendUnavailableException`
(e.g. a GPU that fails warm-up). What never fails over: `InvalidInputException`, `InferenceCancelledException`, and
`RemoteRejectedException(AUTH)` after the token refresh.

Cancellation is uniform: cancelling the collector cancels whichever side is running (closing the HTTP stream there),
and `abortActiveGeneration()` / `abortActiveTranscription()` do the same.

### 7.5 What stays different (and is documented)

- `activeBackend` reports the backend of the side that ran the last call (`GPU_CUDA` when remote).
  `backendConfig` is the local configuration the app asked for.
- Outputs are not bit-identical across backends; seeded runs are reproducible per side.
- Remote calls send prompts, audio and images off the device. Apps decide with `Placement` (and can pass
  `LOCAL_ONLY` for sensitive calls via a per-call override, `withPlacement(Placement.LOCAL_ONLY) { ... }`, which uses
  a coroutine context element so no signature changes).
- Latency: remote adds network round-trips and queueing. The router can prefer local for short calls using the
  `callHint` and the `DEGRADED` latency estimate.

## 8. Cross-cutting concerns

### 8.1 Security

TLS only; the client refuses `http://` except to loopback in debug builds. Bearer tokens come from an app
`suspend` provider (refreshed on `401`). The server verifies JWTs (JWKS, audience, expiry) or hashed static API keys
from a mounted secret, with per-key rate limits and request size limits. Optional device attestation (Play
Integrity / App Attest) can be added as a token-provider concern later. Session files restored from remote clients
are size-checked and CRC-checked by `SessionCodec` before native parsing (as today).

### 8.2 Privacy

No prompt, audio or image logging by default (`KGGML_LOG_PROMPTS=0`); metrics carry counts and timings only;
traces carry ids, not content.

### 8.3 Model weights on each target

Weights are never baked into the default image. Each target mounts them (section 9) or the server downloads and
verifies them into `KGGML_MODEL_CACHE` at start. A "baked" image variant (`FROM kggml-server` + `COPY model`) is
documented for targets where cold start dominates and storage mounts are slow.

### 8.4 Scaling signals

Serverless targets scale on concurrent requests (set concurrency to `instances + queue`). Kubernetes scales on
`kggml_queue_depth` and `kggml_active_requests` through KEDA's Prometheus scaler (or HPA + prometheus-adapter).
Keep `min instances = 1` where cold model loads would hurt; use scale-to-zero where they would not.

### 8.5 Cost guards

`KGGML_MAX_QUEUE`, per-key rate limits, request size limits, `maxStreamSeconds`, `maxTokens` caps per key, and
scale-to-zero on serverless targets.

### 8.6 Metrics

`kggml_requests_total{model,kind,status}`, `kggml_request_duration_seconds`, `kggml_time_to_first_token_seconds`,
`kggml_tokens_generated_total`, `kggml_audio_seconds_total`, `kggml_diffusion_steps_total`, `kggml_queue_depth`,
`kggml_active_requests`, `kggml_engine_instances{state}`, `kggml_model_load_seconds`, `kggml_gpu_memory_bytes`.

## 9. Deployment targets

All of them run the same image with the same environment variables. Probes are always `/healthz` (liveness) and
`/readyz` (startup / readiness) on `PORT`.

| Target | Files in `deploy/` | GPU | Model storage | Scaling | Notes |
| --- | --- | --- | --- | --- | --- |
| Google Cloud Run | `cloudrun/service.yaml`, Terraform module | `nvidia-l4`, 1 per instance | Cloud Storage FUSE volume → `file:///models` | concurrency = instances + queue, min/max instances | CPU always allocated (no throttling) for streams; request timeout up to 3600 s; session affinity on. |
| Azure Container Apps | `aca/main.bicep`, Terraform module | serverless GPU workload profile (T4 / A100) | Azure Files volume | built-in HTTP scaling (KEDA) | WebSockets and SSE work through ACA ingress. |
| GKE / EKS / AKS | `helm/kggml-server/` + `values-gke.yaml`, `values-eks.yaml`, `values-aks.yaml` | `nvidia.com/gpu: 1`, node selector + tolerations per cloud | PVC (ReadOnlyMany) or an init container that downloads to local SSD | KEDA `ScaledObject` on `kggml_queue_depth`, or HPA | `PodDisruptionBudget`, `preStop` drain, `terminationGracePeriodSeconds` > `KGGML_DRAIN_SECONDS`, optional KServe `InferenceService` wrapper. |
| Modal | `modal/app.py` (~30 lines) | `gpu="L4"` (or any Modal GPU) | Modal Volume at `/models` | Modal autoscaling, `min_containers` for warm | `modal.Image.from_registry(<image>)` + `@modal.web_server(8080, startup_timeout=…)`. |
| Baseten | `baseten/config.yaml` (Truss `docker_server`) | per Truss `resources` | download at start into the cache, or Baseten's model cache | Baseten autoscaling | `start_command`, `server_port`, `readiness_endpoint: /readyz`, `liveness_endpoint: /healthz`. |
| RunPod | `runpod/` | per endpoint config | network volume at `/models` | RunPod workers | Prefer a load-balancing endpoint that runs the HTTP server directly; otherwise `runpod/handler.py` starts `kggml-server` in the container and forwards each job to it (streaming via a generator handler). |

`terraform/` holds one module per target (`cloudrun`, `aca`, `gke`, `eks`, `aks`) with the same inputs: `image`,
`models` (id, kind, URI, SHA-256), `gpu`, `min_instances`, `max_instances`, `concurrency`, `auth`. A small
`scripts/deploy.sh <target> <env-file>` wraps the per-target CLI for people who do not use Terraform.

## 10. Testing and CI

| Layer | Tests | Where |
| --- | --- | --- |
| Protocol | DTO round-trips, golden JSON fixtures per DTO, error-code ↔ HTTP mapping, enum names match the domain enums | `:kggml-remote-protocol` `commonTest` |
| Mapping | domain ↔ DTO for every option class, including defaults (an omitted field equals the Kotlin default) | each `-remote` module `commonTest` |
| Router | the decision table of section 7.3 over every signal combination; circuit-breaker timing with virtual time; provisioning transitions | `:kggml-remote` `commonTest` |
| Client transport | Ktor `MockEngine`: SSE parsing, WebSocket framing, retries, `401` refresh, `429` + `Retry-After`, disconnects | `:kggml-remote` `commonTest` |
| Server | Ktor `testApplication` with real engines on the existing tiny CC0/MIT fixtures, CPU only: every endpoint, cancellation → native abort, admission `429`, drain on shutdown, readiness gating | `:kggml-server` `jvmTest` |
| **Equivalence contract** | one shared suite per modality run against `LlamaEngine`, `RemoteLlamaEngine` (in-process server on loopback) and `HybridLlamaEngine`: same events, same exceptions, same lifecycle (`EngineLifecycleContract`). This is the test that proves "the API does not know". | `:integration-tests` |
| Failover | fault injection between client and in-process server (drop connection after *k* tokens / *n* audio ms, stall, `503`): llama continuation, whisper replay, diffusion restart, no duplicate committed segments | `:integration-tests` |
| Native | `LlamaEngine.prefill` and continuation in the shared native contract (`jvmTest`, iOS simulator, Android); later `LlamaBatchEngine` (new native batch-decode entry point) CTest under ASan / TSan | `:kggml-llama` |
| Image | build `Dockerfile.cpu`, start it, run the smoke subset of the contract suite against it; build (not run) `Dockerfile.cuda` on nightly | `ci.yml` Linux job + `scripts/ci/server-image.sh` (also a `ci-local.sh` step) |
| Deploy files | `helm lint` + `helm template` + kubeconform, `terraform validate`, `az bicep build`, YAML schema for Cloud Run, Ruff + mypy for the Modal / RunPod Python | `scripts/ci/verify-deploy.sh` (CI + `ci-local.sh` step) |
| Load | k6 scripts per modality against a real deployment (TTFT, tokens/s, p95, scaling behaviour) | manual; entries in `docs/MANUAL_VERIFICATION.md` |

`scripts/ci/classify_changes.py` gets new path classes (`kggml-*-remote`, `kggml-server`, `docker/`, `deploy/`)
so only the affected jobs run. GPU runs on real hardware per target are manual-verification entries (one line each),
never merge blockers.

## 11. Delivery plan

Proposed as **Phase 5: Remote & Hybrid Inference** (`phase-5`) with new labels `mod:remote`, `mod:server`,
`infra:deploy`. Each line is one issue; "after" lists its `Blocked by` dependencies.

### R1 — Shared surface

1. ADR + this document approved; update `CLAUDE.md` / `AGENTS.md` module table and architecture rules for the new modules.
2. `LlamaInference`, `WhisperInference`, `DiffusionInference` interfaces; engines implement them; `WhisperBackgroundFallback` takes the interface; ABI dumps. (after 1)
3. `core-api`: `RemoteUnavailableException`, `RemoteRejectedException`, `NativeErrorCode` entries, `ExecutionLocation`. (after 1)
4. `:kggml-remote-protocol`: DTOs, routes, versioning, error mapping, golden fixtures. (after 2, 3)
5. `LlamaEngine.prefill` + generation continuation (Kotlin over the existing bridge, internal API; `jvmTest` + the shared native contract). (after 1)
6. `SessionCodec` v2: producer tag, empty native state = token-only session. (after 5)

### R2 — Server MVP (CPU)

7. `:kggml-server` skeleton: config, Ktor, `/healthz` `/readyz` `/metrics` `/v1/info` `/v1/models`, lifecycle and drain. (after 4)
8. `ModelStore`: `file://` + `https://`, SHA-256 verify, cache, readiness gating. (after 7)
9. `EnginePool` + admission control + cancellation → native abort. (after 7)
10. Llama routes (generate SSE/JSON, embed, tokenize, detokenize, prefill, continuation). (after 5, 8, 9)
11. Whisper routes (unary + SSE) and the WebSocket stream. (after 8, 9)
12. Diffusion routes (SSE + multipart). (after 8, 9)
13. Auth (API keys, JWT), rate limits, size limits, privacy-safe logging, OpenTelemetry. (after 7)
14. `Dockerfile.cpu`, `scripts/ci/server-image.sh`, CI smoke test. (after 10, 11, 12)

### R3 — Remote client engines

15. `:kggml-remote` transport: Ktor client (OkHttp / Darwin), SSE, WebSocket, multipart, auth, retries. (after 4)
16. `RemoteLlamaEngine`, `RemoteWhisperEngine`, `RemoteDiffusionEngine` + equivalence contract suite against the in-process server. (after 10, 11, 12, 15)

### R4 — Hybrid routing

17. `ConnectivityMonitor` (Android, Apple, JVM) + `RemoteHealthTracker` (circuit breaker). (after 15)
18. `ModelCatalog` / `ModelSpec` + local readiness and background provisioning on `model-manager`. (after 15)
19. `RoutingPolicy` + decision function + per-call placement override. (after 17, 18)
20. `HybridLlamaEngine` with continuation failover and portable sessions. (after 6, 16, 19)
21. `HybridWhisperEngine` with audio replay failover. (after 16, 19)
22. `HybridDiffusionEngine`. (after 16, 19)
23. Failover fault-injection suite in `:integration-tests`. (after 20, 21, 22)
24. Showcase: "Remote" settings (endpoint, placement, live location badge); README + `docs-snippets` for the client setup. (after 20, 21, 22)

### R5 — GPU image and deployment

25. `:kggml-runtime-cuda` add-on + `ComputeBackend.GPU_CUDA` + linkage / hardening audits + `NOTICE`. (after 1)
26. `Dockerfile.cuda`, image publishing in `release.yml` (same version as Maven), SBOM and scan. (after 14, 25)
27. `deploy/cloudrun` + Terraform module. (after 26)
28. `deploy/aca` + Terraform module. (after 26)
29. `deploy/helm` with GKE / EKS / AKS values + KEDA + Terraform modules. (after 26)
30. `deploy/modal`, `deploy/baseten`, `deploy/runpod`. (after 26)
31. `scripts/ci/verify-deploy.sh` (lint / validate every target) in CI and `ci-local.sh`; deployment guide in `docs/`. (after 27–30)

### R6 — Scale and ecosystem (after the MVP is in use)

32. `LlamaBatchEngine`: shared weights + continuous batching + per-slot prefix cache, under sanitizers. (after 10)
33. Whisper shared context + per-request state. (after 11)
34. Asynchronous jobs API (`POST /v1/jobs`, poll, fetch) for work beyond platform request timeouts. (after 12)
35. Optional OpenAI-compatible adapter (`/openai/v1/chat/completions`, `/embeddings`, `/audio/transcriptions`) so existing tools can use a Kggml server. (after 10, 11)
36. k6 load-test scripts + per-target manual verification entries. (after 31)

Suggested order: R1 → R2 and R3 in parallel → R4 → R5. R5's CUDA add-on (issue 25) can start right after R1,
because CUDA builds are slow and benefit from early CI caching work.

## 12. Decisions for the owner

1. **Interfaces vs. hidden delegation.** Recommended: public `*Inference` interfaces (section 4). The alternative,
   making `LlamaEngine` itself delegate to local or remote internally, keeps one type but pulls networking into the
   engine modules and makes local-only properties (`modelPath`, `usesGpu`) ambiguous.
2. **Thin clients without native libraries.** The `-remote` modules depend on the engine modules (for the option and
   event types), so a remote-only app still ships the native libraries. Splitting each engine into `-api` (pure
   Kotlin types) and the native module would fix that; recommended only if a remote-only use case appears.
3. **Default placement:** `PREFER_LOCAL`, with remote only after explicit app configuration.
4. **Server language:** Kotlin/JVM on our engines (recommended, guarantees parity) vs. upstream C++ servers (less
   code, but semantics drift — the problem this design exists to avoid).
5. **Auth default:** API keys for the MVP, JWT for production deployments.
6. **CUDA add-on scope:** server image only at first, or also published for desktop apps on NVIDIA GPUs.
7. **Image registry:** GHCR under the repository, published by `release.yml` alongside Maven Central.
