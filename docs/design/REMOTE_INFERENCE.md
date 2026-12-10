# Remote & Hybrid Inference — Design and Plan

Status: **accepted** (owner decisions recorded in [section 12](#12-owner-decisions)). Nothing here is implemented
yet. The work is planned for a later release whose `v<x.y.z>` milestone the owner has not assigned yet; every issue
is drafted in [REMOTE_INFERENCE_ISSUES.md](REMOTE_INFERENCE_ISSUES.md). This document describes the SDK as of 0.3.0
(chat templates, token scoring, device profiles, `macosArm64`) and is updated when the engines gain API before the
work starts ([section 4.3](#43-keeping-local-and-remote-in-step), [section 13](#13-open-issues-that-touch-this-plan)).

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
   Container Apps, GKE / EKS / AKS (Helm), Modal, Baseten, RunPod. For machines where a container cannot use the GPU
   (a Mac with Metal) or is not wanted, the same server ships as a standalone download for macOS, Windows and Linux.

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

Each engine is split into a pure-Kotlin **`-api`** module (interfaces, options, events, results, pure-Kotlin helpers)
and the existing native module, which keeps its coordinates and re-exports its `-api` module. The packages do not
change, so imports keep working. The remote modules depend only on the `-api` modules, which is what lets a
remote-only app ship **without any native library** (decision 2). Every new client module targets what the SDK
targets today: Android, iOS, Kotlin/Native `macosArm64` and JVM desktop. The `-api` and remote modules carry no native
code, so the Apple static linkage of the engines (#285: one ggml per app through the klibs) is unaffected.

| Module | Package | Kind | Published | Responsibility |
| --- | --- | --- | --- | --- |
| `:kggml-whisper-api` | `com.donfuldauer.kggml.whisper` | Pure KMP | yes | `WhisperInference`, `WhisperEngineFactory`, `TranscriptionOptions`, `StreamingOptions`, `VadConfig`, `WhisperEngineOptions`, `WhisperSegment`, `TranscriptionResult`, audio-format constants, and the pure-Kotlin VAD turn detector, PCM ring buffer and window floor (also used by the client's HTTP-only streaming fallback). |
| `:kggml-llama-api` | `com.donfuldauer.kggml.llama` | Pure KMP | yes | `LlamaInference`, `LlamaEngineFactory`, `GenerationOptions`, `GenerationResult`, `LlamaGrammar` (with the JSON Schema → GBNF converter), `LlamaImage`, `LlamaContextConfig`, `LlamaEngineOptions`, `LlamaModelInfo`, `LlamaPooling`, the chat types (`ChatMessage`, `ChatRole`, `ChatOptions`, `ChatTemplate`), `TokenScores` (its constructor becomes `@InternalKggmlApi` so a remote engine can build one), and `SessionCodec` / `Utf8StreamDecoder` as `@InternalKggmlApi`. |
| `:kggml-diffusion-api` | `com.donfuldauer.kggml.diffusion` | Pure KMP | yes | `DiffusionInference`, `DiffusionEngineFactory`, `DiffusionGenerationParams`, `DiffusionEvent`, `DiffusionImage`, `DiffusionModelFiles`, `DiffusionEngineOptions`, `DiffusionModelInfo`, the sampler / scheduler / phase enums, the progress tracker. |
| `:kggml-whisper`, `:kggml-llama`, `:kggml-diffusion` | unchanged | KMP Native | yes | `api(...)` their `-api` module (exported in the iOS frameworks) and keep the `*Engine` classes, the native bridges and `*Engine.factory` (the engine's `*EngineFactory`). |
| `:kggml-remote-protocol` | `com.donfuldauer.kggml.remote.protocol` | Pure KMP (kotlinx.serialization) | yes | Wire DTOs, route constants, protocol version, error-code ↔ HTTP mapping. No Ktor, no engines. Used by client and server. |
| `:kggml-remote` | `com.donfuldauer.kggml.remote` | Pure KMP (Ktor client) | yes | `KggmlClient`, transport (SSE, WebSocket, multipart), API-key / bearer / attestation credentials, retry and circuit breaker, `ConnectivityMonitor` (Android / Apple / JVM), `ModelCatalog`, `RoutingPolicy`, opt-in grants and the router. Depends on `:kggml-core-api`, `:kggml-remote-protocol`, `:kggml-model-manager`. |
| `:kggml-whisper-remote` | `com.donfuldauer.kggml.whisper.remote` | Pure KMP | yes | `RemoteWhisperEngine`, `HybridWhisperEngine`, `KggmlClient.whisper(...)`. Depends on `:kggml-whisper-api` + `:kggml-remote`, never on `:kggml-whisper`. |
| `:kggml-llama-remote` | `com.donfuldauer.kggml.llama.remote` | Pure KMP | yes | `RemoteLlamaEngine`, `HybridLlamaEngine`, `KggmlClient.llama(...)`. Depends on `:kggml-llama-api` + `:kggml-remote`. |
| `:kggml-diffusion-remote` | `com.donfuldauer.kggml.diffusion.remote` | Pure KMP | yes | `RemoteDiffusionEngine`, `HybridDiffusionEngine`, `KggmlClient.diffusion(...)`. Depends on `:kggml-diffusion-api` + `:kggml-remote`. |
| `:kggml-remote-attestation` | `com.donfuldauer.kggml.remote.attestation` | KMP (Android + Apple) | yes | Optional `AttestationProvider`s: Play Integrity (standard requests) on Android, App Attest on iOS. Apps using Firebase App Check plug its token in instead and do not need this module. |
| `:kggml-runtime-cuda` | `com.donfuldauer.kggml.runtime.cuda` | KMP (JVM desktop native) | **no** (server image only, decision 6) | ggml's CUDA backend as a `GGML_BACKEND_DL` add-on linking `:kggml-runtime`'s `libggml-base` (Linux x86_64), like `:kggml-runtime-vulkan`. Adds `ComputeBackend.GPU_CUDA`. |
| `:kggml-server` | `com.donfuldauer.kggml.server` | JVM application (Ktor server) | image only | HTTP server, engine pools and batch engines, model store, auth and attestation, metrics, lifecycle. Shipped as an OCI image, not as a Maven artifact. |
| `:samples:remote-only-minimal` | `com.donfuldauer.kggml.samples.remote` | Android + iOS + JVM desktop | — | Depends only on `kggml-bom` + `kggml-llama-remote`; its audit proves a remote-only app contains no native library and no `ggml` / `llama` symbol. |
| `deploy/` | — | config | — | One directory per target plus `terraform/` modules (section 9). |

**How a hybrid engine gets its local side without depending on the native module:** each `-api` module declares a
factory interface, and the native module provides the implementation. The app passes it in, so the dependency on
native code is the app's choice:

```kotlin
// :kggml-llama-api
public fun interface LlamaEngineFactory {
    public suspend fun create(
        modelPath: String,
        backendConfig: BackendConfig,
        contextConfig: LlamaContextConfig,
        options: LlamaEngineOptions,
    ): LlamaInference
}

// :kggml-llama (native) — a stateless factory, not an engine singleton (rule 3 is about engines)
public val LlamaEngine.Companion.factory: LlamaEngineFactory

// App: hybrid (local + remote)                         // App: remote only (no kggml-llama dependency)
kggml.llama("qwen", local = LlamaEngine.factory)         kggml.llama("qwen")
```

Binary modularity (rule 1) holds: a whisper-only app adds `kggml-whisper-remote` and never pulls llama or diffusion
code. `:samples:whisper-only-minimal` does not depend on any remote module, and its audit is unchanged (it now also
contains `kggml-whisper-api`, which is whisper-only by construction).

Every new module goes into the `CLAUDE.md` / `AGENTS.md` module table, the `:architecture-tests` root-package
table, `kggml-bom` (published ones), release staging and the API dump checks (`api/` + `*.symbols` for the CUDA
add-on). The architecture tests gain one rule: no `-api` or `-remote` module depends on a native module.

## 4. Shared API surface: engine interfaces

Today app code depends on the concrete `final` classes. To let a remote or hybrid implementation stand in, each
engine's `-api` module holds an interface with its **whole inference surface**, and the existing class implements
it.
Existing callers keep compiling (source-compatible). It is not fully binary-compatible on the JVM: default arguments
move from the class to the interface (Kotlin does not let an override declare them), so the synthetic
`LlamaEngine.generate$default`-style bridges disappear from the ABI dump, and code compiled against an earlier release
that relied on a default must be recompiled. That is allowed before 1.0 in a minor release (rule 7); each split PR
adds an `### Upgrading` changelog fragment for the removed dump lines, which `scripts/ci/release_notes.py check`
requires anyway.

```kotlin
// :kggml-llama-api, commonMain
public interface LlamaInference : InferenceEngine {
    public val contextLength: Int
    public val modelInfo: LlamaModelInfo
    @ExperimentalKggmlApi public val supportsVision: Boolean
    public val isGenerating: Boolean
    public val sessionTokenCount: Int

    public fun generate(prompt: String, options: GenerationOptions = GenerationOptions.DEFAULT): Flow<TokenEvent>
    @ExperimentalKggmlApi public fun generate(prompt: String, images: List<LlamaImage>, options: GenerationOptions = GenerationOptions.DEFAULT): Flow<TokenEvent>
    public suspend fun generateText(prompt: String, options: GenerationOptions = GenerationOptions.DEFAULT): GenerationResult
    @ExperimentalKggmlApi public suspend fun generateText(prompt: String, images: List<LlamaImage>, options: GenerationOptions = GenerationOptions.DEFAULT): GenerationResult
    public suspend fun embed(text: String, normalize: Boolean = true): FloatArray
    public suspend fun tokenize(text: String, addSpecial: Boolean = false, parseSpecial: Boolean = false): IntArray
    public suspend fun detokenize(tokens: IntArray, renderSpecial: Boolean = false): String
    @ExperimentalKggmlApi public suspend fun saveSession(): ByteArray
    @ExperimentalKggmlApi public suspend fun restoreSession(session: ByteArray)
    public suspend fun clearSession()
    @IgnorableReturnValue public fun abortActiveGeneration(): Boolean

    // Experimental on the engine today (vision, sessions, #289 chat, #347 scoring), so on the interface too (rule 7).
    @ExperimentalKggmlApi public val chatTemplate: String?
    @ExperimentalKggmlApi public fun chat(messages: List<ChatMessage>, options: GenerationOptions = GenerationOptions.DEFAULT, chatOptions: ChatOptions = ChatOptions.DEFAULT): Flow<TokenEvent>
    @ExperimentalKggmlApi public suspend fun chatText(messages: List<ChatMessage>, options: GenerationOptions = GenerationOptions.DEFAULT, chatOptions: ChatOptions = ChatOptions.DEFAULT): GenerationResult
    @ExperimentalKggmlApi public suspend fun formatChat(messages: List<ChatMessage>, chatOptions: ChatOptions = ChatOptions.DEFAULT, addGenerationPrompt: Boolean = true): String
    @ExperimentalKggmlApi public suspend fun score(tokens: IntArray, firstScored: Int = 1, topK: Int = 0, queries: List<IntArray> = emptyList()): TokenScores

    // Failover support (section 4.2), implemented by every LlamaInference, hidden from the public ABI.
    @InternalKggmlApi public suspend fun prefill(tokens: IntArray)
    @InternalKggmlApi public fun generate(prompt: String, images: List<LlamaImage>, options: GenerationOptions, continuation: IntArray): Flow<TokenEvent>
    @InternalKggmlApi public fun chat(messages: List<ChatMessage>, options: GenerationOptions, chatOptions: ChatOptions, continuation: IntArray): Flow<TokenEvent>
}

public class LlamaEngine /* unchanged */ : LlamaInference { /* modelPath, options, usesGpu stay class-only */ }
// LlamaEngine.builtinChatTemplates() stays on the companion; a remote engine reads the server's list (section 5.3).
```

```kotlin
// :kggml-whisper-api, commonMain
public interface WhisperInference : InferenceEngine {
    public val isTranscribing: Boolean
    public suspend fun transcribe(samples: FloatArray, sampleRate: Int = SAMPLE_RATE, channels: Int = 1, options: TranscriptionOptions = TranscriptionOptions.DEFAULT): TranscriptionResult
    public suspend fun transcribe(samples: ShortArray, sampleRate: Int = SAMPLE_RATE, channels: Int = 1, options: TranscriptionOptions = TranscriptionOptions.DEFAULT): TranscriptionResult
    public fun transcribeStream(audioFlow: Flow<FloatArray>, sampleRate: Int = SAMPLE_RATE, channels: Int = 1, options: StreamingOptions = StreamingOptions.DEFAULT): Flow<TranscriptionEvent>
    public fun transcribeStreamPcm16(audioFlow: Flow<ShortArray>, sampleRate: Int = SAMPLE_RATE, channels: Int = 1, options: StreamingOptions = StreamingOptions.DEFAULT): Flow<TranscriptionEvent>
    @IgnorableReturnValue public fun abortActiveTranscription(): Boolean
}

// :kggml-diffusion-api, commonMain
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

Every implementation also honours the full `InferenceEngine` contract as of 0.3.0: `closeAndAwait()` (remote: cancels
the streams and waits for them to end; hybrid: also awaits the local engine's native release),
`activeBackend`, `activeDeviceName` and `backendFallbackReason` (remote: what the server reported for the last call,
e.g. `GPU_CUDA` / `"NVIDIA L4"`; hybrid: those of the side that ran the last call), and `EngineLifecycleContract` from
`:kggml-test-support`.

**API stability (rule 7).** The three interfaces and factories only formalize the engines' existing stable surface,
so they are stable, and the split PRs say so in their description; members that are experimental on the engines stay
experimental on the interfaces (`ExperimentalApiTest` requires it). Everything new in this plan (the remote and
hybrid engines, `KggmlClient`, `RoutingPolicy` and the routing types, the attestation providers, the protocol DTOs, the
new exceptions and `ComputeBackend.GPU_CUDA`) is `@ExperimentalKggmlApi` until it has shipped in a release and been
used against real deployments.

### 4.1 Additions to `:kggml-core-api`

- `ComputeBackend.GPU_CUDA` (accelerated, fallback `CPU_ONLY`, after `GPU_VULKAN` in `AUTO_PREFERENCE_ORDER` on
  desktop).
- Two `InferenceException` subclasses (they must live in `core`; the architecture tests enforce it) and matching
  `NativeErrorCode` entries:
  - `RemoteUnavailableException(reason: RemoteFailure, retryAfterMs: Long?)`: network down, timeout, TLS failure,
    `429`, `5xx`, server draining. Retryable. The hybrid engine catches it and fails over; an app only sees it when
    no placement can serve the call.
  - `RemoteRejectedException(reason: RemoteRejection)`: `401` / `403` (`AUTH`, `ATTESTATION`), unknown model, model
    SHA-256 mismatch, protocol major mismatch, request too large for the server, remote use without the model's
    opt-in (`NOT_OPTED_IN`, raised by the client before any request), or a call the server cannot serve
    (`UNSUPPORTED`: a feature it does not list, a custom chat template it refuses, section 4.3). Not retryable against
    the same server; the router marks remote ineligible for that model (for `UNSUPPORTED`, only for that kind of
    call).
- `ExecutionLocation { LOCAL, REMOTE }`. It is exposed only by the hybrid engines (`HybridEngine.location:
  StateFlow<ExecutionLocation?>`) for apps that want a "running in the cloud" badge. Nothing else in the API
  depends on it.
- Device profiles (`BackendConfig.useDeviceProfile`) stay a local concern: a hybrid engine passes the app's
  `BackendConfig` to its local factory unchanged, and the remote side never sends it (the server has its own
  configuration, section 6.2).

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
  grammar. `chat(..., continuation)` does the same after rendering the conversation: both sides hold the same GGUF
  (SHA-256 checked), so `ChatTemplate.Model` and the builtin templates render the same prompt on each side.

### 4.3 Keeping local and remote in step

The engines keep gaining API (0.3.0 added chat, token scoring and chat templates; samplers, LoRA, word timestamps and
more are open issues, [section 13](#13-open-issues-that-touch-this-plan)). The goal "the app does not know" only
holds if remote and hybrid keep up, so drift is made a build failure rather than a review item:

- **Interface parity test** (`:architecture-tests`, `InferenceParityTest`): every public member of `LlamaEngine`,
  `WhisperEngine` and `DiffusionEngine` is declared by its `*Inference` interface, unless it is on a short allowlist of
  class-only members (`modelPath`, `options`, `usesGpu`, companion helpers). A new engine member therefore lands on the
  interface in the same PR, and the remote and hybrid engines stop compiling until they implement it.
- **Protocol coverage test** (`:kggml-remote-protocol` `commonTest`): every option class the interfaces take
  (`GenerationOptions`, `ChatOptions`, `TranscriptionOptions`, `StreamingOptions`, `DiffusionGenerationParams`, ...)
  round-trips through its DTO with every property set to a non-default value, so a new option cannot be silently
  dropped on the wire.
- **When the server cannot serve a call yet** (a new option whose server side lands later, or a server one release
  behind): the client checks the call against `/v1/info` `features` before sending it. The hybrid engine routes such a
  call to local; a remote engine raises `RemoteRejectedException(UNSUPPORTED)`. A member that is local-only for a
  while gets a line in `docs/KNOWN_LIMITATIONS.md` and a tracking issue, never a silent no-op.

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
| `GET /v1/attest/challenge` | A fresh, signed, expiring nonce (stateless HMAC) for native attestation. | `{"challenge": "...", "expiresAt": ...}` |
| `POST /v1/attest` | Exchange a Play Integrity or App Attest result bound to a challenge for a short-lived Kggml attestation token. | `{"token": "...", "expiresAt": ...}` |

```json
// GET /v1/info
{
  "protocol": { "major": 1, "minor": 0 },
  "server": { "version": "0.9.0", "gitSha": "c9da3e6" },
  "pins": { "ggml": "bb877c0c51f3", "whisperCpp": "197887742188", "llamaCpp": "7b74cb92d673", "stableDiffusionCpp": "3b4d26f3d92c" },
  "backend": "GPU_CUDA",
  "devices": [ { "name": "NVIDIA L4", "memoryBytes": 23034658816 } ],
  "features": ["llama.continuation", "llama.prefill", "llama.chat", "llama.chat.jinja", "llama.score", "whisper.websocket", "diffusion.sse"],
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
| `POST /v1/llama/{model}/chat`, `Accept: text/event-stream` / `application/json` | `chat(...)` / `chatText(...)` | `ChatRequest`: `messages` (role, content, image part references), `options`, `chatOptions` (template: `{"model":{}}`, `{"builtin":"chatml"}` or `{"jinja":"..."}`; `enableThinking`, `templateVariablesJson`), `session`, `continuation` (JSON, or multipart with image parts) | as `generate` |
| `POST /v1/llama/{model}/format-chat` | `formatChat` | `{"messages","chatOptions","addGenerationPrompt"}` | `{"prompt": "..."}` |
| `POST /v1/llama/{model}/score` | `score` | `{"tokens","firstScored","topK","queries"}` | `TokenScores` as arrays (`tokenLogProbabilities`, per-row top-*k* ids and log-probabilities, query results); raw `f32` with `Accept: application/x-kggml-f32` |
| `GET /v1/llama/chat-templates` | `LlamaEngine.builtinChatTemplates()` | — | `{"templates": ["chatml", ...]}` |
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
- Chat templates are rendered **on the server** with the model's own template, exactly as the local engine renders
  them, so a client never needs the template text. `chatTemplate` is part of the model descriptor of `/v1/models`.
  A custom `ChatTemplate.Jinja` runs untrusted template code on the server: it is size-limited, runs under the same
  execution budget as on the device (#335), and is accepted only with `KGGML_ALLOW_CUSTOM_CHAT_TEMPLATES=1` (feature
  `llama.chat.jinja`); otherwise the hybrid engine renders it locally and the remote engine raises
  `RemoteRejectedException(UNSUPPORTED)`.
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
  API change, like the Kotlin ABI dumps: an incompatible change gets an `### Upgrading` changelog fragment and a
  protocol major bump.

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
| `KGGML_BIND` | `0.0.0.0` in images, `127.0.0.1` in standalone distributions | Listen address. A standalone server is not reachable from other machines until this is set. |
| `KGGML_TLS_CERT_FILE`, `KGGML_TLS_KEY_FILE` | — | Serve HTTPS directly (PEM). Needed by standalone servers reached over a network; on the cloud targets the platform terminates TLS and these stay unset. |
| `KGGML_CONFIG` | — | Path to a JSON config file (Kubernetes ConfigMap, mounted secret) for multi-model setups. |
| `KGGML_MODELS` | — | Short form: `id=kind:uri#sha256[;...]`, e.g. `qwen3b=llama:file:///models/qwen.gguf#9f1c…`. |
| `KGGML_MODEL_CACHE` | `/models-cache` | Where downloaded models are stored and verified. |
| `KGGML_BACKEND` | `AUTO` | `ComputeBackend` for every engine (`GPU_CUDA`, `CPU_ONLY`, ...). |
| `KGGML_GPU_LAYERS`, `KGGML_CPU_THREADS`, `KGGML_FLASH_ATTENTION` | engine defaults | `BackendConfig` fields. |
| `KGGML_USE_DEVICE_PROFILE` | `1` | `BackendConfig.useDeviceProfile`: fill the settings left on automatic from `:kggml-runtime`'s measured device profiles. Cloud GPUs get profiles from the same benchmark harness (`GPU_CUDA` sweep); explicit settings always win. |
| `KGGML_ALLOW_CUSTOM_CHAT_TEMPLATES` | `0` | Accept `ChatTemplate.Jinja` from callers (section 5.3). Model and builtin templates are always accepted. |
| `KGGML_LLAMA_CONTEXT`, `KGGML_LLAMA_SLOTS` | `8192`, `2` | `LlamaContextConfig.contextLength`, engines (later: batch slots) per model. |
| `KGGML_WHISPER_INSTANCES`, `KGGML_DIFFUSION_INSTANCES` | `2`, `1` | Engines per model. |
| `KGGML_MAX_QUEUE`, `KGGML_QUEUE_TIMEOUT_MS` | `64`, `30000` | Admission control: queue beyond this answers `429`. |
| `KGGML_AUTH` | `apikey` | Comma list of accepted caller credentials: `apikey`, `jwt`; `none` for local development only, refused unless `KGGML_ALLOW_INSECURE=1`. |
| `KGGML_API_KEYS_FILE` / `KGGML_JWKS_URL`, `KGGML_JWT_ISSUER`, `KGGML_JWT_AUDIENCE` | — | Credentials source (a mounted secret, never an image layer). |
| `KGGML_ATTESTATION` | `off` | `off`, `optional` (verified when present) or `required`, plus the accepted kinds: `jwt` (Firebase App Check or any JWT-issuing attestation broker), `play-integrity`, `app-attest`. |
| `KGGML_ATTESTATION_JWKS_URL`, `..._ISSUER`, `..._AUDIENCE` | — | Verifier for JWT attestation tokens. |
| `KGGML_PLAY_INTEGRITY_PACKAGES`, `KGGML_APP_ATTEST_APP_IDS` | — | Allowed Android package names / Apple `TEAMID.bundle.id`s for native attestation. |
| `KGGML_ATTESTATION_SIGNING_KEY_FILE` | — | Key that signs challenges and the server's own short-lived attestation tokens. |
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
- **Shared weights + continuous batching (part of this plan, decision 4):** a `LlamaBatchEngine` (native, in `:kggml-llama`): one
  `llama_model`, one context with `n_seq_max = slots`, and a scheduler on one dedicated dispatcher that batches the
  next token of every active sequence into a single `llama_decode` (continuous batching, as in upstream
  `llama-server`), with per-slot prefix caching. Whisper gets the equivalent through one shared `whisper_context`
  and a `whisper_state` per request. Both are `@InternalKggmlApi` types used by the server; the public engines are
  unchanged. Simple pools ship first and stay the configuration for diffusion; llama and whisper move to the batch
  engines once they land.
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

| Image | Platforms | Base | Backends |
| --- | --- | --- | --- |
| `kggml-server:<VERSION_NAME>-cpu` | `linux/amd64`, `linux/arm64` (one multi-arch manifest) | JRE 21 | CPU (+ Vulkan add-on, unused without a GPU driver) |
| `kggml-server:<VERSION_NAME>-cuda12` | `linux/amd64` | `nvidia/cuda:12.4.1-runtime-ubuntu22.04` + JRE 21 | CUDA, CPU fallback |

`docker/Dockerfile.cpu`:

1. **Build stage** from the glibc-baseline build image (`scripts/ci/linux-baseline/Dockerfile`: Ubuntu 22.04,
   GCC 12, the `aarch64` cross-compiler), pinned to `linux/amd64`: builds the native libraries exactly as the JVM jars
   get them (`KGGML_WERROR=1`, hardening on, `audit-glibc-baseline.sh`), natively for `amd64` and with the baseline
   image's cross-compiler for `arm64`, so no part of the build runs under emulation and the server needs at most
   glibc 2.35, like the SDK; then `:kggml-server:installDist` (architecture-independent JVM code).
2. **Runtime stage** per target platform: JRE 21 on Ubuntu 22.04 or newer (glibc ≥ 2.35), non-root user, no build
   tools; it only copies files, so building the `arm64` image on an `x86_64` machine needs no emulator. Entrypoint
   `kggml-server`.

The `arm64` image runs at full speed on Apple Silicon inside Docker Desktop (CPU only), on ARM cloud CPUs (AWS
Graviton, Google Axion, Azure Cobalt) and on ARM Linux machines.

`docker/Dockerfile.cuda`: build stage `nvidia/cuda:12.4.1-devel-ubuntu22.04` + JDK 21 with the CUDA add-on built for
`CMAKE_CUDA_ARCHITECTURES=75;80;86;89;90` (T4, A100, A10, L4, H100); runtime stage as above on the CUDA runtime image.
CUDA 12.4 keeps the image compatible with the drivers on every target listed. `amd64` only: ARM64 NVIDIA servers
are rare and can be added later as a second platform of the same tag.

Both images are published to `ghcr.io/donfuldauer/kggml-server` by `release.yml` next to the Maven artifacts (same
version, same commit), scanned and with an SBOM; `NOTICE` gains the CUDA runtime redistribution note.

Where the images run:

| Host | `-cpu` | `-cuda12` |
| --- | --- | --- |
| Linux x86_64 | native | native, with an NVIDIA GPU and the NVIDIA Container Toolkit |
| Linux ARM64 | native (`arm64` image) | — |
| Windows (Docker Desktop, WSL 2) | in the WSL 2 VM | with an NVIDIA GPU (WSL 2 GPU passthrough) |
| macOS (Docker Desktop) | in Docker's Linux VM (`arm64` image on Apple Silicon); no Metal | — |
| Every cloud target of section 9 | yes | yes |

Native Windows containers are not planned: GPU inference in them is rare and their GPU support is limited.

### 6.7 Standalone server distributions

The server is a JVM application on the same desktop native libraries the SDK already ships, so it also runs
without a container, which is the only way to serve from a Mac's GPU (Metal) or to run it as an ordinary program on
a workstation or home server.

| Download | Contents | Backends (`AUTO`) |
| --- | --- | --- |
| `kggml-server-<VERSION_NAME>.zip` | `installDist` output: launch scripts for every OS, the server jars with the desktop natives of every platform | needs a Java 21 runtime on the machine |
| `kggml-server-<VERSION_NAME>-macos-aarch64.tar.gz` | the same with a `jlink`ed Java runtime | Metal, CPU |
| `kggml-server-<VERSION_NAME>-windows-x86_64.zip` | the same with a `jlink`ed Java runtime and the Vulkan add-on | Vulkan, CPU |
| `kggml-server-<VERSION_NAME>-linux-x86_64.tar.gz`, `-linux-aarch64.tar.gz` | the same with a `jlink`ed Java runtime and the Vulkan add-on | Vulkan, CPU |

- The Linux archives use the glibc-baseline natives the SDK jars ship (glibc ≥ 2.35); macOS and Windows use the
  desktop natives of the release build.
- Configuration is identical to the images (section 6.2), except that a standalone server listens on `127.0.0.1`
  until `KGGML_BIND` says otherwise, and serves HTTPS itself when `KGGML_TLS_CERT_FILE` / `KGGML_TLS_KEY_FILE` are
  set (clients refuse plain HTTP except to loopback in debug builds).
- CUDA is not part of the distributions (the add-on is server-image only, decision 6); Linux NVIDIA machines use the
  `-cuda12` image.
- The server guide documents running it as a service: a `launchd` property list (macOS), a Windows service, a
  `systemd` unit (Linux).
- The first version is unsigned. The macOS download is not notarized, so the guide explains the Gatekeeper prompt;
  signing and notarization follow once a Developer ID certificate is available to the release workflow.
- Each archive is smoke-tested in CI on its own OS (start, `/readyz`, one call per modality on CPU) and attached to
  the GitHub release with checksums and an SBOM.

## 7. Client: seamless local ↔ remote

### 7.1 One-time setup

```kotlin
// Created once by the app (e.g. in its DI graph) — an instance, not a global (rule 3).
val kggml = KggmlClient(
    remote = RemoteConfig(
        endpoint = "https://inference.example.com",
        auth = BearerAuth { tokenStore.freshToken() },          // or ApiKeyAuth(key) for development / internal apps
        attestation = PlayIntegrityAttestation(androidContext, cloudProjectNumber),  // optional; App Attest on iOS,
    ),                                                        // or AttestationProvider { appCheck.token() }
    connectivity = ConnectivityMonitor(androidContext),       // ConnectivityMonitor() on iOS / macOS / JVM
    catalog = ModelCatalog(
        ModelSpec.llama(
            id = "qwen2.5-3b-instruct-q4km",
            model = ModelFile(url = "https://huggingface.co/.../qwen2.5-3b-instruct-q4_k_m.gguf", sha256 = "9f1c…"),
        ),
        ModelSpec.whisper(id = "whisper-base-q5", model = ModelFile(url = "...", sha256 = "…")),
    ),
    policy = RoutingPolicy(
        placement = Placement.PREFER_REMOTE,                  // the default; per-model overrides in ModelSpec
        remoteOnMetered = true,
        provisionLocalModels = LocalProvisioning.MANUAL,      // the default: the app decides when to download
    ),
    optIns = OptInStore.inMemory(),                           // the app persists consent; the SDK shows no UI
    modelDirectory = appModelDir,
)

// Everywhere else, the app only sees the interfaces:
val llama: LlamaInference = kggml.llama("qwen2.5-3b-instruct-q4km", BackendConfig.DEFAULT, local = LlamaEngine.factory)
val whisper: WhisperInference = kggml.whisper("whisper-base-q5", local = WhisperEngine.factory)

llama.generate(prompt).collect { event -> /* identical to the local engine */ }
```

`kggml.llama(...)` returns a `HybridLlamaEngine`; with no `local` factory it returns a `RemoteLlamaEngine`, and with
`LOCAL_ONLY` a plain `LlamaEngine`. Its lifecycle is the normal `InferenceEngine` one: `close()` closes whatever local
engine it created and cancels remote streams. Factories that take a model path stay as they are for apps that never
go remote.

### 7.2 Model catalog

A `ModelSpec` names a model **once** for both sides: id, kind, files (role, URL, SHA-256, size), and per-kind
settings (`LlamaContextConfig`, projector file, diffusion component files). The router uses it to decide:

- **Local ready:** every file is in `modelDirectory` and verified (`model-manager` `ModelCache` / `Sha256`), and the
  `PeakRamEstimate` fits the device's memory budget.
- **Remote eligible:** the server's `/v1/models` lists the id with matching SHA-256 values and `status: READY`.
- **Provisioning:** `LocalProvisioning.MANUAL` (default) downloads only when the app calls
  `kggml.models.download(id)` or grants a local opt-in; `ON_UNMETERED` and `ALWAYS` download missing models in the
  background (resumable, verified) while calls go remote. Downloads pause on metered networks (except `ALWAYS`) and
  under `MemoryPressureLevel.CRITICAL`. `MANUAL` is the default because `PREFER_REMOTE` should not silently use
  gigabytes of the user's storage.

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

| Placement | Before opt-in | After opt-in |
| --- | --- | --- |
| `PREFER_REMOTE` (**default**) | remote if online, healthy and allowed on this network; else local if `READY` (offline fallback) | — |
| `PREFER_LOCAL` | local if `READY`, not `CRITICAL` memory pressure and not backgrounded on Metal; else remote if online, healthy and allowed on this network; else wait for a running download if `waitForLocal`; else fail | — |
| `LOCAL_UNTIL_REMOTE_OPT_IN` | local only; no request leaves the device | behaves as `PREFER_LOCAL` |
| `REMOTE_UNTIL_LOCAL_OPT_IN` | remote only; no model is downloaded | the model is provisioned, then behaves as `PREFER_REMOTE` (local becomes the offline fallback) |
| `LOCAL_ONLY` | local, else the local error; never changes (also the per-call privacy override) | — |
| `REMOTE_ONLY` | remote, else `RemoteUnavailableException` / `RemoteRejectedException`; never changes | — |

Opt-ins are per model and revocable: `kggml.optIns.grant(modelId, ExecutionLocation.REMOTE)` / `revoke(...)`, with
`optIns.state(modelId): StateFlow<OptInState>` for the app's UI. The app supplies the `OptInStore` that persists them
(an in-memory store is provided for tests). What each gated placement becomes after its opt-in is configurable
(`RoutingPolicy.afterOptIn`); the table shows the defaults. Revoking a remote opt-in cancels running remote calls of
that model; revoking a local opt-in closes the local engine and, with `deleteOnRevoke`, deletes the model files.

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
| Llama `chat` | as `generate` | as `generate`, with `chat(..., continuation)`: the conversation is rendered again on the other side, to the same prompt (section 4.2) |
| Llama `embed` / `tokenize` / `detokenize` / `generateText` / `chatText` / `formatChat` / `score` | retry on the other side | not applicable (unary) |
| Whisper `transcribe` | retry on the other side | not applicable (unary) |
| Whisper stream | reconnect or switch | the hybrid engine keeps audio since the last committed segment (bounded by `StreamingOptions.bufferMs`, at most `MAX_BUFFER_MS`) and replays it to the other side with `resume.nextSegmentIndex` / `audioOffsetMs`. Committed segments are never re-emitted; a partial hypothesis may repeat. |
| Diffusion | retry on the other side | restart on the other side with the same resolved seed; `Progress.step` starts over (documented). |

What fails over: `RemoteUnavailableException`, and locally `OutOfMemoryException` and `BackendUnavailableException`
(e.g. a GPU that fails warm-up). What never fails over: `InvalidInputException`, `InferenceCancelledException`, and
`RemoteRejectedException(AUTH)` after the token refresh.

Cancellation is uniform: cancelling the collector cancels whichever side is running (closing the HTTP stream there),
and `abortActiveGeneration()` / `abortActiveTranscription()` do the same.

### 7.5 What stays different (and is documented)

- `activeBackend`, `activeDeviceName` and `backendFallbackReason` report the side that ran the last call
  (`GPU_CUDA` / `"NVIDIA L4"` when remote). `backendConfig` is the local configuration the app asked for.
- Outputs are not bit-identical across backends; seeded runs are reproducible per side.
- Remote calls send prompts, audio and images off the device. Apps decide with `Placement` (and can pass
  `LOCAL_ONLY` for sensitive calls via a per-call override, `withPlacement(Placement.LOCAL_ONLY) { ... }`, which uses
  a coroutine context element so no signature changes).
- Latency: remote adds network round-trips and queueing. The router can prefer local for short calls using the
  `callHint` and the `DEGRADED` latency estimate.

## 8. Cross-cutting concerns

### 8.1 Security

Three independent layers (decision 5); a deployment turns on the ones it needs.

1. **Transport:** TLS only, terminated by the platform on the cloud targets or by the server itself in a
   standalone distribution (section 6.7). The client refuses `http://` except to loopback in debug builds.
2. **Caller identity:** `ApiKeyAuth` (hashed static keys from a mounted secret; for development, internal apps and
   server-to-server use, because a key shipped inside an app can be extracted) or `BearerAuth` with a `suspend`
   token provider (refreshed on `401`) verified as a JWT (JWKS, issuer, audience, expiry) from the app's identity
   provider. Per-key / per-subject rate limits, `maxTokens` caps and request size limits.
3. **Device attestation** (`Kggml-Attestation` header), proving the call comes from the genuine app on a genuine
   device:
   - **JWT attestation**: a Firebase App Check token (or any broker that issues JWTs), verified against its JWKS.
     Stateless, the recommended path.
   - **Native**: the client asks `GET /v1/attest/challenge`, gets a Play Integrity (standard request, challenge as
     `requestHash`) or App Attest result bound to it, and exchanges it at `POST /v1/attest` for a short-lived
     server-signed attestation token. The server verifies Play Integrity verdicts through Google's Play Integrity
     API and App Attest objects against Apple's root certificate. The challenge is HMAC-signed and expiring, and the
     token is self-contained, so no server state is needed and any instance can verify it.

   `KGGML_ATTESTATION=optional` verifies tokens when present (rollout); `required` rejects calls without one
   (`401`, code `REMOTE_REJECTED`, reason `ATTESTATION`).

Session files restored from remote clients are size-checked and CRC-checked by `SessionCodec` before native parsing
(as today).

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

**Self-hosted machines** use the `-cpu` image (any OS with Docker), the `-cuda12` image (Linux or Windows with an
NVIDIA GPU) or a standalone distribution (section 6.7; the only way to use a Mac's GPU).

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
| Remote-only audit | `:samples:remote-only-minimal` (Android APK, iOS framework, desktop jar) contains no `.so` / `.dylib` / `.dll`, no `ggml` / `llama` symbol, and only the expected modules | `scripts/ci/audit-remote-only.sh` (CI + `ci-local.sh`) |
| Attestation | JWT attestation with a local JWKS; native verifiers against recorded Play Integrity / App Attest fixtures; challenge expiry and replay | `:kggml-server` `jvmTest` |
| Parity | every public engine member is on its interface (allowlist for class-only members); every option property survives the DTO round trip | `:architecture-tests` (`InferenceParityTest`), `:kggml-remote-protocol` `commonTest` |
| Native | `LlamaEngine.prefill` and continuation (generate and chat) in the shared native contract (`jvmTest`, iOS simulator, `macosArm64Test`, Android); later `LlamaBatchEngine` (new native batch-decode entry point) CTest under ASan / TSan (full-matrix `sanitizers` job) | `:kggml-llama` |
| Image | PR fast tier: build the `amd64` `-cpu` image and run the smoke subset of the contract suite against it. Full matrix (nightly, `ci:full`, release PRs): also the `arm64` image, started on a GitHub-hosted ARM64 runner, and a build (not run) of `Dockerfile.cuda` | `ci.yml` Linux jobs + `scripts/ci/server-image.sh` (also a `ci-local.sh` step; `arm64` under QEMU when installed) |
| Distributions | build each standalone archive and run the same smoke subset on its own OS | `ci.yml` Linux, macOS and Windows jobs + `scripts/ci/server-dist-smoke.sh` |
| Deploy files | `helm lint` + `helm template` + kubeconform, `terraform validate`, `az bicep build`, YAML schema for Cloud Run, Ruff + mypy for the Modal / RunPod Python | `scripts/ci/verify-deploy.sh` (CI + `ci-local.sh` step) |
| Benchmarks | `:benchmarks` scenarios for the remote engines against an in-process CPU server (overhead of the protocol: TTFT and tokens/s, remote vs local on the same model), in the nightly history and `benchmark.py compare` | `benchmarks/` + `scripts/ci/benchmark.py` |
| Load | k6 scripts per modality against a real deployment (TTFT, tokens/s, p95, scaling behaviour) | manual; entries in `docs/MANUAL_VERIFICATION.md` |

`scripts/ci/classify_changes.py` gets new path classes (`kggml-*-api`, `kggml-*-remote`, `kggml-server`, `docker/`,
`deploy/`) so only the affected jobs run, and the CI tiers apply: what is slow or needs another architecture (the
`arm64` and CUDA images, the distributions on every OS) runs in the full matrix, and a PR that changes only those gets
the `ci:full` label before it merges. GPU runs on real hardware per target are manual-verification entries (one line
each), never merge blockers.

Each user-visible PR of the plan adds a `changelog.d/` fragment (`### New APIs` for the modules and endpoints,
`### Platforms & distribution` for the images and downloads, `### Upgrading` for the `-api` splits), and limitations
that ship (no CUDA in the standalone downloads, members not served remotely yet, diffusion restarts on failover) go
into `docs/KNOWN_LIMITATIONS.md` in the PR that introduces them.

## 11. Delivery plan

The project no longer has phases. The work is one body of issues, grouped by a `remote-inference` label, that the
owner files under a release milestone (`v<x.y.z>`) when it is scheduled; until then the issues carry no milestone,
and with an issue dependency graph (GitHub "blocked by" relations) they can be spread over several releases. Every
issue (title, labels, description, dependencies) is drafted in [REMOTE_INFERENCE_ISSUES.md](REMOTE_INFERENCE_ISSUES.md).
Stages:

| Stage | Content |
| --- | --- |
| A — Foundations | labels and CI path classes, `core-api` additions, the three `-api` splits with the interfaces, `prefill` / continuation, `SessionCodec` v2, the protocol module |
| B — Server | skeleton, model store, pools, llama / whisper / diffusion routes, WebSocket streaming, auth, attestation, observability, multi-arch CPU image, standalone distributions |
| C — Remote client | transport, test server fixture and equivalence contract, the three remote engines, remote-only sample and audit, attestation providers |
| D — Hybrid | connectivity, circuit breaker, catalog and provisioning, placements and opt-ins, the three hybrid engines, failover suite, showcase, docs |
| E — GPU and deployment | CUDA add-on, CUDA image and GHCR publishing, the six deployment targets, deploy checks, deployment guide |
| F — Throughput | llama continuous batching, shared whisper context, load tests |
| G — Optional | asynchronous jobs API, OpenAI-compatible adapter (low priority, not part of the completion criteria) |

A sensible split over releases, if the owner wants one: stages A–D (the API split, server, remote and hybrid clients
on CPU images and standalone downloads) in one release, stages E–F (CUDA, the cloud targets, throughput) in the next.
Stage A's `-api` splits change the ABI of the engine modules and are worth landing early in whichever release
comes first, independently of the rest.

## 12. Owner decisions

| # | Question | Decision | Consequences in this design |
| --- | --- | --- | --- |
| 1 | Interfaces or delegation inside the engines | **Interfaces** (`*Inference`) | Section 4. Source-compatible; the JVM `$default` bridges of the engine classes leave the ABI (allowed before 1.0, with an `### Upgrading` changelog entry). Stable interfaces over the stable engine surface; new remote API `@ExperimentalKggmlApi`. |
| 2 | Remote clients without native libraries | **Split now** into `-api` + native modules | Section 3: three `-api` modules, `-remote` modules depend only on them, hybrid engines take an `*EngineFactory`, `:samples:remote-only-minimal` audits it. Opens the way to a future browser (WASM) client. |
| 3 | Default placement | **`PREFER_REMOTE`**, with `PREFER_LOCAL`, `LOCAL_UNTIL_REMOTE_OPT_IN` and `REMOTE_UNTIL_LOCAL_OPT_IN` as options (plus the strict `LOCAL_ONLY` / `REMOTE_ONLY`) | Section 7.3: placement table and per-model opt-in grants; provisioning defaults to `MANUAL` so the default never downloads models unasked. |
| 4 | Server stack | **Kotlin/JVM (Ktor) on Kggml's engines, with continuous batching as part of this plan** | Section 6.3: `LlamaBatchEngine` and the shared whisper context are issues of this plan (stage F), not a later follow-up. |
| 5 | Authentication | **API keys, JWT and device attestation** | Section 8.1: three layers; attestation through JWT (Firebase App Check) or native Play Integrity / App Attest exchanged for a stateless server token; `:kggml-remote-attestation` client module. |
| 6 | CUDA add-on scope | **Server image only** | `:kggml-runtime-cuda` is a full module (audits, ABI checks) but unpublished; publishing for desktop apps can follow later without restructuring. |
| 7 | Image registry | **GHCR + pull-through mirrors per cloud** | Images published by `release.yml` to GHCR; the Terraform modules create an Artifact Registry remote repository, an ECR pull-through cache or an ACR cache rule. |

Defaults chosen while recording these decisions, to confirm or change when the issues are created:

- After the opt-in, `LOCAL_UNTIL_REMOTE_OPT_IN` behaves as `PREFER_LOCAL` and `REMOTE_UNTIL_LOCAL_OPT_IN` as
  `PREFER_REMOTE` (the side allowed from the start stays preferred). Configurable per policy.
- `LocalProvisioning.MANUAL` is the default.
- `KGGML_ATTESTATION=off` is the server default, so a first deployment works with API keys alone.
- The grouping label is `remote-inference`; the issues are created without a milestone.
- The `*Inference` interfaces and factories are stable; all other new API starts `@ExperimentalKggmlApi`.
- Custom Jinja chat templates are refused by the server unless `KGGML_ALLOW_CUSTOM_CHAT_TEMPLATES=1`.

## 13. Open issues that touch this plan

Issues already open against the engines change the protocol or the plan when they land. Each one that adds engine
API also adds it to the interface (section 4.3); the table records the remote side, so whichever lands second
carries it.

| Issue | Topic | Effect on this plan |
| --- | --- | --- |
| #298 | samplers and per-token log-probabilities | new `GenerationOptions` fields and `TokenEvent` data: DTO fields (protocol coverage test), served by the server and kept through continuation (the sampler state is replayed). |
| #300 | whisper decoding (beam search, best-of, fallback thresholds) | new `TranscriptionOptions` / `StreamingOptions` fields on the wire (protocol coverage test); whisper failover replays audio, so nothing else changes. |
| #299 | speculative decoding | server-side configuration (draft model per model id in `KGGML_CONFIG`), invisible on the wire; a natural fit for `LlamaBatchEngine`. |
| #290 | context shift | changes what `sessionTokenCount` and continuation mean for long chats: the continuation token list must follow the shift (both sides use the same policy). |
| #295 | quantized KV cache | `LlamaContextConfig` option: server configuration per model, and part of `SessionCodec`'s producer tag (a native blob is only reused with the same cache type). |
| #296 | LoRA adapters | adapters become catalog entries (`ModelSpec` file role `lora`, SHA-256 checked on both sides) and a request field naming the active adapters. |
| #294 | Hugging Face model resolution | `ModelStore` resolves the same pinned Hugging Face references the client catalog uses (through `:kggml-model-manager`), so a model is named once for both sides. |
| #297 | audio input for llama | a new media part type next to images on `generate` / `chat`. |
| #301 | whisper language detection | a unary endpoint (`/v1/whisper/{model}/detect-language`) and a `TranscriptionResult` field. |
| #303 | word timestamps | `WhisperSegment` fields on the wire; the WebSocket `segment` frame carries them. |
| #302 | Silero VAD | `VadConfig` option; for the HTTP-only streaming fallback the client runs the same VAD locally, so it must exist on every client target. |
| #287 | `kggml-audio` | the client's capture helpers feed `transcribeStream` unchanged; no protocol effect. |
| #291 / #292 | img2img, ESRGAN upscaling | image inputs on the diffusion endpoint (multipart, like llama images) and a new upscale endpoint. |
| #256 | plain-HTTP rejection | the client's transport rule (section 8.1, TLS except loopback in debug builds) follows the same policy as the model downloader. |
| #252 | threat model | the server, attestation and the remote client become new entries in the threat model. |
| #94 | `wasmJs` spike | the `-api` / `-remote` split is what a browser client would build on: remote-only, no native code. |
| #104 | 1.0 preparation | the stability split of section 4 (stable interfaces, experimental remote API) is an input to the 1.0 API review. |
