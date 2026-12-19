# kggml-transcribe native layer

`libkggml_transcribe` (#402): the pinned [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) (MIT,
`NOTICE`) speech-to-text runtime with its `moonshine_streaming` model family, plus the Kggml C ABI in
[`include/kggml_transcribe.h`](include/kggml_transcribe.h), linked against `:kggml-runtime`'s ggml (dynamically on the
desktop; on Apple the prelinked static `libkggml_transcribe.a` leaves ggml unresolved for the Kotlin/Native final link,
issue #285), and the `libkggml_transcribe_jni` bridge ([`jni/`](jni)) the Android and JVM desktop `TranscribeEngine` call.
It is the native layer of the `:kggml-transcribe` module ([`../README.md`](../README.md)).

## Sources

The build compiles transcribe.cpp's shared runtime (`transcribe-asr`, the loader, mel / fbank front ends, tokenizer,
prompting, VAD and backend helpers), `src/conformer/conformer.cpp` (layers `moonshine_streaming` reuses) and the
`src/arch/<family>/` sources of the families in the cache variable `KGGML_TRANSCRIBE_FAMILIES` (default
`moonshine_streaming`). Upstream's own ggml, miniz and every other family are never compiled.

`moonshine_streaming` stays in this library instead of an add-on (#450 rules, `docs/MODULES.md`): without a family the
engine transcribes nothing, and the family is about 115 KB of the ~670 KB stripped library (x86_64), the rest being the
shared runtime every family needs. Further families would ship as add-ons.

The patched copies of `src/transcribe.cpp` and `src/transcribe-arch.cpp`
([`cmake/kggml-transcribe-patch.cmake`](cmake/kggml-transcribe-patch.cmake), tested by CTest
`TranscribePatch.PinnedSourcesAndRefusals`):

- no process-wide ggml backend registry filter and no `ggml_log_set()`: `:kggml-runtime` owns ggml's registry and log
  callback; transcribe.cpp's own log is forwarded to the runtime's (`WARN` and `ERROR`);
- no legacy Silero `.bin` loader (`TRANSCRIBE_ERR_UNSUPPORTED_ARCH`): models are GGUF only;
- the architecture registry lists only the compiled families.

## Exports

Only the `kggml_transcribe_*` C ABI is exported: the ELF version script
[`src/kggml_transcribe.map`](src/kggml_transcribe.map), `-exported_symbol _kggml_transcribe_*` on macOS and the Apple
static prelink, hidden visibility elsewhere. `scripts/ci/audit-transcribe-linkage.sh` checks the export list, the
dynamic ggml linkage (no ggml copy), that only the configured families are present and the hardening flags;
`scripts/ci/verify-transcribe-pin.sh` checks the submodule pin against `NOTICE`.

## C ABI

| Function | |
| --- | --- |
| `kggml_transcribe_default_params` / `_init_from_file` / `_free` | Load a GGUF model on a backend (CPU, Metal, Vulkan); the context holds one `kggml_runtime_init()` reference. |
| `kggml_transcribe_model_family` / `_variant` / `_language_count` / `_language` / `_detects_language` / `_supports_streaming` / `_backend_name` | Model information. |
| `kggml_transcribe_run` / `_text` / `_detected_language` / `_truncated` / `_segment_count` / `_segment` | Offline transcription of 16 kHz mono float PCM; a decode stopped by its token budget or a repetition keeps its partial text and sets `truncated`. |
| `kggml_transcribe_stream_begin` / `_feed` / `_finalize` / `_reset` / `_active` / `_text` | Streaming transcription: committed (append-only) and tentative text. |
| `kggml_transcribe_request_abort` / `_clear_abort` / `_abort_requested` | Latched abort, lock-free from any thread; observed by every decode step. |
| `kggml_transcribe_last_error` / `_clear_last_error`, `kggml_transcribe_version` / `_upstream_version` / `_upstream_commit` / `_families` | Diagnostics and versions. |

Status codes, threading and the exception firewall follow the other Kggml engines (header comments).

## Building

```bash
# Host build + CTest (links build/native, building the runtime first when missing)
kggml-transcribe/native/scripts/build-host.sh
# Android (arm64-v8a, x86_64; links build/native-android-<abi>), staged for the AAR
kggml-transcribe/native/scripts/build-android.sh
# Apple static libraries (macOS host): build/native-apple/<slice>/libkggml_transcribe.a
kggml-transcribe/native/scripts/build-apple-static.sh
```

Windows: the `windows-x64` CMake preset (MSVC); `scripts/build-windows-arm64.cmd` cross-compiles `windows-aarch64`.
Gradle runs the host build itself (`:kggml-transcribe:buildNativeHost`, `nativeCtest`, `buildNativeAndroid`).

The CTest suite writes a tiny random-weight `moonshine_streaming` model (8-wide encoder and decoder, a byte-level BPE
vocabulary, generated through ggml's `gguf_*` API in `tests/fixtures.cpp`, never committed) and covers argument checks,
load failures (missing file, legacy `.bin`, foreign family, missing tensor), unsupported backends, offline and streaming
transcription, abort, the exception firewall, the log forwarding, concurrency and the source patches.
