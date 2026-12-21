# kggml-transcribe native layer

`libkggml_transcribe` (#402): the pinned [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) (MIT,
`NOTICE`) speech-to-text runtime with its `moonshine_streaming` model family, plus the Kggml C ABI in
[`include/kggml_transcribe.h`](include/kggml_transcribe.h), linked against `:kggml-runtime`'s ggml (dynamically on the
desktop; on Apple the prelinked static `libkggml_transcribe.a` leaves ggml unresolved for the Kotlin/Native final link,
issue #285), and the `libkggml_transcribe_jni` bridge ([`jni/`](jni)) the Android and JVM desktop `TranscribeEngine` call.
It is the native layer of the `:kggml-transcribe` module ([`../README.md`](../README.md)). The same build produces the
FastConformer add-on `libkggml_transcribe_fastconformer` (#403, [below](#fastconformer-add-on)).

## Sources

The build compiles transcribe.cpp's shared runtime (`transcribe-asr`, the loader, mel / fbank front ends, tokenizer,
prompting, VAD and backend helpers), `src/conformer/conformer.cpp` (layers `moonshine_streaming` reuses) and the
`src/arch/<family>/` sources of the families in the cache variable `KGGML_TRANSCRIBE_FAMILIES` (default
`moonshine_streaming`). Upstream's own ggml, miniz and every other family are never compiled.

`moonshine_streaming` stays in this library instead of an add-on (#450 rules, `docs/MODULES.md`): without a family the
engine transcribes nothing, and the family is about 115 KB of the ~670 KB stripped library (x86_64), the rest being the
shared runtime every family needs. Further families ship as add-ons ([below](#fastconformer-add-on)).

The patched copies of `src/transcribe.cpp`, `src/transcribe-arch.cpp` and `src/transcribe-debug.cpp`
([`cmake/kggml-transcribe-patch.cmake`](cmake/kggml-transcribe-patch.cmake), tested by CTest
`TranscribePatch.PinnedSourcesAndRefusals`):

- no process-wide ggml backend registry filter and no `ggml_log_set()`: `:kggml-runtime` owns ggml's registry and log
  callback; transcribe.cpp's own log is forwarded to the runtime's (`WARN` and `ERROR`);
- no legacy Silero `.bin` loader (`TRANSCRIBE_ERR_UNSUPPORTED_ARCH`): models are GGUF only;
- the engine and FastConformer add-on each initialize their tensor dumper once, even when two contexts start
  decoding at the same time (#495). Chunk prefixes are thread-local. For diagnostic dumps, run a single decode at
  a time since concurrent dumps to `TRANSCRIBE_DUMP_DIR` can still use the same file names;
- the architecture registry lists only the compiled families, and a name it does not know is looked up among the
  families add-ons registered at run time (`kggml_transcribe_find_addon_arch`, [`src/addon.cpp`](src/addon.cpp)).

## Exports

The `kggml_transcribe_*` C ABI, and the part of transcribe.cpp's core the family add-ons share with this library instead
of compiling their own copy: the log sink `transcribe::log_msg` (so their messages reach the runtime's log callback),
`transcribe_ext_check` and `transcribe_status_string`. The ELF version script
[`src/kggml_transcribe.map`](src/kggml_transcribe.map), the same names as `-exported_symbol` on macOS and in the Apple
static prelink; on Windows the DLL exports all its symbols (`WINDOWS_EXPORT_ALL_SYMBOLS`: a PE import names its DLL, so
nothing is interposed). transcribe.cpp's own `transcribe_*` C API stays local elsewhere. The patched `transcribe.cpp`
compiles with default visibility, every other source hidden. `scripts/ci/audit-transcribe-linkage.sh` checks the export
lists of the engine and the add-on, the dynamic ggml linkage (no ggml copy), that each library holds only its families
(and the add-on no copy of the shared core) and the hardening flags; `scripts/ci/audit_pe_linkage.py` does the same for
the Windows DLLs and `scripts/ci/verify-transcribe-pin.sh` checks the submodule pin against `NOTICE`.

## C ABI

| Function | |
| --- | --- |
| `kggml_transcribe_default_params` / `_init_from_file` / `_free` | Load a GGUF model on a backend (CPU, Metal, Vulkan); the context holds one `kggml_runtime_init()` reference. |
| `kggml_transcribe_model_family` / `_variant` / `_language_count` / `_language` / `_detects_language` / `_supports_streaming` / `_backend_name` | Model information. |
| `kggml_transcribe_run` / `_text` / `_detected_language` / `_truncated` / `_segment_count` / `_segment` | Offline transcription of 16 kHz mono float PCM; a decode stopped by its token budget or a repetition keeps its partial text and sets `truncated`. |
| `kggml_transcribe_stream_begin` / `_feed` / `_finalize` / `_reset` / `_active` / `_text` | Streaming transcription: committed (append-only) and tentative text. `stream_begin`'s `chunk_ms` picks one of the model's trained chunk sizes (-1: its default). |
| `kggml_transcribe_stream_chunk_count` / `_stream_chunk_ms` | The stream chunk sizes a FastConformer model was trained for, in milliseconds (default first; none for other families). |
| `kggml_transcribe_request_abort` / `_clear_abort` / `_abort_requested` | Latched abort, lock-free from any thread; observed by every decode step. |
| `kggml_transcribe_last_error` / `_clear_last_error`, `kggml_transcribe_version` / `_upstream_version` / `_upstream_commit` / `_families` | Diagnostics and versions; `_families` lists the compiled families and those add-ons registered. |
| `kggml_transcribe_addon_interface` / `_addon_register_family` | The add-ons' registration ([`src/kggml_transcribe_addon.h`](src/kggml_transcribe_addon.h), not a public header). |

Status codes, threading and the exception firewall follow the other Kggml engines (header comments).

## FastConformer add-on

`libkggml_transcribe_fastconformer` (#403; the native library of `:kggml-transcribe-fastconformer`): transcribe.cpp's
`parakeet` family, NVIDIA's FastConformer encoder with CTC, RNN-T and TDT heads (Parakeet TDT v3, the cache-aware
streaming Nemotron 3.5 ASR, ...), plus the `sortformer` sources the family calls for multitalker bundles with an
embedded diarizer (sortformer is not registered as a family), and its own hidden copy of the transcribe.cpp helpers it
reaches (tokenizer, mel front end, conformer blocks, loaders; section garbage collection drops the rest), so apps
without the add-on do not ship them (the engine grew by about 15 KB for the registry and chunk sizes). About 460 KB
(arm64-v8a) to 530 KB (x86_64) stripped on Android, so an add-on under the #450 rules. It holds no ggml and not the shared core: both resolve against `libkggml_transcribe` and the
runtime's ggml (on Apple, `libkggml_transcribe_fastconformer.a` leaves them unresolved for the Kotlin/Native final
link). It
exports only its C ABI ([`include/kggml_transcribe_fastconformer.h`](include/kggml_transcribe_fastconformer.h)):
`kggml_transcribe_fastconformer_install()` registers the family with the engine (idempotent, thread-safe; the versions
must match), after which `kggml_transcribe_init_from_file` loads `parakeet` GGUF models. Without it, loading one fails
with `KGGML_STATUS_MODEL_LOAD_FAILED` naming the Maven coordinate and `FastConformer.install()`. The
`libkggml_transcribe_fastconformer_jni` bridge exposes `install` and `version` to Kotlin. CMake option
`KGGML_TRANSCRIBE_BUILD_FASTCONFORMER` (default `ON`).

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
transcription, abort, the exception firewall, the log forwarding, concurrency and the source patches. Likewise
`kggml_transcribe_fastconformer_tests` writes tiny `parakeet` models (an offline TDT one and a cache-aware streaming
RNN-T one with a chunk-size menu and a language prompt) and covers the add-on's registration, the missing-add-on
error, offline and streaming transcription at every trained chunk size, languages and abort.
