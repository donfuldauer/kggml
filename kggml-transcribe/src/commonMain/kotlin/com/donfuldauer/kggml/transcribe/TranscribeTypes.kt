package com.donfuldauer.kggml.transcribe

import com.donfuldauer.kggml.core.ExperimentalKggmlApi

/**
 * Construction options of a [TranscribeEngine].
 *
 * Experimental: new in 0.6.0.
 *
 * @property allowBackendFallback when the requested backend is unavailable (or cannot run the model), fall back along
 *   [com.donfuldauer.kggml.core.ComputeBackend.fallback] (eventually the CPU) instead of failing.
 */
@ExperimentalKggmlApi
public data class TranscribeEngineOptions(val allowBackendFallback: Boolean = true)

/**
 * What the loaded model is and can do, read from its GGUF metadata.
 *
 * Experimental: new in 0.6.0.
 *
 * @property family the model family (GGUF `general.architecture`), e.g. `"moonshine_streaming"`.
 * @property variant the model variant (GGUF `stt.variant`, or the family's default), e.g. `"moonshine-streaming-tiny"`.
 * @property languages codes of the languages the model declares (GGUF `general.languages`), possibly empty.
 * @property detectsLanguage `true` when the model detects the spoken language itself.
 * @property supportsStreaming `true` when the model transcribes natively as a stream (committed and tentative text).
 */
@ExperimentalKggmlApi
public data class TranscribeModelInfo(
    val family: String,
    val variant: String,
    val languages: List<String>,
    val detectsLanguage: Boolean,
    val supportsStreaming: Boolean,
)

/**
 * Version information of the native transcribe library.
 *
 * Experimental: new in 0.6.0.
 *
 * @property moduleVersion version of the Kggml transcribe wrapper (`kggml_transcribe`), from `VERSION_NAME`.
 * @property transcribeCppVersion the transcribe.cpp release the library is built from, e.g. `"0.6.0"`.
 * @property transcribeCppCommit the upstream transcribe.cpp commit the library is pinned to (see `NOTICE`).
 * @property families the model families this build compiled (GGUF `general.architecture` values), e.g.
 *   `["moonshine_streaming"]`; a model of any other family fails to load.
 */
@ExperimentalKggmlApi
public data class TranscribeNativeInfo(
    val moduleVersion: String,
    val transcribeCppVersion: String,
    val transcribeCppCommit: String,
    val families: List<String>,
)
