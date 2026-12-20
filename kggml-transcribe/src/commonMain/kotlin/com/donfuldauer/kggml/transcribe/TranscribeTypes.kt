package com.donfuldauer.kggml.transcribe

import com.donfuldauer.kggml.core.ExperimentalKggmlApi

/**
 * Construction options of a [TranscribeEngine].
 *
 * Experimental: new in 0.6.0.
 *
 * @property allowBackendFallback when the requested backend is unavailable (or cannot run the model), fall back along
 *   [com.donfuldauer.kggml.core.ComputeBackend.fallback] (eventually the CPU) instead of failing.
 * @property streamChunkMs the audio a natively streaming model encodes per step, in milliseconds: one of
 *   [TranscribeModelInfo.streamChunkSizesMs] (the chunk sizes a cache-aware FastConformer model such as Nemotron 3.5
 *   ASR was trained with), or `null` for the model's default. Smaller chunks lower the latency of the committed text,
 *   larger ones are more accurate. A value the model does not offer fails the engine's construction with
 *   [com.donfuldauer.kggml.core.InvalidInputException].
 */
@ExperimentalKggmlApi
public data class TranscribeEngineOptions(val allowBackendFallback: Boolean = true, val streamChunkMs: Int? = null)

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
 * @property streamChunkSizesMs the stream chunk sizes the model was trained with, in milliseconds, its default first
 *   (Nemotron 3.5 ASR: 1120, 560, 320 and 80); empty when there is none to choose
 *   ([TranscribeEngineOptions.streamChunkMs]).
 */
@ExperimentalKggmlApi
public data class TranscribeModelInfo(
    val family: String,
    val variant: String,
    val languages: List<String>,
    val detectsLanguage: Boolean,
    val supportsStreaming: Boolean,
    val streamChunkSizesMs: List<Int> = emptyList(),
)

/**
 * Version information of the native transcribe library.
 *
 * Experimental: new in 0.6.0.
 *
 * @property moduleVersion version of the Kggml transcribe wrapper (`kggml_transcribe`), from `VERSION_NAME`.
 * @property transcribeCppVersion the transcribe.cpp release the library is built from, e.g. `"0.6.0"`.
 * @property transcribeCppCommit the upstream transcribe.cpp commit the library is pinned to (see `NOTICE`).
 * @property families the model families this build compiled and the add-ons installed so far registered (GGUF
 *   `general.architecture` values), e.g. `["moonshine_streaming"]`, plus `"parakeet"` after
 *   `FastConformer.install()` (`kggml-transcribe-fastconformer`); a model of any other family fails to load.
 */
@ExperimentalKggmlApi
public data class TranscribeNativeInfo(
    val moduleVersion: String,
    val transcribeCppVersion: String,
    val transcribeCppCommit: String,
    val families: List<String>,
)
