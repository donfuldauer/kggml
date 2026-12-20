package com.donfuldauer.kggml.transcribe.fastconformer

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceException
import com.donfuldauer.kggml.core.NativeFailureException
import com.donfuldauer.kggml.transcribe.TranscribeAddons
import kotlin.concurrent.atomics.AtomicBoolean

/**
 * The FastConformer add-on of `kggml-transcribe` (#403): transcribe.cpp's FastConformer model family (GGUF
 * architecture `parakeet`), which runs NVIDIA's Nemotron 3.5 ASR streaming models (cache-aware, natively streaming,
 * with a choice of chunk sizes: [com.donfuldauer.kggml.transcribe.TranscribeEngineOptions.streamChunkMs]) and the
 * Parakeet TDT / RNN-T / CTC models such as Parakeet TDT 0.6B v3, in its own native library
 * (`libkggml_transcribe_fastconformer`), so apps for other model families do not ship it.
 *
 * Call [install] once, before creating a [com.donfuldauer.kggml.transcribe.TranscribeEngine] for such a model.
 * Without it, loading the model fails with a [com.donfuldauer.kggml.core.ModelLoadException] that names this module.
 * Installing is explicit (no reflection or service loading) and the same on every platform.
 */
@ExperimentalKggmlApi
public object FastConformer {
    /** The GGUF `general.architecture` of the models this add-on runs (transcribe.cpp's family name). */
    public const val FAMILY: String = "parakeet"

    private val installed = AtomicBoolean(false)

    /**
     * Loads the add-on's native library and registers its model family with `kggml-transcribe` (loading the engine's
     * libraries too when needed). Idempotent and thread-safe.
     *
     * @throws NativeFailureException if a native library cannot be loaded.
     * @throws com.donfuldauer.kggml.core.InvalidInputException if the add-on and `kggml-transcribe` are different Kggml
     *   versions (align them with the `kggml-bom`).
     */
    public fun install() {
        if (installed.load()) return
        TranscribeAddons.loadEngine()
        val status = runCatching(::platformInstall).getOrElse { failure -> throw installFailure(failure) }
        TranscribeAddons.checkInstall(status, "the FastConformer add-on (${TranscribeAddons.FASTCONFORMER_COORDINATE})")
        installed.store(true)
    }

    /**
     * The exception [install] throws when loading the native library fails: a typed failure passes through; anything
     * else, typically an `UnsatisfiedLinkError`, becomes a [NativeFailureException].
     */
    internal fun installFailure(failure: Throwable): InferenceException =
        failure as? InferenceException ?: NativeFailureException(
            message = "Failed to load the Kggml FastConformer native library: " +
                (failure.message ?: failure::class.simpleName),
            cause = failure,
        )

    /** Whether [install] has registered the FastConformer family with `kggml-transcribe` in this process. */
    public val isInstalled: Boolean get() = installed.load()
}

/**
 * Loads the add-on's native library (where it is not linked statically) and calls
 * `kggml_transcribe_fastconformer_install()` on the calling thread, returning its `kggml_status`.
 */
internal expect fun platformInstall(): Int
