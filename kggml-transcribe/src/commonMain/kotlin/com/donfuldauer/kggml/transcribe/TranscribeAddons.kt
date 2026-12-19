package com.donfuldauer.kggml.transcribe

import com.donfuldauer.kggml.core.InternalKggmlApi

/**
 * What a model-family add-on of `kggml-transcribe` (#403, e.g. `kggml-transcribe-fastconformer`) needs from the engine.
 * The add-on registers its family natively (`kggml_transcribe_addon_register_family`) when the app calls its
 * `install()`; with no reflection or `ServiceLoader`, so it works the same on every platform. Not public API: apps call
 * the add-on's `install()`.
 */
@InternalKggmlApi
public object TranscribeAddons {
    /** Maven coordinate of the FastConformer add-on (transcribe.cpp's `parakeet` family). */
    public const val FASTCONFORMER_COORDINATE: String = "com.donfuldauer:kggml-transcribe-fastconformer"

    /**
     * Loads `kggml-transcribe`'s native libraries (and the shared runtime) when they are not loaded yet: an add-on's
     * native library links the engine's, so the add-on calls this before loading its own.
     *
     * @throws com.donfuldauer.kggml.core.NativeFailureException if they cannot be loaded.
     */
    public fun loadEngine() {
        val _ = TranscribeBridgeHolder.platform.get() // loading the libraries is the point; the bridge is cached
    }

    /**
     * Checks the status of an add-on's native `install` call, made on the calling thread right before (its message is
     * that thread's `kggml_transcribe_last_error()`).
     *
     * @param status the `kggml_status` the add-on's install function returned.
     * @param addon the add-on, for the message, e.g. `"the FastConformer add-on"`.
     * @throws com.donfuldauer.kggml.core.InvalidInputException if the add-on and `kggml-transcribe` are different Kggml
     *   versions; another [com.donfuldauer.kggml.core.InferenceException] for any other failure.
     */
    public fun checkInstall(status: Int, addon: String) {
        TranscribeBridgeHolder.platform.get().check(status, "Installing $addon")
    }

    /** The model families the engine compiled and those add-ons registered (`kggml_transcribe_families()`). */
    public fun families(): List<String> =
        TranscribeBridgeHolder.platform.get().families().split(',').map(String::trim).filter(String::isNotEmpty)
}
