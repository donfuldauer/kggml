package com.donfuldauer.kggml.transcribe

import com.donfuldauer.kggml.runtime.JvmEngineLibraryLoader

/**
 * Loads the Kggml transcribe native libraries (`kggml_transcribe`, `kggml_transcribe_jni`) on JVM Desktop, after the
 * shared ggml runtime. Lookup: `kggml.transcribe.native.path` / `KGGML_TRANSCRIBE_NATIVE_PATH`, then
 * `kggml.native.path`, then the libraries bundled in this module's jar, then `java.library.path` (see
 * [JvmEngineLibraryLoader]).
 */
internal val jvmTranscribeLoader: JvmEngineLibraryLoader =
    JvmEngineLibraryLoader("transcribe", TranscribeEngine::class.java)

internal actual fun createPlatformTranscribeBridge(): NativeTranscribeBridge =
    JniTranscribeBridge(jvmTranscribeLoader::load)
