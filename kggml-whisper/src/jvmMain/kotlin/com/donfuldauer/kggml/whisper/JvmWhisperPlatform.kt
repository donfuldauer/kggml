package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.runtime.JvmEngineLibraryLoader

/**
 * Loads the Kggml whisper native libraries (`kggml_whisper`, `kggml_whisper_jni`) on JVM Desktop, after the shared ggml
 * runtime. Lookup: `kggml.whisper.native.path` / `KGGML_WHISPER_NATIVE_PATH`, then `kggml.native.path`, then the
 * libraries bundled in this module's jar, then `java.library.path` (see [JvmEngineLibraryLoader]).
 */
internal val jvmWhisperLoader: JvmEngineLibraryLoader = JvmEngineLibraryLoader("whisper", WhisperEngine::class.java)

internal actual fun createPlatformWhisperBridge(): NativeWhisperBridge = JniWhisperBridge(jvmWhisperLoader::load)
