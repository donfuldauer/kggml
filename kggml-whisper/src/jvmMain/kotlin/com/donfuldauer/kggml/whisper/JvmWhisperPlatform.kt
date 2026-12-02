package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.runtime.JvmEngineLibraryLoader

/**
 * Loads the Kggml whisper native libraries (`kggml_whisper`, `kggml_whisper_jni`) on JVM Desktop, after the shared ggml
 * runtime. Lookup: `kggml.whisper.native.path` / `KGGML_WHISPER_NATIVE_PATH`, then `kggml.native.path`, then
 * `java.library.path` (see [JvmEngineLibraryLoader]).
 */
internal val jvmWhisperLoader: JvmEngineLibraryLoader = JvmEngineLibraryLoader("whisper")

internal actual fun createPlatformWhisperBridge(): NativeWhisperBridge = JniWhisperBridge(jvmWhisperLoader::load)
