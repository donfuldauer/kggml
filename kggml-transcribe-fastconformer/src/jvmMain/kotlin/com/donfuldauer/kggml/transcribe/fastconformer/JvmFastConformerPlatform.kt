package com.donfuldauer.kggml.transcribe.fastconformer

import com.donfuldauer.kggml.runtime.JvmEngineLibraryLoader
import java.io.File

/**
 * Loads the add-on's native libraries (`kggml_transcribe_fastconformer`, `kggml_transcribe_fastconformer_jni`) on JVM
 * desktop. Lookup: the `kggml.transcribe_fastconformer.native.path` / `KGGML_TRANSCRIBE_FASTCONFORMER_NATIVE_PATH`
 * directory, then the engine's `kggml.transcribe.native.path` directory when it holds them (a host build tree has
 * both), then `kggml.native.path`, then the libraries bundled in this module's jar, then `java.library.path`
 * ([JvmEngineLibraryLoader]).
 */
internal val jvmFastConformerLoader: JvmEngineLibraryLoader =
    JvmEngineLibraryLoader("transcribe_fastconformer", FastConformer::class.java)

internal actual fun platformInstall(): Int {
    val explicit = System.getProperty(jvmFastConformerLoader.pathProperty)?.takeIf { it.isNotBlank() }
        ?: System.getenv(jvmFastConformerLoader.pathEnv)?.takeIf { it.isNotBlank() }
    val engineDir = System.getProperty(ENGINE_PATH_PROPERTY)?.takeIf { it.isNotBlank() }?.let(::File)
        ?.takeIf { File(it, System.mapLibraryName(jvmFastConformerLoader.jniLibrary)).isFile }
    if (explicit == null && engineDir != null) {
        jvmFastConformerLoader.loadFromDirectory(engineDir)
    } else {
        jvmFastConformerLoader.load()
    }
    return KggmlTranscribeFastConformerJni.nativeInstall()
}

/** `kggml-transcribe`'s explicit native directory, which a host build tree shares with the add-on. */
private const val ENGINE_PATH_PROPERTY = "kggml.transcribe.native.path"
