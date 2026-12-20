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
    val engineDir = engineLibraryDirectory(
        explicit = System.getProperty(jvmFastConformerLoader.pathProperty),
        explicitEnv = System.getenv(jvmFastConformerLoader.pathEnv),
        enginePath = System.getProperty(ENGINE_PATH_PROPERTY),
        jniLibraryFile = System.mapLibraryName(jvmFastConformerLoader.jniLibrary),
    )
    if (engineDir != null) {
        jvmFastConformerLoader.loadFromDirectory(engineDir)
    } else {
        jvmFastConformerLoader.load()
    }
    return KggmlTranscribeFastConformerJni.nativeInstall()
}

/**
 * The engine's native directory to load the add-on from: [enginePath] when it holds [jniLibraryFile] and no explicit
 * add-on directory ([explicit] property, then [explicitEnv]) is set; `null` lets [JvmEngineLibraryLoader.load] search.
 */
internal fun engineLibraryDirectory(explicit: String?, explicitEnv: String?, enginePath: String?, jniLibraryFile: String): File? {
    val explicitDir = explicit?.takeIf { it.isNotBlank() } ?: explicitEnv?.takeIf { it.isNotBlank() }
    if (explicitDir != null) return null
    return enginePath?.takeIf { it.isNotBlank() }?.let(::File)?.takeIf { File(it, jniLibraryFile).isFile }
}

/** `kggml-transcribe`'s explicit native directory, which a host build tree shares with the add-on. */
private const val ENGINE_PATH_PROPERTY = "kggml.transcribe.native.path"
