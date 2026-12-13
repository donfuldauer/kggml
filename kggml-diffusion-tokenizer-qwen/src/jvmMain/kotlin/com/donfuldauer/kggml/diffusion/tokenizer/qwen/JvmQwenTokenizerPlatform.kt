package com.donfuldauer.kggml.diffusion.tokenizer.qwen

import com.donfuldauer.kggml.runtime.JvmEngineLibraryLoader
import java.io.File

/**
 * Loads the add-on's native libraries (`kggml_diffusion_vocab_qwen`, `kggml_diffusion_vocab_qwen_jni`) on JVM desktop. Lookup: the
 * `kggml.diffusion_vocab_qwen.native.path` / `KGGML_DIFFUSION_VOCAB_QWEN_NATIVE_PATH` directory, then the engine's
 * `kggml.diffusion.native.path` directory when it holds them (a host build tree has both), then `kggml.native.path`,
 * then the libraries bundled in this module's jar, then `java.library.path` ([JvmEngineLibraryLoader]).
 */
internal val jvmVocabularyLoader: JvmEngineLibraryLoader = JvmEngineLibraryLoader("diffusion_vocab_qwen", QwenTokenizer::class.java)

internal actual fun platformVocabularyAddress(): Long {
    val explicit = System.getProperty(jvmVocabularyLoader.pathProperty)?.takeIf { it.isNotBlank() }
        ?: System.getenv(jvmVocabularyLoader.pathEnv)?.takeIf { it.isNotBlank() }
    val engineDir = System.getProperty(ENGINE_PATH_PROPERTY)?.takeIf { it.isNotBlank() }?.let(::File)
        ?.takeIf { File(it, System.mapLibraryName(jvmVocabularyLoader.jniLibrary)).isFile }
    if (explicit == null && engineDir != null) {
        jvmVocabularyLoader.loadFromDirectory(engineDir)
    } else {
        jvmVocabularyLoader.load()
    }
    return KggmlQwenVocabJni.nativeData()
}

/** `kggml-diffusion`'s explicit native directory, which a host build tree shares with the add-on. */
private const val ENGINE_PATH_PROPERTY = "kggml.diffusion.native.path"
