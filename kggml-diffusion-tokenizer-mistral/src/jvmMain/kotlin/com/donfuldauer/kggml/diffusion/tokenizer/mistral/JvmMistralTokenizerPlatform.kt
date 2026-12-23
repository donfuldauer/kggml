package com.donfuldauer.kggml.diffusion.tokenizer.mistral

import com.donfuldauer.kggml.runtime.JvmEngineLibraryLoader
import java.io.File

/**
 * Loads the add-on's native libraries (`kggml_diffusion_vocab_mistral`, `kggml_diffusion_vocab_mistral_jni`) on JVM desktop. Lookup: the
 * `kggml.diffusion_vocab_mistral.native.path` / `KGGML_DIFFUSION_VOCAB_MISTRAL_NATIVE_PATH` directory, then the engine's
 * `kggml.diffusion.native.path` / `KGGML_DIFFUSION_NATIVE_PATH` directory when it holds them
 * (a host build tree has both), then `kggml.native.path`, then the libraries bundled in this module's jar, then
 * `java.library.path` ([JvmEngineLibraryLoader]).
 */
internal val jvmVocabularyLoader: JvmEngineLibraryLoader = JvmEngineLibraryLoader("diffusion_vocab_mistral", MistralTokenizer::class.java)

internal actual fun platformVocabularyAddress(): Long {
    val explicit = System.getProperty(jvmVocabularyLoader.pathProperty)?.takeIf { it.isNotBlank() }
        ?: System.getenv(jvmVocabularyLoader.pathEnv)?.takeIf { it.isNotBlank() }
    val engineDir = JvmEngineLibraryLoader("diffusion").explicitPath()?.let(::File)
        ?.takeIf { File(it, System.mapLibraryName(jvmVocabularyLoader.jniLibrary)).isFile }
    if (explicit == null && engineDir != null) {
        jvmVocabularyLoader.loadFromDirectory(engineDir)
    } else {
        jvmVocabularyLoader.load()
    }
    return KggmlMistralVocabJni.nativeData()
}
