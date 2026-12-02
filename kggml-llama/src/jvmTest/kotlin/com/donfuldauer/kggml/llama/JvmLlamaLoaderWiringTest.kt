package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.runtime.JvmEngineLibraryLoader
import kotlin.test.Test
import kotlin.test.assertEquals
import org.junit.jupiter.api.Assumptions.assumeTrue

/**
 * The llama module wires the shared [JvmEngineLibraryLoader] (whose lookup rules are tested in `:kggml-runtime`) with
 * the llama library names.
 */
class JvmLlamaLoaderWiringTest {
    private val loader = jvmLlamaLoader

    @Test
    fun loaderUsesTheLlamaNames() {
        assertEquals("kggml.llama.native.path", loader.pathProperty)
        assertEquals("KGGML_LLAMA_NATIVE_PATH", loader.pathEnv)
        assertEquals("kggml_llama_jni", loader.jniLibrary)
        assertEquals(listOf("kggml_llama", "kggml_llama_jni"), loader.loadOrder)
    }

    @Test
    fun loadRecordsTheConfiguredEngineDirectoryAsOrigin() {
        val configured = System.getProperty(loader.pathProperty)
        assumeTrue(
            !configured.isNullOrBlank() &&
                !System.getProperty(JvmEngineLibraryLoader.RUNTIME_PATH_PROPERTY).isNullOrBlank(),
            "native build not configured",
        )
        loader.load()
        loader.load() // idempotent
        assertEquals(configured, loader.origin)
    }
}
