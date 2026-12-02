package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.runtime.JvmEngineLibraryLoader
import kotlin.test.Test
import kotlin.test.assertEquals
import org.junit.jupiter.api.Assumptions.assumeTrue

/**
 * The whisper module wires the shared [JvmEngineLibraryLoader] (whose lookup rules are tested in `:kggml-runtime`) with
 * the whisper library names.
 */
class JvmWhisperLoaderWiringTest {
    private val loader = jvmWhisperLoader

    @Test
    fun loaderUsesTheWhisperNames() {
        assertEquals("kggml.whisper.native.path", loader.pathProperty)
        assertEquals("KGGML_WHISPER_NATIVE_PATH", loader.pathEnv)
        assertEquals("kggml_whisper_jni", loader.jniLibrary)
        assertEquals(listOf("kggml_whisper", "kggml_whisper_jni"), loader.loadOrder)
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
