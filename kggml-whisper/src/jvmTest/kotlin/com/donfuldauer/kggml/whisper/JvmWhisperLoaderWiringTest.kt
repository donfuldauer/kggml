package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.runtime.JvmEngineLibraryLoader
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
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

    /**
     * Issue #389: with `-Pkggml.bundleNative=true -Pkggml.test.bundledNatives=true` the test JVM gets no native path,
     * so the runtime and the whisper libraries can only come from the bundled `/kggml/native/<platform>/` of the
     * runtime's and this module's JVM resources, as in an app using the published jars.
     */
    @Test
    fun loadFromTheBundledLibrariesWhenNoPathIsConfigured() {
        assumeTrue(System.getProperty("kggml.test.bundledNatives") == "true", "bundled natives not requested")
        assertTrue(System.getProperty(loader.pathProperty).isNullOrBlank(), "no explicit engine path expected")
        assertTrue(
            System.getProperty(JvmEngineLibraryLoader.RUNTIME_PATH_PROPERTY).isNullOrBlank(),
            "no runtime path expected",
        )
        assertTrue(System.getenv(loader.pathEnv).isNullOrBlank(), "no ${loader.pathEnv} expected")
        assertTrue(System.getenv("KGGML_NATIVE_PATH").isNullOrBlank(), "no KGGML_NATIVE_PATH expected")
        loader.load()
        val origin = loader.origin
        assertTrue(origin != null && origin.startsWith("jar:"), "loaded from $origin, expected the bundled libraries")
    }
}
