package com.donfuldauer.kggml.diffusion

import com.donfuldauer.kggml.runtime.JvmEngineLibraryLoader
import kotlin.test.Test
import kotlin.test.assertEquals
import org.junit.jupiter.api.Assumptions.assumeTrue

/**
 * The diffusion module wires the shared [JvmEngineLibraryLoader] (whose lookup rules are tested in `:kggml-runtime`) with
 * the diffusion library names.
 */
class JvmDiffusionLoaderWiringTest {
    private val loader = jvmDiffusionLoader

    @Test
    fun loaderUsesTheDiffusionNames() {
        assertEquals("kggml.diffusion.native.path", loader.pathProperty)
        assertEquals("KGGML_DIFFUSION_NATIVE_PATH", loader.pathEnv)
        assertEquals("kggml_diffusion_jni", loader.jniLibrary)
        assertEquals(listOf("kggml_diffusion", "kggml_diffusion_jni"), loader.loadOrder)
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
