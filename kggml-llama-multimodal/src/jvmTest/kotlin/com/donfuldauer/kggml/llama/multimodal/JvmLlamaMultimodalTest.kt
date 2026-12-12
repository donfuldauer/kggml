package com.donfuldauer.kggml.llama.multimodal

import com.donfuldauer.kggml.llama.LlamaAddons
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertSame
import kotlin.test.assertTrue
import org.junit.jupiter.api.Assumptions.assumeTrue

/**
 * The multimodal add-on on the JVM: [LlamaMultimodal.install] loads `libkggml_llama_mtmd(_jni)` after `kggml-llama`'s
 * libraries from the host build tree and registers the bridge, once. Image prompts themselves are tested by
 * `kggml-llama`'s `NativeLlamaEngineContract`, which installs this add-on.
 *
 * Skipped unless Gradle found the host builds; with `-Pkggml.requireNative=true` a missing library is a failure.
 */
class JvmLlamaMultimodalTest {
    @BeforeTest
    fun requireNativeLibrary() {
        val present = System.getProperty("kggml.llama.native.path") != null
        if (System.getProperty("kggml.test.requireNative").toBoolean()) {
            assertTrue(present, "-Pkggml.requireNative=true but the llama host build was not found")
        }
        assumeTrue(present, "native llama host build not found; run kggml-llama/native/scripts/build-host.sh")
    }

    @Test
    fun installRegistersTheBridgeOnceAndMatchesTheEngine() {
        LlamaMultimodal.install()
        assertTrue(LlamaMultimodal.isInstalled)
        val bridge = LlamaAddons.multimodal
        LlamaMultimodal.install() // idempotent
        assertSame(bridge, LlamaAddons.multimodal)
        val version = bridge!!.version()
        assertTrue(version.isNotEmpty())
        assertEquals("<__media__>", bridge.defaultMarker())
        assertEquals("", bridge.lastError())
    }

    @Test
    fun invalidHandlesFailWithTheAddonsOwnError() {
        LlamaMultimodal.install()
        val bridge = LlamaAddons.multimodal!!
        assertEquals(INVALID_ARGUMENT, bridge.caps(0L).status)
        assertTrue("mtmd is NULL" in bridge.lastError(), bridge.lastError())
        assertEquals(INVALID_ARGUMENT, bridge.chunksInfo(0L).status)
        bridge.free(0L) // NULL is a no-op
        bridge.chunksFree(0L)
    }

    private companion object {
        const val INVALID_ARGUMENT = 2 // KGGML_STATUS_INVALID_ARGUMENT
    }
}
