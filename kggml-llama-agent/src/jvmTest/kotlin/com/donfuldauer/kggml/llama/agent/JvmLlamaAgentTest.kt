package com.donfuldauer.kggml.llama.agent

import com.donfuldauer.kggml.llama.LlamaAddons
import com.donfuldauer.kggml.llama.LlamaAgentBridge
import com.donfuldauer.kggml.llama.LlamaAgentRequest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertSame
import kotlin.test.assertTrue
import org.junit.jupiter.api.Assumptions.assumeTrue

/**
 * The agent add-on on the JVM: [LlamaAgent.install] loads `libkggml_llama_agent(_jni)` after `kggml-llama`'s libraries
 * from the host build tree and registers the bridge, once. Reasoning chats themselves are tested by `kggml-llama`'s
 * `NativeLlamaEngineContract`, which installs this add-on.
 *
 * Skipped unless Gradle found the host builds; with `-Pkggml.requireNative=true` a missing library is a failure.
 */
class JvmLlamaAgentTest {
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
        LlamaAgent.install()
        assertTrue(LlamaAgent.isInstalled)
        val bridge = LlamaAddons.agent
        LlamaAgent.install() // idempotent
        assertSame(bridge, LlamaAddons.agent)
        assertTrue(bridge!!.version().isNotEmpty())
        assertEquals("", bridge.lastError())
    }

    @Test
    fun invalidHandlesFailWithTheAddonsOwnError() {
        LlamaAgent.install()
        val bridge = LlamaAddons.agent!!
        assertEquals(INVALID_ARGUMENT, bridge.templatesInit(0L, "{{ x }}".encodeToByteArray()).status)
        assertTrue("model" in bridge.lastError(), bridge.lastError())
        val request = LlamaAgentRequest(intArrayOf(), arrayOf(), arrayOf(), 1, -1, null)
        assertEquals(INVALID_ARGUMENT, bridge.sessionInit(0L, request).status)
        assertEquals(INVALID_ARGUMENT, bridge.sessionFeed(0L, IntArray(0), 0, final = true).status)
        assertNull(bridge.sessionPrompt(0L))
        assertNull(bridge.sessionMessage(0L, LlamaAgentBridge.PART_CONTENT))
        bridge.sessionFree(0L) // NULL is a no-op
        bridge.templatesFree(0L)
    }

    private companion object {
        const val INVALID_ARGUMENT = 2 // KGGML_STATUS_INVALID_ARGUMENT
    }
}
