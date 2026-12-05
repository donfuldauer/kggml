package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.BackendUnavailableException
import com.donfuldauer.kggml.core.ComputeBackend
import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.seconds
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.convert
import kotlinx.cinterop.usePinned
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext
import platform.Foundation.NSData
import platform.Foundation.NSFileManager
import platform.Foundation.NSProcessInfo
import platform.Foundation.NSTemporaryDirectory
import platform.Foundation.dataWithBytes
import platform.Foundation.writeToFile

/**
 * #242: in the iOS simulator the runtime offers no Metal device (on the simulator's, llama.cpp generated `!!!!…`), so
 * `AUTO` and an explicit `GPU_METAL` load on the CPU, or throw without fallback. Runs only in the simulator
 * (`iosSimulatorArm64Test`).
 */
@OptIn(ExperimentalForeignApi::class)
class IosSimulatorLlamaBackendTest {
    private lateinit var modelPath: String

    @BeforeTest
    fun writeModel() {
        val bytes = TinyLlamaModel.bytes()
        modelPath = NSTemporaryDirectory() + "kggml-llama-sim-" + NSProcessInfo.processInfo.globallyUniqueString + ".gguf"
        val written = bytes.usePinned { NSData.dataWithBytes(it.addressOf(0), bytes.size.convert()).writeToFile(modelPath, true) }
        assertTrue(written, "could not write $modelPath")
    }

    @AfterTest
    fun deleteModel() {
        if (::modelPath.isInitialized) NSFileManager.defaultManager.removeItemAtPath(modelPath, null)
    }

    private fun nativeTest(block: suspend () -> Unit) = runTest(timeout = 120.seconds) { withContext(Dispatchers.Default) { block() } }

    private suspend fun assertRunsOnTheCpu(config: BackendConfig) {
        LlamaEngine(modelPath, config, SMALL).use { engine ->
            assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend, "${config.backend}")
            assertFalse(engine.usesGpu, "${config.backend}")
            val result = engine.generateText("ab", GenerationOptions.GREEDY.copy(maxTokens = 4))
            assertTrue(result.tokens.isNotEmpty(), "${config.backend}")
        }
    }

    @Test
    fun autoResolvesToTheCpu() = nativeTest {
        assertRunsOnTheCpu(BackendConfig(cpuThreads = 2))
    }

    @Test
    fun explicitMetalFallsBackToTheCpu() = nativeTest {
        assertRunsOnTheCpu(BackendConfig(ComputeBackend.GPU_METAL, cpuThreads = 2))
    }

    @Test
    fun explicitMetalWithoutFallbackIsUnavailable() = nativeTest {
        val e = assertFailsWith<BackendUnavailableException> {
            LlamaEngine(modelPath, BackendConfig(ComputeBackend.GPU_METAL), SMALL, LlamaEngineOptions(allowBackendFallback = false))
        }
        assertEquals(ComputeBackend.GPU_METAL, e.backend)
    }

    private companion object {
        val SMALL = LlamaContextConfig(contextLength = 256, batchSize = 16, embeddingContextLength = 64)
    }
}
