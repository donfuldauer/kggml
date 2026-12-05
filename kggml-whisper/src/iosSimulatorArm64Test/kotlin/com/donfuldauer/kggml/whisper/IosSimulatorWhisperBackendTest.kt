package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.BackendUnavailableException
import com.donfuldauer.kggml.core.ComputeBackend
import kotlin.random.Random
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
 * #242: in the iOS simulator the runtime offers no Metal device (the simulator's aborts whisper.cpp's model load with
 * SIGTRAP), so `AUTO` and an explicit `GPU_METAL` / `NPU_COREML` load on the CPU, or throw without fallback. Runs only
 * in the simulator (`iosSimulatorArm64Test`).
 */
@OptIn(ExperimentalForeignApi::class)
class IosSimulatorWhisperBackendTest {
    private lateinit var modelPath: String

    @BeforeTest
    fun writeModel() {
        val bytes = TinyWhisperModel.bytes()
        modelPath = NSTemporaryDirectory() + "kggml-whisper-sim-" + NSProcessInfo.processInfo.globallyUniqueString + ".bin"
        val written = bytes.usePinned { NSData.dataWithBytes(it.addressOf(0), bytes.size.convert()).writeToFile(modelPath, true) }
        assertTrue(written, "could not write $modelPath")
    }

    @AfterTest
    fun deleteModel() {
        if (::modelPath.isInitialized) NSFileManager.defaultManager.removeItemAtPath(modelPath, null)
    }

    private fun nativeTest(block: suspend () -> Unit) = runTest(timeout = 240.seconds) { withContext(Dispatchers.Default) { block() } }

    private fun noise(samples: Int): FloatArray {
        val random = Random(1)
        return FloatArray(samples) { random.nextFloat() * 0.2f - 0.1f }
    }

    @Test
    fun autoResolvesToTheCpuAndTranscribes() = nativeTest {
        WhisperEngine(modelPath, BackendConfig.DEFAULT).use { engine ->
            assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
            assertFalse(engine.usesGpu)
            assertEquals(1000L, engine.transcribe(noise(16_000)).audioDurationMs)
        }
    }

    @Test
    fun explicitMetalAndCoreMlFallBackToTheCpu() = nativeTest {
        for (requested in listOf(ComputeBackend.GPU_METAL, ComputeBackend.NPU_COREML)) {
            WhisperEngine(modelPath, BackendConfig(backend = requested)).use { engine ->
                assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend, "$requested")
                assertFalse(engine.usesGpu, "$requested")
                assertEquals(1000L, engine.transcribe(noise(16_000)).audioDurationMs)
            }
        }
    }

    @Test
    fun explicitMetalAndCoreMlWithoutFallbackAreUnavailable() = nativeTest {
        for (requested in listOf(ComputeBackend.GPU_METAL, ComputeBackend.NPU_COREML)) {
            val e = assertFailsWith<BackendUnavailableException>("$requested") {
                WhisperEngine(modelPath, BackendConfig(backend = requested), WhisperEngineOptions(allowBackendFallback = false))
            }
            assertEquals(requested, e.backend)
        }
    }
}
