package com.donfuldauer.kggml.upscaler

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.BackendUnavailableException
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.core.SerialDispatcherFactory
import com.donfuldauer.kggml.runtime.KggmlRuntime
import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.TestResult
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext

/**
 * [ImageUpscaler] against the real native library (stable-diffusion.cpp's ESRGAN upscaler + shared ggml) with the tiny
 * synthetic model ([TinyEsrganModel], written at test time). Shared by every platform: `jvmTest` (JNI) and the Apple
 * test source sets (cinterop) subclass it and supply file I/O and the decision whether the native library is present.
 * Real Real-ESRGAN output quality is a manual check (`kggml-upscaler/README.md`, "Manual verification").
 */
abstract class NativeUpscalerContract {
    /** Writes [bytes] to a fresh temporary file with [suffix] and returns its path. */
    protected abstract fun writeTempFile(prefix: String, suffix: String, bytes: ByteArray): String

    protected abstract fun deleteFile(path: String)

    /** A path that exists but is a directory, not a model. */
    protected abstract fun directoryPath(): String

    private val written = ArrayList<String>()
    private lateinit var x2Path: String
    private lateinit var x4Path: String

    @BeforeTest
    fun writeFixtures() {
        x2Path = file("kggml-tiny-esrgan-x2-", ".gguf", TinyEsrganModel.bytes(2))
        x4Path = file("kggml-tiny-esrgan-x4-", ".gguf", TinyEsrganModel.bytes(4))
    }

    @AfterTest
    fun deleteFixtures() {
        written.forEach(::deleteFile)
        written.clear()
    }

    private fun file(prefix: String, suffix: String, bytes: ByteArray): String =
        writeTempFile(prefix, suffix, bytes).also { written += it }

    protected fun nativeTest(block: suspend CoroutineScope.() -> Unit): TestResult = runTest(timeout = 120.seconds) {
        withContext(Dispatchers.Default, block)
    }

    @Test
    fun nativeInfoMatchesThePinnedUpstream() {
        val info = ImageUpscaler.nativeInfo()
        assertEquals(KggmlRuntime.info().runtimeVersion, info.moduleVersion) // both from gradle.properties
        assertEquals("master-612-d7ecbe1-2-g3b4d26f", info.stableDiffusionCppVersion)
        assertEquals("3b4d26f3d92c8db0199d7326f66260f4c18f4b41", info.stableDiffusionCppCommit)
    }

    @Test
    fun theTinyModelUpscalesOnTheCpuDeterministically() = nativeTest {
        val upscaler = ImageUpscaler(x4Path, BackendConfig(ComputeBackend.CPU_ONLY, cpuThreads = 2))
        try {
            assertEquals(4, upscaler.scale)
            assertEquals(ComputeBackend.CPU_ONLY, upscaler.activeBackend)
            val input = FakeUpscalerBridge.rgb(16, 12)
            val a = upscaler.upscaleImage(input)
            val b = upscaler.upscaleImage(input)
            assertEquals(64, a.width)
            assertEquals(48, a.height)
            assertContentEquals(a.pixels, b.pixels)
        } finally {
            upscaler.closeAndAwait()
        }
    }

    @Test
    fun tilesReportProgress() = nativeTest {
        val upscaler = ImageUpscaler(x2Path, BackendConfig.CPU, ImageUpscalerOptions(tileSize = ImageUpscalerOptions.MIN_TILE_SIZE))
        try {
            assertEquals(2, upscaler.scale)
            val events = upscaler.upscale(FakeUpscalerBridge.rgb(48, 40)).toList()
            val progress = events.filterIsInstance<UpscaleEvent.Progress>()
            assertTrue(progress.size >= 3, "tile progress: $events")
            assertEquals(0, progress.first().tile)
            assertEquals(progress.first().totalTiles, progress.last().tile)
            val image = assertIs<UpscaleEvent.Completed>(events.last()).image
            assertEquals(96, image.width)
            assertEquals(80, image.height)
        } finally {
            upscaler.closeAndAwait()
        }
    }

    @Test
    fun theUpscalerStaysUsableAfterAnAbort() = nativeTest {
        // The real bridge, held at tile 1 until the abort below is latched (deterministic tile boundary).
        val upscaler = ImageUpscaler.open(
            x2Path,
            BackendConfig.CPU,
            ImageUpscalerOptions(tileSize = ImageUpscalerOptions.MIN_TILE_SIZE),
            UpscalerBridgeHolder { HoldAtTileBridge(UpscalerBridgeHolder.platform.get(), tile = 1) },
            { setOf(ComputeBackend.CPU_ONLY) },
            SerialDispatcherFactory.Default,
        )
        try {
            val input = FakeUpscalerBridge.rgb(48, 40)
            val error = assertFailsWith<InferenceCancelledException> {
                upscaler.upscaleImage(input) { if (it.tile == 1) upscaler.abortActiveUpscale() }
            }
            assertTrue(error.message.orEmpty().contains("aborted at tile"), error.message)
            assertEquals(96, upscaler.upscaleImage(input).width)
        } finally {
            upscaler.closeAndAwait()
        }
    }

    @Test
    fun severalUpscalersRunConcurrently() = nativeTest {
        val upscalers = List(3) { ImageUpscaler(x2Path, BackendConfig(ComputeBackend.CPU_ONLY, cpuThreads = 1)) }
        try {
            val input = FakeUpscalerBridge.rgb(24, 16)
            val results = upscalers.map { u -> async(Dispatchers.Default) { u.upscaleImage(input) } }.awaitAll()
            results.forEach { assertContentEquals(results[0].pixels, it.pixels) }
        } finally {
            upscalers.forEach { it.closeAndAwait() }
        }
    }

    @Test
    fun unloadableModelsFailTyped() = nativeTest {
        val garbage = file("kggml-upscaler-garbage-", ".pth", "this is not an ESRGAN model".encodeToByteArray())
        val empty = file("kggml-upscaler-empty-", ".pth", ByteArray(0))
        val missing = "$garbage.missing"
        for (path in listOf(missing, garbage, empty, directoryPath())) {
            val e = assertFailsWith<ModelLoadException>(path) { ImageUpscaler(path, BackendConfig.CPU) }
            assertTrue(e.message!!.contains("kggml_upscaler_create"), e.message)
        }
        val e = assertFailsWith<ModelLoadException> { ImageUpscaler(missing, BackendConfig.CPU) }
        assertTrue(e.message!!.contains(missing), "the native diagnostic names the file: ${e.message}")
    }

    @Test
    fun aModelPathWithAnEmbeddedNulIsRejected() = nativeTest {
        // The C ABI takes a C string: an embedded NUL would cut the path short and load the file named by its prefix.
        val e = assertFailsWith<InvalidInputException> { ImageUpscaler("$x2Path\u0000garbage", BackendConfig.CPU) }
        assertTrue(e.message!!.contains("kggml_upscaler_create"), e.message)
    }

    @Test
    fun coreMlWithoutFallbackIsBackendUnavailable() = nativeTest {
        val e = assertFailsWith<BackendUnavailableException> {
            ImageUpscaler(x4Path, BackendConfig(ComputeBackend.NPU_COREML), ImageUpscalerOptions(allowBackendFallback = false))
        }
        assertEquals(ComputeBackend.NPU_COREML, e.backend)
    }
}
