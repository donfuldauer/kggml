package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.core.ModelSource
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue
import kotlinx.coroutines.test.runTest

/** [ModelSource] (#418) through [LlamaEngine] and [LlamaModel] on [FakeLlamaBridge]: what crosses the bridge, how often. */
internal class LlamaModelSourceTest {
    private val asset = ModelSource.FileDescriptor(fd = 7, offset = 4096, length = 1000)
    private val vulkan = BackendConfig(ComputeBackend.GPU_VULKAN, useDeviceProfile = false)
    private val vulkanAndCpu = setOf(ComputeBackend.GPU_VULKAN, ComputeBackend.CPU_ONLY)

    /** A bridge whose GPU loads the weights but refuses a context, so every load happens twice. */
    private fun gpuWithoutContexts() = FakeLlamaBridge(
        contextStatus = { if (it == LlamaBackendKind.CPU) LlamaStatus.OK else LlamaStatus.BACKEND_UNAVAILABLE },
    )

    @Test
    fun anEngineLoadsFromItsSource() = runTest {
        for (source in listOf(asset, ModelSource.Bytes(ByteArray(3)))) {
            val bridge = FakeLlamaBridge()
            val engine = openTestEngine(bridge, source = source)
            assertEquals(listOf(source.toString()), bridge.loads.items.map { it.first })
            assertEquals("", engine.modelPath, "there is no path")
            engine.closeAndAwait()
            assertEquals(emptyMap(), bridge.live)
        }
        val engine = openTestEngine(FakeLlamaBridge(), source = ModelSource.Path("/a.gguf"))
        assertEquals("/a.gguf", engine.modelPath)
        engine.closeAndAwait()
    }

    @Test
    fun aBackendFallbackReadsTheSourceAgainBeforeTheFactoryReturns() = runTest {
        val bridge = gpuWithoutContexts()
        val engine = openTestEngine(bridge, config = vulkan, available = vulkanAndCpu, source = asset)
        assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
        assertEquals(List(2) { asset.toString() }, bridge.loads.items.map { it.first })
        engine.closeAndAwait()

        val shared = gpuWithoutContexts()
        val model = openTestModel(shared, config = vulkan, available = vulkanAndCpu, source = asset)
        assertEquals(ComputeBackend.CPU_ONLY, model.activeBackend)
        assertEquals("", model.modelPath)
        assertEquals(List(2) { asset.toString() }, shared.loads.items.map { it.first })
        val engines = List(2) { model.newEngine() }
        assertEquals(2, shared.loads.items.size, "engines of a loaded model never read the source")
        assertTrue(engines.all { it.modelPath.isEmpty() })
        engines.forEach { it.closeAndAwait() }
        model.closeAndAwait()
        assertEquals(emptyMap(), shared.live)
    }

    @Test
    fun anUnreadableSourceIsAModelLoadException() = runTest {
        val bridge = FakeLlamaBridge(loadStatus = { LlamaStatus.MODEL_LOAD_FAILED })
        val error = assertFailsWith<ModelLoadException> { openTestEngine(bridge, source = asset) }
        assertTrue(error.message!!.contains("fd=7"), error.message)
        assertFailsWith<ModelLoadException> { openTestModel(bridge, source = asset) }
        assertEquals(emptyMap(), bridge.live)
    }
}
