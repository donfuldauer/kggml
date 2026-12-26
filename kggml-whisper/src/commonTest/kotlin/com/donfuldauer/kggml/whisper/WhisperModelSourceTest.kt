package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.core.ModelSource
import com.donfuldauer.kggml.testing.awaitCondition
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue
import kotlinx.coroutines.test.runTest

/** [ModelSource] (#418) through [WhisperEngine] on [FakeWhisperBridge]: the engine's own descriptor and its lifetime. */
internal class WhisperModelSourceTest {
    private val asset = ModelSource.FileDescriptor(fd = 7, offset = 4096, length = 1000)

    /** What the engine loads: [asset] through the fake's duplicate of descriptor 7. */
    private val owned = ModelSource.FileDescriptor(fd = 1007, offset = 4096, length = 1000).toString()

    @Test
    fun everyLoadReadsADuplicateThatLivesAsLongAsTheEngine() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge, source = asset)
        assertEquals("", engine.modelPath, "there is no path")
        assertEquals(setOf(1007), bridge.openFds.items)
        assertEquals(ComputeBackend.CPU_ONLY, engine.reinitialize(BackendConfig.CPU.copy(cpuThreads = 1)))
        assertEquals(listOf(owned, owned), bridge.inits.items.map { it.modelPath })
        engine.closeAndAwait()
        assertEquals(emptySet(), bridge.openFds.items)
    }

    @Test
    fun aFailedLoadClosesTheDuplicate() = runTest {
        val bridge = FakeWhisperBridge()
        bridge.initStatus = { WhisperStatus.MODEL_LOAD_FAILED }
        assertFailsWith<ModelLoadException> { openTestEngine(bridge, source = asset) }
        awaitCondition { bridge.openFds.items.isEmpty() }
    }

    @Test
    fun aDescriptorThatCannotBeDuplicatedIsATypedError() = runTest {
        val bridge = FakeWhisperBridge()
        bridge.dupStatus = WhisperStatus.MODEL_LOAD_FAILED
        assertFailsWith<ModelLoadException> { openTestEngine(bridge, source = asset) }
        bridge.dupStatus = WhisperStatus.INVALID_ARGUMENT // Windows
        assertFailsWith<InvalidInputException> { openTestEngine(bridge, source = asset) }
        assertTrue(bridge.inits.items.isEmpty())
    }

    @Test
    fun bytesAreLoadedAgainByReinitialize() = runTest {
        val bridge = FakeWhisperBridge()
        val source = ModelSource.Bytes(ByteArray(3))
        val engine = openTestEngine(bridge, source = source)
        val _ = engine.reinitialize(BackendConfig.CPU)
        assertEquals(List(2) { source.toString() }, bridge.inits.items.map { it.modelPath })
        engine.closeAndAwait()
    }

    @Test
    fun coreMlWithoutAPathSaysWhyItRunsOnMetal() = runTest {
        val bridge = FakeWhisperBridge(coreMl = true)
        bridge.coreMlEncoderPresent = false
        val engine = openTestEngine(
            bridge,
            config = BackendConfig(ComputeBackend.NPU_COREML),
            available = setOf(ComputeBackend.NPU_COREML, ComputeBackend.GPU_METAL, ComputeBackend.CPU_ONLY),
            source = asset,
        )
        assertTrue(engine.backendFallbackReason!!.contains("loaded from a path"), engine.backendFallbackReason)
        engine.closeAndAwait()
    }
}
