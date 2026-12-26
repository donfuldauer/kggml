package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.core.ModelSource
import com.donfuldauer.kggml.testing.OpenFile
import com.donfuldauer.kggml.testing.fileDescriptorsSupported
import kotlin.math.sin
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.supervisorScope

/** The #418 checks of [NativeWhisperEngineContract]: models read from a descriptor range and from memory. */
@OptIn(ExperimentalKggmlApi::class)
internal class NativeModelSourceChecks(
    private val modelPath: String,
    private val writeTempFile: (String, ByteArray) -> String,
    private val deleteFile: (String) -> Unit,
) {
    private val model = TinyWhisperModel.bytes()
    private val clip = FloatArray(16_000) { 0.2f * sin(it * 0.05f) }

    private suspend fun segments(engine: WhisperEngine): String =
        engine.transcribe(clip).segments.joinToString { "${it.startMs}-${it.endMs}:${it.text}" }

    private suspend fun expected(): String = WhisperEngine(modelPath, BackendConfig.CPU).use { segments(it) }

    private suspend fun load(source: ModelSource): WhisperEngine = WhisperEngine(source, BackendConfig.CPU)

    /** Runs [block] on a file holding the model at [OFFSET], followed by other bytes. */
    private suspend fun embedded(block: suspend (path: String) -> Unit) {
        val path = writeTempFile("kggml-whisper-container-", ByteArray(OFFSET) { 1 } + model + ByteArray(777) { 2 })
        try {
            block(path)
        } finally {
            deleteFile(path)
        }
    }

    suspend fun aModelInMemory() {
        val expected = expected()
        load(ModelSource.Bytes(model.copyOf())).use { engine ->
            assertEquals(expected, segments(engine))
            val _ = engine.reinitialize(BackendConfig.CPU)
            assertEquals(expected, segments(engine))
        }
        assertFailsWith<ModelLoadException> { load(ModelSource.Bytes(model.copyOf(model.size - 1))) }
        assertFailsWith<ModelLoadException> { load(ModelSource.Bytes(ByteArray(1000) { 5 })) }
    }

    suspend fun aRangeOfADescriptorThatIsClosedAfterTheLoad() {
        if (!fileDescriptorsSupported) {
            assertFailsWith<InvalidInputException> { load(ModelSource.FileDescriptor(0)) }
            return
        }
        val expected = expected()
        embedded { path ->
            OpenFile(path).use { file ->
                val source = ModelSource.FileDescriptor(file.fd, OFFSET.toLong(), model.size.toLong())
                supervisorScope {
                    val loads = List(3) { async { load(source) } }
                    try {
                        val engines = loads.awaitAll()
                        file.close()
                        for (engine in engines) assertEquals(expected, segments(engine))
                    } finally {
                        for (load in loads) runCatching { load.await() }.onSuccess { it.close() }
                    }
                }
            }
        }
        embedded { path ->
            OpenFile(path).use { file ->
                load(ModelSource.FileDescriptor(file.fd, OFFSET.toLong(), model.size.toLong())).use { engine ->
                    file.close()
                    val _ = engine.reinitialize(BackendConfig.CPU) // from the engine's own duplicate
                    assertEquals(expected, segments(engine))
                }
            }
        }
    }

    suspend fun rangesOutsideTheModelAreModelLoadExceptions() {
        if (!fileDescriptorsSupported) return
        embedded { path ->
            OpenFile(path).use { file ->
                val size = model.size.toLong()
                val truncated = listOf(
                    ModelSource.FileDescriptor(file.fd, OFFSET.toLong(), size + 778),
                    ModelSource.FileDescriptor(file.fd, OFFSET.toLong() + size + 777),
                    ModelSource.FileDescriptor(file.fd, OFFSET.toLong(), size - 1),
                )
                for (source in truncated) {
                    val error = assertFailsWith<ModelLoadException>("$source") { load(source) }
                    assertTrue(error.message!!.contains("truncated"), error.message)
                }
                assertFailsWith<ModelLoadException> { load(ModelSource.FileDescriptor(file.fd, 1)) }
            }
            assertFailsWith<ModelLoadException>("not open") { load(ModelSource.FileDescriptor(1 shl 20)) }
        }
    }

    private companion object {
        /** Not aligned to anything. */
        const val OFFSET = 4_101
    }
}
