package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.core.ModelSource
import com.donfuldauer.kggml.testing.OpenFile
import com.donfuldauer.kggml.testing.fileDescriptorsSupported
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.supervisorScope
import kotlinx.coroutines.test.TestResult
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext

/** The #418 checks of [NativeLlamaEngineContract]: models read from a descriptor range and from memory. */
@OptIn(ExperimentalKggmlApi::class)
internal class NativeModelSourceChecks(
    private val modelPath: String,
    private val config: BackendConfig,
    private val writeTempFile: (String, ByteArray) -> String,
    private val deleteFile: (String) -> Unit,
) {
    private val model = TinyLlamaModel.bytes()
    private val greedy = GenerationOptions.GREEDY.copy(maxTokens = 8)
    private val context = LlamaContextConfig(contextLength = 256, batchSize = 16)

    private suspend fun reply(engine: LlamaEngine): List<Int> = engine.generateText("ab z ab", greedy).tokens.toList()

    private suspend fun expected(): List<Int> = LlamaEngine(modelPath, config, context).use { reply(it) }

    private suspend fun load(source: ModelSource): LlamaEngine = LlamaEngine(source, config, context)

    /** Runs [block] on a file holding the model at [offset], followed by [trailing] other bytes. */
    private suspend fun embedded(offset: Int, trailing: Int = 777, block: suspend (path: String) -> Unit) {
        val path = writeTempFile("kggml-llama-container-", ByteArray(offset) { 1 } + model + ByteArray(trailing) { 2 })
        try {
            block(path)
        } finally {
            deleteFile(path)
        }
    }

    suspend fun aModelInMemory() {
        val expected = expected()
        load(ModelSource.Bytes(model.copyOf())).use { assertEquals(expected, reply(it)) }
        assertFailsWith<ModelLoadException> { load(ModelSource.Bytes(model.copyOf(model.size - 64))) }
        assertFailsWith<ModelLoadException> { load(ModelSource.Bytes(ByteArray(1000) { 5 })) }
    }

    suspend fun aRangeOfADescriptor() {
        if (!fileDescriptorsSupported) {
            assertFailsWith<InvalidInputException> { load(ModelSource.FileDescriptor(0)) }
            return
        }
        val expected = expected()
        // Memory-mapped at 4096, read into memory at 4100 (an asset of an APK).
        for (offset in listOf(4096, 4100)) {
            embedded(offset) { path ->
                OpenFile(path).use { file ->
                    load(ModelSource.FileDescriptor(file.fd, offset.toLong(), model.size.toLong())).use { engine ->
                        file.close() // allowed as soon as the factory has returned
                        assertEquals(expected, reply(engine), "offset $offset")
                    }
                }
            }
        }
        embedded(offset = 64, trailing = 0) { path ->
            OpenFile(path).use { file ->
                load(ModelSource.FileDescriptor(file.fd, 64)).use { assertEquals(expected, reply(it), "to the end") }
            }
        }
    }

    suspend fun oneDescriptorForASharedModelAndConcurrentLoads() {
        if (!fileDescriptorsSupported) return
        val expected = expected()
        embedded(offset = 4096) { path ->
            OpenFile(path).use { file ->
                val source = ModelSource.FileDescriptor(file.fd, 4096, model.size.toLong())
                supervisorScope {
                    val loads = List(3) { async { LlamaModel(source, config) } }
                    try {
                        val models = loads.awaitAll()
                        file.close()
                        for (shared in models) {
                            repeat(2) { shared.newEngine(context).use { assertEquals(expected, reply(it)) } }
                        }
                    } finally {
                        for (load in loads) runCatching { load.await() }.onSuccess { it.close() }
                    }
                }
            }
        }
    }

    suspend fun rangesOutsideTheFileAreModelLoadExceptions() {
        if (!fileDescriptorsSupported) return
        embedded(offset = 32, trailing = 0) { path ->
            OpenFile(path).use { file ->
                val size = model.size.toLong()
                val truncated = listOf(
                    ModelSource.FileDescriptor(file.fd, 32, size + 1),
                    ModelSource.FileDescriptor(file.fd, 32 + size),
                    ModelSource.FileDescriptor(file.fd, 32, size - 64),
                )
                for (source in truncated) {
                    val error = assertFailsWith<ModelLoadException>("$source") { load(source) }
                    assertTrue(error.message!!.contains("truncated"), error.message)
                }
                assertFailsWith<ModelLoadException> { load(ModelSource.FileDescriptor(file.fd, 1)) }
                assertFailsWith<ModelLoadException> { LlamaModel(ModelSource.FileDescriptor(file.fd, 1), config) }
            }
            assertFailsWith<ModelLoadException>("not open") { load(ModelSource.FileDescriptor(1 shl 20)) }
        }
    }

    companion object {
        /** Every check, with a short timeout of its own so that a hang fails quickly on every platform. */
        fun test(
            modelPath: String,
            config: BackendConfig,
            write: (String, ByteArray) -> String,
            delete: (String) -> Unit,
        ): TestResult = runTest(timeout = 60.seconds) {
            withContext(Dispatchers.Default) {
                with(NativeModelSourceChecks(modelPath, config, write, delete)) {
                    aModelInMemory()
                    aRangeOfADescriptor()
                    oneDescriptorForASharedModelAndConcurrentLoads()
                    rangesOutsideTheFileAreModelLoadExceptions()
                }
            }
        }
    }
}
