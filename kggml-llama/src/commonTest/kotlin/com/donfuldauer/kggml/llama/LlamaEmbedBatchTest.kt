package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.NativeFailureException
import com.donfuldauer.kggml.testing.awaitCondition
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertTrue
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.runTest

/** `LlamaEngine.embed(texts)` (#417) on the fake bridge: packing, contexts, errors and cancellation. */
class LlamaEmbedBatchTest {
    private val config = LlamaContextConfig(contextLength = 64, embeddingContextLength = 8, embeddingMaxSequences = 3)

    private fun sizes(vararg sizes: Int, maxTokens: Int = 8, maxSequences: Int = 3): List<List<Int>> =
        embeddingBatches(sizes.map { IntArray(it) }, maxTokens, maxSequences).map { batch -> batch.map { it.size } }

    @Test
    fun consecutiveTextsShareABatchUpToBothLimits() {
        assertEquals(emptyList(), sizes())
        assertEquals(listOf(listOf(8)), sizes(8))
        assertEquals(listOf(listOf(3, 5), listOf(1)), sizes(3, 5, 1), "the token limit is inclusive")
        assertEquals(listOf(listOf(1, 1, 1), listOf(1)), sizes(1, 1, 1, 1), "at most maxSequences texts")
        assertEquals(listOf(listOf(2), listOf(8), listOf(2, 2)), sizes(2, 8, 2, 2), "the order is kept")
        assertEquals(listOf(listOf(1), listOf(1)), sizes(1, 1, maxSequences = 1))
        assertContentEquals(intArrayOf(1, 2, 3), listOf(intArrayOf(1, 2), intArrayOf(), intArrayOf(3)).concatenate())
    }

    @Test
    fun vectorsComeBackInTheOrderOfTheTexts() = runTest {
        val bridge = FakeLlamaBridge()
        openTestEngine(bridge, contextConfig = config).use { engine ->
            val texts = listOf("a", "bcd", "efghijk", "l", "m") // + BOS: 2, 4, 8, 2, 2 tokens
            val vectors = engine.embed(texts, normalize = false)
            // The fake's raw vector starts with the sequence's token count.
            assertEquals(listOf(2f, 4f, 8f, 2f, 2f), vectors.map { it[0] })
            assertEquals(listOf(2, 1, 2), bridge.embedBatches.items.map { it.size })
            val tokens = texts.map { listOf(FakeLlamaBridge.BOS) + FakeLlamaBridge.tokensOf(it) }
            assertEquals(tokens, bridge.embedBatches.items.flatten())
            assertContentEquals(floatArrayOf(1f, 0f, 0f, 0f), engine.embed(listOf("a", "b")).last())
            assertEquals(0, engine.sessionTokenCount, "the generation session is untouched")
        }
        awaitCondition { bridge.live.isEmpty() }
    }

    @Test
    fun theContextGrowsToTheSequencesABatchNeeds() = runTest {
        val bridge = FakeLlamaBridge()
        openTestEngine(bridge, contextConfig = config).use { engine ->
            fun embeddingContexts() = bridge.contexts.items.filter { it.embeddings }.map { it.maxSequences }
            assertEquals(emptyList(), engine.embed(emptyList<String>()))
            assertEquals(emptyList(), embeddingContexts(), "nothing to embed, no context")
            val _ = engine.embed("a")
            assertEquals(1, engine.embed(listOf("a")).size)
            assertEquals(listOf(1), embeddingContexts(), "one text at a time needs one sequence")
            assertEquals(2, engine.embed(listOf("a", "b")).size)
            assertEquals(listOf(1, 3), embeddingContexts())
            assertEquals(2, bridge.live.values.count { it == "context" }, "the smaller embedding context is freed")
            assertEquals(2, engine.embed(listOf("a", "b")).size)
            val _ = engine.embed("a")
            assertEquals(listOf(1, 3), embeddingContexts(), "reused, by single texts too")
        }
        // More sequences than tokens never fit a batch (and llama.cpp needs n_seq_max <= n_batch).
        val narrow = FakeLlamaBridge()
        openTestEngine(narrow, contextConfig = config.copy(embeddingContextLength = 4, embeddingMaxSequences = 64)).use {
            assertEquals(2, it.embed(listOf("a", "b")).size)
            assertEquals(4, narrow.contexts.items.last().maxSequences)
        }
    }

    @Test
    fun anInvalidTextFailsBeforeAnyIsEvaluated() = runTest {
        val bridge = FakeLlamaBridge()
        openTestEngine(bridge, contextConfig = config).use { engine ->
            val error = assertFailsWith<InvalidInputException> { engine.embed(listOf("a", "x".repeat(8))) }
            assertTrue("texts[1]" in error.message.orEmpty(), error.message)
            assertTrue(bridge.embedBatches.items.isEmpty())
        }
        for (invalid in listOf(0, LlamaContextConfig.MAX_EMBEDDING_SEQUENCES + 1)) {
            assertFailsWith<IllegalArgumentException> { LlamaContextConfig(embeddingMaxSequences = invalid) }
        }
    }

    @Test
    fun aTextBeyondTheModelsPositionsIsRejectedAlthoughTheContextWouldHoldIt() = runTest {
        val bridge = FakeLlamaBridge(maxPositions = 5)
        openTestEngine(bridge, contextConfig = config).use { engine ->
            assertEquals(5f, engine.embed("abcd", normalize = false)[0], "BOS + 4 tokens")
            val single = assertFailsWith<InvalidInputException> { engine.embed("abcde") }
            assertTrue("6 tokens" in single.message.orEmpty() && "5 positions" in single.message.orEmpty(), single.message)
            val listed = assertFailsWith<InvalidInputException> { engine.embed(listOf("a", "abcde")) }
            assertTrue("texts[1]" in listed.message.orEmpty() && "5 positions" in listed.message.orEmpty(), listed.message)
            assertTrue(bridge.embedBatches.items.isEmpty())
            assertEquals(3, engine.embed(listOf("ab", "cde", "f")).size)
            assertEquals(listOf(2, 1), bridge.embedBatches.items.map { it.size }, "batches still hold 8 tokens")
        }
        // The smaller limit is the one named.
        openTestEngine(FakeLlamaBridge(maxPositions = 20), contextConfig = config).use { engine ->
            val error = assertFailsWith<InvalidInputException> { engine.embed("x".repeat(30)) }
            assertTrue("embeddingContextLength (8)" in error.message.orEmpty(), error.message)
        }
    }

    @Test
    fun aFailedBatchFailsTheCallAndTheEngineStaysUsable() = runTest {
        val bridge = FakeLlamaBridge()
        openTestEngine(bridge, contextConfig = config).use { engine ->
            bridge.decodeStatusQueue.add(LlamaStatus.NATIVE_FAILURE)
            assertFailsWith<NativeFailureException> { engine.embed(List(6) { "a" }) }
            assertEquals(1, bridge.embedBatches.items.size, "no batch after the failed one")
            assertEquals(6, engine.embed(List(6) { "a" }).size)
        }
    }

    @Test
    fun anAbortBetweenTwoBatchesStopsTheNextOne() = runTest {
        var evaluated = 0
        val bridge = FakeLlamaBridge(
            onDecode = { _, _, _ ->
                evaluated++
                LlamaStatus.OK
            },
        )
        openTestEngine(bridge, contextConfig = config).use { engine ->
            // Signalled while the first batch's vectors are read, when nothing is being decoded.
            var reads = 0
            bridge.onEmbeddings = { if (++reads == 3) assertTrue(engine.abortActiveGeneration()) }
            assertFailsWith<InferenceCancelledException> { engine.embed(List(9) { "a" }) }
            assertEquals(3, reads, "the first batch's three vectors")
            assertEquals(1, evaluated, "the second batch is refused before it is evaluated")
            bridge.onEmbeddings = {}
            assertEquals(9, engine.embed(List(9) { "a" }).size, "an earlier abort does not reach the next call")
        }
    }

    @Test
    fun anAbortWhileTheLastVectorsAreReadCancelsTheCall() = runTest {
        val bridge = FakeLlamaBridge()
        openTestEngine(bridge, contextConfig = config).use { engine ->
            bridge.onEmbeddings = { assertTrue(engine.abortActiveGeneration()) }
            assertFailsWith<InferenceCancelledException> { engine.embed(List(3) { "a" }) }
            assertEquals(1, bridge.embedBatches.items.size, "the only batch was evaluated")
            bridge.onEmbeddings = {}
            assertEquals(3, engine.embed(List(3) { "a" }).size)
        }
    }

    @Test
    fun cancellationWhileTheLastVectorsAreReadKeepsTheCallersException() = runTest {
        val bridge = FakeLlamaBridge()
        openTestEngine(bridge, contextConfig = config).use { engine ->
            var failure: Throwable? = null
            val caller = launch(start = CoroutineStart.LAZY) {
                failure = runCatching { engine.embed(List(3) { "a" }) }.exceptionOrNull()
            }
            bridge.onEmbeddings = { caller.cancel() }
            caller.join()
            assertIs<CancellationException>(failure)
            assertEquals(1, bridge.embedBatches.items.size, "the only batch was evaluated")
            bridge.onEmbeddings = {}
            assertEquals(3, engine.embed(List(3) { "a" }).size)
        }
    }

    @Test
    fun closeStopsTheListBeforeTheNextTextIsTokenized() = runTest {
        val bridge = FakeLlamaBridge()
        val engine = openTestEngine(bridge, contextConfig = config)
        var tokenized = 0
        // From another thread: on Kotlin/Native, close() waits for the engine thread, so calling it there never returns.
        bridge.onTokenize = {
            if (++tokenized == 2) {
                launch(Dispatchers.Default) { engine.close() }
                while (!engine.isClosed) { /* the engine thread stays in this text's tokenization until close() began */ }
            }
        }
        assertFailsWith<InferenceCancelledException> { engine.embed(List(9) { "a" }) }
        assertEquals(2, tokenized)
        assertTrue(bridge.embedBatches.items.isEmpty())
        engine.closeAndAwait()
    }

    @Test
    fun cancellationAndCloseAbortTheRunningBatch() = runTest {
        val bridge = FakeLlamaBridge()
        val engine = openTestEngine(bridge, contextConfig = config)
        bridge.gate.blocking = true
        val cancelled = launch(Dispatchers.Default) {
            assertFailsWith<CancellationException> { engine.embed(List(9) { "a" }) }
        }
        awaitCondition { bridge.gate.running == 1 }
        cancelled.cancelAndJoin()
        assertEquals(1, bridge.embedBatches.items.size)

        val closed = async(Dispatchers.Default) { runCatching { engine.embed(List(9) { "a" }) } }
        awaitCondition { bridge.gate.running == 1 }
        engine.closeAndAwait()
        assertIs<InferenceCancelledException>(closed.await().exceptionOrNull())
        assertFailsWith<IllegalStateException> { engine.embed(emptyList<String>()) }
    }
}
