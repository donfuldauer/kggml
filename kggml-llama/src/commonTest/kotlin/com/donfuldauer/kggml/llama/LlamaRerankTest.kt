package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.NativeFailureException
import com.donfuldauer.kggml.testing.awaitCondition
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertTrue
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.runTest

/** `LlamaEngine.rerank` (#416) on the fake bridge: order, batches, contexts, errors and cancellation. */
class LlamaRerankTest {
    private val config = LlamaContextConfig(contextLength = 64, embeddingContextLength = 12, embeddingMaxSequences = 3)

    private fun reranker(): FakeLlamaBridge = FakeLlamaBridge().apply { classifier = RawClassifier(true, listOf("yes", "no")) }

    @Test
    fun resultsAreSortedByScoreAndEqualScoresKeepTheirOrder() {
        val scores = listOf(-1f, 2.5f, -3f, 2.5f)
        val expected = listOf(RerankResult(1, 2.5f), RerankResult(3, 2.5f), RerankResult(0, -1f), RerankResult(2, -3f))
        assertEquals(expected, rankedResults(scores, topN = null))
        assertEquals(expected.take(3), rankedResults(scores, topN = 3))
        assertEquals(expected, rankedResults(scores, topN = 9), "more than there are")
        assertEquals(emptyList(), rankedResults(emptyList(), topN = 1))
    }

    @Test
    fun documentsAreScoredInBatchesOnARankContext() = runTest {
        val bridge = reranker()
        openTestEngine(bridge, contextConfig = config).use { engine ->
            assertTrue(engine.modelInfo.isReranker)
            assertEquals(listOf("yes", "no"), engine.modelInfo.classifierLabels)
            val documents = listOf("a", "bcd", "ef", "ghijk") // 5, 7, 6 and 9 tokens with "qq", also the fake's scores
            assertEquals(
                listOf(RerankResult(3, 9f), RerankResult(1, 7f), RerankResult(2, 6f), RerankResult(0, 5f)),
                engine.rerank("qq", documents),
            )
            assertEquals(listOf(2, 1, 1), bridge.embedBatches.items.map { it.size }, "at most 12 tokens per batch")
            assertEquals(documents.map { FakeLlamaBridge.rerankTokens("qq", it) }, bridge.embedBatches.items.flatten())
            val context = bridge.contexts.items.last()
            assertTrue(context.embeddings)
            assertEquals(POOLING_RANK, context.pooling)
            assertEquals(
                listOf(12, 12, 12, 3),
                listOf(context.contextLength, context.batchSize, context.microBatchSize, context.maxSequences),
            )
            assertEquals(listOf(3, 1), engine.rerank("qq", documents, topN = 2).map { it.index })
            assertEquals(0, engine.sessionTokenCount, "the generation session is untouched")
        }
        awaitCondition { bridge.live.isEmpty() }
    }

    @Test
    fun rerankAndEmbedKeepSeparateContextsThatShareTheAdapters() = runTest {
        val bridge = reranker()
        val options = LlamaEngineOptions(loraAdapters = listOf(LlamaLoraAdapter("/loras/a.gguf", 0.5f)))
        openTestEngine(bridge, contextConfig = config, options = options).use { engine ->
            assertEquals(emptyList(), engine.rerank("q", emptyList()))
            assertEquals(1, bridge.contexts.items.size, "nothing to score, no context")
            assertEquals(1, engine.rerank("q", listOf("a")).size)
            val _ = engine.embed("a")
            assertEquals(1, engine.rerank("q", listOf("a")).size)
            assertEquals(listOf(POOLING_RANK, -1), bridge.contexts.items.drop(1).map { it.pooling }, "both are reused")
            assertEquals(listOf(1, 1), bridge.contexts.items.drop(1).map { it.maxSequences })
            val before = bridge.loraSets.items.size
            assertEquals(3, before, "set on every context")
            engine.setLoraScales(listOf(1f))
            assertEquals(3, bridge.loraSets.items.size - before, "and updated on every one")
            assertEquals(2, engine.rerank("q", listOf("a", "b")).size)
            assertEquals(3, bridge.contexts.items.last().maxSequences, "grown for a batch")
            assertEquals(3, bridge.live.values.count { it == "context" }, "the smaller one is freed")
        }
        awaitCondition { bridge.live.isEmpty() }
    }

    @Test
    fun invalidCallsFailBeforeAnythingIsScored() = runTest {
        val bridge = reranker()
        openTestEngine(bridge, contextConfig = config).use { engine ->
            val error = assertFailsWith<InvalidInputException> { engine.rerank("q", listOf("a", "x".repeat(10))) }
            assertTrue("documents[1]" in error.message.orEmpty(), error.message)
            assertFailsWith<InvalidInputException> { engine.rerank("q", listOf("a"), topN = 0) }
            assertTrue(bridge.embedBatches.items.isEmpty())
        }
        // The fake model was trained with 512 positions: a larger context does not admit longer pairs.
        val large = reranker()
        openTestEngine(large, contextConfig = config.copy(embeddingContextLength = 1024)).use { engine ->
            assertEquals(1, engine.rerank("q", listOf("x".repeat(509))).size)
            assertFailsWith<InvalidInputException> { engine.rerank("q", listOf("x".repeat(510))) }
        }
        val other = FakeLlamaBridge()
        openTestEngine(other, contextConfig = config).use { engine ->
            assertEquals(false, engine.modelInfo.isReranker)
            for (documents in listOf(listOf("a"), emptyList())) {
                val unsupported = assertFailsWith<InvalidInputException> { engine.rerank("q", documents) }
                assertTrue("isReranker" in unsupported.message.orEmpty(), unsupported.message)
            }
        }
    }

    @Test
    fun aFailedBatchFailsTheCallAndTheEngineStaysUsable() = runTest {
        val bridge = reranker()
        openTestEngine(bridge, contextConfig = config).use { engine ->
            bridge.decodeStatusQueue.add(LlamaStatus.NATIVE_FAILURE)
            assertFailsWith<NativeFailureException> { engine.rerank("q", List(6) { "a" }) }
            assertEquals(1, bridge.embedBatches.items.size, "no batch after the failed one")
            assertEquals(6, engine.rerank("q", List(6) { "a" }).size)
        }
    }

    @Test
    fun abortCancellationAndCloseStopTheRunningBatch() = runTest {
        val bridge = reranker()
        val engine = openTestEngine(bridge, contextConfig = config)
        bridge.gate.blocking = true
        fun start() = async(Dispatchers.Default) { runCatching { engine.rerank("q", List(9) { "a" }) } }

        val aborted = start()
        awaitCondition { bridge.gate.running == 1 }
        assertTrue(engine.abortActiveGeneration())
        assertIs<InferenceCancelledException>(aborted.await().exceptionOrNull())

        val cancelled = launch(Dispatchers.Default) {
            assertFailsWith<CancellationException> { engine.rerank("q", List(9) { "a" }) }
        }
        awaitCondition { bridge.gate.running == 1 }
        cancelled.cancelAndJoin()
        assertEquals(2, bridge.embedBatches.items.size, "one batch per call")

        val closed = start()
        awaitCondition { bridge.gate.running == 1 }
        engine.closeAndAwait()
        assertIs<InferenceCancelledException>(closed.await().exceptionOrNull())
        assertFailsWith<IllegalStateException> { engine.rerank("q", emptyList()) }
    }
}
