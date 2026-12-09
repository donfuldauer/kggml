package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.NativeFailureException
import com.donfuldauer.kggml.testing.awaitCondition
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.test.runTest

/** [LlamaEngine.score] (#347) over the fake bridge: arguments, rows, the session it leaves, failures and abort. */
class LlamaScoreTest {
    @Test
    fun scoresEveryRowAndReplacesTheSession() = runTest {
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("z"))
        openTestEngine(bridge).use { engine ->
            engine.generateText("hello", GenerationOptions.GREEDY)
            val tokens = intArrayOf(FakeLlamaBridge.BOS, 10, 11, 12, 13)
            val queries = List(3) { row -> intArrayOf(row, 100 + row) }
            val scores = engine.score(tokens, firstScored = 3, topK = 2, queries = queries)

            val call = bridge.scores.items.single()
            assertEquals(tokens.toList(), call.tokens)
            assertEquals(3, call.firstScored)
            assertEquals(2, call.topK)
            assertEquals(listOf(0, 100, 1, 101, 2, 102), call.queries)
            assertEquals(2, call.queriesPerRow)

            assertEquals(3, scores.rows)
            assertEquals(3, scores.firstScored)
            assertEquals(2, scores.topK)
            assertEquals(2, scores.queriesPerRow)
            assertEquals(fakeLogProbability(0, 12), scores.tokenLogProbabilities[0])
            assertEquals(fakeLogProbability(1, 13), scores.tokenLogProbabilities[1])
            assertTrue(scores.tokenLogProbabilities[2].isNaN(), "the last row has no following token")
            for (row in 0 until scores.rows) {
                val top = scores.topTokens(row)
                assertEquals(2, top.size)
                assertTrue(top.all { (it + row) % 5 == 0 }, "most likely fake tokens first")
                assertTrue(top[0] < top[1], "equal log-probabilities: lower id first")
                assertContentEquals(top.map { fakeLogProbability(row, it) }.toFloatArray(), scores.topLogProbabilities(row))
                assertContentEquals(queries[row].map { fakeLogProbability(row, it) }.toFloatArray(), scores.queryLogProbabilities(row))
            }
            assertFailsWith<IndexOutOfBoundsException> { scores.topTokens(3) }
            assertFailsWith<IndexOutOfBoundsException> { scores.queryLogProbabilities(-1) }

            // The session now holds the scored tokens: a prompt starting with them only evaluates the rest.
            assertEquals(tokens.size, engine.sessionTokenCount)
        }
    }

    @Test
    fun defaultsScoreFromTheSecondTokenWithoutTopTokensOrQueries() = runTest {
        val bridge = FakeLlamaBridge()
        openTestEngine(bridge).use { engine ->
            val scores = engine.score(intArrayOf(1, 2, 3))
            assertEquals(3, scores.rows)
            assertEquals(0, scores.topTokens(0).size)
            assertEquals(0, scores.queryLogProbabilities(2).size)
            val call = bridge.scores.items.single()
            assertEquals(1, call.firstScored)
            assertEquals(0, call.topK)
            assertEquals(0, call.queriesPerRow)
        }
    }

    @Test
    fun rejectsInvalidArgumentsBeforeNativeCode() = runTest {
        val bridge = FakeLlamaBridge(vocab = 300, contextSize = 64)
        openTestEngine(bridge).use { engine ->
            val tokens = intArrayOf(1, 2, 3, 4)
            val invalid = listOf<suspend () -> Unit>(
                { engine.score(IntArray(0)) },
                { engine.score(IntArray(engine.contextLength + 1) { 1 }) },
                { engine.score(tokens, firstScored = 0) },
                { engine.score(tokens, firstScored = 5) },
                { engine.score(tokens, topK = -1) },
                { engine.score(tokens, topK = 301) },
                { engine.score(intArrayOf(1, 300)) },
                { engine.score(intArrayOf(1, -1)) },
                { engine.score(tokens, firstScored = 4, queries = listOf(intArrayOf(1))) }, // 1 row, 1 query row: valid below
                { engine.score(tokens, firstScored = 3, queries = listOf(intArrayOf(1))) },
                { engine.score(tokens, firstScored = 4, queries = listOf(intArrayOf(1, 2), intArrayOf(3))) },
                { engine.score(tokens, firstScored = 3, queries = listOf(intArrayOf(1, 2), intArrayOf(3))) },
                { engine.score(tokens, firstScored = 4, queries = listOf(intArrayOf(300))) },
            )
            invalid.forEachIndexed { i, call ->
                if (i == 8) {
                    call() // the valid case among them
                } else {
                    assertFailsWith<InvalidInputException>("case $i") { call() }
                }
            }
            assertEquals(1, bridge.scores.items.size, "only the valid call reached native code")
            engine.score(tokens, topK = 300) // the whole vocabulary
        }
    }

    @Test
    fun rejectsOutputsTooLargeForAnArray() {
        val info = LlamaModelInfo("big", 70_000, 0, 0, 0, 0, 0, -1, -1, false)
        val tokens = IntArray(40_000) { 1 }
        // 40 000 rows x 60 000 top tokens = 2.4e9 values: more than an IntArray holds (the product would wrap).
        assertTrue(info.scoringError(tokens, 1, 60_000, emptyList(), contextLength = 50_000)!!.contains("too many"))
        val row = IntArray(60_000)
        val queries = List(40_000) { row } // one shared row: the check needs only the sizes
        assertTrue(info.scoringError(tokens, 1, 0, queries, contextLength = 50_000)!!.contains("too many"))
        assertEquals(null, info.scoringError(tokens, 1, 50_000, emptyList(), contextLength = 50_000))
    }

    @Test
    fun aFailedScoreReportsItsOwnDiagnostic() = runTest {
        val bridge = FakeLlamaBridge()
        openTestEngine(bridge).use { engine ->
            bridge.onDecode = { b, _, _ ->
                b.lastErrorText = "score went wrong"
                LlamaStatus.NATIVE_FAILURE
            }
            val failure = assertFailsWith<NativeFailureException> { engine.score(intArrayOf(1, 2, 3)) }
            assertTrue(failure.message!!.contains("score went wrong"), failure.message)
        }
    }

    @Test
    fun aFailedScoreLeavesAnEmptySession() = runTest {
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("z"))
        openTestEngine(bridge).use { engine ->
            engine.generateText("hello", GenerationOptions.GREEDY)
            bridge.onDecode = { _, _, _ -> LlamaStatus.NATIVE_FAILURE }
            assertFailsWith<NativeFailureException> { engine.score(intArrayOf(1, 2, 3)) }
            assertEquals(0, engine.sessionTokenCount)
            bridge.onDecode = { _, _, _ -> LlamaStatus.OK }
            assertEquals(3, engine.score(intArrayOf(1, 2, 3)).rows)
        }
    }

    @Test
    fun cancellingTheCallerAbortsTheNativeScore() = runTest {
        val bridge = FakeLlamaBridge()
        bridge.onDecode = { b, ctx, _ ->
            // Block like a long evaluation until the abort callback would fire.
            while (!b.abortRequested(ctx)) { /* spin */ }
            LlamaStatus.CANCELLED
        }
        openTestEngine(bridge).use { engine ->
            val call = async(Dispatchers.Default) { engine.score(intArrayOf(1, 2, 3)) }
            awaitCondition { bridge.scores.items.isNotEmpty() }
            call.cancelAndJoin()
            assertEquals(0, engine.sessionTokenCount)
            bridge.onDecode = { _, _, _ -> LlamaStatus.OK }
            assertEquals(3, engine.score(intArrayOf(1, 2, 3)).rows, "the engine stays usable")
        }
    }
}
