package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.NativeFailureException
import com.donfuldauer.kggml.core.StopReason
import com.donfuldauer.kggml.core.TokenEvent
import com.donfuldauer.kggml.testing.awaitCondition
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.seconds
import kotlin.time.TestTimeSource
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.buffer
import kotlinx.coroutines.flow.onEach
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.TestResult
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest

/** `generateBatch` / `generateContinuations` (#421) on the fake bridge: scheduling, sharing, stop rules and failures. */
@OptIn(ExperimentalKggmlApi::class)
class LlamaGenerateBatchTest {
    private val config = LlamaContextConfig(contextLength = 64, batchSize = 8, maxSequences = 3)

    private fun tokens(text: String) = FakeLlamaBridge.tokensOf(text)

    /** A short timeout of its own, so a hang fails quickly on every platform. */
    private fun batchTest(block: suspend TestScope.() -> Unit): TestResult = runTest(timeout = 20.seconds, testBody = block)

    /** Sampler `i` of [bridge] generates `texts[i % texts.size]`. */
    private fun FakeLlamaBridge.answers(vararg texts: String) = apply { sequences.scriptOf = { tokens(texts[it % texts.size]) } }

    private suspend fun LlamaEngine.events(prompts: List<String>, options: GenerationOptions = GenerationOptions.DEFAULT) =
        generateBatch(prompts, options).toList()

    private fun List<BatchTokenEvent>.of(sequence: Int): List<TokenEvent> = filter { it.sequence == sequence }.map { it.event }

    @Test
    fun everySequenceGetsItsOwnAnswerFromSharedDecodes() = batchTest {
        val bridge = FakeLlamaBridge().answers("xyz", "u", "vw")
        openTestEngine(bridge, contextConfig = config).use { engine ->
            val results = engine.generateTextBatch(listOf("a", "bc", "d"))
            assertEquals(listOf("xyz", "u", "vw"), results.map { it.text })
            assertTrue(results.all { it.stopReason == StopReason.END_OF_GENERATION })
            assertEquals(3, bridge.contexts.items.single().maxSequences)
            val batches = bridge.sequences.batches.items
            // The prompts in one batch (BOS + text), an output after each; then one token per unfinished sequence.
            val prompts = listOf("a", "bc", "d").flatMapIndexed { seq, text ->
                val prompt = listOf(FakeLlamaBridge.BOS) + tokens(text)
                prompt.mapIndexed { i, token -> Triple(seq, token, i == prompt.lastIndex) }
            }
            assertEquals(prompts, batches[0])
            assertEquals(listOf("x", "u", "v").mapIndexed { seq, t -> Triple(seq, tokens(t).single(), true) }, batches[1])
            assertEquals(listOf(0 to "y", 2 to "w").map { (seq, t) -> Triple(seq, tokens(t).single(), true) }, batches[2])
            assertEquals(4, batches.size)
            // Outputs are numbered per decode: once sequence 1 ended, sequence 2 reads output 1.
            assertEquals(listOf(0 to 0, 1 to 1, 2 to 2, 0 to 0, 1 to 1, 2 to 2, 0 to 0, 2 to 1, 0 to 0), bridge.sequences.samples.items)
            assertTrue(bridge.sequences.copies.items.isEmpty(), "a BOS alone is not worth sharing")
            assertEquals(0, bridge.live.values.count { it == "sampler" })
        }
        awaitCondition { bridge.live.isEmpty() }
    }

    @Test
    fun theSessionIsReplacedAndEmptyAfterwards() = batchTest {
        val bridge = FakeLlamaBridge(script = tokens("x"))
        openTestEngine(bridge, contextConfig = config).use { engine ->
            val _ = engine.generateText("abc")
            assertEquals(5, engine.sessionTokenCount)
            assertFailsWith<InvalidInputException> { engine.generateTextBatch(listOf("a", "b".repeat(80))) }
            assertEquals(5, engine.sessionTokenCount, "a rejected batch leaves the session alone")
            assertEquals(2, engine.generateTextBatch(listOf("a", "b")).size)
            assertEquals(0, engine.sessionTokenCount)
            val context = bridge.live.entries.single { it.value == "context" }.key
            assertEquals(0, bridge.sequences.usedCells(context))
            assertEquals("x", engine.generateText("abc").text, "single generations work as before")
        }
    }

    @Test
    fun continuationsEvaluateThePromptOnce() = batchTest {
        val bridge = FakeLlamaBridge().answers("p", "qr", "s")
        openTestEngine(bridge, contextConfig = config).use { engine ->
            val results = engine.generateTextContinuations("hello", 3, GenerationOptions(seed = GenerationOptions.MAX_SEED - 1))
            assertEquals(listOf("p", "qr", "s"), results.map { it.text })
            assertEquals(listOf(FakeLlamaBridge.BOS) + tokens("hello"), bridge.decodes.items.single().tokens)
            assertEquals(listOf(0 to 1, 0 to 2), bridge.sequences.copies.items)
            assertEquals(listOf(0 to 0, 1 to 0, 2 to 0), bridge.sequences.samples.items.take(3), "all sample from the one output")
            assertEquals(3, bridge.sequences.batches.items[0].size, "no prompt token is evaluated again")
            // Seeds advance per sequence and wrap before llama.cpp's "random" sentinel.
            assertEquals(listOf(0xFFFFFFFDL.toInt(), 0xFFFFFFFEL.toInt(), 0), bridge.samplers.items.map { it.seed })
            assertEquals(listOf(6, 0, 0), results.map { assertNotNull(it.timings).promptTokens })
            assertEquals(1, bridge.textTokenizes.items.size)
        }
    }

    @Test
    fun aLongCommonPrefixIsSharedAndTheRestEvaluatedPerSequence() = batchTest {
        val bridge = FakeLlamaBridge().answers("x")
        openTestEngine(bridge, contextConfig = config).use { engine ->
            val system = "s".repeat(20)
            val results = engine.generateTextBatch(listOf(system + "ab", system, system + "c"))
            // The second prompt is the prefix itself: its last token is left for its own output.
            assertEquals(20, bridge.decodes.items.single().tokens.size)
            assertEquals(listOf(23, 1, 2), results.map { assertNotNull(it.timings).promptTokens })
            assertEquals(6, bridge.sequences.batches.items[0].size)
        }
        assertEquals(0, sharedPrefix(listOf(IntArray(MIN_SHARED_PREFIX), IntArray(MIN_SHARED_PREFIX + 1))))
        assertEquals(16, sharedPrefix(listOf(IntArray(MIN_SHARED_PREFIX + 1), IntArray(MIN_SHARED_PREFIX + 2))))
        assertEquals(3, sharedPrefix(List(2) { IntArray(3) }), "equal prompts always")
        assertEquals(1, sharedPrefix(listOf(IntArray(1))))
    }

    @Test
    fun shortPromptsAnswerWhileALongOneIsStillRead() = batchTest {
        val bridge = FakeLlamaBridge().answers("uvwxyz", "k")
        openTestEngine(bridge, contextConfig = config).use { engine ->
            val events = engine.events(listOf("a", "b".repeat(20)))
            assertTrue(bridge.sequences.batches.items.all { it.size <= 8 }, "at most batchSize tokens")
            val firstLong = events.indexOfFirst { it.sequence == 1 }
            assertTrue(events.take(firstLong).size >= 2, "$events")
            assertEquals("uvwxyz", events.of(0).filterIsInstance<TokenEvent.Token>().joinToString("") { it.text })
            assertEquals("k", events.of(1).filterIsInstance<TokenEvent.Token>().joinToString("") { it.text })
            assertEquals(listOf(0, 1, 2, 3, 4, 5), events.of(0).filterIsInstance<TokenEvent.Token>().map { it.index })
            assertTrue((0..1).all { events.of(it).last() is TokenEvent.Completed })
        }
    }

    @Test
    fun stopRulesApplyPerSequence() = batchTest {
        val bridge = FakeLlamaBridge().answers("a#bc", "abcdef", "é")
        openTestEngine(bridge, contextConfig = config).use { engine ->
            val results = engine.generateTextBatch(
                listOf("1", "2", "3"),
                GenerationOptions(maxTokens = 4, stopSequences = listOf("#"), sampler = SamplerOptions(topLogprobs = 2)),
            )
            assertEquals(listOf("a#", "abcd", "é"), results.map { it.text })
            assertEquals(
                listOf(StopReason.STOP_SEQUENCE, StopReason.MAX_TOKENS, StopReason.END_OF_GENERATION),
                results.map { it.stopReason },
            )
            assertEquals(listOf(2, 4, 2), results.map { it.logprobs?.size })
        }
    }

    @Test
    fun aFullContextStopsTheHighestSequencesAndGivesTheirSpaceToTheOthers() = batchTest {
        val endless = "z".repeat(100)
        val bridge = FakeLlamaBridge().answers(endless)
        openTestEngine(bridge, contextConfig = config).use { engine ->
            val results = engine.generateTextBatch(listOf("aaa", "bbb", "ccc"), GenerationOptions(maxTokens = GenerationOptions.UNLIMITED))
            assertTrue(results.all { it.stopReason == StopReason.CONTEXT_FULL })
            // 3 x 4 prompt tokens leave 52 cells, about 17 for each before the first one has to stop.
            val counts = results.map { it.tokens.size }
            assertTrue(counts[2] in 17..18, "$counts")
            assertTrue(counts[0] > counts[1] && counts[1] > counts[2], "$counts")
            assertEquals(64 - 4 + 1, counts[0], "the last one uses the whole context, as alone")
        }
    }

    @Test
    fun aSequenceStopsAtTheModelsPositionsWhileTheOthersGoOn() = batchTest {
        val bridge = FakeLlamaBridge(maxPositions = 12).answers("x".repeat(30), "y".repeat(5), "z".repeat(30))
        openTestEngine(bridge, contextConfig = config).use { engine ->
            assertEquals(12, engine.contextLength)
            val results = engine.generateTextBatch(listOf("abcdefgh", "a", "ab"))
            assertEquals(
                listOf(StopReason.CONTEXT_FULL, StopReason.END_OF_GENERATION, StopReason.CONTEXT_FULL),
                results.map {
                    it.stopReason
                },
            )
            // 12 positions: BOS, the prompt and the decoded tokens; the last token is emitted but not decoded.
            assertEquals(listOf(4, 5, 10), results.map { it.tokens.size })
            val error = assertFailsWith<InvalidInputException> { engine.generateTextBatch(listOf("a", "b".repeat(11))) }
            assertTrue("prompts[1]" in error.message.orEmpty(), error.message)
        }
    }

    @Test
    fun aSamplingFailureEndsOnlyItsSequence() = batchTest {
        val bridge = FakeLlamaBridge().answers("abc")
        bridge.sequences.sampleStatus = { sampler, i -> if (sampler == 1 && i == 1) LlamaStatus.NATIVE_FAILURE else LlamaStatus.OK }
        openTestEngine(bridge, contextConfig = config).use { engine ->
            val events = engine.events(listOf("1", "2", "3"))
            for (sequence in listOf(0, 2)) assertIs<TokenEvent.Completed>(events.of(sequence).last())
            val failed = events.of(1)
            assertEquals(2, failed.size)
            assertIs<NativeFailureException>(assertIs<TokenEvent.Error>(failed.last()).exception)
        }
    }

    @Test
    fun aFailedDecodeEndsEveryUnfinishedSequenceAndTheEngineStaysUsable() = batchTest {
        val bridge = FakeLlamaBridge().answers("", "é", "abc")
        openTestEngine(bridge, contextConfig = config).use { engine ->
            var decodes = 0
            bridge.onDecode = { _, _, _ -> if (++decodes == 2) LlamaStatus.NATIVE_FAILURE else LlamaStatus.OK }
            val events = engine.events(listOf("1", "2", "3"))
            assertIs<TokenEvent.Completed>(events.of(0).single())
            // The held first byte of "é" is flushed before the error, as in a single generation.
            assertEquals("\uFFFD", assertIs<TokenEvent.Token>(events.of(1).first()).text)
            for (sequence in 1..2) {
                assertEquals(2, events.of(sequence).size)
                assertIs<NativeFailureException>(assertIs<TokenEvent.Error>(events.of(sequence).last()).exception)
            }
            bridge.onDecode = { _, _, _ -> LlamaStatus.OK }
            assertEquals(2, engine.generateTextBatch(listOf("a", "b")).size)
        }
    }

    @Test
    fun invalidCallsAreRejected() = batchTest {
        val bridge = FakeLlamaBridge()
        openTestEngine(bridge, contextConfig = config).use { engine ->
            assertFailsWith<IllegalArgumentException> { engine.generateBatch(List(4) { "a" }) }
            assertFailsWith<IllegalArgumentException> { engine.generateContinuations("a", 4) }
            assertFailsWith<IllegalArgumentException> { engine.generateContinuations("a", 0) }
            assertFailsWith<IllegalArgumentException> { engine.generateContinuations("a", Int.MAX_VALUE) }
            assertTrue(engine.events(emptyList()).isEmpty())
            assertEquals(emptyList(), engine.generateTextBatch(emptyList()))
            // Together the prompts and one token each must fit, although each would alone.
            val events = engine.events(listOf("a".repeat(30), "b".repeat(31)))
            assertEquals(2, events.size)
            for (sequence in 0..1) {
                val error = assertIs<InvalidInputException>(assertIs<TokenEvent.Error>(events.of(sequence).single()).exception)
                assertTrue("63 tokens" in error.message.orEmpty(), error.message)
            }
            val empty = engine.events(listOf("a", ""), GenerationOptions(addSpecialTokens = false))
            assertTrue("prompts[1]" in assertIs<TokenEvent.Error>(empty.first().event).exception.message.orEmpty())
            bridge.samplerStatus = LlamaStatus.INVALID_ARGUMENT
            assertEquals(2, engine.events(listOf("a", "b")).count { it.event is TokenEvent.Error })
            assertTrue(bridge.sequences.batches.items.isEmpty() && bridge.decodes.items.isEmpty())
        }
        for (invalid in listOf(0, LlamaContextConfig.MAX_SEQUENCES + 1)) {
            assertFailsWith<IllegalArgumentException> { LlamaContextConfig(maxSequences = invalid) }
        }
        assertFailsWith<IllegalArgumentException> { LlamaContextConfig(batchSize = 4, maxSequences = 5) }
        assertFailsWith<IllegalArgumentException> { LlamaContextConfig(maxOutputs = 1, maxSequences = 2) }
        assertFailsWith<IllegalArgumentException> {
            openTestEngine(bridge, contextConfig = config, options = LlamaEngineOptions(draftModel = LlamaDraftModel("/models/draft.gguf")))
        }
    }

    @Test
    fun everySequenceTimesTheDecodesItShares() = batchTest {
        val time = TestTimeSource()
        val bridge = FakeLlamaBridge(
            onDecode = { _, _, _ ->
                time += 1.seconds
                LlamaStatus.OK
            },
        ).answers("ab")
        openTestEngine(bridge, contextConfig = config, timeSource = time).use { engine ->
            val completed = engine.events(listOf("1", "2")).mapNotNull { it.event as? TokenEvent.Completed }
            for (event in completed) {
                val timings = assertNotNull(event.timings)
                assertEquals(1000.0, timings.promptMs)
                assertEquals(3000.0, timings.totalMs)
                assertEquals(2, timings.promptTokens)
                assertEquals(2, timings.generatedTokens)
            }
            assertEquals(2, completed.size)
        }
    }

    @Test
    fun aSlowCollectorDoesNotCountInAnySequencesTimings() = batchTest {
        val time = TestTimeSource()
        val work = WorkClock(time)
        val events = Channel<BatchTokenEvent>(Channel.RENDEZVOUS)
        val sequences = List(2) { BatchSequence(it, events, work) }
        time += 1.seconds
        val sending = launch { sequences[0].sink.send(TokenEvent.Completed(0, StopReason.MAX_TOKENS), sequences[0].clock) }
        runCurrent()
        assertTrue(sending.isActive) // suspended until the event is received
        time += 10.seconds
        assertEquals(0, events.receive().sequence)
        sending.join()
        for (sequence in sequences) assertEquals(1000.0, sequence.clock.timings(0).totalMs)
    }

    @Test
    fun anAbortBetweenTheLastTokensOfTwoSequencesEndsTheSecondWithCancelled() = batchTest {
        val fake = FakeLlamaBridge().answers("ab")
        lateinit var engine: LlamaEngine
        val bridge = object : NativeLlamaBridge by fake {
            override fun samplerSample(sampler: Long, context: Long, output: Int): RawIntResult {
                assertTrue(engine.abortActiveGeneration()) // no decode follows that would notice it
                return fake.samplerSample(sampler, context, output)
            }
        }
        engine = openTestEngine(bridge, contextConfig = config)
        engine.use {
            val events = engine.events(listOf("1", "2"), GenerationOptions(maxTokens = 1))
            assertEquals(StopReason.MAX_TOKENS, assertIs<TokenEvent.Completed>(events.of(0).last()).stopReason)
            assertIs<InferenceCancelledException>(assertIs<TokenEvent.Error>(events.of(1).single()).exception)
        }
    }

    @Test
    fun abortEndsEverySequenceWithCancelled() = batchTest {
        val bridge = FakeLlamaBridge().answers("abcdef")
        openTestEngine(bridge, contextConfig = config).use { engine ->
            bridge.gate.blocking = true
            val events = async(Dispatchers.Default) { engine.events(listOf("1", "2")) }
            awaitCondition { bridge.gate.running == 1 }
            assertTrue(engine.abortActiveGeneration())
            val errors = events.await()
            assertEquals(listOf(0, 1), errors.map { it.sequence })
            for (e in errors) assertIs<InferenceCancelledException>(assertIs<TokenEvent.Error>(e.event).exception)
            bridge.gate.blocking = false
            assertContentEquals(tokens("abcdef").toIntArray(), engine.generateTextBatch(listOf("1"))[0].tokens)
        }
    }

    @Test
    fun cancellationAndCloseStopTheBatchAndFreeEverySamplerOnce() = batchTest {
        val bridge = FakeLlamaBridge().answers("abcdef")
        val engine = openTestEngine(bridge, contextConfig = config)
        bridge.gate.blocking = true
        val cancelled = launch(Dispatchers.Default) { engine.generateBatch(listOf("1", "2")).collect {} }
        awaitCondition { bridge.gate.running == 1 }
        cancelled.cancelAndJoin()
        awaitCondition { bridge.live.values.none { it == "sampler" } }
        bridge.gate.blocking = false

        // Closed while an event is being delivered: the flow ends with one error per unfinished sequence.
        val events = engine.generateBatch(listOf("1", "2", "3"))
            .buffer(Channel.RENDEZVOUS) // else the whole batch could be over before the first event is collected
            .onEach { if (!engine.isClosed) engine.close() }
            .toList()
        for (sequence in 0..2) {
            assertIs<InferenceCancelledException>(assertIs<TokenEvent.Error>(events.of(sequence).last()).exception)
        }
        engine.closeAndAwait()
        assertTrue(bridge.live.isEmpty(), "${bridge.live}")
        assertFailsWith<IllegalStateException> { engine.generateBatch(listOf("1")) }
    }
}
