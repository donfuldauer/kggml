package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.StopReason
import com.donfuldauer.kggml.core.TokenEvent
import com.donfuldauer.kggml.testing.FakeBackendDiagnostics
import com.donfuldauer.kggml.testing.awaitCondition
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.take
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout

/** Context shifting (#290) of [LlamaEngine.generate] and [LlamaEngine.chat] against [FakeLlamaBridge]. */
class LlamaContextShiftTest {
    private val x = FakeLlamaBridge.tokensOf("x").single()
    private val greedy = GenerationOptions.GREEDY

    private suspend fun Flow<TokenEvent>.events(): List<TokenEvent> =
        withContext(Dispatchers.Default) { withTimeout(10.seconds) { toList() } }

    private fun List<TokenEvent>.completed(): TokenEvent.Completed = assertIs<TokenEvent.Completed>(last())

    private fun List<TokenEvent>.tokens(): Int = count { it is TokenEvent.Token }

    /** A bridge that generates [count] `x` tokens and records the largest KV-cache length any decode left behind. */
    private fun shiftingBridge(
        count: Int = 200,
        contextSize: Int = 64,
    ) = FakeLlamaBridge(script = List(count) { x }, contextSize = contextSize)

    private suspend fun LlamaEngine.sessionTokens(): List<Int> = SessionCodec.decode(saveSession()).tokens.toList()

    // ---- public type and arithmetic --------------------------------------------------------------------------

    @Test
    fun contextShiftValidatesItsArguments() {
        assertFailsWith<IllegalArgumentException> { ContextShift(keepTokens = -2) }
        assertFailsWith<IllegalArgumentException> { ContextShift(discardFraction = 0f) }
        assertFailsWith<IllegalArgumentException> { ContextShift(discardFraction = 1f) }
        assertFailsWith<IllegalArgumentException> { ContextShift(discardFraction = Float.NaN) }
        assertEquals(ContextShift(0, 0.5f), ContextShift.DEFAULT)
        assertEquals(-1, ContextShift(keepTokens = ContextShift.KEEP_PROMPT).keepTokens)
        assertNull(ChatOptions.DEFAULT.contextShift)
    }

    @Test
    fun shiftArithmeticFollowsLlamaServer() {
        // keep BOS, discard half of the rest.
        assertEquals(ShiftPlan(1, 31), tokenShiftPlan(length = 64, keep = 1, bos = 1, fraction = 0.5f, maxKeep = serverMaxKeep(64)))
        // keep is clamped to [bos, n_ctx - 4].
        assertEquals(ShiftPlan(60, 2), tokenShiftPlan(64, keep = 100, bos = 1, fraction = 0.5f, maxKeep = serverMaxKeep(64)))
        assertEquals(ShiftPlan(1, 31), tokenShiftPlan(64, keep = 0, bos = 1, fraction = 0.5f, maxKeep = serverMaxKeep(64)))
        assertEquals(ShiftPlan(0, 32), tokenShiftPlan(64, keep = 0, bos = 0, fraction = 0.5f, maxKeep = serverMaxKeep(64)))
        // At least 1, at most n_left - 1 discarded.
        assertEquals(ShiftPlan(1, 1), tokenShiftPlan(64, keep = 1, bos = 1, fraction = 0.001f, maxKeep = serverMaxKeep(64)))
        assertEquals(ShiftPlan(1, 62), tokenShiftPlan(64, keep = 1, bos = 1, fraction = 0.999f, maxKeep = serverMaxKeep(64)))
        // Fewer than 2 discardable positions: no shift.
        assertNull(tokenShiftPlan(61, keep = 60, bos = 1, fraction = 0.5f, maxKeep = serverMaxKeep(64)))
        assertEquals(6, ContextShift(keepTokens = ContextShift.KEEP_PROMPT).keepFor(promptLength = 6, bos = 1))
        assertEquals(6, ContextShift(keepTokens = 5).keepFor(promptLength = 100, bos = 1))
        assertEquals(5, ContextShift(keepTokens = 5).keepFor(promptLength = 100, bos = 0))
        // No overflow: Int.MAX_VALUE tokens after BOS clamp like any large value.
        val huge = ContextShift(keepTokens = Int.MAX_VALUE).keepFor(promptLength = 3, bos = 1)
        assertEquals(ShiftPlan(60, 2), tokenShiftPlan(64, keep = huge, bos = 1, fraction = 0.5f, maxKeep = serverMaxKeep(64)))
        // A chat's protected prompt is never clamped: with fewer than 2 positions after it there is no shift.
        assertNull(tokenShiftPlan(64, keep = 63, bos = 1, fraction = 0.5f, maxKeep = Int.MAX_VALUE))
        assertEquals(ShiftPlan(61, 1), tokenShiftPlan(64, keep = 61, bos = 1, fraction = 0.5f, maxKeep = Int.MAX_VALUE))
    }

    // ---- generate ----------------------------------------------------------------------------------------------

    @Test
    fun shiftingGenerationRunsPastTheContextWhileThePlainOneStops() = runTest {
        val bridge = shiftingBridge()
        var largest = 0
        bridge.onDecode = { b, ctx, _ ->
            largest = maxOf(largest, b.kvLength(ctx))
            LlamaStatus.OK
        }
        openTestEngine(bridge).use { engine ->
            assertTrue(engine.supportsContextShift)
            val options = greedy.copy(maxTokens = 200)
            val shifted = engine.generate("hi", options, ContextShift()).events()
            assertEquals(StopReason.MAX_TOKENS, shifted.completed().stopReason)
            assertEquals(200, shifted.tokens())
            assertEquals((0 until 200).toList(), shifted.filterIsInstance<TokenEvent.Token>().map { it.index })
            assertTrue(largest <= 64, "the KV cache never exceeds the context ($largest)")
            assertTrue(engine.sessionTokenCount <= 64)
            assertTrue(bridge.shifts.items.isNotEmpty())
            assertTrue(bridge.shifts.items.all { it.keep == 1 && it.discard == 31 && it.seqId == 0 }, "${bridge.shifts.items}")
            assertEquals(bridge.kvLength(bridge.decodes.items.last().context), engine.sessionTokenCount)
            assertEquals(FakeLlamaBridge.BOS, engine.sessionTokens().first(), "BOS is always kept")

            bridge.script = List(200) { x }
            val plain = engine.generate("hi", options).events()
            assertEquals(StopReason.CONTEXT_FULL, plain.completed().stopReason)
            assertEquals(62, plain.tokens()) // 3 prompt tokens and 61 decoded ones fill the 64 positions; the 62nd stops
        }
    }

    @Test
    fun theLastRequestedTokenInAFullContextEndsWithMaxTokensWithoutAShift() = runTest {
        // 3 prompt tokens and 61 decoded ones fill the 64 positions; the 62nd token is the last one requested.
        val options = greedy.copy(maxTokens = 62)
        for (shift in listOf(null, ContextShift())) {
            val bridge = shiftingBridge()
            openTestEngine(bridge).use { engine ->
                val events = (if (shift == null) engine.generate("hi", options) else engine.generate("hi", options, shift)).events()
                assertEquals(62, events.tokens())
                assertEquals(StopReason.MAX_TOKENS, events.completed().stopReason, "$shift")
                assertEquals(emptyList(), bridge.shifts.items)
            }
        }
    }

    @Test
    fun keepTokensAndKeepPromptKeepTheStartOfTheSession() = runTest {
        val prompt = listOf(FakeLlamaBridge.BOS) + FakeLlamaBridge.tokensOf("hello")
        for ((shift, keep) in listOf(ContextShift(keepTokens = 3) to 4, ContextShift(keepTokens = ContextShift.KEEP_PROMPT) to 6)) {
            val bridge = shiftingBridge()
            openTestEngine(bridge).use { engine ->
                val result = engine.generateText("hello", greedy.copy(maxTokens = 100), shift)
                assertEquals(StopReason.MAX_TOKENS, result.stopReason)
                assertTrue(bridge.shifts.items.all { it.keep == keep }, "$shift: ${bridge.shifts.items}")
                assertEquals((64 - keep) / 2, bridge.shifts.items.first().discard)
                assertEquals(prompt.take(keep), engine.sessionTokens().take(keep))
            }
        }
    }

    @Test
    fun noFreeKvSlotShiftsAndRetriesTheTokenOnce() = runTest {
        val bridge = shiftingBridge(count = 20)
        openTestEngine(bridge).use { engine ->
            var armed = true
            bridge.onDecode = { b, _, pos0 ->
                if (pos0 == 10 && armed) b.decodeStatusQueue.addLast(LlamaStatus.BUFFER_TOO_SMALL)
                if (pos0 == 10) armed = false
                LlamaStatus.OK
            }
            val result = engine.generateText("hi", greedy.copy(maxTokens = 20), ContextShift())
            assertEquals(StopReason.MAX_TOKENS, result.stopReason)
            assertEquals(ShiftCall(bridge.decodes.items.first().context, 0, 1, 5), bridge.shifts.items.single())

            // A second BUFFER_TOO_SMALL after the shift ends the generation.
            bridge.script = List(20) { x }
            armed = true
            bridge.onDecode = { b, _, pos0 ->
                if (pos0 == 10 && armed) repeat(2) { b.decodeStatusQueue.addLast(LlamaStatus.BUFFER_TOO_SMALL) }
                if (pos0 == 10) armed = false
                LlamaStatus.OK
            }
            val full = engine.generate("hi", greedy.copy(maxTokens = 20), ContextShift()).events()
            assertEquals(StopReason.CONTEXT_FULL, full.completed().stopReason)
            assertEquals(2, bridge.shifts.items.size)
            assertEquals(bridge.kvLength(bridge.decodes.items.last().context), engine.sessionTokenCount)
        }
    }

    @Test
    fun modelThatCannotShiftEndsWithContextFullAndWarnsOnce() = runTest {
        val bridge = shiftingBridge().apply { canShift = false }
        val diagnostics = FakeBackendDiagnostics()
        openTestEngine(bridge, diagnostics = diagnostics).use { engine ->
            assertEquals(false, engine.supportsContextShift)
            repeat(2) {
                bridge.script = List(200) { x }
                val events = engine.generate("hi", greedy.copy(maxTokens = 200), ContextShift()).events()
                assertEquals(StopReason.CONTEXT_FULL, events.completed().stopReason)
            }
            assertTrue(bridge.shifts.items.isEmpty(), "never asks a context that cannot shift")
            assertEquals(1, diagnostics.logged.count { "context shifting is off" in it }, "${diagnostics.logged}")
        }
    }

    @Test
    fun aFailedShiftIsReportedInBand() = runTest {
        val bridge = shiftingBridge().apply { shiftStatus = LlamaStatus.NATIVE_FAILURE }
        openTestEngine(bridge).use { engine ->
            val events = engine.generate("hi", greedy.copy(maxTokens = 200), ContextShift()).events()
            val error = assertIs<TokenEvent.Error>(events.last())
            assertTrue("kggml_llama_memory_seq_shift" in error.exception.message.orEmpty())
        }
    }

    @Test
    fun unlimitedShiftingGenerationStopsWhenTheCollectorCancels() = runTest {
        val bridge = shiftingBridge(count = 1000)
        openTestEngine(bridge).use { engine ->
            val taken = withContext(Dispatchers.Default) {
                engine.generate("hi", greedy.copy(maxTokens = GenerationOptions.UNLIMITED), ContextShift()).take(300).toList()
            }
            assertEquals(300, taken.size)
            assertTrue(bridge.shifts.items.size >= 4)
            // The engine stays usable.
            bridge.script = FakeLlamaBridge.tokensOf("ok")
            assertEquals("ok", engine.generateText("hi", greedy).text)
        }
    }

    @Test
    fun sessionSavedAfterAShiftRestoresOnAFreshEngine() = runTest {
        val bridge = shiftingBridge()
        val saved = openTestEngine(bridge).use { engine ->
            engine.generateText("hi", greedy.copy(maxTokens = 100), ContextShift())
            engine.saveSession() to engine.sessionTokenCount
        }
        val restored = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("ab"))
        openTestEngine(restored).use { other ->
            other.restoreSession(saved.first)
            assertEquals(saved.second, other.sessionTokenCount)
            assertEquals("ab", other.generateText("hi", greedy).text)
        }
        awaitCondition { bridge.live.isEmpty() && restored.live.isEmpty() }
    }

    @Test
    fun aSessionThatFillsTheContextExactlyRestores() = runTest {
        val bridge = shiftingBridge()
        val saved = openTestEngine(bridge).use { engine ->
            assertEquals(StopReason.CONTEXT_FULL, engine.generateText("hi", greedy.copy(maxTokens = 200)).stopReason)
            assertEquals(64, engine.sessionTokenCount)
            engine.saveSession()
        }
        openTestEngine(FakeLlamaBridge()).use { other ->
            other.restoreSession(saved)
            assertEquals(64, other.sessionTokenCount)
        }
    }

    @Test
    fun aCancelledDecodeRightAfterAShiftLeavesASessionThatSavesAndRestores() = runTest {
        val bridge = shiftingBridge()
        bridge.onDecode = { b, _, pos0 ->
            if (pos0 == 63) b.decodeStatusQueue.addLast(LlamaStatus.CANCELLED)
            LlamaStatus.OK
        }
        val saved = openTestEngine(bridge).use { engine ->
            val events = engine.generate("hi", greedy.copy(maxTokens = 200), ContextShift()).events()
            assertIs<InferenceCancelledException>(assertIs<TokenEvent.Error>(events.last()).exception)
            assertEquals(1, bridge.shifts.items.size)
            assertEquals(0, engine.sessionTokenCount, "the half-rotated cache is not kept")
            engine.saveSession()
        }
        val restored = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("ok"))
        openTestEngine(restored).use { other ->
            other.restoreSession(saved)
            assertEquals(0, other.sessionTokenCount)
            assertEquals("ok", other.generateText("hi", greedy).text)
        }
    }

    @Test
    fun cancellingWhileTrimmingStopsBeforeTheNextRendering() = runTest {
        val long = listOf(system) + (0 until 200).flatMap { listOf(ChatMessage.user("q$it"), ChatMessage.assistant("a$it")) } + current
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("ok"), contextSize = 200)
        openTestEngine(bridge).use { engine ->
            // Started only once the hook is installed: an eager start could render (and finish) before it is.
            val job = launch(Dispatchers.Default, start = CoroutineStart.LAZY) { engine.chat(long, greedy, chatOptions()).toList() }
            bridge.renderOrder = { parts ->
                job.cancel()
                parts
            }
            job.start()
            job.join()
            assertTrue(job.isCancelled)
            assertTrue(bridge.applies.items.size <= 2, "${bridge.applies.items.size} renderings after the cancel")
            assertTrue(bridge.decodes.items.isEmpty())
        }
    }

    @Test
    fun cancellingDuringAnyTrimRenderingStopsAllLaterRenderings() = runTest {
        // Count the renderings of an uncancelled trim, then cancel inside each of them in turn (the last one is the
        // final prompt's own rendering when the best candidate was not the last one measured).
        val long = listOf(system) + (0 until 50).flatMap { listOf(ChatMessage.user("q$it"), ChatMessage.assistant("a$it")) } + current
        val counting = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("ok"), contextSize = 200)
        openTestEngine(counting).use { it.chatText(long, greedy, chatOptions()) }
        val renderings = counting.applies.items.size
        for (cancelAt in 1..renderings) {
            val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("ok"), contextSize = 200)
            openTestEngine(bridge).use { engine ->
                val job = launch(Dispatchers.Default, start = CoroutineStart.LAZY) { engine.chat(long, greedy, chatOptions()).toList() }
                bridge.renderOrder = { parts ->
                    if (bridge.applies.items.size == cancelAt) job.cancel()
                    parts
                }
                job.join()
                assertEquals(cancelAt, bridge.applies.items.size, "cancelled in rendering $cancelAt of $renderings")
                assertTrue(job.isCancelled)
                // A cancel in the final rendering reaches at most the prompt decode, which aborts at once.
                assertTrue(bridge.decodes.items.size <= 1, "${bridge.decodes.items.size} decodes")
            }
        }
    }

    @Test
    fun aFailedDecodeRightAfterAShiftEmptiesTheSession() = runTest {
        // The shift's K rotation only runs in a successful decode: the cache must not be kept (or saved) without it.
        val bridge = shiftingBridge()
        bridge.onDecode = { b, _, pos0 ->
            if (pos0 == 63) b.decodeStatusQueue.addLast(LlamaStatus.NATIVE_FAILURE)
            LlamaStatus.OK
        }
        openTestEngine(bridge).use { engine ->
            val events = engine.generate("hi", greedy.copy(maxTokens = 200), ContextShift()).events()
            assertIs<TokenEvent.Error>(events.last())
            assertEquals(1, bridge.shifts.items.size)
            assertEquals(0, engine.sessionTokenCount)
            assertEquals(0, bridge.kvLength(bridge.decodes.items.first().context))
        }
    }

    @Test
    fun aFailedDecodeAfterAShiftReportsItsOwnDiagnostic() = runTest {
        // #387 B073: emptying the session after the failure replaced the decode's thread-local message.
        val bridge = shiftingBridge()
        bridge.queuedDecodeError = "no KV slot for the shifted batch"
        bridge.onDecode = { b, _, pos0 ->
            if (pos0 == 63) b.decodeStatusQueue.addLast(LlamaStatus.NATIVE_FAILURE)
            LlamaStatus.OK
        }
        openTestEngine(bridge).use { engine ->
            val error = assertIs<TokenEvent.Error>(engine.generate("hi", greedy.copy(maxTokens = 200), ContextShift()).events().last())
            assertTrue("no KV slot for the shifted batch" in error.exception.message.orEmpty(), error.exception.message)
            assertEquals(0, engine.sessionTokenCount)
        }
    }

    // ---- chat ----------------------------------------------------------------------------------------------------
    //
    // The fake renders "<role>content</role>" per message and "<assistant>" as the generation prompt, one token per
    // byte plus BOS. With system "S" (18), exchange 1 = "a" x 31 / "b" (44 + 24 = 68), exchange 2 = "c" / "d" (38),
    // the current turn "e" (14) and the generation prompt (11), the prompt is 1 + 18 + 68 + 38 + 14 + 11 = 150 tokens.

    private val system = ChatMessage.system("S")
    private val exchange1 = listOf(ChatMessage.user("a".repeat(31)), ChatMessage.assistant("b"))
    private val exchange2 = listOf(ChatMessage.user("c"), ChatMessage.assistant("d"))
    private val current = ChatMessage.user("e")
    private val toolTurn = listOf(
        ChatMessage.user("c"),
        ChatMessage.assistant("", toolCalls = listOf(ToolCall("c1", "current_time", "{}"))),
        ChatMessage.tool("c1", "r".repeat(20)),
    )
    private val conversation = listOf(system) + exchange1 + exchange2 + current

    private fun chatOptions(fraction: Float = 0.5f) = ChatOptions(contextShift = ContextShift(discardFraction = fraction))

    @Test
    fun chatShiftDiscardsTheOldestWholeExchangeAndTheNextTurnReusesTheCache() = runTest {
        val bridge = shiftingBridge(count = 15, contextSize = 160)
        openTestEngine(bridge).use { engine ->
            val reply = engine.chatText(conversation, greedy.copy(maxTokens = 15), chatOptions())
            assertEquals(StopReason.MAX_TOKENS, reply.stopReason)
            // Full at 160 after 10 tokens: dropping exchange 1 (68 positions after the common "<s><system>S</system><user>")
            // is exactly the minimum of ceil(0.5 * (160 - 25)) = 68.
            assertEquals(ShiftCall(bridge.decodes.items.first().context, 0, 25, 68), bridge.shifts.items.single())
            assertEquals(2, engine.chatDroppedMessages)
            assertEquals(150 - 68 + 15, engine.sessionTokenCount)

            // The next turn with the full history: only "</assistant>", the new turn and the generation prompt are evaluated.
            val decodesBefore = bridge.decodes.items.size
            bridge.script = FakeLlamaBridge.tokensOf("ok")
            val next = conversation + ChatMessage.assistant(reply.text) + ChatMessage.user("f")
            assertEquals("ok", engine.chatText(next, greedy, chatOptions()).text)
            val prompt = bridge.decodes.items[decodesBefore]
            assertEquals(97, prompt.pos0)
            assertEquals(FakeLlamaBridge.tokensOf("</assistant><user>f</user><assistant>"), prompt.tokens)
            assertEquals(2, engine.chatDroppedMessages)
        }
    }

    @Test
    fun chatShiftPicksTheSmallestNumberOfExchangesThatFreesEnough() = runTest {
        // fraction 0.6: dropping exchange 1 frees 68 < ceil(0.6 * 135) = 81, so exchanges 1 and 2 go (106 positions).
        val bridge = shiftingBridge(count = 15, contextSize = 160)
        openTestEngine(bridge).use { engine ->
            engine.chatText(conversation, greedy.copy(maxTokens = 15), chatOptions(0.6f))
            assertEquals(ShiftPlan(25, 106), bridge.shifts.items.single().let { ShiftPlan(it.keep, it.discard) })
            assertEquals(4, engine.chatDroppedMessages)
        }
    }

    @Test
    fun chatShiftFallsBackToATokenShiftInsideTheReply() = runTest {
        // fraction 0.9 asks for ceil(0.9 * 135) = 122 positions; no whole-exchange cut frees that many.
        val bridge = shiftingBridge(count = 15, contextSize = 160)
        openTestEngine(bridge).use { engine ->
            engine.chatText(conversation, greedy.copy(maxTokens = 15), chatOptions(0.9f))
            // The whole rendered conversation (150) is kept; floor(0.9f * 10) = 8 of the reply's 10 positions go.
            assertEquals(ShiftPlan(150, 8), bridge.shifts.items.single().let { ShiftPlan(it.keep, it.discard) })
            assertEquals(0, engine.chatDroppedMessages)
        }

        // A template that fails while generating (here: every render) falls back the same way.
        val failing = shiftingBridge(count = 15, contextSize = 160)
        openTestEngine(failing).use { engine ->
            failing.onDecode = { b, _, pos0 ->
                if (pos0 >= 150) b.applyStatus = LlamaStatus.INVALID_ARGUMENT
                LlamaStatus.OK
            }
            val result = engine.chatText(conversation, greedy.copy(maxTokens = 15), chatOptions())
            assertEquals(StopReason.MAX_TOKENS, result.stopReason)
            assertEquals(ShiftPlan(150, 5), failing.shifts.items.single().let { ShiftPlan(it.keep, it.discard) })
        }
    }

    @Test
    fun chatWithoutOlderExchangesKeepsTheSystemMessagesAndTheCurrentRequest() = runTest {
        // Only the reply can go: the 44-position prompt "<s><system>S</system><user>e</user><assistant>" is never cut.
        val bridge = shiftingBridge(count = 100, contextSize = 64)
        openTestEngine(bridge).use { engine ->
            val result = engine.chatText(listOf(system, current), greedy.copy(maxTokens = 100), chatOptions())
            assertEquals(StopReason.MAX_TOKENS, result.stopReason)
            assertTrue(bridge.shifts.items.isNotEmpty())
            assertTrue(bridge.shifts.items.all { it.keep == 44 && it.discard == 10 }, "${bridge.shifts.items}")
            assertEquals(0, engine.chatDroppedMessages)
        }
        // A prompt that leaves fewer than 2 positions for the reply cannot shift: the reply ends with CONTEXT_FULL.
        val tight = shiftingBridge(count = 100, contextSize = 45)
        openTestEngine(tight).use { engine ->
            val result = engine.chatText(listOf(system, current), greedy.copy(maxTokens = 100), chatOptions())
            assertEquals(StopReason.CONTEXT_FULL, result.stopReason)
            assertTrue(tight.shifts.items.isEmpty())
        }
    }

    @Test
    fun trimmedMessagesCountOnlyOnceThePromptIsEvaluated() = runTest {
        // An invalid grammar fails before the prompt is evaluated: nothing is recorded as discarded.
        val bridge = FakeLlamaBridge(
            script = FakeLlamaBridge.tokensOf("ok"),
            contextSize = 100,
            samplerStatus = LlamaStatus.INVALID_ARGUMENT,
        )
        openTestEngine(bridge).use { engine ->
            val events = engine.chat(conversation, greedy, chatOptions()).events()
            assertIs<TokenEvent.Error>(events.single())
            assertEquals(0, engine.chatDroppedMessages)
            bridge.samplerStatus = LlamaStatus.OK
            engine.chatText(conversation, greedy, chatOptions())
            assertEquals(4, engine.chatDroppedMessages)
        }
    }

    @Test
    fun trimmingALongHistoryRendersLogarithmicallyMany() = runTest {
        val long = listOf(system) + (0 until 200).flatMap { listOf(ChatMessage.user("q$it"), ChatMessage.assistant("a$it")) } + current
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("ok"), contextSize = 200)
        openTestEngine(bridge).use { engine ->
            assertEquals("ok", engine.chatText(long, greedy, chatOptions()).text)
            assertTrue(bridge.applies.items.size < 20, "${bridge.applies.items.size} renderings for 200 exchanges")
            assertEquals(0, engine.chatDroppedMessages % 2)
            assertTrue(bridge.decodes.items.first().tokens.size < 200)
        }
    }

    @Test
    fun conversationLongerThanTheContextIsTrimmedFromItsOldestExchanges() = runTest {
        // 150 tokens into 100: reserve ceil(0.5 * (100 - 19)) = 41, so at most 59: dropping exchange 1 leaves 82,
        // dropping exchange 2 too leaves 44.
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("ok"), contextSize = 100)
        openTestEngine(bridge).use { engine ->
            assertEquals("ok", engine.chatText(conversation, greedy, chatOptions()).text)
            assertEquals(4, engine.chatDroppedMessages)
            assertEquals(
                listOf(FakeLlamaBridge.BOS) + FakeLlamaBridge.tokensOf("<system>S</system><user>e</user><assistant>"),
                bridge.decodes.items.first().tokens,
            )

            // Without contextShift the same conversation is rejected, and the dropped messages are forgotten.
            val rejected = engine.chat(conversation, greedy).events()
            assertIs<InvalidInputException>(assertIs<TokenEvent.Error>(rejected.single()).exception)
            assertEquals(0, engine.chatDroppedMessages)
        }

        // System messages and the last user message alone (44 tokens) do not fit 40 positions.
        val small = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("ok"), contextSize = 40)
        openTestEngine(small).use { engine ->
            val error = assertIs<TokenEvent.Error>(engine.chat(conversation, greedy, chatOptions()).events().single())
            assertIs<InvalidInputException>(error.exception)
            assertTrue("need 44 tokens" in error.exception.message.orEmpty(), error.exception.message)
            assertTrue(small.decodes.items.isEmpty())
        }
    }

    @Test
    fun aHistoryRebuiltWithEqualImagesKeepsItsDroppedPrefix() = runTest {
        // A client that rebuilds its messages (e.g. from storage) passes new, equal image objects each turn.
        fun image() = LlamaImage.Encoded(FakeLlamaBridge.IMAGE_MAGIC + byteArrayOf(1))
        fun withImage(image: LlamaImage) =
            listOf(system, ChatMessage.user("a".repeat(31), listOf(image))) + exchange1.drop(1) + exchange2 + current
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("ok"), contextSize = 100)
        openTestEngine(bridge, options = LlamaEngineOptions(projectorPath = "/models/mmproj.gguf")).use { engine ->
            engine.chatText(withImage(image()), greedy, chatOptions())
            assertEquals(4, engine.chatDroppedMessages)
            bridge.script = FakeLlamaBridge.tokensOf("ok")
            engine.chatText(withImage(image()) + ChatMessage.assistant("ok") + ChatMessage.user("f"), greedy, chatOptions())
            assertEquals(4, engine.chatDroppedMessages, "the same history, so the same messages stay dropped")
        }
    }

    @Test
    fun droppedMessagesAreForgottenWhenTheHistoryNoLongerStartsWithThemOrTheSessionChanges() = runTest {
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("ok"), contextSize = 100)
        openTestEngine(bridge).use { engine ->
            suspend fun trim() {
                bridge.script = FakeLlamaBridge.tokensOf("ok")
                engine.chatText(conversation, greedy, chatOptions())
                assertEquals(4, engine.chatDroppedMessages)
            }
            trim()
            // Matching history: the dropped messages are skipped, the rendering starts after them.
            bridge.script = FakeLlamaBridge.tokensOf("ok")
            engine.chatText(conversation + ChatMessage.assistant("ok") + ChatMessage.user("f"), greedy, chatOptions())
            assertEquals(4, engine.chatDroppedMessages)
            assertTrue("a".repeat(31) !in bridge.applies.items.last().contents.joinToString(""))
            // A history that does not start with them: rendered in full (and trimmed again as needed).
            bridge.script = FakeLlamaBridge.tokensOf("ok")
            engine.chatText(listOf(system, ChatMessage.user("other")), greedy, chatOptions())
            assertEquals(0, engine.chatDroppedMessages)

            trim()
            bridge.script = FakeLlamaBridge.tokensOf("ok")
            engine.generateText("hi", greedy)
            assertEquals(0, engine.chatDroppedMessages, "generate resets it")

            trim()
            engine.clearSession()
            assertEquals(0, engine.chatDroppedMessages, "clearSession resets it")

            trim()
            bridge.script = FakeLlamaBridge.tokensOf("ok")
            engine.chatText(conversation.drop(3), greedy.copy(reusePromptCache = false), chatOptions())
            assertEquals(0, engine.chatDroppedMessages, "reusePromptCache = false resets it")
        }
    }

    @Test
    fun aSingleAssistantMessageIsContinued() = runTest {
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("ok"), contextSize = 64)
        openTestEngine(bridge).use { engine ->
            val events = engine.chat(listOf(ChatMessage.assistant("Once upon")), greedy, chatOptions()).events()
            assertEquals(StopReason.END_OF_GENERATION, events.completed().stopReason)
        }
    }

    @Test
    fun trimmingKeepsTheRequestAndTheToolCallAToolResultAnswers() = runTest {
        val history = listOf(system, ChatMessage.user("a".repeat(31)), ChatMessage.assistant("b")) + toolTurn
        val toolRoles = listOf(
            LlamaChatAbi.ROLE_SYSTEM,
            LlamaChatAbi.ROLE_USER,
            LlamaChatAbi.ROLE_ASSISTANT,
            LlamaAgentBridge.ROLE_TOOL,
        )
        val prefill = ChatMessage.assistant("It")
        for ((messages, roles) in listOf(history to toolRoles, history + prefill to toolRoles + LlamaChatAbi.ROLE_ASSISTANT)) {
            val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("ok"), contextSize = 170)
            val agent = FakeAgentBridge(bridge)
            bridge.agentBridge = agent
            openTestEngine(bridge).use { engine ->
                val options = ChatOptions(tools = listOf(ChatTool("current_time", "t")), contextShift = ContextShift.DEFAULT)
                assertTrue(engine.chatReply(messages, greedy, options).message.content.endsWith("ok"))
                assertEquals(roles, agent.sessions.items.last().roles)
                assertEquals(2, engine.chatDroppedMessages, "only the first exchange is dropped")
            }
        }
    }

    @Test
    fun visionChatIsTrimmedButNotShiftedWhileGenerating() = runTest {
        val image = LlamaImage.Encoded(FakeLlamaBridge.IMAGE_MAGIC + byteArrayOf(1))
        val bridge = shiftingBridge(count = 100, contextSize = 64)
        val diagnostics = FakeBackendDiagnostics()
        openTestEngine(
            bridge,
            options = LlamaEngineOptions(projectorPath = "/models/mmproj.gguf"),
            diagnostics = diagnostics,
        ).use { engine ->
            val messages = listOf(ChatMessage.user("look", listOf(image)))
            val events = engine.chat(messages, greedy.copy(maxTokens = 100), chatOptions()).events()
            assertEquals(StopReason.CONTEXT_FULL, events.completed().stopReason)
            assertTrue(bridge.shifts.items.isEmpty())
            assertEquals(1, diagnostics.logged.count { "the session holds media" in it }, "${diagnostics.logged}")
        }
    }

    // ---- ChatHistoryTrimmer without an engine ------------------------------------------------------------------------

    @Test
    fun conversationSplitsIntoSystemExchangesAndTheCurrentTurn() {
        val leadingReply = ChatMessage.assistant("hello")
        val split = ChatConversation.of(listOf(system, leadingReply) + exchange1 + exchange2 + current)
        assertEquals(listOf(system), split.system)
        assertEquals(listOf(listOf(leadingReply), exchange1, exchange2), split.exchanges)
        assertEquals(listOf(current), split.current)
        assertEquals(listOf(system) + exchange2 + current, split.withoutFirst(2))
        assertEquals(listOf(leadingReply) + exchange1, split.firstExchanges(2))
        assertTrue(ChatConversation.of(listOf(current)).exchanges.isEmpty())
    }

    @Test
    fun theCurrentTurnStartsAtTheLastUserMessage() {
        val prefill = ChatMessage.assistant("It")
        for (turn in listOf(toolTurn, toolTurn + prefill, listOf(current, prefill), listOf(current, prefill, prefill))) {
            val split = ChatConversation.of(listOf(system) + exchange1 + turn)
            assertEquals(listOf(exchange1), split.exchanges)
            assertEquals(turn, split.current)
        }
        // Without a USER message: the last message, with the tool call its results answer.
        val reply = ChatMessage.assistant("hello")
        val calls = toolTurn.drop(1)
        for (turn in listOf(listOf(prefill), calls, calls + prefill)) {
            assertEquals(turn, ChatConversation.of(turn).current)
            assertTrue(ChatConversation.of(turn).exchanges.isEmpty())
            val split = ChatConversation.of(listOf(system, reply) + turn)
            assertEquals(listOf(listOf(reply)), split.exchanges)
            assertEquals(turn, split.current)
        }
    }

    @Test
    fun trimmerRequiresAnExactTokenMatchForATurnAlignedShift() {
        val reply = intArrayOf(1, 2, 3)
        val split = ChatConversation.of(conversation)

        // A "template" that counts the turns down to the last one: every shortened rendering differs from the cache.
        val numbering = { messages: List<ChatMessage> ->
            messages.mapIndexed { i, m -> "${messages.size - i}:${m.content}" }.joinToString("|").map { it.code }.toIntArray()
        }
        val numbered = numbering(conversation) + reply
        assertNull(ChatHistoryTrimmer({ 0 }, numbering).shift(split, numbered, numbered.size, reply, 0.1f))

        val plain = { messages: List<ChatMessage> -> messages.joinToString("|") { it.content }.map { it.code }.toIntArray() }
        val session = plain(conversation) + reply
        val shift = assertNotNull(ChatHistoryTrimmer({ 0 }, plain).shift(split, session, session.size, reply, 0.1f))
        assertEquals(exchange1, shift.dropped)
        assertEquals(listOf(system) + exchange2 + current, shift.messages)
        val kept = session.toList().let { it.take(shift.plan.keep) + it.drop(shift.plan.keep + shift.plan.discard) }
        assertContentEquals(plain(shift.messages) + reply, kept.toIntArray())

        // Unrenderable candidates are skipped.
        assertNull(ChatHistoryTrimmer({ 0 }, { null }).shift(split, session, session.size, reply, 0.1f))
    }
}
