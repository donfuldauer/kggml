package com.donfuldauer.kggml.samples.showcase.llm

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceTimings
import com.donfuldauer.kggml.core.ManualMemoryPressureObserver
import com.donfuldauer.kggml.llama.ChatMessage
import com.donfuldauer.kggml.llama.ChatRole
import com.donfuldauer.kggml.samples.showcase.models.ResidentModels
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlin.time.Duration
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest

/** The chat status line's timings: prefill (only when the whole prompt is evaluated), decode and TTFT. */
@OptIn(ExperimentalCoroutinesApi::class, ExperimentalKggmlApi::class)
class LlmChatTimingTest {
    private class Harness(scope: TestScope, val factory: FakeChatModelFactory) {
        val controller = LlmChatController(
            scope = CoroutineScope(StandardTestDispatcher(scope.testScheduler) + Job()),
            factory = factory,
            residents = ResidentModels(1L shl 40, ManualMemoryPressureObserver()),
            ioDispatcher = StandardTestDispatcher(scope.testScheduler),
            initialModelPath = "/models/qwen.gguf",
            timeSource = scope.testScheduler.timeSource,
        )
        val state get() = controller.state.value
        val model get() = factory.opened.last()

        fun say(text: String) {
            controller.setDraft(text)
            controller.send()
        }
    }

    @Test
    fun chatStatusShowsPrefillDecodeAndTimeToFirstToken() = runTest {
        val h = Harness(
            this,
            FakeChatModelFactory {
                it.reply = { "a b c d e" }
                it.promptTokens = 512
                it.prefillDelayMs = 900
                it.tokenDelayMs = 100
            },
        )
        h.say("hi")
        advanceUntilIdle()
        // TTFT 0.9 s, prefill 512 / 0.9 s; decode (5 - 1) tokens / 0.4 s between the first and the last token.
        assertEquals(
            "5 token(s), stopped: end of generation · prefill 512 tok in 0.9 s (568.9 tok/s) · decode 10.0 tok/s · TTFT 0.9 s",
            h.state.status,
        )
    }

    @Test
    fun prefillIsShownOnlyWhenTheWholePromptIsEvaluated() = runTest {
        val h = Harness(
            this,
            FakeChatModelFactory {
                it.reply = { "a b" }
                it.promptTokens = 100
                it.prefillDelayMs = 500
                it.tokenDelayMs = 100
            },
        )
        val withPrefill = "2 token(s), stopped: end of generation · prefill 100 tok in 0.5 s (200.0 tok/s) · decode 10.0 tok/s · TTFT 0.5 s"
        val withoutPrefill = "2 token(s), stopped: end of generation · decode 10.0 tok/s · TTFT 0.5 s"

        // First reply after the load: the KV cache was empty, the whole prompt was evaluated.
        h.say("one")
        advanceUntilIdle()
        assertEquals(withPrefill, h.state.status)
        assertEquals(1, h.model.countTokensCalls)

        // A later turn reuses the cached prefix: its TTFT covers only the new suffix, so no prefill rate.
        h.say("two")
        advanceUntilIdle()
        assertEquals(withoutPrefill, h.state.status)
        assertEquals(1, h.model.countTokensCalls, "no token count when the prefill is not shown")

        // Clearing the conversation empties the KV cache: the next reply evaluates the whole prompt again.
        h.controller.clearConversation()
        advanceUntilIdle()
        h.say("three")
        advanceUntilIdle()
        assertEquals(withPrefill, h.state.status)

        // A restored snapshot fills the KV cache again.
        h.controller.saveSnapshot()
        advanceUntilIdle()
        h.controller.clearConversation()
        advanceUntilIdle()
        h.controller.restoreSnapshot(h.state.snapshots.single().id)
        advanceUntilIdle()
        h.say("four")
        advanceUntilIdle()
        assertEquals(withoutPrefill, h.state.status)

        // So does a structured extraction run after a clear.
        h.controller.clearConversation()
        advanceUntilIdle()
        h.controller.extract()
        advanceUntilIdle()
        h.say("five")
        advanceUntilIdle()
        assertEquals(withoutPrefill, h.state.status)
        assertEquals(1, h.factory.opened.size)
    }

    @Test
    fun prefillIsShownAgainAfterTheEngineIsReloaded() = runTest {
        val h = Harness(this, FakeChatModelFactory { it.promptTokens = 10 })
        h.say("one")
        advanceUntilIdle()
        h.say("two")
        advanceUntilIdle()
        assertFalse("prefill" in h.state.status.orEmpty(), h.state.status)
        h.controller.setCpuThreads(2) // a changed configuration reloads the engine: an empty KV cache
        h.say("three")
        advanceUntilIdle()
        assertEquals(2, h.factory.opened.size)
        assertContains(h.state.status.orEmpty(), "prefill 10 tok")
    }

    @Test
    fun failingTokenCountStillEndsTheStreamingReply() = runTest {
        val h = Harness(this, FakeChatModelFactory { it.countTokensFailure = IllegalStateException("tokenizer broke") })
        h.say("hi")
        advanceUntilIdle()
        assertNull(h.state.streaming, "the streaming card is removed")
        assertEquals(ChatActivity.IDLE, h.state.activity)
        assertContains(h.state.error.orEmpty(), "tokenizer broke")
        assertEquals(listOf(ChatMessage(ChatRole.USER, "hi")), h.state.messages)
        assertTrue(h.model.calls.isEmpty(), "no generation after the failure")
    }

    @Test
    fun generationTimingLabelsAndRates() {
        val full = GenerationTiming(promptTokens = 512, generatedTokens = 383, timeToFirstToken = 900.milliseconds, decodeSpan = 10.seconds)
        assertEquals("prefill 512 tok in 0.9 s (568.9 tok/s) · decode 38.2 tok/s · TTFT 0.9 s", full.label)
        assertEquals(512 / 0.9, full.prefillTokensPerSecond!!, 1e-9)
        assertEquals(38.2, full.decodeTokensPerSecond!!, 1e-9)

        val unknownPrompt =
            GenerationTiming(promptTokens = null, generatedTokens = 1, timeToFirstToken = 250.milliseconds, decodeSpan = Duration.ZERO)
        assertNull(unknownPrompt.prefillTokensPerSecond, "no prompt token count")
        assertNull(unknownPrompt.decodeTokensPerSecond, "one token has no decode rate")
        assertEquals("TTFT 0.3 s", unknownPrompt.label)

        val instant = GenerationTiming(promptTokens = 7, generatedTokens = 3, timeToFirstToken = Duration.ZERO, decodeSpan = Duration.ZERO)
        assertNull(instant.prefillTokensPerSecond, "no rate over zero time")
        assertEquals("prefill 7 tok in 0.0 s · TTFT 0.0 s", instant.label)
    }

    @Test
    fun engineTimingsLabelPromptDecodeAndTimeToFirstToken() {
        val timings = InferenceTimings(
            promptTokens = 512,
            promptMs = 900.0,
            generatedTokens = 383,
            generationMs = 10_000.0,
            timeToFirstTokenMs = 960.0,
            totalMs = 10_900.0,
        )
        assertEquals("prompt 512 tok in 0.9 s (568.9 tok/s) · decode 38.3 tok/s · TTFT 1.0 s", timings.generationLabel())
        // A reused prompt with nothing generated: only what was measured.
        assertEquals("", InferenceTimings(totalMs = 1.0).generationLabel())
    }
}
