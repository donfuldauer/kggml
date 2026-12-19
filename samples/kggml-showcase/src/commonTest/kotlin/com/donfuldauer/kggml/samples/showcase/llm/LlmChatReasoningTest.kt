package com.donfuldauer.kggml.samples.showcase.llm

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.ManualMemoryPressureObserver
import com.donfuldauer.kggml.llama.ChatMessage
import com.donfuldauer.kggml.llama.ChatRole
import com.donfuldauer.kggml.samples.showcase.models.ResidentModels
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest

/** A reasoning model's thinking in the chat (#407): streamed apart from the answer and kept on the message. */
@OptIn(ExperimentalCoroutinesApi::class, ExperimentalKggmlApi::class)
class LlmChatReasoningTest {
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

        fun say(text: String) {
            controller.setDraft(text)
            controller.send()
        }
    }

    @Test
    fun reasoningStreamsApartFromTheAnswerAndStaysOnTheMessage() = runTest {
        val gate = Channel<Unit>(Channel.UNLIMITED)
        val h = Harness(
            this,
            FakeChatModelFactory {
                it.thinking = "The user greets me."
                it.tokenGate = gate
            },
        )
        h.say("Hello there")
        advanceUntilIdle()
        assertEquals("The user greets me.", h.state.streamingReasoning)
        assertEquals("", h.state.streaming, "no answer yet")
        gate.send(Unit)
        advanceUntilIdle()
        assertEquals("Echo:", h.state.streaming)
        repeat(2) { gate.send(Unit) }
        advanceUntilIdle()
        assertNull(h.state.streamingReasoning)
        assertEquals(ChatMessage.assistant("Echo: Hello there", "The user greets me."), h.state.messages.last())
        assertContains(h.state.status!!, "3 token(s), stopped: end of generation")
        // The next turn passes the message back with its reasoning: the template decides what the model sees of it.
        h.say("Again")
        repeat(3) { gate.send(Unit) }
        advanceUntilIdle()
        assertEquals(
            "The user greets me.",
            h.factory.opened.single().calls.last().messages.first {
                it.role == ChatRole.ASSISTANT
            }.reasoning,
        )
    }
}
