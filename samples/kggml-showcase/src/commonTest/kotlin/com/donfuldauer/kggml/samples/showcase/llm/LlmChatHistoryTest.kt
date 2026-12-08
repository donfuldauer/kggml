package com.donfuldauer.kggml.samples.showcase.llm

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.ManualMemoryPressureObserver
import com.donfuldauer.kggml.llama.ChatMessage
import com.donfuldauer.kggml.samples.showcase.models.ResidentModels
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest

/** The conversation [LlmChatController] sends to the model after turns that were cancelled or failed. */
@OptIn(ExperimentalCoroutinesApi::class, ExperimentalKggmlApi::class)
class LlmChatHistoryTest {
    private fun TestScope.controllerWith(factory: FakeChatModelFactory) = LlmChatController(
        scope = CoroutineScope(StandardTestDispatcher(testScheduler) + Job()),
        factory = factory,
        residents = ResidentModels(1L shl 40, ManualMemoryPressureObserver()),
        ioDispatcher = StandardTestDispatcher(testScheduler),
        initialModelPath = "/models/qwen.gguf",
        timeSource = testScheduler.timeSource,
    )

    private fun LlmChatController.say(text: String) {
        setDraft(text)
        send()
    }

    @Test
    fun anUnansweredTurnIsNotSentAgainSoTheConversationAlternates() = runTest {
        val gate = Channel<Unit>(Channel.UNLIMITED)
        val factory = FakeChatModelFactory { it.tokenGate = gate }
        val controller = controllerWith(factory)
        controller.say("first")
        advanceUntilIdle()
        controller.cancel()
        advanceUntilIdle()
        val model = factory.opened.single()
        model.tokenGate = null
        model.streamError = InvalidInputException("decode failed")
        model.reply = { "" }
        controller.say("second")
        advanceUntilIdle()
        assertNotNull(controller.state.value.error)
        model.streamError = null
        model.reply = { "Answer" }
        controller.say("third")
        advanceUntilIdle()

        // Both unanswered user turns stay on screen, but the model only ever sees alternating turns.
        assertEquals(
            listOf(ChatMessage.user("first"), ChatMessage.user("second"), ChatMessage.user("third"), ChatMessage.assistant("Answer")),
            controller.state.value.messages,
        )
        assertEquals(listOf(ChatMessage.system(DEFAULT_SYSTEM_PROMPT), ChatMessage.user("second")), model.calls[1].messages)
        assertEquals(listOf(ChatMessage.system(DEFAULT_SYSTEM_PROMPT), ChatMessage.user("third")), model.calls[2].messages)

        // An answered turn is sent with the next turn.
        controller.say("fourth")
        advanceUntilIdle()
        assertEquals(
            listOf(
                ChatMessage.system(DEFAULT_SYSTEM_PROMPT),
                ChatMessage.user("third"),
                ChatMessage.assistant("Answer"),
                ChatMessage.user("fourth"),
            ),
            model.calls[3].messages,
        )
    }

    @Test
    fun withoutUnansweredTurnsKeepsAnsweredAndTrailingUserTurns() {
        val conversation = listOf(
            ChatMessage.user("a"),
            ChatMessage.assistant("partial"),
            ChatMessage.user("b"),
            ChatMessage.user("c"),
        )
        assertEquals(
            listOf(ChatMessage.user("a"), ChatMessage.assistant("partial"), ChatMessage.user("c")),
            withoutUnansweredTurns(conversation),
        )
        assertEquals(emptyList(), withoutUnansweredTurns(emptyList()))
    }
}
