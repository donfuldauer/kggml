package com.donfuldauer.kggml.samples.showcase.llm

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.ManualMemoryPressureObserver
import com.donfuldauer.kggml.llama.ChatMessage
import com.donfuldauer.kggml.llama.ChatRole
import com.donfuldauer.kggml.llama.ToolCall
import com.donfuldauer.kggml.samples.showcase.models.ResidentModels
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest

/** The chat's tools demo (#408): the model's calls run in the app and their results go back to the model. */
@OptIn(ExperimentalCoroutinesApi::class, ExperimentalKggmlApi::class)
class LlmChatToolsTest {
    private class Harness(scope: TestScope, val factory: FakeChatModelFactory) {
        val controller = LlmChatController(
            scope = CoroutineScope(StandardTestDispatcher(scope.testScheduler) + Job()),
            factory = factory,
            residents = ResidentModels(1L shl 40, ManualMemoryPressureObserver()),
            ioDispatcher = StandardTestDispatcher(scope.testScheduler),
            initialModelPath = "/models/qwen.gguf",
            timeSource = scope.testScheduler.timeSource,
            now = { "2026-12-19T10:00:00Z" },
        )
        val state get() = controller.state.value
        val model get() = factory.opened.single()

        fun say(text: String) {
            controller.setDraft(text)
            controller.send()
        }
    }

    private val sum = ToolCall("call_1", ShowcaseTools.CALCULATOR, """{"expression": "(2 + 3) * 4"}""")
    private val clock = ToolCall("call_2", ShowcaseTools.CURRENT_TIME, "{}")

    @Test
    fun toolCallsRunAndTheModelAnswersWithTheirResults() = runTest {
        val h = Harness(this, FakeChatModelFactory { it.toolReplies.addLast(listOf(sum, clock)) })
        h.controller.setToolsEnabled(true)
        h.say("What is (2 + 3) * 4, and what time is it?")
        advanceUntilIdle()
        val messages = h.state.messages
        assertEquals(listOf(ChatRole.USER, ChatRole.ASSISTANT, ChatRole.TOOL, ChatRole.TOOL, ChatRole.ASSISTANT), messages.map { it.role })
        assertEquals(listOf(sum, clock), messages[1].toolCalls)
        assertEquals(ChatMessage.tool("call_1", "20"), messages[2])
        assertEquals(ChatMessage.tool("call_2", "2026-12-19T10:00:00Z"), messages[3])
        // Both rounds offer the tools; the second sees the calls and their results.
        val calls = h.model.calls
        assertEquals(2, calls.size)
        val names = listOf(ShowcaseTools.CALCULATOR, ShowcaseTools.CURRENT_TIME)
        assertTrue(calls.all { call -> call.chatOptions.tools.map { it.name } == names })
        assertEquals(messages.dropLast(1), calls.last().messages.filter { it.role != ChatRole.SYSTEM })
        assertTrue(messages.last().content.isNotBlank())
    }

    @Test
    fun toolsAreOfferedOnlyWhenEnabledAndRoundsAreCapped() = runTest {
        val h = Harness(this, FakeChatModelFactory { model -> repeat(10) { model.toolReplies.addLast(listOf(clock)) } })
        h.say("Hi")
        advanceUntilIdle()
        assertTrue(h.model.calls.single().chatOptions.tools.isEmpty())
        h.controller.setToolsEnabled(true)
        h.say("Time?")
        advanceUntilIdle()
        // MAX_ROUNDS rounds of calls, then a reply without tools.
        val withTools = h.model.calls.drop(1)
        assertEquals(ShowcaseTools.MAX_ROUNDS + 1, withTools.size)
        assertTrue(withTools.last().chatOptions.tools.isEmpty())
        assertEquals(ChatRole.ASSISTANT, h.state.messages.last().role)
    }

    @Test
    fun builtinTemplatesGetNoTools() = runTest {
        val h = Harness(this, FakeChatModelFactory { it.toolReplies.addLast(listOf(clock)) })
        h.controller.setToolsEnabled(true)
        h.controller.setTemplateChoice(TemplateChoice.BUILTIN)
        h.say("Time?")
        advanceUntilIdle()
        assertTrue(h.model.calls.single().chatOptions.tools.isEmpty())
    }

    @Test
    fun theCalculatorEvaluatesArithmetic() {
        val tools = ShowcaseTools { "now" }
        fun calc(expression: String) = tools.run(ToolCall("id", ShowcaseTools.CALCULATOR, """{"expression": "$expression"}"""))
        assertEquals("20", calc("(2 + 3) * 4"))
        assertEquals("2.5", calc("10 / 4"))
        assertEquals("-7", calc("-(3 + 4)"))
        assertEquals("7", calc("1 + 2 * 3"))
        assertEquals("0.333333", calc("1/3"))
        assertEquals("error: division by zero", calc("1 / 0"))
        assertTrue(calc("2 +").startsWith("error:"))
        assertTrue(calc("2 ) 3").startsWith("error:"))
        assertTrue(calc("(2").startsWith("error:"))
        assertEquals("error: missing \"expression\"", tools.run(ToolCall("id", ShowcaseTools.CALCULATOR, "{}")))
        assertEquals("now", tools.run(ToolCall("id", ShowcaseTools.CURRENT_TIME, "{}")))
        assertEquals("error: unknown tool other", tools.run(ToolCall("id", "other", "{}")))
        assertEquals("a\"b", ShowcaseTools.stringArgument("""{"x": "a\"b"}""", "x"))
        assertFailsWith<IllegalArgumentException> { Calculator("1 +* 2").evaluate() }
    }
}
