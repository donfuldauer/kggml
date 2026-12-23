package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.NativeFailureException
import com.donfuldauer.kggml.core.StopReason
import com.donfuldauer.kggml.core.TokenEvent
import com.donfuldauer.kggml.testing.awaitCondition
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout

/** Prefill (continuing an ASSISTANT message) and [LlamaEngine.chatEvents] / [LlamaEngine.chatReply] (#407). */
class LlamaChatEventsTest {
    private val parse = ChatOptions.DEFAULT
    private val raw = ChatOptions(reasoning = ChatReasoning.RAW)
    private val hide = ChatOptions(reasoning = ChatReasoning.HIDE)

    private fun withAgent(script: String, contextSize: Int = 256): Pair<FakeLlamaBridge, FakeAgentBridge> {
        val bridge = FakeLlamaBridge(contextSize = contextSize, script = FakeLlamaBridge.tokensOf(script))
        val agent = FakeAgentBridge(bridge)
        bridge.agentBridge = agent
        return bridge to agent
    }

    private suspend fun LlamaEngine.events(
        messages: List<ChatMessage>,
        chatOptions: ChatOptions,
        options: GenerationOptions = GenerationOptions.GREEDY,
    ): List<ChatEvent> = withContext(Dispatchers.Default) {
        withTimeout(10.seconds) { chatEvents(messages, options, chatOptions).toList() }
    }

    private fun List<ChatEvent>.reasoning() = filterIsInstance<ChatEvent.ReasoningDelta>().joinToString("") { it.text }
    private fun List<ChatEvent>.content() = filterIsInstance<ChatEvent.ContentDelta>().joinToString("") { it.text }
    private fun List<ChatEvent>.reply() = assertIs<ChatEvent.Completed>(last()).reply

    private fun FakeLlamaBridge.prompt(): String =
        decodes.items.first().tokens.drop(1).map { (it - FakeLlamaBridge.BYTE_BASE).toByte() }.toByteArray().decodeToString()

    // ---- prefill (core) -----------------------------------------------------------------------------------

    @Test
    fun aFinalAssistantMessageIsContinued() = runTest {
        val bridge = FakeLlamaBridge(contextSize = 256, script = FakeLlamaBridge.tokensOf("\"Ada\"}"))
        openTestEngine(bridge).use { engine ->
            val messages = listOf(ChatMessage.user("Name?"), ChatMessage.assistant("{\"name\": "))
            assertEquals("\"Ada\"}", engine.chatText(messages, GenerationOptions.GREEDY).text)
            val apply = bridge.applies.items.single()
            assertEquals(LlamaChatAbi.GENERATION_CONTINUE, apply.generation)
            assertEquals("<user>Name?</user><assistant>{\"name\": ", bridge.prompt(), "no new turn after the prefill")
        }
    }

    @Test
    fun formatChatContinuesAFinalAssistantMessageToo() = runTest {
        val bridge = FakeLlamaBridge(contextSize = 256)
        openTestEngine(bridge).use { engine ->
            val messages = listOf(ChatMessage.user("q"), ChatMessage.assistant("a"))
            assertEquals("<user>q</user><assistant>a", engine.formatChat(messages))
            assertEquals("<user>q</user><assistant>a</assistant>", engine.formatChat(messages, addGenerationPrompt = false))
            assertEquals(
                listOf(LlamaChatAbi.GENERATION_CONTINUE, LlamaChatAbi.GENERATION_NONE),
                bridge.applies.items.map { it.generation },
            )
        }
    }

    @Test
    fun reasoningOfEarlierTurnsIsPassedToTheTemplate() = runTest {
        val bridge = FakeLlamaBridge(contextSize = 256, script = FakeLlamaBridge.tokensOf("k"))
        openTestEngine(bridge).use { engine ->
            val messages = listOf(ChatMessage.user("q"), ChatMessage.assistant("a", reasoning = "plan"), ChatMessage.user("q2"))
            engine.chatText(messages, GenerationOptions.GREEDY)
            assertEquals(listOf(null, "plan", null), bridge.applies.items.single().reasonings)
            assertEquals("<user>q</user><assistant><think>plan</think>a</assistant><user>q2</user><assistant>", bridge.prompt())
        }
    }

    @Test
    fun aContinuedMessageCannotCarryReasoning() = runTest {
        val bridge = FakeLlamaBridge(contextSize = 256, script = FakeLlamaBridge.tokensOf("k"))
        openTestEngine(bridge).use { engine ->
            val error = assertFailsWith<InvalidInputException> {
                engine.chatText(listOf(ChatMessage.user("q"), ChatMessage.assistant("a", reasoning = "plan")), GenerationOptions.GREEDY)
            }
            assertTrue("without reasoning" in error.message.orEmpty(), error.message)
            assertTrue(bridge.decodes.items.isEmpty())
        }
        assertFailsWith<IllegalArgumentException> { ChatMessage(ChatRole.USER, "u", reasoning = "r") }
        assertEquals("r", ChatMessage.assistant("a", "r").reasoning)
    }

    // ---- chatEvents: RAW ----------------------------------------------------------------------------------

    @Test
    fun rawStreamsEveryTokenAsContentWithoutTheAddOn() = runTest {
        val bridge = FakeLlamaBridge(contextSize = 256, script = FakeLlamaBridge.tokensOf("<think>x</think>y"))
        openTestEngine(bridge).use { engine ->
            val events = engine.events(listOf(ChatMessage.user("q")), raw)
            assertEquals("", events.reasoning())
            assertEquals("<think>x</think>y", events.content())
            val reply = events.reply()
            assertEquals(ChatMessage.assistant("<think>x</think>y"), reply.message)
            assertEquals(StopReason.END_OF_GENERATION, reply.stopReason)
            assertEquals(17, reply.tokenCount)
            // A continued message starts the reply's content but no delta.
            val continued = engine.events(listOf(ChatMessage.user("q"), ChatMessage.assistant("Sure: ")), raw)
            assertEquals("<think>x</think>y", continued.content())
            assertEquals("Sure: <think>x</think>y", continued.reply().message.content)
        }
    }

    // ---- chatEvents: PARSE / HIDE -------------------------------------------------------------------------

    @Test
    fun parseNeedsTheAgentAddOn() = runTest {
        val bridge = FakeLlamaBridge(contextSize = 256, script = FakeLlamaBridge.tokensOf("k"))
        openTestEngine(bridge).use { engine ->
            for (options in listOf(parse, hide)) {
                val error =
                    assertIs<InvalidInputException>(
                        assertIs<ChatEvent.Error>(engine.events(listOf(ChatMessage.user("q")), options).single()).exception,
                    )
                assertTrue(LlamaAddons.AGENT_COORDINATE in error.message.orEmpty(), error.message)
                assertTrue("LlamaAgent.install()" in error.message.orEmpty(), error.message)
            }
            assertTrue(bridge.decodes.items.isEmpty())
            assertFailsWith<InvalidInputException> { engine.chatReply(listOf(ChatMessage.user("q"))) }
        }
    }

    @Test
    fun parseSeparatesReasoningFromTheAnswer() = runTest {
        val (bridge, agent) = withAgent("<think>plan it</think>The answer")
        openTestEngine(bridge).use { engine ->
            val events = engine.events(listOf(ChatMessage.system("s"), ChatMessage.user("q")), parse)
            assertEquals("plan it", events.reasoning())
            assertEquals("The answer", events.content())
            assertEquals(ChatMessage.assistant("The answer", reasoning = "plan it"), events.reply().message)
            // The agent rendered the prompt; the engine's own renderer was not used.
            assertEquals("agent:<system>s</system><user>q</user><assistant>", bridge.prompt())
            assertTrue(bridge.applies.items.isEmpty())
            val call = agent.sessions.items.single()
            assertEquals(LlamaChatAbi.GENERATION_PROMPT, call.generation)
            assertEquals(listOf("s", "q"), call.contents)
            // Every reasoning delta comes before the first content delta, and none is empty.
            val firstContent = events.indexOfFirst { it is ChatEvent.ContentDelta }
            assertTrue(events.withIndex().none { (i, e) -> e is ChatEvent.ReasoningDelta && i > firstContent })
            assertTrue(
                events.none {
                    (it is ChatEvent.ContentDelta && it.text.isEmpty()) ||
                        (it is ChatEvent.ReasoningDelta && it.text.isEmpty())
                },
            )
        }
        awaitCondition { bridge.live.isEmpty() }
    }

    @Test
    fun hideDropsTheReasoning() = runTest {
        val (bridge, _) = withAgent("<think>secret</think>ok")
        openTestEngine(bridge).use { engine ->
            val events = engine.events(listOf(ChatMessage.user("q")), hide)
            assertTrue(events.none { it is ChatEvent.ReasoningDelta })
            assertEquals("ok", events.content())
            assertNull(events.reply().message.reasoning)
            assertEquals(
                ChatMessage.assistant("ok"),
                engine.chatReply(listOf(ChatMessage.user("q")), GenerationOptions.GREEDY, hide).message,
            )
        }
    }

    @Test
    fun aReplyWithoutReasoningIsAllContent() = runTest {
        val (bridge, _) = withAgent("plain")
        openTestEngine(bridge).use { engine ->
            val reply = engine.chatReply(listOf(ChatMessage.user("q")), GenerationOptions.GREEDY)
            assertEquals(ChatMessage.assistant("plain"), reply.message)
            // The generation's timings (#413) come with the reply.
            assertEquals(reply.tokenCount, assertNotNull(reply.timings).generatedTokens)
        }
    }

    @Test
    fun aCutOffReplyKeepsItsReasoning() = runTest {
        val (bridge, _) = withAgent("<think>long thought</think>never")
        openTestEngine(bridge).use { engine ->
            val events = engine.events(listOf(ChatMessage.user("q")), parse, GenerationOptions.GREEDY.copy(maxTokens = 12))
            val reply = events.reply()
            assertEquals(StopReason.MAX_TOKENS, reply.stopReason)
            assertEquals("long ", reply.message.reasoning)
            assertEquals("", reply.message.content)
            assertEquals(events.reasoning(), reply.message.reasoning)
        }
    }

    @Test
    fun aParsedPrefillStartsTheContent() = runTest {
        val (bridge, agent) = withAgent("world")
        openTestEngine(bridge).use { engine ->
            val events = engine.events(listOf(ChatMessage.user("q"), ChatMessage.assistant("Hello, ")), parse)
            assertEquals("world", events.content())
            assertEquals("Hello, world", events.reply().message.content)
            assertEquals(LlamaChatAbi.GENERATION_CONTINUE, agent.sessions.items.single().generation)
            assertEquals("agent:<user>q</user><assistant>Hello, ", bridge.prompt())
        }
    }

    @Test
    fun builtinFormatsAreNotParsed() = runTest {
        val (bridge, agent) = withAgent("<think>x</think>y")
        openTestEngine(bridge).use { engine ->
            val events = engine.events(listOf(ChatMessage.user("q")), ChatOptions(ChatTemplate.Builtin("chatml")))
            assertEquals("<think>x</think>y", events.content())
            assertNull(events.reply().message.reasoning)
            assertTrue(agent.sessions.items.isEmpty())
        }
    }

    /** A template text that is a builtin name is that format wherever it comes from (llama.cpp's own rule). */
    @Test
    fun aJinjaOrModelTemplateNamingABuiltinFormatIsNotParsed() = runTest {
        val messages = listOf(ChatMessage.user("q"))
        for ((template, modelTemplate) in listOf(ChatTemplate.Jinja("llama3") to null, ChatTemplate.Model to "gemma")) {
            val (bridge, agent) = withAgent("<think>x</think>y")
            bridge.chatTemplate = modelTemplate
            openTestEngine(bridge).use { engine ->
                val options = ChatOptions(template)
                val events = engine.events(messages, options)
                assertEquals("<think>x</think>y", events.content(), "$template")
                assertNull(events.reply().message.reasoning, "$template")
                assertEquals(engine.formatChat(messages, options), bridge.prompt(), "$template")
                assertTrue(agent.sessions.items.isEmpty(), "$template")
            }
        }
    }

    @Test
    fun templateAndParserFailuresAreTerminalErrors() = runTest {
        val (bridge, agent) = withAgent("<think>x</think>y")
        openTestEngine(bridge).use { engine ->
            val bad = engine.events(listOf(ChatMessage.user("q")), ChatOptions(ChatTemplate.Jinja("x {% bad")))
            val error = assertIs<InvalidInputException>(assertIs<ChatEvent.Error>(bad.single()).exception)
            assertTrue("kggml_llama_agent_templates_init" in error.message.orEmpty(), error.message)
            assertTrue("unexpected end of template" in error.message.orEmpty(), error.message)

            agent.feedStatus = LlamaStatus.NATIVE_FAILURE
            val failed = engine.events(listOf(ChatMessage.user("q")), parse)
            val feed = assertIs<NativeFailureException>(assertIs<ChatEvent.Error>(failed.last()).exception)
            assertTrue("parser failure" in feed.message.orEmpty(), feed.message)
            assertFailsWith<NativeFailureException> { engine.chatReply(listOf(ChatMessage.user("q"))) }
        }
        awaitCondition { bridge.live.isEmpty() }
    }

    @Test
    fun missingPromptOrMessageIsANativeFailure() = runTest {
        val (bridge, agent) = withAgent("<think>x</think>y")
        openTestEngine(bridge).use { engine ->
            agent.promptMissing = true
            val noPrompt = engine.events(listOf(ChatMessage.user("q")), parse)
            val prompt = assertIs<NativeFailureException>(assertIs<ChatEvent.Error>(noPrompt.single()).exception)
            assertTrue("kggml_llama_agent_session_prompt" in prompt.message.orEmpty(), prompt.message)

            agent.promptMissing = false
            agent.messageMissing = true
            val noMessage = engine.events(listOf(ChatMessage.user("q")), parse)
            val message = assertIs<NativeFailureException>(assertIs<ChatEvent.Error>(noMessage.last()).exception)
            assertTrue("kggml_llama_agent_session_message" in message.message.orEmpty(), message.message)

            agent.messageMissing = false
            agent.contentMissing = true
            assertFailsWith<NativeFailureException> { engine.chatReply(listOf(ChatMessage.user("q"))) }
        }
        awaitCondition { bridge.live.isEmpty() }
    }

    @Test
    fun agentTemplatesAreCachedPerOverrideAndFreedOnClose() = runTest {
        val (bridge, agent) = withAgent("<think>x</think>y")
        openTestEngine(bridge).use { engine ->
            val first = ChatOptions(ChatTemplate.Jinja("{{ a }}"))
            val second = ChatOptions(ChatTemplate.Jinja("{{ b }}"))
            repeat(2) { assertEquals("y", engine.events(listOf(ChatMessage.user("q")), first).reply().message.content) }
            assertEquals(1, agent.sessions.items.map { it.templates }.distinct().size, "the override's templates are reused")
            // A template that fails to parse keeps the previous override; a new one replaces (and frees) it.
            assertIs<ChatEvent.Error>(engine.events(listOf(ChatMessage.user("q")), ChatOptions(ChatTemplate.Jinja("{% bad"))).single())
            assertEquals("y", engine.events(listOf(ChatMessage.user("q")), first).reply().message.content)
            assertEquals("y", engine.events(listOf(ChatMessage.user("q")), second).reply().message.content)
            assertEquals("y", engine.events(listOf(ChatMessage.user("q")), parse).reply().message.content)
            assertEquals(2, bridge.live.values.count { it == "agent-templates" }, "one for the model, one override")
        }
        awaitCondition { bridge.live.isEmpty() }
    }

    @Test
    fun parsingAModelWithoutATemplateIsInvalidInput() = runTest {
        val (bridge, agent) = withAgent("y")
        bridge.chatTemplate = null
        openTestEngine(bridge).use { engine ->
            val events = engine.events(listOf(ChatMessage.user("q")), parse)
            assertIs<InvalidInputException>(assertIs<ChatEvent.Error>(events.single()).exception)
            assertTrue(agent.sessions.items.isEmpty())
        }
    }

    @Test
    fun aDecodeFailureDuringGenerationIsATerminalError() = runTest {
        val (bridge, _) = withAgent("<think>x</think>y")
        openTestEngine(bridge).use { engine ->
            var decodes = 0
            bridge.onDecode = { _, _, _ -> if (++decodes > 2) LlamaStatus.NATIVE_FAILURE else LlamaStatus.OK }
            val events = engine.events(listOf(ChatMessage.user("q")), parse)
            assertIs<ChatEvent.Error>(events.last())
        }
        awaitCondition { bridge.live.isEmpty() }
    }

    @Test
    fun rawSkipsTheEmptyTextOfAnIncompleteCharacter() = runTest {
        val (bridge, _) = withAgent("é!")
        openTestEngine(bridge).use { engine ->
            val events = engine.events(listOf(ChatMessage.user("q")), raw)
            val deltas = events.filterIsInstance<ChatEvent.ContentDelta>()
            assertTrue(deltas.none { it.text.isEmpty() }, "$deltas")
            assertEquals("é!", events.reply().message.content)
        }
    }

    @Test
    fun chatReplyKeepsTheParsedReasoningAndPassesThinkingThrough() = runTest {
        val (bridge, agent) = withAgent("<think>x</think>y")
        openTestEngine(bridge).use { engine ->
            for (thinking in listOf(true, false)) {
                val reply = engine.chatReply(
                    listOf(ChatMessage.user("q")),
                    GenerationOptions.GREEDY,
                    ChatOptions(enableThinking = thinking),
                )
                assertEquals("x", reply.message.reasoning)
                assertEquals("y", reply.message.content)
            }
            assertEquals(listOf(1, 0), agent.sessions.items.map { it.enableThinking })
        }
    }

    @Test
    fun anEmptyConversationIsInvalidInput() = runTest {
        val (bridge, _) = withAgent("y")
        openTestEngine(bridge).use { engine ->
            val events = engine.events(emptyList(), parse)
            assertIs<InvalidInputException>(assertIs<ChatEvent.Error>(events.single()).exception)
        }
    }

    @Test
    fun stopSequencesEndAParsedReply() = runTest {
        val (bridge, _) = withAgent("<think>x</think>yz!")
        openTestEngine(bridge).use { engine ->
            val stop = GenerationOptions.GREEDY.copy(stopSequences = listOf("!", "zz"))
            val reply = engine.chatReply(listOf(ChatMessage.user("q")), stop)
            assertEquals(StopReason.STOP_SEQUENCE, reply.stopReason)
            assertEquals("x", reply.message.reasoning)
        }
    }

    @Test
    fun anAbandonedCollectionFreesItsParserSession() = runTest {
        val (bridge, _) = withAgent("<think>abcdef</think>ghij")
        openTestEngine(bridge).use { engine ->
            val first = withContext(Dispatchers.Default) {
                withTimeout(10.seconds) { engine.chatEvents(listOf(ChatMessage.user("q")), GenerationOptions.GREEDY).first() }
            }
            assertIs<ChatEvent.ReasoningDelta>(first)
            awaitCondition { bridge.live.values.none { it == "agent-session" } }
            // The engine keeps working, with the same cached agent templates.
            assertEquals("ghij", engine.chatReply(listOf(ChatMessage.user("q")), GenerationOptions.GREEDY).message.content)
            assertEquals(1, bridge.live.values.count { it == "agent-templates" })
        }
        awaitCondition { bridge.live.isEmpty() }
    }

    @Test
    fun chatIgnoresTheReasoningOption() = runTest {
        val (bridge, agent) = withAgent("<think>x</think>y")
        openTestEngine(bridge).use { engine ->
            val events = withContext(Dispatchers.Default) { engine.chat(listOf(ChatMessage.user("q")), GenerationOptions.GREEDY).toList() }
            assertEquals("<think>x</think>y", events.filterIsInstance<TokenEvent.Token>().joinToString("") { it.text })
            assertTrue(agent.sessions.items.isEmpty())
            assertEquals(1, bridge.applies.items.size)
        }
    }
}
