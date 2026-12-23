package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.NativeFailureException
import com.donfuldauer.kggml.core.StopReason
import com.donfuldauer.kggml.llama.grammar.Json
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout

/** Tool calling in chat (#408): tool definitions, tool messages, parsed tool calls and the tool-call grammar. */
class LlamaToolCallsTest {
    private val clock = ChatTool("current_time", "The current time")
    private val calculator = ChatTool(
        "calculate",
        "Evaluates an arithmetic expression",
        """{"type":"object","properties":{"expression":{"type":"string"}},"required":["expression"]}""",
    )
    private val tools = ChatOptions(tools = listOf(clock, calculator))

    private fun withAgent(script: String): Pair<FakeLlamaBridge, FakeAgentBridge> {
        val bridge = FakeLlamaBridge(contextSize = 512, script = FakeLlamaBridge.tokensOf(script))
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

    private fun List<ChatEvent>.reply() = assertIs<ChatEvent.Completed>(last()).reply

    private fun List<ChatEvent>.error() = assertIs<ChatEvent.Error>(single()).exception

    private fun json(text: String?) = assertIs<Json.Obj>(Json.parse(assertNotNull(text)))

    @Test
    fun toolCallsAreParsedStreamedAndReturned() = runTest {
        val (bridge, agent) = withAgent("Let me check.[[current_time|{}]][[calculate|{\"expression\":\"6*7\"}]]")
        openTestEngine(bridge).use { engine ->
            val events = engine.events(listOf(ChatMessage.user("What time is it, and 6*7?")), tools)
            val parsed = events.filterIsInstance<ChatEvent.ToolCallParsed>()
            assertEquals(listOf(0, 1), parsed.map { it.index })
            assertEquals(listOf("current_time", "calculate"), parsed.map { it.call.name })
            assertEquals("{\"expression\":\"6*7\"}", parsed[1].call.argumentsJson)
            // Each call is streamed once it is complete, before the reply ends.
            assertTrue(events.indexOf(parsed[1]) < events.lastIndex)
            val reply = events.reply()
            assertEquals("Let me check.", reply.message.content)
            assertEquals(parsed.map { it.call }, reply.message.toolCalls)
            assertEquals("Let me check.", events.filterIsInstance<ChatEvent.ContentDelta>().joinToString("") { it.text })
            // Made-up ids: distinct, and the same in the events and the reply.
            val ids = reply.message.toolCalls.map { it.id }
            assertTrue(ids.all { it.startsWith("call_") && it.length == "call_".length + 24 }, ids.toString())
            assertEquals(2, ids.toSet().size)

            val request = json(agent.sessions.items.single().toolsJson)
            val described = assertIs<Json.Arr>(request["tools"]).items.map { assertIs<Json.Obj>(it) }
            assertEquals(Json.Str("function"), described[0]["type"])
            val function = assertIs<Json.Obj>(described[1]["function"])
            assertEquals(Json.Str("calculate"), function["name"])
            assertEquals(Json.Str("Evaluates an arithmetic expression"), function["description"])
            assertEquals(Json.parse(calculator.parametersJsonSchema), function["parameters"])
            assertEquals(Json.Str("auto"), request["tool_choice"])
            assertEquals(Json.Bool(false), request["parallel_tool_calls"])
            assertNull(request["messages"], "no message has tool data")
        }
    }

    @Test
    fun theFormatsOwnIdsAreKept() = runTest {
        val (bridge, agent) = withAgent("[[current_time|{}]]")
        agent.callIds = true
        openTestEngine(bridge).use { engine ->
            val reply = engine.chatReply(listOf(ChatMessage.user("time?")), GenerationOptions.GREEDY, tools)
            assertEquals(listOf(ToolCall("id0", "current_time", "{}")), reply.message.toolCalls)
        }
    }

    @Test
    fun theToolCallGrammarAndStopsReachTheSampler() = runTest {
        val (bridge, _) = withAgent("ok")
        openTestEngine(bridge).use { engine ->
            engine.chatReply(listOf(ChatMessage.user("q")), GenerationOptions.GREEDY, tools)
            val raw = bridge.samplers.items.single()
            assertEquals("root ::= [a-z]+", raw.grammar)
            assertEquals("root", raw.grammarRoot)
            assertTrue(raw.grammarLazy)
            assertEquals(listOf("\\[\\["), raw.grammarTriggerPatterns)
            assertEquals(listOf(7), raw.grammarTriggerTokens)
            assertEquals(emptyList(), raw.grammarPrefill, "a lazy grammar has no prefill")
        }
    }

    @Test
    fun aRequiredCallConstrainsFromTheGenerationPrompt() = runTest {
        val (bridge, agent) = withAgent("[[current_time|{}]]")
        agent.constraintsJson =
            """{"grammar":"root ::= \"x\"","lazy":false,"trigger_patterns":[],"trigger_tokens":[],"prefill":[4,5],"stops":[]}"""
        openTestEngine(bridge).use { engine ->
            val required = tools.copy(toolChoice = ToolChoice.Required)
            assertEquals(1, engine.chatReply(listOf(ChatMessage.user("q")), GenerationOptions.GREEDY, required).message.toolCalls.size)
            val raw = bridge.samplers.items.single()
            assertEquals(false, raw.grammarLazy)
            assertEquals(listOf(4, 5), raw.grammarPrefill)
            assertEquals(Json.Str("required"), json(agent.sessions.items.single().toolsJson)["tool_choice"])

            engine.chatReply(
                listOf(ChatMessage.user("q")),
                GenerationOptions.GREEDY,
                tools.copy(toolChoice = ToolChoice.Named("calculate")),
            )
            val named = assertIs<Json.Obj>(json(agent.sessions.items.last().toolsJson)["tool_choice"])
            assertEquals(Json.Str("calculate"), assertIs<Json.Obj>(named["function"])["name"])
        }
    }

    @Test
    fun theTemplatesStopStringsEndTheReply() = runTest {
        val (bridge, _) = withAgent("done<stop>more")
        openTestEngine(bridge).use { engine ->
            val reply = engine.chatReply(listOf(ChatMessage.user("q")), GenerationOptions.GREEDY, tools)
            assertEquals(StopReason.STOP_SEQUENCE, reply.stopReason)
        }
    }

    @Test
    fun withoutAGrammarOrStopsNothingChanges() = runTest {
        val (bridge, agent) = withAgent("ok")
        agent.constraintsJson = """{"grammar":"","lazy":false,"trigger_patterns":[],"trigger_tokens":[],"prefill":[],"stops":[]}"""
        openTestEngine(bridge).use { engine ->
            engine.chatReply(listOf(ChatMessage.user("q")), GenerationOptions.GREEDY, tools.copy(toolChoice = ToolChoice.None))
            val raw = bridge.samplers.items.single()
            assertNull(raw.grammar)
            assertEquals(false, raw.grammarLazy)
            assertEquals(Json.Str("none"), json(agent.sessions.items.single().toolsJson)["tool_choice"])
        }
    }

    @Test
    fun toolResultsAndEarlierCallsAreRendered() = runTest {
        val (bridge, agent) = withAgent("It is noon.")
        openTestEngine(bridge).use { engine ->
            val call = ToolCall("c1", "current_time", "{}")
            val history = listOf(
                ChatMessage.system("Be brief."),
                ChatMessage.user("Time?"),
                ChatMessage.assistant("", toolCalls = listOf(call)),
                ChatMessage.tool("c1", "12:00"),
            )
            val reply = engine.chatReply(history, GenerationOptions.GREEDY, tools)
            assertEquals("It is noon.", reply.message.content)
            assertEquals(emptyList(), reply.message.toolCalls)
            val session = agent.sessions.items.single()
            assertEquals(
                listOf(LlamaChatAbi.ROLE_SYSTEM, LlamaChatAbi.ROLE_USER, LlamaChatAbi.ROLE_ASSISTANT, LlamaAgentBridge.ROLE_TOOL),
                session.roles,
            )
            assertEquals(LlamaChatAbi.GENERATION_PROMPT, session.generation, "a final TOOL message is answered")
            val messages = assertIs<Json.Arr>(json(session.toolsJson)["messages"]).items.map { assertIs<Json.Obj>(it) }
            assertEquals(4, messages.size)
            assertTrue(messages[0].members.isEmpty())
            val calls = assertIs<Json.Arr>(messages[2]["tool_calls"]).items.map { assertIs<Json.Obj>(it) }
            assertEquals(Json.Str("c1"), calls.single()["id"])
            assertEquals(Json.Str("current_time"), calls.single()["name"])
            assertEquals(Json.Str("{}"), calls.single()["arguments"])
            assertEquals(Json.Str("c1"), messages[3]["tool_call_id"])
            assertEquals(Json.Str("current_time"), messages[3]["name"], "the tool's name is found from the call it answers")

            // Without tools in the options, the history's tool data still goes to the add-on.
            engine.chatReply(history, GenerationOptions.GREEDY)
            val plain = json(agent.sessions.items.last().toolsJson)
            assertNull(plain["tools"])
            assertNotNull(plain["messages"])
            // An unknown call id gets no name.
            engine.chatReply(listOf(ChatMessage.user("q"), ChatMessage.tool("zz", "r")), GenerationOptions.GREEDY)
            val unknown = assertIs<Json.Arr>(json(agent.sessions.items.last().toolsJson)["messages"]).items.map { assertIs<Json.Obj>(it) }
            assertNull(unknown[1]["name"])
        }
    }

    @Test
    fun aChatWithoutToolsSendsNoToolsObject() = runTest {
        val (bridge, agent) = withAgent("hi")
        openTestEngine(bridge).use { engine ->
            engine.chatReply(listOf(ChatMessage.user("q")), GenerationOptions.GREEDY)
            assertNull(agent.sessions.items.single().toolsJson)
            assertNull(bridge.samplers.items.single().grammar)
        }
    }

    @Test
    fun toolCallingNeedsAParsedChat() = runTest {
        val (bridge, agent) = withAgent("hi")
        openTestEngine(bridge).use { engine ->
            val user = listOf(ChatMessage.user("q"))
            val raw = tools.copy(reasoning = ChatReasoning.RAW)
            assertTrue(ChatTools.NEEDS_PARSING in engine.events(user, raw).error().message.orEmpty())
            assertFailsWith<InvalidInputException> { engine.chatText(user, GenerationOptions.GREEDY, tools) }
            assertFailsWith<InvalidInputException> { engine.formatChat(listOf(ChatMessage.user("q"), ChatMessage.tool("c", "r"))) }
            val builtin = engine.events(user, tools.copy(template = ChatTemplate.Builtin("chatml"))).error()
            assertTrue("builtin" in builtin.message.orEmpty(), builtin.message)
            // A Jinja text that is a builtin name is that format, so it is rejected the same way (but "chatml", below).
            val named = engine.events(user, tools.copy(template = ChatTemplate.Jinja("llama3"))).error()
            assertIs<InvalidInputException>(named)
            assertEquals(builtin.message, named.message)
            assertTrue(agent.sessions.items.isEmpty())
            assertTrue(bridge.decodes.items.isEmpty())
        }
    }

    /** llama.cpp's chat layer has a Jinja template for the text `chatml`, unlike for the other builtin names. */
    @Test
    fun theTemplateTextChatmlIsParsedAndCanUseTools() = runTest {
        for ((template, modelTemplate) in listOf(ChatTemplate.Jinja("chatml") to null, ChatTemplate.Model to "chatml")) {
            val (bridge, agent) = withAgent("hi")
            bridge.chatTemplate = modelTemplate
            openTestEngine(bridge).use { engine ->
                val reply = engine.chatReply(listOf(ChatMessage.user("q")), GenerationOptions.GREEDY, tools.copy(template = template))
                assertEquals("hi", reply.message.content, "$template")
                assertNotNull(json(agent.sessions.items.single().toolsJson)["tools"], "$template")
            }
        }
    }

    @Test
    fun toolsNeedTheAgentAddOn() = runTest {
        val bridge = FakeLlamaBridge(contextSize = 256, script = FakeLlamaBridge.tokensOf("k"))
        openTestEngine(bridge).use { engine ->
            val error = engine.events(listOf(ChatMessage.user("q")), tools).error()
            assertIs<InvalidInputException>(error)
            assertTrue(LlamaAddons.AGENT_COORDINATE in error.message.orEmpty(), error.message)
        }
    }

    @Test
    fun invalidToolUseIsInvalidInput() = runTest {
        val (bridge, agent) = withAgent("hi")
        openTestEngine(bridge).use { engine ->
            val user = listOf(ChatMessage.user("q"))
            suspend fun fails(
                messages: List<ChatMessage>,
                chatOptions: ChatOptions,
                expected: String,
                options: GenerationOptions = GenerationOptions.GREEDY,
            ) {
                val error = assertIs<InvalidInputException>(engine.events(messages, chatOptions, options).error())
                assertTrue(expected in error.message.orEmpty(), "expected \"$expected\" in: ${error.message}")
            }
            fails(user, tools, "cannot be used together", GenerationOptions.GREEDY.copy(grammar = LlamaGrammar.gbnf("root ::= \"a\"")))
            fails(user, ChatOptions(tools = listOf(clock, clock)), "more than once")
            fails(user, ChatOptions(tools = List(ChatTool.MAX_TOOLS + 1) { ChatTool("t$it", "") }), "at most")
            fails(user, ChatOptions(tools = listOf(ChatTool("x", "", "[1]"))), "not a JSON object")
            fails(user, ChatOptions(tools = listOf(ChatTool("x", "", "{"))), "not a JSON object")
            val long = "{\"description\":\"" + "a".repeat(ChatTool.MAX_SCHEMA_LENGTH) + "\"}"
            fails(user, ChatOptions(tools = listOf(ChatTool("x", "", long))), "longer than")
            fails(user, tools.copy(toolChoice = ToolChoice.Named("nope")), "names no tool")
            val badArguments =
                listOf(
                    ChatMessage.user("q"),
                    ChatMessage.assistant("", toolCalls = listOf(ToolCall("a", "f", "{"))),
                    ChatMessage.tool("a", "r"),
                )
            fails(badArguments, tools, "are not JSON")
            val continued = listOf(ChatMessage.user("q"), ChatMessage.assistant("x", toolCalls = listOf(ToolCall("a", "f", "{}"))))
            fails(continued, tools, "cannot be continued")
            fails(
                listOf(ChatMessage.user("q"), ChatMessage.assistant("{")),
                tools.copy(toolChoice = ToolChoice.Required),
                "cannot be continued",
            )
            assertTrue(bridge.decodes.items.isEmpty())
            assertTrue(agent.sessions.items.isEmpty())
        }
    }

    @Test
    fun addOnFailuresAreTypedErrors() = runTest {
        for (failure in listOf("calls", "constraints")) {
            val (bridge, agent) = withAgent("[[current_time|{}]]")
            when (failure) {
                "calls" -> agent.callsMissing = true
                else -> agent.constraintsMissing = true
            }
            openTestEngine(bridge).use { engine ->
                val events = engine.events(listOf(ChatMessage.user("q")), tools)
                assertIs<NativeFailureException>(assertIs<ChatEvent.Error>(events.last()).exception, failure)
            }
            awaitLiveEmpty(bridge)
        }
        val (bridge, agent) = withAgent("x")
        agent.constraintsJson = "[]"
        openTestEngine(bridge).use { engine ->
            assertIs<InvalidInputException>(engine.events(listOf(ChatMessage.user("q")), tools).error())
        }
    }

    private suspend fun awaitLiveEmpty(bridge: FakeLlamaBridge) {
        com.donfuldauer.kggml.testing.awaitCondition { bridge.live.isEmpty() }
    }

    @Test
    fun messageAndToolValidation() {
        assertFailsWith<IllegalArgumentException> { ChatMessage(ChatRole.TOOL, "r") }
        assertFailsWith<IllegalArgumentException> { ChatMessage(ChatRole.USER, "u", toolCallId = "c") }
        assertFailsWith<IllegalArgumentException> { ChatMessage.tool(" ", "r") }
        assertFailsWith<IllegalArgumentException> { ChatMessage(ChatRole.USER, "u", toolCalls = listOf(ToolCall("a", "f", "{}"))) }
        assertFailsWith<IllegalArgumentException> { ToolCall("a", " ", "{}") }
        assertFailsWith<IllegalArgumentException> { ChatTool("", "") }
        assertFailsWith<IllegalArgumentException> { ChatTool("a b", "") }
        assertFailsWith<IllegalArgumentException> { ChatTool("ä", "") }
        assertFailsWith<IllegalArgumentException> { ChatTool("a".repeat(65), "") }
        assertEquals("a-b_C9", ChatTool("a-b_C9", "").name)
        assertEquals(ChatTool.NO_PARAMETERS, ChatTool("t", "d").parametersJsonSchema)
        val calls = mutableListOf(ToolCall("a", "f", "{}"))
        val message = ChatMessage.assistant("", toolCalls = calls)
        calls.clear()
        assertEquals(1, message.toolCalls.size, "the list is copied")
        assertEquals(ChatMessage(ChatRole.TOOL, "r", toolCallId = "c"), ChatMessage.tool("c", "r"))
    }

    @Test
    fun madeUpIdsAreStablePerIndex() {
        val ids = ToolCallIds(Random(1))
        val second = ids.of(1)
        assertEquals(second, ids.of(1))
        assertTrue(ids.of(0) != second)
        val calls = ChatTools.parseCalls("""[{"id":"","name":"f","arguments":"{}"},{"id":"x","arguments":"[]"}]""", ids)
        assertEquals(listOf(ToolCall(ids.of(0), "f", "{}"), ToolCall("x", "unknown", "[]")), calls)
        // The parser may report a name of Unicode whitespace only, which ToolCall rejects like an empty one.
        for (blank in listOf(" ", "\u3000", "\u00A0")) {
            assertEquals("unknown", ChatTools.parseCalls("""[{"id":"x","name":"$blank","arguments":"{}"}]""", ids).single().name)
        }
        assertFailsWith<InvalidInputException> { ChatTools.parseCalls("{}", ids) }
        assertFailsWith<InvalidInputException> { ChatTools.parseCalls("[1]", ids) }
        assertNull(ChatTools.parseConstraints("""{"grammar":"","stops":[""]}"""))
        assertNotNull(ChatTools.parseConstraints("""{"stops":["x"]}"""))
    }
}
