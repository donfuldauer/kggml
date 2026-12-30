package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.StopReason
import com.donfuldauer.kggml.core.TokenEvent
import com.donfuldauer.kggml.testing.ConcurrentLog
import com.donfuldauer.kggml.testing.awaitCondition
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNotEquals
import kotlin.test.assertNull
import kotlin.test.assertSame
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.buffer
import kotlinx.coroutines.flow.onEach
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout

/** [LlamaEngine.chat] / [LlamaEngine.chatText] / [LlamaEngine.formatChat] against [FakeLlamaBridge]. */
class LlamaChatTest {
    private val projector = "/models/mmproj.gguf"
    private val image = LlamaImage.Encoded(FakeLlamaBridge.IMAGE_MAGIC + byteArrayOf(1))
    private val rgb = LlamaImage.Rgb(1, 1, ByteArray(3))
    private val marker = FakeLlamaBridge.MARKER

    private suspend fun LlamaEngine.collectChat(
        messages: List<ChatMessage>,
        options: GenerationOptions = GenerationOptions.GREEDY,
        chatOptions: ChatOptions = ChatOptions.DEFAULT,
    ): List<TokenEvent> = withContext(Dispatchers.Default) { withTimeout(10.seconds) { chat(messages, options, chatOptions).toList() } }

    private fun List<TokenEvent>.text() = filterIsInstance<TokenEvent.Token>().joinToString("") { it.text }

    private fun List<TokenEvent>.invalidInput(): InvalidInputException =
        assertIs<InvalidInputException>(assertIs<TokenEvent.Error>(single()).exception)

    // ---- public types -------------------------------------------------------------------------------------

    @Test
    fun chatTypesValidateTheirArguments() {
        assertFailsWith<IllegalArgumentException> { ChatMessage(ChatRole.ASSISTANT, "x", listOf(image)) }
        assertFailsWith<IllegalArgumentException> { ChatMessage(ChatRole.SYSTEM, "x", listOf(image)) }
        assertFailsWith<IllegalArgumentException> { ChatTemplate.Jinja(" ") }
        assertFailsWith<IllegalArgumentException> { ChatTemplate.Builtin("") }
        assertFailsWith<IllegalArgumentException> { ChatOptions(templateVariablesJson = "  ") }
        assertEquals(ChatMessage(ChatRole.SYSTEM, "s"), ChatMessage.system("s"))
        assertEquals(ChatMessage(ChatRole.ASSISTANT, "a"), ChatMessage.assistant("a"))
        val images = mutableListOf<LlamaImage>(image)
        val user = ChatMessage.user("u", images)
        images.clear()
        assertEquals(listOf<LlamaImage>(image), user.media, "user() copies the media list")
        assertEquals(ChatTemplate.Model, ChatOptions.DEFAULT.template)
        assertNull(ChatOptions.DEFAULT.enableThinking)
        assertNull(ChatOptions.DEFAULT.templateVariablesJson)
    }

    @Test
    fun jinjaTemplatesCompareBySourceAndHideItInToString() {
        val source = "{{ messages }} secret"
        assertEquals(ChatTemplate.Jinja(source), ChatTemplate.Jinja(source))
        assertEquals(ChatTemplate.Jinja(source).hashCode(), ChatTemplate.Jinja(source).hashCode())
        assertNotEquals(ChatTemplate.Jinja(source), ChatTemplate.Jinja("other"))
        assertNotEquals<ChatTemplate>(ChatTemplate.Jinja("chatml"), ChatTemplate.Builtin("chatml"))
        assertFalse("secret" in ChatTemplate.Jinja(source).toString())
        assertEquals(ChatTemplate.Builtin("chatml"), ChatTemplate.Builtin("chatml"))
    }

    // ---- rendering and tokenization -----------------------------------------------------------------------

    @Test
    fun chatStreamsTheReplyToTheRenderedConversation() = runTest {
        val bridge = FakeLlamaBridge(contextSize = 256, script = FakeLlamaBridge.tokensOf("hey"))
        openTestEngine(bridge).use { engine ->
            assertEquals(FakeLlamaBridge.FAKE_TEMPLATE, engine.chatTemplate)
            val events = engine.collectChat(listOf(ChatMessage.system("Be brief."), ChatMessage.user("Hi")))
            assertEquals("hey", events.text())
            val completed = assertIs<TokenEvent.Completed>(events.last())
            assertEquals(TokenEvent.Completed(3, StopReason.END_OF_GENERATION), completed.copy(timings = null))
            val apply = bridge.applies.items.single()
            assertEquals(listOf(LlamaChatAbi.ROLE_SYSTEM, LlamaChatAbi.ROLE_USER), apply.roles)
            assertEquals(listOf("Be brief.", "Hi"), apply.contents)
            assertTrue(apply.addGenerationPrompt)
            assertEquals(-1, apply.enableThinking)
            assertNull(apply.variablesJson)
            val prompt = "<system>Be brief.</system><user>Hi</user><assistant>"
            assertEquals(listOf(FakeLlamaBridge.BOS) + FakeLlamaBridge.tokensOf(prompt), bridge.decodes.items.first().tokens)
        }
    }

    @Test
    fun renderedPromptIsTokenizedWithSpecialTokensWhateverTheGenerationOptionsSay() = runTest {
        val bridge = FakeLlamaBridge(contextSize = 256, script = FakeLlamaBridge.tokensOf("k"))
        openTestEngine(bridge).use { engine ->
            val options = GenerationOptions.GREEDY.copy(addSpecialTokens = false, parseSpecialTokens = false)
            engine.chatText(listOf(ChatMessage.user("Hi")), options)
            assertEquals(
                TextTokenizeCall("<user>Hi</user><assistant>", addSpecial = true, parseSpecial = true),
                bridge.textTokenizes.items.single(),
            )
            engine.generateText("raw", options)
            assertEquals(TextTokenizeCall("raw", addSpecial = false, parseSpecial = false), bridge.textTokenizes.items.last())
        }
    }

    @Test
    fun followUpTurnEvaluatesOnlyTheTokensAfterTheSharedPrefix() = runTest {
        val bridge = FakeLlamaBridge(contextSize = 256, script = FakeLlamaBridge.tokensOf("hey"))
        openTestEngine(bridge).use { engine ->
            val first = listOf(ChatMessage.user("hi"))
            val reply = engine.chatText(first, GenerationOptions.GREEDY)
            assertEquals("hey", reply.text)
            val firstPrompt = "<user>hi</user><assistant>"
            // BOS + prompt + reply: the end-of-turn token is never decoded.
            assertEquals(1 + firstPrompt.length + 3, engine.sessionTokenCount)
            val before = bridge.decodes.items.size
            engine.chatText(first + ChatMessage.assistant(reply.text) + ChatMessage.user("more"), GenerationOptions.GREEDY)
            val prompt = bridge.decodes.items[before]
            assertEquals(1 + firstPrompt.length + 3, prompt.pos0, "the earlier turns come from the KV cache")
            assertEquals(FakeLlamaBridge.tokensOf("</assistant><user>more</user><assistant>"), prompt.tokens)
        }
    }

    @Test
    fun restoredSessionPlusTheFullHistoryEvaluatesOnlyTheNewTurn() = runTest {
        val bridge = FakeLlamaBridge(contextSize = 256, script = FakeLlamaBridge.tokensOf("ok"))
        openTestEngine(bridge).use { engine ->
            val first = listOf(ChatMessage.system("s"), ChatMessage.user("q"))
            val reply = engine.chatText(first, GenerationOptions.GREEDY).text
            val saved = engine.saveSession()
            val savedCount = engine.sessionTokenCount
            engine.clearSession()
            engine.restoreSession(saved)
            val before = bridge.decodes.items.size
            engine.chatText(first + ChatMessage.assistant(reply) + ChatMessage.user("q2"), GenerationOptions.GREEDY)
            val prompt = bridge.decodes.items[before]
            assertEquals(savedCount, prompt.pos0)
            assertEquals(FakeLlamaBridge.tokensOf("</assistant><user>q2</user><assistant>"), prompt.tokens)
        }
    }

    @Test
    fun templateVariablesAndTheThinkingSwitchReachTheRenderer() = runTest {
        val bridge = FakeLlamaBridge(contextSize = 256, script = FakeLlamaBridge.tokensOf("k"))
        openTestEngine(bridge).use { engine ->
            val messages = listOf(ChatMessage.user("Hi"))
            engine.chatText(messages, chatOptions = ChatOptions(enableThinking = true, templateVariablesJson = """{"date_string":"x"}"""))
            assertEquals(1, bridge.applies.items.last().enableThinking)
            assertEquals("""{"date_string":"x"}""", bridge.applies.items.last().variablesJson)
            engine.chatText(messages, chatOptions = ChatOptions(enableThinking = false))
            assertEquals(0, bridge.applies.items.last().enableThinking)
            assertNull(bridge.applies.items.last().variablesJson)
            val error = assertFailsWith<InvalidInputException> {
                engine.chatText(messages, chatOptions = ChatOptions(templateVariablesJson = "[1]"))
            }
            assertTrue("JSON object" in error.message.orEmpty(), error.message)
        }
    }

    // ---- message validation -------------------------------------------------------------------------------

    @Test
    fun invalidConversationsAreTerminalInvalidInputErrors() = runTest {
        val bridge = FakeLlamaBridge(contextSize = 256, script = FakeLlamaBridge.tokensOf("k"))
        openTestEngine(bridge).use { engine ->
            val cases = mapOf(
                emptyList<ChatMessage>() to "must not be empty",
                listOf(ChatMessage.system("only")) to "last message",
                listOf(ChatMessage.user("q"), ChatMessage.system("late"), ChatMessage.user("q2")) to "system messages must come first",
                listOf(ChatMessage.user("$marker no image")) to "1 media marker(s) for 0 media item(s)",
                listOf(ChatMessage.user("describe\u0000 this", listOf(image))) to "must not contain NUL",
                listOf(ChatMessage.user("$marker$marker", listOf(image))) to "2 media marker(s) for 1 media item(s)",
            )
            for ((messages, expected) in cases) {
                val error = engine.collectChat(messages).invalidInput()
                assertTrue(expected in error.message.orEmpty(), "${error.message} should mention '$expected'")
            }
            assertTrue(bridge.samplers.items.isEmpty(), "no generation started")
            assertTrue(bridge.decodes.items.isEmpty())
            assertTrue(bridge.applies.items.isEmpty(), "validation happens before rendering")
            // Several system messages at the start are fine.
            assertEquals("k", engine.chatText(listOf(ChatMessage.system("a"), ChatMessage.system("b"), ChatMessage.user("q"))).text)
        }
    }

    // ---- templates ----------------------------------------------------------------------------------------

    @Test
    fun modelWithoutATemplateNeedsAnOverride() = runTest {
        val bridge = FakeLlamaBridge(contextSize = 256, script = FakeLlamaBridge.tokensOf("k"), chatTemplate = null)
        openTestEngine(bridge).use { engine ->
            assertNull(engine.chatTemplate)
            val error = engine.collectChat(listOf(ChatMessage.user("Hi"))).invalidInput()
            assertTrue("ChatTemplate.Builtin(\"chatml\")" in error.message.orEmpty(), error.message)
            assertTrue("ChatTemplate.Jinja" in error.message.orEmpty(), error.message)
            assertTrue(bridge.templateInits.items.isEmpty())
            assertFailsWith<InvalidInputException> { engine.formatChat(listOf(ChatMessage.user("Hi"))) }

            val chatml = ChatOptions(template = ChatTemplate.Builtin("chatml"))
            assertEquals("[chatml]<user>Hi</user><assistant>", engine.formatChat(listOf(ChatMessage.user("Hi")), chatml))
            assertEquals("k", engine.chatText(listOf(ChatMessage.user("Hi")), chatOptions = chatml).text)
            assertEquals(
                TemplateInitCall(bridge.templateInits.items.single().model, "chatml", LlamaChatAbi.KIND_BUILTIN),
                bridge.templateInits.items.single(),
            )
        }
    }

    @Test
    fun templateFailuresCarryTheNativeMessage() = runTest {
        val bridge = FakeLlamaBridge(contextSize = 256, script = FakeLlamaBridge.tokensOf("k"))
        openTestEngine(bridge).use { engine ->
            val messages = listOf(ChatMessage.user("Hi"))
            val parse = engine.collectChat(messages, chatOptions = ChatOptions(ChatTemplate.Jinja("x {% bad"))).invalidInput()
            assertTrue("line 1, column 3" in parse.message.orEmpty(), parse.message)
            assertTrue("kggml_llama_chat_template_init" in parse.message.orEmpty(), parse.message)

            val unknown = assertFailsWith<InvalidInputException> {
                engine.formatChat(messages, ChatOptions(ChatTemplate.Builtin("nope")))
            }
            assertTrue("nope" in unknown.message.orEmpty() && "chatml, gemma, llama3" in unknown.message.orEmpty(), unknown.message)

            bridge.applyStatus = LlamaStatus.INVALID_ARGUMENT
            val raised = assertFailsWith<InvalidInputException> { engine.chatText(messages) }
            assertTrue("Conversation roles must alternate" in raised.message.orEmpty(), raised.message)
            bridge.applyStatus = LlamaStatus.OK
            assertEquals("k", engine.chatText(messages).text, "the engine stays usable")
        }
        awaitCondition { bridge.live.isEmpty() }
    }

    @Test
    fun jinjaOverridesUseAutoKindAndTheModelTemplatePassesNoSource() = runTest {
        val bridge = FakeLlamaBridge(contextSize = 256)
        openTestEngine(bridge).use { engine ->
            val messages = listOf(ChatMessage.user("Hi"))
            assertEquals("<user>Hi</user><assistant>", engine.formatChat(messages))
            assertEquals("<user>Hi</user>", engine.formatChat(messages, addGenerationPrompt = false))
            assertEquals("[my]<user>Hi</user><assistant>", engine.formatChat(messages, ChatOptions(ChatTemplate.Jinja("my"))))
            val inits = bridge.templateInits.items
            assertEquals(listOf(null to LlamaChatAbi.KIND_AUTO, "my" to LlamaChatAbi.KIND_AUTO), inits.map { it.source to it.kind })
        }
    }

    @Test
    fun formatChatAcceptsAnyLastRoleButStillValidates() = runTest {
        val bridge = FakeLlamaBridge(contextSize = 256)
        openTestEngine(bridge).use { engine ->
            assertEquals("<system>s</system>", engine.formatChat(listOf(ChatMessage.system("s")), addGenerationPrompt = false))
            // A final assistant message is continued (#407).
            assertEquals("<user>q</user><assistant>a", engine.formatChat(listOf(ChatMessage.user("q"), ChatMessage.assistant("a"))))
            assertFailsWith<InvalidInputException> { engine.formatChat(emptyList()) }
            assertFailsWith<InvalidInputException> { engine.formatChat(listOf(ChatMessage.user("q"), ChatMessage.system("s"))) }
            assertEquals(0, engine.sessionTokenCount, "formatting never touches the session")
            assertTrue(bridge.decodes.items.isEmpty())
        }
    }

    @Test
    fun templateHandlesAreCachedAndFreedOnceBeforeTheModel() = runTest {
        val bridge = FakeLlamaBridge(contextSize = 256, script = FakeLlamaBridge.tokensOf("k"))
        val engine = openTestEngine(bridge)
        val messages = listOf(ChatMessage.user("Hi"))
        engine.chatText(messages)
        engine.chatText(messages)
        engine.formatChat(messages)
        assertEquals(1, bridge.templateInits.items.size, "the model's template is parsed once")
        val chatml = ChatOptions(ChatTemplate.Builtin("chatml"))
        engine.formatChat(messages, chatml)
        engine.chatText(messages, chatOptions = chatml)
        assertEquals(2, bridge.templateInits.items.size, "the override slot keeps its template")
        assertEquals(2, bridge.live.values.count { it == "template" })
        engine.formatChat(messages, ChatOptions(ChatTemplate.Jinja("other")))
        assertEquals(3, bridge.templateInits.items.size)
        assertEquals(2, bridge.live.values.count { it == "template" }, "a new override replaces the previous one")
        assertEquals(1, bridge.frees.items.count { it == "template" })
        // A failed override leaves the slot as it was.
        assertFailsWith<InvalidInputException> { engine.formatChat(messages, ChatOptions(ChatTemplate.Jinja("{% bad"))) }
        assertEquals(2, bridge.live.values.count { it == "template" })
        engine.formatChat(messages, ChatOptions(ChatTemplate.Jinja("other")))
        assertEquals(4, bridge.templateInits.items.size, "the failed init is the only new one")
        engine.close()
        awaitCondition { bridge.live.isEmpty() }
        val frees = bridge.frees.items.filter { it != "sampler" }
        assertEquals(3, frees.count { it == "template" }, "every template freed exactly once")
        assertEquals("model", frees.last())
        assertTrue(frees.indexOfLast { it == "template" } < frees.indexOf("model"))
    }

    @Test
    fun closeRacingARunningChatFreesTheTemplatesBeforeTheModel() = runTest {
        val bridge = FakeLlamaBridge(contextSize = 256, script = List(50) { FakeLlamaBridge.tokensOf("y").single() })
        val engine = openTestEngine(bridge)
        bridge.gate.blocking = true
        val received = ConcurrentLog<TokenEvent>()
        val job = launch(Dispatchers.Default) { engine.chat(listOf(ChatMessage.user("Hi"))).collect { received.add(it) } }
        awaitCondition { bridge.gate.running == 1 }
        engine.close()
        job.join()
        bridge.gate.blocking = false
        val error = assertIs<TokenEvent.Error>(received.items.last())
        assertIs<InferenceCancelledException>(error.exception)
        awaitCondition { bridge.live.isEmpty() }
        val frees = bridge.frees.items.filter { it != "sampler" }
        assertEquals(1, frees.count { it == "template" })
        assertTrue(frees.indexOf("template") < frees.indexOf("model"))
        assertFailsWith<IllegalStateException> { engine.chat(listOf(ChatMessage.user("Hi"))) }
        assertFailsWith<IllegalStateException> { engine.formatChat(listOf(ChatMessage.user("Hi"))) }
    }

    // ---- cancellation -------------------------------------------------------------------------------------

    @Test
    fun abortAndCancellationBehaveAsForGenerate() = runTest {
        val bridge = FakeLlamaBridge(contextSize = 256, script = List(50) { FakeLlamaBridge.tokensOf("y").single() })
        openTestEngine(bridge).use { engine ->
            val messages = listOf(ChatMessage.user("Hi"))
            var aborted = false
            val events = withContext(Dispatchers.Default) {
                engine.chat(messages, GenerationOptions.GREEDY)
                    .buffer(Channel.RENDEZVOUS)
                    .onEach { if (!aborted) aborted = engine.abortActiveGeneration() }
                    .toList()
            }
            assertTrue(aborted)
            assertIs<InferenceCancelledException>(assertIs<TokenEvent.Error>(events.last()).exception)

            bridge.gate.blocking = true
            val job = launch(Dispatchers.Default) { engine.chat(messages, GenerationOptions.GREEDY).collect {} }
            awaitCondition { bridge.gate.running == 1 }
            job.cancelAndJoin()
            bridge.gate.blocking = false
            assertFalse(engine.isGenerating)
            bridge.script = FakeLlamaBridge.tokensOf("k")
            assertEquals("k", engine.chatText(messages).text, "the engine stays usable")
        }
    }

    // ---- images -------------------------------------------------------------------------------------------

    @Test
    fun imageChatsPrependMissingMarkersAndPassEveryImageInOrder() = runTest {
        val bridge = FakeLlamaBridge(contextSize = 256, script = FakeLlamaBridge.tokensOf("cat"))
        openTestEngine(bridge, options = LlamaEngineOptions(projectorPath = projector)).use { engine ->
            val messages = listOf(
                ChatMessage.user("look", listOf(image, rgb)),
                ChatMessage.assistant("ok"),
                ChatMessage.user("and $marker here", listOf(rgb)),
            )
            assertEquals("cat", engine.chatText(messages, GenerationOptions.GREEDY.copy(addSpecialTokens = false)).text)
            val call = bridge.tokenizes.items.single()
            assertEquals(
                "<user>$marker${marker}look</user><assistant>ok</assistant><user>and $marker here</user><assistant>",
                call.prompt,
            )
            assertTrue(call.addSpecial && call.parseSpecial)
            assertEquals(3, call.media.size)
            assertSame(image.bytes, call.media[0].data)
            assertSame(rgb.pixels, call.media[1].data)
            assertSame(rgb.pixels, call.media[2].data)
            assertEquals(1, bridge.evals.items.size, "an image conversation starts a new session")
            assertTrue(bridge.textTokenizes.items.isEmpty(), "the text tokenizer is not used for an image chat")
            assertEquals(
                "<user>${marker}look</user><assistant>",
                engine.formatChat(listOf(ChatMessage.user("look", listOf(image)))),
                "formatChat shows the markers in place",
            )
        }
    }

    @Test
    fun imagesFollowTheOrderTheTemplateRendersTheirMarkersIn() = runTest {
        val bridge = FakeLlamaBridge(contextSize = 256, script = FakeLlamaBridge.tokensOf("cat"), renderOrder = { it.reversed() })
        openTestEngine(bridge, options = LlamaEngineOptions(projectorPath = projector)).use { engine ->
            val messages = listOf(
                ChatMessage.user("first", listOf(image)),
                ChatMessage.assistant("ok"),
                ChatMessage.user("second", listOf(rgb)),
            )
            assertEquals("cat", engine.chatText(messages, GenerationOptions.GREEDY.copy(addSpecialTokens = false)).text)
            val call = bridge.tokenizes.items.single()
            assertEquals("<user>${marker}second</user><assistant>ok</assistant><user>${marker}first</user><assistant>", call.prompt)
            assertSame(rgb.pixels, call.media[0].data, "the image of the message rendered first comes first")
            assertSame(image.bytes, call.media[1].data)
            assertEquals(
                "<user>${marker}second</user><assistant>ok</assistant><user>${marker}first</user><assistant>",
                engine.formatChat(messages),
                "formatChat shows the media markers, never the placeholders",
            )
            // The template sees placeholders, never the marker, and no two images share one.
            val rendered = bridge.applies.items.last().contents
            assertFalse(rendered.any { marker in it })
            assertNotEquals(rendered[0].substringBefore("first"), rendered[2].substringBefore("second"))
        }
    }

    @Test
    fun aTemplateThatDropsOrRepeatsAnImageIsRejected() = runTest {
        val messages =
            listOf(ChatMessage.user("first", listOf(image)), ChatMessage.assistant("ok"), ChatMessage.user("second", listOf(rgb)))
        val bridge = FakeLlamaBridge(contextSize = 256, script = FakeLlamaBridge.tokensOf("k"))
        openTestEngine(bridge, options = LlamaEngineOptions(projectorPath = projector)).use { engine ->
            bridge.renderOrder = { it.drop(1) }
            assertTrue("dropped media item 0" in engine.collectChat(messages).invalidInput().message.orEmpty())
            bridge.renderOrder = { it + it.last() }
            assertTrue("media item 1 more than once" in engine.collectChat(messages).invalidInput().message.orEmpty())
            assertFailsWith<InvalidInputException> { engine.formatChat(messages) }
            assertTrue(bridge.tokenizes.items.isEmpty(), "nothing reaches libmtmd")
            bridge.renderOrder = { it }
            assertEquals("k", engine.chatText(messages).text, "the engine stays usable")
        }
    }

    @Test
    fun userTextCannotForgeAnImagePlaceholder() {
        val forged = "<__kggml_media_0_0__>"
        val sequence = sequenceOf(0L, 0L, 1L).iterator()
        val random = object : kotlin.random.Random() {
            override fun nextBits(bitCount: Int): Int = error("unused")
            override fun nextLong(): Long = sequence.next()
        }
        val placeholders = MediaPlaceholders.unusedIn(listOf("see $forged"), random)
        assertFalse(placeholders.of(0) in "see $forged", "a nonce whose prefix occurs in a message is never used")
        val text = "${placeholders.of(0)} $forged"
        val restored = placeholders.restore(text, listOf(image), marker)
        assertEquals("$marker $forged", restored.text)
    }

    @Test
    fun imageChatsNeedAProjectorWithVision() = runTest {
        val messages = listOf(ChatMessage.user("look", listOf(image)))
        val noProjector = FakeLlamaBridge(contextSize = 256, script = FakeLlamaBridge.tokensOf("k"))
        openTestEngine(noProjector).use { engine ->
            assertTrue("projectorPath" in engine.collectChat(messages).invalidInput().message.orEmpty())
            assertEquals("k", engine.chatText(listOf(ChatMessage.user("text only"))).text)
        }
        val blind = FakeLlamaBridge(contextSize = 256, projectorVision = false)
        openTestEngine(blind, options = LlamaEngineOptions(projectorPath = projector)).use { engine ->
            engine.collectChat(messages).invalidInput()
            assertTrue(blind.tokenizes.items.isEmpty())
        }
    }
}
