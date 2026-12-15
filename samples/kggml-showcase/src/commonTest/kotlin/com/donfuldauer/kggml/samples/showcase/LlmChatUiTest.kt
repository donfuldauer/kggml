package com.donfuldauer.kggml.samples.showcase

import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.assertIsEnabled
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.assertIsOff
import androidx.compose.ui.test.assertIsOn
import androidx.compose.ui.test.assertTextContains
import androidx.compose.ui.test.assertTextEquals
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.v2.runComposeUiTest
import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.llama.ChatOptions
import com.donfuldauer.kggml.llama.ChatTemplate
import com.donfuldauer.kggml.llama.ContextShift
import com.donfuldauer.kggml.llama.KvCacheType
import com.donfuldauer.kggml.llama.LlamaAudio
import com.donfuldauer.kggml.samples.showcase.llm.FakeChatModel
import com.donfuldauer.kggml.samples.showcase.llm.FakeChatModelFactory
import com.donfuldauer.kggml.samples.showcase.llm.FakeImageSource
import com.donfuldauer.kggml.samples.showcase.llm.LlmChatTags
import com.donfuldauer.kggml.samples.showcase.llm.LlmPanel
import com.donfuldauer.kggml.samples.showcase.llm.TemplateChoice
import com.donfuldauer.kggml.samples.showcase.llm.ThinkingMode
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import kotlinx.coroutines.channels.Channel

/**
 * Compose UI tests of the LLM Chat, Structured Output & Vision screen with a deterministic LLM (`LlmFakes.kt`):
 * multi-turn streaming, cancel, thread / GPU-layer reloads, KV snapshots, JSON-schema extraction with live
 * validation, embedding similarity, in-memory image analysis, recorded audio clips and the chat-template status line.
 */
@OptIn(ExperimentalTestApi::class, ExperimentalKggmlApi::class)
class LlmChatUiTest : UiTestBase() {
    private fun androidx.compose.ui.test.ComposeUiTest.send(text: String) {
        typeInto(LlmChatTags.DRAFT, text)
        click(LlmChatTags.SEND)
    }

    @Test
    fun multiTurnChatRendersStreamedReplies() = runComposeUiTest {
        val fakes = FakeShowcase()
        showFakeShowcase(fakes, ShowcaseDestination.LLM_CHAT)
        onNodeWithTag(LlmChatTags.SEND).assertIsNotEnabled()
        send("Hello there")
        waitForTag(LlmChatTags.message(1))
        onNodeWithTag(LlmChatTags.message(0)).assertTextContains("Hello there", substring = true)
        onNodeWithTag(LlmChatTags.message(1)).assertTextContains("Echo: Hello there", substring = true)
        onNodeWithTag(LlmChatTags.LOADED).assertTextContains("fake-llm 0.5B Q4_K_M · Metal (GPU on)", substring = true)
        onNodeWithTag(LlmChatTags.STATUS).assertTextContains("3 token(s), stopped: end of generation", substring = true)
        onNodeWithTag(LlmChatTags.CHAT_TEMPLATE).assertTextEquals("Chat template: from the model")

        send("Second turn")
        waitForTag(LlmChatTags.message(3))
        onNodeWithTag(LlmChatTags.message(3)).assertTextContains("Echo: Second turn", substring = true)
        assertEquals(1, fakes.chatFactory.opened.size)
    }

    @Test
    fun attachAudioIsEnabledOnlyForAModelThatTakesAudio() = runComposeUiTest {
        val fakes = FakeShowcase()
        showFakeShowcase(fakes, ShowcaseDestination.LLM_CHAT)
        onNodeWithTag(LlmChatTags.ATTACH_AUDIO).assertIsNotEnabled()
        click(LlmChatTags.LOAD)
        waitForText(LlmChatTags.LOADED, "audio no")
        onNodeWithTag(LlmChatTags.ATTACH_AUDIO).assertIsNotEnabled()
    }

    @Test
    fun recordedAudioClipIsSentWithTheNextMessage() = runComposeUiTest {
        val fakes = FakeShowcase(chatFactory = FakeChatModelFactory { it.supportsAudio = true })
        showFakeShowcase(fakes, ShowcaseDestination.LLM_CHAT)
        click(LlmChatTags.LOAD)
        waitForText(LlmChatTags.LOADED, "audio yes")
        onNodeWithTag(LlmChatTags.ATTACH_AUDIO).assertIsEnabled().assertTextEquals("Attach audio")
        click(LlmChatTags.ATTACH_AUDIO)
        waitForText(LlmChatTags.ATTACH_AUDIO, "Stop recording (0.0 s / 30.0 s)")
        typeInto(LlmChatTags.DRAFT, "What is said?")
        onNodeWithTag(LlmChatTags.SEND).assertIsNotEnabled()
        fakes.llmMicrophone.sendMs(1000)
        fakes.llmMicrophone.sendMs(500)
        waitForText(LlmChatTags.ATTACH_AUDIO, "Stop recording (1.5 s / 30.0 s)")
        click(LlmChatTags.ATTACH_AUDIO)
        waitForText(LlmChatTags.AUDIO_CLIP, "Audio clip (1.5 s)")
        onNodeWithTag(LlmChatTags.ATTACH_AUDIO).assertTextEquals("Attach audio")
        click(LlmChatTags.SEND)
        waitForTag(LlmChatTags.message(1))
        onNodeWithTag(LlmChatTags.AUDIO_CLIP).assertDoesNotExist()
        onNodeWithTag(LlmChatTags.message(0)).assertTextContains("Audio clip (1.5 s)", substring = true)
        onNodeWithTag(LlmChatTags.message(1)).assertTextContains("Heard 1 clip(s).", substring = true)
        val clip = fakes.chatFactory.opened.single().calls.single().audio.single() as LlamaAudio.Pcm
        assertEquals(16_000, clip.sampleRate)
        assertEquals(1, clip.channels)
        assertEquals(24_000, clip.samples.size)
    }

    @Test
    fun anAttachedAudioClipCanBeRemoved() = runComposeUiTest {
        val fakes = FakeShowcase(chatFactory = FakeChatModelFactory { it.supportsAudio = true })
        showFakeShowcase(fakes, ShowcaseDestination.LLM_CHAT)
        click(LlmChatTags.LOAD)
        waitForText(LlmChatTags.LOADED, "audio yes")
        click(LlmChatTags.ATTACH_AUDIO)
        waitForText(LlmChatTags.ATTACH_AUDIO, "Stop recording")
        fakes.llmMicrophone.sendMs(200)
        waitForText(LlmChatTags.ATTACH_AUDIO, "0.2 s / 30.0 s")
        click(LlmChatTags.ATTACH_AUDIO)
        waitForText(LlmChatTags.AUDIO_CLIP, "Audio clip (0.2 s)")
        onNodeWithTag(LlmChatTags.SEND).assertIsEnabled()
        click(LlmChatTags.AUDIO_REMOVE)
        onNodeWithTag(LlmChatTags.AUDIO_CLIP).assertDoesNotExist()
        onNodeWithTag(LlmChatTags.SEND).assertIsNotEnabled()
        send("no audio")
        waitForTag(LlmChatTags.message(1))
        assertTrue(fakes.chatFactory.opened.single().calls.single().audio.isEmpty())
    }

    @Test
    fun aModelWithoutAChatTemplateChatsWithChatMl() = runComposeUiTest {
        val fakes = FakeShowcase(chatFactory = FakeChatModelFactory { it.chatTemplate = null })
        showFakeShowcase(fakes, ShowcaseDestination.LLM_CHAT)
        onNodeWithTag(LlmChatTags.CHAT_TEMPLATE).assertDoesNotExist()
        send("Hello there")
        waitForTag(LlmChatTags.message(1))
        onNodeWithTag(LlmChatTags.CHAT_TEMPLATE).assertTextEquals("Model has no chat template: using ChatML")
        val call = fakes.chatFactory.opened.single().calls.single()
        assertEquals("chatml", (call.chatOptions.template as ChatTemplate.Builtin).name)
    }

    @Test
    fun streamingTextIsShownAndCancelStopsIt() = runComposeUiTest {
        val gate = Channel<Unit>(Channel.UNLIMITED)
        val fakes = FakeShowcase(
            chatFactory = FakeChatModelFactory {
                it.tokenGate = gate
                it.reply = { "one two three" }
            },
        )
        showFakeShowcase(fakes, ShowcaseDestination.LLM_CHAT)
        send("count")
        waitForTag(LlmChatTags.STREAMING)
        gate.trySend(Unit)
        waitForText(LlmChatTags.STREAMING, "one")
        onNodeWithTag(LlmChatTags.ACTIVITY).assertTextEquals("Generating…")
        onNodeWithTag(LlmChatTags.SEND).assertIsNotEnabled()
        click(LlmChatTags.CANCEL)
        waitForText(LlmChatTags.STATUS, "Cancelled")
        onNodeWithTag(LlmChatTags.STREAMING).assertDoesNotExist()
        onNodeWithTag(LlmChatTags.message(1)).assertTextContains("one", substring = true)
        onNodeWithTag(LlmChatTags.ACTIVITY).assertTextEquals("Idle")
    }

    @Test
    fun threadsAndGpuLayersReloadTheModel() = runComposeUiTest {
        val fakes = FakeShowcase()
        showFakeShowcase(fakes, ShowcaseDestination.LLM_CHAT)
        click(LlmChatTags.LOAD)
        waitForText(LlmChatTags.LOADED, "threads auto · GPU layers all")
        onNodeWithTag(LlmChatTags.THREADS).assertTextEquals("Auto")
        click("${LlmChatTags.THREADS}-inc")
        click("${LlmChatTags.THREADS}-inc")
        onNodeWithTag(LlmChatTags.THREADS).assertTextEquals("2")
        click("${LlmChatTags.GPU_LAYERS}-dec")
        onNodeWithTag(LlmChatTags.GPU_LAYERS).assertTextEquals("32")
        waitForText(LlmChatTags.LOADED, "Settings changed: reloads on next use")
        click(LlmChatTags.LOAD)
        waitForText(LlmChatTags.LOADED, "threads 2 · GPU layers 32")
        assertEquals(2, fakes.chatFactory.opened.size)
        assertTrue(fakes.chatFactory.opened.first().closed)
        assertEquals(BackendConfig(cpuThreads = 2, gpuLayers = 32), fakes.chatFactory.opened.last().spec.config)

        click("${LlmChatTags.BACKEND}-cpu_only")
        onNodeWithTag(LlmChatTags.GPU_LAYERS).assertTextEquals("0 (CPU)")
        click(LlmChatTags.LOAD)
        waitForText(LlmChatTags.LOADED, "CPU (GPU off)")
        assertEquals(ComputeBackend.CPU_ONLY, fakes.chatFactory.opened.last().spec.config.backend)
    }

    @Test
    fun templateChoiceVariablesAndTheRenderedPrompt() = runComposeUiTest {
        val fakes = FakeShowcase()
        showFakeShowcase(fakes, ShowcaseDestination.LLM_CHAT)
        click(LlmChatTags.LOAD)
        waitForText(LlmChatTags.CHAT_TEMPLATE, "Chat template: from the model")
        click(LlmChatTags.templateChoice(TemplateChoice.BUILTIN))
        click(LlmChatTags.builtinTemplate("llama3"))
        onNodeWithTag(LlmChatTags.CHAT_TEMPLATE).assertTextEquals("Chat template: builtin llama3")
        click(LlmChatTags.thinking(ThinkingMode.ON))
        typeInto(LlmChatTags.TEMPLATE_VARIABLES, "[]")
        onNodeWithTag(LlmChatTags.TEMPLATE_PROBLEM).assertTextEquals("Template variables must be a JSON object")
        onNodeWithTag(LlmChatTags.SHOW_PROMPT).assertIsNotEnabled()
        typeInto(LlmChatTags.TEMPLATE_VARIABLES, "{\"x\": 1}")
        onNodeWithTag(LlmChatTags.TEMPLATE_PROBLEM).assertDoesNotExist()

        click(LlmChatTags.SHOW_PROMPT)
        waitForTag(LlmChatTags.RENDERED_PROMPT)
        onNodeWithTag(LlmChatTags.RENDERED_PROMPT).assertTextContains("[llama3] user: Hello!", substring = true)
        click(LlmChatTags.HIDE_PROMPT)
        onNodeWithTag(LlmChatTags.RENDERED_PROMPT).assertDoesNotExist()

        send("hi")
        waitForTag(LlmChatTags.message(1))
        val options = fakes.chatFactory.opened.single().calls.single().chatOptions
        assertEquals(
            ChatOptions(
                ChatTemplate.Builtin("llama3"),
                enableThinking = true,
                templateVariablesJson = "{\"x\": 1}",
                contextShift = ContextShift.DEFAULT,
            ),
            options,
        )

        click(LlmChatTags.templateChoice(TemplateChoice.JINJA))
        onNodeWithTag(LlmChatTags.SEND).assertIsNotEnabled()
        click(LlmChatTags.COPY_MODEL_TEMPLATE)
        onNodeWithTag(LlmChatTags.JINJA).assertTextContains(FakeChatModel.FAKE_CHAT_TEMPLATE)
    }

    @Test
    fun deviceProfileAppliedConfigAndFallbackAreShown() = runComposeUiTest {
        val fakes = FakeShowcase(
            chatFactory = FakeChatModelFactory {
                it.backendFallbackReason = "no Vulkan device"
                it.activeDeviceName = "Fake GPU"
            },
        )
        showFakeShowcase(fakes, ShowcaseDestination.LLM_CHAT)
        onNodeWithTag(LlmChatTags.DEVICE_PROFILE).assertIsOn()
        click(LlmChatTags.DEVICE_PROFILE)
        onNodeWithTag(LlmChatTags.DEVICE_PROFILE).assertIsOff()
        click(LlmChatTags.LOAD)
        waitForTag(LlmChatTags.APPLIED_CONFIG)
        onNodeWithTag(LlmChatTags.APPLIED_CONFIG).assertTextEquals(
            "Runs with: Auto · threads auto · flash attention engine default · GPU layers all (device profile off)",
        )
        onNodeWithTag(LlmChatTags.FALLBACK_REASON).assertTextEquals("Fallback: no Vulkan device")
        onNodeWithTag(LlmChatTags.LOADED).assertTextContains("Metal on Fake GPU (GPU on)", substring = true)
        assertEquals(false, fakes.chatFactory.opened.single().spec.config.useDeviceProfile)
    }

    @Test
    fun tokenScoringListsEveryToken() = runComposeUiTest {
        val fakes = FakeShowcase()
        showFakeShowcase(fakes, ShowcaseDestination.LLM_CHAT)
        click(LlmChatTags.panel(LlmPanel.SCORING))
        onNodeWithTag(LlmChatTags.SCORE_LAST_REPLY).assertIsNotEnabled()
        typeInto(LlmChatTags.SCORE_CONTEXT, "The sky is")
        typeInto(LlmChatTags.SCORE_TEXT, "blue today")
        click(LlmChatTags.SCORE)
        waitForTag(LlmChatTags.SCORE_SUMMARY)
        onNodeWithTag(LlmChatTags.SCORE_SUMMARY).assertTextContains("2 token(s) after 4 context token(s)", substring = true)
        onNodeWithTag(LlmChatTags.scoredToken(0)).assertTextContains("\"blue\"  90.5%", substring = true)
        onNodeWithTag(LlmChatTags.scoredToken(1)).assertTextContains("top: \"other\"", substring = true)
        assertEquals(Triple("The sky is", "blue today", 3), fakes.chatFactory.opened.single().scoreCalls.single())
    }

    @Test
    fun theKvCacheSelectorReloadsTheModelWithThatType() = runComposeUiTest {
        val fakes = FakeShowcase()
        showFakeShowcase(fakes, ShowcaseDestination.LLM_CHAT)
        click(LlmChatTags.LOAD)
        waitForText(LlmChatTags.LOADED, "Resident")
        assertEquals(KvCacheType.F16, fakes.chatFactory.opened.single().spec.kvCache)
        click("${LlmChatTags.KV_CACHE}-q4_0")
        waitForText(LlmChatTags.LOADED, "Settings changed: reloads on next use")
        click(LlmChatTags.LOAD)
        waitForText(LlmChatTags.LOADED, "Resident")
        assertEquals(2, fakes.chatFactory.opened.size)
        assertEquals(KvCacheType.Q4_0, fakes.chatFactory.opened.last().spec.kvCache)
    }

    @Test
    fun snapshotsSaveAndRestoreTheConversation() = runComposeUiTest {
        val fakes = FakeShowcase()
        showFakeShowcase(fakes, ShowcaseDestination.LLM_CHAT)
        onNodeWithTag(LlmChatTags.SAVE_SNAPSHOT).assertIsNotEnabled()
        send("first")
        waitForTag(LlmChatTags.message(1))
        click(LlmChatTags.SAVE_SNAPSHOT)
        waitForTag(LlmChatTags.snapshot(1))
        onNodeWithTag(LlmChatTags.snapshot(1)).assertTextEquals("#1 · 2 message(s) · 9 B")
        send("second")
        waitForTag(LlmChatTags.message(3))
        click(LlmChatTags.snapshotRestore(1))
        waitForText(LlmChatTags.STATUS, "Restored snapshot #1")
        onNodeWithTag(LlmChatTags.message(2)).assertDoesNotExist()
        assertEquals("session:1", fakes.chatFactory.opened.single().restored.single().decodeToString())
        click(LlmChatTags.CLEAR)
        waitForText(LlmChatTags.STATUS, "Conversation cleared")
        onNodeWithTag(LlmChatTags.message(0)).assertDoesNotExist()
    }

    @Test
    fun structuredExtractionValidatesLive() = runComposeUiTest {
        val fakes = FakeShowcase()
        showFakeShowcase(fakes, ShowcaseDestination.LLM_CHAT)
        click(LlmChatTags.panel(LlmPanel.STRUCTURED))
        onNodeWithTag(LlmChatTags.VALIDATION).assertTextEquals("No output yet")
        click(LlmChatTags.EXTRACT)
        waitForText(LlmChatTags.VALIDATION, "Valid JSON matching the schema")
        onNodeWithTag(LlmChatTags.EXTRACT_OUTPUT).assertTextContains("""{"name": "Maria", "age": 34, "city": "Lisbon"}""", substring = true)
        assertTrue(fakes.chatFactory.opened.single().calls.single().options.grammar != null)

        typeInto(LlmChatTags.EXTRACT_OUTPUT, """{"name": "Maria", "age": "x", "city": "Lisbon"}""")
        waitForText(LlmChatTags.VALIDATION, "Schema violations: $.age must be an integer")
        typeInto(LlmChatTags.EXTRACT_OUTPUT, """{"name": "Maria",, }""")
        waitForText(LlmChatTags.VALIDATION, "Invalid JSON")
        typeInto(LlmChatTags.EXTRACT_OUTPUT, """{"name": "Ma""")
        waitForText(LlmChatTags.VALIDATION, "Incomplete JSON")

        typeInto(LlmChatTags.SCHEMA, "{ broken")
        waitForTag(LlmChatTags.SCHEMA_ERROR)
        onNodeWithTag(LlmChatTags.EXTRACT).assertIsNotEnabled()
    }

    @Test
    fun embeddingsShowCosineSimilarity() = runComposeUiTest {
        val fakes = FakeShowcase()
        showFakeShowcase(fakes, ShowcaseDestination.LLM_CHAT)
        click(LlmChatTags.panel(LlmPanel.EMBEDDINGS))
        typeInto(LlmChatTags.EMBED_A, "abc")
        typeInto(LlmChatTags.EMBED_B, "cab")
        click(LlmChatTags.EMBED)
        waitForTag(LlmChatTags.SIMILARITY)
        onNodeWithTag(LlmChatTags.SIMILARITY).assertTextEquals("Cosine similarity: 1.0000 (26 dimensions)")
    }

    @Test
    fun visionAnalyzesAPickedImage() = runComposeUiTest {
        val fakes = FakeShowcase()
        showFakeShowcase(fakes, ShowcaseDestination.LLM_CHAT)
        typeInto(LlmChatTags.PROJECTOR_PATH, "/models/mmproj.gguf")
        click(LlmChatTags.panel(LlmPanel.VISION))
        onNodeWithTag(LlmChatTags.ANALYZE).assertIsNotEnabled()
        click(LlmChatTags.CAMERA)
        waitForText(LlmChatTags.IMAGE, "JPEG · 24 B · Camera")
        click(LlmChatTags.GALLERY)
        waitForText(LlmChatTags.IMAGE, "PNG · 20 B · Photo library")
        onNodeWithTag(LlmChatTags.ANALYZE).assertIsEnabled()
        click(LlmChatTags.ANALYZE)
        waitForTag(LlmChatTags.VISION_ANSWER)
        onNodeWithTag(LlmChatTags.VISION_ANSWER).assertTextEquals("An image of 1 picture(s), 20 bytes.")
        val call = fakes.chatFactory.opened.single().calls.single()
        assertTrue(call.images.single().contentEquals(FakeImageSource.PNG_MAGIC + ByteArray(12)))
    }

    @Test
    fun visionLoadsAnImageFileIntoMemory() = runComposeUiTest {
        val fakes = FakeShowcase()
        fakes.files["/photos/cat.jpg"] = FakeImageSource.JPEG_MAGIC + ByteArray(6)
        showFakeShowcase(fakes, ShowcaseDestination.LLM_CHAT)
        click(LlmChatTags.panel(LlmPanel.VISION))
        typeInto(LlmChatTags.IMAGE_PATH, "/photos/cat.jpg")
        click(LlmChatTags.IMAGE_LOAD)
        waitForText(LlmChatTags.IMAGE, "JPEG · 10 B · cat.jpg")
        click(LlmChatTags.ANALYZE)
        waitForTag(LlmChatTags.ERROR)
        onNodeWithTag(LlmChatTags.ERROR).assertTextContains("no vision projector", substring = true)
    }
}
