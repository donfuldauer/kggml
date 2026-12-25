package com.donfuldauer.kggml.samples.showcase

import androidx.compose.ui.test.ComposeUiTest
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.assertIsEnabled
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.assertIsSelected
import androidx.compose.ui.test.assertTextContains
import androidx.compose.ui.test.assertTextEquals
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.v2.runComposeUiTest
import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.samples.showcase.llm.LlmChatTags
import com.donfuldauer.kggml.samples.showcase.models.CatalogModel
import com.donfuldauer.kggml.samples.showcase.models.CatalogSource
import com.donfuldauer.kggml.samples.showcase.models.FakeModelStore
import com.donfuldauer.kggml.samples.showcase.models.ModelKind
import com.donfuldauer.kggml.samples.showcase.models.modelRowTag
import com.donfuldauer.kggml.samples.showcase.speech.SpeechTags
import kotlin.test.Test
import kotlin.test.assertEquals

/** Compose UI tests of the chat's voice (#414): "Speak" under an answer and the voice conversation. */
@OptIn(ExperimentalTestApi::class)
class SpeechUiTest : UiTestBase() {
    private fun model(id: String, kind: ModelKind, fileName: String, projectorId: String? = null) = CatalogModel(
        id = id,
        displayName = "Test $id",
        kind = kind,
        source = CatalogSource.Direct("https://example.invalid/$fileName"),
        fileName = fileName,
        approxSizeBytes = 1000,
        license = "MIT",
        projectorId = projectorId,
    )

    private val catalog = listOf(
        model("whisper", ModelKind.WHISPER, "ggml-tiny.bin"),
        model("voice", ModelKind.TEXT_TO_SPEECH, "kokoro.gguf", projectorId = "voice-mmproj"),
        model("voice-mmproj", ModelKind.TEXT_TO_SPEECH_PROJECTOR, "mmproj-kokoro.gguf"),
    )

    private fun fakes(vararg installed: String) =
        FakeShowcase(store = FakeModelStore().apply { installed.forEach { files[it] = 1000 } }, catalog = catalog)

    private fun ComposeUiTest.ask(text: String) {
        typeInto(LlmChatTags.DRAFT, text)
        click(LlmChatTags.SEND)
        waitForTag(LlmChatTags.message(1))
    }

    @Test
    fun speakButtonSpeaksTheAnswerAndStopsIt() = runComposeUiTest {
        val fakes = fakes("ggml-tiny.bin", "kokoro.gguf", "mmproj-kokoro.gguf")
        fakes.playback.hold = true
        showFakeShowcase(fakes, ShowcaseDestination.LLM_CHAT)
        ask("Hello there")
        onNodeWithTag(SpeechTags.speak(0)).assertDoesNotExist() // only answers are spoken
        onNodeWithTag(SpeechTags.speak(1)).assertTextEquals("Speak")
        click(SpeechTags.speak(1))
        waitForText(SpeechTags.STAGE, "Speaking")
        onNodeWithTag(SpeechTags.speak(1)).assertTextEquals("Stop")
        onNodeWithTag(SpeechTags.VOICE).assertTextEquals("alba")
        assertEquals("Echo: Hello there", fakes.voiceFactory.opened.single().spoken.single().first)
        click(SpeechTags.speak(1))
        waitForText(SpeechTags.STATUS, "Stopped")
        onNodeWithTag(SpeechTags.speak(1)).assertTextEquals("Speak")
        click("${SpeechTags.VOICE}-inc")
        onNodeWithTag(SpeechTags.VOICE).assertTextEquals("bob")
    }

    @Test
    fun theAnswerOfTheNextConversationIsNotTheOneBeingSpoken() = runComposeUiTest {
        val fakes = fakes("ggml-tiny.bin", "kokoro.gguf", "mmproj-kokoro.gguf")
        fakes.playback.hold = true
        showFakeShowcase(fakes, ShowcaseDestination.LLM_CHAT)
        ask("Hello there")
        click(SpeechTags.speak(1))
        waitForText(SpeechTags.STAGE, "Speaking")
        click(LlmChatTags.CLEAR)
        onNodeWithTag(SpeechTags.speak(1)).assertDoesNotExist()
        ask("Hello there") // the same answer at the same place
        onNodeWithTag(SpeechTags.speak(1)).assertTextEquals("Speak")
        onNodeWithTag(SpeechTags.speak(1)).assertIsNotEnabled() // the old answer is still being spoken
    }

    @Test
    fun withoutAVoiceModelNothingCanBeSpoken() = runComposeUiTest {
        showFakeShowcase(fakes(), ShowcaseDestination.LLM_CHAT)
        ask("Hello there")
        onNodeWithTag(SpeechTags.speak(1)).assertIsNotEnabled()
        onNodeWithTag(SpeechTags.TALK).assertIsNotEnabled()
        typeInto(SpeechTags.MODEL_PATH, "/m/kokoro.gguf")
        typeInto(SpeechTags.PROJECTOR_PATH, "/m/mmproj-kokoro.gguf")
        onNodeWithTag(SpeechTags.speak(1)).assertIsEnabled()
        onNodeWithTag(SpeechTags.TALK).assertIsNotEnabled()
        typeInto(SpeechTags.TRANSCRIBER_PATH, "/m/ggml-tiny.bin")
        onNodeWithTag(SpeechTags.TALK).assertIsEnabled()
    }

    @Test
    fun voiceConversationShowsBothTurnsAndSpeaksTheAnswer() = runComposeUiTest {
        val fakes = fakes("ggml-tiny.bin", "kokoro.gguf", "mmproj-kokoro.gguf")
        fakes.heard = listOf(TranscriptionEvent.CommittedSegment(0, " Good morning", 0, 1_000))
        showFakeShowcase(fakes, ShowcaseDestination.LLM_CHAT)
        click(SpeechTags.TALK)
        fakes.llmMicrophone.sendMs(1_000)
        waitForText(SpeechTags.TALK, "Send question (1.0 s)")
        click(SpeechTags.TALK)
        waitForText(SpeechTags.STATUS, "Spoke")
        onNodeWithTag(LlmChatTags.message(0)).assertTextContains("Good morning", substring = true)
        onNodeWithTag(LlmChatTags.message(1)).assertTextContains("Echo: Good morning", substring = true)
        assertEquals("Echo: Good morning", fakes.voiceFactory.opened.single().spoken.single().first)
        assertEquals(1, fakes.playback.played.size)
    }

    @Test
    fun aDownloadedVoiceOpensTheChatWithItsProjector() = runComposeUiTest {
        showFakeShowcase(fakes("kokoro.gguf", "mmproj-kokoro.gguf"), ShowcaseDestination.MODEL_MANAGER)
        val use = "${modelRowTag("voice")}-use"
        waitForTag(use)
        onNodeWithTag(use).assertTextContains("Use as voice")
        click(use)
        onNodeWithTag(ShowcaseDestination.LLM_CHAT.navTag).assertIsSelected()
        onNodeWithTag(SpeechTags.MODEL_PATH).assertTextContains("/data/models/kokoro.gguf")
        onNodeWithTag(SpeechTags.PROJECTOR_PATH).assertTextContains("/data/models/mmproj-kokoro.gguf")
    }
}
