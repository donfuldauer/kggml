package com.donfuldauer.kggml.samples.showcase.llm

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.ManualMemoryPressureObserver
import com.donfuldauer.kggml.llama.ChatMessage
import com.donfuldauer.kggml.llama.ChatOptions
import com.donfuldauer.kggml.llama.ChatTemplate
import com.donfuldauer.kggml.llama.ContextShift
import com.donfuldauer.kggml.samples.showcase.models.ResidentModels
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest

/**
 * The LLM screen's use of the 0.3.0 APIs (#371): chat-template choice and variables (`ChatOptions`), the rendered
 * prompt (`formatChat`), teacher-forced token scoring (`score`), device profiles (`useDeviceProfile`,
 * `backendConfig`) and `closeAndAwait` when the engine is replaced.
 */
@OptIn(ExperimentalCoroutinesApi::class, ExperimentalKggmlApi::class)
class LlmChat030FeaturesTest {
    private class Harness(scope: TestScope, val factory: FakeChatModelFactory = FakeChatModelFactory()) {
        val residents = ResidentModels(1L shl 40, ManualMemoryPressureObserver())
        val controller = LlmChatController(
            scope = CoroutineScope(StandardTestDispatcher(scope.testScheduler) + Job()),
            factory = factory,
            residents = residents,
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
    fun theDefaultTemplateSettingsAreTheModelsOwnTemplate() = runTest {
        val h = Harness(this)
        h.say("hi")
        advanceUntilIdle()
        // Chat turns also shift the context when it is full ("Continue when the context is full", on by default).
        assertEquals(ChatOptions(contextShift = ContextShift.DEFAULT), h.model.calls.single().chatOptions)
        assertEquals("Chat template: from the model", h.state.templates.describe(h.state.loaded!!.hasChatTemplate))
    }

    @Test
    fun builtinFormatThinkingAndVariablesReachEveryChatCall() = runTest {
        val h = Harness(this)
        h.controller.setTemplateChoice(TemplateChoice.BUILTIN)
        h.controller.setBuiltinTemplate("gemma")
        h.controller.setThinking(ThinkingMode.OFF)
        h.controller.setTemplateVariables(""" {"date_string": "10 Dec 2026"} """)
        h.say("hi")
        advanceUntilIdle()
        h.controller.extract()
        advanceUntilIdle()
        assertNull(h.state.error)
        val expected = ChatOptions(
            template = ChatTemplate.Builtin("gemma"),
            enableThinking = false,
            templateVariablesJson = """{"date_string": "10 Dec 2026"}""",
        )
        assertEquals(2, h.model.calls.size)
        assertEquals(expected.copy(contextShift = ContextShift.DEFAULT), h.model.calls[0].chatOptions, "the chat turn")
        assertEquals(expected, h.model.calls[1].chatOptions, "the extraction")
        assertEquals("Chat template: builtin gemma", h.state.templates.describe(hasModelTemplate = true))
    }

    @Test
    fun theBuiltinFormatsAreReadFromTheLoadedModel() = runTest {
        val h = Harness(this)
        assertEquals(listOf(ChatTemplateSettings.FALLBACK_BUILTIN_TEMPLATE), h.state.builtinTemplates)
        h.controller.loadModel()
        advanceUntilIdle()
        assertEquals(listOf("chatml", "gemma", "llama3"), h.state.builtinTemplates)
    }

    @Test
    fun aCustomJinjaTemplateIsRequiredBeforeSendingAndCanStartFromTheModels() = runTest {
        val h = Harness(this)
        h.controller.setTemplateChoice(TemplateChoice.JINJA)
        h.controller.setDraft("hi")
        assertEquals("Enter a Jinja chat template, or pick another template", h.state.templates.problem)
        assertFalse(h.state.canSend)
        assertFalse(h.state.canRenderPrompt)
        h.controller.send()
        advanceUntilIdle()
        assertTrue(h.factory.opened.isEmpty(), "nothing is sent with an unusable template")

        h.controller.copyModelTemplate()
        assertEquals("", h.state.templates.jinjaSource, "no model loaded yet: nothing to copy")
        h.controller.loadModel()
        advanceUntilIdle()
        h.controller.copyModelTemplate()
        assertEquals(FakeChatModel.FAKE_CHAT_TEMPLATE, h.state.templates.jinjaSource)
        assertTrue(h.state.canSend)
        h.controller.send()
        advanceUntilIdle()
        assertEquals(ChatTemplate.Jinja(FakeChatModel.FAKE_CHAT_TEMPLATE), h.model.calls.single().chatOptions.template)
    }

    @Test
    fun invalidTemplateVariablesAreReportedBeforeSending() = runTest {
        val h = Harness(this)
        h.controller.setTemplateVariables("[1, 2]")
        assertEquals("Template variables must be a JSON object", h.state.templates.problem)
        h.controller.setTemplateVariables("{oops")
        assertContains(h.state.templates.problem!!, "Template variables are not valid JSON")
        h.controller.setDraft("hi")
        assertFalse(h.state.canSend)
        h.controller.setTemplateVariables(" ")
        assertNull(h.state.templates.problem)
        assertTrue(h.state.canSend)
    }

    @Test
    fun aTemplateErrorFromTheEngineIsShownOnScreen() = runTest {
        val h = Harness(this, FakeChatModelFactory { it.templateFailure = InvalidInputException("chat template: unknown filter 'x'") })
        h.say("hi")
        advanceUntilIdle()
        assertEquals("InvalidInputException: chat template: unknown filter 'x'", h.state.error)
        h.controller.showRenderedPrompt()
        advanceUntilIdle()
        assertNull(h.state.renderedPrompt)
        assertEquals("InvalidInputException: chat template: unknown filter 'x'", h.state.error)
    }

    @Test
    fun theRenderedPromptShowsWhatTheNextTurnEvaluates() = runTest {
        val h = Harness(this)
        h.controller.setSystemPrompt("Be brief.")
        h.controller.showRenderedPrompt()
        advanceUntilIdle()
        // Nothing to send yet: a sample user message shows where turns go.
        assertEquals(
            "[model] system: Be brief.\n[model] user: ${LlmChatController.SAMPLE_USER_MESSAGE}\n[model] assistant:",
            h.state.renderedPrompt,
        )
        assertEquals("Rendered prompt: ${h.state.renderedPrompt!!.length} characters, 1 turn(s)", h.state.status)

        h.say("hi")
        advanceUntilIdle()
        h.controller.setDraft("and then?")
        h.controller.setTemplateChoice(TemplateChoice.BUILTIN)
        h.controller.showRenderedPrompt()
        advanceUntilIdle()
        val call = h.model.formatCalls.last()
        assertEquals(
            listOf(
                ChatMessage.system("Be brief."),
                ChatMessage.user("hi"),
                ChatMessage.assistant("Echo: hi"),
                ChatMessage.user("and then?"),
            ),
            call.messages,
        )
        assertEquals(ChatTemplate.Builtin("chatml"), call.chatOptions.template)
        assertEquals("and then?", h.state.draft, "rendering does not send the draft")

        // A template change hides the prompt: it no longer matches.
        h.controller.setThinking(ThinkingMode.ON)
        assertNull(h.state.renderedPrompt)
        h.controller.showRenderedPrompt()
        advanceUntilIdle()
        h.controller.hideRenderedPrompt()
        assertNull(h.state.renderedPrompt)
    }

    @Test
    fun scoringReportsEveryTokenWithItsAlternatives() = runTest {
        val h = Harness(this)
        assertTrue(h.state.canScore)
        h.controller.setScoreContext("The capital of France is")
        h.controller.setScoreText("Paris today")
        h.controller.setScoreTopK(2)
        h.controller.score()
        advanceUntilIdle()
        assertNull(h.state.error)
        assertEquals(Triple("The capital of France is", "Paris today", 2), h.model.scoreCalls.single())
        val score = assertNotNull(h.state.textScore)
        assertEquals(6, score.contextTokens)
        assertEquals(listOf("Paris", "today"), score.tokens.map { it.text })
        assertTrue(score.tokens[0].isTopChoice)
        assertFalse(score.tokens[1].isTopChoice)
        assertEquals(listOf("Paris", "alt1"), score.tokens[0].alternatives.map { it.text })
        assertEquals("Scored ${score.summary}", h.state.status)
        assertContains(score.summary, "2 token(s) after 6 context token(s)")
        assertContains(score.summary, "1 top-1")

        // Editing an input drops the stale score; the top-K stays in range.
        h.controller.setScoreText("Rome")
        assertNull(h.state.textScore)
        h.controller.setScoreTopK(0)
        assertEquals(1, h.state.scoreTopK)
        h.controller.setScoreTopK(99)
        assertEquals(LlmChatController.MAX_SCORE_TOP_K, h.state.scoreTopK)
        h.controller.setScoreText(" ")
        assertFalse(h.state.canScore)
    }

    @Test
    fun resultsOfAModelAreHiddenWhileAnotherIsSelected() = runTest {
        val h = Harness(this)
        val first = h.state.modelPath
        // Another model is chosen while the first one is still loading for the score and the rendering.
        h.controller.score()
        runCurrent()
        h.controller.setModelPath("/models/other.gguf")
        advanceUntilIdle()
        assertEquals(1, h.factory.opened.size)
        assertNull(h.state.textScore, "scored by the first model, the other one is selected")
        h.controller.setModelPath(first)
        assertNotNull(h.state.textScore, "the scoring model is selected again")

        h.controller.showRenderedPrompt()
        runCurrent()
        h.controller.setModelPath("/models/other.gguf")
        advanceUntilIdle()
        assertNull(h.state.renderedPrompt, "rendered by the first model, the other one is selected")
        h.controller.setModelPath(first)
        assertNotNull(h.state.renderedPrompt, "the rendering model is selected again")
    }

    @Test
    fun aScoreNoLongerMatchingItsInputsIsDropped() = runTest {
        val h = Harness(this)
        h.controller.setScoreTopK(2)
        h.controller.score()
        // Edited while the score is still running: the result is for text the fields no longer hold.
        h.controller.setScoreText(" Lyon")
        advanceUntilIdle()
        assertEquals(LlmChatController.DEFAULT_SCORE_TEXT, h.model.scoreCalls.single().second)
        assertNull(h.state.textScore)

        h.controller.score()
        advanceUntilIdle()
        assertNotNull(h.state.textScore)
        h.controller.setScoreTopK(2)
        assertNotNull(h.state.textScore, "the same number of alternatives keeps the score")
        h.controller.setScoreTopK(3)
        assertNull(h.state.textScore, "another number of alternatives drops it")
    }

    @Test
    fun aRenderedPromptIsHiddenOnceItsInputsChange() = runTest {
        val h = Harness(this)
        h.controller.setDraft("first")
        h.controller.showRenderedPrompt()
        advanceUntilIdle()
        assertNotNull(h.state.renderedPrompt)
        h.controller.setDraft("second")
        assertNull(h.state.renderedPrompt, "the draft changed")
        h.controller.setDraft("first")
        assertNotNull(h.state.renderedPrompt, "the same inputs again")
        h.controller.setSystemPrompt("Be terse.")
        assertNull(h.state.renderedPrompt, "the system prompt changed")
        h.controller.setSystemPrompt(DEFAULT_SYSTEM_PROMPT)
        val path = h.state.modelPath
        h.controller.setModelPath("other.gguf")
        assertNull(h.state.renderedPrompt, "another model is selected, not yet loaded")
        h.controller.setModelPath(path)
        assertNotNull(h.state.renderedPrompt, "the rendered model is selected again")
        h.say("first")
        advanceUntilIdle()
        assertNull(h.state.renderedPrompt, "the conversation changed")
    }

    @Test
    fun theLastChatReplyCanBeScored() = runTest {
        val h = Harness(this)
        h.controller.useLastReplyForScoring()
        assertEquals(LlmChatController.DEFAULT_SCORE_TEXT, h.state.scoreText, "no reply yet: inputs unchanged")
        h.say("first")
        advanceUntilIdle()
        h.say("second")
        advanceUntilIdle()
        h.controller.useLastReplyForScoring()
        assertEquals("second", h.state.scoreContext)
        assertEquals("Echo: second", h.state.scoreText)
    }

    @Test
    fun theDeviceProfileSettingReachesTheEngineAndItsResultIsShown() = runTest {
        val profile = BackendConfig(backend = ComputeBackend.CPU_ONLY, gpuLayers = 0, cpuThreads = 4, useFlashAttention = true)
        val h = Harness(
            this,
            FakeChatModelFactory {
                if (it.spec.config.useDeviceProfile) it.profileConfig = profile
                it.activeDeviceName = "Fake GPU"
            },
        )
        h.controller.loadModel()
        advanceUntilIdle()
        val first = h.model
        assertTrue(first.spec.config.useDeviceProfile)
        val loaded = h.state.loaded!!
        assertEquals(profile, loaded.appliedConfig)
        assertEquals("Fake GPU", loaded.deviceName)

        // Turning the profile off is a different engine: the old one's memory is released first (closeAndAwait).
        h.controller.setUseDeviceProfile(false)
        assertTrue(h.state.needsReload)
        h.controller.loadModel()
        advanceUntilIdle()
        assertTrue(first.awaitedClose)
        assertEquals(2, h.factory.opened.size)
        assertFalse(h.model.spec.config.useDeviceProfile)
        assertEquals(h.model.spec.config, h.state.loaded!!.appliedConfig)
    }

    @Test
    fun cancellingAReplacementStillWaitsForTheOldEngineToBeReleased() = runTest {
        val h = Harness(this)
        h.controller.loadModel()
        advanceUntilIdle()
        val first = h.model
        val gate = CompletableDeferred<Unit>()
        first.releaseGate = gate
        h.controller.setUseDeviceProfile(false)
        h.controller.loadModel()
        advanceUntilIdle()
        assertTrue(first.awaitedClose)
        h.controller.cancel()
        advanceUntilIdle()
        // The old engine is out of the cache but its memory is not free yet: the screen stays busy until it is.
        assertTrue(h.state.isBusy)
        gate.complete(Unit)
        advanceUntilIdle()
        assertTrue(first.released)
        assertFalse(h.state.isBusy)
        assertEquals(1, h.factory.opened.size, "the cancelled load never opened the replacement")
    }

    @Test
    fun aBackendFallbackIsShownWithTheLoadedModel() = runTest {
        val h = Harness(this, FakeChatModelFactory { it.backendFallbackReason = "no Vulkan device" })
        h.controller.setBackend(ComputeBackend.GPU_VULKAN)
        h.controller.loadModel()
        advanceUntilIdle()
        assertEquals("no Vulkan device", h.state.loaded!!.fallbackReason)
    }
}
