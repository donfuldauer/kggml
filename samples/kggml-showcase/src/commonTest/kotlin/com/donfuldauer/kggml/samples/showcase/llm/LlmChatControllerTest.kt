package com.donfuldauer.kggml.samples.showcase.llm

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.ManualMemoryPressureObserver
import com.donfuldauer.kggml.core.MemoryPressureLevel
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.core.StopReason
import com.donfuldauer.kggml.llama.ChatMessage
import com.donfuldauer.kggml.llama.ChatOptions
import com.donfuldauer.kggml.llama.ChatRole
import com.donfuldauer.kggml.llama.ChatTemplate
import com.donfuldauer.kggml.llama.ContextShift
import com.donfuldauer.kggml.llama.LlamaAudio
import com.donfuldauer.kggml.samples.showcase.models.ResidentModels
import com.donfuldauer.kggml.samples.showcase.whisper.AudioCapture
import com.donfuldauer.kggml.samples.showcase.whisper.CaptureFormat
import com.donfuldauer.kggml.samples.showcase.whisper.FakeAudioCapture
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlin.time.Duration
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest

@OptIn(ExperimentalCoroutinesApi::class, ExperimentalKggmlApi::class)
class LlmChatControllerTest {
    private class Harness(
        scope: TestScope,
        val factory: FakeChatModelFactory = FakeChatModelFactory(),
        val observer: ManualMemoryPressureObserver = ManualMemoryPressureObserver(),
        files: Map<String, ByteArray> = emptyMap(),
        val imageSource: ImageSource = FakeImageSource(),
        modelPath: String = "/models/qwen.gguf",
        capture: AudioCapture? = null,
    ) {
        val residents = ResidentModels(1L shl 40, observer)
        val controller = LlmChatController(
            scope = CoroutineScope(StandardTestDispatcher(scope.testScheduler) + Job()),
            factory = factory,
            residents = residents,
            ioDispatcher = StandardTestDispatcher(scope.testScheduler),
            imageSource = imageSource,
            audioCapture = capture,
            readFile = { path -> files[path] ?: throw IllegalArgumentException("No such file: $path") },
            initialModelPath = modelPath,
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
    fun initialStateNeedsAModelAndADraft() = runTest {
        val h = Harness(this, modelPath = "")
        assertFalse(h.state.canSend)
        h.controller.setDraft("hi")
        assertFalse(h.state.canSend, "no model path")
        h.controller.setModelPath("/m.gguf")
        assertTrue(h.state.canSend)
        assertNull(h.state.loaded)
        assertEquals(BackendConfig.AUTO_THREADS, h.state.cpuThreads)
        assertEquals(BackendConfig.ALL_GPU_LAYERS, h.state.gpuLayers)
    }

    @Test
    fun multiTurnChatStreamsRepliesAndReusesTheEngine() = runTest {
        val h = Harness(this)
        h.say("Hello there")
        assertTrue(h.state.isBusy)
        assertFalse(h.state.canSend)
        assertEquals("", h.state.draft)
        advanceUntilIdle()
        assertEquals(ChatActivity.IDLE, h.state.activity)
        assertEquals(
            listOf(ChatMessage(ChatRole.USER, "Hello there"), ChatMessage(ChatRole.ASSISTANT, "Echo: Hello there")),
            h.state.messages,
        )
        assertNull(h.state.streaming)
        assertContains(h.state.status!!, "3 token(s), stopped: end of generation")
        assertEquals(ComputeBackend.GPU_METAL, h.state.loaded!!.backend)

        h.say("How are you?")
        advanceUntilIdle()
        assertEquals(4, h.state.messages.size)
        assertEquals("Echo: How are you?", h.state.messages.last().content)
        assertEquals(1, h.factory.opened.size, "the resident engine is reused across turns")
        // Every turn passes the whole conversation (so the engine reuses the cached prefix of the rendered prompt).
        val (first, second) = h.model.calls
        assertEquals(listOf(ChatMessage.system(DEFAULT_SYSTEM_PROMPT), ChatMessage.user("Hello there")), first.messages)
        assertEquals(
            listOf(
                ChatMessage.system(DEFAULT_SYSTEM_PROMPT),
                ChatMessage.user("Hello there"),
                ChatMessage.assistant("Echo: Hello there"),
                ChatMessage.user("How are you?"),
            ),
            second.messages,
        )
        // The model's own template renders it; replies stop on its end-of-turn token, so no stop sequences.
        assertEquals(ChatOptions(contextShift = ContextShift.DEFAULT), second.chatOptions, "continue when full is on by default")
        assertEquals(emptyList(), second.options.stopSequences)
        assertEquals(256, second.options.maxTokens)
    }

    @Test
    fun streamingShowsPartialTextAndCancelKeepsIt() = runTest {
        val gate = Channel<Unit>(Channel.UNLIMITED)
        val h = Harness(
            this,
            FakeChatModelFactory {
                it.tokenGate = gate
                it.reply = { "one two three four" }
            },
        )
        h.say("count")
        advanceUntilIdle()
        assertEquals(ChatActivity.GENERATING, h.state.activity)
        assertEquals("", h.state.streaming)
        gate.send(Unit)
        gate.send(Unit)
        advanceUntilIdle()
        assertEquals("one two", h.state.streaming)
        h.controller.cancel()
        advanceUntilIdle()
        assertEquals(ChatActivity.IDLE, h.state.activity)
        assertNull(h.state.streaming)
        assertEquals("Cancelled", h.state.status)
        assertEquals(ChatMessage(ChatRole.ASSISTANT, "one two"), h.state.messages.last())
    }

    @Test
    fun inBandErrorIsShownAndPartialReplyKept() = runTest {
        val h = Harness(this, FakeChatModelFactory { it.streamError = InvalidInputException("prompt too long") })
        h.say("hi")
        advanceUntilIdle()
        assertContains(h.state.error!!, "InvalidInputException: prompt too long")
        assertEquals(ChatMessage(ChatRole.ASSISTANT, "Echo:"), h.state.messages.last())
    }

    @Test
    fun modelLoadFailureIsReported() = runTest {
        val h = Harness(this, FakeChatModelFactory(failure = ModelLoadException("not a GGUF file")))
        h.say("hi")
        advanceUntilIdle()
        assertContains(h.state.error!!, "ModelLoadException: not a GGUF file")
        assertNull(h.state.loaded)
        assertTrue(h.residents.state.value.entries.isEmpty())
    }

    @Test
    fun projectorLoadFailureExplainsThatAProjectorBelongsToItsModel() = runTest {
        val failure = ModelLoadException(
            "kggml_llama_mtmd_init failed: KGGML_STATUS_MODEL_LOAD_FAILED (1): libmtmd could not load projector " +
                "'/models/mmproj-SmolVLM.gguf' (invalid file or not compatible with the text model)",
        )
        val h = Harness(this, FakeChatModelFactory(failure = failure))
        h.controller.useModel("/models/qwen.gguf")
        h.controller.useProjector("/models/mmproj-SmolVLM.gguf")
        h.say("hi")
        advanceUntilIdle()
        assertContains(h.state.error!!, "libmtmd could not load projector")
        assertContains(h.state.error!!, "only works with the model it was made for")

        // Not a projector problem (or no projector set): no hint.
        assertEquals("", projectorHint(ModelLoadException("not a GGUF file"), "/models/mmproj.gguf"))
        assertEquals("", projectorHint(failure, ""))
        assertEquals("", projectorHint(IllegalStateException("projector"), "/models/mmproj.gguf"))
    }

    @Test
    fun threadAndGpuLayerChangesReloadTheEngineWithTheNewConfig() = runTest {
        val h = Harness(this)
        h.controller.loadModel()
        advanceUntilIdle()
        val first = h.model
        assertEquals(BackendConfig(), first.spec.config)

        h.controller.setCpuThreads(4)
        h.controller.setGpuLayers(12)
        assertTrue(h.state.needsReload)
        h.controller.loadModel()
        advanceUntilIdle()
        assertTrue(first.closed, "the engine with the old configuration is closed")
        val second = h.model
        assertEquals(BackendConfig(cpuThreads = 4, gpuLayers = 12), second.spec.config)
        assertEquals(4, h.state.loaded!!.config.cpuThreads)
        assertFalse(h.state.needsReload)

        // CPU_ONLY always loads with 0 GPU layers.
        h.controller.setBackend(ComputeBackend.CPU_ONLY)
        h.say("hi")
        advanceUntilIdle()
        assertTrue(second.closed)
        assertEquals(BackendConfig(backend = ComputeBackend.CPU_ONLY, gpuLayers = 0, cpuThreads = 4), h.model.spec.config)
        assertEquals(ComputeBackend.CPU_ONLY, h.state.loaded!!.backend)
        assertEquals(listOf(h.model.spec.key), h.residents.state.value.entries.map { it.key })
    }

    @Test
    fun threadAndLayerSettersClampToValidValues() = runTest {
        val h = Harness(this)
        h.controller.setCpuThreads(0)
        assertEquals(BackendConfig.AUTO_THREADS, h.state.cpuThreads)
        h.controller.setCpuThreads(1000)
        assertEquals(LlmChatController.MAX_THREADS, h.state.cpuThreads)
        h.controller.setGpuLayers(-5)
        assertEquals(BackendConfig.ALL_GPU_LAYERS, h.state.gpuLayers)
        h.controller.setMaxTokens(1)
        assertEquals(16, h.state.maxTokens)
    }

    @Test
    fun snapshotSaveAndRestoreBringBackKvCacheAndConversation() = runTest {
        val h = Harness(this)
        h.say("first")
        advanceUntilIdle()
        h.controller.saveSnapshot()
        advanceUntilIdle()
        val snapshot = h.state.snapshots.single()
        assertEquals(2, snapshot.messages.size)
        assertContentEquals("session:1".encodeToByteArray(), snapshot.bytes)
        assertContains(h.state.status!!, "Saved snapshot #1")

        h.say("second")
        advanceUntilIdle()
        assertEquals(4, h.state.messages.size)
        h.controller.restoreSnapshot(snapshot.id)
        advanceUntilIdle()
        assertEquals(2, h.state.messages.size)
        assertContentEquals(snapshot.bytes, h.model.restored.single())
        assertContains(h.state.status!!, "Restored snapshot #1")

        h.controller.deleteSnapshot(snapshot.id)
        assertTrue(h.state.snapshots.isEmpty())
    }

    @Test
    fun clearConversationClearsTheKvCache() = runTest {
        val h = Harness(this)
        h.say("first")
        advanceUntilIdle()
        h.controller.clearConversation()
        advanceUntilIdle()
        assertTrue(h.state.messages.isEmpty())
        assertEquals(1, h.model.sessionClears)
        assertFalse(h.state.canSaveSnapshot)
    }

    @Test
    fun evictedEngineIsReloadedOnNextUse() = runTest {
        val h = Harness(this)
        h.say("first")
        advanceUntilIdle()
        val first = h.model
        h.observer.emit(MemoryPressureLevel.CRITICAL)
        assertTrue(first.closed, "an idle engine is closed on an OS low-memory signal")
        assertTrue(h.residents.state.value.entries.isEmpty())

        h.controller.loadModel()
        advanceUntilIdle()
        assertEquals(2, h.factory.opened.size)
        assertEquals("Model was evicted from memory and has been reloaded", h.state.status)
        h.say("second")
        advanceUntilIdle()
        assertEquals(2, h.factory.opened.size)
        assertEquals("Echo: second", h.state.messages.last().content)
    }

    @Test
    fun leasedEngineSurvivesLowMemoryDuringGeneration() = runTest {
        val gate = Channel<Unit>(Channel.UNLIMITED)
        val h = Harness(this, FakeChatModelFactory { it.tokenGate = gate })
        h.say("hi")
        advanceUntilIdle()
        h.observer.emit(MemoryPressureLevel.CRITICAL)
        assertFalse(h.model.closed, "an engine in use is never evicted")
        repeat(3) { gate.send(Unit) }
        advanceUntilIdle()
        assertEquals("Echo: hi", h.state.messages.last().content)
    }

    @Test
    fun jsonSchemaExtractionUsesAGrammarAndValidatesLive() = runTest {
        val gate = Channel<Unit>(Channel.UNLIMITED)
        val h = Harness(this, FakeChatModelFactory { it.tokenGate = gate })
        h.controller.extract()
        advanceUntilIdle()
        assertEquals(ChatActivity.EXTRACTING, h.state.activity)
        gate.send(Unit)
        advanceUntilIdle()
        assertIs<JsonValidation.Incomplete>(h.state.validation, "a half-streamed object is incomplete, not invalid")
        repeat(10) { gate.send(Unit) }
        advanceUntilIdle()
        assertEquals("""{"name": "Maria", "age": 34, "city": "Lisbon"}""", h.state.extractionOutput)
        assertIs<JsonValidation.Valid>(h.state.validation)
        val call = h.model.calls.single()
        assertNotNull(call.options.grammar)
        assertEquals(0f, call.options.temperature)
        assertEquals(ChatRole.SYSTEM, call.messages.first().role, "the extraction instruction has its own system prompt")
        assertContains(call.lastUserText, "Maria is 34 years old")
        assertContains(h.state.status!!, "Valid JSON")
    }

    @Test
    fun extractionReportsSchemaViolationsAndInvalidJson() = runTest {
        val h = Harness(this, FakeChatModelFactory { it.jsonReply = """{"name": "Maria", "age": "old"}""" })
        h.controller.extract()
        advanceUntilIdle()
        val violation = assertIs<JsonValidation.SchemaViolation>(h.state.validation)
        assertEquals(listOf("$.city is required", "$.age must be an integer"), violation.problems)

        h.controller.setExtractionOutput("""{"name": "x",, }""")
        assertIs<JsonValidation.Invalid>(h.state.validation)
        h.controller.setExtractionOutput("""{"name": "x", "age": 1, "city": "y"}""")
        assertIs<JsonValidation.Valid>(h.state.validation)
    }

    @Test
    fun invalidSchemaBlocksExtraction() = runTest {
        val h = Harness(this)
        h.controller.setSchema("{ not json")
        assertNotNull(h.state.schemaError)
        h.controller.extract()
        advanceUntilIdle()
        assertContains(h.state.error!!, "Schema is not valid JSON")
        assertTrue(h.factory.opened.isEmpty())
    }

    /**
     * Regression: only `IllegalArgumentException` was caught around `LlamaGrammar.jsonSchema()`, but the schema-to-GBNF
     * converter throws `InvalidInputException`, so a well-formed schema it cannot convert (here: `pattern`) escaped
     * `extract()` and crashed the click handler instead of showing "Unsupported schema: …".
     */
    @Test
    fun schemaTheGrammarConverterRejectsIsReportedAsUnsupported() = runTest {
        val h = Harness(this)
        h.controller.setSchema("""{"type": "object", "properties": {"code": {"type": "string", "pattern": "^[A-Z]+"}}}""")
        assertNull(h.state.schemaError, "the schema is well-formed JSON, so only the grammar converter can reject it")
        h.controller.extract()
        advanceUntilIdle()
        assertContains(h.state.error!!, "Unsupported schema")
        assertTrue(h.factory.opened.isEmpty())
        assertEquals(ChatActivity.IDLE, h.state.activity)
    }

    @Test
    fun embeddingsSimilarityIsComputed() = runTest {
        val h = Harness(this)
        h.controller.setEmbedTextA("abc")
        h.controller.setEmbedTextB("abc")
        h.controller.compareEmbeddings()
        advanceUntilIdle()
        assertEquals(1f, h.state.similarity!!, 1e-5f)
        assertEquals(26, h.state.embeddingDimensions)
        h.controller.setEmbedTextB("xyz")
        assertNull(h.state.similarity, "editing a text clears the stale result")
        h.controller.compareEmbeddings()
        advanceUntilIdle()
        assertEquals(0f, h.state.similarity!!, 1e-5f)
    }

    @Test
    fun visionAnalysisPassesImageBytesInMemory() = runTest {
        val png = FakeImageSource.PNG_MAGIC + ByteArray(8)
        val h = Harness(this, files = mapOf("/photos/cat.png" to png))
        h.controller.setProjectorPath("/models/mmproj.gguf")
        h.controller.setImagePath("/photos/cat.png")
        h.controller.loadImageFromPath()
        advanceUntilIdle()
        assertEquals("PNG · 16 B · cat.png", h.state.image!!.label)
        h.controller.analyzeImage()
        advanceUntilIdle()
        val call = h.model.calls.single()
        assertContentEquals(png, call.images.single())
        // The image rides on the single user message; the engine places its marker through the chat template.
        assertEquals("Describe this image in one sentence.", call.messages.single().content)
        assertEquals("An image of 1 picture(s), 16 bytes.", h.state.visionAnswer)
        assertTrue(h.state.loaded!!.supportsVision)
    }

    @Test
    fun visionWithoutProjectorFailsClearly() = runTest {
        val h = Harness(this)
        h.controller.attachImage(FakeImageSource.JPEG_MAGIC + ByteArray(4), "test")
        h.controller.analyzeImage()
        advanceUntilIdle()
        assertContains(h.state.error!!, "no vision projector")
    }

    @Test
    fun galleryAndCameraImagesAreAttached() = runTest {
        val h = Harness(this)
        assertTrue(h.controller.canPickFromGallery)
        assertTrue(h.controller.canCapture)
        h.controller.pickFromGallery()
        advanceUntilIdle()
        assertContains(h.state.image!!.label, "PNG")
        assertContains(h.state.image!!.label, "Photo library")
        h.controller.captureFromCamera()
        advanceUntilIdle()
        assertContains(h.state.image!!.label, "JPEG")
        h.controller.clearImage()
        assertNull(h.state.image)
    }

    @Test
    fun cancelledPickerLeavesNoImageAndUnreadableFileIsReported() = runTest {
        val h = Harness(this, imageSource = FakeImageSource(galleryImage = null))
        h.controller.pickFromGallery()
        advanceUntilIdle()
        assertNull(h.state.image)
        h.controller.setImagePath("/missing.png")
        h.controller.loadImageFromPath()
        advanceUntilIdle()
        assertContains(h.state.error!!, "Cannot read image")
    }

    @Test
    fun closeRemovesTheResidentEngine() = runTest {
        val h = Harness(this)
        h.controller.loadModel()
        advanceUntilIdle()
        h.controller.close()
        assertTrue(h.model.closed)
        assertTrue(h.residents.state.value.entries.isEmpty())
    }

    @Test
    fun cosineSimilarityHandlesZeroVectors() {
        assertEquals(0f, cosineSimilarity(FloatArray(3), floatArrayOf(1f, 0f, 0f)))
        assertEquals(-1f, cosineSimilarity(floatArrayOf(1f, 0f), floatArrayOf(-2f, 0f)), 1e-6f)
    }

    @Test
    fun cosineSimilarityRejectsEmbeddingsOfDifferentSizes() {
        val e = assertFailsWith<IllegalArgumentException> { cosineSimilarity(FloatArray(2), FloatArray(3)) }
        assertEquals("embedding sizes differ: 2 != 3", e.message)
    }

    @Test
    fun defaultsHaveNoModelNoPickerAndNoFileAccess() = runTest {
        val controller = LlmChatController(
            scope = CoroutineScope(StandardTestDispatcher(testScheduler) + Job()),
            factory = FakeChatModelFactory(),
            residents = ResidentModels(1L shl 40, ManualMemoryPressureObserver()),
            ioDispatcher = StandardTestDispatcher(testScheduler),
        )
        assertEquals("", controller.state.value.modelPath)
        assertFalse(controller.state.value.hasModel)
        // NoImageSource: no picker, no camera, and asking anyway attaches nothing.
        assertFalse(controller.canPickFromGallery)
        assertFalse(controller.canCapture)
        controller.pickFromGallery()
        controller.captureFromCamera()
        advanceUntilIdle()
        assertNull(controller.state.value.image)
        assertNull(controller.state.value.error)
        // Without a readFile function, loading an image by path fails visibly instead of crashing.
        controller.setImagePath("/photos/cat.png")
        controller.loadImageFromPath()
        advanceUntilIdle()
        assertEquals("Cannot read image: IllegalStateException: file access unavailable", controller.state.value.error)
        assertNull(controller.state.value.image)
    }

    @Test
    fun systemPromptLeadsTheConversation() = runTest {
        val h = Harness(this, FakeChatModelFactory { it.reply = { "Short answer." } })
        h.controller.setSystemPrompt("  Be brief. ")
        h.say("hi")
        advanceUntilIdle()
        assertEquals(listOf(ChatMessage.system("Be brief."), ChatMessage.user("hi")), h.model.calls.single().messages)
        assertEquals(ChatMessage(ChatRole.ASSISTANT, "Short answer."), h.state.messages.last())

        // A blank system prompt sends no system message at all.
        h.controller.setSystemPrompt(" ")
        h.say("again")
        advanceUntilIdle()
        assertEquals(ChatRole.USER, h.model.calls.last().messages.first().role)
    }

    @Test
    fun aModelWithItsOwnTemplateChatsWithIt() = runTest {
        val h = Harness(this)
        h.controller.loadModel()
        advanceUntilIdle()
        assertTrue(h.state.loaded!!.hasChatTemplate)
        h.say("hi")
        advanceUntilIdle()
        assertEquals(ChatTemplate.Model, h.model.calls.single().chatOptions.template)
    }

    @Test
    fun aModelWithoutAChatTemplateFallsBackToChatMlEverywhere() = runTest {
        val h = Harness(this, FakeChatModelFactory { it.chatTemplate = null })
        h.controller.loadModel()
        advanceUntilIdle()
        assertFalse(h.state.loaded!!.hasChatTemplate)
        h.say("hi")
        advanceUntilIdle()
        h.controller.extract()
        advanceUntilIdle()
        h.controller.useProjector("/models/mmproj.gguf")
        h.controller.attachImage(FakeImageSource.PNG_MAGIC + ByteArray(2), "test")
        h.controller.analyzeImage()
        advanceUntilIdle()
        assertNull(h.state.error)
        val calls = h.factory.opened.flatMap { it.calls }
        assertEquals(3, calls.size, "chat, extraction and vision")
        calls.forEach { assertEquals(ChatTemplate.Builtin("chatml"), it.chatOptions.template) }
    }

    @Test
    fun chatUsesARepetitionPenaltyButStructuredExtractionDoesNot() = runTest {
        val h = Harness(this)
        h.say("hi")
        advanceUntilIdle()
        assertEquals(CHAT_REPEAT_PENALTY, h.model.calls.single().options.repeatPenalty)
        h.controller.extract()
        advanceUntilIdle()
        assertEquals(1.0f, h.model.calls.last().options.repeatPenalty, "a penalty would fight JSON's repeated quotes")
    }

    @Test
    fun editedExtractionInputAndVisionQuestionAreSentToTheModel() = runTest {
        val h = Harness(this)
        h.controller.setExtractionInput("Bob is 40 and lives in Oslo.")
        h.controller.extract()
        advanceUntilIdle()
        val extraction = h.model.calls.single().lastUserText
        assertContains(extraction, "Text:\nBob is 40 and lives in Oslo.")
        assertFalse(extraction.contains("Maria"), "the default extraction input was replaced")

        h.controller.useProjector("/models/mmproj.gguf")
        h.controller.attachImage(FakeImageSource.PNG_MAGIC + ByteArray(2), "test")
        h.controller.setVisionQuestion("What colour is it?")
        h.controller.analyzeImage()
        advanceUntilIdle()
        val vision = h.model.calls.last()
        assertEquals("What colour is it?", vision.lastUserText)
        assertEquals(1, vision.images.size)
    }

    @Test
    fun useModelReplacesTheProjectorWithTheModelsOwnOrClearsIt() = runTest {
        val h = Harness(this, modelPath = "")
        h.controller.useModel("/models/vlm.gguf", "/models/mmproj.gguf")
        assertEquals("/models/vlm.gguf", h.state.modelPath)
        assertEquals("/models/mmproj.gguf", h.state.projectorPath)
        h.controller.useModel("/models/other.gguf")
        assertEquals("/models/other.gguf", h.state.modelPath)
        assertEquals("", h.state.projectorPath, "a projector belongs to one model: never carried over to another")
        h.controller.useProjector("/models/mmproj2.gguf")
        assertEquals("/models/other.gguf", h.state.modelPath)
        assertEquals("/models/mmproj2.gguf", h.state.projectorPath)
    }

    @Test
    fun cancellingBeforeTheFirstTokenAddsNoEmptyAssistantMessage() = runTest {
        val gate = Channel<Unit>(Channel.UNLIMITED)
        val h = Harness(this, FakeChatModelFactory { it.tokenGate = gate })
        h.say("hi")
        advanceUntilIdle()
        assertEquals("", h.state.streaming)
        h.controller.cancel()
        advanceUntilIdle()
        assertEquals(listOf(ChatMessage(ChatRole.USER, "hi")), h.state.messages)
        assertNull(h.state.streaming)
        assertEquals("Cancelled", h.state.status)
    }

    @Test
    fun cancelWithNothingRunningAndUnknownSnapshotsAreIgnored() = runTest {
        val h = Harness(this)
        h.controller.cancel()
        h.controller.restoreSnapshot(42)
        advanceUntilIdle()
        assertEquals(ChatActivity.IDLE, h.state.activity)
        assertNull(h.state.status)
        assertTrue(h.factory.opened.isEmpty(), "restoring an unknown snapshot loads nothing")
    }

    @Test
    fun snapshotsCannotBeRestoredWhileBusyAndDeleteOnlyRemovesTheGivenOne() = runTest {
        val gate = Channel<Unit>(Channel.UNLIMITED)
        val h = Harness(this, FakeChatModelFactory { it.tokenGate = gate })
        repeat(2) { gate.send(Unit) } // "Echo: first" is two tokens
        h.say("first")
        advanceUntilIdle()
        h.controller.saveSnapshot()
        advanceUntilIdle()
        h.controller.saveSnapshot()
        advanceUntilIdle()
        assertEquals(listOf(1, 2), h.state.snapshots.map { it.id })

        h.say("second") // blocks on the token gate
        advanceUntilIdle()
        assertTrue(h.state.isBusy)
        h.controller.restoreSnapshot(1)
        advanceUntilIdle()
        assertTrue(h.model.restored.isEmpty(), "a snapshot is never restored under a running generation")
        repeat(2) { gate.send(Unit) }
        advanceUntilIdle()
        assertEquals(4, h.state.messages.size)

        h.controller.deleteSnapshot(1)
        assertEquals(listOf(2), h.state.snapshots.map { it.id })
    }

    @Test
    fun stopReasonsAreLabelledInTheStatus() = runTest {
        val expected = mapOf(
            StopReason.MAX_TOKENS to "max tokens",
            StopReason.STOP_SEQUENCE to "stop sequence",
            StopReason.CONTEXT_FULL to "context full",
            null to "unknown",
        )
        for ((reason, label) in expected) {
            val h = Harness(
                this,
                FakeChatModelFactory {
                    it.stopReason = reason
                    it.reply = { "a b" }
                },
            )
            h.say("hi")
            advanceUntilIdle()
            // No virtual time passes in the fake and its prompt token count is unknown: only the TTFT is shown.
            assertEquals("2 token(s), stopped: $label · TTFT 0.0 s", h.state.status, "stop reason $reason")
        }
    }

    @Test
    fun continueWhenFullShiftsTheContextAndTheStatusCountsDroppedMessages() = runTest {
        val h = Harness(this, FakeChatModelFactory { it.reply = { "a b" } })
        assertTrue(h.state.continueWhenFull)
        h.say("hi")
        advanceUntilIdle()
        assertEquals(ContextShift.DEFAULT, h.model.calls.last().chatOptions.contextShift)
        assertFalse("dropped" in h.state.status.orEmpty(), h.state.status)

        h.model.chatDroppedMessages = 4
        h.say("more")
        advanceUntilIdle()
        assertTrue(h.state.status.orEmpty().endsWith(" · 4 earlier messages dropped"), h.state.status)
        assertEquals(" · 1 earlier message dropped", droppedLabel(1))

        h.controller.setContinueWhenFull(false)
        h.model.chatDroppedMessages = 0
        h.say("stop when full")
        advanceUntilIdle()
        assertNull(h.model.calls.last().chatOptions.contextShift, "switched off: stop with CONTEXT_FULL")
        assertFalse("dropped" in h.state.status.orEmpty(), h.state.status)
    }

    @Test
    fun analyzeImageNeedsAnImageAndAQuestion() = runTest {
        val h = Harness(this)
        h.controller.analyzeImage()
        advanceUntilIdle()
        assertTrue(h.factory.opened.isEmpty(), "no image attached")
        h.controller.attachImage(FakeImageSource.PNG_MAGIC, "test")
        h.controller.setVisionQuestion("  ")
        assertFalse(h.state.canAnalyzeImage)
        h.controller.analyzeImage()
        advanceUntilIdle()
        assertTrue(h.factory.opened.isEmpty(), "blank question")
        assertEquals(ChatActivity.IDLE, h.state.activity)
    }

    @Test
    fun emptyImagesAreRejected() = runTest {
        val h = Harness(this)
        h.controller.attachImage(ByteArray(0), "test")
        assertEquals("The image is empty", h.state.error)
        assertNull(h.state.image)
    }

    @Test
    fun pickerFailureIsReportedWithItsSource() = runTest {
        val failing = object : ImageSource {
            override val canPickFromGallery = true
            override val canCapture = true
            override suspend fun pickFromGallery(): ByteArray? = null
            override suspend fun capture(): ByteArray? = throw IllegalStateException("camera permission denied")
        }
        val h = Harness(this, imageSource = failing)
        h.controller.captureFromCamera()
        advanceUntilIdle()
        assertEquals("Camera unavailable: IllegalStateException: camera permission denied", h.state.error)
        assertNull(h.state.image)
    }

    @Test
    fun cancelWhileTheEngineIsOpeningClosesTheOpenedEngine() = runTest {
        lateinit var h: Harness
        // The cancel arrives while the factory is loading: the engine it returns must be closed, not leaked.
        h = Harness(this, FakeChatModelFactory { h.controller.cancel() })
        h.controller.loadModel()
        advanceUntilIdle()
        assertTrue(h.model.closed)
        assertNull(h.state.loaded)
        assertTrue(h.residents.state.value.entries.isEmpty())
        assertEquals("Cancelled", h.state.status)
        assertEquals(ChatActivity.IDLE, h.state.activity)
    }

    @Test
    fun closedControllerStartsNoWorkAndClosingTwiceIsHarmless() = runTest {
        val h = Harness(this)
        h.controller.close()
        h.controller.close()
        h.controller.loadModel()
        h.say("hi")
        advanceUntilIdle()
        assertTrue(h.factory.opened.isEmpty())
        assertEquals(ChatActivity.IDLE, h.state.activity)
    }
    private fun TestScope.audioHarness(
        capture: FakeAudioCapture = FakeAudioCapture(CaptureFormat(48_000, 2)),
    ): Pair<Harness, FakeAudioCapture> {
        val h = Harness(this, FakeChatModelFactory { it.supportsAudio = true }, capture = capture)
        h.controller.loadModel()
        advanceUntilIdle()
        return h to capture
    }

    @Test
    fun attachAudioNeedsAMicrophoneAndAModelThatTakesAudio() = runTest {
        val noAudio = Harness(this, capture = FakeAudioCapture())
        assertTrue(noAudio.state.micAvailable)
        assertFalse(noAudio.state.canRecordAudio, "no model loaded yet")
        noAudio.controller.loadModel()
        advanceUntilIdle()
        assertFalse(noAudio.state.loaded!!.supportsAudio)
        assertFalse(noAudio.state.canRecordAudio, "the projector takes no audio")
        noAudio.controller.startAudioRecording()
        assertFalse(noAudio.state.isRecordingAudio)

        val noMic = Harness(this, FakeChatModelFactory { it.supportsAudio = true })
        noMic.controller.loadModel()
        advanceUntilIdle()
        assertFalse(noMic.state.micAvailable)
        assertFalse(noMic.state.canRecordAudio, "no microphone")

        val (h, _) = audioHarness()
        assertTrue(h.state.loaded!!.supportsAudio)
        assertTrue(h.state.canRecordAudio)
    }

    @Test
    fun recordedClipIsSentAsPcmInTheCaptureFormat() = runTest {
        val (h, capture) = audioHarness()
        h.controller.toggleAudioRecording()
        advanceUntilIdle()
        assertTrue(h.state.isRecordingAudio)
        assertEquals(0L, h.state.recordingMs)
        assertEquals(1, capture.prepareCount)
        assertFalse(h.state.canRecordAudio, "already recording")
        h.controller.setDraft("What is said?")
        assertFalse(h.state.canSend, "the clip is still being recorded")
        capture.sendMs(500, amplitude = 0.5f)
        capture.sendMs(700, amplitude = -0.25f)
        advanceUntilIdle()
        assertEquals(1200L, h.state.recordingMs)

        h.controller.toggleAudioRecording()
        advanceUntilIdle()
        assertFalse(h.state.isRecordingAudio)
        assertEquals("Audio clip (1.2 s)", h.state.audio!!.label)
        assertContains(h.state.status!!, "Recorded Audio clip (1.2 s)")
        assertTrue(h.state.canSend)

        h.controller.send()
        assertNull(h.state.audio, "the clip went with the message")
        advanceUntilIdle()
        val clip = assertIs<LlamaAudio.Pcm>(h.model.calls.single().audio.single())
        assertEquals(48_000, clip.sampleRate)
        assertEquals(2, clip.channels)
        assertEquals(48_000 * 2 * 1200 / 1000, clip.samples.size)
        assertEquals(0.5f, clip.samples.first())
        assertEquals(-0.25f, clip.samples.last())
        val sent = h.state.messages.first()
        assertEquals("What is said?", sent.content)
        assertEquals(listOf<Any>(clip), sent.media)
        assertEquals("Heard 1 clip(s).", h.state.messages.last().content)

        // Later turns resend the conversation with the earlier clip; the new message carries none.
        h.say("Thanks")
        advanceUntilIdle()
        assertEquals(1, h.model.calls.last().audio.size)
        assertEquals("Echo: Thanks", h.state.messages.last().content)
    }

    @Test
    fun recordingStopsByItselfAtThirtySeconds() = runTest {
        val (h, capture) = audioHarness(FakeAudioCapture(CaptureFormat(16_000, 1)))
        h.controller.startAudioRecording()
        advanceUntilIdle()
        repeat(LlmChatController.MAX_AUDIO_CLIP_SECONDS + 2) { capture.sendMs(1000) }
        advanceUntilIdle()
        assertFalse(h.state.isRecordingAudio, "stopped without a tap")
        val audio = h.state.audio!!
        assertEquals(30_000L, audio.durationMs)
        assertEquals(16_000 * 30, audio.clip.samples.size)
        assertEquals("Audio clip (30.0 s)", audio.label)
    }

    @Test
    fun aClipAloneCanBeSentAndAnAttachedClipCanBeRemoved() = runTest {
        val (h, capture) = audioHarness()
        h.controller.startAudioRecording()
        advanceUntilIdle()
        capture.sendMs(300)
        advanceUntilIdle()
        h.controller.stopAudioRecording()
        advanceUntilIdle()
        assertNotNull(h.state.audio)
        h.controller.clearAudio()
        assertNull(h.state.audio)
        assertFalse(h.state.canSend, "nothing to send")
        h.say("text only")
        advanceUntilIdle()
        assertTrue(h.model.calls.single().audio.isEmpty())

        h.controller.startAudioRecording()
        advanceUntilIdle()
        capture.sendMs(300)
        advanceUntilIdle()
        h.controller.stopAudioRecording()
        advanceUntilIdle()
        assertTrue(h.state.canSend, "a clip without text is a message")
        h.controller.send()
        advanceUntilIdle()
        assertEquals("", h.model.calls.last().lastUserText)
        assertEquals(1, h.model.calls.last().lastUserAudio.size)
    }

    @Test
    fun microphoneFailuresAndEmptyRecordingsAreReported() = runTest {
        val (h, capture) = audioHarness(FakeAudioCapture().apply { prepareFailure = IllegalStateException("permission denied") })
        h.controller.startAudioRecording()
        advanceUntilIdle()
        assertFalse(h.state.isRecordingAudio)
        assertEquals("Microphone unavailable: IllegalStateException: permission denied", h.state.error)
        assertNull(h.state.audio)

        capture.prepareFailure = null
        h.controller.startAudioRecording()
        advanceUntilIdle()
        assertNull(h.state.error, "a new recording clears the error")
        capture.finish()
        advanceUntilIdle()
        assertFalse(h.state.isRecordingAudio)
        assertEquals("No audio was recorded", h.state.error)
        assertNull(h.state.audio)
    }

    @Test
    fun aClipSentToAModelWithoutAudioFailsInBand() = runTest {
        val capture = FakeAudioCapture()
        val factory = FakeChatModelFactory { it.supportsAudio = true }
        val h = Harness(this, factory, capture = capture)
        h.controller.loadModel()
        advanceUntilIdle()
        h.controller.startAudioRecording()
        advanceUntilIdle()
        capture.sendMs(200)
        advanceUntilIdle()
        h.controller.stopAudioRecording()
        advanceUntilIdle()
        // An engine that rejects the clip reports it in-band (InvalidInputException), shown like any chat error.
        h.model.supportsAudio = false
        h.controller.send()
        advanceUntilIdle()
        assertContains(h.state.error!!, "the projector takes no audio")
    }

    @Test
    fun closingStopsARunningRecording() = runTest {
        val (h, capture) = audioHarness()
        h.controller.startAudioRecording()
        advanceUntilIdle()
        capture.sendMs(100)
        advanceUntilIdle()
        h.controller.close()
        advanceUntilIdle()
        assertFalse(h.state.isRecordingAudio)
        assertNull(h.state.audio)
    }
}
