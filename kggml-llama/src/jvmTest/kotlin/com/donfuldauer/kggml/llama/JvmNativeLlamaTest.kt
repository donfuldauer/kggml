package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.StopReason
import com.donfuldauer.kggml.core.TokenEvent
import com.donfuldauer.kggml.llama.agent.LlamaAgent
import java.io.File
import java.nio.file.Files
import java.security.MessageDigest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertTrue
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import org.junit.jupiter.api.Assumptions.assumeTrue

/**
 * [NativeLlamaEngineContract] on the JVM through the JNI bridge (`kggml_llama_jni` -> `kggml_llama` -> shared ggml),
 * plus JVM-only checks that use the test hooks of the host build.
 *
 * Skipped unless Gradle found the host builds (`build/native/lib` + `build/native-llama/lib`); with
 * `-Pkggml.requireNative=true` a missing library is a failure instead.
 */
class JvmNativeLlamaTest : NativeLlamaEngineContract() {
    private val requireNative = System.getProperty("kggml.test.requireNative").toBoolean()
    private val tempDir: File = Files.createTempDirectory("kggml-llama-test").toFile().apply { deleteOnExit() }

    override fun writeTempFile(prefix: String, bytes: ByteArray): String =
        File.createTempFile(prefix, ".gguf", tempDir).apply {
            deleteOnExit()
            writeBytes(bytes)
        }.absolutePath

    override fun deleteFile(path: String) {
        File(path).delete()
    }

    override fun directoryPath(): String = tempDir.absolutePath

    @BeforeTest
    fun requireNativeLibrary() {
        val present = System.getProperty("kggml.llama.native.path") != null
        if (requireNative) assertTrue(present, "-Pkggml.requireNative=true but the llama host build was not found")
        assumeTrue(present, "native llama host build not found; run kggml-llama/native/scripts/build-host.sh")
    }

    @Test
    fun kotlinFixtureIsByteIdenticalToTheNativeTestModel() {
        val sha = MessageDigest.getInstance("SHA-256").digest(TinyLlamaModel.bytes()).joinToString("") { "%02x".format(it) }
        // SHA-256 of the GGUF written by kggml-llama/native/tests/tiny_model.cpp through ggml's gguf_* API.
        assertEquals("202f373d8244ac6b885fb1717b4e5ade4b66c4f4ee85507594d8f21ace31adbb", sha)
    }

    /**
     * #295: with `-Pkggml.test.vulkanAddonDir` (CI Linux: the desktop Vulkan add-on on Mesa lavapipe) a Q8_0 KV cache on
     * `GPU_VULKAN` generates the greedy tokens of the CPU. Lavapipe may lack the subgroup features of Vulkan flash
     * attention; the ggml scheduler then runs attention on the CPU, and the output must still match.
     */
    @Test
    fun vulkanQuantizedKvCacheGeneratesTheCpuTokens() = runBlocking {
        assumeTrue(System.getProperty("kggml.test.expectVulkanAddon").toBoolean(), "no -Pkggml.test.vulkanAddonDir")
        val kvCache = KvCacheConfig(KvCacheType.Q8_0)
        val options = GenerationOptions.GREEDY.copy(maxTokens = 8)
        val context = LlamaContextConfig(contextLength = 128, batchSize = 32)
        val cpu = LlamaEngine(head32ModelPath, kvCache, BackendConfig(ComputeBackend.CPU_ONLY, gpuLayers = 0), context)
            .use { it.generateText("ab z ab", options) }
        val vulkan = BackendConfig(ComputeBackend.GPU_VULKAN, useDeviceProfile = false)
        LlamaEngine(head32ModelPath, kvCache, vulkan, context, LlamaEngineOptions(allowBackendFallback = false)).use { engine ->
            assertEquals(ComputeBackend.GPU_VULKAN, engine.activeBackend)
            assertEquals(cpu.text, engine.generateText("ab z ab", options).text)
        }
    }

    /** #415: the shared-model checks on `GPU_VULKAN`, under the conditions of [vulkanQuantizedKvCacheGeneratesTheCpuTokens]. */
    @Test
    fun vulkanEnginesShareOneModel() = runBlocking {
        assumeTrue(System.getProperty("kggml.test.expectVulkanAddon").toBoolean(), "no -Pkggml.test.vulkanAddonDir")
        val vulkan = BackendConfig(ComputeBackend.GPU_VULKAN, useDeviceProfile = false)
        LlamaModel(modelPath, vulkan, LlamaModelOptions(allowBackendFallback = false)).use {
            assertEquals(ComputeBackend.GPU_VULKAN, it.activeBackend)
        }
        assertLongEmbeddingMatchesTheCpu(vulkan)
        NativeSharedModelChecks.enginesGenerateConcurrentlyWithTheirOwnSessions(modelPath, vulkan)
        NativeSharedModelChecks.enginesOutliveTheModel(modelPath, vulkan)
    }

    /** A driver that computes wrongly on one engine (#568) must not look like a fault of the shared model. */
    private suspend fun assertLongEmbeddingMatchesTheCpu(vulkan: BackendConfig) {
        val context = LlamaContextConfig(contextLength = 256, batchSize = 16, embeddingPooling = LlamaPooling.MEAN)
        val (cpu, gpu) = listOf(BackendConfig(ComputeBackend.CPU_ONLY, gpuLayers = 0), vulkan).map { config ->
            LlamaEngine(modelPath, config, context, LlamaEngineOptions(allowBackendFallback = false)).use {
                it.embed("z ab ab ab z z ab ab ab z")
            }
        }
        cpu.forEachIndexed { i, value -> assertEquals(value, gpu[i], 0.01f, "one Vulkan engine differs from the CPU at value $i") }
    }

    @Test
    fun kotlinHead32FixtureIsByteIdenticalToTheNativeTestModel() {
        val sha = MessageDigest.getInstance("SHA-256").digest(TinyLlamaModel.bytes(heads = 1)).joinToString("") { "%02x".format(it) }
        // SHA-256 of the GGUF written by tiny_head32_model_path() in kggml-llama/native/tests/tiny_model.cpp.
        assertEquals("a127959b221240975a701bc087e80d38f4b4db075833f62680122aecb6442d75", sha)
    }

    @Test
    fun kotlinDraftFixturesAreByteIdenticalToTheNativeTestModels() {
        fun sha(variant: TinyLlamaModel.Variant) =
            MessageDigest.getInstance("SHA-256").digest(TinyLlamaModel.bytes(variant = variant)).joinToString("") { "%02x".format(it) }
        // SHA-256 of the GGUFs written by tiny_variant_model_path() in kggml-llama/native/tests/tiny_model.cpp (#299).
        assertEquals("2d4c5d630e7a8c8d8364d0b02f05a55248dd59fdb95fc5558693ce7f254e01eb", sha(TinyLlamaModel.Variant.ALT_WEIGHTS))
        assertEquals("48453be3b670580c45f4c65066044d6585790ebea1a7a47983ae94fc175879a5", sha(TinyLlamaModel.Variant.INCOMPATIBLE_VOCAB))
        assertEquals("202f373d8244ac6b885fb1717b4e5ade4b66c4f4ee85507594d8f21ace31adbb", sha(TinyLlamaModel.Variant.BASE))
    }

    @Test
    fun kotlinMambaFixtureIsByteIdenticalToTheNativeTestModel() {
        val sha = MessageDigest.getInstance("SHA-256").digest(TinyMambaModel.bytes()).joinToString("") { "%02x".format(it) }
        // SHA-256 of the GGUF written by tiny_mamba_model_path() in kggml-llama/native/tests/tiny_model.cpp (#388).
        assertEquals("d79f414832f71dd0499434d6a5c69a4b82900fded2b2487df512725e55945b5e", sha)
    }

    @Test
    fun kotlinGpt2FixtureIsByteIdenticalToTheNativeTestModel() {
        val sha = MessageDigest.getInstance("SHA-256").digest(TinyGpt2Model.bytes()).joinToString("") { "%02x".format(it) }
        // SHA-256 of the GGUF written by tiny_gpt2_model_path() in kggml-llama/native/tests/tiny_model.cpp (#559).
        assertEquals("781a698c1525ae1de6740f212072c896fd56b43e790bc7cded18c2edd84cb4dc", sha)
    }

    @Test
    fun kotlinRerankerFixturesAreByteIdenticalToTheNativeTestModels() {
        fun sha(bytes: ByteArray) = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
        // SHA-256 of the GGUFs written by write_tiny_reranker_model() in kggml-llama/native/tests/tiny_model.cpp (#416).
        assertEquals("1ccdaa7bcebf3f160d4dd2fe01f5aaa8b894dba991582c0e3f5251a75e3064f5", sha(TinyRerankerModel.bert()))
        assertEquals("51a4c2558a6dae1a65079503cf4fd9c6e08dae7befdd5a8db75ccc4a31341936", sha(TinyRerankerModel.qwen3()))
    }

    @Test
    fun kotlinSpeechModelsAreByteIdenticalToTheNativeTestModels() {
        fun sha(bytes: ByteArray) = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
        // SHA-256 of the GGUFs written by kggml-llama/native/tests/tiny_tts_model.cpp (#414).
        assertEquals("605446fc16445423251460435633c9fbc763b564d92a0bab1e2c99b0ad7f3146", sha(TinySpeechModels.kokoro()))
        assertEquals("65641ef75cfb59cad2a331b2b2481f4ed1fd28b370f42c5efe1d1bb623007e1d", sha(TinySpeechModels.kokoroMmproj()))
        assertEquals("8b2b3e9efe01d872b78fb530639935c6cbf2f2ce72c8318c26e14adb2d7c5d2c", sha(TinySpeechModels.pocket()))
        assertEquals("e3621128fb898d11b72f1ee161a18cb7427279d3acec2384e292caca25964ade", sha(TinySpeechModels.pocketMmproj()))
        assertEquals("ff168b19a6d24dd83a62c1bee9c98db45a43db6ffa7ac98aff3fcaa4255a8e96", sha(TinySpeechModels.pocketMmproj(false)))
    }

    @Test
    fun kotlinAudioProjectorIsByteIdenticalToTheNativeTestFixture() {
        val bytes = TinyAudioMmproj.bytes()
        val sha = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
        // SHA-256 of the GGUF written by tiny_audio_mmproj_path() in kggml-llama/native/tests/tiny_model.cpp (#297).
        assertEquals(54_912, bytes.size)
        assertEquals("c8def02b328da0a9e4a66e2d706dc97749c05009019d89d1419040db9d40425b", sha)
    }

    @Test
    fun kotlinChatFixtureIsByteIdenticalToTheNativeTestChatModel() {
        val bytes = TinyLlamaModel.bytes(TinyLlamaModel.CHAT_TEMPLATE)
        val sha = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
        // SHA-256 of the GGUF written by tiny_chat_model_path() in kggml-llama/native/tests/tiny_model.cpp.
        assertEquals("4ff95d6ab2980ce9e0eef31575ea7b5bea153b856d7321716efd47d795f80c73", sha)
    }

    @Test
    fun chatTemplatesAreReleasedAndChatWritesNoTemporaryFiles() = runBlocking {
        assumeTrue(KggmlLlamaJni.nativeTestHooksAvailable(), "host build without KGGML_LLAMA_TEST_HOOKS")
        awaitLiveObjects(0)
        val tmp = File(System.getProperty("java.io.tmpdir"))
        fun entries() = tmp.list()!!.filterNot { it.startsWith("kggml-") }.toSet()
        val before = entries()
        val engine = chatEngine(vision = true)
        assertEquals(3, liveObjects(), "model + context + projector")
        val messages = listOf(ChatMessage.user("ab"))
        engine.chatText(messages, TWO_LETTERS)
        assertEquals(4, liveObjects(), "+ the model's chat template")
        engine.chatText(messages, TWO_LETTERS)
        assertEquals(4, liveObjects(), "the parsed template is cached")
        val pixels = TinyMmproj.rgbPattern(TinyMmproj.IMAGE_SIZE, TinyMmproj.IMAGE_SIZE, 2)
        val image = LlamaImage.Rgb(TinyMmproj.IMAGE_SIZE, TinyMmproj.IMAGE_SIZE, pixels)
        engine.chatText(listOf(ChatMessage.user("ab", listOf(image))), GenerationOptions.GREEDY.copy(maxTokens = 2))
        engine.formatChat(messages, ChatOptions(ChatTemplate.Builtin("chatml")))
        assertEquals(5, liveObjects(), "+ the override slot")
        engine.formatChat(messages, ChatOptions(ChatTemplate.Jinja(TinyLlamaModel.CHAT_TEMPLATE)))
        assertEquals(5, liveObjects(), "a new override replaces the previous one")
        assertEquals(emptySet(), entries() - before, "chat renders in memory, nothing is written to disk")
        engine.close()
        awaitLiveObjects(0)
    }

    @Test
    fun agentTemplatesAndSessionsAreReleased() = runBlocking {
        assumeTrue(KggmlLlamaJni.nativeTestHooksAvailable(), "host build without KGGML_LLAMA_TEST_HOOKS")
        LlamaAgent.install()
        assumeTrue(LlamaAddons.agent!!.testLiveObjects() >= 0, "agent add-on built without test hooks")
        awaitLiveObjects(0)
        val engine = chatEngine()
        assertEquals(2, liveObjects(), "model + context")
        val messages = listOf(ChatMessage.user("ab"))
        val reply = engine.chatReply(messages, TWO_LETTERS, ChatOptions(THINKING))
        assertEquals(3, liveObjects(), "+ the agent's templates (the engine renders nothing); the session ends with the reply")
        engine.chatReply(messages + reply.message + ChatMessage.user("ba"), TWO_LETTERS, ChatOptions(THINKING))
        assertEquals(3, liveObjects(), "the agent's templates are cached")
        // A collection abandoned mid-reply frees its session too.
        val first = engine.chatEvents(messages, ENDLESS, ChatOptions(THINKING)).first()
        assertIs<ChatEvent.ReasoningDelta>(first)
        assertEquals(3, liveObjects())
        engine.close()
        awaitLiveObjects(0)
    }

    @Test
    fun kotlinProjectorFixtureIsByteIdenticalToTheNativeTestProjector() {
        val sha = MessageDigest.getInstance("SHA-256").digest(TinyMmproj.bytes()).joinToString("") { "%02x".format(it) }
        // SHA-256 of the GGUF written by write_tiny_mmproj() in kggml-llama/native/tests/tiny_model.cpp.
        assertEquals("686242ef4925d6f5c9cc1a135f76f610ccdb4d90a4a2d1d60654b05a8b7bbc22", sha)
    }

    @Test
    fun kotlinLoraFixturesAreByteIdenticalToTheNativeTestAdapters() {
        fun sha(variant: TinyLora.Variant) =
            MessageDigest.getInstance("SHA-256").digest(TinyLora.bytes(variant)).joinToString("") { "%02x".format(it) }
        // SHA-256 of the GGUFs written by write_tiny_lora() in kggml-llama/native/tests/tiny_model.cpp (#296).
        assertEquals("27e68de4314430abfb673f49a3959727d2609ed92f0a4706a03ba0d0154cd18e", sha(TinyLora.Variant.VALID))
        assertEquals("07c7392a78d3f9a2dae07d83f2e48d837994dd2f64d08565bf5c37dcfb5bd624", sha(TinyLora.Variant.WRONG_SHAPE))
        assertEquals("280c67926f0d47027a895487c2c71921421c7029f5da9c11fe24dab847648f63", sha(TinyLora.Variant.WRONG_ARCH))
        assertEquals("794317b882e0275b1de57b75057c2a8472f47e40b9eee0de571453ebb99513e0", sha(TinyLora.Variant.NOT_ADAPTER))
        assertEquals("473e6da4353cfcb7c004b000a87b95d118521a520dfc3c2a92c03057d26c3d11", sha(TinyLora.Variant.ALORA))
    }

    @Test
    fun imagePromptsWriteNoTemporaryFiles() = runBlocking {
        val tmp = File(System.getProperty("java.io.tmpdir"))
        visionEngine().use { engine ->
            // Fixtures of tests running in parallel (kggml-*) are ignored; nothing else may appear.
            fun entries() = tmp.list()!!.filterNot { it.startsWith("kggml-") }.toSet()
            val before = entries()
            val pixels = TinyMmproj.rgbPattern(45, 19, 5)
            engine.generateText(
                "ab",
                listOf(LlamaImage.Encoded(TinyMmproj.bmp(pixels, 45, 19))),
                GenerationOptions.GREEDY.copy(maxTokens = 2),
            )
            engine.generateText("ab", listOf(LlamaImage.Rgb(45, 19, pixels)), GenerationOptions.GREEDY.copy(maxTokens = 2))
            assertEquals(emptySet(), entries() - before, "images are decoded in memory, nothing is written to disk")
        }
    }

    @Test
    fun imagePromptsWithAnEmbeddedNulAreRejectedInsteadOfTruncated() = runBlocking {
        val pixels = TinyMmproj.rgbPattern(TinyMmproj.IMAGE_SIZE, TinyMmproj.IMAGE_SIZE, 1)
        val image = LlamaImage.Rgb(TinyMmproj.IMAGE_SIZE, TinyMmproj.IMAGE_SIZE, pixels)
        visionEngine().use { engine ->
            // The JNI binding hands the prompt on as a C string: the text after U+0000 would be dropped silently.
            val events = engine.generate("${LlamaEngine.MEDIA_MARKER} ab\u0000 z z", listOf(image)).toList()
            assertIs<InvalidInputException>(assertIs<TokenEvent.Error>(events.single()).exception)
            val options = GenerationOptions.GREEDY.copy(maxTokens = 2)
            assertEquals(2, engine.generateText("${LlamaEngine.MEDIA_MARKER} ab", listOf(image), options).tokens.size)
        }
    }

    @Test
    fun audioPromptsWriteNoTemporaryFiles() = runBlocking {
        val tmp = File(System.getProperty("java.io.tmpdir"))
        val projector = writeTempFile("kggml-llama-tiny-audio-mmproj-", TinyAudioMmproj.bytes())
        NativeAudioChecks.audioEngine(modelPath, projector).use { engine ->
            fun entries() = tmp.list()!!.filterNot { it.startsWith("kggml-") }.toSet()
            val before = entries()
            val sweep = TinyAudioMmproj.sweep(0.5, rate = 44_100)
            val options = GenerationOptions.GREEDY.copy(maxTokens = 2)
            engine.generateText("ab", listOf<LlamaMedia>(LlamaAudio.Encoded(TinyAudioMmproj.wav(sweep, rate = 44_100))), options)
            engine.generateText("ab", listOf<LlamaMedia>(LlamaAudio.Pcm16(TinyAudioMmproj.pcm16(sweep, 2), 44_100, 2)), options)
            assertEquals(emptySet(), entries() - before, "audio is decoded and converted in memory, nothing is written to disk")
        }
        deleteFile(projector)
    }

    @Test
    fun projectorAndImageChunksAreReleasedDeterministically() = runBlocking {
        assumeTrue(KggmlLlamaJni.nativeTestHooksAvailable(), "host build without KGGML_LLAMA_TEST_HOOKS")
        // Prior tests close their engines asynchronously on each engine's executor thread; drain them before asserting.
        awaitLiveObjects(0)
        val engine = visionEngine()
        assertEquals(3, liveObjects(), "model + context + projector")
        val image = LlamaImage.Rgb(
            TinyMmproj.IMAGE_SIZE,
            TinyMmproj.IMAGE_SIZE,
            TinyMmproj.rgbPattern(TinyMmproj.IMAGE_SIZE, TinyMmproj.IMAGE_SIZE, 1),
        )
        // Completion, invalid input, abort: the chunks (preprocessed images) and samplers never outlive the call.
        engine.generateText("ab", listOf(image), GenerationOptions.GREEDY.copy(maxTokens = 3))
        assertEquals(3, liveObjects())
        engine.generate("${LlamaEngine.MEDIA_MARKER}${LlamaEngine.MEDIA_MARKER}", listOf(image)).toList()
        engine.generate("ab", List(80) { image }).toList()
        assertEquals(3, liveObjects())
        val context = contextHandleOf(engine)
        assertEquals(LlamaStatus.OK, KggmlLlamaJni.nativeTestAbortAfterPolls(context, 1))
        val aborted = engine.generate("ab", listOf(image), GenerationOptions.GREEDY.copy(maxTokens = 50)).toList()
        assertIs<TokenEvent.Error>(aborted.last())
        assertEquals(3, liveObjects())
        engine.close()
        awaitLiveObjects(0)
    }

    @Test
    fun abortCallbackIsPolledAndEveryNativeObjectIsReleased() = runBlocking {
        assumeTrue(KggmlLlamaJni.nativeTestHooksAvailable(), "host build without KGGML_LLAMA_TEST_HOOKS")
        awaitLiveObjects(0)
        val engine = LlamaEngine(modelPath, BackendConfig(ComputeBackend.CPU_ONLY, gpuLayers = 0, cpuThreads = 2), SMALL)
        engine.generateText("ab z", GenerationOptions.GREEDY.copy(maxTokens = 4))
        engine.embed("ab")
        assertEquals(3, liveObjects(), "model + generation context + embedding context")
        val context = contextHandleOf(engine)
        assertTrue(KggmlLlamaJni.nativeTestAbortPollCount(context) > 0, "llama_set_abort_callback is polled during decode")
        engine.close()
        awaitLiveObjects(0)
    }

    @Test
    fun aContextThatCannotShiftRefusesInsteadOfAborting() = runBlocking {
        assumeTrue(KggmlLlamaJni.nativeTestHooksAvailable(), "host build without KGGML_LLAMA_TEST_HOOKS")
        val engine = LlamaEngine(
            modelPath,
            BackendConfig(ComputeBackend.CPU_ONLY, gpuLayers = 0, cpuThreads = 2),
            LlamaContextConfig(contextLength = 64, batchSize = 8),
        )
        engine.use {
            val context = contextHandleOf(engine)
            val out = IntArray(1)
            assertEquals(LlamaStatus.OK, KggmlLlamaJni.nativeContextCanShift(context, out))
            assertEquals(1, out[0])
            assertEquals(LlamaStatus.OK, KggmlLlamaJni.nativeTestForceNoShift(context))
            assertEquals(LlamaStatus.OK, KggmlLlamaJni.nativeContextCanShift(context, out))
            assertEquals(0, out[0])
            // The engine read "can shift" at load, so it asks; llama.cpp's GGML_ABORT is never reached, the call is refused.
            val endless = LlamaGrammar.gbnf("root ::= [a-z] root")
            val options = GenerationOptions.GREEDY.copy(maxTokens = engine.contextLength + 50, grammar = endless)
            val events = engine.generate("ab z", options, ContextShift()).toList()
            val error = assertIs<TokenEvent.Error>(events.last())
            assertIs<InvalidInputException>(error.exception)
            assertEquals(StopReason.CONTEXT_FULL, engine.generateText("ab z", options).stopReason, "the engine stays usable")
        }
    }

    /**
     * Live native objects of the engine (models, contexts, samplers, chat templates) and of the multimodal add-on
     * (projectors, chunks) together, when the add-on is installed.
     */
    private fun liveObjects(): Long =
        KggmlLlamaJni.nativeTestLiveObjects() + (LlamaAddons.multimodal?.testLiveObjects()?.coerceAtLeast(0L) ?: 0L) +
            (LlamaAddons.agent?.testLiveObjects()?.coerceAtLeast(0L) ?: 0L)

    private fun awaitLiveObjects(expected: Long) {
        val deadline = System.nanoTime() + 10_000_000_000L
        while (liveObjects() != expected && System.nanoTime() < deadline) Thread.sleep(5)
        assertEquals(expected, liveObjects())
    }

    private fun contextHandleOf(engine: LlamaEngine): Long =
        LlamaEngine::class.java.getDeclaredField("context").apply { isAccessible = true }.getLong(engine)
}
