package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.core.StopReason
import com.donfuldauer.kggml.core.TokenEvent
import com.donfuldauer.kggml.llama.grammar.Json
import com.donfuldauer.kggml.llama.multimodal.LlamaMultimodal
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.sqrt
import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.buffer
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.flow.onEach
import kotlinx.coroutines.flow.take
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.TestResult
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext

/**
 * [LlamaEngine] against the real native library (llama.cpp + shared ggml) driven by the synthetic [TinyLlamaModel]
 * fixture. Shared by every platform: `jvmTest` (JNI) and `iosSimulatorArm64Test` (cinterop) subclass it and supply
 * file I/O and the decision whether the native library is present.
 */
abstract class NativeLlamaEngineContract {
    /** Writes [bytes] to a fresh temporary file and returns its path. */
    protected abstract fun writeTempFile(prefix: String, bytes: ByteArray): String

    protected abstract fun deleteFile(path: String)

    /** A path that exists but is a directory, not a model. */
    protected abstract fun directoryPath(): String

    protected lateinit var modelPath: String
    protected lateinit var mmprojPath: String

    /** The tiny audio projector ([TinyAudioMmproj], #297). */
    protected lateinit var audioMmprojPath: String

    /** The tiny model plus [TinyLlamaModel.CHAT_TEMPLATE] as its `tokenizer.chat_template`. */
    protected lateinit var chatModelPath: String

    /** The head-32 variant of the tiny model ([TinyLlamaModel.bytes] with one head), for quantized KV caches (#295). */
    protected lateinit var head32ModelPath: String
    private lateinit var garbagePath: String

    @BeforeTest
    fun writeFixtures() {
        modelPath = writeTempFile("kggml-llama-tiny-", TinyLlamaModel.bytes())
        mmprojPath = writeTempFile("kggml-llama-tiny-mmproj-", TinyMmproj.bytes())
        audioMmprojPath = writeTempFile("kggml-llama-tiny-audio-mmproj-", TinyAudioMmproj.bytes())
        chatModelPath = writeTempFile("kggml-llama-tiny-chat-", TinyLlamaModel.bytes(TinyLlamaModel.CHAT_TEMPLATE))
        head32ModelPath = writeTempFile("kggml-llama-tiny-head32-", TinyLlamaModel.bytes(heads = 1))
        garbagePath = writeTempFile("kggml-llama-garbage-", "this is not a GGUF model".encodeToByteArray())
    }

    @AfterTest
    fun deleteFixtures() {
        if (::modelPath.isInitialized) deleteFile(modelPath)
        if (::mmprojPath.isInitialized) deleteFile(mmprojPath)
        if (::audioMmprojPath.isInitialized) deleteFile(audioMmprojPath)
        if (::chatModelPath.isInitialized) deleteFile(chatModelPath)
        if (::head32ModelPath.isInitialized) deleteFile(head32ModelPath)
        if (::garbagePath.isInitialized) deleteFile(garbagePath)
    }

    private fun nativeTest(block: suspend CoroutineScope.() -> Unit): TestResult = runTest(timeout = 120.seconds) {
        withContext(Dispatchers.Default, block)
    }

    protected suspend fun cpuEngine(contextConfig: LlamaContextConfig = SMALL): LlamaEngine =
        LlamaEngine(modelPath, BackendConfig(ComputeBackend.CPU_ONLY, gpuLayers = 0, cpuThreads = 2), contextConfig)

    /** CPU engine with the tiny vision projector, which needs the multimodal add-on (#450; text tests run without it). */
    protected suspend fun visionEngine(contextConfig: LlamaContextConfig = SMALL): LlamaEngine =
        LlamaMultimodal.install().let { LlamaEngine(modelPath, CPU2, contextConfig, LlamaEngineOptions(projectorPath = mmprojPath)) }

    /**
     * CPU engine with the tiny audio projector (#297). Every started 30 s of audio takes
     * [TinyAudioMmproj.TOKENS_PER_WINDOW] positions, so the context holds one window plus text.
     */
    protected suspend fun audioEngine(): LlamaEngine = LlamaMultimodal.install().let {
        LlamaEngine(modelPath, CPU2, AUDIO_CONTEXT, LlamaEngineOptions(projectorPath = audioMmprojPath))
    }

    /** CPU engine on the tiny chat model, optionally with the tiny vision projector (and the multimodal add-on). */
    protected suspend fun chatEngine(vision: Boolean = false): LlamaEngine = if (vision) {
        LlamaMultimodal.install().let {
            LlamaEngine(chatModelPath, CPU2, SMALL, LlamaEngineOptions(projectorPath = mmprojPath))
        }
    } else {
        LlamaEngine(chatModelPath, CPU2, SMALL, LlamaEngineOptions())
    }

    /** CPU engine on [path] (default: the head-32 model) with the [kvCache] storage types (#295). */
    protected suspend fun kvCacheEngine(kvCache: KvCacheConfig, path: String = head32ModelPath): LlamaEngine =
        LlamaEngine(path, kvCache, BackendConfig(ComputeBackend.CPU_ONLY, gpuLayers = 0, cpuThreads = 2), SMALL)

    private suspend fun LlamaEngine.greedy(prompt: String, maxTokens: Int = 8, reuse: Boolean = true): GenerationResult =
        generateText(prompt, GenerationOptions.GREEDY.copy(maxTokens = maxTokens, reusePromptCache = reuse))

    @Test
    fun quantizedKvCachesGenerateLikeF16() = nativeTest {
        val reference = kvCacheEngine(KvCacheConfig.DEFAULT).use { it.greedy("ab z ab", 8) }
        assertEquals(8, reference.tokens.size)
        kvCacheEngine(KvCacheConfig(KvCacheType.Q8_0)).use { engine ->
            assertEquals(KvCacheConfig(KvCacheType.Q8_0, KvCacheType.Q8_0), engine.kvCacheConfig)
            assertEquals(reference.text, engine.greedy("ab z ab", 8).text, "Q8_0 keeps the greedy tokens of F16")
        }
        kvCacheEngine(KvCacheConfig(KvCacheType.Q4_0)).use { engine ->
            val first = engine.greedy("ab z ab", 8, reuse = false)
            assertEquals(8, first.tokens.size)
            assertEquals(first, engine.greedy("ab z ab", 8, reuse = false), "deterministic")
        }
    }

    @Test
    fun quantizedKvCacheSessionsRestoreOnlyIntoTheSameTypes() = nativeTest {
        val q8 = KvCacheConfig(KvCacheType.Q8_0)
        lateinit var continued: GenerationResult
        val saved = kvCacheEngine(q8).use { engine ->
            engine.greedy("ab z", 4)
            engine.saveSession().also { continued = engine.greedy("ab z ab", 4) }
        }
        kvCacheEngine(q8).use { engine ->
            engine.restoreSession(saved)
            assertEquals(continued, engine.greedy("ab z ab", 4))
        }
        kvCacheEngine(KvCacheConfig.DEFAULT).use { engine ->
            engine.greedy("z", 2)
            val count = engine.sessionTokenCount
            val e = assertFailsWith<InvalidInputException> { engine.restoreSession(saved) }
            assertEquals("session was saved with K cache q8_0 / V cache q8_0; this engine uses f16 / f16", e.message)
            assertEquals(count, engine.sessionTokenCount, "the current session is untouched")
            engine.greedy("ab", 2) // still usable
        }
    }

    @Test
    fun quantizedKvCachesNeedHeadSizesTheBlockDivides() = nativeTest {
        // The plain tiny model has 16-wide heads; Q8_0 / Q4_0 store 32 values per block.
        val e = assertFailsWith<InvalidInputException> { kvCacheEngine(KvCacheConfig(KvCacheType.Q8_0), modelPath) }
        assertTrue(e.message!!.contains("K cache type q8_0 (block size 32) does not divide the model's key head size 16"), e.message)
        assertFailsWith<IllegalArgumentException> {
            LlamaEngine(head32ModelPath, KvCacheConfig(KvCacheType.Q4_0), BackendConfig(ComputeBackend.CPU_ONLY, useFlashAttention = false))
        }
        kvCacheEngine(KvCacheConfig.DEFAULT, modelPath).use { assertEquals(2, it.greedy("ab", 2).tokens.size) }
    }

    @Test
    fun nativeInfoMatchesThePinnedUpstream() {
        val info = LlamaEngine.nativeInfo()
        assertEquals("b12816", info.llamaCppVersion)
        assertEquals("7b74cb92d67384373e87512f4ffd2dbef756b944", info.llamaCppCommit)
        assertTrue(info.systemInfo.isNotEmpty())
    }

    @Test
    fun modelDescriptionOfAnInvalidModelIsEmpty() {
        // kggml_llama_model_desc fails before writing the length; the bridge must not read it anyway (#195).
        assertEquals("", LlamaBridgeHolder.platform.get().modelDescription(0L))
    }

    @Test
    fun cpuOnlyLoadsTheTinyModelWithoutAnyGpu() = nativeTest {
        cpuEngine().use { engine ->
            assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
            assertFalse(engine.usesGpu, "CPU_ONLY hands llama.cpp an empty device list")
            val info = engine.modelInfo
            assertEquals(TinyLlamaModel.VOCAB, info.vocabularySize)
            assertEquals(TinyLlamaModel.EMBD, info.embeddingSize)
            assertEquals(TinyLlamaModel.CTX_TRAIN, info.trainContextLength)
            assertEquals(1, info.layerCount)
            assertEquals(TinyLlamaModel.BOS, info.bosToken)
            assertEquals(TinyLlamaModel.EOS, info.eosToken)
            assertFalse(info.hasEncoder)
            assertTrue(info.description.isNotEmpty())
            assertEquals(256, engine.contextLength)
        }
    }

    @Test
    fun unloadableModelsFailTyped() = nativeTest {
        for (path in listOf(modelPath + ".missing", garbagePath, directoryPath())) {
            assertFailsWith<ModelLoadException>(path) { LlamaEngine(path, BackendConfig.CPU, SMALL) }
        }
    }

    @Test
    fun tokenizerRoundTripsThroughTheSentencePieceVocabulary() = nativeTest {
        cpuEngine().use { engine ->
            val tokens = engine.tokenize("ab z")
            assertContentEquals(
                intArrayOf(TinyLlamaModel.SPACE, TinyLlamaModel.LETTER_BASE, TinyLlamaModel.LETTER_BASE + 1, TinyLlamaModel.SPACE_Z),
                tokens,
            )
            assertEquals(TinyLlamaModel.BOS, engine.tokenize("ab", addSpecial = true).first())
            assertEquals(" ab z", engine.detokenize(tokens))
            // Non-ASCII text falls back to byte tokens and still round-trips.
            assertEquals(" héllo 🙂", engine.detokenize(engine.tokenize("héllo 🙂")))
        }
    }

    @Test
    fun greedyStreamingIsDeterministicAcrossRunsAndEngines() = nativeTest {
        val first = cpuEngine().use { engine ->
            val events = engine.generate("ab", GenerationOptions.GREEDY.copy(maxTokens = 12)).toList()
            val completed = assertIs<TokenEvent.Completed>(events.last())
            val tokens = events.filterIsInstance<TokenEvent.Token>()
            assertEquals(completed.tokenCount, tokens.size)
            assertEquals(tokens.indices.toList(), tokens.map { it.index })
            assertTrue(tokens.all { it.tokenId in 0 until TinyLlamaModel.VOCAB })
            assertEquals(engine.greedy("ab", 12, reuse = false), engine.greedy("ab", 12, reuse = false))
            engine.greedy("ab", 12)
        }
        val second = cpuEngine().use { it.greedy("ab", 12) }
        assertEquals(first, second)
    }

    @Test
    fun concurrentEnginesAreIndependent() = nativeTest {
        val expected = cpuEngine().use { it.greedy("ab z", 16) }
        val engines = List(3) { cpuEngine() }
        try {
            val results = engines.map { e -> async { e.greedy("ab z", 16) } }.awaitAll()
            results.forEach { assertEquals(expected, it) }
        } finally {
            engines.forEach { it.close() }
        }
    }

    @Test
    fun gbnfGrammarConstrainsEverySampledToken() = nativeTest {
        cpuEngine().use { engine ->
            val grammar = LlamaGrammar.gbnf("root ::= \"{\\\"\" [a-z]{1,6} \"\\\"}\"")
            for (temperature in listOf(0f, 0.9f)) {
                val options = GenerationOptions(temperature = temperature, seed = 42, maxTokens = 64, grammar = grammar)
                val result = engine.generateText("ab", options)
                assertEquals(StopReason.END_OF_GENERATION, result.stopReason, "a completed grammar admits only EOG")
                assertTrue(Regex("\\{\"[a-z]{1,6}\"\\}").matches(result.text), "'${result.text}' violates the grammar")
            }
        }
    }

    @Test
    fun jsonSchemaConstrainedOutputIsValidJson() = nativeTest {
        val schema = """
            {"type":"object","properties":{
              "ok":{"type":"boolean"},
              "n":{"type":"integer"},
              "tag":{"enum":["red","green"]},
              "word":{"type":"string","maxLength":5}
            },"required":["ok","n","tag","word"]}
        """
        cpuEngine().use { engine ->
            for (seed in 1L..3L) {
                val options = GenerationOptions(temperature = 1f, seed = seed, maxTokens = 400, grammar = LlamaGrammar.jsonSchema(schema))
                val result = engine.generateText("ab", options)
                assertEquals(StopReason.END_OF_GENERATION, result.stopReason)
                val doc = assertIs<Json.Obj>(Json.parse(result.text.trim()), result.text)
                assertEquals(listOf("ok", "n", "tag", "word"), doc.members.keys.toList())
                assertIs<Json.Bool>(doc["ok"])
                assertTrue(assertIs<Json.Num>(doc["n"]).raw.matches(Regex("-?(0|[1-9][0-9]*)")))
                assertTrue(doc["tag"] in listOf(Json.Str("red"), Json.Str("green")))
                // maxLength counts code points as llama.cpp's grammar decodes them (GBNF `char` = one code point or one
                // escape). The random-weight model also emits stray bytes, which Kotlin decodes as U+FFFD.
                val word = assertIs<Json.Str>(doc["word"]).value
                if ('\uFFFD' !in word) assertTrue(word.count { !it.isLowSurrogate() } <= 5, "'$word' is longer than 5 code points")
            }
        }
    }

    @Test
    fun savedSessionRestoresIntoAnotherEngineAndContinuesIdentically() = nativeTest {
        val prompt = "ab z ab"
        lateinit var followUp: String
        lateinit var continued: GenerationResult
        var savedCount = 0
        val saved = cpuEngine().use { engine ->
            followUp = prompt + engine.greedy(prompt, 6).text + " z"
            val blob = engine.saveSession()
            savedCount = engine.sessionTokenCount
            continued = engine.greedy(followUp, 6)
            blob
        }
        cpuEngine().use { engine ->
            engine.restoreSession(saved)
            assertEquals(savedCount, engine.sessionTokenCount)
            assertEquals(continued, engine.greedy(followUp, 6))
        }
        cpuEngine().use { fresh ->
            assertEquals(continued, fresh.greedy(followUp, 6, reuse = false), "prefix reuse must not change results")
        }
    }

    @Test
    fun corruptOrForeignSessionsAreRejectedWithoutTouchingTheSession() = nativeTest {
        cpuEngine().use { engine ->
            engine.greedy("ab", 4)
            val blob = engine.saveSession()
            val count = engine.sessionTokenCount
            val foreignModel = blob.copyOf().also { it[8] = (it[8] + 1).toByte() } // n_vocab of the fingerprint
            // A damaged KV payload is caught by the container checksum before llama.cpp parses its sizes.
            val damaged = blob.copyOf().also { it.fill(0x7F, it.size - 64, it.size) }
            for (bad in listOf(blob.copyOf(blob.size - 3), foreignModel, damaged)) {
                assertFailsWith<InvalidInputException> { engine.restoreSession(bad) }
                assertEquals(count, engine.sessionTokenCount, "a rejected container leaves the session untouched")
            }
            engine.restoreSession(blob)
            assertTrue(engine.sessionTokenCount > 0)
            engine.greedy("ab", 4) // still usable
        }
    }

    @Test
    fun embeddingsAreNormalizedDeterministicAndInputDependent() = nativeTest {
        cpuEngine(SMALL.copy(embeddingPooling = LlamaPooling.MEAN)).use { engine ->
            engine.greedy("ab", 4)
            val session = engine.sessionTokenCount
            val a = engine.embed("ab z")
            assertEquals(TinyLlamaModel.EMBD, a.size)
            assertTrue(abs(sqrt(a.sumOf { (it * it).toDouble() }) - 1.0) < 1e-4)
            assertContentEquals(a, engine.embed("ab z"))
            assertFalse(a.contentEquals(engine.embed("z ab ab")))
            val raw = engine.embed("ab z", normalize = false)
            assertFalse(abs(sqrt(raw.sumOf { (it * it).toDouble() }) - 1.0) < 1e-4)
            assertEquals(session, engine.sessionTokenCount, "embeddings never touch the generation session")
        }
        cpuEngine().use { lastToken -> assertEquals(TinyLlamaModel.EMBD, lastToken.embed("ab").size) }
    }

    /** #298: advanced samplers and log-probabilities, each check on a fresh engine (bodies in NativeSamplingChecks.kt). */
    @Test
    fun advancedSamplersAndLogprobs() = nativeTest { NativeSamplingChecks.all.forEach { check -> cpuEngine().use { check(it) } } }

    @Test
    fun scoringIsANormalizedDeterministicDistribution() = nativeTest {
        cpuEngine(SMALL).use { engine ->
            val tokens = engine.tokenize("ab z ab z ab", addSpecial = true)
            val first = 2
            val rows = tokens.size - first + 1
            // Each row queries the token that follows it (the last row: token 0) and a fixed one.
            val queries = List(rows) { r -> intArrayOf(tokens.getOrElse(first + r) { 0 }, 0) }
            val scores = engine.score(tokens, firstScored = first, topK = TinyLlamaModel.VOCAB, queries = queries)
            assertEquals(rows, scores.rows)
            assertEquals(tokens.size, engine.sessionTokenCount, "the scored tokens are the session")
            for (r in 0 until rows) {
                val lp = scores.topLogProbabilities(r)
                assertTrue(abs(lp.sumOf { exp(it.toDouble()) } - 1.0) < 1e-3, "row $r sums to 1")
                assertTrue((1 until lp.size).all { lp[it - 1] >= lp[it] }, "row $r is sorted")
                val queried = scores.queryLogProbabilities(r)
                val top = scores.topTokens(r)
                assertEquals(lp[top.indexOf(queries[r][1])], queried[1], 1e-6f)
                if (r < rows - 1) assertEquals(scores.tokenLogProbabilities[r], queried[0], 1e-6f)
            }
            assertTrue(scores.tokenLogProbabilities.last().isNaN())
            val again = engine.score(tokens, firstScored = first, topK = 3)
            for (r in 0 until rows) assertContentEquals(scores.topTokens(r).copyOf(3), again.topTokens(r), "deterministic")
            engine.greedy("ab z ab z ab", 2) // generation reuses the scored session
        }
    }

    @Test
    fun outputCapKeepsScoresAndGenerationUnchanged() = nativeTest { NativeOutputCapChecks.scoresAndGenerationUnchanged { cpuEngine(it) } }

    @Test
    fun contextFullEndsGeneration() = nativeTest {
        cpuEngine(LlamaContextConfig(contextLength = 32, batchSize = 8)).use { engine ->
            // A grammar that can never complete makes end-of-generation inadmissible, so the outcome does not depend on
            // what the random-weight model would emit on this CPU's float path.
            val result = engine.generateText("ab z", ENDLESS)
            assertEquals(StopReason.CONTEXT_FULL, result.stopReason)
            assertEquals(engine.contextLength, engine.sessionTokenCount)
        }
    }

    @Test
    fun recurrentModelsStartOverWhenAPromptDivergesInsideTheSession() =
        nativeTest { NativeRecurrentChecks.promptReuseStartsOverOnDivergence(::writeTempFile, ::deleteFile) }

    /**
     * Engine options with model files of their own: #296 LoRA adapters (bodies in NativeLoraChecks.kt) and #299
     * speculative decoding with draft models (bodies in NativeSpeculativeChecks.kt).
     */
    @Test
    fun loraAdaptersAndDraftModels() =
        nativeTest { (NativeLoraChecks.all + NativeSpeculativeChecks.all).forEach { check -> check(::writeTempFile, ::deleteFile) } }

    @Test
    fun contextShiftingGeneratesPastTheContext() = nativeTest {
        cpuEngine(LlamaContextConfig(contextLength = 64, batchSize = 8)).use { engine ->
            assertTrue(engine.supportsContextShift, "the tiny llama model can shift")
            // llama.cpp pads the KV cache (64 becomes 256): generate well past whatever it holds.
            val count = engine.contextLength * 3
            val options = GenerationOptions.GREEDY.copy(maxTokens = count, grammar = LETTERS)
            val result = engine.generateText("ab z", options, ContextShift())
            assertEquals(StopReason.MAX_TOKENS, result.stopReason)
            assertEquals(count, result.tokens.size)
            assertTrue(engine.sessionTokenCount <= engine.contextLength, "session ${engine.sessionTokenCount}")
            assertEquals(StopReason.CONTEXT_FULL, engine.generateText("ab z", options).stopReason, "without a shift")

            // A session saved after shifts restores on a fresh engine and generation continues from it.
            engine.generateText(
                "ab z",
                GenerationOptions.GREEDY.copy(maxTokens = engine.contextLength + 20, grammar = LETTERS),
                ContextShift(),
            )
            val saved = engine.saveSession()
            cpuEngine(LlamaContextConfig(contextLength = 64, batchSize = 8)).use { other ->
                other.restoreSession(saved)
                assertEquals(engine.sessionTokenCount, other.sessionTokenCount)
                val more = other.generateText("ab z", GenerationOptions.GREEDY.copy(maxTokens = 20, grammar = LETTERS), ContextShift())
                assertEquals(20, more.tokens.size)
            }
        }
    }

    @Test
    fun longChatsDropWholeExchangesAndTheNextTurnReusesTheShortenedSession() = nativeTest {
        val shift = ChatOptions(contextShift = ContextShift())
        LlamaEngine(
            chatModelPath,
            BackendConfig(ComputeBackend.CPU_ONLY, gpuLayers = 0, cpuThreads = 2),
            LlamaContextConfig(contextLength = 64, batchSize = 8),
        ).use { engine ->
            val history = mutableListOf<ChatMessage>()
            // Replies of a fifth of the (padded) context: a few turns fill it, mid-reply and before generating.
            val replyLength = engine.contextLength / 5
            for (turn in 0 until 12) {
                history += ChatMessage.user(if (turn % 2 == 0) "ab" else "z")
                val reply = engine.chatText(history, GenerationOptions.GREEDY.copy(maxTokens = replyLength, grammar = LETTERS), shift)
                assertEquals(StopReason.MAX_TOKENS, reply.stopReason)
                assertEquals(replyLength, reply.tokens.size)
                assertTrue(engine.sessionTokenCount <= engine.contextLength)
                // The session is exactly the conversation without the dropped (whole) exchanges, plus the reply.
                val dropped = engine.chatDroppedMessages
                assertEquals(0, dropped % 2, "whole exchanges only ($dropped)")
                val kept = history.drop(dropped)
                val prompt = engine.tokenize(engine.formatChat(kept), addSpecial = true, parseSpecial = true)
                assertEquals(prompt.size + reply.tokens.size, engine.sessionTokenCount, "turn $turn, $dropped dropped")
                history += ChatMessage.assistant(reply.text)
            }
            assertTrue(engine.chatDroppedMessages > 0, "twelve turns exceed the context")
        }
    }

    @Test
    fun collectorCancellationStopsGenerationAndKeepsTheEngineUsable() = nativeTest {
        cpuEngine().use { engine ->
            val taken = engine.generate("ab", ENDLESS)
                .buffer(Channel.RENDEZVOUS)
                .take(3)
                .toList()
            assertEquals(3, taken.size)
            assertFalse(engine.isGenerating)
            // The prompt + the tokens decoded before the producer saw the cancellation (it runs at most one ahead).
            val prompt = engine.tokenize("ab", addSpecial = true).size
            assertTrue(engine.sessionTokenCount in prompt + 2..prompt + 3, "session holds ${engine.sessionTokenCount} tokens")
            assertEquals(engine.greedy("ab", 5, reuse = false), engine.greedy("ab", 5, reuse = false))
        }
    }

    @Test
    fun abortActiveGenerationEndsTheStreamWithACancelledError() = nativeTest {
        cpuEngine().use { engine ->
            var aborted = false
            val events = engine.generate("ab", ENDLESS)
                .buffer(Channel.RENDEZVOUS)
                .onEach { if (!aborted) aborted = engine.abortActiveGeneration() }
                .toList()
            assertTrue(aborted)
            val error = assertIs<TokenEvent.Error>(events.last())
            assertIs<InferenceCancelledException>(error.exception)
            engine.greedy("ab", 2) // still usable
        }
    }

    @Test
    fun closeDuringGenerationEndsTheStreamAndRejectsFurtherCalls() = nativeTest {
        val engine = cpuEngine()
        val events = engine.generate("ab", ENDLESS)
            .buffer(Channel.RENDEZVOUS)
            .onEach { if (!engine.isClosed) engine.close() }
            .toList()
        val error = assertIs<TokenEvent.Error>(events.last())
        assertIs<InferenceCancelledException>(error.exception)
        assertFailsWith<IllegalStateException> { engine.generate("ab").collect() }
        assertFailsWith<IllegalStateException> { engine.embed("ab") }
        engine.close()
    }

    // ---- multimodal (libmtmd) ----------------------------------------------------------------------------

    @Test
    fun visionProjectorLoadsNextToTheModel() = nativeTest {
        visionEngine().use { engine ->
            assertTrue(engine.supportsVision)
            assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
            assertFalse(engine.usesGpu)
        }
        cpuEngine().use { assertFalse(it.supportsVision) }
    }

    @Test
    fun unloadableProjectorsFailTyped() = nativeTest {
        LlamaMultimodal.install()
        for (path in listOf(garbagePath, modelPath, directoryPath(), "$garbagePath.missing")) {
            assertFailsWith<ModelLoadException>(path) {
                LlamaEngine(modelPath, BackendConfig.CPU, SMALL, LlamaEngineOptions(projectorPath = path))
            }
        }
    }

    @Test
    fun inMemoryImagePromptsGenerateDeterministically() = nativeTest {
        val pixels = TinyMmproj.rgbPattern(TinyMmproj.IMAGE_SIZE, TinyMmproj.IMAGE_SIZE, 1)
        val image = LlamaImage.Rgb(TinyMmproj.IMAGE_SIZE, TinyMmproj.IMAGE_SIZE, pixels)
        val prompt = "ab ${LlamaEngine.MEDIA_MARKER} z"
        val options = GenerationOptions.GREEDY.copy(maxTokens = 6, grammar = LETTERS)
        visionEngine().use { a ->
            visionEngine().use { b ->
                val first = a.generateText(prompt, listOf(image), options)
                assertEquals(6, first.tokens.size)
                assertTrue(first.text.isNotEmpty())
                val textTokens = a.tokenize("ab ", addSpecial = true).size
                assertTrue(a.sessionTokenCount >= textTokens + TinyMmproj.IMAGE_TOKENS + 6, "session ${a.sessionTokenCount}")
                assertEquals(first.text, a.generateText(prompt, listOf(image), options).text, "same engine, same output")
                assertEquals(first.text, b.generateText(prompt, listOf(image), options).text, "independent engines agree")
                // Without a marker one is prepended: same images, different text layout, still valid.
                assertEquals(6, a.generateText("ab z", listOf(image), options).tokens.size)
            }
        }
    }

    @Test
    fun encodedImagesDecodeInMemoryLikeTheirPixels() = nativeTest {
        val options = GenerationOptions.GREEDY.copy(maxTokens = 6, grammar = LETTERS)
        visionEngine().use { engine ->
            for ((w, h) in listOf(28 to 28, 45 to 19)) {
                val pixels = TinyMmproj.rgbPattern(w, h, 3)
                val raw = engine.generateText("ab", listOf(LlamaImage.Rgb(w, h, pixels)), options)
                val bmp = engine.generateText("ab", listOf(LlamaImage.Encoded(TinyMmproj.bmp(pixels, w, h))), options)
                assertEquals(raw.tokens.toList(), bmp.tokens.toList(), "${w}x$h: BMP is lossless")
            }
        }
    }

    @Test
    fun invalidImagePromptsFailTypedAndKeepTheEngineUsable() = nativeTest {
        val good = LlamaImage.Rgb(
            TinyMmproj.IMAGE_SIZE,
            TinyMmproj.IMAGE_SIZE,
            TinyMmproj.rgbPattern(TinyMmproj.IMAGE_SIZE, TinyMmproj.IMAGE_SIZE, 1),
        )
        visionEngine().use { engine ->
            val undecodable = engine.generate("ab", listOf(LlamaImage.Encoded("not an image".encodeToByteArray()))).toList()
            assertIs<InvalidInputException>(assertIs<TokenEvent.Error>(undecodable.single()).exception)
            val mismatch = engine.generate("${LlamaEngine.MEDIA_MARKER} ${LlamaEngine.MEDIA_MARKER}", listOf(good)).toList()
            assertIs<InvalidInputException>(assertIs<TokenEvent.Error>(mismatch.single()).exception)
            val tooMany = engine.generate("ab", List(80) { good }).toList() // 80 * 4 embeddings > 256 positions
            assertIs<InvalidInputException>(assertIs<TokenEvent.Error>(tooMany.single()).exception)
            assertEquals(
                4,
                engine.generateText("ab", listOf(good), GenerationOptions.GREEDY.copy(maxTokens = 4, grammar = LETTERS)).tokens.size,
            )
        }
        cpuEngine().use { engine ->
            val noProjector = engine.generate("ab", listOf(good)).toList()
            assertIs<InvalidInputException>(assertIs<TokenEvent.Error>(noProjector.single()).exception)
        }
    }

    @Test
    fun imagePromptGenerationIsCancellable() = nativeTest {
        val image = LlamaImage.Rgb(
            TinyMmproj.IMAGE_SIZE,
            TinyMmproj.IMAGE_SIZE,
            TinyMmproj.rgbPattern(TinyMmproj.IMAGE_SIZE, TinyMmproj.IMAGE_SIZE, 2),
        )
        visionEngine().use { engine ->
            val taken = engine.generate("ab", listOf(image), ENDLESS).buffer(Channel.RENDEZVOUS).take(2).toList()
            assertEquals(2, taken.size)
            var aborted = false
            val events = engine.generate("ab", listOf(image), ENDLESS)
                .buffer(Channel.RENDEZVOUS)
                .onEach { if (!aborted) aborted = engine.abortActiveGeneration() }
                .toList()
            assertTrue(aborted)
            assertIs<InferenceCancelledException>(assertIs<TokenEvent.Error>(events.last()).exception)
            // The image session saves and restores like a text one.
            val saved = engine.saveSession()
            val count = engine.sessionTokenCount
            engine.clearSession()
            engine.restoreSession(saved)
            assertEquals(count, engine.sessionTokenCount)
        }
    }

    // ---- audio (libmtmd, #297) -----------------------------------------------------------------------------

    @Test
    fun audioProjectorReportsItsCapabilities() = nativeTest {
        audioEngine().use { engine ->
            assertTrue(engine.supportsAudio)
            assertEquals(TinyAudioMmproj.SAMPLE_RATE, engine.audioSampleRate)
            assertFalse(engine.supportsVision)
        }
        visionEngine().use { engine ->
            assertFalse(engine.supportsAudio)
            assertNull(engine.audioSampleRate)
        }
        cpuEngine().use { engine ->
            assertFalse(engine.supportsAudio)
            assertNull(engine.audioSampleRate)
        }
    }

    @Test
    fun everyAudioKindGeneratesWithTheSameNumberOfPositions() = nativeTest {
        val sweep = TinyAudioMmproj.sweep(1.0)
        val sweep48 = TinyAudioMmproj.sweep(1.0, rate = 48_000)
        val clips = listOf(
            LlamaAudio.Pcm(sweep, TinyAudioMmproj.SAMPLE_RATE),
            LlamaAudio.Pcm16(TinyAudioMmproj.pcm16(sweep), TinyAudioMmproj.SAMPLE_RATE),
            LlamaAudio.Pcm(FloatArray(sweep48.size * 2) { sweep48[it / 2] }, 48_000, channels = 2),
            LlamaAudio.Pcm16(TinyAudioMmproj.pcm16(sweep48, channels = 2), 48_000, channels = 2),
            LlamaAudio.Encoded(TinyAudioMmproj.wav(sweep)),
        )
        val options = GenerationOptions.GREEDY.copy(maxTokens = 4, grammar = LETTERS)
        audioEngine().use { engine ->
            val sessions = clips.map { clip ->
                val result = engine.generateText("ab", listOf<LlamaMedia>(clip), options)
                assertEquals(4, result.tokens.size, "$clip")
                engine.sessionTokenCount
            }
            assertEquals(1, sessions.toSet().size, "one 30 s window each: $sessions")
            assertTrue(sessions.first() >= TinyAudioMmproj.TOKENS_PER_WINDOW + 4, "session ${sessions.first()}")
            val first = engine.generateText("ab", listOf<LlamaMedia>(clips[0]), options)
            assertEquals(first.text, engine.generateText("ab", listOf<LlamaMedia>(clips[0]), options).text, "deterministic")
            // A text follow-up starts over: audio positions are never a reusable prefix.
            assertEquals(4, engine.greedy("ab", maxTokens = 4).tokens.size)
        }
    }

    @Test
    fun invalidAudioPromptsFailTypedAndKeepTheEngineUsable() = nativeTest {
        val clip = LlamaAudio.Pcm(TinyAudioMmproj.sweep(0.5), TinyAudioMmproj.SAMPLE_RATE)
        val image = LlamaImage.Rgb(
            TinyMmproj.IMAGE_SIZE,
            TinyMmproj.IMAGE_SIZE,
            TinyMmproj.rgbPattern(TinyMmproj.IMAGE_SIZE, TinyMmproj.IMAGE_SIZE, 1),
        )
        suspend fun LlamaEngine.invalid(media: List<LlamaMedia>, prompt: String = "ab"): String {
            val events = generate(prompt, media).toList()
            return assertIs<InvalidInputException>(assertIs<TokenEvent.Error>(events.single()).exception).message.orEmpty()
        }
        audioEngine().use { engine ->
            assertTrue("media 1 is an image" in engine.invalid(listOf(clip, image)))
            assertTrue("media 0" in engine.invalid(listOf(LlamaAudio.Encoded("not audio at all".encodeToByteArray()))))
            assertTrue("media 0" in engine.invalid(listOf(LlamaAudio.Pcm(floatArrayOf(0.1f), 48_000))), "too short")
            engine.invalid(listOf(clip), "${LlamaEngine.MEDIA_MARKER} ${LlamaEngine.MEDIA_MARKER}")
            val options = GenerationOptions.GREEDY.copy(maxTokens = 2, grammar = LETTERS)
            assertEquals(2, engine.generateText("ab", listOf<LlamaMedia>(clip), options).tokens.size, "still usable")
        }
        visionEngine().use { engine ->
            assertTrue("does not accept audio" in engine.invalid(listOf(clip)))
            val wavAsImage = LlamaImage.Encoded(TinyAudioMmproj.wav(TinyAudioMmproj.sweep(0.5)))
            assertTrue("LlamaAudio.Encoded" in engine.invalid(listOf(wavAsImage)), "audio bytes are not an image")
        }
    }

    @Test
    fun audioPromptGenerationIsCancellableAndItsSessionRestores() = nativeTest {
        val clip = LlamaAudio.Pcm16(TinyAudioMmproj.pcm16(TinyAudioMmproj.sweep(2.0)), TinyAudioMmproj.SAMPLE_RATE)
        audioEngine().use { engine ->
            var aborted = false
            val events = engine.generate("ab", listOf<LlamaMedia>(clip), ENDLESS)
                .buffer(Channel.RENDEZVOUS)
                .onEach { if (!aborted) aborted = engine.abortActiveGeneration() }
                .toList()
            assertTrue(aborted)
            assertIs<InferenceCancelledException>(assertIs<TokenEvent.Error>(events.last()).exception)
            val saved = engine.saveSession()
            val count = engine.sessionTokenCount
            assertTrue(count > TinyAudioMmproj.TOKENS_PER_WINDOW, "session $count")
            engine.clearSession()
            engine.restoreSession(saved)
            assertEquals(count, engine.sessionTokenCount)
        }
    }

    // ---- chat templates ------------------------------------------------------------------------------------

    @Test
    fun chatTemplateIsReadFromTheGguf() = nativeTest {
        chatEngine().use { assertEquals(TinyLlamaModel.CHAT_TEMPLATE, it.chatTemplate) }
        cpuEngine().use { assertNull(it.chatTemplate) }
        assertTrue("chatml" in LlamaEngine.builtinChatTemplates())
    }

    @Test
    fun formatChatRendersTheModelTemplateWithExactlyOneBos() = nativeTest {
        chatEngine().use { engine ->
            val messages = listOf(ChatMessage.system("Be brief."), ChatMessage.user("ab"))
            val prompt = engine.formatChat(messages)
            assertEquals("system Be brief.</s>user ab</s>assistant ", prompt)
            assertEquals("system Be brief.</s>user ab</s>", engine.formatChat(messages, addGenerationPrompt = false))
            val tokens = engine.tokenize(prompt, addSpecial = true, parseSpecial = true)
            assertEquals(TinyLlamaModel.BOS, tokens[0])
            assertEquals(1, tokens.count { it == TinyLlamaModel.BOS }, "no double BOS")
            assertEquals(2, tokens.count { it == TinyLlamaModel.EOS }, "</s> is parsed as the end-of-turn token")
        }
    }

    @Test
    fun chatStreamsAndStopsAtTheEndOfTurnToken() = nativeTest {
        chatEngine().use { engine ->
            val events = engine.chat(listOf(ChatMessage.system("Be brief."), ChatMessage.user("ab")), TWO_LETTERS).toList()
            val completed = assertIs<TokenEvent.Completed>(events.last())
            assertEquals(StopReason.END_OF_GENERATION, completed.stopReason, "a completed grammar admits only </s>")
            assertEquals(2, events.filterIsInstance<TokenEvent.Token>().size)
            assertTrue(events.filterIsInstance<TokenEvent.Token>().none { it.tokenId == TinyLlamaModel.EOS })
        }
    }

    @Test
    fun followUpTurnsReuseTheSessionAndMatchAFreshEvaluation() = nativeTest {
        val first = listOf(ChatMessage.user("ab"))
        lateinit var second: List<ChatMessage>
        lateinit var reused: GenerationResult
        chatEngine().use { engine ->
            val reply = engine.chatText(first, TWO_LETTERS)
            assertEquals(StopReason.END_OF_GENERATION, reply.stopReason)
            val prompt = engine.tokenize(engine.formatChat(first), addSpecial = true, parseSpecial = true)
            assertEquals(prompt.size + reply.tokens.size, engine.sessionTokenCount, "the end-of-turn token is never decoded")
            second = first + ChatMessage.assistant(reply.text) + ChatMessage.user("z")
            reused = engine.chatText(second, TWO_LETTERS)
            val prompt2 = engine.tokenize(engine.formatChat(second), addSpecial = true, parseSpecial = true)
            assertEquals(prompt2.size + reused.tokens.size, engine.sessionTokenCount)
            var shared = 0
            while (shared < prompt.size && prompt[shared] == prompt2[shared]) shared++
            assertTrue(shared > 1, "the second turn shares a prefix with the first ($shared tokens)")
        }
        chatEngine().use { fresh ->
            assertEquals(reused, fresh.chatText(second, TWO_LETTERS.copy(reusePromptCache = false)), "prefix reuse must not change results")
        }
    }

    @Test
    fun builtinTemplatesRenderModelsWithoutATemplate() = nativeTest {
        cpuEngine().use { engine ->
            val messages = listOf(ChatMessage.user("ab"))
            val missing = engine.chat(messages, TWO_LETTERS).toList()
            val error = assertIs<InvalidInputException>(assertIs<TokenEvent.Error>(missing.single()).exception)
            assertTrue("ChatTemplate.Builtin" in error.message.orEmpty(), error.message)
            assertFailsWith<InvalidInputException> { engine.formatChat(messages) }

            val chatml = ChatOptions(ChatTemplate.Builtin("chatml"))
            assertEquals("<|im_start|>user\nab<|im_end|>\n<|im_start|>assistant\n", engine.formatChat(messages, chatml))
            val result = engine.chatText(messages, GenerationOptions.GREEDY.copy(maxTokens = 3, grammar = LETTERS), chatml)
            assertEquals(3, result.tokens.size)
        }
    }

    @Test
    fun templateErrorsAreInvalidInputAndKeepTheEngineUsable() = nativeTest {
        chatEngine().use { engine ->
            val messages = listOf(ChatMessage.user("ab"))
            val failures = listOf(
                ChatOptions(ChatTemplate.Jinja("{% if %}")),
                ChatOptions(ChatTemplate.Jinja("{{ raise_exception('no chats today') }}")),
                ChatOptions(ChatTemplate.Builtin("no-such-template")),
                ChatOptions(templateVariablesJson = "[1, 2]"),
                ChatOptions(templateVariablesJson = "{not json"),
            )
            for (options in failures) {
                assertFailsWith<InvalidInputException>(options.toString()) { engine.formatChat(messages, options) }
                val events = engine.chat(messages, TWO_LETTERS, options).toList()
                assertIs<InvalidInputException>(assertIs<TokenEvent.Error>(events.single()).exception, options.toString())
            }
            val raised = assertFailsWith<InvalidInputException> {
                engine.formatChat(messages, ChatOptions(ChatTemplate.Jinja("{{ raise_exception('no chats today') }}")))
            }
            assertTrue("no chats today" in raised.message.orEmpty(), raised.message)
            assertEquals(2, engine.chatText(messages, TWO_LETTERS).tokens.size)
        }
    }

    @Test
    fun visionChatCompletes() = nativeTest {
        val image = LlamaImage.Rgb(
            TinyMmproj.IMAGE_SIZE,
            TinyMmproj.IMAGE_SIZE,
            TinyMmproj.rgbPattern(TinyMmproj.IMAGE_SIZE, TinyMmproj.IMAGE_SIZE, 1),
        )
        chatEngine(vision = true).use { engine ->
            val messages = listOf(ChatMessage.user("ab", listOf(image)))
            assertEquals("user ${LlamaEngine.MEDIA_MARKER}ab</s>assistant ", engine.formatChat(messages))
            val result = engine.chatText(messages, GenerationOptions.GREEDY.copy(maxTokens = 4, grammar = LETTERS))
            assertEquals(4, result.tokens.size)
            assertTrue(engine.sessionTokenCount >= TinyMmproj.IMAGE_TOKENS + 4, "session ${engine.sessionTokenCount}")
        }
    }

    protected companion object {
        /** Two letters, then the grammar is complete and only an end-of-generation token is admissible. */
        val TWO_LETTERS: GenerationOptions =
            GenerationOptions.GREEDY.copy(maxTokens = 8, grammar = LlamaGrammar.gbnf("root ::= [a-z] [a-z]"))

        /**
         * Greedy, unlimited and constrained by a grammar that never completes, so end-of-generation is inadmissible:
         * generation only stops on cancellation or a full context, whatever the model would emit on this CPU.
         */
        val ENDLESS: GenerationOptions =
            GenerationOptions.GREEDY.copy(maxTokens = GenerationOptions.UNLIMITED, grammar = LlamaGrammar.gbnf("root ::= [a-z] root"))

        /** Letters only and never complete, so a `maxTokens` limit always produces exactly that many tokens. */
        val LETTERS: LlamaGrammar = LlamaGrammar.gbnf("root ::= [a-z] root")

        val SMALL: LlamaContextConfig = LlamaContextConfig(contextLength = 256, batchSize = 16, embeddingContextLength = 64)

        /** One 30 s audio window of [TinyAudioMmproj] plus text and output. */
        val AUDIO_CONTEXT: LlamaContextConfig = LlamaContextConfig(contextLength = 1024, batchSize = 256, embeddingContextLength = 64)

        /** The CPU with two threads, no GPU layers. */
        val CPU2: BackendConfig = BackendConfig(ComputeBackend.CPU_ONLY, gpuLayers = 0, cpuThreads = 2)
    }
}
