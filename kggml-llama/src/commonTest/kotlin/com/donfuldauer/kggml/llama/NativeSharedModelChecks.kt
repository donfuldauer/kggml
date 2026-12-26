package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.withTimeout

/**
 * The #415 checks of [NativeLlamaEngineContract]: engines of one [LlamaModel] on the real library, on whatever backend
 * [BackendConfig] names. Each has a short timeout of its own, so that a deadlock fails quickly.
 */
@OptIn(ExperimentalKggmlApi::class)
internal object NativeSharedModelChecks {
    private const val ENGINES = 3
    private const val ROUNDS = 3
    private val TIMEOUT = 40.seconds
    private val CONTEXT = LlamaContextConfig(contextLength = 256, batchSize = 16, embeddingPooling = LlamaPooling.MEAN)
    private val GREEDY = GenerationOptions.GREEDY.copy(maxTokens = 16)
    private val PROMPTS = listOf("ab z", "z ab ab ab z z ab ab ab z", "b a")

    /** Loads the model on [config]'s backend or not at all: a check that fell back to the CPU would pass for nothing. */
    private suspend fun openModel(modelPath: String, config: BackendConfig, options: LlamaModelOptions = LlamaModelOptions()) =
        LlamaModel(modelPath, config, options.copy(allowBackendFallback = false))

    /** Runs [block] for every engine at the same time and returns the results in order. */
    private suspend fun <T> List<LlamaEngine>.atOnce(block: suspend (Int, LlamaEngine) -> T): List<T> = coroutineScope {
        mapIndexed { i, engine -> async(Dispatchers.Default) { block(i, engine) } }.awaitAll()
    }

    /** Two turns of a conversation, the second continuing the session of the first, and an embedding. */
    private suspend fun conversation(engine: LlamaEngine, prompt: String): Pair<List<Int>, List<Float>> {
        engine.clearSession()
        val first = engine.generateText(prompt, GREEDY)
        val held = engine.sessionTokenCount
        val second = engine.generateText(prompt + first.text + " z", GREEDY)
        assertTrue(engine.sessionTokenCount > held, "the second turn extends this engine's session")
        return (first.tokens + second.tokens).toList() to engine.embed(prompt).toList()
    }

    /** Engines generating at the same time give what each prompt gives on an engine with a model of its own. */
    suspend fun enginesGenerateConcurrentlyWithTheirOwnSessions(modelPath: String, config: BackendConfig) = withTimeout(TIMEOUT) {
        val alone = LlamaEngine(modelPath, config, CONTEXT, LlamaEngineOptions(allowBackendFallback = false)).use { engine ->
            PROMPTS.map { conversation(engine, it) }
        }
        openModel(modelPath, config).use { model ->
            val engines = List(ENGINES) { model.newEngine(CONTEXT) }
            repeat(ROUNDS) { round ->
                assertEquals(alone, engines.atOnce { i, engine -> conversation(engine, PROMPTS[i]) }, "round $round")
            }
            engines.forEach { it.closeAndAwait() }
        }
    }

    /** A closed model still serves its engines, and one engine closing leaves the others alone. */
    suspend fun enginesOutliveTheModel(modelPath: String, config: BackendConfig) = withTimeout(TIMEOUT) {
        val model = openModel(modelPath, config)
        val engines = List(ENGINES) { model.newEngine(CONTEXT) }
        model.close()
        val expected = engines.last().generateText(PROMPTS[0], GREEDY).tokens.toList()
        val results = engines.atOnce { i, engine ->
            engine.clearSession()
            if (i == 0) engine.closeAndAwait().let { expected } else engine.generateText(PROMPTS[0], GREEDY).tokens.toList()
        }
        assertEquals(List(ENGINES) { expected }, results)
        engines.forEach { it.close() }
        model.closeAndAwait()
    }

    /** Engines score with their own scales of one loaded adapter at the same time. */
    suspend fun everyEngineHasItsOwnLoraScales(
        write: (String, ByteArray) -> String,
        delete: (String) -> Unit,
        modelPath: String,
        config: BackendConfig,
    ) = withTimeout(TIMEOUT) {
        suspend fun LlamaEngine.logProbs() =
            score(tokenize("ab z ab z", addSpecial = true)).tokenLogProbabilities.let { it.copyOf(it.size - 1) }
        val adapter = write("kggml-llama-tiny-lora-shared-", TinyLora.bytes(TinyLora.Variant.VALID))
        try {
            val base = LlamaEngine(modelPath, config, CONTEXT, LlamaEngineOptions(allowBackendFallback = false)).use { it.logProbs() }
            openModel(modelPath, config, LlamaModelOptions(loraAdapters = listOf(LlamaLoraAdapter(adapter, scale = 0f)))).use { model ->
                val engines = List(ENGINES) { model.newEngine(CONTEXT) }
                engines.forEachIndexed { i, engine -> engine.setLoraScales(listOf(i.toFloat())) }
                val alone = engines.map { it.logProbs() }
                assertContentEquals(base, alone[0], "scale 0 is the plain model")
                assertFalse(alone[1].contentEquals(alone[2]), "the scales differ")
                engines.atOnce { _, engine -> List(ROUNDS) { engine.logProbs() } }.forEachIndexed { i, runs ->
                    runs.forEach { assertContentEquals(alone[i], it, "engine $i") }
                }
                engines.forEach { it.closeAndAwait() }
            }
        } finally {
            delete(adapter)
        }
    }

    /** Engines with different images encode them with one projector at the same time. */
    suspend fun enginesShareTheProjector(modelPath: String, projectorPath: String, config: BackendConfig) = withTimeout(TIMEOUT) {
        fun image(seed: Int) = LlamaImage.Rgb(28, 28, ByteArray(28 * 28 * 3) { (it * 37 + seed * 101).toByte() })
        openModel(modelPath, config, LlamaModelOptions(projectorPath = projectorPath)).use { model ->
            val engines = List(ENGINES) { model.newEngine(CONTEXT) }
            val options = GREEDY.copy(sampler = SamplerOptions(topLogprobs = 1))
            suspend fun LlamaEngine.describe(seed: Int) = generateText("ab z", listOf(image(seed)), options).logprobs?.map { it.logprob }
            val alone = List(ENGINES) { engines[0].describe(it) }
            assertEquals(ENGINES, alone.toSet().size, "the image changes the output")
            repeat(ROUNDS) { assertEquals(alone, engines.atOnce { i, engine -> engine.describe(i) }, "round $it") }
            engines.forEach { it.closeAndAwait() }
        }
    }
}
