package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InvalidInputException
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/**
 * The #296 checks of [NativeLlamaEngineContract]: LoRA adapters ([TinyLora]) on the tiny model and the real library;
 * kept apart so the contract class stays readable. Each check writes its fixtures with `write` and removes them with
 * `delete`.
 */
@OptIn(ExperimentalKggmlApi::class)
internal object NativeLoraChecks {
    /** Every check, in order. */
    val all: List<suspend ((String, ByteArray) -> String, (String) -> Unit) -> Unit> = listOf(
        ::adapterChangesOutputAndScalesClearTheSession,
        ::unusableAdaptersFailTyped,
        ::sessionsCarryTheActiveAdapters,
    )

    private val CPU2 = BackendConfig(ComputeBackend.CPU_ONLY, gpuLayers = 0, cpuThreads = 2)
    private val CONTEXT = LlamaContextConfig(contextLength = 256, batchSize = 16, embeddingPooling = LlamaPooling.MEAN)

    /** Writes the model and the adapter variants, runs [block] with their paths, then deletes them. */
    private suspend fun withFixtures(
        write: (String, ByteArray) -> String,
        delete: (String) -> Unit,
        block: suspend (model: String, adapters: Map<TinyLora.Variant, String>) -> Unit,
    ) {
        val model = write("kggml-llama-tiny-", TinyLlamaModel.bytes())
        val adapters = TinyLora.Variant.entries.associateWith { write("kggml-llama-tiny-lora-${it.name.lowercase()}-", TinyLora.bytes(it)) }
        try {
            block(model, adapters)
        } finally {
            delete(model)
            adapters.values.forEach(delete)
        }
    }

    private suspend fun engine(model: String, vararg adapters: LlamaLoraAdapter): LlamaEngine =
        LlamaEngine(model, CPU2, CONTEXT, LlamaEngineOptions(loraAdapters = adapters.toList()))

    /** Log-probabilities the model gives a fixed sequence (raw logits: no sampler involved; without the last, NaN row). */
    private suspend fun LlamaEngine.logProbs(): FloatArray {
        val tokens = tokenize("ab z ab z", addSpecial = true)
        return score(tokens).tokenLogProbabilities.let { it.copyOf(it.size - 1) }
    }

    /**
     * An adapter at scale 1 changes the logits and embeddings; at scale 0 the engine matches one without adapters bit
     * for bit. `setLoraScales` clears the session only when the active set changes. CPU_ONLY keeps it on the CPU.
     */
    suspend fun adapterChangesOutputAndScalesClearTheSession(write: (String, ByteArray) -> String, delete: (String) -> Unit) =
        withFixtures(write, delete) { model, adapters ->
            val valid = adapters.getValue(TinyLora.Variant.VALID)
            val (base, baseEmbedding) = engine(model).use { it.logProbs() to it.embed("ab z") }
            engine(model, LlamaLoraAdapter(valid, scale = 1f)).use { engine ->
                assertFalse(engine.usesGpu, "CPU_ONLY creates no GPU backend for the adapter either")
                assertEquals(listOf(1f), engine.loraScales)
                val adapted = engine.logProbs()
                assertFalse(adapted.contentEquals(base), "the adapter changes the logits")
                assertFalse(engine.embed("ab z").contentEquals(baseEmbedding), "embed() sees the adapter")

                assertTrue(engine.sessionTokenCount > 0)
                engine.setLoraScales(listOf(1f))
                assertTrue(engine.sessionTokenCount > 0, "an unchanged set keeps the session")
                engine.setLoraScales(listOf(0f))
                assertEquals(0, engine.sessionTokenCount, "a changed set clears the session")
                assertEquals(listOf(0f), engine.loraScales)
                assertContentEquals(base, engine.logProbs(), "scale 0 is bit-identical to no adapter")
                assertContentEquals(baseEmbedding, engine.embed("ab z"))
                engine.setLoraScales(listOf(1f))
                assertContentEquals(adapted, engine.logProbs())
                assertFailsWith<IllegalArgumentException> { engine.setLoraScales(listOf(1f, 1f)) }
                assertFailsWith<IllegalArgumentException> { engine.setLoraScales(listOf(Float.NaN)) }
            }
            engine(model, LlamaLoraAdapter(valid, scale = 0f)).use { zero ->
                assertContentEquals(base, zero.logProbs(), "loaded at scale 0: no effect")
            }
        }

    /** Each pre-check row of `kggml_llama_lora_load()` fails the engine's creation with its typed exception. */
    suspend fun unusableAdaptersFailTyped(write: (String, ByteArray) -> String, delete: (String) -> Unit) =
        withFixtures(write, delete) { model, adapters ->
            val expected = mapOf(
                TinyLora.Variant.WRONG_ARCH to "adapter is for 'gpt2', the model is 'llama'",
                TinyLora.Variant.NOT_ADAPTER to "is not a LoRA adapter",
                TinyLora.Variant.ALORA to "activated LoRA (aLoRA) adapters are not supported",
                TinyLora.Variant.WRONG_SHAPE to "llama.cpp rejected the adapter",
                TinyLora.Variant.TRUNCATED to "llama.cpp rejected the adapter",
            )
            for ((variant, fragment) in expected) {
                val failure = assertFailsWith<InvalidInputException>(variant.name) {
                    engine(model, LlamaLoraAdapter(adapters.getValue(TinyLora.Variant.VALID)), LlamaLoraAdapter(adapters.getValue(variant)))
                }
                assertTrue(fragment in failure.message.orEmpty(), "${variant.name}: ${failure.message}")
            }
            // The engine still works after the failed creations freed everything.
            engine(model, LlamaLoraAdapter(adapters.getValue(TinyLora.Variant.VALID))).use { assertTrue(it.logProbs().isNotEmpty()) }
        }

    /**
     * A session saved with the adapter at scale 1 restores on an engine with the same adapter file at another path and
     * scale, and is rejected at scale 0 or without the adapter.
     */
    suspend fun sessionsCarryTheActiveAdapters(write: (String, ByteArray) -> String, delete: (String) -> Unit) =
        withFixtures(write, delete) { model, adapters ->
            val valid = adapters.getValue(TinyLora.Variant.VALID)
            val copy = write("kggml-llama-tiny-lora-copy-", TinyLora.bytes())
            try {
                val saved = engine(model, LlamaLoraAdapter(valid)).use { engine ->
                    engine.generateText("ab z", GenerationOptions.GREEDY.copy(maxTokens = 4))
                    engine.saveSession()
                }
                engine(model, LlamaLoraAdapter(copy)).use { engine ->
                    engine.restoreSession(saved)
                    assertTrue(engine.sessionTokenCount > 0, "the same adapter file at another path")
                }
                engine(model, LlamaLoraAdapter(valid, scale = 0f)).use { engine ->
                    val failure = assertFailsWith<InvalidInputException> { engine.restoreSession(saved) }
                    assertTrue("LoRA" in failure.message.orEmpty(), failure.message)
                }
                engine(model).use { engine -> assertFailsWith<InvalidInputException> { engine.restoreSession(saved) } }
            } finally {
                delete(copy)
            }
        }
}
