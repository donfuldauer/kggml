package com.donfuldauer.kggml.samples.showcase.llm

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.llama.KvCacheType
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotEquals
import kotlin.test.assertTrue

/** The LLM screen's KV cache type selection (#295): part of the requested spec and of the engine's resident key. */
@OptIn(ExperimentalKggmlApi::class)
class LlmChatKvCacheTest {
    @Test
    fun theKvCacheTypeIsPartOfTheRequestedSpecAndItsKey() {
        val f16 = LlmChatState(modelPath = " /models/qwen.gguf ")
        assertEquals(KvCacheType.F16, f16.requestedSpec.kvCache)
        assertEquals("/models/qwen.gguf", f16.requestedSpec.modelPath)
        val q8 = f16.copy(kvCache = KvCacheType.Q8_0)
        assertEquals(KvCacheType.Q8_0, q8.requestedSpec.kvCache)
        assertTrue(q8.requestedSpec.key.endsWith("|kv=Q8_0"))
        assertNotEquals(f16.requestedSpec.key, q8.requestedSpec.key)
        assertEquals(f16.requestedSpec.config, q8.requestedSpec.config)
    }

    @Test
    fun changingTheKvCacheTypeOfALoadedModelNeedsAReload() {
        val state = LlmChatState(modelPath = "/models/qwen.gguf")
        val spec = state.requestedSpec
        val loaded = LoadedChatModel(spec.key, spec.config.backend, false, false, 4096, "qwen", spec.config)
        assertFalse(state.copy(loaded = loaded).needsReload)
        assertTrue(state.copy(loaded = loaded, kvCache = KvCacheType.Q4_0).needsReload)
    }
}
