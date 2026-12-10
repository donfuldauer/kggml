package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InvalidInputException
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertSame
import kotlin.test.assertTrue
import kotlinx.coroutines.test.runTest

/** KV cache storage types (#295) with the fake bridge: native parameters, the flash-attention rule, sessions. */
class LlamaKvCacheTest {
    @Test
    fun typesCarryTheGgmlTypeIds() {
        assertEquals(listOf(1, 8, 2), KvCacheType.entries.map { it.ggmlTypeId })
        assertEquals(listOf("f16", "q8_0", "q4_0"), KvCacheType.entries.map { it.nativeName })
        assertEquals(listOf(false, true, true), KvCacheType.entries.map { it.isQuantized })
        assertEquals(KvCacheType.Q4_0, KvCacheType.fromGgmlTypeId(2))
        assertNull(KvCacheType.fromGgmlTypeId(0))
        assertEquals(KvCacheConfig(KvCacheType.F16, KvCacheType.F16), KvCacheConfig.DEFAULT)
        assertEquals(KvCacheType.Q8_0, KvCacheConfig(KvCacheType.Q8_0).valueType, "valueType defaults to keyType")
    }

    @Test
    fun theDefaultEngineUsesF16() = runTest {
        val bridge = FakeLlamaBridge()
        openTestEngine(bridge).use { engine ->
            val ctx = bridge.contexts.items.single()
            assertEquals(1, ctx.keyCacheType)
            assertEquals(1, ctx.valueCacheType)
            assertSame(KvCacheConfig.DEFAULT, engine.kvCacheConfig)
        }
    }

    @Test
    fun theGenerationContextGetsTheTypesAndTheEmbeddingContextStaysF16() = runTest {
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("a"))
        val kvCache = KvCacheConfig(KvCacheType.Q8_0, KvCacheType.Q4_0)
        openTestEngine(bridge, kvCache = kvCache).use { engine ->
            assertEquals(kvCache, engine.kvCacheConfig)
            val generation = bridge.contexts.items.single()
            assertEquals(8, generation.keyCacheType)
            assertEquals(2, generation.valueCacheType)
            val _ = engine.embed("hello") // creates the embedding context
            val embedding = bridge.contexts.items.last()
            assertTrue(embedding.embeddings)
            assertEquals(1, embedding.keyCacheType)
            assertEquals(1, embedding.valueCacheType)
        }
    }

    @Test
    fun aBackendFallbackKeepsTheTypes() = runTest {
        val bridge = FakeLlamaBridge(
            contextStatus = { kind -> if (kind == LlamaBackendKind.METAL) LlamaStatus.BACKEND_UNAVAILABLE else LlamaStatus.OK },
        )
        val kvCache = KvCacheConfig(KvCacheType.Q4_0)
        openTestEngine(
            bridge,
            BackendConfig(ComputeBackend.AUTO),
            available = setOf(ComputeBackend.GPU_METAL, ComputeBackend.CPU_ONLY),
            kvCache = kvCache,
        ).use { engine ->
            assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
            assertEquals(2, bridge.contexts.items.size)
            assertTrue(bridge.contexts.items.all { it.keyCacheType == 2 && it.valueCacheType == 2 })
        }
    }

    @Test
    fun aQuantizedValueCacheNeedsFlashAttention() {
        val off = BackendConfig(useFlashAttention = false)
        val e = assertFailsWith<IllegalArgumentException> { requireFlashAttentionFor(KvCacheConfig(KvCacheType.Q8_0), off) }
        assertEquals(
            "a quantized value cache (Q8_0) needs flash attention; set BackendConfig.useFlashAttention to null or true",
            e.message,
        )
        assertFailsWith<IllegalArgumentException> {
            requireFlashAttentionFor(KvCacheConfig(KvCacheType.F16, KvCacheType.Q4_0), off)
        }
        // A quantized key works with or without flash attention; null (auto) and true accept a quantized value.
        requireFlashAttentionFor(KvCacheConfig(KvCacheType.Q8_0, KvCacheType.F16), off)
        requireFlashAttentionFor(KvCacheConfig.DEFAULT, off)
        requireFlashAttentionFor(KvCacheConfig(KvCacheType.Q8_0), BackendConfig(useFlashAttention = null))
        requireFlashAttentionFor(KvCacheConfig(KvCacheType.Q4_0), BackendConfig(useFlashAttention = true))
    }

    @Test
    fun aDeviceProfileThatTurnsFlashAttentionOffIsNotAppliedToAQuantizedValueCache() {
        val profiled = BackendConfig(ComputeBackend.GPU_VULKAN, useFlashAttention = false)
        assertNull(kvCacheProfiled(KvCacheConfig(KvCacheType.Q8_0), profiled).useFlashAttention)
        assertEquals(ComputeBackend.GPU_VULKAN, kvCacheProfiled(KvCacheConfig(KvCacheType.Q8_0), profiled).backend)
        assertSame(profiled, kvCacheProfiled(KvCacheConfig(KvCacheType.Q8_0, KvCacheType.F16), profiled))
        assertSame(profiled, kvCacheProfiled(KvCacheConfig.DEFAULT, profiled))
        val on = BackendConfig(useFlashAttention = true)
        assertSame(on, kvCacheProfiled(KvCacheConfig(KvCacheType.Q4_0), on))
    }

    @Test
    fun aSessionRestoresIntoAnEngineWithTheSameTypes() = runTest {
        val kvCache = KvCacheConfig(KvCacheType.Q8_0)
        val saved = openTestEngine(FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("ab")), kvCache = kvCache).use { engine ->
            engine.generateText("hi", GenerationOptions.GREEDY)
            engine.saveSession()
        }
        assertEquals(SessionCodec.CacheTypes(8, 8), SessionCodec.decode(saved).cacheTypes)
        openTestEngine(FakeLlamaBridge(), kvCache = kvCache).use { engine ->
            engine.restoreSession(saved)
            assertEquals(SessionCodec.decode(saved).tokens.size, engine.sessionTokenCount)
        }
    }

    @Test
    fun aSessionWithOtherTypesIsRejectedAndLeavesTheCurrentSessionUntouched() = runTest {
        val saved = openTestEngine(
            FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("ab")),
            kvCache = KvCacheConfig(KvCacheType.Q8_0, KvCacheType.F16),
        ).use { engine ->
            engine.generateText("hi", GenerationOptions.GREEDY)
            engine.saveSession()
        }
        val target = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("z"))
        openTestEngine(target).use { engine ->
            engine.generateText("ab", GenerationOptions.GREEDY.copy(maxTokens = 1))
            val before = engine.sessionTokenCount
            val clears = target.clears.load()
            val e = assertFailsWith<InvalidInputException> { engine.restoreSession(saved) }
            assertEquals("session was saved with K cache q8_0 / V cache f16; this engine uses f16 / f16", e.message)
            assertEquals(before, engine.sessionTokenCount)
            assertEquals(clears, target.clears.load(), "rejected before reaching llama.cpp: the KV cache is not cleared")
            assertFalse(before == 0)
        }
    }
}
