package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.ModelLoadException
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotEquals
import kotlin.test.assertTrue
import kotlinx.coroutines.test.runTest

/** LoRA adapters (#296) with the fake bridge: options, native lifetimes, scale changes and the session rule. */
@OptIn(ExperimentalKggmlApi::class)
class LlamaLoraTest {
    private val two = LlamaEngineOptions(loraAdapters = listOf(LlamaLoraAdapter("/a/first.gguf"), LlamaLoraAdapter("/a/second.gguf", 0.5f)))

    @Test
    fun adaptersValidate() {
        assertFailsWith<IllegalArgumentException> { LlamaLoraAdapter("") }
        assertFailsWith<IllegalArgumentException> { LlamaLoraAdapter("/a.gguf", Float.NaN) }
        assertFailsWith<IllegalArgumentException> { LlamaLoraAdapter("/a.gguf", Float.POSITIVE_INFINITY) }
        assertEquals(1f, LlamaLoraAdapter("/a.gguf").scale)
        assertEquals(-0.5f, LlamaLoraAdapter("/a.gguf", -0.5f).scale)
        assertEquals(emptyList(), LlamaEngineOptions().loraAdapters)
    }

    @Test
    fun withoutAdaptersNothingIsLoadedOrSet() = runTest {
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("a"))
        openTestEngine(bridge).use { engine ->
            engine.generateText("hi", GenerationOptions.GREEDY)
            val _ = engine.embed("hi")
            engine.setLoraScales(emptyList())
            assertEquals(emptyList(), engine.loraScales)
        }
        assertTrue(bridge.loraLoads.items.isEmpty())
        assertTrue(bridge.loraSets.items.isEmpty())
    }

    @Test
    fun adaptersLoadInOrderAndAreSetOnBothContexts() = runTest {
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("a"))
        openTestEngine(bridge, options = two).use { engine ->
            assertEquals(listOf("/a/first.gguf", "/a/second.gguf"), bridge.loraLoads.items)
            assertEquals(listOf(1f, 0.5f), engine.loraScales)
            val generation = bridge.loraSets.items.single()
            assertEquals(listOf("/a/first.gguf" to 1f, "/a/second.gguf" to 0.5f), generation.second)
            val _ = engine.embed("hi") // creates the embedding context, which gets the adapters too
            val embedding = bridge.loraSets.items.last()
            assertNotEquals(generation.first, embedding.first)
            assertEquals(generation.second, embedding.second)
        }
    }

    @Test
    fun adaptersAreFreedAfterTheContextsAndBeforeTheModel() = runTest {
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("a"))
        val engine = openTestEngine(bridge, options = two)
        val _ = engine.embed("hi")
        engine.closeAndAwait()
        val frees = bridge.frees.items
        val firstLora = frees.indexOf("lora")
        assertTrue(frees.lastIndexOf("context") < firstLora, "$frees")
        assertEquals(listOf("lora", "lora", "model"), frees.takeLast(3))
        assertTrue(bridge.live.isEmpty())
    }

    @Test
    fun aFailingAdapterFreesEverythingAndDoesNotFallBack() = runTest {
        for ((status, type) in listOf(
            LlamaStatus.INVALID_ARGUMENT to InvalidInputException::class,
            LlamaStatus.MODEL_LOAD_FAILED to ModelLoadException::class,
        )) {
            val bridge = FakeLlamaBridge()
            bridge.loraStatus = { if (it == "/a/second.gguf") status else LlamaStatus.OK }
            val failure = runCatching { openTestEngine(bridge, options = two) }.exceptionOrNull()
            assertTrue(type.isInstance(failure), "$failure")
            assertTrue("bad lora /a/second.gguf" in failure?.message.orEmpty(), failure?.message)
            assertTrue(bridge.live.isEmpty(), "the first adapter and the model are freed: ${bridge.live}")
            assertEquals(listOf("lora", "model"), bridge.frees.items)
            assertEquals(1, bridge.loads.items.size, "an adapter failure is not a backend failure")
        }
    }

    @Test
    fun setLoraScalesValidatesItsArguments() = runTest {
        openTestEngine(FakeLlamaBridge(), options = two).use { engine ->
            assertFailsWith<IllegalArgumentException> { engine.setLoraScales(listOf(1f)) }
            assertFailsWith<IllegalArgumentException> { engine.setLoraScales(listOf(1f, Float.NaN)) }
            assertEquals(listOf(1f, 0.5f), engine.loraScales)
        }
        val closed = openTestEngine(FakeLlamaBridge(), options = two)
        closed.close()
        assertFailsWith<IllegalStateException> { closed.setLoraScales(listOf(1f, 1f)) }
    }

    @Test
    fun anUnchangedActiveSetKeepsTheSessionAndAChangedOneClearsIt() = runTest {
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("ab"))
        val options = LlamaEngineOptions(
            loraAdapters = listOf(LlamaLoraAdapter("/a/first.gguf"), LlamaLoraAdapter("/a/second.gguf", 0f)),
        )
        openTestEngine(bridge, options = options).use { engine ->
            engine.generateText("hi", GenerationOptions.GREEDY)
            val session = engine.sessionTokenCount
            assertTrue(session > 0)
            val sets = bridge.loraSets.items.size

            engine.setLoraScales(listOf(1f, -0f)) // the same active adapter at the same scale
            assertEquals(session, engine.sessionTokenCount)
            assertEquals(sets, bridge.loraSets.items.size, "nothing to apply")

            engine.setLoraScales(listOf(1f, 0.25f))
            assertEquals(0, engine.sessionTokenCount, "the second adapter became active")
            assertEquals(listOf("/a/first.gguf" to 1f, "/a/second.gguf" to 0.25f), bridge.loraSets.items.last().second)
            assertEquals(listOf(1f, 0.25f), engine.loraScales)

            engine.generateText("hi", GenerationOptions.GREEDY)
            assertTrue(engine.sessionTokenCount > 0)
            engine.setLoraScales(listOf(1f, 0.5f))
            assertEquals(0, engine.sessionTokenCount, "a changed scale")
        }
    }

    @Test
    fun sessionsRestoreOnlyWithTheSameActiveAdapters() = runTest {
        fun options(path: String, scale: Float) = LlamaEngineOptions(loraAdapters = listOf(LlamaLoraAdapter(path, scale)))
        val saved = openTestEngine(FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("ab")), options = options("/a/x.gguf", 1f)).use {
            it.generateText("hi", GenerationOptions.GREEDY)
            it.saveSession()
        }
        assertNotEquals(0L, SessionCodec.decode(saved).adapterDigest)
        // The fake's identity is the file name: the same adapter in another directory restores.
        openTestEngine(FakeLlamaBridge(), options = options("/elsewhere/x.gguf", 1f)).use { engine ->
            engine.restoreSession(saved)
            assertTrue(engine.sessionTokenCount > 0)
        }
        for (other in listOf(options("/a/x.gguf", 0f), options("/a/x.gguf", 0.5f), options("/a/y.gguf", 1f), LlamaEngineOptions())) {
            openTestEngine(FakeLlamaBridge(), options = other).use { engine ->
                val e = assertFailsWith<InvalidInputException> { engine.restoreSession(saved) }
                assertEquals("session was saved with different LoRA adapters or scales", e.message)
            }
        }
        // A session saved without active adapters restores on an engine whose adapters are all at scale 0.
        val plain = openTestEngine(FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("ab"))).use {
            it.generateText("hi", GenerationOptions.GREEDY)
            it.saveSession()
        }
        openTestEngine(FakeLlamaBridge(), options = options("/a/x.gguf", 0f)).use { it.restoreSession(plain) }
    }

    @Test
    fun theDigestCoversIdentitiesAndActiveScalesOnly() {
        val ids = longArrayOf(11L, 22L)
        assertEquals(0L, LoraDigest.of(ids, listOf(0f, -0f)))
        assertEquals(LoraDigest.of(ids, listOf(1f, 0f)), LoraDigest.of(ids, listOf(1f, -0f)))
        assertNotEquals(LoraDigest.of(ids, listOf(1f, 0f)), LoraDigest.of(ids, listOf(0f, 1f)))
        assertNotEquals(LoraDigest.of(ids, listOf(1f, 0f)), LoraDigest.of(ids, listOf(0.5f, 0f)))
        assertNotEquals(LoraDigest.of(ids, listOf(1f, 0f)), LoraDigest.of(longArrayOf(12L, 22L), listOf(1f, 0f)))
        assertEquals(listOf(1 to 2f), LoraDigest.active(listOf(0f, 2f)))
        assertFailsWith<IllegalArgumentException> { LoraDigest.of(ids, listOf(1f)) }
    }
}
