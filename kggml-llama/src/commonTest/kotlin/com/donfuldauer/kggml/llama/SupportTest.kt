package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.OutOfMemoryException
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class Utf8StreamDecoderTest {
    @Test
    fun holdsBackIncompleteSequencesUntilComplete() {
        val bytes = "aé€🙂".encodeToByteArray()
        val d = Utf8StreamDecoder()
        val out = bytes.map { d.decode(byteArrayOf(it)) }
        assertEquals(listOf("a", "", "é", "", "", "€", "", "", "", "🙂"), out)
        assertEquals(0, d.pendingBytes)
    }

    @Test
    fun malformedInputIsReplacedNotHeldForever() {
        val d = Utf8StreamDecoder()
        assertEquals("\uFFFD", d.decode(byteArrayOf(0xFF.toByte())))
        assertEquals("", d.decode(byteArrayOf(0xE2.toByte(), 0x82.toByte())))
        assertEquals(2, d.pendingBytes)
        assertEquals("\uFFFD", d.flush())
        assertEquals(0, d.pendingBytes)
        assertTrue(d.decode(byteArrayOf(0x80.toByte(), 0x80.toByte(), 0x80.toByte(), 0x80.toByte())).isNotEmpty())
    }
}

class SessionCodecTest {
    private val fp = SessionCodec.Fingerprint(288, 32, 1)
    private val q8q4 = SessionCodec.CacheTypes(8, 2)

    @Test
    fun roundTrips() {
        val encoded = SessionCodec.encode(fp, q8q4, intArrayOf(1, 70000, -5), byteArrayOf(9, 8, 7))
        val decoded = SessionCodec.decode(encoded)
        assertEquals(fp, decoded.fingerprint)
        assertEquals(q8q4, decoded.cacheTypes)
        assertEquals("K cache q8_0 / V cache q4_0", decoded.cacheTypes.describe())
        assertEquals("f16 / ggml type 3", SessionCodec.CacheTypes(1, 3).toString())
        assertContentEquals(intArrayOf(1, 70000, -5), decoded.tokens)
        assertContentEquals(byteArrayOf(9, 8, 7), decoded.nativeState)
        assertEquals('K'.code.toByte(), encoded[0])
        assertEquals(SessionCodec.VERSION.toByte(), encoded[4])
        assertEquals(0L, decoded.adapterDigest, "no adapter")
        assertEquals(0xCBF43926.toInt(), SessionCodec.crc32("123456789".encodeToByteArray()), "standard CRC-32 check value")
    }

    @Test
    fun rejectsCorruptContainers() {
        val good = SessionCodec.encode(fp, SessionCodec.CacheTypes.F16, intArrayOf(1, 2), byteArrayOf(5))
        val badMagic = good.copyOf().also { it[0] = 'X'.code.toByte() }
        val badVersion = good.copyOf().also { it[4] = 9 }
        val truncated = good.copyOf(good.size - 1)
        val damaged = good.copyOf().also { it[it.size - 1] = 6 }
        val hugeCount = good.copyOf().also {
            it[36] = 0x7F
            it[39] = 0x7F
        }
        // A header cut inside the cache types (still as long as a whole version 1 container), and one cut inside the
        // adapter digest (as long as a whole version 2 container).
        val shortV2 = good.copyOf(24 + 8)
        val shortV3 = good.copyOf(32 + 8)
        for (bad in listOf(byteArrayOf(), badMagic, badVersion, truncated, damaged, hugeCount, good + 0, shortV2, shortV3)) {
            assertFailsWith<InvalidInputException> { SessionCodec.decode(bad) }
        }
    }

    @Test
    fun adapterDigestRoundTrips() {
        val digest = LoraDigest.of(longArrayOf(0x0123456789ABCDEFL, -2L), listOf(1f, -0.5f))
        val decoded = SessionCodec.decode(SessionCodec.encode(fp, q8q4, intArrayOf(7), byteArrayOf(1), digest))
        assertEquals(digest, decoded.adapterDigest)
        assertContentEquals(intArrayOf(7), decoded.tokens)
    }

    @Test
    fun versionTwoContainersDecodeWithoutAdapters() {
        // magic "KGLS" | u32 2 | fingerprint | type_k | type_v | n_tokens 1 | tokens | native size 1 | crc32 | native
        val native = byteArrayOf(5)
        val ints = intArrayOf(2, 288, 32, 1, 8, 2, 1, 42, 1, SessionCodec.crc32(native))
        val v2 = byteArrayOf('K'.code.toByte(), 'G'.code.toByte(), 'L'.code.toByte(), 'S'.code.toByte()) +
            ints.flatMap { v -> (0 until 4).map { (v ushr (8 * it)).toByte() } }.toByteArray() + native
        val decoded = SessionCodec.decode(v2)
        assertEquals(fp, decoded.fingerprint)
        assertEquals(q8q4, decoded.cacheTypes)
        assertEquals(0L, decoded.adapterDigest)
        assertContentEquals(intArrayOf(42), decoded.tokens)
    }

    @Test
    fun versionOneContainersDecodeAsF16() {
        // magic "KGLS" | u32 1 | fingerprint | n_tokens 2 | tokens | native size 1 | crc32 | native
        val native = byteArrayOf(5)
        val ints = intArrayOf(1, 288, 32, 1, 2, 1, 2, 1, SessionCodec.crc32(native))
        val v1 = byteArrayOf('K'.code.toByte(), 'G'.code.toByte(), 'L'.code.toByte(), 'S'.code.toByte()) +
            ints.flatMap { v -> (0 until 4).map { (v ushr (8 * it)).toByte() } }.toByteArray() + native
        val decoded = SessionCodec.decode(v1)
        assertEquals(fp, decoded.fingerprint)
        assertEquals(SessionCodec.CacheTypes.F16, decoded.cacheTypes)
        assertEquals(0L, decoded.adapterDigest)
        assertContentEquals(intArrayOf(1, 2), decoded.tokens)
        assertContentEquals(native, decoded.nativeState)
        assertFailsWith<InvalidInputException> { SessionCodec.decode(v1.copyOf().also { it[it.size - 1] = 6 }) }
    }

    @Test
    fun aSessionTooLargeForAByteArrayIsAnOutOfMemoryException() {
        assertEquals(48 + 4 * 2 + 3, SessionCodec.encodedSize(tokenCount = 2, nativeSize = 3))
        // Sizes only: nothing near 2 GiB is allocated.
        assertFailsWith<OutOfMemoryException> { SessionCodec.encodedSize(tokenCount = 0, nativeSize = Int.MAX_VALUE - 55) }
        assertFailsWith<OutOfMemoryException> { SessionCodec.encodedSize(tokenCount = Int.MAX_VALUE / 4, nativeSize = 0) }
    }
}

class OptionsTest {
    @Test
    fun generationOptionsValidate() {
        GenerationOptions(maxTokens = GenerationOptions.UNLIMITED, seed = 0, temperature = -1f)
        assertTrue(GenerationOptions.GREEDY.isGreedy)
        for (bad in listOf<() -> Unit>(
            { GenerationOptions(maxTokens = 0) },
            { GenerationOptions(seed = -1) },
            { GenerationOptions(seed = 0xFFFFFFFFL) },
            { GenerationOptions(temperature = Float.NaN) },
            { GenerationOptions(repeatPenalty = 0f) },
            { GenerationOptions(repeatLastN = -1) },
            { GenerationOptions(stopSequences = listOf("")) },
            { GenerationOptions(topP = -0.1f) },
            { GenerationOptions(minP = 1.5f) },
            { GenerationOptions(temperature = Float.POSITIVE_INFINITY) },
            { GenerationOptions(temperature = Float.NEGATIVE_INFINITY) },
            { GenerationOptions(topP = Float.POSITIVE_INFINITY) },
            { GenerationOptions(minP = Float.NEGATIVE_INFINITY) },
            { GenerationOptions(repeatPenalty = Float.POSITIVE_INFINITY) },
        )) {
            assertFailsWith<IllegalArgumentException> { bad() }
        }
    }

    @Test
    fun contextConfigAndEngineOptionsValidate() {
        assertEquals(4096, LlamaContextConfig.DEFAULT.contextLength)
        LlamaContextConfig(contextLength = LlamaContextConfig.MODEL_CONTEXT_LENGTH)
        assertFailsWith<IllegalArgumentException> { LlamaContextConfig(contextLength = -1) }
        assertFailsWith<IllegalArgumentException> { LlamaContextConfig(batchSize = 0) }
        assertFailsWith<IllegalArgumentException> { LlamaContextConfig(microBatchSize = -1) }
        assertFailsWith<IllegalArgumentException> { LlamaContextConfig(embeddingContextLength = 0) }
        assertFailsWith<IllegalArgumentException> { LlamaContextConfig(maxOutputs = 0) }
        assertEquals(null, LlamaContextConfig.DEFAULT.maxOutputs)
        assertEquals(1, LlamaContextConfig(maxOutputs = 1).maxOutputs)
        assertFailsWith<IllegalArgumentException> { LlamaEngineOptions(gpuDevice = -1) }
        assertEquals(listOf(-1, 0, 1, 2, 3), LlamaPooling.entries.map { it.nativeValue })
    }

    @Test
    fun bridgeHolderWrapsLoadFailures() {
        val holder = LlamaBridgeHolder { throw UnsupportedOperationException("no lib") }
        val e = assertFailsWith<com.donfuldauer.kggml.core.NativeFailureException> { holder.get() }
        assertTrue(e.message!!.startsWith("Failed to load the Kggml llama native library"))
    }
}
