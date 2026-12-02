package com.donfuldauer.kggml.models

import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertTrue
import kotlin.test.fail
import kotlin.time.Duration
import kotlin.time.Duration.Companion.seconds
import kotlin.time.TimeSource

/**
 * Property-style robustness suite for the model header parsers (issue #151): model files are untrusted input.
 *
 * Small valid GGUF (v1 and v3) and whisper.cpp `ggml` headers are mutated deterministically (seeded [Random]): bit
 * flips, truncation at every offset, counts / lengths / type ids overwritten with boundary values at every offset,
 * random byte overwrites and spliced segments. Every mutant is parsed from a known-size and from an unknown-size source.
 * The contract checked for each one:
 * - the parse returns a header or throws [ModelFormatException], never another exception type;
 * - a returned header's derived properties never throw, and its RAM estimate either succeeds with non-negative parts
 *   or throws [ModelFormatException];
 * - the parse makes at most a bounded number of source reads, never allocates a field larger than the input plus the
 *   reader's read-ahead buffer, and stays within a small time budget.
 */
class HeaderRobustnessTest {
    private val boundaryValues32 = listOf(0, 1, 2, 13, 9, -1, Int.MAX_VALUE, Int.MIN_VALUE, 0x7FFF_FFFE, 1 shl 24)
    private val boundaryValues64 = listOf(0L, 1L, 9L, Int.MAX_VALUE.toLong(), 0xFFFF_FFFFL, Long.MAX_VALUE, -1L, Long.MIN_VALUE, 1L shl 31)

    /** A small whisper.cpp file (2 x 3 mel filters) so truncation at every offset stays cheap. */
    private fun smallWhisper(): ByteArray {
        val w = LeWriter().i32(0x67676d6c)
        listOf(51865, 1500, 384, 6, 4, 448, 384, 6, 4, 80, 1).forEach { w.i32(it) }
        w.i32(2).i32(3).zeros(2 * 3 * 4)
        w.i32(3)
        listOf("a", "bc", "def").forEach {
            val b = it.encodeToByteArray()
            w.i32(b.size).bytes(b)
        }
        for ((name, dims, type) in listOf(
            Triple("encoder.conv1.weight", listOf(3, 8), GgmlType.F16),
            Triple("decoder.token_embedding.weight", listOf(32, 2), GgmlType.Q8_0),
            Triple("decoder.ln.bias", listOf(16), GgmlType.F32),
        )) {
            val nameBytes = name.encodeToByteArray()
            w.i32(dims.size).i32(nameBytes.size).i32(type.id)
            dims.forEach { w.i32(it) }
            w.bytes(nameBytes)
            w.zeros(type.byteSize(dims.fold(1L) { a, b -> a * b }).toInt())
        }
        return w.toByteArray()
    }

    /** A GGUF file with every value type, a retained and a skipped array, and two tensors. */
    private fun richGguf(version: Int): ByteArray = GgufBuilder(version)
        .string("general.architecture", "llama")
        .u32("general.alignment", 32)
        .u32("llama.context_length", 64)
        .u32("llama.embedding_length", 64)
        .u32("llama.block_count", 2)
        .u32("llama.attention.head_count", 4)
        .u64("llama.vocab_size", 8)
        .f32("f", 0.5f)
        .bool("b", true)
        .misc("m")
        .intArray("llama.attention.head_count_kv", listOf(2, 2))
        .stringArray("tokenizer.ggml.tokens", List(4) { "t$it" })
        .tensor("token_embd.weight", listOf(64, 8), GgmlType.F16)
        .tensor("blk.0.attn_q.weight", listOf(256, 2), GgmlType.Q4_K)
        .build()

    private class Seed(val name: String, val bytes: ByteArray, val parse: (ModelByteSource) -> Any)

    private val seeds = listOf(
        Seed("gguf-v3", tinyLlamaGguf(version = 3)) { GgufModelHeader.parse(it) },
        Seed("gguf-v1", tinyLlamaGguf(version = 1)) { GgufModelHeader.parse(it) },
        Seed("gguf-rich-v3", richGguf(3)) { GgufModelHeader.parse(it) },
        Seed("gguf-rich-v2", richGguf(2)) { GgufModelHeader.parse(it) },
        Seed("whisper", smallWhisper()) { WhisperModelHeader.parse(it) },
        Seed("whisper-prefix", smallWhisper()) { WhisperModelHeader.parse(it, scanTensors = false) },
        Seed("inspect-gguf", richGguf(3)) { ModelInspector.inspect(it) },
        Seed("inspect-whisper", smallWhisper()) { ModelInspector.inspect(it) },
    )

    /** Counts reads and remembers the largest buffer request, wrapping a known- or unknown-size source. */
    private class CountingSource(private val bytes: ByteArray, private val knownSize: Boolean) : ModelByteSource {
        private val inner = ByteArrayModelSource(bytes)
        var reads = 0
        override val size: Long get() = if (knownSize) bytes.size.toLong() else -1L
        override fun read(position: Long, buffer: ByteArray, offset: Int, length: Int): Int {
            reads++
            return inner.read(position, buffer, offset, length)
        }
        override fun close() = Unit
    }

    private var slowest = Duration.ZERO
    private var checked = 0

    private fun check(seed: Seed, mutant: ByteArray, what: String, sources: List<Boolean> = listOf(true, false)) {
        for (known in sources) {
            val source = CountingSource(mutant, known)
            LittleEndianReader.largestAllocation = 0
            val mark = TimeSource.Monotonic.markNow()
            val result = try {
                seed.parse(source)
            } catch (_: ModelFormatException) {
                null
            } catch (t: Throwable) {
                fail("${seed.name} [$what, knownSize=$known]: ${t::class.simpleName}: ${t.message}")
            }
            val elapsed = mark.elapsedNow()
            if (elapsed > slowest) slowest = elapsed
            assertTrue(elapsed < PARSE_BUDGET, "${seed.name} [$what, knownSize=$known] took $elapsed")
            // One read per field at most; every field consumes at least one byte, so a bounded number of fields.
            assertTrue(
                source.reads <= mutant.size + 8,
                "${seed.name} [$what, knownSize=$known]: ${source.reads} reads for ${mutant.size} bytes",
            )
            assertTrue(
                LittleEndianReader.largestAllocation <= mutant.size + READ_AHEAD,
                "${seed.name} [$what, knownSize=$known]: allocated a ${LittleEndianReader.largestAllocation}-byte field " +
                    "for ${mutant.size} input bytes",
            )
            if (result != null) checkDerived(result, "${seed.name} [$what, knownSize=$known]")
            checked++
        }
    }

    private fun checkDerived(result: Any, what: String) {
        try {
            when (result) {
                is GgufModelHeader -> touch(result)
                is WhisperModelHeader -> touch(result)
                is ModelHeaderInfo -> {
                    when (result) {
                        is ModelHeaderInfo.Gguf -> touch(result.header)
                        is ModelHeaderInfo.Whisper -> touch(result.header)
                    }
                    result.format
                    result.parameterCount
                    result.quantization
                    result.contextLength
                }
            }
        } catch (t: Throwable) {
            fail("$what: derived property threw ${t::class.simpleName}: ${t.message}")
        }
        val estimate = try {
            when (result) {
                is GgufModelHeader -> estimateLlmPeakRam(result)
                is WhisperModelHeader -> estimateWhisperPeakRam(result)
                is ModelHeaderInfo -> result.estimatedPeakRam
                else -> null
            }
        } catch (_: ModelFormatException) {
            null
        } catch (t: Throwable) {
            fail("$what: RAM estimate threw ${t::class.simpleName}: ${t.message}")
        }
        if (estimate != null) {
            val parts = listOf(estimate.weightsBytes, estimate.kvCacheBytes, estimate.computeBytes, estimate.overheadBytes)
            assertTrue(parts.all { it >= 0 }, "$what: negative RAM estimate $estimate")
        }
    }

    private fun touch(h: GgufModelHeader) {
        h.architecture
        h.name
        h.fileTypeId
        h.parameterCount
        h.tensorDataBytes
        h.dominantTensorType
        h.quantization
        h.contextLength
        h.blockCount
        h.embeddingLength
        h.headCount
        h.headCountKv
        h.keyLength
        h.valueLength
        h.vocabularySize
        h.tensors.forEach {
            it.type
            it.elementCount
            it.byteSize
        }
        assertTrue(h.dataOffset >= 0 && h.dataOffset % h.alignment == 0L)
    }

    private fun touch(h: WhisperModelHeader) {
        h.modelType
        h.isMultilingual
        h.quantization
        h.parameterCount
        h.tensorDataBytes
        h.tensors.forEach {
            it.type
            it.elementCount
            it.byteSize
        }
    }

    @Test
    fun seedsParse() {
        for (seed in seeds) {
            val result = seed.parse(ByteArrayModelSource(seed.bytes))
            checkDerived(result, seed.name)
        }
    }

    @Test
    fun truncationAtEveryOffset() {
        for (seed in seeds) {
            for (cut in 0 until seed.bytes.size) check(seed, seed.bytes.copyOf(cut), "truncated at $cut")
        }
    }

    /** Known-size sources only: the unknown-size reader paths are covered by the truncation and random mutations. */
    @Test
    fun boundaryValuesAtEveryOffset() {
        for (seed in seeds.filter { it.name in setOf("gguf-v3", "gguf-v1", "whisper") }) {
            for (offset in 0 until seed.bytes.size) {
                for (v in boundaryValues32) {
                    if (offset + 4 <= seed.bytes.size) {
                        check(seed, seed.bytes.copyOf().also { it.putI32(offset, v) }, "i32 $v at $offset", KNOWN_SIZE)
                    }
                }
                for (v in boundaryValues64) {
                    if (offset + 8 <= seed.bytes.size) {
                        check(seed, seed.bytes.copyOf().also { it.putI64(offset, v) }, "i64 $v at $offset", KNOWN_SIZE)
                    }
                }
            }
        }
    }

    @Test
    fun randomMutations() {
        val random = Random(SEED)
        for (seed in seeds) {
            repeat(MUTATIONS) { i ->
                val (mutant, what) = mutate(seed.bytes, random)
                check(seed, mutant, "mutation #$i: $what")
            }
        }
        println("HeaderRobustnessTest: $checked parses, slowest $slowest")
    }

    private fun mutate(original: ByteArray, random: Random): Pair<ByteArray, String> {
        val b = original.copyOf()
        val steps = 1 + random.nextInt(4)
        val log = ArrayList<String>()
        var out = b
        repeat(steps) {
            if (out.isEmpty()) return@repeat
            val at = random.nextInt(out.size)
            when (random.nextInt(6)) {
                0 -> {
                    val bit = random.nextInt(8)
                    out[at] = (out[at].toInt() xor (1 shl bit)).toByte()
                    log += "flip $at.$bit"
                }
                1 -> {
                    out[at] = random.nextInt(256).toByte()
                    log += "byte $at"
                }
                2 -> if (at + 4 <= out.size) {
                    val v = boundaryValues32[random.nextInt(boundaryValues32.size)]
                    out.putI32(at, v)
                    log += "i32 $v at $at"
                }
                3 -> if (at + 8 <= out.size) {
                    val v = boundaryValues64[random.nextInt(boundaryValues64.size)]
                    out.putI64(at, v)
                    log += "i64 $v at $at"
                }
                4 -> {
                    out = out.copyOf(at)
                    log += "truncate $at"
                }
                else -> {
                    // Splice: duplicate or drop a segment (shifts every later field).
                    val len = 1 + random.nextInt(minOf(16, out.size - at))
                    out = if (random.nextBoolean()) {
                        out.copyOfRange(0, at + len) + out.copyOfRange(at, out.size)
                    } else {
                        out.copyOfRange(0, at) + out.copyOfRange(at + len, out.size)
                    }
                    log += "splice $at+$len"
                }
            }
        }
        return out to log.joinToString()
    }

    private fun ByteArray.putI32(at: Int, v: Int) {
        for (i in 0 until 4) this[at + i] = (v shr (8 * i)).toByte()
    }

    private fun ByteArray.putI64(at: Int, v: Long) {
        for (i in 0 until 8) this[at + i] = (v shr (8 * i)).toByte()
    }

    private companion object {
        const val SEED = 151
        const val MUTATIONS = 2_000
        const val READ_AHEAD = 64 * 1024
        val PARSE_BUDGET = 2.seconds
        val KNOWN_SIZE = listOf(true)
    }
}
