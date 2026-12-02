package com.donfuldauer.kggml.models

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/** One regression test per untrusted-input defect fixed in issue #151. */
class HeaderRobustnessRegressionTest {
    private fun whisper(hparams: List<Int>): ByteArray {
        val w = LeWriter().i32(0x67676d6c)
        hparams.forEach { w.i32(it) }
        w.i32(1).i32(1).zeros(4)
        w.i32(0)
        return w.toByteArray()
    }

    /** `general.alignment` above `Int.MAX_VALUE` used to be truncated to its low 32 bits (`2^32 + 32` became 32). */
    @Test
    fun alignmentAboveIntRangeIsRejectedNotTruncated() {
        val bytes = GgufBuilder().u64("general.alignment", (1L shl 32) + 32).build()
        val e = assertFailsWith<ModelFormatException> { GgufModelHeader.parse(ByteArrayModelSource(bytes)) }
        assertTrue("out of range" in e.message!!, e.message)
        assertFailsWith<ModelFormatException> {
            GgufModelHeader.parse(ByteArrayModelSource(GgufBuilder().u64("general.alignment", -1L).build()))
        }
        assertEquals(64, GgufModelHeader.parse(ByteArrayModelSource(GgufBuilder().u32("general.alignment", 64).build())).alignment)
    }

    /**
     * GGUF tensors whose sizes each fit a Long but whose sum does not used to parse, after which `parameterCount` /
     * `tensorDataBytes` threw. The parser now rejects them, so a parsed header's properties never throw. (Whisper
     * files hold their tensor data inline, so their totals cannot exceed the file size.)
     */
    @Test
    fun tensorTotalsThatOverflowAreRejectedAtParse() {
        val half = 1L shl 31
        val bytes = GgufBuilder()
            .tensor("a", listOf(half, half), GgmlType.I8)
            .tensor("b", listOf(half, half), GgmlType.I8)
            .build()
        val e = assertFailsWith<ModelFormatException> { GgufModelHeader.parse(ByteArrayModelSource(bytes)) }
        assertTrue("overflow" in e.message!!, e.message)
    }

    /**
     * With a source of unknown size (a stream prefix), a corrupt 64 MiB string length used to allocate the whole
     * 64 MiB before the first read failed. The reader now grows the field with the data actually read.
     */
    @Test
    fun unknownSizeStreamDoesNotAllocateTheClaimedLength() {
        val w = LeWriter().bytes("GGUF".encodeToByteArray()).i32(3).i64(0).i64(1)
        w.i64(64L * 1024 * 1024).bytes("abc".encodeToByteArray())
        val bytes = w.toByteArray()
        LittleEndianReader.largestAllocation = 0
        assertFailsWith<ModelFormatException> { GgufModelHeader.parse(UnknownSizeSource(bytes)) }
        assertTrue(LittleEndianReader.largestAllocation <= 64 * 1024, "allocated ${LittleEndianReader.largestAllocation}")

        // A long field that is present is still read completely across several read-ahead buffers.
        val long = "x".repeat(200_000)
        val ok = GgufBuilder().string("general.name", long).build()
        assertEquals(long, GgufModelHeader.parse(UnknownSizeSource(ok)).name)
    }

    /** Hyper-parameters at the parser limit (2^24) used to overflow the Whisper estimate into a wrong value. */
    @Test
    fun whisperEstimateOverflowIsReportedNotWrapped() {
        val max = 1 shl 24
        val header = WhisperModelHeader.parse(
            ByteArrayModelSource(whisper(listOf(max, max, max, 6, 4, max, max, 6, max, 80, 0))),
        )
        assertFailsWith<ModelFormatException> { estimateWhisperPeakRam(header) }
        assertFailsWith<ModelFormatException> { ModelHeaderInfo.Whisper(header).estimatedPeakRam }
    }

    /** A trained context of `2^62 + 1` with `contextLength = 0` used to wrap `n_ctx * 4` to 4 silently. */
    @Test
    fun llmEstimateOverflowIsReportedNotWrapped() {
        val huge = GgufBuilder()
            .string("general.architecture", "llama")
            .u64("llama.context_length", (1L shl 62) + 1)
            .u32("llama.attention.head_count", 4)
            .build()
        val header = GgufModelHeader.parse(ByteArrayModelSource(huge))
        assertFailsWith<ModelFormatException> { estimateLlmPeakRam(header, LlmRamEstimateOptions(contextLength = 0)) }

        // head_count_kv * (key_length + value_length) = 2^32 * 2^32 used to wrap to 0, hiding the KV cache.
        val wide = GgufBuilder()
            .string("general.architecture", "llama")
            .u32("llama.block_count", 1)
            .u32("llama.attention.head_count", 1)
            .u64("llama.attention.head_count_kv", 1L shl 32)
            .u64("llama.attention.key_length", 1L shl 31)
            .u64("llama.attention.value_length", 1L shl 31)
            .build()
        assertFailsWith<ModelFormatException> { estimateLlmPeakRam(GgufModelHeader.parse(ByteArrayModelSource(wide))) }
    }
}
