package com.donfuldauer.kggml.models

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertTrue

class RamEstimateTest {
    private val mib = 1024L * 1024

    private fun llama(ctx: Int) = GgufModelHeader.parse(
        ByteArrayModelSource(
            GgufBuilder()
                .string("general.architecture", "llama")
                .u32("llama.context_length", ctx)
                .u32("llama.embedding_length", 4096)
                .u32("llama.block_count", 32)
                .u32("llama.attention.head_count", 32)
                .u32("llama.attention.head_count_kv", 8)
                .u32("llama.vocab_size", 128_256)
                .tensor("w", listOf(4096, 4096), GgmlType.Q4_K)
                .build(),
        ),
    )

    @Test
    fun llmKvCacheMatchesLlamaCppFormula() {
        val h = llama(131_072)
        // Default: context capped at 4096; F16 KV = 32 layers * 4096 * 8 kv heads * (128 + 128) * 2 bytes = 512 MiB.
        val e = estimateLlmPeakRam(h)
        assertEquals(512 * mib, e.kvCacheBytes)
        assertEquals(4096L * 4096 / 256 * 144, e.weightsBytes)
        val logits = 128_256L * 512 * 4
        val activations = 4096L * 512 * 4 * 8
        val scores = 32L * 512 * 4096 * 4
        assertEquals(logits + activations + scores, e.computeBytes)
        assertEquals(64 * mib, e.overheadBytes)
        assertEquals(e.weightsBytes + e.kvCacheBytes + e.computeBytes + e.overheadBytes, e.totalBytes)

        val fa = estimateLlmPeakRam(h, LlmRamEstimateOptions(contextLength = 2048, flashAttention = true, kvCacheElementBytes = 1.0))
        assertEquals(128 * mib, fa.kvCacheBytes)
        assertEquals(logits + activations, fa.computeBytes)

        val full = estimateLlmPeakRam(h, LlmRamEstimateOptions(contextLength = 0))
        assertEquals(512 * mib * 32, full.kvCacheBytes)
    }

    @Test
    fun smallContextCapsBatchAndModelDefault() {
        val h = llama(256)
        val e = estimateLlmPeakRam(h)
        assertEquals(32L * 256 * 8 * 256 * 2, e.kvCacheBytes, "model context below the cap is used as-is")
        assertEquals(128_256L * 256 * 4 + 4096L * 256 * 4 * 8 + 32L * 256 * 256 * 4, e.computeBytes, "batch capped at n_ctx")
    }

    @Test
    fun nonLlmGgufDegradesToWeightsAndOverhead() {
        val h = GgufModelHeader.parse(ByteArrayModelSource(GgufBuilder().tensor("w", listOf(64), GgmlType.F16).build()))
        val e = estimateLlmPeakRam(h)
        assertEquals(0L, e.kvCacheBytes)
        assertEquals(0L, e.computeBytes)
        assertEquals(128L + 64 * mib, e.totalBytes)
    }

    @Test
    fun enginesOfASharedModelCountItsWeightsOnce() {
        val header = llama(8192)
        val (large, small) = listOf(4096L, 1024L).map { estimateLlmPeakRam(header, LlmRamEstimateOptions(contextLength = it)) }
        assertEquals(large, sharedModelPeakRam(listOf(large)))
        assertEquals(
            PeakRamEstimate(
                weightsBytes = large.weightsBytes,
                kvCacheBytes = large.kvCacheBytes + 2 * small.kvCacheBytes,
                computeBytes = large.computeBytes + 2 * small.computeBytes,
                overheadBytes = large.overheadBytes,
            ),
            sharedModelPeakRam(listOf(large, small, small)),
        )
        assertFailsWith<IllegalArgumentException> { sharedModelPeakRam(emptyList()) }
        assertFailsWith<IllegalArgumentException> { sharedModelPeakRam(listOf(large, large.copy(weightsBytes = 1))) }
        assertFailsWith<ModelFormatException> { sharedModelPeakRam(List(2) { large.copy(kvCacheBytes = Long.MAX_VALUE) }) }
    }

    @Test
    fun whisperEstimate() {
        val h = WhisperModelHeader.parse(ByteArrayModelSource(tinyWhisperGgml()))
        val e = estimateWhisperPeakRam(h)
        val selfKv = 4L * 448 * 384 * 2
        val crossKv = 4L * 1500 * 384 * 2
        assertEquals((selfKv + crossKv) * 2, e.kvCacheBytes)
        assertEquals(1500L * 384 * 4 * 24 + 51865L * 448 * 4, e.computeBytes)
        assertEquals(h.tensorDataBytes, e.weightsBytes)
        assertTrue(e.totalBytes > 16 * mib)
    }

    @Test
    fun optionsValidate() {
        assertFailsWith<IllegalArgumentException> { LlmRamEstimateOptions(contextLength = -1) }
        assertFailsWith<IllegalArgumentException> { LlmRamEstimateOptions(batchSize = 0) }
        assertFailsWith<IllegalArgumentException> { LlmRamEstimateOptions(kvCacheElementBytes = Double.NaN) }
    }

    @Test
    fun zeroOrMissingTrainedContext() {
        val h = GgufModelHeader.parse(
            ByteArrayModelSource(
                GgufBuilder()
                    .string("general.architecture", "llama")
                    .u32("llama.embedding_length", 64)
                    .u32("llama.block_count", 2)
                    .u32("llama.attention.head_count", 4)
                    .u32("llama.vocab_size", 100)
                    .build(),
            ),
        )
        // contextLength = 0 means "the trained context", which is absent (0): no KV cache, no attention scores,
        // and the batch is not capped by a zero context.
        val full = estimateLlmPeakRam(h, LlmRamEstimateOptions(contextLength = 0, batchSize = 8))
        assertEquals(0L, full.kvCacheBytes)
        assertEquals(100L * 8 * 4 + 64L * 8 * 4 * 8, full.computeBytes)
        // The default falls back to the 4096-token cap: 2 layers * 4096 * 4 kv heads * (16 + 16) * 2 bytes.
        val default = estimateLlmPeakRam(h, LlmRamEstimateOptions(batchSize = 8))
        assertEquals(2L * 4096 * 4 * (16 + 16) * 2, default.kvCacheBytes)
        assertEquals(100L * 8 * 4 + 64L * 8 * 4 * 8 + 4L * 8 * 4096 * 4, default.computeBytes)
    }

    @Test
    fun maxOutputsSizesTheLogitsTerm() {
        // #395: LlamaContextConfig.maxOutputs (n_outputs_max) caps the logits rows; nothing else changes.
        fun header(architecture: String) = GgufModelHeader.parse(
            ByteArrayModelSource(
                GgufBuilder()
                    .string("general.architecture", architecture)
                    .u32("$architecture.embedding_length", 64)
                    .u32("$architecture.block_count", 2)
                    .u32("$architecture.attention.head_count", 4)
                    .u32("$architecture.vocab_size", 1000)
                    .build(),
            ),
        )
        val h = header("llama")
        val options = LlmRamEstimateOptions(contextLength = 0, batchSize = 64)
        val full = estimateLlmPeakRam(h, options)
        assertEquals(1000L * 64 * 4 + 64L * 64 * 4 * 8, full.computeBytes)
        val one = estimateLlmPeakRam(h, options.copy(maxOutputs = 1))
        assertEquals(1000L * 1 * 4 + 64L * 64 * 4 * 8, one.computeBytes)
        assertEquals(full.kvCacheBytes, one.kvCacheBytes)
        assertEquals(full.computeBytes - 1000L * 63 * 4, one.computeBytes)
        // A cap above the batch is the batch: llama.cpp never reserves more rows than n_batch.
        assertEquals(full, estimateLlmPeakRam(h, options.copy(maxOutputs = 4096)))
        // Encoder-decoder models keep a full batch of outputs in llama.cpp whatever the cap says.
        val t5 = header("t5")
        assertEquals(estimateLlmPeakRam(t5, options), estimateLlmPeakRam(t5, options.copy(maxOutputs = 1)))
        assertFailsWith<IllegalArgumentException> { LlmRamEstimateOptions(maxOutputs = 0) }
        assertNull(LlmRamEstimateOptions().maxOutputs)
    }

    @Test
    fun kvElementSizeMustBePositiveAndFinite() {
        for (bytes in listOf(0.0, -1.0, Double.POSITIVE_INFINITY)) {
            assertFailsWith<IllegalArgumentException>("$bytes") { LlmRamEstimateOptions(kvCacheElementBytes = bytes) }
        }
        assertEquals(0.5, LlmRamEstimateOptions(kvCacheElementBytes = 0.5).kvCacheElementBytes)
    }

    // Typed KV cache overload (#295). The module opts in to @ExperimentalKggmlApi module-wide (kggml.kmp.library).

    private fun model(keyLength: Int = 64, valueLength: Int = 64, ctx: Int = 4096) = GgufModelHeader.parse(
        ByteArrayModelSource(
            GgufBuilder()
                .string("general.architecture", "llama")
                .u32("llama.context_length", ctx)
                .u32("llama.embedding_length", 2048)
                .u32("llama.block_count", 16)
                .u32("llama.attention.head_count", 32)
                .u32("llama.attention.head_count_kv", 8)
                .u32("llama.attention.key_length", keyLength)
                .u32("llama.attention.value_length", valueLength)
                .u32("llama.vocab_size", 32_000)
                .tensor("w", listOf(2048, 2048), GgmlType.Q4_K)
                .build(),
        ),
    )

    private val f16KvBytes = 16L * 4096 * 8 * (64 + 64) * 2
    private val logitsAndActivations = 32_000L * 512 * 4 + 2048L * 512 * 4 * 8
    private val scores = 32L * 512 * 4096 * 4

    @Test
    fun f16CacheTypesMatchElementBytesOverload() {
        val optionSets = listOf(
            LlmRamEstimateOptions(),
            LlmRamEstimateOptions(contextLength = 2048, flashAttention = true),
            LlmRamEstimateOptions(contextLength = 0, batchSize = 64),
        )
        for (h in listOf(llama(131_072), llama(256), model())) {
            for (options in optionSets) {
                // kvCacheElementBytes is ignored by the typed overload.
                val typed = estimateLlmPeakRam(h, options.copy(kvCacheElementBytes = 1.0), keyCacheType = GgmlType.F16)
                assertEquals(estimateLlmPeakRam(h, options), typed, "$options")
            }
        }
        assertEquals(estimateLlmPeakRam(model()), estimateLlmPeakRam(model(), keyCacheType = GgmlType.F16, valueCacheType = GgmlType.F16))
        assertEquals(f16KvBytes, estimateLlmPeakRam(model(), keyCacheType = GgmlType.F16).kvCacheBytes)
    }

    @Test
    fun q8CacheIsBlockSized() {
        val e = estimateLlmPeakRam(model(), keyCacheType = GgmlType.Q8_0)
        // 34 bytes per 32-element block instead of 64 bytes of F16.
        assertEquals(f16KvBytes / 64 * 34, e.kvCacheBytes)
        assertEquals(16L * 4096 * 2 * (8 * 64 / 32 * 34), e.kvCacheBytes)
        assertEquals(logitsAndActivations, e.computeBytes, "a quantized V cache implies flash attention")
        assertEquals(model().tensorDataBytes, e.weightsBytes)
        assertEquals(64 * mib, e.overheadBytes)
    }

    @Test
    fun q4CacheIsBlockSized() {
        val e = estimateLlmPeakRam(model(), LlmRamEstimateOptions(contextLength = 1024), keyCacheType = GgmlType.Q4_0)
        assertEquals(16L * 1024 * 2 * (8 * 64 / 32 * 18), e.kvCacheBytes)
        assertEquals(32_000L * 512 * 4 + 2048L * 512 * 4 * 8, e.computeBytes)
    }

    @Test
    fun mixedCacheTypes() {
        val quantizedK = estimateLlmPeakRam(model(), keyCacheType = GgmlType.Q8_0, valueCacheType = GgmlType.F16)
        assertEquals(16L * 4096 * (8 * 64 / 32 * 34 + 8 * 64 * 2), quantizedK.kvCacheBytes)
        assertEquals(logitsAndActivations + scores, quantizedK.computeBytes, "an F16 V cache keeps the score buffer")
        val quantizedKFlash = estimateLlmPeakRam(
            model(),
            LlmRamEstimateOptions(flashAttention = true),
            keyCacheType = GgmlType.Q8_0,
            valueCacheType = GgmlType.F16,
        )
        assertEquals(logitsAndActivations, quantizedKFlash.computeBytes)

        val quantizedV = estimateLlmPeakRam(model(), keyCacheType = GgmlType.F16, valueCacheType = GgmlType.Q4_0)
        assertEquals(16L * 4096 * (8 * 64 * 2 + 8 * 64 / 32 * 18), quantizedV.kvCacheBytes)
        assertEquals(logitsAndActivations, quantizedV.computeBytes)

        val distinctHeads = estimateLlmPeakRam(model(keyLength = 192, valueLength = 128), keyCacheType = GgmlType.Q4_0)
        assertEquals(16L * 4096 * (8 * 192 / 32 * 18 + 8 * 128 / 32 * 18), distinctHeads.kvCacheBytes)
    }

    @Test
    fun unsupportedCacheTypesAreRejected() {
        for (type in listOf(GgmlType.F32, GgmlType.Q4_1, GgmlType.Q5_0, GgmlType.BF16, GgmlType.Q4_K)) {
            assertFailsWith<IllegalArgumentException>("K $type") { estimateLlmPeakRam(model(), keyCacheType = type) }
            assertFailsWith<IllegalArgumentException>("V $type") {
                estimateLlmPeakRam(model(), keyCacheType = GgmlType.F16, valueCacheType = type)
            }
        }
    }

    @Test
    fun indivisibleHeadSizesAreRejected() {
        val h = model(keyLength = 80, valueLength = 64)
        assertFailsWith<IllegalArgumentException> { estimateLlmPeakRam(h, keyCacheType = GgmlType.Q8_0) }
        assertFailsWith<IllegalArgumentException> {
            estimateLlmPeakRam(h, keyCacheType = GgmlType.Q4_0, valueCacheType = GgmlType.F16)
        }
        // F16 has no block constraint, and the value head size (64) divides into Q8_0 blocks.
        val e = estimateLlmPeakRam(h, keyCacheType = GgmlType.F16, valueCacheType = GgmlType.Q8_0)
        assertEquals(16L * 4096 * (8 * 80 * 2 + 8 * 64 / 32 * 34), e.kvCacheBytes)

        val v = model(keyLength = 64, valueLength = 80)
        assertFailsWith<IllegalArgumentException> {
            estimateLlmPeakRam(v, keyCacheType = GgmlType.Q8_0, valueCacheType = GgmlType.Q8_0)
        }
        // The default head size n_embd / n_head (here 40) is checked too.
        val derived = GgufModelHeader.parse(
            ByteArrayModelSource(
                GgufBuilder()
                    .string("general.architecture", "llama")
                    .u32("llama.embedding_length", 160)
                    .u32("llama.block_count", 2)
                    .u32("llama.attention.head_count", 4)
                    .build(),
            ),
        )
        assertFailsWith<IllegalArgumentException> { estimateLlmPeakRam(derived, keyCacheType = GgmlType.Q8_0) }
    }

    @Test
    fun unknownHeadSizeSkipsTheCheck() {
        val h = GgufModelHeader.parse(ByteArrayModelSource(GgufBuilder().tensor("w", listOf(64), GgmlType.F16).build()))
        val e = estimateLlmPeakRam(h, keyCacheType = GgmlType.Q4_0)
        assertEquals(0L, e.kvCacheBytes)
        assertEquals(0L, e.computeBytes)
    }

    @Test
    fun kvBytesThatDoNotFitALongAreAModelFormatError() {
        // 2^62 KV elements fit a Long; at 2 bytes each the KV cache does not (the Double product used to saturate).
        val h = GgufModelHeader.parse(
            ByteArrayModelSource(
                GgufBuilder()
                    .string("general.architecture", "llama")
                    .u32("llama.block_count", 1)
                    .u32("llama.attention.head_count_kv", 1)
                    .u64("llama.attention.key_length", 1L shl 31)
                    .u64("llama.attention.value_length", 1L shl 31)
                    .build(),
            ),
        )
        assertFailsWith<ModelFormatException> { estimateLlmPeakRam(h, LlmRamEstimateOptions(contextLength = 1L shl 30)) }
    }

    @Test
    fun typedOverflowIsAModelFormatError() {
        assertFailsWith<ModelFormatException> {
            estimateLlmPeakRam(model(), LlmRamEstimateOptions(contextLength = Long.MAX_VALUE / 2), keyCacheType = GgmlType.Q8_0)
        }
        val huge = GgufModelHeader.parse(
            ByteArrayModelSource(
                GgufBuilder()
                    .string("general.architecture", "llama")
                    .u32("llama.block_count", 1)
                    .u64("llama.attention.head_count_kv", Long.MAX_VALUE / 32)
                    .u32("llama.attention.key_length", 64)
                    .u32("llama.attention.value_length", 64)
                    .build(),
            ),
        )
        assertFailsWith<ModelFormatException> { estimateLlmPeakRam(huge, keyCacheType = GgmlType.Q4_0) }
    }

    @Test
    fun aNegativeHeadCountIsRejectedEvenWhenNoScoresAreCounted() {
        val corrupt = GgufModelHeader.parse(
            ByteArrayModelSource(
                GgufBuilder()
                    .string("general.architecture", "llama")
                    .u32("llama.block_count", 16)
                    .i32("llama.attention.head_count", -1)
                    .u32("llama.attention.head_count_kv", 8)
                    .u32("llama.attention.key_length", 64)
                    .u32("llama.attention.value_length", 64)
                    .build(),
            ),
        )
        assertFailsWith<ModelFormatException> { estimateLlmPeakRam(corrupt) }
        assertFailsWith<ModelFormatException> { estimateLlmPeakRam(corrupt, LlmRamEstimateOptions(flashAttention = true)) }
        assertFailsWith<ModelFormatException> { estimateLlmPeakRam(corrupt, keyCacheType = GgmlType.Q8_0) }
        assertFailsWith<ModelFormatException> { estimateLlmPeakRam(corrupt, keyCacheType = GgmlType.F16) }
    }
}
