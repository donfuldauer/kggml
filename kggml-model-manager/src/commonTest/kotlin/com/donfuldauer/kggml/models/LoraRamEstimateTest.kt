package com.donfuldauer.kggml.models

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/** [estimateLoraAdapterRam] (#296) on synthetic adapter headers. */
@OptIn(ExperimentalKggmlApi::class)
class LoraRamEstimateTest {
    private fun header(type: String?): GgufModelHeader {
        val builder = GgufBuilder().string("general.architecture", "llama")
        if (type != null) builder.string("general.type", type)
        return GgufModelHeader.parse(
            ByteArrayModelSource(
                builder
                    .string("adapter.type", "lora")
                    .f32("adapter.lora.alpha", 16f)
                    .tensor("blk.0.attn_q.weight.lora_a", listOf(4096, 16), GgmlType.F16)
                    .tensor("blk.0.attn_q.weight.lora_b", listOf(16, 4096), GgmlType.F16)
                    .build(),
            ),
        )
    }

    @Test
    fun anAdapterIsItsTensorBytesOnly() {
        val e = estimateLoraAdapterRam(header("adapter"))
        assertEquals(2L * 4096 * 16 * 2, e.weightsBytes)
        assertEquals(0L, e.kvCacheBytes)
        assertEquals(0L, e.computeBytes)
        assertEquals(0L, e.overheadBytes)
        assertEquals(e.weightsBytes, e.totalBytes)
    }

    @Test
    fun otherFilesAreRejected() {
        val model = assertFailsWith<ModelFormatException> { estimateLoraAdapterRam(header("model")) }
        assertTrue("'model'" in model.message.orEmpty(), model.message)
        val absent = assertFailsWith<ModelFormatException> { estimateLoraAdapterRam(header(null)) }
        assertTrue("absent" in absent.message.orEmpty(), absent.message)
    }
}
