package com.donfuldauer.kggml.llama

import kotlin.test.Test
import kotlin.test.assertEquals

class LlamaAutoPolicyJvmTest {
    @Test
    fun autoUsesTheBestAvailableBackendOnTheJvmDesktop() {
        assertEquals(LlamaAutoPolicy.BEST_AVAILABLE, platformLlamaAutoPolicy())
    }
}
