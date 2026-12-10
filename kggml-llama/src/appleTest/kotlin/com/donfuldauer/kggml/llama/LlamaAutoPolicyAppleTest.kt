package com.donfuldauer.kggml.llama

import kotlin.test.Test
import kotlin.test.assertEquals

class LlamaAutoPolicyAppleTest {
    @Test
    fun autoUsesTheBestAvailableBackendOnApple() {
        assertEquals(LlamaAutoPolicy.BEST_AVAILABLE, platformLlamaAutoPolicy())
    }
}
