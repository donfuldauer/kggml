package com.donfuldauer.kggml.llama

import kotlin.test.Test
import kotlin.test.assertEquals

class LlamaAutoPolicyIosTest {
    @Test
    fun autoUsesTheBestAvailableBackendOnIos() {
        assertEquals(LlamaAutoPolicy.BEST_AVAILABLE, platformLlamaAutoPolicy())
    }
}
