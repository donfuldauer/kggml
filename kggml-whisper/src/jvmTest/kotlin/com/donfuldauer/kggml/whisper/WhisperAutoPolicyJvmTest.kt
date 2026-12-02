package com.donfuldauer.kggml.whisper

import kotlin.test.Test
import kotlin.test.assertEquals

class WhisperAutoPolicyJvmTest {
    @Test
    fun autoUsesTheBestAvailableBackendOnTheJvmDesktop() {
        assertEquals(WhisperAutoPolicy.BEST_AVAILABLE, platformWhisperAutoPolicy())
    }
}
