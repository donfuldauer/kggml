package com.donfuldauer.kggml.diffusion

import kotlin.test.Test
import kotlin.test.assertEquals

class DiffusionAutoPolicyAppleTest {
    @Test
    fun autoConsidersEveryAvailableBackendOnApple() {
        assertEquals(emptySet(), platformDiffusionAutoExcludedBackends())
    }
}
