package com.donfuldauer.kggml.diffusion

import kotlin.test.Test
import kotlin.test.assertEquals

class DiffusionAutoPolicyIosTest {
    @Test
    fun autoConsidersEveryAvailableBackendOnIos() {
        assertEquals(emptySet(), platformDiffusionAutoExcludedBackends())
    }
}
