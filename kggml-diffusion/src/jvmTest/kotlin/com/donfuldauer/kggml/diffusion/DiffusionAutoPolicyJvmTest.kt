package com.donfuldauer.kggml.diffusion

import kotlin.test.Test
import kotlin.test.assertEquals

class DiffusionAutoPolicyJvmTest {
    @Test
    fun autoConsidersEveryAvailableBackendOnTheJvmDesktop() {
        assertEquals(emptySet(), platformDiffusionAutoExcludedBackends())
    }
}
