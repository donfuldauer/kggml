package com.donfuldauer.kggml.llama.agent

import com.donfuldauer.kggml.core.InvalidInputException
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

/** [requireEngineMatch]: the add-on's version check against the loaded engine (no native library needed). */
class RequireEngineMatchTest {
    @Test
    fun okPassesWithoutReadingTheError() {
        requireEngineMatch(AGENT_STATUS_OK) { error("the last error is read only on a mismatch") }
    }

    @Test
    fun aMismatchCarriesTheAddOnsMessage() {
        val failure = assertFailsWith<InvalidInputException> { requireEngineMatch(2) { "kggml-llama 1.0 != 1.1" } }
        assertEquals("kggml-llama 1.0 != 1.1", failure.message)
    }

    @Test
    fun aMismatchWithoutAMessageNamesTheModules() {
        val failure = assertFailsWith<InvalidInputException> { requireEngineMatch(2) { "" } }
        assertEquals("kggml-llama-agent does not match the loaded kggml-llama", failure.message)
    }
}
