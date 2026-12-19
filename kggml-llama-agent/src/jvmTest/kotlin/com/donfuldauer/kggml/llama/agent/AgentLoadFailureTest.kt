package com.donfuldauer.kggml.llama.agent

import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.NativeFailureException
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertSame

/** [agentLoadFailure]: how [LlamaAgent.install] reports a library that cannot be loaded (no native library needed). */
class AgentLoadFailureTest {
    @Test
    fun typedFailuresPassThrough() {
        val mismatch = InvalidInputException("kggml-llama-agent does not match the loaded kggml-llama")
        assertSame(mismatch, agentLoadFailure(mismatch))
    }

    @Test
    fun aLinkErrorBecomesANativeFailureWithItsMessage() {
        val link = UnsatisfiedLinkError("no kggml_llama_agent_jni in java.library.path")
        val failure = assertIs<NativeFailureException>(agentLoadFailure(link))
        assertEquals("Failed to load the Kggml agent native library: no kggml_llama_agent_jni in java.library.path", failure.message)
        assertSame(link, failure.cause)
    }

    @Test
    fun aFailureWithoutAMessageIsNamedByItsClass() {
        val failure = agentLoadFailure(IllegalStateException())
        assertEquals("Failed to load the Kggml agent native library: IllegalStateException", failure.message)
    }
}
