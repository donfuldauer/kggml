package com.donfuldauer.kggml.llama.agent

import com.donfuldauer.kggml.llama.LlamaAgentBridge
import com.donfuldauer.kggml.llama.LlamaAgentFeed
import com.donfuldauer.kggml.llama.LlamaAgentHandle
import com.donfuldauer.kggml.llama.LlamaAgentRequest

/** [LlamaAgentBridge] over JNI (Android, JVM desktop). Texts cross as UTF-8 byte arrays, copied natively. */
internal object JniAgentBridge : LlamaAgentBridge {
    override fun version(): String = KggmlLlamaAgentJni.nativeVersion().orEmpty()

    override fun lastError(): String = KggmlLlamaAgentJni.nativeLastError().orEmpty()

    override fun templatesInit(model: Long, source: ByteArray?): LlamaAgentHandle =
        handle { KggmlLlamaAgentJni.nativeTemplatesInit(model, source, it) }

    override fun templatesFree(templates: Long): Unit = KggmlLlamaAgentJni.nativeTemplatesFree(templates)

    override fun sessionInit(templates: Long, request: LlamaAgentRequest): LlamaAgentHandle = handle {
        with(request) {
            KggmlLlamaAgentJni.nativeSessionInit(
                templates,
                roles,
                contents,
                reasonings,
                generation,
                enableThinking,
                variablesJson,
                toolsJson,
                it,
            )
        }
    }

    override fun sessionFree(session: Long): Unit = KggmlLlamaAgentJni.nativeSessionFree(session)

    override fun sessionPrompt(session: Long): ByteArray? = KggmlLlamaAgentJni.nativeSessionPrompt(session)

    override fun sessionFeed(session: Long, tokens: IntArray, count: Int, final: Boolean): LlamaAgentFeed {
        val deltas = arrayOfNulls<ByteArray>(2)
        val status = KggmlLlamaAgentJni.nativeSessionFeed(session, tokens, count, if (final) 1 else 0, deltas)
        return if (status != AGENT_STATUS_OK) LlamaAgentFeed(status) else LlamaAgentFeed(status, deltas[0], deltas[1])
    }

    override fun sessionMessage(session: Long, part: Int): ByteArray? = KggmlLlamaAgentJni.nativeSessionMessage(session, part)

    override fun sessionToolCallCount(session: Long): Int {
        val out = IntArray(1)
        return if (KggmlLlamaAgentJni.nativeSessionToolCallCount(session, out) == AGENT_STATUS_OK) out[0] else -1
    }

    override fun sessionJson(session: Long, what: Int): ByteArray? = KggmlLlamaAgentJni.nativeSessionJson(session, what)

    override fun testLiveObjects(): Long = KggmlLlamaAgentJni.nativeTestLiveObjects()

    /** Checks the loaded engine and returns this bridge (`kggml_llama_agent_check_engine`). */
    fun checked(): JniAgentBridge = apply { requireEngineMatch(KggmlLlamaAgentJni.nativeCheckEngine(), ::lastError) }

    private inline fun handle(call: (LongArray) -> Int): LlamaAgentHandle {
        val out = LongArray(1)
        val status = call(out)
        return LlamaAgentHandle(status, if (status == AGENT_STATUS_OK) out[0] else 0L)
    }
}
