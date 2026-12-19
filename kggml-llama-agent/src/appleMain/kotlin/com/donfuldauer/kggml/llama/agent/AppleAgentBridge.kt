package com.donfuldauer.kggml.llama.agent

import cnames.structs.kggml_llama_agent_session
import cnames.structs.kggml_llama_agent_templates
import cnames.structs.kggml_llama_model
import com.donfuldauer.kggml.llama.LlamaAddons
import com.donfuldauer.kggml.llama.LlamaAgentBridge
import com.donfuldauer.kggml.llama.LlamaAgentFeed
import com.donfuldauer.kggml.llama.LlamaAgentHandle
import com.donfuldauer.kggml.llama.LlamaAgentRequest
import com.donfuldauer.kggml.llama.agent.cinterop.kggml_llama_agent_check_engine
import com.donfuldauer.kggml.llama.agent.cinterop.kggml_llama_agent_last_error
import com.donfuldauer.kggml.llama.agent.cinterop.kggml_llama_agent_session_delta
import com.donfuldauer.kggml.llama.agent.cinterop.kggml_llama_agent_session_feed
import com.donfuldauer.kggml.llama.agent.cinterop.kggml_llama_agent_session_free
import com.donfuldauer.kggml.llama.agent.cinterop.kggml_llama_agent_session_init
import com.donfuldauer.kggml.llama.agent.cinterop.kggml_llama_agent_session_json
import com.donfuldauer.kggml.llama.agent.cinterop.kggml_llama_agent_session_message
import com.donfuldauer.kggml.llama.agent.cinterop.kggml_llama_agent_session_prompt
import com.donfuldauer.kggml.llama.agent.cinterop.kggml_llama_agent_session_tool_call_count
import com.donfuldauer.kggml.llama.agent.cinterop.kggml_llama_agent_templates_free
import com.donfuldauer.kggml.llama.agent.cinterop.kggml_llama_agent_templates_init
import com.donfuldauer.kggml.llama.agent.cinterop.kggml_llama_agent_version
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_chat_message
import kotlinx.cinterop.ByteVar
import kotlinx.cinterop.CPointer
import kotlinx.cinterop.CPointerVar
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.IntVar
import kotlinx.cinterop.MemScope
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.alloc
import kotlinx.cinterop.allocArray
import kotlinx.cinterop.allocArrayOf
import kotlinx.cinterop.convert
import kotlinx.cinterop.get
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.ptr
import kotlinx.cinterop.toCPointer
import kotlinx.cinterop.toKString
import kotlinx.cinterop.toLong
import kotlinx.cinterop.usePinned
import kotlinx.cinterop.value
import platform.posix.size_tVar

/**
 * [LlamaAgentBridge] calling the `kggml_llama_agent.h` C ABI directly through Kotlin/Native cinterop. The add-on's
 * archive is linked statically with the app (nothing to load at run time). Token arrays are pinned for the feed call
 * only; texts are copied into native memory for the call (the add-on keeps its own copies).
 */
@OptIn(ExperimentalForeignApi::class)
internal object AppleAgentBridge : LlamaAgentBridge {
    override fun version(): String = kggml_llama_agent_version()?.toKString().orEmpty()

    override fun lastError(): String = kggml_llama_agent_last_error()?.toKString().orEmpty()

    override fun templatesInit(model: Long, source: ByteArray?): LlamaAgentHandle = memScoped {
        val out = alloc<CPointerVar<kggml_llama_agent_templates>>()
        val status = kggml_llama_agent_templates_init(
            modelPtr(model),
            source?.let { bytes(it) },
            (source?.size ?: 0).convert(),
            out.ptr,
        ).toInt()
        LlamaAgentHandle(status, if (status == AGENT_STATUS_OK) out.value.toLong() else 0L)
    }

    override fun templatesFree(templates: Long): Unit = kggml_llama_agent_templates_free(templatesPtr(templates))

    override fun sessionInit(templates: Long, request: LlamaAgentRequest): LlamaAgentHandle = memScoped {
        val count = request.roles.size
        if (request.contents.size != count || request.reasonings.size != count) {
            return@memScoped LlamaAgentHandle(INVALID_ARGUMENT)
        }
        val messages = if (count == 0) null else allocArray<kggml_llama_chat_message>(count)
        for (i in 0 until count) {
            val m = messages!![i]
            val content = request.contents[i]
            m.role = request.roles[i]
            m.content = bytes(content) // the length passed stays content.size
            m.content_len = content.size.convert()
            val reasoning = request.reasonings[i]
            m.reasoning = reasoning?.let { bytes(it) } // NULL: no reasoning
            m.reasoning_len = (reasoning?.size ?: 0).convert()
        }
        val variables = request.variablesJson
        val tools = request.toolsJson
        val out = alloc<CPointerVar<kggml_llama_agent_session>>()
        val promptLength = alloc<size_tVar>()
        val status = kggml_llama_agent_session_init(
            templatesPtr(templates),
            messages,
            count,
            request.generation,
            request.enableThinking,
            variables?.let { bytes(it) },
            (variables?.size ?: 0).convert(),
            tools?.let { bytes(it) },
            (tools?.size ?: 0).convert(),
            out.ptr,
            promptLength.ptr,
        ).toInt()
        LlamaAgentHandle(status, if (status == AGENT_STATUS_OK) out.value.toLong() else 0L)
    }

    override fun sessionFree(session: Long): Unit = kggml_llama_agent_session_free(sessionPtr(session))

    override fun sessionPrompt(session: Long): ByteArray? = readBytes { buffer, capacity, length ->
        kggml_llama_agent_session_prompt(sessionPtr(session), buffer, capacity.convert(), length).toInt()
    }

    override fun sessionFeed(session: Long, tokens: IntArray, count: Int, final: Boolean): LlamaAgentFeed = memScoped {
        if (count < 0 || count > tokens.size) return@memScoped LlamaAgentFeed(INVALID_ARGUMENT)
        val reasoningLength = alloc<size_tVar>()
        val contentLength = alloc<size_tVar>()
        val finalFlag = if (final) 1 else 0
        // Pinned for the call only: usePinned does not block the GC on Kotlin/Native. No tokens: no address to pin.
        val status = if (count == 0) {
            kggml_llama_agent_session_feed(sessionPtr(session), null, 0, finalFlag, reasoningLength.ptr, contentLength.ptr)
        } else {
            tokens.usePinned {
                kggml_llama_agent_session_feed(
                    sessionPtr(session),
                    it.addressOf(0),
                    count,
                    finalFlag,
                    reasoningLength.ptr,
                    contentLength.ptr,
                )
            }
        }.toInt()
        if (status != AGENT_STATUS_OK) return@memScoped LlamaAgentFeed(status)
        // A part with a delta whose read fails (null) is a native failure; a part without one reads as null.
        val reasoning = if (reasoningLength.value == 0uL) EMPTY else delta(session, LlamaAgentBridge.PART_REASONING)
        val content = if (contentLength.value == 0uL) EMPTY else delta(session, LlamaAgentBridge.PART_CONTENT)
        if (reasoning == null || content == null) {
            LlamaAgentFeed(NATIVE_FAILURE)
        } else {
            LlamaAgentFeed(status, reasoning.takeIf { it.isNotEmpty() }, content.takeIf { it.isNotEmpty() })
        }
    }

    override fun sessionMessage(session: Long, part: Int): ByteArray? = readBytes { buffer, capacity, length ->
        kggml_llama_agent_session_message(sessionPtr(session), part, buffer, capacity.convert(), length).toInt()
    }

    override fun sessionToolCallCount(session: Long): Int = memScoped {
        val count = alloc<IntVar>()
        val status = kggml_llama_agent_session_tool_call_count(sessionPtr(session), count.ptr).toInt()
        if (status == AGENT_STATUS_OK) count.value else -1
    }

    override fun sessionJson(session: Long, what: Int): ByteArray? = readBytes { buffer, capacity, length ->
        kggml_llama_agent_session_json(sessionPtr(session), what, buffer, capacity.convert(), length).toInt()
    }

    /** Checks the linked engine (`kggml_llama_agent_check_engine`) and returns this bridge. */
    fun checked(): AppleAgentBridge = apply { requireEngineMatch(kggml_llama_agent_check_engine().toInt(), ::lastError) }

    private fun delta(session: Long, part: Int): ByteArray? = readBytes { buffer, capacity, length ->
        kggml_llama_agent_session_delta(sessionPtr(session), part, buffer, capacity.convert(), length).toInt()
    }

    /**
     * The BUFFER_TOO_SMALL protocol: asks for the length with no buffer, then copies into one of that size (+ NUL).
     * `null` on failure (the add-on's last error says why).
     */
    private inline fun readBytes(call: (CPointer<ByteVar>?, Int, CPointer<size_tVar>) -> Int): ByteArray? = memScoped {
        val length = alloc<size_tVar>()
        val probe = call(null, 0, length.ptr)
        if (probe != AGENT_STATUS_OK && probe != BUFFER_TOO_SMALL) return@memScoped null
        if (length.value == 0uL) return@memScoped ByteArray(0)
        if (length.value > Int.MAX_VALUE.toULong() - 1u) return@memScoped null
        val capacity = length.value.toInt() + 1 // room for the NUL the C ABI writes
        val buffer = ByteArray(capacity)
        val status = buffer.usePinned { call(it.addressOf(0), capacity, length.ptr) }
        if (status != AGENT_STATUS_OK) null else buffer.copyOf(length.value.toInt().coerceAtMost(capacity))
    }

    /** [data] in native memory for the current scope; an empty array still gets a valid (one byte) address. */
    private fun MemScope.bytes(data: ByteArray): CPointer<ByteVar> =
        allocArrayOf(if (data.isEmpty()) ByteArray(1) else data)

    private fun modelPtr(handle: Long): CPointer<kggml_llama_model>? = handle.toCPointer()

    private fun templatesPtr(handle: Long): CPointer<kggml_llama_agent_templates>? = handle.toCPointer()

    private fun sessionPtr(handle: Long): CPointer<kggml_llama_agent_session>? = handle.toCPointer()

    /** `KGGML_STATUS_INVALID_ARGUMENT`. */
    private const val INVALID_ARGUMENT = 2

    /** `KGGML_STATUS_NATIVE_FAILURE`. */
    private const val NATIVE_FAILURE = 6

    /** `KGGML_STATUS_BUFFER_TOO_SMALL`. */
    private const val BUFFER_TOO_SMALL = 101

    /** The delta of a part that has none ([sessionFeed]). */
    private val EMPTY = ByteArray(0)
}

/** The archive is linked statically: nothing to load, only the engine check (after the engine's bridge exists). */
internal actual fun createPlatformAgentBridge(): LlamaAgentBridge {
    LlamaAddons.loadEngine()
    return AppleAgentBridge.checked()
}
