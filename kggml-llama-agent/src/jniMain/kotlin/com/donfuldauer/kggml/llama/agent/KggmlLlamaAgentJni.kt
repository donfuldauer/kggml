package com.donfuldauer.kggml.llama.agent

/**
 * JNI entry points of `libkggml_llama_agent_jni` (native/jni/kggml_llama_agent_jni.cpp in `kggml-llama`), the bridge to
 * the agent add-on's C ABI (`kggml_llama_agent.h`). Status codes are `kggml_status`; failure details come from
 * [nativeLastError]. Model handles are `kggml-llama`'s. Every array is copied natively; nothing is pinned.
 */
internal object KggmlLlamaAgentJni {
    @JvmStatic external fun nativeVersion(): String?

    @JvmStatic external fun nativeCheckEngine(): Int

    @JvmStatic external fun nativeLastError(): String?

    /** `kggml_llama_agent_templates_init`: [sourceUtf8] `null` = the model's own template. */
    @JvmStatic external fun nativeTemplatesInit(model: Long, sourceUtf8: ByteArray?, outHandle: LongArray): Int

    @JvmStatic external fun nativeTemplatesFree(handle: Long)

    /**
     * `kggml_llama_agent_session_init`: message i is `roles[i]`, [contents]`[i]` (UTF-8) and [reasonings]`[i]` (UTF-8,
     * `null` for none); [toolsJson] the tools object (#408) or `null`.
     */
    @JvmStatic external fun nativeSessionInit(
        templates: Long,
        roles: IntArray,
        contents: Array<ByteArray>,
        reasonings: Array<ByteArray?>,
        generation: Int,
        enableThinking: Int,
        variablesJson: ByteArray?,
        toolsJson: ByteArray?,
        outHandle: LongArray,
    ): Int

    @JvmStatic external fun nativeSessionFree(handle: Long)

    /** The rendered prompt (UTF-8), or `null` on failure. */
    @JvmStatic external fun nativeSessionPrompt(handle: Long): ByteArray?

    /**
     * `kggml_llama_agent_session_feed` with the first [count] [tokens], then the deltas into [outDeltas] (reasoning,
     * content; `null` when empty).
     */
    @JvmStatic external fun nativeSessionFeed(handle: Long, tokens: IntArray, count: Int, isFinal: Int, outDeltas: Array<ByteArray?>): Int

    /** One part of the parsed message (UTF-8), or `null` on failure. */
    @JvmStatic external fun nativeSessionMessage(handle: Long, part: Int): ByteArray?

    /** `kggml_llama_agent_session_tool_call_count` (#408) into [outCount]`[0]`. */
    @JvmStatic external fun nativeSessionToolCallCount(handle: Long, outCount: IntArray): Int

    /** `kggml_llama_agent_session_json` (#408): the document [what] (UTF-8), or `null` on failure. */
    @JvmStatic external fun nativeSessionJson(handle: Long, what: Int): ByteArray?

    /** Test hook: live templates / sessions of the add-on, or -1 for a library built without test hooks. */
    @JvmStatic external fun nativeTestLiveObjects(): Long
}
