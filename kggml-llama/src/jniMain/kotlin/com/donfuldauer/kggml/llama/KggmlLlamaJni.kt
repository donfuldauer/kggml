package com.donfuldauer.kggml.llama

/**
 * `external` declarations implemented by `kggml-llama/native/jni/kggml_llama_jni.cpp`
 * (`Java_com_donfuldauer_kggml_llama_KggmlLlamaJni_*`).
 *
 * Members are deliberately public inside this internal object: Kotlin mangles the JVM names of `internal`
 * members, which would break the JNI symbol names. Text crosses as UTF-8 `ByteArray`s.
 */
internal object KggmlLlamaJni {
    const val VERSION_MODULE: Int = 0
    const val VERSION_UPSTREAM: Int = 1
    const val VERSION_UPSTREAM_COMMIT: Int = 2
    const val VERSION_SYSTEM_INFO: Int = 3

    /** backend, gpu_layers, gpu_device, use_mmap, use_mlock. */
    const val MODEL_PARAM_COUNT: Int = 5

    /** n_vocab, n_ctx_train, n_embd, n_layer, has_encoder, has_decoder, backend, uses_gpu, bos, eos, n_pos_max. */
    const val MODEL_INFO_INT_COUNT: Int = 11

    /** size_bytes, n_params. */
    const val MODEL_INFO_LONG_COUNT: Int = 2

    /**
     * n_ctx, n_batch, n_ubatch, n_seq_max, n_threads, n_threads_batch, flash_attn, embeddings, pooling, type_k, type_v,
     * n_outputs_max.
     */
    const val CONTEXT_PARAM_COUNT: Int = 12

    /** Index of type_k in the context parameters (type_v follows). */
    const val CONTEXT_PARAM_TYPE_K: Int = 9
    const val CONTEXT_PARAM_TYPE_V: Int = 10

    /** Index of n_outputs_max in the context parameters. */
    const val CONTEXT_PARAM_N_OUTPUTS_MAX: Int = 11

    /** top_k, repeat_last_n, seed, dry_allowed_length, dry_penalty_last_n, mirostat, n_top_logprobs, grammar_lazy. */
    const val SAMPLER_INT_COUNT: Int = 8

    /**
     * temperature, top_p, min_p, repeat_penalty, frequency_penalty, presence_penalty, dry_multiplier, dry_base,
     * xtc_probability, xtc_threshold, typical_p, top_n_sigma, dynatemp_range, dynatemp_exponent, mirostat_tau,
     * mirostat_eta.
     */
    const val SAMPLER_FLOAT_COUNT: Int = 16

    @JvmStatic external fun nativeVersionString(which: Int): String?

    @JvmStatic external fun nativeStatusName(status: Int): String?

    @JvmStatic external fun nativeLastError(): String?

    @JvmStatic external fun nativeModelLoad(pathUtf8: ByteArray, ints: IntArray, outHandle: LongArray): Int

    @JvmStatic external fun nativeModelLoadFromFd(fd: Int, offset: Long, length: Long, ints: IntArray, outHandle: LongArray): Int

    @JvmStatic external fun nativeModelLoadFromBytes(bytes: ByteArray, ints: IntArray, outHandle: LongArray): Int

    @JvmStatic external fun nativeModelFree(handle: Long)

    @JvmStatic external fun nativeModelInfo(handle: Long, outInts: IntArray, outLongs: LongArray): Int

    /** `outHandle[0]` receives the adapter (#296). */
    @JvmStatic external fun nativeLoraLoad(model: Long, pathUtf8: ByteArray, outHandle: LongArray): Int

    @JvmStatic external fun nativeLoraFree(handle: Long)

    /** `outLongs` = identity, size_bytes; `outFloats` = alpha. */
    @JvmStatic external fun nativeLoraInfo(handle: Long, outLongs: LongArray, outFloats: FloatArray): Int

    /** [loras] and [scales] have the same size; empty arrays clear the context's adapters. */
    @JvmStatic external fun nativeContextSetLoras(context: Long, loras: LongArray, scales: FloatArray): Int

    /** `outHandle[0]` = the speculative object (#299), `0` on failure. */
    @JvmStatic external fun nativeSpeculativeCreate(target: Long, draft: Long, nDraftMax: Int, pMin: Float, outHandle: LongArray): Int

    @JvmStatic external fun nativeSpeculativeFree(handle: Long)

    /** `tokens[0, count)` are copied before the draft decodes them. */
    @JvmStatic external fun nativeSpeculativeSync(spec: Long, tokens: IntArray, count: Int): Int

    /** [outTokens]'s size is the capacity; [outCounts] = count, drafted. */
    @JvmStatic external fun nativeSpeculativeStep(
        spec: Long,
        sampler: Long,
        pending: Int,
        nPast: Int,
        nMaxOut: Int,
        outTokens: IntArray,
        outCounts: IntArray,
    ): Int

    @JvmStatic external fun nativeModelDesc(handle: Long, out: Array<ByteArray?>): Int

    @JvmStatic external fun nativeTokenIsEog(model: Long, token: Int): Int

    @JvmStatic external fun nativeTokenize(model: Long, text: ByteArray, addSpecial: Int, parseSpecial: Int, out: Array<IntArray?>): Int

    @JvmStatic external fun nativeModelIsReranker(model: Long): Int

    /** The classifier labels as UTF-8 bytes, `null` if they cannot be read. */
    @JvmStatic external fun nativeClassifierLabels(model: Long): Array<ByteArray>?

    @JvmStatic external fun nativeRerankTokenize(model: Long, query: ByteArray, document: ByteArray, out: Array<IntArray?>): Int

    @JvmStatic external fun nativeTokenToPiece(model: Long, token: Int, special: Int, out: Array<ByteArray?>): Int

    @JvmStatic external fun nativeContextCreate(model: Long, ints: IntArray, outHandle: LongArray): Int

    @JvmStatic external fun nativeContextFree(handle: Long)

    @JvmStatic external fun nativeContextNCtx(handle: Long, out: IntArray): Int

    @JvmStatic external fun nativeRequestAbort(handle: Long)

    @JvmStatic external fun nativeClearAbort(handle: Long)

    @JvmStatic external fun nativeAbortRequested(handle: Long): Int

    @JvmStatic external fun nativeDecode(
        handle: Long,
        tokens: IntArray,
        offset: Int,
        count: Int,
        pos0: Int,
        seqId: Int,
        logitsLast: Int,
    ): Int

    @JvmStatic external fun nativeDecodeBatch(handle: Long, tokens: IntArray, seqIds: IntArray, outputs: IntArray): Int

    @JvmStatic external fun nativeMemorySeqCp(handle: Long, seqSrc: Int, seqDst: Int): Int

    @JvmStatic external fun nativeMemorySeqRm(handle: Long, seqId: Int, p0: Int, p1: Int): Int

    @JvmStatic external fun nativeMemoryClear(handle: Long): Int

    @JvmStatic external fun nativeScore(
        handle: Long,
        tokens: IntArray,
        seqId: Int,
        firstScored: Int,
        topK: Int,
        queries: IntArray,
        queriesPerRow: Int,
        outTokenLogProbabilities: FloatArray,
        outTopTokens: IntArray,
        outTopLogProbabilities: FloatArray,
        outQueryLogProbabilities: FloatArray,
    ): Int

    @JvmStatic external fun nativeMemorySeqPosMax(handle: Long, seqId: Int, out: IntArray): Int

    @JvmStatic external fun nativeContextCanShift(handle: Long, out: IntArray): Int

    @JvmStatic external fun nativeMemorySeqShift(handle: Long, seqId: Int, nKeep: Int, nDiscard: Int): Int

    @JvmStatic external fun nativeEmbedBatch(handle: Long, tokens: IntArray, sequenceLengths: IntArray): Int

    @JvmStatic external fun nativeGetEmbeddings(handle: Long, seqId: Int, normalize: Int, out: Array<FloatArray?>): Int

    @JvmStatic external fun nativeStateSave(handle: Long, seqId: Int, out: Array<ByteArray?>): Int

    @JvmStatic external fun nativeStateLoad(handle: Long, seqId: Int, data: ByteArray): Int

    @JvmStatic external fun nativeSamplerCreate(
        model: Long,
        ints: IntArray,
        floats: FloatArray,
        grammarUtf8: ByteArray?,
        rootUtf8: ByteArray?,
        biasTokens: IntArray,
        biasValues: FloatArray,
        breakersUtf8: Array<ByteArray>?,
        triggerPatternsUtf8: Array<ByteArray>,
        triggerTokens: IntArray,
        grammarPrefill: IntArray,
        outHandle: LongArray,
    ): Int

    @JvmStatic external fun nativeSamplerFree(handle: Long)

    @JvmStatic external fun nativeSamplerSample(sampler: Long, context: Long, idx: Int, out: IntArray): Int

    @JvmStatic external fun nativeSamplerAccept(sampler: Long, token: Int, applyGrammar: Int): Int

    @JvmStatic external fun nativeSamplerAcceptTokens(sampler: Long, tokens: IntArray, offset: Int, count: Int, applyGrammar: Int): Int

    @JvmStatic external fun nativeSamplerLogprobs(
        sampler: Long,
        record: Int,
        outLogprob: FloatArray,
        outTokens: IntArray,
        outLogprobs: FloatArray,
        outCount: IntArray,
    ): Int

    @JvmStatic external fun nativeSamplerReset(sampler: Long): Int

    /** `out[0]` receives the model's `tokenizer.chat_template` as UTF-8, `outPresent[0]` whether the GGUF has one. */
    @JvmStatic external fun nativeModelChatTemplate(model: Long, out: Array<ByteArray?>, outPresent: IntArray): Int

    /** [sourceUtf8] is copied (`GetByteArrayRegion`) and passed with its exact length; `null` = the model's template. */
    @JvmStatic external fun nativeChatTemplateInit(
        model: Long,
        sourceUtf8: ByteArray?,
        kind: Int,
        outHandle: LongArray,
    ): Int

    @JvmStatic external fun nativeChatTemplateFree(handle: Long)

    @JvmStatic external fun nativeChatTemplateIsJinja(handle: Long, out: IntArray): Int

    /**
     * Renders [contents] and [reasonings] (one UTF-8 `byte[]` per message, a `null` reasoning for none; copied with
     * `GetByteArrayRegion`, never pinned) with the roles in [roles]; `out[0]` receives the rendered prompt as UTF-8.
     * [addGenerationPrompt] is a `KGGML_LLAMA_CHAT_GENERATION_*` value.
     */
    @JvmStatic external fun nativeChatTemplateApply(
        handle: Long,
        roles: IntArray,
        contents: Array<ByteArray>,
        reasonings: Array<ByteArray?>,
        addGenerationPrompt: Int,
        enableThinking: Int,
        variablesUtf8: ByteArray?,
        out: Array<ByteArray?>,
    ): Int

    /** Names of llama.cpp's builtin chat templates, or `null` on failure. */
    @JvmStatic external fun nativeChatBuiltinTemplates(): Array<String>?

    /** `true` only in builds with `KGGML_LLAMA_TEST_HOOKS` (never in release libraries). */
    @JvmStatic external fun nativeTestHooksAvailable(): Boolean

    /**
     * Test hook: live native models / contexts / samplers / chat templates in this process, or -1
     * when unavailable.
     */
    @JvmStatic external fun nativeTestLiveObjects(): Long

    /** Test hook: abort-callback polls on the context since it was created, or -1 when unavailable. */
    @JvmStatic external fun nativeTestAbortPollCount(handle: Long): Long

    /** Test hook: the context requests abort on itself after [n] further polls (-1 disarms). */
    @JvmStatic external fun nativeTestAbortAfterPolls(handle: Long, n: Int): Int

    /** Test hook: the context reports that it cannot shift (#290); BACKEND_UNAVAILABLE without test hooks. */
    @JvmStatic external fun nativeTestForceNoShift(handle: Long): Int
}
