package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.ModelSource
/**
 * [NativeLlamaBridge] over the `kggml_llama_jni` JNI library (Android + JVM Desktop).
 *
 * Token arrays are passed by reference, never copied on the Kotlin side. Decodes read a native copy of the tokens, so no
 * JNI critical region is held while llama.cpp runs (AGENTS.md rule 4, #218). Every native access is released on every
 * path. The multimodal methods are the multimodal add-on's ([LlamaMultimodalBridge], #450).
 *
 * @param loadLibraries loads `kggml_llama_jni` and its dependencies; invoked once, before any native call.
 */
internal class JniLlamaBridge(loadLibraries: () -> Unit) : NativeLlamaBridge {
    init {
        loadLibraries()
    }

    override fun moduleVersion(): String = version(KggmlLlamaJni.VERSION_MODULE)

    override fun upstreamVersion(): String = version(KggmlLlamaJni.VERSION_UPSTREAM)

    override fun upstreamCommit(): String = version(KggmlLlamaJni.VERSION_UPSTREAM_COMMIT)

    override fun systemInfo(): String = version(KggmlLlamaJni.VERSION_SYSTEM_INFO)

    override fun statusName(status: Int): String = KggmlLlamaJni.nativeStatusName(status) ?: "KGGML_STATUS_$status"

    override fun lastError(): String = KggmlLlamaJni.nativeLastError().orEmpty()

    override fun modelLoad(source: ModelSource, params: RawModelParams): RawHandleResult {
        val ints = IntArray(KggmlLlamaJni.MODEL_PARAM_COUNT)
        ints[0] = params.backend
        ints[1] = params.gpuLayers
        ints[2] = params.gpuDevice
        ints[3] = params.useMmap.toInt()
        ints[4] = params.useMlock.toInt()
        return handleResult {
            when (source) {
                is ModelSource.Path -> KggmlLlamaJni.nativeModelLoad(source.path.encodeToByteArray(), ints, it)
                is ModelSource.FileDescriptor ->
                    KggmlLlamaJni.nativeModelLoadFromFd(source.fd, source.offset, source.length, ints, it)
                is ModelSource.Bytes -> KggmlLlamaJni.nativeModelLoadFromBytes(source.bytes, ints, it)
            }
        }
    }

    override fun modelFree(model: Long) = KggmlLlamaJni.nativeModelFree(model)

    override fun loraLoad(model: Long, path: String): RawHandleResult =
        handleResult { KggmlLlamaJni.nativeLoraLoad(model, path.encodeToByteArray(), it) }

    override fun loraFree(lora: Long) = KggmlLlamaJni.nativeLoraFree(lora)

    override fun loraInfo(lora: Long): RawLoraInfo {
        val longs = LongArray(2)
        val floats = FloatArray(1)
        val status = KggmlLlamaJni.nativeLoraInfo(lora, longs, floats)
        return if (status == LlamaStatus.OK) RawLoraInfo(status, longs[0], longs[1], floats[0]) else RawLoraInfo(status)
    }

    override fun contextSetLoras(context: Long, loras: LongArray, scales: FloatArray): Int =
        KggmlLlamaJni.nativeContextSetLoras(context, loras, scales)

    override fun speculativeCreate(target: Long, draft: Long, maxDraft: Int, minProbability: Float): RawHandleResult =
        handleResult { KggmlLlamaJni.nativeSpeculativeCreate(target, draft, maxDraft, minProbability, it) }

    override fun speculativeFree(spec: Long) = KggmlLlamaJni.nativeSpeculativeFree(spec)

    override fun speculativeSync(spec: Long, tokens: IntArray, count: Int): Int = KggmlLlamaJni.nativeSpeculativeSync(spec, tokens, count)

    override fun speculativeStep(spec: Long, sampler: Long, request: RawStepRequest, out: IntArray): RawStepResult {
        val counts = IntArray(2)
        val status = KggmlLlamaJni.nativeSpeculativeStep(spec, sampler, request.pending, request.nPast, request.maxOut, out, counts)
        return RawStepResult(status, counts[0], counts[1])
    }

    override fun modelInfo(model: Long): RawModelInfo {
        val ints = IntArray(KggmlLlamaJni.MODEL_INFO_INT_COUNT)
        val longs = LongArray(KggmlLlamaJni.MODEL_INFO_LONG_COUNT)
        val status = KggmlLlamaJni.nativeModelInfo(model, ints, longs)
        if (status != LlamaStatus.OK) return RawModelInfo(status)
        return RawModelInfo(
            status = status,
            vocabularySize = ints[0],
            trainContextLength = ints[1],
            embeddingSize = ints[2],
            layerCount = ints[3],
            hasEncoder = ints[4] != 0,
            hasDecoder = ints[5] != 0,
            backend = ints[6],
            usesGpu = ints[7] != 0,
            bos = ints[8],
            eos = ints[9],
            maxPositions = ints[10],
            sizeBytes = longs[0],
            parameterCount = longs[1],
        )
    }

    override fun modelDescription(model: Long): String {
        val out = arrayOfNulls<ByteArray>(1)
        val status = KggmlLlamaJni.nativeModelDesc(model, out)
        return if (status == LlamaStatus.OK) out[0]?.decodeToString().orEmpty() else ""
    }

    override fun tokenIsEog(model: Long, token: Int): Boolean = KggmlLlamaJni.nativeTokenIsEog(model, token) != 0

    override fun tokenize(model: Long, utf8: ByteArray, addSpecial: Boolean, parseSpecial: Boolean): RawTokensResult {
        val out = arrayOfNulls<IntArray>(1)
        val status = KggmlLlamaJni.nativeTokenize(model, utf8, addSpecial.toInt(), parseSpecial.toInt(), out)
        return RawTokensResult(status, if (status == LlamaStatus.OK) out[0] ?: IntArray(0) else IntArray(0))
    }

    override fun classifier(model: Long): RawClassifier = RawClassifier(
        reranker = KggmlLlamaJni.nativeModelIsReranker(model) != 0,
        labels = KggmlLlamaJni.nativeClassifierLabels(model)?.map { it.decodeToString() }.orEmpty(),
    )

    override fun rerankTokenize(model: Long, query: ByteArray, document: ByteArray): RawTokensResult {
        val out = arrayOfNulls<IntArray>(1)
        val status = KggmlLlamaJni.nativeRerankTokenize(model, query, document, out)
        return RawTokensResult(status, if (status == LlamaStatus.OK) out[0] ?: IntArray(0) else IntArray(0))
    }

    override fun tokenToPiece(model: Long, token: Int, special: Boolean): RawBytesResult {
        val out = arrayOfNulls<ByteArray>(1)
        val status = KggmlLlamaJni.nativeTokenToPiece(model, token, special.toInt(), out)
        return RawBytesResult(status, if (status == LlamaStatus.OK) out[0] ?: ByteArray(0) else ByteArray(0))
    }

    override fun contextCreate(model: Long, params: RawContextParams): RawHandleResult {
        val ints = IntArray(KggmlLlamaJni.CONTEXT_PARAM_COUNT)
        ints[0] = params.contextLength
        ints[1] = params.batchSize
        ints[2] = params.microBatchSize
        ints[3] = params.maxSequences
        ints[4] = params.threads
        ints[5] = params.batchThreads
        ints[6] = params.flashAttention
        ints[7] = params.embeddings.toInt()
        ints[8] = params.pooling
        ints[KggmlLlamaJni.CONTEXT_PARAM_TYPE_K] = params.keyCacheType
        ints[KggmlLlamaJni.CONTEXT_PARAM_TYPE_V] = params.valueCacheType
        ints[KggmlLlamaJni.CONTEXT_PARAM_N_OUTPUTS_MAX] = params.maxOutputs
        return handleResult { KggmlLlamaJni.nativeContextCreate(model, ints, it) }
    }

    override fun contextFree(context: Long) = KggmlLlamaJni.nativeContextFree(context)

    override fun contextSize(context: Long): RawIntResult = intResult { KggmlLlamaJni.nativeContextNCtx(context, it) }

    override fun requestAbort(context: Long) = KggmlLlamaJni.nativeRequestAbort(context)

    override fun clearAbort(context: Long) = KggmlLlamaJni.nativeClearAbort(context)

    override fun abortRequested(context: Long): Boolean = KggmlLlamaJni.nativeAbortRequested(context) != 0

    override fun decode(context: Long, tokens: IntArray, offset: Int, count: Int, pos0: Int, seqId: Int, logitsLast: Boolean): Int =
        KggmlLlamaJni.nativeDecode(context, tokens, offset, count, pos0, seqId, logitsLast.toInt())

    override fun decodeBatch(context: Long, batch: RawSequenceBatch): Int =
        KggmlLlamaJni.nativeDecodeBatch(context, batch.tokens, batch.sequences, batch.outputs)

    override fun memorySeqCopy(context: Long, from: Int, to: Int): Int = KggmlLlamaJni.nativeMemorySeqCp(context, from, to)

    override fun score(context: Long, request: RawScoreRequest): RawScoreResult = with(request) {
        val out = RawScoreResult.allocate(rows, topK, queriesPerRow)
        val status = KggmlLlamaJni.nativeScore(
            context, tokens, seqId, firstScored, topK, queries, queriesPerRow,
            out.tokenLogProbabilities, out.topTokens, out.topLogProbabilities, out.queryLogProbabilities,
        )
        if (status == LlamaStatus.OK) out else RawScoreResult(status)
    }

    override fun memorySeqRemove(context: Long, seqId: Int, p0: Int, p1: Int): Int = KggmlLlamaJni.nativeMemorySeqRm(context, seqId, p0, p1)

    override fun memoryClear(context: Long): Int = KggmlLlamaJni.nativeMemoryClear(context)

    override fun memorySeqPosMax(context: Long, seqId: Int): RawIntResult =
        intResult { KggmlLlamaJni.nativeMemorySeqPosMax(context, seqId, it) }

    override fun contextCanShift(context: Long): RawIntResult = intResult { KggmlLlamaJni.nativeContextCanShift(context, it) }

    override fun memorySeqShift(context: Long, seqId: Int, nKeep: Int, nDiscard: Int): Int =
        KggmlLlamaJni.nativeMemorySeqShift(context, seqId, nKeep, nDiscard)

    override fun embedBatch(context: Long, tokens: IntArray, sequenceLengths: IntArray): Int =
        KggmlLlamaJni.nativeEmbedBatch(context, tokens, sequenceLengths)

    override fun embeddings(context: Long, seqId: Int, normalize: Boolean): RawFloatsResult {
        val out = arrayOfNulls<FloatArray>(1)
        val status = KggmlLlamaJni.nativeGetEmbeddings(context, seqId, normalize.toInt(), out)
        return RawFloatsResult(status, if (status == LlamaStatus.OK) out[0] ?: FloatArray(0) else FloatArray(0))
    }

    override fun stateSave(context: Long, seqId: Int): RawBytesResult {
        val out = arrayOfNulls<ByteArray>(1)
        val status = KggmlLlamaJni.nativeStateSave(context, seqId, out)
        return RawBytesResult(status, if (status == LlamaStatus.OK) out[0] ?: ByteArray(0) else ByteArray(0))
    }

    override fun stateLoad(context: Long, seqId: Int, data: ByteArray): Int = KggmlLlamaJni.nativeStateLoad(context, seqId, data)

    override fun samplerCreate(model: Long, params: RawSamplerParams): RawHandleResult {
        val ints = intArrayOf(
            params.topK,
            params.repeatLastN,
            params.seed,
            params.dryAllowedLength,
            params.dryPenaltyLastN,
            params.mirostat,
            params.topLogprobs,
            if (params.grammarLazy) 1 else 0,
        )
        val floats = floatArrayOf(
            params.temperature,
            params.topP,
            params.minP,
            params.repeatPenalty,
            params.frequencyPenalty,
            params.presencePenalty,
            params.dryMultiplier,
            params.dryBase,
            params.xtcProbability,
            params.xtcThreshold,
            params.typicalP,
            params.topNSigma,
            params.dynamicTemperatureRange,
            params.dynamicTemperatureExponent,
            params.mirostatTau,
            params.mirostatEta,
        )
        check(ints.size == KggmlLlamaJni.SAMPLER_INT_COUNT && floats.size == KggmlLlamaJni.SAMPLER_FLOAT_COUNT)
        val bias = params.logitBias.entries.toList()
        return handleResult {
            KggmlLlamaJni.nativeSamplerCreate(
                model,
                ints,
                floats,
                params.grammar?.encodeToByteArray(),
                params.grammarRoot?.encodeToByteArray(),
                IntArray(bias.size) { i -> bias[i].key },
                FloatArray(bias.size) { i -> bias[i].value },
                params.drySequenceBreakers?.map(String::encodeToByteArray)?.toTypedArray(),
                params.grammarTriggerPatterns.map(String::encodeToByteArray).toTypedArray(),
                params.grammarTriggerTokens.toIntArray(),
                params.grammarPrefill.toIntArray(),
                it,
            )
        }
    }

    override fun samplerFree(sampler: Long) = KggmlLlamaJni.nativeSamplerFree(sampler)

    override fun samplerSample(sampler: Long, context: Long, output: Int): RawIntResult =
        intResult { KggmlLlamaJni.nativeSamplerSample(sampler, context, output, it) }

    override fun samplerAccept(sampler: Long, token: Int, applyGrammar: Boolean): Int =
        KggmlLlamaJni.nativeSamplerAccept(sampler, token, applyGrammar.toInt())

    override fun samplerAcceptTokens(sampler: Long, tokens: IntArray, offset: Int, count: Int, applyGrammar: Boolean): Int =
        KggmlLlamaJni.nativeSamplerAcceptTokens(sampler, tokens, offset, count, applyGrammar.toInt())

    override fun samplerLogprobs(sampler: Long, record: Int, capacity: Int): RawLogprobsResult {
        val logprob = FloatArray(1)
        val tokens = IntArray(capacity)
        val logprobs = FloatArray(capacity)
        val count = IntArray(1)
        val status = KggmlLlamaJni.nativeSamplerLogprobs(sampler, record, logprob, tokens, logprobs, count)
        if (status != LlamaStatus.OK) return RawLogprobsResult(status, count = count[0])
        val n = count[0]
        return RawLogprobsResult(status, logprob[0], tokens.copyOf(n), logprobs.copyOf(n), n)
    }

    override fun samplerReset(sampler: Long): Int = KggmlLlamaJni.nativeSamplerReset(sampler)

    override fun modelChatTemplate(model: Long): RawStringResult {
        val out = arrayOfNulls<ByteArray>(1)
        val present = IntArray(1)
        val status = KggmlLlamaJni.nativeModelChatTemplate(model, out, present)
        if (status != LlamaStatus.OK) return RawStringResult(status)
        return RawStringResult(status, present[0] != 0, out[0]?.decodeToString().orEmpty())
    }

    override fun chatTemplateInit(model: Long, source: ByteArray?, kind: Int): RawHandleResult =
        handleResult { KggmlLlamaJni.nativeChatTemplateInit(model, source, kind, it) }

    override fun chatTemplateFree(template: Long) = KggmlLlamaJni.nativeChatTemplateFree(template)

    override fun chatTemplateIsJinja(template: Long): RawIntResult = intResult { KggmlLlamaJni.nativeChatTemplateIsJinja(template, it) }

    override fun chatTemplateApply(template: Long, request: RawChatRequest): RawBytesResult {
        val out = arrayOfNulls<ByteArray>(1)
        val status = KggmlLlamaJni.nativeChatTemplateApply(
            template,
            request.roles,
            request.contents,
            request.reasonings,
            request.generation,
            request.enableThinking,
            request.variablesJson,
            out,
        )
        return RawBytesResult(status, if (status == LlamaStatus.OK) out[0] ?: ByteArray(0) else ByteArray(0))
    }

    override fun chatBuiltinTemplates(): List<String> = KggmlLlamaJni.nativeChatBuiltinTemplates()?.toList().orEmpty()

    private fun version(which: Int): String = KggmlLlamaJni.nativeVersionString(which).orEmpty()

    private inline fun intResult(call: (IntArray) -> Int): RawIntResult {
        val out = IntArray(1)
        val status = call(out)
        return RawIntResult(status, out[0])
    }

    private inline fun handleResult(call: (LongArray) -> Int): RawHandleResult {
        val out = LongArray(1)
        val status = call(out)
        return RawHandleResult(status, if (status == LlamaStatus.OK) out[0] else 0L)
    }

    private fun Boolean.toInt(): Int = if (this) 1 else 0
}
