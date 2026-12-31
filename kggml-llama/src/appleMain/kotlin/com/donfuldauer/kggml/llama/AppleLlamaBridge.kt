package com.donfuldauer.kggml.llama

import cnames.structs.kggml_llama_chat_template
import cnames.structs.kggml_llama_context
import cnames.structs.kggml_llama_lora
import cnames.structs.kggml_llama_model
import cnames.structs.kggml_llama_sampler
import cnames.structs.kggml_llama_speculative
import com.donfuldauer.kggml.core.ModelSource
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_abort_requested
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_chat_builtin_templates
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_chat_message
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_chat_template_apply
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_chat_template_free
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_chat_template_init
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_chat_template_is_jinja
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_chat_template_result
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_clear_abort
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_context_can_shift
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_context_create
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_context_default_params
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_context_free
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_context_n_ctx
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_context_params
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_context_set_loras
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_decode
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_decode_batch
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_embed_batch
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_get_embeddings
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_last_error
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_logit_bias
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_lora_free
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_lora_get_info
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_lora_info
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_lora_load
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_memory_clear
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_memory_seq_cp
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_memory_seq_pos_max
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_memory_seq_rm
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_memory_seq_shift
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_model_chat_template
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_model_classifier_label
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_model_default_params
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_model_desc
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_model_free
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_model_get_info
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_model_info
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_model_is_reranker
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_model_load
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_model_load_from_buffer
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_model_load_from_fd
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_model_n_classifier_labels
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_model_params
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_request_abort
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_rerank_tokenize
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_sampler_accept
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_sampler_accept_tokens
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_sampler_create
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_sampler_default_params
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_sampler_free
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_sampler_get_logprobs
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_sampler_params
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_sampler_reset
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_sampler_sample
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_score
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_speculative_create
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_speculative_free
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_speculative_params
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_speculative_step
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_speculative_sync
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_state_load
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_state_save
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_state_size
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_system_info
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_token_is_eog
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_token_to_piece
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_tokenize
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_upstream_commit
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_upstream_version
import com.donfuldauer.kggml.llama.cinterop.kggml_llama_version
import kotlinx.cinterop.ByteVar
import kotlinx.cinterop.CPointer
import kotlinx.cinterop.CPointerVar
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.FloatVar
import kotlinx.cinterop.IntVar
import kotlinx.cinterop.UByteVar
import kotlinx.cinterop.UIntVar
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.alloc
import kotlinx.cinterop.allocArray
import kotlinx.cinterop.allocArrayOf
import kotlinx.cinterop.convert
import kotlinx.cinterop.cstr
import kotlinx.cinterop.get
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.ptr
import kotlinx.cinterop.reinterpret
import kotlinx.cinterop.set
import kotlinx.cinterop.toCPointer
import kotlinx.cinterop.toKString
import kotlinx.cinterop.toLong
import kotlinx.cinterop.usePinned
import kotlinx.cinterop.value
import platform.posix.size_tVar

/**
 * [NativeLlamaBridge] calling the `kggml_llama.h` C ABI directly through Kotlin/Native cinterop.
 *
 * Token arrays are pinned with `usePinned { it.addressOf(offset) }` and read in place (zero-copy); the multimodal
 * methods are the multimodal add-on's ([LlamaMultimodalBridge], #450). Chat-template text is small and is copied into `memScoped` native
 * memory (`allocArrayOf`), passed with its exact length. Every C entry
 * point catches C++ exceptions and returns a status code, so nothing can unwind into Kotlin/Native frames. The
 * library is linked statically through the klibs (#285): the prelinked `libkggml_llama.a` is embedded in this module's
 * cinterop klib and its ggml resolves against `:kggml-runtime`'s `libkggml_runtime.a` at the app's final link, so there
 * is nothing to load at runtime.
 */
@OptIn(ExperimentalForeignApi::class)
internal object AppleLlamaBridge : NativeLlamaBridge {
    override fun moduleVersion(): String = kggml_llama_version()?.toKString().orEmpty()

    override fun upstreamVersion(): String = kggml_llama_upstream_version()?.toKString().orEmpty()

    override fun upstreamCommit(): String = kggml_llama_upstream_commit()?.toKString().orEmpty()

    override fun systemInfo(): String = kggml_llama_system_info()?.toKString().orEmpty()

    override fun statusName(status: Int): String = STATUS_NAMES[status] ?: "KGGML_STATUS_$status"

    override fun lastError(): String = kggml_llama_last_error()?.toKString().orEmpty()

    override fun modelLoad(source: ModelSource, params: RawModelParams): RawHandleResult = memScoped {
        val p = alloc<kggml_llama_model_params>()
        val defaults = kggml_llama_model_default_params(p.ptr).toInt()
        if (defaults != LlamaStatus.OK) return@memScoped RawHandleResult(defaults, 0L)
        p.backend = params.backend
        p.gpu_layers = params.gpuLayers
        p.gpu_device = params.gpuDevice
        p.use_mmap = params.useMmap.toInt()
        p.use_mlock = params.useMlock.toInt()
        val out = alloc<CPointerVar<kggml_llama_model>>()
        val status = when (source) {
            is ModelSource.Path -> kggml_llama_model_load(source.path, p.ptr, out.ptr)
            is ModelSource.FileDescriptor ->
                kggml_llama_model_load_from_fd(source.fd, source.offset, source.length, p.ptr, out.ptr)
            is ModelSource.Bytes -> source.bytes.usePinned {
                kggml_llama_model_load_from_buffer(it.addressOf(0), source.bytes.size.convert(), p.ptr, out.ptr)
            }
        }.toInt()
        RawHandleResult(status, if (status == LlamaStatus.OK) out.value.toLong() else 0L)
    }

    override fun modelFree(model: Long) = kggml_llama_model_free(modelPtr(model))

    override fun loraLoad(model: Long, path: String): RawHandleResult = memScoped {
        val out = alloc<CPointerVar<kggml_llama_lora>>()
        val status = kggml_llama_lora_load(modelPtr(model), path, out.ptr).toInt()
        RawHandleResult(status, if (status == LlamaStatus.OK) out.value.toLong() else 0L)
    }

    override fun loraFree(lora: Long) = kggml_llama_lora_free(loraPtr(lora))

    override fun loraInfo(lora: Long): RawLoraInfo = memScoped {
        val info = alloc<kggml_llama_lora_info>()
        val status = kggml_llama_lora_get_info(loraPtr(lora), info.ptr).toInt()
        if (status != LlamaStatus.OK) return@memScoped RawLoraInfo(status)
        RawLoraInfo(status, info.identity.toLong(), info.size_bytes.toLong(), info.alpha)
    }

    override fun contextSetLoras(context: Long, loras: LongArray, scales: FloatArray): Int = when {
        loras.size != scales.size -> LlamaStatus.INVALID_ARGUMENT
        loras.isEmpty() -> kggml_llama_context_set_loras(contextPtr(context), null, null, 0).toInt()
        else -> memScoped {
            val handles = allocArray<CPointerVar<kggml_llama_lora>>(loras.size)
            loras.forEachIndexed { i, h -> handles[i] = loraPtr(h) }
            scales.usePinned { pinned ->
                kggml_llama_context_set_loras(contextPtr(context), handles, pinned.addressOf(0), loras.size).toInt()
            }
        }
    }

    override fun speculativeCreate(target: Long, draft: Long, maxDraft: Int, minProbability: Float): RawHandleResult = memScoped {
        val params = alloc<kggml_llama_speculative_params>()
        params.n_draft_max = maxDraft
        params.p_min = minProbability
        val out = alloc<CPointerVar<kggml_llama_speculative>>()
        val status = kggml_llama_speculative_create(contextPtr(target), contextPtr(draft), params.ptr, out.ptr).toInt()
        RawHandleResult(status, if (status == LlamaStatus.OK) out.value.toLong() else 0L)
    }

    override fun speculativeFree(spec: Long) = kggml_llama_speculative_free(speculativePtr(spec))

    override fun speculativeSync(spec: Long, tokens: IntArray, count: Int): Int = when {
        count < 0 || count > tokens.size -> LlamaStatus.INVALID_ARGUMENT
        count == 0 -> kggml_llama_speculative_sync(speculativePtr(spec), null, 0).toInt()
        // Pinned for the call only: usePinned does not block the GC on Kotlin/Native.
        else -> tokens.usePinned { kggml_llama_speculative_sync(speculativePtr(spec), it.addressOf(0), count).toInt() }
    }

    override fun speculativeStep(spec: Long, sampler: Long, request: RawStepRequest, out: IntArray): RawStepResult =
        if (out.isEmpty()) {
            RawStepResult(LlamaStatus.INVALID_ARGUMENT)
        } else {
            memScoped {
                val count = alloc<IntVar>()
                val drafted = alloc<IntVar>()
                val status = out.usePinned {
                    kggml_llama_speculative_step(
                        speculativePtr(spec),
                        samplerPtr(sampler),
                        request.pending,
                        request.nPast,
                        request.maxOut,
                        it.addressOf(0),
                        out.size,
                        count.ptr,
                        drafted.ptr,
                    ).toInt()
                }
                RawStepResult(status, count.value, drafted.value)
            }
        }

    override fun modelInfo(model: Long): RawModelInfo = memScoped {
        val info = alloc<kggml_llama_model_info>()
        val status = kggml_llama_model_get_info(modelPtr(model), info.ptr).toInt()
        if (status != LlamaStatus.OK) return@memScoped RawModelInfo(status)
        RawModelInfo(
            status = status,
            vocabularySize = info.n_vocab,
            trainContextLength = info.n_ctx_train,
            embeddingSize = info.n_embd,
            layerCount = info.n_layer,
            hasEncoder = info.has_encoder != 0,
            hasDecoder = info.has_decoder != 0,
            backend = info.backend,
            usesGpu = info.uses_gpu != 0,
            bos = info.bos,
            eos = info.eos,
            maxPositions = info.n_pos_max,
            sizeBytes = info.size_bytes.toLong(),
            parameterCount = info.n_params.toLong(),
        )
    }

    override fun modelDescription(model: Long): String = memScoped {
        val length = alloc<size_tVar>()
        val probe = kggml_llama_model_desc(modelPtr(model), null, 0u.convert(), length.ptr).toInt()
        if (probe != LlamaStatus.OK) return@memScoped ""
        val capacity = length.value.toInt() + 1
        val buffer = ByteArray(capacity)
        val status = buffer.usePinned { kggml_llama_model_desc(modelPtr(model), it.addressOf(0), capacity.convert(), length.ptr).toInt() }
        if (status != LlamaStatus.OK) "" else buffer.decodeToString(0, buffer.indexOf(0).let { if (it < 0) capacity else it })
    }

    override fun tokenIsEog(model: Long, token: Int): Boolean = kggml_llama_token_is_eog(modelPtr(model), token) != 0

    override fun tokenize(model: Long, utf8: ByteArray, addSpecial: Boolean, parseSpecial: Boolean): RawTokensResult = memScoped {
        val text = if (utf8.isEmpty()) ByteArray(1) else utf8 // addressOf(0) needs an element; length stays utf8.size
        val count = alloc<IntVar>()
        var tokens = IntArray(utf8.size + 8)
        fun call(): Int = text.usePinned { t ->
            tokens.usePinned { out ->
                kggml_llama_tokenize(
                    modelPtr(model),
                    t.addressOf(0),
                    utf8.size.convert(),
                    addSpecial.toInt(),
                    parseSpecial.toInt(),
                    out.addressOf(0),
                    tokens.size,
                    count.ptr,
                ).toInt()
            }
        }
        var status = call()
        if (status == LlamaStatus.BUFFER_TOO_SMALL && count.value > 0) {
            tokens = IntArray(count.value)
            status = call()
        }
        if (status != LlamaStatus.OK) RawTokensResult(status) else RawTokensResult(status, tokens.copyOf(count.value))
    }

    override fun classifier(model: Long): RawClassifier = RawClassifier(
        reranker = kggml_llama_model_is_reranker(modelPtr(model)) != 0,
        labels = List(kggml_llama_model_n_classifier_labels(modelPtr(model))) { index ->
            kggml_llama_model_classifier_label(modelPtr(model), index)?.toKString().orEmpty()
        },
    )

    override fun rerankTokenize(model: Long, query: ByteArray, document: ByteArray): RawTokensResult = memScoped {
        // addressOf(0) needs an element; the lengths stay those of the texts.
        val queryBytes = if (query.isEmpty()) ByteArray(1) else query
        val documentBytes = if (document.isEmpty()) ByteArray(1) else document
        val count = alloc<IntVar>()
        var tokens = IntArray(query.size + document.size + 64)
        fun call(): Int = queryBytes.usePinned { q ->
            documentBytes.usePinned { d ->
                tokens.usePinned { out ->
                    kggml_llama_rerank_tokenize(
                        modelPtr(model),
                        q.addressOf(0),
                        query.size.convert(),
                        d.addressOf(0),
                        document.size.convert(),
                        out.addressOf(0),
                        tokens.size,
                        count.ptr,
                    ).toInt()
                }
            }
        }
        var status = call()
        if (status == LlamaStatus.BUFFER_TOO_SMALL && count.value > 0) {
            tokens = IntArray(count.value)
            status = call()
        }
        if (status != LlamaStatus.OK) RawTokensResult(status) else RawTokensResult(status, tokens.copyOf(count.value))
    }

    override fun tokenToPiece(model: Long, token: Int, special: Boolean): RawBytesResult = memScoped {
        val length = alloc<IntVar>()
        var buffer = ByteArray(64)
        fun call(): Int = buffer.usePinned {
            kggml_llama_token_to_piece(modelPtr(model), token, special.toInt(), it.addressOf(0), buffer.size, length.ptr).toInt()
        }
        var status = call()
        if (status == LlamaStatus.BUFFER_TOO_SMALL && length.value > 0) {
            buffer = ByteArray(length.value)
            status = call()
        }
        if (status != LlamaStatus.OK) RawBytesResult(status) else RawBytesResult(status, buffer.copyOf(length.value))
    }

    override fun contextCreate(model: Long, params: RawContextParams): RawHandleResult = memScoped {
        val p = alloc<kggml_llama_context_params>()
        val defaults = kggml_llama_context_default_params(p.ptr).toInt()
        if (defaults != LlamaStatus.OK) return@memScoped RawHandleResult(defaults, 0L)
        p.n_ctx = params.contextLength.toUInt()
        p.n_batch = params.batchSize.toUInt()
        p.n_ubatch = params.microBatchSize.toUInt()
        p.n_seq_max = params.maxSequences.toUInt()
        p.n_threads = params.threads
        p.n_threads_batch = params.batchThreads
        p.flash_attn = params.flashAttention
        p.embeddings = params.embeddings.toInt()
        p.pooling = params.pooling
        p.type_k = params.keyCacheType
        p.type_v = params.valueCacheType
        p.n_outputs_max = params.maxOutputs.toUInt()
        val out = alloc<CPointerVar<kggml_llama_context>>()
        val status = kggml_llama_context_create(modelPtr(model), p.ptr, out.ptr).toInt()
        RawHandleResult(status, if (status == LlamaStatus.OK) out.value.toLong() else 0L)
    }

    override fun contextFree(context: Long) = kggml_llama_context_free(contextPtr(context))

    override fun contextSize(context: Long): RawIntResult = memScoped {
        val out = alloc<UIntVar>()
        val status = kggml_llama_context_n_ctx(contextPtr(context), out.ptr).toInt()
        RawIntResult(status, out.value.coerceAtMost(Int.MAX_VALUE.toUInt()).toInt())
    }

    override fun requestAbort(context: Long) = kggml_llama_request_abort(contextPtr(context))

    override fun clearAbort(context: Long) = kggml_llama_clear_abort(contextPtr(context))

    override fun abortRequested(context: Long): Boolean = kggml_llama_abort_requested(contextPtr(context)) != 0

    override fun decode(context: Long, tokens: IntArray, offset: Int, count: Int, pos0: Int, seqId: Int, logitsLast: Boolean): Int {
        if (offset < 0 || count <= 0 || offset.toLong() + count > tokens.size) return LlamaStatus.INVALID_ARGUMENT
        return tokens.usePinned {
            kggml_llama_decode(contextPtr(context), it.addressOf(offset), count, pos0, seqId, logitsLast.toInt()).toInt()
        }
    }

    override fun decodeBatch(context: Long, batch: RawSequenceBatch): Int {
        if (batch.tokens.isEmpty()) return LlamaStatus.INVALID_ARGUMENT
        // Pinned for the call only: usePinned does not block the GC on Kotlin/Native.
        return batch.tokens.usePinned { tokens ->
            batch.sequences.usePinned { sequences ->
                batch.outputs.usePinned { outputs ->
                    kggml_llama_decode_batch(
                        contextPtr(context),
                        tokens.addressOf(0),
                        sequences.addressOf(0),
                        outputs.addressOf(0),
                        batch.tokens.size,
                    ).toInt()
                }
            }
        }
    }

    override fun memorySeqCopy(context: Long, from: Int, to: Int): Int =
        kggml_llama_memory_seq_cp(contextPtr(context), from, to).toInt()

    override fun score(context: Long, request: RawScoreRequest): RawScoreResult = with(request) {
        val valid = firstScored in 1..tokens.size && topK >= 0 && queriesPerRow >= 0
        if (!valid || queries.size.toLong() != rows.toLong() * queriesPerRow) return RawScoreResult(LlamaStatus.INVALID_ARGUMENT)
        val out = RawScoreResult.allocate(rows, topK, queriesPerRow)
        // Pinned for the call only: usePinned does not block the GC on Kotlin/Native.
        val status = tokens.usePinned { pinnedTokens ->
            out.tokenLogProbabilities.usePinned { tokenLogProbabilities ->
                queries.pinnedOrNull { pinnedQueries ->
                    out.topTokens.pinnedOrNull { topTokens ->
                        out.topLogProbabilities.pinnedOrNull { topLogProbabilities ->
                            out.queryLogProbabilities.pinnedOrNull { queryLogProbabilities ->
                                kggml_llama_score(
                                    contextPtr(context), pinnedTokens.addressOf(0), tokens.size, seqId, firstScored, topK,
                                    pinnedQueries, queriesPerRow, tokenLogProbabilities.addressOf(0), topTokens,
                                    topLogProbabilities, queryLogProbabilities,
                                ).toInt()
                            }
                        }
                    }
                }
            }
        }
        if (status == LlamaStatus.OK) out else RawScoreResult(status)
    }

    override fun memorySeqRemove(context: Long, seqId: Int, p0: Int, p1: Int): Int =
        kggml_llama_memory_seq_rm(contextPtr(context), seqId, p0, p1).toInt()

    override fun memoryClear(context: Long): Int = kggml_llama_memory_clear(contextPtr(context)).toInt()

    override fun memorySeqPosMax(context: Long, seqId: Int): RawIntResult = memScoped {
        val out = alloc<IntVar>()
        val status = kggml_llama_memory_seq_pos_max(contextPtr(context), seqId, out.ptr).toInt()
        RawIntResult(status, out.value)
    }

    override fun contextCanShift(context: Long): RawIntResult = memScoped {
        val out = alloc<IntVar>()
        val status = kggml_llama_context_can_shift(contextPtr(context), out.ptr).toInt()
        RawIntResult(status, out.value)
    }

    override fun memorySeqShift(context: Long, seqId: Int, nKeep: Int, nDiscard: Int): Int =
        kggml_llama_memory_seq_shift(contextPtr(context), seqId, nKeep, nDiscard).toInt()

    override fun embedBatch(context: Long, tokens: IntArray, sequenceLengths: IntArray): Int {
        if (tokens.isEmpty() || sequenceLengths.isEmpty()) return LlamaStatus.INVALID_ARGUMENT
        return tokens.usePinned { ids ->
            sequenceLengths.usePinned { lengths ->
                kggml_llama_embed_batch(
                    contextPtr(context),
                    ids.addressOf(0),
                    tokens.size,
                    lengths.addressOf(0),
                    sequenceLengths.size,
                ).toInt()
            }
        }
    }

    override fun embeddings(context: Long, seqId: Int, normalize: Boolean): RawFloatsResult = memScoped {
        val count = alloc<IntVar>()
        val first = kggml_llama_get_embeddings(contextPtr(context), seqId, normalize.toInt(), null, 0, count.ptr).toInt()
        if (first != LlamaStatus.OK && first != LlamaStatus.BUFFER_TOO_SMALL) return@memScoped RawFloatsResult(first)
        val values = FloatArray(count.value.coerceAtLeast(1))
        val status = values.usePinned {
            kggml_llama_get_embeddings(contextPtr(context), seqId, normalize.toInt(), it.addressOf(0), values.size, count.ptr).toInt()
        }
        if (status != LlamaStatus.OK) RawFloatsResult(status) else RawFloatsResult(status, values.copyOf(count.value))
    }

    override fun stateSave(context: Long, seqId: Int): RawBytesResult = memScoped {
        val size = alloc<size_tVar>()
        val sized = kggml_llama_state_size(contextPtr(context), seqId, size.ptr).toInt()
        if (sized != LlamaStatus.OK) return@memScoped RawBytesResult(sized)
        if (size.value > Int.MAX_VALUE.toULong()) return@memScoped RawBytesResult(LlamaStatus.OUT_OF_MEMORY)
        val buffer = ByteArray(size.value.toInt().coerceAtLeast(1))
        val written = alloc<size_tVar>()
        val status = buffer.usePinned {
            kggml_llama_state_save(contextPtr(context), seqId, it.addressOf(0).reinterpret<UByteVar>(), size.value, written.ptr).toInt()
        }
        if (status != LlamaStatus.OK) RawBytesResult(status) else RawBytesResult(status, buffer.copyOf(written.value.toInt()))
    }

    override fun stateLoad(context: Long, seqId: Int, data: ByteArray): Int {
        if (data.isEmpty()) return LlamaStatus.INVALID_ARGUMENT
        return data.usePinned {
            kggml_llama_state_load(contextPtr(context), seqId, it.addressOf(0).reinterpret<UByteVar>(), data.size.convert()).toInt()
        }
    }

    override fun samplerCreate(model: Long, params: RawSamplerParams): RawHandleResult = memScoped {
        val p = alloc<kggml_llama_sampler_params>()
        val defaults = kggml_llama_sampler_default_params(p.ptr).toInt()
        if (defaults != LlamaStatus.OK) return@memScoped RawHandleResult(defaults, 0L)
        p.temperature = params.temperature
        p.top_k = params.topK
        p.top_p = params.topP
        p.min_p = params.minP
        p.repeat_penalty = params.repeatPenalty
        p.repeat_last_n = params.repeatLastN
        p.seed = params.seed.toUInt()
        p.grammar = params.grammar?.cstr?.ptr
        p.grammar_root = params.grammarRoot?.cstr?.ptr
        p.frequency_penalty = params.frequencyPenalty
        p.presence_penalty = params.presencePenalty
        val biases = params.logitBias.entries.toList()
        if (biases.isNotEmpty()) {
            p.logit_bias = allocArray<kggml_llama_logit_bias>(biases.size) { i ->
                token = biases[i].key
                bias = biases[i].value
            }
        }
        p.n_logit_bias = biases.size
        p.dry_multiplier = params.dryMultiplier
        p.dry_base = params.dryBase
        p.dry_allowed_length = params.dryAllowedLength
        p.dry_penalty_last_n = params.dryPenaltyLastN
        params.drySequenceBreakers?.let { breakers ->
            // An explicit empty list stays non-NULL with count 0 (NULL selects llama.cpp's default breakers).
            p.dry_sequence_breakers =
                if (breakers.isEmpty()) allocArray<CPointerVar<ByteVar>>(1) else allocArrayOf(breakers.map { it.cstr.ptr })
            p.n_dry_sequence_breakers = breakers.size
        }
        p.xtc_probability = params.xtcProbability
        p.xtc_threshold = params.xtcThreshold
        p.typical_p = params.typicalP
        p.top_n_sigma = params.topNSigma
        p.dynatemp_range = params.dynamicTemperatureRange
        p.dynatemp_exponent = params.dynamicTemperatureExponent
        p.mirostat = params.mirostat
        p.mirostat_tau = params.mirostatTau
        p.mirostat_eta = params.mirostatEta
        p.n_top_logprobs = params.topLogprobs
        // #408: lazy tool-call grammars.
        p.grammar_lazy = if (params.grammarLazy) 1 else 0
        val patterns = params.grammarTriggerPatterns
        if (patterns.isNotEmpty()) p.grammar_trigger_patterns = allocArrayOf(patterns.map { it.cstr.ptr })
        p.n_grammar_trigger_patterns = patterns.size
        val triggers = params.grammarTriggerTokens
        if (triggers.isNotEmpty()) p.grammar_trigger_tokens = allocArray<IntVar>(triggers.size) { i -> value = triggers[i] }
        p.n_grammar_trigger_tokens = triggers.size
        val prefill = params.grammarPrefill
        if (prefill.isNotEmpty()) p.grammar_prefill = allocArray<IntVar>(prefill.size) { i -> value = prefill[i] }
        p.n_grammar_prefill = prefill.size
        val out = alloc<CPointerVar<kggml_llama_sampler>>()
        val status = kggml_llama_sampler_create(modelPtr(model), p.ptr, out.ptr).toInt()
        RawHandleResult(status, if (status == LlamaStatus.OK) out.value.toLong() else 0L)
    }

    override fun samplerFree(sampler: Long) = kggml_llama_sampler_free(samplerPtr(sampler))

    override fun samplerSample(sampler: Long, context: Long, output: Int): RawIntResult = memScoped {
        val out = alloc<IntVar>()
        val status = kggml_llama_sampler_sample(samplerPtr(sampler), contextPtr(context), output, out.ptr).toInt()
        RawIntResult(status, out.value)
    }

    override fun samplerAccept(sampler: Long, token: Int, applyGrammar: Boolean): Int =
        kggml_llama_sampler_accept(samplerPtr(sampler), token, applyGrammar.toInt()).toInt()

    override fun samplerAcceptTokens(sampler: Long, tokens: IntArray, offset: Int, count: Int, applyGrammar: Boolean): Int {
        val valid = offset >= 0 && count >= 0 && offset.toLong() + count <= tokens.size
        // Pinned for the call only: usePinned does not block the GC on Kotlin/Native. No tokens: no address to pin.
        return when {
            !valid -> LlamaStatus.INVALID_ARGUMENT
            count == 0 -> kggml_llama_sampler_accept_tokens(samplerPtr(sampler), null, 0, applyGrammar.toInt()).toInt()
            else -> tokens.usePinned {
                kggml_llama_sampler_accept_tokens(samplerPtr(sampler), it.addressOf(offset), count, applyGrammar.toInt()).toInt()
            }
        }
    }

    override fun samplerLogprobs(sampler: Long, record: Int, capacity: Int): RawLogprobsResult = memScoped {
        val logprob = alloc<FloatVar>()
        val count = alloc<IntVar>()
        val tokens = IntArray(capacity)
        val logprobs = FloatArray(capacity)
        val status = tokens.pinnedOrNull { pinnedTokens ->
            logprobs.pinnedOrNull { pinnedLogprobs ->
                kggml_llama_sampler_get_logprobs(
                    samplerPtr(sampler),
                    record,
                    logprob.ptr,
                    pinnedTokens,
                    pinnedLogprobs,
                    capacity,
                    count.ptr,
                ).toInt()
            }
        }
        if (status != LlamaStatus.OK) return@memScoped RawLogprobsResult(status, count = count.value)
        val n = count.value
        RawLogprobsResult(status, logprob.value, tokens.copyOf(n), logprobs.copyOf(n), n)
    }

    override fun samplerReset(sampler: Long): Int = kggml_llama_sampler_reset(samplerPtr(sampler)).toInt()

    override fun modelChatTemplate(model: Long): RawStringResult = memScoped {
        val length = alloc<size_tVar>()
        val present = alloc<IntVar>()
        length.value = 0u.convert()
        present.value = 0
        val probe = kggml_llama_model_chat_template(modelPtr(model), null, 0u.convert(), length.ptr, present.ptr).toInt()
        if (probe != LlamaStatus.OK && probe != LlamaStatus.BUFFER_TOO_SMALL) return@memScoped RawStringResult(probe)
        if (present.value == 0) return@memScoped RawStringResult(LlamaStatus.OK, present = false)
        if (length.value > Int.MAX_VALUE.toULong() - 1u) return@memScoped RawStringResult(LlamaStatus.OUT_OF_MEMORY)
        val capacity = length.value.toInt() + 1 // room for a NUL, should the C ABI write one
        val buffer = ByteArray(capacity)
        val status = buffer.usePinned {
            kggml_llama_model_chat_template(modelPtr(model), it.addressOf(0), capacity.convert(), length.ptr, present.ptr).toInt()
        }
        if (status != LlamaStatus.OK) return@memScoped RawStringResult(status)
        RawStringResult(status, present.value != 0, buffer.decodeToString(0, length.value.toInt().coerceAtMost(capacity)))
    }

    override fun chatTemplateInit(model: Long, source: ByteArray?, kind: Int): RawHandleResult = memScoped {
        val out = alloc<CPointerVar<kggml_llama_chat_template>>()
        // allocArrayOf needs an element; the length passed stays source.size.
        val text = source?.let { allocArrayOf(if (it.isEmpty()) ByteArray(1) else it) }
        val status = kggml_llama_chat_template_init(modelPtr(model), text, (source?.size ?: 0).convert(), kind, out.ptr).toInt()
        RawHandleResult(status, if (status == LlamaStatus.OK) out.value.toLong() else 0L)
    }

    override fun chatTemplateFree(template: Long) = kggml_llama_chat_template_free(templatePtr(template))

    override fun chatTemplateIsJinja(template: Long): RawIntResult = memScoped {
        val out = alloc<IntVar>()
        out.value = 0
        val status = kggml_llama_chat_template_is_jinja(templatePtr(template), out.ptr).toInt()
        RawIntResult(status, out.value)
    }

    override fun chatTemplateApply(template: Long, request: RawChatRequest): RawBytesResult = memScoped {
        val roles = request.roles
        val contents = request.contents
        val variablesJson = request.variablesJson
        if (roles.size != contents.size) return@memScoped RawBytesResult(LlamaStatus.INVALID_ARGUMENT)
        val messages = if (contents.isEmpty()) null else allocArray<kggml_llama_chat_message>(contents.size)
        contents.forEachIndexed { i, bytes ->
            val m = messages!![i]
            m.role = roles[i]
            m.content = allocArrayOf(if (bytes.isEmpty()) ByteArray(1) else bytes) // the length passed stays bytes.size
            m.content_len = bytes.size.convert()
            val reasoning = request.reasonings.getOrNull(i)
            m.reasoning = reasoning?.let { allocArrayOf(if (it.isEmpty()) ByteArray(1) else it) } // NULL: no reasoning
            m.reasoning_len = (reasoning?.size ?: 0).convert()
        }
        val variables = variablesJson?.let { allocArrayOf(if (it.isEmpty()) ByteArray(1) else it) }
        val length = alloc<size_tVar>()
        val applied = kggml_llama_chat_template_apply(
            templatePtr(template),
            messages,
            contents.size,
            request.generation,
            request.enableThinking,
            variables,
            (variablesJson?.size ?: 0).convert(),
            length.ptr,
        ).toInt()
        if (applied != LlamaStatus.OK) return@memScoped RawBytesResult(applied)
        if (length.value > Int.MAX_VALUE.toULong() - 1u) return@memScoped RawBytesResult(LlamaStatus.OUT_OF_MEMORY)
        val capacity = length.value.toInt() + 1 // room for a NUL, should the C ABI write one
        val buffer = ByteArray(capacity)
        val status = buffer.usePinned {
            kggml_llama_chat_template_result(templatePtr(template), it.addressOf(0), capacity.convert(), length.ptr).toInt()
        }
        if (status != LlamaStatus.OK) return@memScoped RawBytesResult(status)
        RawBytesResult(status, buffer.copyOf(length.value.toInt().coerceAtMost(capacity)))
    }

    override fun chatBuiltinTemplates(): List<String> = memScoped {
        val count = alloc<IntVar>()
        count.value = 0
        val probe = kggml_llama_chat_builtin_templates(null, 0, count.ptr).toInt()
        if (probe != LlamaStatus.OK && probe != LlamaStatus.BUFFER_TOO_SMALL) return@memScoped emptyList()
        val capacity = count.value
        if (capacity <= 0) return@memScoped emptyList()
        val names = allocArray<CPointerVar<ByteVar>>(capacity)
        val status = kggml_llama_chat_builtin_templates(names, capacity, count.ptr).toInt()
        if (status != LlamaStatus.OK) return@memScoped emptyList()
        (0 until count.value.coerceAtMost(capacity)).mapNotNull { names[it]?.toKString() }
    }

    private fun templatePtr(handle: Long): CPointer<kggml_llama_chat_template>? = handle.toCPointer()

    private fun modelPtr(handle: Long): CPointer<kggml_llama_model>? = handle.toCPointer()

    private fun loraPtr(handle: Long): CPointer<kggml_llama_lora>? = handle.toCPointer()

    private fun contextPtr(handle: Long): CPointer<kggml_llama_context>? = handle.toCPointer()

    private fun samplerPtr(handle: Long): CPointer<kggml_llama_sampler>? = handle.toCPointer()

    private fun speculativePtr(handle: Long): CPointer<kggml_llama_speculative>? = handle.toCPointer()

    private fun Boolean.toInt(): Int = if (this) 1 else 0

    /** The address of the pinned array, `null` for an empty one (which has no element to point at). */
    private inline fun <R> IntArray.pinnedOrNull(block: (CPointer<IntVar>?) -> R): R =
        if (isEmpty()) block(null) else usePinned { block(it.addressOf(0)) }

    /** The address of the pinned array, `null` for an empty one (which has no element to point at). */
    private inline fun <R> FloatArray.pinnedOrNull(block: (CPointer<FloatVar>?) -> R): R =
        if (isEmpty()) block(null) else usePinned { block(it.addressOf(0)) }

    // kggml_status_name() is bound by :kggml-runtime's cinterop, not this one.
    private val STATUS_NAMES: Map<Int, String> = mapOf(
        0 to "KGGML_STATUS_OK",
        1 to "KGGML_STATUS_MODEL_LOAD_FAILED",
        2 to "KGGML_STATUS_INVALID_ARGUMENT",
        3 to "KGGML_STATUS_BACKEND_UNAVAILABLE",
        4 to "KGGML_STATUS_OUT_OF_MEMORY",
        5 to "KGGML_STATUS_CANCELLED",
        6 to "KGGML_STATUS_NATIVE_FAILURE",
        100 to "KGGML_STATUS_NOT_INITIALIZED",
        101 to "KGGML_STATUS_BUFFER_TOO_SMALL",
        102 to "KGGML_STATUS_UNKNOWN",
    )
}

internal actual fun createPlatformLlamaBridge(): NativeLlamaBridge = AppleLlamaBridge
