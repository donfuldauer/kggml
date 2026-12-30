package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InferenceException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.runtime.BackendDiagnostics
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive

// Native helpers of LlamaEngine that need none of its private state.

/** Session entry of a KV-cache position that holds a media (image, audio, video) embedding (never a valid token id). */
internal const val MEDIA_POSITION: Int = -1

/** The KV-cache sequence of a [LlamaEngine]'s session. */
internal const val SESSION_SEQ: Int = 0

/** Throws the right exception for a non-OK [status] of [bridge]. Must run right after the native call. */
internal suspend fun LlamaEngine.throwOnFailure(bridge: NativeLlamaBridge, status: Int, operation: String) {
    if (status == LlamaStatus.OK) return
    throwNativeError(status, bridge.nativeError(status, operation, activeBackend))
}

/**
 * Throws the right exception for a non-OK [status] of [bridge] once [cleanup] (dropping a partially evaluated batch)
 * ran. The native diagnostic is read first: the cleanup's own native calls would replace the thread-local message
 * (#387). A failing cleanup never replaces the error.
 */
internal suspend inline fun LlamaEngine.throwAfterCleanup(
    bridge: NativeLlamaBridge,
    status: Int,
    operation: String,
    cleanup: () -> Unit,
): Nothing {
    val error = bridge.nativeError(status, operation, activeBackend)
    val _ = runCatching(cleanup) // best effort: the caller reports `error`
    throwNativeError(status, error)
}

/** Throws [error], the exception of native [status]: a cancellation when the call was cancelled or the engine closed. */
internal suspend fun LlamaEngine.throwNativeError(status: Int, error: InferenceException): Nothing {
    if (status == LlamaStatus.CANCELLED) {
        currentCoroutineContext().ensureActive() // caller cancelled -> CancellationException
        if (isClosed) throw InferenceCancelledException("LlamaEngine was closed during generation", error)
    }
    throw error
}

internal const val NUL_WITH_MEDIA: String = "a prompt with media must not contain NUL (U+0000)"

/**
 * Tokenizes a multimodal prompt (media preprocessed in memory) with [projector] and returns the chunks handle. Each
 * media item is checked against what [loaded]'s projector accepts first, so the native side never sees an image
 * or video without vision or a clip without audio input.
 */
internal fun NativeLlamaBridge.tokenizeMultimodal(projector: Long, loaded: LoadedModelView, prompt: PromptInput): Long {
    if (projector == 0L) {
        throw InvalidInputException("this LlamaEngine has no multimodal projector; set LlamaEngineOptions.projectorPath")
    }
    // libmtmd takes the prompt as a C string: everything after a NUL would be dropped (#535).
    val rejection = mediaRejection(prompt.media, loaded)
        ?: NUL_WITH_MEDIA.takeIf { '\u0000' in prompt.text }
    if (rejection != null) throw InvalidInputException(rejection)
    val text = prompt.textWithMarkers(mtmdDefaultMarker())
    val result = mtmdTokenize(projector, text, prompt.media.map { it.toRaw() }, prompt.addSpecial, prompt.parseSpecial)
    check(result.status, "kggml_llama_mtmd_tokenize_media")
    return result.handle
}

/** Why [loaded]'s projector cannot take one of [media] (naming its index), or `null` when it takes them all. */
private fun mediaRejection(media: List<LlamaMedia>, loaded: LoadedModelView): String? =
    media.withIndex().firstNotNullOfOrNull { (index, item) ->
        when {
            item is LlamaImage && !loaded.supportsVision -> "media $index is an image, but the loaded projector does not accept images"
            item is LlamaAudio && !loaded.supportsAudio -> "media $index is an audio clip, but the loaded projector does not accept audio"
            item is LlamaVideo && !loaded.supportsVision ->
                "media $index is a video, but the loaded projector does not accept video"
            else -> null
        }
    }

/** The tokens of a text [prompt], which must leave room for output in a context of [nCtx] positions. */
internal fun NativeLlamaBridge.textPromptTokens(model: Long, prompt: PromptInput, nCtx: Int): IntArray {
    val tokens = tokenizeText(model, prompt.text, prompt.addSpecial, prompt.parseSpecial)
    if (tokens.isEmpty()) throw InvalidInputException("prompt produced no tokens")
    if (tokens.size >= nCtx) throw InvalidInputException("prompt is ${tokens.size} tokens; the context fits $nCtx (incl. output)")
    return tokens
}

/**
 * The chunks of a media [prompt] ([tokenizeMultimodal]), which must leave room for output in a context of [nCtx]
 * positions; freed here when they do not.
 */
internal fun NativeLlamaBridge.mediaPromptChunks(projector: Long, loaded: LoadedModelView, prompt: PromptInput, nCtx: Int): Long {
    val chunks = tokenizeMultimodal(projector, loaded, prompt)
    var fits = false
    try {
        val info = mtmdChunksInfo(chunks)
        check(info.status, "kggml_llama_mtmd_chunks_info")
        if (info.positions >= nCtx) {
            throw InvalidInputException(
                "prompt with ${info.media} media item(s) needs ${info.positions} positions; the context fits $nCtx (incl. output)",
            )
        }
        fits = true
        return chunks
    } finally {
        if (!fits) mtmdChunksFree(chunks)
    }
}

/** The native handles and loaded state of a [LlamaEngine], read on its thread. */
internal class ShiftHandles(val model: Long, val context: Long, val projector: Long, val loaded: LoadedModelView)

/** The load-time facts of a [LlamaEngine] that its context shifting reads. */
internal interface LoadedModelView {
    /** The effective context window in tokens. */
    val contextLength: Int

    /** Whether the context can shift (`kggml_llama_context_can_shift`). */
    val supportsContextShift: Boolean

    /** The model's BOS token id. */
    val bosToken: Int

    /** The GGUF's `tokenizer.chat_template`, or `null` if it has none. */
    val chatTemplate: String?

    /** Whether a projector with vision input is loaded. */
    val supportsVision: Boolean

    /** Whether a projector with (regular, non-streaming) audio input is loaded. */
    val supportsAudio: Boolean
}

/**
 * What the generation context holds: [cells] tokens in all, and [canShift] (#290). A model with embeddings for a fixed
 * number of positions ([maxPositions], `0` = no limit; BERT, GPT-2) cannot use more of them for one sequence (#559).
 */
internal class ContextWindow(val cells: Int, val canShift: Boolean, val maxPositions: Int) {
    /** The most tokens one sequence can have. */
    val length: Int get() = if (maxPositions > 0) minOf(cells, maxPositions) else cells
}

/** The [ShiftHost] of a [LlamaEngine]: its templates, session and native handles ([handles]). */
internal class LlamaShiftHost(
    private val bridges: LlamaBridgeHolder,
    private val chatTemplates: ChatTemplateCache,
    override val session: SessionTokens,
    private val diagnostics: BackendDiagnostics,
    private val handles: () -> ShiftHandles,
) : ShiftHost {
    override val contextLength: Int get() = handles().loaded.contextLength
    override val supportsContextShift: Boolean get() = handles().loaded.supportsContextShift
    override val bosToken: Int get() = handles().loaded.bosToken

    override fun sessionHasMedia(): Boolean = session.containsValue(MEDIA_POSITION)

    override fun render(request: ChatRenderRequest): RenderedChat {
        val h = handles()
        return chatTemplates.render(bridges.get(), h.model, h.loaded.chatTemplate, request)
    }

    override fun tokens(rendered: RenderedChat): IntArray =
        bridges.get().tokenizeText(handles().model, rendered.text, addSpecial = true, parseSpecial = true)

    override fun positions(rendered: RenderedChat): Int {
        if (rendered.media.isEmpty()) return tokens(rendered).size
        val bridge = bridges.get()
        val h = handles()
        val chunks = bridge.tokenizeMultimodal(h.projector, h.loaded, PromptInput.chat(rendered))
        try {
            val info = bridge.mtmdChunksInfo(chunks)
            bridge.check(info.status, "kggml_llama_mtmd_chunks_info")
            return info.positions
        } finally {
            bridge.mtmdChunksFree(chunks)
        }
    }

    override fun decode(one: IntArray): Int {
        val bridge = bridges.get()
        val status = bridge.decode(handles().context, one, 0, one.size, session.length, SESSION_SEQ, true)
        if (status == LlamaStatus.OK) session.append(one, 0, one.size)
        return status
    }

    override fun dropUndecoded() {
        val bridge = bridges.get()
        val _ = runCatching { bridge.memorySeqRemove(handles().context, SESSION_SEQ, session.length, -1) } // best effort
    }

    override fun discardSession() {
        val bridge = bridges.get()
        val _ = runCatching { bridge.memoryClear(handles().context) } // best effort: the generation reports its own error
        session.clear()
    }

    override fun shiftCache(plan: ShiftPlan) {
        val bridge = bridges.get()
        bridge.check(bridge.memorySeqShift(handles().context, SESSION_SEQ, plan.keep, plan.discard), "kggml_llama_memory_seq_shift")
        session.remove(plan.keep, plan.discard)
    }

    override fun warn(message: String) = diagnostics.log(message)
}

/** [text] tokenized with [model]'s vocabulary (`kggml_llama_tokenize`). */
internal fun NativeLlamaBridge.tokenizeText(model: Long, text: String, addSpecial: Boolean, parseSpecial: Boolean): IntArray {
    val result = tokenize(model, text.encodeToByteArray(), addSpecial, parseSpecial)
    check(result.status, "kggml_llama_tokenize")
    return result.tokens
}

/** The raw UTF-8 bytes of [token] (`kggml_llama_token_to_piece`). */
internal fun NativeLlamaBridge.piece(model: Long, token: Int, special: Boolean): ByteArray {
    val result = tokenToPiece(model, token, special)
    check(result.status, "kggml_llama_token_to_piece")
    return result.bytes
}

/**
 * Loads the KV cache of a restored [session] into sequence [SESSION_SEQ] of [context] ([LlamaEngine.restoreSession])
 * and checks that it holds as many positions as the session's token history.
 *
 * @throws InvalidInputException if the native state does not match the token history.
 */
internal fun NativeLlamaBridge.loadSessionState(context: Long, session: SessionCodec.Session) {
    check(stateLoad(context, SESSION_SEQ, session.nativeState), "kggml_llama_state_load")
    val posMax = memorySeqPosMax(context, SESSION_SEQ)
    check(posMax.status, "kggml_llama_memory_seq_pos_max")
    if (posMax.value + 1 != session.tokens.size) {
        throw InvalidInputException("session KV cache holds ${posMax.value + 1} positions, token history ${session.tokens.size}")
    }
}

/**
 * The tokens [LlamaEngine.embed] evaluates for [text] (BOS / EOS as the vocabulary asks, no special-token parsing);
 * [name] stands for the text in errors.
 *
 * @throws InvalidInputException if [text] has no tokens, more than [limit] (`embeddingContextLength`) or more than the
 *   [maxPositions] the model has embeddings for (`0` = no limit).
 */
internal fun NativeLlamaBridge.embeddingTokens(
    model: Long,
    text: String,
    limit: Int,
    maxPositions: Int,
    name: String = "text",
): IntArray {
    val tokens = tokenizeText(model, text, addSpecial = true, parseSpecial = false)
    val problem = when {
        tokens.isEmpty() -> "produced no tokens"

        maxPositions in 1..<minOf(limit, tokens.size) ->
            "is ${tokens.size} tokens, more than the $maxPositions positions the model has embeddings for (its training context)"

        tokens.size > limit -> "is ${tokens.size} tokens, longer than embeddingContextLength ($limit)"

        else -> return tokens
    }
    throw InvalidInputException("$name $problem")
}
