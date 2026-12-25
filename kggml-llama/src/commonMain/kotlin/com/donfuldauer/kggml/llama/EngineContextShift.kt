package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InferenceException
import com.donfuldauer.kggml.core.InvalidInputException
import kotlin.concurrent.atomics.AtomicBoolean
import kotlin.concurrent.atomics.AtomicInt
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.job

/** What [EngineContextShift] needs from its [LlamaEngine]; called on the engine thread only. */
internal interface ShiftHost {
    /** The effective context window. */
    val contextLength: Int

    /** Whether the loaded context can shift (`kggml_llama_context_can_shift`). */
    val supportsContextShift: Boolean

    /** The model's BOS token id. */
    val bosToken: Int

    /** The session's token history. */
    val session: SessionTokens

    /** Whether a session position holds a media (image, audio or video) embedding. */
    fun sessionHasMedia(): Boolean

    /** Renders [request] with the engine's chat templates (throws [InvalidInputException] on template failures). */
    fun render(request: ChatRenderRequest): RenderedChat

    /** The tokens [LlamaEngine.chat] evaluates for a text-only [rendered] conversation. */
    fun tokens(rendered: RenderedChat): IntArray

    /** The KV positions [rendered] needs (text tokens plus media embeddings). */
    fun positions(rendered: RenderedChat): Int

    /** Decodes [one] at the end of the session and appends it on success; returns the native status. */
    fun decode(one: IntArray): Int

    /** Drops a failed decode's partial batch beyond the session from the KV cache (best effort). */
    fun dropUndecoded()

    /** Applies [plan] to the KV cache (`kggml_llama_memory_seq_shift`) and the session. */
    fun shiftCache(plan: ShiftPlan)

    /** Empties the KV cache and the session (a shift whose K rotation never ran must not be saved). */
    fun discardSession()

    /** Logs one `kggml` warning. */
    fun warn(message: String)
}

/**
 * The conversation a shifting [LlamaEngine.chat] holds in the KV cache (#290) and the messages its prompt left out to
 * fit ([trimmed], recorded once the prompt is evaluated).
 */
internal class ChatShiftState(
    var conversation: ChatConversation,
    val options: ChatOptions,
    val trimmed: List<ChatMessage>,
    /** [ChatRenderRequest.parse] of the chat: its renderings during the generation use the same renderer. */
    val parse: Boolean = false,
)

/**
 * The context shifting of one generation: the call's [ContextShift], the length of the prompt at the start of the
 * session (the whole prompt of a [LlamaEngine.generate], for [ContextShift.KEEP_PROMPT]; the rendered conversation of a
 * chat, which a token-level shift never cuts) and, for a chat, the conversation.
 */
internal class GenerationShift(val shift: ContextShift, var promptLength: Int, val chat: ChatShiftState?) {
    /**
     * The tokens generated and decoded so far, while a turn-aligned shift is still possible (a chat whose cache matches
     * its rendering); `null` otherwise.
     */
    var reply: SessionTokens? = if (chat != null) SessionTokens() else null
}

/**
 * The context shifting of one [LlamaEngine] (#290): the chat prompt with the messages discarded earlier skipped and
 * trimmed to the context, the shifts of a full context, and the discarded messages ([droppedMessages]). Engine thread
 * only, except [droppedMessages].
 */
internal class EngineContextShift(private val host: ShiftHost) {
    /** The messages a shifting chat discarded from the front of its conversation (after the SYSTEM messages). */
    private var droppedPrefix: List<ChatMessage> = emptyList()
    private val droppedCount = AtomicInt(0)
    private val warned = AtomicBoolean(false)

    /** The size of the discarded prefix; readable from any thread. */
    val droppedMessages: Int get() = droppedCount.load()

    /** Forgets the discarded messages. */
    fun reset() = setDropped(emptyList())

    /**
     * The prompt of a [LlamaEngine.chat] of [messages], with [ChatOptions.contextShift] carrying its shift state:
     * the conversation without the messages discarded earlier, trimmed to fit the context. Cancellation is checked
     * between the renderings of the trimming.
     */
    suspend fun chatPrompt(
        messages: List<ChatMessage>,
        options: GenerationOptions,
        chatOptions: ChatOptions,
        parse: Boolean = false,
    ): PromptInput {
        ChatToolChecks.checkGrammar(options, chatOptions)
        val shift = chatOptions.contextShift
        if (shift == null || !options.reusePromptCache) reset()
        if (shift ==
            null
        ) {
            return PromptInput.chat(host.render(ChatRenderRequest(messages, chatOptions, true, requireUserLast = true, parse)))
        }
        chatRuleViolation(messages, requireUserLast = true)?.let { throw InvalidInputException(it) }
        val system = messages.takeWhile { it.role == ChatRole.SYSTEM }
        val others = messages.subList(system.size, messages.size)
        val prefix = droppedPrefix
        if (prefix.size >= others.size || others.subList(0, prefix.size) != prefix) reset()
        val conversation = ChatConversation.of(system + others.subList(droppedPrefix.size, others.size))
        val systemLength = if (system.isEmpty()) 0 else tokensOf(system, chatOptions, generationPrompt = false, parse)?.size ?: 0
        var last: Pair<List<ChatMessage>, RenderedChat>? = null
        val job = currentCoroutineContext().job
        val measure = { candidate: List<ChatMessage> ->
            job.ensureActive()
            val rendered = host.render(ChatRenderRequest(candidate, chatOptions, true, requireUserLast = true, parse))
            last = candidate to rendered
            host.positions(rendered)
        }
        val fitted = ChatHistoryTrimmer(measure) { null }
            .fit(conversation, host.contextLength, shift.discardFraction, systemLength)
        job.ensureActive()
        val rendered = last?.takeIf { it.first == fitted.messages }?.second
            ?: host.render(ChatRenderRequest(fitted.messages, chatOptions, true, requireUserLast = true, parse))
        return PromptInput.chat(rendered, ChatShiftState(ChatConversation.of(fitted.messages), chatOptions, fitted.dropped, parse))
    }

    /**
     * The shifting of a generation with [contextShift] whose prompt of [promptLength] positions was just evaluated;
     * a chat's trimmed messages count as discarded from now on. `null` without [contextShift].
     */
    fun begin(contextShift: ContextShift?, promptLength: Int, chat: ChatShiftState?): GenerationShift? {
        if (contextShift == null) return null
        if (chat != null && chat.trimmed.isNotEmpty()) setDropped(droppedPrefix + chat.trimmed)
        return GenerationShift(contextShift, promptLength, chat)
    }

    /**
     * Makes room in a full context of [contextLength] positions as [generation] says. Returns `false`, with nothing
     * changed, when the model cannot shift or the session holds media (both logged once per engine), or nothing is
     * left to discard.
     */
    fun shift(generation: GenerationShift, contextLength: Int): Boolean {
        val unsupported = when {
            !host.supportsContextShift -> "the model's memory cannot shift (M-RoPE, recurrent or hybrid model)"
            host.sessionHasMedia() -> "the session holds media (images, audio or video)"
            else -> null
        }
        if (unsupported != null && warned.compareAndSet(expectedValue = false, newValue = true)) {
            host.warn("kggml-llama: context shifting is off for this generation, $unsupported; it ends with CONTEXT_FULL")
        }
        val planned = if (unsupported == null) plan(generation, contextLength) else null
        planned?.let { (plan, turn) ->
            host.shiftCache(plan)
            recordChatShift(generation, plan, turn)
        }
        return planned != null
    }

    /**
     * Decodes the sampled token [one] at the end of the session. A full context of [contextLength] positions, or a
     * decode without a free KV slot, is first shifted when [generation] allows it (the failed decode is dropped and
     * retried once). Returns BUFFER_TOO_SMALL when the context stays full (nothing decoded), otherwise the decode's
     * status. [onFailure] gets a failed decode's status right after it, before any cleanup's native calls replace its
     * diagnostic.
     */
    fun decodeNext(one: IntArray, generation: GenerationShift?, contextLength: Int, onFailure: (Int) -> Unit = {}): Int {
        var shifted = host.session.length >= contextLength && generation != null && shift(generation, contextLength)
        val room = host.session.length < contextLength
        var status = if (room) decodeReporting(one, onFailure) else LlamaStatus.BUFFER_TOO_SMALL
        if (room && status == LlamaStatus.BUFFER_TOO_SMALL) {
            host.dropUndecoded()
            val retry = generation != null && shift(generation, contextLength)
            shifted = shifted || retry
            status = if (retry) decodeReporting(one, onFailure) else status
            if (retry && status == LlamaStatus.BUFFER_TOO_SMALL) host.dropUndecoded()
        }
        // A shift's K rotation runs in the next successful decode; without one the cache must not be saved or reused.
        if (shifted && status != LlamaStatus.OK) host.discardSession()
        if (status == LlamaStatus.OK) generation?.reply?.append(one, 0, one.size)
        return status
    }

    /** [ShiftHost.decode] of [one], passing a failed status to [onFailure] before anything else runs. */
    private fun decodeReporting(one: IntArray, onFailure: (Int) -> Unit): Int {
        val status = host.decode(one)
        if (status != LlamaStatus.OK) onFailure(status)
        return status
    }

    /** The shift of [generation] (a turn-aligned one for a chat when possible) and the chat turn it drops, if any. */
    private fun plan(generation: GenerationShift, contextLength: Int): Pair<ShiftPlan, ChatHistoryTrimmer.Shift?>? {
        val session = host.session
        val length = session.length
        val bos = if (length > 0 && session[0] == host.bosToken) 1 else 0
        val fraction = generation.shift.discardFraction
        val chat = generation.chat
        val turn = turnShift(chat, generation.reply, fraction)
        // A chat's token-level shift keeps its whole rendered conversation and only discards from the reply.
        val keep = if (chat == null) generation.shift.keepFor(generation.promptLength, bos) else generation.promptLength
        val plan =
            turn?.plan ?: tokenShiftPlan(length, keep, bos, fraction, if (chat == null) serverMaxKeep(contextLength) else Int.MAX_VALUE)
        return plan?.let { it to turn }
    }

    /** The turn-aligned shift of a [chat] whose cache still matches its rendering, or `null`. */
    private fun turnShift(chat: ChatShiftState?, reply: SessionTokens?, fraction: Float): ChatHistoryTrimmer.Shift? {
        if (chat == null || reply == null) return null
        val session = host.session
        return ChatHistoryTrimmer({ 0 }) { tokensOf(it, chat.options, generationPrompt = true, chat.parse) }
            .shift(chat.conversation, session.snapshot(), session.length, reply.snapshot(), fraction)
    }

    /**
     * Updates [generation]'s chat and the discarded messages after [plan], which dropped [turn] (`null`: a token-level
     * shift inside the reply, after which no rendering matches the cache, so the reply is no longer recorded).
     */
    private fun recordChatShift(generation: GenerationShift, plan: ShiftPlan, turn: ChatHistoryTrimmer.Shift?) {
        val chat = generation.chat ?: return
        if (turn != null) {
            chat.conversation = ChatConversation.of(turn.messages)
            generation.promptLength -= plan.discard
            setDropped(droppedPrefix + turn.dropped)
        } else {
            generation.reply = null
        }
    }

    /**
     * The tokens a chat evaluates for [messages], or `null` when the template fails or they carry media (a failure
     * only makes a turn-aligned shift fall back).
     */
    private fun tokensOf(
        messages: List<ChatMessage>,
        chatOptions: ChatOptions,
        generationPrompt: Boolean,
        parse: Boolean,
    ): IntArray? = try {
        val rendered = host.render(ChatRenderRequest(messages, chatOptions, generationPrompt, requireUserLast = false, parse))
        if (rendered.media.isEmpty()) host.tokens(rendered) else null
    } catch (_: InferenceException) {
        null
    }

    private fun setDropped(messages: List<ChatMessage>) {
        droppedPrefix = messages
        droppedCount.store(messages.size)
    }
}

/** `kggml_llama_context_can_shift()` of [context] (#290). */
internal fun NativeLlamaBridge.contextCanShift(context: Long, backend: ComputeBackend): Boolean {
    val result = contextCanShift(context)
    check(result.status, "kggml_llama_context_can_shift", backend)
    return result.value == 1
}
