package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InvalidInputException
import kotlin.math.ceil
import kotlin.math.floor

/**
 * Context shifting for [LlamaEngine.generate] and [ChatOptions.contextShift] (#290): when the context is full, discard
 * old tokens from the KV cache, move the rest down and continue, instead of ending with
 * [com.donfuldauer.kggml.core.StopReason.CONTEXT_FULL] (llama.cpp's `llama-server --context-shift`).
 *
 * The discarded tokens disappear without the model seeing the gap, so the quality of what follows depends on the model.
 * Models whose memory cannot shift ([LlamaEngine.supportsContextShift] is `false`: M-RoPE vision models such as
 * Qwen2-VL, recurrent and hybrid models such as Mamba, RWKV, Jamba, Granite-H or LFM2) and sessions holding media
 * still end with `CONTEXT_FULL`. With a quantized K cache every shift re-quantizes the keys, so error accumulates over
 * many shifts. With [GenerationOptions.UNLIMITED] tokens a shifting generation only ends on an end-of-generation
 * token, a stop sequence or cancellation.
 *
 * With [LlamaEngine.generate] (`generate(prompt, options, contextShift)`), the positions after [keepTokens] (plus BOS)
 * or the whole prompt ([KEEP_PROMPT]) lose their oldest [discardFraction] each time the context fills. Token indices
 * keep counting across shifts and [GenerationOptions.maxTokens] counts generated tokens. On a model that cannot shift
 * or a session holding media the generation ends with `CONTEXT_FULL` as without a shift, and a warning is logged once
 * per engine. A prompt that does not fit the context is still an [com.donfuldauer.kggml.core.InvalidInputException].
 *
 * Experimental: new in #290; the shifting policy may still change.
 *
 * @property keepTokens tokens after BOS that are never discarded (e.g. a system prompt), or [KEEP_PROMPT] for the
 *   whole prompt of the call. BOS is always kept. Ignored by [LlamaEngine.chat], which keeps the leading SYSTEM
 *   messages and discards whole exchanges.
 * @property discardFraction share of the discardable tokens (or, for chat, the minimum share) removed per shift.
 * @throws IllegalArgumentException if [keepTokens] is negative (other than [KEEP_PROMPT]) or [discardFraction] is not
 *   in `(0, 1)`.
 */
@ExperimentalKggmlApi
public data class ContextShift(
    val keepTokens: Int = 0,
    val discardFraction: Float = 0.5f,
) {
    init {
        require(keepTokens >= 0 || keepTokens == KEEP_PROMPT) { "keepTokens must be >= 0 or KEEP_PROMPT, was $keepTokens" }
        require(discardFraction > 0f && discardFraction < 1f) { "discardFraction must be in (0, 1), was $discardFraction" }
    }

    /** Constants of [ContextShift]. */
    public companion object {
        /** [keepTokens] value that keeps the whole prompt of the call (llama.cpp `n_keep = -1`). */
        public const val KEEP_PROMPT: Int = -1

        /** Keep only BOS, discard half of the rest per shift (llama-server's defaults). */
        public val DEFAULT: ContextShift = ContextShift()
    }
}

/** One context shift: remove KV positions `[keep, keep + discard)` and move the later ones down by [discard]. */
internal data class ShiftPlan(val keep: Int, val discard: Int)

/** Positions every shift keeps free at the end of the context (llama-server clamps `n_keep` to `n_ctx - 4`). */
private const val SHIFT_TAIL = 4

/** The most positions a [LlamaEngine.generate] shift keeps in a context of [contextLength] (llama-server's clamp). */
internal fun serverMaxKeep(contextLength: Int): Int = contextLength - SHIFT_TAIL

/**
 * llama-server's shift arithmetic for a session of [length] positions: keep the first [keep] positions (at least [bos],
 * 1 when the session starts with BOS, and at most [maxKeep]: llama-server's `contextLength - 4` ([serverMaxKeep]) for
 * [LlamaEngine.generate]; [Int.MAX_VALUE] for a chat, whose protected prompt is never cut) and discard
 * `floor((length - keep) * fraction)` of the rest, at least 1 and leaving at least 1. `null` when fewer than 2
 * positions are discardable.
 */
internal fun tokenShiftPlan(length: Int, keep: Int, bos: Int, fraction: Float, maxKeep: Int): ShiftPlan? {
    val kept = keep.coerceAtMost(maxKeep).coerceAtLeast(bos)
    val left = length - kept
    if (left < 2) return null
    val discard = floor(left * fraction.toDouble()).toInt().coerceIn(1, left - 1)
    return ShiftPlan(kept, discard)
}

/** The positions [ContextShift] keeps for a [LlamaEngine.generate] prompt of [promptLength] tokens (before clamping). */
internal fun ContextShift.keepFor(promptLength: Int, bos: Int): Int =
    if (keepTokens == ContextShift.KEEP_PROMPT) promptLength else (keepTokens.toLong() + bos).coerceAtMost(Int.MAX_VALUE.toLong()).toInt()

/**
 * A chat conversation split for turn-aligned shifting (#290): the leading SYSTEM messages, the [exchanges] that may be
 * discarded (each a USER message plus the non-USER messages up to the next USER message; non-USER messages before the
 * first USER message form an exchange of their own), and the [current] turn, which is never discarded: the last USER
 * message and everything after it (the tool calls and TOOL results of an agent loop, an ASSISTANT message the chat
 * continues, #407). Without a USER message it is the last message, with the tool call and results it follows from.
 */
internal class ChatConversation(
    val system: List<ChatMessage>,
    val exchanges: List<List<ChatMessage>>,
    val current: List<ChatMessage>,
) {
    /** The conversation without its first [dropped] exchanges. */
    fun withoutFirst(dropped: Int): List<ChatMessage> = system + exchanges.drop(dropped).flatten() + current

    /** The messages of the first [dropped] exchanges. */
    fun firstExchanges(dropped: Int): List<ChatMessage> = exchanges.take(dropped).flatten()

    companion object {
        /**
         * Splits [messages] (valid for [LlamaEngine.chat]: non-empty, SYSTEM first, a USER or TOOL message last or an
         * ASSISTANT message to continue).
         */
        fun of(messages: List<ChatMessage>): ChatConversation {
            val firstOther = messages.indexOfFirst { it.role != ChatRole.SYSTEM }
            val lastUser = messages.indexOfLast { it.role == ChatRole.USER }
            val currentStart = if (lastUser >= 0) lastUser else lastWithToolCall(messages, firstOther)
            val body = messages.subList(firstOther, currentStart)
            val exchanges = mutableListOf<MutableList<ChatMessage>>()
            for (message in body) {
                if (message.role == ChatRole.USER || exchanges.isEmpty()) exchanges += mutableListOf<ChatMessage>()
                exchanges.last() += message
            }
            return ChatConversation(messages.subList(0, firstOther), exchanges, messages.subList(currentStart, messages.size))
        }

        /** The index of the last message, or of the tool call (from [first] on) whose results end or precede it. */
        private fun lastWithToolCall(messages: List<ChatMessage>, first: Int): Int {
            var start = messages.size - 1
            while (start > first && (messages[start].role == ChatRole.TOOL || messages[start - 1].role == ChatRole.TOOL)) start--
            return start
        }
    }
}

/**
 * The chat side of context shifting (#290), free of native calls so it can be tested with fakes: [measure] gives the
 * KV positions a rendered conversation needs (with the generation prompt), [tokens] its tokens (`null` when the
 * template fails or the conversation has media).
 */
internal class ChatHistoryTrimmer(
    private val measure: (List<ChatMessage>) -> Int,
    private val tokens: (List<ChatMessage>) -> IntArray?,
) {
    /** What [fit] kept: the conversation to render and the messages it dropped from the front. */
    class Fitted(val messages: List<ChatMessage>, val dropped: List<ChatMessage>)

    /**
     * Drops the fewest oldest exchanges of [conversation] when it needs `>= contextLength` positions, so that it needs
     * at most `contextLength - reserve`, `reserve = max(1, ceil(fraction * (contextLength - systemLength)))`, or all of
     * them. A binary search over the number dropped (shorter conversations need fewer positions), so a long history
     * costs `O(log n)` renderings.
     *
     * @throws InvalidInputException when the system messages and the current turn alone do not fit.
     */
    fun fit(conversation: ChatConversation, contextLength: Int, fraction: Float, systemLength: Int): Fitted {
        if (measure(conversation.withoutFirst(0)) < contextLength) return Fitted(conversation.withoutFirst(0), emptyList())
        val all = conversation.exchanges.size
        val minimal = measure(conversation.withoutFirst(all))
        if (minimal >= contextLength) {
            throw InvalidInputException(
                "system messages and the last user message (with any replies after it) need $minimal tokens; " +
                    "the context fits $contextLength",
            )
        }
        val target = contextLength - maxOf(1, ceil(fraction.toDouble() * (contextLength - systemLength)).toInt())
        var low = minOf(1, all)
        var high = all
        if (minimal <= target) {
            while (low < high) {
                val middle = (low + high) / 2
                if (measure(conversation.withoutFirst(middle)) <= target) high = middle else low = middle + 1
            }
        } else {
            low = all
        }
        return Fitted(conversation.withoutFirst(low), conversation.firstExchanges(low))
    }

    /** A turn-aligned shift: the [plan], the conversation the KV cache then holds, and the messages it discarded. */
    class Shift(val plan: ShiftPlan, val messages: List<ChatMessage>, val dropped: List<ChatMessage>)

    /**
     * The smallest number of leading exchanges of [conversation] whose removal turns [session] (`[0, length)`: the
     * rendered conversation followed by [reply], the tokens generated so far) into the rendering without them followed
     * by [reply], minus one contiguous block of at least `max(1, ceil(fraction * (length - keep)))` positions. `null`
     * when no number of exchanges does (a template that rewrites earlier turns, a single exchange, render failures).
     */
    fun shift(conversation: ChatConversation, session: IntArray, length: Int, reply: IntArray, fraction: Float): Shift? =
        (1..conversation.exchanges.size).firstNotNullOfOrNull { j ->
            tokens(conversation.withoutFirst(j))?.let { cut(it + reply, session, length, fraction) }?.let { plan ->
                Shift(plan, conversation.withoutFirst(j), conversation.firstExchanges(j))
            }
        }

    /**
     * The block whose removal turns [session] (`[0, length)`) into [full], if it frees at least
     * `max(1, ceil(fraction * (length - keep)))` positions.
     */
    private fun cut(full: IntArray, session: IntArray, length: Int, fraction: Float): ShiftPlan? {
        val discard = length - full.size
        var keep = 0
        while (keep < minOf(full.size, length) && session[keep] == full[keep]) keep++
        val needed = maxOf(1, ceil(fraction.toDouble() * (length - keep)).toInt())
        val matches = discard >= needed && (keep until full.size).all { session[it + discard] == full[it] }
        return if (matches) ShiftPlan(keep, discard) else null
    }
}
