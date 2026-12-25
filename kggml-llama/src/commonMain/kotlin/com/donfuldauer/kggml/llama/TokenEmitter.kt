package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.StopReason
import com.donfuldauer.kggml.core.TokenEvent

/**
 * Turns the sampled tokens of one generation into its events, for a [TokenLoop] and for each sequence of a [BatchLoop]:
 * their text (complete UTF-8 characters), log-probabilities, count and the text-based stop rules. Engine thread only.
 */
internal class TokenEmitter(
    private val host: TokenLoopHost,
    private val bridge: NativeLlamaBridge,
    /** The sampler of the generation, which holds the log-probability records. */
    val sampler: Long,
    private val options: GenerationOptions,
    private val out: TokenSink,
    private val clock: GenerationClock,
) {
    private val decoder = Utf8StreamDecoder()
    private val text = StringBuilder()
    private val maxStop = options.stopSequences.maxOfOrNull { it.length } ?: 0

    /** Tokens emitted so far. */
    var produced = 0
        private set

    /**
     * The last token, when its piece left bytes in [decoder]: sent before the next token or, when the generation ends
     * first, with those bytes flushed into its text (U+FFFD), so no bytes are dropped and the [TokenEvent.Token] texts
     * still concatenate to the generated text.
     */
    private var held: TokenEvent.Token? = null

    /** `true` once [GenerationOptions.maxTokens] tokens were produced. */
    val limitReached: Boolean get() = options.maxTokens != GenerationOptions.UNLIMITED && produced >= options.maxTokens

    /**
     * Sends [token] (after the [held] one; holds it instead while its piece leaves bytes in the decoder); returns
     * [StopReason.STOP_SEQUENCE] when it completes a stop sequence. [record] is its log-probability record in the last
     * sampling call.
     */
    suspend fun emit(token: Int, record: Int = 0): StopReason? {
        val pieceText = decoder.decode(bridge.piece(host.model, token, options.renderSpecialTokens))
        val event = TokenEvent.Token(
            produced,
            token,
            pieceText,
            host.logprobs.readIfRequested(bridge, host.model, sampler, options, record),
        )
        clock.tokenEmitted()
        produced++
        held?.let { send(it) }
        if (decoder.pendingBytes > 0) held = event else send(event)
        return if (completesStopSequence(pieceText)) StopReason.STOP_SEQUENCE else null
    }

    /** Sends the [held] token, if any, with the decoder's incomplete bytes flushed into its text (U+FFFD). */
    suspend fun flush() {
        held?.let { send(it.copy(text = it.text + decoder.flush())) }
    }

    /** Sends the terminal [event], as it is. */
    suspend fun end(event: TokenEvent) = out.send(event, clock)

    /** Sends [event] (clearing [held]); throws if the engine was closed meanwhile. */
    private suspend fun send(event: TokenEvent.Token) {
        held = null
        out.send(event, clock)
        // While `send` was suspended the engine thread was free: close() may have released every native handle.
        if (host.engine.isClosed) throw InferenceCancelledException("LlamaEngine was closed during generation")
    }

    /** `true` once the generated text ends with one of the stop sequences ([pieceText] is the newest piece). */
    private fun completesStopSequence(pieceText: String): Boolean {
        if (maxStop == 0) return false
        val searchFrom = maxOf(0, text.length - maxStop + 1)
        text.append(pieceText)
        val stopped = options.stopSequences.any { text.indexOf(it, searchFrom) >= 0 }
        if (text.length > STOP_WINDOW + maxStop) text.deleteRange(0, text.length - maxStop)
        return stopped
    }

    private companion object {
        const val STOP_WINDOW = 4096
    }
}
