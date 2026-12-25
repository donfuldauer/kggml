package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.InferenceException
import com.donfuldauer.kggml.core.StopReason
import com.donfuldauer.kggml.core.TokenEvent
import kotlinx.coroutines.channels.SendChannel
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.isActive

/**
 * Receives the events of one generation on the engine thread ([LlamaEngine.generate] and [LlamaEngine.chat]: the flow's
 * channel; [LlamaEngine.chatEvents]: the reply parser in front of it). [send] may suspend; while it does, the engine thread
 * is free and the engine may be closed.
 */
internal fun interface TokenSink {
    /**
     * Delivers [event] of the generation timed by [clock] (#413): the sink suspends on its collector only inside
     * [GenerationClock.waiting], and completes a [TokenEvent.Completed] with [GenerationClock.complete] once its own
     * work for it is done.
     */
    suspend fun send(event: TokenEvent, clock: GenerationClock)

    /** Releases what the sink holds natively, on the engine thread once the generation ended. */
    fun release() {}
}

/** The [TokenSink] of a plain generation ([LlamaEngine.generate], [LlamaEngine.chat]): every event as it is, into [out]. */
internal fun tokenEvents(out: SendChannel<TokenEvent>): TokenSink = TokenSink { event, clock ->
    val timed = clock.complete(event)
    clock.waiting { out.send(timed) }
}

/** What a [TokenLoop] reads and changes of its [LlamaEngine]; engine thread only. */
internal interface TokenLoopHost {
    /** The engine, for its closed state, its active backend and its native error mapping. */
    val engine: LlamaEngine
    val model: Long
    val context: Long

    /** The most tokens one sequence can have. */
    val contextLength: Int

    /** The tokens the context holds, of all sequences together: at least [contextLength]. */
    val contextCells: Int
    val session: SessionTokens
    val shifting: EngineContextShift
    val draft: LlamaDraft
    val logprobs: LogprobReader

    /** Drops the session's positions `>= length` (KV cache and history). */
    fun truncateSession(bridge: NativeLlamaBridge, length: Int)
}

/**
 * Samples, emits and decodes the tokens of one generation until a stop rule ends it (the generation loop of
 * [LlamaEngine.generate] and [LlamaEngine.chat]).
 *
 * With `speculate` (a draft model and a text prompt, #299) the last emitted token is not decoded at once but kept as
 * `pending`: the next [LlamaDraft.step] decodes it together with the draft's proposals and returns the target's samples,
 * which then go through the same per-token checks one by one. A step's outputs before its last are in the KV cache
 * already; a token among them that ends the generation drops itself and every later one, as plain decoding never
 * decodes such a token. Near the end of the context (no room for a draft) speculation stops for the rest of the
 * generation and `pending` is decoded the plain way, which also shifts the context or reports
 * [StopReason.CONTEXT_FULL] as without a draft.
 */
internal class TokenLoop(
    private val host: TokenLoopHost,
    private val bridge: NativeLlamaBridge,
    private val emitter: TokenEmitter,
    private val options: GenerationOptions,
    private val shift: GenerationShift?,
    speculate: Boolean,
) {
    private val one = IntArray(1)
    private var speculating = speculate

    /** The last emitted token, not decoded yet (speculating only). */
    private var pending = NO_TOKEN

    /** Outputs of the last step: `draft.out[next until queued]` are still to emit. */
    private var queued = 0
    private var next = 0

    /** The session length before the last step. */
    private var stepBase = 0

    /** The current token's log-probability record of its sampling call. */
    private var record = 0

    /** The current token's output index in the last step, `-1` for a plain sample. */
    private var stepIndex = -1

    /**
     * Runs the loop; the last event it sends is [TokenEvent.Completed]. Throws [InferenceException]s, after sending the
     * token the [emitter] holds (as at completion, its incomplete bytes flushed as U+FFFD), so the caller sees every
     * token emitted before the error, as before tokens were held. Not on cancellation, nor once the engine is closed.
     */
    suspend fun run() {
        try {
            while (true) {
                currentCoroutineContext().ensureActive()
                val reason = if (emitter.limitReached) StopReason.MAX_TOKENS else produce()
                if (reason != null) {
                    emitter.flush()
                    return emitter.end(TokenEvent.Completed(emitter.produced, reason))
                }
            }
        } catch (e: InferenceException) {
            if (currentCoroutineContext().isActive && !host.engine.isClosed) emitter.flush()
            throw e
        }
    }

    /** Takes, emits and commits one token; returns the reason to stop, if any. */
    private suspend fun produce(): StopReason? {
        val token = takeToken() ?: return StopReason.CONTEXT_FULL
        val inCache = stepIndex in 0 until queued - 1
        val stop = if (bridge.tokenIsEog(host.model, token)) StopReason.END_OF_GENERATION else emitter.emit(token, record)
        return when {
            stop != null -> stopAt(inCache, stop)
            inCache -> null // decoded by its step
            speculating -> null.also { pending = token }
            else -> decodeOrStop(token)
        }
    }

    /** [reason], after dropping the current token and the later ones of its step from the session when it holds them. */
    private fun stopAt(inCache: Boolean, reason: StopReason): StopReason {
        if (inCache) host.truncateSession(bridge, stepBase + 1 + stepIndex)
        return reason
    }

    /** The next token: queued from the last step, from a new step, or sampled; `null` when the context is full. */
    private suspend fun takeToken(): Int? {
        record = 0
        stepIndex = -1
        return when {
            next < queued -> {
                stepIndex = next++
                record = stepIndex
                host.draft.out[stepIndex]
            }
            pending != NO_TOKEN && host.session.length + DRAFT_ROOM <= host.contextLength -> step()
            else -> sample()
        }
    }

    /** One speculative step from [pending]: appends what it decoded to the session and returns its first output. */
    private suspend fun step(): Int {
        val session = host.session
        val maxOut = if (options.maxTokens == GenerationOptions.UNLIMITED) host.draft.out.size else options.maxTokens - emitter.produced
        val result = host.draft.step(bridge, emitter.sampler, RawStepRequest(pending, session.length, maxOut))
        host.engine.throwOnFailure(bridge, result.status, "kggml_llama_speculative_step") // the caches are as before
        stepBase = session.length
        one[0] = pending
        // pending and the accepted drafts are in the KV cache now (a shifting chat records its decoded reply)
        for (decoded in listOfNotNull(session, shift?.reply)) {
            decoded.append(one, 0, 1)
            decoded.append(host.draft.out, 0, result.count - 1)
        }
        pending = NO_TOKEN
        queued = result.count
        next = 1
        stepIndex = 0
        return host.draft.out[0]
    }

    /** A plain sample, after decoding [pending] the plain way (speculation then stops); `null` when the context is full. */
    private suspend fun sample(): Int? {
        if (pending != NO_TOKEN) {
            speculating = false
            val token = pending
            pending = NO_TOKEN
            if (decodeOrStop(token) != null) return null
        }
        val sampled = bridge.samplerSample(emitter.sampler, host.context)
        bridge.check(sampled.status, "kggml_llama_sampler_sample")
        return sampled.value
    }

    /**
     * Decodes [token] at the end of the session (shifting the context as [shift] allows) and returns `null`, or
     * [StopReason.CONTEXT_FULL] when the context stays full; throws for a failed decode. The last requested token is
     * decoded only for the next prompt's prefix reuse: it never shifts, and without room for it the reason is
     * [StopReason.MAX_TOKENS].
     */
    private suspend fun decodeOrStop(token: Int): StopReason? {
        one[0] = token
        val engine = host.engine
        val last = emitter.limitReached
        var failure: InferenceException? = null
        // The diagnostic is read before decodeNext's cleanup replaces it (#387).
        val status = host.shifting.decodeNext(one, shift.takeUnless { last }, host.contextLength) {
            failure = bridge.nativeError(it, "kggml_llama_decode", engine.activeBackend)
        }
        if (status == LlamaStatus.BUFFER_TOO_SMALL) return if (last) StopReason.MAX_TOKENS else StopReason.CONTEXT_FULL
        if (status != LlamaStatus.OK) {
            val _ = runCatching { host.truncateSession(bridge, host.session.length) } // best effort: `failure` is reported
            engine.throwNativeError(status, failure ?: bridge.nativeError(status, "kggml_llama_decode", engine.activeBackend))
        }
        return null
    }

    private companion object {
        /** No pending token; token ids are never negative. */
        const val NO_TOKEN = -1

        /** Free positions a speculative step needs: the pending token, at least one draft and llama.cpp's spare one. */
        const val DRAFT_ROOM = 3
    }
}
