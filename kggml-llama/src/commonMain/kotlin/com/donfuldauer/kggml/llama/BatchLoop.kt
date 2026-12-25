package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InferenceException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.StopReason
import com.donfuldauer.kggml.core.TokenEvent
import kotlin.concurrent.atomics.AtomicReference
import kotlin.concurrent.atomics.ExperimentalAtomicApi
import kotlinx.coroutines.channels.SendChannel
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.isActive

/**
 * The samplers of the generation in progress, each freed exactly once by [free]: the generation calls it when it ends,
 * the engine when it closes, and after a close the generation may resume off the engine thread.
 */
@OptIn(ExperimentalAtomicApi::class)
internal class ActiveSamplers {
    private val handles = AtomicReference<List<Long>>(emptyList())

    /** Creates a sampler of [params] for [model]; engine thread only. */
    fun create(bridge: NativeLlamaBridge, model: Long, params: RawSamplerParams): Long {
        val created = bridge.samplerCreate(model, params)
        bridge.check(created.status, "kggml_llama_sampler_create")
        handles.store(handles.load() + created.handle)
        return created.handle
    }

    fun free(bridge: NativeLlamaBridge) = handles.exchange(emptyList()).forEach { bridge.samplerFree(it) }
}

/**
 * One sequence of a [BatchLoop]: its prompt, its sampler's and emitter's state, and where it stands. [index] is both its
 * position in the call's prompts and its KV-cache sequence.
 */
internal class BatchSequence(val index: Int, out: SendChannel<BatchTokenEvent>, work: WorkClock) {
    val clock = GenerationClock(work)

    /** Every event of this sequence, into the flow's channel. */
    val sink = TokenSink { event, clock ->
        val timed = clock.complete(event)
        clock.waiting { out.send(BatchTokenEvent(index, timed)) }
    }

    /** The prompt's tokens; empty until the prompts are tokenized. */
    var prompt = IntArray(0)

    /** `null` until the prompt is accepted. */
    var emitter: TokenEmitter? = null

    /** Prompt tokens in the KV cache. */
    var evaluated = 0

    /** KV-cache cells only this sequence uses, those its prompt still needs included. */
    var cells = 0

    /** The last emitted token, not decoded yet, or [NONE]. */
    var pending = NONE

    /** The output of the last decode to sample from, or [NONE]. */
    var output = NONE

    /** The terminal event was sent. */
    var finished = false

    /** The whole prompt is in the KV cache; its first [shared] tokens, evaluated once for all, count for sequence 0. */
    fun promptEvaluated(shared: Int) = clock.promptEvaluated(if (index == 0) prompt.size else prompt.size - shared)

    companion object {
        /** No token / no output; both are never negative. */
        const val NONE = -1
    }
}

/**
 * The generation loop of [LlamaEngine.generateBatch] (#421): every step decodes one batch for all sequences and samples
 * each from its own output. Prompts are evaluated in the same batches, in the room the generating sequences leave, so a
 * short prompt starts answering while a long one is still being read.
 *
 * The sequences share the context's cells. A prefix common to all prompts is evaluated once, in sequence 0, and copied
 * (`kggml_llama_memory_seq_cp` shares the cells). The cells the prompts need are set aside first; when the free ones no
 * longer suffice for one token per generating sequence, those with the highest index stop with
 * [StopReason.CONTEXT_FULL], as does a sequence that reaches [TokenLoopHost.contextLength]. A finished sequence's cells
 * go to the others.
 */
internal class BatchLoop(
    private val host: TokenLoopHost,
    private val bridge: NativeLlamaBridge,
    private val sequences: List<BatchSequence>,
    private val batchSize: Int,
) {
    /** Cells no sequence uses or has set aside. */
    private var free = 0

    /** Tokens at the start of every prompt that are evaluated once. */
    private var shared = 0

    /**
     * Tokenizes [prompts], checks that they fit and creates a sampler per sequence in [samplers]; evaluates nothing.
     *
     * @throws InvalidInputException if a prompt has no tokens, or if together they leave no room for output.
     */
    fun prepare(prompts: List<String>, options: GenerationOptions, samplers: ActiveSamplers) {
        val tokens = HashMap<String, IntArray>()
        for (s in sequences) {
            s.prompt = tokens.getOrPut(prompts[s.index]) {
                bridge.tokenizeText(host.model, prompts[s.index], options.addSpecialTokens, options.parseSpecialTokens)
            }
            if (s.prompt.isEmpty()) throw InvalidInputException("prompts[${s.index}] produced no tokens")
        }
        shared = sharedPrefix(sequences.map { it.prompt })
        sequences.forEach { it.cells = it.prompt.size - shared }
        val needed = shared + sequences.sumOf { it.cells.toLong() }
        checkRoom(host, sequences, needed)
        free = host.contextCells - needed.toInt()
        for (s in sequences) {
            val own = options.forSequence(s.index)
            val sampler = samplers.create(bridge, host.model, own.toRaw())
            acceptPromptHistory(bridge, sampler, s.prompt, own)
            s.emitter = TokenEmitter(host, bridge, sampler, own, s.sink, s.clock)
        }
    }

    /** Generates until every sequence is finished. The KV cache must be empty. */
    suspend fun run() {
        evaluateShared()
        while (true) {
            for (s in sequences) if (s.output != BatchSequence.NONE) advance(s)
            if (sequences.all { it.finished }) return
            decode()
        }
    }

    /** Ends every unfinished sequence with [error]. */
    suspend fun fail(error: InferenceException) {
        for (s in sequences) if (!s.finished) fail(s, error)
    }

    private suspend fun fail(s: BatchSequence, error: InferenceException) {
        try {
            // As TokenLoop.run(): the tokens emitted before the error, unless nobody is left to read them.
            if (currentCoroutineContext().isActive && !host.engine.isClosed) s.emitter?.flush()
        } catch (_: InferenceCancelledException) {
            // The engine was closed while the token was delivered: `error` ends the sequence all the same.
        }
        s.finished = true
        s.sink.send(TokenEvent.Error(error), s.clock)
    }

    /** Evaluates the [shared] prefix in sequence 0 and gives it to the others. */
    private suspend fun evaluateShared() {
        if (shared == 0) return
        val whole = shared == sequences[0].prompt.size // then all prompts are the same: one output serves every sequence
        val status = bridge.decode(host.context, sequences[0].prompt, 0, shared, 0, 0, whole)
        host.engine.throwOnFailure(bridge, status, "kggml_llama_decode")
        for (s in sequences) {
            if (s.index > 0) bridge.check(bridge.memorySeqCopy(host.context, 0, s.index), "kggml_llama_memory_seq_cp")
            s.evaluated = shared
            if (whole) {
                s.output = 0
                s.promptEvaluated(shared)
            }
        }
    }

    /** Samples the next token of [s] and emits it; a failure that concerns only [s] ends only [s]. */
    private suspend fun advance(s: BatchSequence) {
        checkOpen()
        val emitter = checkNotNull(s.emitter)
        val output = s.output
        s.output = BatchSequence.NONE
        try {
            val sampled = bridge.samplerSample(emitter.sampler, host.context, output)
            bridge.check(sampled.status, "kggml_llama_sampler_sample")
            val reason = if (bridge.tokenIsEog(host.model, sampled.value)) {
                StopReason.END_OF_GENERATION
            } else {
                emitter.emit(sampled.value) ?: StopReason.MAX_TOKENS.takeIf { emitter.limitReached }
            }
            if (reason == null) s.pending = sampled.value else complete(s, reason)
        } catch (e: InferenceCancelledException) {
            throw e // closed or aborted: that ends every sequence
        } catch (e: InferenceException) {
            fail(s, e)
        }
    }

    private suspend fun complete(s: BatchSequence, reason: StopReason) {
        val emitter = checkNotNull(s.emitter)
        emitter.flush()
        s.finished = true
        emitter.end(TokenEvent.Completed(emitter.produced, reason))
        checkOpen()
    }

    /** Decodes the pending token of every generating sequence and as many prompt tokens as still fit in the batch. */
    private suspend fun decode() {
        checkOpen()
        sequences.forEach { if (it.finished) release(it) }
        val generating = fitting(sequences.filter { it.pending != BatchSequence.NONE })
        val batch = SequenceBatchBuilder(batchSize)
        for (s in generating) {
            s.output = batch.add(s.pending, s.index, output = true)
            s.pending = BatchSequence.NONE
            s.cells++
            free--
        }
        val prompted = sequences.filter { !it.finished && it.evaluated < it.prompt.size }
        for (s in prompted) {
            while (s.evaluated < s.prompt.size && !batch.isFull) {
                val last = s.evaluated == s.prompt.size - 1
                val output = batch.add(s.prompt[s.evaluated++], s.index, last)
                if (last) s.output = output
            }
        }
        if (batch.isEmpty) return // the context was too full for every remaining sequence
        currentCoroutineContext().ensureActive()
        host.engine.throwOnFailure(bridge, bridge.decodeBatch(host.context, batch.build()), "kggml_llama_decode_batch")
        for (s in prompted) if (s.evaluated == s.prompt.size) s.promptEvaluated(shared)
    }

    /** Those of [generating] that the free cells suffice for, after ending the others with [StopReason.CONTEXT_FULL]. */
    private suspend fun fitting(generating: List<BatchSequence>): List<BatchSequence> {
        val left = generating.toMutableList()
        while (true) {
            val s = left.firstOrNull { shared + it.cells >= host.contextLength }
                ?: left.lastOrNull().takeIf { left.size > free }
                ?: return left
            left.remove(s)
            s.pending = BatchSequence.NONE
            complete(s, StopReason.CONTEXT_FULL)
            release(s)
        }
    }

    /** Gives the cells of the finished [s] to the other sequences. */
    private fun release(s: BatchSequence) {
        if (s.cells == 0) return
        bridge.check(bridge.memorySeqRemove(host.context, s.index, 0, -1), "kggml_llama_memory_seq_rm")
        free += s.cells
        s.cells = 0
    }

    /**
     * While an event was delivered the engine thread was free: close() may have released every native handle, and an
     * abort may have come that no later decode would notice, if every sequence ends with the token it samples next.
     */
    private fun checkOpen() {
        if (host.engine.isClosed) throw InferenceCancelledException("LlamaEngine was closed during generation")
        if (bridge.abortRequested(host.context)) throw InferenceCancelledException("generation was aborted")
    }
}

/**
 * Checks that the [needed] cells of all prompts, and each prompt by itself, leave room for output.
 *
 * @throws InvalidInputException if they do not.
 */
private fun checkRoom(host: TokenLoopHost, sequences: List<BatchSequence>, needed: Long) {
    if (needed + sequences.size > host.contextCells) {
        throw InvalidInputException(
            "${sequences.size} prompt(s) need $needed tokens and one more each for output; the context they share " +
                "holds ${host.contextCells} (LlamaContextConfig.contextLength)",
        )
    }
    val long = sequences.firstOrNull { it.prompt.size >= host.contextLength } ?: return
    throw InvalidInputException(
        "prompts[${long.index}] is ${long.prompt.size} tokens; a sequence of this model fits ${host.contextLength} (incl. output)",
    )
}

/** Collects the tokens of one [RawSequenceBatch] of at most [capacity]. */
private class SequenceBatchBuilder(private val capacity: Int) {
    private val tokens = IntArray(capacity)
    private val sequences = IntArray(capacity)
    private val outputs = IntArray(capacity)
    private var size = 0
    private var outputCount = 0

    val isEmpty: Boolean get() = size == 0
    val isFull: Boolean get() = size == capacity

    /** Appends [token] to [sequence]; returns the number of its output, or [BatchSequence.NONE] without [output]. */
    fun add(token: Int, sequence: Int, output: Boolean): Int {
        tokens[size] = token
        sequences[size] = sequence
        outputs[size] = if (output) 1 else 0
        size++
        return if (output) outputCount++ else BatchSequence.NONE
    }

    fun build(): RawSequenceBatch = RawSequenceBatch(tokens.copyOf(size), sequences.copyOf(size), outputs.copyOf(size))
}

/** A shorter common prefix is not worth a decode of its own. */
internal const val MIN_SHARED_PREFIX: Int = 16

/**
 * How many tokens at the start of [prompts] to evaluate once for all: the whole prompt when they are all the same, else
 * their common prefix without the last token of any (whose logits its sequence needs), or `0` below [MIN_SHARED_PREFIX].
 */
internal fun sharedPrefix(prompts: List<IntArray>): Int {
    val first = prompts.first()
    val shortest = prompts.minOf { it.size }
    var common = 0
    while (common < shortest && prompts.all { it[common] == first[common] }) common++
    val identical = prompts.all { it.size == common }
    val usable = minOf(common, shortest - 1)
    return if (identical) common else usable.takeIf { it >= MIN_SHARED_PREFIX } ?: 0
}

/**
 * These options for sequence [index] of a batch: a fixed seed is advanced by [index] (wrapping after
 * [GenerationOptions.MAX_SEED]), so sequences with the same prompt differ and each can be repeated on its own.
 */
internal fun GenerationOptions.forSequence(index: Int): GenerationOptions =
    if (seed == null || index == 0) this else copy(seed = (seed + index) % (GenerationOptions.MAX_SEED + 1))
