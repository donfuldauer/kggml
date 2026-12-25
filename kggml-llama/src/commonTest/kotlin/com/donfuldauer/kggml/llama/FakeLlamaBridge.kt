package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.SerialDispatcherFactory
import com.donfuldauer.kggml.runtime.BackendDiagnostics
import com.donfuldauer.kggml.testing.ConcurrentLog
import com.donfuldauer.kggml.testing.ConcurrentSet
import com.donfuldauer.kggml.testing.FakeBackendDiagnostics
import com.donfuldauer.kggml.testing.NativeWorkGate
import com.donfuldauer.kggml.testing.update
import kotlin.concurrent.atomics.AtomicInt
import kotlin.concurrent.atomics.AtomicReference
import kotlin.concurrent.atomics.plusAssign
import kotlin.time.TimeSource

/** Opens a [LlamaEngine] on [bridge]: the common entry point of the engine tests. */
internal suspend fun openTestEngine(
    bridge: NativeLlamaBridge,
    config: BackendConfig = BackendConfig.CPU,
    available: Set<ComputeBackend> = setOf(ComputeBackend.CPU_ONLY),
    contextConfig: LlamaContextConfig = LlamaContextConfig(contextLength = 64, batchSize = 8),
    options: LlamaEngineOptions = LlamaEngineOptions(),
    dispatcherFactory: SerialDispatcherFactory = SerialDispatcherFactory.Default,
    autoPolicy: LlamaAutoPolicy = LlamaAutoPolicy.BEST_AVAILABLE,
    diagnostics: BackendDiagnostics = FakeBackendDiagnostics(),
    kvCache: KvCacheConfig = KvCacheConfig.DEFAULT,
    timeSource: TimeSource = TimeSource.Monotonic,
): LlamaEngine = LlamaEngine.open(
    "/models/tiny.gguf",
    config,
    contextConfig,
    options,
    LlamaBridgeHolder { bridge },
    { available },
    dispatcherFactory,
    autoPolicy,
    diagnostics,
    kvCache,
    timeSource,
)

internal data class TokenizeCall(val prompt: String, val media: List<RawMedia>, val addSpecial: Boolean, val parseSpecial: Boolean)

internal data class EvalCall(val context: Long, val chunks: Long, val nPast: Int, val logitsLast: Boolean)

internal data class TextTokenizeCall(val text: String, val addSpecial: Boolean, val parseSpecial: Boolean)

internal data class TemplateInitCall(val model: Long, val source: String?, val kind: Int)

internal data class ApplyCall(
    val template: Long,
    val roles: List<Int>,
    val contents: List<String>,
    val addGenerationPrompt: Boolean,
    val enableThinking: Int,
    val variablesJson: String?,
    val generation: Int = LlamaChatAbi.GENERATION_PROMPT,
    val reasonings: List<String?> = emptyList(),
) {
    /** Whether the call continues its final ASSISTANT message (prefill, #407). */
    val continues: Boolean get() = generation == LlamaChatAbi.GENERATION_CONTINUE

    /** Each message as the fake template renders it, `<role><think>reasoning</think>content</role>`, but the continued one. */
    fun renderedTurns(roleNames: Map<Int, String>): List<String> = (0 until if (continues) roles.size - 1 else roles.size).map { i ->
        val name = roleNames.getValue(roles[i])
        "<$name>${reasonings[i]?.let { "<think>$it</think>" }.orEmpty()}${contents[i]}</$name>"
    }

    companion object {
        /** The call [request] makes to [template], decoded. */
        fun of(template: Long, request: RawChatRequest): ApplyCall = ApplyCall(
            template,
            request.roles.toList(),
            request.contents.map { it.decodeToString() },
            request.addGenerationPrompt,
            request.enableThinking,
            request.variablesJson?.decodeToString(),
            request.generation,
            request.reasonings.map { it?.decodeToString() },
        )
    }
}

internal data class ScoreCall(
    val context: Long,
    val tokens: List<Int>,
    val seqId: Int,
    val firstScored: Int,
    val topK: Int,
    val queries: List<Int>,
    val queriesPerRow: Int,
)

/** The fake's log-probability of [token] in score row [row]: highest for ids with `(token + row) % 5 == 0`. */
internal fun fakeLogProbability(row: Int, token: Int): Float = -0.5f - ((token + row) % 5)

internal data class ShiftCall(val context: Long, val seqId: Int, val keep: Int, val discard: Int)

/** One `speculativeStep`: its arguments, the drafted count and the sampled outputs. */
internal data class StepCall(val pending: Int, val nPast: Int, val nMaxOut: Int, val drafted: Int, val outputs: List<Int>)

internal data class DecodeCall(val context: Long, val tokens: List<Int>, val pos0: Int, val seqId: Int, val logitsLast: Boolean)

/**
 * Deterministic in-memory stand-in for the llama.cpp ABI.
 *
 * - Vocabulary: `BOS` = 1, `EOS` = 2, and token `b + BYTE_BASE` is the single byte `b` (so any UTF-8 text round-trips).
 * - Each context tracks the KV-cache length of sequence 0 and *validates* that decodes continue it contiguously,
 *   which checks the engine's session bookkeeping.
 * - Samplers emit [script] in order, then [EOS]. With `topLogprobs = n`, sample `i` reports logprob
 *   `-(i + 1) / 10` and the alternatives `a`, `b`, ... (byte tokens) with logprobs `-1/10`, `-2/10`, ... ([logprobsOf]).
 * - Projectors (`mtmd`) turn every image marker into [IMAGE_TOKENS] positions and every audio clip into [AUDIO_TOKENS]
 *   per started 30 s of audio at [AUDIO_RATE]; encoded images must start with [IMAGE_MAGIC] and encoded audio with
 *   [AUDIO_MAGIC] to "decode", and a clip shorter than 2 samples at [AUDIO_RATE] fails. Chunks are tracked like every
 *   other handle.
 * - Chat templates: a model has [chatTemplate] (`null` = none). Every template renders
 *   `<role>content</role>` per message plus `<assistant>` for the generation prompt, prefixed with the template's
 *   name in brackets unless it is the model's own (e.g. `[chatml]`). A source containing `{% bad` fails to parse,
 *   a `kind` BUILTIN source must be in [BUILTINS], and [applyStatus] / [applyError] inject render failures.
 *   [renderOrder] reorders (or drops / repeats) the rendered messages.
 * - Every handle is tracked so tests can assert that everything is freed exactly once, samplers / contexts first.
 */
internal class FakeLlamaBridge(
    var script: List<Int> = emptyList(),
    val contextSize: Int = 64,
    val vocab: Int = 300,
    val embd: Int = 4,
    val layers: Int = 1,
    /** Status returned by modelLoad per requested backend kind (default OK). */
    val loadStatus: (backendKind: Int) -> Int = { LlamaStatus.OK },
    /** Status returned by contextCreate per backend kind of the model (default OK; e.g. a failed GPU warm-up). */
    val contextStatus: (backendKind: Int) -> Int = { LlamaStatus.OK },
    /** Status returned by samplerCreate (e.g. INVALID_ARGUMENT for a bad grammar). */
    var samplerStatus: Int = LlamaStatus.OK,
    /** Invoked inside every decode before it completes (may block, e.g. until an abort is requested). */
    var onDecode: (FakeLlamaBridge, Long, Int) -> Int = { _, _, _ -> LlamaStatus.OK },
    /** Status returned by mtmdInit per requested backend kind (default OK; e.g. a GPU refusing the projector, #276). */
    val projectorStatus: (backendKind: Int) -> Int = { LlamaStatus.OK },
    /** Whether a loaded projector reports vision input. */
    var projectorVision: Boolean = true,
    /** Whether a loaded projector reports (regular) audio input, at [AUDIO_RATE]. */
    var projectorAudio: Boolean = false,
    /** Whether the multimodal add-on counts as installed (#450): without it projectors fail before the model loads. */
    var multimodalInstalled: Boolean = true,
    /** Invoked inside every multimodal eval after the chunks landed in the KV cache (may fail it). */
    var onEval: (FakeLlamaBridge, Long) -> Int = { _, _ -> LlamaStatus.OK },
    /** The model's `tokenizer.chat_template` (`null` = the GGUF has none). */
    var chatTemplate: String? = FAKE_TEMPLATE,
    /** Status of every chat-template render (e.g. INVALID_ARGUMENT for a template's `raise_exception`). */
    var applyStatus: Int = LlamaStatus.OK,
    var applyError: String = "Conversation roles must alternate user/assistant",
    /** Rewrites the message contents a template renders, in the order it renders them (e.g. reversed, like a Jinja loop). */
    var renderOrder: (List<String>) -> List<String> = { it },
    /** What `kggml_llama_context_can_shift` reports (#290). */
    var canShift: Boolean = true,
    /** Status of every `kggml_llama_memory_seq_shift` (failure injection). */
    var shiftStatus: Int = LlamaStatus.OK,
    /**
     * `false` models a recurrent / hybrid memory (#388): `kggml_llama_memory_seq_rm` refuses to remove the end of a
     * sequence (`0 < p0 <` its length) with INVALID_ARGUMENT, changing nothing.
     */
    var partialRemoval: Boolean = true,
) : NativeLlamaBridge {
    /** Statuses the next decodes return, one each, instead of evaluating (e.g. BUFFER_TOO_SMALL: "no free KV slot"). */
    val decodeStatusQueue = ArrayDeque<Int>()

    /** The native diagnostic a decode answered from [decodeStatusQueue] leaves (`null`: unchanged). */
    var queuedDecodeError: String? = null

    /** Invoked on the engine thread inside every `clearAbort` (e.g. to hold it right before the abort is armed). */
    var onClearAbort: () -> Unit = {}

    /** Status of `loraLoad` per adapter path (OK by default); a failure sets [lastErrorText] to "bad lora <path>". */
    var loraStatus: (path: String) -> Int = { LlamaStatus.OK }

    /** Identity `loraInfo` reports per adapter path (by default the path without its directory, hashed). */
    var loraIdentity: (path: String) -> Long = { path -> path.substringAfterLast('/').hashCode().toLong() }

    /** Status of `contextSetLoras` per context (OK by default); a failure leaves the context's adapters unchanged. */
    var setLorasStatus: (context: Long) -> Int = { LlamaStatus.OK }

    /** Status of `speculativeCreate` (OK by default); a failure sets [lastErrorText] to [speculativeError]. */
    var speculativeStatus: Int = LlamaStatus.OK
    var speculativeError: String = "draft model vocabulary is incompatible with the target: the text of token 260 differs"

    /** How many of a step's `k` drafts the target accepts (`k` = all by default); `step` counts the steps from 0. */
    var acceptDrafts: (step: Int, k: Int) -> Int = { _, k -> k }

    /** Statuses the next `speculativeStep`s return, one each, instead of stepping (the caches stay as they were). */
    val stepStatusQueue = ArrayDeque<Int>()

    /** Status of every `speculativeSync` (OK by default). */
    var syncStatus: Int = LlamaStatus.OK

    /** Every `speculativeSync`: the history handed over. */
    val syncs = ConcurrentLog<List<Int>>()
    val steps = ConcurrentLog<StepCall>()
    private val specLinks = HashMap<Long, Pair<Long, Long>>() // spec -> (target, draft)
    private val specMaxDraft = HashMap<Long, Int>()
    private val samplerRecords = HashMap<Long, IntRange>() // the sample indices of the last sampling call

    private val loraPaths = HashMap<Long, String>()
    private val contextLoras = HashMap<Long, List<Long>>()

    /** Paths passed to `loraLoad`, in order. */
    val loraLoads = ConcurrentLog<String>()

    /** Every `contextSetLoras` call: the context and its (adapter path, scale) pairs. */
    val loraSets = ConcurrentLog<Pair<Long, List<Pair<String, Float>>>>()

    private val nextHandle = AtomicInt(1000)
    private val liveRef = AtomicReference<Map<Long, String>>(emptyMap())
    private val aborts = ConcurrentSet<Long>()
    private val kv = HashMap<Long, Int>()

    // ---- several sequences (#421) ----

    /** The cells of each sequence per context, by id: copied sequences share them. */
    private val cells = HashMap<Long, HashMap<Int, List<Int>>>()
    private var nextCell = 0

    /** The outputs of the last decode per context. */
    private val outputs = HashMap<Long, Int>()

    /** The script of the `n`-th sampler created (from 0); [script] by default. */
    var scriptOf: (sampler: Int) -> List<Int> = { script }

    /** Status of sample `i` of the `n`-th sampler (OK by default); a failure sets [lastErrorText] to "no admissible token". */
    var sampleStatus: (sampler: Int, i: Int) -> Int = { _, _ -> LlamaStatus.OK }
    private val samplerNumber = HashMap<Long, Int>()

    /** Every `decodeBatch`, as (sequence, token, output) entries. */
    val batches = ConcurrentLog<List<Triple<Int, Int, Boolean>>>()
    val copies = ConcurrentLog<Pair<Int, Int>>()

    /** (sampler number, output) of every sample taken from a numbered output. */
    val samples = ConcurrentLog<Pair<Int, Int>>()

    /** Cells of [context] any sequence uses. */
    fun usedCells(context: Long): Int = cells[context].orEmpty().values.flatten().toSet().size

    private fun setSequence(context: Long, seqId: Int, length: Int) {
        val sequences = cells.getOrPut(context) { HashMap() }
        val held = sequences[seqId].orEmpty()
        sequences[seqId] = held.take(length) + List(maxOf(0, length - held.size)) { nextCell++ }
        if (seqId == 0) kv[context] = length
    }

    override fun decodeBatch(context: Long, batch: RawSequenceBatch): Int {
        checkLive(context, "context")
        val maxSequences = contexts.items.last { !it.embeddings }.maxSequences
        check(batch.sequences.all { it in 0 until maxSequences }) { "sequence out of range" }
        batches.add(batch.tokens.indices.map { Triple(batch.sequences[it], batch.tokens[it], batch.outputs[it] != 0) })
        outputs[context] = 0
        if (abortRequested(context)) return LlamaStatus.CANCELLED
        if (usedCells(context) + batch.tokens.size > contextSize) return LlamaStatus.BUFFER_TOO_SMALL
        decodeStatusQueue.removeFirstOrNull()?.let { return it }
        for ((seqId, tokens) in batch.sequences.toList().groupingBy { it }.eachCount()) {
            setSequence(context, seqId, cells[context]?.get(seqId).orEmpty().size + tokens)
        }
        outputs[context] = batch.outputs.sum()
        return gate.run({ abortRequested(context) }) {
            val hook = onDecode(this, context, 0)
            if (hook == LlamaStatus.OK && abortRequested(context)) LlamaStatus.CANCELLED else hook
        }
    }

    override fun memorySeqCopy(context: Long, from: Int, to: Int): Int {
        checkLive(context, "context")
        copies.add(from to to)
        val sequences = cells.getOrPut(context) { HashMap() }
        sequences[to] = sequences[from].orEmpty()
        return LlamaStatus.OK
    }

    /** Invoked by every [tokenize]. */
    var onTokenize: () -> Unit = {}

    /** Invoked by every [embeddings] read, i.e. between the decodes of `embed(texts)`. */
    var onEmbeddings: () -> Unit = {}

    /** The [embedBatch] calls, as the token lists of their sequences. */
    val embedBatches = ConcurrentLog<List<List<Int>>>()
    private val sequenceLengths = HashMap<Long, IntArray>()
    private val samplerPos = HashMap<Long, Int>()
    private val samplerTop = HashMap<Long, Int>()
    private val chunkPositions = HashMap<Long, Pair<Int, Int>>() // positions, images
    private val templatePrefixes = HashMap<Long, String>()

    val loads = ConcurrentLog<Pair<String, RawModelParams>>()
    val contexts = ConcurrentLog<RawContextParams>()
    val samplers = ConcurrentLog<RawSamplerParams>()
    val decodes = ConcurrentLog<DecodeCall>()
    val scores = ConcurrentLog<ScoreCall>()
    val shifts = ConcurrentLog<ShiftCall>()
    val frees = ConcurrentLog<String>()
    val accepted = ConcurrentLog<Pair<Int, Boolean>>()

    /** Every `samplerAcceptTokens` call: the accepted slice and `applyGrammar` (its tokens are in [accepted] too). */
    val acceptCalls = ConcurrentLog<Pair<List<Int>, Boolean>>()

    /** Token ids passed to `tokenToPiece`, in order. */
    val pieces = ConcurrentLog<Int>()
    val projectors = ConcurrentLog<Pair<String, RawMtmdParams>>()
    val tokenizes = ConcurrentLog<TokenizeCall>()
    val evals = ConcurrentLog<EvalCall>()
    val textTokenizes = ConcurrentLog<TextTokenizeCall>()
    val templateInits = ConcurrentLog<TemplateInitCall>()
    val applies = ConcurrentLog<ApplyCall>()
    val clears = AtomicInt(0)

    /** `p0` of every `kggml_llama_memory_seq_rm`, refused ones included. */
    val seqRemoves = ConcurrentLog<Int>()
    var lastErrorText = ""

    /** Every decode passes through it after its batch landed in the KV cache (call counts, blocking until aborted). */
    val gate = NativeWorkGate()

    /** Live handles by kind ("model", "context", "sampler"). */
    val live: Map<Long, String> get() = liveRef.load()

    fun kvLength(context: Long): Int = kv[context] ?: 0

    fun alloc(kind: String): Long {
        val h = nextHandle.addAndFetch(1).toLong()
        liveRef.update { it + (h to kind) }
        return h
    }

    fun release(h: Long, kind: String) {
        if (h == 0L) return
        val m = liveRef.load()
        check(m[h] == kind) { "freeing $kind $h which is not live (${m[h]})" }
        if (kind == "model") check(m.values.none { it != "model" }) { "model freed before its children" }
        if (kind == "mtmd") check(m.values.none { it == "chunks" }) { "projector freed before its chunks" }
        if (kind == "context") check(specLinks.values.none { (t, d) -> h == t || h == d }) { "context freed before its speculative object" }
        if (kind == "lora") {
            check(contextLoras.none { (ctx, set) -> m[ctx] == "context" && h in set }) { "lora freed while set on a live context" }
        }
        liveRef.update { it - h }
        frees.add(kind)
    }

    fun checkLive(h: Long, kind: String) = check(live[h] == kind) { "$kind $h is not live" }

    override fun moduleVersion(): String = "1.0.0"
    override fun upstreamVersion(): String = "b12816"
    override fun upstreamCommit(): String = "7b74cb92d67384373e87512f4ffd2dbef756b944"
    override fun systemInfo(): String = "FAKE"
    override fun statusName(status: Int): String = "STATUS_$status"
    override fun lastError(): String = lastErrorText

    override fun modelLoad(path: String, params: RawModelParams): RawHandleResult {
        loads.add(path to params)
        val status = if ("missing" in path) LlamaStatus.MODEL_LOAD_FAILED else loadStatus(params.backend)
        if (status != LlamaStatus.OK) {
            lastErrorText = "cannot load $path"
            return RawHandleResult(status, 0L)
        }
        return RawHandleResult(LlamaStatus.OK, alloc("model"))
    }

    override fun modelFree(model: Long) = release(model, "model")

    override fun loraLoad(model: Long, path: String): RawHandleResult {
        checkLive(model, "model")
        loraLoads.add(path)
        val status = loraStatus(path)
        if (status != LlamaStatus.OK) {
            lastErrorText = "bad lora $path"
            return RawHandleResult(status, 0L)
        }
        val h = alloc("lora")
        loraPaths[h] = path
        return RawHandleResult(LlamaStatus.OK, h)
    }

    override fun loraFree(lora: Long) = release(lora, "lora")

    override fun loraInfo(lora: Long): RawLoraInfo {
        checkLive(lora, "lora")
        return RawLoraInfo(LlamaStatus.OK, loraIdentity(loraPaths.getValue(lora)), 2048L, 8f)
    }

    override fun contextSetLoras(context: Long, loras: LongArray, scales: FloatArray): Int {
        checkLive(context, "context")
        check(loras.size == scales.size) { "loras / scales size mismatch" }
        loras.forEach { checkLive(it, "lora") }
        setLorasStatus(context).takeIf { it != LlamaStatus.OK }?.let { status ->
            lastErrorText = "cannot set loras on $context"
            return status
        }
        contextLoras[context] = loras.toList()
        loraSets.add(context to loras.indices.map { loraPaths.getValue(loras[it]) to scales[it] })
        return LlamaStatus.OK
    }

    override fun speculativeCreate(target: Long, draft: Long, maxDraft: Int, minProbability: Float): RawHandleResult {
        checkLive(target, "context")
        checkLive(draft, "context")
        if (speculativeStatus != LlamaStatus.OK) {
            lastErrorText = speculativeError
            return RawHandleResult(speculativeStatus, 0L)
        }
        val h = alloc("speculative")
        specLinks[h] = target to draft
        specMaxDraft[h] = maxDraft
        return RawHandleResult(LlamaStatus.OK, h)
    }

    override fun speculativeFree(spec: Long) {
        release(spec, "speculative")
        specLinks.remove(spec)
    }

    override fun speculativeSync(spec: Long, tokens: IntArray, count: Int): Int {
        checkLive(spec, "speculative")
        syncs.add(tokens.copyOf(count).toList())
        val target = specLinks.getValue(spec).first
        check(count == kvLength(target)) { "sync of $count tokens but the target holds ${kvLength(target)}" }
        return syncStatus
    }

    /**
     * Drafts `k = min(maxDraft, nMaxOut - 1, contextSize - nPast - 2)` tokens, accepts [acceptDrafts] of them and samples
     * the outputs from [script] (stopping at [EOS], like the native verification), checking that the target holds
     * exactly `nPast` positions.
     */
    override fun speculativeStep(spec: Long, sampler: Long, request: RawStepRequest, out: IntArray): RawStepResult {
        val (pending, nPast, nMaxOut) = request
        checkLive(spec, "speculative")
        checkLive(sampler, "sampler")
        val target = specLinks.getValue(spec).first
        check(nPast == kvLength(target)) { "step at $nPast but the KV cache holds ${kvLength(target)}" }
        check(nMaxOut >= 1 && out.size >= LlamaDraftModel.MAX_DRAFT_TOKENS + 1) { "nMaxOut $nMaxOut, capacity ${out.size}" }
        check(pending >= 0) { "pending $pending" }
        if (abortRequested(target)) return RawStepResult(LlamaStatus.CANCELLED)
        stepStatusQueue.removeFirstOrNull()?.let { status ->
            lastErrorText = "step failed"
            return RawStepResult(status)
        }
        val k = minOf(specMaxDraft.getValue(spec), nMaxOut - 1, contextSize - nPast - 2).coerceAtLeast(0)
        val accept = acceptDrafts(steps.items.size, k).coerceIn(0, k)
        val gated = gate.run({ abortRequested(target) }) {
            val hook = onDecode(this, target, nPast)
            when {
                hook != LlamaStatus.OK -> hook
                abortRequested(target) -> LlamaStatus.CANCELLED
                else -> LlamaStatus.OK
            }
        }
        if (gated != LlamaStatus.OK) return RawStepResult(gated)
        val first = samplerPos.getValue(sampler)
        var count = 0
        for (i in 0..accept) {
            val token = script.getOrElse(first + i) { EOS }
            out[i] = token
            count = i + 1
            if (token == EOS) break
        }
        samplerPos[sampler] = first + count
        samplerRecords[sampler] = first until first + count
        kv[target] = nPast + count // pending and the accepted drafts
        steps.add(StepCall(pending, nPast, nMaxOut, k, out.copyOf(count).toList()))
        return RawStepResult(LlamaStatus.OK, count, k)
    }

    override fun modelInfo(model: Long): RawModelInfo {
        checkLive(model, "model")
        return RawModelInfo(
            status = LlamaStatus.OK, vocabularySize = vocab, trainContextLength = 512, embeddingSize = embd,
            layerCount = layers, hasDecoder = true, backend = loads.items.last().second.backend,
            usesGpu = loads.items.last().second.backend != LlamaBackendKind.CPU, bos = BOS, eos = EOS,
            sizeBytes = 1234, parameterCount = 99,
        )
    }

    override fun modelDescription(model: Long): String = "fake 1B F32"

    override fun tokenIsEog(model: Long, token: Int): Boolean = token == EOS

    override fun tokenize(model: Long, utf8: ByteArray, addSpecial: Boolean, parseSpecial: Boolean): RawTokensResult {
        checkLive(model, "model")
        onTokenize()
        textTokenizes.add(TextTokenizeCall(utf8.decodeToString(), addSpecial, parseSpecial))
        val body = utf8.map { (it.toInt() and 0xFF) + BYTE_BASE }
        return RawTokensResult(LlamaStatus.OK, (if (addSpecial) listOf(BOS) + body else body).toIntArray())
    }

    override fun tokenToPiece(model: Long, token: Int, special: Boolean): RawBytesResult {
        pieces.add(token)
        return tokenPiece(token, special)
    }

    private fun tokenPiece(token: Int, special: Boolean): RawBytesResult = when {
        token >= BYTE_BASE -> RawBytesResult(LlamaStatus.OK, byteArrayOf((token - BYTE_BASE).toByte()))
        special && token == BOS -> RawBytesResult(LlamaStatus.OK, "<s>".encodeToByteArray())
        else -> RawBytesResult(LlamaStatus.OK)
    }

    override fun contextCreate(model: Long, params: RawContextParams): RawHandleResult {
        checkLive(model, "model")
        contexts.add(params)
        val status = contextStatus(loads.items.last().second.backend)
        if (status != LlamaStatus.OK) {
            lastErrorText = "warm-up failed"
            return RawHandleResult(status, 0L)
        }
        val h = alloc("context")
        kv[h] = 0
        return RawHandleResult(LlamaStatus.OK, h)
    }

    override fun contextFree(context: Long) {
        release(context, "context")
        kv.remove(context)
    }

    override fun contextSize(context: Long): RawIntResult = RawIntResult(LlamaStatus.OK, contextSize)

    override fun requestAbort(context: Long) = aborts.add(context)

    override fun clearAbort(context: Long) {
        aborts.remove(context)
        onClearAbort()
    }

    override fun abortRequested(context: Long): Boolean = context in aborts

    override fun decode(context: Long, tokens: IntArray, offset: Int, count: Int, pos0: Int, seqId: Int, logitsLast: Boolean): Int {
        checkLive(context, "context")
        val slice = tokens.copyOfRange(offset, offset + count).toList()
        decodes.add(DecodeCall(context, slice, pos0, seqId, logitsLast))
        val _ = sequenceLengths.remove(context)
        check(pos0 == kvLength(context)) { "decode at $pos0 but the KV cache holds ${kvLength(context)}" }
        if (abortRequested(context)) return LlamaStatus.CANCELLED
        if (pos0 + count > contextSize) return LlamaStatus.BUFFER_TOO_SMALL
        decodeStatusQueue.removeFirstOrNull()?.let { status ->
            queuedDecodeError?.let { lastErrorText = it }
            return status
        }
        outputs[context] = if (logitsLast) 1 else 0
        setSequence(context, 0, pos0 + count) // the batch lands in the cache before the hook may fail it (partial batch)
        return gate.run({ abortRequested(context) }) {
            val hook = onDecode(this, context, pos0)
            when {
                hook != LlamaStatus.OK -> hook
                abortRequested(context) -> LlamaStatus.CANCELLED
                else -> LlamaStatus.OK
            }
        }
    }

    override fun score(context: Long, request: RawScoreRequest): RawScoreResult {
        checkLive(context, "context")
        val (tokens, seqId, firstScored) = Triple(request.tokens, request.seqId, request.firstScored)
        val (topK, queries, queriesPerRow) = Triple(request.topK, request.queries, request.queriesPerRow)
        scores.add(ScoreCall(context, tokens.toList(), seqId, firstScored, topK, queries.toList(), queriesPerRow))
        if (abortRequested(context)) return RawScoreResult(LlamaStatus.CANCELLED)
        if (tokens.size > contextSize) return RawScoreResult(LlamaStatus.BUFFER_TOO_SMALL)
        kv[context] = tokens.size
        val status = gate.run({ abortRequested(context) }) {
            val hook = onDecode(this, context, 0)
            when {
                hook != LlamaStatus.OK -> hook
                abortRequested(context) -> LlamaStatus.CANCELLED
                else -> LlamaStatus.OK
            }
        }
        if (status != LlamaStatus.OK) return RawScoreResult(status)
        val rows = tokens.size - firstScored + 1
        val out = RawScoreResult.allocate(rows, topK, queriesPerRow)
        val ranked = (0 until vocab).toList()
        for (row in 0 until rows) {
            val position = firstScored + row
            out.tokenLogProbabilities[row] = if (position < tokens.size) fakeLogProbability(row, tokens[position]) else Float.NaN
            ranked.sortedWith(compareByDescending<Int> { fakeLogProbability(row, it) }.thenBy { it }).take(topK).forEachIndexed { j, id ->
                out.topTokens[row * topK + j] = id
                out.topLogProbabilities[row * topK + j] = fakeLogProbability(row, id)
            }
            for (q in 0 until queriesPerRow) {
                out.queryLogProbabilities[row * queriesPerRow + q] = fakeLogProbability(row, queries[row * queriesPerRow + q])
            }
        }
        return out
    }

    override fun memorySeqRemove(context: Long, seqId: Int, p0: Int, p1: Int): Int {
        checkLive(context, "context")
        check(p1 < 0)
        if (seqId != 0) {
            check(p0 == 0) { "only whole sequences other than the session are removed" }
            setSequence(context, seqId, 0)
            return LlamaStatus.OK
        }
        seqRemoves.add(p0)
        lastErrorText = "" // the native guard clears the thread-local diagnostic on entry
        if (!partialRemoval && p0 > 0 && p0 < kvLength(context)) {
            lastErrorText = "partial sequence removal is not supported by this model's memory"
            return LlamaStatus.INVALID_ARGUMENT
        }
        setSequence(context, 0, minOf(kvLength(context), p0))
        return LlamaStatus.OK
    }

    override fun memoryClear(context: Long): Int {
        checkLive(context, "context")
        clears += 1
        cells.remove(context)
        kv[context] = 0
        lastErrorText = "" // the native guard clears the thread-local diagnostic on entry
        return LlamaStatus.OK
    }

    override fun memorySeqPosMax(context: Long, seqId: Int): RawIntResult = RawIntResult(LlamaStatus.OK, kvLength(context) - 1)

    override fun contextCanShift(context: Long): RawIntResult {
        checkLive(context, "context")
        return RawIntResult(LlamaStatus.OK, if (canShift) 1 else 0)
    }

    override fun memorySeqShift(context: Long, seqId: Int, nKeep: Int, nDiscard: Int): Int {
        checkLive(context, "context")
        shifts.add(ShiftCall(context, seqId, nKeep, nDiscard))
        if (!canShift) {
            lastErrorText = "this model's memory does not support context shifting"
            return LlamaStatus.INVALID_ARGUMENT
        }
        check(nKeep >= 0 && nDiscard >= 1 && nKeep + nDiscard <= kvLength(context)) { "invalid shift $nKeep + $nDiscard" }
        if (shiftStatus != LlamaStatus.OK) {
            lastErrorText = "shift failed"
            return shiftStatus
        }
        kv[context] = kvLength(context) - nDiscard
        return LlamaStatus.OK
    }

    override fun embedBatch(context: Long, tokens: IntArray, sequenceLengths: IntArray): Int {
        checkLive(context, "context")
        check(sequenceLengths.sum() == tokens.size) { "lengths ${sequenceLengths.toList()} for ${tokens.size} tokens" }
        var offset = 0
        embedBatches.add(sequenceLengths.map { n -> tokens.slice(offset until offset + n).also { offset += n } })
        if (abortRequested(context)) return LlamaStatus.CANCELLED
        decodeStatusQueue.removeFirstOrNull()?.let { return it }
        kv[context] = tokens.size
        this.sequenceLengths[context] = sequenceLengths
        return gate.run({ abortRequested(context) }) {
            val hook = onDecode(this, context, 0)
            when {
                hook != LlamaStatus.OK -> hook
                abortRequested(context) -> LlamaStatus.CANCELLED
                else -> LlamaStatus.OK
            }
        }
    }

    override fun embeddings(context: Long, seqId: Int, normalize: Boolean): RawFloatsResult {
        checkLive(context, "context")
        onEmbeddings()
        val n = (sequenceLengths[context]?.get(seqId) ?: kvLength(context)).toFloat()
        return RawFloatsResult(LlamaStatus.OK, if (normalize) floatArrayOf(1f, 0f, 0f, 0f) else floatArrayOf(n, 0f, 0f, 0f))
    }

    override fun stateSave(context: Long, seqId: Int): RawBytesResult {
        checkLive(context, "context")
        return RawBytesResult(LlamaStatus.OK, byteArrayOf(0x51, kvLength(context).toByte()))
    }

    override fun stateLoad(context: Long, seqId: Int, data: ByteArray): Int {
        checkLive(context, "context")
        if (data.size != 2 || data[0] != 0x51.toByte()) {
            lastErrorText = "corrupt state"
            return LlamaStatus.INVALID_ARGUMENT
        }
        kv[context] = data[1].toInt()
        return LlamaStatus.OK
    }

    override fun samplerCreate(model: Long, params: RawSamplerParams): RawHandleResult {
        checkLive(model, "model")
        samplers.add(params)
        if (samplerStatus != LlamaStatus.OK) {
            lastErrorText = "grammar does not parse"
            return RawHandleResult(samplerStatus, 0L)
        }
        val h = alloc("sampler")
        samplerPos[h] = 0
        samplerNumber[h] = samplerNumber.size
        samplerTop[h] = params.topLogprobs
        return RawHandleResult(LlamaStatus.OK, h)
    }

    override fun samplerFree(sampler: Long) = release(sampler, "sampler")

    override fun samplerSample(sampler: Long, context: Long, output: Int): RawIntResult {
        checkLive(sampler, "sampler")
        checkLive(context, "context")
        val number = samplerNumber.getValue(sampler)
        if (output != LAST_OUTPUT) {
            check(output in 0 until (outputs[context] ?: 0)) { "output $output of ${outputs[context]}" }
            samples.add(number to output)
        }
        val i = samplerPos.getValue(sampler)
        sampleStatus(number, i).takeIf { it != LlamaStatus.OK }?.let {
            lastErrorText = "no admissible token"
            return RawIntResult(it, 0)
        }
        samplerPos[sampler] = i + 1
        samplerRecords[sampler] = i..i
        return RawIntResult(LlamaStatus.OK, scriptOf(number).getOrElse(i) { EOS })
    }

    override fun samplerAccept(sampler: Long, token: Int, applyGrammar: Boolean): Int {
        accepted.add(token to applyGrammar)
        return LlamaStatus.OK
    }

    override fun samplerAcceptTokens(sampler: Long, tokens: IntArray, offset: Int, count: Int, applyGrammar: Boolean): Int {
        checkLive(sampler, "sampler")
        val slice = tokens.copyOfRange(offset, offset + count).toList()
        acceptCalls.add(slice to applyGrammar)
        slice.forEach { accepted.add(it to applyGrammar) }
        return LlamaStatus.OK
    }

    override fun samplerLogprobs(sampler: Long, record: Int, capacity: Int): RawLogprobsResult {
        checkLive(sampler, "sampler")
        val n = samplerTop.getValue(sampler)
        val records = samplerRecords[sampler] ?: IntRange.EMPTY
        if (n == 0 || record !in 0 until records.count()) return RawLogprobsResult(LlamaStatus.INVALID_ARGUMENT)
        if (capacity < n) return RawLogprobsResult(LlamaStatus.BUFFER_TOO_SMALL, count = n)
        return logprobsOf(records.first + record, n)
    }

    override fun samplerReset(sampler: Long): Int = LlamaStatus.OK

    override fun mtmdAvailable(): Boolean = multimodalInstalled

    /** The agent add-on (#407), `null` when it counts as not installed. */
    var agentBridge: LlamaAgentBridge? = null

    override fun agent(): LlamaAgentBridge? = agentBridge

    // The add-on keeps its own last error natively; the fake shares one message for both.
    override fun mtmdLastError(): String = lastErrorText

    override fun mtmdInit(model: Long, projectorPath: String, params: RawMtmdParams): RawHandleResult {
        checkLive(model, "model")
        projectors.add(projectorPath to params)
        if ("missing" in projectorPath) {
            lastErrorText = "cannot open mmproj file '$projectorPath'"
            return RawHandleResult(LlamaStatus.MODEL_LOAD_FAILED, 0L)
        }
        val status = projectorStatus(params.backend)
        if (status != LlamaStatus.OK) {
            lastErrorText = "libmtmd could not allocate the projector weight buffer for '$projectorPath'"
            return RawHandleResult(status, 0L)
        }
        return RawHandleResult(LlamaStatus.OK, alloc("mtmd"))
    }

    override fun mtmdFree(mtmd: Long) = release(mtmd, "mtmd")

    override fun mtmdCaps(mtmd: Long): RawMtmdCaps {
        checkLive(mtmd, "mtmd")
        val rate = if (projectorAudio) AUDIO_RATE else -1
        return RawMtmdCaps(LlamaStatus.OK, vision = projectorVision, audio = projectorAudio, audioSampleRate = rate)
    }

    override fun mtmdDefaultMarker(): String = MARKER

    override fun mtmdTokenize(
        mtmd: Long,
        prompt: String,
        media: List<RawMedia>,
        addSpecial: Boolean,
        parseSpecial: Boolean,
    ): RawHandleResult {
        checkLive(mtmd, "mtmd")
        tokenizes.add(TokenizeCall(prompt, media, addSpecial, parseSpecial))
        val parts = prompt.split(MARKER)
        if (parts.size - 1 != media.size) {
            lastErrorText = "the number of media markers in the prompt does not match n_media = ${media.size}"
            return RawHandleResult(LlamaStatus.INVALID_ARGUMENT, 0L)
        }
        var mediaTokens = 0
        media.forEachIndexed { i, item ->
            val tokens = fakeMediaTokens(item)
            if (tokens == null) {
                lastErrorText = "media $i: could not decode or convert the media item"
                return RawHandleResult(LlamaStatus.INVALID_ARGUMENT, 0L)
            }
            mediaTokens += tokens
        }
        val text = parts.sumOf { it.encodeToByteArray().size }
        val h = alloc("chunks")
        chunkPositions[h] = (text + (if (addSpecial) 1 else 0) + mediaTokens) to media.size
        return RawHandleResult(LlamaStatus.OK, h)
    }

    /** The positions [item] occupies, or `null` when it would not decode / convert. */
    private fun fakeMediaTokens(item: RawMedia): Int? {
        fun ByteArray.startsWith(magic: ByteArray) = size >= magic.size && magic.indices.all { this[it] == magic[it] }
        fun audioTokens(frames: Long, rate: Int): Int? {
            val converted = frames * AUDIO_RATE / rate
            return if (converted < 2) null else (((converted + AUDIO_CHUNK - 1) / AUDIO_CHUNK) * AUDIO_TOKENS).toInt()
        }
        return when (item.kind) {
            RawMedia.KIND_IMAGE_RGB -> IMAGE_TOKENS.takeIf { (item.data as ByteArray).size == item.width * item.height * 3 }
            RawMedia.KIND_IMAGE_ENCODED -> IMAGE_TOKENS.takeIf { (item.data as ByteArray).startsWith(IMAGE_MAGIC) }
            RawMedia.KIND_AUDIO_PCM_F32 -> audioTokens((item.data as FloatArray).size.toLong() / item.channels, item.sampleRate)
            RawMedia.KIND_AUDIO_PCM_S16 -> audioTokens((item.data as ShortArray).size.toLong() / item.channels, item.sampleRate)
            RawMedia.KIND_AUDIO_ENCODED -> AUDIO_TOKENS.takeIf { (item.data as ByteArray).startsWith(AUDIO_MAGIC) }
            else -> null
        }
    }

    override fun mtmdChunksFree(chunks: Long) {
        release(chunks, "chunks")
        chunkPositions.remove(chunks)
    }

    override fun mtmdChunksInfo(chunks: Long): RawChunksInfo {
        checkLive(chunks, "chunks")
        val (positions, images) = chunkPositions.getValue(chunks)
        return RawChunksInfo(LlamaStatus.OK, positions, positions, images)
    }

    override fun mtmdEvalChunks(mtmd: Long, context: Long, chunks: Long, nPast: Int, seqId: Int, logitsLast: Boolean): RawIntResult {
        checkLive(mtmd, "mtmd")
        checkLive(context, "context")
        checkLive(chunks, "chunks")
        evals.add(EvalCall(context, chunks, nPast, logitsLast))
        check(nPast == kvLength(context)) { "eval at $nPast but the KV cache holds ${kvLength(context)}" }
        if (abortRequested(context)) return RawIntResult(LlamaStatus.CANCELLED, nPast)
        val positions = chunkPositions.getValue(chunks).first
        if (nPast + positions > contextSize) return RawIntResult(LlamaStatus.BUFFER_TOO_SMALL, nPast)
        kv[context] = nPast + positions
        val hook = onEval(this, context)
        if (hook != LlamaStatus.OK) return RawIntResult(hook, nPast + positions - 1)
        if (abortRequested(context)) return RawIntResult(LlamaStatus.CANCELLED, nPast + positions - 1)
        return RawIntResult(LlamaStatus.OK, nPast + positions)
    }

    override fun modelChatTemplate(model: Long): RawStringResult {
        checkLive(model, "model")
        val template = chatTemplate ?: return RawStringResult(LlamaStatus.OK, present = false)
        return RawStringResult(LlamaStatus.OK, present = true, value = template)
    }

    override fun chatTemplateInit(model: Long, source: ByteArray?, kind: Int): RawHandleResult {
        checkLive(model, "model")
        val text = source?.decodeToString()
        templateInits.add(TemplateInitCall(model, text, kind))
        val prefix = when {
            text == null && chatTemplate == null -> return fail("the model has no chat template")
            text == null -> ""
            "{% bad" in text -> return fail("parser error at line 1, column ${text.indexOf("{% bad") + 1}: unexpected 'bad'")
            kind == LlamaChatAbi.KIND_BUILTIN && text !in BUILTINS -> return fail(
                "unknown builtin chat template '$text'; builtin templates: ${BUILTINS.joinToString(", ")}",
            )
            else -> "[$text]"
        }
        val h = alloc("template")
        templatePrefixes[h] = prefix
        return RawHandleResult(LlamaStatus.OK, h)
    }

    private fun fail(message: String): RawHandleResult {
        lastErrorText = message
        return RawHandleResult(LlamaStatus.INVALID_ARGUMENT, 0L)
    }

    override fun chatTemplateFree(template: Long) {
        release(template, "template")
        templatePrefixes.remove(template)
    }

    override fun chatTemplateIsJinja(template: Long): RawIntResult {
        checkLive(template, "template")
        return RawIntResult(LlamaStatus.OK, if (templatePrefixes.getValue(template).removeSurrounding("[", "]") in BUILTINS) 0 else 1)
    }

    override fun chatTemplateApply(template: Long, request: RawChatRequest): RawBytesResult {
        checkLive(template, "template")
        val call = ApplyCall.of(template, request)
        applies.add(call)
        val variables = call.variablesJson
        if (variables != null && !variables.trim().startsWith("{")) {
            lastErrorText = "template variables must be a JSON object"
            return RawBytesResult(LlamaStatus.INVALID_ARGUMENT)
        }
        if (applyStatus != LlamaStatus.OK) {
            lastErrorText = applyError
            return RawBytesResult(applyStatus)
        }
        if (call.continues && (call.roles.lastOrNull() != LlamaChatAbi.ROLE_ASSISTANT || call.reasonings.last() != null)) {
            lastErrorText = "continuing a message needs a final assistant message without reasoning"
            return RawBytesResult(LlamaStatus.INVALID_ARGUMENT)
        }
        val rendered = buildString {
            append(templatePrefixes.getValue(template))
            renderOrder(call.renderedTurns(ROLE_NAMES)).forEach { append(it) }
            if (request.addGenerationPrompt) append("<assistant>")
            if (call.continues) append(call.contents.last())
        }
        return RawBytesResult(LlamaStatus.OK, rendered.encodeToByteArray())
    }

    override fun chatBuiltinTemplates(): List<String> = BUILTINS

    companion object {
        const val FAKE_TEMPLATE = "{% for m in messages %}<{{ m.role }}>{{ m.content }}</{{ m.role }}>{% endfor %}"
        val BUILTINS = listOf("chatml", "gemma", "llama3")
        private val ROLE_NAMES = mapOf(
            LlamaChatAbi.ROLE_SYSTEM to "system",
            LlamaChatAbi.ROLE_USER to "user",
            LlamaChatAbi.ROLE_ASSISTANT to "assistant",
        )
        const val MARKER = "<__media__>"
        const val IMAGE_TOKENS = 3
        val IMAGE_MAGIC = byteArrayOf(0x49, 0x4D, 0x47) // "IMG"
        const val AUDIO_TOKENS = 5
        const val AUDIO_RATE = 16_000
        const val AUDIO_CHUNK = 30L * AUDIO_RATE
        val AUDIO_MAGIC = byteArrayOf(0x52, 0x49, 0x46, 0x46) // "RIFF"
        const val BOS = 1
        const val EOS = 2
        const val BYTE_BASE = 10

        /** The log-probabilities the fake reports for sample [sample] with `topLogprobs = n` (see the class KDoc). */
        fun logprobsOf(sample: Int, n: Int): RawLogprobsResult = RawLogprobsResult(
            LlamaStatus.OK,
            -(sample + 1) / 10f,
            IntArray(n) { 'a'.code + it + BYTE_BASE },
            FloatArray(n) { -(it + 1) / 10f },
            n,
        )

        /** Token ids spelling [text] in the fake vocabulary. */
        fun tokensOf(text: String): List<Int> = text.encodeToByteArray().map { (it.toInt() and 0xFF) + BYTE_BASE }
    }
}
