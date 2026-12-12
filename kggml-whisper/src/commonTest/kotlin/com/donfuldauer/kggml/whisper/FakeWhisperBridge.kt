package com.donfuldauer.kggml.whisper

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
import kotlin.concurrent.atomics.AtomicLong
import kotlin.concurrent.atomics.AtomicReference
import kotlin.time.Duration.Companion.seconds
import kotlin.time.TimeSource

/** Opens a [WhisperEngine] on [bridge]: the common entry point of the engine tests. */
internal suspend fun openTestEngine(
    bridge: NativeWhisperBridge,
    config: BackendConfig = BackendConfig.CPU,
    available: Set<ComputeBackend> = setOf(ComputeBackend.CPU_ONLY),
    options: WhisperEngineOptions = WhisperEngineOptions(),
    path: String = "/models/ggml-tiny.bin",
    autoPolicy: WhisperAutoPolicy = WhisperAutoPolicy.BEST_AVAILABLE,
    dispatcherFactory: SerialDispatcherFactory = SerialDispatcherFactory.Default,
    diagnostics: BackendDiagnostics = FakeBackendDiagnostics(),
    // No device profile by default, so the tests behave the same on profiled devices.
    deviceProfile: (BackendConfig) -> BackendConfig = { it },
): WhisperEngine = WhisperEngine.open(
    path,
    config,
    options,
    WhisperBridgeHolder { bridge },
    { available },
    dispatcherFactory,
    autoPolicy,
    diagnostics,
    deviceProfile,
)

/** One recorded `kggml_whisper_init_from_file()` call. */
internal data class InitCall(
    val modelPath: String,
    val backendKind: Int,
    val gpuDevice: Int,
    val flashAttention: Boolean,
    val alignmentHeads: Int = 0,
)

/** One recorded `kggml_whisper_transcribe()` call; [samples] is the exact array instance that crossed the bridge. */
internal class TranscribeCall(val handle: Long, val samples: FloatArray, val count: Int, val params: RawTranscribeParams)

/** One recorded `kggml_whisper_transcribe_with_state()` call (inputs copied at call time). */
internal class StateTranscribeCall(
    val ordinal: Int,
    val handle: Long,
    val state: Long,
    val samples: FloatArray,
    val params: RawTranscribeParams,
    val prompt: List<Int>,
    val hasListener: Boolean,
) {
    val count: Int get() = samples.size

    /** Partial decodes of the stream run single-segment without timestamps. */
    val isPartial: Boolean get() = params.singleSegment && params.noTimestamps
}

/** One recorded `kggml_whisper_detect_language()` call. */
internal class DetectCall(val handle: Long, val samples: FloatArray, val count: Int, val threads: Int, val capacity: Int)

/**
 * A scripted streaming segment (times relative to the decoded buffer). [timed] are its tokens for
 * `stateSegmentTokenData` (#303); empty means one text token spanning the segment.
 */
internal data class FakeSegment(
    val startMs: Long,
    val endMs: Long,
    val text: String,
    val tokens: List<Int>,
    val timed: List<FakeToken> = emptyList(),
)

/** A scripted `kggml_whisper_token` (#303); times `-1` = not computed. */
internal data class FakeToken(
    val text: String,
    val startMs: Long,
    val endMs: Long,
    val probability: Float = 0.9f,
    val special: Boolean = false,
    val dtwStartMs: Long = -1,
    val dtwEndMs: Long = -1,
    val id: Int = if (special) 50257 else 100,
)

/** The [RawTokenDataResult] of [tokens]. */
internal fun fakeTokenData(tokens: List<FakeToken>): RawTokenDataResult = RawTokenDataResult(
    status = WhisperStatus.OK,
    ids = IntArray(tokens.size) { tokens[it].id },
    flags = IntArray(tokens.size) { if (tokens[it].special) RawTokenDataResult.TOKEN_SPECIAL else 0 },
    times = LongArray(tokens.size * 4) { i ->
        val t = tokens[i / 4]
        when (i % 4) {
            0 -> t.startMs
            1 -> t.endMs
            2 -> t.dtwStartMs
            else -> t.dtwEndMs
        }
    },
    probs = FloatArray(tokens.size * 2) { i ->
        val p = tokens[i / 2].probability
        if (i % 2 == 0) p else kotlin.math.ln(p)
    },
    texts = Array(tokens.size) { tokens[it].text.encodeToByteArray() },
)

/**
 * Deterministic in-memory stand-in for the native whisper library.
 *
 * Contexts are numbered handles. [initStatus] decides the status per requested backend kind; GPU kinds report
 * `use_gpu = 1`. Every decode passes through [gate]; [NativeWorkGate.blocking] makes `transcribe` spin (on the
 * engine's own thread) until an abort is requested for that context, exactly like whisper.cpp polling its abort
 * callback.
 */
internal class FakeWhisperBridge(
    var coreMl: Boolean = false,
    var initStatus: (backendKind: Int) -> Int = { WhisperStatus.OK },
    var transcribeStatus: Int = WhisperStatus.OK,
    var segments: List<Triple<Long, Long, String>> = listOf(Triple(0L, 1000L, " hello"), Triple(1000L, 2000L, " world")),
    /** Languages of every loaded model: 99 (multilingual, like tiny .. large-v2), 100 (large-v3) or 1 (English-only). */
    var languageCount: Int = 99,
) : NativeWhisperBridge {
    private val nextHandle = AtomicLong(0x1000)
    private val live = ConcurrentLog<Long>()
    private val freed = ConcurrentLog<Long>()
    private val aborts = ConcurrentSet<Long>()

    val inits = ConcurrentLog<InitCall>()
    val transcribes = ConcurrentLog<TranscribeCall>()
    val conversions = ConcurrentLog<String>()
    val abortRequests = ConcurrentLog<Long>()
    val detections = ConcurrentLog<DetectCall>()

    /** Probabilities a detection returns (one per supported language); by default German 0.6, English 0.3, rest even. */
    var detectionProbabilities: (count: Int) -> FloatArray = { count ->
        FloatArray(count) { id ->
            when {
                count == 1 -> 1f
                id == 2 -> 0.6f
                id == 0 -> 0.3f
                else -> 0.1f / (count - 2)
            }
        }
    }

    /** Status of every detection (after the gate); OK by default. */
    var detectStatus: Int = WhisperStatus.OK

    private val lastLanguages = AtomicReference<Map<Long, Pair<Int, Float>>>(emptyMap())

    /** Language id + probability a decode with [language] reports on a model with [languageCount] languages. */
    private fun decodedLanguage(language: String?): Pair<Int, Float> {
        val automatic = language == null || language == WhisperLanguages.AUTO
        if (!automatic) return WhisperLanguages.idOf(language) to -1f
        if (languageCount <= 1) return 0 to -1f
        val probs = detectionProbabilities(languageCount)
        val top = probs.indices.maxBy { probs[it] }
        return top to probs[top]
    }

    private fun recordLanguage(key: Long, value: Pair<Int, Float>) = lastLanguages.update { it + (key to value) }

    /** The long-running decode (`transcribe` and streaming decodes): call counts, concurrency, blocking. */
    val gate = NativeWorkGate()

    val freedHandles: List<Long> get() = freed.items
    val createdHandles: List<Long> get() = live.items

    var lastErrorMessage: String = ""

    // ---- streaming states ----
    private val nextState = AtomicLong(0x5000)
    private val liveStates = ConcurrentLog<Pair<Long, Long>>() // state -> owning context
    private val freedStateLog = ConcurrentLog<Long>()
    private val stateResults = AtomicReference<Map<Long, List<FakeSegment>>>(emptyMap())
    private val stateCallOrdinal = AtomicInt(0)

    val stateTranscribes = ConcurrentLog<StateTranscribeCall>()
    var stateCreateStatus: Int = WhisperStatus.OK
    var maxPrompt: Int = 223

    /** The model's encoder window (`kggml_whisper_n_audio_ctx`, #399): 1500 frames = 30 s, like every released model. */
    var audioContext: Int = 1500

    /** Status returned by every `transcribeWithState` (after the listener ran); OK by default. */
    var stateTranscribeStatus: (StateTranscribeCall) -> Int = { WhisperStatus.OK }

    /** Blocks streaming decodes selected by this predicate until aborted (like a blocking [gate]). */
    var blockStateTranscribe: (StateTranscribeCall) -> Boolean = { false }

    /** Segments produced by a streaming decode; by default one segment per call with a unique token. */
    var streamSegments: (StateTranscribeCall) -> List<FakeSegment> = { call ->
        val durationMs = call.count * 1000L / 16_000
        listOf(
            FakeSegment(
                0,
                durationMs,
                if (call.isPartial) " partial${call.ordinal}" else " seg${call.ordinal}",
                listOf(1000 + call.ordinal),
            ),
        )
    }

    val createdStates: List<Long> get() = liveStates.items.map { it.first }
    val freedStates: List<Long> get() = freedStateLog.items
    val liveStateCount: Int get() = createdStates.size - freedStates.size

    // ---- streaming resamplers ----
    private class FakeResampler(val inRate: Int, val channels: Int, val format: Int) {
        var inTotal = 0L
        var outTotal = 0L
    }

    private val nextResampler = AtomicLong(0x9000)
    private val resamplers = AtomicReference<Map<Long, FakeResampler>>(emptyMap())
    val createdResamplers = ConcurrentLog<Long>()
    val freedResamplers = ConcurrentLog<Long>()

    override fun hasCoreMl(): Boolean = coreMl

    override fun moduleVersion(): String = "1.0.0"

    override fun upstreamVersion(): String = "1.9.6"

    override fun upstreamCommit(): String = "197887742188b0ca0368e350b6815e57a80e1375"

    override fun systemInfo(): String = "FAKE"

    override fun initFromFile(
        modelPath: String,
        backendKind: Int,
        gpuDevice: Int,
        flashAttention: Boolean,
        alignmentHeads: Int,
    ): RawHandleResult {
        inits.add(InitCall(modelPath, backendKind, gpuDevice, flashAttention, alignmentHeads))
        val status = initStatus(backendKind)
        if (status != WhisperStatus.OK) {
            lastErrorMessage = "fake init failure for kind $backendKind"
            return RawHandleResult(status, 0L)
        }
        val handle = nextHandle.fetchAndAdd(1L)
        live.add(handle)
        backendOf[handle] = backendKind
        return RawHandleResult(status, handle)
    }

    private val backendOfRef = AtomicReference<Map<Long, Int>>(emptyMap())
    private val backendOf = object {
        operator fun set(handle: Long, kind: Int) = backendOfRef.update { it + (handle to kind) }

        operator fun get(handle: Long): Int = backendOfRef.load()[handle] ?: -1
    }

    override fun free(handle: Long) {
        check(handle in live.items) { "free of unknown handle $handle" }
        check(handle !in freed.items) { "double free of $handle" }
        freed.add(handle)
    }

    private fun checkAlive(handle: Long) {
        check(handle in live.items && handle !in freed.items) { "use of dead handle $handle" }
    }

    override fun effectiveBackend(handle: Long): RawIntResult {
        checkAlive(handle)
        // CoreML without an .mlmodelc encoder falls back to Metal, like the real library.
        val kind = backendOf[handle]
        return RawIntResult(
            WhisperStatus.OK,
            if (kind == WhisperBackendKind.COREML &&
                !coreMlEncoderPresent
            ) {
                WhisperBackendKind.METAL
            } else {
                kind
            },
        )
    }

    var coreMlEncoderPresent: Boolean = true

    override fun usesGpu(handle: Long): RawIntResult {
        checkAlive(handle)
        return RawIntResult(WhisperStatus.OK, if (backendOf[handle] == WhisperBackendKind.CPU) 0 else 1)
    }

    override fun requestAbort(handle: Long) {
        abortRequests.add(handle)
        aborts.add(handle)
    }

    /** Runs inside every [clearAbort], before the abort flag is cleared (tests hold the engine thread there). */
    var onClearAbort: (Long) -> Unit = {}

    override fun clearAbort(handle: Long) {
        checkAlive(handle)
        onClearAbort(handle)
        aborts.remove(handle)
    }

    override fun abortRequested(handle: Long): Boolean = handle in aborts

    override fun transcribe(handle: Long, samples: FloatArray, count: Int, params: RawTranscribeParams): Int {
        checkAlive(handle)
        transcribes.add(TranscribeCall(handle, samples, count, params))
        if (abortRequested(handle)) {
            lastErrorMessage = "transcription cancelled before it started"
            return WhisperStatus.CANCELLED
        }
        recordLanguage(handle, -1 to -1f)
        return gate.run({ abortRequested(handle) }) {
            if (abortRequested(handle)) {
                lastErrorMessage = "transcription cancelled"
                WhisperStatus.CANCELLED
            } else {
                if (transcribeStatus != WhisperStatus.OK) lastErrorMessage = "fake transcribe failure"
                if (transcribeStatus == WhisperStatus.OK) recordLanguage(handle, decodedLanguage(params.language))
                transcribeStatus
            }
        }
    }

    override fun isMultilingual(handle: Long): RawIntResult {
        checkAlive(handle)
        return RawIntResult(WhisperStatus.OK, if (languageCount > 1) 1 else 0)
    }

    override fun langTableSize(): Int = WhisperLanguages.CODES.size

    override fun langCount(handle: Long): RawIntResult {
        checkAlive(handle)
        return RawIntResult(WhisperStatus.OK, languageCount)
    }

    override fun langCode(id: Int): String? = WhisperLanguages.CODES.getOrNull(id)

    override fun langName(id: Int): String? = WhisperLanguages.NAMES.getOrNull(id)

    override fun detectLanguage(handle: Long, samples: FloatArray, count: Int, threads: Int, capacity: Int): RawDetectionResult {
        checkAlive(handle)
        detections.add(DetectCall(handle, samples, count, threads, capacity))
        recordLanguage(handle, -1 to -1f)
        if (languageCount <= 1) {
            lastErrorMessage = "cannot detect a language: the model is English-only"
            return RawDetectionResult(WhisperStatus.INVALID_ARGUMENT)
        }
        if (capacity < languageCount) return RawDetectionResult(WhisperStatus.BUFFER_TOO_SMALL, count = languageCount)
        if (abortRequested(handle)) {
            lastErrorMessage = "language detection cancelled before it started"
            return RawDetectionResult(WhisperStatus.CANCELLED)
        }
        val status = gate.run({ abortRequested(handle) }) {
            when {
                abortRequested(handle) -> WhisperStatus.CANCELLED
                else -> detectStatus
            }
        }
        if (status != WhisperStatus.OK) {
            lastErrorMessage = "fake detection failure"
            return RawDetectionResult(status)
        }
        val probs = detectionProbabilities(languageCount)
        val top = probs.indices.maxBy { probs[it] }
        return RawDetectionResult(WhisperStatus.OK, probs, top, languageCount)
    }

    override fun resultLanguage(handle: Long): RawLanguageResult {
        checkAlive(handle)
        val (id, probability) = lastLanguages.load()[handle] ?: (-1 to -1f)
        return RawLanguageResult(WhisperStatus.OK, id, probability)
    }

    override fun stateResultLanguage(state: Long): RawLanguageResult {
        checkStateAlive(state)
        val (id, probability) = lastLanguages.load()[state] ?: (-1 to -1f)
        return RawLanguageResult(WhisperStatus.OK, id, probability)
    }

    override fun segmentCount(handle: Long): RawIntResult {
        checkAlive(handle)
        return RawIntResult(WhisperStatus.OK, segments.size)
    }

    override fun segment(handle: Long, index: Int): RawSegmentResult {
        checkAlive(handle)
        val (t0, t1, text) = segments.getOrNull(index) ?: return RawSegmentResult(WhisperStatus.INVALID_ARGUMENT)
        return RawSegmentResult(WhisperStatus.OK, t0, t1, 0.25f, text.encodeToByteArray())
    }

    /** Segment indices whose token data was read (`segmentTokenData` and `stateSegmentTokenData`, #303). */
    val tokenDataReads = ConcurrentLog<Int>()

    /** Tokens of context segment `index` (#303); by default one text token spanning the segment. */
    var segmentTokens: (index: Int) -> List<FakeToken> = { index ->
        val (t0, t1, text) = segments[index]
        listOf(FakeToken(text, t0, t1))
    }

    override fun segmentTokenData(handle: Long, index: Int): RawTokenDataResult {
        checkAlive(handle)
        if (index !in segments.indices) return RawTokenDataResult(WhisperStatus.INVALID_ARGUMENT)
        tokenDataReads.add(index)
        return fakeTokenData(segmentTokens(index))
    }

    /** Runs inside every successful [stateCreate], once the state exists (tests hold the engine thread there). */
    var onStateCreated: (Long) -> Unit = {}

    override fun stateCreate(handle: Long): RawHandleResult {
        checkAlive(handle)
        if (stateCreateStatus != WhisperStatus.OK) {
            lastErrorMessage = "fake whisper_init_state failure"
            return RawHandleResult(stateCreateStatus, 0L)
        }
        val state = nextState.fetchAndAdd(1L)
        liveStates.add(state to handle)
        onStateCreated(state)
        return RawHandleResult(WhisperStatus.OK, state)
    }

    override fun stateFree(state: Long) {
        check(state in createdStates) { "free of unknown state $state" }
        check(state !in freedStates) { "double free of state $state" }
        val owner = liveStates.items.first { it.first == state }.second
        check(owner !in freed.items) { "state $state freed after its context $owner" }
        freedStateLog.add(state)
    }

    private fun checkStateAlive(state: Long) {
        check(state in createdStates && state !in freedStates) { "use of dead state $state" }
    }

    override fun maxPromptTokens(handle: Long): RawIntResult {
        checkAlive(handle)
        return RawIntResult(WhisperStatus.OK, maxPrompt)
    }

    override fun audioContextSize(handle: Long): RawIntResult {
        checkAlive(handle)
        return RawIntResult(WhisperStatus.OK, audioContext)
    }

    override fun transcribeWithState(
        handle: Long,
        state: Long,
        samples: FloatArray,
        count: Int,
        params: RawTranscribeParams,
        promptTokens: IntArray,
        promptCount: Int,
        listener: WhisperSegmentListener?,
    ): Int {
        checkAlive(handle)
        checkStateAlive(state)
        check(liveStates.items.first { it.first == state }.second == handle) { "state $state used with foreign context" }
        check(promptCount in 0..promptTokens.size) { "promptCount $promptCount out of range" }
        val call = StateTranscribeCall(
            ordinal = stateCallOrdinal.fetchAndAdd(1),
            handle = handle,
            state = state,
            samples = samples.copyOf(count),
            params = params,
            prompt = promptTokens.copyOf(promptCount).toList(),
            hasListener = listener != null,
        )
        stateTranscribes.add(call)
        setResults(state, emptyList())
        recordLanguage(state, -1 to -1f)
        if (abortRequested(handle)) {
            lastErrorMessage = "transcription cancelled before it started"
            return WhisperStatus.CANCELLED
        }
        val aborted = gate.run({ abortRequested(handle) }) {
            if (blockStateTranscribe(call)) {
                val deadline = TimeSource.Monotonic.markNow() + 10.seconds
                while (!abortRequested(handle)) {
                    check(deadline.hasNotPassedNow()) { "fake streaming decode was never aborted" }
                }
            }
            abortRequested(handle)
        }
        if (aborted) {
            lastErrorMessage = "transcription cancelled"
            return WhisperStatus.CANCELLED
        }
        val produced = streamSegments(call)
        val visible = ArrayList<FakeSegment>()
        for ((i, segment) in produced.withIndex()) {
            visible += segment
            setResults(state, visible.toList())
            val status = listener?.onNewSegments(i, 1) ?: WhisperStatus.OK
            if (status != WhisperStatus.OK) {
                setResults(state, emptyList())
                lastErrorMessage = "new_segment_callback stopped the transcription with status $status"
                return status
            }
        }
        val status = stateTranscribeStatus(call)
        if (status != WhisperStatus.OK) {
            setResults(state, emptyList())
            lastErrorMessage = "fake streaming decode failure"
        } else {
            recordLanguage(state, decodedLanguage(params.language))
        }
        return status
    }

    private fun setResults(state: Long, segments: List<FakeSegment>) {
        stateResults.update { it + (state to segments) }
    }

    override fun stateSegmentCount(state: Long): RawIntResult {
        checkStateAlive(state)
        return RawIntResult(WhisperStatus.OK, stateResults.load()[state].orEmpty().size)
    }

    override fun stateSegment(state: Long, index: Int): RawSegmentResult {
        checkStateAlive(state)
        val segment = stateResults.load()[state].orEmpty().getOrNull(index) ?: return RawSegmentResult(WhisperStatus.INVALID_ARGUMENT)
        return RawSegmentResult(WhisperStatus.OK, segment.startMs, segment.endMs, 0.1f, segment.text.encodeToByteArray())
    }

    override fun stateSegmentTokens(state: Long, index: Int): RawTokensResult {
        checkStateAlive(state)
        val segment = stateResults.load()[state].orEmpty().getOrNull(index) ?: return RawTokensResult(WhisperStatus.INVALID_ARGUMENT)
        return RawTokensResult(WhisperStatus.OK, segment.tokens.toIntArray())
    }

    override fun stateSegmentTokenData(state: Long, index: Int): RawTokenDataResult {
        checkStateAlive(state)
        val segment = stateResults.load()[state].orEmpty().getOrNull(index)
            ?: return RawTokenDataResult(WhisperStatus.INVALID_ARGUMENT)
        tokenDataReads.add(index)
        return fakeTokenData(segment.timed.ifEmpty { listOf(FakeToken(segment.text, segment.startMs, segment.endMs)) })
    }

    override fun resamplerCreate(inputRate: Int, channels: Int, format: Int): RawHandleResult {
        val h = nextResampler.fetchAndAdd(1L)
        resamplers.update { it + (h to FakeResampler(inputRate, channels, format)) }
        createdResamplers.add(h)
        return RawHandleResult(WhisperStatus.OK, h)
    }

    override fun resamplerFree(resampler: Long) {
        check(resampler in createdResamplers.items) { "free of unknown resampler $resampler" }
        check(resampler !in freedResamplers.items) { "double free of resampler $resampler" }
        freedResamplers.add(resampler)
    }

    private fun liveResampler(h: Long): FakeResampler {
        check(h !in freedResamplers.items) { "use of freed resampler $h" }
        return checkNotNull(resamplers.load()[h]) { "unknown resampler $h" }
    }

    override fun resamplerMaxOutput(resampler: Long, frames: Int): Long {
        val r = liveResampler(resampler)
        return (frames.toLong() * 16_000 + r.inRate - 1) / r.inRate + 1
    }

    override fun resamplerProcessF32(resampler: Long, input: FloatArray, frames: Int, channels: Int, output: FloatArray): RawIntResult {
        val r = liveResampler(resampler)
        check(r.format == PcmFormat.F32 && r.channels == channels)
        conversions.add("stream-f32:$frames:$channels:${r.inRate}")
        return streamConvert(r, frames, output) { f ->
            (0 until channels).sumOf { input[f * channels + it].toDouble() }.toFloat() / channels
        }
    }

    override fun resamplerProcessS16(resampler: Long, input: ShortArray, frames: Int, channels: Int, output: FloatArray): RawIntResult {
        val r = liveResampler(resampler)
        check(r.format == PcmFormat.S16 && r.channels == channels)
        conversions.add("stream-s16:$frames:$channels:${r.inRate}")
        return streamConvert(r, frames, output) { f ->
            (0 until channels).sumOf { input[f * channels + it] / 32768.0 }.toFloat() / channels
        }
    }

    override fun resamplerFlush(resampler: Long, output: FloatArray): RawIntResult {
        liveResampler(resampler)
        conversions.add("stream-flush")
        return RawIntResult(WhisperStatus.OK, 0)
    }

    /** Stateful nearest-neighbour decimation: output k takes input frame floor(k * inRate / 16000). */
    private inline fun streamConvert(r: FakeResampler, frames: Int, output: FloatArray, mono: (Int) -> Float): RawIntResult {
        val base = r.inTotal
        r.inTotal += frames
        var n = 0
        while (true) {
            val src = r.outTotal * r.inRate / 16_000
            if (src >= r.inTotal) break
            if (n >= output.size) return RawIntResult(WhisperStatus.BUFFER_TOO_SMALL, n)
            output[n++] = mono((src - base).toInt())
            r.outTotal++
        }
        return RawIntResult(WhisperStatus.OK, n)
    }

    /** ceil(frames * 16000 / rate), like the native resampler. */
    override fun resampledLength(frames: Int, sampleRate: Int): Long {
        if (frames < 0 || sampleRate <= 0) return -1
        return (frames.toLong() * 16_000 + sampleRate - 1) / sampleRate
    }

    override fun convertF32(input: FloatArray, frames: Int, channels: Int, sampleRate: Int, output: FloatArray): RawIntResult {
        conversions.add("f32:$frames:$channels:$sampleRate")
        return fakeConvert(frames, sampleRate, output) { f ->
            (0 until channels).sumOf { input[f * channels + it].toDouble() }.toFloat() /
                channels
        }
    }

    override fun convertS16(input: ShortArray, frames: Int, channels: Int, sampleRate: Int, output: FloatArray): RawIntResult {
        conversions.add("s16:$frames:$channels:$sampleRate")
        return fakeConvert(frames, sampleRate, output) { f ->
            (0 until channels).sumOf { input[f * channels + it] / 32768.0 }.toFloat() /
                channels
        }
    }

    /** Nearest-neighbour "resampling" of the downmixed signal: good enough to check data flow. */
    private inline fun fakeConvert(frames: Int, sampleRate: Int, output: FloatArray, mono: (Int) -> Float): RawIntResult {
        val needed = resampledLength(frames, sampleRate).toInt()
        if (output.size < needed) return RawIntResult(WhisperStatus.BUFFER_TOO_SMALL, needed)
        for (i in 0 until needed) {
            val src = (i.toLong() * sampleRate / 16_000).toInt().coerceAtMost(frames - 1)
            output[i] = if (src >= 0) mono(src) else 0f
        }
        return RawIntResult(WhisperStatus.OK, needed)
    }

    override fun statusName(status: Int): String = "KGGML_STATUS_$status"

    override fun lastError(): String = lastErrorMessage
}
