package com.donfuldauer.kggml.transcribe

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

/** Opens a [TranscribeEngine] on [bridge]: the common entry point of the transcribe tests. */
internal suspend fun openTestEngine(
    bridge: NativeTranscribeBridge,
    config: BackendConfig = BackendConfig.CPU,
    available: Set<ComputeBackend> = setOf(ComputeBackend.CPU_ONLY),
    options: TranscribeEngineOptions = TranscribeEngineOptions(),
    modelPath: String = "/models/moonshine-streaming-tiny.gguf",
    dispatcherFactory: SerialDispatcherFactory = SerialDispatcherFactory.Default,
    diagnostics: BackendDiagnostics = FakeBackendDiagnostics(),
): TranscribeEngine = TranscribeEngine.open(
    modelPath = modelPath,
    backendConfig = config,
    options = options,
    bridges = TranscribeBridgeHolder { bridge },
    availableBackends = { available },
    dispatcherFactory = dispatcherFactory,
    diagnostics = diagnostics,
)

/** One `kggml_transcribe_stream_begin` call. */
internal data class StreamBegin(
    val context: Long,
    val language: String?,
    val minDecodeIntervalMs: Int,
    val chunkMs: Int = -1,
)

/**
 * Deterministic in-memory stand-in for the `kggml_transcribe.h` ABI and the runtime's PCM converter.
 *
 * - [init] returns [initStatus] for the requested backend kind (default OK) and tracks the context.
 * - [run] (one-shot) behaves like the native wrapper: a latched abort cancels before any work; the call then passes
 *   the [gate] (tests may block it until an abort arrives) and yields [runText] as one segment over the whole input.
 * - Streaming: every [wordSamples] of audio fed "decodes" one more word ([word]); every word but the newest is
 *   committed, the newest is tentative; [streamFinalize] commits the rest (and a last word for a partial step). Each
 *   feed passes the [gate]. A latched abort cancels a feed and ends the stream, as transcribe.cpp does.
 * - PCM: nearest-sample downmix + resample (enough to check lengths and wiring; the real converter is tested natively).
 * - Every context and resampler is tracked so tests can assert that each is freed exactly once.
 */
@Suppress("TooManyFunctions") // One function per C ABI entry point.
internal class FakeTranscribeBridge(
    /** Status returned by init per requested backend kind. */
    val initStatus: (backendKind: Int) -> Int = { TranscribeStatus.OK },
    /** Whether the model streams (`kggml_transcribe_supports_streaming`). */
    var streaming: Boolean = true,
    /** The model's declared languages. */
    var languages: List<String> = listOf("en"),
    /** Effective backend name reported by model info (`null` = the requested one). */
    var reportedBackend: String? = null,
    /** The transcript of a one-shot run of `count` samples. */
    var runText: (count: Int) -> String = { " hello world" },
    /** Forced status of run / feed after the gate (e.g. NATIVE_FAILURE / OUT_OF_MEMORY). */
    var inferenceStatus: Int = TranscribeStatus.OK,
    /** Samples of fed audio per decoded word. */
    var wordSamples: Int = 8_000,
    /** Text of word `index`. */
    var word: (index: Int) -> String = { " w$it" },
    /** The stream chunk sizes the model offers (`kggml_transcribe_stream_chunk_ms`), default first. */
    var chunkSizesMs: List<Int> = emptyList(),
    /** The model family (`kggml_transcribe_model_family`). */
    val family: String = "moonshine_streaming",
    /** Fewest samples a non-empty one-shot run accepts (the parakeet family: one 10 ms mel hop, 160). */
    val minRunSamples: Int = 0,
) : NativeTranscribeBridge {
    private class Stream(var language: String?, var fed: Long = 0L, var committedWords: Int = 0, var words: Int = 0)

    private val nextHandle = AtomicInt(4000)
    private val liveRef = ConcurrentSet<Long>()
    private val resamplersRef = ConcurrentSet<Long>()
    private val aborts = ConcurrentSet<Long>()
    private val backendOf = AtomicReference<Map<Long, Int>>(emptyMap())
    private val streams = AtomicReference<Map<Long, Stream>>(emptyMap())
    private val results = AtomicReference<Map<Long, Pair<String, Int>>>(emptyMap())

    val inits = ConcurrentLog<RawContextParams>()
    val runs = ConcurrentLog<Pair<Int, String?>>()
    val begins = ConcurrentLog<StreamBegin>()
    val feeds = ConcurrentLog<Int>()
    val finalizes = ConcurrentLog<Long>()
    val resets = ConcurrentLog<Long>()
    val frees = ConcurrentLog<Long>()
    var lastErrorText = ""

    /** Every run and feed passes through it (call counts, blocking until aborted). */
    val gate = NativeWorkGate()

    val live: Set<Long> get() = liveRef.items

    val liveResamplers: Set<Long> get() = resamplersRef.items

    override fun moduleVersion(): String = "1.0.0"

    override fun upstreamVersion(): String = "fake-transcribe"

    override fun upstreamCommit(): String = "0".repeat(40)

    override fun families(): String = "moonshine_streaming, other"

    override fun statusName(status: Int): String = "KGGML_STATUS_$status"

    override fun lastError(): String = lastErrorText

    override fun runtimeLastError(): String = "runtime: $lastErrorText"

    override fun init(params: RawContextParams): RawHandleResult {
        inits.add(params)
        val status = initStatus(params.backend)
        if (status != TranscribeStatus.OK) {
            lastErrorText = "init failed for backend ${params.backend}"
            return RawHandleResult(status, 0L)
        }
        val handle = nextHandle.addAndFetch(1).toLong()
        backendOf.update { it + (handle to params.backend) }
        liveRef.add(handle)
        return RawHandleResult(TranscribeStatus.OK, handle)
    }

    override fun free(context: Long) {
        frees.add(context)
        check(context in live) { "double free / unknown context $context" }
        liveRef.remove(context)
        aborts.remove(context)
        streams.update { it - context }
    }

    override fun modelInfo(context: Long): RawModelInfo {
        check(context in live) { "modelInfo on dead context $context" }
        val name = reportedBackend ?: when (backendOf.load().getValue(context)) {
            TranscribeBackendKind.METAL -> "Metal"
            TranscribeBackendKind.VULKAN -> "Vulkan"
            else -> "CPU"
        }
        return RawModelInfo(
            status = TranscribeStatus.OK,
            family = family.encodeToByteArray(),
            variant = "tiny".encodeToByteArray(),
            backendName = name.encodeToByteArray(),
            languageCount = languages.size,
            detectsLanguage = false,
            supportsStreaming = streaming,
        )
    }

    override fun language(context: Long, index: Int): RawTextResult =
        languages.getOrNull(index)?.let { RawTextResult(TranscribeStatus.OK, it.encodeToByteArray()) }
            ?: RawTextResult(TranscribeStatus.INVALID_ARGUMENT)

    override fun run(context: Long, samples: FloatArray, count: Int, language: String?): Int {
        check(context in live) { "run on dead context $context" }
        runs.add(count to language)
        if (aborted(context)) return TranscribeStatus.CANCELLED
        if (count < 0 || (0 until count).any { !samples[it].isFinite() }) { // empty input is a valid run, as natively
            lastErrorText = "invalid samples"
            return TranscribeStatus.INVALID_ARGUMENT
        }
        if (count in 1 until minRunSamples) {
            lastErrorText = "audio too short"
            return TranscribeStatus.INVALID_ARGUMENT
        }
        return gate.run({ abortRequested(context) }) {
            when {
                abortRequested(context) -> cancelled()
                inferenceStatus != TranscribeStatus.OK -> forced()
                else -> {
                    results.update { it + (context to (runText(count) to count)) }
                    TranscribeStatus.OK
                }
            }
        }
    }

    override fun result(context: Long): RawRunResult {
        val text = results.load()[context]?.first ?: return RawRunResult(TranscribeStatus.OK)
        return RawRunResult(
            status = TranscribeStatus.OK,
            text = text.encodeToByteArray(),
            language = ByteArray(0),
            segmentCount = if (text.isEmpty()) 0 else 1,
        )
    }

    override fun segment(context: Long, index: Int): RawSegment {
        val (text, count) = results.load()[context] ?: return RawSegment(TranscribeStatus.INVALID_ARGUMENT)
        if (index != 0) return RawSegment(TranscribeStatus.INVALID_ARGUMENT)
        return RawSegment(TranscribeStatus.OK, text.encodeToByteArray(), 0L, count * 1_000L / SAMPLE_RATE)
    }

    override fun streamBegin(context: Long, language: String?, minDecodeIntervalMs: Int, chunkMs: Int): Int {
        check(context in live) { "streamBegin on dead context $context" }
        begins.add(StreamBegin(context, language, minDecodeIntervalMs, chunkMs))
        if (!streaming) return TranscribeStatus.INVALID_ARGUMENT
        if (chunkMs != -1 && chunkMs !in chunkSizesMs) return TranscribeStatus.INVALID_ARGUMENT
        if (aborted(context)) return TranscribeStatus.CANCELLED
        streams.update { it + (context to Stream(language)) }
        return TranscribeStatus.OK
    }

    override fun streamChunkCount(context: Long): RawIntResult {
        check(context in live) { "streamChunkCount on dead context $context" }
        return RawIntResult(TranscribeStatus.OK, chunkSizesMs.size)
    }

    override fun streamChunkMs(context: Long, index: Int): RawIntResult {
        check(context in live) { "streamChunkMs on dead context $context" }
        val chunk = chunkSizesMs.getOrNull(index) ?: return RawIntResult(TranscribeStatus.INVALID_ARGUMENT)
        return RawIntResult(TranscribeStatus.OK, chunk)
    }

    override fun streamFeed(context: Long, samples: FloatArray, offset: Int, count: Int): RawFeedResult {
        check(context in live) { "streamFeed on dead context $context" }
        val stream = streams.load()[context] ?: return RawFeedResult(TranscribeStatus.INVALID_ARGUMENT)
        check(offset >= 0 && count > 0 && offset + count <= samples.size) { "feed out of bounds: $offset+$count" }
        feeds.add(count)
        if ((offset until offset + count).any { !samples[it].isFinite() }) {
            lastErrorText = "non-finite sample"
            return RawFeedResult(TranscribeStatus.INVALID_ARGUMENT)
        }
        if (aborted(context)) return endStream(context, cancelled())
        val status = gate.run({ abortRequested(context) }) {
            when {
                abortRequested(context) -> cancelled()
                inferenceStatus != TranscribeStatus.OK -> forced()
                else -> TranscribeStatus.OK
            }
        }
        if (status != TranscribeStatus.OK) return endStream(context, status)
        stream.fed += count
        val words = (stream.fed / wordSamples).toInt()
        val changed = words != stream.words
        stream.words = words
        stream.committedWords = maxOf(stream.committedWords, words - 1)
        return RawFeedResult(TranscribeStatus.OK, changed)
    }

    override fun streamFinalize(context: Long): Int {
        finalizes.add(context)
        val stream = streams.load()[context] ?: return TranscribeStatus.INVALID_ARGUMENT
        if (aborted(context)) return endStream(context, cancelled()).status
        if (stream.fed % wordSamples != 0L) stream.words += 1
        stream.committedWords = stream.words
        finished.update { it + (context to stream) }
        streams.update { it - context }
        return TranscribeStatus.OK
    }

    /** Streams that ended (finalized or failed): their text stays readable, as in transcribe.cpp. */
    private val finished = AtomicReference<Map<Long, Stream>>(emptyMap())

    override fun streamReset(context: Long): Int {
        resets.add(context)
        streams.update { it - context }
        finished.update { it - context }
        return TranscribeStatus.OK
    }

    override fun streamText(context: Long): RawStreamText {
        val stream = streams.load()[context] ?: finished.load()[context] ?: return RawStreamText(TranscribeStatus.OK)
        val committed = (0 until stream.committedWords).joinToString("") { word(it) }
        val tentative = (stream.committedWords until stream.words).joinToString("") { word(it) }
        return RawStreamText(TranscribeStatus.OK, committed.encodeToByteArray(), tentative.encodeToByteArray())
    }

    /** Whether a stream is active on [context] (begun, neither finalized, reset nor failed). */
    fun streamActive(context: Long): Boolean = context in streams.load()

    override fun requestAbort(context: Long) = aborts.add(context)

    override fun clearAbort(context: Long) = aborts.remove(context)

    override fun abortRequested(context: Long): Boolean = context in aborts

    override fun pcmResampledLength(frames: Long, sampleRate: Int): Long =
        if (frames < 0 || sampleRate <= 0) -1L else (frames * SAMPLE_RATE + sampleRate - 1) / sampleRate

    override fun pcmConvert(input: FloatArray, frames: Int, channels: Int, sampleRate: Int, output: FloatArray): RawIntResult {
        val length = pcmResampledLength(frames.toLong(), sampleRate).toInt()
        if (output.size < length) return RawIntResult(TranscribeStatus.BUFFER_TOO_SMALL)
        for (i in 0 until length) output[i] = downmixed(input, (i.toLong() * sampleRate / SAMPLE_RATE).toInt(), channels)
        return RawIntResult(TranscribeStatus.OK, length)
    }

    private val resamplerState = AtomicReference<Map<Long, LongArray>>(emptyMap())

    override fun resamplerCreate(sampleRate: Int, channels: Int): RawHandleResult {
        val handle = nextHandle.addAndFetch(1).toLong()
        resamplersRef.add(handle)
        // [in rate, channels, input frames consumed, output samples produced]
        resamplerState.update { it + (handle to longArrayOf(sampleRate.toLong(), channels.toLong(), 0L, 0L)) }
        return RawHandleResult(TranscribeStatus.OK, handle)
    }

    override fun resamplerFree(resampler: Long) {
        check(resampler in liveResamplers) { "double free / unknown resampler $resampler" }
        resamplersRef.remove(resampler)
    }

    override fun resamplerMaxOutput(resampler: Long, frames: Int): Long {
        val state = resamplerState.load().getValue(resampler)
        return frames * SAMPLE_RATE / state[0] + 2
    }

    override fun resamplerProcess(
        resampler: Long,
        input: FloatArray,
        frames: Int,
        channels: Int,
        output: FloatArray,
    ): RawIntResult {
        check(resampler in liveResamplers) { "process on dead resampler $resampler" }
        val state = resamplerState.load().getValue(resampler)
        val rate = state[0]
        val start = state[2]
        state[2] += frames
        // Output sample k maps to input frame k * rate / 16000; emit every k that falls into this chunk.
        val total = state[2] * SAMPLE_RATE / rate
        var written = 0
        while (state[3] < total) {
            val source = (state[3] * rate / SAMPLE_RATE - start).toInt().coerceIn(0, frames - 1)
            output[written++] = downmixed(input, source, channels)
            state[3] += 1
        }
        return RawIntResult(TranscribeStatus.OK, written)
    }

    override fun resamplerFlush(resampler: Long, output: FloatArray): RawIntResult = RawIntResult(TranscribeStatus.OK, 0)

    private fun downmixed(input: FloatArray, frame: Int, channels: Int): Float {
        var sum = 0f
        for (c in 0 until channels) sum += input[frame * channels + c]
        return sum / channels
    }

    /** A latched abort before any work: CANCELLED at once. */
    private fun aborted(context: Long): Boolean {
        if (!abortRequested(context)) return false
        lastErrorText = "an abort is latched on this context"
        return true
    }

    private fun endStream(context: Long, status: Int): RawFeedResult {
        streams.load()[context]?.let { stream -> finished.update { it + (context to stream) } }
        streams.update { it - context }
        return RawFeedResult(status)
    }

    private fun cancelled(): Int {
        lastErrorText = "aborted"
        return TranscribeStatus.CANCELLED
    }

    private fun forced(): Int {
        lastErrorText = "forced failure"
        return inferenceStatus
    }

    companion object {
        const val SAMPLE_RATE = 16_000

        /** [seconds] of a 440 Hz tone at 16 kHz with amplitude [amplitude] (speech for the energy gate). */
        fun tone(seconds: Double, amplitude: Float = 0.3f, rate: Int = SAMPLE_RATE, channels: Int = 1): FloatArray {
            val frames = (seconds * rate).toInt()
            return FloatArray(frames * channels) { i ->
                amplitude * kotlin.math.sin(2.0 * kotlin.math.PI * 440.0 * (i / channels) / rate).toFloat()
            }
        }

        /** [seconds] of silence at 16 kHz mono. */
        fun silence(seconds: Double): FloatArray = FloatArray((seconds * SAMPLE_RATE).toInt())
    }
}
