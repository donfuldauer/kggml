package com.donfuldauer.kggml.llama.multimodal

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.NativeErrorCode
import com.donfuldauer.kggml.core.SerialDispatcherFactory
import com.donfuldauer.kggml.testing.ConcurrentLog
import com.donfuldauer.kggml.testing.ConcurrentSet
import com.donfuldauer.kggml.testing.FakeBackendDiagnostics
import com.donfuldauer.kggml.testing.NativeWorkGate
import kotlin.concurrent.atomics.AtomicInt

/** Opens a [SpeechSynthesizer] on [bridge]: the common entry point of the speech tests. */
internal suspend fun openTestSpeech(
    bridge: NativeSpeechBridge,
    config: BackendConfig = BackendConfig.CPU,
    available: Set<ComputeBackend> = setOf(ComputeBackend.CPU_ONLY),
    options: SpeechSynthesizerOptions = SpeechSynthesizerOptions(),
    dispatcherFactory: SerialDispatcherFactory = SerialDispatcherFactory.Default,
    diagnostics: FakeBackendDiagnostics = FakeBackendDiagnostics(),
): SpeechSynthesizer = SpeechSynthesizer.open(
    SpeechModelFiles("/models/tts.gguf", "/models/mmproj.gguf"),
    config,
    options,
    SpeechRuntime(SpeechBridgeHolder { bridge }, { available }, dispatcherFactory, diagnostics),
)

/** One [NativeSpeechBridge.begin] call. */
internal class BeginCall(val text: String, val options: RawSpeechOptions)

/**
 * Deterministic in-memory stand-in for the `kggml_llama_mtmd_tts.h` ABI: every segment yields [chunksPerSegment] chunks
 * of [CHUNK] samples, all holding the number of the segment, and an empty last one. A latched abort cancels [begin] and
 * [next], as the native code does. Handles are tracked, so a double free or a use after free fails the test.
 */
internal class FakeSpeechBridge(
    private val loadStatus: (backendKind: Int) -> Int = { 0 },
    private val infoStatus: Int = 0,
    private val speakerReference: Boolean = true,
    private val voices: List<String> = VOICES,
    private val chunksPerSegment: Int = 3,
    /** The last chunk of a segment carries audio, as Kokoro's do, instead of being an empty one after it. */
    private val audioInLastChunk: Boolean = false,
    /** Status of begin for a text. */
    var beginStatus: (String) -> Int = { 0 },
    /** Status of the n-th next call (from 1) of a segment. */
    var nextStatus: (Int) -> Int = { 0 },
) : NativeSpeechBridge {
    private val nextHandle = AtomicInt(100)
    private val liveHandles = ConcurrentSet<Long>()
    private val aborts = ConcurrentSet<Long>()
    private val segment = AtomicInt(0)
    private val step = AtomicInt(-1)

    val loads = ConcurrentLog<RawSpeechParams>()
    val begins = ConcurrentLog<BeginCall>()
    val gate = NativeWorkGate()
    val live: Set<Long> get() = liveHandles.items

    override fun lastError(): String = "fake detail"

    override fun load(params: RawSpeechParams): RawSpeechHandle {
        loads.add(params)
        val status = loadStatus(params.backend)
        if (status != 0) return RawSpeechHandle(status)
        val handle = nextHandle.addAndFetch(1).toLong()
        liveHandles.add(handle)
        return RawSpeechHandle(0, handle)
    }

    override fun free(tts: Long) {
        requireLive(tts)
        liveHandles.remove(tts)
    }

    override fun info(tts: Long): RawSpeechInfo {
        requireLive(tts)
        return if (infoStatus != 0) RawSpeechInfo(infoStatus) else RawSpeechInfo(0, RATE, voices, speakerReference)
    }

    override fun begin(tts: Long, text: String, options: RawSpeechOptions): Int {
        requireLive(tts)
        begins.add(BeginCall(text, options))
        if (tts in aborts) return NativeErrorCode.CANCELLED.code
        val _ = segment.addAndFetch(1)
        step.store(0)
        return beginStatus(text)
    }

    override fun next(tts: Long): RawSpeechChunk {
        requireLive(tts)
        return gate.run({ tts in aborts }) {
            val n = step.addAndFetch(1)
            val status = if (tts in aborts) NativeErrorCode.CANCELLED.code else nextStatus(n)
            when {
                status != 0 -> RawSpeechChunk(status, FloatArray(0), done = true)
                n > chunksPerSegment -> RawSpeechChunk(0, FloatArray(0), done = true)
                else -> RawSpeechChunk(0, FloatArray(CHUNK) { segment.load().toFloat() }, done = audioInLastChunk && n == chunksPerSegment)
            }
        }
    }

    override fun requestAbort(tts: Long) {
        requireLive(tts)
        aborts.add(tts)
    }

    override fun clearAbort(tts: Long) = aborts.remove(tts)

    private fun requireLive(tts: Long) = check(tts in live) { "call on dead handle $tts" }

    companion object {
        const val RATE = 24_000
        const val CHUNK = 4
        val VOICES = listOf("first", "second")
    }
}
