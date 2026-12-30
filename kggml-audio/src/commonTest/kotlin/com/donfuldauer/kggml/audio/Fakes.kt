package com.donfuldauer.kggml.audio

import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope

/** A push microphone driven by the test: [start] runs [onStart] with the sink, then the test may push more. */
internal class FakeMicrophone(
    private val format: CaptureFormat? = null,
    private val onStart: (CaptureSink) -> Unit = {},
) : PlatformMicrophone {
    var starts = 0
    var closes = 0
    var sink: CaptureSink? = null
    var expected: CaptureFormat? = null

    override suspend fun format(config: MicrophoneConfig): CaptureFormat =
        format ?: CaptureFormat(config.sampleRate, config.channels)

    override fun start(config: MicrophoneConfig, expected: CaptureFormat?, scope: CoroutineScope, sink: CaptureSink): AutoCloseable {
        starts++
        this.expected = expected
        this.sink = sink
        onStart(sink)
        return AutoCloseable { closes++ }
    }
}

/** A [BlockingLine] serving [reads] in order (each a function filling the buffer), then [afterReads]. */
internal class FakeLine(
    override val format: CaptureFormat,
    private val reads: ArrayDeque<(FloatArray, Int, Int) -> Int>,
    private val afterReads: (FloatArray, Int, Int) -> Int,
) : BlockingLine {
    var closed = false
    var interrupted = false
    var readCalls = 0

    override fun read(buffer: FloatArray, offset: Int, length: Int): Int {
        readCalls++
        val next = reads.removeFirstOrNull() ?: afterReads
        return next(buffer, offset, length)
    }

    override fun interrupt() {
        interrupted = true
    }

    override fun close() {
        closed = true
    }
}

/** A [BlockingMicrophone] opening the lines [open] returns. */
internal class FakeBlockingMicrophone(
    dispatcher: CoroutineDispatcher,
    private val format: CaptureFormat? = null,
    private val open: (MicrophoneConfig) -> BlockingLine,
) : BlockingMicrophone(dispatcher) {
    val opened = mutableListOf<BlockingLine>()

    override suspend fun format(config: MicrophoneConfig): CaptureFormat =
        format ?: CaptureFormat(config.sampleRate, config.channels)

    override fun open(config: MicrophoneConfig): BlockingLine = open.invoke(config).also { opened += it }
}

/** Records every session call. */
internal class FakeSession(var permission: RecordPermission = RecordPermission.GRANTED) : AudioSessionControl {
    val calls = mutableListOf<String>()
    var onInterruption: (() -> Unit)? = null
    var onReset: (() -> Unit)? = null
    var activateError: Throwable? = null

    override fun recordPermission(): RecordPermission = permission.also { calls += "permission" }

    override fun activate(mode: AppleAudioSession) {
        calls += "activate:$mode"
        activateError?.let { throw it }
    }

    override fun deactivate() {
        calls += "deactivate"
    }

    override fun observeInterruptions(onBegan: () -> Unit): AutoCloseable {
        calls += "observe"
        onInterruption = onBegan
        return AutoCloseable {
            calls += "unobserve"
            onInterruption = null
        }
    }

    override fun observeMediaServicesReset(onReset: () -> Unit): AutoCloseable {
        this.onReset = onReset
        return AutoCloseable { this.onReset = null }
    }
}

/** An [AudioInput] the test drives through [listener]. */
internal class FakeInput : AudioInput {
    val calls = mutableListOf<String>()
    var listener: AudioInputListener? = null
    var startError: (() -> Throwable)? = null
    var onStart: (AudioInputListener) -> Unit = {}
    var beforeStart: () -> Unit = {}
    var onAbandon: () -> Unit = {}

    override fun start(format: CaptureFormat, tapMs: Int, listener: AudioInputListener) {
        calls += "start:${format.sampleRate}/${format.channels}/$tapMs"
        beforeStart()
        startError?.let { throw it() }
        this.listener = listener
        onStart(listener)
    }

    override fun stop() {
        calls += "stop"
        listener = null
    }

    override fun abandon() {
        calls += "abandon"
        listener = null
        onAbandon()
    }
}

/** `size` floats counting up from [from]. */
internal fun ramp(from: Int, size: Int): FloatArray = FloatArray(size) { (from + it).toFloat() }
