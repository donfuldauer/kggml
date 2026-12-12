package com.donfuldauer.kggml.audio

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import kotlin.concurrent.atomics.AtomicBoolean
import kotlin.concurrent.atomics.AtomicReference
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.channels.BufferOverflow
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.FlowCollector
import kotlinx.coroutines.flow.flow

/**
 * Microphone capture as a cold flow of float PCM chunks, ready for `WhisperEngine.transcribeStream`:
 *
 * ```kotlin
 * val mic = MicrophoneCapture()
 * val format = mic.format()
 * engine.transcribeStream(mic.frames(), sampleRate = format.sampleRate, channels = format.channels).collect { … }
 * ```
 *
 * The app holds the microphone permission before collecting (`RECORD_AUDIO` on Android,
 * `NSMicrophoneUsageDescription` on iOS and macOS); the library never requests it (module README). The class holds no
 * resource outside a collection, so it is not `AutoCloseable`.
 *
 * @property config requested format, chunking and buffering.
 */
@ExperimentalKggmlApi
public class MicrophoneCapture internal constructor(
    public val config: MicrophoneConfig,
    private val microphone: PlatformMicrophone,
) {
    /** A capture of this platform's default microphone with [config]. */
    public constructor(config: MicrophoneConfig = MicrophoneConfig()) : this(config, platformMicrophone())

    private val capturing = AtomicBoolean(false)
    private val negotiated = AtomicReference<CaptureFormat?>(null)

    /**
     * The format [frames] delivers on this device: [config]'s when the device supports it, else the nearest
     * supported one (Android, JVM). It does not open the microphone. Later collections of [frames] deliver exactly
     * this format, or fail with [AudioCaptureException.Reason.UNSUPPORTED_FORMAT] when the device changed meanwhile
     * (call [format] again then).
     *
     * @throws AudioCaptureException [AudioCaptureException.Reason.UNAVAILABLE] when the device has no usable input,
     *   [AudioCaptureException.Reason.UNSUPPORTED_FORMAT] when it supports none of the formats tried.
     */
    public suspend fun format(): CaptureFormat = microphone.format(config).also { negotiated.store(it) }

    /**
     * Opens the microphone when collected and emits chunks of [MicrophoneConfig.chunkMs] audio in [format],
     * interleaved, in `[-1, 1]`. Every chunk is a new array the collector may keep. Cancelling the collection stops and
     * releases the device; collecting again reopens it.
     *
     * The device is read on its own thread into a buffer of [MicrophoneConfig.bufferChunks] chunks, so a slow
     * collector does not lose audio until that buffer is full ([MicrophoneConfig.overflow]).
     *
     * One collection at a time per instance: a second, concurrent collection fails with
     * [AudioCaptureException.Reason.ALREADY_CAPTURING].
     *
     * @throws AudioCaptureException from the flow when capture fails (see [AudioCaptureException.Reason]).
     */
    public fun frames(): Flow<FloatArray> = flow {
        if (!capturing.compareAndSet(expectedValue = false, newValue = true)) {
            throw AudioCaptureException(
                AudioCaptureException.Reason.ALREADY_CAPTURING,
                "This MicrophoneCapture is already being collected; use one collection at a time per instance",
            )
        }
        try {
            capture(microphone, config, negotiated.load())
        } finally {
            capturing.store(false)
        }
    }
}

/**
 * Runs one capture session: starts [microphone] into a bounded buffer and emits its chunks until the collector stops,
 * the microphone fails or the buffer overflows. The microphone is stopped and released before this returns.
 */
private suspend fun FlowCollector<FloatArray>.capture(
    microphone: PlatformMicrophone,
    config: MicrophoneConfig,
    expected: CaptureFormat?,
) = coroutineScope {
    val dropOldest = config.overflow == CaptureOverflow.DROP_OLDEST
    val channel = Channel<FloatArray>(
        capacity = config.bufferChunks,
        onBufferOverflow = if (dropOldest) BufferOverflow.DROP_OLDEST else BufferOverflow.SUSPEND,
    )
    val sink = ChannelSink(channel, config.bufferChunks)
    val session = microphone.start(config, expected, this, sink)
    try {
        for (chunk in channel) emit(chunk)
    } finally {
        session.close()
    }
    sink.failure()?.let { throw it }
}

/**
 * Feeds a capture's [channel] from the microphone's thread. A failure is kept and the channel closed normally, so the
 * chunks already buffered are still delivered and the failure is then rethrown as the very same instance.
 */
private class ChannelSink(private val channel: Channel<FloatArray>, private val bufferChunks: Int) : CaptureSink {
    private val error = AtomicReference<AudioCaptureException?>(null)

    fun failure(): AudioCaptureException? = error.load()

    override fun onChunk(chunk: FloatArray): Boolean {
        val result = channel.trySend(chunk)
        if (result.isSuccess) return true
        if (!result.isClosed) {
            onError(
                AudioCaptureException(
                    AudioCaptureException.Reason.OVERFLOW,
                    "$bufferChunks microphone chunks were waiting for the collector (CaptureOverflow.FAIL); " +
                        "collect faster, raise MicrophoneConfig.bufferChunks or use CaptureOverflow.DROP_OLDEST",
                ),
            )
        }
        return false
    }

    override fun onError(error: Throwable) {
        if (this.error.compareAndSet(null, error.toCaptureException())) {
            val _ = channel.close() // false only when already closed: the first failure wins either way.
        }
    }
}

/** This exception as an [AudioCaptureException]: unchanged when it is one, else wrapped as a platform error. */
internal fun Throwable.toCaptureException(): AudioCaptureException = when (this) {
    is AudioCaptureException -> this
    is CancellationException -> AudioCaptureException(
        AudioCaptureException.Reason.PLATFORM_ERROR,
        "Microphone capture was cancelled: $message",
        this,
    )
    else -> AudioCaptureException(
        AudioCaptureException.Reason.PLATFORM_ERROR,
        "Microphone capture failed: ${this::class.simpleName}: $message",
        this,
    )
}
