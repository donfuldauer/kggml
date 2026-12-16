package com.donfuldauer.kggml.audio

import kotlin.concurrent.atomics.AtomicReference
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch

/**
 * One platform's microphone, behind [MicrophoneCapture]: the shared buffering, overflow and single-collection logic
 * lives in `commonMain` and is tested with fakes of this interface.
 */
internal interface PlatformMicrophone {
    /** The format [start] will deliver for [config], without opening the device. */
    suspend fun format(config: MicrophoneConfig): CaptureFormat

    /**
     * Opens the device and starts delivering chunks of [MicrophoneConfig.chunkMs] to [sink], from any thread. Work it
     * launches runs in [scope], which the capture waits for before it completes. Failures to open may be thrown here
     * or reported to [sink]; failures while capturing go to [sink]. Closing the result stops and releases the device
     * without waiting for a pending read.
     *
     * [expected] is the format the caller was told by [format] (`null` when it never asked): when the device would
     * now deliver another one, capture fails with [AudioCaptureException.Reason.UNSUPPORTED_FORMAT] instead of
     * silently emitting audio in a format the caller does not know.
     */
    fun start(config: MicrophoneConfig, expected: CaptureFormat?, scope: CoroutineScope, sink: CaptureSink): AutoCloseable
}

/** Where a [PlatformMicrophone] delivers audio. Thread-safe. */
internal interface CaptureSink {
    /** Delivers one chunk (a fresh array). Returns `false` when capture is over and the producer should stop. */
    fun onChunk(chunk: FloatArray): Boolean

    /** Ends capture with [error] (wrapped as an [AudioCaptureException] when it is not one); the first error wins. */
    fun onError(error: Throwable)
}

/** The current platform's microphone. */
internal expect fun platformMicrophone(): PlatformMicrophone

/** An open, pull-based input line (Android `AudioRecord`, JVM `TargetDataLine`). */
internal interface BlockingLine {
    /** The format [read] delivers. */
    val format: CaptureFormat

    /**
     * Reads up to [length] interleaved floats into [buffer] at [offset], blocking until some are available. Returns
     * the number read (`0` only when none were available yet).
     *
     * @throws AudioCaptureException when the device fails (e.g. [AudioCaptureException.Reason.DEVICE_LOST]).
     */
    fun read(buffer: FloatArray, offset: Int, length: Int): Int

    /**
     * Makes a [read] blocked on another thread return promptly (it may then return less, or throw), so a cancelled
     * capture never waits for audio that may not come. Called from any thread; [close] still follows on the reading
     * thread.
     */
    fun interrupt()

    /** Stops and releases the device. */
    fun close()
}

/**
 * A [PlatformMicrophone] over a pull-based [BlockingLine]: one coroutine on [dispatcher] (an I/O dispatcher, since the
 * reads block) opens the line, fills each chunk completely and hands it to the sink, and closes the line when the
 * capture ends, fails or is cancelled.
 */
internal abstract class BlockingMicrophone(private val dispatcher: CoroutineDispatcher) : PlatformMicrophone {
    /** Opens the device for [config]. @throws AudioCaptureException when it cannot be opened. */
    abstract fun open(config: MicrophoneConfig): BlockingLine

    final override fun start(
        config: MicrophoneConfig,
        expected: CaptureFormat?,
        scope: CoroutineScope,
        sink: CaptureSink,
    ): AutoCloseable {
        val current = AtomicReference<BlockingLine?>(null)
        val job = scope.launch(dispatcher) {
            try {
                val line = open(config)
                current.store(line)
                try {
                    checkFormat(line.format, expected)
                    val chunkSize = line.format.samplesIn(config.chunkMs)
                    while (isActive) {
                        val chunk = FloatArray(chunkSize)
                        var filled = 0
                        while (filled < chunkSize && isActive) {
                            filled += line.read(chunk, filled, chunkSize - filled)
                        }
                        if (filled < chunkSize || !sink.onChunk(chunk)) break
                    }
                } finally {
                    current.store(null)
                    line.close()
                }
            } catch (e: CancellationException) {
                throw e
            } catch (
                @Suppress("TooGenericExceptionCaught") e: Throwable, // Any platform failure (an Error too) ends capture, typed.
            ) {
                // A read interrupted by cancellation may fail; the collector is gone then, so nothing is reported.
                if (isActive) sink.onError(e)
            }
        }
        return AutoCloseable {
            job.cancel()
            current.load()?.interrupt()
        }
    }
}

/** Fails when the device now delivers another format than the one [MicrophoneCapture.format] reported. */
internal fun checkFormat(actual: CaptureFormat, expected: CaptureFormat?) {
    if (expected != null && actual != expected) {
        throw AudioCaptureException(
            AudioCaptureException.Reason.UNSUPPORTED_FORMAT,
            "The microphone now delivers $actual, not the $expected format() reported (the input device changed); " +
                "call format() again and pass its result to the consumer",
        )
    }
}
