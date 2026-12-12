package com.donfuldauer.kggml.audio

import kotlin.concurrent.atomics.AtomicBoolean
import kotlinx.coroutines.CoroutineScope

/** The app's record permission, as the Apple platforms report it. */
internal enum class RecordPermission { GRANTED, DENIED, UNDETERMINED }

/** Maps an `AVAudioSessionRecordPermission` / `AVAudioApplicationRecordPermission` raw value (four-char codes). */
internal fun recordPermissionOf(raw: ULong?): RecordPermission = when (raw) {
    PERMISSION_DENIED -> RecordPermission.DENIED
    PERMISSION_UNDETERMINED -> RecordPermission.UNDETERMINED
    // 'grnt', or a value this version does not know: capture proceeds (a denied microphone would deliver silence).
    else -> RecordPermission.GRANTED
}

private const val PERMISSION_DENIED = 0x64656e79uL // 'deny'
private const val PERMISSION_UNDETERMINED = 0x756e6474uL // 'undt'

/**
 * The app's audio session (iOS `AVAudioSession`; a no-op on macOS, which has none). Behind an interface so the session
 * handling of [TapMicrophone] is tested with fakes on every platform.
 */
internal interface AudioSessionControl {
    /** The record permission, read without touching the session's configuration. */
    fun recordPermission(): RecordPermission

    /** Configures the session for [mode] (never [AppleAudioSession.UNMANAGED]) and activates it. */
    fun activate(mode: AppleAudioSession)

    /** Deactivates the session, notifying other apps. */
    fun deactivate()

    /** Calls [onBegan] (on any thread) when an interruption begins, until the result is closed. */
    fun observeInterruptions(onBegan: () -> Unit): AutoCloseable
}

/** Receives what an [AudioInput] produces, on its audio thread. */
internal interface AudioInputListener {
    /** Interleaved float samples in the format the input was started with; any length. */
    fun onSamples(samples: FloatArray)

    /** The hardware configuration changed (a route change): the input stopped and must be restarted. */
    fun onConfigurationChange()

    /** The input failed. */
    fun onError(error: Throwable)
}

/** A push-based input (an `AVAudioEngine` input-node tap and its converter). */
internal interface AudioInput {
    /**
     * Starts delivering audio converted to [format] to [listener], in taps of about [tapMs] milliseconds.
     *
     * @throws AudioCaptureException [AudioCaptureException.Reason.DEVICE_LOST] when there is no input, or
     *   [AudioCaptureException.Reason.UNAVAILABLE] when it cannot start.
     */
    fun start(format: CaptureFormat, tapMs: Int, listener: AudioInputListener)

    /** Stops delivering audio; no listener call follows its return. */
    fun stop()
}

/**
 * The Apple microphone: an [AudioInput] that always delivers the configured format, cut into chunks here, plus the
 * session handling of [MicrophoneConfig.appleSession]:
 * - a record permission that is not granted fails with [AudioCaptureException.Reason.PERMISSION_DENIED] before the
 *   session is touched;
 * - [AppleAudioSession.RECORD] / [AppleAudioSession.PLAY_AND_RECORD] activate the session at the start and deactivate
 *   it at the end; [AppleAudioSession.UNMANAGED] never touches it;
 * - an interruption ends capture with [AudioCaptureException.Reason.INTERRUPTED];
 * - a configuration change restarts the input for the new hardware format, transparently; when no input is left, it
 *   ends capture with [AudioCaptureException.Reason.DEVICE_LOST].
 */
internal class TapMicrophone(
    private val session: AudioSessionControl,
    private val input: AudioInput,
) : PlatformMicrophone {
    override suspend fun format(config: MicrophoneConfig): CaptureFormat =
        CaptureFormat(config.sampleRate, config.channels)

    override fun start(
        config: MicrophoneConfig,
        expected: CaptureFormat?,
        scope: CoroutineScope,
        sink: CaptureSink,
    ): AutoCloseable {
        val permission = session.recordPermission()
        if (permission != RecordPermission.GRANTED) {
            throw AudioCaptureException(
                AudioCaptureException.Reason.PERMISSION_DENIED,
                "Microphone permission is ${permission.name.lowercase()}: request record permission " +
                    "(NSMicrophoneUsageDescription) before collecting MicrophoneCapture.frames()",
            )
        }
        val manageSession = config.appleSession != AppleAudioSession.UNMANAGED
        if (manageSession) session.activate(config.appleSession)
        var interruptions: AutoCloseable? = null
        val format = CaptureFormat(config.sampleRate, config.channels)
        val listener = TapListener(input, format, config.chunkMs, sink)
        try {
            interruptions = session.observeInterruptions {
                sink.onError(
                    AudioCaptureException(
                        AudioCaptureException.Reason.INTERRUPTED,
                        "The audio session was interrupted (a call, Siri or an alarm); collect again once it ends",
                    ),
                )
            }
            listener.start()
        } catch (
            @Suppress("TooGenericExceptionCaught") e: Throwable, // Undo the session setup, then rethrow unchanged.
        ) {
            // Closed under the listener's lock, so a configuration restart racing the failed start cannot run after it.
            val _ = runCatching { listener.close() }
            interruptions?.close()
            if (manageSession) session.deactivate()
            throw e
        }
        val observer = interruptions
        return AutoCloseable {
            try {
                listener.close()
            } finally {
                observer.close()
                if (manageSession) session.deactivate()
            }
        }
    }

    /**
     * Assembles the input's samples into chunks and restarts the input after a configuration change. Starting,
     * restarting and closing are serialized, and a restart after [close] does nothing, so a configuration change racing
     * the end of capture never leaves the input running.
     */
    private class TapListener(
        private val input: AudioInput,
        private val format: CaptureFormat,
        private val tapMs: Int,
        private val sink: CaptureSink,
    ) : AudioInputListener {
        private val assembler = ChunkAssembler(format.samplesIn(tapMs))
        private val lock = SpinLock()
        private var closed = false

        fun start() = lock.withLock { input.start(format, tapMs, this) }

        fun close() = lock.withLock {
            closed = true
            input.stop()
        }

        override fun onSamples(samples: FloatArray) = assembler.add(samples) { chunk -> sink.onChunk(chunk) }

        override fun onConfigurationChange() {
            try {
                lock.withLock {
                    if (!closed) {
                        input.stop()
                        input.start(format, tapMs, this)
                    }
                }
            } catch (
                @Suppress("TooGenericExceptionCaught") e: Throwable, // Reported to the collector, typed.
            ) {
                sink.onError(e)
            }
        }

        override fun onError(error: Throwable) = sink.onError(error)
    }
}

/**
 * A minimal non-reentrant lock for the rare, short sections of [TapMicrophone] (start, restart, stop of the input),
 * which run on the collector's thread and the system's notification thread; `commonMain` has no blocking lock.
 */
internal class SpinLock {
    private val held = AtomicBoolean(false)

    inline fun <T> withLock(block: () -> T): T {
        while (!held.compareAndSet(expectedValue = false, newValue = true)) {
            // Busy-wait: the holder only starts or stops the audio input.
        }
        try {
            return block()
        } finally {
            held.store(false)
        }
    }
}

/**
 * Cuts a stream of arbitrarily sized sample arrays into fresh arrays of exactly [chunkSize] floats. Not thread-safe:
 * one producer thread at a time.
 */
internal class ChunkAssembler(private val chunkSize: Int) {
    init {
        require(chunkSize > 0) { "chunkSize must be > 0, was $chunkSize" }
    }

    private var chunk = FloatArray(chunkSize)
    private var filled = 0

    /** Appends [samples] and passes every completed chunk to [emit], stopping early once [emit] returns `false`. */
    fun add(samples: FloatArray, emit: (FloatArray) -> Boolean) {
        var offset = 0
        while (offset < samples.size) {
            val count = minOf(chunkSize - filled, samples.size - offset)
            samples.copyInto(chunk, destinationOffset = filled, startIndex = offset, endIndex = offset + count)
            filled += count
            offset += count
            if (filled == chunkSize) {
                val full = chunk
                chunk = FloatArray(chunkSize)
                filled = 0
                if (!emit(full)) return
            }
        }
    }
}
