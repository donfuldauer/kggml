package com.donfuldauer.kggml.audio

import kotlin.concurrent.atomics.AtomicBoolean
import kotlin.coroutines.CoroutineContext
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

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

    /** Configures and activates the session again for a capture that has [activate]d it (after a media services reset). */
    fun reactivate(mode: AppleAudioSession): Unit = activate(mode)

    /** Deactivates the session, notifying other apps. */
    fun deactivate()

    /** Calls [onBegan] (on any thread) when an interruption begins, until the result is closed. */
    fun observeInterruptions(onBegan: () -> Unit): AutoCloseable

    /**
     * Calls [onReset] (on any thread) when the system's media services were restarted, until the result is closed: every
     * audio object is dead then and the session has its default configuration again.
     */
    fun observeMediaServicesReset(onReset: () -> Unit): AutoCloseable
}

/**
 * [platform], the one audio session of the process, shared by every capture that activates it (#528): only the last
 * one to end deactivates it, since a deactivation stops the audio of all of them.
 */
internal class SharedAudioSession(private val platform: AudioSessionControl) : AudioSessionControl by platform {
    private val lock = SpinLock()
    private var users = 0

    override fun activate(mode: AppleAudioSession) = lock.withLock {
        platform.activate(mode)
        users++
        Unit
    }

    override fun deactivate() = lock.withLock {
        users--
        if (users == 0) platform.deactivate()
    }
}

/** Receives what an [AudioInput] produces, on its audio thread. */
internal interface AudioInputListener {
    /** Interleaved float samples in the format the input was started with; any length. */
    fun onSamples(samples: FloatArray)

    /**
     * The hardware configuration changed (a route change): the input stopped and must be restarted. Only records the
     * request and returns: the system may call it on a thread that stopping or starting the input waits for.
     */
    fun onConfigurationChange()

    /** The input failed. */
    fun onError(error: Throwable)
}

/** A push-based input (an `AVAudioEngine` input-node tap and its converter). */
internal interface AudioInput {
    /**
     * Starts delivering audio converted to [format] to [listener], in taps of about [tapMs] milliseconds. Every start
     * makes new platform audio objects: a media services reset kills the existing ones, also while nothing captures.
     *
     * @throws AudioCaptureException [AudioCaptureException.Reason.DEVICE_LOST] when there is no input, or
     *   [AudioCaptureException.Reason.UNAVAILABLE] when it cannot start.
     */
    fun start(format: CaptureFormat, tapMs: Int, listener: AudioInputListener)

    /** Stops delivering audio and drops the platform's audio objects; no listener call follows its return. */
    fun stop()

    /** [stop] after a media services reset: drops the dead platform audio objects without calling them. */
    fun abandon()
}

/**
 * The Apple microphone: an [AudioInput] that always delivers the configured format, cut into chunks here, plus the
 * session handling of [MicrophoneConfig.appleSession]:
 * - a record permission that is not granted fails with [AudioCaptureException.Reason.PERMISSION_DENIED] before the
 *   session is touched;
 * - [AppleAudioSession.RECORD] / [AppleAudioSession.PLAY_AND_RECORD] activate the session at the start and deactivate
 *   it at the end; [AppleAudioSession.UNMANAGED] never touches it;
 * - an interruption ends capture with [AudioCaptureException.Reason.INTERRUPTED];
 * - a configuration change restarts the input for the new hardware format, transparently. While the system switches
 *   devices there may be no usable input for a moment (0 Hz while a Bluetooth headset connects), so a failed restart is
 *   repeated after each of [RESTART_DELAYS_MS]; then capture ends with the last failure,
 *   [AudioCaptureException.Reason.DEVICE_LOST] without an input or [AudioCaptureException.Reason.UNAVAILABLE] when it
 *   does not start;
 * - a media services reset activates the session again and restarts a new input the same way.
 *
 * Restarts run in the capture's scope on [restartContext], never on the thread that delivers the notification: for
 * `AVAudioEngine` that is an internal queue which tearing the engine down can wait for (#530).
 */
internal class TapMicrophone(
    private val session: AudioSessionControl,
    private val input: AudioInput,
    private val restartContext: CoroutineContext = Dispatchers.Default,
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
        val observers = mutableListOf<AutoCloseable>()
        val format = CaptureFormat(config.sampleRate, config.channels)
        val listener = TapListener(input, format, config.chunkMs, sink) {
            if (manageSession) session.reactivate(config.appleSession)
        }
        try {
            observers += session.observeInterruptions {
                sink.onError(
                    AudioCaptureException(
                        AudioCaptureException.Reason.INTERRUPTED,
                        "The audio session was interrupted (a call, Siri or an alarm); collect again once it ends",
                    ),
                )
            }
            observers += session.observeMediaServicesReset(listener::onMediaServicesReset)
            listener.start()
            val _ = scope.launch(restartContext) { listener.runRestarts() } // ends when the listener is closed
        } catch (
            @Suppress("TooGenericExceptionCaught") e: Throwable, // Undo the session setup, then rethrow unchanged.
        ) {
            // Closed under the listener's lock, so a configuration restart racing the failed start cannot run after it.
            val _ = runCatching { listener.close() }
            observers.forEach { it.close() }
            if (manageSession) session.deactivate()
            throw e
        }
        return AutoCloseable {
            try {
                listener.close()
            } finally {
                observers.forEach { it.close() }
                if (manageSession) session.deactivate()
            }
        }
    }

    /**
     * Assembles the input's samples into chunks and restarts the input after a configuration change or a media services
     * reset. Both only queue a request, which [runRestarts] serves. Starting, restarting and closing are serialized, and
     * a restart after [close] does nothing, so a configuration change racing the end of capture never leaves the input
     * running. [reactivateSession] sets the session up again after a reset.
     */
    private class TapListener(
        private val input: AudioInput,
        private val format: CaptureFormat,
        private val tapMs: Int,
        private val sink: CaptureSink,
        private val reactivateSession: () -> Unit,
    ) : AudioInputListener {
        private val assembler = ChunkAssembler(format.samplesIn(tapMs))
        private val lock = SpinLock()
        private var closed = false

        /** One pending restart is enough for any number of notifications: it reads the then current hardware format. */
        private val restarts = Channel<Unit>(Channel.CONFLATED)

        /** Set by a media services reset until the dead audio objects are dropped. */
        private val servicesReset = AtomicBoolean(false)

        fun start() = lock.withLock { input.start(format, tapMs, this) }

        fun close() = lock.withLock {
            closed = true
            val _ = restarts.close() // false when already closed
            if (servicesReset.load()) input.abandon() else input.stop()
        }

        override fun onSamples(samples: FloatArray) = assembler.add(samples) { chunk -> sink.onChunk(chunk) }

        override fun onConfigurationChange() {
            val _ = restarts.trySend(Unit) // fails only once closed
        }

        fun onMediaServicesReset() {
            servicesReset.store(true)
            val _ = restarts.trySend(Unit) // fails only once closed
        }

        /** Serves restart requests until [close]; reports to the sink when the input cannot be restarted. */
        suspend fun runRestarts() {
            while (restarts.receiveCatching().isSuccess) {
                var failure = restart()
                for (delayMs in RESTART_DELAYS_MS) {
                    if (failure == null) break
                    delay(delayMs)
                    failure = restart()
                }
                if (failure != null) {
                    sink.onError(failure)
                    return
                }
            }
        }

        /** Restarts the input unless closed; returns why it could not. */
        private fun restart(): Throwable? = try {
            lock.withLock {
                if (!closed) {
                    if (servicesReset.exchange(false)) recoverFromReset() else input.stop()
                    input.start(format, tapMs, this)
                }
            }
            null
        } catch (
            @Suppress("TooGenericExceptionCaught") e: Throwable, // Reported to the collector, typed.
        ) {
            e
        }

        /**
         * The reset was taken off [servicesReset] before, so another one arriving meanwhile is served by the restart it
         * queued. When this fails, the repeated restart has to do it again.
         */
        private fun recoverFromReset() {
            var recovered = false
            try {
                input.abandon()
                reactivateSession()
                recovered = true
            } finally {
                if (!recovered) servicesReset.store(true)
            }
        }

        override fun onError(error: Throwable) = sink.onError(error)
    }

    internal companion object {
        /** Waits before repeating a failed restart: about 3 s in all, longer than a Bluetooth route change takes. */
        val RESTART_DELAYS_MS: List<Long> = listOf(100L, 200L, 400L, 800L, 1_500L)
    }
}

/**
 * A minimal non-reentrant lock for the rare, short sections of [TapMicrophone] (start, restart, stop of the input),
 * which run on the collector's thread and the restart coroutine's, never on a system notification thread; `commonMain`
 * has no blocking lock.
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
