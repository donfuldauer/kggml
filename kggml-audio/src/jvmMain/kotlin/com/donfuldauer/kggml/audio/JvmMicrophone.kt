package com.donfuldauer.kggml.audio

import javax.sound.sampled.AudioFormat
import javax.sound.sampled.AudioSystem
import javax.sound.sampled.DataLine
import javax.sound.sampled.LineUnavailableException
import javax.sound.sampled.TargetDataLine
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

internal actual fun platformMicrophone(): PlatformMicrophone = JvmMicrophone()

/** The `javax.sound.sampled` calls [JvmMicrophone] makes, behind an interface so tests can fake the mixer. */
internal interface SoundLines {
    /** Whether a `TargetDataLine` supports [format]. */
    fun isSupported(format: AudioFormat): Boolean

    /** Opens and starts a `TargetDataLine` for [format] with a buffer of [bufferBytes]. */
    fun open(format: AudioFormat, bufferBytes: Int): SoundLine
}

/** The parts of an open `TargetDataLine` [JvmMicrophone] uses. */
internal interface SoundLine {
    /** `TargetDataLine.read`: blocks until [length] bytes are read or the line stops. */
    fun read(bytes: ByteArray, offset: Int, length: Int): Int

    /** `TargetDataLine.stop`: a blocked [read] returns what it has read so far. */
    fun stop()

    /** Stops and closes the line. */
    fun close()
}

/**
 * The default mixer's microphone line (`AudioSystem`); [targetLine] gets the line for a format (a seam for tests). A
 * line that opens but then fails to start is closed again, so the microphone is not left held.
 */
internal class SystemSoundLines(
    private val targetLine: (AudioFormat) -> TargetDataLine = AudioSystem::getTargetDataLine,
) : SoundLines {
    override fun isSupported(format: AudioFormat): Boolean =
        AudioSystem.isLineSupported(DataLine.Info(TargetDataLine::class.java, format))

    override fun open(format: AudioFormat, bufferBytes: Int): SoundLine {
        val line = targetLine(format)
        line.open(format, bufferBytes)
        try {
            line.start()
        } catch (
            @Suppress("TooGenericExceptionCaught") e: Throwable, // Rethrown after releasing the opened line.
        ) {
            try {
                line.close()
            } catch (
                @Suppress("TooGenericExceptionCaught") closeFailure: Throwable, // Kept on the original failure.
            ) {
                e.addSuppressed(closeFailure)
            }
            throw e
        }
        return object : SoundLine {
            override fun read(bytes: ByteArray, offset: Int, length: Int): Int = line.read(bytes, offset, length)

            override fun stop() = line.stop()

            override fun close() {
                try {
                    line.stop()
                } finally {
                    line.close()
                }
            }
        }
    }
}

/**
 * Desktop microphone through `javax.sound.sampled`: the default `TargetDataLine` as signed 16-bit little-endian PCM,
 * converted to float. The format is the first one the line supports of: the configured rate and channels, then 48 kHz
 * and 44.1 kHz, each mono then stereo. Reads block on [dispatcher].
 *
 * Missing microphone consent cannot be detected: macOS delivers silence until the user grants it (module README).
 */
internal class JvmMicrophone(
    private val lines: SoundLines = SystemSoundLines(),
    private val dispatcher: CoroutineDispatcher = Dispatchers.IO,
) : BlockingMicrophone(dispatcher) {
    override suspend fun format(config: MicrophoneConfig): CaptureFormat =
        withContext(dispatcher) { resolve(config) }

    private fun resolve(config: MicrophoneConfig): CaptureFormat {
        val candidates = listOf(CaptureFormat(config.sampleRate, config.channels)) +
            FALLBACK_RATES.flatMap { rate -> listOf(CaptureFormat(rate, 1), CaptureFormat(rate, 2)) }
        return candidates.distinct().firstOrNull { lines.isSupported(it.toPcm16()) }
            ?: throw AudioCaptureException(
                AudioCaptureException.Reason.UNAVAILABLE,
                "No microphone line supports 16-bit PCM at ${config.sampleRate}, 48000 or 44100 Hz: is a " +
                    "microphone connected?",
            )
    }

    override fun open(config: MicrophoneConfig): BlockingLine {
        val format = resolve(config)
        val chunkBytes = format.samplesIn(config.chunkMs) * BYTES_PER_SAMPLE
        val line = try {
            lines.open(format.toPcm16(), chunkBytes * BUFFERED_CHUNKS)
        } catch (e: LineUnavailableException) {
            throw openFailure(
                AudioCaptureException.Reason.UNAVAILABLE,
                "The microphone line is unavailable (held by another application?)",
                e,
            )
        } catch (
            @Suppress("TooGenericExceptionCaught") e: RuntimeException, // Mapped by type below; others rethrown.
        ) {
            throw when (e) {
                is IllegalArgumentException -> openFailure(AudioCaptureException.Reason.UNSUPPORTED_FORMAT, "The line rejected $format", e)
                is SecurityException -> openFailure(AudioCaptureException.Reason.PERMISSION_DENIED, "Microphone access denied", e)
                else -> e
            }
        }
        return Pcm16Line(line, format)
    }

    private class Pcm16Line(private val line: SoundLine, override val format: CaptureFormat) : BlockingLine {
        private var bytes = ByteArray(0)

        override fun read(buffer: FloatArray, offset: Int, length: Int): Int {
            val byteCount = length * BYTES_PER_SAMPLE
            if (bytes.size < byteCount) bytes = ByteArray(byteCount)
            var filled = 0
            while (filled < byteCount) {
                val read = line.read(bytes, filled, byteCount - filled)
                if (read <= 0) {
                    throw AudioCaptureException(
                        AudioCaptureException.Reason.DEVICE_LOST,
                        "The microphone line stopped delivering audio (closed or disconnected)",
                    )
                }
                filled += read
            }
            pcm16ToFloat(bytes, buffer, offset, length)
            return length
        }

        override fun interrupt() = line.stop()

        override fun close() = line.close()
    }

    private companion object {
        val FALLBACK_RATES = listOf(48_000, 44_100)
        const val BYTES_PER_SAMPLE = 2
        const val BITS_PER_SAMPLE = 16
        const val BUFFERED_CHUNKS = 4

        fun openFailure(reason: AudioCaptureException.Reason, message: String, cause: Exception) =
            AudioCaptureException(reason, "$message: ${cause.message}", cause)

        fun CaptureFormat.toPcm16() = AudioFormat(sampleRate.toFloat(), BITS_PER_SAMPLE, channels, true, false)
    }
}

/** Converts [count] signed 16-bit little-endian samples of [bytes] to floats in `[-1, 1)` at [offset] of [out]. */
internal fun pcm16ToFloat(bytes: ByteArray, out: FloatArray, offset: Int, count: Int) {
    for (i in 0 until count) {
        val sample = (bytes[2 * i].toInt() and LOW_BYTE) or (bytes[2 * i + 1].toInt() shl Byte.SIZE_BITS)
        out[offset + i] = sample / PCM16_SCALE
    }
}

private const val LOW_BYTE = 0xFF
private const val PCM16_SCALE = 32_768f
