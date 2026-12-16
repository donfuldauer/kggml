package com.donfuldauer.kggml.audio

import java.util.concurrent.atomic.AtomicBoolean
import javax.sound.sampled.AudioFormat
import javax.sound.sampled.LineUnavailableException
import javax.sound.sampled.TargetDataLine
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.flow.take
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking

/** [JvmMicrophone] over a fake `javax.sound.sampled` mixer. */
class JvmMicrophoneTest {
    /** Supports [supported] formats; opened lines serve [pcm] bytes, then [afterPcm] per read. */
    private class FakeLines(
        private val supported: Set<Pair<Int, Int>>,
        private val openError: Exception? = null,
        private val pcm: ByteArray = ByteArray(0),
        private val afterPcm: (ByteArray, Int, Int) -> Int = { _, _, length ->
            Thread.sleep(1)
            length
        },
    ) : SoundLines {
        val checked = mutableListOf<Pair<Int, Int>>()
        val opened = mutableListOf<Pair<AudioFormat, Int>>()
        val closed = AtomicBoolean(false)

        override fun isSupported(format: AudioFormat): Boolean {
            assertEquals(AudioFormat.Encoding.PCM_SIGNED, format.encoding)
            assertEquals(16, format.sampleSizeInBits)
            assertEquals(false, format.isBigEndian)
            val key = format.sampleRate.toInt() to format.channels
            checked += key
            return key in supported
        }

        override fun open(format: AudioFormat, bufferBytes: Int): SoundLine {
            openError?.let { throw it }
            opened += format to bufferBytes
            var position = 0
            return object : SoundLine {
                override fun read(bytes: ByteArray, offset: Int, length: Int): Int {
                    if (position >= pcm.size) return afterPcm(bytes, offset, length)
                    val n = minOf(length, pcm.size - position, 3) // odd, short reads
                    pcm.copyInto(bytes, offset, position, position + n)
                    position += n
                    return n
                }

                override fun stop() = Unit

                override fun close() = closed.set(true)
            }
        }
    }

    private fun capture(lines: SoundLines, config: MicrophoneConfig = MicrophoneConfig()) =
        MicrophoneCapture(config, JvmMicrophone(lines, Dispatchers.IO))

    @Test
    fun formatFallsBackInOrderConfiguredThen48kThen44k() = runBlocking {
        val all = setOf(16_000 to 1, 48_000 to 1, 48_000 to 2, 44_100 to 1, 44_100 to 2)
        assertEquals(CaptureFormat(16_000, 1), capture(FakeLines(all)).format())
        assertEquals(CaptureFormat(48_000, 2), capture(FakeLines(setOf(48_000 to 2, 44_100 to 1))).format())
        assertEquals(CaptureFormat(44_100, 2), capture(FakeLines(setOf(44_100 to 2))).format())

        val lines = FakeLines(emptySet())
        val e = assertFailsWith<AudioCaptureException> { capture(lines, MicrophoneConfig(channels = 2)).format() }
        assertEquals(AudioCaptureException.Reason.UNAVAILABLE, e.reason)
        assertEquals(
            listOf(16_000 to 2, 48_000 to 1, 48_000 to 2, 44_100 to 1, 44_100 to 2),
            lines.checked,
            "the configured format first, then 48 kHz and 44.1 kHz, mono before stereo",
        )
    }

    @Test
    fun framesConvertPcm16ExactlyAndCloseTheLine() = runBlocking {
        // 10 ms at 8 kHz mono = 80 samples per chunk.
        val samples = ShortArray(160) { i -> listOf(Short.MIN_VALUE, Short.MAX_VALUE, 0, 16_384, -1)[i % 5] }
        val pcm = ByteArray(samples.size * 2).also { bytes ->
            samples.forEachIndexed { i, s ->
                bytes[2 * i] = (s.toInt() and 0xFF).toByte()
                bytes[2 * i + 1] = (s.toInt() shr 8).toByte()
            }
        }
        val lines = FakeLines(setOf(8_000 to 1), pcm = pcm)
        val chunks = capture(lines, MicrophoneConfig(sampleRate = 8_000, chunkMs = 10)).frames().take(2).toList()
        assertEquals(listOf(80, 80), chunks.map { it.size })
        val expected = FloatArray(160) { i -> samples[i] / 32_768f }
        assertContentEquals(expected, chunks[0] + chunks[1])
        assertEquals(-1.0f, chunks[0][0])
        assertEquals(32_767f / 32_768f, chunks[0][1])
        assertTrue(chunks.flatMap { it.toList() }.all { it >= -1f && it < 1f })
        assertEquals(80 * 2 * 4, lines.opened.single().second, "the line buffer holds four chunks")
        assertTrue(lines.closed.get(), "the line is closed when the collector stops")
    }

    @Test
    fun cancellingTheCollectionClosesALiveLine() = runBlocking {
        val lines = FakeLines(setOf(16_000 to 1))
        val chunks = capture(lines).frames().take(3).toList()
        assertEquals(3, chunks.size)
        assertTrue(lines.closed.get())
    }

    @Test
    fun cancellingWhileAReadIsBlockedStopsTheLineAndReturnsPromptly() = runBlocking {
        val stopped = java.util.concurrent.CountDownLatch(1)
        val blocked = java.util.concurrent.CountDownLatch(1)
        val closed = AtomicBoolean(false)
        val lines = object : SoundLines {
            override fun isSupported(format: AudioFormat) = true

            override fun open(format: AudioFormat, bufferBytes: Int) = object : SoundLine {
                // A microphone that never delivers: the read returns only once the line is stopped.
                override fun read(bytes: ByteArray, offset: Int, length: Int): Int {
                    blocked.countDown()
                    stopped.await()
                    return 0
                }

                override fun stop() = stopped.countDown()

                override fun close() = closed.set(true)
            }
        }
        val capture = capture(lines)
        val job = launch(Dispatchers.Default) { capture.frames().collect() }
        assertTrue(blocked.await(5, java.util.concurrent.TimeUnit.SECONDS), "the read is blocked")
        val cancelled: Unit? = kotlinx.coroutines.withTimeoutOrNull(5_000) { job.cancelAndJoin() }
        assertTrue(cancelled != null, "cancellation did not wait for audio that never comes")
        assertTrue(closed.get(), "the line is closed")
        // The device is free again: a new collection opens it (the stopped fake line then reports DEVICE_LOST) instead
        // of failing with ALREADY_CAPTURING.
        val again = assertFailsWith<AudioCaptureException> { capture.frames().collect() }
        assertEquals(AudioCaptureException.Reason.DEVICE_LOST, again.reason)
    }

    @Test
    fun lineUnavailableAtOpenIsUnavailable() = runBlocking {
        val lines = FakeLines(setOf(16_000 to 1), openError = LineUnavailableException("busy"))
        val e = assertFailsWith<AudioCaptureException> { capture(lines).frames().collect() }
        assertEquals(AudioCaptureException.Reason.UNAVAILABLE, e.reason)
        assertTrue("busy" in e.message.orEmpty())
    }

    @Test
    fun otherOpenErrorsAreTyped() = runBlocking {
        val unsupported = FakeLines(setOf(16_000 to 1), openError = IllegalArgumentException("format"))
        assertEquals(
            AudioCaptureException.Reason.UNSUPPORTED_FORMAT,
            assertFailsWith<AudioCaptureException> { capture(unsupported).frames().collect() }.reason,
        )
        val denied = FakeLines(setOf(16_000 to 1), openError = SecurityException("no"))
        assertEquals(
            AudioCaptureException.Reason.PERMISSION_DENIED,
            assertFailsWith<AudioCaptureException> { capture(denied).frames().collect() }.reason,
        )
    }

    @Test
    fun aSystemLineThatFailsToStartIsClosedAgain() {
        val calls = mutableListOf<String>()
        val line = java.lang.reflect.Proxy.newProxyInstance(
            TargetDataLine::class.java.classLoader,
            arrayOf(TargetDataLine::class.java),
        ) { _, method, _ ->
            calls += method.name
            when (method.name) {
                "start" -> throw IllegalStateException("start failed")
                "close" -> throw IllegalStateException("close failed")
                else -> null
            }
        } as TargetDataLine
        val format = AudioFormat(16_000f, 16, 1, true, false)
        val e = assertFailsWith<IllegalStateException> { SystemSoundLines { line }.open(format, 1_280) }
        assertEquals("start failed", e.message)
        assertEquals(listOf("open", "start", "close"), calls, "the opened line is closed, releasing the microphone")
        assertEquals(listOf("close failed"), e.suppressed.map { it.message }, "a close failure is kept on the cause")
    }

    @Test
    fun aLineThatStopsDeliveringIsDeviceLost() = runBlocking {
        val lines = FakeLines(setOf(16_000 to 1), pcm = ByteArray(3_200), afterPcm = { _, _, _ -> -1 })
        val received = mutableListOf<FloatArray>()
        val e = assertFailsWith<AudioCaptureException> { capture(lines).frames().collect { received += it } }
        assertEquals(AudioCaptureException.Reason.DEVICE_LOST, e.reason)
        assertEquals(1, received.size, "the complete chunk before the loss is delivered")
        assertTrue(lines.closed.get())
    }

    @Test
    fun theSystemMicrophoneEitherReportsAFormatOrIsUnavailable() = runBlocking {
        // Hosts without a microphone (CI) have no TargetDataLine; never opens the device.
        val result = runCatching { MicrophoneCapture().format() }
        result.exceptionOrNull()?.let { e ->
            assertEquals(AudioCaptureException.Reason.UNAVAILABLE, (e as AudioCaptureException).reason)
        }
        result.getOrNull()?.let { assertTrue(it.channels in 1..2 && it.sampleRate > 0) }
        Unit
    }
}
