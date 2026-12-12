package com.donfuldauer.kggml.audio

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertSame

class MicrophoneConfigTest {
    @Test
    fun defaults() {
        val config = MicrophoneConfig()
        assertEquals(16_000, config.sampleRate)
        assertEquals(1, config.channels)
        assertEquals(100, config.chunkMs)
        assertEquals(50, config.bufferChunks)
        assertEquals(CaptureOverflow.FAIL, config.overflow)
        assertEquals(AppleAudioSession.RECORD, config.appleSession)
    }

    @Test
    fun boundariesAreAcceptedAndValuesOutsideRejected() {
        MicrophoneConfig(sampleRate = 8_000, channels = 2, chunkMs = 10, bufferChunks = 2)
        MicrophoneConfig(sampleRate = 48_000, chunkMs = 1_000, bufferChunks = 1_000)
        listOf(
            { MicrophoneConfig(sampleRate = 7_999) },
            { MicrophoneConfig(sampleRate = 48_001) },
            { MicrophoneConfig(channels = 0) },
            { MicrophoneConfig(channels = 3) },
            { MicrophoneConfig(chunkMs = 9) },
            { MicrophoneConfig(chunkMs = 1_001) },
            { MicrophoneConfig(bufferChunks = 1) },
            { MicrophoneConfig(bufferChunks = 1_001) },
        ).forEach { assertFailsWith<IllegalArgumentException> { it() } }
    }

    @Test
    fun captureFormatValidatesAndCountsSamples() {
        assertEquals(1_600, CaptureFormat(16_000, 1).samplesIn(100))
        assertEquals(9_600, CaptureFormat(48_000, 2).samplesIn(100))
        assertEquals(441, CaptureFormat(44_100, 1).samplesIn(10))
        assertEquals(5_760_000, CaptureFormat(48_000, 2).samplesIn(60_000), "no Int overflow in the intermediate product")
        assertEquals(0, CaptureFormat(16_000, 1).samplesIn(0))
        assertFailsWith<IllegalArgumentException> { CaptureFormat(16_000, 1).samplesIn(-1) }
        assertFailsWith<IllegalArgumentException> { CaptureFormat(48_000, 2).samplesIn(Int.MAX_VALUE) }
        assertFailsWith<IllegalArgumentException> { CaptureFormat(0, 1) }
        assertFailsWith<IllegalArgumentException> { CaptureFormat(16_000, 3) }
    }

    @Test
    fun exceptionCarriesReasonMessageAndCause() {
        val cause = IllegalStateException("x")
        val e = AudioCaptureException(AudioCaptureException.Reason.OVERFLOW, "full", cause)
        assertEquals(AudioCaptureException.Reason.OVERFLOW, e.reason)
        assertEquals("full", e.message)
        assertSame(cause, e.cause)
        assertNull(AudioCaptureException(AudioCaptureException.Reason.UNAVAILABLE, "m").cause)
    }

    @Test
    fun toCaptureExceptionKeepsCaptureExceptionsAndWrapsTheRest() {
        val own = AudioCaptureException(AudioCaptureException.Reason.INTERRUPTED, "call")
        assertSame(own, own.toCaptureException())
        val wrapped = IllegalArgumentException("bad").toCaptureException()
        assertEquals(AudioCaptureException.Reason.PLATFORM_ERROR, wrapped.reason)
        val cancelled = kotlinx.coroutines.CancellationException("stop").toCaptureException()
        assertEquals(AudioCaptureException.Reason.PLATFORM_ERROR, cancelled.reason)
    }
}
