package com.donfuldauer.kggml.audio

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotSame
import kotlin.test.assertSame
import kotlin.test.assertTrue
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.onEach
import kotlinx.coroutines.flow.take
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.UnconfinedTestDispatcher
import kotlinx.coroutines.test.runTest

/** The shared capture core of [MicrophoneCapture] over fake microphones. */
class MicrophoneCaptureTest {
    private val sentinel = AudioCaptureException(AudioCaptureException.Reason.DEVICE_LOST, "test: end of capture")

    @Test
    fun formatComesFromThePlatformMicrophone() = runTest {
        val capture = MicrophoneCapture(MicrophoneConfig(sampleRate = 16_000), FakeMicrophone(CaptureFormat(48_000, 1)))
        assertEquals(CaptureFormat(48_000, 1), capture.format())
        assertEquals(MicrophoneConfig(sampleRate = 16_000), capture.config)
    }

    @Test
    fun pushedChunksAreEmittedInOrderAndTheDeviceIsClosedWhenTheCollectorStops() = runTest {
        val chunks = listOf(ramp(0, 4), ramp(4, 4), ramp(8, 4))
        val mic = FakeMicrophone { sink -> chunks.forEach { assertTrue(sink.onChunk(it)) } }
        val received = MicrophoneCapture(MicrophoneConfig(), mic).frames().take(3).toList()
        assertEquals(chunks.map { it.toList() }, received.map { it.toList() })
        received.zip(chunks).forEach { (got, sent) -> assertSame(sent, got, "chunks are handed over, never copied") }
        assertEquals(1, mic.starts)
        assertEquals(1, mic.closes, "taking the chunks it needs stops the device")
    }

    @Test
    fun aFailureIsDeliveredAfterTheBufferedChunksAsTheSameInstance() = runTest {
        val mic = FakeMicrophone { sink ->
            assertTrue(sink.onChunk(ramp(0, 2)))
            sink.onError(sentinel)
            assertEquals(false, sink.onChunk(ramp(2, 2)), "nothing is accepted after a failure")
            sink.onError(IllegalStateException("a later error is ignored"))
        }
        val received = mutableListOf<FloatArray>()
        val e = assertFailsWith<AudioCaptureException> {
            MicrophoneCapture(MicrophoneConfig(), mic).frames().collect { received += it }
        }
        assertSame(sentinel, e)
        assertEquals(1, received.size)
        assertEquals(1, mic.closes)
    }

    @Test
    fun otherExceptionsBecomePlatformErrors() = runTest {
        val cause = IllegalStateException("boom")
        val e = assertFailsWith<AudioCaptureException> {
            MicrophoneCapture(MicrophoneConfig(), FakeMicrophone { it.onError(cause) }).frames().collect()
        }
        assertEquals(AudioCaptureException.Reason.PLATFORM_ERROR, e.reason)
        assertSame(cause, e.cause)
        assertTrue("boom" in e.message.orEmpty(), e.message)
    }

    @Test
    fun anExceptionThrownByStartReachesTheCollectorUnchanged() = runTest {
        val mic = object : PlatformMicrophone by FakeMicrophone() {
            override fun start(
                config: MicrophoneConfig,
                expected: CaptureFormat?,
                scope: kotlinx.coroutines.CoroutineScope,
                sink: CaptureSink,
            ) = throw sentinel
        }
        assertSame(sentinel, assertFailsWith<AudioCaptureException> { MicrophoneCapture(MicrophoneConfig(), mic).frames().collect() })
    }

    @Test
    fun overflowFailEndsTheFlowAfterBufferChunksUnconsumedChunks() = runTest {
        val config = MicrophoneConfig(bufferChunks = 3)
        val mic = FakeMicrophone { sink ->
            repeat(3) { assertTrue(sink.onChunk(ramp(it, 1)), "chunk $it fits the buffer") }
            assertEquals(false, sink.onChunk(ramp(3, 1)), "the fourth unconsumed chunk overflows")
        }
        val received = mutableListOf<Float>()
        val e = assertFailsWith<AudioCaptureException> {
            MicrophoneCapture(config, mic).frames().collect { received += it.single() }
        }
        assertEquals(AudioCaptureException.Reason.OVERFLOW, e.reason)
        assertTrue("3 microphone chunks" in e.message.orEmpty(), e.message)
        assertEquals(listOf(0f, 1f, 2f), received, "the buffered chunks are delivered before the failure")
        assertEquals(1, mic.closes)
    }

    @Test
    fun overflowDropOldestKeepsTheNewestBufferChunks() = runTest {
        val config = MicrophoneConfig(bufferChunks = 2, overflow = CaptureOverflow.DROP_OLDEST)
        val mic = FakeMicrophone { sink -> repeat(5) { assertTrue(sink.onChunk(ramp(it, 1))) } }
        val received = MicrophoneCapture(config, mic).frames().take(2).toList()
        assertEquals(listOf(3f, 4f), received.map { it.single() })
    }

    @Test
    fun aSecondConcurrentCollectionFailsAndReCollectionAfterwardsWorks() = runTest(UnconfinedTestDispatcher()) {
        val mic = FakeMicrophone()
        val capture = MicrophoneCapture(MicrophoneConfig(), mic)
        val first = CompletableDeferred<FloatArray>()
        val collector = launch { first.complete(capture.frames().first()) }
        assertEquals(1, mic.starts, "the first collection is running")

        val e = assertFailsWith<AudioCaptureException> { capture.frames().collect() }
        assertEquals(AudioCaptureException.Reason.ALREADY_CAPTURING, e.reason)
        assertEquals(1, mic.starts, "the second collection never opened the device")

        assertTrue(mic.sink!!.onChunk(ramp(0, 1)))
        assertEquals(0f, first.await().single())
        collector.join()
        assertEquals(1, mic.closes)

        val again = launch { capture.frames().collect() }
        assertEquals(2, mic.starts, "collecting again reopens the device")
        again.cancel()
        again.join()
        assertEquals(2, mic.closes, "cancelling the collection closes the device")
    }

    @Test
    fun twoInstancesMayCaptureAtTheSameTime() = runTest(UnconfinedTestDispatcher()) {
        val a = FakeMicrophone()
        val b = FakeMicrophone()
        val jobs = listOf(a, b).map { mic -> launch { MicrophoneCapture(MicrophoneConfig(), mic).frames().collect() } }
        assertEquals(listOf(1, 1), listOf(a.starts, b.starts))
        jobs.forEach { it.cancel() }
    }

    @Test
    fun blockingMicrophoneFillsWholeChunksFromShortReadsInFreshArrays() = runTest {
        val format = CaptureFormat(1_000, 2) // 10 ms chunks = 20 interleaved floats
        var next = 0
        val counting: (FloatArray, Int, Int) -> Int = { buffer, offset, length ->
            val n = minOf(length, 7) // short reads: a chunk takes several of them
            repeat(n) { buffer[offset + it] = (next++).toFloat() }
            n
        }
        val line = FakeLine(format, ArrayDeque(listOf({ _, _, _ -> 0 })), counting) // an empty read first
        val mic = FakeBlockingMicrophone(StandardTestDispatcher(testScheduler)) { line }
        val chunks = MicrophoneCapture(MicrophoneConfig(sampleRate = 8_000, chunkMs = 10), mic).frames().take(3).toList()

        assertEquals(listOf(20, 20, 20), chunks.map { it.size })
        assertContentEquals(ramp(0, 20), chunks[0])
        assertContentEquals(ramp(20, 20), chunks[1], "consecutive chunks continue the stream")
        assertNotSame(chunks[0], chunks[1])
        testScheduler.advanceUntilIdle()
        assertTrue(line.closed, "the line is closed once capture ends")
    }

    @Test
    fun blockingMicrophoneReadFailuresEndCaptureAndCloseTheLine() = runTest {
        val format = CaptureFormat(8_000, 1)
        val line = FakeLine(format, ArrayDeque(listOf { b, o, l -> l.also { b.fill(0.25f, o, o + l) } })) { _, _, _ ->
            throw sentinel
        }
        val mic = FakeBlockingMicrophone(StandardTestDispatcher(testScheduler)) { line }
        val received = mutableListOf<FloatArray>()
        val e = assertFailsWith<AudioCaptureException> {
            MicrophoneCapture(MicrophoneConfig(sampleRate = 8_000), mic).frames().collect { received += it }
        }
        assertSame(sentinel, e)
        assertEquals(1, received.size)
        assertTrue(received.single().all { it == 0.25f })
        assertTrue(line.closed)
    }

    @Test
    fun blockingMicrophoneOpenFailuresReachTheCollector() = runTest {
        val mic = FakeBlockingMicrophone(StandardTestDispatcher(testScheduler)) { throw sentinel }
        assertSame(sentinel, assertFailsWith<AudioCaptureException> { MicrophoneCapture(MicrophoneConfig(), mic).frames().collect() })

        val unexpected = FakeBlockingMicrophone(StandardTestDispatcher(testScheduler)) { error("no device") }
        val e = assertFailsWith<AudioCaptureException> { MicrophoneCapture(MicrophoneConfig(), unexpected).frames().collect() }
        assertEquals(AudioCaptureException.Reason.PLATFORM_ERROR, e.reason)
    }

    @Test
    fun blockingMicrophoneErrorsFromOpenReachTheCollectorTyped() = runTest {
        val linkageError = NotImplementedError("test: platform audio classes missing")
        val mic = FakeBlockingMicrophone(StandardTestDispatcher(testScheduler)) { throw linkageError }
        val e = assertFailsWith<AudioCaptureException> { MicrophoneCapture(MicrophoneConfig(), mic).frames().collect() }
        assertEquals(AudioCaptureException.Reason.PLATFORM_ERROR, e.reason)
        assertSame(linkageError, e.cause)
    }

    @Test
    fun blockingMicrophoneStopsReadingOnOverflow() = runTest {
        val format = CaptureFormat(8_000, 1)
        val line = FakeLine(format, ArrayDeque()) { _, _, length -> length }
        val mic = FakeBlockingMicrophone(StandardTestDispatcher(testScheduler)) { line }
        val config = MicrophoneConfig(sampleRate = 8_000, bufferChunks = 2)
        var received = 0
        val e = assertFailsWith<AudioCaptureException> {
            MicrophoneCapture(config, mic).frames().onEach { received++ }.collect()
        }
        assertEquals(AudioCaptureException.Reason.OVERFLOW, e.reason)
        assertTrue(received >= 2, "the buffered chunks were delivered first ($received)")
        assertTrue(line.closed)
    }

    @Test
    fun theFormatReportedByFormatIsPassedToEveryCollection() = runTest {
        val mic = FakeMicrophone(CaptureFormat(48_000, 2)) { it.onError(sentinel) }
        val capture = MicrophoneCapture(MicrophoneConfig(), mic)
        assertFailsWith<AudioCaptureException> { capture.frames().collect() }
        assertEquals(null, mic.expected, "no format() call: nothing to hold the device to")
        capture.format()
        assertFailsWith<AudioCaptureException> { capture.frames().collect() }
        assertEquals(CaptureFormat(48_000, 2), mic.expected)
    }

    @Test
    fun aDeviceThatChangedFormatSinceFormatFailsInsteadOfMislabellingAudio() = runTest {
        val line = FakeLine(CaptureFormat(48_000, 1), ArrayDeque()) { _, _, length -> length }
        val mic = FakeBlockingMicrophone(StandardTestDispatcher(testScheduler), CaptureFormat(16_000, 1)) { line }
        val capture = MicrophoneCapture(MicrophoneConfig(), mic)
        assertEquals(CaptureFormat(16_000, 1), capture.format())
        val e = assertFailsWith<AudioCaptureException> { capture.frames().collect() }
        assertEquals(AudioCaptureException.Reason.UNSUPPORTED_FORMAT, e.reason)
        assertTrue("call format() again" in e.message.orEmpty(), e.message)
        assertEquals(0, line.readCalls, "no audio is read in the wrong format")
        assertTrue(line.closed)
    }
}
