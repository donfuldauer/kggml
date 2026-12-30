package com.donfuldauer.kggml.audio

import kotlin.coroutines.EmptyCoroutineContext
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertSame
import kotlin.test.assertTrue
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.flow.take
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.UnconfinedTestDispatcher
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest

/** The Apple capture logic ([TapMicrophone]: session, permission, interruption, route change) over fakes. */
class TapMicrophoneTest {
    private val config = MicrophoneConfig(sampleRate = 16_000, chunkMs = 10) // 160-float chunks

    /** Restarts run on the test's own dispatcher, in virtual time. */
    private fun tap(session: AudioSessionControl, input: AudioInput) = TapMicrophone(session, input, EmptyCoroutineContext)

    @Test
    fun alwaysReportsAndDeliversTheConfiguredFormat() = runTest {
        val input = FakeInput().apply { onStart = { it.onSamples(ramp(0, 400)) } }
        val session = FakeSession()
        val capture = MicrophoneCapture(config, tap(session, input))
        assertEquals(CaptureFormat(16_000, 1), capture.format())
        assertEquals(emptyList(), session.calls, "format() touches neither the session nor the input")

        val chunks = capture.frames().take(2).toList()
        assertEquals(listOf(160, 160), chunks.map { it.size }, "taps of any size are cut into chunkMs chunks")
        assertContentEquals(ramp(160, 160), chunks[1])
        assertEquals(listOf("start:16000/1/10", "stop"), input.calls)
    }

    @Test
    fun recordSessionIsActivatedAndDeactivatedAfterwards() = runTest(UnconfinedTestDispatcher()) {
        val session = FakeSession()
        val input = FakeInput()
        val job = launch { MicrophoneCapture(config, tap(session, input)).frames().collect() }
        assertEquals(listOf("permission", "activate:RECORD", "observe"), session.calls)
        job.cancel()
        job.join()
        assertEquals(listOf("permission", "activate:RECORD", "observe", "unobserve", "deactivate"), session.calls)
        assertEquals(listOf("start:16000/1/10", "stop"), input.calls)
    }

    @Test
    fun playAndRecordIsPassedToTheSession() = runTest(UnconfinedTestDispatcher()) {
        val session = FakeSession()
        val job = launch {
            MicrophoneCapture(config.copy(appleSession = AppleAudioSession.PLAY_AND_RECORD), tap(session, FakeInput()))
                .frames().collect()
        }
        assertTrue("activate:PLAY_AND_RECORD" in session.calls, "${session.calls}")
        job.cancel()
    }

    @Test
    fun unmanagedSessionIsNeverTouched() = runTest(UnconfinedTestDispatcher()) {
        val session = FakeSession()
        val job = launch {
            MicrophoneCapture(config.copy(appleSession = AppleAudioSession.UNMANAGED), tap(session, FakeInput()))
                .frames().collect()
        }
        job.cancel()
        job.join()
        assertEquals(listOf("permission", "observe", "unobserve"), session.calls, "no activate / deactivate")
    }

    @Test
    fun deniedOrUndeterminedPermissionFailsWithoutTouchingTheSession() = runTest {
        for (permission in listOf(RecordPermission.DENIED, RecordPermission.UNDETERMINED)) {
            val session = FakeSession(permission)
            val input = FakeInput()
            val e = assertFailsWith<AudioCaptureException> {
                MicrophoneCapture(config, tap(session, input)).frames().collect()
            }
            assertEquals(AudioCaptureException.Reason.PERMISSION_DENIED, e.reason)
            assertTrue(permission.name.lowercase() in e.message.orEmpty(), e.message)
            assertEquals(listOf("permission"), session.calls)
            assertEquals(emptyList(), input.calls)
        }
    }

    @Test
    fun anInterruptionEndsCaptureWithInterrupted() = runTest(UnconfinedTestDispatcher()) {
        val session = FakeSession()
        val input = FakeInput()
        var error: AudioCaptureException? = null
        val received = mutableListOf<FloatArray>()
        val job = launch {
            error = assertFailsWith<AudioCaptureException> {
                MicrophoneCapture(config, tap(session, input)).frames().collect { received += it }
            }
        }
        input.listener!!.onSamples(ramp(0, 160))
        session.onInterruption!!.invoke()
        job.join()
        assertEquals(AudioCaptureException.Reason.INTERRUPTED, error?.reason)
        assertEquals(1, received.size, "audio before the interruption is delivered")
        assertEquals("deactivate", session.calls.last())
        assertNull(session.onInterruption, "the observer is removed")
    }

    @Test
    fun aConfigurationChangeRestartsTheInputAndKeepsTheStreamGoing() = runTest(UnconfinedTestDispatcher()) {
        val input = FakeInput()
        val received = mutableListOf<FloatArray>()
        val job = launch {
            MicrophoneCapture(config, tap(FakeSession(), input)).frames().take(2).collect { received += it }
        }
        input.listener!!.onSamples(ramp(0, 100))
        input.listener!!.onConfigurationChange()
        assertEquals(listOf("start:16000/1/10", "stop", "start:16000/1/10"), input.calls)
        input.listener!!.onSamples(ramp(100, 220)) // the partial chunk continues across the restart
        job.join()
        assertContentEquals(ramp(0, 160), received[0])
        assertContentEquals(ramp(160, 160), received[1])
    }

    @Test
    fun aConfigurationChangeAfterCaptureEndedNeverRestartsTheInput() = runTest(UnconfinedTestDispatcher()) {
        val input = FakeInput()
        val job = launch { MicrophoneCapture(config, tap(FakeSession(), input)).frames().collect() }
        val listener = input.listener!!
        job.cancel()
        job.join()
        listener.onConfigurationChange() // a late notification from the system's queue
        assertEquals(listOf("start:16000/1/10", "stop"), input.calls, "the input stays stopped")
    }

    @Test
    fun aConfigurationChangeWithoutInputEndsCaptureWithDeviceLost() = runTest(UnconfinedTestDispatcher()) {
        val input = FakeInput()
        val lost = AudioCaptureException(AudioCaptureException.Reason.DEVICE_LOST, "no input")
        var error: Throwable? = null
        val job = launch {
            error = assertFailsWith<AudioCaptureException> {
                MicrophoneCapture(config, tap(FakeSession(), input)).frames().collect()
            }
        }
        val listener = input.listener!!
        input.startError = { lost }
        listener.onConfigurationChange()
        job.join()
        assertSame(lost, error)
        val attempts = 2 + TapMicrophone.RESTART_DELAYS_MS.size // the first start, the restart and its repeats
        assertEquals(attempts, input.calls.count { it.startsWith("start") })
    }

    @Test
    fun aConfigurationChangeWhoseInputIsBrieflyMissingKeepsTheStreamGoing() = runTest(UnconfinedTestDispatcher()) {
        val input = FakeInput()
        val received = mutableListOf<FloatArray>()
        val job = launch { MicrophoneCapture(config, tap(FakeSession(), input)).frames().take(1).collect { received += it } }
        val listener = input.listener!!
        var failures = 2 // a Bluetooth headset reports 0 Hz while it connects (#529)
        input.startError = { AudioCaptureException(AudioCaptureException.Reason.DEVICE_LOST, "0 Hz") }
        input.beforeStart = { if (failures-- == 0) input.startError = null }
        listener.onConfigurationChange()
        testScheduler.advanceUntilIdle()
        input.listener!!.onSamples(ramp(0, 160))
        job.join()
        assertContentEquals(ramp(0, 160), received.single())
    }

    @Test
    fun aConfigurationChangeNeverRestartsTheInputOnTheNotifyingThread() = runTest(StandardTestDispatcher()) {
        val input = FakeInput()
        val job = launch { MicrophoneCapture(config, tap(FakeSession(), input)).frames().collect() }
        runCurrent()
        val listener = input.listener!!
        listener.onConfigurationChange()
        // Tearing AVAudioEngine down on its own notification queue can deadlock (#530).
        assertEquals(listOf("start:16000/1/10"), input.calls, "the notification only queues the restart")
        runCurrent()
        assertEquals(listOf("start:16000/1/10", "stop", "start:16000/1/10"), input.calls)
        job.cancel()
    }

    @Test
    fun aMediaServicesResetReactivatesTheSessionAndRestartsANewInput() = runTest(UnconfinedTestDispatcher()) {
        val session = FakeSession()
        val input = FakeInput()
        val received = mutableListOf<FloatArray>()
        val job = launch { MicrophoneCapture(config, tap(session, input)).frames().take(1).collect { received += it } }
        session.onReset!!.invoke()
        assertEquals(listOf("start:16000/1/10", "abandon", "start:16000/1/10"), input.calls)
        assertEquals(2, session.calls.count { it == "activate:RECORD" }, "${session.calls}")
        input.listener!!.onSamples(ramp(0, 160))
        job.join()
        assertContentEquals(ramp(0, 160), received.single())
        assertEquals(1, session.calls.count { it == "deactivate" })
        assertNull(session.onReset, "the observer is removed")
    }

    @Test
    fun aSecondResetDuringARestartIsServedToo() = runTest(StandardTestDispatcher()) {
        val session = FakeSession()
        val input = FakeInput()
        val job = launch { MicrophoneCapture(config, tap(session, input)).frames().collect() }
        runCurrent()
        input.onAbandon = {
            input.onAbandon = {}
            session.onReset!!.invoke() // while the first reset is served
        }
        session.onReset!!.invoke()
        runCurrent()
        val start = "start:16000/1/10"
        assertEquals(listOf(start, "abandon", start, "abandon", start), input.calls)
        assertEquals(3, session.calls.count { it == "activate:RECORD" }, "${session.calls}")
        job.cancel()
    }

    @Test
    fun aResetWhoseSessionCannotBeActivatedYetIsServedAgain() = runTest(StandardTestDispatcher()) {
        val session = FakeSession()
        val input = FakeInput()
        val job = launch { MicrophoneCapture(config, tap(session, input)).frames().collect() }
        runCurrent()
        session.activateError = AudioCaptureException(AudioCaptureException.Reason.UNAVAILABLE, "busy")
        session.onReset!!.invoke()
        runCurrent()
        session.activateError = null
        testScheduler.advanceUntilIdle()
        assertEquals(listOf("start:16000/1/10", "abandon", "abandon", "start:16000/1/10"), input.calls)
        job.cancel()
    }

    @Test
    fun aCaptureEndingBeforeItsResetIsServedNeverCallsTheDeadInput() = runTest(StandardTestDispatcher()) {
        val session = FakeSession()
        val input = FakeInput()
        val job = launch { MicrophoneCapture(config, tap(session, input)).frames().collect() }
        runCurrent()
        session.onReset!!.invoke()
        job.cancel()
        job.join()
        assertEquals(listOf("start:16000/1/10", "abandon"), input.calls)
    }

    @Test
    fun aMediaServicesResetLeavesAnUnmanagedSessionAlone() = runTest(UnconfinedTestDispatcher()) {
        val session = FakeSession()
        val input = FakeInput()
        val unmanaged = config.copy(appleSession = AppleAudioSession.UNMANAGED)
        val job = launch { MicrophoneCapture(unmanaged, tap(session, input)).frames().collect() }
        session.onReset!!.invoke()
        assertEquals(listOf("start:16000/1/10", "abandon", "start:16000/1/10"), input.calls)
        assertTrue(session.calls.none { it.startsWith("activate") }, "${session.calls}")
        job.cancel()
    }

    @Test
    fun onlyTheLastOfSeveralCapturesDeactivatesTheSharedSession() = runTest(UnconfinedTestDispatcher()) {
        val platform = FakeSession()
        val shared = SharedAudioSession(platform)
        val first = launch { MicrophoneCapture(config, tap(shared, FakeInput())).frames().collect() }
        val second = launch { MicrophoneCapture(config, tap(shared, FakeInput())).frames().collect() }
        first.cancel()
        first.join()
        assertTrue("deactivate" !in platform.calls, "the second capture still runs (#528)")
        second.cancel()
        second.join()
        assertEquals(1, platform.calls.count { it == "deactivate" })
    }

    @Test
    fun aFailedActivationIsNotCountedAsAUseOfTheSharedSession() {
        val platform = FakeSession().apply { activateError = IllegalStateException("busy") }
        val shared = SharedAudioSession(platform)
        assertFailsWith<IllegalStateException> { shared.activate(AppleAudioSession.RECORD) }
        platform.activateError = null
        shared.activate(AppleAudioSession.RECORD)
        shared.reactivate(AppleAudioSession.RECORD)
        shared.deactivate()
        assertEquals("deactivate", platform.calls.last())
    }

    @Test
    fun inputErrorsEndCapture() = runTest(UnconfinedTestDispatcher()) {
        val input = FakeInput()
        val failure = IllegalStateException("converter")
        var error: AudioCaptureException? = null
        val job = launch {
            error = assertFailsWith<AudioCaptureException> {
                MicrophoneCapture(config, tap(FakeSession(), input)).frames().collect()
            }
        }
        input.listener!!.onError(failure)
        job.join()
        assertEquals(AudioCaptureException.Reason.PLATFORM_ERROR, error?.reason)
        assertSame(failure, error?.cause)
    }

    @Test
    fun aFailedStartUndoesTheSessionSetup() = runTest {
        val session = FakeSession()
        val input = FakeInput().apply {
            startError = { AudioCaptureException(AudioCaptureException.Reason.UNAVAILABLE, "engine") }
        }
        val e = assertFailsWith<AudioCaptureException> { MicrophoneCapture(config, tap(session, input)).frames().collect() }
        assertEquals(AudioCaptureException.Reason.UNAVAILABLE, e.reason)
        assertEquals(listOf("permission", "activate:RECORD", "observe", "unobserve", "deactivate"), session.calls)
    }

    @Test
    fun aConfigurationChangeAfterAFailedStartNeverRestartsTheInput() = runTest {
        var listener: AudioInputListener? = null
        val input = FakeInput().apply {
            // The engine registered its configuration observer, then failed to start.
            onStart = {
                listener = it
                throw AudioCaptureException(AudioCaptureException.Reason.UNAVAILABLE, "engine did not start")
            }
        }
        assertFailsWith<AudioCaptureException> { MicrophoneCapture(config, tap(FakeSession(), input)).frames().collect() }
        listener!!.onConfigurationChange() // a notification delivered after the failed start
        assertEquals(listOf("start:16000/1/10", "stop"), input.calls, "the input is not restarted")
    }

    @Test
    fun aFailedActivationIsReportedAndNothingIsStarted() = runTest {
        val refused = AudioCaptureException(AudioCaptureException.Reason.UNAVAILABLE, "session busy")
        val session = FakeSession().apply { activateError = refused }
        val input = FakeInput()
        assertSame(
            refused,
            assertFailsWith<AudioCaptureException> {
                MicrophoneCapture(config, tap(session, input)).frames().collect()
            },
        )
        assertEquals(emptyList(), input.calls)
    }

    @Test
    fun recordPermissionRawValuesMap() {
        assertEquals(RecordPermission.DENIED, recordPermissionOf(0x64656e79uL))
        assertEquals(RecordPermission.UNDETERMINED, recordPermissionOf(0x756e6474uL))
        assertEquals(RecordPermission.GRANTED, recordPermissionOf(0x67726e74uL))
        assertEquals(RecordPermission.GRANTED, recordPermissionOf(null))
    }

    @Test
    fun chunkAssemblerCutsExactChunksAndStopsWhenAsked() {
        val assembler = ChunkAssembler(4)
        val out = mutableListOf<FloatArray>()
        assembler.add(ramp(0, 3)) {
            out += it
            true
        }
        assertEquals(0, out.size)
        assembler.add(ramp(3, 6)) {
            out += it
            true
        }
        assertEquals(listOf(ramp(0, 4).toList(), ramp(4, 4).toList()), out.map { it.toList() })
        assembler.add(FloatArray(0)) { error("no chunk from nothing") }
        val stopped = mutableListOf<FloatArray>()
        assembler.add(ramp(9, 12)) {
            stopped += it
            false
        }
        assertEquals(1, stopped.size, "emit returning false stops the loop")
        assertContentEquals(floatArrayOf(8f, 9f, 10f, 11f), stopped.single())
        assertFailsWith<IllegalArgumentException> { ChunkAssembler(0) }
    }
}
