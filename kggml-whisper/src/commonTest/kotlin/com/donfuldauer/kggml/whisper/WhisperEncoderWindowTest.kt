package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.core.TranscriptionEvent.PartialHypothesis
import com.donfuldauer.kggml.testing.ConcurrentLog
import com.donfuldauer.kggml.testing.awaitCondition
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.consumeAsFlow
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout

/**
 * [TranscriptionOptions.encoderWindow] (#399): the window [WhisperEncoderWindow.FitAudio] computes, option validation,
 * and the `audio_ctx` that reaches the bridge from [WhisperEngine.transcribe] and from every decode of a stream.
 */
class WhisperEncoderWindowTest {
    private suspend fun <T> real(block: suspend CoroutineScope.() -> T): T =
        withContext(Dispatchers.Default) { withTimeout(10.seconds, block) }

    private fun seconds(s: Double) = (s * WhisperEngine.SAMPLE_RATE).toInt()

    // ---- window computation -----------------------------------------------------------------------------

    @Test
    fun fullIsAlwaysTheModelsWindow() {
        for (samples in listOf(0, 16_000, seconds(5.0), seconds(45.0))) {
            assertEquals(0, WhisperEncoderWindow.Full.audioContextFor(samples, 1_500))
        }
    }

    @Test
    fun fitAudioAddsTheMarginAndRoundsUpToTheGranularity() {
        // 2 s + 2 s default margin = 200 frames -> 256 (4 x 64).
        assertEquals(256, WhisperEncoderWindow.FitAudio().audioContextFor(seconds(2.0), 1_500))
        // 2 s + 1 s margin = 150 frames -> 192 (3 x 64).
        assertEquals(192, WhisperEncoderWindow.FitAudio(marginMs = 1_000).audioContextFor(seconds(2.0), 1_500))
        // 2 s without margin = exactly 100 frames -> 128.
        assertEquals(128, WhisperEncoderWindow.FitAudio(marginMs = 0).audioContextFor(seconds(2.0), 1_500))
        // Exactly 64 frames (1.28 s) stays 64; one sample more needs the next multiple.
        assertEquals(64, fitAudioContext(seconds(1.28), marginMs = 0, modelFrames = 1_500))
        assertEquals(128, fitAudioContext(seconds(1.28) + 1, marginMs = 0, modelFrames = 1_500))
        // 10 s + 500 ms = 525 frames -> 576.
        assertEquals(576, fitAudioContext(seconds(10.0), marginMs = 500, modelFrames = 1_500))
    }

    @Test
    fun fitAudioAppliesThePaddingFloorToShortInput() {
        // Native code pads everything below 1 s to 1 s: 1 s + 1 s margin = 100 frames -> 128.
        for (samples in listOf(0, 1, 3_200, 15_999, 16_000)) {
            assertEquals(128, fitAudioContext(samples, marginMs = 1_000, modelFrames = 1_500), "samples=$samples")
        }
        assertEquals(64, fitAudioContext(0, marginMs = 0, modelFrames = 1_500))
    }

    @Test
    fun fitAudioUsesTheFullWindowOnceItReachesTheModels() {
        // 28.5 s + 1 s = 1475 frames -> 1536 >= 1500: full.
        assertEquals(0, fitAudioContext(seconds(28.5), marginMs = 1_000, modelFrames = 1_500))
        // Longer than one 30 s window: full (whisper.cpp applies one window to every 30 s window).
        assertEquals(0, fitAudioContext(seconds(45.0), marginMs = 0, modelFrames = 1_500))
        assertEquals(0, fitAudioContext(seconds(30.0), marginMs = 0, modelFrames = 1_500))
        // 27 s = 1350 frames -> 1408 < 1500.
        assertEquals(1_408, fitAudioContext(seconds(27.0), marginMs = 0, modelFrames = 1_500))
        // The largest margin never overflows.
        assertEquals(0, fitAudioContext(Int.MAX_VALUE, WhisperEncoderWindow.MAX_MARGIN_MS, modelFrames = 1_500))
    }

    @Test
    fun fitAudioIsCappedByASmallerModelWindow() {
        assertEquals(64, fitAudioContext(seconds(1.0), marginMs = 0, modelFrames = 200))
        assertEquals(192, fitAudioContext(seconds(3.0), marginMs = 0, modelFrames = 200))
        assertEquals(0, fitAudioContext(seconds(4.0), marginMs = 0, modelFrames = 200))
        assertEquals(0, fitAudioContext(seconds(1.0), marginMs = 0, modelFrames = 0))
    }

    @Test
    fun fitAudioWindowsAlwaysCoverTheAudio() {
        for (ms in 0..29_000 step 37) {
            val samples = ms * 16
            val window = fitAudioContext(samples, marginMs = 0, modelFrames = 1_500)
            if (window == 0) continue
            assertEquals(0, window % WhisperEncoderWindow.GRANULARITY_FRAMES)
            assertTrue(window.toLong() * WhisperEncoderWindow.FRAME_MS >= maxOf(ms, 1_000), "ms=$ms window=$window")
        }
    }

    // ---- validation -------------------------------------------------------------------------------------

    @Test
    fun marginIsValidated() {
        assertFailsWith<IllegalArgumentException> { WhisperEncoderWindow.FitAudio(marginMs = -1) }
        assertFailsWith<IllegalArgumentException> {
            WhisperEncoderWindow.FitAudio(marginMs = WhisperEncoderWindow.MAX_MARGIN_MS + 1)
        }
        assertEquals(0, WhisperEncoderWindow.FitAudio(marginMs = 0).marginMs)
        assertEquals(30_000, WhisperEncoderWindow.FitAudio(marginMs = 30_000).marginMs)
        assertEquals(WhisperEncoderWindow.DEFAULT_MARGIN_MS, WhisperEncoderWindow.FitAudio().marginMs)
    }

    @Test
    fun defaultIsTheFullWindow() {
        assertEquals(WhisperEncoderWindow.Full, TranscriptionOptions().encoderWindow)
        assertEquals(WhisperEncoderWindow.Full, TranscriptionOptions.DEFAULT.encoderWindow)
        assertEquals(WhisperEncoderWindow.Full, StreamingOptions.DEFAULT.transcription.encoderWindow)
    }

    // ---- engine wiring ----------------------------------------------------------------------------------

    @Test
    fun transcribePassesTheFullWindowByDefault() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge)
        val _ = real { engine.transcribe(FloatArray(seconds(2.0))) } // only the recorded params matter
        assertEquals(0, bridge.transcribes.items.single().params.audioContext)
        engine.close()
    }

    @Test
    fun transcribePassesTheFittedWindow() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge)
        val options = TranscriptionOptions(encoderWindow = WhisperEncoderWindow.FitAudio())
        val _ = real { engine.transcribe(FloatArray(seconds(2.0)), options = options) } // only the params matter
        val _ = real { engine.transcribe(FloatArray(seconds(40.0)), options = options) }
        assertEquals(listOf(256, 0), bridge.transcribes.items.map { it.params.audioContext })
        engine.close()
    }

    @Test
    fun theModelsOwnWindowCapsTheFit() = runTest {
        val bridge = FakeWhisperBridge().apply { audioContext = 100 }
        val engine = openTestEngine(bridge)
        val options = TranscriptionOptions(encoderWindow = WhisperEncoderWindow.FitAudio(marginMs = 0))
        val _ = real { engine.transcribe(FloatArray(seconds(1.0)), options = options) } // 64 < 100
        val _ = real { engine.transcribe(FloatArray(seconds(1.5)), options = options) } // 128 >= 100: full
        assertEquals(listOf(64, 0), bridge.transcribes.items.map { it.params.audioContext })
        engine.close()
    }

    @Test
    fun everyStreamingDecodeIsFittedToItsOwnAudio() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge)
        val audio = Channel<FloatArray>(Channel.UNLIMITED)
        val events = ConcurrentLog<TranscriptionEvent>()
        val options = StreamingOptions(
            partialStepMs = 300,
            transcription = TranscriptionOptions(encoderWindow = WhisperEncoderWindow.FitAudio(marginMs = 200)),
        )
        val job = launch(Dispatchers.Default) {
            engine.transcribeStream(audio.consumeAsFlow(), options = options).collect { events.add(it) }
        }
        // A short turn with one partial decode, then a 4.8 s turn.
        audio.send(speech(450))
        awaitCondition { events.items.count { it is PartialHypothesis } == 1 }
        audio.send(silence(900))
        audio.send(speech(4_800))
        audio.send(silence(900))
        audio.close()
        real { job.join() }

        val calls = bridge.stateTranscribes.items
        assertTrue(calls.any { it.isPartial }, "partial decodes ran: $calls")
        val commits = calls.filter { !it.isPartial }
        assertEquals(2, commits.size, "both turns committed")
        for (call in calls) {
            assertEquals(fitAudioContext(call.count, marginMs = 200, modelFrames = 1_500), call.params.audioContext)
            assertTrue(call.params.audioContext in 1 until 1_500, "fitted, got ${call.params.audioContext}")
        }
        // The turns differ in length, so their windows do too.
        assertTrue(commits[0].params.audioContext < commits[1].params.audioContext, "$commits")
        engine.close()
    }

    @Test
    fun streamsUseTheFullWindowByDefault() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge)
        val audio = concat(silence(450), speech(2_400), silence(990))
        val _ = real { engine.transcribeStream(flowOf(audio)).toList() } // only the recorded params matter
        assertTrue(bridge.stateTranscribes.items.isNotEmpty())
        assertTrue(bridge.stateTranscribes.items.all { it.params.audioContext == 0 })
        engine.close()
    }

    private fun speech(ms: Int) = FloatArray(ms * 16) { if (it % 2 == 0) 0.1f else -0.1f }

    private fun silence(ms: Int) = FloatArray(ms * 16)

    private fun concat(vararg parts: FloatArray): FloatArray {
        val out = FloatArray(parts.sumOf { it.size })
        var pos = 0
        for (p in parts) {
            p.copyInto(out, pos)
            pos += p.size
        }
        return out
    }
}
