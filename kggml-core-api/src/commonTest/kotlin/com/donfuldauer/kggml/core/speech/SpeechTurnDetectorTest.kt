package com.donfuldauer.kggml.core.speech

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/**
 * The engine-neutral turn detector (#402). Whisper's tests (`VadTurnDetectorTest`, `FrameClassifierTest`) cover the
 * state machine in depth through Whisper's configuration; these cover what other engines rely on: no padding unless
 * asked, explicit limits, and argument checks.
 */
class SpeechTurnDetectorTest {
    private val frame = 160 // 10 ms at 16 kHz

    private fun detector(
        turns: MutableList<SpeechTurn>,
        minSpeechMs: Int = 20,
        trailingSilenceMs: Int = 30,
        preRollMs: Int = 10,
        maxTurnMs: Int = 1_000,
        minTurnSamples: Int = 0,
    ) = SpeechTurnDetector(
        classifier = EnergyFrameClassifier(frame, threshold = 0.1f),
        limits = TurnLimits(minSpeechMs, trailingSilenceMs, preRollMs, maxTurnMs, minTurnSamples),
    ) { turns += it }

    private fun speech(frames: Int) = FloatArray(frames * frame) { 0.5f }

    private fun silence(frames: Int) = FloatArray(frames * frame)

    @Test
    fun pauseCommitsAnUnpaddedTurnWithPreRoll() {
        val turns = mutableListOf<SpeechTurn>()
        val vad = detector(turns)
        assertEquals(TurnLimits(20, 30, 10, 1_000), vad.limits)
        vad.accept(silence(5))
        assertEquals(VadState.SILENCE, vad.state)
        vad.accept(speech(4))
        assertEquals(VadState.SPEECH, vad.state)
        assertTrue(vad.activeTurnSamples > 0)
        vad.accept(silence(3))
        val turn = turns.single()
        assertEquals(TurnEndReason.PAUSE, turn.reason)
        // 1 frame of pre-roll + 4 speech frames + 3 trailing silence frames, not padded.
        assertEquals(8 * frame, turn.audioSamples)
        assertEquals(turn.audioSamples, turn.samples.size)
        assertFalse(turn.isPadded)
        assertEquals(4L * frame, turn.startSample)
        assertEquals(80L, turn.audioDurationMs)
        assertEquals(1L, vad.turnsEmitted)
        assertEquals(12L * frame, vad.streamPosition)
    }

    @Test
    fun minTurnSamplesPadsShortTurns() {
        val turns = mutableListOf<SpeechTurn>()
        val vad = detector(turns, minTurnSamples = 16_000)
        vad.accept(speech(3))
        assertTrue(vad.flush())
        val turn = turns.single()
        assertEquals(TurnEndReason.FLUSH, turn.reason)
        assertEquals(16_000, turn.samples.size)
        assertTrue(turn.isPadded)
        assertContentEquals(speech(3), turn.samples.copyOf(turn.audioSamples))
    }

    @Test
    fun maxTurnSplitsAndContinues() {
        val turns = mutableListOf<SpeechTurn>()
        val vad = detector(turns, maxTurnMs = 100)
        vad.accept(speech(25))
        assertTrue(turns.size >= 2)
        assertEquals(TurnEndReason.MAX_LENGTH, turns.first().reason)
        assertTrue(turns.all { it.audioSamples <= 10 * frame })
        assertTrue(vad.flush())
        assertEquals(25 * frame, turns.sumOf { it.audioSamples })
    }

    @Test
    fun limitsThatLeaveExactlyOneFrameAreAccepted() {
        val turns = mutableListOf<SpeechTurn>()
        // 10 ms pre-roll + 20 ms onset + one 10 ms frame = 40 ms.
        val vad = detector(turns, preRollMs = 10, minSpeechMs = 20, maxTurnMs = 40)
        vad.accept(speech(6))
        assertTrue(vad.flush())
        assertTrue(turns.all { it.audioSamples <= 4 * frame })
        assertEquals(6 * frame, turns.sumOf { it.audioSamples })
        // The longest turn shared by every engine (5 minutes) is accepted.
        detector(turns, maxTurnMs = 300_000)
    }

    @Test
    fun resetDiscardsTheTurnInProgress() {
        val turns = mutableListOf<SpeechTurn>()
        val vad = detector(turns)
        vad.accept(speech(4))
        vad.reset()
        assertFalse(vad.flush())
        assertEquals(0, turns.size)
        assertEquals(0L, vad.streamPosition)
    }

    @Test
    fun rejectsInvalidLimits() {
        val turns = mutableListOf<SpeechTurn>()
        assertFailsWith<IllegalArgumentException> { detector(turns, minSpeechMs = -1) }
        assertFailsWith<IllegalArgumentException> { detector(turns, trailingSilenceMs = -1) }
        assertFailsWith<IllegalArgumentException> { detector(turns, preRollMs = -1) }
        assertFailsWith<IllegalArgumentException> { detector(turns, minTurnSamples = -1) }
        assertFailsWith<IllegalArgumentException> { detector(turns, maxTurnMs = 0) }
        // Pre-roll + onset + one frame must fit in the longest turn.
        assertFailsWith<IllegalArgumentException> { detector(turns, preRollMs = 100, maxTurnMs = 100) }
        // Huge limits are rejected instead of wrapping into small buffers.
        assertFailsWith<IllegalArgumentException> { detector(turns, preRollMs = 268_435_456, maxTurnMs = 300_000) }
        assertFailsWith<IllegalArgumentException> { detector(turns, minSpeechMs = 268_435_460, maxTurnMs = 300_000) }
        assertFailsWith<IllegalArgumentException> { detector(turns, maxTurnMs = Int.MAX_VALUE) }
        assertFailsWith<IllegalArgumentException> { detector(turns, maxTurnMs = 300_001) }
        // A huge frame is rejected by the limit checks before any buffer is allocated.
        assertFailsWith<IllegalArgumentException> {
            SpeechTurnDetector(EnergyFrameClassifier(Int.MAX_VALUE, 0.1f), TurnLimits(0, 0, 0, 300_000)) {}
        }
        assertFailsWith<IllegalStateException> { SpeechTurn(FloatArray(4), 0, 0, TurnEndReason.PAUSE) }
    }
}
