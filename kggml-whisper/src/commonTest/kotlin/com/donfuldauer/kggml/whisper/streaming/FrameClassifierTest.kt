package com.donfuldauer.kggml.whisper.streaming

import com.donfuldauer.kggml.core.speech.EnergyFrameClassifier
import com.donfuldauer.kggml.core.speech.FrameClassifier
import com.donfuldauer.kggml.core.speech.OverflowPolicy
import com.donfuldauer.kggml.core.speech.PcmRingBuffer
import com.donfuldauer.kggml.core.speech.SpeechTurn
import com.donfuldauer.kggml.core.speech.SpeechTurnDetector
import com.donfuldauer.kggml.core.speech.TurnEndReason
import com.donfuldauer.kggml.core.speech.VadState
import kotlin.math.sqrt
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/**
 * The frame classifiers of [SpeechTurnDetector] (#302): the energy classifier classifies exactly like the detector's RMS
 * gate always did, batching never changes the turns, and the Silero classifier's hysteresis and 32 ms frames drive the
 * unchanged onset / pause / 30 s split state machine.
 */
class FrameClassifierTest {
    /** Audio with loud, quiet and silent stretches, so frames fall on both sides of the threshold. */
    private fun mixed(samples: Int, seed: Int): FloatArray {
        val random = Random(seed)
        val out = FloatArray(samples)
        var amplitude = 0f
        for (i in out.indices) {
            if (i % 1_200 == 0) amplitude = listOf(0f, 0.004f, 0.02f, 0.2f)[random.nextInt(4)]
            out[i] = amplitude * (random.nextFloat() * 2f - 1f)
        }
        return out
    }

    /** The detector's RMS gate before the classifier existed: per frame, `sqrt(sum(x^2) / n) >= threshold`. */
    private fun referenceVoiced(audio: FloatArray, frame: Int, threshold: Float): BooleanArray =
        BooleanArray(audio.size / frame) { f ->
            var sum = 0.0
            for (k in f * frame until (f + 1) * frame) sum += audio[k].toDouble() * audio[k]
            sqrt(sum / frame).toFloat() >= threshold
        }

    @Test
    fun energyClassifierMatchesThePerFrameRmsGate() {
        val config = VadConfig()
        for (seed in 1..5) {
            val audio = mixed(48_000, seed)
            val classifier = EnergyFrameClassifier(config.frameSamples, config.speechThreshold)
            val frames = audio.size / config.frameSamples
            val voiced = BooleanArray(frames)
            classifier.classify(audio, frames, voiced)
            assertContentEquals(referenceVoiced(audio, config.frameSamples, config.speechThreshold), voiced, "seed $seed")
        }
    }

    @Test
    fun batchingNeverChangesTheTurns() {
        val config = VadConfig(maxTurnMs = 5_000)
        val audio = mixed(16_000 * 40, 7)
        fun turns(feed: (SpeechTurnDetector) -> Unit): List<String> {
            val out = mutableListOf<String>()
            val vad = vadTurnDetector(config) { out += "$it" }
            feed(vad)
            val _ = vad.flush()
            return out
        }
        // Frame by frame (the old per-frame processing) ...
        val frameByFrame = turns { vad ->
            for (i in audio.indices step config.frameSamples) {
                vad.accept(
                    audio,
                    i,
                    minOf(
                        config.frameSamples,
                        audio.size - i,
                    ),
                )
            }
        }
        assertTrue(frameByFrame.size > 3, "$frameByFrame")
        // ... odd chunks, one big batch, and a ring buffer drained at random fill levels all give the same turns.
        val random = Random(3)
        assertEquals(
            frameByFrame,
            turns { vad ->
                var i = 0
                while (i <
                    audio.size
                ) {
                    val n = minOf(random.nextInt(1, 7_000), audio.size - i)
                    vad.accept(audio, i, n)
                    i += n
                }
            },
        )
        assertEquals(frameByFrame, turns { vad -> vad.accept(audio) })
        assertEquals(
            frameByFrame,
            turns { vad ->
                val ring = PcmRingBuffer(20_000, OverflowPolicy.DROP_NEWEST)
                var i = 0
                while (i < audio.size) {
                    val n = minOf(random.nextInt(1, 20_000), audio.size - i, ring.remainingCapacity)
                    i += ring.write(audio, i, n)
                    if (random.nextBoolean()) {
                        val _ = vad.drain(ring)
                    }
                }
                val _ = vad.drain(ring)
            },
        )
    }

    /** A Silero classifier whose probability per 512-sample frame comes from [script] (by frame index). */
    private class Scripted(private val script: (Long) -> Float) {
        var frame = 0L
        val calls = mutableListOf<Int>()
        val classifier = SileroFrameClassifier(512, threshold = 0.5f, negativeThreshold = 0.35f) { _, samples ->
            calls += samples
            FloatArray(samples / 512) { script(frame++) }
        }
    }

    @Test
    fun sileroHysteresisStartsAtTheThresholdAndEndsBelowTheNegativeOne() {
        val probs = floatArrayOf(0.4f, 0.49f, 0.5f, 0.4f, 0.36f, 0.35f, 0.34f, 0.45f, 0.6f, 0.1f)
        val scripted = Scripted { probs[it.toInt()] }
        val voiced = BooleanArray(probs.size)
        // Two calls: the state carries across them.
        scripted.classifier.classify(FloatArray(512 * 4), 4, voiced)
        val rest = BooleanArray(6)
        scripted.classifier.classify(FloatArray(512 * 6), 6, rest)
        rest.copyInto(voiced, 4)
        assertContentEquals(
            booleanArrayOf(false, false, true, true, true, true, false, false, true, false),
            voiced,
        )
        scripted.classifier.classify(FloatArray(0), 0, BooleanArray(0)) // nothing to classify: no native call
        assertEquals(listOf(512 * 4, 512 * 6), scripted.calls)
    }

    @Test
    fun sileroFramesDriveTheTurnStateMachine() {
        // Speech in frames 100..199 (3.2 s .. 6.4 s): default config, 32 ms frames.
        val scripted = Scripted { if (it in 100L..199L) 0.9f else 0.05f }
        val turns = mutableListOf<SpeechTurn>()
        val vad = vadTurnDetector(VadConfig(detector = VadDetector.Silero()), scripted.classifier) { turns += it }
        vad.accept(FloatArray(512 * 400))
        val turn = turns.single()
        assertEquals(TurnEndReason.PAUSE, turn.reason)
        // Onset: 90 ms -> 3 frames; history: 300 ms + 3 frames; pause: 600 ms -> 19 frames.
        assertEquals(103L * 512 - (4_800 + 3 * 512), turn.startSample)
        assertEquals(219 * 512 - turn.startSample, turn.audioSamples.toLong())
        // One native call per batch of frames (31 frames of 512 samples fit in ~1 s), never per frame.
        assertTrue(scripted.calls.all { it % 512 == 0 && it <= 31 * 512 }, "${scripted.calls}")
        assertEquals(400 * 512, scripted.calls.sum())
    }

    @Test
    fun continuousSileroSpeechIsSplitAtThirtySecondsAndContinues() {
        val scripted = Scripted { 0.9f }
        val turns = mutableListOf<SpeechTurn>()
        val vad = vadTurnDetector(VadConfig(detector = VadDetector.Silero()), scripted.classifier) { turns += it }
        vad.accept(FloatArray(16_000 * 70))
        val _ = vad.flush()
        assertEquals(listOf(TurnEndReason.MAX_LENGTH, TurnEndReason.MAX_LENGTH, TurnEndReason.FLUSH), turns.map { it.reason })
        for (t in turns) assertTrue(t.audioSamples <= 480_000, "$t")
        // Turns are contiguous: each continues exactly where the previous one ended.
        for ((a, b) in turns.zipWithNext()) assertEquals(a.startSample + a.audioSamples, b.startSample)
        assertEquals(16_000L * 70, turns.last().startSample + turns.last().audioSamples)
    }

    @Test
    fun sileroCapacityIsCheckedWithItsOwnFrameNotTheIgnoredFrameMs() {
        // 0 + 920 + 32 fits in 1000 ms with Silero's 32 ms frame, whatever frameMs says (Silero ignores it).
        val silero = VadConfig(frameMs = 100, minSpeechMs = 920, preRollMs = 0, maxTurnMs = 1_000, detector = VadDetector.Silero())
        assertEquals(100, silero.frameMs)
        // The energy detector still needs 920 + 100 ms.
        assertFailsWith<IllegalArgumentException> {
            VadConfig(frameMs = 100, minSpeechMs = 920, preRollMs = 0, maxTurnMs = 1_000)
        }
    }

    @Test
    fun aHugeTrailingSilenceNeverWrapsToASingleFramePause() {
        // 200,000,000 ms is 3.2e9 samples: past Int.MAX_VALUE. One quiet frame must not commit the turn.
        val scripted = Scripted { if (it < 20L) 0.9f else 0.05f }
        val turns = mutableListOf<SpeechTurn>()
        val config = VadConfig(trailingSilenceMs = 200_000_000, detector = VadDetector.Silero())
        val vad = vadTurnDetector(config, scripted.classifier) { turns += it }
        vad.accept(FloatArray(512 * 60))
        assertTrue(turns.isEmpty(), "$turns")
        assertEquals(VadState.TRAILING_PAUSE, vad.state, "still waiting for the pause to end")
    }
}
