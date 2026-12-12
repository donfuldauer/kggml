package com.donfuldauer.kggml.diffusion

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull

class DiffusionProgressTrackerTest {
    private val encode = DiffusionNativePhase.VAE_ENCODE
    private val denoise = DiffusionNativePhase.DENOISING
    private val decode = DiffusionNativePhase.VAE_DECODE

    /** Feeds (native phase, step, total) points; returns the (phase, step) of every event that was not dropped. */
    private fun DiffusionProgressTracker.feed(vararg points: Triple<Int, Int, Int>): List<Pair<DiffusionPhase, Int>> =
        points.mapNotNull { (phase, step, total) -> onProgress(phase, step, total, 0.5f)?.let { it.phase to it.step } }

    private fun p(phase: Int, step: Int, total: Int) = Triple(phase, step, total)

    @Test
    fun denoisingStepsAreReportedInOrder() {
        val tracker = DiffusionProgressTracker()
        val events = (0..3).map { tracker.onProgress(denoise, it, 3, 1.5f) }
        assertEquals(listOf(0, 1, 2, 3), events.map { it!!.step })
        assertEquals(setOf(DiffusionPhase.DENOISING), events.map { it!!.phase }.toSet())
        assertEquals(1.5f, events.last()!!.secondsPerStep)
        assertEquals(DiffusionPhase.DENOISING, tracker.phase)
    }

    @Test
    fun phasesComeFromNativeCodeEncodeThenDenoiseThenDecode() {
        val tracker = DiffusionProgressTracker()
        val events = tracker.feed(
            p(encode, 0, 2),
            p(encode, 1, 2),
            p(encode, 2, 2),
            p(denoise, 0, 3),
            p(denoise, 3, 3),
            p(decode, 0, 2),
            p(decode, 2, 2),
        )
        assertEquals(
            listOf(
                DiffusionPhase.VAE_ENCODE_TILES to 0,
                DiffusionPhase.VAE_ENCODE_TILES to 1,
                DiffusionPhase.VAE_ENCODE_TILES to 2,
                DiffusionPhase.DENOISING to 0,
                DiffusionPhase.DENOISING to 3,
                DiffusionPhase.VAE_TILES to 0,
                DiffusionPhase.VAE_TILES to 2,
            ),
            events,
        )
        assertEquals(DiffusionPhase.VAE_TILES, tracker.phase)
    }

    @Test
    fun twoEncodeSequencesOfAnInpaintingCheckpointAreBothEncodeTiles() {
        val tracker = DiffusionProgressTracker()
        val events = tracker.feed(p(encode, 0, 1), p(encode, 1, 1), p(encode, 0, 1), p(encode, 1, 1), p(denoise, 0, 2))
        assertEquals(
            listOf(
                DiffusionPhase.VAE_ENCODE_TILES,
                DiffusionPhase.VAE_ENCODE_TILES,
                DiffusionPhase.VAE_ENCODE_TILES,
                DiffusionPhase.VAE_ENCODE_TILES,
                DiffusionPhase.DENOISING,
            ),
            events.map { it.first },
        )
    }

    @Test
    fun unknownNativePhasesAreDenoising() {
        assertEquals(DiffusionPhase.DENOISING, DiffusionProgressTracker.phaseOf(DiffusionNativePhase.NONE))
        assertEquals(DiffusionPhase.DENOISING, DiffusionProgressTracker.phaseOf(42))
        assertEquals(DiffusionPhase.DENOISING, DiffusionProgressTracker().onProgress(7, 1, 2, 0f)!!.phase)
    }

    @Test
    fun aStepResetWithinOnePhaseNoLongerFlipsThePhase() {
        // The old heuristic turned a new 0..n sequence after a completed denoising sequence into VAE tiles; the phase
        // now only changes when native code says so.
        val tracker = DiffusionProgressTracker()
        val events = tracker.feed(p(denoise, 0, 2), p(denoise, 1, 2), p(denoise, 2, 2), p(denoise, 0, 2), p(denoise, 1, 2))
        assertEquals(setOf(DiffusionPhase.DENOISING), events.map { it.first }.toSet())
        assertEquals(listOf(0, 1, 2, 0, 1), events.map { it.second })
    }

    @Test
    fun exactRepeatsAreDroppedWithinAPhaseOnly() {
        val tracker = DiffusionProgressTracker()
        assertEquals(
            listOf(0, 1, 2),
            tracker.feed(p(denoise, 0, 2), p(denoise, 0, 2), p(denoise, 1, 2), p(denoise, 1, 2), p(denoise, 2, 2), p(denoise, 2, 2))
                .map { it.second },
        )
        // The same (step, total) in another phase starts a new sequence.
        val switched = DiffusionProgressTracker().feed(p(encode, 0, 2), p(denoise, 0, 2), p(decode, 0, 2), p(decode, 0, 2))
        assertEquals(
            listOf(DiffusionPhase.VAE_ENCODE_TILES to 0, DiffusionPhase.DENOISING to 0, DiffusionPhase.VAE_TILES to 0),
            switched,
        )
    }

    @Test
    fun outOfRangeValuesAreClampedInsteadOfFailingInsideTheNativeCallback() {
        val tracker = DiffusionProgressTracker()
        val over = tracker.onProgress(denoise, 9, 4, Float.NaN)!!
        assertEquals(4, over.step)
        assertEquals(4, over.totalSteps)
        assertEquals(0f, over.secondsPerStep)
        val negative = DiffusionProgressTracker().onProgress(encode, -3, -1, -2f)!!
        assertEquals(DiffusionPhase.VAE_ENCODE_TILES, negative.phase)
        assertEquals(0, negative.step)
        assertEquals(0, negative.totalSteps)
        assertEquals(0f, negative.secondsPerStep)
        assertNull(DiffusionProgressTracker().apply { onProgress(decode, 1, 2, 0f) }.onProgress(decode, 1, 2, 0f))
        // Clamped repeats are repeats too.
        assertNull(DiffusionProgressTracker().apply { onProgress(decode, 5, 2, 0f) }.onProgress(decode, 9, 2, 0f))
    }
}
