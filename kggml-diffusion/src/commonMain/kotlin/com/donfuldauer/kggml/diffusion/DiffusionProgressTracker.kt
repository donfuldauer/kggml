package com.donfuldauer.kggml.diffusion

/**
 * Turns raw `kggml_diffusion_progress_callback` points into [DiffusionEvent.Progress] events.
 *
 * The phase of each point comes from native code (`kggml_diffusion_progress_phase()`, #291): stable-diffusion.cpp
 * reports `0..tiles` for each tiled VAE encode ([DiffusionPhase.VAE_ENCODE_TILES]), `0` when the sampler starts and
 * `1..total` after each denoising step ([DiffusionPhase.DENOISING]), then `0..tiles` for a tiled VAE decode
 * ([DiffusionPhase.VAE_TILES]). The tracker:
 *
 * - maps the native phase ([phaseOf]; an unknown value is [DiffusionPhase.DENOISING]);
 * - clamps out-of-range values (`total < 0`, `step` outside `0..total`) instead of failing inside a native callback;
 * - drops exact repeats of the previous point within the same phase and image (a change of phase, or of the image of a
 *   batch, #422, always starts a new sequence).
 *
 * Not thread-safe: used by one generation on the engine thread.
 */
internal class DiffusionProgressTracker {
    /** Phase of the last reported point ([DiffusionPhase.DENOISING] before any). */
    var phase: DiffusionPhase = DiffusionPhase.DENOISING
        private set

    private var lastStep = -1
    private var lastTotal = -1
    private var lastImage = 0

    /** Maps one raw progress point of native phase [nativePhase]; returns `null` for a repeat of the previous one. */
    fun onProgress(
        nativePhase: Int,
        step: Int,
        totalSteps: Int,
        secondsPerStep: Float,
        imageIndex: Int = 0,
    ): DiffusionEvent.Progress? {
        val current = phaseOf(nativePhase)
        val total = totalSteps.coerceAtLeast(0)
        val clamped = step.coerceIn(0, total)
        val image = imageIndex.coerceAtLeast(0)
        if (current == phase && clamped == lastStep && total == lastTotal && image == lastImage) return null
        phase = current
        lastStep = clamped
        lastTotal = total
        lastImage = image
        val seconds = if (secondsPerStep.isFinite() && secondsPerStep >= 0f) secondsPerStep else 0f
        return DiffusionEvent.Progress(current, clamped, total, seconds, image)
    }

    companion object {
        /** The [DiffusionPhase] of a `KGGML_DIFFUSION_PHASE_*` value; unknown (future) values are denoising. */
        fun phaseOf(nativePhase: Int): DiffusionPhase = when (nativePhase) {
            DiffusionNativePhase.VAE_DECODE -> DiffusionPhase.VAE_TILES
            DiffusionNativePhase.VAE_ENCODE -> DiffusionPhase.VAE_ENCODE_TILES
            else -> DiffusionPhase.DENOISING
        }
    }
}
