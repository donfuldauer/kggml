package com.donfuldauer.kggml.diffusion

import com.donfuldauer.kggml.core.ExperimentalKggmlApi

/**
 * How a [DiffusionCache] decides which denoising steps reuse or predict the model's output instead of running the model.
 * [DiffusionModelInfo.supportedCacheModes] lists the ones the loaded model supports.
 */
public enum class DiffusionCacheMode(internal val nativeValue: Int, internal val defaultEndFraction: Float) {
    /**
     * For DiT models (SD 3.5, Flux, Z-Image, Qwen-Image, ...): reuses the last output while the change it estimates from
     * the model's input stays below the threshold (0.2 by default). Experimental: new in 0.7.0.
     */
    @ExperimentalKggmlApi
    EASYCACHE(nativeValue = 1, defaultEndFraction = 0.95f),

    /**
     * For UNet models (SD 1.x / 2.x / XL): like [EASYCACHE], with a threshold (1.0 by default) that adapts to the noise
     * schedule. The default can leave visible blotches: use 0.5 or less, or [SPECTRUM]. Experimental: new in 0.7.0.
     */
    @ExperimentalKggmlApi
    UCACHE(nativeValue = 2, defaultEndFraction = 0.95f),

    /**
     * For DiT models: reuses the last output while the model's input has changed by less than the threshold (0.08 by
     * default), always between 15 % and 95 % of the steps. Experimental: new in 0.7.0.
     */
    @ExperimentalKggmlApi
    DBCACHE(nativeValue = 3, defaultEndFraction = 0.95f),

    /**
     * For UNet and DiT models: after a warm-up the model runs only every few steps, and the steps in between are predicted
     * from the outputs so far. The number of skipped steps depends on the step count alone, not on the picture. It has no
     * threshold and does not work with the [DiffusionSampler.EULER_CFG_PP] and [DiffusionSampler.EULER_A_CFG_PP] samplers.
     * Experimental: new in 0.7.0.
     */
    @ExperimentalKggmlApi
    SPECTRUM(nativeValue = 6, defaultEndFraction = 0.9f),
    ;

    internal companion object {
        /** The modes of `kggml_diffusion_context_info.cache_modes`, a bit mask of `1 << nativeValue`. */
        fun fromMask(mask: Int): Set<DiffusionCacheMode> = entries.filterTo(mutableSetOf()) { mask and (1 shl it.nativeValue) != 0 }
    }
}

/**
 * Step cache of a generation ([DiffusionGenerationParams.cache]): some denoising steps reuse or predict the model's output
 * instead of running the model, which makes the denoising faster and changes the picture a little. The more steps are
 * skipped, the faster and the less faithful the result. [DiffusionEvent.Completed.cachedSteps] says how many were.
 *
 * It pays off from about 15 steps; few-step models (Turbo, Lightning, LCM, SDXS) have no steps to spare. Each image of a
 * batch has a cache of its own. Progress, previews and cancellation work as without one. The settings that are `null`
 * use the mode's default, and a setting the [mode] does not use is rejected.
 *
 * Experimental: new in 0.7.0; stable-diffusion.cpp's caches still change, and more modes may reshape it.
 *
 * @property mode how steps are chosen; the loaded model must support it ([DiffusionModelInfo.supportedCacheModes]).
 * @property threshold how much change a reused step may have, finite and `>= 0`: higher skips more steps, `0` none. `null` =
 *   0.2 for [DiffusionCacheMode.EASYCACHE], 1.0 for [DiffusionCacheMode.UCACHE], 0.08 for [DiffusionCacheMode.DBCACHE].
 *   Not used by [DiffusionCacheMode.SPECTRUM].
 * @property startFraction the model runs on every step before this part of the noise schedule, in `[0, 1)` and below the end;
 *   `null` = 0.15. Only for [DiffusionCacheMode.EASYCACHE] and [DiffusionCacheMode.UCACHE].
 * @property endFraction the model runs on every step after this part of the schedule, in `(0, 1]`; `null` = 0.95, and 0.9
 *   for [DiffusionCacheMode.SPECTRUM]. Not used by [DiffusionCacheMode.DBCACHE].
 * @property tuning settings of a single mode that rarely need a change.
 * @throws IllegalArgumentException when a value is out of range or not used by [mode].
 */
public class DiffusionCache @ExperimentalKggmlApi constructor(
    @property:ExperimentalKggmlApi
    public val mode: DiffusionCacheMode,
    @property:ExperimentalKggmlApi
    public val threshold: Float? = null,
    @property:ExperimentalKggmlApi
    public val startFraction: Float? = null,
    @property:ExperimentalKggmlApi
    public val endFraction: Float? = null,
    @property:ExperimentalKggmlApi
    public val tuning: DiffusionCacheTuning = DiffusionCacheTuning(),
) {
    init {
        if (threshold != null) {
            require(mode != DiffusionCacheMode.SPECTRUM) { "SPECTRUM has no threshold" }
            require(threshold.isFinite() && threshold >= 0f) { "threshold must be finite and >= 0, was $threshold" }
        }
        val end = endFraction ?: mode.defaultEndFraction
        if (endFraction != null) {
            require(mode != DiffusionCacheMode.DBCACHE) { "DBCACHE has no endFraction" }
            require(endFraction > 0f && endFraction <= 1f) { "endFraction must be in (0, 1], was $endFraction" }
        }
        if (mode == DiffusionCacheMode.EASYCACHE || mode == DiffusionCacheMode.UCACHE) {
            val start = startFraction ?: DEFAULT_START_FRACTION
            require(start >= 0f && start < end) { "startFraction must be in [0, 1) and below endFraction ($end), was $start" }
        } else {
            require(startFraction == null) { "$mode has no startFraction" }
        }
        require(mode == DiffusionCacheMode.UCACHE || !tuning.changesUCache) { "$mode does not use the UCACHE tuning" }
        require(mode == DiffusionCacheMode.SPECTRUM || !tuning.changesSpectrum) { "$mode does not use the SPECTRUM tuning" }
    }

    /** Caches are equal when their modes and settings are equal. */
    override fun equals(other: Any?): Boolean = other is DiffusionCache && mode == other.mode && settings() == other.settings()

    /** Hash of the mode and the settings, consistent with [equals]. */
    override fun hashCode(): Int = mode.hashCode() * 31 + settings().hashCode()

    /** The mode and the settings. */
    override fun toString(): String = "DiffusionCache(mode=$mode, threshold=$threshold, startFraction=$startFraction, " +
        "endFraction=$endFraction, tuning=$tuning)"

    private fun settings(): List<Any?> = listOf(threshold, startFraction, endFraction, tuning)

    internal fun toRaw(): RawStepCache = RawStepCache(
        mode = mode.nativeValue,
        threshold = threshold ?: RawStepCache.MODE_DEFAULT,
        startFraction = startFraction ?: DEFAULT_START_FRACTION,
        endFraction = endFraction ?: RawStepCache.MODE_DEFAULT,
        errorDecay = tuning.errorDecay,
        relativeThreshold = tuning.relativeThreshold,
        resetErrorOnCompute = tuning.resetErrorOnCompute,
        spectrumBlend = tuning.spectrumBlend,
        spectrumDegree = tuning.spectrumDegree,
        spectrumRegularization = tuning.spectrumRegularization,
        spectrumWindow = tuning.spectrumWindow,
        spectrumWindowGrowth = tuning.spectrumWindowGrowth,
        spectrumWarmupSteps = tuning.spectrumWarmupSteps,
    )

    private companion object {
        /** stable-diffusion.cpp's start_percent. */
        const val DEFAULT_START_FRACTION = 0.15f
    }
}

/**
 * Settings of a [DiffusionCache] that belong to a single mode. The defaults are stable-diffusion.cpp's; a cache rejects a
 * changed setting of another mode.
 *
 * Experimental: new in 0.7.0; it follows stable-diffusion.cpp's parameters.
 *
 * @property errorDecay [DiffusionCacheMode.UCACHE]: how much of the error estimated so far counts for the next step, in
 *   `[0, 1]`; lower skips more steps.
 * @property relativeThreshold [DiffusionCacheMode.UCACHE]: `true` compares the error with the threshold times the size of
 *   the model's output, `false` with the threshold itself.
 * @property resetErrorOnCompute [DiffusionCacheMode.UCACHE]: whether a step that runs the model clears the error estimated so
 *   far; `false` skips fewer steps.
 * @property spectrumBlend [DiffusionCacheMode.SPECTRUM]: the share of the Chebyshev prediction in `[0, 1]`; the rest is a
 *   Taylor prediction.
 * @property spectrumDegree [DiffusionCacheMode.SPECTRUM]: degree of the Chebyshev polynomial, `1..8`.
 * @property spectrumRegularization [DiffusionCacheMode.SPECTRUM]: ridge regularization of the polynomial's fit, finite and
 *   `> 0`.
 * @property spectrumWindow [DiffusionCacheMode.SPECTRUM]: after the warm-up the model runs every this many steps,
 *   `1..10000`; higher skips more steps.
 * @property spectrumWindowGrowth [DiffusionCacheMode.SPECTRUM]: how much [spectrumWindow] grows each time the model runs,
 *   in `[0, 1000]`.
 * @property spectrumWarmupSteps [DiffusionCacheMode.SPECTRUM]: the first steps, which always run the model, `0..10000`.
 * @throws IllegalArgumentException when a value is out of range.
 */
@Suppress("LongParameterList") // Independent settings, all with defaults and meant to be passed by name.
public class DiffusionCacheTuning @ExperimentalKggmlApi constructor(
    @property:ExperimentalKggmlApi
    public val errorDecay: Float = 1f,
    @property:ExperimentalKggmlApi
    public val relativeThreshold: Boolean = true,
    @property:ExperimentalKggmlApi
    public val resetErrorOnCompute: Boolean = true,
    @property:ExperimentalKggmlApi
    public val spectrumBlend: Float = 0.4f,
    @property:ExperimentalKggmlApi
    public val spectrumDegree: Int = 3,
    @property:ExperimentalKggmlApi
    public val spectrumRegularization: Float = 1f,
    @property:ExperimentalKggmlApi
    public val spectrumWindow: Int = 2,
    @property:ExperimentalKggmlApi
    public val spectrumWindowGrowth: Float = 0.5f,
    @property:ExperimentalKggmlApi
    public val spectrumWarmupSteps: Int = 4,
) {
    init {
        require(errorDecay in 0f..1f) { "errorDecay must be in [0, 1], was $errorDecay" }
        require(spectrumBlend in 0f..1f) { "spectrumBlend must be in [0, 1], was $spectrumBlend" }
        require(spectrumDegree in 1..MAX_DEGREE) { "spectrumDegree must be in 1..$MAX_DEGREE, was $spectrumDegree" }
        require(spectrumRegularization.isFinite() && spectrumRegularization > 0f) {
            "spectrumRegularization must be finite and > 0, was $spectrumRegularization"
        }
        val maxSteps = DiffusionGenerationParams.MAX_SAMPLE_STEPS
        require(spectrumWindow in 1..maxSteps) { "spectrumWindow must be in 1..$maxSteps, was $spectrumWindow" }
        require(spectrumWindowGrowth in 0f..MAX_WINDOW_GROWTH) {
            "spectrumWindowGrowth must be in [0, $MAX_WINDOW_GROWTH], was $spectrumWindowGrowth"
        }
        require(spectrumWarmupSteps in 0..maxSteps) { "spectrumWarmupSteps must be in 0..$maxSteps, was $spectrumWarmupSteps" }
    }

    /** Whether a [DiffusionCacheMode.UCACHE] setting differs from its default. */
    internal val changesUCache: Boolean get() = uCacheSettings() != DEFAULTS.uCacheSettings()

    /** Whether a [DiffusionCacheMode.SPECTRUM] setting differs from its default. */
    internal val changesSpectrum: Boolean get() = spectrumSettings() != DEFAULTS.spectrumSettings()

    /** Tunings are equal when all their settings are equal. */
    override fun equals(other: Any?): Boolean = other is DiffusionCacheTuning &&
        uCacheSettings() == other.uCacheSettings() && spectrumSettings() == other.spectrumSettings()

    /** Hash of the settings, consistent with [equals]. */
    override fun hashCode(): Int = uCacheSettings().hashCode() * 31 + spectrumSettings().hashCode()

    /** Every setting. */
    override fun toString(): String = "DiffusionCacheTuning(errorDecay=$errorDecay, relativeThreshold=$relativeThreshold, " +
        "resetErrorOnCompute=$resetErrorOnCompute, spectrumBlend=$spectrumBlend, spectrumDegree=$spectrumDegree, " +
        "spectrumRegularization=$spectrumRegularization, spectrumWindow=$spectrumWindow, " +
        "spectrumWindowGrowth=$spectrumWindowGrowth, spectrumWarmupSteps=$spectrumWarmupSteps)"

    private fun uCacheSettings(): List<Any> = listOf(errorDecay, relativeThreshold, resetErrorOnCompute)

    private fun spectrumSettings(): List<Any> = listOf(
        spectrumBlend,
        spectrumDegree,
        spectrumRegularization,
        spectrumWindow,
        spectrumWindowGrowth,
        spectrumWarmupSteps,
    )

    private companion object {
        const val MAX_DEGREE = 8
        const val MAX_WINDOW_GROWTH = 1000f
        val DEFAULTS = DiffusionCacheTuning()
    }
}
