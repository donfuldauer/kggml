package com.donfuldauer.kggml.benchmarks

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.diffusion.DiffusionCache
import com.donfuldauer.kggml.diffusion.DiffusionEngine
import com.donfuldauer.kggml.diffusion.DiffusionEvent
import com.donfuldauer.kggml.diffusion.DiffusionGenerationParams
import com.donfuldauer.kggml.diffusion.DiffusionSampler
import kotlin.math.log10
import kotlin.time.DurationUnit
import kotlin.time.TimeSource
import kotlinx.coroutines.flow.last
import kotlinx.serialization.json.JsonPrimitive

/** The samples and details of [measureStepCaches]. */
internal class StepCacheMeasurement(val metrics: Map<String, List<Double>>, val details: Map<String, JsonPrimitive>)

/**
 * The [BenchmarkScenario.DiffusionStepCache] workload (#423): each repetition makes the image without a step cache, then once
 * with every mode the model supports at its default settings.
 */
@OptIn(ExperimentalKggmlApi::class) // DiffusionCache
internal suspend fun measureStepCaches(
    engine: DiffusionEngine,
    warmup: Int,
    repetitions: Int,
    timeSource: TimeSource,
): StepCacheMeasurement {
    val params = DiffusionGenerationParams(
        prompt = BenchmarkScenario.DiffusionGenerate.PROMPT,
        width = BenchmarkScenario.DiffusionStepCache.SIZE,
        height = BenchmarkScenario.DiffusionStepCache.SIZE,
        sampleSteps = BenchmarkScenario.DiffusionStepCache.SAMPLE_STEPS,
        cfgScale = BenchmarkScenario.DiffusionStepCache.CFG_SCALE,
        sampler = DiffusionSampler.EULER,
        seed = BenchmarkScenario.DiffusionGenerate.SEED,
    )
    suspend fun run(cache: DiffusionCache?): Pair<Double, DiffusionEvent.Completed> {
        val mark = timeSource.markNow()
        val last = engine.generate(params.copy(cache = cache)).last()
        val elapsed = mark.elapsedNow().toDouble(DurationUnit.MILLISECONDS)
        if (last is DiffusionEvent.Error) throw last.exception
        return elapsed to last as DiffusionEvent.Completed
    }
    val metrics = linkedMapOf<String, MutableList<Double>>()
    fun sample(metric: String, value: Double) {
        metrics.getOrPut(metric) { mutableListOf() } += value
    }
    val details = linkedMapOf<String, JsonPrimitive>(
        "width" to JsonPrimitive(params.width),
        "height" to JsonPrimitive(params.height),
        "sampleSteps" to JsonPrimitive(params.sampleSteps),
    )
    repeat(warmup) { val _ = run(null) }
    repeat(repetitions) {
        val (uncachedMs, uncached) = run(null)
        sample("uncachedMs", uncachedMs)
        for (mode in engine.modelInfo.supportedCacheModes) {
            val name = mode.name.lowercase()
            val (ms, cached) = run(DiffusionCache(mode))
            sample("${name}Ms", ms)
            sample("${name}Speedup", uncachedMs / ms)
            // The same in every repetition: the seed is fixed.
            details["${name}CachedSteps"] = JsonPrimitive(cached.cachedSteps)
            details["${name}PsnrDb"] = JsonPrimitive(psnr(uncached.image.pixels, cached.image.pixels))
        }
    }
    return StepCacheMeasurement(metrics, details)
}

/**
 * Peak signal-to-noise ratio of two 8-bit images of one size in dB (higher = more alike), [MAX_PSNR_DB] at most: the report
 * holds no infinity for equal images.
 */
internal fun psnr(a: ByteArray, b: ByteArray): Double {
    require(a.size == b.size && a.isNotEmpty()) { "images of ${a.size} and ${b.size} bytes" }
    val squares = a.indices.sumOf { i ->
        val difference = (a[i].toInt() and BYTE_MAX) - (b[i].toInt() and BYTE_MAX)
        (difference * difference).toDouble()
    }
    return if (squares == 0.0) MAX_PSNR_DB else minOf(MAX_PSNR_DB, DB_PER_DECADE * log10(MAX_SQUARE * a.size / squares))
}

private const val BYTE_MAX = 0xFF
private const val MAX_SQUARE = 65025.0 // of two bytes' difference
private const val DB_PER_DECADE = 10.0
private const val MAX_PSNR_DB = 100.0
