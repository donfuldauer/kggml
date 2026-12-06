package com.donfuldauer.kggml.benchmarks

import kotlin.math.sqrt
import kotlinx.serialization.Serializable

/**
 * The statistics of one metric over the measured repetitions.
 *
 * @property median middle sample (mean of the two middle ones for an even count).
 * @property min smallest sample.
 * @property max largest sample.
 * @property cv coefficient of variation: population standard deviation / mean (`0` when the mean is `0`).
 * @property samples every sample, in measurement order.
 */
@Serializable
internal data class MetricSummary(
    val median: Double,
    val min: Double,
    val max: Double,
    val cv: Double,
    val samples: List<Double>,
) {
    internal companion object {
        /** Summarizes [samples], which must not be empty. */
        fun of(samples: List<Double>): MetricSummary {
            require(samples.isNotEmpty()) { "a metric needs at least one sample" }
            val sorted = samples.sorted()
            val middle = sorted.size / 2
            val median = if (sorted.size % 2 == 1) sorted[middle] else (sorted[middle - 1] + sorted[middle]) / 2
            val mean = samples.average()
            val variance = samples.sumOf { (it - mean) * (it - mean) } / samples.size
            val cv = if (mean == 0.0) 0.0 else sqrt(variance) / mean
            return MetricSummary(median = median, min = sorted.first(), max = sorted.last(), cv = cv, samples = samples)
        }
    }
}
