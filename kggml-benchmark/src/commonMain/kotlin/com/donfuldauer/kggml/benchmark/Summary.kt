package com.donfuldauer.kggml.benchmark

/**
 * Summary statistics of repeated measurements (medians and quartiles: robust against one slow run caused by a
 * background task or a thermal step), with the raw [samples] in the order they were measured, so a report keeps the
 * evidence behind every number derived from it.
 *
 * @property n the number of measurements.
 * @property median the median.
 * @property p25 the lower quartile.
 * @property p75 the upper quartile.
 * @property min the smallest measurement.
 * @property max the largest measurement.
 * @property samples every measurement, in measurement order.
 */
data class Summary(
    val n: Int,
    val median: Double,
    val p25: Double,
    val p75: Double,
    val min: Double,
    val max: Double,
    val samples: List<Double> = emptyList(),
) {
    /** The report form. */
    fun toJson(): Json = Json.obj(
        "n" to n,
        "median" to median,
        "p25" to p25,
        "p75" to p75,
        "min" to min,
        "max" to max,
        "samples" to samples,
    )

    companion object {
        private const val MEDIAN = 0.5
        private const val LOWER_QUARTILE = 0.25
        private const val UPPER_QUARTILE = 0.75

        /** Summary of [values]; `null` when empty. */
        fun of(values: List<Double>): Summary? {
            if (values.isEmpty()) return null
            val sorted = values.sorted()
            return Summary(
                n = sorted.size,
                median = quantile(sorted, MEDIAN),
                p25 = quantile(sorted, LOWER_QUARTILE),
                p75 = quantile(sorted, UPPER_QUARTILE),
                min = sorted.first(),
                max = sorted.last(),
                samples = values,
            )
        }

        /** Linear-interpolated quantile [q] of ascending [sorted]. */
        internal fun quantile(sorted: List<Double>, q: Double): Double {
            if (sorted.size == 1) return sorted[0]
            val position = q * (sorted.size - 1)
            val lower = position.toInt()
            val upper = (lower + 1).coerceAtMost(sorted.size - 1)
            return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower)
        }
    }
}
