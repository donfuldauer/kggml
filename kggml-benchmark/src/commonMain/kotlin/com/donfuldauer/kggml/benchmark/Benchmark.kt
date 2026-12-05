package com.donfuldauer.kggml.benchmark

import kotlin.random.Random

/** Entry point shared by every platform's benchmark test. */
object Benchmark {
    /** A run id unique enough to tell concurrent device runs apart in one log. */
    fun newRunId(): String = "${BenchmarkPlatform.name}-${BenchmarkPlatform.currentTimeMillis()}-${Random.nextInt(
        RUN_SUFFIX_MIN,
        RUN_SUFFIX_MAX,
    )}"

    private const val RUN_SUFFIX_MIN = 100_000
    private const val RUN_SUFFIX_MAX = 1_000_000

    /**
     * Runs [settings], writes the report as [ResultEmitter] lines to the platform log and returns its JSON text.
     * After every model but the last a partial report is written too, as `<runId>~<n>`, so a run that is cut short
     * still leaves its finished models in the log (the collector keeps the most complete report of each run).
     */
    suspend fun runAndEmit(settings: BenchmarkSettings, runId: String = newRunId()): String {
        var partials = 0
        val json = BenchmarkRunner(settings).run(runId) { partial ->
            partials++
            ResultEmitter.lines("$runId~$partials", partial.encode()).forEach(BenchmarkPlatform::log)
        }.encode()
        ResultEmitter.lines(runId, json).forEach(BenchmarkPlatform::log)
        BenchmarkPlatform.log("${ResultEmitter.PROGRESS_PREFIX} run $runId: report emitted (${json.length} chars)")
        return json
    }
}
