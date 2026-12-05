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
     * Runs [settings], writes the report as [ResultEmitter] lines to the platform log and returns it.
     * After every model but the last a partial report is written too, as `<runId>~<n>`, so a run that is cut short
     * still leaves its finished models in the log (the collector keeps the most complete report of each run).
     */
    suspend fun runAndEmit(settings: BenchmarkSettings, runId: String = newRunId()): EmittedReport {
        var partials = 0
        val report = BenchmarkRunner(settings).run(runId) { partial ->
            partials++
            ResultEmitter.lines("$runId~$partials", partial.encode()).forEach(BenchmarkPlatform::log)
        }
        val json = report.encode()
        ResultEmitter.lines(runId, json).forEach(BenchmarkPlatform::log)
        BenchmarkPlatform.log("${ResultEmitter.PROGRESS_PREFIX} run $runId: report emitted (${json.length} chars)")
        return EmittedReport(json, modelsWithoutCpuReference(report))
    }

    /**
     * The ids of the models in [report] that have no successful CPU reference run: every other result of such a model
     * is unverified, so a run that has any did not do its job (the report is still kept).
     */
    fun modelsWithoutCpuReference(report: Json.Obj): List<String> = report.list("results").mapNotNull { result ->
        val hasReference = result.string("status") == "measured" &&
            result.list("runs").any { run -> (run.field("correctness") as? Json.Obj)?.field("isReference") == Json.Bool(true) }
        if (hasReference) null else (result.field("model") as? Json.Obj)?.string("id") ?: "?"
    }

    private fun Json.Obj.field(name: String): Json? = fields.firstOrNull { it.first == name }?.second

    private fun Json.Obj.string(name: String): String? = (field(name) as? Json.Str)?.value

    private fun Json.Obj.list(name: String): List<Json.Obj> =
        (field(name) as? Json.Arr)?.items.orEmpty().filterIsInstance<Json.Obj>()
}

/**
 * A finished run; it is successful when [modelsWithoutCpuReference] is empty.
 *
 * @property json the report as emitted.
 * @property modelsWithoutCpuReference the models it could not verify (see [Benchmark.modelsWithoutCpuReference]).
 */
data class EmittedReport(val json: String, val modelsWithoutCpuReference: List<String>) {
    /** The failure message for a run that left [modelsWithoutCpuReference], or `null`. */
    val problem: String?
        get() = modelsWithoutCpuReference.takeIf { it.isNotEmpty() }?.let {
            "no successful CPU reference for ${it.joinToString()} (see the KGGML_BENCH_PROGRESS lines)"
        }
}
