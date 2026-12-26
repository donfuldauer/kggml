package com.donfuldauer.kggml.benchmarks

import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.JsonPrimitive
import org.junit.Assume.assumeTrue
import org.junit.Test

/**
 * Runs one benchmark scenario on the connected device / emulator (`scripts/ci/benchmark.py android`).
 *
 * Instrumentation arguments `kggml.bench.<option>` carry the same options as the JVM command line
 * ([BenchmarkOptions]); `kggml.bench.model`, `kggml.bench.draft`, `kggml.bench.audio` and `kggml.bench.out` are file
 * names under this test APK's `files/kggml-bench/` (the driver copies the inputs there with `run-as`). The report adds `peakRssRawMb`
 * (`VmHWM` of `/proc/self/status`) to its details. Without `kggml.bench.scenario` the test is skipped, so ordinary
 * device-test runs stay fast.
 */
class AndroidBenchmarkTest {
    @Test
    fun benchmark() {
        val arguments = InstrumentationRegistry.getArguments()
        val values = BenchmarkOptions.NAMES.mapNotNull { name ->
            arguments.getString("$ARGUMENT_PREFIX$name")?.let { name to it }
        }.toMap()
        assumeTrue("no $ARGUMENT_PREFIX${BenchmarkOptions.SCENARIO} argument: nothing to benchmark", BenchmarkOptions.SCENARIO in values)

        val options = BenchmarkOptions.from(values)
        val directory = File(InstrumentationRegistry.getInstrumentation().targetContext.filesDir, DIRECTORY)
        check(directory.isDirectory || directory.mkdirs()) { "cannot create $DIRECTORY" }
        val runner = BenchmarkRunner(
            options = options,
            readFile = { File(it).readBytes() },
            log = { println("KGGML_BENCH $it") },
            residentMb = { statusMb("VmRSS") },
        )
        val report = runBlocking { runner.run(BenchmarkScenario.from(options) { directory.resolve(it).path }) }
        val withRss = statusMb("VmHWM")?.let { rss ->
            report.copy(scenario = report.scenario.copy(details = report.scenario.details + ("peakRssRawMb" to JsonPrimitive(rss))))
        } ?: report
        val out = directory.resolve(options.out ?: "${options.scenarioId}.json")
        out.writeText(BenchmarkJson.encodeToString(BenchmarkReport.serializer(), withRss) + "\n")
        println("KGGML_BENCH report written: ${out.name} (${withRss.scenario.status.name.lowercase()})")
    }

    /**
     * A memory [field] of this process in MiB: `VmHWM` (peak resident set size) or `VmRSS` (the current one); `null`
     * where `/proc` does not show it.
     */
    private fun statusMb(field: String): Double? = File("/proc/self/status").takeIf(File::canRead)?.useLines { lines ->
        lines.firstOrNull { it.startsWith("$field:") }
            ?.removePrefix("$field:")?.trim()?.substringBefore(' ')?.toLongOrNull()
            ?.let { kib -> kib / KIB_PER_MIB }
    }

    private companion object {
        const val ARGUMENT_PREFIX = "kggml.bench."
        const val DIRECTORY = "kggml-bench"
        const val KIB_PER_MIB = 1024.0
    }
}
