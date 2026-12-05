package com.donfuldauer.kggml.benchmark

import java.io.File
import kotlin.test.Test
import kotlin.test.assertTrue
import kotlinx.coroutines.runBlocking

/**
 * Runs the benchmark suite on this desktop when `-Pkggml.benchmark=true` (see the module's build script); otherwise it
 * does nothing. The report is printed as `KGGML_BENCH` lines and also written to `build/benchmark-results/`.
 */
class JvmBenchmarkTest {
    @Test
    fun benchmark() {
        if (System.getProperty("kggml.benchmark") != "true") {
            println("${ResultEmitter.PROGRESS_PREFIX} skipped: run with -Pkggml.benchmark=true")
            return
        }
        val cacheDir = System.getProperty("kggml.benchmark.cacheDir") ?: File("build/benchmark-cache").absolutePath
        val settings = BenchmarkSettings.fromArguments(
            mapOf(
                BenchmarkSettings.SUITE to System.getProperty(BenchmarkSettings.SUITE),
                BenchmarkSettings.MODELS to System.getProperty(BenchmarkSettings.MODELS),
                BenchmarkSettings.SKIP_BACKENDS to System.getProperty(BenchmarkSettings.SKIP_BACKENDS),
            ),
            cacheDirectory = cacheDir,
        )
        val runId = Benchmark.newRunId()
        val json = runBlocking { Benchmark.runAndEmit(settings, runId) }
        val out = File(cacheDir).resolveSibling("benchmark-results").apply { mkdirs() }.resolve("$runId.json")
        out.writeText(json)
        println("${ResultEmitter.PROGRESS_PREFIX} report written to $out")
        assertTrue(json.contains("\"status\":\"measured\""), "no model was measured (see the KGGML_BENCH_PROGRESS lines)")
    }
}
