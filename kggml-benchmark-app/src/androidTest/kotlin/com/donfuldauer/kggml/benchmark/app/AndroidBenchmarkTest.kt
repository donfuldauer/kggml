package com.donfuldauer.kggml.benchmark.app

import androidx.test.platform.app.InstrumentationRegistry
import com.donfuldauer.kggml.benchmark.Benchmark
import com.donfuldauer.kggml.benchmark.BenchmarkPlatform
import com.donfuldauer.kggml.benchmark.BenchmarkSettings
import java.io.File
import kotlin.test.Test
import kotlin.test.assertNull
import kotlinx.coroutines.runBlocking

/**
 * Runs the benchmark suite inside the host app on the connected device / emulator (locally with
 * `connectedDebugAndroidTest -Pkggml.bundleNative=true`, on Sauce Labs as an Espresso run). Instrumentation arguments
 * `kggml.benchmark.suite` and `kggml.benchmark.models` select what is measured. The report goes to logcat
 * (`KGGML_BENCH` tag) and to `files/benchmark-results/` of the app.
 */
class AndroidBenchmarkTest {
    @Test
    fun benchmark() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val context = instrumentation.targetContext
        BenchmarkPlatform.attach(context)
        val args = InstrumentationRegistry.getArguments()
        val settings = BenchmarkSettings.fromArguments(
            mapOf(
                BenchmarkSettings.SUITE to args.getString(BenchmarkSettings.SUITE),
                BenchmarkSettings.MODELS to args.getString(BenchmarkSettings.MODELS),
                BenchmarkSettings.SKIP_BACKENDS to args.getString(BenchmarkSettings.SKIP_BACKENDS),
            ),
            cacheDirectory = File(context.filesDir, "benchmark-cache").absolutePath,
        )
        val runId = Benchmark.newRunId()
        val emitted = runBlocking { Benchmark.runAndEmit(settings, runId) }
        File(context.filesDir, "benchmark-results").apply { mkdirs() }.resolve("$runId.json").writeText(emitted.json)
        // Every model needs a successful CPU run: without one nothing it measured could be checked.
        assertNull(emitted.problem, emitted.problem)
    }
}
