package com.donfuldauer.kggml.benchmark

import kotlin.test.Test
import kotlin.test.assertNull
import kotlinx.coroutines.runBlocking
import platform.Foundation.NSCachesDirectory
import platform.Foundation.NSProcessInfo
import platform.Foundation.NSSearchPathForDirectoriesInDomains
import platform.Foundation.NSUserDomainMask

/**
 * Runs the benchmark suite in the iOS simulator when `KGGML_BENCHMARK=true` (Gradle passes it from
 * `-Pkggml.benchmark=true`); otherwise it does nothing.
 */
class IosBenchmarkTest {
    @Test
    fun benchmark() {
        val env = NSProcessInfo.processInfo.environment
        if (env["KGGML_BENCHMARK"] != "true") {
            println("${ResultEmitter.PROGRESS_PREFIX} skipped: run with -Pkggml.benchmark=true")
            return
        }
        val caches = NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, true).first() as String
        val settings = BenchmarkSettings.fromArguments(
            mapOf(
                BenchmarkSettings.SUITE to env["KGGML_BENCHMARK_SUITE"] as? String,
                BenchmarkSettings.MODELS to env["KGGML_BENCHMARK_MODELS"] as? String,
                BenchmarkSettings.SKIP_BACKENDS to env["KGGML_BENCHMARK_SKIP_BACKENDS"] as? String,
            ),
            // The host's cache (filled and SHA-256-verified by the macOS JVM run) when given: the simulator on GitHub's
            // runners rejects huggingface.co's certificate, and a verified file is reused without any request.
            cacheDirectory = (env["KGGML_BENCHMARK_CACHE_DIR"] as? String)?.takeIf { it.isNotEmpty() }
                ?: "$caches/kggml-benchmark-cache",
        )
        val emitted = runBlocking { Benchmark.runAndEmit(settings) }
        // Every model needs a successful CPU run: without one nothing it measured could be checked.
        assertNull(emitted.problem, emitted.problem)
    }
}
