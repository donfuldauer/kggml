package com.donfuldauer.kggml.benchmark

import com.donfuldauer.kggml.models.defaultModelFileSystem
import kotlinx.cinterop.BetaInteropApi
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import platform.Foundation.NSCachesDirectory
import platform.Foundation.NSDocumentDirectory
import platform.Foundation.NSSearchPathForDirectoriesInDomains
import platform.Foundation.NSString
import platform.Foundation.NSUTF8StringEncoding
import platform.Foundation.NSUserDomainMask
import platform.Foundation.create
import platform.Foundation.writeToFile

/**
 * Entry point of the iOS benchmark host app (`kggml-benchmark/iosApp`) for physical iPhones and Sauce Labs XCUITest
 * runs: runs a suite off the main thread and reports back on the main thread.
 *
 * The report is logged as `KGGML_BENCH` lines (Xcode console, device syslog) and written to
 * `Documents/benchmark-results/<runId>.json`, which the app's Files folder shows (`UIFileSharingEnabled`).
 */
// Foundation file APIs: NSString.create (BetaInteropApi) and NSString.writeToFile (ExperimentalForeignApi).
@OptIn(BetaInteropApi::class, ExperimentalForeignApi::class)
object IosBenchmarkHost {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)

    /**
     * Starts a benchmark run.
     *
     * @param suite `smoke`, `standard` or `full`.
     * @param models comma-separated model ids, or empty for the suite's models.
     * @param skipBackends comma-separated backends never measured, or empty.
     * @param onLine every log line, on the main thread.
     * @param onFinished on the main thread: the report's file path (`null` when none was written) and the error
     *   message (`null` on success; set too when a report was written but a model has no successful CPU reference).
     */
    fun start(
        suite: String,
        models: String,
        skipBackends: String,
        onLine: (String) -> Unit,
        onFinished: (String?, String?) -> Unit,
    ) {
        BenchmarkPlatform.listener = { line -> scope.launch(Dispatchers.Main) { onLine(line) } }
        scope.launch {
            val result = runCatching {
                val settings = BenchmarkSettings.fromArguments(
                    mapOf(
                        BenchmarkSettings.SUITE to suite,
                        BenchmarkSettings.MODELS to models,
                        BenchmarkSettings.SKIP_BACKENDS to skipBackends,
                    ),
                    cacheDirectory = "${directory(NSCachesDirectory)}/kggml-benchmark-cache",
                )
                val runId = Benchmark.newRunId()
                val emitted = Benchmark.runAndEmit(settings, runId)
                val dir = "${directory(NSDocumentDirectory)}/benchmark-results"
                defaultModelFileSystem().createDirectories(dir)
                val path = "$dir/$runId.json"
                val written = NSString.create(string = emitted.json)
                    .writeToFile(path, atomically = true, encoding = NSUTF8StringEncoding, error = null)
                check(written) { "could not write $path" }
                // The report is kept (and shown) either way; a run that could not verify a model fails.
                path to emitted.problem
            }
            withContext(Dispatchers.Main) {
                result.fold(
                    onSuccess = { (path, problem) -> onFinished(path, problem) },
                    onFailure = { onFinished(null, it.toString()) },
                )
            }
        }
    }

    private fun directory(kind: ULong): String =
        NSSearchPathForDirectoriesInDomains(kind, NSUserDomainMask, true).first() as String
}
