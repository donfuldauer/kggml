package com.donfuldauer.kggml.benchmarks

import java.io.File
import kotlin.system.exitProcess
import kotlinx.coroutines.runBlocking

/** Exit code for invalid command-line arguments (nothing was run). */
private const val EXIT_BAD_ARGUMENTS = 2

/** This process's resident set size (`VmRSS`, kB) in MiB, `null` without `/proc` (macOS, Windows). */
private fun residentMb(): Double? = File("/proc/self/status").takeIf(File::canRead)?.useLines { lines ->
    lines.firstOrNull { it.startsWith("VmRSS:") }?.removePrefix("VmRSS:")?.trim()?.substringBefore(' ')?.toLongOrNull()
        ?.let { kib -> kib / KIB_PER_MIB }
}

private const val KIB_PER_MIB = 1024.0

/**
 * Runs one benchmark scenario and writes its JSON report to `--out` (class `BenchmarkMainKt`). Started by
 * `scripts/ci/benchmark.py`, one process per scenario, with the host native builds passed as `-Dkggml.native.path`
 * and `-Dkggml.<engine>.native.path`, which the engines read themselves.
 *
 * Exit code 0 once the report is written, whatever the scenario's status (`ok`, `invalid`, `failed`); 2 for invalid
 * arguments. Progress goes to stderr.
 */
fun main(args: Array<String>) {
    val options = try {
        BenchmarkOptions.from(BenchmarkOptions.parseCommandLine(args)).also {
            requireNotNull(it.out) { "--${BenchmarkOptions.OUT} is required" }
        }
    } catch (e: IllegalArgumentException) {
        System.err.println("error: ${e.message}")
        System.err.println(BenchmarkOptions.USAGE)
        exitProcess(EXIT_BAD_ARGUMENTS)
    }
    val runner = BenchmarkRunner(
        options = options,
        readFile = { File(it).readBytes() },
        log = { System.err.println("[benchmark] $it") },
        residentMb = ::residentMb,
    )
    val report = runBlocking { runner.run(BenchmarkScenario.from(options)) }
    val out = File(requireNotNull(options.out))
    out.absoluteFile.parentFile?.mkdirs()
    out.writeText(BenchmarkJson.encodeToString(BenchmarkReport.serializer(), report) + "\n")
    System.err.println("[benchmark] report written: ${out.name} (${report.scenario.status.name.lowercase()})")
    // Engine dispatchers are closed with the engines; exit explicitly so no stray non-daemon thread can hold the JVM.
    exitProcess(0)
}
