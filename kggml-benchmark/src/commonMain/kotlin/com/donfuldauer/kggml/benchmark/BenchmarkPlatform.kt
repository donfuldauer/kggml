package com.donfuldauer.kggml.benchmark

/** What the benchmark needs from the platform it runs on. */
expect object BenchmarkPlatform {
    /** Platform name: `android`, `ios`, `jvm`, `macos` (Kotlin/Native). */
    val name: String

    /**
     * Facts that identify the device for profile matching: manufacturer, model, SoC, OS version, ABI, RAM, whether it
     * is an emulator / simulator. Keys are stable report fields; unknown values are `null`.
     */
    fun deviceInfo(): Map<String, Any?>

    /** Current thermal state (OS thermal status, battery temperature where readable). */
    fun thermalState(): Map<String, Any?>

    /** Writes one line to the platform log (logcat, stdout / syslog). */
    fun log(line: String)

    /** Wall-clock time in milliseconds since the epoch. */
    fun currentTimeMillis(): Long
}
