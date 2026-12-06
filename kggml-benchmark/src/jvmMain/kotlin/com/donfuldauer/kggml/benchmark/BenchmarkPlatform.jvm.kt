package com.donfuldauer.kggml.benchmark

import java.io.File
import java.lang.management.ManagementFactory

/** JVM desktop: identity from system properties and `/proc/cpuinfo` (Linux); stdout logging. */
actual object BenchmarkPlatform {
    actual val name: String = "jvm"

    actual fun deviceInfo(): Map<String, Any?> = mapOf(
        "os" to System.getProperty("os.name"),
        "osVersion" to System.getProperty("os.version"),
        "arch" to System.getProperty("os.arch"),
        "cpuModel" to cpuModel(),
        "logicalCpus" to Runtime.getRuntime().availableProcessors(),
        "ramBytes" to totalMemoryBytes(),
        "javaVersion" to System.getProperty("java.version"),
        "isEmulator" to false,
    )

    actual fun thermalState(): Map<String, Any?> = mapOf("cpuLoad" to systemLoadAverage())

    actual fun log(line: String) {
        println(line)
        System.out.flush()
    }

    actual fun currentTimeMillis(): Long = System.currentTimeMillis()

    private fun cpuModel(): String? = runCatching {
        File("/proc/cpuinfo").takeIf(File::isFile)?.useLines { lines ->
            lines.firstOrNull { it.startsWith("model name") }?.substringAfter(':')?.trim()
        }
    }.getOrNull()

    private fun totalMemoryBytes(): Long? = runCatching {
        (ManagementFactory.getOperatingSystemMXBean() as? com.sun.management.OperatingSystemMXBean)?.totalMemorySize
    }.getOrNull()

    private fun systemLoadAverage(): Double = ManagementFactory.getOperatingSystemMXBean().systemLoadAverage
}
