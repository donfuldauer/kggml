package com.donfuldauer.kggml.benchmark

import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.alloc
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.ptr
import kotlinx.cinterop.toKString
import platform.Foundation.NSDate
import platform.Foundation.NSProcessInfo
import platform.Foundation.thermalState
import platform.Foundation.timeIntervalSince1970
import platform.Metal.MTLCreateSystemDefaultDevice
import platform.posix.uname
import platform.posix.utsname

/**
 * Kotlin/Native macOS (`macosArm64`, issue #93): identity from `uname` and [NSProcessInfo], logging to stdout (Gradle's
 * host test output). Only the target's compilation needs it: no macOS benchmark host app or report exists yet.
 */
actual object BenchmarkPlatform {
    private const val MILLIS_PER_SECOND = 1000.0

    actual val name: String = "macos"

    @OptIn(ExperimentalForeignApi::class)
    actual fun deviceInfo(): Map<String, Any?> {
        val machine = memScoped {
            val info = alloc<utsname>()
            if (uname(info.ptr) == 0) info.machine.toKString() else null
        }
        return mapOf(
            "manufacturer" to "Apple",
            "model" to machine,
            "machine" to machine,
            "systemName" to "macOS",
            "osVersion" to NSProcessInfo.processInfo.operatingSystemVersionString,
            "logicalCpus" to NSProcessInfo.processInfo.processorCount.toInt(),
            "ramBytes" to NSProcessInfo.processInfo.physicalMemory.toLong(),
            "isEmulator" to false,
            "gpuName" to MTLCreateSystemDefaultDevice()?.name,
        )
    }

    actual fun thermalState(): Map<String, Any?> = mapOf(
        // NSProcessInfoThermalState: 0 nominal, 1 fair, 2 serious, 3 critical.
        "thermalState" to NSProcessInfo.processInfo.thermalState.value.toInt(),
        "lowPowerMode" to null,
    )

    actual fun log(line: String) {
        println(line)
    }

    actual fun currentTimeMillis(): Long = (NSDate().timeIntervalSince1970 * MILLIS_PER_SECOND).toLong()
}
