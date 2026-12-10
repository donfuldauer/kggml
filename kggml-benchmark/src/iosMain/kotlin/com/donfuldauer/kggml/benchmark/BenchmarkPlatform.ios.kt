package com.donfuldauer.kggml.benchmark

import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.alloc
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.ptr
import kotlinx.cinterop.toKString
import platform.Foundation.NSDate
import platform.Foundation.NSLog
import platform.Foundation.NSProcessInfo
import platform.Foundation.lowPowerModeEnabled
import platform.Foundation.thermalState
import platform.Foundation.timeIntervalSince1970
import platform.Metal.MTLCreateSystemDefaultDevice
import platform.UIKit.UIDevice
import platform.posix.uname
import platform.posix.utsname

/**
 * iOS: identity from `uname` (`iPhone16,1`; the simulator reports its host, so `SIMULATOR_MODEL_IDENTIFIER` is used
 * there), RAM and thermal state from [NSProcessInfo], logging through `NSLog` (the device syslog that Sauce Labs and
 * Xcode capture) and stdout (Gradle's simulator test output).
 */
actual object BenchmarkPlatform {
    private const val MILLIS_PER_SECOND = 1000.0

    actual val name: String = "ios"

    @OptIn(ExperimentalForeignApi::class)
    actual fun deviceInfo(): Map<String, Any?> {
        val env = NSProcessInfo.processInfo.environment
        val simulatorModel = env["SIMULATOR_MODEL_IDENTIFIER"] as? String
        val machine = memScoped {
            val info = alloc<utsname>()
            if (uname(info.ptr) == 0) info.machine.toKString() else null
        }
        return mapOf(
            "manufacturer" to "Apple",
            "model" to (simulatorModel ?: machine),
            "machine" to machine,
            "systemName" to UIDevice.currentDevice.systemName,
            "osVersion" to UIDevice.currentDevice.systemVersion,
            "logicalCpus" to NSProcessInfo.processInfo.processorCount.toInt(),
            "ramBytes" to NSProcessInfo.processInfo.physicalMemory.toLong(),
            "isEmulator" to (simulatorModel != null),
            // The GPU Metal runs on (e.g. "Apple A15 GPU"); `machine` already names the chip and its core split.
            "gpuName" to MTLCreateSystemDefaultDevice()?.name,
        )
    }

    actual fun thermalState(): Map<String, Any?> = mapOf(
        // NSProcessInfoThermalState: 0 nominal, 1 fair, 2 serious, 3 critical.
        "thermalState" to NSProcessInfo.processInfo.thermalState.value.toInt(),
        "lowPowerMode" to NSProcessInfo.processInfo.lowPowerModeEnabled,
    )

    /** Receives every log line too (the iOS host app shows them); called on the benchmark's thread. */
    var listener: ((String) -> Unit)? = null

    actual fun log(line: String) {
        println(line)
        listener?.invoke(line)
        // The line is the format string (with `%` escaped): a Kotlin String passed as NSLog's variadic `%@` argument
        // crashed the simulator test binary with SIGSEGV.
        NSLog(line.replace("%", "%%"))
    }

    actual fun currentTimeMillis(): Long = (NSDate().timeIntervalSince1970 * MILLIS_PER_SECOND).toLong()
}
