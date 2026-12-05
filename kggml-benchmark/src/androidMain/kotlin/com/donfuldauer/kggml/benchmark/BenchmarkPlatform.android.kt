package com.donfuldauer.kggml.benchmark

import android.annotation.SuppressLint
import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import android.util.Log

/**
 * Android: identity from [Build] (SoC fields on API 31+), RAM and thermal state from system services once [attach] has
 * been called (the instrumentation test does), logging to logcat under the tag [LOG_TAG].
 */
// Only the application context is ever stored (see attach): it lives as long as the process, so nothing leaks.
@SuppressLint("StaticFieldLeak")
actual object BenchmarkPlatform {
    /** Logcat tag of every benchmark line (`adb logcat -s KGGML_BENCH`). */
    const val LOG_TAG: String = "KGGML_BENCH"

    /** BatteryManager.EXTRA_TEMPERATURE is in tenths of a degree Celsius. */
    private const val TENTHS_PER_DEGREE = 10.0

    /** The application context for RAM, battery and thermal queries; `null` leaves those fields `null`. */
    @SuppressLint("StaticFieldLeak") // Application context only (attach): process lifetime, nothing to leak.
    @Volatile
    private var context: Context? = null

    /** Lets RAM, battery and thermal queries use [context]'s application context. */
    fun attach(context: Context) {
        this.context = context.applicationContext
    }

    actual val name: String = "android"

    actual fun deviceInfo(): Map<String, Any?> = mapOf(
        "manufacturer" to Build.MANUFACTURER,
        "brand" to Build.BRAND,
        "model" to Build.MODEL,
        "device" to Build.DEVICE,
        "product" to Build.PRODUCT,
        "hardware" to Build.HARDWARE,
        "board" to Build.BOARD,
        "socManufacturer" to if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MANUFACTURER else null,
        "socModel" to if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MODEL else null,
        "sdkInt" to Build.VERSION.SDK_INT,
        "osVersion" to Build.VERSION.RELEASE,
        "abi" to Build.SUPPORTED_ABIS.firstOrNull(),
        "fingerprint" to Build.FINGERPRINT,
        "ramBytes" to totalMemoryBytes(),
        "isEmulator" to isEmulator(),
    )

    actual fun thermalState(): Map<String, Any?> {
        val ctx = context ?: return emptyMap()
        val battery = ctx.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val power = ctx.getSystemService(Context.POWER_SERVICE) as? PowerManager
        return mapOf(
            "thermalStatus" to if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) power?.currentThermalStatus else null,
            "batteryTempC" to battery?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)
                ?.takeIf { it != Int.MIN_VALUE }?.let { it / TENTHS_PER_DEGREE },
            "charging" to battery?.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0)?.let { it != 0 },
        )
    }

    actual fun log(line: String) {
        val _ = Log.i(LOG_TAG, line) // Log.i returns the bytes written; nothing to check for a log line.
    }

    actual fun currentTimeMillis(): Long = System.currentTimeMillis()

    private fun totalMemoryBytes(): Long? {
        val am = context?.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager ?: return null
        return ActivityManager.MemoryInfo().also(am::getMemoryInfo).totalMem
    }

    private fun isEmulator(): Boolean =
        Build.HARDWARE in setOf("ranchu", "goldfish") || Build.FINGERPRINT.startsWith("generic") ||
            Build.PRODUCT.contains("sdk_gphone") || Build.MODEL.contains("Emulator")
}
