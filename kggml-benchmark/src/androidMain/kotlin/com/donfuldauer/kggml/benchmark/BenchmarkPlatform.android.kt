package com.donfuldauer.kggml.benchmark

import android.annotation.SuppressLint
import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLDisplay
import android.opengl.GLES20
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import android.util.Log
import java.io.File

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
        "buildId" to Build.ID,
        "securityPatch" to Build.VERSION.SECURITY_PATCH,
        "kernel" to System.getProperty("os.version"),
        "ramBytes" to totalMemoryBytes(),
        "isEmulator" to isEmulator(),
        // Per-core maximum frequencies show the big.LITTLE clusters (why the thread count matters so much).
        "cpuMaxFreqKHz" to cpuMaxFrequenciesKHz(),
    ) + gpuInfo()

    actual fun thermalState(): Map<String, Any?> {
        val ctx = context ?: return emptyMap()
        val battery = ctx.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val power = ctx.getSystemService(Context.POWER_SERVICE) as? PowerManager
        return mapOf(
            "thermalStatus" to if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) power?.currentThermalStatus else null,
            "batteryTempC" to battery?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)
                ?.takeIf { it != Int.MIN_VALUE }?.let { it / TENTHS_PER_DEGREE },
            "charging" to battery?.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0)?.let { it != 0 },
            "powerSaveMode" to power?.isPowerSaveMode,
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

    /** `cpuinfo_max_freq` of every core, in core order; empty where sysfs does not expose it. */
    private fun cpuMaxFrequenciesKHz(): List<Long> = (0 until Runtime.getRuntime().availableProcessors()).mapNotNull { cpu ->
        runCatching {
            File("/sys/devices/system/cpu/cpu$cpu/cpufreq/cpuinfo_max_freq").readText().trim().toLong()
        }.getOrNull()
    }

    /**
     * The GPU's OpenGL ES vendor, renderer (e.g. `Adreno (TM) 730`) and version, read through a throwaway 1x1 pbuffer
     * context: the GPU the Vulkan and OpenCL backends run on. Empty when no context can be made.
     */
    private fun gpuInfo(): Map<String, Any?> {
        val display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
        val ready = display != EGL14.EGL_NO_DISPLAY && EGL14.eglInitialize(display, IntArray(2), 0, IntArray(2), 1)
        if (!ready) return emptyMap()
        return try {
            chooseConfig(display)?.let { glStrings(display, it) }.orEmpty()
        } finally {
            val _ = EGL14.eglTerminate(display) // only says whether EGL accepted the call: nothing to act on
        }
    }

    private fun chooseConfig(display: EGLDisplay): EGLConfig? {
        val configs = arrayOfNulls<EGLConfig>(1)
        val count = IntArray(1)
        val attributes = intArrayOf(
            EGL14.EGL_RENDERABLE_TYPE,
            EGL14.EGL_OPENGL_ES2_BIT,
            EGL14.EGL_SURFACE_TYPE,
            EGL14.EGL_PBUFFER_BIT,
            EGL14.EGL_NONE,
        )
        val found = EGL14.eglChooseConfig(display, attributes, 0, configs, 0, 1, count, 0) && count[0] > 0
        return if (found) configs[0] else null
    }

    private fun glStrings(display: EGLDisplay, config: EGLConfig): Map<String, Any?>? {
        val context = EGL14.eglCreateContext(
            display,
            config,
            EGL14.EGL_NO_CONTEXT,
            intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 2, EGL14.EGL_NONE),
            0,
        )
        val surface = EGL14.eglCreatePbufferSurface(
            display,
            config,
            intArrayOf(EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE),
            0,
        )
        return try {
            if (EGL14.eglMakeCurrent(display, surface, surface, context)) {
                mapOf(
                    "gpuVendor" to GLES20.glGetString(GLES20.GL_VENDOR),
                    "gpuRenderer" to GLES20.glGetString(GLES20.GL_RENDERER),
                    "gpuGlVersion" to GLES20.glGetString(GLES20.GL_VERSION),
                )
            } else {
                null
            }
        } finally {
            // Release in reverse order; the results only say whether EGL accepted the call, nothing to act on.
            val _ = EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
            val _ = EGL14.eglDestroySurface(display, surface)
            val _ = EGL14.eglDestroyContext(display, context)
        }
    }

    private fun isEmulator(): Boolean =
        Build.HARDWARE in setOf("ranchu", "goldfish") || Build.FINGERPRINT.startsWith("generic") ||
            Build.PRODUCT.contains("sdk_gphone") || Build.MODEL.contains("Emulator")
}
