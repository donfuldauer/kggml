package com.donfuldauer.kggml.runtime

import android.util.Log
import dalvik.system.BaseDexClassLoader

/**
 * Loads `libkggml_runtime_jni.so` from the APK's native library directory. Its `DT_NEEDED` dependencies
 * (`libkggml_runtime.so`, `libggml*.so`, `libc++_shared.so`) are packaged alongside it as jniLibs and are
 * resolved by the Android linker from the same directory.
 *
 * Then registers the ggml CPU backend: the APK carries every arm64 variant (`libggml-cpu-android_armv8.0_1.so` ...
 * `armv9.2_2`, one `libggml-cpu.so` on x86_64) and the native side loads the best one this CPU supports
 * (`kggml_runtime_load_cpu_backend`, reported as [RuntimeInfo.cpuBackendModule]). After it, the GPU backend add-ons
 * packaged in the app (see [BACKEND_MODULES]), before the runtime is initialized, so every engine sees their devices.
 * An add-on that is absent, or fails to load, leaves the runtime on the CPU.
 */
internal object AndroidNativeLibraryLoader {
    const val JNI_LIBRARY: String = "kggml_runtime_jni"

    /**
     * ggml backend modules shipped by the optional Android add-on artifacts, by library name (`lib<name>.so`):
     * `kggml-runtime-vulkan` packages `libggml-vulkan.so`, `kggml-runtime-opencl` packages `libggml-opencl.so` (which
     * loads only on devices whose vendor exposes `libOpenCL.so`).
     */
    val BACKEND_MODULES: List<String> = listOf("ggml-vulkan", "ggml-opencl")

    private const val TAG = "kggml"

    @Volatile
    private var loaded = false

    fun load() {
        if (loaded) return
        synchronized(this) {
            if (loaded) return
            System.loadLibrary(JNI_LIBRARY)
            // CPU first, so it is the registry's first device as with a linked-in CPU backend. A failure here is
            // reported again, as a typed exception, by the first kggml_runtime_init().
            val cpuStatus = KggmlRuntimeJni.nativeLoadCpuBackend()
            if (cpuStatus != 0) {
                Log.e(TAG, "no ggml CPU backend loaded (${KggmlRuntimeJni.nativeStatusName(cpuStatus)}: " +
                    "${KggmlRuntimeJni.nativeLastError()})")
            }
            registerBackendModules(
                modules = BACKEND_MODULES,
                findLibrary = ::findPackagedLibrary,
                loadBackend = KggmlRuntimeJni::nativeLoadBackend,
                onFailure = { path, status ->
                    Log.w(TAG, "GPU backend add-on $path not loaded (${KggmlRuntimeJni.nativeStatusName(status)}: " +
                        "${KggmlRuntimeJni.nativeLastError()}); using the CPU")
                },
            )
            loaded = true
        }
    }

    /** Full path of `lib<name>.so` packaged in this app (also inside an uncompressed APK), or `null`. */
    private fun findPackagedLibrary(name: String): String? =
        (AndroidNativeLibraryLoader::class.java.classLoader as? BaseDexClassLoader)?.findLibrary(name)
}

internal actual fun createPlatformRuntimeBridge(): NativeRuntimeBridge =
    JniRuntimeBridge(AndroidNativeLibraryLoader::load)
