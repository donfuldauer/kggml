package com.donfuldauer.kggml.runtime

import android.system.ErrnoException
import android.system.Os
import android.util.Log
import dalvik.system.BaseDexClassLoader

/**
 * Loads `libkggml_runtime_jni.so` from the APK's native library directory. Its `DT_NEEDED` dependencies
 * (`libkggml_runtime.so`, `libggml*.so`, `libc++_shared.so`) are packaged alongside it as jniLibs and are
 * resolved by the Android linker from the same directory.
 *
 * Then registers the ggml CPU backend: the app packages one `libggml-cpu-android_<variant>.so` per CPU feature level
 * (ARMv8.0 up to ARMv9.2 with SME on arm64-v8a, one module on x86_64) and the runtime loads the best one this CPU
 * supports (`kggml_runtime_load_cpu_backend`, logged and reported by [RuntimeInfo.cpuBackendVariant]). Then the GPU
 * backend add-ons packaged in the app (see [BACKEND_MODULES]), before the runtime is initialized, so every engine sees
 * their devices. An add-on that is absent, or fails to load, leaves the runtime on the CPU.
 *
 * Before the add-ons load, `GGML_OPENCL_KERNEL_CACHE_DIR` is pointed at `<app cache dir>/kggml-opencl` (unless the app
 * set it already), so ggml's OpenCL backend reuses its compiled kernels across launches instead of compiling them
 * again on every first model load (its default location, `<temp dir>/llama.cpp/cl-cache`, does not exist in an app).
 */
internal object AndroidNativeLibraryLoader {
    const val JNI_LIBRARY: String = "kggml_runtime_jni"

    /**
     * ggml backend modules shipped by the optional Android add-on artifacts, by library name (`lib<name>.so`):
     * `kggml-runtime-vulkan` packages `libggml-vulkan.so`, `kggml-runtime-opencl` packages `libggml-opencl.so` (which
     * loads only on devices whose vendor exposes `libOpenCL.so`).
     */
    val BACKEND_MODULES: List<String> = listOf("ggml-vulkan", "ggml-opencl")

    /** Environment variable ggml's OpenCL backend reads for its compiled-kernel cache directory. */
    const val OPENCL_KERNEL_CACHE_ENV: String = "GGML_OPENCL_KERNEL_CACHE_DIR"

    /** Subdirectory of the app's cache directory that holds the OpenCL kernel cache. */
    const val OPENCL_KERNEL_CACHE_SUBDIR: String = "kggml-opencl"

    private const val TAG = "kggml"

    @Volatile
    private var loaded = false

    fun load() {
        if (loaded) return
        synchronized(this) {
            if (loaded) return
            System.loadLibrary(JNI_LIBRARY)
            val cpuStatus = KggmlRuntimeJni.nativeLoadCpuBackend()
            if (cpuStatus != RuntimeStatus.OK) {
                // kggml_runtime_init retries and reports the failure to the caller as a typed exception.
                Log.w(
                    TAG,
                    "ggml CPU backend not loaded (${KggmlRuntimeJni.nativeStatusName(cpuStatus)}: " +
                        "${KggmlRuntimeJni.nativeLastError()})",
                )
            }
            configureOpenClKernelCache()
            // A module that fails to load is reported through onFailure; the registered paths are not needed here.
            val _ = registerBackendModules(
                modules = BACKEND_MODULES,
                findLibrary = ::findPackagedLibrary,
                loadBackend = KggmlRuntimeJni::nativeLoadBackend,
                onFailure = { path, status ->
                    Log.w(
                        TAG,
                        "GPU backend add-on $path not loaded (${KggmlRuntimeJni.nativeStatusName(status)}: " +
                            "${KggmlRuntimeJni.nativeLastError()}); using the CPU",
                    )
                },
            )
            loaded = true
        }
    }

    /**
     * Sets [OPENCL_KERNEL_CACHE_ENV] for ggml's OpenCL backend. Android points `java.io.tmpdir` at the app's
     * `Context.getCacheDir()` when it starts the app process, so no `Context` is needed here.
     */
    private fun configureOpenClKernelCache() {
        try {
            val _ = configureOpenClKernelCache(
                getenv = Os::getenv,
                setenv = { name, value -> Os.setenv(name, value, true) },
                appCacheDir = System.getProperty("java.io.tmpdir"),
            )
        } catch (e: ErrnoException) {
            Log.w(TAG, "could not set $OPENCL_KERNEL_CACHE_ENV; OpenCL kernels are compiled on every launch", e)
        }
    }

    /**
     * Writes [openClKernelCacheDir] to [OPENCL_KERNEL_CACHE_ENV] through [setenv] when it is not `null`, replacing an
     * unset or empty value (an empty value would otherwise survive a non-overwriting `setenv(3)`). Returns the
     * directory written, or `null` when the environment was left alone.
     */
    fun configureOpenClKernelCache(
        getenv: (String) -> String?,
        setenv: (String, String) -> Unit,
        appCacheDir: String?,
    ): String? {
        val dir = openClKernelCacheDir(getenv(OPENCL_KERNEL_CACHE_ENV), appCacheDir) ?: return null
        setenv(OPENCL_KERNEL_CACHE_ENV, dir)
        return dir
    }

    /**
     * The OpenCL kernel cache directory to set: `<appCacheDir>/kggml-opencl`, or `null` when the app already set
     * [OPENCL_KERNEL_CACHE_ENV] itself (a directory, or `off` to disable the cache) or no cache directory is known.
     */
    fun openClKernelCacheDir(currentValue: String?, appCacheDir: String?): String? = when {
        !currentValue.isNullOrEmpty() -> null
        appCacheDir.isNullOrEmpty() -> null
        else -> appCacheDir.trimEnd('/') + "/" + OPENCL_KERNEL_CACHE_SUBDIR
    }

    /** Full path of `lib<name>.so` packaged in this app (also inside an uncompressed APK), or `null`. */
    private fun findPackagedLibrary(name: String): String? =
        (AndroidNativeLibraryLoader::class.java.classLoader as? BaseDexClassLoader)?.findLibrary(name)
}

internal actual fun createPlatformRuntimeBridge(): NativeRuntimeBridge =
    JniRuntimeBridge(AndroidNativeLibraryLoader::load)
