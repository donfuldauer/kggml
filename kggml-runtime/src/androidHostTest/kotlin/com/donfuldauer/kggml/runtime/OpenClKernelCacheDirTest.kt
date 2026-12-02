package com.donfuldauer.kggml.runtime

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull

/** The OpenCL kernel cache directory the Android loader sets ([AndroidNativeLibraryLoader.openClKernelCacheDir]). */
class OpenClKernelCacheDirTest {
    private val cacheDir = "/data/user/0/com.example.app/cache"

    @Test
    fun theCacheLivesInTheAppCacheDirectory() {
        assertEquals("GGML_OPENCL_KERNEL_CACHE_DIR", AndroidNativeLibraryLoader.OPENCL_KERNEL_CACHE_ENV)
        assertEquals("$cacheDir/kggml-opencl", AndroidNativeLibraryLoader.openClKernelCacheDir(null, cacheDir))
        assertEquals("$cacheDir/kggml-opencl", AndroidNativeLibraryLoader.openClKernelCacheDir("", "$cacheDir/"))
    }

    @Test
    fun anAppProvidedValueIsKept() {
        assertNull(AndroidNativeLibraryLoader.openClKernelCacheDir("/sdcard/cl", cacheDir))
        assertNull(AndroidNativeLibraryLoader.openClKernelCacheDir("off", cacheDir))
    }

    @Test
    fun withoutACacheDirectoryNothingIsSet() {
        assertNull(AndroidNativeLibraryLoader.openClKernelCacheDir(null, null))
        assertNull(AndroidNativeLibraryLoader.openClKernelCacheDir(null, ""))
    }

    @Test
    fun anUnsetOrEmptyVariableIsReplacedWithTheDefault() {
        for (current in listOf(null, "")) {
            val env = mutableMapOf<String, String>()
            if (current != null) env["GGML_OPENCL_KERNEL_CACHE_DIR"] = current
            val written = AndroidNativeLibraryLoader.configureOpenClKernelCache(
                getenv = { env[it] },
                setenv = { name, value -> env[name] = value },
                appCacheDir = cacheDir,
            )
            assertEquals("$cacheDir/kggml-opencl", written)
            assertEquals("$cacheDir/kggml-opencl", env["GGML_OPENCL_KERNEL_CACHE_DIR"], "current=$current")
        }
    }

    @Test
    fun anAppProvidedDirectoryOrOffIsNeverOverwritten() {
        for (current in listOf("/sdcard/cl", "off")) {
            val env = mutableMapOf("GGML_OPENCL_KERNEL_CACHE_DIR" to current)
            val written = AndroidNativeLibraryLoader.configureOpenClKernelCache(
                getenv = { env[it] },
                setenv = { _, _ -> error("must not write") },
                appCacheDir = cacheDir,
            )
            assertNull(written)
            assertEquals(current, env["GGML_OPENCL_KERNEL_CACHE_DIR"])
        }
    }
}
