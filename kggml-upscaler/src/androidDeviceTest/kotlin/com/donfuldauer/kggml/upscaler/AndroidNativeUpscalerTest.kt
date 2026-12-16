package com.donfuldauer.kggml.upscaler

import androidx.test.platform.app.InstrumentationRegistry
import java.io.File

/**
 * [NativeUpscalerContract] on an Android device or emulator through the JNI bridge, against the real native libraries
 * packaged into the test APK (`connectedAndroidDeviceTest -Pkggml.bundleNative=true`).
 */
class AndroidNativeUpscalerTest : NativeUpscalerContract() {
    private val cacheDir: File get() = InstrumentationRegistry.getInstrumentation().targetContext.cacheDir

    override fun writeTempFile(prefix: String, suffix: String, bytes: ByteArray): String =
        File.createTempFile(prefix, suffix, cacheDir).apply { writeBytes(bytes) }.absolutePath

    override fun deleteFile(path: String) {
        File(path).delete()
    }

    override fun directoryPath(): String = cacheDir.absolutePath
}
