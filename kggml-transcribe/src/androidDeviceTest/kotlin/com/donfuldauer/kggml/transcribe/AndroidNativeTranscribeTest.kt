package com.donfuldauer.kggml.transcribe

import androidx.test.platform.app.InstrumentationRegistry
import java.io.File

/**
 * [NativeTranscribeContract] on an Android device or emulator through the JNI bridge, against the real native
 * libraries packaged into the test APK (`connectedAndroidDeviceTest -Pkggml.bundleNative=true`).
 */
class AndroidNativeTranscribeTest : NativeTranscribeContract() {
    private val cacheDir: File get() = InstrumentationRegistry.getInstrumentation().targetContext.cacheDir

    override fun writeTempFile(prefix: String, suffix: String, bytes: ByteArray): String =
        File.createTempFile(prefix, suffix, cacheDir).apply { writeBytes(bytes) }.absolutePath

    override fun deleteFile(path: String) {
        File(path).delete()
    }
}
