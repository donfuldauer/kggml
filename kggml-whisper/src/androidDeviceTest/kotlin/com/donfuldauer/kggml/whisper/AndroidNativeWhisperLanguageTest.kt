package com.donfuldauer.kggml.whisper

import androidx.test.platform.app.InstrumentationRegistry
import java.io.File

/** [NativeWhisperLanguageContract] on an Android device or emulator through the JNI bridge (see [AndroidNativeWhisperTest]). */
class AndroidNativeWhisperLanguageTest : NativeWhisperLanguageContract() {
    private val cacheDir: File get() = InstrumentationRegistry.getInstrumentation().targetContext.cacheDir

    override fun writeTempFile(prefix: String, bytes: ByteArray): String =
        File.createTempFile(prefix, ".bin", cacheDir).apply { writeBytes(bytes) }.absolutePath

    override fun deleteFile(path: String) {
        File(path).delete()
    }
}
