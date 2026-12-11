package com.donfuldauer.kggml.whisper

import java.io.File
import java.security.MessageDigest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import org.junit.jupiter.api.Assumptions.assumeTrue

/**
 * [NativeWhisperLanguageContract] on the JVM through the JNI bridge (`kggml_whisper_jni` -> `kggml_whisper`).
 *
 * Skipped unless Gradle found the host builds; with `-Pkggml.requireNative=true` a missing library is a failure.
 */
class JvmNativeWhisperLanguageTest : NativeWhisperLanguageContract() {
    override fun writeTempFile(prefix: String, bytes: ByteArray): String {
        val present = System.getProperty("kggml.whisper.native.path") != null
        if (System.getProperty("kggml.test.requireNative").toBoolean()) {
            assertTrue(present, "-Pkggml.requireNative=true but the whisper host build was not found")
        }
        assumeTrue(present, "native whisper host build not found; run kggml-whisper/native/scripts/build-host.sh")
        return File.createTempFile(prefix, ".bin").apply {
            deleteOnExit()
            writeBytes(bytes)
        }.absolutePath
    }

    override fun deleteFile(path: String) {
        File(path).delete()
    }

    @Test
    fun multilingualKotlinFixtureIsByteIdenticalToTheNativeTestModel() {
        val sha = MessageDigest.getInstance("SHA-256").digest(TinyWhisperModel.bytes(multilingual = true))
            .joinToString("") { "%02x".format(it) }
        // SHA-256 of the model written by tiny_multilingual_model_path() in kggml-whisper/native/tests/tiny_model.cpp.
        assertEquals("b35e031a60b7c5d3e16a68d2f8e60c535ba8c4712b4e033f289a963a74d03808", sha)
    }
}
