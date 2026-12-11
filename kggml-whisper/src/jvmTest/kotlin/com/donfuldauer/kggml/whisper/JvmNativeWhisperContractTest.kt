package com.donfuldauer.kggml.whisper

import java.io.File
import kotlin.test.BeforeTest
import kotlin.test.assertTrue
import org.junit.jupiter.api.Assumptions.assumeTrue

/**
 * [NativeWhisperEngineContract] on the JVM through the JNI bridge, against the host builds: the same cases as the iOS
 * simulator and Android devices (#303 added the word / token timestamp and DTW cases). Skipped like
 * [JvmNativeWhisperTest] when the host builds are missing.
 */
class JvmNativeWhisperContractTest : NativeWhisperEngineContract() {
    @BeforeTest
    fun requireNativeLibraries() {
        val present = System.getProperty("kggml.whisper.native.path") != null
        if (System.getProperty("kggml.test.requireNative").toBoolean()) {
            assertTrue(present, "-Pkggml.requireNative=true but the whisper host build was not found")
        }
        assumeTrue(present, "native whisper host build not found; run kggml-whisper/native/scripts/build-host.sh")
    }

    override fun writeTempFile(prefix: String, bytes: ByteArray): String =
        File.createTempFile(prefix, ".bin").apply {
            deleteOnExit()
            writeBytes(bytes)
        }.absolutePath

    override fun deleteFile(path: String) {
        File(path).delete()
    }

    override fun temporaryFileNames(): Set<String> = File(System.getProperty("java.io.tmpdir")).list().orEmpty().toSet()
}
