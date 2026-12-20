package com.donfuldauer.kggml.transcribe.fastconformer

import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.NativeFailureException
import java.io.File
import java.nio.file.Files
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertNull
import kotlin.test.assertSame

/** The add-on's install helpers without native libraries: failure mapping and the JVM library directory lookup. */
class FastConformerInstallTest {
    @Test
    fun aTypedFailurePassesThrough() {
        val typed = InvalidInputException("version mismatch")
        assertSame(typed, FastConformer.installFailure(typed))
    }

    @Test
    fun aLinkErrorBecomesANativeFailure() {
        val link = UnsatisfiedLinkError("no kggml_transcribe_fastconformer_jni")
        val failure = assertIs<NativeFailureException>(FastConformer.installFailure(link))
        assertEquals(
            "Failed to load the Kggml FastConformer native library: no kggml_transcribe_fastconformer_jni",
            failure.message,
        )
        assertSame(link, failure.cause)
    }

    @Test
    fun aFailureWithoutMessageNamesItsClass() {
        val failure = FastConformer.installFailure(IllegalStateException())
        assertEquals("Failed to load the Kggml FastConformer native library: IllegalStateException", failure.message)
    }

    @Test
    fun theEngineDirectoryIsUsedOnlyWhenItHoldsTheAddOnAndNothingExplicitIsSet() {
        val dir = Files.createTempDirectory("kggml-fastconformer-dir").toFile()
        try {
            val jni = "libkggml_transcribe_fastconformer_jni.so"
            assertNull(engineLibraryDirectory(null, null, null, jni))
            assertNull(engineLibraryDirectory(null, null, " ", jni))
            assertNull(engineLibraryDirectory(null, null, dir.path, jni), "no add-on library in the engine directory")
            File(dir, jni).writeBytes(ByteArray(1))
            assertEquals(dir, engineLibraryDirectory(null, null, dir.path, jni))
            assertEquals(dir, engineLibraryDirectory("", " ", dir.path, jni), "blank explicit settings are ignored")
            assertNull(engineLibraryDirectory("/opt/kggml", null, dir.path, jni), "the explicit property wins")
            assertNull(engineLibraryDirectory(null, "/opt/kggml", dir.path, jni), "the explicit variable wins")
        } finally {
            dir.deleteRecursively()
        }
    }
}
