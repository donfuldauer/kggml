package com.donfuldauer.kggml.transcribe.fastconformer

import java.io.File
import java.lang.reflect.Modifier
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * The add-on's JNI declarations and `kggml_transcribe_fastconformer_jni.cpp`'s entry points must not drift (no native
 * code needed).
 */
class KggmlTranscribeFastConformerJniDeclarationsTest {
    @Test
    fun jniDeclarationsMatchTheNativeSymbols() {
        val methods = KggmlTranscribeFastConformerJni::class.java.declaredMethods.filter { Modifier.isNative(it.modifiers) }
        val cpp = File("../kggml-transcribe/native/jni/kggml_transcribe_fastconformer_jni.cpp").readText()
        val prefix = "Java_com_donfuldauer_kggml_transcribe_fastconformer_KggmlTranscribeFastConformerJni_"
        val macro = Regex("""KGGML_JNI\((native\w+)\)""").findAll(cpp).map { it.groupValues[1] }.toSet()
        assertTrue(cpp.contains(prefix), "the JNI macro names KggmlTranscribeFastConformerJni")
        assertEquals(setOf("nativeInstall", "nativeVersion"), macro)
        assertEquals(macro, methods.map { it.name }.toSet())
        assertTrue(methods.all { Modifier.isStatic(it.modifiers) }, "the JNI entry points are static methods")
    }
}
