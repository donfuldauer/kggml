package com.donfuldauer.kggml.diffusion.tokenizer.umt5

import java.io.File
import java.lang.reflect.Modifier
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** The add-on's JNI declaration and `kggml_diffusion_vocab_umt5_jni.cpp`'s entry point must not drift (no native code needed). */
class KggmlUmt5VocabJniDeclarationsTest {
    @Test
    fun jniDeclarationsMatchTheNativeSymbols() {
        val methods = KggmlUmt5VocabJni::class.java.declaredMethods.filter { Modifier.isNative(it.modifiers) }
        val cpp = File("../kggml-diffusion/native/jni/kggml_diffusion_vocab_umt5_jni.cpp").readText()
        val defined = Regex("""Java_com_donfuldauer_kggml_diffusion_tokenizer_umt5_KggmlUmt5VocabJni_(native\w+)""")
            .findAll(cpp).map { it.groupValues[1] }.toSet()
        assertEquals(setOf("nativeData"), defined)
        assertEquals(defined, methods.map { it.name }.toSet())
        assertTrue(methods.all { Modifier.isStatic(it.modifiers) }, "the JNI entry point is a static method")
    }
}
