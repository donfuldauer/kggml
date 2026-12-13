package com.donfuldauer.kggml.llama.multimodal

import java.io.File
import java.lang.reflect.Modifier
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** The add-on's JNI declarations and `kggml_llama_mtmd_jni.cpp`'s entry points must not drift (no native code needed). */
class MtmdJniDeclarationsTest {
    @Test
    fun jniDeclarationsMatchTheNativeSymbols() {
        val methods = KggmlLlamaMtmdJni::class.java.declaredMethods.filter { Modifier.isNative(it.modifiers) }
        val natives = methods.map { it.name }.toSet()
        val cpp = File("../kggml-llama/native/jni/kggml_llama_mtmd_jni.cpp").readText()
        val defined = Regex("""KGGML_JNI\((native\w+)\)""").findAll(cpp).map { it.groupValues[1] }.toSet()
        assertTrue("nativeMtmdEvalChunks" in defined && "nativeCheckEngine" in defined, "parsed $defined")
        assertEquals(defined, natives)
        assertTrue(methods.all { Modifier.isStatic(it.modifiers) }, "every JNI entry point is a static method")
    }
}
