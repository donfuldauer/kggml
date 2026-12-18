package com.donfuldauer.kggml.llama.agent

import java.io.File
import java.lang.reflect.Modifier
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** The add-on's JNI declarations and `kggml_llama_agent_jni.cpp`'s entry points must not drift (no native code needed). */
class AgentJniDeclarationsTest {
    @Test
    fun jniDeclarationsMatchTheNativeSymbols() {
        val methods = KggmlLlamaAgentJni::class.java.declaredMethods.filter { Modifier.isNative(it.modifiers) }
        val natives = methods.map { it.name }.toSet()
        val cpp = File("../kggml-llama/native/jni/kggml_llama_agent_jni.cpp").readText()
        val defined = Regex("""KGGML_JNI\((native\w+)\)""").findAll(cpp).map { it.groupValues[1] }.toSet()
        assertTrue("nativeSessionFeed" in defined && "nativeCheckEngine" in defined, "parsed $defined")
        assertEquals(defined, natives)
        assertTrue(methods.all { Modifier.isStatic(it.modifiers) }, "every JNI entry point is a static method")
    }
}
