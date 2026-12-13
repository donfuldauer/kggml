package com.donfuldauer.kggml.diffusion.tokenizer.umt5

import com.donfuldauer.kggml.diffusion.DiffusionAddons
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertTrue
import org.junit.jupiter.api.Assumptions.assumeTrue

/**
 * The UMT5 tokenizer add-on on the JVM: [Umt5Tokenizer.install] loads `libkggml_diffusion_vocab_umt5(_jni)` from the host build
 * tree and registers the vocabulary with the engine, once. Skipped unless Gradle found the host builds; with
 * `-Pkggml.requireNative=true` a missing library is a failure.
 */
class JvmUmt5TokenizerTest {
    @BeforeTest
    fun requireNativeLibrary() {
        val present = System.getProperty("kggml.diffusion.native.path") != null
        if (System.getProperty("kggml.test.requireNative").toBoolean()) {
            assertTrue(present, "-Pkggml.requireNative=true but the diffusion host build was not found")
        }
        assumeTrue(present, "native diffusion host build not found; run kggml-diffusion/native/scripts/build-host.sh")
    }

    @Test
    fun installRegistersTheVocabularyWithTheEngine() {
        Umt5Tokenizer.install()
        assertTrue(Umt5Tokenizer.isInstalled)
        assertTrue(DiffusionAddons.isVocabularyRegistered(DiffusionAddons.VOCAB_UMT5))
        Umt5Tokenizer.install() // idempotent
        assertTrue(Umt5Tokenizer.isInstalled)
    }
}
