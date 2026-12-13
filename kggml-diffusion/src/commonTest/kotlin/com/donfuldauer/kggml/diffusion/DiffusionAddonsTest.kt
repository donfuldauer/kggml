package com.donfuldauer.kggml.diffusion

import com.donfuldauer.kggml.core.InvalidInputException
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

class DiffusionAddonsTest {
    @Test
    fun registeringPassesTheAddressToTheEngine() {
        val bridge = FakeDiffusionBridge()
        DiffusionAddons.registerVocabulary(bridge, 0x1234L)
        assertEquals(listOf(0x1234L), bridge.registeredVocabAddresses)
    }

    @Test
    fun aRefusedRegistrationIsATypedError() {
        val bridge = FakeDiffusionBridge()
        bridge.registerVocabStatus = DiffusionStatus.INVALID_ARGUMENT
        bridge.lastErrorText = "kggml_diffusion_register_vocab: vocabulary data version 2"
        val e = assertFailsWith<InvalidInputException> { DiffusionAddons.registerVocabulary(bridge, 0x1234L) }
        assertContains(e.message.orEmpty(), "kggml_diffusion_register_vocab")
        assertContains(e.message.orEmpty(), "version 2")
    }

    @Test
    fun theKindsMatchTheNativeEnum() {
        // kggml_diffusion_vocab_kind (kggml_diffusion_vocab.h)
        assertEquals(listOf(0, 1, 2, 3), with(DiffusionAddons) { listOf(VOCAB_T5, VOCAB_UMT5, VOCAB_QWEN2, VOCAB_MISTRAL) })
    }
}
