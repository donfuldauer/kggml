package com.donfuldauer.kggml.diffusion

import com.donfuldauer.kggml.core.InvalidInputException
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertTrue
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext

/** LoRA adapters (#411): the Kotlin API, its validation and what reaches the bridge, on [FakeDiffusionBridge]. */
class DiffusionLoraTest {
    private val params = DiffusionGenerationParams(prompt = "a lighthouse at dusk", width = 64, height = 64, sampleSteps = 2)

    @Test
    fun loraDefaultsToWeightOneAndValidates() {
        assertEquals(1f, DiffusionLora("/loras/style.safetensors").weight)
        assertEquals(-0.5f, DiffusionLora("/loras/style.safetensors", -0.5f).weight)
        assertEquals(0f, DiffusionLora("/loras/style.safetensors", 0f).weight)
        assertFailsWith<IllegalArgumentException> { DiffusionLora("") }
        assertFailsWith<IllegalArgumentException> { DiffusionLora("/loras/a\u0000b.safetensors") }
        assertFailsWith<IllegalArgumentException> { DiffusionLora("/loras/a.safetensors", Float.NaN) }
        assertFailsWith<IllegalArgumentException> { DiffusionLora("/loras/a.safetensors", Float.POSITIVE_INFINITY) }
        assertFailsWith<IllegalArgumentException> { DiffusionLora("/loras/a.safetensors", Float.NEGATIVE_INFINITY) }
    }

    @Test
    fun generationParamsDefaultToNoLorasAndRejectTooManyOrDuplicates() {
        assertTrue(params.loras.isEmpty())
        val max = List(DiffusionGenerationParams.MAX_LORAS) { DiffusionLora("/loras/$it.safetensors") }
        assertEquals(DiffusionGenerationParams.MAX_LORAS, params.copy(loras = max).loras.size)
        assertFailsWith<IllegalArgumentException> { params.copy(loras = max + DiffusionLora("/loras/extra.safetensors")) }
        val duplicate = assertFailsWith<IllegalArgumentException> {
            params.copy(loras = listOf(DiffusionLora("/loras/a.safetensors"), DiffusionLora("/loras/a.safetensors", 0.5f)))
        }
        assertTrue("/loras/a.safetensors" in duplicate.message.orEmpty(), duplicate.message)
    }

    @Test
    fun applyModeDefaultsToAutoAndReachesTheContextParams() = runTest {
        assertEquals(DiffusionLoraApplyMode.AUTO, DiffusionEngineOptions().loraApplyMode)
        for (mode in DiffusionLoraApplyMode.entries) {
            val bridge = FakeDiffusionBridge()
            openTestEngine(bridge, options = DiffusionEngineOptions(loraApplyMode = mode)).use {
                assertEquals(mode.nativeValue, bridge.creates.items.single().loraApplyMode)
            }
        }
        assertEquals(listOf(0, 1, 2), DiffusionLoraApplyMode.entries.map { it.nativeValue }, "KGGML_DIFFUSION_LORA_APPLY_*")
    }

    @Test
    fun lorasReachTheBridgeInOrderWithTheirWeights() = runTest {
        val bridge = FakeDiffusionBridge()
        openTestEngine(bridge).use { engine ->
            val loras = listOf(DiffusionLora("/loras/lcm.safetensors", 1f), DiffusionLora("/loras/style ü.gguf", 0.35f))
            engine.generateImage(params.copy(loras = loras))
            engine.generateImage(params)
            val sent = bridge.generates.items.map { it.params.loras }
            assertEquals(listOf(RawLora("/loras/lcm.safetensors", 1f), RawLora("/loras/style ü.gguf", 0.35f)), sent[0])
            assertEquals(emptyList(), sent[1], "a generation without LoRAs sends none")
        }
    }

    @Test
    fun aLoraTheNativeLayerRejectsIsATerminalInvalidInputErrorAndTheEngineStaysUsable() = runTest {
        val bridge = FakeDiffusionBridge()
        openTestEngine(bridge).use { engine ->
            bridge.generateStatus = DiffusionStatus.INVALID_ARGUMENT
            bridge.generateError = "LoRA '/loras/sdxl.safetensors' does not fit this model"
            val events = withContext(Dispatchers.Default) {
                engine.generate(params.copy(loras = listOf(DiffusionLora("/loras/sdxl.safetensors")))).toList()
            }
            val error = assertIs<InvalidInputException>(assertIs<DiffusionEvent.Error>(events.last()).exception)
            assertTrue("/loras/sdxl.safetensors" in error.message.orEmpty(), error.message)
            bridge.generateStatus = DiffusionStatus.OK
            assertEquals(64, engine.generateImage(params).width)
        }
    }
}
