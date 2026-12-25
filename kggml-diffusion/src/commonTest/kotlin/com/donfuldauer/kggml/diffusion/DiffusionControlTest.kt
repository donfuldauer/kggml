package com.donfuldauer.kggml.diffusion

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.core.NativeFailureException
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNotEquals
import kotlin.test.assertNull
import kotlin.test.assertSame
import kotlin.test.assertTrue
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest

/** ControlNet and Canny edges (#419) through [DiffusionEngine] / [DiffusionImages] on [FakeDiffusionBridge]. */
class DiffusionControlTest {
    private val params = DiffusionGenerationParams(prompt = "a house from a sketch", width = 64, height = 32, sampleSteps = 2)
    private val sketch = DiffusionImage(4, 2, 3, ByteArray(24) { it.toByte() })
    private val controlled = DiffusionModelFiles(modelPath = "/sd15.gguf", controlNetPath = "/canny.safetensors")

    @Test
    fun theControlOptionValidatesAndComparesByValue() {
        val control = DiffusionControl(sketch)
        assertEquals(0.9f, control.strength)
        assertSame(sketch, control.image)
        val equal = DiffusionControl(DiffusionImage(4, 2, 3, sketch.pixels.copyOf()), 0.9f)
        assertEquals(equal, control)
        assertEquals(equal.hashCode(), control.hashCode())
        assertNotEquals(DiffusionControl(sketch, 0.5f), control)
        assertNotEquals(DiffusionControl(DiffusionImage(4, 2, 3, ByteArray(24))), control)
        assertFalse(control.equals("control"))
        assertEquals("DiffusionControl(image=DiffusionImage(4x2x3), strength=0.5)", DiffusionControl(sketch, 0.5f).toString())
        assertEquals(0f, DiffusionControl(sketch, 0f).strength)
        assertEquals(2f, DiffusionControl(sketch, 2f).strength)
        assertEquals(DiffusionControl(sketch, 0f), DiffusionControl(sketch, -0f))
        assertEquals(DiffusionControl(sketch, 0f).hashCode(), DiffusionControl(sketch, -0f).hashCode())
        for (strength in listOf(-0.1f, Float.NaN, Float.POSITIVE_INFINITY)) {
            assertFailsWith<IllegalArgumentException> { DiffusionControl(sketch, strength) }
        }
        val gray = assertFailsWith<IllegalArgumentException> { DiffusionControl(DiffusionImage(1, 1, 1, ByteArray(1))) }
        assertTrue("3 channels" in gray.message!!, gray.message)
        val side = DiffusionGenerationParams.MAX_DIMENSION
        assertEquals(side, DiffusionControl(DiffusionImage(side, 1, 3, ByteArray(side * 3))).image.width)
        assertFailsWith<IllegalArgumentException> { DiffusionControl(DiffusionImage(side + 1, 1, 3, ByteArray(side * 3 + 3))) }
        assertFailsWith<IllegalArgumentException> { DiffusionControl(DiffusionImage(1, side + 1, 3, ByteArray(side * 3 + 3))) }
    }

    @Test
    fun theControlReachesTheRawRequestWithoutACopy() {
        assertNull(params.control)
        assertNull(params.toRaw().controlImage)
        val raw = params.copy(control = DiffusionControl(sketch, 0.4f)).toRaw()
        val image = raw.controlImage!!
        assertSame(sketch.pixels, image.pixels)
        assertEquals(listOf(4, 2, 3), listOf(image.width, image.height, image.channels))
        assertEquals(0.4f, raw.controlStrength)
    }

    @Test
    fun theControlNetAndItsPlacementReachTheContext() = runTest {
        val bridge = FakeDiffusionBridge()
        openTestEngine(bridge).close()
        openTestEngine(bridge, model = controlled, options = DiffusionEngineOptions(keepControlNetOnCpu = true)).close()
        val (plain, withNet) = bridge.creates.items
        assertNull(plain.paths.last())
        assertFalse(plain.keepControlNetOnCpu)
        assertEquals("/canny.safetensors", withNet.paths.last())
        assertTrue(withNet.keepControlNetOnCpu)
        assertNull(DiffusionModelFiles(modelPath = "/m", controlNetPath = "").toRaw().last())
        assertFailsWith<IllegalArgumentException> { DiffusionModelFiles(modelPath = "/m", controlNetPath = "/c\u0000d") }
    }

    @Test
    fun aControlWithoutAControlNetIsInvalidInputBeforeAnyNativeWork() = runTest {
        val bridge = FakeDiffusionBridge()
        openTestEngine(bridge, options = DiffusionEngineOptions(imageToImage = true)).use { engine ->
            val request = params.copy(control = DiffusionControl(sketch, 0f))
            val e = assertFailsWith<InvalidInputException> { engine.generate(request) }
            assertTrue("controlNetPath" in e.message!!, e.message)
            val init = DiffusionImageToImageParams(DiffusionImage(64, 32, 3, ByteArray(64 * 32 * 3)))
            assertFailsWith<InvalidInputException> { engine.generate(request, init) }
            assertFailsWith<InvalidInputException> { engine.generateImage(request) }
            assertTrue(bridge.generates.items.isEmpty())
            assertIs<DiffusionEvent.Completed>(engine.generate(params).toList().last())
        }
    }

    @Test
    fun aControlCombinesWithImageToImageAndBatches() = runTest {
        val bridge = FakeDiffusionBridge()
        openTestEngine(bridge, model = controlled, options = DiffusionEngineOptions(imageToImage = true)).use { engine ->
            val request = params.copy(control = DiffusionControl(sketch), count = 2)
            val init = DiffusionImage(64, 32, 3, ByteArray(64 * 32 * 3))
            assertEquals(2, engine.generateImages(request, DiffusionImageToImageParams(init)).size)
            val raw = bridge.generates.items.single().params
            assertSame(sketch.pixels, raw.controlImage!!.pixels)
            assertSame(init.pixels, raw.initImage!!.pixels)
            assertEquals(2, raw.count)
        }
    }

    @Test
    fun aMismatchingControlNetFailsTheLoadTyped() = runTest {
        val message = "ControlNet '/canny.safetensors' does not fit this model"
        val bridge = FakeDiffusionBridge(createStatus = { DiffusionStatus.MODEL_LOAD_FAILED }, createError = { message })
        val e = assertFailsWith<ModelLoadException> {
            openTestEngine(bridge, BackendConfig(ComputeBackend.CPU_ONLY), model = controlled)
        }
        assertTrue(message in e.message!!, e.message)
    }

    private fun canny(
        bridge: FakeDiffusionBridge,
        image: DiffusionImage = sketch,
        params: RawCannyParams = RawCannyParams(0.08f, 0.08f, 0.8f, 1f, false),
    ) = DiffusionImages.cannyEdges(image, params, DiffusionBridgeHolder { bridge })

    @Test
    fun cannyEdgesReturnsANewImageOfTheSameSize() {
        val bridge = FakeDiffusionBridge()
        val before = sketch.pixels.copyOf()
        val settings = RawCannyParams(0.3f, 0.2f, 0.4f, 0.9f, true)
        val edges = canny(bridge, params = settings)
        assertEquals(listOf(4, 2, 3), listOf(edges.width, edges.height, edges.channels))
        assertContentEquals(ByteArray(24) { (255 - it).toByte() }, edges.pixels)
        assertContentEquals(before, sketch.pixels)
        assertEquals(listOf(settings), bridge.cannyCalls.items)
    }

    @Test
    fun cannyEdgesValidatesBeforeAnyNativeWork() {
        val bridge = FakeDiffusionBridge()
        assertFailsWith<IllegalArgumentException> { canny(bridge, DiffusionImage(2, 2, 4, ByteArray(16))) }
        val valid = RawCannyParams(0.08f, 0.08f, 0.8f, 1f, false)
        val invalid = listOf(
            valid.copy(highThreshold = -0.1f),
            valid.copy(highThreshold = Float.NaN),
            valid.copy(lowThreshold = 1.1f),
            valid.copy(lowThreshold = Float.NaN),
            valid.copy(weak = 0f),
            valid.copy(weak = 1f),
            valid.copy(strong = 1.1f),
            valid.copy(strong = Float.NaN),
        )
        for (params in invalid) {
            assertFailsWith<IllegalArgumentException>("$params") { canny(bridge, params = params) }
        }
        assertTrue(bridge.cannyCalls.items.isEmpty())
    }

    @Test
    fun aNativeCannyFailureIsTyped() {
        val bridge = FakeDiffusionBridge().apply { cannyStatus = DiffusionStatus.NATIVE_FAILURE }
        val e = assertFailsWith<NativeFailureException> { canny(bridge) }
        assertTrue("Canny" in e.message!!, e.message)
    }
}
