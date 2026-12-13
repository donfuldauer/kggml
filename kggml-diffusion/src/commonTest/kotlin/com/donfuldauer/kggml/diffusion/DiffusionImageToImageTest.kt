package com.donfuldauer.kggml.diffusion

import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.SerialDispatcherFactory
import com.donfuldauer.kggml.testing.EngineLifecycleContract
import com.donfuldauer.kggml.testing.NativeWorkGate
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertNull
import kotlin.test.assertSame
import kotlin.test.assertTrue
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext

/** Image-to-image and inpainting (#291) through [DiffusionEngine] on [FakeDiffusionBridge]. */
class DiffusionImageToImageTest {
    private val params = DiffusionGenerationParams(prompt = "a lighthouse at dusk", width = 64, height = 32, sampleSteps = 4)
    private val init = rgb(64, 32)
    private val mask = gray(64, 32)
    private val i2i = DiffusionImageToImageParams(init, mask, strength = 0.5f)
    private val i2iOptions = DiffusionEngineOptions(imageToImage = true)

    @Test
    fun theVaeEncoderIsLoadedOnlyWhenTheOptionIsSet() = runTest {
        val plain = FakeDiffusionBridge()
        openTestEngine(plain).use { engine ->
            assertTrue(plain.creates.items.single().vaeDecodeOnly)
            assertEquals(false, engine.modelInfo.supportsImageToImage)
        }
        val encoder = FakeDiffusionBridge()
        openTestEngine(encoder, options = i2iOptions).use { engine ->
            assertEquals(false, encoder.creates.items.single().vaeDecodeOnly)
            assertEquals(true, engine.modelInfo.supportsImageToImage)
        }
    }

    @Test
    fun theInitImageAndMaskReachTheBridgeAsTheSameArrays() = runTest {
        val bridge = FakeDiffusionBridge()
        openTestEngine(bridge, options = i2iOptions).use { engine ->
            val image = engine.generateImage(params, i2i)
            assertEquals(64, image.width)
            val raw = bridge.generates.items.single().params
            assertSame(init.pixels, raw.initImage!!.pixels, "no Kotlin-side copy of the init image (rule 4)")
            assertSame(mask.pixels, raw.mask!!.pixels, "no Kotlin-side copy of the mask")
            assertEquals(Triple(64, 32, 3), Triple(raw.initImage.width, raw.initImage.height, raw.initImage.channels))
            assertEquals(Triple(64, 32, 1), Triple(raw.mask.width, raw.mask.height, raw.mask.channels))
            assertEquals(0.5f, raw.strength)
        }
    }

    @Test
    fun withoutAMaskOnlyTheInitImageIsSentAndTxt2ImgSendsNeither() = runTest {
        val bridge = FakeDiffusionBridge()
        openTestEngine(bridge, options = i2iOptions).use { engine ->
            engine.generateImage(params, DiffusionImageToImageParams(init))
            engine.generateImage(params)
            val (img2img, txt2img) = bridge.generates.items.map { it.params }
            assertSame(init.pixels, img2img.initImage!!.pixels)
            assertNull(img2img.mask)
            assertEquals(DiffusionImageToImageParams.DEFAULT_STRENGTH, img2img.strength)
            assertNull(txt2img.initImage)
            assertNull(txt2img.mask)
        }
    }

    @Test
    fun withoutTheOptionTheOverloadThrowsBeforeAnyNativeCall() = runTest {
        val bridge = FakeDiffusionBridge()
        openTestEngine(bridge).use { engine ->
            val e = assertFailsWith<IllegalStateException> { engine.generate(params, i2i) }
            assertTrue("imageToImage = true" in e.message.orEmpty(), e.message)
            assertFailsWith<IllegalStateException> { engine.generateImage(params, i2i) }
            assertTrue(bridge.generates.items.isEmpty())
        }
    }

    @Test
    fun anInitImageOfAnotherSizeThrowsBeforeAnyNativeCall() = runTest {
        val bridge = FakeDiffusionBridge()
        openTestEngine(bridge, options = i2iOptions).use { engine ->
            val e = assertFailsWith<IllegalArgumentException> {
                engine.generate(params.copy(width = 32), DiffusionImageToImageParams(init))
            }
            assertTrue("32x32" in e.message.orEmpty() && "64x32" in e.message.orEmpty(), e.message)
            assertFailsWith<IllegalArgumentException> { engine.generate(params.copy(height = 64), i2i) }
            assertTrue(bridge.generates.items.isEmpty())
        }
    }

    @Test
    fun theDimensionMultipleOfTheModelIsCheckedToo() = runTest {
        val bridge = FakeDiffusionBridge(spatialMultiple = 64)
        openTestEngine(bridge, options = i2iOptions).use { engine ->
            val e = assertFailsWith<IllegalArgumentException> { engine.generate(params, i2i) }
            assertTrue("multiples of 64" in e.message.orEmpty(), e.message)
            assertTrue(bridge.generates.items.isEmpty())
        }
    }

    @Test
    fun aClosedEngineRejectsTheOverload() = runTest {
        val engine = openTestEngine(FakeDiffusionBridge(), options = i2iOptions)
        engine.close()
        assertFailsWith<IllegalStateException> { engine.generate(params, i2i) }
    }

    @Test
    fun aNativeInvalidArgumentIsATerminalInvalidInputError() = runTest {
        val bridge = FakeDiffusionBridge()
        openTestEngine(bridge, options = i2iOptions).use { engine ->
            bridge.generateStatus = DiffusionStatus.INVALID_ARGUMENT
            val events = withContext(Dispatchers.Default) { engine.generate(params, i2i).toList() }
            val error = assertIs<DiffusionEvent.Error>(events.last())
            assertIs<InvalidInputException>(error.exception)
            bridge.generateStatus = DiffusionStatus.OK
            assertEquals(64, engine.generateImage(params, i2i).width, "the engine stays usable")
        }
    }

    @Test
    fun tiledImageToImageReportsEncodeThenDenoisingThenDecode() = runTest {
        val bridge = FakeDiffusionBridge(encodeTiles = 2, vaeTiles = 1)
        openTestEngine(bridge, options = i2iOptions).use { engine ->
            val progress = withContext(Dispatchers.Default) {
                engine.generate(params.copy(sampleSteps = 2, vaeTiling = true), i2i).toList()
            }.filterIsInstance<DiffusionEvent.Progress>()
            assertEquals(
                listOf(
                    DiffusionPhase.VAE_ENCODE_TILES to 0,
                    DiffusionPhase.VAE_ENCODE_TILES to 1,
                    DiffusionPhase.VAE_ENCODE_TILES to 2,
                    DiffusionPhase.DENOISING to 0,
                    DiffusionPhase.DENOISING to 1,
                    DiffusionPhase.DENOISING to 2,
                    DiffusionPhase.VAE_TILES to 0,
                    DiffusionPhase.VAE_TILES to 1,
                ),
                progress.map { it.phase to it.step },
            )
        }
    }

    internal companion object {
        fun rgb(width: Int, height: Int) = DiffusionImage(width, height, 3, ByteArray(width * height * 3) { (it and 255).toByte() })

        fun gray(width: Int, height: Int) = DiffusionImage(width, height, 1, ByteArray(width * height) { if (it % 2 == 0) -1 else 0 })
    }
}

/** The shared engine lifecycle suite once more with image-to-image inference: abort / close during the VAE encode. */
internal class DiffusionImageToImageLifecycleTest : EngineLifecycleContract<DiffusionEngine, FakeDiffusionBridge>() {
    private val params = DiffusionGenerationParams(prompt = "a lighthouse at dusk", width = 64, height = 32, sampleSteps = 4)
    private val i2i = DiffusionImageToImageParams(DiffusionImageToImageTest.rgb(64, 32), DiffusionImageToImageTest.gray(64, 32))

    /** Long encode phase, so aborts and closes land while the fake VAE encode is running. */
    override fun newBridge(): FakeDiffusionBridge = FakeDiffusionBridge(encodeTiles = 50)

    override suspend fun open(bridge: FakeDiffusionBridge, dispatcherFactory: SerialDispatcherFactory): DiffusionEngine =
        openTestEngine(bridge, options = DiffusionEngineOptions(imageToImage = true), dispatcherFactory = dispatcherFactory)

    override fun liveHandles(bridge: FakeDiffusionBridge): Int =
        bridge.live.size + bridge.imagesAllocated.load() - bridge.imagesFreed.load()

    override fun gate(bridge: FakeDiffusionBridge): NativeWorkGate = bridge.gate

    override suspend fun infer(engine: DiffusionEngine) {
        assertEquals(params.width, engine.generateImage(params, i2i).width)
    }

    override suspend fun inferFailure(engine: DiffusionEngine): Throwable? = runCatching {
        (engine.generate(params, i2i).toList().last() as? DiffusionEvent.Error)?.exception
    }.fold({ it }, { it })

    override fun abortActive(engine: DiffusionEngine): Boolean = engine.abortActiveGeneration()

    override fun callsAfterClose(engine: DiffusionEngine): List<suspend () -> Unit> = listOf(
        { engine.generate(params, i2i) },
        { engine.generateImage(params, i2i) },
    )

    override fun stream(engine: DiffusionEngine): Flow<Any?> = engine.generate(params.copy(sampleSteps = 200), i2i)

    override fun closesAt(event: Any?): Boolean = event is DiffusionEvent.Completed
}
