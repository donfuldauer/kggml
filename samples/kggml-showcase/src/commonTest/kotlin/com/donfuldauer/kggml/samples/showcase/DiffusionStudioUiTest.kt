package com.donfuldauer.kggml.samples.showcase

import androidx.compose.ui.semantics.SemanticsActions
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.assertIsEnabled
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.assertIsOff
import androidx.compose.ui.test.assertIsOn
import androidx.compose.ui.test.assertTextContains
import androidx.compose.ui.test.assertTextEquals
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performSemanticsAction
import androidx.compose.ui.test.performTouchInput
import androidx.compose.ui.test.swipe
import androidx.compose.ui.test.v2.runComposeUiTest
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.OutOfMemoryException
import com.donfuldauer.kggml.samples.showcase.diffusion.DiffusionStudioTags
import com.donfuldauer.kggml.samples.showcase.diffusion.FakeImageGeneratorFactory
import com.donfuldauer.kggml.samples.showcase.diffusion.FakeResultUpscalerFactory
import com.donfuldauer.kggml.samples.showcase.diffusion.PngEncoderTest
import com.donfuldauer.kggml.samples.showcase.diffusion.fakeEdges
import com.donfuldauer.kggml.samples.showcase.diffusion.fakeImage
import com.donfuldauer.kggml.samples.showcase.diffusion.fakeUpscaled
import com.donfuldauer.kggml.samples.showcase.models.CatalogModel
import com.donfuldauer.kggml.samples.showcase.models.CatalogSource
import com.donfuldauer.kggml.samples.showcase.models.FakeModelStore
import com.donfuldauer.kggml.samples.showcase.models.ModelKind
import com.donfuldauer.kggml.samples.showcase.models.TEST_CATALOG
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import kotlinx.coroutines.channels.Channel

/**
 * Compose UI tests of the Diffusion Image Studio with a deterministic generator (`DiffusionFakes.kt`): parameter
 * controls, live step progress, the rendered result, mid-generation cancel, "Refine", "Upscale" with an installed
 * upscaler model (`FakeResultUpscaler`), PNG export and errors.
 */
@OptIn(ExperimentalTestApi::class)
class DiffusionStudioUiTest : UiTestBase() {
    private fun androidx.compose.ui.test.ComposeUiTest.setSlider(tag: String, value: Float) {
        onNodeWithTag(tag).performScrollTo().performSemanticsAction(SemanticsActions.SetProgress) { val _ = it(value) }
    }

    @Test
    fun generationShowsProgressThenTheImage() = runComposeUiTest {
        val gate = Channel<Unit>(Channel.UNLIMITED)
        val fakes = FakeShowcase(generatorFactory = FakeImageGeneratorFactory { it.stepGate = gate })
        showFakeShowcase(fakes, ShowcaseDestination.DIFFUSION_STUDIO)
        setSlider(DiffusionStudioTags.STEPS, 4f)
        onNodeWithTag(DiffusionStudioTags.STEPS_LABEL).assertTextEquals("Sampling steps: 4")
        setSlider(DiffusionStudioTags.CFG, 5.2f)
        onNodeWithTag(DiffusionStudioTags.CFG_LABEL).assertTextEquals("CFG scale: 5.0")
        click(DiffusionStudioTags.size(256))
        typeInto(DiffusionStudioTags.PROMPT, "a red fox")
        typeInto(DiffusionStudioTags.SEED, "1234")

        click(DiffusionStudioTags.GENERATE)
        waitForText(DiffusionStudioTags.PROGRESS_LABEL, "Denoising step 0 / 4")
        onNodeWithTag(DiffusionStudioTags.GENERATE).assertIsNotEnabled()
        onNodeWithTag(DiffusionStudioTags.CANCEL).assertIsEnabled()
        onNodeWithTag(DiffusionStudioTags.LIVE_PREVIEW).performScrollTo().assertIsOn()
        gate.trySend(Unit)
        gate.trySend(Unit)
        waitForText(DiffusionStudioTags.PROGRESS_LABEL, "Denoising step 2 / 4 · 0.50 s/step")
        onNodeWithTag(DiffusionStudioTags.PREVIEW_IMAGE).assertExists()
        onNodeWithTag(DiffusionStudioTags.IMAGE).assertDoesNotExist()
        repeat(2) { gate.trySend(Unit) }
        waitForTag(DiffusionStudioTags.IMAGE)
        onNodeWithTag(DiffusionStudioTags.PREVIEW_IMAGE).assertDoesNotExist()
        onNodeWithTag(DiffusionStudioTags.IMAGE_INFO).assertTextEquals("256×256 · seed 1234 · 4 steps · CFG 5.0")
        onNodeWithTag(DiffusionStudioTags.STATUS).assertTextEquals("Generated 256x256 image (seed 1234)")
        onNodeWithTag(DiffusionStudioTags.ACTIVITY).assertTextEquals("Idle")
        val request = fakes.generatorFactory.opened.single().requests.single()
        assertEquals("a red fox", request.prompt)
        assertEquals(5f, request.cfgScale)
        assertEquals(1234L, request.seed)
    }

    @Test
    fun refineStartsFromTheShownImage() = runComposeUiTest {
        val fakes = FakeShowcase()
        showFakeShowcase(fakes, ShowcaseDestination.DIFFUSION_STUDIO)
        setSlider(DiffusionStudioTags.STEPS, 2f)
        click(DiffusionStudioTags.size(256))
        click(DiffusionStudioTags.GENERATE)
        waitForTag(DiffusionStudioTags.IMAGE)
        onNodeWithTag(DiffusionStudioTags.REFINE_STRENGTH_LABEL).performScrollTo().assertTextEquals("Refine strength: 0.50")
        setSlider(DiffusionStudioTags.REFINE_STRENGTH, 0.27f)
        onNodeWithTag(DiffusionStudioTags.REFINE_STRENGTH_LABEL).assertTextEquals("Refine strength: 0.25")
        onNodeWithTag(DiffusionStudioTags.REFINE).performScrollTo().assertIsEnabled()
        click(DiffusionStudioTags.REFINE)
        waitForText(DiffusionStudioTags.STATUS, "Refined 256x256 image (seed 42)")
        onNodeWithTag(DiffusionStudioTags.IMAGE_INFO)
            .assertTextEquals("256×256 · seed 42 · 2 steps · CFG 7.0 · refined at strength 0.25")
        val generator = fakes.generatorFactory.opened.single()
        assertEquals(0.25f, generator.refines.single().second)
    }

    @Test
    @OptIn(ExperimentalKggmlApi::class)
    fun aSketchThenTheEdgesOfTheResultSteerTheImage() = runComposeUiTest {
        val fakes = FakeShowcase()
        showFakeShowcase(fakes, ShowcaseDestination.DIFFUSION_STUDIO)
        setSlider(DiffusionStudioTags.STEPS, 1f)
        click(DiffusionStudioTags.size(256))
        onNodeWithTag(DiffusionStudioTags.SKETCH).assertDoesNotExist()
        typeInto(DiffusionStudioTags.CONTROL_NET_PATH, "/control.safetensors")
        onNodeWithTag(DiffusionStudioTags.USE_EDGES).performScrollTo().assertIsNotEnabled()
        onNodeWithTag(DiffusionStudioTags.SKETCH).performScrollTo().performTouchInput { swipe(centerLeft, center) }
        waitForText(DiffusionStudioTags.CONTROL_INFO, "Control image: your sketch")
        setSlider(DiffusionStudioTags.CONTROL_STRENGTH, 0.51f)
        onNodeWithTag(DiffusionStudioTags.CONTROL_STRENGTH_LABEL).assertTextEquals("Control strength: 0.50")
        click(DiffusionStudioTags.GENERATE)
        waitForTag(DiffusionStudioTags.IMAGE)
        val generator = fakes.generatorFactory.opened.single()
        val control = generator.requests.single().control!!
        assertEquals(0.5f, control.strength)
        assertEquals(256 to 256, control.image.width to control.image.height)
        assertTrue(control.image.pixels.any { it != 0.toByte() }, "the drawn line is in the control image")

        click(DiffusionStudioTags.USE_EDGES)
        waitForTag(DiffusionStudioTags.EDGES)
        click(DiffusionStudioTags.GENERATE)
        waitUntil { generator.requests.size == 2 }
        assertEquals(fakeEdges(fakeImage(256, 256, 42)), generator.requests.last().control?.image)
        waitForText(DiffusionStudioTags.STATUS, "Generated 256x256 image (seed 42)")
        click(DiffusionStudioTags.CLEAR_CONTROL)
        waitForText(DiffusionStudioTags.CONTROL_INFO, "Draw a sketch the picture should follow")
    }

    @Test
    fun cancelStopsTheGeneration() = runComposeUiTest {
        val gate = Channel<Unit>(Channel.UNLIMITED)
        val fakes = FakeShowcase(generatorFactory = FakeImageGeneratorFactory { it.stepGate = gate })
        showFakeShowcase(fakes, ShowcaseDestination.DIFFUSION_STUDIO)
        setSlider(DiffusionStudioTags.STEPS, 10f)
        click(DiffusionStudioTags.GENERATE)
        gate.trySend(Unit)
        waitForText(DiffusionStudioTags.PROGRESS_LABEL, "Denoising step 1 / 10")
        click(DiffusionStudioTags.CANCEL)
        waitForText(DiffusionStudioTags.STATUS, "Cancelled at denoising step 1 / 10")
        onNodeWithTag(DiffusionStudioTags.IMAGE).assertDoesNotExist()
        onNodeWithTag(DiffusionStudioTags.GENERATE).assertIsEnabled()
    }

    @Test
    fun exportWritesADecodablePng() = runComposeUiTest {
        val fakes = FakeShowcase()
        showFakeShowcase(fakes, ShowcaseDestination.DIFFUSION_STUDIO)
        setSlider(DiffusionStudioTags.STEPS, 1f)
        click(DiffusionStudioTags.size(256))
        click(DiffusionStudioTags.GENERATE)
        waitForTag(DiffusionStudioTags.EXPORT_PATH)
        onNodeWithTag(DiffusionStudioTags.EXPORT_PATH).assertTextContains("/exports/kggml-diffusion-42.png")
        typeInto(DiffusionStudioTags.EXPORT_PATH, "/exports/fox.png")
        click(DiffusionStudioTags.EXPORT)
        waitForText(DiffusionStudioTags.STATUS, "to /exports/fox.png")
        val png = fakes.written.getValue("/exports/fox.png")
        // The exported bytes are exactly the generated image's pixels (decoded back by the test's PNG reader); an
        // independent decoder (javax.imageio) checks the encoder itself in PngExportImageIoDesktopTest.
        val expected = fakeImage(256, 256, 42)
        val decoded = PngEncoderTest.decodeStoredPng(png)
        assertEquals(256, decoded.width)
        assertEquals(256, decoded.height)
        assertTrue(decoded.pixels.contentEquals(expected.pixels))
    }

    @Test
    fun randomSeedAndErrors() = runComposeUiTest {
        val fakes =
            FakeShowcase(
                generatorFactory = FakeImageGeneratorFactory {
                    it.failAtStep = 1
                    it.failure = OutOfMemoryException("VRAM")
                },
            )
        showFakeShowcase(fakes, ShowcaseDestination.DIFFUSION_STUDIO)
        setSlider(DiffusionStudioTags.STEPS, 2f)
        click(DiffusionStudioTags.RANDOM_SEED)
        onNodeWithTag(DiffusionStudioTags.RANDOM_SEED).assertIsOn()
        onNodeWithTag(DiffusionStudioTags.SEED).assertIsNotEnabled()
        click(DiffusionStudioTags.GENERATE)
        waitForTag(DiffusionStudioTags.ERROR)
        onNodeWithTag(DiffusionStudioTags.ERROR).assertTextContains("OutOfMemoryException: VRAM", substring = true)
        val seed = fakes.generatorFactory.opened.single().requests.single().seed
        onNodeWithTag(DiffusionStudioTags.SEED).assertTextContains(seed.toString())

        typeInto(DiffusionStudioTags.PROMPT, " ")
        onNodeWithTag(DiffusionStudioTags.GENERATE).assertIsNotEnabled()
    }

    @Test
    fun aSizeTheModelRejectsIsExplainedAndSnapped() = runComposeUiTest {
        val fakes = FakeShowcase(
            generatorFactory = FakeImageGeneratorFactory {
                it.dimensionMultiple = 128
                it.activeDeviceName = "Fake GPU"
            },
        )
        showFakeShowcase(fakes, ShowcaseDestination.DIFFUSION_STUDIO)
        setSlider(DiffusionStudioTags.STEPS, 1f)
        click(DiffusionStudioTags.size(256))
        onNodeWithTag(DiffusionStudioTags.WIDTH).assertTextEquals("256")
        click("${DiffusionStudioTags.WIDTH}-inc")
        onNodeWithTag(DiffusionStudioTags.WIDTH).assertTextEquals("320")
        click(DiffusionStudioTags.GENERATE)

        // The engine rejects the size at once (DiffusionModelInfo.dimensionMultiple, #304); the screen explains it.
        waitForTag(DiffusionStudioTags.SIZE_PROBLEM)
        onNodeWithTag(DiffusionStudioTags.ERROR).assertTextContains("multiples of 128", substring = true)
        onNodeWithTag(DiffusionStudioTags.SIZE_PROBLEM)
            .assertTextEquals("This model needs width and height in multiples of 128 (DiffusionModelInfo.dimensionMultiple)")
        onNodeWithTag(DiffusionStudioTags.ACTIVE).assertTextEquals("Active: Metal on Fake GPU (GPU on) · sizes in multiples of 128")
        onNodeWithTag(DiffusionStudioTags.APPLIED_CONFIG).assertTextContains("device profile: no change", substring = true)
        onNodeWithTag(DiffusionStudioTags.GENERATE).assertIsNotEnabled()

        click(DiffusionStudioTags.SNAP_SIZE)
        onNodeWithTag(DiffusionStudioTags.WIDTH).assertTextEquals("384")
        onNodeWithTag(DiffusionStudioTags.SIZE_PROBLEM).assertDoesNotExist()
        click(DiffusionStudioTags.GENERATE)
        waitForTag(DiffusionStudioTags.IMAGE)
        onNodeWithTag(DiffusionStudioTags.IMAGE_INFO).assertTextContains("384×256", substring = true)

        onNodeWithTag(DiffusionStudioTags.DEVICE_PROFILE).assertIsOn()
        click(DiffusionStudioTags.DEVICE_PROFILE)
        onNodeWithTag(DiffusionStudioTags.DEVICE_PROFILE).assertIsOff()
    }

    /** The showcase with the upscaler catalog model installed (and [upscalers] opening it). */
    private fun withUpscaler(upscalers: FakeResultUpscalerFactory = FakeResultUpscalerFactory()): FakeShowcase {
        val upscaler = CatalogModel(
            id = "upscaler",
            displayName = "Test upscaler",
            kind = ModelKind.UPSCALER,
            source = CatalogSource.Direct("https://example.invalid/$UPSCALER_FILE"),
            fileName = UPSCALER_FILE,
            approxSizeBytes = 1000,
            license = "BSD-3-Clause",
        )
        val store = FakeModelStore().apply { files[UPSCALER_FILE] = 1000 }
        return FakeShowcase(store = store, catalog = TEST_CATALOG + upscaler, upscalerFactory = upscalers)
    }

    private fun androidx.compose.ui.test.ComposeUiTest.generate256() {
        setSlider(DiffusionStudioTags.STEPS, 1f)
        click(DiffusionStudioTags.size(256))
        click(DiffusionStudioTags.GENERATE)
        waitForTag(DiffusionStudioTags.IMAGE)
    }

    @Test
    fun upscaleShowsTileProgressAndExportsTheUpscaledImage() = runComposeUiTest {
        val gate = Channel<Unit>(Channel.UNLIMITED)
        val fakes = withUpscaler(FakeResultUpscalerFactory { it.tileGate = gate })
        showFakeShowcase(fakes, ShowcaseDestination.DIFFUSION_STUDIO)
        generate256()
        waitForTag(DiffusionStudioTags.UPSCALE)
        onNodeWithTag(DiffusionStudioTags.UPSCALE).performScrollTo().assertIsEnabled().assertTextEquals("Upscale ×4")
        onNodeWithTag(DiffusionStudioTags.UPSCALE_MODEL).assertTextEquals("Upscaler: $UPSCALER_FILE")

        click(DiffusionStudioTags.UPSCALE)
        waitForText(DiffusionStudioTags.PROGRESS_LABEL, "Upscaling tile 0 / 4")
        onNodeWithTag(DiffusionStudioTags.ACTIVITY).assertTextEquals("Upscaling…")
        onNodeWithTag(DiffusionStudioTags.CANCEL).performScrollTo().assertIsEnabled()
        onNodeWithTag(DiffusionStudioTags.GENERATE).assertIsNotEnabled()
        gate.trySend(Unit)
        waitForText(DiffusionStudioTags.PROGRESS_LABEL, "Upscaling tile 1 / 4 · 0.25 s/tile")
        repeat(3) { gate.trySend(Unit) }
        waitForText(DiffusionStudioTags.STATUS, "Upscaled to 1024x1024 (x4)")
        onNodeWithTag(DiffusionStudioTags.IMAGE_INFO).assertTextEquals("1024×1024 · seed 42 · 1 steps · CFG 7.0 · upscaled ×4")
        onNodeWithTag(DiffusionStudioTags.EXPORT_PATH).assertTextContains("/exports/kggml-diffusion-42-x4.png")

        click(DiffusionStudioTags.EXPORT)
        waitForText(DiffusionStudioTags.STATUS, "to /exports/kggml-diffusion-42-x4.png")
        val decoded = PngEncoderTest.decodeStoredPng(fakes.written.getValue("/exports/kggml-diffusion-42-x4.png"))
        assertEquals(1024, decoded.width)
        assertEquals(1024, decoded.height)
        assertTrue(decoded.pixels.contentEquals(fakeUpscaled(fakeImage(256, 256, 42), 4).pixels))
        assertEquals("/data/models/$UPSCALER_FILE", fakes.upscalerFactory.opened.single().modelPath)
    }

    @Test
    fun cancelStopsTheUpscale() = runComposeUiTest {
        val gate = Channel<Unit>(Channel.UNLIMITED)
        val fakes = withUpscaler(FakeResultUpscalerFactory { it.tileGate = gate })
        showFakeShowcase(fakes, ShowcaseDestination.DIFFUSION_STUDIO)
        generate256()
        click(DiffusionStudioTags.UPSCALE)
        gate.trySend(Unit)
        waitForText(DiffusionStudioTags.PROGRESS_LABEL, "Upscaling tile 1 / 4")
        click(DiffusionStudioTags.CANCEL)
        waitForText(DiffusionStudioTags.STATUS, "Cancelled at upscaling tile 1 / 4")
        onNodeWithTag(DiffusionStudioTags.IMAGE_INFO).assertTextEquals("256×256 · seed 42 · 1 steps · CFG 7.0")
        onNodeWithTag(DiffusionStudioTags.UPSCALE).performScrollTo().assertIsEnabled()
    }

    @Test
    fun upscaleIsOfferedOnlyWithAnInstalledUpscaler() = runComposeUiTest {
        val fakes = FakeShowcase()
        showFakeShowcase(fakes, ShowcaseDestination.DIFFUSION_STUDIO)
        generate256()
        onNodeWithTag(DiffusionStudioTags.EXPORT).performScrollTo()
        onNodeWithTag(DiffusionStudioTags.UPSCALE).assertDoesNotExist()
        assertTrue(fakes.upscalerFactory.opened.isEmpty())
    }

    private companion object {
        const val UPSCALER_FILE = "RealESRGAN_x4plus_anime_6B.pth"
    }
}
