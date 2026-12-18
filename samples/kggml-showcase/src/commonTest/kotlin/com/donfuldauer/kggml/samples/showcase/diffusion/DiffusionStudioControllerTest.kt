package com.donfuldauer.kggml.samples.showcase.diffusion

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.ManualMemoryPressureObserver
import com.donfuldauer.kggml.core.MemoryPressureLevel
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.core.OutOfMemoryException
import com.donfuldauer.kggml.diffusion.DiffusionPhase
import com.donfuldauer.kggml.samples.showcase.models.DiffusionPreset
import com.donfuldauer.kggml.samples.showcase.models.ResidentModels
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest

@OptIn(ExperimentalCoroutinesApi::class)
class DiffusionStudioControllerTest {
    private class Harness(
        scope: TestScope,
        val factory: FakeImageGeneratorFactory = FakeImageGeneratorFactory(),
        val observer: ManualMemoryPressureObserver = ManualMemoryPressureObserver(),
        val writeFailure: Throwable? = null,
        modelPath: String = "/models/sd15.gguf",
        val upscalers: FakeResultUpscalerFactory = FakeResultUpscalerFactory(),
    ) {
        val written = LinkedHashMap<String, ByteArray>()
        val residents = ResidentModels(1L shl 40, observer)
        val controller = DiffusionStudioController(
            scope = CoroutineScope(StandardTestDispatcher(scope.testScheduler) + Job()),
            factory = factory,
            residents = residents,
            ioDispatcher = StandardTestDispatcher(scope.testScheduler),
            writeFile = { path, bytes ->
                writeFailure?.let { throw it }
                written[path] = bytes
            },
            exportDirectory = "/exports",
            initialModelPath = modelPath,
            random = Random(7),
            upscalerFactory = upscalers,
        )
        val state get() = controller.state.value
        val generator get() = factory.opened.last()
        val upscaler get() = upscalers.opened.last()
    }

    @Test
    fun choosingAModelAppliesItsPresetAndKeepsTheSettingsWithoutOne() = runTest {
        val h = Harness(this, modelPath = "")
        h.controller.setSteps(30)
        h.controller.setCfgScale(9f)
        h.controller.setSize(384)
        h.controller.useModel("/models/sd15.safetensors")
        assertEquals("/models/sd15.safetensors", h.state.modelPath)
        assertEquals(Triple(30, 9f, 384), Triple(h.state.steps, h.state.cfgScale, h.state.size), "no preset: settings kept")

        h.controller.useModel("/models/sd_turbo.gguf", DiffusionPreset(steps = 4, cfgScale = 1f, size = 512))
        assertEquals("/models/sd_turbo.gguf", h.state.modelPath)
        assertEquals(Triple(4, 1f, 512), Triple(h.state.steps, h.state.cfgScale, h.state.size))
        assertEquals("Settings for this model: 4 steps, CFG 1, 512x512", h.state.status)

        // The preset reaches the engine as generation parameters.
        h.controller.generate()
        advanceUntilIdle()
        val params = h.generator.requests.single()
        assertEquals(4, params.sampleSteps)
        assertEquals(1f, params.cfgScale)
        assertEquals(512, params.width)

        // Out-of-range presets are clamped like manual input.
        h.controller.useModel("/models/x.gguf", DiffusionPreset(steps = 500, cfgScale = 99f, size = 256))
        assertEquals(
            Triple(DiffusionStudioController.MAX_STEPS, DiffusionStudioController.MAX_CFG, 256),
            Triple(h.state.steps, h.state.cfgScale, h.state.size),
        )
    }

    @Test
    fun parametersAreClampedAndValidated() = runTest {
        val h = Harness(this, modelPath = "")
        assertFalse(h.state.canGenerate, "no model")
        h.controller.setModelPath("/m.gguf")
        assertTrue(h.state.canGenerate)
        h.controller.setSteps(0)
        assertEquals(1, h.state.steps)
        h.controller.setSteps(500)
        assertEquals(DiffusionStudioController.MAX_STEPS, h.state.steps)
        h.controller.setCfgScale(7.3f)
        assertEquals(7.5f, h.state.cfgScale)
        h.controller.setCfgScale(0f)
        assertEquals(1f, h.state.cfgScale)
        h.controller.setSeedText("12a3")
        assertEquals("123", h.state.seedText)
        h.controller.setSeedText("")
        assertFalse(h.state.canGenerate, "no seed")
        h.controller.setRandomSeed(true)
        assertTrue(h.state.canGenerate, "random seed needs no seed text")
        h.controller.setPrompt("   ")
        assertFalse(h.state.canGenerate)
    }

    @Test
    fun generationStreamsProgressThenShowsTheImage() = runTest {
        val gate = Channel<Unit>(Channel.UNLIMITED)
        val h = Harness(this, FakeImageGeneratorFactory { it.stepGate = gate })
        h.controller.setSteps(4)
        h.controller.setSize(256)
        h.controller.setCfgScale(5f)
        h.controller.setNegativePrompt("ugly")
        h.controller.generate()
        assertEquals(DiffusionActivity.LOADING_MODEL, h.state.activity)
        advanceUntilIdle()
        assertEquals(DiffusionActivity.GENERATING, h.state.activity)
        assertEquals(0, h.state.progress!!.step)
        gate.send(Unit)
        gate.send(Unit)
        advanceUntilIdle()
        assertEquals(GenerationProgress(com.donfuldauer.kggml.diffusion.DiffusionPhase.DENOISING, 2, 4, 0.5f), h.state.progress)
        assertEquals(0.5f, h.state.progress!!.fraction)
        assertNull(h.state.result)
        repeat(2) { gate.send(Unit) }
        advanceUntilIdle()
        assertEquals(DiffusionActivity.IDLE, h.state.activity)
        val result = assertNotNull(h.state.result)
        assertEquals(256, result.image.width)
        assertEquals(42, result.seed)
        val params = h.generator.requests.single()
        assertEquals(4, params.sampleSteps)
        assertEquals(5f, params.cfgScale)
        assertEquals("ugly", params.negativePrompt)
        assertEquals(42, params.seed)
        assertEquals("/exports/kggml-diffusion-42.png", h.state.exportPath)
        assertContains(h.state.status!!, "Generated 256x256 image (seed 42)")
        assertEquals(ComputeBackend.GPU_METAL, h.state.loadedBackend)
    }

    @OptIn(ExperimentalKggmlApi::class)
    @Test
    fun livePreviewsAreShownWhileDenoisingAndClearedAfterwards() = runTest {
        val gate = Channel<Unit>(Channel.UNLIMITED)
        val h = Harness(this, FakeImageGeneratorFactory { it.stepGate = gate })
        h.controller.setSteps(3)
        h.controller.setSize(256)
        assertTrue(h.state.livePreview, "live previews are on by default")
        h.controller.generate()
        advanceUntilIdle()
        assertNull(h.state.preview, "no preview before the first step")
        gate.send(Unit)
        advanceUntilIdle()
        val preview = assertNotNull(h.state.preview)
        assertEquals(1, preview.step)
        assertEquals(3, preview.totalSteps)
        assertContentEquals(fakeImage(256, 256, 1).pixels, preview.image.pixels)
        val requested = assertNotNull(h.generator.requests.single().preview)
        assertEquals(com.donfuldauer.kggml.diffusion.DiffusionPreviewMode.PROJECTION, requested.mode)
        assertEquals(1, requested.everySteps)
        repeat(2) { gate.send(Unit) }
        advanceUntilIdle()
        assertNull(h.state.preview, "the finished image replaces the preview")
        assertNotNull(h.state.result)

        h.controller.setLivePreview(false)
        h.controller.generate()
        repeat(3) { gate.send(Unit) }
        advanceUntilIdle()
        assertNull(h.generator.requests.last().preview, "no previews requested when switched off")
        assertNull(h.state.preview)
    }

    @Test
    fun sameSeedReusesTheEngineAndRandomSeedIsShown() = runTest {
        val h = Harness(this)
        h.controller.setSteps(2)
        h.controller.generate()
        advanceUntilIdle()
        h.controller.generate()
        advanceUntilIdle()
        assertEquals(1, h.factory.opened.size)
        assertEquals(listOf(42L, 42L), h.generator.requests.map { it.seed })
        assertContentEquals(h.state.result!!.image.pixels, fakeImage(512, 512, 42).pixels)

        h.controller.setRandomSeed(true)
        h.controller.generate()
        advanceUntilIdle()
        val seed = h.generator.requests.last().seed
        assertEquals(Random(7).nextLong(0, DiffusionStudioController.MAX_SEED + 1), seed)
        assertEquals(seed.toString(), h.state.seedText, "the chosen seed is shown for reproduction")
        h.controller.randomizeSeed()
        assertTrue(h.state.seedText != seed.toString())
    }

    @Test
    fun cancelStopsMidGeneration() = runTest {
        val gate = Channel<Unit>(Channel.UNLIMITED)
        val h = Harness(this, FakeImageGeneratorFactory { it.stepGate = gate })
        h.controller.setSteps(10)
        h.controller.generate()
        advanceUntilIdle()
        gate.send(Unit)
        advanceUntilIdle()
        assertTrue(h.state.canCancel)
        h.controller.cancel()
        advanceUntilIdle()
        assertEquals(DiffusionActivity.IDLE, h.state.activity)
        assertEquals("Cancelled at denoising step 1 / 10", h.state.status)
        assertNull(h.state.result)
        assertFalse(h.generator.closed, "the engine stays loaded after a cancelled generation")
    }

    @Test
    fun inBandAndLoadErrorsAreShown() = runTest {
        val h = Harness(
            this,
            FakeImageGeneratorFactory {
                it.failAtStep = 1
                it.failure = OutOfMemoryException("VRAM")
            },
        )
        h.controller.setSteps(3)
        h.controller.generate()
        advanceUntilIdle()
        assertContains(h.state.error!!, "OutOfMemoryException: VRAM")
        assertNull(h.state.result)

        val failing = Harness(this, FakeImageGeneratorFactory(failure = ModelLoadException("missing file")))
        failing.controller.generate()
        advanceUntilIdle()
        assertContains(failing.state.error!!, "ModelLoadException: missing file")
        assertEquals(DiffusionActivity.IDLE, failing.state.activity)
    }

    @Test
    fun invalidDimensionsAreRejectedBeforeLoading() = runTest {
        val h = Harness(this)
        h.controller.setSize(100)
        assertEquals("Width and height must be multiples of 8", h.state.sizeProblem)
        assertFalse(h.state.canGenerate)
        h.controller.generate()
        advanceUntilIdle()
        assertTrue(h.factory.opened.isEmpty())
        h.controller.setWidth(0)
        assertEquals("Width and height must be between 8 and ${DiffusionStudioController.MAX_SIZE}", h.state.sizeProblem)
        h.controller.setWidth(DiffusionStudioController.MAX_SIZE + 8)
        assertNotNull(h.state.sizeProblem)
    }

    @Test
    fun aSizeTheModelCannotProduceFailsAtOnceAndCanBeSnapped() = runTest {
        val h = Harness(this)
        h.controller.setSteps(1)
        h.controller.setWidth(200)
        h.controller.setHeight(320)
        assertNull(h.state.sizeProblem, "a multiple of 8: valid until the model says otherwise")
        assertNull(h.state.size, "not square")
        h.controller.generate()
        advanceUntilIdle()
        // The engine rejects it before any native work (DiffusionModelInfo.dimensionMultiple = 64, #304).
        assertContains(h.state.error!!, "IllegalArgumentException: width and height must be multiples of 64")
        assertTrue(h.generator.requests.isEmpty())
        assertEquals(64, h.state.dimensionMultiple)
        assertEquals(64, h.state.sizeMultiple)
        assertEquals("This model needs width and height in multiples of 64 (DiffusionModelInfo.dimensionMultiple)", h.state.sizeProblem)
        assertFalse(h.state.canGenerate)

        h.controller.snapSize()
        assertEquals(192 to 320, h.state.width to h.state.height)
        assertTrue(h.state.canGenerate)
        h.controller.generate()
        advanceUntilIdle()
        assertEquals(192 to 320, h.generator.requests.single().let { it.width to it.height })
        assertEquals(1, h.factory.opened.size, "the loaded engine is reused")

        // Another model may need another multiple: it is unknown again until that model loads.
        h.controller.setModelPath("/models/flux.gguf")
        assertNull(h.state.dimensionMultiple)
        assertEquals(8, h.state.sizeMultiple)
    }

    @Test
    fun aModelChosenWhileAnotherLoadsDoesNotInheritItsSizeMultiple() = runTest {
        val h = Harness(this)
        h.controller.setSteps(1)
        h.controller.generate()
        // Picked in the Model Manager while the first model still loads.
        h.controller.useModel("/models/flux.gguf")
        advanceUntilIdle()
        assertEquals(1, h.factory.opened.size)
        assertNull(h.state.dimensionMultiple, "64 belongs to the model that loaded, not to the one selected now")
        assertEquals(8, h.state.sizeMultiple)
    }

    @Test
    fun snappingRoundsToTheNearestMultipleWithinRange() {
        assertEquals(192, DiffusionStudioController.snapToMultiple(200, 64))
        assertEquals(256, DiffusionStudioController.snapToMultiple(224, 64))
        assertEquals(64, DiffusionStudioController.snapToMultiple(8, 64))
        assertEquals(DiffusionStudioController.MAX_SIZE, DiffusionStudioController.snapToMultiple(5000, 64))
        assertEquals(1008, DiffusionStudioController.snapToMultiple(1010, 16))
    }

    @OptIn(ExperimentalKggmlApi::class)
    @Test
    fun theDeviceProfileAndFallbackAreShownAndAChangedConfigurationAwaitsTheOldEngine() = runTest {
        val profile = BackendConfig(backend = ComputeBackend.GPU_VULKAN, useFlashAttention = false)
        val h = Harness(
            this,
            FakeImageGeneratorFactory {
                if (it.requested.useDeviceProfile) it.profileConfig = profile
                it.backendFallbackReason = "Vulkan backend failed the load-time warm-up; loaded on the CPU"
                it.activeDeviceName = "Adreno (TM) 730"
            },
        )
        h.controller.setSteps(1)
        h.controller.generate()
        advanceUntilIdle()
        val first = h.generator
        assertEquals(BackendConfig(), h.state.requestedConfig)
        assertEquals(profile, h.state.appliedConfig)
        assertEquals("Vulkan backend failed the load-time warm-up; loaded on the CPU", h.state.fallbackReason)
        assertEquals("Adreno (TM) 730", h.state.deviceName)

        h.controller.setUseDeviceProfile(false)
        h.controller.generate()
        advanceUntilIdle()
        assertTrue(first.awaitedClose, "the old engine's native memory is released before the next load")
        assertEquals(2, h.factory.opened.size)
        assertEquals(BackendConfig(useDeviceProfile = false), h.state.appliedConfig)
    }

    @Test
    fun backendChangeReloadsAndClosesTheOldEngine() = runTest {
        val h = Harness(this)
        h.controller.setSteps(1)
        h.controller.generate()
        advanceUntilIdle()
        val first = h.generator
        h.controller.setBackend(ComputeBackend.CPU_ONLY)
        h.controller.generate()
        advanceUntilIdle()
        assertTrue(first.closed)
        assertTrue(first.awaitedClose)
        assertEquals(ComputeBackend.CPU_ONLY, h.generator.config.backend)
        assertEquals(ComputeBackend.CPU_ONLY, h.state.loadedBackend)
        assertFalse(h.state.usesGpu)
    }

    @Test
    fun lowMemoryEvictsTheIdleEngine() = runTest {
        val h = Harness(this)
        h.controller.setSteps(1)
        h.controller.generate()
        advanceUntilIdle()
        h.observer.emit(MemoryPressureLevel.CRITICAL)
        assertTrue(h.generator.closed)
        h.controller.generate()
        advanceUntilIdle()
        assertEquals(2, h.factory.opened.size)
    }

    @Test
    fun exportWritesAValidPng() = runTest {
        val h = Harness(this)
        h.controller.setSteps(1)
        h.controller.setSize(256)
        h.controller.generate()
        advanceUntilIdle()
        assertTrue(h.state.canExport)
        h.controller.setExportPath("/exports/out.png")
        h.controller.export()
        assertEquals(DiffusionActivity.EXPORTING, h.state.activity)
        advanceUntilIdle()
        val png = h.written.getValue("/exports/out.png")
        assertContentEquals(PngEncoderTest.SIGNATURE, png.copyOf(8))
        assertContentEquals(fakeImage(256, 256, 42).pixels, PngEncoderTest.decodeStoredPng(png).pixels)
        assertContains(h.state.status!!, "Exported PNG")
        assertEquals(DiffusionActivity.IDLE, h.state.activity)
    }

    @Test
    fun exportFailureIsReported() = runTest {
        val h = Harness(this, writeFailure = IllegalStateException("read-only"))
        h.controller.setSteps(1)
        h.controller.generate()
        advanceUntilIdle()
        h.controller.export()
        advanceUntilIdle()
        assertContains(h.state.error!!, "Export failed: IllegalStateException: read-only")
    }

    @Test
    fun refineStartsFromTheCurrentResultWithTheChosenStrength() = runTest {
        val h = Harness(this)
        h.controller.setSteps(2)
        h.controller.setSize(256)
        assertFalse(h.state.canRefine, "nothing to refine yet")
        h.controller.refine()
        advanceUntilIdle()
        assertTrue(h.factory.opened.isEmpty())

        h.controller.generate()
        advanceUntilIdle()
        val first = assertNotNull(h.state.result)
        assertNull(first.refinedWithStrength)
        assertEquals(DiffusionStudioController.DEFAULT_REFINE_STRENGTH, h.state.refineStrength)
        h.controller.setRefineStrength(0.33f)
        assertEquals(0.35f, h.state.refineStrength, "rounded to 0.05")
        assertTrue(h.state.canRefine)
        h.controller.refine()
        advanceUntilIdle()
        val (init, strength) = h.generator.refines.single()
        assertTrue(init === first.image, "the current result itself is the init image (no copy, no file I/O)")
        assertEquals(0.35f, strength)
        assertEquals(1, h.factory.opened.size, "the loaded engine is reused")
        assertEquals(listOf(42L, 42L), h.generator.requests.map { it.seed }, "same seed controls")
        assertEquals(0.35f, h.state.result!!.refinedWithStrength)
        assertContains(h.state.status!!, "Refined 256x256 image (seed 42)")

        // A size other than the result's cannot start from it.
        h.controller.setSize(512)
        assertFalse(h.state.canRefine)
    }

    @Test
    fun refineStrengthIsClamped() {
        assertEquals(0.05f, DiffusionStudioController.normalizeStrength(0f))
        assertEquals(0.05f, DiffusionStudioController.normalizeStrength(-3f))
        assertEquals(1f, DiffusionStudioController.normalizeStrength(1.7f))
        assertEquals(0.5f, DiffusionStudioController.normalizeStrength(0.51f))
    }

    @OptIn(ExperimentalKggmlApi::class)
    @Test
    fun progressLabelsAndFractions() {
        assertEquals("Encoding VAE tile 1 / 3", GenerationProgress(DiffusionPhase.VAE_ENCODE_TILES, 1, 3, 0.1f).label)
        assertEquals("Decoding VAE tile 2 / 4", GenerationProgress(DiffusionPhase.VAE_TILES, 2, 4, 0.1f).label)
        assertEquals("Denoising step 3 / 20", GenerationProgress(DiffusionPhase.DENOISING, 3, 20, 0.1f).label)
        assertEquals(0f, GenerationProgress(DiffusionPhase.DENOISING, 0, 0, 0f).fraction, "no division by zero steps")
        assertEquals(0.25f, GenerationProgress(DiffusionPhase.VAE_TILES, 1, 4, 0f).fraction)
    }

    @Test
    fun negativeSeedTextIsNotASeed() {
        assertNull(DiffusionStudioState(seedText = "-1").seed)
        assertNull(DiffusionStudioState(seedText = "abc").seed)
        assertEquals(7L, DiffusionStudioState(seedText = " 7 ").seed)
        assertFalse(DiffusionStudioState(modelPath = "/m.gguf", seedText = "-1").canGenerate)
    }

    @Test
    fun exportFileNameIsJoinedToAnyExportDirectory() = runTest {
        fun exportPathFor(directory: String): String {
            val controller = DiffusionStudioController(
                scope = CoroutineScope(StandardTestDispatcher(testScheduler) + Job()),
                factory = FakeImageGeneratorFactory(),
                residents = ResidentModels(1L shl 40, ManualMemoryPressureObserver()),
                ioDispatcher = StandardTestDispatcher(testScheduler),
                writeFile = { _, _ -> },
                exportDirectory = directory,
                initialModelPath = "/models/sd15.gguf",
            )
            controller.setSteps(1)
            controller.setSeedText("9")
            controller.generate()
            advanceUntilIdle()
            return controller.state.value.exportPath
        }
        assertEquals("kggml-diffusion-9.png", exportPathFor(""))
        assertEquals("/exports/kggml-diffusion-9.png", exportPathFor("/exports/"))
        assertEquals("C:\\Users\\me\\Pictures\\kggml-diffusion-9.png", exportPathFor("C:\\Users\\me\\Pictures\\"))
        assertEquals("/sdcard/Pictures/kggml-diffusion-9.png", exportPathFor("/sdcard/Pictures"))
    }

    @Test
    fun defaultsHaveNoModel() = runTest {
        val controller = DiffusionStudioController(
            scope = CoroutineScope(StandardTestDispatcher(testScheduler) + Job()),
            factory = FakeImageGeneratorFactory(),
            residents = ResidentModels(1L shl 40, ManualMemoryPressureObserver()),
            ioDispatcher = StandardTestDispatcher(testScheduler),
            writeFile = { _, _ -> },
            exportDirectory = "/exports",
        )
        assertEquals("", controller.state.value.modelPath)
        assertFalse(controller.state.value.canGenerate)
        controller.setRandomSeed(true)
        controller.setModelPath("/m.gguf")
        controller.setSteps(1)
        controller.generate()
        advanceUntilIdle()
        val seed = controller.state.value.result!!.seed
        assertTrue(seed in 0..DiffusionStudioController.MAX_SEED, "a random seed from the default Random is in range")
    }

    @Test
    fun cancelWithNothingRunningDoesNothing() = runTest {
        val h = Harness(this)
        h.controller.cancel()
        advanceUntilIdle()
        assertNull(h.state.status)
        assertEquals(DiffusionActivity.IDLE, h.state.activity)
        assertTrue(h.factory.opened.isEmpty())
    }

    @Test
    fun cancelWhileTheEngineIsOpeningClosesTheOpenedEngine() = runTest {
        lateinit var h: Harness
        h = Harness(this, FakeImageGeneratorFactory { h.controller.cancel() })
        h.controller.generate()
        advanceUntilIdle()
        assertTrue(h.generator.closed, "the engine loaded under a cancelled job is closed, not leaked")
        assertTrue(h.residents.state.value.entries.isEmpty())
        // No step ran yet, so the status names no step.
        assertEquals("Cancelled", h.state.status)
        assertEquals(DiffusionActivity.IDLE, h.state.activity)
        assertNull(h.state.loadedBackend)
    }

    @Test
    fun exportNeedsAnImageAndAPath() = runTest {
        val h = Harness(this)
        h.controller.export() // no image yet
        assertEquals(DiffusionActivity.IDLE, h.state.activity)
        h.controller.setSteps(1)
        h.controller.generate()
        advanceUntilIdle()
        h.controller.setExportPath("  ")
        assertFalse(h.state.canExport)
        h.controller.export()
        advanceUntilIdle()
        assertTrue(h.written.isEmpty())
        assertEquals(DiffusionActivity.IDLE, h.state.activity)
    }

    @Test
    fun closeReleasesTheEngine() = runTest {
        val h = Harness(this)
        h.controller.setSteps(1)
        h.controller.generate()
        advanceUntilIdle()
        h.controller.close()
        assertTrue(h.generator.closed)
        h.controller.generate()
        advanceUntilIdle()
        assertEquals(1, h.factory.opened.size, "a closed controller does nothing")
    }

    /** Generates a 256x256 image in one step and offers the catalog's x4 upscaler. */
    private fun TestScope.generateWithUpscaler(h: Harness): GeneratedImage {
        h.controller.setSteps(1)
        h.controller.setSize(256)
        h.controller.generate()
        advanceUntilIdle()
        h.controller.setUpscalerChoices(listOf(UPSCALER))
        return assertNotNull(h.state.result)
    }

    @Test
    fun upscaleStreamsTileProgressAndReplacesTheResult() = runTest {
        val gate = Channel<Unit>(Channel.UNLIMITED)
        val h = Harness(this, upscalers = FakeResultUpscalerFactory { it.tileGate = gate })
        val generated = generateWithUpscaler(h)
        assertEquals(UPSCALER, h.state.upscalerPath)
        assertEquals(4, h.state.upscaleFactor, "the factor its file name states, before the model has loaded")
        assertTrue(h.state.canUpscale)

        h.controller.upscale()
        advanceUntilIdle()
        assertEquals(DiffusionActivity.UPSCALING, h.state.activity)
        assertEquals(UpscaleProgress(0, 4, 0f), h.state.upscaleProgress)
        assertTrue(h.state.canCancel)
        assertFalse(h.state.canGenerate)
        assertFalse(h.state.canUpscale)
        repeat(2) { gate.send(Unit) }
        advanceUntilIdle()
        assertEquals("Upscaling tile 2 / 4", h.state.upscaleProgress!!.label)
        assertEquals(0.5f, h.state.upscaleProgress!!.fraction)
        repeat(2) { gate.send(Unit) }
        advanceUntilIdle()

        assertTrue(h.upscaler.inputs.single() === generated.image, "the result itself is upscaled (no copy)")
        assertEquals(UPSCALER, h.upscaler.modelPath)
        val result = assertNotNull(h.state.result)
        assertEquals(fakeUpscaled(generated.image, 4), result.image)
        assertEquals(1024 to 1024, result.image.width to result.image.height)
        assertEquals(4, result.upscaledBy)
        assertEquals(generated.seed, result.seed, "the seed and settings stay with the image")
        assertEquals("Upscaled to 1024x1024 (x4)", h.state.status)
        assertEquals("/exports/kggml-diffusion-42-x4.png", h.state.exportPath)
        assertEquals(DiffusionActivity.IDLE, h.state.activity)
        assertTrue(h.residents.state.value.entries.any { it.key.startsWith("esrgan:$UPSCALER") }, "the upscaler is resident")

        // The existing export saves the upscaled image.
        h.controller.export()
        advanceUntilIdle()
        val png = PngEncoderTest.decodeStoredPng(h.written.getValue("/exports/kggml-diffusion-42-x4.png"))
        assertEquals(1024, png.width)
        assertContentEquals(result.image.pixels, png.pixels)
    }

    @Test
    fun theLoadedUpscalerDecidesTheFactorAndIsReused() = runTest {
        val h = Harness(this, upscalers = FakeResultUpscalerFactory { it.scale = 2 })
        generateWithUpscaler(h)
        h.controller.upscale()
        advanceUntilIdle()
        assertEquals(2, h.state.upscalerScale)
        assertEquals(2, h.state.upscaleFactor, "the model, not its file name, decides")
        assertEquals(512, h.state.result!!.image.width)
        h.controller.upscale()
        advanceUntilIdle()
        assertEquals(1, h.upscalers.opened.size, "the resident upscaler is reused")
        assertEquals(4, h.state.result!!.upscaledBy, "factors multiply")
        assertEquals("/exports/kggml-diffusion-42-x4.png", h.state.exportPath)
    }

    @Test
    fun cancelStopsTheUpscaleAndKeepsTheResult() = runTest {
        val gate = Channel<Unit>(Channel.UNLIMITED)
        val h = Harness(this, upscalers = FakeResultUpscalerFactory { it.tileGate = gate })
        val generated = generateWithUpscaler(h)
        h.controller.upscale()
        gate.send(Unit)
        advanceUntilIdle()
        h.controller.cancel()
        advanceUntilIdle()
        assertEquals("Cancelled at upscaling tile 1 / 4", h.state.status)
        assertEquals(DiffusionActivity.IDLE, h.state.activity)
        assertTrue(h.state.result!!.image === generated.image, "the result is unchanged")
        assertNull(h.state.result!!.upscaledBy)
        assertFalse(h.upscaler.closed, "the upscaler stays loaded")

        // A new upscale then works with the same upscaler.
        h.upscaler.tileGate = null
        h.controller.upscale()
        advanceUntilIdle()
        assertEquals(4, h.state.result!!.upscaledBy)
        assertEquals(1, h.upscalers.opened.size)
    }

    @Test
    fun upscaleErrorsAreReportedAndKeepTheResult() = runTest {
        val h = Harness(
            this,
            upscalers = FakeResultUpscalerFactory {
                it.failAtTile = 2
                it.failure = OutOfMemoryException("tile buffer")
            },
        )
        val generated = generateWithUpscaler(h)
        h.controller.upscale()
        advanceUntilIdle()
        assertEquals("Upscale failed: OutOfMemoryException: tile buffer", h.state.error)
        assertTrue(h.state.result!!.image === generated.image)
        assertEquals(DiffusionActivity.IDLE, h.state.activity)

        val loadFailure = Harness(this, upscalers = FakeResultUpscalerFactory(failure = ModelLoadException("not an ESRGAN model")))
        generateWithUpscaler(loadFailure)
        loadFailure.controller.upscale()
        advanceUntilIdle()
        assertContains(loadFailure.state.error!!, "Upscale failed: ModelLoadException: not an ESRGAN model")
        assertTrue(loadFailure.state.canUpscale, "it can be retried")
    }

    @Test
    fun upscaleIsUnavailableWithoutAnUpscalerModelOrAResult() = runTest {
        val h = Harness(this)
        h.controller.setUpscalerChoices(listOf(UPSCALER))
        assertFalse(h.state.canUpscale, "no result yet")
        h.controller.upscale()
        advanceUntilIdle()
        assertTrue(h.upscalers.opened.isEmpty())

        h.controller.setSteps(1)
        h.controller.generate()
        advanceUntilIdle()
        assertTrue(h.state.canUpscale)
        h.controller.setUpscalerChoices(emptyList())
        assertNull(h.state.upscalerPath, "the upscaler model was deleted: the action is hidden")
        assertFalse(h.state.canUpscale)
        h.controller.upscale()
        advanceUntilIdle()
        assertTrue(h.upscalers.opened.isEmpty())

        // Too large an input, or no upscaler factory at all.
        val big = GeneratedImage(fakeImage(DiffusionStudioController.MAX_UPSCALE_INPUT + 64, 64, 1), 1, "p", 1, 1f)
        assertFalse(DiffusionStudioState(upscalerPath = UPSCALER, result = big).canUpscale)
        assertTrue(DiffusionStudioState(upscalerPath = UPSCALER, result = big.copy(image = fakeImage(64, 64, 1))).canUpscale)
        val withoutUpscaler = DiffusionStudioController(
            scope = CoroutineScope(StandardTestDispatcher(testScheduler) + Job()),
            factory = FakeImageGeneratorFactory(),
            residents = ResidentModels(1L shl 40, ManualMemoryPressureObserver()),
            ioDispatcher = StandardTestDispatcher(testScheduler),
            writeFile = { _, _ -> },
            exportDirectory = "/exports",
        )
        withoutUpscaler.setUpscalerChoices(listOf(UPSCALER))
        withoutUpscaler.useUpscaler(UPSCALER)
        assertNull(withoutUpscaler.state.value.upscalerPath)
    }

    @Test
    fun theChosenUpscalerIsKeptWhileItIsInstalled() = runTest {
        val h = Harness(this)
        h.controller.setUpscalerChoices(listOf(UPSCALER, "/models/4x-UltraSharp.pth"))
        assertEquals(UPSCALER, h.state.upscalerPath, "the first installed one")
        h.controller.useUpscaler("/models/4x-UltraSharp.pth")
        h.controller.setUpscalerChoices(listOf(UPSCALER, "/models/4x-UltraSharp.pth", "/models/other.pth"))
        assertEquals("/models/4x-UltraSharp.pth", h.state.upscalerPath)
        assertEquals(4, h.state.upscaleFactor)
        h.controller.setUpscalerChoices(listOf("/models/other.pth"))
        assertEquals("/models/other.pth", h.state.upscalerPath)
        assertNull(h.state.upscaleFactor, "a name without a factor: the button says just \"Upscale\"")
    }

    @Test
    fun upscaleFactorFromTheFileName() {
        assertEquals(4, DiffusionStudioController.upscaleFactorFromName("/m/RealESRGAN_x4plus_anime_6B.pth"))
        assertEquals(4, DiffusionStudioController.upscaleFactorFromName("C:\\m\\4x-UltraSharp.pth"))
        assertEquals(2, DiffusionStudioController.upscaleFactorFromName("RealESRGAN_x2plus.pth"))
        assertEquals(4, DiffusionStudioController.upscaleFactorFromName("RRDB_ESRGAN_x4.pth"))
        assertNull(DiffusionStudioController.upscaleFactorFromName("/m/esrgan.pth"))
        assertNull(DiffusionStudioController.upscaleFactorFromName("/m/max4xyz.pth"))
    }

    @Test
    fun closeReleasesTheUpscaler() = runTest {
        val h = Harness(this)
        generateWithUpscaler(h)
        h.controller.upscale()
        advanceUntilIdle()
        h.controller.close()
        assertTrue(h.upscaler.closed)
        assertTrue(h.residents.state.value.entries.isEmpty())
    }

    private companion object {
        const val UPSCALER = "/data/models/RealESRGAN_x4plus_anime_6B.pth"
    }
}
