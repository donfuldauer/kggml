package com.donfuldauer.kggml.diffusion

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.SerialDispatcherFactory
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import org.junit.jupiter.api.Assumptions.assumeTrue

/**
 * Step caches (#423) on the JVM: a full [DiffusionEngine] through the real JNI bridge, with stable-diffusion.cpp's real
 * sampler and caches around the fake model of the native test hooks.
 *
 * Skipped without the host builds; with `-Pkggml.requireNative=true` a missing library is a failure instead.
 */
class JvmNativeDiffusionCacheTest {
    private val requireNative = System.getProperty("kggml.test.requireNative").toBoolean()
    private val real: NativeDiffusionBridge by lazy { createPlatformDiffusionBridge() }
    private val request = DiffusionGenerationParams(prompt = "a cache", width = 64, height = 64, sampleSteps = 20, seed = 7)

    @BeforeTest
    fun requireNativeLibrary() {
        val present = System.getProperty("kggml.diffusion.native.path") != null
        if (requireNative) assertTrue(present, "-Pkggml.requireNative=true but the diffusion host build was not found")
        assumeTrue(present, "native diffusion host build not found; run kggml-diffusion/native/scripts/build-host.sh")
    }

    private fun requireHooks() {
        assertTrue(real.moduleVersion().isNotEmpty()) // loads the library
        val available = KggmlDiffusionJni.nativeTestHooksAvailable()
        if (requireNative) assertTrue(available, "-Pkggml.requireNative=true but the host build has no KGGML_DIFFUSION_TEST_HOOKS")
        assumeTrue(available, "host build without KGGML_DIFFUSION_TEST_HOOKS")
    }

    /** Contexts run stable-diffusion.cpp's real `generate_image()` on a fake UNet model. */
    private class ImageModelBridge(private val real: NativeDiffusionBridge) : NativeDiffusionBridge by real {
        override fun contextCreate(params: RawContextParams): RawHandleResult {
            val out = LongArray(1)
            return RawHandleResult(KggmlDiffusionJni.nativeTestContextCreateImageModel(out), out[0])
        }
    }

    private suspend fun imageModelEngine(): DiffusionEngine = DiffusionEngine.open(
        DiffusionModelFiles(modelPath = "/image-model.gguf"),
        BackendConfig.CPU,
        DiffusionEngineOptions(),
        DiffusionBridgeHolder { ImageModelBridge(real) },
        { setOf(ComputeBackend.CPU_ONLY) },
        SerialDispatcherFactory.Default,
    )

    @Test
    fun aStepCacheRunsFewerFullStepsAndNoneIsBitIdentical() = runTest(timeout = 120.seconds) {
        requireHooks()
        val engine = imageModelEngine()
        try {
            assertEquals(setOf(DiffusionCacheMode.UCACHE, DiffusionCacheMode.SPECTRUM), engine.modelInfo.supportedCacheModes)
            val full = assertIs<DiffusionEvent.Completed>(engine.generate(request).toList().last())
            assertEquals(0, full.cachedSteps)
            for (mode in engine.modelInfo.supportedCacheModes) {
                val cached = request.copy(cache = DiffusionCache(mode))
                val events = engine.generate(cached).toList()
                val completed = assertIs<DiffusionEvent.Completed>(events.last())
                assertTrue(completed.cachedSteps in 1 until 20, "$mode: ${completed.cachedSteps}")
                assertEquals((0..20).toList(), events.filterIsInstance<DiffusionEvent.Progress>().map { it.step }, "$mode")
                val batch = assertIs<DiffusionEvent.Completed>(engine.generate(cached.copy(count = 2)).toList().last())
                assertEquals(completed.image, batch.images.first(), "$mode")
                assertTrue(batch.cachedSteps > completed.cachedSteps, "$mode: ${batch.cachedSteps}")
                // The cache leaves nothing behind.
                assertEquals(full, engine.generate(request).toList().last(), "$mode")
            }
            val never = DiffusionCache(DiffusionCacheMode.UCACHE, threshold = 0f)
            assertEquals(full, engine.generate(request.copy(cache = never)).toList().last())
            // Every setting reaches the native sampler: a longer window and no warm-up skip more steps.
            val eager = DiffusionCacheTuning(spectrumWindow = 8, spectrumWarmupSteps = 0)
            val spectrum = DiffusionCache(DiffusionCacheMode.SPECTRUM, endFraction = 1f)
            fun cachedSteps(events: List<DiffusionEvent>) = assertIs<DiffusionEvent.Completed>(events.last()).cachedSteps
            val usual = cachedSteps(engine.generate(request.copy(cache = spectrum)).toList())
            val more = DiffusionCache(DiffusionCacheMode.SPECTRUM, endFraction = 1f, tuning = eager)
            assertTrue(cachedSteps(engine.generate(request.copy(cache = more)).toList()) > usual)
        } finally {
            engine.closeAndAwait() // the live-context counts of other tests in this JVM
        }
    }

    @Test
    fun badStepCachesAreTypedByTheNativeLayer() = runTest(timeout = 120.seconds) {
        requireHooks()
        val handle = LongArray(1)
        assertEquals(DiffusionStatus.OK, KggmlDiffusionJni.nativeTestContextCreateImageModel(handle))
        val ctx = handle[0]
        try {
            val raw = request.toRaw()
            val spectrum = DiffusionCache(DiffusionCacheMode.SPECTRUM).toRaw()
            val rejected = mapOf(
                DiffusionCache(DiffusionCacheMode.EASYCACHE).toRaw() to "does not support this model",
                spectrum.copy(mode = 4) to "cache mode 4",
                spectrum.copy(spectrumBlend = 2f) to "spectrum_blend",
                spectrum.copy(spectrumDegree = 0) to "spectrum_degree",
                spectrum.copy(spectrumRegularization = 0f) to "spectrum_regularization",
                spectrum.copy(spectrumWindow = 0) to "spectrum_window ",
                spectrum.copy(spectrumWindowGrowth = -1f) to "spectrum_window_growth",
                spectrum.copy(spectrumWarmupSteps = -1) to "spectrum_warmup_steps",
                spectrum.copy(endFraction = 2f) to "end_fraction",
                DiffusionCache(DiffusionCacheMode.UCACHE).toRaw().copy(startFraction = 1f) to "start_fraction",
                DiffusionCache(DiffusionCacheMode.UCACHE).toRaw().copy(errorDecay = 2f) to "error_decay",
                DiffusionCache(DiffusionCacheMode.UCACHE).toRaw().copy(threshold = Float.NaN) to "threshold",
            )
            for ((cache, reason) in rejected) {
                val status = real.generate(ctx, raw.copy(cache = cache), null).status
                val message = real.lastError()
                assertEquals(DiffusionStatus.INVALID_ARGUMENT, status, reason)
                assertTrue(reason in message, message)
            }
        } finally {
            real.contextFree(ctx)
        }
    }
}
