package com.donfuldauer.kggml.diffusion

import com.donfuldauer.kggml.core.InvalidInputException
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNotEquals
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest

/** Step caches (#423) through [DiffusionEngine] on [FakeDiffusionBridge]. */
class DiffusionCacheTest {
    private val params = DiffusionGenerationParams(prompt = "a cache", width = 64, height = 32, sampleSteps = 10)

    private fun invalid(vararg needles: String, block: () -> Unit) {
        val e = assertFailsWith<IllegalArgumentException> { block() }
        for (needle in needles) assertTrue(needle in e.message!!, e.message)
    }

    @Test
    fun everyModeHasItsDefaults() {
        for (mode in DiffusionCacheMode.entries) {
            val raw = DiffusionCache(mode).toRaw()
            assertEquals(RawStepCache(mode.nativeValue, -1f, 0.15f, -1f, 1f, true, true, 0.4f, 3, 1f, 2, 0.5f, 4), raw)
        }
        assertEquals(listOf(1, 2, 3, 6), DiffusionCacheMode.entries.map { it.nativeValue })
    }

    @Test
    fun theSettingsReachTheRawRequest() {
        assertNull(params.cache)
        assertNull(params.toRaw().cache)
        val uCache = DiffusionCache(DiffusionCacheMode.UCACHE, 0.5f, 0.1f, 0.8f, DiffusionCacheTuning(0.9f, false, false))
        assertEquals(
            RawStepCache(2, 0.5f, 0.1f, 0.8f, 0.9f, false, false, 0.4f, 3, 1f, 2, 0.5f, 4),
            params.copy(cache = uCache).toRaw().cache,
        )
        val tuning = DiffusionCacheTuning(
            spectrumBlend = 0.2f,
            spectrumDegree = 4,
            spectrumRegularization = 2f,
            spectrumWindow = 3,
            spectrumWindowGrowth = 1f,
            spectrumWarmupSteps = 5,
        )
        assertEquals(
            RawStepCache(6, -1f, 0.15f, 0.7f, 1f, true, true, 0.2f, 4, 2f, 3, 1f, 5),
            DiffusionCache(DiffusionCacheMode.SPECTRUM, endFraction = 0.7f, tuning = tuning).toRaw(),
        )
    }

    @Test
    fun settingsOutOfRangeAreRejected() {
        for (threshold in listOf(-0.1f, Float.NaN, Float.POSITIVE_INFINITY)) {
            invalid("threshold") { DiffusionCache(DiffusionCacheMode.UCACHE, threshold = threshold) }
        }
        for (end in listOf(0f, 1.1f, Float.NaN)) {
            invalid("endFraction") { DiffusionCache(DiffusionCacheMode.SPECTRUM, endFraction = end) }
        }
        for (start in listOf(-0.1f, 0.95f, Float.NaN)) {
            invalid("startFraction") { DiffusionCache(DiffusionCacheMode.EASYCACHE, startFraction = start) }
        }
        invalid("startFraction", "0.15") { DiffusionCache(DiffusionCacheMode.UCACHE, endFraction = 0.1f) }
        assertEquals(0f, DiffusionCache(DiffusionCacheMode.UCACHE, threshold = 0f, startFraction = 0f, endFraction = 1f).startFraction)
        invalid("errorDecay") { DiffusionCacheTuning(errorDecay = 1.1f) }
        invalid("spectrumBlend") { DiffusionCacheTuning(spectrumBlend = Float.NaN) }
        invalid("spectrumDegree") { DiffusionCacheTuning(spectrumDegree = 9) }
        invalid("spectrumRegularization") { DiffusionCacheTuning(spectrumRegularization = 0f) }
        invalid("spectrumRegularization") { DiffusionCacheTuning(spectrumRegularization = Float.POSITIVE_INFINITY) }
        invalid("spectrumWindow ") { DiffusionCacheTuning(spectrumWindow = 0) }
        invalid("spectrumWindowGrowth") { DiffusionCacheTuning(spectrumWindowGrowth = -1f) }
        invalid("spectrumWarmupSteps") { DiffusionCacheTuning(spectrumWarmupSteps = -1) }
    }

    @Test
    fun settingsTheModeDoesNotUseAreRejected() {
        invalid("SPECTRUM", "threshold") { DiffusionCache(DiffusionCacheMode.SPECTRUM, threshold = 0.1f) }
        invalid("SPECTRUM", "startFraction") { DiffusionCache(DiffusionCacheMode.SPECTRUM, startFraction = 0.1f) }
        invalid("DBCACHE", "startFraction") { DiffusionCache(DiffusionCacheMode.DBCACHE, startFraction = 0.1f) }
        invalid("DBCACHE", "endFraction") { DiffusionCache(DiffusionCacheMode.DBCACHE, endFraction = 0.9f) }
        val uCache = DiffusionCacheTuning(errorDecay = 0.5f)
        val spectrum = DiffusionCacheTuning(spectrumWindow = 3)
        assertEquals(uCache, DiffusionCache(DiffusionCacheMode.UCACHE, tuning = uCache).tuning)
        assertEquals(spectrum, DiffusionCache(DiffusionCacheMode.SPECTRUM, tuning = spectrum).tuning)
        invalid("EASYCACHE", "UCACHE tuning") { DiffusionCache(DiffusionCacheMode.EASYCACHE, tuning = uCache) }
        invalid("SPECTRUM", "UCACHE tuning") { DiffusionCache(DiffusionCacheMode.SPECTRUM, tuning = uCache) }
        invalid("UCACHE", "SPECTRUM tuning") { DiffusionCache(DiffusionCacheMode.UCACHE, tuning = spectrum) }
    }

    @Test
    fun cachesCompareByValue() {
        val cache = DiffusionCache(DiffusionCacheMode.UCACHE, threshold = 0.5f)
        val equal = DiffusionCache(DiffusionCacheMode.UCACHE, threshold = 0.5f)
        assertEquals(equal, cache)
        assertEquals(equal.hashCode(), cache.hashCode())
        assertNotEquals(DiffusionCache(DiffusionCacheMode.UCACHE), cache)
        assertNotEquals(DiffusionCache(DiffusionCacheMode.EASYCACHE, threshold = 0.5f), cache)
        assertNotEquals(DiffusionCache(DiffusionCacheMode.UCACHE, 0.5f, tuning = DiffusionCacheTuning(0.5f)), cache)
        assertFalse(cache.equals("cache"))
        assertFalse(cache.tuning.equals("tuning"))
        assertNotEquals(DiffusionCacheTuning(spectrumDegree = 2), DiffusionCacheTuning())
        assertEquals(DiffusionCacheTuning().hashCode(), cache.tuning.hashCode())
        assertTrue("mode=UCACHE, threshold=0.5, startFraction=null" in cache.toString(), cache.toString())
        assertTrue("spectrumWarmupSteps=4" in cache.toString(), cache.toString())
    }

    @Test
    fun aCompletedGenerationReportsItsCachedSteps() = runTest {
        val bridge = FakeDiffusionBridge()
        openTestEngine(bridge).use { engine ->
            assertEquals(setOf(DiffusionCacheMode.UCACHE, DiffusionCacheMode.SPECTRUM), engine.modelInfo.supportedCacheModes)
            val cached = params.copy(cache = DiffusionCache(DiffusionCacheMode.SPECTRUM))
            assertEquals(5, assertIs<DiffusionEvent.Completed>(engine.generate(cached).toList().last()).cachedSteps)
            assertEquals(10, assertIs<DiffusionEvent.Completed>(engine.generate(cached.copy(count = 2)).toList().last()).cachedSteps)
            assertEquals(0, assertIs<DiffusionEvent.Completed>(engine.generate(params).toList().last()).cachedSteps)
            assertEquals(listOf(6, 6, null), bridge.generates.items.map { it.params.cache?.mode })
        }
    }

    @Test
    fun aCacheTheModelOrTheSamplerDoesNotSupportIsInvalidInputBeforeAnyNativeWork() = runTest {
        val unet = FakeDiffusionBridge()
        openTestEngine(unet, options = DiffusionEngineOptions(imageToImage = true)).use { engine ->
            val request = params.copy(cache = DiffusionCache(DiffusionCacheMode.EASYCACHE))
            val e = assertFailsWith<InvalidInputException> { engine.generate(request) }
            assertTrue("EASYCACHE" in e.message!! && "UCACHE, SPECTRUM" in e.message!!, e.message)
            val init = DiffusionImageToImageParams(DiffusionImage(64, 32, 3, ByteArray(64 * 32 * 3)))
            assertFailsWith<InvalidInputException> { engine.generate(request, init) }
            assertFailsWith<InvalidInputException> { engine.generateImage(request) }
            for (sampler in listOf(DiffusionSampler.EULER_CFG_PP, DiffusionSampler.EULER_A_CFG_PP)) {
                val spectrum = params.copy(cache = DiffusionCache(DiffusionCacheMode.SPECTRUM), sampler = sampler)
                val rejected = assertFailsWith<InvalidInputException> { engine.generate(spectrum) }
                assertTrue(sampler.name in rejected.message!!, rejected.message)
            }
            assertTrue(unet.generates.items.isEmpty())
            val uCache = params.copy(cache = DiffusionCache(DiffusionCacheMode.UCACHE), sampler = DiffusionSampler.EULER_CFG_PP)
            assertIs<DiffusionEvent.Completed>(engine.generate(uCache).toList().last())
        }
        openTestEngine(FakeDiffusionBridge(cacheModes = 0)).use { engine ->
            assertTrue(engine.modelInfo.supportedCacheModes.isEmpty())
            for (mode in DiffusionCacheMode.entries) {
                assertFailsWith<InvalidInputException> { engine.generate(params.copy(cache = DiffusionCache(mode))) }
            }
        }
    }
}
