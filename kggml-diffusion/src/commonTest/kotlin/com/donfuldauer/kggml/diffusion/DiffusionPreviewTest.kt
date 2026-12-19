package com.donfuldauer.kggml.diffusion

import com.donfuldauer.kggml.core.InvalidInputException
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
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest

/** Live previews (#410) through [DiffusionEngine] on [FakeDiffusionBridge], and their option / event types. */
class DiffusionPreviewTest {
    private val params = DiffusionGenerationParams(prompt = "a lighthouse at dusk", width = 64, height = 32, sampleSteps = 6)

    @Test
    fun thePreviewOptionValidatesAndComparesByValue() {
        val preview = DiffusionPreview()
        assertEquals(DiffusionPreviewMode.PROJECTION, preview.mode)
        assertEquals(1, preview.everySteps)
        assertTrue(preview.denoised)
        assertEquals(DiffusionPreview(DiffusionPreviewMode.PROJECTION, 1, true), preview)
        assertEquals(preview.hashCode(), DiffusionPreview().hashCode())
        assertNotEquals(DiffusionPreview(everySteps = 2), preview)
        assertNotEquals(DiffusionPreview(DiffusionPreviewMode.VAE), preview)
        assertNotEquals(DiffusionPreview(denoised = false), preview)
        assertFalse(preview.equals("preview"))
        assertEquals(
            "DiffusionPreview(mode=TAESD, everySteps=3, denoised=false)",
            DiffusionPreview(DiffusionPreviewMode.TAESD, 3, false).toString(),
        )
        assertFailsWith<IllegalArgumentException> { DiffusionPreview(everySteps = 0) }
        assertFailsWith<IllegalArgumentException> { DiffusionPreview(everySteps = DiffusionGenerationParams.MAX_SAMPLE_STEPS + 1) }
        DiffusionPreview(everySteps = DiffusionGenerationParams.MAX_SAMPLE_STEPS)
        assertEquals(listOf(1, 2, 3), DiffusionPreviewMode.entries.map { it.nativeValue })
    }

    @Test
    fun thePreviewEventValidates() {
        val image = DiffusionImage(1, 1, 3, ByteArray(3))
        assertEquals(2, DiffusionEvent.Preview(2, 4, image).step)
        assertFailsWith<IllegalArgumentException> { DiffusionEvent.Preview(-1, 4, image) }
        assertFailsWith<IllegalArgumentException> { DiffusionEvent.Preview(1, -1, image) }
    }

    @Test
    fun previewSettingsReachTheRawRequest() {
        val none = params.toRaw()
        assertEquals(RawGenerateParams.PREVIEW_NONE, none.previewMode)
        assertEquals(1, none.previewInterval)
        assertFalse(none.previewNoisy)
        val raw = params.copy(preview = DiffusionPreview(DiffusionPreviewMode.VAE, everySteps = 5, denoised = false)).toRaw()
        assertEquals(3, raw.previewMode)
        assertEquals(5, raw.previewInterval)
        assertTrue(raw.previewNoisy)
        assertEquals(2, params.copy(preview = DiffusionPreview(DiffusionPreviewMode.TAESD)).toRaw().previewMode)
    }

    @Test
    fun noPreviewsByDefault() = runTest {
        val bridge = FakeDiffusionBridge()
        openTestEngine(bridge).use { engine ->
            val events = engine.generate(params).toList()
            assertTrue(events.none { it is DiffusionEvent.Preview })
            assertEquals(RawGenerateParams.PREVIEW_NONE, bridge.generates.items.single().params.previewMode)
        }
    }

    @Test
    fun previewsArriveBeforeTheirStepAtTheRequestedInterval() = runTest {
        val bridge = FakeDiffusionBridge()
        openTestEngine(bridge).use { engine ->
            val events = engine.generate(params.copy(preview = DiffusionPreview(everySteps = 2))).toList()
            val previews = events.filterIsInstance<DiffusionEvent.Preview>()
            // The fake runs on the engine thread; the collector may lag and miss older previews, never the newest.
            assertEquals(6, previews.last().step)
            assertTrue(previews.all { it.step in setOf(2, 4, 6) && it.totalSteps == 6 }, "$previews")
            previews.forEach { p ->
                assertEquals(64 to 32, p.image.width to p.image.height)
                assertContentEquals(FakeDiffusionBridge.previewPixels(64, 32, p.step), p.image.pixels)
                // Each preview comes before the progress point of its step.
                val at = events.indexOf(p)
                val progress = events.drop(at + 1).filterIsInstance<DiffusionEvent.Progress>().first()
                assertTrue(progress.step <= p.step, "preview of step ${p.step} came after progress ${progress.step}")
            }
            assertIs<DiffusionEvent.Completed>(events.last())
            // generateImage ignores previews.
            assertEquals(64, engine.generateImage(params.copy(preview = DiffusionPreview())).width)
        }
    }

    @Test
    fun aSlowCollectorGetsOnlyTheNewestPreview() = runTest {
        val finished = CompletableDeferred<Unit>()
        val bridge = FakeDiffusionBridge(onStep = { _, _, step -> if (step == 6) finished.complete(Unit) })
        openTestEngine(bridge).use { engine ->
            val events = mutableListOf<DiffusionEvent>()
            engine.generate(params.copy(preview = DiffusionPreview())).collect { event ->
                // Holds the collector on the first event until the sampler has produced all six previews.
                if (events.isEmpty()) finished.await()
                events += event
            }
            val previews = events.filterIsInstance<DiffusionEvent.Preview>()
            assertEquals(listOf(6), previews.map { it.step }, "older previews are dropped, not queued")
            assertEquals((0..6).toList(), events.filterIsInstance<DiffusionEvent.Progress>().map { it.step })
            assertIs<DiffusionEvent.Completed>(events.last())
        }
    }

    @Test
    fun taesdPreviewsNeedATaesdModel() = runTest {
        val taesd = params.copy(preview = DiffusionPreview(DiffusionPreviewMode.TAESD))
        val bridge = FakeDiffusionBridge()
        openTestEngine(bridge).use { engine ->
            val e = assertFailsWith<InvalidInputException> { engine.generate(taesd) }
            assertTrue("taesdPath" in e.message.orEmpty(), e.message)
            assertFailsWith<InvalidInputException> { engine.generateImage(taesd) }
            assertTrue(bridge.generates.items.isEmpty(), "rejected before any native work")
        }
        val withTaesd = FakeDiffusionBridge()
        val model = DiffusionModelFiles(modelPath = "/models/sd15.gguf", taesdPath = "/models/taesd.safetensors")
        openTestEngine(withTaesd, model = model).use { engine ->
            assertTrue(engine.generate(taesd).toList().any { it is DiffusionEvent.Preview })
            assertEquals(2, withTaesd.generates.items.single().params.previewMode)
        }
    }

    @Test
    fun previewTaesdOnlyMapsToTaePreviewOnlyWhenATaesdIsSet() = runTest {
        val model = DiffusionModelFiles(modelPath = "/models/sd15.gguf", taesdPath = "/models/taesd.safetensors")
        val cases = listOf(
            Triple(model, DiffusionEngineOptions(previewTaesdOnly = true), true),
            Triple(model, DiffusionEngineOptions(), false),
            Triple(DiffusionModelFiles(modelPath = "/models/sd15.gguf"), DiffusionEngineOptions(previewTaesdOnly = true), false),
        )
        for ((files, options, expected) in cases) {
            val bridge = FakeDiffusionBridge()
            openTestEngine(bridge, model = files, options = options).use { engine ->
                assertEquals(expected, bridge.creates.items.single().taePreviewOnly, "$files $options")
                assertSame(options, engine.options)
            }
        }
        assertFalse(DiffusionEngineOptions().previewTaesdOnly)
    }

    @Test
    fun theLatestPreviewSlotKeepsOnlyTheNewest() {
        val slot = LatestPreview()
        val image = DiffusionImage(1, 1, 3, ByteArray(3))
        assertNull(slot.take())
        assertTrue(slot.offer(DiffusionEvent.Preview(1, 3, image)), "an empty slot asks for a marker")
        assertFalse(slot.offer(DiffusionEvent.Preview(2, 3, image)), "a filled slot does not")
        assertEquals(2, slot.take()?.step)
        assertNull(slot.take(), "a stale marker finds nothing")
        assertTrue(slot.offer(DiffusionEvent.Preview(3, 3, image)))
        assertEquals(3, slot.take()?.step)
    }
}
