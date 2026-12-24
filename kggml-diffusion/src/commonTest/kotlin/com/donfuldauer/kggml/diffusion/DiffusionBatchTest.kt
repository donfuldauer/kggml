package com.donfuldauer.kggml.diffusion

import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.NativeFailureException
import com.donfuldauer.kggml.core.OutOfMemoryException
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertSame
import kotlin.test.assertTrue
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest

/** Several images per generation (`DiffusionGenerationParams.count`, #422) against the fake bridge. */
class DiffusionBatchTest {
    private val params = DiffusionGenerationParams(prompt = "a cat", width = 64, height = 64, sampleSteps = 2, seed = 10)

    private fun pixels(seed: Long) = FakeDiffusionBridge.gradient(64, 64, 3, seed)

    @Test
    fun countIsValidated() {
        assertEquals(1, params.count)
        assertEquals(1, params.toRaw().count)
        assertEquals(4, params.copy(count = 4).toRaw().count)
        assertEquals(16, params.copy(count = DiffusionGenerationParams.MAX_COUNT).count)
        for (bad in listOf(0, -1, DiffusionGenerationParams.MAX_COUNT + 1)) {
            assertFailsWith<IllegalArgumentException> { params.copy(count = bad) }
        }
        assertEquals(Long.MAX_VALUE, params.copy(seed = Long.MAX_VALUE).seed)
        assertEquals(2, params.copy(seed = Long.MAX_VALUE - 1, count = 2).count)
        assertFailsWith<IllegalArgumentException> { params.copy(seed = Long.MAX_VALUE, count = 2) }
    }

    @Test
    fun everyImageArrivesInOrderAndCompletedHasThemAll() = runTest {
        val fake = FakeDiffusionBridge(vaeTiles = 1)
        openTestEngine(fake).use { engine ->
            val events = engine.generate(params.copy(count = 3)).toList()
            val ready = events.filterIsInstance<DiffusionEvent.ImageReady>()
            assertEquals(listOf(0 to 10L, 1 to 11L, 2 to 12L), ready.map { it.index to it.seed })
            ready.forEach { assertContentEquals(pixels(it.seed), it.image.pixels) }
            val completed = assertIs<DiffusionEvent.Completed>(events.last())
            assertEquals(3, completed.images.size)
            completed.images.zip(ready).forEach { (image, event) -> assertSame(event.image, image) }
            assertSame(completed.images.first(), completed.image)

            val points = events.filterIsInstance<DiffusionEvent.Progress>().map { Triple(it.phase, it.imageIndex, it.step) }
            val denoising = (0..2).flatMap { image -> (0..2).map { Triple(DiffusionPhase.DENOISING, image, it) } }
            val decoding = (0..2).flatMap { image -> (0..1).map { Triple(DiffusionPhase.VAE_TILES, image, it) } }
            assertEquals(denoising + decoding, points)
            // Image 0 is there before the decode of image 1 starts.
            val decodeOfImage1 = events.indexOfFirst {
                it is DiffusionEvent.Progress && it.phase == DiffusionPhase.VAE_TILES && it.imageIndex == 1
            }
            assertTrue(events.indexOf(ready.first()) < decodeOfImage1)
        }
        assertEquals(3, fake.imagesFreed.load())
    }

    @Test
    fun aSingleImageHasNoImageReadyEvent() = runTest {
        openTestEngine(FakeDiffusionBridge()).use { engine ->
            val events = engine.generate(params).toList()
            assertTrue(events.none { it is DiffusionEvent.ImageReady })
            val completed = assertIs<DiffusionEvent.Completed>(events.last())
            assertEquals(listOf(completed.image), completed.images)
            assertTrue(events.filterIsInstance<DiffusionEvent.Progress>().all { it.imageIndex == 0 })
        }
    }

    @Test
    fun generateImagesReturnsTheBatchAndGenerateImageOnlyOne() = runTest {
        val fake = FakeDiffusionBridge()
        openTestEngine(fake, options = DiffusionEngineOptions(imageToImage = true)).use { engine ->
            var points = 0
            val images = engine.generateImages(params.copy(count = 2)) { points++ }
            assertEquals(6, points)
            assertContentEquals(pixels(10), images[0].pixels)
            assertContentEquals(pixels(11), images[1].pixels)
            assertEquals(1, engine.generateImages(params).size)

            val init = DiffusionImageToImageParams(DiffusionImage(64, 64, 3, ByteArray(64 * 64 * 3)))
            assertEquals(2, engine.generateImages(params.copy(count = 2), init).size)
            assertNotNull(fake.generates.items.last().params.initImage)

            assertContentEquals(pixels(10), engine.generateImage(params.copy(count = 4)).pixels)
            assertEquals(1, fake.generates.items.last().params.count)
            assertContentEquals(pixels(10), engine.generateImage(params.copy(count = 4), init).pixels)
            assertEquals(1, fake.generates.items.last().params.count)
        }
    }

    @Test
    fun imagesBeforeAFailureAreDeliveredAndTheFlowEndsWithTheError() = runTest {
        val fake = FakeDiffusionBridge(generateStatus = DiffusionStatus.OUT_OF_MEMORY, deliveredImages = 1)
        openTestEngine(fake).use { engine ->
            val events = engine.generate(params.copy(count = 2)).toList()
            assertEquals(1, events.count { it is DiffusionEvent.ImageReady })
            assertIs<OutOfMemoryException>(assertIs<DiffusionEvent.Error>(events.last()).exception)
            assertFailsWith<OutOfMemoryException> { engine.generateImages(params.copy(count = 2)) }
        }
    }

    @Test
    fun anAbortDuringTheSecondImageCancelsTheBatch() = runTest {
        var points = 0
        val fake = FakeDiffusionBridge(onStep = { bridge, context, _ -> if (++points == 5) bridge.requestAbort(context) })
        openTestEngine(fake).use { engine ->
            val events = engine.generate(params.copy(count = 3)).toList()
            assertIs<InferenceCancelledException>(assertIs<DiffusionEvent.Error>(events.last()).exception)
            assertEquals(1, events.filterIsInstance<DiffusionEvent.Progress>().last().imageIndex)
        }
    }

    @Test
    fun missingOrMalformedImagesAreNativeFailures() = runTest {
        val fake = FakeDiffusionBridge(deliveredImages = 1)
        openTestEngine(fake).use { engine ->
            val missing = assertFailsWith<NativeFailureException> { engine.generateImages(params.copy(count = 2)) }
            assertTrue("1 of 2 images" in missing.message.orEmpty(), missing.message)

            fake.deliveredImages = null
            fake.imageDims = { Triple(32, 32, 3) }
            val wrongSize = assertFailsWith<NativeFailureException> { engine.generateImages(params.copy(count = 2)) }
            assertTrue("32x32x3" in wrongSize.message.orEmpty(), wrongSize.message)

            fake.imageDims = { Triple(64, 64, 1) }
            val malformed = assertFailsWith<NativeFailureException> { engine.generateImages(params.copy(count = 2)) }
            assertTrue("invalid image" in malformed.message.orEmpty(), malformed.message)
        }
    }

    @Test
    fun previewsNameTheirImage() = runTest {
        openTestEngine(FakeDiffusionBridge()).use { engine ->
            val request = params.copy(count = 2, preview = DiffusionPreview())
            val previews = engine.generate(request).toList().filterIsInstance<DiffusionEvent.Preview>()
            assertEquals(1, previews.last().imageIndex)
        }
    }

    @Test
    fun theTrackerKeepsTheSameStepOfAnotherImage() {
        val tracker = DiffusionProgressTracker()
        assertEquals(0, tracker.onProgress(DiffusionNativePhase.DENOISING, 1, 1, 0f, 0)!!.imageIndex)
        assertNull(tracker.onProgress(DiffusionNativePhase.DENOISING, 1, 1, 0f, 0))
        assertEquals(1, tracker.onProgress(DiffusionNativePhase.DENOISING, 1, 1, 0f, 1)!!.imageIndex)
        assertEquals(0, tracker.onProgress(DiffusionNativePhase.VAE_DECODE, 1, 1, 0f, -1)!!.imageIndex)
    }
}
