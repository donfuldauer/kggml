package com.donfuldauer.kggml.upscaler

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotEquals

/** Validation of [ImageUpscalerOptions], [UpscalerImage] and [UpscaleEvent.Progress] (#292). */
class UpscalerTypesTest {
    @Test
    fun optionsAcceptNoTilingAndTheTileRange() {
        assertEquals(ImageUpscalerOptions.DEFAULT_TILE_SIZE, ImageUpscalerOptions().tileSize)
        for (tile in listOf(ImageUpscalerOptions.NO_TILING, ImageUpscalerOptions.MIN_TILE_SIZE, 512, ImageUpscalerOptions.MAX_TILE_SIZE)) {
            assertEquals(tile, ImageUpscalerOptions(tileSize = tile).tileSize)
        }
        for (tile in listOf(-1, 1, ImageUpscalerOptions.MIN_TILE_SIZE - 1, ImageUpscalerOptions.MAX_TILE_SIZE + 1)) {
            assertFailsWith<IllegalArgumentException> { ImageUpscalerOptions(tileSize = tile) }
        }
        assertFailsWith<IllegalArgumentException> { ImageUpscalerOptions(gpuDevice = -1) }
    }

    @Test
    fun imagesAreRgbOfTheRightSize() {
        val image = UpscalerImage(2, 3, ByteArray(18))
        assertEquals(15, image.offsetOf(1, 2))
        assertFailsWith<IllegalArgumentException> { image.offsetOf(2, 0) }
        assertFailsWith<IllegalArgumentException> { UpscalerImage(0, 3, ByteArray(0)) }
        val rgba = assertFailsWith<IllegalArgumentException> { UpscalerImage(2, 3, ByteArray(24)) }
        assertEquals(true, rgba.message?.contains("alpha"))
        assertEquals("UpscalerImage(2x3)", image.toString())
        assertEquals(image, UpscalerImage(2, 3, ByteArray(18)))
        assertEquals(image.hashCode(), UpscalerImage(2, 3, ByteArray(18)).hashCode())
        assertNotEquals(image, UpscalerImage(3, 2, ByteArray(18)))
    }

    @Test
    fun progressIsWithinItsTotal() {
        assertEquals(2, UpscaleEvent.Progress(2, 4, 0f).tile)
        assertFailsWith<IllegalArgumentException> { UpscaleEvent.Progress(5, 4, 0f) }
        assertFailsWith<IllegalArgumentException> { UpscaleEvent.Progress(0, -1, 0f) }
    }
}
