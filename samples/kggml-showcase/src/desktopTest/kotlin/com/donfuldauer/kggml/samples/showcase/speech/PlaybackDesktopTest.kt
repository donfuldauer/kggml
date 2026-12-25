package com.donfuldauer.kggml.samples.showcase.speech

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.test.Test
import kotlin.test.assertContentEquals

class PlaybackDesktopTest {
    @Test
    fun floatSamplesBecomeClampedLittleEndian16BitPcm() {
        val shorts = ByteBuffer.wrap(pcm16(floatArrayOf(0f, 1f, -1f, 0.5f, 2f, -2f))).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
        val expected = shortArrayOf(0, 32767, -32767, 16383, 32767, -32767)
        assertContentEquals(expected, ShortArray(shorts.remaining()).also { shorts.get(it) })
    }
}
