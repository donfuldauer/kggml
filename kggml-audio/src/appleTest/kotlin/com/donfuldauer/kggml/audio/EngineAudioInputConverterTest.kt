package com.donfuldauer.kggml.audio

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.get
import kotlinx.cinterop.set
import platform.AVFAudio.AVAudioFormat
import platform.AVFAudio.AVAudioPCMBuffer

/** The conversion of tap buffers to the requested format; it needs no microphone. */
@OptIn(ExperimentalForeignApi::class)
class EngineAudioInputConverterTest {
    /** [samples] holds one constant value per channel. */
    private fun convert(samples: List<Float>, targetChannels: UInt): FloatArray {
        val hardware = AVAudioFormat(standardFormatWithSampleRate = RATE, channels = samples.size.toUInt())
        val target = AVAudioFormat(standardFormatWithSampleRate = RATE, channels = targetChannels)
        val buffer = AVAudioPCMBuffer(pCMFormat = hardware, frameCapacity = FRAMES)
        buffer.frameLength = FRAMES
        samples.forEachIndexed { c, value ->
            val channel = buffer.floatChannelData!![c]!!
            for (i in 0 until FRAMES.toInt()) channel[i] = value
        }
        return EngineAudioInput.convert(EngineAudioInput.converterOf(hardware, target), buffer, target)
    }

    @Test
    fun stereoInputIsMixedToMonoInsteadOfLosingTheSecondChannel() {
        val onlySecond = convert(listOf(0f, 0.5f), 1u) // a voice on the second channel only (#527)
        assertEquals(FRAMES.toInt(), onlySecond.size)
        assertTrue(onlySecond.all { it > 0.2f }, "the second channel is heard: ${onlySecond[0]}")
        assertEquals(convert(listOf(0.5f, 0f), 1u)[0], onlySecond[0], TOLERANCE)
    }

    @Test
    fun equalChannelsKeepTheirLevelWhenMixed() {
        assertTrue(convert(listOf(0.5f, 0.5f), 1u).all { it in 0.5f - TOLERANCE..0.5f + TOLERANCE })
    }

    @Test
    fun monoInputFillsBothChannelsOfStereoOutput() {
        val stereo = convert(listOf(0.5f), 2u)
        assertEquals(2 * FRAMES.toInt(), stereo.size)
        assertTrue(stereo.all { it in 0.5f - TOLERANCE..0.5f + TOLERANCE })
    }

    private companion object {
        const val RATE = 16_000.0
        const val FRAMES = 160u
        const val TOLERANCE = 1e-3f
    }
}
