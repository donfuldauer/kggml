package com.donfuldauer.kggml.audio

import kotlinx.cinterop.BetaInteropApi
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.LongVar
import kotlinx.cinterop.ObjCObjectVar
import kotlinx.cinterop.alloc
import kotlinx.cinterop.get
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.pointed
import kotlinx.cinterop.ptr
import kotlinx.cinterop.reinterpret
import kotlinx.cinterop.value
import platform.AVFAudio.AVAudioConverter
import platform.AVFAudio.AVAudioEngine
import platform.AVFAudio.AVAudioEngineConfigurationChangeNotification
import platform.AVFAudio.AVAudioFormat
import platform.AVFAudio.AVAudioPCMBuffer
import platform.Foundation.NSError
import platform.Foundation.NSNotificationCenter
import platform.Foundation.NSOperationQueue
import platform.darwin.NSObjectProtocol

internal actual fun platformMicrophone(): PlatformMicrophone = TapMicrophone(appleSessionControl(), EngineAudioInput())

/** This Apple platform's audio session: `AVAudioSession` on iOS, none on macOS. */
internal expect fun appleSessionControl(): AudioSessionControl

/**
 * An `AVAudioEngine` input-node tap at the hardware format, converted by an `AVAudioConverter` to the requested
 * format. [start] makes a new engine, tap and converter for the current hardware format, so a restart after a
 * configuration change (a route change: speaker, headset, Bluetooth HFP) follows the new hardware format, and no
 * capture ever starts an engine that a media services reset has orphaned.
 */
@OptIn(ExperimentalForeignApi::class, BetaInteropApi::class) // NSError out-parameters, ObjC blocks.
internal class EngineAudioInput : AudioInput {
    private var engine: AVAudioEngine? = null
    private var configurationObserver: NSObjectProtocol? = null

    override fun start(format: CaptureFormat, tapMs: Int, listener: AudioInputListener) {
        val engine = AVAudioEngine().also { this.engine = it }
        val input = engine.inputNode
        val hardware = input.outputFormatForBus(BUS)
        if (hardware.sampleRate <= 0.0 || hardware.channelCount == 0u) {
            throw AudioCaptureException(
                AudioCaptureException.Reason.DEVICE_LOST,
                "No audio input is available (no microphone on the current route)",
            )
        }
        val target = AVAudioFormat(
            standardFormatWithSampleRate = format.sampleRate.toDouble(),
            channels = format.channels.toUInt(),
        )
        val converter = converterOf(hardware, target)
        val tapFrames = (hardware.sampleRate * tapMs / MILLIS_PER_SECOND).toUInt().coerceAtLeast(1u)
        input.installTapOnBus(BUS, tapFrames, null) { buffer, _ ->
            if (buffer != null) {
                try {
                    listener.onSamples(convert(converter, buffer, target))
                } catch (
                    @Suppress("TooGenericExceptionCaught") e: Throwable, // Never let it unwind into the audio thread.
                ) {
                    listener.onError(e)
                }
            }
        }
        configurationObserver = NSNotificationCenter.defaultCenter.addObserverForName(
            AVAudioEngineConfigurationChangeNotification,
            engine,
            null as NSOperationQueue?,
        ) { _ -> listener.onConfigurationChange() }
        engine.prepare()
        memScoped {
            val error = alloc<ObjCObjectVar<NSError?>>()
            if (!engine.startAndReturnError(error.ptr)) {
                stop()
                throw AudioCaptureException(
                    AudioCaptureException.Reason.UNAVAILABLE,
                    "AVAudioEngine did not start: ${error.value?.localizedDescription}",
                )
            }
        }
    }

    override fun stop() {
        configurationObserver?.let { NSNotificationCenter.defaultCenter.removeObserver(it) }
        configurationObserver = null
        engine?.run {
            inputNode.removeTapOnBus(BUS)
            stop()
        }
        engine = null
    }

    override fun abandon() {
        configurationObserver?.let { NSNotificationCenter.defaultCenter.removeObserver(it) }
        configurationObserver = null
        engine = null // orphaned: nothing may be called on it any more
    }

    internal companion object {
        private const val BUS = 0uL
        private const val MILLIS_PER_SECOND = 1_000

        // AVAudioConverterInputStatus raw values (NSInteger), written through a reinterpreted pointer.
        private const val INPUT_HAVE_DATA = 0L
        private const val INPUT_NO_DATA_NOW = 1L

        /** Extra output frames beyond the exact rate ratio, for the converter's rounding and filter latency. */
        private const val OUTPUT_SLACK_FRAMES = 64u

        /**
         * The converter from the [hardware] format to [target]. By default `AVAudioConverter` keeps only the first
         * channel of stereo input for mono output, losing a voice on the second one, so the two are mixed (#527). More
         * channels (audio interfaces, whose channels have no speaker layout to mix by) keep the default.
         */
        fun converterOf(hardware: AVAudioFormat, target: AVAudioFormat): AVAudioConverter =
            AVAudioConverter(fromFormat = hardware, toFormat = target).apply {
                downmix = hardware.channelCount == 2u && target.channelCount == 1u
            }

        /** Converts one tap [buffer] to [target] (deinterleaved float) and interleaves it. */
        fun convert(converter: AVAudioConverter, buffer: AVAudioPCMBuffer, target: AVAudioFormat): FloatArray {
            val ratio = target.sampleRate / buffer.format.sampleRate
            val capacity = (buffer.frameLength.toDouble() * ratio).toUInt() + OUTPUT_SLACK_FRAMES
            val output = AVAudioPCMBuffer(pCMFormat = target, frameCapacity = capacity)
            var supplied = false
            memScoped {
                val error = alloc<ObjCObjectVar<NSError?>>()
                val _ = converter.convertToBuffer(output, error.ptr) { _, status ->
                    val statusValue = status?.reinterpret<LongVar>()?.pointed
                    if (supplied) {
                        statusValue?.value = INPUT_NO_DATA_NOW
                        null
                    } else {
                        supplied = true
                        statusValue?.value = INPUT_HAVE_DATA
                        buffer
                    }
                } // The status is implied by `error` and output.frameLength, read below.
                error.value?.let {
                    throw AudioCaptureException(
                        AudioCaptureException.Reason.PLATFORM_ERROR,
                        "AVAudioConverter failed: ${it.localizedDescription}",
                    )
                }
            }
            return output.toInterleaved()
        }

        /** Copies a (standard, deinterleaved) float buffer into one interleaved array. */
        private fun AVAudioPCMBuffer.toInterleaved(): FloatArray {
            val channels = format.channelCount.toInt()
            val frames = frameLength.toInt()
            val data = floatChannelData ?: return FloatArray(0)
            val step = stride.toInt().coerceAtLeast(1)
            val out = FloatArray(frames * channels)
            for (c in 0 until channels) {
                val channel = data[c] ?: continue
                for (i in 0 until frames) out[i * channels + c] = channel[i * step]
            }
            return out
        }
    }
}
