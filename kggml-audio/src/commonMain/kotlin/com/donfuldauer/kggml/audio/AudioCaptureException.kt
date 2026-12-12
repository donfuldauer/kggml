package com.donfuldauer.kggml.audio

import com.donfuldauer.kggml.core.ExperimentalKggmlApi

/**
 * A microphone capture failure, thrown by [MicrophoneCapture.format] and from [MicrophoneCapture.frames].
 *
 * It is a plain [Exception], not an `InferenceException`: passed through `WhisperEngine.transcribeStream`, it reaches
 * the collector unchanged.
 *
 * @property reason why capture failed.
 */
@ExperimentalKggmlApi
public class AudioCaptureException(
    public val reason: Reason,
    message: String,
    cause: Throwable? = null,
) : Exception(message, cause) {
    /** Why capture failed. */
    public enum class Reason {
        /**
         * The app has no microphone permission: Android `RECORD_AUDIO` missing, or iOS record permission denied or
         * not yet requested. The library never requests it.
         */
        PERMISSION_DENIED,

        /**
         * No microphone could be opened: no input device, the device is held by another app, or (Android) the
         * `RECORD_AUDIO` permission is missing where the platform does not say so.
         */
        UNAVAILABLE,

        /** The device rejected every format the library tried. */
        UNSUPPORTED_FORMAT,

        /** iOS: an audio session interruption (a phone call, Siri, an alarm) ended capture. Collect again afterwards. */
        INTERRUPTED,

        /** The input device went away or stopped delivering audio while capturing. */
        DEVICE_LOST,

        /** [MicrophoneConfig.bufferChunks] chunks were waiting for the collector with [CaptureOverflow.FAIL]. */
        OVERFLOW,

        /** [MicrophoneCapture.frames] of the same instance was collected while another collection was active. */
        ALREADY_CAPTURING,

        /** Any other platform error; see [cause]. */
        PLATFORM_ERROR,
    }
}
