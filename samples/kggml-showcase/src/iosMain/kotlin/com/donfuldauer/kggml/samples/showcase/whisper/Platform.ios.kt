package com.donfuldauer.kggml.samples.showcase.whisper

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.whisper.WhisperBackgroundFallback
import com.donfuldauer.kggml.whisper.WhisperEngine
import com.donfuldauer.kggml.whisper.observeAppLifecycle
import kotlin.coroutines.resume
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.usePinned
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.suspendCancellableCoroutine
import platform.AVFoundation.AVCaptureDevice
import platform.AVFoundation.AVMediaTypeAudio
import platform.AVFoundation.requestAccessForMediaType
import platform.Foundation.NSBundle
import platform.Foundation.NSData
import platform.Foundation.dataWithContentsOfFile
import platform.posix.memcpy

/**
 * Asks for record permission (the system prompt shows `NSMicrophoneUsageDescription` from `Info.plist`) and waits for
 * the answer; `kggml-audio` fails with `PERMISSION_DENIED` while it is denied or not yet asked.
 */
actual suspend fun requestMicrophonePermission() {
    // The capture-device authorization is the same microphone permission the audio session reports (iOS 7+, not
    // deprecated, unlike AVAudioSession.requestRecordPermission).
    // Cancellable: a cancelled preparation returns at once; the prompt's later answer resumes nothing.
    suspendCancellableCoroutine { continuation ->
        AVCaptureDevice.requestAccessForMediaType(AVMediaTypeAudio) { _ -> continuation.resume(Unit) }
    }
}

@OptIn(ExperimentalForeignApi::class)
actual fun readAudioFile(path: String): ByteArray {
    val data = NSData.dataWithContentsOfFile(path) ?: throw IllegalArgumentException("Cannot read $path")
    val bytes = ByteArray(data.length.toInt())
    if (bytes.isNotEmpty()) bytes.usePinned { memcpy(it.addressOf(0), data.bytes, data.length) }
    return bytes
}

/** A `ggml-tiny.en.bin` bundled with the host app, if any. */
actual fun defaultWhisperModelPath(): String = NSBundle.mainBundle.pathForResource("ggml-tiny.en", "bin") ?: ""

actual val supportsBackgroundStress: Boolean = true

actual fun platformBackgroundFallback(
    engine: WhisperEngine,
    scope: CoroutineScope,
    onError: (Throwable) -> Unit,
): BackgroundFallback? = LifecycleFallback(WhisperBackgroundFallback(engine, scope, onError = onError))

/** [fallback] following the `UIApplication` lifecycle. */
@OptIn(ExperimentalKggmlApi::class) // awaitReady and the controller's observeAppLifecycle (#554)
private class LifecycleFallback(private val fallback: WhisperBackgroundFallback) : BackgroundFallback {
    private val observer = fallback.observeAppLifecycle()

    override suspend fun awaitReady() = fallback.awaitReady()

    override fun close() {
        observer.close()
        fallback.close()
    }
}
