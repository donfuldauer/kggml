package com.donfuldauer.kggml.samples.showcase.whisper

import com.donfuldauer.kggml.whisper.WhisperEngine
import java.io.File
import kotlinx.coroutines.CoroutineScope

/** `MainActivity` requests `RECORD_AUDIO` when the app starts. */
actual suspend fun requestMicrophonePermission() = Unit

actual fun readAudioFile(path: String): ByteArray = File(path).readBytes()

actual fun defaultWhisperModelPath(): String = ""

actual val supportsBackgroundStress: Boolean = false

actual fun platformBackgroundFallback(
    engine: WhisperEngine,
    scope: CoroutineScope,
    onError: (Throwable) -> Unit,
): BackgroundFallback? = null
