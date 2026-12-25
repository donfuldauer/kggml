package com.donfuldauer.kggml.samples.showcase.whisper

import com.donfuldauer.kggml.whisper.WhisperEngine
import java.io.File
import kotlinx.coroutines.CoroutineScope

/** Desktops have no runtime microphone permission (macOS asks for consent itself on the first capture). */
actual suspend fun requestMicrophonePermission() = Unit

actual fun readAudioFile(path: String): ByteArray = File(path).readBytes()

actual fun defaultWhisperModelPath(): String =
    System.getProperty("kggml.whisper.model") ?: System.getenv("KGGML_WHISPER_MODEL") ?: ""

actual val supportsBackgroundStress: Boolean = false

actual fun platformBackgroundFallback(
    engine: WhisperEngine,
    scope: CoroutineScope,
    onError: (Throwable) -> Unit,
): BackgroundFallback? = null
