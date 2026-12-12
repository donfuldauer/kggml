package com.donfuldauer.kggml.docs

import com.donfuldauer.kggml.audio.AudioCaptureException
import com.donfuldauer.kggml.audio.MicrophoneCapture
import com.donfuldauer.kggml.audio.MicrophoneConfig
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.whisper.WhisperEngine

// README.md snippets for :kggml-audio. Compiled by :docs-snippets; see build.gradle.kts.

internal suspend fun audioCapture(engine: WhisperEngine) {
    // snippet:start audio-capture
    // kggml-audio is experimental API (README, "Versioning and API stability").
    @OptIn(ExperimentalKggmlApi::class)
    suspend fun dictate() {
        val mic = MicrophoneCapture(MicrophoneConfig(sampleRate = 16_000, chunkMs = 100))
        val format = mic.format() // what this device delivers: 16 kHz here, or the nearest rate it supports
        try {
            engine.transcribeStream(mic.frames(), sampleRate = format.sampleRate, channels = format.channels)
                .collect { event ->
                    if (event is TranscriptionEvent.CommittedSegment) println(event.text)
                }
        } catch (e: AudioCaptureException) {
            println("Microphone stopped: ${e.reason}") // PERMISSION_DENIED, INTERRUPTED, DEVICE_LOST, …
        }
    }
    // snippet:end audio-capture
    dictate()
}
