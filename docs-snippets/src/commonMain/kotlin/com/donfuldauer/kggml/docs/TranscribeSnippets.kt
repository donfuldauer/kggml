package com.donfuldauer.kggml.docs

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.SpeechStreamOptions
import com.donfuldauer.kggml.core.SpeechToTextEngine
import com.donfuldauer.kggml.core.SpeechVadConfig
import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.transcribe.TranscribeEngine
import kotlinx.coroutines.flow.Flow

// README.md snippets for :kggml-transcribe. Compiled by :docs-snippets; see build.gradle.kts.

internal suspend fun transcribeStream(microphone: Flow<FloatArray>) {
    // snippet:start transcribe-stream
    // kggml-transcribe is experimental API (README, "Versioning and API stability").
    @OptIn(ExperimentalKggmlApi::class)
    suspend fun dictate(engine: SpeechToTextEngine) {
        // The VAD splits the audio into speech turns; silence is never decoded.
        engine.transcribeStream(microphone, sampleRate = 16_000, options = SpeechStreamOptions(vad = SpeechVadConfig()))
            .collect { event ->
                when (event) {
                    is TranscriptionEvent.CommittedSegment -> print(event.text) // final, never revised
                    is TranscriptionEvent.PartialHypothesis -> println("… ${event.text}") // may still change
                    is TranscriptionEvent.Error -> throw event.exception // the stream ends after it
                    else -> Unit
                }
            }
    }

    @OptIn(ExperimentalKggmlApi::class)
    suspend fun dictateWithMoonshine() =
        TranscribeEngine("/models/moonshine-streaming-tiny-Q8_0.gguf").use { moonshine -> dictate(moonshine) }
    // The same dictate() runs on Whisper too: dictate(whisperEngine.asSpeechToTextEngine())
    // snippet:end transcribe-stream
    dictateWithMoonshine()
}
