package com.donfuldauer.kggml.samples.showcase.speech

import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow

/** Speaks every word of a text as one chunk of [CHUNK] samples; [failure] ends the audio after the first one. */
class FakeSpeechVoice(val modelPath: String, val projectorPath: String, var failure: Throwable? = null) : SpeechVoice {
    /** Every spoken text with its voice, in order. */
    val spoken = mutableListOf<Pair<String, String?>>()
    var closed = false
        private set
    override val sampleRate: Int = 1_000
    override val voices: List<String> = listOf("alba", "bob", "cleo")
    override val estimatedBytes: Long = 500

    override fun speak(text: String, voice: String?): Flow<FloatArray> = flow {
        spoken += text to voice
        text.split(" ").forEach { _ ->
            emit(FloatArray(CHUNK) { 0.5f })
            failure?.let { throw it }
        }
    }

    /** Set by [closeAndAwait], not by [close]. */
    var awaitedClose = false
        private set

    override fun close() {
        closed = true
    }

    override suspend fun closeAndAwait() {
        close()
        awaitedClose = true
    }

    companion object {
        /** Samples per word: half a second. */
        const val CHUNK = 500
    }
}

class FakeSpeechVoiceFactory(var failure: Throwable? = null, private val configure: (FakeSpeechVoice) -> Unit = {}) :
    SpeechVoiceFactory {
    val opened = mutableListOf<FakeSpeechVoice>()

    override suspend fun open(modelPath: String, projectorPath: String): SpeechVoice {
        failure?.let { throw it }
        return FakeSpeechVoice(modelPath, projectorPath).also(configure).also { opened += it }
    }
}

/** Records what was played. While [hold] is set, a finished speech keeps sounding until it is cancelled. */
class FakeAudioPlayback(var hold: Boolean = false, var failure: Throwable? = null) : AudioPlayback {
    /** Samples of every speech, in order. */
    val played = mutableListOf<Int>()

    override suspend fun play(audio: Flow<FloatArray>, sampleRate: Int) {
        failure?.let { throw it }
        played += 0
        audio.collect { played[played.lastIndex] += it.size }
        if (hold) awaitCancellation()
    }
}
