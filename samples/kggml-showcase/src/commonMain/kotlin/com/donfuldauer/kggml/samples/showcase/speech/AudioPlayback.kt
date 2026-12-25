package com.donfuldauer.kggml.samples.showcase.speech

import kotlinx.coroutines.flow.Flow

/** The speaker: plays mono float PCM as it is generated. Replaced by a fake in tests. */
fun interface AudioPlayback {
    /**
     * Collects [audio] (mono samples in `[-1, 1]` at [sampleRate] Hz), plays it as it arrives and returns once the last
     * sample was heard. Cancelling the call stops the sound and releases the speaker.
     *
     * @throws Exception if there is no usable audio output.
     */
    suspend fun play(audio: Flow<FloatArray>, sampleRate: Int)
}

/** The platform's speaker: Android `AudioTrack`, iOS `AVAudioEngine`, desktop `javax.sound.sampled`. */
expect fun platformAudioPlayback(): AudioPlayback
