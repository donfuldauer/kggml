package com.donfuldauer.kggml.samples.showcase.whisper

import kotlinx.coroutines.flow.MutableStateFlow

/**
 * Who uses the microphone or the speaker: one screen at a time. On iOS they share the app's one audio session, so a
 * second user would switch or end the session of the first. Shared by the controllers of the app.
 */
class AudioGate {
    private val owner = MutableStateFlow<String?>(null)

    /** Reserves the audio for [user] until [release]; `null` on success, else what to tell the user. */
    fun acquire(user: String): String? =
        if (owner.compareAndSet(null, user)) null else "The audio is in use by ${owner.value ?: "another screen"}: stop it first"

    /** Gives the audio back, once everything that used it is cleaned up. */
    fun release(user: String) {
        val _ = owner.compareAndSet(user, null) // false: another user has it, nothing to give back.
    }

    companion object {
        const val DICTATION: String = "the Whisper Studio"
        const val CHAT_RECORDING: String = "the chat's recording"
        const val SPEECH: String = "the chat's voice"
    }
}
