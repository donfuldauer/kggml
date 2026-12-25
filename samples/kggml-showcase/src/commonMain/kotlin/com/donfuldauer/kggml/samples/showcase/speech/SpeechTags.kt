package com.donfuldauer.kggml.samples.showcase.speech

/** Test tags of the chat's voice features. */
object SpeechTags {
    const val PANEL = "speech-panel"
    const val MODEL_PATH = "speech-model-path"
    const val PROJECTOR_PATH = "speech-projector-path"
    const val TRANSCRIBER_PATH = "speech-transcriber-path"
    const val VOICE = "speech-voice"
    const val TALK = "speech-talk"
    const val STOP = "speech-stop"
    const val STAGE = "speech-stage"
    const val STATUS = "speech-status"
    const val ERROR = "speech-error"

    /** The "Speak" button of chat message [index]. */
    fun speak(index: Int) = "speech-speak-$index"
}
