package com.donfuldauer.kggml.samples.showcase.speech

import com.donfuldauer.kggml.samples.showcase.describe
import com.donfuldauer.kggml.samples.showcase.llm.LlmChatController
import com.donfuldauer.kggml.samples.showcase.models.ModelChoice
import com.donfuldauer.kggml.samples.showcase.models.ResidentModels
import com.donfuldauer.kggml.samples.showcase.whisper.AudioCapture
import com.donfuldauer.kggml.samples.showcase.whisper.AudioGate
import com.donfuldauer.kggml.samples.showcase.whisper.TranscriberFactory
import kotlin.time.TimeSource
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

/** What the voice features are doing; a voice turn goes through all of them in order. */
enum class SpeechStage(val label: String) {
    IDLE("Idle"),
    LISTENING("Listening…"),
    TRANSCRIBING("Transcribing…"),
    ANSWERING("Waiting for the answer…"),
    LOADING_VOICE("Loading the voice…"),
    SPEAKING("Speaking…"),
}

/** A chat message being spoken: number [index] of [conversation] (`LlmChatState.conversation`). */
data class SpokenMessage(val conversation: Int, val index: Int)

/** View state of the chat's voice features ("Speak" and the voice conversation). */
data class SpeechState(
    /** The text-to-speech model and its projector (GGUF files). */
    val modelPath: String = "",
    val projectorPath: String = "",
    /** The speech-to-text model of the voice conversation. */
    val transcriberPath: String = "",
    /** The loaded model's voices, its default first; empty until it is loaded. */
    val voices: List<String> = emptyList(),
    /** The chosen voice; `null` for the model's default. */
    val voice: String? = null,
    val stage: SpeechStage = SpeechStage.IDLE,
    /** The chat message being spoken, `null` when none is. */
    val speakingMessage: SpokenMessage? = null,
    /** Length of the question recorded so far in milliseconds. */
    val recordingMs: Long = 0,
    val micAvailable: Boolean = false,
    val status: String? = null,
    val error: String? = null,
) {
    val isBusy: Boolean get() = stage != SpeechStage.IDLE
    val hasVoice: Boolean get() = modelPath.isNotBlank() && projectorPath.isNotBlank()
    val canSpeak: Boolean get() = !isBusy && hasVoice
    val canTalk: Boolean get() = canSpeak && micAvailable && transcriberPath.isNotBlank()
}

/**
 * The voice of the chat screen: speaks an answer ([speak]) and holds a voice conversation ([talk]: microphone →
 * speech-to-text → [chat] → text-to-speech), all on the device and in memory. One thing happens at a time. Call its
 * methods on [scope]'s thread (the UI thread); models load on [ioDispatcher].
 *
 * The voice is leased from [residents] like the other engines. The speech-to-text model is opened for one question and
 * closed again before the chat model answers, so a phone never holds it next to the other two.
 */
class SpeechController(
    private val scope: CoroutineScope,
    factory: SpeechVoiceFactory,
    playback: AudioPlayback,
    private val chat: LlmChatController,
    transcriberFactory: TranscriberFactory,
    residents: ResidentModels,
    ioDispatcher: CoroutineDispatcher,
    private val audioCapture: AudioCapture? = null,
    timeSource: TimeSource = TimeSource.Monotonic,
    private val audioGate: AudioGate = AudioGate(),
) : AutoCloseable {
    private val mutableState = MutableStateFlow(SpeechState(micAvailable = audioCapture != null))
    private val turn = VoiceTurn(scope, mutableState, factory, playback, chat, transcriberFactory, residents, ioDispatcher, timeSource)
    val state: StateFlow<SpeechState> = mutableState.asStateFlow()

    private var job: Job? = null
    private var recordingStop: CompletableDeferred<Unit>? = null

    fun setProjectorPath(path: String) = mutableState.update { it.copy(projectorPath = path) }
    fun setTranscriberPath(path: String) = mutableState.update { it.copy(transcriberPath = path) }

    /** Another model has other voices: they are read again when it is loaded. */
    fun setModelPath(path: String) = mutableState.update { it.copy(modelPath = path, voices = emptyList(), voice = null) }

    /** Uses the model at [path] with its [projector]; without one the current projector path is cleared. */
    fun useModel(path: String, projector: String?) {
        setModelPath(path)
        setProjectorPath(projector.orEmpty())
    }

    /** Fills the paths that are still empty with downloaded models. */
    fun offerInstalled(voice: ModelChoice?, transcriber: ModelChoice?) {
        val current = mutableState.value
        if (voice?.projectorPath != null && current.modelPath.isBlank() && current.projectorPath.isBlank()) {
            useModel(voice.path, voice.projectorPath)
        }
        if (transcriber != null && current.transcriberPath.isBlank()) setTranscriberPath(transcriber.path)
    }

    /** Selects the voice [step] places after the current one, wrapping around. */
    fun stepVoice(step: Int) = mutableState.update {
        if (it.voices.isEmpty()) return@update it
        val index = it.voices.indexOf(it.voice).coerceAtLeast(0)
        it.copy(voice = it.voices[(index + step).mod(it.voices.size)])
    }

    /** Speaks [text], chat message number [message]. */
    fun speak(message: Int, text: String) {
        if (!mutableState.value.canSpeak || text.isBlank() || chat.state.value.isRecordingAudio) return
        val spoken = SpokenMessage(chat.state.value.conversation, message)
        launchWork(SpeechStage.LOADING_VOICE) { turn.speak(spoken, text) }
    }

    /** Starts a voice turn; while it listens, ends the question. */
    fun talk() {
        val current = mutableState.value
        if (current.stage == SpeechStage.LISTENING) {
            recordingStop?.complete(Unit)
        } else if (audioCapture != null && current.canTalk && chat.state.value.isIdle) {
            val stop = CompletableDeferred<Unit>().also { recordingStop = it }
            val conversation = chat.state.value.conversation
            launchWork(SpeechStage.LISTENING) { turn.converse(audioCapture, stop, conversation) }
        }
    }

    /** Stops listening, answering or speaking at once. */
    fun stop() {
        job?.cancel()
    }

    override fun close() {
        job?.cancel()
        turn.close()
    }

    private fun launchWork(initial: SpeechStage, block: suspend () -> Unit) {
        if (turn.isClosed) return
        audioGate.acquire(AudioGate.SPEECH)?.let { reason ->
            mutableState.update { it.copy(error = reason) }
            return
        }
        mutableState.update { it.copy(stage = initial, recordingMs = 0, status = null, error = null) }
        chat.setVoiceActive(true) // The chat's "Attach audio" shares the microphone and, on iOS, the audio session.
        val work = scope.launch {
            try {
                block()
            } catch (e: CancellationException) {
                throw e
            } catch (
                @Suppress("TooGenericExceptionCaught") t: Throwable, // Whatever failed is shown; the app goes on.
            ) {
                mutableState.update { it.copy(error = t.describe()) }
            }
        }
        job = work
        // Not a `finally`: a stop() right after this call cancels the job before its body has started.
        val _ = work.invokeOnCompletion { cause ->
            audioGate.release(AudioGate.SPEECH)
            chat.setVoiceActive(false)
            mutableState.update {
                it.copy(stage = SpeechStage.IDLE, speakingMessage = null, status = if (cause != null) "Stopped" else it.status)
            }
        }
    }
}
