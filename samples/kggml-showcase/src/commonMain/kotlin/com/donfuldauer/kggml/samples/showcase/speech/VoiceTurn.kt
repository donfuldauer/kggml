package com.donfuldauer.kggml.samples.showcase.speech

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.llama.ChatRole
import com.donfuldauer.kggml.samples.showcase.describe
import com.donfuldauer.kggml.samples.showcase.formatDecimal
import com.donfuldauer.kggml.samples.showcase.llm.LlmChatController
import com.donfuldauer.kggml.samples.showcase.models.ResidentModels
import com.donfuldauer.kggml.samples.showcase.whisper.AudioCapture
import com.donfuldauer.kggml.samples.showcase.whisper.BackgroundFallback
import com.donfuldauer.kggml.samples.showcase.whisper.PcmAudio
import com.donfuldauer.kggml.samples.showcase.whisper.Transcriber
import com.donfuldauer.kggml.samples.showcase.whisper.TranscriberFactory
import com.donfuldauer.kggml.samples.showcase.whisper.awaitOffGpu
import com.donfuldauer.kggml.samples.showcase.whisper.recordClip
import kotlin.time.DurationUnit
import kotlin.time.TimeSource
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.onEach
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.withContext

/**
 * The steps behind [SpeechController], which runs one of them at a time and shows [state]: a question from the
 * microphone, the chat's answer and its speech.
 */
internal class VoiceTurn(
    private val scope: CoroutineScope,
    private val state: MutableStateFlow<SpeechState>,
    private val factory: SpeechVoiceFactory,
    private val playback: AudioPlayback,
    private val chat: LlmChatController,
    private val transcriberFactory: TranscriberFactory,
    private val residents: ResidentModels,
    private val ioDispatcher: CoroutineDispatcher,
    private val timeSource: TimeSource,
) : AutoCloseable {
    private var loadedKey: String? = null
    private var lastVoice: SpeechVoice? = null
    var isClosed = false
        private set

    /** A whole turn: listens until [stop] completes, asks the chat's [conversation] and speaks its answer. */
    suspend fun converse(capture: AudioCapture, stop: CompletableDeferred<Unit>, conversation: Int) {
        val question = listen(capture, stop)
        if (question == null) {
            state.update { it.copy(status = "Heard nothing") }
        } else {
            answer(question, conversation)?.let { (message, text) -> speak(message, text) }
        }
    }

    /** Records and transcribes one question; `null` when nothing was said. */
    private suspend fun listen(capture: AudioCapture, stop: CompletableDeferred<Unit>): String? {
        val format = capture.prepare()
        val samples = recordClip(capture, format, stop, MAX_QUESTION_SECONDS) { ms ->
            state.update { it.copy(recordingMs = ms) }
        } ?: return null
        setStage(SpeechStage.TRANSCRIBING)
        val path = state.value.transcriberPath.trim()
        var transcriber: Transcriber? = null
        var backgroundFallback: BackgroundFallback? = null
        try {
            val opened = withContext(ioDispatcher) {
                transcriberFactory.open(path, BackendConfig.DEFAULT, vadModelPath = null, streamChunkMs = null).also { transcriber = it }
            }
            // iOS ends an app that submits GPU work in the background: the model moves to the CPU there. Installed on the
            // main thread before transcribing, so an app that went there while the model loaded is covered too (#551).
            backgroundFallback = opened.installBackgroundFallback(scope) { failure ->
                state.update { it.copy(error = "Background fallback failed: ${failure.describe()}") }
            }
            backgroundFallback?.awaitOffGpu() // never transcribe on the GPU after a failed move (#554)
            val transcript = opened.transcribe(PcmAudio.F32(samples, format.sampleRate, format.channels))
            // Whisper writes sounds that are not speech in brackets, e.g. "[BLANK_AUDIO]".
            val words = transcript.segments.map { it.text.trim() }.filterNot { it.startsWith('[') || it.startsWith('(') }
            return words.joinToString(" ").trim().ifEmpty { null }
        } finally {
            backgroundFallback?.close()
            withContext(NonCancellable) { transcriber?.closeAndAwait() }
        }
    }

    /**
     * Sends [question] as a turn of the chat's [conversation] and returns the answer with its message; `null` when there
     * is none, or when the chat was cleared or restored since the question was started.
     */
    @OptIn(ExperimentalKggmlApi::class) // The chat's messages are experimental API.
    private suspend fun answer(question: String, conversation: Int): Pair<SpokenMessage, String>? {
        setStage(SpeechStage.ANSWERING)
        val sameConversation = chat.state.value.conversation == conversation
        if (!sameConversation || !chat.ask(question)) {
            val reason = when {
                !sameConversation -> "the conversation changed, send the question yourself"
                chat.state.value.hasModel -> "it is busy or its template is invalid"
                else -> "choose a chat model first"
            }
            state.update { it.copy(error = "The chat cannot answer now: $reason") }
            // The question is not lost: it goes into the message field, below what the user is writing there.
            val draft = chat.state.value.draft
            chat.setDraft(if (draft.isBlank()) question else "$draft\n$question")
            return null
        }
        val result = try {
            chat.state.first { !it.isBusy }
        } catch (e: CancellationException) {
            chat.cancel()
            throw e
        }
        val reply = result.messages.lastOrNull()?.takeIf {
            result.error == null && it.role == ChatRole.ASSISTANT && it.content.isNotBlank()
        }
        if (reply == null) state.update { it.copy(status = "No answer to speak") }
        return reply?.let { SpokenMessage(result.conversation, result.messages.lastIndex) to it.content }
    }

    /** Speaks [text], the chat's [message]. */
    suspend fun speak(message: SpokenMessage, text: String) = withVoice { voice ->
        val start = timeSource.markNow()
        var firstAudioSeconds = 0.0
        var samples = 0L
        state.update { it.copy(stage = SpeechStage.SPEAKING, speakingMessage = message) }
        val audio = voice.speak(text, state.value.voice).onEach { chunk ->
            if (samples == 0L) firstAudioSeconds = start.elapsedNow().toDouble(DurationUnit.SECONDS)
            samples += chunk.size
        }
        playback.play(audio, voice.sampleRate)
        val seconds = samples.toDouble() / voice.sampleRate
        state.update {
            it.copy(status = "Spoke ${formatDecimal(seconds, 1)} s, first audio after ${formatDecimal(firstAudioSeconds, 1)} s")
        }
    }

    /** Leases the selected voice, loading it when it is not resident, and runs [block] with it. */
    private suspend fun withVoice(block: suspend (SpeechVoice) -> Unit) {
        val model = state.value.modelPath.trim()
        val projector = state.value.projectorPath.trim()
        val key = "speech:$model|$projector"
        setStage(SpeechStage.LOADING_VOICE)
        // Another model: free the old one's native memory before the new one loads.
        loadedKey?.takeIf { it != key }?.let { residents.removeAndAwait(it) }
        val lease = residents.lease(key) {
            // An evicted voice may still be freeing its memory.
            lastVoice?.closeAndAwait()
            var opened: SpeechVoice? = null
            val voice = try {
                withContext(ioDispatcher) {
                    factory.open(model, projector).also {
                        opened = it
                        lastVoice = it
                    }
                }
            } catch (e: CancellationException) {
                opened?.close()
                throw e
            }
            if (isClosed) {
                voice.close()
                throw CancellationException("voice closed")
            }
            voice to voice.estimatedBytes
        }
        loadedKey = key
        try {
            val voices = lease.resource.voices
            state.update {
                // The Model Manager can select another model meanwhile: these are not its voices.
                val selected = it.modelPath.trim() == model && it.projectorPath.trim() == projector
                if (selected) it.copy(voices = voices, voice = it.voice?.takeIf { name -> name in voices } ?: voices.firstOrNull()) else it
            }
            block(lease.resource)
        } finally {
            lease.close()
            // close() cannot remove a voice this work still leased: it is removed here.
            if (isClosed) residents.remove(key) else residents.refresh()
        }
    }

    private fun setStage(stage: SpeechStage) = state.update { it.copy(stage = stage) }

    /** Releases the voice; one that is still in use is released when that work ends. */
    override fun close() {
        if (isClosed) return
        isClosed = true
        loadedKey?.let { residents.remove(it) }
    }

    companion object {
        /** A question longer than this ends by itself (one Whisper window). */
        const val MAX_QUESTION_SECONDS: Int = 30
    }
}
