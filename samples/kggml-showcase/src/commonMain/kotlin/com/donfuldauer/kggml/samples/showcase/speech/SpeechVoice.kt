package com.donfuldauer.kggml.samples.showcase.speech

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.llama.multimodal.SpeechOptions
import com.donfuldauer.kggml.llama.multimodal.SpeechSynthesizer
import com.donfuldauer.kggml.models.defaultModelFileSystem
import com.donfuldauer.kggml.samples.showcase.models.ReleasableEngine
import kotlinx.coroutines.flow.Flow

/** A loaded text-to-speech model: the app's seam over `SpeechSynthesizer`, so tests can fake it. */
interface SpeechVoice : ReleasableEngine {
    /** Rate of the generated audio in Hz. */
    val sampleRate: Int

    /** The model's voices, its default first. */
    val voices: List<String>

    /** Estimated resident bytes (the size of the two model files). */
    val estimatedBytes: Long

    /** Speaks [text] with [voice] (`null`: the default): mono float PCM in `[-1, 1]`, a chunk at a time. */
    fun speak(text: String, voice: String?): Flow<FloatArray>
}

/** Opens [SpeechVoice]s; may block on native model loading (called on the I/O dispatcher). */
fun interface SpeechVoiceFactory {
    suspend fun open(modelPath: String, projectorPath: String): SpeechVoice
}

/** Production [SpeechVoiceFactory] backed by `:kggml-llama-multimodal`'s `SpeechSynthesizer` (on the CPU, its default). */
@OptIn(ExperimentalKggmlApi::class)
object SynthesizerVoiceFactory : SpeechVoiceFactory {
    override suspend fun open(modelPath: String, projectorPath: String): SpeechVoice {
        val synthesizer = SpeechSynthesizer(modelPath, projectorPath, BackendConfig.CPU)
        val files = defaultModelFileSystem()
        val bytes = listOf(modelPath, projectorPath).sumOf { path -> runCatching { files.size(path) }.getOrDefault(0L).coerceAtLeast(0) }
        return SynthesizerVoice(synthesizer, bytes)
    }
}

/** [SpeechVoice] over a [SpeechSynthesizer]. */
@OptIn(ExperimentalKggmlApi::class)
class SynthesizerVoice(private val synthesizer: SpeechSynthesizer, override val estimatedBytes: Long) : SpeechVoice {
    override val sampleRate: Int get() = synthesizer.sampleRate
    override val voices: List<String> get() = synthesizer.supportedVoices

    override fun speak(text: String, voice: String?): Flow<FloatArray> = synthesizer.speak(text, SpeechOptions(voice = voice))

    override suspend fun closeAndAwait() = synthesizer.closeAndAwait()

    override fun close() = synthesizer.close()
}
