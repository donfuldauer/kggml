package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.llama.multimodal.SpeakerReference
import com.donfuldauer.kggml.llama.multimodal.SpeechOptions
import com.donfuldauer.kggml.llama.multimodal.SpeechSynthesizer
import kotlin.math.sin
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.onEach
import kotlinx.coroutines.flow.toList

/**
 * The #414 checks of [NativeLlamaEngineContract]: [SpeechSynthesizer] on the real library with [TinySpeechModels]
 * (sample counts, voices, cloning, cancellation, typed failures), kept apart so the contract class stays readable.
 */
@OptIn(ExperimentalKggmlApi::class)
internal class NativeSpeechChecks private constructor(
    private val kokoro: Pair<String, String>,
    private val pocket: Pair<String, String>,
    private val llama: String,
) {
    companion object {
        private val CPU2 = BackendConfig(ComputeBackend.CPU_ONLY, gpuLayers = 0, cpuThreads = 2)

        /** Writes the models with [write], runs every check, then deletes them; [llama] is a model that cannot speak. */
        suspend fun run(llama: String, write: (String, ByteArray) -> String, delete: (String) -> Unit) {
            val files = ArrayList<String>()
            fun file(name: String, bytes: ByteArray) = write("kggml-llama-tiny-$name-", bytes).also { files += it }
            try {
                val checks = NativeSpeechChecks(
                    file("kokoro", TinySpeechModels.kokoro()) to file("kokoro-mmproj", TinySpeechModels.kokoroMmproj()),
                    file("pocket", TinySpeechModels.pocket()) to file("pocket-mmproj", TinySpeechModels.pocketMmproj()),
                    llama,
                )
                checks.kokoroSpeaksSentenceBySentence()
                checks.pocketStreamsAndClones()
                checks.speechIsCancellable()
                checks.otherModelsFailTyped()
            } finally {
                files.forEach(delete)
            }
        }
    }

    private suspend fun open(files: Pair<String, String>) = SpeechSynthesizer(files.first, files.second, CPU2)

    private suspend fun kokoroSpeaksSentenceBySentence() = open(kokoro).use { speech ->
        assertEquals(TinySpeechModels.SAMPLE_RATE, speech.sampleRate)
        assertEquals(TinySpeechModels.KOKORO_VOICES, speech.supportedVoices)
        assertFalse(speech.supportsSpeakerReference)
        val chunks = speech.speak("hello there! ok.", SpeechOptions(seed = 1)).toList()
        assertEquals(listOf(11, 3).map(TinySpeechModels::kokoroSamples), chunks.map { it.size }) // "!" has no sound
        assertTrue(chunks.all { chunk -> chunk.all { it in -1f..1f } && chunk.any { it != 0f } })

        val again = speech.speak("hello there! ok.", SpeechOptions(voice = speech.supportedVoices[0], seed = 1)).toList()
        assertContentEquals(chunks[0], again[0])
        val other = speech.speak("hello there!", SpeechOptions(voice = speech.supportedVoices[1], seed = 1)).toList()
        assertFalse(chunks[0].contentEquals(other[0]))
        assertFailsWith<InvalidInputException> { speech.speak("123").toList() }
    }

    private suspend fun pocketStreamsAndClones() = open(pocket).use { speech ->
        assertEquals(TinySpeechModels.POCKET_VOICES, speech.supportedVoices)
        assertTrue(speech.supportsSpeakerReference)
        val chunks = speech.speak("one two three four five", SpeechOptions(seed = 1)).toList()
        // 25 tokens: ceil((25 / 3 + 2) * 12.5) frames, 8 at a time.
        assertEquals(130 * TinySpeechModels.POCKET_FRAME, chunks.sumOf { it.size })
        assertEquals(TinySpeechModels.POCKET_CHUNK_FRAMES * TinySpeechModels.POCKET_FRAME, chunks.first().size)

        val clip = SpeakerReference(FloatArray(16_000) { 0.5f * sin(it * 0.1f) }, 16_000)
        val cloned = speech.speak("one two three four five", SpeechOptions(speakerReference = clip, seed = 1)).toList()
        assertFalse(chunks.first().contentEquals(cloned.first()))
    }

    private suspend fun speechIsCancellable() = open(pocket).use { speech ->
        val long = "a".repeat(200) // over a minute of audio
        assertEquals(TinySpeechModels.POCKET_CHUNK_FRAMES * TinySpeechModels.POCKET_FRAME, speech.speak(long).first().size)
        assertFailsWith<InferenceCancelledException> { speech.speak(long).onEach { speech.abortActiveSpeech() }.toList() }
        assertTrue(speech.speak("ok").toList().isNotEmpty())
    }

    private suspend fun otherModelsFailTyped() {
        for (files in listOf(llama to kokoro.second, pocket.first to kokoro.second, kokoro.first to "${kokoro.second}.missing")) {
            assertFailsWith<ModelLoadException>("$files") { val _ = open(files) }
        }
    }
}
