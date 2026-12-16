package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.TokenEvent
import com.donfuldauer.kggml.llama.multimodal.LlamaMultimodal
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.buffer
import kotlinx.coroutines.flow.onEach
import kotlinx.coroutines.flow.toList

/**
 * The #297 checks of [NativeLlamaEngineContract]: audio prompts with [TinyAudioMmproj] on the tiny model and the real
 * library, kept apart so the contract class stays readable. [audioEngine] loads the audio projector, [visionEngine]
 * (from the contract) the vision projector, [cpuEngine] none.
 */
@OptIn(ExperimentalKggmlApi::class)
internal class NativeAudioChecks(
    private val audioEngine: suspend () -> LlamaEngine,
    private val visionEngine: suspend () -> LlamaEngine,
    private val cpuEngine: suspend () -> LlamaEngine,
) {
    companion object {
        /** One 30 s audio window of [TinyAudioMmproj] plus text and output. */
        val AUDIO_CONTEXT: LlamaContextConfig = LlamaContextConfig(contextLength = 1024, batchSize = 256, embeddingContextLength = 64)

        private val CPU2 = BackendConfig(ComputeBackend.CPU_ONLY, gpuLayers = 0, cpuThreads = 2)
        private val LETTERS: LlamaGrammar = LlamaGrammar.gbnf("root ::= [a-z] root")
        private val ENDLESS: GenerationOptions = GenerationOptions.GREEDY.copy(maxTokens = GenerationOptions.UNLIMITED, grammar = LETTERS)

        /** A CPU engine on [modelPath] with the audio projector at [projectorPath] (and the multimodal add-on). */
        suspend fun audioEngine(modelPath: String, projectorPath: String): LlamaEngine = LlamaMultimodal.install().let {
            LlamaEngine(modelPath, CPU2, AUDIO_CONTEXT, LlamaEngineOptions(projectorPath = projectorPath))
        }

        /** Writes the audio projector with [write], runs every check on [modelPath], then deletes it. */
        suspend fun run(
            modelPath: String,
            write: (String, ByteArray) -> String,
            delete: (String) -> Unit,
            visionEngine: suspend () -> LlamaEngine,
            cpuEngine: suspend () -> LlamaEngine,
        ) {
            val projector = write("kggml-llama-tiny-audio-mmproj-", TinyAudioMmproj.bytes())
            try {
                NativeAudioChecks({ audioEngine(modelPath, projector) }, visionEngine, cpuEngine).all.forEach { it() }
            } finally {
                delete(projector)
            }
        }
    }

    /** Every check, in order. */
    val all: List<suspend () -> Unit> = listOf(
        ::audioProjectorReportsItsCapabilities,
        ::everyAudioKindGeneratesWithTheSameNumberOfPositions,
        ::invalidAudioPromptsFailTypedAndKeepTheEngineUsable,
        ::audioPromptGenerationIsCancellableAndItsSessionRestores,
    )

    private suspend fun LlamaEngine.greedy(prompt: String, maxTokens: Int): GenerationResult =
        generateText(prompt, GenerationOptions.GREEDY.copy(maxTokens = maxTokens))

    /** Each projector reports what it accepts and loads on the engine's backend (CPU_ONLY: no GPU). */
    suspend fun audioProjectorReportsItsCapabilities() {
        audioEngine().use { engine ->
            assertTrue(engine.supportsAudio)
            assertEquals(TinyAudioMmproj.SAMPLE_RATE, engine.audioSampleRate)
            assertFalse(engine.supportsVision)
        }
        visionEngine().use { engine ->
            assertTrue(engine.supportsVision)
            assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
            assertFalse(engine.usesGpu)
            assertFalse(engine.supportsAudio)
            assertNull(engine.audioSampleRate)
        }
        cpuEngine().use { engine ->
            assertFalse(engine.supportsVision)
            assertFalse(engine.supportsAudio)
            assertNull(engine.audioSampleRate)
        }
    }

    suspend fun everyAudioKindGeneratesWithTheSameNumberOfPositions() {
        val sweep = TinyAudioMmproj.sweep(1.0)
        val sweep48 = TinyAudioMmproj.sweep(1.0, rate = 48_000)
        val clips = listOf(
            LlamaAudio.Pcm(sweep, TinyAudioMmproj.SAMPLE_RATE),
            LlamaAudio.Pcm16(TinyAudioMmproj.pcm16(sweep), TinyAudioMmproj.SAMPLE_RATE),
            LlamaAudio.Pcm(FloatArray(sweep48.size * 2) { sweep48[it / 2] }, 48_000, channels = 2),
            LlamaAudio.Pcm16(TinyAudioMmproj.pcm16(sweep48, channels = 2), 48_000, channels = 2),
            LlamaAudio.Encoded(TinyAudioMmproj.wav(sweep)),
        )
        val options = GenerationOptions.GREEDY.copy(maxTokens = 4, grammar = LETTERS)
        audioEngine().use { engine ->
            val sessions = clips.map { clip ->
                val result = engine.generateText("ab", listOf<LlamaMedia>(clip), options)
                assertEquals(4, result.tokens.size, "$clip")
                engine.sessionTokenCount
            }
            assertEquals(1, sessions.toSet().size, "one 30 s window each: $sessions")
            assertTrue(sessions.first() >= TinyAudioMmproj.TOKENS_PER_WINDOW + 4, "session ${sessions.first()}")
            val first = engine.generateText("ab", listOf<LlamaMedia>(clips[0]), options)
            assertEquals(first.text, engine.generateText("ab", listOf<LlamaMedia>(clips[0]), options).text, "deterministic")
            // A text follow-up starts over: audio positions are never a reusable prefix.
            assertEquals(4, engine.greedy("ab", maxTokens = 4).tokens.size)
        }
    }

    suspend fun invalidAudioPromptsFailTypedAndKeepTheEngineUsable() {
        val clip = LlamaAudio.Pcm(TinyAudioMmproj.sweep(0.5), TinyAudioMmproj.SAMPLE_RATE)
        val image = LlamaImage.Rgb(
            TinyMmproj.IMAGE_SIZE,
            TinyMmproj.IMAGE_SIZE,
            TinyMmproj.rgbPattern(TinyMmproj.IMAGE_SIZE, TinyMmproj.IMAGE_SIZE, 1),
        )
        suspend fun LlamaEngine.invalid(media: List<LlamaMedia>, prompt: String = "ab"): String {
            val events = generate(prompt, media).toList()
            return assertIs<InvalidInputException>(assertIs<TokenEvent.Error>(events.single()).exception).message.orEmpty()
        }
        audioEngine().use { engine ->
            assertTrue("media 1 is an image" in engine.invalid(listOf(clip, image)))
            assertTrue("media 0" in engine.invalid(listOf(LlamaAudio.Encoded("not audio at all".encodeToByteArray()))))
            assertTrue("media 0" in engine.invalid(listOf(LlamaAudio.Pcm(floatArrayOf(0.1f), 48_000))), "too short")
            engine.invalid(listOf(clip), "${LlamaEngine.MEDIA_MARKER} ${LlamaEngine.MEDIA_MARKER}")
            val options = GenerationOptions.GREEDY.copy(maxTokens = 2, grammar = LETTERS)
            assertEquals(2, engine.generateText("ab", listOf<LlamaMedia>(clip), options).tokens.size, "still usable")
        }
        visionEngine().use { engine ->
            assertTrue("does not accept audio" in engine.invalid(listOf(clip)))
            val wavAsImage = LlamaImage.Encoded(TinyAudioMmproj.wav(TinyAudioMmproj.sweep(0.5)))
            assertTrue("LlamaAudio.Encoded" in engine.invalid(listOf(wavAsImage)), "audio bytes are not an image")
        }
    }

    suspend fun audioPromptGenerationIsCancellableAndItsSessionRestores() {
        val clip = LlamaAudio.Pcm16(TinyAudioMmproj.pcm16(TinyAudioMmproj.sweep(2.0)), TinyAudioMmproj.SAMPLE_RATE)
        audioEngine().use { engine ->
            var aborted = false
            val events = engine.generate("ab", listOf<LlamaMedia>(clip), ENDLESS)
                .buffer(Channel.RENDEZVOUS)
                .onEach { if (!aborted) aborted = engine.abortActiveGeneration() }
                .toList()
            assertTrue(aborted)
            assertIs<InferenceCancelledException>(assertIs<TokenEvent.Error>(events.last()).exception)
            val saved = engine.saveSession()
            val count = engine.sessionTokenCount
            assertTrue(count > TinyAudioMmproj.TOKENS_PER_WINDOW, "session $count")
            engine.clearSession()
            engine.restoreSession(saved)
            assertEquals(count, engine.sessionTokenCount)
        }
    }
}
