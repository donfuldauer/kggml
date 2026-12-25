package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.TokenEvent
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNotEquals
import kotlin.test.assertTrue
import kotlinx.coroutines.flow.toList

/**
 * The #420 checks of [NativeLlamaEngineContract]: video prompts with [TinyMmproj] on the tiny model and the real
 * library. That projector has no temporal merge, so every frame costs an image's tokens; merged frame pairs are covered
 * by the CTest suite (`test_mtmd_video.cpp`). [visionEngine] loads the vision projector, [cpuEngine] none.
 */
@OptIn(ExperimentalKggmlApi::class)
internal class NativeVideoChecks(
    private val visionEngine: suspend () -> LlamaEngine,
    private val cpuEngine: suspend () -> LlamaEngine,
) {
    /** Every check, in order. */
    val all: List<suspend () -> Unit> = listOf(
        ::everyFrameReachesTheModel,
        ::invalidVideoPromptsFailTypedAndKeepTheEngineUsable,
    )

    private val options = GenerationOptions.GREEDY.copy(maxTokens = 4, grammar = LlamaGrammar.gbnf("root ::= [a-z] root"))

    private fun frame(seed: Int, side: Int = TinyMmproj.IMAGE_SIZE) = LlamaImage.Rgb(side, side, TinyMmproj.rgbPattern(side, side, seed))

    private fun video(count: Int, side: Int = TinyMmproj.IMAGE_SIZE) = LlamaVideo.Frames(List(count) { frame(it, side) }, fps = 2f)

    suspend fun everyFrameReachesTheModel() {
        visionEngine().use { engine ->
            assertTrue(engine.supportsVideo)
            suspend fun session(count: Int): Int {
                assertEquals(4, engine.generateText("ab", listOf<LlamaMedia>(video(count)), options).tokens.size)
                return engine.sessionTokenCount
            }
            val two = session(2)
            assertEquals(3 * TinyMmproj.IMAGE_TOKENS, session(5) - two, "the tokens of an image per frame")

            // A video next to an image: one marker each, and the same result again.
            val mixed = listOf<LlamaMedia>(video(3), frame(9))
            val prompt = "a ${LlamaEngine.MEDIA_MARKER} b ${LlamaEngine.MEDIA_MARKER} c"
            val first = engine.generateText(prompt, mixed, options)
            assertTrue(engine.sessionTokenCount >= 4 * TinyMmproj.IMAGE_TOKENS)
            assertEquals(first.text, engine.generateText(prompt, mixed, options).text, "deterministic")

            // Other pixels in the last frame give another KV cache.
            suspend fun sessionAfter(lastFrame: Int): List<Byte> {
                val video = LlamaVideo.Frames(listOf(frame(0), frame(lastFrame)), fps = 2f)
                assertEquals(4, engine.generateText("ab", listOf<LlamaMedia>(video), options).tokens.size)
                return engine.saveSession().toList()
            }
            assertNotEquals(sessionAfter(lastFrame = 1), sessionAfter(lastFrame = 7))
        }
    }

    suspend fun invalidVideoPromptsFailTypedAndKeepTheEngineUsable() {
        suspend fun LlamaEngine.invalid(media: List<LlamaMedia>, prompt: String = "ab"): String {
            val events = generate(prompt, media).toList()
            return assertIs<InvalidInputException>(assertIs<TokenEvent.Error>(events.single()).exception).message.orEmpty()
        }
        visionEngine().use { engine ->
            val tooLong = engine.invalid(listOf(video(769, side = 2)))
            assertTrue("media 0" in tooLong && "at most 768" in tooLong, tooLong)
            val _ = engine.invalid(listOf(video(2)), "${LlamaEngine.MEDIA_MARKER} ${LlamaEngine.MEDIA_MARKER}")
            assertEquals(4, engine.generateText("ab", listOf<LlamaMedia>(video(1)), options).tokens.size, "still usable")
        }
        cpuEngine().use { engine ->
            assertFalse(engine.supportsVideo)
            assertTrue("projectorPath" in engine.invalid(listOf(video(2))))
        }
    }
}
