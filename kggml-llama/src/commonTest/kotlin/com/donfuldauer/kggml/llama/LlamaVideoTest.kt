package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.TokenEvent
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNotEquals
import kotlin.test.assertSame
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout

/** Video input (#420): [LlamaVideo] prompts and chats against [FakeLlamaBridge]. */
class LlamaVideoTest {
    private fun frame(seed: Int, width: Int = 4, height: Int = 2) =
        LlamaImage.Rgb(width, height, ByteArray(width * height * 3) { (it * 7 + seed).toByte() })

    private val video = LlamaVideo.Frames(List(5) { frame(it) }, fps = 2f)
    private val clip = LlamaAudio.Pcm(FloatArray(16_000), 16_000)

    private suspend fun open(bridge: FakeLlamaBridge, projectorPath: String? = "/models/mmproj.gguf"): LlamaEngine = openTestEngine(
        bridge,
        contextConfig = LlamaContextConfig(contextLength = 256, batchSize = 8),
        options = LlamaEngineOptions(projectorPath = projectorPath),
    )

    private fun bridge(vision: Boolean = true, audio: Boolean = false) =
        FakeLlamaBridge(contextSize = 256, script = FakeLlamaBridge.tokensOf("ok"), projectorVision = vision, projectorAudio = audio)

    private suspend fun Flow<TokenEvent>.invalidInput(): String = withContext(Dispatchers.Default) {
        val events = withTimeout(10.seconds) { toList() }
        assertIs<InvalidInputException>(assertIs<TokenEvent.Error>(events.single()).exception).message.orEmpty()
    }

    @Test
    fun framesAreValidated() {
        assertFailsWith<IllegalArgumentException> { LlamaVideo.Frames(emptyList(), 2f) }
        for (fps in listOf(0f, -1f, 0.0009f, 1001f, Float.NaN, Float.POSITIVE_INFINITY)) {
            assertFailsWith<IllegalArgumentException>("$fps") { LlamaVideo.Frames(listOf(frame(0)), fps) }
        }
        // The same number of bytes, but not the same size.
        val mixed = assertFailsWith<IllegalArgumentException> { LlamaVideo.Frames(listOf(frame(0), frame(1, width = 2, height = 4)), 2f) }
        assertTrue("frame 1 is 2x4" in mixed.message.orEmpty(), mixed.message)
        assertFailsWith<IllegalArgumentException> { LlamaMultimodalVideo(listOf(ByteArray(3), ByteArray(6)), 2f) }
        // The bounds themselves are valid.
        assertEquals(0.001f, LlamaVideo.Frames(listOf(frame(0)), 0.001f).fps)
        assertEquals(1000f, LlamaVideo.Frames(listOf(frame(0)), 1000f).fps)
    }

    @Test
    fun videosCompareByContentAndPrintSizesOnly() {
        assertEquals(video, LlamaVideo.Frames(List(5) { frame(it) }, fps = 2f))
        assertEquals(video.hashCode(), LlamaVideo.Frames(List(5) { frame(it) }, fps = 2f).hashCode())
        assertNotEquals(video, LlamaVideo.Frames(video.frames, fps = 1f))
        assertNotEquals(video, LlamaVideo.Frames(video.frames.reversed(), fps = 2f))
        assertNotEquals<Any>(video, video.frames)
        assertTrue(video.toString().startsWith("LlamaVideo.Frames(5 frames, 4x2, 2"), video.toString())
    }

    @Test
    fun theFrameListIsCopiedAndThePixelsAreNot() {
        val source = mutableListOf(frame(0), frame(1))
        val copy = LlamaVideo.Frames(source, 2f)
        val pixels = source[1].pixels
        source.clear()
        assertEquals(2, copy.frames.size)
        val raw = copy.toRaw()
        assertEquals(5, raw.kind, "KGGML_LLAMA_MEDIA_VIDEO_RGB")
        assertEquals(RawMedia.KIND_VIDEO_RGB, LlamaMultimodalMedia.KIND_VIDEO_RGB)
        assertEquals(4 to 2, raw.width to raw.height)
        val data = assertIs<LlamaMultimodalVideo>(raw.data)
        assertEquals(2f, data.fps)
        assertSame(pixels, data.frames[1])
    }

    @Test
    fun supportsVideoFollowsTheVisionProjector() = runTest {
        open(bridge()).use { assertTrue(it.supportsVideo) }
        open(bridge(vision = false, audio = true)).use { assertFalse(it.supportsVideo) }
        open(bridge(), projectorPath = null).use { assertFalse(it.supportsVideo) }
    }

    @Test
    fun aVideoIsOneItemWithOneMarker() = runTest {
        val bridge = bridge(audio = true)
        open(bridge).use { engine ->
            assertEquals("ok", engine.generateText("describe", listOf(video, clip), GenerationOptions.GREEDY).text)
            val call = bridge.tokenizes.items.single()
            val m = FakeLlamaBridge.MARKER
            assertEquals("$m\n$m\ndescribe", call.prompt)
            assertEquals(listOf(RawMedia.KIND_VIDEO_RGB, RawMedia.KIND_AUDIO_PCM_F32), call.media.map { it.kind })
            val media = 3 * FakeLlamaBridge.IMAGE_TOKENS + FakeLlamaBridge.AUDIO_TOKENS // three started pairs
            assertEquals("\n\ndescribe".length + 1 + media + 2, engine.sessionTokenCount)
        }
    }

    @Test
    fun chatMessagesCarryVideos() = runTest {
        val bridge = bridge()
        open(bridge).use { engine ->
            assertEquals("ok", engine.chatText(listOf(ChatMessage.user("what happens?", listOf(video))), GenerationOptions.GREEDY).text)
            val call = bridge.tokenizes.items.single()
            assertEquals("<user>${FakeLlamaBridge.MARKER}what happens?</user><assistant>", call.prompt)
            assertEquals(RawMedia.KIND_VIDEO_RGB, call.media.single().kind)
        }
    }

    @Test
    fun aVideoWithoutVisionIsRejectedBeforeTokenizing() = runTest {
        val audioOnly = bridge(vision = false, audio = true)
        open(audioOnly).use { engine ->
            val message = engine.generate("x", listOf(clip, video)).invalidInput()
            assertTrue("media 1 is a video" in message && "does not accept video" in message, message)
        }
        val none = bridge()
        open(none, projectorPath = null).use { engine ->
            assertTrue("projectorPath" in engine.generate("x", listOf(video)).invalidInput())
        }
        assertTrue(audioOnly.tokenizes.items.isEmpty() && none.tokenizes.items.isEmpty(), "nothing reaches the native side")
    }
}
