package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.StopReason
import com.donfuldauer.kggml.core.TokenEvent
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNotEquals
import kotlin.test.assertNull
import kotlin.test.assertSame
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout

/** Audio input (#297): [LlamaAudio], [LlamaMedia] prompts and chats against [FakeLlamaBridge]. */
class LlamaAudioTest {
    private val projector = "/models/mmproj-audio.gguf"
    private val image = LlamaImage.Encoded(FakeLlamaBridge.IMAGE_MAGIC + byteArrayOf(1, 2, 3))
    private val clip = LlamaAudio.Pcm(FloatArray(16_000) { (it % 100) / 100f }, 16_000)
    private val clip16 = LlamaAudio.Pcm16(ShortArray(2 * 44_100) { it.toShort() }, 44_100, channels = 2)
    private val wav = LlamaAudio.Encoded(FakeLlamaBridge.AUDIO_MAGIC + ByteArray(40))

    private suspend fun open(bridge: FakeLlamaBridge, projectorPath: String? = projector): LlamaEngine = openTestEngine(
        bridge,
        contextConfig = LlamaContextConfig(contextLength = 256, batchSize = 8),
        options = LlamaEngineOptions(projectorPath = projectorPath),
    )

    private fun audioBridge(vision: Boolean = false, script: String = "ok") =
        FakeLlamaBridge(contextSize = 256, script = FakeLlamaBridge.tokensOf(script), projectorVision = vision, projectorAudio = true)

    private suspend fun Flow<TokenEvent>.events(): List<TokenEvent> = withContext(Dispatchers.Default) {
        withTimeout(10.seconds) { toList() }
    }

    private fun List<TokenEvent>.text() = filterIsInstance<TokenEvent.Token>().joinToString("") { it.text }

    private fun List<TokenEvent>.invalidInput(): InvalidInputException =
        assertIs<InvalidInputException>(assertIs<TokenEvent.Error>(single()).exception)

    // ---- value types -------------------------------------------------------------------------------------

    @Test
    fun audioValidatesItsFormat() {
        assertFailsWith<IllegalArgumentException> { LlamaAudio.Pcm(FloatArray(0), 16_000) }
        assertFailsWith<IllegalArgumentException> { LlamaAudio.Pcm(FloatArray(10), 999) }
        assertFailsWith<IllegalArgumentException> { LlamaAudio.Pcm(FloatArray(10), 384_001) }
        assertFailsWith<IllegalArgumentException> { LlamaAudio.Pcm(FloatArray(10), 16_000, channels = 0) }
        assertFailsWith<IllegalArgumentException> { LlamaAudio.Pcm(FloatArray(18), 16_000, channels = 9) }
        assertFailsWith<IllegalArgumentException> { LlamaAudio.Pcm(FloatArray(3), 16_000, channels = 2) }
        assertFailsWith<IllegalArgumentException> { LlamaAudio.Pcm16(ShortArray(0), 16_000) }
        assertFailsWith<IllegalArgumentException> { LlamaAudio.Pcm16(ShortArray(5), 48_000, channels = 2) }
        assertFailsWith<IllegalArgumentException> { LlamaAudio.Encoded(ByteArray(0)) }
        // The bounds themselves are valid.
        LlamaAudio.Pcm(FloatArray(8), 1_000, channels = 8)
        LlamaAudio.Pcm16(ShortArray(1), 384_000)
    }

    @Test
    fun audioComparesByContentAndPrintsSizesOnly() {
        assertEquals(LlamaAudio.Pcm(floatArrayOf(0.5f, -0.5f), 16_000), LlamaAudio.Pcm(floatArrayOf(0.5f, -0.5f), 16_000))
        assertEquals(
            LlamaAudio.Pcm(floatArrayOf(0.5f, -0.5f), 16_000).hashCode(),
            LlamaAudio.Pcm(floatArrayOf(0.5f, -0.5f), 16_000).hashCode(),
        )
        assertNotEquals(LlamaAudio.Pcm(floatArrayOf(0.5f, -0.5f), 16_000), LlamaAudio.Pcm(floatArrayOf(0.5f, -0.5f), 8_000))
        assertNotEquals(LlamaAudio.Pcm(floatArrayOf(0.5f, -0.5f), 16_000), LlamaAudio.Pcm(floatArrayOf(0.5f, -0.5f), 16_000, 2))
        assertNotEquals<LlamaAudio>(LlamaAudio.Pcm(floatArrayOf(0f), 16_000), LlamaAudio.Pcm16(shortArrayOf(0), 16_000))
        assertEquals(LlamaAudio.Pcm16(shortArrayOf(1, 2), 8_000, 2), LlamaAudio.Pcm16(shortArrayOf(1, 2), 8_000, 2))
        assertEquals(LlamaAudio.Pcm16(shortArrayOf(1, 2), 8_000).hashCode(), LlamaAudio.Pcm16(shortArrayOf(1, 2), 8_000).hashCode())
        assertNotEquals(LlamaAudio.Pcm16(shortArrayOf(1, 2), 8_000), LlamaAudio.Pcm16(shortArrayOf(1, 3), 8_000))
        assertEquals(LlamaAudio.Encoded(byteArrayOf(1, 2)), LlamaAudio.Encoded(byteArrayOf(1, 2)))
        assertEquals(LlamaAudio.Encoded(byteArrayOf(1, 2)).hashCode(), LlamaAudio.Encoded(byteArrayOf(1, 2)).hashCode())
        assertNotEquals(LlamaAudio.Encoded(byteArrayOf(1, 2)), LlamaAudio.Encoded(byteArrayOf(2, 1)))
        assertEquals("LlamaAudio.Pcm(16000 samples, 16000 Hz, 1 ch)", clip.toString())
        assertEquals("LlamaAudio.Pcm16(88200 samples, 44100 Hz, 2 ch)", clip16.toString())
        assertEquals("LlamaAudio.Encoded(44 bytes)", wav.toString())
    }

    @Test
    fun mediaMapToTheirRawKindsByReference() {
        val pcm = clip.toRaw()
        assertEquals(RawMedia.KIND_AUDIO_PCM_F32, pcm.kind)
        assertEquals(16_000, pcm.sampleRate)
        assertEquals(1, pcm.channels)
        assertSame(clip.samples, pcm.data, "samples are passed by reference, never copied")
        val pcm16 = clip16.toRaw()
        assertEquals(RawMedia.KIND_AUDIO_PCM_S16, pcm16.kind)
        assertEquals(44_100, pcm16.sampleRate)
        assertEquals(2, pcm16.channels)
        assertSame(clip16.samples, pcm16.data)
        val encoded = wav.toRaw()
        assertEquals(RawMedia.KIND_AUDIO_ENCODED, encoded.kind)
        assertSame(wav.bytes, encoded.data)
        assertEquals(0, encoded.sampleRate)
        assertEquals(RawMedia.KIND_IMAGE_ENCODED, (image as LlamaMedia).toRaw().kind)
        // The ABI values of kggml_llama_mtmd.h.
        assertEquals(
            listOf(0, 1, 2, 3, 4),
            listOf(
                RawMedia.KIND_IMAGE_RGB,
                RawMedia.KIND_IMAGE_ENCODED,
                RawMedia.KIND_AUDIO_PCM_F32,
                RawMedia.KIND_AUDIO_PCM_S16,
                RawMedia.KIND_AUDIO_ENCODED,
            ),
        )
        assertEquals(RawMedia.KIND_AUDIO_PCM_S16, LlamaMultimodalMedia.KIND_AUDIO_PCM_S16)
        assertEquals(RawMedia.KIND_AUDIO_ENCODED, LlamaMultimodalMedia.KIND_AUDIO_ENCODED)
    }

    @Test
    fun imageListsBindToTheImageOverloadAndMediaListsToTheMediaOverload() = runTest {
        // Compile-level: a List<LlamaImage> (and an empty list) picks the image overload, which delegates to the media
        // path; a List<LlamaMedia> picks the media overload. Both end up in the same tokenize call.
        val bridge = audioBridge(vision = true)
        open(bridge).use { engine ->
            val images: List<LlamaImage> = listOf(image)
            val media: List<LlamaMedia> = listOf(image, clip)
            engine.generate("x", images).events()
            engine.generate("x", media).events()
            assertEquals("ok", engine.generateText("x", emptyList(), GenerationOptions.GREEDY).text)
            assertEquals(
                listOf(listOf(RawMedia.KIND_IMAGE_ENCODED), listOf(RawMedia.KIND_IMAGE_ENCODED, RawMedia.KIND_AUDIO_PCM_F32)),
                bridge.tokenizes.items.map { call -> call.media.map { it.kind } },
                "the empty list is a text generation: no tokenize call",
            )
        }
    }

    // ---- capabilities ------------------------------------------------------------------------------------

    @Test
    fun capabilitiesFollowTheProjector() = runTest {
        open(audioBridge()).use { engine ->
            assertTrue(engine.supportsAudio)
            assertEquals(16_000, engine.audioSampleRate)
            assertFalse(engine.supportsVision)
        }
        open(FakeLlamaBridge()).use { engine ->
            assertFalse(engine.supportsAudio, "a vision-only projector")
            assertNull(engine.audioSampleRate)
            assertTrue(engine.supportsVision)
        }
        open(FakeLlamaBridge(), projectorPath = null).use { engine ->
            assertFalse(engine.supportsAudio, "no projector")
            assertNull(engine.audioSampleRate)
        }
    }

    @Test
    fun eachMediaItemIsCheckedAgainstTheProjectorBeforeTokenizing() = runTest {
        val visionOnly = FakeLlamaBridge(contextSize = 256)
        open(visionOnly).use { engine ->
            val error = engine.generate("x", listOf(image, clip)).events().invalidInput()
            assertTrue("media 1 is an audio clip" in error.message.orEmpty(), error.message)
            assertTrue("does not accept audio" in error.message.orEmpty(), error.message)
        }
        val audioOnly = audioBridge()
        open(audioOnly).use { engine ->
            val error = engine.generate("x", listOf<LlamaMedia>(clip, wav, image)).events().invalidInput()
            assertTrue("media 2 is an image" in error.message.orEmpty(), error.message)
        }
        assertTrue(visionOnly.tokenizes.items.isEmpty() && audioOnly.tokenizes.items.isEmpty(), "nothing reaches the native side")
        val noProjector = FakeLlamaBridge(contextSize = 256)
        open(noProjector, projectorPath = null).use { engine ->
            assertTrue("projectorPath" in engine.generate("x", listOf(clip)).events().invalidInput().message.orEmpty())
        }
    }

    // ---- generation --------------------------------------------------------------------------------------

    @Test
    fun audioPromptPrependsMarkersInMediaOrderAndStartsANewSession() = runTest {
        val bridge = audioBridge(vision = true, script = "yes")
        open(bridge).use { engine ->
            engine.generateText("old text", GenerationOptions.GREEDY)
            val clearsBefore = bridge.clears.load()
            val events = engine.generate("describe", listOf(clip, image, clip16, wav), GenerationOptions.GREEDY).events()
            assertEquals("yes", events.text())
            assertEquals(StopReason.END_OF_GENERATION, assertIs<TokenEvent.Completed>(events.last()).stopReason)
            assertTrue(bridge.clears.load() > clearsBefore, "the KV cache is cleared first")

            val call = bridge.tokenizes.items.single()
            val m = FakeLlamaBridge.MARKER
            assertEquals("$m\n$m\n$m\n$m\ndescribe", call.prompt, "one marker per item, in media order")
            assertEquals(
                listOf(RawMedia.KIND_AUDIO_PCM_F32, RawMedia.KIND_IMAGE_ENCODED, RawMedia.KIND_AUDIO_PCM_S16, RawMedia.KIND_AUDIO_ENCODED),
                call.media.map { it.kind },
            )
            assertSame(clip.samples, call.media[0].data)
            assertSame(clip16.samples, call.media[2].data)
            assertEquals(44_100, call.media[2].sampleRate)
            assertEquals(2, call.media[2].channels)
            assertSame(wav.bytes, call.media[3].data)

            val media = FakeLlamaBridge.IMAGE_TOKENS + 3 * FakeLlamaBridge.AUDIO_TOKENS
            val positions = "\n".repeat(4).length + "describe".length + 1 + media // prepended markers end in newlines
            assertEquals(positions + 3, engine.sessionTokenCount, "text + media positions + the generated tokens")
            assertFalse("chunks" in bridge.live.values)

            // A text follow-up never reuses media positions as a prefix.
            val decodesBefore = bridge.decodes.items.size
            engine.generateText("x", GenerationOptions.GREEDY)
            assertEquals(0, bridge.decodes.items[decodesBefore].pos0)
        }
    }

    @Test
    fun explicitMarkersAreKeptAndCountedAgainstTheMedia() = runTest {
        val bridge = audioBridge()
        open(bridge).use { engine ->
            val prompt = "USER: ${LlamaEngine.MEDIA_MARKER} transcribe this ASSISTANT:"
            assertEquals("ok", engine.generateText(prompt, listOf<LlamaMedia>(clip), GenerationOptions.GREEDY).text)
            assertEquals(prompt, bridge.tokenizes.items.single().prompt)
            val twoMarkers = "${LlamaEngine.MEDIA_MARKER} ${LlamaEngine.MEDIA_MARKER}"
            assertTrue("media markers" in engine.generate(twoMarkers, listOf(clip)).events().invalidInput().message.orEmpty())
        }
    }

    @Test
    fun unconvertibleAudioIsInvalidInputAndLeaksNothing() = runTest {
        val bridge = audioBridge()
        open(bridge).use { engine ->
            val random = LlamaAudio.Encoded(byteArrayOf(9, 9, 9, 9))
            assertIs<InvalidInputException>(engine.generate("x", listOf(random)).events().invalidInput())
            // One sample at 48 kHz is less than 2 samples at the projector's 16 kHz.
            val tiny = LlamaAudio.Pcm(floatArrayOf(0.1f), 48_000)
            assertTrue("media 0" in engine.generate("x", listOf(tiny)).events().invalidInput().message.orEmpty())
            assertTrue(bridge.evals.items.isEmpty())
            assertEquals(setOf("model", "context", "mtmd"), bridge.live.values.toSet(), "no chunks or sampler leak")
            assertEquals("ok", engine.generateText("x", listOf(clip), GenerationOptions.GREEDY).text, "engine stays usable")
        }
    }

    @Test
    fun longClipThatDoesNotFitTheContextIsRejectedBeforeEvaluation() = runTest {
        val bridge = FakeLlamaBridge(contextSize = 16, projectorAudio = true)
        openTestEngine(bridge, options = LlamaEngineOptions(projectorPath = projector)).use { engine ->
            // 95 s at 16 kHz: four 30 s chunks of AUDIO_TOKENS each, more than the 16-position context.
            val long = LlamaAudio.Pcm16(ShortArray(95 * 16_000), 16_000)
            val error = engine.generate("x", listOf(long)).events().invalidInput()
            assertTrue("1 media item(s) needs" in error.message.orEmpty(), error.message)
            assertTrue(bridge.evals.items.isEmpty())
        }
    }

    @Test
    fun cancellationDuringAudioEvaluationClearsTheSession() = runTest {
        val bridge = audioBridge(script = "never")
        open(bridge).use { engine ->
            bridge.onEval = { b, context ->
                b.requestAbort(context) // between chunks, as abortActiveGeneration() would
                LlamaStatus.OK
            }
            val error = assertIs<TokenEvent.Error>(engine.generate("x", listOf(clip)).events().single())
            assertIs<InferenceCancelledException>(error.exception)
            assertEquals(0, engine.sessionTokenCount)
            bridge.onEval = { _, _ -> LlamaStatus.OK }
            assertEquals("never", engine.generateText("x", listOf(clip), GenerationOptions.GREEDY).text)
        }
    }

    // ---- chat --------------------------------------------------------------------------------------------

    @Test
    fun chatMessagesCarryMixedMediaInOrder() = runTest {
        val bridge = audioBridge(vision = true, script = "cat")
        open(bridge).use { engine ->
            val m = FakeLlamaBridge.MARKER
            val messages = listOf(
                ChatMessage.user("listen", listOf(clip, image)),
                ChatMessage.assistant("ok"),
                ChatMessage.user("and $m", listOf(wav)),
            )
            assertEquals("cat", engine.chatText(messages, GenerationOptions.GREEDY).text)
            val call = bridge.tokenizes.items.single()
            assertEquals("<user>$m${m}listen</user><assistant>ok</assistant><user>and $m</user><assistant>", call.prompt)
            assertEquals(
                listOf(RawMedia.KIND_AUDIO_PCM_F32, RawMedia.KIND_IMAGE_ENCODED, RawMedia.KIND_AUDIO_ENCODED),
                call.media.map { it.kind },
            )
            assertSame(clip.samples, call.media[0].data)
        }
    }

    @Test
    fun onlyUserMessagesCarryMediaAndUserCopiesTheList() {
        assertFailsWith<IllegalArgumentException> { ChatMessage(ChatRole.ASSISTANT, "x", listOf(clip)) }
        assertFailsWith<IllegalArgumentException> { ChatMessage(ChatRole.SYSTEM, "x", listOf(wav)) }
        val media = mutableListOf<LlamaMedia>(clip, image)
        val user = ChatMessage.user("u", media)
        media.clear()
        assertEquals(listOf(clip, image), user.media)
        assertEquals(ChatMessage(ChatRole.USER, "u", listOf(clip, image)), user, "audio compares by content")
    }

    @Test
    fun audioChatOnAVisionOnlyProjectorIsInvalidInput() = runTest {
        open(FakeLlamaBridge(contextSize = 256)).use { engine ->
            val error = engine.chat(listOf(ChatMessage.user("hi", listOf(clip)))).events().invalidInput()
            assertTrue("does not accept audio" in error.message.orEmpty(), error.message)
        }
    }
}
