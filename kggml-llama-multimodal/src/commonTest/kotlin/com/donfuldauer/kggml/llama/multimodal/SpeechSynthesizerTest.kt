package com.donfuldauer.kggml.llama.multimodal

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.BackendUnavailableException
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.core.NativeErrorCode
import com.donfuldauer.kggml.core.NativeFailureException
import com.donfuldauer.kggml.testing.awaitCondition
import kotlin.concurrent.atomics.AtomicInt
import kotlin.concurrent.atomics.plusAssign
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNotEquals
import kotlin.test.assertNull
import kotlin.test.assertSame
import kotlin.test.assertTrue
import kotlinx.coroutines.flow.onEach
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest

class SpeechSynthesizerTest {
    @Test
    fun speaksEverySentenceInOrder() = runTest {
        val bridge = FakeSpeechBridge(chunksPerSegment = 2)
        openTestSpeech(bridge).use { speech ->
            val chunks = speech.speak("One. Two! Three?").toList()
            assertEquals(listOf("One.", "Two!", "Three?"), bridge.begins.items.map { it.text })
            assertEquals(listOf(1f, 1f, 2f, 2f, 3f, 3f), chunks.map { it.first() })
            assertTrue(chunks.all { it.size == FakeSpeechBridge.CHUNK })
            assertFalse(speech.isSpeaking)
        }
    }

    @Test
    fun nothingToSayCompletesWithoutAudio() = runTest {
        val bridge = FakeSpeechBridge()
        openTestSpeech(bridge).use { speech ->
            for (text in listOf("", " \n", "...", "\uD83D\uDE00 !")) assertEquals(emptyList(), speech.speak(text).toList())
        }
        assertEquals(emptyList(), bridge.begins.items)
    }

    @Test
    fun describesTheModel() = runTest {
        openTestSpeech(FakeSpeechBridge()).use { speech ->
            assertEquals(FakeSpeechBridge.RATE, speech.sampleRate)
            assertEquals(FakeSpeechBridge.VOICES, speech.supportedVoices)
            assertTrue(speech.supportsSpeakerReference)
            assertEquals("/models/tts.gguf", speech.modelPath)
            assertEquals("/models/mmproj.gguf", speech.projectorPath)
            assertEquals(ComputeBackend.CPU_ONLY, speech.activeBackend)
            assertNull(speech.activeDeviceName)
            assertNull(speech.backendFallbackReason)
        }
    }

    @Test
    fun passesTheOptions() = runTest {
        val bridge = FakeSpeechBridge()
        val clip = SpeakerReference(FloatArray(8), 16_000)
        openTestSpeech(bridge).use { speech ->
            val _ = speech.speak("a", SpeechOptions(voice = "second", language = "en-gb", seed = 7)).toList()
            val _ = speech.speak("a", SpeechOptions(speakerReference = clip)).toList()
        }
        val (named, cloned) = bridge.begins.items.map { it.options }
        assertEquals("second", named.voice)
        assertEquals("en-gb", named.language)
        assertEquals(7, named.seed)
        assertNull(named.speaker)
        assertNull(cloned.voice)
        assertSame(clip.samples, cloned.speaker) // never copied in Kotlin
        assertEquals(16_000, cloned.speakerRate)
        assertEquals(RawSpeechOptions.RANDOM_SEED, cloned.seed)
    }

    @Test
    fun rejectsWhatTheModelCannotDo() = runTest {
        openTestSpeech(FakeSpeechBridge(speakerReference = false)).use { speech ->
            val unknown = assertFailsWith<InvalidInputException> { speech.speak("a", SpeechOptions(voice = "third")) }
            assertTrue("first, second" in unknown.message.orEmpty(), unknown.message)
            assertFailsWith<InvalidInputException> {
                speech.speak("a", SpeechOptions(speakerReference = SpeakerReference(FloatArray(8), 16_000)))
            }
        }
    }

    @Test
    fun nativeFailuresAreTypedAndLeaveTheEngineUsable() = runTest {
        val bridge = FakeSpeechBridge(beginStatus = { if (it == "Bad.") NativeErrorCode.INVALID_INPUT.code else 0 })
        openTestSpeech(bridge).use { speech ->
            val received = mutableListOf<FloatArray>()
            val e = assertFailsWith<InvalidInputException> {
                speech.speak("Good. Bad. Never.").onEach { received += it }.toList()
            }
            assertTrue("fake detail" in e.message.orEmpty(), e.message)
            assertEquals(3, received.size, "the audio before the failure arrives")
            bridge.nextStatus = { if (it == 2) NativeErrorCode.NATIVE_FAILURE.code else 0 }
            assertFailsWith<NativeFailureException> { speech.speak("Good.").toList() }
            bridge.nextStatus = { 0 }
            assertEquals(3, speech.speak("Good.").toList().size)
        }
    }

    @Test
    fun abortWhileTheCollectorHoldsAChunkStopsTheSpeech() = runTest {
        val bridge = FakeSpeechBridge(chunksPerSegment = 10_000)
        openTestSpeech(bridge).use { speech ->
            var received = 0
            assertFailsWith<InferenceCancelledException> {
                speech.speak("One.").onEach { if (++received == 1) assertTrue(speech.abortActiveSpeech()) }.toList()
            }
            assertTrue(received < 10_000)
            assertFalse(speech.abortActiveSpeech())
        }
    }

    @Test
    fun abortWhileTheLastChunkWaitsForTheCollectorFailsTheSpeech() = runTest {
        // One chunk per sentence: the collector holds the first, the flow buffers 64, the engine waits to send the last.
        val sentences = 66
        val generated = AtomicInt(0)
        val bridge = FakeSpeechBridge(chunksPerSegment = 1, audioInLastChunk = true, nextStatus = {
            generated += 1
            0
        })
        openTestSpeech(bridge).use { speech ->
            var received = 0
            assertFailsWith<InferenceCancelledException> {
                speech.speak("One. ".repeat(sentences)).onEach {
                    if (++received == 1) {
                        awaitCondition { generated.load() == sentences }
                        assertTrue(speech.abortActiveSpeech())
                    }
                }.toList()
            }
            assertEquals(sentences, received, "the audio before the failure arrives")
            assertEquals(2, speech.speak("One. Two.").toList().size, "the abort does not reach the next speech")
        }
    }

    @Test
    fun loadPassesTheBackendConfig() = runTest {
        val bridge = FakeSpeechBridge()
        val config = BackendConfig(ComputeBackend.GPU_VULKAN, gpuLayers = 3, cpuThreads = 2, useFlashAttention = true, useMmap = false)
        val all = setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_VULKAN)
        openTestSpeech(bridge, config, all).use { assertEquals(ComputeBackend.GPU_VULKAN, it.activeBackend) }
        openTestSpeech(bridge, BackendConfig(useFlashAttention = false), all).use {
            assertEquals(ComputeBackend.CPU_ONLY, it.activeBackend)
            assertEquals(SpeechSynthesizer.AUTO_REASON, it.backendFallbackReason)
        }
        val (gpu, auto) = bridge.loads.items
        assertEquals(RawSpeechParams("/models/tts.gguf", "/models/mmproj.gguf", 2, 3, 2, 1, useMmap = false), gpu)
        assertEquals(RawSpeechParams("/models/tts.gguf", "/models/mmproj.gguf", 0, 0, 0, 0, useMmap = true), auto)
        awaitCondition { bridge.live.isEmpty() }
    }

    @Test
    fun anUnavailableGpuFallsBackOnlyWhenAllowed() = runTest {
        val bridge = FakeSpeechBridge(loadStatus = { if (it == 0) 0 else NativeErrorCode.BACKEND_UNAVAILABLE.code })
        val config = BackendConfig(ComputeBackend.GPU_VULKAN)
        val all = setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_VULKAN)
        openTestSpeech(bridge, config, all).use {
            assertEquals(ComputeBackend.CPU_ONLY, it.activeBackend)
            assertEquals("fake detail", it.backendFallbackReason)
        }
        assertFailsWith<BackendUnavailableException> {
            openTestSpeech(bridge, config, all, SpeechSynthesizerOptions(allowBackendFallback = false))
        }
    }

    @Test
    fun failedLoadsLeakNothing() = runTest {
        val broken = FakeSpeechBridge(loadStatus = { NativeErrorCode.MODEL_LOAD_FAILED.code })
        assertFailsWith<ModelLoadException> { openTestSpeech(broken) }
        val noInfo = FakeSpeechBridge(infoStatus = NativeErrorCode.NATIVE_FAILURE.code)
        assertFailsWith<NativeFailureException> { openTestSpeech(noInfo) }
        awaitCondition { noInfo.live.isEmpty() }
        val unloadable = SpeechBridgeHolder { error("no library") }
        assertTrue("no library" in assertFailsWith<NativeFailureException> { unloadable.get() }.message.orEmpty())
    }

    @Test
    fun validatesArguments() {
        assertFailsWith<IllegalArgumentException> { SpeechModelFiles("", "b") }
        assertFailsWith<IllegalArgumentException> { SpeechModelFiles("a", "b\u0000") }
        val clip = SpeakerReference(floatArrayOf(0.5f), 24_000)
        assertFailsWith<IllegalArgumentException> { SpeechOptions(voice = "a", speakerReference = clip) }
        assertFailsWith<IllegalArgumentException> { SpeechOptions(voice = " ") }
        assertFailsWith<IllegalArgumentException> { SpeechOptions(language = "\u0000") }
        assertFailsWith<IllegalArgumentException> { SpeechOptions(seed = -1) }
        assertFailsWith<IllegalArgumentException> { SpeakerReference(FloatArray(0), 24_000) }
        assertFailsWith<IllegalArgumentException> { SpeakerReference(FloatArray(1), 999) }
        assertFailsWith<IllegalArgumentException> { SpeakerReference(FloatArray(30_001), 1_000) }
        assertEquals(clip, SpeakerReference(floatArrayOf(0.5f), 24_000))
        assertEquals(clip.hashCode(), SpeakerReference(floatArrayOf(0.5f), 24_000).hashCode())
        assertNotEquals(clip, SpeakerReference(floatArrayOf(0.5f), 16_000))
        assertEquals("SpeakerReference(1 samples, 24000 Hz)", clip.toString())
        assertContentEquals(floatArrayOf(0.5f), clip.samples)
    }

    @Test
    fun aModelWithoutVoicesNeedsASpeakerReference() = runTest {
        openTestSpeech(FakeSpeechBridge(voices = emptyList())).use { speech ->
            val failure = assertFailsWith<InvalidInputException> { speech.speak("Hello.") }
            assertTrue("speakerReference" in failure.message.orEmpty(), failure.message)
            val clip = SpeakerReference(FloatArray(16) { 0.1f }, 16_000)
            assertTrue(speech.speak("Hello.", SpeechOptions(speakerReference = clip)).toList().isNotEmpty())
        }
    }
}
