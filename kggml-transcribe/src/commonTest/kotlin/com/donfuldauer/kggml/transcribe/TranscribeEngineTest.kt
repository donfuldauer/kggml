package com.donfuldauer.kggml.transcribe

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.BackendUnavailableException
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.core.NativeFailureException
import com.donfuldauer.kggml.core.OutOfMemoryException
import com.donfuldauer.kggml.core.SpeechOptions
import com.donfuldauer.kggml.core.TranscriptionSegment
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.test.runTest

/** [TranscribeEngine] over [FakeTranscribeBridge]: loading, backend selection, one-shot transcription (#402). */
class TranscribeEngineTest {
    @Test
    fun loadsTheModelAndReportsWhatItIs() = runTest {
        val bridge = FakeTranscribeBridge()
        val engine = openTestEngine(bridge)
        assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
        assertNull(engine.backendFallbackReason)
        assertNull(engine.activeDeviceName)
        assertEquals(TranscribeModelInfo("moonshine_streaming", "tiny", listOf("en"), false, true), engine.modelInfo)
        assertEquals(listOf("en"), engine.supportedLanguages)
        assertFalse(engine.isMultilingual)
        assertFalse(engine.isTranscribing)
        assertEquals("/models/moonshine-streaming-tiny.gguf", bridge.inits.items.single().modelPath)
        engine.closeAndAwait()
        assertTrue(engine.isClosed)
        assertTrue(bridge.live.isEmpty())
        assertEquals(1, bridge.frees.items.size)
    }

    @Test
    fun theModelsStreamChunkSizesAreReported() = runTest {
        val engine = openTestEngine(FakeTranscribeBridge(chunkSizesMs = listOf(1_120, 560, 320, 80)))
        assertEquals(listOf(1_120, 560, 320, 80), engine.modelInfo.streamChunkSizesMs)
        engine.close()
    }

    @Test
    fun aStreamChunkSizeTheModelDoesNotOfferFailsTheConstruction() = runTest {
        val bridge = FakeTranscribeBridge(chunkSizesMs = listOf(1_120, 560, 320, 80))
        val notOffered = assertFailsWith<InvalidInputException> {
            openTestEngine(bridge, options = TranscribeEngineOptions(streamChunkMs = 100))
        }
        assertContains(notOffered.message.orEmpty(), "[1120, 560, 320, 80]")
        val noMenu = assertFailsWith<InvalidInputException> {
            openTestEngine(FakeTranscribeBridge(), options = TranscribeEngineOptions(streamChunkMs = 320))
        }
        assertContains(noMenu.message.orEmpty(), "no stream chunk size to choose")
        assertTrue(bridge.live.isEmpty(), "the context of a refused engine is freed")
    }

    @Test
    fun threadsAndMmapReachTheContextParams() = runTest {
        val bridge = FakeTranscribeBridge()
        openTestEngine(bridge, config = BackendConfig(ComputeBackend.CPU_ONLY, cpuThreads = 3, useMmap = false)).close()
        openTestEngine(bridge, config = BackendConfig.CPU).close()
        val (explicit, auto) = bridge.inits.items
        assertEquals(3, explicit.threads)
        assertFalse(explicit.useMmap)
        assertEquals(0, auto.threads, "AUTO_THREADS lets transcribe.cpp pick the performance cores")
        assertEquals(TranscribeBackendKind.CPU, auto.backend)
    }

    @Test
    fun anUnavailableGpuFallsBackToTheCpuWithTheReason() = runTest {
        val bridge = FakeTranscribeBridge(
            initStatus = { if (it == TranscribeBackendKind.VULKAN) TranscribeStatus.BACKEND_UNAVAILABLE else TranscribeStatus.OK },
        )
        val engine = openTestEngine(
            bridge,
            config = BackendConfig(ComputeBackend.GPU_VULKAN),
            available = setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_VULKAN),
        )
        assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
        assertContains(engine.backendFallbackReason.orEmpty(), "init failed for backend")
        assertEquals(listOf(TranscribeBackendKind.VULKAN, TranscribeBackendKind.CPU), bridge.inits.items.map { it.backend })
        engine.close()
    }

    @Test
    fun theModelInfoBackendWinsOverTheRequestedOne() = runTest {
        val engine = openTestEngine(
            FakeTranscribeBridge(reportedBackend = "Metal"),
            config = BackendConfig(ComputeBackend.GPU_METAL),
            available = setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_METAL),
        )
        assertEquals(ComputeBackend.GPU_METAL, engine.activeBackend)
        engine.close()
    }

    @Test
    fun noFallbackMeansBackendUnavailable() = runTest {
        val bridge = FakeTranscribeBridge(initStatus = { TranscribeStatus.BACKEND_UNAVAILABLE })
        assertFailsWith<BackendUnavailableException> {
            openTestEngine(
                bridge,
                config = BackendConfig(ComputeBackend.GPU_VULKAN),
                available = setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_VULKAN),
                options = TranscribeEngineOptions(allowBackendFallback = false),
            )
        }
        assertEquals(1, bridge.inits.items.size)
    }

    @Test
    fun aModelThatFailsToLoadThrowsModelLoadException() = runTest {
        val bridge = FakeTranscribeBridge(initStatus = { TranscribeStatus.MODEL_LOAD_FAILED })
        val e = assertFailsWith<ModelLoadException> { openTestEngine(bridge) }
        assertContains(e.message.orEmpty(), "kggml_transcribe_init_from_file")
        assertTrue(bridge.live.isEmpty())
    }

    @Test
    fun nativeInfoSplitsTheFamilies() {
        val info = TranscribeEngine.nativeInfo(FakeTranscribeBridge())
        assertEquals(listOf("moonshine_streaming", "other"), info.families)
        assertEquals("fake-transcribe", info.transcribeCppVersion)
        assertEquals("1.0.0", info.moduleVersion)
    }

    @Test
    fun transcribesSixteenKilohertzMonoInPlace() = runTest {
        val bridge = FakeTranscribeBridge()
        val engine = openTestEngine(bridge)
        val audio = FakeTranscribeBridge.tone(1.5)
        val result = engine.transcribe(audio, options = SpeechOptions(language = "en"))
        assertEquals("hello world", result.text)
        assertEquals(listOf(TranscriptionSegment(" hello world", 0, 1_500)), result.segments)
        assertEquals("en", result.language)
        assertEquals(1_500L, result.audioDurationMs)
        assertEquals(audio.size to "en", bridge.runs.items.single())
        engine.close()
    }

    @Test
    fun otherRatesAndChannelsAreResampledFirst() = runTest {
        val bridge = FakeTranscribeBridge()
        val engine = openTestEngine(bridge)
        val result = engine.transcribe(FakeTranscribeBridge.tone(1.0, rate = 48_000, channels = 2), 48_000, 2)
        assertEquals(16_000, bridge.runs.items.single().first)
        assertEquals(1_000L, result.audioDurationMs)
        assertEquals("en", result.language, "a single-language model reports its language")
        engine.close()
    }

    @Test
    fun emptyAudioNeedsNoConversion() = runTest {
        val bridge = FakeTranscribeBridge(runText = { "" })
        val engine = openTestEngine(bridge)
        for ((rate, channels) in listOf(16_000 to 1, 48_000 to 1, 44_100 to 2)) {
            val result = engine.transcribe(FloatArray(0), rate, channels)
            assertEquals("", result.text)
            assertEquals(0L, result.audioDurationMs)
        }
        engine.close()
    }

    @Test
    fun aClipShorterThanTheShortestRunIsZeroPadded() = runTest {
        val bridge = FakeTranscribeBridge(family = "parakeet", minRunSamples = 160, runText = { "" })
        val engine = openTestEngine(bridge)
        assertEquals("", engine.transcribe(FloatArray(100) { 0.01f }).text)
        assertEquals(6L, engine.transcribe(FloatArray(100) { 0.01f }).audioDurationMs, "the clip's own duration")
        assertEquals("", engine.transcribe(FloatArray(400) { 0.01f }, sampleRate = 48_000, channels = 2).text)
        assertEquals("", engine.transcribe(FloatArray(1_601)).text)
        assertEquals(listOf(1_600, 1_600, 1_600, 1_601), bridge.runs.items.map { it.first })
        engine.close()
    }

    @Test
    fun audioLongerThanOneDecodeIsRejectedBeforeItIsConverted() = runTest {
        val bridge = FakeTranscribeBridge()
        val engine = openTestEngine(bridge)
        // 90 s at 1 kHz: rejected from its resampled length, before a 16 kHz buffer is allocated.
        val e = assertFailsWith<InvalidInputException> { engine.transcribe(FloatArray(90_000), sampleRate = 1_000) }
        assertContains(e.message.orEmpty(), "81920")
        assertFailsWith<InvalidInputException> { engine.transcribe(FloatArray(1_310_721)) }
        assertTrue(bridge.runs.items.isEmpty())
        assertEquals("hello world", engine.transcribe(FloatArray(1_310_720)).text, "exactly 81.92 s is one decode")
        engine.close()
    }

    @Test
    fun theLengthLimitOfAMoonshineDecodeDoesNotApplyToOtherFamilies() = runTest {
        val engine = openTestEngine(FakeTranscribeBridge(family = "parakeet"))
        assertEquals(90_000L, engine.transcribe(FloatArray(90_000), sampleRate = 1_000).audioDurationMs)
        assertEquals(82_000L, engine.transcribe(FloatArray(82 * 16_000)).audioDurationMs)
        engine.close()
    }

    @Test
    fun malformedInputIsRejected() = runTest {
        val engine = openTestEngine(FakeTranscribeBridge())
        val audio = FakeTranscribeBridge.tone(0.5)
        assertFailsWith<InvalidInputException> { engine.transcribe(audio, sampleRate = 999) }
        assertFailsWith<InvalidInputException> { engine.transcribe(audio, channels = 0) }
        assertFailsWith<InvalidInputException> { engine.transcribe(audio, channels = 9) }
        assertFailsWith<InvalidInputException> { engine.transcribe(FloatArray(3), channels = 2) }
        assertFailsWith<InvalidInputException> { engine.transcribe(audio, options = SpeechOptions(language = "de")) }
        assertFailsWith<InvalidInputException> { engine.transcribe(floatArrayOf(Float.NaN, 0f)) }
        assertFailsWith<InvalidInputException> { engine.transcribeStream(flowOf(audio), sampleRate = 400_000) }
        assertFailsWith<InvalidInputException> {
            engine.transcribeStream(flowOf(audio), options = com.donfuldauer.kggml.core.SpeechStreamOptions(SpeechOptions(language = "fr")))
        }
        engine.close()
    }

    @Test
    fun nativeFailuresAreTyped() = runTest {
        val bridge = FakeTranscribeBridge(inferenceStatus = TranscribeStatus.OUT_OF_MEMORY)
        val engine = openTestEngine(bridge)
        assertFailsWith<OutOfMemoryException> { engine.transcribe(FakeTranscribeBridge.tone(0.5)) }
        bridge.inferenceStatus = TranscribeStatus.NATIVE_FAILURE
        val e = assertFailsWith<NativeFailureException> { engine.transcribe(FakeTranscribeBridge.tone(0.5)) }
        assertContains(e.message.orEmpty(), "forced failure")
        bridge.inferenceStatus = TranscribeStatus.OK
        assertEquals("hello world", engine.transcribe(FakeTranscribeBridge.tone(0.5)).text)
        engine.close()
    }

    @Test
    fun blankTranscriptsHaveNoSegments() = runTest {
        val engine = openTestEngine(FakeTranscribeBridge(runText = { "  " }))
        val result = engine.transcribe(FakeTranscribeBridge.tone(0.5))
        assertEquals("", result.text)
        assertTrue(result.segments.isEmpty())
        engine.close()
    }

    @Test
    fun aMultilingualModelWithoutDetectionReportsNoLanguageUnlessHinted() = runTest {
        val bridge = FakeTranscribeBridge(languages = listOf("en", "es"))
        val engine = openTestEngine(bridge)
        assertTrue(engine.isMultilingual)
        val audio = FakeTranscribeBridge.tone(1.0)
        assertNull(engine.transcribe(audio).language)
        assertEquals("es", engine.transcribe(audio, options = SpeechOptions(language = "es")).language)
        assertFailsWith<InvalidInputException> { engine.transcribe(audio, options = SpeechOptions(language = "fr")) }
        engine.close()
    }

    @Test
    fun aModelWithoutDeclaredLanguagesTakesAnyHint() = runTest {
        val bridge = FakeTranscribeBridge(languages = emptyList())
        val engine = openTestEngine(bridge)
        assertFalse(engine.isMultilingual)
        val result = engine.transcribe(FakeTranscribeBridge.tone(1.0), options = SpeechOptions(language = "xx"))
        assertEquals("xx", result.language)
        assertEquals("xx", bridge.runs.items.last().second)
        engine.close()
    }

    @Test
    fun anUnknownNativeBackendNameKeepsTheRequestedBackend() = runTest {
        val engine = openTestEngine(FakeTranscribeBridge(reportedBackend = "cuda"))
        assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
        engine.close()
    }

    @Test
    fun aLanguageWithoutTextIsEmpty() = runTest {
        val fake = FakeTranscribeBridge()
        val bridge = object : NativeTranscribeBridge by fake {
            override fun language(context: Long, index: Int): RawTextResult = RawTextResult(TranscribeStatus.OK)
        }
        val engine = openTestEngine(bridge)
        assertEquals(listOf(""), engine.supportedLanguages)
        engine.close()
    }

    @Test
    fun nativeInfoSkipsEmptyFamilies() {
        val bridge = object : NativeTranscribeBridge by FakeTranscribeBridge() {
            override fun families(): String = "moonshine_streaming,, "
        }
        assertEquals(listOf("moonshine_streaming"), TranscribeEngine.nativeInfo(bridge).families)
    }

    @Test
    fun stereoAudioAtTheModelRateIsDownmixed() = runTest {
        val bridge = FakeTranscribeBridge()
        val engine = openTestEngine(bridge)
        val result = engine.transcribe(FakeTranscribeBridge.tone(1.0, channels = 2), sampleRate = 16_000, channels = 2)
        assertEquals(16_000, bridge.runs.items.single().first)
        assertEquals(1_000, result.audioDurationMs)
        engine.close()
    }

    @Test
    fun audioTheConverterCannotSizeIsAnInputError() = runTest {
        val bridge = object : NativeTranscribeBridge by FakeTranscribeBridge() {
            override fun pcmResampledLength(frames: Long, sampleRate: Int): Long = -1L
        }
        val engine = openTestEngine(bridge)
        assertFailsWith<InvalidInputException> { engine.transcribe(FakeTranscribeBridge.tone(1.0, rate = 44_100), sampleRate = 44_100) }
        engine.close()
    }
}
