package com.donfuldauer.kggml.samples.showcase.whisper

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.core.TranscriptionWord
import com.donfuldauer.kggml.whisper.SileroVadOptions
import com.donfuldauer.kggml.whisper.StreamingOptions
import com.donfuldauer.kggml.whisper.TimestampOptions
import com.donfuldauer.kggml.whisper.WhisperDecoding
import com.donfuldauer.kggml.whisper.streaming.VadDetector
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlin.time.Duration
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest

@OptIn(ExperimentalCoroutinesApi::class)
class WhisperStudioControllerTest {
    private class Harness(
        scope: TestScope,
        val factory: FakeTranscriberFactory = FakeTranscriberFactory(),
        val capture: FakeAudioCapture? = FakeAudioCapture(),
        files: Map<String, ByteArray> = emptyMap(),
        modelPath: String = "/models/ggml-tiny.en.bin",
        backgroundStressSupported: Boolean = false,
    ) {
        val controller = WhisperStudioController(
            // Not backgroundScope: advanceUntilIdle() only drives foreground tasks. Work left running at the end of
            // a test (an open stream) is simply abandoned with this unparented scope.
            scope = CoroutineScope(StandardTestDispatcher(scope.testScheduler) + Job()),
            factory = factory,
            capture = capture,
            readFile = { path -> files[path] ?: throw IllegalArgumentException("No such file: $path") },
            ioDispatcher = StandardTestDispatcher(scope.testScheduler),
            initialModelPath = modelPath,
            backgroundStressSupported = backgroundStressSupported,
            maxLevels = 4,
            timeSource = scope.testScheduler.timeSource,
        )
        val state get() = controller.state.value
        val transcriber get() = factory.opened.last()

        /** One live dictation of a single 100 ms chunk, stopped so its turn is committed. */
        fun TestScope.dictate() {
            controller.startLive()
            advanceUntilIdle()
            capture!!.sendMs(100)
            advanceUntilIdle()
            controller.stop()
            advanceUntilIdle()
        }
    }

    private fun TestScope.dictateWith(h: Harness) = with(h) { dictate() }

    private companion object {
        const val VAD_MODEL = "/models/ggml-silero-v6.2.0.bin"
    }

    @Test
    fun initialStateReflectsMicrophoneAndModelPath() = runTest {
        val h = Harness(this, modelPath = "")
        assertTrue(h.state.micAvailable)
        assertEquals(StudioActivity.IDLE, h.state.activity)
        assertFalse(h.state.canStartLive, "no model path yet")
        h.controller.setModelPath("/m.bin")
        assertTrue(h.state.canStartLive)
        assertFalse(h.state.canTranscribeFile, "no file path yet")
        h.controller.setFilePath("/a.wav")
        assertTrue(h.state.canTranscribeFile)
        assertEquals(ComputeBackend.AUTO, h.state.selectedBackend)
        assertNull(h.state.activeBackend)
    }

    @Test
    fun withoutMicrophoneLiveDictationIsDisabled() = runTest {
        val h = Harness(this, capture = null)
        assertFalse(h.state.micAvailable)
        assertFalse(h.state.canStartLive)
        h.controller.startLive()
        advanceUntilIdle()
        assertTrue(h.factory.opened.isEmpty())
    }

    @Test
    fun liveDictationStreamsPartialsThenCommitsOnStop() = runTest {
        val h = Harness(this)
        val mic = h.capture!!
        h.controller.selectBackend(ComputeBackend.GPU_METAL)
        h.controller.startLive()
        advanceUntilIdle()

        assertEquals(StudioActivity.LISTENING, h.state.activity)
        assertEquals(BackendConfig(backend = ComputeBackend.GPU_METAL), h.transcriber.config)
        assertEquals(ComputeBackend.GPU_METAL, h.state.activeBackend)
        assertTrue(h.state.usesGpu)
        assertEquals(CaptureFormat(48_000, 1), h.state.captureFormat)
        assertEquals(TranscriptSource.LIVE, h.state.source)
        assertTrue(h.state.canStop)

        mic.sendMs(100, amplitude = 0.5f)
        mic.sendMs(100, amplitude = 0.5f)
        advanceUntilIdle()
        assertEquals(200, h.state.capturedMs)
        assertEquals(listOf(0.5f, 0.5f), h.state.levels)
        val partial = assertNotNull(h.state.partial)
        assertEquals("word1 word2", partial.text)
        assertEquals(200, partial.endMs)
        assertEquals(0, partial.lagMs)
        assertTrue(h.state.committed.isEmpty())

        repeat(4) { mic.sendMs(100, amplitude = 0.1f) }
        advanceUntilIdle()
        assertEquals(4, h.state.levels.size, "waveform keeps only the most recent levels")
        assertEquals(0.1f, h.state.levels.last(), 1e-6f)

        h.controller.stop()
        advanceUntilIdle()
        assertEquals(StudioActivity.IDLE, h.state.activity)
        assertNull(h.state.partial)
        assertEquals(
            listOf(TranscriptLine(0, "word1 word2 word3 word4 word5 word6.", 0, 600)),
            h.state.committed,
        )
        assertEquals("0:00.0 → 0:00.6", h.state.committed.single().timeLabel)
        assertEquals("Completed: 1 segment(s), 0.6 s of audio", h.state.status)
        assertNull(h.state.error)
        assertFalse(h.transcriber.closed, "the model stays loaded for the next session")
    }

    @Test
    fun secondSessionReusesTheLoadedModelAndClearsTheTranscript() = runTest {
        val h = Harness(this)
        h.controller.startLive()
        advanceUntilIdle()
        h.capture!!.sendMs(100)
        advanceUntilIdle()
        h.controller.stop()
        advanceUntilIdle()
        assertEquals(1, h.state.committed.size)

        h.controller.startLive()
        advanceUntilIdle()
        assertEquals(1, h.factory.opened.size)
        assertTrue(h.state.committed.isEmpty())
        assertNull(h.state.status)
    }

    @Test
    fun inBandStreamErrorIsShown() = runTest {
        val h = Harness(this, factory = FakeTranscriberFactory { it.streamError = InferenceCancelledException("aborted") })
        h.controller.startLive()
        advanceUntilIdle()
        h.capture!!.sendMs(100)
        advanceUntilIdle()
        h.controller.stop()
        advanceUntilIdle()
        assertEquals(StudioActivity.IDLE, h.state.activity)
        assertEquals("InferenceCancelledException: aborted", h.state.error)
        assertNull(h.state.partial)
    }

    @Test
    fun modelLoadFailureIsShownAndReturnsToIdle() = runTest {
        val factory = FakeTranscriberFactory(failure = ModelLoadException("not a whisper model"))
        val h = Harness(this, factory = factory)
        h.controller.startLive()
        advanceUntilIdle()
        assertEquals(StudioActivity.IDLE, h.state.activity)
        assertContains(h.state.error!!, "not a whisper model")
        assertNull(h.state.activeBackend)
        assertEquals(0, h.capture!!.prepareCount)
    }

    @Test
    fun microphoneFailureIsShown() = runTest {
        val h = Harness(this)
        h.capture!!.prepareFailure = IllegalStateException("Microphone permission denied")
        h.controller.startLive()
        advanceUntilIdle()
        assertEquals(StudioActivity.IDLE, h.state.activity)
        assertEquals("IllegalStateException: Microphone permission denied", h.state.error)
    }

    @Test
    fun cancelAbandonsTheStream() = runTest {
        val h = Harness(this)
        h.controller.startLive()
        advanceUntilIdle()
        h.capture!!.sendMs(100)
        advanceUntilIdle()
        assertTrue(h.state.canCancel)
        h.controller.cancel()
        advanceUntilIdle()
        assertEquals(StudioActivity.IDLE, h.state.activity)
        assertEquals("Cancelled", h.state.status)
        assertNull(h.state.partial)
        assertTrue(h.state.committed.isEmpty())
    }

    @Test
    fun captureEndingCompletesTheStream() = runTest {
        val h = Harness(this)
        h.controller.startLive()
        advanceUntilIdle()
        h.capture!!.sendMs(100)
        h.capture.finish()
        advanceUntilIdle()
        assertEquals(StudioActivity.IDLE, h.state.activity)
        assertEquals(1, h.state.committed.size)
    }

    @Test
    @OptIn(ExperimentalKggmlApi::class)
    fun selectingABackendReloadsAnIdleLoadedModel() = runTest {
        val h = Harness(this)
        h.controller.startLive()
        advanceUntilIdle()
        h.controller.stop()
        advanceUntilIdle()
        assertEquals(ComputeBackend.GPU_METAL, h.state.activeBackend, "AUTO resolves to Metal on the fake")
        assertEquals("Fake GPU", h.state.activeDevice)
        assertNull(h.state.fallbackReason)

        h.controller.selectBackend(ComputeBackend.CPU_ONLY)
        advanceUntilIdle()
        assertEquals(listOf(BackendConfig.CPU), h.transcriber.reinitialized)
        assertEquals(ComputeBackend.CPU_ONLY, h.state.activeBackend)
        assertFalse(h.state.usesGpu)
        assertNull(h.state.activeDevice)
        assertEquals(StudioActivity.IDLE, h.state.activity)

        // Unavailable backends fall back (Vulkan → CPU) and the same selection is a no-op.
        h.controller.selectBackend(ComputeBackend.GPU_VULKAN)
        h.controller.selectBackend(ComputeBackend.GPU_VULKAN)
        advanceUntilIdle()
        assertEquals(2, h.transcriber.reinitialized.size)
        assertEquals(ComputeBackend.GPU_VULKAN, h.state.selectedBackend)
        assertEquals(ComputeBackend.CPU_ONLY, h.state.activeBackend)
        assertEquals("no GPU_VULKAN device", h.state.fallbackReason, "#244: the engine's fallback reason is shown")
    }

    @Test
    fun backendCannotChangeWhileBusy() = runTest {
        val h = Harness(this)
        h.controller.startLive()
        advanceUntilIdle()
        h.controller.selectBackend(ComputeBackend.CPU_ONLY)
        assertEquals(ComputeBackend.AUTO, h.state.selectedBackend)
        assertTrue(h.transcriber.reinitialized.isEmpty())
    }

    @Test
    fun selectingABackendBeforeLoadingDoesNotOpenTheModel() = runTest {
        val h = Harness(this)
        h.controller.selectBackend(ComputeBackend.CPU_ONLY)
        advanceUntilIdle()
        assertTrue(h.factory.opened.isEmpty())
        assertEquals(ComputeBackend.CPU_ONLY, h.state.selectedBackend)
    }

    @Test
    fun changingTheModelPathOpensANewModel() = runTest {
        val h = Harness(this)
        h.controller.startLive()
        advanceUntilIdle()
        h.controller.stop()
        advanceUntilIdle()
        val first = h.transcriber
        h.controller.setModelPath("/models/other.bin")
        h.controller.startLive()
        advanceUntilIdle()
        assertTrue(first.closed)
        assertEquals("/models/other.bin", h.transcriber.modelPath)
    }

    @Test
    @OptIn(ExperimentalKggmlApi::class)
    fun loadingAnotherModelClearsTheOldModelsBackendDetails() = runTest {
        val h = Harness(this)
        h.controller.startLive()
        advanceUntilIdle()
        h.controller.stop()
        advanceUntilIdle()
        assertEquals("Fake GPU", h.state.activeDevice)
        // The next model fails to load: neither the device nor the fallback reason of the unloaded one remains.
        h.factory.failure = ModelLoadException("not a whisper model")
        h.controller.setModelPath("/models/other.bin")
        h.controller.startLive()
        advanceUntilIdle()
        assertNull(h.state.activeDevice, "the unloaded model's device is not shown")

        h.factory.failure = null
        h.controller.selectBackend(ComputeBackend.GPU_VULKAN)
        h.controller.startLive()
        advanceUntilIdle()
        h.controller.stop()
        advanceUntilIdle()
        assertEquals("no GPU_VULKAN device", h.state.fallbackReason)
        h.factory.failure = ModelLoadException("not a whisper model")
        h.controller.setModelPath("/models/third.bin")
        h.controller.startLive()
        advanceUntilIdle()
        assertContains(h.state.error!!, "not a whisper model")
        assertNull(h.state.activeBackend)
        assertNull(h.state.fallbackReason, "the unloaded model's fallback reason is not shown")
    }

    @Test
    fun fileTranscriptionDecodesThePcmFileInMemory() = runTest {
        val segments = listOf(
            TranscriptionEvent.CommittedSegment(0, " Hello there.", 0, 900),
            TranscriptionEvent.CommittedSegment(1, " General Kenobi.", 900, 1_500),
        )
        val h = Harness(
            this,
            factory = FakeTranscriberFactory {
                it.fileSegments = segments
                it.transcribeDelayMs = 620
            },
            files = mapOf("/audio/hello.wav" to wavBytes(ShortArray(24_000) { 1000 })),
        )
        h.controller.setFilePath("/audio/hello.wav")
        h.controller.transcribeFile()
        advanceUntilIdle()

        assertEquals(StudioActivity.IDLE, h.state.activity)
        assertEquals(TranscriptSource.FILE, h.state.source)
        val audio = assertIs<PcmAudio.S16>(h.transcriber.transcribedFiles.single())
        assertEquals(16_000, audio.sampleRate)
        assertEquals(24_000, audio.samples.size)
        assertEquals(listOf("Hello there.", "General Kenobi."), h.state.committed.map { it.text })
        // RTF = 0.62 s / 1.5 s of audio.
        assertEquals("Transcribed 1.5 s in 0.62 s (RTF 0.41) · 16000 Hz, 1 ch · greedy · 2 segment(s)", h.state.status)
        assertEquals(StudioDecoding(), h.transcriber.transcribeDecodings.single())
    }

    @Test
    fun fileTranscriptionUsesTheChosenDecodingStrategy() = runTest {
        val h = Harness(this, files = mapOf("/audio/hello.wav" to wavBytes(ShortArray(16_000))))
        h.controller.setFilePath("/audio/hello.wav")
        h.controller.setBeamSearch(true)
        h.controller.setBeamSize(12) // clamped to whisper.cpp's 8 decoders
        assertEquals(StudioDecoding(beamSearch = true, beamSize = 8), h.state.decoding)
        h.controller.setBeamSize(0)
        assertEquals(1, h.state.decoding.beamSize)
        h.controller.setBeamSize(3)
        h.controller.transcribeFile()
        advanceUntilIdle()
        assertTrue("beam search × 3" in h.state.status.orEmpty(), h.state.status)

        h.controller.setBeamSearch(false)
        h.controller.transcribeFile()
        advanceUntilIdle()
        assertEquals(
            listOf(StudioDecoding(beamSearch = true, beamSize = 3), StudioDecoding(beamSearch = false, beamSize = 3)),
            h.transcriber.transcribeDecodings,
        )
        assertTrue("greedy" in h.state.status.orEmpty(), h.state.status)
    }

    @Test
    @OptIn(ExperimentalKggmlApi::class)
    fun studioDecodingMapsToTheSdkOptions() {
        assertEquals(WhisperDecoding.Greedy(), StudioDecoding().toTranscriptionOptions().decoding)
        assertEquals(
            WhisperDecoding.BeamSearch(beamSize = 4),
            StudioDecoding(beamSearch = true, beamSize = 4).toTranscriptionOptions().decoding,
        )
        assertEquals(WhisperDecoding.MAX_DECODERS, StudioDecoding.MAX_BEAM_SIZE)
        assertFailsWith<IllegalArgumentException> { StudioDecoding(beamSize = 9) }
    }

    @Test
    fun transcriptionTimingFormatsDurationWallTimeAndRealTimeFactor() {
        assertEquals("Transcribed 11.0 s in 0.62 s (RTF 0.06)", transcriptionTiming(11_000, 620.milliseconds))
        assertEquals("Transcribed 2.0 s in 3.00 s (RTF 1.50)", transcriptionTiming(2_000, 3.seconds))
        assertEquals("Transcribed 1.5 s in 0.00 s (RTF 0.00)", transcriptionTiming(1_500, Duration.ZERO))
        assertEquals("Transcribed 0.0 s in 0.01 s", transcriptionTiming(0, 5.milliseconds), "no RTF without audio")
    }

    @Test
    fun fileTranscriptShowsTheLanguageTheModelDetected() = runTest {
        val h = Harness(
            this,
            factory = FakeTranscriberFactory {
                it.fileSegments = listOf(TranscriptionEvent.CommittedSegment(0, " Hallo.", 0, 900))
                it.fileLanguage = "de"
                it.fileLanguageProbability = 0.875f
            },
            files = mapOf("/audio/hallo.wav" to wavBytes(ShortArray(16_000))),
        )
        h.controller.setFilePath("/audio/hallo.wav")
        h.controller.transcribeFile()
        advanceUntilIdle()
        assertEquals("de 87.5 %", h.state.transcriptLanguage)

        // A language that was given (no detection probability) is not reported as detected.
        h.transcriber.fileLanguageProbability = null
        h.controller.transcribeFile()
        advanceUntilIdle()
        assertNull(h.state.transcriptLanguage)
    }

    @Test
    fun detectLanguageShowsTheThreeMostLikelyLanguages() = runTest {
        val h = Harness(
            this,
            factory = FakeTranscriberFactory { it.transcribeDelayMs = 120 },
            files = mapOf("/audio/hallo.wav" to wavBytes(ShortArray(16_000))),
        )
        assertFalse(h.state.canDetectLanguage, "no file yet")
        h.controller.setFilePath("/audio/hallo.wav")
        assertTrue(h.state.canDetectLanguage)
        h.controller.detectFileLanguage()
        runCurrent()
        assertEquals(StudioActivity.DETECTING_LANGUAGE, h.state.activity)
        advanceUntilIdle()

        assertEquals(StudioActivity.IDLE, h.state.activity)
        assertEquals(listOf("de", "en", "nl"), h.state.detectedLanguages.map { it.code })
        assertEquals("german (de) 70.0 %", h.state.detectedLanguages.first().label)
        assertEquals("Language detected in 0.12 s", h.state.status)
        assertEquals(16_000, h.transcriber.detectedFiles.single().sampleCount)
        assertTrue(h.transcriber.transcribedFiles.isEmpty(), "detection does not transcribe")
    }

    @Test
    fun detectLanguageFailuresAreReported() = runTest {
        val h = Harness(
            this,
            factory = FakeTranscriberFactory {
                it.detectionFailure = InvalidInputException("cannot detect a language: the model is English-only")
            },
            files = mapOf("/audio/hallo.wav" to wavBytes(ShortArray(16_000))),
        )
        h.controller.setFilePath("/audio/hallo.wav")
        h.controller.detectFileLanguage()
        advanceUntilIdle()
        assertEquals("InvalidInputException: cannot detect a language: the model is English-only", h.state.error)
        assertTrue(h.state.detectedLanguages.isEmpty())
        assertEquals(StudioActivity.IDLE, h.state.activity)
    }

    @Test
    fun unreadableFileIsReported() = runTest {
        val h = Harness(this, files = mapOf("/audio/bad.wav" to "RIFF\u0000\u0000\u0000\u0000WAVE".encodeToByteArray()))
        h.controller.setFilePath("/audio/missing.wav")
        h.controller.transcribeFile()
        advanceUntilIdle()
        assertEquals("IllegalArgumentException: No such file: /audio/missing.wav", h.state.error)

        h.controller.setFilePath("/audio/bad.wav")
        h.controller.transcribeFile()
        advanceUntilIdle()
        assertEquals("UnsupportedAudioException: No fmt chunk", h.state.error)
        assertEquals(StudioActivity.IDLE, h.state.activity)
    }

    @Test
    fun backgroundFallbackIsInstalledUnlessStressModeIsOn() = runTest {
        val h = Harness(this, backgroundStressSupported = true)
        h.controller.startLive()
        advanceUntilIdle()
        h.controller.stop()
        advanceUntilIdle()
        assertEquals(1, h.transcriber.fallbackInstalls)

        h.controller.setBackgroundStress(true)
        assertTrue(h.state.backgroundStress)
        assertEquals(1, h.transcriber.fallbackCloses)

        h.controller.setBackgroundStress(false)
        assertEquals(2, h.transcriber.fallbackInstalls)
    }

    @Test
    fun backgroundStressIsIgnoredWhereUnsupported() = runTest {
        val h = Harness(this, backgroundStressSupported = false)
        h.controller.setBackgroundStress(true)
        assertFalse(h.state.backgroundStress)
    }

    @Test
    fun closeReleasesTheModelAndStopsWork() = runTest {
        val h = Harness(this, backgroundStressSupported = true)
        h.controller.startLive()
        advanceUntilIdle()
        h.controller.close()
        advanceUntilIdle()
        assertTrue(h.transcriber.closed)
        assertEquals(1, h.transcriber.fallbackCloses)
        assertEquals(StudioActivity.IDLE, h.state.activity)
        h.controller.startLive()
        advanceUntilIdle()
        assertEquals(1, h.factory.opened.size, "a closed controller starts nothing")
    }

    @Test
    fun defaultsHaveNoModelAndNoBackgroundStress() = runTest {
        val controller = WhisperStudioController(
            scope = CoroutineScope(StandardTestDispatcher(testScheduler) + Job()),
            factory = FakeTranscriberFactory(),
            capture = FakeAudioCapture(),
            readFile = { ByteArray(0) },
            ioDispatcher = StandardTestDispatcher(testScheduler),
        )
        assertEquals("", controller.state.value.modelPath)
        assertFalse(controller.state.value.backgroundStressSupported)
        assertFalse(controller.state.value.canStartLive, "no model selected yet")
    }

    @Test
    fun stopAndCancelWithoutASessionDoNothing() = runTest {
        val h = Harness(this)
        h.controller.stop()
        h.controller.cancel()
        advanceUntilIdle()
        assertEquals(StudioActivity.IDLE, h.state.activity)
        assertNull(h.state.status)
        assertTrue(h.factory.opened.isEmpty())
    }

    @Test
    fun stoppingTwiceCommitsTheTurnOnce() = runTest {
        val h = Harness(this)
        h.controller.startLive()
        advanceUntilIdle()
        h.capture!!.sendMs(100)
        advanceUntilIdle()
        h.controller.stop()
        assertEquals(StudioActivity.STOPPING, h.state.activity)
        h.controller.stop()
        assertEquals(StudioActivity.STOPPING, h.state.activity)
        advanceUntilIdle()
        assertEquals(listOf(TranscriptLine(0, "word1.", 0, 100)), h.state.committed)
        assertEquals("Completed: 1 segment(s), 0.1 s of audio", h.state.status)
        assertEquals(StudioActivity.IDLE, h.state.activity)
    }

    @Test
    fun backgroundFallbackFailureIsShownWhileDictationContinues() = runTest {
        val h = Harness(this, FakeTranscriberFactory { it.fallbackFailure = IllegalStateException("no lifecycle owner") })
        h.controller.startLive()
        advanceUntilIdle()
        assertEquals("Background fallback failed: IllegalStateException: no lifecycle owner", h.state.error)
        assertEquals(StudioActivity.LISTENING, h.state.activity)
    }

    @Test
    fun cancelWhileTheModelIsOpeningClosesTheOpenedModel() = runTest {
        lateinit var h: Harness
        // Only the first open is cancelled (opened is recorded after configure runs).
        h = Harness(this, FakeTranscriberFactory { if (h.factory.opened.isEmpty()) h.controller.cancel() })
        h.controller.setFilePath("/a.wav")
        h.controller.transcribeFile()
        advanceUntilIdle()
        val first = h.transcriber
        assertTrue(first.closed, "the model loaded under a cancelled job is closed, not leaked")
        assertEquals("Cancelled", h.state.status)
        assertEquals(StudioActivity.IDLE, h.state.activity)
        assertNull(h.state.activeBackend)

        h.controller.startLive()
        advanceUntilIdle()
        assertEquals(2, h.factory.opened.size, "the next session opens a fresh model")
        assertFalse(h.transcriber.closed)
        assertEquals(StudioActivity.LISTENING, h.state.activity)
    }

    @Test
    fun failureWithoutAMessageIsStillDescribed() = runTest {
        val h = Harness(this, FakeTranscriberFactory(failure = IllegalStateException()))
        h.controller.startLive()
        advanceUntilIdle()
        assertEquals("IllegalStateException: (no message)", h.state.error)
        assertEquals(StudioActivity.IDLE, h.state.activity)
    }

    @Test
    fun cpuOnlySelectionRequestsNoGpuLayers() {
        assertEquals(BackendConfig.CPU, studioBackendConfig(ComputeBackend.CPU_ONLY))
        assertEquals(0, studioBackendConfig(ComputeBackend.CPU_ONLY).gpuLayers)
        assertEquals(ComputeBackend.NPU_COREML, studioBackendConfig(ComputeBackend.NPU_COREML).backend)
        assertEquals(ComputeBackend.entries.toSet(), STUDIO_BACKENDS.toSet())
    }

    @Test
    fun theDeviceProfileIsAppliedWhenTheModelOpensAndTogglingItReopensTheModel() = runTest {
        val profile = BackendConfig(cpuThreads = 4, useFlashAttention = true)
        val h = Harness(this, FakeTranscriberFactory { if (it.config.useDeviceProfile) it.profileConfig = profile })
        h.controller.setFilePath("/a.wav")
        h.controller.startLive()
        advanceUntilIdle()
        h.controller.cancel()
        advanceUntilIdle()
        val first = h.transcriber
        assertEquals(BackendConfig(), h.state.requestedConfig)
        assertEquals(profile, h.state.appliedConfig)

        // reinitialize takes a configuration as given, so the profile setting opens the model again instead.
        h.controller.setUseDeviceProfile(false)
        advanceUntilIdle()
        assertEquals(2, h.factory.opened.size)
        assertTrue(first.awaitedClose, "the old model's native memory is released before the next load")
        assertTrue(first.reinitialized.isEmpty())
        assertEquals(BackendConfig(useDeviceProfile = false), h.state.appliedConfig)
        assertFalse(h.state.useDeviceProfile)

        // A backend switch with the same profile setting still reinitializes the loaded engine.
        h.controller.selectBackend(ComputeBackend.CPU_ONLY)
        advanceUntilIdle()
        assertEquals(2, h.factory.opened.size)
        assertEquals(listOf(studioBackendConfig(ComputeBackend.CPU_ONLY, useDeviceProfile = false)), h.transcriber.reinitialized)
        h.controller.setUseDeviceProfile(false)
        advanceUntilIdle()
        assertEquals(2, h.factory.opened.size, "unchanged setting: nothing reloads")
    }

    // ---- Silero VAD (#302) -------------------------------------------------------------------------------------------

    @Test
    fun sileroVadToggleIsDisabledWithoutTheVadModel() = runTest {
        val h = Harness(this)
        assertNull(h.state.vadModelPath)
        assertFalse(h.state.canToggleSileroVad)
        h.controller.setSileroVad(true)
        assertFalse(h.state.sileroVad, "no VAD model: the toggle stays off")

        h.controller.setVadModelPath(" ")
        assertNull(h.state.vadModelPath, "a blank path is no model")
        h.controller.setVadModelPath(VAD_MODEL)
        assertTrue(h.state.canToggleSileroVad)
        h.controller.setSileroVad(true)
        assertTrue(h.state.sileroVad)

        // The model is deleted in the Models tab: the toggle turns off with it.
        h.controller.setVadModelPath(null)
        assertFalse(h.state.sileroVad)
        assertFalse(h.state.canToggleSileroVad)
    }

    @Test
    @OptIn(ExperimentalKggmlApi::class)
    fun liveDictationUsesTheEnergyDetectorUnlessSileroVadIsOn() = runTest {
        val h = Harness(this)
        h.controller.setVadModelPath(VAD_MODEL)
        dictateWith(h)
        assertEquals(VAD_MODEL, h.transcriber.vadModelPath, "the downloaded VAD model is loaded with the engine")
        assertEquals(VadDetector.Energy, h.transcriber.streamOptions.single().vad.detector)

        h.controller.setSileroVad(true)
        dictateWith(h)
        assertEquals(1, h.factory.opened.size, "the engine already has the VAD model: nothing reloads")
        val silero = h.transcriber.streamOptions.last()
        assertEquals(VadDetector.Silero(), silero.vad.detector)
        assertNull(silero.transcription.vad, "streams detect speech with VadConfig.detector, never TranscriptionOptions.vad")
        assertEquals(1, h.state.committed.size)
        assertNull(h.state.error)
    }

    @Test
    @OptIn(ExperimentalKggmlApi::class)
    fun fileTranscriptionWithSileroVadDecodesOnlyDetectedSpeech() = runTest {
        val h = Harness(this, files = mapOf("/audio/hello.wav" to wavBytes(ShortArray(16_000))))
        h.controller.setFilePath("/audio/hello.wav")
        h.controller.setVadModelPath(VAD_MODEL)
        h.controller.transcribeFile()
        advanceUntilIdle()
        assertNull(h.transcriber.transcribeOptions.single().vad)
        assertFalse("Silero VAD" in h.state.status.orEmpty(), h.state.status)

        h.controller.setSileroVad(true)
        h.controller.transcribeFile()
        advanceUntilIdle()
        assertEquals(SileroVadOptions(), h.transcriber.transcribeOptions.last().vad)
        assertTrue("Silero VAD: 1 speech region(s)" in h.state.status.orEmpty(), h.state.status)
        assertNull(h.state.error)
    }

    @Test
    fun sileroVadReopensAModelLoadedWithoutTheVadModel() = runTest {
        val h = Harness(this, files = mapOf("/audio/hello.wav" to wavBytes(ShortArray(16_000))))
        h.controller.setFilePath("/audio/hello.wav")
        h.controller.transcribeFile()
        advanceUntilIdle()
        val first = h.transcriber
        assertNull(first.vadModelPath)

        // Downloaded afterwards: still no reload while Silero VAD is off.
        h.controller.setVadModelPath(VAD_MODEL)
        h.controller.transcribeFile()
        advanceUntilIdle()
        assertEquals(1, h.factory.opened.size)

        h.controller.setSileroVad(true)
        h.controller.transcribeFile()
        advanceUntilIdle()
        assertEquals(2, h.factory.opened.size)
        assertTrue(first.awaitedClose, "the old model's native memory is released before the next load")
        assertEquals(VAD_MODEL, h.transcriber.vadModelPath)
        assertNull(h.state.error)
    }

    @Test
    fun sileroVadCannotChangeWhileBusy() = runTest {
        val h = Harness(this)
        h.controller.setVadModelPath(VAD_MODEL)
        h.controller.startLive()
        advanceUntilIdle()
        assertFalse(h.state.canToggleSileroVad)
        h.controller.setSileroVad(true)
        assertFalse(h.state.sileroVad)
    }

    @Test
    @OptIn(ExperimentalKggmlApi::class)
    fun sileroVadMapsToTheSdkOptions() {
        assertEquals(StreamingOptions.DEFAULT, studioStreamingOptions(wordTimestamps = false))
        val streaming = studioStreamingOptions(wordTimestamps = false, sileroVad = true)
        assertEquals(VadDetector.Silero(), streaming.vad.detector)
        assertNull(streaming.transcription.vad)
        assertEquals(VadDetector.Energy, studioStreamingOptions(wordTimestamps = true).vad.detector)
        assertNull(StudioDecoding().toTranscriptionOptions().vad)
        assertEquals(SileroVadOptions(), StudioDecoding().toTranscriptionOptions(sileroVad = true).vad)
    }

    @Test
    fun formattingHelpers() {
        assertEquals("0:00.0", formatTimestamp(0))
        assertEquals("0:00.0", formatTimestamp(-5))
        assertEquals("1:05.4", formatTimestamp(65_432))
        assertEquals("12.3 s", formatDuration(12_345))
        assertEquals(0f, rmsLevel(FloatArray(0)))
        assertEquals(0.5f, rmsLevel(FloatArray(10) { if (it % 2 == 0) 0.5f else -0.5f }), 1e-6f)
        assertEquals(1f, rmsLevel(floatArrayOf(4f, -4f)), "input is clamped to [-1, 1]")
        assertEquals(100, CaptureFormat(44_100, 2).durationMs(8_820))
    }
}
