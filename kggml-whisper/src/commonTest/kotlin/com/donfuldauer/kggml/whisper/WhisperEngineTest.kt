package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.BackendUnavailableException
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.DeviceTuning
import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.core.NativeFailureException
import com.donfuldauer.kggml.core.OutOfMemoryException
import com.donfuldauer.kggml.core.SerialDispatcherFactory
import com.donfuldauer.kggml.core.withDeviceTuning
import com.donfuldauer.kggml.testing.awaitCondition
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNotEquals
import kotlin.test.assertSame
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout

class WhisperEngineTest {
    private val gpuDevices = setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_METAL, ComputeBackend.GPU_VULKAN)

    // ---- lifecycle (the shared rule-3 suite is WhisperEngineLifecycleTest) ----------------------------

    @Test
    fun failedModelLoadThrowsModelLoadExceptionWithNativeDiagnostic() = runTest {
        val bridge = FakeWhisperBridge(initStatus = { WhisperStatus.MODEL_LOAD_FAILED })
        val e = assertFailsWith<ModelLoadException> { openTestEngine(bridge) }
        assertTrue(e.message!!.contains("kggml_whisper_init_from_file"), e.message)
        assertTrue(e.message!!.contains("fake init failure"), e.message)
        assertTrue(bridge.createdHandles.isEmpty())
    }

    @Test
    fun nativeLibraryLoadFailureSurfacesAsNativeFailureException() = runTest {
        val holder = WhisperBridgeHolder { throw UnsupportedOperationException("no lib") }
        val e = assertFailsWith<NativeFailureException> {
            WhisperEngine.open("/m.bin", BackendConfig.CPU, WhisperEngineOptions(), holder, { emptySet() }, SerialDispatcherFactory.Default)
        }
        assertIs<UnsupportedOperationException>(e.cause)
    }

    @Test
    fun emptyModelPathIsRejected() = runTest {
        assertFailsWith<IllegalArgumentException> { openTestEngine(FakeWhisperBridge(), path = "") }
    }

    @Test
    fun modelPathWithNulIsRejectedBeforeReachingNativeCode() = runTest {
        // A C string would end at the NUL and load the prefix ("/models/ggml-tiny.bin") instead.
        val bridge = FakeWhisperBridge()
        val e = assertFailsWith<InvalidInputException> { openTestEngine(bridge, path = "/models/ggml-tiny.bin\u0000junk") }
        assertTrue(e.message!!.contains("NUL"), e.message)
        assertTrue(bridge.inits.items.isEmpty(), "the bridge was not asked to load the model")
    }

    // ---- BackendConfig propagation ------------------------------------------------------------------

    @Test
    fun cpuOnlyIsPassedAsCpuBackendSoUseGpuIsFalse() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge, config = BackendConfig.CPU, available = gpuDevices)
        assertEquals(WhisperBackendKind.CPU, bridge.inits.items.single().backendKind)
        assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
        assertFalse(engine.usesGpu)
        engine.close()
    }

    @Test
    fun explicitGpuBackendsReachNativeCode() = runTest {
        for ((backend, kind) in listOf(
            ComputeBackend.GPU_METAL to WhisperBackendKind.METAL,
            ComputeBackend.GPU_VULKAN to WhisperBackendKind.VULKAN,
        )) {
            val bridge = FakeWhisperBridge()
            val engine = openTestEngine(bridge, config = BackendConfig(backend = backend), available = gpuDevices)
            assertEquals(kind, bridge.inits.items.single().backendKind)
            assertEquals(backend, engine.activeBackend)
            assertTrue(engine.usesGpu)
            engine.close()
        }
    }

    @Test
    fun autoResolvesToTheBestAvailableBackend() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge, config = BackendConfig.DEFAULT, available = setOf(ComputeBackend.GPU_VULKAN))
        assertEquals(WhisperBackendKind.VULKAN, bridge.inits.items.single().backendKind)
        assertEquals(ComputeBackend.GPU_VULKAN, engine.activeBackend)
        engine.close()
    }

    @Test
    fun autoKeepsTheAppleOrderCoreMlThenMetalThenCpuUnderTheBestAvailablePolicy() = runTest {
        val apple = setOf(ComputeBackend.NPU_COREML, ComputeBackend.GPU_METAL, ComputeBackend.CPU_ONLY)
        for ((available, expected) in listOf(
            apple to ComputeBackend.NPU_COREML,
            apple - ComputeBackend.NPU_COREML to ComputeBackend.GPU_METAL,
            setOf(ComputeBackend.CPU_ONLY) to ComputeBackend.CPU_ONLY,
        )) {
            val bridge = FakeWhisperBridge()
            val engine = openTestEngine(bridge, config = BackendConfig.DEFAULT, available = available)
            assertEquals(WhisperBackendKind.of(expected), bridge.inits.items.single().backendKind, "$available")
            engine.close()
        }
    }

    @Test
    fun autoResolvesToTheCpuUnderTheCpuPolicyEvenWithAndroidGpusAvailable() = runTest {
        val bridge = FakeWhisperBridge()
        val android = setOf(ComputeBackend.GPU_OPENCL, ComputeBackend.GPU_VULKAN, ComputeBackend.CPU_ONLY)
        val engine = openTestEngine(bridge, config = BackendConfig.DEFAULT, available = android, autoPolicy = WhisperAutoPolicy.CPU)
        assertEquals(WhisperBackendKind.CPU, bridge.inits.items.single().backendKind)
        assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
        assertFalse(engine.usesGpu)
        engine.close()
    }

    @Test
    fun explicitGpuRequestsIgnoreTheCpuAutoPolicy() = runTest {
        val android = setOf(ComputeBackend.GPU_OPENCL, ComputeBackend.GPU_VULKAN, ComputeBackend.CPU_ONLY)
        for (requested in listOf(ComputeBackend.GPU_OPENCL, ComputeBackend.GPU_VULKAN)) {
            val bridge = FakeWhisperBridge()
            val engine = openTestEngine(
                bridge,
                config = BackendConfig(backend = requested),
                available = android,
                autoPolicy = WhisperAutoPolicy.CPU,
            )
            assertEquals(WhisperBackendKind.of(requested), bridge.inits.items.single().backendKind)
            assertEquals(requested, engine.activeBackend)
            engine.close()
        }
    }

    @Test
    fun coreMlIsOfferedOnlyWhenCompiledInAndMetalIsUsable() {
        val apple = setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_METAL)
        assertEquals(apple + ComputeBackend.NPU_COREML, whisperBackends(apple, hasCoreMl = true))
        assertEquals(apple, whisperBackends(apple, hasCoreMl = false))
        // The runtime's own CoreML flag never counts: only whisper's encoder does.
        assertEquals(apple, whisperBackends(apple + ComputeBackend.NPU_COREML, hasCoreMl = false))
        // iOS simulator (#242): the runtime offers no Metal, so CoreML (which runs whisper's decoder on Metal) goes too.
        val simulator = setOf(ComputeBackend.CPU_ONLY)
        assertEquals(simulator, whisperBackends(simulator, hasCoreMl = true))
        assertEquals(simulator, whisperBackends(simulator + ComputeBackend.NPU_COREML, hasCoreMl = true))
    }

    @Test
    fun autoResolvesToTheCpuWhenTheRuntimeOffersNoMetal() = runTest {
        val bridge = FakeWhisperBridge()
        val available = whisperBackends(setOf(ComputeBackend.CPU_ONLY), hasCoreMl = true)
        val engine = openTestEngine(bridge, config = BackendConfig.DEFAULT, available = available)
        assertEquals(WhisperBackendKind.CPU, bridge.inits.items.single().backendKind)
        assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
        engine.close()
    }

    @Test
    fun cpuAutoPolicyOffersOnlyTheCpuAndBestAvailableOffersEverything() {
        val all = ComputeBackend.entries.toSet() - ComputeBackend.AUTO
        assertEquals(setOf(ComputeBackend.CPU_ONLY), WhisperAutoPolicy.CPU.autoCandidates(all))
        assertEquals(setOf(ComputeBackend.CPU_ONLY), WhisperAutoPolicy.CPU.autoCandidates(emptySet()))
        assertEquals(all, WhisperAutoPolicy.BEST_AVAILABLE.autoCandidates(all))
    }

    @Test
    fun unavailableBackendFallsBackToCpuByDefault() = runTest {
        val bridge = FakeWhisperBridge()
        val engine =
            openTestEngine(bridge, config = BackendConfig(backend = ComputeBackend.GPU_METAL), available = setOf(ComputeBackend.CPU_ONLY))
        assertEquals(WhisperBackendKind.CPU, bridge.inits.items.single().backendKind)
        assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
        engine.close()
    }

    @Test
    fun unavailableBackendWithoutFallbackThrowsBackendUnavailable() = runTest {
        val bridge = FakeWhisperBridge()
        val e = assertFailsWith<BackendUnavailableException> {
            openTestEngine(
                bridge,
                config = BackendConfig(backend = ComputeBackend.GPU_METAL),
                options = WhisperEngineOptions(allowBackendFallback = false),
            )
        }
        assertEquals(ComputeBackend.GPU_METAL, e.backend)
        assertTrue(bridge.inits.items.isEmpty())
    }

    @Test
    fun nativeBackendUnavailableWalksTheFallbackChain() = runTest {
        // The runtime lists Metal, but whisper cannot create it (e.g. the device disappeared): Metal -> CPU.
        val bridge = FakeWhisperBridge(initStatus = {
            if (it ==
                WhisperBackendKind.CPU
            ) {
                WhisperStatus.OK
            } else {
                WhisperStatus.BACKEND_UNAVAILABLE
            }
        })
        val engine =
            openTestEngine(
                bridge,
                config = BackendConfig(backend = ComputeBackend.NPU_COREML),
                available = setOf(ComputeBackend.NPU_COREML, ComputeBackend.GPU_METAL),
            )
        assertEquals(
            listOf(WhisperBackendKind.COREML, WhisperBackendKind.METAL, WhisperBackendKind.CPU),
            bridge.inits.items.map {
                it.backendKind
            },
        )
        assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
        engine.close()
    }

    @Test
    fun vulkanFailingTheLoadTimeWarmUpFallsBackToTheCpu() = runTest {
        // #219: a Vulkan driver that cannot build a compute pipeline fails kggml_whisper_init_from_file's warm-up
        // with BACKEND_UNAVAILABLE, so the engine loads on the CPU instead of failing the first transcription.
        val bridge = FakeWhisperBridge(initStatus = {
            if (it == WhisperBackendKind.VULKAN) WhisperStatus.BACKEND_UNAVAILABLE else WhisperStatus.OK
        })
        val engine =
            openTestEngine(bridge, config = BackendConfig(backend = ComputeBackend.GPU_VULKAN), available = gpuDevices)
        assertEquals(listOf(WhisperBackendKind.VULKAN, WhisperBackendKind.CPU), bridge.inits.items.map { it.backendKind })
        assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
        assertFalse(engine.usesGpu)
        engine.close()
    }

    @Test
    fun nativeBackendUnavailableWithoutFallbackIsTyped() = runTest {
        val bridge = FakeWhisperBridge(initStatus = { WhisperStatus.BACKEND_UNAVAILABLE })
        val e = assertFailsWith<BackendUnavailableException> {
            openTestEngine(
                bridge,
                config = BackendConfig(backend = ComputeBackend.GPU_VULKAN),
                available = gpuDevices,
                options = WhisperEngineOptions(allowBackendFallback = false),
            )
        }
        assertEquals(ComputeBackend.GPU_VULKAN, e.backend)
    }

    @Test
    fun coreMlWithoutEncoderBundleReportsTheEffectiveBackend() = runTest {
        val bridge = FakeWhisperBridge(coreMl = true).apply { coreMlEncoderPresent = false }
        val engine =
            openTestEngine(
                bridge,
                config = BackendConfig(backend = ComputeBackend.NPU_COREML),
                available = setOf(ComputeBackend.NPU_COREML, ComputeBackend.GPU_METAL),
            )
        assertEquals(WhisperBackendKind.COREML, bridge.inits.items.single().backendKind)
        assertEquals(ComputeBackend.GPU_METAL, engine.activeBackend)
        engine.close()
    }

    @Test
    fun flashAttentionGpuDeviceAndThreadsArePropagated() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(
            bridge,
            config = BackendConfig(backend = ComputeBackend.GPU_VULKAN, cpuThreads = 3, useFlashAttention = true),
            available = gpuDevices,
            options = WhisperEngineOptions(gpuDevice = 2),
        )
        val init = bridge.inits.items.single()
        assertTrue(init.flashAttention)
        assertEquals(2, init.gpuDevice)
        engine.transcribe(FloatArray(16_000))
        assertEquals(3, bridge.transcribes.items.single().params.threads)
        engine.close()
    }

    @Test
    fun flashAttentionIsOnByDefaultAndExplicitFalseTurnsItOff() = runTest {
        val defaults = FakeWhisperBridge()
        openTestEngine(defaults, config = BackendConfig.DEFAULT).close()
        assertTrue(defaults.inits.items.single().flashAttention, "null follows whisper.cpp's default (on)")
        val off = FakeWhisperBridge()
        openTestEngine(off, config = BackendConfig(useFlashAttention = false)).close()
        assertFalse(off.inits.items.single().flashAttention)
    }

    @Test
    fun autoThreadsMapToNativeDefault() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge, config = BackendConfig(backend = ComputeBackend.CPU_ONLY, gpuLayers = 0))
        engine.transcribe(FloatArray(16_000))
        assertEquals(0, bridge.transcribes.items.single().params.threads)
        engine.close()
    }

    // ---- transcription ------------------------------------------------------------------------------

    @Test
    fun sixteenKhzMonoFloatInputCrossesTheBridgeZeroCopy() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge)
        val pcm = FloatArray(24_000) { 0.1f }
        val result = engine.transcribe(pcm)
        val call = bridge.transcribes.items.single()
        assertSame(pcm, call.samples)
        assertEquals(pcm.size, call.count)
        assertTrue(bridge.conversions.items.isEmpty())
        assertEquals(1500L, result.audioDurationMs)
        engine.close()
    }

    @Test
    fun otherRatesAndChannelLayoutsAreConvertedNatively() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge)
        val stereo = FloatArray(44_100 * 2) { if (it % 2 == 0) 0.5f else -0.5f }
        val result = engine.transcribe(stereo, sampleRate = 44_100, channels = 2)
        assertEquals(listOf("f32:44100:2:44100"), bridge.conversions.items)
        val call = bridge.transcribes.items.single()
        assertEquals(16_000, call.count)
        assertTrue(call.samples.all { it == 0f }, "stereo channels should be averaged")
        assertEquals(1000L, result.audioDurationMs)
        engine.close()
    }

    @Test
    fun shortArrayInputIsNormalizedNatively() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge)
        engine.transcribe(ShortArray(8_000) { 16_384 }, sampleRate = 8_000)
        assertEquals(listOf("s16:8000:1:8000"), bridge.conversions.items)
        val call = bridge.transcribes.items.single()
        assertEquals(16_000, call.count)
        assertEquals(0.5f, call.samples[100])
        engine.close()
    }

    @Test
    fun segmentsAreDecodedAndMappedToEvents() = runTest {
        val bridge = FakeWhisperBridge(segments = listOf(Triple(0L, 900L, " Grüße"), Triple(900L, 1800L, " 👋")))
        val engine = openTestEngine(bridge)
        val result = engine.transcribe(FloatArray(32_000))
        assertEquals(listOf(" Grüße", " 👋"), result.segments.map { it.text })
        assertEquals("Grüße 👋", result.text)
        assertEquals(listOf(0, 1), result.segments.map { it.index })
        assertEquals(ComputeBackend.CPU_ONLY, result.backend)
        assertEquals(3, result.toEvents().size)
        engine.close()
    }

    @Test
    fun transcriptionOptionsArePropagated() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge)
        val options = TranscriptionOptions(
            language = "de", translate = true, initialPrompt = "Kggml", noContext = false, singleSegment = true,
            noTimestamps = true, maxTokens = 32, temperature = 0.4f, temperatureIncrement = 0f,
        )
        engine.transcribe(FloatArray(16_000), options = options)
        val p = bridge.transcribes.items.single().params
        assertEquals(RawTranscribeParams("de", "Kggml", 0, true, false, true, true, 32, 0.4f, 0f), p)
        engine.close()
    }

    @Test
    fun defaultDecodingOptionsReachTheBridgeAsWhisperCppDefaults() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge)
        engine.transcribe(FloatArray(16_000))
        val p = bridge.transcribes.items.single().params
        assertEquals(RawDecoding.GREEDY, p.decoding)
        assertEquals(5, p.bestOf)
        assertEquals(5, p.beamSize)
        assertEquals(0.6f, p.noSpeechThreshold)
        assertEquals(2.4f, p.entropyThreshold)
        assertEquals(-1f, p.logProbThreshold)
        assertTrue(p.suppressBlank)
        assertFalse(p.suppressNonSpeechTokens)
        engine.close()
    }

    @Test
    fun decodingOptionsArePropagated() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge)
        val beam = TranscriptionOptions(
            decoding = WhisperDecoding.BeamSearch(beamSize = 8, bestOf = 2),
            noSpeechThreshold = 0.25f,
            entropyThreshold = 3f,
            logProbThreshold = Float.NEGATIVE_INFINITY,
            suppressBlank = false,
            suppressNonSpeechTokens = true,
        )
        engine.transcribe(FloatArray(16_000), options = beam)
        engine.transcribe(FloatArray(16_000), options = TranscriptionOptions(decoding = WhisperDecoding.Greedy(bestOf = 1)))
        val (first, second) = bridge.transcribes.items.map { it.params }
        assertEquals(
            RawTranscribeParams(
                language = null, initialPrompt = null, threads = 0, translate = false, noContext = true,
                singleSegment = false, noTimestamps = false, maxTokens = 0, temperature = 0f, temperatureIncrement = 0.2f,
                decoding = RawDecoding.BEAM_SEARCH, bestOf = 2, beamSize = 8, noSpeechThreshold = 0.25f,
                entropyThreshold = 3f, logProbThreshold = Float.NEGATIVE_INFINITY, suppressBlank = false,
                suppressNonSpeechTokens = true,
            ),
            first,
        )
        assertEquals(RawDecoding.GREEDY, second.decoding)
        assertEquals(1, second.bestOf)
        engine.close()
    }

    @Test
    fun kvCacheAllocationFailureIsOutOfMemoryAndTheEngineStaysUsable() = runTest {
        val bridge = FakeWhisperBridge(transcribeStatus = WhisperStatus.OUT_OF_MEMORY)
        val engine = openTestEngine(bridge)
        val beam = TranscriptionOptions(decoding = WhisperDecoding.BeamSearch(beamSize = 8))
        assertFailsWith<OutOfMemoryException> { engine.transcribe(FloatArray(16_000), options = beam) }
        bridge.transcribeStatus = WhisperStatus.OK
        engine.transcribe(FloatArray(16_000), options = TranscriptionOptions(decoding = WhisperDecoding.Greedy()))
        assertEquals(2, bridge.transcribes.items.size)
        engine.close()
    }

    @Test
    fun decodingOptionsAreValidatedAtConstruction() {
        WhisperDecoding.Greedy(bestOf = 1)
        WhisperDecoding.Greedy(bestOf = WhisperDecoding.MAX_DECODERS)
        WhisperDecoding.BeamSearch(beamSize = 1, bestOf = 1)
        WhisperDecoding.BeamSearch(beamSize = 8, bestOf = 8)
        assertFailsWith<IllegalArgumentException> { WhisperDecoding.Greedy(bestOf = 0) }
        assertFailsWith<IllegalArgumentException> { WhisperDecoding.Greedy(bestOf = 9) }
        assertFailsWith<IllegalArgumentException> { WhisperDecoding.BeamSearch(beamSize = 0) }
        assertFailsWith<IllegalArgumentException> { WhisperDecoding.BeamSearch(beamSize = 9) }
        assertFailsWith<IllegalArgumentException> { WhisperDecoding.BeamSearch(bestOf = 0) }
        assertFailsWith<IllegalArgumentException> { WhisperDecoding.BeamSearch(bestOf = 9) }

        TranscriptionOptions(noSpeechThreshold = 0f, entropyThreshold = 0f, logProbThreshold = Float.NEGATIVE_INFINITY)
        TranscriptionOptions(noSpeechThreshold = 1f, logProbThreshold = 0f)
        for (bad in listOf(-0.01f, 1.5f, Float.NaN)) {
            assertFailsWith<IllegalArgumentException> { TranscriptionOptions(noSpeechThreshold = bad) }
        }
        for (bad in listOf(-0.1f, Float.NaN, Float.POSITIVE_INFINITY)) {
            assertFailsWith<IllegalArgumentException> { TranscriptionOptions(entropyThreshold = bad) }
        }
        for (bad in listOf(0.5f, Float.NaN, Float.POSITIVE_INFINITY)) {
            assertFailsWith<IllegalArgumentException> { TranscriptionOptions(logProbThreshold = bad) }
        }
        assertEquals(WhisperDecoding.Greedy(5), TranscriptionOptions.DEFAULT.decoding)
    }

    @Test
    fun malformedAudioIsRejectedBeforeReachingNativeCode() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge)
        assertFailsWith<InvalidInputException> { engine.transcribe(FloatArray(3), channels = 2) }
        assertFailsWith<InvalidInputException> { engine.transcribe(FloatArray(4), channels = 0) }
        assertFailsWith<InvalidInputException> { engine.transcribe(FloatArray(4), channels = 9) }
        assertFailsWith<InvalidInputException> { engine.transcribe(FloatArray(4), sampleRate = 999) }
        assertFailsWith<InvalidInputException> { engine.transcribe(ShortArray(4), sampleRate = 400_000) }
        assertTrue(bridge.transcribes.items.isEmpty())
        engine.close()
    }

    @Test
    fun nativeTranscriptionErrorsAreTyped() = runTest {
        val bridge = FakeWhisperBridge(transcribeStatus = WhisperStatus.INVALID_ARGUMENT)
        val engine = openTestEngine(bridge)
        val e = assertFailsWith<InvalidInputException> { engine.transcribe(FloatArray(16_000)) }
        assertTrue(e.message!!.contains("fake transcribe failure"), e.message)
        bridge.transcribeStatus = WhisperStatus.OK
        engine.transcribe(FloatArray(16_000)) // still usable
        engine.close()
    }

    @Test
    fun emptyInputIsForwardedForNativePadding() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge)
        val result = engine.transcribe(FloatArray(0))
        assertEquals(0, bridge.transcribes.items.single().count)
        assertEquals(0L, result.audioDurationMs)
        engine.close()
    }

    // ---- reinitialize -------------------------------------------------------------------------------

    @Test
    fun reinitializeFreesTheOldContextBeforeLoadingTheNewOne() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge, config = BackendConfig(backend = ComputeBackend.GPU_METAL), available = gpuDevices)
        val first = bridge.createdHandles.single()
        assertTrue(engine.usesGpu)

        assertEquals(ComputeBackend.CPU_ONLY, engine.reinitialize(BackendConfig.CPU))
        assertEquals(listOf(first), bridge.freedHandles)
        assertEquals(WhisperBackendKind.CPU, bridge.inits.items.last().backendKind)
        assertFalse(engine.usesGpu)
        assertEquals(BackendConfig.CPU, engine.backendConfig)
        engine.transcribe(FloatArray(16_000))
        assertNotEquals(first, bridge.transcribes.items.single().handle)
        engine.close()
    }

    @Test
    fun failedReinitializeRestoresThePreviousConfiguration() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge, config = BackendConfig.CPU, available = gpuDevices)
        bridge.initStatus = { if (it == WhisperBackendKind.VULKAN) WhisperStatus.OUT_OF_MEMORY else WhisperStatus.OK }
        assertFailsWith<com.donfuldauer.kggml.core.OutOfMemoryException> {
            engine.reinitialize(BackendConfig(backend = ComputeBackend.GPU_VULKAN))
        }
        assertEquals(BackendConfig.CPU, engine.backendConfig)
        assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
        engine.transcribe(FloatArray(16_000))
        engine.close()
    }

    @Test
    fun reinitializeAppliesTheDeviceProfileLikeTheFactory() = runTest {
        // #375: the settings left on automatic are filled from the device profile, explicit ones win.
        val bridge = FakeWhisperBridge()
        val profile = DeviceTuning(backend = ComputeBackend.CPU_ONLY, cpuThreads = 3, useFlashAttention = false)
        val engine = openTestEngine(
            bridge,
            config = BackendConfig.CPU,
            available = gpuDevices,
            deviceProfile = { it.withDeviceTuning(profile) },
        )

        engine.reinitialize(BackendConfig(backend = ComputeBackend.AUTO, cpuThreads = 2))
        assertEquals(
            BackendConfig(backend = ComputeBackend.CPU_ONLY, cpuThreads = 2, useFlashAttention = false),
            engine.backendConfig,
        )
        assertEquals(WhisperBackendKind.CPU, bridge.inits.items.last().backendKind)
        assertFalse(bridge.inits.items.last().flashAttention)
        engine.close()
    }

    @Test
    fun reinitializeWithoutDeviceProfileUsesTheConfigAsGiven() = runTest {
        val bridge = FakeWhisperBridge()
        val profile = DeviceTuning(backend = ComputeBackend.CPU_ONLY, cpuThreads = 3, useFlashAttention = false)
        val engine = openTestEngine(
            bridge,
            config = BackendConfig.CPU,
            available = gpuDevices,
            deviceProfile = { it.withDeviceTuning(profile) },
        )

        val unprofiled = BackendConfig(backend = ComputeBackend.AUTO, useDeviceProfile = false)
        engine.reinitialize(unprofiled)
        assertEquals(unprofiled, engine.backendConfig)
        assertEquals(BackendConfig.AUTO_THREADS, engine.backendConfig.cpuThreads)
        assertTrue(bridge.inits.items.last().flashAttention) // whisper's default, not the profile's `false`
        engine.close()
    }

    @Test
    fun failedReinitializeRestoresTheAppliedConfiguration() = runTest {
        val bridge = FakeWhisperBridge()
        val profile = DeviceTuning(cpuThreads = 3)
        val engine = openTestEngine(
            bridge,
            config = BackendConfig.CPU.withDeviceTuning(profile), // what the factory hands to open()
            available = gpuDevices,
            deviceProfile = { it.withDeviceTuning(profile) },
        )
        val applied = engine.backendConfig
        assertEquals(3, applied.cpuThreads)
        bridge.initStatus = { if (it == WhisperBackendKind.VULKAN) WhisperStatus.OUT_OF_MEMORY else WhisperStatus.OK }
        assertFailsWith<OutOfMemoryException> { engine.reinitialize(BackendConfig(backend = ComputeBackend.GPU_VULKAN)) }
        assertEquals(applied, engine.backendConfig)
        assertEquals(WhisperBackendKind.CPU, bridge.inits.items.last().backendKind)
        engine.close()
    }

    @Test
    fun nativeInfoIsReadFromTheBridge() {
        val info = WhisperEngine.nativeInfo(FakeWhisperBridge(coreMl = true))
        assertEquals("1.9.6", info.whisperCppVersion)
        assertEquals(40, info.whisperCppCommit.length)
        assertTrue(info.hasCoreMl)
    }

    @Test
    fun optionsAreValidated() {
        assertFailsWith<IllegalArgumentException> { WhisperEngineOptions(gpuDevice = -1) }
        assertFailsWith<IllegalArgumentException> { TranscriptionOptions(maxTokens = -1) }
        assertFailsWith<IllegalArgumentException> { TranscriptionOptions(temperature = -0.1f) }
        assertFailsWith<IllegalArgumentException> { TranscriptionOptions(language = " ") }
    }
}
