package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.BackendUnavailableException
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.core.ModelSource
import com.donfuldauer.kggml.core.OutOfMemoryException
import com.donfuldauer.kggml.core.SerialDispatcherFactory
import com.donfuldauer.kggml.runtime.KggmlRuntime
import java.io.File
import java.security.MessageDigest
import java.util.concurrent.CopyOnWriteArrayList
import kotlin.random.Random
import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.Duration.Companion.seconds
import kotlin.time.TimeSource
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.jupiter.api.Assumptions.assumeTrue

/**
 * WhisperEngine against the real native library (`kggml_whisper_jni` -> `kggml_whisper` -> shared ggml) on the
 * JVM, driven by the synthetic [TinyWhisperModel] fixture and generated PCM arrays.
 *
 * Skipped unless Gradle found the host builds (`build/native/lib` + `build/native-whisper/lib`); with
 * `-Pkggml.requireNative=true` a missing library is a failure instead.
 */
class JvmNativeWhisperTest {
    private val requireNative = System.getProperty("kggml.test.requireNative").toBoolean()
    private lateinit var modelFile: File

    @BeforeTest
    fun setUp() {
        val present = System.getProperty("kggml.whisper.native.path") != null
        if (requireNative) {
            assertTrue(present, "-Pkggml.requireNative=true but the whisper host build was not found")
        }
        assumeTrue(present, "native whisper host build not found; run kggml-whisper/native/scripts/build-host.sh")
        modelFile = File.createTempFile("kggml-whisper-tiny-", ".bin").apply {
            deleteOnExit()
            writeBytes(TinyWhisperModel.bytes())
        }
    }

    @AfterTest
    fun tearDown() {
        if (::modelFile.isInitialized) modelFile.delete()
    }

    private fun noise(samples: Int, seed: Int = 1): FloatArray {
        val random = Random(seed)
        return FloatArray(samples) { random.nextFloat() * 0.2f - 0.1f }
    }

    private suspend fun cpuEngine(): WhisperEngine = WhisperEngine(modelFile.absolutePath, BackendConfig.CPU)

    @Test
    fun kotlinFixtureIsByteIdenticalToTheNativeTestModel() {
        val sha = MessageDigest.getInstance("SHA-256").digest(TinyWhisperModel.bytes()).joinToString("") { "%02x".format(it) }
        // SHA-256 of the model written by kggml-whisper/native/tests/tiny_model.cpp.
        assertEquals("0d2b7a99e27aff725a2ea6b4444c182762fa332ac756e0f2af4d9b1982d3d208", sha)
    }

    @Test
    fun aRecordingLongerThanOneSliceConvertsLikeAStreamOfSmallChunks() {
        // The JNI bridge converts in slices of 65,536 samples; the result must not depend on where they are cut.
        val bridge = WhisperBridgeHolder.platform.get()
        val random = Random(206)
        for ((rate, channels) in listOf(48_000 to 2, 44_100 to 3, 8_000 to 1, 16_000 to 2)) {
            val frames = 200_001 / channels
            val s16 = ShortArray(frames * channels) { random.nextInt(-32_768, 32_768).toShort() }
            val f32 = FloatArray(s16.size) { s16[it] / 32_768f }
            val expected = resampledInChunks(bridge, f32, frames, channels, rate)
            assertEquals(bridge.resampledLength(frames, rate), expected.size.toLong())

            val fromF32 = FloatArray(expected.size)
            assertEquals(RawIntResult(WhisperStatus.OK, expected.size), bridge.convertF32(f32, frames, channels, rate, fromF32))
            assertContentEquals(expected, fromF32, "$rate Hz, $channels channels")
            val fromS16 = FloatArray(expected.size)
            assertEquals(RawIntResult(WhisperStatus.OK, expected.size), bridge.convertS16(s16, frames, channels, rate, fromS16))
            expected.indices.forEach { assertEquals(expected[it], fromS16[it], 1e-6f) } // downmixed as integers

            val short = FloatArray(expected.size - 1)
            assertEquals(
                RawIntResult(WhisperStatus.BUFFER_TOO_SMALL, expected.size),
                bridge.convertF32(f32, frames, channels, rate, short),
            )
            assertTrue(short.all { it == 0f }, "nothing is written")
        }
    }

    /** [input] through the streaming resampler in chunks of 1,000 frames. */
    private fun resampledInChunks(bridge: NativeWhisperBridge, input: FloatArray, frames: Int, channels: Int, rate: Int): FloatArray {
        val resampler = bridge.resamplerCreate(rate, channels, PcmFormat.F32).handle
        val out = ArrayList<Float>()
        val buffer = FloatArray(4_096)
        for (start in 0 until frames step 1_000) {
            val n = minOf(1_000, frames - start)
            val chunk = input.copyOfRange(start * channels, (start + n) * channels)
            val result = bridge.resamplerProcessF32(resampler, chunk, n, channels, buffer)
            assertEquals(WhisperStatus.OK, result.status)
            repeat(result.value) { out += buffer[it] }
        }
        repeat(bridge.resamplerFlush(resampler, buffer).value) { out += buffer[it] }
        bridge.resamplerFree(resampler)
        return out.toFloatArray()
    }

    @Test
    fun kotlinSileroFixturesAreByteIdenticalToTheNativeTestModels() {
        // SHA-256 pinned in kggml-whisper/native/tests/tiny_silero_model.hpp (#302).
        for (variant in TinySileroModel.Variant.entries) {
            val sha = MessageDigest.getInstance("SHA-256").digest(TinySileroModel.bytes(variant)).joinToString("") { "%02x".format(it) }
            assertEquals(TinySileroModel.SHA256.getValue(variant), sha, "$variant")
        }
    }

    @Test
    fun nativeInfoMatchesThePinnedUpstream() {
        val info = WhisperEngine.nativeInfo()
        assertEquals("1.9.6", info.whisperCppVersion)
        assertEquals("197887742188b0ca0368e350b6815e57a80e1375", info.whisperCppCommit)
        assertFalse(info.hasCoreMl, "CoreML is only compiled into iOS builds")
        assertTrue(info.systemInfo.isNotEmpty())
    }

    @Test
    fun cpuOnlyPassesUseGpuFalseToWhisperInit() = runBlocking {
        if (KggmlWhisperJni.nativeTestHooksAvailable()) {
            val out = IntArray(2)
            assertEquals(WhisperStatus.OK, KggmlWhisperJni.nativeTestResolveUseGpu(WhisperBackendKind.CPU, out))
            assertEquals(0, out[0], "CPU_ONLY must resolve to use_gpu = false")
            assertEquals(0, out[1], "CPU_ONLY must never allow the CoreML encoder")
            assertEquals(WhisperStatus.OK, KggmlWhisperJni.nativeTestResolveUseGpu(WhisperBackendKind.VULKAN, out))
            assertEquals(1, out[0])
        }
        cpuEngine().use { engine ->
            assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
            assertFalse(engine.usesGpu, "whisper context was created with use_gpu = true")
        }
    }

    @Test
    fun tokenDataCrossesJniWithDtwTimesAndFlashAttentionOff() {
        assertEquals(0, dtwTimedTokens(WhisperAlignmentHeads.NONE), "no DTW without alignment heads")
        assertTrue(dtwTimedTokens(WhisperAlignmentHeads.AUTO) > 0, "text tokens carry DTW times")
    }

    /**
     * Loads the fixture through the JNI bridge with [heads], transcribes 2 s with token timestamps, checks every
     * segment's token data and returns how many text tokens DTW timed.
     */
    private fun dtwTimedTokens(heads: WhisperAlignmentHeads): Int {
        val bridge = WhisperBridgeHolder.platform.get()
        val speech = FloatArray(32_000) { 0.1f * ((it % 100) / 50f - 1f) }
        val init = bridge.initModel(ModelSource.Path(modelFile.absolutePath), WhisperBackendKind.CPU, 0, true, heads.ordinal)
        assertEquals(WhisperStatus.OK, init.status, bridge.lastError())
        try {
            if (KggmlWhisperJni.nativeTestHooksAvailable()) {
                val expected = if (heads == WhisperAlignmentHeads.NONE) 1 else 0
                assertEquals(expected, KggmlWhisperJni.nativeTestFlashAttn(init.handle), "flash attention with $heads")
            }
            val params = RawTranscribeParams(null, null, 2, false, true, false, false, 16, 0f, 0f, tokenTimestamps = true)
            assertEquals(WhisperStatus.OK, bridge.transcribe(init.handle, speech, speech.size, params), bridge.lastError())
            val count = bridge.segmentCount(init.handle).value
            assertTrue(count > 0)
            val timed = (0 until count).sumOf { index -> checkTokenData(bridge.segmentTokenData(init.handle, index)) }
            assertEquals(WhisperStatus.INVALID_ARGUMENT, bridge.segmentTokenData(init.handle, count).status)
            return timed
        } finally {
            bridge.free(init.handle)
        }
    }

    /** Checks the shape of one segment's token data and returns its text tokens with DTW times. */
    private fun checkTokenData(data: RawTokenDataResult): Int {
        assertEquals(WhisperStatus.OK, data.status)
        assertEquals(data.size * 4, data.times.size)
        assertEquals(data.size * 2, data.probs.size)
        assertEquals(data.size, data.texts.size)
        var dtwTimed = 0
        for (i in 0 until data.size) {
            val special = data.flags[i] and RawTokenDataResult.TOKEN_SPECIAL != 0
            assertEquals(data.ids[i] >= 50_256, special, "special flag of ${data.ids[i]}")
            if (special) continue
            assertTrue(data.times[i * 4] >= 0 && data.times[i * 4 + 1] >= data.times[i * 4], "token $i")
            if (data.times[i * 4 + 2] >= 0) dtwTimed++
        }
        data.textTokens().forEach { assertTrue(it.startMs >= 0 && it.endMs >= it.startMs, "$it") }
        return dtwTimed
    }

    /** Runs [block] with the next [count] native weight-buffer allocations failing, then disarms the hook. */
    private inline fun <T> withFailedWeightAllocs(count: Int, block: () -> T): T {
        assertTrue(KggmlWhisperJni.nativeTestFailWeightAllocs(count))
        try {
            return block()
        } finally {
            KggmlWhisperJni.nativeTestFailWeightAllocs(0)
        }
    }

    @Test
    fun beamSearchAndGreedyBestOfOneDecodeOnTheRealEngine() = runBlocking {
        cpuEngine().use { engine ->
            val options = listOf(
                TranscriptionOptions(decoding = WhisperDecoding.BeamSearch(beamSize = 5)),
                TranscriptionOptions(decoding = WhisperDecoding.BeamSearch(beamSize = 8, bestOf = 8), temperature = 0.2f),
                TranscriptionOptions(decoding = WhisperDecoding.Greedy(bestOf = 1), temperature = 0.4f),
                TranscriptionOptions(suppressNonSpeechTokens = true, logProbThreshold = Float.NEGATIVE_INFINITY),
            )
            for (option in options) {
                // The tiny fixture's random weights make the text meaningless: check the structure only.
                val result = engine.transcribe(noise(32_000), options = option)
                assertEquals(2000L, result.audioDurationMs, "$option")
                result.segments.forEachIndexed { i, segment ->
                    assertEquals(i, segment.index)
                    assertTrue(segment.startMs in 0..segment.endMs, "$option: $segment")
                }
                assertTrue(result.segments.zipWithNext().all { (a, b) -> a.endMs <= b.startMs + 10 }, "$option")
            }
        }
    }

    @Test
    fun kvCacheAllocationFailureIsOutOfMemoryAndTheEngineStaysUsable() = runBlocking {
        assumeTrue(KggmlWhisperJni.nativeTestHooksAvailable(), "native test hooks not compiled in")
        val jni = WhisperBridgeHolder.platform.get()
        val forcing = object : NativeWhisperBridge by jni {
            override fun transcribe(handle: Long, samples: FloatArray, count: Int, params: RawTranscribeParams): Int {
                if (params.decoding == RawDecoding.BEAM_SEARCH) {
                    // whisper.cpp's "failed to allocate the KV cache for the decoders" return code.
                    assertTrue(KggmlWhisperJni.nativeTestForceFullRc(handle, -7))
                }
                return jni.transcribe(handle, samples, count, params)
            }
        }
        WhisperEngine.open(
            modelPath = modelFile.absolutePath,
            backendConfig = BackendConfig.CPU,
            options = WhisperEngineOptions(),
            bridges = WhisperBridgeHolder { forcing },
            availableBackends = { setOf(ComputeBackend.CPU_ONLY) },
            dispatcherFactory = SerialDispatcherFactory.Default,
        ).use { engine ->
            val beam = TranscriptionOptions(decoding = WhisperDecoding.BeamSearch(beamSize = 8))
            val e = assertFailsWith<OutOfMemoryException> { engine.transcribe(noise(16_000), options = beam) }
            assertTrue("code -7" in e.message.orEmpty(), e.message)
            assertEquals(1000L, engine.transcribe(noise(16_000)).audioDurationMs) // greedy afterwards
        }
    }

    @Test
    fun fitAudioEncodesAShorterWindow() = runBlocking {
        // #399: the window whisper.cpp ran with, read back from the native state after each decode.
        assumeTrue(KggmlWhisperJni.nativeTestHooksAvailable(), "native test hooks not compiled in")
        val jni = WhisperBridgeHolder.platform.get()
        val windows = CopyOnWriteArrayList<Int>()
        val reading = object : NativeWhisperBridge by jni {
            override fun transcribe(handle: Long, samples: FloatArray, count: Int, params: RawTranscribeParams): Int =
                jni.transcribe(handle, samples, count, params).also { windows += KggmlWhisperJni.nativeTestAudioCtx(handle, 0L) }

            override fun transcribeWithState(
                handle: Long,
                state: Long,
                samples: FloatArray,
                count: Int,
                params: RawTranscribeParams,
                promptTokens: IntArray,
                promptCount: Int,
                listener: WhisperSegmentListener?,
            ): Int = jni.transcribeWithState(handle, state, samples, count, params, promptTokens, promptCount, listener)
                .also { windows += KggmlWhisperJni.nativeTestAudioCtx(handle, state) }
        }
        WhisperEngine.open(
            modelPath = modelFile.absolutePath,
            backendConfig = BackendConfig.CPU,
            options = WhisperEngineOptions(),
            bridges = WhisperBridgeHolder { reading },
            availableBackends = { setOf(ComputeBackend.CPU_ONLY) },
            dispatcherFactory = SerialDispatcherFactory.Default,
        ).use { engine ->
            val fit = TranscriptionOptions(encoderWindow = WhisperEncoderWindow.FitAudio())
            assertEquals(2000L, engine.transcribe(noise(32_000), options = fit).audioDurationMs)
            assertEquals(2000L, engine.transcribe(noise(32_000)).audioDurationMs)
            assertEquals(40_000L, engine.transcribe(noise(16_000 * 40), options = fit).audioDurationMs)
            // 2 s + 2 s margin = 200 frames -> 256; the default runs the full window; 40 s cannot be shortened.
            assertEquals(listOf(256, 0, 0), windows.toList())

            windows.clear()
            val speech = FloatArray(1_500 * 16) { 0.1f * ((it % 100) / 50f - 1f) }
            val stream = engine.transcribeStream(
                flowOf(speech, FloatArray(900 * 16)),
                options = StreamingOptions(partialStepMs = 0, transcription = fit),
            )
            stream.collect {} // only the windows matter
            assertTrue(windows.isNotEmpty())
            assertTrue(windows.all { it in 1 until 1_500 }, "streaming decodes are fitted: $windows")
        }
    }

    @Test
    fun refusedWeightBufferIsATypedErrorNotAProcessAbort() = runBlocking {
        // #274: whisper.cpp used to abort the process (GGML_ASSERT) when a weight buffer could not be allocated.
        assumeTrue(KggmlWhisperJni.nativeTestHooksAvailable(), "native test hooks not compiled in")
        val e = withFailedWeightAllocs(1) { assertFailsWith<OutOfMemoryException> { cpuEngine() } }
        assertTrue("weight buffers" in e.message.orEmpty(), e.message)
        // The process is still alive and the next load of the same model works.
        cpuEngine().use { engine ->
            assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
            assertEquals(1000L, engine.transcribe(noise(16_000)).audioDurationMs)
        }
    }

    @Test
    fun refusedGpuWeightBufferFallsBackToTheCpuOrIsTyped() = runBlocking {
        assumeTrue(KggmlWhisperJni.nativeTestHooksAvailable(), "native test hooks not compiled in")
        val gpu = KggmlRuntime.availableBackends().firstOrNull { it.isAccelerated && it != ComputeBackend.NPU_COREML }
        assumeTrue(gpu != null, "no GPU backend on this host")
        val config = BackendConfig(backend = checkNotNull(gpu))
        withFailedWeightAllocs(1) {
            WhisperEngine(modelFile.absolutePath, config).use { engine ->
                assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
                assertFalse(engine.usesGpu)
            }
        }
        val e = withFailedWeightAllocs(1) {
            assertFailsWith<BackendUnavailableException> {
                WhisperEngine(modelFile.absolutePath, config, WhisperEngineOptions(allowBackendFallback = false))
            }
        }
        assertEquals(gpu, e.backend)
    }

    @Test
    fun autoFallsBackToAnAvailableBackend() = runBlocking {
        WhisperEngine(modelFile.absolutePath).use { engine ->
            assertTrue(engine.activeBackend in KggmlRuntime.availableBackends(), "${engine.activeBackend}")
            assertEquals(engine.activeBackend != ComputeBackend.CPU_ONLY, engine.usesGpu)
        }
    }

    @Test
    fun transcribesFloatShortResampledAndShortInput() = runBlocking {
        cpuEngine().use { engine ->
            val mono = engine.transcribe(noise(16_000))
            assertEquals(1000L, mono.audioDurationMs)
            assertEquals(ComputeBackend.CPU_ONLY, mono.backend)
            mono.segments.forEach { assertTrue(it.endMs >= it.startMs) }

            val stereo44k = noise(44_100 * 2)
            assertEquals(1000L, engine.transcribe(stereo44k, sampleRate = 44_100, channels = 2).audioDurationMs)

            val pcm16 = ShortArray(48_000) { ((it % 200) - 100).toShort() }
            assertEquals(1000L, engine.transcribe(pcm16, sampleRate = 48_000).audioDurationMs)

            // 200 ms and empty input are zero-padded natively to the 1000 ms floor.
            assertEquals(200L, engine.transcribe(noise(3_200)).audioDurationMs)
            assertEquals(0L, engine.transcribe(FloatArray(0)).audioDurationMs)
        }
    }

    @Test
    fun nativeErrorsAreTyped() = runBlocking {
        assertFailsWith<ModelLoadException> { WhisperEngine(File(modelFile.parentFile, "missing-${System.nanoTime()}.bin").path) }
        val garbage = File.createTempFile("kggml-whisper-garbage-", ".bin").apply { writeText("not a whisper model") }
        try {
            assertFailsWith<ModelLoadException> { WhisperEngine(garbage.path, BackendConfig.CPU) }
        } finally {
            garbage.delete()
        }
        cpuEngine().use { engine ->
            assertFailsWith<InvalidInputException> {
                engine.transcribe(noise(16_000), options = TranscriptionOptions(language = "xx-not-a-language"))
            }
            engine.transcribe(noise(16_000)) // still usable
        }
    }

    @Test
    fun cancellationAbortsNativeDecodingPromptlyAndTheEngineStaysUsable() = runBlocking {
        WhisperEngine(modelFile.absolutePath, BackendConfig.CPU.copy(cpuThreads = 2)).use { engine ->
            // Baseline: one full 30 s whisper window.
            val window = TimeSource.Monotonic.markNow()
            engine.transcribe(noise(16_000 * 30, seed = 3))
            val perWindow = window.elapsedNow()

            // Twenty windows (10 min of audio) would take ~20x the baseline; cancellation must stop far sooner.
            val long = noise(16_000 * 600, seed = 7)
            val running = async(Dispatchers.Default) { engine.transcribe(long) }
            withTimeout(30.seconds) { while (!engine.isTranscribing) delay(1) }
            delay(perWindow / 2)
            val mark = TimeSource.Monotonic.markNow()
            running.cancel()
            assertFailsWith<CancellationException> { running.await() }
            val elapsed = mark.elapsedNow()
            // A quarter of the ~20-window full decode: still "far sooner", with headroom for the abort landing a few
            // windows late on a loaded shared CI runner (seen: 1.26 s against a 3-window 1.14 s budget, #142).
            val budget = perWindow * 5 + 250.milliseconds
            assertTrue(elapsed < budget, "native decoding took $elapsed to stop (budget $budget, one window $perWindow)")
            assertFalse(engine.isTranscribing)

            assertEquals(1000L, engine.transcribe(noise(16_000)).audioDurationMs)
        }
    }

    @Test
    fun multipleInstancesCoexistAndTranscribeConcurrently() = runBlocking {
        // One decoder thread each so three engines fit on small CI runners without oversubscription.
        val engines = List(3) { WhisperEngine(modelFile.absolutePath, BackendConfig.CPU.copy(cpuThreads = 1)) }
        try {
            val results = engines.mapIndexed { i, engine ->
                async(Dispatchers.Default) { List(2) { engine.transcribe(noise(16_000, seed = i)) } }
            }.awaitAll()
            results.flatten().forEach { assertEquals(1000L, it.audioDurationMs) }
            // Same input on separate instances decodes identically: no state leaks between contexts.
            val a = engines[0].transcribe(noise(16_000, seed = 9))
            val b = engines[1].transcribe(noise(16_000, seed = 9))
            assertEquals(a.segments.map { it.text }, b.segments.map { it.text })
        } finally {
            engines.forEach { it.close() }
        }
    }

    @Test
    fun closedEnginesReleaseTheirRuntimeReferences() = runBlocking {
        repeat(10) { cpuEngine().use { it.transcribe(noise(1_600)) } }
        val engines = List(4) { cpuEngine() }
        assertTrue(KggmlRuntime.isInitialized(), "every live whisper context holds a runtime reference")
        engines.forEach { it.close() }
        // Native release runs asynchronously on each engine's thread after close().
        withTimeout(10.seconds) { while (KggmlRuntime.isInitialized()) delay(5) }
        assertFalse(KggmlRuntime.isInitialized())
    }
}
