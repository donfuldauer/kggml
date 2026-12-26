package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.core.TranscriptionEvent.CommittedSegment
import com.donfuldauer.kggml.core.TranscriptionEvent.Completed
import com.donfuldauer.kggml.core.TranscriptionWord
import com.donfuldauer.kggml.whisper.streaming.VadConfig
import com.donfuldauer.kggml.whisper.streaming.VadDetector
import kotlin.concurrent.atomics.AtomicReference
import kotlin.random.Random
import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.flow.transformWhile
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.TestResult
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout

/**
 * [WhisperEngine] (batch and streaming) against the real native library, driven by the synthetic [TinyWhisperModel]
 * fixture and generated PCM. Shared by the platforms whose tests reach the native library through a platform binding
 * other than the JVM's: `iosSimulatorArm64Test` (cinterop, `usePinned` zero-copy, `staticCFunction` segment
 * callback) and Android instrumented tests (JNI on the device). The JVM has its own, larger suite
 * (`JvmNativeWhisperTest`, `JvmNativeWhisperStreamTest`).
 *
 * Every case runs on [ComputeBackend.CPU_ONLY]: simulators and emulators cannot reliably allocate GPU buffers, and the
 * GPU <-> CPU toggle policy is covered by the commonTest fakes.
 */
abstract class NativeWhisperEngineContract {
    private companion object {
        /** First special id of the fixture's English-only vocabulary. */
        const val ENGLISH_EOT = 50256
    }

    /** Writes [bytes] to a fresh temporary file and returns its path. */
    protected abstract fun writeTempFile(prefix: String, bytes: ByteArray): String

    protected abstract fun deleteFile(path: String)

    /** Names of the files currently in the platform's temporary directory (for the no-temp-audio-files check). */
    protected abstract fun temporaryFileNames(): Set<String>

    private lateinit var modelPath: String

    @BeforeTest
    fun writeModel() {
        modelPath = writeTempFile("kggml-whisper-tiny-", TinyWhisperModel.bytes())
    }

    @AfterTest
    fun deleteModel() {
        if (::modelPath.isInitialized) deleteFile(modelPath)
    }

    private fun nativeTest(block: suspend CoroutineScope.() -> Unit): TestResult = runTest(timeout = 240.seconds) {
        withContext(Dispatchers.Default, block)
    }

    private fun noise(samples: Int, seed: Int = 1): FloatArray {
        val random = Random(seed)
        return FloatArray(samples) { random.nextFloat() * 0.2f - 0.1f }
    }

    private fun speech(ms: Int) = FloatArray(ms * 16) { 0.1f * ((it % 100) / 50f - 1f) }

    private fun silence(ms: Int) = FloatArray(ms * 16)

    private fun chunked(vararg parts: FloatArray): Flow<FloatArray> = flow {
        for (p in parts) for (i in p.indices step 640) emit(p.copyOfRange(i, minOf(p.size, i + 640)))
    }

    @Test
    fun cpuOnlyRunsWithoutTheGpu() = nativeTest {
        WhisperEngine(modelPath, BackendConfig.CPU).use { engine ->
            assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
            assertFalse(engine.usesGpu, "CPU_ONLY must create the whisper context with use_gpu = false")
            assertEquals(1000L, engine.transcribe(noise(16_000)).audioDurationMs)
            assertEquals(1000L, engine.transcribe(ShortArray(48_000), sampleRate = 48_000).audioDurationMs)
            assertEquals(1000L, engine.transcribe(noise(88_200), sampleRate = 44_100, channels = 2).audioDurationMs)
        }
    }

    @Test
    fun transcriptionsReportTheirTimings() = nativeTest {
        WhisperEngine(modelPath, BackendConfig.CPU).use { engine ->
            assertTrue(engine.loadMs > 0.0, "load: ${engine.loadMs}")
            val result = engine.transcribe(noise(32_000))
            val timings = assertNotNull(result.timings)
            assertEquals(2_000L, timings.audioDurationMs)
            val encodeMs = assertNotNull(timings.encodeMs)
            val decodeMs = assertNotNull(timings.decodeMs)
            assertTrue(encodeMs > 0.0 && decodeMs >= 0.0, "$timings")
            assertTrue(timings.totalMs >= encodeMs + decodeMs, "$timings")
            assertTrue(assertNotNull(timings.realTimeFactor) > 0.0, "$timings")
            assertEquals(timings, assertIs<Completed>(result.toEvents().last()).timings)
            val events = engine.transcribeStream(chunked(speech(2_000), silence(1_000))).toList()
            val streamed = assertNotNull(assertIs<Completed>(events.last()).timings)
            assertEquals(3_000L, streamed.audioDurationMs)
            assertTrue(streamed.totalMs > 0.0 && assertNotNull(streamed.encodeMs) > 0.0, "$streamed")
        }
    }

    @Test
    fun beamSearchAndGreedyBestOfOneDecode() = nativeTest {
        WhisperEngine(modelPath, BackendConfig.CPU).use { engine ->
            for (decoding in listOf(WhisperDecoding.BeamSearch(beamSize = 5), WhisperDecoding.Greedy(bestOf = 1))) {
                // Random fixture weights: the text is meaningless, so only the structure is checked.
                val result = engine.transcribe(noise(32_000), options = TranscriptionOptions(decoding = decoding))
                assertEquals(2000L, result.audioDurationMs, "$decoding")
                result.segments.forEachIndexed { i, segment ->
                    assertEquals(i, segment.index)
                    assertTrue(segment.startMs in 0..segment.endMs, "$decoding: $segment")
                }
            }
        }
    }

    @Test
    fun fittedEncoderWindowTranscribesAndStreams() = nativeTest {
        // #399: whisper.cpp encodes only the fitted window (the JVM suite reads the window back through a test hook).
        WhisperEngine(modelPath, BackendConfig.CPU).use { engine ->
            val fit = TranscriptionOptions(encoderWindow = WhisperEncoderWindow.FitAudio())
            for (samples in listOf(4_000, 32_000, 16_000 * 40)) {
                val result = engine.transcribe(noise(samples), options = fit)
                assertEquals(samples / 16L, result.audioDurationMs, "$samples samples")
                result.segments.forEachIndexed { i, segment ->
                    assertEquals(i, segment.index)
                    assertTrue(segment.startMs in 0..segment.endMs, "$samples samples: $segment")
                }
            }
            val words = TranscriptionOptions(
                encoderWindow = WhisperEncoderWindow.FitAudio(marginMs = 0),
                timestamps = TimestampOptions(words = true, tokens = true),
            )
            val timed = engine.transcribe(noise(32_000), options = words)
            timed.segments.forEach { assertWordsValid(it.text, it.startMs, it.endMs, it.words) }

            val options = StreamingOptions(partialStepMs = 300, transcription = fit)
            val events = engine.transcribeStream(chunked(speech(1_500), silence(900)), options = options).toList()
            assertIs<Completed>(events.last())
        }
    }

    /** #418: models read from a descriptor range and from memory (bodies in NativeModelSourceChecks.kt). */
    @Test
    fun modelsLoadFromDescriptorsAndMemory() = nativeTest {
        with(NativeModelSourceChecks(modelPath, ::writeTempFile, ::deleteFile)) {
            aModelInMemory()
            aRangeOfADescriptorThatIsClosedAfterTheLoad()
            rangesOutsideTheModelAreModelLoadExceptions()
        }
    }

    @Test
    fun reinitializeFreesAndReloadsTheNativeContext() = nativeTest {
        WhisperEngine(modelPath, BackendConfig.CPU).use { engine ->
            assertEquals(ComputeBackend.CPU_ONLY, engine.reinitialize(BackendConfig.CPU.copy(cpuThreads = 1)))
            assertFalse(engine.usesGpu)
            assertEquals(1, engine.backendConfig.cpuThreads)
            assertEquals(ComputeBackend.CPU_ONLY, engine.transcribe(noise(16_000)).backend)
        }
    }

    @Test
    fun cancellationAndMultipleInstances() = nativeTest {
        val engines = List(2) { WhisperEngine(modelPath, BackendConfig.CPU.copy(cpuThreads = 1)) }
        try {
            engines.map { e -> async(Dispatchers.Default) { e.transcribe(noise(16_000)) } }.awaitAll()
            val running = async(Dispatchers.Default) { engines[0].transcribe(noise(16_000 * 600)) }
            withTimeout(30.seconds) { while (!engines[0].isTranscribing) delay(1) }
            running.cancel()
            assertFailsWith<CancellationException> { running.await() }
            assertEquals(1000L, engines[0].transcribe(noise(16_000)).audioDurationMs)
        } finally {
            engines.forEach { it.close() }
        }
    }

    /** #409: a multi-window clip reports increasing progress and the segments [WhisperEngine.transcribe] returns. */
    @Test
    fun transcribeEventsReportProgressAndTheSegmentsOfTranscribe() = nativeTest {
        WhisperEngine(modelPath, BackendConfig.CPU).use { engine ->
            val clip = speech(40_000) // two 30 s decoder windows
            val options = TranscriptionOptions(maxTokens = 8, temperatureIncrement = 0f, timestamps = TimestampOptions())
            val expected = engine.transcribe(clip, options = options)
            assertTrue(expected.segments.isNotEmpty(), "the fixture decodes segments from this clip")

            val events = engine.transcribeEvents(clip, options = options).toList()
            val progress = events.filterIsInstance<TranscriptionEvent.Progress>().map { it.percent }
            assertTrue(progress.size >= 3, "a report per decoder window and the final 100: $progress")
            assertEquals(progress.distinct().sorted(), progress, "progress strictly increases")
            assertEquals(100, progress.last())
            assertEquals(expected.segments.map { it.toEvent() }, events.filterIsInstance<CommittedSegment>())
            val completed = assertIs<Completed>(events.last())
            assertEquals(Completed(expected.segments.size, 40_000), completed.copy(timings = null))
            assertNotNull(completed.timings?.encodeMs, "the engine reports its timings with the events (#413)")
            assertEquals(1, events.count { it is Completed })

            // 16-bit input at 48 kHz stereo is converted natively like transcribe's.
            val pcm16 = engine.transcribeEvents(ShortArray(96_000), sampleRate = 48_000, channels = 2).toList()
            assertEquals(Completed(engine.transcribe(ShortArray(96_000), 48_000, 2).segments.size, 1000), pcm16.last().untimed())
        }
    }

    /** #409: cancelling the collector after the first segment aborts the decode; the segment stays, the engine works. */
    @Test
    fun cancellingTranscribeEventsAfterTheFirstSegmentStopsTheDecode() = nativeTest {
        WhisperEngine(modelPath, BackendConfig.CPU).use { engine ->
            val options = TranscriptionOptions(maxTokens = 8, temperatureIncrement = 0f)
            val events = withTimeout(60.seconds) {
                engine.transcribeEvents(speech(300_000), options = options) // ten decoder windows
                    .transformWhile {
                        emit(it)
                        it !is CommittedSegment
                    }.toList()
            }
            val first = assertIs<CommittedSegment>(events.last())
            assertEquals(0, first.index)
            assertTrue(events.filterIsInstance<TranscriptionEvent.Progress>().all { it.percent < 100 }, "$events")
            withTimeout(30.seconds) { while (engine.isTranscribing) delay(1) }
            assertEquals(1000L, engine.transcribe(noise(16_000)).audioDurationMs)
        }
    }

    /** Silero VAD (#302) with the synthetic always / never speech models of [TinySileroModel]. */
    @Test
    fun sileroVadDetectsTranscribesAndStreams() = nativeTest {
        val always = writeTempFile("kggml-silero-always-", TinySileroModel.bytes(TinySileroModel.Variant.ALWAYS))
        val never = writeTempFile("kggml-silero-never-", TinySileroModel.bytes(TinySileroModel.Variant.NEVER))
        val audio = noise(16_000 * 3)
        val vadOptions = TranscriptionOptions(language = "en", maxTokens = 8, vad = SileroVadOptions())
        val sileroStream = StreamingOptions(
            transcription = TranscriptionOptions(language = "en", maxTokens = 8),
            vad = VadConfig(detector = VadDetector.Silero()),
            partialStepMs = 0,
        )
        try {
            WhisperEngine(modelPath, BackendConfig.CPU, WhisperEngineOptions(vadModelPath = always)).use { engine ->
                assertTrue(engine.hasVadModel)
                assertEquals(listOf(SpeechRegion(0, 3_000)), engine.detectSpeech(audio))
                val result = engine.transcribe(audio, options = vadOptions)
                assertEquals(listOf(SpeechRegion(0, 3_000)), result.speechRegions)
                for (segment in result.segments) assertTrue(segment.startMs in 0..segment.endMs && segment.endMs <= 3_000, "$segment")
                val events = engine.transcribeStream(chunked(speech(2_000), silence(1_000)), options = sileroStream).toList()
                assertIs<Completed>(events.last(), "$events")
                for (c in events.filterIsInstance<CommittedSegment>()) assertTrue(c.endMs <= 3_000, "$c")
            }
            WhisperEngine(modelPath, BackendConfig.CPU, WhisperEngineOptions(vadModelPath = never)).use { engine ->
                assertEquals(emptyList(), engine.detectSpeech(audio))
                val result = engine.transcribe(audio, options = vadOptions)
                assertEquals(emptyList(), result.speechRegions)
                assertTrue(result.segments.isEmpty(), "${result.segments}")
                val events = engine.transcribeStream(chunked(speech(2_000), silence(1_000)), options = sileroStream).toList()
                assertEquals(listOf<TranscriptionEvent>(Completed(0, 3_000)), events.untimed())
            }
            assertFailsWith<ModelLoadException> {
                WhisperEngine(modelPath, BackendConfig.CPU, WhisperEngineOptions(vadModelPath = "$never.missing"))
            }
        } finally {
            deleteFile(always)
            deleteFile(never)
        }
    }

    @Test
    fun missingModelIsTyped() = nativeTest {
        assertFailsWith<ModelLoadException> { WhisperEngine("$modelPath.missing", BackendConfig.CPU) }
    }

    @Test
    fun streamsCommittedSegmentsInOrderWithoutTemporaryFiles() = nativeTest {
        val before = temporaryFileNames()
        WhisperEngine(modelPath, BackendConfig.CPU).use { engine ->
            val parts = buildList {
                repeat(4) {
                    add(speech(2_400))
                    add(silence(900))
                }
                add(speech(31_200)) // split at the 30 s window: prompt carry-over across windows
                add(silence(990))
            }.toTypedArray()
            val events = withTimeout(180.seconds) { engine.transcribeStream(chunked(*parts)).toList() }
            assertTrue(events.none { it is TranscriptionEvent.Error }, "$events")
            val completed = assertIs<Completed>(events.last())
            assertEquals(parts.sumOf { it.size } / 16L, completed.audioDurationMs)
            val committed = events.filterIsInstance<CommittedSegment>()
            assertEquals(completed.segmentCount, committed.size)
            assertEquals(committed.indices.toList(), committed.map { it.index })
            committed.zipWithNext().forEach { (a, b) -> assertTrue(a.endMs <= b.startMs, "$a then $b") }

            // int16 at 48 kHz stereo through the native streaming resampler.
            val pcm = ShortArray(48 * 2 * 2_000) { ((it / 2 % 300) - 150).toShort() }
            val events16 = engine.transcribeStream(
                flow<ShortArray> {
                    emit(pcm)
                    emit(ShortArray(48 * 2 * 900))
                },
                sampleRate = 48_000,
                channels = 2,
            ).toList()
            assertEquals(2_900L, assertIs<Completed>(events16.last()).audioDurationMs)
        }
        assertEquals(emptySet(), temporaryFileNames() - before, "no temporary audio files")
    }

    /** The invariants of words on the random-weight fixture (#303): their times are meaningless, their shape is not. */
    private fun assertWordsValid(text: String, startMs: Long, endMs: Long, words: List<TranscriptionWord>) {
        if (text.isNotBlank()) assertTrue(words.isNotEmpty(), "a segment with text '$text' has words")
        var previousStart = startMs
        for (word in words) {
            assertTrue(word.text.isNotEmpty(), "$word")
            assertTrue(
                word.startMs >= previousStart && word.startMs in startMs..endMs && word.endMs in word.startMs..endMs,
                "$word in $startMs..$endMs",
            )
            assertTrue(word.probability in 0f..1f, "$word")
            previousStart = word.startMs
        }
    }

    @Test
    fun wordAndTokenTimestampsHoldTheirInvariants() = nativeTest {
        WhisperEngine(modelPath, BackendConfig.CPU).use { engine ->
            val result = engine.transcribe(
                speech(2_000),
                options = TranscriptionOptions(timestamps = TimestampOptions(tokens = true)),
            )
            assertTrue(result.segments.any { it.text.isNotBlank() }, "the fixture decodes text from this input: $result")
            for (segment in result.segments) {
                assertWordsValid(segment.text, segment.startMs, segment.endMs, segment.words)
                if (segment.text.isNotBlank()) assertTrue(segment.tokens.isNotEmpty(), "$segment")
                for (token in segment.tokens) {
                    assertTrue(token.id in 0 until ENGLISH_EOT, "special tokens are never included: $token")
                    assertTrue(token.startMs in segment.startMs..token.endMs && token.endMs <= segment.endMs, "$token in $segment")
                    assertTrue(token.probability in 0f..1f && token.logProbability <= 0f, "$token")
                }
            }
            // Without timestamps nothing is read; words only without tokens.
            assertTrue(engine.transcribe(speech(2_000)).segments.all { it.words.isEmpty() && it.tokens.isEmpty() })
            val words = engine.transcribe(speech(2_000), options = TranscriptionOptions(timestamps = TimestampOptions()))
            assertTrue(words.segments.all { it.tokens.isEmpty() })
            assertTrue(words.segments.any { it.words.isNotEmpty() })
        }
    }

    @Test
    fun dtwAlignmentHeadsLoadAndTimeWords() = nativeTest {
        val dtw = WhisperEngineOptions(alignmentHeads = WhisperAlignmentHeads.AUTO)
        WhisperEngine(modelPath, BackendConfig.CPU, dtw).use { engine ->
            val result = engine.transcribe(
                speech(2_000),
                options = TranscriptionOptions(timestamps = TimestampOptions(tokens = true)),
            )
            for (segment in result.segments) assertWordsValid(segment.text, segment.startMs, segment.endMs, segment.words)
            assertTrue(result.segments.any { it.tokens.isNotEmpty() }, "$result")
        }
        // An explicit preset for another model family fails the load, without trying another backend.
        assertFailsWith<InvalidInputException> {
            WhisperEngine(modelPath, BackendConfig.CPU, WhisperEngineOptions(alignmentHeads = WhisperAlignmentHeads.LARGE_V3))
        }
        assertFailsWith<IllegalArgumentException> {
            WhisperEngine(modelPath, BackendConfig.CPU.copy(useFlashAttention = true), dtw)
        }
    }

    @Test
    fun streamsCommitWordsInStreamTime() = nativeTest {
        WhisperEngine(modelPath, BackendConfig.CPU).use { engine ->
            val options = StreamingOptions(transcription = TranscriptionOptions(timestamps = TimestampOptions()), partialStepMs = 0)
            val events = withTimeout(120.seconds) {
                engine.transcribeStream(
                    chunked(silence(600), speech(2_400), silence(900), speech(1_500), silence(900)),
                    options = options,
                ).toList()
            }
            assertTrue(events.none { it is TranscriptionEvent.Error }, "$events")
            val committed = events.filterIsInstance<CommittedSegment>()
            assertTrue(committed.isNotEmpty(), "$events")
            committed.forEach { assertWordsValid(it.text, it.startMs, it.endMs, it.words) }
        }
    }

    @Test
    fun cancellationAndCloseEndStreamsCleanly() = nativeTest {
        val engine = WhisperEngine(modelPath, BackendConfig.CPU.copy(cpuThreads = 1))
        val endless = flow { while (true) emit(speech(100)) }
        val first = AtomicReference<TranscriptionEvent?>(null)
        val job = launch(Dispatchers.Default) { engine.transcribeStream(endless).collect { val _ = first.compareAndSet(null, it) } }
        withTimeout(60.seconds) { while (first.load() == null) delay(1) }
        withTimeout(30.seconds) { job.cancelAndJoin() }

        // The engine is still usable; closing it ends a live stream with InferenceCancelledException.
        val last = AtomicReference<TranscriptionEvent?>(null)
        val second = launch(Dispatchers.Default) { engine.transcribeStream(endless).collect { last.store(it) } }
        withTimeout(60.seconds) { while (last.load() == null) delay(1) }
        engine.close()
        withTimeout(30.seconds) { second.join() }
        assertIs<InferenceCancelledException>(assertIs<TranscriptionEvent.Error>(last.load()).exception)
    }
}
