package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.testing.awaitCondition
import com.donfuldauer.kggml.whisper.streaming.VadConfig
import com.donfuldauer.kggml.whisper.streaming.VadDetector
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout

/**
 * Silero voice activity detection of [WhisperEngine] (#302) on [FakeWhisperBridge]: the options, the VAD model's
 * lifecycle, [WhisperEngine.detectSpeech], [TranscriptionOptions.vad] and streams with [VadDetector.Silero].
 */
class WhisperVadTest {
    private val vadOptions = WhisperEngineOptions(vadModelPath = "/models/ggml-silero-v6.2.0.bin")

    private suspend fun <T> real(block: suspend CoroutineScope.() -> T): T =
        withContext(Dispatchers.Default) { withTimeout(10.seconds, block) }

    private fun speech(ms: Int) = FloatArray(ms * 16) { if (it % 2 == 0) 0.1f else -0.1f }

    private fun silence(ms: Int) = FloatArray(ms * 16)

    private fun concat(vararg parts: FloatArray): FloatArray {
        val out = FloatArray(parts.sumOf { it.size })
        var pos = 0
        for (p in parts) {
            p.copyInto(out, pos)
            pos += p.size
        }
        return out
    }

    private fun chunked(audio: FloatArray, chunk: Int = 320): Flow<FloatArray> =
        flowOf(*(audio.indices step chunk).map { audio.copyOfRange(it, minOf(audio.size, it + chunk)) }.toTypedArray())

    private val sileroStream = StreamingOptions(partialStepMs = 0, vad = VadConfig(detector = VadDetector.Silero()))

    // ---- options ------------------------------------------------------------------------------------------

    @Test
    fun optionsAreValidated() {
        SileroVadOptions(threshold = 0.01f, minSpeechMs = 0, minSilenceMs = 0, maxSpeechSeconds = 0, speechPadMs = 0, overlapMs = 0)
        for (t in listOf(0f, 1f, -0.1f, Float.NaN)) assertFailsWith<IllegalArgumentException> { SileroVadOptions(threshold = t) }
        assertFailsWith<IllegalArgumentException> { SileroVadOptions(minSpeechMs = -1) }
        assertFailsWith<IllegalArgumentException> { SileroVadOptions(minSilenceMs = -1) }
        assertFailsWith<IllegalArgumentException> { SileroVadOptions(maxSpeechSeconds = -1) }
        assertFailsWith<IllegalArgumentException> { SileroVadOptions(speechPadMs = -1) }
        assertFailsWith<IllegalArgumentException> { SileroVadOptions(overlapMs = -1) }
        assertFailsWith<IllegalArgumentException> { SileroVadOptions(overlapMs = Int.MAX_VALUE) }

        SpeechRegion(0, 0)
        assertFailsWith<IllegalArgumentException> { SpeechRegion(-1, 5) }
        assertFailsWith<IllegalArgumentException> { SpeechRegion(10, 5) }

        assertEquals(0.35f, VadDetector.Silero().negativeThreshold, 1e-6f)
        assertEquals(0.01f, VadDetector.Silero(threshold = 0.1f, negativeThresholdOffset = 0.5f).negativeThreshold)
        for (t in listOf(0f, 1f)) assertFailsWith<IllegalArgumentException> { VadDetector.Silero(threshold = t) }
        assertFailsWith<IllegalArgumentException> { VadDetector.Silero(negativeThresholdOffset = -0.1f) }
        assertFailsWith<IllegalArgumentException> { VadDetector.Silero(negativeThresholdOffset = 1.5f) }

        assertEquals(VadDetector.Energy, VadConfig().detector)
        // The Silero frame (32 ms) is re-checked against maxTurnMs, even where the energy frame fits.
        VadConfig(frameMs = 10, minSpeechMs = 0, preRollMs = 980, maxTurnMs = 1_000)
        assertFailsWith<IllegalArgumentException> {
            VadConfig(frameMs = 10, minSpeechMs = 0, preRollMs = 980, maxTurnMs = 1_000, detector = VadDetector.Silero())
        }

        assertNull(WhisperEngineOptions().vadModelPath)
        assertFailsWith<IllegalArgumentException> { WhisperEngineOptions(vadModelPath = " ") }
        assertFailsWith<IllegalArgumentException> { WhisperEngineOptions(vadModelPath = "a\u0000b") }
        assertNull(TranscriptionOptions().vad)
        assertNull(TranscriptionResult(emptyList(), 0, ComputeBackend.CPU_ONLY).speechRegions)
    }

    // ---- the VAD model's lifecycle --------------------------------------------------------------------------

    @Test
    fun withoutAVadModelEveryVadUseFailsEagerly() = runTest {
        val bridge = FakeWhisperBridge()
        openTestEngine(bridge).use { engine ->
            assertFalse(engine.hasVadModel)
            assertTrue(bridge.vadInits.items.isEmpty())
            assertFailsWith<IllegalArgumentException> {
                engine.transcribe(FloatArray(16_000), options = TranscriptionOptions(vad = SileroVadOptions()))
            }
            assertFailsWith<IllegalArgumentException> {
                engine.transcribe(ShortArray(16_000), options = TranscriptionOptions(vad = SileroVadOptions()))
            }
            assertFailsWith<IllegalArgumentException> { engine.detectSpeech(FloatArray(16_000)) }
            assertFailsWith<IllegalArgumentException> { engine.detectSpeech(ShortArray(16_000)) }
            assertFailsWith<IllegalArgumentException> { engine.transcribeStream(flowOf(FloatArray(16)), options = sileroStream) }
            assertTrue(bridge.transcribes.items.isEmpty(), "nothing was dispatched")
            assertTrue(bridge.vadDetectCalls.items.isEmpty())
        }
    }

    @Test
    fun theVadModelLoadsWithTheEngineAndIsFreedAfterTheContext() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge, config = BackendConfig.CPU.copy(cpuThreads = 3), options = vadOptions)
        assertTrue(engine.hasVadModel)
        val init = bridge.vadInits.items.single()
        assertEquals("/models/ggml-silero-v6.2.0.bin", init.modelPath)
        assertEquals(3, init.threads)
        assertEquals(1, bridge.liveVadCount)

        // CPU only: kept across reinitialize (no second load, no free).
        val _ = engine.reinitialize(BackendConfig.CPU)
        assertEquals(1, bridge.vadInits.items.size)
        assertTrue(bridge.freedVads.isEmpty())

        engine.closeAndAwait()
        assertEquals(0, bridge.liveVadCount)
        val order = bridge.releaseOrder.items
        assertEquals("vad:${bridge.createdVads.single()}", order.last(), "the VAD is freed after the context: $order")
        assertTrue(order.dropLast(1).last().startsWith("context:"), "$order")
    }

    @Test
    fun aVadModelThatCannotLoadFailsTheFactoryAndFreesTheContext() = runTest {
        val bridge = FakeWhisperBridge()
        bridge.vadInitStatus = { WhisperStatus.MODEL_LOAD_FAILED }
        val failure = assertFailsWith<ModelLoadException> { openTestEngine(bridge, options = vadOptions) }
        assertTrue(failure.message!!.contains("kggml_whisper_vad_init_from_file"), failure.message)
        // The failed factory closes the engine; the context is freed on its thread, asynchronously.
        awaitCondition { bridge.freedHandles == bridge.createdHandles }
        assertEquals(bridge.createdHandles, bridge.freedHandles, "the Whisper context is freed")
        assertEquals(0, bridge.liveVadCount)
    }

    // ---- offline transcription with VAD ------------------------------------------------------------------------

    @Test
    fun transcriptionWithVadPassesTheModelAndReportsTheRegions() = runTest {
        val bridge = FakeWhisperBridge()
        bridge.vadRegions = { _, _ -> longArrayOf(100, 900, 1_200, 99_999) }
        openTestEngine(bridge, options = vadOptions).use { engine ->
            val vad =
                SileroVadOptions(
                    threshold = 0.4f,
                    minSpeechMs = 120,
                    minSilenceMs = 200,
                    maxSpeechSeconds = 7,
                    speechPadMs = 10,
                    overlapMs = 50,
                )
            val result = engine.transcribe(FloatArray(32_000), options = TranscriptionOptions(vad = vad))
            val params = bridge.transcribes.items.single().params
            assertEquals(bridge.createdVads.single(), params.vadHandle)
            assertEquals(RawVadParams(0.4f, 120, 200, 7, 10, 50), params.vad)
            // The last region is clamped to the input's 2,000 ms.
            assertEquals(listOf(SpeechRegion(100, 900), SpeechRegion(1_200, 2_000)), result.speechRegions)
            assertEquals(2, result.segments.size)

            val plain = engine.transcribe(FloatArray(16_000))
            assertNull(plain.speechRegions)
            assertEquals(0L, bridge.transcribes.items.last().params.vadHandle)
        }
    }

    @Test
    fun inputWithoutSpeechGivesNoSegments() = runTest {
        val bridge = FakeWhisperBridge()
        bridge.vadRegions = { _, _ -> LongArray(0) }
        openTestEngine(bridge, options = vadOptions).use { engine ->
            val result = engine.transcribe(FloatArray(48_000), options = TranscriptionOptions(vad = SileroVadOptions()))
            assertEquals(emptyList(), result.speechRegions)
            assertTrue(result.segments.isEmpty())
            assertEquals(3_000, result.audioDurationMs)
        }
    }

    // ---- detectSpeech -------------------------------------------------------------------------------------------

    @Test
    fun detectSpeechReturnsTheRegionsOfTheResampledInput() = runTest {
        val bridge = FakeWhisperBridge()
        openTestEngine(bridge, options = vadOptions).use { engine ->
            val audio = concat(silence(512), speech(1_024), silence(1_024))
            val regions = engine.detectSpeech(audio)
            assertEquals(listOf(SpeechRegion(512, 1_536)), regions)
            val call = bridge.vadDetectCalls.items.single()
            assertEquals(bridge.createdVads.single(), call.vad)
            assertEquals(RawVadParams(), call.params)
            assertContentEquals(audio, call.samples)

            // 48 kHz stereo and 16-bit input are converted natively first; times stay those of the input.
            val stereo = FloatArray(48_000 * 2)
            assertEquals(emptyList(), engine.detectSpeech(stereo, sampleRate = 48_000, channels = 2))
            assertTrue(bridge.conversions.items.contains("f32:48000:2:48000"), "${bridge.conversions.items}")
            assertEquals(emptyList(), engine.detectSpeech(ShortArray(16_000), options = SileroVadOptions(threshold = 0.3f)))
            assertEquals(0.3f, bridge.vadDetectCalls.items.last().params.threshold)
        }
    }

    @Test
    fun cancellingDetectSpeechAbortsTheVadAndTheEngineStaysUsable() = runTest {
        val bridge = FakeWhisperBridge()
        openTestEngine(bridge, options = vadOptions).use { engine ->
            bridge.gate.blocking = true
            val running = async(Dispatchers.Default) { engine.detectSpeech(FloatArray(16_000)) }
            awaitCondition { bridge.gate.entered == 1 }
            assertTrue(engine.isTranscribing)
            running.cancel()
            assertFailsWith<CancellationException> { running.await() }
            assertEquals(listOf(bridge.createdVads.single()), bridge.vadAbortRequests.items, "the VAD's own abort")
            assertTrue(bridge.abortRequests.items.isEmpty(), "never a context abort with a VAD handle")
            bridge.gate.blocking = false
            assertEquals(emptyList(), engine.detectSpeech(FloatArray(16_000)))
        }
    }

    @Test
    fun abortActiveTranscriptionAndCloseStopADetection() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge, options = vadOptions)
        bridge.gate.blocking = true
        val first = async(Dispatchers.Default) { runCatching { engine.detectSpeech(FloatArray(16_000)) } }
        awaitCondition { bridge.gate.entered == 1 }
        assertTrue(engine.abortActiveTranscription())
        assertIs<InferenceCancelledException>(first.await().exceptionOrNull())

        val second = async(Dispatchers.Default) { runCatching { engine.detectSpeech(FloatArray(16_000)) } }
        awaitCondition { bridge.gate.entered == 2 }
        engine.close()
        assertIs<InferenceCancelledException>(second.await().exceptionOrNull())
        bridge.gate.blocking = false
    }

    // ---- streaming with Silero ------------------------------------------------------------------------------------

    @Test
    fun streamsRejectAnOfflineVadEvenWithAModel() = runTest {
        openTestEngine(FakeWhisperBridge(), options = vadOptions).use { engine ->
            val options = StreamingOptions(transcription = TranscriptionOptions(vad = SileroVadOptions()))
            val failure = assertFailsWith<IllegalArgumentException> { engine.transcribeStream(flowOf(FloatArray(16)), options = options) }
            assertTrue(failure.message!!.contains("VadConfig.detector"), failure.message)
            assertFailsWith<IllegalArgumentException> { engine.transcribeStream(flowOf(ShortArray(16)), options = options) }
        }
    }

    @Test
    fun sileroTurnsFollowTheProbabilitiesAndTheStreamOwnsItsVad() = runTest {
        val bridge = FakeWhisperBridge()
        // Speech from frame 32 (1,024 ms) to frame 63, scripted by stream position (512-sample frames).
        bridge.vadProbability = { position, _ -> if (position in 32L * 512 until 64L * 512) 0.9f else 0.05f }
        openTestEngine(bridge, options = vadOptions).use { engine ->
            val events = real { engine.transcribeStream(chunked(FloatArray(16_000 * 4)), options = sileroStream).toList() }
            assertIs<TranscriptionEvent.Completed>(events.last())
            // Onset after 3 voiced frames (frame 34) with 300 ms + 3 frames of history: the turn starts at sample
            // 35 * 512 - (4,800 + 3 * 512) = 11,584; 19 unvoiced frames (608 ms) end it after frame 82.
            val decode = bridge.stateTranscribes.items.single()
            assertEquals(83 * 512 - 11_584, decode.count)
            val committed = events.filterIsInstance<TranscriptionEvent.CommittedSegment>()
            assertEquals(11_584L / 16, committed.first().startMs)

            // The stream classified on its own VAD (one thread), never reset it, and freed it at the end.
            val streamVad = bridge.vadInits.items.last()
            assertEquals(1, streamVad.threads)
            assertEquals(2, bridge.createdVads.size)
            val vad = bridge.createdVads.last()
            assertTrue(bridge.vadProbabilityCalls.items.all { it.vad == vad })
            assertEquals(4 * 16_000 / 512, bridge.vadProbabilityCalls.items.sumOf { it.samples.size } / 512)
            assertTrue(bridge.vadResets.items.isEmpty())
            assertTrue(vad in bridge.freedVads)
            assertEquals(1, bridge.liveVadCount, "only the engine's own VAD is left")
        }
    }

    @Test
    fun hysteresisKeepsSpeechBetweenTheTwoThresholds() = runTest {
        val bridge = FakeWhisperBridge()
        // 0.4 is below the 0.5 threshold but above its 0.35 negative threshold: it neither starts speech (frames 0..31)
        // nor ends it (frames 40..99 after speech at 32..39).
        bridge.vadProbability = { position, _ ->
            when (position / 512) {
                in 32L..39L -> 0.9f
                in 0L..99L -> 0.4f
                else -> 0.05f
            }
        }
        openTestEngine(bridge, options = vadOptions).use { engine ->
            val events = real { engine.transcribeStream(chunked(FloatArray(16_000 * 5)), options = sileroStream).toList() }
            assertIs<TranscriptionEvent.Completed>(events.last())
            val decode = bridge.stateTranscribes.items.single()
            // Turn from 35 * 512 - 6,336 = 11,584 until frame 100 + 18 (19 unvoiced frames) ends it.
            assertEquals(119 * 512 - 11_584, decode.count)
        }
    }

    @Test
    fun theStreamVadSurvivesReinitializeAndIsReleasedOnClose() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge, options = vadOptions)
        val gate = kotlinx.coroutines.channels.Channel<Unit>(kotlinx.coroutines.channels.Channel.UNLIMITED)
        val audio = flow {
            emit(speech(500))
            gate.receive()
            emit(speech(500))
            gate.receive()
            emit(silence(1_000))
        }
        val collecting = async(Dispatchers.Default) { engine.transcribeStream(audio, options = sileroStream).toList() }
        awaitCondition { bridge.vadProbabilityCalls.items.isNotEmpty() }
        val vad = bridge.createdVads.last()
        val classified = bridge.vadProbabilityCalls.items.size
        // The VAD runs on the CPU whatever the model's backend: a switch needs neither its file nor a new state (#467).
        bridge.vadInitStatus = { WhisperStatus.MODEL_LOAD_FAILED }
        val _ = engine.reinitialize(BackendConfig.CPU)
        assertTrue(vad !in bridge.freedVads, "reinitialize keeps the stream's VAD")
        gate.trySend(Unit).getOrThrow()
        awaitCondition { bridge.vadProbabilityCalls.items.size > classified }
        assertEquals(vad, bridge.vadProbabilityCalls.items.last().vad)
        assertTrue(bridge.vadResets.items.isEmpty(), "its detection state is kept too")
        engine.close()
        gate.trySend(Unit).getOrThrow()
        val events = real { collecting.await() }
        assertIs<TranscriptionEvent.Error>(events.last())
        awaitCondition { vad in bridge.freedVads && bridge.liveVadCount == 0 }
    }

    @Test
    fun cancellingTheCollectorAbortsAClassification() = runTest {
        val bridge = FakeWhisperBridge()
        openTestEngine(bridge, options = vadOptions).use { engine ->
            bridge.gate.blocking = true
            val collecting = async(Dispatchers.Default) { engine.transcribeStream(chunked(speech(2_000)), options = sileroStream).toList() }
            awaitCondition { bridge.gate.entered == 1 }
            collecting.cancel()
            assertFailsWith<CancellationException> { collecting.await() }
            assertTrue(bridge.vadAbortRequests.items.isNotEmpty())
            bridge.gate.blocking = false
            awaitCondition { bridge.liveVadCount == 1 && bridge.liveStateCount == 0 }
        }
    }

    @Test
    fun aFailedClassificationEndsTheStreamWithATypedError() = runTest {
        val bridge = FakeWhisperBridge()
        bridge.vadStatus = WhisperStatus.NATIVE_FAILURE
        openTestEngine(bridge, options = vadOptions).use { engine ->
            val events = real { engine.transcribeStream(chunked(speech(1_000)), options = sileroStream).toList() }
            val error = assertIs<TranscriptionEvent.Error>(events.single())
            assertTrue(error.exception.message!!.contains("kggml_whisper_vad_probabilities"), error.exception.message)
            awaitCondition { bridge.liveVadCount == 1 }
        }
    }
}
