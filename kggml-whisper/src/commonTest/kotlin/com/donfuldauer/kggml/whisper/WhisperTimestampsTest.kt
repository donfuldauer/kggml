package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.core.TranscriptionEvent.CommittedSegment
import com.donfuldauer.kggml.core.TranscriptionEvent.PartialHypothesis
import com.donfuldauer.kggml.core.TranscriptionWord
import com.donfuldauer.kggml.testing.ConcurrentLog
import com.donfuldauer.kggml.testing.awaitCondition
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.consumeAsFlow
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout

/** Word- and token-level timestamps and DTW alignment heads (#303) against [FakeWhisperBridge]. */
class WhisperTimestampsTest {
    private val timed = TranscriptionOptions(timestamps = TimestampOptions())

    // ---- options ---------------------------------------------------------------------------------------

    @Test
    fun timestampOptionsAreValidated() {
        TimestampOptions(timestampTokenThreshold = 0f, timestampTokenSumThreshold = 1f, maxSegmentChars = 0)
        TimestampOptions(words = false, tokens = false) // allowed: only turns token timestamps on
        assertFailsWith<IllegalArgumentException> { TimestampOptions(timestampTokenThreshold = 1.5f) }
        assertFailsWith<IllegalArgumentException> { TimestampOptions(timestampTokenThreshold = Float.NaN) }
        assertFailsWith<IllegalArgumentException> { TimestampOptions(timestampTokenSumThreshold = -0.1f) }
        assertFailsWith<IllegalArgumentException> { TimestampOptions(maxSegmentChars = -1) }
        assertFailsWith<IllegalArgumentException> {
            TranscriptionOptions(noTimestamps = true, timestamps = TimestampOptions())
        }
        assertEquals(null, TranscriptionOptions.DEFAULT.timestamps)
    }

    @Test
    fun withoutTimestampsTheRawParamsAndResultsAreUnchanged() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge)
        val result = engine.transcribe(FloatArray(16_000))
        val p = bridge.transcribes.items.single().params
        assertFalse(p.tokenTimestamps)
        assertEquals(0.01f, p.timestampTokenThreshold)
        assertEquals(0.01f, p.timestampTokenSumThreshold)
        assertEquals(0, p.maxSegmentChars)
        assertTrue(p.splitOnWord)
        assertTrue(bridge.tokenDataReads.items.isEmpty(), "token data is read only when asked for")
        assertTrue(result.segments.all { it.words.isEmpty() && it.tokens.isEmpty() })
        assertTrue(result.toEvents().filterIsInstance<CommittedSegment>().all { it.words.isEmpty() })
        engine.close()
    }

    @Test
    fun timestampOptionsReachTheBridge() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge)
        val options = TimestampOptions(
            timestampTokenThreshold = 0.2f,
            timestampTokenSumThreshold = 0.3f,
            maxSegmentChars = 42,
            splitOnWord = false,
        )
        engine.transcribe(FloatArray(16_000), options = TranscriptionOptions(timestamps = options))
        val p = bridge.transcribes.items.single().params
        assertTrue(p.tokenTimestamps)
        assertEquals(0.2f, p.timestampTokenThreshold)
        assertEquals(0.3f, p.timestampTokenSumThreshold)
        assertEquals(42, p.maxSegmentChars)
        assertFalse(p.splitOnWord)
        engine.close()
    }

    // ---- transcribe ------------------------------------------------------------------------------------

    @Test
    fun wordsAndTokensComeFromTheSegmentTokenData() = runTest {
        val bridge = FakeWhisperBridge(segments = listOf(Triple(0L, 1_000L, " Hello, world"), Triple(1_000L, 2_000L, " Bye")))
        bridge.segmentTokens = { index ->
            if (index == 0) {
                listOf(
                    FakeToken("<|en|>", 0, 0, special = true),
                    FakeToken(" Hello", 0, 300, probability = 0.5f),
                    FakeToken(",", 300, 350, probability = 1f),
                    FakeToken(" world", 400, 900, probability = 0.8f, dtwStartMs = 420, dtwEndMs = 880),
                    FakeToken("[_TT_50]", 1_000, 1_000, special = true),
                )
            } else {
                listOf(FakeToken(" Bye", -1, -1, probability = 0.25f))
            }
        }
        val engine = openTestEngine(bridge)
        val result = engine.transcribe(
            FloatArray(32_000),
            options = TranscriptionOptions(timestamps = TimestampOptions(tokens = true)),
        )
        assertEquals(listOf(0, 1), bridge.tokenDataReads.items)
        val (first, second) = result.segments
        assertEquals(
            listOf(TranscriptionWord("Hello,", 0, 350, 0.75f), TranscriptionWord("world", 420, 880, 0.8f)),
            first.words,
        )
        assertEquals(listOf(" Hello", ",", " world"), first.tokens.map { it.text }, "special tokens are never included")
        assertEquals(listOf(0L to 300L, 300L to 350L, 420L to 880L), first.tokens.map { it.startMs to it.endMs })
        assertEquals(0.5f, first.tokens[0].probability)
        assertEquals(kotlin.math.ln(0.5f), first.tokens[0].logProbability)
        // A token without times sits at the start of its segment.
        assertEquals(listOf(TranscriptionWord("Bye", 1_000, 1_000, 0.25f)), second.words)
        assertEquals(1_000L to 1_000L, second.tokens.single().let { it.startMs to it.endMs })
        // toEvent() / toEvents() carry the words.
        assertEquals(first.words, first.toEvent().words)
        assertEquals(
            result.segments.map { it.words },
            result.toEvents().filterIsInstance<CommittedSegment>().map { it.words },
        )
        engine.close()
    }

    /** [FakeWhisperBridge] whose segments hold one token each, with the given [pieces] as their bytes. */
    private class PiecesBridge(val fake: FakeWhisperBridge, val pieces: List<ByteArray>) : NativeWhisperBridge by fake {
        private fun text(raw: RawSegmentResult, index: Int) =
            RawSegmentResult(raw.status, raw.startMs, raw.endMs, raw.noSpeechProbability, pieces.getOrElse(index) { ByteArray(0) })

        private fun tokens(raw: RawTokenDataResult, index: Int) =
            RawTokenDataResult(raw.status, raw.ids, raw.flags, raw.times, raw.probs, arrayOf(pieces[index]))

        override fun segment(handle: Long, index: Int) = text(fake.segment(handle, index), index)

        override fun segmentTokenData(handle: Long, index: Int) = tokens(fake.segmentTokenData(handle, index), index)

        override fun stateSegment(state: Long, index: Int) = text(fake.stateSegment(state, index), index)

        /** Announces all segments at once, as whisper.cpp does for the segments it split one into. */
        override fun transcribeWithState(
            handle: Long,
            state: Long,
            samples: FloatArray,
            count: Int,
            params: RawTranscribeParams,
            promptTokens: IntArray,
            promptCount: Int,
            listener: WhisperSegmentListener?,
        ): Int {
            val status = fake.transcribeWithState(handle, state, samples, count, params, promptTokens, promptCount, null)
            return if (status == WhisperStatus.OK && listener != null) listener.onNewSegments(0, pieces.size) else status
        }

        override fun stateSegmentTokenData(state: Long, index: Int) = tokens(fake.stateSegmentTokenData(state, index), index)
    }

    /** " a" + U+1F600 + U+597D + "b", cut inside both characters; the last piece ends in a character never completed. */
    private val pieces = listOf(
        byteArrayOf(0x20, 0x61, 0xF0.toByte(), 0x9F.toByte()),
        byteArrayOf(0x98.toByte(), 0x80.toByte(), 0xE5.toByte()),
        byteArrayOf(0xA5.toByte(), 0xBD.toByte(), 0x62, 0xC3.toByte()),
    )
    private val joined = listOf(" a", "\uD83D\uDE00", "\u597Db\uFFFD")

    @Test
    fun aCharacterCutAtASegmentBoundaryMovesToTheLaterSegment() = runTest {
        val fake = FakeWhisperBridge(segments = List(3) { Triple(it * 1_000L, it * 1_000L + 1_000, "x") })
        val engine = openTestEngine(PiecesBridge(fake, pieces))
        val options = TranscriptionOptions(timestamps = TimestampOptions(tokens = true, maxSegmentChars = 1, splitOnWord = false))
        val result = engine.transcribe(FloatArray(48_000), options = options)
        assertEquals(joined, result.segments.map { it.text })
        assertEquals(joined, result.segments.map { segment -> segment.tokens.joinToString("") { it.text } })
        assertEquals(joined.map { it.trim() }, result.segments.map { it.words.single().text })
        engine.close()
    }

    @Test
    fun aStreamKeepsACharacterCutAtASegmentBoundary() = runTest {
        val fake = FakeWhisperBridge()
        fake.streamSegments = { List(3) { FakeSegment(it * 100L, it * 100L + 100, "x", listOf(it + 1)) } }
        val engine = openTestEngine(PiecesBridge(fake, pieces))
        val speech = FloatArray(16_000) { if (it % 2 == 0) 0.1f else -0.1f }
        val options = StreamingOptions(partialStepMs = 0, transcription = timed)
        val segments = withContext(Dispatchers.Default) {
            engine.transcribeStream(flowOf(speech), options = options).toList().filterIsInstance<CommittedSegment>()
        }
        assertEquals(joined, segments.map { it.text })
        assertEquals(listOf("a", "\uD83D\uDE00"), segments.take(2).map { it.words.single().text })
        engine.close()
    }

    /** [PiecesBridge] whose segments exist and are announced one by one, like whisper.cpp's timestamp-delimited ones. */
    private class OneByOneBridge(val all: PiecesBridge) : NativeWhisperBridge by all {
        private var visible = 0

        override fun segmentCount(handle: Long) = RawIntResult(WhisperStatus.OK, visible)

        override fun stateSegmentCount(state: Long) = RawIntResult(WhisperStatus.OK, visible)

        override fun segment(handle: Long, index: Int): RawSegmentResult {
            check(index < visible) { "segment $index does not exist yet" }
            return all.segment(handle, index)
        }

        override fun stateSegment(state: Long, index: Int): RawSegmentResult {
            check(index < visible) { "segment $index does not exist yet" }
            return all.stateSegment(state, index)
        }

        private fun announce(status: Int, onNewSegments: (Int, Int) -> Int): Int {
            for (i in all.pieces.indices) {
                visible = i + 1
                check(onNewSegments(i, 1) == WhisperStatus.OK)
            }
            return status
        }

        override fun transcribe(handle: Long, samples: FloatArray, count: Int, params: RawTranscribeParams): Int =
            all.transcribe(handle, samples, count, params).also { visible = all.pieces.size }

        override fun transcribeWithCallbacks(
            handle: Long,
            samples: FloatArray,
            count: Int,
            params: RawTranscribeParams,
            listener: WhisperTranscriptionListener,
        ): Int = announce(all.transcribe(handle, samples, count, params), listener::onNewSegments)

        override fun transcribeWithState(
            handle: Long,
            state: Long,
            samples: FloatArray,
            count: Int,
            params: RawTranscribeParams,
            promptTokens: IntArray,
            promptCount: Int,
            listener: WhisperSegmentListener?,
        ): Int = announce(
            all.fake.transcribeWithState(handle, state, samples, count, params, promptTokens, promptCount, null),
            checkNotNull(listener)::onNewSegments,
        )
    }

    @Test
    fun aCharacterCutBetweenSeparatelyAnnouncedSegmentsIsNeitherLostNorRepeated() = runTest {
        val fake = FakeWhisperBridge(segments = List(3) { Triple(it * 1_000L, it * 1_000L + 1_000, "x") })
        fake.streamSegments = { List(3) { FakeSegment(it * 100L, it * 100L + 100, "x", listOf(it + 1)) } }
        val engine = openTestEngine(OneByOneBridge(PiecesBridge(fake, pieces)))
        val options = TranscriptionOptions(timestamps = TimestampOptions(tokens = true))
        val plain = engine.transcribe(FloatArray(48_000), options = options)
        assertEquals(joined, plain.segments.map { it.text })

        val events = ConcurrentLog<TranscriptionEvent>()
        val reported = engine.transcribe(FloatArray(48_000), options = options) { events.add(it) }
        assertEquals(plain.segments, reported.segments)
        assertEquals(plain.segments.map { it.toEvent() }, events.items.filterIsInstance<CommittedSegment>())

        val speech = FloatArray(16_000) { if (it % 2 == 0) 0.1f else -0.1f }
        val streamed = withContext(Dispatchers.Default) {
            engine.transcribeStream(flowOf(speech), options = StreamingOptions(partialStepMs = 0, transcription = timed)).toList()
        }
        assertEquals(joined, streamed.filterIsInstance<CommittedSegment>().map { it.text })
        engine.close()
    }

    @Test
    fun aSegmentLeftBlankByACutCharacterKeepsItsPromptTokens() = runTest {
        val fake = FakeWhisperBridge()
        fake.streamSegments = { List(3) { FakeSegment(it * 100L, it * 100L + 100, "x", listOf(it + 1)) } }
        // " " + U+1F600 cut in two, then a segment that is blank by itself.
        val cut = listOf(
            byteArrayOf(0x20, 0xF0.toByte(), 0x9F.toByte()),
            byteArrayOf(0x98.toByte(), 0x80.toByte()),
            byteArrayOf(0x20),
        )
        val engine = openTestEngine(PiecesBridge(fake, cut))
        val speech = FloatArray(16_000) { if (it % 2 == 0) 0.1f else -0.1f }
        val segments = withContext(Dispatchers.Default) {
            engine.transcribeStream(flowOf(speech, FloatArray(16_000), speech), options = StreamingOptions(partialStepMs = 0)).toList()
                .filterIsInstance<CommittedSegment>()
        }
        assertEquals(listOf("\uD83D\uDE00", "\uD83D\uDE00"), segments.map { it.text })
        assertEquals(listOf(1, 2), fake.stateTranscribes.items[1].prompt)
        engine.close()
    }

    @Test
    fun tokensAreOnlyFilledWhenAskedForAndWordsCanBeTurnedOff() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge)
        val words = engine.transcribe(FloatArray(16_000), options = timed)
        assertTrue(words.segments.all { it.words.isNotEmpty() && it.tokens.isEmpty() })
        val tokens = engine.transcribe(
            FloatArray(16_000),
            options = TranscriptionOptions(timestamps = TimestampOptions(words = false, tokens = true)),
        )
        assertTrue(tokens.segments.all { it.words.isEmpty() && it.tokens.isNotEmpty() })
        val reads = bridge.tokenDataReads.items.size
        val neither = engine.transcribe(
            FloatArray(16_000),
            options = TranscriptionOptions(timestamps = TimestampOptions(words = false, tokens = false)),
        )
        assertEquals(reads, bridge.tokenDataReads.items.size, "nothing to build: no token data read")
        assertTrue(bridge.transcribes.items.last().params.tokenTimestamps)
        assertTrue(neither.segments.all { it.words.isEmpty() && it.tokens.isEmpty() })
        engine.close()
    }

    @Test
    fun aFailedTokenDataReadIsATypedError() = runTest {
        val bridge = object : NativeWhisperBridge by FakeWhisperBridge() {
            override fun segmentTokenData(handle: Long, index: Int) = RawTokenDataResult(WhisperStatus.INVALID_ARGUMENT)
        }
        val engine = openTestEngine(bridge)
        assertFailsWith<InvalidInputException> { engine.transcribe(FloatArray(16_000), options = timed) }
        engine.transcribe(FloatArray(16_000)) // without timestamps nothing is read
        engine.close()
    }

    @Test
    fun textTokensDropSpecialTokensAndPreferDtwTimes() {
        val data = fakeTokenData(
            listOf(
                FakeToken("<|en|>", 0, 0, special = true),
                FakeToken(" Hi", 100, 200, dtwStartMs = 120, dtwEndMs = 180),
                FakeToken(" there", 300, 400, dtwStartMs = 310), // DTW end missing: heuristic times
                FakeToken("[_TT_50]", 1_000, 1_000, special = true),
                FakeToken(" !", -1, -1),
            ),
        )
        val tokens = data.textTokens()
        assertEquals(listOf(" Hi", " there", " !"), tokens.map { it.bytes.decodeToString() })
        assertEquals(listOf(120L to 180L, 300L to 400L, -1L to -1L), tokens.map { it.startMs to it.endMs })
        assertEquals(listOf("Hi", "there!"), WordAssembler.assemble(tokens, 0, 1_000).map { it.text })
    }

    // ---- DTW alignment heads -----------------------------------------------------------------------------

    @Test
    fun alignmentHeadsReachTheBridgeWithFlashAttentionOff() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge, options = WhisperEngineOptions(alignmentHeads = WhisperAlignmentHeads.AUTO))
        val init = bridge.inits.items.single()
        assertEquals(1, init.alignmentHeads)
        assertFalse(init.flashAttention, "DTW needs flash attention off")
        engine.close()

        val plain = FakeWhisperBridge()
        openTestEngine(plain).close()
        assertEquals(0, plain.inits.items.single().alignmentHeads)
        assertTrue(plain.inits.items.single().flashAttention)

        val preset = FakeWhisperBridge()
        openTestEngine(preset, options = WhisperEngineOptions(alignmentHeads = WhisperAlignmentHeads.LARGE_V3_TURBO)).close()
        assertEquals(13, preset.inits.items.single().alignmentHeads)
    }

    @Test
    fun alignmentHeadsMatchTheNativeEnum() {
        assertEquals(
            listOf(
                "NONE", "AUTO", "TINY_EN", "TINY", "BASE_EN", "BASE", "SMALL_EN", "SMALL", "MEDIUM_EN", "MEDIUM",
                "LARGE_V1", "LARGE_V2", "LARGE_V3", "LARGE_V3_TURBO",
            ),
            WhisperAlignmentHeads.entries.map { it.name },
            "the ordinals are kggml_whisper_alignment_heads",
        )
    }

    @Test
    fun explicitFlashAttentionWithDtwIsRejectedBeforeAnythingLoads() = runTest {
        val dtw = WhisperEngineOptions(alignmentHeads = WhisperAlignmentHeads.AUTO)
        // The public factory checks before the native library is touched.
        assertFailsWith<IllegalArgumentException> {
            WhisperEngine("/models/ggml-tiny.bin", BackendConfig(useFlashAttention = true), dtw)
        }
        assertEquals(BackendConfig.CPU, WhisperEngine.checkDtw(BackendConfig.CPU, dtw))
        WhisperEngine.checkDtw(BackendConfig(useFlashAttention = false), dtw)
        WhisperEngine.checkDtw(BackendConfig(useFlashAttention = true), WhisperEngineOptions())

        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge, options = dtw)
        assertFailsWith<IllegalArgumentException> {
            engine.reinitialize(BackendConfig(backend = ComputeBackend.CPU_ONLY, useFlashAttention = true))
        }
        assertEquals(1, bridge.inits.items.size, "nothing was reloaded")
        engine.close()
    }

    @Test
    fun aDeviceProfilesFlashAttentionGivesWayToDtw() = runTest {
        // open() receives the config after DeviceProfiles.apply: a profile's `true` there is not the caller's.
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(
            bridge,
            config = BackendConfig(backend = ComputeBackend.CPU_ONLY, useFlashAttention = true),
            options = WhisperEngineOptions(alignmentHeads = WhisperAlignmentHeads.AUTO),
        )
        assertFalse(bridge.inits.items.single().flashAttention)
        assertEquals(false, engine.backendConfig.useFlashAttention)
        engine.close()
    }

    @Test
    fun aPresetThatDoesNotFitFailsWithoutBackendFallback() = runTest {
        val bridge = FakeWhisperBridge(initStatus = { WhisperStatus.INVALID_ARGUMENT })
        assertFailsWith<InvalidInputException> {
            openTestEngine(
                bridge,
                config = BackendConfig(backend = ComputeBackend.GPU_METAL),
                available = setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_METAL),
                options = WhisperEngineOptions(alignmentHeads = WhisperAlignmentHeads.LARGE_V3),
            )
        }
        assertEquals(1, bridge.inits.items.size, "no other backend is tried")
    }

    // ---- streams ---------------------------------------------------------------------------------------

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

    // See WhisperStreamTest: a turn whose speech starts at frame-aligned ms `s` starts at this stream time.
    private fun turnStartMs(speechStartMs: Int) = ((speechStartMs / 30 + 3) * 480 - 6_240).coerceAtLeast(0) / 16L

    @Test
    fun committedWordsAreInStreamTime() = runTest {
        val bridge = FakeWhisperBridge().apply {
            streamSegments = { call ->
                val tokens = listOf(FakeToken(" x", 100, 200), FakeToken(" y", 300, 400))
                listOf(FakeSegment(0, 900, if (call.isPartial) " partial" else " seg", listOf(1), tokens))
            }
        }
        val engine = openTestEngine(bridge)
        val audio = concat(silence(480), speech(960), silence(990), speech(810), silence(990))
        val options = StreamingOptions(transcription = timed, partialStepMs = 0)
        val events = real { engine.transcribeStream(chunked(audio), options = options).toList() }

        val committed = events.filterIsInstance<CommittedSegment>()
        assertEquals(2, committed.size, "$events")
        val starts = listOf(turnStartMs(480), turnStartMs(480 + 960 + 990))
        committed.zip(starts).forEach { (segment, turnStart) ->
            assertEquals(turnStart, segment.startMs)
            assertEquals(
                listOf(
                    TranscriptionWord("x", turnStart + 100, turnStart + 200, 0.9f),
                    TranscriptionWord(
                        "y",
                        turnStart + 300,
                        turnStart + 400,
                        0.9f,
                    ),
                ),
                segment.words,
            )
        }
        assertTrue(bridge.stateTranscribes.items.all { it.params.tokenTimestamps })
        engine.close()
    }

    @Test
    fun partialsDecodeWithoutTimestamps() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge)
        val audio = Channel<FloatArray>(Channel.UNLIMITED)
        val events = ConcurrentLog<TranscriptionEvent>()
        val options = StreamingOptions(transcription = timed, partialStepMs = 300)
        val job = launch(Dispatchers.Default) {
            engine.transcribeStream(audio.consumeAsFlow(), options = options).collect { events.add(it) }
        }
        audio.send(speech(450))
        awaitCondition { events.items.any { it is PartialHypothesis } }
        audio.send(silence(900))
        audio.close()
        real { job.join() }

        val (partials, commits) = bridge.stateTranscribes.items.partition { it.isPartial }
        assertTrue(partials.isNotEmpty() && partials.none { it.params.tokenTimestamps }, "partials stay timestamp-free")
        assertTrue(commits.isNotEmpty() && commits.all { it.params.tokenTimestamps })
        assertTrue(events.items.filterIsInstance<CommittedSegment>().all { it.words.isNotEmpty() })
        engine.close()
    }

    @Test
    fun segmentAndTokenTimesNeverExceedTheReportedAudioDuration() = runTest {
        // 801 samples are 50.0625 ms: audioDurationMs is 50, but the native layer clamps to the duration rounded up
        // (51 ms), so a segment decoded into the zero padding comes back ending at 51 ms.
        val bridge = FakeWhisperBridge(segments = listOf(Triple(10L, 51L, " Hi"), Triple(51L, 51L, " there")))
        bridge.segmentTokens = { index ->
            if (index == 0) listOf(FakeToken(" Hi", 10, 51)) else listOf(FakeToken(" there", 51, 51))
        }
        val engine = openTestEngine(bridge)
        val result = engine.transcribe(FloatArray(801), options = TranscriptionOptions(timestamps = TimestampOptions(tokens = true)))
        assertEquals(50L, result.audioDurationMs)
        assertEquals(listOf(10L to 50L, 50L to 50L), result.segments.map { it.startMs to it.endMs })
        for (segment in result.segments) {
            (segment.words.map { it.startMs to it.endMs } + segment.tokens.map { it.startMs to it.endMs }).forEach {
                assertTrue(it.first >= segment.startMs && it.second <= segment.endMs, "$it in $segment")
            }
        }
        engine.close()
    }

    @Test
    fun wordsInTheZeroPaddingOfAShortTurnAreDroppedAndTheRestClamped() = runTest {
        val bridge = FakeWhisperBridge().apply {
            streamSegments = {
                val tokens = listOf(FakeToken(" a", 0, 100), FakeToken(" b", 600, 980), FakeToken(" pad", 950, 990))
                listOf(FakeSegment(0, 1_000, " a b pad", listOf(1), tokens))
            }
        }
        val engine = openTestEngine(bridge)
        // 750 ms of audio ending mid-speech: the flushed turn is zero-padded to the 1,000 ms floor.
        val options = StreamingOptions(transcription = timed, partialStepMs = 0)
        val events = real { engine.transcribeStream(chunked(concat(silence(300), speech(450))), options = options).toList() }
        val segment = events.filterIsInstance<CommittedSegment>().single()
        assertEquals(listOf("a", "b"), segment.words.map { it.text }, "a word starting in the padding is dropped")
        segment.words.forEach { assertTrue(it.startMs >= segment.startMs && it.endMs <= segment.endMs, "$it in $segment") }
        assertEquals(segment.endMs, segment.words.last().endMs, "a word running into the padding ends with the segment")
        engine.close()
    }

    @Test
    fun streamsWithoutTimestampsReadNoTokenData() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge)
        val events = real {
            engine.transcribeStream(chunked(concat(speech(900), silence(900))), options = StreamingOptions(partialStepMs = 0)).toList()
        }
        assertTrue(events.filterIsInstance<CommittedSegment>().all { it.words.isEmpty() })
        assertTrue(bridge.tokenDataReads.items.isEmpty())
        engine.close()
    }

    @Test
    fun streamWordsMapsTurnTimeToStreamTime() {
        val words = listOf(
            TranscriptionWord("a", 0, 100, 1f),
            TranscriptionWord("b", 400, 700, 0.5f),
            TranscriptionWord("pad", 500, 900, 0.5f),
        )
        assertEquals(
            listOf(TranscriptionWord("a", 5_100, 5_100, 1f), TranscriptionWord("b", 5_400, 5_450, 0.5f)),
            streamWords(words, turnStartMs = 5_000, turnAudioMs = 500, segmentStartMs = 5_100, segmentEndMs = 5_450),
        )
        assertEquals(emptyList<TranscriptionWord>(), streamWords(emptyList(), 0, 1_000, 0, 1_000))
        assertEquals(TranscriptionEvent.CommittedSegment(0, "x", 0, 1).words, emptyList())
    }
}
