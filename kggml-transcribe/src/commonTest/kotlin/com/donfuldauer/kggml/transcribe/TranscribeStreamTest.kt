package com.donfuldauer.kggml.transcribe

import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.core.SpeechStreamOptions
import com.donfuldauer.kggml.core.SpeechVadConfig
import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.testing.ConcurrentLog
import com.donfuldauer.kggml.testing.NativeHold
import com.donfuldauer.kggml.testing.awaitCondition
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertTrue
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.TimeoutCancellationException
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withTimeout

/** [TranscribeEngine.transcribeStream] over [FakeTranscribeBridge]: committed / partial events, VAD turns, errors. */
class TranscribeStreamTest {
    private fun chunks(audio: FloatArray, size: Int): Flow<FloatArray> = flow {
        var offset = 0
        while (offset < audio.size) {
            val end = minOf(audio.size, offset + size)
            emit(audio.copyOfRange(offset, end))
            offset = end
        }
    }

    private fun committed(events: List<TranscriptionEvent>) = events.filterIsInstance<TranscriptionEvent.CommittedSegment>()

    @Test
    fun committedTextIsAppendOnlyAndTheTentativeWordIsAPartial() = runTest {
        val bridge = FakeTranscribeBridge()
        val engine = openTestEngine(bridge)
        val events = engine.transcribeStream(chunks(FakeTranscribeBridge.tone(3.0), 4_000)).toList()

        val segments = committed(events)
        assertEquals(" w0 w1 w2 w3 w4 w5", segments.joinToString("") { it.text })
        assertEquals(segments.indices.toList(), segments.map { it.index })
        assertEquals(0L, segments.first().startMs)
        segments.zipWithNext { a, b -> assertEquals(a.endMs, b.startMs, "segments are contiguous") }
        assertEquals(3_000L, segments.last().endMs)
        val partials = events.filterIsInstance<TranscriptionEvent.PartialHypothesis>()
        assertEquals(" w0", partials.first().text)
        assertEquals(TranscriptionEvent.Completed(segments.size, 3_000), events.last())

        val begin = bridge.begins.items.single()
        assertEquals(SpeechStreamOptions.DEFAULT_PARTIAL_INTERVAL_MS, begin.minDecodeIntervalMs)
        assertEquals(null, begin.language)
        assertEquals(-1, begin.chunkMs, "no TranscribeEngineOptions.streamChunkMs: the model's default chunk size")
        assertEquals(1, bridge.finalizes.items.size)
        assertTrue(bridge.feeds.items.all { it == 4_000 })
        engine.close()
    }

    @Test
    fun theChosenStreamChunkSizeReachesTheNativeStream() = runTest {
        val bridge = FakeTranscribeBridge(chunkSizesMs = listOf(1_120, 560, 320, 80))
        val engine = openTestEngine(bridge, options = TranscribeEngineOptions(streamChunkMs = 320))
        val events = engine.transcribeStream(chunks(FakeTranscribeBridge.tone(1.0), 4_000)).toList()
        assertTrue(committed(events).isNotEmpty())
        assertEquals(320, bridge.begins.items.single().chunkMs)
        engine.close()
    }

    @Test
    fun smallChunksAreFedInStepsOfAtLeastOneHundredMilliseconds() = runTest {
        val bridge = FakeTranscribeBridge()
        val engine = openTestEngine(bridge)
        val events = engine.transcribeStream(chunks(FakeTranscribeBridge.tone(1.0), 160)).toList()
        assertIs<TranscriptionEvent.Completed>(events.last())
        val feeds = bridge.feeds.items
        assertTrue(feeds.all { it >= 1_600 }, feeds.toString())
        assertEquals(16_000, feeds.sum())
        engine.close()
    }

    @Test
    fun aFlowThatReusesItsBufferIsFedIntact() = runTest {
        val fake = FakeTranscribeBridge()
        val fed = ConcurrentLog<Float>()
        val producing = NativeHold()
        val bridge = object : NativeTranscribeBridge by fake {
            override fun streamFeed(context: Long, samples: FloatArray, offset: Int, count: Int): RawFeedResult {
                samples.copyOfRange(offset, offset + count).distinct().forEach(fed::add)
                // The first decode is slow: the flow emits (and overwrites its buffer) meanwhile.
                producing.hold()
                return fake.streamFeed(context, samples, offset, count)
            }
        }
        val engine = openTestEngine(bridge)
        val audio = flow {
            val buffer = FloatArray(1_600)
            for (value in 1..20) {
                buffer.fill(value / 100f)
                emit(buffer)
            }
            producing.release()
        }
        assertIs<TranscriptionEvent.Completed>(engine.transcribeStream(audio).toList().last())
        assertEquals((1..20).map { it / 100f }, fed.items)
        engine.close()
    }

    @Test
    fun noPartialsWhenTheIntervalIsZero() = runTest {
        val bridge = FakeTranscribeBridge()
        val engine = openTestEngine(bridge)
        val events = engine.transcribeStream(
            chunks(FakeTranscribeBridge.tone(2.0), 4_000),
            options = SpeechStreamOptions(partialIntervalMs = 0),
        ).toList()
        assertTrue(events.none { it is TranscriptionEvent.PartialHypothesis })
        assertEquals(" w0 w1 w2 w3", committed(events).joinToString("") { it.text })
        assertEquals(-1, bridge.begins.items.single().minDecodeIntervalMs)
        engine.close()
    }

    @Test
    fun aPartialLastStepIsCommittedByFinalize() = runTest {
        val engine = openTestEngine(FakeTranscribeBridge())
        val events = engine.transcribeStream(chunks(FakeTranscribeBridge.tone(1.25), 4_000)).toList()
        // " w0" commits during the stream; finalize commits the tentative " w1" plus " w2" of the last 250 ms.
        assertEquals(listOf(" w0", " w1 w2"), committed(events).map { it.text })
        assertEquals(TranscriptionEvent.Completed(2, 1_250), events.last())
        engine.close()
    }

    @Test
    fun otherRatesAreResampledThroughOneStreamingResampler() = runTest {
        val bridge = FakeTranscribeBridge()
        val engine = openTestEngine(bridge)
        val audio = FakeTranscribeBridge.tone(2.0, rate = 44_100, channels = 2)
        val events = engine.transcribeStream(chunks(audio, 4_410 * 2), 44_100, 2).toList()
        assertEquals(TranscriptionEvent.Completed(4, 2_000), events.last())
        assertEquals(32_000, bridge.feeds.items.sum())
        awaitCondition { bridge.liveResamplers.isEmpty() }
        engine.close()
    }

    @Test
    fun eachVadTurnIsItsOwnNativeStream() = runTest {
        val bridge = FakeTranscribeBridge()
        val engine = openTestEngine(bridge)
        val audio = FakeTranscribeBridge.tone(1.0) + FakeTranscribeBridge.silence(1.0) +
            FakeTranscribeBridge.tone(1.0) + FakeTranscribeBridge.silence(1.0)
        val events = engine.transcribeStream(
            chunks(audio, 1_600),
            options = SpeechStreamOptions(vad = SpeechVadConfig()),
        ).toList()
        assertEquals(2, bridge.begins.items.size)
        assertEquals(2, bridge.finalizes.items.size)
        val segments = committed(events)
        assertTrue(segments.isNotEmpty())
        assertEquals(segments.indices.toList(), segments.map { it.index })
        val secondTurn = segments.filter { it.startMs >= 1_500 }
        assertTrue(secondTurn.isNotEmpty(), segments.toString())
        assertTrue(segments.all { it.endMs <= 4_000 && it.startMs <= it.endMs })
        assertEquals(TranscriptionEvent.Completed(segments.size, 4_000), events.last())
        engine.close()
    }

    @Test
    fun aStreamWithoutVadContinuesInANewNativeStreamAfterOneDecode() = runTest {
        val bridge = FakeTranscribeBridge()
        val engine = openTestEngine(bridge)
        val events = engine.transcribeStream(chunks(FakeTranscribeBridge.tone(83.0), 16_000)).toList()
        assertEquals(2, bridge.begins.items.size)
        assertEquals(2, bridge.finalizes.items.size)
        val fed = bridge.feeds.items.runningReduce(Int::plus)
        assertContains(fed, 1_310_720) // the first native stream ends after exactly 81.92 s
        assertEquals(83 * 16_000, fed.last())
        val segments = committed(events)
        assertEquals(segments.indices.toList(), segments.map { it.index })
        assertTrue(segments.any { it.startMs >= 81_920 }, segments.toString())
        assertEquals(TranscriptionEvent.Completed(segments.size, 83_000), events.last())
        engine.close()
    }

    @Test
    fun aVadTurnLongerThanOneDecodeIsSplit() = runTest {
        val bridge = FakeTranscribeBridge()
        val engine = openTestEngine(bridge)
        engine.transcribeStream(
            chunks(FakeTranscribeBridge.tone(83.0), 16_000),
            options = SpeechStreamOptions(vad = SpeechVadConfig(maxTurnMs = 300_000)),
        ).toList()
        assertEquals(2, bridge.begins.items.size)
        assertEquals(2, bridge.finalizes.items.size)
        engine.close()
    }

    @Test
    fun aStreamOfAnotherFamilyIsNotCutAtTheMoonshineDecodeLimit() = runTest {
        for (vad in listOf(null, SpeechVadConfig(maxTurnMs = 200_000))) {
            val bridge = FakeTranscribeBridge(family = "parakeet")
            val engine = openTestEngine(bridge)
            val events = engine.transcribeStream(
                chunks(FakeTranscribeBridge.tone(83.0), 16_000),
                options = SpeechStreamOptions(vad = vad),
            ).toList()
            assertEquals(1, bridge.begins.items.size, "vad=$vad")
            assertEquals(1, bridge.finalizes.items.size, "vad=$vad")
            assertEquals(83 * 16_000, bridge.feeds.items.sum(), "vad=$vad")
            assertEquals(TranscriptionEvent.Completed(committed(events).size, 83_000), events.last(), "vad=$vad")
            engine.close()
        }
    }

    @Test
    fun aTurnOfAnotherFamilyThatDoesNotStreamIsNotCutAtTheMoonshineDecodeLimit() = runTest {
        val bridge = FakeTranscribeBridge(streaming = false, family = "parakeet")
        val engine = openTestEngine(bridge)
        val events = engine.transcribeStream(
            chunks(FakeTranscribeBridge.tone(83.0), 16_000),
            options = SpeechStreamOptions(vad = SpeechVadConfig(maxTurnMs = 200_000)),
        ).toList()
        assertEquals(1, bridge.runs.items.size)
        assertEquals(1, committed(events).size)
        engine.close()
    }

    @Test
    fun silenceAloneNeverReachesNativeCodeWithVad() = runTest {
        val bridge = FakeTranscribeBridge()
        val engine = openTestEngine(bridge)
        val events = engine.transcribeStream(
            chunks(FakeTranscribeBridge.silence(2.0), 1_600),
            options = SpeechStreamOptions(vad = SpeechVadConfig()),
        ).toList()
        assertEquals(listOf<TranscriptionEvent>(TranscriptionEvent.Completed(0, 2_000)), events)
        assertTrue(bridge.begins.items.isEmpty())
        engine.close()
    }

    @Test
    fun aModelThatDoesNotStreamIsTranscribedTurnByTurn() = runTest {
        val bridge = FakeTranscribeBridge(streaming = false, runText = { " turn of $it" })
        val engine = openTestEngine(bridge)
        val audio = FakeTranscribeBridge.silence(0.5) + FakeTranscribeBridge.tone(1.0) + FakeTranscribeBridge.silence(1.0) +
            FakeTranscribeBridge.tone(0.5)
        val events = engine.transcribeStream(chunks(audio, 1_600)).toList()
        val segments = committed(events)
        assertEquals(2, bridge.runs.items.size)
        assertEquals(2, segments.size)
        assertContains(segments[0].text, "turn of")
        assertTrue(segments[0].startMs in 100L..500L, segments[0].toString())
        assertTrue(segments[1].startMs > segments[0].endMs)
        assertTrue(bridge.begins.items.isEmpty())
        assertEquals(TranscriptionEvent.Completed(2, 3_000), events.last())
        engine.close()
    }

    @Test
    fun aFewSamplesLeftAfterASplitTurnDoNotFailAModelThatDoesNotStream() = runTest {
        val bridge = FakeTranscribeBridge(streaming = false, minRunSamples = 160)
        val engine = openTestEngine(bridge)
        // The first turn is split after 33 frames of 30 ms; five samples of speech are left when the audio ends.
        val split = 33 * 480
        val events = engine.transcribeStream(
            chunks(FakeTranscribeBridge.tone(1.0).copyOf(split + 5), split + 5),
            options = SpeechStreamOptions(vad = SpeechVadConfig(maxTurnMs = 1_000)),
        ).toList()
        assertEquals(TranscriptionEvent.Completed(2, 990), events.last(), events.toString())
        assertEquals(2, bridge.runs.items.size)
        assertEquals(990L, committed(events).last().endMs, "the padding is not part of the segment")
        engine.close()
    }

    @Test
    fun nonFiniteSamplesAreAnInputErrorWithTheVadToo() = runTest {
        val bridge = FakeTranscribeBridge()
        val engine = openTestEngine(bridge)
        for (vad in listOf(SpeechVadConfig(), null)) {
            // A model that does not stream always uses the gate; this one streams, so null means no gate.
            val events = engine.transcribeStream(
                flow { emit(FloatArray(4_000) { Float.NaN }) },
                options = SpeechStreamOptions(vad = vad),
            ).toList()
            assertIs<InvalidInputException>(assertIs<TranscriptionEvent.Error>(events.last()).exception, "vad=$vad")
        }
        val gated = openTestEngine(FakeTranscribeBridge(streaming = false))
        val events = gated.transcribeStream(flow { emit(FloatArray(4_000) { Float.NaN }) }).toList()
        assertIs<InvalidInputException>(assertIs<TranscriptionEvent.Error>(events.last()).exception)
        gated.close()
        engine.close()
    }

    @Test
    fun aRejectedFeedStillResetsTheNativeStream() = runTest {
        val bridge = FakeTranscribeBridge()
        val engine = openTestEngine(bridge)
        val events = engine.transcribeStream(
            flow {
                emit(FakeTranscribeBridge.tone(0.5))
                emit(FloatArray(1_600) { Float.NaN })
            },
        ).toList()
        assertIs<InvalidInputException>(assertIs<TranscriptionEvent.Error>(events.last()).exception)
        assertEquals(1, bridge.begins.items.size)
        assertTrue(bridge.resets.items.isNotEmpty(), "the stream the rejected feed left active is reset")
        assertTrue(!bridge.streamActive(engine.context))
        engine.close()
    }

    @Test
    fun malformedChunksEndTheStreamWithAnError() = runTest {
        val bridge = FakeTranscribeBridge()
        val engine = openTestEngine(bridge)
        val odd = engine.transcribeStream(flow { emit(FloatArray(3)) }, channels = 2).toList()
        assertIs<InvalidInputException>(assertIs<TranscriptionEvent.Error>(odd.single()).exception)

        val nan = engine.transcribeStream(flow { emit(FloatArray(4_000) { Float.NaN }) }).toList()
        assertIs<InvalidInputException>(assertIs<TranscriptionEvent.Error>(nan.last()).exception)

        // The engine stays usable and no stream is left active.
        assertTrue(committed(engine.transcribeStream(chunks(FakeTranscribeBridge.tone(1.0), 4_000)).toList()).isNotEmpty())
        assertTrue(bridge.live.none { bridge.streamActive(it) })
        engine.close()
    }

    @Test
    fun anInferenceExceptionFromTheAudioFlowIsATerminalError() = runTest {
        val engine = openTestEngine(FakeTranscribeBridge())
        val events = engine.transcribeStream(
            flow {
                emit(FakeTranscribeBridge.tone(0.5))
                throw ModelLoadException("microphone gone")
            },
        ).toList()
        assertEquals("microphone gone", assertIs<TranscriptionEvent.Error>(events.last()).exception.message)
        engine.close()
    }

    @Test
    fun otherExceptionsFromTheAudioFlowPropagate() = runTest {
        val engine = openTestEngine(FakeTranscribeBridge())
        assertFailsWith<IllegalArgumentException> {
            engine.transcribeStream(flow<FloatArray> { throw IllegalArgumentException("boom") }).toList()
        }
        engine.close()
    }

    @Test
    fun aCancellationRaisedByTheAudioFlowReachesTheCollector() = runTest {
        val engine = openTestEngine(FakeTranscribeBridge())
        val cancelled = assertFailsWith<CancellationException> {
            engine.transcribeStream(
                flow {
                    emit(FakeTranscribeBridge.tone(0.5))
                    throw CancellationException("microphone channel cancelled")
                },
            ).toList()
        }
        assertEquals("microphone channel cancelled", cancelled.message)
        assertFailsWith<TimeoutCancellationException> {
            engine.transcribeStream(
                flow {
                    emit(FakeTranscribeBridge.tone(0.5))
                    withTimeout(1) { awaitCancellation() }
                },
            ).toList()
        }
        // The engine was never closed and stays usable.
        assertTrue(committed(engine.transcribeStream(chunks(FakeTranscribeBridge.tone(1.0), 4_000)).toList()).isNotEmpty())
        engine.close()
    }

    @Test
    fun nativeFailuresEndTheStreamWithATypedError() = runTest {
        val bridge = FakeTranscribeBridge(inferenceStatus = TranscribeStatus.OUT_OF_MEMORY)
        val engine = openTestEngine(bridge)
        val events = engine.transcribeStream(chunks(FakeTranscribeBridge.tone(1.0), 4_000)).toList()
        assertIs<com.donfuldauer.kggml.core.OutOfMemoryException>(
            assertIs<TranscriptionEvent.Error>(events.single()).exception,
        )
        engine.close()
    }

    @Test
    fun closingWhileTheStreamWaitsForAudioEndsItWithAnError() = runTest {
        val bridge = FakeTranscribeBridge()
        val engine = openTestEngine(bridge)
        val events = async(Dispatchers.Default) {
            engine.transcribeStream(
                flow {
                    emit(FakeTranscribeBridge.tone(1.0))
                    awaitCancellation()
                },
                sampleRate = 48_000,
            ).toList()
        }
        awaitCondition { bridge.feeds.items.isNotEmpty() }
        engine.close()
        val error = assertIs<TranscriptionEvent.Error>(events.await().last())
        assertIs<InferenceCancelledException>(error.exception)
        assertContains(error.exception.message.orEmpty(), "closed")
        awaitCondition { bridge.live.isEmpty() && bridge.liveResamplers.isEmpty() }
        assertEquals(1, bridge.resets.items.size, "the unfinished native stream is abandoned")
    }

    @Test
    fun emptyChunksAreSkipped() = runTest {
        val bridge = FakeTranscribeBridge()
        val engine = openTestEngine(bridge)
        val audio = FakeTranscribeBridge.tone(1.0)
        val events = engine.transcribeStream(
            flow {
                emit(FloatArray(0))
                emit(audio)
                emit(FloatArray(0))
            },
        ).toList()
        assertEquals(TranscriptionEvent.Completed(committed(events).size, 1_000), events.last())
        engine.close()
    }

    @Test
    fun aBlankTurnOfAModelThatDoesNotStreamCommitsNothing() = runTest {
        val bridge = FakeTranscribeBridge(streaming = false, runText = { " " })
        val engine = openTestEngine(bridge)
        val audio = FakeTranscribeBridge.tone(1.0) + FakeTranscribeBridge.silence(1.0)
        val events = engine.transcribeStream(
            chunks(audio, 1_600),
            options = SpeechStreamOptions(vad = SpeechVadConfig()),
        ).toList()
        assertTrue(bridge.runs.items.isNotEmpty())
        assertTrue(committed(events).isEmpty(), events.toString())
        assertEquals(TranscriptionEvent.Completed(0, 2_000), events.last())
        engine.close()
    }
}
