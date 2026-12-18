package com.donfuldauer.kggml.core

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest

/** The engine-neutral speech-to-text types of #402: defaults and validation. */
class SpeechToTextTest {

    @Test
    fun speechOptionsDefaultLetsTheEngineDecide() {
        assertNull(SpeechOptions.DEFAULT.language)
        assertEquals("de", SpeechOptions("de").language)
        assertFailsWith<IllegalArgumentException> { SpeechOptions(" ") }
        assertFailsWith<IllegalArgumentException> { SpeechOptions("en\u0000") }
    }

    @Test
    fun streamOptionsValidatePartialInterval() {
        assertEquals(SpeechStreamOptions.DEFAULT_PARTIAL_INTERVAL_MS, SpeechStreamOptions.DEFAULT.partialIntervalMs)
        assertNull(SpeechStreamOptions.DEFAULT.vad)
        assertEquals(SpeechOptions.DEFAULT, SpeechStreamOptions.DEFAULT.transcription)
        for (ms in listOf(0, SpeechStreamOptions.MIN_PARTIAL_INTERVAL_MS, SpeechStreamOptions.MAX_PARTIAL_INTERVAL_MS)) {
            assertEquals(ms, SpeechStreamOptions(partialIntervalMs = ms).partialIntervalMs)
        }
        for (ms in listOf(-1, 1, SpeechStreamOptions.MIN_PARTIAL_INTERVAL_MS - 1, SpeechStreamOptions.MAX_PARTIAL_INTERVAL_MS + 1)) {
            assertFailsWith<IllegalArgumentException>("$ms") { SpeechStreamOptions(partialIntervalMs = ms) }
        }
    }

    @Test
    fun vadConfigDefaultsAreValid() {
        val vad = SpeechVadConfig()
        assertEquals(30, vad.frameMs)
        assertEquals(30_000, vad.maxTurnMs)
        assertEquals(vad, SpeechStreamOptions(vad = vad).vad)
    }

    @Test
    fun vadConfigRejectsOutOfRangeValues() {
        val invalid = listOf<() -> SpeechVadConfig>(
            { SpeechVadConfig(frameMs = SpeechVadConfig.MIN_FRAME_MS - 1) },
            { SpeechVadConfig(frameMs = SpeechVadConfig.MAX_FRAME_MS + 1) },
            { SpeechVadConfig(speechThreshold = 0f) },
            { SpeechVadConfig(speechThreshold = Float.NaN) },
            { SpeechVadConfig(speechThreshold = Float.POSITIVE_INFINITY) },
            { SpeechVadConfig(minSpeechMs = -1) },
            { SpeechVadConfig(minSpeechMs = SpeechVadConfig.MAX_ONSET_MS + 1) },
            { SpeechVadConfig(trailingSilenceMs = -1) },
            { SpeechVadConfig(trailingSilenceMs = SpeechVadConfig.MAX_TRAILING_SILENCE_MS + 1) },
            { SpeechVadConfig(preRollMs = -1) },
            { SpeechVadConfig(preRollMs = SpeechVadConfig.MAX_ONSET_MS + 1) },
            { SpeechVadConfig(maxTurnMs = SpeechVadConfig.MIN_TURN_MS - 1) },
            { SpeechVadConfig(maxTurnMs = SpeechVadConfig.MAX_TURN_MS + 1) },
        )
        invalid.forEachIndexed { i, make -> assertFailsWith<IllegalArgumentException>("case $i") { make() } }
    }

    @Test
    fun vadConfigOnsetMustFitInATurn() {
        // 300 ms pre-roll + 90 ms onset (3 frames of 30 ms) + one 30 ms frame = 420 ms: fits 1 s turns.
        assertEquals(1_000, SpeechVadConfig(maxTurnMs = 1_000).maxTurnMs)
        // 900 ms pre-roll + 90 + 30 = 1,020 ms: does not.
        val e = assertFailsWith<IllegalArgumentException> { SpeechVadConfig(preRollMs = 900, maxTurnMs = 1_000) }
        assertTrue(e.message!!.contains("maxTurnMs"), e.message)
        // A zero onset still buffers one frame: 970 + 30 + 30 > 1,000.
        assertFailsWith<IllegalArgumentException> { SpeechVadConfig(minSpeechMs = 0, preRollMs = 970, maxTurnMs = 1_000) }
        assertEquals(940, SpeechVadConfig(minSpeechMs = 0, preRollMs = 940, maxTurnMs = 1_000).preRollMs)
    }

    @Test
    fun segmentsAndResultsValidateTheirTimes() {
        assertEquals(TranscriptionSegment(" hi", 0, 0), TranscriptionSegment(" hi", 0, 0))
        assertFailsWith<IllegalArgumentException> { TranscriptionSegment("x", -1, 0) }
        assertFailsWith<IllegalArgumentException> { TranscriptionSegment("x", 10, 9) }
        val result = SpeechResult("hi", listOf(TranscriptionSegment(" hi", 0, 500)), "en", 1_000)
        assertEquals("en", result.language)
        assertFailsWith<IllegalArgumentException> { SpeechResult("", emptyList(), null, -1) }
    }

    @Test
    fun interfaceDefaultsApplyToImplementations() = runTest {
        val engine = RecordingSpeechEngine()
        engine.transcribe(FloatArray(4))
        val _ = engine.transcribeStream(flowOf(FloatArray(4))).toList()
        assertEquals(
            listOf<Any>(
                SpeechToTextEngine.SAMPLE_RATE,
                1,
                SpeechOptions.DEFAULT,
                SpeechToTextEngine.SAMPLE_RATE,
                1,
                SpeechStreamOptions.DEFAULT,
            ),
            engine.calls,
        )
        assertEquals(16_000, SpeechToTextEngine.SAMPLE_RATE)
    }

    /** Records the arguments its calls receive, to check the interface's default arguments. */
    private class RecordingSpeechEngine : SpeechToTextEngine {
        val calls = mutableListOf<Any>()
        override val backendConfig: BackendConfig = BackendConfig.CPU
        override val activeBackend: ComputeBackend = ComputeBackend.CPU_ONLY
        override val isClosed: Boolean = false
        override val supportedLanguages: List<String> = listOf("en")
        override val isMultilingual: Boolean = false
        override val isTranscribing: Boolean = false

        override suspend fun transcribe(samples: FloatArray, sampleRate: Int, channels: Int, options: SpeechOptions): SpeechResult {
            calls.addAll(listOf(sampleRate, channels, options))
            return SpeechResult("", emptyList(), "en", 0)
        }

        override fun transcribeStream(
            audioFlow: Flow<FloatArray>,
            sampleRate: Int,
            channels: Int,
            options: SpeechStreamOptions,
        ): Flow<TranscriptionEvent> {
            calls.addAll(listOf(sampleRate, channels, options))
            return flowOf(TranscriptionEvent.Completed(0, 0))
        }

        override fun abortActiveTranscription(): Boolean = false

        override fun close() = Unit

        override suspend fun closeAndAwait() = Unit
    }
}
