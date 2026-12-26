package com.donfuldauer.kggml.benchmarks

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import kotlin.math.sqrt
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.test.runTest
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.jsonObject

class MetricSummaryTest {
    @Test
    fun oddSampleCountTakesTheMiddleSample() {
        val summary = MetricSummary.of(listOf(3.0, 1.0, 2.0))
        assertEquals(2.0, summary.median)
        assertEquals(1.0, summary.min)
        assertEquals(3.0, summary.max)
        assertEquals(listOf(3.0, 1.0, 2.0), summary.samples, "samples stay in measurement order")
    }

    @Test
    fun evenSampleCountAveragesTheTwoMiddleSamples() {
        assertEquals(2.5, MetricSummary.of(listOf(4.0, 1.0, 3.0, 2.0)).median)
    }

    @Test
    fun coefficientOfVariationIsPopulationStddevOverMean() {
        // mean 5, population variance ((2-5)^2 + (4-5)^2*3 + 0*... ) of the classic 2,4,4,4,5,5,7,9 set = 4, stddev 2.
        val summary = MetricSummary.of(listOf(2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0))
        assertEquals(2.0 / 5.0, summary.cv, 1e-12)
        assertEquals(0.0, MetricSummary.of(listOf(7.0, 7.0)).cv)
        assertEquals(0.0, MetricSummary.of(listOf(0.0, 0.0)).cv, "a zero mean has no defined cv: reported as 0")
        assertEquals(sqrt(0.25) / 1.5, MetricSummary.of(listOf(1.0, 2.0)).cv, 1e-12)
    }

    @Test
    fun noSamplesIsRejected() {
        assertFailsWith<IllegalArgumentException> { MetricSummary.of(emptyList()) }
    }

    @Test
    fun summarizeDropsNonFiniteSamplesAndEmptyMetrics() {
        val summaries = BenchmarkRunner.summarize(
            mapOf(
                "mixed" to listOf(1.0, Double.POSITIVE_INFINITY, 3.0, Double.NaN),
                "allNonFinite" to listOf(Double.NaN, Double.NEGATIVE_INFINITY),
                "empty" to emptyList(),
            ),
        )
        assertEquals(setOf("mixed"), summaries.keys)
        assertEquals(listOf(1.0, 3.0), summaries.getValue("mixed").samples)
    }
}

class WavReaderTest {
    @Test
    fun readsMono16kPcm() {
        val audio = WavReader.read(wav(shortArrayOf(0, 16_384, -32_768, 32_767)))
        assertEquals(16_000, audio.sampleRate)
        assertEquals(listOf(0f, 0.5f, -1f, 32_767f / 32_768f), audio.samples.toList())
        assertEquals(4 * 1000.0 / 16_000, audio.durationMs)
    }

    @Test
    fun skipsUnknownChunksAndReadsAShortDataChunk() {
        val bytes = wav(shortArrayOf(1, 2, 3), extraChunk = true, dataSizeOverride = 1_000)
        assertEquals(3, WavReader.read(bytes).samples.size)
    }

    @Test
    fun rejectsOtherFormats() {
        assertMessage("RIFF/WAVE") { WavReader.read(ByteArray(44)) }
        assertMessage("mono") { WavReader.read(wav(shortArrayOf(0, 0), channels = 2)) }
        assertMessage("16000 Hz") { WavReader.read(wav(shortArrayOf(0), sampleRate = 44_100)) }
        assertMessage("16-bit PCM") { WavReader.read(wav(shortArrayOf(0), bitsPerSample = 8)) }
        assertMessage("16-bit PCM") { WavReader.read(wav(shortArrayOf(0), format = 3)) }
        assertMessage("no data chunk") { WavReader.read(wav(shortArrayOf(0)).copyOfRange(0, 36)) }
    }

    @Test
    fun rejectsADataChunkWithoutSamples() {
        assertMessage("no samples") { WavReader.read(wav(shortArrayOf())) }
        // A size claiming samples the file does not hold, and a lone byte (half a sample): still no samples.
        assertMessage("no samples") { WavReader.read(wav(shortArrayOf(), dataSizeOverride = 1_000)) }
        assertMessage("no samples") { WavReader.read(wav(shortArrayOf()) + 0) }
    }

    @Test
    fun anEmptyWavFailsTheScenarioWithAReportTheJsonEncoderCanWrite() = runTest {
        val empty = wav(shortArrayOf())
        val options = BenchmarkOptions.from(
            mapOf("scenario" to "w", "engine" to "whisper", "model" to "/models/tiny.bin", "audio" to "/audio/empty.wav"),
        )
        val runner = BenchmarkRunner(options, readFile = { empty })
        val report = runner.run(BenchmarkScenario.WhisperTranscribe("w", "/models/tiny.bin", "/audio/empty.wav"))
        assertEquals(ScenarioStatus.FAILED, report.scenario.status)
        assertTrue("no samples" in report.scenario.error.orEmpty(), "error: ${report.scenario.error}")
        assertTrue(report.scenario.metrics.isEmpty())
        val _ = BenchmarkJson.encodeToString(BenchmarkReport.serializer(), report)
    }

    private fun assertMessage(expected: String, block: () -> Unit) {
        val e = assertFailsWith<IllegalArgumentException> { block() }
        assertTrue(expected in e.message.orEmpty(), "'${e.message}' should mention '$expected'")
    }

    private fun wav(
        samples: ShortArray,
        channels: Int = 1,
        sampleRate: Int = 16_000,
        bitsPerSample: Int = 16,
        format: Int = 1,
        extraChunk: Boolean = false,
        dataSizeOverride: Int? = null,
    ): ByteArray {
        val out = mutableListOf<Byte>()
        fun tag(s: String) = s.encodeToByteArray().forEach { out += it }
        fun u16(v: Int) {
            out += (v and 0xFF).toByte()
            out += (v shr 8 and 0xFF).toByte()
        }
        fun u32(v: Int) {
            u16(v and 0xFFFF)
            u16(v ushr 16)
        }
        tag("RIFF")
        u32(0)
        tag("WAVE")
        if (extraChunk) {
            tag("LIST")
            u32(3)
            tag("abc")
            out += 0 // pad byte of an odd-sized chunk
        }
        tag("fmt ")
        u32(16)
        u16(format)
        u16(channels)
        u32(sampleRate)
        u32(sampleRate * channels * bitsPerSample / 8)
        u16(channels * bitsPerSample / 8)
        u16(bitsPerSample)
        tag("data")
        u32(dataSizeOverride ?: (samples.size * 2))
        samples.forEach { u16(it.toInt() and 0xFFFF) }
        return out.toByteArray()
    }
}

class PromptBuilderTest {
    /** One token per word (a space-separated piece), so cuts land on word boundaries. */
    private val wordTokenizer: suspend (String) -> IntArray = { text ->
        text.split(' ').filter(String::isNotEmpty).map { it.hashCode() }.toIntArray()
    }

    @Test
    fun trimsToExactlyTheTargetTokenCountAndAppendsTheInstruction() = runTest {
        var vocabulary = mapOf<Int, String>()
        val tokenize: suspend (String) -> IntArray = { text ->
            val words = text.split(' ').filter(String::isNotEmpty)
            vocabulary = vocabulary + words.associateBy { it.hashCode() }
            words.map { it.hashCode() }.toIntArray()
        }
        val detokenize: suspend (IntArray) -> String = { tokens -> tokens.joinToString(" ") { vocabulary.getValue(it) } }

        val prompt = PromptBuilder.build(tokenize, detokenize)

        assertTrue(prompt.endsWith("\n\n" + PromptBuilder.INSTRUCTION))
        val body = prompt.removeSuffix("\n\n" + PromptBuilder.INSTRUCTION)
        assertEquals(PromptBuilder.BODY_TOKENS, wordTokenizer(body).size)
        assertTrue(body.startsWith("Four score and seven years ago"))
    }

    @Test
    fun correctsACutThatRetokenizesDifferently() = runTest {
        // Character tokenizer whose detokenizer loses the last character of a cut of 100 or more tokens: the first cut
        // (100) re-tokenizes one short, so the builder has to move the cut point to 101.
        val tokenize: suspend (String) -> IntArray = { text -> IntArray(text.length) { text[it].code } }
        var calls = 0
        val detokenize: suspend (IntArray) -> String = { tokens ->
            calls++
            val text = tokens.joinToString("") { it.toChar().toString() }
            if (tokens.size >= 100) text.dropLast(1) else text
        }
        val body = PromptBuilder.trim(tokenize, detokenize, targetTokens = 100)
        assertEquals(100, body.length)
        assertEquals(2, calls)
    }

    @Test
    fun failsWhenNoCutMatches() = runTest {
        // Every text tokenizes to an even count: an odd target can never be met.
        val tokenize: suspend (String) -> IntArray = { text -> IntArray((text.length / 2) * 2) }
        val detokenize: suspend (IntArray) -> String = { tokens -> "x".repeat(tokens.size) }
        assertFailsWith<IllegalStateException> { PromptBuilder.trim(tokenize, detokenize, targetTokens = 101) }
    }
}

class BenchmarkOptionsTest {
    @Test
    fun parsesTheCommandLineWithDefaults() {
        val options = BenchmarkOptions.from(
            BenchmarkOptions.parseCommandLine(
                arrayOf("--scenario", "llama-qwen05-q4km", "--engine", "llama", "--model", "m.gguf", "--out", "r.json"),
            ),
        )
        assertEquals("llama-qwen05-q4km", options.scenarioId)
        assertEquals(BenchmarkEngine.LLAMA, options.engine)
        assertEquals(ComputeBackend.CPU_ONLY, options.backend)
        assertEquals(0, options.threads)
        assertEquals(5, options.repetitions)
        assertEquals(1, options.warmup)
        assertEquals(3, options.loadRepetitions)
        assertEquals("r.json", options.out)
        assertEquals(BackendConfig.AUTO_THREADS, options.backendConfig.cpuThreads)
        assertEquals(0, options.backendConfig.gpuLayers)
        assertEquals(BenchmarkScenario.LlamaGenerate("llama-qwen05-q4km", "m.gguf"), BenchmarkScenario.from(options))
    }

    @Test
    @OptIn(ExperimentalKggmlApi::class) // GPU_VULKAN
    fun explicitValuesAndResolvedPaths() {
        val options = BenchmarkOptions.from(
            mapOf(
                "scenario" to "whisper-tiny-en-q8",
                "engine" to "whisper",
                "model" to "tiny.bin",
                "audio" to "jfk.wav",
                "backend" to "GPU_VULKAN",
                "threads" to "4",
                "repetitions" to "2",
                "warmup" to "0",
                "load-repetitions" to "1",
            ),
        )
        assertEquals(ComputeBackend.GPU_VULKAN, options.backend)
        assertEquals(4, options.backendConfig.cpuThreads)
        assertEquals(BackendConfig.ALL_GPU_LAYERS, options.backendConfig.gpuLayers)
        assertEquals(
            BenchmarkScenario.WhisperTranscribe("whisper-tiny-en-q8", "/d/tiny.bin", "/d/jfk.wav"),
            BenchmarkScenario.from(options) { "/d/$it" },
        )
        assertEquals(
            BenchmarkScenario.Noop("noop"),
            BenchmarkScenario.from(
                BenchmarkOptions.from(
                    mapOf(
                        "scenario" to "noop",
                        "engine" to "noop",
                    ),
                ),
            ),
        )
    }

    @Test
    fun whisperWorkloads() {
        fun scenario(workload: String?) = BenchmarkScenario.from(
            BenchmarkOptions.from(
                buildMap {
                    put("scenario", "s")
                    put("engine", "whisper")
                    put("model", "tiny.bin")
                    put("audio", "jfk.wav")
                    workload?.let { put("workload", it) }
                },
            ),
        )
        assertEquals(BenchmarkScenario.WhisperTranscribe("s", "tiny.bin", "jfk.wav"), scenario(null))
        assertEquals(BenchmarkScenario.WhisperTranscribe("s", "tiny.bin", "jfk.wav"), scenario("transcribe"))
        assertEquals(BenchmarkScenario.WhisperStream("s", "tiny.bin", "jfk.wav", fitAudio = false), scenario("stream"))
        assertEquals(
            BenchmarkScenario.WhisperStream("s", "tiny.bin", "jfk.wav", fitAudio = true),
            scenario("stream-fit-audio"),
        )
        assertEquals(
            mapOf("workload" to "stream"),
            BenchmarkOptions.parseCommandLine(arrayOf("--workload", "stream")),
        )
    }

    @Test
    fun transcribeWorkloads() {
        fun scenario(workload: String?) = BenchmarkScenario.from(
            BenchmarkOptions.from(
                buildMap {
                    put("scenario", "s")
                    put("engine", "transcribe")
                    put("model", "moonshine.gguf")
                    put("audio", "jfk.wav")
                    workload?.let { put("workload", it) }
                },
            ),
        ) { "/d/$it" }
        assertEquals(BenchmarkScenario.TranscribeRun("s", "/d/moonshine.gguf", "/d/jfk.wav", stream = false), scenario(null))
        assertEquals(
            BenchmarkScenario.TranscribeRun("s", "/d/moonshine.gguf", "/d/jfk.wav", stream = false),
            scenario("transcribe"),
        )
        assertEquals(BenchmarkScenario.TranscribeRun("s", "/d/moonshine.gguf", "/d/jfk.wav", stream = true), scenario("stream"))
        // No encoder window to fit (#402).
        assertFailsWith<IllegalArgumentException> { scenario("stream-fit-audio") }
    }

    @Test
    fun speechTakesAModelAndItsProjector() {
        val options = BenchmarkOptions.from(
            mapOf("scenario" to "s", "engine" to "speech", "model" to "tts.gguf", "projector" to "mmproj.gguf"),
        )
        val scenario = BenchmarkScenario.SpeechSynthesize("s", "/d/tts.gguf", "/d/mmproj.gguf")
        assertEquals(scenario, BenchmarkScenario.from(options) { "/d/$it" })
        assertTrue(BenchmarkOptions.PROJECTOR in BenchmarkOptions.NAMES, "the Android test forwards kggml.bench.projector")
        assertEquals("tts.gguf and mmproj.gguf", BenchmarkRunner.sanitize("/d/tts.gguf and /d/mmproj.gguf", scenario))
    }

    @Test
    fun llamaWorkloads() {
        fun options(workload: String?, draft: String?) = BenchmarkOptions.from(
            buildMap {
                put("scenario", "s")
                put("engine", "llama")
                put("model", "target.gguf")
                workload?.let { put("workload", it) }
                draft?.let { put("draft", it) }
            },
        )
        assertEquals(BenchmarkScenario.LlamaGenerate("s", "target.gguf"), BenchmarkScenario.from(options(null, null)))
        assertEquals(BenchmarkScenario.LlamaGenerate("s", "target.gguf"), BenchmarkScenario.from(options("generate", null)))
        assertEquals(BenchmarkScenario.LlamaEmbeddings("s", "target.gguf"), BenchmarkScenario.from(options("embeddings", null)))
        assertEquals(BenchmarkScenario.LlamaParallel("s", "target.gguf"), BenchmarkScenario.from(options("parallel", null)))
        assertEquals(BenchmarkScenario.LlamaShared("s", "target.gguf"), BenchmarkScenario.from(options("shared", null)))
        val speculative = options("speculative", "draft.gguf")
        assertEquals(LlamaWorkload.SPECULATIVE, speculative.llamaWorkload)
        assertEquals(WhisperWorkload.TRANSCRIBE, speculative.workload, "the whisper workload keeps its default")
        assertEquals("draft.gguf", speculative.draft)
        // Android resolves every file option, the draft included, under files/kggml-bench/.
        assertEquals(
            BenchmarkScenario.LlamaSpeculative("s", "/d/target.gguf", "/d/draft.gguf"),
            BenchmarkScenario.from(speculative) { "/d/$it" },
        )
        assertEquals(
            mapOf("workload" to "speculative", "draft" to "d.gguf"),
            BenchmarkOptions.parseCommandLine(arrayOf("--workload", "speculative", "--draft", "d.gguf")),
        )
        assertTrue(BenchmarkOptions.DRAFT in BenchmarkOptions.NAMES, "the Android test forwards kggml.bench.draft")
    }

    @Test
    fun selectsTheDiffusionWorkload() {
        val values = mapOf("scenario" to "s", "engine" to "diffusion", "model" to "sd.gguf")
        assertEquals(
            BenchmarkScenario.DiffusionGenerate("s", "/d/sd.gguf"),
            BenchmarkScenario.from(BenchmarkOptions.from(values)) {
                "/d/$it"
            },
        )
        val stepCache = values + mapOf("workload" to "step-cache", "clip-l" to "l.gguf")
        val scenario = BenchmarkScenario.from(BenchmarkOptions.from(stepCache)) { "/d/$it" }
        assertEquals(BenchmarkScenario.DiffusionStepCache("s", "/d/sd.gguf", "/d/l.gguf", clipGPath = null), scenario)
        assertEquals("no l.gguf", BenchmarkRunner.sanitize("no /d/l.gguf", scenario))
    }

    @Test
    fun comparesImages() {
        val black = ByteArray(12)
        assertEquals(100.0, psnr(black, ByteArray(12)))
        assertEquals(0.0, psnr(black, ByteArray(12) { -1 }), 1e-9)
        assertTrue(psnr(black, ByteArray(12) { 2 }) > psnr(black, ByteArray(12) { 20 }))
        val large = 256 * 256 * 3
        assertEquals(48.13, psnr(ByteArray(large), ByteArray(large) { 1 }), 0.01)
        assertFailsWith<IllegalArgumentException> { psnr(black, ByteArray(3)) }
    }

    @Test
    fun rejectsInvalidArguments() {
        val bad = listOf(
            arrayOf("--scenario"),
            arrayOf("scenario", "x"),
            arrayOf("--bogus", "x"),
            arrayOf("--scenario", "a", "--scenario", "b"),
        )
        bad.forEach { args ->
            assertFailsWith<IllegalArgumentException>(args.joinToString(" ")) { BenchmarkOptions.parseCommandLine(args) }
        }
        val invalid = listOf(
            mapOf("engine" to "noop"),
            mapOf("scenario" to "x"),
            mapOf("scenario" to "x", "engine" to "bert"),
            mapOf("scenario" to "x", "engine" to "llama"),
            mapOf("scenario" to "x", "engine" to "whisper", "model" to "m"),
            mapOf("scenario" to "x", "engine" to "noop", "backend" to "TPU"),
            mapOf("scenario" to "x", "engine" to "noop", "threads" to "-1"),
            mapOf("scenario" to "x", "engine" to "noop", "repetitions" to "0"),
            mapOf("scenario" to "x", "engine" to "noop", "warmup" to "many"),
            mapOf("scenario" to "x", "engine" to "noop", "workload" to "stream"),
            mapOf("scenario" to "x", "engine" to "whisper", "model" to "m", "audio" to "a", "workload" to "live"),
            mapOf("scenario" to "x", "engine" to "diffusion", "model" to "m", "workload" to "speculative"),
            mapOf("scenario" to "x", "engine" to "llama", "model" to "m", "workload" to "stream"),
            mapOf("scenario" to "x", "engine" to "llama", "model" to "m", "workload" to "step-cache"),
            mapOf("scenario" to "x", "engine" to "llama", "model" to "m", "clip-l" to "c"),
            mapOf("scenario" to "x", "engine" to "diffusion", "model" to "m", "clip-g" to "c"),
            mapOf("scenario" to "x", "engine" to "llama", "model" to "m", "workload" to "speculative"),
            mapOf("scenario" to "x", "engine" to "llama", "model" to "m", "workload" to "speculative", "draft" to " "),
            mapOf("scenario" to "x", "engine" to "llama", "model" to "m", "draft" to "d"),
            mapOf("scenario" to "x", "engine" to "llama", "model" to "m", "workload" to "generate", "draft" to "d"),
            mapOf("scenario" to "x", "engine" to "whisper", "model" to "m", "audio" to "a", "draft" to "d"),
            mapOf("scenario" to "x", "engine" to "transcribe", "model" to "m"),
            mapOf("scenario" to "x", "engine" to "speech", "model" to "m"),
            mapOf("scenario" to "x", "engine" to "speech", "model" to "m", "projector" to " "),
            mapOf("scenario" to "x", "engine" to "speech", "model" to "m", "projector" to "p", "workload" to "stream"),
            mapOf("scenario" to "x", "engine" to "llama", "model" to "m", "projector" to "p"),
            mapOf("scenario" to "x", "engine" to "transcribe", "model" to "m", "audio" to "a", "workload" to "speculative"),
        )
        invalid.forEach { values -> assertFailsWith<IllegalArgumentException>(values.toString()) { BenchmarkOptions.from(values) } }
    }
}

class BenchmarkReportTest {
    private val report = BenchmarkReport(
        schemaVersion = BenchmarkReport.SCHEMA_VERSION,
        kggmlVersion = "0.3.0",
        runtime = RuntimeSection(ggmlCommit = "a".repeat(40), cpuBackendVariant = null),
        scenario = ScenarioResult(
            id = "llama-qwen05-q4km",
            model = "llama-qwen05-q4km",
            status = ScenarioStatus.INVALID,
            backend = BackendSection(requested = "CPU_ONLY", active = "CPU_ONLY", threads = 4, flashAttention = null),
            metrics = mapOf("decodeTokensPerSecond" to MetricSummary.of(listOf(30.0, 31.0, 29.5))),
            details = mapOf("promptTokens" to JsonPrimitive(523), "note" to JsonPrimitive("x")),
        ),
    )

    @Test
    fun roundTrips() {
        val json = BenchmarkJson.encodeToString(BenchmarkReport.serializer(), report)
        assertEquals(report, BenchmarkJson.decodeFromString(BenchmarkReport.serializer(), json))
    }

    @Test
    fun writesTheContractFields() {
        val tree = BenchmarkJson.parseToJsonElement(BenchmarkJson.encodeToString(BenchmarkReport.serializer(), report)).jsonObject
        assertEquals(JsonPrimitive(1), tree["schemaVersion"])
        val runtime = tree.getValue("runtime").jsonObject
        assertTrue("cpuBackendVariant" in runtime, "an unknown variant is an explicit null")
        val scenario = tree.getValue("scenario").jsonObject
        assertEquals(JsonPrimitive("invalid"), scenario["status"])
        assertFalse("error" in scenario, "error is only written for a failed scenario")
        assertTrue("flashAttention" in scenario.getValue("backend").jsonObject)
        val metric = scenario.getValue("metrics").jsonObject.getValue("decodeTokensPerSecond").jsonObject
        assertEquals(setOf("median", "min", "max", "cv", "samples"), metric.keys)

        val failed = report.copy(scenario = report.scenario.copy(status = ScenarioStatus.FAILED, error = "boom"))
        val failedTree = BenchmarkJson.parseToJsonElement(BenchmarkJson.encodeToString(BenchmarkReport.serializer(), failed)).jsonObject
        assertEquals(JsonPrimitive("boom"), failedTree.getValue("scenario").jsonObject["error"])
    }

    @Test
    fun errorsNameFilesWithoutTheirDirectories() {
        val scenario = BenchmarkScenario.WhisperTranscribe("w", "/home/someone/models/tiny.bin", "/home/someone/audio/jfk.wav")
        val message = BenchmarkRunner.sanitize(
            "cannot open /home/someone/models/tiny.bin (dir /home/someone/models), audio /home/someone/audio/jfk.wav",
            scenario,
        )
        assertEquals("cannot open tiny.bin (dir <dir>), audio jfk.wav", message)
    }

    @Test
    fun errorsNameTheDraftModelWithoutItsDirectory() {
        val scenario = BenchmarkScenario.LlamaSpeculative("s", "/home/someone/models/target.gguf", "/home/someone/drafts/draft.gguf")
        val message = BenchmarkRunner.sanitize(
            "draft model vocabulary is incompatible: /home/someone/drafts/draft.gguf vs /home/someone/models/target.gguf",
            scenario,
        )
        assertEquals("draft model vocabulary is incompatible: draft.gguf vs target.gguf", message)
    }
}

class BenchmarkRunnerFailureTest {
    private val scenario = BenchmarkScenario.WhisperTranscribe("w", "/home/someone/models/tiny.bin", "/home/someone/audio/jfk.wav")
    private val options = BenchmarkOptions.from(
        mapOf("scenario" to "w", "engine" to "whisper", "model" to scenario.modelPath, "audio" to scenario.audioPath),
    )

    /** Stands in for the platforms' `java.io.IOException`: neither an argument nor a state exception. */
    private class ReadFailure(message: String) : Exception(message)

    @Test
    fun unreadableAudioBecomesAFailedReportWithoutItsDirectory() = runTest {
        val report = BenchmarkRunner(options, readFile = { throw ReadFailure("$it (No such file or directory)") }).run(scenario)
        assertEquals(ScenarioStatus.FAILED, report.scenario.status)
        val error = report.scenario.error.orEmpty()
        assertTrue("jfk.wav (No such file or directory)" in error, error)
        assertFalse("/home/someone" in error, error)
    }

    @Test
    fun cancellationIsNotReportedAsAFailure() = runTest {
        assertFailsWith<CancellationException> {
            BenchmarkRunner(options, readFile = { throw CancellationException("stop") }).run(scenario)
        }
    }
}

class ParallelWorkloadTest {
    @Test
    fun thePromptsAreFixedAndDifferFromTheirFirstCharacter() {
        val prompts = BenchmarkScenario.LlamaParallel.prompts()
        assertEquals(BenchmarkScenario.LlamaParallel.SEQUENCES, prompts.size)
        assertEquals(prompts.size, prompts.map { it.first() }.toSet().size)
        assertEquals(prompts, BenchmarkScenario.LlamaParallel.prompts())
    }
}

class SharedWorkloadTest {
    @Test
    fun anEngineThatAddsTheWeightsAgainIsInvalid() {
        assertTrue(BenchmarkScenario.LlamaShared.sharesWeights(listOf(60.0, 30.0, 40.0), weightsMb = 460.0))
        assertFalse(BenchmarkScenario.LlamaShared.sharesWeights(listOf(500.0, 490.0, 495.0), weightsMb = 460.0))
        assertFalse(BenchmarkScenario.LlamaShared.sharesWeights(listOf(500.0, 30.0, 40.0), weightsMb = 460.0), "one copy")
        assertTrue(BenchmarkScenario.LlamaShared.sharesWeights(emptyList(), weightsMb = 460.0), "not measured on this OS")
    }
}

class EmbeddingsWorkloadTest {
    @Test
    fun theTextsAreFixedPassagesOfTheParagraph() {
        val texts = BenchmarkScenario.LlamaEmbeddings.texts()
        assertEquals(BenchmarkScenario.LlamaEmbeddings.TEXTS, texts.size)
        assertTrue(texts.all { it.split(' ').size == BenchmarkScenario.LlamaEmbeddings.WORDS_PER_TEXT })
        assertTrue(PromptBuilder.PARAGRAPH.startsWith(texts[0] + " " + texts[1]))
        assertEquals(texts, BenchmarkScenario.LlamaEmbeddings.texts())
    }

    @Test
    fun cosineSimilarity() {
        assertEquals(1.0, BenchmarkRunner.cosine(floatArrayOf(1f, 2f), floatArrayOf(2f, 4f)), 1e-9)
        assertEquals(0.0, BenchmarkRunner.cosine(floatArrayOf(1f, 0f), floatArrayOf(0f, 1f)), 1e-9)
        assertEquals(0.0, BenchmarkRunner.cosine(floatArrayOf(0f), floatArrayOf(1f)), "undefined, and not a NaN in the report")
    }
}

class SpeculativeMetricsTest {
    @Test
    fun speedupsPairRepetitionsAndSkipNonPositiveRates() {
        assertEquals(listOf(2.0, 1.5), BenchmarkRunner.speedups(withoutDraft = listOf(10.0, 20.0), withDraft = listOf(20.0, 30.0)))
        assertEquals(listOf(3.0), BenchmarkRunner.speedups(withoutDraft = listOf(0.0, 10.0, 5.0), withDraft = listOf(5.0, 30.0)))
        assertEquals(emptyList(), BenchmarkRunner.speedups(withoutDraft = listOf(10.0), withDraft = listOf(-1.0)))
        assertEquals(emptyList(), BenchmarkRunner.speedups(withoutDraft = emptyList(), withDraft = listOf(1.0)))
    }

    @Test
    fun outputsMatchOnlyWhenEveryRepetitionIsEqual() {
        assertTrue(BenchmarkRunner.outputsMatch(listOf("1 2 3", "1 2 3"), listOf("1 2 3", "1 2 3")))
        assertFalse(BenchmarkRunner.outputsMatch(listOf("1 2 3", "1 2 3"), listOf("1 2 3", "1 2 4")))
        assertFalse(BenchmarkRunner.outputsMatch(listOf("1 2 3"), listOf("1 2 3", "1 2 3")))
        assertFalse(BenchmarkRunner.outputsMatch(emptyList(), emptyList()), "nothing measured is no evidence")
        assertFalse(BenchmarkRunner.outputsMatch(listOf(null), listOf(null)), "a run without text is no evidence")
    }

    @Test
    fun acceptanceRateAndTotals() {
        assertEquals(0.75, SpeculativeCounters(steps = 4, drafted = 12, accepted = 9).acceptanceRate)
        assertEquals(null, SpeculativeCounters(steps = 0, drafted = 0, accepted = 0).acceptanceRate, "no draft, no sample")
        assertEquals(
            SpeculativeCounters(steps = 5, drafted = 15, accepted = 10),
            SpeculativeCounters.sum(listOf(SpeculativeCounters(2, 6, 4), SpeculativeCounters(3, 9, 6))),
        )
        assertEquals(SpeculativeCounters(0, 0, 0), SpeculativeCounters.sum(emptyList()))
    }

    @Test
    fun reportOnlyDetailSurvivesTheSummary() {
        // The driver recognizes report-only scenarios by this detail (and the -speculative id suffix).
        assertEquals("reportOnly", BenchmarkRunner.REPORT_ONLY)
        val summaries = BenchmarkRunner.summarize(mapOf("greedySpeedup" to listOf(1.4, 1.6), "greedyAcceptanceRate" to emptyList()))
        assertEquals(setOf("greedySpeedup"), summaries.keys, "a rate without drafts leaves no metric rather than a 0")
    }
}

class WordErrorRateTest {
    @Test
    fun punctuationAndCaseDoNotCount() {
        assertEquals(0.0, WordErrorRate.of(BenchmarkScenario.WhisperStream.REFERENCE, BenchmarkScenario.WhisperStream.REFERENCE))
        assertEquals(
            0.0,
            WordErrorRate.of(
                BenchmarkScenario.WhisperStream.REFERENCE,
                " and so my fellow americans ask not what your country can do for you ask what you can do for your country",
            ),
        )
        assertEquals(listOf("don't", "stop", "42"), WordErrorRate.words("Don't -- STOP: 42!"))
    }

    @Test
    fun countsSubstitutionsDeletionsAndInsertions() {
        assertEquals(0.25, WordErrorRate.of("a b c d", "a x c d")) // one substitution
        assertEquals(0.25, WordErrorRate.of("a b c d", "a b d")) // one deletion
        assertEquals(0.25, WordErrorRate.of("a b c d", "a b c d e")) // one insertion
        assertEquals(1.0, WordErrorRate.of("a b", ""))
        assertEquals(1.5, WordErrorRate.of("a b", "x y z"))
    }

    @Test
    fun anEmptyReferenceIsRejected() {
        assertFailsWith<IllegalArgumentException> { WordErrorRate.of(" .. ", "a") }
    }
}
