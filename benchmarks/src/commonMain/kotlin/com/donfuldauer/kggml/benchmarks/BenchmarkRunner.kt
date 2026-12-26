package com.donfuldauer.kggml.benchmarks

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceEngine
import com.donfuldauer.kggml.core.InferenceException
import com.donfuldauer.kggml.core.SpeechOptions
import com.donfuldauer.kggml.core.SpeechStreamOptions
import com.donfuldauer.kggml.core.TokenEvent
import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.diffusion.DiffusionEngine
import com.donfuldauer.kggml.diffusion.DiffusionEngineOptions
import com.donfuldauer.kggml.diffusion.DiffusionGenerationParams
import com.donfuldauer.kggml.diffusion.DiffusionModelFiles
import com.donfuldauer.kggml.diffusion.tokenizer.t5.T5Tokenizer
import com.donfuldauer.kggml.llama.GenerationOptions
import com.donfuldauer.kggml.llama.GenerationResult
import com.donfuldauer.kggml.llama.LlamaContextConfig
import com.donfuldauer.kggml.llama.LlamaDraftModel
import com.donfuldauer.kggml.llama.LlamaEngine
import com.donfuldauer.kggml.llama.LlamaEngineOptions
import com.donfuldauer.kggml.llama.LlamaPooling
import com.donfuldauer.kggml.llama.multimodal.SpeechOptions as SynthesisOptions
import com.donfuldauer.kggml.llama.multimodal.SpeechSynthesizer
import com.donfuldauer.kggml.llama.multimodal.SpeechSynthesizerOptions
import com.donfuldauer.kggml.runtime.KggmlRuntime
import com.donfuldauer.kggml.runtime.RuntimeInfo
import com.donfuldauer.kggml.transcribe.TranscribeEngine
import com.donfuldauer.kggml.transcribe.TranscribeEngineOptions
import com.donfuldauer.kggml.transcribe.fastconformer.FastConformer
import com.donfuldauer.kggml.whisper.StreamingOptions
import com.donfuldauer.kggml.whisper.TranscriptionOptions
import com.donfuldauer.kggml.whisper.WhisperEncoderWindow
import com.donfuldauer.kggml.whisper.WhisperEngine
import com.donfuldauer.kggml.whisper.WhisperEngineOptions
import kotlin.math.sqrt
import kotlin.time.DurationUnit
import kotlin.time.TimeSource
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.asFlow
import kotlinx.coroutines.flow.onEach
import kotlinx.coroutines.flow.toList
import kotlinx.serialization.json.JsonPrimitive

/**
 * Runs one [BenchmarkScenario] through the public engine APIs and returns its report.
 *
 * Every engine scenario opens the engine [BenchmarkOptions.loadRepetitions] times (each open is one `loadMs` sample;
 * all but the last are closed again), then runs [BenchmarkOptions.warmup] unmeasured and
 * [BenchmarkOptions.repetitions] measured iterations on the last one. Engines are opened without backend fallback, so
 * a result is always for the backend that was asked for. Times come from [timeSource] (monotonic).
 *
 * A failure (model or library missing, native error, bad audio) never throws: it becomes a `failed` report whose
 * error names files by their file name only.
 *
 * @param readFile reads a whole file (the WAV input).
 * @param log receives progress lines.
 * @param residentMb the resident memory of this process in MiB, `null` where it cannot be read.
 */
@Suppress("TooManyFunctions") // One function per engine workload, plus the shared measuring helpers.
internal class BenchmarkRunner(
    private val options: BenchmarkOptions,
    private val readFile: (String) -> ByteArray,
    private val log: (String) -> Unit = {},
    private val timeSource: TimeSource = TimeSource.Monotonic,
    private val residentMb: () -> Double? = { null },
) {
    /** One scenario's measurements before they are summarized. */
    internal class Measurement(
        val backend: BackendSection,
        val metrics: Map<String, List<Double>>,
        val details: Map<String, JsonPrimitive>,
        val valid: Boolean = true,
    )

    /** Runs [scenario] and returns its report; never throws for a failing scenario. */
    suspend fun run(scenario: BenchmarkScenario): BenchmarkReport {
        log("${scenario.id}: ${options.engine.id} on ${options.backend}, ${options.warmup} warm-up + ${options.repetitions} repetitions")
        // Every exception becomes the report's error, also those of readFile (java.io.IOException has no common type);
        // cancellation and errors (out of memory, a missing class) propagate.
        val outcome: Result<Measurement> = runCatching { measure(scenario) }
            .onFailure { if (it is CancellationException || it !is Exception) throw it }
        // Read last: the CPU backend variant is only known once the runtime is loaded.
        val runtime = runtimeInfo(log)
        val measurement = outcome.getOrNull()
        val error = outcome.exceptionOrNull()?.let { sanitize(it.toString(), scenario) }
        val status = when {
            measurement == null -> ScenarioStatus.FAILED
            measurement.valid -> ScenarioStatus.OK
            else -> ScenarioStatus.INVALID
        }
        log("${scenario.id}: ${status.name.lowercase()}" + error?.let { " ($it)" }.orEmpty())
        return BenchmarkReport(
            schemaVersion = BenchmarkReport.SCHEMA_VERSION,
            kggmlVersion = runtime?.runtimeVersion ?: BenchmarkReport.UNKNOWN,
            runtime = RuntimeSection(
                ggmlCommit = runtime?.ggmlCommit ?: BenchmarkReport.UNKNOWN,
                cpuBackendVariant = runtime?.cpuBackendVariant,
            ),
            scenario = ScenarioResult(
                id = scenario.id,
                model = scenario.id,
                status = status,
                backend = measurement?.backend ?: requestedBackend(),
                metrics = summarize(measurement?.metrics.orEmpty()),
                details = measurement?.details.orEmpty(),
                error = error,
            ),
        )
    }

    private suspend fun measure(scenario: BenchmarkScenario): Measurement = when (scenario) {
        is BenchmarkScenario.Noop -> noop()
        is BenchmarkScenario.WhisperTranscribe -> whisper(scenario)
        is BenchmarkScenario.WhisperStream -> whisperStream(scenario)
        is BenchmarkScenario.LlamaGenerate -> llama(scenario)
        is BenchmarkScenario.LlamaSpeculative -> llamaSpeculative(scenario)
        is BenchmarkScenario.LlamaEmbeddings -> llamaEmbeddings(scenario)
        is BenchmarkScenario.LlamaParallel -> llamaParallel(scenario)
        is BenchmarkScenario.LlamaShared -> SharedModelBenchmark(options, timeSource, residentMb).run(scenario)
        is BenchmarkScenario.DiffusionGenerate -> diffusion(scenario)
        is BenchmarkScenario.DiffusionStepCache -> diffusionStepCache(scenario)
        is BenchmarkScenario.TranscribeRun -> transcribe(scenario)
        is BenchmarkScenario.SpeechSynthesize -> speech(scenario)
    }

    // -----------------------------------------------------------------------------------------------------------------
    // Scenarios
    // -----------------------------------------------------------------------------------------------------------------

    private fun noop(): Measurement {
        val info = KggmlRuntime.info()
        return Measurement(
            backend = requestedBackend(),
            metrics = emptyMap(),
            details = mapOf("ggmlVersion" to JsonPrimitive(info.ggmlVersion)),
        )
    }

    private suspend fun whisper(scenario: BenchmarkScenario.WhisperTranscribe): Measurement {
        val audio = WavReader.read(readFile(scenario.audioPath))
        val config = options.backendConfig
        val (engine, loads) = openMeasured {
            WhisperEngine(scenario.modelPath, config, WhisperEngineOptions(allowBackendFallback = false))
        }
        return engine.closing {
            // Greedy: temperature 0 and no temperature fallback.
            val transcription = TranscriptionOptions(
                language = BenchmarkScenario.WhisperTranscribe.LANGUAGE,
                temperature = 0f,
                temperatureIncrement = 0f,
            )
            repeat(options.warmup) { val _ = engine.transcribe(audio.samples, audio.sampleRate, 1, transcription) }
            var text = ""
            val times = List(options.repetitions) {
                val mark = timeSource.markNow()
                text = engine.transcribe(audio.samples, audio.sampleRate, 1, transcription).text
                mark.elapsedNow().toDouble(DurationUnit.MILLISECONDS)
            }
            Measurement(
                backend = BackendSection(
                    requested = options.backend.name,
                    active = engine.activeBackend.name,
                    threads = resolvedThreads(engine.backendConfig),
                    flashAttention = engine.backendConfig.resolveFlashAttention(engineDefault = true),
                ),
                metrics = mapOf(
                    LOAD_MS to loads,
                    "transcribeMs" to times,
                    "realTimeFactor" to times.map { it / audio.durationMs },
                ),
                details = mapOf(
                    "audioMs" to JsonPrimitive(audio.durationMs),
                    "transcriptChars" to JsonPrimitive(text.length),
                ),
            )
        }
    }

    @OptIn(ExperimentalKggmlApi::class) // TranscriptionOptions.encoderWindow (#399)
    private suspend fun whisperStream(scenario: BenchmarkScenario.WhisperStream): Measurement {
        val audio = WavReader.read(readFile(scenario.audioPath))
        val config = options.backendConfig
        val (engine, loads) = openMeasured {
            WhisperEngine(scenario.modelPath, config, WhisperEngineOptions(allowBackendFallback = false))
        }
        return engine.closing {
            val streaming = StreamingOptions(
                // No partial hypotheses: how many run depends on scheduling, so repetitions would differ.
                partialStepMs = 0,
                transcription = TranscriptionOptions(
                    language = BenchmarkScenario.WhisperTranscribe.LANGUAGE,
                    temperature = 0f,
                    temperatureIncrement = 0f,
                    encoderWindow = if (scenario.fitAudio) WhisperEncoderWindow.FitAudio() else WhisperEncoderWindow.Full,
                ),
            )
            val chunk = audio.sampleRate / 1_000 * BenchmarkScenario.WhisperStream.CHUNK_MS
            val chunks = (audio.samples.indices step chunk).map {
                audio.samples.copyOfRange(it, minOf(audio.samples.size, it + chunk))
            }

            suspend fun stream(): List<TranscriptionEvent.CommittedSegment> = engine
                .transcribeStream(chunks.asFlow(), audio.sampleRate, 1, streaming)
                // A failed decode ends the stream with an in-band Error: fail the scenario, never time a partial run.
                .onEach { if (it is TranscriptionEvent.Error) throw it.exception }
                .toList()
                .filterIsInstance<TranscriptionEvent.CommittedSegment>()

            repeat(options.warmup) { val _ = stream() }
            var segments = emptyList<TranscriptionEvent.CommittedSegment>()
            val times = List(options.repetitions) {
                val mark = timeSource.markNow()
                segments = stream()
                mark.elapsedNow().toDouble(DurationUnit.MILLISECONDS)
            }
            val text = segments.joinToString("") { it.text }
            Measurement(
                backend = BackendSection(
                    requested = options.backend.name,
                    active = engine.activeBackend.name,
                    threads = resolvedThreads(engine.backendConfig),
                    flashAttention = engine.backendConfig.resolveFlashAttention(engineDefault = true),
                ),
                metrics = mapOf(
                    LOAD_MS to loads,
                    "streamMs" to times,
                    "realTimeFactor" to times.map { it / audio.durationMs },
                ),
                details = mapOf(
                    "audioMs" to JsonPrimitive(audio.durationMs),
                    "encoderWindow" to JsonPrimitive(if (scenario.fitAudio) "fit-audio" else "full"),
                    "segments" to JsonPrimitive(segments.size),
                    "transcriptChars" to JsonPrimitive(text.length),
                    "wordErrorRate" to JsonPrimitive(WordErrorRate.of(BenchmarkScenario.WhisperStream.REFERENCE, text)),
                ),
            )
        }
    }

    /**
     * `TranscribeEngine` (#402; FastConformer models through `kggml-transcribe-fastconformer`, #403): the whole clip at
     * once, or streamed in 20 ms chunks into one native stream.
     */
    @OptIn(ExperimentalKggmlApi::class) // TranscribeEngine, SpeechStreamOptions (#402), FastConformer (#403)
    private suspend fun transcribe(scenario: BenchmarkScenario.TranscribeRun): Measurement {
        val audio = WavReader.read(readFile(scenario.audioPath))
        val config = options.backendConfig
        FastConformer.install() // idempotent; Moonshine models do not need it
        val (engine, loads) = openMeasured {
            TranscribeEngine(scenario.modelPath, config, TranscribeEngineOptions(allowBackendFallback = false))
        }
        return engine.closing {
            // The clip is English: "en", or the model's English locale (Nemotron 3.5 ASR declares "en-US").
            val english = BenchmarkScenario.WhisperTranscribe.LANGUAGE
            val languages = engine.supportedLanguages
            val language = SpeechOptions(
                language = english.takeIf { languages.isEmpty() || it in languages }
                    ?: languages.firstOrNull { it.startsWith("$english-") },
            )
            // No partial hypotheses and no voice-activity gate: every repetition feeds the same native stream.
            val streaming = SpeechStreamOptions(transcription = language, vad = null, partialIntervalMs = 0)
            val chunk = audio.sampleRate / 1_000 * BenchmarkScenario.WhisperStream.CHUNK_MS
            val chunks = (audio.samples.indices step chunk).map {
                audio.samples.copyOfRange(it, minOf(audio.samples.size, it + chunk))
            }

            suspend fun once(): List<String> = if (scenario.stream) {
                engine.transcribeStream(chunks.asFlow(), audio.sampleRate, 1, streaming)
                    // A failed step ends the stream with an in-band Error: fail the scenario, never time a partial run.
                    .onEach { if (it is TranscriptionEvent.Error) throw it.exception }
                    .toList()
                    .filterIsInstance<TranscriptionEvent.CommittedSegment>()
                    .map { it.text }
            } else {
                listOf(engine.transcribe(audio.samples, audio.sampleRate, 1, language).text)
            }

            repeat(options.warmup) { val _ = once() }
            var segments = emptyList<String>()
            val times = List(options.repetitions) {
                val mark = timeSource.markNow()
                segments = once()
                mark.elapsedNow().toDouble(DurationUnit.MILLISECONDS)
            }
            val text = segments.joinToString("")
            Measurement(
                backend = BackendSection(
                    requested = options.backend.name,
                    active = engine.activeBackend.name,
                    threads = resolvedThreads(engine.backendConfig),
                    flashAttention = null, // transcribe.cpp picks its attention kernels itself
                ),
                metrics = mapOf(
                    LOAD_MS to loads,
                    (if (scenario.stream) "streamMs" else "transcribeMs") to times,
                    "realTimeFactor" to times.map { it / audio.durationMs },
                ),
                details = mapOf(
                    "audioMs" to JsonPrimitive(audio.durationMs),
                    "family" to JsonPrimitive(engine.modelInfo.family),
                    "segments" to JsonPrimitive(segments.size),
                    "transcriptChars" to JsonPrimitive(text.length),
                    "wordErrorRate" to JsonPrimitive(WordErrorRate.of(BenchmarkScenario.WhisperStream.REFERENCE, text)),
                ),
            )
        }
    }

    /** `SpeechSynthesizer` (#414): one [BenchmarkScenario.SpeechSynthesize.TEXT] per repetition, the audio discarded. */
    @OptIn(ExperimentalKggmlApi::class)
    private suspend fun speech(scenario: BenchmarkScenario.SpeechSynthesize): Measurement {
        val config = options.backendConfig
        val (synthesizer, loads) = openMeasured {
            SpeechSynthesizer(
                scenario.modelPath,
                scenario.projectorPath,
                config,
                SpeechSynthesizerOptions(allowBackendFallback = false),
            )
        }
        return synthesizer.closing {
            val speech = SynthesisOptions(seed = BenchmarkScenario.SpeechSynthesize.SEED)
            val firstAudio = mutableListOf<Double>()
            val times = mutableListOf<Double>()
            var chunks = 0
            var samples = 0
            var peak = 0f
            repeat(options.warmup + options.repetitions) { iteration ->
                chunks = 0
                samples = 0
                var first = 0.0
                val mark = timeSource.markNow()
                synthesizer.speak(BenchmarkScenario.SpeechSynthesize.TEXT, speech).collect { chunk ->
                    if (chunks++ == 0) first = mark.elapsedNow().toDouble(DurationUnit.MILLISECONDS)
                    samples += chunk.size
                    chunk.forEach { peak = maxOf(peak, it) }
                }
                if (iteration >= options.warmup) {
                    times += mark.elapsedNow().toDouble(DurationUnit.MILLISECONDS)
                    firstAudio += first
                }
            }
            val audioMs = samples * MS_PER_S / synthesizer.sampleRate
            Measurement(
                backend = BackendSection(
                    requested = options.backend.name,
                    active = synthesizer.activeBackend.name,
                    threads = resolvedThreads(synthesizer.backendConfig),
                    flashAttention = synthesizer.backendConfig.useFlashAttention,
                ),
                metrics = mapOf(
                    LOAD_MS to loads,
                    "firstAudioMs" to firstAudio,
                    "synthesizeMs" to times,
                    "realTimeFactor" to times.map { it / audioMs },
                ),
                details = mapOf(
                    "audioMs" to JsonPrimitive(audioMs),
                    "chunks" to JsonPrimitive(chunks),
                    "textChars" to JsonPrimitive(BenchmarkScenario.SpeechSynthesize.TEXT.length),
                    "voice" to JsonPrimitive(synthesizer.supportedVoices.firstOrNull()),
                ),
                valid = peak > SILENCE,
            )
        }
    }

    private suspend fun llama(scenario: BenchmarkScenario.LlamaGenerate): Measurement {
        val config = options.backendConfig
        val contextConfig = llamaContextConfig()
        val (engine, loads) = openMeasured {
            LlamaEngine(scenario.modelPath, config, contextConfig, LlamaEngineOptions(allowBackendFallback = false))
        }
        return engine.closing {
            val prompt = PromptBuilder.build(tokenize = { engine.tokenize(it) }, detokenize = { engine.detokenize(it) })
            // As generate() tokenizes it (GenerationOptions' defaults: special tokens added and parsed).
            val promptTokens = engine.tokenize(prompt, addSpecial = true, parseSpecial = true).size
            val generation = llamaGeneration(temperature = 0f)
            repeat(options.warmup) { val _ = generateOnce(engine, prompt, generation) }
            val runs = List(options.repetitions) { generateOnce(engine, prompt, generation) }
            val generated = runs.minOf { it.tokens }
            Measurement(
                backend = engine.backendSection(options.backend),
                metrics = mapOf(
                    LOAD_MS to loads,
                    "timeToFirstTokenMs" to runs.mapNotNull { it.firstTokenMs },
                    "prefillTokensPerSecond" to runs.mapNotNull { run ->
                        run.firstTokenMs?.takeIf { it > 0.0 }?.let { promptTokens / (it / MS_PER_S) }
                    },
                    "decodeTokensPerSecond" to runs.mapNotNull { it.decodeTokensPerSecond },
                ),
                details = mapOf(
                    "promptTokens" to JsonPrimitive(promptTokens),
                    "generatedTokens" to JsonPrimitive(generated),
                ),
                valid = generated >= BenchmarkScenario.LlamaGenerate.MIN_GENERATED_TOKENS,
            )
        }
    }

    /** The measured repetitions of one engine in [llamaSpeculative]: greedy and sampled, with their draft counters. */
    private class SpeculativeSide(
        val loads: List<Double>,
        val greedy: List<Generation>,
        val sampled: List<Generation>,
        val greedyStats: List<SpeculativeCounters>,
        val sampledStats: List<SpeculativeCounters>,
    )

    /**
     * The speculative workload (#299, report-only): the llama prompt without and then with the draft model (the plain
     * engine is closed before the draft one opens, so only one is in memory), greedy and sampled, the draft counters
     * reset before every measured repetition.
     */
    @OptIn(ExperimentalKggmlApi::class) // LlamaEngineOptions.draftModel, LlamaEngine.speculativeStats (#299)
    private suspend fun llamaSpeculative(scenario: BenchmarkScenario.LlamaSpeculative): Measurement {
        val config = options.backendConfig
        val contextConfig = llamaContextConfig()
        val greedy = llamaGeneration(temperature = 0f)
        val sampled = llamaGeneration(temperature = BenchmarkScenario.LlamaSpeculative.SAMPLED_TEMPERATURE)

        suspend fun side(engineOptions: LlamaEngineOptions, prompt: suspend (LlamaEngine) -> String): SpeculativeSide {
            val (engine, loads) = openMeasured { LlamaEngine(scenario.modelPath, config, contextConfig, engineOptions) }
            return engine.closing {
                val text = prompt(engine)
                repeat(options.warmup) { val _ = generateOnce(engine, text, greedy) }
                suspend fun measured(generation: GenerationOptions): Pair<List<Generation>, List<SpeculativeCounters>> {
                    val runs = mutableListOf<Generation>()
                    val stats = mutableListOf<SpeculativeCounters>()
                    repeat(options.repetitions) {
                        engine.resetSpeculativeStats()
                        runs += generateOnce(engine, text, generation, captureText = true)
                        engine.speculativeStats?.let { counters ->
                            stats += SpeculativeCounters(counters.steps, counters.draftedTokens, counters.acceptedTokens)
                        }
                    }
                    return runs to stats
                }
                val (greedyRuns, greedyStats) = measured(greedy)
                val (sampledRuns, sampledStats) = measured(sampled)
                SpeculativeSide(loads, greedyRuns, sampledRuns, greedyStats, sampledStats)
            }
        }

        var prompt = ""
        var promptTokens = 0
        var backend: BackendSection? = null
        val plain = side(LlamaEngineOptions(allowBackendFallback = false)) { engine ->
            prompt = PromptBuilder.build(tokenize = { engine.tokenize(it) }, detokenize = { engine.detokenize(it) })
            promptTokens = engine.tokenize(prompt, addSpecial = true, parseSpecial = true).size
            backend = engine.backendSection(options.backend)
            prompt
        }
        val draft = LlamaDraftModel(path = scenario.draftPath)
        val speculative = side(LlamaEngineOptions(allowBackendFallback = false, draftModel = draft)) { prompt }
        val generated = (plain.greedy + plain.sampled + speculative.greedy + speculative.sampled).minOf { it.tokens }
        val greedyTotals = SpeculativeCounters.sum(speculative.greedyStats)
        val sampledTotals = SpeculativeCounters.sum(speculative.sampledStats)
        return Measurement(
            backend = requireNotNull(backend),
            metrics = mapOf(
                LOAD_MS to plain.loads,
                "speculativeLoadMs" to speculative.loads,
                "greedyDecodeTokensPerSecond" to plain.greedy.mapNotNull { it.decodeTokensPerSecond },
                "greedySpeculativeDecodeTokensPerSecond" to speculative.greedy.mapNotNull { it.decodeTokensPerSecond },
                "greedySpeedup" to speedups(
                    withoutDraft = plain.greedy.map { it.rateOrZero },
                    withDraft = speculative.greedy.map { it.rateOrZero },
                ),
                "greedyAcceptanceRate" to speculative.greedyStats.mapNotNull { it.acceptanceRate },
                "sampledDecodeTokensPerSecond" to plain.sampled.mapNotNull { it.decodeTokensPerSecond },
                "sampledSpeculativeDecodeTokensPerSecond" to speculative.sampled.mapNotNull { it.decodeTokensPerSecond },
                "sampledSpeedup" to speedups(
                    withoutDraft = plain.sampled.map { it.rateOrZero },
                    withDraft = speculative.sampled.map { it.rateOrZero },
                ),
                "sampledAcceptanceRate" to speculative.sampledStats.mapNotNull { it.acceptanceRate },
            ),
            details = mapOf(
                REPORT_ONLY to JsonPrimitive(true),
                "promptTokens" to JsonPrimitive(promptTokens),
                "generatedTokens" to JsonPrimitive(generated),
                "maxDraftTokens" to JsonPrimitive(draft.maxDraftTokens),
                "sampledTemperature" to JsonPrimitive(BenchmarkScenario.LlamaSpeculative.SAMPLED_TEMPERATURE),
                "greedyOutputMatches" to JsonPrimitive(outputsMatch(plain.greedy.map { it.text }, speculative.greedy.map { it.text })),
                "sampledOutputMatches" to JsonPrimitive(outputsMatch(plain.sampled.map { it.text }, speculative.sampled.map { it.text })),
                "greedySteps" to JsonPrimitive(greedyTotals.steps),
                "greedyDraftedTokens" to JsonPrimitive(greedyTotals.drafted),
                "greedyAcceptedTokens" to JsonPrimitive(greedyTotals.accepted),
                "sampledSteps" to JsonPrimitive(sampledTotals.steps),
                "sampledDraftedTokens" to JsonPrimitive(sampledTotals.drafted),
                "sampledAcceptedTokens" to JsonPrimitive(sampledTotals.accepted),
            ),
            valid = generated >= BenchmarkScenario.LlamaGenerate.MIN_GENERATED_TOKENS,
        )
    }

    /** The embeddings workload (#417): every text in a call of its own, then all of them in one `embed(texts)` call. */
    @OptIn(ExperimentalKggmlApi::class) // LlamaEngine.embed(texts), LlamaContextConfig.embeddingMaxSequences (#417)
    private suspend fun llamaEmbeddings(scenario: BenchmarkScenario.LlamaEmbeddings): Measurement {
        val config = options.backendConfig
        val contextConfig = llamaContextConfig().copy(embeddingPooling = LlamaPooling.MEAN)
        val (engine, loads) = openMeasured {
            LlamaEngine(scenario.modelPath, config, contextConfig, LlamaEngineOptions(allowBackendFallback = false))
        }
        return engine.closing {
            val texts = BenchmarkScenario.LlamaEmbeddings.texts()

            suspend fun textsPerSecond(embed: suspend () -> List<FloatArray>): Pair<List<Double>, List<FloatArray>> {
                repeat(options.warmup) { val _ = embed() }
                var vectors = emptyList<FloatArray>()
                val rates = List(options.repetitions) {
                    val mark = timeSource.markNow()
                    vectors = embed()
                    texts.size / mark.elapsedNow().toDouble(DurationUnit.SECONDS)
                }
                return rates to vectors
            }
            val (single, singleVectors) = textsPerSecond { texts.map { engine.embed(it) } }
            val (batched, batchedVectors) = textsPerSecond { engine.embed(texts) }
            val cosine = singleVectors.zip(batchedVectors).minOf { (a, b) -> cosine(a, b) }
            Measurement(
                backend = engine.backendSection(options.backend),
                metrics = mapOf(
                    LOAD_MS to loads,
                    "singleTextsPerSecond" to single,
                    "batchedTextsPerSecond" to batched,
                    "batchedSpeedup" to speedups(single, batched),
                ),
                details = mapOf(
                    "texts" to JsonPrimitive(texts.size),
                    "tokens" to JsonPrimitive(texts.sumOf { engine.tokenize(it, addSpecial = true).size }),
                    "embeddingContextLength" to JsonPrimitive(contextConfig.embeddingContextLength),
                    "embeddingMaxSequences" to JsonPrimitive(contextConfig.embeddingMaxSequences),
                    "minCosineSimilarity" to JsonPrimitive(cosine),
                ),
                valid = cosine >= BenchmarkScenario.LlamaEmbeddings.MIN_COSINE,
            )
        }
    }

    /** The parallel workload (#421): every prompt in a generation of its own, then all of them in one batch. */
    @OptIn(ExperimentalKggmlApi::class) // LlamaEngine.generateTextBatch, LlamaContextConfig.maxSequences (#421)
    private suspend fun llamaParallel(scenario: BenchmarkScenario.LlamaParallel): Measurement {
        val config = options.backendConfig
        val contextConfig = llamaContextConfig().copy(maxSequences = BenchmarkScenario.LlamaParallel.SEQUENCES)
        val generation = llamaGeneration(temperature = 0f).copy(maxTokens = BenchmarkScenario.LlamaParallel.MAX_TOKENS)
        val (engine, loads) = openMeasured {
            LlamaEngine(scenario.modelPath, config, contextConfig, LlamaEngineOptions(allowBackendFallback = false))
        }
        return engine.closing {
            val prompts = BenchmarkScenario.LlamaParallel.prompts()
            var fewestTokens = Int.MAX_VALUE

            suspend fun tokensPerSecond(generate: suspend () -> List<GenerationResult>): Pair<List<Double>, List<GenerationResult>> {
                repeat(options.warmup) { val _ = generate() }
                var results = emptyList<GenerationResult>()
                val rates = List(options.repetitions) {
                    val mark = timeSource.markNow()
                    results = generate()
                    val seconds = mark.elapsedNow().toDouble(DurationUnit.SECONDS)
                    fewestTokens = minOf(fewestTokens, results.minOf { result -> result.tokens.size })
                    results.sumOf { result -> result.tokens.size } / seconds
                }
                return rates to results
            }
            val (sequential, sequentialResults) = tokensPerSecond { prompts.map { engine.generateText(it, generation) } }
            val (batched, batchedResults) = tokensPerSecond { engine.generateTextBatch(prompts, generation) }
            Measurement(
                backend = engine.backendSection(options.backend),
                metrics = mapOf(
                    LOAD_MS to loads,
                    "sequentialTokensPerSecond" to sequential,
                    "batchedTokensPerSecond" to batched,
                    "batchedSpeedup" to speedups(sequential, batched),
                ),
                details = mapOf(
                    "sequences" to JsonPrimitive(prompts.size),
                    "promptTokens" to JsonPrimitive(prompts.sumOf { engine.tokenize(it, addSpecial = true, parseSpecial = true).size }),
                    "generatedTokens" to JsonPrimitive(batchedResults.sumOf { it.tokens.size }),
                    // Batched decoding may flip a near-tie, so equal texts are informative, not required.
                    "equalTexts" to JsonPrimitive(sequentialResults.zip(batchedResults).count { (a, b) -> a.text == b.text }),
                ),
                valid = fewestTokens >= BenchmarkScenario.LlamaParallel.MIN_GENERATED_TOKENS,
            )
        }
    }

    /** One generation's timing. [firstTokenMs] is `null` when no token was generated. */
    private class Generation(val firstTokenMs: Double?, val lastTokenMs: Double?, val tokens: Int, val text: String? = null) {
        /** (n - 1) tokens over the time between the first and the last one; `null` below two tokens. */
        val decodeTokensPerSecond: Double?
            get() {
                val first = firstTokenMs ?: return null
                val last = lastTokenMs ?: return null
                return if (tokens > 1 && last > first) (tokens - 1) / ((last - first) / MS_PER_S) else null
            }

        /** [decodeTokensPerSecond] or `0` (skipped by [speedups]), so speedups pair repetitions by index. */
        val rateOrZero: Double
            get() = decodeTokensPerSecond ?: 0.0
    }

    /**
     * Clears the session (full prefill every time) and times one generation from the call to every token; with
     * [captureText] it also keeps the generated text (the regression workload does not, so its loop stays unchanged).
     */
    private suspend fun generateOnce(
        engine: LlamaEngine,
        prompt: String,
        generation: GenerationOptions,
        captureText: Boolean = false,
    ): Generation {
        engine.clearSession()
        var first: Double? = null
        var last: Double? = null
        var tokens = 0
        val text = if (captureText) StringBuilder() else null
        val start = timeSource.markNow()
        engine.generate(prompt, generation).collect { event ->
            when (event) {
                is TokenEvent.Token -> {
                    val now = start.elapsedNow().toDouble(DurationUnit.MILLISECONDS)
                    if (first == null) first = now
                    last = now
                    tokens++
                    text?.append(event.text)
                }
                is TokenEvent.Error -> throw event.exception
                is TokenEvent.Completed -> Unit
            }
        }
        return Generation(first, last, tokens, text?.toString())
    }

    private suspend fun diffusion(scenario: BenchmarkScenario.DiffusionGenerate): Measurement {
        val config = options.backendConfig
        val (engine, loads) = openMeasured {
            DiffusionEngine(scenario.modelPath, config, DiffusionEngineOptions(allowBackendFallback = false))
        }
        return engine.closing {
            val params = DiffusionGenerationParams(
                prompt = BenchmarkScenario.DiffusionGenerate.PROMPT,
                width = BenchmarkScenario.DiffusionGenerate.WIDTH,
                height = BenchmarkScenario.DiffusionGenerate.HEIGHT,
                sampleSteps = BenchmarkScenario.DiffusionGenerate.SAMPLE_STEPS,
                cfgScale = BenchmarkScenario.DiffusionGenerate.CFG_SCALE,
                seed = BenchmarkScenario.DiffusionGenerate.SEED,
            )
            repeat(options.warmup) { val _ = engine.generateImage(params) }
            val times = List(options.repetitions) {
                val mark = timeSource.markNow()
                val _ = engine.generateImage(params)
                mark.elapsedNow().toDouble(DurationUnit.MILLISECONDS)
            }
            Measurement(
                backend = BackendSection(
                    requested = options.backend.name,
                    active = engine.activeBackend.name,
                    threads = engine.modelInfo.threads,
                    // stable-diffusion.cpp's default is off.
                    flashAttention = engine.backendConfig.resolveFlashAttention(engineDefault = false),
                ),
                metrics = mapOf(LOAD_MS to loads, "generateMs" to times),
                details = mapOf(
                    "width" to JsonPrimitive(params.width),
                    "height" to JsonPrimitive(params.height),
                ),
            )
        }
    }

    /** The step-cache workload (#423), see [measureStepCaches]. */
    @OptIn(ExperimentalKggmlApi::class) // DiffusionModelFiles
    private suspend fun diffusionStepCache(scenario: BenchmarkScenario.DiffusionStepCache): Measurement {
        // A model without its own text encoders is an SD 3.5, which also needs the T5 vocabulary.
        if (scenario.clipLPath != null) T5Tokenizer.install()
        val files = DiffusionModelFiles(scenario.modelPath, clipLPath = scenario.clipLPath, clipGPath = scenario.clipGPath)
        val (engine, loads) = openMeasured {
            DiffusionEngine(files, options.backendConfig, DiffusionEngineOptions(allowBackendFallback = false))
        }
        return engine.closing {
            val measured = measureStepCaches(engine, options.warmup, options.repetitions, timeSource)
            Measurement(
                backend = BackendSection(
                    requested = options.backend.name,
                    active = engine.activeBackend.name,
                    threads = engine.modelInfo.threads,
                    flashAttention = engine.backendConfig.resolveFlashAttention(engineDefault = false),
                ),
                metrics = mapOf(LOAD_MS to loads) + measured.metrics,
                details = measured.details + (REPORT_ONLY to JsonPrimitive(true)),
            )
        }
    }

    // -----------------------------------------------------------------------------------------------------------------
    // Shared
    // -----------------------------------------------------------------------------------------------------------------

    /**
     * Opens an engine [BenchmarkOptions.loadRepetitions] times and returns the last one with every open's time in
     * milliseconds. The earlier ones are closed (and their native memory released) before the next open.
     */
    private suspend fun <E : InferenceEngine> openMeasured(open: suspend () -> E): Pair<E, List<Double>> {
        val loads = mutableListOf<Double>()
        repeat(options.loadRepetitions - 1) {
            val mark = timeSource.markNow()
            val engine = open()
            loads += mark.elapsedNow().toDouble(DurationUnit.MILLISECONDS)
            engine.closeAndAwait()
        }
        val mark = timeSource.markNow()
        val engine = open()
        loads += mark.elapsedNow().toDouble(DurationUnit.MILLISECONDS)
        return engine to loads
    }

    /** The requested backend, for a scenario without an engine (noop) or one that failed before it had one. */
    private fun requestedBackend(): BackendSection = BackendSection(
        requested = options.backend.name,
        active = options.backend.name,
        threads = if (options.threads == 0) recommendedThreadsOrZero(log) else options.threads,
        flashAttention = options.backendConfig.useFlashAttention,
    )

    internal companion object {
        /** Engine open time, one sample per open. */
        const val LOAD_MS: String = "loadMs"

        /**
         * Detail of a report-only scenario (the speculative workload): `scripts/ci/benchmark.py compare` lists its
         * metrics but never judges them.
         */
        const val REPORT_ONLY: String = "reportOnly"

        private const val MS_PER_S = 1000.0

        /** A speech whose loudest sample stays below this is silence, not a measurement. */
        private const val SILENCE = 0.05f

        /** `0` when the runtime cannot be loaded (the scenario then reports why); [log] says why. */
        fun recommendedThreadsOrZero(log: (String) -> Unit): Int = try {
            KggmlRuntime.recommendedThreadCount()
        } catch (e: InferenceException) {
            log("recommended thread count unavailable: $e")
            0
        }

        /** The runtime's build information, or `null` (and a [log] line) when it cannot be loaded. */
        fun runtimeInfo(log: (String) -> Unit): RuntimeInfo? = try {
            KggmlRuntime.info()
        } catch (e: InferenceException) {
            log("runtime info unavailable: $e")
            null
        }

        /**
         * Summarizes each metric. Non-finite samples (a rate over a zero-length interval) are dropped, and so is a
         * metric left without samples: the JSON report cannot hold NaN or Infinity.
         */
        fun summarize(metrics: Map<String, List<Double>>): Map<String, MetricSummary> = metrics
            .mapValues { (_, samples) -> samples.filter { it.isFinite() } }
            .filterValues { it.isNotEmpty() }
            .mapValues { MetricSummary.of(it.value) }

        /**
         * Speedup samples of the speculative workload (and, batched over single, of the embeddings and parallel workloads): each rate
         * [withDraft] over the rate [withoutDraft] of the same repetition index (the two run one after the other). Pairs
         * with a non-positive rate are skipped; extra samples on either side are ignored.
         */
        fun speedups(withoutDraft: List<Double>, withDraft: List<Double>): List<Double> = withoutDraft.zip(withDraft)
            .filter { (plain, speculative) -> plain > 0.0 && speculative > 0.0 }
            .map { (plain, speculative) -> speculative / plain }

        /**
         * Whether every measured output [withDraft] equals the one [withoutDraft] of the same repetition index (`false`
         * when the counts differ, nothing was measured, or a run kept no text).
         */
        fun outputsMatch(withoutDraft: List<String?>, withDraft: List<String?>): Boolean =
            withoutDraft.isNotEmpty() && withoutDraft.none { it == null } && withoutDraft == withDraft

        /** The cosine similarity of [a] and [b], `0` when it is undefined (a zero vector): the report holds no NaN. */
        fun cosine(a: FloatArray, b: FloatArray): Double {
            fun dot(x: FloatArray, y: FloatArray) = x.indices.sumOf { x[it].toDouble() * y[it] }
            return (dot(a, b) / (sqrt(dot(a, a)) * sqrt(dot(b, b)))).takeIf { it.isFinite() } ?: 0.0
        }

        /** The thread count an engine runs with: its explicit setting, or the runtime's choice for automatic. */
        fun resolvedThreads(config: BackendConfig): Int =
            if (config.cpuThreads == BackendConfig.AUTO_THREADS) KggmlRuntime.recommendedThreadCount() else config.cpuThreads

        /** The files [scenario] reads. */
        private fun filePaths(scenario: BenchmarkScenario): List<String> = when (scenario) {
            is BenchmarkScenario.Noop -> emptyList()
            is BenchmarkScenario.WhisperTranscribe -> listOf(scenario.modelPath, scenario.audioPath)
            is BenchmarkScenario.WhisperStream -> listOf(scenario.modelPath, scenario.audioPath)
            is BenchmarkScenario.TranscribeRun -> listOf(scenario.modelPath, scenario.audioPath)
            is BenchmarkScenario.LlamaGenerate -> listOf(scenario.modelPath)
            is BenchmarkScenario.LlamaEmbeddings -> listOf(scenario.modelPath)
            is BenchmarkScenario.LlamaParallel -> listOf(scenario.modelPath)
            is BenchmarkScenario.LlamaShared -> listOf(scenario.modelPath)
            is BenchmarkScenario.LlamaSpeculative -> listOf(scenario.modelPath, scenario.draftPath)
            is BenchmarkScenario.DiffusionGenerate -> listOf(scenario.modelPath)
            is BenchmarkScenario.DiffusionStepCache ->
                listOfNotNull(scenario.modelPath, scenario.clipLPath, scenario.clipGPath)
            is BenchmarkScenario.SpeechSynthesize -> listOf(scenario.modelPath, scenario.projectorPath)
        }

        /**
         * Replaces every file path of [scenario] in [message] with its file name: the report never holds an absolute
         * path. Directories of those files are replaced too (an error may name only the directory).
         */
        fun sanitize(message: String, scenario: BenchmarkScenario): String {
            val paths = filePaths(scenario)
            fun name(path: String) = path.substringAfterLast('/').substringAfterLast('\\')
            var result = message
            // Every file before any directory: files may share one.
            paths.sortedByDescending { it.length }.forEach { result = result.replace(it, name(it)) }
            paths.map { it.removeSuffix(name(it)).trimEnd('/', '\\') }.filter { it.isNotEmpty() }.sortedByDescending { it.length }
                .forEach { result = result.replace(it, "<dir>") }
            return result
        }
    }
}

/** The llama workloads' context: [BenchmarkScenario.LlamaGenerate.CONTEXT_LENGTH], one 512-token batch. */
internal fun llamaContextConfig(): LlamaContextConfig = LlamaContextConfig(
    contextLength = BenchmarkScenario.LlamaGenerate.CONTEXT_LENGTH,
    batchSize = BenchmarkScenario.LlamaGenerate.BATCH_SIZE,
)

/** The llama workloads' generation: the token budget and seed of [BenchmarkScenario.LlamaGenerate], full prefill. */
internal fun llamaGeneration(temperature: Float): GenerationOptions = GenerationOptions(
    maxTokens = BenchmarkScenario.LlamaGenerate.MAX_TOKENS,
    temperature = temperature,
    seed = BenchmarkScenario.LlamaGenerate.SEED,
    reusePromptCache = false,
)

/** The backend this llama engine ran on, [requested] being the asked-for one. */
internal fun LlamaEngine.backendSection(requested: ComputeBackend): BackendSection = BackendSection(
    requested = requested.name,
    active = activeBackend.name,
    threads = BenchmarkRunner.resolvedThreads(backendConfig),
    // null: llama.cpp's automatic choice per device.
    flashAttention = backendConfig.useFlashAttention,
)

/** Runs [block] and then closes the engine, waiting for its native teardown. */
internal suspend fun <R> InferenceEngine.closing(block: suspend () -> R): R = try {
    block()
} finally {
    closeAndAwait()
}

/**
 * One measured repetition's (or a sum of repetitions') speculative-decoding counters (`LlamaSpeculativeStats`, #299).
 *
 * @property steps verification steps.
 * @property drafted tokens the draft proposed.
 * @property accepted drafted tokens the target accepted.
 */
internal data class SpeculativeCounters(val steps: Long, val drafted: Long, val accepted: Long) {
    /** [accepted] / [drafted], `null` before anything was drafted (no sample rather than a misleading `0`). */
    val acceptanceRate: Double?
        get() = if (drafted <= 0L) null else accepted.toDouble() / drafted

    internal companion object {
        /** The totals of [counters]. */
        fun sum(counters: List<SpeculativeCounters>): SpeculativeCounters = SpeculativeCounters(
            steps = counters.sumOf { it.steps },
            drafted = counters.sumOf { it.drafted },
            accepted = counters.sumOf { it.accepted },
        )
    }
}
