package com.donfuldauer.kggml.benchmarks

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceEngine
import com.donfuldauer.kggml.core.InferenceException
import com.donfuldauer.kggml.core.TokenEvent
import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.diffusion.DiffusionEngine
import com.donfuldauer.kggml.diffusion.DiffusionEngineOptions
import com.donfuldauer.kggml.diffusion.DiffusionGenerationParams
import com.donfuldauer.kggml.llama.GenerationOptions
import com.donfuldauer.kggml.llama.LlamaContextConfig
import com.donfuldauer.kggml.llama.LlamaEngine
import com.donfuldauer.kggml.llama.LlamaEngineOptions
import com.donfuldauer.kggml.runtime.KggmlRuntime
import com.donfuldauer.kggml.runtime.RuntimeInfo
import com.donfuldauer.kggml.whisper.StreamingOptions
import com.donfuldauer.kggml.whisper.TranscriptionOptions
import com.donfuldauer.kggml.whisper.WhisperEncoderWindow
import com.donfuldauer.kggml.whisper.WhisperEngine
import com.donfuldauer.kggml.whisper.WhisperEngineOptions
import kotlin.time.DurationUnit
import kotlin.time.TimeSource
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
 */
internal class BenchmarkRunner(
    private val options: BenchmarkOptions,
    private val readFile: (String) -> ByteArray,
    private val log: (String) -> Unit = {},
    private val timeSource: TimeSource = TimeSource.Monotonic,
) {
    /** One scenario's measurements before they are summarized. */
    private class Measurement(
        val backend: BackendSection,
        val metrics: Map<String, List<Double>>,
        val details: Map<String, JsonPrimitive>,
        val valid: Boolean = true,
    )

    /** Runs [scenario] and returns its report; never throws for a failing scenario. */
    suspend fun run(scenario: BenchmarkScenario): BenchmarkReport {
        log("${scenario.id}: ${options.engine.id} on ${options.backend}, ${options.warmup} warm-up + ${options.repetitions} repetitions")
        val outcome: Result<Measurement> = try {
            Result.success(measure(scenario))
        } catch (e: InferenceException) {
            Result.failure(e)
        } catch (e: IllegalArgumentException) {
            Result.failure(e)
        } catch (e: IllegalStateException) {
            Result.failure(e)
        }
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
        is BenchmarkScenario.DiffusionGenerate -> diffusion(scenario)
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

    private suspend fun llama(scenario: BenchmarkScenario.LlamaGenerate): Measurement {
        val config = options.backendConfig
        val contextConfig = LlamaContextConfig(
            contextLength = BenchmarkScenario.LlamaGenerate.CONTEXT_LENGTH,
            batchSize = BenchmarkScenario.LlamaGenerate.BATCH_SIZE,
        )
        val (engine, loads) = openMeasured {
            LlamaEngine(scenario.modelPath, config, contextConfig, LlamaEngineOptions(allowBackendFallback = false))
        }
        return engine.closing {
            val prompt = PromptBuilder.build(tokenize = { engine.tokenize(it) }, detokenize = { engine.detokenize(it) })
            // As generate() tokenizes it (GenerationOptions' defaults: special tokens added and parsed).
            val promptTokens = engine.tokenize(prompt, addSpecial = true, parseSpecial = true).size
            val generation = GenerationOptions(
                maxTokens = BenchmarkScenario.LlamaGenerate.MAX_TOKENS,
                temperature = 0f,
                seed = BenchmarkScenario.LlamaGenerate.SEED,
                reusePromptCache = false,
            )
            repeat(options.warmup) { val _ = generateOnce(engine, prompt, generation) }
            val runs = List(options.repetitions) { generateOnce(engine, prompt, generation) }
            val generated = runs.minOf { it.tokens }
            Measurement(
                backend = BackendSection(
                    requested = options.backend.name,
                    active = engine.activeBackend.name,
                    threads = resolvedThreads(engine.backendConfig),
                    // null: llama.cpp's automatic choice per device.
                    flashAttention = engine.backendConfig.useFlashAttention,
                ),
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

    /** One generation's timing. [firstTokenMs] is `null` when no token was generated. */
    private class Generation(val firstTokenMs: Double?, val lastTokenMs: Double?, val tokens: Int) {
        /** (n - 1) tokens over the time between the first and the last one; `null` below two tokens. */
        val decodeTokensPerSecond: Double?
            get() {
                val first = firstTokenMs ?: return null
                val last = lastTokenMs ?: return null
                return if (tokens > 1 && last > first) (tokens - 1) / ((last - first) / MS_PER_S) else null
            }
    }

    /** Clears the session (full prefill every time) and times one generation from the call to every token. */
    private suspend fun generateOnce(engine: LlamaEngine, prompt: String, generation: GenerationOptions): Generation {
        engine.clearSession()
        var first: Double? = null
        var last: Double? = null
        var tokens = 0
        val start = timeSource.markNow()
        engine.generate(prompt, generation).collect { event ->
            when (event) {
                is TokenEvent.Token -> {
                    val now = start.elapsedNow().toDouble(DurationUnit.MILLISECONDS)
                    if (first == null) first = now
                    last = now
                    tokens++
                }
                is TokenEvent.Error -> throw event.exception
                is TokenEvent.Completed -> Unit
            }
        }
        return Generation(first, last, tokens)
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

        private const val MS_PER_S = 1000.0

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

        /** The thread count an engine runs with: its explicit setting, or the runtime's choice for automatic. */
        fun resolvedThreads(config: BackendConfig): Int =
            if (config.cpuThreads == BackendConfig.AUTO_THREADS) KggmlRuntime.recommendedThreadCount() else config.cpuThreads

        /**
         * Replaces every file path of [scenario] in [message] with its file name: the report never holds an absolute
         * path. Directories of those files are replaced too (an error may name only the directory).
         */
        fun sanitize(message: String, scenario: BenchmarkScenario): String {
            val paths = when (scenario) {
                is BenchmarkScenario.Noop -> emptyList()
                is BenchmarkScenario.WhisperTranscribe -> listOf(scenario.modelPath, scenario.audioPath)
                is BenchmarkScenario.WhisperStream -> listOf(scenario.modelPath, scenario.audioPath)
                is BenchmarkScenario.LlamaGenerate -> listOf(scenario.modelPath)
                is BenchmarkScenario.DiffusionGenerate -> listOf(scenario.modelPath)
            }
            var result = message
            paths.sortedByDescending { it.length }.forEach { path ->
                val name = path.substringAfterLast('/').substringAfterLast('\\')
                result = result.replace(path, name)
                val directory = path.removeSuffix(name).trimEnd('/', '\\')
                if (directory.isNotEmpty()) result = result.replace(directory, "<dir>")
            }
            return result
        }
    }
}

/** Runs [block] and then closes the engine, waiting for its native teardown. */
private suspend fun <R> InferenceEngine.closing(block: suspend () -> R): R = try {
    block()
} finally {
    closeAndAwait()
}
