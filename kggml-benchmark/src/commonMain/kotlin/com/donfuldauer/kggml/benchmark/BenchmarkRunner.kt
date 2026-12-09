package com.donfuldauer.kggml.benchmark

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.BackendUnavailableException
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InferenceException
import com.donfuldauer.kggml.core.TokenEvent
import com.donfuldauer.kggml.llama.GenerationOptions
import com.donfuldauer.kggml.llama.LlamaContextConfig
import com.donfuldauer.kggml.llama.LlamaEngine
import com.donfuldauer.kggml.llama.LlamaEngineOptions
import com.donfuldauer.kggml.models.DownloadRequest
import com.donfuldauer.kggml.models.ModelDownloader
import com.donfuldauer.kggml.models.ModelManagerException
import com.donfuldauer.kggml.models.defaultModelFileSystem
import com.donfuldauer.kggml.runtime.KggmlRuntime
import com.donfuldauer.kggml.whisper.WhisperEngine
import com.donfuldauer.kggml.whisper.WhisperEngineOptions
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.TimeSource
import kotlinx.coroutines.delay
import kotlinx.coroutines.withTimeoutOrNull

/**
 * Runs a benchmark suite on this device and returns the report.
 *
 * For every model it measures every candidate configuration ([candidateConfigs]) with fallback disabled, so a result is
 * always for the backend that was asked for. The first candidate (CPU) is the reference: GPU output that diverges from
 * it (different greedy tokens, a different transcript) is reported as `mismatch`, because a fast but wrong backend must
 * never become a device default.
 */
class BenchmarkRunner(
    private val settings: BenchmarkSettings,
    private val downloader: ModelDownloader = ModelDownloader(),
) {
    private val clock = TimeSource.Monotonic

    /**
     * Runs the suite and returns the report. Never throws for a failing configuration: it is recorded instead.
     *
     * [onPartial] receives the report so far (`"complete": false`) after every model, so a run cut short (Sauce Labs
     * stops real-device jobs after 90 minutes) still yields the models it finished.
     */
    suspend fun run(runId: String, onPartial: (Json.Obj) -> Unit = {}): Json.Obj {
        val started = clock.markNow()
        val startedAt = BenchmarkPlatform.currentTimeMillis()
        progress("run $runId: suite ${settings.suite.name.lowercase()}, models ${settings.models.joinToString { it.id }}")

        val hardwareFacts = hardwareJson()
        val sdk = sdkJson()
        val device = Json.of(BenchmarkPlatform.deviceInfo())
        val results = mutableListOf<Json>()

        fun report(complete: Boolean) = Json.obj(
            "schema" to 1,
            "runId" to runId,
            "complete" to complete,
            "suite" to settings.suite.name.lowercase(),
            "platform" to BenchmarkPlatform.name,
            "startedAt" to startedAt,
            "durationMs" to started.elapsedNow().inWholeMilliseconds,
            "sdk" to sdk,
            "device" to device,
            "hardware" to hardwareFacts,
            "results" to Json.Arr(results.toList()),
        )

        for (model in settings.models) {
            results += try {
                val path = fetch(model.asset)
                when (model.engine) {
                    BenchmarkEngine.WHISPER -> benchmarkWhisper(model, path)
                    BenchmarkEngine.LLAMA -> benchmarkLlama(model, path)
                }
            } catch (e: ModelManagerException) {
                progress("${model.id}: download failed: $e")
                Json.obj("model" to modelJson(model), "status" to "download_failed", "error" to e.toString())
            }
            if (results.size < settings.models.size) onPartial(report(complete = false))
        }
        return report(complete = true)
    }

    private suspend fun fetch(asset: BenchmarkAsset): String {
        val fs = defaultModelFileSystem()
        fs.createDirectories(settings.cacheDirectory)
        val destination = settings.cacheDirectory.trimEnd('/') + "/" + asset.fileName
        val mark = clock.markNow()
        progress("${asset.id}: fetching ${asset.url}")
        val _ = downloader.downloadTo(
            DownloadRequest(
                url = asset.url,
                destination = destination,
                expectedSha256 = asset.sha256,
                expectedSizeBytes = asset.sizeBytes,
            ),
        )
        progress("${asset.id}: ready in ${mark.elapsedNow().inWholeMilliseconds} ms ($destination)")
        return destination
    }

    // -----------------------------------------------------------------------------------------------------------------
    // Whisper
    // -----------------------------------------------------------------------------------------------------------------

    private suspend fun benchmarkWhisper(model: BenchmarkModel, path: String): Json {
        val audio = parseWav(readFile(fetch(BenchmarkAssets.JFK_WAV)))
        // No NPU_COREML candidate: Core ML needs a converted encoder (`*-encoder.mlmodelc`) next to the model, which the
        // pinned assets do not include, and whisper then runs on Metal (reported as `substituted`, not as Core ML).
        val backends = KggmlRuntime.availableBackends() - ComputeBackend.NPU_COREML
        val candidates = candidateConfigs(settings.suite, sweepHardware(backends - settings.skippedBackends))

        var referenceText: String? = null
        var referenceMs: Double? = null
        val runs = candidates.map { config ->
            val budget = runBudgetMillis(referenceMs)
            measure(model, config) {
                val loadMark = clock.markNow()
                WhisperEngine(path, config, WhisperEngineOptions(allowBackendFallback = false)).use { engine ->
                    val loadMs = loadMark.elapsedNow().inWholeMilliseconds
                    repeat(settings.suite.warmups) {
                        val _ = withinBudget(budget) { engine.transcribe(audio.samples, audio.sampleRate, audio.channels) }
                    }
                    val times = mutableListOf<Double>()
                    val texts = mutableListOf<String>()
                    repeat(settings.suite.repetitions) {
                        val mark = clock.markNow()
                        texts += withinBudget(budget) { engine.transcribe(audio.samples, audio.sampleRate, audio.channels) }.text
                        times += mark.elapsedNow().inWholeMicroseconds / 1000.0
                    }
                    // Only a successful CPU run becomes the reference: a GPU result must never be checked against itself.
                    val isReference = referenceText == null && isCpuRun(config, engine.activeBackend)
                    if (isReference) {
                        referenceText = texts.first()
                        referenceMs = Summary.of(times)?.median
                    }
                    // Every timed repetition is checked: one wrong output in N must not pass as correct.
                    val wers = referenceText?.let { reference -> texts.map { wordErrorRate(reference, it) } }
                    val wer = wers?.maxOrNull()
                    val text = wers?.let { texts[it.indexOf(wer)] } ?: texts.last()
                    val verdict = wers?.let { worst(it.map(::whisperVerdict)) }
                    // A reference must agree with itself: one whose repetitions differ is no reference (its status
                    // shows the disagreement) and the next CPU run is tried instead.
                    val keptReference = isReference && verdict == Verdict.OK
                    if (isReference && !keptReference) {
                        referenceText = null
                        referenceMs = null
                    }
                    Measured(
                        activeBackend = engine.activeBackend,
                        usesGpu = engine.usesGpu,
                        loadMs = loadMs,
                        metrics = mapOf(
                            "transcribeMs" to Summary.of(times),
                            "realTimeFactor" to Summary.of(times.map { it / audio.durationMs }),
                        ),
                        correctness = Json.obj(
                            "isReference" to keptReference,
                            "wordErrorRate" to wer,
                            "verdict" to verdict,
                            "text" to text.trim(),
                        ),
                        verdict = verdict,
                    )
                }
            }
        }
        return Json.obj("model" to modelJson(model), "status" to "measured", "audioMs" to audio.durationMs, "runs" to runs)
    }

    // -----------------------------------------------------------------------------------------------------------------
    // llama
    // -----------------------------------------------------------------------------------------------------------------

    private suspend fun benchmarkLlama(model: BenchmarkModel, path: String): Json {
        val backends = KggmlRuntime.availableBackends() - ComputeBackend.NPU_COREML - settings.skippedBackends
        val candidates = candidateConfigs(settings.suite, sweepHardware(backends))
        val generation = GenerationOptions.GREEDY.copy(maxTokens = settings.suite.generatedTokens, reusePromptCache = false)
        var referenceDistribution: ReferenceDistribution? = null
        var referenceMs: Double? = null

        val runs = candidates.map { config ->
            val budget = runBudgetMillis(referenceMs)
            measure(model, config) {
                val loadMark = clock.markNow()
                LlamaEngine(
                    modelPath = path,
                    backendConfig = config,
                    contextConfig = LlamaContextConfig(contextLength = LLAMA_CONTEXT),
                    options = LlamaEngineOptions(allowBackendFallback = false),
                ).use { engine ->
                    val loadMs = loadMark.elapsedNow().inWholeMilliseconds
                    val promptTokens = engine.tokenize(LLAMA_PROMPT, addSpecial = true).size
                    repeat(settings.suite.warmups) { val _ = withinBudget(budget) { generate(engine, generation) } }
                    val samples = List(settings.suite.repetitions) { withinBudget(budget) { generate(engine, generation) } }
                    // Only a successful CPU run becomes the reference: a GPU result must never be checked against itself.
                    val isReference = referenceDistribution == null && isCpuRun(config, engine.activeBackend)
                    // The reference run records its own distribution at every step first (#347).
                    val distribution = if (isReference) {
                        withinBudget(budget) { referenceDistribution(engine, LLAMA_PROMPT, samples.first().tokens, generation.maxTokens) }
                    } else {
                        referenceDistribution
                    }
                    val reference = distribution?.reference
                    val outputs = samples.map(Generation::tokens)
                    // The verdict comes from teacher forcing on the reference's tokens (#344, scored: #347), and the
                    // repetitions.
                    val forced = distribution?.let { withinBudget(budget) { teacherForce(engine, it) } }
                    val checks = llamaChecks(reference, outputs, forced)
                    val last = checks.freeRun?.let { samples[it.index] } ?: samples.last()
                    val verdict = checks.verdict
                    // A reference must agree with itself (as for whisper): otherwise the next CPU run is tried. It is
                    // only kept once every check passed, so a run that throws on the way leaves no reference behind.
                    val keptReference = isReference && verdict == Verdict.OK
                    if (keptReference) {
                        referenceDistribution = distribution
                        referenceMs = Summary.of(samples.map { it.totalMs })?.median
                    }
                    Measured(
                        activeBackend = engine.activeBackend,
                        usesGpu = engine.usesGpu,
                        loadMs = loadMs,
                        metrics = mapOf(
                            "timeToFirstTokenMs" to Summary.of(samples.map { it.firstTokenMs }),
                            "promptTokensPerSecond" to Summary.of(samples.map { promptTokens / (it.firstTokenMs / 1000.0) }),
                            "generationTokensPerSecond" to Summary.of(samples.mapNotNull { it.decodeTokensPerSecond }),
                            "totalMs" to Summary.of(samples.map { it.totalMs }),
                        ),
                        correctness = llamaCorrectness(
                            isReference = keptReference,
                            promptTokens = promptTokens,
                            generatedTokens = last.tokens.size,
                            text = last.text,
                            checks = checks,
                        ),
                        verdict = verdict,
                    )
                }
            }
        }
        return Json.obj("model" to modelJson(model), "status" to "measured", "runs" to runs)
    }

    private class Generation(
        val firstTokenMs: Double,
        val totalMs: Double,
        val decodeTokensPerSecond: Double?,
        val tokens: IntArray,
        val text: String,
    )

    private suspend fun generate(engine: LlamaEngine, options: GenerationOptions): Generation {
        val start = clock.markNow()
        var firstTokenUs = -1L
        var lastTokenUs = -1L
        val tokens = mutableListOf<Int>()
        val text = StringBuilder()
        engine.generate(LLAMA_PROMPT, options).collect { event ->
            when (event) {
                is TokenEvent.Token -> {
                    val now = start.elapsedNow().inWholeMicroseconds
                    if (firstTokenUs < 0) firstTokenUs = now
                    lastTokenUs = now
                    tokens += event.tokenId
                    val _ = text.append(event.text) // StringBuilder.append returns the builder itself.
                }
                is TokenEvent.Error -> throw event.exception
                is TokenEvent.Completed -> Unit
            }
        }
        val totalUs = start.elapsedNow().inWholeMicroseconds
        val decodeRate = if (tokens.size > 1 && lastTokenUs > firstTokenUs) {
            (tokens.size - 1) / ((lastTokenUs - firstTokenUs) / 1_000_000.0)
        } else {
            null
        }
        return Generation(
            firstTokenMs = (if (firstTokenUs < 0) totalUs else firstTokenUs) / 1000.0,
            totalMs = totalUs / 1000.0,
            decodeTokensPerSecond = decodeRate,
            tokens = tokens.toIntArray(),
            text = text.toString(),
        )
    }

    // -----------------------------------------------------------------------------------------------------------------
    // Shared
    // -----------------------------------------------------------------------------------------------------------------

    private class Measured(
        val activeBackend: ComputeBackend,
        val usesGpu: Boolean,
        val loadMs: Long,
        val metrics: Map<String, Summary?>,
        val correctness: Json,
        /** `null` when no CPU reference exists to compare with (every CPU candidate failed). */
        val verdict: Verdict?,
    )

    /** Runs [block] for [config] and turns its outcome (or failure) into a report entry. */
    private suspend fun measure(model: BenchmarkModel, config: BackendConfig, block: suspend () -> Measured): Json {
        val label = "${model.id} ${describe(config)}"
        // Logged before the run: a backend that aborts the process is then attributable from the log alone.
        progress("$label: measuring")
        val thermalBefore = BenchmarkPlatform.thermalState()
        val mark = clock.markNow()
        val entry = try {
            val m = block()
            // A run on another backend than requested (e.g. whisper's Core ML request running on Metal) measures that
            // other backend: it is reported, but never credited to the requested one.
            val status = when {
                m.activeBackend != config.backend -> "substituted"
                // No successful CPU run to compare with: measured, but never eligible as a default.
                m.verdict == null -> "unverified"
                else -> m.verdict.name.lowercase()
            }
            progress("$label: ${status.uppercase()} on ${m.activeBackend} — " + headline(m.metrics))
            Json.obj(
                "config" to configJson(config),
                "status" to status,
                "activeBackend" to m.activeBackend,
                "usesGpu" to m.usesGpu,
                "loadMs" to m.loadMs,
                "metrics" to Json.Obj(m.metrics.mapNotNull { (k, v) -> v?.let { k to it.toJson() } }),
                "correctness" to m.correctness,
            )
        } catch (e: TooSlowException) {
            // Cancelled through the engine's native abort: one pathological configuration (e.g. every core of a
            // big.LITTLE SoC, ~250x slower on a Pixel 5) must not use up the device's time limit.
            progress("$label: too slow (${e.message})")
            Json.obj("config" to configJson(config), "status" to "too_slow", "error" to e.message)
        } catch (e: BackendUnavailableException) {
            progress("$label: unavailable (${e.message})")
            Json.obj("config" to configJson(config), "status" to "unavailable", "error" to e.message)
        } catch (e: InferenceException) {
            // A backend that loads but fails to run (driver bug, unsupported op) is a result, not a harness failure.
            progress("$label: FAILED $e")
            Json.obj("config" to configJson(config), "status" to "error", "error" to e.toString())
        }
        val elapsed = mark.elapsedNow().inWholeMilliseconds
        if (settings.suite.cooldownMillis > 0) delay(settings.suite.cooldownMillis)
        return Json.Obj(
            entry.fields + listOf(
                "wallMs" to Json.of(elapsed),
                "thermalBefore" to Json.of(thermalBefore),
                "thermalAfter" to Json.of(BenchmarkPlatform.thermalState()),
            ),
        )
    }

    /**
     * The longest one timed run may take: [REFERENCE_BUDGET_MS] for the CPU reference, then [SLOWDOWN_LIMIT] times the
     * reference's median, at least [MIN_BUDGET_MS].
     */
    private fun runBudgetMillis(referenceMs: Double?): Long =
        referenceMs?.let { maxOf(MIN_BUDGET_MS, (it * SLOWDOWN_LIMIT).toLong()) } ?: REFERENCE_BUDGET_MS

    /** Runs [block], cancelling it (native abort) and throwing [TooSlowException] after [budgetMs]. */
    private suspend fun <T> withinBudget(budgetMs: Long, block: suspend () -> T): T =
        withTimeoutOrNull(budgetMs.milliseconds) { block() } ?: throw TooSlowException(budgetMs)

    private class TooSlowException(budgetMs: Long) : Exception("one run exceeded the $budgetMs ms budget")

    private fun sweepHardware(backends: Set<ComputeBackend>) = SweepHardware(
        backends = backends,
        recommendedThreads = KggmlRuntime.recommendedThreadCount(),
        hardwareThreads = KggmlRuntime.hardwareThreadCount(),
    )

    private fun readFile(path: String): ByteArray = defaultModelFileSystem().openRead(path).use { source ->
        val size = source.size
        require(size in 0..Int.MAX_VALUE) { "$path: unsupported size $size" }
        val bytes = ByteArray(size.toInt())
        var offset = 0
        while (offset < bytes.size) {
            val n = source.read(offset.toLong(), bytes, offset, bytes.size - offset)
            check(n > 0) { "$path: unexpected end of file at $offset" }
            offset += n
        }
        bytes
    }

    private fun progress(message: String) = BenchmarkPlatform.log("${ResultEmitter.PROGRESS_PREFIX} $message")

    companion object {
        /** Characters of generated text kept in a llama run's correctness block. */
        const val LLAMA_TEXT_CHARS: Int = 400

        /** Time budget of one timed run of the CPU reference. */
        const val REFERENCE_BUDGET_MS: Long = 300_000

        /** A configuration more than this many times slower than the CPU reference is cut short as `too_slow`. */
        const val SLOWDOWN_LIMIT: Int = 10

        /** Smallest time budget of one timed run (short references are noisy). */
        const val MIN_BUDGET_MS: Long = 30_000

        /** llama context length: the prompt plus the longest generation of any suite. */
        const val LLAMA_CONTEXT: Int = 1024

        /**
         * A fixed ~200-token prompt (the same on every device), long enough that prompt processing is measurable.
         */
        val LLAMA_PROMPT: String = buildString {
            append("The following is a short report about the history of lighthouses on a rocky northern coast. ")
            repeat(4) { i ->
                append("Section ${i + 1}: Keepers lived in small stone houses next to the towers, trimmed the wicks ")
                append("every few hours through the night, and wrote the weather, passing ships and any repairs into ")
                append("a logbook that was inspected by the district superintendent once a year. ")
            }
            append("Summarize the report in a few sentences:")
        }

        internal fun describe(config: BackendConfig): String =
            "${config.backend} threads=${if (config.cpuThreads == BackendConfig.AUTO_THREADS) "auto" else config.cpuThreads} " +
                "fa=${config.useFlashAttention ?: "default"}"

        private fun configJson(config: BackendConfig) = Json.obj(
            "backend" to config.backend,
            "gpuLayers" to config.gpuLayers,
            "cpuThreads" to config.cpuThreads,
            "useFlashAttention" to config.useFlashAttention,
        )

        private fun modelJson(model: BenchmarkModel) = Json.obj(
            "id" to model.id,
            "engine" to model.engine,
            "family" to model.family,
            "quantization" to model.quantization,
            "sizeBytes" to model.asset.sizeBytes,
            "sha256" to model.asset.sha256,
        )

        private fun headline(metrics: Map<String, Summary?>): String =
            metrics.entries.mapNotNull { (k, v) -> v?.let { "$k=${Json.Num(it.median).encode()}" } }.joinToString(", ")
    }
}

/** What a llama run was checked with: the reference, its timed outputs, and the checks of #344. */
private class LlamaChecks(
    val reference: IntArray?,
    val outputs: List<IntArray>,
    val freeRun: LlamaCheck?,
    val repetitions: LlamaCheck,
    val forced: TeacherForcing?,
    val verdict: Verdict?,
)

/**
 * Checks a llama run's timed [outputs]: every one against the first (an intermittently wrong output fails) and,
 * free-running, against the [reference] (the worst one is reported); the verdict also takes the teacher-forced
 * result [forced] (#344). No verdict without a reference.
 */
private fun llamaChecks(reference: IntArray?, outputs: List<IntArray>, forced: TeacherForcing?): LlamaChecks {
    // BenchmarkSuite.repetitions is at least 1.
    val repetitions = worstLlamaCheck(outputs.first(), outputs) ?: error("no timed repetitions")
    val freeRun = reference?.let { worstLlamaCheck(it, outputs) }
    val verdict = freeRun?.let {
        llamaRunVerdict(forced?.let(::teacherForcedVerdict), repetitions.verdict, it.verdict, forced?.missedEnd == true)
    }
    return LlamaChecks(reference, outputs, freeRun, repetitions, forced, verdict)
}

/** The correctness block of a llama run (#344: teacher forcing, the repetitions and the free-running check). */
private fun llamaCorrectness(
    isReference: Boolean,
    promptTokens: Int,
    generatedTokens: Int,
    text: String,
    checks: LlamaChecks,
): Json = with(checks) {
    Json.obj(
        "isReference" to isReference,
        "promptTokens" to promptTokens,
        "generatedTokens" to generatedTokens,
        "referenceTokens" to reference?.size,
        "matchingPrefixTokens" to freeRun?.matchingPrefix,
        // The repetitions against the first one: its length, the worst one's length and shared prefix.
        "repetitionReferenceTokens" to outputs.first().size,
        "repetitionTokens" to outputs[repetitions.index].size,
        "repetitionMatchingPrefixTokens" to repetitions.matchingPrefix,
        "teacherForcedSteps" to forced?.steps,
        "teacherForcedScoredSteps" to forced?.scored,
        "teacherForcedAgreedSteps" to forced?.agreed,
        "teacherForcedAgreement" to forced?.agreement,
        "teacherForcedDisagreements" to forced?.disagreements,
        "teacherForcedMissedEnd" to forced?.missedEnd,
        // The distribution measures of #347 (KL divergence from the reference, top-k approximation; perplexity of the
        // reference's tokens), per step and summarized.
        "teacherForcedMeanKlDivergence" to forced?.meanKlDivergence,
        "teacherForcedMaxKlDivergence" to forced?.maxKlDivergence,
        "teacherForcedMaxKlDivergenceStep" to forced?.maxKlDivergenceStep,
        "teacherForcedKlDivergences" to forced?.klDivergences?.takeIf { it.isNotEmpty() },
        "teacherForcedReferencePerplexity" to forced?.referencePerplexity,
        "teacherForcedPerplexity" to forced?.perplexity,
        "teacherForcedPerplexityChange" to forced?.perplexityChange,
        "verdict" to verdict,
        // Enough to see what went wrong (#311, #312) without bloating the report.
        "text" to text.take(BenchmarkRunner.LLAMA_TEXT_CHARS),
    )
}

/** A run that measured the CPU as requested, and so may serve as the reference. */
private fun isCpuRun(config: BackendConfig, active: ComputeBackend): Boolean =
    config.backend == ComputeBackend.CPU_ONLY && active == ComputeBackend.CPU_ONLY

/** The device's compute facts: thread counts and every backend the runtime knows. */
private fun hardwareJson(): Json = Json.obj(
    "recommendedThreads" to KggmlRuntime.recommendedThreadCount(),
    "hardwareThreads" to KggmlRuntime.hardwareThreadCount(),
    "backends" to KggmlRuntime.backends().map {
        Json.obj(
            "backend" to it.backend,
            "name" to it.name,
            "compiled" to it.compiled,
            "available" to it.available,
            "deviceCount" to it.deviceCount,
        )
    },
)

/**
 * What was measured: Kggml's versions and every upstream pin (ggml, llama.cpp, whisper.cpp), so a profile can say
 * exactly which build it came from. An engine's fields are null when its library is missing (its results say why).
 */
private fun sdkJson(): Json {
    val runtime = KggmlRuntime.info()
    val llama = runCatching { LlamaEngine.nativeInfo() }.getOrNull()
    val whisper = runCatching { WhisperEngine.nativeInfo() }.getOrNull()
    return Json.obj(
        "runtimeVersion" to runtime.runtimeVersion,
        "ggmlVersion" to runtime.ggmlVersion,
        "ggmlCommit" to runtime.ggmlCommit,
        "cpuBackendVariant" to runtime.cpuBackendVariant,
        "hasCoreMl" to runtime.hasCoreMl,
        "llamaVersion" to llama?.moduleVersion,
        "llamaCppVersion" to llama?.llamaCppVersion,
        "llamaCppCommit" to llama?.llamaCppCommit,
        "whisperVersion" to whisper?.moduleVersion,
        "whisperCppVersion" to whisper?.whisperCppVersion,
        "whisperCppCommit" to whisper?.whisperCppCommit,
    )
}
