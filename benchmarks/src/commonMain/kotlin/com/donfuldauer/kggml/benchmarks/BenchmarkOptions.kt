package com.donfuldauer.kggml.benchmarks

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend

/** The engine a scenario drives. */
internal enum class BenchmarkEngine(val id: String) {
    NOOP("noop"),
    WHISPER("whisper"),
    LLAMA("llama"),
    DIFFUSION("diffusion"),

    /** `TranscribeEngine` (transcribe.cpp, Moonshine streaming, #402). */
    TRANSCRIBE("transcribe"),

    /** `SpeechSynthesizer` of `kggml-llama-multimodal` (text-to-speech, #414). */
    SPEECH("speech"),
}

/**
 * What a speech scenario runs: [BenchmarkEngine.WHISPER] (#399) or [BenchmarkEngine.TRANSCRIBE] (#402, which has no
 * encoder window and takes [TRANSCRIBE] and [STREAM] only).
 */
internal enum class WhisperWorkload(val id: String) {
    /** `transcribe` of the whole clip. */
    TRANSCRIBE("transcribe"),

    /**
     * `transcribeStream` of the clip: Whisper encodes the full 30 s window per turn; the transcribe engine feeds one
     * native stream.
     */
    STREAM("stream"),

    /** As [STREAM], with `WhisperEncoderWindow.FitAudio`: each turn encodes a window fitted to its audio. */
    STREAM_FIT_AUDIO("stream-fit-audio"),
}

/** What a [BenchmarkEngine.LLAMA] scenario runs (#299). */
internal enum class LlamaWorkload(val id: String) {
    /** `LlamaEngine.generate` of the benchmark prompt (the regression scenario). */
    GENERATE("generate"),

    /**
     * The same prompt on an engine without and on one with the [BenchmarkOptions.draft] model (speculative decoding),
     * greedy and sampled: report-only, never judged by the regression comparison.
     */
    SPECULATIVE("speculative"),

    /** The same texts through `LlamaEngine.embed(text)` one by one and through `embed(texts)` in batches (#417). */
    EMBEDDINGS("embeddings"),

    /** The same prompts through `LlamaEngine.generate` one by one and through one `generateBatch` call (#421). */
    PARALLEL("parallel"),

    /** The same prompts on engines that share one `LlamaModel`, all at the same time, against one engine alone (#415). */
    SHARED("shared"),
}

/** What a [BenchmarkEngine.DIFFUSION] scenario runs. */
internal enum class DiffusionWorkload(val id: String) {
    /** `DiffusionEngine.generateImage` with one step (the regression scenario). */
    GENERATE("generate"),

    /** The same image without and with every step cache the model supports (#423): report-only. */
    STEP_CACHE("step-cache"),
}

/**
 * One benchmark process's options: the command line of `BenchmarkMain` (`--name value`) and the Android
 * instrumentation arguments (`kggml.bench.<name>`) share these names and rules.
 *
 * @property scenarioId free-form id echoed into the report (`whisper-tiny-en-q8`, ...); it also names the model.
 * @property engine the engine to drive.
 * @property model the model file (not for [BenchmarkEngine.NOOP]).
 * @property audio the 16 kHz mono 16-bit WAV file ([BenchmarkEngine.WHISPER] and [BenchmarkEngine.TRANSCRIBE] only).
 * @property workload what a [BenchmarkEngine.WHISPER] or [BenchmarkEngine.TRANSCRIBE] scenario runs
 *   ([WhisperWorkload.TRANSCRIBE] by default).
 * @property llamaWorkload what a [BenchmarkEngine.LLAMA] scenario runs ([LlamaWorkload.GENERATE] by default).
 * @property diffusionWorkload what a [BenchmarkEngine.DIFFUSION] scenario runs ([DiffusionWorkload.GENERATE] by default).
 * @property clipL the CLIP-L text encoder of a [BenchmarkEngine.DIFFUSION] model file without one (SD 3.5); optional.
 * @property clipG the CLIP-G text encoder, like [clipL].
 * @property draft the draft model file of [LlamaWorkload.SPECULATIVE] (required there, rejected elsewhere).
 * @property projector the projector file of a [BenchmarkEngine.SPEECH] scenario (required there, rejected elsewhere).
 * @property backend the requested compute backend.
 * @property threads CPU threads, `0` for [BackendConfig.AUTO_THREADS].
 * @property repetitions measured repetitions on one engine.
 * @property warmup unmeasured repetitions before them.
 * @property loadRepetitions separate engine opens whose load time is measured.
 * @property out the report file (a path on the JVM, a file name under `files/kggml-bench/` on Android).
 */
internal data class BenchmarkOptions(
    val scenarioId: String,
    val engine: BenchmarkEngine,
    val model: String?,
    val audio: String?,
    val workload: WhisperWorkload = WhisperWorkload.TRANSCRIBE,
    val llamaWorkload: LlamaWorkload = LlamaWorkload.GENERATE,
    val diffusionWorkload: DiffusionWorkload = DiffusionWorkload.GENERATE,
    val clipL: String? = null,
    val clipG: String? = null,
    val draft: String? = null,
    val projector: String? = null,
    val backend: ComputeBackend,
    val threads: Int,
    val repetitions: Int,
    val warmup: Int,
    val loadRepetitions: Int,
    val out: String?,
) {
    /** The engine configuration of every open: [backend], no GPU layers on the CPU, [threads]. */
    val backendConfig: BackendConfig
        get() = BackendConfig(
            backend = backend,
            gpuLayers = if (backend == ComputeBackend.CPU_ONLY) 0 else BackendConfig.ALL_GPU_LAYERS,
            cpuThreads = if (threads == 0) BackendConfig.AUTO_THREADS else threads,
        )

    internal companion object {
        const val SCENARIO = "scenario"
        const val ENGINE = "engine"
        const val MODEL = "model"
        const val AUDIO = "audio"
        const val WORKLOAD = "workload"
        const val CLIP_L = "clip-l"
        const val CLIP_G = "clip-g"
        const val DRAFT = "draft"
        const val PROJECTOR = "projector"
        const val BACKEND = "backend"
        const val THREADS = "threads"
        const val REPETITIONS = "repetitions"
        const val WARMUP = "warmup"
        const val LOAD_REPETITIONS = "load-repetitions"
        const val OUT = "out"

        /** Every option name. */
        val NAMES: Set<String> = setOf(
            SCENARIO, ENGINE, MODEL, AUDIO, WORKLOAD, CLIP_L, CLIP_G, DRAFT, PROJECTOR, BACKEND, THREADS, REPETITIONS, WARMUP,
            LOAD_REPETITIONS, OUT,
        )

        private const val DEFAULT_REPETITIONS = 5
        private const val DEFAULT_WARMUP = 1
        private const val DEFAULT_LOAD_REPETITIONS = 3

        /** One line per option, for the command line's usage message. */
        val USAGE: String = """
            |Options (all --name value):
            |  --scenario <id>            scenario id echoed into the report (required)
            |  --engine <e>               noop | whisper | llama | diffusion | transcribe | speech (required)
            |  --model <path>             model file (every engine but noop)
            |  --audio <path>             16 kHz mono 16-bit PCM WAV (whisper, transcribe)
            |  --workload <w>             whisper: transcribe | stream | stream-fit-audio (default transcribe);
            |                             transcribe: transcribe | stream (default transcribe);
            |                             llama: generate | speculative | embeddings | parallel | shared
            |                             (default generate);
            |                             diffusion: generate | step-cache (default generate)
            |  --clip-l <path>            CLIP-L text encoder file (diffusion, --workload step-cache only)
            |  --clip-g <path>            CLIP-G text encoder file (diffusion, --workload step-cache only)
            |  --draft <path>             draft model file (llama, --workload speculative only)
            |  --projector <path>         projector file (speech only)
            |  --backend <name>           ComputeBackend name (default CPU_ONLY)
            |  --threads <n>              CPU threads, 0 = automatic (default 0)
            |  --repetitions <n>          measured repetitions (default $DEFAULT_REPETITIONS)
            |  --warmup <n>               warm-up repetitions (default $DEFAULT_WARMUP)
            |  --load-repetitions <n>     measured engine opens (default $DEFAULT_LOAD_REPETITIONS)
            |  --out <file>               report file (required)
        """.trimMargin()

        /**
         * Splits `--name value` pairs.
         *
         * @throws IllegalArgumentException for an unknown or repeated option, or one without a value.
         */
        fun parseCommandLine(args: Array<String>): Map<String, String> {
            require(args.size % 2 == 0) { "expected --name value pairs, got ${args.size} arguments" }
            val values = linkedMapOf<String, String>()
            for (i in args.indices step 2) {
                val flag = args[i]
                require(flag.startsWith("--")) { "expected an option, got '$flag'" }
                val name = flag.removePrefix("--")
                require(name in NAMES) { "unknown option $flag" }
                require(values.put(name, args[i + 1]) == null) { "option $flag given twice" }
            }
            return values
        }

        /**
         * Validates [values] (option name to value) into options.
         *
         * @throws IllegalArgumentException for a missing, unknown or invalid value.
         */
        fun from(values: Map<String, String>): BenchmarkOptions {
            val unknown = values.keys - NAMES
            require(unknown.isEmpty()) { "unknown options: ${unknown.sorted().joinToString()}" }
            val scenario = requireNotNull(values[SCENARIO]?.takeIf(String::isNotBlank)) { "--$SCENARIO is required" }
            val engineName = requireNotNull(values[ENGINE]) { "--$ENGINE is required" }
            val engine = requireNotNull(BenchmarkEngine.entries.firstOrNull { it.id == engineName }) {
                "unknown engine '$engineName' (${BenchmarkEngine.entries.joinToString { it.id }})"
            }
            val model = values[MODEL]
            require(engine == BenchmarkEngine.NOOP || !model.isNullOrBlank()) { "--$MODEL is required for $engineName" }
            val audio = values[AUDIO]
            val speech = engine == BenchmarkEngine.WHISPER || engine == BenchmarkEngine.TRANSCRIBE
            require(!speech || !audio.isNullOrBlank()) { "--$AUDIO is required for $engineName" }
            val workloadName = values[WORKLOAD]
            val diffusionWorkload = diffusionWorkload(engine, values)
            require(workloadName == null || speech || engine == BenchmarkEngine.DIFFUSION || engine == BenchmarkEngine.LLAMA) {
                "--$WORKLOAD is only for whisper, transcribe, llama and diffusion"
            }
            val workload = workloadName?.takeIf { speech }?.let { speechWorkload(engine, it) } ?: WhisperWorkload.TRANSCRIBE
            val llamaWorkload = if (engine == BenchmarkEngine.LLAMA) llamaWorkload(workloadName) else LlamaWorkload.GENERATE
            val draft = values[DRAFT]
            val speculative = engine == BenchmarkEngine.LLAMA && llamaWorkload == LlamaWorkload.SPECULATIVE
            require(!speculative || !draft.isNullOrBlank()) { "--$DRAFT is required for --$WORKLOAD speculative" }
            require(speculative || draft == null) { "--$DRAFT is only for llama --$WORKLOAD speculative" }
            val projector = values[PROJECTOR]
            require((engine == BenchmarkEngine.SPEECH) == !projector.isNullOrBlank()) {
                "--$PROJECTOR is required for speech and only for speech"
            }
            val backendName = values[BACKEND] ?: ComputeBackend.CPU_ONLY.name
            val backend = requireNotNull(ComputeBackend.entries.firstOrNull { it.name == backendName }) {
                "unknown backend '$backendName' (${ComputeBackend.entries.joinToString()})"
            }
            return BenchmarkOptions(
                scenarioId = scenario,
                engine = engine,
                model = model,
                audio = audio,
                workload = workload,
                llamaWorkload = llamaWorkload,
                diffusionWorkload = diffusionWorkload,
                clipL = values[CLIP_L],
                clipG = values[CLIP_G],
                draft = draft,
                projector = projector,
                backend = backend,
                threads = values.int(THREADS, 0, 0..BackendConfig.MAX_CPU_THREADS),
                repetitions = values.int(REPETITIONS, DEFAULT_REPETITIONS, 1..Int.MAX_VALUE),
                warmup = values.int(WARMUP, DEFAULT_WARMUP, 0..Int.MAX_VALUE),
                loadRepetitions = values.int(LOAD_REPETITIONS, DEFAULT_LOAD_REPETITIONS, 1..Int.MAX_VALUE),
                out = values[OUT],
            )
        }

        /** The [DiffusionWorkload] of [values]; checks that only the step cache gets text encoder files. */
        private fun diffusionWorkload(engine: BenchmarkEngine, values: Map<String, String>): DiffusionWorkload {
            val name = values[WORKLOAD]?.takeIf { engine == BenchmarkEngine.DIFFUSION } ?: DiffusionWorkload.GENERATE.id
            val workload = requireNotNull(DiffusionWorkload.entries.firstOrNull { it.id == name }) {
                "unknown workload '$name' (${DiffusionWorkload.entries.joinToString { it.id }})"
            }
            require(workload == DiffusionWorkload.STEP_CACHE || (CLIP_L !in values && CLIP_G !in values)) {
                "--$CLIP_L and --$CLIP_G are only for diffusion with --$WORKLOAD ${DiffusionWorkload.STEP_CACHE.id}"
            }
            return workload
        }

        /** The [LlamaWorkload] named [name], [LlamaWorkload.GENERATE] by default. */
        private fun llamaWorkload(name: String?): LlamaWorkload {
            if (name == null) return LlamaWorkload.GENERATE
            return requireNotNull(LlamaWorkload.entries.firstOrNull { it.id == name }) {
                "unknown workload '$name' (${LlamaWorkload.entries.joinToString { it.id }})"
            }
        }

        /** The speech [WhisperWorkload] named [name] that [engine] runs (transcribe.cpp: no fitted encoder window). */
        private fun speechWorkload(engine: BenchmarkEngine, name: String): WhisperWorkload {
            val workloads = if (engine == BenchmarkEngine.TRANSCRIBE) {
                listOf(WhisperWorkload.TRANSCRIBE, WhisperWorkload.STREAM)
            } else {
                WhisperWorkload.entries
            }
            return requireNotNull(workloads.firstOrNull { it.id == name }) {
                "unknown ${engine.id} workload '$name' (${workloads.joinToString { it.id }})"
            }
        }

        private fun Map<String, String>.int(name: String, default: Int, range: IntRange): Int {
            val raw = this[name] ?: return default
            val value = requireNotNull(raw.toIntOrNull()) { "--$name must be an integer, was '$raw'" }
            require(value in range) { "--$name must be in $range, was $value" }
            return value
        }
    }
}
