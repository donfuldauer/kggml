package com.donfuldauer.kggml.benchmark

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend

/**
 * How much a benchmark run measures. Emulators / simulators and pipeline checks use [SMOKE]; real-device profiling uses
 * [STANDARD] or [FULL].
 *
 * @property models the models measured.
 * @property warmups untimed runs per configuration (first-load shader / kernel compilation, page cache).
 * @property repetitions timed runs per configuration.
 * @property sweepVariants whether the CPU thread count (performance cores, all cores, half the performance cores) and
 *   flash attention (off / on) are swept, instead of only the SDK's automatic choices.
 * @property generatedTokens llama tokens generated per timed run.
 * @property cooldownMillis pause after each configuration, to let the device cool down between measurements.
 */
enum class BenchmarkSuite(
    val models: List<BenchmarkModel>,
    val warmups: Int,
    val repetitions: Int,
    val sweepVariants: Boolean,
    val generatedTokens: Int,
    val cooldownMillis: Long,
) {
    SMOKE(
        models = listOf(BenchmarkAssets.WHISPER_TINY_EN_Q5_1, BenchmarkAssets.SMOLLM2_135M_Q4_0),
        warmups = 1,
        repetitions = 2,
        sweepVariants = false,
        generatedTokens = 32,
        cooldownMillis = 0,
    ),
    STANDARD(
        models = listOf(
            BenchmarkAssets.WHISPER_TINY_EN_Q5_1,
            BenchmarkAssets.WHISPER_BASE_EN_Q5_1,
            BenchmarkAssets.SMOLLM2_135M_Q4_0,
            BenchmarkAssets.SMOLLM2_135M_Q4_K_M,
            BenchmarkAssets.SMOLLM2_135M_Q8_0,
        ),
        warmups = 1,
        repetitions = 3,
        sweepVariants = true,
        generatedTokens = 64,
        cooldownMillis = 2_000,
    ),
    FULL(
        models = BenchmarkAssets.ALL_MODELS,
        warmups = 1,
        repetitions = 5,
        sweepVariants = true,
        generatedTokens = 128,
        cooldownMillis = 5_000,
    ),
    ;

    companion object {
        /** The suite named [name] (case-insensitive); [SMOKE] for `null` / blank. */
        fun parse(name: String?): BenchmarkSuite =
            if (name.isNullOrBlank()) {
                SMOKE
            } else {
                entries.firstOrNull { it.name.equals(name.trim(), ignoreCase = true) }
                    ?: throw IllegalArgumentException("Unknown benchmark suite '$name' (${entries.joinToString { it.name.lowercase() }})")
            }
    }
}

/**
 * Settings of one benchmark run, read from the platform's arguments ([fromArguments]).
 *
 * @property suite what to measure.
 * @property models the models actually measured: [BenchmarkSuite.models], or the `kggml.benchmark.models` filter.
 * @property cacheDirectory where models are downloaded to (reused across runs when the files verify).
 * @property skippedBackends backends never measured (`kggml.benchmark.skipBackends`): for an environment where a backend
 *   aborts the process instead of failing cleanly, e.g. Metal in the iOS simulator on GitHub's macOS runners.
 */
data class BenchmarkSettings(
    val suite: BenchmarkSuite,
    val models: List<BenchmarkModel>,
    val cacheDirectory: String,
    val skippedBackends: Set<ComputeBackend> = emptySet(),
) {
    companion object {
        /** Argument: suite name (`smoke`, `standard`, `full`). */
        const val SUITE: String = "kggml.benchmark.suite"

        /** Argument: comma-separated model ids overriding the suite's models. */
        const val MODELS: String = "kggml.benchmark.models"

        /** Argument: comma-separated [ComputeBackend] names never measured. */
        const val SKIP_BACKENDS: String = "kggml.benchmark.skipBackends"

        /** Settings from string [arguments] (instrumentation arguments, system properties or environment). */
        fun fromArguments(arguments: Map<String, String?>, cacheDirectory: String): BenchmarkSettings {
            val suite = BenchmarkSuite.parse(arguments[SUITE])
            val ids = arguments[MODELS].orEmpty().split(',').map(String::trim).filter(String::isNotEmpty)
            val models = if (ids.isEmpty()) {
                suite.models
            } else {
                ids.map { id ->
                    BenchmarkAssets.ALL_MODELS.firstOrNull { it.id == id }
                        ?: throw IllegalArgumentException(
                            "Unknown benchmark model '$id' (${BenchmarkAssets.ALL_MODELS.joinToString {
                                it.id
                            }})",
                        )
                }
            }
            val skipped = arguments[SKIP_BACKENDS].orEmpty().split(',').map(String::trim).filter(String::isNotEmpty)
                .mapTo(mutableSetOf()) { name ->
                    ComputeBackend.entries.firstOrNull { it.name.equals(name, ignoreCase = true) }
                        ?: throw IllegalArgumentException("Unknown backend '$name' (${ComputeBackend.entries.joinToString()})")
                }
            return BenchmarkSettings(suite, models, cacheDirectory, skipped)
        }
    }
}

/**
 * The hardware facts the candidate sweep depends on.
 *
 * @property backends backends available to the engine on this device ([ComputeBackend.CPU_ONLY] is added).
 * @property recommendedThreads the SDK's automatic thread count (performance cores).
 * @property hardwareThreads logical CPUs.
 */
data class SweepHardware(val backends: Set<ComputeBackend>, val recommendedThreads: Int, val hardwareThreads: Int)

/**
 * The [BackendConfig]s measured for one model (with [BackendConfig.useDeviceProfile] off, so the engine measures each
 * candidate exactly as recorded, never a device profile's settings): every available backend; for the CPU, the thread
 * variants of the suite; flash attention on / off when the suite sweeps it. GPU backends offload every layer and use the automatic thread
 * count (the CPU only feeds the GPU there). The first candidate is the CPU reference every other result is checked
 * against. When the suite sweeps flash attention, the reference runs with it on: it is the engines' default on the CPU,
 * and the more precise CPU path (ggml's flash attention kernels accumulate softmax x V in F32, while without it the
 * softmax probabilities are rounded to F16 first). With flash attention off as the reference, Qwen2.5-0.5B's runs
 * with it on were reported as `mismatch` at a near-tie greedy token where an F32 KV cache agrees with flash attention
 * on (#311).
 */
fun candidateConfigs(suite: BenchmarkSuite, hardware: SweepHardware): List<BackendConfig> {
    val threadCounts = if (suite.sweepVariants) {
        listOf(hardware.recommendedThreads, hardware.hardwareThreads, (hardware.recommendedThreads / 2).coerceAtLeast(1))
            .map { it.coerceIn(1, BackendConfig.MAX_CPU_THREADS) }
            .distinct()
    } else {
        listOf(hardware.recommendedThreads.coerceIn(1, BackendConfig.MAX_CPU_THREADS))
    }
    val flash: List<Boolean?> = if (suite.sweepVariants) listOf(true, false) else listOf(null)
    val backends = (hardware.backends - ComputeBackend.AUTO + ComputeBackend.CPU_ONLY)
        .sortedBy { if (it == ComputeBackend.CPU_ONLY) -1 else it.ordinal }

    return buildList {
        for (backend in backends) {
            for (fa in flash) {
                if (backend == ComputeBackend.CPU_ONLY) {
                    threadCounts.forEach {
                        add(
                            BackendConfig(
                                backend = backend,
                                gpuLayers = 0,
                                cpuThreads = it,
                                useFlashAttention = fa,
                                useDeviceProfile = false,
                            ),
                        )
                    }
                } else {
                    add(
                        BackendConfig(
                            backend = backend,
                            gpuLayers = BackendConfig.ALL_GPU_LAYERS,
                            useFlashAttention = fa,
                            useDeviceProfile = false,
                        ),
                    )
                }
            }
        }
    }
}
