package com.donfuldauer.kggml.core

/**
 * Runtime compute configuration passed to every engine at construction time.
 *
 * Instances are validated on construction (including via [copy]); invalid combinations throw
 * [IllegalArgumentException].
 *
 * @property backend requested compute backend; resolved by the engine with [ComputeBackend.resolve].
 * @property gpuLayers number of model layers to offload to the GPU. [ALL_GPU_LAYERS] (`-1`) offloads every
 *   layer, `0` keeps everything on the CPU. Must be `>= -1`, and must be `0` or `-1` when [backend] is
 *   [ComputeBackend.CPU_ONLY].
 * @property cpuThreads number of CPU worker threads. [AUTO_THREADS] (`-1`) lets the SDK choose (see
 *   [resolveCpuThreads]); otherwise must be in `1..`[MAX_CPU_THREADS].
 * @property useFlashAttention flash attention kernels where the engine and backend support them: `true` turns them
 *   on, `false` off, and `null` (the default) uses each engine's own default (Whisper: on; llama.cpp: its automatic
 *   choice per device; stable-diffusion.cpp: off).
 * @property useMmap memory-maps model weights instead of reading them into heap memory.
 * @property useDeviceProfile lets the engine fill the settings left on automatic ([backend] = [ComputeBackend.AUTO],
 *   [cpuThreads] = [AUTO_THREADS], [useFlashAttention] = `null`) from Kggml's measured profile for this device, when
 *   one exists (`true`, the default). Profiles come from benchmarking real devices: they only pick a configuration
 *   that produced correct output and was measurably faster than the plain automatic choice, or replace one that
 *   produced wrong output. Settings given explicitly are never changed. `false` keeps the plain automatic choices.
 */
public data class BackendConfig(
    val backend: ComputeBackend = ComputeBackend.AUTO,
    val gpuLayers: Int = ALL_GPU_LAYERS,
    val cpuThreads: Int = AUTO_THREADS,
    val useFlashAttention: Boolean? = null,
    val useMmap: Boolean = true,
    val useDeviceProfile: Boolean = true,
) {
    init {
        require(gpuLayers >= ALL_GPU_LAYERS) {
            "gpuLayers must be >= $ALL_GPU_LAYERS (use $ALL_GPU_LAYERS for all layers), was $gpuLayers"
        }
        require(cpuThreads == AUTO_THREADS || cpuThreads in 1..MAX_CPU_THREADS) {
            "cpuThreads must be $AUTO_THREADS (auto) or in 1..$MAX_CPU_THREADS, was $cpuThreads"
        }
        require(!(backend == ComputeBackend.CPU_ONLY && gpuLayers > 0)) {
            "gpuLayers must be 0 or $ALL_GPU_LAYERS when backend is CPU_ONLY, was $gpuLayers"
        }
    }

    /**
     * The number of GPU layers to request from native code once [backend] has been resolved to
     * [resolvedBackend]: always `0` for [ComputeBackend.CPU_ONLY], otherwise [gpuLayers].
     */
    public fun effectiveGpuLayers(resolvedBackend: ComputeBackend = backend): Int =
        if (resolvedBackend == ComputeBackend.CPU_ONLY) 0 else gpuLayers

    /**
     * The concrete thread count to pass to native code. Explicit values are returned unchanged;
     * [AUTO_THREADS] resolves to [availableProcessors] clamped to `1..`[MAX_AUTO_THREADS].
     */
    public fun resolveCpuThreads(availableProcessors: Int): Int =
        if (cpuThreads == AUTO_THREADS) availableProcessors.coerceIn(1, MAX_AUTO_THREADS) else cpuThreads

    /**
     * Whether to use flash attention: [useFlashAttention] when it is set, otherwise [engineDefault] (the calling
     * engine's own default).
     */
    public fun resolveFlashAttention(engineDefault: Boolean): Boolean = useFlashAttention ?: engineDefault

    /** Constants and factory functions of [BackendConfig]. */
    public companion object {
        /** Sentinel for [gpuLayers]: offload all layers. */
        public const val ALL_GPU_LAYERS: Int = -1

        /**
         * Sentinel for [cpuThreads]: choose automatically. The engines then use the runtime's performance core count
         * (`KggmlRuntime.recommendedThreadCount()`): on Android and Linux with differing per-core `cpu_capacity`
         * (phones), the cores with at least 75% of the fastest core's capacity, at most 4 of them, so a slower tier
         * is never mixed in (all 7 cores of a Tensor G6 made inference several times slower); otherwise the cores with
         * at least 90% of the highest `cpuinfo_max_freq` (per-core boost; SMT siblings counted once). Apple: the
         * performance cores; Windows: the cores of the highest efficiency class. [resolveCpuThreads] is the
         * platform-neutral fallback.
         */
        public const val AUTO_THREADS: Int = -1

        /** Upper bound accepted for an explicit [cpuThreads] value. */
        public const val MAX_CPU_THREADS: Int = 512

        /** Upper bound used when [AUTO_THREADS] is resolved (more threads rarely help memory-bound inference). */
        public const val MAX_AUTO_THREADS: Int = 8

        /** CPU-only configuration (no GPU offload). Safe for iOS background execution. */
        public val CPU: BackendConfig = BackendConfig(backend = ComputeBackend.CPU_ONLY, gpuLayers = 0)

        /**
         * Default configuration: automatic backend, all layers offloaded, automatic thread count, each engine's
         * default flash attention.
         */
        public val DEFAULT: BackendConfig = BackendConfig()
    }
}
