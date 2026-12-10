package com.donfuldauer.kggml.core

/**
 * A measured device profile's settings for one engine (see [BackendConfig.useDeviceProfile]); `null` fields leave the
 * engine's own automatic choice in place.
 *
 * @property backend the backend to use instead of [ComputeBackend.AUTO].
 * @property cpuThreads the CPU thread count to use instead of [BackendConfig.AUTO_THREADS].
 * @property useFlashAttention flash attention to use instead of the engine's default.
 * @property source where the tuning comes from, e.g. `"android:soc:SM8450"`, for logs and diagnostics.
 */
@InternalKggmlApi
public data class DeviceTuning(
    val backend: ComputeBackend? = null,
    val cpuThreads: Int? = null,
    val useFlashAttention: Boolean? = null,
    val source: String = "",
) {
    init {
        require(backend != ComputeBackend.AUTO) { "a device tuning names a concrete backend, not AUTO" }
        require(cpuThreads == null || cpuThreads in 1..BackendConfig.MAX_CPU_THREADS) {
            "cpuThreads must be in 1..${BackendConfig.MAX_CPU_THREADS}, was $cpuThreads"
        }
    }
}

/**
 * This configuration with the settings left on automatic filled from [tuning]: [BackendConfig.backend] only when it is
 * [ComputeBackend.AUTO], [BackendConfig.cpuThreads] only when it is [BackendConfig.AUTO_THREADS],
 * [BackendConfig.useFlashAttention] only when it is `null`. Unchanged when [BackendConfig.useDeviceProfile] is `false`
 * or [tuning] is `null`. GPU layers are adjusted only as [BackendConfig] requires (`0` or all layers on the CPU).
 */
@InternalKggmlApi
public fun BackendConfig.withDeviceTuning(tuning: DeviceTuning?): BackendConfig {
    if (!useDeviceProfile || tuning == null) return this
    val newBackend = if (backend == ComputeBackend.AUTO) tuning.backend ?: backend else backend
    val newThreads = if (cpuThreads == BackendConfig.AUTO_THREADS) tuning.cpuThreads ?: cpuThreads else cpuThreads
    val newFlash = useFlashAttention ?: tuning.useFlashAttention
    // CPU_ONLY accepts only 0 or all layers; an explicit partial offload keeps its GPU backend because the user chose
    // gpuLayers, so the CPU tuning is not applied then.
    val keepsPartialOffload = newBackend == ComputeBackend.CPU_ONLY && gpuLayers > 0
    return copy(
        backend = if (keepsPartialOffload) backend else newBackend,
        cpuThreads = newThreads,
        useFlashAttention = newFlash,
    )
}
