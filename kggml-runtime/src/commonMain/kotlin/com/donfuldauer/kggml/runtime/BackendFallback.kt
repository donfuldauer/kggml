package com.donfuldauer.kggml.runtime

import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InternalKggmlApi

/**
 * What the engines ask the runtime when they explain a backend fallback (#244): [KggmlRuntime] in production
 * ([Runtime]), fakes in the engines' tests.
 */
@InternalKggmlApi
public interface BackendDiagnostics {
    /** [KggmlRuntime.unavailableReason]. */
    public fun unavailableReason(backend: ComputeBackend): String?

    /**
     * The accelerated backends that are part of this build or registered by an add-on, but unavailable on this device,
     * in [ComputeBackend.AUTO_PREFERENCE_ORDER]: what an [ComputeBackend.AUTO] that ended on the CPU could have used.
     */
    public fun unavailableAccelerators(): List<ComputeBackend>

    /** [KggmlRuntime.deviceNames]`(backend)[index]`, or `null` when there is no such device. */
    public fun deviceName(backend: ComputeBackend, index: Int): String?

    /** One `kggml` warning line ([KggmlRuntime.log]). */
    public fun log(message: String)

    /** Companion holding the production instance. */
    @InternalKggmlApi
    public companion object {
        /** The diagnostics of the native runtime ([KggmlRuntime]). */
        public val Runtime: BackendDiagnostics = object : BackendDiagnostics {
            override fun unavailableReason(backend: ComputeBackend): String? = KggmlRuntime.unavailableReason(backend)

            override fun unavailableAccelerators(): List<ComputeBackend> {
                val missing = KggmlRuntime.backends().filter { it.compiled && !it.available }.map { it.backend }.toSet()
                return ComputeBackend.AUTO_PREFERENCE_ORDER.filter { it.isAccelerated && it in missing }
            }

            override fun deviceName(backend: ComputeBackend, index: Int): String? =
                KggmlRuntime.deviceNames(backend).getOrNull(index)

            override fun log(message: String) = KggmlRuntime.log(message)
        }
    }
}

/**
 * Collects why one engine load ends on another backend than the requested one and turns it into the engine's
 * `backendFallbackReason` (#244). Create one per load attempt, report each step, then call [finish] with the backend
 * the engine ended on. Diagnostics never fail a load: a runtime query that throws only loses its detail.
 *
 * @param requested the backend of the engine's `BackendConfig` (may be [ComputeBackend.AUTO]).
 * @param diagnostics where reasons and device names come from, and where the fallback is logged.
 */
@InternalKggmlApi
public class BackendFallbackTracker(
    private val requested: ComputeBackend,
    private val diagnostics: BackendDiagnostics,
) {
    private val reasons = mutableListOf<String>()

    /**
     * Records the outcome of `ComputeBackend.resolve(requested, candidates)`: the reasons of every backend of the
     * requested fallback chain that was skipped as unavailable, or, for [ComputeBackend.AUTO] that resolved to the CPU,
     * [autoPolicyReason] when the engine's AUTO policy left out an accelerator that is [available], else the reason
     * of the most preferred accelerator this device cannot use.
     */
    public fun resolved(resolved: ComputeBackend, available: Set<ComputeBackend>, autoPolicyReason: String? = null) {
        if (requested == ComputeBackend.AUTO) {
            if (resolved == ComputeBackend.CPU_ONLY) autoReason(available, autoPolicyReason)?.let { reasons += it }
        } else {
            var skipped: ComputeBackend? = requested
            while (skipped != null && skipped != resolved) {
                reasons += reasonOf(skipped)
                skipped = skipped.fallback
            }
        }
    }

    /** Why an [ComputeBackend.AUTO] request ended on the CPU, or `null` when no accelerator could have been used. */
    private fun autoReason(available: Set<ComputeBackend>, autoPolicyReason: String?): String? =
        if (autoPolicyReason != null && available.any { it.isAccelerated }) {
            autoPolicyReason
        } else {
            query { diagnostics.unavailableAccelerators() }.orEmpty().firstOrNull()?.let(::reasonOf)
        }

    /**
     * Records that loading on [backend] failed with `BACKEND_UNAVAILABLE`, with the native [message] (the bridge's
     * thread-local last error, e.g. a failed warm-up). A message that is blank or cannot be read becomes a generic one.
     */
    public fun failed(backend: ComputeBackend, message: () -> String) {
        reasons += query(message).orEmpty().ifBlank { "$backend failed to load" }
    }

    /** Records a reason the engine found itself (e.g. whisper's missing Core ML encoder model). */
    public fun note(reason: String) {
        reasons += reason
    }

    /**
     * The engine's `backendFallbackReason` for a load that ended on [active]: `null` when [active] is the requested
     * backend, or an [ComputeBackend.AUTO] request with nothing to report; otherwise the recorded reasons, joined
     * with `"; "`. A non-null reason is logged as one `kggml` line naming the requested and the used backend.
     */
    public fun finish(active: ComputeBackend): String? {
        val reason = when {
            active == requested -> null
            reasons.isNotEmpty() -> reasons.distinct().joinToString("; ")
            requested == ComputeBackend.AUTO -> null
            else -> "$requested is not available"
        }
        if (reason != null) {
            val _ = query { diagnostics.log("$requested requested, using $active: $reason") } // logging is best-effort
        }
        return reason
    }

    /** [finish] plus [activeDeviceName] of GPU device [gpuDevice], as one [BackendOutcome]. */
    public fun outcome(active: ComputeBackend, gpuDevice: Int): BackendOutcome =
        BackendOutcome(active, finish(active), activeDeviceName(active, gpuDevice, diagnostics))

    private fun reasonOf(backend: ComputeBackend): String =
        query { diagnostics.unavailableReason(backend) } ?: "$backend is not available"

    private inline fun <T> query(block: () -> T): T? = runCatching(block).getOrNull()

    /** Companion holding helpers shared by the engines. */
    @InternalKggmlApi
    public companion object {
        /**
         * The engine's `activeDeviceName`: the description of GPU device [gpuDevice] of [active] (the Metal device for
         * [ComputeBackend.NPU_COREML]), or `null` on the CPU or when the runtime cannot name it.
         */
        public fun activeDeviceName(active: ComputeBackend, gpuDevice: Int, diagnostics: BackendDiagnostics): String? {
            val device = if (active == ComputeBackend.NPU_COREML) ComputeBackend.GPU_METAL else active
            if (!device.isAccelerated) return null
            return runCatching { diagnostics.deviceName(device, gpuDevice) }.getOrNull()
        }
    }
}

/**
 * Where an engine load ended: the [backend] in use, the engine's `backendFallbackReason` ([fallbackReason]) and
 * `activeDeviceName` ([deviceName]). Built by [BackendFallbackTracker.outcome].
 */
@InternalKggmlApi
public class BackendOutcome(
    /** The backend the engine runs on. */
    public val backend: ComputeBackend,
    /** Why [backend] is not the requested backend, or `null`. */
    public val fallbackReason: String?,
    /** The GPU in use, or `null` on the CPU. */
    public val deviceName: String?,
)
