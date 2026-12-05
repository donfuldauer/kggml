package com.donfuldauer.kggml.testing

import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.runtime.BackendDiagnostics

/**
 * Deterministic [BackendDiagnostics] for the engines' `backendFallbackReason` / `activeDeviceName` tests (#244): the
 * runtime's unavailable [reasons], the [accelerators] an `AUTO` request could not use, the GPU [devices] per backend,
 * and every [logged] line. The maps are read on the engines' threads: set them before the engine loads.
 */
public class FakeBackendDiagnostics(
    public var reasons: Map<ComputeBackend, String> = emptyMap(),
    public var accelerators: List<ComputeBackend> = emptyList(),
    public var devices: Map<ComputeBackend, List<String>> = emptyMap(),
) : BackendDiagnostics {
    private val log = ConcurrentLog<String>()

    /** Every [log] line, in order (written from the engines' threads). */
    public val logged: List<String> get() = log.items

    override fun unavailableReason(backend: ComputeBackend): String? = reasons[backend]

    override fun unavailableAccelerators(): List<ComputeBackend> = accelerators

    override fun deviceName(backend: ComputeBackend, index: Int): String? = devices[backend]?.getOrNull(index)

    override fun log(message: String) {
        log.add(message)
    }
}
