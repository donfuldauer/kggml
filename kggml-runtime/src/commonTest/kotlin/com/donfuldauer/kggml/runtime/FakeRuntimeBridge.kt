package com.donfuldauer.kggml.runtime

/**
 * Deterministic in-memory [NativeRuntimeBridge] mirroring the semantics of `kggml_runtime.cpp`:
 * reference-counted init/shutdown (shutdown at zero is an OK no-op), backends requiring init, and a
 * "last error" message that is set by failing calls and cleared by successful ones.
 */
internal class FakeRuntimeBridge(
    var backends: List<RawBackendInfo> = listOf(
        RawBackendInfo(BackendKind.CPU, compiled = true, available = true, deviceCount = 1, name = "CPU"),
        RawBackendInfo(BackendKind.METAL, compiled = false, available = false, deviceCount = 0, name = "Metal"),
        RawBackendInfo(BackendKind.VULKAN, compiled = true, available = true, deviceCount = 2, name = "Vulkan"),
        RawBackendInfo(BackendKind.COREML, compiled = false, available = false, deviceCount = 0, name = "CoreML"),
        RawBackendInfo(BackendKind.OPENCL, compiled = false, available = false, deviceCount = 0, name = "OpenCL"),
    ),
    var performanceThreads: Int = 4,
    var hardwareThreads: Int = 8,
    var cpuVariant: String = "",
    var kleidiAi: Boolean = false,
    /** `kggml_runtime_copy_backend_reason()` per native kind (missing = `""`). */
    var reasons: Map<Int, String> = mapOf(BackendKind.METAL to "Metal is not compiled into this kggml runtime"),
    /** `kggml_runtime_copy_device_name()` per native kind. */
    var deviceNames: Map<Int, List<String>> = mapOf(BackendKind.VULKAN to listOf("Adreno (TM) 730", "llvmpipe")),
) : NativeRuntimeBridge {
    var refs: Int = 0
        private set
    var initCalls: Int = 0
        private set
    var shutdownCalls: Int = 0
        private set
    var getBackendsCapacities: MutableList<Int> = mutableListOf()
        private set

    /** Status the next call to the named operation returns instead of succeeding (one-shot). */
    var failInitWith: Int? = null
    var failShutdownWith: Int? = null
    var failBackendsWith: Int? = null
    var failThreadsWith: Int? = null
    var failReasonWith: Int? = null
    var failDeviceNameWith: Int? = null

    /** Every [log] call: priority to message. */
    val logged: MutableList<Pair<Int, String>> = mutableListOf()
    var failureMessage: String = "injected failure"

    private var lastError = ""

    private fun fail(status: Int): Int {
        lastError = failureMessage
        return status
    }

    private fun ok(): Int {
        lastError = ""
        return RuntimeStatus.OK
    }

    override fun init(): Int {
        initCalls++
        failInitWith?.let {
            failInitWith = null
            return fail(it)
        }
        refs++
        return ok()
    }

    override fun shutdown(): Int {
        shutdownCalls++
        failShutdownWith?.let {
            failShutdownWith = null
            return fail(it)
        }
        if (refs > 0) refs--
        return ok()
    }

    override fun isInitialized(): Boolean = refs > 0

    override fun refCount(): Int = refs

    override fun getBackends(capacity: Int): RawBackendsResult {
        getBackendsCapacities += capacity
        failBackendsWith?.let {
            failBackendsWith = null
            return RawBackendsResult(fail(it), backends.size, emptyList())
        }
        if (refs == 0) {
            lastError = "kggml_runtime_get_backends: runtime not initialized"
            return RawBackendsResult(RuntimeStatus.NOT_INITIALIZED, 0, emptyList())
        }
        if (capacity < backends.size) {
            lastError = "buffer too small"
            return RawBackendsResult(RuntimeStatus.BUFFER_TOO_SMALL, backends.size, emptyList())
        }
        return RawBackendsResult(ok(), backends.size, backends)
    }

    override fun performanceThreadCount(): RawIntResult {
        failThreadsWith?.let {
            failThreadsWith = null
            return RawIntResult(fail(it), 0)
        }
        return RawIntResult(ok(), performanceThreads)
    }

    override fun hardwareThreadCount(): Int = hardwareThreads

    override fun backendReason(kind: Int): RawStringResult {
        failReasonWith?.let {
            failReasonWith = null
            return RawStringResult(fail(it), "")
        }
        if (refs == 0) {
            lastError = "kggml_runtime_copy_backend_reason: runtime not initialized"
            return RawStringResult(RuntimeStatus.NOT_INITIALIZED, "")
        }
        if (kind !in 0 until BackendKind.COUNT) return RawStringResult(fail(RuntimeStatus.INVALID_ARGUMENT), "")
        return RawStringResult(ok(), reasons[kind].orEmpty())
    }

    override fun deviceName(kind: Int, index: Int): RawDeviceNameResult {
        failDeviceNameWith?.let {
            failDeviceNameWith = null
            return RawDeviceNameResult(fail(it), "", deviceNames[kind].orEmpty().size)
        }
        if (refs == 0) {
            lastError = "kggml_runtime_copy_device_name: runtime not initialized"
            return RawDeviceNameResult(RuntimeStatus.NOT_INITIALIZED, "", 0)
        }
        val names = deviceNames[kind].orEmpty()
        val name = names.getOrNull(index) ?: return RawDeviceNameResult(fail(RuntimeStatus.INVALID_ARGUMENT), "", names.size)
        return RawDeviceNameResult(ok(), name, names.size)
    }

    override fun log(priority: Int, message: String) {
        logged += priority to message
    }

    override fun hasCoreMl(): Boolean = backends.any { it.kind == BackendKind.COREML && it.compiled }

    override fun cpuBackendVariant(): String = cpuVariant

    override fun cpuKleidiAiActive(): Boolean = kleidiAi

    override fun runtimeVersion(): String = "1.0.0"

    override fun ggmlVersion(): String = "1.1.1"

    override fun ggmlCommit(): String = "bb877c0c51f38c52ee2d5e41d58e3d0c20f3fed4"

    override fun ggmlBuildCommit(): String = "unknown"

    override fun statusName(status: Int): String = when (status) {
        RuntimeStatus.OK -> "KGGML_STATUS_OK"
        RuntimeStatus.OUT_OF_MEMORY -> "KGGML_STATUS_OUT_OF_MEMORY"
        RuntimeStatus.NOT_INITIALIZED -> "KGGML_STATUS_NOT_INITIALIZED"
        else -> "KGGML_STATUS_<$status>"
    }

    override fun lastError(): String = lastError
}
