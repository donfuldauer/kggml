package com.donfuldauer.kggml.runtime

import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi

/**
 * One hardware backend known to the native runtime, as reported by `kggml_runtime_get_backends()`.
 *
 * @property backend the [ComputeBackend] this entry describes (never [ComputeBackend.AUTO]).
 * @property name native display name, e.g. `"CPU"`, `"Metal"`, `"Vulkan"`, `"CoreML"`.
 * @property compiled `true` if support for this backend was compiled into the runtime build.
 * @property available `true` if the backend is usable on this device right now (compiled and a device exists).
 * @property deviceCount number of ggml devices backing this backend (always `0` for [ComputeBackend.NPU_COREML],
 *   which is a compile-time capability flag rather than a ggml device).
 */
public data class BackendInfo(
    public val backend: ComputeBackend,
    public val name: String,
    public val compiled: Boolean,
    public val available: Boolean,
    public val deviceCount: Int,
)

/**
 * Version metadata of the loaded native runtime.
 *
 * @property runtimeVersion Kggml runtime version (`VERSION_NAME` of the build without a `-SNAPSHOT` suffix: for a release,
 *   the Maven artifact version).
 * @property ggmlVersion version reported by the linked ggml, e.g. `"1.1.1"`.
 * @property ggmlCommit full 40-character upstream ggml commit SHA the runtime is pinned to (see `NOTICE`).
 * @property ggmlBuildCommit commit string compiled into ggml itself (short SHA or `"unknown"`).
 * @property hasCoreMl `true` if this build advertises the Core ML capability (iOS builds with CoreML enabled).
 * @property cpuBackendVariant the ggml CPU backend the runtime chose for this device's CPU. On Android its file name
 *   (e.g. `"libggml-cpu-android_armv8.6_1.so"` with i8mm, `"libggml-cpu-android_armv8.0_1.so"` on cores without dot
 *   product); on iOS the linked variant (`"apple_a11"` FP16, `"apple_a13"` + dot product, `"apple_a15"` + i8mm) or
 *   `"armv8.0"` on A9/A10 iPads; `null` where one CPU backend is linked into ggml (JVM desktop, macOS) or before the
 *   runtime is loaded. The environment variable `KGGML_CPU_VARIANT=<name substring>` prefers another supported variant
 *   (benchmarks).
 * @property cpuKleidiAi `true` when Arm's KleidiAI kernels run in the CPU backend: it was built with them (the arm64
 *   Android, iOS, macOS and Linux builds) and this CPU has the dot product (or SME) instructions they need, so
 *   ggml runs the matrix multiplications KleidiAI covers (Q4_0, Q4_K, Q8_0, Q6_K and F32 weights; multi-row F16
 *   ones on SME2) with them. `false` on x86_64, on ARMv8.0 cores, in a build without KleidiAI and before the runtime
 *   is loaded. Experimental (#412): reading it requires `@OptIn(ExperimentalKggmlApi::class)`; passing it to the
 *   constructor or to `copy` uses experimental API too.
 */
public data class RuntimeInfo(
    public val runtimeVersion: String,
    public val ggmlVersion: String,
    public val ggmlCommit: String,
    public val ggmlBuildCommit: String,
    public val hasCoreMl: Boolean,
    public val cpuBackendVariant: String? = null,
    @IntroducedAt("0.6.0") @property:ExperimentalKggmlApi
    public val cpuKleidiAi: Boolean = false,
)

/**
 * A reference on the process-wide native runtime obtained from [KggmlRuntime.acquire].
 *
 * The runtime stays initialized while at least one handle is open. [close] releases the reference and is
 * idempotent: only the first call has an effect, so a handle can never release more than it acquired.
 */
public class RuntimeHandle internal constructor(private val client: RuntimeClient) : AutoCloseable {
    private val closed = OnceFlag()

    /** `true` once [close] has been called. */
    public val isClosed: Boolean
        get() = closed.isSet

    /**
     * Releases this handle's runtime reference. Subsequent calls are no-ops.
     *
     * @throws com.donfuldauer.kggml.core.InferenceException if the native shutdown fails.
     */
    override fun close() {
        if (closed.trySet()) client.release()
    }
}
