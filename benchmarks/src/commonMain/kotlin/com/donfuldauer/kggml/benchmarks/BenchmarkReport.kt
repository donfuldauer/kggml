package com.donfuldauer.kggml.benchmarks

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonPrimitive

/**
 * One scenario's report as the benchmark process writes it (`schemaVersion` 1). `scripts/ci/benchmark.py` adds the
 * host, commit, timestamp, trigger and the process's peak RSS, and collects the scenarios into one `report.json`.
 *
 * The report never contains an absolute path: models are named by the scenario id, natives by their commit.
 */
@Serializable
internal data class BenchmarkReport(
    val schemaVersion: Int,
    /** `RuntimeInfo.runtimeVersion` (Kggml's version), `unknown` when the runtime could not be loaded. */
    val kggmlVersion: String,
    val runtime: RuntimeSection,
    val scenario: ScenarioResult,
) {
    internal companion object {
        /** The result format's version; a breaking change to it raises the number. */
        const val SCHEMA_VERSION: Int = 1

        /** Placeholder for a version or commit the runtime could not report. */
        const val UNKNOWN: String = "unknown"
    }
}

/** The native runtime that was measured. */
@Serializable
internal data class RuntimeSection(
    val ggmlCommit: String,
    /** The CPU backend variant the runtime loaded (Android / iOS variants), `null` for the single host build. */
    val cpuBackendVariant: String?,
)

/** The outcome of one scenario. [error] is only set (and only written) when [status] is [ScenarioStatus.FAILED]. */
@Serializable
internal data class ScenarioResult(
    val id: String,
    val model: String,
    val status: ScenarioStatus,
    val backend: BackendSection,
    val metrics: Map<String, MetricSummary>,
    val details: Map<String, JsonPrimitive>,
    val error: String? = null,
)

/** The backend that was asked for and what the engine actually ran on. */
@Serializable
internal data class BackendSection(
    /** The requested `ComputeBackend` name. */
    val requested: String,
    /** The engine's active backend, or [requested] where there is no engine (noop) or it never loaded. */
    val active: String,
    /** CPU threads the engine resolved. */
    val threads: Int,
    /** Resolved flash attention, `null` when the engine leaves it to the native library's automatic choice. */
    val flashAttention: Boolean?,
)

/** How a scenario ended. */
@Serializable
internal enum class ScenarioStatus {
    /** Every repetition ran; the metrics are comparable. */
    @SerialName("ok")
    OK,

    /** It ran, but its workload changed (e.g. too few generated tokens): reported, never compared. */
    @SerialName("invalid")
    INVALID,

    /** It did not run to the end; `error` says why. */
    @SerialName("failed")
    FAILED,
}

/** The JSON encoding of the reports: explicit `null`s, defaults (only `error`) omitted. */
internal val BenchmarkJson: Json = Json {
    prettyPrint = true
    encodeDefaults = false
}
