package com.donfuldauer.kggml.runtime

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.DeviceTuning
import com.donfuldauer.kggml.core.InternalKggmlApi
import com.donfuldauer.kggml.core.withDeviceTuning

/**
 * Kggml's measured per-device profiles (see [BackendConfig.useDeviceProfile]): the generated [DeviceProfileTable],
 * matched against this device's identity ([platformDeviceKeys], most specific first).
 *
 * The table is produced by `scripts/bench/aggregate_profiles.py` from device benchmark reports
 * (`kggml-benchmark/results`), and its source of truth is `kggml-runtime/profiles/device-profiles.json`.
 */
@InternalKggmlApi
public object DeviceProfiles {
    /** Engine key of `WhisperEngine`. */
    public const val WHISPER: String = "whisper"

    /** Engine key of `LlamaEngine`. */
    public const val LLAMA: String = "llama"

    /** Engine key of `DiffusionEngine`. */
    public const val DIFFUSION: String = "diffusion"

    private val deviceKeys: List<String> by lazy { runCatching { platformDeviceKeys() }.getOrDefault(emptyList()) }

    /** This device's identity keys, most specific first (e.g. `android:soc:SM8450`, `apple:machine:iPhone14,5`). */
    public fun deviceKeys(): List<String> = deviceKeys

    /** The profile's tuning for [engine] on this device, or `null` when the device has no profile for it. */
    public fun tuningFor(engine: String): DeviceTuning? = lookup(engine, deviceKeys, DeviceProfileTable.entries)

    /**
     * [config] with its automatic settings filled from this device's profile for [engine] ([withDeviceTuning]);
     * unchanged when [BackendConfig.useDeviceProfile] is `false` or the device has no profile.
     */
    public fun apply(engine: String, config: BackendConfig): BackendConfig =
        if (config.useDeviceProfile) config.withDeviceTuning(tuningFor(engine)) else config

    /** The first entry of [table] for [engine] under one of [keys], in the order of [keys]. */
    internal fun lookup(engine: String, keys: List<String>, table: Map<String, Map<String, DeviceTuning>>): DeviceTuning? =
        keys.firstNotNullOfOrNull { key -> table[key]?.get(engine) }
}

/**
 * This device's identity keys for profile matching, most specific first; empty where profiles do not apply.
 * Android: `android:soc:<Build.SOC_MODEL>` (API 31+), then `android:board:<Build.BOARD>`. Apple: `apple:machine:<uname
 * machine>` (e.g. `iPhone14,5`; simulators and Macs report `arm64`, which no profile uses). JVM desktop: none.
 */
internal expect fun platformDeviceKeys(): List<String>
