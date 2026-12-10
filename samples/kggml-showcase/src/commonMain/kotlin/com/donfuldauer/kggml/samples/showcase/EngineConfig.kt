package com.donfuldauer.kggml.samples.showcase

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Row
import androidx.compose.material3.Checkbox
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.unit.dp
import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend

/** `Auto · threads 4 · flash attention on · GPU layers all`: the settings of [config] an engine screen shows. */
fun describeConfig(config: BackendConfig): String = buildList {
    add(config.backend.displayName())
    add("threads " + if (config.cpuThreads == BackendConfig.AUTO_THREADS) "auto" else config.cpuThreads.toString())
    add(
        "flash attention " + when (config.useFlashAttention) {
            true -> "on"
            false -> "off"
            null -> "engine default"
        },
    )
    if (config.backend != ComputeBackend.CPU_ONLY) {
        add("GPU layers " + if (config.gpuLayers == BackendConfig.ALL_GPU_LAYERS) "all" else config.gpuLayers.toString())
    }
}.joinToString(" · ")

/**
 * What the engine runs with ([applied] = `InferenceEngine.backendConfig`) compared with what the screen asked for
 * ([requested]): with `BackendConfig.useDeviceProfile` the engine fills the settings left on automatic (backend,
 * threads, flash attention) from Kggml's measured profile of this device, and this line names the ones it filled.
 */
fun appliedConfigLine(requested: BackendConfig, applied: BackendConfig): String {
    val filled = buildList {
        if (applied.backend != requested.backend) add("backend ${applied.backend.displayName()}")
        if (applied.cpuThreads != requested.cpuThreads) add("threads ${applied.cpuThreads}")
        if (applied.useFlashAttention != requested.useFlashAttention) {
            add("flash attention ${if (applied.useFlashAttention == true) "on" else "off"}")
        }
    }
    val profile = when {
        !requested.useDeviceProfile -> "device profile off"
        filled.isEmpty() -> "device profile: no change for this device"
        else -> "device profile set " + filled.joinToString(", ")
    }
    return "Runs with: ${describeConfig(applied)} ($profile)"
}

/** The "Use device profile" checkbox of the engine screens; the checkbox is tagged [tag]. */
@Composable
fun DeviceProfileToggle(checked: Boolean, tag: String, enabled: Boolean, onChange: (Boolean) -> Unit, modifier: Modifier = Modifier) {
    Row(modifier = modifier, verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
        Checkbox(checked = checked, onCheckedChange = onChange, enabled = enabled, modifier = Modifier.testTag(tag))
        Text(
            "Use device profile (fills automatic settings from Kggml's measurements of this device)",
            style = MaterialTheme.typography.bodySmall,
        )
    }
}
