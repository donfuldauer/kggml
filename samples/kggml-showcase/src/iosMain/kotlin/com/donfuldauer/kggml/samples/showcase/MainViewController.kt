package com.donfuldauer.kggml.samples.showcase

import androidx.compose.runtime.remember
import androidx.compose.ui.window.ComposeUIViewController
import com.donfuldauer.kggml.core.ComputeBackend
import platform.Foundation.NSProcessInfo
import platform.UIKit.UIViewController

/**
 * Entry point for the iOS host app (links the static `KggmlShowcase.framework`, which carries Kggml's native code).
 *
 * The iOS Simulator's `MTLSimDevice` aborts on Metal shared-buffer allocation (`_xpc_shmem_create_with_prot`), so on
 * simulator runs the studio screens default to [ComputeBackend.CPU_ONLY] instead of [ComputeBackend.AUTO]. The SDK
 * resolves `AUTO` to the CPU in the simulator itself from 0.2.0 on (#242); this default can go once the showcase
 * builds against that release.
 */
@Suppress("FunctionName", "unused")
fun MainViewController(): UIViewController {
    val isSimulator = NSProcessInfo.processInfo.environment["SIMULATOR_DEVICE_NAME"] != null
    val initialBackend = if (isSimulator) ComputeBackend.CPU_ONLY else ComputeBackend.AUTO
    return ComposeUIViewController {
        ShowcaseApp(
            whisperEnvironment = remember { WhisperStudioEnvironment(initialBackend = initialBackend) },
            llmEnvironment = remember { LlmChatEnvironment(initialBackend = initialBackend) },
            diffusionEnvironment = remember { DiffusionStudioEnvironment(initialBackend = initialBackend) },
        )
    }
}
