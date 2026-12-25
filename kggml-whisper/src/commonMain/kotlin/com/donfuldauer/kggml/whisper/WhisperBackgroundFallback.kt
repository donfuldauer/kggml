package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import kotlin.concurrent.atomics.AtomicReference
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.launch

/**
 * Keeps a [WhisperEngine] off the GPU while the app is in the background.
 *
 * iOS revokes GPU access from background apps: a Metal command buffer submitted after the app has entered the
 * background fails with `MTLCommandBufferErrorDomain` / `accessRevoked` and aborts the process. This controller
 * reloads the engine with [ComputeBackend.CPU_ONLY] (`use_gpu = false`, Accelerate / NEON only) when the app
 * enters the background and restores the previous configuration when it returns to the foreground.
 *
 * On iOS, wire it to `UIApplication` notifications with `WhisperEngine.observeAppLifecycle(...)` (iosMain); on
 * other platforms call [onEnterBackground] / [onEnterForeground] from your own lifecycle callbacks.
 *
 * Transitions are applied in order on [scope] through [WhisperEngine.reinitialize] (i.e. on the engine's own
 * thread, after transcriptions already queued). Rapid background/foreground toggles are conflated to the latest
 * state. When [abortInFlightOnBackground] is `true` (default), a GPU transcription that is executing when the
 * app enters the background is aborted immediately (it fails with
 * [com.donfuldauer.kggml.core.InferenceCancelledException]); transcriptions queued behind it still run before
 * the switch, so cancel those too if they must not touch the GPU.
 *
 * The controller assumes that the app is in the foreground when it is created. If it may already be in the background
 * (it went there while the model was loading), call [onEnterBackground] right away; `observeAppLifecycle` checks this
 * itself.
 */
public class WhisperBackgroundFallback internal constructor(
    private val engine: WhisperEngine,
    scope: CoroutineScope,
    private val abortInFlightOnBackground: Boolean,
    private val onError: (Throwable) -> Unit,
    startInBackground: Boolean,
) : AutoCloseable {
    /**
     * Creates a controller for [engine] whose transitions run on [scope].
     *
     * @param onError receives failures of the reloads (the engine keeps its previous configuration on failure).
     */
    public constructor(
        engine: WhisperEngine,
        scope: CoroutineScope,
        abortInFlightOnBackground: Boolean = true,
        onError: (Throwable) -> Unit = {},
    ) : this(engine, scope, abortInFlightOnBackground, onError, startInBackground = false)

    private val transitions = Channel<Boolean>(Channel.CONFLATED)

    /** Foreground configuration to restore while the CPU fallback is installed; written only by its transitions. */
    private val foregroundConfig = AtomicReference<BackendConfig?>(null)

    // Undispatched: with startInBackground the CPU reload is queued on the engine's thread before the constructor
    // returns, so a transcription started afterwards runs behind it (#551).
    private val worker = scope.launch(start = CoroutineStart.UNDISPATCHED) {
        if (startInBackground) {
            abortGpuCall()
            apply(background = true)
        }
        for (background in transitions) apply(background)
    }

    /** `true` while the engine runs on the CPU fallback installed by this controller. */
    public val isFallbackActive: Boolean
        // The foreground configuration is recorded before the reload starts, while a GPU transcription may still be
        // running: the fallback is active once the engine really runs on the CPU (#387).
        get() = foregroundConfig.load() != null && engine.runsLoadedCpuModel

    /** Call when the app enters the background (e.g. `UIApplicationDidEnterBackgroundNotification`). */
    public fun onEnterBackground() {
        abortGpuCall()
        transitions.trySend(true)
    }

    /** Call when the app returns to the foreground (e.g. `UIApplicationWillEnterForegroundNotification`). */
    public fun onEnterForeground() {
        transitions.trySend(false)
    }

    /** Stops observing transitions. Does not change the engine's current configuration. */
    override fun close() {
        transitions.close()
        worker.cancel()
    }

    private fun abortGpuCall() {
        if (abortInFlightOnBackground && engine.usesGpu) engine.abortActiveModelCall()
    }

    private suspend fun apply(background: Boolean) {
        if (engine.isClosed) return
        try {
            if (background) {
                enterBackground()
            } else {
                if (foregroundConfig.load() == null && engine.isModelLoaded) return
                // Decided after the calls already queued: a reload among them may be loading its model right now.
                // No model at all (a reload and its rollback both failed): the foreground configuration is reloaded
                // too, so the engine recovers once memory is available again (#387).
                // Cleared only once restored: after a failed restore reinitialize put the CPU fallback back, so the
                // fallback stays active and the next foreground transition tries again (#387).
                engine.reinitializeWith {
                    foregroundConfig.load() ?: engine.backendConfig.takeUnless { engine.isModelLoaded }
                }
                foregroundConfig.store(null)
            }
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (failure: IllegalStateException) {
            if (!engine.isClosed) onError(failure) // else closed while the transition was queued: nothing to report
        } catch (failure: Throwable) {
            onError(failure)
        }
    }

    /** Moves the engine to the CPU fallback and records the foreground configuration to restore. */
    private suspend fun enterBackground() {
        val saved = foregroundConfig.load()
        try {
            // Decided on the engine thread, after the calls already queued: a reload among them may change the
            // configuration to save, or whether the engine runs on the GPU at all.
            engine.reinitializeWith {
                // Already on the CPU, or on the fallback this controller installed. With no model loaded at all (a
                // reload and its rollback both failed) the CPU reload is retried, even with a foreground configuration
                // saved (#387).
                if (engine.runsLoadedCpuModel || (saved != null && engine.isModelLoaded)) return@reinitializeWith null
                val current = saved ?: engine.backendConfig
                // Recorded first: a close() cancelling this call may still let the reload finish on the engine thread
                // (it then runs on the CPU fallback this controller installed, #387).
                foregroundConfig.store(current)
                cpuFallbackOf(current)
            }
        } catch (failure: Throwable) {
            // A failed reinitialize restored the foreground configuration (or left no model, which the next transition
            // retries); a cancelled one may still finish on the engine thread unless the GPU model is still loaded.
            // A retry keeps the configuration saved before it.
            if (saved == null && (failure !is CancellationException || engine.usesGpu)) foregroundConfig.store(null)
            throw failure
        }
    }

    internal companion object {
        /** [config] with the backend forced to [ComputeBackend.CPU_ONLY]; threads / flash attention are kept. */
        fun cpuFallbackOf(config: BackendConfig): BackendConfig =
            config.copy(backend = ComputeBackend.CPU_ONLY, gpuLayers = 0)
    }
}
