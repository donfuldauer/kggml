package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import kotlin.concurrent.atomics.AtomicReference
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.update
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
 *
 * A failed CPU reload leaves the engine on the GPU. Call [awaitReady] before a transcription that may start in the
 * background: it waits for the reload and throws its failure.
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

    /** The [id]th state reported to this controller; 0 is the state before the first transition, never applied. */
    private data class Transition(val id: Long, val background: Boolean)

    /** Transition [id] was applied; [failure] is why its CPU reload failed. */
    private data class Applied(val id: Long, val failure: Throwable?)

    /** The latest reported state: a newer transition replaces one that was not applied yet. */
    private val latest = MutableStateFlow(
        if (startInBackground) Transition(1, background = true) else Transition(0, background = false),
    )

    /** The last applied transition, or `null` once this controller stopped. */
    private val applied = MutableStateFlow<Applied?>(Applied(0, null))

    /** Foreground configuration to restore while the CPU fallback is installed; written only by its transitions. */
    private val foregroundConfig = AtomicReference<BackendConfig?>(null)

    // Undispatched: with startInBackground the CPU reload is queued on the engine's thread before the constructor
    // returns, so a transcription started afterwards runs behind it (#551).
    private val worker = scope.launch(start = CoroutineStart.UNDISPATCHED) {
        try {
            if (startInBackground) abortGpuCall()
            latest.collect { transition ->
                if (transition.id > 0) applied.value = Applied(transition.id, apply(transition.background))
            }
        } finally {
            applied.value = null
        }
    }

    /** `true` while the engine runs on the CPU fallback installed by this controller. */
    public val isFallbackActive: Boolean
        // The foreground configuration is recorded before the reload starts, while a GPU transcription may still be
        // running: the fallback is active once the engine really runs on the CPU (#387).
        get() = foregroundConfig.load() != null && engine.runsLoadedCpuModel

    /** Call when the app enters the background (e.g. `UIApplicationDidEnterBackgroundNotification`). */
    public fun onEnterBackground() {
        abortGpuCall()
        report(background = true)
    }

    /** Call when the app returns to the foreground (e.g. `UIApplicationWillEnterForegroundNotification`). */
    public fun onEnterForeground() {
        report(background = false)
    }

    /**
     * Waits until the transitions reported so far are applied. Call it before a transcription that may start in the
     * background: once it returns, the engine has left the GPU if the app is in the background.
     *
     * Returns at once when nothing is pending. Once this controller was closed or its scope was cancelled it no longer
     * manages the engine, so this waits only for a reload that is already running and throws nothing. A failed
     * return to the foreground configuration is not thrown, since the engine keeps running on the CPU; it is reported to
     * `onError` only.
     *
     * @throws Throwable the failure of the CPU reload, as reported to `onError`, while the app is in the background: the
     *   engine is still on the GPU or has no model, so do not transcribe. Thrown again until the next transition.
     */
    @ExperimentalKggmlApi
    public suspend fun awaitReady() {
        applied.first { it == null || it.id == latest.value.id }?.failure?.let { throw it }
    }

    /** Stops observing transitions. Does not change the engine's current configuration. */
    override fun close() {
        worker.cancel()
    }

    private fun report(background: Boolean) = latest.update { Transition(it.id + 1, background) }

    private fun abortGpuCall() {
        if (abortInFlightOnBackground && engine.usesGpu) engine.abortActiveModelCall()
    }

    /** Applies a transition and reports a failure to [onError]; returns the failure of a CPU reload. */
    private suspend fun apply(background: Boolean): Throwable? = try {
        if (!engine.isClosed) {
            if (background) enterBackground() else enterForeground()
        }
        null
    } catch (cancelled: CancellationException) {
        throw cancelled
    } catch (failure: IllegalStateException) {
        // Else closed while the transition was queued: nothing to report.
        if (engine.isClosed) null else reportFailure(failure, background)
    } catch (failure: Throwable) {
        reportFailure(failure, background)
    }

    private fun reportFailure(failure: Throwable, background: Boolean): Throwable? {
        onError(failure)
        return failure.takeIf { background }
    }

    /** Restores the foreground configuration, or reloads it when the engine has no model. */
    private suspend fun enterForeground() {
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
