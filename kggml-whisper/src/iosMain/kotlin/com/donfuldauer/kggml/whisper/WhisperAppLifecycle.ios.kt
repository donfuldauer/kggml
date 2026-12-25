package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import kotlinx.coroutines.CoroutineScope
import platform.Foundation.NSNotificationCenter
import platform.Foundation.NSOperationQueue
import platform.Foundation.NSThread
import platform.UIKit.UIApplication
import platform.UIKit.UIApplicationDidBecomeActiveNotification
import platform.UIKit.UIApplicationDidEnterBackgroundNotification
import platform.UIKit.UIApplicationState
import platform.UIKit.UIApplicationWillEnterForegroundNotification
import platform.darwin.dispatch_async
import platform.darwin.dispatch_get_main_queue

/**
 * Observes `UIApplication` lifecycle notifications and keeps this engine on `ComputeBackend.CPU_ONLY` while the
 * app is in the background, preventing Metal `MTLCommandBufferErrorDomain` / `accessRevoked` aborts:
 *
 * - `UIApplicationDidEnterBackgroundNotification`: aborts a running GPU transcription (when
 *   [abortInFlightOnBackground]) and reloads the model with `use_gpu = false` (Accelerate / NEON only).
 * - `UIApplicationWillEnterForegroundNotification` (and `UIApplicationDidBecomeActiveNotification`): restores the
 *   previous backend configuration.
 *
 * The app may already be in the background when this is called, e.g. because it went there while the model was loading.
 * **Call this on the main thread, before the first transcription:** the current `UIApplication.applicationState` is
 * then checked at once, and in the background the reload on the CPU is queued before this function returns, so every
 * transcription started afterwards runs behind it, on the CPU if the reload succeeds. A failed reload is reported to
 * [onError] and leaves the engine on its previous backend: do not transcribe in the background after one. To wait for the
 * reload and learn whether it failed before transcribing, create a [WhisperBackgroundFallback], observe the lifecycle
 * with its `observeAppLifecycle()` and call [WhisperBackgroundFallback.awaitReady]. While the app is active nothing is
 * reloaded.
 * `applicationState` can be read on the main thread only: called on another thread, this function posts the check to the
 * main thread and returns without waiting for it, so a transcription started right away may still begin on the GPU.
 *
 * Reloads run on [scope] through [WhisperEngine.reinitialize]; see [WhisperBackgroundFallback] for details.
 * Close the returned handle (before or together with the engine) to stop observing.
 *
 * ```kotlin
 * val engine = WhisperEngine(modelPath, BackendConfig(backend = ComputeBackend.GPU_METAL))
 * val lifecycle = withContext(Dispatchers.Main) { engine.observeAppLifecycle(appScope) }
 * // ...
 * lifecycle.close(); engine.close()
 * ```
 */
public fun WhisperEngine.observeAppLifecycle(
    scope: CoroutineScope,
    abortInFlightOnBackground: Boolean = true,
    onError: (Throwable) -> Unit = {},
): AutoCloseable = observeLifecycle(UIKitLifecycle, scope, abortInFlightOnBackground, onError)

/**
 * Reports the `UIApplication` lifecycle to this controller: like [WhisperEngine.observeAppLifecycle], for apps that also
 * call [WhisperBackgroundFallback.awaitReady] to transcribe only once the engine has left the GPU.
 *
 * **Call this on the main thread:** the current `UIApplication.applicationState` is then reported before this function
 * returns, so [WhisperBackgroundFallback.awaitReady] covers an app that is already in the background. On another thread
 * the check is posted to the main thread, and an [WhisperBackgroundFallback.awaitReady] called before it runs misses it.
 *
 * Closing the returned handle stops observing; close the controller too.
 *
 * ```kotlin
 * val fallback = WhisperBackgroundFallback(engine, appScope)
 * val observer = withContext(Dispatchers.Main) { fallback.observeAppLifecycle() }
 * fallback.awaitReady() // throws if the app is in the background and the model could not be moved to the CPU
 * val result = engine.transcribe(samples)
 * // ...
 * observer.close(); fallback.close(); engine.close()
 * ```
 */
@ExperimentalKggmlApi
public fun WhisperBackgroundFallback.observeAppLifecycle(): AutoCloseable = observeLifecycle(UIKitLifecycle)

/** [AppLifecycle] of the running `UIApplication`. */
private object UIKitLifecycle : AppLifecycle {
    override val isMainThread: Boolean get() = NSThread.isMainThread

    override fun isInBackground(): Boolean {
        val application = try {
            UIApplication.sharedApplication
        } catch (_: NullPointerException) {
            // The binding is non-null, but a process without a UIApplication (an app extension, a test binary) has none.
            return false
        }
        return application.applicationState == UIApplicationState.UIApplicationStateBackground
    }

    override fun postToMain(block: () -> Unit) = dispatch_async(dispatch_get_main_queue(), block)

    override fun observe(onBackground: () -> Unit, onForeground: () -> Unit): AutoCloseable {
        val center = NSNotificationCenter.defaultCenter

        // queue = null: the block runs synchronously on the posting (main) thread, so the in-flight GPU work is
        // aborted before the app finishes transitioning to the background.
        fun on(name: String?, action: () -> Unit) =
            center.addObserverForName(name, null, null as NSOperationQueue?) { _ -> action() }
        val observers = listOf(
            on(UIApplicationDidEnterBackgroundNotification, onBackground),
            on(UIApplicationWillEnterForegroundNotification, onForeground),
            // The state is still "background" while an app launches or enters the foreground: observation that starts
            // then has missed the notification above, and this one restores the GPU. A no-op when nothing is to restore.
            on(UIApplicationDidBecomeActiveNotification, onForeground),
        )
        return AutoCloseable { observers.forEach { center.removeObserver(it) } }
    }
}
