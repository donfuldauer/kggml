package com.donfuldauer.kggml.whisper

import kotlin.concurrent.atomics.AtomicBoolean
import kotlinx.coroutines.CoroutineScope

/** The app's foreground / background state, as [observeLifecycle] reads it (`UIApplication` on iOS, a fake in tests). */
internal interface AppLifecycle {
    /** Whether the current thread is the main thread, where lifecycle callbacks run and [isInBackground] may be read. */
    val isMainThread: Boolean

    /** Whether the app is in the background now. Main thread only. */
    fun isInBackground(): Boolean

    /** Runs [block] on the main thread later, without waiting for it. */
    fun postToMain(block: () -> Unit)

    /** Calls [onBackground] / [onForeground] on the main thread on every transition until the handle is closed. */
    fun observe(onBackground: () -> Unit, onForeground: () -> Unit): AutoCloseable
}

/**
 * Keeps this engine on the CPU while [lifecycle] is in the background, starting with its current state (#551).
 *
 * On the main thread the state is read and the observers are registered without a transition in between, and the CPU
 * reload is queued before this returns. On another thread the state is checked by a block posted to the main thread.
 */
internal fun WhisperEngine.observeLifecycle(
    lifecycle: AppLifecycle,
    scope: CoroutineScope,
    abortInFlightOnBackground: Boolean,
    onError: (Throwable) -> Unit,
): AutoCloseable {
    val onMain = lifecycle.isMainThread
    val fallback = WhisperBackgroundFallback(
        this,
        scope,
        abortInFlightOnBackground,
        onError,
        startInBackground = onMain && lifecycle.isInBackground(),
    )
    val observer = lifecycle.observe(fallback::onEnterBackground, fallback::onEnterForeground)
    val closed = AtomicBoolean(false)
    if (!onMain) {
        lifecycle.postToMain { if (!closed.load() && lifecycle.isInBackground()) fallback.onEnterBackground() }
    }
    return AutoCloseable {
        closed.store(true)
        observer.close()
        fallback.close()
    }
}
