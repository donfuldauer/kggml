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
    val observer = fallback.observeTransitions(lifecycle)
    if (!onMain) fallback.checkOnMain(lifecycle, observer)
    return AutoCloseable {
        observer.close()
        fallback.close()
    }
}

/**
 * Reports the transitions of [lifecycle] to this controller, starting with its current state (#554): checked before this
 * returns on the main thread, else by a block posted to it. Closing the handle does not close the controller.
 */
internal fun WhisperBackgroundFallback.observeLifecycle(lifecycle: AppLifecycle): AutoCloseable {
    val observer = observeTransitions(lifecycle)
    if (!lifecycle.isMainThread) {
        checkOnMain(lifecycle, observer)
    } else if (lifecycle.isInBackground()) {
        onEnterBackground()
    }
    return observer
}

/** An observer registration that knows whether it was closed. */
private class LifecycleObserver(private val registration: AutoCloseable) : AutoCloseable {
    private val closed = AtomicBoolean(false)
    val isClosed: Boolean get() = closed.load()

    override fun close() {
        closed.store(true)
        registration.close()
    }
}

private fun WhisperBackgroundFallback.observeTransitions(lifecycle: AppLifecycle) =
    LifecycleObserver(lifecycle.observe(::onEnterBackground, ::onEnterForeground))

private fun WhisperBackgroundFallback.checkOnMain(lifecycle: AppLifecycle, observer: LifecycleObserver) =
    lifecycle.postToMain { if (!observer.isClosed && lifecycle.isInBackground()) onEnterBackground() }
