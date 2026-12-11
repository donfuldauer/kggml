package com.donfuldauer.kggml.core

import kotlin.concurrent.atomics.AtomicBoolean
import platform.Foundation.NSLog
import platform.Foundation.NSNotificationCenter
import platform.Foundation.NSOperationQueue
import platform.UIKit.UIApplicationDidReceiveMemoryWarningNotification
import platform.darwin.NSObjectProtocol

/**
 * [MemoryPressureObserver] driven by iOS `UIApplicationDidReceiveMemoryWarningNotification`. iOS has a single
 * warning level that precedes jetsam termination, so every warning is reported as [MemoryPressureLevel.CRITICAL].
 *
 * Registers with the default notification center at construction; [close] unregisters it (idempotent).
 *
 * @param queue the operation queue listeners are notified on (the main queue by default, where UIKit posts it).
 */
public class IosMemoryPressureObserver(
    queue: NSOperationQueue = NSOperationQueue.mainQueue,
) : ManualMemoryPressureObserver(), AutoCloseable {
    private val closed = AtomicBoolean(false)
    private val token: NSObjectProtocol = NSNotificationCenter.defaultCenter.addObserverForName(
        name = UIApplicationDidReceiveMemoryWarningNotification,
        `object` = null,
        queue = queue,
    ) { _ ->
        // A listener failure must not escape into the notification block (it would terminate the app): every
        // listener has been notified, so report it and return.
        // NSLog takes a format string: escape `%` rather than pass a Kotlin String as a variadic `%@` argument.
        deliver(MemoryPressureLevel.CRITICAL)?.let { NSLog("kggml: memory-pressure listener failed: $it".replace("%", "%%")) }
    }

    /** Unregisters from the notification center. Idempotent. */
    override fun close() {
        if (closed.exchange(true)) return
        NSNotificationCenter.defaultCenter.removeObserver(token)
    }
}
