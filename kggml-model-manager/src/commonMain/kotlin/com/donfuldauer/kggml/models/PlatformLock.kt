package com.donfuldauer.kggml.models

/**
 * Mutual-exclusion lock for short, non-suspending critical sections (common code has no `synchronized`).
 *
 * Backed by the platform's blocking lock (`ReentrantLock` on the JVM and Android, `NSLock` on Apple), so a waiting
 * thread parks instead of spinning while the holder is descheduled. Not reentrant on every platform: never call
 * [withLock] again from inside [withLock] on the same instance.
 */
internal expect class PlatformLock() {
    /** Runs [block] while holding the lock and returns its result; the lock is released even if [block] throws. */
    fun <T> withLock(block: () -> T): T
}
