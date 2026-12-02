package com.donfuldauer.kggml.models

import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock as reentrantWithLock

internal actual class PlatformLock actual constructor() {
    private val lock = ReentrantLock()

    actual fun <T> withLock(block: () -> T): T = lock.reentrantWithLock(block)
}
