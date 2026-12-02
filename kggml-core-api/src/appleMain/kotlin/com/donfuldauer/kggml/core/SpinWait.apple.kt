package com.donfuldauer.kggml.core

import platform.posix.sched_yield

// Kotlin/Native exposes no CPU pause / ISB intrinsic: yielding is the only portable hint.
internal actual fun spinWaitHint() {
    sched_yield()
}

internal actual fun yieldThread() {
    sched_yield()
}
