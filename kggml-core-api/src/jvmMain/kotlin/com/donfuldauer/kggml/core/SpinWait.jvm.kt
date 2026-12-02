package com.donfuldauer.kggml.core

internal actual fun spinWaitHint() {
    Thread.onSpinWait()
}

internal actual fun yieldThread() {
    Thread.yield()
}
